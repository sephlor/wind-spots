"""
Traffic log: the tables, the summary view, external call rows, and what the tool writes.
"""

import asyncio
import json

import pytest
from conftest import rows
from mcp.client import Client
from mcp.types import Implementation

import app.server as server
from app.audit import SpotRecord, TrafficLog, schema_fingerprint, watch_calls
from app.forecast import CurrentConditions, Forecast, ForecastUnavailable
from app.gazetteer import Gazetteer, load_spots
from app.resolver import Resolver

KNOWN_SPOT = "Crissy Field"
UNKNOWN_SPOT = "xqzjv kwpq"  # matches nothing, not even fuzzy

FORECAST = Forecast(
    current=CurrentConditions(
        time="2026-09-16T14:00",
        day="Wed",
        wind_speed_kt=18.0,
        wind_gusts_kt=24.0,
        wind_direction_deg=270.0,
        wind_direction_compass="W",
        temperature_f=62.0,
    ),
    hourly=(),
    available_from="2026-09-16T00:00",
    available_to="2026-09-17T23:00",
)


SCHEMA = {"input": {"type": "object"}, "output": {"type": "object"}}


def write(log, spots, *, exception=None, response=None, schema=SCHEMA):
    log.record_call(
        ts="2026-09-16T00:00:00.000+00:00",
        duration_ms=5,
        schema=schema_fingerprint(schema),
        request={"spots": ["x"], "hours": 3, "near": {"lat": 37.8, "lon": -122.4, "radius_km": None}},
        response=response,
        spots=spots,
        exception=exception,
    )


# --- TrafficLog on its own -------------------------------------------------


def test_call_and_spots_are_written_together(tmp_path):
    db = tmp_path / "traffic.db"
    log = TrafficLog(db)
    write(
        log,
        [
            SpotRecord(0, "a", "string", resolution_outcome="resolved", forecast_status="ok"),
            SpotRecord(1, "b", "object", query_lat=1.5, query_lon=2.5),
        ],
        response={"forecasts": []},
    )

    [call] = rows(db, "SELECT * FROM get_wind_forecast_calls")
    [version] = rows(db, "SELECT * FROM get_wind_forecast_schemas")
    assert call["schema_version"] == version["id"]
    assert json.loads(call["request_json"])["hours"] == 3
    assert json.loads(call["response_json"]) == {"forecasts": []}

    spots = rows(db, "SELECT * FROM get_wind_forecast_spots ORDER BY position")
    assert [s["call_id"] for s in spots] == [call["id"], call["id"]]
    assert spots[1]["input_form"] == "object"
    assert (spots[1]["query_lat"], spots[1]["query_lon"]) == (1.5, 2.5)
    assert spots[1]["resolution_outcome"] == "unresolved"
    assert spots[1]["forecast_status"] == "skipped"


@pytest.mark.parametrize(
    ("statuses", "exception", "expected"),
    [
        (["ok", "ok"], None, "ok"),
        (["ok", "failed"], None, "partial"),
        (["skipped", "failed"], None, "failed"),
        (["ok"], "RuntimeError('boom')", "exception"),
        ([], None, "ok"),
    ],
)
def test_summary_view_status(tmp_path, statuses, exception, expected):
    db = tmp_path / "traffic.db"
    write(
        TrafficLog(db),
        [SpotRecord(i, f"s{i}", "string", forecast_status=s) for i, s in enumerate(statuses)],
        exception=exception,
    )

    [summary] = rows(db, "SELECT * FROM get_wind_forecast_calls_summary")
    assert summary["status"] == expected
    assert summary["spot_count"] == len(statuses)
    assert summary["located_count"] == 0
    assert summary["forecast_count"] == statuses.count("ok")
    assert (summary["hours"], summary["near_lat"], summary["near_lon"]) == (3, 37.8, -122.4)


def test_schema_versions_follow_shape_not_prose(tmp_path):
    db = tmp_path / "traffic.db"
    log = TrafficLog(db)
    base = {
        "output": {
            "title": "ForecastResponse",
            "description": "old words",
            "properties": {"title": {"type": "string", "description": "a field named title"}},
        }
    }
    reworded = {
        "output": {
            "title": "ForecastResponse",
            "description": "new words",
            "properties": {"title": {"type": "string", "description": "reworded"}},
        }
    }
    reshaped = {
        "output": {
            "title": "ForecastResponse",
            "properties": {"title": {"type": "string"}, "score": {"type": "number"}},
        }
    }
    renamed_field = {"output": {"properties": {"name": {"type": "string"}}}}

    for schema in (base, reworded, reshaped, base, renamed_field):
        write(log, [SpotRecord(0, "a", "string")], schema=schema)

    versions = [r["schema_version"] for r in rows(db, "SELECT schema_version FROM get_wind_forecast_calls ORDER BY id")]
    assert versions == [1, 1, 2, 1, 3]
    stored = json.loads(rows(db, "SELECT schema_json FROM get_wind_forecast_schemas WHERE id = 1")[0]["schema_json"])
    assert stored["schema"] == {"output": {"properties": {"title": {"type": "string"}}}}


def test_off_and_unwritable_never_raise(tmp_path):
    write(TrafficLog(None), [SpotRecord(0, "a", "string")])

    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    write(TrafficLog(blocker / "traffic.db"), [SpotRecord(0, "a", "string")])


def test_decorator_logs_a_cancelled_call(tmp_path):
    db = tmp_path / "traffic.db"
    log = TrafficLog(db)

    async def schema():
        return SCHEMA

    @log.logs_calls(max_spots=25, schema=schema)
    async def tool(spots: list, ctx=None):
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(tool(["a"]))

    [call] = rows(db, "SELECT * FROM get_wind_forecast_calls")
    assert call["exception"] == "CancelledError()"
    assert call["schema_version"] is not None
    assert json.loads(call["request_json"]) == {"spots": ["a"]}


# --- Learning which row a call wrote -----------------------------------------


def write_for(log, session_id=None):
    return log.record_call(
        ts="2026-09-16T00:00:00.000+00:00",
        duration_ms=5,
        schema=schema_fingerprint(SCHEMA),
        request={"spots": ["x"], "hours": 3, "near": None},
        response=None,
        spots=[],
        session_id=session_id,
    )


def test_a_watch_names_the_row_written_while_it_was_open(tmp_path):
    db = tmp_path / "traffic.db"
    log = TrafficLog(db)
    write_for(log)

    with watch_calls(log) as watch:
        written = write_for(log)
    write_for(log)

    assert watch.call_id == written == 2
    assert [row["id"] for row in rows(db, "SELECT id FROM get_wind_forecast_calls")] == [1, 2, 3]


def test_a_watch_on_one_session_ignores_rows_written_for_another(tmp_path):
    log = TrafficLog(tmp_path / "traffic.db")

    with watch_calls(log, session_id="mine") as mine, watch_calls(log, session_id="theirs") as theirs:
        write_for(log, "theirs")
        write_for(log, "mine")
        write_for(log)

    assert (mine.call_id, theirs.call_id) == (2, 1)


def test_two_rows_in_one_watch_is_no_answer_rather_than_a_guess(tmp_path):
    log = TrafficLog(tmp_path / "traffic.db")

    with watch_calls(log) as watch:
        write_for(log)
        write_for(log)

    assert watch.ids == [1, 2]
    assert watch.call_id is None


@pytest.mark.parametrize("log", [None, TrafficLog(None)], ids=["no log", "switched off"])
def test_nothing_is_named_when_nothing_is_written(log):
    with watch_calls(log) as watch:
        if log is not None:
            assert write_for(log) is None

    assert watch.call_id is None


def test_a_log_that_cannot_be_written_names_no_row(tmp_path):
    in_the_way = tmp_path / "file"
    in_the_way.write_text("")
    log = TrafficLog(in_the_way / "traffic.db")

    with watch_calls(log) as watch:
        assert write_for(log) is None

    assert watch.call_id is None


# --- Through the MCP server ------------------------------------------------


@pytest.fixture(autouse=True)
def offline_resolver(monkeypatch):
    # The server's resolver geocodes unknown names near a `near` hint, over the
    # network. Nothing here is about that, and the external call rows would
    # count it.
    monkeypatch.setattr(server, "RESOLVER", Resolver(Gazetteer(load_spots())))


@pytest.fixture
def db(tmp_path, monkeypatch):
    # The decorator is bound to this instance at import, so point it at a temp file.
    path = tmp_path / "traffic.db"
    monkeypatch.setattr(server.TRAFFIC_LOG, "path", path)
    return path


@pytest.fixture
def forecast_ok(monkeypatch):
    async def fake(client, lat, lon, hours, log, start=None):
        return FORECAST

    monkeypatch.setattr(server, "fetch_forecast", fake)


def call_tool(arguments):
    async def run():
        async with Client(
            server.mcp, client_info=Implementation(name="pytest-client", version="0")
        ) as client:
            return await client.call_tool("get_wind_forecast", arguments)

    return asyncio.run(run())


def test_ctx_is_not_part_of_the_tool_schema():
    [tool] = asyncio.run(server.mcp.list_tools())
    assert sorted(tool.input_schema["properties"]) == ["hours", "near", "spots", "start"]


def test_output_schema_is_published():
    [tool] = asyncio.run(server.mcp.list_tools())
    assert sorted(tool.output_schema["properties"]) == ["attribution", "forecasts"]


def spot_rows(db):
    return rows(db, "SELECT * FROM get_wind_forecast_spots ORDER BY position")


def test_tool_logs_each_resolution_outcome(db, forecast_ok):
    result = call_tool(
        {
            "spots": [
                KNOWN_SPOT,
                {"name": UNKNOWN_SPOT, "lat": 37.5, "lon": -122.25},
                UNKNOWN_SPOT,
            ],
            "hours": 2,
            "near": {"lat": 37.81, "lon": -122.47},
        }
    )
    assert not result.is_error

    [call] = rows(db, "SELECT * FROM get_wind_forecast_calls")
    assert call["client_name"] == "pytest-client"
    assert call["exception"] is None
    assert call["duration_ms"] >= 0
    request = json.loads(call["request_json"])
    assert request["spots"][1] == {"name": UNKNOWN_SPOT, "lat": 37.5, "lon": -122.25}
    assert request["near"]["lat"] == 37.81
    assert "ctx" not in request
    forecasts = json.loads(call["response_json"])["forecasts"]
    assert len(forecasts) == 3
    assert forecasts[0]["score"] is not None
    assert forecasts[0]["forecast"]["current"]["wind_direction_compass"] == "W"
    # Unset fields are left out, not sent as null.
    assert forecasts[2] == {"spot": UNKNOWN_SPOT, "error": forecasts[2]["error"]}
    assert "null" not in result.content[0].text
    assert result.structured_content["forecasts"] == forecasts

    known, coords, unknown = spot_rows(db)

    assert known["input_form"] == "string"
    assert known["resolution_outcome"] == "resolved"
    assert known["spot_id"].startswith("spot_")
    assert known["match_type"] == "exact"
    assert known["score"] is not None
    assert known["distance_km"] is not None
    assert known["forecast_status"] == "ok"
    assert known["error"] is None

    assert coords["input_form"] == "object"
    assert coords["resolution_outcome"] == "caller_coords"
    assert (coords["query_lat"], coords["query_lon"]) == (37.5, -122.25)
    assert coords["tier"] == "unknown"
    assert coords["forecast_status"] == "ok"

    assert unknown["resolution_outcome"] == "unresolved"
    assert unknown["forecast_status"] == "skipped"
    assert "Couldn't resolve" in unknown["error"]

    [summary] = rows(db, "SELECT * FROM get_wind_forecast_calls_summary")
    assert (summary["status"], summary["hours"]) == ("partial", 2)
    assert (summary["spot_count"], summary["located_count"], summary["forecast_count"]) == (3, 2, 2)


# Two typos of KNOWN_SPOT: close enough to suggest it, too far to act on.
WEAK_TYPO = "crisy feild"


def test_a_weak_match_asks_instead_of_forecasting(db, forecast_ok):
    result = call_tool({"spots": [WEAK_TYPO]})
    assert not result.is_error

    [entry] = json.loads(result.content[0].text)["forecasts"]
    assert entry["spot"] == WEAK_TYPO
    assert entry["needs_confirmation"] is True
    assert entry["candidates"][0]["spot"] == KNOWN_SPOT
    assert entry["candidates"][0]["match_type"] == "fuzzy"
    assert entry["error"]
    assert not {"forecast", "id", "lat", "lon"} & set(entry)
    assert result.structured_content["forecasts"] == [entry]

    [spot] = spot_rows(db)
    assert spot["resolution_outcome"] == "needs_confirmation"
    assert spot["spot_id"] is None
    assert spot["match_type"] == "fuzzy"
    assert spot["score"] == entry["candidates"][0]["score"]
    assert spot["forecast_status"] == "skipped"
    [summary] = rows(db, "SELECT * FROM get_wind_forecast_calls_summary")
    assert (summary["spot_count"], summary["located_count"], summary["forecast_count"]) == (1, 0, 0)


def test_a_close_typo_is_still_forecast(db, forecast_ok):
    result = call_tool({"spots": ["crissy fielx"]})

    [entry] = json.loads(result.content[0].text)["forecasts"]
    assert entry["match_type"] == "fuzzy" and entry["spot"] == KNOWN_SPOT
    assert "needs_confirmation" not in entry
    assert entry["forecast"]["current"]["wind_speed_kt"] == 18.0


def test_caller_coordinates_settle_a_weak_match(db, forecast_ok):
    result = call_tool({"spots": [{"name": WEAK_TYPO, "lat": 37.8, "lon": -122.46}]})

    [entry] = json.loads(result.content[0].text)["forecasts"]
    assert "needs_confirmation" not in entry and "id" not in entry
    assert entry["tier"] == "unknown" and entry["note"]
    assert entry["forecast"]["current"]["wind_speed_kt"] == 18.0
    [spot] = spot_rows(db)
    assert spot["resolution_outcome"] == "caller_coords"


def test_calls_share_a_schema_version(db, forecast_ok):
    call_tool({"spots": [KNOWN_SPOT]})
    call_tool({"spots": [UNKNOWN_SPOT]})

    [version] = rows(db, "SELECT * FROM get_wind_forecast_schemas")
    calls = rows(db, "SELECT schema_version FROM get_wind_forecast_calls")
    assert [c["schema_version"] for c in calls] == [version["id"], version["id"]]
    assert '"output"' in version["schema_json"]


def test_forecast_failure_keeps_resolution(db, monkeypatch):
    async def fail(client, lat, lon, hours, log, start=None):
        raise ForecastUnavailable("Open-Meteo timed out.")

    monkeypatch.setattr(server, "fetch_forecast", fail)
    result = call_tool({"spots": [KNOWN_SPOT]})

    # The caller still sees which spot it resolved to.
    [entry] = json.loads(result.content[0].text)["forecasts"]
    assert entry["id"] and entry["error"] == "Open-Meteo timed out."
    assert "forecast" not in entry

    [spot] = spot_rows(db)
    assert spot["resolution_outcome"] == "resolved"
    assert spot["spot_id"] is not None
    assert spot["forecast_status"] == "failed"
    assert spot["error"] == "Open-Meteo timed out."


def test_spots_past_the_limit_are_logged(db, forecast_ok):
    count = server.MAX_SPOTS_PER_REQUEST + 2
    call_tool({"spots": [KNOWN_SPOT] * count})

    spots = spot_rows(db)
    assert len(spots) == count
    over = [s for s in spots if s["resolution_outcome"] == "over_limit"]
    assert [s["position"] for s in over] == [count - 2, count - 1]
    assert all(s["forecast_status"] == "skipped" and s["error"] for s in over)


def test_crash_still_writes_the_call(db, monkeypatch):
    class Broken:
        async def resolve(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(server, "RESOLVER", Broken())
    result = call_tool({"spots": [KNOWN_SPOT]})
    assert result.is_error

    [call] = rows(db, "SELECT * FROM get_wind_forecast_calls")
    assert "boom" in call["exception"]
    assert call["response_json"] is None
    assert json.loads(call["request_json"])["spots"] == [KNOWN_SPOT]
    assert spot_rows(db) == []
    [summary] = rows(db, "SELECT status FROM get_wind_forecast_calls_summary")
    assert summary["status"] == "exception"


# --- External calls and the tool call that made them -------------------------


def external_rows(db):
    return rows(db, "SELECT * FROM external_api_calls ORDER BY id")


def test_external_calls_carry_the_id_of_the_tool_call_that_made_them(db, monkeypatch):
    async def fetch(client, lat, lon, hours, log, start=None):
        async with log.logged_external_call(provider="test", purpose="forecast", lat=lat, lon=lon):
            return FORECAST

    monkeypatch.setattr(server, "fetch_forecast", fetch)
    call_tool({"spots": [KNOWN_SPOT, "Sherman Island"]})
    call_tool({"spots": [KNOWN_SPOT]})

    first, second = rows(db, "SELECT id FROM get_wind_forecast_calls ORDER BY id")
    calls = external_rows(db)
    assert [c["call_id"] for c in calls] == [first["id"], first["id"], second["id"]]
    assert {c["provider"] for c in calls} == {"test"}


def test_external_calls_are_kept_when_the_tool_raises_afterwards(tmp_path):
    db = tmp_path / "traffic.db"
    log = TrafficLog(db)

    async def schema():
        return SCHEMA

    @log.logs_calls(max_spots=25, schema=schema)
    async def tool(spots: list, ctx=None):
        async with log.logged_external_call(provider="test", purpose="forecast"):
            pass
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        asyncio.run(tool(["a"]))

    [call] = rows(db, "SELECT id, exception FROM get_wind_forecast_calls")
    [external] = external_rows(db)
    assert "boom" in call["exception"]
    assert external["call_id"] == call["id"]


def test_external_call_outside_a_tool_call_has_no_call_id(tmp_path):
    db = tmp_path / "traffic.db"
    log = TrafficLog(db)

    async def go():
        async with log.logged_external_call(provider="test", purpose="geocode", query="tarifa"):
            pass

    asyncio.run(go())

    [call] = external_rows(db)
    assert call["call_id"] is None
    assert (call["provider"], call["purpose"], call["query"]) == ("test", "geocode", "tarifa")


def test_an_agent_run_records_the_row_each_tool_call_wrote(db, forecast_ok):
    """The eval loop reaches the tool through an MCP client, so the tool runs
    in another task; the link has to survive that."""
    from evals.agent.agent import run_task
    from evals.agent.providers import ToolCall, Turn

    class Scripted:
        model = "scripted"

        def conversation(self, *, system_prompt, tools):
            return self

        async def say(self, text):
            return Turn(text=None, tool_calls=[ToolCall(id="call_0", name="get_wind_forecast", args={"spots": [KNOWN_SPOT]})], usage={})

        async def give_tool_results(self, results):
            return Turn(text="18 knots.", usage={})

    async def run(traffic):
        async with Client(server.mcp) as client:
            return await run_task(
                {"id": "t", "prompt": "is crissy on?"}, provider=Scripted(), mcp_client=client,
                max_user_turns=0, traffic=traffic,
            )

    linked = asyncio.run(run(server.TRAFFIC_LOG))
    unlinked = asyncio.run(run(None))

    [first, second] = rows(db, "SELECT id FROM get_wind_forecast_calls ORDER BY id")
    [result] = [step for step in linked.steps if step["type"] == "tool_result"]
    assert result["traffic_call_id"] == first["id"]
    [result] = [step for step in unlinked.steps if step["type"] == "tool_result"]
    assert result["traffic_call_id"] is None

