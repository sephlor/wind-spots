"""
Traffic log: the two tables, the summary view, and what the tool writes.
"""

import asyncio
import json
import sqlite3

import pytest
from mcp.client import Client
from mcp.types import Implementation

import app.server as server
from app.audit import SCHEMA_VERSION, SpotRecord, TrafficLog
from app.forecast import CurrentConditions, Forecast, ForecastUnavailable

KNOWN_SPOT = "Crissy Field"
UNKNOWN_SPOT = "xqzjv kwpq"  # matches nothing, not even fuzzy

FORECAST = Forecast(
    current=CurrentConditions(
        time="2026-09-16T14:00",
        wind_speed_kt=18.0,
        wind_gusts_kt=24.0,
        wind_direction_deg=270.0,
        temperature_f=62.0,
    ),
    hourly=(),
)


def rows(path, sql, *params):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(sql, params)]
    finally:
        conn.close()


def write(log, spots, *, exception=None, response=None):
    log.record_call(
        ts="2026-09-16T00:00:00.000+00:00",
        duration_ms=5,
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
    assert call["schema_version"] == SCHEMA_VERSION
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
    assert summary["forecast_count"] == statuses.count("ok")
    assert (summary["hours"], summary["near_lat"], summary["near_lon"]) == (3, 37.8, -122.4)


def test_off_and_unwritable_never_raise(tmp_path):
    write(TrafficLog(None), [SpotRecord(0, "a", "string")])

    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    write(TrafficLog(blocker / "traffic.db"), [SpotRecord(0, "a", "string")])


# --- Through the MCP server ------------------------------------------------


@pytest.fixture
def db(tmp_path, monkeypatch):
    # The decorator is bound to this instance at import, so point it at a temp file.
    path = tmp_path / "traffic.db"
    monkeypatch.setattr(server.TRAFFIC_LOG, "path", path)
    return path


@pytest.fixture
def forecast_ok(monkeypatch):
    async def fake(client, lat, lon, hours):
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
    assert sorted(tool.input_schema["properties"]) == ["hours", "near", "spots"]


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


def test_forecast_failure_keeps_resolution(db, monkeypatch):
    async def fail(client, lat, lon, hours):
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
