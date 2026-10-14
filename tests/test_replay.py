"""Recorded forecasts: what they serve, and what they refuse to serve."""

import asyncio
import json
from datetime import datetime

import httpx
import pytest

from app.audit import TrafficLog
from app.forecast import FORECAST_DAYS, ForecastUnavailable, fetch_forecast, open_meteo_client, request_params
from app.replay import LEGACY_REQUEST, GeocodeRecording, Recording, asked_for, geocode_replay, key_for, write

CRISSY = (37.8043, -122.4658)

PAYLOAD = {
    "current": {
        "time": "2026-10-07T10:30",
        "wind_speed_10m": 3.3,
        "wind_gusts_10m": 3.5,
        "wind_direction_10m": 261.0,
        "temperature_2m": 65.1,
    },
    "hourly": {
        "time": ["2026-10-07T09:00", "2026-10-07T10:00", "2026-10-07T11:00", "2026-10-07T12:00"],
        "wind_speed_10m": [2.0, 3.0, 5.0, 7.0],
        "wind_gusts_10m": [3.0, 4.0, 6.0, 9.0],
        "wind_direction_10m": [260.0, 261.0, 262.0, 263.0],
    },
}


# What the client asks Open-Meteo for now, as a recording keeps it.
TODAYS_REQUEST = asked_for(request_params(*CRISSY))


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "bay-morning.json"
    write(
        path,
        name="bay-morning",
        recorded_at="2026-10-07T17:30:00Z",
        note="10:30 local, light and building",
        responses={key_for(*CRISSY): PAYLOAD},
        requests={key_for(*CRISSY): TODAYS_REQUEST},
    )
    return Recording(path)


def forecast_for(client, lat, lon, hours=6):
    async def go():
        async with client:
            return await fetch_forecast(client, lat, lon, hours, TrafficLog.from_env())

    return asyncio.run(go())


def test_a_recorded_spot_is_served_as_open_meteo_answered_it(recording):
    forecast = forecast_for(httpx.AsyncClient(transport=recording.transport()), *CRISSY)

    assert forecast.current.time == "2026-10-07T10:30"
    assert forecast.current.wind_speed_kt == 3.3
    # The slice still runs: hours start at the recorded "now", not at midnight.
    assert [hour.time for hour in forecast.hourly] == ["2026-10-07T10:00", "2026-10-07T11:00", "2026-10-07T12:00"]
    assert (forecast.available_from, forecast.available_to) == ("2026-10-07T09:00", "2026-10-07T12:00")


def test_the_hours_argument_still_decides_how_much_comes_back(recording):
    forecast = forecast_for(httpx.AsyncClient(transport=recording.transport()), *CRISSY, hours=2)

    assert [hour.time for hour in forecast.hourly] == ["2026-10-07T10:00", "2026-10-07T11:00"]


def test_coordinates_that_were_never_recorded_are_an_error_not_a_live_call(recording):
    with pytest.raises(ForecastUnavailable, match="no forecast recorded for 37.8500,-122.4800"):
        forecast_for(httpx.AsyncClient(transport=recording.transport()), 37.85, -122.48)


def test_a_key_is_the_coordinates_as_they_are_sent():
    assert key_for(37.8043, -122.4658) == "37.8043,-122.4658"
    assert key_for("37.8", "-122.4") == "37.8000,-122.4000"


def test_a_recording_says_what_it_holds(recording):
    assert recording.as_dict() == {
        "name": "bay-morning",
        "recorded_at": "2026-10-07T17:30:00Z",
        "spots": 1,
    }


def test_the_client_only_replays_when_the_environment_says_so(monkeypatch, recording):
    monkeypatch.delenv("FORECAST_REPLAY", raising=False)
    assert isinstance(open_meteo_client(), httpx.AsyncClient)

    monkeypatch.setenv("FORECAST_REPLAY", "off")
    live = open_meteo_client()
    assert not isinstance(live._transport, httpx.MockTransport)

    monkeypatch.setenv("FORECAST_REPLAY", str(recording.path))
    replaying = open_meteo_client()
    assert isinstance(replaying._transport, httpx.MockTransport)


def test_a_recording_round_trips_through_its_file(tmp_path, recording):
    again = Recording(recording.path)

    assert again.payload(*CRISSY) == PAYLOAD
    assert json.loads(recording.path.read_text())["note"] == "10:30 local, light and building"


class Spot:
    def __init__(self, name, lat, lon):
        self.name, self.lat, self.lon = name, lat, lon


def recording_client(handle):
    return httpx.AsyncClient(transport=httpx.MockTransport(handle))


def test_a_recording_run_asks_for_every_spot_and_keys_what_comes_back():
    """The script's own fetching, with the network stood in for."""
    from evals.agent.record_forecasts import record

    asked = []

    def handle(request):
        params = request.url.params
        asked.append(key_for(params.get("latitude"), params.get("longitude")))
        return httpx.Response(200, json=PAYLOAD)

    spots = [Spot("Crissy Field", *CRISSY), Spot("Ocean Beach", 37.7562, -122.5102)]

    responses = asyncio.run(record(spots, TrafficLog.from_env(), recording_client(handle)))

    assert asked == ["37.8043,-122.4658", "37.7562,-122.5102"]
    assert set(responses) == set(asked)
    assert responses["37.8043,-122.4658"] == PAYLOAD


def test_a_spot_open_meteo_refuses_is_skipped_not_fatal():
    from evals.agent.record_forecasts import record

    def handle(request):
        if request.url.params.get("latitude").startswith("37.80"):
            return httpx.Response(500, json={"error": True})
        return httpx.Response(200, json=PAYLOAD)

    spots = [Spot("Crissy", *CRISSY), Spot("OB", 37.7562, -122.5102)]

    responses = asyncio.run(record(spots, TrafficLog.from_env(), recording_client(handle)))

    assert list(responses) == ["37.7562,-122.5102"]


def test_what_is_recorded_can_be_replayed(tmp_path):
    """A recording written by the script is one the transport can serve."""
    from evals.agent.record_forecasts import record

    responses = asyncio.run(
        record(
            [Spot("Crissy Field", *CRISSY)],
            TrafficLog.from_env(),
            recording_client(lambda request: httpx.Response(200, json=PAYLOAD)),
        )
    )
    path = tmp_path / "round-trip.json"
    write(path, name="round-trip", recorded_at="2026-10-07T17:30:00Z", note="", responses=responses,
          requests={key: TODAYS_REQUEST for key in responses})

    forecast = forecast_for(httpx.AsyncClient(transport=Recording(path).transport()), *CRISSY)

    assert forecast.current.time == "2026-10-07T10:30"


# --- A recording answers one request, not any request -------------------------

FIXTURES = __import__("pathlib").Path(__file__).resolve().parents[1] / "evals" / "agent" / "fixtures"


def test_every_kept_recording_answers_what_is_asked_today():
    """Each says what it was recorded for, and that is today's request for all
    the days it covers."""
    kept = sorted(FIXTURES.glob("*.json"))
    assert len(kept) >= 3
    for path in kept:
        recording = Recording(path)
        assert set(recording.requests) == set(recording.responses), path.name
        lat, lon = next(iter(recording.responses)).split(",")
        forecast = forecast_for(httpx.AsyncClient(transport=recording.transport()), float(lat), float(lon))
        assert forecast.hourly, path.name
        days = datetime.fromisoformat(forecast.available_to) - datetime.fromisoformat(forecast.available_from)
        assert days.days == FORECAST_DAYS - 1, path.name


def test_a_recording_from_before_requests_were_kept_is_read_as_two_days_and_refused(tmp_path):
    path = tmp_path / "old.json"
    write(path, name="old", recorded_at="", note="", responses={key_for(*CRISSY): PAYLOAD})

    assert Recording(path).request(*CRISSY) == LEGACY_REQUEST != TODAYS_REQUEST
    with pytest.raises(ForecastUnavailable, match="forecast_days was '2', now '14'"):
        forecast_for(httpx.AsyncClient(transport=Recording(path).transport()), *CRISSY)


def test_a_request_the_recording_was_not_made_for_is_refused_and_says_what_differs(recording, monkeypatch):
    import app.forecast as forecast

    monkeypatch.setattr(forecast, "FORECAST_DAYS", 7)

    with pytest.raises(ForecastUnavailable) as refused:
        forecast_for(httpx.AsyncClient(transport=recording.transport()), *CRISSY)

    assert "recorded for a different request" in str(refused.value)
    assert "forecast_days was '14', now '7'" in str(refused.value)


def test_a_recording_that_kept_its_request_is_held_to_it(tmp_path):
    from app.forecast import request_params

    asked = TODAYS_REQUEST
    path = tmp_path / "week.json"
    write(path, name="week", recorded_at="", note="", responses={key_for(*CRISSY): PAYLOAD},
          requests={key_for(*CRISSY): {**asked, "forecast_days": "7"}})
    recording = Recording(path)

    assert json.loads(path.read_text())["requests"][key_for(*CRISSY)]["forecast_days"] == "7"
    # Recorded for seven days, asked for fourteen.
    with pytest.raises(ForecastUnavailable, match="forecast_days was '7', now '14'"):
        forecast_for(httpx.AsyncClient(transport=recording.transport()), *CRISSY)

    write(path, name="week", recorded_at="", note="", responses={key_for(*CRISSY): PAYLOAD},
          requests={key_for(*CRISSY): asked})
    assert forecast_for(httpx.AsyncClient(transport=Recording(path).transport()), *CRISSY).hourly


def test_a_new_recording_keeps_what_each_response_was_asked_for():
    from evals.agent.record_forecasts import requests_for

    kept = requests_for(["37.8043,-122.4658", "37.7562,-122.5102"])

    assert set(kept) == {"37.8043,-122.4658", "37.7562,-122.5102"}
    assert kept["37.8043,-122.4658"] == TODAYS_REQUEST
    assert "latitude" not in kept["37.8043,-122.4658"]


# --- Geocodes ------------------------------------------------------------------

SAUSALITO = {"results": [{"name": "Sausalito", "latitude": 37.85909, "longitude": -122.48525,
                          "feature_code": "PPL", "admin1": "California"}]}


@pytest.fixture
def names(tmp_path):
    path = tmp_path / "names.json"
    path.write_text(json.dumps({"Sausalito": SAUSALITO, "Nowhere At All": {}}))
    return path


def geocode(recording, name):
    from app.geocode import OpenMeteoGeocoder

    geocoder = OpenMeteoGeocoder(TrafficLog(None), httpx.AsyncClient(transport=recording.transport()))
    return asyncio.run(geocoder.geocode(name))


def test_a_recorded_name_is_answered_as_open_meteo_answered_it(names):
    recording = GeocodeRecording(names)

    [found] = geocode(recording, "Sausalito")
    [again] = geocode(recording, "  sausalito ")

    assert (found.name, found.lat, found.lon, found.area) == ("Sausalito", 37.85909, -122.48525, "California")
    assert again == found
    assert recording.unrecorded == []


def test_a_name_with_no_recording_is_an_unknown_place_not_an_error(names):
    recording = GeocodeRecording(names)

    assert geocode(recording, "Linda Mar") == ()
    assert geocode(recording, "Linda Mar") == ()
    # A name recorded as unknown is a fact that was pinned; this one was never asked.
    assert geocode(recording, "Nowhere At All") == ()
    assert recording.unrecorded == ["Linda Mar"]


def test_geocoding_is_replayed_whenever_forecasts_are(monkeypatch, names, recording):
    monkeypatch.delenv("FORECAST_REPLAY", raising=False)
    monkeypatch.setenv("GEOCODE_REPLAY", str(names))
    assert geocode_replay() is None

    monkeypatch.setenv("FORECAST_REPLAY", str(recording.path))
    assert "sausalito" in geocode_replay().responses

    # With no geocode recording named, a replay knows no places. It still
    # does not go and ask.
    monkeypatch.delenv("GEOCODE_REPLAY")
    assert geocode_replay().responses == {}
    monkeypatch.setenv("FORECAST_REPLAY", "off")
    assert geocode_replay() is None


def test_a_replayed_tool_call_opens_no_connection(monkeypatch, names):
    """Known spots, a geocoded name and an unknown one, with the network taken
    away: a replayed run that reaches the internet is not a replayed run."""
    import socket

    import app.server as server

    def refuse(*args, **kwargs):
        raise AssertionError(f"a replayed call tried to reach the network: {args[:2]}")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setenv("FORECAST_REPLAY", str(sorted(FIXTURES.glob("*.json"))[0]))
    monkeypatch.setenv("GEOCODE_REPLAY", str(names))

    response = asyncio.run(
        server.get_wind_forecast(
            spots=["Crissy Field", "Sausalito", "Linda Mar"],
            near=server.NearHint(lat=37.8, lon=-122.45),
        )
    )

    known, geocoded, unknown = response.forecasts
    assert known.forecast is not None and known.forecast.hourly
    assert geocoded.match_type == "geocoded" and (geocoded.lat, geocoded.lon) == (37.85909, -122.48525)
    assert unknown.lat is None and "Couldn't resolve" in unknown.error


def test_recording_geocodes_saves_each_response_as_it_came_and_merges(tmp_path):
    from evals.agent.record_geocodes import record, save

    asked = []

    def handle(request):
        asked.append(dict(request.url.params))
        return httpx.Response(200, json=SAUSALITO if request.url.params["name"] == "Sausalito" else {"generationtime_ms": 0.1})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            return await record(["Sausalito", "Brickyard Cove"], client)

    path = tmp_path / "geocode" / "names.json"
    save(path, {"rio vista": {"results": []}})
    save(path, asyncio.run(go()))

    assert [each["name"] for each in asked] == ["Sausalito", "Brickyard Cove"]
    assert asked[0]["count"] == "20"
    saved = json.loads(path.read_text())
    assert list(saved) == ["Brickyard Cove", "rio vista", "Sausalito"]
    assert saved["Sausalito"] == SAUSALITO
    assert geocode(GeocodeRecording(path), "Brickyard Cove") == ()


# --- Asking the tool about a time ----------------------------------------------

STRONG = FIXTURES / "2026-05-17-bay-strong-afternoon.json"   # "now" is 2026-05-17T11:30 in the Bay


@pytest.fixture
def strong(monkeypatch):
    monkeypatch.setenv("FORECAST_REPLAY", str(STRONG))
    monkeypatch.setenv("GEOCODE_REPLAY", "off")
    import app.server as server

    return server


def test_the_tool_answers_for_tomorrow_morning_when_asked_from_there(strong):
    response = asyncio.run(strong.get_wind_forecast(spots=["Sherman Island"], start="2026-05-18T08:00", hours=4))

    [spot] = response.forecasts
    assert [row.time for row in spot.forecast.hourly] == [
        "2026-05-18T08:00", "2026-05-18T09:00", "2026-05-18T10:00", "2026-05-18T11:00"]
    assert spot.forecast.current.time == "2026-05-17T11:30"
    assert (spot.forecast.available_from, spot.forecast.available_to) == ("2026-05-17T00:00", "2026-05-30T23:00")


def test_a_bare_date_starts_at_the_beginning_of_that_day_and_no_start_means_now(strong):
    dated = asyncio.run(strong.get_wind_forecast(spots=["Coyote Point"], start="2026-05-18", hours=2))
    now = asyncio.run(strong.get_wind_forecast(spots=["Coyote Point"], hours=2))

    assert [row.time for row in dated.forecasts[0].forecast.hourly] == ["2026-05-18T00:00", "2026-05-18T01:00"]
    assert [row.time for row in now.forecasts[0].forecast.hourly] == ["2026-05-17T11:00", "2026-05-17T12:00"]


def test_the_tool_takes_tomorrow_morning_in_those_words(strong):
    """Each spot reads the words against its own clock, with no date from the caller."""
    response = asyncio.run(strong.get_wind_forecast(spots=["Sherman Island", "Lake Garda"], start="tomorrow morning", hours=3))

    bay, garda = response.forecasts
    assert [row.time for row in bay.forecast.hourly] == ["2026-05-18T06:00", "2026-05-18T07:00", "2026-05-18T08:00"]
    assert garda.forecast.hourly[0].time[11:] == "06:00"
    assert garda.forecast.hourly[0].time[:10] > garda.forecast.current.time[:10]


def test_a_time_beyond_the_data_returns_no_rows_and_says_where_the_data_ends(strong):
    response = asyncio.run(strong.get_wind_forecast(spots=["Coyote Point"], start="2026-06-02", hours=6))

    [spot] = response.forecasts
    assert spot.error is None and spot.forecast.hourly == ()
    assert spot.forecast.available_to == "2026-05-30T23:00"
    assert "2026-05-30T23:00" in spot.forecast.no_data


def test_a_start_the_tool_cannot_read_is_an_error_the_model_can_act_on(strong):
    from mcp.client import Client

    async def call(arguments):
        async with Client(strong.mcp) as client:
            return await client.call_tool("get_wind_forecast", arguments)

    refused = asyncio.run(call({"spots": ["Coyote Point"], "start": "in three days"}))
    served = asyncio.run(call({"spots": ["Coyote Point"], "start": "2026-05-17T18:00", "hours": 1}))

    assert refused.is_error
    assert "local date" in refused.content[0].text and "tomorrow 08:00" in refused.content[0].text
    [row] = served.structured_content["forecasts"][0]["forecast"]["hourly"]
    assert row["time"] == "2026-05-17T18:00"
    assert served.structured_content["forecasts"][0]["forecast"]["available_to"] == "2026-05-30T23:00"


def test_the_weekend_is_asked_for_in_that_word_and_dated_at_each_spot(strong):
    """The recording is a Sunday in the Bay, so the weekend there is what is
    left of today: the daytime hours still to come, each saying its day."""
    response = asyncio.run(strong.get_wind_forecast(spots=["Coyote Point"], start="this weekend", hours=1))

    rows = response.forecasts[0].forecast.hourly
    assert response.forecasts[0].forecast.current.day == "Sun"
    assert [row.time for row in rows] == [f"2026-05-17T{hour}:00" for hour in range(11, 21)]
    assert {row.day for row in rows} == {"Sun"}
    period = response.forecasts[0].forecast.period
    assert "today only, Sun 2026-05-17" in period and "Saturday has passed" in period


def test_a_weekday_and_a_week_are_asked_for_by_name(strong):
    saturday = asyncio.run(strong.get_wind_forecast(spots=["Coyote Point"], start="saturday 14:00", hours=2))
    next_week = asyncio.run(strong.get_wind_forecast(spots=["Coyote Point"], start="next week"))

    assert [(row.time, row.day) for row in saturday.forecasts[0].forecast.hourly] == [
        ("2026-05-23T14:00", "Sat"), ("2026-05-23T15:00", "Sat")]
    rows = next_week.forecasts[0].forecast.hourly
    # Monday to Sunday, thirteen daytime hours of each.
    assert (rows[0].time, rows[-1].time, len(rows)) == ("2026-05-18T08:00", "2026-05-24T20:00", 7 * 13)
    assert [row.day for row in rows[::13]] == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert next_week.forecasts[0].forecast.period == "Next week at this spot is Mon 2026-05-18 to Sun 2026-05-24."
    # A moment is not a stretch of days, and has nothing to say about one.
    assert saturday.forecasts[0].forecast.period is None


def test_the_chat_page_passes_start_through_too(strong):
    response = asyncio.run(strong._chat_forecast(spots=["Coyote Point"], start="2026-05-17T18:00", hours=1))

    assert [row.time for row in response.forecasts[0].forecast.hourly] == ["2026-05-17T18:00"]


def test_the_tool_tells_the_model_how_time_works():
    import app.server as server

    [tool] = asyncio.run(server.mcp.list_tools())

    for said in ("LOCAL TO THAT SPOT", "`start`", "TWO WEEKS", "available_to", "current.time", "weekend", "saturday"):
        assert said in tool.description, said
    assert tool.input_schema["properties"]["hours"]["default"] == server.DEFAULT_HOURS == 6
    assert "start" not in tool.input_schema.get("required", [])
    forecast = tool.output_schema["$defs"]["Forecast"]["properties"]
    assert {"available_from", "available_to"} <= set(forecast)


def test_how_many_hours_come_back_by_default_is_a_setting():
    import subprocess
    import sys

    program = (
        "import asyncio, app.server as s;"
        "[t] = asyncio.run(s.mcp.list_tools());"
        "print(s.DEFAULT_HOURS, t.input_schema['properties']['hours']['default'])"
    )
    env = {"PATH": "", "CHAT_LOG": "off", "TRAFFIC_LOG": "off", "FORECAST_DEFAULT_HOURS": "12"}
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env=env,
                          cwd=FIXTURES.parents[2])

    assert done.stdout.split() == ["12", "12"], done.stderr[-400:]

