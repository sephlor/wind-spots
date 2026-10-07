"""Recorded forecasts: what they serve, and what they refuse to serve."""

import asyncio
import json

import httpx
import pytest

from app.audit import TrafficLog
from app.forecast import ForecastUnavailable, fetch_forecast, open_meteo_client
from app.replay import Recording, key_for, write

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


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "bay-morning.json"
    write(
        path,
        name="bay-morning",
        recorded_at="2026-10-07T17:30:00Z",
        note="10:30 local, light and building",
        responses={key_for(*CRISSY): PAYLOAD},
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
    assert [hour.time for hour in forecast.hourly] == ["10:00", "11:00", "12:00"]


def test_the_hours_argument_still_decides_how_much_comes_back(recording):
    forecast = forecast_for(httpx.AsyncClient(transport=recording.transport()), *CRISSY, hours=2)

    assert [hour.time for hour in forecast.hourly] == ["10:00", "11:00"]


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
