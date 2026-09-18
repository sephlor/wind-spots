"""
Test forecast client with offline MockTransport.
"""

import asyncio
import json
import pathlib
import sqlite3

import httpx
import pytest

from app.audit import TrafficLog
from app.forecast import (
    FORECAST_DAYS,
    OPEN_METEO_URL,
    TIMEOUT_SECONDS,
    CurrentConditions,
    Forecast,
    ForecastUnavailable,
    HourlyPoint,
    compass,
    fetch_forecast,
)

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "open_meteo_crissy.json"
PAYLOAD = json.loads(FIXTURE.read_text(encoding="utf-8"))

LAT, LON = 37.8043, -122.4658

# The fixture's "now". Hourly runs 00:00..23:00 across two days, so a slice
# that started at index 0 would return 00:00 and pass a naive length check.
CURRENT_HOUR = "14:00"
FIRST_SLOT_AFTER_NOW = "14:00"

NO_LOG = TrafficLog(None)


def _run(client_handler, lat=LAT, lon=LON, hours=6, log=NO_LOG):
    """Drive fetch_forecast against a mock transport and return the Forecast."""

    async def go():
        transport = httpx.MockTransport(client_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await fetch_forecast(client, lat, lon, hours, log)

    return asyncio.run(go())


def rows(path, sql, *params):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(sql, params)]
    finally:
        conn.close()


def _ok(request):
    return httpx.Response(200, json=PAYLOAD)


# --- compass ---------------------------------------------------------------

@pytest.mark.parametrize(
    "degrees, expected",
    [
        (0, "N"), (22.5, "NNE"), (45, "NE"), (90, "E"), (135, "SE"),
        (180, "S"), (225, "SW"), (270, "W"), (315, "NW"),
        (359, "N"),
        (360, "N"),
        (247, "WSW"),
    ],
)
def test_compass_labels(degrees, expected):
    assert compass(degrees) == expected


def test_compass_covers_the_whole_circle():
    assert {compass(d) for d in range(0, 360)} == set(
        ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
         "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    )


# --- the happy path --------------------------------------------------------

def test_returns_a_forecast_of_frozen_dataclasses():
    forecast = _run(_ok)
    assert isinstance(forecast, Forecast)
    assert isinstance(forecast.current, CurrentConditions)
    assert all(isinstance(point, HourlyPoint) for point in forecast.hourly)

    with pytest.raises(Exception):  # frozen -- assignment must fail
        forecast.current.wind_speed_kt = 0


def test_current_conditions_are_parsed():
    current = _run(_ok).current
    assert current.time == "2026-08-27T14:00"
    assert current.wind_speed_kt == 18.6
    assert current.wind_gusts_kt == 24.3
    assert current.wind_direction_deg == 247.0
    assert current.temperature_f == 64.8


def test_hourly_starts_at_the_first_hour_at_or_after_now():
    """The slice this whole module gets wrong if you take index 0: the payload
    begins at local midnight, and the answer has to begin now."""
    forecast = _run(_ok)
    assert forecast.hourly[0].time == FIRST_SLOT_AFTER_NOW
    assert forecast.hourly[0].time != "00:00"


def test_hourly_runs_forward_in_whole_hours():
    forecast = _run(_ok, hours=6)
    assert [point.time for point in forecast.hourly] == [
        "14:00", "15:00", "16:00", "17:00", "18:00", "19:00",
    ]


def test_hours_argument_bounds_the_slice():
    assert len(_run(_ok, hours=1).hourly) == 1
    assert len(_run(_ok, hours=12).hourly) == 12


def test_asking_past_the_end_of_the_payload_returns_what_exists():
    """No crash for asking for more hours than the forecast covers."""
    forecast = _run(_ok, hours=500)
    assert 0 < len(forecast.hourly) < 500


def test_compass_point_follows_the_direction():
    forecast = _run(_ok)
    assert forecast.current.wind_direction_compass == "WSW"
    for point in forecast.hourly:
        assert point.wind_direction_compass == compass(point.wind_direction_deg)


# --- the locked params -----------------------------------------------------

def test_request_params_are_locked():
    """These four decide the units and the clock of every answer. A silent
    change to any of them mislabels data rather than failing loudly."""
    seen = {}

    def capture(request):
        seen.update(request.url.params)
        seen["_url"] = str(request.url).split("?")[0]
        return httpx.Response(200, json=PAYLOAD)

    _run(capture)

    assert seen["_url"] == OPEN_METEO_URL
    assert seen["wind_speed_unit"] == "kn"
    assert seen["temperature_unit"] == "fahrenheit"
    assert seen["timezone"] == "auto"
    assert seen["forecast_days"] == str(FORECAST_DAYS)
    assert seen["latitude"] == str(LAT)
    assert seen["longitude"] == str(LON)


def test_every_call_carries_the_timeout():
    seen = {}

    def capture(request):
        seen["timeout"] = request.extensions.get("timeout")
        return httpx.Response(200, json=PAYLOAD)

    _run(capture)
    assert set(seen["timeout"].values()) == {TIMEOUT_SECONDS}


# --- the one exception -----------------------------------------------------

def _message(handler):
    with pytest.raises(ForecastUnavailable) as caught:
        _run(handler)
    return str(caught.value)


def test_timeout_becomes_forecast_unavailable():
    def timeout(request):
        raise httpx.ReadTimeout("too slow", request=request)

    assert "timed out" in _message(timeout).lower()


def test_rate_limiting_says_so():
    """429 gets its own wording."""
    message = _message(lambda request: httpx.Response(429, json={}))
    assert "rate-limit" in message.lower()


@pytest.mark.parametrize("status", [400, 404, 500, 503])
def test_non_2xx_becomes_forecast_unavailable(status):
    message = _message(lambda request: httpx.Response(status, json={}))
    assert str(status) in message


def test_unparseable_body_becomes_forecast_unavailable():
    message = _message(lambda request: httpx.Response(200, text="<html>nope</html>"))
    assert "parse" in message.lower()


def test_wellformed_json_of_the_wrong_shape_becomes_forecast_unavailable():
    message = _message(lambda request: httpx.Response(200, json={"unexpected": True}))
    assert "parse" in message.lower()


def test_a_transport_error_becomes_forecast_unavailable():
    def unreachable(request):
        raise httpx.ConnectError("no route to host", request=request)

    assert "Open-Meteo" in _message(unreachable)


def test_every_failure_is_the_same_exception_type():
    """One exception type is the contract the server glue relies on to isolate
    errors per spot. A second one would leak past it."""
    handlers = [
        lambda request: httpx.Response(500, json={}),
        lambda request: httpx.Response(200, text="not json"),
        lambda request: httpx.Response(200, json={"unexpected": True}),
    ]
    for handler in handlers:
        with pytest.raises(ForecastUnavailable):
            _run(handler)


# --- external call logging --------------------------------------------

def test_a_successful_call_is_logged(tmp_path):
    db = tmp_path / "traffic.db"
    _run(_ok, log=TrafficLog(db))

    [call] = rows(db, "SELECT * FROM external_api_calls")
    assert (call["provider"], call["purpose"]) == ("open-meteo", "forecast")
    assert call["status"] == "ok"
    assert call["http_status"] == 200
    assert (call["lat"], call["lon"]) == (LAT, LON)
    assert call["error"] is None
    assert call["duration_ms"] >= 0


def _failed_call(tmp_path, handler):
    """Run `handler` against a fresh db and return the logged row."""
    db = tmp_path / "traffic.db"
    with pytest.raises(ForecastUnavailable):
        _run(handler, log=TrafficLog(db))
    [call] = rows(db, "SELECT * FROM external_api_calls")
    return call


def test_a_timeout_is_logged(tmp_path):
    def timeout(request):
        raise httpx.ReadTimeout("too slow", request=request)

    call = _failed_call(tmp_path, timeout)
    assert (call["status"], call["http_status"], call["error"]) == ("error", None, "timeout")


def test_rate_limiting_is_logged(tmp_path):
    call = _failed_call(tmp_path, lambda request: httpx.Response(429, json={}))
    assert (call["status"], call["http_status"], call["error"]) == ("error", 429, "rate_limited")


def test_a_non_2xx_status_is_logged(tmp_path):
    call = _failed_call(tmp_path, lambda request: httpx.Response(500, json={}))
    assert (call["status"], call["http_status"], call["error"]) == ("error", 500, "http_error")


def test_a_transport_error_is_logged(tmp_path):
    def unreachable(request):
        raise httpx.ConnectError("no route to host", request=request)

    call = _failed_call(tmp_path, unreachable)
    assert (call["status"], call["http_status"], call["error"]) == ("error", None, "transport_error")


def test_an_unparseable_response_is_logged(tmp_path):
    call = _failed_call(tmp_path, lambda request: httpx.Response(200, text="not json"))
    assert (call["status"], call["http_status"], call["error"]) == ("error", 200, "unparseable_response")
