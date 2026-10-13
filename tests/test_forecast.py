"""
Test forecast client with offline MockTransport.
"""

import asyncio
import json
import pathlib
from datetime import datetime

import httpx
import pytest
from conftest import rows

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
FIRST_SLOT_AFTER_NOW = "2026-08-27T14:00"

NO_LOG = TrafficLog(None)


def _run(client_handler, lat=LAT, lon=LON, hours=6, log=NO_LOG, start=None):
    """Drive fetch_forecast against a mock transport and return the Forecast."""

    async def go():
        transport = httpx.MockTransport(client_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await fetch_forecast(client, lat, lon, hours, log, start)

    return asyncio.run(go())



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
    assert forecast.hourly[0].time != "2026-08-27T00:00"


def test_hourly_runs_forward_in_whole_hours():
    forecast = _run(_ok, hours=6)
    assert [point.time for point in forecast.hourly] == [
        "2026-08-27T14:00", "2026-08-27T15:00", "2026-08-27T16:00",
        "2026-08-27T17:00", "2026-08-27T18:00", "2026-08-27T19:00",
    ]


# --- which day a row belongs to, and which hours can be asked for -------------


def test_a_row_says_which_day_it_is_so_tomorrow_cannot_be_read_as_today():
    """Sliced to "HH:MM", tomorrow's 08:00 was the same text as today's, and a
    window that crossed midnight read as one day that ran backwards."""
    forecast = _run(_ok, hours=24)
    stamps = [point.time for point in forecast.hourly]

    assert stamps[0] == "2026-08-27T14:00" and stamps[-1] == "2026-08-28T13:00"
    assert stamps[9:11] == ["2026-08-27T23:00", "2026-08-28T00:00"]
    assert len(set(stamps)) == 24
    assert stamps == sorted(stamps)


@pytest.mark.parametrize(
    "start, first",
    [
        ("2026-08-28T08:00", "2026-08-28T08:00"),   # tomorrow morning
        ("2026-08-27T18:00", "2026-08-27T18:00"),   # 6 pm today
        ("2026-08-28T00:00", "2026-08-28T00:00"),   # a bare date, as parse_start hands it on
        ("2026-08-27T09:00", "2026-08-27T09:00"),   # earlier today: the data has it, so it is given
        ("2026-08-28T08:40", "2026-08-28T08:00"),   # the hour a moment falls in, as "now" is treated
    ],
)
def test_start_says_where_the_rows_begin(start, first):
    forecast = _run(_ok, hours=3, start=start)

    assert forecast.hourly[0].time == first
    assert len(forecast.hourly) == 3


def test_a_window_past_the_end_of_the_data_comes_back_short_and_one_beyond_it_empty():
    late = _run(_ok, hours=6, start="2026-08-28T21:00")
    beyond = _run(_ok, hours=6, start="2026-08-30T08:00")
    before = _run(_ok, hours=2, start="2026-08-20T08:00")

    assert [point.time for point in late.hourly] == ["2026-08-28T21:00", "2026-08-28T22:00", "2026-08-28T23:00"]
    assert beyond.hourly == ()
    # A day before the data begins is a day there is nothing for, the same as
    # one after it ends: no rows, rather than the earliest ones there are.
    assert before.hourly == ()
    assert (before.available_from, before.current.time) == ("2026-08-27T00:00", "2026-08-27T14:00")


def test_a_forecast_says_which_hours_there_is_data_for_whatever_was_asked():
    """What lets "is it windy on Friday" be answered "my data ends Friday at
    23:00" or "it ends Thursday" instead of with a guess."""
    for forecast in (_run(_ok), _run(_ok, hours=1), _run(_ok, start="2026-08-30T08:00")):
        assert (forecast.available_from, forecast.available_to) == ("2026-08-27T00:00", "2026-08-28T23:00")


@pytest.mark.parametrize(
    "given, read",
    [
        (None, None),
        ("", None),
        ("2026-08-28", "2026-08-28T00:00"),
        ("2026-08-28T08:00", "2026-08-28T08:00"),
        ("2026-08-28 08:00", "2026-08-28T08:00"),
        ("2026-08-28T08:00:30", "2026-08-28T08:00"),
        (" 2026-08-28T8:00 ".replace("T8", "T08"), "2026-08-28T08:00"),
    ],
)
def test_start_is_read_as_a_local_date_or_date_and_time(given, read):
    from app.forecast import parse_start

    assert parse_start(given) == read


@pytest.mark.parametrize("given", ["2026-13-40", "next friday", "in three days", "25:00", "tomorrow 8am",
                                   "2026-08-28T08:00Z", "2026-08-28T08:00+02:00"])
def test_a_start_that_cannot_be_read_is_refused_with_what_is_accepted(given):
    from app.forecast import parse_start

    with pytest.raises(ValueError, match='"today", "tomorrow" or a weekday.*local date'):
        parse_start(given)


@pytest.mark.parametrize(
    "given, first",
    [
        ("tomorrow", "2026-08-28T00:00"),
        ("tomorrow 08:00", "2026-08-28T08:00"),
        ("tomorrowT08:00", "2026-08-28T08:00"),
        ("Tomorrow morning", "2026-08-28T06:00"),
        ("tomorrow afternoon", "2026-08-28T12:00"),
        ("18:00", "2026-08-27T18:00"),
        ("today 18:00", "2026-08-27T18:00"),
        ("todayT18:00", "2026-08-27T18:00"),
        ("evening", "2026-08-27T17:00"),
        ("today", "2026-08-27T14:00"),           # today on its own is now
        ("9:00", "2026-08-27T09:00"),
    ],
)
def test_start_can_name_the_day_since_a_caller_does_not_know_the_date(given, first):
    """Asked about tomorrow morning, a model with no clock guessed a date and
    got the year wrong. Named days are read against the spot's own time."""
    from app.forecast import parse_start

    forecast = _run(_ok, hours=2, start=parse_start(given))

    assert forecast.hourly[0].time == first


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


def _timeout(request):
    raise httpx.ReadTimeout("too slow", request=request)


def _unreachable(request):
    raise httpx.ConnectError("no route to host", request=request)


@pytest.mark.parametrize(
    "handler, http_status, error",
    [
        pytest.param(_timeout, None, "timeout", id="timeout"),
        pytest.param(lambda request: httpx.Response(429, json={}), 429, "rate_limited", id="rate-limited"),
        pytest.param(lambda request: httpx.Response(500, json={}), 500, "http_error", id="non-2xx"),
        pytest.param(_unreachable, None, "transport_error", id="transport-error"),
        pytest.param(
            lambda request: httpx.Response(200, text="not json"), 200, "unparseable_response", id="unparseable"
        ),
    ],
)
def test_a_failed_call_is_logged(tmp_path, handler, http_status, error):
    db = tmp_path / "traffic.db"
    with pytest.raises(ForecastUnavailable):
        _run(handler, log=TrafficLog(db))

    [call] = rows(db, "SELECT * FROM external_api_calls")
    assert (call["status"], call["http_status"], call["error"]) == ("error", http_status, error)


@pytest.mark.parametrize("start", ["2023-10-06T08:00", "2099-01-01T00:00"])
def test_a_start_outside_the_data_says_so(start):
    forecast = _run(_ok, start=start)

    assert forecast.hourly == ()
    assert forecast.available_from in forecast.no_data
    assert forecast.available_to in forecast.no_data


def test_a_start_inside_the_data_has_nothing_to_explain():
    forecast = _run(_ok, start="+1dT00:00")

    assert forecast.hourly
    assert forecast.no_data is None


@pytest.mark.parametrize("given, now, stamp", [
    ("saturday", "2026-10-07T11:30", "2026-10-10T00:00"),            # a Wednesday: three days on
    ("Sat 14:00", "2026-10-07T11:30", "2026-10-10T14:00"),
    ("sunday afternoon", "2026-10-07T11:30", "2026-10-11T12:00"),
    ("this saturday", "2026-10-10T09:00", "2026-10-10T00:00"),       # on the day itself, it is today
    ("wed", "2026-10-08T09:00", "2026-10-14T00:00"),                 # yesterday's name is next week's
])
def test_a_weekday_is_the_next_one_at_the_spot(given, now, stamp):
    from app.forecast import parse_start, resolve_start

    assert resolve_start(parse_start(given), now) == stamp


@pytest.mark.parametrize("given, now, days", [
    ("this weekend", "2026-10-07T11:30", ("2026-10-10", "2026-10-11")),   # Wednesday
    ("weekend", "2026-10-10T09:00", ("2026-10-10", "2026-10-11")),        # Saturday: it has begun
    ("weekend", "2026-10-11T09:00", ("2026-10-11", "2026-10-11")),        # Sunday: what is left of it
    ("this week", "2026-10-07T11:30", ("2026-10-07", "2026-10-11")),
    ("next week", "2026-10-07T11:30", ("2026-10-12", "2026-10-18")),
    ("next week", "2026-10-12T09:00", ("2026-10-19", "2026-10-25")),      # Monday: the furthest it reaches
])
def test_a_stretch_of_days_is_dated_at_the_spot(given, now, days):
    from app.forecast import parse_start, resolve_range

    assert resolve_range(parse_start(given), now) == days
    assert resolve_range(parse_start("saturday"), now) is None


def test_next_week_is_always_inside_what_is_asked_for():
    from app.forecast import resolve_range

    for day in range(12, 19):                                             # a Monday to a Sunday
        today = f"2026-10-{day}"
        last = datetime.fromisoformat(resolve_range("~nextweek", today + "T09:00")[1])
        assert (last - datetime.fromisoformat(today)).days < FORECAST_DAYS


@pytest.mark.parametrize("start, now, said", [
    ("~weekend", "2026-10-07T11:30", "The weekend at this spot is Sat 2026-10-10 and Sun 2026-10-11."),
    ("~weekend", "2026-10-10T09:00", "The weekend at this spot is today and tomorrow, Sat 2026-10-10 and Sun 2026-10-11."),
    ("~weekend", "2026-10-11T09:00", "Saturday has passed"),
    ("~week", "2026-10-07T11:30", "This week at this spot runs from today, Wed 2026-10-07, to Sun 2026-10-11."),
    ("~week", "2026-10-11T09:00", 'Ask for "next week"'),
    ("~nextweek", "2026-10-07T11:30", "Next week at this spot is Mon 2026-10-12 to Sun 2026-10-18."),
])
def test_a_stretch_of_days_says_which_days_it_came_to(start, now, said):
    from app.forecast import describe_range

    assert said in describe_range(start, now)
