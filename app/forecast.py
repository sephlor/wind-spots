"""
Get wind forecasts for lat/long from Open-Meteo.
"""

import os
import re
from datetime import datetime, timedelta
from typing import Annotated

import httpx
from pydantic import Field

from app.audit import TrafficLog
from app.models import response_dataclass
from app.ratelimit import BudgetExhausted, DailyBudget
from app.replay import Recording, replay_path

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

TIMEOUT_SECONDS = 10.0

# Open-Meteo's free tier allows 10,000 calls a day; being blocked breaks the
# service for everyone, so stop well short of it.
DAILY_CALL_BUDGET = int(os.environ.get("OPEN_METEO_DAILY_BUDGET", "6000"))
_BUDGET = DailyBudget(DAILY_CALL_BUDGET, name="Open-Meteo forecasts")

# Two weeks from local midnight today, which is as far as "next week" can
# reach from any day of this one. It is the whole of what can be answered: a
# question about any hour outside it has no data behind it. Every request asks
# for all of it and the hours wanted are picked out here, because which dates
# those are is only known once the answer says what day it is at the spot.
FORECAST_DAYS = 14

# How a moment is written everywhere a forecast names one: local to the spot,
# to the minute, with its date.
STAMP = "%Y-%m-%dT%H:%M"

ATTRIBUTION = "Weather data by Open-Meteo.com, CC BY 4.0 (https://open-meteo.com)"

COMPASS_POINTS = (
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
)


def compass(degrees: float) -> str:
    """
    Convert degrees to a 16-point compass label.
    """
    return COMPASS_POINTS[round(degrees / 22.5) % 16]


class ForecastUnavailable(Exception):
    """
    The forecast could not be fetched or understood for these coordinates.
    """


DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def day_of(stamp: str) -> str:
    """The day of the week a local stamp falls on, as "Sat"."""
    return DAY_NAMES[datetime.strptime(stamp[:10], "%Y-%m-%d").weekday()]


@response_dataclass(frozen=True)
class CurrentConditions:
    time: str
    # Which day of the week `time` is. A reader handed only a date gets the
    # day wrong, and then "Saturday" is the wrong rows.
    day: str
    wind_speed_kt: float
    wind_gusts_kt: float
    wind_direction_deg: float
    wind_direction_compass: str
    temperature_f: float


@response_dataclass(frozen=True)
class HourlyPoint:
    # "YYYY-MM-DDTHH:MM", local to the spot. The date is part of it: 08:00
    # tomorrow and 08:00 today are different rows and have to read differently.
    time: str
    day: str
    wind_speed_kt: float
    wind_gusts_kt: float
    wind_direction_deg: float
    wind_direction_compass: str


@response_dataclass(frozen=True)
class Forecast:
    current: CurrentConditions
    hourly: tuple[HourlyPoint, ...]
    # The first and last hour there is any data for, local to the spot. `hourly`
    # is a slice of this; a time outside it cannot be answered at all, and
    # saying so is the only honest answer.
    available_from: str
    available_to: str
    # Why `hourly` is empty, when it is because `start` fell outside the data.
    # Empty rows on their own read as nothing to report, and `current` sitting
    # beside them gets passed off as the answer for the time asked about.
    no_data: Annotated[str | None, Field(exclude_if=lambda value: value is None)] = None
    # Which days a stretch asked for by name came to at this spot. Asked on a
    # Sunday the weekend is the rest of today, and rows for one day handed
    # over without a word get read out as two.
    period: Annotated[str | None, Field(exclude_if=lambda value: value is None)] = None


# A caller does not know what day it is where the spot is. Asked about
# "tomorrow morning" or "this weekend" it can only guess a date, and guesses
# the wrong year. So `start` also takes the words a person would use, and they
# are turned into dates here, against the spot's own clock.
DAYS = {"today": 0, "tomorrow": 1}
WEEKDAYS = {
    "mon": 0, "monday": 0, "tue": 1, "tues": 1, "tuesday": 1, "wed": 2, "wednesday": 2,
    "thu": 3, "thur": 3, "thurs": 3, "thursday": 3, "fri": 4, "friday": 4,
    "sat": 5, "saturday": 5, "sun": 6, "sunday": 6,
}
PARTS_OF_DAY = {"morning": "06:00", "afternoon": "12:00", "evening": "17:00", "night": "20:00"}
RELATIVE = re.compile(
    r"(?:(?:this\s+)?(?P<day>today|tomorrow|" + "|".join(sorted(WEEKDAYS, key=len, reverse=True)) + r")"
    r"(?:\s+(?:at\s+)?|[t,]\s*(?=\d)|$))?"
    r"(?:(?P<part>morning|afternoon|evening|night)|(?P<clock>\d{1,2}:\d{2}))?",
    re.IGNORECASE,
)

# A stretch of days rather than a moment. Asked for one of these, the rows are
# every daytime hour in it, and `hours` is not used.
RANGES = {
    "weekend": "weekend", "this weekend": "weekend", "the weekend": "weekend",
    "week": "week", "this week": "week", "the week": "week",
    "next week": "nextweek",
}

# The hours of a day worth a row when a whole stretch of days is asked for:
# nobody rides at 3 am, and a week of every hour is more than is ever read.
DAYTIME = (8, 20)

ACCEPTED = (
    '"today", "tomorrow" or a weekday ("saturday"), optionally with a time or part of the day '
    '("tomorrow 08:00", "saturday afternoon", "18:00"); "weekend", "this week" or "next week" for '
    'the whole of it; or a local date or date and time ("2026-05-18", "2026-05-18T08:00")'
)


def parse_start(value: str | None) -> str | None:
    """A caller's `start`, checked and put in one form, or None for "now".

    Takes a local date ("2026-05-18", the start of that day), a local date and
    time ("2026-05-18T08:00", or with a space), or a day by name with an
    optional time or part of the day: "tomorrow", "tomorrow 08:00", "today
    18:00", "saturday", "sat 14:00", "sunday afternoon", and a bare "18:00" or
    "evening" for today. It also takes a stretch of days by name: "weekend",
    "this week", "next week".

    None of the named forms can be dated here, since what day it is depends on
    the spot. They come back as "+<days>dT<HH:MM>" for today and tomorrow,
    "@<weekday>T<HH:MM>" for a weekday, counted from Monday as 0, and
    "~<range>" for a stretch of days, to be dated by `resolve_start` and
    `resolve_range` once the spot's own time is known. "today" on its own is
    now.

    It is local to whichever spot it is applied to, so it carries no zone, and
    one that names a zone is refused rather than quietly read as local. Raises
    ValueError saying what is accepted.
    """
    text = " ".join(str(value).split()) if value is not None else ""
    if not text:
        return None
    if text.lower() in RANGES:
        return "~" + RANGES[text.lower()]
    named = RELATIVE.fullmatch(text)
    if named and (named["day"] or named["part"] or named["clock"]):
        day = (named["day"] or "today").lower()
        clock = PARTS_OF_DAY.get((named["part"] or "").lower()) or named["clock"]
        if clock is None and day == "today":
            return None
        try:
            clock = datetime.strptime(clock or "00:00", "%H:%M").strftime("%H:%M")
        except ValueError:
            raise ValueError(f"start must be {ACCEPTED}; got {value!r}") from None
        return f"@{WEEKDAYS[day]}T{clock}" if day in WEEKDAYS else f"+{DAYS[day]}dT{clock}"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"start must be {ACCEPTED}; got {value!r}") from None
    if moment.tzinfo is not None:
        raise ValueError(
            f"start is local to the spot and takes no time zone; give {ACCEPTED}, got {value!r}"
        )
    return moment.strftime(STAMP)


def resolve_start(start: str, now: str) -> str:
    """A parsed `start` that names a moment, as a local stamp, given the
    spot's own "now". A weekday is the next one, or today if today is it."""
    today = datetime.strptime(now[:10], "%Y-%m-%d")
    if start.startswith("+"):
        days, clock = start[1:].split("dT")
        ahead = int(days)
    elif start.startswith("@"):
        weekday, clock = start[1:].split("T")
        ahead = (int(weekday) - today.weekday()) % 7
    else:
        return start
    return f"{today + timedelta(days=ahead):%Y-%m-%d}T{clock}"


def resolve_range(start: str, now: str) -> tuple[str, str] | None:
    """The first and last date of a parsed `start` that names a stretch of
    days, given the spot's own "now", or None if it names a moment instead.

    The weekend is the coming Saturday and Sunday, or what is left of this one
    once it has begun. This week runs from today to Sunday, and next week is
    the Monday to Sunday after that.
    """
    if not start.startswith("~"):
        return None
    today = datetime.strptime(now[:10], "%Y-%m-%d")
    weekday = today.weekday()
    if start == "~weekend":
        first = today + timedelta(days=max(5 - weekday, 0))
        last = today + timedelta(days=6 - weekday)
    elif start == "~week":
        first, last = today, today + timedelta(days=6 - weekday)
    else:
        first = today + timedelta(days=7 - weekday)
        last = first + timedelta(days=6)
    return f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}"


def describe_range(start: str, now: str) -> str:
    """Which days a parsed `start` that names a stretch of days covers at
    this spot, said so that whoever reads the rows cannot mistake them."""
    first, last = resolve_range(start, now)
    today = now[:10]

    def named(date: str) -> str:
        return f"{day_of(date)} {date}"

    if start == "~weekend":
        if first == last:
            return (
                f"It is already Sunday at this spot, so the weekend here is today only, {named(first)}. "
                "Saturday has passed and there are no rows for it. Say so."
            )
        if first == today:
            return f"The weekend at this spot is today and tomorrow, {named(first)} and {named(last)}."
        return f"The weekend at this spot is {named(first)} and {named(last)}."
    if start == "~week":
        if first == last:
            return (
                f"It is Sunday at this spot, so this week ends today, {named(first)}, and these rows are "
                'the rest of today. Ask for "next week" for the days after.'
            )
        return f"This week at this spot runs from today, {named(first)}, to {named(last)}."
    return f"Next week at this spot is {named(first)} to {named(last)}."


def open_meteo_client() -> httpx.AsyncClient:
    """The client forecasts are fetched with.

    With FORECAST_REPLAY set to a recording, it answers from that file instead
    of the network: see app/replay.py for why a run would want that.
    """
    recorded = replay_path()
    if recorded is None:
        return httpx.AsyncClient()
    return httpx.AsyncClient(transport=Recording(recorded).transport())


def request_params(lat: float, lon: float) -> dict:
    """What Open-Meteo is asked for one location."""
    return {
        "latitude": lat,
        "longitude": lon,
        # Right now, at the 10 m standard measurement height.
        "current": "wind_speed_10m,wind_gusts_10m,wind_direction_10m,temperature_2m",
        # Hour by hour, for the rest of the session and tomorrow's.
        "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m",
        "wind_speed_unit": "kn",          # knots -- what kiters actually use
        "temperature_unit": "fahrenheit",
        # Local time at the spot, resolved upstream from the coordinates. A
        # hardcoded zone would quietly mislabel every spot outside it.
        "timezone": "auto",
        "forecast_days": FORECAST_DAYS,
    }


async def _fetch_payload(
    client: httpx.AsyncClient, lat: float, lon: float, log: TrafficLog
) -> dict:
    """One upstream call. Raises ForecastUnavailable; never returns partial data."""
    params = request_params(lat, lon)

    async with log.logged_external_call(
        provider="open-meteo", purpose="forecast", lat=lat, lon=lon
    ) as call:
        # TODO: share this httpx-error-to-code mapping when a second provider lands.
        try:
            async with _BUDGET:
                response = await client.get(
                    OPEN_METEO_URL, params=params, timeout=TIMEOUT_SECONDS
                )
            response.raise_for_status()
            call.http_status = response.status_code
            return response.json()
        except BudgetExhausted as exc:
            call.error = "budget_exhausted"
            raise ForecastUnavailable(
                "This server has used its daily Open-Meteo allowance; "
                "forecasts resume at 00:00 UTC."
            ) from exc
        except httpx.TimeoutException as exc:
            call.error = "timeout"
            raise ForecastUnavailable("Open-Meteo timed out.") from exc
        except httpx.HTTPStatusError as exc:
            call.http_status = exc.response.status_code
            call.error = "rate_limited" if call.http_status == 429 else "http_error"
            if call.http_status == 429:
                raise ForecastUnavailable(
                    "Open-Meteo is rate-limiting requests right now."
                ) from exc
            raise ForecastUnavailable(f"Open-Meteo returned HTTP {call.http_status}.") from exc
        except httpx.HTTPError as exc:
            call.error = "transport_error"
            raise ForecastUnavailable(f"Could not reach Open-Meteo: {exc}") from exc
        except ValueError as exc:
            call.error = "unparseable_response"
            raise ForecastUnavailable(
                "Open-Meteo returned a response I couldn't parse."
            ) from exc


async def fetch_forecast(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    hours: int,
    log: TrafficLog,
    start: str | None = None,
) -> Forecast:
    """Current conditions plus `hours` hourly slots at the location, from
    `start` (as `parse_start` gives it) or from now. A `start` that names a
    stretch of days gives every daytime hour in it that is still to come
    instead, and `hours` is not used.

    A window that runs past what there is data for comes back shorter, and one
    that begins outside it, before or after, comes back empty. A caller who
    asks for a day there is nothing for gets nothing, not the nearest rows
    there happen to be. `available_from` and `available_to` say what there was
    to choose from either way.

    Raises ForecastUnavailable if Open-Meteo can't be reached or understood.
    """
    data = await _fetch_payload(client, lat, lon, log)

    try:
        current = data["current"]
        hourly = data["hourly"]
        times = hourly["time"]

        # The hourly array always starts at local midnight. Stamps compare as
        # text, so the first slot at or after the hour asked for is found by
        # its "YYYY-MM-DDTHH", in the spot's own time with no zone arithmetic.
        now = current["time"]
        days = resolve_range(start, now) if start else None
        if days:
            begin = max(f"{days[0]}T00", now[:13])
            chosen = [
                i for i, stamp in enumerate(times)
                if begin <= stamp[:13] and stamp[:10] <= days[1] and DAYTIME[0] <= int(stamp[11:13]) <= DAYTIME[1]
            ]
        else:
            begin = (resolve_start(start, now) if start else now)[:13]
            first = next((i for i, stamp in enumerate(times) if stamp[:13] >= begin), len(times))
            if start is not None and begin < times[0][:13]:
                first = len(times)
            # Runs out at the end of the payload rather than over it: a caller
            # asking for more hours than exist gets what exists.
            chosen = list(range(first, min(first + hours, len(times))))
        available_from, available_to = times[0][:16], times[-1][:16]

        return Forecast(
            current=CurrentConditions(
                time=now,
                day=day_of(now),
                wind_speed_kt=current["wind_speed_10m"],
                wind_gusts_kt=current["wind_gusts_10m"],
                wind_direction_deg=current["wind_direction_10m"],
                wind_direction_compass=compass(current["wind_direction_10m"]),
                temperature_f=current["temperature_2m"],
            ),
            hourly=tuple(
                HourlyPoint(
                    time=times[i][:16],
                    day=day_of(times[i]),
                    wind_speed_kt=hourly["wind_speed_10m"][i],
                    wind_gusts_kt=hourly["wind_gusts_10m"][i],
                    wind_direction_deg=hourly["wind_direction_10m"][i],
                    wind_direction_compass=compass(hourly["wind_direction_10m"][i]),
                )
                for i in chosen
            ),
            available_from=available_from,
            available_to=available_to,
            no_data=(
                f"There is no forecast from {begin}:00. Data for this spot runs "
                f"from {available_from} to {available_to} only. `current` is "
                "the wind right now, not at the time asked about. Tell the "
                "user the forecast does not reach that time."
                if start is not None and not chosen
                else None
            ),
            period=describe_range(start, now) if days else None,
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise ForecastUnavailable(
            "Open-Meteo returned a response I couldn't parse."
        ) from exc
