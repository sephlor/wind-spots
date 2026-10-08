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

# Today and tomorrow, from local midnight. This is the whole of what can be
# answered: a question about any hour outside it has no data behind it.
FORECAST_DAYS = 2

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


@response_dataclass(frozen=True)
class CurrentConditions:
    time: str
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


# A caller does not know what day it is where the spot is. Asked about
# "tomorrow morning" it can only guess a date, and guesses the wrong year. So
# `start` also takes the words a person would use, and they are turned into a
# date here, against the spot's own clock.
DAYS = {"today": 0, "tomorrow": 1}
PARTS_OF_DAY = {"morning": "06:00", "afternoon": "12:00", "evening": "17:00", "night": "20:00"}
RELATIVE = re.compile(
    r"(?:(?P<day>today|tomorrow)(?:\s+(?:at\s+)?|[t,]\s*(?=\d)|$))?"
    r"(?:(?P<part>morning|afternoon|evening|night)|(?P<clock>\d{1,2}:\d{2}))?",
    re.IGNORECASE,
)

ACCEPTED = (
    '"today" or "tomorrow", optionally with a time or part of the day ("tomorrow 08:00", '
    '"tomorrow morning", "18:00"), or a local date or date and time ("2026-05-18", "2026-05-18T08:00")'
)


def parse_start(value: str | None) -> str | None:
    """A caller's `start`, checked and put in one form, or None for "now".

    Takes a local date ("2026-05-18", the start of that day), a local date and
    time ("2026-05-18T08:00", or with a space), or a day by name with an
    optional time or part of the day: "tomorrow", "tomorrow 08:00", "today
    18:00", "tomorrow morning", and a bare "18:00" or "evening" for today.
    Named days come back as "+<days>d" with an optional "T<HH:MM>", to be
    turned into a date by `resolve_start` once the spot's own time is known.
    "today" on its own is now.

    It is local to whichever spot it is applied to, so it carries no zone, and
    one that names a zone is refused rather than quietly read as local. Raises
    ValueError saying what is accepted.
    """
    text = str(value).strip() if value is not None else ""
    if not text:
        return None
    named = RELATIVE.fullmatch(text)
    if named and (named["day"] or named["part"] or named["clock"]):
        days = DAYS[(named["day"] or "today").lower()]
        clock = PARTS_OF_DAY.get((named["part"] or "").lower()) or named["clock"]
        if clock is None:
            return "+1dT00:00" if days else None
        try:
            clock = datetime.strptime(clock, "%H:%M").strftime("%H:%M")
        except ValueError:
            raise ValueError(f"start must be {ACCEPTED}; got {value!r}") from None
        return f"+{days}dT{clock}"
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
    """A parsed `start` as a local stamp, given the spot's own "now"."""
    if not start.startswith("+"):
        return start
    days, clock = start[1:].split("dT")
    day = datetime.strptime(now[:10], "%Y-%m-%d") + timedelta(days=int(days))
    return f"{day:%Y-%m-%d}T{clock}"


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
    `start` (a local stamp from `parse_start`) or from now.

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
        begin = (resolve_start(start, current["time"]) if start else current["time"])[:13]
        first = next((i for i, stamp in enumerate(times) if stamp[:13] >= begin), len(times))
        if start is not None and begin < times[0][:13]:
            first = len(times)
        available_from, available_to = times[0][:16], times[-1][:16]

        return Forecast(
            current=CurrentConditions(
                time=current["time"],
                wind_speed_kt=current["wind_speed_10m"],
                wind_gusts_kt=current["wind_gusts_10m"],
                wind_direction_deg=current["wind_direction_10m"],
                wind_direction_compass=compass(current["wind_direction_10m"]),
                temperature_f=current["temperature_2m"],
            ),
            hourly=tuple(
                HourlyPoint(
                    time=times[i][:16],
                    wind_speed_kt=hourly["wind_speed_10m"][i],
                    wind_gusts_kt=hourly["wind_gusts_10m"][i],
                    wind_direction_deg=hourly["wind_direction_10m"][i],
                    wind_direction_compass=compass(hourly["wind_direction_10m"][i]),
                )
                # Runs out at the end of the payload rather than over it: a
                # caller asking for more hours than exist gets what exists.
                for i in range(first, min(first + hours, len(times)))
            ),
            available_from=available_from,
            available_to=available_to,
            no_data=(
                f"There is no forecast for {begin}:00. Data for this spot runs "
                f"from {available_from} to {available_to} only. `current` is "
                "the wind right now, not at the time asked about. Tell the "
                "user the forecast does not reach that time."
                if start is not None and first == len(times)
                else None
            ),
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise ForecastUnavailable(
            "Open-Meteo returned a response I couldn't parse."
        ) from exc
