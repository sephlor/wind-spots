"""
Get wind forecasts for lat/long from Open-Meteo.
"""

import os

import httpx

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

FORECAST_DAYS = 2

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
    time: str  # "HH:MM", local to the spot
    wind_speed_kt: float
    wind_gusts_kt: float
    wind_direction_deg: float
    wind_direction_compass: str


@response_dataclass(frozen=True)
class Forecast:
    current: CurrentConditions
    hourly: tuple[HourlyPoint, ...]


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
    client: httpx.AsyncClient, lat: float, lon: float, hours: int, log: TrafficLog
) -> Forecast:
    """Current conditions plus the next `hours` hourly slots at the location.

    Raises ForecastUnavailable if Open-Meteo can't be reached or understood.
    """
    data = await _fetch_payload(client, lat, lon, log)

    try:
        current = data["current"]
        hourly = data["hourly"]
        times = hourly["time"]

        # The hourly array always starts at local midnight.
        # Slice "YYYY-MM-DDTHH" and take the first slot at or after now.
        # TODO: consider allowing historic time lookups.
        now = current["time"][:13]
        start = next((i for i, stamp in enumerate(times) if stamp[:13] >= now), 0)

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
                    time=times[i][11:16],  # "HH:MM"
                    wind_speed_kt=hourly["wind_speed_10m"][i],
                    wind_gusts_kt=hourly["wind_gusts_10m"][i],
                    wind_direction_deg=hourly["wind_direction_10m"][i],
                    wind_direction_compass=compass(hourly["wind_direction_10m"][i]),
                )
                # Runs out at the end of the payload rather than over it: a
                # caller asking for more hours than exist gets what exists.
                for i in range(start, min(start + hours, len(times)))
            ),
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise ForecastUnavailable(
            "Open-Meteo returned a response I couldn't parse."
        ) from exc
