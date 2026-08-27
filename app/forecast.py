"""
Get wind forecasts for lat/long from Open-Meteo.
"""

from dataclasses import dataclass

import httpx

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

TIMEOUT_SECONDS = 10.0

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


@dataclass(frozen=True)
class CurrentConditions:
    time: str
    wind_speed_kt: float
    wind_gusts_kt: float
    wind_direction_deg: float
    temperature_f: float

    def as_dict(self) -> dict:
        return {
            "time": self.time,
            "wind_speed_kt": self.wind_speed_kt,
            "wind_gusts_kt": self.wind_gusts_kt,
            "wind_direction_deg": self.wind_direction_deg,
            "wind_direction_compass": compass(self.wind_direction_deg),
            "temperature_f": self.temperature_f,
        }


@dataclass(frozen=True)
class HourlyPoint:
    time: str  # "HH:MM", local to the spot
    wind_speed_kt: float
    wind_gusts_kt: float
    wind_direction_deg: float

    def as_dict(self) -> dict:
        return {
            "time": self.time,
            "wind_speed_kt": self.wind_speed_kt,
            "wind_gusts_kt": self.wind_gusts_kt,
            "wind_direction_deg": self.wind_direction_deg,
            "wind_direction_compass": compass(self.wind_direction_deg),
        }


@dataclass(frozen=True)
class Forecast:
    current: CurrentConditions
    hourly: tuple[HourlyPoint, ...]

    def as_dict(self) -> dict:
        return {
            "current": self.current.as_dict(),
            "hourly": [point.as_dict() for point in self.hourly],
        }


async def _fetch_payload(client: httpx.AsyncClient, lat: float, lon: float) -> dict:
    """One upstream call. Raises ForecastUnavailable; never returns partial data."""
    params = {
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

    try:
        response = await client.get(OPEN_METEO_URL, params=params, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.json()
    except httpx.TimeoutException as exc:
        raise ForecastUnavailable("Open-Meteo timed out.") from exc
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status == 429:
            raise ForecastUnavailable(
                "Open-Meteo is rate-limiting requests right now."
            ) from exc
        raise ForecastUnavailable(f"Open-Meteo returned HTTP {status}.") from exc
    except httpx.HTTPError as exc:
        raise ForecastUnavailable(f"Could not reach Open-Meteo: {exc}") from exc
    except ValueError as exc:
        raise ForecastUnavailable(
            "Open-Meteo returned a response I couldn't parse."
        ) from exc


async def fetch_forecast(
    client: httpx.AsyncClient, lat: float, lon: float, hours: int
) -> Forecast:
    """Current conditions plus the next `hours` hourly slots at the location.

    Raises ForecastUnavailable if Open-Meteo can't be reached or understood.
    """
    data = await _fetch_payload(client, lat, lon)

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
                temperature_f=current["temperature_2m"],
            ),
            hourly=tuple(
                HourlyPoint(
                    time=times[i][11:16],  # "HH:MM"
                    wind_speed_kt=hourly["wind_speed_10m"][i],
                    wind_gusts_kt=hourly["wind_gusts_10m"][i],
                    wind_direction_deg=hourly["wind_direction_10m"][i],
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
