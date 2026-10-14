"""
Live geocoding: the resolver's last layer, behind a port.

This is the lowest-confidence way to turn a name into coordinates, and the only
part of resolution that touches the network. `Geocoder` is a Protocol so the
resolver depends on its shape rather than on httpx, and tests inject a stub.

A geocoder hands back every plausible result, in its own order, and never picks
one. Which of several same-named places the caller meant is a ranking question,
and the resolver has the caller's location to answer it with; a backend that
picked for itself would throw the alternatives away first, which is how a search
for "Point Richmond" from California came back with the one in Wisconsin.

The landform filter is kite-domain policy, not weather: it says "this is not
water". It lives here because it reads GeoNames feature codes.
"""

import os
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.audit import TrafficLog
from app.ratelimit import BudgetExhausted, DailyBudget
from app.replay import geocode_replay

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

TIMEOUT_SECONDS = 10.0

ATTRIBUTION = "Geocoding by Open-Meteo.com, CC BY 4.0 (https://open-meteo.com)"

# Open-Meteo's geocoder has no location parameter, and lists results by how
# well known a place is, so a local feature can sit below a famous namesake.
# Asking for a long list and choosing by distance on our side is the only way to
# say "near here". The list is the same one call either way.
RESULT_POOL = 20

# Shares Open-Meteo's daily allowance with the forecast endpoint (10,000 a day),
# so it takes a slice of it.
DAILY_CALL_BUDGET = int(os.environ.get("OPEN_METEO_GEOCODE_BUDGET", "1000"))
_BUDGET = DailyBudget(DAILY_CALL_BUDGET, name="Open-Meteo geocoding")

# GeoNames feature codes for landforms that are never a launch. A search for a
# name happily returns Mount Diablo, an exact match that the resolver's name
# check can't turn away.
_NON_WATER_FEATURE_PREFIXES = ("MT", "PK", "RDGE", "SPUR", "SLP", "VLC", "PASS", "HLL")


def open_meteo_geocoding_client() -> httpx.AsyncClient:
    """The client names are looked up with.

    While forecasts are being replayed from a recording, so are these: see
    app/replay.py. Decided per call, because a run can turn replay on long
    after the server and its resolver were built.
    """
    recording = geocode_replay()
    if recording is None:
        return httpx.AsyncClient()
    return httpx.AsyncClient(transport=recording.transport())


@dataclass(frozen=True)
class GeocodeResult:
    """
    What a backend hands back. Not a Spot: the resolver decides how to dress
    this up as a candidate.
    """

    name: str
    lat: float
    lon: float
    area: str | None = None  # first-level admin region, e.g. "California"


class Geocoder(Protocol):
    """
    The port. Returns results in the backend's own order; empty rather than
    raising.
    """

    async def geocode(self, name: str) -> tuple[GeocodeResult, ...]: ...


def _parse(data: object) -> tuple[GeocodeResult, ...]:
    """
    Results from an Open-Meteo response. It is untrusted network data, so
    anything malformed or out of range is skipped rather than passed on to a
    forecast request.
    """
    if not isinstance(data, dict):
        return ()

    found = []
    for item in data.get("results") or []:
        if not isinstance(item, dict):
            continue
        try:
            lat, lon = float(item["latitude"]), float(item["longitude"])
            name = str(item["name"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if not name or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        if str(item.get("feature_code", "")).startswith(_NON_WATER_FEATURE_PREFIXES):
            continue
        area = item.get("admin1")
        found.append(
            GeocodeResult(
                name=name, lat=lat, lon=lon, area=area if isinstance(area, str) else None
            )
        )
    return tuple(found)


def search_params(name: str) -> dict:
    """What Open-Meteo's geocoder is asked for one name."""
    return {"name": name, "count": RESULT_POOL, "language": "en", "format": "json"}


class OpenMeteoGeocoder:
    """
    Open-Meteo's geocoding API, backed by GeoNames. Good for named towns and
    official features; it misses hyperlocal beach names.
    """

    def __init__(
        self,
        log: TrafficLog,
        client: httpx.AsyncClient | None = None,
        *,
        clients=open_meteo_geocoding_client,
    ) -> None:
        """`client` is one client used for every lookup. Without it, `clients`
        is called for a fresh one each time, which is what lets replay be
        switched on and off under a geocoder that already exists."""
        self._log = log
        self._client = client
        self._clients = clients

    async def geocode(self, name: str) -> tuple[GeocodeResult, ...]:
        """
        Never raises. A failure is logged and answered with nothing, like a
        name the geocoder doesn't know.
        """
        async with self._log.logged_external_call(
            provider="open-meteo", purpose="geocode", query=name
        ) as call:
            try:
                async with _BUDGET:
                    response = await self._get(name)
                call.http_status = response.status_code
                response.raise_for_status()
                return _parse(response.json())
            except BudgetExhausted:
                call.error = "budget_exhausted"
            except httpx.TimeoutException:
                call.error = "timeout"
            except httpx.HTTPStatusError as exc:
                call.error = "rate_limited" if exc.response.status_code == 429 else "http_error"
            except httpx.HTTPError:
                call.error = "transport_error"
            except ValueError:
                call.error = "unparseable_response"
        return ()

    async def _get(self, name: str) -> httpx.Response:
        params = search_params(name)
        if self._client is not None:
            return await self._client.get(GEOCODING_URL, params=params, timeout=TIMEOUT_SECONDS)
        async with self._clients() as client:
            return await client.get(GEOCODING_URL, params=params, timeout=TIMEOUT_SECONDS)
