"""The MCP server. Glue only.

Turn the caller's words into coordinates (ask `resolver`), turn coordinates into
numbers (ask `forecast`), and put the results back in the order they were asked
for. No matching logic, no weather logic.
"""

import asyncio
import os
from dataclasses import dataclass

import httpx
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from app.audit import TrafficLog
from app.forecast import ATTRIBUTION, ForecastUnavailable, fetch_forecast
from app.gazetteer import Gazetteer, load_spots
from app.models import GeoBias, Tier
from app.resolver import Resolver

# "WIND" on a phone keypad.
PORT = 9463

HOST = "0.0.0.0"

MAX_SPOTS_PER_REQUEST = 25

TRAFFIC_LOG = TrafficLog.from_env()

RESOLVER = Resolver(Gazetteer(load_spots()))

# Normalize the path
_configured_path = os.environ.get("MCP_PATH", "").strip().strip("/")
MCP_PATH = f"/{_configured_path}" if _configured_path else "/mcp"

PUBLIC_HOST = os.environ.get("PUBLIC_HOST", "").strip()

ALLOWED_HOSTS = ["127.0.0.1:*", "localhost:*"]
if PUBLIC_HOST:
    ALLOWED_HOSTS.append(PUBLIC_HOST)

TRANSPORT_SECURITY = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=ALLOWED_HOSTS,
    allowed_origins=[],
)


@dataclass
class SpotQuery:
    """One spot to check.

    `lat`/`lon` are a fallback for names this server has never heard of. If
    `name` does match a known spot, that spot's own coordinates win -- they
    were placed by hand at the launch, and a caller's approximation of the
    same place is not an improvement.
    """

    name: str
    lat: float | None = None
    lon: float | None = None


@dataclass
class NearHint:
    """Roughly where the question is being asked from.

    A separate class so the tool's input stays decoupled from the resolver's
    GeoBias.
    """

    lat: float
    lon: float
    radius_km: float | None = None

    def as_bias(self) -> GeoBias:
        return GeoBias(lat=self.lat, lon=self.lon, radius_km=self.radius_km)


mcp = MCPServer(name="wind-forecast-server")


def _error(name: str, message: str) -> dict:
    """One spot's failure, in that spot's slot."""
    return {"spot": name, "error": message}


def _as_query(spot: "SpotQuery | str | dict") -> SpotQuery:
    """
    Whatever arrived, as a SpotQuery.
    """
    if isinstance(spot, str):
        return SpotQuery(name=spot)
    if isinstance(spot, dict):
        return SpotQuery(
            name=spot.get("name", ""),
            lat=spot.get("lat"),
            lon=spot.get("lon"),
        )
    return spot


async def _locate(
    query: SpotQuery, bias: GeoBias | None
) -> tuple[dict | None, dict | None]:
    """Coordinates for one spot: `(location, None)` or `(None, error)`.

    Resolution is local with no network call.
    """
    near = (bias.lat, bias.lon) if bias is not None else None
    candidates = await RESOLVER.resolve(query.name, bias=bias, limit=1)

    if candidates:
        best = candidates[0]
        TRAFFIC_LOG.record(
            query.name,
            near=near,
            spot_id=best.spot.id,
            match_type=best.match_type.value,
            score=best.score,
        )
        return {
            "spot": best.spot.name,
            "id": best.spot.id,
            "slug": best.spot.slug,
            "lat": best.spot.lat,
            "lon": best.spot.lon,
            "match_type": best.match_type.value,
            "tier": best.spot.tier.value,
            "distance_km": best.distance_km,
        }, None

    if query.lat is not None and query.lon is not None:
        TRAFFIC_LOG.record(
            query.name, near=near, ok=False, error="unresolved: caller coordinates used"
        )
        return {
            "spot": query.name,
            "lat": query.lat,
            "lon": query.lon,
            "tier": Tier.UNKNOWN.value,
            "note": (
                "Uncurated: these coordinates came from the caller, not from a "
                "verified launch. Pass that on to the user."
            ),
        }, None

    TRAFFIC_LOG.record(query.name, near=near, ok=False, error="unresolved")
    return None, _error(
        query.name,
        f"Couldn't resolve {query.name!r} to a location, and no coordinates "
        "were given for it. If you know roughly where it is, ask again for this "
        'spot as {"name": ..., "lat": ..., "lon": ...}. If you don\'t, say so '
        "rather than guessing.",
    )


async def _fetch_one(client: httpx.AsyncClient, located: dict, hours: int) -> dict:
    """One spot's forecast, or that spot's error. Never raises.

    The broad `except` is deliberate. Isolation is the invariant the whole
    response shape rests on, and an exception escaping here would take the
    other spots with it.
    """
    try:
        forecast = await fetch_forecast(client, located["lat"], located["lon"], hours)
    except ForecastUnavailable as exc:
        return _error(located["spot"], str(exc))
    except Exception as exc:  # noqa: BLE001 -- see docstring
        return _error(located["spot"], f"Unexpected failure fetching this spot: {exc}")

    return {**located, "forecast": forecast.as_dict()}


@mcp.tool()
async def get_wind_forecast(
    spots: list[SpotQuery | str], hours: int = 6, near: NearHint | None = None
) -> dict:
    """Get the REAL, live wind forecast (speed, gusts, direction) for one or more
    wind-sports spots -- kiting, windsurfing, wingfoiling, sailing -- from the
    Open-Meteo weather API.

    ALWAYS use this tool when the user asks about wind, gusts, kiting,
    windsurfing, wingfoiling, sailing, or whether a spot is "on" or worth going
    out. NEVER answer from memory or estimate conditions yourself: your training
    data has no knowledge of current conditions and any guess will be wrong.
    Call this tool and report the numbers it returns.

    PASS ANY NAME THROUGH. If the user's wording looks like a riding, launch or
    sailing spot anywhere in the world -- a beach, a lake, a reservoir, a well
    known destination, or local slang like "A4", "the Racetrack", "3rd Ave" --
    send it as written rather than deciding it is out of scope. This tool knows
    a lot of folk vocabulary that no map carries. Let it tell you what it can
    and cannot resolve; do not pre-filter on its behalf.

    FORMAT: `spots` is a list. Each item is EITHER a plain string naming the
    spot (e.g. "Crissy Field") OR an object {"name": ..., "lat": ..., "lon": ...}.

    - Use the PLAIN STRING form by default, for every name you have not already
      been told this tool cannot resolve. This is the form that lets the tool
      recognize a spot and use its hand-placed launch coordinates, which are
      better than any coordinates you could supply.
    - Use the OBJECT form when a spot comes back unresolved and you know roughly
      where it is, or when the user has given you coordinates directly. Supply
      approximate lat/lon from your own knowledge -- one or two decimal places
      is fine. Results from supplied coordinates come back with a "note" marking
      them uncurated; pass that along rather than presenting them as verified
      launches.

    If a spot comes back with an error and you do NOT know where it is, retry it
    once as an object only if you can place it; otherwise tell the user plainly
    that you could not find it. Do not invent coordinates for a place you do not
    recognize, and do not put a city centre where a launch should be.

    SAY WHERE THE USER IS, using `near`: {"lat": ..., "lon": ...}. Spot names are
    local vocabulary and they repeat -- there is a Long Beach in California,
    another in New York, another in Barbados, another on Vancouver Island -- and
    `near` is how this tool knows which one you mean. Pass the user's rough area
    on EVERY call, from whatever you already know of them: their city, a spot
    they mentioned earlier, where they said they ride. One decimal place (~11 km)
    is enough, and a whole region ("the Bay Area", "Tarifa") is what this is for.
    Do NOT ask the user for their location just to fill this in, and do not send
    a precise position -- this is a hint for ranking, not a fix on anybody. Add
    "radius_km" only if "around here" means something unusual for this user.

    `near` only chooses between places that share a name. It never filters spots
    out and never overrides a match on a known spot. Left out, this tool has no
    way to tell a local question from a famous namesake.

    Pass EVERY spot the user wants in a SINGLE call, as a list -- even if it is
    only one spot (e.g. ["Crissy Field"]). They are fetched concurrently. Do not
    call this tool once per spot. At most 25 spots per call; anything beyond that
    comes back as a per-spot error.

    `hours` is how many hourly slots to return after the current conditions.

    Every spot answers independently: one failure returns an "error" for that
    spot only and never affects the others.
    """

    bias = near.as_bias() if near is not None else None
    queries = [_as_query(spot) for spot in spots]

    # One entry for each requested spot
    slots: list[dict | None] = [None] * len(queries)
    # One entry for each located spot
    pending: list[tuple[int, dict]] = []

    # Resolve each spot to coordinates or error, add resolved spots to pending list
    for index, query in enumerate(queries):
        if index >= MAX_SPOTS_PER_REQUEST:
            slots[index] = _error(
                query.name,
                f"Only the first {MAX_SPOTS_PER_REQUEST} spots in a call are "
                "fetched. Ask for this one in a second call.",
            )
            continue

        located, error = await _locate(query, bias)
        if error is not None:
            slots[index] = error
        else:
            pending.append((index, located))

    # Get real time data for each resolved spot in pending list
    if pending:
        async with httpx.AsyncClient() as client:
            fetched = await asyncio.gather(
                *(_fetch_one(client, located, hours) for _, located in pending)
            )
        for (index, _), result in zip(pending, fetched):
            slots[index] = result

    return {"forecasts": slots, "attribution": ATTRIBUTION}


if __name__ == "__main__":
    print(f"Public host: {PUBLIC_HOST}")
    print(f"Mount path: {MCP_PATH}")
    mcp.run(
        "streamable-http",
        host=HOST,
        port=PORT,
        streamable_http_path=MCP_PATH,
        transport_security=TRANSPORT_SECURITY,
    )
