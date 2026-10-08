"""The MCP server. Glue only.

Turn the caller's words into coordinates (ask `resolver`), turn coordinates into
numbers (ask `forecast`), and put the results back in the order they were asked
for. No matching logic, no weather logic.
"""

import asyncio
import dataclasses
import os
import threading
import webbrowser
from dataclasses import dataclass
from typing import Annotated

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver import Context
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field

from app.audit import TrafficLog
from app.forecast import (
    ATTRIBUTION,
    Forecast,
    ForecastUnavailable,
    fetch_forecast,
    open_meteo_client,
    parse_start,
)
from app.gazetteer import Gazetteer, load_spots
from app.geocode import ATTRIBUTION as GEOCODE_ATTRIBUTION
from app.geocode import OpenMeteoGeocoder, open_meteo_geocoding_client
from app.models import Candidate, GeoBias, Tier, response_dataclass
from app.resolver import Resolver, needs_confirmation
from app.chat import ChatPage
from app.demo import DemoPage

# "WIND" on a phone keypad.
PORT = 9463

HOST = "0.0.0.0"

MAX_SPOTS_PER_REQUEST = 25

# How many near matches to offer when a name is too weak to act on.
MAX_SUGGESTIONS = 3

TRAFFIC_LOG = TrafficLog.from_env()

# How many hourly rows come back when a caller doesn't say. More rows answer
# more questions without a second call and cost more tokens on every call,
# most of all one that names several spots.
DEFAULT_HOURS = int(os.environ.get("FORECAST_DEFAULT_HOURS", "6"))

# The geocoder gets its client the way forecasts do: per call, from the network
# or, while a run is replaying a recording, from recorded lookups.
RESOLVER = Resolver(
    Gazetteer(load_spots()),
    geocoder=OpenMeteoGeocoder(TRAFFIC_LOG, clients=open_meteo_geocoding_client),
)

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


# Request types
@dataclass
class SpotQuery:
    """One spot to check.

    `lat`/`lon` are a fallback for names this server has never heard of. If
    `name` does match a known spot, that spot's own coordinates win -- they
    mark the launch, and a caller's approximation of the same place is not an
    improvement.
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


# Response types
OMIT_IF_NONE = Field(exclude_if=lambda value: value is None)


@response_dataclass
class SpotCandidate:
    """A possible match for a name that was too weak to act on."""

    spot: str
    id: str
    slug: str
    lat: float
    lon: float
    match_type: str
    score: float
    tier: str
    distance_km: Annotated[float | None, OMIT_IF_NONE] = None


@response_dataclass
class SpotResult:
    """One requested spot: where it resolved, its forecast, or its error."""

    spot: str
    id: Annotated[str | None, OMIT_IF_NONE] = None
    slug: Annotated[str | None, OMIT_IF_NONE] = None
    lat: Annotated[float | None, OMIT_IF_NONE] = None
    lon: Annotated[float | None, OMIT_IF_NONE] = None
    match_type: Annotated[str | None, OMIT_IF_NONE] = None
    score: Annotated[float | None, OMIT_IF_NONE] = None
    tier: Annotated[str | None, OMIT_IF_NONE] = None
    distance_km: Annotated[float | None, OMIT_IF_NONE] = None
    note: Annotated[str | None, OMIT_IF_NONE] = None
    needs_confirmation: Annotated[bool | None, OMIT_IF_NONE] = None
    candidates: Annotated[list[SpotCandidate] | None, OMIT_IF_NONE] = None
    forecast: Annotated[Forecast | None, OMIT_IF_NONE] = None
    error: Annotated[str | None, OMIT_IF_NONE] = None


@response_dataclass
class ForecastResponse:
    forecasts: list[SpotResult]
    attribution: str


mcp = MCPServer(name="wind-forecast-server")


def _error(name: str, message: str) -> SpotResult:
    """One spot's failure, in that spot's slot."""
    return SpotResult(spot=name, error=message)


def _suggestion(candidate: Candidate) -> SpotCandidate:
    return SpotCandidate(
        spot=candidate.spot.name,
        id=candidate.spot.id,
        slug=candidate.spot.slug,
        lat=candidate.spot.lat,
        lon=candidate.spot.lon,
        match_type=candidate.match_type.value,
        score=candidate.score,
        tier=candidate.spot.tier.value,
        distance_km=candidate.distance_km,
    )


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
) -> tuple[SpotResult | None, SpotResult | None]:
    """Coordinates for one spot: `(location, None)` or `(None, error)`.

    Resolution is local unless the name is unknown, the caller gave a `near`
    hint and no coordinates of their own: then the geocoder is asked once.
    """
    has_coordinates = query.lat is not None and query.lon is not None
    candidates = await RESOLVER.resolve(
        query.name, bias=bias, limit=MAX_SUGGESTIONS, allow_geocode=not has_coordinates
    )
    best = candidates[0] if candidates else None

    if best is not None and not needs_confirmation(best):
        return SpotResult(
            spot=best.spot.name,
            id=best.spot.id,
            slug=best.spot.slug,
            lat=best.spot.lat,
            lon=best.spot.lon,
            match_type=best.match_type.value,
            score=best.score,
            tier=best.spot.tier.value,
            distance_km=best.distance_km,
            note=(
                "Geocoded: these coordinates are the named place's map "
                "position, not a verified launch. Pass that on to the user."
                if best.spot.tier is Tier.GEOCODED
                else None
            ),
        ), None

    # The caller's coordinates settle a weak match: they were sent for a name
    # this server couldn't place with confidence.
    if has_coordinates:
        return SpotResult(
            spot=query.name,
            lat=query.lat,
            lon=query.lon,
            tier=Tier.UNKNOWN.value,
            note=(
                "Uncurated: these coordinates came from the caller, not from a "
                "verified launch. Pass that on to the user."
            ),
        ), None

    if best is not None:
        return None, SpotResult(
            spot=query.name,
            needs_confirmation=True,
            candidates=[_suggestion(c) for c in candidates],
            error=(
                f"{query.name!r} doesn't match any known spot well enough to "
                "fetch a forecast. The closest are in `candidates`, and they may "
                "not be what was meant. Ask the user which one they mean (or "
                "whether it is none of them), then ask again with that "
                "candidate's exact name. If none fits and you know roughly where "
                'it is, ask again as {"name": ..., "lat": ..., "lon": ...}. '
                "Never report a candidate's wind as if it were the place asked for."
            ),
        )

    return None, _error(
        query.name,
        f"Couldn't resolve {query.name!r} to a location, and no coordinates "
        "were given for it. If you know roughly where it is, ask again for this "
        'spot as {"name": ..., "lat": ..., "lon": ...}. If you don\'t, say so '
        "rather than guessing.",
    )


async def _fetch_one(
    client: httpx.AsyncClient, located: SpotResult, hours: int, start: str | None = None
) -> SpotResult:
    """One spot's forecast, or that spot's error. Never raises.

    A failed fetch keeps the location, so the caller still sees which spot it
    resolved to.

    The broad `except` is deliberate. Isolation is the invariant the whole
    response shape rests on, and an exception escaping here would take the
    other spots with it.
    """
    try:
        forecast = await fetch_forecast(
            client, located.lat, located.lon, hours, TRAFFIC_LOG, start
        )
    except ForecastUnavailable as exc:
        return dataclasses.replace(located, error=str(exc))
    except Exception as exc:  # noqa: BLE001 -- see docstring
        message = f"Unexpected failure fetching this spot: {exc}"
        return dataclasses.replace(located, error=message)

    return dataclasses.replace(located, forecast=forecast)


async def _published_schema() -> dict:
    """The tool's input and output schemas, exactly as clients see them."""
    [tool] = [t for t in await mcp.list_tools() if t.name == "get_wind_forecast"]
    return {"input": tool.input_schema, "output": tool.output_schema}


@mcp.tool()
@TRAFFIC_LOG.logs_calls(max_spots=MAX_SPOTS_PER_REQUEST, schema=_published_schema)
async def get_wind_forecast(
    spots: list[SpotQuery | str],
    hours: int = DEFAULT_HOURS,
    near: NearHint | None = None,
    start: str | None = None,
    ctx: Context | None = None,
) -> ForecastResponse:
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
      recognize a spot and use its own launch coordinates, which are better
      than any coordinates you could supply.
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

    A spot may instead come back with "needs_confirmation": true and a list of
    "candidates". That means the name only loosely matched known spots and NO
    forecast was fetched. Ask the user which candidate they meant (or none),
    then ask again with that candidate's exact name. Never present a
    candidate's wind as the answer for the name the user gave.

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

    It also lets this tool look up a name it has no record of: a town or
    landmark near `near` is found on a map and comes back with tier "geocoded"
    and a note. That is the place's map position, not a launch, so say so. A name
    that is not near `near` is not looked up at all, and comes back unresolved.

    Pass EVERY spot the user wants in a SINGLE call, as a list -- even if it is
    only one spot (e.g. ["Crissy Field"]). They are fetched concurrently. Do not
    call this tool once per spot. At most 25 spots per call; anything beyond that
    comes back as a per-spot error.

    TIME. Every time in a result is LOCAL TO THAT SPOT and carries its date:
    "2026-05-18T08:00" is 8 am on the 18th where the spot is. `current.time` is
    the date and time there right now -- you do not otherwise know today's date,
    so read it from there before working out "tomorrow" or "this evening".

    `hourly` is one row per hour. `start` is when the rows begin and `hours` is
    how many there are. Leave `start` out for "from now". To ask about another
    time, pass `start` as a local date ("2026-05-18", the start of that day) or
    a local date and time ("2026-05-18T08:00"), with no time zone. For
    "tomorrow morning", that is tomorrow's date at 08:00 and a few hours; for
    "6 pm today", today's date at 18:00. Do not answer about an hour you have
    no row for: ask again with a `start` that reaches it.

    The data covers about TWO DAYS: today and tomorrow. `available_from` and
    `available_to` on each forecast say exactly which hours exist for that
    spot. Rows stop at `available_to`, and a `start` outside the range returns
    no rows: read `current.time` and ask again with a date inside it.
    If the user asks about a time outside that range -- "Friday", "next week" --
    say that the forecast only reaches `available_to`. Never fill the gap with
    a guess, a seasonal average or the nearest rows you happen to have.

    Every spot answers independently: one failure returns an "error" for that
    spot only and never affects the others.
    """

    try:
        begin = parse_start(start)
    except ValueError as exc:
        # Said to the caller as it is: it names what `start` accepts, which is
        # what a model needs to ask again properly.
        raise ToolError(str(exc)) from None

    bias = near.as_bias() if near is not None else None
    queries = [_as_query(spot) for spot in spots]

    # One entry for each requested spot
    slots: list[SpotResult | None] = [None] * len(queries)
    # One entry for each located spot
    pending: list[tuple[int, SpotResult]] = []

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
        async with open_meteo_client() as client:
            fetched = await asyncio.gather(
                *(_fetch_one(client, located, hours, begin) for _, located in pending)
            )
        for (index, _), result in zip(pending, fetched):
            slots[index] = result

    attribution = ATTRIBUTION
    if any(s.tier == Tier.GEOCODED.value for s in slots):
        attribution = f"{attribution} {GEOCODE_ATTRIBUTION}"

    return ForecastResponse(forecasts=slots, attribution=attribution)


# The demo pages are served by this process; they need no extra container or proxy rule.
DEMO = DemoPage(get_wind_forecast)
mcp.custom_route("/demo", methods=["GET"])(DEMO.page)
mcp.custom_route("/demo/", methods=["GET"])(DEMO.page)
mcp.custom_route("/demo/run", methods=["POST"])(DEMO.run)


async def _tool_specs():
    """The tools as this server publishes them, for a model that is not an MCP client."""
    from evals.agent.providers import ToolSpec

    return [
        ToolSpec(name=tool.name, description=tool.description, input_schema=tool.input_schema)
        for tool in await mcp.list_tools()
    ]


async def _chat_forecast(ctx=None, **arguments):
    """Call the tool with arguments that arrived as plain JSON.

    A connector's arguments are turned into these types by the MCP layer before
    the tool sees them. The chat page has no MCP layer, so the same turning
    happens here, and anything that cannot be turned comes back as an error the
    model can read and correct.
    """
    unknown = arguments.keys() - {"spots", "hours", "near", "start"}
    if unknown:
        raise TypeError(f"unknown argument(s): {', '.join(sorted(unknown))}")

    spots = arguments.get("spots")
    if not isinstance(spots, list) or not spots:
        raise TypeError("spots must be a non-empty list of names or {name, lat, lon} objects")

    near = arguments.get("near")
    if isinstance(near, dict):
        near = NearHint(lat=near.get("lat"), lon=near.get("lon"), radius_km=near.get("radius_km"))
    elif near is not None:
        raise TypeError("near must be an object with lat and lon")

    return await get_wind_forecast(
        spots=[_as_query(spot) for spot in spots],
        hours=arguments.get("hours", DEFAULT_HOURS),
        near=near,
        start=arguments.get("start"),
        ctx=ctx,
    )


CHAT = ChatPage(_chat_forecast, _tool_specs, traffic=TRAFFIC_LOG)
mcp.custom_route("/chat", methods=["GET"])(CHAT.page)
mcp.custom_route("/chat/", methods=["GET"])(CHAT.page)
mcp.custom_route("/chat/send", methods=["POST"])(CHAT.send)


def _open_chat_page() -> None:
    """Open the chat page once the server is up, when this is someone's laptop.

    A deployment sets PUBLIC_HOST and has no browser to open; a local run has
    neither. NO_BROWSER=1 turns it off either way.
    """
    if PUBLIC_HOST or os.environ.get("NO_BROWSER"):
        return
    url = f"http://localhost:{PORT}/chat"
    # mcp.run() blocks, so the opening waits a moment on its own thread for the
    # port to be listening.
    threading.Timer(1.0, webbrowser.open, args=(url,)).start()


if __name__ == "__main__":
    print(f"Public host: {PUBLIC_HOST}")
    print(f"Mount path: {MCP_PATH}")
    print(f"Demo: http://localhost:{PORT}/demo")
    print(f"Chat: http://localhost:{PORT}/chat")
    _open_chat_page()
    mcp.run(
        "streamable-http",
        host=HOST,
        port=PORT,
        streamable_http_path=MCP_PATH,
        transport_security=TRANSPORT_SECURITY,
    )
