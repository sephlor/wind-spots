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
# The docstrings and field descriptions on these two are published in the
# tool's input schema, so they are written for whoever is calling the tool.
# Notes for whoever maintains it go in comments.


# If `name` matches a known spot, that spot's own coordinates win: they mark
# the launch, and a caller's approximation of the same place is no improvement.
@dataclass
class SpotQuery:
    """A spot given with coordinates, for a place this tool does not know by
    name or a position the user supplied. For a name on its own, send a plain
    string instead."""

    name: Annotated[str, Field(description="What to call the place: the user's own words for it.")]
    lat: Annotated[
        float | None,
        Field(description="Latitude in decimal degrees, north positive. One or two decimal places is enough."),
    ] = None
    lon: Annotated[
        float | None,
        Field(description="Longitude in decimal degrees, east positive (the Americas are negative)."),
    ] = None


# A separate class so the tool's input stays decoupled from the resolver's GeoBias.
@dataclass
class NearHint:
    """Roughly where the user is, or the area they are asking about. A hint
    for choosing between places with the same name, not a precise position."""

    lat: Annotated[float, Field(description="Latitude in decimal degrees, north positive. One decimal place is enough.")]
    lon: Annotated[
        float,
        Field(description="Longitude in decimal degrees, east positive (the Americas are negative). One decimal place is enough."),
    ]
    radius_km: Annotated[
        float | None,
        Field(description="How far from here a place may be and still be looked up on a map. Leave out for the default, 250 km."),
    ] = None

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
    spots: Annotated[
        list[SpotQuery | str],
        Field(
            description="Every place the user asked about, in one call. Each is a plain string, the name "
            'exactly as the user said it (["Jeri"], ["Tarifa", "Dakhla"]), or an object with name, lat and '
            "lon for a position the user gave or a place that came back unresolved."
        ),
    ],
    hours: Annotated[
        int,
        Field(description="How many hourly rows to return, counting from `start`. Enough to cover the time asked about. "
            'Not used when `start` is "weekend", "this week" or "next week".'),
    ] = DEFAULT_HOURS,
    near: Annotated[
        NearHint | None,
        Field(
            description="Roughly where the user is or which area they mean, as lat and lon to one decimal. "
            "Send it whenever you know it."
        ),
    ] = None,
    start: Annotated[
        str | None,
        Field(
            description='When the hourly rows begin, in the spot\'s local time. Leave out only for a question about now. '
            '"tomorrow", "tomorrow 08:00", "saturday", "sat 14:00", "today 18:00", "evening"; "weekend", '
            '"this week" or "next week" for every daytime hour of it; or a date such as "2026-05-18" or '
            '"2026-05-18T08:00". 24-hour HH:MM, no time zone.'
        ),
    ] = None,
    ctx: Context | None = None,
) -> ForecastResponse:
    """Get the real, current wind forecast -- speed, gusts and direction, hour by
    hour -- for one or more places people kite, windsurf, wingfoil or sail,
    anywhere in the world. Wind is in knots and temperature in Fahrenheit. The
    numbers come from the Open-Meteo weather API.

    USE IT for any question about wind, gusts, or whether a spot is "on" or worth
    going out at. Never answer from memory, from the season or from what a place
    is usually like: you have no knowledge of current conditions, and a guess
    will be wrong. Call this and report the numbers it returns.

    ARGUMENTS

    `spots` (required): every place the user asked about, in ONE call, as a list.
    Up to 25; do not call once per spot.
    - Send each as a plain string, exactly as the user said it: ["Jeri"],
      ["Tarifa", "Dakhla"], ["3rd Ave"]. Do not correct, translate or expand it,
      and do not add a country or region to it. Nicknames, local slang and
      misspellings are matched as written, against spots all over the world;
      a tidied-up name can miss where the user's own words would have hit.
    - Do not decide a name is out of scope. Send it and let this tool say what
      it can and cannot place.
    - Use the object form {"name": ..., "lat": ..., "lon": ...} only when the
      user gave you coordinates, or when a name has already come back
      unresolved and you know roughly where it is. A name this tool knows is
      forecast at its own launch, so adding coordinates to it gains nothing.

    `near` (send it whenever you can): {"lat": ..., "lon": ...}, roughly where
    the user is or which area they mean, to one decimal place. Take it from
    whatever they have told you: their city, their region, a spot they
    mentioned earlier. It does two things.
    - It chooses between places that share a name. There is a Long Beach in
      California, another in New York, another in Barbados; without `near`
      this tool cannot tell which is meant, and picks one.
    - It lets this tool look up a town or landmark it has no spot for, if that
      place is within about 250 km of `near`. Without `near`, a name this tool
      does not know is not looked up at all.
    It never filters spots out and never overrides a name this tool knows. Do
    not ask the user where they are just to fill it in, do not assume a
    location they have not given, and do not send a precise position.

    `start`: when the hourly rows begin, in the spot's own local time. Leave it
    out ONLY when the question is about now. If the user names any other time
    -- tomorrow, this evening, 3 pm, Saturday, this weekend -- you must send
    it, or the rows you get back are for the wrong hours. You do not know
    today's date or what day of the week it is, so name the day rather than
    working out a date:
    - "tomorrow", "tomorrow 08:00", "today 18:00", or just "18:00" for today.
    - A weekday: "saturday", "sat 14:00", "sunday afternoon". It means the next
      one, or today if today is that day.
    - "tomorrow morning", "afternoon", "evening", "night": morning starts at
      06:00, afternoon at 12:00, evening at 17:00, night at 20:00.
    - A stretch of days: "weekend" (Saturday and Sunday), "this week" (today
      to Sunday), "next week" (the Monday to Sunday after). These return every
      daytime hour, 08:00 to 20:00, of each day in it, and `hours` is not used.
      Use them when the user asks about the weekend or the week as a whole.
    - A date, "2026-05-18" or "2026-05-18T08:00", once you have read today's
      date from `current.time` in a result.
    Clock times are 24-hour HH:MM: "08:00", not "8am". No time zone, and
    nothing else: "next Friday" or "in three days" is refused.

    `hours` (optional): how many hourly rows to return from `start`. Ask for
    enough to cover the question: the default suits "this afternoon"; for
    "tomorrow 8 to 11" send start "tomorrow 08:00" and hours 4; for "Saturday"
    send start "saturday 08:00" and hours 12.

    WHAT COMES BACK

    `forecasts` has one entry per spot, in the order you sent them. Each stands
    alone: one failing never affects the others.

    A forecast has `current` (conditions now, and `current.time`, the local
    date and time at that spot), `hourly` (one row per hour), and
    `available_from` / `available_to`. Every time is LOCAL TO THAT SPOT and
    carries its date, with the day of the week beside it in `day`:
    "2026-05-18T08:00", "Mon" is 8 am on Monday the 18th there. Say times in
    that local time, and take the day of the week from `day`, never from your
    own reckoning. Speeds are knots (`wind_speed_kt`, `wind_gusts_kt`).

    `spot` is the place that was matched. When it is not what the user typed,
    tell them which place you are reporting, and if you were given no `near`
    and the name could be somewhere else, say where this one is or ask.

    `period`, when present, says which days a "weekend", "this week" or "next
    week" came to at that spot. Go by it. Asked on a Sunday, the weekend is
    only the rest of today: say that Saturday has passed, and do not describe
    two days when you have rows for one.

    `note`, when present, has to be passed on. A place found on a map comes
    back with tier "geocoded": that is a town's map position, not a launch.
    Coordinates you supplied come back marked uncurated.

    "needs_confirmation": true with `candidates` means the name only loosely
    matched and NO forecast was fetched. Ask the user which candidate they
    meant, or none, then call again with that candidate's exact name. Never
    give a candidate's wind as the answer for the name the user used.

    `error` means that spot got no forecast. If the name was not found and you
    know roughly where the place is, try once more in the object form;
    otherwise tell the user plainly you could not find it. Do not invent
    coordinates for a place you do not recognise, and do not put a city centre
    where a launch should be.

    HOW FAR AHEAD

    There are about TWO WEEKS of data, from today. `available_from` and
    `available_to` say exactly which hours exist for a spot. Rows stop at
    `available_to`. A `start` outside that range returns no rows and a
    `no_data` message saying so; `current` is then still the wind right now,
    and must not be given as the answer for the time the user asked about.
    - Do not state wind for an hour you have no row for. Call again with a
      `start` and `hours` that reach it, even if you already have a result for
      the same spot.
    - A forecast gets less certain the further out it is. For anything more
      than about three days ahead, say it is an early look that is likely to
      change.
    - If the user asks about a time beyond `available_to`, say the forecast
      only reaches that far. Never fill the gap with a guess, a seasonal
      average or the nearest rows you have.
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
