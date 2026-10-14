"""Traffic log. One row per get_wind_forecast call, one row per spot asked for,
one row per outbound call to a third-party API.

A query that resolves to nothing is a folk name the gazetteer hasn't learned,
and it is invisible unless something writes it down. Likewise, load on a
provider we don't control (Open-Meteo today; a geocoder tomorrow) is invisible
unless every call to it is written down too.

The call row keeps the raw request and response. Anything derivable from them
(hours, near, counts, status) comes from the summary view, not a column. Spot
rows are read off the request and response.

Each call row points at the tool's published schema in
get_wind_forecast_schemas. A schema gets a new id the first time a call is
logged with it, so changing the request or response shape versions the log
without anyone bumping a number.

External API calls are logged by whichever module makes the request
(`forecast.py` today) through `TrafficLog.logged_external_call`. Made during a
tool call, they are written with that call and carry its `call_id`; made
outside one, `call_id` is NULL. `provider` + `purpose` (e.g.
`("open-meteo", "forecast")`, `("nominatim", "geocode")`) is what makes this
generalize to future providers without changing shape.
"""

import functools
import hashlib
import inspect
import json
import logging
import os
import pathlib
import sqlite3
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import astuple, dataclass, field, fields
from datetime import datetime, timezone

from pydantic_core import to_jsonable_python

DEFAULT_PATH = "/var/lib/wind/traffic.db"

# Bump only for a change in meaning the schema can't show (e.g. `score` moving to
# a different scale). Shape changes are picked up without it.
SCHEMA_REVISION = 2

# JSON Schema keywords that are prose, not shape. Editing a docstring shouldn't
# start a new version.
PROSE_KEYWORDS = ("title", "description")

SCHEMA = """
CREATE TABLE IF NOT EXISTS get_wind_forecast_schemas (
    id          INTEGER PRIMARY KEY,
    hash        TEXT    NOT NULL UNIQUE,
    schema_json TEXT    NOT NULL,
    first_seen  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS get_wind_forecast_calls (
    id             INTEGER PRIMARY KEY,
    ts             TEXT    NOT NULL,
    duration_ms    INTEGER,
    schema_version INTEGER REFERENCES get_wind_forecast_schemas(id),
    exception      TEXT,
    client_name    TEXT,
    session_id     TEXT,
    request_json   TEXT    NOT NULL,
    response_json  TEXT
);
CREATE INDEX IF NOT EXISTS gwf_calls_ts ON get_wind_forecast_calls(ts);

CREATE TABLE IF NOT EXISTS get_wind_forecast_spots (
    id                 INTEGER PRIMARY KEY,
    call_id            INTEGER NOT NULL REFERENCES get_wind_forecast_calls(id),
    position           INTEGER NOT NULL,
    query              TEXT    NOT NULL,
    input_form         TEXT    NOT NULL,
    query_lat          REAL,
    query_lon          REAL,
    resolution_outcome TEXT    NOT NULL,
    spot_id            TEXT,
    match_type         TEXT,
    score              REAL,
    tier               TEXT,
    distance_km        REAL,
    forecast_status    TEXT    NOT NULL,
    error              TEXT,
    UNIQUE (call_id, position)
);
CREATE INDEX IF NOT EXISTS gwf_spots_query   ON get_wind_forecast_spots(query);
CREATE INDEX IF NOT EXISTS gwf_spots_outcome ON get_wind_forecast_spots(resolution_outcome);
CREATE INDEX IF NOT EXISTS gwf_spots_spot_id ON get_wind_forecast_spots(spot_id);

CREATE TABLE IF NOT EXISTS external_api_calls (
    id          INTEGER PRIMARY KEY,
    call_id     INTEGER REFERENCES get_wind_forecast_calls(id),
    ts          TEXT    NOT NULL,
    provider    TEXT    NOT NULL,
    purpose     TEXT    NOT NULL,
    duration_ms INTEGER NOT NULL,
    status      TEXT    NOT NULL,  -- ok | error
    http_status INTEGER,
    lat         REAL,
    lon         REAL,
    query       TEXT,
    error       TEXT
);
CREATE INDEX IF NOT EXISTS external_calls_call_id  ON external_api_calls(call_id);
CREATE INDEX IF NOT EXISTS external_calls_ts       ON external_api_calls(ts);
CREATE INDEX IF NOT EXISTS external_calls_provider ON external_api_calls(provider, purpose);

CREATE VIEW IF NOT EXISTS get_wind_forecast_calls_summary AS
SELECT c.id, c.ts, c.duration_ms, c.client_name, c.session_id, c.exception,
       json_extract(c.request_json, '$.hours')          AS hours,
       json_extract(c.request_json, '$.near.lat')       AS near_lat,
       json_extract(c.request_json, '$.near.lon')       AS near_lon,
       json_extract(c.request_json, '$.near.radius_km') AS near_radius_km,
       COUNT(s.id)                                                            AS spot_count,
       COALESCE(SUM(s.resolution_outcome IN ('resolved', 'caller_coords')), 0) AS located_count,
       COALESCE(SUM(s.forecast_status = 'ok'), 0)                             AS forecast_count,
       CASE WHEN c.exception IS NOT NULL                                  THEN 'exception'
            WHEN COALESCE(SUM(s.forecast_status = 'ok'), 0) = COUNT(s.id) THEN 'ok'
            WHEN COALESCE(SUM(s.forecast_status = 'ok'), 0) = 0           THEN 'failed'
            ELSE 'partial' END                                                AS status
FROM get_wind_forecast_calls c
LEFT JOIN get_wind_forecast_spots s ON s.call_id = c.id
GROUP BY c.id;
"""

INSERT_SCHEMA = (
    "INSERT OR IGNORE INTO get_wind_forecast_schemas (hash, schema_json, first_seen)"
    " VALUES (?, ?, ?)"
)

SELECT_SCHEMA = "SELECT id FROM get_wind_forecast_schemas WHERE hash = ?"

INSERT_CALL = (
    "INSERT INTO get_wind_forecast_calls (ts, duration_ms, schema_version,"
    " exception, client_name, session_id, request_json, response_json)"
    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)

logger = logging.getLogger(__name__)

@dataclass
class ExternalCallRecord:
    """One outbound call, as a row in external_api_calls."""

    ts: str
    provider: str
    purpose: str
    duration_ms: int
    status: str  # ok | error
    http_status: int | None = None
    lat: float | None = None
    lon: float | None = None
    query: str | None = None
    error: str | None = None


EXTERNAL_COLUMNS = [f.name for f in fields(ExternalCallRecord)]

INSERT_EXTERNAL_CALL = (
    f"INSERT INTO external_api_calls (call_id, {', '.join(EXTERNAL_COLUMNS)})"
    f" VALUES (?, {', '.join('?' for _ in EXTERNAL_COLUMNS)})"
)


@dataclass
class ExternalCallOutcome:
    """Mutable result of one outbound call, filled in by the caller of
    `TrafficLog.logged_external_call` as it learns more."""

    http_status: int | None = None
    error: str | None = None


# External calls made while a tool call is running, held until the call's row
# exists so they can be written with its id. None outside a tool call.
_pending_external_calls: ContextVar[list[ExternalCallRecord] | None] = ContextVar(
    "pending_external_calls", default=None
)


@dataclass
class SpotRecord:
    """One requested spot, as a row in get_wind_forecast_spots."""

    position: int
    query: str
    input_form: str  # string | object
    query_lat: float | None = None
    query_lon: float | None = None
    # resolved | caller_coords | needs_confirmation | unresolved | over_limit
    resolution_outcome: str = "unresolved"
    spot_id: str | None = None
    match_type: str | None = None
    score: float | None = None
    tier: str | None = None
    distance_km: float | None = None
    forecast_status: str = "skipped"  # ok | failed | skipped
    error: str | None = None


SPOT_COLUMNS = [f.name for f in fields(SpotRecord)]

INSERT_SPOT = (
    f"INSERT INTO get_wind_forecast_spots (call_id, {', '.join(SPOT_COLUMNS)})"
    f" VALUES (?, {', '.join('?' for _ in SPOT_COLUMNS)})"
)


def spot_records(request: dict, response: dict | None, max_spots: int) -> list[SpotRecord]:
    """One SpotRecord per requested spot, read off the tool's request and response.

    Relies on the response shape: a resolved spot carries `id`, a spot located
    from caller coordinates carries `lat` but no `id`, a spot too weak to act on
    carries `needs_confirmation` and `candidates`, a fetched spot carries
    `forecast`, and any failure carries `error`. Unset fields are absent.
    """
    if response is None:
        return []

    records = []
    for position, (spot, entry) in enumerate(zip(request["spots"], response["forecasts"])):
        asked = spot if isinstance(spot, dict) else {"name": spot}
        record = SpotRecord(
            position=position,
            query=asked.get("name", ""),
            input_form="object" if isinstance(spot, dict) else "string",
            query_lat=asked.get("lat"),
            query_lon=asked.get("lon"),
            error=entry.get("error"),
        )

        if position >= max_spots:
            record.resolution_outcome = "over_limit"
        elif "id" in entry:
            record.resolution_outcome = "resolved"
            record.spot_id = entry["id"]
            record.match_type = entry.get("match_type")
            record.score = entry.get("score")
            record.tier = entry.get("tier")
            record.distance_km = entry.get("distance_km")
        elif "lat" in entry:
            record.resolution_outcome = "caller_coords"
            record.tier = entry.get("tier")
        elif entry.get("needs_confirmation"):
            # The best guess is logged, but `spot_id` stays empty: nothing resolved.
            record.resolution_outcome = "needs_confirmation"
            best = entry["candidates"][0]
            record.match_type = best.get("match_type")
            record.score = best.get("score")
            record.tier = best.get("tier")
            record.distance_km = best.get("distance_km")

        if "forecast" in entry:
            record.forecast_status = "ok"
        elif record.resolution_outcome in ("resolved", "caller_coords"):
            record.forecast_status = "failed"

        records.append(record)
    return records


def _without_prose(node: object, *, in_properties: bool = False) -> object:
    """A JSON schema minus titles and descriptions. Keys directly under
    `properties` are field names, so a field called `title` is kept."""
    if isinstance(node, dict):
        return {
            key: _without_prose(value, in_properties=key == "properties" and not in_properties)
            for key, value in node.items()
            if in_properties or key not in PROSE_KEYWORDS
        }
    if isinstance(node, list):
        return [_without_prose(item) for item in node]
    return node


def schema_fingerprint(schema: dict) -> tuple[str, str]:
    """`(hash, canonical_json)` for a published tool schema."""
    canonical = json.dumps(
        {"revision": SCHEMA_REVISION, "schema": _without_prose(schema)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest(), canonical


def _caller(ctx: object) -> tuple[str | None, str | None]:
    """`(client_name, session_id)` as far as the request says. Never raises."""
    client_name = session_id = None
    if ctx is None:
        return client_name, session_id
    try:
        params = ctx.session.client_params
        if params is not None and params.client_info is not None:
            client_name = params.client_info.name
    except Exception:  # noqa: BLE001 -- best effort, logging only
        pass
    try:
        headers = ctx.headers
        if headers is not None:
            session_id = headers.get("mcp-session-id")
    except Exception:  # noqa: BLE001 -- best effort, logging only
        pass
    return client_name, session_id


def _dumps(value: object) -> str | None:
    if value is None:
        return None
    return json.dumps(value, default=str)


@dataclass
class CallWatch:
    """The call rows written while a `watch_calls` block was open."""

    session_id: str | None = None
    ids: list[int] = field(default_factory=list)

    @property
    def call_id(self) -> int | None:
        """The row one tool call produced: the only one seen, or None. Two
        rows means something else was writing at the same time, and a link
        that might be to the wrong row is worse than none."""
        return self.ids[0] if len(self.ids) == 1 else None


@contextmanager
def watch_calls(log: "TrafficLog | None", *, session_id: str | None = None) -> Iterator[CallWatch]:
    """Collect the id of each call row `log` writes while the block runs.

    This is how whoever made a tool call learns which row it became, so a
    record of the call can point at it:

        with watch_calls(log, session_id=conversation_id) as watch:
            await call_the_tool(...)
        row = watch.call_id

    It follows the log rather than the caller's task, so it works when the
    tool runs somewhere else in the process, as it does behind an MCP client.
    `session_id` narrows it to rows written for that session, which is what
    keeps one conversation from collecting another's rows on a server that is
    answering several at once. With no log, or one that is switched off or
    failing, nothing is collected and `call_id` is None.
    """
    watch = CallWatch(session_id=session_id)
    if log is None:
        yield watch
        return
    with log._lock:
        log._watches.append(watch)
    try:
        yield watch
    finally:
        with log._lock:
            log._watches.remove(watch)


class TrafficLog:
    def __init__(self, path: pathlib.Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._warned = False
        self._watches: list[CallWatch] = []

    @classmethod
    def from_env(cls) -> "TrafficLog":
        value = os.environ.get("TRAFFIC_LOG", "").strip()
        if value.lower() == "off":
            return cls(None)
        return cls(pathlib.Path(value or DEFAULT_PATH))

    @asynccontextmanager
    async def logged_external_call(
        self,
        *,
        provider: str,
        purpose: str,
        lat: float | None = None,
        lon: float | None = None,
        query: str | None = None,
    ):
        """Times one outbound call to a third-party API (Open-Meteo, a
        geocoder, ...) and records it to `external_api_calls`.

        Yields an `ExternalCallOutcome` the caller fills in as it learns more
        (e.g. `http_status` once a response arrives). Recorded as `status="ok"`
        unless the block raises or sets `.error` itself, in which case the
        raised exception is used. Never raises on its own account -- logging
        cannot fail a request.
        """
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        started = time.monotonic()
        outcome = ExternalCallOutcome()
        try:
            yield outcome
        except BaseException as exc:
            if outcome.error is None:
                outcome.error = repr(exc)
            raise
        finally:
            record = ExternalCallRecord(
                ts=ts,
                provider=provider,
                purpose=purpose,
                duration_ms=round((time.monotonic() - started) * 1000),
                status="error" if outcome.error else "ok",
                http_status=outcome.http_status,
                lat=lat,
                lon=lon,
                query=query,
                error=outcome.error,
            )
            pending = _pending_external_calls.get()
            if pending is not None:
                pending.append(record)
            else:
                self.record_external_call(record)

    def logs_calls(self, *, max_spots: int, schema: Callable[[], Awaitable[dict]]):
        """Decorator for get_wind_forecast: log every call that reaches it,
        including ones that raise.

        Keeps the tool's signature (functools.wraps), so the MCP schema and the
        SDK's `ctx` injection are unchanged. The `ctx` argument is read for
        caller info and left out of `request_json`. `schema` returns the tool's
        published schemas; it is read once per process.
        """

        def decorate(fn):
            signature = inspect.signature(fn)
            fingerprint: tuple[str, str] | None = None

            async def current_fingerprint() -> tuple[str, str] | None:
                """Read once per process; retried if reading failed."""
                nonlocal fingerprint
                if fingerprint is None:
                    try:
                        fingerprint = schema_fingerprint(await schema())
                    except Exception:  # noqa: BLE001 -- logging cannot fail a request
                        logger.warning("Could not read the tool schema.")
                return fingerprint

            @functools.wraps(fn)
            async def wrapper(*args, **kwargs):
                ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                started = time.monotonic()
                arguments = signature.bind(*args, **kwargs)
                arguments.apply_defaults()
                request = dict(arguments.arguments)
                client_name, session_id = _caller(request.pop("ctx", None))
                request = to_jsonable_python(request)
                call_schema = await current_fingerprint()

                response = None
                exception = None
                external_calls: list[ExternalCallRecord] = []
                token = _pending_external_calls.set(external_calls)
                try:
                    response = await fn(*args, **kwargs)
                    return response
                except BaseException as exc:
                    exception = repr(exc)
                    raise
                finally:
                    _pending_external_calls.reset(token)
                    duration_ms = round((time.monotonic() - started) * 1000)
                    try:
                        # The response as sent: unset fields omitted.
                        response_data = to_jsonable_python(response)
                        spots = spot_records(request, response_data, max_spots)
                    except Exception:  # noqa: BLE001 -- logging cannot fail a request
                        logger.warning("Could not read spot rows from response.")
                        response_data, spots = None, []
                    self.record_call(
                        ts=ts,
                        duration_ms=duration_ms,
                        schema=call_schema,
                        request=request,
                        response=response_data,
                        spots=spots,
                        external_calls=external_calls,
                        exception=exception,
                        client_name=client_name,
                        session_id=session_id,
                    )

            return wrapper

        return decorate

    def record_call(
        self,
        *,
        ts: str,
        duration_ms: int | None,
        schema: tuple[str, str] | None,
        request: dict,
        response: dict | None,
        spots: list[SpotRecord],
        external_calls: Sequence[ExternalCallRecord] = (),
        exception: str | None = None,
        client_name: str | None = None,
        session_id: str | None = None,
    ) -> int | None:
        """Write one call, its spots, and the external calls it made in one
        transaction, and return the call row's id, or None if nothing was
        written. Never raises -- logging cannot fail a request."""

        def insert(conn: sqlite3.Connection) -> int:
            schema_id = None
            if schema is not None:
                schema_hash, schema_json = schema
                conn.execute(INSERT_SCHEMA, (schema_hash, schema_json, ts))
                [schema_id] = conn.execute(SELECT_SCHEMA, (schema_hash,)).fetchone()
            cursor = conn.execute(
                INSERT_CALL,
                (
                    ts,
                    duration_ms,
                    schema_id,
                    exception,
                    client_name,
                    session_id,
                    _dumps(request),
                    _dumps(response),
                ),
            )
            conn.executemany(
                INSERT_SPOT,
                [(cursor.lastrowid, *astuple(spot)) for spot in spots],
            )
            conn.executemany(
                INSERT_EXTERNAL_CALL,
                [(cursor.lastrowid, *astuple(call)) for call in external_calls],
            )
            return cursor.lastrowid

        call_id = self._write(insert)
        if call_id is not None:
            with self._lock:
                for watch in self._watches:
                    if watch.session_id is None or watch.session_id == session_id:
                        watch.ids.append(call_id)
        return call_id

    def record_external_call(self, record: ExternalCallRecord) -> None:
        """Write one outbound call made outside any tool call, so with no
        `call_id`. Never raises -- logging cannot fail a request."""
        self._write(lambda conn: conn.execute(INSERT_EXTERNAL_CALL, (None, *astuple(record))))

    def _write(self, insert: Callable[[sqlite3.Connection], object]):
        """Run `insert` in one transaction against the log and return what it
        returned, or None if the log is off or could not be written. Never
        raises -- logging cannot fail a request."""
        if self.path is None:
            return None
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(self.path)
                try:
                    conn.executescript(SCHEMA)
                    with conn:
                        return insert(conn)
                finally:
                    conn.close()
        except Exception:
            if not self._warned:
                self._warned = True
                logger.warning("Traffic log unavailable at %s; continuing.", self.path)
            return None
