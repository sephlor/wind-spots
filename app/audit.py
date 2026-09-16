"""Traffic log. One row per get_wind_forecast call, one row per spot asked for.

A query that resolves to nothing is a folk name the gazetteer hasn't learned,
and it is invisible unless something writes it down.

The call row keeps the raw request and response. Anything derivable from them
(hours, near, counts, status) comes from the summary view, not a column. Spot
rows are read off the request and response.
"""

import functools
import inspect
import json
import logging
import os
import pathlib
import sqlite3
import threading
import time
from dataclasses import asdict, astuple, dataclass, fields, is_dataclass
from datetime import datetime, timezone

DEFAULT_PATH = "/var/lib/wind/traffic.db"

# Bump when the shape of request_json or response_json changes.
SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS get_wind_forecast_calls (
    id             INTEGER PRIMARY KEY,
    ts             TEXT    NOT NULL,
    duration_ms    INTEGER,
    schema_version INTEGER NOT NULL,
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

CREATE VIEW IF NOT EXISTS get_wind_forecast_calls_summary AS
SELECT c.id, c.ts, c.duration_ms, c.client_name, c.session_id, c.exception,
       json_extract(c.request_json, '$.hours')          AS hours,
       json_extract(c.request_json, '$.near.lat')       AS near_lat,
       json_extract(c.request_json, '$.near.lon')       AS near_lon,
       json_extract(c.request_json, '$.near.radius_km') AS near_radius_km,
       COUNT(s.id)                                               AS spot_count,
       SUM(s.resolution_outcome IN ('resolved', 'caller_coords')) AS located_count,
       SUM(s.forecast_status = 'ok')                             AS forecast_count,
       CASE WHEN c.exception IS NOT NULL                     THEN 'exception'
            WHEN SUM(s.forecast_status = 'ok') = COUNT(s.id) THEN 'ok'
            WHEN SUM(s.forecast_status = 'ok') = 0           THEN 'failed'
            ELSE 'partial' END                                   AS status
FROM get_wind_forecast_calls c
LEFT JOIN get_wind_forecast_spots s ON s.call_id = c.id
GROUP BY c.id;
"""

INSERT_CALL = (
    "INSERT INTO get_wind_forecast_calls (ts, duration_ms, schema_version,"
    " exception, client_name, session_id, request_json, response_json)"
    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)

logger = logging.getLogger(__name__)


@dataclass
class SpotRecord:
    """One requested spot, filled in as the call runs."""

    position: int
    query: str
    input_form: str  # string | object
    query_lat: float | None = None
    query_lon: float | None = None
    resolution_outcome: str = "unresolved"  # resolved | caller_coords | unresolved | over_limit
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
    from caller coordinates carries `lat` but no `id`, a fetched spot carries
    `forecast`, and any failure carries `error`. Bump SCHEMA_VERSION if that
    changes.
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

        if "forecast" in entry:
            record.forecast_status = "ok"
        elif record.resolution_outcome in ("resolved", "caller_coords"):
            record.forecast_status = "failed"

        records.append(record)
    return records


def _jsonable(value: object) -> object:
    """A tool argument as a plain JSON-able value."""
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return value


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


class TrafficLog:
    def __init__(self, path: pathlib.Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._warned = False

    @classmethod
    def from_env(cls) -> "TrafficLog":
        value = os.environ.get("TRAFFIC_LOG", "").strip()
        if value.lower() == "off":
            return cls(None)
        return cls(pathlib.Path(value or DEFAULT_PATH))

    def logs_calls(self, *, max_spots: int):
        """Decorator for get_wind_forecast: log every call that reaches it,
        including ones that raise.

        Keeps the tool's signature (functools.wraps), so the MCP schema and the
        SDK's `ctx` injection are unchanged. The `ctx` argument is read for
        caller info and left out of `request_json`.
        """

        def decorate(fn):
            signature = inspect.signature(fn)

            @functools.wraps(fn)
            async def wrapper(*args, **kwargs):
                ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                started = time.monotonic()
                arguments = signature.bind(*args, **kwargs)
                arguments.apply_defaults()
                request = dict(arguments.arguments)
                client_name, session_id = _caller(request.pop("ctx", None))
                request = {name: _jsonable(value) for name, value in request.items()}

                response = None
                exception = None
                try:
                    response = await fn(*args, **kwargs)
                    return response
                except Exception as exc:
                    exception = repr(exc)
                    raise
                finally:
                    try:
                        spots = spot_records(request, response, max_spots)
                    except Exception:  # noqa: BLE001 -- logging cannot fail a request
                        logger.warning("Could not read spot rows from response.")
                        spots = []
                    self.record_call(
                        ts=ts,
                        duration_ms=round((time.monotonic() - started) * 1000),
                        request=request,
                        response=response,
                        spots=spots,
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
        request: dict,
        response: dict | None,
        spots: list[SpotRecord],
        exception: str | None = None,
        client_name: str | None = None,
        session_id: str | None = None,
    ) -> None:
        """Write one call and its spots in one transaction. Never raises --
        logging cannot fail a request."""
        if self.path is None:
            return
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(self.path)
                try:
                    conn.executescript(SCHEMA)
                    with conn:
                        cursor = conn.execute(
                            INSERT_CALL,
                            (
                                ts,
                                duration_ms,
                                SCHEMA_VERSION,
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
                finally:
                    conn.close()
        except Exception:
            if not self._warned:
                self._warned = True
                logger.warning("Traffic log unavailable at %s; continuing.", self.path)
