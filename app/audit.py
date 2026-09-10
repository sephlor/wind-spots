"""Resolution log. One row per spot asked for, misses included.

A query that resolves to nothing is a folk name the gazetteer hasn't learned,
and it is invisible unless something writes it down.
"""

import logging
import os
import pathlib
import sqlite3
import threading
from datetime import datetime, timezone

DEFAULT_PATH = "/var/lib/wind/traffic.db"

# ~11 km. Only a region is ever used for ranking, so only a region is stored.
COORD_PRECISION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id         INTEGER PRIMARY KEY,
    ts         TEXT    NOT NULL,
    query      TEXT    NOT NULL,
    near       TEXT,
    spot_id    TEXT,
    match_type TEXT,
    score      REAL,
    ok         INTEGER NOT NULL,
    error      TEXT
);
"""

INSERT = (
    "INSERT INTO calls (ts, query, near, spot_id, match_type, score, ok, error)"
    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)

logger = logging.getLogger(__name__)


def _coarse(near: tuple[float, float] | None) -> str | None:
    if near is None:
        return None
    lat, lon = near
    return f"{round(lat, COORD_PRECISION)},{round(lon, COORD_PRECISION)}"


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

    def record(
        self,
        query: str,
        *,
        near: tuple[float, float] | None = None,
        spot_id: str | None = None,
        match_type: str | None = None,
        score: float | None = None,
        ok: bool = True,
        error: str | None = None,
    ) -> None:
        """Write one row. Never raises -- logging cannot fail a request."""
        if self.path is None:
            return
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with sqlite3.connect(self.path) as conn:
                    conn.execute(SCHEMA)
                    conn.execute(
                        INSERT,
                        (
                            datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            query,
                            _coarse(near),
                            spot_id,
                            match_type,
                            score,
                            int(ok),
                            error,
                        ),
                    )
        except Exception:
            if not self._warned:
                self._warned = True
                logger.warning("Traffic log unavailable at %s; continuing.", self.path)
