"""
Root conftest.

Importing `app.server` builds its TrafficLog from the environment, which by
default writes to /var/lib/wind/traffic.db. Switch it off before any test module
can import the server, so a test run never appends fixture queries to a real log.

It builds the chat page too, which refuses to start when its log cannot be
written. That is switched off the same way; the chat tests pass their own path.
"""

import os
import sqlite3

os.environ["TRAFFIC_LOG"] = "off"
os.environ["CHAT_LOG"] = "off"


def rows(path, sql, *params):
    """Rows of a query against a traffic log file, as dicts."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(sql, params)]
    finally:
        conn.close()
