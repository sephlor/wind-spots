"""
Root conftest.

Importing `app.server` builds its TrafficLog from the environment, which by
default writes to /var/lib/wind/traffic.db. Switch it off before any test module
can import the server, so a test run never appends fixture queries to a real log.
"""

import os

os.environ["TRAFFIC_LOG"] = "off"
