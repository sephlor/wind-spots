"""A one-box page for trying the tool by hand.

`GET /demo` serves the page; `POST /demo/run` calls `get_wind_forecast` for one
name and returns the arguments it was called with and what came back, as the
tool produced them.
"""

import json
import os
import pathlib
from collections.abc import Awaitable, Callable
from types import SimpleNamespace

from pydantic_core import to_jsonable_python
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

from app.ratelimit import BudgetExhausted, DailyBudget

PAGE = pathlib.Path(__file__).with_name("demo.html").read_text()

TOOL = "get_wind_forecast"
HOURS = 6
MAX_NAME_CHARS = 100
MAX_BODY_BYTES = 1024

# The name the traffic log records for calls made here.
CLIENT_NAME = "wind-demo-web"

# Public and unauthenticated, so runs are capped per day across everyone to
# prevent spending all of the day's Open-Meteo budget.
DAILY_RUN_BUDGET = int(os.environ.get("DEMO_DAILY_RUNS", "3000"))
_BUDGET = DailyBudget(DAILY_RUN_BUDGET, name="demo runs")


class _DemoCaller:
    """Stands in for the MCP request context, so the traffic log can tell
    calls made here from connector calls."""

    def __init__(self) -> None:
        info = SimpleNamespace(name=CLIENT_NAME)
        self.session = SimpleNamespace(client_params=SimpleNamespace(client_info=info))
        self.headers = None


class DemoPage:
    """The page and its run endpoint."""

    def __init__(self, forecast: Callable[..., Awaitable]) -> None:
        self._forecast = forecast

    async def page(self, request: Request) -> Response:
        return HTMLResponse(PAGE)

    async def run(self, request: Request) -> Response:
        # Only JSON, so another site's form can't post here on a visitor's behalf.
        if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
            return JSONResponse({"error": "Send application/json."}, status_code=415)

        name = await self._read_name(request)
        if name is None:
            return JSONResponse({"error": "Send a spot name of up to 100 characters."}, status_code=400)

        arguments = {"spots": [name], "hours": HOURS}
        try:
            async with _BUDGET:
                response = await self._forecast(**arguments, ctx=_DemoCaller())
        except BudgetExhausted:
            return JSONResponse({"error": "Daily limit reached. It resets at 00:00 UTC."}, status_code=503)
        except Exception:  # noqa: BLE001 -- a bad request must not become a traceback page
            return JSONResponse({"error": "The tool raised an error."}, status_code=500)

        return JSONResponse(
            {"request": {"tool": TOOL, "arguments": arguments}, "response": to_jsonable_python(response)}
        )

    async def _read_name(self, request: Request) -> str | None:
        body = b""
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY_BYTES:
                return None
        try:
            payload = json.loads(body)
        except ValueError:
            return None
        name = payload.get("name") if isinstance(payload, dict) else None
        if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME_CHARS:
            return None
        return name.strip()
