"""
The demo page: what it serves, what a run sends to the tool and returns, and its limits.
"""

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

import app.demo as demo
from app.demo import DemoPage
from app.ratelimit import DailyBudget

RESPONSE = {"forecasts": [{"spot": "Crissy Field"}], "attribution": "attr"}


class FakeTool:
    def __init__(self):
        self.calls = []

    async def __call__(self, spots, hours=6, near=None, ctx=None):
        self.calls.append({"spots": spots, "hours": hours, "caller": ctx})
        return RESPONSE


@pytest.fixture(autouse=True)
def fresh_budget(monkeypatch):
    """The budget is process-wide, so each test gets its own."""
    monkeypatch.setattr(demo, "_BUDGET", DailyBudget(300))


def client(tool=None):
    page = DemoPage(tool or FakeTool())
    routes = [
        Route("/demo", page.page, methods=["GET"]),
        Route("/demo/run", page.run, methods=["POST"]),
    ]
    return TestClient(Starlette(routes=routes))


def run(c, name="crissy field"):
    return c.post("/demo/run", json={"name": name})


def test_the_page_is_served():
    response = client().get("/demo")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "/demo/run" in response.text


def test_a_run_returns_the_request_and_the_response():
    tool = FakeTool()
    body = run(client(tool), "  crissy field ").json()

    assert body["request"] == {
        "tool": "get_wind_forecast",
        "arguments": {"spots": ["crissy field"], "hours": 6},
    }
    assert body["response"] == RESPONSE
    assert tool.calls[0]["spots"] == ["crissy field"]


def test_the_run_is_tagged_in_the_traffic_log():
    tool = FakeTool()
    run(client(tool))
    assert tool.calls[0]["caller"].session.client_params.client_info.name == demo.CLIENT_NAME


def test_the_pages_script_posts_to_the_route_that_exists():
    assert 'fetch("/demo/run"' in demo.PAGE


@pytest.mark.parametrize("body", [b"nope", b"[]", b"{}", b'{"name": 5}', b'{"name": "  "}'])
def test_bad_bodies_are_400(body):
    response = client().post("/demo/run", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 400


def test_long_names_and_bodies_are_400():
    c = client()
    assert run(c, "x" * (demo.MAX_NAME_CHARS + 1)).status_code == 400
    assert c.post("/demo/run", content=b"{" + b" " * 2000 + b"}", headers={"Content-Type": "application/json"}).status_code == 400


def test_a_form_post_is_refused():
    tool = FakeTool()
    response = client(tool).post("/demo/run", content=b'{"name": "crissy"}', headers={"Content-Type": "text/plain"})
    assert response.status_code == 415
    assert tool.calls == []


def test_the_daily_cap_stops_runs(monkeypatch):
    monkeypatch.setattr(demo, "_BUDGET", DailyBudget(1))
    c = client()
    assert run(c).status_code == 200
    assert run(c).status_code == 503


def test_a_crash_in_the_tool_is_a_500_without_details():
    async def broken(**kwargs):
        raise RuntimeError("boom")

    response = run(client(broken))
    assert response.status_code == 500
    assert "boom" not in response.text
