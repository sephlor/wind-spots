"""
Test the Open-Meteo geocoder with offline MockTransport.
"""

import asyncio

import httpx
import pytest
from conftest import rows

from app import geocode
from app.audit import TrafficLog
from app.geocode import RESULT_POOL, GeocodeResult, OpenMeteoGeocoder
from app.ratelimit import DailyBudget

NO_LOG = TrafficLog(None)


def _hit(name="Point Richmond", lat=37.90965, lon=-122.39053, code="CAPE", admin1="California"):
    return {
        "name": name, "latitude": lat, "longitude": lon,
        "feature_code": code, "admin1": admin1,
    }


def _run(handler, log=NO_LOG, name="Point Richmond"):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await OpenMeteoGeocoder(log, client).geocode(name)

    return asyncio.run(go())


def _answers(payload):
    return lambda request: httpx.Response(200, json=payload)


def test_results_come_back_in_the_backends_order():
    payload = {"results": [_hit(admin1="Wisconsin", lat=44.3, lon=-89.2), _hit()]}
    found = _run(_answers(payload))
    assert found == (
        GeocodeResult("Point Richmond", 44.3, -89.2, "Wisconsin"),
        GeocodeResult("Point Richmond", 37.90965, -122.39053, "California"),
    )


def test_asks_for_a_long_list_and_sends_the_name():
    seen = []

    def handler(request):
        seen.append(request.url.params)
        return httpx.Response(200, json={})

    _run(handler, name="Sausalito")
    [params] = seen
    assert params["name"] == "Sausalito"
    assert params["count"] == str(RESULT_POOL)


def test_a_name_with_no_results_is_empty():
    # Open-Meteo leaves `results` out entirely when nothing matches.
    assert _run(_answers({"generationtime_ms": 0.3})) == ()


@pytest.mark.parametrize("code", ["MT", "PK", "RDGE", "SPUR", "SLP", "VLC", "PASS", "HLL"])
def test_landforms_are_dropped(code):
    assert _run(_answers({"results": [_hit(code=code)]})) == ()


def test_water_and_populated_places_are_kept():
    payload = {"results": [_hit(code=code) for code in ("PPL", "BCH", "LK", "CAPE", "BAY")]}
    assert len(_run(_answers(payload))) == 5


@pytest.mark.parametrize(
    "bad",
    [
        "not a dict",
        {"name": "x", "latitude": 1},
        {"name": "x", "latitude": "north", "longitude": 1},
        {"name": "x", "latitude": None, "longitude": 1},
        {"name": "x", "latitude": 91, "longitude": 0},
        {"name": "x", "latitude": 0, "longitude": -181},
        {"name": "  ", "latitude": 0, "longitude": 0},
        {"latitude": 0, "longitude": 0},
    ],
)
def test_malformed_results_are_skipped_and_the_rest_kept(bad):
    found = _run(_answers({"results": [bad, _hit()]}))
    assert [r.name for r in found] == ["Point Richmond"]


@pytest.mark.parametrize("payload", [[], "text", None, {"results": "nope"}])
def test_a_response_of_the_wrong_shape_is_empty(payload):
    assert _run(_answers(payload)) == ()


def test_area_is_optional_and_must_be_text():
    payload = {"results": [{**_hit(), "admin1": 7}, {"name": "X", "latitude": 1, "longitude": 2}]}
    assert [r.area for r in _run(_answers(payload))] == [None, None]


# --- failure is "unknown", never an exception -------------------------------


@pytest.mark.parametrize(
    "handler, error",
    [
        (lambda r: httpx.Response(500), "http_error"),
        (lambda r: httpx.Response(429), "rate_limited"),
        (lambda r: httpx.Response(200, content=b"<html>"), "unparseable_response"),
    ],
)
def test_upstream_failures_are_empty_and_logged(tmp_path, handler, error):
    log = TrafficLog(tmp_path / "traffic.db")
    assert _run(handler, log) == ()

    [call] = rows(log.path, "SELECT * FROM external_api_calls")
    assert (call["provider"], call["purpose"], call["query"]) == (
        "open-meteo", "geocode", "Point Richmond",
    )
    assert call["status"] == "error"
    assert error in call["error"]


def test_a_timeout_is_empty_and_logged(tmp_path):
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    log = TrafficLog(tmp_path / "traffic.db")
    assert _run(handler, log) == ()
    [call] = rows(log.path, "SELECT * FROM external_api_calls")
    assert "timeout" in call["error"]


def test_a_transport_error_is_empty():
    def handler(request):
        raise httpx.ConnectError("down", request=request)

    assert _run(handler) == ()


def test_a_successful_call_is_logged(tmp_path):
    log = TrafficLog(tmp_path / "traffic.db")
    _run(_answers({"results": [_hit()]}), log)
    [call] = rows(log.path, "SELECT * FROM external_api_calls")
    assert (call["status"], call["http_status"]) == ("ok", 200)


def test_an_exhausted_budget_makes_no_call_and_is_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(geocode, "_BUDGET", DailyBudget(1, name="test"))
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"results": [_hit()]})

    log = TrafficLog(tmp_path / "traffic.db")
    assert len(_run(handler, log)) == 1
    assert _run(handler, log) == ()
    assert len(calls) == 1

    errors = [c["error"] for c in rows(log.path, "SELECT error FROM external_api_calls ORDER BY id")]
    assert errors == [None, "budget_exhausted"]
