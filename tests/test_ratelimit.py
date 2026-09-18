"""Test the daily budget and how the forecast client reports it."""

import asyncio
import json
import pathlib

import httpx
import pytest
from conftest import rows

from app import forecast
from app.audit import TrafficLog
from app.forecast import ForecastUnavailable, fetch_forecast
from app.ratelimit import BudgetExhausted, DailyBudget

PAYLOAD = json.loads(
    (pathlib.Path(__file__).parent / "fixtures" / "open_meteo_crissy.json").read_text(
        encoding="utf-8"
    )
)

DAY = 86400.0


class Clock:
    def __init__(self):
        self.now = 1_700_000_000.0

    def __call__(self):
        return self.now


def _spend(budget, times):
    async def go():
        for _ in range(times):
            async with budget:
                pass

    asyncio.run(go())


def test_refuses_once_the_limit_is_spent():
    budget = DailyBudget(3, name="test upstream", now=Clock())
    _spend(budget, 3)
    with pytest.raises(BudgetExhausted, match="test upstream"):
        _spend(budget, 1)


def test_resets_on_the_next_utc_day():
    clock = Clock()
    budget = DailyBudget(2, now=clock)
    _spend(budget, 2)
    clock.now += DAY
    _spend(budget, 2)


def test_limit_must_be_positive():
    with pytest.raises(ValueError):
        DailyBudget(0)


def _fetch(log, calls):
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=PAYLOAD)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_forecast(client, 37.8, -122.4, 6, log)

    return asyncio.run(go())


def test_spent_budget_makes_no_request_and_is_logged(monkeypatch, tmp_path):
    monkeypatch.setattr(forecast, "_BUDGET", DailyBudget(1, now=Clock()))
    path = tmp_path / "traffic.db"
    log = TrafficLog(path)
    calls = []

    _fetch(log, calls)
    with pytest.raises(ForecastUnavailable, match="daily Open-Meteo allowance"):
        _fetch(log, calls)

    assert len(calls) == 1
    errors = [r["error"] for r in rows(path, "SELECT error FROM external_api_calls ORDER BY id")]
    assert errors == [None, "budget_exhausted"]
