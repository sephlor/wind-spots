"""
What the MCP tool does with a geocoded name, through the real tool interface.
"""

import asyncio

import pytest
from mcp.client import Client
from mcp.types import Implementation

import app.server as server
from app.forecast import ATTRIBUTION, CurrentConditions, Forecast
from app.gazetteer import Gazetteer
from app.geocode import ATTRIBUTION as GEOCODE_ATTRIBUTION
from app.geocode import GeocodeResult
from app.models import Region, Spot, Tier
from app.resolver import Resolver

CRISSY_FIELD = Spot(
    id="crissy-field", name="Crissy Field", lat=37.8043, lon=-122.4658,
    slug="crissy-field", region=Region("US", "CA", "San Francisco"), tier=Tier.CURATED,
)

RICHMOND = GeocodeResult("Point Richmond", 37.90965, -122.39053, "California")
BAY_AREA = {"lat": 37.8, "lon": -122.3}

FORECAST = Forecast(
    current=CurrentConditions(
        time="2026-01-01T14:00", day="Thu", wind_speed_kt=15.0, wind_gusts_kt=20.0,
        wind_direction_deg=270.0, wind_direction_compass="W", temperature_f=60.0,
    ),
    hourly=(),
    available_from="2026-09-16T00:00",
    available_to="2026-09-17T23:00",
)


class StubGeocoder:
    def __init__(self, *results):
        self.results = results
        self.asked = []

    async def geocode(self, name):
        self.asked.append(name)
        return self.results


@pytest.fixture
def geocoder(monkeypatch):
    stub = StubGeocoder(RICHMOND)
    monkeypatch.setattr(server, "RESOLVER", Resolver(Gazetteer((CRISSY_FIELD,)), geocoder=stub))

    fetched = []

    async def fake(client, lat, lon, hours, log, start=None):
        fetched.append((lat, lon))
        return FORECAST

    monkeypatch.setattr(server, "fetch_forecast", fake)
    stub.fetched = fetched
    return stub


def call_tool(arguments):
    async def run():
        async with Client(
            server.mcp, client_info=Implementation(name="pytest-client", version="0")
        ) as client:
            return await client.call_tool("get_wind_forecast", arguments)

    return asyncio.run(run()).structured_content


def test_a_geocoded_spot_is_forecast_and_marked_as_a_map_position(geocoder):
    response = call_tool({"spots": ["Point Richmond"], "near": BAY_AREA})

    [spot] = response["forecasts"]
    assert spot["tier"] == "geocoded"
    assert spot["match_type"] == "geocoded"
    assert spot["spot"] == "Point Richmond, California"
    assert (spot["lat"], spot["lon"]) == (RICHMOND.lat, RICHMOND.lon)
    assert "not a verified launch" in spot["note"]
    assert "forecast" in spot
    assert geocoder.fetched == [(RICHMOND.lat, RICHMOND.lon)]


def test_geocoding_is_credited_only_when_it_was_used(geocoder):
    geocoded = call_tool({"spots": ["Point Richmond"], "near": BAY_AREA})
    curated = call_tool({"spots": ["Crissy Field"], "near": BAY_AREA})

    assert geocoded["attribution"] == f"{ATTRIBUTION} {GEOCODE_ATTRIBUTION}"
    assert curated["attribution"] == ATTRIBUTION


def test_a_curated_spot_has_no_geocode_note_and_costs_no_lookup(geocoder):
    [spot] = call_tool({"spots": ["Crissy Field"], "near": BAY_AREA})["forecasts"]
    assert spot["tier"] == "curated"
    assert "note" not in spot
    assert geocoder.asked == []


def test_a_name_with_no_near_hint_is_unresolved_and_not_looked_up(geocoder):
    [spot] = call_tool({"spots": ["Point Richmond"]})["forecasts"]
    assert "Couldn't resolve" in spot["error"]
    assert geocoder.asked == []
    assert geocoder.fetched == []


def test_a_name_far_from_the_near_hint_is_unresolved(geocoder):
    [spot] = call_tool({"spots": ["Point Richmond"], "near": {"lat": 51.5, "lon": -0.1}})["forecasts"]
    assert "Couldn't resolve" in spot["error"]
    assert geocoder.fetched == []


def test_callers_coordinates_are_used_without_a_lookup(geocoder):
    """
    The caller has already placed it, so the geocoder's answer would only be
    a worse one to throw away.
    """
    spot_query = {"name": "Point Richmond", "lat": 37.91, "lon": -122.4}
    [spot] = call_tool({"spots": [spot_query], "near": BAY_AREA})["forecasts"]

    assert spot["tier"] == "unknown"
    assert "came from the caller" in spot["note"]
    assert (spot["lat"], spot["lon"]) == (37.91, -122.4)
    assert geocoder.asked == []
