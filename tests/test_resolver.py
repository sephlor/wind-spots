"""
Resolver behaviour on a small fixed corpus.
"""

import asyncio
import json
import pathlib

import pytest

from app.gazetteer import Gazetteer
from app.geocode import GeocodeResult
from app.models import GeoBias, MatchType, Region, Spot, Tier
from app.resolver import (
    ALIAS_SCORE,
    EXACT_SCORE,
    FUZZY_SCORE_CEILING,
    FUZZY_CONFIRM_BELOW,
    FUZZY_MIN_LENGTH,
    FUZZY_SCORE_CUTOFF,
    GEOCODE_SCORE,
    Resolver,
    haversine_km,
    needs_confirmation,
)

# --- spots fixture ---------------------------------------------------------

CRISSY_FIELD = Spot(
    id="crissy-field", name="Crissy Field", lat=37.8043, lon=-122.4658,
    slug="crissy-field", aliases=("crissy", "crissy fields"),
    region=Region("US", "CA", "San Francisco"), tier=Tier.CURATED,
)

# Two nearby launches
THIRD_AVE_ALIASES = ("third avenue", "3rd avenue", "3rd ave", "third ave", "third")
THIRD_AVE_UPPER = Spot(
    id="third-avenue-upper", name="Third Avenue (Upper Launch)", lat=37.574297, lon=-122.284132,
    slug="third-avenue-upper", aliases=THIRD_AVE_ALIASES,
    region=Region("US", "CA", "Peninsula"), tier=Tier.CURATED,
)
THIRD_AVE_LOWER = Spot(
    id="third-avenue-lower", name="Third Avenue (Lower Launch)", lat=37.573522, lon=-122.279242,
    slug="third-avenue-lower", aliases=THIRD_AVE_ALIASES,
    region=Region("US", "CA", "Peninsula"), tier=Tier.CURATED,
)

# Homonyms
LONG_BEACH_BB = Spot(
    id="long-beach-bb", name="Long Beach", lat=13.058631, lon=-59.49784,
    slug="long-beach-bb", aliases=("long bay",), region=Region("BB"), tier=Tier.CURATED,
)
LONG_BEACH_BC = Spot(
    id="long-beach-bc", name="Long Beach", lat=49.0667, lon=-125.7468,
    slug="long-beach-bc", aliases=("vancouver island long beach",),
    region=Region("CA", "BC", "Vancouver Island"), tier=Tier.COMMUNITY,
)
LONG_BEACH_CA = Spot(
    id="long-beach-ca-us", name="Long Beach", lat=33.7521, lon=-118.1351,
    slug="long-beach-ca-us", aliases=("belmont shore",),
    region=Region("US", "CA", "socal"), tier=Tier.CURATED,
)
LONG_BEACH_NY = Spot(
    id="long-beach-ny-us", name="Long Beach", lat=40.5827, lon=-73.6514,
    slug="long-beach-ny-us", region=Region("US", "NY"), tier=Tier.COMMUNITY,
)

SPOTS = (
    CRISSY_FIELD,
    THIRD_AVE_UPPER,
    THIRD_AVE_LOWER,
    LONG_BEACH_BB,
    LONG_BEACH_BC,
    LONG_BEACH_CA,
    LONG_BEACH_NY,
)

LONG_BEACH_SLUGS = {spot.slug for spot in (LONG_BEACH_BB, LONG_BEACH_BC, LONG_BEACH_CA, LONG_BEACH_NY)}

# --- where a query is asked from ------------------------------------------

EAST_OF_BOTH = GeoBias(lat=37.57, lon=-122.20)
WEST_OF_BOTH = GeoBias(lat=37.57, lon=-122.40)
FAR_AWAY = GeoBias(lat=-33.87, lon=151.21)  # Sydney
NEAR_BARBADOS = GeoBias(lat=13.1, lon=-59.5)
NEAR_VANCOUVER_ISLAND = GeoBias(lat=49.1, lon=-125.7)
NEAR_SOCAL = GeoBias(lat=33.8, lon=-118.1)
NEAR_NEW_YORK = GeoBias(lat=40.6, lon=-73.7)
BAY_AREA = GeoBias(lat=37.8, lon=-122.3)

# --- helpers --------------------------------------------------------------

RESOLVER = Resolver(Gazetteer(SPOTS))


def _resolve(query, **kwargs):
    """Run Resolver.resolve to completion, like `_run` in test_forecast."""
    return asyncio.run(RESOLVER.resolve(query, **kwargs))


def _ids(candidates):
    return {candidate.spot.id for candidate in candidates}


def _names(candidates):
    return [candidate.spot.name for candidate in candidates]


def _slugs(candidates):
    return [candidate.spot.slug for candidate in candidates]


# --- the layers ------------------------------------------------------------

def test_exact_name_scores_highest():
    hits = _resolve("Crissy Field")
    assert hits[0].spot.name == "Crissy Field"
    assert hits[0].score == EXACT_SCORE
    assert hits[0].match_type is MatchType.EXACT


def test_alias_resolves_to_its_spot():
    hits = _resolve("crissy")
    assert hits[0].spot.name == "Crissy Field"
    assert hits[0].score == ALIAS_SCORE
    assert hits[0].match_type is MatchType.ALIAS


def test_an_alias_returns_only_its_own_spot():
    hits = _resolve("belmont shore", limit=50)
    assert _slugs(hits) == ["long-beach-ca-us"]
    assert hits[0].score == ALIAS_SCORE


def test_typo_falls_to_fuzzy_and_stays_below_a_known_name():
    hits = _resolve("crissy feild")
    assert hits[0].spot.name == "Crissy Field"
    assert hits[0].match_type is MatchType.FUZZY
    assert hits[0].score <= FUZZY_SCORE_CEILING < ALIAS_SCORE


def test_fuzzy_score_follows_similarity():
    """No floor: a barely-passing match must not read as mid-confidence."""
    close = _resolve("crissy fielde")[0]
    looser = _resolve("crisy feld")[0]
    assert close.spot is looser.spot
    assert close.score > looser.score
    assert looser.score >= FUZZY_SCORE_CUTOFF / 100 * FUZZY_SCORE_CEILING
    assert looser.score > 0.7


def test_one_shared_word_is_not_a_match():
    """WRatio gives any shared word 85.5; that must stay below the cutoff."""
    assert _resolve("secret field") == []
    assert _resolve("blorpington field") == []


def test_a_miss_is_an_empty_list():
    """Never raises, never None -- 'no idea' is []."""
    assert _resolve("zzzz not a place") == []
    assert _resolve("   ") == []
    assert _resolve("") == []


def test_scores_are_ordered_descending():
    hits = _resolve("3rd ave")
    assert hits == sorted(hits, key=lambda c: -c.score)


# --- short names ------------------------------------------------------------

TREASURE_ISLAND = Spot(
    id="treasure-island", name="Treasure Island", lat=37.82, lon=-122.37,
    slug="treasure-island", aliases=("ti",), tier=Tier.CURATED,
)
STINSON_BEACH = Spot(
    id="stinson-beach", name="Stinson Beach", lat=37.9, lon=-122.64,
    slug="stinson-beach", tier=Tier.COMMUNITY,
)
RACE_TRACK = Spot(
    id="race-track", name="Race Track", lat=37.6, lon=-122.3,
    slug="race-track", aliases=("racetrack",), tier=Tier.CURATED,
)
RAK = Spot(id="rak", name="RAK", lat=25.7, lon=55.9, slug="rak", tier=Tier.COMMUNITY)
SHORT_NAME_RESOLVER = Resolver(Gazetteer((TREASURE_ISLAND, STINSON_BEACH, RACE_TRACK, RAK)))


def _resolve_short(query):
    return asyncio.run(SHORT_NAME_RESOLVER.resolve(query))


def test_a_short_alias_matches_only_itself():
    """"ti" is inside "stinson", and WRatio says so; it is still just an alias."""
    assert len("ti") < FUZZY_MIN_LENGTH
    hits = _resolve_short("ti")
    assert [c.spot.slug for c in hits] == ["treasure-island"]
    assert hits[0].match_type is MatchType.ALIAS


def test_a_short_query_never_falls_to_fuzzy():
    assert _resolve_short("rac") == []  # would be 0.77 for Race Track


def test_a_short_name_is_not_fuzzy_matched_inside_a_longer_query():
    """"rak" is inside "racetrak", but a typo of Race Track is Race Track."""
    assert len("rak") < FUZZY_MIN_LENGTH
    hits = _resolve_short("racetrak")
    assert [c.spot.slug for c in hits] == ["race-track"]
    # A short name is still found by its own name.
    assert [c.spot.slug for c in _resolve_short("rak")] == ["rak"]


def test_only_a_weak_fuzzy_match_needs_confirmation():
    exact, alias, close_typo, weak_typo = (
        _resolve("Crissy Field")[0],
        _resolve("crissy")[0],
        _resolve("crissy fielx")[0],
        _resolve("crisy feild")[0],
    )
    assert [c.match_type for c in (exact, alias, close_typo, weak_typo)] == [
        MatchType.EXACT, MatchType.ALIAS, MatchType.FUZZY, MatchType.FUZZY,
    ]
    assert not needs_confirmation(exact)
    assert not needs_confirmation(alias)
    assert close_typo.score >= FUZZY_CONFIRM_BELOW
    assert not needs_confirmation(close_typo)
    assert weak_typo.score < FUZZY_CONFIRM_BELOW
    assert needs_confirmation(weak_typo)


# --- haversine -------------------------------------------------------------

def test_haversine_is_zero_for_the_same_point():
    assert haversine_km(37.8043, -122.4658, 37.8043, -122.4658) == pytest.approx(0.0)


def test_haversine_is_symmetric():
    there = haversine_km(37.8043, -122.4658, 37.5743, -122.2841)
    back = haversine_km(37.5743, -122.2841, 37.8043, -122.4658)
    assert there == pytest.approx(back)


def test_haversine_matches_a_known_distance():
    """SF to NYC is ~4130 km. Loose tolerance -- this catches a wrong radius or
    a degrees/radians slip, not a rounding difference."""
    assert haversine_km(37.7749, -122.4194, 40.7128, -74.0060) == pytest.approx(4130, rel=0.01)


# --- bias ------------------------------------------------------------------

def test_bias_orders_but_never_removes():
    for query in ["3rd ave", "Long Beach", *(spot.name for spot in SPOTS)]:
        unbiased = _resolve(query, limit=None)
        biased = _resolve(query, bias=FAR_AWAY, limit=None)
        assert _ids(biased) == _ids(unbiased), query


def test_bias_breaks_a_tie_by_proximity():
    from_east = _names(_resolve("3rd ave", bias=EAST_OF_BOTH))
    from_west = _names(_resolve("3rd ave", bias=WEST_OF_BOTH))

    assert "Lower" in from_east[0], from_east
    assert "Upper" in from_west[0], from_west
    assert set(from_east) == set(from_west)


def test_bias_populates_distance_and_absence_leaves_it_none():
    for candidate in _resolve("3rd ave", bias=EAST_OF_BOTH):
        assert candidate.distance_km is not None
        assert candidate.distance_km >= 0

    for candidate in _resolve("3rd ave"):
        assert candidate.distance_km is None


def test_bias_does_not_outrank_score():
    """Proximity is a tiebreaker, not a promotion."""
    hits = _resolve("crissy", bias=FAR_AWAY, limit=50)
    assert hits[0].score == ALIAS_SCORE


def test_ranking_without_bias_is_unchanged_by_the_distance_term():
    hits = _resolve("3rd ave")
    assert _names(hits) == sorted(_names(hits))


def test_all_four_long_beaches_come_back_unbiased():
    hits = _resolve("Long Beach", limit=50)
    assert set(_slugs(hits)) == LONG_BEACH_SLUGS
    assert {candidate.score for candidate in hits} == {EXACT_SCORE}


@pytest.mark.parametrize(
    "bias, expected_slug",
    [
        (NEAR_BARBADOS, LONG_BEACH_BB.slug),
        (NEAR_VANCOUVER_ISLAND, LONG_BEACH_BC.slug),
        (NEAR_SOCAL, LONG_BEACH_CA.slug),
        (NEAR_NEW_YORK, LONG_BEACH_NY.slug),
    ],
)
def test_bias_picks_the_local_long_beach(bias, expected_slug):
    """Each Long Beach leads when asked from near it but the other three still
    come back."""
    hits = _resolve("Long Beach", bias=bias, limit=50)
    assert hits[0].spot.slug == expected_slug
    assert set(_slugs(hits)) == LONG_BEACH_SLUGS


def test_long_beach_distances_are_ordered_ascending():
    hits = _resolve("Long Beach", bias=NEAR_SOCAL, limit=50)
    distances = [candidate.distance_km for candidate in hits]
    assert distances == sorted(distances)


def test_the_nearest_long_beach_is_essentially_at_the_bias():
    """
    Catches a lat/long swap in `_distance`.
    """
    hits = _resolve("Long Beach", bias=NEAR_SOCAL, limit=50)
    assert hits[0].distance_km < 10


# --- the geocoder layer ----------------------------------------------------

RICHMOND_CA = GeocodeResult("Point Richmond", 37.90965, -122.39053, "California")
RICHMOND_WI = GeocodeResult("Point Richmond", 44.33526, -89.15706, "Wisconsin")
CYPRESS_POINT = GeocodeResult("Cypress Point", 37.9227, -122.3908, "California")


class StubGeocoder:
    """Answers with fixed results, and remembers what it was asked."""

    def __init__(self, *results):
        self.results = results
        self.asked = []

    async def geocode(self, name):
        self.asked.append(name)
        return self.results


def _geocoding_resolver(*results):
    geocoder = StubGeocoder(*results)
    return Resolver(Gazetteer(SPOTS), geocoder=geocoder), geocoder


def _geocode(*results, query="Point Richmond", **kwargs):
    resolver, geocoder = _geocoding_resolver(*results)
    return asyncio.run(resolver.resolve(query, **kwargs)), geocoder


def test_an_unknown_name_near_the_bias_is_geocoded():
    [hit], _ = _geocode(RICHMOND_CA, bias=BAY_AREA)
    assert hit.match_type is MatchType.GEOCODED
    assert hit.spot.tier is Tier.GEOCODED
    assert (hit.spot.name, hit.spot.lat, hit.spot.lon) == (
        "Point Richmond, California", RICHMOND_CA.lat, RICHMOND_CA.lon,
    )
    assert hit.source == "geocode.open-meteo"
    assert hit.score == GEOCODE_SCORE < FUZZY_CONFIRM_BELOW
    assert 5 < hit.distance_km < 25
    assert not needs_confirmation(hit)


def test_the_geocoded_id_is_not_a_curated_one():
    [hit], _ = _geocode(RICHMOND_CA, bias=BAY_AREA)
    assert hit.spot.id.startswith("geocoded:")
    assert hit.spot.category == ()


def test_the_nearest_namesake_wins_from_either_side():
    [west], _ = _geocode(RICHMOND_WI, RICHMOND_CA, bias=BAY_AREA)
    [east], _ = _geocode(RICHMOND_CA, RICHMOND_WI, bias=GeoBias(lat=44.3, lon=-89.2))
    assert west.spot.name.endswith("California")
    assert east.spot.name.endswith("Wisconsin")


def test_a_place_only_far_from_the_bias_is_not_an_answer():
    hits, geocoder = _geocode(RICHMOND_WI, bias=BAY_AREA)
    assert hits == []
    assert geocoder.asked == ["Point Richmond"]


def test_the_bias_radius_is_the_callers_to_set():
    tight = GeoBias(lat=BAY_AREA.lat, lon=BAY_AREA.lon, radius_km=5)
    wide = GeoBias(lat=BAY_AREA.lat, lon=BAY_AREA.lon, radius_km=500)
    assert _geocode(RICHMOND_CA, bias=tight)[0] == []
    assert len(_geocode(RICHMOND_CA, bias=wide)[0]) == 1


def test_a_result_must_be_named_what_was_asked_for():
    """
    Cypress Point is the nearer of the two, but it isn't Point Richmond.
    """
    [hit], _ = _geocode(CYPRESS_POINT, RICHMOND_CA, bias=BAY_AREA)
    assert hit.spot.name == "Point Richmond, California"
    assert _geocode(CYPRESS_POINT, bias=BAY_AREA)[0] == []


def test_the_name_match_ignores_case_and_accents():
    result = GeocodeResult("Pöint RICHMOND", 37.9, -122.39)
    [hit], _ = _geocode(result, bias=BAY_AREA)
    assert hit.spot.name == "Pöint RICHMOND"


def test_without_a_bias_the_geocoder_is_not_asked():
    """
    Nothing to check an answer against, and a call to spend.
    """
    hits, geocoder = _geocode(RICHMOND_CA)
    assert hits == []
    assert geocoder.asked == []


def test_allow_geocode_false_keeps_resolution_local():
    hits, geocoder = _geocode(RICHMOND_CA, bias=BAY_AREA, allow_geocode=False)
    assert hits == []
    assert geocoder.asked == []


@pytest.mark.parametrize("query", ["Crissy Field", "crissy", "Crissy Feild", "3rd ave"])
def test_a_known_spot_never_reaches_the_geocoder(query):
    _, geocoder = _geocode(RICHMOND_CA, query=query, bias=BAY_AREA)
    assert geocoder.asked == []


def test_a_blank_query_never_reaches_the_geocoder():
    _, geocoder = _geocode(RICHMOND_CA, query="   ", bias=BAY_AREA)
    assert geocoder.asked == []


def test_the_geocoder_is_asked_the_query_as_written():
    _, geocoder = _geocode(query="  Point Richmond ", bias=BAY_AREA)
    assert geocoder.asked == ["Point Richmond"]


def test_a_resolver_without_a_geocoder_still_answers_nothing():
    assert _resolve("Point Richmond", bias=BAY_AREA) == []


def test_a_geocoded_candidate_round_trips():
    [hit], _ = _geocode(RICHMOND_CA, bias=BAY_AREA)
    _round_trips(hit.as_dict())


# --- serialization ---------------------------------------------------------

def _round_trips(payload):
    assert json.loads(json.dumps(payload)) == payload


@pytest.mark.parametrize("query", ["Crissy Field", "crissy", "crissy feild"])
def test_candidate_dicts_round_trip_on_every_layer(query):
    hits = _resolve(query)
    assert hits
    for candidate in hits:
        _round_trips(candidate.as_dict())


def test_a_biased_candidate_round_trips_with_its_distance():
    """`distance_km` is a float or null on the wire, never NaN or inf."""
    payload = _resolve("Crissy Field", bias=BAY_AREA)[0].as_dict()
    _round_trips(payload)
    assert isinstance(payload["distance_km"], float)


# --- the separation invariant ----------------------------------------------

APP = pathlib.Path(__file__).resolve().parent.parent / "app"
RESOLUTION_MODULES = ("models", "gazetteer", "resolver", "geocode")


@pytest.mark.parametrize("module", RESOLUTION_MODULES)
def test_resolution_does_not_import_forecast(module):
    source = (APP / f"{module}.py").read_text(encoding="utf-8")
    assert "app.forecast" not in source


def test_forecast_does_not_import_resolution():
    source = (APP / "forecast.py").read_text(encoding="utf-8")
    for module in ("gazetteer", "resolver"):
        assert f"app.{module}" not in source
