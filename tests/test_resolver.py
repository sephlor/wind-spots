"""
Test resolver behaviour
"""

import pytest

from app.models import GeoBias
from app.resolver import (
    ALIAS_SCORE,
    EXACT_SCORE,
    FUZZY_SCORE_CEILING,
    FUZZY_SCORE_FLOOR,
    haversine_km,
    resolve,
)

def _ids(candidates):
    return {candidate.spot.id for candidate in candidates}

def _names(candidates):
    return [candidate.spot.name for candidate in candidates]

def _slugs(candidates):
    return [candidate.spot.slug for candidate in candidates]

# --- the homonyms ----------------------------------------------------------

THIRD_AVE = "3rd ave"
EAST_OF_BOTH = GeoBias(lat=37.57, lon=-122.20)
WEST_OF_BOTH = GeoBias(lat=37.57, lon=-122.40)
FAR_AWAY = GeoBias(lat=-33.87, lon=151.21)  # Sydney

LONG_BEACH = "Long Beach"
LONG_BEACH_SLUGS = {"long-beach-bb", "long-beach-bc", "long-beach-ca-us", "long-beach-ny-us"}
NEAR_BARBADOS = GeoBias(lat=13.1, lon=-59.5)
NEAR_VANCOUVER_ISLAND = GeoBias(lat=49.1, lon=-125.7)
NEAR_SOCAL = GeoBias(lat=33.8, lon=-118.1)
NEAR_NEW_YORK = GeoBias(lat=40.6, lon=-73.7)

# --- the layers ------------------------------------------------------------

def test_exact_name_scores_highest():
    hits = resolve("Crissy Field")
    assert hits[0].spot.name == "Crissy Field"
    assert hits[0].score == EXACT_SCORE


def test_alias_resolves_to_its_spot():
    hits = resolve("crissy")
    assert hits[0].spot.name == "Crissy Field"
    assert hits[0].score == ALIAS_SCORE


def test_a_long_beach_alias_beats_the_ambiguous_name():
    hits = resolve("belmont shore", limit=50)
    assert _slugs(hits) == ["long-beach-ca-us"]
    assert hits[0].score == ALIAS_SCORE


def test_typo_falls_to_fuzzy_and_stays_in_band():
    hits = resolve("crissy feild")
    assert hits[0].spot.name == "Crissy Field"
    assert FUZZY_SCORE_FLOOR <= hits[0].score <= FUZZY_SCORE_CEILING


def test_a_miss_is_an_empty_list():
    """Never raises, never None -- 'no idea' is []."""
    assert resolve("zzzz not a place") == []
    assert resolve("   ") == []
    assert resolve("") == []


def test_scores_are_ordered_descending():
    hits = resolve(THIRD_AVE)
    assert hits == sorted(hits, key=lambda c: -c.score)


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
    unbiased = resolve(THIRD_AVE, limit=50)
    biased = resolve(THIRD_AVE, bias=FAR_AWAY, limit=50)
    assert _ids(biased) == _ids(unbiased)


def test_bias_never_removes_for_any_corpus_query():
    """Same invariant, swept across every canonical name in the corpus, so a
    future ranking change can't quietly drop candidates for one query shape."""
    from app.gazetteer import GAZETEER

    for spot in GAZETEER.spots:
        unbiased = resolve(spot.name, limit=50)
        biased = resolve(spot.name, bias=FAR_AWAY, limit=50)
        assert _ids(biased) == _ids(unbiased), f"bias dropped candidates for {spot.name!r}"


def test_bias_breaks_a_tie_by_proximity():
    from_east = _names(resolve(THIRD_AVE, bias=EAST_OF_BOTH))
    from_west = _names(resolve(THIRD_AVE, bias=WEST_OF_BOTH))

    assert "Lower" in from_east[0], from_east
    assert "Upper" in from_west[0], from_west
    assert set(from_east) == set(from_west)


def test_bias_populates_distance_and_absence_leaves_it_none():
    for candidate in resolve(THIRD_AVE, bias=EAST_OF_BOTH):
        assert candidate.distance_km is not None
        assert candidate.distance_km >= 0

    for candidate in resolve(THIRD_AVE):
        assert candidate.distance_km is None


def test_bias_does_not_outrank_score():
    """Proximity is a tiebreaker, not a promotion."""
    hits = resolve("crissy", bias=FAR_AWAY, limit=50)
    assert hits[0].score == ALIAS_SCORE


def test_ranking_without_bias_is_unchanged_by_the_distance_term():
    hits = resolve(THIRD_AVE)
    assert _names(hits) == sorted(_names(hits))


def test_all_four_long_beaches_come_back_unbiased():
    hits = resolve(LONG_BEACH, limit=50)
    assert set(_slugs(hits)) == LONG_BEACH_SLUGS
    assert {candidate.score for candidate in hits} == {EXACT_SCORE}


@pytest.mark.parametrize(
    "bias, expected_slug",
    [
        (NEAR_BARBADOS, "long-beach-bb"),
        (NEAR_VANCOUVER_ISLAND, "long-beach-bc"),
        (NEAR_SOCAL, "long-beach-ca-us"),
        (NEAR_NEW_YORK, "long-beach-ny-us"),
    ],
)
def test_bias_picks_the_local_long_beach(bias, expected_slug):
    """
    Tests every bias and expected slug above.
    """
    hits = resolve(LONG_BEACH, bias=bias, limit=50)
    assert hits[0].spot.slug == expected_slug
    assert set(_slugs(hits)) == LONG_BEACH_SLUGS


def test_long_beach_distances_are_ordered_ascending():
    hits = resolve(LONG_BEACH, bias=NEAR_SOCAL, limit=50)
    distances = [candidate.distance_km for candidate in hits]
    assert distances == sorted(distances)


def test_the_nearest_long_beach_is_essentially_at_the_bias():
    """
    Catches a lat/long swap in `_distance`.
    """
    hits = resolve(LONG_BEACH, bias=NEAR_SOCAL, limit=50)
    assert hits[0].distance_km < 10
