"""
Tests for hand-edited json data and gazeteer.
"""

import json

import pytest

from app.gazetteer import DATA_PATH, GAZETEER, load_spots, normalize

EXPECTED_SPOT_COUNT = len(json.loads(DATA_PATH.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def spots():
    return load_spots()


def test_all_rows_load(spots):
    assert len(spots) == EXPECTED_SPOT_COUNT
    assert len(GAZETEER) == EXPECTED_SPOT_COUNT


def test_ids_are_unique(spots):
    ids = [spot.id for spot in spots]
    assert len(set(ids)) == len(ids), f"duplicate ids: {_duplicates(ids)}"


def test_slugs_are_unique(spots):
    slugs = [spot.slug for spot in spots]
    assert len(set(slugs)) == len(slugs), f"duplicate slugs: {_duplicates(slugs)}"


def test_crissy_hits_crissy_field_by_alias():
    hits = GAZETEER.by_alias("crissy")
    assert [spot.name for spot in hits] == ["Crissy Field"]


def test_alias_lookup_normalizes_the_query():
    assert GAZETEER.by_alias("  CRISSY  ") == GAZETEER.by_alias("crissy")


def test_normalize_is_applied_on_load_and_on_query(spots):
    """The one invariant that makes the index work: every key in the index is
    already normalized, so `normalize()` is idempotent over them."""
    for spot in spots:
        key = normalize(spot.name)
        assert normalize(key) == key
        assert GAZETEER.by_name(spot.name), f"{spot.name!r} is not findable by its own name"


def test_a_miss_is_an_empty_tuple():
    assert GAZETEER.by_name("nowhere in particular") == ()
    assert GAZETEER.by_alias("nowhere in particular") == ()


def _duplicates(values):
    seen, dupes = set(), set()
    for value in values:
        (dupes if value in seen else seen).add(value)
    return sorted(dupes)
