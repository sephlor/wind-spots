"""
Spot data quality checks over raw JSON & through the Resolver.

Whether each row is a well-formed spot (fields, types, ranges) is checked by
`Spot.from_dict` when the data loads; this file checks that it loads, then the
data policy on top (ids, slugs, placeholders, aliases), then that the resolver
reaches every spot and bias never removes one. Policy checks assume rows that
load; if they don't, test_every_row_is_a_valid_spot says why.
"""

import asyncio
import re

import pytest

from app.gazetteer import (
    Gazetteer,
    SpotDataError,
    load_rows,
    load_spots,
    normalize,
    source_paths,
)
from app.models import GeoBias, MatchType
from app.resolver import Resolver

# --- inputs ---------------------------------------------------------------

def _raw_rows() -> list:
    """Every row as stored. Empty if a file won't parse; the load tests say why."""
    try:
        return load_rows()
    except SpotDataError:
        return []


ROWS = _raw_rows()

# `spot_` + a 26-character Crockford base32 ULID (no I, L, O, U).
ID_PATTERN = re.compile(r"^spot_[0-9A-HJKMNP-TV-Z]{26}$")

FAR_AWAY = GeoBias(lat=-33.87, lon=151.21)  # Sydney

# --- helpers --------------------------------------------------------------

@pytest.fixture(scope="module")
def gazetteer():
    """Loaded here rather than at import, so malformed data fails
    test_every_row_is_a_valid_spot instead of breaking collection."""
    return Gazetteer(load_spots())


@pytest.fixture(scope="module")
def resolve(gazetteer):
    resolver = Resolver(gazetteer)
    return lambda query, **kwargs: asyncio.run(resolver.resolve(query, **kwargs))


def _row_id(row):
    return row.get("id", "<no id>")


def _ids(candidates):
    return {candidate.spot.id for candidate in candidates}


# --- raw rows -------------------------------------------------------------

def test_the_data_is_not_empty():
    """The row checks below pass vacuously if there are no rows."""
    assert ROWS


@pytest.mark.parametrize("path", source_paths(), ids=lambda p: p.name)
def test_every_corpus_file_is_a_non_empty_list(path):
    try:
        rows = load_rows([path])
    except SpotDataError as exc:
        pytest.fail(str(exc), pytrace=False)
    assert rows, f"{path.name} is empty"


def test_every_row_is_a_valid_spot():
    """Fields, types and ranges, as `Spot.from_dict` checks them on load. The
    failure lists every bad row in every file."""
    try:
        load_spots()
    except SpotDataError as exc:
        pytest.fail(str(exc), pytrace=False)


def test_no_row_uses_the_zero_placeholder():
    """(0, 0) is what an ingest leaves behind for a row with no location, and
    would be silently forecast in the Gulf of Guinea."""
    placeholders = [_row_id(row) for row in ROWS if (row.get("lat"), row.get("lon")) == (0, 0)]
    assert not placeholders, f"rows at (0, 0): {placeholders}"


def test_ids_are_unique_and_well_formed():
    ids = [_row_id(row) for row in ROWS]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    assert not dupes, f"duplicate ids: {dupes}"
    malformed = [i for i in ids if not ID_PATTERN.match(i)]
    assert not malformed, f"ids not of the form spot_<ULID>: {malformed}"


def test_slugs_are_unique():
    """`slug` isn't identity, but it is the readable handle in logs, so two
    rows sharing one must be qualified on purpose (long-beach-ca-us)."""
    slugs = [row.get("slug") for row in ROWS if row.get("slug")]
    dupes = sorted({s for s in slugs if slugs.count(s) > 1})
    assert not dupes, f"duplicate slugs: {dupes}"


def test_every_spot_has_a_slug():
    """`slug` is the readable handle used in logs. An empty one makes a row
    unloggable."""
    missing = [_row_id(row) for row in ROWS if not row.get("slug")]
    assert not missing, f"rows missing a slug: {missing}"


def test_aliases_are_stored_already_normalized():
    """The index normalizes anyway, but the stored string is what gets
    exported, logged and diffed."""
    unnormalized = [
        f"{_row_id(row)}: {alias!r}"
        for row in ROWS
        for alias in row.get("aliases") or ()
        if alias != normalize(alias)
    ]
    assert not unnormalized, "aliases not in normalized form:\n  " + "\n  ".join(unnormalized)


def test_no_alias_merely_repeats_its_own_canonical_name():
    """The name already matches on the exact layer. Repeating it as an alias
    just makes the same spot arrive twice."""
    redundant = [
        f"{_row_id(row)}: {alias!r}"
        for row in ROWS
        for alias in row.get("aliases") or ()
        if normalize(alias) == normalize(row["name"])
    ]
    assert not redundant, "aliases duplicating their name:\n  " + "\n  ".join(redundant)


# --- through the resolver -------------------------------------------------

def test_resolver_reaches_every_name_and_alias(gazetteer, resolve):
    """Every name and alias comes back out of the resolver, on the layer it was
    indexed under. Failures are collected so one run reports all of them."""
    unreachable = []
    for spot in gazetteer.spots:
        forms = [(spot.name, MatchType.EXACT)]
        forms += [(alias, MatchType.ALIAS) for alias in spot.aliases]
        for query, expected in forms:
            hits = [c for c in resolve(query, limit=None) if c.spot.id == spot.id]
            if not hits:
                unreachable.append(f"{spot.name} ({spot.id}): {query!r} did not return it")
            elif hits[0].match_type is not expected:
                unreachable.append(
                    f"{spot.name} ({spot.id}): {query!r} matched on "
                    f"{hits[0].match_type.value}, expected {expected.value}"
                )
    assert not unreachable, "unreachable surface forms:\n  " + "\n  ".join(unreachable)


def test_resolver_bias_never_removes_a_candidate(gazetteer, resolve):
    """Bias only reorders. Checked on the full candidate list: with a `limit`,
    reordering ties legitimately changes which ones make the cut."""
    for spot in gazetteer.spots:
        unbiased = resolve(spot.name, limit=None)
        biased = resolve(spot.name, bias=FAR_AWAY, limit=None)
        assert _ids(biased) == _ids(unbiased), f"bias dropped candidates for {spot.name!r}"
