"""
Spot data quality checks over raw JSON & through the Resolver.
"""

import asyncio
import json
import re

import pytest

from app.gazetteer import DATA_PATH, Gazetteer, load_spots, normalize
from app.models import GeoBias, MatchType
from app.resolver import Resolver

# --- inputs ---------------------------------------------------------------

ROWS = json.loads(DATA_PATH.read_text(encoding="utf-8"))
GAZETTEER = Gazetteer(load_spots())

LAT_RANGE = (-90.0, 90.0)
LON_RANGE = (-180.0, 180.0)

# `spot_` + a 26-character Crockford base32 ULID (no I, L, O, U).
ID_PATTERN = re.compile(r"^spot_[0-9A-HJKMNP-TV-Z]{26}$")

FAR_AWAY = GeoBias(lat=-33.87, lon=151.21)  # Sydney

# --- helpers --------------------------------------------------------------

RESOLVER = Resolver(GAZETTEER)


def _resolve(query, **kwargs):
    return asyncio.run(RESOLVER.resolve(query, **kwargs))


def _row_id(row):
    return row.get("id", "<no id>")


def _ids(candidates):
    return {candidate.spot.id for candidate in candidates}


# --- raw rows -------------------------------------------------------------

def test_the_data_is_not_empty():
    """The parametrized checks below are vacuous if nothing loads."""
    assert ROWS


@pytest.mark.parametrize("row", ROWS, ids=_row_id)
def test_coordinates_are_usable(row):
    """A spot without real coordinates can't be forecast. (0, 0) is the
    placeholder an ingest leaves behind, and would be silently forecast in the
    Gulf of Guinea."""
    lat, lon = row.get("lat"), row.get("lon")
    for label, value in (("lat", lat), ("lon", lon)):
        assert isinstance(value, (int, float)) and not isinstance(value, bool), (
            f"{row.get('name')}: {label} is not a number ({value!r})"
        )
    assert LAT_RANGE[0] <= lat <= LAT_RANGE[1], f"{row.get('name')}: lat {lat} out of range"
    assert LON_RANGE[0] <= lon <= LON_RANGE[1], f"{row.get('name')}: lon {lon} out of range"
    assert (lat, lon) != (0, 0), f"{row.get('name')}: coordinates are the (0, 0) placeholder"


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


def test_every_spot_has_a_name_and_a_slug():
    """`slug` is the readable handle used in logs. An empty one makes a row
    unloggable."""
    missing = [
        _row_id(row)
        for row in ROWS
        if not str(row.get("name", "")).strip() or not row.get("slug")
    ]
    assert not missing, f"rows missing a name or slug: {missing}"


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


# --- loaded spots and the resolver ----------------------------------------

def test_every_row_loads():
    assert len(GAZETTEER) == len(ROWS)


def test_every_spot_dict_round_trips():
    for spot in GAZETTEER.spots:
        payload = spot.as_dict()
        assert json.loads(json.dumps(payload)) == payload


def test_resolver_reaches_every_name_and_alias():
    """Every name and alias comes back out of the resolver, on the layer it was
    indexed under. Failures are collected so one run reports all of them."""
    unreachable = []
    for spot in GAZETTEER.spots:
        forms = [(spot.name, MatchType.EXACT)]
        forms += [(alias, MatchType.ALIAS) for alias in spot.aliases]
        for query, expected in forms:
            hits = [c for c in _resolve(query, limit=None) if c.spot.id == spot.id]
            if not hits:
                unreachable.append(f"{spot.name} ({spot.id}): {query!r} did not return it")
            elif hits[0].match_type is not expected:
                unreachable.append(
                    f"{spot.name} ({spot.id}): {query!r} matched on "
                    f"{hits[0].match_type.value}, expected {expected.value}"
                )
    assert not unreachable, "unreachable surface forms:\n  " + "\n  ".join(unreachable)


def test_resolver_folds_case_and_whitespace():
    """`normalize()` casefolds and collapses whitespace, inside and around."""
    for spot in GAZETTEER.spots:
        noisy = "  " + "   ".join(spot.name.upper().split()) + "  "
        assert spot.id in _ids(_resolve(noisy, limit=None)), (
            f"{noisy!r} did not resolve to {spot.name}"
        )


def test_resolver_bias_never_removes_a_candidate():
    """Bias only reorders. Checked on the full candidate list: with a `limit`,
    reordering ties legitimately changes which ones make the cut."""
    for spot in GAZETTEER.spots:
        unbiased = _resolve(spot.name, limit=None)
        biased = _resolve(spot.name, bias=FAR_AWAY, limit=None)
        assert _ids(biased) == _ids(unbiased), f"bias dropped candidates for {spot.name!r}"
