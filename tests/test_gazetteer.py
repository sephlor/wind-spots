"""
Tests for the gazetteer on a small fixed corpus, and for loading and
validating spot rows.
"""

import json
import re

import pytest

from app.gazetteer import Gazetteer, SpotDataError, load_spots, normalize
from app.models import Region, Spot, Tier

# --- spots fixture ---------------------------------------------------------

CRISSY_FIELD = Spot(
    id="crissy-field", name="Crissy Field", lat=37.8043, lon=-122.4658,
    aliases=("crissy", "crissy fields"),
)

# Two launches sharing every alias.
THIRD_AVE_UPPER = Spot(
    id="third-avenue-upper", name="Third Avenue (Upper Launch)", lat=37.574297, lon=-122.284132,
    aliases=("3rd ave", "third"),
)
THIRD_AVE_LOWER = Spot(
    id="third-avenue-lower", name="Third Avenue (Lower Launch)", lat=37.573522, lon=-122.279242,
    aliases=("3rd ave", "third"),
)

# Accented name.
KERHILLIO = Spot(id="kerhillio", name="Plage de Kérhillio", lat=47.62, lon=-3.17)

SPOTS = (CRISSY_FIELD, THIRD_AVE_UPPER, THIRD_AVE_LOWER, KERHILLIO)

GAZETTEER = Gazetteer(SPOTS)

# --- normalize ------------------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("Crissy Field", "crissy field"),
        ("Plage de Kérhillio", "plage de kerhillio"),
        ("Lagoa do Cauípe", "lagoa do cauipe"),
        ("STRAẞE", "strasse"),
        ("  crissy \t  field\n", "crissy field"),
        ("   ", ""),
        ("", ""),
    ],
)
def test_normalize(text, expected):
    """Strip accents, casefold, collapse whitespace."""
    assert normalize(text) == expected


@pytest.mark.parametrize("text", ["Crissy Field", "Plage de Kérhillio", "  A4  Pond ", "STRAẞE"])
def test_normalize_is_idempotent(text):
    """Keys are normalized on load and queries again on lookup, so normalizing
    twice must change nothing."""
    assert normalize(normalize(text)) == normalize(text)


# --- lookups --------------------------------------------------------------

def test_name_lookup():
    assert GAZETTEER.by_name("Crissy Field") == (CRISSY_FIELD,)


def test_alias_lookup():
    assert GAZETTEER.by_alias("crissy") == (CRISSY_FIELD,)


def test_lookups_normalize_the_query():
    assert GAZETTEER.by_alias("  CRISSY  ") == (CRISSY_FIELD,)
    assert GAZETTEER.by_name("plage de kerhillio") == (KERHILLIO,)


def test_a_shared_alias_returns_every_spot_in_corpus_order():
    assert GAZETTEER.by_alias("3rd ave") == (THIRD_AVE_UPPER, THIRD_AVE_LOWER)


def test_names_and_aliases_are_separate_indexes():
    """A name is not an alias and vice versa; the resolver scores them differently."""
    assert GAZETTEER.by_alias("Crissy Field") == ()
    assert GAZETTEER.by_name("crissy") == ()


def test_a_miss_is_an_empty_tuple():
    assert GAZETTEER.by_name("nowhere in particular") == ()
    assert GAZETTEER.by_alias("nowhere in particular") == ()


def test_surface_forms_cover_every_name_and_alias():
    """The fuzzy layer searches these, so a form missing here is unfindable by typo."""
    expected = {
        (normalize(form), spot.id)
        for spot in SPOTS
        for form in (spot.name, *spot.aliases)
    }
    assert {(form, spot.id) for form, spot in GAZETTEER.surface_forms} == expected


def test_len_counts_spots():
    assert len(GAZETTEER) == len(SPOTS)


# --- loading and validation ------------------------------------------------

VALID_ROW = {
    "id": "spot_01KYNZEV3KAV8XM7X1BEY2YJSZ",
    "name": "Crissy Field",
    "lat": 37.8043,
    "lon": -122.4658,
    "slug": "crissy-field",
    "aliases": ["crissy"],
    "region": {"country": "US", "state": "CA", "area": "San Francisco"},
    "category": ["kite"],
    "tier": "curated",
    "source_refs": [],
}


def _write(tmp_path, rows):
    path = tmp_path / "spots.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def test_a_valid_row_round_trips_through_as_dict():
    spot = Spot.from_dict(VALID_ROW)
    assert spot.region == Region("US", "CA", "San Francisco")
    assert spot.tier is Tier.CURATED
    assert spot.as_dict() == {**VALID_ROW, "metadata": None}


def test_optional_fields_take_their_defaults():
    spot = Spot.from_dict({"id": "x", "name": "X", "lat": 1, "lon": 2})
    assert (spot.lat, spot.lon) == (1.0, 2.0)
    assert spot.aliases == () and spot.category == ("kite",) and spot.tier is Tier.UNKNOWN


@pytest.mark.parametrize(
    "change, message",
    [
        ({"alias": ["crissy"]}, "unknown fields ['alias']"),
        ({"id": None}, "id must be a non-empty string"),
        ({"name": "  "}, "name must be a non-empty string"),
        ({"lat": "37.8"}, "lat must be a number"),
        ({"lat": True}, "lat must be a number"),
        ({"lon": 181}, "lon 181.0 is out of range"),
        ({"aliases": "crissy"}, "aliases must be a list"),
        ({"aliases": ["crissy", 3]}, "aliases must be a list of strings"),
        ({"category": "kite"}, "category must be a list"),
        ({"tier": "gold"}, "tier must be one of"),
        ({"region": {"country": "US", "city": "SF"}}, "region has unknown fields ['city']"),
        ({"region": {"country": 1}}, "region.country must be a string or null"),
        ({"region": "US"}, "region must be an object or null"),
        ({"slug": None}, "slug must be a string"),
        ({"metadata": []}, "metadata must be an object or null"),
    ],
)
def test_a_malformed_row_is_rejected(change, message):
    row = {**VALID_ROW, **change}
    with pytest.raises(ValueError, match=re.escape(message)):
        Spot.from_dict(row)


def test_a_missing_required_field_is_rejected():
    row = {k: v for k, v in VALID_ROW.items() if k != "lat"}
    with pytest.raises(ValueError, match="missing fields"):
        Spot.from_dict(row)


def test_spots_built_in_code_are_checked_too():
    with pytest.raises(ValueError, match="lat 91 is out of range"):
        Spot(id="x", name="X", lat=91, lon=0)


def test_load_spots_reports_every_bad_row_with_file_and_row(tmp_path):
    bad = {**VALID_ROW, "id": "spot_BAD", "lat": "north"}
    path = _write(tmp_path, [VALID_ROW, bad, "not an object"])
    with pytest.raises(SpotDataError) as caught:
        load_spots([path])
    message = str(caught.value)
    assert "spots.json row 1 (spot_BAD): lat must be a number" in message
    assert "spots.json row 2: a spot must be an object" in message


def test_load_spots_rejects_a_file_that_is_not_a_list(tmp_path):
    path = _write(tmp_path, VALID_ROW)
    with pytest.raises(SpotDataError, match="must be a JSON list of spots"):
        load_spots([path])


def test_load_spots_rejects_invalid_json(tmp_path):
    path = tmp_path / "spots.json"
    path.write_text("[{", encoding="utf-8")
    with pytest.raises(SpotDataError, match="not valid JSON"):
        load_spots([path])
