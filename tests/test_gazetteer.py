"""
Tests for the gazetteer on a small fixed corpus.
"""

import pytest

from app.gazetteer import Gazetteer, normalize
from app.models import Spot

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
