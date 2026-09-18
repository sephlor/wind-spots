"""
Free text to ranked spot candidates.

Three layers: exact > alias > fuzzy.
"""

import math

from rapidfuzz import fuzz, process

from app.gazetteer import Gazetteer, normalize
from app.models import Candidate, GeoBias, MatchType, Spot

EXACT_SCORE = 1.0
ALIAS_SCORE = 0.95

# WRatio scores any two strings that share a single word 85.5 (its token-set
# branch, scaled). Keep the cutoff above that, so one shared word such as "cove"
# or "spot" is never a match on its own.
FUZZY_SCORE_CUTOFF = 86.0
FUZZY_SCORE_CEILING = 0.85

# Names and queries shorter than this take no part in fuzzy matching. A couple
# of letters can't tell a typo from a coincidence: WRatio finds "ti" inside 36
# other forms and "rak" inside "racetrak". Short names still match exactly, or
# through an alias.
FUZZY_MIN_LENGTH = 4

# A best match that came from the fuzzy layer and scores below this is a guess,
# not an answer: a typo of a known spot scores above it (0.77-0.82 in the eval
# set), a coincidental overlap of letters does not.
FUZZY_CONFIRM_BELOW = 0.76

DEFAULT_LIMIT = 5

# Mean earth radius.
EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Distance "as the crow flies". 
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = phi2 - phi1
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def _distance(bias: GeoBias | None, lat: float, lon: float) -> float | None:
    """
    Distance from bias or None
    """
    return None if bias is None else haversine_km(bias.lat, bias.lon, lat, lon)


def _fuzzy_score(raw: float) -> float:
    """
    A rapidfuzz score (0-100) as a candidate score, in proportion to the
    similarity: a barely-passing match is not mid-confidence. Capped below the
    alias score, so a fuzzy match never outranks a known name.
    """
    return raw / 100.0 * FUZZY_SCORE_CEILING


def needs_confirmation(best: Candidate) -> bool:
    """
    Whether the top candidate is too weak to act on without asking. An exact or
    alias match never is; a fuzzy one is when its score is below
    FUZZY_CONFIRM_BELOW.
    """
    return best.match_type is MatchType.FUZZY and best.score < FUZZY_CONFIRM_BELOW


class Resolver:
    """
    Resolve free text against an injected gazetteer.

    TODO: add a geocoder as a fallback.
    """

    def __init__(self, gazetteer: Gazetteer) -> None:
        self._gazetteer = gazetteer

    async def resolve(
        self,
        query: str,
        bias: GeoBias | None = None,
        limit: int | None = DEFAULT_LIMIT,
    ) -> list[Candidate]:
        """
        Resolve free text to ranked candidates. A miss is an empty list.
        """
        normalized = normalize(query)
        if not normalized:
            return []

        candidates: list[Candidate] = []

        # Add potential matches to list of candidates with match type and scores to
        # be deduped and ranked later.
        for spot in self._gazetteer.by_name(normalized):
            candidates.append(
                Candidate(
                    spot=spot,
                    score=EXACT_SCORE,
                    match_type=MatchType.EXACT,
                    source="gazetteer.name",
                    distance_km=_distance(bias, spot.lat, spot.lon),
                )
            )

        for spot in self._gazetteer.by_alias(normalized):
            candidates.append(
                Candidate(
                    spot=spot,
                    score=ALIAS_SCORE,
                    match_type=MatchType.ALIAS,
                    source="gazetteer.alias",
                    distance_km=_distance(bias, spot.lat, spot.lon),
                )
            )

        for spot, raw in self._fuzzy(normalized):
            candidates.append(
                Candidate(
                    spot=spot,
                    score=_fuzzy_score(raw),
                    match_type=MatchType.FUZZY,
                    source="gazetteer.fuzzy",
                    distance_km=_distance(bias, spot.lat, spot.lon),
                )
            )

        return _rank(candidates)[:limit]

    def _fuzzy(self, normalized: str) -> list[tuple[Spot, float]]:
        """
        Scan every surface form, names and aliases, for near matches. Queries and
        forms shorter than FUZZY_MIN_LENGTH are skipped.
        """
        if len(normalized) < FUZZY_MIN_LENGTH:
            return []

        forms = [
            (form, spot)
            for form, spot in self._gazetteer.surface_forms
            if len(form) >= FUZZY_MIN_LENGTH
        ]
        if not forms:
            return []

        matches = process.extract(
            normalized,
            [form for form, _ in forms],
            scorer=fuzz.WRatio,
            score_cutoff=FUZZY_SCORE_CUTOFF,
            limit=None,
        )
        return [(forms[index][1], raw) for _, raw, index in matches]


def _rank(candidates: list[Candidate]) -> list[Candidate]:
    """
    Collapse duplicates and sort.
    """
    best: dict[str, Candidate] = {}
    for candidate in candidates:
        incumbent = best.get(candidate.spot.id)
        if incumbent is None or candidate.score > incumbent.score:
            best[candidate.spot.id] = candidate

    return sorted(best.values(), key=_sort_key)


def _sort_key(candidate: Candidate) -> tuple[float, float, str]:
    """
    Score, then proximity (if available), then alphabetically by name.

    TODO: Alphabetical will make third ave lower launch outrank the upper
    launch, although upper is more popular for kite. Consider changing sort
    order or using category in ranking.
    """
    distance = math.inf if candidate.distance_km is None else candidate.distance_km
    return (-candidate.score, distance, candidate.spot.name)
