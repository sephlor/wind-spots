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

FUZZY_SCORE_CUTOFF = 85.0
FUZZY_SCORE_FLOOR = 0.50
FUZZY_SCORE_CEILING = 0.85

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
    Scale a rapidfuzz score from the cutoff up to 100 onto the fuzzy score range.
    """
    span = 100.0 - FUZZY_SCORE_CUTOFF
    fraction = (raw - FUZZY_SCORE_CUTOFF) / span if span else 1.0
    return FUZZY_SCORE_FLOOR + fraction * (FUZZY_SCORE_CEILING - FUZZY_SCORE_FLOOR)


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
        Scan every surface form, names and aliases, for near matches.
        """
        forms = self._gazetteer.surface_forms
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
