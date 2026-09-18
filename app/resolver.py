"""
Free text to ranked spot candidates.

Four layers: exact > alias > fuzzy > geocoded. The geocoder runs only when the
first three found nothing, and only with a bias to check its answer against.
"""

import math

from rapidfuzz import fuzz, process

from app.gazetteer import Gazetteer, normalize
from app.geocode import Geocoder
from app.models import Candidate, GeoBias, MatchType, Spot, Tier

EXACT_SCORE = 1.0
ALIAS_SCORE = 0.95

# Below every curated layer. Nothing compares it to a threshold: the geocoder
# only answers when there is nothing else, so this is just a label of how far to
# trust it.
GEOCODE_SCORE = 0.4

# How far from the caller's stated location a geocoded place can be and still be
# the one they meant. Generous, because a spot two hours up the coast is a
# normal weekend, while the homonym it is guarding against is in another state.
# Callers who know better pass `GeoBias.radius_km`.
DEFAULT_BIAS_RADIUS_KM = 250.0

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
    Resolve free text against an injected gazetteer, and a geocoder as the last
    resort.
    """

    def __init__(self, gazetteer: Gazetteer, geocoder: Geocoder | None = None) -> None:
        self._gazetteer = gazetteer
        self._geocoder = geocoder

    async def resolve(
        self,
        query: str,
        bias: GeoBias | None = None,
        limit: int | None = DEFAULT_LIMIT,
        allow_geocode: bool = True,
    ) -> list[Candidate]:
        """
        Resolve free text to ranked candidates. A miss is an empty list.

        `allow_geocode=False` keeps the call local, for a caller that already has
        coordinates and only wants to know whether this is a spot we know.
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

        # Last resort, not a supplement: a curated hit has launch-accurate
        # coordinates, and a geocoder can only make those worse (it points at
        # the town centre). It also keeps the common path off the network.
        if not candidates and allow_geocode and bias is not None:
            found = await self._geocode(query.strip(), normalized, bias)
            if found is not None:
                candidates.append(found)

        return _rank(candidates)[:limit]

    async def _geocode(
        self, query: str, normalized: str, bias: GeoBias
    ) -> Candidate | None:
        """
        The nearest place the geocoder knows by this name, if it is near the
        caller.

        Only ever with a bias. A name that reaches here is one we've never heard
        of, and a geocoder's answer to it can't be told from a namesake on
        another continent ("the moon" is a town in Alabama) without knowing
        where the caller is. So a hit outside the bias radius is dropped rather
        than offered: the caller gets "couldn't resolve" and can supply
        coordinates, instead of a forecast for the wrong place.

        The result's name must match the query. The geocoder also lists places
        whose names only contain it, and being a kilometre closer is not a
        reason to answer "Point Richmond" with Cypress Point.
        """
        if self._geocoder is None:
            return None

        radius = bias.radius_km if bias.radius_km is not None else DEFAULT_BIAS_RADIUS_KM
        near = [
            (distance, result)
            for result in await self._geocoder.geocode(query)
            if normalize(result.name) == normalized
            if (distance := haversine_km(bias.lat, bias.lon, result.lat, result.lon)) <= radius
        ]
        if not near:
            return None

        distance, result = min(near, key=lambda pair: pair[0])
        return Candidate(
            spot=Spot(
                # Not a stable id: geocoder output can change under us, so this
                # must never be stored as a reference to the place.
                id=f"geocoded:{result.lat:.5f},{result.lon:.5f}",
                name=f"{result.name}, {result.area}" if result.area else result.name,
                lat=result.lat,
                lon=result.lon,
                category=(),
                tier=Tier.GEOCODED,
            ),
            score=GEOCODE_SCORE,
            match_type=MatchType.GEOCODED,
            source="geocode.open-meteo",
            distance_km=distance,
        )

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
