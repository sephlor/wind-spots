from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Tier(str, Enum):
    """
    Provenance for the spot's data.
    """

    UNKNOWN = "unknown"
    CURATED = "curated"
    COMMUNITY = "community"
    GEOCODED = "geocoded"


class MatchType(str, Enum):
    """
    Which resolver layer produced a candidate.
    """

    EXACT = "exact"
    ALIAS = "alias"
    FUZZY = "fuzzy"
    GEOCODED = "geocoded"


@dataclass(frozen=True)
class Region:
    """
    Useful to disambiguate generic beach references and homonyms.
    """

    country: str | None = None
    state: str | None = None
    area: str | None = None

    def as_dict(self) -> dict:
        return {"country": self.country, "state": self.state, "area": self.area}


@dataclass(frozen=True)
class Spot:
    """
    A canonical spot entity.
    """

    id: str
    name: str
    lat: float
    lon: float
    slug: str = ""
    aliases: tuple[str, ...] = ()
    region: Region | None = None
    category: tuple[str, ...] = ("kite",)
    tier: Tier = Tier.UNKNOWN
    source_refs: tuple[str, ...] = ()
    metadata: dict[str, Any] | None = field(default=None, compare=False)

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "lat": self.lat,
            "lon": self.lon,
            "slug": self.slug,
            "aliases": list(self.aliases),
            "region": self.region.as_dict() if self.region is not None else None,
            "category": list(self.category),
            "tier": self.tier.value,
            "source_refs": list(self.source_refs),
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class Candidate:
    """
    One ranked answer to a resolution query.
    """

    spot: Spot
    score: float
    match_type: MatchType
    source: str
    distance_km: float | None = None

    def as_dict(self) -> dict:
        return {
            "id": self.spot.id,
            "name": self.spot.name,
            "score": self.score,
            "match_type": self.match_type.value,
            "tier": self.spot.tier.value,
            "lat": self.spot.lat,
            "lon": self.spot.lon,
            "source": self.source,
            "distance_km": self.distance_km,
        }


@dataclass(frozen=True)
class GeoBias:
    """
    Roughly where the query is being asked from.
    """

    lat: float
    lon: float
    radius_km: float | None = None
