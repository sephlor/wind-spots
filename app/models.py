import functools
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

# For types sent back to clients: Pydantic controls how they serialize and
# checks their types. An unknown field name is a bug, so it raises instead of
# being dropped.
response_dataclass = functools.partial(
    pydantic_dataclass, config=ConfigDict(extra="forbid")
)


def check_coordinates(lat: object, lon: object) -> None:
    """
    Raise ValueError unless lat/lon are real numbers within WGS84 range.
    """
    for label, value, limit in (("lat", lat, 90), ("lon", lon, 180)):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{label} must be a number, got {value!r}")
        if not -limit <= value <= limit:
            raise ValueError(f"{label} {value} is out of range")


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

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"region.{f.name} must be a string or null, got {value!r}")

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

    def __post_init__(self) -> None:
        for label in ("id", "name"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be a non-empty string, got {value!r}")
        check_coordinates(self.lat, self.lon)
        if not isinstance(self.slug, str):
            raise ValueError(f"slug must be a string, got {self.slug!r}")
        for label in ("aliases", "category", "source_refs"):
            value = getattr(self, label)
            if not isinstance(value, tuple) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"{label} must be a list of strings, got {value!r}")
        if self.region is not None and not isinstance(self.region, Region):
            raise ValueError(f"region must be a Region, got {self.region!r}")
        if not isinstance(self.tier, Tier):
            raise ValueError(f"tier must be a Tier, got {self.tier!r}")
        if self.metadata is not None and not isinstance(self.metadata, dict):
            raise ValueError(f"metadata must be an object or null, got {self.metadata!r}")

    @classmethod
    def from_dict(cls, row: object) -> "Spot":
        """
        The inverse of `as_dict()`, strict: unknown or missing keys, and values
        of the wrong type, raise ValueError rather than being coerced. The one
        conversion is integer lat/lon to float.
        """
        if not isinstance(row, dict):
            raise ValueError(f"a spot must be an object, got {type(row).__name__}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(row) - known)
        if unknown:
            raise ValueError(f"unknown fields {unknown}")
        missing = sorted({"id", "name", "lat", "lon"} - set(row))
        if missing:
            raise ValueError(f"missing fields {missing}")

        values = dict(row)
        for label in ("aliases", "category", "source_refs"):
            if label in values:
                if not isinstance(values[label], list):
                    raise ValueError(f"{label} must be a list, got {values[label]!r}")
                values[label] = tuple(values[label])

        region = values.get("region")
        if region is not None:
            if not isinstance(region, dict):
                raise ValueError(f"region must be an object or null, got {region!r}")
            allowed = {f.name for f in fields(Region)}
            extra = sorted(set(region) - allowed)
            if extra:
                raise ValueError(f"region has unknown fields {extra}")
            values["region"] = Region(**region)

        if "tier" in values:
            try:
                values["tier"] = Tier(values["tier"])
            except ValueError:
                raise ValueError(
                    f"tier must be one of {[t.value for t in Tier]}, got {values['tier']!r}"
                ) from None

        for label in ("lat", "lon"):
            value = values[label]
            if isinstance(value, int) and not isinstance(value, bool):
                values[label] = float(value)

        return cls(**values)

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
