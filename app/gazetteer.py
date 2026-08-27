import json
import pathlib
import unicodedata
from collections import defaultdict

from app.models import Region, Spot, Tier

DATA_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "spots.json"

def normalize(text: str) -> str:
    """
    Fold a surface form to its lookup key.

    """

    decomposed = unicodedata.normalize("NFD", text)
    unaccented = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(unaccented.casefold().split())

def _spot(row: dict) -> Spot:
    """
    Turn one json row into a Spot.
    """
    region = row.get("region")
    return Spot(
        id=row["id"],
        name=row["name"],
        lat=float(row["lat"]),
        lon=float(row["lon"]),
        slug=row.get("slug", ""),
        aliases=tuple(row.get("aliases") or ()),
        region=Region(**region) if region else None,
        category=tuple(row.get("category") or ("kite",)),
        tier=Tier(row.get("tier") or Tier.UNKNOWN.value),
        source_refs=tuple(row.get("source_refs") or ()),
        metadata=row.get("metadata"),
    )

def load_spots(path: pathlib.Path | None = None) -> tuple[Spot, ...]:
    """
    Read the corpus into Spots.
    """
    with (path or DATA_PATH).open(encoding="utf-8") as handle:
        rows = json.load(handle)
    return tuple(_spot(row) for row in rows)

class Gazetteer:
    """
    Immutabel indexes over a fixed set of spots.
    """

    def __init__(self, spots: tuple[Spot, ...]) -> None:
        self.spots = tuple(spots)

        names: dict[str, list[Spot]] = defaultdict(list)
        aliases: dict[str, list[Spot]] = defaultdict(list)
        forms: list[tuple[str, Spot]] = []

        for spot in self.spots:
            key = normalize(spot.name)
            if key:
                names[key].append(spot)
                forms.append((key, spot))
            for alias in spot.aliases:
                key = normalize(alias)
                if key:
                    aliases[key].append(spot)
                    forms.append((key, spot))

        # # Frozen on the way out: these are shared, and a caller that mutated a
        # returned list would corrupt the index for everyone after it.
        self._by_name = {key: tuple(hits) for key, hits in names.items()}
        self._by_alias = {key: tuple(hits) for key, hits in aliases.items()}
        self.surface_forms = tuple(forms)

    def by_name(self, query: str) -> tuple[Spot, ...]:
        return self._by_name.get(normalize(query), ())

    def by_alias(self, query: str) -> tuple[Spot, ...]:
        return self._by_alias.get(normalize(query), ())

    def __len__(self) -> int:
        return len(self.spots)
    
# Read once at import
GAZETEER = Gazetteer(load_spots())