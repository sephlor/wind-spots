import json
import pathlib
import unicodedata
from collections import defaultdict

from app.models import Spot

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"


def normalize(text: str) -> str:
    """
    Fold a surface form to its lookup key: strip accents, casefold, collapse
    whitespace.
    """
    decomposed = unicodedata.normalize("NFD", text)
    unaccented = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(unaccented.casefold().split())


class SpotDataError(ValueError):
    """
    The spot data file is malformed. The message lists every bad row.
    """


def source_paths() -> list[pathlib.Path]:
    """
    The corpus files, in a stable order.
    """
    return sorted(DATA_DIR.glob("*.json"))


def _read_file(path: pathlib.Path) -> list:
    """
    One corpus file's rows. Raises SpotDataError unless it is a JSON list.
    """
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SpotDataError(f"{path.name}: not valid JSON ({exc})") from None
    if not isinstance(rows, list):
        raise SpotDataError(f"{path.name}: must be a JSON list of spots, got {type(rows).__name__}")
    return rows


def load_rows(paths: list[pathlib.Path] | None = None) -> list:
    """
    Raw JSON rows from every corpus file, concatenated.
    """
    rows: list = []
    for path in source_paths() if paths is None else paths:
        rows.extend(_read_file(path))
    return rows


def load_spots(paths: list[pathlib.Path] | None = None) -> tuple[Spot, ...]:
    """
    Read the corpus into Spots, rejecting malformed rows (see `Spot.from_dict`).
    Every bad row, in every file, is reported in one SpotDataError.
    """
    spots: list[Spot] = []
    errors: list[str] = []
    for path in source_paths() if paths is None else paths:
        for index, row in enumerate(_read_file(path)):
            try:
                spots.append(Spot.from_dict(row))
            except (ValueError, TypeError) as exc:
                label = row.get("id") if isinstance(row, dict) else None
                errors.append(f"{path.name} row {index}" + (f" ({label})" if label else "") + f": {exc}")
    if errors:
        raise SpotDataError("malformed spots:\n  " + "\n  ".join(errors))
    return tuple(spots)


class Gazetteer:
    """
    Immutable indexes over a fixed set of spots.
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

        # Frozen on the way out: these are shared, and a caller that mutated a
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
