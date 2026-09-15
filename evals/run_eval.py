"""
Score the resolver against evals/eval_set.jsonl, over the real corpus.

Unit tests say whether the resolver behaves; this says how good its answers
are on the data we actually ship. Run it before and after changing the data
or the resolver.

    .venv/bin/python evals/run_eval.py                    # score, compare to baseline
    .venv/bin/python evals/run_eval.py --update-baseline  # score, then save as baseline

Each row's `match` says what the candidate list must look like; on `top` rows,
`layer` also says which resolver layer must answer.

Exit codes: 0 every row passed, 1 a row failed, 2 the eval set is malformed
(nothing is scored until it's fixed).
"""

import argparse
import asyncio
import json
import pathlib
import sys
from collections import Counter
from dataclasses import dataclass, field, fields
from enum import Enum

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.gazetteer import Gazetteer, load_spots, normalize  # noqa: E402
from app.models import Candidate, GeoBias, MatchType, check_coordinates  # noqa: E402
from app.resolver import DEFAULT_LIMIT, Resolver, haversine_km  # noqa: E402

EVALS = pathlib.Path(__file__).resolve().parent
EVAL_SET = EVALS / "eval_set.jsonl"
BASELINE = EVALS / "baseline.json"

DEFAULT_WITHIN_KM = 25.0


class Match(str, Enum):
    """What the candidate list must look like."""

    TOP = "top"    # the one gold id is the first candidate
    ALL = "all"    # every gold id is among the candidates
    NONE = "none"  # no candidates
    NEAR = "near"  # the first candidate is within `expect_near` of a point,
                   # whatever produced it (places with no id, e.g. geocoded)


LAYERS = (MatchType.EXACT, MatchType.ALIAS, MatchType.FUZZY)


@dataclass(frozen=True)
class Near:
    """Where the first candidate must land."""

    lat: float
    lon: float
    within_km: float = DEFAULT_WITHIN_KM

    def __post_init__(self) -> None:
        check_coordinates(self.lat, self.lon)
        if not isinstance(self.within_km, (int, float)) or self.within_km <= 0:
            raise ValueError(f"within_km must be a positive number, got {self.within_km!r}")


@dataclass(frozen=True)
class EvalRow:
    """One line of the eval set. Construction fails on anything malformed."""

    utterance: str
    gold_spot_ids: tuple[str, ...]
    match: Match
    layer: MatchType | None = None
    bias: GeoBias | None = None
    expect_near: Near | None = None
    limit: int = DEFAULT_LIMIT
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.utterance, str) or not self.utterance.strip():
            raise ValueError("utterance must be a non-empty string")
        if not all(isinstance(g, str) and g for g in self.gold_spot_ids):
            raise ValueError("gold_spot_ids must be non-empty strings")

        count = len(self.gold_spot_ids)
        allowed = {
            Match.TOP: count == 1,
            Match.ALL: count >= 1,
            Match.NONE: count == 0,
            Match.NEAR: count == 0,
        }[self.match]
        if not allowed:
            raise ValueError(f"match {self.match.value!r} can't take {count} gold ids")

        if self.layer is not None:
            if self.match is not Match.TOP:
                raise ValueError("layer is only allowed on match 'top'")
            if self.layer not in LAYERS:
                raise ValueError(f"layer must be one of {[m.value for m in LAYERS]}")
        if self.match is Match.NEAR and self.expect_near is None:
            raise ValueError("match 'near' needs expect_near")
        if not isinstance(self.limit, int) or isinstance(self.limit, bool) or self.limit < 1:
            raise ValueError(f"limit must be a positive integer, got {self.limit!r}")
        if self.bias is not None:
            check_coordinates(self.bias.lat, self.bias.lon)

    @property
    def key(self) -> str:
        """Identifies a row across runs: the utterance, plus the bias if any."""
        near = f" @ {self.bias.lat:g},{self.bias.lon:g}" if self.bias else ""
        return self.utterance + near

    @classmethod
    def from_json(cls, data: object) -> "EvalRow":
        if not isinstance(data, dict):
            raise ValueError("a row must be a JSON object")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown fields {unknown}")
        missing = sorted({"utterance", "gold_spot_ids", "match"} - set(data))
        if missing:
            raise ValueError(f"missing fields {missing}")
        if not isinstance(data["gold_spot_ids"], list):
            raise ValueError("gold_spot_ids must be a list")

        values = dict(data)
        values["gold_spot_ids"] = tuple(data["gold_spot_ids"])
        values["match"] = _enum(Match, data["match"], "match")
        if "layer" in data:
            values["layer"] = _enum(MatchType, data["layer"], "layer")
        if "bias" in data:
            values["bias"] = _build(GeoBias, data["bias"], "bias")
        if "expect_near" in data:
            values["expect_near"] = _build(Near, data["expect_near"], "expect_near")
        return cls(**values)


def _enum(kind: type[Enum], value: object, label: str) -> Enum:
    try:
        return kind(value)
    except ValueError:
        raise ValueError(f"{label} must be one of {[m.value for m in kind]}, got {value!r}") from None


def _build(kind: type, value: object, label: str) -> object:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    allowed = {f.name for f in fields(kind)}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{label} has unknown fields {unknown}; allowed {sorted(allowed)}")
    try:
        return kind(**value)
    except TypeError as exc:
        raise ValueError(f"{label}: {exc}") from None


def load_rows(path: pathlib.Path | None = None) -> tuple[list[EvalRow], list[str]]:
    """Every row, or the problems that stop the eval set being scored."""
    path = path or EVAL_SET
    rows: list[EvalRow] = []
    errors: list[str] = []
    seen: dict[str, int] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {number}: not valid JSON ({exc.msg})")
            continue
        try:
            row = EvalRow.from_json(data)
        except ValueError as exc:
            errors.append(f"line {number}: {exc}")
            continue
        if row.key in seen:
            errors.append(f"line {number}: duplicate of line {seen[row.key]} ({row.key!r})")
            continue
        seen[row.key] = number
        rows.append(row)
    return rows, errors


@dataclass
class Result:
    row: EvalRow
    passed: bool
    candidates: list[Candidate] = field(default_factory=list)
    reason: str = ""


def _shown(candidates: list[Candidate]) -> str:
    if not candidates:
        return "nothing"
    return ", ".join(f"{c.spot.name}[{c.match_type.value}]" for c in candidates)


def _judge_near(row: EvalRow, candidates: list[Candidate]) -> tuple[bool, str]:
    """`expect_near`: the top hit must land within `within_km` of a point."""
    target = row.expect_near
    if target is None:
        return True, ""
    if not candidates:
        return False, f"expected a hit within {target.within_km:g} km, got nothing"
    top = candidates[0].spot
    off = haversine_km(target.lat, target.lon, top.lat, top.lon)
    if off <= target.within_km:
        return True, ""
    return False, f"top hit {top.name!r} is {off:,.0f} km off (allowed {target.within_km:g})"


def judge(row: EvalRow, candidates: list[Candidate], names: dict[str, str]) -> tuple[bool, str]:
    """Apply the row's `match` rule. Returns (passed, reason if not)."""
    absent = [g for g in row.gold_spot_ids if g not in names]
    if absent:
        return False, f"gold spot not in the corpus: {absent}"

    got = [c.spot.id for c in candidates]

    if row.match is Match.NONE:
        return (not candidates), f"expected nothing, got {_shown(candidates)}"

    if row.match is Match.NEAR:
        return _judge_near(row, candidates)

    if row.match is Match.ALL:
        missing = [names[g] for g in row.gold_spot_ids if g not in got]
        if missing:
            return False, f"missing {missing}; got {_shown(candidates)}"
        return _judge_near(row, candidates)

    # Match.TOP
    target = row.gold_spot_ids[0]
    if got and got[0] == target:
        answered = candidates[0].match_type
        if row.layer is not None and answered is not row.layer:
            return False, f"right spot, but from the {answered.value} layer, expected {row.layer.value}"
        return _judge_near(row, candidates)
    if target in got:
        return False, f"gold at rank {got.index(target) + 1}; got {_shown(candidates)}"
    return False, f"expected {names[target]!r}, got {_shown(candidates)}"


async def evaluate(rows: list[EvalRow], resolver: Resolver, names: dict[str, str]) -> list[Result]:
    results = []
    for row in rows:
        candidates = await resolver.resolve(row.utterance, bias=row.bias, limit=row.limit)
        passed, reason = judge(row, candidates, names)
        results.append(Result(row, passed, candidates, "" if passed else reason))
    return results


def _extras(row: EvalRow, candidates: list[Candidate], names: dict[str, str]) -> list[Candidate]:
    """Non-gold candidates. Places sharing a gold spot's name are homonyms the
    row expects, not junk, so they don't count."""
    gold_names = {normalize(names[g]) for g in row.gold_spot_ids if g in names}
    return [
        c for c in candidates
        if c.spot.id not in row.gold_spot_ids and normalize(c.spot.name) not in gold_names
    ]


def summarize(results: list[Result], names: dict[str, str]) -> dict:
    """The numbers worth comparing across runs."""
    matches: dict[str, list[int]] = {}
    layers: dict[str, list[int]] = {}
    for r in results:
        groups = [(matches, r.row.match.value)]
        if r.row.layer is not None:
            groups.append((layers, r.row.layer.value))
        for group, name in groups:
            counts = group.setdefault(name, [0, 0])
            counts[0] += r.passed
            counts[1] += 1

    gold_total = sum(len(r.row.gold_spot_ids) for r in results)
    gold_found = sum(
        g in {c.spot.id for c in r.candidates}
        for r in results
        for g in r.row.gold_spot_ids
    )
    noisy = [r for r in results if r.row.gold_spot_ids and _extras(r.row, r.candidates, names)]
    return {
        "passed": sum(r.passed for r in results),
        "total": len(results),
        "matches": dict(sorted(matches.items())),
        "layers": dict(sorted(layers.items())),
        "retrieval_recall": [gold_found, gold_total],
        "extra_candidate_rows": len(noisy),
        "gold_rows": sum(1 for r in results if r.row.gold_spot_ids),
        "rows": {r.row.key: "pass" if r.passed else "fail" for r in results},
    }


def report(results: list[Result], summary: dict, names: dict[str, str]) -> None:
    failed = summary["total"] - summary["passed"]
    print(f"\nrows passed: {summary['passed']}/{summary['total']}" + (f"  ({failed} failed)" if failed else ""))

    for title, groups in (("by match", summary["matches"]), ("by layer (top rows)", summary["layers"])):
        print(f"\n{title}")
        for name, (ok, ran) in groups.items():
            print(f"  {name:18} {ok}/{ran}")

    layers = Counter(r.candidates[0].match_type.value if r.candidates else "none" for r in results)
    print("\ntop-hit layer")
    for layer, count in sorted(layers.items()):
        print(f"  {layer:18} {count}")

    # Found anywhere vs ranked first: a recall miss is missing data, a ranking
    # miss is a scoring problem.
    found, total = summary["retrieval_recall"]
    print("\nretrieval recall")
    print(f"  {'gold spot ids':18} {found}/{total}")

    # Passing rows can still drag in junk alongside the right answer.
    print("\nextra candidates returned")
    print(f"  {'rows with gold ids':18} {summary['extra_candidate_rows']}/{summary['gold_rows']}")
    for r in results:
        if r.row.gold_spot_ids:
            extra = _extras(r.row, r.candidates, names)
            if extra:
                print(f"    {r.row.key!r}: {_shown(extra)}")

    misses = [r for r in results if not r.passed]
    if misses:
        print("\nMISSES")
        for r in misses:
            print(f"  [{r.row.match.value}] {r.row.key!r}")
            print(f"      {r.reason}")


def compare(summary: dict, baseline: dict) -> None:
    """What changed since the saved baseline."""
    print("\nvs baseline")
    print(f"  rows passed        {baseline['passed']}/{baseline['total']} -> {summary['passed']}/{summary['total']}")
    for name_of in ("matches", "layers"):
        now_groups, was_groups = summary[name_of], baseline.get(name_of, {})
        for name in sorted(set(now_groups) | set(was_groups)):
            now, was = now_groups.get(name, [0, 0]), was_groups.get(name, [0, 0])
            if now != was:
                print(f"  {name:18} {was[0]}/{was[1]} -> {now[0]}/{now[1]}")
    if summary["extra_candidate_rows"] != baseline["extra_candidate_rows"]:
        print(f"  {'extra candidates':18} {baseline['extra_candidate_rows']} -> {summary['extra_candidate_rows']} rows")
    changed = {
        key: (baseline["rows"].get(key, "new"), status)
        for key, status in summary["rows"].items()
        if baseline["rows"].get(key) != status
    }
    changed.update({key: (status, "removed") for key, status in baseline["rows"].items() if key not in summary["rows"]})
    for key, (was, now) in sorted(changed.items()):
        print(f"  {key!r}: {was} -> {now}")
    if not changed:
        print("  no row changed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--update-baseline", action="store_true", help=f"save this run as {BASELINE.name}")
    args = parser.parse_args()

    rows, errors = load_rows()
    if errors:
        print(f"\nEVAL SET ERRORS ({EVAL_SET.name}); nothing was scored")
        for error in errors:
            print(f"  {error}")
        print()
        return 2

    gazetteer = Gazetteer(load_spots())
    names = {spot.id: spot.name for spot in gazetteer.spots}
    results = asyncio.run(evaluate(rows, Resolver(gazetteer), names))
    summary = summarize(results, names)

    report(results, summary, names)
    if BASELINE.exists():
        compare(summary, json.loads(BASELINE.read_text(encoding="utf-8")))
    if args.update_baseline:
        BASELINE.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nsaved {BASELINE.name}")
    print()

    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
