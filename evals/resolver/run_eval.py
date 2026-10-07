"""
Score the resolver against evals/resolver/eval_set.jsonl, over the real corpus.

Unit tests say whether the resolver behaves; this says how good its answers
are on the data we actually ship. Run it before and after changing the data
or the resolver.

    .venv/bin/python evals/resolver/run_eval.py                    # score, show in a local web page
    .venv/bin/python evals/resolver/run_eval.py --cli              # score, print to the terminal
    .venv/bin/python evals/resolver/run_eval.py --cli --update-baseline  # score, then save as baseline

Each row's `match` says what the candidate list must look like; on `top` rows,
`layer` also says which resolver layer must answer.

The web page (local development only: loopback, no auth) compares the run with
baseline.json. "Rerun eval" scores again, picking up edits to the eval set, data
or resolver code; "Update baseline" saves the results on screen as the baseline.

Exit codes (--cli): 0 every row passed, 1 a row failed, 2 the eval set is
malformed (nothing is scored until it's fixed).
"""

import argparse
import asyncio
import json
import pathlib
import subprocess
import sys
import threading
import webbrowser
from collections import Counter
from dataclasses import dataclass, field, fields
from enum import Enum
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from app.audit import TrafficLog  # noqa: E402
from app.gazetteer import Gazetteer, load_spots, normalize  # noqa: E402
from app.geocode import OpenMeteoGeocoder  # noqa: E402
from app.models import Candidate, GeoBias, MatchType, check_coordinates  # noqa: E402
from app.resolver import DEFAULT_LIMIT, Resolver, haversine_km, needs_confirmation  # noqa: E402

EVALS = pathlib.Path(__file__).resolve().parent
EVAL_SET = EVALS / "eval_set.jsonl"
BASELINE = EVALS / "baseline.json"
GEOCODE_FIXTURES = EVALS / "geocode_fixtures.json"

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
    no_extras: bool = False
    min_score: float | None = None
    confirm: bool | None = None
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
        if not isinstance(self.no_extras, bool):
            raise ValueError(f"no_extras must be true or false, got {self.no_extras!r}")
        if self.no_extras and not self.gold_spot_ids:
            raise ValueError("no_extras needs gold ids; use match 'none' to expect nothing")
        if self.min_score is not None:
            numeric = isinstance(self.min_score, (int, float)) and not isinstance(self.min_score, bool)
            if not numeric or not 0 < self.min_score <= 1:
                raise ValueError(f"min_score must be a number in (0, 1], got {self.min_score!r}")
            if self.match is Match.NONE:
                raise ValueError("min_score needs a first candidate; it can't go on match 'none'")
        if self.confirm is not None:
            if not isinstance(self.confirm, bool):
                raise ValueError(f"confirm must be true or false, got {self.confirm!r}")
            if self.match is Match.NONE:
                raise ValueError("confirm needs a first candidate; it can't go on match 'none'")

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


def make_resolver(gazetteer: Gazetteer, live_geocode: bool) -> Resolver:
    """
    The resolver under test. Its geocoder is the real one; by default it is
    answered from recorded Open-Meteo responses instead of the network, so a
    score doesn't move with the world and a run needs no connection. A name
    with no recording is answered as "no results".
    """
    if live_geocode:
        return Resolver(gazetteer, geocoder=OpenMeteoGeocoder(TrafficLog(None)))

    recorded = json.loads(GEOCODE_FIXTURES.read_text(encoding="utf-8"))

    def replay(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=recorded.get(request.url.params["name"], {}))

    client = httpx.AsyncClient(transport=httpx.MockTransport(replay))
    return Resolver(gazetteer, geocoder=OpenMeteoGeocoder(TrafficLog(None), client))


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
    """Apply the row's `match` rule, then `min_score`, `confirm` and `no_extras`.
    Returns (passed, reason if not)."""
    passed, reason = _judge_match(row, candidates, names)
    if passed and row.confirm is not None and candidates:
        asks = needs_confirmation(candidates[0])
        if asks != row.confirm:
            verb = "ask" if row.confirm else "act"
            return False, f"expected to {verb} on {candidates[0].spot.name!r} (score {candidates[0].score:.3f}), but it does not"
    if passed and row.min_score is not None and candidates and candidates[0].score < row.min_score:
        return False, f"top hit scores {candidates[0].score:.3f}, expected at least {row.min_score:g}"
    if passed and row.no_extras:
        extra = _extras(row, candidates, names)
        if extra:
            return False, f"expected no other candidates, also got {_shown(extra)}"
    return passed, reason


def _judge_match(row: EvalRow, candidates: list[Candidate], names: dict[str, str]) -> tuple[bool, str]:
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


def read_baseline() -> dict | None:
    return json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else None


def write_baseline(summary: dict) -> None:
    BASELINE.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# --- Web page ---------------------------------------------------------------
#
# Local development only. Scoring runs in a child process (`--score-json`), so
# each rerun imports the resolver code fresh.

DEFAULT_PORT = 8002

CSS = """
body { font: 14px/1.4 system-ui, sans-serif; margin: 2rem auto; max-width: 70rem; padding: 0 1rem; color: #222; }
h1 { font-size: 1.4rem; } h2 { font-size: 1.1rem; margin-top: 2rem; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: .3rem .6rem; border-bottom: 1px solid #ddd; vertical-align: top; }
th { background: #f5f5f5; }
.pass { color: #1a7f37; } .fail { color: #cf222e; font-weight: 600; }
.up { background: #e6ffec; } .down { background: #ffebe9; }
.muted { color: #777; } code { background: #f0f0f0; padding: 0 .25rem; border-radius: 3px; }
.cards { display: flex; gap: 1rem; flex-wrap: wrap; align-items: stretch; }
.card { border: 1px solid #ddd; border-radius: 6px; padding: .6rem 1rem; }
.card b { font-size: 1.3rem; display: block; }
.actions { display: flex; gap: .5rem; margin-left: auto; align-items: center; }
button { font: inherit; padding: .4rem .9rem; border: 1px solid #999; border-radius: 6px; background: #fff; cursor: pointer; }
button.primary { background: #1f6feb; border-color: #1f6feb; color: #fff; }
button:disabled { opacity: .5; cursor: default; }
.notice { background: #ddf4ff; border: 1px solid #54aeff; border-radius: 6px; padding: .5rem 1rem; margin: 1rem 0; }
.filters { display: flex; gap: .5rem; flex-wrap: wrap; align-items: center; margin: .5rem 0; }
.filters input { flex: 1; min-width: 14rem; }
.filters input, .filters select { font: inherit; padding: .3rem .5rem; }
#rows th { cursor: pointer; user-select: none; white-space: nowrap; }
#rows th.asc::after { content: " \\25B2"; font-size: .7em; }
#rows th.desc::after { content: " \\25BC"; font-size: .7em; }
"""

# Filters and column sorting for the all-rows table, in the browser.
SCRIPT = """
(function () {
  var table = document.getElementById("rows");
  if (!table) return;
  var body = table.tBodies[0];
  var rows = Array.prototype.slice.call(body.rows);
  var ids = ["f-text", "f-match", "f-now", "f-changed"];
  var el = {};
  ids.forEach(function (id) { el[id] = document.getElementById(id); });

  function apply() {
    var text = el["f-text"].value.toLowerCase();
    var shown = 0;
    rows.forEach(function (tr) {
      var ok = (!text || tr.textContent.toLowerCase().indexOf(text) !== -1) &&
        (!el["f-match"].value || tr.dataset.match === el["f-match"].value) &&
        (!el["f-now"].value || tr.dataset.now === el["f-now"].value) &&
        (!el["f-changed"].value || tr.dataset.changed === el["f-changed"].value);
      tr.hidden = !ok;
      if (ok) shown++;
    });
    document.getElementById("f-count").textContent = shown + " of " + rows.length + " rows";
  }
  ids.forEach(function (id) {
    el[id].addEventListener(id === "f-text" ? "input" : "change", apply);
  });

  var heads = table.tHead.rows[0].cells;
  Array.prototype.forEach.call(heads, function (th, col) {
    th.addEventListener("click", function () {
      var dir = th.classList.contains("asc") ? -1 : 1;
      Array.prototype.forEach.call(heads, function (h) { h.classList.remove("asc", "desc"); });
      th.classList.add(dir === 1 ? "asc" : "desc");
      rows.sort(function (a, b) {
        var x = a.cells[col].textContent, y = b.cells[col].textContent;
        return dir * x.localeCompare(y, undefined, { numeric: true, sensitivity: "base" });
      });
      rows.forEach(function (tr) { body.appendChild(tr); });
    });
  });
  apply();
})();
"""


def score() -> dict:
    """Score the eval set into plain data the page can render."""
    rows, errors = load_rows()
    if errors:
        return {"errors": errors}
    gazetteer = Gazetteer(load_spots())
    names = {spot.id: spot.name for spot in gazetteer.spots}
    results = asyncio.run(evaluate(rows, make_resolver(gazetteer, live_geocode=False), names))
    table = []
    for r in results:
        extra = _extras(r.row, r.candidates, names) if r.row.gold_spot_ids and r.passed else []
        table.append({
            "key": r.row.key,
            "match": r.row.match.value,
            "gold": ", ".join(names.get(g, g) for g in r.row.gold_spot_ids) or "–",
            "status": "pass" if r.passed else "fail",
            "detail": r.reason or _shown(r.candidates),
            "extra": _shown(extra) if extra else "",
        })
    return {"errors": [], "summary": summarize(results, names), "rows": table}


def score_in_subprocess() -> dict:
    done = subprocess.run([sys.executable, __file__, "--score-json"], capture_output=True, text=True)
    if done.returncode != 0:
        return {"errors": [], "crash": done.stderr}
    return json.loads(done.stdout)


def _ratio(pair: list[int] | None) -> str:
    return "–" if pair is None else f"{pair[0]}/{pair[1]}"


def _value(v: list[int] | int | None) -> float:
    if isinstance(v, list):
        return v[0] / v[1] if v[1] else 0
    return v or 0


def _delta(now: list[int] | int | None, was: list[int] | int | None, lower_is_better: bool = False) -> str:
    if was is None or now == was:
        return ""
    better = _value(now) < _value(was) if lower_is_better else _value(now) > _value(was)
    return "up" if better else "down"


def _status(value: str | None) -> str:
    if value in ("pass", "fail"):
        return f'<span class="{value}">{value}</span>'
    return f'<span class="muted">{value or "–"}</span>'


def _metrics(summary: dict, baseline: dict | None) -> str:
    was = baseline or {}
    lines = [("rows passed", [was["passed"], was["total"]] if was else None, [summary["passed"], summary["total"]], False)]
    for group, label in (("matches", "match"), ("layers", "layer")):
        for name, pair in summary[group].items():
            lines.append((f"{label}: {name}", was.get(group, {}).get(name), pair, False))
    lines.append(("retrieval recall", was.get("retrieval_recall"), summary["retrieval_recall"], False))
    lines.append(("rows with extra candidates", was.get("extra_candidate_rows"), summary["extra_candidate_rows"], True))
    body = "".join(
        f'<tr><td>{escape(name)}</td><td>{_ratio(old) if isinstance(old, list) or old is None else old}</td>'
        f'<td class="{_delta(new, old, lower)}">{_ratio(new) if isinstance(new, list) else new}</td></tr>'
        for name, old, new, lower in lines
    )
    return f"<table><tr><th></th><th>baseline</th><th>now</th></tr>{body}</table>"


def _changes(summary: dict, baseline: dict | None) -> str:
    if baseline is None:
        return '<p class="muted">No baseline saved yet. Use "Update baseline" to save this run as one.</p>'
    was, now = baseline["rows"], summary["rows"]
    changed = [(k, was.get(k, "new"), s) for k, s in now.items() if was.get(k) != s]
    changed += [(k, s, "removed") for k, s in was.items() if k not in now]
    if not changed:
        return '<p class="muted">No row changed since the baseline.</p>'
    items = "".join(
        f"<tr><td>{escape(k)}</td><td>{_status(a)}</td><td>{_status(b)}</td></tr>" for k, a, b in sorted(changed)
    )
    return f"<table><tr><th>row</th><th>baseline</th><th>now</th></tr>{items}</table>"


def _row_table(rows: list[dict], baseline: dict | None) -> str:
    was_rows = (baseline or {}).get("rows", {})
    out = []
    for r in rows:
        was = was_rows.get(r["key"])
        css = ""
        if baseline and was != r["status"]:
            css = "up" if r["status"] == "pass" else "down"
        detail = escape(r["detail"])
        if r["extra"]:
            detail += f'<br><span class="muted">extra: {escape(r["extra"])}</span>'
        changed = "changed" if css else "same"
        out.append(
            f'<tr class="{css}" data-match="{r["match"]}" data-now="{r["status"]}" data-changed="{changed}">'
            f'<td>{escape(r["key"])}</td><td>{r["match"]}</td><td>{escape(r["gold"])}</td>'
            f'<td>{_status(was)}</td><td>{_status(r["status"])}</td><td>{detail}</td></tr>'
        )
    matches = "".join(f"<option>{m}</option>" for m in sorted({r["match"] for r in rows}))
    controls = (
        '<div class="filters">'
        '<input id="f-text" type="search" placeholder="Search rows, gold spots, candidates">'
        f'<select id="f-match"><option value="">any match</option>{matches}</select>'
        '<select id="f-now"><option value="">pass or fail</option><option>pass</option><option>fail</option></select>'
        '<select id="f-changed"><option value="">changed or not</option>'
        '<option value="changed">changed vs baseline</option><option value="same">unchanged</option></select>'
        '<span id="f-count" class="muted"></span></div>'
    )
    heads = ("row", "match", "gold", "baseline", "now", "candidates / why it failed")
    head = "<tr>" + "".join(f"<th>{h}</th>" for h in heads) + "</tr>"
    return f'{controls}<table id="rows"><thead>{head}</thead><tbody>{"".join(out)}</tbody></table>'


def render(scored: dict, notice: str = "") -> str:
    """The whole page for one scoring result (`scored`) against the saved baseline."""
    usable = "summary" in scored
    actions = (
        '<div class="actions">'
        '<form method="post" action="/rerun"><button class="primary">Rerun eval</button></form>'
        f'<form method="post" action="/update-baseline" onsubmit="return confirm(\'Save these results as the baseline?\')">'
        f'<button{"" if usable else " disabled"}>Update baseline</button></form></div>'
    )
    if not usable:
        problem = scored.get("crash")
        if problem:
            detail = f"<h2>Scoring crashed</h2><pre>{escape(problem)}</pre>"
        else:
            items = "".join(f"<li>{escape(e)}</li>" for e in scored["errors"])
            detail = f"<h2>Eval set errors</h2><p>{escape(EVAL_SET.name)} is malformed; nothing was scored.</p><ul>{items}</ul>"
        body = f'<div class="cards">{actions}</div>{detail}'
    else:
        summary, baseline = scored["summary"], read_baseline()
        failed = summary["total"] - summary["passed"]
        body = (
            f'<div class="cards"><div class="card"><b>{summary["passed"]}/{summary["total"]}</b>rows passed</div>'
            f'<div class="card"><b>{failed}</b>failing</div>{actions}</div>'
            f"<h2>Metrics</h2>{_metrics(summary, baseline)}"
            f"<h2>Changes since baseline</h2>{_changes(summary, baseline)}"
            f"<h2>All rows</h2>{_row_table(scored['rows'], baseline)}"
        )
    banner = f'<div class="notice">{escape(notice)}</div>' if notice else ""
    return (
        f"<!doctype html><meta charset=utf-8><title>Resolver evals</title><style>{CSS}</style>"
        f"<h1>Resolver evals</h1>{banner}{body}<script>{SCRIPT}</script>"
    )


class Session:
    """The last scoring result the page shows. Shared by the request threads."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.scored = score_in_subprocess()
        self.notice = ""


def make_handler(session: Session) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes = b"", location: str = "") -> None:
            self.send_response(status)
            if location:
                self.send_header("Location", location)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.split("?")[0] != "/":
                self._send(404)
                return
            with session.lock:
                page, session.notice = render(session.scored, session.notice), ""
            self._send(200, page.encode("utf-8"))

        def do_POST(self) -> None:
            with session.lock:
                if self.path == "/rerun":
                    session.scored = score_in_subprocess()
                    session.notice = "Scored again."
                elif self.path == "/update-baseline":
                    if "summary" in session.scored:
                        write_baseline(session.scored["summary"])
                        session.notice = f"Saved these results as {BASELINE.name}."
                    else:
                        session.notice = "Nothing to save: the last run didn't score."
                else:
                    self._send(404)
                    return
            self._send(303, location="/")

        def log_message(self, format: str, *args: object) -> None:
            pass

    return Handler


def serve(port: int) -> int:
    print("scoring...", file=sys.stderr)
    session = Session()
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))
    url = f"http://127.0.0.1:{port}"
    print(f"{url}  (ctrl-c to stop)", file=sys.stderr)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def run_cli(update_baseline: bool, live_geocode: bool) -> int:
    rows, errors = load_rows()
    if errors:
        print(f"\nEVAL SET ERRORS ({EVAL_SET.name}); nothing was scored")
        for error in errors:
            print(f"  {error}")
        print()
        return 2

    gazetteer = Gazetteer(load_spots())
    names = {spot.id: spot.name for spot in gazetteer.spots}
    results = asyncio.run(evaluate(rows, make_resolver(gazetteer, live_geocode), names))
    summary = summarize(results, names)

    report(results, summary, names)
    baseline = read_baseline()
    if baseline:
        compare(summary, baseline)
    if update_baseline:
        write_baseline(summary)
        print(f"\nsaved {BASELINE.name}")
    print()

    return 0 if summary["passed"] == summary["total"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cli", action="store_true", help="print the results instead of opening the web page")
    parser.add_argument("--update-baseline", action="store_true", help=f"with --cli: save this run as {BASELINE.name}")
    parser.add_argument("--live-geocode", action="store_true", help="with --cli: geocode against Open-Meteo instead of the recorded responses (network)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="web page port (default %(default)s)")
    parser.add_argument("--score-json", action="store_true", help=argparse.SUPPRESS)  # child mode of the web page
    args = parser.parse_args()

    if args.score_json:
        print(json.dumps(score()))
        return 0
    if args.update_baseline and not args.cli:
        parser.error("--update-baseline needs --cli (the web page has an Update baseline button)")
    if args.live_geocode and not args.cli:
        parser.error("--live-geocode needs --cli")
    if args.cli:
        return run_cli(args.update_baseline, args.live_geocode)
    return serve(args.port)


if __name__ == "__main__":
    raise SystemExit(main())
