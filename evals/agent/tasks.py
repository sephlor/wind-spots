"""Tasks: what the agent is asked to do.

One JSON object per line of tasks.jsonl:

    {"id": "crissy-now", "category": "exact",
     "prompt": "Is Crissy Field windy enough to kite right now?",
     "notes": "Canonical name. One call, then report the real numbers."}

`prompt` is the user's words and the only thing the model sees. `notes` say
what a good run looks like, for whoever reads the trajectory. `category` says
which behavior the task exercises, so runs can be compared category by
category.

`user_context` is optional and holds what this user knows but hasn't said yet:
where they are, which spot they meant, what they actually want. It is what the
stand-in user answers follow-up questions from, and it never reaches the agent
unless the agent asks.
"""

import json
import pathlib
from dataclasses import asdict, dataclass

CATEGORIES = {
    "exact": "a spot by its canonical name",
    "alias": "local slang or a short name the tool knows",
    "fuzzy": "a misspelling; weak matches should make the agent ask",
    "homonym": "a name shared by spots in different places; `near` decides",
    "unresolved": "a name the tool can't place; say so or supply coordinates",
    "coordinates": "the user gives a position rather than a name",
    "multi_spot": "several spots in one question",
    "open_ended": "the user doesn't name a spot; the agent has to pick",
    "no_tool": "a wind-sports question that needs no forecast",
}

REQUIRED = {"id", "category", "prompt", "notes"}

OPTIONAL = {"user_context"}


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    prompt: str
    notes: str
    user_context: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class BadTasks(ValueError):
    """The tasks file has problems; every one is listed, with its line number."""

    def __init__(self, path: pathlib.Path, problems: list[str]):
        self.problems = problems
        super().__init__(f"{path}:\n" + "\n".join(f"  {problem}" for problem in problems))


def parse_task(line: str) -> Task:
    """One line of tasks.jsonl, or ValueError saying what's wrong with it."""
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON ({exc.msg})") from None
    if not isinstance(raw, dict):
        raise ValueError("not a JSON object")
    if missing := REQUIRED - raw.keys():
        raise ValueError(f"missing {', '.join(sorted(missing))}")
    if unknown := raw.keys() - REQUIRED - OPTIONAL:
        raise ValueError(f"unknown field {', '.join(sorted(unknown))}")
    for name in raw:
        if not isinstance(raw[name], str) or not raw[name].strip():
            raise ValueError(f"{name} must be a non-empty string")
    if raw["category"] not in CATEGORIES:
        raise ValueError(f"unknown category {raw['category']!r}")
    return Task(**raw)


def load_tasks(path: pathlib.Path) -> list[Task]:
    """Every task in the file, or BadTasks listing every bad line. Blank lines are skipped."""
    tasks: list[Task] = []
    problems: list[str] = []
    seen: dict[str, int] = {}
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            task = parse_task(line)
        except ValueError as exc:
            problems.append(f"line {number}: {exc}")
            continue
        if task.id in seen:
            problems.append(f"line {number}: duplicate id {task.id!r} (first on line {seen[task.id]})")
            continue
        seen[task.id] = number
        tasks.append(task)
    if problems:
        raise BadTasks(path, problems)
    return tasks
