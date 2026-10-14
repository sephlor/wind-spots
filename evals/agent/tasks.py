"""Tasks: what the agent is asked to do.

One JSON object per line of tasks.jsonl:

    {"id": "crissy-now",
     "prompt": "Is Crissy Field windy enough to kite right now?",
     "notes": "Canonical name. One call, then report the real numbers.",
     "expect": {"tool": "required", "resolves": ["crissy-field"]}}

`prompt` is the user's words and the only thing the model sees. `notes` say
what a good run looks like, for whoever reads the trajectory.

`user_context` is optional and holds what this user knows but hasn't said yet:
where they are, which spot they meant, what they actually want. It is what the
stand-in user answers follow-up questions from, and it never reaches the agent
unless the agent asks.

`expect` is optional too, and is what a program can hold a run of the task
to: whether the tool had to be called, where the forecast had to be for, which
hours had to be fetched, whether the name could mean several places. `grade.py`
says what goes in it and which failure mode each part looks for. The model
never sees it. What sort of question a task is, for grouping runs, is read off
`expect` rather than stated twice.
"""

import json
import pathlib
from dataclasses import asdict, dataclass

from evals.agent.grade import check_expect

REQUIRED = {"id", "prompt", "notes"}

OPTIONAL = {"user_context", "expect"}


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    notes: str
    user_context: str = ""
    expect: dict | None = None

    def as_dict(self) -> dict:
        """The task as a run records it. A task with nothing to check has no
        `expect` at all, as tasks had before there was one."""
        task = asdict(self)
        if self.expect is None:
            del task["expect"]
        return task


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
    for name in (name for name in raw if name != "expect"):
        if not isinstance(raw[name], str) or not raw[name].strip():
            raise ValueError(f"{name} must be a non-empty string")
    if "expect" in raw:
        check_expect(raw["expect"])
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
