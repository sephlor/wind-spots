"""Everything the harness keeps on disk, read and written in one place.

Two sources hold runs and the labels read off them. They are the same shape
and are handled by the same code:

    eval   the harness's own runs: runs/ and graded/, labels.jsonl beside them
    chat   what real people asked: the snapshot `scripts/pull_logs.py` keeps
           outside the repo, <data>/latest/chat.jsonl and traffic.db, with
           chat-labels.jsonl beside the snapshots

The task set (tasks.jsonl) belongs to neither: it is the repo's, and it is the
one thing here that is edited rather than appended to. A task that began as
something a person asked is recorded in <data>/promotions.jsonl, which stays
with the private data, so the task itself carries no trace of the conversation.

The traffic log is only ever read. A tool call's row is found by the id its
trajectory recorded; for calls logged before trajectories recorded one, the
row is guessed from who called, when, and with what, and the answer says which
of the two it was.
"""

import json
import os
import pathlib
import re
import sqlite3
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

from evals.agent import labels as labeling
from evals.agent import tasks as tasking

HERE = pathlib.Path(__file__).resolve().parent
RUNS = HERE / "runs"
# Run files a label points at are moved here, so they are read alongside runs/.
GRADED = HERE / "graded"
LABELS = HERE / "labels.jsonl"
# The run later runs are read against. It is a run file like any other, kept
# with the graded ones, so it is listed, opened and labelled the same way; only
# its name is special.
BASELINE = "baseline.jsonl"
TASKS = HERE / "tasks.jsonl"

# Where scripts/pull_logs.py keeps its snapshots. The two have to agree.
DATA_ENV = "WIND_DATA"
DEFAULT_DATA = "~/wind-data"

# Run files are named for the UTC time they started. Only bare names like that
# are read, so a request can't reach outside a source's folders.
RUN_NAME = re.compile(r"[\w.-]+\.jsonl")

# The name the chat page's tool calls are logged under.
CHAT_CLIENT = "wind-chat-web"

# How far either side of an exchange a traffic row may sit and still be its
# call, when there is no recorded link and the row has to be guessed.
GUESS_SLACK = timedelta(seconds=5)

TASK_FIELDS = ("id", "prompt", "notes", "user_context", "expect")


class Rejected(ValueError):
    """What was asked for cannot be done as given; the message says why."""


def data_folder() -> pathlib.Path:
    return pathlib.Path(os.environ.get(DATA_ENV) or DEFAULT_DATA).expanduser()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- Runs --------------------------------------------------------------------


def read_runs(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def new_run_path(runs: pathlib.Path = RUNS) -> pathlib.Path:
    """Where a run starting now is written: a file named for the UTC time."""
    runs.mkdir(parents=True, exist_ok=True)
    return runs / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl"


def append_run(path: pathlib.Path, trajectory) -> dict:
    """Add one finished trajectory to a run file, and return it as saved."""
    with path.open("a") as sink:
        sink.write(trajectory.to_json() + "\n")
    return trajectory.to_dict()


def describe(path: pathlib.Path) -> dict:
    """What a run file holds: when it ran, on which model, how much of it."""
    try:
        records = read_runs(path)
    except ValueError as exc:
        return {"name": path.name, "unreadable": str(exc)}
    stops: dict[str, int] = {}
    for record in records:
        stop = record.get("stop_reason") or "-"
        stops[stop] = stops.get(stop, 0) + 1
    started = [record["started_at"] for record in records if record.get("started_at")]
    return {
        "name": path.name,
        "started_at": min(started, default=None),
        "last_started_at": max(started, default=None),
        "runs": len(records),
        "tasks": len({record.get("task_id") for record in records}),
        "samples": max((record.get("sample", 1) for record in records), default=0),
        "models": sorted({record.get("model") or "-" for record in records}),
        "stops": stops,
        "folder": path.parent.name,
        "recordings": sorted(
            {record["forecasts"]["name"] for record in records if (record.get("forecasts") or {}).get("name")}
        ),
        "retries": sum((record.get("waiting") or {}).get("retries", 0) for record in records),
    }


# --- The traffic log ---------------------------------------------------------


def _spot_key(spot) -> tuple:
    if isinstance(spot, dict):
        return (spot.get("name"), spot.get("lat"), spot.get("lon"))
    return (spot, None, None)


def _same_request(logged: dict, asked: dict) -> bool:
    """Whether a logged request is what these tool-call arguments would send."""
    spots = asked.get("spots")
    if not isinstance(spots, list) or not isinstance(logged.get("spots"), list):
        return False
    if [_spot_key(spot) for spot in spots] != [_spot_key(spot) for spot in logged["spots"]]:
        return False
    if asked.get("hours", 6) != logged.get("hours"):
        return False
    if asked.get("start") != logged.get("start"):
        return False
    near, logged_near = asked.get("near") or {}, logged.get("near") or {}
    if not isinstance(near, dict):
        return False
    return (near.get("lat"), near.get("lon")) == (logged_near.get("lat"), logged_near.get("lon"))


def _arguments(record: dict, step_index: int) -> dict:
    """The arguments of the call a tool result answers: the matching call in
    the model turn just before it."""
    result = record["steps"][step_index]
    for step in reversed(record["steps"][:step_index]):
        if step["type"] == "model":
            for call in step["tool_calls"]:
                if call["id"] == result["call_id"]:
                    return call["args"] if isinstance(call["args"], dict) else {}
            break
    return {}


def _stamp(moment: datetime) -> str:
    """A time as the traffic log writes it, so the two compare as text."""
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def _rows(conn: sqlite3.Connection, sql: str, *params) -> list[dict]:
    return [dict(row) for row in conn.execute(sql, params)]


# --- A source ------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """Runs, the labels read off them, and the traffic log behind them, if any."""

    name: str
    run_dirs: tuple[pathlib.Path, ...]
    labels: pathlib.Path
    traffic: pathlib.Path | None = None
    # Where this source's baseline run is kept, if it has such a thing.
    baseline: pathlib.Path | None = None

    def run_files(self) -> dict[str, pathlib.Path]:
        """Run files by name. A name found in two folders is the first folder's."""
        found: dict[str, pathlib.Path] = {}
        for folder in self.run_dirs:
            for path in folder.glob("*.jsonl"):
                found.setdefault(path.name, path)
        return found

    def list_runs(self) -> list[dict]:
        """Every run file, newest first, with enough about it to tell it apart."""
        files = self.run_files()
        listed = [describe(files[name]) for name in sorted(files, reverse=True)]
        for run in listed:
            run["baseline"] = self.baseline is not None and files[run["name"]] == self.baseline
        return listed

    def set_baseline(self, run: str) -> dict:
        """Make a run the baseline: the one later runs are read against.

        The run's trajectories are copied, ids and all, so labels already
        given to them still apply, and the original file is left where it was.
        The old baseline is replaced in one step.
        """
        if self.baseline is None:
            raise Rejected("This source keeps no baseline.")
        files = self.run_files()
        if run not in files or not RUN_NAME.fullmatch(run):
            raise Rejected(f"no run file called {run}")
        if files[run] == self.baseline:
            raise Rejected("That run is the baseline already.")
        text = files[run].read_text()
        if not text.strip():
            raise Rejected(f"{run} holds no runs")
        _replace(self.baseline, text)
        return {**describe(self.baseline), "baseline": True, "copied_from": run}

    def load_run(self, name: str) -> list[dict] | None:
        """The trajectories in one run file, or None if there's no such file."""
        if not RUN_NAME.fullmatch(name):
            return None
        for folder in self.run_dirs:
            path = folder / name
            if path.is_file():
                return read_runs(path)
        return None

    def find(self, run: str, trajectory_id: str) -> dict | None:
        """One trajectory, by the run file it is in and its id."""
        for record in self.load_run(run) or []:
            if record.get("trajectory_id") == trajectory_id:
                return record
        return None

    def available(self) -> bool:
        return any(folder.is_dir() for folder in self.run_dirs)

    # Labels

    def read_labels(self) -> list[dict]:
        """Every label ever given here, in the order given."""
        return labeling.read(self.labels)

    def tally(self) -> dict:
        """How the labelled runs came out, counting each trajectory's latest label."""
        return labeling.tally(labeling.current(self.read_labels()))

    def add_label(
        self, *, run: str, trajectory_id: str, verdict: str, categories: list, rejected: list | None = None, note: str = ""
    ) -> dict:
        """Record one person's reading of one trajectory, and return it as
        saved. A later label for the same trajectory supersedes an earlier one;
        nothing is rewritten."""
        if verdict not in labeling.VERDICTS:
            raise Rejected(f"verdict must be one of {', '.join(labeling.VERDICTS)}")
        if not isinstance(categories, list) or not all(isinstance(name, str) for name in categories):
            raise Rejected("categories must be a list of names")
        if unknown := [name for name in categories if name not in labeling.CATEGORIES]:
            raise Rejected(f"no such failure mode: {', '.join(unknown)}")
        chosen = list(dict.fromkeys(categories))
        struck = list(dict.fromkeys(rejected or []))
        if not all(isinstance(name, str) and name in labeling.CATEGORIES for name in struck):
            raise Rejected("rejected must be a list of failure modes")
        if clash := [name for name in struck if name in chosen]:
            raise Rejected(f"{', '.join(clash)} cannot be both given and rejected")
        if verdict == "bad" and not chosen:
            raise Rejected("A bad run needs at least one failure mode; 'other' is one.")
        if not isinstance(note, str):
            raise Rejected("note must be text")
        record = self.find(run, trajectory_id)
        if record is None:
            raise Rejected(f"no trajectory {trajectory_id} in {run}")
        label = labeling.Label(
            trajectory_id=trajectory_id,
            task_id=record["task_id"],
            verdict=verdict,
            categories=chosen,
            rejected=struck,
            note=note.strip(),
            sample=record.get("sample", 1),
            model=record.get("model", ""),
            forecasts=(record.get("forecasts") or {}).get("name", ""),
            run=run,
        )
        labeling.append(self.labels, label)
        return asdict(label)

    # The traffic log

    def traffic_for(self, record: dict, step_index: int) -> dict:
        """What the traffic log holds for one tool result.

        `match` says how the row was found: "exact" by the id the trajectory
        recorded, "guess" by caller, time and arguments, or "none", with
        `reason` saying why in each case.
        """
        steps = record.get("steps") or []
        if not 0 <= step_index < len(steps) or steps[step_index]["type"] != "tool_result":
            raise Rejected(f"step {step_index} is not a tool result")
        step = steps[step_index]

        if self.traffic is None:
            return _no_row("These runs have no traffic log: eval runs are made with it switched off.")
        if not self.traffic.is_file():
            return _no_row(f"No traffic log at {self.traffic}. Pull a snapshot with scripts/pull_logs.py.")
        try:
            conn = sqlite3.connect(f"file:{self.traffic}?mode=ro", uri=True)
        except sqlite3.Error as exc:
            return _no_row(f"The traffic log at {self.traffic} could not be opened ({exc}).")
        conn.row_factory = sqlite3.Row
        try:
            if step.get("traffic_call_id") is not None:
                return self._linked(conn, record, step["traffic_call_id"])
            if "traffic_call_id" in step:
                return _no_row(
                    "This call wrote no traffic row: either the traffic log was off, or the call was "
                    "refused before it reached the tool."
                )
            return self._guessed(conn, record, step_index)
        except sqlite3.Error as exc:
            return _no_row(f"The traffic log could not be read ({exc}).")
        finally:
            conn.close()

    def _linked(self, conn: sqlite3.Connection, record: dict, call_id: int) -> dict:
        found = _call(conn, call_id)
        if found is None:
            return _no_row(
                f"The trajectory names traffic row {call_id}, which is not in this snapshot. "
                "The snapshot may be older than the exchange; pull a newer one."
            )
        session = record.get("task", {}).get("session")
        if session and found["call"]["session_id"] not in (None, session):
            return _no_row(
                f"The trajectory names traffic row {call_id}, but in this snapshot that row belongs to "
                "another session. The snapshot is probably from a different server."
            )
        return {"match": "exact", "reason": "The row this call recorded.", **found}

    def _guessed(self, conn: sqlite3.Connection, record: dict, step_index: int) -> dict:
        asked = _arguments(record, step_index)
        try:
            started = datetime.fromisoformat(record["started_at"])
        except (KeyError, TypeError, ValueError):
            return _no_row("This exchange has no start time, so there is nothing to match a row by.")
        ended = started + timedelta(milliseconds=record.get("duration_ms") or 600_000)
        sql = "SELECT id, request_json FROM get_wind_forecast_calls WHERE ts BETWEEN ? AND ?"
        params = [_stamp(started - GUESS_SLACK), _stamp(ended + GUESS_SLACK)]
        chat = record.get("task", {}).get("source") == "chat"
        if chat:
            sql += " AND client_name = ?"
            params.append(CHAT_CLIENT)
        fits = [
            row["id"]
            for row in _rows(conn, sql + " ORDER BY ts, id", *params)
            if _same_request(json.loads(row["request_json"]), asked)
        ]
        # Several calls in one exchange can ask the same thing; they are told
        # apart by order.
        earlier = sum(
            1
            for index, step in enumerate(record["steps"][:step_index])
            if step["type"] == "tool_result" and _same_request_args(_arguments(record, index), asked)
        )
        how = "client name, time and arguments" if chat else "time and arguments"
        if earlier >= len(fits):
            return _no_row(
                f"No traffic row matches this call by {how}. It was made before calls recorded their row, "
                "so there is no link to follow either."
            )
        return {
            "match": "guess",
            "reason": f"A best guess, matched by {how}: this call was made before calls recorded "
            f"their row. {len(fits)} row(s) fit this exchange.",
            **_call(conn, fits[earlier]),
        }


def _same_request_args(one: dict, other: dict) -> bool:
    return _same_request({"spots": one.get("spots"), "hours": one.get("hours", 6), "near": one.get("near")}, other)


def _no_row(reason: str) -> dict:
    return {"match": "none", "reason": reason, "call": None, "spots": [], "external_calls": []}


def _call(conn: sqlite3.Connection, call_id: int) -> dict | None:
    """One call row, its spots, and the outbound calls it made."""
    rows = _rows(
        conn,
        "SELECT id, ts, duration_ms, client_name, session_id, exception, schema_version, request_json"
        " FROM get_wind_forecast_calls WHERE id = ?",
        call_id,
    )
    if not rows:
        return None
    [call] = rows
    call["request"] = json.loads(call.pop("request_json"))
    return {
        "call": call,
        "spots": _rows(conn, "SELECT * FROM get_wind_forecast_spots WHERE call_id = ? ORDER BY position", call_id),
        "external_calls": _rows(conn, "SELECT * FROM external_api_calls WHERE call_id = ? ORDER BY ts, id", call_id),
    }


# --- Tasks -------------------------------------------------------------------


def read_tasks(path: pathlib.Path = TASKS) -> list[dict]:
    """The task set, in file order. Raises tasks.BadTasks if the file is wrong."""
    return [task.as_dict() for task in tasking.load_tasks(path)]


def _task_line(fields: dict) -> tuple[str, dict]:
    """A task as its line of tasks.jsonl, checked by the same rules that read it."""
    if not isinstance(fields, dict):
        raise Rejected("a task is an object")
    if unknown := fields.keys() - set(TASK_FIELDS):
        raise Rejected(f"unknown field {', '.join(sorted(unknown))}")
    cleaned = {}
    for name in TASK_FIELDS:
        value = fields.get(name)
        if isinstance(value, str):
            value = value.strip()
        if name in ("user_context", "expect") and not value:
            continue
        if value is not None:
            cleaned[name] = value
    line = json.dumps(cleaned, ensure_ascii=False)
    try:
        task = tasking.parse_task(line)
    except ValueError as exc:
        raise Rejected(str(exc)) from None
    return line, task.as_dict()


def save_task(fields: dict, *, replacing: str | None = None, path: pathlib.Path = TASKS) -> dict:
    """Add a task, or replace the one called `replacing`, and return it.

    Every other line is written back exactly as it was and in the same order,
    so the change to the file is the one line. The file is replaced in one
    step, never left half-written.
    """
    line, task = _task_line(fields)
    lines = path.read_text().splitlines() if path.exists() else []
    ids = [json.loads(existing).get("id") if existing.strip() else None for existing in lines]
    if replacing is None:
        if task["id"] in ids:
            raise Rejected(f"there is already a task called {task['id']!r}")
        lines.append(line)
    else:
        if replacing not in ids:
            raise Rejected(f"no task called {replacing!r}")
        if task["id"] != replacing:
            # Labels and saved runs name a task by its id.
            raise Rejected("a task's id cannot be changed; add a new task instead")
        lines[ids.index(replacing)] = line
    _replace(path, "\n".join(lines) + "\n")
    return task


def _replace(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w") as sink:
            sink.write(text)
        os.replace(temporary, path)
    except BaseException:
        pathlib.Path(temporary).unlink(missing_ok=True)
        raise


# --- Promotions ----------------------------------------------------------------


def read_promotions(path: pathlib.Path) -> list[dict] | None:
    """Which chat exchanges became which tasks, or None when that record is
    not on this machine: it is private, and the task set is readable without it."""
    if not path.is_file():
        return None
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def add_promotion(path: pathlib.Path, *, trajectory_id: str, task_id: str) -> dict:
    promotion = {"trajectory_id": trajectory_id, "task_id": task_id, "promoted_at": now()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as sink:
        sink.write(json.dumps(promotion, ensure_ascii=False) + "\n")
    return promotion


# --- The whole of it -----------------------------------------------------------


@dataclass(frozen=True)
class Store:
    eval: Source
    chat: Source
    tasks: pathlib.Path
    promotions: pathlib.Path

    def source(self, name: str) -> Source | None:
        return {"eval": self.eval, "chat": self.chat}.get(name)

    @property
    def sources(self) -> list[Source]:
        return [self.eval, self.chat]


def open_store(
    *,
    data: pathlib.Path | None = None,
    runs: list[pathlib.Path] | None = None,
    labels: pathlib.Path | None = None,
    tasks: pathlib.Path | None = None,
) -> Store:
    """The store as it is by default, with any part of it pointed elsewhere."""
    data = (data or data_folder()).expanduser()
    latest = data / "latest"
    eval_runs = tuple(runs or (RUNS, GRADED))
    return Store(
        # The baseline is kept in the last of the folders, which by default is
        # graded/: the one that is not thrown away.
        eval=Source("eval", eval_runs, labels or LABELS, baseline=eval_runs[-1] / BASELINE),
        chat=Source("chat", (latest,), data / "chat-labels.jsonl", latest / "traffic.db"),
        tasks=tasks or TASKS,
        promotions=data / "promotions.jsonl",
    )
