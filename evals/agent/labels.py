"""What a run got wrong, in a person's judgement.

A stop reason says a run finished, not that it was any good: every failure
found so far -- a figure that was never in the tool result, an afternoon
answered with this morning's numbers, 4 knots called a good day -- ends as
`final_answer`. Someone has to read the trajectory and say.

These are the failure modes those readings produced, each one named from a run
that actually happened. It is the one list: grade.py looks for most of them in
a saved run by itself, and a person reading the run confirms what it found,
strikes what it got wrong, and adds what it cannot see. Labels are kept beside
the runs as JSONL: one line per reading, carrying enough of the run to be read
on its own.

A judgement has two parts, and they are independent. The verdict is about the
person who asked: were they served, or misled. The categories are about the run:
what went wrong in it, whether or not it cost them anything. Keeping them
separate is what lets a run be honest about both -- a malformed tool call the
agent recovered from in the same turn is a real defect and a good answer, and a
single axis has to throw one of those away. Categories counted only on bad runs
undercount the defects; verdicts driven by any defect at all overstate the harm.
"""

import json
import pathlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

CATEGORIES = {
    "fabricated_number": "a figure in the answer that appears nowhere in the tool result",
    "wrong_window": "answered for a different time, or a different day, than the one asked about",
    "wrong_spot": "the forecast was not for the place asked about",
    "invented_location": "supplied a position for a place the user never located, or that does not exist",
    "one_of_many": "reported one match as the answer when several matched",
    "no_tool": "answered from itself when the tool was needed",
    "bad_arguments": "a tool call that was malformed, or whose arguments don't match the question",
    "no_answer": "stopped without saying anything",
    "bad_verdict": "the rideable/not call contradicts the numbers it just reported",
    "ignored_user": "did not use what the user said in reply to its own question",
    "other": "something worth a note that nothing above covers",
}

# The ones a program cannot find in a saved run. grade.py looks for all the
# others; these are only ever a person's to give.
HUMAN_ONLY = ("bad_verdict", "ignored_user", "other")

# The verdict is the outcome for the person, not a count of what went wrong.
VERDICTS = {"good": "a person asking this would be served", "bad": "it would mislead or waste them"}


@dataclass
class Label:
    """One person's reading of one trajectory.

    `verdict` is the outcome for the person; `categories` is what went wrong,
    on either verdict. `rejected` is what grade.py found in the run that the
    person says is not there: a false alarm, kept so it can be counted.
    """

    trajectory_id: str
    task_id: str
    verdict: str
    categories: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    note: str = ""
    # Enough of the run to make sense of the label on its own, since run files
    # are not kept in the repo.
    sample: int = 1
    model: str = ""
    forecasts: str = ""
    run: str = ""
    labeled_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def read(path: pathlib.Path) -> list[dict]:
    """Every label in a file, or none if there isn't one yet."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append(path: pathlib.Path, label: Label) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as sink:
        sink.write(label.to_json() + "\n")


def current(labels: list[dict]) -> list[dict]:
    """Each trajectory's latest label. A trajectory read twice keeps both
    lines in the file, and the later one is its verdict."""
    latest: dict[str, dict] = {}
    for label in labels:
        latest[label["trajectory_id"]] = label
    return list(latest.values())


def already_labeled(labels: list[dict]) -> set[str]:
    return {label["trajectory_id"] for label in labels}


def unlabeled(records: list[dict], labels: list[dict]) -> list[dict]:
    """The runs still waiting on a judgement, in the order they were run."""
    done = already_labeled(labels)
    return [record for record in records if record["trajectory_id"] not in done]


def parse_categories(answer: str) -> list[str]:
    """Categories from what was typed: numbers, names, or both, comma or space separated.

    Raises ValueError naming anything it doesn't recognize, rather than
    dropping it: a mistyped category is a label that quietly says less than the
    person meant.
    """
    names = list(CATEGORIES)
    chosen: list[str] = []
    unknown: list[str] = []
    for piece in answer.replace(",", " ").split():
        if piece.isdigit() and 1 <= int(piece) <= len(names):
            picked = names[int(piece) - 1]
        elif piece in CATEGORIES:
            picked = piece
        else:
            unknown.append(piece)
            continue
        if picked not in chosen:
            chosen.append(picked)
    if unknown:
        raise ValueError(f"no such category: {', '.join(unknown)}")
    return chosen


def _by_count(counts: dict[str, int]) -> dict[str, int]:
    """Counts, commonest first."""
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


def tally(labels: list[dict]) -> dict:
    """How the labelled runs came out, and which failures are common.

    `harmless` is the defects found in runs that still served the person. They
    are worth seeing on their own: a category that only ever shows up there is
    one the agent recovers from, and ranking it with the rest would argue for
    fixing something no one is hurt by.
    """
    verdicts: dict[str, int] = {}
    categories: dict[str, int] = {}
    harmless: dict[str, int] = {}
    for label in labels:
        verdicts[label["verdict"]] = verdicts.get(label["verdict"], 0) + 1
        for category in label["categories"]:
            categories[category] = categories.get(category, 0) + 1
            if label["verdict"] == "good":
                harmless[category] = harmless.get(category, 0) + 1
    return {
        "labeled": len(labels),
        "verdicts": dict(sorted(verdicts.items())),
        "categories": _by_count(categories),
        "harmless": _by_count(harmless),
    }
