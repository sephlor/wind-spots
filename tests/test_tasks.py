import json

import pytest

from evals.agent.run import TASKS
from evals.agent.tasks import BadTasks, Task, load_tasks

GOOD = {"id": "t1", "prompt": "Is Crissy on?", "notes": "one call"}


def write(tmp_path, *lines):
    path = tmp_path / "tasks.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_a_good_file_loads_in_order_and_skips_blank_lines(tmp_path):
    second = {**GOOD, "id": "t2", "user_context": "You are in San Francisco."}
    path = write(tmp_path, json.dumps(GOOD), "", json.dumps(second))

    assert load_tasks(path) == [Task(**GOOD), Task(**second)]


@pytest.mark.parametrize(
    "line, problem",
    [
        ("{not json", "invalid JSON"),
        ("[]", "not a JSON object"),
        (json.dumps({k: v for k, v in GOOD.items() if k != "notes"}), "missing notes"),
        (json.dumps({**GOOD, "gold": "x"}), "unknown field gold"),
        (json.dumps({**GOOD, "prompt": "  "}), "prompt must be a non-empty string"),
        (json.dumps({**GOOD, "category": "exact"}), "unknown field category"),
        (json.dumps({**GOOD, "expect": {"tool": "forbidden"}}), 'expect.tool can only be "required"'),
    ],
)
def test_a_bad_line_is_reported_with_its_number(tmp_path, line, problem):
    path = write(tmp_path, json.dumps(GOOD), line)

    with pytest.raises(BadTasks) as caught:
        load_tasks(path)

    [reported] = caught.value.problems
    assert reported.startswith("line 2: ")
    assert problem in reported


def test_every_bad_line_is_reported_not_just_the_first(tmp_path):
    path = write(tmp_path, "{", json.dumps(GOOD), json.dumps(GOOD))

    with pytest.raises(BadTasks) as caught:
        load_tasks(path)

    assert caught.value.problems == [
        "line 1: invalid JSON (Expecting property name enclosed in double quotes)",
        "line 3: duplicate id 't1' (first on line 2)",
    ]


def test_the_shipped_tasks_file_is_valid():
    tasks = load_tasks(TASKS)

    assert len(tasks) == 22
    assert sum(1 for task in tasks if task.expect) == 20
