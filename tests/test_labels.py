"""Labelling: what a judgement holds, and what the tool does with it."""

import json

import pytest

from evals.agent.label import QuitLabeling, judge
from evals.agent.labels import CATEGORIES, HUMAN_ONLY, Label, append, parse_categories, read, tally, unlabeled


def run_record(trajectory_id="abc123", task_id="crissy-now"):
    return {
        "trajectory_id": trajectory_id,
        "task_id": task_id,
        "task": {"category": "exact"},
        "model": "gemini-3.5-flash-lite",
        "sample": 2,
        "forecasts": {"name": "2026-05-17-bay-strong-afternoon"},
        "run": "20261007T120000Z.jsonl",
        "steps": [
            {"type": "user", "text": "is crissy on?", "simulated": False},
            {"type": "model", "text": "18 knots, go.", "tool_calls": [], "usage": {}},
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "stop_reason": "final_answer",
        "duration_ms": 1200,
        "final_answer": "18 knots, go.",
    }


class Answers:
    """Stands in for a person at the prompt."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []

    def __call__(self, prompt):
        self.asked.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


def test_a_good_run_needs_no_categories():
    label = judge(run_record(), Answers("g", "", "read fine"))

    assert label.verdict == "good"
    assert label.categories == []
    assert label.note == "read fine"


def test_a_good_run_can_carry_a_defect_it_got_away_with():
    """The outcome and the defects are separate questions.

    A malformed call the agent retried in the same turn never reached the
    person, so the verdict is good and the defect is still on the record.
    """
    label = judge(run_record(), Answers("g", "bad_arguments", "lon sent as a list, retried"))

    assert label.verdict == "good"
    assert label.categories == ["bad_arguments"]


def test_a_bad_run_carries_its_categories_and_the_run_it_came_from():
    label = judge(run_record(), Answers("b", "9, fabricated_number", "called 4 kt a good day"))

    assert label.verdict == "bad"
    assert label.categories == ["bad_verdict", "fabricated_number"]
    assert label.note == "called 4 kt a good day"
    assert (label.task_id, label.sample, label.model) == ("crissy-now", 2, "gemini-3.5-flash-lite")
    assert label.forecasts == "2026-05-17-bay-strong-afternoon"
    assert label.run == "20261007T120000Z.jsonl"


def test_a_bad_run_is_asked_again_until_it_has_a_category():
    answers = Answers("b", "", "bad_verdict", "")

    label = judge(run_record(), answers)

    assert label.categories == ["bad_verdict"]


def test_a_category_that_does_not_exist_is_refused_not_dropped():
    answers = Answers("b", "bad_verdict, typo_here", "bad_verdict", "")

    label = judge(run_record(), answers)

    assert label.categories == ["bad_verdict"]


def test_skip_leaves_no_label_and_quit_stops_the_sitting():
    assert judge(run_record(), Answers("s")) is None

    with pytest.raises(QuitLabeling):
        judge(run_record(), Answers("q"))


def test_an_answer_that_is_not_a_verdict_is_asked_again():
    answers = Answers("yes please", "g", "", "")

    assert judge(run_record(), answers).verdict == "good"


def test_parse_categories_takes_numbers_names_or_both():
    names = list(CATEGORIES)

    assert parse_categories("1") == [names[0]]
    assert parse_categories("bad_verdict") == ["bad_verdict"]
    assert parse_categories("2 bad_verdict, 2") == [names[1], "bad_verdict"]
    assert parse_categories("") == []
    with pytest.raises(ValueError, match="no such category: nope"):
        parse_categories("nope")


def test_labels_are_appended_and_read_back(tmp_path):
    path = tmp_path / "labels.jsonl"
    append(path, Label(trajectory_id="a", task_id="t", verdict="good"))
    append(path, Label(trajectory_id="b", task_id="t", verdict="bad", categories=["no_answer"]))

    labels = read(path)

    assert [label["trajectory_id"] for label in labels] == ["a", "b"]
    assert labels[1]["categories"] == ["no_answer"]
    assert json.loads(path.read_text().splitlines()[0])["verdict"] == "good"


def test_a_trajectory_already_labelled_is_not_offered_again():
    records = [run_record("a"), run_record("b"), run_record("c")]
    labels = [{"trajectory_id": "b"}]

    assert [record["trajectory_id"] for record in unlabeled(records, labels)] == ["a", "c"]


def test_the_tally_counts_verdicts_and_ranks_failures():
    labels = [
        {"verdict": "good", "categories": []},
        {"verdict": "good", "categories": ["bad_arguments"]},
        {"verdict": "bad", "categories": ["bad_verdict", "wrong_window"]},
        {"verdict": "bad", "categories": ["bad_verdict"]},
    ]

    assert tally(labels) == {
        "labeled": 4,
        "verdicts": {"bad": 2, "good": 2},
        "categories": {"bad_verdict": 2, "bad_arguments": 1, "wrong_window": 1},
        # counted again on its own, so a defect nobody was hurt by is visible
        # as such rather than ranked alongside the ones that cost something.
        "harmless": {"bad_arguments": 1},
    }


def test_a_label_keeps_what_was_struck_apart_from_what_was_given(tmp_path):
    path = tmp_path / "labels.jsonl"
    append(path, Label(trajectory_id="a", task_id="t", verdict="good", categories=["bad_verdict"], rejected=["wrong_window"]))

    [label] = read(path)

    assert (label["categories"], label["rejected"]) == (["bad_verdict"], ["wrong_window"])


def test_the_failure_modes_are_one_list_and_say_which_take_a_reader():
    assert set(HUMAN_ONLY) < set(CATEGORIES)
    assert "wrong_spot" in CATEGORIES
    # Folded into wrong_spot and wrong_window; no label may still carry them.
    assert not {"name_changed", "day_confusion"} & set(CATEGORIES)
    from pathlib import Path

    kept = read(Path(__file__).resolve().parents[1] / "evals" / "agent" / "labels.jsonl")
    assert len(kept) == 33
    assert all(category in CATEGORIES for label in kept for category in label["categories"])

