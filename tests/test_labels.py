"""Labels: what a judgement holds, how it is kept, and how they add up."""

import json

import pytest

from evals.agent.labels import CATEGORIES, HUMAN_ONLY, Label, append, current, read, tally


def test_labels_are_appended_and_read_back(tmp_path):
    path = tmp_path / "labels.jsonl"
    append(path, Label(trajectory_id="a", task_id="t", verdict="good"))
    append(path, Label(trajectory_id="b", task_id="t", verdict="bad", categories=["no_answer"]))

    labels = read(path)

    assert [label["trajectory_id"] for label in labels] == ["a", "b"]
    assert labels[1]["categories"] == ["no_answer"]
    assert json.loads(path.read_text().splitlines()[0])["verdict"] == "good"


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


def test_the_latest_label_for_a_trajectory_is_the_one_that_stands():
    labels = [
        {"trajectory_id": "a", "verdict": "bad"},
        {"trajectory_id": "b", "verdict": "good"},
        {"trajectory_id": "a", "verdict": "good"},
    ]

    assert current(labels) == [{"trajectory_id": "a", "verdict": "good"}, {"trajectory_id": "b", "verdict": "good"}]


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

