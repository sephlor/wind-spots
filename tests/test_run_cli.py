"""Which forecasts a run grades against."""

import pathlib

import pytest

import evals.agent.run as run


@pytest.fixture
def fixtures(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "FIXTURES", tmp_path)
    return tmp_path


def recording(fixtures, name, mtime):
    path = fixtures / f"{name}.json"
    path.write_text("{}")
    import os

    os.utime(path, (mtime, mtime))
    return path


def test_every_recording_is_graded_against_by_default(fixtures):
    """One day's weather asks only the questions that day happens to ask."""
    morning = recording(fixtures, "2026-05-17-bay-morning", 2_000_000)
    afternoon = recording(fixtures, "2026-07-26-bay-afternoon", 1_000_000)

    # Oldest first, by name: a recording is named for the day it holds.
    assert run.forecasts_to_use(None, live=False) == [morning, afternoon]


def test_a_named_recording_is_the_only_one_used(fixtures):
    named = recording(fixtures, "bay-morning", 1_000_000)
    recording(fixtures, "bay-afternoon", 2_000_000)

    assert run.forecasts_to_use(named, live=False) == [named]


def test_live_means_no_recording(fixtures):
    recording(fixtures, "bay-afternoon", 2_000_000)

    assert run.forecasts_to_use(None, live=True) == []


def test_asking_for_both_live_and_a_recording_is_refused(fixtures):
    named = recording(fixtures, "bay-morning", 1_000_000)

    with pytest.raises(SystemExit, match="not both"):
        run.forecasts_to_use(named, live=True)


def test_a_recording_that_is_not_there_says_so(fixtures):
    with pytest.raises(SystemExit, match="No recording at"):
        run.forecasts_to_use(fixtures / "nope.json", live=False)


def test_with_nothing_recorded_a_run_stops_and_says_how_to_record_one(fixtures):
    with pytest.raises(SystemExit, match="Record one"):
        run.forecasts_to_use(None, live=False)


def test_the_shipped_fixtures_directory_is_where_recordings_are_looked_for():
    assert run.FIXTURES == pathlib.Path(run.HERE) / "fixtures"


def test_tasks_are_chosen_by_id_and_kept_in_file_order(tmp_path):
    import json

    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(json.dumps({"id": name, "prompt": "p", "notes": "n"}) + "\n" for name in ("a", "b", "c")))

    assert [task.id for task in run.select(path, None)] == ["a", "b", "c"]
    assert [task.id for task in run.select(path, ["c", "a"])] == ["a", "c"]
    with pytest.raises(SystemExit, match="No task in .* is called nope"):
        run.select(path, ["a", "nope"])

