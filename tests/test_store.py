"""The data layer: runs, labels, the traffic log behind a call, tasks, promotions."""

import json
import pathlib

import pytest

from app.audit import ExternalCallRecord, SpotRecord, TrafficLog, schema_fingerprint
from evals.agent import store as storing
from evals.agent.store import Rejected, Source, add_promotion, open_store, read_promotions, read_tasks, save_task


def write_runs(path, *records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


@pytest.fixture
def source(tmp_path):
    for name in ("runs", "graded"):
        (tmp_path / name).mkdir()
    return Source("eval", (tmp_path / "runs", tmp_path / "graded"), tmp_path / "labels.jsonl")


# --- Runs --------------------------------------------------------------------


def test_a_listed_run_says_when_it_ran_on_what_and_how_much(source, tmp_path):
    def line(task_id, sample, started_at, stop="final_answer", model="flash"):
        return {"task_id": task_id, "sample": sample, "model": model, "started_at": started_at, "stop_reason": stop}

    write_runs(
        tmp_path / "runs" / "run.jsonl",
        line("a", 1, "2026-09-24T18:00:00+00:00"),
        line("b", 1, "2026-09-24T18:05:00+00:00", stop="error"),
        line("a", 2, "2026-09-24T18:10:00+00:00", model="lite"),
    )

    assert source.list_runs() == [{
        "name": "run.jsonl",
        "started_at": "2026-09-24T18:00:00+00:00",
        "last_started_at": "2026-09-24T18:10:00+00:00",
        "runs": 3, "tasks": 2, "samples": 2,
        "models": ["flash", "lite"],
        "stops": {"final_answer": 2, "error": 1},
        "folder": "runs",
        "recordings": [],
        "retries": 0,
        "baseline": False,
    }]


def test_a_listed_run_says_what_it_replayed_and_how_often_it_retried(source, tmp_path):
    def line(recording, retries):
        return {"task_id": "a", "forecasts": recording and {"name": recording},
                "waiting": {"model_ms": 900, "waited_ms": 4000 * retries, "retries": retries}}

    write_runs(
        tmp_path / "runs" / "run.jsonl",
        line("2026-07-26-bay-windy-afternoon", 2), line("2026-05-17-bay-strong-afternoon", 1), line(None, 0),
    )

    [run] = source.list_runs()

    assert run["recordings"] == ["2026-05-17-bay-strong-afternoon", "2026-07-26-bay-windy-afternoon"]
    assert run["retries"] == 3


def test_run_files_from_both_folders_are_listed_together_newest_first(source, tmp_path):
    write_runs(tmp_path / "runs" / "20260103T000000Z.jsonl", {"task_id": "new"})
    write_runs(tmp_path / "graded" / "20260102T000000Z.jsonl", {"task_id": "kept"})
    write_runs(tmp_path / "runs" / "20260101T000000Z.jsonl", {"task_id": "old"})

    assert [(run["folder"], run["name"]) for run in source.list_runs()] == [
        ("runs", "20260103T000000Z.jsonl"),
        ("graded", "20260102T000000Z.jsonl"),
        ("runs", "20260101T000000Z.jsonl"),
    ]
    assert source.load_run("20260102T000000Z.jsonl") == [{"task_id": "kept"}]


def test_a_file_that_isnt_json_is_listed_as_unreadable(source, tmp_path):
    (tmp_path / "runs" / "broken.jsonl").write_text("{not json\n")

    [run] = source.list_runs()

    assert run["name"] == "broken.jsonl" and run["unreadable"]


@pytest.mark.parametrize("name", ["missing.jsonl", "notes.txt", "../secret.jsonl", "..%2Fsecret.jsonl", ""])
def test_only_run_files_in_a_sources_folders_load(source, tmp_path, name):
    (tmp_path / "runs" / "notes.txt").write_text("not a run")
    write_runs(tmp_path / "secret.jsonl", {"task_id": "secret"})

    assert source.load_run(name) is None


def test_the_runner_writes_what_the_store_reads(tmp_path):
    from evals.agent.trajectory import Trajectory

    path = storing.new_run_path(tmp_path / "runs")
    saved = storing.append_run(path, Trajectory(task_id="a", task={"id": "a"}, model="m", system_prompt="s"))

    assert path.parent == tmp_path / "runs" and storing.RUN_NAME.fullmatch(path.name)
    assert storing.read_runs(path) == [saved]


# --- The baseline --------------------------------------------------------------


@pytest.fixture
def with_baseline(tmp_path):
    for name in ("runs", "graded"):
        (tmp_path / name).mkdir()
    return Source("eval", (tmp_path / "runs", tmp_path / "graded"), tmp_path / "labels.jsonl",
                  baseline=tmp_path / "graded" / "baseline.jsonl")


def test_a_run_made_the_baseline_is_copied_whole_and_listed_as_the_baseline(with_baseline, tmp_path):
    run = tmp_path / "runs" / "20260103T000000Z.jsonl"
    write_runs(run, {"trajectory_id": "one", "task_id": "a"}, {"trajectory_id": "two", "task_id": "b"})

    made = with_baseline.set_baseline(run.name)

    assert (tmp_path / "graded" / "baseline.jsonl").read_text() == run.read_text()
    assert run.exists()
    assert (made["name"], made["runs"], made["baseline"], made["copied_from"]) == ("baseline.jsonl", 2, True, run.name)
    assert {each["name"]: each["baseline"] for each in with_baseline.list_runs()} == {
        "baseline.jsonl": True, "20260103T000000Z.jsonl": False}
    # Its trajectories keep their ids, so a label given to the run still finds them.
    assert with_baseline.find("baseline.jsonl", "two") == {"trajectory_id": "two", "task_id": "b"}


def test_a_new_baseline_replaces_the_old_one(with_baseline, tmp_path):
    write_runs(tmp_path / "runs" / "old.jsonl", {"trajectory_id": "one"})
    write_runs(tmp_path / "runs" / "new.jsonl", {"trajectory_id": "two"})

    with_baseline.set_baseline("old.jsonl")
    with_baseline.set_baseline("new.jsonl")

    assert with_baseline.load_run("baseline.jsonl") == [{"trajectory_id": "two"}]
    assert sorted(path.name for path in (tmp_path / "graded").iterdir()) == ["baseline.jsonl"]


@pytest.mark.parametrize("run, problem", [("missing.jsonl", "no run file"), ("../x.jsonl", "no run file"),
                                          ("baseline.jsonl", "baseline already"), ("empty.jsonl", "holds no runs")])
def test_what_cannot_be_the_baseline_is_refused(with_baseline, tmp_path, run, problem):
    write_runs(tmp_path / "runs" / "kept.jsonl", {"trajectory_id": "one"})
    (tmp_path / "runs" / "empty.jsonl").write_text("\n")
    with_baseline.set_baseline("kept.jsonl")

    with pytest.raises(Rejected, match=problem):
        with_baseline.set_baseline(run)

    assert with_baseline.load_run("baseline.jsonl") == [{"trajectory_id": "one"}]


def test_only_the_eval_source_keeps_a_baseline(tmp_path):
    store = open_store(data=tmp_path, runs=[tmp_path / "runs", tmp_path / "graded"])

    assert store.eval.baseline == tmp_path / "graded" / "baseline.jsonl"
    assert store.chat.baseline is None
    with pytest.raises(Rejected, match="keeps no baseline"):
        store.chat.set_baseline("chat.jsonl")


# --- Labels ------------------------------------------------------------------


@pytest.fixture
def labelled(source, tmp_path):
    write_runs(
        tmp_path / "graded" / "run.jsonl",
        {"trajectory_id": "one", "task_id": "crissy-now", "sample": 2, "model": "flash",
         "forecasts": {"name": "2026-07-26-bay-windy-afternoon"}},
        {"trajectory_id": "two", "task_id": "kite-size"},
    )
    return source


def test_a_label_is_saved_with_enough_of_the_run_to_be_read_on_its_own(labelled):
    saved = labelled.add_label(
        run="run.jsonl", trajectory_id="one", verdict="bad", categories=["no_tool", "wrong_window"], note="  guessed  "
    )

    assert saved == labelled.read_labels()[0]
    assert {key: saved[key] for key in saved if key != "labeled_at"} == {
        "trajectory_id": "one", "task_id": "crissy-now", "verdict": "bad",
        "categories": ["no_tool", "wrong_window"], "rejected": [], "note": "guessed",
        "sample": 2, "model": "flash", "forecasts": "2026-07-26-bay-windy-afternoon", "run": "run.jsonl",
    }


def test_a_good_run_can_carry_a_defect_it_got_away_with(labelled):
    saved = labelled.add_label(run="run.jsonl", trajectory_id="two", verdict="good", categories=["bad_arguments"])

    assert (saved["verdict"], saved["categories"]) == ("good", ["bad_arguments"])
    assert labelled.tally()["harmless"] == {"bad_arguments": 1}


@pytest.mark.parametrize(
    "given, problem",
    [
        ({"verdict": "bad", "categories": []}, "at least one failure mode"),
        ({"verdict": "fine", "categories": []}, "verdict must be one of"),
        ({"verdict": "good", "categories": ["no_tool", "made_up"]}, "no such failure mode: made_up"),
        ({"verdict": "good", "categories": [], "rejected": ["made_up"]}, "rejected must be a list of failure modes"),
        ({"verdict": "good", "categories": ["no_tool"], "rejected": ["no_tool"]}, "cannot be both given and rejected"),
        ({"verdict": "good", "categories": "no_tool"}, "list of names"),
        ({"verdict": "good", "categories": [], "trajectory_id": "nine"}, "no trajectory nine"),
        ({"verdict": "good", "categories": [], "run": "other.jsonl"}, "no trajectory one in other.jsonl"),
    ],
)
def test_a_label_that_makes_no_sense_is_refused_and_nothing_is_written(labelled, given, problem):
    with pytest.raises(Rejected, match=problem):
        labelled.add_label(**{"run": "run.jsonl", "trajectory_id": "one", **given})

    assert labelled.read_labels() == []


def test_a_later_label_supersedes_an_earlier_one_without_rewriting_it(labelled):
    labelled.add_label(run="run.jsonl", trajectory_id="one", verdict="bad", categories=["no_tool"])
    labelled.add_label(run="run.jsonl", trajectory_id="two", verdict="good", categories=[])
    labelled.add_label(run="run.jsonl", trajectory_id="one", verdict="good", categories=[])

    assert [(each["trajectory_id"], each["verdict"]) for each in labelled.read_labels()] == [
        ("one", "bad"), ("two", "good"), ("one", "good"),
    ]
    assert labelled.tally() == {"labeled": 2, "verdicts": {"good": 2}, "categories": {}, "harmless": {}}


# --- The traffic log ---------------------------------------------------------


def log_call(log, ts, spots, *, hours=6, near=None, client="wind-chat-web", session=None):
    return log.record_call(
        ts=ts,
        duration_ms=40,
        schema=schema_fingerprint({"input": {}, "output": {}}),
        request={"spots": spots, "hours": hours, "near": near},
        response=None,
        spots=[SpotRecord(0, str(spots[0]), "string", resolution_outcome="resolved", spot_id="crissy-field",
                          match_type="alias", score=0.93, tier="1", distance_km=2.5, forecast_status="ok")],
        external_calls=[ExternalCallRecord(ts=ts, provider="open-meteo", purpose="forecast", duration_ms=31, status="ok", http_status=200)],
        client_name=client,
        session_id=session,
    )


def exchange(*calls, started="2026-10-07T23:37:51+00:00", session="s1", duration_ms=9000, **task):
    """A chat exchange making these tool calls, each `(args, recorded link or ... for none recorded)`."""
    steps = [{"type": "user", "text": "is crissy on?"}]
    for number, (args, link) in enumerate(calls):
        steps.append({"type": "model", "text": None, "tool_calls": [{"id": f"call_{number}", "name": "get_wind_forecast", "args": args}]})
        result = {"type": "tool_result", "call_id": f"call_{number}", "name": "get_wind_forecast", "is_error": False, "result": {}}
        if link is not ...:
            result["traffic_call_id"] = link
        steps.append(result)
    return {"trajectory_id": "t1", "task_id": session, "task": {"source": "chat", "session": session, **task},
            "started_at": started, "duration_ms": duration_ms, "steps": steps}


@pytest.fixture
def chat(tmp_path):
    (tmp_path / "latest").mkdir()
    return Source("chat", (tmp_path / "latest",), tmp_path / "chat-labels.jsonl", tmp_path / "latest" / "traffic.db")


def test_a_recorded_link_finds_the_row_its_spots_and_its_outbound_calls(chat):
    log = TrafficLog(chat.traffic)
    log_call(log, "2026-10-07T23:37:52.000+00:00", ["somewhere else"], session="s2")
    row = log_call(log, "2026-10-07T23:37:53.000+00:00", ["crissy"], session="s1")

    found = chat.traffic_for(exchange(({"spots": ["crissy"]}, row)), 2)

    assert found["match"] == "exact"
    assert (found["call"]["id"], found["call"]["session_id"], found["call"]["request"]["spots"]) == (row, "s1", ["crissy"])
    [spot] = found["spots"]
    assert (spot["resolution_outcome"], spot["match_type"], spot["score"], spot["tier"], spot["distance_km"], spot["forecast_status"]) == (
        "resolved", "alias", 0.93, "1", 2.5, "ok")
    [outbound] = found["external_calls"]
    assert (outbound["provider"], outbound["purpose"], outbound["status"], outbound["duration_ms"]) == ("open-meteo", "forecast", "ok", 31)


def test_a_link_to_a_row_the_snapshot_lacks_or_another_sessions_row_is_not_followed(chat):
    log = TrafficLog(chat.traffic)
    theirs = log_call(log, "2026-10-07T23:37:53.000+00:00", ["crissy"], session="someone-else")

    missing = chat.traffic_for(exchange(({"spots": ["crissy"]}, 99)), 2)
    wrong = chat.traffic_for(exchange(({"spots": ["crissy"]}, theirs)), 2)

    assert (missing["match"], wrong["match"]) == ("none", "none")
    assert "not in this snapshot" in missing["reason"] and "another session" in wrong["reason"]


def test_a_call_that_recorded_no_row_is_not_guessed_at(chat):
    log = TrafficLog(chat.traffic)
    log_call(log, "2026-10-07T23:37:53.000+00:00", ["crissy"])

    found = chat.traffic_for(exchange(({"spots": ["crissy"]}, None)), 2)

    assert found["match"] == "none" and "wrote no traffic row" in found["reason"]


def test_an_exchange_from_before_links_is_matched_by_client_time_and_arguments(chat):
    log = TrafficLog(chat.traffic)
    log_call(log, "2026-10-07T23:30:00.000+00:00", ["crissy"])                       # too early
    log_call(log, "2026-10-07T23:37:52.000+00:00", ["crissy"], client="claude-ai")   # someone else's client
    log_call(log, "2026-10-07T23:37:53.000+00:00", ["crissy"], hours=24)             # other arguments
    first = log_call(log, "2026-10-07T23:37:54.000+00:00", ["crissy"])
    second = log_call(log, "2026-10-07T23:37:56.000+00:00", ["crissy"])
    near = log_call(log, "2026-10-07T23:37:58.000+00:00", ["ocean beach"], near={"lat": 37.7, "lon": -122.5, "radius_km": None})

    record = exchange(
        ({"spots": ["crissy"]}, ...), ({"spots": ["crissy"]}, ...),
        ({"spots": ["ocean beach"], "near": {"lat": 37.7, "lon": -122.5}}, ...),
    )
    found = [chat.traffic_for(record, step) for step in (2, 4, 6)]

    assert [each["match"] for each in found] == ["guess", "guess", "guess"]
    assert [each["call"]["id"] for each in found] == [first, second, near]
    assert "best guess" in found[0]["reason"]


def test_no_fitting_row_is_said_plainly(chat):
    log = TrafficLog(chat.traffic)
    log_call(log, "2026-10-07T23:37:54.000+00:00", ["somewhere else"])

    found = chat.traffic_for(exchange(({"spots": ["crissy"]}, ...)), 2)

    assert found["match"] == "none" and found["call"] is None
    assert "No traffic row matches" in found["reason"]


def test_a_source_without_a_traffic_log_says_so(source, chat):
    record = exchange(({"spots": ["crissy"]}, None))

    assert "switched off" in source.traffic_for(record, 2)["reason"]
    assert "Pull a snapshot" in chat.traffic_for(record, 2)["reason"]
    with pytest.raises(Rejected, match="not a tool result"):
        chat.traffic_for(record, 1)


# --- Tasks -------------------------------------------------------------------

TASK = {"id": "crissy-now", "prompt": "Is Crissy on?", "notes": "One call."}


@pytest.fixture
def tasks(tmp_path):
    path = tmp_path / "tasks.jsonl"
    lines = [
        json.dumps(TASK),
        # Written by hand, with spacing no program would choose.
        '{"id":"ob-now",   "prompt":"OB?","notes":"Slang."}',
        json.dumps({**TASK, "id": "kite-size", "user_context": "You weigh 80 kg."}),
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_tasks_are_read_in_file_order(tasks):
    assert [task["id"] for task in read_tasks(tasks)] == ["crissy-now", "ob-now", "kite-size"]


def test_a_new_task_is_one_line_added_at_the_end(tasks):
    before = tasks.read_text()

    saved = save_task({"id": "new-one", "prompt": " Crisy feild? ", "notes": "Misspelt.", "user_context": ""}, path=tasks)

    assert saved == {"id": "new-one", "prompt": "Crisy feild?", "notes": "Misspelt.", "user_context": ""}
    assert tasks.read_text() == before + '{"id": "new-one", "prompt": "Crisy feild?", "notes": "Misspelt."}\n'


def test_an_edit_changes_its_own_line_and_no_other(tasks):
    before = tasks.read_text().splitlines()

    save_task({**TASK, "id": "ob-now", "prompt": "Is OB working?"}, replacing="ob-now", path=tasks)

    after = tasks.read_text().splitlines()
    assert (after[0], after[2]) == (before[0], before[2])
    assert json.loads(after[1]) == {"id": "ob-now", "prompt": "Is OB working?", "notes": "One call."}
    assert tasks.read_text().endswith("\n") and len(after) == 3


@pytest.mark.parametrize(
    "fields, replacing, problem",
    [
        ({**TASK}, None, "already a task called 'crissy-now'"),
        ({**TASK, "id": "x", "category": "exact"}, None, "unknown field category"),
        ({**TASK, "id": "x", "prompt": "   "}, None, "missing prompt|prompt must be"),
        ({**TASK, "id": "x", "source": "chat"}, None, "unknown field source"),
        ({**TASK, "id": "renamed"}, "crissy-now", "id cannot be changed"),
        ({**TASK, "id": "ghost"}, "ghost", "no task called 'ghost'"),
    ],
)
def test_a_task_that_breaks_the_rules_is_refused_and_the_file_is_untouched(tasks, fields, replacing, problem):
    before = tasks.read_text()

    with pytest.raises(Rejected, match=problem):
        save_task(fields, replacing=replacing, path=tasks)

    assert tasks.read_text() == before
    assert [path.name for path in tasks.parent.iterdir()] == ["tasks.jsonl"]


def test_a_task_is_saved_with_what_it_expects_and_a_bad_expectation_is_refused(tasks):
    before = tasks.read_text()
    expect = {"tool": "required", "covers": {"day": 1, "from": "08:00", "to": "11:00"}}

    with pytest.raises(Rejected, match="unknown key"):
        save_task({**TASK, "expect": {"sunny": True}}, replacing="crissy-now", path=tasks)
    assert tasks.read_text() == before

    saved = save_task({**TASK, "expect": expect}, replacing="crissy-now", path=tasks)

    assert saved["expect"] == expect
    assert json.loads(tasks.read_text().splitlines()[0]) == {**TASK, "expect": expect}
    # Taking the expectation away again leaves the line as it began.
    save_task({**TASK, "expect": None}, replacing="crissy-now", path=tasks)
    assert tasks.read_text() == before


def test_the_real_task_set_survives_being_written_back(tmp_path):
    """Saving a task must not reformat the lines around it."""
    copy = tmp_path / "tasks.jsonl"
    copy.write_text(storing.TASKS.read_text())
    first = read_tasks(copy)[0]

    save_task({key: value for key, value in first.items() if value}, replacing=first["id"], path=copy)

    assert copy.read_text() == storing.TASKS.read_text()


# --- Promotions ----------------------------------------------------------------


def test_promotions_are_kept_beside_the_private_data_and_absent_until_one_is_made(tmp_path):
    path = tmp_path / "data" / "promotions.jsonl"
    assert read_promotions(path) is None

    made = add_promotion(path, trajectory_id="t1", task_id="crissy-evening")

    assert read_promotions(path) == [made]
    assert sorted(made) == ["promoted_at", "task_id", "trajectory_id"]


# --- Where things are ------------------------------------------------------------


def test_the_chat_source_reads_the_folder_the_pull_script_writes(monkeypatch, tmp_path):
    from scripts import pull_logs

    monkeypatch.delenv("WIND_DATA", raising=False)
    monkeypatch.setenv("WIND_VPS", "wind")
    assert storing.data_folder() == pull_logs.parse_args([]).dest

    monkeypatch.setenv("WIND_DATA", str(tmp_path))
    assert storing.data_folder() == pull_logs.parse_args([]).dest == tmp_path


def test_the_default_store_keeps_chat_out_of_the_repo(tmp_path):
    store = open_store(data=tmp_path)

    assert store.eval.run_dirs == (storing.RUNS, storing.GRADED) and store.eval.labels == storing.LABELS
    assert store.eval.traffic is None
    assert store.chat.run_dirs == (tmp_path / "latest",)
    assert (store.chat.labels, store.chat.traffic) == (tmp_path / "chat-labels.jsonl", tmp_path / "latest" / "traffic.db")
    assert (store.tasks, store.promotions) == (storing.TASKS, tmp_path / "promotions.jsonl")
    repo = pathlib.Path(storing.HERE).parents[1]
    for private in (store.chat.labels, store.promotions, *store.chat.run_dirs):
        assert repo not in private.parents
