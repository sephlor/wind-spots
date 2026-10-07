import json

from evals.agent.show import read_runs, summary, transcript
from evals.agent.trajectory import StopReason, Trajectory


def record(task_id="t1", category="exact", stop=StopReason.FINAL_ANSWER, result=None):
    trajectory = Trajectory(task_id=task_id, task={"id": task_id, "category": category}, model="fake", system_prompt="sys")
    trajectory.add_user("is crissy on?")
    trajectory.add_model(None, [{"id": "call_0", "name": "get_wind_forecast", "args": {"spots": ["Crissy Field"]}}], {"input_tokens": 100, "output_tokens": 10})
    trajectory.add_tool_result("call_0", "get_wind_forecast", False, result or {"forecasts": []}, 5)
    trajectory.add_model("18 knots.", [], {"input_tokens": 200, "output_tokens": 20})
    trajectory.stop_reason = stop
    trajectory.duration_ms = 1500
    return trajectory.to_dict()


def test_a_second_sample_is_numbered_in_its_transcript():
    numbered = record()
    numbered["sample"] = 2

    assert transcript(numbered).splitlines()[0].startswith("=== t1  #2  [exact]")
    assert transcript(record()).splitlines()[0].startswith("=== t1  [exact]")


def test_a_transcript_shows_each_step_in_order():
    lines = transcript(record()).splitlines()

    assert lines == [
        "=== t1  [exact]  (fake)",
        "USER   is crissy on?",
        'CALL   get_wind_forecast({"spots": ["Crissy Field"]})',
        'RESULT {"forecasts": []}  [5 ms]',
        "MODEL  18 knots.",
        "--- final_answer, 1 tool call(s), 300 in / 30 out tokens, 1500 ms",
    ]


def test_long_results_are_cut_unless_full():
    long = record(result={"text": "x" * 1000})

    assert len(transcript(long).splitlines()[3]) < 500
    assert "x" * 1000 in transcript(long, full=True)


def test_the_summary_has_a_row_per_run_and_totals():
    text = summary([record("a"), record("b", "alias", StopReason.ERROR)])
    lines = text.splitlines()

    assert lines[0].split() == [
        "task", "sample", "weather", "category", "stop", "calls", "in", "out", "sec"
    ]
    assert lines[1].split() == ["a", "1", "live", "exact", "final_answer", "1", "300", "30", "1.5"]
    assert lines[2].split() == ["b", "1", "live", "alias", "error", "1", "300", "30", "1.5"]
    assert lines[3] == "2 runs: 1 error, 1 final_answer; 600 in / 60 out tokens"


def test_read_runs_reads_what_the_runner_writes(tmp_path):
    saved = record()
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(saved) + "\n\n")

    assert read_runs(path) == [saved]


def test_a_run_that_waited_says_so():
    waited = record()
    waited["steps"][1]["attempts"] = 2
    waited["steps"][1]["waited_ms"] = 21000
    waited["waiting"] = {"model_ms": 25000, "waited_ms": 21000, "retries": 1}

    assert "1 retry/retries, 21s waiting" in transcript(waited)
    assert "retry" not in transcript(record())


def test_a_replayed_run_says_which_recording_it_saw():
    replayed = record()
    replayed["forecasts"] = {"name": "bay-afternoon", "recorded_at": "2026-10-07T22:00:00Z", "spots": 30}

    assert "replay:bay-afternoon" in transcript(replayed).splitlines()[0]
    assert "replay:" not in transcript(record()).splitlines()[0]


def test_the_summary_names_the_recording_each_run_saw():
    from evals.agent.show import short_recording

    replayed = record()
    replayed["forecasts"] = {"name": "2026-05-17-bay-strong-afternoon"}

    assert short_recording(replayed) == "bay-strong-afternoon"
    assert short_recording(record()) == "live"
    assert "bay-strong-afternoon" in summary([replayed])
