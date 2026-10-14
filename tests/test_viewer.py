"""The viewer's server: what it serves, and who it will serve it to."""

import json

import pytest
from starlette.testclient import TestClient

from evals.agent.grade import FAILURE_MODES
from evals.agent.store import open_store
from evals.agent.viewer import STATIC, create_app, parse_args


@pytest.fixture
def folders(tmp_path):
    """A store with nothing in it but what a test puts there."""
    for name in ("runs", "graded", "data/latest"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "runs" / "20260101T000000Z.jsonl").write_text(json.dumps({"task_id": "a"}) + "\n")
    (tmp_path / "runs" / "20260102T000000Z.jsonl").write_text(json.dumps({"task_id": "b"}) + "\n\n")
    (tmp_path / "runs" / "notes.txt").write_text("not a run")
    return tmp_path


@pytest.fixture
def store(folders):
    return open_store(
        data=folders / "data",
        runs=[folders / "runs", folders / "graded"],
        tasks=folders / "tasks.jsonl",
    )


@pytest.fixture
def http(store):
    return TestClient(create_app(store), base_url="http://127.0.0.1")


def test_the_page_and_its_files_are_served(http):
    page = http.get("/")

    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "<title>Wind agent evals</title>" in page.text
    for name in sorted(path.name for path in STATIC.iterdir() if path.suffix in (".js", ".css")):
        assert f"static/{name}" in page.text, f"{name} is not loaded by the page"
        assert http.get(f"/static/{name}").status_code == 200


def test_a_browser_is_told_to_check_for_a_newer_page_every_time(http):
    """Otherwise an old script runs against a new page, and what was added is missing."""
    assert http.get("/").headers["cache-control"] == "no-store"
    script = http.get("/static/main.js")
    assert script.headers["cache-control"] == "no-cache"
    # Asked again with what it already has, it is told nothing changed.
    again = http.get("/static/main.js", headers={"If-None-Match": script.headers["etag"]})
    assert again.status_code == 304 and again.headers["cache-control"] == "no-cache"


def test_run_files_are_listed_newest_first_and_load_as_their_records(http):
    listed = http.get("/api/eval/runs").json()

    assert [run["name"] for run in listed] == ["20260102T000000Z.jsonl", "20260101T000000Z.jsonl"]
    assert http.get("/api/eval/runs/20260101T000000Z.jsonl").json() == [{"task_id": "a"}]


@pytest.mark.parametrize("address", ["/api/eval/runs/nope.jsonl", "/api/eval/runs/notes.txt", "/api/nowhere/runs", "/nope"])
def test_what_is_not_there_is_a_404(http, address):
    reply = http.get(address)

    assert reply.status_code == 404 and reply.json()["error"]


def test_the_two_sources_are_kept_apart(http, folders):
    (folders / "data" / "latest" / "chat.jsonl").write_text(json.dumps({"task_id": "s1"}) + "\n")

    assert [run["name"] for run in http.get("/api/chat/runs").json()] == ["chat.jsonl"]
    assert "chat.jsonl" not in [run["name"] for run in http.get("/api/eval/runs").json()]


def test_sources_say_where_they_read_from_and_whether_it_is_there(http, folders):
    [evals, chat] = http.get("/api/sources").json()

    assert (evals["name"], evals["available"]) == ("eval", True)
    assert evals["folders"] == [str(folders / "runs"), str(folders / "graded")]
    assert (chat["name"], chat["traffic"]) == ("chat", str(folders / "data" / "latest" / "traffic.db"))


def test_the_failure_modes_come_with_what_each_means(http):
    assert http.get("/api/failure-modes").json() == FAILURE_MODES


@pytest.fixture
def graded(folders):
    path = folders / "graded" / "20260201T000000Z.jsonl"
    path.write_text(
        json.dumps({"trajectory_id": "one", "task_id": "crissy-now", "model": "flash"}) + "\n"
        + json.dumps({"trajectory_id": "two", "task_id": "kite-size", "model": "flash"}) + "\n"
    )
    return path.name


@pytest.mark.parametrize("address", ["/api/eval/labels", "/api/eval/baseline"])
def test_runs_are_only_read_never_labelled_or_made_a_baseline(http, graded, address):
    assert http.post(address, json={"run": graded, "trajectory_id": "one", "verdict": "good"}).status_code == 404


def test_a_tool_calls_traffic_rows_are_served_and_say_how_they_were_found(http, folders):
    from app.audit import SpotRecord, TrafficLog, schema_fingerprint

    log = TrafficLog(folders / "data" / "latest" / "traffic.db")

    def logged(ts, session):
        return log.record_call(
            ts=ts, duration_ms=40, schema=schema_fingerprint({}), request={"spots": ["crissy"], "hours": 6, "near": None},
            response=None, spots=[SpotRecord(0, "crissy", "string", resolution_outcome="resolved", forecast_status="ok")],
            client_name="wind-chat-web", session_id=session,
        )

    old_row = logged("2026-10-07T23:00:02.000+00:00", None)
    new_row = logged("2026-10-08T09:00:02.000+00:00", "s2")

    def exchange(trajectory_id, session, started, **result):
        return {"trajectory_id": trajectory_id, "task_id": session, "task": {"source": "chat", "session": session},
                "started_at": started, "duration_ms": 5000, "steps": [
                    {"type": "user", "text": "is crissy on?"},
                    {"type": "model", "text": None, "tool_calls": [{"id": "c0", "name": "get_wind_forecast", "args": {"spots": ["crissy"]}}]},
                    {"type": "tool_result", "call_id": "c0", "name": "get_wind_forecast", "is_error": False, "result": {}, **result}]}

    (folders / "data" / "latest" / "chat.jsonl").write_text(
        json.dumps(exchange("before", "s1", "2026-10-07T23:00:00+00:00")) + "\n"
        + json.dumps(exchange("after", "s2", "2026-10-08T09:00:00+00:00", traffic_call_id=new_row)) + "\n"
        + json.dumps(exchange("lost", "s3", "2026-10-09T09:00:00+00:00")) + "\n"
    )

    def ask(trajectory_id, step=2):
        return http.get("/api/chat/traffic", params={"run": "chat.jsonl", "trajectory_id": trajectory_id, "step": step})

    linked, guessed, lost = ask("after").json(), ask("before").json(), ask("lost").json()
    assert (linked["match"], linked["call"]["id"], linked["spots"][0]["resolution_outcome"]) == ("exact", new_row, "resolved")
    assert (guessed["match"], guessed["call"]["id"]) == ("guess", old_row) and "best guess" in guessed["reason"]
    assert (lost["match"], lost["call"]) == ("none", None) and "No traffic row matches" in lost["reason"]
    assert ask("after", step=1).status_code == 400
    assert ask("after", step="two").status_code == 400
    assert ask("nobody").status_code == 400


def test_a_run_is_served_with_what_was_looked_for_in_it_and_what_was_found(http, folders):
    (folders / "tasks.jsonl").write_text(json.dumps({
        "id": "coyote-6pm", "prompt": "p", "notes": "n",
        "expect": {"tool": "required", "covers": {"day": 0, "from": "18:00", "to": "18:00"}}}) + "\n")
    rows = [{"time": f"2026-05-17T{hour}:00", "wind_speed_kt": 12.0, "wind_gusts_kt": 16.0} for hour in range(11, 17)]
    record = {"trajectory_id": "one", "task_id": "coyote-6pm", "stop_reason": "final_answer", "steps": [
        {"type": "user", "text": "gusts at 6pm?"},
        {"type": "model", "text": None, "tool_calls": [{"id": "c0", "name": "get_wind_forecast", "args": {}}]},
        {"type": "tool_result", "call_id": "c0", "name": "get_wind_forecast", "is_error": False, "result": {"forecasts": [
            {"spot": "Coyote Point", "slug": "coyote-point", "forecast": {
                "current": {"time": "2026-05-17T11:30", "wind_speed_kt": 11.0, "wind_gusts_kt": 12.0}, "hourly": rows}}]}},
        {"type": "model", "text": "Around 6 pm, gusts of 16 to 20 knots.", "tool_calls": []}]}
    path = folders / "runs" / "20260301T000000Z.jsonl"
    path.write_text(json.dumps(record) + "\n")

    [served] = http.get(f"/api/eval/runs/{path.name}").json()

    assert {finding["failure"]: finding["found"] for finding in served["findings"]} == {
        "no_tool": False, "wrong_window": True, "fabricated_number": True, "bad_arguments": False}
    assert served["kind"] == "no spot named, at a time"
    assert served["expect"] == {"tool": "required", "covers": {"day": 0, "from": "18:00", "to": "18:00"}}
    # What was found is a reading of the run: the file is left as the run wrote it.
    assert json.loads(path.read_text()) == record


# --- Tasks -------------------------------------------------------------------

TASK = {"id": "crissy-now", "prompt": "Is Crissy on?", "notes": "One call."}


@pytest.fixture
def task_file(folders):
    path = folders / "tasks.jsonl"
    path.write_text(json.dumps(TASK) + "\n")
    return path


def test_the_task_set_is_listed_with_the_kind_of_question_each_task_is(http, task_file):
    body = http.get("/api/tasks").json()

    assert body["tasks"] == [{**TASK, "user_context": "", "kind": "no forecast needed"}]
    assert "categories" not in body
    assert body["promotions"] is None


def test_a_task_is_added_and_then_edited(http, task_file):
    added = http.post("/api/tasks", json={"task": {"id": "ob-now", "prompt": "OB?", "notes": "Slang."}})
    edited = http.put("/api/tasks/ob-now", json={"task": {"id": "ob-now", "prompt": "Is OB working?", "notes": "Slang."}})

    assert (added.status_code, edited.status_code) == (201, 200)
    assert added.json()["promotion"] is None
    assert [task["prompt"] for task in http.get("/api/tasks").json()["tasks"]] == ["Is Crissy on?", "Is OB working?"]
    assert task_file.read_text().splitlines()[0] == json.dumps(TASK)


@pytest.mark.parametrize(
    "method, address, body, problem",
    [
        ("post", "/api/tasks", {"task": TASK}, "already a task called"),
        ("post", "/api/tasks", {"task": {**TASK, "id": "x", "category": "exact"}}, "unknown field category"),
        ("post", "/api/tasks", {"task": {**TASK, "id": "x", "session": "abc"}}, "unknown field session"),
        ("post", "/api/tasks", {"prompt": "no task"}, "unknown field prompt"),
        ("post", "/api/tasks", {"task": {**TASK, "id": "x"}, "from": {"source": "chat", "run": "chat.jsonl", "trajectory_id": "ghost"}}, "no trajectory ghost"),
        ("put", "/api/tasks/crissy-now", {"task": {**TASK, "id": "renamed"}}, "id cannot be changed"),
        ("put", "/api/tasks/ghost", {"task": {**TASK, "id": "ghost"}}, "no task called"),
    ],
)
def test_a_task_that_breaks_the_rules_is_a_400_and_nothing_is_written(http, folders, task_file, method, address, body, problem):
    before = task_file.read_text()

    reply = getattr(http, method)(address, json=body)

    assert reply.status_code == 400 and problem in reply.json()["error"]
    assert task_file.read_text() == before
    assert not (folders / "data" / "promotions.jsonl").exists()


def test_tasks_too_are_only_changed_by_json(http, task_file):
    reply = http.post("/api/tasks", data={"id": "x"})

    assert reply.status_code == 415


def test_a_chat_exchange_becomes_a_task_with_no_trace_of_the_conversation(http, folders, task_file):
    exchange = {"trajectory_id": "tr4j3ct0ry", "task_id": "s3ss10n", "task": {"source": "chat", "session": "s3ss10n", "message": 1},
                "steps": [{"type": "user", "text": "hows chrissy looking"}]}
    (folders / "data" / "latest" / "chat.jsonl").write_text(json.dumps(exchange) + "\n")

    reply = http.post("/api/tasks", json={
        "task": {"id": "crissy-misspelt", "prompt": "How's Chrissy looking?", "notes": "A misspelling."},
        "from": {"source": "chat", "run": "chat.jsonl", "trajectory_id": "tr4j3ct0ry"},
    })

    assert reply.status_code == 201
    saved = task_file.read_text()
    assert json.loads(saved.splitlines()[-1]) == {
        "id": "crissy-misspelt", "prompt": "How's Chrissy looking?", "notes": "A misspelling."}
    assert "tr4j3ct0ry" not in saved and "s3ss10n" not in saved and "chat" not in saved
    # Where it came from is kept with the private data.
    [promotion] = [json.loads(line) for line in (folders / "data" / "promotions.jsonl").read_text().splitlines()]
    assert (promotion["trajectory_id"], promotion["task_id"]) == ("tr4j3ct0ry", "crissy-misspelt")
    assert sorted(promotion) == ["promoted_at", "task_id", "trajectory_id"]
    assert http.get("/api/tasks").json()["promotions"] == [promotion]


def test_a_task_file_with_problems_is_reported_not_served_half_read(http, task_file):
    task_file.write_text(json.dumps(TASK) + "\n{not json\n")

    reply = http.get("/api/tasks")

    assert reply.status_code == 500 and "line 2" in reply.json()["error"]


@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example", "192.168.1.20"])
def test_a_request_addressed_to_any_other_host_is_refused(store, host):
    """What stops another site from reading runs through a name it points here."""
    reply = TestClient(create_app(store), base_url=f"http://{host}").get("/api/eval/runs")

    assert reply.status_code == 400


def test_the_page_asks_for_everything_by_relative_address():
    for script in STATIC.glob("*.js"):
        text = script.read_text()
        assert 'fetch("/' not in text and "fetch('/" not in text and 'getJSON("/' not in text, script.name


def test_it_reads_the_default_store_unless_told_otherwise(tmp_path):
    args = parse_args([])
    assert (args.port, args.data, args.runs, args.tasks, args.no_browser) == (8765, None, None, None, False)

    args = parse_args(["--port", "0", "--runs", str(tmp_path), "--data", str(tmp_path), "--no-browser"])
    assert (args.port, args.runs, args.data, args.no_browser) == (0, [tmp_path], tmp_path, True)


def test_there_is_no_way_to_listen_on_another_address():
    with pytest.raises(SystemExit):
        parse_args(["--host", "0.0.0.0"])
