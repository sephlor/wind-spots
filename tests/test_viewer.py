"""The viewer's server: what it serves, and who it will serve it to."""

import json

import pytest
from starlette.testclient import TestClient

from evals.agent.labels import CATEGORIES, VERDICTS
from evals.agent.store import open_store
from evals.agent.viewer import STATIC, create_app, parse_args


def label(trajectory_id, verdict="good", categories=()):
    return {"trajectory_id": trajectory_id, "task_id": "a", "verdict": verdict, "categories": list(categories), "note": ""}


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
        labels=folders / "labels.jsonl",
        tasks=folders / "tasks.jsonl",
    )


@pytest.fixture
def http(store):
    return TestClient(create_app(store), base_url="http://127.0.0.1")


def test_the_page_and_its_files_are_served(http):
    page = http.get("/")

    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "<title>Agent runs</title>" in page.text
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
    (folders / "data" / "chat-labels.jsonl").write_text(json.dumps(label("chat-1")) + "\n")
    (folders / "labels.jsonl").write_text(json.dumps(label("eval-1")) + "\n")

    assert [run["name"] for run in http.get("/api/chat/runs").json()] == ["chat.jsonl"]
    assert "chat.jsonl" not in [run["name"] for run in http.get("/api/eval/runs").json()]
    assert [each["trajectory_id"] for each in http.get("/api/chat/labels").json()["labels"]] == ["chat-1"]
    assert [each["trajectory_id"] for each in http.get("/api/eval/labels").json()["labels"]] == ["eval-1"]


def test_sources_say_where_they_read_from_and_whether_it_is_there(http, folders):
    [evals, chat] = http.get("/api/sources").json()

    assert (evals["name"], evals["available"]) == ("eval", True)
    assert evals["folders"] == [str(folders / "runs"), str(folders / "graded")]
    assert (chat["name"], chat["traffic"]) == ("chat", str(folders / "data" / "latest" / "traffic.db"))


def test_labels_come_with_their_tally_and_what_the_words_mean(http, folders):
    lines = [label("one", "bad", ["no_tool"]), label("two", "good", ["bad_arguments"]), label("one", "good")]
    (folders / "labels.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))

    body = http.get("/api/eval/labels").json()

    assert body["labels"] == lines
    assert (body["verdicts"], body["categories"]) == (VERDICTS, CATEGORIES)
    # "one" was read twice; its later label is the one that counts.
    assert body["tally"] == {
        "labeled": 2, "verdicts": {"good": 2}, "categories": {"bad_arguments": 1}, "harmless": {"bad_arguments": 1},
    }


def test_no_labels_file_is_no_labels(http):
    assert http.get("/api/eval/labels").json()["labels"] == []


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
    # What was found is a reading of the run: the file is left as the run wrote it.
    assert json.loads(path.read_text()) == record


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
    assert (args.port, args.data, args.runs, args.labels, args.tasks, args.no_browser) == (8765, None, None, None, None, False)

    args = parse_args(["--port", "0", "--runs", str(tmp_path), "--data", str(tmp_path), "--no-browser"])
    assert (args.port, args.runs, args.data, args.no_browser) == (0, [tmp_path], tmp_path, True)


def test_there_is_no_way_to_listen_on_another_address():
    with pytest.raises(SystemExit):
        parse_args(["--host", "0.0.0.0"])
