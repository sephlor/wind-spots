import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from evals.agent.labels import CATEGORIES, VERDICTS
from evals.agent.viewer import GRADED, LABELS, PAGE, handler_for, list_runs, load_labels, load_run, parse_args
from evals.agent.show import RUNS


@pytest.fixture
def runs(tmp_path):
    (tmp_path / "20260101T000000Z.jsonl").write_text(json.dumps({"task_id": "a"}) + "\n")
    (tmp_path / "20260102T000000Z.jsonl").write_text(json.dumps({"task_id": "b"}) + "\n\n")
    (tmp_path / "notes.txt").write_text("not a run")
    return tmp_path


@pytest.fixture
def base_url(runs):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(runs))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def get(url):
    with urllib.request.urlopen(url) as reply:
        return reply.status, reply.headers["Content-Type"], reply.read()


def test_run_files_are_listed_newest_first(runs):
    assert [run["name"] for run in list_runs(runs)] == ["20260102T000000Z.jsonl", "20260101T000000Z.jsonl"]


def test_a_listed_run_says_when_it_ran_on_what_and_how_much(tmp_path):
    def line(task_id, sample, started_at, stop="final_answer", model="flash"):
        return json.dumps({"task_id": task_id, "sample": sample, "model": model,
                           "started_at": started_at, "stop_reason": stop}) + "\n"

    (tmp_path / "run.jsonl").write_text(
        line("a", 1, "2026-09-24T18:00:00+00:00")
        + line("b", 1, "2026-09-24T18:05:00+00:00", stop="error")
        + line("a", 2, "2026-09-24T18:10:00+00:00", model="lite")
    )

    assert list_runs(tmp_path) == [{
        "name": "run.jsonl",
        "started_at": "2026-09-24T18:00:00+00:00",
        "last_started_at": "2026-09-24T18:10:00+00:00",
        "runs": 3, "tasks": 2, "samples": 2,
        "models": ["flash", "lite"],
        "stops": {"final_answer": 2, "error": 1},
        "folder": tmp_path.name,
        "recordings": [],
        "retries": 0,
    }]


def test_a_listed_run_says_what_it_replayed_and_how_often_it_retried(tmp_path):
    def line(recording, retries):
        return json.dumps({"task_id": "a", "forecasts": recording and {"name": recording},
                           "waiting": {"model_ms": 900, "waited_ms": 4000 * retries, "retries": retries}}) + "\n"

    (tmp_path / "run.jsonl").write_text(
        line("2026-07-26-bay-windy-afternoon", 2) + line("2026-05-17-bay-strong-afternoon", 1) + line(None, 0)
    )

    [run] = list_runs(tmp_path)

    assert run["recordings"] == ["2026-05-17-bay-strong-afternoon", "2026-07-26-bay-windy-afternoon"]
    assert run["retries"] == 3


def test_run_files_from_several_folders_are_listed_together(tmp_path):
    runs, graded = tmp_path / "runs", tmp_path / "graded"
    runs.mkdir()
    graded.mkdir()
    (runs / "20260103T000000Z.jsonl").write_text(json.dumps({"task_id": "new"}) + "\n")
    (graded / "20260102T000000Z.jsonl").write_text(json.dumps({"task_id": "kept"}) + "\n")
    (runs / "20260101T000000Z.jsonl").write_text(json.dumps({"task_id": "old"}) + "\n")

    listed = list_runs([runs, graded])

    assert [(run["folder"], run["name"]) for run in listed] == [
        ("runs", "20260103T000000Z.jsonl"),
        ("graded", "20260102T000000Z.jsonl"),
        ("runs", "20260101T000000Z.jsonl"),
    ]
    assert load_run([runs, graded], "20260102T000000Z.jsonl") == [{"task_id": "kept"}]
    assert load_run([runs, graded], "missing.jsonl") is None


def test_a_file_that_isnt_json_is_listed_as_unreadable(tmp_path):
    (tmp_path / "broken.jsonl").write_text("{not json\n")

    [run] = list_runs(tmp_path)

    assert run["name"] == "broken.jsonl" and run["unreadable"]


def test_a_run_file_loads_as_its_records(runs):
    assert load_run(runs, "20260102T000000Z.jsonl") == [{"task_id": "b"}]


@pytest.mark.parametrize("name", ["missing.jsonl", "notes.txt", "../secret.jsonl", "..%2Fsecret.jsonl", ""])
def test_only_run_files_in_the_directory_load(runs, name):
    (runs.parent / "secret.jsonl").write_text(json.dumps({"task_id": "secret"}) + "\n")

    assert load_run(runs, name) is None


def test_the_server_serves_the_page_the_list_and_a_run(base_url):
    status, content_type, body = get(base_url + "/")
    assert status == 200 and content_type.startswith("text/html") and b"<title>Agent runs</title>" in body

    listed = json.loads(get(base_url + "/runs")[2])
    assert [run["name"] for run in listed] == ["20260102T000000Z.jsonl", "20260101T000000Z.jsonl"]
    assert json.loads(get(base_url + "/runs/20260101T000000Z.jsonl")[2]) == [{"task_id": "a"}]


def test_labels_come_with_what_their_verdicts_and_categories_mean(tmp_path):
    label = {"trajectory_id": "abc", "task_id": "a", "verdict": "bad", "categories": ["no_tool"], "note": "guessed"}
    path = tmp_path / "labels.jsonl"
    path.write_text(json.dumps(label) + "\n")

    assert load_labels(path) == {"labels": [label], "verdicts": VERDICTS, "categories": CATEGORIES}


def test_no_labels_file_is_no_labels(tmp_path):
    assert load_labels(tmp_path / "labels.jsonl")["labels"] == []
    assert load_labels(None)["labels"] == []


def test_the_server_serves_labels(runs, tmp_path):
    label = {"trajectory_id": "abc", "task_id": "a", "verdict": "good", "categories": [], "note": ""}
    path = tmp_path / "kept-labels.jsonl"
    path.write_text(json.dumps(label) + "\n")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(runs, path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        body = json.loads(get(f"http://127.0.0.1:{server.server_address[1]}/labels")[2])
    finally:
        server.shutdown()
        server.server_close()

    assert body["labels"] == [label]
    assert body["categories"] == CATEGORIES


def test_the_page_asks_for_everything_by_relative_address():
    """Behind a proxy the page is served under a prefix the viewer never
    hears about, so an address starting at the root would miss it."""
    page = PAGE.read_text()

    assert 'getJSON("runs")' in page and 'getJSON("labels")' in page
    assert 'getJSON("/' not in page and "fetch('/" not in page and 'fetch("/' not in page


def test_it_listens_on_localhost_and_reads_runs_and_graded_unless_told_otherwise():
    args = parse_args([])

    assert args.host == "127.0.0.1"
    assert args.runs == [RUNS, GRADED]
    assert args.labels == LABELS


def test_the_address_and_the_folders_can_be_named(tmp_path):
    args = parse_args(["--host", "0.0.0.0", "--port", "8002", "--runs", str(tmp_path), "--no-browser"])

    assert (args.host, args.port, args.runs, args.no_browser) == ("0.0.0.0", 8002, [tmp_path], True)


def test_an_unknown_run_is_a_404(base_url):
    with pytest.raises(urllib.error.HTTPError) as caught:
        get(base_url + "/runs/nope.jsonl")

    assert caught.value.code == 404
