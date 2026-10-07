import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from evals.agent.viewer import handler_for, list_runs, load_run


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
    }]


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


def test_an_unknown_run_is_a_404(base_url):
    with pytest.raises(urllib.error.HTTPError) as caught:
        get(base_url + "/runs/nope.jsonl")

    assert caught.value.code == 404
