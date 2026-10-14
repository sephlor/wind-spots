"""Pulling the server's logs: what is asked of the server, and what is kept."""

import json
import sqlite3

import pytest

from scripts.pull_logs import PullFailed, parse_args, pull, remote_commands


def traffic_db(tmp_path, calls):
    """The bytes of a traffic log holding this many tool calls."""
    path = tmp_path / f"source-{calls}.db"
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE get_wind_forecast_calls (ts TEXT)")
    conn.executemany("INSERT INTO get_wind_forecast_calls VALUES (?)", [("t",)] * calls)
    conn.commit()
    conn.close()
    return path.read_bytes()


def chat_log(exchanges):
    return "".join(json.dumps({"task_id": f"s{n}"}) + "\n" for n in range(exchanges)).encode()


def server(chat, traffic):
    """A stand-in for ssh: answers each remote command with the bytes given,
    or raises when given an exception."""

    def fetch(command):
        answer = chat if "chat.jsonl" in command else traffic
        if isinstance(answer, Exception):
            raise answer
        return answer

    return fetch


def test_both_files_are_asked_for_inside_the_servers_container():
    commands = remote_commands("wind-spots")

    assert commands["chat.jsonl"] == "cd wind-spots && docker compose exec -T mcp cat /var/lib/wind/chat.jsonl"
    assert commands["traffic.db"].startswith("cd wind-spots && docker compose exec -T mcp python -c '")
    # The database is copied by SQLite's backup, never as a file that may be mid-write.
    assert ".backup(" in commands["traffic.db"] and "cat /var/lib/wind/traffic.db" not in commands["traffic.db"]


def test_a_pull_writes_a_dated_snapshot_and_points_latest_at_it(tmp_path):
    dest = tmp_path / "wind-data"

    report = pull(server(chat_log(3), traffic_db(tmp_path, 5)), dest, "wind-spots", "2026-10-08")

    assert report == ["chat.jsonl: 3 exchange(s)", "traffic.db: 5 tool call(s)"]
    assert (dest / "2026-10-08" / "chat.jsonl").read_bytes() == chat_log(3)
    assert (dest / "latest").resolve() == (dest / "2026-10-08").resolve()
    assert sorted(path.name for path in (dest / "latest").iterdir()) == ["chat.jsonl", "traffic.db"]


def test_a_later_pull_says_what_was_added_and_keeps_the_earlier_snapshot(tmp_path):
    dest = tmp_path / "wind-data"
    pull(server(chat_log(3), traffic_db(tmp_path, 5)), dest, "wind-spots", "2026-10-08")

    report = pull(server(chat_log(7), traffic_db(tmp_path, 9)), dest, "wind-spots", "2026-10-09")

    assert report == [
        "chat.jsonl: 7 exchange(s) (+4 since 2026-10-08)",
        "traffic.db: 9 tool call(s) (+4 since 2026-10-08)",
    ]
    assert (dest / "2026-10-08" / "chat.jsonl").read_bytes() == chat_log(3)
    assert (dest / "latest").resolve() == (dest / "2026-10-09").resolve()


def test_a_log_that_got_shorter_is_called_out(tmp_path):
    dest = tmp_path / "wind-data"
    pull(server(chat_log(7), traffic_db(tmp_path, 9)), dest, "wind-spots", "2026-10-08")

    report = pull(server(chat_log(1), traffic_db(tmp_path, 9)), dest, "wind-spots", "2026-10-09")

    assert "FEWER than 2026-10-08" in report[0]
    assert "FEWER" not in report[1]


def test_a_file_that_fails_leaves_latest_where_it_was(tmp_path):
    dest = tmp_path / "wind-data"
    pull(server(chat_log(3), traffic_db(tmp_path, 5)), dest, "wind-spots", "2026-10-08")

    with pytest.raises(PullFailed, match="traffic.db: no such container"):
        pull(server(chat_log(4), PullFailed("no such container")), dest, "wind-spots", "2026-10-09")

    assert (dest / "latest").resolve() == (dest / "2026-10-08").resolve()
    # What did arrive is kept, and nothing half-written is left beside it.
    assert [path.name for path in (dest / "2026-10-09").iterdir()] == ["chat.jsonl"]


@pytest.mark.parametrize(
    "chat, traffic, problem",
    [
        (b'{"task_id": "a"}\n{not json\n', None, "chat.jsonl: line 2 is not JSON"),
        (None, b"this is not a database at all", "traffic.db: not a readable database"),
    ],
)
def test_a_damaged_file_is_refused_rather_than_kept(tmp_path, chat, traffic, problem):
    dest = tmp_path / "wind-data"
    fetch = server(chat if chat is not None else chat_log(1), traffic if traffic is not None else traffic_db(tmp_path, 1))

    with pytest.raises(PullFailed, match=problem):
        pull(fetch, dest, "wind-spots", "2026-10-08")

    assert not (dest / "latest").exists()


def test_the_server_has_to_be_named(monkeypatch, tmp_path):
    monkeypatch.delenv("WIND_VPS", raising=False)
    with pytest.raises(SystemExit):
        parse_args([])

    monkeypatch.setenv("WIND_VPS", "wind")
    args = parse_args(["--dest", str(tmp_path)])

    assert (args.host, args.dir, args.dest) == ("wind", "wind-spots", tmp_path)
