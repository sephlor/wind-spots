"""Copy the server's logs to this machine, one dated snapshot per pull.

    .venv/bin/python scripts/pull_logs.py --host <ssh host>
    WIND_VPS=<ssh host> .venv/bin/python scripts/pull_logs.py
    .venv/bin/python scripts/pull_logs.py --host <ssh host> --dest ~/somewhere-else

The server answers people and writes down what happened; reading it is done
here. Each pull takes the two files that cannot be regenerated:

    chat.jsonl    every exchange on the chat page, one trajectory per line
    traffic.db    the traffic log

and writes them to <dest>/<today>/, then points <dest>/latest at that folder.
The run viewer reads the chat log from there as it is:

    .venv/bin/python -m evals.agent.viewer --runs ~/wind-data/latest

The snapshots are also the only backup either file has.

The chat log is append-only, so it is copied as it stands. The traffic log is
a database that may be mid-write, so it is not copied as a file: SQLite's own
backup makes a consistent copy inside the container, and that copy is what
comes back. Both are checked before they replace anything, and `latest` moves
only when both arrived whole.

Nothing here needs more than ssh to the server and Docker on it. The
destination is outside the repo on purpose: these are real people's questions.
"""

import argparse
import json
import os
import pathlib
import shlex
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from datetime import date

CHAT_LOG = "/var/lib/wind/chat.jsonl"
TRAFFIC_LOG = "/var/lib/wind/traffic.db"

# Run inside the server's container. Writes a consistent copy of the traffic
# log to stdout, whatever the server is doing to the original at the time.
SNAPSHOT = f"""
import os, sqlite3, sys, tempfile
source = sqlite3.connect("file:{TRAFFIC_LOG}?mode=ro", uri=True)
handle, path = tempfile.mkstemp(suffix=".db")
os.close(handle)
copy = sqlite3.connect(path)
source.backup(copy)
copy.close()
source.close()
with open(path, "rb") as snapshot:
    sys.stdout.buffer.write(snapshot.read())
os.remove(path)
"""

Fetch = Callable[[str], bytes]


class PullFailed(Exception):
    """One file could not be fetched, or arrived damaged."""


def remote_commands(directory: str) -> dict[str, str]:
    """What to run on the server for each file, as one shell line apiece."""
    inside = f"cd {shlex.quote(directory)} && docker compose exec -T mcp "
    return {
        "chat.jsonl": inside + f"cat {CHAT_LOG}",
        "traffic.db": inside + f"python -c {shlex.quote(SNAPSHOT)}",
    }


def over_ssh(host: str) -> Fetch:
    def fetch(command: str) -> bytes:
        done = subprocess.run(["ssh", host, command], capture_output=True)
        if done.returncode != 0:
            raise PullFailed(done.stderr.decode(errors="replace").strip() or f"exit {done.returncode}")
        return done.stdout

    return fetch


def check_chat(data: bytes) -> int:
    """How many exchanges the chat log holds, or PullFailed if a line isn't one."""
    count = 0
    for number, line in enumerate(data.decode().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            json.loads(line)
        except ValueError as exc:
            raise PullFailed(f"line {number} is not JSON ({exc})") from None
        count += 1
    return count


def check_traffic(path: pathlib.Path) -> int:
    """How many tool calls the traffic log holds, or PullFailed if it is damaged."""
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            [(verdict,)] = conn.execute("PRAGMA integrity_check").fetchall()
            if verdict != "ok":
                raise PullFailed(f"integrity check says {verdict}")
            tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "get_wind_forecast_calls" not in tables:
                return 0
            return conn.execute("SELECT count(*) FROM get_wind_forecast_calls").fetchone()[0]
        finally:
            conn.close()
    except (sqlite3.DatabaseError, ValueError) as exc:
        raise PullFailed(f"not a readable database ({exc})") from None


def previous_snapshot(dest: pathlib.Path, today: str) -> pathlib.Path | None:
    """The most recent dated folder before today's, if there is one."""
    earlier = sorted(
        folder for folder in dest.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]")
        if folder.is_dir() and folder.name < today
    )
    return earlier[-1] if earlier else None


def pull(fetch: Fetch, dest: pathlib.Path, directory: str, today: str) -> list[str]:
    """Fetch both files into dest/today. Returns what to tell the person; raises
    PullFailed, naming every file that failed, if either did."""
    folder = dest / today
    folder.mkdir(parents=True, exist_ok=True)
    before = previous_snapshot(dest, today)
    report: list[str] = []
    failures: list[str] = []

    for name, command in remote_commands(directory).items():
        incoming = folder / f".{name}.incoming"
        try:
            data = fetch(command)
            incoming.write_bytes(data)
            if name == "chat.jsonl":
                count, unit = check_chat(data), "exchange(s)"
                earlier = check_chat((before / name).read_bytes()) if before and (before / name).exists() else None
            else:
                count, unit = check_traffic(incoming), "tool call(s)"
                earlier = check_traffic(before / name) if before and (before / name).exists() else None
        except PullFailed as exc:
            incoming.unlink(missing_ok=True)
            failures.append(f"{name}: {exc}")
            continue
        incoming.replace(folder / name)
        line = f"{name}: {count} {unit}"
        if earlier is not None:
            line += f" ({count - earlier:+d} since {before.name})"
            if count < earlier:
                # A log only grows. Fewer rows than last time means the
                # server's copy was replaced or lost, and the older snapshot
                # is now the only record of what is missing.
                line += f"  <-- FEWER than {before.name}; keep that snapshot"
        report.append(line)

    if failures:
        raise PullFailed("\n".join(failures))

    latest = dest / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(today, target_is_directory=True)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--host", default=os.environ.get("WIND_VPS"), help="ssh host of the server (or set WIND_VPS)"
    )
    parser.add_argument(
        "--dir",
        default=os.environ.get("WIND_VPS_DIR", "wind-spots"),
        help="the checkout on the server, where compose.yaml is (default: wind-spots, or WIND_VPS_DIR)",
    )
    parser.add_argument(
        "--dest",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("WIND_DATA", "~/wind-data")),
        help="where snapshots are kept (default: ~/wind-data, or WIND_DATA)",
    )
    args = parser.parse_args(argv)
    if not args.host:
        parser.error("name the server with --host or WIND_VPS")
    args.dest = args.dest.expanduser()
    return args


def main() -> None:
    args = parse_args()
    today = date.today().isoformat()
    try:
        report = pull(over_ssh(args.host), args.dest, args.dir, today)
    except PullFailed as exc:
        sys.exit(f"Pull from {args.host} failed; {args.dest / 'latest'} was left where it was.\n{exc}")
    print(f"{args.dest / today}")
    for line in report:
        print(f"  {line}")
    print(f"Read the chat log:  .venv/bin/python -m evals.agent.viewer --runs {args.dest / 'latest'}")


if __name__ == "__main__":
    main()
