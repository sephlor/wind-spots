"""A local web page for reading saved runs.

    .venv/bin/python -m agent_evals.viewer              # opens http://127.0.0.1:8765
    .venv/bin/python -m agent_evals.viewer --port 9000
    .venv/bin/python -m agent_evals.viewer --port 0     # any free port
    .venv/bin/python -m agent_evals.viewer --no-browser # print the address only

Pick a run file, filter the table by category, stop reason or task, and click a
row to read that trajectory: each turn in order, with tool calls and their
results. Press L on one row and R on another, from the same file or two
different ones, then Compare to read them side by side. Like `show`, it reads the saved JSON only, so it works on any run file.

Standard library only, and it listens on localhost only. Routes:

    GET /                 the page
    GET /runs             each run file, newest first, with what's in it
    GET /runs/<name>      every trajectory in that file, as a JSON array
"""

import argparse
import errno
import json
import pathlib
import re
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent_evals.show import RUNS, read_runs

PAGE = pathlib.Path(__file__).with_name("viewer.html")

# Run files are named for the UTC time they started. Only bare names like that
# are served, so a request can't reach outside the runs directory.
RUN_NAME = re.compile(r"[\w.-]+\.jsonl")


def list_runs(runs: pathlib.Path) -> list[dict]:
    """Every run file, newest first, with enough about it to tell it apart."""
    paths = sorted(runs.glob("*.jsonl"), key=lambda path: path.name, reverse=True)
    return [describe(path) for path in paths]


def describe(path: pathlib.Path) -> dict:
    """What a run file holds: when it ran, on which model, how much of it."""
    try:
        records = read_runs(path)
    except ValueError as exc:
        return {"name": path.name, "unreadable": str(exc)}
    stops: dict[str, int] = {}
    for record in records:
        stop = record.get("stop_reason") or "-"
        stops[stop] = stops.get(stop, 0) + 1
    started = [record["started_at"] for record in records if record.get("started_at")]
    return {
        "name": path.name,
        "started_at": min(started, default=None),
        "last_started_at": max(started, default=None),
        "runs": len(records),
        "tasks": len({record.get("task_id") for record in records}),
        "samples": max((record.get("sample", 1) for record in records), default=0),
        "models": sorted({record.get("model") or "-" for record in records}),
        "stops": stops,
    }


def load_run(runs: pathlib.Path, name: str) -> list[dict] | None:
    """The trajectories in one run file, or None if there's no such file."""
    if not RUN_NAME.fullmatch(name):
        return None
    path = runs / name
    if not path.is_file():
        return None
    return read_runs(path)


def handler_for(runs: pathlib.Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = self.path.split("?")[0]
            if route == "/":
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", PAGE.read_bytes())
            elif route == "/runs":
                self._json(list_runs(runs))
            elif route.startswith("/runs/"):
                records = load_run(runs, route.removeprefix("/runs/"))
                if records is None:
                    self._json({"error": "No such run file."}, HTTPStatus.NOT_FOUND)
                else:
                    self._json(records)
            else:
                self._json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

        def _json(self, body, status: HTTPStatus = HTTPStatus.OK) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self._send(status, "application/json", data)

        def _send(self, status: HTTPStatus, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765, help="0 picks any free port")
    parser.add_argument("--runs", type=pathlib.Path, default=RUNS, help="directory of run files")
    parser.add_argument("--no-browser", action="store_true", help="don't open the page in a browser")
    args = parser.parse_args()

    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(args.runs))
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        sys.exit(f"Port {args.port} is already in use. Pick another with --port, or --port 0 for any free one.")
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Reading runs from {args.runs}")
    print(f"{url}  (Ctrl-C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
