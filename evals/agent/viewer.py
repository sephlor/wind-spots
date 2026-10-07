"""A web page for reading saved runs.

    .venv/bin/python -m evals.agent.viewer              # opens http://127.0.0.1:8765
    .venv/bin/python -m evals.agent.viewer --port 9000
    .venv/bin/python -m evals.agent.viewer --port 0     # any free port
    .venv/bin/python -m evals.agent.viewer --no-browser # print the address only
    .venv/bin/python -m evals.agent.viewer --runs ~/chat-logs   # some other folder of run files

Pick a run file, filter the table by category, verdict, stop reason or task,
and click a row to read that trajectory: each turn in order, with tool calls
and their results, what each model call cost in time and retries, the
recording it was graded against, and any label a person gave it. Press L on
one row and R on another, from the same file or two different ones, then
Compare to read them side by side. Like `show`, it reads the saved JSON only,
so it works on any run file, and on the chat page's log, which is written in
the same shape.

It reads runs/ and graded/ unless --runs names other folders, and the labels
beside them unless --labels names another file.

Standard library only. It listens on localhost unless --host says otherwise,
and has no login of its own: anything that puts it on a network has to put
something in front of it. The page asks for everything by relative address, so
it works unchanged behind a proxy that serves it under a prefix. Routes:

    GET /                 the page
    GET /runs             each run file, newest first, with what's in it
    GET /runs/<name>      every trajectory in that file, as a JSON array
    GET /labels           every label, and what the verdicts and categories mean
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

from evals.agent import labels as labeling
from evals.agent.show import RUNS, read_runs

PAGE = pathlib.Path(__file__).with_name("viewer.html")

# Run files a label points at are moved here, so they are read alongside runs/.
GRADED = RUNS.with_name("graded")
LABELS = pathlib.Path(__file__).with_name("labels.jsonl")

# Run files are named for the UTC time they started. Only bare names like that
# are served, so a request can't reach outside the runs directory.
RUN_NAME = re.compile(r"[\w.-]+\.jsonl")


def _folders(runs: pathlib.Path | list[pathlib.Path]) -> list[pathlib.Path]:
    return [runs] if isinstance(runs, pathlib.Path) else list(runs)


def _run_files(runs: pathlib.Path | list[pathlib.Path]) -> dict[str, pathlib.Path]:
    """Run files by name. A name found in two folders is the first folder's."""
    found: dict[str, pathlib.Path] = {}
    for folder in _folders(runs):
        for path in folder.glob("*.jsonl"):
            found.setdefault(path.name, path)
    return found


def list_runs(runs: pathlib.Path | list[pathlib.Path]) -> list[dict]:
    """Every run file, newest first, with enough about it to tell it apart."""
    files = _run_files(runs)
    return [describe(files[name]) for name in sorted(files, reverse=True)]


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
        "folder": path.parent.name,
        "recordings": sorted(
            {record["forecasts"]["name"] for record in records if (record.get("forecasts") or {}).get("name")}
        ),
        "retries": sum((record.get("waiting") or {}).get("retries", 0) for record in records),
    }


def load_run(runs: pathlib.Path | list[pathlib.Path], name: str) -> list[dict] | None:
    """The trajectories in one run file, or None if there's no such file."""
    if not RUN_NAME.fullmatch(name):
        return None
    for folder in _folders(runs):
        path = folder / name
        if path.is_file():
            return read_runs(path)
    return None


def load_labels(path: pathlib.Path | None) -> dict:
    """Every label, with what the verdicts and categories mean, so the page
    can explain a label without keeping its own copy of the list."""
    return {
        "labels": labeling.read(path) if path else [],
        "verdicts": labeling.VERDICTS,
        "categories": labeling.CATEGORIES,
    }


def handler_for(
    runs: pathlib.Path | list[pathlib.Path], labels: pathlib.Path | None = None
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = self.path.split("?")[0]
            if route == "/":
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", PAGE.read_bytes())
            elif route == "/runs":
                self._json(list_runs(runs))
            elif route == "/labels":
                self._json(load_labels(labels))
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on. Anything but the default puts the runs on a network "
        "with no login in front of them",
    )
    parser.add_argument("--port", type=int, default=8765, help="0 picks any free port")
    parser.add_argument(
        "--runs",
        type=pathlib.Path,
        nargs="+",
        default=[RUNS, GRADED],
        help="one or more directories of run files (default: runs/ and graded/)",
    )
    parser.add_argument("--labels", type=pathlib.Path, default=LABELS, help="labels file (JSONL)")
    parser.add_argument("--no-browser", action="store_true", help="don't open the page in a browser")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()

    try:
        server = ThreadingHTTPServer((args.host, args.port), handler_for(args.runs, args.labels))
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        sys.exit(f"Port {args.port} is already in use. Pick another with --port, or --port 0 for any free one.")
    url = f"http://{args.host}:{server.server_address[1]}"
    print(f"Reading runs from {', '.join(str(folder) for folder in args.runs)}")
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
