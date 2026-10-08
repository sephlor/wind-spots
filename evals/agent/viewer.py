"""A local web page for reading saved runs and the chat log.

    .venv/bin/python -m evals.agent.viewer              # opens http://127.0.0.1:8765
    .venv/bin/python -m evals.agent.viewer --port 9000
    .venv/bin/python -m evals.agent.viewer --port 0     # any free port
    .venv/bin/python -m evals.agent.viewer --no-browser # print the address only
    .venv/bin/python -m evals.agent.viewer --data ~/somewhere-else

Pick a run file, filter the table by kind of question, verdict, stop reason or task,
and click a row to read that trajectory: each turn in order, with tool calls
and their results, what each model call cost in time and retries, the
recording it was graded against, and any label a person gave it. Press L on
one row and R on another, from the same file or two different ones, then
Compare to read them side by side.

It reads what `store.py` keeps: the harness's runs and labels from this
folder, and the chat log from the snapshot folder `scripts/pull_logs.py`
writes (--data, or WIND_DATA, or ~/wind-data). --runs, --labels and --tasks
point the first of those somewhere else, for looking at a copy.

Each tool call in a chat exchange opens onto what the traffic log holds for
it: how each spot resolved, and every outbound request the tool made. The row
is the one the exchange recorded, or for older exchanges a best guess, marked
as one.

The task set is listed, added to and edited here too, by the rules that read
it. A chat exchange can be made into a task: the form opens filled in from
the conversation, to be reworded, and what is saved to the repo is the task
alone. That it came from a conversation is noted in promotions.jsonl, in the
private data folder.

An eval run can be read against the baseline, a run kept as the one to
beat: each task under each recording is paired with its counterpart there, and
what moved between the two is marked -- how it ended, what it asked the tool,
which hours came back, the verdict if both were labelled. Any run can be made
the new baseline.

A run or a chat exchange is labelled where it is read: a verdict, the
failure modes that apply, a note. Labels are appended to the source's own file,
so chat labels stay with the private data and never reach labels.jsonl.

It listens on this machine only and has no login, so it answers only requests
addressed to localhost, and takes changes only as JSON, which a form on
another site cannot send. The page is a few static files with no build step,
and everything it shows comes from the routes under /api/:

    GET  /api/sources                   which sources there are, and where they read from
    GET  /api/<source>/runs             each run file, newest first, with what's in it
    GET  /api/<source>/runs/<name>      every trajectory in that file, as a JSON array, each with the
                                        failure modes grade.py looked for in it and which it found
    GET  /api/<source>/labels           every label, the tally, and what the words mean
    POST /api/<source>/labels           label one trajectory
    POST /api/<source>/baseline         make a run the baseline: {"run": <file>}
    GET  /api/<source>/traffic          the traffic log's rows for one tool call:
                                        ?run=<file>&trajectory_id=<id>&step=<index of the tool result>
    GET  /api/tasks                     the task set, and which tasks began as chat exchanges
    POST /api/tasks                     add a task: {"task": {...}}, with "from" naming a chat exchange if it began as one
    PUT  /api/tasks/<id>                replace a task: {"task": {...}}
"""

import argparse
import errno
import pathlib
import socket
import sys
import webbrowser

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from evals.agent import labels as labeling
from evals.agent import tasks as tasking
from evals.agent.grade import grade, kind
from evals.agent.store import Rejected, Source, Store, add_promotion, open_store, read_promotions, read_tasks, save_task

STATIC = pathlib.Path(__file__).with_name("static")

HOST = "127.0.0.1"

# A page on another site can make a browser send requests here. Requests that
# name any other host are refused, which is what stops a hostile page from
# pointing a name of its own at this address and reading the answers.
LOCAL_HOSTS = ["127.0.0.1", "localhost"]


def labels_of(source: Source) -> dict:
    """Every label, how they add up, and what the verdicts and categories
    mean, so the page can explain a label without its own copy of the list."""
    return {
        "labels": source.read_labels(),
        "tally": source.tally(),
        "verdicts": labeling.VERDICTS,
        "categories": labeling.CATEGORIES,
        "human_only": list(labeling.HUMAN_ONLY),
    }


class FreshStaticFiles(StaticFiles):
    """The page's scripts and stylesheet, checked with the server every time.

    Left to itself a browser keeps a script it has seen for a while without
    asking, so after the viewer changes, an old script goes on running against
    a new page and whatever was added is simply not there. `no-cache` makes
    it ask; an unchanged file still costs nothing but the question.
    """

    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


class NotJSON(Exception):
    """A change arrived as something other than a JSON object."""


async def json_body(request: Request) -> dict:
    """The body of a request that changes something.

    Only JSON is taken. A page on another site can make a browser post a form
    here, but not JSON without asking first, and nothing here answers that
    question with a yes.
    """
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        raise NotJSON
    try:
        body = await request.json()
    except ValueError:
        raise Rejected("The body is not JSON.") from None
    if not isinstance(body, dict):
        raise Rejected("The body is not a JSON object.")
    return body


def create_app(store: Store, *, hosts: list[str] = LOCAL_HOSTS) -> Starlette:
    def source_of(request: Request) -> Source:
        source = store.source(request.path_params["source"])
        if source is None:
            raise Rejected("No such source.")
        return source

    async def page(request: Request) -> Response:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    async def sources(request: Request) -> Response:
        return JSONResponse(
            [
                {
                    "name": source.name,
                    "available": source.available(),
                    "folders": [str(folder) for folder in source.run_dirs],
                    "labels": str(source.labels),
                    "traffic": str(source.traffic) if source.traffic else None,
                }
                for source in store.sources
            ]
        )

    async def runs(request: Request) -> Response:
        return JSONResponse(source_of(request).list_runs())

    def expectations() -> dict:
        """What each task expects, by id, as the task file says now. A run is
        held to today's expectations whenever it was made, which is what lets
        an old run and a new one be compared on the same terms."""
        try:
            return {task["id"]: task.get("expect") for task in read_tasks(store.tasks)} if store.tasks.exists() else {}
        except tasking.BadTasks:
            return {}

    async def run(request: Request) -> Response:
        records = source_of(request).load_run(request.path_params["name"])
        if records is None:
            return JSONResponse({"error": "No such run file."}, status_code=404)
        expect = expectations()
        for record in records:
            # Worked out when asked for, never saved: what was found is a
            # reading of the run, and the run file stays what the run wrote.
            if isinstance(record.get("steps"), list):
                expected = expect.get(record.get("task_id"))
                record["findings"] = grade(record, expected)
                record["kind"] = kind(expected) if record.get("task_id") in expect else None
        return JSONResponse(records)

    async def labels(request: Request) -> Response:
        return JSONResponse(labels_of(source_of(request)))

    async def add_label(request: Request) -> Response:
        source = source_of(request)
        body = await json_body(request)
        if unknown := body.keys() - {"run", "trajectory_id", "verdict", "categories", "rejected", "note"}:
            raise Rejected(f"unknown field {', '.join(sorted(unknown))}")
        if missing := {"run", "trajectory_id", "verdict"} - body.keys():
            raise Rejected(f"missing {', '.join(sorted(missing))}")
        label = source.add_label(
            run=str(body["run"]),
            trajectory_id=str(body["trajectory_id"]),
            verdict=body["verdict"],
            categories=body.get("categories", []),
            rejected=body.get("rejected", []),
            note=body.get("note", ""),
        )
        return JSONResponse({"label": label, "tally": source.tally()}, status_code=201)

    async def set_baseline(request: Request) -> Response:
        source = source_of(request)
        body = await json_body(request)
        if body.keys() != {"run"}:
            raise Rejected("name the run to make the baseline, as {\"run\": ...}")
        return JSONResponse({"baseline": source.set_baseline(str(body["run"]))})

    async def traffic(request: Request) -> Response:
        source = source_of(request)
        asked = request.query_params
        try:
            step = int(asked.get("step", ""))
        except ValueError:
            raise Rejected("step must be the index of a tool result") from None
        record = source.find(asked.get("run", ""), asked.get("trajectory_id", ""))
        if record is None:
            raise Rejected(f"no trajectory {asked.get('trajectory_id')} in {asked.get('run')}")
        return JSONResponse(source.traffic_for(record, step))

    async def tasks(request: Request) -> Response:
        try:
            listed = read_tasks(store.tasks) if store.tasks.exists() else []
        except tasking.BadTasks as exc:
            return JSONResponse({"error": f"The task file has problems and was not read.\n{exc}"}, status_code=500)
        return JSONResponse(
            {
                "tasks": [{**task, "kind": kind(task.get("expect"))} for task in listed],
                # None when the private record is not on this machine, which is
                # different from there being nothing in it.
                "promotions": read_promotions(store.promotions),
                "path": str(store.tasks),
            }
        )

    def task_in(body: dict) -> dict:
        if unknown := body.keys() - {"task", "from"}:
            raise Rejected(f"unknown field {', '.join(sorted(unknown))}")
        if not isinstance(body.get("task"), dict):
            raise Rejected("missing task")
        return body["task"]

    async def add_task(request: Request) -> Response:
        body = await json_body(request)
        fields = task_in(body)
        origin = body.get("from")
        if origin is not None:
            # Checked before anything is written, so a task is never saved
            # with its origin left unrecorded.
            if not isinstance(origin, dict) or origin.keys() != {"source", "run", "trajectory_id"}:
                raise Rejected("from must name a source, a run and a trajectory_id")
            source = store.source(str(origin["source"]))
            if source is None or source.find(str(origin["run"]), str(origin["trajectory_id"])) is None:
                raise Rejected(f"no trajectory {origin['trajectory_id']} in {origin['source']}/{origin['run']}")
        task = save_task(fields, path=store.tasks)
        promotion = None
        if origin is not None:
            promotion = add_promotion(store.promotions, trajectory_id=str(origin["trajectory_id"]), task_id=task["id"])
        return JSONResponse({"task": task, "promotion": promotion}, status_code=201)

    async def replace_task(request: Request) -> Response:
        body = await json_body(request)
        if "from" in body:
            raise Rejected("an existing task cannot be given an origin")
        task = save_task(task_in(body), replacing=request.path_params["id"], path=store.tasks)
        return JSONResponse({"task": task})

    async def not_json(request: Request, exc: Exception) -> Response:
        return JSONResponse({"error": "Send application/json."}, status_code=415)

    async def rejected(request: Request, exc: Exception) -> Response:
        return JSONResponse({"error": str(exc)}, status_code=404 if str(exc) == "No such source." else 400)

    async def not_found(request: Request, exc: Exception) -> Response:
        return JSONResponse({"error": "Not found."}, status_code=404)

    return Starlette(
        routes=[
            Route("/", page),
            Route("/api/sources", sources),
            Route("/api/tasks", tasks, methods=["GET"]),
            Route("/api/tasks", add_task, methods=["POST"]),
            Route("/api/tasks/{id}", replace_task, methods=["PUT"]),
            Route("/api/{source}/runs", runs),
            Route("/api/{source}/runs/{name}", run),
            Route("/api/{source}/labels", labels, methods=["GET"]),
            Route("/api/{source}/labels", add_label, methods=["POST"]),
            Route("/api/{source}/baseline", set_baseline, methods=["POST"]),
            Route("/api/{source}/traffic", traffic),
            Mount("/static", FreshStaticFiles(directory=STATIC)),
        ],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=hosts)],
        exception_handlers={Rejected: rejected, NotJSON: not_json, 404: not_found},
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765, help="0 picks any free port")
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        help="the folder of pulled snapshots, for the chat log (default: WIND_DATA, or ~/wind-data)",
    )
    parser.add_argument(
        "--runs", type=pathlib.Path, nargs="+", help="directories of eval run files (default: runs/ and graded/)"
    )
    parser.add_argument("--labels", type=pathlib.Path, help="the eval labels file (default: labels.jsonl)")
    parser.add_argument("--tasks", type=pathlib.Path, help="the task set (default: tasks.jsonl)")
    parser.add_argument("--no-browser", action="store_true", help="don't open the page in a browser")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    store = open_store(data=args.data, runs=args.runs, labels=args.labels, tasks=args.tasks)

    # Bound here rather than by the server, so the port is known before it
    # starts and a port in use is a sentence instead of a traceback.
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind((HOST, args.port))
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        sys.exit(f"Port {args.port} is already in use. Pick another with --port, or --port 0 for any free one.")
    url = f"http://{HOST}:{listener.getsockname()[1]}"
    for source in store.sources:
        folders = ", ".join(str(folder) for folder in source.run_dirs)
        print(f"{source.name:5} {folders}" + ("" if source.available() else "  (not there)"))
    print(f"{url}  (Ctrl-C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    server = uvicorn.Server(uvicorn.Config(create_app(store), log_level="warning"))
    try:
        server.run(sockets=[listener])
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
