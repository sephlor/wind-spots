"""Run the agent on tasks and save each trajectory.

    .venv/bin/python -m evals.agent.run                      # every task in tasks.jsonl
    .venv/bin/python -m evals.agent.run --task crissy-now    # one task
    .venv/bin/python -m evals.agent.run --category alias     # one category
    .venv/bin/python -m evals.agent.run --user-turns 0       # no stand-in user
    .venv/bin/python -m evals.agent.run --samples 3          # every task three times
    .venv/bin/python -m evals.agent.run --model gemini-3.8-flash
    .venv/bin/python -m evals.agent.run --provider local    # a model served on this machine
    .venv/bin/python -m evals.agent.run --replay evals/agent/fixtures/bay-afternoon.json
    .venv/bin/python -m evals.agent.run --live                # call Open-Meteo instead

Runs grade against a recorded set of forecasts -- the newest in
evals/agent/fixtures/ unless --replay names another -- so the same task asked
twice is the same question. --live calls Open-Meteo instead.

Gemini needs GEMINI_API_KEY (from https://aistudio.google.com/apikey). The
local provider needs something serving the OpenAI chat API, Ollama by default;
--base-url points it elsewhere, and OPENAI_API_KEY is sent when set, for hosts
that want one. The MCP server runs in this process, so there is nothing to
start first; forecasts still come live from Open-Meteo.

Each run appends one JSON line per task to evals/agent/runs/<UTC time>.jsonl,
prints a transcript of each as it finishes, and ends with a summary table.
`python -m evals.agent.show` prints them again from the file.
"""

import argparse
import asyncio
import json
import logging
import os
import pathlib
import sys
from datetime import datetime, timezone

# The server builds its traffic log on import; keep agent runs out of it unless asked.
os.environ.setdefault("TRAFFIC_LOG", "off")
# It builds the chat page too, which an agent run never serves and which will
# not start without a writable log.
os.environ.setdefault("CHAT_LOG", "off")

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402
from mcp.client import Client  # noqa: E402

from evals.agent.agent import DEFAULT_MAX_TURNS, DEFAULT_MAX_USER_TURNS, run_task  # noqa: E402
from evals.agent.gemini import GeminiProvider  # noqa: E402
from evals.agent.openai_chat import DEFAULT_BASE_URL, OpenAIChatProvider  # noqa: E402
from evals.agent.tasks import CATEGORIES, BadTasks, Task, load_tasks  # noqa: E402
from evals.agent.show import summary, transcript  # noqa: E402
from evals.agent.trajectory import StopReason  # noqa: E402
from app.replay import Recording, geocode_replay  # noqa: E402
from app.server import TRAFFIC_LOG, mcp  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
TASKS = HERE / "tasks.jsonl"
RUNS = HERE / "runs"
FIXTURES = HERE / "fixtures"
# Names looked up while a recording is replayed are answered from here.
GEOCODES = FIXTURES / "geocode" / "names.json"

# The local default is an instruct model rather than a reasoning one: it answers
# from the tool result instead of talking itself through the problem first.
DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "local": "qwen2.5:7b-instruct"}

# Overload and timeout responses say nothing about the agent, so the SDK retries
# them with exponential backoff and jitter. 429 is left out on purpose: the
# agent loop reads the quota a 429 names and decides whether waiting can help.
MODEL_RETRIES = types.HttpRetryOptions(
    attempts=5, initial_delay=2.0, max_delay=30.0, http_status_codes=[408, 500, 502, 503, 504]
)


def recordings() -> list[pathlib.Path]:
    """Every recorded moment, oldest first. Names lead with a date, so they sort."""
    return sorted(FIXTURES.glob("*.json"))


def forecasts_to_use(replay: pathlib.Path | None, live: bool) -> list[pathlib.Path]:
    """The recordings to grade against, in order. Empty means call Open-Meteo.

    Every recording by default. One day's weather asks only the questions that
    day happens to ask: a light morning never asks whether the agent can tell a
    rideable spot from a dead one, and a windy afternoon never asks whether it
    will say no. A task set is only as good as the conditions it meets, so it
    meets all of them.

    Live is still there for checking that the real thing works, but a live run
    cannot be graded twice: the same task an hour later is a different question.
    """
    if live:
        if replay:
            sys.exit("Pass either --live or --replay, not both.")
        return []
    if replay:
        if not replay.exists():
            sys.exit(f"No recording at {replay}. Record one with evals.agent.record_forecasts.")
        return [replay]
    found = recordings()
    if not found:
        sys.exit(
            f"No recording in {FIXTURES}/ to grade against.\n"
            "Record one:  python -m evals.agent.record_forecasts --name <moment> --note <what it was>\n"
            "Or pass --live to use Open-Meteo, knowing the run cannot be repeated."
        )
    return found


def build_provider(args, model: str):
    """The model the agent talks to, from the command line."""
    if args.provider == "local":
        return OpenAIChatProvider(
            model, base_url=args.base_url, temperature=args.temperature
        )
    return GeminiProvider(
        genai.Client(http_options=types.HttpOptions(retry_options=MODEL_RETRIES)),
        model=model,
        temperature=args.temperature,
    )


def select(path: pathlib.Path, task_id: str | None, category: str | None) -> list[Task]:
    """The tasks to run, or exit with the reason there are none."""
    try:
        tasks = load_tasks(path)
    except BadTasks as exc:
        sys.exit(str(exc))
    if task_id is not None:
        tasks = [task for task in tasks if task.id == task_id]
    if category is not None:
        tasks = [task for task in tasks if task.category == category]
    if not tasks:
        sys.exit(f"No tasks in {path} match --task {task_id} --category {category}")
    return tasks


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", help="run only the task with this id")
    parser.add_argument("--category", choices=sorted(CATEGORIES), help="run only tasks in this category")
    parser.add_argument("--tasks", type=pathlib.Path, default=TASKS, help="tasks file (JSONL)")
    parser.add_argument("--provider", choices=sorted(DEFAULT_MODELS), default="gemini")
    parser.add_argument("--model", help="defaults to %s" % DEFAULT_MODELS)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="for --provider local")
    parser.add_argument(
        "--replay",
        type=pathlib.Path,
        help=f"which recording to grade against (default: the newest in {FIXTURES.name}/)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="call Open-Meteo instead of replaying a recording; the numbers then "
        "belong to the minute the run happened and to no other",
    )
    parser.add_argument("--samples", type=int, default=1, help="how many times to run each task")
    parser.add_argument(
        "--temperature",
        type=float,
        help="pin the model's temperature; left unset, the provider's own default applies. "
        "0 makes a run repeatable and makes --samples pointless",
    )
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument(
        "--user-turns",
        type=int,
        default=DEFAULT_MAX_USER_TURNS,
        help="how many times the stand-in user may reply (0 for one question and one answer)",
    )
    parser.add_argument("--verbose", action="store_true", help="also log every HTTP request, retries included")
    args = parser.parse_args()

    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)

    model = args.model or DEFAULT_MODELS[args.provider]
    if args.provider == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        sys.exit("Set GEMINI_API_KEY first (https://aistudio.google.com/apikey).")

    replays = forecasts_to_use(args.replay, args.live)
    if replays:
        print(f"Replaying {len(replays)} recording(s):")
        for recording in replays:
            print(f"  {Recording(recording).name}")
    else:
        print("Live forecasts: these numbers belong to this minute and cannot be graded again.")

    tasks = select(args.tasks, args.task, args.category)
    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl"

    provider = build_provider(args, model)
    records = []
    async with Client(mcp) as mcp_client:
        with out.open("a") as sink:
            # One at a time: simplest to read, and gentle on free-tier rate limits.
            # Samples are the outermost loop and recordings the next, so an
            # interrupted run leaves every task answered under every recording
            # rather than part of each.
            planned = len(tasks) * args.samples * max(len(replays), 1)
            stop = False
            for sample in range(1, args.samples + 1):
                for recording in replays or [None]:
                    forecasts = None
                    if recording is not None:
                        # The forecast client is built per call and reads this
                        # then, so setting it here reaches a server that was
                        # imported long before.
                        os.environ["FORECAST_REPLAY"] = str(recording)
                        os.environ["GEOCODE_REPLAY"] = str(GEOCODES) if GEOCODES.exists() else "off"
                        forecasts = Recording(recording).as_dict()
                    for task in tasks:
                        trajectory = await run_task(
                            task.as_dict(),
                            provider=provider,
                            mcp_client=mcp_client,
                            max_turns=args.max_turns,
                            max_user_turns=args.user_turns,
                            sample=sample,
                            forecasts=forecasts,
                            traffic=TRAFFIC_LOG,
                        )
                        sink.write(trajectory.to_json() + "\n")
                        sink.flush()
                        records.append(trajectory.to_dict())
                        print("\n" + transcript(records[-1]))
                        if trajectory.stop_reason is StopReason.QUOTA:
                            print(f"\nStopping: {trajectory.error}")
                            print(f"{planned - len(records)} run(s) not started.")
                            stop = True
                            break
                    if stop:
                        break
                if stop:
                    break

    print("\n" + summary(records))
    unrecorded = (geocode_replay().unrecorded if replays else [])
    if unrecorded:
        # Each was answered as "no such place", which is repeatable but may
        # not be what the real geocoder says.
        names = " ".join(json.dumps(name) for name in unrecorded)
        print(f"\nLooked up with no recording, and answered as unknown: {', '.join(unrecorded)}")
        print(f"Record them:  .venv/bin/python -m evals.agent.record_geocodes {names}")
    print(f"\nSaved {len(records)} trajectories to {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    asyncio.run(main())
