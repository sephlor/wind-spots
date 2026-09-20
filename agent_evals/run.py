"""Run the agent on tasks and save each trajectory.

    .venv/bin/python -m agent_evals.run                      # every task in tasks.jsonl
    .venv/bin/python -m agent_evals.run --task crissy-now    # one task
    .venv/bin/python -m agent_evals.run --category alias     # one category
    .venv/bin/python -m agent_evals.run --model gemini-3.8-flash

Needs GEMINI_API_KEY (from https://aistudio.google.com/apikey). The MCP server
runs in this process, so there's nothing to start first; forecasts still come
live from Open-Meteo.

Each run appends one JSON line per task to agent_evals/runs/<UTC time>.jsonl
and prints a readable transcript to the terminal.
"""

import argparse
import asyncio
import json
import os
import pathlib
import sys
from datetime import datetime, timezone

# The server builds its traffic log on import; keep agent runs out of it unless asked.
os.environ.setdefault("TRAFFIC_LOG", "off")

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402
from mcp.client import Client  # noqa: E402

from agent_evals.agent import DEFAULT_MAX_TURNS, run_task  # noqa: E402
from agent_evals.tasks import CATEGORIES, BadTasks, Task, load_tasks  # noqa: E402
from agent_evals.trajectory import Trajectory  # noqa: E402
from app.server import mcp  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
TASKS = HERE / "tasks.jsonl"
RUNS = HERE / "runs"

DEFAULT_MODEL = "gemini-3.5-flash-lite"

MODEL_RETRIES = types.HttpRetryOptions(attempts=5, initial_delay=2.0, max_delay=30.0)

# How much of a tool result to show in the terminal. The saved record keeps all of it.
PREVIEW_CHARS = 400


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


def show(trajectory: Trajectory) -> None:
    """A transcript of one run, for reading in the terminal."""
    print(f"\n=== {trajectory.task_id}  [{trajectory.task.get('category')}]  ({trajectory.model})")
    for step in trajectory.steps:
        if step["type"] == "user":
            print(f"USER   {step['text']}")
        elif step["type"] == "model":
            if step["text"]:
                print(f"MODEL  {step['text'].strip()}")
            for call in step["tool_calls"]:
                print(f"CALL   {call['name']}({json.dumps(call['args'])})")
        elif step["type"] == "tool_result":
            flag = "ERROR  " if step["is_error"] else "RESULT "
            body = json.dumps(step["result"])
            if len(body) > PREVIEW_CHARS:
                body = body[:PREVIEW_CHARS] + " ..."
            print(f"{flag}{body}  [{step['duration_ms']} ms]")
    usage = trajectory.usage
    print(
        f"--- {trajectory.stop_reason.value}, {len(trajectory.tool_calls)} tool call(s), "
        f"{usage['input_tokens']} in / {usage['output_tokens']} out tokens, {trajectory.duration_ms} ms"
    )
    if trajectory.error:
        print(f"--- error: {trajectory.error}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", help="run only the task with this id")
    parser.add_argument("--category", choices=sorted(CATEGORIES), help="run only tasks in this category")
    parser.add_argument("--tasks", type=pathlib.Path, default=TASKS, help="tasks file (JSONL)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    args = parser.parse_args()

    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("Set GEMINI_API_KEY first (https://aistudio.google.com/apikey).")

    tasks = select(args.tasks, args.task, args.category)
    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl"

    model_client = genai.Client(http_options=types.HttpOptions(retry_options=MODEL_RETRIES))
    async with Client(mcp) as mcp_client:
        with out.open("a") as sink:
            # One at a time: simplest to read, and gentle on free-tier rate limits.
            for task in tasks:
                trajectory = await run_task(
                    task.as_dict(),
                    model_client=model_client,
                    model=args.model,
                    mcp_client=mcp_client,
                    max_turns=args.max_turns,
                )
                sink.write(trajectory.to_json() + "\n")
                sink.flush()
                show(trajectory)

    print(f"\nSaved {len(tasks)} trajectories to {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    asyncio.run(main())
