"""Run the agent on tasks and save each trajectory.

    .venv/bin/python -m agent_evals.run                      # every task in tasks.jsonl
    .venv/bin/python -m agent_evals.run --task crissy-now    # one task
    .venv/bin/python -m agent_evals.run --category alias     # one category
    .venv/bin/python -m agent_evals.run --user-turns 0       # no stand-in user
    .venv/bin/python -m agent_evals.run --samples 3          # every task three times
    .venv/bin/python -m agent_evals.run --model gemini-3.8-flash
    .venv/bin/python -m agent_evals.run --provider local    # a model served on this machine

Gemini needs GEMINI_API_KEY (from https://aistudio.google.com/apikey). The
local provider needs something serving the OpenAI chat API, Ollama by default;
--base-url points it elsewhere, and OPENAI_API_KEY is sent when set, for hosts
that want one. The MCP server runs in this process, so there is nothing to
start first; forecasts still come live from Open-Meteo.

Each run appends one JSON line per task to agent_evals/runs/<UTC time>.jsonl,
prints a transcript of each as it finishes, and ends with a summary table.
`python -m agent_evals.show` prints them again from the file.
"""

import argparse
import asyncio
import logging
import os
import pathlib
import sys
from datetime import datetime, timezone

# The server builds its traffic log on import; keep agent runs out of it unless asked.
os.environ.setdefault("TRAFFIC_LOG", "off")

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402
from mcp.client import Client  # noqa: E402

from agent_evals.agent import DEFAULT_MAX_TURNS, DEFAULT_MAX_USER_TURNS, run_task  # noqa: E402
from agent_evals.gemini import GeminiProvider  # noqa: E402
from agent_evals.openai_chat import DEFAULT_BASE_URL, OpenAIChatProvider  # noqa: E402
from agent_evals.tasks import CATEGORIES, BadTasks, Task, load_tasks  # noqa: E402
from agent_evals.show import summary, transcript  # noqa: E402
from agent_evals.trajectory import StopReason  # noqa: E402
from app.server import mcp  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
TASKS = HERE / "tasks.jsonl"
RUNS = HERE / "runs"

# The local default is an instruct model rather than a reasoning one: it answers
# from the tool result instead of talking itself through the problem first.
DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "local": "qwen2.5:7b-instruct"}

# Overload and timeout responses say nothing about the agent, so the SDK retries
# them with exponential backoff and jitter. 429 is left out on purpose: the
# agent loop reads the quota a 429 names and decides whether waiting can help.
MODEL_RETRIES = types.HttpRetryOptions(
    attempts=5, initial_delay=2.0, max_delay=30.0, http_status_codes=[408, 500, 502, 503, 504]
)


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

    tasks = select(args.tasks, args.task, args.category)
    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl"

    provider = build_provider(args, model)
    records = []
    async with Client(mcp) as mcp_client:
        with out.open("a") as sink:
            # One at a time: simplest to read, and gentle on free-tier rate limits.
            # Samples are the outer loop, so an interrupted run leaves one full
            # pass over the task set rather than part of every task.
            for sample in range(1, args.samples + 1):
                for task in tasks:
                    trajectory = await run_task(
                        task.as_dict(),
                        provider=provider,
                        mcp_client=mcp_client,
                        max_turns=args.max_turns,
                        max_user_turns=args.user_turns,
                        sample=sample,
                    )
                    sink.write(trajectory.to_json() + "\n")
                    sink.flush()
                    records.append(trajectory.to_dict())
                    print("\n" + transcript(records[-1]))
                    if trajectory.stop_reason is StopReason.QUOTA:
                        print(f"\nStopping: {trajectory.error}")
                        print(f"{len(tasks) * args.samples - len(records)} run(s) not started.")
                        break
                else:
                    continue
                break

    print("\n" + summary(records))
    print(f"\nSaved {len(records)} trajectories to {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    asyncio.run(main())
