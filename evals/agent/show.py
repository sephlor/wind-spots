"""Read saved runs: a transcript per trajectory, and a summary table.

    .venv/bin/python -m evals.agent.show                          # latest run file
    .venv/bin/python -m evals.agent.show evals/agent/runs/X.jsonl
    .venv/bin/python -m evals.agent.show --task crissy-now --full # whole tool results
    .venv/bin/python -m evals.agent.show --summary                # the table only

Works on the saved JSON, so it reads any run file, however old.
"""

import argparse
import json
import pathlib
import re
import sys

RUNS = pathlib.Path(__file__).resolve().parent / "runs"

# How much of a tool result to show unless --full. The saved record keeps all of it.
PREVIEW_CHARS = 400


def read_runs(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def transcript(record: dict, full: bool = False) -> str:
    """One trajectory as lines of text, in the order things happened."""
    category = record["task"].get("category", "-")
    sample = f"  #{record['sample']}" if record.get("sample", 1) > 1 else ""
    replayed = f"  replay:{record['forecasts']['name']}" if record.get("forecasts") else ""
    lines = [f"=== {record['task_id']}{sample}  [{category}]  ({record['model']}){replayed}"]
    for step in record["steps"]:
        if step["type"] == "user":
            # A star marks a reply from the stand-in user rather than the task's prompt.
            lines.append(f"USER{'*' if step.get('simulated') else ' '}  {step['text']}")
        elif step["type"] == "model":
            if step["text"]:
                lines.append(f"MODEL  {step['text'].strip()}")
            for call in step["tool_calls"]:
                lines.append(f"CALL   {call['name']}({json.dumps(call['args'])})")
        elif step["type"] == "tool_result":
            flag = "ERROR  " if step["is_error"] else "RESULT "
            if full:
                body = json.dumps(step["result"], indent=2)
            else:
                body = json.dumps(step["result"])
                if len(body) > PREVIEW_CHARS:
                    body = body[:PREVIEW_CHARS] + " ..."
            lines.append(f"{flag}{body}  [{step['duration_ms']} ms]")
    usage = record["usage"]
    calls = sum(len(step["tool_calls"]) for step in record["steps"] if step["type"] == "model")
    waiting = record.get("waiting") or {}
    delays = ""
    if waiting.get("retries") or waiting.get("waited_ms"):
        delays = f", {waiting['retries']} retry/retries, {waiting['waited_ms'] / 1000:.0f}s waiting"
    lines.append(
        f"--- {record['stop_reason']}, {calls} tool call(s), "
        f"{usage['input_tokens']} in / {usage['output_tokens']} out tokens, "
        f"{record['duration_ms']} ms{delays}"
    )
    if record.get("error"):
        lines.append(f"--- error: {record['error']}")
    return "\n".join(lines)


def short_recording(record: dict) -> str:
    """A recording's name without its leading date, or "live" for live weather."""
    name = (record.get("forecasts") or {}).get("name")
    if not name:
        return "live"
    return re.sub(r"^\d{4}-\d{2}-\d{2}-", "", name)


def summary(records: list[dict]) -> str:
    """One row per trajectory, then totals: how each run ended and what it cost."""
    header = ("task", "sample", "weather", "category", "stop", "calls", "in", "out", "sec")
    rows = []
    for record in records:
        calls = sum(len(step["tool_calls"]) for step in record["steps"] if step["type"] == "model")
        rows.append(
            (
                record["task_id"],
                str(record.get("sample", 1)),
                short_recording(record),
                record["task"].get("category", "-"),
                record["stop_reason"] or "-",
                str(calls),
                str(record["usage"]["input_tokens"]),
                str(record["usage"]["output_tokens"]),
                f"{(record['duration_ms'] or 0) / 1000:.1f}",
            )
        )
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]

    def fmt(row):
        return "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()

    stops: dict[str, int] = {}
    for record in records:
        stops[record["stop_reason"] or "-"] = stops.get(record["stop_reason"] or "-", 0) + 1
    total_in = sum(record["usage"]["input_tokens"] for record in records)
    total_out = sum(record["usage"]["output_tokens"] for record in records)
    ended = ", ".join(f"{count} {stop}" for stop, count in sorted(stops.items()))
    return "\n".join(
        [
            fmt(header),
            *(fmt(row) for row in rows),
            f"{len(records)} runs: {ended}; {total_in} in / {total_out} out tokens",
        ]
    )


def latest_run() -> pathlib.Path:
    files = sorted(RUNS.glob("*.jsonl"))
    if not files:
        sys.exit(f"No run files in {RUNS}")
    return files[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", type=pathlib.Path, help="run file (default: the latest)")
    parser.add_argument("--task", help="only this task")
    parser.add_argument("--full", action="store_true", help="show whole tool results")
    parser.add_argument("--summary", action="store_true", help="only the summary table")
    args = parser.parse_args()

    path = args.path or latest_run()
    records = read_runs(path)
    if args.task:
        records = [record for record in records if record["task_id"] == args.task]
    if not records:
        sys.exit(f"Nothing to show in {path}")

    print(path)
    if not args.summary:
        for record in records:
            print("\n" + transcript(record, full=args.full))
        print()
    print(summary(records))


if __name__ == "__main__":
    main()
