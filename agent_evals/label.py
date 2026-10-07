"""Read trajectories one at a time and say what they got wrong.

    .venv/bin/python -m agent_evals.label                      # the latest run
    .venv/bin/python -m agent_evals.label agent_evals/runs/X.jsonl
    .venv/bin/python -m agent_evals.label --task crissy-now    # one task across that run
    .venv/bin/python -m agent_evals.label --tally              # what the labels say so far

Each trajectory is printed in full, then: good, bad, skip or quit. That verdict
is about the person who asked -- served, or misled. Then categories, by number
or name, for whatever went wrong in the run: a bad run needs at least one, and a
good run takes them too, for a defect it got away with. Then a note in your own
words. Labels are appended to agent_evals/labels.jsonl, and a trajectory already
labelled there is passed over, so this can be done in sittings.

Label before building anything that scores automatically. A judge tuned against
labels it helped write agrees with itself, which measures nothing.
"""

import argparse
import pathlib
import sys

from agent_evals.labels import CATEGORIES, VERDICTS, Label, append, parse_categories, read, tally, unlabeled
from agent_evals.show import latest_run, read_runs, transcript

LABELS = pathlib.Path(__file__).resolve().parent / "labels.jsonl"

VERDICT_KEYS = {"g": "good", "b": "bad", "s": "skip", "q": "quit"}


def categories_menu() -> str:
    width = max(len(name) for name in CATEGORIES)
    return "\n".join(
        f"  {number:2}. {name:{width}}  {description}"
        for number, (name, description) in enumerate(CATEGORIES.items(), start=1)
    )


def judge(record: dict, ask=input) -> Label | None:
    """One reading. None means skip; QuitLabeling means stop for now."""
    print("\n" + "=" * 70)
    print(transcript(record, full=False))
    print("-" * 70)

    while True:
        answer = ask("[g]ood  [b]ad  [s]kip  [q]uit > ").strip().lower()
        verdict = VERDICT_KEYS.get(answer[:1] if answer else "")
        if verdict:
            break
        print("One of g, b, s, q.")

    if verdict == "quit":
        raise QuitLabeling
    if verdict == "skip":
        return None

    print(categories_menu())
    prompt = "categories (numbers or names) > " if verdict == "bad" else "categories, if any > "
    categories: list[str] = []
    while True:
        try:
            categories = parse_categories(ask(prompt))
        except ValueError as exc:
            print(exc)
            continue
        if categories or verdict == "good":
            break
        print("A bad run needs at least one category; 'other' is a category.")

    return Label(
        trajectory_id=record["trajectory_id"],
        task_id=record["task_id"],
        verdict=verdict,
        categories=categories,
        note=ask("note (optional) > ").strip(),
        sample=record.get("sample", 1),
        model=record.get("model", ""),
        forecasts=(record.get("forecasts") or {}).get("name", ""),
        run=record.get("run", ""),
    )


class QuitLabeling(Exception):
    """The person stopped. What is written stays written."""


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("path", nargs="?", type=pathlib.Path, help="run file (default: the latest)")
    parser.add_argument("--task", help="only this task")
    parser.add_argument("--labels", type=pathlib.Path, default=LABELS)
    parser.add_argument("--tally", action="store_true", help="print what the labels say and stop")
    args = parser.parse_args()

    labels = read(args.labels)
    if args.tally:
        counted = tally(labels)
        if not counted["labeled"]:
            print(f"Nothing labelled yet in {args.labels}.")
            return
        verdicts = ", ".join(f"{count} {verdict}" for verdict, count in counted["verdicts"].items())
        print(f"{counted['labeled']} labelled: {verdicts}")
        for category, count in counted["categories"].items():
            harmless = counted["harmless"].get(category)
            served = f"  ({harmless} in runs that still served)" if harmless else ""
            print(f"  {count:3}  {category}  -- {CATEGORIES.get(category, '')}{served}")
        return

    path = args.path or latest_run()
    records = read_runs(path)
    for record in records:
        record["run"] = path.name
    if args.task:
        records = [record for record in records if record["task_id"] == args.task]

    waiting = unlabeled(records, labels)
    if not waiting:
        print(f"Nothing left to label in {path}.")
        return

    print(f"{len(waiting)} of {len(records)} runs in {path.name} still unlabelled.")
    print(f"Good means: {VERDICTS['good']}. Bad means: {VERDICTS['bad']}.")

    done = 0
    try:
        for record in waiting:
            label = judge(record)
            if label is None:
                continue
            append(args.labels, label)
            done += 1
    except (QuitLabeling, EOFError, KeyboardInterrupt):
        print()
    print(f"\n{done} labelled this sitting, written to {args.labels}.")


if __name__ == "__main__":
    main()
