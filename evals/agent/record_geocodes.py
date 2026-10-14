"""Record what Open-Meteo's geocoder says for some names, for runs to replay.

    .venv/bin/python -m evals.agent.record_geocodes Sausalito "Rio Vista"
    .venv/bin/python -m evals.agent.record_geocodes --again        # every name already recorded

A replayed run looks no name up over the network: a name the gazetteer does not
know is answered from evals/agent/fixtures/geocode/names.json, and a name that
is not in it is answered as an unknown place. So the names a task set makes the
tool look up need recording once. A run prints the ones it met with no
recording, with this command filled in.

The file maps each name to Open-Meteo's response exactly as it came, the shape
evals/resolver/geocode_fixtures.json has. A name Open-Meteo knows nothing by is
recorded too, as the empty answer it gave: that is a fact about the world worth
pinning, and different from never having asked.

Places do not move with the weather, so one file serves every forecast
recording.
"""

import argparse
import asyncio
import json
import pathlib

import httpx

from app.geocode import GEOCODING_URL, TIMEOUT_SECONDS, search_params

NAMES = pathlib.Path(__file__).resolve().parent / "fixtures" / "geocode" / "names.json"


async def record(names: list[str], client: httpx.AsyncClient) -> dict:
    """Open-Meteo's response for each name, as it came."""
    responses = {}
    for name in names:
        reply = await client.get(GEOCODING_URL, params=search_params(name), timeout=TIMEOUT_SECONDS)
        reply.raise_for_status()
        responses[name] = reply.json()
        found = [result.get("name") for result in responses[name].get("results") or []]
        print(f"  {name}: {len(found)} result(s)" + (f", first {found[0]}" if found else ""))
    return responses


def save(path: pathlib.Path, responses: dict) -> None:
    """Merge into the file, names in order, so a re-recording is a small diff."""
    recorded = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    recorded.update(responses)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = {name: recorded[name] for name in sorted(recorded, key=str.casefold)}
    path.write_text(json.dumps(ordered, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="names to look up, as a run would send them")
    parser.add_argument("--again", action="store_true", help="look up every name already in the file again")
    parser.add_argument("--out", type=pathlib.Path, default=NAMES, help="the recording to add to")
    args = parser.parse_args()

    names = list(args.names)
    if args.again and args.out.exists():
        names += [name for name in json.loads(args.out.read_text(encoding="utf-8")) if name not in names]
    if not names:
        raise SystemExit("Name at least one place, or pass --again.")

    print(f"Looking up {len(names)} name(s)")
    async with httpx.AsyncClient() as client:
        save(args.out, await record(names, client))
    print(f"-> {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
