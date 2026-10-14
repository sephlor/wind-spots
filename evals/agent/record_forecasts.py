"""Record Open-Meteo's answers for a set of spots, once, into a replay file.

    .venv/bin/python -m evals.agent.record_forecasts --name bay-afternoon \
        --note "15:00 local, Crissy 18-22 kt"
    .venv/bin/python -m evals.agent.record_forecasts \
        --into evals/agent/fixtures/2026-07-26-bay-windy-afternoon.json
    .venv/bin/python -m evals.agent.record_forecasts \
        --extend evals/agent/fixtures/2026-07-26-bay-windy-afternoon.json

Writes evals/agent/fixtures/<name>.json. Runs with that file in FORECAST_REPLAY
then see those conditions instead of today's, which is what lets a task state
the right answer. Record a few moments worth grading: a windy afternoon, a dead
calm morning, an evening in Europe.

Curated spots only by default -- the community corpus is meant to be read, and
a recording of all of it would not be.

--into tops up a recording that already exists, which is what a spot the file
was made without needs. Absent from the file, it answers a replayed run with an
error instead of weather, and the grade then describes the fixture rather than
the agent. --into fetches only the coordinates the file lacks and leaves every
existing entry untouched.

Name those coordinates with --spot, by slug or by name. The corpus is nearly
1900 spots and a fixture is meant to cover the handful a task can reach, so
--into without --spot falls back to --tier and adds nothing a full curated
recording does not already have.

The moment to fetch them at comes out of the recording itself, so a top-up
cannot drift from what is already there. A live recording carries one UTC
instant, which each new spot sees at its own local clock. An archived one puts
every spot at the same local time instead, and says so in its stamps. Either
way the date is the one already in the file.

--extend lengthens a recording made when a request asked for fewer days than
it does now. Every spot keeps the hours it has, exactly as they are, and the
days after them are added from the archived runs, so a task that was answered
from the first hours is answered the same and one about next week has
something to be answered from.
"""

import argparse
import asyncio
import json
import os
import pathlib
from datetime import datetime, timedelta, timezone

# No traffic log for a recording run: these calls are housekeeping, not service.
os.environ.setdefault("TRAFFIC_LOG", "off")
# A recording is made against the real thing, whatever the environment says.
os.environ["FORECAST_REPLAY"] = "off"

import httpx  # noqa: E402

from app.audit import TrafficLog  # noqa: E402
from app.forecast import FORECAST_DAYS, ForecastUnavailable, _fetch_payload, request_params  # noqa: E402
from app.gazetteer import load_spots  # noqa: E402
from app.models import Tier  # noqa: E402
from app.replay import asked_for, key_for, write  # noqa: E402

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"

# The runs behind a past date, rather than ERA5 reanalysis: reanalysis smooths
# gusts into something no kiter would recognise.
ARCHIVED_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

WIND = ("wind_speed_10m", "wind_gusts_10m", "wind_direction_10m")
STAMP = "%Y-%m-%dT%H:%M"


async def record(spots, log, client: httpx.AsyncClient | None = None) -> dict:
    """Open-Meteo's response for each spot, keyed as a request names it.

    A spot Open-Meteo refuses is skipped and said so: one bad coordinate should
    not cost the whole recording.
    """
    if client is None:
        async with httpx.AsyncClient() as fresh:
            return await record(spots, log, fresh)

    responses = {}
    for spot in spots:
        try:
            responses[key_for(spot.lat, spot.lon)] = await _fetch_payload(
                client, spot.lat, spot.lon, log
            )
        except ForecastUnavailable as exc:
            print(f"  skipped {spot.name}: {exc}")
            continue
        print(f"  {spot.name}")
    return responses


class Moment:
    """When a recording was taken, read back off the recording.

    Live recordings hold one instant the world was in, so each spot's stamp is
    that instant in its own zone. Archived ones hold the same wall clock
    everywhere instead. Telling them apart matters: give a Brazilian spot the
    Bay's 11:30 in a file built around a single instant and it lands five hours
    from where the rest of the file is.
    """

    def __init__(self, responses: dict):
        sample = next(iter(responses.values()))
        current = sample["current"]
        self.date = current["time"][:10]
        offset = sample.get("utc_offset_seconds")
        self.instant = (
            datetime.fromisoformat(current["time"]).replace(tzinfo=timezone.utc)
            - timedelta(seconds=offset)
            if offset is not None
            else None
        )
        self.clock = None if self.instant else current["time"][11:]

    def local_stamp(self, utc_offset_seconds: int) -> str:
        """The stamp a spot in this zone carries in this recording."""
        if self.instant is None:
            return f"{self.date}T{self.clock}"
        return (self.instant + timedelta(seconds=utc_offset_seconds)).strftime(STAMP)

    def __str__(self) -> str:
        return (
            f"{self.date}, one instant ({self.instant:%H:%M} UTC)"
            if self.instant
            else f"{self.date}, {self.clock} local everywhere"
        )


async def archived(client: httpx.AsyncClient, lat: float, lon: float, date: str) -> dict:
    """The forecast runs for one spot from one past day, for as many days as
    a request covers."""
    end = (datetime.fromisoformat(date) + timedelta(days=FORECAST_DAYS - 1)).date().isoformat()
    response = await client.get(
        ARCHIVED_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            # temperature rides along for the current block, which carries one,
            # and is dropped from hourly, which does not.
            "hourly": ",".join(WIND) + ",temperature_2m",
            "wind_speed_unit": "kn",
            "temperature_unit": "fahrenheit",
            "timezone": "auto",
            "start_date": date,
            "end_date": end,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


def shape(raw: dict, moment: Moment) -> dict:
    """An archived day in the shape a recorded response has.

    `current` is the hourly row the moment lands in, which is how every other
    entry in an archived file was made.
    """
    hourly = raw["hourly"]
    stamp = moment.local_stamp(raw["utc_offset_seconds"])
    hour = stamp[:13]
    try:
        index = next(i for i, t in enumerate(hourly["time"]) if t[:13] == hour)
    except StopIteration:
        raise ForecastUnavailable(f"nothing hourly at {hour} in the archived day")
    if hourly["wind_speed_10m"][index] is None:
        raise ForecastUnavailable(f"no wind recorded at {hour}")

    return {
        "current": {
            "time": stamp,
            **{field: hourly[field][index] for field in WIND},
            "temperature_2m": hourly["temperature_2m"][index],
        },
        "hourly": {"time": hourly["time"], **{field: hourly[field] for field in WIND}},
    }


def chosen(wanted: list[str], tier: str) -> list:
    """The spots named by slug or name, or a whole tier when none are named.

    An unrecognised name is an error rather than a silent omission: a fixture
    quietly missing the spot it was topped up for fails later, in a grade.
    """
    spots = load_spots()
    if not wanted:
        return [spot for spot in spots if spot.tier.value == tier]

    by_key = {spot.slug: spot for spot in spots}
    by_key.update({spot.name.casefold(): spot for spot in spots if spot.name.casefold() not in by_key})
    picked, unknown = [], []
    for name in wanted:
        spot = by_key.get(name) or by_key.get(name.casefold())
        (picked.append(spot) if spot else unknown.append(name))
    if unknown:
        raise SystemExit(f"no such spot: {', '.join(unknown)}")
    return picked


def requests_for(keys) -> dict:
    """What each of these responses answers: the request the forecast client
    makes today. Kept in the recording, so a later request for something else
    is refused instead of being handed these."""
    asked = asked_for(request_params(0, 0))
    return {key: asked for key in keys}


async def top_up(path: pathlib.Path, wanted: list[str], tier: str) -> None:
    """Add the spots this recording lacks, at the moment it was taken."""
    data = json.loads(path.read_text())
    responses = data["responses"]
    moment = Moment(responses)

    missing = [
        spot for spot in chosen(wanted, tier) if key_for(spot.lat, spot.lon) not in responses
    ]
    print(f"{path.name}: {len(responses)} recorded, {len(missing)} to add ({moment})")
    if not missing:
        return

    added = 0
    new: list[str] = []
    async with httpx.AsyncClient() as client:
        for spot in missing:
            try:
                payload = shape(await archived(client, spot.lat, spot.lon, moment.date), moment)
            except (httpx.HTTPError, ForecastUnavailable, KeyError) as exc:
                print(f"  skipped {spot.name}: {exc}")
                continue
            responses[key_for(spot.lat, spot.lon)] = payload
            new.append(key_for(spot.lat, spot.lon))
            added += 1
            print(f"  {spot.name}  {payload['current']['time']}  "
                  f"{payload['current']['wind_speed_10m']}/{payload['current']['wind_gusts_10m']} kt")

    if not added:
        print("  nothing added, file untouched")
        return
    write(
        path,
        name=data["name"],
        recorded_at=data["recorded_at"],
        note=data["note"],
        responses=responses,
        # An archived day is shaped into the answer to today's request. What
        # the file already held keeps whatever it said, or nothing.
        requests={**(data.get("requests") or {}), **requests_for(new)},
    )
    print(f"  {added} added, {len(responses)} spots -> {path}")


async def extend(path: pathlib.Path) -> None:
    """Lengthen every spot in a recording to the days a request asks for now."""
    data = json.loads(path.read_text())
    responses = data["responses"]
    wanted = FORECAST_DAYS * 24
    short = {key: payload for key, payload in responses.items() if len(payload["hourly"]["time"]) < wanted}
    print(f"{path.name}: {len(responses)} recorded, {len(short)} shorter than {FORECAST_DAYS} days")
    if not short:
        return

    async with httpx.AsyncClient() as client:
        for key, payload in short.items():
            hourly = payload["hourly"]
            lat, lon = (float(part) for part in key.split(","))
            try:
                more = (await archived(client, lat, lon, hourly["time"][0][:10]))["hourly"]
            except (httpx.HTTPError, KeyError) as exc:
                raise SystemExit(f"  {key}: {exc}; nothing written") from None
            new = [i for i, stamp in enumerate(more["time"]) if stamp > hourly["time"][-1]]
            if len(hourly["time"]) + len(new) != wanted or any(more[field][i] is None for field in WIND for i in new):
                raise SystemExit(f"  {key}: the archive does not hold {FORECAST_DAYS} whole days; nothing written")
            hourly["time"] += [more["time"][i] for i in new]
            for field in WIND:
                hourly[field] += [more[field][i] for i in new]
            print(f"  {key}  {hourly['time'][0]} to {hourly['time'][-1]}")

    write(
        path,
        name=data["name"],
        recorded_at=data["recorded_at"],
        note=data["note"],
        responses=responses,
        # Every spot now answers the request made today.
        requests=requests_for(responses),
    )
    print(f"  {len(short)} lengthened -> {path}")


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--into", type=pathlib.Path, help="add missing spots to this recording")
    parser.add_argument("--extend", type=pathlib.Path, help="lengthen this recording to the days a request asks for now")
    parser.add_argument(
        "--spot", action="append", default=[], metavar="SLUG",
        help="with --into, a spot to add, by slug or name; repeat for more",
    )
    parser.add_argument("--name", help="what this moment is called, e.g. bay-afternoon")
    parser.add_argument("--note", default="", help="what the conditions were, for whoever reads it")
    parser.add_argument("--tier", default=Tier.CURATED.value, choices=[tier.value for tier in Tier])
    parser.add_argument("--out", type=pathlib.Path, help="defaults to evals/agent/fixtures/<name>.json")
    args = parser.parse_args()

    if args.into:
        await top_up(args.into, args.spot, args.tier)
        return
    if args.extend:
        await extend(args.extend)
        return
    if not args.name:
        raise SystemExit("--name is required unless you are recording --into or extending an existing file.")

    spots = [spot for spot in load_spots() if spot.tier.value == args.tier]
    if not spots:
        raise SystemExit(f"No {args.tier} spots to record.")

    print(f"Recording {len(spots)} {args.tier} spots")
    responses = await record(spots, TrafficLog.from_env())
    if not responses:
        raise SystemExit("Nothing was recorded.")

    out = args.out or FIXTURES / f"{args.name}.json"
    write(
        out,
        name=args.name,
        recorded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        note=args.note,
        responses=responses,
        requests=requests_for(responses),
    )
    print(f"\n{len(responses)} spots -> {out}")
    print(f"Replay it with:  FORECAST_REPLAY={out} .venv/bin/python -m evals.agent.run ...")


if __name__ == "__main__":
    asyncio.run(main())
