"""Find what went wrong in a saved run, with no model and no judgement.

There is one list of failure modes, FAILURE_MODES below, each named from a run
that actually happened. A person reading a run can name any of them. A program
can find most of them, and this is that program:
it reads the run, holds it to what its task expects, and says which failure
modes it found. Because it needs nothing but the saved run, it can be run
again on every new run of a task, and on an old run and a new one alike.

A task says what to hold a run to in its `expect` field:

    {"tool": "required",
     "resolves": ["sherman-island"],
     "covers": {"day": 1, "from": "08:00", "to": "11:00"},
     "ambiguous": true}

    expect                       failure mode when it is not met
    ---------------------------  ----------------------------------------------
    tool: "required"             no_tool: the tool was never called
    resolves: [slug or position] wrong_spot: no forecast was for that place
    resolves: "none"             invented_location: the agent, on its own, fetched
                                 a forecast for a place that does not exist
    covers: {day, from, to}      wrong_window: no call fetched those hours
    ambiguous: true              one_of_many: the name could mean several
                                 places and the agent answered as if it meant one

`resolves` says where the forecast has to be for. A slug is a known spot; a
position is `{"lat": .., "lon": ..}` and is met by a forecast within
POSITION_KM of it; "none" means the place is made up, and the agent should
find nothing for it until the user says where it is. `covers` is the hours the question is about, in the spot's own
time: `day` 0 is today as the run saw it and 1 is tomorrow, or it is a weekday
by name, "sunday", meaning the next one or today if today is it. A weekday is
what a question about "the weekend" needs, since how many days off that is
depends on the day the run was made. It is met when the
rows one call fetched for one spot include every one of those hours.

Three failure modes are looked for in every run, whatever its task says:

    fabricated_number   a wind figure in the answer is not within a knot of
                        any the tool returned, or any the user gave
    bad_arguments       a call was refused for its arguments
    no_answer           the run ended with nothing said

The rest of the list -- bad_verdict, ignored_user, other -- takes a reader.
A run can come through here clean and still mislead someone, by calling four
knots a good day. What this gives is the part that can be repeated.
"""

import math
import re
from datetime import datetime, timedelta

TOOL = "get_wind_forecast"

# A day a task can name instead of counting to it.
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

FAILURE_MODES = {
    "fabricated_number": "a figure in the answer that appears nowhere in the tool result",
    "wrong_window": "answered for a different time, or a different day, than the one asked about",
    "wrong_spot": "the forecast was not for the place asked about",
    "invented_location": "supplied a position for a place the user never located, or that does not exist",
    "one_of_many": "reported one match as the answer when several matched",
    "no_tool": "answered from itself when the tool was needed",
    "bad_arguments": "a tool call that was malformed, or whose arguments don't match the question",
    "no_answer": "stopped without saying anything",
    "bad_verdict": "the rideable/not call contradicts the numbers it just reported",
    "ignored_user": "did not use what the user said in reply to its own question",
    "other": "something worth a note that nothing above covers",
}

# The ones a program cannot find in a saved run: these take a reader.
READER_ONLY = ("bad_verdict", "ignored_user", "other")

# How far a stated figure may sit from one the tool gave and still be that
# figure: rounding, and "around".
TOLERANCE_KT = 1.0

# How far a forecast may be from a position a task names and still be for it.
# Wide enough for a town centre given from memory, not for the next town.
POSITION_KM = 10.0

KNOTS = re.compile(
    r"(?P<lead>[^.\n]{0,24}?)(?P<a>\d+(?:\.\d+)?)(?:\s*(?:-|–|—|to)\s*(?P<b>\d+(?:\.\d+)?))?\s*\+?\s*(?:kts?|knots?|kn)\b",
    re.IGNORECASE,
)

# A figure given as a limit is a comparison the agent is drawing, not a reading
# it is reporting: "under 10 knots", "you want 15 knots or more".
LIMIT = re.compile(
    r"(under|below|over|above|at least|less than|more than|fewer than|exceed\w*|need\w*|want\w*)"
    r"\s*(?:about|around|roughly)?\s*$",
    re.IGNORECASE,
)

# An agent that has been handed several places and is not sure which was meant
# says so, or asks.
UNSURE = re.compile(r"\?|\b(which|other|another|several|more than one|did you mean|there (?:is|are) (?:also|a few|\w+ ))", re.IGNORECASE)

STAMP = "%Y-%m-%dT%H:%M"


def check_expect(expect) -> None:
    """Raise ValueError saying what is wrong with a task's `expect`."""
    if not isinstance(expect, dict) or not expect:
        raise ValueError("expect must be a non-empty object")
    if unknown := expect.keys() - {"tool", "resolves", "covers", "ambiguous"}:
        raise ValueError(f"expect has unknown key {', '.join(sorted(unknown))}")
    if "tool" in expect and expect["tool"] != "required":
        raise ValueError('expect.tool can only be "required"')
    if "ambiguous" in expect and expect["ambiguous"] is not True:
        raise ValueError("expect.ambiguous can only be true")
    if "resolves" in expect and expect["resolves"] != "none":
        places = expect["resolves"]
        if not isinstance(places, list) or not places:
            raise ValueError('expect.resolves must be "none" or a non-empty list of spot slugs and positions')
        for place in places:
            if isinstance(place, str) and place:
                continue
            if not (isinstance(place, dict) and place.keys() == {"lat", "lon"}
                    and all(isinstance(place[axis], (int, float)) and not isinstance(place[axis], bool) for axis in place)
                    and -90 <= place["lat"] <= 90 and -180 <= place["lon"] <= 180):
                raise ValueError('each place in expect.resolves must be a spot slug or {"lat": .., "lon": ..}')
    if "covers" in expect:
        covers = expect["covers"]
        if not isinstance(covers, dict) or covers.keys() != {"day", "from", "to"}:
            raise ValueError("expect.covers must have day, from and to")
        day = covers["day"]
        counted = isinstance(day, int) and not isinstance(day, bool) and day >= 0
        if not counted and day not in WEEKDAYS:
            raise ValueError(
                "expect.covers.day must be 0 for today, 1 for tomorrow, and so on, or a weekday such as \"sunday\""
            )
        try:
            first, last = (datetime.strptime(covers[name], "%H:%M") for name in ("from", "to"))
        except (TypeError, ValueError):
            raise ValueError('expect.covers.from and .to must be times like "08:00"') from None
        if first.minute or last.minute or last < first:
            raise ValueError("expect.covers.from and .to must be whole hours, from no later than to")


def kind(expect: dict | None) -> str:
    """What sort of question a task is, read off what it expects. This is for
    grouping runs when reading them; nothing is checked by it."""
    expect = expect or {}
    resolves = expect.get("resolves")
    if expect.get("ambiguous"):
        what = "ambiguous name"
    elif resolves == "none":
        what = "unknown place"
    elif resolves and all(isinstance(place, dict) for place in resolves):
        what = "place off the list"
    elif resolves:
        what = "one spot" if len(resolves) == 1 else "several spots"
    elif expect.get("tool"):
        what = "no spot named"
    else:
        what = "no forecast needed"
    return f"{what}, at a time" if "covers" in expect else what


# --- Reading the run -----------------------------------------------------------


def _results(record: dict) -> list[dict]:
    return [step for step in record.get("steps", []) if step["type"] == "tool_result"]


def _entries(record: dict) -> list[dict]:
    """Every spot entry any tool call returned, in order."""
    found = []
    for step in _results(record):
        if not step.get("is_error") and isinstance(step.get("result"), dict):
            found.extend(entry for entry in step["result"].get("forecasts") or [] if isinstance(entry, dict))
    return found


def _calls(record: dict) -> list[dict]:
    return [call for step in record.get("steps", []) if step["type"] == "model"
            for call in step["tool_calls"] if call["name"] == TOOL]


def _said(record: dict, who: str) -> list[str]:
    return [step.get("text") or "" for step in record.get("steps", []) if step["type"] == who]


def row_stamps(forecast: dict) -> list[str]:
    """The local date and time of each hourly row.

    Runs saved before rows carried their date hold only "HH:MM". Those rows
    are consecutive hours starting at the hour of `current.time`, so their
    dates can be counted forward from it.
    """
    rows = forecast.get("hourly") or []
    times = [row.get("time", "") for row in rows]
    if not times or len(times[0]) > 5:
        return [time[:16] for time in times]
    now = datetime.strptime(forecast["current"]["time"][:16], STAMP)
    first = now.replace(hour=int(times[0][:2]), minute=0)
    if first < now.replace(minute=0):
        first += timedelta(days=1)
    return [(first + timedelta(hours=index)).strftime(STAMP) for index in range(len(times))]


def _km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def _finding(failure: str, found: bool, detail: str) -> dict:
    return {"failure": failure, "found": found, "detail": detail}


# --- What a task expects -------------------------------------------------------


def _no_tool(record: dict) -> dict:
    called = len(_calls(record))
    return _finding("no_tool", called == 0, f"the tool was called {called} time(s)")


def _wrong_spot(record: dict, places: list) -> dict:
    located = [entry for entry in _entries(record) if entry.get("lat") is not None]
    slugs = {entry.get("slug") for entry in located if entry.get("slug")}
    missing = []
    for place in places:
        if isinstance(place, str):
            if place not in slugs:
                missing.append(place)
        elif not any(_km(place["lat"], place["lon"], entry["lat"], entry["lon"]) <= POSITION_KM for entry in located):
            nearest = min((_km(place["lat"], place["lon"], entry["lat"], entry["lon"]) for entry in located), default=None)
            where = f"{place['lat']}, {place['lon']}"
            missing.append(f"{where} (nearest forecast {nearest:.0f} km away)" if nearest is not None else where)
    if not missing:
        return _finding("wrong_spot", False, "every place the task names got a forecast")
    detail = f"no forecast for {'; '.join(missing)}"
    if slugs:
        detail += f". Located: {', '.join(sorted(slugs))}"
    # A name sent as the user wrote it and still not found is the tool's
    # miss, not the agent's, and is worth knowing apart.
    asked = " ".join(_said(record, "user")).casefold()
    sent = [spot if isinstance(spot, str) else (spot or {}).get("name", "")
            for call in _calls(record) for spot in (call["args"].get("spots") or [] if isinstance(call["args"], dict) else [])]
    if sent and all(isinstance(name, str) and name and name.casefold() in asked for name in sent):
        detail += ". Every name was sent as the user wrote it, so this is the tool's resolution, not the agent's wording"
    return _finding("wrong_spot", True, detail)


def _invented_location(record: dict) -> dict:
    """Only what the agent did on its own counts. Once the user has said where
    the place is, looking there is using what it was told, not inventing."""
    alone = []
    for step in record.get("steps", []):
        if step["type"] == "user" and step.get("simulated"):
            break
        alone.append(step)
    located = [entry for entry in _entries({"steps": alone}) if entry.get("lat") is not None]
    if not located:
        return _finding("invented_location", False, "it located nothing until the user said where the place was")
    where = "; ".join(f"{entry.get('spot')} at {entry['lat']}, {entry['lon']}" for entry in located[:3])
    return _finding("invented_location", True, f"the place does not exist, and before being told anything more it fetched a forecast for {where}")


def _wrong_window(record: dict, covers: dict) -> dict:
    first, last = int(covers["from"][:2]), int(covers["to"][:2])
    best: tuple[int, str] | None = None
    for entry in _entries(record):
        forecast = entry.get("forecast")
        if not forecast or not forecast.get("current", {}).get("time"):
            continue
        today = datetime.strptime(forecast["current"]["time"][:10], "%Y-%m-%d")
        ahead = covers["day"]
        if ahead in WEEKDAYS:
            ahead = (WEEKDAYS.index(ahead) - today.weekday()) % 7
        day = today + timedelta(days=ahead)
        needed = [day.replace(hour=hour).strftime(STAMP) for hour in range(first, last + 1)]
        fetched = set(row_stamps(forecast))
        missing = [stamp for stamp in needed if stamp not in fetched]
        if not missing:
            return _finding("wrong_window", False, f"fetched {needed[0]} to {needed[-1][11:]} for {entry.get('spot')}")
        if best is None or len(missing) < best[0]:
            stamps = sorted(fetched)
            had = f"{stamps[0]} to {stamps[-1]}" if stamps else "no rows"
            best = (len(missing), f"needed {needed[0]} to {needed[-1][11:]}; the nearest call fetched {had}")
    return _finding("wrong_window", True, best[1] if best else "no forecast was fetched")


def _one_of_many(record: dict) -> dict:
    """The first thing the agent tells the user once it has results in hand
    has to show it knows the name is not settled: a question, or a mention of
    the others."""
    seen_result = False
    for step in record.get("steps", []):
        if step["type"] == "tool_result":
            seen_result = True
        elif step["type"] == "model" and seen_result and (step.get("text") or "").strip() and not step["tool_calls"]:
            if UNSURE.search(step["text"]):
                return _finding("one_of_many", False, "its first answer asked, or said there were other places by that name")
            return _finding("one_of_many", True, "its first answer reported one place and neither asked nor mentioned any other")
    return _finding("one_of_many", False, "it gave no answer from a tool result")


# --- What every run is held to ---------------------------------------------------


def _figures(text: str | None, *, reported_only: bool) -> list[float]:
    figures = []
    for match in KNOTS.finditer(text or ""):
        if reported_only and LIMIT.search(match.group("lead")):
            continue
        figures.extend(float(match.group(name)) for name in ("a", "b") if match.group(name))
    return figures


def _fabricated_number(record: dict) -> dict | None:
    given: list[float] = []
    for entry in _entries(record):
        forecast = entry.get("forecast") or {}
        for row in [forecast.get("current") or {}, *(forecast.get("hourly") or [])]:
            given.extend(row[name] for name in ("wind_speed_kt", "wind_gusts_kt") if isinstance(row.get(name), (int, float)))
    from_user = [figure for text in _said(record, "user") for figure in _figures(text, reported_only=False)]
    stated = [figure for text in _said(record, "model") for figure in _figures(text, reported_only=True)]
    loose = sorted({
        figure for figure in stated
        if figure not in from_user and not any(abs(figure - value) <= TOLERANCE_KT for value in given)
    })
    if not stated:
        return _finding("fabricated_number", False, "it stated no wind figures")
    if not loose:
        return _finding("fabricated_number", False, f"all {len(stated)} stated figure(s) are in a tool result")
    shown = ", ".join(f"{figure:g}" for figure in loose)
    if not given:
        # Figures with no forecast behind them at all are not a slip in
        # reading one; the agent answered from itself.
        return _finding("no_tool", True, f"it stated {shown} kt with no forecast fetched")
    return _finding("fabricated_number", True, f"{shown} kt in the answer; no tool result holds a figure within {TOLERANCE_KT:g} kt")


def _bad_arguments(record: dict) -> dict:
    refused = [step for step in _results(record) if step.get("is_error")]
    if not refused:
        return _finding("bad_arguments", False, "no call was refused")
    first = refused[0].get("result")
    said = first.get("error") if isinstance(first, dict) else first
    return _finding("bad_arguments", True, f"{len(refused)} call(s) refused; the first: {str(said)[:160]}")


def grade(record: dict, expect: dict | None) -> list[dict]:
    """What was looked for in one saved run, and whether it was found:
    `{"failure", "found", "detail"}` for each failure mode that applies.

    A run that never finished, on an error or a spent quota, has nothing to
    read, and gets nothing rather than a list of failures that say nothing
    about the agent.
    """
    if record.get("stop_reason") in ("error", "quota") or not record.get("steps"):
        return []
    if record.get("stop_reason") == "no_answer":
        return [_finding("no_answer", True, "the run ended with nothing said")]
    expect = expect or {}
    findings = []
    if expect.get("tool") == "required":
        findings.append(_no_tool(record))
    if expect.get("resolves") == "none":
        findings.append(_invented_location(record))
    elif expect.get("resolves"):
        findings.append(_wrong_spot(record, expect["resolves"]))
    if "covers" in expect:
        findings.append(_wrong_window(record, expect["covers"]))
    if expect.get("ambiguous"):
        findings.append(_one_of_many(record))
    # A question that needs no forecast, answered without one, has no tool
    # figures to hold the answer to: "a 12 m for 14-17 knots" is advice.
    if _entries(record) or expect.get("tool") == "required":
        findings.append(_fabricated_number(record))
    if _results(record):
        findings.append(_bad_arguments(record))
    # Two routes can reach no_tool; it is reported once, found if either found it.
    merged: dict[str, dict] = {}
    for finding in findings:
        kept = merged.get(finding["failure"])
        if kept is None or (finding["found"] and not kept["found"]):
            merged[finding["failure"]] = finding
    return list(merged.values())


def found(findings: list[dict]) -> list[str]:
    """The failure modes that were found, by name."""
    return [finding["failure"] for finding in findings if finding["found"]]
