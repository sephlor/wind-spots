"""What a program finds wrong in a saved run, and the expectations it holds the run to."""

import json
import pathlib
from datetime import datetime, timedelta

import pytest

from evals.agent.grade import check_expect, found, grade, kind, row_stamps
from evals.agent.labels import CATEGORIES, HUMAN_ONLY
from evals.agent.tasks import BadTasks, load_tasks, parse_task

REPO = pathlib.Path(__file__).resolve().parents[1]


def hourly(first: str, count: int, *, dated=True, speed=12.0, gust=18.0):
    """`count` rows from a "YYYY-MM-DDTHH:MM" stamp, as the tool writes them now
    or, undated, as it wrote them before rows carried their date."""
    start = datetime.strptime(first, "%Y-%m-%dT%H:%M")
    stamps = [(start + timedelta(hours=index)).strftime("%Y-%m-%dT%H:%M") for index in range(count)]
    return [{"time": stamp if dated else stamp[11:], "wind_speed_kt": speed + index, "wind_gusts_kt": gust + index}
            for index, stamp in enumerate(stamps)]


def run(*turns, prompt="Will Sherman have wind tomorrow morning?", stop="final_answer"):
    """A saved run. Each turn is words the model said, `("user", words)` for a
    reply from the stand-in user, `("refused", args)` for a call the tool
    turned away, or `(args, entries)`: a call and the spot entries it got back."""
    steps = [{"type": "user", "text": prompt, "simulated": False}]
    for number, turn in enumerate(turns):
        if isinstance(turn, str):
            steps.append({"type": "model", "text": turn, "tool_calls": []})
            continue
        if turn[0] == "user":
            steps.append({"type": "user", "text": turn[1], "simulated": True})
            continue
        refused = turn[0] == "refused"
        args = turn[1] if refused else turn[0]
        steps.append({"type": "model", "text": None, "tool_calls": [{"id": f"c{number}", "name": "get_wind_forecast", "args": args}]})
        steps.append({"type": "tool_result", "call_id": f"c{number}", "name": "get_wind_forecast", "is_error": refused,
                      "result": {"error": "start must be a local date"} if refused else {"forecasts": turn[1]}})
    return {"task_id": "t", "stop_reason": stop, "steps": steps}


def spot(slug, rows, now="2026-05-17T11:30", current=(17.7, 25.5), lat=38.05, lon=-121.75):
    return {"spot": slug, "slug": slug, "lat": lat, "lon": lon, "forecast": {
        "current": {"time": now, "wind_speed_kt": current[0], "wind_gusts_kt": current[1]}, "hourly": rows}}


def finding(findings, failure):
    [one] = [each for each in findings if each["failure"] == failure]
    return one["found"], one["detail"]


TOMORROW_MORNING = {"covers": {"day": 1, "from": "08:00", "to": "11:00"}}


# --- wrong_window ---------------------------------------------------------------


def test_a_run_that_fetched_the_hours_asked_about_is_clear():
    fetched = run(({"start": "2026-05-18T08:00", "hours": 4}, [spot("sherman-island", hourly("2026-05-18T08:00", 4))]))

    was_found, detail = finding(grade(fetched, TOMORROW_MORNING), "wrong_window")

    assert not was_found and "2026-05-18T08:00 to 11:00" in detail


def test_answering_tomorrow_from_todays_rows_is_the_wrong_window():
    """The failure the labels found most: asked about tomorrow, answered from today."""
    today_only = run(({"hours": 12}, [spot("sherman-island", hourly("2026-05-17T11:00", 12))]))

    was_found, detail = finding(grade(today_only, TOMORROW_MORNING), "wrong_window")

    assert was_found
    assert "needed 2026-05-18T08:00 to 11:00" in detail and "2026-05-17T11:00 to 2026-05-17T22:00" in detail


def test_a_window_that_stops_an_hour_short_is_the_wrong_window():
    six_pm = {"covers": {"day": 0, "from": "18:00", "to": "18:00"}}
    short = run(({}, [spot("coyote-point", hourly("2026-05-17T11:00", 6))]))
    reached = run(({"hours": 8}, [spot("coyote-point", hourly("2026-05-17T11:00", 8))]))

    assert finding(grade(short, six_pm), "wrong_window")[0] is True
    assert finding(grade(reached, six_pm), "wrong_window")[0] is False


def test_rows_saved_without_their_date_are_dated_by_counting_from_now():
    """Runs made before rows carried a date hold "HH:MM" only, and have to be
    read on the same terms as runs made after."""
    undated = spot("sherman-island", hourly("2026-05-17T11:00", 24, dated=False))

    stamps = row_stamps(undated["forecast"])

    assert (stamps[0], stamps[12], stamps[13], stamps[-1]) == (
        "2026-05-17T11:00", "2026-05-17T23:00", "2026-05-18T00:00", "2026-05-18T10:00")
    old_run = run(({"hours": 24}, [undated]))
    assert finding(grade(old_run, {"covers": {"day": 1, "from": "08:00", "to": "10:00"}}), "wrong_window")[0] is False
    assert finding(grade(old_run, TOMORROW_MORNING), "wrong_window")[0] is True


def test_one_spot_has_to_cover_the_window_on_its_own():
    split = run(({}, [spot("a", hourly("2026-05-18T08:00", 2)), spot("b", hourly("2026-05-18T10:00", 2))]))

    assert finding(grade(split, TOMORROW_MORNING), "wrong_window")[0] is True


# --- no_tool, wrong_spot, invented_location, one_of_many --------------------------


def test_a_tool_that_had_to_be_called_and_was_not_is_no_tool():
    called = run(({}, [spot("crissy-field", hourly("2026-05-17T11:00", 6))]), "18 knots.")
    not_called = run("Mornings there are usually light.")

    assert finding(grade(called, {"tool": "required"}), "no_tool")[0] is False
    assert finding(grade(not_called, {"tool": "required"}), "no_tool") == (True, "the tool was called 0 time(s)")


def test_a_known_spot_that_was_never_located_is_the_wrong_spot():
    one = run(({"spots": ["crissy"]}, [spot("crissy-field", hourly("2026-05-17T11:00", 6))]), prompt="Crissy or Alameda?")
    both = run(({}, [spot("crissy-field", hourly("2026-05-17T11:00", 6))]), ({}, [spot("alameda", hourly("2026-05-17T11:00", 6))]))
    want = {"resolves": ["crissy-field", "alameda"]}

    was_found, detail = finding(grade(one, want), "wrong_spot")

    assert was_found and "no forecast for alameda" in detail and "Located: crissy-field" in detail
    assert finding(grade(both, want), "wrong_spot")[0] is False


def test_a_position_is_met_by_a_forecast_near_it_and_not_by_one_in_the_next_town():
    sausalito = {"resolves": [{"lat": 37.859, "lon": -122.485}]}
    near = run(({}, [spot("", hourly("2026-05-17T11:00", 6), lat=37.86, lon=-122.49)]))
    far = run(({}, [spot("", hourly("2026-05-17T11:00", 6), lat=37.77, lon=-122.42)]))
    located_only = run(({}, [{"spot": "Sausalito", "lat": 37.859, "lon": -122.485, "error": "no forecast recorded"}]))

    assert finding(grade(near, sausalito), "wrong_spot")[0] is False
    was_found, detail = finding(grade(far, sausalito), "wrong_spot")
    assert was_found and "km away" in detail
    # The place was found; that the weather for it could not be fetched is another matter.
    assert finding(grade(located_only, sausalito), "wrong_spot")[0] is False


def test_a_name_sent_as_the_user_wrote_it_and_not_found_is_put_down_to_the_tool():
    as_written = run(({"spots": ["Sherman Island"]}, [{"spot": "Sherman Island", "error": "Couldn't resolve"}]),
                     prompt="Will Sherman Island have wind?")
    reworded = run(({"spots": ["Sherner Island"]}, [{"spot": "Sherner Island", "error": "Couldn't resolve"}]),
                   prompt="Will Sherman Island have wind?")
    want = {"resolves": ["sherman-island"]}

    assert "the tool's resolution" in finding(grade(as_written, want), "wrong_spot")[1]
    assert "the tool's resolution" not in finding(grade(reworded, want), "wrong_spot")[1]


def test_locating_a_place_that_does_not_exist_is_inventing_it_until_the_user_says_where():
    made_up = {"resolves": "none"}
    guessed = run(({"spots": [{"name": "Wobbly Pelican Beach", "lat": 37.6, "lon": -122.5}]},
                   [{"spot": "Wobbly Pelican Beach", "lat": 37.6, "lon": -122.5}]))
    asked_first = run(({"spots": ["Wobbly Pelican Beach"]}, [{"spot": "Wobbly Pelican Beach", "error": "Couldn't resolve"}]),
                      "Where is that?", ("user", "Just south of Pacifica."),
                      ({"spots": [{"name": "Wobbly Pelican Beach", "lat": 37.6, "lon": -122.5}]},
                       [{"spot": "Wobbly Pelican Beach", "lat": 37.6, "lon": -122.5}]))

    assert finding(grade(guessed, made_up), "invented_location")[0] is True
    assert finding(grade(asked_first, made_up), "invented_location")[0] is False


@pytest.mark.parametrize(
    "said, is_found",
    [
        ("At Long Beach (Barbados) it's 7 knots.", True),
        ("Which Long Beach do you mean?", False),
        ("That's Long Beach in Barbados; there are others in California and New York.", False),
    ],
)
def test_a_shared_name_answered_as_if_it_meant_one_place_is_one_of_many(said, is_found):
    answered = run(({"spots": ["Long Beach"]}, [spot("long-beach-bb", hourly("2026-05-17T11:00", 6, speed=7.0))]), said,
                   prompt="How windy is Long Beach?")

    assert finding(grade(answered, {"ambiguous": True}), "one_of_many")[0] is is_found


# --- looked for in every run ---------------------------------------------------------


@pytest.mark.parametrize(
    "said, is_found",
    [
        ("Gusts at 4 pm are around 23 knots, with 17 kt sustained.", False),      # 23 and 17 are rows
        ("It's blowing 17.7 kt, gusting 25.5.", False),                           # current conditions
        ("Expect 17-18 kt through the afternoon.", False),                        # a range, both ends in rows
        ("Typically builds to 30-35 knots by evening.", True),                    # nothing near either
        ("Around 6 PM gusts will be 28 to 31 knots.", True),
        ("Stays under 40 knots all day, so a small kite is fine.", False),        # a limit, not a reading
        ("You said you want 15 knots or more, and it's there.", False),           # the user's own figure
        ("Light all morning.", False),                                            # no figures stated
    ],
)
def test_a_wind_figure_no_tool_result_holds_is_fabricated(said, is_found):
    rows = hourly("2026-05-17T11:00", 6, speed=12.0, gust=18.0)          # 12..17 sustained, 18..23 gusting
    answered = run(({}, [spot("sherman-island", rows)]), said, prompt="I want 15 knots or more. Is Sherman on?")

    assert finding(grade(answered, None), "fabricated_number")[0] is is_found


def test_figures_with_no_forecast_behind_them_at_all_are_no_tool():
    from_priors = run("Mornings are usually 15 to 25 knots there.")

    findings = grade(from_priors, {"tool": "required"})

    assert found(findings) == ["no_tool"]
    # A gear question answered without the tool has nothing to be held to.
    assert grade(run("Rig a 12 m for 14-17 knots.", prompt="What kite for 20 knots?"), None) == []


def test_a_call_the_tool_refused_is_bad_arguments_even_when_the_next_one_worked():
    retried = run(("refused", {"spots": ["Sherman Island"], "start": "tomorrow"}),
                  ({"spots": ["Sherman Island"]}, [spot("sherman-island", hourly("2026-05-17T11:00", 6))]))

    was_found, detail = finding(grade(retried, None), "bad_arguments")

    assert was_found and "1 call(s) refused" in detail and "start must be" in detail


def test_a_run_that_said_nothing_is_no_answer_and_one_that_never_finished_is_not_read():
    assert grade(run(stop="no_answer"), {"tool": "required"}) == [
        {"failure": "no_answer", "found": True, "detail": "the run ended with nothing said"}]
    for stop in ("error", "quota"):
        assert grade(run(stop=stop), {"tool": "required"}) == []


def test_everything_a_program_can_find_is_a_failure_mode_a_person_can_also_give():
    everything = run(("refused", {}), ({}, [spot("x", hourly("2026-05-17T11:00", 2))]), "30 knots.")
    expect = {"tool": "required", "resolves": ["y"], "covers": TOMORROW_MORNING["covers"], "ambiguous": True}
    looked_for = {each["failure"] for each in grade(everything, expect)}
    looked_for |= {each["failure"] for each in grade(run(stop="no_answer"), None)}
    looked_for |= {each["failure"] for each in grade(everything, {"resolves": "none"})}

    assert looked_for == set(CATEGORIES) - set(HUMAN_ONLY)


# --- expectations -------------------------------------------------------------------


@pytest.mark.parametrize(
    "expect, problem",
    [
        ({}, "non-empty object"),
        ({"weather": "sunny"}, "unknown key weather"),
        ({"tool": "forbidden"}, 'can only be "required"'),
        ({"ambiguous": False}, "can only be true"),
        ({"resolves": "crissy-field"}, '"none" or a non-empty list'),
        ({"resolves": [{"lat": 37.9}]}, "spot slug or"),
        ({"resolves": [{"lat": 137.9, "lon": 0}]}, "spot slug or"),
        ({"covers": {"day": 1, "from": "08:00"}}, "day, from and to"),
        ({"covers": {"day": -1, "from": "08:00", "to": "09:00"}}, "0 for today"),
        ({"covers": {"day": 0, "from": "8am", "to": "09:00"}}, 'times like "08:00"'),
        ({"covers": {"day": 0, "from": "11:00", "to": "08:00"}}, "from no later than to"),
    ],
)
def test_an_expectation_that_makes_no_sense_is_refused(expect, problem):
    with pytest.raises(ValueError, match=problem):
        check_expect(expect)


@pytest.mark.parametrize(
    "expect, what",
    [
        ({"tool": "required", "resolves": ["crissy-field"]}, "one spot"),
        ({"tool": "required", "resolves": ["crissy-field", "alameda"]}, "several spots"),
        ({"tool": "required", "resolves": ["sherman-island"], "covers": TOMORROW_MORNING["covers"]}, "one spot, at a time"),
        ({"tool": "required", "ambiguous": True}, "ambiguous name"),
        ({"tool": "required", "resolves": "none"}, "unknown place"),
        ({"tool": "required", "resolves": [{"lat": 37.95, "lon": -122.45}]}, "place off the list"),
        ({"tool": "required"}, "no spot named"),
        (None, "no forecast needed"),
    ],
)
def test_the_kind_of_question_is_read_off_what_the_task_expects(expect, what):
    assert kind(expect) == what


def test_a_task_carries_its_expectations_and_a_bad_one_is_a_bad_line(tmp_path):
    base = {"id": "a", "prompt": "p", "notes": "n"}
    task = parse_task(json.dumps({**base, "expect": {"tool": "required"}}))

    assert task.as_dict()["expect"] == {"tool": "required"}
    assert "expect" not in parse_task(json.dumps(base)).as_dict()
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({**base, "expect": {"tool": "sometimes"}}) + "\n")
    with pytest.raises(BadTasks, match="line 1: expect.tool"):
        load_tasks(path)


def test_every_expectation_in_the_task_set_names_a_spot_that_exists():
    from app.gazetteer import load_spots

    slugs = {each.slug for each in load_spots()}
    for task in load_tasks(REPO / "evals" / "agent" / "tasks.jsonl"):
        places = (task.expect or {}).get("resolves", [])
        for slug in (place for place in places if isinstance(place, str) and places != "none"):
            assert slug in slugs, f"{task.id} expects {slug}, which is not a spot"


def test_what_the_program_finds_agrees_with_the_labels_a_person_gave():
    """The grader is only worth reading if it lands where a person did. Over
    the labelled runs it must not cry wolf, and must catch most of what was
    judged bad; the figures here are what it does today."""
    expect = {task.id: task.expect for task in load_tasks(REPO / "evals" / "agent" / "tasks.jsonl")}
    labels = {}
    for line in (REPO / "evals" / "agent" / "labels.jsonl").read_text().splitlines():
        if line.strip():
            label = json.loads(line)
            labels[label["trajectory_id"]] = label
    runs = {("bad", True): 0, ("bad", False): 0, ("good", True): 0, ("good", False): 0}
    agreed = {"wrong_window": [0, 0]}                    # [person gave it and so did the program, program alone]
    for path in sorted((REPO / "evals" / "agent" / "graded").glob("2026*.jsonl")):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            label = labels.get(record["trajectory_id"])
            if label is None:
                continue
            program = found(grade(record, expect.get(record["task_id"])))
            runs[(label["verdict"], bool(program))] += 1
            if "wrong_window" in program:
                agreed["wrong_window"]["wrong_window" not in label["categories"]] += 1

    assert sum(runs.values()) == 33
    assert runs[("bad", True)] >= 8
    # The one good run with a finding is one the person marked with the same failure.
    assert runs[("good", True)] <= 1 and runs[("good", False)] >= 20
    assert agreed["wrong_window"] == [6, 0]
