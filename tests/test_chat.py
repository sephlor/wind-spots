"""The chat page: one exchange, its limits, and what it writes down."""

import asyncio
import json
import logging

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from evals.agent.providers import ToolCall, ToolSpec, Turn
from app.chat import ChatLogUnwritable, ChatPage

RESPONSE = {"forecasts": [{"spot": "Crissy Field", "forecast": {"current": {"wind_speed_kt": 11}}}]}

TOOL = ToolSpec(name="get_wind_forecast", description="Live wind.", input_schema={"type": "object"})


class FakeTool:
    def __init__(self, response=None, raises=None):
        self.calls = []
        self._response = response if response is not None else RESPONSE
        self._raises = raises

    async def __call__(self, ctx=None, **kwargs):
        self.calls.append(kwargs)
        if self._raises:
            raise self._raises
        return self._response


class FakeModel:
    """A provider whose conversations play back scripted turns."""

    model = "fake"

    def __init__(self, *scripts):
        self.scripts = [list(script) for script in scripts]
        self.conversations = []

    def conversation(self, *, system_prompt, tools):
        script = self.scripts.pop(0) if self.scripts else []
        conversation = FakeConversation(script)
        self.conversations.append(conversation)
        return conversation


class FakeConversation:
    def __init__(self, script):
        self.script = script
        self.said = []

    async def say(self, text):
        self.said.append(text)
        return self._next()

    async def give_tool_results(self, results):
        self.said.append(results)
        return self._next()

    def _next(self):
        if not self.script:
            raise RuntimeError("script ran out")
        return self.script.pop(0)


def says(text):
    return Turn(text=text, usage={"input_tokens": 10, "output_tokens": 5})


def wants(**args):
    return Turn(
        text=None,
        tool_calls=[ToolCall(id="call_0", name="get_wind_forecast", args=args)],
        usage={"input_tokens": 10, "output_tokens": 5},
    )


def client(model, tool=None, log_path="off", **kwargs):
    async def tools():
        return [TOOL]

    page = ChatPage(tool or FakeTool(), tools, provider=model, log_path=log_path, **kwargs)
    routes = [
        Route("/chat", page.page, methods=["GET"]),
        Route("/chat/send", page.send, methods=["POST"]),
    ]
    return TestClient(Starlette(routes=routes)), page


def send(http, message, session=None):
    return http.post("/chat/send", json={"message": message, "session": session})


def test_the_page_is_served():
    http, _ = client(FakeModel())

    response = http.get("/chat")

    assert response.status_code == 200
    assert "Wind chat demo" in response.text
    assert "Chats are logged" in response.text
    assert "matched to known locations or geocoded" in response.text
    # What the model did along the way is kept for whoever runs this, not shown.
    assert "get_wind_forecast" not in response.text


def test_a_logged_chat_holds_what_was_typed_and_nothing_about_who_typed_it(tmp_path):
    """The page tells visitors so."""
    log = tmp_path / "chat.jsonl"
    http, _ = client(FakeModel([[says("11 knots.")]]), log_path=str(log))

    http.post(
        "/chat/send",
        json={"message": "is crissy on?", "session": None},
        headers={"User-Agent": "TellTaleBrowser/9", "X-Forwarded-For": "203.0.113.7", "Cookie": "who=someone"},
    )

    written = log.read_text()
    assert "is crissy on?" in written
    for trace in ("TellTaleBrowser", "203.0.113.7", "someone", "testclient"):
        assert trace not in written


def test_a_message_gets_a_reply_and_shows_the_tool_call():
    tool = FakeTool()
    http, _ = client(FakeModel([wants(spots=["Crissy Field"]), says("11 knots, marginal.")]), tool)

    body = send(http, "is crissy on?").json()

    assert body["reply"] == "11 knots, marginal."
    assert body["calls"] == [
        {"name": "get_wind_forecast", "arguments": {"spots": ["Crissy Field"]}, "response": RESPONSE}
    ]
    assert tool.calls == [{"spots": ["Crissy Field"]}]
    assert body["session"]


def test_the_conversation_carries_on_when_its_session_comes_back():
    model = FakeModel([says("Which Long Beach?"), says("Light today.")])
    http, _ = client(model)

    first = send(http, "how's long beach?").json()
    second = send(http, "the New York one", session=first["session"]).json()

    assert second["session"] == first["session"]
    assert second["reply"] == "Light today."
    assert len(model.conversations) == 1
    assert model.conversations[0].said == ["how's long beach?", "the New York one"]


def test_an_unknown_session_starts_a_new_conversation():
    model = FakeModel([says("one")], [says("two")])
    http, _ = client(model)

    send(http, "hi")
    send(http, "hi again", session="not-a-session")

    assert len(model.conversations) == 2


def test_a_tool_that_raises_is_handed_back_to_the_model_not_the_visitor():
    tool = FakeTool(raises=TypeError("unexpected keyword argument 'when'"))
    http, _ = client(FakeModel([wants(when="today"), says("I couldn't look that up.")]), tool)

    body = send(http, "wind?").json()

    assert body["reply"] == "I couldn't look that up."
    assert "TypeError" in body["calls"][0]["response"]["error"]


def test_a_model_that_cannot_be_reached_is_not_a_traceback():
    http, _ = client(FakeModel([]))

    response = send(http, "hi")

    assert response.status_code == 502
    assert response.json()["error"] == "The model could not be reached."


def test_a_conversation_stops_after_its_message_limit(monkeypatch):
    monkeypatch.setattr("app.chat.MAX_MESSAGES", 2)
    model = FakeModel([says("one"), says("two"), says("three")])
    http, _ = client(model)

    session = send(http, "1").json()["session"]
    send(http, "2", session=session)
    third = send(http, "3", session=session)

    assert third.status_code == 429


def test_the_daily_budget_is_shared_across_everyone(monkeypatch):
    monkeypatch.setattr("app.chat.DAILY_MESSAGE_BUDGET", 1)
    http, _ = client(FakeModel([says("one")], [says("two")]))

    assert send(http, "first").status_code == 200
    assert send(http, "second").status_code == 503


def test_old_conversations_are_dropped_when_the_room_runs_out(monkeypatch):
    monkeypatch.setattr("app.chat.MAX_SESSIONS", 1)
    model = FakeModel([says("one")], [says("two")], [says("three")])
    http, page = client(model)

    first = send(http, "hi").json()["session"]
    send(http, "hi")
    assert len(page._sessions) == 1

    # The first session is gone, so its id starts a fresh conversation.
    send(http, "still there?", session=first)
    assert len(model.conversations) == 3


@pytest.mark.parametrize(
    "payload, status",
    [({"message": ""}, 400), ({"message": "x" * 501}, 400), ({"message": 5}, 400), ({}, 400)],
)
def test_a_message_that_is_not_usable_is_refused(payload, status):
    http, _ = client(FakeModel([says("hi")]))

    assert http.post("/chat/send", json=payload).status_code == status


def test_a_form_post_from_another_site_is_refused():
    http, _ = client(FakeModel([says("hi")]))

    response = http.post("/chat/send", data={"message": "hi"})

    assert response.status_code == 415


def test_each_exchange_is_written_as_a_trajectory(tmp_path):
    log = tmp_path / "chat.jsonl"
    http, _ = client(
        FakeModel([wants(spots=["Crissy Field"]), says("11 knots."), says("Anytime.")]),
        log_path=str(log),
    )

    session = send(http, "is crissy on?").json()["session"]
    send(http, "thanks", session=session)

    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [record["task"]["message"] for record in records] == [1, 2]
    assert all(record["task"]["session"] == session for record in records)
    assert [step["type"] for step in records[0]["steps"]] == ["user", "model", "tool_result", "model"]
    assert records[0]["final_answer"] == "11 knots."
    assert records[0]["stop_reason"] == "final_answer"


def test_a_log_that_cannot_be_written_stops_the_page_being_built(tmp_path):
    in_the_way = tmp_path / "not-a-directory"
    in_the_way.write_text("")
    log = in_the_way / "chat.jsonl"

    with pytest.raises(ChatLogUnwritable) as refused:
        client(FakeModel(), log_path=str(log))

    assert str(log) in str(refused.value)
    assert "CHAT_LOG=off" in str(refused.value)


def test_logging_switched_off_is_not_checked_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    http, page = client(FakeModel([says("11 knots.")]), log_path="off")

    assert send(http, "is crissy on?").status_code == 200

    assert list(tmp_path.iterdir()) == []
    assert page.write_failures == 0


def test_a_write_that_fails_is_counted_and_the_visitor_still_gets_a_reply(tmp_path, caplog):
    log = tmp_path / "chat.jsonl"
    http, page = client(FakeModel([says("11 knots."), says("Anytime.")]), log_path=str(log))
    log.unlink()
    log.mkdir()

    with caplog.at_level(logging.WARNING, logger="app.chat"):
        session = send(http, "is crissy on?").json()["session"]
        response = send(http, "thanks", session=session)

    assert response.status_code == 200
    assert response.json()["reply"] == "Anytime."
    assert page.write_failures == 2
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1
    assert str(log) in warnings[0]


def test_the_server_hands_the_page_its_own_tool_list():
    """The page is not an MCP client, so the server passes the tools in."""
    from app.server import _tool_specs

    [spec] = asyncio.run(_tool_specs())

    assert spec.name == "get_wind_forecast"
    assert spec.description
    assert "spots" in spec.input_schema["properties"]


def call_tool(**arguments):
    from app.server import _chat_forecast

    from pydantic_core import to_jsonable_python

    return to_jsonable_python(asyncio.run(_chat_forecast(**arguments)))


def test_json_arguments_are_turned_into_what_the_tool_expects():
    """A connector's arguments are converted by the MCP layer; the page has none."""
    named = call_tool(spots=["Wobbly Pelican Beach"], near={"lat": 37.8, "lon": -122.4})
    as_object = call_tool(spots=[{"name": "Wobbly Pelican Beach", "lat": 37.8, "lon": -122.4}])

    assert "Couldn't resolve" in named["forecasts"][0]["error"]
    assert as_object["forecasts"][0]["spot"] == "Wobbly Pelican Beach"


@pytest.mark.parametrize(
    "arguments, problem",
    [
        ({"spots": []}, "non-empty list"),
        ({"spots": "Crissy Field"}, "non-empty list"),
        ({"spots": ["Crissy Field"], "when": "today"}, "unknown argument(s): when"),
        ({"spots": ["Crissy Field"], "near": 5}, "near must be an object"),
    ],
)
def test_arguments_the_tool_cannot_take_say_why(arguments, problem):
    with pytest.raises(TypeError, match=problem.replace("(", r"\(").replace(")", r"\)")):
        call_tool(**arguments)


def test_a_model_that_says_nothing_tells_the_visitor_so(tmp_path):
    log = tmp_path / "chat.jsonl"
    http, _ = client(FakeModel([says("")]), log_path=str(log))

    body = send(http, "is crissy on?").json()

    assert body["reply"] == "The model didn't answer. Try asking again."
    [record] = [json.loads(line) for line in log.read_text().splitlines()]
    assert record["stop_reason"] == "no_answer"
    assert record["final_answer"] is None


@pytest.fixture
def traffic(tmp_path, monkeypatch):
    """The server's own tool and traffic log, with the network taken out."""
    import app.server as server
    from app.forecast import CurrentConditions, Forecast
    from app.gazetteer import Gazetteer, load_spots
    from app.resolver import Resolver

    async def forecast(client, lat, lon, hours, log, start=None):
        return Forecast(
            current=CurrentConditions(
                time="2026-09-16T14:00", day="Wed", wind_speed_kt=18.0, wind_gusts_kt=24.0,
                wind_direction_deg=270.0, wind_direction_compass="W", temperature_f=62.0,
            ),
            hourly=(),
    available_from="2026-09-16T00:00",
    available_to="2026-09-17T23:00",
        )

    monkeypatch.setattr(server, "RESOLVER", Resolver(Gazetteer(load_spots())))
    monkeypatch.setattr(server, "fetch_forecast", forecast)
    monkeypatch.setattr(server.TRAFFIC_LOG, "path", tmp_path / "traffic.db")
    return server


def test_a_tool_call_is_logged_under_its_conversation_and_the_record_names_the_row(tmp_path, traffic):
    from conftest import rows

    log = tmp_path / "chat.jsonl"
    model = FakeModel(
        [wants(spots=["Crissy Field"]), says("18 knots."), wants(spots=["Crissy Field"]), says("Still 18.")],
        [wants(spots=["Crissy Field"]), says("18 knots.")],
    )
    http, _ = client(model, tool=traffic._chat_forecast, traffic=traffic.TRAFFIC_LOG, log_path=str(log))

    first = send(http, "is crissy on?").json()["session"]
    send(http, "and now?", session=first)
    second = send(http, "is crissy on?").json()["session"]

    calls = rows(tmp_path / "traffic.db", "SELECT id, client_name, session_id FROM get_wind_forecast_calls ORDER BY id")
    assert [(call["client_name"], call["session_id"]) for call in calls] == [
        ("wind-chat-web", first), ("wind-chat-web", first), ("wind-chat-web", second),
    ]
    records = [json.loads(line) for line in log.read_text().splitlines()]
    linked = [step["traffic_call_id"] for record in records for step in record["steps"] if step["type"] == "tool_result"]
    assert linked == [call["id"] for call in calls]


def test_a_call_the_tool_never_saw_names_no_row(tmp_path, traffic):
    log = tmp_path / "chat.jsonl"
    model = FakeModel([wants(spots="Crissy Field"), says("Sorry.")])
    http, _ = client(model, tool=traffic._chat_forecast, traffic=traffic.TRAFFIC_LOG, log_path=str(log))

    send(http, "is crissy on?")

    [record] = [json.loads(line) for line in log.read_text().splitlines()]
    [result] = [step for step in record["steps"] if step["type"] == "tool_result"]
    assert result["is_error"] and result["traffic_call_id"] is None
    assert not (tmp_path / "traffic.db").exists()


def test_with_the_traffic_log_off_the_record_says_so_with_a_null(tmp_path):
    log = tmp_path / "chat.jsonl"
    http, _ = client(FakeModel([wants(spots=["Crissy Field"]), says("11 knots.")]), log_path=str(log))

    send(http, "is crissy on?")

    [record] = [json.loads(line) for line in log.read_text().splitlines()]
    [result] = [step for step in record["steps"] if step["type"] == "tool_result"]
    assert "traffic_call_id" in result and result["traffic_call_id"] is None


class Failing:
    """A provider whose model call fails the way an HTTP client reports it."""

    model = "fake"

    def __init__(self, status):
        self.status = status

    def conversation(self, *, system_prompt, tools):
        return self

    async def say(self, text):
        import httpx

        request = httpx.Request("POST", "https://model.example/v1/chat/completions")
        response = httpx.Response(self.status, request=request, json={"error": {"message": "nope"}})
        response.raise_for_status()


def test_a_model_out_of_quota_is_said_to_be_that_and_not_unreachable(tmp_path, caplog):
    log = tmp_path / "chat.jsonl"
    http, _ = client(Failing(429), log_path=str(log))

    with caplog.at_level(logging.WARNING, logger="app.chat"):
        reply = send(http, "wind at ob now")

    assert reply.status_code == 503
    assert "usage limit" in reply.json()["error"] and "could not be reached" not in reply.json()["error"]
    # The server's own log says so too, with the status the model gave.
    assert any("429" in record.getMessage() for record in caplog.records)


def test_any_other_model_failure_is_still_unreachable(tmp_path):
    http, _ = client(Failing(500), log_path=str(tmp_path / "chat.jsonl"))

    reply = send(http, "wind at ob now")

    assert (reply.status_code, reply.json()["error"]) == (502, "The model could not be reached.")


@pytest.mark.parametrize("status, stop", [(429, "quota"), (500, "error")])
def test_an_exchange_that_failed_is_still_written_down(tmp_path, status, stop):
    """Otherwise the questions asked while the model was down are the ones
    nobody ever gets to read."""
    log = tmp_path / "chat.jsonl"
    http, page = client(Failing(status), log_path=str(log))

    send(http, "wind at ob now")

    [record] = [json.loads(line) for line in log.read_text().splitlines()]
    assert record["stop_reason"] == stop and record["final_answer"] is None
    assert str(status) in record["error"]
    assert [step["text"] for step in record["steps"] if step["type"] == "user"] == ["wind at ob now"]
    assert record["task"]["message"] == 1
    # It did not use up one of the conversation's messages.
    assert all(conversation.messages == 0 for conversation in page._sessions.values())

