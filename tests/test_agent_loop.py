"""The agent loop against the real MCP server, with a scripted stand-in for the model.

No network: the fake provider returns canned turns, and the tasks only use
names that fail to resolve, so the server never fetches a forecast.
"""

import asyncio

from mcp.client import Client

from evals.agent.agent import run_task, tool_payload
from evals.agent.providers import DailyQuotaSpent, ToolCall, Turn
from evals.agent.trajectory import StopReason
from app.server import mcp

UNKNOWN = "Wobbly Pelican Beach"

TASK_WITH_CONTEXT = {
    "id": "t2",
    "prompt": "how's Long Beach?",
    "user_context": "You are in Brooklyn and mean the Long Beach in New York.",
}


def says(text) -> Turn:
    return Turn(text=text, usage={"input_tokens": 100, "output_tokens": 10})


def wants(name, **args) -> Turn:
    return Turn(
        text=None,
        tool_calls=[ToolCall(id="call_0", name=name, args=args)],
        usage={"input_tokens": 100, "output_tokens": 10},
    )


class FakeProvider:
    """Plays back scripted turns and answers, and remembers what it was sent."""

    model = "fake"

    def __init__(self, turns, answers=(), fail_with=None):
        self.turns = list(turns)
        self.answers = list(answers)
        self.sent = []          # what the loop said or handed back
        self.asked = []         # prompts the stand-in user was given
        self.tools = None
        self.fail_with = fail_with

    def conversation(self, *, system_prompt, tools):
        self.system_prompt = system_prompt
        self.tools = tools
        return self

    async def say(self, text):
        self.sent.append(("say", text))
        return self._next()

    async def give_tool_results(self, results):
        self.sent.append(("tools", results))
        return self._next()

    async def ask(self, *, system_prompt, prompt):
        self.asked.append(prompt)
        if not self.answers:
            raise RuntimeError("no answers left")
        return self.answers.pop(0)

    def _next(self) -> Turn:
        if self.fail_with is not None:
            raise self.fail_with
        if not self.turns:
            raise RuntimeError("script ran out")
        return self.turns.pop(0)


def run(fake, max_turns=6, max_user_turns=0, task=None):
    async def go():
        async with Client(mcp) as client:
            return await run_task(
                task or {"id": "t1", "prompt": f"wind at {UNKNOWN}?"},
                provider=fake,
                mcp_client=client,
                max_turns=max_turns,
                max_user_turns=max_user_turns,
            )

    return asyncio.run(go())


def test_a_run_is_given_the_prompt_the_chat_page_serves():
    from app.chat import SYSTEM_PROMPT

    trajectory = run(FakeProvider([says("Which spot?")]))

    assert trajectory.system_prompt == SYSTEM_PROMPT


def test_a_tool_call_then_an_answer_is_recorded_step_by_step():
    fake = FakeProvider([wants("get_wind_forecast", spots=[UNKNOWN]), says("I couldn't find that spot.")])

    trajectory = run(fake)

    assert trajectory.stop_reason is StopReason.FINAL_ANSWER
    assert trajectory.final_answer == "I couldn't find that spot."
    assert [step["type"] for step in trajectory.steps] == ["user", "model", "tool_result", "model"]
    assert trajectory.tool_calls == [
        {"id": "call_0", "name": "get_wind_forecast", "args": {"spots": [UNKNOWN]}}
    ]
    result = trajectory.steps[2]
    assert result["is_error"] is False
    assert "Couldn't resolve" in result["result"]["forecasts"][0]["error"]
    assert trajectory.usage == {"input_tokens": 200, "output_tokens": 20}


def test_the_model_is_given_the_tools_as_mcp_publishes_them_and_gets_the_result_back():
    fake = FakeProvider([wants("get_wind_forecast", spots=[UNKNOWN]), says("done")])

    run(fake)

    [tool] = fake.tools
    assert tool.name == "get_wind_forecast"
    assert "spots" in tool.input_schema["properties"]
    kind, results = fake.sent[1]
    assert kind == "tools"
    assert results[0].payload["forecasts"][0]["spot"] == UNKNOWN
    assert results[0].is_error is False


def test_a_run_that_keeps_calling_tools_stops_at_max_turns():
    fake = FakeProvider([wants("get_wind_forecast", spots=[UNKNOWN]) for _ in range(2)])

    trajectory = run(fake, max_turns=2)

    assert trajectory.stop_reason is StopReason.MAX_TURNS
    assert trajectory.final_answer is None
    assert len(trajectory.tool_calls) == 2


def test_a_tool_that_does_not_exist_comes_back_as_an_error_the_model_can_see():
    fake = FakeProvider([wants("get_tide_table", spot="Crissy"), says("sorry")])

    trajectory = run(fake)

    assert trajectory.steps[2]["is_error"] is True
    assert trajectory.stop_reason is StopReason.FINAL_ANSWER


def test_a_model_api_failure_is_recorded_not_raised():
    trajectory = run(FakeProvider([]))

    assert trajectory.stop_reason is StopReason.ERROR
    assert "script ran out" in trajectory.error
    assert trajectory.steps == [{"type": "user", "text": f"wind at {UNKNOWN}?", "simulated": False}]


def test_a_spent_daily_quota_ends_the_run_with_its_own_stop_reason():
    trajectory = run(FakeProvider([], fail_with=DailyQuotaSpent("RequestsPerDay: gone")))

    assert trajectory.stop_reason is StopReason.QUOTA
    assert "PerDay" in trajectory.error


def test_tool_payload_wraps_non_object_results():
    class Result:
        structured_content = None
        is_error = False
        content = [type("Block", (), {"type": "text", "text": "hi"})()]

    assert tool_payload(Result()) == (False, {"result": "hi"})


def test_the_stand_in_user_answers_a_question_and_the_agent_carries_on():
    fake = FakeProvider(
        [
            says("Which Long Beach do you mean?"),
            wants("get_wind_forecast", spots=["Long Beach"]),
            says("Long Beach NY is light today."),
        ],
        answers=["I'm in Brooklyn, the New York one.", "DONE"],
    )

    trajectory = run(fake, max_user_turns=3, task=TASK_WITH_CONTEXT)

    assert [(step["type"], step.get("simulated")) for step in trajectory.steps] == [
        ("user", False),
        ("model", None),
        ("user", True),
        ("model", None),
        ("tool_result", None),
        ("model", None),
    ]
    assert trajectory.steps[2]["text"] == "I'm in Brooklyn, the New York one."
    assert trajectory.final_answer == "Long Beach NY is light today."
    assert trajectory.stop_reason is StopReason.FINAL_ANSWER


def test_a_conversation_that_keeps_going_stops_at_max_user_turns():
    fake = FakeProvider([says("Which one?")] * 4, answers=["the NY one"] * 4)

    trajectory = run(fake, max_turns=8, max_user_turns=2, task=TASK_WITH_CONTEXT)

    assert trajectory.stop_reason is StopReason.MAX_USER_TURNS
    assert len([step for step in trajectory.steps if step.get("simulated")]) == 2


def test_the_stand_in_user_is_shown_the_words_only_and_what_it_knows():
    fake = FakeProvider(
        [wants("get_wind_forecast", spots=["Long Beach"]), says("Which Long Beach?")],
        answers=["DONE"],
    )

    run(fake, max_user_turns=3, task=TASK_WITH_CONTEXT)

    [prompt] = fake.asked
    assert "You are in Brooklyn" in prompt
    assert "Assistant: Which Long Beach?" in prompt
    assert "get_wind_forecast" not in prompt


def test_a_sign_off_at_the_end_of_a_message_still_gets_an_answer():
    fake = FakeProvider(
        [says("Gusts to 14 knots at 6pm."), says("Marginal on a twin tip.")],
        answers=["Is that enough for a 12m kite? DONE"],
    )

    trajectory = run(fake, max_user_turns=3, task=TASK_WITH_CONTEXT)

    assert trajectory.steps[2]["text"] == "Is that enough for a 12m kite?"
    assert trajectory.final_answer == "Marginal on a twin tip."
    assert trajectory.stop_reason is StopReason.FINAL_ANSWER
    # The conversation ends there: the stand-in user is not asked again.
    assert len(fake.asked) == 1


def test_a_sign_off_on_its_own_ends_the_conversation():
    fake = FakeProvider([says("Gusts to 14 knots.")], answers=["done."])

    trajectory = run(fake, max_user_turns=3, task=TASK_WITH_CONTEXT)

    assert [step["type"] for step in trajectory.steps] == ["user", "model"]
    assert trajectory.stop_reason is StopReason.FINAL_ANSWER


def test_a_reply_with_no_words_and_no_tool_call_is_not_an_answer():
    fake = FakeProvider([says(""), says("  ")])

    trajectory = run(fake, max_user_turns=3, task=TASK_WITH_CONTEXT)

    assert trajectory.stop_reason is StopReason.NO_ANSWER
    assert trajectory.final_answer is None
    # It stops there: the stand-in user has nothing to reply to.
    assert len(fake.asked) == 0


def test_a_run_remembers_the_recording_it_was_given():
    fake = FakeProvider([says("11 knots.")])

    async def go():
        async with Client(mcp) as client:
            return await run_task(
                {"id": "t1", "prompt": "wind?"},
                provider=fake,
                mcp_client=client,
                max_user_turns=0,
                forecasts={"name": "bay-afternoon", "recorded_at": "2026-10-07T22:00:00Z", "spots": 30},
            )

    trajectory = asyncio.run(go())

    assert trajectory.to_dict()["forecasts"]["name"] == "bay-afternoon"
