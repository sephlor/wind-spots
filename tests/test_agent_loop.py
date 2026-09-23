"""The agent loop against the real MCP server, with a scripted stand-in for Gemini.

No network: the fake model returns canned responses, and the tasks only use
names that fail to resolve, so the server never fetches a forecast.
"""

import asyncio

import pytest

types = pytest.importorskip("google.genai.types")

from google.genai import errors  # noqa: E402
from mcp.client import Client  # noqa: E402

from agent_evals.agent import QUOTA_WAITS, quota_violation, run_task, tool_payload  # noqa: E402
from agent_evals.trajectory import StopReason  # noqa: E402
from app.server import mcp  # noqa: E402

UNKNOWN = "Wobbly Pelican Beach"


def reply(*parts, prompt_tokens=100, output_tokens=10):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt_tokens, candidates_token_count=output_tokens
        ),
    )


def call(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


class FakeGemini:
    """Plays back scripted responses and remembers what it was sent."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []
        self.aio = self
        self.models = self

    async def generate_content(self, *, model, contents, config):
        self.requests.append({"contents": list(contents), "config": config})
        if not self._responses:
            raise RuntimeError("script ran out")
        return self._responses.pop(0)


def run(fake, max_turns=6, max_user_turns=0, task=None):
    async def go():
        async with Client(mcp) as client:
            return await run_task(
                task or {"id": "t1", "prompt": f"wind at {UNKNOWN}?"},
                model_client=fake,
                model="fake",
                mcp_client=client,
                max_turns=max_turns,
                max_user_turns=max_user_turns,
            )

    return asyncio.run(go())


def test_a_tool_call_then_an_answer_is_recorded_step_by_step():
    fake = FakeGemini(
        [
            reply(call("get_wind_forecast", spots=[UNKNOWN])),
            reply(types.Part(text="I couldn't find that spot.")),
        ]
    )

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


def test_the_model_sees_the_tool_as_mcp_publishes_it_and_gets_the_result_back():
    fake = FakeGemini(
        [reply(call("get_wind_forecast", spots=[UNKNOWN])), reply(types.Part(text="done"))]
    )

    run(fake)

    [declaration] = fake.requests[0]["config"].tools[0].function_declarations
    assert declaration.name == "get_wind_forecast"
    assert "spots" in declaration.parameters_json_schema["properties"]
    function_response = fake.requests[1]["contents"][-1].parts[0].function_response
    assert function_response.name == "get_wind_forecast"
    assert function_response.response["forecasts"][0]["spot"] == UNKNOWN


def test_a_run_that_keeps_calling_tools_stops_at_max_turns():
    fake = FakeGemini([reply(call("get_wind_forecast", spots=[UNKNOWN])) for _ in range(2)])

    trajectory = run(fake, max_turns=2)

    assert trajectory.stop_reason is StopReason.MAX_TURNS
    assert trajectory.final_answer is None
    assert len(trajectory.tool_calls) == 2


def test_a_tool_that_does_not_exist_comes_back_as_an_error_the_model_can_see():
    fake = FakeGemini([reply(call("get_tide_table", spot="Crissy")), reply(types.Part(text="sorry"))])

    trajectory = run(fake)

    assert trajectory.steps[2]["is_error"] is True
    assert trajectory.stop_reason is StopReason.FINAL_ANSWER


def test_a_model_api_failure_is_recorded_not_raised():
    trajectory = run(FakeGemini([]))

    assert trajectory.stop_reason is StopReason.ERROR
    assert "script ran out" in trajectory.error
    assert trajectory.steps == [{"type": "user", "text": f"wind at {UNKNOWN}?", "simulated": False}]


def test_tool_payload_wraps_non_object_results():
    class Result:
        structured_content = None
        is_error = False
        content = [type("Block", (), {"type": "text", "text": "hi"})()]

    assert tool_payload(Result()) == (False, {"result": "hi"})


def quota_error(quota_id, retry_delay="20s"):
    return errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "message": "You exceeded your current quota.",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": quota_id, "quotaValue": "20"}],
                    },
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay},
                ],
            }
        },
    )


class FailingGemini(FakeGemini):
    """Raises the given exceptions in order, then falls back to the scripted responses."""

    def __init__(self, failures, responses=()):
        super().__init__(responses)
        self._failures = list(failures)

    async def generate_content(self, *, model, contents, config):
        if self._failures:
            self.requests.append({"contents": list(contents), "config": config})
            raise self._failures.pop(0)
        return await super().generate_content(model=model, contents=contents, config=config)


def run_with_sleep(fake):
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    async def go():
        async with Client(mcp) as client:
            return await run_task(
                {"id": "t1", "prompt": "wind?"},
                model_client=fake,
                model="fake",
                mcp_client=client,
                max_user_turns=0,
                sleep=sleep,
            )

    return asyncio.run(go()), slept


def test_a_per_day_quota_stops_the_task_without_waiting():
    fake = FailingGemini([quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier")])

    trajectory, slept = run_with_sleep(fake)

    assert trajectory.stop_reason is StopReason.QUOTA
    assert "PerDay" in trajectory.error
    assert slept == []
    assert len(fake.requests) == 1


def test_a_per_minute_quota_is_waited_out_and_the_task_continues():
    fake = FailingGemini(
        [quota_error("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "20s")],
        [reply(types.Part(text="light and variable"))],
    )

    trajectory, slept = run_with_sleep(fake)

    assert trajectory.stop_reason is StopReason.FINAL_ANSWER
    assert slept == [21.0]


def test_a_per_minute_quota_that_never_clears_ends_as_an_error():
    fake = FailingGemini([quota_error("GenerateRequestsPerMinutePerProjectPerModel-FreeTier")] * 9)

    trajectory, slept = run_with_sleep(fake)

    assert trajectory.stop_reason is StopReason.ERROR
    assert "429" in trajectory.error
    assert len(slept) == QUOTA_WAITS
    assert len(fake.requests) == QUOTA_WAITS + 1


def test_quota_violation_reads_the_id_and_delay_from_anywhere_in_the_payload():
    assert quota_violation(quota_error("SomeQuota-FreeTier", "7.5s")) == ("SomeQuota-FreeTier", 7.5)
    assert quota_violation(errors.ClientError(429, {"error": {"message": "no details"}})) == (None, None)


TASK_WITH_CONTEXT = {
    "id": "t2",
    "prompt": "how's Long Beach?",
    "user_context": "You are in Brooklyn and mean the Long Beach in New York.",
}


def test_the_stand_in_user_answers_a_question_and_the_agent_carries_on():
    fake = FakeGemini(
        [
            reply(types.Part(text="Which Long Beach do you mean?")),
            reply(types.Part(text="I'm in Brooklyn, the New York one.")),  # the stand-in user
            reply(call("get_wind_forecast", spots=["Long Beach"])),
            reply(types.Part(text="Long Beach NY is light today.")),
            reply(types.Part(text="DONE")),  # the stand-in user again
        ]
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
    fake = FakeGemini([reply(types.Part(text="Which one?")), reply(types.Part(text="the NY one"))] * 4)

    trajectory = run(fake, max_turns=8, max_user_turns=2, task=TASK_WITH_CONTEXT)

    assert trajectory.stop_reason is StopReason.MAX_USER_TURNS
    assert len([step for step in trajectory.steps if step.get("simulated")]) == 2


def test_the_stand_in_user_is_shown_the_words_only_and_what_it_knows():
    fake = FakeGemini(
        [
            reply(call("get_wind_forecast", spots=["Long Beach"])),
            reply(types.Part(text="Which Long Beach?")),
            reply(types.Part(text="DONE")),
        ]
    )

    run(fake, max_user_turns=3, task=TASK_WITH_CONTEXT)

    prompt = fake.requests[-1]["contents"][0].parts[0].text
    assert "You are in Brooklyn" in prompt
    assert "Assistant: Which Long Beach?" in prompt
    assert "get_wind_forecast" not in prompt
    assert fake.requests[-1]["config"].tools is None


def test_a_sign_off_at_the_end_of_a_message_still_gets_an_answer():
    fake = FakeGemini(
        [
            reply(types.Part(text="Gusts to 14 knots at 6pm.")),
            reply(types.Part(text="Is that enough for a 12m kite? DONE")),  # the stand-in user
            reply(types.Part(text="Marginal on a twin tip.")),
        ]
    )

    trajectory = run(fake, max_user_turns=3, task=TASK_WITH_CONTEXT)

    assert trajectory.steps[2]["text"] == "Is that enough for a 12m kite?"
    assert trajectory.final_answer == "Marginal on a twin tip."
    assert trajectory.stop_reason is StopReason.FINAL_ANSWER
    # The conversation ends there: the stand-in user is not asked again.
    assert len(fake.requests) == 3


def test_a_sign_off_on_its_own_ends_the_conversation():
    fake = FakeGemini(
        [reply(types.Part(text="Gusts to 14 knots.")), reply(types.Part(text="done."))]
    )

    trajectory = run(fake, max_user_turns=3, task=TASK_WITH_CONTEXT)

    assert [step["type"] for step in trajectory.steps] == ["user", "model"]
    assert trajectory.stop_reason is StopReason.FINAL_ANSWER
