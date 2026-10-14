"""The Gemini provider, driven by a scripted stand-in for the SDK client."""

import asyncio

import pytest

pytest.importorskip("google.genai")

from google.genai import errors, types  # noqa: E402

from evals.agent.gemini import QUOTA_WAITS, GeminiProvider, quota_violation  # noqa: E402
from evals.agent.providers import DailyQuotaSpent, ToolResult, ToolSpec  # noqa: E402

TOOL = ToolSpec(
    name="get_wind_forecast",
    description="Live wind for a spot.",
    input_schema={"type": "object", "properties": {"spots": {"type": "array"}}, "required": ["spots"]},
)


def reply(*parts, prompt_tokens=100, output_tokens=10, thoughts=0):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            thoughts_token_count=thoughts,
        ),
    )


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


class FakeClient:
    """Answers generate_content from a script, and remembers every request."""

    def __init__(self, responses, failures=()):
        self._responses = list(responses)
        self._failures = list(failures)
        self.requests = []
        self.aio = self
        self.models = self

    async def generate_content(self, *, model, contents, config):
        self.requests.append({"model": model, "contents": list(contents), "config": config})
        if self._failures:
            raise self._failures.pop(0)
        if not self._responses:
            raise RuntimeError("script ran out")
        return self._responses.pop(0)


def provider(client, slept=None):
    async def sleep(seconds):
        (slept if slept is not None else []).append(seconds)

    return GeminiProvider(client, model="fake-model", sleep=sleep)


def test_the_tool_schema_is_passed_through_untouched():
    client = FakeClient([reply(types.Part(text="hi"))])
    conversation = provider(client).conversation(system_prompt="be brief", tools=[TOOL])

    asyncio.run(conversation.say("hello"))

    config = client.requests[0]["config"]
    [declaration] = config.tools[0].function_declarations
    assert declaration.parameters_json_schema == TOOL.input_schema
    assert config.system_instruction == "be brief"
    assert config.automatic_function_calling.disable is True


def test_a_tool_call_becomes_a_turn_and_its_result_goes_back_by_name():
    call = types.Part(function_call=types.FunctionCall(name="get_wind_forecast", args={"spots": ["OB"]}))
    client = FakeClient([reply(call), reply(types.Part(text="11 knots."))])
    conversation = provider(client).conversation(system_prompt="", tools=[TOOL])

    turn = asyncio.run(conversation.say("wind at OB?"))
    assert turn.text is None
    assert [(c.name, c.args) for c in turn.tool_calls] == [("get_wind_forecast", {"spots": ["OB"]})]
    assert turn.usage == {"input_tokens": 100, "output_tokens": 10}

    answer = asyncio.run(
        conversation.give_tool_results(
            [ToolResult(call=turn.tool_calls[0], is_error=False, payload={"forecasts": []})]
        )
    )
    assert answer.text == "11 knots."
    sent = client.requests[1]["contents"][-1].parts[0].function_response
    assert sent.name == "get_wind_forecast"
    assert sent.response == {"forecasts": []}


def test_thinking_is_left_out_of_the_words_but_counted_as_output():
    client = FakeClient(
        [reply(types.Part(text="thinking...", thought=True), types.Part(text="11 knots."), thoughts=40)]
    )
    conversation = provider(client).conversation(system_prompt="", tools=[TOOL])

    turn = asyncio.run(conversation.say("wind?"))

    assert turn.text == "11 knots."
    assert turn.usage == {"input_tokens": 100, "output_tokens": 50}


def test_a_blocked_response_raises_rather_than_returning_an_empty_turn():
    client = FakeClient([types.GenerateContentResponse(candidates=[])])
    conversation = provider(client).conversation(system_prompt="", tools=[TOOL])

    with pytest.raises(RuntimeError, match="no content"):
        asyncio.run(conversation.say("wind?"))


def test_ask_sends_no_tools_and_returns_the_words():
    client = FakeClient([reply(types.Part(text="  the NY one  "))])

    answer = asyncio.run(provider(client).ask(system_prompt="be a person", prompt="which one?"))

    assert answer == "the NY one"
    assert client.requests[0]["config"].tools is None


def test_a_per_day_quota_stops_at_once_without_waiting():
    slept = []
    client = FakeClient([], failures=[quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier")])

    with pytest.raises(DailyQuotaSpent, match="PerDay"):
        asyncio.run(provider(client, slept).ask(system_prompt="", prompt="hi"))

    assert slept == []
    assert len(client.requests) == 1


def test_a_per_minute_quota_is_waited_out_then_the_call_goes_through():
    slept = []
    client = FakeClient(
        [reply(types.Part(text="ok"))],
        failures=[quota_error("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "20s")],
    )

    assert asyncio.run(provider(client, slept).ask(system_prompt="", prompt="hi")) == "ok"
    assert slept == [21.0]


def test_a_per_minute_quota_that_never_clears_gives_up():
    slept = []
    client = FakeClient([], failures=[quota_error("GenerateRequestsPerMinute-FreeTier")] * 9)

    with pytest.raises(errors.ClientError):
        asyncio.run(provider(client, slept).ask(system_prompt="", prompt="hi"))

    assert len(slept) == QUOTA_WAITS
    assert len(client.requests) == QUOTA_WAITS + 1


def test_quota_violation_reads_the_id_and_delay_from_anywhere_in_the_payload():
    assert quota_violation(quota_error("SomeQuota-FreeTier", "7.5s")) == ("SomeQuota-FreeTier", 7.5)
    assert quota_violation(errors.ClientError(429, {"error": {"message": "no details"}})) == (None, None)


def test_a_temperature_is_passed_through_when_one_is_set():
    client = FakeClient([reply(types.Part(text="hi")), reply(types.Part(text="hi"))])
    model = GeminiProvider(client, model="fake-model", temperature=0.7)

    asyncio.run(model.conversation(system_prompt="", tools=[TOOL]).say("hello"))
    asyncio.run(model.ask(system_prompt="", prompt="hello"))

    assert [request["config"].temperature for request in client.requests] == [0.7, 0.7]


def test_no_temperature_is_sent_unless_one_is_set():
    client = FakeClient([reply(types.Part(text="hi"))])

    asyncio.run(provider(client).conversation(system_prompt="", tools=[TOOL]).say("hello"))

    assert client.requests[0]["config"].temperature is None


def test_a_turn_says_how_many_attempts_it_took_and_how_long_it_waited():
    slept = []
    call = types.Part(function_call=types.FunctionCall(name="get_wind_forecast", args={}))
    client = FakeClient(
        [reply(call)],
        failures=[quota_error("GenerateRequestsPerMinute-FreeTier", "20s")],
    )
    conversation = provider(client, slept).conversation(system_prompt="", tools=[TOOL])

    turn = asyncio.run(conversation.say("wind?"))

    assert turn.timing.attempts == 2
    assert turn.timing.waited_ms == 21000
    assert turn.timing.duration_ms >= 0
