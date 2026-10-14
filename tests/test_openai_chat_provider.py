"""The OpenAI-compatible provider, driven by a mock transport."""

import asyncio
import json

import httpx
import pytest

from evals.agent.openai_chat import OpenAIChatProvider
from evals.agent.providers import ToolResult, ToolSpec

TOOL = ToolSpec(
    name="get_wind_forecast",
    description="Live wind for a spot.",
    input_schema={"type": "object", "properties": {"spots": {"type": "array"}}, "required": ["spots"]},
)


def answer(content=None, tool_calls=None, prompt_tokens=100, completion_tokens=10):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def call(name, arguments, call_id="call_abc"):
    return [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}]


def provider(*payloads, api_key=None):
    """A provider whose endpoint replies with each payload in turn, and the requests it got."""
    sent = []
    remaining = list(payloads)

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append({"url": str(request.url), "body": json.loads(request.content), "headers": request.headers})
        payload = remaining.pop(0)
        if isinstance(payload, int):
            return httpx.Response(payload, json={"error": {"message": "nope"}})
        return httpx.Response(200, json=payload)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return (
        OpenAIChatProvider("qwen3:4b", base_url="http://localhost:11434/v1", api_key=api_key, client=client),
        sent,
    )


def test_a_tool_call_becomes_a_turn_and_its_result_goes_back_by_id():
    model, sent = provider(
        answer(tool_calls=call("get_wind_forecast", '{"spots": ["OB"]}')),
        answer(content="11 knots."),
    )
    conversation = model.conversation(system_prompt="be brief", tools=[TOOL])

    turn = asyncio.run(conversation.say("wind at OB?"))
    assert turn.text is None
    assert [(c.id, c.name, c.args) for c in turn.tool_calls] == [
        ("call_abc", "get_wind_forecast", {"spots": ["OB"]})
    ]
    assert turn.usage == {"input_tokens": 100, "output_tokens": 10}

    answered = asyncio.run(
        conversation.give_tool_results(
            [ToolResult(call=turn.tool_calls[0], is_error=False, payload={"forecasts": []})]
        )
    )
    assert answered.text == "11 knots."

    messages = sent[1]["body"]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[0]["content"].startswith("be brief")
    assert messages[3]["tool_call_id"] == "call_abc"
    assert json.loads(messages[3]["content"]) == {"forecasts": []}


def test_the_tool_schema_is_passed_through_untouched():
    model, sent = provider(answer(content="hi"))

    asyncio.run(model.conversation(system_prompt="", tools=[TOOL]).say("hello"))

    [tool] = sent[0]["body"]["tools"]
    assert tool["function"]["parameters"] == TOOL.input_schema
    assert sent[0]["body"]["tool_choice"] == "auto"
    # No temperature unless one was asked for: pinning it silently made every
    # repeat run identical, so --samples measured nothing.
    assert "temperature" not in sent[0]["body"]
    assert sent[0]["url"] == "http://localhost:11434/v1/chat/completions"


def test_arguments_that_are_not_valid_json_become_an_empty_call():
    model, _ = provider(answer(tool_calls=call("get_wind_forecast", "{spots: OB")))

    turn = asyncio.run(model.conversation(system_prompt="", tools=[TOOL]).say("wind?"))

    assert turn.tool_calls[0].args == {}


def test_arguments_already_parsed_are_kept():
    model, _ = provider(answer(tool_calls=call("get_wind_forecast", {"spots": ["OB"]})))

    turn = asyncio.run(model.conversation(system_prompt="", tools=[TOOL]).say("wind?"))

    assert turn.tool_calls[0].args == {"spots": ["OB"]}


def test_ask_sends_no_tools_and_returns_the_words():
    model, sent = provider(answer(content="  the NY one  "))

    assert asyncio.run(model.ask(system_prompt="be a person", prompt="which one?")) == "the NY one"
    assert "tools" not in sent[0]["body"]
    assert [m["role"] for m in sent[0]["body"]["messages"]] == ["system", "user"]


def test_an_api_key_is_sent_when_there_is_one():
    model, sent = provider(answer(content="hi"), api_key="secret")

    asyncio.run(model.ask(system_prompt="", prompt="hi"))

    assert sent[0]["headers"]["authorization"] == "Bearer secret"


def test_an_error_status_raises():
    model, _ = provider(500)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(model.ask(system_prompt="", prompt="hi"))


def test_the_system_prompt_is_sent_as_written():
    """Whatever a run recorded as its system prompt is what the model was given.

    A provider that quietly appends to it makes every trajectory's
    system_prompt field a near-miss, and the graded run no longer says what
    the model was actually told.
    """
    model, sent = provider(answer(content="hi"), answer(content="hi"))

    asyncio.run(model.conversation(system_prompt="be brief", tools=[TOOL]).say("hello"))
    asyncio.run(model.ask(system_prompt="be a person", prompt="which one?"))

    assert sent[0]["body"]["messages"][0]["content"] == "be brief"
    assert sent[1]["body"]["messages"][0]["content"] == "be a person"


def test_a_temperature_is_sent_when_one_is_set():
    sent = []

    def handle(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=answer(content="hi"))

    model = OpenAIChatProvider(
        "qwen2.5:7b-instruct",
        temperature=0.7,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )

    asyncio.run(model.ask(system_prompt="", prompt="hi"))

    assert sent[0]["temperature"] == 0.7
