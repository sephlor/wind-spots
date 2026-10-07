"""Any server that speaks the OpenAI chat-completions API, behind the provider interface.

That covers a model running locally under Ollama (the default base URL here)
and the hosted services that copy the same shape. Nothing in it is specific to
one of them, so the same code answers "does this work on my laptop" and "does
this work somewhere with real hardware".

The conversation is the message list the API expects. An assistant message is
kept exactly as it came back, tool calls included, because that is what the
server wants to see again on the next call.
"""

import json
import os
import time

import httpx

from agent_evals.providers import (
    Conversation,
    Timing,
    ToolCall,
    ToolResult,
    ToolSpec,
    Turn,
    usage_of,
)

# Ollama serves the OpenAI-compatible API here.
DEFAULT_BASE_URL = "http://localhost:11434/v1"

# A local model on a laptop can take a while to answer a long prompt.
DEFAULT_TIMEOUT = 300.0


def _tools(tools: list[ToolSpec]) -> list[dict]:
    """The tools as this API declares them, input schemas passed through untouched."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        for tool in tools
    ]


def _arguments(raw) -> dict:
    """A tool call's arguments, which arrive as a JSON string from most servers.

    Malformed JSON is left as an empty call rather than raised: the tool will
    reject it, and the model gets to see that it did, which is the behavior
    worth recording.
    """
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


class OpenAIChatProvider:
    """A chat-completions endpoint as a provider."""

    def __init__(
        self,
        model: str,  # temperature=None leaves it to the server, which is what makes repeat runs differ
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        temperature: float | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.temperature = temperature
        self._client = client

    def conversation(self, *, system_prompt: str, tools: list[ToolSpec]) -> Conversation:
        return OpenAIChatConversation(self, system_prompt=system_prompt, tools=_tools(tools))

    async def ask(self, *, system_prompt: str, prompt: str) -> str:
        message, _, _ = await self.complete(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        )
        return (message.get("content") or "").strip()

    async def complete(self, messages: list[dict], tools: list[dict] | None = None):
        """One call. Returns (assistant message, usage, timing)."""
        started = time.monotonic()
        body = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

        if self._client is not None:
            response = await self._client.post(
                f"{self.base_url}/chat/completions", json=body, headers=headers
            )
        else:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions", json=body, headers=headers
                )
        response.raise_for_status()
        payload = response.json()

        choices = payload.get("choices") or []
        if not choices:
            raise RuntimeError(f"model returned no choices ({payload.get('error') or payload})")
        usage = payload.get("usage") or {}
        return (
            choices[0]["message"],
            usage_of(usage.get("prompt_tokens"), usage.get("completion_tokens")),
            Timing(duration_ms=int((time.monotonic() - started) * 1000)),
        )


class OpenAIChatConversation:
    """The message list the API expects, kept as it came back."""

    def __init__(self, provider: OpenAIChatProvider, *, system_prompt: str, tools: list[dict]):
        self._provider = provider
        self._tools = tools
        self._messages: list[dict] = [{"role": "system", "content": system_prompt}]

    async def say(self, text: str) -> Turn:
        self._messages.append({"role": "user", "content": text})
        return await self._reply()

    async def give_tool_results(self, results: list[ToolResult]) -> Turn:
        for result in results:
            self._messages.append(
                {
                    "role": "tool",
                    "tool_call_id": result.call.id,
                    "name": result.call.name,
                    "content": json.dumps(result.payload),
                }
            )
        return await self._reply()

    async def _reply(self) -> Turn:
        message, usage, timing = await self._provider.complete(self._messages, self._tools)
        self._messages.append(message)
        calls = [
            ToolCall(
                id=call.get("id") or f"call_{index}",
                name=call["function"]["name"],
                args=_arguments(call["function"].get("arguments")),
            )
            for index, call in enumerate(message.get("tool_calls") or [])
        ]
        return Turn(text=(message.get("content") or None), tool_calls=calls, usage=usage, timing=timing)
