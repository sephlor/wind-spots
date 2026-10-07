"""Gemini, behind the provider interface.

Two things here are Gemini's own and stay here. The conversation is kept as
Gemini's `Content` objects rather than rebuilt from the trajectory, because
they carry thought signatures the model expects back on the next call. And a
429 is read rather than retried blindly: it means either "too fast" or "nothing
left today", and only a `quotaId` buried in the error details says which.
"""

import asyncio
import re
import time

from google.genai import errors, types

from evals.agent.providers import (
    Conversation,
    DailyQuotaSpent,
    Timing,
    ToolCall,
    ToolResult,
    ToolSpec,
    Turn,
    usage_of,
)

# How many times to wait out a per-minute quota before giving up on a task.
QUOTA_WAITS = 3

# A little longer than the wait the API asks for, so the window has really passed.
QUOTA_WAIT_MARGIN = 1.0


def quota_violation(exc: errors.APIError) -> tuple[str | None, float | None]:
    """The quota id and the retry delay a 429 carries, wherever they sit in the payload.

    The delay is meaningless for a per-day quota: the same response carries
    values between 0s and a minute while the quota lasts until the day rolls
    over.
    """
    quota_id: str | None = None
    delay: float | None = None

    def walk(node) -> None:
        nonlocal quota_id, delay
        if isinstance(node, dict):
            if quota_id is None and isinstance(node.get("quotaId"), str):
                quota_id = node["quotaId"]
            if delay is None and isinstance(node.get("retryDelay"), str):
                if match := re.fullmatch(r"(\d+(?:\.\d+)?)s", node["retryDelay"]):
                    delay = float(match.group(1))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(exc.details)
    return quota_id, delay


def _tool_config(tools: list[ToolSpec]) -> list[types.Tool]:
    """The tools as Gemini declares them, input schemas passed through untouched."""
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description,
                    parameters_json_schema=tool.input_schema,
                )
                for tool in tools
            ]
        )
    ]


def _usage(response) -> dict[str, int]:
    """Tokens for one call. Thinking is billed as output, so it counts as output."""
    meta = response.usage_metadata
    if meta is None:
        return usage_of(0, 0)
    return usage_of(
        meta.prompt_token_count,
        (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0),
    )


def _spoken(parts) -> str:
    """The words in a reply, leaving out any thinking."""
    return "".join(part.text for part in parts or [] if part.text and not part.thought)


class GeminiProvider:
    """Gemini (google-genai) as a provider."""

    def __init__(self, client, model: str, temperature: float | None = None, sleep=asyncio.sleep):
        self.client = client
        self.model = model
        self.temperature = temperature
        self._sleep = sleep

    def conversation(self, *, system_prompt: str, tools: list[ToolSpec]) -> Conversation:
        return GeminiConversation(
            self,
            types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.temperature,
                tools=_tool_config(tools),
                # We run the tools ourselves, so each call can be recorded.
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )

    async def ask(self, *, system_prompt: str, prompt: str) -> str:
        response, _ = await self.generate(
            contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
            config=types.GenerateContentConfig(
                system_instruction=system_prompt, temperature=self.temperature
            ),
        )
        parts = response.candidates[0].content.parts if response.candidates else None
        return _spoken(parts).strip()

    async def generate(self, *, contents, config) -> tuple[object, Timing]:
        """One model call, waiting out a per-minute quota but never a per-day one."""
        started = time.monotonic()
        waited = 0.0
        for attempt in range(QUOTA_WAITS + 1):
            try:
                response = await self.client.aio.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except errors.ClientError as exc:
                if exc.code != 429:
                    raise
                quota_id, delay = quota_violation(exc)
                if quota_id is not None and "PerDay" in quota_id:
                    raise DailyQuotaSpent(f"{quota_id}: {exc.message}") from exc
                if attempt == QUOTA_WAITS or delay is None:
                    raise
                waited += delay + QUOTA_WAIT_MARGIN
                await self._sleep(delay + QUOTA_WAIT_MARGIN)
                continue
            return response, Timing(
                duration_ms=int((time.monotonic() - started) * 1000),
                attempts=attempt + 1,
                waited_ms=int(waited * 1000),
            )
        raise AssertionError("unreachable")


class GeminiConversation:
    """The conversation as Gemini sees it, including what it needs back verbatim."""

    def __init__(self, provider: GeminiProvider, config: types.GenerateContentConfig):
        self._provider = provider
        self._config = config
        self._contents: list[types.Content] = []
        # Gemini does not always name a call, and a function response has to
        # carry the name it was given, so the originals are kept by our id.
        self._called: dict[str, types.FunctionCall] = {}
        self._calls_made = 0

    async def say(self, text: str) -> Turn:
        self._contents.append(types.Content(role="user", parts=[types.Part(text=text)]))
        return await self._reply()

    async def give_tool_results(self, results: list[ToolResult]) -> Turn:
        parts = []
        for result in results:
            original = self._called.get(result.call.id)
            parts.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        id=original.id if original else None,
                        name=result.call.name,
                        response=result.payload,
                    )
                )
            )
        self._contents.append(types.Content(role="user", parts=parts))
        return await self._reply()

    async def _reply(self) -> Turn:
        response, timing = await self._provider.generate(
            contents=self._contents, config=self._config
        )
        if not response.candidates or response.candidates[0].content is None:
            reason = response.candidates[0].finish_reason if response.candidates else "no candidates"
            raise RuntimeError(f"model returned no content ({reason})")

        content = response.candidates[0].content
        self._contents.append(content)
        parts = content.parts or []

        calls = []
        for call in (part.function_call for part in parts if part.function_call):
            call_id = call.id or f"call_{self._calls_made}"
            self._calls_made += 1
            self._called[call_id] = call
            calls.append(ToolCall(id=call_id, name=call.name, args=dict(call.args or {})))

        return Turn(
            text=_spoken(parts) or None, tool_calls=calls, usage=_usage(response), timing=timing
        )
