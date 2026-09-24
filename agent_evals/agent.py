"""The agent loop: a model, the MCP server's tools, and a task.

    user prompt -> model -> tool call? -> MCP server -> tool result -> model -> ...
                     ^                                                      |
                     +------------------ stand-in user ---------------------+

Whenever the model speaks without calling a tool, a stand-in user reads the
conversation and either replies or walks away satisfied. That is what makes a
run a conversation rather than one question: an agent that asks "which Long
Beach did you mean?" gets an answer and has to do something with it.

The loop ends when the stand-in user is satisfied, when the conversation
reaches `max_user_turns`, when the run has used up `max_turns` model calls, or
when something raises. Every step is recorded in
a Trajectory as it happens, so a run that fails halfway still leaves a record.

Two boundaries, kept separate on purpose:

- The model side is Gemini (google-genai). A 429 is read here rather than
  retried blindly: a per-minute quota is waited out, a per-day quota ends the
  run.
- The model side is Gemini (google-genai). Its types are converted into plain
  dicts before they reach the Trajectory, so nothing outside this module
  depends on the provider.
- The tool side is a real MCP client. The model sees the tool exactly as any
  MCP client sees it (name, description, input schema from `list_tools`), and
  every call goes through `call_tool`, the same path Claude or ChatGPT use.
"""

import asyncio
import re
import time

from google.genai import errors, types
from mcp.client import Client

from agent_evals.trajectory import StopReason, Trajectory

SYSTEM_PROMPT = (
    "You help people who kitesurf, windsurf and wingfoil decide where and when "
    "to ride. Use the tools you have. Keep replies short."
)

# Model calls per run. A conversation that goes a few turns needs several.
DEFAULT_MAX_TURNS = 10

# How many times the stand-in user will answer before the conversation is cut off.
DEFAULT_MAX_USER_TURNS = 3

# What the stand-in user says when it has what it wanted.
DONE = "DONE"

USER_SYSTEM_PROMPT = (
    "You are a person asking a wind-forecast assistant about riding conditions. "
    "Stay in character and keep replies to a sentence or two, the way someone "
    f"types on a phone. Reply with exactly {DONE} and nothing else once the "
    "assistant has answered what you asked, or once it is clear it cannot. "
    "Answer its questions only from what you know; never invent a spot, a "
    "location or a plan you were not given, and never mention that you are "
    "playing a part."
)

# How many times to wait out a per-minute quota before giving up on a task.
QUOTA_WAITS = 3

# A little longer than the wait the API asks for, so the window has really passed.
QUOTA_WAIT_MARGIN = 1.0


class DailyQuotaSpent(RuntimeError):
    """The day's request quota is gone. Waiting will not help; stop running tasks."""


def quota_violation(exc: errors.APIError) -> tuple[str | None, float | None]:
    """The quota id and the retry delay a 429 carries, wherever they sit in the payload.

    A 429 says which quota ran out only in a `quotaId` buried in the error
    details, and the delay it suggests is meaningless for a per-day quota: the
    same response carries values between 0s and a minute while the quota lasts
    until the day rolls over.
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


async def generate(model_client, *, model, contents, config, sleep=asyncio.sleep):
    """One model call, waiting out a per-minute quota but never a per-day one."""
    for attempt in range(QUOTA_WAITS + 1):
        try:
            return await model_client.aio.models.generate_content(
                model=model, contents=contents, config=config
            )
        except errors.ClientError as exc:
            if exc.code != 429:
                raise
            quota_id, delay = quota_violation(exc)
            if quota_id is not None and "PerDay" in quota_id:
                raise DailyQuotaSpent(f"{quota_id}: {exc.message}") from exc
            if attempt == QUOTA_WAITS or delay is None:
                raise
            await sleep(delay + QUOTA_WAIT_MARGIN)
    raise AssertionError("unreachable")


async def gemini_tools(mcp_client: Client) -> types.Tool:
    """The MCP server's tools, declared the way Gemini expects them.

    The MCP input schema is passed through untouched as JSON Schema, so the
    model sees the same contract every other client sees.
    """
    listed = await mcp_client.list_tools()
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.input_schema,
            )
            for tool in listed.tools
        ]
    )


def tool_payload(result) -> tuple[bool, dict]:
    """(is_error, payload) for one MCP tool result.

    Prefer the structured result, the JSON the tool declares in its output
    schema. Fall back to the text blocks. Gemini wants a JSON object back, so
    anything else is wrapped as {"result": ...}.
    """
    if result.structured_content is not None:
        payload = result.structured_content
    else:
        payload = "\n".join(block.text for block in result.content if block.type == "text")
    if result.is_error:
        return True, {"error": payload}
    if not isinstance(payload, dict):
        payload = {"result": payload}
    return False, payload


def _usage(response) -> dict:
    """Tokens for one model call. Thinking tokens are billed as output, so they count as output."""
    meta = response.usage_metadata
    if meta is None:
        return {"input_tokens": 0, "output_tokens": 0}
    return {
        "input_tokens": meta.prompt_token_count or 0,
        "output_tokens": (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0),
    }


def _text(response) -> str:
    """The words in a response, leaving out any thinking."""
    parts = response.candidates[0].content.parts if response.candidates else None
    return "".join(part.text for part in parts or [] if part.text and not part.thought).strip()


async def next_user_message(
    trajectory: Trajectory, *, model_client, model: str, sleep=asyncio.sleep
) -> tuple[str | None, bool]:
    """What the stand-in user says next, and whether that is their last word.

    `(None, True)` when they are satisfied, `(text, True)` when they said
    something and signed off in the same breath, `(text, False)` otherwise.

    It sees the conversation as a person would: the words said on both sides,
    no tool calls and no tool results. What it knows beyond its opening line is
    the task's `user_context`.
    """
    said = [
        f"{'You' if step['type'] == 'user' else 'Assistant'}: {step['text'].strip()}"
        for step in trajectory.steps
        if step["type"] in ("user", "model") and step.get("text")
    ]
    context = trajectory.task.get("user_context") or "Nothing beyond what you already said."
    prompt = "\n".join(
        [
            "What you know:",
            context,
            "",
            "The conversation so far:",
            *said,
            "",
            f"Your next message, or {DONE}:",
        ]
    )
    response = await generate(
        model_client,
        model=model,
        contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
        config=types.GenerateContentConfig(system_instruction=USER_SYSTEM_PROMPT),
        sleep=sleep,
    )
    reply = _text(response)
    # It often ends a real message with the sign-off rather than sending it
    # alone: "is that enough for a 12m? DONE". That last question deserves an
    # answer, so the message goes through without the sign-off in it.
    without_sign_off = re.sub(rf"\s*\b{DONE}\b[.!]*\s*$", "", reply, flags=re.IGNORECASE).strip()
    if not without_sign_off or reply.upper().startswith(DONE):
        return None, True
    return without_sign_off, without_sign_off != reply


async def run_task(
    task: dict,
    *,
    model_client,
    model: str,
    mcp_client: Client,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_user_turns: int = DEFAULT_MAX_USER_TURNS,  # 0 turns the stand-in user off
    system_prompt: str = SYSTEM_PROMPT,
    sample: int = 1,
    sleep=asyncio.sleep,
) -> Trajectory:
    """Run one task to the end and return its trajectory. Never raises for a failed run."""
    trajectory = Trajectory(
        task_id=task["id"], task=task, model=model, system_prompt=system_prompt, sample=sample
    )
    started = time.monotonic()

    try:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[await gemini_tools(mcp_client)],
            # We run the tools ourselves, so each call can be recorded.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        # The conversation as Gemini sees it. The Trajectory is our copy; this
        # one keeps Gemini's own objects (thought signatures included), which
        # it needs back on every call.
        contents = [types.Content(role="user", parts=[types.Part(text=task["prompt"])])]
        trajectory.add_user(task["prompt"])
        user_turns = 0
        user_signed_off = False

        for _ in range(max_turns):
            response = await generate(
                model_client, model=model, contents=contents, config=config, sleep=sleep
            )
            if not response.candidates or response.candidates[0].content is None:
                reason = response.candidates[0].finish_reason if response.candidates else "no candidates"
                raise RuntimeError(f"model returned no content ({reason})")

            content = response.candidates[0].content
            contents.append(content)
            parts = content.parts or []

            text = "".join(part.text for part in parts if part.text and not part.thought) or None
            calls = [part.function_call for part in parts if part.function_call]
            call_ids = [call.id or f"call_{len(trajectory.tool_calls) + i}" for i, call in enumerate(calls)]
            trajectory.add_model(
                text,
                [
                    {"id": call_id, "name": call.name, "args": dict(call.args or {})}
                    for call_id, call in zip(call_ids, calls)
                ],
                _usage(response),
            )

            if not calls:
                # Nothing to run, so the agent is talking to the user: either
                # answering or asking. The stand-in user decides which.
                trajectory.final_answer = text
                if user_signed_off:
                    # They had the last word already; this reply answers it.
                    trajectory.stop_reason = StopReason.FINAL_ANSWER
                    break
                if max_user_turns == 0:
                    # No stand-in user: one question, one answer.
                    trajectory.stop_reason = StopReason.FINAL_ANSWER
                    break
                if user_turns >= max_user_turns:
                    trajectory.stop_reason = StopReason.MAX_USER_TURNS
                    break
                reply, user_signed_off = await next_user_message(
                    trajectory, model_client=model_client, model=model, sleep=sleep
                )
                if reply is None:
                    trajectory.stop_reason = StopReason.FINAL_ANSWER
                    break
                user_turns += 1
                trajectory.add_user(reply, simulated=True)
                contents.append(types.Content(role="user", parts=[types.Part(text=reply)]))
                continue

            replies = []
            for call_id, call in zip(call_ids, calls):
                is_error, payload = await _call_tool(mcp_client, call, call_id, trajectory)
                replies.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=call.id, name=call.name, response=payload
                        )
                    )
                )
            contents.append(types.Content(role="user", parts=replies))
        else:
            trajectory.stop_reason = StopReason.MAX_TURNS

    except DailyQuotaSpent as exc:
        trajectory.stop_reason = StopReason.QUOTA
        trajectory.error = str(exc)
    except Exception as exc:  # noqa: BLE001 -- a failed run is still a result to keep
        trajectory.stop_reason = StopReason.ERROR
        trajectory.error = f"{type(exc).__name__}: {exc}"

    trajectory.duration_ms = int((time.monotonic() - started) * 1000)
    return trajectory


async def _call_tool(mcp_client: Client, call, call_id: str, trajectory: Trajectory) -> tuple[bool, dict]:
    """Run one tool call over MCP and record it. A failing call becomes an error result, not a crash."""
    started = time.monotonic()
    try:
        is_error, payload = tool_payload(await mcp_client.call_tool(call.name, dict(call.args or {})))
    except Exception as exc:  # noqa: BLE001 -- the model should see the failure, like any client would
        is_error, payload = True, {"error": f"{type(exc).__name__}: {exc}"}
    trajectory.add_tool_result(
        call_id, call.name, is_error, payload, int((time.monotonic() - started) * 1000)
    )
    return is_error, payload
