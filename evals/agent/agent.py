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
when something raises. Every step is recorded in a Trajectory as it happens, so
a run that fails halfway still leaves a record.

Two boundaries, kept separate on purpose:

- The model is whatever provider it is handed (see providers.py). Nothing here
  knows which API is behind it or how a conversation is shaped over the wire.
- The tool side is a real MCP client. The model sees the tool exactly as any
  MCP client sees it (name, description, input schema from `list_tools`), and
  every call goes through `call_tool`, the same path Claude or ChatGPT use.
"""

import re
import time
from dataclasses import asdict

from mcp.client import Client

from app.audit import TrafficLog, watch_calls

# The agent under test is the one the chat page serves, so it is given the
# page's own prompt: a run then says something about what a visitor gets.
from app.chat import SYSTEM_PROMPT
from evals.agent.providers import (
    Conversation,
    DailyQuotaSpent,
    Provider,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from evals.agent.trajectory import StopReason, Trajectory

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


async def tool_specs(mcp_client: Client) -> list[ToolSpec]:
    """The server's tools, as it publishes them."""
    listed = await mcp_client.list_tools()
    return [
        ToolSpec(name=tool.name, description=tool.description, input_schema=tool.input_schema)
        for tool in listed.tools
    ]


def tool_payload(result) -> tuple[bool, dict]:
    """(is_error, payload) for one MCP tool result.

    Prefer the structured result, the JSON the tool declares in its output
    schema. Fall back to the text blocks. Models want a JSON object back, so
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


async def next_user_message(trajectory: Trajectory, *, provider: Provider) -> tuple[str | None, bool]:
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
    reply = (await provider.ask(system_prompt=USER_SYSTEM_PROMPT, prompt=prompt)).strip()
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
    provider: Provider,
    mcp_client: Client,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_user_turns: int = DEFAULT_MAX_USER_TURNS,  # 0 turns the stand-in user off
    system_prompt: str = SYSTEM_PROMPT,
    sample: int = 1,
    forecasts: dict | None = None,
    traffic: TrafficLog | None = None,
) -> Trajectory:
    """Run one task to the end and return its trajectory. Never raises for a failed run.

    `traffic` is the log the server behind `mcp_client` writes to. Given one
    that is switched on, each tool result records the row its call wrote.
    """
    trajectory = Trajectory(
        task_id=task["id"],
        task=task,
        model=provider.model,
        system_prompt=system_prompt,
        sample=sample,
        forecasts=forecasts,
    )
    started = time.monotonic()

    try:
        conversation = provider.conversation(
            system_prompt=system_prompt, tools=await tool_specs(mcp_client)
        )
        trajectory.add_user(task["prompt"])
        user_turns = 0
        user_signed_off = False

        # What to send on the next model call: the user's words, or the results
        # of the tools the model just asked for.
        pending: tuple[str, object] = ("say", task["prompt"])

        for _ in range(max_turns):
            kind, payload = pending
            turn = await (
                conversation.say(payload) if kind == "say" else conversation.give_tool_results(payload)
            )
            trajectory.add_model(
                turn.text,
                [{"id": call.id, "name": call.name, "args": call.args} for call in turn.tool_calls],
                turn.usage,
                asdict(turn.timing),
            )

            if turn.tool_calls:
                pending = ("tools", await _run_tools(turn.tool_calls, mcp_client, trajectory, traffic))
                continue

            if not (turn.text or "").strip():
                # No tool call and nothing said. There is no conversation to
                # carry on and nothing to grade, so the run ends here rather
                # than counting as an answer.
                trajectory.stop_reason = StopReason.NO_ANSWER
                break

            # Nothing to run, so the agent is talking to the user: either
            # answering or asking. The stand-in user decides which.
            trajectory.final_answer = turn.text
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
            reply, user_signed_off = await next_user_message(trajectory, provider=provider)
            if reply is None:
                trajectory.stop_reason = StopReason.FINAL_ANSWER
                break
            user_turns += 1
            trajectory.add_user(reply, simulated=True)
            pending = ("say", reply)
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


async def _run_tools(
    calls: list[ToolCall], mcp_client: Client, trajectory: Trajectory, traffic: TrafficLog | None = None
) -> list[ToolResult]:
    """Run each call over MCP and record it. A failing call becomes an error result, not a crash."""
    results = []
    for call in calls:
        started = time.monotonic()
        # Calls are made one at a time, so the row written while this one is
        # out is this one's.
        with watch_calls(traffic) as watch:
            try:
                is_error, payload = tool_payload(await mcp_client.call_tool(call.name, call.args))
            except Exception as exc:  # noqa: BLE001 -- the model should see the failure, like any client would
                is_error, payload = True, {"error": f"{type(exc).__name__}: {exc}"}
        trajectory.add_tool_result(
            call.id, call.name, is_error, payload, int((time.monotonic() - started) * 1000), watch.call_id
        )
        results.append(ToolResult(call=call, is_error=is_error, payload=payload))
    return results
