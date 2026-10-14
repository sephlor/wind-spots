"""What the agent loop needs from a model, and nothing more.

The loop does not care whose model it is talking to. It needs to start a
conversation with a system prompt and some tools, say something, hand back tool
results, and read what comes out: words, tool calls, tokens spent. It also
needs a one-shot question with no tools, for the stand-in user.

That is the whole interface. Each provider keeps its own native conversation
inside itself -- Gemini's parts and thought signatures, an OpenAI-style message
list -- and converts at the boundary, so nothing about a particular API leaks
into the loop or into a saved trajectory.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolSpec:
    """A tool as its server publishes it."""

    name: str
    description: str
    input_schema: dict


@dataclass(frozen=True)
class ToolCall:
    """A model's request to run one tool."""

    id: str
    name: str
    args: dict


@dataclass(frozen=True)
class ToolResult:
    """What running it produced."""

    call: ToolCall
    is_error: bool
    payload: dict


@dataclass(frozen=True)
class Timing:
    """Where the wall clock went on one model call.

    A run that takes a minute may have spent it generating, or waiting out a
    rate limit, or retrying. Duration alone cannot tell those apart, and a slow
    run is not an agent failure.
    """

    duration_ms: int = 0
    attempts: int = 1       # calls made, including the ones that came back refused
    waited_ms: int = 0      # of the duration, time spent asleep before retrying


@dataclass(frozen=True)
class Turn:
    """One model reply: what it said, what it wants to run, what it cost."""

    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    timing: Timing = field(default_factory=Timing)


class DailyQuotaSpent(RuntimeError):
    """The day's request quota is gone. Waiting will not help; stop running tasks."""


class Conversation(Protocol):
    """One conversation with one model. Not reusable across runs."""

    async def say(self, text: str) -> Turn:
        """Send a user message and get the reply."""

    async def give_tool_results(self, results: list[ToolResult]) -> Turn:
        """Answer the model's tool calls and get the reply."""


class Provider(Protocol):
    """A model, ready to be talked to."""

    model: str

    def conversation(self, *, system_prompt: str, tools: list[ToolSpec]) -> Conversation:
        """Start a conversation. Each run gets its own."""

    async def ask(self, *, system_prompt: str, prompt: str) -> str:
        """One question, no tools, no history. Used by the stand-in user."""


def usage_of(input_tokens: Any, output_tokens: Any) -> dict[str, int]:
    """Token counts in the shape a trajectory stores, missing values as zero."""
    return {"input_tokens": int(input_tokens or 0), "output_tokens": int(output_tokens or 0)}
