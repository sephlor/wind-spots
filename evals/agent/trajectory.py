"""What one agent run looked like, step by step.

A trajectory is the full record of an agent working on one task: what the user
said, what the model said, every tool call with its exact arguments, every tool
result, and how the run ended. Nothing is summarized, so the record alone is
enough to see what the agent did and why it ended.

The record is provider-neutral: the agent loop converts from the model SDK's
types into these steps, so the record doesn't depend on which model ran.

Steps are plain dicts rather than classes so the JSON stays flat and easy to
read by eye. Three kinds, each with a "type":

    {"type": "user", "text": "...", "simulated": false}
    {"type": "model", "text": "..." | null,
     "tool_calls": [{"id": "call_0", "name": "...", "args": {...}}],
     "usage": {"input_tokens": 0, "output_tokens": 0},
     "duration_ms": 0, "attempts": 1, "waited_ms": 0}
    {"type": "tool_result", "call_id": "call_0", "name": "...",
     "is_error": false, "result": {...}, "duration_ms": 0,
     "traffic_call_id": 12 | null}

`traffic_call_id` is the id of the row this call wrote to the traffic log
(get_wind_forecast_calls.id), which holds what the tool did to answer it: how
each spot resolved and every outbound request. It is null when the traffic log
was off, and absent from records written before it existed.
"""

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum


class StopReason(str, Enum):
    """Why the run ended."""

    FINAL_ANSWER = "final_answer"  # the model replied without calling a tool
    MAX_TURNS = "max_turns"        # it was still calling tools when we cut it off
    MAX_USER_TURNS = "max_user_turns"  # the conversation was still going when we cut it off
    ERROR = "error"                # the model API or the harness raised
    QUOTA = "quota"                # the day's model quota is spent; nothing more will run
    NO_ANSWER = "no_answer"        # it stopped talking: no words, no tool call


@dataclass
class Trajectory:
    task_id: str
    task: dict
    model: str
    system_prompt: str
    # Which run of this task this is. The same task can end differently from one
    # run to the next, so a single run is an anecdote.
    sample: int = 1
    # The recording this run saw instead of live weather, if any: without it,
    # the numbers in a trajectory can never be looked at twice.
    forecasts: dict | None = None
    trajectory_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    steps: list[dict] = field(default_factory=list)
    final_answer: str | None = None
    stop_reason: StopReason | None = None
    error: str | None = None
    duration_ms: int | None = None

    def add_user(self, text: str, simulated: bool = False) -> None:
        """The task's own prompt, or a reply from the stand-in user (`simulated`)."""
        self.steps.append({"type": "user", "text": text, "simulated": simulated})

    def add_model(
        self, text: str | None, tool_calls: list[dict], usage: dict, timing: dict | None = None
    ) -> None:
        """One model turn. `timing` says how long the call took, how many
        attempts it needed and how much of that was spent waiting."""
        self.steps.append(
            {
                "type": "model",
                "text": text,
                "tool_calls": tool_calls,
                "usage": usage,
                **(timing or {"duration_ms": 0, "attempts": 1, "waited_ms": 0}),
            }
        )

    def add_tool_result(
        self,
        call_id: str,
        name: str,
        is_error: bool,
        result,
        duration_ms: int,
        traffic_call_id: int | None = None,
    ) -> None:
        self.steps.append(
            {
                "type": "tool_result",
                "call_id": call_id,
                "name": name,
                "is_error": is_error,
                "result": result,
                "duration_ms": duration_ms,
                "traffic_call_id": traffic_call_id,
            }
        )

    @property
    def tool_calls(self) -> list[dict]:
        """Every tool call the model made, in order."""
        return [call for step in self.steps if step["type"] == "model" for call in step["tool_calls"]]

    @property
    def waiting(self) -> dict:
        """Time this run spent in model calls, and how much of it was waiting."""
        in_model = sum(step.get("duration_ms", 0) for step in self.steps if step["type"] == "model")
        waited = sum(step.get("waited_ms", 0) for step in self.steps if step["type"] == "model")
        retried = sum(
            step.get("attempts", 1) - 1 for step in self.steps if step["type"] == "model"
        )
        return {"model_ms": in_model, "waited_ms": waited, "retries": retried}

    @property
    def usage(self) -> dict:
        """Tokens across every model call in the run."""
        total = {"input_tokens": 0, "output_tokens": 0}
        for step in self.steps:
            if step["type"] == "model":
                for key in total:
                    total[key] += step["usage"].get(key) or 0
        return total

    def to_dict(self) -> dict:
        """The record exactly as it is saved: JSON types only."""
        record = asdict(self)
        record["stop_reason"] = self.stop_reason.value if self.stop_reason else None
        record["usage"] = self.usage
        record["waiting"] = self.waiting
        return record

    def to_json(self) -> str:
        """One line of JSONL."""
        return json.dumps(self.to_dict(), ensure_ascii=False)
