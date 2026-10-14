"""A chat page for trying the tool the way an assistant would use it.

`GET /chat` serves the page; `POST /chat/send` carries one message and returns
the reply, with every tool call the model made along the way.

The model is whatever OpenAI-compatible endpoint the environment points at: a
model on this machine under Ollama, or a hosted one. The loop is the one the
eval harness runs -- the model asks for a tool, the tool answers, the model
speaks -- and conversations are written in the same shape as eval runs, so
what real people ask can be read beside the task set.

Everything here is public and unauthenticated, so it is capped in three ways:
messages per day across everyone, messages per conversation, and conversations
kept in memory at once.
"""

import json
import logging
import os
import pathlib
import secrets
import time
from collections import OrderedDict
from dataclasses import asdict
from collections.abc import Awaitable, Callable
from types import SimpleNamespace

import httpx
from pydantic_core import to_jsonable_python
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

from evals.agent.openai_chat import OpenAIChatProvider
from evals.agent.providers import ToolCall, ToolResult, ToolSpec
from evals.agent.trajectory import StopReason, Trajectory
from app.audit import TrafficLog, watch_calls
from app.ratelimit import BudgetExhausted, DailyBudget

PAGE = pathlib.Path(__file__).with_name("chat.html").read_text()

SYSTEM_PROMPT = (
    "You help people who kitesurf, windsurf, wingfoil and sail decide where and "
    "when to ride, anywhere in the world. For anything about wind or conditions, "
    "call get_wind_forecast and answer only from the numbers it returns; never "
    "guess, and never fill in from what a place is usually like.\n\n"
    "Talk the way a friend who rides would: plain, conversational sentences, a "
    "few of them. No markdown at all: no bold, no bullet points, no headings, no "
    "tables. Start with the answer to what was asked. Give wind and gusts in "
    "knots with the direction, and the local time at the spot that they are for. "
    "Name the spot you looked up when it is not the exact words the user "
    "used.\n\n"
    "When they ask about another time, such as tomorrow, Saturday, this weekend "
    "or next week, call the tool again for that time; an earlier result does "
    "not cover it. Take the day of the week from the result. For anything more "
    "than about three days out, say it is an early look that may change.\n\n"
    "Do not assume where the user is; go on what they have told you. If you "
    "cannot tell which place they mean, or the forecast does not reach the time "
    "they asked about, say so or ask, rather than guessing."
)

# The name the traffic log records for calls made here.
CLIENT_NAME = "wind-chat-web"

MAX_BODY_BYTES = 4096
MAX_MESSAGE_CHARS = 500

# Model calls per message. A reply that needs a tool takes two; a couple more
# leaves room to recover from a bad call without running away.
MAX_MODEL_CALLS = 5

# A conversation ends after this many messages, and is forgotten after this long.
MAX_MESSAGES = int(os.environ.get("CHAT_MAX_MESSAGES", "12"))
SESSION_TTL_SECONDS = 60 * 60

# How many conversations to keep at once. The oldest goes when the room runs out.
MAX_SESSIONS = int(os.environ.get("CHAT_MAX_SESSIONS", "200"))

# Messages per UTC day across everyone, so a public page cannot spend a month
# of model budget in an afternoon.
DAILY_MESSAGE_BUDGET = int(os.environ.get("CHAT_DAILY_MESSAGES", "500"))

MODEL = os.environ.get("CHAT_MODEL", "qwen2.5:7b-instruct")
BASE_URL = os.environ.get("CHAT_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.environ.get("CHAT_API_KEY") or None

# Where finished conversations are appended, in the eval harness's trajectory
# format. Empty or "off" keeps them in memory only. Anything else has to be
# writable, or the page refuses to be built.
CHAT_LOG = os.environ.get("CHAT_LOG", "/var/lib/wind/chat.jsonl")

# After the first failed write, how many more go by between warnings.
WRITE_FAILURE_WARN_EVERY = 10

logger = logging.getLogger(__name__)


class ChatLogUnwritable(RuntimeError):
    """The chat log cannot be opened for appending."""


class _ChatCaller:
    """Stands in for the MCP request context, so the traffic log can tell
    calls made here from connector calls, and one conversation's from
    another's: the conversation id goes where a connector's session id does."""

    def __init__(self, session_id: str) -> None:
        info = SimpleNamespace(name=CLIENT_NAME)
        self.session = SimpleNamespace(client_params=SimpleNamespace(client_info=info))
        self.headers = {"mcp-session-id": session_id}


class Conversation:
    """One visitor's conversation, and the model's own memory of it."""

    def __init__(self, session_id: str, model: str, provider, tools: list[ToolSpec], now: float):
        self.id = session_id
        self.model = model
        self.started = now
        self.messages = 0
        self.model_side = provider.conversation(system_prompt=SYSTEM_PROMPT, tools=tools)

    def record(self) -> Trajectory:
        """A fresh record for one exchange. One line per message keeps the log
        append-only: a conversation is its lines, in order, sharing a session."""
        return Trajectory(
            task_id=self.id,
            task={"source": "chat", "session": self.id, "message": self.messages + 1},
            model=self.model,
            system_prompt=SYSTEM_PROMPT,
        )


class ChatPage:
    """The page, its send endpoint, and the conversations in flight."""

    def __init__(
        self,
        forecast: Callable[..., Awaitable],
        tools: Callable[[], Awaitable[list[ToolSpec]]],
        *,
        provider=None,
        traffic: TrafficLog | None = None,
        log_path: str = CHAT_LOG,
        now: Callable[[], float] = time.time,
    ) -> None:
        self._forecast = forecast
        self._tools = tools
        self._tool_specs: list[ToolSpec] | None = None
        # The log the tool writes to, so each recorded call can name its row.
        self._traffic = traffic
        self._provider = provider or OpenAIChatProvider(MODEL, base_url=BASE_URL, api_key=API_KEY)
        self._log_path = log_path if log_path and log_path.lower() != "off" else None
        self.write_failures = 0
        self._check_log()
        self._now = now
        self._budget = DailyBudget(DAILY_MESSAGE_BUDGET, name="chat messages", now=now)
        self._sessions: OrderedDict[str, Conversation] = OrderedDict()

    async def page(self, request: Request) -> Response:
        return HTMLResponse(PAGE)

    async def send(self, request: Request) -> Response:
        # Only JSON, so another site's form can't post here on a visitor's behalf.
        if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
            return JSONResponse({"error": "Send application/json."}, status_code=415)

        payload = await self._read(request)
        if payload is None:
            return JSONResponse(
                {"error": f"Send a message of up to {MAX_MESSAGE_CHARS} characters."}, status_code=400
            )
        message, session_id = payload

        # The tool list is read once, on the first message.
        await self.prepare()
        conversation = self._conversation(session_id)
        if conversation.messages >= MAX_MESSAGES:
            return JSONResponse(
                {"error": "This conversation has reached its limit. Start a new one."}, status_code=429
            )

        # The record exists before the model is asked anything, so an exchange
        # that fails is still written down: what was asked, and why no answer
        # came. A question nobody could answer is worth as much to read later
        # as one that was answered.
        record = conversation.record()
        record.add_user(message)
        started_at = time.monotonic()
        try:
            async with self._budget:
                reply, calls = await self._answer(conversation, message, record, started_at)
        except BudgetExhausted:
            return JSONResponse(
                {"error": "The demo's daily limit is spent. It resets at 00:00 UTC."}, status_code=503
            )
        except Exception as exc:  # noqa: BLE001 -- a failing model must not become a traceback page
            return self._failed(conversation, record, started_at, exc)

        conversation.messages += 1
        self._write(record)
        return JSONResponse({"session": conversation.id, "reply": reply, "calls": calls})

    def _failed(
        self, conversation: Conversation, record: Trajectory, started_at: float, exc: Exception
    ) -> Response:
        """Say what happened, to the server's log, to the chat log and to the visitor.

        A model that has run out of quota is not a model that is down: the
        visitor only has to wait, and whoever runs this has a different thing
        to fix. The exchange does not count against the conversation's limit.
        """
        limited = isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429
        record.stop_reason = StopReason.QUOTA if limited else StopReason.ERROR
        record.error = f"{type(exc).__name__}: {exc}"
        record.duration_ms = int((time.monotonic() - started_at) * 1000)
        logger.warning("Chat exchange failed in conversation %s: %s", conversation.id, record.error)
        self._write(record)
        if limited:
            return JSONResponse(
                {"error": "The model behind this demo has reached its usage limit for now. Try again later."},
                status_code=503,
            )
        return JSONResponse({"error": "The model could not be reached."}, status_code=502)

    async def _answer(
        self, conversation: Conversation, message: str, record: Trajectory, started_at: float
    ) -> tuple[str, list[dict]]:
        """One exchange: the model speaks, runs what it asks for, and speaks
        again. Each step is added to `record` as it happens."""
        calls: list[dict] = []
        turn = await conversation.model_side.say(message)

        for _ in range(MAX_MODEL_CALLS):
            record.add_model(
                turn.text,
                [{"id": call.id, "name": call.name, "args": call.args} for call in turn.tool_calls],
                turn.usage,
                asdict(turn.timing),
            )
            if not turn.tool_calls:
                record.duration_ms = int((time.monotonic() - started_at) * 1000)
                if not (turn.text or "").strip():
                    # The model stopped without saying anything. The visitor
                    # gets something to act on, and the record says what happened.
                    record.stop_reason = StopReason.NO_ANSWER
                    return "The model didn't answer. Try asking again.", calls
                record.final_answer = turn.text
                record.stop_reason = StopReason.FINAL_ANSWER
                return turn.text, calls

            results = []
            for call in turn.tool_calls:
                started = time.monotonic()
                is_error, payload, traffic_call_id = await self._run(call, conversation.id)
                record.add_tool_result(
                    call.id,
                    call.name,
                    is_error,
                    payload,
                    int((time.monotonic() - started) * 1000),
                    traffic_call_id,
                )
                calls.append({"name": call.name, "arguments": call.args, "response": payload})
                results.append(ToolResult(call=call, is_error=is_error, payload=payload))
            turn = await conversation.model_side.give_tool_results(results)

        record.stop_reason = StopReason.MAX_TURNS
        record.duration_ms = int((time.monotonic() - started_at) * 1000)
        return "I got stuck looking that up. Try asking a different way.", calls

    async def _run(self, call: ToolCall, session_id: str) -> tuple[bool, dict, int | None]:
        """Run one tool call, and say which traffic row it wrote, if it wrote
        one. A bad call comes back as an error the model can read."""
        with watch_calls(self._traffic, session_id=session_id) as watch:
            try:
                response = await self._forecast(**call.args, ctx=_ChatCaller(session_id))
            except Exception as exc:  # noqa: BLE001 -- the model asked for this; let it see what happened
                return True, {"error": f"{type(exc).__name__}: {exc}"}, watch.call_id
        return False, to_jsonable_python(response), watch.call_id

    def _conversation(self, session_id: str | None) -> Conversation:
        """The conversation this message belongs to, or a new one."""
        now = self._now()
        for known in list(self._sessions):
            if now - self._sessions[known].started > SESSION_TTL_SECONDS:
                del self._sessions[known]
        if session_id and session_id in self._sessions:
            self._sessions.move_to_end(session_id)
            return self._sessions[session_id]

        while len(self._sessions) >= MAX_SESSIONS:
            self._sessions.popitem(last=False)
        conversation = Conversation(
            secrets.token_urlsafe(12), MODEL, self._provider, self._tool_specs or [], now
        )
        self._sessions[conversation.id] = conversation
        return conversation

    async def prepare(self) -> None:
        """Read the tool list once, the first time it is needed."""
        if self._tool_specs is None:
            self._tool_specs = await self._tools()

    def _check_log(self) -> None:
        """Open the log once, so a path that cannot be written stops the server
        from starting rather than quietly dropping every conversation."""
        if self._log_path is None:
            return
        try:
            path = pathlib.Path(self._log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.open("a").close()
        except OSError as exc:
            raise ChatLogUnwritable(
                f"Cannot write the chat log at {self._log_path} ({exc}). "
                "Every exchange on the chat page is recorded there, and without it "
                "what people ask is lost. Point CHAT_LOG at a writable file "
                "(CHAT_LOG=./chat.jsonl works for a local run), or set CHAT_LOG=off "
                "to run without recording conversations."
            ) from exc

    def _write(self, record: Trajectory) -> None:
        """Append one exchange, in the eval harness's format."""
        if self._log_path is None:
            return
        try:
            path = pathlib.Path(self._log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as sink:
                sink.write(record.to_json() + "\n")
        except OSError as exc:
            # Losing one exchange is better than failing at someone
            # mid-conversation, but it is counted and said out loud.
            self.write_failures += 1
            if self.write_failures == 1 or self.write_failures % WRITE_FAILURE_WARN_EVERY == 0:
                logger.warning(
                    "Could not write to the chat log at %s (%s); %d exchange(s) lost since startup.",
                    self._log_path,
                    exc,
                    self.write_failures,
                )

    async def _read(self, request: Request) -> tuple[str, str | None] | None:
        body = b""
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY_BYTES:
                return None
        try:
            payload = json.loads(body)
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None
        message = payload.get("message")
        session = payload.get("session")
        if not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE_CHARS:
            return None
        if session is not None and not isinstance(session, str):
            return None
        return message.strip(), session
