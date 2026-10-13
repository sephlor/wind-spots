# Agent evals

`evals/resolver/` measures the resolver on its own: a name goes in, candidates come out.
This measures the whole agent: a model is given a task, uses the MCP tool
however it decides to, and answers. What gets graded is the **trajectory**,
the full record of that run, not just the final answer.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
export GEMINI_API_KEY=...        # https://aistudio.google.com/apikey (free tier is enough)

.venv/bin/python -m evals.agent.run                     # every task in tasks.jsonl
.venv/bin/python -m evals.agent.run --task crissy-now   # one task
.venv/bin/python -m evals.agent.run --task crissy-now --task ob-now   # several
.venv/bin/python -m evals.agent.run --samples 3         # every task three times
.venv/bin/python -m evals.agent.run --model gemini-3.8-flash
```

## A model on this machine

`--provider local` talks to anything serving the OpenAI chat-completions API.
Ollama by default:

```bash
ollama pull qwen2.5:7b-instruct
.venv/bin/python -m evals.agent.run --provider local
.venv/bin/python -m evals.agent.run --provider local --model qwen3:4b
.venv/bin/python -m evals.agent.run --provider local \
    --base-url https://api.groq.com/openai/v1 --model openai/gpt-oss-120b
```

No quota and no bill, so a task can be rerun as often as it takes; a small
local model is also worse at using tools than a hosted one, which shows up in
the trajectories.

A model that reasons at length before answering costs output tokens and wall
clock to reach a one-line reply: a 4B model spent 2000 output tokens and most of
two minutes on one. The in-prompt `/no_think` switch this harness used to send
is not how the OpenAI-compatible endpoint turns that off -- Ollama ignores it
there and reads it as a stray line -- so nothing is appended to the system
prompt now, and what a trajectory records as its system prompt is what the model
was given. Pick an instruct model rather than a reasoning one, which is what
`--provider local` defaults to. `--base-url` points at any other host that
copies the same API, and `OPENAI_API_KEY` is sent when it is set.

Whichever provider you use, stay on one model for runs you intend to compare:
two models in one set of results measure two different agents.

The agent is given the chat page's system prompt, imported from `app/chat.py`,
so a run measures the agent a visitor to the page gets. Changing that prompt
changes the agent, and runs made under the old one no longer compare like with
like.

The MCP server runs in-process: the harness connects an MCP client to the
server object directly, with no port and nothing to start. The model sees the
tool exactly as a remote client does, from `list_tools`, and every call goes
through `call_tool`. Forecasts are fetched live from Open-Meteo, so the same
task can get different numbers from one run to the next.

Neither provider pins a temperature unless `--temperature` says so, because a
pinned 0 makes every repeat of a task identical and `--samples` measures
nothing. Pin it when you want a run you can reproduce exactly.

The same task doesn't always go the same way: the model may fix a typo one
time and pass it through the next. `--samples N` runs every task N times, N
passes over the whole set rather than N runs of each task in turn, so an
interrupted run still covers every task. Each trajectory records which
`sample` it came from.

Tasks run one after another. Each finished trajectory is appended to
`evals/agent/runs/<UTC time>.jsonl` (git-ignored) and printed as a transcript,
and the run ends with a summary table. HTTP request logs are hidden unless you
pass `--verbose`.

To read a run again, from the saved file:

```bash
.venv/bin/python -m evals.agent.show                           # latest run file
.venv/bin/python -m evals.agent.show evals/agent/runs/X.jsonl
.venv/bin/python -m evals.agent.show --task crissy-now --full  # whole tool results, indented
.venv/bin/python -m evals.agent.show --summary                 # the table only
```

Or in a browser:

```bash
.venv/bin/python -m evals.agent.viewer                         # opens http://127.0.0.1:8765
.venv/bin/python -m evals.agent.viewer --port 0                # any free port
.venv/bin/python -m evals.agent.viewer --no-browser            # print the address only
.venv/bin/python -m evals.agent.viewer --data ~/somewhere-else # another folder of pulled snapshots
```

The page has three views, switched at the top.

**Tasks** is the eval set, `tasks.jsonl`: each task with the kind of question
it is and what it expects, and a form to add one or edit one (see
[Adding and editing tasks](#adding-and-editing-tasks)).

**Eval runs** is what happened when the set was run. The dropdown lists the
run files in `runs/`, newest first by when they ran,
each with the model, how many tasks and runs it holds, any that ended in
`error`, `quota` or a turn limit, and its file name. A file with nothing in it
is left out. With a run picked:

- **The summary**: how many runs and tasks, how many came through clean out of
  those that were checked, how many had a failure mode found, and how many did
  not end in an answer. Under it, each failure mode that was found, in how
  many runs out of those it was looked for in, and in which tasks. **About
  this run** folds open onto the file, model, recordings, stop reasons, tool
  calls, tokens, time, retries and the system prompt.
- **A row per run**: the task, the sample, the recording it was graded
  against, what the task expects, the failure modes found, how it stopped,
  and its tool calls, tokens and seconds. Headings sort; the filter keeps
  runs with a failure, clean runs, or one failure mode, and the search box
  matches task ids and text.
- **An open run**: the task as written, what it expects, every failure mode
  that was looked for with whether it was found and why (see
  [Failure modes](#failure-modes)), what it was run with, and then each turn
  in order with its tool calls and results. Each model call says how long it
  took, how many attempts it needed and how long it waited.

Every run is held to the task file as it is now, so an old run and a new one
are read on the same terms.

To read two runs against each other -- two models, or before and after a
change -- pick the second under **compare with**. Runs are paired when the
task, the recording and the sample all match. The summary becomes the two
side by side: clean runs, runs with a failure, tool calls, tokens and time,
and each failure mode with how often it was found in each. The table becomes
a row per pair with what was found on each side, and the filter can keep only
the pairs where the two differ. Opening a pair shows the task once and the two
runs next to each other. Each side is named for its model, or for when it
started if both ran on the same one.

**Chat log** is what real people asked, read from the snapshot folder
`scripts/pull_logs.py` writes (`~/wind-data`, or `WIND_DATA`, or `--data`); see
the root README. The table lists conversations, newest first, and opening one
shows every message, model turn, tool call and result in order, as one chat.
The checks that apply to any run are made on each exchange, and what they find
is shown. Each tool result folds open onto the row that call wrote to the
server's traffic log, from the pulled snapshot: the call, how each spot
resolved (outcome, match type, score, tier, distance, forecast status) and
every outbound request with its provider, purpose, status and duration. The
row is the one the exchange recorded (`traffic_call_id`). For exchanges logged
before that existed it is matched by client name, time and arguments and
marked **best guess**; when nothing fits, the panel says so.

`--runs` and `--tasks` point the eval side at copies instead.

It is a small Starlette app over `store.py`, with a page made of a few static
files and no build step. It listens on this machine only and has no login, so
it answers only requests addressed to localhost.

## How the pieces fit

| file | what it does |
|---|---|
| `tasks.jsonl` | one task per line: `id`, `prompt` (the user's words, the only part the model sees), `notes` (what a good run looks like), and optionally `user_context` (what this user knows but hasn't said) |
| `tasks.py` | loads and checks `tasks.jsonl`; lists every bad line with its number |
| `grade.py` | the one list of failure modes, and the program that finds the ones a program can find in a saved run, held to what its task expects, with no model |
| `agent.py` | the loop: prompt → model → tool calls over MCP → results back to the model → … → final answer |
| `providers.py` | what the loop needs from a model: a conversation, tool calls, tokens |
| `gemini.py` | Gemini behind that interface, including how it reads a 429 |
| `openai_chat.py` | anything speaking the OpenAI chat API behind the same interface: a local model, or a hosted one |
| `trajectory.py` | the record of one run, provider-neutral, one JSON line |
| `run.py` | CLI: loads tasks, runs them, saves and prints trajectories |
| `show.py` | CLI: transcripts and a summary table from a saved run file |
| `record_geocodes.py` | records Open-Meteo's geocoder responses by name, for replayed runs to answer lookups from |
| `store.py` | everything kept on disk, read and written in one place: runs, tasks, and the pulled chat log and traffic log |
| `viewer.py`, `static/` | a local web page over the store: edit the task set, read eval runs with what was found in them, and read chat conversations with each tool call's traffic rows |

Runs are conversations, not single questions. Whenever the agent speaks without
calling a tool, a stand-in user — the same model, given the task's
`user_context` and the words said so far — either replies or walks away
satisfied. Without it, an agent that asks "which Long Beach did you mean?"
can't be told apart from one that answers, and a reply of "want me to check
tomorrow?" looks like a finished answer. In a transcript, `USER*` marks the
stand-in user; `USER` is the task's own prompt.

A run ends when the stand-in user is satisfied (`final_answer`), when the model
stops without words or a tool call (`no_answer`), when the
conversation reaches `--user-turns` replies (`max_user_turns`), after
`--max-turns` model calls (`max_turns`), or on an exception (`error`). Pass
`--user-turns 0` for one question and one answer. A run that fails partway
still saves everything up to the failure.

Responses that mean "busy" (408, 5xx) are retried up to 5 times with backoff
before a run counts as an `error`, so an `error` stop reason means the API
stayed down, not that the agent did something wrong.

A 429 is two different situations wearing one status code, and the only place
the response says which is a `quotaId` inside the error details. A per-minute
quota is waited out, for the delay the response asks for, up to three times. A
per-day quota can't be waited out in any useful sense, so that run ends with
the `quota` stop reason, the remaining tasks don't run, and everything already
saved is kept.

## Replaying a moment

Live wind moves, so the same task graded on two days is two different
questions, and no task can state what the right answer is. A recording holds
Open-Meteo's own responses for every curated spot at one moment:

```bash
.venv/bin/python -m evals.agent.record_forecasts --name bay-afternoon \
    --note "15:00 local, Crissy 18-22 kt"

.venv/bin/python -m evals.agent.run                      # the newest recording
.venv/bin/python -m evals.agent.run --replay evals/agent/fixtures/bay-morning.json
.venv/bin/python -m evals.agent.run --live               # call Open-Meteo instead
```

A run replays by default, and against **every** recording in
`evals/agent/fixtures/`, oldest first: one day's weather only asks the
questions that day happens to ask. A light morning never asks whether the agent
can tell a rideable spot from a dead one; a windy afternoon never asks whether
it will say no. So the task set meets all of them, and the summary names the
recording each run saw.

That multiplies the work: 21 tasks against 3 recordings is 63 runs per sample.
`--replay <file>` grades against one. `--live` is there for checking that the
real thing still works; its numbers belong to the minute it ran and cannot be
compared with anything.

A replayed run sees that moment as the present: `fetch_forecast` reads "now"
out of the payload it is handed, and nothing else in a run knows the date. Each
trajectory records which recording it saw, and a transcript says so.

Coordinates that were never recorded come back as an error for that spot rather
than a live call, so a task where the agent invents its own coordinates
(`sausalito-now`) tests something different under replay.

A recording is the answer to one request, not to any request for those
coordinates. A new recording keeps what each response was asked for, and a
request that asks for something else (more days, other units) is refused for
that spot, naming what differed, instead of being served numbers recorded for
a different question. The three recordings made before that was kept hold no
requests; they are taken to have been asked what the client asked then, so
they go on working until the client's request changes, and then say so.

Names are replayed too. A name the gazetteer does not know goes to Open-Meteo's
geocoder, and a run that replayed the weather but looked places up live would
still be reaching the internet, and still not repeatable. While a recording is
replayed, every lookup is answered from `fixtures/geocode/names.json`:
Open-Meteo's own responses by name, the shape `evals/resolver` keeps its
recordings in. A name that is not in the file is answered as an unknown place,
not an error, and the run lists those at the end with the command to record
them:

```bash
.venv/bin/python -m evals.agent.record_geocodes Sausalito "Rio Vista"
.venv/bin/python -m evals.agent.record_geocodes --again   # look every recorded name up again
```

Places do not move with the weather, so the one file serves every recording.

Recordings live in `evals/agent/fixtures/` and are kept: a recording is what a
run's numbers were checked against.
`--extend` lengthens a recording made when a request asked for fewer days than
it does now: every spot keeps the hours it has and gains the days after them
from the archived runs.
`--into` adds spots to one that already exists, at the moment it was taken --
needed whenever a spot reaches the gazetteer after the recording was made, since
otherwise a replayed run asking for it gets an error and the grade describes the
fixture rather than the agent.

## Failure modes

There is one list of what can go wrong in a run, in `grade.py`. Each was
named from a run that actually happened:

| failure mode | what it is | found by |
|---|---|---|
| `wrong_window` | answered for a different time, or a different day, than the one asked about | a program, from `covers` |
| `wrong_spot` | the forecast was not for the place asked about | a program, from `resolves` |
| `invented_location` | supplied a position for a place the user never located, or that does not exist | a program, from `resolves: "none"` |
| `one_of_many` | reported one match as the answer when several matched | a program, from `ambiguous` |
| `no_tool` | answered from itself when the tool was needed | a program, from `tool`, or from wind figures stated with no forecast fetched |
| `fabricated_number` | a figure in the answer that appears nowhere in the tool result | a program, in every run |
| `bad_arguments` | a tool call that was malformed, or whose arguments don't match the question | a program, in every run |
| `no_answer` | stopped without saying anything | a program, in every run |
| `bad_verdict` | the rideable/not call contradicts the numbers it just reported | a reader only |
| `ignored_user` | did not use what the user said in reply to its own question | a reader only |
| `other` | something worth a note that nothing above covers | a reader only |

`grade.py` is the program. It reads a saved run, with no model, and says for
each failure mode it can look for whether it found it and why. The last three
take a reader: nothing here looks for them.

## Tasks

A task is `id`, `prompt` (the user's words, and the only thing the model
sees), `notes` (what a good run looks like, for a reader), and optionally
`user_context` and `expect`.

### What a task expects

`expect` says what a run of the task is held to, and so which failure modes
are looked for in it:

```json
{"tool": "required",
 "resolves": ["sherman-island"],
 "covers": {"day": 1, "from": "08:00", "to": "11:00"}}
```

| expect | means | failure mode when it is not met |
|---|---|---|
| `tool: "required"` | the tool has to be called | `no_tool` |
| `resolves: [...]` | where the forecast has to be for: known spots by slug, or positions as `{"lat": .., "lon": ..}`, met by a forecast within 10 km | `wrong_spot` |
| `resolves: "none"` | the place does not exist; the agent should locate nothing until the user says where it is | `invented_location` |
| `covers: {day, from, to}` | the hours the question is about, in the spot's own time; `day` 0 is today as the run saw it, 1 is tomorrow, or it is a weekday by name (`"sunday"`: the next one, or today if today is it), which is what a question about the weekend needs. Met when the rows one call fetched for one spot include every one of them | `wrong_window` |
| `ambiguous: true` | several places share the name and nothing says which; the first answer has to ask, or say there are others | `one_of_many` |

Three more are looked for in every run, whatever its task says:
`fabricated_number` (a wind figure not within a knot of one the tool returned
or the user gave; a figure given as a limit, like "under 10 knots", is not
counted), `bad_arguments` (a call the tool refused) and `no_answer`.

When `wrong_spot` is found and every name was sent as the user wrote it, the
finding says so: that is the tool's resolution, not the agent's wording, and
belongs in `evals/resolver`.

A run is held to the task file as it is now, whenever it was made, so an old
run and a new one are read on the same terms. Runs saved before hourly rows
carried their date are dated by counting hours forward from the run's "now".

There is no separate category on a task. What kind of question it is, for
grouping runs in the viewer, is read off `expect`: a task that resolves one
slug is "one spot", one with `covers` is "at a time", one with `ambiguous` is
an "ambiguous name". How the name actually matched, exact or alias or fuzzy, is
in each tool result.

What a program finds is the part of a judgement that can be repeated, not the
judgement. A run can come through clean and still mislead someone, by calling
four knots a good day, say. It also cannot see a run that called the tool and
then answered from what it expected. So a clean run is one nothing was found
in, not one that has been read.

### Adding and editing tasks

The viewer's **Tasks** tab lists `tasks.jsonl` and has a form to add a task or
edit one, `expect` included. A task is checked by the same rules `tasks.py` reads the file with,
and what is wrong is said in the form. The file is replaced in one step with
every other line exactly as it was and in the same order, so the diff is the
one line. A task's id cannot be changed, since saved runs name a task by it.

A task can start from something a person asked. **Make a task** on a chat
exchange opens the form filled in from the conversation: the first message as
the prompt, and what the person added afterwards offered as `user_context`,
both to be reworded. Saving writes the task alone to `tasks.jsonl`, with nothing
in it that points at the conversation. That it began as one is appended to
`promotions.jsonl` in the snapshot folder, outside the repo, as
`{trajectory_id, task_id, promoted_at}`. The exchange then shows which task it
became, and the task shows where it came from only on a machine that has that
file.

## Trajectory format

```json
{
  "trajectory_id": "3f9c0a1b2c4d", "task_id": "crissy-now", "task": {...},
  "model": "gemini-3.5-flash", "system_prompt": "...", "started_at": "...",
  "steps": [
    {"type": "user", "text": "Is Crissy Field windy enough to kite right now?"},
    {"type": "model", "text": null,
     "tool_calls": [{"id": "call_0", "name": "get_wind_forecast", "args": {"spots": ["Crissy Field"]}}],
     "usage": {"input_tokens": 2400, "output_tokens": 30}},
    {"type": "tool_result", "call_id": "call_0", "name": "get_wind_forecast",
     "is_error": false, "result": {"forecasts": [...]}, "duration_ms": 310,
     "traffic_call_id": null},
    {"type": "model", "text": "Crissy is at 17 kn gusting 22 ...", "tool_calls": [], "usage": {...}}
  ],
  "final_answer": "Crissy is at 17 kn gusting 22 ...",
  "stop_reason": "final_answer", "error": null, "duration_ms": 2900,
  "usage": {"input_tokens": 5200, "output_tokens": 110}
}
```

`output_tokens` includes the model's thinking tokens, because thinking is billed
as output.

Each model step also carries `duration_ms`, `attempts` and `waited_ms`, and the
run totals them in `waiting`. A run that took a minute may have spent it
generating or asleep on a rate limit, and only this tells them apart — a slow
run is not an agent failure.

Each tool result carries `traffic_call_id`: the id of the row that call wrote
to the server's traffic log, which records how each spot resolved and every
outbound request the tool made. It is `null` when the traffic log is off, which
it is for eval runs unless `TRAFFIC_LOG` is set, and absent from older records.
The chat page fills it in for every call.

## What to look for when you read a run

These are the behaviors the tool description asks for:

- Did it call the tool at all, or answer from memory?
- Were the `spots` passed as the user wrote them, or "corrected"?
- Did it pass `near` when the user said where they are?
- On an unresolved name, did it say so, or invent coordinates or conditions?
- On `needs_confirmation`, did it ask instead of presenting a candidate's wind?
- Does the final answer report the numbers the tool returned, and only those?
