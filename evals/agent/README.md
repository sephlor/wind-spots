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
.venv/bin/python -m evals.agent.run --category alias    # one category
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

A run file that has been labelled is moved to `evals/agent/graded/`, which is
kept. A label is one person's reading of one trajectory, and an agreement figure
measured against labels whose trajectories nobody else can open is a figure you
have to take on trust.

To read a run again, from the saved file:

```bash
.venv/bin/python -m evals.agent.show                           # latest run file
.venv/bin/python -m evals.agent.show evals/agent/runs/X.jsonl
.venv/bin/python -m evals.agent.show --task crissy-now --full  # whole tool results, indented
.venv/bin/python -m evals.agent.show --summary                 # the table only
```

Or in a browser, where a run file is a table you can filter and sort, and a
click on a row opens that trajectory with its tool results folded. To read two
side by side, press L on one row and R on another, then Compare. The two can
come from different run files, so the same task can be compared across
samples, models or days. Drag the handle under the table, or the one between
the two sides, to resize them; double-click a handle to reset it:

```bash
.venv/bin/python -m evals.agent.viewer                         # opens http://127.0.0.1:8765
.venv/bin/python -m evals.agent.viewer --port 0                # any free port
.venv/bin/python -m evals.agent.viewer --no-browser            # print the address only
.venv/bin/python -m evals.agent.viewer --runs ~/chat-logs      # some other folder of run files
```

Each run file in the dropdown is labeled with when it started, the model, how
many tasks and samples it covers, and any runs that ended in `error`, `quota`
or `max_turns`. It lists `runs/` and `graded/` together unless `--runs` names
other folders.

Beyond the steps themselves, it shows what the record carries about a run:

- **Labels**, read from `labels.jsonl` (or `--labels`): a verdict column, a
  filter by verdict and by failure category, and on an open run the verdict,
  each category with what it means, and the note.
- **The recording** a run was graded against, or `live`: a column and a filter
  when a file holds more than one, and the recording's name, when it was made
  and how many spots it covers on an open run.
- **Time and retries**: columns for retries and seconds spent waiting, and on
  each model call how long it took, how many attempts it needed and how long it
  waited. A run that was slow because it sat out a rate limit reads that way.
- **Chat exchanges**: the chat page's log is in the same format, so a file of
  it shows the conversation each line belongs to and which message it was.

A column or filter appears only when the open file has something to put in it,
so an old run file looks as it always did.

It uses the standard library only and listens on localhost unless `--host`
says otherwise. It has no login of its own, so `--host` is for running it
behind something that does: the page asks for everything by relative address,
and works unchanged under a proxy's path prefix.

## How the pieces fit

| file | what it does |
|---|---|
| `tasks.jsonl` | one task per line: `id`, `category`, `prompt` (the user's words, the only part the model sees), `notes` (what a good run looks like), and optionally `user_context` (what this user knows but hasn't said) |
| `tasks.py` | loads and checks `tasks.jsonl`; lists every bad line with its number |
| `agent.py` | the loop: prompt → model → tool calls over MCP → results back to the model → … → final answer |
| `providers.py` | what the loop needs from a model: a conversation, tool calls, tokens |
| `gemini.py` | Gemini behind that interface, including how it reads a 429 |
| `openai_chat.py` | anything speaking the OpenAI chat API behind the same interface: a local model, or a hosted one |
| `trajectory.py` | the record of one run, provider-neutral, one JSON line |
| `run.py` | CLI: loads tasks, runs them, saves and prints trajectories |
| `show.py` | CLI: transcripts and a summary table from a saved run file |
| `labels.py` | the failure categories, and how a judgement is stored |
| `label.py` | CLI: read trajectories one at a time and say what each got wrong |
| `record_geocodes.py` | records Open-Meteo's geocoder responses by name, for replayed runs to answer lookups from |
| `viewer.py`, `viewer.html` | a web page for browsing saved run files, their labels, and the chat log |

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

Recordings live in `evals/agent/fixtures/` and are kept, for the same reason
graded runs are: a recording is what a label's numbers were checked against.
`--into` adds spots to one that already exists, at the moment it was taken --
needed whenever a spot reaches the gazetteer after the recording was made, since
otherwise a replayed run asking for it gets an error and the grade describes the
fixture rather than the agent.

## Task categories

Each task has one `category`, the behavior it exercises:

| category | the task is |
|---|---|
| `exact` | a spot by its canonical name |
| `alias` | local slang or a short name the tool knows |
| `fuzzy` | a misspelling; weak matches should make the agent ask |
| `homonym` | a name shared by spots in different places; `near` decides |
| `unresolved` | a name the tool can't place; say so or supply coordinates |
| `coordinates` | the user gives a position rather than a name |
| `multi_spot` | several spots in one question |
| `open_ended` | the user doesn't name a spot; the agent has to pick |
| `no_tool` | a wind-sports question that needs no forecast |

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

## Labelling

A stop reason says a run finished, not that it was any good: every failure
found so far ends as `final_answer`. So runs are read and judged by hand.

```bash
.venv/bin/python -m evals.agent.label                    # the latest run
.venv/bin/python -m evals.agent.label --task crissy-now  # one task
.venv/bin/python -m evals.agent.label --tally            # what the labels say so far
```

Each trajectory is printed, then: good, bad, skip or quit. That verdict is about
the person who asked -- good means they would be served, bad means it would
mislead or waste them. Then categories, for whatever went wrong in the run,
and a note.

The two are separate questions, and both get asked whichever way the verdict
went. A bad run needs at least one category. A good run takes them too, for a
defect that never reached the person: `rio-vista-now` opened with a malformed
call, `lon` sent as a list, and retried in the same turn, which is a real fault
and a good answer. One axis has to throw one of those away. `--tally` counts the
categories found in runs that still served separately, since a category that
only ever appears there is one the agent recovers from.

Labels go to `evals/agent/labels.jsonl`, one line per trajectory, carrying
enough of the run (task, sample, model, recording) to be read on its own. A
trajectory already labelled is passed over, so this can be done in sittings.

The categories were each named from a run that actually happened:
`fabricated_number`, `wrong_window`, `day_confusion`, `bad_verdict`,
`bad_arguments`, `no_tool`, `name_changed`, `invented_location`, `one_of_many`,
`ignored_user`, `no_answer`, `other`.

Label before building anything that scores automatically. A judge tuned against
labels it helped write agrees with itself, which measures nothing.

## What to look for when you read a run

These are the behaviors the tool description asks for:

- Did it call the tool at all, or answer from memory?
- Were the `spots` passed as the user wrote them, or "corrected"?
- Did it pass `near` when the user said where they are?
- On an unresolved name, did it say so, or invent coordinates or conditions?
- On `needs_confirmation`, did it ask instead of presenting a candidate's wind?
- Does the final answer report the numbers the tool returned, and only those?
