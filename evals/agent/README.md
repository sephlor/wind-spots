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
changes the agent, and a baseline recorded under the old one no longer compares
like with like: record a new one.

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
.venv/bin/python -m evals.agent.viewer --data ~/somewhere-else # another folder of pulled snapshots
```

It has two sources, switched at the top of the page. **Eval runs** are this
folder's `runs/` and `graded/`. **Chat** is the chat page's log, read from the
snapshot folder `scripts/pull_logs.py` writes (`~/wind-data`, or `WIND_DATA`, or
`--data`); see the root README. A chat log is shown a conversation at a time:
the table lists conversations, and opening one shows every message, model turn,
tool call and result in order, as one chat. Eval run files keep the table of
runs described here.

Each run file in the dropdown is labeled with when it started, the model, how
many tasks and samples it covers, and any runs that ended in `error`, `quota`
or `max_turns`. It lists `runs/` and `graded/` together; `--runs`, `--labels`
and `--tasks` point it at copies instead.

Beyond the steps themselves, it shows what the record carries about a run:

- **What went wrong**: a failures column and a filter by failure mode. On an
  open run, every failure mode that was looked for, whether it was found and
  why, and where a label has confirmed it, struck it or added one of its own
  (see [Failure modes](#failure-modes)).
- **Labels**, read from `labels.jsonl` (or `--labels`): a verdict column and
  filter, and on an open run the verdict and note, with the form to add one
  (see [Labelling](#labelling)).
- **The kind of question**, read off what the task expects: one spot, several,
  an ambiguous name, a place off the list, an unknown place, no spot named, no
  forecast needed, and whether it asks about a particular time. A column and
  a filter.
- **The recording** a run was graded against, or `live`: a column and a filter
  when a file holds more than one, and the recording's name, when it was made
  and how many spots it covers on an open run.
- **Time and retries**: columns for retries and seconds spent waiting, and on
  each model call how long it took, how many attempts it needed and how long it
  waited. A run that was slow because it sat out a rate limit reads that way.

- **The traffic log**, on a chat exchange: each tool result folds open onto the
  row that call wrote to the server's traffic log, from the pulled snapshot.
  It shows the call, how each spot resolved (outcome, match type, score, tier,
  distance, forecast status) and every outbound request with its provider,
  purpose, status and duration. The row is the one the exchange recorded
  (`traffic_call_id`). For exchanges logged before that existed it is matched
  by client name, time and arguments and marked **best guess**; when nothing
  fits, the panel says so. Eval runs are made with the traffic log off, and
  the panel says that instead.

- **The baseline**: one run kept as the one to beat, in
  `graded/baseline.jsonl`. With any other run open, **Compare with the
  baseline** pairs each of its trajectories with the baseline's run of the
  same task under the same recording, and the table becomes one row per pair:
  how each ended, how many tool calls it made, which hours came back, tokens
  and time, as *before → now* wherever they differ. Above it, the totals sit
  side by side and each changed pair is listed with what moved. A filter keeps
  only the pairs that changed, or only those that did not. Click a pair to
  read the two runs side by side, baseline on the left.

  Failure modes are what make this more than a description of what moved.
  Each pair shows its failures as *before → now*, the totals count the runs
  with a failure and each failure mode on either side, and every one that
  came or went is named: `wrong_window found → clear`. Both sides are held to
  the task file as it is now, so the comparison is on the same terms whenever
  the baseline was made.

  Two runs of the same task never match word for word, so beyond that a pair
  counts as changed when it ended differently, asked the tool something
  different, or got different hours back, not when the wording moved. Whether
  a change is an improvement is finally a person's call: label both sides and
  the verdict column shows `bad → good`, and the totals count it.

  **Make this run the baseline** copies the open run over the baseline, ids
  included, so labels already given to it carry over. Do it once a change has
  been read and accepted, the way `evals/resolver` updates its own.

A column or filter appears only when the open file has something to put in it,
so an old run file looks as it always did.

It is a small Starlette app over `store.py`, with a page made of a few static
files and no build step. It listens on this machine only and has no login, so
it answers only requests addressed to localhost.

## How the pieces fit

| file | what it does |
|---|---|
| `tasks.jsonl` | one task per line: `id`, `prompt` (the user's words, the only part the model sees), `notes` (what a good run looks like), and optionally `user_context` (what this user knows but hasn't said) |
| `tasks.py` | loads and checks `tasks.jsonl`; lists every bad line with its number |
| `grade.py` | finds the failure modes a program can find in a saved run, held to what its task expects, with no model |
| `agent.py` | the loop: prompt → model → tool calls over MCP → results back to the model → … → final answer |
| `providers.py` | what the loop needs from a model: a conversation, tool calls, tokens |
| `gemini.py` | Gemini behind that interface, including how it reads a 429 |
| `openai_chat.py` | anything speaking the OpenAI chat API behind the same interface: a local model, or a hosted one |
| `trajectory.py` | the record of one run, provider-neutral, one JSON line |
| `run.py` | CLI: loads tasks, runs them, saves and prints trajectories |
| `show.py` | CLI: transcripts and a summary table from a saved run file |
| `labels.py` | the one list of failure modes, the verdicts, and how a judgement is stored |
| `record_geocodes.py` | records Open-Meteo's geocoder responses by name, for replayed runs to answer lookups from |
| `store.py` | everything kept on disk, read and written in one place: runs, labels, tasks, and the pulled chat log and traffic log |
| `viewer.py`, `static/` | a local web page over the store: read runs and chat conversations, label them, open a tool call onto its traffic rows, and edit the task set |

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

## Failure modes

There is one list of what can go wrong in a run, in `labels.py`. Each was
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
each failure mode it can look for whether it found it and why. A label is a
person's reading of the same run in the same words: it confirms what the
program found, strikes what is not really there, and adds what only a reader
sees. So a run has one list of failures, and each entry says who found it.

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
| `covers: {day, from, to}` | the hours the question is about, in the spot's own time; `day` 0 is today as the run saw it, 1 is tomorrow. Met when the rows one call fetched for one spot include every one of them | `wrong_window` |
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
four knots a good day, say. Over the 33 labelled runs, 20 of the 21 a person
judged good come through with nothing found, and the one that does not carries
a failure the person gave it too. Of the 12 judged bad, something is found in
8. `wrong_window` is found in 6 of the 8 runs it was given to and in no run
it was not. What is missed is mostly `no_tool` given to a run that did call
the tool and then answered from what it expected, which nothing here can
see. `tests/test_grade.py` holds the grader to those figures.

### Adding and editing tasks

The viewer's **Tasks** tab lists `tasks.jsonl` and has a form to add a task or
edit one, `expect` included. A task is checked by the same rules `tasks.py` reads the file with,
and what is wrong is said in the form. The file is replaced in one step with
every other line exactly as it was and in the same order, so the diff is the
one line. A task's id cannot be changed, since labels and saved runs name a
task by it.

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

## Labelling

A stop reason says a run finished, not that it was any good: every failure
found so far ends as `final_answer`. So runs are read and judged by hand, in the
viewer:

```bash
.venv/bin/python -m evals.agent.viewer
```

Under every run, and every exchange of a chat conversation, there is a form: a
verdict, the failure modes, a note. The verdict is about the person who asked
-- good means they would be served, bad means it would mislead or waste them.
The failure modes are for whatever went wrong in the run, each shown with what
it means.

The form opens with what the program found already ticked. Leaving a tick
confirms it. Clearing one strikes it: the label records it as `rejected`, a
false alarm, which is how an expectation that is too strict shows up. Ticking
another adds what the program did not or could not find; the three only a
reader can tell are marked.

Verdict and failure modes are separate questions, and both get asked whichever
way the verdict went. A bad run needs at least one failure mode. A good run
takes them too, for a defect that never reached the person: `rio-vista-now`
opened with a malformed call, `lon` sent as a list, and retried in the same
turn, which is a real fault and a good answer. One axis has to throw one of
those away. The tally, folded under the line that says how much of the open
file is labelled, counts the failure modes found in runs that still served
separately, since one that only ever appears there is one the agent recovers
from.

The same line says how many runs in the file are still unlabelled, and **Next
unlabelled** opens the next one, so this can be done in sittings. The verdict
filter has "not labelled" too.

Labels for eval runs go to `evals/agent/labels.jsonl`, one line per label,
carrying enough of the run (task, sample, model, recording) to be read on its
own. Labelling a run again appends another line; the later one is the run's
verdict and the earlier stays, shown as superseded. Labels for chat exchanges
go to `chat-labels.jsonl` in the snapshot folder, outside the repo with the
conversations they are about, and never into `labels.jsonl`. A label belongs to
one exchange; there is no verdict on a conversation as a whole.

Label before trusting anything that scores automatically. A judge tuned against
labels it helped write agrees with itself, which measures nothing; the program
here is measured against labels given before it existed.

## What to look for when you read a run

These are the behaviors the tool description asks for:

- Did it call the tool at all, or answer from memory?
- Were the `spots` passed as the user wrote them, or "corrected"?
- Did it pass `near` when the user said where they are?
- On an unresolved name, did it say so, or invent coordinates or conditions?
- On `needs_confirmation`, did it ask instead of presenting a candidate's wind?
- Does the final answer report the numbers the tool returned, and only those?
