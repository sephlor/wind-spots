# wind-spots

An [MCP](https://modelcontextprotocol.io) server that returns live wind
forecasts for wind-sports spots built with Claude. It resolves free-text spot names — "3rd ave",
"jeri", "los lances" — to launch coordinates, then fetches conditions from
[Open-Meteo](https://open-meteo.com).

> The hosted server is no longer running. The deployment notes below are kept
> for anyone running their own.

## Layout

| File | Description |
|---|---|
| `app/models.py` | The DTOs that cross the resolver boundary. Frozen, `as_dict()` on everything, designed as if `Resolver.resolve()` were an HTTP call. `Spot` and `Region` validate their fields on construction; `Spot.from_dict()` is the strict reader for data rows. |
| `app/gazetteer.py` | `load_spots()` reads every `data/*.json` and raises `SpotDataError` listing every malformed row; `Gazetteer` indexes them into name/alias dicts plus a flat tuple for fuzzy matching. |
| `app/resolver.py` | `Resolver(gazetteer, geocoder).resolve(query, bias) → ranked candidates` (async). Exact → alias → fuzzy, all three, deduped by spot id; then the geocoder, only if those found nothing (see [Geocoding](#geocoding)). Fuzzy skips queries and names under 4 characters, and matches below a confidence bar are asked about, not forecast (see [The tool](#the-tool)). |
| `app/geocode.py` | `Geocoder`, the port the resolver depends on, and `OpenMeteoGeocoder`, its one backend. Returns every plausible result and never picks one; each call is written to the traffic log. |
| `app/forecast.py` | One Open-Meteo call, one exception type, each call written to the traffic log. Knows nothing about spot names. |
| `app/ratelimit.py` | `DailyBudget`, a per-UTC-day cap on outbound calls to an upstream. |
| `app/audit.py` | The traffic log: every tool call, each spot, and every outbound API call. Misses are the point. |
| `app/demo.py`, `app/demo.html` | The demo page at `/demo`: a text box and a Run button that show the request sent to the tool and the response. |
| `app/chat.py`, `app/chat.html` | The chat page at `/chat`: a model in front of the same tool. |
| `app/server.py` | MCP glue. The tool's request and response types, one tool, per-spot error isolation, and the demo page's routes. |
| `evals/resolver/` | The resolver eval set and harness (see [evals/resolver/README.md](evals/resolver/README.md)). |
| `evals/agent/` | The agent trajectory harness: runs a model against the tool over a task set, records each run, and finds what went wrong in it (see [evals/agent/README.md](evals/agent/README.md)). |
| `scripts/pull_logs.py` | Copies the chat log and a consistent snapshot of the traffic log from the server to this machine (see [Reading the logs locally](#reading-the-logs-locally)). |

Two rules keep it composable: **resolution knows nothing about weather, and
forecast knows nothing about spot names.** Domain logic does not belong in
`server.py`.

## Run it locally

```bash
cp .env.example .env          # set PUBLIC_HOST=wind.localhost
docker compose up -d --build
curl -i http://wind.localhost/mcp
```

A **400 "Missing session ID"** is success — a plain GET isn't a valid MCP
handshake, but it proves the route is mounted and the Host guard passed.

Then point [MCP Inspector](https://github.com/modelcontextprotocol/inspector)
at `http://wind.localhost/mcp` (transport: Streamable HTTP).

Tests run on the host, not in the container:

```bash
.venv/bin/pip install -r requirements-dev.txt   # first time only
.venv/bin/pytest -q                 # from the repo root; all offline
```

`requirements.txt` is what the server image installs and nothing more.
`requirements-dev.txt` adds the eval harnesses, the test runner and Datasette on top.

| Test file | Covers |
|---|---|
| `tests/test_resolver.py` | Resolver behaviour on a small fixed corpus: layers, scoring, bias, JSON round-trips, resolution/forecast separation. |
| `tests/test_gazetteer.py` | `normalize()` and the name/alias indexes on a small fixed corpus; loading and validating spot rows. |
| `tests/test_gazetteer_data.py` | Checks over the real data: every row loads, the data policy (see [Spot data](#spot-data)), and through the resolver, every name and alias is reachable and bias never removes a candidate. `-k "not resolver"` runs only the fast row checks. |
| `tests/test_geocode.py` | The geocoder against a mock transport: parsing, the landform filter, malformed results, failures, the budget, and the rows each call logs. |
| `tests/test_server_geocode.py` | The tool end to end with a stub geocoder: the note and attribution on a geocoded spot, no lookup without a `near` hint or when the caller gave coordinates. |
| `tests/test_forecast.py` | The Open-Meteo client, against a recorded fixture, and the rows each call logs. |
| `tests/test_ratelimit.py` | The daily budget: exhaustion, day rollover, and how the forecast client reports it. |
| `tests/test_demo.py` | The demo page: what it serves, what a run sends to the tool and returns, and its input and daily limits. |
| `tests/test_traffic_log.py` | The traffic log tables and summary view, what a tool call writes, and how external calls link to it. |

`conftest.py` sets `TRAFFIC_LOG=off` and `CHAT_LOG=off` before anything imports
the server, so a test run never writes to the traffic log or needs a chat log.

## The tool

`get_wind_forecast(spots, hours=6, near=None, start=None)`

`spots` is a list of names, or `{name, lat, lon}` objects for places the
gazetteer doesn't know. `near` is a coarse position used **only** to choose
between places that share a name — it orders candidates and never filters one
out. Every spot answers independently; one failure returns an error in that
spot's slot and never affects the others. Max 25 per call, overflow returned as
per-spot errors rather than dropped.

The response is `{"forecasts": [...], "attribution": ...}`, one entry per
requested spot, in order. It is typed (`ForecastResponse`), so the tool
publishes an output schema and returns structured content alongside the text.
Unset fields are left out rather than sent as `null`, so an entry's shape
says what happened:

| | `id`/`match_type`/`score` | `lat`/`lon` | `forecast` | `error` |
|---|---|---|---|---|
| resolved, fetched | yes | yes | yes | no |
| caller coordinates, fetched | no — plus a `note` | yes | yes | no |
| located, forecast failed | as above | yes | no | yes |
| too weak a match to act on | no — `needs_confirmation` and up to 3 `candidates` | no | no | yes |
| not located (unresolved, or over the limit) | no | no | no | yes |

**Time is local to the spot, and every hourly row carries its date.** A
forecast is `current` (conditions now, with the spot's local date and time),
`hourly` (one row per hour, each stamped like `2026-05-18T08:00`), and
`available_from` / `available_to`, the first and last hour there is any data
for. The date on a row is what keeps tomorrow's 08:00 from reading as today's.
`current` and every row also say which day of the week they are (`day`,
`"Sat"`), since a reader handed a bare date gets that wrong.

`start` and `hours` say which rows come back: `hours` rows beginning at
`start`. A caller usually does not know what day it is at the spot, so `start`
takes the day by name: `today`, `tomorrow` or a weekday, with an optional time
or part of the day (`tomorrow 08:00`, `tomorrow morning`, `saturday`,
`sat 14:00`, `today 18:00`, or just `18:00` or `evening` for today). A weekday
is the next one, or today if today is it. Morning starts at 06:00, afternoon
at 12:00, evening at 17:00 and night at 20:00. It takes a stretch of days too:
`weekend` (the coming Saturday and Sunday, or what is left of this one),
`this week` (today to Sunday) and `next week` (the Monday to Sunday after).
Those return every daytime hour, 08:00 to 20:00, of each day still to come,
and `hours` is not used. The forecast then carries `period`, which says which
days that came to at the spot: asked on a Sunday, the weekend is the rest of
today, and `period` says Saturday has passed. It also takes a local date (`2026-05-18`, the
start of that day) or date and time (`2026-05-18T08:00`). Either way it is read
in each spot's own time and takes no zone. Left out, the rows begin now.
Anything else is refused with what is accepted.
`hours` defaults to 6; `FORECAST_DEFAULT_HOURS` changes that.

The data reaches two weeks from local midnight today (`FORECAST_DAYS` in
`app/forecast.py`), which is as far as "next week" can be from any day of this
one. Every request to Open-Meteo asks for all of it, and the hours wanted are
picked out afterwards: which dates "Saturday" means is only known once the
answer says what day it is at the spot. A window that runs past the end comes
back shorter, and one that begins outside it, before or after, comes back with
no rows and a `no_data` message saying that `current` is the wind now, not at
the time asked about. Either way `available_to` says where the data stops, so
a question about a month from now can be answered with where the forecast
ends rather than a guess.

**A fuzzy match below a confidence bar is not acted on.** A typo of a known
spot scores well above it; a coincidental overlap of letters does not
(`FUZZY_CONFIRM_BELOW` in `app/resolver.py`). Such a spot comes back with
`needs_confirmation` and its closest candidates instead of a forecast, so the
caller asks the user rather than reporting the wrong place's wind. Caller
coordinates for that name are used instead, as for an unknown name.

**Resolution always runs, even when the caller supplies coordinates.** A known
name wins with its own launch coordinates; the caller's are a fallback for
names nothing resolves. That is deliberate twice over — known launch points
are the product, and running every name through the resolver is what puts
misses in the log. Only the geocoder is skipped: coordinates the caller has
already given are not worth a lookup.

### Geocoding

A name the gazetteer has never heard of is looked up on Open-Meteo's geocoding
API (GeoNames). It comes back as a candidate with `tier: geocoded`, and the
tool adds a `note` saying it is a map position rather than a launch, and the
geocoding credit to `attribution`. Three rules keep it from answering with the
wrong place:

- **Only with a `near` hint.** Without one there is nothing to check the answer
  against, and "the moon" is a town in Alabama. No hint, no lookup.
- **Only within the hint's radius** (250 km unless `radius_km` says otherwise).
  The geocoder lists places by how well known they are, so it is asked for 20
  and the nearest one is chosen: from the Bay Area, "Point Richmond" is the
  Californian one, not the Wisconsin one it lists first. Anything further away
  is dropped, and the spot comes back unresolved so the caller can supply
  coordinates.
- **Only a result named what was asked for**, and never a mountain, peak or
  ridge (`_NON_WATER_FEATURE_PREFIXES`).

Lookups are capped per UTC day (`OPEN_METEO_GEOCODE_BUDGET`, default 1000,
counted against the same Open-Meteo allowance as forecasts) and every one is
logged with `provider = 'open-meteo'`, `purpose = 'geocode'`. Names the
geocoder doesn't know, such as hyperlocal beach names, stay unresolved.

### Call budget

Open-Meteo calls are capped per UTC day (`OPEN_METEO_DAILY_BUDGET`, default
6000; the free tier allows 10,000). It counts outbound calls, so a request
naming twenty spots costs twenty, and it is the only limit on how much a
connector caller can spend. The [demo page](#demo-page) spends from the same
budget, under a daily cap of its own. Once spent, each spot answers with an
error until 00:00 UTC, and the traffic log records those calls with
`error = 'budget_exhausted'`. The count is in memory and starts over when the
server restarts.

## Demo page

`https://<PUBLIC_HOST>/demo` is a one-box page for testers: type a spot name, press
Run, and see the exact request (`get_wind_forecast` with `{"spots": [name],
"hours": 6}`) and the tool's response. `POST /demo/run` does the work, calling
the tool in-process, so it resolves, asks and logs as a connector call does.
Its calls are logged with client name `wind-demo-web`.

It is public and unauthenticated, so it is capped at `DEMO_DAILY_RUNS` runs per
UTC day across everyone (default 3000). A run is one Open-Meteo call, so this
also limits how much of the [call budget](#call-budget) the page can use. It
takes one name of up to 100 characters as plain text, and only `application/json`
bodies. Coordinates (to bias matching) and a number of hours aren't accepted yet;
every run asks for 6 hours.

Locally: `python -m app.server`, then open http://localhost:9463/demo.

## Chat page

`https://<PUBLIC_HOST>/chat` puts a model in front of the same tool: ask the way
you would ask a friend, and the page shows every tool call it made, with the
exact arguments and the exact response, above the reply. `POST /chat/send`
carries one message and returns the reply and those calls. Calls are logged with
client name `wind-chat-web` and the conversation's id as the session id, and
each tool result in the chat log names the traffic row its call wrote
(`traffic_call_id`), so a conversation can be followed from what was said to
what the tool did about it.

The model is any OpenAI-compatible endpoint, named by `CHAT_MODEL` and
`CHAT_BASE_URL` (`CHAT_API_KEY` when the host wants one). The default is a model
served locally by [Ollama](https://ollama.com); a deployment points it at a
hosted one, since this server cannot run a model itself.

It is public and unauthenticated, so it is capped three ways:
`CHAT_DAILY_MESSAGES` per UTC day across everyone (default 500),
`CHAT_MAX_MESSAGES` per conversation (default 12), and `CHAT_MAX_SESSIONS` held
in memory at once (default 200), oldest dropped first and everything forgotten
after an hour. Messages are up to 500 characters, `application/json` only.

Each exchange is appended to `CHAT_LOG` (default `/var/lib/wind/chat.jsonl`) in
the same trajectory format the eval harness writes, so what people actually ask
can be read beside the task set. That file is the page's output, so it has to be
writable: the server opens it once at startup and refuses to start if it
cannot, naming the path. `CHAT_LOG=off` runs without recording anything, on
purpose. A write that fails later loses that one exchange rather than failing
the visitor; it is counted, and warned about in the server's log on the first
failure and every tenth after.

An exchange the model could not answer is written down too, with why: `quota`
when the model refused for its usage limit, `error` for anything else. The
visitor is told which, since one means wait and the other means it is broken,
and the reason goes to the server's log.

Locally the default path is not writable, so say where the log goes:

```bash
ollama pull qwen2.5:7b-instruct
CHAT_LOG=./chat.jsonl python -m app.server   # or CHAT_LOG=off
```

The chat page opens in a browser on its own, since a local run has no
`PUBLIC_HOST` set. `NO_BROWSER=1` stops that; a deployment never opens
anything.

## Spot data

Every `*.json` file in `data/` is loaded into the corpus. To add a spot just
add a row.

| File | Spots | `tier` |
|---|---|---|
| `data/spots.json` | Hand-picked; most coordinates placed by hand at the launch. | mostly `curated`, a few `community` |
| `data/community.json` | Imported from a community-maintained map list (`source_refs` names it). | `community` |
| `data/windchaser.json` | Imported from Windchaser (`source_refs` holds the Windchaser spot id). | `community` |

`tier` travels with every resolved spot, so a caller can tell curated
coordinates from community ones.

The ULIDs are forever. Never re-mint or reformat them — every traffic-log row
and future cross-reference keys off them.

Rows are checked when they load (`Spot.from_dict` in `app/models.py`): unknown
or missing fields, an empty `id` or `name`, non-numeric or out-of-range
coordinates, lists given as strings, an unknown `tier`, and a malformed
`region` stop the server from starting and fail
`test_every_row_is_a_valid_spot`, with one error listing every bad row by file
and row number.

On top of that, `tests/test_gazetteer_data.py` checks the data policy:
duplicate or malformed ids (must be `spot_` + ULID), duplicate or empty slugs,
`(0, 0)` placeholder coordinates, aliases not stored in normalized form, and
aliases that repeat the spot's own name.

## Traffic log

Every `get_wind_forecast` call, and every outbound API call it makes, writes to
SQLite, misses included. A query that resolves to nothing is a folk name the
gazetteer hasn't learned, and it is invisible unless something writes it down.

| Table / view | One row per | Holds |
|---|---|---|
| `get_wind_forecast_calls` | call | time, duration, client name, session id, any exception, `schema_version`, and the raw `request_json` / `response_json` |
| `get_wind_forecast_schemas` | tool schema version | the tool's published input/output schema (titles and descriptions stripped), its hash, and when it was first seen |
| `get_wind_forecast_spots` | requested spot | query, how it was sent (`input_form`), caller `query_lat`/`query_lon`, `resolution_outcome` (`resolved`, `caller_coords`, `needs_confirmation`, `unresolved`, `over_limit`), matched spot, match type, score, tier, distance (for `needs_confirmation`, the best guess's match type, score, tier and distance, but no matched spot), `forecast_status` (`ok`, `failed`, `skipped`) and the `error` returned for that spot |
| `get_wind_forecast_calls_summary` (view) | call | `hours` and `near` pulled from the request, spot/located/forecast counts, and `status` (`ok`, `partial`, `failed`, `exception`) |
| `external_api_calls` | outbound call to a third-party API | `call_id` (the `get_wind_forecast_calls` row that made it, NULL outside a tool call), `provider`/`purpose` (e.g. `open-meteo`/`forecast`), `duration_ms`, `status` (`ok`, `error`), `http_status`, `lat`/`lon` or `query`, and `error` |

Logging is through a decorator on the tool (`TrafficLog.logs_calls` in
`app/audit.py`). A call and its spots are written in one transaction when the
call finishes. Spot rows are read off the request and response, so a call that
raises gets its call row (with the exception) but no spot rows. Calls the SDK
rejects before the tool runs, such as malformed arguments, are not logged.

`external_api_calls` tracks load on providers we don't control. Whichever
module makes the request calls `TrafficLog.logged_external_call` around it
(`app/forecast.py` and `app/geocode.py` do this for every Open-Meteo call, under
their own `purpose`). Calls made during a tool call
are collected and written in the same transaction as that call, so they carry
its `call_id` even if the tool raises. External cost per tool call:

```sql
select c.id, c.ts, count(e.id) as external_calls, sum(e.duration_ms) as external_ms
from get_wind_forecast_calls c left join external_api_calls e on e.call_id = c.id
group by c.id order by c.id desc limit 20;
```

The response is typed (`ForecastResponse` in `app/server.py`), so the tool
publishes an output schema. The first call logged with a new input or output
schema adds a row to `get_wind_forecast_schemas`, and `schema_version` points
at it, so rows from before and after a shape change can be told apart without
bumping anything. Edits to titles and descriptions don't count; renaming a
response class does. For a change in meaning the schema can't show, bump
`SCHEMA_REVISION` in `app/audit.py`.

```bash
docker compose exec mcp python -c "import sqlite3; print(*sqlite3.connect('file:/var/lib/wind/traffic.db?mode=ro', uri=True).execute('select query,resolution_outcome,match_type,score,forecast_status,error from get_wind_forecast_spots'), sep='\n')"
```

The server does not serve the log to a browser. To browse it, pull a copy and
open it here (see [Reading the logs locally](#reading-the-logs-locally)).

Unlike everything else, **this file cannot be regenerated.** It lives on the
`winddata` volume, never in the image, and the only backup is the snapshots
below. One volume, one box.

`TRAFFIC_LOG=off` disables it; `TRAFFIC_LOG=<path>` sends it elsewhere.

### Reading the logs locally

The server answers people and writes down what happened; reading it is done on
a development machine. `scripts/pull_logs.py` copies the two files that cannot
be regenerated, the traffic log and the [chat page](#chat-page)'s log, into a
dated folder and points `latest` at it:

```bash
.venv/bin/python scripts/pull_logs.py --host <ssh host>   # or set WIND_VPS
```

```
~/wind-data/2026-10-08/chat.jsonl    # every chat exchange, one trajectory per line
~/wind-data/2026-10-08/traffic.db    # the traffic log
~/wind-data/latest -> 2026-10-08
```

It needs ssh to the server and nothing else. The chat log is append-only and
copied as it stands; the traffic log may be mid-write, so SQLite's own backup
makes a consistent copy inside the container and that is what comes back. Both
are checked on arrival, and `latest` moves only when both are whole. Each pull
says how much was added since the one before, and says so loudly if a log got
shorter, which means the server's copy was replaced or lost. `--dir` names the
checkout on the server (default `wind-spots`) and `--dest` the folder here
(default `~/wind-data`, outside the repo on purpose: these are real people's
questions).

Then read them with what is already here:

```bash
.venv/bin/python -m evals.agent.viewer                             # the Chat log view: see below
.venv/bin/datasette ~/wind-data/latest/traffic.db -o               # the traffic log, in a browser
sqlite3 ~/wind-data/latest/traffic.db "select * from get_wind_forecast_spots order by rowid desc limit 20"
```

The viewer's Chat log view reads `latest/` (see
[evals/agent/README.md](evals/agent/README.md)). It shows each conversation as
one chat, opens any tool call onto the traffic rows it wrote, and has a button
on each exchange to make it into an eval task. What that writes stays in this
folder, beside the snapshots and never in the repo:

```
~/wind-data/promotions.jsonl     # which exchange became which eval task
```

Neither is on the server, so a pull never touches them, and nothing else backs
them up.

[Datasette](https://datasette.io) is stock and listens on localhost only. Every
table and view above appears in it, and the `call_id` columns link a call to
its spots and its external calls. It opens a snapshot, so nothing done there
can reach the server's log.

Every pull is a full copy, so the dated folders are also the backup. To take
one a day on a Mac, save this as
`~/Library/LaunchAgents/com.wind-spots.pull-logs.plist` with the two paths and
the host filled in, then `launchctl load` it. A day the machine is asleep is
skipped, and the next pull has everything anyway.

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.wind-spots.pull-logs</string>
  <key>ProgramArguments</key><array>
    <string>/path/to/wind-spots/.venv/bin/python</string>
    <string>/path/to/wind-spots/scripts/pull_logs.py</string>
    <string>--host</string><string>your-ssh-host</string>
  </array>
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>9</integer><key>Minute</key><integer>0</integer></dict>
  <key>StandardOutPath</key><string>/tmp/wind-pull-logs.log</string>
  <key>StandardErrorPath</key><string>/tmp/wind-pull-logs.log</string>
</dict></plist>
```

## Deployment

Docker Compose on a VPS, with Caddy terminating TLS. None of the app
containers publish ports — the compose network is the only way in.

`.env` on the server:

```
MCP_PATH=mcp/<generated>      # python3 -c "import secrets; print(secrets.token_urlsafe(24))"
PUBLIC_HOST=wind.example.com  # must match the Caddyfile site block exactly
```

`CHAT_LOG` needs no entry: `compose.yaml` sets it to `/var/lib/wind/chat.jsonl`,
on the `winddata` volume beside the traffic log, and the image creates that
directory owned by the user the server runs as. Like the traffic log it cannot
be regenerated, and its only backup is the snapshots pulled from it (see
[Reading the logs locally](#reading-the-logs-locally)). Set `CHAT_LOG` in `.env` only to move it or to
turn it off; the `mcp` container will not start if the path cannot be written
(see [Chat page](#chat-page)).

**There is no auth on the MCP endpoint itself.** `MCP_PATH` is enough of a
credential for now, and anyone with the URL gets wind numbers and gazetteer
coordinates and spends this box's Open-Meteo quota. Rotating `MCP_PATH` is the
only revocation lever short of `docker compose down`. The [demo page](#demo-page)
is public too, but capped per day.

`Caddyfile` holds both site blocks — local and production. Caddy routes on the
Host header, so each environment matches its own and nothing is swapped at
deploy time.

Add `https://<PUBLIC_HOST><MCP_PATH>` as a custom connector — both values come
from `.env` on the server. That URL is the only MCP one it answers on; every other
path (other than `/demo` and `/chat`) is a 404.

Then just ask: *"is Crissy on right now?"*, *"wind at Tarifa and Dakhla
tomorrow morning?"* The client calls the tool on its own.

## Attribution

Weather data by [Open-Meteo](https://open-meteo.com) (no API key required),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Every response
carries the credit, so it travels with the data rather than living only here.

Many of the community spots come from
[this r/Kiteboarding post](https://www.reddit.com/r/Kiteboarding/s/g7y5LresEP).
Thanks to everyone who contributed to it.
