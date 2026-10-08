// The run viewer: the table of runs in a file, its filters and its totals.
// Plain scripts loaded in order by index.html; they share one global scope.

const calls = (r) => r.steps.filter((s) => s.type === "model").reduce((n, s) => n + s.tool_calls.length, 0);

// Older run files carry none of these, so each one is read as "nothing recorded".
const waiting = (r) => r.waiting ?? {};
const recording = (r) => (r.forecasts ?? {}).name ?? null;
const shortName = (name) => name.replace(/^\d{4}-\d{2}-\d{2}-/, "");
const weather = (r) => (recording(r) ? shortName(recording(r)) : "live");

// Labels are kept apart from the runs, one line per trajectory a person has
// read. A trajectory read twice keeps both; the later one is its verdict.
let labelInfo = { labels: [], verdicts: {}, categories: {} };
let labelsFor = {};
const labelsOf = (r) => labelsFor[r.trajectory_id] ?? [];
const verdictOf = (r) => (labelsOf(r).length ? labelsOf(r).at(-1).verdict : "-");

// What went wrong in a run. The server looks for the failure modes a program
// can find and sends what it looked for with each run; a label confirms those,
// strikes the ones that are not really there, and adds what only a reader
// sees. A run's failures are what was found and not struck, plus what the
// person reading it gave.
const findingsOf = (r) => r.findings ?? [];
const foundOf = (r) => findingsOf(r).filter((finding) => finding.found).map((finding) => finding.failure);
const rejectedOf = (r) => (labelsOf(r).length ? labelsOf(r).at(-1).rejected ?? [] : []);
const failuresOf = (r) => [...new Set([
  ...foundOf(r).filter((failure) => !rejectedOf(r).includes(failure)),
  ...(labelsOf(r).length ? labelsOf(r).at(-1).categories ?? [] : []),
])];
const failureText = (r) => (failuresOf(r).length ? failuresOf(r).join(", ")
  : findingsOf(r).length || labelsOf(r).length ? "none" : "-");

// A column with `show` appears only when the open file has something to put in it.
const COLUMNS = [
  { key: "task", label: "task", get: (r) => r.task_id, wrap: true },
  { key: "sample", label: "#", get: (r) => r.sample ?? 1, num: true },
  { key: "msg", label: "msg", get: (r) => r.task.message ?? 0, num: true,
    show: (rs) => rs.some((r) => r.task.message != null) },
  { key: "weather", label: "weather", get: weather, wrap: true, show: (rs) => rs.some(recording) },
  { key: "kind", label: "kind", get: (r) => r.kind ?? "-", wrap: true, show: (rs) => rs.some((r) => r.kind) },
  { key: "verdict", label: "verdict", get: verdictOf, show: (rs) => rs.some((r) => labelsOf(r).length) },
  { key: "failures", label: "failures", get: failureText, wrap: true },
  { key: "stop", label: "stop", get: (r) => r.stop_reason ?? "-" },
  { key: "calls", label: "calls", get: calls, num: true },
  { key: "retries", label: "retries", get: (r) => waiting(r).retries ?? 0, num: true,
    show: (rs) => rs.some((r) => r.waiting) },
  { key: "wait", label: "wait s", get: (r) => (waiting(r).waited_ms ?? 0) / 1000, num: true,
    fmt: (v) => v.toFixed(0), show: (rs) => rs.some((r) => r.waiting) },
  { key: "in", label: "in", get: (r) => r.usage.input_tokens, num: true },
  { key: "out", label: "out", get: (r) => r.usage.output_tokens, num: true },
  { key: "sec", label: "sec", get: (r) => (r.duration_ms ?? 0) / 1000, num: true, fmt: (v) => v.toFixed(1) },
];

let files = [];
let records = [];
// A run is kept with the file it came from, so the two sides of a comparison
// can come from different run files.
let reading = null;                        // the run shown on its own
const sides = { left: null, right: null }; // the runs set up to compare
let comparing = false;                     // showing the two sides instead of `reading`
const SIDES = ["left", "right"];
const SIDE_NAME = { left: "Left", right: "Right" };
const SIDE_KEY = { left: "L", right: "R" };
const loaded = {};
let sort = { key: null, dir: 1 };
const columns = () => COLUMNS.filter((c) => !c.show || c.show(records));

// A filter with nothing to choose between is hidden rather than left to do nothing.
function fillOptions(select, values, { text = (value) => value, atLeast = 1 } = {}) {
  const keep = select.value;
  const distinct = [...new Set(values)].sort();
  select.replaceChildren(select.options[0]);
  for (const value of distinct) select.append(el("option", { value }, text(value)));
  select.value = values.includes(keep) ? keep : "";
  select.hidden = distinct.length < atLeast;
}

function matches(r) {
  const text = $("search").value.trim().toLowerCase();
  if ($("kind").value && (r.kind ?? "-") !== $("kind").value) return false;
  if ($("stop").value && (r.stop_reason ?? "-") !== $("stop").value) return false;
  if ($("weather").value && weather(r) !== $("weather").value) return false;
  if ($("verdict").value && verdictOf(r) !== $("verdict").value) return false;
  if ($("failure").value && !failuresOf(r).includes($("failure").value)) return false;
  if (!text) return true;
  const notes = labelsOf(r).map((label) => label.note);
  const haystack = [r.task_id, r.final_answer, ...r.steps.map((s) => s.text), ...notes].join("\n").toLowerCase();
  return haystack.includes(text);
}

function renderTable() {
  if (chatLog()) return renderConversationTable();
  $("head").replaceChildren(...SIDES.map((side) => el("th", { class: "side", title: `${SIDE_NAME[side]} side of a comparison` }, SIDE_KEY[side])), ...columns().map((c) => {
    const arrow = sort.key === c.key ? (sort.dir > 0 ? " ▲" : " ▼") : "";
    const th = el("th", c.num ? { class: "num" } : {}, c.label + arrow);
    th.onclick = () => { sort = { key: c.key, dir: sort.key === c.key ? -sort.dir : 1 }; renderTable(); };
    return th;
  }));

  let shown = records.filter(matches);
  const col = columns().find((c) => c.key === sort.key);
  if (col) {
    shown = [...shown].sort((a, b) => (col.get(a) > col.get(b) ? 1 : col.get(a) < col.get(b) ? -1 : 0) * sort.dir);
  }
  $("rows").replaceChildren(...shown.map((r) => {
    const sideCells = SIDES.map((side) => {
      const on = isRun(sides[side], r);
      const button = el("button", { class: "side-btn " + side, "aria-pressed": String(on),
        title: on ? `Take off the ${side}` : `Put on the ${side} to compare` }, SIDE_KEY[side]);
      button.onclick = () => setSide(side, r);
      const cell = el("td", { class: "side" }, button);
      cell.onclick = (event) => event.stopPropagation();
      return cell;
    });
    let rowClass = "";
    const onSide = SIDES.find((side) => isRun(sides[side], r));
    if (comparing && onSide) rowClass = "picked-" + onSide;
    else if (!comparing && isRun(reading, r)) rowClass = "picked";
    const row = el("tr", rowClass ? { class: rowClass } : {}, sideCells, columns().map((c) => {
      const value = c.get(r);
      const attrs = c.num ? { class: "num" }
        : c.key === "stop" || c.key === "verdict" ? { class: `${c.key} ${value}` }
        : c.key === "failures" ? { class: "wrap " + (value === "-" ? "" : failuresOf(r).length ? "fail" : "pass") }
        : c.wrap ? { class: "wrap" } : {};
      return el("td", attrs, c.fmt ? c.fmt(value) : value);
    }));
    row.onclick = () => view(r);
    return row;
  }));
  $("shown").textContent = shown.length === records.length ? "" : `${shown.length} of ${records.length} shown`;
}

function renderTotals() {
  if (chatLog()) return renderConversationTotals();
  const stops = {};
  for (const r of records) stops[r.stop_reason ?? "-"] = (stops[r.stop_reason ?? "-"] ?? 0) + 1;
  const ended = Object.entries(stops).sort().map(([stop, n]) => `${n} ${stop}`).join(", ");
  const tokensIn = records.reduce((n, r) => n + r.usage.input_tokens, 0);
  const tokensOut = records.reduce((n, r) => n + r.usage.output_tokens, 0);
  const models = [...new Set(records.map((r) => r.model))].join(", ");
  const parts = [`${records.length} runs: ${ended}`, `${tokensIn} in / ${tokensOut} out tokens`, models];
  const retries = records.reduce((n, r) => n + (waiting(r).retries ?? 0), 0);
  const waited = records.reduce((n, r) => n + (waiting(r).waited_ms ?? 0), 0);
  if (retries || waited) parts.push(`${retryCount(retries)}, ${seconds(waited)} waiting`);
  const looked = records.filter((r) => findingsOf(r).length || labelsOf(r).length);
  if (looked.length) parts.push(`a failure found in ${looked.filter((r) => failuresOf(r).length).length} of ${looked.length}`);
  const labelled = records.filter((r) => labelsOf(r).length);
  if (labelled.length) {
    const verdicts = {};
    for (const r of labelled) verdicts[verdictOf(r)] = (verdicts[verdictOf(r)] ?? 0) + 1;
    const split = Object.entries(verdicts).sort().map(([verdict, n]) => `${n} ${verdict}`).join(", ");
    parts.push(`${labelled.length} labelled: ${split}`);
  }
  $("totals").textContent = parts.join("; ");
}

const when = (iso, options) => new Date(iso).toLocaleString([], options);
const DAY_TIME = { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" };
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const retryCount = (n) => `${n} ${n === 1 ? "retry" : "retries"}`;
const seconds = (ms) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);

// One line per run file in the dropdown: when it ran, on what, and how much of it.
function fileLabel(f) {
  if (f.unreadable) return `${f.name} (can't read it)`;
  if (!f.runs) return `${f.name} (empty)`;
  const planned = f.tasks * f.samples;
  const size = f.samples > 1 ? `${plural(f.tasks, "task")} × ${f.samples}` : plural(f.tasks, "task");
  const count = f.runs < planned ? `${f.runs} of ${planned} runs` : plural(f.runs, "run");
  const trouble = ["error", "quota", "max_turns"].filter((stop) => f.stops[stop]).map((stop) => `${f.stops[stop]} ${stop}`);
  return [f.started_at ? when(f.started_at, DAY_TIME) : f.name, f.models.join(", "), size, count, ...trouble].join(" · ");
}

function renderAbout(f) {
  const parts = [f.folder ? `${f.folder}/${f.name}` : f.name];
  if (f.started_at) {
    const minutes = Math.round((new Date(f.last_started_at) - new Date(f.started_at)) / 60000);
    parts.push(`started ${when(f.started_at, DAY_TIME)}` + (minutes > 0 ? `, last task started ${minutes} min later` : ""));
  }
  if (f.samples > 1) parts.push(`${f.samples} samples of each task`);
  if (f.runs < f.tasks * f.samples) parts.push("the last pass didn't finish");
  if (f.recordings && f.recordings.length) parts.push(`replayed ${f.recordings.map(shortName).join(", ")}`);
  if (f.retries) parts.push(retryCount(f.retries));
  $("about").textContent = parts.join(" · ");
}
