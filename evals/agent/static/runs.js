// The viewer: one eval run -- what it was, how it came out, and a row for each task it ran --
// or two of them read against each other.
// Plain scripts loaded in order by index.html; they share one global scope.

let evalRuns = [];
let evalRecords = [];
// The run being compared with, when there is one: its records, or null.
let otherRecords = null;
const evalState = { sort: null, dir: 1, open: null };

// How a run file reads in the list: when, on what, how much, and what did not finish.
function runTitle(run) {
  if (run.unreadable) return `${run.name} (unreadable)`;
  const parts = [when(run.started_at, DAY_TIME), run.models.join(", "),
    plural(run.tasks, "task"), plural(run.runs, "run")];
  for (const [stop, n] of Object.entries(run.stops)) if (stop !== "final_answer") parts.push(`${n} ${stop}`);
  parts.push(run.name);
  return parts.join(" · ");
}

const runNamed = (name) => evalRuns.find((run) => run.name === name) ?? {};

// What to call each side of a comparison: its model, or when both ran on the
// same model, when it started.
function sideNames() {
  const [a, b] = [runNamed($("eval-run").value), runNamed($("eval-other").value)];
  const models = [a, b].map((run) => (run.models ?? []).join(", "));
  return models[0] !== models[1] ? models : [a, b].map((run) => (run.started_at ? when(run.started_at, DAY_TIME) : run.name));
}

async function openEval(params = {}) {
  source = "eval";
  evalRuns = await getJSON(api("runs"));
  const options = () => evalRuns.map((run) => el("option", { value: run.name }, runTitle(run)));
  $("eval-run").replaceChildren(...options());
  $("eval-other").replaceChildren(el("option", { value: "" }, "nothing"), ...options());
  if (!evalRuns.length) {
    $("eval-summary").replaceChildren(el("p", { class: "small" },
      "No eval runs yet. Make one with: .venv/bin/python -m evals.agent.run"));
    $("eval-table").replaceChildren();
    $("eval-detail").replaceChildren();
    return;
  }
  const has = (name) => evalRuns.some((run) => run.name === name);
  $("eval-run").value = has(params.run) ? params.run : evalRuns[0].name;
  $("eval-other").value = has(params.other) && params.other !== $("eval-run").value ? params.other : "";
  await loadEval(params.open ?? null);
}

// Reads the run that is picked, and the one it is compared with if there is one.
async function loadEval(open = null) {
  const load = (name) => getJSON(api("runs/" + encodeURIComponent(name)));
  const other = $("eval-other").value;
  if (other === $("eval-run").value) $("eval-other").value = "";
  [evalRecords, otherRecords] = await Promise.all([
    load($("eval-run").value), $("eval-other").value ? load($("eval-other").value) : null]);
  evalState.open = open;
  evalState.sort = null;
  const modes = [...new Set([...evalRecords, ...(otherRecords ?? [])].flatMap(failuresOf))].sort();
  $("eval-failure").replaceChildren(
    el("option", { value: "" }, otherRecords ? "every pair" : "every run"),
    otherRecords ? el("option", { value: "differ" }, "where the two differ") : null,
    el("option", { value: "any" }, "with a failure"),
    el("option", { value: "clean" }, "clean"),
    ...modes.map((mode) => el("option", { value: mode }, mode)));
  $("view-eval").classList.toggle("comparing", Boolean(otherRecords));
  renderEvalSummary();
  renderEval();
}

const finished = (r) => r.stop_reason === "final_answer";
const share = (n, of) => (of ? `${Math.round((100 * n) / of)}%` : "-");

// A run in numbers. A run nothing was looked for in -- one that never got an
// answer out of the model, say -- is neither clean nor failing.
function stats(rs) {
  const graded = rs.filter((r) => findingsOf(r).length);
  const failing = graded.filter((r) => failuresOf(r).length);
  const modes = new Map();
  for (const r of rs) {
    for (const finding of findingsOf(r)) {
      const mode = modes.get(finding.failure) ?? { looked: 0, found: 0, tasks: new Set() };
      mode.looked += 1;
      if (finding.found) { mode.found += 1; mode.tasks.add(r.task_id); }
      modes.set(finding.failure, mode);
    }
  }
  return {
    runs: rs.length, graded: graded.length, failing: failing.length, clean: graded.length - failing.length,
    tasks: new Set(rs.map((r) => r.task_id)).size,
    expecting: new Set(rs.filter((r) => r.expect).map((r) => r.task_id)).size,
    unfinished: rs.filter((r) => !finished(r)).length,
    calls: sum(rs, calls), tokensIn: sum(rs, (r) => r.usage.input_tokens), tokensOut: sum(rs, (r) => r.usage.output_tokens),
    ms: sum(rs, (r) => r.duration_ms), modes,
  };
}

function tile(value, label, tone = "") {
  return el("div", { class: "tile " + tone }, el("strong", {}, value), el("span", {}, label));
}

// What a run was and what it cost, folded away under the summary.
function aboutRun(run, rs, title) {
  const s = stats(rs);
  const prompts = [...new Set(rs.map((r) => r.system_prompt).filter(Boolean))];
  return el("details", { class: "meta" }, el("summary", { class: "small" }, title),
    facts([
      ["file", `${run.folder ?? ""}/${run.name ?? ""}`],
      ["started", run.started_at ? `${when(run.started_at, DAY_TIME)} to ${when(run.last_started_at, DAY_TIME)}` : null],
      ["model", (run.models ?? []).join(", ")],
      ["recordings", (run.recordings ?? []).join(", ") || "live"],
      ["samples", run.samples > 1 ? `${run.samples} of each task` : null],
      ["stops", Object.entries(run.stops ?? {}).map(([stop, n]) => `${n} ${stop}`).join(", ")],
      ["tool calls", s.calls],
      ["tokens", `${s.tokensIn} in / ${s.tokensOut} out`],
      ["time", seconds(s.ms)],
      ["retries", run.retries ? retryCount(run.retries) : null],
    ]),
    prompts.map((prompt) => el("details", {}, el("summary", { class: "small" }, "system prompt"), el("pre", {}, prompt))));
}

function renderEvalSummary() {
  if (otherRecords) return renderComparisonSummary();
  const rs = evalRecords;
  const s = stats(rs);
  const found = [...s.modes].filter(([, mode]) => mode.found).sort((a, b) => b[1].found - a[1].found);
  $("eval-summary").replaceChildren(
    el("div", { class: "tiles" },
      tile(s.runs, s.runs === 1 ? "run" : "runs"),
      tile(s.tasks, `tasks, ${s.expecting} with expectations`),
      tile(s.clean, `clean (${share(s.clean, s.graded)} of ${s.graded} checked)`, "ok"),
      tile(s.failing, "with a failure mode found", s.failing ? "bad" : ""),
      tile(s.unfinished, "did not end in an answer", s.unfinished ? "warn" : "")),
    found.length
      ? el("table", { class: "plain" },
        el("thead", {}, el("tr", {}, ["failure mode", "runs", "of", "tasks", "what it means"].map((h) => el("th", {}, h)))),
        el("tbody", {}, found.map(([name, mode]) => el("tr", {},
          el("td", {}, el("span", { class: "chip fail" }, name)),
          el("td", { class: "num" }, mode.found), el("td", { class: "num" }, mode.looked),
          el("td", {}, [...mode.tasks].sort().join(", ")),
          el("td", { class: "small" }, failureModes[name] ?? "")))))
      : el("p", { class: "small" }, s.graded ? "No failure mode was found in any run." : "Nothing was looked for in these runs."),
    aboutRun(runNamed($("eval-run").value), rs, "About this run"));
}

// --- Two runs against each other ------------------------------------------------

// Two runs are of the same thing when the task, the recording it was graded
// against and which sample it was all match.
const pairKey = (r) => [r.task_id, recording(r) ?? "live", r.sample ?? 1].join(" | ");

// Every pairing of the two runs: both sides where both ran it, one where only one did.
function pairs() {
  const theirs = new Map((otherRecords ?? []).map((r) => [pairKey(r), r]));
  const all = evalRecords.map((a) => {
    const b = theirs.get(pairKey(a)) ?? null;
    theirs.delete(pairKey(a));
    return { key: pairKey(a), a, b };
  });
  for (const [key, b] of theirs) all.push({ key, a: null, b });
  return all;
}

const sameFailures = (p) => p.a && p.b && failuresOf(p.a).slice().sort().join() === failuresOf(p.b).slice().sort().join();
const differs = (p) => Boolean(p.a && p.b) && (!sameFailures(p) || finished(p.a) !== finished(p.b));

function renderComparisonSummary() {
  const [nameA, nameB] = sideNames();
  const [a, b] = [stats(evalRecords), stats(otherRecords)];
  const all = pairs();
  const both = all.filter((p) => p.a && p.b);
  // `better` says which way is good, so the side that did better can be
  // marked; `rank` is what to compare when the text shown is not a number.
  const row = (label, get, better = null, rank = get) => {
    const [x, y] = [get(a), get(b)];
    const tone = (mine, theirs) => (better && mine !== theirs && (better === "low" ? mine < theirs : mine > theirs) ? "pass" : "");
    const [nx, ny] = [rank(a), rank(b)];
    return el("tr", {}, el("td", {}, label),
      el("td", { class: "num " + tone(nx, ny) }, x), el("td", { class: "num " + tone(ny, nx) }, y));
  };
  const modes = [...new Set([...a.modes.keys(), ...b.modes.keys()])]
    .filter((mode) => (a.modes.get(mode)?.found ?? 0) + (b.modes.get(mode)?.found ?? 0))
    .sort((m, n) => (b.modes.get(n)?.found ?? 0) + (a.modes.get(n)?.found ?? 0) - (b.modes.get(m)?.found ?? 0) - (a.modes.get(m)?.found ?? 0));
  const count = (side, mode) => { const m = side.modes.get(mode); return m ? `${m.found} of ${m.looked}` : "-"; };
  const onlyA = both.filter((p) => failuresOf(p.a).length && !failuresOf(p.b).length).length;
  const onlyB = both.filter((p) => failuresOf(p.b).length && !failuresOf(p.a).length).length;

  $("eval-summary").replaceChildren(
    el("div", { class: "against" },
      el("table", { class: "plain" },
        el("thead", {}, el("tr", {}, el("th", {}, ""), el("th", { class: "num" }, nameA), el("th", { class: "num" }, nameB))),
        el("tbody", {},
          row("runs", (s) => s.runs),
          row("clean, of those checked", (s) => `${s.clean} of ${s.graded} (${share(s.clean, s.graded)})`, "high",
            (s) => (s.graded ? s.clean / s.graded : 0)),
          row("with a failure mode found", (s) => s.failing, "low"),
          row("did not end in an answer", (s) => s.unfinished, "low"),
          row("tool calls", (s) => s.calls),
          row("tokens in", (s) => s.tokensIn),
          row("tokens out", (s) => s.tokensOut),
          row("time", (s) => seconds(s.ms)))),
      modes.length
        ? el("table", { class: "plain" },
          el("thead", {}, el("tr", {}, el("th", {}, "failure mode"), el("th", { class: "num" }, nameA),
            el("th", { class: "num" }, nameB), el("th", {}, "what it means"))),
          el("tbody", {}, modes.map((mode) => el("tr", {},
            el("td", {}, el("span", { class: "chip fail" }, mode)),
            el("td", { class: "num" }, count(a, mode)), el("td", { class: "num" }, count(b, mode)),
            el("td", { class: "small" }, failureModes[mode] ?? "")))))
        : el("p", { class: "small" }, "No failure mode was found in either run.")),
    el("p", { class: "small" },
      `${plural(both.length, "pair")} ran in both. ${both.filter(differs).length} differ in what was found or how they ended: ` +
      `${onlyA} where only ${nameA} had a failure, ${onlyB} where only ${nameB} did.` +
      (all.length > both.length ? ` ${all.length - both.length} ran in one and not the other.` : "")),
    aboutRun(runNamed($("eval-run").value), evalRecords, "About " + nameA),
    aboutRun(runNamed($("eval-other").value), otherRecords, "About " + nameB));
}

// --- The table -------------------------------------------------------------------

const EVAL_COLUMNS = [
  { label: "task", get: (r) => r.task_id },
  { label: "#", get: (r) => r.sample ?? 1, num: true },
  { label: "recording", get: weather },
  { label: "expects", get: (r) => expectText(r.expect), wrap: true },
  { label: "failure modes found", get: (r) => failuresOf(r).join(", "), render: failureChips, wrap: true },
  { label: "stop", get: (r) => r.stop_reason ?? "-", render: (r) => el("span", { class: "stop " + r.stop_reason }, r.stop_reason ?? "-") },
  { label: "calls", get: calls, num: true },
  { label: "in", get: (r) => r.usage.input_tokens, num: true },
  { label: "out", get: (r) => r.usage.output_tokens, num: true },
  { label: "sec", get: (r) => (r.duration_ms ?? 0) / 1000, num: true, fmt: (v) => v.toFixed(1) },
];

// One row per pair, with what was found on each side next to the other.
function pairColumns() {
  const [nameA, nameB] = sideNames();
  const one = (p) => p.a ?? p.b;
  const side = (name, pick) => [
    { label: name, wrap: true, get: (p) => (pick(p) ? failuresOf(pick(p)).join(", ") : ""),
      render: (p) => (pick(p) ? [failureChips(pick(p)),
        finished(pick(p)) ? null : el("span", { class: "stop " + pick(p).stop_reason }, " " + pick(p).stop_reason)] : "did not run") },
    { label: "calls", id: name + " calls", num: true, get: (p) => (pick(p) ? calls(pick(p)) : -1), fmt: (v) => (v < 0 ? "-" : v) },
    { label: "sec", id: name + " sec", num: true, get: (p) => (pick(p) ? (pick(p).duration_ms ?? 0) / 1000 : -1), fmt: (v) => (v < 0 ? "-" : v.toFixed(1)) },
  ];
  return [
    { label: "task", get: (p) => one(p).task_id },
    { label: "#", get: (p) => one(p).sample ?? 1, num: true },
    { label: "recording", get: (p) => weather(one(p)) },
    { label: "expects", get: (p) => expectText(one(p).expect), wrap: true },
    ...side(nameA, (p) => p.a), ...side(nameB, (p) => p.b),
    { label: "differ", get: (p) => (differs(p) ? "yes" : ""), render: (p) => (differs(p) ? el("span", { class: "fail" }, "differ") : "") },
  ];
}

function matches(rs) {
  const want = $("eval-failure").value;
  const failures = rs.flatMap(failuresOf);
  if (want === "any" && !failures.length) return false;
  if (want === "clean" && failures.length) return false;
  if (want && !["any", "clean", "differ"].includes(want) && !failures.includes(want)) return false;
  const q = $("eval-search").value.trim().toLowerCase();
  return !q || JSON.stringify(rs.map((r) => [r.task_id, r.task, r.final_answer])).toLowerCase().includes(q);
}

function renderEval() {
  const hash = { view: "eval", run: $("eval-run").value, other: $("eval-other").value, open: evalState.open };
  if (otherRecords) {
    const all = pairs();
    const shown = all.filter((p) => matches([p.a, p.b].filter(Boolean)) && ($("eval-failure").value !== "differ" || differs(p)));
    $("eval-shown").textContent = shown.length === all.length ? "" : `${shown.length} of ${all.length} shown`;
    table($("eval-table"), pairColumns(), shown, evalState, {
      key: (p) => p.key, onPick: (p) => { evalState.open = p.key; renderEval(); } });
    const open = all.find((p) => p.key === evalState.open);
    $("eval-detail").replaceChildren(...(open ? renderPair(open) : []));
  } else {
    const shown = evalRecords.filter((r) => matches([r]));
    $("eval-shown").textContent = shown.length === evalRecords.length ? "" : `${shown.length} of ${evalRecords.length} shown`;
    table($("eval-table"), EVAL_COLUMNS, shown, evalState, {
      key: (r) => r.trajectory_id, onPick: (r) => { evalState.open = r.trajectory_id; renderEval(); } });
    const open = evalRecords.find((r) => r.trajectory_id === evalState.open);
    $("eval-detail").replaceChildren(...(open ? [...renderAsked(open), ...renderRan(open, $("eval-run").value)] : []));
  }
  setHash(hash);
}

// --- One run, or two side by side --------------------------------------------

// What was asked and what was expected: the same for every run of a task.
function renderAsked(r) {
  const task = r.task ?? {};
  return [
    el("h2", {}, r.task_id + ((r.sample ?? 1) > 1 ? `  #${r.sample}` : "")),
    el("h3", {}, "TASK"),
    facts([["kind", r.kind], ["prompt", task.prompt], ["notes", task.notes], ["user context", task.user_context],
      ["recording", recording(r) ? `${recording(r)} · ${plural(r.forecasts.spots ?? 0, "spot")}` : "live"]]),
    el("h3", {}, "EXPECTATIONS"),
    r.expect
      ? [el("ul", {}, expectParts(r.expect).map((part) => el("li", {}, part))), el("code", {}, JSON.stringify(r.expect))]
      : el("p", { class: "small" }, "This task expects nothing in particular, so only what any run is checked for was looked for."),
  ].flat(Infinity).filter(Boolean);
}

// What one run did about it: what was found, what it ran with, and the conversation itself.
function renderRan(r, file) {
  const waiting = r.waiting ?? {};
  return [
    renderFindings(r),
    el("h3", {}, "RUN"),
    facts([
      ["model", r.model],
      ["started", r.started_at ? when(r.started_at, DAY_TIME) : null],
      ["model time", waiting.model_ms != null ? seconds(waiting.model_ms) : null],
      ["trajectory", r.trajectory_id], ["file", file],
    ]),
    el("details", {}, el("summary", { class: "small" }, "system prompt"), el("pre", {}, r.system_prompt)),
    el("h3", {}, "WHAT HAPPENED"),
    r.steps.map((step, index) => renderStep(step, index, r, file)),
    renderEnd(r),
  ].flat(Infinity).filter(Boolean);
}

function renderPair(p) {
  const [nameA, nameB] = sideNames();
  const pane = (name, r, file) => el("div", { class: "pane" }, el("h2", {}, name),
    r ? renderRan(r, file) : el("p", { class: "small" }, "This run did not include it."));
  return [
    ...renderAsked(p.a ?? p.b),
    el("div", { class: "sides" }, pane(nameA, p.a, $("eval-run").value), pane(nameB, p.b, $("eval-other").value)),
  ];
}

$("eval-run").onchange = () => loadEval().catch(failed);
$("eval-other").onchange = () => loadEval().catch(failed);
$("eval-failure").onchange = renderEval;
$("eval-search").oninput = renderEval;
