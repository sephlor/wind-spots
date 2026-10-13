// The viewer: one eval run -- what it was, how it came out, and a row for each task it ran.
// Plain scripts loaded in order by index.html; they share one global scope.

let evalRuns = [];
let evalRecords = [];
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

async function openEval(params = {}) {
  source = "eval";
  evalRuns = await getJSON(api("runs"));
  $("eval-run").replaceChildren(...evalRuns.map((run) => el("option", { value: run.name }, runTitle(run))));
  if (!evalRuns.length) {
    $("eval-summary").replaceChildren(el("p", { class: "small" },
      "No eval runs yet. Make one with: .venv/bin/python -m evals.agent.run"));
    $("eval-table").replaceChildren();
    $("eval-detail").replaceChildren();
    return;
  }
  const name = evalRuns.some((run) => run.name === params.run) ? params.run : evalRuns[0].name;
  $("eval-run").value = name;
  await loadEvalRun(name, params.open ?? null);
}

async function loadEvalRun(name, open = null) {
  evalRecords = await getJSON(api("runs/" + encodeURIComponent(name)));
  evalState.open = evalRecords.some((r) => r.trajectory_id === open) ? open : null;
  const modes = [...new Set(evalRecords.flatMap(failuresOf))].sort();
  $("eval-failure").replaceChildren(
    el("option", { value: "" }, "every run"),
    el("option", { value: "any" }, "with a failure"),
    el("option", { value: "clean" }, "clean"),
    ...modes.map((mode) => el("option", { value: mode }, mode)));
  renderEvalSummary();
  renderEval();
}

const finished = (r) => r.stop_reason === "final_answer";
const share = (n, of) => (of ? `${Math.round((100 * n) / of)}%` : "-");

function tile(value, label, tone = "") {
  return el("div", { class: "tile " + tone }, el("strong", {}, value), el("span", {}, label));
}

// The whole run in a few numbers, then each failure mode with how often it
// was found and in which tasks, then what the run was and what it cost.
function renderEvalSummary() {
  const rs = evalRecords;
  const run = evalRuns.find((each) => each.name === $("eval-run").value) ?? {};
  // A run nothing was looked for in -- one that never got an answer out of
  // the model, say -- is neither clean nor failing.
  const graded = rs.filter((r) => findingsOf(r).length);
  const failing = graded.filter((r) => failuresOf(r).length);
  const clean = graded.length - failing.length;
  const unfinished = rs.filter((r) => !finished(r));
  const expecting = new Set(rs.filter((r) => r.expect).map((r) => r.task_id));
  const tasks = new Set(rs.map((r) => r.task_id));

  const modes = new Map();
  for (const r of rs) {
    for (const finding of findingsOf(r)) {
      const mode = modes.get(finding.failure) ?? { looked: 0, found: 0, tasks: new Set() };
      mode.looked += 1;
      if (finding.found) { mode.found += 1; mode.tasks.add(r.task_id); }
      modes.set(finding.failure, mode);
    }
  }
  const found = [...modes].filter(([, mode]) => mode.found).sort((a, b) => b[1].found - a[1].found);
  const stops = Object.entries(run.stops ?? {}).map(([stop, n]) => `${n} ${stop}`).join(", ");
  const prompts = [...new Set(rs.map((r) => r.system_prompt).filter(Boolean))];

  $("eval-summary").replaceChildren(
    el("div", { class: "tiles" },
      tile(rs.length, rs.length === 1 ? "run" : "runs"),
      tile(tasks.size, `tasks, ${expecting.size} with expectations`),
      tile(clean, `clean (${share(clean, graded.length)} of ${graded.length} checked)`, "ok"),
      tile(failing.length, "with a failure mode found", failing.length ? "bad" : ""),
      tile(unfinished.length, "did not end in an answer", unfinished.length ? "warn" : "")),
    found.length
      ? el("table", { class: "plain" },
        el("thead", {}, el("tr", {}, ["failure mode", "runs", "of", "tasks", "what it means"].map((h) => el("th", {}, h)))),
        el("tbody", {}, found.map(([name, mode]) => el("tr", {},
          el("td", {}, el("span", { class: "chip fail" }, name)),
          el("td", { class: "num" }, mode.found), el("td", { class: "num" }, mode.looked),
          el("td", {}, [...mode.tasks].sort().join(", ")),
          el("td", { class: "small" }, failureModes[name] ?? "")))))
      : el("p", { class: "small" }, rs.some((r) => findingsOf(r).length)
        ? "No failure mode was found in any run." : "Nothing was looked for in these runs."),
    el("details", { class: "meta" }, el("summary", { class: "small" }, "About this run"),
      facts([
        ["file", `${run.folder ?? ""}/${run.name ?? ""}`],
        ["started", run.started_at ? `${when(run.started_at, DAY_TIME)} to ${when(run.last_started_at, DAY_TIME)}` : null],
        ["model", (run.models ?? []).join(", ")],
        ["recordings", (run.recordings ?? []).join(", ") || "live"],
        ["samples", run.samples > 1 ? `${run.samples} of each task` : null],
        ["stops", stops],
        ["tool calls", sum(rs, calls)],
        ["tokens", `${sum(rs, (r) => r.usage.input_tokens)} in / ${sum(rs, (r) => r.usage.output_tokens)} out`],
        ["time", seconds(sum(rs, (r) => r.duration_ms))],
        ["retries", run.retries ? retryCount(run.retries) : null],
      ]),
      prompts.map((prompt) => el("details", {}, el("summary", { class: "small" }, "system prompt"), el("pre", {}, prompt)))));
}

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

function evalMatches(r) {
  const want = $("eval-failure").value;
  if (want === "any" && !failuresOf(r).length) return false;
  if (want === "clean" && failuresOf(r).length) return false;
  if (want && want !== "any" && want !== "clean" && !failuresOf(r).includes(want)) return false;
  const q = $("eval-search").value.trim().toLowerCase();
  return !q || JSON.stringify([r.task_id, r.task, r.final_answer]).toLowerCase().includes(q);
}

function renderEval() {
  const shown = evalRecords.filter(evalMatches);
  $("eval-shown").textContent = shown.length === evalRecords.length ? "" : `${shown.length} of ${evalRecords.length} shown`;
  table($("eval-table"), EVAL_COLUMNS, shown, evalState, {
    key: (r) => r.trajectory_id,
    onPick: (r) => { evalState.open = r.trajectory_id; renderEval(); },
  });
  const open = evalRecords.find((r) => r.trajectory_id === evalState.open);
  setHash({ view: "eval", run: $("eval-run").value, open: evalState.open });
  $("eval-detail").replaceChildren(...(open ? renderRun(open, $("eval-run").value) : []));
}

// One run of one task: what was asked and expected, what was found, what it
// was run with, and then the conversation itself.
function renderRun(r, file) {
  const task = r.task ?? {};
  const waiting = r.waiting ?? {};
  return [
    el("h2", {}, r.task_id + ((r.sample ?? 1) > 1 ? `  #${r.sample}` : "")),
    el("h3", {}, "TASK"),
    facts([["kind", r.kind], ["prompt", task.prompt], ["notes", task.notes], ["user context", task.user_context]]),
    el("h3", {}, "EXPECTATIONS"),
    r.expect
      ? [el("ul", {}, expectParts(r.expect).map((part) => el("li", {}, part))), el("code", {}, JSON.stringify(r.expect))]
      : el("p", { class: "small" }, "This task expects nothing in particular, so only what any run is checked for was looked for."),
    renderFindings(r),
    el("h3", {}, "RUN"),
    facts([
      ["model", r.model],
      ["recording", recording(r) ? `${recording(r)} · ${plural(r.forecasts.spots ?? 0, "spot")}` : "live"],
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

$("eval-run").onchange = () => loadEvalRun($("eval-run").value).catch(failed);
$("eval-failure").onchange = renderEval;
$("eval-search").oninput = renderEval;
