// The run viewer: reading a run against the baseline, the run kept as the one to beat.
// Plain scripts loaded in order by index.html; they share one global scope.

// Whether the table shows the open run paired with the baseline, and the
// baseline's trajectories when there is one to pair with.
let againstBaseline = false;
let baselineRecords = [];

const baselineName = () => (files.find((f) => f.baseline) ?? {}).name ?? null;

// A run of a task is the same question when the task, the recording it was
// graded against and which sample it was all match.
const pairKey = (r) => [r.task_id, recording(r) ?? "live", r.sample ?? 1].join(" | ");

// What a run asked the tool, call by call, leaving out where the user was said
// to be: that is the same question asked from the same place.
const askedOf = (r) => r.steps.filter((s) => s.type === "model").flatMap((s) => s.tool_calls)
  .map((call) => ({ spots: call.args.spots, hours: call.args.hours, start: call.args.start }));

const shortStamp = (stamp) => (stamp.length > 5 ? stamp.slice(5).replace("T", " ") : stamp);

// The hours each successful forecast came back with: "05-17 18:00–20:00".
function fetchedOf(r) {
  const windows = [];
  for (const step of r.steps) {
    if (step.type !== "tool_result" || !step.result || !Array.isArray(step.result.forecasts)) continue;
    for (const entry of step.result.forecasts) {
      const rows = (entry.forecast ?? {}).hourly ?? [];
      if (!rows.length) { if (entry.forecast) windows.push("no rows"); continue; }
      const first = shortStamp(rows[0].time);
      const last = shortStamp(rows.at(-1).time);
      windows.push(`${first}–${last.includes(" ") ? last.split(" ")[1] : last}` +
        (last.includes(" ") && last.split(" ")[0] !== first.split(" ")[0] ? ` (+1d)` : ""));
    }
  }
  return [...new Set(windows)];
}

// Each failure mode that is there on one side of a pair and not the other:
// "wrong_window found → clear". Gone is for the better, new is for the worse.
function movedFailures(then, now) {
  const was = failuresOf(then);
  const is = failuresOf(now);
  return [
    ...was.filter((failure) => !is.includes(failure)).map((failure) => ({ failure, better: true, text: `${failure} found → clear` })),
    ...is.filter((failure) => !was.includes(failure)).map((failure) => ({ failure, better: false, text: `${failure} clear → found` })),
  ];
}

// Every pairing of the open run with the baseline: both sides where both
// exist, and what is only on one. What moved is worked out once, here.
function pairs() {
  const was = new Map(baselineRecords.map((r) => [pairKey(r), r]));
  const out = records.map((now) => {
    const then = was.get(pairKey(now)) ?? null;
    was.delete(pairKey(now));
    const moved = then ? {
      failures: movedFailures(then, now).length > 0,
      verdict: verdictOf(then) !== "-" && verdictOf(now) !== "-" && verdictOf(then) !== verdictOf(now),
      stop: then.stop_reason !== now.stop_reason,
      asked: JSON.stringify(askedOf(then)) !== JSON.stringify(askedOf(now)),
      fetched: fetchedOf(then).join() !== fetchedOf(now).join(),
    } : {};
    return { key: pairKey(now), now, then, moved, changed: Object.values(moved).some(Boolean) };
  });
  for (const [key, then] of was) out.push({ key, now: null, then, moved: {}, changed: false });
  return out;
}

// One cell of the pair table: the value now, with what it was when that differs.
function movedCell(then, now, { num = false, cls = "" } = {}) {
  const same = String(then) === String(now);
  const attrs = { class: [num ? "num" : "", same ? "" : "moved", cls].filter(Boolean).join(" ") };
  if (same) return el("td", attrs, now);
  return el("td", attrs, el("span", { class: "was" }, `${then} → `), now);
}

const PAIR_COLUMNS = [
  { key: "task", label: "task", get: (p) => (p.now ?? p.then).task_id },
  { key: "weather", label: "weather", get: (p) => weather(p.now ?? p.then) },
  { key: "failures", label: "failures", wrap: true, pair: (p) => [failureText(p.then), failureText(p.now)] },
  { key: "verdict", label: "verdict", pair: (p) => [verdictOf(p.then), verdictOf(p.now)] },
  { key: "stop", label: "stop", pair: (p) => [p.then.stop_reason ?? "-", p.now.stop_reason ?? "-"] },
  { key: "calls", label: "calls", num: true, pair: (p) => [calls(p.then), calls(p.now)] },
  { key: "fetched", label: "hours fetched", wrap: true,
    pair: (p) => [fetchedOf(p.then).join(", ") || "none", fetchedOf(p.now).join(", ") || "none"] },
  { key: "in", label: "in", num: true, pair: (p) => [p.then.usage.input_tokens, p.now.usage.input_tokens] },
  { key: "sec", label: "sec", num: true,
    pair: (p) => [((p.then.duration_ms ?? 0) / 1000).toFixed(1), ((p.now.duration_ms ?? 0) / 1000).toFixed(1)] },
];

function renderPairTable() {
  $("head").replaceChildren(...PAIR_COLUMNS.map((c) => el("th", c.num ? { class: "num" } : {}, c.label)));
  const all = pairs();
  const want = $("moved").value;
  const shown = all.filter((p) => matches(p.now ?? p.then) &&
    (!want || (want === "changed") === p.changed));
  $("rows").replaceChildren(...shown.map((p) => {
    if (!p.now || !p.then) {
      const only = p.now ? "not in the baseline" : "only in the baseline";
      const row = el("tr", { class: "unpaired" },
        el("td", { class: "wrap" }, (p.now ?? p.then).task_id), el("td", { class: "wrap" }, weather(p.now ?? p.then)),
        el("td", { colspan: String(PAIR_COLUMNS.length - 2) }, only));
      if (p.now) row.onclick = () => view(p.now);
      return row;
    }
    const open = comparing && isRun(sides.right, p.now);
    const row = el("tr", { class: [p.changed ? "changed" : "", open ? "picked-right" : ""].filter(Boolean).join(" ") },
      PAIR_COLUMNS.map((c) => {
        if (!c.pair) return el("td", { class: "wrap" }, c.get(p));
        const [then, now] = c.pair(p);
        // Tokens and seconds differ between any two runs, so they are shown
        // as they moved without being counted as a change.
        const cell = movedCell(then, now, { num: c.num, cls: c.wrap ? "wrap" : c.key === "verdict" ? "verdict" : "" });
        if (c.key === "failures" && now !== "-") {
          // Coloured by where the run stands now, with why on hover.
          cell.classList.add(failuresOf(p.now).length ? "fail" : "pass");
          cell.title = findingsOf(p.now).filter((finding) => finding.found)
            .map((finding) => `${finding.failure}: ${finding.detail}`).join("; ");
        }
        return cell;
      }));
    // A pair opens side by side: the baseline's run on the left, this one on the right.
    row.onclick = () => {
      sides.left = { file: baselineName(), record: p.then };
      sides.right = here(p.now);
      comparing = true;
      update();
    };
    return row;
  }));
  $("shown").textContent = shown.length === all.length ? "" : `${shown.length} of ${all.length} shown`;
}

// The line that turns the comparison on and off and makes a run the baseline,
// and, while it is on, what moved: the totals side by side and each change.
function renderBaseline() {
  const bar = $("baseline");
  const name = $("file").value;
  $("moved").hidden = !againstBaseline;
  if (source !== "eval" || showingTasks || !records.length || chatLog()) { bar.replaceChildren(); return; }
  const kept = baselineName();
  const isBaseline = kept === name;

  const toggle = el("button", { type: "button", "aria-pressed": String(againstBaseline) },
    againstBaseline ? "Comparing with the baseline" : "Compare with the baseline");
  toggle.disabled = !baselineRecords.length;
  toggle.onclick = () => { againstBaseline = !againstBaseline; comparing = false; renderTotals(); update(); };

  const make = el("button", { type: "button" }, kept ? "Make this run the baseline" : "Save this run as the baseline");
  make.disabled = isBaseline;
  make.onclick = async () => {
    if (kept && !confirm("Replace the baseline with this run? The run it replaces stays in its own file if it has one.")) return;
    make.disabled = true;
    try {
      await sendJSON("POST", api("baseline"), { run: name });
      delete loaded[`${source}/${kept ?? "baseline.jsonl"}`];
      const q = new URLSearchParams({ file: name });
      await openSource(source, q);
    } catch (error) {
      note.textContent = error.message;
      make.disabled = false;
    }
  };
  const note = el("span", { class: "small" },
    isBaseline ? "This run is the baseline." : kept ? "" : "No baseline yet: later runs are read against the one you save.");
  bar.replaceChildren(toggle, make, note, againstBaseline ? renderAgainst() : null);
}

function renderAgainst() {
  const all = pairs();
  const paired = all.filter((p) => p.now && p.then);
  const sum = (side, get) => paired.reduce((n, p) => n + get(p[side]), 0);
  const count = (side, test) => paired.filter((p) => test(p[side])).length;
  // One row for every failure mode met on either side, commonest in the baseline first.
  const modes = [...new Set(paired.flatMap((p) => [...failuresOf(p.then), ...failuresOf(p.now)]))]
    .map((failure) => [failure, count("then", (r) => failuresOf(r).includes(failure)), count("now", (r) => failuresOf(r).includes(failure))])
    .sort((a, b) => b[1] - a[1] || b[2] - a[2]);
  const metrics = [
    ["runs with a failure", count("then", (r) => failuresOf(r).length > 0), count("now", (r) => failuresOf(r).length > 0)],
    ...modes.map(([failure, then, now]) => [el("code", {}, failure), then, now]),
    ["labelled good", count("then", (r) => verdictOf(r) === "good"), count("now", (r) => verdictOf(r) === "good")],
    ["labelled bad", count("then", (r) => verdictOf(r) === "bad"), count("now", (r) => verdictOf(r) === "bad")],
    ["ended in an answer", count("then", (r) => r.stop_reason === "final_answer"), count("now", (r) => r.stop_reason === "final_answer")],
    ["tool calls", sum("then", calls), sum("now", calls)],
    ["input tokens", sum("then", (r) => r.usage.input_tokens), sum("now", (r) => r.usage.input_tokens)],
    ["seconds", sum("then", (r) => (r.duration_ms ?? 0) / 1000).toFixed(0), sum("now", (r) => (r.duration_ms ?? 0) / 1000).toFixed(0)],
  ];
  const table = el("table", {},
    el("thead", {}, el("tr", {}, el("th", {}, `${plural(paired.length, "pair")}`), el("th", { class: "num" }, "baseline"), el("th", { class: "num" }, "now"))),
    el("tbody", {}, metrics.map(([what, then, now]) => el("tr", {},
      el("td", {}, what), el("td", { class: "num" }, then),
      el("td", { class: "num" + (String(then) === String(now) ? "" : " moved") }, now)))));

  const changed = paired.filter((p) => p.changed);
  const how = (p) => [...movedFailures(p.then, p.now).map((move) => move.text),
    p.moved.verdict ? `verdict ${verdictOf(p.then)} → ${verdictOf(p.now)}` : null,
    p.moved.stop ? `ended ${p.then.stop_reason} → ${p.now.stop_reason}` : null,
    p.moved.asked ? "asked the tool differently" : null,
    p.moved.fetched ? "different hours came back" : null].filter(Boolean).join("; ");
  const unpaired = all.length - paired.length;
  const moves = paired.flatMap((p) => movedFailures(p.then, p.now));
  const gone = moves.filter((move) => move.better).length;
  const changes = el("div", {},
    el("p", {}, moves.length
      ? el("strong", {}, `${plural(gone, "failure")} gone since the baseline, ${moves.length - gone} new.`)
      : "No failure came or went since the baseline."),
    el("p", { class: "small" }, changed.length
      ? `${changed.length} of ${plural(paired.length, "pair")} changed. Click a row to read the two side by side.`
      : "No pair changed in what was found, how it ended, what it asked or which hours came back.",
      unpaired ? ` ${unpaired} with no counterpart.` : ""),
    el("ul", {}, changed.map((p) => el("li", {}, el("code", {}, p.key), " ", how(p)))),
    el("p", { class: "small" }, "Both sides are held to the task file as it is now. What a program finds is not a verdict: " +
      "label a pair to say whether the change was for the better."));
  return el("div", { class: "against" }, table, changes);
}
