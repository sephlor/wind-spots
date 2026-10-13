// The viewer: one trajectory, read step by step, and what was looked for in it.
// Plain scripts loaded in order by index.html; they share one global scope.

const calls = (r) => r.steps.filter((s) => s.type === "model").reduce((n, s) => n + s.tool_calls.length, 0);
const recording = (r) => (r.forecasts ?? {}).name ?? null;
const weather = (r) => (recording(r) ? recording(r).replace(/^\d{4}-\d{2}-\d{2}-/, "") : "live");

// The server looks for each failure mode it can find and sends what it looked
// for with the run. These are the ones it found.
const findingsOf = (r) => r.findings ?? [];
const failuresOf = (r) => findingsOf(r).filter((finding) => finding.found).map((finding) => finding.failure);

// What each failure mode means, fetched once.
let failureModes = {};

const failureChips = (r) => (failuresOf(r).length
  ? failuresOf(r).map((failure) => el("span", { class: "chip fail", title: failureModes[failure] ?? "" }, failure))
  : findingsOf(r).length ? el("span", { class: "pass" }, "clean") : "-");

function renderStep(step, index, r, file) {
  if (step.type === "user") {
    const simulated = step.simulated ? " simulated" : "";
    return el("div", { class: "step user" + simulated },
      el("div", { class: "who" }, step.simulated ? "USER* (stand-in)" : "USER"),
      el("div", { class: "text" }, step.text));
  }
  if (step.type === "model") {
    const usage = step.usage ? ` · ${step.usage.input_tokens ?? 0} in / ${step.usage.output_tokens ?? 0} out` : "";
    const took = step.duration_ms ? ` · ${seconds(step.duration_ms)}` : "";
    // A call that had to be made more than once, or sat out a rate limit, says so.
    const slow = [];
    if ((step.attempts ?? 1) > 1) slow.push(`${step.attempts} attempts`);
    if (step.waited_ms) slow.push(`waited ${seconds(step.waited_ms)}`);
    return el("div", { class: "step model" },
      el("div", { class: "who" }, "MODEL" + usage + took,
        slow.length ? el("span", { class: "slow" }, " · " + slow.join(" · ")) : null),
      step.text ? el("div", { class: "text" }, step.text.trim()) : null,
      step.tool_calls.map((call) => el("code", { class: "call" }, `${call.name}(${JSON.stringify(call.args)})`)));
  }
  if (step.type === "tool_result") {
    const label = `${step.is_error ? "ERROR" : "RESULT"} ${step.name} · ${step.duration_ms} ms`;
    return el("div", { class: "step tool_result" + (step.is_error ? " is_error" : "") },
      el("details", {}, el("summary", { class: "who" }, label), el("pre", {}, JSON.stringify(step.result, null, 2))),
      renderTraffic(step, index, r, file));
  }
  return el("pre", {}, JSON.stringify(step, null, 2));
}

// Each failure mode that was looked for in a run, whether it was found, and why.
function renderFindings(r) {
  if (!findingsOf(r).length) return null;
  return el("div", { class: "box" },
    el("div", { class: "who" }, "FAILURE MODES LOOKED FOR"),
    findingsOf(r).map((finding) => el("div", { class: "finding" },
      el("span", { class: finding.found ? "fail" : "pass" }, finding.found ? "found" : "not found"), " ",
      el("code", { title: failureModes[finding.failure] ?? "" }, finding.failure),
      finding.detail ? el("span", { class: "small" }, " " + finding.detail) : null)));
}

function renderEnd(r) {
  const waiting = r.waiting ?? {};
  return [
    el("div", { class: "end" },
      el("span", { class: "stop " + r.stop_reason }, r.stop_reason ?? "-"),
      `, ${plural(calls(r), "tool call")}, ${r.usage.input_tokens} in / ${r.usage.output_tokens} out tokens, ${seconds(r.duration_ms ?? 0)}`,
      waiting.retries || waiting.waited_ms ? `, ${retryCount(waiting.retries ?? 0)}, ${seconds(waiting.waited_ms ?? 0)} waiting` : ""),
    r.error ? el("pre", { class: "stop error" }, r.error) : null,
  ];
}
