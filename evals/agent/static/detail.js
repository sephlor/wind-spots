// The run viewer: one trajectory, read step by step.
// Plain scripts loaded in order by index.html; they share one global scope.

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

function renderLabel(label, index, all) {
  // The last label given is the one that stands; earlier ones stay to be read.
  const superseded = all && index < all.length - 1;
  return el("div", { class: `label ${label.verdict}` + (superseded ? " superseded" : "") },
    el("div", { class: "who" },
      el("span", { class: "plain" }, "LABEL · "),
      el("span", { class: "verdict " + label.verdict }, label.verdict),
      el("span", { class: "plain" },
        superseded ? " · superseded" : "",
        labelInfo.verdicts[label.verdict] ? ` · ${labelInfo.verdicts[label.verdict]}` : "",
        label.labeled_at ? ` · ${when(label.labeled_at, DAY_TIME)}` : "")),
    (label.categories ?? []).map((category) => el("div", { class: "failure" },
      el("code", {}, category), labelInfo.categories[category] ? ` ${labelInfo.categories[category]}` : "")),
    (label.rejected ?? []).length ? el("div", { class: "failure small" }, "struck as not there: " + label.rejected.join(", ")) : null,
    label.note ? el("div", { class: "note" }, label.note) : null);
}

// What the run was graded against: a named recording, or the weather of the moment.
function weatherFact(r) {
  if (!("forecasts" in r)) return null;
  if (!r.forecasts) return "live";
  const parts = [r.forecasts.name];
  if (r.forecasts.recorded_at) parts.push(`recorded ${when(r.forecasts.recorded_at, DAY_TIME)}`);
  if (r.forecasts.spots != null) parts.push(plural(r.forecasts.spots, "spot"));
  return parts.join(" · ");
}

function waitingFact(r) {
  if (!r.waiting) return null;
  const parts = [`${seconds(r.waiting.model_ms ?? 0)} in model calls`];
  if (r.waiting.retries) parts.push(retryCount(r.waiting.retries));
  if (r.waiting.waited_ms) parts.push(`${seconds(r.waiting.waited_ms)} of it waiting`);
  return parts.join(" · ");
}

function renderDetail(r, file) {
  const task = r.task;
  const facts = [
    ["kind", r.kind], ["prompt", task.prompt], ["notes", task.notes],
    ["user context", task.user_context], ["source", task.source],
    ["conversation", task.session ? `${task.session} · message ${task.message}` : null],
    ["model", r.model], ["weather", weatherFact(r)], ["time", waitingFact(r)],
    ["started", r.started_at], ["trajectory", r.trajectory_id],
  ].filter(([, value]) => value);
  return [
    el("h2", {}, r.task_id + ((r.sample ?? 1) > 1 ? `  #${r.sample}` : "")),
    labelsOf(r).map(renderLabel),
    renderLabelForm(r, file),
    renderFindings(r),
    el("dl", {}, facts.map(([key, value]) => [el("dt", {}, key), el("dd", {}, value)])),
    el("details", {}, el("summary", { class: "small" }, "system prompt"), el("pre", {}, r.system_prompt)),
    r.steps.map((step, index) => renderStep(step, index, r, file)),
    el("div", { class: "end" },
      el("span", { class: "stop " + r.stop_reason }, r.stop_reason ?? "-"),
      `, ${calls(r)} tool call(s), ${r.usage.input_tokens} in / ${r.usage.output_tokens} out tokens, ${r.duration_ms ?? 0} ms`,
      waiting(r).retries || waiting(r).waited_ms
        ? `, ${retryCount(waiting(r).retries ?? 0)}, ${seconds(waiting(r).waited_ms ?? 0)} waiting` : ""),
    r.error ? el("pre", { class: "stop error" }, r.error) : null,
  ].flat().filter(Boolean);
}
