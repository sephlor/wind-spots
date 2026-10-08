// The run viewer: saying what a run got wrong, and how the labels add up.
// Plain scripts loaded in order by index.html; they share one global scope.

// The form under a run or a chat exchange. A verdict is about the person who
// asked; failure modes are about the run, and are offered whichever way the
// verdict went. The form opens with what the program found already ticked:
// leaving a tick confirms it, clearing one strikes it as not really there,
// and ticking another adds what only a reader sees. A run already labelled
// keeps its form folded away: saving again adds a label that supersedes the
// last one.
function renderLabelForm(r, file) {
  const standing = labelsOf(r).at(-1);
  const name = "verdict-" + r.trajectory_id;
  const verdicts = Object.entries(labelInfo.verdicts).map(([verdict, means]) => {
    const input = el("input", { type: "radio", name, value: verdict });
    input.checked = standing ? standing.verdict === verdict : false;
    return el("label", {}, input, " ", el("span", { class: "verdict " + verdict }, verdict),
      el("span", { class: "means" }, ` ${means}`));
  });
  const found = foundOf(r);
  const categories = Object.entries(labelInfo.categories).map(([category, means]) => {
    const input = el("input", { type: "checkbox", value: category });
    input.checked = standing ? (standing.categories ?? []).includes(category) : found.includes(category);
    const how = found.includes(category) ? " (found in this run)"
      : (labelInfo.human_only ?? []).includes(category) ? " (only a reader can tell)" : "";
    return el("label", {}, input, " ", el("code", {}, category), el("span", { class: "means" }, ` ${means}${how}`));
  });
  const note = el("textarea", { placeholder: "note (optional)", "aria-label": "note" });
  note.value = standing ? standing.note ?? "" : "";
  const problem = el("span", { class: "problem", role: "alert" });
  const save = el("button", { class: "save", type: "submit" }, standing ? "Save a new label" : "Save label");

  const form = el("form", { class: "label-form" },
    el("fieldset", {}, el("legend", {}, "VERDICT"), verdicts),
    el("fieldset", {}, el("legend", {}, "WHAT WENT WRONG, ON EITHER VERDICT"), categories),
    note,
    el("div", {}, save, problem));
  form.onsubmit = async (event) => {
    event.preventDefault();
    const verdict = form.querySelector(`input[name="${name}"]:checked`);
    const chosen = [...form.querySelectorAll("input[type=checkbox]:checked")].map((box) => box.value);
    if (!verdict) { problem.textContent = "Choose a verdict."; return; }
    if (verdict.value === "bad" && !chosen.length) {
      problem.textContent = "A bad run needs at least one failure mode; 'other' is one.";
      return;
    }
    save.disabled = true;
    try {
      const saved = await sendJSON("POST", api("labels"), {
        run: file, trajectory_id: r.trajectory_id, verdict: verdict.value, categories: chosen,
        rejected: found.filter((failure) => !chosen.includes(failure)), note: note.value });
      labelInfo.labels.push(saved.label);
      labelInfo.tally = saved.tally;
      (labelsFor[r.trajectory_id] ??= []).push(saved.label);
      update();
    } catch (error) {
      problem.textContent = error.message;
      save.disabled = false;
    }
  };
  if (!standing) return form;
  return el("details", { class: "relabel" }, el("summary", {}, "change this label"), form);
}

// What is still to be read in the open file, in the order it is listed.
const unlabelled = () => records.filter((r) => !labelsOf(r).length);

// Open the next run nobody has labelled yet, after the one on screen.
function openNextUnlabelled() {
  const waiting = unlabelled();
  if (!waiting.length) return;
  if (chatLog()) {
    const next = conversations(records).flatMap((c) => c.exchanges).find((r) => !labelsOf(r).length);
    conversation = next.task.session ?? next.trajectory_id;
    update();
    const section = document.getElementById("exchange-" + next.trajectory_id);
    if (section) section.scrollIntoView({ block: "start" });
    return;
  }
  const at = reading ? waiting.findIndex((r) => r.trajectory_id === reading.record.trajectory_id) : -1;
  comparing = false;
  view(waiting[(at + 1) % waiting.length]);
}

// The line under the totals: how much of this file has been read, and, folded
// under it, how every label in this source adds up.
function renderLabelling() {
  if (!records.length) { $("labelling").replaceChildren(); return; }
  const waiting = unlabelled().length;
  const what = chatLog() ? "exchange" : "run";
  const next = el("button", { class: "next", type: "button" }, "Next unlabelled");
  next.onclick = (event) => { event.preventDefault(); openNextUnlabelled(); };
  const here = `${records.length - waiting} of ${plural(records.length, what)} here labelled` +
    (waiting ? `, ${waiting} to go` : "");
  const wasOpen = $("labelling").querySelector("details")?.open ?? false;
  const tally = el("details", {}, el("summary", {}, here, waiting ? next : null), renderTally());
  tally.open = wasOpen;
  $("labelling").replaceChildren(tally);
}

function renderTally() {
  const tally = labelInfo.tally;
  if (!tally || !tally.labeled) return el("p", { class: "small" }, "Nothing in this source has been labelled yet.");
  const verdicts = Object.entries(tally.verdicts).map(([verdict, n]) => `${n} ${verdict}`).join(", ");
  const rows = Object.entries(tally.categories).map(([category, n]) => {
    const harmless = tally.harmless[category];
    return el("tr", {},
      el("td", { class: "num" }, n),
      el("td", {}, el("code", {}, category)),
      el("td", {}, labelInfo.categories[category] ?? ""),
      el("td", { class: "small" }, harmless ? `${harmless} in runs that still served` : ""));
  });
  return el("div", {},
    el("p", { class: "small" }, `Every label in ${SOURCE_NAME[source] ?? source}: ${tally.labeled} labelled: ${verdicts}. ` +
      "A failure mode found only in runs that still served is one the agent recovers from."),
    rows.length ? el("table", {}, el("tbody", {}, rows)) : null);
}
