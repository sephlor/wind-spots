// The run viewer: choosing what is on screen, comparing two runs, and starting up.
// Plain scripts loaded in order by index.html; they share one global scope.

const here = (r) => ({ file: $("file").value, record: r });
const isRun = (p, r) => p != null && p.file === $("file").value && p.record.trajectory_id === r.trajectory_id;
const ref = (p) => `${p.file}/${p.record.trajectory_id}`;
const fileShort = (name) => {
  const f = files.find((file) => file.name === name);
  return f && f.started_at ? `${when(f.started_at, DAY_TIME)} · ${f.models.join(", ")}` : name;
};
const runName = (p) => p.record.task_id + ((p.record.sample ?? 1) > 1 ? ` #${p.record.sample}` : "");

// A click on a row: read that run on its own. While comparing, it only marks
// the run to show on "Back to one run", so a stray click can't close the comparison.
function view(r) {
  reading = here(r);
  update();
}

// L or R on a row: put the run on that side, or take it off if it's there
// already. Pressing it on a run that's on the other side swaps the two. This
// never changes what's shown, except to refresh a comparison that's open.
function setSide(side, r) {
  const other = side === "left" ? "right" : "left";
  if (isRun(sides[side], r)) sides[side] = null;
  else if (isRun(sides[other], r)) [sides.left, sides.right] = [sides.right, sides.left];
  else sides[side] = here(r);
  update();
}

function renderBar() {
  const chips = SIDES.map((side) => {
    const p = sides[side];
    const clear = el("button", { class: "close", title: "clear", "aria-label": `clear ${side}` }, "×");
    clear.onclick = () => { sides[side] = null; update(); };
    return el("span", { class: `chip ${side}` + (p ? "" : " empty") },
      el("span", { class: "badge " + side }, SIDE_KEY[side]),
      el("span", { class: "name", title: p ? p.file : "" }, p ? `${runName(p)} · ${fileShort(p.file)}` : `press ${SIDE_KEY[side]} on a row`),
      p ? clear : null);
  });
  const flip = el("button", { class: "bar-btn", title: "swap sides", "aria-label": "swap sides" }, "⇄");
  flip.disabled = !sides.left && !sides.right;
  flip.onclick = () => { [sides.left, sides.right] = [sides.right, sides.left]; update(); };
  const go = el("button", { class: "bar-btn primary" }, comparing ? "Back to one run" : "Compare");
  go.disabled = !comparing && !(sides.left && sides.right);
  go.onclick = () => { comparing = !comparing; update(); };
  $("bar").replaceChildren(el("strong", {}, "Compare"), chips[0], flip, chips[1], go);
}

function renderPane(p, side) {
  if (!p) {
    return el("div", { class: `pane ${side} empty` },
      el("div", { class: "pane-head small" }, el("span", { class: "badge " + side }, SIDE_KEY[side]),
        `Press ${SIDE_KEY[side]} on a row to put a run here.`));
  }
  return el("div", { class: "pane" + (side ? " " + side : "") },
    el("div", { class: "pane-head small" },
      side ? el("span", { class: "badge " + side }, SIDE_KEY[side]) : null,
      el("span", { title: p.file }, fileShort(p.file))),
    renderDetail(p.record, p.file));
}

function update() {
  const q = new URLSearchParams({ source, file: $("file").value });
  if (conversation) q.set("conversation", conversation);
  if (againstBaseline) q.set("against", "baseline");
  if (reading) q.set("run", ref(reading));
  for (const side of SIDES) if (sides[side]) q.set(side, ref(sides[side]));
  if (comparing) q.set("compare", "1");
  history.replaceState(null, "", "#" + q);

  // A chat log is read a conversation at a time, and there is nothing to
  // put side by side, so the comparison is put away while one is open.
  const chat = chatLog();
  document.body.classList.toggle("chat", chat);
  const showSides = comparing && !chat;
  $("main").classList.toggle("comparing", showSides);
  $("detail").classList.toggle("compare", showSides);
  let panes = [];
  if (chat) {
    const open = conversations(records).find((c) => c.id === conversation);
    if (open) panes = [renderConversation(open)];
  } else if (comparing) {
    panes = [renderPane(sides.left, "left"), sidesSplitter(), renderPane(sides.right, "right")];
  } else if (reading) {
    panes = [renderPane(reading, null)];
  }
  $("detail").replaceChildren(...panes);
  renderBar();
  renderTable();
  renderLabelling();
  renderBaseline();
}

// Run files are kept once read, by source and name.
async function recordsOf(name, from = source) {
  const key = `${from}/${name}`;
  loaded[key] ??= await getJSON(`api/${from}/runs/` + encodeURIComponent(name));
  return loaded[key];
}

async function openFile(name) {
  $("file").value = name;
  renderAbout(files.find((f) => f.name === name));
  records = await recordsOf(name);
  // The baseline is read alongside, unless this is the baseline or a chat log.
  const kept = baselineName();
  baselineRecords = kept && kept !== name && !chatLog() ? await recordsOf(kept) : [];
  if (!baselineRecords.length) againstBaseline = false;
  fillOptions($("kind"), records.map((r) => r.kind ?? "-"), { atLeast: 2 });
  fillOptions($("stop"), records.map((r) => r.stop_reason ?? "-"));
  fillOptions($("weather"), records.map(weather), { atLeast: 2 });
  fillOptions($("verdict"), records.map(verdictOf), {
    text: (verdict) => (verdict === "-" ? "not labelled" : verdict),
  });
  fillOptions($("failure"), records.flatMap(failuresOf));
  renderTotals();
  update();
}

// What the address says was on screen, so a reload or a saved link comes back to it.
const asked = new URLSearchParams(location.hash.slice(1));

function renderSources() {
  const tabs = sources.map((each) => {
    const button = el("button", { "aria-pressed": String(!showingTasks && each.name === source),
      title: each.folders.join(", ") }, SOURCE_NAME[each.name] ?? each.name);
    button.onclick = () => openSource(each.name).catch(failed);
    return button;
  });
  const tasks = el("button", { "aria-pressed": String(showingTasks), title: "the eval task set" }, "Tasks");
  tasks.onclick = () => openTasks().catch(failed);
  $("sources").replaceChildren(...tabs, tasks);
  $("tasks-view").hidden = !showingTasks;
  $("runs-view").hidden = showingTasks;
  $("file").hidden = showingTasks;
}

const failed = (error) => { $("totals").textContent = "Couldn't load runs: " + error.message; };

function nothingToShow(message) {
  files = [];
  records = [];
  $("file").replaceChildren();
  $("about").textContent = "";
  $("totals").textContent = message;
  $("shown").textContent = "";
  $("head").replaceChildren();
  $("rows").replaceChildren();
  $("detail").replaceChildren();
  $("bar").replaceChildren();
  history.replaceState(null, "", "#" + new URLSearchParams({ source }));
}

// Switch to one of the store's sources: its run files, and its own labels.
async function openSource(name, restore = null) {
  showingTasks = false;
  source = name;
  reading = null;
  conversation = null;
  sides.left = sides.right = null;
  comparing = false;
  renderSources();
  const about = sources.find((each) => each.name === name);
  if (!about.available) {
    const hint = name === "chat" ? " Pull a snapshot with scripts/pull_logs.py." : "";
    return nothingToShow(`Nothing at ${about.folders.join(", ")}.${hint}`);
  }
  files = await getJSON(api("runs"));
  // A viewer with no labels to read is still a viewer.
  labelInfo = await getJSON(api("labels")).catch(() => ({ labels: [], verdicts: {}, categories: {}, tally: null }));
  labelsFor = {};
  for (const label of labelInfo.labels) (labelsFor[label.trajectory_id] ??= []).push(label);
  await loadTasks().catch(() => {});

  if (!files.length) return nothingToShow("No run files yet.");
  $("file").replaceChildren(...files.map((f) => {
    const attrs = { value: f.name, title: f.name };
    if (f.unreadable) attrs.disabled = "";
    return el("option", attrs, fileLabel(f));
  }));
  const readable = files.filter((f) => !f.unreadable).map((f) => f.name);
  if (!readable.length) return nothingToShow("No readable run files.");

  const q = restore ?? new URLSearchParams();
  async function lookUp(value) {
    if (!value) return null;
    const [file, id] = value.split("/");
    if (!readable.includes(file)) return null;
    const record = (await recordsOf(file)).find((r) => r.trajectory_id === id);
    return record ? { file, record } : null;
  }
  reading = await lookUp(q.get("run"));
  for (const side of SIDES) sides[side] = await lookUp(q.get(side));
  comparing = q.get("compare") === "1" && Boolean(sides.left || sides.right);
  conversation = q.get("conversation");
  againstBaseline = q.get("against") === "baseline";
  await openFile(readable.includes(q.get("file")) ? q.get("file") : readable[0]);
}

async function start() {
  sources = await getJSON("api/sources");
  if (asked.get("view") === "tasks") return openTasks();
  const wanted = sources.some((each) => each.name === asked.get("source")) ? asked.get("source") : "eval";
  await openSource(wanted, asked);
}

$("file").onchange = () => openFile($("file").value);
for (const id of ["kind", "stop", "weather", "verdict", "failure", "moved"]) $(id).onchange = renderTable;
$("search").oninput = renderTable;

// --- Resizing the comparison -------------------------------------------
// How tall the table is while comparing, and how much of the width the left
// side gets. Kept in this browser so the layout survives a reload.
const LAYOUT_KEY = "agent-runs-viewer.layout";
const DEFAULT_LAYOUT = { tableHeight: null, leftShare: 0.5 };
let layout = { ...DEFAULT_LAYOUT };
try { Object.assign(layout, JSON.parse(localStorage.getItem(LAYOUT_KEY)) || {}); } catch {}

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

function applyLayout() {
  const main = $("main");
  if (layout.tableHeight == null) main.style.removeProperty("--table-height");
  else main.style.setProperty("--table-height", layout.tableHeight + "px");
  $("detail").style.setProperty("--left-share", `${layout.leftShare}fr`);
  $("detail").style.setProperty("--right-share", `${1 - layout.leftShare}fr`);
  const handle = $("detail").querySelector(".splitter");
  if (handle) handle.setAttribute("aria-valuenow", String(Math.round(layout.leftShare * 100)));
}

function saveLayout() {
  try { localStorage.setItem(LAYOUT_KEY, JSON.stringify(layout)); } catch {}
}

function setTableHeight(px) {
  layout.tableHeight = clamp(px, 80, Math.max(80, window.innerHeight - 160));
  applyLayout();
}

function setLeftShare(share) {
  layout.leftShare = clamp(share, 0.15, 0.85);
  applyLayout();
}

// Drag with the mouse or a finger; the arrow keys nudge; a double-click resets.
function makeResizable(handle, kind, onDrag, onKey, onReset) {
  handle.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    handle.setPointerCapture(event.pointerId);
    document.body.classList.add("dragging", kind);
    const move = (e) => onDrag(e);
    const stop = () => {
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", stop);
      handle.removeEventListener("pointercancel", stop);
      document.body.classList.remove("dragging", kind);
      saveLayout();
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", stop);
    handle.addEventListener("pointercancel", stop);
  });
  handle.addEventListener("keydown", (event) => {
    if (onKey(event.key)) { event.preventDefault(); saveLayout(); }
  });
  handle.addEventListener("dblclick", () => { onReset(); applyLayout(); saveLayout(); });
}

const table = document.querySelector(".table");
makeResizable($("rows-splitter"), "rows",
  (e) => setTableHeight(e.clientY - table.getBoundingClientRect().top),
  (key) => {
    const step = { ArrowUp: -40, ArrowDown: 40 }[key];
    if (step) setTableHeight(table.getBoundingClientRect().height + step);
    return Boolean(step);
  },
  () => { layout.tableHeight = DEFAULT_LAYOUT.tableHeight; });

function sidesSplitter() {
  const handle = el("div", { class: "splitter", role: "separator", "aria-orientation": "vertical", tabindex: "0",
    "aria-valuemin": "15", "aria-valuemax": "85", "aria-valuenow": String(Math.round(layout.leftShare * 100)),
    title: "Drag to resize; double-click to reset", "aria-label": "resize the two sides" });
  makeResizable(handle, "sides",
    (e) => {
      const box = $("detail").getBoundingClientRect();
      setLeftShare((e.clientX - box.left) / box.width);
    },
    (key) => {
      const step = { ArrowLeft: -0.05, ArrowRight: 0.05 }[key];
      if (step) setLeftShare(layout.leftShare + step);
      return Boolean(step);
    },
    () => { layout.leftShare = DEFAULT_LAYOUT.leftShare; });
  return handle;
}

applyLayout();
start().catch(failed);
