// The run viewer: a chat log, read a conversation at a time.
// Plain scripts loaded in order by index.html; they share one global scope.

// The chat page writes one line per exchange: a message, and what the model
// did before it answered. The lines of a conversation share `task.session`
// and are numbered by `task.message`. A file with those in it is a chat log.
const chatLog = () => records.some((r) => r.task && r.task.session);

// The conversation open on screen, by its session id.
let conversation = null;

// Every conversation in a file, newest first, each with its exchanges in the
// order they happened.
function conversations(rs) {
  const bySession = new Map();
  for (const r of rs) {
    const id = r.task.session ?? r.trajectory_id;
    if (!bySession.has(id)) bySession.set(id, []);
    bySession.get(id).push(r);
  }
  const order = (a, b) => (a.task.message ?? 0) - (b.task.message ?? 0) || (a.started_at > b.started_at ? 1 : -1);
  return [...bySession].map(([id, exchanges]) => {
    exchanges.sort(order);
    return { id, exchanges, started_at: exchanges[0].started_at };
  }).sort((a, b) => (a.started_at < b.started_at ? 1 : -1));
}

const sumOf = (c, get) => c.exchanges.reduce((n, r) => n + get(r), 0);

// How a conversation's exchanges were judged: "2 good, 1 bad, 1 to label".
function verdictsOf(c) {
  const counts = {};
  for (const r of c.exchanges) counts[verdictOf(r)] = (counts[verdictOf(r)] ?? 0) + 1;
  const waiting = counts["-"];
  delete counts["-"];
  const parts = Object.entries(counts).sort().map(([verdict, n]) => `${n} ${verdict}`);
  if (waiting) parts.push(`${waiting} to label`);
  return parts.join(", ");
}

const CONVERSATION_COLUMNS = [
  // An id has no spaces to break at, so it is allowed to break anywhere.
  { key: "conversation", label: "conversation", get: (c) => c.id, wrap: "anywhere" },
  { key: "started", label: "started", get: (c) => c.started_at ?? "", fmt: (v) => (v ? when(v, DAY_TIME) : "-") },
  { key: "messages", label: "msgs", get: (c) => c.exchanges.length, num: true },
  { key: "asked", label: "first message", get: (c) => firstWords(c), wrap: true },
  { key: "labels", label: "labels", get: verdictsOf, wrap: true },
  { key: "calls", label: "calls", get: (c) => sumOf(c, calls), num: true },
  { key: "in", label: "in", get: (c) => sumOf(c, (r) => r.usage.input_tokens), num: true },
  { key: "out", label: "out", get: (c) => sumOf(c, (r) => r.usage.output_tokens), num: true },
  { key: "sec", label: "sec", get: (c) => sumOf(c, (r) => r.duration_ms ?? 0) / 1000, num: true, fmt: (v) => v.toFixed(1) },
];

function firstWords(c) {
  const said = c.exchanges[0].steps.find((s) => s.type === "user");
  const text = said ? said.text : "";
  return text.length > 60 ? text.slice(0, 57) + "..." : text;
}

function renderConversationTable() {
  $("head").replaceChildren(...CONVERSATION_COLUMNS.map((c) => {
    const arrow = sort.key === c.key ? (sort.dir > 0 ? " ▲" : " ▼") : "";
    const th = el("th", c.num ? { class: "num" } : {}, c.label + arrow);
    th.onclick = () => { sort = { key: c.key, dir: sort.key === c.key ? -sort.dir : 1 }; renderTable(); };
    return th;
  }));

  const all = conversations(records);
  // A conversation is shown when any of its exchanges passes the filters.
  let shown = all.filter((c) => c.exchanges.some(matches));
  const col = CONVERSATION_COLUMNS.find((c) => c.key === sort.key);
  if (col) shown = [...shown].sort((a, b) => (col.get(a) > col.get(b) ? 1 : col.get(a) < col.get(b) ? -1 : 0) * sort.dir);
  $("rows").replaceChildren(...shown.map((c) => {
    const row = el("tr", c.id === conversation ? { class: "picked" } : {}, CONVERSATION_COLUMNS.map((column) => {
      const value = column.get(c);
      const attrs = column.num ? { class: "num" }
        : column.wrap ? { class: column.wrap === "anywhere" ? "wrap anywhere" : "wrap" } : {};
      return el("td", attrs, column.fmt ? column.fmt(value) : value);
    }));
    row.onclick = () => { conversation = c.id; update(); };
    return row;
  }));
  $("shown").textContent = shown.length === all.length ? "" : `${shown.length} of ${all.length} shown`;
}

function renderConversationTotals() {
  const all = conversations(records);
  const tokensIn = records.reduce((n, r) => n + r.usage.input_tokens, 0);
  const tokensOut = records.reduce((n, r) => n + r.usage.output_tokens, 0);
  const models = [...new Set(records.map((r) => r.model))].join(", ");
  const parts = [`${plural(all.length, "conversation")}, ${plural(records.length, "exchange")}`,
    `${tokensIn} in / ${tokensOut} out tokens`, models];
  const unanswered = records.filter((r) => r.stop_reason !== "final_answer").length;
  if (unanswered) parts.push(`${unanswered} did not end in an answer`);
  $("totals").textContent = parts.join("; ");
}

// One exchange inside a conversation: the message, what the model did, and how it ended.
function renderExchange(r, c) {
  const cost = `${r.usage.input_tokens} in / ${r.usage.output_tokens} out · ${seconds(r.duration_ms ?? 0)}`;
  return el("section", { class: "exchange", id: "exchange-" + r.trajectory_id },
    el("div", { class: "exchange-head" },
      el("strong", {}, `Message ${r.task.message ?? "?"}`),
      el("span", { class: "faint" }, r.started_at ? when(r.started_at, DAY_TIME) : ""),
      el("span", { class: "stop " + r.stop_reason }, r.stop_reason ?? "-"),
      el("span", { class: "faint" }, cost),
      el("span", { class: "faint" }, r.trajectory_id),
      promotionControl(r, c)),
    labelsOf(r).map(renderLabel),
    renderLabelForm(r, $("file").value),
    renderFindings(r),
    r.steps.map((step, index) => renderStep(step, index, r, $("file").value)),
    r.error ? el("pre", { class: "stop error" }, r.error) : null);
}

// A whole conversation as one chat: every message, model turn, tool call and
// result, in the order they happened.
function renderConversation(c) {
  const first = c.exchanges[0];
  const facts = [
    ["started", c.started_at ? when(c.started_at, DAY_TIME) : null],
    ["messages", c.exchanges.length],
    ["model", [...new Set(c.exchanges.map((r) => r.model))].join(", ")],
    ["labels", verdictsOf(c)],
  ].filter(([, value]) => value);
  return el("div", { class: "pane" },
    el("h2", {}, "Conversation " + c.id),
    el("dl", {}, facts.map(([key, value]) => [el("dt", {}, key), el("dd", {}, value)])),
    el("details", {}, el("summary", { class: "small" }, "system prompt"), el("pre", {}, first.system_prompt)),
    c.exchanges.map((r) => renderExchange(r, c)));
}
