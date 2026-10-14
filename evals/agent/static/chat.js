// The viewer: the chat log pulled from the server, read a conversation at a time.
// Plain scripts loaded in order by index.html; they share one global scope.

// The chat page writes one line per exchange: a message, and what the model
// did before it answered. The lines of a conversation share `task.session`
// and are numbered by `task.message`.
let chatRecords = [];
const chatState = { sort: null, dir: 1, open: null };

// Every conversation, newest first, each with its exchanges in the order they happened.
function conversations(rs) {
  const bySession = new Map();
  for (const r of rs) {
    const id = (r.task ?? {}).session ?? r.trajectory_id;
    if (!bySession.has(id)) bySession.set(id, []);
    bySession.get(id).push(r);
  }
  const order = (a, b) => (a.task.message ?? 0) - (b.task.message ?? 0) || (a.started_at > b.started_at ? 1 : -1);
  return [...bySession].map(([id, exchanges]) => {
    exchanges.sort(order);
    return { id, exchanges, started_at: exchanges[0].started_at };
  }).sort((a, b) => (a.started_at < b.started_at ? 1 : -1));
}

function firstWords(c) {
  const said = c.exchanges[0].steps.find((s) => s.type === "user");
  const text = said ? said.text : "";
  return text.length > 70 ? text.slice(0, 67) + "..." : text;
}

const stopsOf = (c) => [...new Set(c.exchanges.map((r) => r.stop_reason).filter((stop) => stop !== "final_answer"))];

const CHAT_COLUMNS = [
  { label: "started", get: (c) => c.started_at ?? "", fmt: (v) => (v ? when(v, DAY_TIME) : "-") },
  { label: "msgs", get: (c) => c.exchanges.length, num: true },
  { label: "first message", get: firstWords, wrap: true },
  { label: "failure modes found", wrap: true, get: (c) => [...new Set(c.exchanges.flatMap(failuresOf))].join(", "),
    render: (c) => [...new Set(c.exchanges.flatMap(failuresOf))].map((failure) =>
      el("span", { class: "chip fail", title: failureModes[failure] ?? "" }, failure)) },
  { label: "unanswered", get: (c) => stopsOf(c).join(", "),
    render: (c) => stopsOf(c).map((stop) => el("span", { class: "stop " + stop }, stop + " ")) },
  { label: "calls", get: (c) => sum(c.exchanges, calls), num: true },
  { label: "in", get: (c) => sum(c.exchanges, (r) => r.usage.input_tokens), num: true },
  { label: "out", get: (c) => sum(c.exchanges, (r) => r.usage.output_tokens), num: true },
  { label: "sec", get: (c) => sum(c.exchanges, (r) => r.duration_ms) / 1000, num: true, fmt: (v) => v.toFixed(1) },
];

async function openChat(params = {}) {
  source = "chat";
  const [sources, files] = await Promise.all([getJSON("api/sources"), getJSON(api("runs")), loadTasks()]);
  const where = sources.find((each) => each.name === "chat") ?? {};
  // A snapshot holds one chat log; if more files are there, they are read together.
  const loaded = await Promise.all(files.filter((file) => !file.unreadable).map(async (file) =>
    (await getJSON(api("runs/" + encodeURIComponent(file.name)))).map((r) => ({ ...r, file: file.name }))));
  chatRecords = loaded.flat();
  if (!chatRecords.length) {
    $("chat-about").textContent = `No chat log in ${(where.folders ?? []).join(", ")}. ` +
      "Pull one from the server with: .venv/bin/python scripts/pull_logs.py";
    $("chat-table").replaceChildren();
    $("chat-detail").replaceChildren();
    return;
  }
  const all = conversations(chatRecords);
  const unanswered = chatRecords.filter((r) => r.stop_reason !== "final_answer").length;
  $("chat-about").textContent = [
    `${plural(all.length, "conversation")}, ${plural(chatRecords.length, "exchange")}`,
    [...new Set(chatRecords.map((r) => r.model))].join(", "),
    `${sum(chatRecords, (r) => r.usage.input_tokens)} in / ${sum(chatRecords, (r) => r.usage.output_tokens)} out tokens`,
    unanswered ? `${unanswered} did not end in an answer` : null,
    `from ${(where.folders ?? []).join(", ")}`,
  ].filter(Boolean).join(" · ");
  chatState.open = all.some((c) => c.id === params.open) ? params.open : null;
  renderChat();
}

function renderChat() {
  const all = conversations(chatRecords);
  table($("chat-table"), CHAT_COLUMNS, all, chatState, {
    key: (c) => c.id,
    onPick: (c) => { chatState.open = c.id; renderChat(); },
  });
  const open = all.find((c) => c.id === chatState.open);
  setHash({ view: "chat", open: chatState.open });
  $("chat-detail").replaceChildren(...(open ? renderConversation(open) : []));
}

// One exchange inside a conversation: the message, what the model did, and how it ended.
function renderExchange(r, c) {
  return el("section", { class: "exchange" },
    el("div", { class: "exchange-head" },
      el("strong", {}, `Message ${r.task.message ?? "?"}`),
      el("span", { class: "faint" }, r.started_at ? when(r.started_at, DAY_TIME) : ""),
      el("span", { class: "faint" }, r.model),
      el("span", { class: "faint" }, r.trajectory_id),
      promotionControl(r, c, r.file)),
    failuresOf(r).length ? renderFindings({ findings: findingsOf(r).filter((finding) => finding.found) }) : null,
    r.steps.map((step, index) => renderStep(step, index, r, r.file)),
    renderEnd(r));
}

// A whole conversation as one chat: every message, model turn, tool call and
// result, in the order they happened.
function renderConversation(c) {
  const first = c.exchanges[0];
  return [
    el("h2", {}, "Conversation " + c.id),
    facts([
      ["started", c.started_at ? when(c.started_at, DAY_TIME) : null],
      ["messages", c.exchanges.length],
      ["model", [...new Set(c.exchanges.map((r) => r.model))].join(", ")],
    ]),
    el("details", {}, el("summary", { class: "small" }, "system prompt"), el("pre", {}, first.system_prompt)),
    c.exchanges.map((r) => renderExchange(r, c)),
  ].flat();
}
