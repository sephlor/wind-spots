// The viewer: building elements, talking to the server, and saying things the same way everywhere.
// Plain scripts loaded in order by index.html; they share one global scope.

const $ = (id) => document.getElementById(id);

// Builds an element from text only, so nothing in a run file is ever parsed as HTML.
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else node.setAttribute(key, value);
  }
  for (const child of children.flat(Infinity)) {
    if (child != null && child !== false) node.append(child instanceof Node ? child : String(child));
  }
  return node;
}

// Which of the store's sources the view on screen reads: "eval" or "chat".
let source = "eval";

// Addresses are relative, so the page works wherever it is served from.
const api = (path) => `api/${source}/${path}`;

// Changes go as JSON, which is the only thing the server takes.
async function sendJSON(method, url, body) {
  const reply = await fetch(url, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const answer = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(answer.error || reply.status);
  return answer;
}

async function getJSON(url) {
  const reply = await fetch(url);
  if (!reply.ok) throw new Error((await reply.json().catch(() => ({}))).error || reply.status);
  return reply.json();
}

const when = (iso, options) => new Date(iso).toLocaleString([], options);
const DAY_TIME = { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" };
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const retryCount = (n) => `${n} ${n === 1 ? "retry" : "retries"}`;
const seconds = (ms) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);
const sum = (items, get) => items.reduce((n, item) => n + (get(item) ?? 0), 0);

const facts = (pairs) => el("dl", {}, pairs.filter(([, value]) => value != null && value !== "" && value !== false)
  .map(([key, value]) => [el("dt", {}, key), el("dd", {}, value)]));

// What a task expects of a run, in words. `covers` counts days from the day the run sees as today.
const DAY = ["today", "tomorrow"];
const place = (p) => (typeof p === "string" ? p : `${p.lat}, ${p.lon}`);
function expectParts(expect) {
  if (!expect) return [];
  const parts = [];
  if (expect.tool) parts.push("calls the tool");
  if (expect.resolves === "none") parts.push("finds no such place");
  else if (expect.resolves) parts.push("resolves " + expect.resolves.map(place).join(" + "));
  if (expect.covers) {
    const c = expect.covers;
    const day = typeof c.day === "string" ? c.day : DAY[c.day] ?? `in ${c.day} days`;
    parts.push(`covers ${day} ${c.from === c.to ? c.from : `${c.from}–${c.to}`}`);
  }
  if (expect.ambiguous) parts.push("says the name is ambiguous");
  return parts;
}
const expectText = (expect) => expectParts(expect).join("; ") || "nothing";

// A table whose columns sort when their heading is clicked. A column is
// {label, get, id?, fmt?, num?, wrap?, render?}, with `id` telling apart two
// columns that share a label; `state` remembers the sort and
// which row is open between renders.
function table(into, columns, rows, state, { key, onPick }) {
  const sorted = [...rows];
  const name = (c) => c.id ?? c.label;
  const by = columns.find((c) => name(c) === state.sort);
  if (by) sorted.sort((a, b) => (by.get(a) > by.get(b) ? 1 : by.get(a) < by.get(b) ? -1 : 0) * state.dir);
  const head = el("tr", {}, columns.map((c) => {
    const arrow = state.sort === name(c) ? (state.dir > 0 ? " ▲" : " ▼") : "";
    const th = el("th", c.num ? { class: "num" } : {}, c.label + arrow);
    th.onclick = () => {
      state.dir = state.sort === name(c) ? -state.dir : 1;
      state.sort = name(c);
      table(into, columns, rows, state, { key, onPick });
    };
    return th;
  }));
  const body = sorted.map((row) => {
    const tr = el("tr", key(row) === state.open ? { class: "picked" } : {}, columns.map((c) => {
      const value = c.get(row);
      const attrs = c.num ? { class: "num" } : c.wrap ? { class: "wrap" } : {};
      return el("td", attrs, c.render ? c.render(row) : c.fmt ? c.fmt(value) : value);
    }));
    tr.onclick = () => onPick(row);
    return tr;
  });
  into.replaceChildren(el("table", {}, el("thead", {}, head), el("tbody", {}, body)));
}

function failed(error) {
  $("problem").textContent = error.message ?? String(error);
  $("problem").hidden = false;
}
