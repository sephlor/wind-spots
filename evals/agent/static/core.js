// The run viewer: building elements and talking to the server.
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
    if (child != null) node.append(child instanceof Node ? child : String(child));
  }
  return node;
}

// Which of the store's sources is on screen: the harness's own runs, or the chat log.
let source = "eval";
let sources = [];
const SOURCE_NAME = { eval: "Eval runs", chat: "Chat" };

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
  if (!reply.ok) throw new Error((await reply.json()).error || reply.status);
  return reply.json();
}
