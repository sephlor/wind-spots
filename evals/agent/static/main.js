// The viewer: the three views and moving between them.
// Plain scripts loaded in order by index.html; they share one global scope.

const VIEWS = {
  tasks: { label: "Tasks", open: openTasks },
  eval: { label: "Eval runs", open: openEval },
  chat: { label: "Chat log", open: openChat },
};

// The address says which view is open and what is open in it, so a reload or
// a pasted link comes back to the same place.
function setHash(params) {
  const kept = Object.entries(params).filter(([, value]) => value != null && value !== "");
  history.replaceState(null, "", "#" + new URLSearchParams(kept));
}

async function show(name, params = {}, extra = null) {
  $("problem").hidden = true;
  for (const each of Object.keys(VIEWS)) $("view-" + each).hidden = each !== name;
  $("nav").replaceChildren(...Object.entries(VIEWS).map(([key, view]) => {
    const button = el("button", { type: "button", "aria-pressed": String(key === name) }, view.label);
    button.onclick = () => show(key);
    return button;
  }));
  setHash({ view: name, ...params });
  try {
    await VIEWS[name].open(params, extra);
  } catch (error) {
    failed(error);
  }
}

(async () => {
  const asked = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
  failureModes = await getJSON("api/failure-modes").catch(() => ({}));
  const { view, ...params } = asked;
  show(view in VIEWS ? view : "eval", params);
})();
