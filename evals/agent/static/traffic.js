// The run viewer: what the traffic log holds for one tool call.
// Plain scripts loaded in order by index.html; they share one global scope.

// A trajectory records what the model asked the tool and what came back. The
// traffic log records what the tool did about it. This folds the second under
// the first, and is only fetched when someone opens it.
function renderTraffic(step, index, r, file) {
  const body = el("div", { class: "traffic-body" }, "Looking…");
  const panel = el("details", { class: "traffic" }, el("summary", {}, "TRAFFIC LOG"), body);
  let asked = false;
  panel.ontoggle = async () => {
    if (!panel.open || asked) return;
    asked = true;
    const q = new URLSearchParams({ run: file, trajectory_id: r.trajectory_id, step: index });
    try {
      body.replaceChildren(...trafficRows(await getJSON(api("traffic") + "?" + q)));
    } catch (error) {
      body.replaceChildren(el("p", { class: "bad" }, "Couldn't read the traffic log: " + error.message));
    }
  };
  return panel;
}

const HOW_FOUND = { exact: "recorded link", guess: "best guess", none: "no row" };

function trafficTable(columns, rows) {
  return el("table", {},
    el("thead", {}, el("tr", {}, columns.map((c) => el("th", c.num ? { class: "num" } : {}, c.label)))),
    el("tbody", {}, rows.map((row) => el("tr", {}, columns.map((c) => {
      const value = c.get(row);
      const attrs = c.num ? { class: "num" } : c.bad && c.bad(row) ? { class: "bad" } : {};
      return el("td", attrs, value == null || value === "" ? "-" : value);
    })))));
}

const SPOT_COLUMNS = [
  { label: "#", get: (s) => s.position, num: true },
  { label: "asked for", get: (s) => s.query + (s.query_lat != null ? ` (${s.query_lat}, ${s.query_lon})` : "") },
  { label: "outcome", get: (s) => s.resolution_outcome, bad: (s) => !["resolved", "caller_coords"].includes(s.resolution_outcome) },
  { label: "spot", get: (s) => s.spot_id },
  { label: "match", get: (s) => s.match_type },
  { label: "score", get: (s) => (s.score == null ? null : s.score.toFixed(2)), num: true },
  { label: "tier", get: (s) => s.tier },
  { label: "km", get: (s) => (s.distance_km == null ? null : s.distance_km.toFixed(1)), num: true },
  { label: "forecast", get: (s) => s.forecast_status, bad: (s) => s.forecast_status === "failed" },
  { label: "error", get: (s) => s.error, bad: () => true },
];

const EXTERNAL_COLUMNS = [
  { label: "provider", get: (c) => c.provider },
  { label: "purpose", get: (c) => c.purpose },
  { label: "status", get: (c) => c.status + (c.http_status ? ` ${c.http_status}` : ""), bad: (c) => c.status !== "ok" },
  { label: "ms", get: (c) => c.duration_ms, num: true },
  { label: "for", get: (c) => c.query ?? (c.lat != null ? `${c.lat}, ${c.lon}` : null) },
  { label: "error", get: (c) => c.error, bad: () => true },
];

function trafficRows(found) {
  const how = el("p", { class: "how" },
    el("span", { class: "badge " + found.match }, HOW_FOUND[found.match] ?? found.match), found.reason);
  if (!found.call) return [how];
  const call = found.call;
  const request = call.request ?? {};
  const near = request.near ? `near ${request.near.lat}, ${request.near.lon}` +
    (request.near.radius_km != null ? ` within ${request.near.radius_km} km` : "") : null;
  const facts = [
    ["row", call.id], ["at", call.ts], ["took", call.duration_ms != null ? `${call.duration_ms} ms` : null],
    ["client", call.client_name], ["session", call.session_id], ["hours", request.hours], ["near", near],
    ["exception", call.exception],
  ].filter(([, value]) => value != null && value !== "");
  return [
    how,
    el("dl", {}, facts.map(([key, value]) => [el("dt", {}, key), el("dd", key === "exception" ? { class: "bad" } : {}, value)])),
    el("h3", {}, "SPOTS"),
    found.spots.length ? trafficTable(SPOT_COLUMNS, found.spots) : el("p", { class: "small" }, "No spot rows: the call raised before answering."),
    el("h3", {}, "OUTBOUND CALLS"),
    found.external_calls.length ? trafficTable(EXTERNAL_COLUMNS, found.external_calls)
      : el("p", { class: "small" }, "None: nothing was fetched for this call."),
  ];
}
