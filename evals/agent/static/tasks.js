// The viewer: the eval task set, and making a task out of something a person asked.
// Plain scripts loaded in order by index.html; they share one global scope.

let taskInfo = { tasks: [], promotions: null, path: "" };
// `open` is the task in the form: its id when editing one, null when adding.
const taskState = { sort: null, dir: 1, open: null };
// The chat exchange a new task is being made from, if it is.
let origin = null;

// Which task each chat exchange became, and which exchange each task came
// from. Both are empty when the private record is not on this machine.
const promotedTo = (trajectoryId) => (taskInfo.promotions ?? []).filter((p) => p.trajectory_id === trajectoryId);
const promotedFrom = (taskId) => (taskInfo.promotions ?? []).filter((p) => p.task_id === taskId);

async function loadTasks() {
  taskInfo = await getJSON("api/tasks");
}

async function openTasks(params = {}, draft = null) {
  await loadTasks();
  if (!draft) origin = null;
  taskState.open = draft ? null : taskInfo.tasks.some((task) => task.id === params.open) ? params.open : null;
  renderTasks();
  renderTaskForm(draft);
}

function pickTask(id) {
  taskState.open = id;
  origin = null;
  setHash({ view: "tasks", open: id });
  renderTasks();
  renderTaskForm();
}

function renderTasks() {
  const add = el("button", { type: "button" }, "Add a task");
  add.onclick = () => pickTask(null);
  const expecting = taskInfo.tasks.filter((task) => task.expect).length;
  $("tasks-about").replaceChildren(
    `${plural(taskInfo.tasks.length, "task")}, ${expecting} with expectations, in ${taskInfo.path}`, add);
  const columns = [
    { label: "id", get: (task) => task.id },
    { label: "kind", get: (task) => task.kind, wrap: true },
    { label: "prompt", get: (task) => task.prompt, wrap: true },
    { label: "expects", get: (task) => expectText(task.expect), wrap: true },
  ];
  // Where a task came from is private, and is shown only where that record is.
  if (taskInfo.promotions != null) {
    columns.push({ label: "from", wrap: true,
      get: (task) => promotedFrom(task.id).map((p) => `chat exchange ${p.trajectory_id}`).join("; ") });
  }
  table($("tasks-table"), columns, taskInfo.tasks, taskState, { key: (task) => task.id, onPick: (task) => pickTask(task.id) });
}

// The form for one task: the one being edited, a draft made from a chat
// exchange, or an empty one.
function renderTaskForm(draft = null) {
  const editing = taskState.open;
  const task = draft ?? taskInfo.tasks.find((each) => each.id === editing) ?? {};
  const field = (name, attrs = {}) => {
    const input = el(attrs.rows ? "textarea" : "input", { id: "task-" + name, ...attrs });
    input.value = task[name] ?? "";
    return input;
  };
  const id = field("id", { placeholder: "short-and-hyphenated" });
  if (editing) id.readOnly = true;
  const prompt = field("prompt", { rows: 3 });
  const notes = field("notes", { rows: 3 });
  const context = field("user_context", { rows: 3 });
  const expect = el("textarea", { id: "task-expect", rows: "3", spellcheck: "false" });
  expect.value = task.expect ? JSON.stringify(task.expect) : "";
  const problem = el("span", { class: "problem", role: "alert" });
  const save = el("button", { class: "save", type: "submit" }, editing ? "Save task" : "Add task");

  const came = editing ? promotedFrom(editing) : [];
  const form = el("form", { class: "task-form" },
    el("h2", {}, editing ? editing : origin ? "A task from a chat exchange" : "A new task"),
    origin ? el("p", { class: "origin" }, "Filled in from the conversation, for you to reword. Only the task is " +
      "saved to the repo; that it began as a conversation is noted in the private data folder.") : null,
    came.length ? el("p", { class: "hint" }, "Began as " + came.map((p) => `chat exchange ${p.trajectory_id}`).join(", ") + ".") : null,
    el("label", { for: "task-id" }, "ID"), id,
    editing ? el("p", { class: "hint" }, "Saved runs name a task by its id, so it cannot be changed.") : null,
    el("label", { for: "task-prompt" }, "PROMPT"), prompt,
    el("p", { class: "hint" }, "The user's words, and the only thing the model sees."),
    el("label", { for: "task-notes" }, "NOTES"), notes,
    el("p", { class: "hint" }, "What a good run looks like, for whoever reads the trajectory."),
    el("label", { for: "task-user_context" }, "USER CONTEXT (OPTIONAL)"), context,
    el("p", { class: "hint" }, "What this user knows but hasn't said: the stand-in user answers follow-up questions from it."),
    el("label", { for: "task-expect" }, "EXPECT (OPTIONAL, AS JSON)"), expect,
    task.expect ? el("p", { class: "hint" }, "As it stands: " + expectText(task.expect) + ".") : null,
    el("p", { class: "hint" }, "What a run is held to, and so which failure modes are looked for in it: " +
      '{"tool": "required", "resolves": ["sherman-island"], "covers": {"day": 1, "from": "08:00", "to": "11:00"}}. ' +
      'resolves takes spot slugs, positions as {"lat": .., "lon": ..}, or "none" for a place that does not exist; ' +
      'covers counts day 0 as today as the run sees it, or names a weekday ("sunday"); "ambiguous": true is for a name several places share.'),
    el("div", {}, save, problem));
  form.onsubmit = async (event) => {
    event.preventDefault();
    const fields = { id: id.value, prompt: prompt.value, notes: notes.value, user_context: context.value };
    if (expect.value.trim()) {
      try {
        fields.expect = JSON.parse(expect.value);
      } catch (error) {
        problem.textContent = "expect is not JSON: " + error.message;
        return;
      }
    }
    save.disabled = true;
    try {
      const saved = editing
        ? await sendJSON("PUT", "api/tasks/" + encodeURIComponent(editing), { task: fields })
        : await sendJSON("POST", "api/tasks", origin ? { task: fields, from: origin } : { task: fields });
      await loadTasks();
      pickTask(saved.task.id);
    } catch (error) {
      problem.textContent = error.message;
      save.disabled = false;
    }
  };
  $("task-form").replaceChildren(form);
}

// On a chat exchange: the task it became, or the way to make it one.
function promotionControl(r, c, file) {
  const became = promotedTo(r.trajectory_id);
  if (became.length) return el("span", { class: "became" }, "became task " + became.map((p) => p.task_id).join(", "));
  const make = el("button", { type: "button", title: "Open the task form filled in from this conversation" }, "Make a task");
  make.onclick = () => {
    // What the person said, in order: the first message is the prompt, and
    // what they added afterwards is offered as what the user knows.
    const said = c.exchanges.flatMap((each) => each.steps.filter((s) => s.type === "user" && !s.simulated).map((s) => s.text));
    origin = { source: "chat", run: file, trajectory_id: r.trajectory_id };
    show("tasks", {}, { prompt: said[0] ?? "", user_context: said.slice(1).join("\n") });
  };
  return make;
}
