// The run viewer: what went wrong in a run, and who says so.
// Plain scripts loaded in order by index.html; they share one global scope.

// Under a run: every failure mode that was looked for in it, whether it was
// found, and where a person has confirmed or struck what the program found or
// added something it cannot see. One list, in one vocabulary.
function renderFindings(r) {
  const looked = findingsOf(r);
  const standing = labelsOf(r).at(-1);
  const given = standing ? standing.categories ?? [] : [];
  const struck = rejectedOf(r);
  const added = given.filter((failure) => !foundOf(r).includes(failure));
  if (!looked.length && !added.length) return null;
  const mark = (finding) => {
    if (!finding.found) return given.includes(finding.failure) ? " · you say it is there" : "";
    if (struck.includes(finding.failure)) return " · you struck this";
    return given.includes(finding.failure) ? " · confirmed by you" : "";
  };
  const count = failuresOf(r).length;
  return el("div", { class: "findings" },
    el("div", { class: "who" }, `FAILURE MODES · ${count ? `${count} found` : "none found"}`),
    looked.map((finding) => el("div", { class: "finding" },
      el("span", { class: finding.found && !struck.includes(finding.failure) ? "fail" : "pass" }, finding.found ? "found" : "clear"), " ",
      el("code", {}, finding.failure), el("span", { class: "small" }, finding.detail + mark(finding)))),
    added.filter((failure) => !looked.some((finding) => finding.failure === failure)).map((failure) => el("div", { class: "finding" },
      el("span", { class: "fail" }, "found"), " ", el("code", {}, failure),
      el("span", { class: "small" }, "by you: " + (labelInfo.categories[failure] ?? "")))));
}
