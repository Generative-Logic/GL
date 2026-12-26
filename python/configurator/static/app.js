/*
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.

GL run configurator page. The state is the open run file: its named configs and its batches, the nodes of a tree,
each naming its config and its parent. Its MPL folder (definitions and interfaces.json) is read as saved, and the
MPL editor (mpl.html) changes it. Every change is compiled by the local server in memory; Save writes the run file
and its batch configs (files/runs/<run>/run.json -> Config<Batch>.json). The shared helpers, dialogs and the panel
under the page are in common.js.
*/
"use strict";

const S = { lib: null, runName: null, run: null, interfaces: null, reports: {}, view: { kind: "run" },
  folder: "", error: "", selectedMpl: null, openSlot: null, mplFolder: "", mplCheck: null,
  base: null, undo: [], redo: [], lastSnap: "", savedUncompiled: false, upgraded: null, removed: [], retired: [], stale: [],
  runMode: "full", shortcut: null, machine: null, branch: null };

// ---------------------------------------------------------------- helpers
// A whole-number field: empty clears the value; anything but a whole number is refused and the stored value shown again.
function wholeNumber(e, label, stored, store) {
  const raw = e.target.value.trim();
  if (raw === "") { store(undefined); return; }
  const n = Number(raw);
  if (!Number.isInteger(n)) { setStatus(`${label}: a whole number, please (found ${raw})`, "error"); e.target.value = stored ?? ""; return; }
  store(n);
}
const notationLine = () => h("p", { class: "notation" }, h("b", {}, "Notation. "), S.lib.notation);

// ---------------------------------------------------------------- names
const VALUE_LABELS = { N: "N", i0: "0", i1: "1", i2: "2", i3: "3", i4: "4", i5: "5", i6: "6", i7: "7", i8: "8",
  s: "successor", id: "identity", "+": "+", "*": "×" };
const valueLabel = (v) => VALUE_LABELS[v] || v;
const typeInfo = (label) => S.lib.value_types.find((t) => t.label === label) || { label, name: label, help: "" };
const ifaceOf = (name) => S.interfaces.interfaces.find((i) => i.name === name);
const defOf = (name) => S.lib.definitions.find((d) => d.name === name);
// An MPL a config comes to use brings every MPL its body names, in turn, with count 0 (the library's `uses`): the
// compile refuses a batch that lacks one (compiler.compile_batch), since the native compiler cannot compile it. An
// MPL whose first line does not parse has no library entry yet, and the MPL editor's Compile names its problem.
function addUses(b, name) {
  const todo = [name];
  while (todo.length) {
    const def = defOf(todo.shift());
    if (!def) continue;
    for (const used of def.uses) if (!usage(b, used)) { b.mpls.push({ name: used, count: 0 }); todo.push(used); }
  }
}
const configOf = () => S.run.configs[S.view.config];
const configNamed = (name) => S.run.configs.find((c) => c.name === name);
const anchorsOfRun = () => S.interfaces.interfaces.filter((i) => i.name.startsWith("Anchor")).map((i) => i.name);
function usage(config, name) { return config.mpls.find((u) => u.name === name); }
function generated(config) {
  return config.mpls.filter((u) => (u.count || 0) > 0 || u.special_shapes || u.domain).map((u) => u.name);
}
function anchorValues(config, type) {
  const anchor = ifaceOf(config.anchor);
  return anchor ? anchor.args.filter((a) => a.type === type).map((a) => a.name) : [];
}
// The batches that use a config, in tree order: a change of the config applies to each of them.
const batchesUsing = (name) => treeOrder().filter((b) => batchNamed(b).config === name);

// ---------------------------------------------------------------- the tree
// The run's batches are the nodes of a tree: each names its config and, but for the one root, its parent; siblings
// stand in the order of the run file. A run being edited may hold more than one top batch (one not connected yet) or a
// cycle; it then does not compile, and these helpers stay finite on it.
const batchNamed = (name) => S.run.batches.find((b) => b.name === name);
const parentOf = (b) => (b.parent && b.parent !== b.name && batchNamed(b.parent) ? b.parent : null);
const childrenOf = (name) => S.run.batches.filter((b) => b.name !== name && b.parent === name).map((b) => b.name);
// The batches drawn at the top: the root, and every batch not connected yet.
const topBatches = () => S.run.batches.filter((b) => !parentOf(b)).map((b) => b.name);
// Depth first from each top batch, children in the run file's order: the order a full run runs the batches in.
function treeOrder() {
  const order = [], seen = new Set();
  const visit = (name) => { if (seen.has(name)) return; seen.add(name); order.push(name); childrenOf(name).forEach(visit); };
  topBatches().forEach(visit);
  S.run.batches.forEach((b) => visit(b.name));   // a cycle: entered once, at its first batch in the run file
  return order;
}
// The path from the top down to a batch, the batch last; a cycle ends the walk where it repeats.
function rootPath(name) {
  const path = [], seen = new Set();
  for (let b = batchNamed(name); b && !seen.has(b.name); b = parentOf(b) ? batchNamed(b.parent) : null) {
    seen.add(b.name); path.unshift(b.name);
  }
  return path;
}
// The tips, each ending a branch: the batches without children, in tree order.
const tipNames = () => treeOrder().filter((name) => !childrenOf(name).length);
// The siblings of a batch, itself included, in the run file's order: the children of its parent, or the top batches.
function siblingsOf(name) {
  const parent = parentOf(batchNamed(name));
  return parent ? childrenOf(parent) : topBatches();
}

// ---------------------------------------------------------------- the branch and the shortcut
// A tip's check box ticks its branch (page state, kept in the page's address): Run then runs the root path of that tip
// alone (main.py --branch). With none ticked Run runs the whole tree. The shortcut runs the last batches of one branch
// again, in their own folders, from the folders of the batches before them: the ticked branch, or the only branch of a
// run with one. It always runs the branch's tip and, without gaps, the batches before it ticked on the branch's path
// (the tip's shortcut_batches in the run file).
const shortcutTip = () => S.branch || (tipNames().length === 1 ? tipNames()[0] : null);
const shortcutCount = (tip) => Math.max(1, Math.min(batchNamed(tip).shortcut_batches || 1, rootPath(tip).length));
function shortcutTags() {
  const tip = shortcutTip();
  if (!tip) return [];
  const path = rootPath(tip);
  return path.slice(path.length - shortcutCount(tip));
}
function setShortcutCount(tip, count) {
  const b = batchNamed(tip);
  if (count <= 1) delete b.shortcut_batches; else b.shortcut_batches = count;
  changed();
}
function setBookTitle(tip, value) {
  const b = batchNamed(tip), clean = value.trim();
  if (clean) b.book_title = clean; else delete b.book_title;
  changed();
}
function setBranch(tip) {
  S.branch = tip;
  keepPlace();
  if (S.runMode === "shortcut") refreshShortcut();
  showRunState(); renderRunModeSelect(); renderMainSafely();
}
// The question the shortcut's verdict answers: the run as shown (its tree with every shortcut choice) and the branch.
const shortcutQuestion = () => ({ name: S.runName, batches: S.run.batches, branch: S.branch });
// Whether the shortcut can run now, asked of the server for the run as shown against the inputs as saved; the answer for
// an older question is dropped.
let shortcutAsked = "";
async function refreshShortcut() {
  if (!S.run || !S.run.batches.length) { S.shortcut = null; showRunState(); return; }
  const body = shortcutQuestion();
  const asked = JSON.stringify(body);
  shortcutAsked = asked;
  let verdict;
  try { verdict = await api("POST", "/api/shortcut", body); }
  catch (e) { verdict = { possible: false, reason: e.message, built_at: null, batches: shortcutTags() }; }
  if (shortcutAsked !== asked) return;
  S.shortcut = Object.assign(verdict, { asked });
  showRunState();
  if (S.view.kind === "run") renderMainSafely();
}
// The verdict for the run as shown now, or null while the server has not answered for it.
function shortcutVerdict() {
  if (!S.shortcut || !S.run) return null;
  return S.shortcut.asked === JSON.stringify(shortcutQuestion()) ? S.shortcut : null;
}
// What Run runs, in words: the whole tree, the ticked branch, or the shortcut of a branch.
function runScope() {
  if (S.runMode === "shortcut") {
    const tip = shortcutTip();
    return tip ? `the shortcut of branch ${tip}: ${shortcutTags().join(", ")}` :
      "the shortcut of one branch: tick the branch first";
  }
  if (S.branch) {
    const path = rootPath(S.branch);
    return `branch ${S.branch}: ${path.length > 3 ? `${path[0]} … ${S.branch}` : path.join(", ")} (${path.length} ` +
      `batch${path.length === 1 ? "" : "es"})`;
  }
  const count = S.run.batches.length;
  return `the whole tree, ${count} batch${count === 1 ? "" : "es"}`;
}
// The run modes of the drop-downs beside Run (top bar and run card, one switch): the full run (the whole tree, or the
// ticked branch), the default, or the shortcut of a branch.
function runModeOptions() {
  const tags = S.run && S.run.batches.length ? shortcutTags() : [];
  return [h("option", { value: "full", selected: S.runMode === "full" }, "Full run"),
    h("option", { value: "shortcut", selected: S.runMode === "shortcut", disabled: !tags.length },
      tags.length ? `Shortcut: ${tags.join(", ")}` : "Shortcut (tick a branch)")];
}
function setRunMode(mode) {
  S.runMode = mode;
  for (const select of document.querySelectorAll("#run-mode, [data-id=card-run-mode]")) select.value = mode;
  if (mode === "shortcut") refreshShortcut();
  showRunState();
  if (S.view.kind === "run") renderMainSafely();
}
function renderRunModeSelect() {
  const select = document.getElementById("run-mode");
  select.replaceChildren(...runModeOptions());
  select.value = S.runMode;
}

// ---------------------------------------------------------------- editing, undo and saving
// The page edits a working copy of the run; S.base keeps its last saved text. Files change only on Save. Every change records the state before it, so Undo steps
// back one change at a time and Redo forward again; "Undo all" returns to the last save (itself one step Undo can
// take back). A new change after an Undo drops the steps Redo could still take.
let checkTimer = null, checking = 0, checkAgain = false, checkPromise = null, saving = 0, renderLater = false,
  pointerDown = false;
// Work that needs a view's elements in the page, where their sizes are known (the rows of the tree, layoutTree): queued
// while the view is built, done by renderMain once the view is in place.
const afterRender = [];
// Observed by the recreation scenario: no compile check pending or in flight, no save in flight.
window.__glIdle = () => checkTimer === null && checking === 0 && saving === 0;
const locked = () => !!S.run && runStatus.state === "running" && runStatus.run === S.runName;
const snapshot = () => JSON.stringify({ run: S.run });
function restore(text) {
  const folder = S.run && S.run.mpl_folder;
  S.run = JSON.parse(text).run;
  if (S.run.mpl_folder !== folder) loadFolder(S.run.mpl_folder);
}
// A run converted from the earlier file format stays unsaved until Save writes it in the current one, a run shown
// without the background theorems folders its file names (S.removed) or without the prover settings this GL version
// retired (S.retired) until Save writes it without them, and a run whose config folder is out of date (S.stale) until
// Save compiles it again.
function unsaved() {
  if (!S.run || !S.base) return false;
  return S.upgraded || S.removed.length > 0 || S.retired.length > 0 || S.stale.length > 0 || edited();
}
// The run differs from its last save: changes Undo all can take back.
function edited() { return !!S.run && !!S.base && JSON.stringify(S.run) !== S.base.run; }
// Only the compile is out of date: no change of the run, no conversion.
function onlyStale() { return S.stale.length > 0 && !S.upgraded && !S.removed.length && !S.retired.length && !edited(); }
// The out-of-date files, as a sentence's subject.
function staleFiles(files) { return `${files.join(", ")} ${files.length > 1 ? "are" : "is"}`; }
// The ticked branch stays ticked while its tip is a tip of the run as shown: a change that gives it a child, removes it
// or renames it (renameBatch follows the rename) unticks it, and Run runs the whole tree again.
function keepBranch() {
  if (S.branch && !tipNames().includes(S.branch)) { S.branch = null; keepPlace(); }
}
function changed() {
  const now = snapshot();
  if (now !== S.lastSnap) { S.undo.push(S.lastSnap); if (S.undo.length > 500) S.undo.shift(); S.lastSnap = now; S.redo = []; }
  keepBranch(); scheduleCheck(); showSaveState(); renderSoon();
  if (S.runMode === "shortcut") refreshShortcut();
}
function undo() {
  if (!S.undo.length || locked()) return;
  S.redo.push(S.lastSnap);
  restore(S.undo.pop()); S.lastSnap = snapshot();
  keepBranch(); setStatus("Undid the last change", "ok"); scheduleCheck(); showSaveState(); render();
  if (S.runMode === "shortcut") refreshShortcut();
}
function redo() {
  if (!S.redo.length || locked()) return;
  S.undo.push(S.lastSnap);
  restore(S.redo.pop()); S.lastSnap = snapshot();
  keepBranch(); setStatus("Redid the change", "ok"); scheduleCheck(); showSaveState(); render();
  if (S.runMode === "shortcut") refreshShortcut();
}
function undoAll() {
  if (!edited() || locked()) return;
  S.undo.push(S.lastSnap); S.redo = [];
  restore(JSON.stringify({ run: JSON.parse(S.base.run) }));
  S.lastSnap = snapshot();
  keepBranch();
  setStatus("Undid every change since the last save (Undo brings them back)", "ok"); scheduleCheck(); showSaveState(); render();
  if (S.runMode === "shortcut") refreshShortcut();
}
// The page compiles the working copy in memory (nothing is written) to show what each rule compiles to; one
// request at a time, the last one carrying the latest state.
function scheduleCheck() { clearTimeout(checkTimer); checkTimer = setTimeout(() => { checkTimer = null; check(); }, 250); }
function check() {
  if (!S.run) return Promise.resolve();   // a run being deleted, or none yet: nothing to check
  if (checkPromise) { checkAgain = true; return checkPromise; }
  checkPromise = (async () => {
    checking += 1;
    const name = S.runName, body = { run: clone(S.run) };
    try {
      const out = await api("POST", `/api/check?name=${encodeURIComponent(name)}`, body);
      if (name === S.runName) { S.reports = out.reports; S.folder = out.folder; S.machine = out.machine; S.error = "";
        S.uncompiled = false; if (out.stale) showStale(out.stale); }
    } catch (e) {
      if (name === S.runName) { S.error = e.message; S.uncompiled = true; }
    }
    checking -= 1;
    checkPromise = null;
    if (checkAgain) { checkAgain = false; await check(); }
    showSaveState();
    renderMainSafely();
  })();
  return checkPromise;
}
// Save: the run file, then the batch configs compiled from it (a run that does not compile is saved as a draft and
// keeps its last configs). Returns true when the files were saved.
async function save() {
  if (!S.run || !unsaved() || locked()) return !unsaved();
  saving += 1;
  const name = S.runName, run = clone(S.run);
  let saved = false;
  try {
    const out = await api("POST", `/api/save?name=${encodeURIComponent(name)}`, { run });
    saved = true;
    S.lib.runs = out.runs;
    S.base = { run: JSON.stringify(run) };
    S.upgraded = null; S.removed = []; S.retired = [];
    try {
      const c = await api("POST", `/api/compile?name=${encodeURIComponent(name)}`);
      S.savedUncompiled = false; S.stale = [];
      const when = new Date().toLocaleTimeString();
      setStatus(`Saved — compiled ${c.changed.length ? c.changed.length + " changed config" + (c.changed.length > 1 ? "s" : "") :
        "configs, no change"} in ${c.folder} — ${when}`, "ok", c.changed.join(", "));
    } catch (e) {
      S.savedUncompiled = true;
      setStatus("Saved as a draft, not compiled: " + e.message, "error");
    }
  } catch (e) { setStatus("Not saved: " + e.message, "error"); }
  saving -= 1;
  showSaveState(); render();
  if (S.runMode === "shortcut") refreshShortcut();
  // The MPL editor names the runs on its folder that are out of date (mpl.js, refreshRuns); posted after the try, so no
  // error of it can report saved files as not saved.
  if (saved) new BroadcastChannel("gl-gui").postMessage({ kind: "run-saved", run: name });
  return saved;
}
// The files of the run's config folder that are not what the saved run compiles to now, as the page's check reports
// them (a batch's conjectures file changed in the MPL editor, for instance). The run stays unsaved until Save compiles
// it again; the status states the fact, and states it again when the files are up to date without this page's Save
// (the file changed back, or the run was compiled from another tab or by gui.py --compile).
function showStale(stale) {
  const before = S.stale;
  S.stale = stale;
  if (JSON.stringify(stale) === JSON.stringify(before)) return;
  if (stale.length) setStatus(`${staleFiles(stale)} not what run ${S.runName} compiles to now; Save compiles it again`, "ok");
  else setStatus(`${staleFiles(before)} what run ${S.runName} compiles to again`, "ok");
}
function showSaveState() {
  const dirty = unsaved();
  const button = document.getElementById("save-button");
  button.disabled = !dirty || locked();
  button.classList.toggle("primary", dirty);
  button.textContent = dirty ? "Save •" : "Saved";
  document.getElementById("undo-button").disabled = !S.undo.length || locked();
  document.getElementById("redo-button").disabled = !S.redo.length || locked();
  document.getElementById("undo-all-button").disabled = !edited() || locked();
  document.title = (dirty ? "• " : "") + "GL run configurator";
  showRunState();
}
// Before the page leaves a run with unsaved changes it asks: save them, discard them, or stay.
function confirmLeave(then) {
  if (!unsaved()) return then();
  if (onlyStale()) {
    choose(`The configs of run ${S.runName} are out of date`, h("p", {}, `${staleFiles(S.stale)} not what the run ` +
      "compiles to now. Save compiles it again; or leave the configs as they are?"),
    [["cancel", "Stay"], ["leave", "Leave them"], ["save", "Save", "primary"]], async (answer) => {
      if (answer === "save") { if (await save()) then(); else renderRunSelect(); }
      else if (answer === "leave") then();
      else renderRunSelect();
    });
    return;
  }
  choose(`Run ${S.runName} has unsaved changes`, h("p", {}, "Save them first, or leave them behind?"),
    [["cancel", "Stay"], ["discard", "Discard them"], ["save", "Save", "primary"]], async (answer) => {
      if (answer === "save") { if (await save()) then(); else renderRunSelect(); }
      else if (answer === "discard") { undoAll(); then(); }
      else renderRunSelect();
    });
}
// Leaving the page asks first while the run page or the MPL editor over it has unsaved changes.
window.addEventListener("beforeunload", (e) => {
  const editorUnsaved = editorFrame && editorFrame.contentWindow.editorReady && editorFrame.contentWindow.unsaved();
  if (unsaved() || editorUnsaved) { e.preventDefault(); e.returnValue = ""; }
});
document.addEventListener("keydown", (e) => {
  if (editorShown()) return;   // the keys belong to the MPL editor while its view is shown
  const key = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && key === "s") { e.preventDefault(); save(); }
  else if ((e.ctrlKey || e.metaKey) && (key === "z" || key === "y") && !editing() && !document.getElementById("dialog").open) {
    e.preventDefault(); if (key === "y" || e.shiftKey) redo(); else undo(); }
});
// A field being typed into keeps its text, and a click in progress keeps its target: a render that would
// replace them waits until the field is left or the button released.
function editing() {
  const a = document.activeElement;
  return !!a && !!a.closest && !!a.closest("#main") && /^(INPUT|TEXTAREA)$/.test(a.tagName) && !/^(checkbox|radio)$/.test(a.type);
}
function renderSoon() { if (editing() || pointerDown) renderLater = true; else render(); }
function renderMainSafely() { if (editing() || pointerDown) renderLater = true; else renderMain(); }
// The waiting render runs once the field is left or the button released, and looks again when it is due: the release
// that ends a click into a text field has put the focus there, and rendering then would replace the field the user is
// about to type into (its focus falling to the page body). It then waits on until that field is left.
function renderDeferred() {
  if (!renderLater || pointerDown) return;
  setTimeout(() => { if (!renderLater || editing() || pointerDown) return; renderLater = false; render(); }, 0);
}
document.addEventListener("pointerdown", () => { pointerDown = true; }, true);
document.addEventListener("pointerup", () => { pointerDown = false; renderDeferred(); }, true);

// ---------------------------------------------------------------- loading
// Opens a run as saved: the working copy equals the saved files, and the undo history starts empty.
async function loadRun(name) {
  const data = await api("GET", `/api/run?name=${encodeURIComponent(name)}`);
  S.runName = name; S.run = data.run; setFolder(data);
  S.base = { run: JSON.stringify(S.run) };
  S.upgraded = data.upgraded_from; S.removed = data.removed_background; S.retired = data.removed_retired;
  S.undo = []; S.redo = []; S.lastSnap = snapshot(); S.error = ""; S.uncompiled = false; S.savedUncompiled = false;
  S.stale = [];
  S.machine = null;
  S.view = { kind: "run" };
  S.runMode = "full"; S.shortcut = null; S.branch = null;
  // The run panel shows this run's books: forget the previous run's until the server answers for this one.
  runStatus = Object.assign({}, runStatus, { books: {} });
  pollStatus();
  try { localStorage.setItem("gl-run", name); } catch (e) { /* private window */ }
  await check();
  S.savedUncompiled = S.uncompiled;
  if (S.upgraded) setStatus(`Run ${name} was saved in the earlier format ${S.upgraded} and is shown converted; Save writes it ` +
    "in the current format", "ok");
  // A background theorems folder works in no run (the compile refuses it), so the page shows the run without it.
  if (S.removed.length) setStatus((S.upgraded ? `Run ${name} was saved in the earlier format ${S.upgraded} and is shown ` +
    "converted. " : "") + `In run ${name}, ${S.removed.map((r) => `config ${r.config} named the background theorems ` +
    `folder ${r.folder}`).join(", ")}, which no run can use, so the run is shown without it; Save writes the run without it`,
  "ok");
  // A prover setting this GL version retired has no field and the compile refuses it, so the page shows the run
  // without it.
  if (S.retired.length) {
    const them = S.retired.length > 1 ? "them" : "it";
    setStatus((S.upgraded ? `Run ${name} was saved in the earlier format ${S.upgraded} and is shown converted. ` : "") +
      (S.removed.length ? `In run ${name}, ${S.removed.map((r) => `config ${r.config} named the background theorems ` +
        `folder ${r.folder}`).join(", ")}, which no run can use. ` : "") +
      `In run ${name}, ${S.retired.map((r) => `config ${r.config} held the prover setting ${r.setting}, which this GL ` +
        `version retired (${r.reason})`).join(", ")}, so the run is shown without ${them}; Save writes the run without ` +
      them, "ok");
  }
  showSaveState(); render();
}
// The run's MPL folder as saved: its interfaces, the MPLs a run can name, and the folder's check.
function setFolder(data) {
  S.mplFolder = data.mpl_folder; S.interfaces = data.interfaces; S.lib.definitions = data.definitions; S.mplCheck = data.mpl_check;
}
async function loadFolder(folder) {
  try { setFolder(await api("GET", `/api/mpl-folder?path=${encodeURIComponent(folder)}`)); }
  catch (e) { setStatus(e.message, "error"); return; }
  scheduleCheck(); renderSoon();
}
// The MPL editor saves the folder; the run page reads it again when the editor says so, when the editor's view closes
// and when the page gets the focus back. The shortcut's verdict depends on the saved inputs too: it is asked again.
function refreshFolder() {
  if (S.run && !locked()) { loadFolder(S.run.mpl_folder); if (S.runMode === "shortcut") refreshShortcut(); }
}
// The MPLs the run's configs use that do not compile, with everything they use, from the folder's check.
function failingMpls() {
  if (!S.mplCheck || !S.run) return [];
  const mpls = S.mplCheck.mpls, seen = new Set(), todo = S.run.configs.flatMap((c) => c.mpls.map((u) => u.name))
    .filter((n) => !S.lib.atomic.some((a) => a.name === n));
  while (todo.length) {
    const n = todo.pop();
    if (seen.has(n)) continue;
    seen.add(n);
    if (mpls[n]) todo.push(...mpls[n].uses);
  }
  return [...seen].filter((n) => !mpls[n] || !mpls[n].ok).sort(byName);
}
function runProblems() {
  const list = [];
  if (S.error) list.push({ mpl: null, where: `run ${S.runName}`, line: null, column: null, message: "does not compile: " + S.error });
  const failing = new Set(failingMpls());
  if (S.mplCheck) list.push(...S.mplCheck.problems.filter((p) => p.mpl && failing.has(p.mpl)));
  for (const n of failing) if (!S.mplCheck.mpls[n]) list.push({ mpl: null, where: `run ${S.runName}`, line: null, column: null,
    message: `uses ${n}, which is not in its MPL folder ${S.run.mpl_folder}` });
  for (const p of machineProblems()) list.push({ mpl: null, where: `run ${S.runName}`, line: null, column: null,
    message: `${p.message}: Run cannot start until it fits this computer; Save keeps it` });
  return list;
}
// ---------------------------------------------------------------- the MPL editor's view
// The MPL editor opens in this tab, in a frame over the run page that stays while it is hidden, so the run page and the
// editor both keep their state and their unsaved changes while the other is shown. The tab's history records the
// editor's view: the browser's Back button returns to the run page, as does the editor's Run configurator button.
let editorFrame = null;
const editorInHistory = () => !!(history.state && history.state.view === "editor");
const editorShown = () => !!editorFrame && !editorFrame.hidden;
function editorUrl(folder, place) {
  const query = new URLSearchParams({ folder });
  if (place && place.mpl) { query.set("mpl", place.mpl); if (place.line) { query.set("line", place.line); query.set("column", place.column || 1); } }
  if (place && place.tabs) query.set("tabs", place.tabs);
  return "/mpl.html?" + query.toString();
}
// Shows the editor's view over the run page, or the run page again, which then reads the MPL folder again.
function showEditor(shown) {
  editorFrame.hidden = !shown;
  document.documentElement.classList.toggle("editor-shown", shown);
  if (shown) editorFrame.focus(); else refreshFolder();
  keepPlace();
  placeLoadCorner();
}
// Opens the MPL editor at a place: the run's MPL folder, and the MPL and its line when given.
function openInEditor(place) {
  const folder = S.run ? S.run.mpl_folder : "";
  if (!editorFrame) {
    editorFrame = h("iframe", { class: "editor-view", title: "MPL editor", "data-id": "editor-view", src: editorUrl(folder, place) });
    document.body.append(editorFrame);
  } else if (editorFrame.contentWindow.editorReady) editorFrame.contentWindow.openPlace(folder, place);
  else editorFrame.contentWindow.location.replace(editorUrl(folder, place));
  showEditor(true);
  if (!editorInHistory()) history.pushState({ view: "editor" }, "");
}
// The editor's Run configurator button: back to the run page, through the tab's history when the editor's view is in it.
window.showRunPage = () => { if (editorInHistory()) history.back(); else showEditor(false); };
window.addEventListener("popstate", () => {
  if (editorInHistory()) { if (editorFrame) showEditor(true); else openInEditor(null); }
  else if (editorShown()) showEditor(false);
});
// ---------------------------------------------------------------- the page's place
// The page keeps its place in its address — the view, the config and its tab, or the editor's view with the MPLs it
// has open, and the ticked branch — and its scroll position for this tab, so a reload (Ctrl+R) returns to where it was.
let editorPlace = null;   // the MPLs the editor has open and the one it shows, as the editor reports them
function placeHash() {
  const q = new URLSearchParams();
  if (editorShown()) {
    q.set("view", "editor");
    if (editorPlace && editorPlace.mpl) { q.set("mpl", editorPlace.mpl); q.set("tabs", editorPlace.tabs.join(",")); }
  } else if (S.view.kind === "config" && S.run.configs[S.view.config]) {
    q.set("view", "config"); q.set("config", S.run.configs[S.view.config].name); q.set("tab", S.view.tab || "basics");
  } else q.set("view", S.view.kind);
  if (S.branch) q.set("branch", S.branch);
  return "#" + q.toString();
}
function keepPlace() { if (S.run) history.replaceState(history.state, "", placeHash()); }
window.editorPlace = (mpl, tabs) => { editorPlace = { mpl, tabs }; keepPlace(); };
// After the run is loaded: the view the address held when the page was loaded, the editor's view included, and the
// ticked branch while it is a tip of the run.
function restorePlace(place) {
  const view = place.get("view");
  if (view === "config") {
    const index = S.run.configs.findIndex((c) => c.name === place.get("config"));
    if (index >= 0) S.view = { kind: "config", config: index, tab: place.get("tab") || "basics" };
  } else if (view === "interfaces") S.view = { kind: "interfaces" };
  if (place.get("branch") && tipNames().includes(place.get("branch"))) S.branch = place.get("branch");
  render();
  if (editorInHistory() || view === "editor") openInEditor(place.get("mpl") ? { mpl: place.get("mpl"), tabs: place.get("tabs") || "" } : null);
  else try { const y = Number(sessionStorage.getItem("gl-scroll" + placeHash())); if (y) requestAnimationFrame(() => scrollTo(0, y)); }
  catch (e) { /* private window */ }
}
window.addEventListener("pagehide", () => {
  try { if (S.run && !editorShown()) sessionStorage.setItem("gl-scroll" + placeHash(), String(scrollY)); } catch (e) { /* private window */ }
});
async function boot() {
  const place = new URLSearchParams(location.hash.slice(1));   // before loading the run rewrites it
  S.lib = await api("GET", "/api/library");
  Panel.init((place) => { if (place.mpl) openInEditor(place); });
  initSystemLoad();
  window.addEventListener("focus", refreshFolder);
  // The pages need showModal and Object.fromEntries, and every browser that has both has BroadcastChannel: the channel
  // is used without a guard, and a browser without it stops here, with the error in view.
  new BroadcastChannel("gl-gui").onmessage = (e) => { if (e.data.kind === "folder-saved") refreshFolder(); };
  document.getElementById("main").addEventListener("focusout", renderDeferred);
  document.getElementById("menu-button").onclick = toggleMenu;
  document.getElementById("view-mpls").onclick = () => openInEditor(null);   // the views: the same switcher on both pages
  document.getElementById("new-run").onclick = () => { closeMenu(); confirmLeave(newRunDialog); };
  document.getElementById("save-folder").onclick = () => { closeMenu(); saveFolderDialog(); };
  document.getElementById("load-folder").onclick = () => { closeMenu(); loadFolderDialog(); };
  document.getElementById("delete-run").onclick = () => { closeMenu(); deleteRunDialog(); };
  document.getElementById("save-button").onclick = save;
  document.getElementById("undo-button").onclick = undo;
  document.getElementById("redo-button").onclick = redo;
  document.getElementById("undo-all-button").onclick = undoAll;
  document.getElementById("run-button").onclick = startRun;
  document.getElementById("stop-button").onclick = stopRun;
  document.getElementById("run-mode").onchange = (e) => setRunMode(e.target.value);
  let wanted = null;
  try { wanted = localStorage.getItem("gl-run"); } catch (e) { /* private window */ }
  const runs = S.lib.runs;
  // The run state and the proof books are known before the first page is drawn.
  runStatus = await api("GET", `/api/status${wanted && runs.includes(wanted) ? "?name=" + encodeURIComponent(wanted) : ""}`);
  if (runs.length) {
    await loadRun(runs.includes(wanted) ? wanted : (runs.includes("main") ? "main" : runs[0]));
    restorePlace(place);
  } else { render(); newRunDialog(); }
  // Loaded: the run is open, checked and drawn (its selector filled), or the New run dialog is open. Browser drivers
  // wait for this, not for S.lib, which is set before the run is even requested.
  window.__glReady = true;
  pollStatus();
}

// ---------------------------------------------------------------- frame
function render() { renderRunSelect(); renderRunModeSelect(); renderSide(); renderMain(); keepPlace(); }
function renderRunSelect() {
  const sel = document.getElementById("run-select");
  sel.replaceChildren(...S.lib.runs.map((r) => h("option", { value: r, selected: r === S.runName }, r)));
  sel.onchange = () => { const wanted = sel.value; confirmLeave(() => loadRun(wanted)); };
  // Delete run… acts on the open run; main, the shipped configuration, and the run in progress are never deleted.
  const del = document.getElementById("delete-run");
  del.disabled = !S.run || S.runName === "main" || locked();
  del.title = !S.run ? "" : S.runName === "main" ? "Run main is the shipped configuration and cannot be deleted" :
    locked() ? `Run ${S.runName} is in progress; Stop it before deleting it` : `Delete run ${S.runName}`;
}
function navLink(label, view, extra, id) {
  const active = JSON.stringify(view) === JSON.stringify(S.view);
  return h("a", { class: active ? "active" : "", "data-id": id, onclick: () => { S.view = view; S.openSlot = null; render(); } },
    label, extra);
}
function renderSide() {
  const side = document.getElementById("side");
  if (!S.run) { side.replaceChildren(); return; }
  side.replaceChildren(
    h("h4", {}, "Run"),
    navLink(S.runName, { kind: "run" }, null, "nav-run"),
    navLink("Interfaces", { kind: "interfaces" }, h("span", { class: "anchor-chip" }, S.run.mpl_folder), "nav-interfaces"),
    h("h4", {}, "Configs"),
    ...S.run.configs.map((c, i) => navLink(c.name, { kind: "config", config: i, tab: "basics" },
      h("span", { class: "anchor-chip" }, c.anchor || ""), `nav-config-${c.name}`)),
    h("a", { "data-id": "add-config", onclick: newConfigDialog }, "+ New config…"));
}
function renderMain() {
  const main = document.getElementById("main");
  const y = window.scrollY;
  afterRender.length = 0;
  if (!S.run) { main.replaceChildren(h("p", { class: "lead" }, "Create a run to begin.")); return; }
  const view = S.view.kind === "run" ? runView() : S.view.kind === "interfaces" ? interfacesView() : configView();
  const banner = locked() ? h("div", { class: "lock-box", "data-id": "locked" }, `Run ${S.runName} is in progress. Its batches read ` +
    "these settings until it ends, so they are locked; Stop the run to change them.") : null;
  const error = S.error ? h("div", { class: "error-box", "data-id": "error" }, "Does not compile: ", S.error,
    " \u2014 Run waits until the run compiles.") : null;
  const content = h("div", {}, view);
  if (locked()) makeInert(content);
  main.replaceChildren(...[error, banner, content].filter(Boolean));
  for (const place of afterRender.splice(0)) place();
  window.scrollTo(0, y);
  Panel.setProblems(runProblems(), `run ${S.runName}: its configs and the MPLs it uses (folder ${S.run.mpl_folder})`);
}

// ---------------------------------------------------------------- dialogs
// Deletes the open run, after a confirmation: its run file and its compiled configs. The page then opens run main.
function deleteRunDialog() {
  const name = S.runName;
  dialog(`Delete run ${name}?`, [h("p", {}, `Its folder files/runs/${name}/ is deleted: the run file, its compiled configs and ` +
    "everything the run produced — its batches' folders, its views and its proof books — with any unsaved change. This cannot be " +
    "undone; Save run to folder… keeps a copy of the run first."),
    h("p", {}, "The MPL folder belongs to every run that uses it and stays.")],
  async () => {
    // From here the page checks the run no more: a check due or one the window's focus starts would ask the server
    // about a run whose file is gone. A refused deletion shows the run again.
    clearTimeout(checkTimer); checkTimer = null;
    const shown = S.run;
    S.run = null;
    try {
      const out = await api("POST", "/api/delete-run", { name });
      S.lib.runs = out.runs;
      await loadRun(out.runs.includes("main") ? "main" : out.runs[0]);
      setStatus(`Run ${name} deleted`, "ok");
    } catch (e) { S.run = shown; render(); setStatus(e.message, "error"); }
  }, { label: "Delete", cls: "danger" });
}
function newRunDialog() {
  const name = h("input", { type: "text", "data-id": "new-run-name", placeholder: "for example primes" });
  const folder = folderField("new-run-folder", S.run ? S.run.mpl_folder : "files/definitions", false);
  // A copy starts from a saved run's batches; its MPL folder is offered as the new run's.
  const start = h("select", { "data-id": "new-run-copy", onchange: async () => {
    if (!start.value) return;
    try { folder.field.value = (await api("GET", `/api/run?name=${encodeURIComponent(start.value)}`)).run.mpl_folder; }
    catch (e) { setStatus(e.message, "error"); }
  } }, h("option", { value: "" }, "an empty run"), S.lib.runs.map((r) => h("option", { value: r }, `a copy of run ${r}`)));
  dialog("New run", [h("p", {}, h("label", {}, "Run name ", name)), h("p", {}, h("label", {}, "Start from ", start)),
    h("p", {}, "MPL folder: the definitions the run's batches may use, with their interfaces"), folder.row,
    explainBlock({ text: ["The run's batches may use the MPLs of this folder: its definition files <Name>.mpl and the interfaces of " +
      "interfaces.json. Several runs may share a folder; the MPL editor changes it. A path inside the project is stored relative " +
      "to it.", "A copy of a run starts with its description, every config, with all its settings, and its tree of batches " +
      "with each branch's shortcut choice, as saved; choosing it offers that run's MPL folder. Every run keeps its own folder " +
      "files/runs/<run>/: its run file, its configs compiled into configs/, and everything it produces — a folder per batch " +
      "and the proof books — so runs never overwrite each other."],
    examples: ["Run primes on files/definitions: files/runs/primes/run.json, its configs in files/runs/primes/configs/, its " +
      "per-branch proof books in files/runs/primes/books/<tip>/, and every MPL of files/definitions (prime, fold, interval, …) at its " +
      "configs' disposal.",
    "Run scratch, a copy of run main: main's configs and its tree of seventeen batches under the new name, to change one " +
      "config's supplied conjectures without touching main.",
    "Run primes on Documents/my MPLs: a folder of your own, started with the MPL editor's Save MPL as…; its interfaces.json was " +
      "created with the atomic MPLs when its first MPL was saved."] }, "new-run")],
  async () => {
    const run = name.value.trim();
    if (!/^[A-Za-z0-9_]+$/.test(run)) { setStatus("A run name uses letters, digits and _ only.", "error"); return; }
    try {
      const out = await api("POST", "/api/new-run", { name: run, mpl_folder: folder.field.value.trim(), copy: start.value });
      S.lib.runs = out.runs;
      await loadRun(run);
    } catch (e) { setStatus(e.message, "error"); }
  });
}
// The incubator batches' folders (python/batch_folders.py): the run page fills them in for a new incubator config.
const INCUBATOR_FOLDERS = { theorems_folder: "incubator/theorems", raw_proof_graph_folder: "incubator/raw_proof_graph" };
const NAME_RULE = /^[A-Za-z0-9_]+$/;
function refuseWhileLocked() {
  if (!locked()) return false;
  setStatus(`Run ${S.runName} is in progress; its configs and batches are locked until it ends.`, "error");
  return true;
}
// A new config: empty, or a copy of a config of this run (as edited here) or of another saved run (as saved), with every
// setting. A config named Incubator\u2026 gets the incubator folders; a main config copied from an incubator drops them and
// every setting the catalog marks incubator-only, so that a batch of it compiles as it is.
async function newConfigDialog() {
  if (refuseWhileLocked()) return;
  const anchors = anchorsOfRun();
  if (!anchors.length) {
    dialog("New config", h("p", {}, "Every config starts its conjectures with an anchor, and the run's MPL folder has none yet. " +
      "Create an anchor MPL (named Anchor\u2026, like AnchorPeano) in the MPL editor first."), () => {}, { label: "OK", cls: "primary" });
    return;
  }
  const sources = S.run.configs.map((c) => ({ label: `a copy of ${c.name}`, config: c }));
  for (const other of S.lib.runs.filter((r) => r !== S.runName)) {
    let saved;
    try { saved = (await api("GET", `/api/run?name=${encodeURIComponent(other)}`)).run; }
    catch (e) { setStatus(e.message, "error"); return; }
    for (const c of saved.configs) sources.push({ label: `a copy of ${c.name} (run ${other})`, config: c, run: other });
  }
  const name = h("input", { type: "text", "data-id": "new-config-name", placeholder: "for example Primes" });
  const anchor = h("select", { "data-id": "new-config-anchor" }, anchors.map((a) => h("option", { value: a }, a)));
  // Choosing a copy takes its anchor too; the anchor chosen afterwards replaces the copy's.
  const copy = h("select", { "data-id": "new-config-copy", onchange: () => {
    const source = copy.value === "" ? null : sources[Number(copy.value)].config;
    if (source && anchors.includes(source.anchor)) anchor.value = source.anchor;
    if (source && !name.value.trim()) name.value = source.name;
  } }, h("option", { value: "" }, "an empty config"), sources.map((s, i) => h("option", { value: String(i) }, s.label)));
  dialog("New config", [h("p", {}, h("label", {}, "Name ", name)),
    h("p", {}, h("label", {}, "Start from ", copy)), h("p", {}, h("label", {}, "Anchor ", anchor)),
    explainBlock({ text: ["A config holds everything a batch config says: its anchor, its MPLs, its conjecture filters, its " +
      "limits and its prover parameters. Drag it onto the tree to make a batch of it; several batches may use one config.",
      "A config may start as a copy of a config of this run or of another run, with every setting; the anchor chosen here " +
      "replaces the copy's. MPLs the run's folder lacks are listed under Problems."],
    examples: ["HWD1, a copy of config HWD1 of another run: that run's batch settings in this run, ready to become a branch after FTA2.",
      "IncubatorPrimes1, an empty config on AnchorIncubator8: it gets the incubator folders; a batch of it named " +
        "IncubatorPrimes1 runs before the batch Primes and proves ground facts for its counterexample filter."] },
    "new-config")],
  () => {
    const n = name.value.trim();
    if (!NAME_RULE.test(n) || configNamed(n)) {
      setStatus("A config name must be new and use letters, digits and _ only.", "error"); return; }
    const source = copy.value === "" ? null : sources[Number(copy.value)].config;
    const config = source ? Object.assign({ name: n }, clone(source), { name: n }) : { name: n, anchor: anchor.value,
      mpls: [{ name: anchor.value, count: 0 }], filters: {}, conjecturer: {}, prover: {} };
    if (source) { config.anchor = anchor.value; dropAnchorValues(config); }
    if (!config.mpls.some((u) => u.name === config.anchor)) config.mpls.push({ name: config.anchor, count: 0 });
    addUses(config, config.anchor);
    for (const [field, folder] of Object.entries(INCUBATOR_FOLDERS)) {
      if (n.startsWith("Incubator")) config[field] = folder;
      else if (config[field] === folder) delete config[field];
    }
    if (source && !n.startsWith("Incubator") && source.name.startsWith("Incubator")) {
      for (const section of ["conjecturer", "prover"])
        for (const p of S.lib.catalog[section]) if (p.incubator_only) delete config[section][p.key];
    }
    S.run.configs.push(config);
    S.view = { kind: "config", config: S.run.configs.length - 1, tab: "basics" };
    changed();
  });
}
// Renames a config; the batches that use it follow.
function renameConfig(config, name) {
  if (!NAME_RULE.test(name) || S.run.configs.some((c) => c !== config && c.name === name)) {
    setStatus("A config name must be new and use letters, digits and _ only.", "error"); render(); return false; }
  for (const b of S.run.batches) if (b.config === config.name) b.config = name;
  config.name = name;
  changed();
  return true;
}
function renameConfigDialog(index) {
  if (refuseWhileLocked()) return;
  const config = S.run.configs[index];
  const field = h("input", { type: "text", value: config.name, "data-id": "rename-config-name" });
  const users = batchesUsing(config.name);
  dialog(`Rename config ${config.name}`, [h("p", {}, h("label", {}, "Name ", field)),
    users.length ? h("p", { class: "muted" }, `The batches that use it (${users.join(", ")}) follow the new name.`) : null],
  () => { const n = field.value.trim(); if (n !== config.name) renameConfig(config, n); }, { label: "Rename", cls: "primary" });
}
// Deletes a config no batch uses.
function deleteConfigDialog(index) {
  if (refuseWhileLocked()) return;
  const config = S.run.configs[index];
  dialog(`Delete config ${config.name}?`, h("p", {}, "No batch uses it; Undo brings it back."), () => {
    S.run.configs.splice(index, 1);
    if (S.view.kind === "config") S.view = { kind: "run" };
    changed();
  }, { label: "Delete", cls: "danger" });
}

// ---------------------------------------------------------------- changing the tree
// A free batch name for a new batch of a config: the config's name when no batch has it (capitals aside, since a batch
// name names a folder), else name_2, name_3, \u2026
function freeBatchName(base) {
  const taken = new Set(S.run.batches.map((b) => b.name.toLowerCase()));
  if (!taken.has(base.toLowerCase())) return base;
  for (let k = 2; ; k += 1) if (!taken.has(`${base}_${k}`.toLowerCase())) return `${base}_${k}`;
}
function batchNameProblem(name, except) {
  if (!NAME_RULE.test(name)) return "A batch name uses letters, digits and _ only.";
  if (S.run.batches.some((b) => b !== except && b.name.toLowerCase() === name.toLowerCase()))
    return "A batch name must be new, capitals aside: it names the batch's folder.";
  return name === "Visu" ? "Visu is reserved: ConfigVisu.json is the verifier's configuration." : "";
}
// Shortcut choices and book titles belong only to tips; non-tips drop them, and a tip keeps at most as many batches
// as its path has and trims its book title.
function tidyShortcuts() {
  for (const b of S.run.batches) {
    if (childrenOf(b.name).length) {
      delete b.shortcut_batches;
      delete b.book_title;
      continue;
    }
    if (b.shortcut_batches) {
      if (b.shortcut_batches > rootPath(b.name).length) b.shortcut_batches = rootPath(b.name).length;
      if (b.shortcut_batches === 1) delete b.shortcut_batches;
    }
    if (b.book_title !== undefined) {
      const clean = typeof b.book_title === "string" ? b.book_title.trim() : "";
      if (clean) b.book_title = clean; else delete b.book_title;
    }
  }
}
// A config dropped onto a batch makes a new batch of it below that batch; dropped onto the tree's empty space, a batch
// not connected yet (the run's root when the tree is empty). A tip that gets its first child hands its shortcut choice
// and book title on to it so the branch keeps both.
function newBatchDialog(configName, parent) {
  if (refuseWhileLocked()) return;
  const field = h("input", { type: "text", value: freeBatchName(configName), "data-id": "new-batch-name" });
  dialog(parent ? `New batch of config ${configName} below ${parent}` : `New batch of config ${configName}`,
    [h("p", {}, h("label", {}, "Batch name ", field)),
      h("p", { class: "muted" }, "The name names the batch's folder files/runs/<run>/<batch>/ and its compiled config " +
        "Config<Batch>.json; a batch named Incubator<Base><n> prepares facts for the batch <Base> below it." +
        (parent || !S.run.batches.length ? "" : " Dropped beside the tree, the batch is not connected yet: drag from a " +
          "batch's port onto it to connect it, until then the run does not compile."))],
  () => {
    const name = field.value.trim(), problem = batchNameProblem(name, null);
    if (problem) { setStatus(problem, "error"); return; }
    const record = { name, config: configName };
    if (parent) {
      const above = batchNamed(parent);
      record.parent = parent;
      if (!childrenOf(parent).length) {
        if (above.shortcut_batches) { record.shortcut_batches = above.shortcut_batches + 1; delete above.shortcut_batches; }
        if (above.book_title) { record.book_title = above.book_title; delete above.book_title; }
      }
    }
    S.run.batches.push(record);
    tidyShortcuts();
    setStatus(parent ? `Batch ${name} (config ${configName}) added below ${parent}` :
      `Batch ${name} (config ${configName}) added${S.run.batches.length > 1 ? ", not connected yet" : " as the run's root"}`, "ok");
    changed();
  }, { label: "Add batch", cls: "primary" });
}
// A drag from a batch's port onto another batch makes the second a child of the first; a batch cannot become its own
// child or a child of a batch below it.
function connect(parent, child) {
  if (refuseWhileLocked()) return;
  if (parent === child) { setStatus(`Batch ${child} cannot be its own parent.`, "error"); return; }
  if (rootPath(parent).includes(child)) {
    setStatus(`Batch ${child} cannot become a child of ${parent}: ${parent} lies below ${child}, so the tree would have a ` +
      "cycle.", "error"); return; }
  const b = batchNamed(child);
  if (b.parent === parent) { setStatus(`Batch ${child} is a child of ${parent} already.`, "ok"); return; }
  b.parent = parent;
  tidyShortcuts();
  setStatus(`Batch ${child} is now a child of ${parent}`, "ok");
  changed();
}
function disconnect(name) {
  if (refuseWhileLocked()) return;
  delete batchNamed(name).parent;
  tidyShortcuts();
  setStatus(`Batch ${name} is not connected any more: connect it again, or remove it, before the run compiles`, "ok");
  changed();
}
// Moves a batch one place among its siblings: the run file's order of siblings is the order they run in.
function moveSibling(name, step) {
  const siblings = siblingsOf(name), other = siblings[siblings.indexOf(name) + step];
  if (!other) return;
  const list = S.run.batches, [record] = list.splice(list.findIndex((b) => b.name === name), 1);
  const at = list.findIndex((b) => b.name === other);
  list.splice(step < 0 ? at : at + 1, 0, record);
  changed();
}
// Removes a batch after a confirmation; its children move to its parent (or become top batches when it had none).
function removeBatchDialog(name) {
  if (refuseWhileLocked()) return;
  const b = batchNamed(name), kids = childrenOf(name);
  dialog(`Remove batch ${name}?`, [h("p", {}, `Its compiled config Config${name}.json is deleted at the next Save; its ` +
    "folder goes at the next full run."), kids.length ? h("p", {}, `Its children ${kids.join(", ")} move to ` +
    (b.parent ? `its parent ${b.parent}.` : "the top of the tree, not connected.")) : null],
  () => {
    for (const kid of kids) { const k = batchNamed(kid); if (parentOf(b)) k.parent = b.parent; else delete k.parent; }
    S.run.batches.splice(S.run.batches.indexOf(b), 1);
    tidyShortcuts();
    changed();
  }, { label: "Remove", cls: "danger" });
}
// Renames a batch; its children and the ticked branch follow. Its old folder goes at the next full run.
function renameBatchDialog(name) {
  if (refuseWhileLocked()) return;
  const b = batchNamed(name);
  const field = h("input", { type: "text", value: name, "data-id": "rename-batch-name" });
  dialog(`Rename batch ${name}`, [h("p", {}, h("label", {}, "Name ", field)),
    h("p", { class: "muted" }, `Its compiled config becomes Config<new name>.json at the next Save; its folder ` +
      `files/runs/${S.runName}/${name}/ goes at the next full run, which builds the batch under its new name.`)],
  () => {
    const next = field.value.trim();
    if (next === name) return;
    const problem = batchNameProblem(next, b);
    if (problem) { setStatus(problem, "error"); return; }
    for (const kid of childrenOf(name)) batchNamed(kid).parent = next;
    b.name = next;
    if (S.branch === name) S.branch = next;
    changed();
  }, { label: "Rename", cls: "primary" });
}

// ---------------------------------------------------------------- dragging with the pointer
// A config card is dragged onto the tree, a batch's port onto another batch, with pointer events (pointerdown, move, up)
// rather than the HTML5 drag-and-drop API, so that the browser drivers drag with real mouse input. A press that does not
// move is a click.
let drag = null, dragMoved = false;
function startDrag(e, kind, source, label) {
  if (e.button !== 0 || locked() || e.target.closest("button, input, label")) return;
  e.preventDefault();
  drag = { kind, source, label, x: e.clientX, y: e.clientY, moved: false, ghost: null, over: null };
  e.currentTarget.setPointerCapture(e.pointerId);
}
// The place a drag would drop on: a batch (its node), the tree's empty space, or nothing.
function dropTarget(x, y) {
  const hit = document.elementFromPoint(x, y);
  const node = hit && hit.closest("[data-node]");
  if (node) return { node: node.dataset.node, el: node };
  const canvas = hit && hit.closest(".tree-canvas");
  return canvas ? { node: null, el: canvas } : null;
}
// Marks the place the drag would drop on at the pointer's position.
function markDropTarget(x, y) {
  const target = dropTarget(x, y);
  const el = target && (drag.kind === "config" || target.node) ? target.el : null;
  if (drag.over !== el) {
    if (drag.over) drag.over.classList.remove("drop-target");
    if (el) el.classList.add("drop-target");
    drag.over = el;
  }
}
// The part of the window the page scrolls in: below the top bar, above the panel of problems and console.
function scrollArea() {
  const panel = document.getElementById("panel");
  return { top: Math.max(0, document.querySelector(".topbar").getBoundingClientRect().bottom),
    bottom: panel.getClientRects().length ? Math.min(innerHeight, panel.getBoundingClientRect().top) : innerHeight };
}
// While the pointer of a drag rests near the top or the bottom of that part, the page scrolls, faster nearer its edge,
// so that a config card reaches a batch far below it (the mouse wheel scrolls during a drag too).
const DRAG_EDGE = 56;
function scrollWhileDragging() {
  if (!drag) return;
  const { top, bottom } = scrollArea(), y = drag.lastY;
  const step = y < top + DRAG_EDGE ? -Math.ceil((top + DRAG_EDGE - y) / 4) :
    y > bottom - DRAG_EDGE ? Math.ceil((y - bottom + DRAG_EDGE) / 4) : 0;
  if (step) { scrollBy(0, step); markDropTarget(drag.lastX, drag.lastY); }
  drag.frame = requestAnimationFrame(scrollWhileDragging);
}
document.addEventListener("pointermove", (e) => {
  if (!drag) return;
  if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 5) return;
  if (!drag.moved) {
    drag.moved = true;
    drag.ghost = h("div", { class: "drag-ghost", "data-id": "drag-ghost" }, drag.label);
    document.body.append(drag.ghost);
    drag.frame = requestAnimationFrame(scrollWhileDragging);
  }
  drag.lastX = e.clientX; drag.lastY = e.clientY;
  drag.ghost.style.left = `${e.clientX + 12}px`; drag.ghost.style.top = `${e.clientY + 10}px`;
  markDropTarget(e.clientX, e.clientY);
});
// Scrolling by the wheel during a drag moves the batches under the resting pointer.
document.addEventListener("scroll", () => { if (drag && drag.moved) markDropTarget(drag.lastX, drag.lastY); });
// A drag the browser cancels (the pointer captured elsewhere) drops nothing.
document.addEventListener("pointercancel", () => {
  if (!drag) return;
  cancelAnimationFrame(drag.frame);
  if (drag.ghost) drag.ghost.remove();
  if (drag.over) drag.over.classList.remove("drop-target");
  drag = null;
});
document.addEventListener("pointerup", (e) => {
  if (!drag) return;
  const d = drag;
  drag = null;
  cancelAnimationFrame(d.frame);
  if (d.ghost) d.ghost.remove();
  if (d.over) d.over.classList.remove("drop-target");
  if (!d.moved) return;
  dragMoved = true;   // the click that follows the release is no click on the dragged card
  setTimeout(() => { dragMoved = false; }, 0);
  const target = dropTarget(e.clientX, e.clientY);
  if (!target) return;
  if (d.kind === "config") newBatchDialog(d.source, target.node);
  else if (target.node) connect(d.source, target.node);
});

// ---------------------------------------------------------------- run page
function runView() {
  return h("div", {},
    headed("h1", `Run ${S.runName}`, { text: ["A run is a tree of batches. Each batch explores one region with its config: " +
      "its MPLs, the shape of the conjectures it generates and the effort of the prover. A batch builds on the batches above " +
      "it in the tree, its root path; where the tree forks, each branch goes on from the batches the branches share. The " +
      "page compiles every change at once and shows what it compiles to; Save writes the run and its batch configs.",
    "Configs are named and may be shared: two batches may use one config, also on one branch."],
    examples: ["The run main has seventeen batches, from IncubatorPeano1 to the branch tips ENT2, HWD3 and FTAD: Peano proves laws " +
      "such as a + b = b + a, Gauss the sum formula 2·(0 + 1 + … + n) = n·(n + 1), FTA1 the fundamental theorem of " +
      "arithmetic from its minimal supplied lemmas, FTA2 the follow-up arithmetic lemmas needed downstream, ENT1 that a·x = b·y + c is solvable exactly when gcd(a, b) divides c, ENT2 laws of powers and special " +
      "primes, HWD1 to HWD3 facts of hardware gates, multi-bit circuits and fast adders, and FTAD proves the fundamental theorem of arithmetic from conjectures it generates itself.",
      "A tree whose common part runs IncubatorPeano1 … Gauss, then forks into the supplied branch FTA1, FTA2 (before ENT1, ENT2 and HWD1 to HWD3) " +
      "and the parallel discovery branch IncubatorFTA1, IncubatorFTA2, FTAD: a full run runs every batch once, the shared root path once for all branches."] }, "run-intro"),
    runCard(),
    runPanel(),
    headed("h2", "Configs", { text: ["Each config holds a batch's settings: open it with a click to change its MPLs, conjecture " +
      "filters, limits and prover. Drag a config onto a batch of the tree below to make a new batch of it there, a child of " +
      "that batch; drag it onto the tree's empty space to make a batch not connected yet.",
      "A config several batches use changes for all of them. Delete… removes a config no batch uses."],
    examples: ["FTA2 and ENT1 of run main: two configs, both on AnchorFTA, FTA2 with its supplied conjectures fta2, ENT1 with ent1."] },
    "run-configs"),
    configsCard(),
    headed("h2", "Tree", { text: ["The run's batches, laid out from the root at the top down to the tips; siblings stand left " +
      "to right in the order they run. A full run runs every batch once, in this order: down each branch, the branches left " +
      "to right. Every batch writes its own outputs into its own folder files/runs/<run>/<batch>/ and reads what the batches " +
      "of its root path wrote from theirs.",
    "Drag from a batch's port (the dot at its bottom) onto another batch to make the second a child of the first. ← → move a " +
      "batch among its siblings, Disconnect removes its parent, ✎ renames it, ✕ removes it (its children move up to its " +
      "parent).",
    "Incubator batches (Incubator<Base><n>) run before the batch <Base> below them and give it ground facts for its " +
      "counterexample filter; every root-to-tip path must keep that order. " +
      "A batch with no incubators before it (such as ENT1) runs on the theorems proved above it.",
    "A tip's Branch box ticks its branch: Run then runs that branch alone, its root path; with no box ticked Run runs the " +
      "whole tree. The ticked branch — or the only branch of a run with one — shows its Shortcut boxes: the batches the " +
      "shortcut runs again, always the tip and, without gaps, the ticked batches above it. Run with Shortcut chosen runs " +
      "only those batches again, each in its own folder, from the folders of the batches above them. A changed batch above " +
      "the first ticked one — its config, its supplied conjectures or an MPL — needs a full run first."],
    examples: ["IncubatorPeano1 and IncubatorPeano2 run before Peano and prove ground facts such as 2 + 3 = 5; with them " +
      "Peano's counterexample filter discards a false conjecture such as a + b = c ⇒ c = a before trying to prove it.",
      "Run main with ENT1 and ENT2 ticked: after a full run, the shortcut proves ENT1 and ENT2 again in minutes, for " +
      "example after a prover change or a new supplied conjecture of ENT2, from the folders the incubators, Peano, Gauss, " +
      "FTA1 and FTA2 left, without running them."] }, "run-tree"),
    treeCard(),
    headed("h2", "MPL folder", { text: ["The run's batches may use the MPLs of its MPL folder: the atomic MPLs, and the definition " +
      "files <Name>.mpl with their interfaces in the folder's interfaces.json. The MPL editor changes them; this page reads the " +
      "folder as saved. A run starts only when every MPL it uses compiles.", "Change… points the run at another folder (Save " +
      "writes it into the run file)."],
    examples: ["Run main uses files/definitions: its definitions, such as fold, interval and prime, plus in, =, in2 and in3.",
      "An MPL with a problem is marked here; Problems below lists the problems of the MPLs the run uses."] }, "run-mpls"),
    mplFolderCard());
}
// The configs of the run, each a card to open with a click or to drag onto the tree (startDrag).
function configsCard() {
  const card = (c, i) => {
    const users = batchesUsing(c.name);
    return h("div", { class: "config-card" + (S.view.kind === "config" && S.view.config === i ? " active" : ""),
      "data-id": `config-card-${c.name}`, "data-config": c.name,
      title: `Click to open config ${c.name}; drag it onto the tree to make a batch of it`,
      onpointerdown: (e) => startDrag(e, "config", c.name, `config ${c.name}`),
      onclick: () => { if (!dragMoved) { S.view = { kind: "config", config: i, tab: "basics" }; S.openSlot = null; render(); } } },
    h("div", { class: "config-card-head" }, h("b", {}, c.name), h("span", { class: "anchor-chip" }, c.anchor || "no anchor")),
    h("div", { class: "muted config-card-facts", "data-id": `config-facts-${c.name}` },
      `${c.mpls.length} MPL${c.mpls.length === 1 ? "" : "s"} · used by ${users.length} batch${users.length === 1 ? "" : "es"}`),
    h("div", { class: "config-card-actions" },
      h("button", { class: "small", "data-id": `config-rename-${c.name}`, title: `Rename config ${c.name}`,
        onclick: (e) => { e.stopPropagation(); renameConfigDialog(i); } }, "Rename…"),
      h("button", { class: "small danger", "data-id": `config-delete-${c.name}`, disabled: users.length > 0,
        title: users.length ? `Used by ${users.join(", ")}: remove those batches first` : `Delete config ${c.name}`,
        onclick: (e) => { e.stopPropagation(); deleteConfigDialog(i); } }, "Delete…")));
  };
  return h("div", { class: "card" },
    S.run.configs.length ? h("div", { class: "config-palette" }, S.run.configs.map(card)) :
      h("p", { class: "muted" }, "No config yet: New config… makes the first."),
    h("p", {}, h("button", { class: "small", "data-id": "new-config", onclick: newConfigDialog }, "New config…")));
}
// The tree's automatic layout: the root at the top, the children of a batch one row below it, siblings left to right in
// the run file's order; a batch without children takes the next column, a parent stands over the middle of its children.
// A batch not connected yet (or in a cycle) is drawn as a tree of its own, right of the root's. Each batch is as tall as
// its content, so the rows are placed once the tree is in the page (layoutTree), GAP pixels apart.
const NODE_W = 212, COL = 236, GAP = 42, PAD = 18;
function treeLayout() {
  const at = new Map(), seen = new Set();
  let column = 0;
  const visit = (name, level) => {
    seen.add(name);
    const xs = [];
    for (const kid of childrenOf(name)) if (!seen.has(kid)) xs.push(visit(kid, level + 1));
    const x = xs.length ? (xs[0] + xs[xs.length - 1]) / 2 : column++;
    at.set(name, { x, level });
    return x;
  };
  for (const name of topBatches()) if (!seen.has(name)) visit(name, 0);
  for (const b of S.run.batches) if (!seen.has(b.name)) visit(b.name, 0);
  return { at, columns: column };
}
function treeCard() {
  const { at, columns } = treeLayout();
  const width = Math.max(columns, 1) * COL + 2 * PAD;
  const branchPath = S.branch ? rootPath(S.branch) : [];
  const tip = shortcutTip(), shortcutPath = tip ? rootPath(tip) : [], replayed = tip ? shortcutCount(tip) : 0;
  const left = (name) => PAD + at.get(name).x * COL + (COL - NODE_W) / 2;
  // An edge's curve is drawn by layoutTree, which knows where its parent ends and its child begins.
  const edges = S.run.batches.filter((b) => parentOf(b) && at.has(b.parent)).map((b) => {
    const svgPath = document.createElementNS("http://www.w3.org/2000/svg", "path");
    svgPath.setAttribute("class", "tree-edge" + (branchPath.includes(b.name) ? " on-branch" : ""));
    svgPath.setAttribute("data-id", `tree-edge-${b.parent}-${b.name}`);
    svgPath.setAttribute("data-parent", b.parent);
    svgPath.setAttribute("data-child", b.name);
    return svgPath;
  });
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "tree-edges"); svg.setAttribute("width", width);
  svg.append(...edges);
  const node = (name) => {
    const b = batchNamed(name), config = configNamed(b.config), isTip = !childrenOf(name).length;
    const siblings = siblingsOf(name), place = siblings.indexOf(name), onPath = shortcutPath.indexOf(name);
    // Ticking a batch lets the shortcut run it and every batch below it on the path; unticking it runs only the batches
    // below it. The tip always runs again.
    const shortcutBox = onPath < 0 ? null : h("label", { class: "check shortcut-box", title: name === tip ?
      "The shortcut always runs the branch's tip again" : `Tick to let the shortcut run ${name} and every batch below it again` },
    h("input", { type: "checkbox", "data-id": `batch-shortcut-${name}`, checked: onPath >= shortcutPath.length - replayed,
      disabled: name === tip, "aria-label": `Shortcut runs ${name} again`,
      onchange: (e) => setShortcutCount(tip, e.target.checked ? shortcutPath.length - onPath : shortcutPath.length - onPath - 1) }),
    " shortcut");
    return h("div", { class: "tree-node" + (branchPath.includes(name) ? " on-branch" : "") + (config ? "" : " broken"),
      "data-node": name, "data-id": `tree-node-${name}`, "data-level": at.get(name).level,
      style: `left:${left(name)}px;width:${NODE_W}px` },
    h("div", { class: "node-head" },
      h("a", { class: "node-name", "data-id": `tree-open-${name}`, title: `Open its config ${b.config}`,
        onclick: () => { const i = S.run.configs.indexOf(config); if (i >= 0) { S.view = { kind: "config", config: i, tab: "basics" };
          S.openSlot = null; render(); } } }, name),
      isTip ? h("label", { class: "check branch-box", title: S.branch === name ? "Untick to run the whole tree again" :
        `Tick to run branch ${name} alone: its root path` },
      h("input", { type: "checkbox", "data-id": `branch-${name}`, checked: S.branch === name,
        "aria-label": `Run branch ${name} alone`, onchange: (e) => setBranch(e.target.checked ? name : null) }), " branch") : null),
    h("div", { class: "node-meta" }, b.config !== name ? h("span", { class: "node-config" }, `config ${b.config}`) : null,
      h("span", { class: "anchor-chip" }, config ? config.anchor : `no config ${b.config}`)),
    h("div", { class: "node-actions" },
      h("button", { class: "icon", "data-id": `tree-left-${name}`, title: "Earlier among its siblings", disabled: place <= 0,
        onclick: () => moveSibling(name, -1) }, "←"),
      h("button", { class: "icon", "data-id": `tree-right-${name}`, title: "Later among its siblings",
        disabled: place < 0 || place >= siblings.length - 1, onclick: () => moveSibling(name, 1) }, "→"),
      h("button", { class: "icon", "data-id": `tree-rename-${name}`, title: `Rename batch ${name}`,
        onclick: () => renameBatchDialog(name) }, "✎"),
      h("button", { class: "small", "data-id": `tree-disconnect-${name}`, title: "Remove its parent: the batch is then not " +
        "connected", disabled: !parentOf(b), onclick: () => disconnect(name) }, "Disconnect"),
      h("button", { class: "icon danger", "data-id": `tree-remove-${name}`, title: `Remove batch ${name}`,
        onclick: () => removeBatchDialog(name) }, "✕"),
      shortcutBox),
    isTip ? h("label", { class: "node-book-title", title: `Proof book title for branch ${name} (defaults to ${name})` },
      "Book", h("input", { type: "text", class: "book-title-input", "data-id": `book-title-${name}`,
        value: b.book_title || "", placeholder: name, "aria-label": `Proof book title for branch ${name}`,
        onchange: (e) => setBookTitle(name, e.target.value) })) : null,
    h("span", { class: "tree-port", "data-id": `tree-port-${name}`, title: `Drag onto another batch to make it a child of ${name}`,
      onpointerdown: (e) => startDrag(e, "port", name, `child of ${name}`) }));
  };
  const canvas = h("div", { class: "tree-canvas", "data-id": "tree-canvas", style: `width:${width}px;height:120px` },
    svg, ...treeOrder().map(node),
    S.run.batches.length ? null : h("p", { class: "tree-empty muted" }, "Drag a config here to make the run's first batch."));
  if (S.run.batches.length) afterRender.push(() => layoutTree(canvas, left));
  return h("div", { class: "card tree-card" },
    h("p", { class: "muted", "data-id": "tree-scope" }, "Run runs ", h("b", {}, runScope()), "."),
    h("div", { class: "tree-scroll" }, canvas));
}
// Places the batches of a tree that is in the page, where their heights are known: each batch as tall as its content,
// the batches of a row (one level of the tree) at the row's top, the next row GAP below the row's tallest batch; each
// edge from its parent's port, the middle of the parent's bottom, to the middle of its child's top; the tree as tall as
// its rows. `left` gives a batch's left edge on the canvas.
function layoutTree(canvas, left) {
  const nodes = new Map([...canvas.querySelectorAll(".tree-node")].map((n) => [n.dataset.node, n]));
  const level = (name) => Number(nodes.get(name).dataset.level), height = (name) => nodes.get(name).offsetHeight;
  const rows = [];
  for (const name of nodes.keys()) rows[level(name)] = Math.max(rows[level(name)] || 0, height(name));
  const tops = [];
  let y = PAD / 2;
  for (let row = 0; row < rows.length; row++) { tops.push(y); y += rows[row] + GAP; }
  const top = (name) => tops[level(name)];
  for (const [name, n] of nodes) n.style.top = `${top(name)}px`;
  for (const edge of canvas.querySelectorAll(".tree-edge")) {
    const { parent, child } = edge.dataset;
    const x1 = left(parent) + NODE_W / 2, y1 = top(parent) + height(parent), x2 = left(child) + NODE_W / 2, y2 = top(child);
    const bend = Math.max(24, (y2 - y1) / 2);
    edge.setAttribute("d", `M ${x1} ${y1} C ${x1} ${y1 + bend}, ${x2} ${y2 - bend}, ${x2} ${y2}`);
  }
  const total = y - GAP + PAD;
  canvas.style.height = `${total}px`;
  canvas.querySelector(".tree-edges").setAttribute("height", total);
}
function mplFolderCard() {
  const usedByBatches = new Set(S.run.batches.map((b) => configNamed(b.config)).filter(Boolean)
    .flatMap((c) => c.mpls.map((u) => u.name)));
  const change = () => {
    const f = folderField("run-folder-path", S.run.mpl_folder, false);
    dialog("Change the run's MPL folder", [f.row, h("p", {}, "The batches keep their MPLs; one the new folder lacks is reported.")],
      () => { S.run.mpl_folder = f.field.value.trim(); changed(); loadFolder(S.run.mpl_folder); }, { label: "Change", cls: "primary" });
  };
  const status = (d) => d.file === null ? "atomic" : !d.ok ? "does not compile" : d.name.startsWith("Anchor") ? "anchor" : "";
  return h("div", { class: "card" },
    h("p", {}, "MPL folder ", h("code", { "data-id": "run-mpl-folder" }, S.run.mpl_folder), " ",
      h("button", { class: "small", "data-id": "run-folder-change", onclick: change }, "Change…"), " ",
      h("button", { class: "small", "data-id": "run-folder-edit", onclick: () => openInEditor(null) }, "Open in the MPL editor")),
    h("table", { class: "grid" },
      h("tr", {}, h("th", {}, "MPL"), h("th", {}, "Used by a batch"), h("th", {}, "")),
      S.lib.definitions.slice().sort((x, y) => (y.file === null) - (x.file === null) || byName(x.name, y.name)).map((d) =>
          h("tr", { class: d.ok ? "" : "bad-row" },
            h("td", { class: "mono" }, d.file === null ? sig(d.name, d.args) :
              h("a", { "data-id": `run-mpl-${d.name}`, onclick: () => openInEditor({ mpl: d.name }) }, sig(d.name, d.args))),
            h("td", {}, usedByBatches.has(d.name) ? "yes" : ""),
            h("td", { class: d.ok ? "muted" : "error-text" }, status(d))))));
}

// ---------------------------------------------------------------- run button
async function startRun() {
  if (!S.run) return;
  const dirty = unsaved(), stale = onlyStale(), shortcut = S.runMode === "shortcut";
  const tags = shortcutTags(), branch = S.branch, scope = runScope();
  const command = ["main.py --run files/runs/", S.runName, "/run.json", branch ? ` --branch ${branch}` : "",
    shortcut ? " --shortcut" : ""];
  const text = shortcut ?
    [stale ? "Its configs are out of date and are compiled first, and the shortcut is checked again against the compiled run. " :
      dirty ? "Its unsaved changes are saved first, and the shortcut is checked again against the saved run. " : "",
      "It runs ", h("b", { "data-id": "run-dialog-scope" }, scope), ": starts ", ...command, ". Each batch runs again in its " +
      "folder files/runs/", S.runName, "/<batch>/, from the folders of the batches above ", tags[0], ", and the run's proof " +
      "books then show every branch that is up to date (a branch built on batches that ran again since is greyed in " +
      "the books' tree). Stop ends it early."] :
    [stale ? "Its configs are out of date and are compiled first. " : dirty ? "Its unsaved changes are saved first. " : "",
      "It runs ", h("b", { "data-id": "run-dialog-scope" }, scope), ": starts ", ...command, ". A ",
      branch ? "branch run" : "full run", " takes minutes and runs every batch once, in its own folder files/runs/",
      S.runName, "/<batch>/; the run's proof books show ", branch ? `branch ${branch} and every other branch still up ` +
      "to date" : "every branch", ", a section per batch. Stop ends it early."];
  dialog(shortcut ? `Run the shortcut of ${S.runName}?` : branch ? `Run branch ${branch} of ${S.runName}?` : `Run ${S.runName}?`,
    h("p", {}, ...text),
  async () => {
    if (unsaved() && !(await save())) return;
    if (S.savedUncompiled) { setStatus("The saved run does not compile, so it cannot run", "error"); return; }
    try { runStatus = await api("POST", "/api/start", { name: S.runName, shortcut, branch });
      S.view = { kind: "run" }; showSaveState(); render(); pollStatus(); } catch (e) { setStatus(e.message, "error"); }
  }, { label: stale ? (shortcut ? "Compile and run the shortcut" : "Compile and run") :
    dirty ? (shortcut ? "Save and run the shortcut" : "Save and run") : (shortcut ? "Run the shortcut" : "Run"), cls: "run" });
}

// ---------------------------------------------------------------- run folders (menu)
async function saveFolderDialog() {
  if (!S.run) return;
  const name = S.runName;
  const f = folderField("save-folder-path", (await api("GET", `/api/variant/suggest?name=${encodeURIComponent(name)}`)).folder, true);
  dialog(`Save run ${name} to a folder`, [f.row, unsaved() ? h("p", {}, "Its unsaved changes are saved first.") : null,
    explainBlock({ text: "Saves everything that belongs to the run into a new folder: the run file, its MPL folder (every definition " +
      "file, interfaces.json and the conjectures files) and the compiled batch configs and supplied conjectures. Only a run that " +
      "compiles is saved, and the folder must be new or empty. Load run from folder… brings it back.",
    examples: ["Run main to Documents/GL run variants/main_20261031_1530: run.json, mpls/fold.mpl …, mpls/interfaces.json, " +
      "mpls/fta.conjectures …, configs/ConfigPeano.json …, configs/ConjecturesFTA1.txt … and the list gl_run_variant.json."] }, "save-folder")],
  async () => {
    if (unsaved() && !(await save())) return;
    const folder = f.field.value.trim();
    try {
      const manifest = await api("POST", "/api/variant/save", { name, folder });
      setStatus(`Saved run ${name} with ${manifest.files.length} files to ${folder}`, "ok");
    } catch (e) { setStatus("Not saved to the folder: " + e.message, "error"); }
  }, { label: "Save to folder", cls: "primary" });
}
function loadFolderDialog() {
  const f = folderField("load-folder-path", "", false);
  dialog("Load a run from a folder", [f.row, explainBlock({ text: "Loads a run saved with Save run to folder…: its run file, " +
    "its MPL folder's files (to the MPL folder the run file names) and its input files return to their places, and the run is " +
    "compiled again. Before anything changes, the page lists what the folder replaces.",
  examples: ["Loading Documents/GL run variants/main_20261031_1530 brings run main back as it was saved at 15:30, say after " +
    "experiments with Peano's filters."] }, "load-folder")],
  async () => {
    const folder = f.field.value.trim();
    let info;
    try { info = await api("GET", `/api/variant/inspect?folder=${encodeURIComponent(folder)}`); }
    catch (e) { setStatus("Not loaded: " + e.message, "error"); return; }
    const role = { run: "run", interfaces: "the MPL folder's", definition: "MPL", input: "file" };
    const changes = info.changes.filter((c) => c.status !== "same");
    const same = info.changes.length - changes.length;
    const list = h("ul", { "data-id": "load-changes" }, changes.map((c) => h("li", {}, c.status === "new" ? "adds " : "replaces ",
      role[c.role], " ", h("code", {}, c.key), c.shared_with && c.shared_with.length ? ` (its folder is also used by run ${c.shared_with.join(", ")})` : "")));
    confirmLeave(() => dialog(`Load run ${info.run}, saved ${info.saved_at.replace("T", " ")}?`, [
      h("p", {}, changes.length ? "Loading changes these files of the project:" : "The project already holds exactly these files."),
      changes.length ? list : null, same ? h("p", { class: "muted" }, `${same} file${same > 1 ? "s are" : " is"} the same already.`) : null],
    async () => {
      try {
        const out = await api("POST", "/api/variant/load", { folder });
        S.lib.runs = out.runs;
        let note = "";
        try { await api("POST", `/api/compile?name=${encodeURIComponent(out.run)}`); }
        catch (e) { note = " — saved as a draft, not compiled: " + e.message; }
        await loadRun(out.run);
        setStatus(`Loaded run ${out.run} from ${folder}${note}`, note ? "error" : "ok");
      } catch (e) { setStatus("Not loaded: " + e.message, "error"); }
    }, { label: "Load", cls: "primary" }));
  }, { label: "Next", cls: "primary" });
}
function stopRun() {
  dialog(`Stop run ${runStatus.run}?`, h("p", {}, "main.py and every process it started end now. The batch in progress stays " +
    "incomplete; the next run computes it again."), async () => {
    try { runStatus = await api("POST", "/api/stop"); showRunState(); render(); pollStatus(); } catch (e) { setStatus(e.message, "error"); }
  }, { label: "Stop the run", cls: "stop" });
}
// The Run and Stop buttons of the top bar and of the run card show the same state. Run reads "▶ Run" in both run modes:
// the drop-down beside it names the mode, and the top bar keeps one row.
function runButtonState() {
  const running = runStatus.state === "running";
  const failing = failingMpls(), machine = machineProblems();
  const shortcut = S.runMode === "shortcut", verdict = shortcut ? shortcutVerdict() : null;
  // The shortcut belongs to a branch and waits for the server's verdict; with unsaved changes Run saves first and the
  // server checks again.
  const noBranch = shortcut && !!S.run && !shortcutTip();
  const blocked = shortcut && (noBranch || !verdict || (!verdict.possible && !unsaved()));
  const what = S.run ? runScope() : "";
  return { running, disabled: running || !S.run || !!S.uncompiled || failing.length > 0 || machine.length > 0 || blocked,
    label: running ? `Running ${runStatus.seconds} s` : "▶ Run",
    title: S.uncompiled ? "The run does not compile yet: fix the error shown on the page" :
      failing.length ? `MPLs the run uses do not compile (${failing.join(", ")}): Problems below shows why` :
      machine.length ? `This computer cannot hold the run's memory limits: ${machine.map((p) => p.message).join("; ")}` :
      noBranch ? "The run has several branches: tick the branch whose shortcut runs" :
      shortcut && !verdict ? "Checking whether the shortcut can run…" :
      blocked ? `The shortcut cannot run: ${verdict.reason}` :
      shortcut ? `Run ${what} (main.py --run … --shortcut)` :
      onlyStale() ? `Compile the out-of-date configs and run ${what} (main.py --run)` :
      unsaved() ? `Save the changes and run ${what} (main.py --run)` : `Run ${what} (main.py --run)` };
}
function showRunState() {
  const state = runButtonState();
  // While a run goes the run mode is hidden: Run cannot start another run then, and Stop takes its room in the top bar.
  for (const select of document.querySelectorAll("#run-mode, [data-id=card-run-mode]")) {
    select.disabled = state.running || !S.run; select.hidden = state.running; }
  for (const button of document.querySelectorAll("#run-button, [data-id=card-run]")) {
    button.disabled = state.disabled; button.title = state.title; button.textContent = state.label; }
  for (const button of document.querySelectorAll("#stop-button, [data-id=card-stop]")) button.hidden = !state.running;
}
// The run's memory limits (run file keys ram_limit_gib and ssd_deload_limit_gib, whole GiB, absent at their default), with
// this computer's RAM and free disk beside them (the check's `machine`). A limit the computer cannot hold is marked and
// listed under Problems; Run cannot start until it fits, Save keeps it.
const MEMORY_LIMITS = [["ram_limit_gib", "RAM limit (GiB)", 16, "run-ram-limit"],
  ["ssd_deload_limit_gib", "SSD deload limit (GiB)", 50, "run-ssd-limit"]];
const MAX_LIMIT_GIB = 65536;   // the prover's largest limit, 2^46 bytes (configurator.model.MAX_LIMIT_GIB)
const machineProblems = () => (S.machine ? S.machine.problems : []);
const gib = (bytes) => `${(bytes / 2 ** 30).toFixed(1)} GiB`;
function limitField([key, label, fallback, id]) {
  const shown = S.run[key] ?? fallback, over = machineProblems().some((p) => p.key === key);
  return h("label", { class: over ? "limit over" : "limit" }, label, " ", h("input", { type: "number", step: 1, min: 1,
    max: MAX_LIMIT_GIB, value: shown, "data-id": id, "aria-label": label, "aria-invalid": over ? "true" : null,
    onchange: (e) => wholeNumber(e, label, shown, (n) => {
      if (n !== undefined && (n < 1 || n > MAX_LIMIT_GIB)) {
        setStatus(`${label}: a whole number from 1 to ${MAX_LIMIT_GIB}, please (found ${n})`, "error");
        e.target.value = shown; return; }
      if (n === undefined || n === fallback) delete S.run[key]; else S.run[key] = n;
      changed();
    }) }));
}
function machineLine() {
  const m = S.machine;
  return h("span", { class: "muted", "data-id": "machine-facts" }, !m ? "Checking this computer…" :
    `This computer: ${gib(m.ram_bytes)} RAM, ${gib(m.free_bytes)} free on the project drive` +
    (m.deload_bytes ? ` (with the ${gib(m.deload_bytes)} of the deload folder, which every batch empties)` : ""));
}
// The run card: the run's note, its memory limits, its files, and Run and Stop beside the top bar's (they stay usable while the run goes).
function runCard() {
  const state = runButtonState();
  const note = explanation("A note for people on what this run is for. It is saved in run.json and goes along when the run " +
    "is saved to a folder, which tells saved variants apart; nothing in the pipeline reads it, so it never changes what a run does.",
  ["Run main unchanged, kept as the reference.", "Gauss with tighter in3 filters, second try."], "run-description");
  const limits = explanation(["GL keeps the run's memory within its RAM limit: what does not fit moves to the SSD (SSD " +
    "deload), which may also start before the limit is reached. Not everything can move: every logic block keeps a fixed part " +
    "in RAM. A run whose RAM " +
    "limit is too small for these stops with an error that names what did not fit; raise the limit then. The SSD deload limit " +
    "caps the space the deload files take; a " +
    "run whose deload would pass it stops with an error instead of filling the disk. Both are whole numbers of GiB (1 GiB = " +
    "2³⁰ bytes) saved in run.json; an empty field returns to the default, 16 GiB of RAM and 50 GiB of SSD. main.py passes " +
    "them to the prover; the batch configs never hold them, so a changed limit keeps the shortcut possible.",
  "The page checks both against this computer: the RAM limit against its physical RAM, the SSD deload limit against the " +
    "free space of the project drive, where the deload folder .deload counts as free, since every batch empties it. A limit " +
    "that does not fit is listed under Problems and keeps Run from starting; Save keeps it, so a run can be prepared for " +
    "another computer. While a run goes, the System load window in the bottom-right corner shows its RAM, CPU and SSD."],
  ["RAM limit 16 on a computer with 32 GiB of RAM leaves the other half to the system and to other programs.",
    "SSD deload limit 50 with 140 GiB free on the project drive: a run whose deload would pass 50 GiB stops before it " +
    "fills the disk."], "run-memory-limits");
  const how = explanation([`Run starts main.py --run files/runs/${S.runName}/run.json, exactly like the Run button of the ` +
    "top bar: unsaved changes are saved first, and main.py refuses configs that " +
    "differ from what the run compiles to. Stop, shown while the run goes, ends it with every process it started. Every run writes " +
    `into its own folder files/runs/${S.runName}/, so runs never overwrite each other.`,
    "Full run (the default) runs every batch of the tree once, each in its own folder files/runs/<run>/<batch>/, and " +
    "finishes every branch: its proof graphs are processed and verified and, where Lean is installed, its Lean export is " +
    "checked; where the OSS CAD Suite is installed, the run's circuits are compiled to hardware and read back; each branch gets its " +
    "own proof book under books/<tip>/ with chapters numbered from 0, inter-book links in the tree on top, and a Proof " +
    "Library landing page at books/index.html. With a " +
    "tip's Branch box ticked on the tree, Run runs that branch alone (main.py --branch <tip>); the books then show it and " +
    "every other branch still up to date, the others greyed in their tree. Shortcut runs only the last batches of the ticked branch — or of the only branch — again, those " +
    "its Shortcut boxes tick, in their own folders, from the folders of the batches above them, and writes the run's proof " +
    "books. The shortcut is not possible — the page says why — until a full run has built the batches above the first " +
    "ticked one from exactly these configs, supplied conjectures and MPLs; the ticked batches are prepared from their " +
    "configs and supplied conjectures as they are now."],
  ["Run main starts main.py --run files/runs/main/run.json; a full run ends with the proof books.",
    "Branch HWD3 ticked: Run starts main.py --run files/runs/main/run.json --branch HWD3 " +
    "and runs IncubatorPeano1 … FTA2 and HWD1 to HWD3, not ENT1, ENT2 or FTAD.", "Shortcut of branch ENT2 with ENT1 and ENT2 ticked " +
    "starts main.py --run files/runs/main/run.json --branch ENT2 --shortcut and proves only ENT1 and ENT2 " +
    "again; it writes the run's books.", "A run that does not compile cannot start: Run stays grey until the error shown on " +
    "the page is fixed."], "run-command");
  return h("div", { class: "card" },
    h("p", { class: "field-head" }, h("label", { for: "run-description-input" }, "Description"), " ", note.button), note.box,
    h("p", {}, h("input", { type: "text", class: "wide", id: "run-description-input", "data-id": "run-description",
      placeholder: "for example: Gauss with tighter in3 filters, second try",
      value: S.run.description || "", onchange: (e) => { S.run.description = e.target.value; changed(); } })),
    h("p", { class: "field-head" }, "Memory limits ", limits.button), limits.box,
    h("p", { class: "memory-limits" }, MEMORY_LIMITS.map(limitField), machineLine()),
    machineProblems().map((p) => h("p", { class: "error-text", "data-id": `limit-problem-${p.key}` },
      `${p.message}: Run cannot start until it fits this computer; Save keeps it.`)),
    h("p", {}, "MPL folder: ", h("code", {}, S.run.mpl_folder),
      "  ·  Compiled configs: ", h("code", { "data-id": "compiled-folder" }, S.folder || S.run.compiled_configs)),
    h("p", { class: "card-run", "data-live": true },
      h("select", { "data-id": "card-run-mode", "aria-label": "Run mode", title: "Full run (the whole tree, or the " +
        "ticked branch) or the shortcut (the last batches of a branch, ticked on the tree)", disabled: state.running,
        hidden: state.running, onchange: (e) => setRunMode(e.target.value) },
        runModeOptions()),
      " ", h("button", { class: "run", "data-id": "card-run", disabled: state.disabled, title: state.title, onclick: startRun }, state.label),
      " ", h("button", { class: "stop", "data-id": "card-stop", hidden: !state.running, onclick: stopRun }, "■ Stop"),
      " ", how.button), how.box,
    h("p", { class: "muted", "data-id": "run-scope" }, "Run runs ", h("b", {}, runScope()), "."),
    S.runMode === "shortcut" ? shortcutLine() : null);
}
// What the shortcut would replay, from which saved state — or why it cannot run.
function shortcutLine() {
  const verdict = shortcutVerdict(), tags = shortcutTags();
  if (!shortcutTip()) return h("div", { class: "error-box", "data-id": "shortcut-state" }, h("b", {}, "Shortcut not possible: "),
    "the run has several branches; tick the Branch box of the branch whose shortcut runs.");
  if (!verdict) return h("p", { class: "muted", "data-id": "shortcut-state" }, "Checking whether the shortcut can run…");
  const note = unsaved() ? " Unsaved changes are saved first; the shortcut is then checked again against the saved run." : "";
  if (!verdict.possible) return h("div", { class: "error-box", "data-id": "shortcut-state" },
    h("b", {}, "Shortcut not possible: "), verdict.reason, ".", note);
  return h("p", { "data-id": "shortcut-state" }, "Runs ", h("b", {}, tags.join(", ")), " again",
    verdict.built_at ? [" from the folders the batches above them left (built ", verdict.built_at, ")"] : " from the start",
    ", and writes the run's proof books.", note);
}
// While this run is in progress the page is read-only, except the parts marked data-live (the card's run controls).
function makeInert(el) {
  if (el.matches("[data-live]")) return;
  if (!el.querySelector("[data-live]")) { el.inert = true; return; }
  for (const child of el.children) makeInert(child);
}
let runStatus = { state: "idle", books: [] };
// The run's state is asked every second while it runs, every 6 s otherwise; Run and Stop ask at once.
let pollTimer = null;
async function pollStatus() {
  clearTimeout(pollTimer);
  const before = runStatus.state, booksBefore = JSON.stringify(runStatus.books || []);
  try { runStatus = await api("GET", `/api/status${S.runName ? "?name=" + encodeURIComponent(S.runName) : ""}`); }
  catch (e) {
    // A server that stopped answers nothing (a network TypeError); a server that answers with an error says why.
    if (!(e instanceof TypeError)) setStatus("Run status: " + e.message, "error");
  }
  Panel.update(runStatus);
  renderSystemLoad();
  showRunState();
  if (before !== runStatus.state && (before === "running" || runStatus.state === "running")) renderSoon();
  // A run that ended may have built the batches the shortcut starts from again; books that appeared or went tell of a
  // run outside the GUI.
  const booksChanged = JSON.stringify(runStatus.books || []) !== booksBefore;
  if (S.runMode === "shortcut" && ((before === "running" && runStatus.state !== "running") || booksChanged)) refreshShortcut();
  // A run that ended changed the free disk space and emptied its deload folder: the page checks this computer again.
  if (before === "running" && runStatus.state !== "running") scheduleCheck();
  // A run that has just finished invites to its proofs: the report pops up once.
  if (before === "running" && runStatus.state === "finished") reportDialog();
  // The run page follows a running run, and proof books that appear (a run finished outside the GUI) or go away.
  if (S.view.kind === "run" && (runStatus.state !== "idle" || booksChanged)) renderMainSafely();
  pollTimer = setTimeout(pollStatus, runStatus.state === "running" ? 1000 : 6000);
}

// ---------------------------------------------------------------- System load
// The System load of the run started from the GUI (the status's system_load, from the memory status file the prover
// replaces about once a second): a corner window of one line, shown from the run's first sample until the next run
// starts, and a popup with the details. A click on the corner window opens the popup; the popup also opens by itself
// once per run when SSD deload starts, unless "Do not show again" is ticked; closing it shrinks it into the corner
// window. The choice and the run whose deload popup has opened are kept in browser storage (gl-system-load), read anew
// at every use, so that every open page follows the last choice and only one page opens the popup by itself; a private
// window may refuse the storage: the page then keeps them until it closes.
const LOAD_KEY = "gl-system-load";
let loadMemory = { quiet: false, shown: null };   // this page's copy; the browser's storage wins when it has one
function loadState() {
  try { loadMemory = Object.assign({ quiet: false, shown: null }, loadMemory, JSON.parse(localStorage.getItem(LOAD_KEY) || "{}")); }
  catch (e) { /* private window: this page's copy */ }
  return loadMemory;
}
function rememberLoad(change) {
  loadMemory = Object.assign(loadState(), change);
  try { localStorage.setItem(LOAD_KEY, JSON.stringify(loadMemory)); } catch (e) { /* private window */ }
}
const Load = { corner: null, popup: null, run: null, notice: null, table: null, quiet: null, closing: false };
const percentOf = (part, whole) => Math.round(100 * part / whole);
const limitGib = (bytes) => bytes % 2 ** 30 === 0 ? `${bytes / 2 ** 30} GiB` : gib(bytes);
// What the shown values belong to once they stop being live: a batch that has finished while the run goes on (the next
// batch's first sample comes about a second after it starts), or the run's end.
function loadPhase(l) {
  if (runStatus.state === "running") return l.final ? "between batches" : null;
  return runStatus.state === "stopped" ? "run stopped" : "run ended";
}
// The corner window's line: GL's RAM against its limit, GL's CPU with the machine's beside it, the run's files on the
// SSD, and what the values belong to when they are no longer live.
function loadLine(l) {
  return [`RAM ${percentOf(l.ram_used_bytes, l.ram_limit_bytes)}%`,
    `CPU ${Math.round(l.cpu_gl_percent)}% (machine ${Math.round(l.cpu_machine_percent)}%)`,
    `SSD ${gib(l.ssd_used_bytes)}`, loadPhase(l)].filter(Boolean).join(" · ");
}
// The popup's details, one [name, value] row each.
function loadRows(l) {
  return [["RAM used by GL", `${gib(l.ram_used_bytes)}, ${percentOf(l.ram_used_bytes, l.ram_limit_bytes)}% of the ` +
      `${limitGib(l.ram_limit_bytes)} RAM limit`],
    ["CPU", `${Math.round(l.cpu_gl_percent)}% (machine ${Math.round(l.cpu_machine_percent)}%) of all ${l.logical_cpus} ` +
      "logical processors"],
    ["SSD deload", l.deload_started ? `${gib(l.ssd_used_bytes)}, ${percentOf(l.ssd_used_bytes, l.ssd_limit_bytes)}% of the ` +
      `${limitGib(l.ssd_limit_bytes)} SSD deload limit; at most ${gib(l.ssd_peak_bytes)} in this run` :
      `not started; ${gib(l.ssd_used_bytes)} of files on the SSD (limit ${limitGib(l.ssd_limit_bytes)})`],
    ["Batch", l.final ? `${l.batch}, finished` : l.batch]];
}
function initSystemLoad() {
  Load.corner = document.getElementById("system-load");
  Load.popup = document.getElementById("system-load-popup");
  Load.run = h("p", { class: "muted", "data-id": "system-load-run" });
  Load.notice = h("p", { class: "load-notice", "data-id": "system-load-deload", hidden: true }, "SSD deload started: to stay " +
    "within the RAM limit, GL keeps part of the run's state on the SSD until it needs it again. The run goes on; it stops " +
    "only when the deload would pass the SSD deload limit.");
  Load.table = h("table", { class: "grid load-table", "data-id": "system-load-table" });
  Load.quiet = h("input", { type: "checkbox", "data-id": "system-load-quiet", checked: loadState().quiet,
    onchange: (e) => rememberLoad({ quiet: e.target.checked }) });
  Load.popup.replaceChildren(h("h3", { id: "system-load-title" }, "System load"), Load.run, Load.notice, Load.table,
    h("p", { class: "load-actions" },
      h("label", { class: "check", title: "This popup no longer opens by itself when SSD deload starts; the System load " +
        "window in the corner still opens it" }, Load.quiet, " Do not show again"),
      h("span", { class: "spacer" }),
      h("button", { type: "button", class: "primary", "data-id": "system-load-close", onclick: closeLoadPopup }, "Close")));
  Load.popup.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.preventDefault(); closeLoadPopup(); } });
  Load.corner.onclick = () => { if (Load.popup.open) closeLoadPopup(); else openLoadPopup(true); };
}
function fillLoadPopup(l) {
  const ended = runStatus.state === "stopped" ? "stopped" : runStatus.exit_code === 0 ? "finished" :
    runStatus.memory_failure ? `stopped: ${runStatus.memory_failure} (exit code ${runStatus.exit_code})` :
    `ended with exit code ${runStatus.exit_code}`;
  Load.run.textContent = `${runOf(runStatus)}: ` + (runStatus.state === "running" ? "running" : ended);
  Load.notice.hidden = !l.deload_started;
  Load.table.replaceChildren(...loadRows(l).map(([name, value]) => h("tr", {}, h("th", {}, name), h("td", {}, value))));
  Load.quiet.checked = loadState().quiet;
}
// The corner window sits above the panel of the view it is over: the run page's own (--panel-height) or, while the
// MPL editor's view shows, the editor's panel, whose page reports its height the same way (common.js, Panel.layout);
// an editor page still loading has reported none yet, and the run page's applies.
function placeLoadCorner() {
  const height = editorShown() ? editorFrame.contentDocument.documentElement.style.getPropertyValue("--panel-height") : "";
  Load.corner.style.bottom = height ? `calc(${height} + 0.75rem)` : "";
}
// Called with every run status.
function renderSystemLoad() {
  placeLoadCorner();
  const l = runStatus.system_load;
  // While the window shows, the page scrolls far enough to bring its last lines above it (app.css, system-load-shown).
  document.body.classList.toggle("system-load-shown", !!l);
  if (!l) {
    Load.corner.hidden = true; Load.corner.classList.remove("behind");
    if (Load.popup.open) { Load.closing = false; Load.popup.close(); }
    return;
  }
  Load.corner.hidden = false;
  Load.corner.classList.toggle("deload", l.deload_started);
  Load.corner.replaceChildren(h("b", {}, "System load"), " ", loadLine(l));
  Load.corner.title = `System load of run ${runStatus.run}: click for the details`;
  const remembered = loadState();
  if (l.deload_started && remembered.shown !== runStatus.log) {   // this run's deload has started: its popup, once
    rememberLoad({ shown: runStatus.log });
    if (!remembered.quiet && !Load.popup.open) openLoadPopup(false);
  }
  if (Load.popup.open) fillLoadPopup(l);
}
const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
// The transform that lays the popup over the corner window: where its opening starts and its closing ends.
function cornerTransform() {
  const p = Load.popup.getBoundingClientRect(), c = Load.corner.getBoundingClientRect();
  return `translate(${c.left - p.left}px, ${c.top - p.top}px) scale(${c.width / p.width}, ${c.height / p.height})`;
}
// Opens the popup out of the corner window. Opened by a click it takes the keyboard focus; opened by itself it leaves the
// focus where the user works: dialog.show() would move it into the popup, the open attribute alone does not.
function openLoadPopup(byClick) {
  Load.closing = false;
  fillLoadPopup(runStatus.system_load);
  if (byClick) Load.popup.show(); else Load.popup.setAttribute("open", "");
  Load.corner.classList.add("behind");
  if (!reducedMotion()) Load.popup.animate([{ transform: cornerTransform(), opacity: 0.3 }, { transform: "none", opacity: 1 }],
    { duration: 260, easing: "ease-out" });
  if (byClick) Load.popup.querySelector("[data-id=system-load-close]").focus();
}
// Shrinks the popup into the corner window; the window then shows the line again.
function closeLoadPopup() {
  if (!Load.popup.open || Load.closing) return;
  const focused = Load.popup.contains(document.activeElement);
  const done = () => {
    Load.closing = false; Load.popup.close(); Load.corner.classList.remove("behind");
    if (focused) Load.corner.focus();
  };
  if (reducedMotion()) { done(); return; }
  Load.closing = true;
  const shrink = Load.popup.animate([{ transform: "none", opacity: 1 }, { transform: cornerTransform(), opacity: 0.3 }],
    { duration: 280, easing: "ease-in", fill: "forwards" });
  shrink.onfinish = () => { done(); shrink.cancel(); };
}
function runPanel() {
  const books = Array.isArray(runStatus.books) ? runStatus.books : [];
  const ours = runStatus.run === S.runName;
  if (runStatus.state === "idle" || !ours) return books.some((b) => b.main || b.incubator) ?
    h("div", { class: "card run-panel" }, h("h3", {}, `Proofs of run ${S.runName}`), bookButtons(books, S.runName)) : null;
  const what = runKind(runStatus);
  const title = runStatus.state === "running" ? `${what} running` : runStatus.state === "stopped" ? `${what} stopped` :
    runStatus.exit_code === 0 ? `${what} finished` : `${what} ended with exit code ${runStatus.exit_code}`;
  return h("div", { class: "card run-panel" }, h("h3", {}, title, h("span", { class: "muted" }, `  ${runStatus.seconds} s`)),
    runStatus.state === "running" ? null : runStatus.state === "finished" && runStatus.exit_code === 0 ?
      bookButtons(books, S.runName) : endedBookLinks(runStatus),
    runStatus.report ? reportTable(runStatus.report, what) : null,
    h("p", { class: "muted" }, "Log ", h("code", {}, runStatus.log), " — shown in the Console below ",
      h("button", { class: "small", "data-id": "show-console", onclick: () => Panel.show("console") }, "Console")));
}
// What a started run is, in words, from its status: the full run of the whole tree, a branch run (main.py --branch) or a
// branch's shortcut; a shortcut started without a ticked branch is that of the run's only branch.
const runKind = (st) => st.shortcut ? (st.branch ? `Shortcut of branch ${st.branch}` : "Shortcut") :
  st.branch ? `Branch run ${st.branch}` : "Full run";
// The started run with its run's name: "Run main", "Branch HWD1 of run main", "The shortcut of run main".
const runOf = (st) => st.shortcut ? `The shortcut of run ${st.run}` : st.branch ? `Branch ${st.branch} of run ${st.run}` :
  `Run ${st.run}`;
const seconds = (s) => s === null || s === undefined ? "\u2014" : s.toFixed(1);
// The per-branch books of a run: Proof Library plus each branch's main and optional incubator book, opened by its human title under
// files/runs/<run>/books/<tip>/.
function bookButtons(books, run) {
  const present = (Array.isArray(books) ? books : []).filter((b) => b.main || b.incubator);
  if (!present.length) return null;
  const single = present.length === 1;
  const libraryButton = present.length > 1 ? [h("a", { class: "button",
    href: `/proofs/${encodeURIComponent(run)}/index.html`, target: "_blank", rel: "noopener",
    "data-id": "open-library" }, "Open proof library"), " "] : [];
  return h("p", { class: "book-links" }, ...libraryButton, ...present.flatMap((b) => {
    const items = [];
    if (b.main) items.push(h("a", { class: "button run",
      href: `/proofs/${encodeURIComponent(run)}/${encodeURIComponent(b.tip)}/index.html`, target: "_blank", rel: "noopener",
      "data-id": `open-book-${b.tip}` }, single && !b.incubator ? `Open ${b.title}` : b.title), " ");
    if (b.incubator) items.push(h("a", { class: "button",
      href: `/proofs/${encodeURIComponent(run)}/${encodeURIComponent(b.tip)}/incubator/index.html`, target: "_blank",
      rel: "noopener", "data-id": `open-incubator-book-${b.tip}` }, `${b.title} (incubator)`), " ");
    return items;
  }));
}
// The report of a run that ended, `kind` naming the run (runKind).
function reportTable(r, kind) {
  const sum = (k) => r.batches.reduce((a, b) => a + (b[k] || 0), 0);
  const cells = (b) => [h("td", { class: "num" }, b.theorems ?? "\u2014"), h("td", { class: "num" }, seconds(b.conjecturer)),
    h("td", { class: "num" }, seconds(b.ce_filter)), h("td", { class: "num" }, seconds(b.prover)), h("td", { class: "num" }, seconds(b.total))];
  return h("div", { class: "report" },
    h("table", { class: "grid" },
      h("tr", {}, h("th", {}, "Batch"), h("th", { class: "num" }, "Theorems"), h("th", { class: "num" }, "Conjecturer s"),
        h("th", { class: "num" }, "CE filter s"), h("th", { class: "num" }, "Prover s"), h("th", { class: "num" }, "Batch s")),
      r.batches.map((b) => h("tr", {}, h("td", {}, b.tag), cells(b))),
      h("tr", { class: "total" }, h("td", {}, "All batches"), cells({ theorems: sum("theorems"), conjecturer: sum("conjecturer"),
        ce_filter: sum("ce_filter"), prover: sum("prover"), total: sum("total") }))),
    h("p", { class: "muted" }, `${kind}: `, h("b", {}, `${seconds(r.overall)} s`),
      r.lean ? " (with proof processing, HTML, verifier and Lean)  \u00b7  Verifier: " :
        " (with proof processing, HTML and verifier; no Lean)  \u00b7  Verifier: ",
      r.verifier ? h("b", {}, `${r.verifier.checks.toLocaleString("en")} checks, ${r.verifier.failures} failures`) : "\u2014",
      "  \u00b7  Lean kernel check: ", h("b", {}, r.lean || "not run"),
      r.hardware ? ["  \u00b7  Hardware round trip: ", h("b", {}, r.hardware === "not run" ?
        "not run (no OSS CAD Suite)" : `${r.hardware.passed} of ${r.hardware.circuits} circuits`)] : null));
}
// The books of a started run that did not finish well (it failed or was stopped): never its main action, and each named
// for the run that wrote it. A book the run wrote before it ended (the verifier reported failures: main.py exits with
// 1 once every output is written) is this run's; any other is an earlier run's and says so. Null without a book.
function endedBookLinks(st) {
  const present = (Array.isArray(st.run_books) ? st.run_books : []).filter((b) => b.main || b.incubator);
  if (!present.length) return null;
  return h("p", { class: "book-links" }, ...present.flatMap((b) => {
    const written = (st.run_books_written && st.run_books_written[b.tip]) || {};
    const items = [];
    if (b.main) items.push(h("a", { class: "button",
      href: `/proofs/${encodeURIComponent(st.run)}/${encodeURIComponent(b.tip)}/index.html`, target: "_blank",
      rel: "noopener", "data-id": `open-book-${b.tip}` }, written.main ?
      `Proof book (${b.title}) of this run, written before it ended` :
      `Proof book (${b.title}) of an earlier run (not from this run)`), " ");
    if (b.incubator) items.push(h("a", { class: "button",
      href: `/proofs/${encodeURIComponent(st.run)}/${encodeURIComponent(b.tip)}/incubator/index.html`, target: "_blank",
      rel: "noopener", "data-id": `open-incubator-book-${b.tip}` }, written.incubator ?
      `Incubator book (${b.title}) of this run, written before it ended` :
      `Incubator book (${b.title}) of an earlier run (not from this run)`), " ");
    return items;
  }));
}
// The last lines of the log the failure report shows; the Console shows the whole log.
const FAILURE_LINES = 12;
// The report that pops up once when a run finishes. Every kind of run writes the run's own two books anew: a full run
// with every branch, a branch run and the shortcut with every branch whose batches are up to date. A run that ended with
// an error reports the failure instead: its last log lines, with the whole log in the Console as the main action, and
// the batches it reached; a proof book only as a secondary action (endedBookLinks).
function reportDialog() {
  const d = document.getElementById("dialog");
  const ok = runStatus.exit_code === 0;
  const books = runStatus.shortcut ? ": the shortcut wrote the run's books anew, with every branch that is up to date" :
    runStatus.branch ? `: the run's books show branch ${runStatus.branch} and every other branch still up to date` : "";
  const report = runStatus.report ? reportTable(runStatus.report, runKind(runStatus)) : null;
  const close = h("button", { value: "close", "data-id": "dialog-close" }, "Close");
  d.replaceChildren(ok ? h("form", { method: "dialog", class: "report-dialog" },
    h("h3", {}, `${runOf(runStatus)} is done \u2014 the proofs are ready`),
    h("p", { class: "lead", "data-id": "report-lead" },
      `Open the proof book to read every theorem with its proof, step by step${books}.`),
    bookButtons(runStatus.run_books, runStatus.run), report, h("p", {}, close)) :
    h("form", { method: "dialog", class: "report-dialog" },
      h("h3", {}, `${runOf(runStatus)} failed: exit code ${runStatus.exit_code}` +
        (runStatus.memory_failure ? `, ${runStatus.memory_failure}` : "")),
      h("p", { class: "lead", "data-id": "report-lead" }, "Its last lines show where it stopped; the whole log is ",
        h("code", {}, runStatus.log), "."),
      h("pre", { class: "report-tail", "data-id": "report-tail" }, runStatus.tail.slice(-FAILURE_LINES).map((line) =>
        [ERROR_LINE.test(line) ? h("span", { class: "fail" }, line) : line, "\n"])),
      h("p", { class: "report-actions" }, h("button", { type: "button", class: "primary", autofocus: true,
        "data-id": "report-show-log", onclick: () => { d.close(); Panel.show("console"); } }, "Show the whole log"), close),
      endedBookLinks(runStatus), report));
  d.onclose = null;
  d.showModal();
}

// ---------------------------------------------------------------- interfaces page
// The interfaces of the run's MPL folder, read-only: the MPL editor changes them, next to each MPL's definition.
function interfacesView() {
  const doc = S.interfaces;
  const names = doc.interfaces.map((i) => i.name);
  const selected = names.includes(S.selectedMpl) ? S.selectedMpl : names[0];
  const iface = doc.interfaces.find((i) => i.name === selected);
  return h("div", {},
    headed("h1", "Interfaces", { text: ["An interface says how an MPL's slots behave: the type of value in each slot, whether the " +
      "conjecture generator may join atoms through it (combinable), which slots are inputs and outputs, which output is " +
      "uniquely determined by the other slots, and on which slots GL never inducts. The slot names come from the first line of " +
      "the MPL file.", "The interfaces belong " +
      "to the MPL folder (its interfaces.json), so every run on the folder shares them; the MPL editor changes them."],
    examples: ["The first line of interval.mpl is (interval[N,+,n,m,M]) :=, so interval has the slots N, +, n, m and M; " +
      "M = [n, m] is the set of the numbers from n to m."] }, "interfaces-intro"),
    h("p", {}, "MPL folder ", h("code", {}, S.run.mpl_folder), " ", h("span", { class: "pill" }, "read-only here")),
    h("div", { class: "iface-layout" },
      h("div", { class: "card" }, names.map((n) => h("div", {}, h("a", { "data-id": `iface-${n}`, style: n === selected ? "font-weight:700" : "",
        onclick: () => { S.selectedMpl = n; render(); } }, n)))),
      iface ? h("div", {}, interfaceEditor(iface, S.lib.value_types, doc.interfaces, null, iface.atomic ? null : h("p", {},
        h("button", { class: "small", "data-id": "iface-edit", onclick: () => openInEditor({ mpl: iface.name }) },
          "Edit in the MPL editor"))),
        iface.atomic ? null : notationEditor(iface, doc.interfaces, null,
          S.mplCheck && S.mplCheck.mpls[iface.name] ? S.mplCheck.mpls[iface.name].common : null, false))
        : h("p", {}, "No MPL in this folder.")));
}

// ---------------------------------------------------------------- config page
const TABS = [["basics", "Basics"], ["mpls", "MPLs"], ["filters", "Conjecture filters"], ["limits", "Definition-set limits"], ["prover", "Prover"]];
function configView() {
  const b = configOf();
  if (!b) { S.view = { kind: "run" }; return runView(); }
  const tab = S.view.tab || "basics";
  const intro = tab === "basics" ? null : tabIntro(b, tab);
  const users = batchesUsing(b.name);
  return h("div", {},
    h("h1", {}, `Config ${b.name}`, h("span", { class: "muted" }, `  ${S.view.config + 1} of ${S.run.configs.length}`)),
    h("p", { class: users.length > 1 ? "lock-box config-users" : "muted config-users", "data-id": "config-users" },
      users.length > 1 ? `Used by the batches ${users.join(", ")}: a change here applies to all of them.` :
        users.length ? `Used by batch ${users[0]}.` :
          "No batch uses this config yet: drag its card onto the tree on the run page to make a batch of it."),
    h("div", { class: "tabs" }, TABS.map(([k, l]) => h("a", { class: k === tab ? "active" : "", "data-id": `tab-${k}`,
      onclick: () => { S.view = Object.assign({}, S.view, { tab: k }); S.openSlot = null; render(); } }, l)),
      intro ? h("span", { class: "tab-explain" }, intro.button) : null),
    intro ? intro.box : null,
    tab === "basics" ? basicsTab(b) : tab === "mpls" ? mplsTab(b) : tab === "filters" ? filtersTab(b) :
      tab === "limits" ? paramsTab(b, "conjecturer", S.lib.catalog.conjecturer) : paramsTab(b, "prover", S.lib.catalog.prover));
}
// A batch tab's explanation, behind the button at the end of the tab bar; its examples use the notation shown last.
function tabIntro(b, tab) {
  const entry = tab === "mpls" ? MPLS_INTRO : tab === "filters" ? (b.generate_conjectures === false ?
    { text: [], examples: S.lib.filter_help.no_generation.examples } : FILTERS_INTRO) : tab === "limits" ? LIMITS_INTRO : PROVER_INTRO;
  return explanation(entry.text, entry.examples, `tab:${tab}`, [entry.extra ? entry.extra() : null, notationLine()]);
}
// One setting: its name, its control and its Explanation button; the unfold spans the row below.
function settingRow(cls, name, control, entry, key) {
  const e = explanation(entry.text, entry.examples, key, entry.extra);
  return h("div", { class: "param " + cls }, h("div", {}, name), h("div", { class: "control" }, control),
    h("div", { class: "help" }, e.button), e.box);
}
function textSetting(b, field, label, placeholder, help, examples) {
  return settingRow(field in b ? "explicit" : "default", h("span", { class: "name" }, label),
    h("input", { type: "text", class: "mono", size: 42, value: b[field] || "", placeholder, "data-id": `batch-${field}`, "aria-label": label,
      onchange: (e) => { if (e.target.value) b[field] = e.target.value; else delete b[field]; changed(); } }),
    { text: help, examples }, `basics:${field}`);
}
// A batch's supplied conjectures: none, or a conjectures file <name>.conjectures of the run's MPL folder, by its name; a
// name the folder does not hold (renamed or deleted in the MPL editor) stays chosen, marked, until another is chosen.
function conjecturesSetting(b) {
  const files = Object.keys(S.mplCheck.conjectures).sort(byName), current = b.supplied_conjectures;
  const missing = !!current && !files.includes(current);
  const select = h("select", { "data-id": "batch-supplied_conjectures", "aria-label": "Supplied conjectures", onchange: (e) => {
      if (e.target.value) b.supplied_conjectures = e.target.value; else delete b.supplied_conjectures; changed(); } },
    h("option", { value: "", selected: !current }, "none"),
    ...(missing ? [h("option", { value: current, selected: true }, `${current} (not in the MPL folder)`)] : []),
    ...files.map((n) => h("option", { value: n, selected: n === current }, n)));
  const edit = current && !missing ? h("button", { type: "button", class: "small", "data-id": "batch-supplied-edit",
    title: `Open ${current}.conjectures in the MPL editor`, onclick: () => openInEditor({ mpl: `${current}.conjectures` }) }, "Edit") : null;
  return settingRow("supplied_conjectures" in b ? "explicit" : "default", h("span", { class: "name" }, "Supplied conjectures"),
    h("span", {}, select, " ", edit),
    { text: "Conjectures each batch of this config is given besides the generated ones, or its only goals when generation is " +
      "off: a conjectures file of the run's MPL folder, written with named variables and edited in the MPL editor (Edit opens " +
      "it). The compile numbers their variables and writes them next to the batch configs, as Conjectures<Batch>.txt for each " +
      "batch of the config.",
    examples: ["FTA1 proves fta, the supplied steps of the Fundamental Theorem of Arithmetic, and generates none; " +
      "FTA2 proves fta2, the follow-up lemmas needed by ENT1, ENT2 and HWD1 to HWD3."] }, "basics:supplied_conjectures");
}
function basicsTab(b) {
  const rename = (e) => { if (e.target.value.trim() !== b.name) renameConfig(b, e.target.value.trim()); };
  return h("div", {},
    h("div", { class: "card" },
      settingRow("", h("span", { class: "name" }, "Name"),
        h("input", { type: "text", value: b.name, "data-id": "config-name", "aria-label": "Name", onchange: rename }),
        { text: "The config's name, which its batches name. Each batch of the config compiles to Config<Batch>.json under " +
          "the batch's own name, and results are reported under the batch.",
          examples: ["Config Gauss, used by batch Gauss: run main writes files/runs/main/configs/ConfigGauss.json, any other " +
            "run files/runs/<run>/configs/ConfigGauss.json."] }, "basics:name"),
      settingRow("", h("span", { class: "name" }, "Anchor"),
        h("select", { "data-id": "batch-anchor", "aria-label": "Anchor", onchange: (e) => {
          b.anchor = e.target.value; if (!usage(b, b.anchor)) b.mpls.push({ name: b.anchor, count: 0 });
          addUses(b, b.anchor);
          dropAnchorValues(b); changed(); } },
          anchorsOfRun().map((a) => h("option", { value: a, selected: a === b.anchor }, a))),
        { text: "Every generated conjecture starts with the anchor: the objects it fixes (N, 0, 1, s, +, *) are the values slot rules name.",
          examples: ["AnchorPeano[N,i0,s,+,*,i1]: Peano's conjectures speak about N, 0, the successor s, +, · and 1, " +
            "and a slot rule can say “never 0”."] }, "basics:anchor"),
      settingRow("", h("span", { class: "name" }, "Generate conjectures"),
        h("input", { type: "checkbox", checked: b.generate_conjectures !== false, "data-id": "batch-generate", "aria-label": "Generate conjectures",
          onchange: (e) => { if (e.target.checked) delete b.generate_conjectures; else b.generate_conjectures = false; changed(); } }),
        { text: "Off: the batch proves only its supplied conjectures.",
          examples: ["Peano: on, it generates its conjectures. FTA2: off, it proves only the rows of its supplied file."] },
        "basics:generate"),
      conjecturesSetting(b),
      textSetting(b, "theorems_folder", "Theorems folder", "theorems",
        "Where each batch of this config reads and writes its conjecture and theorem lists, inside its own folder " +
        "files/runs/<run>/<batch>/. Before the batch runs, the run writes there the theorems the batches above it in the " +
        "tree with the same theorems folder proved, and the theorems they were given; afterwards the folder keeps only " +
        "the batch's own lists. Incubators use incubator/theorems.",
        ["Peano and Gauss both name theorems, so Gauss builds on the laws Peano proved, such as a + b = b + a: they " +
          "are composed into files/runs/main/Gauss/theorems before Gauss runs."]),
      textSetting(b, "raw_proof_graph_folder", "Raw proof graph folder", "raw_proof_graph",
        "Where each batch of this config writes its proof chapters, inside its own folder; it starts empty, so the batch's " +
        "chapters are numbered from 0. The proof book joins the chapters of every batch of a branch with the same folder. " +
        "Incubators use incubator/raw_proof_graph.",
        ["Peano writes its chapters to files/runs/main/Peano/raw_proof_graph; the proof book is built from them and the " +
          "other main batches' after the run."])));
}

// MPLs tab: which run MPLs the batch uses, in its order, with usage and combinable deviations
// Usage columns: field, label, default, explanation, example. Sizes count atoms: premises and conclusion, not the anchor.
const USAGE = [["count", "Max per conjecture", 0, "How many atoms of this MPL one generated conjecture may hold. 0 removes the " +
  "MPL from generation; supplied conjectures and proofs still use it. The atoms of a closure law, one property stated of " +
  "each term of one operation atom (a | b, b + c = d, a | d ⇒ a | c), count once.",
  "= at 2 (Peano): a + b = c, b = c ⇒ 0 = a is kept; with 1 it is rejected (two equations)."],
  ["max_size_building", "Max atoms, building", 0, "The longest chain this MPL may be part of while conjectures are built; " +
    "0 means no limit.",
  "in2 at 4 (Peano): a + b = c, s(b) = d, s(e) = a ⇒ d + e = c has four atoms and is kept; no chain with s(x) = y grows to five."],
  ["max_size_finished", "Max atoms, finished", 0, "The longest finished conjecture that may contain this MPL; 0 means no limit. " +
    "The anchor's own value applies to every conjecture.",
  "= at 3 (Peano): a + b = c, a + d = c ⇒ b = d is kept; a + b = c, a + d = e, c = e ⇒ b = d, four atoms, is rejected."]];
const MORE_USAGE = [["min_size", "Minimum size", 1, "The fewest atoms of a conjecture containing this MPL.",
  "= at 2 (Peano): a + 0 = b ⇒ a = b is kept; a conjecture of one equation alone is rejected."],
  ["negation", "May be negated", false, "Each conjecture with a premise of this MPL also yields a copy with that premise negated, " +
    "one premise at a time; the conclusion is negated only by May be a negated conclusion. Outside the incubators, a " +
    "conjecture whose only premise is a " +
    "negated property of one number n, defined by an existence or an implication, also yields its typed form, with n ∈ N " +
    "as the first premise.",
  "= (Peano): a + b = c, b = c ⇒ 0 = a also yields a + b = c, b ≠ c ⇒ 0 = a; a + b = c, a + d = c ⇒ b = d yields " +
    "no copy, its only equation being the conclusion. inSequence (Peano): n is not a value of s ⇒ n = 0 also yields " +
    "n ∈ N, n is not a value of s ⇒ n = 0."],
  ["negated_conclusion", "May be a negated conclusion", false, "A conjecture whose conclusion is of this MPL also yields a " +
    "copy with its conclusion negated, and so does each of its copies with a negated premise.",
  "= (FTAD): a ≤ b, c ≤ b ⇒ a = c also yields a ≤ b, c ≤ b ⇒ a ≠ c; its copy a ≤ b, c ≰ b ⇒ a = c (≤ may be negated) " +
    "yields a ≤ b, c ≰ b ⇒ a ≠ c."],
  ["positive_premise", "May be a positive premise", true, "With no, this MPL is a premise only in negated form: a conjecture " +
    "with a positive premise of it is dropped once its copy with that premise negated has been made (May be negated). " +
    "Conclusions of the MPL are not affected. A positive equality premise only renames a variable or names a constant.",
  "= at no (FTAD): a = b, a < c ⇒ b ≤ c is dropped (it says what a < c ⇒ a ≤ c says); 0 ≠ a ⇒ 1 ≤ a and " +
    "a ≤ b, b ≤ a ⇒ a = b are kept."],
  ["special_shapes", "Special shapes", false, "Allow this operator (1 output) to emit operator-existence and operator-uniqueness special shapes " +
    "(ground numbered existence queries for (1)-typed outputs in incubator mode, or domain-guarded existence and input- or output-uniqueness conjectures in main batches).",
  "remainder (FTAD): count 0 with Special shapes yes conjectures its natural domain without pairing into chains."],
  ["domain", "May be a domain", false, "Allow this unary property or 2-input relation with one input anchored by a slot rule " +
    "to act as a unary domain predicate in operator-existence special shapes.",
  "in (FTAD) or preorder with slot m fixed at i0, i1, or i2 acts as x ∈ N, 0 ≤ x, 1 ≤ x, 2 ≤ x."],
  ["incubator_equality_head", "Incubator equality head", true,
    "In incubator mode, rewrite a positive operator conclusion into an equality over a fresh output variable " +
    "(op[..., x] ⇒ x = a) and seed disproofs under the predecessor block. Set to no for set- or sequence-building " +
    "operators settled directly without equality heads.",
  "appendToSequence (IncubatorFTA2): no settles appendToSequence directly like addToSet and limitSequence, " +
    "while fold keeps yes for numeric calculation heads."],
  ["incubator_back_reformulation", "Incubator back-reformulation", true,
    "In incubator mode, back-reformulate proved equality-head theorems (op[..., x] ⇒ x = a) across any outer " +
    "premise chain back into direct operator facts op[..., a] (and extract positive simple facts from them), " +
    "broadcasting the direct rule when Incubator broadcast is yes.",
  "fold (IncubatorFTA2): yes back-reformulates EnumerationRelationSet*(P) ⇒ (fold[..., P, ...] = r) into direct fold[..., P, ..., r] facts."],
  ["incubator_broadcast", "Incubator broadcast", true,
    "In incubator mode, broadcast proved lemmas of this MPL (and their existence reformulations) as rules to other " +
    "blocks. Set to no for terminal set- or relation-building lemmas that only feed simple facts.",
  "appendToSequence, limitSequence, addToSet, limitSet, subset, inSequence, divisorSet, hasMinimum, primeFactorSeq " +
    "(IncubatorFTA2): no keeps their lemmas in theorems.txt without broadcasting them across leaf blocks."],
  ["incubator_negated_head_contradiction", "Incubator negated-head contradiction", false,
    "In incubator mode, spawn a negated-head contradiction logic block (__contradiction__!head) for conjectures whose " +
    "conclusion head is this MPL without enabling batch-wide try_contradiction_negated_head.",
  "prime (IncubatorFTA2): yes settles prime(2) and prime(3) directly under AnchorIncubator8 without spawning " +
    "negated-head contradiction blocks across the rest of the batch."]];
const MPLS_INTRO = { text: "Every MPL of the run, by name; a ticked one is used by the batch. Its Order number is its place in the " +
  "order the conjecture generator tries the batch's MPLs, and ↑ ↓ move it earlier or later. A slot chip shows the run's interface " +
  "(filled: combinable); click it to let this batch deviate (highlighted). The columns set how the generator uses each MPL; " +
  "sizes count atoms, premises and conclusion, never the anchor.",
examples: ["Peano makes slot 2 of in fixed although the run's interface makes it combinable, so x ∈ X in Peano always reads x ∈ N."],
extra: () => h("div", { class: "columns-help" },
  USAGE.concat(MORE_USAGE).map(([, label, , text, example]) => [label, text, example])
    .map(([label, text, example]) => h("div", {}, h("p", {}, h("b", {}, label), " — ", text), h("p", { class: "example" }, example)))) };
// Names in increasing alphanumeric order: case aside, digits by value (in2 before in10).
function mplsTab(b) {
  const used = b.mpls.map((u) => u.name);
  // Every MPL of the run, ticked or not, listed by name; the batch's own order (the conjecture generator's) is the
  // Order number, which the arrows change.
  const names = [...new Set(used.concat(S.interfaces.interfaces.map((i) => i.name)))].sort(byName);
  const move = (i, d) => { const u = b.mpls.splice(i, 1)[0]; b.mpls.splice(i + d, 0, u); changed(); };
  const toggle = (name, on) => {
    if (on) { b.mpls.push({ name, count: 1 }); addUses(b, name); }
    else { b.mpls = b.mpls.filter((u) => u.name !== name); dropRules(b, name); }
    changed();
  };
  const num = (u, f, dflt, id, label) => h("input", { type: "number", step: 1, value: f in u ? u[f] : "", placeholder: String(dflt),
    "data-id": id, "aria-label": `${u.name}: ${label}`,
    onchange: (e) => wholeNumber(e, `${u.name}: ${label}`, u[f], (n) => { if (n === undefined) delete u[f]; else u[f] = n; changed(); }) });
  return h("div", {},
    h("table", { class: "grid" },
      h("tr", {}, h("th", {}, "Use"), h("th", {}, "Order"), h("th", {}, "MPL and combinable slots"),
        USAGE.map(([f, l, d, help]) => h("th", { title: help }, l)), h("th", {}, "More")),
      names.map((n) => {
        const i = used.indexOf(n);
        if (i < 0) return h("tr", { class: "off" }, h("td", {}, h("input", { type: "checkbox", "data-id": `use-${n}`,
          "aria-label": `Use ${n}`, onchange: (e) => toggle(n, e.target.checked) })),
          h("td", {}), h("td", { class: "mono" }, n), h("td", { colspan: 4 }, ""));
        const u = b.mpls[i];
        const iface = ifaceOf(u.name);
        const isAnchor = u.name === b.anchor;
        return [h("tr", {},
          h("td", {}, h("input", { type: "checkbox", checked: true, disabled: isAnchor, "data-id": `use-${u.name}`, onchange: (e) => toggle(u.name, e.target.checked) })),
          h("td", { class: "row-actions" }, h("span", { class: "order-no", "data-id": `mpl-order-${u.name}`,
            title: "Place in the order the conjecture generator tries the batch's MPLs" }, String(i + 1)),
            h("button", { class: "icon", disabled: i === 0, "data-id": `mpl-up-${u.name}`, title: "Earlier in the generator's order",
              onclick: () => move(i, -1) }, "↑"),
            h("button", { class: "icon", disabled: i === b.mpls.length - 1, "data-id": `mpl-down-${u.name}`, title: "Later in the generator's order",
              onclick: () => move(i, 1) }, "↓")),
          h("td", {}, h("span", { class: "mono" }, u.name), " ", iface ? iface.args.map((a) => {
            const value = u.combinable && a.name in u.combinable ? u.combinable[a.name] : a.combinable;
            const deviates = u.combinable && a.name in u.combinable;
            return h("span", { class: "slot-chip" + (value ? " on" : "") + (deviates ? " deviates" : ""), title: `${a.name}: ${typeInfo(a.type).name}; ` +
              (value ? "combinable" : "fixed") + (deviates ? " (this batch deviates)" : ""), "data-id": `comb-${u.name}-${a.name}`,
              onclick: () => { u.combinable = u.combinable || {}; if (deviates) delete u.combinable[a.name]; else u.combinable[a.name] = !a.combinable;
                if (!Object.keys(u.combinable).length) delete u.combinable; changed(); } }, a.name);
          }) : h("span", { class: "error-box" }, "no interface in this run")),
          USAGE.map(([f, l, d]) => h("td", {}, num(u, f, d, `usage-${u.name}-${f}`, l))),
          h("td", {}, h("button", { class: "small", "data-id": `more-${u.name}`, onclick: () => { S.openSlot = S.openSlot === "more:" + u.name ? null : "more:" + u.name; render(); } },
            MORE_USAGE.some(([f]) => f in u) ? "more •" : "more"))),
          S.openSlot === "more:" + u.name ? h("tr", {}, h("td", { colspan: 7 }, h("div", { class: "card sunken" },
            MORE_USAGE.map(([f, l, d]) => h("label", { style: "margin-right:1.2rem" }, l, " ", typeof d === "boolean" ?
              h("select", { "data-id": `usage-${u.name}-${f}`, onchange: (e) => { if (e.target.value === "") delete u[f]; else u[f] = e.target.value === "true"; changed(); } },
                [["", `default (${d ? "yes" : "no"})`], ["true", "yes"], ["false", "no"]].map(([v, t]) => h("option", { value: v, selected: f in u && String(u[f]) === v }, t))) :
              num(u, f, d, `usage-${u.name}-${f}`, l)))))) : null];
      })));
}
// A batch with a new anchor drops the two-equation values its anchor does not have, as an MPL that leaves the batch
// drops its rules (dropRules): such a value has no chip to remove it, and the compile refuses it.
function dropAnchorValues(b) {
  const f = b.filters || {};
  const values = ifaceOf(b.anchor).args.map((a) => a.name);
  const e = f.equalities;
  if (e) {
    for (const k of ["first_avoids", "conclusion_first"]) {
      if (!e[k]) continue;
      e[k] = e[k].filter((v) => values.includes(v));
      if (!e[k].length) delete e[k];
    }
    if (!Object.keys(e).length) delete f.equalities;
  }
  if (f.slots) {
    for (const [mpl, args] of Object.entries(f.slots)) {
      for (const [arg, rule] of Object.entries(args)) {
        if (rule.conclusion_only_from && rule.conclusion_only_from.values) {
          rule.conclusion_only_from.values = rule.conclusion_only_from.values.filter((v) => values.includes(v));
          if (!rule.conclusion_only_from.values.length) delete rule.conclusion_only_from;
        }
        if (!Object.keys(rule).length) delete args[arg];
      }
      if (!Object.keys(args).length) delete f.slots[mpl];
    }
    if (!Object.keys(f.slots).length) delete f.slots;
  }
  if (f.slot_tuples) {
    for (const [mpl, spec] of Object.entries(f.slot_tuples)) {
      spec.tuples = (spec.tuples || []).filter((row) => row.every((v) => values.includes(v)));
      if (!spec.tuples.length) delete f.slot_tuples[mpl];
    }
    if (!Object.keys(f.slot_tuples).length) delete f.slot_tuples;
  }
  if (f.disjoint_slot_groups) {
    const pruneConds = (ref) => {
      for (const ck of ["when", "when_not"]) {
        if (!ref[ck]) continue;
        for (const [s, v] of Object.entries(ref[ck])) {
          if (!values.includes(v)) delete ref[ck][s];
        }
        if (!Object.keys(ref[ck]).length) delete ref[ck];
      }
    };
    for (const grp of f.disjoint_slot_groups) {
      for (const ref of grp.group_a || []) pruneConds(ref);
      for (const ref of grp.group_b || []) pruneConds(ref);
      for (const edge of grp.propagate_a || []) pruneConds(edge);
      for (const edge of grp.propagate_b || []) pruneConds(edge);
    }
  }
}
function dropRules(b, name) {
  const f = b.filters || {};
  if (f.slots) {
    delete f.slots[name];
    for (const args of Object.values(f.slots)) {
      for (const r of Object.values(args)) {
        if (r.conclusion_only_from && r.conclusion_only_from.premises) {
          r.conclusion_only_from.premises = r.conclusion_only_from.premises.filter((n) => n !== name);
        }
      }
    }
  }
  if (f.restated) f.restated = f.restated.filter((n) => n !== name);
  if (f.unnested) f.unnested = f.unnested.filter((n) => n !== name);
  for (const k of ["never_conclusion", "only_conclusion"]) if (f[k]) f[k] = f[k].filter((n) => n !== name);
  if (f.forbidden_pairs) f.forbidden_pairs = f.forbidden_pairs.filter((p) => !p.includes(name));
  if (f.forbidden_premise_pairs) {
    f.forbidden_premise_pairs = f.forbidden_premise_pairs.filter((p) => !p.includes(name));
    if (!f.forbidden_premise_pairs.length) delete f.forbidden_premise_pairs;
  }
  if (f.group_limits) f.group_limits.forEach((g) => { g.mpls = g.mpls.filter((n) => n !== name); });
  if (f.equalities && f.equalities.forbid) f.equalities.forbid = f.equalities.forbid.filter((n) => n !== name);
  if (f.slot_tuples) { delete f.slot_tuples[name]; if (!Object.keys(f.slot_tuples).length) delete f.slot_tuples; }
  if (f.allowed_producer_pairs) {
    delete f.allowed_producer_pairs[name];
    for (const [k, spec] of Object.entries(f.allowed_producer_pairs)) {
      spec.pairs = (spec.pairs || []).filter(([a, p]) => a !== name && p !== name);
      if (!spec.pairs.length) delete f.allowed_producer_pairs[k];
    }
    if (!Object.keys(f.allowed_producer_pairs).length) delete f.allowed_producer_pairs;
  }
  if (f.producer_contains_slot) {
    delete f.producer_contains_slot[name];
    for (const [k, spec] of Object.entries(f.producer_contains_slot)) {
      spec.producers = (spec.producers || []).filter((p) => p !== name);
      if (!spec.producers.length) delete f.producer_contains_slot[k];
    }
    if (!Object.keys(f.producer_contains_slot).length) delete f.producer_contains_slot;
  }
  if (f.disjoint_slot_groups) {
    f.disjoint_slot_groups = f.disjoint_slot_groups
      .map((g) => {
        const next = {
          group_a: (g.group_a || []).filter((r) => r.mpl !== name),
          group_b: (g.group_b || []).filter((r) => r.mpl !== name),
        };
        if (g.propagate_a) {
          const kept = g.propagate_a.filter((r) => r.mpl !== name);
          if (kept.length) next.propagate_a = kept;
        }
        if (g.propagate_b) {
          const kept = g.propagate_b.filter((r) => r.mpl !== name);
          if (kept.length) next.propagate_b = kept;
        }
        return next;
      })
      .filter((g) => g.group_a.length && g.group_b.length);
    if (!f.disjoint_slot_groups.length) delete f.disjoint_slot_groups;
  }
  if (f.required_premises) {
    f.required_premises = f.required_premises
      .filter((r) => r.premise !== name && r.requires !== name)
      .map((r) => {
        if (!Array.isArray(r.conclusion_requires)) return r;
        const kept = r.conclusion_requires.filter((a) => a.requires !== name);
        const next = { ...r };
        if (kept.length) next.conclusion_requires = kept;
        else delete next.conclusion_requires;
        return next;
      });
    if (!f.required_premises.length) delete f.required_premises;
  }
}

// Filters tab
function filtersTab(b) {
  if (b.generate_conjectures === false) return h("p", { class: "lead" }, S.lib.filter_help.no_generation.text);
  const gen = generated(b);
  const report = S.reports[b.name] || {};
  const help = S.lib.filter_help;
  return h("div", {},
    headed("h2", "Slot rules", help.slots, "filters:slots"),
    gen.map((n) => slotRuleCard(b, n, report)),
    h("h2", {}, "Shape rules"),
    groupLimits(b, gen, report), restatedRules(b, gen, report), nestedRules(b, gen, report), equalityRules(b, gen, report),
    headed("h2", "Conclusions", help.conclusions, "filters:conclusions"), conclusionTable(b, gen),
    headed("h2", "Combinations", help.pairs, "filters:pairs"), pairMatrix(b, gen));
}
function slotRuleCard(b, name, report) {
  const iface = ifaceOf(name);
  const rules = (b.filters.slots || {})[name] || {};
  const setRules = (r) => { b.filters.slots = b.filters.slots || {}; if (Object.keys(r).length) b.filters.slots[name] = r; else delete b.filters.slots[name];
    if (!Object.keys(b.filters.slots).length) delete b.filters.slots; changed(); };
  const chipClass = (a) => { const r = rules[a.name] || {}; return r.never || r.never_negated || r.conclusion_from_in ? " never" : r.only || r.uniform ? " only" : ""; };
  const summary = (a) => { const r = rules[a.name] || {}; const parts = [];
    if (r.never) parts.push("never " + r.never.map(valueLabel).join(", "));
    if (r.only) parts.push("only " + r.only.map(valueLabel).join(", "));
    if (r.never_negated) parts.push("never negated " + r.never_negated.map(valueLabel).join(", "));
    if (r.conclusion_from_in) parts.push("as conclusion only from in " + r.conclusion_from_in.map(valueLabel).join(", "));
    if (r.differs) parts.push("≠ " + r.differs.join(", "));
    if (r.uniform) parts.push("same in every atom"); return parts.join("; "); };
  const open = S.openSlot && S.openSlot.startsWith(`slot:${name}:`) ? S.openSlot.split(":").slice(2).join(":") : null;
  return h("div", { class: "card" },
    h("div", {}, h("span", { class: "signature" }, name, "["),
      iface.args.map((a, k) => [k ? ", " : "", h("span", { class: "slot-chip value-pick" + chipClass(a) + (open === a.name ? " deviates" : ""),
        title: `${a.name}: ${typeInfo(a.type).name}`, "data-id": `rule-${name}-${a.name}`,
        onclick: () => { S.openSlot = open === a.name ? null : `slot:${name}:${a.name}`; render(); } }, a.name, summary(a) ? h("small", {}, ` (${summary(a)})`) : null)]),
      h("span", { class: "signature" }, "]")),
    open ? slotEditor(b, name, iface.args.find((a) => a.name === open), rules, setRules, iface) : null,
    report.slots && report.slots[name] ? h("div", { class: "compiled" }, report.slots[name]) : null,
    report.negated && report.negated[name] ? h("div", { class: "compiled" }, report.negated[name]) : null,
    report.from_in && report.from_in[name] ? h("div", { class: "compiled" }, report.from_in[name]) : null,
    Object.entries(report.differs || {}).filter(([k]) => k.startsWith(name + ".")).map(([, v]) => h("div", { class: "compiled" }, v)),
    Object.entries(report.uniform || {}).filter(([k]) => k.startsWith(name + ".")).map(([, v]) => h("div", { class: "compiled" }, v)));
}
function slotEditor(b, name, arg, rules, setRules, iface) {
  const r = Object.assign({}, rules[arg.name] || {});
  const values = anchorValues(b, arg.type);
  const write = (nr) => { const all = Object.assign({}, rules); if (Object.keys(nr).length) all[arg.name] = nr; else delete all[arg.name]; setRules(all); };
  // A slot is either restricted by "never" or by "only": choosing a value in one row clears the other row.
  const toggleValue = (mode, v) => { const nr = Object.assign({}, r); const other = mode === "never" ? "only" : "never";
    const list = new Set(nr[mode] || []); if (list.has(v)) list.delete(v); else list.add(v);
    const ordered = values.filter((x) => list.has(x)); delete nr[other];
    if (ordered.length) nr[mode] = ordered; else delete nr[mode]; write(nr); };
  // "Never when negated" acts on the negated atom only, beside whatever never / only says.
  const toggleNegated = (v) => { const nr = Object.assign({}, r); const list = new Set(nr.never_negated || []);
    if (list.has(v)) list.delete(v); else list.add(v);
    const ordered = values.filter((x) => list.has(x));
    if (ordered.length) nr.never_negated = ordered; else delete nr.never_negated; write(nr); };
  const others = iface.args.filter((a) => a.name !== arg.name && a.type === arg.type);
  const toggleDiff = (o) => { const nr = Object.assign({}, r); const list = new Set(nr.differs || []);
    if (list.has(o)) list.delete(o); else list.add(o); const ordered = iface.args.map((a) => a.name).filter((x) => list.has(x));
    if (ordered.length) nr.differs = ordered; else delete nr.differs; write(nr); };
  // "As conclusion only from in": the chosen values stand in no premise, and in a conclusion only when every premise is a
  // typing premise.
  const toggleFromIn = (v) => { const nr = Object.assign({}, r); const list = new Set(nr.conclusion_from_in || []);
    if (list.has(v)) list.delete(v); else list.add(v);
    const ordered = values.filter((x) => list.has(x));
    if (ordered.length) nr.conclusion_from_in = ordered; else delete nr.conclusion_from_in; write(nr); };
  // "Same in every atom": every atom of the MPL in one conjecture holds the same object in this slot.
  const toggleUniform = () => { const nr = Object.assign({}, r); if (nr.uniform) delete nr.uniform; else nr.uniform = true; write(nr); };
  // A value "never" rejects, or "only" leaves out, is rejected in every atom: a "never when negated" tick adds nothing.
  const coveredByNever = (v) => (r.never || []).includes(v) || ((r.only || []).length > 0 && !r.only.includes(v));
  const row = (mode, label, toggle = (v) => toggleValue(mode, v), chip = mode, covered = () => false) => h("p", { class: "value-pick" },
    h("span", { style: "min-width:9.5em;display:inline-block" }, label),
    values.length ? values.map((v) => h("span", { class: "slot-chip" + ((r[mode] || []).includes(v) ? " " + chip : ""),
      title: covered(v) ? `${v}: already rejected in every atom by “never” / “only”` : v,
      style: covered(v) ? "opacity:0.45" : null,
      "data-id": `${mode}-${name}-${arg.name}-${v}`, onclick: () => toggle(v) }, valueLabel(v)))
      : h("span", { class: "muted" }, "the anchor has no value of this type"));
  const v = values.length ? valueLabel(values[0]) : null;
  const e = explanation("With nothing chosen the slot may take any value. “Never” rejects the chosen values, “only” every other " +
    "value, the conjecture's own variables included; “never when negated” rejects the chosen values in the negated atom ¬(…) " +
    "only, the positive atom stays allowed; “must differ from” rejects the atom when the two slots hold the same object; " +
    "“same in every atom” rejects a conjecture in which two atoms of this MPL hold different objects in the slot; " +
    "“as conclusion only from in” rejects a conjecture whose conclusion holds one of the chosen values in the slot " +
    "unless every premise is a typing premise (in), and every conjecture with one of them in a premise.",
  v ? [`“Never ${v}” rejects every conjecture whose ${name} atom has ${v} in slot ${arg.name}; ` +
    `“only ${v}” rejects every conjecture whose ${name} atom has anything else there; ` +
    `“never ${v} when negated” rejects ¬${name}[…] with ${v} in slot ${arg.name} and keeps ${name}[…] with it.`] : [],
  `slot-editor:${name}:${arg.name}`);
  return h("div", { class: "card sunken" },
    h("p", {}, h("b", {}, arg.name), ` is a ${typeInfo(arg.type).name}. `, e.button), e.box,
    row("never", "Never these values"), row("only", "Only these values"),
    row("never_negated", "Never when negated", toggleNegated, "never", coveredByNever),
    row("conclusion_from_in", "As conclusion only from in", toggleFromIn, "never", coveredByNever),
    others.length ? h("p", { class: "value-pick" }, h("span", { style: "min-width:9.5em;display:inline-block" }, "Must differ from"),
      others.map((o) => h("span", { class: "slot-chip" + ((r.differs || []).includes(o.name) ? " never" : ""),
        "data-id": `differs-${name}-${arg.name}-${o.name}`, onclick: () => toggleDiff(o.name) }, o.name))) : null,
    h("p", { class: "value-pick" }, h("span", { style: "min-width:9.5em;display:inline-block" }, "Same in every atom"),
      h("span", { class: "slot-chip" + (r.uniform ? " only" : ""), "data-id": `uniform-${name}-${arg.name}`,
        title: `Every ${name} atom of one conjecture holds the same object in slot ${arg.name}`, onclick: toggleUniform }, r.uniform ? "yes" : "no")));
}
function multiPick(list, chosen, onToggle, idPrefix) {
  return h("span", { class: "value-pick" }, list.map((n) => h("span", { class: "slot-chip" + (chosen.includes(n) ? " only" : ""),
    "data-id": `${idPrefix}-${n}`, onclick: () => onToggle(n) }, n)));
}
// Toggles n in a list kept in the given order. An entry the order does not hold stays, after the others: a rule on an
// MPL the batch does not generate has no chip to show, and a click on another chip of its row must not delete it.
function toggleIn(list, n, order) {
  const s = new Set(list); if (s.has(n)) s.delete(n); else s.add(n);
  return order.filter((x) => s.has(x)).concat(list.filter((x) => !order.includes(x)));
}
function groupLimits(b, gen, report) {
  const limits = b.filters.group_limits || [];
  const set = (l) => { if (l.length) b.filters.group_limits = l; else delete b.filters.group_limits; changed(); };
  return h("div", { class: "card" }, headed("h3", "At most N atoms from a group", S.lib.filter_help.group_limits, "filters:group"),
    limits.map((g, i) => h("div", {}, "At most ", h("input", { type: "number", min: 1, step: 1, value: g.max, "data-id": `group-max-${i}`,
      "aria-label": "At most this many atoms from the group",
      onchange: (e) => wholeNumber(e, "Group limit", g.max, (n) => { g.max = Math.max(1, n ?? 1); changed(); }) }), " atoms from ",
      multiPick(gen, g.mpls, (n) => { g.mpls = toggleIn(g.mpls, n, gen); changed(); }, `group-${i}`),
      h("button", { class: "icon danger", "data-id": `group-remove-${i}`, onclick: () => set(limits.filter((_, j) => j !== i)) }, "✕"),
      report.group_limits && report.group_limits[i] ? h("div", { class: "compiled" }, report.group_limits[i]) : null)),
    h("button", { class: "small", "data-id": "group-add", onclick: () => set(limits.concat([{ max: 3, mpls: [] }])) }, "Add a group limit"));
}
function restatedRules(b, gen, report) {
  const list = b.filters.restated || [];
  return h("div", { class: "card" }, headed("h3", "No restated conclusion", S.lib.filter_help.restated, "filters:restated"),
    multiPick(gen, list, (n) => { const l = toggleIn(list, n, gen); if (l.length) b.filters.restated = l; else delete b.filters.restated; changed(); }, "restated"),
    Object.values(report.restated || {}).map((v) => h("div", { class: "compiled" }, v)));
}
// An MPL can build a nested term when it has one result slot and an argument slot of the result's type.
function canNest(name) {
  const args = ifaceOf(name).args, out = args.filter((a) => a.role === "output");
  return out.length === 1 && args.some((a) => a.role === "input" && a.type === out[0].type);
}
function nestedRules(b, gen, report) {
  const nestable = gen.filter(canNest);
  if (!nestable.length) return null;
  const list = b.filters.unnested || [];
  return h("div", { class: "card" }, headed("h3", "No nested terms", S.lib.filter_help.unnested, "filters:unnested"),
    multiPick(nestable, list, (n) => { const l = toggleIn(list, n, nestable); if (l.length) b.filters.unnested = l; else delete b.filters.unnested; changed(); }, "unnested"),
    Object.values(report.unnested || {}).map((v) => h("div", { class: "compiled" }, v)));
}
function equalityRules(b, gen, report) {
  if (!gen.includes("=")) return null;
  const e = b.filters.equalities || {};
  const set = (ne) => { const keep = Object.fromEntries(Object.entries(ne).filter(([, v]) => v && v.length));
    if (Object.keys(keep).length) b.filters.equalities = keep; else delete b.filters.equalities; changed(); };
  const numbers = anchorValues(b, "(1)");
  const others = gen.filter((n) => n !== "=");
  return h("div", { class: "card" }, headed("h3", "Two equations", S.lib.filter_help.equalities, "filters:equalities"),
    h("p", {}, "When a conjecture has two positive equations, it may not contain ",
      multiPick(others, e.forbid || [], (n) => set(Object.assign({}, e, { forbid: toggleIn(e.forbid || [], n, others) })), "eq-forbid")),
    h("p", {}, "… its first equation may not use ",
      multiPick(numbers, e.first_avoids || [], (n) => set(Object.assign({}, e, { first_avoids: toggleIn(e.first_avoids || [], n, numbers) })), "eq-first")),
    h("p", {}, "… and an equation as conclusion must start with ",
      multiPick(numbers, e.conclusion_first || [], (n) => set(Object.assign({}, e, { conclusion_first: toggleIn(e.conclusion_first || [], n, numbers) })), "eq-concl")),
    (report.equalities || []).map((v) => h("div", { class: "compiled" }, v)));
}
function conclusionTable(b, gen) {
  const flag = (key, n, on) => { const order = b.mpls.map((u) => u.name); const l = toggleIn(b.filters[key] || [], n, order);
    if (!on) l.splice(l.indexOf(n), l.includes(n) ? 1 : 0); if (l.length) b.filters[key] = l; else delete b.filters[key]; changed(); };
  return h("table", { class: "grid", style: "max-width:560px" }, h("tr", {}, h("th", {}, "MPL"), h("th", {}, "Never as conclusion"), h("th", {}, "Only as conclusion")),
    b.mpls.map((u) => u.name).filter((n) => gen.includes(n) || (b.filters.never_conclusion || []).includes(n) || (b.filters.only_conclusion || []).includes(n)).map((n) =>
      h("tr", {}, h("td", { class: "mono" }, n),
        h("td", {}, h("input", { type: "checkbox", checked: (b.filters.never_conclusion || []).includes(n), "data-id": `never-concl-${n}`,
          onchange: (e) => flag("never_conclusion", n, e.target.checked) })),
        h("td", {}, h("input", { type: "checkbox", checked: (b.filters.only_conclusion || []).includes(n), "data-id": `only-concl-${n}`,
          onchange: (e) => flag("only_conclusion", n, e.target.checked) })))));
}
function pairMatrix(b, gen) {
  const pairs = b.filters.forbidden_pairs || [];
  const has = (x, y) => pairs.some(([p, q]) => (p === x && q === y) || (p === y && q === x));
  const flip = (x, y) => { const next = has(x, y) ? pairs.filter(([p, q]) => !((p === x && q === y) || (p === y && q === x))) : pairs.concat([[x, y]]);
    if (next.length) b.filters.forbidden_pairs = next; else delete b.filters.forbidden_pairs; changed(); };
  const cols = gen.slice().reverse();
  return h("div", { class: "card" }, h("table", { class: "matrix" },
    h("tr", {}, h("th", {}), cols.map((c) => h("th", { class: "col" }, h("div", {}, c)))),
    gen.map((r, i) => h("tr", {}, h("th", { class: "row" }, r), cols.map((c) => {
      const j = gen.indexOf(c);
      if (j <= i) return h("td", {});
      // A dark cell is a combination the generator may use; a light one keeps the two MPLs apart.
      return h("td", { class: "cell" + (has(r, c) ? "" : " allowed"),
        title: `${r} with ${c}: ${has(r, c) ? "never in the same conjecture" : "may appear together"}`,
        "data-id": `pair-${r}-${c}`, onclick: () => flip(r, c) });
    })))), h("p", { class: "legend" },
      h("span", {}, h("i", { class: "swatch allowed" }), "may appear together"),
      h("span", {}, h("i", { class: "swatch" }), "never in the same conjecture"),
      h("span", { class: "muted" }, "Click a cell to switch it.")));
}

// Parameter tabs
function paramsTab(b, section, catalog) {
  const values = b[section];
  const groups = [...new Set(catalog.map((p) => p.group))];
  const types = S.lib.value_types;
  const set = (key, v) => { if (v === undefined) delete values[key]; else values[key] = v; changed(); };
  const control = (p) => {
    const explicit = p.key in values;
    const cur = explicit ? values[p.key] : p.default;
    const id = `param-${section}-${p.key}`;
    if (p.kind === "bool") return h("select", { "data-id": id, "aria-label": p.label, onchange: (e) => set(p.key, e.target.value === "" ? undefined : e.target.value === "true") },
      [["", `default (${p.default ? "on" : "off"})`], ["true", "on"], ["false", "off"]].map(([v, t]) => h("option", { value: v, selected: explicit ? String(cur) === v : v === "" }, t)));
    if (p.kind === "int") return h("input", { type: "number", step: 1, value: explicit ? cur : "", placeholder: String(p.default),
      "data-id": id, "aria-label": p.label, onchange: (e) => wholeNumber(e, p.label, values[p.key], (n) => set(p.key, n)) });
    if (p.kind === "int_list" || p.kind === "str_list") return h("input", { type: "text", size: 14, value: explicit ? cur.join(", ") : "", placeholder: "none", "data-id": id,
      "aria-label": p.label,
      onchange: (e) => { const items = e.target.value.split(",").map((x) => x.trim()).filter(Boolean);
        if (p.kind === "int_list" && !items.every((x) => /^-?[0-9]+$/.test(x))) {
          setStatus(`${p.label}: whole numbers separated by commas, please (found ${e.target.value})`, "error");
          e.target.value = explicit ? cur.join(", ") : ""; return; }
        set(p.key, e.target.value.trim() === "" ? undefined : (p.kind === "int_list" ? items.map(Number) : items)); } });
    // A choice of value types: one check box per type, kept in the types' order.
    if (p.kind === "type_set") {
      const chosen = new Set(explicit ? cur : p.default);
      return h("table", { class: "grid type-map" }, types.map((t) => h("tr", {}, h("td", { title: t.help }, t.name),
        h("td", {}, h("input", { type: "checkbox", checked: chosen.has(t.label), "data-id": `${id}-${t.label}`,
          "aria-label": `${p.label}, ${t.name}`,
          onchange: (e) => { const next = types.map((x) => x.label).filter((l) => (l === t.label ? e.target.checked : chosen.has(l)));
            set(p.key, next.length ? next : undefined); } })))));
    }
    // per-type maps
    const map = explicit ? cur : {};
    const cell = (t, k) => {
      const v = map[t.label]; const shown = p.kind === "type_pair" ? (Array.isArray(v) ? v[k] : (k === 0 ? v : 100)) : v;
      return h("input", { type: "number", step: 1, value: shown === undefined ? "" : shown, "data-id": `${id}-${t.label}-${k}`,
        "aria-label": `${p.label}, ${t.name}${p.kind === "type_pair" ? (k ? ", arity limit" : ", complexity") : ""}`,
        onchange: (e) => { const m = Object.assign({}, map); const raw = e.target.value.trim(); const n = raw === "" ? undefined : Number(raw);
          if (n !== undefined && !Number.isInteger(n)) { setStatus(`${p.label}: a whole number, please (found ${raw})`, "error");
            e.target.value = shown === undefined ? "" : shown; return; }
          if (p.kind === "type_pair") { const pair = Array.isArray(m[t.label]) ? m[t.label].slice() : [m[t.label] ?? 0, 100];
            if (n === undefined) delete m[t.label]; else { pair[k] = n; m[t.label] = pair; } }
          else if (n === undefined) delete m[t.label]; else m[t.label] = n;
          set(p.key, Object.keys(m).length ? m : undefined); } });
    };
    return h("table", { class: "grid type-map" }, types.map((t) => h("tr", {}, h("td", { title: t.help }, t.name),
      h("td", {}, cell(t, 0)), p.kind === "type_pair" ? h("td", {}, cell(t, 1)) : null)),
      explicit ? null : h("tr", {}, h("td", { colspan: 3, class: "muted" }, "not set: no limit")));
  };
  return h("div", {},
    groups.map((g) => [h("h2", {}, g), catalog.filter((p) => p.group === g).map((p) =>
      settingRow(p.key in values ? "explicit" : "default", [h("span", { class: "name" }, p.label), h("span", { class: "key" }, p.key)],
        [control(p), p.key in values ? h("button", { class: "icon", title: "Back to the default", "data-id": `reset-${section}-${p.key}`,
          onclick: () => set(p.key, undefined) }, "↺") : null],
        { text: p.help, examples: p.examples, extra: h("p", { class: "values" }, p.values) }, `${section}:${p.key}`))]));
}

// The batch tabs' own explanations (tabIntro); `extra` builds further lines when the tab opens.
const FILTERS_INTRO = { text: "The generator builds conjectures from the MPLs with a count above 0 and rejects those the rules of this " +
  "tab forbid. Rules name the anchor's objects (0, 1, successor, +, ...), never numbers; the expressions the conjecturer needs " +
  "are compiled from them and shown under each rule.",
examples: ["With in2 and in3 (s(x) = y, a + b = c) at a count above 0, the generator builds conjectures such as " +
  "s(a) = b, a + b = c ⇒ b + a = c; the rule “in3, slot 1 never 0” then removes every conjecture that contains 0 + b = c."] };
const LIMITS_INTRO = { text: "How the conjecture generator combines atoms and which values it may join. An empty field keeps the " +
  "default; a value you set is marked “• set”, and ↺ returns it to the default.",
examples: ["Most atoms: Peano sets 5, so its conjectures hold at most five atoms; IncubatorGauss3 sets 2."] };
const PROVER_INTRO = { text: "How hard and how the prover searches. An empty field keeps the prover's default; a value you set is " +
  "marked “• set”, and ↺ returns it to the default.",
examples: ["Proof iterations: Peano sets 22, so each of its proof blocks runs at most 22 rounds of inference; ENT1 sets 200; FTA1, FTA2 and FTAD set 250."] };

boot();
