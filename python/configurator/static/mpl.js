/*
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.

GL MPL editor. It edits one MPL folder: the definition files <Name>.mpl, whose line 1 is the interface line
(Name[a,b,...]) :=, the folder's interfaces.json, which follows the interface lines, and its conjectures files
<name>.conjectures, the conjectures batches are given, written with named variables. Every change stays in the page
until Save; Undo, Redo and Undo all step through the changes. Compile checks every MPL and conjectures file of the
folder as the page holds it (configurator/mpl_check.py); the panel below lists the problems, each a link to its place,
and shows the console of the run started from the run configurator. Each MPL also has a hardware view (hardware.js):
Compile to hardware, the SystemVerilog beside its MPL, a live view of its drawings and the check against a run's theorems.
*/
"use strict";

const E = { lib: null, folder: "", path: "", runs: [], outOfDate: {}, known: {}, files: {}, ifacesSaved: null, ifaces: null,
  tabs: [], active: null, check: null, checkCount: 0, checkedSnap: "", undo: [], redo: [], lastSnap: "", lastEdit: 0, saving: 0, checking: 0,
  readings: {}, reading: 0, readTimer: null, readAgain: null };
// checkCount counts every check the page has taken (Compile's own, and the one each open or save brings): a driver that
// clicks Compile waits for it to pass its value before the click, never only for some check to be there.
// Observed by the browser tests: no compile, no save, no reading of a conjectures file and no hardware request in flight
// or due.
window.__glIdle = () => E.saving === 0 && E.checking === 0 && E.reading === 0 && E.readTimer === null && HW.busy === 0;

const NAME = /^[A-Za-z_][A-Za-z0-9_]*$/;
const COMPILER_NAME = /^(or|and|existence|implication)[0-9]+$/;
const LINE = 21;  // pixels per code line: 14 px type, line height 1.5
const atomicNames = () => E.lib.atomic.map((i) => i.name);
const atomicDoc = () => ({ format: "gl-interfaces-1", description: "Interfaces of the MPLs in this folder.",
  interfaces: E.lib.atomic.map(clone) });
const defaultSlot = (name) => ({ name, type: "(1)", combinable: true, role: "", unique: false });
const samePath = (p) => !!p && (p.replace(/\\/g, "/").toLowerCase() === E.path.replace(/\\/g, "/").toLowerCase() ||
  p.replace(/\\/g, "/") === E.folder);
// The page holds a conjectures file under its file name, <name>.conjectures, an MPL under its name, which has no dot.
const CONJ = ".conjectures";
const isConj = (key) => key.endsWith(CONJ);
// The atomic MPLs (in, =, in2, in3) have no file; their interfaces are shown read-only.
// No file is named so (a name is letters, digits and _).
const ATOMIC = "(atomic)";
const isAtomicTab = (key) => key === ATOMIC || atomicNames().includes(key);
const isTab = (key) => key in E.files || isAtomicTab(key);
const fileLabel = (key) => isConj(key) ? key : `${key}.mpl`;
const mplKeys = () => Object.keys(E.files).filter((k) => !isConj(k));
const conjKeys = () => Object.keys(E.files).filter(isConj);
// The MPL texts (conj false) or the conjectures files' texts by their names without the ending (conj true).
const textsOf = (files, conj) => Object.fromEntries(Object.entries(files).filter(([k]) => isConj(k) === conj)
  .map(([k, text]) => [conj ? k.slice(0, -CONJ.length) : k, text]));

// ---------------------------------------------------------------- names and interface lines
function validName(name) { return NAME.test(name) && !atomicNames().includes(name) && !COMPILER_NAME.test(name); }
function nameTaken(name, except) { return Object.keys(E.files).some((n) => n !== except && n.toLowerCase() === name.toLowerCase()); }
function nameProblem(name, except) {
  if (!validName(name)) return `${name || "An empty name"}: an MPL name starts with a letter or _, uses letters, digits and _, ` +
    "and is neither atomic (in, in2, in3) nor a name the compiler gives (or3, existence12, …)";
  if (nameTaken(name, except)) return `${name}.mpl exists in this folder (capitals aside: Windows keeps one file for both)`;
  return "";
}
function conjNameProblem(name, except) {
  if (!NAME.test(name)) return `${name || "An empty name"}: the name of a conjectures file starts with a letter or _ and uses ` +
    "letters, digits and _";
  if (nameTaken(name + CONJ, except)) return `${name}${CONJ} exists in this folder (capitals aside: Windows keeps one file for both)`;
  return "";
}
// Line 1 read as the pipeline reads it: (Name[a,b,...]) := with whitespace ignored; null when it is not one.
function interfaceLine(text) {
  const first = text.split("\n", 1)[0].replace(/\s+/g, "");
  const m = /^\(([^\[\]()]+)\[([^\[\]()]*)\]\):=$/.exec(first);
  if (!m) return null;
  const args = m[2] ? m[2].split(",") : [];
  if (args.some((a) => !a) || new Set(args).size !== args.length) return null;
  return { name: m[1], args };
}
// The MPL's name in its interface line replaced, the rest of the text as it is.
function renameInText(text, from, to) {
  const nl = text.indexOf("\n"), first = nl < 0 ? text : text.slice(0, nl);
  const pattern = new RegExp("^(\\s*\\(\\s*)" + from.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "(\\s*\\[)");
  return first.replace(pattern, `$1${to}$2`) + (nl < 0 ? "" : text.slice(nl));
}
// The folder's interfaces follow the interface lines: an MPL with a valid line has an interface naming its slots (a
// new MPL gets default slots; a changed line keeps the settings of the slots it keeps, by position when only names
// changed, else by name); the interface of an MPL that is gone goes too. The atomic interfaces stay as they are.
function syncInterfaces() {
  const doc = E.ifaces, old = new Map(doc.interfaces.map((i) => [i.name, i]));
  const next = doc.interfaces.filter((i) => i.atomic || i.name in E.files);
  let differs = next.length !== doc.interfaces.length;
  for (const name of mplKeys().sort(byName)) {
    const line = interfaceLine(E.files[name]);
    if (!line || line.name !== name) continue;
    const before = old.get(name);
    if (!before) { next.push({ name, args: line.args.map(defaultSlot) }); differs = true; continue; }
    const names = before.args.map((a) => a.name);
    if (JSON.stringify(names) === JSON.stringify(line.args)) continue;
    const args = names.length === line.args.length ? line.args.map((a, k) => Object.assign({}, before.args[k], { name: a }))
      : line.args.map((a) => Object.assign({}, before.args.find((s) => s.name === a) || defaultSlot(a), { name: a }));
    const updated = Object.assign({}, before, { args });
    if (!isRelation2Of(updated)) delete updated.symmetric;
    next[next.indexOf(before)] = updated; differs = true;
  }
  if (differs) E.ifaces = Object.assign({}, doc, { interfaces: next });
}

// ---------------------------------------------------------------- editing, undo and saving
const snapshot = () => JSON.stringify({ files: E.files, ifaces: E.ifaces });
function restore(text) {
  const state = JSON.parse(text);
  E.files = state.files; E.ifaces = state.ifaces;
  E.tabs = E.tabs.filter(isTab);
  if (!isTab(E.active)) E.active = E.tabs[E.tabs.length - 1] || null;
}
function unsaved() {
  const names = Object.keys(E.files), saved = Object.keys(E.known);
  if (names.length !== saved.length || names.some((n) => E.files[n] !== E.known[n])) return true;
  const base = E.ifacesSaved || (names.length ? null : atomicDoc());
  return !base || JSON.stringify(E.ifaces) !== JSON.stringify(base);
}
// Every change records the state before it; typing records one step per burst (a pause of 0.8 s starts the next).
function changed(typing) {
  syncInterfaces();
  const now = snapshot();
  if (now === E.lastSnap) { showSaveState(); return; }
  const t = Date.now();
  if (!typing || t - E.lastEdit > 800) { E.undo.push(E.lastSnap); if (E.undo.length > 300) E.undo.shift(); }
  E.lastEdit = typing ? t : 0; E.lastSnap = now; E.redo = [];
  showSaveState();
}
// Lay out the file shown as the MPL files are (the server's mpl_check.lay_out: each (>[…] and (& opens a line, its parts
// one tab further in, its ) on a line of its own). It is an edit like any other: Save or Compile writes it, Undo takes it
// back. A text that does not parse is not laid out; the status says where it stops.
async function layOut() {
  if (!editor) { setStatus("Open an MPL or a conjectures file to lay it out", "error"); return; }
  const name = editor.name, text = editor.ta.value;
  let out;
  try { out = await api("POST", "/api/layout", { text, conjectures: isConj(name) }); }
  catch (e) { setStatus(e.message, "error"); return; }
  if (!editor || editor.name !== name || editor.ta.value !== text) return;   // typed meanwhile: that text stays
  if (out.text === text) { setStatus(`${fileLabel(name)} is laid out already`, "ok"); return; }
  replaceRange(editor.ta, 0, text.length, out.text, "start");
  setStatus(`Laid out ${fileLabel(name)} (Undo takes it back)`, "ok");
}
function undo() {
  if (!E.undo.length) return;
  E.redo.push(E.lastSnap); restore(E.undo.pop()); E.lastSnap = snapshot(); E.lastEdit = 0;
  setStatus("Undid the last change", "ok"); render();
}
function redo() {
  if (!E.redo.length) return;
  E.undo.push(E.lastSnap); restore(E.redo.pop()); E.lastSnap = snapshot(); E.lastEdit = 0;
  setStatus("Redid the change", "ok"); render();
}
function undoAll() {
  if (!unsaved()) return;
  E.undo.push(E.lastSnap); E.redo = [];
  E.files = clone(E.known); E.ifaces = E.ifacesSaved ? clone(E.ifacesSaved) : atomicDoc(); syncInterfaces();
  restore(snapshot()); E.lastSnap = snapshot(); E.lastEdit = 0;
  setStatus("Undid every change since the last save (Undo brings them back)", "ok"); render();
}
function showSaveState() {
  const dirty = unsaved();
  const button = document.getElementById("save-button");
  button.disabled = !dirty; button.classList.toggle("primary", dirty); button.textContent = dirty ? "Save •" : "Saved";
  document.getElementById("undo-button").disabled = !E.undo.length;
  document.getElementById("redo-button").disabled = !E.redo.length;
  document.getElementById("undo-all-button").disabled = !dirty;
  for (const id of ["rename-mpl", "delete-mpl"]) document.getElementById(id).disabled = !E.active || isAtomicTab(E.active);
  document.getElementById("save-as").disabled = !E.active || isAtomicTab(E.active) || isConj(E.active);
  document.title = (dirty ? "• " : "") + "GL MPL editor";
}
// Compile saves the changes first, then checks every MPL of the folder (the save's own check when there was something
// to save). A save the server refuses (a file changed on disk since the page read it) leaves the folder unchecked.
async function compile() {
  if (unsaved()) { await save(); Panel.show("problems"); return; }
  E.checking += 1;
  const snap = snapshot();
  try {
    E.check = await api("POST", "/api/folder/check", { mpls: textsOf(E.files, false), conjectures: textsOf(E.files, true),
      interfaces: E.ifaces, native: true, path: E.path });
    E.checkedSnap = snap; E.checkCount += 1;
    adoptReadings(E.check);
    const n = E.check.problems.length, files = new Set(E.check.problems.map((p) => p.mpl)).size, c = conjKeys().length;
    await refreshRuns();
    setStatus((n ? `Compiled: ${n} problem${n > 1 ? "s" : ""} in ${files} file${files > 1 ? "s" : ""} — see Problems below` :
      `Compiled: all ${mplKeys().length} MPLs` + (c ? ` and ${c} conjectures file${c > 1 ? "s" : ""}` : "") + " of the folder compile") +
      outOfDateNote(), n ? "error" : "ok");
    Panel.show("problems");
  } catch (e) { setStatus("Compile failed: " + e.message, "error"); }
  E.checking -= 1;
  render();
}
// The runs on the folder whose batch configs are not what they compile to from the folder as saved
// (server.runs_out_of_date). A save here can leave every run on the folder out of date, also runs the run page does not
// show; such a run does not start until Save on its run page compiles it again. Read again after a Compile and when the
// run page reports a saved run (a run-saved message on the gl-gui channel).
async function refreshRuns() {
  E.checking += 1;
  try {
    const out = await api("GET", `/api/folder/runs?path=${encodeURIComponent(E.path)}`);
    E.runs = out.runs; E.outOfDate = out.out_of_date;
  } catch (e) { setStatus("Could not read the runs on the folder: " + e.message, "error"); }
  E.checking -= 1;
  renderSide();
}
// The end of a Save or Compile message: the runs that must be saved again on the run page, or nothing.
function outOfDateNote() {
  const names = Object.keys(E.outOfDate).sort(byName);
  return names.length ? ` — run${names.length > 1 ? "s" : ""} ${names.join(", ")} out of date: save ${names.length > 1 ? "them" : "it"} ` +
    "on the run page (see the left column)" : "";
}
// What a save did, as the status says it: the files written (interfaces.json among them, `created` when it is new) and
// each deleted file by name, a deletion never counted as a saved file. "Saved 2 files", "Deleted fta.conjectures",
// "Saved 1 file, deleted gcd.mpl".
function saveSummary(written, deleted, created) {
  const parts = [];
  if (written) parts.push(`Saved ${written} file${written > 1 ? "s" : ""}${created ? " (interfaces.json created)" : ""}`);
  if (deleted.length) parts.push(`${parts.length ? "deleted" : "Deleted"} ${deleted.join(", ")}`);
  if (!parts.length) throw new Error("saveSummary: a save writes or deletes at least one file");
  return parts.join(", ");
}
// Save: the changed and new definition files, the deleted ones, and interfaces.json (created with the atomic interfaces
// when the folder's first MPL is saved). The server refuses when a file changed on disk since the page read it.
async function save() {
  if (!unsaved() || E.saving) return !unsaved();
  E.saving += 1;
  const writes = {}, deletes = [], expect = {};
  for (const [n, t] of Object.entries(E.files)) if (E.known[n] !== t) { writes[n] = t; expect[n] = n in E.known ? E.known[n] : null; }
  for (const n of Object.keys(E.known)) if (!(n in E.files)) { deletes.push(n); expect[n] = E.known[n]; }
  const differs = JSON.stringify(E.ifaces) !== JSON.stringify(E.ifacesSaved);
  const interfaces = differs && (E.ifacesSaved || Object.keys(E.files).length) ? E.ifaces : null;
  let saved = false;
  try {
    const out = await api("POST", "/api/folder/save", { path: E.path, writes, deletes, interfaces, expect,
      expect_interfaces: E.ifacesSaved });
    const created = !E.ifacesSaved && interfaces;
    applyFolder(out, true);
    saved = true;
    const n = E.check.problems.length;
    setStatus(saveSummary(Object.keys(writes).length + (interfaces ? 1 : 0), deletes.map(fileLabel), !!created) +
      " and compiled — " + (n ? `${n} problem${n > 1 ? "s" : ""}, see Problems below` : "every MPL compiles") + outOfDateNote(),
    n ? "error" : "ok");
  } catch (e) { setStatus("Not saved: " + e.message, "error"); }
  E.saving -= 1;
  // The run page reads the folder again (app.js, refreshFolder; there also why the channel needs no guard). Posted
  // after the try, so no error of it can report saved files as not saved.
  if (saved) new BroadcastChannel("gl-gui").postMessage({ kind: "folder-saved", path: E.path });
  render();
  return saved;
}
// The slot types the check computed from the bodies replace the page's: nobody chooses them, and Save writes them. A
// folder whose interfaces.json holds other types (changed outside the editor) is then unsaved until Compile saves it.
function adoptTypes(check) {
  for (const entry of E.ifaces.interfaces) {
    const info = check.mpls[entry.name];
    if (!info || !info.types || JSON.stringify(info.args) !== JSON.stringify(entry.args.map((a) => a.name))) continue;
    entry.args.forEach((a, k) => { if (info.types[k] !== null) a.type = info.types[k]; });
  }
}
// The folder as the server read it (after opening or saving): the saved state becomes the page's, the check with it.
function applyFolder(data, keepTabs) {
  E.folder = data.folder; E.path = data.path; E.runs = data.runs; E.outOfDate = data.out_of_date;
  E.known = Object.assign({}, data.mpls, Object.fromEntries(Object.entries(data.conjectures).map(([n, text]) => [n + CONJ, text])));
  E.files = clone(E.known);
  E.ifacesSaved = data.interfaces; E.ifaces = data.interfaces ? clone(data.interfaces) : atomicDoc();
  syncInterfaces();
  adoptTypes(data.check);
  E.check = data.check; E.checkedSnap = snapshot(); E.checkCount += 1;
  adoptReadings(data.check);
  if (!keepTabs) { E.tabs = []; E.active = null; E.undo = []; E.redo = []; }
  E.tabs = E.tabs.filter(isTab);
  if (!isTab(E.active)) E.active = E.tabs[E.tabs.length - 1] || null;
  E.lastSnap = snapshot(); E.lastEdit = 0;
  // The path keeps its own left-to-right order inside the label, which shortens it from the left (app.css).
  const folderName = document.getElementById("folder-name");
  folderName.replaceChildren(Object.assign(document.createElement("bdi"), { dir: "ltr", textContent: E.folder }));
  folderName.title = E.folder;
  try { localStorage.setItem("gl-mpl-folder", E.folder); } catch (e) { /* private window */ }
}
async function loadFolder(path) {
  try { applyFolder(await api("GET", `/api/folder?path=${encodeURIComponent(path)}`), false); }
  catch (e) { setStatus("Not opened: " + e.message, "error"); return false; }
  const count = mplKeys().length, c = conjKeys().length;
  setStatus(`Opened ${E.folder}: ${count} MPL${count === 1 ? "" : "s"}` +
    (c ? ` and ${c} conjectures file${c === 1 ? "" : "s"}` : "") + (E.ifacesSaved || !count ? "" :
    " — the folder has no interfaces.json yet; Save creates it"), "ok");
  render();
  return true;
}
// Before the page leaves a folder with unsaved changes it asks: save them, discard them, or stay.
function confirmLeave(then) {
  if (!unsaved()) return then();
  choose(`${E.folder} has unsaved changes`, h("p", {}, "Save them first, or leave them behind?"),
    [["cancel", "Stay"], ["discard", "Discard them"], ["save", "Save", "primary"]], async (answer) => {
      if (answer === "save") { if (await save()) then(); }
      else if (answer === "discard") then();
    });
}
window.addEventListener("beforeunload", (e) => { if (unsaved()) { e.preventDefault(); e.returnValue = ""; } });
document.addEventListener("keydown", (e) => {
  const key = e.key.toLowerCase(), mod = e.ctrlKey || e.metaKey;
  if (mod && key === "s") { e.preventDefault(); save(); }
  else if (mod && (key === "z" || key === "y") && !document.getElementById("dialog").open &&
    !(document.activeElement && /^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName) && document.activeElement.dataset.id !== "code")) {
    e.preventDefault(); if (key === "y" || e.shiftKey) redo(); else undo(); }
});

// ---------------------------------------------------------------- tabs
// Show a tab (or none). The top bar's status names the last action, which belongs to the tab it was taken in: another
// tab starts with an empty status. Opening the first tab keeps the folder's "Opened …".
function showTab(name) {
  if (E.active && E.active !== name) setStatus("");
  E.active = name;
}
function openTab(name, line, column) {
  if (!isTab(name)) { setStatus(`${fileLabel(name)} is not in ${E.folder}`, "error"); return; }
  if (!E.tabs.includes(name)) E.tabs.push(name);
  showTab(name);
  if (line && hwShown(name)) hwShow(name, false);   // a place in the code shows the MPL's definition, not its hardware
  render();
  if (line) goTo(line, column || 1);
}
function closeTab(name) {
  E.tabs = E.tabs.filter((n) => n !== name);
  if (E.active === name) showTab(E.tabs[E.tabs.length - 1] || null);
  render();
}
// Opens a folder (asking first about unsaved changes of another one) and an MPL at a place: called by the run
// configurator and by the problems.
window.openPlace = (folder, place) => {
  const go = () => { if (place && place.mpl) openTab(place.mpl, place.line, place.column); };
  if (folder && !samePath(folder)) confirmLeave(async () => { if (await loadFolder(folder)) go(); });
  else go();
};

// ---------------------------------------------------------------- the code editor
// A text area over a highlighted copy of the text: brackets, the bracket matching the one at the caret, unmatched
// brackets, MPL names, connectives and the places of the last Compile's problems. Enter indents by the open brackets,
// a ) typed at the start of a line moves it one level out, Tab and Shift+Tab indent and outdent.
let editor = null;
function problemsOf(name) { return E.check ? E.check.problems.filter((p) => p.mpl === name && p.line) : []; }
function codeEditor(name) {
  const ta = h("textarea", { class: "code-input", spellcheck: "false", wrap: "off", autocapitalize: "off", autocomplete: "off",
    "data-id": "code", "aria-label": fileLabel(name) });
  ta.value = E.files[name];
  const view = h("pre", { class: "code-view", "aria-hidden": "true" });
  const gutter = h("div", { class: "gutter", "aria-hidden": "true" });
  const band = h("div", { class: "code-band", hidden: true, "aria-hidden": "true" });
  const scroller = h("div", { class: "code" }, h("div", { class: "code-row" }, gutter, h("div", { class: "code-area" }, band, view, ta)));
  ta.addEventListener("input", () => edited(ta.value, true));
  ta.addEventListener("keydown", (e) => codeKey(e, ta));
  for (const event of ["keyup", "click", "select", "focus", "blur"]) ta.addEventListener(event, paint);
  editor = { name, ta, view, gutter, scroller, band, notes: null, notesView: null, rows: [], noteOf: new Map() };
  if (!isConj(name)) { paint(); return scroller; }
  // A conjectures file: its readings in a column beside the code, scrolled with it (renderNotes fills it).
  const notes = h("div", { class: "code-notes" });
  const notesView = h("div", { class: "code-notes-view", "data-id": "notes", "aria-label": "Common notation of the conjectures" }, notes);
  scroller.addEventListener("scroll", () => { notesView.scrollTop = scroller.scrollTop; });
  notesView.addEventListener("wheel", (e) => { scroller.scrollTop += e.deltaY; e.preventDefault(); }, { passive: false });
  new ResizeObserver(() => placeNotes()).observe(notesView);
  Object.assign(editor, { notes, notesView, items: null });
  paint();
  return h("div", { class: "code-pair" }, scroller, notesView);
}
function edited(text, typing) {
  const name = editor.name, before = JSON.stringify(E.ifaces.interfaces.find((i) => i.name === name) || null);
  const pending = () => E.files[name] !== E.known[name], wasPending = pending();
  E.files[name] = text;
  changed(typing);
  paint(); renderTabs(); renderSide();
  if (isConj(name)) { editor.notes.classList.toggle("pending", !E.readings[name] || E.readings[name].text !== text); scheduleReading(name); }
  // The card follows a changed interface, and greys the types while the body differs from the one Compile saw.
  if (JSON.stringify(E.ifaces.interfaces.find((i) => i.name === name) || null) !== before || pending() !== wasPending) renderCard();
  Panel.setProblems(E.check ? E.check.problems : [], problemsNote());
}
function paint() {
  if (!editor) return;
  const { name, ta, view, gutter } = editor;
  const text = ta.value, lines = text.split("\n");
  const columns = Math.max(48, ...lines.map((l) => l.replace(/\t/g, "    ").length)) + 4;
  ta.style.width = view.style.width = columns + "ch";
  ta.style.height = view.style.height = (lines.length * LINE + 16) + "px";
  const problems = problemsOf(name);
  view.innerHTML = highlight(text, ta.selectionStart === ta.selectionEnd && document.activeElement === ta ? ta.selectionStart : -1, problems);
  const marks = new Map();
  for (const p of problems) marks.set(p.line, (marks.has(p.line) ? marks.get(p.line) + "\n" : "") + p.message);
  gutter.replaceChildren(...lines.map((_, k) => h("div", { class: marks.has(k + 1) ? "ln bad" : "ln", title: marks.get(k + 1) || null,
    "data-id": `line-${k + 1}` }, String(k + 1))));
  markCaret();
}

// ---------------------------------------------------------------- readings beside a conjectures file
// Each conjecture's reading stands beside the code, next to the conjecture's first line, and scrolls with it; a conjecture
// with a problem shows the problem instead. The readings are those of the text as it is typed: a pause in typing has the
// page's folder checked (/api/folder/check, nothing saved), one check at a time, the latest text last; until it answers
// the readings are greyed. The conjecture at the caret, or under the pointer in the column, is banded in the code and its
// reading marked; a click on a reading puts the caret at its conjecture.
function adoptReadings(check) {
  E.readings = {};
  for (const key of conjKeys()) {
    const name = key.slice(0, -CONJ.length);
    if (check.conjectures[name]) E.readings[key] = { text: E.files[key], rows: check.conjectures[name].rows,
      problems: check.problems.filter((p) => p.mpl === key) };
  }
}
function scheduleReading(key) {
  clearTimeout(E.readTimer);
  E.readTimer = setTimeout(() => { E.readTimer = null; readConjectures(key); }, 450);
}
async function readConjectures(key) {
  if (E.reading) { E.readAgain = key; return; }
  if (!(key in E.files)) return;   // deleted while the pause ran: nothing left to read
  const text = E.files[key], name = key.slice(0, -CONJ.length);
  E.reading += 1;
  try {
    const out = await api("POST", "/api/folder/check", { mpls: textsOf(E.files, false), conjectures: { [name]: text },
      interfaces: E.ifaces });
    E.readings[key] = { text, rows: out.conjectures[name].rows, problems: out.problems.filter((p) => p.mpl === key) };
  } catch (e) { setStatus("The readings were not refreshed: " + e.message, "error"); }
  E.reading -= 1;
  if (editor && editor.name === key) renderNotes();
  const again = E.readAgain;
  E.readAgain = null;
  if (again) readConjectures(again);
}
function renderNotes() {
  if (!editor || !editor.notes) return;
  const key = editor.name, name = key.slice(0, -CONJ.length), got = E.readings[key], notes = editor.notes;
  // Readings of another text (after Undo, Redo or a new file) are read again; until then they show greyed.
  if (!got || got.text !== E.files[key]) scheduleReading(key);
  if (!got) { notes.replaceChildren(h("p", { class: "muted note-wait" }, "Reading the conjectures…")); return; }
  const inside = (p, r) => (p.line > r.line || (p.line === r.line && p.column >= r.column)) &&
    (p.line < r.end_line || (p.line === r.end_line && p.column <= r.end_column));
  const items = got.rows.map((r, k) => {
    const own = got.problems.filter((p) => p.line && inside(p, r));
    return { line: r.line, row: r, el: h("div", { class: "note" + (r.common ? "" : " bad"), "data-id": `conjecture-${name}-${k + 1}`,
      title: `Conjecture ${k + 1}, from line ${r.line}: a click shows it in the code`, onclick: () => goTo(r.line, r.column),
      onmouseenter: () => markRow(r), onmouseleave: () => markCaret() },
      r.common ? h("div", { class: "reading", html: r.common })
        : h("div", { class: "note-problem" }, own.length ? own.map((p) => p.message).join("; ") : "not read: see Problems below")) };
  });
  for (const p of got.problems) {
    if (p.line && !got.rows.some((r) => inside(p, r))) items.push({ line: p.line, row: null,
      el: h("div", { class: "note bad", onclick: () => goTo(p.line, p.column || 1) }, h("div", { class: "note-problem" }, p.message)) });
  }
  items.sort((a, b) => a.line - b.line);
  notes.replaceChildren(...items.map((i) => i.el));
  notes.classList.toggle("pending", got.text !== E.files[key]);
  editor.items = items;
  editor.rows = got.rows;
  editor.noteOf = new Map(items.filter((i) => i.row).map((i) => [i.row, i.el]));
  placeNotes();
  markCaret();
}
// Each reading at its conjecture's first line, or just below the reading before it when that one reaches further. Placed
// again whenever the column changes size (a reading wraps otherwise) or becomes visible (the editor shown over the run page).
function placeNotes() {
  if (!editor || !editor.notes || !editor.items || editor.notes.offsetParent === null) return;
  let floor = 0;
  for (const i of editor.items) {
    const top = Math.max(8 + (i.line - 1) * LINE, floor);
    i.el.style.top = top + "px";
    floor = top + i.el.offsetHeight + 4;
  }
  const height = Math.max(Number.parseFloat(editor.ta.style.height), floor);
  editor.notes.style.height = height + "px";
  editor.scroller.querySelector(".code-row").style.minHeight = height + "px";   // the code scrolls as far as the readings reach
  editor.notesView.scrollTop = editor.scroller.scrollTop;
}
function markRow(r) {
  if (!editor || !editor.notes) return;
  editor.band.hidden = !r;
  if (r) {
    editor.band.style.top = (8 + (r.line - 1) * LINE) + "px";
    editor.band.style.height = ((r.end_line - r.line + 1) * LINE) + "px";
  }
  for (const el of editor.notes.querySelectorAll(".note.active")) el.classList.remove("active");
  if (r && editor.noteOf.has(r)) editor.noteOf.get(r).classList.add("active");
}
function markCaret() {
  if (!editor || !editor.notes) return;
  const line = editor.ta.value.slice(0, editor.ta.selectionStart).split("\n").length;
  markRow(document.activeElement === editor.ta ? editor.rows.find((r) => r.line <= line && line <= r.end_line) || null : null);
}
const escapeHtml = (c) => c === "<" ? "&lt;" : c === ">" ? "&gt;" : c === "&" ? "&amp;" : c;
function highlight(text, caret, problems) {
  const pair = new Map(), bad = new Set(), stack = [];
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === "(" || c === "[") stack.push(i);
    else if (c === ")" || c === "]") {
      const open = stack.length ? stack[stack.length - 1] : -1;
      if (open >= 0 && text[open] === (c === ")" ? "(" : "[")) { stack.pop(); pair.set(open, i); pair.set(i, open); }
      else bad.add(i);
    }
  }
  for (const i of stack) bad.add(i);
  const match = new Set();
  for (const at of [caret - 1, caret]) if (at >= 0 && pair.has(at)) { match.add(at); match.add(pair.get(at)); break; }
  const starts = [0];
  for (let i = 0; i < text.length; i++) if (text[i] === "\n") starts.push(i + 1);
  const errorAt = new Set(problems.filter((p) => p.line <= starts.length).map((p) => starts[p.line - 1] + (p.column || 1) - 1));
  let out = "", i = 0;
  while (i < text.length) {
    const c = text[i];
    let cls = "", length = 1;
    const word = /^[A-Za-z0-9_]+/.exec(text.slice(i, i + 64));
    if (c === "(" || c === ")" || c === "[" || c === "]") cls = bad.has(i) ? "bad" : match.has(i) ? "match" : "br";
    else if (c === "!" || c === "&" || (c === ">" && text[i - 1] === "(")) cls = "op";
    else if (c === "=" && text[i - 1] === "(") cls = "atomic";
    else if (word) {
      length = word[0].length;
      if (text[i - 1] === "(") cls = atomicNames().includes(word[0]) ? "atomic" : "head";
    }
    if (errorAt.has(i)) cls = (cls ? cls + " " : "") + "err";
    let piece = "";
    for (let k = i; k < i + length; k++) piece += escapeHtml(text[k]);
    out += cls ? `<span class="${cls}">${piece}</span>` : piece;
    i += length;
  }
  return out + "\n";
}
function depthBefore(text, index) {
  let depth = 0;
  for (let i = 0; i < index; i++) { if (text[i] === "(") depth += 1; else if (text[i] === ")" && depth > 0) depth -= 1; }
  return depth;
}
function replaceRange(ta, start, end, insert, mode) {
  ta.setRangeText(insert, start, end, mode || "end");
  edited(ta.value, false);
}
function codeKey(e, ta) {
  const key = e.key, mod = e.ctrlKey || e.metaKey;
  if (mod && !e.altKey && (key.toLowerCase() === "z" || key.toLowerCase() === "y")) {
    e.preventDefault(); if (key.toLowerCase() === "y" || e.shiftKey) redo(); else undo(); return; }
  if (mod || e.altKey) return;
  const { selectionStart: a, selectionEnd: b, value } = ta;
  if (key === "Enter") {
    e.preventDefault();
    const end = value.indexOf("\n", b) < 0 ? value.length : value.indexOf("\n", b);
    const rest = value.slice(b, end), blank = rest.length - rest.replace(/^[ \t]+/, "").length;
    const depth = Math.max(0, depthBefore(value, a) - (/^[ \t]*\)/.test(rest) ? 1 : 0));
    replaceRange(ta, a, b + blank, "\n" + "\t".repeat(depth));
  } else if (key === ")" && a === b) {
    const lineStart = value.lastIndexOf("\n", a - 1) + 1;
    if (/^[ \t]*$/.test(value.slice(lineStart, a))) {
      e.preventDefault();
      replaceRange(ta, lineStart, a, "\t".repeat(Math.max(0, depthBefore(value, lineStart) - 1)) + ")");
    }
  } else if (key === "Tab") {
    e.preventDefault();
    if (!e.shiftKey && a === b) { replaceRange(ta, a, b, "\t"); return; }
    const lineStart = value.lastIndexOf("\n", a - 1) + 1, end = b > a && value[b - 1] === "\n" ? b - 1 : b;
    const lines = value.slice(lineStart, end).split("\n").map((l) => e.shiftKey ? l.replace(/^(\t| {1,4})/, "") : "\t" + l);
    replaceRange(ta, lineStart, end, lines.join("\n"), "select");
  }
}
function goTo(line, column) {
  if (!editor) return;
  const ta = editor.ta, text = ta.value;
  let index = 0;
  for (let k = 1; k < line; k++) { const next = text.indexOf("\n", index); if (next < 0) break; index = next + 1; }
  index = Math.min(text.length, index + Math.max(0, column - 1));
  ta.focus(); ta.setSelectionRange(index, index);
  editor.scroller.scrollTop = Math.max(0, (line - 4) * LINE);
  editor.scroller.scrollIntoView({ block: "nearest" });
  paint();
  const mark = editor.gutter.children[line - 1];
  if (mark) { mark.classList.add("flash"); setTimeout(() => mark.classList.remove("flash"), 1600); }
}

// ---------------------------------------------------------------- frame
function problemsNote() {
  if (!E.check) return "";
  return `folder ${E.folder}: ` + (E.checkedSnap === snapshot() ? "the last Compile" : "the last Compile — changed since, Compile again");
}
function render() {
  renderSide(); renderMain(); showSaveState(); Panel.setProblems(E.check ? E.check.problems : [], problemsNote());
  if (window.editorReady) keepPlace();
}
// The editor keeps its place in its address (the folder, the MPLs it has open, the one it shows and whether its hardware
// view is shown) and its scroll position for this tab, and tells the run page it is shown over, so a reload (Ctrl+R)
// returns to where it was.
function keepPlace() {
  const query = new URLSearchParams({ folder: E.folder });
  if (E.active) { query.set("mpl", E.active); query.set("tabs", E.tabs.join(",")); }
  if (E.active && hwShown(E.active)) query.set("view", "hardware");
  history.replaceState(history.state, "", "mpl.html?" + query.toString());
  if (window.parent !== window && window.parent.editorPlace) window.parent.editorPlace(E.active, E.tabs.slice());
}
const scrollKey = () => `gl-scroll-mpl:${E.folder}:${E.active}`;
// The shown MPL scrolls in its own pane on a wide window, the page on a narrow one; remember whichever moved.
const mainScroll = () => Math.max(document.getElementById("main").scrollTop, scrollY);
window.addEventListener("pagehide", () => { try { sessionStorage.setItem(scrollKey(), String(mainScroll())); } catch (e) { /* private window */ } });
function renderSide() {
  const counts = new Map();
  if (E.check) for (const p of E.check.problems) if (p.mpl) counts.set(p.mpl, (counts.get(p.mpl) || 0) + 1);
  const item = (key, label, id) => h("a", { "data-id": id, class: key === E.active ? "active" : "", onclick: () => openTab(key) },
    label, E.known[key] !== E.files[key] ? h("span", { class: "dirty", title: "changed since the last save" }, " •") : null,
    counts.has(key) ? h("span", { class: "badge bad", title: `${counts.get(key)} problem${counts.get(key) > 1 ? "s" : ""} at the last Compile` },
      String(counts.get(key))) : null);
  document.getElementById("side").replaceChildren(
    h("h4", {}, "MPL folder"), h("p", { class: "mono small-text" }, E.folder),
    ...(E.runs.length ? [h("p", { class: "muted small-text" }, `used by run${E.runs.length > 1 ? "s" : ""} ${E.runs.join(", ")}`)] : []),
    ...Object.keys(E.outOfDate).sort(byName).map((run) => h("p", { class: "small-text error-text", "data-id": `side-out-of-date-${run}` },
      E.outOfDate[run].files ? `run ${run} is out of date (${E.outOfDate[run].files.join(", ")}): open it on the run page and press Save`
        : `run ${run} does not compile: ${E.outOfDate[run].does_not_compile}`)),
    h("h4", { title: "Conjectures a batch is given: files <name>.conjectures of this folder" }, `Supplied conjectures (${conjKeys().length})`),
    ...conjKeys().sort(byName).map((k) => item(k, k.slice(0, -CONJ.length), `conj-${k.slice(0, -CONJ.length)}`)),
    h("a", { "data-id": "side-new-conjectures", onclick: newConjecturesDialog }, "+ New conjectures file"),
    h("h4", {}, `MPLs (${mplKeys().length + atomicNames().length})`),
    ...[...mplKeys(), ...atomicNames()].sort(byName).map((n) => item(n,
      isAtomicTab(n) ? h("span", { title: "Built-in atomic MPL; all fields are read-only" }, n, " ", h("span", { class: "lock" }, "🔒")) : n,
      `mpl-${n}`)),
    h("a", { "data-id": "side-new-mpl", onclick: newMplDialog }, "+ New MPL"));
}
function renderTabs() {
  const strip = document.getElementById("tabs");
  if (!strip) return;
  const counts = new Map();
  if (E.check) for (const p of E.check.problems) if (p.mpl) counts.set(p.mpl, (counts.get(p.mpl) || 0) + 1);
  strip.replaceChildren(...E.tabs.map((n) => h("div", { class: "editor-tab" + (n === E.active ? " active" : ""), "data-id": `tab-${n}`,
    role: "tab", "aria-selected": String(n === E.active), onclick: () => { if (E.active !== n) { showTab(n); render(); } } },
    n === ATOMIC ? "atomic MPLs" : n, isAtomicTab(n) ? " 🔒" : "", E.known[n] !== E.files[n] ? " •" : "", counts.has(n) ? h("span", { class: "badge bad" }, String(counts.get(n))) : null,
    h("button", { type: "button", class: "tab-close", title: `Close ${n} (its changes stay until Save or Undo)`, "data-id": `tab-close-${n}`,
      onclick: (e) => { e.stopPropagation(); closeTab(n); } }, "×"))));
}
// The card under a conjectures file: what it is for; the readings stand beside the code (renderNotes).
const CONJECTURES_HELP = { text: [
  "Conjectures a batch is given besides the ones it generates, or as its only goals when generation is off: the run page's " +
  "Supplied conjectures, under a batch's Basics, chooses the file. Each conjecture is a complete MPL formula that names its " +
  "variables freely and binds every one; it starts with the batch's anchor over the variables it binds first. Past the " +
  "anchor its form is free: a conjunction or a disjunction as the conclusion, an existence as a premise or as the " +
  "conclusion, also where the conjecture generator never writes such a form. The compiler ignores line breaks and " +
  "indentation; lay a conjecture out as the MPL files are: each (>[…] and (& opens a line, its two parts follow one tab " +
  "further in, and its ) closes it on a line of its own — Enter indents by the open brackets, a ) at the start of a line " +
  "steps out, and Lay out, in the top bar, lays the whole file out so.",
  "Beside the code every conjecture reads in common notation, next to its first line, as the proof books title a theorem — " +
  "read again after every pause in typing; a conjecture with a problem shows the problem there instead. The conjecture at " +
  "the caret, or under the pointer in the readings, is banded in the code; a click on a reading shows its conjecture. Named " +
  "as the anchor names its slots (N, i0, s, +, *, …), the anchor's objects read as ℕ, 0, s, +, ·. Compile saves the file " +
  "and checks it with the whole folder. The run's compile numbers each conjecture's variables 1, 2, 3, … in the order it " +
  "binds them and writes the conjectures next to the batch configs (Conjectures<Tag>.txt), where the pipeline reads them."],
examples: ["(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[a,b](in2[a,b,s])(>[c,d](in2[c,d,s])(>[e](in3[e,b,d,+])(in3[e,a,c,+]))))) " +
  "reads “e + s(a) = s(c) ⇒ e + a = c”, Peano's successor cancellation.",
  "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[a,b](in2[a,b,s])(&(in[a,N])(in[b,N])))) reads " +
  "“s(a) = b ⇒ (a ∈ ℕ ∧ b ∈ ℕ)”: a conjunction as the conclusion."] };
function conjecturesCard() {
  return headed("h3", "Supplied conjectures", CONJECTURES_HELP, "conjectures-intro");
}
// Whether an MPL's common notation is behind the page: its text or its notation changed since the last save, which
// Compile reads again. The Definition view and the hardware view grey the reading then.
function notationPending(name) {
  const iface = E.ifaces.interfaces.find((i) => i.name === name);
  const saved = E.ifacesSaved ? E.ifacesSaved.interfaces.find((i) => i.name === name) : null;
  return E.files[name] !== E.known[name] || JSON.stringify(iface && iface.notation) !== JSON.stringify(saved && saved.notation);
}
function renderCard() {
  const box = document.getElementById("iface-card");
  if (!box || !E.active) return;
  if (isConj(E.active)) { box.replaceChildren(...conjecturesCard()); return; }
  const name = E.active, line = interfaceLine(E.files[name]), iface = E.ifaces.interfaces.find((i) => i.name === name);
  const intro = headed("h3", "Interface", { text: ["How the MPL's slots behave for the conjecture generator: per slot of the " +
    "interface line its type, whether atoms may be joined through it, its role and whether it is determined by the others. Saved " +
    "in the folder's interfaces.json; every run on the folder uses it.", "Compile computes each slot's type from the body; it is " +
    "shown greyed while the body has changes Compile has not seen. A new slot in the interface line starts with default " +
    "settings; a renamed slot keeps its settings."],
  examples: ["(divides[N,*,a,b]) := gives four slots: N a set of numbers, not combinable, which names the definition sets " +
    "of the others; * the multiplication, a binary operation with definition set P(N × (N × N)); a and b numbers with " +
    "definition set N and the role input: divides is then a relation with two inputs."] }, "iface-intro");
  if (!(line && line.name === name && iface)) {
    box.replaceChildren(...intro, h("p", { class: "muted" }, "Line 1 is not an interface line (",
      h("code", {}, `(${name}[a,b,...]) :=`), ") yet; its slots appear here when it is."));
    return;
  }
  const pending = notationPending(name);
  const info = E.check && E.check.mpls[name];
  box.replaceChildren(...intro, interfaceEditor(iface, E.lib.value_types, E.ifaces.interfaces, (fn) => {
    const doc = clone(E.ifaces); fn(doc.interfaces.find((i) => i.name === name)); E.ifaces = doc; changed(false); renderCard();
  }, null, E.files[name] !== E.known[name]),
  notationEditor(iface, E.ifaces.interfaces, (notation, redraw, typing) => {
    const doc = clone(E.ifaces); doc.interfaces.find((i) => i.name === name).notation = notation; E.ifaces = doc; changed(typing);
    if (redraw) renderCard();
  }, info ? info.common : null, pending));
}
// The atomic MPLs' page shows their saved interfaces without editing callbacks.
function atomicPage(name = null) {
  const intro = headed("h3", name ? `Atomic MPL: ${name}` : "Atomic MPLs", { text: ["in (x ∈ X), = (a = b), in2 (f(x) = y) and in3 (a + b = c, a · b = c) " +
    "are built into GL, so they have no definition file. This page shows their types, roles, flags and saved names in proofs " +
    "for reference. Every field is read-only; opening this page changes nothing."],
  examples: ["in3 with a, b, c: (in3[v1,v2,v3,+]) reads a + b = c; in2 with x, y: (in2[v1,v2,s]) reads s(x) = y."] }, "atomic-intro");
  const cards = E.ifaces.interfaces.filter((i) => i.atomic && (name === null || i.name === name)).map((iface) => {
    const examples = E.lib.atomic_readings[iface.name].map((example) => h("div", {},
      h("p", { class: "mono" }, example.mpl), h("p", { class: "reading", html: example.reads }),
      h("p", {}, h("span", { class: "muted" }, "Negated: "), h("span", { class: "reading", html: example.negated }))));
    const common = h("div", { class: "card common-notation", "data-id": `atomic-notation-${iface.name}` },
      h("h3", {}, "Common notation"), ...examples);
    return h("div", {}, interfaceEditor(iface, E.lib.value_types, E.ifaces.interfaces, null), common);
  });
  return h("div", { class: "iface-card", "data-id": "atomic-page" }, ...intro, ...cards);
}
function renderMain() {
  const main = document.getElementById("main");
  if (!E.active) {
    editor = null;
    main.replaceChildren(h("div", {}, ...headed("h1", "MPL editor", { text: [
      "An MPL folder holds definition files <Name>.mpl and interfaces.json. Line 1 of a definition is its interface line " +
      "(Name[a,b,...]) :=, the name equal to the file name; the body follows from line 2. A definition may use the atomic MPLs (in, " +
      "=, in2, in3) and the other MPLs of its folder, not itself.",
      "A conjectures file <name>.conjectures holds conjectures a batch is given, written with named variables; Compile checks " +
      "them with the MPLs and reads each in common notation.",
      "Every change stays in the page until Save or Compile, which saves first and then checks every MPL of the folder; it lists the problems " +
      "below; a click on one shows its place, and its arrow opens the MPL it conflicts with in another tab. Rename and delete " +
      "freely: Compile shows what they break.",
      "Lay out, in the top bar, lays the shown file out as the MPL files are: each (>[…] and (& opens a line, its two parts " +
      "one tab further in, its ) on a line of its own; the meaning does not change, and Undo takes it back.",
      "An MPL that describes hardware — a truth table, or a structure of other such MPLs — compiles to hardware: Compile to " +
      "hardware, beside the MPL's name, shows its SystemVerilog beside the MPL, draws it with a live view whose inputs a " +
      "click switches, and checks it against the theorems a run proved about it. Definition and Hardware switch between " +
      "the MPL's code and that view."],
    examples: ["Menu → New MPL…, name divides, parameters N,*,a,b: line 1 (divides[N,*,a,b]) :=, then the body " +
      "!(>[k](in[k,N])!(in3[a,k,b,*])), some k in N with a · k = b.",
    "Renaming interval to segment: Compile lists every MPL that still says interval, such as fold, each a link to its place.",
    "fullAdder, two half adders and an OR of the gates xorGate, andGate and orGate: Compile to hardware gives four modules " +
    "and a structure of five boxes; a click on its inputs a, b, c runs through a + b + c = x + 2 · y."] },
    "editor-intro"), h("p", { class: "lead" }, "Open an MPL from the list on the left, or create one with Menu → New MPL…")));
    return;
  }
  const name = E.active;
  if (isAtomicTab(name)) {
    editor = null;
    main.replaceChildren(h("div", { class: "editor-tabs", id: "tabs", role: "tablist" }),
      h("div", { class: "editor-head" }, h("span", {}, "Atomic MPL — read-only")), atomicPage(name === ATOMIC ? null : name));
    renderTabs();
    return;
  }
  // An MPL shows its definition (code, interface, notation) or its hardware view (hardware.js); a conjectures file its code.
  const hardware = !isConj(name) && hwShown(name);
  main.replaceChildren(h("div", { class: "editor-tabs", id: "tabs", role: "tablist" }),
    h("div", { class: "editor-head" }, h("span", { class: "mono" }, fileLabel(name)), " ",
      !(name in E.known) ? h("span", { class: "pill" }, "new, not saved yet") : null,
      isConj(name) ? h("span", { class: "notes-label" }, "Common notation, read as you type") : hwHeadControls(name)),
    ...(hardware ? [hardwareView(name)] : [codeEditor(name), h("div", { id: "iface-card", class: "iface-card" })]));
  if (hardware) editor = null;
  renderTabs();
  if (!hardware) renderCard();
  if (isConj(name)) renderNotes();
}

// ---------------------------------------------------------------- menu dialogs
function newMplDialog() {
  const name = h("input", { type: "text", "data-id": "new-mpl-name", placeholder: "for example divides" });
  const params = h("input", { type: "text", class: "mono", "data-id": "new-mpl-params", placeholder: "for example N,*,a,b" });
  dialog("New MPL", [h("p", {}, h("label", {}, "Name ", name)), h("p", {}, h("label", {}, "Parameters ", params)),
    explainBlock({ text: "Creates <Name>.mpl in this folder with its interface line (Name[parameters]) :=; write the body from line 2 " +
      "on. Its interface appears under the editor with default settings. Nothing is written before Save.",
    examples: ["Name divides, parameters N,*,a,b: (divides[N,*,a,b]) := on line 1."] }, "new-mpl")], () => {
    const n = name.value.trim(), args = params.value.replace(/\s+/g, "").split(",").filter(Boolean);
    const problem = nameProblem(n);
    if (problem) { setStatus(problem, "error"); return; }
    E.files[n] = `(${n}[${args.join(",")}]) :=\n`;
    changed(false); openTab(n, 2, 1);
    setStatus(`Created ${n}.mpl in the page; Save writes it`, "ok");
  }, { label: "Create", cls: "primary" });
}
function newConjecturesDialog() {
  const name = h("input", { type: "text", "data-id": "new-conjectures-name", placeholder: "for example primes" });
  dialog("New conjectures file", [h("p", {}, h("label", {}, "Name ", name)),
    explainBlock({ text: "Creates <name>.conjectures in this folder, empty: write the conjectures a batch is given, each starting " +
      "with the batch's anchor. The run page's Supplied conjectures then chooses it for a batch. Nothing is written before Save.",
    examples: ["Name primes: primes.conjectures, chosen for a batch as primes."] }, "new-conjectures")], () => {
    const n = name.value.trim(), problem = conjNameProblem(n);
    if (problem) { setStatus(problem, "error"); return; }
    E.files[n + CONJ] = "";
    changed(false); openTab(n + CONJ, 1, 1);
    setStatus(`Created ${n}${CONJ} in the page; Save writes it`, "ok");
  }, { label: "Create", cls: "primary" });
}
function openFolderDialog() {
  const f = folderField("open-folder-path", E.path, false);
  dialog("Open an MPL folder", [f.row, explainBlock({ text: "Opens every definition file <Name>.mpl of the folder with its " +
    "interfaces.json. A folder without MPLs is fine: New MPL… or Save MPL as… starts it, and its interfaces.json is created with " +
    "the atomic interfaces when its first MPL is saved.",
  examples: ["files/definitions: the project's folder, used by run main.", "Documents/my MPLs: a folder of your own for a run of yours."] },
  "open-folder")], () => confirmLeave(() => loadFolder(f.field.value.trim())), { label: "Open", cls: "primary" });
}
async function openFileDialog() {
  let out;
  try { out = await api("POST", "/api/browse-file", { initial: E.path }); } catch (e) { setStatus(e.message, "error"); return; }
  if (!out.file) return;
  const folder = out.file.replace(/[\\/][^\\/]*$/, ""), name = out.file.split(/[\\/]/).pop().replace(/\.mpl$/i, "");
  window.openPlace(folder, { mpl: name });
}
function saveAsDialog() {
  const old = E.active;
  if (!old) return;
  const f = folderField("save-as-folder", E.path, false);
  const name = h("input", { type: "text", value: old, "data-id": "save-as-name" });
  dialog(`Save ${old} as`, [f.row, h("p", {}, h("label", {}, "Name ", name)),
    explainBlock({ text: "Writes this MPL, as the page holds it, into the folder under the name (its interface line follows the " +
      "name), with its interface. A folder without interfaces.json gets one with the atomic interfaces; a new folder is created. " +
      "The MPLs it uses are not copied: Compile in that folder lists the ones it lacks.",
    examples: ["divides into Documents/my MPLs: Documents/my MPLs/divides.mpl and Documents/my MPLs/interfaces.json with in, =, in2, " +
      "in3 and divides.", "interval under the name segment in this folder: a copy named segment beside interval."] }, "save-as")],
  () => {
    const n = name.value.trim(), folder = f.field.value.trim();
    if (!validName(n)) { setStatus(nameProblem(n), "error"); return; }
    const text = renameInText(E.files[old], old, n);
    const own = E.ifaces.interfaces.find((i) => i.name === old);
    const entry = Object.assign(clone(own || { args: ((interfaceLine(E.files[old]) || { args: [] }).args).map(defaultSlot) }), { name: n });
    const send = async (replace) => {
      try {
        const out = await api("POST", "/api/folder/save-as", { path: folder, name: n, text, interface: entry, replace });
        if (samePath(out.path)) {
          E.known = Object.assign({}, E.known, { [n]: text }); E.files[n] = text; E.ifacesSaved = out.interfaces;
          E.ifaces = Object.assign({}, E.ifaces, { interfaces: E.ifaces.interfaces.filter((i) => i.name !== n).concat([entry]) });
          changed(false); openTab(n);
        }
        setStatus(`Saved ${n}.mpl in ${out.folder}`, "ok");
      } catch (e) {
        if (!replace && / exists in /.test(e.message)) choose(`Replace ${n}.mpl?`, h("p", {}, e.message + "."),
          [["cancel", "Cancel"], ["replace", "Replace", "stop"]], (answer) => { if (answer === "replace") send(true); });
        else setStatus("Not saved: " + e.message, "error");
      }
    };
    send(false);
  }, { label: "Save", cls: "primary" });
}
function renameDialog() {
  const old = E.active;
  if (!old) return;
  const conj = isConj(old), shown = conj ? old.slice(0, -CONJ.length) : old;
  const name = h("input", { type: "text", value: shown, "data-id": "rename-name" });
  dialog(`Rename ${fileLabel(old)}`, [h("p", {}, h("label", {}, "New name ", name)),
    explainBlock(conj ? { text: "Renames the conjectures file. A batch that chooses it by its old name stays as it is: the run " +
      "page then reports that it is missing. Nothing is written before Save; Undo takes it back.",
    examples: ["peano to successor: successor.conjectures; choose successor under the batch's Basics."] } :
      { text: "Renames the file, the name in its interface line and its interface. MPLs and runs that use the old name " +
      "stay as they are: Compile lists them, each a link to its place. Nothing is written before Save; Undo takes it back.",
    examples: ["interval to segment: segment.mpl with (segment[N,+,n,m,M]) :=; fold, which uses interval, gets the problem " +
      "“unknown MPL interval”."] }, "rename-mpl")], () => {
    const n = name.value.trim(), key = conj ? n + CONJ : n;
    if (key === old) return;
    const problem = conj ? conjNameProblem(n, old) : nameProblem(n, old);
    if (problem) { setStatus(problem, "error"); return; }
    E.files = Object.fromEntries(Object.entries(E.files).map(([k, text]) => k === old ? [key, conj ? text : renameInText(text, old, n)] : [k, text]));
    if (!conj) E.ifaces = Object.assign({}, E.ifaces, { interfaces: E.ifaces.interfaces.map((i) => i.name === old ? Object.assign({}, i, { name: n }) : i) });
    E.tabs = E.tabs.map((x) => x === old ? key : x); E.active = key;
    changed(false); render();
    setStatus(conj ? `Renamed ${old} to ${key} in the page; Save writes it` :
      `Renamed ${old} to ${n} in the page; Save writes it, Compile lists what still uses ${old}`, "ok");
  }, { label: "Rename", cls: "primary" });
}
function deleteDialog() {
  const name = E.active;
  if (!name) return;
  dialog(`Delete ${fileLabel(name)}?`, h("p", {}, isConj(name) ? "The file goes when you Save; until then Undo brings it back. A batch " +
    "that chooses it stays as it is: the run page then reports that it is missing." : "The file and its interface go when you Save; " +
    "until then Undo brings them back. MPLs and runs that use it stay as they are: Compile lists them."), () => {
    delete E.files[name];
    E.tabs = E.tabs.filter((t) => t !== name); E.active = E.tabs[E.tabs.length - 1] || null;
    changed(false); render();
    setStatus(`Deleted ${fileLabel(name)} in the page; Save deletes the file`, "ok");
  }, { label: "Delete", cls: "stop" });
}

// ---------------------------------------------------------------- start
let runStatus = { state: "idle" };
async function pollStatus() {
  try { runStatus = await api("GET", "/api/status"); Panel.update(runStatus); } catch (e) { /* server stopped */ }
  setTimeout(pollStatus, runStatus.state === "running" ? 1000 : 6000);
}
async function boot() {
  E.lib = await api("GET", "/api/library");
  Panel.init((place) => window.openPlace(null, place));
  const on = (id, fn) => { document.getElementById(id).onclick = () => { closeMenu(); fn(); }; };
  document.getElementById("menu-button").onclick = toggleMenu;
  on("new-mpl", newMplDialog); on("new-conjectures", newConjecturesDialog); on("open-folder", openFolderDialog);
  on("open-file", openFileDialog);
  on("save-as", saveAsDialog); on("rename-mpl", renameDialog); on("delete-mpl", deleteDialog);
  document.getElementById("view-run").onclick = backToRunPage;   // the views: the same switcher on both pages
  document.getElementById("save-button").onclick = save;
  document.getElementById("undo-button").onclick = undo;
  document.getElementById("redo-button").onclick = redo;
  document.getElementById("undo-all-button").onclick = undoAll;
  document.getElementById("compile-button").onclick = compile;
  document.getElementById("layout-button").onclick = layOut;
  const query = new URLSearchParams(location.search);
  let folder = query.get("folder");
  if (!folder) { try { folder = localStorage.getItem("gl-mpl-folder"); } catch (e) { /* private window */ } }
  if (!(await loadFolder(folder || "files/definitions")) && folder !== "files/definitions") await loadFolder("files/definitions");
  // A run saved on the run page can bring a run on this folder up to date (refreshRuns); listened to once a folder is open.
  new BroadcastChannel("gl-gui").onmessage = (e) => { if (e.data.kind === "run-saved") refreshRuns(); };
  for (const name of (query.get("tabs") || "").split(",")) if (isTab(name) && !E.tabs.includes(name)) E.tabs.push(name);
  if (query.get("mpl")) openTab(query.get("mpl"), Number(query.get("line")) || 0, Number(query.get("column")) || 1);
  window.editorReady = true;   // the run page may now call openPlace
  keepPlace();
  // A reload of the hardware view shows it again, compiled anew (the page keeps no compile across a reload).
  if (query.get("view") === "hardware" && E.active && !isConj(E.active) && !isAtomicTab(E.active)) compileToHardware(E.active);
  try { const y = Number(sessionStorage.getItem(scrollKey()));
    if (y) requestAnimationFrame(() => { document.getElementById("main").scrollTop = y; scrollTo(0, y); }); }
  catch (e) { /* private window */ }
  pollStatus();
}
// Back to the run configurator: the run page this editor is shown over, else the run page in this tab.
function backToRunPage() { if (window.parent !== window) window.parent.showRunPage(); else location.assign("/"); }
boot();
