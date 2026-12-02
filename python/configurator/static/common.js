/*
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.

Shared by the run configurator (app.js) and the MPL editor (mpl.js): the element builder, the server calls,
dialogs, explanations, the interface table of one MPL, and the panel under each page with the problems of the
last check and the console of the run.
*/
"use strict";

// ---------------------------------------------------------------- helpers
function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, v);
  }
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  // Keyboard: an element with only a click handler takes the focus and answers Enter and Space.
  if (attrs && attrs.onclick && !(el.tagName === "A" && attrs.href) && !/^(BUTTON|INPUT|SELECT|TEXTAREA|LABEL)$/.test(el.tagName)) {
    el.tabIndex = 0;
    el.setAttribute("role", el.tagName === "A" ? "link" : "button");
    el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.click(); } });
  }
  return el;
}
const clone = (x) => JSON.parse(JSON.stringify(x));
async function api(method, path, body) {
  const res = await fetch(path, { method, headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body) });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}
function setStatus(text, kind, detail) {
  const el = document.getElementById("status");
  el.textContent = text; el.className = "status " + (kind || ""); el.title = detail || text;
}
const sig = (name, args) => `${name}[${args.join(", ")}]`;
// Names sorted as people read them: case aside, digits by value.
const byName = (x, y) => x.localeCompare(y, "en", { numeric: true, sensitivity: "base" }) || (x < y ? -1 : x > y ? 1 : 0);

// Every explanation folds out behind a small "Explanation" button: its text (one paragraph per string) with its
// examples, then any further lines (`extra`). The page remembers the open ones across renders.
const openFolds = new Set();
function explanation(text, examples, key, extra) {
  const id = key || String(text);
  const box = h("div", { class: "fold", hidden: !openFolds.has(id) }, [].concat(text).map((t) => h("p", {}, t)),
    (examples || []).map((e) => h("p", { class: "example" }, e)), extra);
  const button = h("button", { type: "button", class: "fold-toggle", "aria-expanded": String(openFolds.has(id)), "data-id": "explain-" + id,
    onclick: () => { box.hidden = !box.hidden; button.setAttribute("aria-expanded", String(!box.hidden));
      if (box.hidden) openFolds.delete(id); else openFolds.add(id); } }, "Explanation");
  return { button, box };
}
// A heading with its explanation: the button in the heading, the unfold below it.
function headed(tag, title, entry, key) {
  const e = explanation(entry.text, entry.examples, key, entry.extra);
  return [h(tag, {}, title, " ", e.button), e.box];
}
// An explanation on its own line.
function explainBlock(entry, key) {
  const e = explanation(entry.text, entry.examples, key, entry.extra);
  return h("div", { class: "explain-block" }, e.button, e.box);
}

// ---------------------------------------------------------------- dialogs
function dialog(title, body, onOk, ok = { label: "OK", cls: "primary" }, onCancel = null) {
  const d = document.getElementById("dialog");
  d.returnValue = "";
  d.replaceChildren(h("form", { method: "dialog" }, h("h3", {}, title), body,
    h("p", {}, h("button", { value: "cancel", "data-id": "dialog-cancel" }, "Cancel"), " ",
      h("button", { class: ok.cls, value: "ok", "data-id": "dialog-ok" }, ok.label))));
  d.onclose = () => { if (d.returnValue === "ok") onOk(); else if (onCancel) onCancel(); };
  d.showModal();
}
// A dialog with several answers, each a [value, label, class] button; onAnswer gets the value ("cancel" on Escape).
function choose(title, body, buttons, onAnswer) {
  const d = document.getElementById("dialog");
  d.returnValue = "";
  d.replaceChildren(h("form", { method: "dialog" }, h("h3", {}, title), body,
    h("p", {}, buttons.map(([value, label, cls], k) => [k ? " " : "", h("button", { value, class: cls, "data-id": `dialog-${value}` }, label)]))));
  d.onclose = () => onAnswer(d.returnValue || "cancel");
  d.showModal();
}
// A folder field with a Browse… button that asks the server for the system's folder dialog. For a save the dialog picks
// the parent folder and the field keeps the suggested new folder's name.
function folderField(id, value, forSave) {
  const field = h("input", { type: "text", class: "wide mono", value, "data-id": id, "aria-label": "Folder" });
  const browse = h("button", { type: "button", class: "small", "data-id": `${id}-browse`, onclick: async () => {
    try {
      const out = await api("POST", "/api/browse", { initial: field.value });
      if (!out.folder) return;
      const leaf = value.split(/[\\/]/).pop();
      field.value = forSave ? out.folder + (out.folder.includes("\\") ? "\\" : "/") + leaf : out.folder;
    } catch (e) { setStatus(e.message, "error"); }
  } }, "Browse…");
  return { field, row: h("p", { class: "folder-row" }, h("label", {}, "Folder ", field), " ", browse) };
}

// ---------------------------------------------------------------- the top bar's menu
function toggleMenu() {
  const menu = document.getElementById("menu"), open = menu.hidden;
  menu.hidden = !open;
  document.getElementById("menu-button").setAttribute("aria-expanded", String(open));
  if (open) menu.querySelector("button").focus();
}
function closeMenu() {
  document.getElementById("menu").hidden = true;
  document.getElementById("menu-button").setAttribute("aria-expanded", "false");
}
document.addEventListener("click", (e) => { if (!e.target.closest || !e.target.closest(".menu-wrap")) closeMenu(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenu(); });

// ---------------------------------------------------------------- slot types in words
// interfaces.json writes a slot's type as a code over base sets numbered from 1: (1) an element of base set 1, P(X) a
// subset of X, x(X)(Y) a pair of X and Y. The GUI shows the kind of object with its definition set, each base set named
// as the MPL names it: "number with definition set: N", "binary operation with definition set: P(N × (N × N))".
//
// The name an MPL gives base set k: its own fixed (not combinable) slot of type P(k), which takes the anchor's set — N in
// gcd[N,+,*,a,b,g] and in interval[N,+,n,m,M], whose subset M is combinable. An MPL without one or with several (in3,
// EnumerationSet2, fXYZ) takes the name the folder's anchors give the set; when they give none or several, k itself.
function baseSetName(iface, interfaces, k) {
  const type = `P(${k})`;
  const own = iface.args.filter((a) => a.type === type && !a.combinable).map((a) => a.name);
  if (own.length === 1) return own[0];
  const anchored = [...new Set(interfaces.filter((i) => i.name.startsWith("Anchor"))
    .flatMap((i) => i.args.filter((a) => a.type === type).map((a) => a.name)))];
  return anchored.length === 1 ? anchored[0] : k;
}
// A type code's definition set, base set k named `name(k)`: P(x(1)(x(1)(1))) reads P(N × (N × N)) when 1 is N.
function definitionSetWords(code, name) {
  let at = 0;
  const take = (text) => {
    if (!code.startsWith(text, at)) throw new Error(`slot type ${code}: ${text} expected at ${at}`);
    at += text.length;
  };
  // The set that starts at `at`: its words, and whether it is a product (a factor of another product is parenthesized).
  const set = () => {
    if (code.startsWith("P(", at)) { take("P("); const [inner] = set(); take(")"); return [`P(${inner})`, false]; }
    if (code.startsWith("x(", at)) {
      take("x("); const left = set(); take(")("); const right = set(); take(")");
      const factor = ([words, product]) => (product ? `(${words})` : words);
      return [`${factor(left)} × ${factor(right)}`, true];
    }
    if (code.startsWith("(", at)) { take("("); const inner = set(); take(")"); return inner; }
    const base = /^[0-9]+/.exec(code.slice(at));
    if (!base) throw new Error(`slot type ${code}: a base set expected at ${at}`);
    at += base[0].length;
    return [name(base[0]), false];
  };
  const [words] = set();
  if (at !== code.length) throw new Error(`slot type ${code}: ${code.slice(at)} left over`);
  return words;
}
// A slot type in words for one MPL of a folder (`interfaces`, the folder's interfaces): "number with definition set: N".
function typeWords(t, iface, interfaces) {
  return `${t.name} with definition set: ${definitionSetWords(t.label, (k) => baseSetName(iface, interfaces, k))}`;
}

// ---------------------------------------------------------------- one MPL's interface
// The interface table's columns, each with an example.
const IFACE_HELP = [
  ["Type", "What kind of object fills the slot, with its definition set. Compile computes it from the body, nobody chooses it: " +
    "the atomic MPLs fix the types of their slots, every other MPL passes on its own, and a slot used with two types is a " +
    "problem. The MPL's own fixed set slot names the base set; an MPL without one takes the name the folder's anchors give it.",
    "in[x,X] makes x a number and X a set of numbers, in3[a,b,c,op] makes op a binary operation. gcd[N,+,*,a,b,g]: a, b " +
    "and g are numbers with definition set N, * is a binary operation with definition set P(N × (N × N))."],
  ["Combinable", "Whether the generator may join two atoms through the slot by giving both the same variable; a fixed slot takes an " +
    "object of the anchor.", "in3's slot 3 is combinable, so a + b = c and c + d = e share c; its slot 4 is fixed, so the operation " +
    "is always the anchor's + or ·."],
  ["Role", "Inputs and an output make the MPL an operator; without an output it is a relation.",
    "in3: inputs a and b, output c (a + b = c). preorder[N,+,n,m] (n ≤ m): inputs n and m, no output."],
  ["Names in proofs", "The letters, in order of preference and separated by commas, the proof books, the verifier and " +
    "the Lean proofs give a variable in the slot, on any slot, the atomic MPLs' included. A variable takes the letters of " +
    "the first slot naming it — premises fed by no other premise's output first, then the conclusion, the slots of in and = " +
    "last: the first free letter of the list, then the list again with index 1 (a₁, b₁, …), and so on; a variable bound " +
    "inside a formula carries a tilde (ã). There is no default: a variable no slot names stops the run. One letter names " +
    "one type in the whole folder; v, V, w and W spell the processing's own names, and an anchor's slot names (N, s) are " +
    "constants.",
    "in3: a,b,c,d,e on each slot, so a + b = c; a function slot: f,g,h; primeFactorSeq[N,s,+,*,i0,i1,i2,k,P,n]: k, P and n."],
  ["Uniquely definable", "A slot presumed determined once the other slots are given: a search hint, never a proof step.",
    "in3's slot 3 (a and b fix c = a + b); interval's M (n and m fix M = [n, m])."],
  ["Induction", "Checked (the default): GL may prove a conjecture by induction on a variable in this slot. Unchecked: GL never " +
    "inducts on a variable that stands in this slot anywhere in a conjecture, by ordinary or strong induction; induction on " +
    "the conjecture's other variables is unchanged. Uncheck it for a slot whose values are few and fixed, where induction " +
    "only costs time.",
    "andGate[i0,i1,a,b,c]: a, b and c are bits, 0 or 1, so their slots are unchecked; a slot of mac (p, d, w, e) is any " +
    "number and stays checked."],
  ["Symmetric", "Shown for a relation with two inputs and no output: exchanging the two inputs keeps the meaning.",
    "= is symmetric (a = b means b = a); preorder is not (a ≤ b does not mean b ≤ a)."],
];
function isRelation2Of(i) { return i.args.filter((a) => a.role === "input").length === 2 && !i.args.some((a) => a.role === "output"); }
// One MPL's interface: per slot its type (computed by Compile, shown read-only), combinable flag, role, name in proofs,
// uniqueness and whether GL may induct on it, and for a relation with two inputs whether it is symmetric. `interfaces` are the folder's, whose anchors
// name the base sets an MPL does not name itself. `onUpdate(fn)` applies a change `fn(interface)` to the page's copy;
// without it the table is read-only. An atomic MPL's interface is fixed but for the names in proofs of its inputs and
// output. `typesPending`: the body changed since the types were computed, so they are shown as waiting for Compile.
function interfaceEditor(iface, valueTypes, interfaces, onUpdate, extra, typesPending) {
  const locked = !!iface.atomic || !onUpdate;
  const update = (fn) => onUpdate(fn);
  const isRelation2 = isRelation2Of(iface);
  // A type label of interfaces.json in words; a label the catalog does not know (Compile reports it) as it is written.
  const typeText = (label) => { const t = valueTypes.find((v) => v.label === label); return t ? typeWords(t, iface, interfaces) : label; };
  const columns = explanation([], [], "interface-columns", h("div", { class: "columns-help" },
    IFACE_HELP.map(([column, text, example]) => h("div", {}, h("p", {}, h("b", {}, column), " — ", text), h("p", { class: "example" }, example))),
    h("div", {}, h("p", {}, h("b", {}, "Types"), " — ", valueTypes.map((t, k) => [k ? "; " : "", typeWords(t, iface, interfaces),
      ` (${t.help})`])), h("p", { class: "example" }, "interfaces.json writes them ", valueTypes.map((t) => t.label).join(", "),
      ": 1 is the base set."))));
  return h("div", { class: "card" },
    h("div", { class: "signature" }, sig(iface.name, iface.args.map((a) => a.name)),
      iface.atomic ? h("span", { class: "lock" }, onUpdate ? "  🔒 atomic, fixed but for the names in proofs" : "  🔒 atomic, read-only") : null, " ", columns.button),
    columns.box, extra,
    h("table", { class: "grid" },
      h("tr", {}, h("th", {}, "Slot"), h("th", { title: "What kind of object fills the slot: computed by Compile from the body" }, "Type"),
        h("th", { title: "May the conjecture generator connect two atoms through this slot?" }, "Combinable"),
        h("th", { title: "Inputs and an output make an operator (a+b=c); without an output the MPL is a relation" }, "Role"),
        h("th", { title: "The letters, in order, the proofs give a variable in this slot (a,b,c,d,e)" }, "Names in proofs"),
        h("th", { title: "Presumed determined once every other slot is given (a search hint)" }, "Uniquely definable"),
        h("th", { title: "Checked: GL may induct on a variable in this slot. Unchecked: never" }, "Induction")),
      iface.args.map((a, k) => h("tr", {},
        h("td", { class: "mono" }, a.name),
        h("td", { class: "slot-type" + (typesPending ? " pending" : ""), "data-id": `iface-type-${iface.name}-${k}`,
          title: typesPending ? "The body changed: Compile computes the type again" : "Computed by Compile from the body" },
          typeText(a.type)),
        h("td", {}, h("input", { type: "checkbox", checked: a.combinable, disabled: locked, "data-id": `iface-comb-${iface.name}-${k}`,
          onchange: (e) => update((i) => { i.args[k].combinable = e.target.checked; }) })),
        h("td", {}, h("select", { disabled: locked, "data-id": `iface-role-${iface.name}-${k}`,
          onchange: (e) => update((i) => { i.args[k].role = e.target.value; if (!isRelation2Of(i)) delete i.symmetric; else if (!("symmetric" in i)) i.symmetric = false; }) },
          [["", "—"], ["input", "input"], ["output", "output"]].map(([v, l]) => h("option", { value: v, selected: a.role === v }, l)))),
        h("td", {}, h("input", { type: "text", class: "mono pref-name", size: 10, maxlength: 60, spellcheck: "false",
          value: a.preferred_name || "", disabled: !onUpdate, "data-id": `iface-pref-${iface.name}-${k}`,
          title: "Letters in order of preference, separated by commas (a,b,c,d,e), or empty for none",
          "aria-label": `${iface.name} slot ${a.name} names in proofs`,
          onchange: (e) => update((i) => { const v = e.target.value.split(/[\s,]+/).filter(Boolean).join(",");
            if (v) i.args[k].preferred_name = v; else delete i.args[k].preferred_name; }) })),
        h("td", {}, h("input", { type: "checkbox", checked: !!a.unique, disabled: locked, "data-id": `iface-unique-${iface.name}-${k}`,
          onchange: (e) => update((i) => { i.args[k].unique = e.target.checked; }) })),
        // interfaces.json writes "induction": false only for a slot never inducted on; an absent field allows induction.
        h("td", {}, h("input", { type: "checkbox", checked: a.induction !== false, disabled: locked,
          "data-id": `iface-induction-${iface.name}-${k}`, "aria-label": `${iface.name} slot ${a.name} induction`,
          onchange: (e) => update((i) => { if (e.target.checked) delete i.args[k].induction; else i.args[k].induction = false; }) }))))),
    isRelation2 ? h("p", {}, h("label", { class: "check" }, h("input", { type: "checkbox", checked: !!iface.symmetric, disabled: locked,
      "data-id": `iface-symmetric-${iface.name}`, onchange: (e) => update((i) => { i.symmetric = e.target.checked; }) }),
      "Symmetric")) : null);
}

// ---------------------------------------------------------------- one MPL's notation
const NOTATION_HELP = { text: [
  "How the MPL reads in common notation: a template in a small LaTeX subset over its slot names. {a} stands for the argument of " +
  "slot a; \\le ≤, \\ne ≠, \\in ∈, \\notin ∉, \\subseteq ⊆, \\cup ∪, \\cap ∩, \\mapsto ↦, \\to →, \\times ×, \\cdot ·, \\mid ∣, " +
  "\\gcd, \\min, \\max, \\bmod, \\exists ∃, \\nexists ∄, \\forall ∀, \\land ∧, \\lor ∨, \\neg ¬, \\emptyset ∅, \\mathbb{N} ℕ, " +
  "\\ldots …; \\text{…} holds the words of a sentence, \\mathrm{…} and \\operatorname{…} a name; x_0 and x^2 set a subscript or a " +
  "superscript; \\prod_{i=0}^{k} and \\sum_{i=0}^{k} set a product or sum with its bounds before the term it applies to; " +
  "\\mbox{…} keeps a unit on one line (an interval, a set, a pair); {f}|_{…} is the restriction of f; \\\\ starts a new line; " +
  "\\{ and \\} are braces; everything else is kept as written. The arguments read as in the proof books (N ℕ, i2 2, * ·).",
  "The proof books read every MPL through its notation, laid out by its own structure: a reading that opens with ∃, ∄ or ∀ keeps " +
  "its binder (up to the first :) on one line; ∧ separates the parts of a conjunction, which the books set one under the other " +
  "in brackets; +, \\cdot, \\operatorname{div}, \\bmod and a slot between two operands build terms, so an argument that is " +
  "itself a sum gets its parentheses.",
  "Every MPL needs a notation: Compile reports an MPL without one and reads every definition in common notation, laid out as " +
  "the books lay it out: its quantifiers, every part of a conjunction and every premise on a line of its own. Negated is " +
  "optional (otherwise ¬(…)). An MPL whose reading depends on what fills one slot — an order reads ≤ on + and ∣ on ·, fold " +
  "∑ on + and ∏ on · — chooses Reading depends on slot …, writes the reading for each value (If op is ·) and may write " +
  "one for any other value; switching between the choices keeps what was written."],
  examples: ["gcd[N,+,*,a,b,g]: \\gcd({a}, {b}) = {g} reads gcd(a, b) = g; negated \\gcd({a}, {b}) \\ne {g} reads gcd(a, b) ≠ g.",
    "interval[N,+,n,m,M]: {M} = \\mbox{[{n}, {m}]} reads M = [n, m], the interval kept on one line; divisorSet: " +
    "{D} = \\mbox{\\{d \\in {N} : {i2} \\le d \\le {k}, d \\mid {k}\\}} reads D = {d ∈ ℕ : 2 ≤ d ≤ k, d ∣ k}.",
    "limitSequence[N,+,n,f,g]: {g} = {f}|_{\\le {n}} reads g = f restricted to ≤ n; primeFactorSeq: " +
    "{n} = \\prod_{i=0}^{{k}} {P}(i) \\\\ \\text{with primes } {P}(0) \\ge \\ldots \\ge {P}({k}) reads on two lines.",
    "preorder[N,+,n,m], one reading per value of its slot +: on + {n} \\le {m} (n ≤ m), on * {n} \\mid {m} (n ∣ m)."] };
// A slot value as the books spell it: * is ·, i<k> the number k, N ℕ.
function valueWords(v) { return v === "*" ? "·" : v === "N" ? "ℕ" : /^i\d+$/.test(v) ? v.slice(1) : v; }
// What the Notation boxes keep while their mode switches: MPL name -> {"": one reading, slot: its readings}.
const NOTATION_KEPT = {};
// The values a slot takes from the folder's anchors: their objects of the slot's type (+ and * for an operation).
function slotValues(iface, slot, interfaces) {
  const type = iface.args.find((a) => a.name === slot).type;
  return [...new Set(interfaces.filter((i) => i.name.startsWith("Anchor"))
    .flatMap((i) => i.args.filter((a) => a.type === type).map((a) => a.name)))];
}
// One MPL's notation: Reads and Negated, or one such pair per value of a slot, each read by the server as it is typed; then
// the definition in common notation from the last Compile. `setNotation(notation, redraw, typing)` stores the page's copy
// (without it the box is read-only); `common` is the definition's reading at the last Compile, `pending` whether the MPL
// changed since.
function notationEditor(iface, interfaces, setNotation, common, pending) {
  const name = iface.name, slots = iface.args.map((a) => a.name), locked = !setNotation;
  const current = iface.notation ? clone(iface.notation) : { reads: "" };
  const preview = h("div", { class: "notation-preview", "data-id": `notation-preview-${name}` });
  // The server labels a case "case <value>" and the rest "otherwise"; the page says what they mean.
  const caseWords = (label) => label === "otherwise" ? `If ${current.by} is anything else`
    : `If ${current.by} is ${valueWords(label.replace(/^case /, ""))}`;
  let timer = null;
  const show = () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const out = await api("POST", "/api/notation/preview", { notation: current, slots });
      preview.replaceChildren(...(out.problems.length
        ? out.problems.map((p) => h("div", { class: "notation-problem" }, p))
        : out.readings.map((r) => h("div", {}, r.label ? h("span", { class: "muted" }, `${caseWords(r.label)}: `) : null,
          h("span", { class: "reading", html: r.reads }), h("span", { class: "muted" }, "; negated: "),
          h("span", { class: "reading", html: r.negated })))));
    }, 150);
  };
  // Every keystroke goes to the page's copy (as typing, for Undo) and to the preview; `attach` makes a case or the
  // otherwise reading part of the notation once its Reads is written.
  const field = (target, key, id, placeholder, attach) => h("input", { type: "text", class: "mono notation-input",
    value: target[key] || "", placeholder, disabled: locked, spellcheck: "false", "data-id": id, "aria-label": `${name} ${key}`,
    oninput: (e) => { if (e.target.value === "" && key === "negated") delete target[key]; else target[key] = e.target.value;
      if (attach) attach(); setNotation(clone(current), false, true); show(); } });
  const pair = (target, id, label, attach, readsHint) => [
    h("label", { class: "notation-row" }, h("span", { class: "notation-label" }, label),
      field(target, "reads", `${id}-reads`, readsHint || "for example \\gcd({a}, {b}) = {g}", attach)),
    h("label", { class: "notation-row" }, h("span", { class: "notation-label muted" }, "Negated"),
      field(target, "negated", `${id}-negated`, "optional, otherwise ¬(…)", attach))];
  const optional = (holder, key, id, label, hint) => {
    const reading = holder[key] || { reads: "" };
    return pair(reading, id, label, () => { if (reading.reads) holder[key] = reading; else delete holder[key]; }, hint);
  };
  // One reading for every argument, or a reading that depends on what fills one slot. Switching keeps what was written:
  // the page remembers each slot's readings (switching back restores them), and a slot met for the first time starts
  // with the reading so far as the reading for any value, its own values empty.
  const kept = NOTATION_KEPT[name] || (NOTATION_KEPT[name] = {});
  const keep = () => { if ("by" in current) kept[current.by] = clone({ cases: current.cases, otherwise: current.otherwise });
    else kept[""] = clone({ reads: current.reads, negated: current.negated }); };
  const sofar = () => "by" in current ? (current.otherwise || Object.values(current.cases)[0] || { reads: "" })
    : { reads: current.reads, negated: current.negated };
  const mode = h("select", { disabled: locked, "data-id": `notation-by-${name}`, onchange: (e) => {
    const reading = clone(sofar());
    keep();
    for (const key of Object.keys(current)) delete current[key];
    const back = kept[e.target.value];
    if (e.target.value === "") Object.assign(current, back ? clone(back) : reading);
    else Object.assign(current, { by: e.target.value }, back ? clone(back)
      : { cases: {}, otherwise: reading.reads ? reading : undefined });
    for (const key of ["negated", "otherwise"]) if (!current[key]) delete current[key];
    setNotation(clone(current), true, false); } },
    h("option", { value: "", selected: !("by" in current) }, "Same reading always"),
    slots.map((s) => h("option", { value: s, selected: current.by === s }, `Reading depends on slot ${s}`)));
  const rows = "by" in current
    ? [...new Set([...slotValues(iface, current.by, interfaces), ...Object.keys(current.cases)])].map((v) =>
        h("div", { class: "notation-case" }, optional(current.cases, v, `notation-${name}-case-${v}`,
          `If ${current.by} is ${valueWords(v)}`, "the reading for this value")))
      .concat([h("div", { class: "notation-case" }, optional(current, "otherwise", `notation-${name}-otherwise`,
        `If ${current.by} is anything else`, "the reading for every other value"))])
    : pair(current, `notation-${name}`, "Reads");
  show();
  return h("div", { class: "card notation-card" }, ...headed("h3", "Notation", NOTATION_HELP, "notation-intro"),
    h("p", {}, mode), rows, preview, commonNotation(`common-${name}`, common, pending));
}
// An MPL's definition in common notation as the last Compile read it (`common`, HTML; null when the MPL or an MPL it
// uses does not compile), greyed while the MPL has changes Compile has not seen (`pending`). The Definition view shows
// it under the notation, the hardware view above the circuit, under the data-id `id`.
function commonNotation(id, common, pending) {
  return h("div", { class: "common-notation" + (pending ? " pending" : ""), "data-id": id,
    title: pending ? "The MPL changed: Compile reads it again" : "The definition at the last Compile" },
  h("h4", {}, "Common notation"),
  common ? h("div", { class: "reading", html: common }) : h("p", { class: "muted" }, "Compile reads the definition here once the MPL " +
    "and the MPLs it uses compile."));
}

// ---------------------------------------------------------------- the panel under the page
// Problems lists what does not compile, each entry a link to its place (and to the place it conflicts with); Console
// shows the log of the run started from the GUI, live while it runs, and marks the lines that report a failure.
const ERROR_LINE = /Traceback|Error|error:|Assertion|assert|failed|FAILED|Abort|exception/;
const Panel = {
  tab: "problems", hidden: false, height: 220, problems: [], note: "", onOpen: null,
  log: null, next: 0, lastState: "idle", endNoted: false, fetching: false,
  init(onOpen) {
    this.onOpen = onOpen;
    try { const saved = JSON.parse(localStorage.getItem("gl-panel") || "{}"); this.height = saved.height || this.height;
      this.hidden = !!saved.hidden; } catch (e) { /* private window */ }
    const root = document.getElementById("panel");
    this.count = h("span", { class: "count", "data-id": "problems-count" }, "0");
    this.tabs = {
      problems: h("button", { type: "button", class: "panel-tab", "data-id": "panel-problems", onclick: () => this.show("problems") }, "Problems ", this.count),
      console: h("button", { type: "button", class: "panel-tab", "data-id": "panel-console", onclick: () => this.show("console") }, "Console"),
    };
    this.noteEl = h("span", { class: "panel-note muted", "data-id": "panel-note" });
    this.toggle = h("button", { type: "button", class: "icon", "data-id": "panel-toggle", onclick: () => this.setHidden(!this.hidden) });
    this.list = h("div", { class: "problems", "data-id": "problems-list" });
    this.console = h("pre", { class: "console", "data-id": "console" });
    this.body = h("div", { class: "panel-body" }, this.list, this.console);
    const grip = h("div", { class: "panel-grip", title: "Drag to resize the panel" });
    grip.addEventListener("pointerdown", (e) => {
      e.preventDefault(); grip.setPointerCapture(e.pointerId);
      const move = (m) => { this.height = Math.max(80, Math.min(window.innerHeight - 160, window.innerHeight - m.clientY)); this.layout(); };
      const up = () => { grip.removeEventListener("pointermove", move); grip.removeEventListener("pointerup", up); this.remember(); };
      grip.addEventListener("pointermove", move); grip.addEventListener("pointerup", up);
    });
    root.replaceChildren(grip, h("div", { class: "panel-bar" }, this.tabs.problems, this.tabs.console, this.noteEl,
      h("span", { class: "spacer" }), this.toggle), this.body);
    this.show(this.tab);
    this.setHidden(this.hidden);
  },
  remember() { try { localStorage.setItem("gl-panel", JSON.stringify({ height: this.height, hidden: this.hidden })); } catch (e) { /* private window */ } },
  layout() {
    // The page's content ends above the panel, and a scroll into view keeps an element clear of it.
    const height = this.hidden ? 34 : this.height;
    document.getElementById("panel").style.height = height + "px";
    for (const layout of document.querySelectorAll(".layout")) layout.style.paddingBottom = (height + 8) + "px";
    document.documentElement.style.scrollPaddingBottom = (height + 8) + "px";
    document.documentElement.style.setProperty("--panel-height", height + "px");   // the System load window sits above it
  },
  setHidden(hidden) {
    this.hidden = hidden; this.body.hidden = hidden;
    this.toggle.textContent = hidden ? "▴" : "▾"; this.toggle.title = hidden ? "Show the panel" : "Hide the panel";
    this.layout(); this.remember();
  },
  show(tab) {
    this.tab = tab;
    for (const [name, button] of Object.entries(this.tabs)) button.classList.toggle("active", name === tab);
    this.list.hidden = tab !== "problems"; this.console.hidden = tab !== "console";
    if (this.hidden) this.setHidden(false);
    if (tab === "console") this.console.scrollTop = this.console.scrollHeight;
  },
  // Problems: [{mpl, line, column, message, related}] (mpl null: the folder or the run itself); `note` says where they come from.
  setProblems(problems, note) {
    this.problems = problems; this.note = note || "";
    this.count.textContent = String(problems.length);
    this.count.classList.toggle("bad", problems.length > 0);
    this.noteEl.textContent = this.note;
    const where = (p) => p.mpl ? `${p.mpl}.mpl` + (p.line ? `:${p.line}:${p.column}` : "") : (p.where || "interfaces.json");
    this.list.replaceChildren(...(problems.length ? problems.map((p, k) => h("div", { class: "problem", "data-id": `problem-${k}`,
      title: p.mpl ? "Show it in the editor" : "", onclick: () => this.onOpen && this.onOpen(p) },
      h("span", { class: "where mono" }, where(p)), " ", h("span", { class: "message" }, p.message),
      p.related ? h("a", { class: "related mono", "data-id": `problem-related-${k}`, title: `Open ${p.related.mpl}.mpl in another tab`,
        onclick: (e) => { e.stopPropagation(); this.onOpen && this.onOpen(p.related); } }, ` → ${p.related.mpl}.mpl:${p.related.line}`) : null))
      : [h("p", { class: "muted" }, "No problems.")]));
  },
  // Called with every run status: fetches the log lines written since the last call. A run that starts brings the
  // console to the front; one that ends with an error says so in the console and keeps it in front.
  async update(status) {
    if (this.fetching) return;
    if (status.state === "idle" && !this.log) {
      if (!this.console.textContent) this.console.textContent = "No run started from the GUI since it started.";
      return;
    }
    this.fetching = true;
    try {
      if (status.log && status.log !== this.log) {
        this.log = status.log; this.next = 0; this.endNoted = false;
        this.console.replaceChildren(h("span", { class: "muted" }, `${status.command || "main.py"}\nlog ${status.log}\n\n`));
      }
      if (status.state === "running" && this.lastState !== "running") this.show("console");
      const out = await api("GET", `/api/log?from=${this.next}`);
      if (out.log === this.log && out.text) {
        const atEnd = this.console.scrollTop + this.console.clientHeight >= this.console.scrollHeight - 4;
        this.next = out.next;
        const fragment = document.createDocumentFragment();
        for (const line of out.text.split("\n")) {
          if (line === "" ) { fragment.append("\n"); continue; }
          fragment.append(ERROR_LINE.test(line) ? h("span", { class: "fail" }, line) : line, "\n");
        }
        if (fragment.lastChild && fragment.lastChild.textContent === "\n" && out.text.endsWith("\n")) fragment.lastChild.remove();
        this.console.append(fragment);
        if (atEnd) this.console.scrollTop = this.console.scrollHeight;
      }
      if (status.state !== "running" && status.state !== "idle" && !this.endNoted && out.log === this.log && out.state !== "running") {
        this.endNoted = true;
        const failed = status.state === "finished" && status.exit_code !== 0;
        this.console.append(h("span", { class: failed ? "fail end" : "muted end" }, `\n— ${status.state === "stopped" ? "stopped" :
          failed ? `the run failed: exit code ${status.exit_code}; the lines in red above show where` : "finished"} after ${status.seconds} s —\n`));
        this.console.scrollTop = this.console.scrollHeight;
        if (failed) this.show("console");
      }
      this.lastState = status.state;
    } catch (e) { /* the server stopped; the next status asks again */ }
    this.fetching = false;
  },
};
