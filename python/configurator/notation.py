# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Common notation of MPLs: each MPL's notation checked and previewed, and every definition read as the books read it.

Every MPL of a folder says how it reads in common notation: the `notation`
of its entry in `interfaces.json`.  A notation gives a template for the
reading (`reads`) and may give one for the negated reading (`negated`;
otherwise the reading is negated as ¬(…)).  A reading that depends on the
value of one slot, such as an order on + (≤) or on · (∣), names that slot
(`by`) and gives one reading per value (`cases`), and may give one for any
other value (`otherwise`).  The atomic MPLs read as fixed
(`notation_template.ATOMIC_NOTATIONS`).

The templates are written in the LaTeX subset of `notation_template`.  The
editor reads them with the proof books' renderer (`visu_helpers.ReadableForm`),
so an MPL reads in the editor exactly as in the books: the previews as
Unicode text, each definition after Compile (`definition_reading`) in the
books' layout — its own reading, :⟺, and its body with ∀ and ∃, every part
of a conjunction and every premise on a line of its own in brackets.
"""

import notation_template
import visu_helpers
from notation_template import ATOMIC_NOTATIONS
from proof_export.mpl import Atom, Conjunction, Negation, iter_atoms, parse_mpl, to_mpl

# The name a lone notation is read under when it is not yet an MPL's (the editor's previews).
_LONE = "_"


def check_notation(notation, slots):
    """@brief The problems of one MPL's notation.

    @details
    A notation is a dict with `reads` (and optionally `negated`), or with
    `by` (a slot), `cases` (slot value -> such a dict) and optionally
    `otherwise`.  Every template must read (`notation_template.parse`):
    known commands, slots of the MPL, closed braces, scripts that have
    Unicode forms, products with their bounds and their term.

    @param notation The notation as `interfaces.json` holds it.
    @param slots The MPL's slot names in order.
    @return A list of problem messages, empty for a notation that reads.
    """
    problems = []
    if not isinstance(notation, dict):
        return ["the notation must be an object with reads (and negated), or with by and cases"]
    if "by" in notation:
        unknown = set(notation) - {"by", "cases", "otherwise"}
        if notation["by"] not in slots:
            problems.append(f"by names {notation['by']!r}, which is not a slot ({', '.join(slots)})")
        if not isinstance(notation.get("cases"), dict) or not notation["cases"]:
            return problems + ["a notation by a slot needs cases: one reading per value of the slot"]
    else:
        unknown = set(notation) - {"reads", "negated"}
    if unknown:
        problems.append(f"unknown key{'s' if len(unknown) > 1 else ''} {', '.join(sorted(unknown))}")
    for label, reading in notation_template.readings(notation):
        where = f"{label}: " if label else ""
        if not isinstance(reading, dict) or not isinstance(reading.get("reads"), str) or not reading["reads"].strip():
            problems.append(f"{where}reads is missing: how the MPL reads in common notation")
            continue
        for key in ("reads", "negated"):
            if key in reading:
                problems += [f"{where}{key}: {p}" for p in notation_template.parse(reading[key], slots)[1]]
        extra = set(reading) - {"reads", "negated"}
        if label and extra:   # a notation of one reading had its keys checked above
            problems.append(f"{where}unknown key{'s' if len(extra) > 1 else ''} {', '.join(sorted(extra))}")
    return problems


def reading(notation, slots, arguments, negated=False, as_html=False):
    """@brief An atom in common notation: its MPL's notation read with the atom's arguments.

    @param notation The MPL's notation (checked by `check_notation`).
    @param slots The MPL's slot names in order.
    @param arguments The atom's arguments, one per slot.
    @param negated True for the negated atom: its `negated` template, else ¬(reading).
    @param as_html True for the books' HTML (stacked bounds, subscripts, units), False for Unicode text.
    @return The reading, or None when the notation reads by a slot whose value has no case and no otherwise reading.
    """
    chosen = notation_template.choose(notation, dict(zip(slots, arguments)))
    if chosen is None:
        return None
    form = visu_helpers.ReadableForm({}, {}, visu_helpers.reading_notations([(_LONE, slots, chosen)]))
    return form.atom_reading(_LONE, arguments, negated, as_html=as_html)


def preview(notation, slots):
    """@brief An MPL's notation read on its own slots, for the editor while it is written.

    @param notation The notation as the page holds it.
    @param slots The MPL's slot names.
    @return A dict with `problems` and, when there are none, `readings`: (label, reads, negated) per reading, the
        readings in the books' HTML layout (a product's bounds stacked under and over its sign).
    """
    problems = check_notation(notation, slots)
    if problems:
        return {"problems": problems, "readings": []}
    return {"problems": [], "readings": [
        {"label": label, "reads": reading(chosen, slots, slots, as_html=True),
         "negated": reading(chosen, slots, slots, negated=True, as_html=True)}
        for label, chosen in notation_template.readings(notation)]}


def atomic_readings():
    """@brief Read-only examples of the built-in atomic expressions.

    @details Render both positive and negated forms through the same atomic
    notation templates as the proof books. Explicit symbolic arguments keep
    interface slot numbers from looking like mathematical constants. The
    binary-operation example covers addition, multiplication and a general
    operator. These examples are display data, never saved interface edits.

    @return Atomic name to examples containing MPL, common and negated HTML.
    @invariant Every built-in atomic notation has examples and every example reads.
    """
    samples = {"in": [("x", "X")], "=": [("a", "b")], "in2": [("x", "y", "f")],
               "in3": [("a", "b", "c", "+"), ("a", "b", "c", "*"), ("a", "b", "c", "g")]}
    assert set(samples) == set(ATOMIC_NOTATIONS), "missing atomic notation example"
    result = {}
    for name, examples in samples.items():
        result[name] = []
        for arguments in examples:
            positive = reading(ATOMIC_NOTATIONS[name], notation_template.ATOMIC_SLOTS[name], arguments, as_html=True)
            negative = reading(ATOMIC_NOTATIONS[name], notation_template.ATOMIC_SLOTS[name], arguments, negated=True, as_html=True)
            assert positive is not None and negative is not None, "atomic example has no reading"
            result[name].append({"mpl": f"({name}[{','.join(arguments)}])", "reads": positive, "negated": negative})
    return result


def heads(expression):
    """@brief The MPL names the atoms of a formula use.

    @param expression A `proof_export.mpl` expression.
    @return The set of atom heads.
    """
    return {atom.head for atom in iter_atoms(expression)}


def uncovered(expression, notations, slots):
    """@brief The atoms of a formula whose MPL reads by a slot value its notation has no reading for.

    @param expression A `proof_export.mpl` expression.
    @param notations Dict MPL name -> notation for every MPL the formula uses.
    @param slots Dict MPL name -> slot names for the same MPLs.
    @return A list of (MPL, slot, value), in the order of the text, each once.
    """
    found = []
    for atom in iter_atoms(expression):
        values = dict(zip(slots[atom.head], atom.arguments))
        if notation_template.choose(notations[atom.head], values) is None:
            entry = (atom.head, notations[atom.head]["by"], values[notations[atom.head]["by"]])
            if entry not in found:
                found.append(entry)
    return found


def definition_reading(name, parameters, tree, notations, slots):
    """@brief An MPL's definition in common notation, laid out as the proof books lay out a formula.

    @details "Its reading :⟺ its body": the head through the MPL's own
    notation, the body through the books' renderer in structured HTML
    (`visu_helpers.ReadableForm`): ∀ and ∃ for its implications and
    existences, each conjunct, each alternative and each premise on a line of its own in
    brackets, variables that a premise defines substituted, every atom
    through the notation of its MPL.

    @param name The MPL's name.
    @param parameters Its parameters (line 1).
    @param tree The parse tree of its body (`proof_export.mpl` nodes).
    @param notations Dict MPL name -> notation (checked) for this MPL and every MPL it uses; the atomic MPLs need none.
    @param slots Dict MPL name -> slot names for the same MPLs.
    @return A pair (HTML, uncovered): the reading, or None when an atom's MPL reads by a slot value its notation has
        no case for; and those atoms as (MPL, slot, value).
    """
    missing = uncovered(tree, {**ATOMIC_NOTATIONS, **notations}, {**notation_template.ATOMIC_SLOTS, **slots})
    if missing:
        return None, missing
    form = visu_helpers.ReadableForm({}, {}, visu_helpers.reading_notations(
        (mpl, slots[mpl], notation) for mpl, notation in notations.items() if mpl not in ATOMIC_NOTATIONS),
        structured_implications=True)
    head = form.atom_reading(name, parameters, as_html=True)
    return f"{head} :⟺ {form.formula(to_mpl(tree), as_html=True)}", []


def conjecture_readings(rows, notations, slots):
    """@brief Supplied conjectures in common notation, as the proof books title a theorem.

    @details The theorem caption of the books' structured HTML
    (`visu_helpers.ReadableForm.theorem`): the anchor premise dropped,
    variables that a premise defines substituted, the remaining premises
    stacked before ⇒ and the conclusion; every atom through the notation of
    its MPL, every variable by the name the conjecture gives it, so the
    anchor's slots read as the constants they are when they carry the
    anchor's own slot names (N as ℕ, i0 as 0).  A conjecture with an atom
    whose MPL reads by a slot value its notation has no case for (such as
    `preorder` with an operation named otherwise than + or *) is not read.

    @param rows The conjectures, whitespace-free with named variables, each binding every variable.
    @param notations Dict MPL name -> notation (checked) for every MPL the conjectures use, the atomic MPLs included.
    @param slots Dict MPL name -> slot names for the same MPLs.
    @return One pair per conjecture: the reading (HTML), or None; and the atoms without a reading as
        (MPL, slot, value), as `uncovered` gives them.
    """
    form = visu_helpers.ReadableForm({}, {}, visu_helpers.reading_notations(
        (mpl, slots[mpl], notation) for mpl, notation in notations.items() if mpl not in ATOMIC_NOTATIONS),
        structured_implications=True)
    readings = []
    for row in rows:
        expression = parse_mpl(row)
        missing = uncovered(expression, notations, slots)
        readings.append((None, missing) if missing else (form.theorem(row, as_html=True), []))
    return readings
