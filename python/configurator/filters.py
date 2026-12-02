# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Compile a batch's conjecture filters, set by clicking, into its config lists.

The conjecturer rejects a generated conjecture when any regular expression of
`patterns_to_exclude` matches it (`std::regex_search`, ECMAScript grammar),
and earlier, on the chain of atoms before the anchor is attached, when it
breaks `prohibited_combinations`, `prohibited_heads` or `only_in_head`.  The
regular expressions are written against the conjecture as the conjecturer
renders it:

    (>[1,..,K](Anchor[1,..,K])(>[..](P1[..])(>[..](P2[..])(Head[..]))))

Numbers 1..K are the anchor's slots in order (for AnchorGauss 1=N, 2=0,
3=successor, 4=+, 5=*, 6=1, 7=2, 8=identity); larger numbers are the
conjecture's own variables.  A human never writes these expressions: the GUI
stores rules in words and this module compiles them.  Rule kinds:

* slot rules: a slot of an MPL never takes some anchor values, only takes
  some anchor values, must differ from another slot of the same atom,
  holds the same object in every atom of the MPL in one conjecture, or takes
  some anchor values in a conclusion only when every premise is a typing
  premise (in);
* group limits: at most N atoms from a group of MPLs;
* restated conclusions: a concluding atom may not repeat a premise atom of the
  same MPL with only its last slot changed;
* nested terms: the result of one atom of an MPL may not be an argument of
  another atom of the same MPL;
* the two-equation policy: when a conjecture holds two positive equations,
  it may not contain some MPLs, its first equation may not use some values,
  and an equation conclusion must start with some value;
* conclusion rules and the combination matrix, which compile to the
  name lists.

One MPL's slot rules compile to one expression: an alternation with one branch
per restricted slot, from the first restricted slot to the last, the slots
outside written as plain numbers.
"""

from configurator import model

DIGITS = r"\d+"
# The keys a batch's filter record and its parts may hold (`model.check_known_keys`).
FILTER_KEYS = ("slots", "restated", "unnested", "group_limits", "equalities", "only_conclusion",
               "never_conclusion", "forbidden_pairs")
SLOT_RULE_KEYS = ("never", "only", "differs", "never_negated", "uniform", "conclusion_from_in")
GROUP_LIMIT_KEYS = ("max", "mpls")
EQUALITY_KEYS = ("forbid", "first_avoids", "conclusion_first")

# The filters tab's explanations, each with examples in the notation of `catalog.NOTATION`
# (a + b = c is in3[a,b,c,+], s(x) = y is in2[x,y,s], ...; premises ⇒ conclusion).
HELP = {
    "slots": {
        "text": "Click a slot to say which anchor values it may take. 'Never' rejects every conjecture in which this "
                "MPL has one of the chosen values in the slot; 'only' rejects every other value, the conjecture's "
                "own variables included. 'Never when negated' rejects only the negated atom, ¬(…), with one of the "
                "chosen values in the slot; the positive atom stays allowed. 'Must differ from' rejects the atom "
                "when two of its slots hold the same object. 'Same in every atom' rejects a conjecture in which two "
                "atoms of the MPL hold different objects in the slot. 'As conclusion only from in' rejects a "
                "conjecture whose conclusion holds one of the chosen values in the slot, unless every premise is a "
                "typing premise (in), and every conjecture with one of them in a premise.",
        "examples": [
            "in3, slot 1 never 0: 0 + b = c and 0 · b = c are rejected; a + b = c is kept.",
            "in2, slot 3 never identity: id(x) = y is rejected; s(x) = y is kept.",
            "in3, slot 4 only +: a · b = c is rejected. in3, slot 2 only 1: a + 1 = c is kept, "
            "a + b = c is rejected (b is a variable, not 1).",
            "preorder, slot n never 0, 1, 2 when negated: ¬(0 ≤ a), ¬(1 ≤ a) and ¬(2 ≤ a) are rejected, and so are "
            "¬(0 | a), ¬(1 | a) and ¬(2 | a), preorder over ·; 1 ≤ a and ¬(a ≤ b) are kept.",
            "fXY, slot Y must differ from X: f: X → X is rejected; f: X → N is kept.",
            "in3, slot 4 the same in every atom: a + b = c, d · e = c, b ≤ d ⇒ e ≤ a is rejected (a sum beside a "
            "product); a · b = c, d · b = e, a ≤ d ⇒ c ≤ e is kept (two products), and so is every conjecture with "
            "one in3 atom.",
            "preorder, slot n as conclusion only from in, value 0: a + b = c ⇒ 0 ≤ c and 1 ≤ a ⇒ 0 ≤ a are rejected "
            "(0 ≤ x holds for every number, so a premise that already speaks of x adds nothing), and so is "
            "a + b = c, 0 ≤ a ⇒ a ≤ c (as a premise 0 ≤ a says only that a is a number, as a ∈ N does); "
            "a ∈ N ⇒ 0 ≤ a and a + b = c ⇒ a ≤ c are kept.",
        ]},
    "group_limits": {
        "text": "Rejects conjectures with more than the given number of atoms from the group, counting premises and "
                "conclusion; atoms of different MPLs of the group count together.",
        "examples": [
            "At most 3 from in3: the associativity conjecture a + b = c, c + d = e, b + d = f ⇒ a + f = e is "
            "rejected (four atoms); a + b = c ⇒ b + a = c is kept (two).",
            "At most 2 from in2 and in3: s(a) = b, a + b = c ⇒ b + a = c is rejected (one in2 and two in3 atoms).",
        ]},
    "restated": {
        "text": "Rejects a conclusion that repeats a premise of the same MPL with only its last slot changed. It suits "
                "MPLs whose last slot is their result, such as interval, where n and m fix M = [n, m].",
        "examples": [
            "interval: M = [0, n], … ⇒ K = [0, n] is rejected (it only says K = M); "
            "M = [0, n], K = [0, n] ⇒ n ∈ K is kept (its conclusion is no interval).",
            "On = it would also reject transitivity: a = b, b = c ⇒ a = c repeats a = b with c for b.",
        ]},
    "unnested": {
        "text": "Rejects a conjecture in which the result of one atom of the MPL is an argument of another atom of the "
                "same MPL, so the MPL builds no nested term. Two terms side by side, or two terms with the same "
                "value, stay allowed. The MPLs offered are those with a result slot.",
        "examples": [
            "in3: a + b = c, c + d = e ⇒ a ≤ e is rejected (it reads a ≤ (a + b) + d: the sum c is an argument of "
            "the second sum); a · b = c, c · b = e, e < a ⇒ b ≤ a is rejected the same way ((a · b) · b < a ⇒ b ≤ a).",
            "in3: a + b = c, d + b = e, a ≤ d ⇒ c ≤ e is kept (two sums side by side); "
            "a + b = c, d + e = c, b ≤ d ⇒ e ≤ a is kept (two sums with one value).",
        ]},
    "equalities": {
        "text": "Acts on conjectures whose first two equations are not negated, such as the cancellation shape "
                "a + b = c, b = c ⇒ 0 = a. Conjectures with one equation, or with a ≠ b, are not affected.",
        "examples": [
            "May not contain in2: s(a) = b, b = c ⇒ 0 = c is rejected; s(a) = b, s(c) = d, b ≠ d ⇒ a ≠ c "
            "is kept (its equations are negated).",
            "First equation avoids 0 and 1: a · b = 0, 1 = b ⇒ 0 = a is rejected (its first equation, 1 = b, "
            "uses 1); a = b, b · a = 0 ⇒ 0 = b is kept.",
            "Conclusion starts with 0: a + b = c, b = c ⇒ a = c is rejected; a + b = c, b = c ⇒ 0 = a is kept.",
        ]},
    "conclusions": {
        "text": "Never as conclusion: the MPL may still be a premise. Only as conclusion: the MPL may appear at most "
                "once, and then as the conclusion. Both act on conjectures of two or more atoms.",
        "examples": [
            "in never as conclusion: a + b = c ⇒ c ∈ N is not generated; a ∈ N, 0 + a = b ⇒ a = b may be.",
            "= only as conclusion: a ∈ N, 0 + a = b ⇒ a = b may be generated; a = b, s(a) = c ⇒ s(b) = c is "
            "not (= as a premise).",
        ]},
    "pairs": {
        "text": "Each cell is one pair of MPLs. A dark cell lets the two appear in the same conjecture; a light cell "
                "keeps them apart: no generated conjecture contains both, whether as premises or as conclusion. "
                "Acts on conjectures of two or more atoms.",
        "examples": [
            "Light cell in2 with in3: s(a) = b, a + b = c ⇒ … is never generated; s(a) = b ⇒ … and "
            "a + b = c ⇒ … still are.",
            "Dark cell = with in3: a + b = c, b = c ⇒ 0 = a may be generated.",
        ]},
    "no_generation": {
        "text": "This batch does not generate conjectures, so its filters have no effect.",
        "examples": ["FTA2: it proves only the conjectures of its supplied file."]},
}

_TWO_EQUATIONS = r"[^=]*[^!]\(=\[[^=]*[^!]\(=\["


def _escape_name(name):
    """@brief Escape an MPL name for use inside a regular expression."""
    return "".join("\\" + c if c in r"\.^$|?*+()[]{}" else c for c in name)


def value_class(numbers):
    """@brief Regular expression matching exactly one of the given argument numbers.

    @details
    Single-digit sets become a character class (`[267]`), a single number is
    written plainly, anything else is an alternation.  The caller always
    follows the class with a delimiter (`,` or `\\]`), so `2` never matches
    the number 12 or 21.

    @param numbers Sorted list of distinct positive integers.
    @return The expression text.
    """
    assert numbers and numbers == sorted(set(numbers)), numbers
    if len(numbers) == 1:
        return str(numbers[0])
    if all(n < 10 for n in numbers):
        return "[" + "".join(str(n) for n in numbers) + "]"
    return "(?:" + "|".join(str(n) for n in numbers) + ")"


def slot_violation(rule, numbers, last):
    """@brief Expression for one argument that breaks a slot rule.

    @param rule Dict with `never` or `only` (list of anchor value names).
    @param numbers Anchor value name -> argument number.
    @param last True when the slot is the atom's last argument.
    @return The expression text matching exactly the violating arguments.
    """
    assert ("never" in rule) != ("only" in rule), f"a slot rule is either never or only: {rule}"
    if "never" in rule:
        return value_class(sorted(numbers[v] for v in rule["never"]))
    delimiter = r"\]" if last else ","
    return "".join(f"(?!{n}{delimiter})" for n in sorted(numbers[v] for v in rule["only"])) + DIGITS


def compile_slot_rules(name, arg_names, rules, numbers):
    """@brief One expression rejecting every atom of MPL `name` that breaks one of its slot value rules.

    @param name The MPL name.
    @param arg_names The MPL's argument names in slot order.
    @param rules Dict argument name -> rule dict (`never` / `only`; `differs` is compiled separately).
    @param numbers Anchor value name -> argument number.
    @return The expression, or None when no slot has a value rule.
    """
    restricted = [k for k, a in enumerate(arg_names) if any(m in rules.get(a, {}) for m in ("never", "only"))]
    if not restricted:
        return None
    first, last = restricted[0], restricted[-1]
    branches = []
    for k in restricted:
        parts = [DIGITS] * (last - first + 1)
        value_rule = {m: rules[arg_names[k]][m] for m in ("never", "only") if m in rules[arg_names[k]]}
        parts[k - first] = slot_violation(value_rule, numbers, k == len(arg_names) - 1)
        branches.append(",".join(parts))
    group = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
    prefix = "".join(DIGITS + "," for _ in range(first))
    suffix = "".join("," + DIGITS for _ in range(len(arg_names) - 1 - last))
    return r"\(" + _escape_name(name) + r"\[" + prefix + group + suffix + r"\]\)"


def slot_values_of(arg_names, rules, numbers):
    """@brief The slot value rules of one MPL in the form the conjecturer's anchor step reads.

    @details
    The same "never" and "only" rules that `compile_slot_rules` compiles into
    one exclusion pattern, written per slot: the conjecturer's anchor step
    assigns anchor values to a chain's open arguments and assigns only those
    the slots admit, so it does not build the candidates the pattern would
    reject; the pattern still checks every finished conjecture. Slots count
    from one, as the compiled config's `definition_sets` keys; values are
    anchor argument numbers, the numbering of the patterns.

    @param arg_names The MPL's argument names in slot order.
    @param rules Dict argument name -> rule dict (`never` / `only`; other kinds are not read).
    @param numbers Anchor value name -> argument number.
    @return Dict slot number (string) -> {"never": [numbers]} or {"only": [numbers]}, ascending; empty when the MPL has
        no value rule.
    """
    values = {}
    for k, arg in enumerate(arg_names, start=1):
        rule = rules.get(arg, {})
        assert not ("never" in rule and "only" in rule), f"a slot rule is either never or only: {rule}"
        for kind in ("never", "only"):
            if kind in rule:
                values[str(k)] = {kind: sorted(numbers[v] for v in rule[kind])}
    return values


def compile_negated_slot_rules(name, arg_names, rules, numbers):
    """@brief One expression rejecting every negated atom of MPL `name` that holds a value its slots bar when negated.

    @details
    The "Never when negated" row of a slot: the negated atom `!(name[...])`
    with one of the chosen anchor values in that slot is rejected, the
    positive atom stays allowed. Slots act independently, as for "never":
    one branch per slot with chosen values, from the first such slot to the
    last. The leading `!` makes the expression match negated atoms only;
    the conjecturer checks the exclusion patterns on the negated variants it
    builds too (relation rule 2, D-705).

    @param name The MPL name.
    @param arg_names The MPL's argument names in slot order.
    @param rules Dict argument name -> rule dict; only `never_negated` is read.
    @param numbers Anchor value name -> argument number.
    @return The expression, or None when no slot has a `never_negated` value.
    """
    restricted = [k for k, a in enumerate(arg_names) if rules.get(a, {}).get("never_negated")]
    if not restricted:
        return None
    first, last = restricted[0], restricted[-1]
    branches = []
    for k in restricted:
        parts = [DIGITS] * (last - first + 1)
        parts[k - first] = value_class(sorted(numbers[v] for v in rules[arg_names[k]]["never_negated"]))
        branches.append(",".join(parts))
    group = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
    prefix = "".join(DIGITS + "," for _ in range(first))
    suffix = "".join("," + DIGITS for _ in range(len(arg_names) - 1 - last))
    return r"!\(" + _escape_name(name) + r"\[" + prefix + group + suffix + r"\]\)"


def compile_typing_conclusion_rules(name, arg_names, rules, numbers, others):
    """@brief One expression rejecting an atom of MPL `name` with a chosen value in a slot as a premise, or as the
    conclusion beside a premise that is no typing premise.

    @details
    The "As conclusion only from in" row of a slot. A statement such as
    0 ≤ x holds for every number, so it is concluded from the typing premise
    alone: a conjecture whose conclusion is an atom of `name` with one of the
    chosen anchor values in that slot is rejected when one of its premises is
    an atom of another kind than `in`. As a premise the statement says only
    that its variable is a number, which `in` says (or another premise
    already says), so a conjecture with such an atom among its premises
    (either sign) is rejected too. The expression has two branches: the atom
    followed by a further element of the chain (a premise), and a
    premise atom of one of `others` (either sign) followed by the atom as the
    conjecture's last atom; the anchor atom is none of `others`. Slots act
    independently: one alternative per slot with chosen values, from the first
    such slot to the last.

    @param name The MPL name.
    @param arg_names The MPL's argument names in slot order.
    @param rules Dict argument name -> rule dict; only `conclusion_from_in` is read.
    @param numbers Anchor value name -> argument number.
    @param others The names of the MPLs the batch generates other than `in`, in batch order.
    @return The expression, or None when no slot has a `conclusion_from_in` value. Without `others` only the premise
        branch remains.
    """
    restricted = [k for k, a in enumerate(arg_names) if rules.get(a, {}).get("conclusion_from_in")]
    if not restricted:
        return None
    assert "in" not in others, "a typing premise is no other premise"
    first, last = restricted[0], restricted[-1]
    branches = []
    for k in restricted:
        parts = [DIGITS] * (last - first + 1)
        parts[k - first] = value_class(sorted(numbers[v] for v in rules[arg_names[k]]["conclusion_from_in"]))
        branches.append(",".join(parts))
    group = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
    prefix = "".join(DIGITS + "," for _ in range(first))
    suffix = "".join("," + DIGITS for _ in range(len(arg_names) - 1 - last))
    atom = r"\(" + _escape_name(name) + r"\[" + prefix + group + suffix + r"\]\)"
    as_premise = atom + r"!?\("
    if not others:
        return as_premise
    premise = r"\((?:" + "|".join(_escape_name(n) for n in others) + r")\[[^\]]*\]\)"
    return "(?:" + as_premise + "|" + premise + ".*" + atom + r"\)*$)"


def compile_differs(name, arg_names, slot, other):
    """@brief Expression rejecting an atom of `name` whose slots `slot` and `other` hold the same object.

    @param name The MPL name.
    @param arg_names The MPL's argument names in slot order.
    @param slot Argument name that must differ from `other`.
    @param other The other argument name.
    @return The expression (one back-reference).
    """
    a, b = sorted((arg_names.index(slot), arg_names.index(other)))
    assert a != b, f"{name}: a slot cannot differ from itself"
    parts = []
    for k in range(len(arg_names)):
        if k == a:
            parts.append(r"([^,\]]+)")
        elif k == b:
            parts.append(r"\1")
        else:
            parts.append(r"[^,\]]+")
    return r"\(" + _escape_name(name) + r"\[" + ",".join(parts) + r"\]\)"


def compile_uniform(name, arg_names, slot):
    """@brief Expression rejecting a conjecture in which two atoms of `name` hold different objects in `slot`.

    @details
    The first atom's slot is captured; a later atom of the MPL whose slot does
    not repeat it matches (a negative lookahead up to the slot's end, so only
    the whole number counts).  A conjecture with one atom of the MPL never
    matches.

    @param name The MPL name.
    @param arg_names The MPL's argument names in slot order.
    @param slot The argument name that every atom of the MPL must fill alike.
    @return The expression (one back-reference).
    """
    k = arg_names.index(slot)
    any_slot = r"[^,\]]+"
    end = r"\]" if k == len(arg_names) - 1 else ","
    first = ",".join(r"([^,\]]+)" if i == k else any_slot for i in range(len(arg_names)))
    later = ",".join(r"(?!\1" + end + ")" + any_slot if i == k else any_slot for i in range(len(arg_names)))
    escaped = _escape_name(name)
    return r"\(" + escaped + r"\[" + first + r"\]\).*\(" + escaped + r"\[" + later + r"\]\)"


def compile_group_limit(limit):
    """@brief Expression rejecting conjectures with more than `max` atoms from the group.

    @param limit Dict with `max` (int >= 1) and `mpls` (ordered names).
    @return The expression.
    """
    assert limit["max"] >= 1 and limit["mpls"], limit
    names = "|".join(_escape_name(n) for n in limit["mpls"])
    return r"(?:\((?:" + names + r")\[[^\]]*\]\).*?){" + str(limit["max"] + 1) + "}"


def compile_restated(name, arity):
    """@brief Expression rejecting a conclusion that repeats a premise of `name` except in its last slot.

    @param name The MPL name.
    @param arity Its number of arguments (at least 2).
    @return The expression (the second atom must be the conjecture's last atom).
    """
    assert arity >= 2, name
    captured = ",".join(["([^,]+)"] * (arity - 1) + [r"([^,\]]+)"])
    repeated = ",".join([f"\\{k}" for k in range(1, arity)] + [f"(?!\\{arity}\\])[^,\\]]+"])
    escaped = _escape_name(name)
    return r".*\(" + escaped + r"\[" + captured + r"\]\).*\(" + escaped + r"\[" + repeated + r"\]\)\)*$"


def nestable_slots(args):
    """@brief The result slot and the argument slots of an MPL that can build a nested term.

    @details
    An MPL nests when the result of one of its atoms can be an argument of
    another: it has exactly one slot of role `output`, and at least one slot of
    role `input` of the output's type.

    @param args The MPL's interface arguments in slot order (`name`, `type`, `role`).
    @return A pair (position of the output slot, positions of the input slots of its type), positions from 0;
        None when the MPL has no single output slot or no input slot of its type.
    """
    outputs = [k for k, a in enumerate(args) if a.get("role") == "output"]
    if len(outputs) != 1:
        return None
    inputs = [k for k, a in enumerate(args) if a.get("role") == "input" and a.get("type") == args[outputs[0]].get("type")]
    return (outputs[0], inputs) if inputs else None


def compile_unnested(name, args):
    """@brief Expression rejecting a conjecture in which the result of one atom of `name` is an argument of another.

    @details
    One alternation with a branch per order of the two atoms in the text and
    per argument slot: the atom producing the result first (its output slot
    captured, repeated in an input slot of a later atom), or the atom taking
    it first (the input slot captured, repeated in the output slot of a later
    atom).  Every branch owns its capturing group, so a group outside the
    matching branch is never referenced.  A captured slot ends at the next
    comma or bracket, so the repeat matches whole numbers only.  Two atoms
    with the same result (two terms with one value) and two atoms sharing an
    argument (two terms side by side) are not matched.

    @param name The MPL name.
    @param args Its interface arguments in slot order (`name`, `type`, `role`).
    @return The expression.
    @invariant The MPL can nest (`nestable_slots`); otherwise this asserts.
    """
    slots = nestable_slots(args)
    assert slots is not None, f"{name} has no result slot that one of its argument slots could take"
    output, inputs = slots
    escaped, any_slot, captured = _escape_name(name), r"[^,\]]+", r"([^,\]]+)"

    def atom(special, text):
        return r"\(" + escaped + r"\[" + ",".join(text if k == special else any_slot for k in range(len(args))) + r"\]\)"

    branches, group = [], 0
    for k in inputs:        # the producing atom first
        group += 1
        branches.append(atom(output, captured) + ".*" + atom(k, f"\\{group}"))
    for k in inputs:        # the taking atom first
        group += 1
        branches.append(atom(k, captured) + ".*" + atom(output, f"\\{group}"))
    return "(?:" + "|".join(branches) + ")"


def compile_equalities(rule, numbers):
    """@brief Expressions of the two-equation policy.

    @details
    "Two positive equations" means: the first two equation atoms of the
    conjecture are positive.  The character `=` occurs only inside equation
    atoms, so `[^=]*` hops from one equation to the next in one linear scan.

    @param rule Dict with optional `forbid` (MPL names), `first_avoids` and
        `conclusion_first` (anchor value names).
    @param numbers Anchor value name -> argument number.
    @return List of expressions.
    """
    patterns = []
    if rule.get("forbid"):
        names = rule["forbid"]
        alternatives = _escape_name(names[0]) if len(names) == 1 else \
            "(?:" + "|".join(_escape_name(n) for n in names) + ")"
        patterns.append(r"^(?=" + _TWO_EQUATIONS + r").*\(" + alternatives + r"\[")
    if rule.get("conclusion_first"):
        guards = "".join(f"(?!{n},)" for n in sorted(numbers[v] for v in rule["conclusion_first"]))
        patterns.append("^" + _TWO_EQUATIONS + guards + r"[0-9]+,[0-9]+\]\)+$")
    if rule.get("first_avoids"):
        values = value_class(sorted(numbers[v] for v in rule["first_avoids"]))
        patterns.append(r"^(?=" + _TWO_EQUATIONS + r")[^=]*\(=\[(?:" + values + r",[0-9]+\]|[0-9]+," + values + r"\])")
    return patterns


def live_rules(filters, generated):
    """@brief The filter rules of a batch that act: those on the MPLs the batch generates.

    @details
    The conjecturer, the only reader of the compiled lists, builds its
    conjectures from the MPLs the batch generates, so a rule on any other MPL
    rejects nothing (D-620: dead entries are not reproduced). The live rules
    are the slot, conclusion, restated-conclusion and nested-term rules of generated MPLs,
    each group limit over its generated MPLs (a limit with none left is
    dropped), the two-equation policy when = is generated (its forbidden MPLs
    the generated ones) and the pairs of two generated MPLs. A batch with
    generation off generates nothing, so none of its rules acts. The run file
    keeps every rule; a dead one acts again once its MPLs are generated.

    @param filters The batch's `filters` record (may be empty).
    @param generated The names of the MPLs the batch generates.
    @return A filter record in the run file's shape holding only the live rules.
    """
    gen = set(generated)
    groups = [{"max": g["max"], "mpls": [n for n in g["mpls"] if n in gen]} for g in filters.get("group_limits", [])]
    equalities = {}
    if "=" in gen:
        equalities = {key: [v for v in values if key != "forbid" or v in gen]
                      for key, values in filters.get("equalities", {}).items()}
    live = {"slots": {name: slots for name, slots in filters.get("slots", {}).items() if name in gen},
            "restated": [n for n in filters.get("restated", []) if n in gen],
            "unnested": [n for n in filters.get("unnested", []) if n in gen],
            "group_limits": [g for g in groups if g["mpls"]],
            "equalities": {key: values for key, values in equalities.items() if values},
            "never_conclusion": [n for n in filters.get("never_conclusion", []) if n in gen],
            "only_conclusion": [n for n in filters.get("only_conclusion", []) if n in gen],
            "forbidden_pairs": [p for p in filters.get("forbidden_pairs", []) if set(p) <= gen]}
    return {key: value for key, value in live.items() if value}


def compile_filters(filters, interfaces, used, anchor_args, generated):
    """@brief Compile one batch's filter rules into its config lists.

    @details
    Every rule is checked, but only the rules that act compile
    (`live_rules`): a rule on an MPL the batch does not generate (count 0, or
    generation off) compiles to nothing, since no conjecture contains that
    MPL's atoms. The run file keeps such a rule, and it compiles again once
    the MPL is generated. The compiled config therefore holds the rules the
    run page shows for the batch, and no other.

    @param filters The batch's `filters` record (may be empty).
    @param interfaces Dict MPL name -> interface (argument names in slot order).
    @param used The batch's MPL names in batch order.
    @param anchor_args The batch anchor's argument names in slot order.
    @param generated The names of the MPLs the batch generates: those with a
        count above 0, none when generation is off.
    @return A pair (dict of config keys, report dict for the GUI): the keys
        `patterns_to_exclude`, `slot_values` (the "never" / "only" slot rules
        per generated MPL and slot, `slot_values_of`), `uniform_slots` (per
        generated MPL, its "same in every atom" slots), `only_in_head`,
        `prohibited_combinations`, `prohibited_heads`; the report maps each
        rule to its compiled text.
    @invariant Rules naming an MPL outside the batch, a slot outside its MPL or
        a value outside the anchor assert; `generated` lies within `used`.
    """
    assert set(generated) <= set(used), f"generated MPLs outside the batch: {sorted(set(generated) - set(used))}"
    numbers = {name: k for k, name in enumerate(anchor_args, start=1)}
    used_set = set(used)
    patterns, report = [], {"slots": {}, "negated": {}, "differs": {}, "group_limits": [], "restated": {},
                            "unnested": {}, "uniform": {}, "from_in": {}, "equalities": []}
    slot_values, uniform_slots = {}, {}
    model.check_known_keys("conjecture filters", filters, FILTER_KEYS)

    slot_rules = filters.get("slots", {})
    assert set(slot_rules) <= used_set, f"slot rules for MPLs outside the batch: {sorted(set(slot_rules) - used_set)}"
    for name in used:
        rules = slot_rules.get(name)
        if not rules:
            continue
        arg_names = [a["name"] for a in interfaces[name]["args"]]
        assert set(rules) <= set(arg_names), f"{name}: rules for unknown slots {sorted(set(rules) - set(arg_names))}"
        for arg, rule in rules.items():
            model.check_known_keys(f"slot rule {name}.{arg}", rule, SLOT_RULE_KEYS)
        for rule in rules.values():
            for value in (rule.get("never", []) + rule.get("only", []) + rule.get("never_negated", [])
                          + rule.get("conclusion_from_in", [])):
                assert value in numbers, f"{name}: {value} is not an argument of the batch anchor"
            assert rule.get("uniform", True) is True, f"{name}: 'uniform' is either absent or true, found {rule['uniform']!r}"
        if name not in generated:
            continue
        values = slot_values_of(arg_names, rules, numbers)
        if values:
            slot_values[name] = values
        uniform = [k for k, arg in enumerate(arg_names, start=1) if rules.get(arg, {}).get("uniform")]
        if uniform:
            uniform_slots[name] = uniform
        pattern = compile_slot_rules(name, arg_names, rules, numbers)
        if pattern:
            patterns.append(pattern)
            report["slots"][name] = pattern
        pattern = compile_negated_slot_rules(name, arg_names, rules, numbers)
        if pattern:
            patterns.append(pattern)
            report["negated"][name] = pattern
        pattern = compile_typing_conclusion_rules(name, arg_names, rules, numbers,
                                                  [n for n in used if n in generated and n != "in"])
        if pattern:
            patterns.append(pattern)
            report["from_in"][name] = pattern
        for arg in arg_names:
            for other in rules.get(arg, {}).get("differs", []):
                pattern = compile_differs(name, arg_names, arg, other)
                patterns.append(pattern)
                report["differs"][f"{name}.{arg}.{other}"] = pattern
            if rules.get(arg, {}).get("uniform"):
                pattern = compile_uniform(name, arg_names, arg)
                patterns.append(pattern)
                report["uniform"][f"{name}.{arg}"] = pattern

    for name in filters.get("restated", []):
        assert name in used_set, f"restated-conclusion rule for {name}, which the batch does not use"
    for name in filters.get("unnested", []):
        assert name in used_set, f"nested-term rule for {name}, which the batch does not use"
        assert nestable_slots(interfaces[name]["args"]) is not None, \
            f"nested-term rule for {name}, which has no result slot that one of its argument slots could take"
    for limit in filters.get("group_limits", []):
        model.check_known_keys("group limit", limit, GROUP_LIMIT_KEYS)
        assert set(limit["mpls"]) <= used_set, f"group limit names MPLs outside the batch: {limit['mpls']}"
    if filters.get("equalities"):
        model.check_known_keys("two-equation policy", filters["equalities"], EQUALITY_KEYS)
        assert "=" in used_set, "the two-equation policy needs = in the batch"
        for name in filters["equalities"].get("forbid", []):
            assert name in used_set, f"two-equation policy forbids {name}, which the batch does not use"
        for value in filters["equalities"].get("first_avoids", []) + filters["equalities"].get("conclusion_first", []):
            assert value in numbers, f"{value} is not an argument of the batch anchor"
    assert set(filters.get("only_conclusion", [])) <= used_set and set(filters.get("never_conclusion", [])) <= used_set, \
        "conclusion rules name MPLs outside the batch"
    for a, b in filters.get("forbidden_pairs", []):
        assert a in used_set and b in used_set and a != b, f"forbidden pair {a}, {b} is not two MPLs of the batch"

    live = live_rules(filters, generated)
    for name in live.get("restated", []):
        pattern = compile_restated(name, len(interfaces[name]["args"]))
        patterns.append(pattern)
        report["restated"][name] = pattern
    for name in live.get("unnested", []):
        pattern = compile_unnested(name, interfaces[name]["args"])
        patterns.append(pattern)
        report["unnested"][name] = pattern
    for limit in live.get("group_limits", []):
        pattern = compile_group_limit(limit)
        patterns.append(pattern)
        report["group_limits"].append(pattern)
    if live.get("equalities"):
        for pattern in compile_equalities(live["equalities"], numbers):
            patterns.append(pattern)
            report["equalities"].append(pattern)

    only_conclusion = live.get("only_conclusion", [])
    never_conclusion = live.get("never_conclusion", [])
    pairs = live.get("forbidden_pairs", [])
    position = {name: k for k, name in enumerate(used)}
    ordered_pairs = sorted({tuple(sorted((a, b), key=position.get)) for a, b in pairs},
                           key=lambda p: (position[p[0]], position[p[1]]))
    config = {
        "patterns_to_exclude": patterns,
        "slot_values": slot_values,
        "uniform_slots": uniform_slots,
        "only_in_head": ["(" + n + "[" for n in used if n in only_conclusion],
        "prohibited_combinations": [list(p) for p in ordered_pairs],
        "prohibited_heads": [n for n in used if n in never_conclusion],
    }
    return config, report
