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
               "never_conclusion", "forbidden_pairs", "forbidden_premise_pairs", "slot_tuples",
               "allowed_producer_pairs", "producer_contains_slot", "disjoint_slot_groups", "required_premises")
SLOT_RULE_KEYS = ("never", "only", "differs", "never_negated", "uniform", "conclusion_from_in",
                  "conclusion_only_from")
CONCLUSION_ONLY_FROM_KEYS = ("values", "premises")
GROUP_LIMIT_KEYS = ("max", "mpls")
EQUALITY_KEYS = ("forbid", "first_avoids", "conclusion_first")
SLOT_TUPLE_KEYS = ("slots", "tuples")
ALLOWED_PRODUCER_PAIR_KEYS = ("slots", "allow_same", "pairs", "containment", "element_arity")
ALLOWED_PRODUCER_PAIR_CONTAINMENT = ("sub", "sup")
PRODUCER_CONTAINS_SLOT_KEYS = ("producer_slot", "value_slot", "producers", "element_arity", "coord_offset")
DISJOINT_GROUP_REQUIRED_KEYS = ("group_a", "group_b")
DISJOINT_GROUP_KEYS = ("group_a", "group_b", "propagate_a", "propagate_b")
DISJOINT_REF_KEYS = ("mpl", "slot", "when", "when_not")
DISJOINT_PROP_KEYS = ("mpl", "slots", "when", "when_not")
REQUIRED_PREMISE_KEYS = ("premise", "requires", "shared_slots", "conclusion_requires")
REQUIRED_PREMISE_ALT_KEYS = ("requires", "shared_slots")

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
    "forbidden_premise_pairs": {
        "text": "Keep two MPLs from appearing together among the premises while still allowing one as premise with the "
                "other as conclusion.",
        "examples": [
            "appendToSequence with limitSequence: appendToSequence(..., P, Q) and limitSequence(n, P, Q) never both sit "
            "as premises of the same conjecture.",
        ]},
    "slot_tuples": {
        "text": "Restrict the tuple of anchor values assigned to selected slots of an MPL to an explicit finite set.",
        "examples": [
            "EnumerationRelationSet2 over (a, b, c, d): only the listed finite relation tuples are emitted instead "
            "of the full four-slot Cartesian product.",
        ]},
    "allowed_producer_pairs": {
        "text": "Restrict the premise MPLs that define two arguments of a concluding MPL to an ordered pair list, "
                "optionally enforcing tuple-level subset or superset containment between their non-output arguments.",
        "examples": [
            "appendToSequence(n, a, f, g) over (f, g) with containment 'sub' and element_arity 2: keep only pairs "
            "where |g| = |f| + 1 and every (key, value) pair of f occurs in g, plus identical producer premises "
            "(f = g).",
        ]},
    "producer_contains_slot": {
        "text": "Require the anchor-mapped value of one head slot to appear at a chosen coordinate offset inside at "
                "least one element tuple of the premise producer feeding another head slot.",
        "examples": [
            "fold(N, s, +, op, f, n, m, p) with producer_slot f, value_slot m, element_arity 2, coord_offset 0: "
            "keep only enumerated relation premises f whose domain contains m (unconstrained for other producers).",
        ]},
    "disjoint_slot_groups": {
        "text": "Keep variables shared across two semantic slot groups disjoint within every conjecture.",
        "examples": [
            "sequence/limitSequence/appendToSequence index slots disjoint from value slots: index variables never "
            "cross into value positions or value-bearing s atoms.",
        ]},
    "required_premises": {
        "text": "Require a positive domain premise whenever a partial predicate appears among the premises (and optionally one of configured alternative domain premises when it appears as the conclusion) on the same shared slots.",
        "examples": [
            "fold premise requires sequence on (f=seq, n=n, m=m): fold(*, P, 0, a, c) & sequence(0, a, P) ... => ... "
            "stays allowed, while fold(*, P, 0, a, c) ... => ... without sequence(0, a, P) is rejected and sequence is protected from unneeded-premise stripping.",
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


def _compile_conclusion_premise_pattern(name, arg_names, restricted_values, numbers, others):
    """@brief Build a NonFinalOrAfterSetAtom regex for conclusion-only slot restrictions.

    @details
    Shared pattern builder for `conclusion_from_in` and `conclusion_only_from`:
    rejects every non-final occurrence of `name` holding one of the restricted
    anchor values in the listed slots, and rejects a concluding occurrence
    whenever any premise belongs to `others` (disallowed premise MPLs).

    @param name The MPL name.
    @param arg_names The MPL's argument names in slot order.
    @param restricted_values Sequence of `(slot_index_0based, value_names)` pairs
           ordered ascending by `slot_index_0based`.
    @param numbers Mapping from anchor value name to 1-based argument number.
    @param others Disallowed premise MPL names in batch order.
    @return Compiled regex string matching disallowed occurrences.
    """
    first, last = restricted_values[0][0], restricted_values[-1][0]
    branches = []
    for k, vals in restricted_values:
        parts = [DIGITS] * (last - first + 1)
        parts[k - first] = value_class(sorted(numbers[v] for v in vals))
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
    restricted = [(k, rules[a]["conclusion_from_in"])
                  for k, a in enumerate(arg_names) if rules.get(a, {}).get("conclusion_from_in")]
    if not restricted:
        return None
    assert "in" not in others, "a typing premise is no other premise"
    return _compile_conclusion_premise_pattern(name, arg_names, restricted, numbers, others)


def compile_conclusion_only_from_rules(name, arg_names, rules, numbers, generated):
    """@brief Build exclusion regexes for generalized `conclusion_only_from` slot rules.

    @details
    Each slot rule `{"values": [...], "premises": [...]}` allows `name` to hold
    any listed anchor value in that slot only as the conclusion when every
    premise MPL belongs to `premises`, and rejects all premise occurrences or
    conclusions accompanied by any other generated MPL. Slots sharing the same
    disallowed premise list are combined into one `NonFinalOrAfterSetAtom`
    regex.

    @param name The MPL name.
    @param arg_names The MPL's argument names in slot order.
    @param rules Dict argument name -> rule dict; reads `conclusion_only_from`.
    @param numbers Anchor value name -> argument number.
    @param generated Sequence of generated MPL names in batch order.
    @return List of compiled regex strings (empty when no slot defines `conclusion_only_from`).
    """
    grouped = {}
    for k, arg in enumerate(arg_names):
        spec = rules.get(arg, {}).get("conclusion_only_from")
        if not spec:
            continue
        allowed = set(spec["premises"])
        others = tuple(n for n in generated if n not in allowed)
        grouped.setdefault(others, []).append((k, spec["values"]))
    return [_compile_conclusion_premise_pattern(name, arg_names, restricted, numbers, list(others))
            for others, restricted in grouped.items()]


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
    live_slots = {}
    for name, slots in filters.get("slots", {}).items():
        if name not in gen:
            continue
        kept_args = {}
        for arg, rule in slots.items():
            kept_rule = dict(rule)
            if "conclusion_only_from" in kept_rule:
                cof = kept_rule["conclusion_only_from"]
                kept_rule["conclusion_only_from"] = {
                    "values": list(cof["values"]),
                    "premises": [p for p in cof["premises"] if p in gen],
                }
            if kept_rule:
                kept_args[arg] = kept_rule
        if kept_args:
            live_slots[name] = kept_args
    live_disjoint = []
    for grp in filters.get("disjoint_slot_groups", []):
        ga = [r for r in grp["group_a"] if r["mpl"] in gen]
        gb = [r for r in grp["group_b"] if r["mpl"] in gen]
        if ga and gb:
            entry = {"group_a": ga, "group_b": gb}
            for pkey in ("propagate_a", "propagate_b"):
                edges = [e for e in (grp.get(pkey) or []) if e["mpl"] in gen]
                if edges:
                    entry[pkey] = edges
            live_disjoint.append(entry)
    live = {"slots": live_slots,
            "restated": [n for n in filters.get("restated", []) if n in gen],
            "unnested": [n for n in filters.get("unnested", []) if n in gen],
            "group_limits": [g for g in groups if g["mpls"]],
            "equalities": {key: values for key, values in equalities.items() if values},
            "never_conclusion": [n for n in filters.get("never_conclusion", []) if n in gen],
            "only_conclusion": [n for n in filters.get("only_conclusion", []) if n in gen],
            "forbidden_pairs": [p for p in filters.get("forbidden_pairs", []) if set(p) <= gen],
            "forbidden_premise_pairs": [p for p in filters.get("forbidden_premise_pairs", []) if set(p) <= gen],
            "slot_tuples": {name: spec for name, spec in filters.get("slot_tuples", {}).items() if name in gen},
            "allowed_producer_pairs": {
                name: {
                    "slots": list(spec["slots"]),
                    "allow_same": bool(spec["allow_same"]),
                    "pairs": [p for p in spec["pairs"] if p[0] in gen and p[1] in gen],
                    **({"containment": spec["containment"]} if "containment" in spec else {}),
                    **({"element_arity": spec["element_arity"]} if "element_arity" in spec else {}),
                }
                for name, spec in filters.get("allowed_producer_pairs", {}).items()
                if name in gen and any(p[0] in gen and p[1] in gen for p in spec["pairs"])
            },
            "producer_contains_slot": {
                name: {
                    "producer_slot": spec["producer_slot"],
                    "value_slot": spec["value_slot"],
                    "producers": [p for p in spec["producers"] if p in gen],
                    "element_arity": spec["element_arity"],
                    "coord_offset": spec["coord_offset"],
                }
                for name, spec in filters.get("producer_contains_slot", {}).items()
                if name in gen and any(p in gen for p in spec["producers"])
            },
            "disjoint_slot_groups": live_disjoint,
            "required_premises": [
                {
                    "premise": r["premise"],
                    "requires": r["requires"],
                    "shared_slots": r["shared_slots"],
                    **({
                        "conclusion_requires": [
                            a for a in r["conclusion_requires"] if a["requires"] in gen
                        ]
                    } if any(a["requires"] in gen for a in r.get("conclusion_requires", [])) else {}),
                }
                for r in filters.get("required_premises", [])
                if r["premise"] in gen and r["requires"] in gen
            ]}
    return {key: value for key, value in live.items() if value}


def _compile_slot_tuples(slot_tuples_rules, interfaces, used_set, numbers, generated, slot_values):
    """@brief Validate and compile explicit anchor-tuple restrictions per generated MPL.

    @details
    Verifies every `filters["slot_tuples"][mpl]` entry against the batch's
    declared MPL interfaces and anchor values: `slots` is a non-empty list of
    distinct argument names belonging to `mpl`, and `tuples` is a non-empty list
    of equal-length anchor value name rows. For generated MPLs, compiles sorted
    unique 1-based slot indices and 1-based anchor argument tuples, and intersects
    each restricted column into `slot_values[mpl]` so the conjecturer's anchor
    domain search narrows to the tuple projection.

    @param slot_tuples_rules Mapping `mpl -> {"slots": [...], "tuples": [...]}`.
    @param interfaces Mapping of MPL name to interface definition.
    @param used_set Set of MPL names active in the batch.
    @param numbers Mapping from anchor value name to 1-based anchor index.
    @param generated Sequence of generated MPL names in the batch.
    @param slot_values Per-MPL compiled `slot_values` mapping updated in place.
    @return Mapping `mpl -> {"slots": [int, ...], "tuples": [[int, ...], ...]}`
            for generated MPLs.
    @invariant Unknown MPLs, unknown or duplicate slots, mismatched row lengths,
               empty tuple lists, unknown anchor values, or disjoint column
               intersections assert.
    """
    compiled = {}
    gen_set = set(generated)
    assert isinstance(slot_tuples_rules, dict), "slot_tuples must be an object of MPL names"
    for name, spec in slot_tuples_rules.items():
        assert name in used_set, f"slot_tuples for MPL outside the batch: {name}"
        model.check_known_keys(f"slot_tuples {name}", spec, SLOT_TUPLE_KEYS)
        arg_names = [a["name"] for a in interfaces[name]["args"]]
        slots = spec.get("slots")
        tuples = spec.get("tuples")
        assert isinstance(slots, list) and slots, f"{name}: slot_tuples.slots must be a non-empty list"
        assert len(set(slots)) == len(slots) and set(slots) <= set(arg_names), \
            f"{name}: invalid slot_tuples.slots {slots!r} (args {arg_names!r})"
        assert isinstance(tuples, list) and tuples, f"{name}: slot_tuples.tuples must be a non-empty list"
        for row in tuples:
            assert isinstance(row, list) and len(row) == len(slots), \
                f"{name}: slot_tuples row {row!r} must have length {len(slots)}"
            for val in row:
                assert val in numbers, f"{name}: {val!r} is not an argument of the batch anchor"
        if name not in gen_set:
            continue
        slot_nums = [arg_names.index(s) + 1 for s in slots]
        encoded_tuples = sorted({tuple(numbers[v] for v in row) for row in tuples})
        compiled[name] = {
            "slots": slot_nums,
            "tuples": [list(row) for row in encoded_tuples],
        }
        mpl_slot_values = slot_values.setdefault(name, {})
        for col_idx, slot_num in enumerate(slot_nums):
            allowed_col = sorted({row[col_idx] for row in encoded_tuples})
            slot_key = str(slot_num)
            existing = mpl_slot_values.get(slot_key)
            if existing is None:
                merged = allowed_col
            elif "only" in existing:
                allowed_set = set(existing["only"])
                merged = [v for v in allowed_col if v in allowed_set]
            else:
                forbidden_set = set(existing["never"])
                merged = [v for v in allowed_col if v not in forbidden_set]
            assert merged, f"{name}: slot {slots[col_idx]} has no allowed values after intersecting slot_tuples"
            mpl_slot_values[slot_key] = {"only": merged}
    return compiled


def _compile_allowed_producer_pairs(pair_rules, interfaces, used_set, generated):
    """@brief Validate and compile premise-producer pair rules for generated concluding MPLs.

    @details
    Verifies every `filters["allowed_producer_pairs"][head_mpl]` entry:
    `slots` names two distinct arguments of `head_mpl`, `allow_same` is a
    boolean permitting two identical producer atoms (same MPL and non-output
    arguments) beside explicit pairs, `pairs` is a non-empty list of
    two-element `[producer_a, producer_b]` lists drawn from batch MPLs, and
    the optional `containment` (`"sub"` or `"sup"`) and `element_arity`
    (positive integer dividing every producer's non-output argument count)
    appear together when configured. Only rules whose head MPL and both
    producer MPLs are generated compile.

    @param pair_rules Mapping `head_mpl -> {"slots": [a, b], "allow_same": bool, "pairs": [...], ...}`.
    @param interfaces Mapping of MPL name to interface definition.
    @param used_set Set of MPL names active in the batch.
    @param generated Sequence of generated MPL names in the batch.
    @return Mapping `head_mpl -> {"slots": [int, int], "allow_same": bool, "pairs": [[str, str], ...], ...}`
            for generated MPLs with at least one live pair (omitting
            `containment` and `element_arity` unless configured).
    @invariant Unknown MPLs, invalid slot pairs, non-boolean `allow_same`,
               malformed pairs, unpaired `containment`/`element_arity`,
               invalid containment mode, or indivisible producer arity assert.
    """
    compiled = {}
    gen_set = set(generated)
    assert isinstance(pair_rules, dict), "allowed_producer_pairs must be an object of MPL names"
    for name, spec in pair_rules.items():
        assert name in used_set, f"allowed_producer_pairs for MPL outside the batch: {name}"
        model.check_known_keys(f"allowed_producer_pairs {name}", spec, ALLOWED_PRODUCER_PAIR_KEYS)
        arg_names = [a["name"] for a in interfaces[name]["args"]]
        slots = spec.get("slots")
        allow_same = spec.get("allow_same")
        pairs = spec.get("pairs")
        assert isinstance(slots, list) and len(slots) == 2 and slots[0] != slots[1] and set(slots) <= set(arg_names), \
            f"{name}: allowed_producer_pairs.slots must name two distinct arguments of {name}, found {slots!r}"
        assert isinstance(allow_same, bool), f"{name}: allowed_producer_pairs.allow_same must be boolean"
        assert isinstance(pairs, list) and pairs, f"{name}: allowed_producer_pairs.pairs must be a non-empty list"
        for pair in pairs:
            assert isinstance(pair, list) and len(pair) == 2, f"{name}: invalid producer pair {pair!r}"
            assert pair[0] in used_set and pair[1] in used_set, \
                f"{name}: producer pair {pair!r} names an MPL outside the batch"
        has_containment = "containment" in spec
        has_element_arity = "element_arity" in spec
        assert has_containment == has_element_arity, \
            f"{name}: allowed_producer_pairs containment and element_arity must appear together"
        containment = None
        element_arity = None
        if has_containment:
            containment = spec["containment"]
            element_arity = spec["element_arity"]
            assert containment in ALLOWED_PRODUCER_PAIR_CONTAINMENT, \
                f"{name}: allowed_producer_pairs.containment must be one of {ALLOWED_PRODUCER_PAIR_CONTAINMENT!r}, found {containment!r}"
            assert isinstance(element_arity, int) and not isinstance(element_arity, bool) and element_arity >= 1, \
                f"{name}: allowed_producer_pairs.element_arity must be a positive integer, found {element_arity!r}"
            for pair in pairs:
                for prod in pair:
                    arity = len(interfaces[prod]["args"])
                    assert arity >= 1 and (arity - 1) % element_arity == 0, \
                        f"{name}: producer {prod} has {arity} arguments; non-output count {arity - 1} is not divisible by element_arity {element_arity}"
        if name not in gen_set:
            continue
        live_pairs = sorted({(p[0], p[1]) for p in pairs if p[0] in gen_set and p[1] in gen_set})
        if not live_pairs:
            continue
        entry = {
            "slots": [arg_names.index(slots[0]) + 1, arg_names.index(slots[1]) + 1],
            "allow_same": allow_same,
            "pairs": [list(p) for p in live_pairs],
        }
        if has_containment:
            entry["containment"] = containment
            entry["element_arity"] = element_arity
        compiled[name] = entry
    return compiled


def _compile_producer_contains_slot(rules, interfaces, used_set, generated):
    """@brief Validate and compile producer tuple-coordinate membership rules.

    @details
    Verifies every `filters["producer_contains_slot"][head_mpl]` entry:
    `producer_slot` and `value_slot` name two distinct arguments of `head_mpl`,
    `producers` is a non-empty list of batch MPL names whose non-output argument
    counts are divisible by `element_arity`, `element_arity` is an integer in
    `[1, 21]`, and `coord_offset` is an integer in `[0, element_arity)`. Only
    entries whose head MPL and at least one listed producer are generated
    compile, with slot names translated to 1-based slot numbers.

    @param rules Mapping `head_mpl -> {"producer_slot", "value_slot", "producers", "element_arity", "coord_offset"}`.
    @param interfaces Mapping of MPL name to interface definition.
    @param used_set Set of MPL names active in the batch.
    @param generated Sequence of generated MPL names in the batch.
    @return Mapping `head_mpl -> {"producer_slot": int, "value_slot": int, "producers": [str, ...],
            "element_arity": int, "coord_offset": int}` for live rules.
    @invariant Unknown MPLs, unknown keys, identical or unknown slots, empty or
               unknown producers, non-integer or out-of-range `element_arity` or
               `coord_offset`, or indivisible producer arities assert.
    """
    compiled = {}
    gen_set = set(generated)
    assert isinstance(rules, dict), "producer_contains_slot must be an object of MPL names"
    for name, spec in rules.items():
        assert name in used_set, f"producer_contains_slot for MPL outside the batch: {name}"
        model.check_known_keys(f"producer_contains_slot {name}", spec, PRODUCER_CONTAINS_SLOT_KEYS)
        arg_names = [a["name"] for a in interfaces[name]["args"]]
        producer_slot = spec.get("producer_slot")
        value_slot = spec.get("value_slot")
        producers = spec.get("producers")
        element_arity = spec.get("element_arity")
        coord_offset = spec.get("coord_offset")
        assert producer_slot in arg_names and value_slot in arg_names and producer_slot != value_slot, \
            f"{name}: producer_contains_slot slots must be two distinct arguments of {name}, found {producer_slot!r}, {value_slot!r}"
        assert isinstance(producers, list) and producers, \
            f"{name}: producer_contains_slot.producers must be a non-empty list"
        for prod in producers:
            assert isinstance(prod, str) and prod in used_set, \
                f"{name}: producer_contains_slot producer {prod!r} is outside the batch"
        assert isinstance(element_arity, int) and not isinstance(element_arity, bool) and 1 <= element_arity <= 21, \
            f"{name}: producer_contains_slot.element_arity must be an integer in [1, 21], found {element_arity!r}"
        assert isinstance(coord_offset, int) and not isinstance(coord_offset, bool) and 0 <= coord_offset < element_arity, \
            f"{name}: producer_contains_slot.coord_offset must be an integer in [0, {element_arity}), found {coord_offset!r}"
        for prod in producers:
            arity = len(interfaces[prod]["args"])
            assert arity >= 1 and (arity - 1) % element_arity == 0, \
                f"{name}: producer {prod} has {arity} arguments; non-output count {arity - 1} is not divisible by element_arity {element_arity}"
        if name not in gen_set:
            continue
        live_producers = sorted({p for p in producers if p in gen_set})
        if not live_producers:
            continue
        compiled[name] = {
            "producer_slot": arg_names.index(producer_slot) + 1,
            "value_slot": arg_names.index(value_slot) + 1,
            "producers": live_producers,
            "element_arity": element_arity,
            "coord_offset": coord_offset,
        }
    return compiled


def _compile_forbidden_premise_pairs(pairs, used, used_set, generated):
    """@brief Validate and compile premise-only forbidden MPL pairs.

    @details
    Verifies every entry in `filters["forbidden_premise_pairs"]` names two
    distinct MPLs of the batch, keeps pairs whose members are both generated,
    canonicalizes order by batch MPL position, and deduplicates them for the
    config's `prohibited_premise_combinations` array.

    @param pairs List of two-element `[mpl_a, mpl_b]` rules.
    @param used Ordered batch MPL names.
    @param used_set Set of batch MPL names.
    @param generated Sequence of generated MPL names in the batch.
    @return Sorted deduplicated list of `[mpl_a, mpl_b]` lists for live pairs.
    @invariant Non-list input or pairs with unknown or identical MPLs assert.
    """
    assert isinstance(pairs, list), "forbidden_premise_pairs must be a list of [a, b] pairs"
    for item in pairs:
        assert isinstance(item, list) and len(item) == 2, f"invalid forbidden_premise_pair: {item!r}"
        a, b = item
        assert a in used_set and b in used_set and a != b, \
            f"forbidden premise pair {a}, {b} is not two distinct MPLs of the batch"
    gen_set = set(generated)
    position = {name: k for k, name in enumerate(used)}
    live_pairs = sorted(
        {tuple(sorted((a, b), key=position.get)) for a, b in pairs if a in gen_set and b in gen_set},
        key=lambda p: (position[p[0]], position[p[1]]),
    )
    return [list(p) for p in live_pairs]


def _compile_disjoint_slot_groups(rules, interfaces, used_set, numbers, generated):
    """@brief Validate and compile disjoint slot-group rules into 1-based integer form.

    @details
    Verifies each entry in `filters["disjoint_slot_groups"]` holds non-empty
    `group_a` and `group_b` lists of `{"mpl", "slot", ...}` selectors plus
    optional non-empty `propagate_a` and `propagate_b` lists of
    `{"mpl", "slots": [s0, s1], ...}` symmetric propagation edges (with
    optional `"when"` and `"when_not"` anchor-value conditions). Rules whose
    live `group_a` and `group_b` (MPLs in `generated`) are both non-empty
    compile to 1-based integer slot and anchor indices for the C++ conjecturer;
    live propagation edges are included only when non-empty.

    @param rules List of disjoint-slot-group dicts from batch filters.
    @param interfaces Mapping from MPL name to interface definition.
    @param used_set Set of batch MPL names.
    @param numbers Mapping from anchor value name to 1-based anchor index.
    @param generated Sequence of generated MPL names in the batch.
    @return List of compiled rule dicts with 1-based `slot`, `slots`, `when`, `when_not`.
    @invariant Unknown MPLs, unknown or duplicate propagation slots, non-2-element
               `slots`, non-dict conditions, or unknown anchor values assert.
    """
    assert isinstance(rules, list), "disjoint_slot_groups must be a list"
    gen_set = set(generated)
    arg_index = {n: {a["name"]: k for k, a in enumerate(iface["args"], start=1)} for n, iface in interfaces.items()}

    def compile_cond(mpl, cond, kind):
        assert isinstance(cond, dict) and cond, f"{mpl}: disjoint_slot_groups.{kind} must be a non-empty object"
        pairs = []
        slots_map = arg_index[mpl]
        for sname, aval in cond.items():
            assert sname in slots_map, f"{mpl}: disjoint_slot_groups.{kind} unknown slot {sname!r}"
            assert aval in numbers, f"{mpl}: disjoint_slot_groups.{kind} unknown anchor value {aval!r}"
            pairs.append([slots_map[sname], numbers[aval]])
        return sorted(pairs)

    compiled = []
    for idx, grp in enumerate(rules):
        model.check_known_keys(f"disjoint_slot_groups[{idx}]", grp, DISJOINT_GROUP_KEYS)
        live_groups = {}
        for gkey in DISJOINT_GROUP_REQUIRED_KEYS:
            refs = grp.get(gkey)
            assert isinstance(refs, list) and refs, f"disjoint_slot_groups[{idx}].{gkey} must be a non-empty list"
            live_refs = []
            for ridx, ref in enumerate(refs):
                model.check_known_keys(f"disjoint_slot_groups[{idx}].{gkey}[{ridx}]", ref, DISJOINT_REF_KEYS)
                mpl = ref.get("mpl")
                slot = ref.get("slot")
                assert mpl in used_set, f"disjoint_slot_groups: MPL outside the batch: {mpl}"
                assert slot in arg_index[mpl], f"disjoint_slot_groups: {mpl} has no slot {slot!r}"
                out_ref = {"mpl": mpl, "slot": arg_index[mpl][slot]}
                if "when" in ref:
                    out_ref["when"] = compile_cond(mpl, ref["when"], "when")
                if "when_not" in ref:
                    out_ref["when_not"] = compile_cond(mpl, ref["when_not"], "when_not")
                if mpl in gen_set:
                    live_refs.append(out_ref)
            live_groups[gkey] = live_refs
        for pkey in ("propagate_a", "propagate_b"):
            if pkey not in grp:
                continue
            edges = grp[pkey]
            assert isinstance(edges, list) and edges, f"disjoint_slot_groups[{idx}].{pkey} must be a non-empty list"
            live_edges = []
            for eidx, edge in enumerate(edges):
                model.check_known_keys(f"disjoint_slot_groups[{idx}].{pkey}[{eidx}]", edge, DISJOINT_PROP_KEYS)
                mpl = edge.get("mpl")
                slots = edge.get("slots")
                assert mpl in used_set, f"disjoint_slot_groups: MPL outside the batch: {mpl}"
                assert isinstance(slots, list) and len(slots) == 2 and slots[0] != slots[1], \
                    f"disjoint_slot_groups[{idx}].{pkey}[{eidx}]: slots must name 2 distinct arguments of {mpl}, found {slots!r}"
                assert slots[0] in arg_index[mpl] and slots[1] in arg_index[mpl], \
                    f"disjoint_slot_groups: {mpl} has no slots {slots!r}"
                out_edge = {"mpl": mpl, "slots": [arg_index[mpl][slots[0]], arg_index[mpl][slots[1]]]}
                if "when" in edge:
                    out_edge["when"] = compile_cond(mpl, edge["when"], "when")
                if "when_not" in edge:
                    out_edge["when_not"] = compile_cond(mpl, edge["when_not"], "when_not")
                if mpl in gen_set:
                    live_edges.append(out_edge)
            if live_edges:
                live_groups[pkey] = live_edges
        if live_groups["group_a"] and live_groups["group_b"]:
            compiled.append(live_groups)
    return compiled


def _compile_required_premises(rules, interfaces, used_set, generated):
    """@brief Validate and compile required-domain-premise rules into 1-based slot pairs.

    @details
    Verifies each entry in `filters["required_premises"]` holds distinct batch
    MPL names `"premise"` and `"requires"`, a non-empty list `"shared_slots"` of
    `[premise_slot, requires_slot]` argument-name pairs without duplicates, and
    an optional non-empty list `"conclusion_requires"` of alternative
    `{"requires": "<mpl>", "shared_slots": ...}` dictionaries enforced when a
    positive `"premise"` atom appears as a conjecture conclusion. Rules whose
    `"premise"` and `"requires"` both appear in @p generated compile to
    deduplicated, canonically sorted dictionaries with 1-based slot index pairs
    `[p_idx, r_idx]` (and sorted generated `"conclusion_requires"` entries when
    present and non-empty).

    @param rules List of required-premise rule dicts from batch filters.
    @param interfaces Mapping from MPL name to interface definition.
    @param used_set Set of batch MPL names.
    @param generated Sequence of generated MPL names in the batch.
    @return Sorted deduplicated list of compiled rule dicts with 1-based `shared_slots`.
    @invariant Unknown MPLs, identical `premise` and `requires`, empty or
               malformed `shared_slots` / `conclusion_requires`, duplicate pairs,
               or unknown slot names assert.
    """
    assert isinstance(rules, list), "required_premises must be a list"
    gen_set = set(generated)
    arg_index = {n: {a["name"]: k for k, a in enumerate(iface["args"], start=1)} for n, iface in interfaces.items()}

    def compile_pairs(shared_slots, p_slots, r_slots, label):
        assert isinstance(shared_slots, list) and shared_slots, (
            f"{label}: shared_slots must be a non-empty list"
        )
        compiled_pairs = []
        seen_pairs = set()
        for pidx, pair in enumerate(shared_slots):
            assert isinstance(pair, list) and len(pair) == 2, (
                f"{label}.shared_slots[{pidx}]: must be [p_slot, r_slot], got {pair!r}"
            )
            p_slot, r_slot = pair
            assert p_slot in p_slots, f"{label}: slot {p_slot!r} not in premise MPL"
            assert r_slot in r_slots, f"{label}: slot {r_slot!r} not in requires MPL"
            key_pair = (p_slots[p_slot], r_slots[r_slot])
            assert key_pair not in seen_pairs, f"{label}: duplicate shared_slots pair {pair!r}"
            seen_pairs.add(key_pair)
            compiled_pairs.append(key_pair)
        compiled_pairs.sort()
        return compiled_pairs

    compiled = []
    seen = set()
    for idx, rule in enumerate(rules):
        model.check_known_keys(f"required_premises[{idx}]", rule, REQUIRED_PREMISE_KEYS)
        premise = rule.get("premise")
        requires = rule.get("requires")
        assert isinstance(premise, str) and premise in used_set, (
            f"required_premises[{idx}]: premise outside batch: {premise!r}"
        )
        assert isinstance(requires, str) and requires in used_set, (
            f"required_premises[{idx}]: requires outside batch: {requires!r}"
        )
        assert premise != requires, f"required_premises[{idx}]: premise and requires must differ ({premise!r})"
        p_slots = arg_index[premise]
        compiled_pairs = compile_pairs(
            rule.get("shared_slots"), p_slots, arg_index[requires], f"required_premises[{idx}]"
        )

        compiled_concl_keys = set()
        if "conclusion_requires" in rule:
            concl_rules = rule["conclusion_requires"]
            assert isinstance(concl_rules, list) and concl_rules, (
                f"required_premises[{idx}]: conclusion_requires must be a non-empty list"
            )
            for cidx, alt in enumerate(concl_rules):
                assert isinstance(alt, dict), (
                    f"required_premises[{idx}].conclusion_requires[{cidx}]: must be an object"
                )
                label = f"required_premises[{idx}].conclusion_requires[{cidx}]"
                model.check_known_keys(label, alt, REQUIRED_PREMISE_ALT_KEYS)
                alt_req = alt.get("requires")
                assert isinstance(alt_req, str) and alt_req in used_set, (
                    f"{label}: requires outside batch: {alt_req!r}"
                )
                assert alt_req != premise, (
                    f"{label}: premise and requires must differ ({premise!r})"
                )
                alt_pairs = compile_pairs(alt.get("shared_slots"), p_slots, arg_index[alt_req], label)
                if premise in gen_set and alt_req in gen_set:
                    compiled_concl_keys.add((alt_req, tuple(alt_pairs)))

        if premise in gen_set and requires in gen_set:
            concl_sorted = tuple(sorted(compiled_concl_keys))
            key = (premise, requires, tuple(compiled_pairs), concl_sorted)
            if key not in seen:
                seen.add(key)
                entry = {
                    "premise": premise,
                    "requires": requires,
                    "shared_slots": [[p, r] for p, r in compiled_pairs],
                }
                if concl_sorted:
                    entry["conclusion_requires"] = [
                        {"requires": a_req, "shared_slots": [[p, r] for p, r in a_pairs]}
                        for a_req, a_pairs in concl_sorted
                    ]
                compiled.append(entry)
    compiled.sort(key=lambda r: (
        r["premise"],
        r["requires"],
        r["shared_slots"],
        [(a["requires"], a["shared_slots"]) for a in r.get("conclusion_requires", [])],
    ))
    return compiled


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
    @param generated The names of the MPLs the batch generates or activates for
        special shapes or domains (count above 0, special_shapes on, or domain on),
        none when generation is off.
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
            if "conclusion_only_from" in rule:
                cof = rule["conclusion_only_from"]
                assert isinstance(cof, dict), f"{name}: conclusion_only_from must be an object"
                model.check_known_keys(f"conclusion_only_from {name}", cof, CONCLUSION_ONLY_FROM_KEYS)
                vals = cof.get("values")
                prems = cof.get("premises")
                assert isinstance(vals, list) and vals, f"{name}: conclusion_only_from.values must be non-empty"
                assert isinstance(prems, list), f"{name}: conclusion_only_from.premises must be a list"
                for value in vals:
                    assert value in numbers, f"{name}: {value} is not an argument of the batch anchor"
                for prem in prems:
                    assert prem in used_set, f"{name}: conclusion_only_from premise {prem} outside the batch"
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
        cof_patterns = compile_conclusion_only_from_rules(name, arg_names, rules, numbers,
                                                          [n for n in used if n in generated])
        if cof_patterns:
            patterns.extend(cof_patterns)
            report.setdefault("conclusion_only_from", {})[name] = cof_patterns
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
    compiled_slot_tuples = _compile_slot_tuples(
        filters.get("slot_tuples", {}), interfaces, used_set, numbers, generated, slot_values
    )
    compiled_allowed_pairs = _compile_allowed_producer_pairs(
        filters.get("allowed_producer_pairs", {}), interfaces, used_set, generated
    )
    compiled_producer_contains = _compile_producer_contains_slot(
        filters.get("producer_contains_slot", {}), interfaces, used_set, generated
    )
    compiled_premise_pairs = _compile_forbidden_premise_pairs(
        filters.get("forbidden_premise_pairs", []), used, used_set, generated
    )
    compiled_disjoint = _compile_disjoint_slot_groups(
        filters.get("disjoint_slot_groups", []), interfaces, used_set, numbers, generated
    )
    compiled_required = _compile_required_premises(
        filters.get("required_premises", []), interfaces, used_set, generated
    )
    config = {
        "patterns_to_exclude": patterns,
        "slot_values": slot_values,
        "uniform_slots": uniform_slots,
        "only_in_head": ["(" + n + "[" for n in used if n in only_conclusion],
        "prohibited_combinations": [list(p) for p in ordered_pairs],
        "prohibited_heads": [n for n in used if n in never_conclusion],
    }
    if compiled_premise_pairs:
        config["prohibited_premise_combinations"] = compiled_premise_pairs
        report["forbidden_premise_pairs"] = compiled_premise_pairs
    if compiled_slot_tuples:
        config["slot_tuples"] = compiled_slot_tuples
        report["slot_tuples"] = {
            name: f"{len(spec['tuples'])} tuples on slots {spec['slots']}"
            for name, spec in compiled_slot_tuples.items()
        }
    if compiled_allowed_pairs:
        config["allowed_producer_pairs"] = compiled_allowed_pairs
        report["allowed_producer_pairs"] = {
            name: (
                f"{len(spec['pairs'])} producer pairs on slots {spec['slots']}"
                + (f" ({spec['containment']}, element_arity={spec['element_arity']})"
                   if "containment" in spec else "")
            )
            for name, spec in compiled_allowed_pairs.items()
        }
    if compiled_producer_contains:
        config["producer_contains_slot"] = compiled_producer_contains
        report["producer_contains_slot"] = {
            name: (
                f"slot {spec['value_slot']} in slot {spec['producer_slot']} "
                f"({len(spec['producers'])} producers, element_arity={spec['element_arity']}, "
                f"coord_offset={spec['coord_offset']})"
            )
            for name, spec in compiled_producer_contains.items()
        }
    if compiled_disjoint:
        config["disjoint_slot_groups"] = compiled_disjoint
        report["disjoint_slot_groups"] = [
            f"{len(g['group_a'])} vs {len(g['group_b'])} slots" for g in compiled_disjoint
        ]
    if compiled_required:
        config["required_premises"] = compiled_required
        report["required_premises"] = [
            f"{r['premise']} requires {r['requires']} on {len(r['shared_slots'])} slots"
            + (f" (conclusion: {len(r['conclusion_requires'])} alternatives)" if r.get("conclusion_requires") else "")
            for r in compiled_required
        ]
    return config, report
