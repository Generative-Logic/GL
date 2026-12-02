# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""
Counterexample fact tables from the incubator's proved theorems.

The letters of `fact_variable_kinds` name the numbers. With the one letter `i`
(every incubator of run main) each number has one name, every fact is written
once, the anchor's fact once, and x = x once per number: the counterexample
filter gives two variables of a conjecture one value through copies of the
conjecture's rule (`ImplicationMultiplier::multiplyImplication` in
counterexample mode), and installs the conjecture without its anchor premise.
A one-name table takes no anchor letter (asserted).

With several letters the table carries name copies, the earlier way to give two
variables one value. The counterexample filter's request generator matches a
request only when its
normalized key equals a rule key exactly, so two different rule variables can
never bind one name and a fact row enters a request at most once. Each number
then appears under several names (i, j; i, j, k), and every fact is written in
every letter
combination of its value positions. Operator rows must contain an `i` name and
carry pairwise distinct names; an operator row whose repeated value cannot get
distinct names from the available letters (one number at three positions with
two letters) is kept in its all-i form, which the merged copies of the
conjecture rule match. An operator row whose number positions all hold one
number keeps its all-i form beside its distinct-name copies, for the merged
copies and the all-equal instances of the conjecture rules (every number
variable one number the anchor names). A batch whose configuration defines `=` also gets x = x
for every number, written under every pair of names: the names of one number
are equal. Every filter rule holds the anchor premise, whose fact takes one name
of each number the anchor names; with the incubator setting
`anchor_fact_letter` those numbers take one letter more than the others.
"""

import re
import os
import itertools
from pathlib import Path
from assertion_guard import require_assertions
from configuration_reader import batch_config_path, configuration_reader, output_folder
import expression_utils

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _get_operator_names(config):
    ops = set()
    for name in config:
        try:
            if config[name].output_args and config[name].input_args:
                ops.add(name)
        except (AttributeError, TypeError):
            pass
    return frozenset(ops)


def _get_anchor_arg_map(config):
    anchor_name = expression_utils.get_anchor_name(config)
    short_mpl = config[anchor_name].short_mpl_raw
    args = expression_utils.get_args(short_mpl)
    return {str(i + 1): arg for i, arg in enumerate(args)}


def _get_value_names(config):
    anchor_name = expression_utils.get_anchor_name(config)
    short_mpl = config[anchor_name].short_mpl_raw
    args = expression_utils.get_args(short_mpl)
    return {a for a in args if re.match(r'i\d+$', a)}


def _extract_head(theorem_str):
    # Anchor name may carry a trailing digit suffix after the AI3/AI8 split
    # (`AnchorIncubator3`, `AnchorIncubator8`) — accept digits after the first
    # alphabetic character so AI3 and AI8 theorems are recognised.
    m = re.search(r'\(Anchor[A-Za-z]\w*\[[^\]]*\]\)', theorem_str)
    if not m:
        return None, False
    rest = theorem_str[m.end():-1]
    is_neg = rest.startswith('!')
    if is_neg:
        rest = rest[1:]
    return rest, is_neg


def _replace_args(expr, arg_map):
    def replacer(match):
        content = match.group(1)
        args = content.split(',')
        new_args = [arg_map.get(a.strip(), a.strip()) for a in args]
        return '[' + ','.join(new_args) + ']'
    return re.sub(r'\[([^\]]+)\]', replacer, expr)


def _max_element_in_fact(fact):
    expr = fact[1:] if fact.startswith('!') else fact
    match = re.match(r'\(([^\[]+)\[([^\]]+)\]\)', expr)
    if not match:
        return -1
    max_val = -1
    for arg in match.group(2).split(','):
        m = re.match(r'i(\d+)$', arg)
        if m:
            max_val = max(max_val, int(m.group(1)))
    return max_val


def _reflexive_equalities(value_names, n):
    """
    @brief The equality x = x for every number of one fact table.

    @details
    The incubator's conjecturer skips x = x as a tautology, so its theorem list
    holds no positive equality. For a batch whose configuration defines `=`,
    the converter adds one raw row `(=[iK,iK])` per number K of the table;
    `_expand_with_copies` then writes it under every pair of names, so
    `(=[i2,j2])` joins `(=[i2,i2])`: different names of one number are equal.

    @param value_names The anchor's number names (`i0`, `i1`, ...).
    @param n Largest number of the table, or None for every number.
    @return The raw rows in increasing number order.
    """
    numbers = sorted(int(name[1:]) for name in value_names)
    return [f'(=[i{k},i{k}])' for k in numbers if n is None or k <= n]


def _make_anchor_with_copies(anchor_expr, value_names):
    val_to_num = {}
    for v in value_names:
        mt = re.match(r'i(\d+)$', v)
        if mt:
            val_to_num[v] = int(mt.group(1))

    def replacer(match):
        content = match.group(1)
        args = content.split(',')
        new_args = []
        for a in args:
            if a in val_to_num:
                new_args.append(f'j{val_to_num[a]}')
            else:
                new_args.append(a)
        return '[' + ','.join(new_args) + ']'

    return re.sub(r'\[([^\]]+)\]', replacer, anchor_expr)


def _anchor_numbers(anchor_expr):
    """
    @brief The numbers a main anchor names.

    @details
    The anchor writes its number arguments as `i<k>`: `(AnchorFTA[N,i0,s,+,*,i1,i2,id])`
    names 0, 1 and 2. Every counterexample-filter rule holds the anchor premise,
    and the anchor's fact binds one name of each of these numbers, so a
    conjecture's own variables have one name fewer of them than of the others.

    @param anchor_expr The main anchor's short MPL with its number names.
    @return The set of numbers the anchor names.
    @invariant An anchor that names no number asserts.
    """
    numbers = {int(m) for m in re.findall(r'\bi(\d+)\b', anchor_expr)}
    assert numbers, f"the main anchor {anchor_expr} names no number"
    return numbers


def _anchor_copy_letter(letters):
    """
    @brief The extra copy letter of the anchor's numbers.

    @details
    The letter after the last letter of the batch's copy letters: `l` after
    `i, j, k`, `k` after `i, j`. Only the numbers the main anchor names take it
    (`_expand_with_copies`), so their names match a conjecture's own variables
    as often as the names of any other number do.

    @param letters The batch's copy letters (`fact_variable_kinds`, or i, j, k when empty).
    @return The extra letter.
    @invariant A letter beyond `z`, or one the batch already uses, asserts.
    """
    letter = chr(ord(max(letters)) + 1)
    assert 'a' <= letter <= 'z' and letter not in letters, \
        f"no free copy letter after {sorted(letters)} for the anchor's numbers"
    return letter


def _expand_with_copies(raw_facts, value_names, operator_names, max_j,
                        variable_kinds=None, anchor_numbers=None, anchor_letter=None):
    """
    @brief Write every fact in every letter combination of its value positions.

    @details
    Non-operator rows take every combination. Operator rows take only the
    combinations that contain an `i` name and give pairwise distinct names;
    when none qualifies (a number at three positions with two letters, e.g.
    0+0=0), the row is kept in its all-i form. An operator row whose number
    positions all hold one number (0+0=0, 0*0=0, 1*1=1, s(x)!=x) also keeps its
    all-i form beside its distinct-name copies: a conjecture rule copy that
    names that number once at every position matches only that form. No
    letter other than `i` may occur more than `max_j` times in one row. With
    `anchor_numbers` and
    `anchor_letter`, a value position holding one of the anchor's numbers may
    also take `anchor_letter`: the anchor's fact takes one name of each anchor
    number in every filter rule, so those numbers get one copy more.

    @param raw_facts Fact rows with `i<k>` number names.
    @param value_names The anchor's number names (`i0`, `i1`, ...).
    @param operator_names MPL names with input and output arguments.
    @param max_j Most occurrences of one letter other than `i` in a row.
    @param variable_kinds The copy letters; None means i, j, k.
    @param anchor_numbers Numbers that also take `anchor_letter`, or None.
    @param anchor_letter The extra letter (`_anchor_copy_letter`), or None.
    @return The written rows in first-written order, without duplicates.
    @invariant `anchor_numbers` and `anchor_letter` are both given or both None.
    """
    assert (anchor_numbers is None) == (anchor_letter is None),         "the anchor's numbers and their extra letter come together"
    val_to_num = {}
    for v in value_names:
        mt = re.match(r'i(\d+)$', v)
        if mt:
            val_to_num[v] = int(mt.group(1))

    expanded = []
    seen = set()

    def add(atom):
        if atom not in seen:
            seen.add(atom)
            expanded.append(atom)

    for fact in raw_facts:
        is_neg = fact.startswith('!')
        expr = fact[1:] if is_neg else fact

        match = re.match(r'\(([^\[]+)\[([^\]]+)\]\)', expr)
        if not match:
            add(fact)
            continue

        name = match.group(1)
        args = match.group(2).split(',')
        is_operator = name in operator_names

        # Find value positions
        value_positions = []
        for i, arg in enumerate(args):
            if arg in val_to_num:
                value_positions.append((i, val_to_num[arg]))

        if not value_positions:
            add(fact)
            continue

        # Check if any value nums repeat
        value_nums = [vnum for _, vnum in value_positions]
        has_repeat = len(set(value_nums)) < len(value_nums)

        # Determine which positions need j-copies
        # If no repeat: only generate j-copies for elements that are in the
        # main anchor (j0, j1) — needed for anchor matching variety
        # If repeat: all elements can get j-copies to break repetition
        # All elements get j-copies — needed for cross-fact variable sharing
        # in generateEncodedRequests (j2 in P1 must match j2 in P2)
        kinds = variable_kinds if variable_kinds else ['i', 'j', 'k']
        kinds_per_pos = [kinds + [anchor_letter]
                         if anchor_numbers is not None and vnum in anchor_numbers else kinds
                         for _, vnum in value_positions]

        emitted = False
        for combo in itertools.product(*kinds_per_pos):
            new_args = list(args)
            for idx, (pos, vnum) in enumerate(value_positions):
                new_args[pos] = f'{combo[idx]}{vnum}'

            kinds_list = list(combo)

            # At least one 'i' for operators
            if is_operator and 'i' not in kinds_list:
                continue
            # Max copy count per non-i kind
            skip = False
            for k in set(kinds_list):
                if k != 'i' and kinds_list.count(k) > max_j:
                    skip = True
                    break
            if skip:
                continue

            # Distinct check: all value arg names must be unique (operators)
            if is_operator:
                value_vars = [new_args[pos] for pos, _ in value_positions]
                if len(set(value_vars)) != len(value_vars):
                    continue

            atom = f'({name}[{",".join(new_args)}])'
            if is_neg:
                atom = '!' + atom
            add(atom)
            emitted = True

        # The letters cannot give this operator row pairwise distinct names:
        # keep the true fact in its all-i form instead of dropping it. An
        # operator row whose number positions all hold one number keeps its
        # all-i form beside the distinct-name copies: a conjecture rule copy
        # that names that number once at every position (a merged copy, or an
        # all-equal instance) matches only it.
        one_number = is_operator and len(value_nums) > 1 and len(set(value_nums)) == 1
        if not emitted or one_number:
            assert is_operator, f"non-operator row {fact} produced no copy"
            add(fact)

    return expanded


def convert_incubator_theorems(tag, config_path=None, theorems_dir=None,
                                out_dir=None, main_tag=None, processed_dir=None):
    """@brief Convert a family's incubator proofs into counterexample facts.

    @details
    Read the actual first main batch's anchor and operator declarations. A
    numbered first batch keeps the family's fact filenames and incubator
    configuration, so splitting a batch does not change its fact conversion.

    @param tag Incubator family base, without a numeric batch suffix.
    @param config_path Incubator configuration, or the family's first config.
    @param theorems_dir Incubator theorem directory retained by the interface.
    @param out_dir Destination for the family's counterexample fact files;
           the run's ``simple_facts`` when omitted.
    @param main_tag Actual first main batch, or the unsuffixed family base.
    @param processed_dir The incubator's processed graph, whose
           ``global_theorem_list.txt`` names the proved facts; the run's
           ``incubator/processed_proof_graph`` when omitted.
    @return Paths of the generated counterexample fact files.
    @invariant The selected main batch belongs to the incubator family.
    """
    main_tag = tag if main_tag is None else main_tag
    assert main_tag.rstrip("0123456789") == tag, (tag, main_tag)
    if config_path is None:
        # Each tag has its big incubator batch `ConfigIncubator<tag>1.json`
        # (anchor AnchorIncubator8, AnchorIncubator11 or AnchorIncubator15) and may have an AI3
        # mirror at suffix 2 plus a rung-1 batch at suffix 3 (Gauss). The big
        # batch is loaded here because its anchor argument list (N, i0, s, +,
        # *, i1, i2, id, i3, ... up to i8 or i11) is a strict superset of the
        # AI3 9-slot list, so its arg-index -> slot-name map covers theorems
        # from every incubator batch of the tag — AI3 theorems only ever
        # reference indices 1..9 and those agree with the big mapping by
        # construction.
        config_path = batch_config_path(f"Incubator{tag}1")
    if theorems_dir is None:
        theorems_dir = output_folder("incubator/theorems")
    if out_dir is None:
        out_dir = output_folder("simple_facts")
    if processed_dir is None:
        processed_dir = output_folder("incubator/processed_proof_graph")

    config = configuration_reader(config_path)
    arg_map = _get_anchor_arg_map(config)
    value_names = _get_value_names(config)

    # Read from global theorem list (has method column) instead of theorems.txt
    # Only use 'direct' and 'incubator back reformulation' methods
    _ALLOWED_METHODS = {"single chapter proof", "incubator back reformulation"}
    gtl_path = Path(processed_dir) / "global_theorem_list.txt"
    if not gtl_path.exists():
        print(f"Warning: {gtl_path} not found.")
        return []

    raw_facts = []
    raw_seen = set()
    with open(gtl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            method = parts[1]
            if method not in _ALLOWED_METHODS:
                continue
            theorem = parts[0]
            head, is_neg = _extract_head(theorem)
            if head is None:
                continue
            # CE-filter consumes only atomic-head facts of the form
            # `(name[args])` or `!(name[args])`. Drop implications (`(>[`)
            # and conjunctions (`(&...`) — and their negations — since they
            # cannot match the byte-direct check in the prover's CE rule.
            if head.startswith('(>') or head.startswith('(&'):
                continue
            symbolic = _replace_args(head, arg_map)
            if is_neg:
                symbolic = '!' + symbolic
            if symbolic not in raw_seen:
                raw_seen.add(symbolic)
                raw_facts.append(symbolic)

    main_config_path = batch_config_path(main_tag)
    main_config = configuration_reader(main_config_path)
    operator_names = _get_operator_names(main_config)
    defines_equality = main_config.get('=') is not None
    main_anchor_name = expression_utils.get_anchor_name(main_config)
    max_j = 2
    variable_kinds = config.parameters.fact_variable_kinds or None

    main_anchor_expr = main_config[main_anchor_name].short_mpl_raw
    anchor_numbers = None
    anchor_letter = None
    if config.parameters.anchor_fact_letter:
        anchor_numbers = _anchor_numbers(main_anchor_expr)
        anchor_letter = _anchor_copy_letter(variable_kinds or ['i', 'j', 'k'])
    # A table with the one letter i names every number once: the anchor's
    # fact keeps its own names and is written once, without a copy row. The
    # counterexample filter then installs every conjecture under its anchor
    # with complete rule copies, and no fact needs a second name.
    one_name = variable_kinds == ['i']
    assert not (one_name and config.parameters.anchor_fact_letter), \
        "a one-name fact table gives the anchor's numbers no extra letter"
    anchor_with_copies = main_anchor_expr if one_name \
        else _make_anchor_with_copies(main_anchor_expr, value_names)
    # The i-version (no j-rewrite) is written alongside the j-version: the
    # counterexample filter fixes a conjecture's anchor slots to the i names
    # (slot 2 -> "i0", slot 6 -> "i1" etc.; `ceReadJoinRule` in
    # `inference/ce_fact_join.hpp`); in those names the anchor fact reads
    # (AnchorPeano[N,i0,s,+,*,i1]). See peano_filter_design_decisions.md D-rtf-2.
    anchor_i_version = main_anchor_expr

    sfp = config.parameters.simple_facts_parameters
    if not sfp:
        sfp = [None]

    os.makedirs(out_dir, exist_ok=True)
    out_paths = []

    for n in sfp:
        if n is not None:
            filtered = [f for f in raw_facts if _max_element_in_fact(f) <= n]
        else:
            filtered = raw_facts
        if defines_equality:
            filtered = filtered + _reflexive_equalities(value_names, n)

        expanded = _expand_with_copies(filtered, value_names, operator_names, max_j,
                                       variable_kinds=variable_kinds,
                                       anchor_numbers=anchor_numbers, anchor_letter=anchor_letter)

        # Equality-mirror expansion. The CE filter's contradiction check at
        # `prover.cpp::addExprToMemoryBlock` is string-direction-sensitive
        # for `(=[a, b])` — it only matches the negation against the exact
        # text in the LB's `intKnownStatements`. The incubator's conjecturer
        # enumerates only the canonical direction (e.g. `!(=[i0, i1])` but
        # not `!(=[i1, i0])`), and `_expand_with_copies` does not treat `=`
        # as an "operator" (no `output_args` for `=` in main config) so it
        # never adds the symmetric copy. Result: survivors whose head is
        # `(=[i1, i_k])` (constant on the LEFT, bound on the RIGHT) cannot
        # be refuted because `!(=[i1, i_k])` is missing from the LB.
        # This block computes the symmetric closure over `=` and `!=` facts
        # in the expanded set — adds `(=[b, a])` whenever `(=[a, b])` is
        # present and similarly for the negated form. Soundness: `=` is
        # symmetric in standard logic, so the mirror is a logical
        # consequence of the original — no new information, just the same
        # information in the form the CE-filter probe needs.
        # See peano_filter_design_decisions.md D-rtf-3.
        seen_mirror = set(expanded)
        mirrors = []
        for fact in expanded:
            m = re.match(r"^(!?)\(=\[([^,\]]+),([^,\]]+)\]\)$", fact)
            if not m:
                continue
            neg, a, b = m.group(1), m.group(2), m.group(3)
            if a == b:
                continue  # `(=[x, x])` is trivially equal to itself; no mirror needed
            mirror = f"{neg}(=[{b},{a}])"
            if mirror not in seen_mirror:
                seen_mirror.add(mirror)
                mirrors.append(mirror)
        expanded = expanded + mirrors

        suffix = f"_{n}" if n is not None else ""
        out_path = os.path.join(out_dir, f"simple_facts_{tag.lower()}{suffix}.txt")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(anchor_with_copies + "\n")
            if anchor_i_version != anchor_with_copies:
                f.write(anchor_i_version + "\n")
            for fact in expanded:
                f.write(fact + "\n")

        print(f"Facts multiplier applied.")
        out_paths.append(out_path)

    return out_paths


if __name__ == "__main__":
    require_assertions("incubator_to_simple_facts.py")
    convert_incubator_theorems("Peano")
