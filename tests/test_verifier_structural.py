# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Failure tests for disintegration / expansion / recursion / anchor handling.

Each test injects exactly ONE subtle malformation and asserts the verifier
rejects the row. See ``tests/test_harness.py`` for the registry, fixtures,
and runner.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tests.test_harness import (  # noqa: E402
    register, make_state_minimal, make_state_with_binaries,
    make_proof_line, set_chapter_context, assert_failure, assert_pass,
    run_all_tests,
)
from verifier import (  # noqa: E402
    check_disintegration, check_expansion, check_recursion,
    check_anchor_handling, check_compilation,
    _counterexample_children, _negated_or_children, _find_digit_args,
    _is_free_numeric_param_slot, _find_immutable_args, load_configured_cores,
    load_no_induction_indices, _twin_induction_partner,
    disintegrate_implication_full,
)


@register
def test_find_digit_args_matches_the_prover_selection():
    """The prover's induction-variable selection: an input counts only when
    typed (1) (an `=` argument by the chain's typing), and only when it is
    always an input: one occurrence at a non-input position of a configured
    expression (an output, or a position that is neither input nor output)
    or in the anchor discards it; a property's non-input args are never
    candidates."""
    fixed = ['P(1)', 'P(x(1)(1))', 'P(x(1)(x(1)(1)))', 'P(x(1)(x(1)(1)))',
             '(1)', '(1)', '(1)']
    input_indices = {'=': [0, 1], 'in': [0], 'in2': [0],
                     'appendToSequence': [0, 1, 2], 'preorder': [2, 3],
                     'fold': [6], 'primeFactorSeq': [8],
                     'sequence': [4]}
    output_indices = {'in2': 1, 'appendToSequence': 3, 'fold': 7, 'primeFactorSeq': 9}
    configured_cores = {'AnchorFTA', '=', 'in', 'in2', 'appendToSequence',
                        'preorder', 'ordered', 'interval', 'fold',
                        'primeFactorSeq', 'sequence'}
    resolved_defsets = {
        '=': {'1': '(1)', '2': '(1)'},
        'AnchorFTA': {'1': 'P(1)', '2': '(1)', '3': 'P(x(1)(1))',
                      '4': 'P(x(1)(x(1)(1)))', '5': 'P(x(1)(x(1)(1)))',
                      '6': '(1)', '7': '(1)', '8': 'P(x(1)(1))'},
        'in': {'1': '(1)', '2': 'P(1)'},
        'in2': {'1': '(1)', '2': '(1)', '3': 'P(x(1)(1))'},
        'appendToSequence': {'1': '(1)', '2': '(1)', '3': 'P(x(1)(1))',
                             '4': 'P(x(1)(1))'},
        'preorder': {'1': 'P(1)', '2': 'P(x(1)(x(1)(1)))', '3': '(1)',
                     '4': '(1)'},
        'ordered': {'1': 'P(1)', '2': 'P(x(1)(x(1)(1)))', '3': 'P(x(1)(1))'},
        'interval': {'1': 'P(1)', '2': 'P(x(1)(x(1)(1)))', '3': '(1)',
                     '4': '(1)', '5': 'P(1)'},
        'fold': {'1': 'P(1)', '2': 'P(x(1)(1))', '3': 'P(x(1)(x(1)(1)))',
                 '4': 'P(x(1)(x(1)(1)))', '5': 'P(x(1)(1))', '6': '(1)',
                 '7': '(1)', '8': '(1)'},
        'primeFactorSeq': {**{str(i + 1): fixed[i] for i in range(7)},
                           '8': '(1)', '9': 'P(x(1)(1))', '10': '(1)'},
        'sequence': {'1': 'P(1)', '2': 'P(x(1)(x(1)(1)))', '3': '(1)',
                     '4': '(1)', '5': 'P(x(1)(1))'},
    }
    def_sets = {
        k: {slot: [lbl, True] for slot, lbl in slots.items()}
        for k, slots in resolved_defsets.items()
    }
    def_sets['interval']['3'] = ['(1)', False]  # non-combinable start n
    def_sets['sequence']['3'] = ['(1)', False]  # non-combinable start n
    anchor = '(AnchorFTA[1,2,3,4,5,6,7,8])'
    cases = [
        # 10-arg I5: primeFactorSeq has free combinable param k (9, 12), input P (10, 13), output n (11).
        ([anchor, '(primeFactorSeq[1,3,4,5,2,6,7,9,10,11])',
          '(primeFactorSeq[1,3,4,5,2,6,7,12,13,11])', '(=[10,13])'],
         {'9', '12'}),
        # A digit equality counts its (1)-typed sides; in2's output 10 goes.
        ([anchor, '(in2[9,10,3])', '(=[9,10])'], {'9'}),
        # Row 84: interval has zero inputs; sets 10/11 are P(1), so no induction candidates (D-580).
        ([anchor, '(interval[1,4,2,9,10])', '(interval[1,4,2,9,11])',
          '(=[10,11])'], set()),
        # interval's non-combinable start n (`9`) has no induction candidates.
        ([anchor, '(interval[1,4,9,2,10])', '(interval[1,4,9,2,11])',
          '(=[10,11])'], set()),
        # Flat primeFactorSeq with n=9 at its output slot excludes 9; k=10 (in[10,1],
        # sequence.m, primeFactorSeq.k) survives as a free numeric parameter, while P=11 is P(x(1)(1)).
        ([anchor, '(preorder[1,4,7,9])', '(in[10,1])',
          '(sequence[1,4,2,10,11])',
          '(primeFactorSeq[1,3,4,5,2,6,7,10,11,9])'], {'10'}),
        # appendToSequence (`inputs n, a, f`, `output g`): both 9 and 10 qualify.
        ([anchor, '(appendToSequence[9,10,11,12])', '(ordered[1,4,12])',
          '(ordered[1,4,11])'], {'9', '10'}),
        # in2's output 10 goes; appendToSequence's input index 11 stays.
        ([anchor, '(in2[9,10,3])', '(appendToSequence[11,10,12,13])',
          '(ordered[1,4,13])'], {'9', '11'}),
        # fold's end point 9 is its input; its start is the anchor's zero.
        ([anchor, '(fold[1,3,4,5,10,2,9,11])'], {'9'}),
        # interval has zero configured inputs, so slot m (`9`) is non-input and discards 9 (D-580).
        ([anchor, '(preorder[1,4,7,9])', '(interval[1,4,2,9,10])'],
         set()),
        ([anchor, '(preorder[1,4,7,9])', '(interval[1,4,9,2,10])'],
         set()),
        # in's element slot is its input; in2's output 10 goes.
        ([anchor, '(in[9,1])', '(in2[9,10,3])'], {'9'}),
    ]
    for exprs, expected in cases:
        got = _find_digit_args(exprs, anchor, input_indices,
                               configured_cores, resolved_defsets,
                               output_indices=output_indices,
                               definition_sets=def_sets)
        assert got == expected, f"{exprs}: {got} != {expected}"

    # Direct checks for _is_free_numeric_param_slot.
    assert _is_free_numeric_param_slot('sequence', 3, input_indices, output_indices, def_sets)
    assert not _is_free_numeric_param_slot('sequence', 2, input_indices, output_indices, def_sets)
    assert not _is_free_numeric_param_slot('sequence', 4, input_indices, output_indices, def_sets)
    assert _is_free_numeric_param_slot('primeFactorSeq', 7, input_indices, output_indices, def_sets)
    assert not _is_free_numeric_param_slot('primeFactorSeq', 8, input_indices, output_indices, def_sets)
    assert not _is_free_numeric_param_slot('primeFactorSeq', 9, input_indices, output_indices, def_sets)
    # 0-input interval -> False
    assert not _is_free_numeric_param_slot('interval', 3, input_indices, output_indices, def_sets)
    # (1)-only-input predicate -> False
    first_order_inputs = {**input_indices, 'sequence': [2]}
    first_order_defs = {**def_sets, 'sequence': {**def_sets['sequence'], '3': ['(1)', True]}}
    assert not _is_free_numeric_param_slot(
        'sequence', 3, first_order_inputs, output_indices, first_order_defs)
    # Explicit no_induction exclusion on higher-order carrier -> False
    assert not _is_free_numeric_param_slot(
        'sequence', 3, input_indices, output_indices, def_sets,
        no_induction_indices={'sequence': {3}})

    # Free numeric parameter rule with explicit non-combinable override:
    # sequence.m=10 is allowed when combinable=True and discarded when combinable=False.
    assert _find_digit_args(
        [anchor, '(in[10,1])', '(sequence[1,4,2,10,11])', '(preorder[1,4,7,9])'],
        anchor, input_indices, configured_cores, resolved_defsets,
        output_indices=output_indices, definition_sets=def_sets,
    ) == {'9', '10'}
    def_sets_noncomb = {**def_sets, 'sequence': {**def_sets['sequence'], '4': ['(1)', False]}}
    assert _find_digit_args(
        [anchor, '(in[10,1])', '(sequence[1,4,2,10,11])', '(preorder[1,4,7,9])'],
        anchor, input_indices, configured_cores, resolved_defsets,
        output_indices=output_indices, definition_sets=def_sets_noncomb,
    ) == {'9'}
    assert _find_digit_args(
        [anchor, '(in[10,1])', '(sequence[1,4,2,10,11])', '(preorder[1,4,7,9])'],
        anchor, input_indices, configured_cores, resolved_defsets,
        output_indices=output_indices, definition_sets=def_sets,
        no_induction_indices={'sequence': {3}},
    ) == {'9'}
    # interval has zero configured inputs -> both m and n discard 9 (D-580).
    assert _find_digit_args(
        [anchor, '(preorder[1,4,7,9])', '(interval[1,4,2,9,10])'],
        anchor, input_indices, configured_cores, resolved_defsets,
        output_indices=output_indices, definition_sets=def_sets,
    ) == set()
    assert _find_digit_args(
        [anchor, '(preorder[1,4,7,9])', '(interval[1,4,9,2,10])'],
        anchor, input_indices, configured_cores, resolved_defsets,
        output_indices=output_indices, definition_sets=def_sets,
    ) == set()

    # Negative guard (Rule 19): definition_sets requires output_indices.
    try:
        _find_digit_args(
            [anchor, '(in[9,1])'], anchor, input_indices,
            configured_cores, resolved_defsets,
            output_indices=None, definition_sets=def_sets,
        )
        assert False, "expected AssertionError when output_indices is None"
    except AssertionError:
        pass


@register
def test_find_immutable_args_checks_free_numeric_param_slots():
    """`_find_immutable_args` must treat combinable free `(1)` parameter slots
    just like configured inputs when deciding output immutability."""
    anchor = '(AnchorFTA[1,2,3,4,5,6,7,8])'
    input_indices = {'primeFactorSeq': [8]}
    output_indices = {'primeFactorSeq': 9}
    def_sets = {
        'primeFactorSeq': {
            '1': ['P(1)', False], '2': ['P(x(1)(1))', False],
            '3': ['P(x(1)(x(1)(1)))', False], '4': ['P(x(1)(x(1)(1)))', False],
            '5': ['(1)', False], '6': ['(1)', False], '7': ['(1)', False],
            '8': ['(1)', True], '9': ['P(x(1)(1))', True], '10': ['(1)', True],
        }
    }
    # Case A: P (slot 8) is immutable (`10`), while free `(1)` parameter k (slot 7) is `ind_var` (`9`) -> output `11` stays mutable.
    exprs_with_ind_k = [
        anchor,
        '(primeFactorSeq[1,3,4,5,2,6,7,9,10,11])',
    ]
    assert _find_immutable_args(
        exprs_with_ind_k, {'9', '10'}, '9', input_indices, output_indices,
        definition_sets=def_sets,
    ) == {'10'}
    # Case B: both P (`10`) and free `(1)` parameter k (`12`) are immutable -> output `11` becomes immutable.
    exprs_with_fixed_k = [
        anchor,
        '(primeFactorSeq[1,3,4,5,2,6,7,12,10,11])',
    ]
    assert _find_immutable_args(
        exprs_with_fixed_k, {'9', '10', '12'}, '9', input_indices, output_indices,
        definition_sets=def_sets,
    ) == {'10', '11', '12'}


@register
def test_find_immutable_args_closes_over_premises_not_head():
    """`_find_immutable_args` Step 2 closes forward over `premise_exprs` only,
    matching `ProofGridBuilder::findImmutableArgs` rather than propagating from
    the unproved conclusion head (regression from Peano injective mirrors)."""
    anchor = '(AnchorPeano[N,i0,s,+,*,i1])'
    input_indices = {'in3': [0, 1], 'in2': [0]}
    output_indices = {'in3': 2, 'in2': 1}
    anchor_args = {'N', 'i0', 's', '+', '*', 'i1'}

    # 1. `assoc` shape: head `in3[a,b1,d,+]` has immutable inputs a, b1,
    # while `d` is NOT fixed by any premise -> `d` must remain mutable.
    assoc_premises = [
        anchor,
        '(in3[c,b1,e,+])',
        '(in3[a,b,c,+])',
        '(in3[d,b,e,+])',
    ]
    assoc_head = '(in3[a,b1,d,+])'
    assert _find_immutable_args(
        assoc_premises + [assoc_head],
        {'a', 'b1', 'b'},
        'b',
        input_indices,
        output_indices,
        premise_exprs=assoc_premises,
        anchor_args=anchor_args,
    ) == {'a', 'b1'}

    # 2. `s_inv2` shape: head `in2[d,a,s]` has immutable input d, while `a` is
    # NOT fixed by any premise -> `a` must remain mutable.
    sinv2_premises = [
        anchor,
        '(in3[y,d,c,+])',
        '(in3[a,b,c,+])',
        '(in2[b,y,s])',
    ]
    sinv2_head = '(in2[d,a,s])'
    assert _find_immutable_args(
        sinv2_premises + [sinv2_head],
        {'d', 'b'},
        'b',
        input_indices,
        output_indices,
        premise_exprs=sinv2_premises,
        anchor_args=anchor_args,
    ) == {'d'}

    # 3. Positive control: an operator premise whose inputs are all immutable
    # still propagates its output into `immutables`.
    ctrl_premises = [
        anchor,
        '(in2[d,w,s])',
        '(in3[w,b,e,+])',
    ]
    ctrl_head = '(in2[e,z,s])'
    assert _find_immutable_args(
        ctrl_premises + [ctrl_head],
        {'d', 'b'},
        'b',
        input_indices,
        output_indices,
        premise_exprs=ctrl_premises,
        anchor_args=anchor_args,
    ) == {'d', 'w'}


@register
def test_load_no_induction_indices_reads_marked_slots():
    """`load_no_induction_indices` maps `no_induction` slot names in `ConfigVisu.json`
    to 0-based slot indices while ignoring unmarked entries, and asserts on
    malformed signatures or unknown slot names."""
    import json
    import tempfile
    config = {
        "sequence": {
            "short_mpl": "(sequence[N,+,n,m,seq])",
            "no_induction": ["m"],
        },
        "in": {"short_mpl": "(in[1,2])"},
    }
    with tempfile.TemporaryDirectory() as directory:
        cfg_path = os.path.join(directory, "ConfigVisu.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(config, f)
        loaded = load_no_induction_indices(directory)
        assert loaded == {"sequence": {3}}, f"unexpected loaded map: {loaded}"

        bad_sig = {"unsigned": {"no_induction": ["x"]}}
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(bad_sig, f)
        try:
            load_no_induction_indices(directory)
            assert False, "expected AssertionError for missing short_mpl brackets"
        except AssertionError:
            pass

        bad_slot = {
            "sequence": {
                "short_mpl": "(sequence[N,+,n,m,seq])",
                "no_induction": ["missing_slot"],
            },
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(bad_slot, f)
        try:
            load_no_induction_indices(directory)
            assert False, "expected AssertionError for unknown no_induction slot"
        except AssertionError:
            pass


@register
def test_load_configured_cores_reads_every_signed_entry():
    """Every ConfigVisu.json entry with a signature is configured; entries
    without one and non-object entries are not."""
    import json
    import tempfile
    config = {
        "in2": {"short_mpl": "(in2[1,2,3])", "input_args": ["1"]},
        "ordered": {"short_mpl": "(ordered[N,+,P])", "input_args": []},
        "unsigned": {"input_args": ["1"]},
        "external_anchors": ["AnchorPeano"],
    }
    with tempfile.TemporaryDirectory() as directory:
        with open(os.path.join(directory, "ConfigVisu.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(config, handle)
        assert load_configured_cores(directory) == {"in2", "ordered"}
        assert load_configured_cores(os.path.join(directory, "absent")) == set()


@register
def test_negated_and_expansion_preserves_binary_grouping():
    elements = ['(in[u_1,u_2])', '!(=[u_1,u_2])', '(in[u_2,u_2])',
                '(=[u_1,u_1])', '(in[u_2,u_1])']
    cases = [
        (2, '!(&(in[a,N])!(=[a,N]))'),
        (3, '!(&(&(in[a,N])!(=[a,N]))(in[N,N]))'),
        (5, '!(&(&(&(&(in[a,N])!(=[a,N]))(in[N,N]))(=[a,a]))(in[N,a]))'),
    ]
    for count, compound in cases:
        entry = {'category': 'and', 'signature': '(bundle[u_1,u_2])',
                 'elements': elements[:count]}
        state = make_state_minimal()
        state.current_gl_binary = {'bundle': entry}
        state.gl_binaries = {'Test': state.current_gl_binary}
        compact = '!(bundle[a,N])'
        for scope in ['main', 'main_boundary_branch']:
            source = make_proof_line(compact, scope, 'premise')
            row = make_proof_line(compound, scope, 'expansion', compact, scope)
            assert_pass(check_expansion, row, [source, row], state)
            if count > 2:
                flat = '!(&' + ''.join(elements[:count]).replace('u_1', 'a').replace('u_2', 'N') + ')'
                bad = make_proof_line(flat, scope, 'expansion', compact, scope)
                assert_failure(check_expansion, bad, [source, bad], state)


@register
def test_negated_interval_expansion_requires_exact_constituents_and_scope():
    entry = {'category': 'and', 'signature': '(interval[u_1,u_2,u_3,u_4,u_5])',
             'elements': ['(implication26[u_5,u_1,u_2,u_3])',
                          '(implication27[u_5,u_1,u_2,u_4])',
                          '(implication28[u_1,u_2,u_3,u_4,u_5])',
                          '(in[u_3,u_1])', '(in[u_4,u_1])']}
    state = make_state_minimal()
    state.current_gl_binary = {'interval': entry}
    state.gl_binaries = {'Test': state.current_gl_binary}
    compact = '!(interval[N,+,i0,v2,V2])'
    compound = ('!(&(&(&(&(implication26[V2,N,+,i0])'
                '(implication27[V2,N,+,v2]))(implication28[N,+,i0,v2,V2]))'
                '(in[i0,N]))(in[v2,N]))')
    source = make_proof_line(compact, 'main', 'premise')
    row = make_proof_line(compound, 'main', 'expansion', compact, 'main')
    assert_pass(check_expansion, row, [source, row], state)
    missing = ('!(&(&(&(implication26[V2,N,+,i0])'
               '(implication27[V2,N,+,v2]))(implication28[N,+,i0,v2,V2]))(in[i0,N]))')
    for expression in [missing, compound[1:],
                       compound.replace('(in[v2,N])', '!(in[v2,N])'),
                       compound.replace('(in[v2,N])', '(in[i0,N])'),
                       compound.replace('(in[v2,N])', '(in[v1,N])'),
                       compound.replace('implication27', 'implication26')]:
        bad = make_proof_line(expression, 'main', 'expansion', compact, 'main')
        assert_failure(check_expansion, bad, [source, bad], state)
    bad_scope = make_proof_line(compound, 'main_boundary_child', 'expansion', compact, 'main')
    assert_failure(check_expansion, bad_scope, [source, bad_scope], state)
    assert_failure(check_expansion, row, [row], state)


@register
def test_negated_and_expansion_rejects_an_empty_definition():
    entry = {'category': 'and', 'signature': '(bundle[u_1,u_2])', 'elements': []}
    state = make_state_minimal()
    state.current_gl_binary = {'bundle': entry}
    state.gl_binaries = {'Test': state.current_gl_binary}
    compact = '!(bundle[a,N])'
    source = make_proof_line(compact, 'main', 'premise')
    row = make_proof_line('!(&)', 'main', 'expansion', compact, 'main')
    assert_failure(check_expansion, row, [source, row], state)


@register
def test_negated_one_element_definition_expands_to_its_complemented_element():
    # A one-element definition is an alias of its element: its negation
    # expands to the element's complement, double negation cancelled
    # (D-786).
    for element, compound, wrong in [('(in[u_1,u_2])', '!(in[a,N])', '(in[a,N])'),
                                     ('!(in[u_1,u_2])', '(in[a,N])', '!!(in[a,N])')]:
        entry = {'category': 'and', 'signature': '(bundle[u_1,u_2])', 'elements': [element]}
        state = make_state_minimal()
        state.current_gl_binary = {'bundle': entry}
        state.gl_binaries = {'Test': state.current_gl_binary}
        compact = '!(bundle[a,N])'
        for scope in ['main', 'main_boundary_branch']:
            source = make_proof_line(compact, scope, 'premise')
            row = make_proof_line(compound, scope, 'expansion', compact, scope)
            assert_pass(check_expansion, row, [source, row], state)
            assert_failure(check_expansion, row, [row], state)
            bad = make_proof_line(wrong, scope, 'expansion', compact, scope)
            assert_failure(check_expansion, bad, [source, bad], state)
            swapped = make_proof_line(compound.replace('a,N', 'N,a'), scope, 'expansion', compact, scope)
            assert_failure(check_expansion, swapped, [source, swapped], state)
        bad_scope = make_proof_line(compound, 'main_boundary_child', 'expansion', compact, 'main')
        assert_failure(check_expansion, bad_scope,
                       [make_proof_line(compact, 'main', 'premise'), bad_scope], state)


@register
def test_one_witness_counterexample_expansion_and_projection():
    entry = {'category': 'implication', 'signature': '(implication96[u_1,u_2])',
             'elements': ['(in[1,u_1])', '(in2[1,u_2,u_2])', '(=[1,u_2])']}
    compact = '!(implication96[N,a])'
    compound = '!(>[w](in[w,N])(>[](in2[w,a,a])(=[w,a])))'
    children = ['(in[w,N])', '(in2[w,a,a])', '!(=[w,a])']
    assert _counterexample_children(compact, compound, entry) == children
    state = make_state_minimal()
    state.current_gl_binary = {'implication96': entry}
    state.gl_binaries = {'Test': state.current_gl_binary}
    source = make_proof_line(compact, 'main', 'premise')
    expanded = make_proof_line(compound, 'main', 'expansion', compact, 'main')
    projections = [make_proof_line(child, 'main', 'disintegration', compound, 'main')
                   for child in children]
    chapter = [source, expanded, *projections]
    assert_pass(check_expansion, expanded, chapter, state)
    for row in projections:
        assert_pass(check_disintegration, row, chapter, state)
    for bad in ['(in[z,N])', '(in[w,a])', '(=[w,a])', '(in2[w,a,N])']:
        row = make_proof_line(bad, 'main', 'disintegration', compound, 'main')
        assert_failure(check_disintegration, row, [*chapter, row], state)
    sibling = make_proof_line('(in[z,N])', 'main', 'disintegration', compound, 'main')
    assert_failure(check_disintegration, projections[0], [*chapter, sibling], state)
    for bad in [compound[1:], compound.replace('[w]', '[w,z]'),
                compound.replace('(=[w,a])', '!(=[w,a])'),
                compound.replace('(in2[w,a,a])', '(in2[z,a,a])'),
                compound.replace('[w]', '[]'), compound.replace('w', 'a')]:
        row = make_proof_line(bad, 'main', 'expansion', compact, 'main')
        assert_failure(check_expansion, row, [source, row], state)
    assert _counterexample_children(compact[1:], compound, entry) is None
    multiple = dict(entry, elements=['(in[1,u_1])', '(in[2,u_1])', '(=[1,2])'])
    assert _counterexample_children(compact, compound, multiple) is None


@register
def test_counterexample_later_binder_negative_head_and_scope():
    entry = {'category': 'implication', 'signature': '(implication97[u_1,u_2])',
             'elements': ['(in[u_2,u_1])', '(in[1,u_1])', '!(=[1,u_2])']}
    compact = '!(implication97[N,a])'
    compound = '!(>[](in[a,N])(>[w](in[w,N])!(=[w,a])))'
    assert _counterexample_children(compact, compound, entry) == [
        '(in[a,N])', '(in[w,N])', '(=[w,a])']
    state = make_state_minimal()
    state.current_gl_binary = {'implication97': entry}
    state.gl_binaries = {'Test': state.current_gl_binary}
    source_scope = 'main_boundary_left'
    expanded = make_proof_line(compound, source_scope, 'expansion', compact, source_scope)
    good = make_proof_line('(=[w,a])', source_scope + '_boundary_child',
                           'disintegration', compound, source_scope)
    assert_pass(check_disintegration, good, [expanded, good], state)
    bad = make_proof_line('(=[w,a])', 'main_boundary_right',
                          'disintegration', compound, source_scope)
    assert_failure(check_disintegration, bad, [expanded, bad], state)


@register
def test_multi_witness_counterexample_expansion_and_projection():
    entry = {
        'category': 'implication',
        'signature': '(coprime[u_1,u_2,u_3,u_4,u_5,u_6])',
        'elements': ['(in[1,u_1])', '(in3[1,2,u_5,u_4])', '(in3[1,3,u_6,u_4])', '(in2[u_2,1,u_3])'],
    }
    compact = '!(coprime[N,i0,s,op,a,b])'
    compound = '!(>[d](in[d,N])(>[k1](in3[d,k1,a,op])(>[k2](in3[d,k2,b,op])(in2[i0,d,s]))))'
    children = ['(in[d,N])', '(in3[d,k1,a,op])', '(in3[d,k2,b,op])', '!(in2[i0,d,s])']
    assert _counterexample_children(compact, compound, entry) == children
    state = make_state_minimal()
    state.current_gl_binary = {'coprime': entry}
    state.gl_binaries = {'Test': state.current_gl_binary}
    source = make_proof_line(compact, 'main', 'premise')
    expanded = make_proof_line(compound, 'main', 'expansion', compact, 'main')
    projections = [make_proof_line(child, 'main', 'disintegration', compound, 'main')
                   for child in children]
    chapter = [source, expanded, *projections]
    assert_pass(check_expansion, expanded, chapter, state)
    for row in projections:
        assert_pass(check_disintegration, row, chapter, state)
    # Swapped binders, duplicate binders, and captured actual parameters are rejected.
    swapped = '!(>[k1](in[k1,N])(>[d](in3[k1,d,a,op])(>[k2](in3[k1,k2,b,op])(in2[i0,k1,s]))))'
    # Swapped binders remain valid alpha-renaming when applied consistently across all positions;
    # inconsistent swap (only at binder positions) or duplicate/captured binders must fail:
    bad_swap = '!(>[k1](in[d,N])(>[d](in3[d,k1,a,op])(>[k2](in3[d,k2,b,op])(in2[i0,d,s]))))'
    dup = '!(>[d](in[d,N])(>[d](in3[d,d,a,op])(>[k2](in3[d,k2,b,op])(in2[i0,d,s]))))'
    captured = '!(>[a](in[a,N])(>[k1](in3[a,k1,a,op])(>[k2](in3[a,k2,b,op])(in2[i0,a,s]))))'
    for bad in [bad_swap, dup, captured]:
        assert _counterexample_children(compact, bad, entry) is None
        row = make_proof_line(bad, 'main', 'expansion', compact, 'main')
        assert_failure(check_expansion, row, [source, row], state)
    assert _counterexample_children(compact, swapped, entry) is not None
    # Head-only unbound local is rejected.
    head_only = {'category': 'implication', 'signature': '(implication98[u_1])',
                 'elements': ['(in[1,u_1])', '(=[1,2])']}
    assert _counterexample_children('!(implication98[N])', '!(>[d](in[d,N])(=[d,k]))', head_only) is None


@register
def test_negated_or_expands_into_literal_complements_without_witnesses():
    entry = {'category': 'or', 'signature': '(or97[u_1,u_2,u_3])',
             'elements': ['(=[u_1,u_2])', '!(in[u_1,u_3])', '(=[u_1,u_2])']}
    compact = '!(or97[a,b,N])'
    compound = '(&(&!(=[a,b])(in[a,N]))!(=[a,b]))'
    children = ['!(=[a,b])', '(in[a,N])', '!(=[a,b])']
    assert _negated_or_children(compact, entry) == children
    assert _negated_or_children(compact[1:], entry) is None
    assert _negated_or_children('!(or97[a,b])', entry) is None
    assert _negated_or_children(compact, dict(entry, category='and')) is None
    state = make_state_minimal()
    state.current_gl_binary = {'or97': entry}
    state.gl_binaries = {'Test': state.current_gl_binary}
    source = make_proof_line(compact, 'main', 'premise')
    expanded = make_proof_line(compound, 'main', 'expansion', compact, 'main')
    assert_pass(check_expansion, expanded, [source, expanded], state)
    for child in children:
        row = make_proof_line(child, 'main', 'disintegration', compound, 'main')
        assert_pass(check_disintegration, row, [source, expanded, row], state)
    for bad in ['(=[a,b])', '!(in[a,N])', '!(=[a,c])', '(in[b,N])']:
        row = make_proof_line(bad, 'main', 'disintegration', compound, 'main')
        assert_failure(check_disintegration, row, [source, expanded, row], state)
    wrong = make_proof_line(compound.replace('(in[a,N])', '!(in[a,N])'),
                            'main', 'expansion', compact, 'main')
    assert_failure(check_expansion, wrong, [source, wrong], state)


@register
def test_negated_or_projection_keeps_source_scope_and_nested_compacts():
    entry = {'category': 'or', 'signature': '(or98[u_1,u_2])',
             'elements': ['(or97[u_1,u_2,u_1])', '(=[u_1,u_2])']}
    compact = '!(or98[a,b])'
    compound = '(&!(or97[a,b,a])!(=[a,b]))'
    state = make_state_minimal()
    state.current_gl_binary = {'or98': entry}
    state.gl_binaries = {'Test': state.current_gl_binary}
    expanded = make_proof_line(compound, 'main_boundary_left', 'expansion',
                               compact, 'main_boundary_left')
    for scope, accepted in [('main_boundary_left_boundary_child', True),
                            ('main_boundary_right', False)]:
        row = make_proof_line('!(or97[a,b,a])', scope, 'disintegration',
                              compound, 'main_boundary_left')
        assert check_disintegration(row, [expanded, row], state) == accepted


# ===========================================================================
#  tag: disintegration
# ===========================================================================

@register
def test_disintegration_rest_empty():
    """rest empty -> ``len(rest) < 2`` short-circuits."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("(in[a,N])", "main", "disintegration")
    assert_failure(check_disintegration, line, [line], state)


@register
def test_disintegration_rest_one_field():
    """Only compound but no compound_ns -> reject."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(in[a,N])", "main", "disintegration",
        "(&[a,b])",
    )
    assert_failure(check_disintegration, line, [line], state)


@register
def test_disintegration_ns_mismatch():
    """line.namespace != compound_ns -> reject."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(in[a,N])", "main", "disintegration",
        "(&[a,b])", "main_boundary_orint_X_((=[c,d]))",
    )
    assert_failure(check_disintegration, line, [line], state)


def _state_with_andtest1():
    """Peano state plus a synthetic two-element AND compact ``andtest1``."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["andtest1"] = {
        "category": "and",
        "signature": "(andtest1[u_1,u_2])",
        "elements": ["(in[u_1,N])", "(eq[u_1,u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    return state


@register
def test_disintegration_compound_at_ancestor_scope_accepted():
    """D-341: the compound lives at ``main``, the
    product at a strict descendant (an or branch) -> accepted. The
    expansion row stays at the compound's own scope."""
    state = _state_with_andtest1()
    branch = "main_boundary_ordis_(or0[a,b])_((=[c,d]))"
    disint_line = make_proof_line(
        "(in[a,N])", branch, "disintegration",
        "(some_compound[a,b])", "main",
    )
    expansion_line = make_proof_line(
        "(some_compound[a,b])", "main", "expansion",
        "(andtest1[a,b])", "main",
    )
    assert_pass(check_disintegration, disint_line,
                [disint_line, expansion_line], state)


@register
def test_disintegration_sibling_scope_compound_rejected():
    """A compound at a SIBLING scope of the product's scope is neither the
    scope itself nor an ancestor -> rejected."""
    state = _state_with_andtest1()
    disint_line = make_proof_line(
        "(in[a,N])", "main_boundary_ordis_(or0[a,b])_((=[c,d]))",
        "disintegration",
        "(some_compound[a,b])", "main_boundary_ordis_(or0[a,b])_((<[c,d]))",
    )
    expansion_line = make_proof_line(
        "(some_compound[a,b])", "main_boundary_ordis_(or0[a,b])_((<[c,d]))",
        "expansion",
        "(andtest1[a,b])", "main_boundary_ordis_(or0[a,b])_((<[c,d]))",
    )
    assert_failure(check_disintegration, disint_line,
                   [disint_line, expansion_line], state)


@register
def test_disintegration_existence_siblings_at_product_scope():
    """Existence category across scopes: the two sibling rows sit at the
    product's (descendant) scope and cite the compound at ``main``; both
    pass, and the sibling count is taken at the product's scope."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["exist1"] = {
        "category": "existence",
        "signature": "(exist1[u_1])",
        "elements": ["(in[w1,N])", "(eq[u_1,w1])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    branch = "main_boundary_ordis_(or0[a,b])_((=[c,d]))"
    compound = "!(>[1](in[w1,N])!(eq[a,w1]))"
    left = make_proof_line(
        "(in[w1,N])", branch, "disintegration", compound, "main",
    )
    right = make_proof_line(
        "(eq[a,w1])", branch, "disintegration", compound, "main",
    )
    expansion_line = make_proof_line(
        compound, "main", "expansion", "(exist1[a])", "main",
    )
    chapter = [left, right, expansion_line]
    assert_pass(check_disintegration, left, chapter, state)
    assert_pass(check_disintegration, right, chapter, state)


@register
def test_disintegration_no_matching_expansion_line():
    """No chapter row has the compound as a left-side ``expansion`` line."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(in[a,N])", "main", "disintegration",
        "(unknown_compound[a,b])", "main",
    )
    # Only the disintegration row itself is in the chapter; no expansion row.
    assert_failure(check_disintegration, line, [line], state)


@register
def test_disintegration_compound_ns_in_expansion_line_mismatches():
    """An ``expansion`` row exists for the compound but at a different
    namespace than the disintegration row claims."""
    state = make_state_with_binaries(("Peano",))
    disint_line = make_proof_line(
        "(in[a,N])", "main", "disintegration",
        "(some_compound[a,b])", "main",
    )
    expansion_line = make_proof_line(
        "(some_compound[a,b])", "main_boundary_orint_X_((=[c,d]))",
        "expansion",
        "(some_compact[a,b])", "main",
    )
    # disint_line's compound_ns says main, but the matching expansion is at
    # a child scope -> the loop's `ch_line.namespace == compound_ns` guard
    # fails, no match path executes, returns False.
    assert_failure(check_disintegration, disint_line,
                   [disint_line, expansion_line], state)


@register
def test_disintegration_core_not_in_binary():
    """compact's core is not present in any GL binary."""
    state = make_state_with_binaries(("Peano",))
    disint_line = make_proof_line(
        "(in[a,N])", "main", "disintegration",
        "(some_compound[a,b])", "main",
    )
    expansion_line = make_proof_line(
        "(some_compound[a,b])", "main", "expansion",
        "(nonexistent_compact_core[a,b])", "main",
    )
    assert_failure(check_disintegration, disint_line,
                   [disint_line, expansion_line], state)


@register
def test_disintegration_and_target_not_in_elements():
    """Category 'and', but the disintegrated target is not among the
    instantiated elements."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["andtest1"] = {
        "category": "and",
        "signature": "(andtest1[u_1,u_2])",
        "elements": ["(in[u_1,N])", "(eq[u_1,u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    disint_line = make_proof_line(
        "(neither[a,b])", "main", "disintegration",  # not in elements
        "(some_compound[a,b])", "main",
    )
    expansion_line = make_proof_line(
        "(some_compound[a,b])", "main", "expansion",
        "(andtest1[a,b])", "main",
    )
    assert_failure(check_disintegration, disint_line,
                   [disint_line, expansion_line], state)


@register
def test_disintegration_and_signature_arity_mismatch():
    """Category 'and', but compact's actual-args count differs from
    signature args count."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["andtest2"] = {
        "category": "and",
        "signature": "(andtest2[u_1,u_2])",     # arity 2
        "elements": ["(in[u_1,N])", "(eq[u_1,u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    disint_line = make_proof_line(
        "(in[a,N])", "main", "disintegration",
        "(some_compound[a,b])", "main",
    )
    expansion_line = make_proof_line(
        "(some_compound[a,b])", "main", "expansion",
        "(andtest2[a,b,c])", "main",   # arity 3 — mismatch
    )
    assert_failure(check_disintegration, disint_line,
                   [disint_line, expansion_line], state)


@register
def test_disintegration_or_premise_set_mismatch():
    """Category 'or', actual premises don't match expected
    mutual-exclusion shape: head is a disjunct, but premises set
    is missing one of the `!D_other` entries."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or71"] = {
        "category": "or",
        "signature": "(or71[u_1,u_2,u_3])",
        "elements": ["(eq[u_1])", "(eq[u_2])", "(eq[u_3])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    # Result is the mutual-exclusion implication for disjunct (eq[a]).
    # Expected premises = sorted([!(eq[b]), !(eq[c])]); we deliver only one
    # of them.
    disint_line = make_proof_line(
        "(>[]!(eq[b])(eq[a]))", "main", "disintegration",
        "(some_compound[a,b,c])", "main",
    )
    expansion_line = make_proof_line(
        "(some_compound[a,b,c])", "main", "expansion",
        "(or71[a,b,c])", "main",
    )
    assert_failure(check_disintegration, disint_line,
                   [disint_line, expansion_line], state)


@register
def test_disintegration_single_exclusion_accepted():
    """Category 'or', k=3: the single-exclusion form — ONE premise !D_i,
    head a reduced 2-ary or-compact whose flattened disjuncts equal the
    parent's minus D_i, order preserved — is accepted."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or71"] = {
        "category": "or",
        "signature": "(or71[u_1,u_2,u_3])",
        "elements": ["(eq[u_1])", "(eq[u_2])", "(eq[u_3])"],
    }
    state.gl_binaries["Peano"]["or72"] = {
        "category": "or",
        "signature": "(or72[u_1,u_2])",
        "arity": 2,
        "elements": ["(eq[u_1])", "(eq[u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    disint_line = make_proof_line(
        "(>[]!(eq[a])(or72[b,c]))", "main", "disintegration",
        "(some_compound[a,b,c])", "main",
    )
    expansion_line = make_proof_line(
        "(some_compound[a,b,c])", "main", "expansion",
        "(or71[a,b,c])", "main",
    )
    assert_pass(check_disintegration, disint_line,
                [disint_line, expansion_line], state)


@register
def test_disintegration_single_exclusion_negated_disjunct_positive_premise():
    """A NEGATED parent disjunct's exclusion premise is its POSITIVE core
    (double-negation cancellation, I-175) — accepted."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or73"] = {
        "category": "or",
        "signature": "(or73[u_1,u_2,u_3])",
        "elements": ["(eq[u_1])", "!(eq[u_2])", "(eq[u_3])"],
    }
    state.gl_binaries["Peano"]["or74"] = {
        "category": "or",
        "signature": "(or74[u_1,u_2])",
        "arity": 2,
        "elements": ["(eq[u_1])", "(eq[u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    disint_line = make_proof_line(
        "(>[](eq[b])(or74[a,c]))", "main", "disintegration",
        "(some_compound[a,b,c])", "main",
    )
    expansion_line = make_proof_line(
        "(some_compound[a,b,c])", "main", "expansion",
        "(or73[a,b,c])", "main",
    )
    assert_pass(check_disintegration, disint_line,
                [disint_line, expansion_line], state)


@register
def test_disintegration_single_exclusion_swapped_reduced_order():
    """The reduced head's disjuncts are the parent's minus the excluded one
    as a multiset: a swapped order is accepted (a disjunction is order-free,
    one or serves every disjunct order, I-323); a survivor the parent does
    not hold rejects."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or71"] = {
        "category": "or",
        "signature": "(or71[u_1,u_2,u_3])",
        "elements": ["(eq[u_1])", "(eq[u_2])", "(eq[u_3])"],
    }
    state.gl_binaries["Peano"]["or72"] = {
        "category": "or",
        "signature": "(or72[u_1,u_2])",
        "arity": 2,
        "elements": ["(eq[u_1])", "(eq[u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    disint_line = make_proof_line(
        "(>[]!(eq[a])(or72[c,b]))", "main", "disintegration",
        "(some_compound[a,b,c])", "main",
    )
    expansion_line = make_proof_line(
        "(some_compound[a,b,c])", "main", "expansion",
        "(or71[a,b,c])", "main",
    )
    assert_pass(check_disintegration, disint_line,
                [disint_line, expansion_line], state)
    foreign = make_proof_line(
        "(>[]!(eq[a])(or72[c,a]))", "main", "disintegration",
        "(some_compound[a,b,c])", "main",
    )
    assert_failure(check_disintegration, foreign,
                   [foreign, expansion_line], state)


@register
def test_disintegration_single_exclusion_k2_rejected():
    """A 2-disjunct parent licenses no single-exclusion rows (k >= 3
    only): a one-premise or-headed row under it rejects."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or75"] = {
        "category": "or",
        "signature": "(or75[u_1,u_2])",
        "elements": ["(eq[u_1])", "(eq[u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    disint_line = make_proof_line(
        "(>[]!(eq[a])(or75[b,c]))", "main", "disintegration",
        "(some_compound[a,b])", "main",
    )
    expansion_line = make_proof_line(
        "(some_compound[a,b])", "main", "expansion",
        "(or75[a,b])", "main",
    )
    assert_failure(check_disintegration, disint_line,
                   [disint_line, expansion_line], state)


def _subset_exclusion_state():
    """4-ary parent or76 (third disjunct negated) + reduced 2-ary or77
    over the survivors of excluding disjuncts 0 and 2."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or76"] = {
        "category": "or",
        "signature": "(or76[u_1,u_2,u_3,u_4])",
        "elements": ["(eq[u_1])", "(eq[u_2])", "!(eq[u_3])", "(eq[u_4])"],
    }
    state.gl_binaries["Peano"]["or77"] = {
        "category": "or",
        "signature": "(or77[u_1,u_2])",
        "arity": 2,
        "elements": ["(eq[u_1])", "(eq[u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    expansion_line = make_proof_line(
        "(some_compound[a,b,c,d])", "main", "expansion",
        "(or76[a,b,c,d])", "main",
    )
    return state, expansion_line


@register
def test_disintegration_subset_exclusion_two_premises_accepted():
    """k=4, j=2: two premises (the excluded positive disjunct's negation
    and the excluded NEGATED disjunct's positive core, parent order) with
    a reduced 2-ary head over the survivors — accepted."""
    state, expansion_line = _subset_exclusion_state()
    disint_line = make_proof_line(
        "(>[]!(eq[a])(>[](eq[c])(or77[b,d])))", "main", "disintegration",
        "(some_compound[a,b,c,d])", "main",
    )
    assert_pass(check_disintegration, disint_line,
                [disint_line, expansion_line], state)


@register
def test_disintegration_subset_exclusion_permuted_premises_accepted():
    """k=4, j=2: the SAME rule with its premises permuted is accepted —
    premises match as a multiset (the prover-side detector is order-free
    because the mail-compact round-trip permutes premise order)."""
    state, expansion_line = _subset_exclusion_state()
    disint_line = make_proof_line(
        "(>[](eq[c])(>[]!(eq[a])(or77[b,d])))", "main", "disintegration",
        "(some_compound[a,b,c,d])", "main",
    )
    assert_pass(check_disintegration, disint_line,
                [disint_line, expansion_line], state)


@register
def test_disintegration_subset_exclusion_permuted_head_leaves_accepted():
    """k=4, j=2: the reduced or lists the survivors in the other order —
    accepted, a disjunction is order-free (one or serves every disjunct
    order, I-323): the head or78 is (eq[d]) or (eq[b])."""
    state, expansion_line = _subset_exclusion_state()
    state.gl_binaries["Peano"]["or78"] = {
        "category": "or",
        "signature": "(or78[u_1,u_2])",
        "arity": 2,
        "elements": ["(eq[u_2])", "(eq[u_1])"],
    }
    disint_line = make_proof_line(
        "(>[]!(eq[a])(>[](eq[c])(or78[b,d])))", "main", "disintegration",
        "(some_compound[a,b,c,d])", "main",
    )
    assert_pass(check_disintegration, disint_line,
                [disint_line, expansion_line], state)
    # A survivor the parent does not hold still rejects.
    wrong = make_proof_line(
        "(>[]!(eq[a])(>[](eq[c])(or78[b,a])))", "main", "disintegration",
        "(some_compound[a,b,c,d])", "main",
    )
    assert_failure(check_disintegration, wrong,
                   [wrong, expansion_line], state)


@register
def test_disintegration_subset_exclusion_wrong_complement_rejected():
    """k=4, j=2: premises that are not exactly the complement's negations
    (here !(eq[d]) instead of the excluded (eq[c])'s core) reject."""
    state, expansion_line = _subset_exclusion_state()
    disint_line = make_proof_line(
        "(>[]!(eq[a])(>[]!(eq[d])(or77[b,d])))", "main", "disintegration",
        "(some_compound[a,b,c,d])", "main",
    )
    assert_failure(check_disintegration, disint_line,
                   [disint_line, expansion_line], state)


@register
def test_disintegration_category_unknown():
    """Category is not 'and', 'existence', or 'or' -> no branch returns True."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["mystery_op"] = {
        "category": "fantasy",
        "signature": "(mystery_op[u_1])",
        "elements": ["(in[u_1,N])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    disint_line = make_proof_line(
        "(in[a,N])", "main", "disintegration",
        "(some_compound[a])", "main",
    )
    expansion_line = make_proof_line(
        "(some_compound[a])", "main", "expansion",
        "(mystery_op[a])", "main",
    )
    assert_failure(check_disintegration, disint_line,
                   [disint_line, expansion_line], state)


# ===========================================================================
#  tag: expansion
# ===========================================================================

@register
def test_expansion_rest_empty():
    """rest empty -> ``len(rest) < 2`` short-circuits."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("(&[a,b])", "main", "expansion")
    assert_failure(check_expansion, line, [line], state)


@register
def test_expansion_ns_mismatch():
    """line.namespace != right_ns -> reject."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(&[a,b])", "main", "expansion",
        "(some_compact[a,b])", "main_boundary_orint_X_((=[c,d]))",
    )
    assert_failure(check_expansion, line, [line], state)


@register
def test_expansion_right_not_in_chapter():
    """right_expr (rest[0]) must appear as a left-side expression somewhere
    in the chapter; otherwise reject."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(&[a,b])", "main", "expansion",
        "(some_compact[a,b])", "main",
    )
    # Chapter contains ONLY the expansion row; the compact never appears
    # as a left-side expression -> reject.
    assert_failure(check_expansion, line, [line], state)


@register
def test_expansion_core_not_in_binary_with_right_side_present():
    """right_expr appears as a left-side row, but its core is not in any
    GL binary -> no `_try_expand` path succeeds."""
    state = make_state_with_binaries(("Peano",))
    left_line = make_proof_line(
        "(&[a,b])", "main", "expansion",
        "(unknown_core[a,b])", "main",
    )
    support_line = make_proof_line(
        "(unknown_core[a,b])", "main", "task formulation",
    )
    chapter = [left_line, support_line]
    assert_failure(check_expansion, left_line, chapter, state)


@register
def test_expansion_or_intro_wrong_disjunct_rejected():
    """D-237 negative: an intro-shaped row whose premise
    is NOT one of the or premise's flattened disjuncts (here the equality
    uses the implication's set argument M instead of a disjunct value)
    must still reject — the intro acceptance admits exactly the compiled
    leaves, nothing wider."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or93"] = {
        "category": "or",
        "signature": "(or93[u_1,u_2,u_3])",
        "arity": 3,
        "elements": ["(=[u_1,u_2])", "(=[u_3,u_2])"],
    }
    state.gl_binaries["Peano"]["impltest_or2"] = {
        "category": "implication",
        "signature": "(impltest_or2[u_1,u_2,u_3])",
        "elements": ["(or93[u_1,1,u_2])", "(in[1,u_3])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    compact_origin = make_proof_line(
        "(impltest_or2[a,b,M])", "main", "task formulation",
    )
    bad_intro = make_proof_line(
        "(>[w1](=[M,w1])(or93[a,w1,b]))", "main", "expansion",
        "(impltest_or2[a,b,M])", "main",
    )
    chapter = [compact_origin, bad_intro]
    assert_failure(check_expansion, bad_intro, chapter, state)


@register
def test_expansion_negated_existence_wrong_category():
    """right_expr is `!(name[args])` but the inner core's binary entry is
    NOT category 'existence' -> reject in the negated branch."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["andthing"] = {
        "category": "and",
        "signature": "(andthing[u_1])",
        "elements": ["(in[u_1,N])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    line = make_proof_line(
        "(>[](in[a,N])!(in[a,M]))", "main", "expansion",
        "!(andthing[a])", "main",
    )
    support = make_proof_line("!(andthing[a])", "main", "task formulation")
    assert_failure(check_expansion, line, [line, support], state)


@register
def test_expansion_negated_existence_element_count_not_two():
    """category 'existence' but its elements list has !=2 elements; the
    negated branch requires exactly 2."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["existence_three"] = {
        "category": "existence",
        "signature": "(existence_three[u_1])",
        "elements": ["(a)", "(b)", "(c)"],   # 3 elements, not 2
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    line = make_proof_line(
        "(>[](a)!(b))", "main", "expansion",
        "!(existence_three[a])", "main",
    )
    support = make_proof_line("!(existence_three[a])",
                              "main", "task formulation")
    assert_failure(check_expansion, line, [line, support], state)


@register
def test_expansion_negated_existence_target_doesnt_match():
    """category 'existence', 2 elements, but the target expression doesn't
    normalize to either implication form -> reject."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["existence_two"] = {
        "category": "existence",
        "signature": "(existence_two[u_1])",
        "elements": ["(left[u_1])", "(right[u_1])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    line = make_proof_line(
        "(eq[a,b])", "main", "expansion",       # arbitrary expr, not impl
        "!(existence_two[a])", "main",
    )
    support = make_proof_line("!(existence_two[a])",
                              "main", "task formulation")
    assert_failure(check_expansion, line, [line, support], state)


@register
def test_expansion_negated_existence_compact_row_accepted():
    """The prover emits a negated existence's two rules as compact
    ``(implication<N>[args])`` product statements (the existence
    implications); such a row's expression is expanded through its
    implication binary entry before the two-implication shape check.
    A compact whose rule is neither of the two is still rejected."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["existence_two"] = {
        "category": "existence",
        "signature": "(existence_two[u_1,u_2])",
        "elements": ["(left[1,u_1])", "(right[u_2,1])"],
    }
    # left -> !right over the existence's tokens, bound variable 1.
    state.gl_binaries["Peano"]["implication_ex"] = {
        "category": "implication",
        "signature": "(implication_ex[u_1,u_2])",
        "elements": ["(left[1,u_1])", "!(right[u_2,1])"],
    }
    # A positive head: neither of the negated existence's rules.
    state.gl_binaries["Peano"]["implication_other"] = {
        "category": "implication",
        "signature": "(implication_other[u_1,u_2])",
        "elements": ["(left[1,u_1])", "(right[u_2,1])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    support = make_proof_line("!(existence_two[a,b])",
                              "main", "task formulation")
    line = make_proof_line(
        "(implication_ex[a,b])", "main", "expansion",
        "!(existence_two[a,b])", "main",
    )
    assert_pass(check_expansion, line, [line, support], state)
    bad = make_proof_line(
        "(implication_other[a,b])", "main", "expansion",
        "!(existence_two[a,b])", "main",
    )
    assert_failure(check_expansion, bad, [bad, support], state)


@register
def test_expansion_signature_arity_mismatch():
    """Signature has arity 2; actual right_expr's compact has arity 3."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["sigtest"] = {
        "category": "and",
        "signature": "(sigtest[u_1,u_2])",   # arity 2
        "elements": ["(in[u_1,N])", "(eq[u_1,u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    line = make_proof_line(
        "(&[a,b])", "main", "expansion",
        "(sigtest[a,b,c])", "main",          # arity 3 — mismatch
    )
    support = make_proof_line("(sigtest[a,b,c])", "main", "task formulation")
    assert_failure(check_expansion, line, [line, support], state)


@register
def test_expansion_target_reconstruction_doesnt_match():
    """Compact known, args fit, but the reconstructed compound doesn't
    normalize to the actual target."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["andshape"] = {
        "category": "and",
        "signature": "(andshape[u_1,u_2])",
        "elements": ["(in[u_1,N])", "(eq[u_1,u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    # Reconstruction would yield (&(in[a,N])(eq[a,b])) modulo paren
    # convention; our target is the totally unrelated expression below.
    line = make_proof_line(
        "(or[x,y,z])", "main", "expansion",
        "(andshape[a,b])", "main",
    )
    support = make_proof_line("(andshape[a,b])", "main", "task formulation")
    assert_failure(check_expansion, line, [line, support], state)


@register
def test_expansion_negated_inner_missing_paren():
    """right_expr is `!something` but the inner isn't paren-wrapped, so
    _extract_core_name returns empty and binary lookup fails."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(&[a,b])", "main", "expansion",
        "!barebones", "main",   # not a real GL expression
    )
    support = make_proof_line("!barebones", "main", "task formulation")
    assert_failure(check_expansion, line, [line, support], state)


# ===========================================================================
#  tag: compilation
# ===========================================================================

@register
def test_compilation_rest_empty():
    """rest empty -> ``len(rest) < 2`` short-circuits to reject."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("(implication0[a,b])", "main", "compilation")
    assert_failure(check_compilation, line, [line], state)


@register
def test_compilation_rest_one_field():
    """Only the original but no original_ns -> ``len(rest) < 2`` reject."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(implication0[a,b])", "main", "compilation",
        "(>[1](in[1,a])(in[1,b]))",
    )
    assert_failure(check_compilation, line, [line], state)


@register
def test_compilation_ns_mismatch():
    """line.namespace != original_ns -> compaction must stay in scope."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(implication0[a,b])", "main", "compilation",
        "(>[1](in[1,a])(in[1,b]))", "main_boundary_orint_X_((=[c,d]))",
    )
    assert_failure(check_compilation, line, [line], state)


@register
def test_compilation_core_not_in_binary():
    """compact's core is in no GL binary -> reject."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(nonexistent_impl_core[a,b])", "main", "compilation",
        "(>[1](in[1,a])(in[1,b]))", "main",
    )
    assert_failure(check_compilation, line, [line], state)


@register
def test_compilation_category_not_implication():
    """Binary entry exists but its category is not 'implication' -> reject
    (a `compilation` row's compact MUST be an implication-compiled name)."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["andshaped1"] = {
        "category": "and",
        "signature": "(andshaped1[u_1,u_2])",
        "elements": ["(in[1,u_1])", "(in[1,u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    line = make_proof_line(
        "(andshaped1[a,b])", "main", "compilation",
        "(>[1](in[1,a])(in[1,b]))", "main",
    )
    assert_failure(check_compilation, line, [line], state)


@register
def test_compilation_does_not_reconstruct_original():
    """Implication-category entry, but rest[0] is not what the compact's
    elements reconstruct to -> reject."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["impltest9"] = {
        "category": "implication",
        "signature": "(impltest9[u_1,u_2])",
        "elements": ["(in[1,u_1])", "(in[1,u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    line = make_proof_line(
        "(impltest9[a,b])", "main", "compilation",
        "(>[1](in[1,a])(eq[1,b]))", "main",   # head differs (eq vs in)
    )
    assert_failure(check_compilation, line, [line], state)


# ===========================================================================
#  tag: recursion
# ===========================================================================

_G3_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1](in[v1,N])(>[v2](in[v2,N])"
    "(>[](coprime[N,i0,s,*,v1,v2])(bez1[N,+,*,i1,v1,v2])))))")
_G3_SEED = "(in2[rec,v2,s])"


def _strong_step_failure(thm_type, hypothesis):
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state, thm=(_G3_PROCESSED, thm_type, "v2"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line(_G3_SEED, "main", "recursion")
    line = make_proof_line(hypothesis, "main", "recursion")
    assert_failure(check_recursion, line, [seed, line], state)


@register
def test_recursion_strong_rejects_weak_hypothesis():
    """A weak hypothesis (the theorem at the predecessor rec, a fixed) under
    the strong label fails."""
    _strong_step_failure(
        "strong induction",
        "(>[](in[v1,N])(>[](in[rec,N])(>[](coprime[N,i0,s,*,v1,rec])"
        "(bez1[N,+,*,i1,v1,rec]))))")


@register
def test_recursion_strong_rejects_wrong_bound():
    """The bound must name the induction variable itself: m+y=a, m!=a (a = v1)
    in place of b fails, as do a missing inequality and a non-strict bound."""
    _strong_step_failure(
        "strong induction",
        "(>[w1,w2](in3[w1,w2,v1,+])(>[]!(=[w1,v1])(>[w3](in[w3,N])"
        "(>[](in[w1,N])(>[](coprime[N,i0,s,*,w3,w1])(bez1[N,+,*,i1,w3,w1]))))))")
    _strong_step_failure(
        "strong induction",
        "(>[w1,w2](in3[w1,w2,v2,+])(>[w3](in[w3,N])"
        "(>[](in[w1,N])(>[](coprime[N,i0,s,*,w3,w1])(bez1[N,+,*,i1,w3,w1])))))")


@register
def test_recursion_strong_rejects_fixed_other_argument():
    """Only the induction variable and the anchor arguments are fixed: a
    hypothesis that keeps a (v1) fixed fails."""
    _strong_step_failure(
        "strong induction",
        "(>[w1,w2](in3[w1,w2,v2,+])(>[]!(=[w1,v2])(>[](in[v1,N])"
        "(>[](in[w1,N])(>[](coprime[N,i0,s,*,v1,w1])(bez1[N,+,*,i1,v1,w1]))))))")


@register
def test_recursion_strong_catcher_rejects_swapped_factors():
    """The catcher names m as the second factor, as the prover builds it: a
    row bounding the first factor instead fails, as does the catcher bound on
    a (v1) in place of b."""
    _strong_step_failure(
        "strong induction",
        "(>[w1,w2](in3[w1,w2,v2,*])(>[]!(=[w1,v2])(>[w3](in[w3,N])"
        "(>[](in[w1,N])(>[](coprime[N,i0,s,*,w3,w1])(bez1[N,+,*,i1,w3,w1]))))))")
    _strong_step_failure(
        "strong induction",
        "(>[w1,w2](in3[w1,w2,v1,*])(>[]!(=[w2,v1])(>[w3](in[w3,N])"
        "(>[](in[w2,N])(>[](coprime[N,i0,s,*,w3,w2])(bez1[N,+,*,i1,w3,w2]))))))")


@register
def test_recursion_weak_rejects_unfixed_name_left_free():
    """A weak hypothesis that leaves a name free which the prover does not fix
    (the sequence v2, held by one premise alone) is not the prover's
    hypothesis: every such name is bound at its first premise."""
    theorem = ("(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
               "(>[v1,v2](sequence[N,+,i0,v1,v2])(>[v3](in2[v1,v3,s])(preorder[N,+,v1,v3]))))")
    state = make_state_with_binaries(("FTA",))
    set_chapter_context(state, thm=(theorem, "induction", "v1"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v1,s])", "main", "recursion")
    line = make_proof_line(
        "(>[](sequence[N,+,i0,rec,v2])(>[w3](in2[rec,w3,s])(preorder[N,+,rec,w3])))",
        "main", "recursion")
    assert_failure(check_recursion, line, [seed, line], state)


@register
def test_recursion_weak_rejects_fixed_anchor_conflict_input():
    """C7 shape: e + 2 = g with g varying and i2 an anchor constant is a
    conflict (D-1145), so keeping e (v5) fixed
    in the weak hypothesis fails."""
    theorem = (
        "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
        "(>[v1,v2](strictOrder[N,+,v1,v2])(>[v3](in3[v1,v1,v3,*])"
        "(>[v4](in3[v2,v2,v4,*])(>[v5](in3[v5,i2,v4,+])(preorder[N,*,v3,v5]))))))")
    state = make_state_with_binaries(("FTA",))
    set_chapter_context(state, thm=(theorem, "induction", "v2"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v2,s])", "main", "recursion")
    line = make_proof_line(
        "(>[](strictOrder[N,+,v1,rec])(>[](in3[v1,v1,v3,*])"
        "(>[w1](in3[rec,rec,w1,*])(>[](in3[v5,i2,w1,+])(preorder[N,*,v3,v5])))))",
        "main", "recursion")
    assert_failure(check_recursion, line, [seed, line], state)


@register
def test_recursion_weak_rejects_multiplication_catcher():
    """The multiplication catcher under the weak label fails."""
    _strong_step_failure(
        "induction",
        "(>[w1,w2](in3[w1,w2,v2,*])(>[]!(=[w2,v2])(>[w3](in[w3,N])"
        "(>[](in[w2,N])(>[](coprime[N,i0,s,*,w3,w2])(bez1[N,+,*,i1,w3,w2]))))))")


@register
def test_recursion_weak_rejects_strong_hypothesis():
    """A strong hypothesis under the weak label fails."""
    _strong_step_failure(
        "induction",
        "(>[w1,w2](in3[w1,w2,v2,+])(>[]!(=[w1,v2])(>[w3](in[w3,N])"
        "(>[](in[w1,N])(>[](coprime[N,i0,s,*,w3,w1])(bez1[N,+,*,i1,w3,w1]))))))")

# Twin premises (D-587): prime factor sequences
# with lengths v1 and v4, processed form.
_TWIN_PREFIX = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1,v2,v3](primeFactorSeq[N,s,+,*,i0,i1,i2,v1,v2,v3])")


def _twin_partner(theorem, ind_var, digits):
    premises, head = disintegrate_implication_full(theorem)
    return _twin_induction_partner(list(premises), head, ind_var, digits)


@register
def test_twin_partner_needs_symmetry():
    """An asymmetric head (v1 <= v4) changes under the premise exchange: no
    partner."""
    theorem = (_TWIN_PREFIX + "(>[v4,v5](primeFactorSeq[N,s,+,*,i0,i1,i2,v4,v5,v3])"
               "(preorder[N,+,v1,v4]))))")
    assert _twin_partner(theorem, "v1", {"v1", "v4"}) is None


@register
def test_twin_partner_needs_distinct_digit_in_second_twin():
    """The equal-length form holds v1 in both twins: no partner."""
    theorem = (_TWIN_PREFIX + "(>[v4](primeFactorSeq[N,s,+,*,i0,i1,i2,v1,v4,v3])"
               "(=[v2,v4]))))")
    assert _twin_partner(theorem, "v1", {"v1"}) is None


@register
def test_twin_partner_only_for_the_first_twin():
    """The second twin's variable has no partner: the induction runs on the
    first twin's variable."""
    theorem = (_TWIN_PREFIX + "(>[v4,v5](primeFactorSeq[N,s,+,*,i0,i1,i2,v4,v5,v3])"
               "(=[v2,v5]))))")
    assert _twin_partner(theorem, "v4", {"v1", "v4"}) is None


@register
def test_recursion_twin_rejects_fixed_partner():
    """Under the twin rule the weak hypothesis leaves the partner v3
    universal: today's fixed-partner form fails."""
    state = make_state_with_binaries(("FTA",))
    theorem = ("(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
               "(>[v1,v2](in2[v1,v2,s])(>[v3](in2[v3,v2,s])(=[v1,v3]))))")
    set_chapter_context(state, thm=(theorem, "induction", "v1"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v1,s])", "main", "recursion")
    line = make_proof_line(
        "(>[w1](in2[rec,w1,s])(>[](in2[v3,w1,s])(=[rec,v3])))",
        "main", "recursion")
    assert_failure(check_recursion, line, [seed, line], state)


@register
def test_recursion_twin_rejects_unbound_partner_in_one_premise():
    """The twin partner v4 occurs in its own premise only; a weak hypothesis
    that leaves it free fails: the hypothesis is universal in the partner
    (D-587)."""
    state = make_state_with_binaries(("FTA",))
    theorem = ("(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
               "(>[v1,v2,v3](in3[v1,v2,v3,+])(>[v4,v5](in3[v4,v5,v3,+])(=[v2,v5]))))")
    set_chapter_context(state, thm=(theorem, "induction", "v1"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v1,s])", "main", "recursion")
    line = make_proof_line(
        "(>[w1](in3[rec,v2,w1,+])(>[](in3[v4,v5,w1,+])(=[v2,v5])))",
        "main", "recursion")
    assert_failure(check_recursion, line, [seed, line], state)


@register
def test_recursion_namespace_not_main():
    """recursion requires namespace == 'main'."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state,
                        thm=("(>[v1](AnchorPeano[N,s,p,zero,one,two])"
                             "(in[v1,N]))", "induction", "v1"),
                        chapter_type="check_zero")
    line = make_proof_line(
        "(=[v1,i0])",
        "main_boundary_orint_X_((=[a,b]))",
        "recursion",
    )
    assert_failure(check_recursion, line, [line], state)


@register
def test_recursion_no_chapter_thm():
    """state.current_chapter_thm None -> reject."""
    state = make_state_with_binaries(("Peano",))
    state.current_chapter_thm = None
    state.current_chapter_type = "check_zero"
    line = make_proof_line("(=[v1,i0])", "main", "recursion")
    assert_failure(check_recursion, line, [line], state)


@register
def test_recursion_chapter_type_unknown():
    """chapter_type is neither 'check_zero' nor 'check_induction_condition'."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state,
                        thm=("(>[v1](AnchorPeano[N,s,p,zero,one,two])"
                             "(in[v1,N]))", "single chapter proof", "v1"),
                        chapter_type="single_chapter_proof")   # neither check_zero nor _induction_condition
    line = make_proof_line("(=[v1,i0])", "main", "recursion")
    assert_failure(check_recursion, line, [line], state)


@register
def test_recursion_check_zero_expr_wrong_prefix():
    """check_zero: expression doesn't start with '(=['."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state,
                        thm=("(>[v1](AnchorPeano[N,s,p,zero,one,two])"
                             "(in[v1,N]))", "induction", "v1"),
                        chapter_type="check_zero")
    line = make_proof_line("(in[v1,N])", "main", "recursion")  # not an =
    assert_failure(check_recursion, line, [line], state)


@register
def test_recursion_check_zero_arity_three():
    """check_zero: equality has arity 3 instead of 2."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state,
                        thm=("(>[v1](AnchorPeano[N,s,p,zero,one,two])"
                             "(in[v1,N]))", "induction", "v1"),
                        chapter_type="check_zero")
    line = make_proof_line("(=[v1,i0,extra])", "main", "recursion")
    assert_failure(check_recursion, line, [line], state)


@register
def test_recursion_check_zero_ind_var_mismatch():
    """check_zero: first arg of equality isn't the chapter's induction
    variable."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state,
                        thm=("(>[v1](AnchorPeano[N,s,p,zero,one,two])"
                             "(in[v1,N]))", "induction", "v1"),
                        chapter_type="check_zero")
    line = make_proof_line("(=[w1,i0])", "main", "recursion")
    assert_failure(check_recursion, line, [line], state)


@register
def test_recursion_check_zero_second_arg_not_i0():
    """check_zero: second arg isn't 'i0'."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state,
                        thm=("(>[v1](AnchorPeano[N,s,p,zero,one,two])"
                             "(in[v1,N]))", "induction", "v1"),
                        chapter_type="check_zero")
    line = make_proof_line("(=[v1,i1])", "main", "recursion")
    assert_failure(check_recursion, line, [line], state)


@register
def test_recursion_check_induction_condition_in2_arity_low():
    """check_induction_condition with (in2[...]): need ≥3 args, only 2 supplied."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state,
                        thm=("(>[v1](AnchorPeano[N,s,p,zero,one,two])"
                             "(in[v1,N]))", "induction", "v1"),
                        chapter_type="check_induction_condition")
    line = make_proof_line("(in2[x,v1])", "main", "recursion")
    assert_failure(check_recursion, line, [line], state)


# ===========================================================================
#  tag: anchor handling
# ===========================================================================

@register
def test_anchor_handling_namespace_not_main():
    """anchor handling requires namespace == 'main'."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(AnchorPeano[N,s,p,zero,one,two])",
        "main_boundary_orint_X_((=[a,b]))",
        "anchor handling",
        "(AnchorPeano[N,s,p,zero,one,two])", "main",
    )
    assert_failure(check_anchor_handling, line, [line], state)


@register
def test_anchor_handling_rest_empty():
    """rest empty -> ``len(rest) < 2`` short-circuits."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(AnchorPeano[N,s,p,zero,one,two])",
        "main", "anchor handling",
    )
    assert_failure(check_anchor_handling, line, [line], state)


@register
def test_anchor_handling_origin_ns_not_main():
    """origin_ns (rest[1]) must equal 'main'."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(AnchorPeano[N,s,p,zero,one,two])", "main",
        "anchor handling",
        "(AnchorPeano[N,s,p,zero,one,two])",
        "main_boundary_orint_X_((=[a,b]))",
    )
    assert_failure(check_anchor_handling, line, [line], state)


@register
def test_anchor_handling_target_core_mismatch():
    """target_core differs from origin_core."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(AnchorPeano[N,s,p,zero,one,two])", "main",
        "anchor handling",
        "(AnchorGauss[N,s,p,zero,one,two])", "main",
    )
    assert_failure(check_anchor_handling, line, [line], state)


@register
def test_anchor_handling_core_not_starting_with_anchor():
    """target_core does not start with 'Anchor' -> reject."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(NotAnchor[N,s,p,zero,one,two])", "main",
        "anchor handling",
        "(NotAnchor[N,s,p,zero,one,two])", "main",
    )
    assert_failure(check_anchor_handling, line, [line], state)


@register
def test_anchor_handling_args_arity_mismatch():
    """target_args length != origin_args length."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(AnchorPeano[N,s,p,zero,one,two])", "main",
        "anchor handling",
        "(AnchorPeano[N,s,p,zero,one])", "main",   # arity 5 vs 6
    )
    assert_failure(check_anchor_handling, line, [line], state)


@register
def test_anchor_handling_differing_position_not_in_defs():
    """An arg differs at position 1; state.definition_sets has no entry
    for the AnchorMystery core, so the (1) check finds no `(1)` and rejects."""
    state = make_state_with_binaries(("Peano",))
    # state.definition_sets has no AnchorMystery entry.
    line = make_proof_line(
        "(AnchorMystery[X,s,p,zero,one,two])", "main",
        "anchor handling",
        "(AnchorMystery[N,s,p,zero,one,two])", "main",   # position 1 differs
    )
    # No task formulation for origin needed because the (1) check rejects first.
    assert_failure(check_anchor_handling, line, [line], state)


@register
def test_anchor_handling_no_task_formulation_for_origin():
    """All structural checks pass (args identical), but the origin anchor
    is not present in chapter as a task formulation row."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(AnchorMystery[N,s,p,zero,one,two])", "main",
        "anchor handling",
        "(AnchorMystery[N,s,p,zero,one,two])", "main",
    )
    # Chapter contains ONLY the anchor handling row; no task formulation.
    assert_failure(check_anchor_handling, line, [line], state)


if __name__ == "__main__":
    sys.exit(run_all_tests())
