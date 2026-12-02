# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Failure tests for OR-family checkers (or theorem, or disintegration, or
convergence, or branch proven, or branch assumption).

Each test injects exactly ONE subtle malformation. See
``tests/test_harness.py`` for fixtures and runner.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tests.test_harness import (  # noqa: E402
    register, make_state_with_binaries, make_state_with_globals, make_proof_line,
    assert_failure, assert_pass, run_all_tests,
)
from verifier import (  # noqa: E402
    check_or_theorem, check_or_disintegration, check_or_convergence,
    check_or_branch_proven, check_or_branch_assumption,
    _negate_expr, _build_or_from_elements, _build_or_subimpls_from_elements,
    _case_split_disjuncts, _implication_layers, _move_negated_premises_last,
)


def _state_with_or3() -> object:
    """Helper: install a 3-disjunct compiled-OR binary entry and return state.
    Used by or-disintegration / or-convergence / or-branch tests.
    """
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or3"] = {
        "category": "or",
        "signature": "(or3[u_1,u_2,u_3])",
        "arity": 3,
        "elements": ["(=[u_1,X])", "(=[u_2,X])", "(=[u_3,X])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    return state


_PEANO_ANCHOR = "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
# x ≠ 1, 1 ≤ x ⇒ 0 ≤ x: its negated premise comes first and binds x.
_SOURCE = _PEANO_ANCHOR + "(>[x]!(=[i1,x])(>[](preorder[N,+,i1,x])(preorder[N,+,i0,x]))))"
_OR_THEOREM = _PEANO_ANCHOR + "(>[x](preorder[N,+,i1,x])(or77[i1,x,N,+,i0])))"
_COMPANION = _PEANO_ANCHOR + "(>[x](preorder[N,+,i1,x])(>[]!(preorder[N,+,i0,x])(=[i1,x]))))"


def _state_with_or77(proved=(_SOURCE,)) -> object:
    """Helper: the or ``x = 1 ∨ 0 ≤ x`` in the binaries, ``proved`` registered."""
    state = make_state_with_globals([(t, "single chapter proof", "-1") for t in proved])
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or77"] = {
        "category": "or",
        "signature": "(or77[u_1,u_2,u_3,u_4,u_5])",
        "arity": 5,
        "elements": ["(=[u_1,u_2])", "(preorder[u_3,u_4,u_5,u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    return state


def _state_with_nested_or() -> object:
    """Install an outer OR whose first child is another compiled OR."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or90"] = {
        "category": "or",
        "signature": "(or90[u_1,u_2])",
        "arity": 2,
        "elements": ["(=[u_1,X])", "(=[u_2,X])"],
    }
    state.gl_binaries["Peano"]["or91"] = {
        "category": "or",
        "signature": "(or91[u_1,u_2,u_3])",
        "arity": 3,
        "elements": ["(or90[u_1,u_2])", "(=[u_3,X])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    return state


def _state_with_and2() -> object:
    """Install a two-conjunct and entry (two equalities) next to ``or3``.

    The negated conjunction ``!(and88[i,n,p,a])`` is a case-split source
    whose cases are ``!(=[i,n])`` and ``!(=[p,a])``
    (D-460).
    """
    state = _state_with_or3()
    state.gl_binaries["Peano"]["and88"] = {
        "category": "and",
        "signature": "(and88[u_1,u_2,u_3,u_4])",
        "arity": 4,
        "elements": ["(=[u_1,u_2])", "(=[u_3,u_4])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    return state


@register
def test_case_split_disjuncts_sources():
    """A negated and yields its complemented conjuncts in definition order;
    a compiled OR keeps its flattened leaves; other shapes are rejected."""
    state = _state_with_and2()
    binaries = state.binaries_for_chapter()
    assert _case_split_disjuncts("!(and88[i,n,p,a])", binaries) == [
        "!(=[i,n])", "!(=[p,a])"]
    assert _case_split_disjuncts("(or3[a,b,c])", binaries) == [
        "(=[a,X])", "(=[b,X])", "(=[c,X])"]
    assert _case_split_disjuncts("!(or3[a,b,c])", binaries) is None
    assert _case_split_disjuncts("!(and88[i,n])", binaries) is None
    assert _case_split_disjuncts("(and88[i,n,p,a])", binaries) is None


@register
def test_or_disintegration_negated_and_source_passes():
    """A case of a negated conjunction integration premise, cited at its
    parent where the premise has its own row -> PASS."""
    state = _state_with_and2()
    line = make_proof_line(
        "!(=[i,n])",
        "main_boundary_ordis_!(and88[i,n,p,a])_(!(=[i,n]))",
        "or disintegration",
        "!(and88[i,n,p,a])", "main",
    )
    origin = make_proof_line("!(and88[i,n,p,a])", "main", "premise element")
    assert_pass(check_or_disintegration, line, [line, origin], state)


@register
def test_or_disintegration_negated_and_uncomplemented_case_fails():
    """The positive conjunct is not a case of the negated conjunction."""
    state = _state_with_and2()
    line = make_proof_line(
        "(=[i,n])",
        "main_boundary_ordis_!(and88[i,n,p,a])_((=[i,n]))",
        "or disintegration",
        "!(and88[i,n,p,a])", "main",
    )
    origin = make_proof_line("!(and88[i,n,p,a])", "main", "premise element")
    assert_failure(check_or_disintegration, line, [line, origin], state)


@register
def test_or_convergence_negated_and_source_passes():
    """Both cases of a negated conjunction derive the conclusion -> PASS."""
    state = _state_with_and2()
    case_1 = "main_boundary_ordis_!(and88[i,n,p,a])_(!(=[i,n]))"
    case_2 = "main_boundary_ordis_!(and88[i,n,p,a])_(!(=[p,a]))"
    convergence = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "!(and88[i,n,p,a])", "main",
        "(conclusion)", case_1,
        "(conclusion)", case_2,
    )
    chapter = [convergence,
               make_proof_line("(conclusion)", case_1, "task formulation"),
               make_proof_line("(conclusion)", case_2, "task formulation")]
    assert_pass(check_or_convergence, convergence, chapter, state)


# ===========================================================================
#  tag: or theorem
# ===========================================================================

@register
def test_or_theorem_namespace_not_main():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(or2[a,b,c,d])",
        "main_boundary_orint_X_((=[a,b]))",
        "or theorem",
        "(some_existence)", "main",
    )
    assert_failure(check_or_theorem, line, [line], state)


@register
def test_or_theorem_rest_empty():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("(or2[a,b,c,d])", "main", "or theorem")
    assert_failure(check_or_theorem, line, [line], state)


@register
def test_or_theorem_rest_length_one():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(or2[a,b,c,d])", "main", "or theorem",
        "(some_existence)",
    )
    assert_failure(check_or_theorem, line, [line], state)


@register
def test_or_theorem_descendant_namespace():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(or2[a,b,c,d])",
        "main_boundary_recursion_((=[v1,i0]))",
        "or theorem",
        "(some_existence)", "main",
    )
    assert_failure(check_or_theorem, line, [line], state)


@register
def test_or_theorem_empty_namespace():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(or2[a,b,c,d])", "", "or theorem",
        "(some_existence)", "main",
    )
    assert_failure(check_or_theorem, line, [line], state)


@register
def test_or_theorem_random_namespace():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(or2[a,b,c,d])", "subsidiary", "or theorem",
        "(some_existence)", "main",
    )
    assert_failure(check_or_theorem, line, [line], state)


@register
def test_move_negated_premises_last_binds_at_first_use():
    layers, head = _implication_layers(_SOURCE)
    assert head == "(preorder[N,+,i0,x])"
    assert _move_negated_premises_last(layers) == [
        (["N", "i0", "s", "+", "*", "i1"], "(AnchorPeano[N,i0,s,+,*,i1])"),
        (["x"], "(preorder[N,+,i1,x])"),
        ([], "!(=[i1,x])"),
    ]
    ordered, _ = _implication_layers(_COMPANION)
    assert _move_negated_premises_last(ordered) == ordered


@register
def test_or_theorem_from_reshuffled_parent_passes():
    # The source's negated premise binds x; moved behind 1 ≤ x it binds
    # nothing, so x = 1 ∨ 0 ≤ x follows under the premise 1 ≤ x.
    state = _state_with_or77()
    line = make_proof_line(_OR_THEOREM, "main", "or theorem",
                           _SOURCE, "main", _COMPANION, "main")
    assert_pass(check_or_theorem, line, [line], state)


@register
def test_or_theorem_with_two_moved_binders_passes():
    # b + a = 0, a != b => a != 0, its negated premise binding a and b: moved
    # behind the sum, the sum binds them in the order it names them (b, a),
    # as the prover's renumbered or theorem does.
    source = _PEANO_ANCHOR + "(>[x,y]!(=[x,y])(>[](in3[y,x,i0,+])!(=[i0,x]))))"
    or_theorem = _PEANO_ANCHOR + "(>[a,b](in3[a,b,i0,+])(or78[b,a,i0])))"
    companion = _PEANO_ANCHOR + "(>[a,b](in3[a,b,i0,+])(>[](=[i0,b])(=[b,a]))))"
    state = _state_with_or77(proved=(source,))
    state.gl_binaries["Peano"]["or78"] = {
        "category": "or",
        "signature": "(or78[u_1,u_2,u_3])",
        "arity": 3,
        "elements": ["(=[u_1,u_2])", "!(=[u_3,u_1])"],
    }
    line = make_proof_line(or_theorem, "main", "or theorem",
                           source, "main", companion, "main")
    assert_pass(check_or_theorem, line, [line], state)


@register
def test_or_theorem_unproved_source_fails():
    state = _state_with_or77(proved=())
    line = make_proof_line(_OR_THEOREM, "main", "or theorem",
                           _SOURCE, "main", _COMPANION, "main")
    assert_failure(check_or_theorem, line, [line], state)


@register
def test_or_theorem_other_disjunction_fails():
    state = _state_with_or77()
    state.gl_binaries["Peano"]["or77"] = dict(state.gl_binaries["Peano"]["or77"])
    state.gl_binaries["Peano"]["or77"]["elements"] = ["(=[u_1,u_2])", "(preorder[u_3,u_4,u_2,u_5])"]
    line = make_proof_line(_OR_THEOREM, "main", "or theorem",
                           _SOURCE, "main", _COMPANION, "main")
    assert_failure(check_or_theorem, line, [line], state)


@register
def test_or_theorem_companion_of_another_disjunction_fails():
    state = _state_with_or77()
    companion = _PEANO_ANCHOR + "(>[x](preorder[N,+,i1,x])(>[]!(preorder[N,+,i0,x])(=[i0,x]))))"
    line = make_proof_line(_OR_THEOREM, "main", "or theorem",
                           _SOURCE, "main", companion, "main")
    assert_failure(check_or_theorem, line, [line], state)


@register
def test_or_theorem_folded_premise_binding_its_variable_fails():
    # x is used by the negated premise alone: it stays bound there, so the
    # premise cannot become a disjunct.
    source = _PEANO_ANCHOR + "(>[x]!(=[i1,x])(preorder[N,+,i0,i1])))"
    state = _state_with_or77(proved=(source,))
    line = make_proof_line(_PEANO_ANCHOR + "(or77[i1,x,N,+,i0]))", "main", "or theorem",
                           source, "main")
    assert_failure(check_or_theorem, line, [line], state)


# ===========================================================================
#  tag: or disintegration
# ===========================================================================

@register
def test_or_disintegration_rest_empty():
    state = _state_with_or3()
    line = make_proof_line("(=[a,X])", "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
                           "or disintegration")
    assert_failure(check_or_disintegration, line, [line], state)


@register
def test_or_disintegration_rest_length_one():
    state = _state_with_or3()
    line = make_proof_line(
        "(=[a,X])", "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "or disintegration",
        "(or3[a,b,c])",
    )
    assert_failure(check_or_disintegration, line, [line], state)


@register
def test_or_disintegration_rest_length_three():
    state = _state_with_or3()
    line = make_proof_line(
        "(=[a,X])", "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "or disintegration",
        "(or3[a,b,c])", "main",
        "extra",
    )
    assert_failure(check_or_disintegration, line, [line], state)


@register
def test_or_disintegration_or_expr_not_compiled():
    state = _state_with_or3()
    line = make_proof_line(
        "(=[a,X])", "main_boundary_ordis_NOT_OR_((=[a,X]))",
        "or disintegration",
        "(notor[a,b,c])", "main",   # not (or<N>[...])
    )
    assert_failure(check_or_disintegration, line, [line], state)


@register
def test_or_disintegration_or_unknown_in_binary():
    """(or99[…]) parses as compiled OR shape but no binary defines or99."""
    state = _state_with_or3()
    line = make_proof_line(
        "(=[a,X])", "main_boundary_ordis_(or99[a,b])_((=[a,X]))",
        "or disintegration",
        "(or99[a,b])", "main",
    )
    assert_failure(check_or_disintegration, line, [line], state)


@register
def test_or_disintegration_or_arity_mismatch():
    """or3 expects arity 3; supplied OR has arity 2."""
    state = _state_with_or3()
    line = make_proof_line(
        "(=[a,X])", "main_boundary_ordis_(or3[a,b])_((=[a,X]))",
        "or disintegration",
        "(or3[a,b])", "main",   # arity 2, but or3.arity=3
    )
    assert_failure(check_or_disintegration, line, [line], state)


@register
def test_or_disintegration_asserted_not_a_disjunct():
    """asserted disjunct doesn't match any of or3's substituted disjuncts."""
    state = _state_with_or3()
    line = make_proof_line(
        "(=[unrelated,Y])",
        "main_boundary_ordis_(or3[a,b,c])_((=[unrelated,Y]))",
        "or disintegration",
        "(or3[a,b,c])", "main",
    )
    # or3's disjuncts are (=[a,X]), (=[b,X]), (=[c,X]); asserted is none.
    # But we need an OR origin row to pass step 5 first; missing it triggers
    # earlier check anyway. Add the origin row to isolate the asserted-mismatch.
    origin = make_proof_line("(or3[a,b,c])", "main", "task formulation")
    assert_failure(check_or_disintegration, line, [line, origin], state)


@register
def test_or_disintegration_branch_ns_format_wrong():
    """branch_ns missing the required _boundary_ordis_ structure."""
    state = _state_with_or3()
    line = make_proof_line(
        "(=[a,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",   # _orint_ not _ordis_
        "or disintegration",
        "(or3[a,b,c])", "main",
    )
    origin = make_proof_line("(or3[a,b,c])", "main", "task formulation")
    assert_failure(check_or_disintegration, line, [line, origin], state)


@register
def test_or_disintegration_branch_ns_wrong_disjunct_payload():
    """branch_ns names a DIFFERENT disjunct than line.expression."""
    state = _state_with_or3()
    line = make_proof_line(
        "(=[a,X])",
        "main_boundary_ordis_(or3[a,b,c])_((=[b,X]))",   # mismatched disjunct
        "or disintegration",
        "(or3[a,b,c])", "main",
    )
    origin = make_proof_line("(or3[a,b,c])", "main", "task formulation")
    assert_failure(check_or_disintegration, line, [line, origin], state)


@register
def test_or_disintegration_no_or_origin_in_chapter():
    """No chapter row at parent scope derives the OR; case-split has nothing
    to consume."""
    state = _state_with_or3()
    line = make_proof_line(
        "(=[a,X])",
        "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "or disintegration",
        "(or3[a,b,c])", "main",
    )
    # Chapter contains only the disintegration row itself.
    assert_failure(check_or_disintegration, line, [line], state)


@register
def test_nested_or_disintegration_rejects_intermediate_or_branch():
    """The old two-hashburst intermediate ``or90`` branch is not a leaf."""
    state = _state_with_nested_or()
    line = make_proof_line(
        "(or90[a,b])",
        "main_boundary_ordis_(or91[a,b,c])_((or90[a,b]))",
        "or disintegration",
        "(or91[a,b,c])", "main",
    )
    origin = make_proof_line("(or91[a,b,c])", "main", "task formulation")
    assert_failure(check_or_disintegration, line, [line, origin], state)


# ===========================================================================
#  tag: or convergence
# ===========================================================================

@register
def test_or_convergence_rest_empty():
    state = _state_with_or3()
    line = make_proof_line("(conclusion)", "main", "or convergence")
    assert_failure(check_or_convergence, line, [line], state)


@register
def test_or_convergence_rest_too_short():
    """rest length 4 < 6."""
    state = _state_with_or3()
    line = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
    )
    assert_failure(check_or_convergence, line, [line], state)


@register
def test_or_convergence_rest_odd_length():
    """rest length 7 -> reject (must be even)."""
    state = _state_with_or3()
    line = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "(conclusion)",
    )
    assert_failure(check_or_convergence, line, [line], state)


@register
def test_or_convergence_parent_ns_mismatch():
    """line.namespace doesn't equal rest[1]."""
    state = _state_with_or3()
    line = make_proof_line(
        "(conclusion)",
        "main",   # but rest[1] below says "other_parent"
        "or convergence",
        "(or3[a,b,c])", "other_parent",
        "(conclusion)", "other_parent_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "(conclusion)", "other_parent_boundary_ordis_(or3[a,b,c])_((=[b,X]))",
        "(conclusion)", "other_parent_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
    )
    assert_failure(check_or_convergence, line, [line], state)


@register
def test_or_convergence_or_unknown_in_binary():
    state = _state_with_or3()
    line = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or99[a,b,c])", "main",   # not in binary
        "(conclusion)", "main_boundary_ordis_x",
        "(conclusion)", "main_boundary_ordis_y",
    )
    assert_failure(check_or_convergence, line, [line], state)


@register
def test_or_convergence_disjuncts_count_under_two():
    """Install or_single with only 1 disjunct -> rejected by `len(disjuncts) < 2`."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or1"] = {
        "category": "or",
        "signature": "(or1[u_1])",
        "arity": 1,
        "elements": ["(=[u_1,X])"],   # only 1 element
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    line = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or1[a])", "main",
        "(conclusion)", "main_boundary_ordis_(or1[a])_((=[a,X]))",
    )
    assert_failure(check_or_convergence, line, [line], state)


@register
def test_or_convergence_pair_count_doesnt_match_k():
    """k=3 disjuncts; supplied 2 (C, branch) pairs -> len(rest) != 2+2k."""
    state = _state_with_or3()
    line = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[b,X]))",
        # missing the third branch
    )
    assert_failure(check_or_convergence, line, [line], state)


@register
def test_or_convergence_c_field_repetition_breaks():
    """One c_field doesn't equal line.expression."""
    state = _state_with_or3()
    line = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "(WRONG_C)", "main_boundary_ordis_(or3[a,b,c])_((=[b,X]))",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
    )
    assert_failure(check_or_convergence, line, [line], state)


@register
def test_or_convergence_branch_ns_not_descendant():
    """A branch_ns doesn't start with parent + '_boundary_'."""
    state = _state_with_or3()
    line = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[b,X]))",
        "(conclusion)", "completely_unrelated_namespace",
    )
    assert_failure(check_or_convergence, line, [line], state)


@register
def test_or_convergence_branch_ns_duplicate():
    """Two of the three branch_ns values are identical -> distinctness fails."""
    state = _state_with_or3()
    line = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
    )
    assert_failure(check_or_convergence, line, [line], state)


@register
def test_or_convergence_branch_derivation_missing():
    """Layout OK, branches distinct, but no chapter row derives the
    conclusion at one of the branch namespaces."""
    state = _state_with_or3()
    convergence = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[b,X]))",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
    )
    # Provide derivations for only 2 of the 3 branches.
    deriv_a = make_proof_line(
        "(conclusion)",
        "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "task formulation",
    )
    deriv_b = make_proof_line(
        "(conclusion)",
        "main_boundary_ordis_(or3[a,b,c])_((=[b,X]))",
        "task formulation",
    )
    chapter = [convergence, deriv_a, deriv_b]
    assert_failure(check_or_convergence, convergence, chapter, state)


@register
def test_or_convergence_or_arity_mismatch():
    """OR has arity 3; chapter row's compiled OR has arity 2 -> binary lookup
    finds no entry."""
    state = _state_with_or3()
    line = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b])", "main",   # arity 2, mismatched with or3.arity=3
        "(conclusion)", "main_boundary_ordis_(or3[a,b])_((=[a,X]))",
        "(conclusion)", "main_boundary_ordis_(or3[a,b])_((=[b,X]))",
    )
    assert_failure(check_or_convergence, line, [line], state)


@register
def test_or_convergence_reduced_cohort_mixed_row_passes():
    """Dead-branch retirement: one survivor entry plus two retired entries
    (the dead branches' asserted disjuncts refuted at main) cover all three
    disjuncts, each with its own chapter row -> PASS."""
    state = _state_with_or3()
    convergence = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
        "!(=[a,X])", "main",
        "!(=[b,X])", "main",
    )
    deriv_c = make_proof_line(
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
        "task formulation")
    ref_a = make_proof_line("!(=[a,X])", "main", "task formulation")
    ref_b = make_proof_line("!(=[b,X])", "main", "task formulation")
    chapter = [convergence, deriv_c, ref_a, ref_b]
    assert_pass(check_or_convergence, convergence, chapter, state)


@register
def test_or_convergence_retired_self_refutation_in_branch_passes():
    """A retired entry may cite the refutation inside the retired branch
    itself (ex-falso self-refutation: the branch assuming D derived !D)."""
    state = _state_with_or3()
    branch_a = "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))"
    convergence = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "!(=[a,X])", branch_a,
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[b,X]))",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
    )
    ref_a = make_proof_line("!(=[a,X])", branch_a, "task formulation")
    deriv_b = make_proof_line(
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[b,X]))",
        "task formulation")
    deriv_c = make_proof_line(
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
        "task formulation")
    chapter = [convergence, ref_a, deriv_b, deriv_c]
    assert_pass(check_or_convergence, convergence, chapter, state)


@register
def test_or_convergence_retired_negation_not_a_disjunct():
    """A retired entry whose expression negates nothing in the OR -> reject."""
    state = _state_with_or3()
    convergence = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
        "!(=[z,X])", "main",
        "!(=[b,X])", "main",
    )
    assert_failure(check_or_convergence, convergence, [convergence], state)


@register
def test_or_convergence_retired_scope_not_parent_visible():
    """A retired entry at a scope the parent does not inherit from -> reject."""
    state = _state_with_or3()
    convergence = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
        "!(=[a,X])", "main_boundary_(unrelated)",
        "!(=[b,X])", "main",
    )
    assert_failure(check_or_convergence, convergence, [convergence], state)


@register
def test_or_convergence_double_cover_same_disjunct():
    """Two entries covering the same disjunct leave another uncovered ->
    reject (exactly-once coverage)."""
    state = _state_with_or3()
    convergence = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
        "!(=[c,X])", "main",
        "!(=[b,X])", "main",
    )
    assert_failure(check_or_convergence, convergence, [convergence], state)


@register
def test_or_convergence_retired_evidence_missing():
    """Mixed row structurally OK, but one retired refutation has no chapter
    row of its own -> reject."""
    state = _state_with_or3()
    convergence = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or3[a,b,c])", "main",
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
        "!(=[a,X])", "main",
        "!(=[b,X])", "main",
    )
    deriv_c = make_proof_line(
        "(conclusion)", "main_boundary_ordis_(or3[a,b,c])_((=[c,X]))",
        "task formulation")
    ref_a = make_proof_line("!(=[a,X])", "main", "task formulation")
    chapter = [convergence, deriv_c, ref_a]   # ref_b missing
    assert_failure(check_or_convergence, convergence, chapter, state)


# ===========================================================================
#  tag: or branch proven
# ===========================================================================

@register
def test_nested_or_branch_proven_accepts_atomic_leaf():
    state = _state_with_nested_or()
    line = make_proof_line(
        "(or91[a,b,c])", "main", "or branch proven",
        "(=[a,X])",
        "main_boundary_orint_(or91[a,b,c])_((=[a,X]))",
    )
    assert_pass(check_or_branch_proven, line, [line], state)


@register
def test_nested_or_branch_proven_rejects_intermediate_or():
    state = _state_with_nested_or()
    line = make_proof_line(
        "(or91[a,b,c])", "main", "or branch proven",
        "(or90[a,b])",
        "main_boundary_orint_(or91[a,b,c])_((or90[a,b]))",
    )
    assert_failure(check_or_branch_proven, line, [line], state)


@register
def test_or_branch_proven_rest_empty():
    state = _state_with_or3()
    line = make_proof_line(
        "(or3[a,b,c])", "main", "or branch proven")
    assert_failure(check_or_branch_proven, line, [line], state)


@register
def test_or_branch_proven_rest_length_one():
    state = _state_with_or3()
    line = make_proof_line(
        "(or3[a,b,c])", "main", "or branch proven",
        "(=[a,X])",
    )
    assert_failure(check_or_branch_proven, line, [line], state)


@register
def test_or_branch_proven_rest_length_three():
    state = _state_with_or3()
    line = make_proof_line(
        "(or3[a,b,c])", "main", "or branch proven",
        "(=[a,X])", "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
        "extra",
    )
    assert_failure(check_or_branch_proven, line, [line], state)


@register
def test_or_branch_proven_or_expr_not_compiled():
    state = _state_with_or3()
    line = make_proof_line(
        "(notor[a,b,c])", "main", "or branch proven",
        "(=[a,X])", "main_boundary_orint_(notor[a,b,c])_((=[a,X]))",
    )
    assert_failure(check_or_branch_proven, line, [line], state)


@register
def test_or_branch_proven_or_unknown():
    state = _state_with_or3()
    line = make_proof_line(
        "(or99[a,b,c])", "main", "or branch proven",
        "(=[a,X])", "main_boundary_orint_(or99[a,b,c])_((=[a,X]))",
    )
    assert_failure(check_or_branch_proven, line, [line], state)


@register
def test_or_branch_proven_asserted_not_a_disjunct():
    state = _state_with_or3()
    line = make_proof_line(
        "(or3[a,b,c])", "main", "or branch proven",
        "(=[unrelated,Y])",
        "main_boundary_orint_(or3[a,b,c])_((=[unrelated,Y]))",
    )
    assert_failure(check_or_branch_proven, line, [line], state)


@register
def test_or_branch_proven_branch_ns_wrong_separator():
    state = _state_with_or3()
    line = make_proof_line(
        "(or3[a,b,c])", "main", "or branch proven",
        "(=[a,X])",
        "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",   # _ordis_ not _orint_
    )
    assert_failure(check_or_branch_proven, line, [line], state)


@register
def test_or_branch_proven_branch_ns_trailing_junk():
    state = _state_with_or3()
    line = make_proof_line(
        "(or3[a,b,c])", "main", "or branch proven",
        "(=[a,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X])) trailing",
    )
    assert_failure(check_or_branch_proven, line, [line], state)


@register
def test_or_branch_proven_branch_ns_missing_close():
    state = _state_with_or3()
    line = make_proof_line(
        "(or3[a,b,c])", "main", "or branch proven",
        "(=[a,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X])",   # missing final ')'
    )
    assert_failure(check_or_branch_proven, line, [line], state)


@register
def test_or_branch_proven_branch_ns_wrong_disjunct():
    state = _state_with_or3()
    line = make_proof_line(
        "(or3[a,b,c])", "main", "or branch proven",
        "(=[a,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[b,X]))",   # ns names different disjunct
    )
    assert_failure(check_or_branch_proven, line, [line], state)


# ===========================================================================
#  tag: or branch assumption
# ===========================================================================

@register
def test_nested_or_branch_assumption_accepts_other_atomic_leaf():
    state = _state_with_nested_or()
    branch = "main_boundary_orint_(or91[a,b,c])_((=[a,X]))"
    proven = make_proof_line(
        "(or91[a,b,c])", "main", "or branch proven",
        "(=[a,X])", branch,
    )
    assumption = make_proof_line(
        "!(=[c,X])", branch, "or branch assumption",
        "(or91[a,b,c])_integration_goal", "main",
    )
    assert_pass(
        check_or_branch_assumption, assumption, [proven, assumption], state)


@register
def test_nested_or_branch_assumption_rejects_intermediate_or():
    state = _state_with_nested_or()
    branch = "main_boundary_orint_(or91[a,b,c])_((=[c,X]))"
    proven = make_proof_line(
        "(or91[a,b,c])", "main", "or branch proven",
        "(=[c,X])", branch,
    )
    assumption = make_proof_line(
        "!(or90[a,b])", branch, "or branch assumption",
        "(or91[a,b,c])_integration_goal", "main",
    )
    assert_failure(
        check_or_branch_assumption, assumption, [proven, assumption], state)


@register
def test_or_branch_assumption_rest_empty():
    state = _state_with_or3()
    line = make_proof_line(
        "!(=[b,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
        "or branch assumption",
    )
    assert_failure(check_or_branch_assumption, line, [line], state)


@register
def test_or_branch_assumption_rest_length_one():
    state = _state_with_or3()
    line = make_proof_line(
        "!(=[b,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
        "or branch assumption",
        "(or3[a,b,c])_integration_goal",
    )
    assert_failure(check_or_branch_assumption, line, [line], state)


@register
def test_or_branch_assumption_rest_length_three():
    state = _state_with_or3()
    line = make_proof_line(
        "!(=[b,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
        "or branch assumption",
        "(or3[a,b,c])_integration_goal", "main", "extra",
    )
    assert_failure(check_or_branch_assumption, line, [line], state)


@register
def test_or_branch_assumption_or_field_no_suffix():
    state = _state_with_or3()
    line = make_proof_line(
        "!(=[b,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
        "or branch assumption",
        "(or3[a,b,c])",   # missing _integration_goal suffix
        "main",
    )
    assert_failure(check_or_branch_assumption, line, [line], state)


@register
def test_or_branch_assumption_or_stripped_unknown():
    state = _state_with_or3()
    line = make_proof_line(
        "!(=[b,X])",
        "main_boundary_orint_(or99[a,b,c])_((=[a,X]))",
        "or branch assumption",
        "(or99[a,b,c])_integration_goal",
        "main",
    )
    assert_failure(check_or_branch_assumption, line, [line], state)


@register
def test_or_branch_assumption_expression_not_negated():
    state = _state_with_or3()
    line = make_proof_line(
        "(=[b,X])",   # NOT negated
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
        "or branch assumption",
        "(or3[a,b,c])_integration_goal", "main",
    )
    assert_failure(check_or_branch_assumption, line, [line], state)


@register
def test_or_branch_assumption_negated_not_disjunct():
    state = _state_with_or3()
    line = make_proof_line(
        "!(=[unrelated,Y])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
        "or branch assumption",
        "(or3[a,b,c])_integration_goal", "main",
    )
    assert_failure(check_or_branch_assumption, line, [line], state)


@register
def test_or_branch_assumption_branch_ns_wrong_prefix():
    state = _state_with_or3()
    line = make_proof_line(
        "!(=[b,X])",
        "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",   # _ordis_ not _orint_
        "or branch assumption",
        "(or3[a,b,c])_integration_goal", "main",
    )
    assert_failure(check_or_branch_assumption, line, [line], state)


@register
def test_or_branch_assumption_branch_ns_trailing_junk():
    state = _state_with_or3()
    line = make_proof_line(
        "!(=[b,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X])) trailing",
        "or branch assumption",
        "(or3[a,b,c])_integration_goal", "main",
    )
    assert_failure(check_or_branch_assumption, line, [line], state)


@register
def test_or_branch_assumption_asserted_equals_negated():
    """branch_ns says asserted = (=[a,X]) but negated = (=[a,X]) (same)."""
    state = _state_with_or3()
    line = make_proof_line(
        "!(=[a,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
        "or branch assumption",
        "(or3[a,b,c])_integration_goal", "main",
    )
    assert_failure(check_or_branch_assumption, line, [line], state)


@register
def test_or_branch_assumption_no_matching_proven_row():
    """Structurally valid but no matching `or branch proven` row in chapter."""
    state = _state_with_or3()
    assumption = make_proof_line(
        "!(=[b,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
        "or branch assumption",
        "(or3[a,b,c])_integration_goal", "main",
    )
    assert_failure(check_or_branch_assumption, assumption, [assumption], state)


@register
def test_or_branch_assumption_proven_row_wrong_disjunct():
    """An `or branch proven` row exists at the right parent_ns but for a
    different disjunct than the branch_ns asserts."""
    state = _state_with_or3()
    assumption = make_proof_line(
        "!(=[b,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
        "or branch assumption",
        "(or3[a,b,c])_integration_goal", "main",
    )
    # `or branch proven` is for disjunct (=[c,X]), not (=[a,X])
    proven = make_proof_line(
        "(or3[a,b,c])", "main", "or branch proven",
        "(=[c,X])", "main_boundary_orint_(or3[a,b,c])_((=[c,X]))",
    )
    assert_failure(check_or_branch_assumption, assumption, [assumption, proven], state)


@register
def test_negate_expr_cancels_double_negation():
    """_negate_expr adds one '!' to a positive expression and strips the
    leading '!' from a negated one (Python mirror of the C++
    negateScratch / expandSignature OR-case negation)."""
    assert _negate_expr("(=[a,b])") == "!(=[a,b])"
    assert _negate_expr("!(=[a,b])") == "(=[a,b])"


@register
def test_build_or_from_elements_negated_disjunct_cancels():
    """A negated disjunct's De Morgan conjunct is its bare positive core.
    A blind '!' prefix would flip the OR's meaning — (a=b) OR (c=d)
    instead of (a=b) OR !(c=d) — the exact defect that minted a false
    or theorem and contradicted the incubator anchor."""
    assert (_build_or_from_elements(["(=[a,b])", "!(=[c,d])"])
            == "!(&!(=[a,b])(=[c,d]))")
    # All-positive elements keep the historical bytes.
    assert (_build_or_from_elements(["(P[a])", "(Q[b])"])
            == "!(&!(P[a])!(Q[b]))")


@register
def test_build_or_subimpls_negated_disjunct_cancels():
    """The K-sub-implication premises negate co-disjuncts with
    cancellation: the negated disjunct !(=[c,d]) contributes the premise
    (=[c,d]); each branch head stays the disjunct verbatim."""
    subs = _build_or_subimpls_from_elements(["(=[a,b])", "!(=[c,d])"])
    assert subs == ["(>[](=[c,d])(=[a,b]))", "(>[]!(=[a,b])!(=[c,d]))"]


@register
def test_build_or_from_elements_three_disjuncts_nests_negated():
    """k>=3: the or-so-far is a DISJUNCT of the next level and enters the
    AND negated — its !(&...) form contributes the bare positive (&...)
    by double-negation cancellation, so the nest reads (D1 v D2) v D3.
    The former builder inserted the or-so-far un-negated, which read
    NOT(D1 v D2) v D3 — the D-260 mirrored polarity defect, live once
    3-element ors are consumed in-run."""
    built = _build_or_from_elements(["(P[a])", "(Q[b])", "(R[c])"])
    assert built == "!(&(&!(P[a])!(Q[b]))!(R[c]))"
    # Four disjuncts nest the same way one level deeper.
    built4 = _build_or_from_elements(["(P[a])", "(Q[b])", "(R[c])", "(S[d])"])
    assert built4 == "!(&(&(&!(P[a])!(Q[b]))!(R[c]))!(S[d]))"
    # A negated THIRD disjunct still cancels to its bare positive core.
    built_neg = _build_or_from_elements(["(P[a])", "(Q[b])", "!(R[c])"])
    assert built_neg == "!(&(&!(P[a])!(Q[b]))(R[c]))"


@register
def test_parse_or_disjuncts_roundtrips_builder():
    """_parse_or_disjuncts is the exact inverse of the fixed builder for
    2, 3, and 4 disjuncts, including a negated disjunct's polarity."""
    from verifier import _parse_or_disjuncts
    for elements in (
        ["(P[a])", "(Q[b])"],
        ["(P[a])", "!(Q[b])"],
        ["(P[a])", "(Q[b])", "(R[c])"],
        ["(P[a])", "(Q[b])", "!(R[c])"],
        ["(P[a])", "(Q[b])", "(R[c])", "(S[d])"],
    ):
        assert _parse_or_disjuncts(_build_or_from_elements(elements)) == elements


if __name__ == "__main__":
    sys.exit(run_all_tests())
