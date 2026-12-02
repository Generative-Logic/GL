# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Tests for ``check_or_elimination`` — the pre-split merge checker.

One positive case (the C13-shaped merge under an anchor-conditioned or
theorem), then one subtle malformation per gate. See
``tests/test_harness.py`` for fixtures and runner.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tests.test_harness import (  # noqa: E402
    register, make_state_with_globals, make_proof_line,
    assert_failure, assert_pass, run_all_tests,
)
from verifier import check_or_elimination, _premises_type_variable  # noqa: E402


# Processed-form fixture (Peano-anchored). The merged claim (column 0)
# stays in registry v/V form; the three citations carry the processor's
# w/W citation form. The or theorem's head decodes through a synthetic
# `or900` binary entry to the two guards (true polarity).
MERGED = (
    "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
    "(>[v1,v2](preorder[N,*,v1,v2])(>[](preorder[N,*,v2,v1])(=[v1,v2]))))"
)
VARIANT_A = (
    "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
    "(>[w1,w2](preorder[N,*,w1,w2])(>[](preorder[N,*,w2,w1])"
    "(>[](preorder[N,+,i1,w2])(=[w1,w2])))))"
)
VARIANT_B = (
    "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
    "(>[w1,w2](preorder[N,*,w1,w2])(>[](preorder[N,*,w2,w1])"
    "(>[](=[i0,w2])(=[w1,w2])))))"
)
OR_THM = (
    "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
    "(>[w1](in[w1,N])(or900[i0,w1,N,+,i1])))"
)

OR900_ENTRY = {
    "arity": 5,
    "category": "or",
    "definedSet": "",
    "elements": ["(=[u_1,u_2])", "(preorder[u_3,u_4,u_5,u_2])"],
    "signature": "(or900[u_1,u_2,u_3,u_4,u_5])",
}


PREORDER_ENTRY = {
    "arity": 4,
    "category": "existence",
    "definedSet": "",
    "elements": ["(in[1,u_1])", "(in3[u_3,1,u_4,u_2])"],
    "signature": "(preorder[u_1,u_2,u_3,u_4])",
}


def _state(globals_rows=None, or_entry=OR900_ENTRY):
    rows = globals_rows if globals_rows is not None else [
        (VARIANT_A, "single chapter proof", "-1"),
        (VARIANT_B, "single chapter proof", "-1"),
        (OR_THM, "or theorem", "-1"),
    ]
    state = make_state_with_globals(rows)
    binary = dict(state.gl_binaries["Peano"])
    binary["or900"] = dict(or_entry)
    # The or theorem's typing of w2 follows from w1 * k = w2 (preorder's definition).
    binary["preorder"] = dict(PREORDER_ENTRY)
    state.gl_binaries["Peano"] = binary
    state.current_gl_binary = binary
    return state


def _line(merged=MERGED, variant_a=VARIANT_A, variant_b=VARIANT_B,
          or_thm=OR_THM):
    return make_proof_line(merged, "main", "or elimination",
                           variant_a, "main", variant_b, "main",
                           or_thm, "main")


@register
def test_positive_merge_accepted():
    assert_pass(check_or_elimination, _line(), [], _state())


@register
def test_positive_reversed_guard_order():
    assert_pass(check_or_elimination,
                _line(variant_a=VARIANT_B, variant_b=VARIANT_A), [], _state())


@register
def test_unresolved_citation_rejected():
    state = _state(globals_rows=[
        (VARIANT_A, "single chapter proof", "-1"),
        (OR_THM, "or theorem", "-1"),
    ])
    assert_failure(check_or_elimination, _line(), [], state)


@register
def test_polarity_flip_rejected():
    variant_b_neg = VARIANT_B.replace("(>[](=[i0,w2])", "(>[]!(=[i0,w2])")
    state = _state(globals_rows=[
        (VARIANT_A, "single chapter proof", "-1"),
        (variant_b_neg, "single chapter proof", "-1"),
        (OR_THM, "or theorem", "-1"),
    ])
    assert_failure(check_or_elimination,
                   _line(variant_b=variant_b_neg), [], state)


@register
def test_two_premise_difference_rejected():
    variant_b_two = VARIANT_B.replace("(preorder[N,*,w2,w1])",
                                      "(preorder[N,+,w2,w1])")
    state = _state(globals_rows=[
        (VARIANT_A, "single chapter proof", "-1"),
        (variant_b_two, "single chapter proof", "-1"),
        (OR_THM, "or theorem", "-1"),
    ])
    assert_failure(check_or_elimination,
                   _line(variant_b=variant_b_two), [], state)


@register
def test_disjunct_mismatch_rejected():
    wrong_entry = dict(OR900_ENTRY)
    wrong_entry["elements"] = ["(=[u_1,u_2])",
                               "(strictOrder[u_3,u_4,u_5,u_2])"]
    assert_failure(check_or_elimination, _line(), [],
                   _state(or_entry=wrong_entry))


@register
def test_unbound_side_premise_rejected():
    or_thm_extra = OR_THM.replace(
        "(>[w1](in[w1,N])",
        "(>[w1](in[w1,N])(>[w3](in[w3,N])")
    or_thm_extra = or_thm_extra[:-1] + ")"
    state = _state(globals_rows=[
        (VARIANT_A, "single chapter proof", "-1"),
        (VARIANT_B, "single chapter proof", "-1"),
        (or_thm_extra, "or theorem", "-1"),
    ])
    assert_failure(check_or_elimination,
                   _line(or_thm=or_thm_extra), [], state)


@register
def test_merged_claim_shape_rejected():
    merged_short = (
        "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
        "(>[v1,v2](preorder[N,*,v1,v2])(=[v1,v2])))"
    )
    assert_failure(check_or_elimination, _line(merged=merged_short),
                   [], _state())


@register
def test_row_shape_gates():
    state = _state()
    short = make_proof_line(MERGED, "main", "or elimination",
                            VARIANT_A, "main", VARIANT_B, "main")
    assert_failure(check_or_elimination, short, [], state)
    off_ns = make_proof_line(MERGED, "other", "or elimination",
                             VARIANT_A, "main", VARIANT_B, "main",
                             OR_THM, "main")
    assert_failure(check_or_elimination, off_ns, [], state)



# A totality merge whose shared premise m != n types nothing: the or theorem
# needs m, n in N, which only the merged theorem's stated typings give
# (D-684). Variant B names its variables in the other
# order, as a processed graph may.
ANCHOR = "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
TOTAL_VARIANT_A = ANCHOR + "(>[m,n]!(=[m,n])(>[](preorder[N,+,n,m])(preorder[N,+,i0,m]))))"
TOTAL_VARIANT_B = ANCHOR + "(>[n,m]!(=[n,m])(>[](preorder[N,+,n,m])(preorder[N,+,i0,n]))))"
TOTAL_OR_THM = ANCHOR + "(>[w1](in[w1,N])(>[w2](in[w2,N])(or901[N,+,w1,w2]))))"
TOTAL_UNTYPED = ANCHOR + "(>[m,y]!(=[m,y])(preorder[N,+,i0,m])))"
TOTAL_TYPED = ANCHOR + "(>[m,y]!(=[m,y])(>[](in[m,N])(>[](in[y,N])(preorder[N,+,i0,m])))))"
OR901_ENTRY = {
    "arity": 4,
    "category": "or",
    "definedSet": "",
    "elements": ["(preorder[u_1,u_2,u_3,u_4])", "(preorder[u_1,u_2,u_4,u_3])"],
    "signature": "(or901[u_1,u_2,u_3,u_4])",
}


def _total_state():
    state = make_state_with_globals([
        (TOTAL_VARIANT_A, "single chapter proof", "-1"),
        (TOTAL_VARIANT_B, "single chapter proof", "-1"),
        (TOTAL_OR_THM, "or theorem", "-1"),
    ])
    binary = dict(state.gl_binaries["Peano"])
    binary["or901"] = dict(OR901_ENTRY)
    binary["preorder"] = dict(PREORDER_ENTRY)
    state.gl_binaries["Peano"] = binary
    state.current_gl_binary = binary
    return state


def _total_line(merged):
    return make_proof_line(merged, "main", "or elimination",
                           TOTAL_VARIANT_A, "main", TOTAL_VARIANT_B, "main",
                           TOTAL_OR_THM, "main")


@register
def test_untyped_totality_merge_rejected():
    # m != y types neither variable: the or theorem's typings are not covered.
    assert_failure(check_or_elimination, _total_line(TOTAL_UNTYPED), [], _total_state())


@register
def test_typed_totality_merge_accepted():
    # The merged theorem states both typings in the guard's place; the
    # variants name m and n in opposite orders.
    assert_pass(check_or_elimination, _total_line(TOTAL_TYPED), [], _total_state())


@register
def test_merged_typing_the_or_theorem_does_not_need_rejected():
    extra = ANCHOR + ("(>[m,y]!(=[m,y])(>[](in[m,N])(>[](in[y,N])(>[](in[i0,N])"
                      "(preorder[N,+,i0,m]))))))")
    assert_failure(check_or_elimination, _total_line(extra), [], _total_state())
    not_a_typing = ANCHOR + "(>[m,y]!(=[m,y])(>[](in[m,N])(>[](preorder[N,+,m,y])(preorder[N,+,i0,m])))))"
    assert_failure(check_or_elimination, _total_line(not_a_typing), [], _total_state())


@register
def test_premises_type_variable_through_definitions():
    binaries = _total_state().binaries_for_chapter()
    anchor = "(AnchorPeano[N,i0,s,+,*,i1])"
    assert _premises_type_variable([anchor, "(in[m,N])"], "m", "N", binaries)
    assert not _premises_type_variable([anchor, "(in[m,N])"], "n", "N", binaries)
    assert _premises_type_variable([anchor, "(in3[a,b,c,+])"], "c", "N", binaries)
    assert _premises_type_variable([anchor, "(preorder[N,*,a,b])"], "a", "N", binaries)
    assert _premises_type_variable([anchor, "(preorder[N,*,a,b])"], "b", "N", binaries)
    assert not _premises_type_variable([anchor, "!(=[m,n])"], "m", "N", binaries)
    assert not _premises_type_variable([anchor, "(=[m,n])"], "n", "N", binaries)
    assert not _premises_type_variable([anchor, "!(preorder[N,*,a,b])"], "a", "N", binaries)
    # Without the anchor premise no slot rule is known.
    assert not _premises_type_variable(["(in3[a,b,c,+])"], "c", "N", binaries)


if __name__ == "__main__":
    sys.exit(run_all_tests())
