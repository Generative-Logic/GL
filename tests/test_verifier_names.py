# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Tests for the verifier's variable names: the letters of the MPL slots.

A processed graph names a variable by its slot's letter, a bound one with
the bound mark (combining tilde) and an index in subscript digits
(D-669). The anchors' slot names (N, s, ...) are
constants: no test may treat them as variables.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tests.test_harness import (  # noqa: E402
    register, make_state_with_globals, make_proof_line,
    assert_failure, assert_pass, run_all_tests,
)
from verifier import (  # noqa: E402
    _is_variable_name, _name_occurs, _normalize_expr_list, _or_elim_align,
    _revert_w_to_v_in_theorem_citation, _variable_names_in, check_or_elimination,
    load_anchor_names,
)

T = "̃"   # the bound mark
ANCHOR = "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"


@register
def test_variable_names_have_the_letter_shape():
    for name in ("a", "a" + T, "a₁", "a" + T + "₁₂", "P", "v1", "W3"):
        assert _is_variable_name(name), name
    for name in ("N", "s", "i0", "+", "*", "rec", "id", "a_copy", "ab", "1", "", "a1", "₁"):
        assert not _is_variable_name(name), name


@register
def test_anchor_names_come_from_the_config():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    names = load_anchor_names(os.path.join(root, "files", "runs", "main", "configs"))
    assert {"N", "s", "i0", "+", "*", "i1"} <= names, sorted(names)
    assert "a" not in names


@register
def test_fold_renames_letter_names_as_whole_tokens():
    left = _normalize_expr_list(["(>[a,b](in3[a,b,c,+])(in3[b,a,c,+]))"])
    right = _normalize_expr_list(["(>[x,y](in3[x,y,z,+])(in3[y,x,z,+]))"])
    assert left == right == ["(>[v1,v2](in3[v1,v2,v3,+])(in3[v2,v1,v3,+]))"], (left, right)
    # Bound and indexed names and copies fold; operator names keep their letters.
    folded = _normalize_expr_list(["(>[a" + T + "₁](in[a" + T + "₁,N])(=[a,a_copy]))"])
    assert folded == ["(>[v1](in[v1,N])(=[v2,v2_copy]))"], folded


@register
def test_fold_keeps_the_constants():
    # s is the anchor's successor, f a variable: different statements stay different.
    assert _normalize_expr_list(["(in2[a,b,s])"]) != _normalize_expr_list(["(in2[a,b,f])"])
    assert _normalize_expr_list(["(in2[a,b,s])"]) != _normalize_expr_list(["(in2[a,b,N])"])
    assert _normalize_expr_list(["(in2[a,b,s])"]) == ["(in2[v1,v2,s])"]


@register
def test_variable_names_in_leaves_constants_out():
    assert _variable_names_in("(in3[a,i0,b" + T + ",+])(in2[b" + T + ",c,s])") == ["a", "b" + T, "b" + T, "c"]


@register
def test_citation_revert_removes_the_bound_mark():
    cited = ANCHOR + "(>[a" + T + "](in[a" + T + ",N])(in3[a" + T + ",i0,a" + T + ",+])))"
    assert _revert_w_to_v_in_theorem_citation(cited) == ANCHOR + "(>[a](in[a,N])(in3[a,i0,a,+])))"
    # An older processor's w/W citation form still reverts.
    assert _revert_w_to_v_in_theorem_citation("(in2[w1,W2,s])") == "(in2[v1,V2,s])"


@register
def test_or_elimination_alignment_binds_letter_names():
    forward, reverse = {}, {}
    assert _or_elim_align("(=[a" + T + "₁,i0])", "(=[b,i0])", forward, reverse)
    assert forward == {"a" + T + "₁": "b"}, forward
    # A constant never binds: s is the successor.
    assert not _or_elim_align("(=[a,i0])", "(=[s,i0])", {}, {})
    # A name binds consistently.
    forward, reverse = {}, {}
    assert not _or_elim_align("(in3[a,a,c,+])", "(in3[x,y,z,+])", forward, reverse)


@register
def test_a_name_occurs_only_whole():
    assert _name_occurs("a", "(in3[a,b,c,+])")
    assert not _name_occurs("a", "(in3[a" + T + ",b,c,+])")
    assert not _name_occurs("a", "(in3[a₁,b,c,+])")
    assert not _name_occurs("v1", "(in[v12,N])")


# The or-elimination fixture of test_verifier_or_elimination in letter names: the
# registry holds each theorem without the bound mark, the row cites it with it.
def _marked(text):
    for name in ("n", "m", "x"):
        text = text.replace("[" + name + ",", "[" + name + T + ",").replace("," + name + "]", "," + name + T + "]") \
                   .replace("," + name + ",", "," + name + T + ",")
    return text


MERGED = ANCHOR + "(>[n,m](preorder[N,*,n,m])(>[](preorder[N,*,m,n])(=[n,m]))))"
VARIANT_A = ANCHOR + "(>[n,m](preorder[N,*,n,m])(>[](preorder[N,*,m,n])(>[](preorder[N,+,i1,m])(=[n,m])))))"
VARIANT_B = ANCHOR + "(>[n,m](preorder[N,*,n,m])(>[](preorder[N,*,m,n])(>[](=[i0,m])(=[n,m])))))"
OR_THM = ANCHOR + "(>[x](in[x,N])(or900[i0,x,N,+,i1])))"
OR900_ENTRY = {"arity": 5, "category": "or", "definedSet": "", "elements": ["(=[u_1,u_2])", "(preorder[u_3,u_4,u_5,u_2])"],
               "signature": "(or900[u_1,u_2,u_3,u_4,u_5])"}


PREORDER_ENTRY = {
    "arity": 4,
    "category": "existence",
    "definedSet": "",
    "elements": ["(in[1,u_1])", "(in3[u_3,1,u_4,u_2])"],
    "signature": "(preorder[u_1,u_2,u_3,u_4])",
}


def _state():
    state = make_state_with_globals([(VARIANT_A, "single chapter proof", "-1"), (VARIANT_B, "single chapter proof", "-1"),
                                     (OR_THM, "or theorem", "-1")])
    binary = dict(state.gl_binaries["Peano"])
    binary["or900"] = dict(OR900_ENTRY)
    # The or theorem's typing of m follows from m * k = n (preorder's definition).
    binary["preorder"] = dict(PREORDER_ENTRY)
    state.gl_binaries["Peano"] = binary
    state.current_gl_binary = binary
    return state


@register
def test_or_elimination_with_letter_names():
    assert _marked(VARIANT_A) != VARIANT_A and T in _marked(OR_THM)
    line = make_proof_line(MERGED, "main", "or elimination", _marked(VARIANT_A), "main", _marked(VARIANT_B), "main",
                           _marked(OR_THM), "main")
    assert_pass(check_or_elimination, line, [], _state())
    # The guard (=[i0,m]) replaced by (=[i0,n]): the two variants no longer differ in the or's two cases.
    wrong_b = VARIANT_B.replace("(=[i0,m])", "(=[i0,n])")
    state = make_state_with_globals([(VARIANT_A, "single chapter proof", "-1"), (wrong_b, "single chapter proof", "-1"),
                                     (OR_THM, "or theorem", "-1")])
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"], or900=dict(OR900_ENTRY))
    state.current_gl_binary = state.gl_binaries["Peano"]
    line = make_proof_line(MERGED, "main", "or elimination", _marked(VARIANT_A), "main", _marked(wrong_b), "main",
                           _marked(OR_THM), "main")
    assert_failure(check_or_elimination, line, [], state)


if __name__ == "__main__":
    sys.exit(run_all_tests())
