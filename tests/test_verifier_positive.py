# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Positive sanity tests — well-formed inputs that MUST pass each checker.

Rationale: if the fixture builder is broken (e.g. ``make_state_with_binaries``
loads no binaries, ``make_proof_line`` mangles the rest list), every failure
test in the other ``test_verifier_<group>.py`` files would trivially "pass"
without the verifier doing anything. These positive tests prove the rig is
intact — they exercise checkers on inputs designed to be accepted.

See ``tests/test_harness.py`` for fixtures and runner.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tests.test_harness import (  # noqa: E402
    register, make_state_with_binaries, make_state_with_globals,
    make_state_with_externals, make_proof_line, set_chapter_context,
    assert_pass, run_all_tests,
)
from verifier import (  # noqa: E402
    check_implication, check_expansion, check_disintegration,
    check_compilation,
    check_task_formulation, check_equality1, check_equality2,
    check_symmetry_of_equality, check_symmetry_of_inequality,
    check_recursion, check_theorem_tag, _strong_induction_hypothesis,
    _twin_induction_partner, disintegrate_implication_full,
    check_anchor_handling,
    check_variable_copy, check_externally_provided_theorem,
    check_incubator_back_reformulation, check_equalize_variable,
    check_contradiction, check_or_disintegration, check_or_convergence,
    check_or_branch_proven, check_or_branch_assumption,
    check_vacuous_truth, check_or_theorem,
    check_expansion_for_integration,
    check_reformulation_for_integration_and,
    check_premise_element, check_validity_name,
)


# ===========================================================================
#  Trivial-stub positives
# ===========================================================================

@register
def test_pos_or_theorem_minimal():
    # x ∈ N, x ≠ 0 ⇒ 1 ≤ x, proved, gives x ∈ N ⇒ x = 0 ∨ 1 ≤ x.
    anchor = "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
    source = anchor + "(>[x](in[x,N])(>[]!(=[i0,x])(preorder[N,+,i1,x]))))"
    state = make_state_with_globals([(source, "single chapter proof", "-1")])
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or76"] = {
        "category": "or",
        "signature": "(or76[u_1,u_2,u_3,u_4,u_5])",
        "arity": 5,
        "elements": ["(=[u_1,u_2])", "(preorder[u_3,u_4,u_5,u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    line = make_proof_line(
        anchor + "(>[x](in[x,N])(or76[i0,x,N,+,i1])))", "main", "or theorem",
        source, "main",
    )
    assert_pass(check_or_theorem, line, [line], state)


@register
def test_pos_incubator_back_reformulation_minimal():
    state = make_state_with_binaries(("Peano",))
    # Direct form (in3[x,x,y,+]) is the witness-elimination of the existence
    # source (>[w](in3[x,x,w,+])(=[w,y])): substitute the witness w := y.
    line = make_proof_line(
        "(>[x,y](AnchorPeano[x,y])(in3[x,x,y,+]))", "main",
        "incubator back reformulation",
        "(>[x,y](AnchorPeano[x,y])(>[w](in3[x,x,w,+])(=[w,y])))", "main",
    )
    assert_pass(check_incubator_back_reformulation, line, [line], state)


# ===========================================================================
#  Equality family
# ===========================================================================

@register
def test_pos_equality1_identity_no_diff():
    """source == result, so no differing arg position; loop never fires;
    returns True."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(in[a,N])", "main", "equality1",
        "(in[a,N])", "main",
        "(=[a,a])", "main",
    )
    assert_pass(check_equality1, line, [line], state)


@register
def test_pos_equality1_single_swap():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(in[b,N])", "main", "equality1",
        "(in[a,N])", "main",
        "(=[a,b])", "main",
    )
    assert_pass(check_equality1, line, [line], state)


@register
def test_pos_equality2_transitive():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(=[a,c])", "main", "equality2",
        "(=[a,b])", "main",
        "(=[b,c])", "main",
    )
    assert_pass(check_equality2, line, [line], state)


@register
def test_pos_symmetry_of_equality():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(=[a,b])", "main", "symmetry of equality",
        "(=[b,a])", "main",
    )
    assert_pass(check_symmetry_of_equality, line, [line], state)


@register
def test_pos_symmetry_of_inequality():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "!(=[a,b])", "main", "symmetry of inequality",
        "!(=[b,a])", "main",
    )
    assert_pass(check_symmetry_of_inequality, line, [line], state)


# ===========================================================================
#  Task formulation + theorem + externally provided
# ===========================================================================

@register
def test_pos_task_formulation_premise_of_theorem():
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state,
                        thm=("(>[v1](in[v1,N])(in[(s[v1]),N]))",
                             "single chapter proof", "ref"))
    line = make_proof_line("(in[v1,N])", "main", "task formulation")
    assert_pass(check_task_formulation, line, [line], state)


@register
def test_pos_theorem_in_global_registry():
    state = make_state_with_globals(
        [("(>[v1](in[v1,N])(in[v1,N]))", "single chapter proof", "ref")])
    line = make_proof_line(
        "(>[v1](in[v1,N])(in[v1,N]))", "main", "theorem")
    assert_pass(check_theorem_tag, line, [line], state)


@register
def test_pos_externally_provided_theorem_direct_membership():
    state = make_state_with_externals(
        {"(>[v1](AnchorPeano[N,s,p,zero,one,two])(in[v1,N]))"})
    line = make_proof_line(
        "(>[v1](AnchorPeano[N,s,p,zero,one,two])(in[v1,N]))",
        "main", "externally provided theorem",
    )
    assert_pass(check_externally_provided_theorem, line, [line], state)


# ===========================================================================
#  Recursion (check_zero)
# ===========================================================================

@register
def test_pos_recursion_check_zero():
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state,
                        thm=("(>[v1](AnchorPeano[N,s,p,zero,one,two])"
                             "(in[v1,N]))", "induction", "v1"),
                        chapter_type="check_zero")
    line = make_proof_line("(=[v1,i0])", "main", "recursion")
    assert_pass(check_recursion, line, [line], state)


# ===========================================================================
#  Variable copy / multiplied from
# ===========================================================================

@register
def test_pos_variable_copy_isolated():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("(=[a,a_copy])", "main", "variable copy")
    # No other chapter rows mention a_copy -> no trace needed.
    assert_pass(check_variable_copy, line, [line], state)


@register
def test_pos_variable_copy_twin_predecessor_alias():
    """A twin weak step block names its partner's predecessor rec2
    (D-581): the copy passes, a use of rec2 traces
    back to it, and a second declaration of the same source is no conflict."""
    state = make_state_with_binaries(("Peano",))
    case = "main_boundary_ordis_(or1[1,v12,s,i0])_((inSequence[1,v12,s]))"
    copy_line = make_proof_line("(=[v7,rec2])", case, "variable copy")
    source_line = make_proof_line("(in2[v7,v12,s])", case, "task formulation")
    use_line = make_proof_line(
        "(in2[rec2,v12,s])", case, "equality1",
        "(in2[v7,v12,s])", case,
        "(=[v7,rec2])", case,
    )
    again = make_proof_line("(=[v7,rec2])", "main", "variable copy")
    chapter = [copy_line, source_line, use_line, again]
    assert_pass(check_variable_copy, copy_line, chapter, state)
    assert_pass(check_variable_copy, again, chapter, state)


@register
def test_pos_variable_copy_twin_alias_in_an_integration_goal():
    """The second twin goal is filed with rec2 (D-589):
    the walk of a row the integration derives from that goal ends at the
    goal, which is filed without a derivation."""
    state = make_state_with_binaries(("Peano",))
    case = "main_boundary_ordis_(or1[1,v12,s,i0])_((inSequence[1,v12,s]))"
    copy_line = make_proof_line("(=[v7,rec2])", case, "variable copy")
    goal = "(fold[N,s,+,*,V8,i0,rec2,v15])_integration_goal"
    expansion = ("(>[](interval[N,+,i0,rec2,V11])"
                 "(existence2[V11,N,i0,V8,rec2,v15,s,*]))_integration_goal")
    expansion_line = make_proof_line(expansion, case, "expansion for integration", goal, case)
    reformulation_line = make_proof_line(
        "(implication129[N,+,i0,rec2,V11,V8,v15,s,*])", case,
        "reformulation for integration >[]", expansion, case)
    chapter = [copy_line, expansion_line, reformulation_line]
    assert_pass(check_variable_copy, copy_line, chapter, state)


@register
def test_pos_multiplied_from_identity_mapping():
    state = make_state_with_binaries(("Peano",))
    impl = "(>[v1](in[v1,N])(in[v1,N]))"
    line = make_proof_line(
        impl, "main", "multiplied from",
        impl, "main",
    )
    assert_pass(check_equalize_variable, line, [line], state)


# ===========================================================================
#  Contradiction + vacuous truth (shape only)
# ===========================================================================

@register
def test_pos_contradiction_shape():
    state = make_state_with_binaries(("Peano",))
    contr = make_proof_line(
        "!(in[a,N])", "main", "contradiction",
        "(in[a,N])", "main",
        "!(in[a,N])", "main",
        "(in[a,N])", "main",
    )
    seed = make_proof_line("(in[a,N])", "main", "task formulation")
    chapter = [contr, seed]
    assert_pass(check_contradiction, contr, chapter, state)


@register
def test_pos_contradiction_complement_polarity():
    """Complement (reductio) LB: positive row expression, negated seed —
    clean_op == '!' + line.expression (try_contradiction_negated_head)."""
    state = make_state_with_binaries(("Peano",))
    contr = make_proof_line(
        "(in[a,N])", "main", "contradiction",
        "(in[a,N])", "main",
        "!(in[a,N])", "main",
        "!(in[a,N])", "main",
    )
    seed = make_proof_line("!(in[a,N])", "main", "task formulation")
    chapter = [contr, seed]
    assert_pass(check_contradiction, contr, chapter, state)


@register
def test_pos_task_formulation_reductio_seed():
    """Positive-headed theorem proved by reductio: the head's negation is
    a valid task-formulation row (the complement LB's assumed hypothesis)."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state,
                        thm=("(>[v1](in[v1,N])(in[(s[v1]),N]))",
                             "single chapter proof", "ref"))
    line = make_proof_line("!(in[(s[v1]),N])", "main", "task formulation")
    assert_pass(check_task_formulation, line, [line], state)


@register
def test_pos_contradiction_scope_positive_product_shape():
    """Positive-product contradiction scope `contradiction_(P)`:
    task formulation holds the negated seed `!P` at the child scope, and
    the parent `contradiction` row concludes `+P`."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state,
                        thm=("(>[v1](in[v1,N])(in[(s[v1]),N]))",
                             "single chapter proof", "ref"))
    child = "main_boundary_contradiction_(in[a,N])"
    seed = make_proof_line("!(in[a,N])", child, "task formulation")
    contr = make_proof_line(
        "(in[a,N])", "main", "contradiction",
        "!(in[a,N])", child,
        "(in[a,N])", child,
    )
    assert_pass(check_task_formulation, seed, [contr, seed], state)
    assert_pass(check_contradiction, contr, [contr, seed], state)


@register
def test_pos_vacuous_truth_shape():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(eq[v1,v1])", "main", "vacuous truth",
        "(in[v1,N])", "main",
        "!(in[v1,N])", "main",
        "(some_lb_key)", "main",
    )
    assert_pass(check_vacuous_truth, line, [line], state)


# ===========================================================================
#  Anchor handling (no differing args; origin present)
# ===========================================================================

@register
def test_pos_anchor_handling_identical_args():
    state = make_state_with_binaries(("Peano",))
    target = make_proof_line(
        "(AnchorPeano[N,s,p,zero,one,two])", "main", "anchor handling",
        "(AnchorPeano[N,s,p,zero,one,two])", "main",
    )
    origin = make_proof_line(
        "(AnchorPeano[N,s,p,zero,one,two])", "main", "task formulation",
    )
    chapter = [target, origin]
    assert_pass(check_anchor_handling, target, chapter, state)


# ===========================================================================
#  Implication (anchor-level identity)
# ===========================================================================

@register
def test_pos_implication_anchor_identity():
    """Anchor rule with self-identity head: premise + head normalize equally
    to the supplied actual chain."""
    state = make_state_with_binaries(("Peano",))
    impl = "(>[v1](AnchorPeano[N,s,p,zero,one,two])(in[v1,N]))"
    line = make_proof_line(
        "(in[a,N])", "main", "implication",
        impl, "main",
        "(AnchorPeano[N,s,p,zero,one,two])", "main",
    )
    assert_pass(check_implication, line, [line], state)


@register
def test_pos_implication_non_anchor_simple_subst():
    """Non-anchor rule `(>[v1](in[v1,N])(in[v1,N]))`; actual premise (in[a,N])
    yields head (in[a,N]) — consistent substitution v1->a."""
    state = make_state_with_binaries(("Peano",))
    impl = "(>[v1](in[v1,N])(in[v1,N]))"
    line = make_proof_line(
        "(in[a,N])", "main", "implication",
        impl, "main",
        "(in[a,N])", "main",
    )
    assert_pass(check_implication, line, [line], state)


# ===========================================================================
#  OR family (well-formed)
# ===========================================================================

def _state_with_or3() -> object:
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


def _state_with_nested_or() -> object:
    """Install ``or91`` whose first child is the compiled ``or90``."""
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


@register
def test_pos_or_disintegration_well_formed():
    state = _state_with_or3()
    line = make_proof_line(
        "(=[a,X])",
        "main_boundary_ordis_(or3[a,b,c])_((=[a,X]))",
        "or disintegration",
        "(or3[a,b,c])", "main",
    )
    origin = make_proof_line("(or3[a,b,c])", "main", "task formulation")
    chapter = [line, origin]
    assert_pass(check_or_disintegration, line, chapter, state)


@register
def test_pos_nested_or_disintegration_is_one_flat_cohort():
    state = _state_with_nested_or()
    line = make_proof_line(
        "(=[b,X])",
        "main_boundary_ordis_(or91[a,b,c])_((=[b,X]))",
        "or disintegration",
        "(or91[a,b,c])", "main",
    )
    origin = make_proof_line("(or91[a,b,c])", "main", "task formulation")
    assert_pass(check_or_disintegration, line, [line, origin], state)


@register
def test_pos_nested_or_convergence_requires_all_flat_leaves():
    state = _state_with_nested_or()
    branches = [
        "main_boundary_ordis_(or91[a,b,c])_((=[a,X]))",
        "main_boundary_ordis_(or91[a,b,c])_((=[b,X]))",
        "main_boundary_ordis_(or91[a,b,c])_((=[c,X]))",
    ]
    convergence = make_proof_line(
        "(conclusion)", "main", "or convergence",
        "(or91[a,b,c])", "main",
        "(conclusion)", branches[0],
        "(conclusion)", branches[1],
        "(conclusion)", branches[2],
    )
    derivations = [
        make_proof_line("(conclusion)", branch, "task formulation")
        for branch in branches
    ]
    assert_pass(check_or_convergence, convergence,
                [convergence] + derivations, state)


@register
def test_pos_nested_or_expansion_and_mutual_implication_use_flat_leaves():
    state = _state_with_nested_or()
    # Flat-leaf De Morgan form with the or-so-far nested NEGATED (its
    # !(&...) cancels to the bare (&...) conjunct) — the D-260 polarity
    # fix; the former fixture bytes !(&!(&...)...) encoded the defect.
    expanded = "!(&(&!(=[a,X])!(=[b,X]))!(=[c,X]))"
    origin = make_proof_line("(or91[a,b,c])", "main", "task formulation")
    expansion = make_proof_line(
        expanded, "main", "expansion", "(or91[a,b,c])", "main")
    implication = make_proof_line(
        "(>[X]!(=[b,X])(>[]!(=[c,X])(=[a,X])))", "main", "disintegration",
        expanded, "main")
    chapter = [origin, expansion, implication]
    assert_pass(check_expansion, expansion, chapter, state)
    assert_pass(check_disintegration, implication, chapter, state)


@register
def test_pos_or_branch_proven_well_formed():
    state = _state_with_or3()
    line = make_proof_line(
        "(or3[a,b,c])", "main", "or branch proven",
        "(=[a,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
    )
    assert_pass(check_or_branch_proven, line, [line], state)


@register
def test_pos_or_branch_assumption_well_formed():
    state = _state_with_or3()
    proven = make_proof_line(
        "(or3[a,b,c])", "main", "or branch proven",
        "(=[a,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
    )
    assumption = make_proof_line(
        "!(=[b,X])",
        "main_boundary_orint_(or3[a,b,c])_((=[a,X]))",
        "or branch assumption",
        "(or3[a,b,c])_integration_goal", "main",
    )
    chapter = [proven, assumption]
    assert_pass(check_or_branch_assumption, assumption, chapter, state)


# ===========================================================================
#  Expansion + Disintegration (require a custom binary entry)
# ===========================================================================

def _state_with_and_test() -> object:
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["andsimple"] = {
        "category": "and",
        "signature": "(andsimple[u_1])",
        "elements": ["(in[u_1,N])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    return state


@register
def test_pos_disintegration_and_well_formed():
    state = _state_with_and_test()
    disint = make_proof_line(
        "(in[a,N])", "main", "disintegration",
        "(some_compound)", "main",
    )
    expansion = make_proof_line(
        "(some_compound)", "main", "expansion",
        "(andsimple[a])", "main",
    )
    chapter = [disint, expansion]
    assert_pass(check_disintegration, disint, chapter, state)


@register
def test_pos_expansion_and_well_formed():
    """A single-element AND compact expands to the bare element. Need origin
    presence for the compact + normalize-with-unchangeables match between the
    expanded form and the binary's reconstructed form."""
    state = _state_with_and_test()
    # Single-element AND collapses: _build_and_from_elements(["(in[a,N])"])
    # returns "(in[a,N])" unchanged. So compound = "(in[a,N])".
    compact_origin = make_proof_line(
        "(andsimple[a])", "main", "task formulation",
    )
    expansion = make_proof_line(
        "(in[a,N])", "main", "expansion",
        "(andsimple[a])", "main",
    )
    chapter = [compact_origin, expansion]
    assert_pass(check_expansion, expansion, chapter, state)


@register
def test_pos_expansion_or_intro_implication_premise():
    """D-237: an `expansion` row whose left side is a
    per-leaf OR-INTRO rule `(>[bv](D_k)(orPremise))` of an implication
    compact with an or-shaped premise element is accepted.

    Synthetic impltest_or := premise (or92[u_1,1,u_2]), head (in[1,u_3]);
    or92 := (=[u_1,u_2]) v (=[u_3,u_2]). Compact (impltest_or[a,b,M]) ->
    substituted premise (or92[a,1,b]) -> flattened disjuncts (=[a,1]) /
    (=[b,1]) -> intro candidates (>[1](=[a,1])(or92[a,1,b])) etc. The row
    carries the chapter-renamed bound variable w1; the
    normalize-with-unchangeables comparison equates it with the compiled
    bound variable. The full-implication primary path stays intact (the
    main rule row also passes, asserted alongside)."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["or92"] = {
        "category": "or",
        "signature": "(or92[u_1,u_2,u_3])",
        "arity": 3,
        "elements": ["(=[u_1,u_2])", "(=[u_3,u_2])"],
    }
    state.gl_binaries["Peano"]["impltest_or"] = {
        "category": "implication",
        "signature": "(impltest_or[u_1,u_2,u_3])",
        "elements": ["(or92[u_1,1,u_2])", "(in[1,u_3])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    compact_origin = make_proof_line(
        "(impltest_or[a,b,M])", "main", "task formulation",
    )
    intro_first = make_proof_line(
        "(>[w1](=[a,w1])(or92[a,w1,b]))", "main", "expansion",
        "(impltest_or[a,b,M])", "main",
    )
    intro_second = make_proof_line(
        "(>[w1](=[b,w1])(or92[a,w1,b]))", "main", "expansion",
        "(impltest_or[a,b,M])", "main",
    )
    main_rule = make_proof_line(
        "(>[w1](or92[a,w1,b])(in[w1,M]))", "main", "expansion",
        "(impltest_or[a,b,M])", "main",
    )
    chapter = [compact_origin, intro_first, intro_second, main_rule]
    assert_pass(check_expansion, intro_first, chapter, state)
    assert_pass(check_expansion, intro_second, chapter, state)
    assert_pass(check_expansion, main_rule, chapter, state)


@register
def test_pos_compilation_well_formed():
    """A `compilation` row whose compact (implication<N>[...]) faithfully
    reconstructs the cited original implication via the GL binary.

    Synthetic entry impltest1 := premise (in[1,u_1]), head (in[1,u_2]).
    Compact (impltest1[a,b]) -> subst {u_1:a,u_2:b} ->
    _build_implication_from_elements(["(in[1,a])","(in[1,b])"], {a,b})
    == "(>[1](in[1,a])(in[1,b]))" (bound var 1 placed at its first
    premise). rest[0] is set to exactly that, so the
    normalize-with-unchangeables comparison inside _try_expand is an
    identity match. Self-contained (compilation is origin-exempt) — the
    chapter is just the row itself."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["impltest1"] = {
        "category": "implication",
        "signature": "(impltest1[u_1,u_2])",
        "elements": ["(in[1,u_1])", "(in[1,u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    line = make_proof_line(
        "(impltest1[a,b])", "main", "compilation",
        "(>[1](in[1,a])(in[1,b]))", "main",
    )
    assert_pass(check_compilation, line, [line], state)


# ===========================================================================
#  Integration family (expansion + reformulation for integration)
# ===========================================================================

def _state_with_andint_two_elem() -> object:
    """Two-element AND compact for the integration reformulation test."""
    state = make_state_with_binaries(("Peano",))
    state.gl_binaries = dict(state.gl_binaries)
    state.gl_binaries["Peano"] = dict(state.gl_binaries["Peano"])
    state.gl_binaries["Peano"]["andint1"] = {
        "category": "and",
        "signature": "(andint1[u_1,u_2])",
        "elements": ["(in[u_1,N])", "(=[u_1,u_2])"],
    }
    state.current_gl_binary = state.gl_binaries["Peano"]
    return state


@register
def test_pos_expansion_for_integration_well_formed():
    """Integration-time expansion: no origin presence required; structural
    match alone suffices."""
    state = _state_with_and_test()
    row = make_proof_line(
        "(in[a,N])", "main", "expansion for integration",
        "(andsimple[a])", "main",
    )
    assert_pass(check_expansion_for_integration, row, [row], state)


@register
def test_pos_reformulation_for_integration_and_well_formed():
    """The reformulated AND chain. For elements [E1, E2] the chain is
    (>[]E1(>[]E2 compact)) — flatten produces [E1, E2] in original order,
    and the chain wraps each elem around the compact from inside out."""
    state = _state_with_andint_two_elem()
    expansion = make_proof_line(
        "(&(in[a,N])(=[a,b]))", "main", "expansion for integration",
        "(andint1[a,b])", "main",
    )
    # _flatten_and("(&(in[a,N])(=[a,b]))") = ["(in[a,N])", "(=[a,b])"].
    # Chain: expected = compact; for elem in reversed(elements):
    #   expected = "(>[](=[a,b])(andint1[a,b]))"     # first iter
    #   expected = "(>[](in[a,N])(>[](=[a,b])(andint1[a,b])))"  # second
    row = make_proof_line(
        "(>[](in[a,N])(>[](=[a,b])(andint1[a,b])))",
        "main", "reformulation for integration and",
        "(&(in[a,N])(=[a,b]))", "main",
    )
    chapter = [row, expansion]
    assert_pass(check_reformulation_for_integration_and, row, chapter, state)


@register
def test_pos_premise_element_well_formed():
    """premise element row whose expression is one of the disintegrated
    premises of the cited origin implication, and whose namespace ends with
    the cleanSig boundary marker."""
    state = make_state_with_binaries(("Peano",))
    expansion = make_proof_line(
        "(>[](in[a,N])(=[a,b]))", "main", "expansion for integration",
        "(impl_compact)", "main",
    )
    prem = make_proof_line(
        "(in[a,N])", "(impl_compact)", "premise element",
        "(>[](in[a,N])(=[a,b]))", "main",
    )
    chapter = [expansion, prem]
    assert_pass(check_premise_element, prem, chapter, state)


@register
def test_pos_validity_name_well_formed():
    """validity name row asserts that the cited compact's head equals
    rest[0]."""
    state = make_state_with_binaries(("Peano",))
    expansion = make_proof_line(
        "(>[](in[a,N])(=[a,b]))", "main", "expansion for integration",
        "(impl_compact)", "main",
    )
    val = make_proof_line(
        "(impl_compact)", "main", "validity name",
        "(=[a,b])", "main",
    )
    chapter = [expansion, val]
    assert_pass(check_validity_name, val, chapter, state)


# Two expansions of one compact goal, shaped like the base chapter of an
# induction: the parent block's expansion (bound names repl_lev_3_*) comes
# first, the base block's (bound names repl_lev_4_*) second. Their heads
# differ only in the bound names.
_TWO_EXPANSIONS_COMPACT = "(shlInv[1,3,4,5])"
_PARENT_BLOCK_EXPANSION = (
    "(>[repl_lev_3_0](in3[5,1,repl_lev_3_0,4])"
    "(>[repl_lev_3_1](in2[1,repl_lev_3_1,3])"
    "(in3[repl_lev_3_1,repl_lev_3_0,1,5])))_integration_goal")
_BASE_BLOCK_EXPANSION = (
    "(>[repl_lev_4_0](in3[5,1,repl_lev_4_0,4])"
    "(>[repl_lev_4_1](in2[1,repl_lev_4_1,3])"
    "(in3[repl_lev_4_1,repl_lev_4_0,1,5])))_integration_goal")


def _two_expansion_chapter(cited_head: str):
    """Build a chapter holding both expansions of
    ``_TWO_EXPANSIONS_COMPACT`` (parent block's first) and a
    validity-name row citing ``cited_head``; return (row, chapter)."""
    parent = make_proof_line(
        _PARENT_BLOCK_EXPANSION, "main", "expansion for integration",
        _TWO_EXPANSIONS_COMPACT + "_integration_goal", "main",
    )
    base = make_proof_line(
        _BASE_BLOCK_EXPANSION, "main", "expansion for integration",
        _TWO_EXPANSIONS_COMPACT + "_integration_goal", "main",
    )
    val = make_proof_line(
        _TWO_EXPANSIONS_COMPACT, "main", "validity name",
        cited_head, "main",
    )
    return val, [parent, base, val]


@register
def test_pos_validity_name_cites_head_of_second_expansion():
    """A chapter holds two expansions of one compact with different bound
    names; the validity-name row cites the head of the SECOND (the base
    block's). Some expansion of the compact has that head, so it passes."""
    state = make_state_with_binaries(("Peano",))
    val, chapter = _two_expansion_chapter(
        "(in3[repl_lev_4_1,repl_lev_4_0,1,5])")
    assert_pass(check_validity_name, val, chapter, state)


@register
def test_pos_validity_name_cites_head_of_first_expansion():
    """Same chapter; the validity-name row cites the head of the FIRST
    expansion (the parent block's): passes."""
    state = make_state_with_binaries(("Peano",))
    val, chapter = _two_expansion_chapter(
        "(in3[repl_lev_3_1,repl_lev_3_0,1,5])")
    assert_pass(check_validity_name, val, chapter, state)


@register
def test_pos_recursion_check_induction_condition_typing_anchor():
    """The simple branch of check_induction_condition: a (in2[*,ind_var,s])
    typing-anchor row. The heavier reconstruction branch needs a carefully
    chosen theorem whose digit-arg / immutable-arg analysis lines up with the
    fixture's input_indices / output_indices; not covered here."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(
        state,
        thm=("(>[v1](AnchorPeano[N,s,p,zero,one,two])(in[v1,N]))",
             "induction", "v1"),
        chapter_type="check_induction_condition",
    )
    line = make_proof_line("(in2[x_var,v1,s])", "main", "recursion")
    assert_pass(check_recursion, line, [line], state)


# The processed G3 theorem (coprime(a,b) -> bez1(a,b) with typing premises)
# and the strong hypothesis its step chapter asserts on b (v2): the theorem
# at every m < b, bound by in3[m,y,b,+] and !(=[m,b]); a (v1) universal.
_G3_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1](in[v1,N])(>[v2](in[v2,N])"
    "(>[](coprime[N,i0,s,*,v1,v2])(bez1[N,+,*,i1,v1,v2])))))")
_G3_STRONG_HYPOTHESIS = (
    "(>[w1,w2](in3[w1,w2,v2,+])(>[]!(=[w1,v2])(>[w3](in[w3,N])"
    "(>[](in[w1,N])(>[](coprime[N,i0,s,*,w3,w1])(bez1[N,+,*,i1,w3,w1]))))))")


@register
def test_pos_recursion_strong_induction_hypothesis():
    """A strong-induction step chapter's hypothesis row: the theorem at a
    fresh m below the induction variable, every other variable universal."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state, thm=(_G3_PROCESSED, "strong induction", "v2"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v2,s])", "main", "recursion")
    line = make_proof_line(_G3_STRONG_HYPOTHESIS, "main", "recursion")
    assert_pass(check_recursion, seed, [seed, line], state)
    assert_pass(check_recursion, line, [seed, line], state)


# The step's multiplication catcher on b (v2) (D-566): the theorem at a fresh
# m with x*m = b, m the second factor, and m != b.
_G3_STRONG_CATCHER = (
    "(>[w1,w2](in3[w1,w2,v2,*])(>[]!(=[w2,v2])(>[w3](in[w3,N])"
    "(>[](in[w2,N])(>[](coprime[N,i0,s,*,w3,w2])(bez1[N,+,*,i1,w3,w2]))))))")


@register
def test_pos_recursion_strong_multiplication_catcher():
    """A strong-induction step chapter may assert the multiplication catcher
    beside the sum form: x*m = b and m != b bound m below the successor b."""
    state = make_state_with_binaries(("Peano",))
    set_chapter_context(state, thm=(_G3_PROCESSED, "strong induction", "v2"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v2,s])", "main", "recursion")
    line = make_proof_line(_G3_STRONG_CATCHER, "main", "recursion")
    assert_pass(check_recursion, line, [seed, line], state)


# FTA2's full I5 (two prime factorizations of one n are equal; lengths v1
# and v4 may differ), processed form: twin primeFactorSeq premises, v4 the
# partner of v1 (D-587).
_FULL_I5_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1,v2,v3](primeFactorSeq[N,s,+,*,i0,i1,i2,v1,v2,v3])"
    "(>[v4,v5](primeFactorSeq[N,s,+,*,i0,i1,i2,v4,v5,v3])(=[v2,v5]))))")

# Injectivity of s: twin in2 premises, v3 the partner of v1.
_S_INJECTIVE_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1,v2](in2[v1,v2,s])(>[v3](in2[v3,v2,s])(=[v1,v3]))))")


@register
def test_pos_twin_induction_partner_full_i5():
    """Exchanging the twin premises of the full I5 gives the same lemma after
    normalization (the equality head read unordered): v4 is v1's partner."""
    premises, head = disintegrate_implication_full(_FULL_I5_PROCESSED)
    assert _twin_induction_partner(list(premises), head, "v1", {"v1", "v4"}) == "v4"


@register
def test_pos_recursion_twin_weak_hypothesis_leaves_partner_free():
    """The weak step chapter of a twin conjecture asserts the hypothesis at
    rec with the partner v3 universal (bound at its first premise)."""
    state = make_state_with_binaries(("FTA",))
    set_chapter_context(state, thm=(_S_INJECTIVE_PROCESSED, "induction", "v1"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v1,s])", "main", "recursion")
    line = make_proof_line(
        "(>[w1](in2[rec,w1,s])(>[w2](in2[w2,w1,s])(=[rec,w2])))",
        "main", "recursion")
    assert_pass(check_recursion, line, [seed, line], state)


@register
def test_pos_recursion_twin_partner_in_one_premise_is_bound():
    """The twin partner v4 occurs in its own premise only (v2 and v5 are
    fixed): the weak hypothesis binds it there, as the prover binds every
    name it does not fix (D-587)."""
    state = make_state_with_binaries(("FTA",))
    theorem = ("(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
               "(>[v1,v2,v3](in3[v1,v2,v3,+])(>[v4,v5](in3[v4,v5,v3,+])(=[v2,v5]))))")
    set_chapter_context(state, thm=(theorem, "induction", "v1"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v1,s])", "main", "recursion")
    line = make_proof_line(
        "(>[w1](in3[rec,v2,w1,+])(>[w2](in3[w2,v5,w1,+])(=[v2,v5])))",
        "main", "recursion")
    assert_pass(check_recursion, line, [seed, line], state)


# A sequence v2 on [0, v1] that only its own premise holds: v2 is no digit, so
# the weak hypothesis does not fix it.
_ONE_PREMISE_NAME_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1,v2](sequence[N,+,i0,v1,v2])(>[v3](in2[v1,v3,s])(preorder[N,+,v1,v3]))))")


@register
def test_pos_recursion_name_in_one_premise_is_bound():
    """A name that is not fixed and that one premise alone holds (the
    sequence v2) is bound at that premise in the weak hypothesis: the prover
    binds every name it does not fix
    (ImplicationBuilder::reconstructImplicationFullBind)."""
    state = make_state_with_binaries(("FTA",))
    set_chapter_context(state, thm=(_ONE_PREMISE_NAME_PROCESSED, "induction", "v1"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v1,s])", "main", "recursion")
    line = make_proof_line(
        "(>[w2](sequence[N,+,i0,rec,w2])(>[w3](in2[rec,w3,s])(preorder[N,+,rec,w3])))",
        "main", "recursion")
    assert_pass(check_recursion, line, [seed, line], state)


# The fixed arguments of a weak hypothesis never include a value that changes
# with the induction variable (D-1012).
# The fixture has no power, so ENT2's rows C1 and E8 appear in the same shape
# with in3[a,n,p,*] (a*n = p) in its place.
_C1_SHAPE_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1,v2](in2[v1,v2,s])(>[v3,v4](in3[v2,v3,v4,*])"
    "(>[v5](in2[v5,v4,s])(preorder[N,*,v1,v5])))))")

_E8_SHAPE_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1](preorder[N,+,i2,v1])(>[v2,v3](in3[v1,v2,v3,*])"
    "(preorder[N,+,v2,v3]))))")

_NAMED_VALUE_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1](preorder[N,+,i2,v1])(>[v2,v3](in3[v1,v2,v3,*])"
    "(>[v4](in3[v2,v2,v4,*])(preorder[N,+,v2,v3])))))")

_SHARED_PRODUCT_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1,v2,v3](in3[v1,v2,v3,*])(>[v4,v5](in3[v4,v5,v3,*])"
    "(preorder[N,+,v4,v5]))))")

_PARTLY_FIXED_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1,v2,v3](in3[v1,v2,v3,*])(>[v4](in3[i2,i2,v4,*])"
    "(>[v5](in3[v5,v4,v3,*])(preorder[N,+,v1,v5])))))")

_ANCHOR_INPUT_CONFLICT_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1,v2](strictOrder[N,+,v1,v2])(>[v3](in3[v1,v1,v3,*])"
    "(>[v4](in3[v2,v2,v4,*])(>[v5](in3[v5,i2,v4,+])(preorder[N,*,v3,v5]))))))")

_ALL_ANCHOR_INPUT_CONFLICT_PROCESSED = (
    "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    "(>[v1,v2](in2[v1,v2,s])(>[](in3[i2,i2,v2,*])"
    "(>[v3](in[v3,N])(preorder[N,+,v1,v3])))))")


@register
def test_pos_recursion_weak_hypothesis_value_of_induction_variable_varies():
    """C1 shape, s(b) = a, a*k = p, s(c) = p => b | c, induction on k (v3):
    p (v4) is computed from k, and s(c) = p would fix it from the fixed c
    (v5), so c varies too. b and a stay fixed; p and c are bound."""
    state = make_state_with_binaries(("FTA",))
    set_chapter_context(state, thm=(_C1_SHAPE_PROCESSED, "induction", "v3"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v3,s])", "main", "recursion")
    line = make_proof_line(
        "(>[](in2[v1,v2,s])(>[w1](in3[v2,rec,w1,*])(>[w2](in2[w2,w1,s])"
        "(preorder[N,*,v1,w2]))))",
        "main", "recursion")
    assert_pass(check_recursion, line, [seed, line], state)


@register
def test_pos_recursion_weak_hypothesis_value_computed_once():
    """E8 shape, 2 <= a, a*n = p => n <= p, induction on n (v2): p varies
    with n and no other premise computes it, so a stays fixed."""
    state = make_state_with_binaries(("FTA",))
    set_chapter_context(state, thm=(_E8_SHAPE_PROCESSED, "induction", "v2"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v2,s])", "main", "recursion")
    line = make_proof_line(
        "(>[](preorder[N,+,i2,v1])(>[w1](in3[v1,rec,w1,*])(preorder[N,+,rec,w1])))",
        "main", "recursion")
    assert_pass(check_recursion, line, [seed, line], state)


@register
def test_pos_recursion_weak_hypothesis_binds_a_value_named_once():
    """2 <= a, a*n = p, n*n = e => n <= p, induction on n (v2): e (v4) is
    named by one premise and used nowhere else. The prover binds every
    universal name, so the hypothesis binds e at its premise."""
    state = make_state_with_binaries(("FTA",))
    set_chapter_context(state, thm=(_NAMED_VALUE_PROCESSED, "induction", "v2"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v2,s])", "main", "recursion")
    line = make_proof_line(
        "(>[](preorder[N,+,i2,v1])(>[w1](in3[v1,rec,w1,*])"
        "(>[w2](in3[rec,rec,w2,*])(preorder[N,+,rec,w1]))))",
        "main", "recursion")
    assert_pass(check_recursion, line, [seed, line], state)


@register
def test_pos_recursion_weak_hypothesis_conflict_makes_both_inputs_vary():
    """a*b = n, c*d = n => c <= d, induction on a (v1): n (v3) varies, and
    c*d = n would fix it from the fixed c and d (v4, v5), so both vary.
    Only b (v2) stays fixed."""
    state = make_state_with_binaries(("FTA",))
    set_chapter_context(state, thm=(_SHARED_PRODUCT_PROCESSED, "induction", "v1"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v1,s])", "main", "recursion")
    line = make_proof_line(
        "(>[w1](in3[rec,v2,w1,*])(>[w2,w3](in3[w2,w3,w1,*])(preorder[N,+,w2,w3])))",
        "main", "recursion")
    assert_pass(check_recursion, line, [seed, line], state)


@register
def test_pos_recursion_weak_hypothesis_partly_fixed_inputs_keep_their_digit():
    """a*b = n, 2*2 = d, c*d = n => a <= c, induction on a (v1): n (v3)
    varies, but c*d = n has the fixed c (v5) and d (v4), which nothing fixes
    (its inputs are anchor arguments), so it is no conflict and c stays
    fixed with b (v2)."""
    state = make_state_with_binaries(("FTA",))
    set_chapter_context(state, thm=(_PARTLY_FIXED_PROCESSED, "induction", "v1"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v1,s])", "main", "recursion")
    line = make_proof_line(
        "(>[w1](in3[rec,v2,w1,*])(>[w2](in3[i2,i2,w2,*])(>[](in3[v5,w2,w1,*])"
        "(preorder[N,+,rec,v5]))))",
        "main", "recursion")
    assert_pass(check_recursion, line, [seed, line], state)


@register
def test_pos_recursion_weak_hypothesis_conflict_with_anchor_input():
    """C7 shape, n < m, n*n = f, m*m = g, e + 2 = g => f | e, induction on m
    (v2): g (v4) varies with m, and e + 2 = g has fixed input e (v5) plus
    anchor constant i2, so e varies too (D-1145).
    Only n (v1) and f (v3) stay fixed; g and e are bound."""
    state = make_state_with_binaries(("FTA",))
    set_chapter_context(state, thm=(_ANCHOR_INPUT_CONFLICT_PROCESSED, "induction", "v2"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v2,s])", "main", "recursion")
    line = make_proof_line(
        "(>[](strictOrder[N,+,v1,rec])(>[](in3[v1,v1,v3,*])"
        "(>[w1](in3[rec,rec,w1,*])(>[w2](in3[w2,i2,w1,+])(preorder[N,*,v3,w2])))))",
        "main", "recursion")
    assert_pass(check_recursion, line, [seed, line], state)


@register
def test_pos_recursion_weak_hypothesis_all_anchor_inputs_no_conflict():
    """s(a) = p, 2*2 = p, b in N => a <= b, induction on a (v1): p (v2) varies
    and 2*2 = p has only anchor inputs, so no anchor argument varies and b (v3)
    stays fixed."""
    state = make_state_with_binaries(("FTA",))
    set_chapter_context(state, thm=(_ALL_ANCHOR_INPUT_CONFLICT_PROCESSED, "induction", "v1"),
                        chapter_type="check_induction_condition")
    seed = make_proof_line("(in2[rec,v1,s])", "main", "recursion")
    line = make_proof_line(
        "(>[w1](in2[rec,w1,s])(>[](in3[i2,i2,w1,*])(>[](in[v3,N])(preorder[N,+,rec,v3]))))",
        "main", "recursion")
    assert_pass(check_recursion, line, [seed, line], state)


@register
def test_pos_strong_induction_hypothesis_text():
    """_strong_induction_hypothesis names fresh v-names past the theorem's
    numbered names and binds each non-fixed name at its first premise."""
    expected = (
        "(>[v3,v4](in3[v3,v4,v2,+])(>[]!(=[v3,v2])(>[v1](in[v1,N])"
        "(>[](in[v3,N])(>[](coprime[N,i0,s,*,v1,v3])(bez1[N,+,*,i1,v1,v3]))))))")
    assert _strong_induction_hypothesis(_G3_PROCESSED, "v2") == expected


@register
def test_pos_strong_induction_catcher_text():
    """_strong_induction_hypothesis with product rebuilds the multiplication
    catcher: the fresh multiplier first, the fresh bound name second."""
    expected = (
        "(>[v4,v3](in3[v4,v3,v2,*])(>[]!(=[v3,v2])(>[v1](in[v1,N])"
        "(>[](in[v3,N])(>[](coprime[N,i0,s,*,v1,v3])(bez1[N,+,*,i1,v1,v3]))))))")
    assert _strong_induction_hypothesis(_G3_PROCESSED, "v2", True) == expected


# ===========================================================================
#  Chapter-level: theorem goal reached (well-formed single-chapter proof)
# ===========================================================================

# Tested implicitly by other positives that pass through verify_chapter; one
# explicit positive added below in the chapter-meta section.


# ===========================================================================
#  Chapter-level meta-check passes (rig sanity for verify_chapter)
# ===========================================================================

@register
def test_pos_meta_well_formed_chapter_passes_all():
    """Build a tiny well-formed single-chapter proof and assert
    verify_chapter records ZERO failures on every meta-check we care about
    (theorem goal reached, origin, definition set consistency, origin chain
    termination)."""
    from tests.test_harness import assert_chapter_meta_pass
    chapter_thm = (
        "(>[v1](AnchorPeano[N,s,p,zero,one,two])(in[v1,N]))",
        "single chapter proof", "ref",
    )
    chapter = [
        make_proof_line("(in[v1,N])", "main", "task formulation"),
    ]
    for meta in ("theorem goal reached", "origin",
                 "definition set consistency", "bound variable uniqueness",
                 "origin chain termination"):
        assert_chapter_meta_pass(
            chapter, meta,
            chapter_thm=chapter_thm, chapter_type="single_chapter_proof",
        )


@register
def test_pos_meta_no_self_reference_recorded():
    """Without any 'theorem' rows in chapter, self-reference counter never
    records anything (success=0, failure=0). assert_chapter_meta_pass
    accepts that (zero failures)."""
    from tests.test_harness import assert_chapter_meta_pass
    chapter_thm = (
        "(>[v1](AnchorPeano[N,s,p,zero,one,two])(in[v1,N]))",
        "single chapter proof", "ref",
    )
    chapter = [
        make_proof_line("(in[v1,N])", "main", "task formulation"),
    ]
    assert_chapter_meta_pass(
        chapter, "self-reference",
        chapter_thm=chapter_thm, chapter_type="single_chapter_proof",
    )


@register
def test_pos_meta_well_formed_chapter_no_cycle():
    """Two-row chain B <- A (B cites A; no cycles)."""
    from tests.test_harness import assert_chapter_meta_pass
    chapter_thm = (
        "(>[v1](AnchorPeano[N,s,p,zero,one,two])(in[v1,N]))",
        "single chapter proof", "ref",
    )
    a = make_proof_line(
        "(in[v1,N])", "main", "task formulation",
    )
    b = make_proof_line(
        "(eq[v1,v1])", "main", "task formulation",
        "(in[v1,N])", "main",
    )
    chapter = [a, b]
    assert_chapter_meta_pass(
        chapter, "origin chain termination",
        chapter_thm=chapter_thm, chapter_type="single_chapter_proof",
    )


if __name__ == "__main__":
    sys.exit(run_all_tests())
