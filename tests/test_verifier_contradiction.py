# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Failure tests for contradiction / vacuous truth checkers.

Each test injects exactly ONE subtle malformation. See
``tests/test_harness.py`` for fixtures and runner.

The contradiction-scope section also holds the accepted cases of the
polarity rule (D-1014): a scope
``contradiction_<P>`` assumes the negation of its product ``P``, ``S`` for
``P = !S`` and ``!P`` for a positive ``P``, each beside its rejected twin.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tests.test_harness import (  # noqa: E402
    register, make_state_with_binaries, make_proof_line,
    assert_failure, assert_pass, run_all_tests,
)
from verifier import (  # noqa: E402
    check_contradiction, check_task_formulation, check_vacuous_truth,
    verify_chapter,
)


# ===========================================================================
#  tag: contradiction
# ===========================================================================

@register
def test_contradiction_namespace_not_main():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "!(in[a,N])",
        "main_boundary_orint_X_((=[a,b]))",
        "contradiction",
        "(in[a,N])", "main",
        "!(in[a,N])", "main",
        "(in[a,N])", "main",
    )
    assert_failure(check_contradiction, line, [line], state)


@register
def test_contradiction_rest_empty():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("!(in[a,N])", "main", "contradiction")
    assert_failure(check_contradiction, line, [line], state)


@register
def test_contradiction_rest_too_short():
    """rest has 5 entries; need >=6."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "!(in[a,N])", "main", "contradiction",
        "(in[a,N])", "main",
        "!(in[a,N])", "main",
        "(in[a,N])",
    )
    assert_failure(check_contradiction, line, [line], state)


@register
def test_contradiction_expr_ns_not_main():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "!(in[a,N])", "main", "contradiction",
        "(in[a,N])", "main_boundary_orint_X_((=[a,b]))",
        "!(in[a,N])", "main",
        "(in[a,N])", "main",
    )
    assert_failure(check_contradiction, line, [line], state)


@register
def test_contradiction_neg_ns_not_main():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "!(in[a,N])", "main", "contradiction",
        "(in[a,N])", "main",
        "!(in[a,N])", "main_boundary_orint_X_((=[a,b]))",
        "(in[a,N])", "main",
    )
    assert_failure(check_contradiction, line, [line], state)


@register
def test_contradiction_clean_ns_not_main():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "!(in[a,N])", "main", "contradiction",
        "(in[a,N])", "main",
        "!(in[a,N])", "main",
        "(in[a,N])", "main_boundary_orint_X_((=[a,b]))",
    )
    assert_failure(check_contradiction, line, [line], state)


@register
def test_contradiction_line_expr_not_negated_clean_op():
    """line.expression != '!' + clean_op."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "!(in[a,M])",   # not "!" + "(in[a,N])"
        "main", "contradiction",
        "(in[a,N])", "main",
        "!(in[a,N])", "main",
        "(in[a,N])", "main",
    )
    assert_failure(check_contradiction, line, [line], state)


@register
def test_contradiction_positive_expr_clean_op_not_its_negation():
    """Complement polarity requires clean_op == '!' + line.expression;
    a positive row with an unrelated clean_op is rejected."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(in[a,N])", "main", "contradiction",
        "(in[a,N])", "main",
        "!(in[a,N])", "main",
        "!(in[b,N])", "main",
    )
    assert_failure(check_contradiction, line, [line], state)


@register
def test_contradiction_expr_and_neg_unrelated():
    """expr and neg_expr are NOT negations of each other."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "!(in[a,N])", "main", "contradiction",
        "(in[a,N])", "main",
        "!(in[b,N])", "main",    # different expression
        "(in[a,N])", "main",
    )
    assert_failure(check_contradiction, line, [line], state)


@register
def test_contradiction_clean_op_missing_from_chapter():
    """clean_op doesn't appear in chapter as task formulation."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "!(in[a,N])", "main", "contradiction",
        "(in[a,N])", "main",
        "!(in[a,N])", "main",
        "(in[a,N])", "main",
    )
    # Chapter has ONLY the contradiction row; no task formulation row.
    assert_failure(check_contradiction, line, [line], state)


@register
def test_contradiction_clean_op_present_but_wrong_tag():
    """clean_op exists in chapter but tagged as something other than
    'task formulation' -> reject."""
    state = make_state_with_binaries(("Peano",))
    contr_line = make_proof_line(
        "!(in[a,N])", "main", "contradiction",
        "(in[a,N])", "main",
        "!(in[a,N])", "main",
        "(in[a,N])", "main",
    )
    impostor = make_proof_line(
        "(in[a,N])", "main", "implication",   # wrong tag
        "(>[v1](in[v1,N])(in[v1,N]))", "main",
        "(in[a,N])", "main",
    )
    chapter = [contr_line, impostor]
    assert_failure(check_contradiction, contr_line, chapter, state)


# ===========================================================================
#  contradiction scopes: the assumption is the negation of the product
# ===========================================================================

# A positive product (the existence head of an induction step block) and a
# negated compound product nested inside it.
POSITIVE_SCOPE = "main_boundary_contradiction_(=[a,b])"
NESTED_SCOPE = POSITIVE_SCOPE + "_boundary_contradiction_!(=[b,a])"
NEGATED_SCOPE = "main_boundary_contradiction_!(=[a,b])"


@register
def test_task_formulation_positive_product_assumes_its_negation():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("!(=[a,b])", POSITIVE_SCOPE, "task formulation")
    assert_pass(check_task_formulation, line, [line], state)


@register
def test_task_formulation_positive_product_rejects_the_product_itself():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("(=[a,b])", POSITIVE_SCOPE, "task formulation")
    assert_failure(check_task_formulation, line, [line], state)


@register
def test_task_formulation_positive_product_rejects_an_unrelated_expression():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("!(=[b,a])", POSITIVE_SCOPE, "task formulation")
    assert_failure(check_task_formulation, line, [line], state)


@register
def test_task_formulation_negated_product_assumes_the_positive():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("(=[a,b])", NEGATED_SCOPE, "task formulation")
    assert_pass(check_task_formulation, line, [line], state)


@register
def test_task_formulation_negated_product_rejects_the_product_itself():
    """The wrong polarity of the negated-compound form stays rejected."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("!(=[a,b])", NEGATED_SCOPE, "task formulation")
    assert_failure(check_task_formulation, line, [line], state)


@register
def test_task_formulation_nested_negated_product_inside_a_positive_one():
    """Only the last scope segment counts: the inner scope assumes (=[b,a])."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("(=[b,a])", NESTED_SCOPE, "task formulation")
    assert_pass(check_task_formulation, line, [line], state)
    outer = make_proof_line("!(=[a,b])", NESTED_SCOPE, "task formulation")
    assert_failure(check_task_formulation, outer, [outer], state)


@register
def test_contradiction_scoped_positive_product_at_the_parent():
    """The product lands at the scope's parent; it cites a statement inside
    the scope and that statement's negation at an ancestor."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(=[a,b])", "main", "contradiction",
        "!(=[b,a])", POSITIVE_SCOPE,
        "(=[b,a])", "main",
    )
    assert_pass(check_contradiction, line, [line], state)


@register
def test_contradiction_scoped_negated_product_cites_the_outer_assumption():
    """The inner product lands at the outer contradiction scope and cites the
    outer assumption there as the negation."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "!(=[b,a])", POSITIVE_SCOPE, "contradiction",
        "(=[a,b])", NESTED_SCOPE,
        "!(=[a,b])", POSITIVE_SCOPE,
    )
    assert_pass(check_contradiction, line, [line], state)


@register
def test_contradiction_scoped_positive_product_of_another_scope():
    """The row's expression must be the product its scope names."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(=[b,a])", "main", "contradiction",
        "!(=[b,a])", POSITIVE_SCOPE,
        "(=[b,a])", "main",
    )
    assert_failure(check_contradiction, line, [line], state)


def _positive_product_chapter_counters(rows):
    """Run ``verify_chapter`` on a theorem ``b = a => a = b`` and return its
    counters."""
    state = make_state_with_binaries(("Peano",))
    theorem = ("(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
               "(>[a,b](=[b,a])(=[a,b])))", "single chapter proof", "ref")
    verify_chapter("test_chapter.txt", rows, "single_chapter_proof", state, theorem)
    return state.tag_counters


@register
def test_positive_product_chapter_passes_the_scope_checks():
    """The rows of a refuted positive-product scope, with a negated-compound
    scope nested in it, pass every check that reads the scope's rows."""
    rows = [
        make_proof_line("(=[a,b])", "main", "contradiction",
                        "!(=[b,a])", POSITIVE_SCOPE, "(=[b,a])", "main", line_no=1),
        make_proof_line("!(=[b,a])", POSITIVE_SCOPE, "contradiction",
                        "(=[a,b])", NESTED_SCOPE, "!(=[a,b])", POSITIVE_SCOPE, line_no=2),
        make_proof_line("(=[a,b])", NESTED_SCOPE, "symmetry of equality",
                        "(=[b,a])", NESTED_SCOPE, line_no=3),
        make_proof_line("(=[b,a])", NESTED_SCOPE, "task formulation", line_no=4),
        make_proof_line("!(=[a,b])", POSITIVE_SCOPE, "task formulation", line_no=5),
        make_proof_line("(=[b,a])", "main", "task formulation", line_no=6),
    ]
    counters = _positive_product_chapter_counters(rows)
    expected_successes = {"task formulation": 3, "contradiction": 2,
                          "contradiction trace": 2, "symmetry of equality": 1,
                          "bound variable uniqueness": 6}
    for name, successes in expected_successes.items():
        counter = counters.get(name)
        assert counter is not None and counter.failure == 0 and counter.success == successes, (
            f"{name}: {None if counter is None else (counter.success, counter.failure)}")
    origin = counters.get("origin")
    assert origin is None or origin.failure == 0, (origin.success, origin.failure)


# ===========================================================================
#  tag: vacuous truth
# ===========================================================================

@register
def test_vacuous_truth_namespace_not_main():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(eq[v1,v1])",
        "main_boundary_orint_X_((=[a,b]))",
        "vacuous truth",
        "(in[v1,N])", "main",
        "!(in[v1,N])", "main",
        "(some_lb_key)", "main",
    )
    assert_failure(check_vacuous_truth, line, [line], state)


@register
def test_vacuous_truth_rest_empty():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line("(eq[v1,v1])", "main", "vacuous truth")
    assert_failure(check_vacuous_truth, line, [line], state)


@register
def test_vacuous_truth_rest_too_short():
    """5 entries instead of >=6."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(eq[v1,v1])", "main", "vacuous truth",
        "(in[v1,N])", "main",
        "!(in[v1,N])", "main",
        "(some_lb_key)",
    )
    assert_failure(check_vacuous_truth, line, [line], state)


@register
def test_vacuous_truth_ns1_not_main():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(eq[v1,v1])", "main", "vacuous truth",
        "(in[v1,N])", "main_boundary_orint_X_((=[a,b]))",
        "!(in[v1,N])", "main",
        "(some_lb_key)", "main",
    )
    assert_failure(check_vacuous_truth, line, [line], state)


@register
def test_vacuous_truth_ns2_not_main():
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(eq[v1,v1])", "main", "vacuous truth",
        "(in[v1,N])", "main",
        "!(in[v1,N])", "main_boundary_orint_X_((=[a,b]))",
        "(some_lb_key)", "main",
    )
    assert_failure(check_vacuous_truth, line, [line], state)


@register
def test_vacuous_truth_ns3_not_main():
    """rest[5] (lb_key's ns) is not main."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(eq[v1,v1])", "main", "vacuous truth",
        "(in[v1,N])", "main",
        "!(in[v1,N])", "main",
        "(some_lb_key)", "main_boundary_orint_X_((=[a,b]))",
    )
    assert_failure(check_vacuous_truth, line, [line], state)


@register
def test_vacuous_truth_pair_not_negations():
    """expr and neg_expr are unrelated."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(eq[v1,v1])", "main", "vacuous truth",
        "(in[v1,N])", "main",
        "!(in[v2,N])", "main",   # different vars; not a negation pair
        "(some_lb_key)", "main",
    )
    assert_failure(check_vacuous_truth, line, [line], state)


@register
def test_vacuous_truth_negation_has_extra_char():
    """neg_expr almost equals '!' + expr but has trailing junk."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(eq[v1,v1])", "main", "vacuous truth",
        "(in[v1,N])", "main",
        "!(in[v1,N])-trailing", "main",
        "(some_lb_key)", "main",
    )
    assert_failure(check_vacuous_truth, line, [line], state)


@register
def test_vacuous_truth_both_unnegated():
    """Neither expr nor neg_expr starts with '!'."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(eq[v1,v1])", "main", "vacuous truth",
        "(in[v1,N])", "main",
        "(in[v1,N])", "main",    # same expression, not a negation
        "(some_lb_key)", "main",
    )
    assert_failure(check_vacuous_truth, line, [line], state)


@register
def test_vacuous_truth_both_negated():
    """Both expr and neg_expr start with '!'."""
    state = make_state_with_binaries(("Peano",))
    line = make_proof_line(
        "(eq[v1,v1])", "main", "vacuous truth",
        "!(in[v1,N])", "main",
        "!(in[v1,N])", "main",   # same negated, NOT a negation pair
        "(some_lb_key)", "main",
    )
    assert_failure(check_vacuous_truth, line, [line], state)


if __name__ == "__main__":
    sys.exit(run_all_tests())
