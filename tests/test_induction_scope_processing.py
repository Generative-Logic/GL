# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.
"""Unit tests for deleting the prover's induction scopes from processed chapters."""

import unittest

from process_proof_graphs import (_chapter_scope_cells, _find_citation_cycle, _has_citation_cycle,
                                  _postorder_citation_ranks, _reachable_rows,
                                  strip_induction_scope_segments, strip_induction_scopes)

LEAF = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_7"
NESTED = LEAF + "_boundary_is_(in3[it_0_lev_2_7,5,marker,4])_it_0_lev_2_8"
BRANCH = "main_boundary_ordis_(or9[a,6,9])_((=[a,9]))"


class ChapterScopeCells(unittest.TestCase):
    def test_own_and_dependency_validities(self):
        self.assertEqual(_chapter_scope_cells(["(G)", "main", "implication", "(F)", LEAF, "(E)", "main"]),
                         [1, 4, 6])
        self.assertEqual(_chapter_scope_cells(["(S)", "main", "task formulation"]), [1])
        self.assertEqual(_chapter_scope_cells([]), [])


class ReachableRows(unittest.TestCase):
    def test_first_row_reaches_only_its_citations(self):
        rows = [
            ["(G)", "main", "implication", "(F)", "main"],
            [],
            ["(F)", "main", "task formulation"],
            ["(K)", "main", "task formulation"],
        ]
        keys = [(row[0], row[1]) if len(row) >= 2 else None for row in rows]
        self.assertEqual(_reachable_rows(rows, keys), {0, 2})

    def test_removed_rows_are_neither_start_nor_target(self):
        rows = [
            ["(G)", "main", "implication", "(F)", "main"],
            ["(F)", "main", "task formulation"],
        ]
        self.assertEqual(_reachable_rows(rows, [None, ("(F)", "main")]), {1})
        self.assertEqual(_reachable_rows(rows, [("(G)", "main"), None]), {0})
        self.assertEqual(_reachable_rows(rows, [None, None]), set())


class HasCitationCycle(unittest.TestCase):
    def test_shared_citations_are_no_cycle(self):
        self.assertFalse(_has_citation_cycle([
            ["(G)", "main", "implication", "(F)", "main", "(E)", "main"],
            ["(F)", "main", "implication", "(E)", "main"],
            ["(E)", "main", "task formulation"],
            [],
        ]))

    def test_mutual_and_self_citations_are_cycles(self):
        self.assertTrue(_has_citation_cycle([
            ["(G)", "main", "implication", "(F)", "main"],
            ["(F)", "main", "implication", "(G)", "main"],
        ]))
        self.assertTrue(_has_citation_cycle([["(G)", "main", "induction scope", "(G)", "main"]]))


class PostorderCitationRanks(unittest.TestCase):
    def test_dependencies_rank_strictly_below_dependents(self):
        rows = [
            ["(G)", "main", "implication", "(A)", "main", "(B)", "main"],
            ["(A)", "main", "implication", "(C)", "main"],
            ["(B)", "main", "task formulation"],
            ["(C)", "main", "task formulation"],
        ]
        keys = [(row[0], row[1]) for row in rows]
        ranks = _postorder_citation_ranks(rows, keys)
        self.assertEqual(set(ranks.keys()), {0, 1, 2, 3})
        self.assertLess(ranks[3], ranks[1])
        self.assertLess(ranks[1], ranks[0])
        self.assertLess(ranks[2], ranks[0])
        self.assertLess(ranks[1], ranks[2])

    def test_cyclic_input_terminates_and_ranks_every_canonical_row(self):
        rows = [
            ["(G)", "main", "implication", "(F)", "main"],
            ["(F)", "main", "implication", "(G)", "main"],
            ["(G)", "main", "task formulation"],
        ]
        keys = [(row[0], row[1]) for row in rows]
        ranks = _postorder_citation_ranks(rows, keys)
        self.assertEqual(set(ranks.keys()), {0, 1})


class StripInductionScopeSegments(unittest.TestCase):
    def test_only_induction_segments_are_deleted(self):
        self.assertEqual(strip_induction_scope_segments("main"), "main")
        self.assertEqual(strip_induction_scope_segments(LEAF), "main")
        self.assertEqual(strip_induction_scope_segments(NESTED), "main")
        self.assertEqual(strip_induction_scope_segments(LEAF + "_boundary_" + BRANCH[len("main_boundary_"):]),
                         BRANCH)
        self.assertEqual(strip_induction_scope_segments(BRANCH), BRANCH)
        self.assertEqual(strip_induction_scope_segments(BRANCH + "_boundary_is_(p[marker])_x"), BRANCH)


class StripInductionScopes(unittest.TestCase):
    def test_goal_row_takes_the_leaf_derivation(self):
        chapter = [
            ["(G)", "main", "induction scope", "(G)", NESTED],
            ["(G)", NESTED, "implication", "(F)", NESTED, "(E)", "main"],
            ["(F)", NESTED, "disintegration", "(S)", LEAF],
            ["(S)", LEAF, "zoom in", "(S)", "main"],
            ["(S)", "main", "task formulation"],
            ["(E)", "main", "task formulation"],
        ]
        self.assertEqual(strip_induction_scopes(chapter), [
            ["(G)", "main", "implication", "(F)", "main", "(E)", "main"],
            ["(F)", "main", "disintegration", "(S)", "main"],
            ["(S)", "main", "task formulation"],
            ["(E)", "main", "task formulation"],
        ])

    def test_sibling_duplicates_merge_and_their_orphans_drop(self):
        first = "main_boundary_is_(p[marker])_x"
        second = "main_boundary_is_(q[marker])_y"
        chapter = [
            ["(G)", "main", "implication", "(F)", first, "(F)", second],
            ["(F)", first, "implication", "(K)", first],
            ["(K)", first, "task formulation"],
            ["(F)", second, "implication", "(L)", second],
            ["(L)", second, "task formulation"],
        ]
        self.assertEqual(strip_induction_scopes(chapter), [
            ["(G)", "main", "implication", "(F)", "main", "(F)", "main"],
            ["(F)", "main", "implication", "(K)", "main"],
            ["(K)", "main", "task formulation"],
        ])

    def test_nested_branches_move_up_with_their_scope(self):
        inner = LEAF + "_boundary_" + BRANCH[len("main_boundary_"):]
        chapter = [
            ["(G)", "main", "induction scope", "(G)", LEAF],
            ["(G)", LEAF, "or convergence", "(H)", inner],
            ["(H)", inner, "or disintegration", "(O)", LEAF],
            ["(O)", LEAF, "task formulation"],
        ]
        self.assertEqual(strip_induction_scopes(chapter), [
            ["(G)", "main", "or convergence", "(H)", BRANCH],
            ["(H)", BRANCH, "or disintegration", "(O)", "main"],
            ["(O)", "main", "task formulation"],
        ])

    def test_chapter_without_induction_scopes_is_unchanged(self):
        chapter = [["(G)", "main", "implication", "(F)", BRANCH],
                   ["(F)", BRANCH, "task formulation"], []]
        self.assertIs(strip_induction_scopes(chapter), chapter)

    def test_identity_without_its_source_asserts(self):
        with self.assertRaises(AssertionError):
            strip_induction_scopes([["(G)", "main", "induction scope", "(G)", LEAF]])

    def test_inner_copy_citing_outer_copy_keeps_outer_without_cycle(self):
        chapter = [
            ["(G)", "main", "induction scope", "(G)", LEAF],
            ["(G)", LEAF, "implication", "(E)", LEAF],
            ["(E)", LEAF, "expansion", "(P)", LEAF],
            ["(P)", LEAF, "implication", "(S)", LEAF],
            ["(S)", LEAF, "implication", "(P)", "main"],
            ["(P)", "main", "task formulation"],
        ]
        self.assertEqual(strip_induction_scopes(chapter), [
            ["(G)", "main", "implication", "(E)", "main"],
            ["(E)", "main", "expansion", "(P)", "main"],
            ["(P)", "main", "task formulation"],
        ])

    def test_outer_copy_citing_inner_via_goal_exit_keeps_inner_without_cycle(self):
        chapter = [
            ["(G)", "main", "induction scope", "(G)", LEAF],
            ["(X)", "main", "implication", "(G)", "main"],
            ["(G)", LEAF, "implication", "(X)", LEAF],
            ["(X)", LEAF, "task formulation"],
        ]
        result = strip_induction_scopes(chapter)
        self.assertFalse(_has_citation_cycle(result))
        self.assertEqual(result, [
            ["(G)", "main", "implication", "(X)", "main"],
            ["(X)", "main", "task formulation"],
        ])

    def test_goal_row_stays_first_when_colliding_with_earlier_finished_duplicate(self):
        chapter = [
            ["(G)", LEAF, "implication", "(G)", "main"],
            ["(G)", "main", "task formulation"],
        ]
        result = strip_induction_scopes(chapter)
        self.assertFalse(_has_citation_cycle(result))
        self.assertEqual(result, [["(G)", "main", "task formulation"]])

    def test_chained_identity_collapse_keeps_canonical_source_rank(self):
        leaf1 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_1"
        leaf2 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_2"
        leaf3 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_3"
        chapter = [
            ["(G)", "main", "implication", "(A)", leaf3, "(A)", leaf2],
            ["(A)", leaf1, "zoom in", "(A)", "main"],
            ["(A)", leaf2, "zoom in", "(A)", leaf1],
            ["(A)", leaf3, "implication", "(B)", "main"],
            ["(B)", "main", "implication", "(A)", "main"],
            ["(A)", "main", "task formulation"],
        ]
        self.assertFalse(_has_citation_cycle(chapter))
        result = strip_induction_scopes(chapter)
        self.assertFalse(_has_citation_cycle(result))
        self.assertEqual(result, [
            ["(G)", "main", "implication", "(A)", "main", "(A)", "main"],
            ["(A)", "main", "task formulation"],
        ])

    def test_chained_int_scope_and_zoom_in_avoids_self_loop(self):
        leaf1 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_1"
        leaf2 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_2"
        leaf3 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_3"
        chapter = [
            ["(A)", leaf2, "task formulation"],
            ["(A)", leaf1, "implication", "(A)", leaf2],
            ["(A)", leaf3, "int scope", "(A)", leaf2],
            ["(A)", INT_P, "zoom in", "(A)", leaf3],
        ]
        self.assertFalse(_has_citation_cycle(chapter))
        result = strip_induction_scopes(chapter)
        self.assertFalse(_has_citation_cycle(result))
        self.assertEqual(result, [["(A)", "main", "task formulation"]])

    def test_duplicate_raw_row_cannot_alias_canonical_rank_after_identity_collapse(self):
        leaf1 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_1"
        chapter = [
            ["(G)", "main", "implication", "(A)", "main"],
            ["(A)", leaf1, "task formulation"],
            ["(A)", leaf1, "implication", "(B)", "main"],
            ["(B)", "main", "implication", "(A)", "main"],
            ["(A)", "main", "induction scope", "(A)", leaf1],
        ]
        self.assertFalse(_has_citation_cycle(chapter))
        result = strip_induction_scopes(chapter)
        self.assertFalse(_has_citation_cycle(result))
        self.assertEqual(result, [
            ["(G)", "main", "implication", "(A)", "main"],
            ["(A)", "main", "task formulation"],
            ["(B)", "main", "implication", "(A)", "main"],
        ])

    def test_later_identity_row_citing_goal_preserves_goal_slot_and_deps(self):
        leaf1 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_1"
        leaf2 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_2"
        chapter = [
            ["(G)", "main", "induction scope", "(G)", leaf1],
            ["(X)", "main", "task formulation"],
            ["(G)", leaf2, "zoom in", "(G)", "main"],
            ["(G)", leaf1, "implication", "(Y)", "main"],
            ["(Y)", "main", "task formulation"],
        ]
        self.assertFalse(_has_citation_cycle(chapter))
        result = strip_induction_scopes(chapter)
        self.assertFalse(_has_citation_cycle(result))
        self.assertEqual(result, [
            ["(G)", "main", "implication", "(Y)", "main"],
            ["(X)", "main", "task formulation"],
            ["(Y)", "main", "task formulation"],
        ])

    def test_two_identity_chains_sharing_source_keep_source_at_earliest_slot(self):
        leaf1 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_1"
        leaf2 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_2"
        leaf3 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_3"
        chapter = [
            ["(G)", "main", "implication", "(A)", "main", "(A)", leaf1],
            ["(A)", "main", "induction scope", "(A)", leaf2],
            ["(A)", leaf1, "zoom in", "(A)", leaf2],
            ["(A)", leaf2, "zoom in", "(A)", leaf3],
            ["(A)", leaf3, "task formulation"],
        ]
        self.assertFalse(_has_citation_cycle(chapter))
        result = strip_induction_scopes(chapter)
        self.assertFalse(_has_citation_cycle(result))
        self.assertEqual(result, [
            ["(G)", "main", "implication", "(A)", "main", "(A)", "main"],
            ["(A)", "main", "task formulation"],
        ])

    def test_three_way_goal_collision_with_leading_empty_row(self):
        leaf1 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_1"
        leaf2 = "main_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_2"
        chapter = [
            [],
            ["(G)", "main", "implication", "(G)", leaf1],
            ["(G)", leaf1, "implication", "(G)", leaf2],
            ["(G)", leaf2, "task formulation"],
        ]
        self.assertFalse(_has_citation_cycle(chapter))
        result = strip_induction_scopes(chapter)
        self.assertFalse(_has_citation_cycle(result))
        self.assertEqual(result, [
            [],
            ["(G)", "main", "task formulation"],
        ])


# Int scopes of premise-bound integrations (D-578).
INT_P = "main_boundary_int_scope_(primeFactorSeq[1,3,4,5,2,6,7,9,10,11])_int_0_lev_3_0"
INT_Q = "main_boundary_int_scope_(primeFactorSeq[1,3,4,5,2,6,7,9,12,11])_int_0_lev_3_2"


class StripIntScopeSegments(unittest.TestCase):
    def test_int_scope_segments_are_deleted(self):
        self.assertEqual(strip_induction_scope_segments(INT_P), "main")
        self.assertEqual(strip_induction_scope_segments(INT_P + "_boundary_" + BRANCH[len("main_boundary_"):]),
                         BRANCH)
        self.assertEqual(strip_induction_scope_segments(LEAF + "_boundary_int_scope_(p[1,9])_x"), "main")

    def test_witness_names_and_other_payloads_stay(self):
        trial = "main_boundary_integration_int_0_lev_6_119"
        self.assertEqual(strip_induction_scope_segments(trial), trial)
        subproof = "main_boundary_(implication3[int_0_lev_3_0,9])"
        self.assertEqual(strip_induction_scope_segments(subproof), subproof)


class StripIntScopes(unittest.TestCase):
    def test_promoted_rows_take_the_leaf_derivations(self):
        chapter = [
            ["(G)", "main", "implication", "(A)", "main", "(B)", "main"],
            ["(A)", "main", "int scope", "(A)", INT_P],
            ["(A)", INT_P, "implication", "(R)", INT_P],
            ["(R)", INT_P, "disintegration", "(S)", INT_P],
            ["(S)", INT_P, "zoom in", "(S)", "main"],
            ["(S)", "main", "task formulation"],
            ["(B)", "main", "int scope", "(B)", INT_Q],
            ["(B)", INT_Q, "implication", "(T)", "main"],
            ["(T)", "main", "task formulation"],
        ]
        self.assertEqual(strip_induction_scopes(chapter), [
            ["(G)", "main", "implication", "(A)", "main", "(B)", "main"],
            ["(A)", "main", "implication", "(R)", "main"],
            ["(R)", "main", "disintegration", "(S)", "main"],
            ["(S)", "main", "task formulation"],
            ["(B)", "main", "implication", "(T)", "main"],
            ["(T)", "main", "task formulation"],
        ])

    def test_sibling_int_scopes_merge_their_duplicates(self):
        chapter = [
            ["(G)", "main", "implication", "(F)", INT_P, "(F)", INT_Q],
            ["(F)", INT_P, "implication", "(K)", INT_P],
            ["(K)", INT_P, "task formulation"],
            ["(F)", INT_Q, "implication", "(L)", INT_Q],
            ["(L)", INT_Q, "task formulation"],
        ]
        self.assertEqual(strip_induction_scopes(chapter), [
            ["(G)", "main", "implication", "(F)", "main", "(F)", "main"],
            ["(F)", "main", "implication", "(K)", "main"],
            ["(K)", "main", "task formulation"],
        ])

    def test_an_induction_scope_inside_an_int_scope_strips_with_it(self):
        nested = INT_P + "_boundary_is_(in3[2,3,marker,4])_it_0_lev_2_7"
        chapter = [
            ["(G)", "main", "int scope", "(G)", INT_P],
            ["(G)", INT_P, "induction scope", "(G)", nested],
            ["(G)", nested, "implication", "(F)", "main"],
            ["(F)", "main", "task formulation"],
        ]
        self.assertEqual(strip_induction_scopes(chapter), [
            ["(G)", "main", "implication", "(F)", "main"],
            ["(F)", "main", "task formulation"],
        ])

    def test_lone_int_scope_row_asserts(self):
        with self.assertRaises(AssertionError):
            strip_induction_scopes([["(G)", "main", "int scope", "(G)", INT_P]])


# `_if_` scopes of induction hypothesis firings (D-723).
IF_A = "main_boundary_if_(in[rec,1])(in3[rec,5,9,+])"
IF_B = "main_boundary_if_(in[rec,1])(in3[rec,6,9,+])"


class StripIfScopeSegments(unittest.TestCase):
    def test_if_scope_segments_are_deleted(self):
        self.assertEqual(strip_induction_scope_segments(IF_A), "main")
        self.assertEqual(strip_induction_scope_segments(LEAF + "_boundary_if_(in3[it_0_lev_2_7,5,9,+])"), "main")
        self.assertEqual(strip_induction_scope_segments(IF_A + "_boundary_" + BRANCH[len("main_boundary_"):]),
                         BRANCH)

    def test_other_payloads_stay(self):
        subproof = "main_boundary_(implication3[if_0,9])"
        self.assertEqual(strip_induction_scope_segments(subproof), subproof)
        self.assertEqual(strip_induction_scope_segments(BRANCH), BRANCH)


class StripIfScopes(unittest.TestCase):
    def test_goal_leaving_an_if_scope_takes_its_derivation(self):
        chapter = [
            ["(G)", "main", "induction scope", "(G)", IF_A],
            ["(G)", IF_A, "implication", "(H)", IF_A, "(F)", "main"],
            ["(H)", IF_A, "implication", "(R)", "main", "(P)", "main"],
            ["(R)", "main", "task formulation"],
            ["(P)", "main", "task formulation"],
            ["(F)", "main", "task formulation"],
        ]
        self.assertEqual(strip_induction_scopes(chapter), [
            ["(G)", "main", "implication", "(H)", "main", "(F)", "main"],
            ["(H)", "main", "implication", "(R)", "main", "(P)", "main"],
            ["(R)", "main", "task formulation"],
            ["(P)", "main", "task formulation"],
            ["(F)", "main", "task formulation"],
        ])

    def test_sibling_firings_merge_their_duplicates(self):
        chapter = [
            ["(G)", "main", "implication", "(H)", IF_A, "(H)", IF_B],
            ["(H)", IF_A, "implication", "(R)", "main", "(P)", "main"],
            ["(R)", "main", "task formulation"],
            ["(P)", "main", "task formulation"],
            ["(H)", IF_B, "implication", "(R)", "main", "(Q)", "main"],
            ["(Q)", "main", "task formulation"],
        ]
        self.assertEqual(strip_induction_scopes(chapter), [
            ["(G)", "main", "implication", "(H)", "main", "(H)", "main"],
            ["(H)", "main", "implication", "(R)", "main", "(P)", "main"],
            ["(R)", "main", "task formulation"],
            ["(P)", "main", "task formulation"],
        ])

    def test_lone_exit_row_from_an_if_scope_asserts(self):
        with self.assertRaises(AssertionError):
            strip_induction_scopes([["(G)", "main", "induction scope", "(G)", IF_A]])

    def test_find_citation_cycle_reports_closed_path(self):
        acyclic = [
            ["(A)", "main", "implication", "(B)", "main"],
            ["(B)", "main", "task formulation"],
        ]
        self.assertIsNone(_find_citation_cycle(acyclic))
        cyclic = [
            ["(G)", "main", "implication", "(A)", "main"],
            ["(A)", "main", "implication", "(B)", "main"],
            ["(B)", "main", "expansion", "(A)", "main"],
        ]
        self.assertEqual(_find_citation_cycle(cyclic), [1, 2, 1])
        self_loop = [["(G)", "main", "implication", "(G)", "main"]]
        self.assertEqual(_find_citation_cycle(self_loop), [0, 0])

    def test_row_zero_stripped_duplicate_is_preserved(self):
        chapter = [
            ["(G)", LEAF, "implication", "(B)", "main"],
            ["(G)", "main", "task formulation"],
            ["(B)", "main", "task formulation"],
        ]
        self.assertEqual(strip_induction_scopes(chapter), [
            ["(G)", "main", "implication", "(B)", "main"],
            ["(B)", "main", "task formulation"],
        ])

    def test_unstripped_row_wins_over_stripped_duplicate_and_breaks_cycle(self):
        # Mirrors ENT2's (hasMinimum[1,4,9]) chapter: inside _is_..., S cites
        # P@main while P@_is_... disintegrates from S@_is_...; main has an
        # acyclic derivation of P@main. Keeping P@main over the stripped
        # P@_is_... copy breaks the cycle and drops the dead local bridge.
        chapter = [
            ["(G)", "main", "implication", "(S)", LEAF, "(P)", LEAF],
            ["(S)", LEAF, "implication", "(P)", "main"],
            ["(P)", LEAF, "disintegration", "(C)", LEAF],
            ["(C)", LEAF, "expansion", "(S)", LEAF],
            ["(P)", "main", "implication", "(B)", "main"],
            ["(B)", "main", "task formulation"],
        ]
        self.assertFalse(_has_citation_cycle(chapter))
        self.assertEqual(strip_induction_scopes(chapter), [
            ["(G)", "main", "implication", "(S)", "main", "(P)", "main"],
            ["(S)", "main", "implication", "(P)", "main"],
            ["(P)", "main", "implication", "(B)", "main"],
            ["(B)", "main", "task formulation"],
        ])


if __name__ == "__main__":
    unittest.main()
