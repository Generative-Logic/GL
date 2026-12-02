# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The processed graph restates an applied helper formulation with the chapter's anchor arguments."""

import unittest

from process_proof_graphs import specialize_helper_formulations

ANCHOR = ["(AnchorFTA[N,i0,s,+,*,i1,i2,id])", "main", "task formulation"]
GENERAL = "(>[W1,W2,w1,w2]!(preorder[W1,W2,w1,w2])(>[]!(=[w1,w2])!(strictOrder[W1,W2,w1,w2])))"
PLUS = "(>[w1,w2]!(preorder[N,+,w1,w2])(>[]!(=[w1,w2])!(strictOrder[N,+,w1,w2])))"
TIMES = "(>[w1,w2]!(preorder[N,*,w1,w2])(>[]!(=[w1,w2])!(strictOrder[N,*,w1,w2])))"
SCOPE = "main_boundary_contradiction_!(preorder[N,+,v2,v1])"


def applied(conclusion, operation, scope=SCOPE):
    """An implication row applying the general helper to v2, v3 with the given operation."""
    return [conclusion, scope, "implication", GENERAL, "main",
            "!(=[v2,v3])", scope, f"!(preorder[N,{operation},v2,v3])", scope]


class SpecializationTests(unittest.TestCase):
    def test_anchor_arguments_replace_their_binders(self):
        rows = [applied("!(strictOrder[N,+,v2,v3])", "+"), [GENERAL, "main", "helper formulation"], ANCHOR]
        result = specialize_helper_formulations(rows)
        self.assertEqual(result[0][3], PLUS)
        self.assertEqual(result[1], [PLUS, "main", "helper formulation"])
        self.assertEqual(len(result), 3)
        self.assertEqual(result[2], ANCHOR)

    def test_each_distinct_use_gets_its_own_row(self):
        rows = [applied("!(strictOrder[N,+,v2,v3])", "+"), applied("!(strictOrder[N,*,v2,v3])", "*"),
                applied("!(strictOrder[N,+,v4,v5])", "+"), [GENERAL, "main", "helper formulation"], ANCHOR]
        result = specialize_helper_formulations(rows)
        self.assertEqual([row[3] for row in result[:3]], [PLUS, TIMES, PLUS])
        self.assertEqual(result[3:5], [[PLUS, "main", "helper formulation"], [TIMES, "main", "helper formulation"]])
        self.assertNotIn(GENERAL, [row[0] for row in result])

    def test_binders_with_no_anchor_value_stay_bound(self):
        helper = "(>[w1]!(in[w1,V5])(>[w2](in[w2,N])!(and20[w1,V5,w2,N])))"
        rows = [["!(and20[v1,V5,v2,N])", "main", "implication", helper, "main", "!(in[v1,V5])", "main",
                 "(in[v2,N])", "main"], [helper, "main", "helper formulation"], ANCHOR]
        self.assertEqual(specialize_helper_formulations(rows), rows)

    def test_a_citation_by_another_tag_keeps_the_general_row(self):
        composed = ["(>[x]!(in2[x,y,f]))", "main", "implication composition", GENERAL, "main", "(>[x](q[x]))", "main"]
        rows = [applied("!(strictOrder[N,+,v2,v3])", "+"), composed, [GENERAL, "main", "helper formulation"], ANCHOR]
        result = specialize_helper_formulations(rows)
        self.assertEqual(result[0][3], PLUS)
        self.assertEqual(result[1], composed)
        self.assertEqual(result[2:4], [[GENERAL, "main", "helper formulation"], [PLUS, "main", "helper formulation"]])

    def test_without_a_helper_formulation_the_rows_stay(self):
        rows = [applied("!(strictOrder[N,+,v2,v3])", "+"), ANCHOR]
        self.assertIs(specialize_helper_formulations(rows), rows)

    def test_a_row_that_does_not_apply_the_helper_asserts(self):
        for conclusion in ["!(preorder[N,+,v2,v3])", "(strictOrder[N,+,v2,v3])", "!(strictOrder[N,+,v2])"]:
            with self.subTest(conclusion=conclusion), self.assertRaises(AssertionError):
                specialize_helper_formulations([applied(conclusion, "+"), [GENERAL, "main", "helper formulation"], ANCHOR])

    def test_a_captured_anchor_argument_asserts(self):
        captured = "(>[W1,W2,w1,w2]!(preorder[W1,W2,w1,w2])(>[N]!(=[w1,w2])!(strictOrder[W1,W2,w1,w2])))"
        row = applied("!(strictOrder[N,+,v2,v3])", "+")
        row[3] = captured
        with self.assertRaises(AssertionError):
            specialize_helper_formulations([row, [captured, "main", "helper formulation"], ANCHOR])


if __name__ == "__main__":
    unittest.main()
