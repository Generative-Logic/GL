# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The verifier decodes a compiled OR by category: an `or<N>` or any name a loaded binary lists as an OR.

The HWD gates (`andGate`, `orGate`, `xorGate`) are configured ORs with public names. Their
entries below are those of HWD1's binary: four truth-table rows, each an `and30` / `and31`
conjunction.  `_or_disjuncts_from_compiled` (its inner `decode`) and the case-split reader
`_case_split_disjuncts` built on it must read them like an `or<N>`; an application of any
other category stays a leaf, and at the root it is no OR at all.
"""

import unittest

from verifier import _case_split_disjuncts, _or_disjuncts_from_compiled

AND_GATE = {"category": "or", "arity": 5, "signature": "(andGate[u_1,u_2,u_3,u_4,u_5])",
            "elements": ["(and30[u_3,u_1,u_4,u_5])", "(and31[u_3,u_1,u_4,u_2,u_5])",
                         "(and31[u_4,u_1,u_3,u_2,u_5])", "(and30[u_3,u_2,u_4,u_5])"]}
AND30 = {"category": "and", "arity": 4, "signature": "(and30[u_1,u_2,u_3,u_4])",
         "elements": ["(=[u_1,u_2])", "(=[u_3,u_2])", "(=[u_4,u_2])"]}
AND_GATE_LEAVES = ["(and30[a,i0,b,c])", "(and31[a,i0,b,i1,c])", "(and31[b,i0,a,i1,c])", "(and30[a,i1,b,c])"]


def binaries(**entries):
    """One loaded binary holding the given entries."""
    return [dict(entries)]


class OrDecodeByCategoryTests(unittest.TestCase):
    def test_a_public_name_or_decodes_like_an_or_n(self):
        loaded = binaries(andGate=AND_GATE, and30=AND30)
        self.assertEqual(_or_disjuncts_from_compiled("(andGate[i0,i1,a,b,c])", loaded, flatten_nested=True),
                         AND_GATE_LEAVES)
        self.assertEqual(_or_disjuncts_from_compiled("(andGate[i0,i1,a,b,c])", loaded), AND_GATE_LEAVES)

    def test_the_case_split_reader_reads_a_gate_as_its_four_rows(self):
        # The path of HWD1's 18 `or disintegration` failures before the decode by category.
        self.assertEqual(_case_split_disjuncts("(andGate[i0,i1,a,b,c])", binaries(andGate=AND_GATE)), AND_GATE_LEAVES)

    def test_a_nested_public_name_or_flattens_and_other_applications_stay_leaves(self):
        outer = {"category": "or", "arity": 5, "signature": "(outerGate[u_1,u_2,u_3,u_4,u_5])",
                 "elements": ["(andGate[u_1,u_2,u_3,u_4,u_5])", "(p[u_3])"]}
        loaded = binaries(outerGate=outer, andGate=AND_GATE, and30=AND30)
        self.assertEqual(_or_disjuncts_from_compiled("(outerGate[i0,i1,a,b,c])", loaded, flatten_nested=True),
                         AND_GATE_LEAVES + ["(p[a])"])
        self.assertEqual(_or_disjuncts_from_compiled("(outerGate[i0,i1,a,b,c])", loaded),
                         ["(andGate[i0,i1,a,b,c])", "(p[a])"])

    def test_an_application_of_another_category_or_none_is_no_or_at_the_root(self):
        loaded = binaries(andGate=AND_GATE, and30=AND30)
        self.assertIsNone(_or_disjuncts_from_compiled("(and30[a,i0,b,c])", loaded, flatten_nested=True))
        self.assertIsNone(_or_disjuncts_from_compiled("(p[a])", loaded, flatten_nested=True))
        self.assertIsNone(_or_disjuncts_from_compiled("(or7[a,b])", loaded, flatten_nested=True))

    def test_the_arity_comes_from_the_signature_when_the_entry_has_none(self):
        without_arity = {key: value for key, value in AND_GATE.items() if key != "arity"}
        loaded = binaries(andGate=without_arity)
        self.assertEqual(_or_disjuncts_from_compiled("(andGate[i0,i1,a,b,c])", loaded, flatten_nested=True),
                         AND_GATE_LEAVES)
        self.assertIsNone(_or_disjuncts_from_compiled("(andGate[i0,i1,a,b])", loaded, flatten_nested=True))

    def test_a_public_name_or_that_contains_itself_is_rejected(self):
        looping = {"category": "or", "arity": 1, "signature": "(loopGate[u_1])",
                   "elements": ["(loopGate[u_1])", "(p[u_1])"]}
        self.assertIsNone(_or_disjuncts_from_compiled("(loopGate[a])", binaries(loopGate=looping),
                                                      flatten_nested=True))

    def test_an_or_n_still_decodes_as_before(self):
        or3 = {"category": "or", "arity": 3, "signature": "(or3[u_1,u_2,u_3])",
               "elements": ["(=[u_1,X])", "(=[u_2,X])", "(=[u_3,X])"]}
        self.assertEqual(_or_disjuncts_from_compiled("(or3[a,b,c])", binaries(or3=or3), flatten_nested=True),
                         ["(=[a,X])", "(=[b,X])", "(=[c,X])"])


if __name__ == "__main__":
    unittest.main()
