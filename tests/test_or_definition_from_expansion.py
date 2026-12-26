# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""An OR's definition read back from its De Morgan expansion, for any number of disjuncts."""

import unittest

from proof_export.certificate import _definition_from_expansion, or_disjuncts_from_de_morgan
from proof_export.graph import Dependency, ProofRow, parse_scoped_expression
from proof_export.mpl import parse_mpl, to_mpl

# The expansion row of HWD1's andGate (processed chapter 468 of the full run hwd1rt_full1, row 1.1c):
# the truth table of `c = a and b` as an OR of four rows, nested to the left.
AND_GATE = "(andGate[i0,i1,a,b,c])"
AND_GATE_EXPANSION = ("!(&(&(&!(and30[a,i0,b,c])!(and31[a,i0,b,i1,c]))!(and31[b,i0,a,i1,c]))"
                      "!(and30[a,i1,b,c]))")


def expansion_row(expanded, compact):
    """An `expansion` row at main citing its compact."""
    return ProofRow(1, parse_scoped_expression(expanded), "main", "expansion",
                    (Dependency(parse_scoped_expression(compact), "main"),))


def disjuncts(text):
    """The disjuncts read from one expansion, as MPL text."""
    return [to_mpl(expression) for expression in or_disjuncts_from_de_morgan(parse_mpl(text))]


class OrDisjunctsFromDeMorganTests(unittest.TestCase):
    def test_two_disjuncts(self):
        self.assertEqual(disjuncts("!(&!(p[a])!(q[b]))"), ["(p[a])", "(q[b])"])

    def test_four_disjuncts_nested_to_the_left(self):
        self.assertEqual(disjuncts(AND_GATE_EXPANSION), [
            "(and30[a,i0,b,c])", "(and31[a,i0,b,i1,c])", "(and31[b,i0,a,i1,c])", "(and30[a,i1,b,c])"])

    def test_a_negated_disjunct_keeps_its_polarity(self):
        # or2 is (=[u_1,u_2]) or !(=[u_3,u_2]): its second complement is the positive equality.
        self.assertEqual(disjuncts("!(&!(=[a,b])(=[c,b]))"), ["(=[a,b])", "!(=[c,b])"])
        self.assertEqual(disjuncts("!(&(&!(p[a])(q[a]))!(r[a]))"), ["(p[a])", "!(q[a])", "(r[a])"])

    def test_a_flat_conjunction_of_complements(self):
        self.assertEqual(disjuncts("!(&!(p[a])!(q[a])!(r[a]))"), ["(p[a])", "(q[a])", "(r[a])"])

    def test_other_shapes_assert(self):
        with self.assertRaisesRegex(AssertionError, "negated conjunction"):
            or_disjuncts_from_de_morgan(parse_mpl("!(p[a])"))
        with self.assertRaisesRegex(AssertionError, "negated conjunction"):
            or_disjuncts_from_de_morgan(parse_mpl("(&!(p[a])!(q[a]))"))
        with self.assertRaisesRegex(AssertionError, "complements an application"):
            or_disjuncts_from_de_morgan(parse_mpl("!(&(>[x](p[x])(q[x]))!(r[a]))"))


class OrDefinitionFromExpansionTests(unittest.TestCase):
    def test_a_four_row_gate_reads_as_an_or_in_its_registry_order(self):
        definition = _definition_from_expansion(expansion_row(AND_GATE_EXPANSION, AND_GATE))
        self.assertEqual(definition["head"], "andGate")
        self.assertEqual(definition["category"], "or")
        self.assertEqual(definition["arity"], 5)
        self.assertEqual(definition["signature"], "(andGate[u_1,u_2,u_3,u_4,u_5])")
        self.assertEqual(definition["definition_source"], "expansion_action")
        # GL_binary_shared.json of the run holds exactly these elements for andGate.
        self.assertEqual(definition["elements"], [
            "(and30[u_3,u_1,u_4,u_5])", "(and31[u_3,u_1,u_4,u_2,u_5])",
            "(and31[u_4,u_1,u_3,u_2,u_5])", "(and30[u_3,u_2,u_4,u_5])"])

    def test_two_disjunct_ors_of_either_polarity(self):
        definition = _definition_from_expansion(expansion_row("!(&!(p[a])!(q[b]))", "(or5[a,b])"))
        self.assertEqual((definition["category"], definition["elements"]), ("or", ["(p[u_1])", "(q[u_2])"]))
        # A negated disjunct (or2's second element) keeps its polarity (I-175).
        definition = _definition_from_expansion(expansion_row("!(&!(=[a,b])(=[c,b]))", "(or2[a,b,c])"))
        self.assertEqual((definition["category"], definition["elements"]),
                         ("or", ["(=[u_1,u_2])", "!(=[u_3,u_2])"]))

    def test_a_negated_implication_still_reads_as_an_existence(self):
        definition = _definition_from_expansion(
            expansion_row("!(>[x](in[x,N])!(p[x,a]))", "(existence3[N,a])"))
        self.assertEqual((definition["category"], definition["elements"]), ("existence", ["(in[1,u_1])", "(p[1,u_2])"]))

    def test_a_negated_positive_tail_implication_reads_as_a_negated_tail_existence(self):
        definition = _definition_from_expansion(
            expansion_row("!(>[x](in[x,A])(preorder[N,op,v,x]))", "(existence470[A,N,op,v])"))
        self.assertEqual(
            (definition["category"], definition["elements"]),
            ("existence", ["(in[1,u_1])", "!(preorder[u_2,u_3,u_4,1])"]),
        )


if __name__ == "__main__":
    unittest.main()
