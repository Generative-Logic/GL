# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Every chapter part opens with its given rows; common notation lists the anchor's axioms in a card."""
import re
import unittest
from functools import cache
from unittest.mock import Mock, patch

import generate_full_proof_graph as generator
import visu_helpers
from tests.project_notations import NOTATIONS
from proof_processing import citation_key, order_scope_rows, theorem_givens, given_prefix
from proof_reader import (block_node, row_node, expanded_rows, reader_plan, schedule_nodes, private_support,
                          disintegration_chain_source, given_units)
from proof_hierarchy import resolved_dependencies, resolved_citations
from common_proof_view import anchor_given, common_view_plan, common_source
from proof_reader_html import product_kind, axioms_card, render_reader_proof, pack_case_refutations, number_label

THEOREM = "(>[N,i0,s](AnchorT[N,i0,s])(>[a,b](P[a,b])(>[](Q[b])(R[a]))))"


def chapter():
    """A chapter stored goal first; its given rows are out of the theorem's order."""
    return [
        ["(R[a])", "main", "implication", "(>[x,y](P[x,y])(R[x]))", "main", "(P[a,b])", "main"],
        ["(P[a,b])", "main", "task formulation"],
        ["(>[x,y](P[x,y])(R[x]))", "main", "expansion", "(rule1[N])", "main"],
        ["(rule1[N])", "main", "disintegration", "(&(rule1[N])(fact1[N]))", "main"],
        ["(&(rule1[N])(fact1[N]))", "main", "expansion", "(AnchorT[N,i0,s])", "main"],
        ["(AnchorT[N,i0,s])", "main", "task formulation"],
        ["(Q[b])", "main", "task formulation"],
    ]


def ordered_chapter():
    """The chapter after processing: given rows first, stored in reverse reading order."""
    return order_scope_rows(chapter(), frozenset(), cache(citation_key), givens=theorem_givens(THEOREM))


class GivenOrderTests(unittest.TestCase):
    def test_theorem_givens_list_the_premises_in_order_and_the_negated_conclusion(self):
        self.assertEqual(theorem_givens(THEOREM), (("(AnchorT[N,i0,s])", "(P[a,b])", "(Q[b])"), "!(R[a])"))
        self.assertEqual(theorem_givens("(>[N](AnchorT[N])!(R[N]))")[1], "(R[N])")
        with self.assertRaisesRegex(AssertionError, "anchor"):
            theorem_givens("(R[a])")

    def test_processing_opens_with_the_anchor_its_chain_and_the_premises_in_theorem_order(self):
        for flags in (dict(), dict(group_private=True), dict(group_frontier=True), dict(group_search=True)):
            rows = order_scope_rows(chapter(), frozenset(), cache(citation_key), givens=theorem_givens(THEOREM), **flags)
            self.assertEqual([row[0] for row in reversed(rows)],
                             ["(AnchorT[N,i0,s])", "(&(rule1[N])(fact1[N]))", "(rule1[N])", "(>[x,y](P[x,y])(R[x]))",
                              "(P[a,b])", "(Q[b])", "(R[a])"], flags)

    def test_prefix_puts_induction_assumptions_and_the_negated_conclusion_after_the_premises(self):
        rows = chapter() + [["!(R[a])", "main", "task formulation"], ["(=[b,i0])", "main", "recursion"]]
        positions = list(range(len(rows)))
        self.assertEqual(given_prefix(rows, positions, list(reversed(positions)), theorem_givens(THEOREM)),
                         [5, 4, 3, 2, 1, 6, 8, 7])

    def test_a_given_row_that_is_no_premise_asserts(self):
        rows = chapter() + [["(Z[a])", "main", "task formulation"]]
        with self.assertRaisesRegex(AssertionError, "neither a premise"):
            order_scope_rows(rows, frozenset(), cache(citation_key), givens=theorem_givens(THEOREM))

    def test_the_chapter_goal_stays_last_when_it_is_given(self):
        rows = [["(P[a,b])", "main", "task formulation"]]
        givens = theorem_givens("(>[N](AnchorT[N])(>[a,b](P[a,b])(P[a,b])))")
        self.assertEqual(given_prefix(rows, [0], [0], givens), [])

    def test_a_disintegration_proving_the_goal_closes_the_proof(self):
        rows = [["(fact1[N])", "main", "disintegration", "(&(rule1[N])(fact1[N]))", "main"],
                ["(&(rule1[N])(fact1[N]))", "main", "expansion", "(AnchorT[N])", "main"],
                ["(AnchorT[N])", "main", "task formulation"]]
        self.assertEqual(given_prefix(rows, [0, 1, 2], [2, 1, 0], theorem_givens("(>[N](AnchorT[N])(fact1[N]))")), [2])
        plan = reader_plan(rows, resolved_dependencies(rows, []))
        block = next(node for node in plan["children"] if node["kind"] == "disintegration")
        self.assertNotIn("axioms", block)
        self.assertEqual(expanded_rows(plan), [2, 1, 0])


class GivenUnitTests(unittest.TestCase):
    def test_chain_source_follows_transparent_rows_to_the_unfolded_statement(self):
        rows = chapter()
        by_key = {(row[0], row[1]): index for index, row in enumerate(rows)}
        for index in (2, 3, 4):
            self.assertEqual(disintegration_chain_source(rows, index, by_key), ("(AnchorT[N,i0,s])", "main"))
        with self.assertRaisesRegex(AssertionError, "not a disintegration chain row"):
            disintegration_chain_source(rows, 0, by_key)

    def test_reader_opens_with_the_anchor_its_axioms_and_the_given_rows(self):
        rows = ordered_chapter()
        plan = reader_plan(rows, resolved_dependencies(rows, []))
        children = plan["children"]
        self.assertEqual(children[0], row_node(6))
        self.assertTrue(children[1]["axioms"])
        self.assertEqual(children[1]["members"], {3, 4, 5})
        self.assertEqual(children[1]["outputs"], [3])
        self.assertEqual([child.get("index") for child in children[2:]], [2, 1, 0])
        self.assertEqual(expanded_rows(plan), [6, 5, 4, 3, 2, 1, 0])
        again = [rows[i] for i in reversed(expanded_rows(plan))]
        self.assertEqual(expanded_rows(reader_plan(again, resolved_dependencies(again, []))), [6, 5, 4, 3, 2, 1, 0])

    def test_the_axioms_block_never_joins_another_block(self):
        axioms = block_node("disintegration", [row_node(2)], axioms=True)
        plain = block_node("disintegration", [row_node(3)])
        rows = [["(G[a])", "main", "implication"], ["(H[a])", "main", "implication"],
                ["(A[a])", "main", "expansion"], ["(B[a])", "main", "expansion"]]
        outgoing = {0: set(), 1: set(), 2: {0}, 3: {0}}
        self.assertEqual(private_support([axioms, plain, row_node(0)], {2}, rows, outgoing), {1, 2})

    def test_opening_units_come_first_and_depend_on_no_later_unit(self):
        a, b, c = row_node(2), row_node(1), row_node(0)
        self.assertEqual([n["index"] for n in schedule_nodes([a, b, c], {(2, 0)}, 0, first=[b])], [1, 2, 0])
        with self.assertRaisesRegex(AssertionError, "depends on a later unit"):
            schedule_nodes([a, b, c], {(2, 1)}, 0, first=[b])

    def test_given_units_and_the_anchor_row(self):
        rows = [["(P[a])", "main", "task formulation"], ["(AnchorT[N])", "main", "task formulation"],
                ["(=[a,i0])", "main", "recursion"], ["(Q[a])", "main_boundary_x", "task formulation"]]
        self.assertEqual(anchor_given(rows, range(4)), 1)
        units = given_units([row_node(0), row_node(1), row_node(2), row_node(3)], rows, 1)
        self.assertEqual([n["index"] for n in units], [1, 2])
        self.assertIsNone(anchor_given([["(P[a])", "main", "task formulation"]], range(1)))
        with self.assertRaisesRegex(AssertionError, "two anchors"):
            anchor_given([["(AnchorT[N])", "main", "task formulation"], ["(AnchorU[N])", "main", "task formulation"]], range(2))

    def test_case_packing_keeps_the_given_rows_first(self):
        scope = "main_boundary_ordis_first"
        case = block_node("ordis", [row_node(4)], namespace=scope, goal=4)
        plan = block_node("root", [case, row_node(3), row_node(2), row_node(1), row_node(0)], namespace="main", goal=0)
        rows = [["(R[a])", "main", "implication"], ["(C[a])", "main", "contradiction"],
                ["(P[a])", "main", "task formulation"], ["(AnchorT[N])", "main", "task formulation"],
                ["(X[a])", scope, "implication"]]
        pack_case_refutations(plan, {scope: 1}, rows, {(4, 1), (1, 0), (2, 0)})
        self.assertEqual(expanded_rows(plan), [3, 2, 4, 1, 0])


class AxiomsCardTests(unittest.TestCase):
    def test_common_view_hides_the_anchor_and_cites_axioms_on_the_card(self):
        rows = ordered_chapter()
        plan = reader_plan(rows, resolved_dependencies(rows, []))
        view = common_view_plan(rows, plan, resolved_citations(rows, []))
        self.assertEqual(view["hidden"], {3, 4, 5, 6})
        self.assertIn(6, view["omitted"])
        self.assertEqual(common_source(3, view, {}), ("axiom", 3))
        self.assertEqual(common_source(6, view, {}), ("omitted", None))

    def test_anchor_copies_are_not_mentioned_in_common_notation(self):
        rows = [["(AnchorT[N,c,s])", "main", "anchor handling", "(AnchorT[N,i0,s])", "main"],
                ["(AnchorT[N,i0,s])", "main", "task formulation"]]
        view = common_view_plan(rows, dict(kind="root"), [[("local", 1)], []])
        self.assertEqual(view["hidden"], {0, 1})
        self.assertEqual(view["omitted"], {0, 1})

    def test_products_are_facts_or_rules(self):
        self.assertEqual(product_kind("(>[x](P[x])(Q[x]))"), "rule")
        self.assertEqual(product_kind("(implication3[N,s])"), "fact")
        self.assertEqual(product_kind("!(>[x](P[x])(Q[x]))"), "fact")

    def test_card_lists_numbered_items_in_the_columns_that_hold_some(self):
        card = axioms_card("c0s0-axioms", [("(>[x](P[x])(Q[x]))", "c0s0-axiom3", 3, "rule reading")], "")
        self.assertIn('id="c0s0-axioms"', card)
        self.assertIn("Axiomatic foundations used in this proof", card)
        self.assertIn('data-columns="1"', card)
        self.assertIn('id="c0s0-axiom3"', card)
        self.assertIn('<span class="axiom-number">(3)</span> rule reading', card)
        self.assertNotIn('href="#c0s0-axiom3"', card)  # the item does not link to itself
        self.assertNotIn("Facts", card)
        both = axioms_card("x", [("(in[a,N])", "f", 2, "fact"), ("(>[x](P[x])(Q[x]))", "r", 3, "rule")], "<witnesses>")
        self.assertIn('data-columns="2"', both)
        self.assertLess(both.index("Facts"), both.index("Rules"))
        self.assertTrue(both.endswith("<witnesses></div></div>"))
        with self.assertRaisesRegex(AssertionError, "at least one axiom"):
            axioms_card("x", [], "")

    def test_rendered_chapter_shows_the_card_in_common_and_the_block_in_mixed_notation(self):
        theorem = "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[a,b](in2[a,b,s])(in[a,N])))"
        rule = "(>[x,y](in2[x,y,s])(in[x,N]))"
        stored = [
            ["(in[a,N])", "main", "implication", rule, "main", "(in2[a,b,s])", "main"],
            [rule, "main", "disintegration", f"(&(in[i0,N]){rule})", "main"],
            [f"(&(in[i0,N]){rule})", "main", "expansion", "(NaturalNumbers[N,i0,s,+,*])", "main"],
            ["(NaturalNumbers[N,i0,s,+,*])", "main", "disintegration", "(&(NaturalNumbers[N,i0,s,+,*])(in2[i0,i1,s]))", "main"],
            ["(&(NaturalNumbers[N,i0,s,+,*])(in2[i0,i1,s]))", "main", "expansion", "(AnchorPeano[N,i0,s,+,*,i1])", "main"],
            ["(in2[a,b,s])", "main", "task formulation"],
            ["(AnchorPeano[N,i0,s,+,*,i1])", "main", "task formulation"],
        ]
        rows = order_scope_rows(stored, frozenset(), cache(citation_key), givens=theorem_givens(theorem))
        plan = reader_plan(rows, resolved_dependencies(rows, []))
        rows = [rows[i] for i in reversed(expanded_rows(plan))]   # the final processing pass
        self.assertEqual([row[0] for row in rows], [row[0] for row in (stored[0], stored[5], stored[1], stored[2],
                                                                      stored[3], stored[4], stored[6])])
        reader = visu_helpers.ReadableForm({}, {}, NOTATIONS, structured_implications=True)
        with patch.object(generator, "_readable_form_for_render", reader):
            html = render_reader_proof(rows, "c0s0", generator, [])
        self.assertIn('id="c0s0-axioms"', html)
        self.assertIn("Axiomatic foundations used in this proof", html)
        self.assertIn('id="c0s0-axiom2"', html)
        # Common notation numbers the card's item first, then the rows it shows.
        self.assertRegex(html, r'id="c0s0-axiom2"[^>]*><span class="axiom-number">\(1\)</span>')
        self.assertIn('data-row-index="6" data-deps="" data-common-omitted="true"', html)
        self.assertIn('data-row-index="1" data-deps="" data-common-omitted="false"', html)
        self.assertIn('data-common-href="#c0s0-axiom2" data-common-label="(axiom 1)">(5)</a>', html)
        self.assertIn('data-common-label="(2)">(6)</a>', html)
        self.assertEqual(re.findall(r'class="common-step-badge">([^<]*)<', html), ["", "", "", "", "", "(2/3)", "(3/3)"])
        self.assertIn('data-common-omitted="true" data-block-kind="disintegration"', html)
        self.assertIn('data-common-target="#c0s0-axioms"', html)
        self.assertLess(html.index('data-block-kind="disintegration"'), html.index('id="c0s0-axioms"'))
        self.assertLess(html.index('id="c0s0-axioms"'), html.index('data-row-index="1"'))

    def test_common_notation_numbers_only_what_it_shows(self):
        theorem = "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[a,b](&(in2[a,b,s])(in[b,N]))(in[a,N])))"
        rule = "(>[x,y](in2[x,y,s])(in[x,N]))"
        stored = [
            ["(in[a,N])", "main", "implication", rule, "main", "(in2[a,b,s])", "main"],
            ["(in2[a,b,s])", "main", "disintegration", "(&(in2[a,b,s])(in[b,N]))", "main"],
            [rule, "main", "disintegration", f"(&(in[i0,N]){rule})", "main"],
            [f"(&(in[i0,N]){rule})", "main", "expansion", "(NaturalNumbers[N,i0,s,+,*])", "main"],
            ["(NaturalNumbers[N,i0,s,+,*])", "main", "disintegration", "(&(NaturalNumbers[N,i0,s,+,*])(in2[i0,i1,s]))", "main"],
            ["(&(NaturalNumbers[N,i0,s,+,*])(in2[i0,i1,s]))", "main", "expansion", "(AnchorPeano[N,i0,s,+,*,i1])", "main"],
            ["(&(in2[a,b,s])(in[b,N]))", "main", "task formulation"],
            ["(AnchorPeano[N,i0,s,+,*,i1])", "main", "task formulation"],
        ]
        rows = order_scope_rows(stored, frozenset(), cache(citation_key), givens=theorem_givens(theorem))
        rows = [rows[i] for i in reversed(expanded_rows(reader_plan(rows, resolved_dependencies(rows, []))))]
        reader = visu_helpers.ReadableForm({}, {}, NOTATIONS, structured_implications=True)
        with patch.object(generator, "_readable_form_for_render", reader):
            html = render_reader_proof(rows, "c0s0", generator, [])
        # Mixed: anchor (1), axioms block 0.1.1 (2-5), premise (6), block 0.1.2 (7), goal (8).
        self.assertEqual(re.findall(r'class="step-badge">([^<]*)<', html), [f"({k}/8)" for k in range(1, 9)])
        # Common: card item (1), premise, the second block's row, goal; no gaps, the total counts them.
        self.assertEqual(re.findall(r'class="common-step-badge">([^<]*)<', html),
                         ["", "", "", "", "", "(2/4)", "(3/4)", "(4/4)"])
        self.assertRegex(html, r'id="c0s0-axiom3"[^>]*><span class="axiom-number">\(1\)</span>')
        self.assertIn('<span class="block-number"><span class="number-mixed">0.<wbr>1.<wbr>2</span>'
                      '<span class="number-common">0.<wbr>1.<wbr>1</span></span>', html)
        self.assertIn('data-common-href="#c0s0-axiom3" data-common-label="(axiom 1)">(5)</a>', html)
        self.assertIn('data-common-label="(2)">(6)</a>', html)
        self.assertIn('data-common-label="(3)">(7)</a>', html)

    def test_a_product_repeating_another_product_is_listed_once(self):
        # The goal cites the compact rule and its unfolding, which read the same.
        stored = chapter()
        stored[0] = stored[0] + ["(rule1[N])", "main"]
        rows = order_scope_rows(stored, frozenset(), cache(citation_key), givens=theorem_givens(THEOREM))
        rows = [rows[i] for i in reversed(expanded_rows(reader_plan(rows, resolved_dependencies(rows, []))))]
        item = f'c0s0-axiom{next(i for i, row in enumerate(rows) if row[0] == "(rule1[N])")}'
        readable = Mock()
        readable.presentation_base = readable
        readable.presentation.return_value = readable
        same = {"(rule1[N])": "RULE", "(>[x,y](P[x,y])(R[x]))": "RULE"}
        readable.formula.side_effect = lambda text: same.get(text, text)
        readable.rule_application.side_effect = (
            lambda head, rule, premises, **options: head if options.get("result_only") else rule)
        with patch.object(generator, "_readable_form_for_render", readable):
            html = render_reader_proof(rows, "c0s0", generator, [])
        self.assertEqual(re.findall(r'axiom-item" id="([^"]*)"', html), [item])
        self.assertRegex(html, rf'id="{item}"[^>]*><span class="axiom-number">\(1\)</span>')
        self.assertEqual(html.count(f'data-common-href="#{item}" data-common-label="(axiom 1)"'), 2)
        self.assertEqual(re.findall(r'class="common-step-badge">([^<]*)<', html), ["", "", "", "(2/4)", "(3/4)", "(4/4)"])

    def test_number_label_writes_both_numbers_only_when_they_differ(self):
        self.assertEqual(number_label("0.1.2", "0.1.2"), "0.1.2")
        self.assertEqual(number_label(7, 3), '<span class="number-mixed">7</span><span class="number-common">3</span>')
        self.assertEqual(number_label("a<b", "c"), '<span class="number-mixed">a&lt;b</span><span class="number-common">c</span>')


if __name__ == "__main__":
    unittest.main()
