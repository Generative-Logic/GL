# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Tests for the grey readable captions of the HTML proof export
(``visu_helpers.ReadableForm`` and its helpers)."""

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

import visu_helpers as vh  # noqa: E402
from proof_export.mpl import Atom, Conjunction, Implication, Negation, parse_mpl  # noqa: E402
from tests.project_notations import NOTATIONS, ROOT, SLOT_LETTERS  # noqa: E402
import notation_template  # noqa: E402

# Compiled definitions shaped exactly like the GL binary entries they mirror.
DEFINITIONS = {
    "existence3": {"category": "existence", "signature": "(existence3[u_1,u_2,u_3])",
                   "elements": ["(in[1,u_1])", "(in2[1,u_2,u_3])"]},
    "existence22": {"category": "existence", "signature": "(existence22[u_1,u_2,u_3,u_4,u_5])",
                    "elements": ["(limitSequence[u_1,u_2,u_3,u_4,1])", "(=[u_5,1])"]},
    "or1": {"category": "or", "signature": "(or1[u_1,u_2,u_3,u_4])",
            "elements": ["(existence3[u_1,u_2,u_3])", "(=[u_2,u_4])"]},
    "or8": {"category": "or", "signature": "(or8[u_1,u_2,u_3,u_4,u_5])",
            "elements": ["(in2[u_1,u_2,u_3])", "(and27[u_2,u_4,u_1,u_5])"]},
    "or15": {"category": "or", "signature": "(or15[u_1,u_2,u_3,u_4])",
             "elements": ["(strictOrder[u_1,u_2,u_3,u_4])", "(=[u_3,u_4])",
                          "(strictOrder[u_1,u_2,u_4,u_3])"]},
    "and27": {"category": "and", "signature": "(and27[u_1,u_2,u_3,u_4])",
              "elements": ["(=[u_1,u_2])", "(=[u_3,u_4])"]},
    "and22": {"category": "and", "signature": "(and22[u_1,u_2,u_3,u_4,u_5,u_6])",
              "elements": ["(in[u_1,u_2])", "(in[u_3,u_4])", "(in[u_5,u_6])"]},
    "implication33": {"category": "implication",
                      "signature": "(implication33[u_1,u_2,u_3,u_4,u_5])",
                      "elements": ["(in[1,u_1])", "(in2[1,2,u_2])", "(in[2,u_1])",
                                   "(in2[1,3,u_3])", "(in2[2,4,u_4])", "(in3[3,4,5,u_5])",
                                   "(in2[2,5,u_3])"]},
    "implication26": {"category": "implication", "signature": "(implication26[u_1,u_2,u_3,u_4])",
                      "elements": ["(in[1,u_1])", "(preorder[u_2,u_3,u_4,1])"]},
    "implication35": {"category": "implication", "signature": "(implication35[u_1,u_2])",
                      "elements": ["(in2[1,2,u_1])", "(in2[1,2,u_2])"]},
    "implication2525": {"category": "implication", "signature": "(implication2525[])",
                        "elements": ["(AnchorFTA[1,2,3,4,5,6,7,8])", "(in[9,1])", "(in[10,1])",
                                     "(or15[1,4,9,10])"]},
    "residual": {"category": "and", "signature": "(residual[u_1,u_2,u_3,u_4])",
                 "elements": ["(in3[u_3,u_2,u_1,u_4])"]},
    "infiniteSequence": {"category": "and", "signature": "(infiniteSequence[u_1,u_2])",
                         "elements": ["(fXY[u_1,u_2,u_2])"]},
    "nonInterval": {"category": "and", "signature": "(nonInterval[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
                    "elements": ["(limitSet[u_1,u_3,u_4,u_5,u_6])", "(in2[u_5,u_7,u_2])",
                                 "(in2[u_7,u_8,u_2])", "(in[u_8,u_4])", "!(in[u_7,u_4])"]},
}
ANCHORS = {"AnchorFTA": ("N", "i0", "s", "+", "*", "i1", "i2", "id"),
           "AnchorPeano": ("N", "i0", "s", "+", "*", "i1")}

PEANO = "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
FTA = "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"


def renderer() -> vh.ReadableForm:
    return vh.ReadableForm(DEFINITIONS, ANCHORS, NOTATIONS, slot_letters=SLOT_LETTERS)


def only(letters: dict) -> dict:
    """The project's MPLs without letters but the given ones: a caption reads the slots of every head it meets."""
    return {**{name: tuple(() for _ in slots) for name, slots in SLOT_LETTERS.items()}, **letters}


class TokenTests(unittest.TestCase):
    def test_numerals_variables_carrier_multiplication_and_copies(self):
        self.assertEqual(vh.display_token("i2", vh._TEXT), "2")
        self.assertEqual(vh.display_token("v12", vh._TEXT), "v₁₂")
        self.assertEqual(vh.display_token("V3", vh._HTML), "V<sub>3</sub>")
        self.assertEqual(vh.display_token("N", vh._HTML), '<span class="bb-N">ℕ</span>')
        self.assertEqual(vh.display_token("*", vh._TEXT), "·")
        self.assertEqual(vh.display_token("v1_copy", vh._TEXT), "v₁ᶜ")
        self.assertEqual(vh.display_token("i0_copy", vh._TEXT), "0ᶜ")
        self.assertEqual(vh.display_token("i12_copy", vh._TEXT), "12ᶜ")
        self.assertEqual(vh.display_token("rec", vh._TEXT), "rec")

    def test_names_of_the_books(self):
        # Bound variables display a hat; indexed and unindexed copies carry a superscript c.
        bound = "ã₁"
        self.assertEqual(vh.display_token("a", vh._TEXT), "a")
        self.assertEqual(vh.display_token(bound, vh._TEXT), "â₁")
        self.assertEqual(vh.display_token(bound, vh._HTML), '<span class="rf-acc">â</span><sub>1</sub>')
        self.assertEqual(vh.display_token("P₂", vh._HTML), "P<sub>2</sub>")
        self.assertEqual(vh.display_token("a_copy", vh._TEXT), "aᶜ")
        with self.assertRaisesRegex(AssertionError, "bound variable cannot be copied"):
            vh.display_token("b̃_copy", vh._TEXT)
        self.assertEqual(vh.display_token("s", vh._TEXT), "s")
        self.assertEqual(vh.display_token("N", vh._TEXT), "ℕ")

    def test_copy_superscripts_keep_indices_and_repeated_copies(self):
        self.assertEqual(vh.display_token("n_copy", vh._HTML), 'n<sup class="rf-copy">c</sup>')
        self.assertEqual(vh.display_token("n₁_copy", vh._HTML),
                         'n<sub>1</sub><sup class="rf-copy">c</sup>')
        self.assertEqual(vh.display_token("n₁_copy", vh._TEXT), "n₁ᶜ")
        self.assertEqual(vh.display_token("v12_copy_copy", vh._HTML),
                         'v<sub>12</sub><sup class="rf-copy">cc</sup>')
        self.assertEqual(vh.display_token("i12_copy", vh._HTML), '12<sup class="rf-copy">c</sup>')
        self.assertEqual(vh.display_token("rec_copy", vh._TEXT), "recᶜ")
        with self.assertRaises(AssertionError):
            vh._copy_marked("n", -1)

    def test_bound_variables_cannot_be_copied(self):
        for token in ("ñ₁_copy", "b̃_copy_copy", "w1_copy", "W2_copy"):
            for spelling in (vh._HTML, vh._TEXT):
                with self.subTest(token=token, html=spelling.as_html):
                    with self.assertRaisesRegex(AssertionError, "bound variable cannot be copied"):
                        vh.display_token(token, spelling)

    def test_text_token_is_the_text_spelling(self):
        for token, spelled in (("i2", "2"), ("v12", "v₁₂"), ("N", "ℕ"), ("*", "·"), ("+", "+"), ("k1", "k1")):
            self.assertEqual(vh.text_token(token), spelled)
            self.assertEqual(vh.text_token(token), vh.display_token(token, vh._TEXT))

    def test_spelling_of_both_forms(self):
        self.assertEqual(vh._HTML.text("a<b"), "a&lt;b")
        self.assertEqual(vh._TEXT.text("a<b"), "a<b")
        self.assertEqual(vh._TEXT.keyword("from", True), "from ")
        self.assertEqual(vh._TEXT.keyword("follows", False), " follows ")
        self.assertIn("rf-lead", vh._HTML.keyword("from", True))
        self.assertNotIn("rf-lead", vh._HTML.label("APPLIED:", False))
        self.assertEqual(vh._TEXT.big_operator("∑", "0", "n", "i"), "∑(i=0..n) i")
        self.assertIn("rf-big-sym", vh._HTML.big_operator("∏", "0", "n", "f(i)"))
        self.assertEqual(vh._TEXT.big_parentheses("x"), "(x)")
        product = vh._HTML.big_operator("∏", "0", "n", "f(i)")
        bracketed = vh._HTML.big_parentheses(product)
        self.assertTrue(bracketed.startswith('<span class="rf-unit"><span class="rf-bigparen">(</span>'
                                             '<span class="rf-big">'))
        self.assertTrue(bracketed.endswith(' f(i)<span class="rf-bigparen">)</span>'))
        self.assertEqual(bracketed.count('class="rf-big"'), 1)
        with self.assertRaises(AssertionError):
            vh._HTML.big_parentheses("x")
        self.assertEqual(vh._HTML.restriction("f", "≤ n"),
                         '<span class="rf-unit">f|<sub>≤ n</sub></span>')
        self.assertEqual(vh._TEXT.restriction("f", "≤ n"), "f|≤ n")
        self.assertEqual(vh._TEXT.indexed("n", "4", 0), "n₄")
        self.assertEqual(vh._TEXT.indexed("n", "4", 1), "n₄ᶜ")
        self.assertEqual(vh._HTML.nowrap("a = b"), '<span class="rf-nb">a = b</span>')
        self.assertEqual(vh._TEXT.nowrap("a = b"), "a = b")
        self.assertEqual(vh._HTML.line_break(), "<br>")
        self.assertEqual(vh._TEXT.line_break(), "   ")

    def test_negation_keeps_its_sign_with_the_operand(self):
        implication = vh._implication_columns(["A", "B"], "C")
        negated = vh._HTML.negation(implication)
        self.assertTrue(negated.startswith('<span class="rf-negation">¬<span class="rf-parentheses">'))
        self.assertEqual(vh._leading_span_end(negated), len(negated))
        enclosed = vh._HTML.parentheses(implication)
        self.assertEqual(negated, '<span class="rf-negation">¬' + enclosed + "</span>")
        self.assertEqual(vh._HTML.negation(enclosed), negated)
        self.assertEqual(vh._HTML.negation("a = b"), "¬(a = b)")
        self.assertEqual(vh._TEXT.negation("a ⇒ b"), "¬(a ⇒ b)")

    def test_leading_span_end(self):
        fragment = '<span class="a"><span>x</span><svg></svg></span> rest'
        self.assertEqual(fragment[:vh._leading_span_end(fragment)],
                         '<span class="a"><span>x</span><svg></svg></span>')
        with self.assertRaises(AssertionError):
            vh._leading_span_end("x <span>y</span>")
        with self.assertRaisesRegex(AssertionError, "Unclosed"):
            vh._leading_span_end('<span><span>x</span>')

    def test_copy_mark(self):
        self.assertEqual(vh._copy_marked("1", 0), "1")
        self.assertEqual(vh._copy_marked("1", 1), "1ᶜ")
        self.assertEqual(vh._copy_marked("12", 1), "12ᶜ")
        self.assertEqual(vh._copy_marked("v", 2), "vᶜᶜ")
        self.assertEqual(vh._TEXT.naturals(), "ℕ")
        self.assertEqual(vh._TEXT.label("RULE:", True), "RULE: ")


class TermTests(unittest.TestCase):
    def test_precedence_parentheses_and_large_operators(self):
        caption = vh._Caption({}, vh._TEXT)
        a, b, c = vh._Leaf("v1"), vh._Leaf("v2"), vh._Leaf("v3")
        self.assertEqual(caption.term(vh._Operation("+", vh._Operation("*", a, b), c)), "v₁ · v₂ + v₃")
        self.assertEqual(caption.term(vh._Operation("+", vh._Operation("+", a, b), c)), "(v₁ + v₂) + v₃")
        self.assertEqual(caption.term(vh._Operation("*", a, vh._Operation("+", b, c))), "v₁ · (v₂ + v₃)")
        self.assertEqual(caption.term(vh._Apply(vh._Leaf("s"), vh._Operation("+", a, b))), "s(v₁ + v₂)")
        big = vh._Big("*", "V1", vh._Leaf("i0"), vh._Apply(vh._Leaf("s"), a))
        self.assertEqual(caption.term(vh._Operation("*", big, b)), "(∏(i=0..s(v₁)) V₁(i)) · v₂")
        self.assertEqual(caption.term(vh._Operation("F", a, b)), "F(v₁, v₂)")
        self.assertEqual(caption.term(vh._Operation("div", a, b)), "v₁ div v₂")
        self.assertEqual(caption.operand(a, 2, last=True), "v₁")
        self.assertEqual(caption.operand(big, 2, last=True), "∏(i=0..s(v₁)) V₁(i)")
        self.assertEqual(caption.operand(big, 2, last=False), "(∏(i=0..s(v₁)) V₁(i))")
        self.assertEqual(caption.term(vh._Operation("*", b, big)), "v₂ · ∏(i=0..s(v₁)) V₁(i)")
        self.assertEqual(vh._term_precedence(big), 0)
        self.assertEqual(vh._term_precedence(vh._Operation("+", a, b)), 1)
        self.assertEqual(vh._term_precedence(a), 3)

    def test_tokens_and_substitution(self):
        term = vh._Operation("+", vh._Leaf("v1"), vh._Apply(vh._Leaf("s"), vh._Leaf("v2")))
        self.assertEqual(vh._term_tokens(term), {"+", "v1", "s", "v2"})
        replaced = vh._substitute_term(term, {"v2": vh._Leaf("v9")})
        self.assertEqual(replaced, vh._Operation("+", vh._Leaf("v1"), vh._Apply(vh._Leaf("s"), vh._Leaf("v9"))))
        fold = vh._Fold((vh._Leaf("N"), vh._Leaf("v1")))
        self.assertEqual(vh._term_tokens(fold), {"N", "v1"})
        self.assertEqual(vh._substitute_term(fold, {"v1": vh._Leaf("v2")}).slots[1], vh._Leaf("v2"))

    def test_fold_values(self):
        self.assertEqual(vh._fold_value(("N", "s", "+", "+", "id", "i0", "v1", "v2")),
                         vh._Big("+", "id", vh._Leaf("i0"), vh._Leaf("v1")))
        self.assertIsInstance(vh._fold_value(("N", "s", "*", "*", "f", "n", "m", "p")), vh._Fold)
        with self.assertRaises(AssertionError):
            vh._fold_value(("N", "s", "+", "id", "n", "m", "p"))

    def test_output_definitions(self):
        self.assertEqual(vh._output_definition(parse_mpl("(in2[v1,v2,s])")),
                         ("v2", vh._Apply(vh._Leaf("s"), vh._Leaf("v1"))))
        self.assertEqual(vh._output_definition(parse_mpl("(in3[v1,v2,v3,*])"))[0], "v3")
        self.assertEqual(vh._output_definition(parse_mpl("(remainder[N,+,*,v1,v2,v3])")),
                         ("v3", vh._Operation("mod", vh._Leaf("v1"), vh._Leaf("v2"))))
        self.assertEqual(vh._output_definition(parse_mpl("(fold[N,s,+,*,V1,i0,v1,v2])"))[0], "v2")
        self.assertIsNone(vh._output_definition(parse_mpl("(in[v1,N])")))


class ChainTests(unittest.TestCase):
    def test_flatten_drops_the_anchor_and_merges_repeated_binders(self):
        chain = vh._flatten_chain(parse_mpl(PEANO + "(>[w1](in[w1,N])(>[w1](in2[w1,w1,s])(=[w1,i0]))))"))
        self.assertEqual(chain.bound, ("w1",))
        self.assertEqual(len(chain.premises), 2)
        self.assertIn("i0", chain.anchor_slots)
        self.assertTrue(vh._is_anchor(parse_mpl("(AnchorPeano[N,i0,s,+,*,i1])")))
        self.assertFalse(vh._is_anchor(parse_mpl("(in[v1,N])")))

    def test_conjunction_atom_and_binder_walks(self):
        node = parse_mpl("(&(&(in[v1,N])(in[v2,N]))!(>[v3](in[v3,N])(=[v3,v1])))")
        self.assertEqual(len(vh._conjunction_parts(node)), 3)
        self.assertEqual([atom.head for atom in vh._atoms_of(node)], ["in", "in", "in", "="])
        self.assertEqual(list(vh._binders_of(node)), [("v3",)])

    def test_definitions_drop_duplicates_unused_typing_only_and_collapsing_ones(self):
        def kept(expression):
            return set(vh._definitions(vh._flatten_chain(parse_mpl(expression)), DEFINITIONS, ANCHORS, {}))
        self.assertEqual(kept("(>[v1,v2,v3](in3[v1,v2,v3,+])(in3[v2,v1,v3,+]))"), {"v3"})
        self.assertEqual(kept("(>[w1](in[w1,N])(>[w2](in2[w1,w2,s])(>[w3](in2[w1,w3,s])(=[w2,w3]))))"), set())
        self.assertEqual(kept("(>[w1,w2](in2[w1,w2,s])(in[w1,N]))"), set())
        self.assertEqual(kept("(>[w1,w2,w3](in3[w1,w2,w3,+])(in[w3,N]))"), set())
        self.assertEqual(kept("(>[w1,w2](in2[w1,w2,V6])(or8[w1,w2,V6,v3,v2]))"), set())
        self.assertEqual(kept("(>[v1,v2](in3[v1,v2,v1,+])(=[v1,v2]))"), set())

    def test_cycle_resolution_and_consumed_premises(self):
        kept = {"v3": (0, vh._Operation("+", vh._Leaf("v1"), vh._Leaf("v2")))}
        self.assertTrue(vh._reaches({"v3"}, "v3", kept))
        self.assertTrue(vh._reaches({"v4"}, "v4", {}))
        self.assertFalse(vh._reaches({"v1"}, "v3", kept))
        resolved = vh._resolve({"v2": (0, vh._Apply(vh._Leaf("s"), vh._Leaf("v1"))),
                                "v3": (1, vh._Operation("+", vh._Leaf("v2"), vh._Leaf("v2")))}, {})
        self.assertEqual(resolved["v3"], vh._Operation("+", resolved["v2"], resolved["v2"]))
        chain = vh._flatten_chain(parse_mpl("(>[v1,v2](in2[v1,v2,s])(>[v3](in2[v1,v2,s])(in[v2,N])))"))
        self.assertEqual(vh._defining_premises(chain, {"v2": vh._Leaf("x")}), {0})


class TheoremCaptionTests(unittest.TestCase):
    def setUp(self):
        self.readable = renderer()

    def caption(self, expression):
        return self.readable.theorem(expression, as_html=False)

    def test_closed_forms(self):
        self.assertEqual(self.caption(PEANO + "(>[v1,v2,v3](in3[v1,v2,v3,+])(in3[v2,v1,v3,+])))"),
                         "v₁ + v₂ = v₂ + v₁")
        self.assertEqual(self.caption("(>[v1](in[v1,N])(>[v2](in3[v1,i0,v2,+])(=[v1,v2])))"),
                         "from v₁ ∈ ℕ follows v₁ + 0 = v₁")

    def test_f3_product_step_keeps_its_sequence_condition(self):
        self.assertEqual(
            self.caption(FTA + "(>[v1,v2](in2[v1,v2,s])(>[V1](sequence[N,+,i0,v2,V1])(>[v3](in2[v2,v3,V1])"
                         "(>[v4](fold[N,s,+,*,V1,i0,v1,v4])(>[v5](in3[v4,v3,v5,*])"
                         "(fold[N,s,+,*,V1,i0,v2,v5])))))))"),
            "from V₁: [0, s(v₁)] → ℕ follows (∏(i=0..v₁) V₁(i)) · V₁(s(v₁)) = ∏(i=0..s(v₁)) V₁(i)")

    def test_second_definition_of_a_variable_becomes_an_equation(self):
        self.assertEqual(
            self.caption("(>[v1,v2,v3](in3[v1,v2,v3,*])(>[v4,v5](in3[v3,v4,v5,+])(>[v6](in3[v1,v6,v5,*])"
                         "(>[v7](in3[v2,v7,v6,+])(in3[v1,v7,v4,*])))))"),
            "from v₁ · (v₂ + v₇) = v₁ · v₂ + v₄ follows v₁ · v₇ = v₄")

    def test_explicit_premises_where_substitution_would_mislead(self):
        self.assertEqual(self.caption("(>[w1](in[w1,N])(>[w2](in2[w1,w2,s])(>[w3](in2[w1,w3,s])(=[w2,w3]))))"),
                         "from w₁ ∈ ℕ, s(w₁) = w₂, s(w₁) = w₃ follows w₂ = w₃")
        self.assertEqual(self.caption("(>[w1,w2](in2[w1,w2,s])(in[w1,N]))"), "from s(w₁) = w₂ follows w₁ ∈ ℕ")
        self.assertEqual(self.caption("(>[w1,w2,w3](in3[w1,w2,w3,+])(and22[w1,N,w2,N,w3,N]))"),
                         "from w₁ + w₂ = w₃ follows w₁ ∈ ℕ ∧ w₂ ∈ ℕ ∧ w₃ ∈ ℕ")
        self.assertEqual(self.caption("(>[w1,w2](in2[w1,w2,V6])(or8[w1,w2,V6,v3,v2]))"),
                         "from V₆(w₁) = w₂ follows V₆(w₁) = w₂ ∨ (w₂ = v₃ ∧ w₁ = v₂)")

    def test_compiled_names_expand(self):
        self.assertEqual(self.caption("(>[v1](in[v1,N])(or1[N,v1,s,i0]))"),
                         "from v₁ ∈ ℕ follows (∃ x̂ ∈ ℕ: s(x̂) = v₁) ∨ v₁ = 0")
        self.assertEqual(self.caption("(>[v1](in[v1,N])(>[]!(existence3[N,v1,s])(=[v1,i0])))"),
                         "from v₁ ∈ ℕ, (∄ x̂ ∈ ℕ: s(x̂) = v₁) follows v₁ = 0")
        self.assertEqual(self.caption("(>[v1,V1,V2](limitSequence[N,+,v1,V1,V2])(existence22[N,+,v1,V1,V2]))"),
                         "from V₂ = V₁|≤ v₁ follows ∃ ĝ: ĝ = V₁|≤ v₁ ∧ V₂ = ĝ")
        self.assertEqual(self.caption("(>[](implication35[V2,V3])(>[](implication35[V3,V2])(=[V2,V3])))"),
                         "from V₂ ⊆ V₃, V₃ ⊆ V₂ follows V₂ = V₃")
        self.assertEqual(self.caption("(existence3[N,i1,s])"), "∃ x̂ ∈ ℕ: s(x̂) = 1")

    def test_substitution_keeps_premises_with_content(self):
        cases = {
            # A relation's argument without another premise: the subset relation.
            "(>[V2,V3](implication35[V2,V3])(=[V2,V3]))": "from V₂ ⊆ V₃ follows V₂ = V₃",
            # Identity: the premise carries the domain the head types.
            "(>[w1,w2](in2[w1,w2,id])(&(in[w1,N])(=[w1,w2])))":
                "from id(w₁) = w₂ follows w₁ ∈ ℕ ∧ w₁ = w₂",
            # A second application of s to w1: no tautology.
            "(>[w1](in[w1,N])(>[w2](in2[w1,w2,s])(>[](in2[w1,w1,s])(=[w2,w1]))))":
                "from w₁ ∈ ℕ, s(w₁) = w₂, s(w₁) = w₁ follows w₂ = w₁",
            # A defined variable typed in ℕ stays a variable.
            "(>[v1](in[v1,N])(>[v2](in3[i1,v2,v1,*])(=[v1,v2])))":
                "from v₁ ∈ ℕ, 1 · v₂ = v₁ follows v₁ = v₂",
            # The remainder presupposes a nonzero divisor.
            "(>[v3](remainder[N,+,*,v1,v2,v3])(>[](preorder[N,*,v2,v1])(=[v3,i0])))":
                "from v₁ mod v₂ = v₃, v₂ ∣ v₁ follows v₃ = 0",
            # A product over an unrestricted function keeps its existence premise.
            "(>[p](fold[N,s,+,*,f,n,m,p])(>[r](in3[p,k,r,+])(=[r,q])))":
                "from ∏(i=n..m) f(i) = p follows p + k = q",
            # A sequence statement restricts the function: closed form.
            "(>[f](sequence[N,+,n,m,f])(>[p](fold[N,s,+,*,f,n,m,p])(>[r](in3[p,k,r,+])(=[r,q]))))":
                "from f: [n, m] → ℕ follows (∏(i=n..m) f(i)) + k = q",
            # A sum as the last operand needs no parentheses.
            "(>[v2](fold[N,s,+,+,id,i0,v1,v2])(>[v3](in3[i2,v2,v3,*])(=[v3,v4])))":
                "2 · ∑(i=0..v₁) i = v₄",
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(self.caption(expression), expected)

    def test_user_definitions_unknown_predicates_anchors_and_html(self):
        self.assertEqual(self.caption("(>[v1,v2,v3](residual[v1,v2,v3,+])(in[v3,N]))"),
                         "from v₃ + v₂ = v₁ follows v₃ ∈ ℕ")
        with self.assertRaises(AssertionError):
            self.caption("(>[v1](myPredicate[v1,N])(in[v1,N]))")
        self.assertEqual(self.caption("(AnchorPeano[N,i0,s,+,*,i1])"), "Peano anchor (ℕ, 0, s, +, ·, 1)")
        html = self.readable.theorem("(>[v1](in[v1,N])(strictOrder[N,+,i0,v1]))")
        self.assertIn('<span class="rf-kw rf-lead">from</span>', html)
        self.assertIn("0 &lt; v<sub>1</sub>", html)

    def test_missing_compiled_definition_asserts(self):
        with self.assertRaises(AssertionError):
            vh.ReadableForm({}, ANCHORS, NOTATIONS).theorem("(>[v1](in[v1,N])(or1[N,v1,s,i0]))")


class AppliedResultBindingTests(unittest.TestCase):
    def test_term_binding_renames_operator_and_function_slots_once(self):
        term = vh._Operation("op", vh._Apply(vh._Leaf("f"), vh._Leaf("x")),
                             vh._Big("*", "g", vh._Leaf("lo"), vh._Leaf("hi")))
        bound = vh._bind_term(term, {"op": "+", "f": "s", "x": "y", "y": "other",
                                    "g": "P", "lo": "i0", "hi": "n"})
        self.assertEqual(bound, vh._Operation("+", vh._Apply(vh._Leaf("s"), vh._Leaf("y")),
                                             vh._Big("*", "P", vh._Leaf("i0"), vh._Leaf("n"))))
        fold = vh._Fold(tuple(vh._Leaf(token) for token in ("N", "s", "+", "op", "f", "i0", "x")))
        self.assertEqual(vh._bind_term(fold, {"x": "n", "f": "P"}),
                         vh._Fold(tuple(vh._Leaf(token) for token in ("N", "s", "+", "op", "P", "i0", "n"))))
        with self.assertRaises(AssertionError):
            vh._bind_term(object(), {})

    def test_algebraic_result_does_not_reintroduce_intermediate_names(self):
        readable = renderer()
        rule = "(>[x](in[x,N])(>[y](in2[x,y,s])(>[a,c](in3[a,x,c,+])(>[d](in3[a,y,d,+])(in2[c,d,s])))))"
        premises = ["(in[i0,N])", "(in2[i0,m,s])", "(in3[rec,i0,y2,+])", "(in3[rec,m,k,+])"]
        caption = readable.rule_application("(in2[y2,k,s])", rule, premises,
                                            as_html=False, include_result=True)
        self.assertTrue(caption.endswith("READS: rec + s(0) = s(rec + 0)"), caption)
        self.assertNotIn("d = k", caption)
        self.assertNotIn(" = k", caption)
        self.assertNotIn("y2", caption)
        self.assertNotIn("y₂", caption)
        without_result = readable.rule_application("(in2[y2,k,s])", rule, premises, as_html=False)
        self.assertNotIn("READS:", without_result)
        self.assertEqual(readable.rule_application("(in2[y2,k,s])", rule, premises,
                         as_html=False, result_only=True), "rec + s(0) = s(rec + 0)")
        self.assertEqual(readable.rule_application("(in2[y2,k,s])", rule, premises,
                         as_html=False, include_result=True), caption)


    def test_named_head_uses_the_same_mathematical_rule(self):
        readable = renderer()
        rule = "(>[x,y](in2[x,y,s])(>[F](sequence[N,+,i0,y,F])(>[z](in2[y,z,F])(>[G](limitSequence[N,+,x,F,G])(appendToSequence[y,z,G,F])))))"
        premises = ["(in2[k,m1,P])", "(in2[y2,k,s])", "(limitSequence[N,+,y2,P,f])", "(sequence[N,+,i0,k,P])"]
        caption = readable.rule_application("(appendToSequence[k,m1,f,P])", rule, premises,
                                            as_html=False, include_result=True)
        self.assertTrue(caption.endswith("READS: P = f ∪ {s(y₂) ↦ P(s(y₂))}"), caption)
        self.assertNotIn("m₁", caption)
        self.assertNotIn("y = k", caption)

    def test_inclusion_firing_keeps_its_necessary_pointwise_variables(self):
        readable = renderer()
        rule = "(>[x,y](in2[x,y,F])(in2[x,y,G]))"
        caption = readable.rule_application("(in2[a,b,G])", rule, ["(in2[a,b,F])"],
                                            as_html=False, include_result=True)
        self.assertIn("RULE: from F(x) = y follows G(x) = y", caption)
        self.assertIn("APPLIED WITH: x = a, y = b", caption)
        self.assertTrue(caption.endswith("READS: G(a) = b"), caption)
        self.assertEqual(readable.theorem(rule, as_html=False), "F ⊆ G")

    def test_caption_binding_does_not_capture_an_actual_variable(self):
        caption = vh._Caption({}, vh._TEXT, binding={"x": "y", "y": "n", "op": "+"})
        self.assertEqual(caption.term(vh._Operation("op", vh._Leaf("x"), vh._Leaf("y"))), "y + n")
        self.assertEqual(caption.token("x"), "y")


class RowCaptionTests(unittest.TestCase):
    def setUp(self):
        self.readable = renderer()

    def test_rule_and_its_application_in_rule_order(self):
        caption = self.readable.rule_application(
            "(in3[v1,v2,v8,+])",
            PEANO + "(>[w1,w2,w3](in3[w1,w2,w3,+])(>[w4,w5](in3[w4,w5,w1,+])(>[w6](in3[w5,w2,w6,+])"
            "(in3[w4,w6,w3,+])))))",
            ["(AnchorPeano[N,i0,s,+,*,i1])", "(in3[v1,v13,v14,+])", "(in3[v13,v7,v2,+])",
             "(in3[v14,v7,v8,+])"], as_html=False)
        self.assertEqual(caption, "RULE: (w₄ + w₅) + w₂ = w₄ + (w₅ + w₂)   "
                                  "APPLIED WITH: w₂ = v₇, w₄ = v₁, w₅ = v₁₃")
        html_caption = self.readable.rule_application(
            "(in3[v1,v2,v8,+])",
            PEANO + "(>[w1,w2,w3](in3[w1,w2,w3,+])(>[w4,w5](in3[w4,w5,w1,+])(>[w6](in3[w5,w2,w6,+])"
            "(in3[w4,w6,w3,+])))))",
            ["(AnchorPeano[N,i0,s,+,*,i1])", "(in3[v1,v13,v14,+])", "(in3[v13,v7,v2,+])",
             "(in3[v14,v7,v8,+])"])
        self.assertIn("<br>", html_caption)
        self.assertIn('<span class="rf-unit">w<sub>2</sub> = v<sub>7</sub></span>', html_caption)

    def test_rule_without_bound_variables_is_shown_once(self):
        self.assertEqual(self.readable.rule_application("(=[v2,i1])", "(>[](=[i0,i0])(=[v2,i1]))",
                                                        ["(=[i0,i0])"], as_html=False),
                         "RULE: from 0 = 0 follows v₂ = 1")

    def test_premises_that_do_not_instantiate_the_rule_assert(self):
        with self.assertRaises(AssertionError):
            self.readable.rule_application("(in[v1,N])", "(>[w1,w2](in2[w1,w2,s])(in[w1,N]))",
                                           ["(in2[v2,v3,s])"])

    def test_rule_matching(self):
        rule = parse_mpl("(>[w1,w2](in2[w1,w2,s])(>[w3](in2[w2,w3,s])(in3[w1,i2,w3,+])))")
        premises = [parse_mpl("(in2[v5,v6,s])"), parse_mpl("(in2[v4,v5,s])")]
        self.assertEqual(vh._match_rule(rule, premises, parse_mpl("(in3[v4,i2,v6,+])")), [1, 0])
        order, binding = vh._rule_binding(rule, premises, parse_mpl("(in3[v4,i2,v6,+])"))
        self.assertEqual(order, [1, 0])
        self.assertEqual(binding, {"w1": "v4", "w2": "v5", "w3": "v6"})
        self.assertIsNone(vh._rule_binding(rule, premises, parse_mpl("(in3[v4,i1,v6,+])")))
        self.assertIsNone(vh._match_rule(rule, premises, parse_mpl("(in3[v4,i1,v6,+])")))
        self.assertIsNone(vh._match_rule(rule, premises[:1], parse_mpl("(in3[v4,i2,v6,+])")))
        sigma = {}
        self.assertTrue(vh._unify(parse_mpl("!(>[w1](in[w1,N])(&(=[w1,v1])(=[v1,w1])))"),
                                  parse_mpl("!(>[v9](in[v9,N])(&(=[v9,v1])(=[v1,v9])))"), {"w1"}, sigma))
        self.assertEqual(sigma, {"w1": "v9"})
        self.assertFalse(vh._unify_token("v1", "v2", {"w1"}, {}))
        self.assertTrue(vh._unify_token("w1", "v2", {"w1"}, {"w1": "v2"}))

    def test_readings(self):
        self.assertEqual(self.readable.reading("(in[v2,V5])"), "")
        self.assertEqual(self.readable.reading("!(in2[v1,v2,s])"), "")
        self.assertEqual(self.readable.reading("(AnchorFTA[N,i0,s,+,*,i1,i2,id])"), "")
        self.assertEqual(self.readable.reading("(implication33[V7,s,V6,V1,*])", as_html=False),
                         "READS: ∀ x̂ ∈ V₇: s(x̂) ∈ V₇ ⇒ V₆(x̂) · V₁(s(x̂)) = V₆(s(x̂))")
        self.assertEqual(self.readable.reading("(implication2525[])", as_html=False),
                         "READS: ∀ n̂ ∈ ℕ, m̂ ∈ ℕ: n̂ < m̂ ∨ n̂ = m̂ ∨ m̂ < n̂")
        self.assertEqual(self.readable.reading("!(>[V5](interval[N,+,i0,v2,V5])!(fXY[V1,V5,N]))", as_html=False),
                         "READS: ∃ V₅: V₅ = [0, v₂] ∧ (V₁: V₅ → ℕ)")
        self.assertEqual(self.readable.reading("!(&!(=[i0,v8])!(preorder[N,+,i1,v8]))", as_html=False),
                         "READS: 0 = v₈ ∨ 1 ≤ v₈")

    def test_definition_templates(self):
        cases = {
            "(appendToSequence[v2,v3,V6,V9])": "V₉ = V₆ ∪ {v₂ ↦ v₃}",
            "(addToSet[V1,v2,V2])": "V₂ = V₁ ∪ {v₂}",
            "(limitSet[N,+,V1,v2,V2])": "V₂ = V₁ ∩ [0, v₂]",
            "(quotient[N,+,*,v1,v2,v3])": "v₁ div v₂ = v₃",
            "!(prime[N,+,*,i1,i2,v1])": "v₁ is not prime",
            "(EnumerationSet2[i0,i1,V1])": "V₁ = {0, 1}",
            "(EnumerationRelationSet1[i0,v1,V1])": "V₁ = {0 ↦ v₁}",
            "(identity[N,id])": "id is the identity on ℕ",
            "!(identity[N,id])": "id is not the identity on ℕ",
            "(implication35[V2,V3])": "V₂ ⊆ V₃",
            "!(implication35[V2,V3])": "V₂ ⊈ V₃",
            "(or1[N,v1,s,i0])": "(∃ x̂ ∈ ℕ: s(x̂) = v₁) ∨ v₁ = 0",
            "!(&!(or15[N,+,v1,v2])!(=[v1,i0]))": "v₁ < v₂ ∨ v₁ = v₂ ∨ v₂ < v₁ ∨ v₁ = 0",
            "(fXYZ[+,N,N,N])": "+: ℕ × ℕ → ℕ",
            "(split[N,+,i0,v1,V1,V2])": "V₂ = V₁|[0, v₁)",
            "(nontrivialFactor[N,+,*,i2,v1,v2])": "v₂ is a nontrivial factor of v₁",
            "(NaturalNumbers[N,i0,s,+,*])": "Peano axioms (ℕ, 0, s, +, ·)",
            "(fold[N,s,+,+,id,i0,v1,v2])": "∑(i=0..v₁) i = v₂",
            "(fold[N,s,+,op,V1,i0,v1,v2])": "fold(ℕ, s, +, op, V₁, 0, v₁) = v₂",
            "(fold[N,s,+,*,V1,i0,v1,v2])": "∏(i=0..v₁) V₁(i) = v₂",
            "(&(in[v1,N])(fXY[V1,V2,N]))": "v₁ ∈ ℕ ∧ (V₁: V₂ → ℕ)",
            "(&(strictOrder[N,*,v1,v2])(in[v1,N]))": "v₁ ∣ v₂ ∧ v₁ ≠ v₂ ∧ v₁ ∈ ℕ",
            "(residual[v1,v2,v3,+])": "v₃ + v₂ = v₁",
            "(infiniteSequence[V1,N])": "V₁: ℕ → ℕ",
            "(nonInterval[N,s,+,V1,v1,V2,v2,v3])":
                "V₂ = V₁ ∩ [0, v₁] ∧ s(v₁) = v₂ ∉ V₁ ∧ s(v₂) = v₃ ∈ V₁",
            "!(nonInterval[N,s,+,V1,v1,V2,v2,v3])":
                "¬(V₂ = V₁ ∩ [0, v₁] ∧ s(v₁) = v₂ ∉ V₁ ∧ s(v₂) = v₃ ∈ V₁)",
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(self.readable.reading(expression, as_html=False), "READS: " + expected)

    def test_mapping_pairs_and_intervals_are_unbreakable_units(self):
        units = {
            "(appendToSequence[v2,v3,V6,V9])": ['v<sub>2</sub> ↦ v<sub>3</sub>'],
            "(EnumerationRelationSet1[i0,v1,V1])": ['0 ↦ v<sub>1</sub>'],
            "(interval[N,+,i0,v2,V5])": ['[0, v<sub>2</sub>]'],
            "(split[N,+,i0,v1,V1,V2])": ['V<sub>1</sub>|<sub>[0, v<sub>1</sub>)</sub>'],
            "(limitSet[N,+,V1,v2,V2])": ['[0, v<sub>2</sub>]'],
            "(EnumerationSet2[i0,i1,V1])": ['{0, 1}'],
        }
        for expression, expected in units.items():
            with self.subTest(expression=expression):
                html = self.readable.reading(expression)
                for unit in expected:
                    self.assertIn(f'<span class="rf-unit">{unit}</span>', html)
        self.assertEqual(vh._HTML.unit("a ↦ b"), '<span class="rf-unit">a ↦ b</span>')
        self.assertEqual(vh._TEXT.unit("a ↦ b"), "a ↦ b")

    def test_template_predicates_with_another_argument_count_assert(self):
        for expression in ("(interval[N,+,v1,V1])", "(in2[v1,v2])", "!(prime[N,+,*,i1,v1])",
                           "(sequence[N,+,i0,v1])"):
            with self.subTest(expression=expression):
                with self.assertRaises(AssertionError):
                    self.readable.reading(expression)

    def test_reformulation_shows_both_forms_literally(self):
        self.assertEqual(self.readable.reformulation("(in3[i1,i1,i1,*])", "(>[w1](in3[i1,i1,w1,*])(=[w1,i1]))",
                                                     "BACK-REFORMULATED FROM:", as_html=False),
                         "1 · 1 = 1   BACK-REFORMULATED FROM: from 1 · 1 = w₁ follows w₁ = 1")


class CompiledDefinitionTests(unittest.TestCase):
    def test_instantiation_names_and_anchor_slots(self):
        caption = vh._Caption(DEFINITIONS, vh._TEXT)
        category, parts, anchor, names = vh._instantiate(
            DEFINITIONS["existence3"], parse_mpl("(existence3[N,v1,s])"),
            lambda _digit: caption.fresh(), ANCHORS)
        self.assertEqual(category, "existence")
        self.assertEqual(anchor, [])
        caption.prefer(names[0], ("x", "y"))
        self.assertEqual(caption.token(names[0]), "x̂")
        self.assertEqual(parts[1], Atom("in2", (names[0], "v1", "s")))
        _category, parts, anchor, names = vh._instantiate(
            DEFINITIONS["implication2525"], parse_mpl("(implication2525[])"),
            lambda digit: "x" + digit, ANCHORS)
        self.assertEqual(anchor, list(ANCHORS["AnchorFTA"]))
        self.assertEqual(names, ["x9", "x10"])
        with self.assertRaises(AssertionError):
            vh._instantiate(DEFINITIONS["implication2525"], parse_mpl("(implication2525[])"),
                            lambda digit: digit, {})
        with self.assertRaises(AssertionError):
            vh._instantiate(DEFINITIONS["existence3"], parse_mpl("(existence3[N,v1])"),
                            lambda digit: digit, ANCHORS)

    def test_expanded_atoms_follow_compiled_names_and_signs(self):
        found = list(vh._expanded_atoms(parse_mpl("!(or8[v1,v2,V6,v3,v4])"), DEFINITIONS, ANCHORS))
        self.assertEqual([(atom.head, positive) for atom, positive in found],
                         [("in2", False), ("=", False), ("=", False)])
        implied = list(vh._expanded_atoms(parse_mpl("(>[](in[v1,N])(=[v1,v2]))"), DEFINITIONS, ANCHORS))
        self.assertEqual([positive for _atom, positive in implied], [False, True])

    def test_fresh_names_take_the_first_free_letter_in_order_of_display(self):
        caption = vh._Caption(DEFINITIONS, vh._TEXT)
        first, second, third, fourth = (caption.fresh() for _ in range(4))
        for name, letters in ((first, ("x",)), (second, ("X",)), (third, ("x",)), (fourth, ("x", "y"))):
            caption.prefer(name, letters)
        caption.prefer(fourth, ("z",))   # the first slot giving letters wins
        self.assertEqual(caption.token(third), "x̂")
        self.assertEqual(caption.token(first), "x̂₁")
        self.assertEqual(caption.token(second), "X̂")
        self.assertEqual(caption.token(fourth), "ŷ")
        self.assertEqual(caption.token(third), "x̂")

    def test_a_fresh_name_keeps_only_its_own_letter_from_the_readings(self):
        # A reading's own letters stay free unless a book name or the letter a fresh name takes holds them.
        caption = vh._Caption(DEFINITIONS, vh._TEXT, taken={"n"})
        first, second = caption.fresh(), caption.fresh()
        caption.prefer(first, ("n", "m", "k"))
        self.assertEqual(caption.avoided_letters(), {"n"})
        caption.prefer(second, ("m", "k"))
        self.assertEqual(caption.avoided_letters(), {"n", "m"})
        self.assertEqual(caption.token(second), "m̂")
        self.assertEqual(caption.token(first), "n̂")
        self.assertEqual(caption.avoided_letters(), {"n", "m"})

    def test_a_fresh_name_no_slot_names_stops_the_caption(self):
        caption = vh._Caption(DEFINITIONS, vh._TEXT)
        with self.assertRaises(AssertionError):
            caption.token(caption.fresh())
        with self.assertRaises(AssertionError):
            caption.prefer("§99", ("x",))

    def test_load_compiled_definitions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = {"category": "or", "signature": "(or1[u_1,u_2])", "elements": ["(in[u_1,u_2])"],
                     "implications": []}
            atomic = {"category": "atomic", "signature": "(in[u_1,u_2])", "elements": [""]}
            (root / "GL_binary_shared.json").write_text(
                json.dumps({"or1": entry, "residual": dict(entry, category="and"), "in": atomic}),
                encoding="utf-8")
            batch = dict(entry, elements=["(=[u_1,u_2])"])
            (root / "GL_binary_B.json").write_text(json.dumps({"or1": batch, "or2": batch}),
                                                   encoding="utf-8")
            loaded = vh.load_compiled_definitions(root)
            self.assertEqual(set(loaded), {"or1", "residual"})
            self.assertEqual(loaded["or1"]["elements"], ["(in[u_1,u_2])"])
            self.assertEqual(vh.load_compiled_definitions(root / "missing"), {})

    def test_read_shared_definition_registry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stored = {"in": {"category": "atomic", "signature": "(in[u_1,u_2])", "elements": [""]},
                      "or1": {"category": "or", "signature": "(or1[u_1])", "elements": ["(in[u_1,u_1])"]}}
            (root / "GL_binary_Peano.json").write_text(json.dumps({"or9": stored["or1"]}), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "missing shared definition registry"):
                vh.read_shared_definition_registry(root)
            (root / vh.SHARED_DEFINITION_REGISTRY).write_text(json.dumps(stored), encoding="utf-8")
            self.assertEqual(vh.read_shared_definition_registry(root), stored)
            self.assertEqual(vh.read_shared_definition_registry(root / "missing"), {})


class HelperTests(unittest.TestCase):
    def chain(self, expression):
        return vh._flatten_chain(parse_mpl(expression))

    def test_substitutable(self):
        chain = self.chain("(>[v1,v2](in2[v1,v2,s])(>[V1](sequence[N,+,i0,v2,V1])(>[v3](in2[v2,v3,V1])"
                           "(>[v4](fold[N,s,+,*,V1,i0,v1,v4])(>[v5](remainder[N,+,*,v4,v3,v5])(=[v5,i0]))))))")
        self.assertTrue(vh._substitutable(chain, 0))      # s(v1): total
        self.assertTrue(vh._substitutable(chain, 2))      # V1(v2): v2 restricted
        self.assertTrue(vh._substitutable(chain, 3))      # product over V1: sequence premise
        self.assertFalse(vh._substitutable(chain, 4))     # remainder: never
        loose = self.chain("(>[w1,w2](in2[w1,w2,V2])(in2[w1,w2,V3]))")
        self.assertFalse(vh._substitutable(loose, 0))
        typed = self.chain("(>[v1](in[v1,N])(>[v2](in3[i1,v2,v1,*])(=[v1,v2])))")
        self.assertFalse(vh._substitutable(typed, 1))
        twice = self.chain("(>[w1](in[w1,N])(>[w2](in2[w1,w2,s])(>[](in2[w1,w1,s])(=[w2,w1]))))")
        self.assertFalse(vh._substitutable(twice, 1))
        with self.assertRaises(AssertionError):
            vh._substitutable(typed, 0)

    def test_restricted_and_same_application(self):
        chain = self.chain("(>[v1,v2](in[v1,V7])(>[](in2[v1,v2,V6])(=[v2,v2])))")
        self.assertTrue(vh._restricted("v1", chain, 1))
        self.assertFalse(vh._restricted("v2", chain, 1))
        self.assertTrue(vh._same_application(Atom("in2", ("a", "b", "F")), Atom("in2", ("a", "c", "F"))))
        self.assertFalse(vh._same_application(Atom("in2", ("a", "b", "F")), Atom("in2", ("b", "c", "F"))))
        self.assertTrue(vh._same_application(Atom("in3", ("a", "b", "c", "+")), Atom("in3", ("a", "b", "d", "+"))))
        self.assertFalse(vh._same_application(Atom("in3", ("a", "b", "c", "+")), Atom("in3", ("b", "a", "c", "+"))))
        self.assertFalse(vh._same_application(Atom("=", ("a", "b")), Atom("=", ("a", "b"))))

    def test_inclusion(self):
        self.assertEqual(vh._inclusion(self.chain("(>[w1,w2](in2[w1,w2,V2])(in2[w1,w2,V3]))")), ("V2", "V3"))
        self.assertIsNone(vh._inclusion(self.chain("(>[w1,w2](in2[w1,w2,V2])(in2[w2,w1,V3]))")))
        self.assertIsNone(vh._inclusion(self.chain("(>[w1](in2[w1,v2,V2])(in2[w1,v2,V3]))")))
        self.assertIsNone(vh._inclusion(self.chain("(>[w1,w2](in2[w1,w2,V2])(in2[w1,w2,V2]))")))
        self.assertIsNone(vh._inclusion(self.chain("(>[w1,w2](in[w1,N])(>[](in2[w1,w2,V2])(in2[w1,w2,V3])))")))

    def test_notations(self):
        readable = renderer()
        for head in ("=", "in", "in2", "in3", "fold", "interval", "prime", "NaturalNumbers", "AnchorFTA",
                     "EnumerationSet3", "EnumerationRelationSet1", "residual", "primeFactorSeq"):
            self.assertIn(head, readable.notations, head)
        for head in ("or1", "implication33", "existence3", "and27"):
            self.assertNotIn(head, readable.notations, head)

    def test_formula_reads_plain_relations_too(self):
        readable = renderer()
        self.assertEqual(readable.formula("(in3[i2,v4,v3,*])", as_html=False), "2 · v₄ = v₃")
        self.assertEqual(readable.formula("(or1[N,v1,s,i0])", as_html=False),
                         "(∃ x̂ ∈ ℕ: s(x̂) = v₁) ∨ v₁ = 0")

    def test_check_arity(self):
        readable = renderer()
        readable._check_arity(parse_mpl("(in3[v1,v2,v3,+])"))
        readable._check_arity(parse_mpl("(EnumerationSet3[i0,i1,i2,V1])"))
        readable._check_arity(parse_mpl("(residual[v1,v2,v3,+])"))
        with self.assertRaises(AssertionError):
            readable._check_arity(parse_mpl("(in3[v1,v2,v3])"))
        with self.assertRaises(AssertionError):
            readable._check_arity(parse_mpl("(limitSet[N,+,V1,v2])"))
        with self.assertRaises(AssertionError):
            vh._output_definition(parse_mpl("(fold[N,s,+,+,f,v1,v2])"))

    def test_orders_read_by_their_operation(self):
        readable = renderer()
        self.assertEqual(readable.formula("(preorder[N,+,v1,v2])", as_html=False), "v₁ ≤ v₂")
        self.assertEqual(readable.formula("!(preorder[N,*,v1,v2])", as_html=False), "v₁ ∤ v₂")
        self.assertEqual(readable.formula("!(strictOrder[N,+,v1,v2])", as_html=False), "v₁ ≮ v₂")
        self.assertEqual(readable.formula("!(strictOrder[N,*,v1,v2])", as_html=False), "¬(v₁ ∣ v₂ ∧ v₁ ≠ v₂)")
        self.assertIn("&lt;", readable.formula("(strictOrder[N,+,v1,v2])"))
        with self.assertRaises(AssertionError):   # the order's notation has no reading on s
            readable.formula("(preorder[N,s,v1,v2])", as_html=False)

    def test_function_types(self):
        readable = renderer()
        self.assertEqual(readable.formula("(fXY[f,X,N])", as_html=False), "f: X → ℕ")
        self.assertEqual(readable.formula("(sequence[N,+,i0,v1,V1])", as_html=False), "V₁: [0, v₁] → ℕ")
        self.assertEqual(readable.formula("(sequence[N,+,i0,v1,V1])"),
                         '<span class="rf-nb">V<sub>1</sub>: <span class="rf-unit">[0, v<sub>1</sub>]</span> → '
                         '<span class="bb-N">ℕ</span></span>')
        self.assertEqual(readable.formula("!(fXY[f,X,N])", as_html=False), "¬(f: X → ℕ)")
        self.assertEqual(readable._atom(parse_mpl("(fXY[f,X,N])"), False, {}, vh._Caption({}, vh._TEXT))[1], vh._TYPE)
        with self.assertRaises(AssertionError):
            readable.formula("(fXY[f,X])", as_html=False)

    def test_formula_strengths(self):
        readable = renderer()
        caption = vh._Caption(DEFINITIONS, vh._TEXT)
        self.assertEqual(readable._formula(parse_mpl("(in[v1,N])"), {}, caption), ("v₁ ∈ ℕ", vh._RELATION))
        self.assertEqual(readable._formula_in(parse_mpl("(fXY[V1,V2,N])"), {}, caption, vh._AND), "(V₁: V₂ → ℕ)")
        self.assertEqual(readable._formula(parse_mpl("!!(in[v1,N])"), {}, caption)[0], "v₁ ∈ ℕ")
        self.assertEqual(readable._formula(parse_mpl("!(&(in[v1,N])(in[v2,N]))"), {}, caption)[0],
                         "¬(v₁ ∈ ℕ ∧ v₂ ∈ ℕ)")
        existence = vh._Existence(("v9",), (parse_mpl("(in[v9,N])"), parse_mpl("(=[v9,v1])")))
        self.assertEqual(readable._existence(existence, True, {}, caption), ("∄ v₉ ∈ ℕ: v₉ = v₁", vh._QUANTIFIED))
        self.assertEqual(readable._atom(parse_mpl("(in2[v1,v2,s])"), True, {}, caption)[0], "s(v₁) ≠ v₂")
        self.assertEqual(readable._compiled(parse_mpl("(and27[v1,v2,v3,v4])"), True, {}, caption)[0],
                         "¬(v₁ = v₂ ∧ v₃ = v₄)")
        chain = vh._flatten_chain(parse_mpl("(>[v1](in2[v1,v2,s])(=[v2,v3]))"))
        self.assertEqual(readable._head(chain.head, {"v2": vh._Leaf("v7")}, {"v2": vh._Leaf("v7")}, caption),
                         "v₇ = v₃")
        self.assertEqual(readable._head_with_strength(parse_mpl("(=[v3,v2])"), {"v2": vh._Leaf("v7")},
                                                      {"v2": vh._Leaf("v7")}, caption), ("v₇ = v₃", vh._RELATION))
        self.assertEqual(readable._chain(chain, caption, substitute=False, nested=True)[0], "∀ v₁: s(v₁) = v₂ ⇒ v₂ = v₃")


class GeneratorCaptionTests(unittest.TestCase):
    """The caption hooks of `generate_full_proof_graph` around the renderer."""

    def setUp(self):
        import expression_utils
        import generate_full_proof_graph as gen
        from configuration_reader import configuration_reader
        self.gen = gen
        root = Path(__file__).resolve().parents[1]
        expression_utils.set_configuration(configuration_reader(root / "files/runs/main/configs/ConfigVisu.json"))
        self.saved = gen._readable_form_for_render
        gen._readable_form_for_render = renderer()

    def tearDown(self):
        self.gen._readable_form_for_render = self.saved

    def test_anchor_signatures_come_from_the_configuration(self):
        signatures = self.gen._anchor_signatures()
        self.assertEqual(signatures["AnchorFTA"], ANCHORS["AnchorFTA"])
        self.assertEqual(signatures["AnchorPeano"], ANCHORS["AnchorPeano"])
        self.assertTrue(all(name.startswith("Anchor") for name in signatures))

    def test_theorem_caption_in_both_spellings(self):
        theorem = PEANO + "(>[v1,v2,v3](in3[v1,v2,v3,+])(in3[v2,v1,v3,+])))"
        self.assertEqual(self.gen._readable_theorem(theorem, as_html=False), "v₁ + v₂ = v₂ + v₁")
        self.assertIn("v<sub>1</sub>", self.gen._readable_theorem(theorem))

    def test_row_captions_per_tag(self):
        rule = PEANO + "(>[w1,w2,w3](in3[w1,w2,w3,+])(in3[w2,w1,w3,+])))"
        implication = ["(in3[v2,v1,v3,+])", "main", "implication", rule, "main",
                       "(AnchorPeano[N,i0,s,+,*,i1])", "main", "(in3[v1,v2,v3,+])", "main"]
        self.assertIn("readable-grey implication", self.gen._row_caption_html(implication))
        self.assertIn("RULE:", self.gen._row_caption_html(implication))
        reformulated = ["(existence3[N,i1,s])", "main", "reformulated from", "(in2[i0,i1,s])", "main"]
        self.assertIn("REFORMULATED FROM:", self.gen._row_caption_html(reformulated))
        back = ["(in3[i1,i1,i1,*])", "main", "incubator back reformulation",
                "(>[w1](in3[i1,i1,w1,*])(=[w1,i1]))", "main"]
        self.assertIn("BACK-REFORMULATED FROM:", self.gen._row_caption_html(back))
        expansion = ["(implication33[V7,s,V6,V1,*])", "main", "disintegration", "(&(in[v1,N])(in[v2,N]))", "main"]
        self.assertIn("readable-grey reads", self.gen._row_caption_html(expansion))
        derived_reading = ["(existence3[N,v1,s])", "main", "implication",
                           "(>[w1](in2[i0,w1,s])(existence3[N,w1,s]))", "main", "(in2[i0,v1,s])", "main"]
        self.assertIn("∃", self.gen._row_caption_html(derived_reading))
        unfolded = ["(&(in[1,N])(in2[1,v1,s]))", "main", "expansion", "(existence3[N,v1,s])", "main"]
        self.assertIn("READS:", self.gen._row_caption_html(unfolded))
        repeated = ["(>[y1,y2](in2[y1,y2,V2])(in2[y1,y2,V3]))", "main", "expansion",
                    "(implication35[V2,V3])", "main"]
        self.assertEqual(self.gen._row_caption_html(repeated), "")
        anchor = ["(&(NaturalNumbers[N,i0,s,+,*])(in[i1,N]))", "main", "expansion",
                  "(AnchorPeano[N,i0,s,+,*,i1])", "main"]
        self.assertEqual(self.gen._row_caption_html(anchor), "")
        goal = ["(existence3[N,v1,s])_integration_goal", "main", "expansion for integration",
                "(or1[N,v1,s,i0])_integration_goal", "main"]
        self.assertIn("∃", self.gen._row_caption_html(goal))
        self.assertEqual(self.gen._row_caption_html(["(in[v1,N])", "main", "task formulation"]), "")
        self.assertEqual(self.gen._row_caption_html(["(in[v1,N])", "main", "validity name", "x", "main"]), "")

    def test_subproof_title_readings(self):
        proves = self.gen._subproof_title_reading(
            {"kind": "subproof", "implication_expr": "(>[v1](in[v1,N])(in2[v1,v2,s]))"})
        self.assertIn("PROVES:", proves)
        self.assertIn("follows", proves)
        case = self.gen._subproof_title_reading(
            {"kind": "_ordis_ branch", "disjunct": "(=[v1,i0])", "or_expr": "(or1[N,v1,s,i0])"})
        self.assertIn("CASE:", case)
        self.assertIn("OF:", case)
        self.assertIn("∃", case)
        asserts = self.gen._subproof_title_reading(
            {"kind": "_orint_ subproof", "disjunct": "(=[v1,i0])", "or_expr": "(or1[N,v1,s,i0])"})
        self.assertIn("ASSERTS:", asserts)
        self.assertEqual(self.gen._subproof_title_reading({"kind": "subproof"}), "")
        self.assertEqual(self.gen._subproof_title_reading({"kind": "other"}), "")

    def test_notation_key_and_zoom_in_description(self):
        self.assertIn('id="readable-notation"', self.gen._READABLE_NOTATION_HTML)
        self.assertIn("APPLIED WITH", self.gen._READABLE_NOTATION_HTML)
        self.assertIn("zoom in", self.gen.TAG_DESCRIPTIONS)


# Numbered definitions that name a named definition inside: their unfolding
# must stop at the name.
NAMED_INSIDE = {
    "existence40": {"category": "existence", "signature": "(existence40[u_1,u_2,u_3])",
                    "elements": ["(in[1,u_1])", "(primeFactorSeq[u_1,s,+,*,i0,i1,i2,u_2,u_3,1])"]},
    "and41": {"category": "and", "signature": "(and41[u_1,u_2,u_3])",
              "elements": ["(ordered[u_1,+,u_2])", "(inSequence[u_1,u_3,u_2])"]},
    "myNamed": {"category": "and", "signature": "(myNamed[u_1,u_2])",
                "elements": ["(in[u_1,u_2])"]},
}


class NamedTemplateTests(unittest.TestCase):
    """Every named definition reads through its own template, never unfolded."""

    def setUp(self):
        self.readable = vh.ReadableForm(dict(DEFINITIONS, **NAMED_INSIDE), ANCHORS, NOTATIONS, slot_letters=SLOT_LETTERS)

    def read(self, expression, as_html=False):
        return self.readable.formula(expression, as_html=as_html)

    def test_number_theory_and_set_templates(self):
        cases = {
            "(subset[V1,N])": "V₁ ⊆ ℕ",
            "!(subset[V1,V2])": "V₁ ⊈ V₂",
            "(empty[V1])": "V₁ = ∅",
            "!(empty[V1])": "V₁ ≠ ∅",
            "(minimum[N,+,V1,v1])": "v₁ = min V₁",
            "!(minimum[N,+,V1,v1])": "v₁ ≠ min V₁",
            "(hasMinimum[N,+,V1])": "V₁ has a minimum",
            "!(hasMinimum[N,+,V1])": "V₁ has no minimum",
            "(divisorSet[N,+,*,i2,v1,V1])": "V₁ = {d ∈ ℕ : 2 ≤ d ≤ v₁, d ∣ v₁}",
            "!(divisorSet[N,+,*,i2,v1,V1])": "V₁ ≠ {d ∈ ℕ : 2 ≤ d ≤ v₁, d ∣ v₁}",
            "(coprime[N,i0,s,*,v1,v2])": "gcd(v₁, v₂) = 1",
            "!(coprime[N,i0,s,*,v1,v2])": "gcd(v₁, v₂) ≠ 1",
            "(bezEq[N,+,*,i1,v1,v2,v3,v4])": "v₁ · v₂ = v₃ · v₄ + 1",
            "!(bezEq[N,+,*,i1,v1,v2,v3,v4])": "v₁ · v₂ ≠ v₃ · v₄ + 1",
            "(bez1[N,+,*,i1,v1,v2])": "∃ m, n ∈ ℕ: v₁ · m = v₂ · n ± 1",
            "!(bez1[N,+,*,i1,v1,v2])": "∄ m, n ∈ ℕ: v₁ · m = v₂ · n ± 1",
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(self.read(expression), expected)

    def test_sequence_and_factorization_templates(self):
        cases = {
            "(inSequence[N,v1,V1])": "v₁ is a value of V₁",
            "!(inSequence[N,v1,V1])": "v₁ is not a value of V₁",
            "(primeseq[N,+,*,i1,i2,V1])": "all values of V₁ are prime",
            "!(primeseq[N,+,*,i1,i2,V1])": "not all values of V₁ are prime",
            "(ordered[N,+,V1])": "V₁ is non-increasing",
            "!(ordered[N,+,V1])": "V₁ is not non-increasing",
            "(primeFactorSeq[N,s,+,*,i0,i1,i2,v1,V1,v2])":
                "v₂ = ∏(i=0..v₁) V₁(i) with primes V₁(0) ≥ V₁(1) ≥ … ≥ V₁(v₁)",
            "!(primeFactorSeq[N,s,+,*,i0,i1,i2,v1,V1,v2])":
                "¬(v₂ = ∏(i=0..v₁) V₁(i) with primes V₁(0) ≥ V₁(1) ≥ … ≥ V₁(v₁))",
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(self.read(expression), expected)

    def test_incubator_templates(self):
        cases = {
            "(constSeq[N,+,V1,i0,v1,V2,v2])": "V₂ = [0, v₁] ∧ V₁: V₂ → ℕ ∧ V₁ ≡ v₂",
            "(nonSequence[N,s,+,V1,v1,V2,v2,v3,v4])":
                "V₂ = V₁|≤ v₁ ∧ s(v₁) = v₄ ∧ V₁(v₄) = v₂, V₁(v₄) = v₃",
            "!(nonSequence[N,s,+,V1,v1,V2,v2,v3,v4])":
                "¬(V₂ = V₁|≤ v₁ ∧ s(v₁) = v₄ ∧ V₁(v₄) = v₂, V₁(v₄) = v₃)",
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(self.read(expression), expected)

    def test_substituted_arguments_keep_their_grouping(self):
        theorem = FTA + "(>[v1,v2,v3](in3[v1,v2,v3,+])(bez1[N,+,*,i1,v3,v1])))"
        self.assertEqual(self.readable.theorem(theorem, as_html=False),
                         "∃ m, n ∈ ℕ: (v₁ + v₂) · m = v₁ · n ± 1")

    def test_numbered_unfolding_stops_at_named_definitions(self):
        self.assertEqual(self.read("(existence40[N,v1,V1])"),
                         "∃ n̂ ∈ ℕ: n̂ = ∏(i=0..v₁) V₁(i) with primes V₁(0) ≥ V₁(1) ≥ … ≥ V₁(v₁)")
        self.assertEqual(self.read("(and41[N,V1,v1])"), "V₁ is non-increasing ∧ v₁ is a value of V₁")

    def test_named_definition_without_template_asserts(self):
        with self.assertRaises(AssertionError):
            self.read("(myNamed[v1,N])")
        with self.assertRaises(AssertionError):
            self.read("(bez1[N,+,*,i1,v1])")

    def test_html_keeps_relations_and_units_whole(self):
        html = self.read("(divisorSet[N,+,*,i2,v1,V1])", as_html=True)
        self.assertTrue(html.startswith('<span class="rf-nb">'))
        # A long set may break between its conditions, each kept whole.
        self.assertIn('<span class="rf-unit">{d ∈ <span class="bb-N">ℕ</span> :</span> '
                      '<span class="rf-unit">2 ≤ d ≤ v<sub>1</sub>,</span> '
                      '<span class="rf-unit">d ∣ v<sub>1</sub>}</span>', html)
        self.assertIn('<span class="rf-unit">non-increasing</span>', self.read("(ordered[N,+,V1])", as_html=True))
        product = self.read("(primeFactorSeq[N,s,+,*,i0,i1,i2,v1,V1,v2])", as_html=True)
        self.assertEqual(product.count('<span class="rf-nb">'), 2)
        self.assertIn('<span class="rf-big-sym">∏</span><span class="rf-big-lo">i = 0</span></span> '
                      'V<sub>1</sub>(i)', product)

    def test_template_bound_names_never_meet_page_names(self):
        # A name a notation binds is never a letter the proof pages use for a
        # variable (v, w, V, W, y, Y with digits; Compile refuses them), so
        # every page-style name in a reading is an argument. A notation's
        # product binds its own index i, as every fold does.
        samples = {
            "residual": "(residual[v1,v2,v3,+])", "infiniteSequence": "(infiniteSequence[V1,N])",
            "constSeq": "(constSeq[N,+,V1,i0,v1,V2,v2])", "nonInterval": "(nonInterval[N,s,+,V1,v1,V2,v2,v3])",
            "nonSequence": "(nonSequence[N,s,+,V1,v1,V2,v2,v3,v4])", "bezEq": "(bezEq[N,+,*,i1,v1,v2,v3,v4])",
            "bez1": "(bez1[N,+,*,i1,v1,v2])", "coprime": "(coprime[N,i0,s,*,v1,v2])",
            "inSequence": "(inSequence[N,v1,V1])", "primeseq": "(primeseq[N,+,*,i1,i2,V1])",
            "ordered": "(ordered[N,+,V1])", "subset": "(subset[V1,V2])", "empty": "(empty[V1])",
            "minimum": "(minimum[N,+,V1,v1])", "hasMinimum": "(hasMinimum[N,+,V1])",
            "divisorSet": "(divisorSet[N,+,*,i2,v1,V1])",
            "primeFactorSeq": "(primeFactorSeq[N,s,+,*,i0,i1,i2,v1,V1,v2])",
            "limitSet": "(limitSet[N,+,V1,v2,V2])",
        }
        page_name = re.compile(r"[vwyVWY][₀₁₂₃₄₅₆₇₈₉]+")
        for head, expression in samples.items():
            arguments = {vh.display_token(token, vh._TEXT) for token in parse_mpl(expression).arguments}
            for sign in ("", "!"):
                with self.subTest(expression=sign + expression):
                    text = self.read(sign + expression)
                    self.assertTrue(set(page_name.findall(text)) <= arguments, text)
                    bare = re.sub(r"[∑∏]\(i=|\(i\)", "", text)
                    self.assertIsNone(re.search(r"(?<!\w)[vwyVWYi](?!\w)", bare), text)
                    bound = [group for group in re.findall(r"[∃∄] (?:primes )?([^:]+):", text)]
                    bound += re.findall(r"\{(\w) ∈", text)
                    # A reading's own letters never are those of the expression's variables.
                    variable_letters = {token[0] for token in parse_mpl(expression).arguments if token[:1].isalpha()}
                    for group in bound:
                        letters = set(re.findall(r"[A-Za-z]", group.split("∈")[0]))
                        self.assertFalse(letters & variable_letters, text)

    def test_script_spelling(self):
        self.assertEqual(vh._TEXT.script("0", False), "₀")
        self.assertEqual(vh._TEXT.script("k", False), "ₖ")
        self.assertEqual(vh._TEXT.script("2", True), "²")
        self.assertEqual(vh._HTML.script("k", False), "<sub>k</sub>")
        self.assertEqual(vh._HTML.script("2", True), "<sup>2</sup>")
        with self.assertRaises(AssertionError):
            vh._TEXT.script("q", False)


class NotationLayoutTests(unittest.TestCase):
    """A notation's template laid out with an atom's arguments (`ReadableForm._read` and its helpers)."""

    def setUp(self):
        self.notations = vh.reading_notations([
            ("pair", ["a", "b", "M"], {"reads": r"{M} = \mbox{\{{a}, {b}\}}"}),
            ("both", ["f", "a", "b"], {"reads": r"{f}({a}) = {b} \land {a} \in {b}", "negated": r"\neg {a}"}),
            ("lines", ["n", "P", "k"], {"reads": r"{n} = \prod_{j=0}^{{k}} {P}(j) \\ \text{with } {P}(0) \ge {P}({k})"}),
            ("quantified", ["a", "b"], {"reads": r"\exists m: {a} \cdot m = {b}"}),
            ("restricted", ["f", "n", "g"], {"reads": r"{g} = {f}|_{\le {n}}"}),
            ("arith", ["a", "b", "c", "op"], {"reads": r"{a} {op} {b} \cdot {c} = 0"}),
            ("sentence", ["a"], {"reads": r"{a} \text{ is odd}"}),
            ("total", ["f", "n", "m", "p"], {"reads": r"\sum_{i={n}}^{{m}} {f}(i) = {p}"}),
            ("scripted", ["x"], {"reads": r"p_0 \le {x}^2"}),
        ])
        self.text = vh.ReadableForm({}, {}, self.notations)
        self.html = vh.ReadableForm({}, {}, self.notations, structured_implications=True)
        self.caption = vh._Caption({}, vh._TEXT)

    def reads(self, name):
        return self.notations[name][1]["reads"]

    def test_reading_notations(self):
        self.assertEqual(self.notations["in"][0], ("1", "2"))
        self.assertEqual(self.notations["pair"][0], ("a", "b", "M"))
        self.assertEqual(self.reads("sentence"),
                         (notation_template.Slot("a"), notation_template.Space(), notation_template.Words(" is odd")))
        with self.assertRaises(AssertionError):
            vh.reading_notations([("bad", ["a"], {"reads": r"\foo {a}"})])

    def test_atom_reading_and_units(self):
        self.assertEqual(self.text.atom_reading("pair", ["v1", "i2", "V1"], as_html=False), "V₁ = {v₁, 2}")
        self.assertEqual(self.html.atom_reading("pair", ["v1", "i2", "V1"]),
                         '<span class="rf-nb">V<sub>1</sub> = <span class="rf-unit">{v<sub>1</sub>, 2}</span></span>')
        self.assertEqual(self.text.atom_reading("pair", ["a", "b", "M"], negated=True, as_html=False), "¬(M = {a, b})")

    def test_parts_lines_binders_and_strengths(self):
        self.assertEqual(self.text._read(self.reads("both"), {"f": "s", "a": "v1", "b": "V1"}, {}, self.caption),
                         ("s(v₁) = V₁ ∧ v₁ ∈ V₁", vh._AND))
        html = self.html.atom_reading("both", ["s", "v1", "V1"])
        self.assertIn("rf-conjunction", html)
        self.assertEqual(html.count('<span class="rf-nb">'), 2)
        self.assertEqual(self.text.atom_reading("both", ["s", "v1", "V1"], negated=True, as_html=False), "¬ v₁")
        self.assertEqual(self.text._read(self.reads("lines"), {"n": "v1", "P": "V1", "k": "v2"}, {}, self.caption),
                         ("v₁ = ∏(j=0..v₂) V₁(j) with V₁(0) ≥ V₁(v₂)", vh._AND))
        self.assertIn("rf-continued", self.html.atom_reading("lines", ["v1", "V1", "v2"]))
        self.assertEqual(self.text._read(self.reads("quantified"), {"a": "v1", "b": "v2"}, {}, self.caption),
                         ("∃ m: v₁ · m = v₂", vh._QUANTIFIED))
        self.assertEqual(self.html.atom_reading("quantified", ["v1", "v2"]).count('<span class="rf-nb">'), 2)
        self.assertEqual(self.text._read(self.reads("restricted"), {"f": "V1", "n": "v1", "g": "V2"}, {}, self.caption,
                                         negate=True), ("¬(V₂ = V₁|≤ v₁)", vh._RELATION))
        self.assertIn('<span class="rf-unit">V<sub>1</sub>|<sub>≤ v<sub>1</sub></sub></span>',
                      self.html.atom_reading("restricted", ["V1", "v1", "V2"]))

    def test_terms_operations_and_words(self):
        sums = {"v1": vh._Operation("+", vh._Leaf("v2"), vh._Leaf("v3"))}
        arith = self.reads("arith")
        self.assertEqual(self.text._read(arith, {"a": "v1", "b": "v4", "c": "v5", "op": "+"}, sums, self.caption)[0],
                         "(v₂ + v₃) + v₄ · v₅ = 0")
        self.assertEqual(self.text._read(arith, {"a": "v1", "b": "v4", "c": "v5", "op": "f"}, sums, self.caption)[0],
                         "f(v₂ + v₃, v₄) · v₅ = 0")
        self.assertEqual(self.text._read(self.reads("sentence"), {"a": "v1"}, sums, self.caption)[0], "(v₂ + v₃) is odd")
        self.assertEqual(self.text._read(self.reads("sentence"), {"a": "v9"}, sums, self.caption)[0], "v₉ is odd")
        self.assertEqual(self.text._word(vh._Apply(vh._Leaf("s"), vh._Leaf("v1")), self.caption), "s(v₁)")
        self.assertEqual(self.text._word(vh._Big("+", "f", vh._Leaf("i0"), vh._Leaf("v1")), self.caption),
                         "(∑(i=0..v₁) f(i))")
        total = self.reads("total")
        self.assertEqual(self.text._read(total, {"f": "id", "n": "i1", "m": "v1", "p": "v2"}, {}, self.caption)[0],
                         "∑(i=1..v₁) i = v₂")
        self.assertEqual(self.text._read(total, {"f": "V1", "n": "i1", "m": "v1", "p": "v2"}, {}, self.caption)[0],
                         "∑(i=1..v₁) V₁(i) = v₂")
        self.assertEqual(self.text._read(self.reads("scripted"), {"x": "v1"}, {}, self.caption)[0], "p₀ ≤ v₁²")
        self.assertIn("<sub>0</sub>", self.html.atom_reading("scripted", ["v1"]))

    def test_side_operand_and_tree(self):
        nodes = list(notation_template.parse(r"{f}({a}) + 2 \cdot {b} = 0", ["f", "a", "b"])[0])
        arguments = {"f": "s", "a": "v1", "b": "v2"}
        term, end = self.text._side(nodes, 0, arguments, {})
        self.assertEqual(term, vh._Operation("+", vh._Apply(vh._Leaf("s"), vh._Leaf("v1")),
                                             vh._Operation("*", vh._Leaf("2"), vh._Leaf("v2"))))
        self.assertEqual(nodes[vh._skip_spaces(nodes, end)], notation_template.Glyph("="))
        self.assertEqual(self.text._operand(nodes, 0, arguments, {"v1": vh._Leaf("v7")}),
                         (vh._Apply(vh._Leaf("s"), vh._Leaf("v7")), 4))
        leaves = [vh._Leaf("a"), vh._Leaf("b"), vh._Leaf("c")]
        self.assertEqual(vh._operation_tree(leaves, ["+", "+"]),
                         vh._Operation("+", vh._Operation("+", leaves[0], leaves[1]), leaves[2]))
        self.assertEqual(vh._operation_tree(leaves, ["+", "*"]),
                         vh._Operation("+", leaves[0], vh._Operation("*", leaves[1], leaves[2])))

    def test_big_body(self):
        nodes = list(notation_template.parse(r"\sum_{i=0}^{{m}} {f}(i) = 1", ["f", "m"])[0])
        self.assertEqual(self.text._big_body(nodes, 1, nodes[0], {"f": "id", "m": "v1"}, {}, self.caption), ("i", 6))
        self.assertEqual(self.text._big_body(nodes, 1, nodes[0], {"f": "V1", "m": "v1"}, {}, self.caption), ("V₁(i)", 6))

    def test_template_helpers(self):
        nodes = list(notation_template.parse(r"\exists m: ({a} \land {b}) \land {c} : {a} \to {b}", ["a", "b", "c"])[0])
        binder, body = vh._template_binder(nodes)
        self.assertEqual(binder[-1], notation_template.Glyph(":"))
        parts = vh._template_split(body, notation_template.Glyph("∧"))
        self.assertEqual(len(parts), 2)   # the ∧ inside the brackets does not split
        self.assertTrue(vh._template_type(parts[1]))
        self.assertFalse(vh._template_type(parts[0]))
        self.assertEqual(vh._template_binder([notation_template.Slot("a")]), (None, [notation_template.Slot("a")]))
        lines = notation_template.parse(r"{a} \\ {b}", ["a", "b"])[0]
        self.assertEqual(vh._template_split(lines, notation_template.Break()),
                         [[notation_template.Slot("a")], [notation_template.Slot("b")]])
        self.assertEqual(vh._bracket_step(notation_template.Glyph("[")), 1)
        self.assertEqual(vh._bracket_step(notation_template.Glyph(")")), -1)
        self.assertEqual(vh._bracket_step(notation_template.Slot("a")), 0)
        self.assertTrue(vh._starts_operand(notation_template.Letters("m")))
        self.assertFalse(vh._starts_operand(notation_template.Glyph("(")))
        words = list(notation_template.parse(r"{a} \text{ is } {b}", ["a", "b"])[0])
        self.assertEqual(vh._skip_spaces(words, 1), 2)
        self.assertTrue(vh._beside_words(words, 0, 1))
        self.assertTrue(vh._beside_words(words, 4, -1))
        self.assertFalse(vh._beside_words(words, 0, -1))
        self.assertEqual(vh._template_operator([notation_template.Name("mod")], 0, {}), "mod")
        self.assertEqual(vh._template_operator([notation_template.Slot("op")], 0, {"op": "*"}), "*")
        self.assertIsNone(vh._template_operator([notation_template.Glyph("=")], 0, {}))
        self.assertIsNone(vh._template_operator([], 0, {}))

    def test_continued_lines_and_product_index(self):
        html = vh._continued_lines(["a", "b", "c"])
        self.assertEqual(html.count("rf-continued"), 2)
        self.assertTrue(html.startswith("<span class='rf-lines'><span class='rf-line'>a</span>"))
        with self.assertRaises(AssertionError):
            vh._continued_lines(["a"])
        self.assertEqual(vh._TEXT.big_operator("∏", "0", "k", "p", "j"), "∏(j=0..k) p")
        self.assertIn('<span class="rf-big-lo">j = 0</span>', vh._HTML.big_operator("∏", "0", "k", "p", "j"))



class BookNameCaptionTests(unittest.TestCase):
    """Captions name bound variables as the books do: slot letters with the bound mark (D-669)."""

    T = "̂"

    def test_an_expansion_names_its_witness_by_its_slot(self):
        # existence3[N,n,s]: some witness typed in N whose successor is n; it fills in2's input.
        form = vh.ReadableForm(DEFINITIONS, ANCHORS, NOTATIONS, slot_letters=only({"in2": (("x",), ("y",), ())}))
        text = form.formula("(existence3[N,n,s])", as_html=False)
        self.assertIn("x" + self.T, text)
        self.assertNotRegex(text, r"[yY][₀-₉]")

    def test_a_taken_name_gets_the_next_free_letter_then_an_index(self):
        taken = "x" + vh.TILDE
        expression = "(>[" + taken + "](in[" + taken + ",N])(existence3[N," + taken + ",s]))"
        form = vh.ReadableForm(DEFINITIONS, ANCHORS, NOTATIONS, slot_letters=only({"in2": (("x",), ("y",), ())}))
        self.assertIn("x" + self.T + "₁", form.formula(expression, as_html=False))
        form = vh.ReadableForm(DEFINITIONS, ANCHORS, NOTATIONS, slot_letters=only({"in2": (("x", "z"), ("y",), ())}))
        text = form.formula(expression, as_html=False)
        self.assertIn("z" + self.T, text)
        self.assertNotIn("x" + self.T + "₁", text)

    def test_the_slots_of_in_and_equality_name_last(self):
        # The witness stands in in's first slot before in2's input; in2's letters name it all the same.
        form = vh.ReadableForm(DEFINITIONS, ANCHORS, NOTATIONS,
                               slot_letters=only({"in": (("t",), ("X",)), "in2": (("x",), ("y",), ())}))
        text = form.formula("(existence3[N,n,s])", as_html=False)
        self.assertIn("x" + self.T, text)
        self.assertNotIn("t" + self.T, text)

    def test_without_slot_letters_a_caption_stops(self):
        form = vh.ReadableForm(DEFINITIONS, ANCHORS, NOTATIONS, slot_letters=only({}))
        with self.assertRaises(AssertionError) as stop:
            form.formula("(existence3[N,n,s])", as_html=False)
        self.assertIn("stands in no named slot", str(stop.exception))
        # A head that is neither a configured MPL nor a compiled name stops it too.
        with self.assertRaises(AssertionError):
            vh.ReadableForm(DEFINITIONS, ANCHORS, NOTATIONS).formula("(existence3[N,n,s])", as_html=False)

    def test_a_readings_own_letters_are_numbered_beside_the_variables(self):
        form = vh.ReadableForm(DEFINITIONS, ANCHORS, NOTATIONS)
        # bez1 reads "∃ m, n ∈ ℕ: a · m = b · n ± 1"; its arguments n and m make the reading number its m and n.
        self.assertEqual(form.formula("(bez1[N,+,*,i1,n,m])", as_html=False), "∃ m₁, n₁ ∈ ℕ: n · m₁ = m · n₁ ± 1")
        # The index skips one a variable of the caption holds.
        self.assertEqual(form.formula("(bez1[N,+,*,i1,n,m₁])", as_html=False), "∃ m₂, n₁ ∈ ℕ: n · m₂ = m₁ · n₁ ± 1")
        self.assertEqual(form.formula("(bez1[N,+,*,i1,a,b])", as_html=False), "∃ m, n ∈ ℕ: a · m = b · n ± 1")

    def test_a_letter_in_a_script_is_numbered_inside_it(self):
        nodes, problems = notation_template.parse(r"\exists p_k: {a} = k", ("a",))
        self.assertEqual(problems, [])
        mapping = vh._reading_letter_map(nodes, {"k"}, {"k", "k₁"})
        self.assertEqual(mapping, {"k": 2})
        renamed = vh._renamed_template(nodes, mapping)
        self.assertIn(notation_template.Script("k2", False), renamed)
        self.assertIn(notation_template.Letters("k₂"), renamed)
        self.assertEqual(vh._reading_letter_map(nodes, {"q"}, set()), {})

    def test_names_in_expressions(self):
        self.assertEqual(vh._names_in(parse_mpl("(>[a](in[a,N])!(in2[a,b,s]))")), {"a", "N", "b", "s"})

    def test_slot_letters_from_the_config(self):
        self.assertEqual(vh.reading_letters([("in3", ("1", "2", "3", "4"), {"1": ("a", "b"), "2": ("b",), "3": ("c",)}),
                                             ("in", ("1", "2"), {})]),
                         {"in3": (("a", "b"), ("b",), ("c",), ()), "in": ((), ())})


class HyphenatedWordTests(unittest.TestCase):
    """The words of a notation's `\\text{…}`: a hyphenated word never breaks at its hyphen (`_Spelling.words`)."""

    def setUp(self):
        self.notations = vh.reading_notations([
            ("adder", ["a", "b"], {"reads": r"{a} \text{ is a ripple-carry adder on } {b}"}),
            ("minus", ["a", "b"], {"reads": r"{b} = {a} - 1"}),
            ("tight", ["a", "b"], {"reads": r"{b} = {a}-1"}),
        ])
        self.html = vh.ReadableForm({}, {}, self.notations, structured_implications=True)
        self.text = vh.ReadableForm({}, {}, self.notations)

    def test_a_hyphenated_word_is_one_unit_in_html(self):
        self.assertEqual(vh._HTML.words(" is a ripple-carry adder on "),
                         ' is a <span class="rf-unit">ripple-carry</span> adder on ')
        self.assertEqual(vh._HTML.words("ripple-carry"), '<span class="rf-unit">ripple-carry</span>')
        self.assertEqual(vh._HTML.words("an end-to-end 4-bit path"),
                         'an <span class="rf-unit">end-to-end</span> <span class="rf-unit">4-bit</span> path')
        self.assertIn('is a <span class="rf-unit">ripple-carry</span> adder on',
                      self.html.atom_reading("adder", ["v1", "V1"]))

    def test_other_hyphens_and_plain_words_are_literal_text(self):
        for words in (" is odd", " -n ", "n - 1", "odd -", "a - b < c"):
            self.assertEqual(vh._HTML.words(words), vh._HTML.text(words))
        self.assertEqual(vh._HTML.words("a - b < c"), "a - b &lt; c")
        self.assertEqual(vh._TEXT.words(" is a ripple-carry adder on "), " is a ripple-carry adder on ")
        self.assertEqual(self.text.atom_reading("adder", ["v1", "V1"], as_html=False), "v₁ is a ripple-carry adder on V₁")

    def test_a_minus_in_a_formula_is_unchanged(self):
        for name, formula in (("minus", "v<sub>2</sub> = v<sub>1</sub> - 1"), ("tight", "v<sub>2</sub> = v<sub>1</sub>-1")):
            html = self.html.atom_reading(name, ["v1", "v2"])
            self.assertIn(formula, html)
            self.assertNotIn("rf-unit", html)


class MarkSpellingTests(unittest.TestCase):
    """Marked letters and digits on the pages: marks stand clear of the base (D-669)."""

    def test_marked_letters_take_a_placing_font_and_keep_their_marks(self):
        T, H = "̃", "̂"
        self.assertEqual(vh._html_marks("X" + T), '<span class="rf-acc">X' + T + "</span>")
        self.assertEqual(vh._html_marks("a" + H + T + " &amp; b"), '<span class="rf-acc">a' + H + T + "</span> &amp; b")
        self.assertEqual(vh._HTML.indexed("x" + T, "1", 0), '<span class="rf-acc">x' + T + "</span><sub>1</sub>")
        self.assertEqual(vh._TEXT.text("X" + T), "X" + T)

    def test_marked_digits_are_drawn_with_spacing_marks(self):
        self.assertEqual(vh._html_marks("1̂"), '<span class="rf-acc-digit" data-acc="ˆ">1</span>')
        self.assertEqual(vh._html_marks("12 x"), "12 x")

    def test_the_books_read_slot_letters_from_the_configuration(self):
        import expression_utils
        import generate_full_proof_graph as gen
        from configuration_reader import configuration_reader
        expression_utils.set_configuration(configuration_reader(ROOT / "files" / "runs" / "main" / "configs" / "ConfigVisu.json"))
        letters = gen._slot_letters()
        self.assertEqual(letters, SLOT_LETTERS)
        self.assertEqual(letters["fXY"], (("f", "g", "h"), ("X", "Y", "Z"), ("Y", "Z", "X")))
        self.assertEqual(letters["in3"][3], ())


class HtmlGenCacheAndFastPathTests(unittest.TestCase):
    """Tests covering Experiment 3 memoization, presentation cache isolation, and compiled pieces."""

    def test_html_marks_fast_path_and_escape(self):
        self.assertEqual(vh._html_marks("plain text 123"), "plain text 123")
        self.assertEqual(vh._HTML.text("plain"), "plain")
        self.assertEqual(vh._HTML.text("a < b & c"), "a &lt; b &amp; c")
        self.assertEqual(vh._html_marks("xᶜᶜ"), 'x<sup class="rf-copy">cc</sup>')
        self.assertEqual(vh._HTML.text("x_1ᶜ".replace("_1", "")), 'x<sup class="rf-copy">c</sup>')

    def test_display_token_cache_and_repeated_invalid_copy_assertion(self):
        self.assertEqual(vh.display_token("v1", vh._HTML), "v<sub>1</sub>")
        self.assertEqual(vh.display_token("v1", vh._HTML), "v<sub>1</sub>")
        self.assertEqual(vh.display_token("i2", vh._TEXT), "2")
        for _ in range(2):
            with self.assertRaisesRegex(AssertionError, "bound variable cannot be copied"):
                vh.display_token("w1_copy", vh._HTML)

    def test_presentation_cache_isolation_and_identical_reuse(self):
        base = vh.ReadableForm(DEFINITIONS, ANCHORS, NOTATIONS, structured_implications=True, slot_letters=SLOT_LETTERS)
        aliases = {"v2": "v1"}
        p1 = base.presentation(copy_aliases=aliases, collapse_copies=True)
        aliases["v3"] = "v1"  # Post-call mutation must not affect p1's key or stored aliases.
        p2 = base.presentation(copy_aliases={"v2": "v1"}, collapse_copies=True)
        p_other = base.presentation(copy_aliases={"v3": "v1"}, collapse_copies=True)
        p_compact = base.presentation(annotate_compacts=True)
        p_emph = base.presentation(emphasized_tokens={"v1"})

        self.assertIs(p1.cache, p2.cache)
        self.assertIsNot(p1.cache, p_other.cache)
        self.assertIsNot(p1.cache, p_compact.cache)
        self.assertIsNot(p1.cache, p_emph.cache)

        expr = "(=[v1,v2])"
        out_p1 = p1.formula(expr)
        out_p_other = p_other.formula(expr)
        self.assertIn("copy-mixed", out_p1)
        self.assertNotIn("copy-mixed", out_p_other)
        out_compact = p_compact.formula("(residual[v3,v2,v1,+])")
        self.assertIn("data-common-definition=", out_compact)
        # Repeat call hits pure popup key while preserving the exact same span and common_popups entry.
        self.assertEqual(p_compact.formula("(residual[v3,v2,v1,+])"), out_compact)
        self.assertNotIn("data-common-definition=", base.formula("(residual[v3,v2,v1,+])"))

    def test_compiled_piece_covers_big_restriction_slotscript_and_slot_operator(self):
        notations = vh.reading_notations([
            ("oprel", ("a", "b", "op", "c"), {"reads": r"{a} {op} {b} = {c}"}),
            ("powrel", ("a", "n", "c"), {"reads": r"{a}^{{n}} = {c}"}),
            ("restrel", ("f", "x", "n"), {"reads": r"{f}|_{≤ {n}}({x})"}),
            ("bigrel", ("f", "a", "b", "r"), {"reads": r"{r} = \prod_{i={a}}^{{b}} {f}(i)"}),
        ])
        for as_html in (True, False):
            form = vh.ReadableForm({}, {}, notations, structured_implications=True)
            self.assertEqual(
                form.atom_reading("oprel", ["v1", "v2", "+", "v3"], as_html=as_html),
                form.atom_reading("oprel", ["v1", "v2", "+", "v3"], as_html=as_html),
            )
            self.assertIn("+", form.atom_reading("oprel", ["v1", "v2", "+", "v3"], as_html=False))
            self.assertEqual(
                form.atom_reading("oprel", ["v1", "v2", "g", "v3"], as_html=False),
                "g(v₁, v₂) = v₃",
            )
            self.assertEqual(form.atom_reading("powrel", ["v1", "i2", "v2"], as_html=False), "v₁² = v₂")
            self.assertIn("<sub>", form.atom_reading("restrel", ["F", "v1", "n"], as_html=True))
            self.assertIn("∏(i=0..n) f(i)", form.atom_reading("bigrel", ["f", "i0", "n", "r"], as_html=False))

    def test_rule_application_template_cache_and_complete_caption_implication(self):
        from proof_reader_html import complete_caption
        # Without compact popups or template letters, rule templates key solely on (rule, as_html).
        plain_form = vh.ReadableForm(DEFINITIONS, ANCHORS, NOTATIONS, structured_implications=True, slot_letters=SLOT_LETTERS).presentation(
            annotate_compacts=False, collapse_copies=True
        )
        plain_rule = "(>[w1,w2,w3](in[w1,N])(>[](in3[w1,w2,w3,+])(in3[w2,w1,w3,+])))"
        plain_r1 = plain_form.rule_application(
            "(in3[v2,v1,v3,+])", plain_rule, ["(in[v1,N])", "(in3[v1,w2_tmp,v3,+])".replace("w2_tmp", "v2")], include_result=True,
        )
        plain_r2 = plain_form.rule_application(
            "(in3[v5,v4,v6,+])", plain_rule, ["(in[v4,N])", "(in3[v4,v5,v6,+])"], include_result=True,
        )
        self.assertIn(("rule_tpl", plain_rule, True), plain_form.cache)
        self.assertIn("v<sub>1</sub>", plain_r1)
        self.assertIn("v<sub>4</sub>", plain_r2)

        # With annotate_compacts=True on a compact head, popup capture uses rule_tpl_taken instead of rule_tpl.
        form = vh.ReadableForm(DEFINITIONS, ANCHORS, NOTATIONS, structured_implications=True, slot_letters=SLOT_LETTERS).presentation(
            annotate_compacts=True, collapse_copies=True
        )
        rule = "(>[w1,w2,w3](in[w1,N])(>[](in3[w3,w2,w1,+])(residual[w1,w2,w3,+])))"
        r1 = form.rule_application(
            "(residual[v1,v2,v3,+])", rule, ["(in[v1,N])", "(in3[v3,v2,v1,+])"], include_result=True,
        )
        r2 = form.rule_application(
            "(residual[v4,v5,v6,+])", rule, ["(in[v4,N])", "(in3[v6,v5,v4,+])"], include_result=True,
        )
        self.assertNotIn(("rule_tpl", rule, True), form.cache)
        self.assertTrue(any(isinstance(k, tuple) and k[0] == "rule_tpl_taken" for k in form.cache))
        self.assertIn("v<sub>1</sub>", r1)
        self.assertIn("v<sub>4</sub>", r2)
        cap = complete_caption(
            ["(residual[v1,v2,v3,+])", "main", "implication", rule, "main", "(in[v1,N])", "main", "(in3[v3,v2,v1,+])", "main"],
            form,
        )
        self.assertIn("RULE:", cap)
        self.assertIn("data-common-definition=", cap)

        # Even with annotate_compacts=False, a template introducing letters (e.g. gcd's m,n / bez1) routes to rule_tpl_taken.
        bez_notations = vh.reading_notations([
            ("bezrel", ("a", "b"), {"reads": r"\exists m, n \in \mathbb{N}: {a} \cdot m = {b} \cdot n"}),
        ])
        bez_form = vh.ReadableForm({}, {}, bez_notations, structured_implications=True)
        bez_rule = "(>[w1,w2](in[w1,N])(bezrel[w1,w2]))"
        bez_out = bez_form.rule_application("(bezrel[m,n])", bez_rule, ["(in[m,N])"])
        self.assertNotIn(("rule_tpl", bez_rule, True), bez_form.cache)
        self.assertIn("m<sub>1</sub>", bez_out)

    def test_direct_unit_coverage_of_cached_html_and_template_helpers(self):
        import generate_full_proof_graph as gen
        span = gen._mpl_clickable_html("(in3[i0,v1,v2,+])")
        self.assertIn('data-text="(in3[i0,v1,v2,+])"', span)
        self.assertIn('data-parts="in3"', span)
        self.assertIn("(in3[0,v1,v2,+])", span)

        self.assertEqual(gen._format_validity_tag(""), "")
        self.assertEqual(gen._format_validity_tag_cached("main_boundary_(i0)"), ' <span class="validity-tag">(main<wbr>_boundary_(0))</span>')
        self.assertEqual(gen._format_validity_tag_cached("(main)"), ' <span class="validity-tag">(main)</span>')

        self.assertEqual(vh._names_in_one(parse_mpl("(>[x](in[x,N])!(in2[x,y,s]))")), frozenset({"x", "N", "y", "s"}))
        with self.assertRaisesRegex(AssertionError, "unknown MPL node"):
            vh._names_in_one("not-an-ast")

        sig_ok, sig_args, elems, digits, bad_u, ahead, alen, adigits = vh._parsed_compiled_entry(
            "implication", "(implication2525[])", tuple(DEFINITIONS["implication2525"]["elements"])
        )
        self.assertTrue(sig_ok)
        self.assertEqual(sig_args, ())
        self.assertEqual(bad_u, ())
        self.assertEqual((ahead, alen), ("AnchorFTA", 8))
        self.assertEqual(len(elems), 4)
        self.assertIn("9", digits)
        self.assertEqual(len(adigits), 8)

        self.assertEqual(
            dict(vh._rule_binding_cached("(>[w1](in[w1,N])(=[w1,w1]))", ("(in[v3,N])",), "(=[v3,v3])")),
            {"w1": "v3"},
        )
        self.assertIsNone(vh._rule_binding_cached("(>[w1](in[w1,N])(=[w1,w1]))", ("(in[v3,N])",), "(=[v3,v4])"))

        nodes, problems = notation_template.parse(r"\forall x \in \mathbb{N}: {a} \text{ has } {b}|_{x}", ("a", "b"))
        self.assertEqual(problems, [])
        compiled = vh._compile_piece(nodes)
        self.assertEqual(compiled, vh._compile_piece(nodes))
        self.assertGreater(len(compiled), 2)
        analyzed = vh._analyze_template(nodes)
        self.assertEqual(len(analyzed), 1)
        self.assertIsNotNone(analyzed[0][0])
        self.assertFalse(analyzed[0][2])
        with self.assertRaisesRegex(AssertionError, "restriction follows the term"):
            vh.ReadableForm({}, {}, {})._eval_compiled_piece(((vh._OP_RESTRICTION, ()),), {}, {}, vh._Caption({}, vh._TEXT))


if __name__ == "__main__":
    unittest.main()
