# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Unit tests of the MPLs' common notation (`configurator.notation`): the template language and the definition reading."""

import re
import unittest

from configurator import model, notation
from proof_export.mpl import parse_mpl

GCD_SLOTS = ["N", "+", "*", "a", "b", "g"]
GCD = {"reads": r"\gcd({a}, {b}) = {g}", "negated": r"\gcd({a}, {b}) \ne {g}"}
ORDER = {"by": "+", "cases": {"+": {"reads": r"{n} \le {m}", "negated": r"{n} \nleq {m}"},
                              "*": {"reads": r"{n} \mid {m}", "negated": r"{n} \nmid {m}"}}}
ATOMIC_SLOTS = {i["name"]: [a["name"] for a in i["args"]] for i in model.ATOMIC_INTERFACES}


def read(template, slots=GCD_SLOTS):
    """The reading of a one-reading template on the MPL's own slots."""
    return notation.reading({"reads": template}, slots, tuple(slots))


class TemplateTest(unittest.TestCase):
    def test_slots_commands_and_kept_text(self):
        self.assertEqual(read(r"\gcd({a}, {b}) = {g}"), "gcd(a, b) = g")
        self.assertEqual(read(r"{g} \le {a} \land {g} \mid {b}"), "g ≤ a ∧ g ∣ b")
        self.assertEqual(read(r"{N} \times {N} \to {N}"), "ℕ × ℕ → ℕ")   # arguments read as in the books
        self.assertEqual(read(r"{a} {*} {b}"), "a · b")

    def test_words_double_struck_braces_and_spaces(self):
        self.assertEqual(read(r"{g} \text{ is the gcd of }  {a}"), "g is the gcd of a")
        self.assertEqual(read(r"{a} \in \mathbb{Z}"), "a ∈ ℤ")
        self.assertEqual(read(r"\{{a}, {b}\}"), "{a, b}")

    def test_scripts_and_big_operators(self):
        self.assertEqual(read(r"p_0 \ge p_k \ge x^2"), "p₀ ≥ pₖ ≥ x²")
        self.assertEqual(read(r"\prod_{i=0}^{k} p_i"), "∏(i=0..k) pᵢ")
        self.assertEqual(read(r"\sum_{i=1}^{{a}} i"), "∑(i=1..a) i")   # a bound may hold a slot
        self.assertEqual(read(r"\prod p"), "∏ p")

    def test_problems_are_located(self):
        problems = notation.check_notation({"reads": r"\foo {x} } {a"}, GCD_SLOTS)
        self.assertEqual(problems, [
            "reads: \\foo is not a command of the notation (character 1)",
            "reads: {x} is not a slot of the MPL (N, +, *, a, b, g); write \\{ and \\} for braces (character 6)",
            "reads: this } closes nothing; write \\} for a brace (character 10)",
            "reads: this { is never closed (character 12)"])
        self.assertEqual(notation.check_notation({"reads": r"x_q"}, GCD_SLOTS),
                         ["reads: a subscript holds letters and digits that have a subscript form; q has none (character 2)"])
        self.assertEqual(notation.check_notation({"reads": r"\mathbb{W}"}, GCD_SLOTS),
                         ["reads: \\mathbb{W}: one of N, Z, Q, R, C (character 1)"])

    def test_notation_shape(self):
        self.assertEqual(notation.check_notation(GCD, GCD_SLOTS), [])
        self.assertEqual(notation.check_notation(ORDER, ["N", "+", "n", "m"]), [])
        self.assertEqual(notation.check_notation({"reads": " "}, GCD_SLOTS),
                         ["reads is missing: how the MPL reads in common notation"])
        self.assertEqual(notation.check_notation({"reads": "a", "note": "x"}, GCD_SLOTS), ["unknown key note"])
        self.assertEqual(notation.check_notation({"by": "op", "cases": {}}, GCD_SLOTS),
                         ["by names 'op', which is not a slot (N, +, *, a, b, g)",
                          "a notation by a slot needs cases: one reading per value of the slot"])
        self.assertEqual(notation.check_notation("a", GCD_SLOTS),
                         ["the notation must be an object with reads (and negated), or with by and cases"])


class ReadingTest(unittest.TestCase):
    def test_negated_reading_given_or_derived(self):
        self.assertEqual(notation.reading(GCD, GCD_SLOTS, ("N", "+", "*", "v1", "i2", "x"), negated=True), "gcd(v₁, 2) ≠ x")
        self.assertEqual(notation.reading({"reads": r"{g} \text{ divides } {a}"}, GCD_SLOTS, tuple(GCD_SLOTS), negated=True),
                         "¬(g divides a)")

    def test_cases_by_a_slot_value(self):
        slots = ["N", "+", "n", "m"]
        self.assertEqual(notation.reading(ORDER, slots, ("N", "+", "a", "b")), "a ≤ b")
        self.assertEqual(notation.reading(ORDER, slots, ("N", "*", "a", "b"), negated=True), "a ∤ b")
        self.assertIsNone(notation.reading(ORDER, slots, ("N", "op", "a", "b")))   # no case, no otherwise
        with_default = dict(ORDER, otherwise={"reads": r"{n} \preceq {m}"})
        self.assertEqual(notation.check_notation(with_default, slots), ["otherwise: reads: \\preceq is not a command of the "
                                                                        "notation (character 5)"])

    def test_reading_as_html(self):
        self.assertEqual(notation.reading(GCD, GCD_SLOTS, ("N", "+", "*", "v1", "i2", "x"), as_html=True),
                         '<span class="rf-nb">gcd(v<sub>1</sub>, 2) = x</span>')

    def test_atomic_readings(self):
        self.assertEqual(notation.reading(notation.ATOMIC_NOTATIONS["in2"], ["1", "2", "3"], ("x", "y", "s")), "s(x) = y")
        self.assertEqual(notation.reading(notation.ATOMIC_NOTATIONS["in3"], ["1", "2", "3", "4"], ("a", "b", "c", "*")),
                         "a · b = c")
        self.assertEqual(notation.reading(notation.ATOMIC_NOTATIONS["in3"], ["1", "2", "3", "4"], ("a", "b", "c", "op")),
                         "op(a, b) = c")

    def test_preview_reads_every_case(self):
        self.assertEqual(notation.preview(ORDER, ["N", "+", "n", "m"])["readings"],
                         [{"label": "case +", "reads": '<span class="rf-nb">n ≤ m</span>',
                           "negated": '<span class="rf-nb">n ≰ m</span>'},
                          {"label": "case *", "reads": '<span class="rf-nb">n ∣ m</span>',
                           "negated": '<span class="rf-nb">n ∤ m</span>'}])
        stacked = notation.preview({"reads": r"\prod_{i=0}^{{k}} {P}(i)"}, ["P", "k"])["readings"][0]["reads"]
        self.assertIn('<span class="rf-big-hi">k</span><span class="rf-big-sym">∏</span><span class="rf-big-lo">i = 0</span>',
                      stacked)   # the bounds stand over and under the sign, as in the books
        self.assertEqual(notation.preview({"reads": "{q}"}, GCD_SLOTS)["readings"], [])


def plain(html):
    """The text of a reading's HTML, tags dropped (a fence keeps its hidden bracket)."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


class DefinitionReadingTest(unittest.TestCase):
    def test_laid_out_as_the_books_lay_out_a_formula(self):
        body = "(&!(>[k](in[k,N])!(in3[g,k,a,*]))(>[d](in[d,N])(>[k](in3[d,k,a,*])!(>[p](in[p,N])!(in3[d,p,g,+])))))"
        html, uncovered = notation.definition_reading("gcd", GCD_SLOTS, parse_mpl(body), dict(notation.ATOMIC_NOTATIONS, gcd=GCD),
                                                      dict(ATOMIC_SLOTS, gcd=GCD_SLOTS))
        self.assertEqual(uncovered, [])
        self.assertTrue(html.startswith('<span class="rf-nb">gcd(a, b) = g</span> :⟺ '))
        self.assertIn("rf-conjunction", html)    # each conjunct on a line of its own, in brackets
        self.assertIn("rf-implication", html)    # the premises in a column before ⇒
        self.assertIn("∃ k ∈", plain(html))
        self.assertIn("g · k = a", plain(html))
        self.assertIn("∃ p ∈", plain(html))

    def test_unbounded_existence_and_negation(self):
        slots = ["N", "s", "y"]
        body = "!(>[x](in2[x,y,s])(in[x,N]))"   # there is x with s(x) = y and not x ∈ N
        notations = dict(notation.ATOMIC_NOTATIONS, hasPred={"reads": r"{y} \text{ has a predecessor}"})
        html, _ = notation.definition_reading("hasPred", slots, parse_mpl(body), notations, dict(ATOMIC_SLOTS, hasPred=slots))
        self.assertTrue(plain(html).startswith("y has a predecessor :⟺ ∃ x:"))
        self.assertIn("s(x) = y", plain(html))
        self.assertIn("x ∉", plain(html))

    def test_a_case_missing_for_a_value_is_reported(self):
        slots = ["N", "op", "a", "b"]
        notations = dict(notation.ATOMIC_NOTATIONS, below={"reads": r"{a} \text{ below } {b}"}, preorder=ORDER)
        all_slots = dict(ATOMIC_SLOTS, below=slots, preorder=["N", "+", "n", "m"])
        self.assertEqual(notation.definition_reading("below", slots, parse_mpl("(preorder[N,op,a,b])"), notations, all_slots),
                         (None, [("preorder", "+", "op")]))

    def test_uncovered(self):
        notations = dict(notation.ATOMIC_NOTATIONS, preorder=ORDER)
        all_slots = dict(ATOMIC_SLOTS, preorder=["N", "+", "n", "m"])
        expression = parse_mpl("(&(preorder[N,op,a,b])(&(preorder[N,+,a,b])(preorder[N,op,b,a])))")
        self.assertEqual(notation.uncovered(expression, notations, all_slots), [("preorder", "+", "op")])
        self.assertEqual(notation.uncovered(parse_mpl("(in3[a,b,c,f])"), notations, all_slots), [])   # in3 reads otherwise

    def test_heads(self):
        self.assertEqual(notation.heads(parse_mpl("(&(in[a,N])!(>[x](gcd[N,+,*,a,x,a])(=[a,x])))")), {"in", "gcd", "="})


if __name__ == "__main__":
    unittest.main()


class AtomicReadingTests(unittest.TestCase):
    def test_atomic_examples_use_common_and_negated_notation(self):
        from configurator.notation import atomic_readings
        import re
        examples = atomic_readings()
        self.assertEqual(set(examples), {"in", "=", "in2", "in3"})
        self.assertEqual([len(examples[name]) for name in ("in", "=", "in2", "in3")], [1, 1, 1, 3])
        plain = lambda value: re.sub(r"<[^>]*>", "", value)
        self.assertIn("x ∈ X", plain(examples["in"][0]["reads"]))
        self.assertIn("x ∉ X", plain(examples["in"][0]["negated"]))
        self.assertIn("a = b", plain(examples["="][0]["reads"]))
        self.assertIn("f(x) = y", plain(examples["in2"][0]["reads"]))
        for example, expected in zip(examples["in3"], ("a + b = c", "a · b = c", "g(a, b) = c")):
            self.assertIn(expected, plain(example["reads"]))
            self.assertIn("≠", plain(example["negated"]))

    def test_unreadable_atomic_example_asserts(self):
        from unittest.mock import patch
        from configurator.notation import atomic_readings
        with patch("configurator.notation.reading", return_value=None):
            with self.assertRaisesRegex(AssertionError, "atomic example has no reading"):
                atomic_readings()
