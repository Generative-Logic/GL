# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A notation's superscript may be the argument of one slot: `{a}^{{n}} = {p}` reads aⁿ = p.

Before this, a superscript held only literal letters and digits with Unicode
superscript forms, so a power with a variable exponent could not be written
in the MPL editor's Notation box (Compile reported "a {…} holds a slot name or
words, no braces").
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

import notation_template  # noqa: E402
import visu_helpers as vh  # noqa: E402
from configurator import notation  # noqa: E402

POWER = {"reads": r"{a}^{{n}} = {p}", "negated": r"{a}^{{n}} \ne {p}"}
SLOTS = ["N", "i0", "s", "+", "*", "i1", "a", "n", "p"]


class SlotScriptTest(unittest.TestCase):
    def test_a_slot_superscript_parses(self):
        nodes, problems = notation_template.parse(POWER["reads"], SLOTS)
        self.assertEqual(problems, [])
        self.assertIn(notation_template.SlotScript("n", True), nodes)
        self.assertEqual(notation.check_notation(POWER, SLOTS), [])

    def test_a_braced_superscript_holds_exactly_one_slot(self):
        for template in (r"{a}^{{n} + 1} = {p}", r"{a}^{{q}} = {p}"):
            _nodes, problems = notation_template.parse(template, SLOTS)
            self.assertTrue(any("holds one slot" in problem for problem in problems), (template, problems))

    def test_literal_superscripts_are_unchanged(self):
        nodes, problems = notation_template.parse(r"{a}^{2} = {p}", SLOTS)
        self.assertEqual(problems, [])
        self.assertIn(notation_template.Script("2", True), nodes)

    def test_power_reads_in_text_and_html(self):
        arguments = ["N", "i0", "s", "+", "*", "i1", "a", "n", "p"]
        self.assertEqual(notation.reading(POWER, SLOTS, arguments), "aⁿ = p")
        self.assertEqual(notation.reading(POWER, SLOTS, arguments, negated=True), "aⁿ ≠ p")
        self.assertIn("a<sup>n</sup> = p", notation.reading(POWER, SLOTS, arguments, as_html=True))

    def test_an_exponent_without_superscript_form_falls_back_to_a_caret(self):
        self.assertEqual(notation.reading(POWER, SLOTS, ["N", "i0", "s", "+", "*", "i1", "a", "m", "p"]), "a^m = p")
        self.assertEqual(notation.reading(POWER, SLOTS, ["N", "i0", "s", "+", "*", "i1", "i2", "v1", "q"]),
                         "2^v₁ = q")

    def test_compound_bases_and_exponents_get_parentheses(self):
        form = vh.ReadableForm({}, {}, vh.reading_notations(
            [(name, list(notation_template.ATOMIC_SLOTS[name]), reading)
             for name, reading in notation_template.ATOMIC_NOTATIONS.items()] + [("power", SLOTS, POWER)]))
        sum_base = "(>[x,y,a](in3[x,y,a,+])(>[n,p](power[N,i0,s,+,*,i1,a,n,p])(=[p,p])))"
        self.assertIn("(x + y)ⁿ = p", form.formula(sum_base, False))
        successor = "(>[a,n,m](in2[n,m,s])(>[p](power[N,i0,s,+,*,i1,a,m,p])(=[p,p])))"
        self.assertIn("a^(s(n)) = p", form.formula(successor, False))
        self.assertIn("a<sup>s(n)</sup> = p", form.theorem(successor))


if __name__ == "__main__":
    unittest.main()
