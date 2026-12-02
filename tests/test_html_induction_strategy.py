"""Induction introductions describe the recorded strategy; chapter totals appear once."""
import unittest
from unittest.mock import patch
from proof_reader_html import induction_strategy_html
from generate_full_proof_graph import _compute_chapter_stats


class InductionStrategyTests(unittest.TestCase):
    def test_weak_uses_the_actual_variables_predecessor(self):
        text = induction_strategy_html("induction", "n", 247)
        self.assertIn("Weak induction on", text)
        self.assertIn("s(rec) = n", text)
        self.assertIn("rec = n − 1", text)
        self.assertIn("claim at rec", text)
        self.assertNotIn("every smaller", text)
        for part, title in enumerate(("Typing proof", "Zero case", "Induction step")):
            self.assertIn(f'href="#sub{part}"', text)
            self.assertIn(f"247.{part + 1} {title}", text)
        self.assertIn("n ∈ ℕ", text)
        self.assertIn("n = 0", text)
        self.assertIn("premises cannot hold", text)

    def test_strong_explains_all_smaller_instances_and_varying_parameters(self):
        text = induction_strategy_html("strong induction", "m", 242)
        self.assertIn("Strong induction on", text)
        self.assertIn('data-induction-variable="m"', text)
        self.assertIn("s(rec) = m", text)
        self.assertIn("rec = m − 1", text)
        self.assertIn("every smaller natural number", text)
        self.assertIn("other theorem variables may take the values", text)
        self.assertIn("number structure stays fixed", text)

    def test_invalid_induction_metadata_asserts(self):
        with self.assertRaisesRegex(AssertionError, "unknown induction method"):
            induction_strategy_html("single chapter proof", "n", 1)
        with self.assertRaisesRegex(AssertionError, "missing induction variable"):
            induction_strategy_html("induction", "", 1)
        with self.assertRaises(AssertionError):
            induction_strategy_html("induction", "n", -1)

    def test_reader_footer_omits_total_but_legacy_footer_keeps_it(self):
        rows = [["(p[a])", "main", "implication"], ["(q[a])", "main", "theorem"]]
        with patch("generate_full_proof_graph.read_stack", return_value=rows):
            self.assertEqual(_compute_chapter_stats("one"), "2 steps, 2 reasoning rules, 1 theorem cited")
            self.assertEqual(_compute_chapter_stats("one", include_steps=False), "2 reasoning rules, 1 theorem cited")
