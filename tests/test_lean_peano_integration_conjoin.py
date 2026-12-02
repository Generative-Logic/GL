# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A conjunction integration row in a schema-2 (Peano) certificate.

A supplied conjecture with an AND conclusion is proved in Peano through a
`reformulation for integration and` row. The rows below are those of chapter
120 of release 16's scratch run (rows 1 to 4 verbatim; the two commuted facts
the chapter derives from Peano theorems stand here as task formulations).
Before the repair the Peano certificate gave its `integration_conjoin` step no
`reformulation_definition`, and the Lean renderer asserted on it.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

import proof_export.certificate as certificate_module
from proof_export.graph import Dependency, ProofRow, _load_chapter, parse_scoped_expression
from proof_export.lean import _render_chapter_steps
from proof_export.mpl import parse_mpl
from tests.lean_toolchain import LEAN_PROJECT, lean_environment, lean_executable

CHAPTER = "\n".join([
    "(and23[b,a,c,+,d,*])\tmain\timplication\t"
    "(>[](in3[b,a,c,+])(>[](in3[b,a,d,*])(and23[b,a,c,+,d,*])))\tmain\t"
    "(in3[b,a,d,*])\tmain\t(in3[b,a,c,+])\tmain",
    "(>[](in3[b,a,c,+])(>[](in3[b,a,d,*])(and23[b,a,c,+,d,*])))\tmain\texpansion\t"
    "(implication5087[b,a,c,+,d,*])\tmain",
    "(implication5087[b,a,c,+,d,*])\tmain\treformulation for integration and\t"
    "(&(in3[b,a,c,+])(in3[b,a,d,*]))_integration_goal\tmain",
    "(&(in3[b,a,c,+])(in3[b,a,d,*]))_integration_goal\tmain\texpansion for integration\t"
    "(and23[b,a,c,+,d,*])_integration_goal\tmain",
    "(in3[b,a,d,*])\tmain\ttask formulation",
    "(in3[b,a,c,+])\tmain\ttask formulation",
]) + "\n"

RULE = "(>[](in3[b,a,c,+])(>[](in3[b,a,d,*])(and23[b,a,c,+,d,*])))"

SIGNATURES = {
    "in3": ("element", "element", "element", "ternary_relation"),
    "and23": ("element", "element", "element", "ternary_relation", "element", "ternary_relation"),
    "implication5087": ("element", "element", "element", "ternary_relation", "element",
                        "ternary_relation"),
}


def registry():
    """The run's compiled entries of the chapter's definitions (GL_binary_Peano.json)."""
    return {
        "in3": {"arity": 4, "category": "atomic", "elements": [""],
                "signature": "(in3[u_1,u_2,u_3,u_4])"},
        "and23": {"arity": 6, "category": "and",
                  "elements": ["(in3[u_1,u_2,u_3,u_4])", "(in3[u_1,u_2,u_5,u_6])"],
                  "signature": "(and23[u_1,u_2,u_3,u_4,u_5,u_6])"},
        "implication5087": {"arity": 6, "category": "implication",
                            "elements": ["(in3[u_1,u_2,u_3,u_4])", "(in3[u_1,u_2,u_5,u_6])",
                                         "(and23[u_1,u_2,u_3,u_4,u_5,u_6])"],
                            "signature": "(implication5087[u_1,u_2,u_3,u_4,u_5,u_6])"},
    }


def conjoin_row(conclusion, dependency):
    """One `reformulation for integration and` row citing one main-scope expression."""
    return ProofRow(3, parse_scoped_expression(conclusion), "main",
                    "reformulation for integration and",
                    (Dependency(parse_scoped_expression(dependency), "main"),))


class PeanoCertificateConjoinTests(unittest.TestCase):
    """The schema-2 certificate and its Lean rendering of the AND conclusion's chapter."""

    def certificate(self, schema):
        with tempfile.TemporaryDirectory(prefix="peano_conjoin_") as directory:
            path = Path(directory) / "120_single_chapter_proof.txt"
            path.write_text(CHAPTER, encoding="utf-8")
            chapter = _load_chapter(path, 120, "single_chapter_proof")
            return certificate_module._chapter_certificate(chapter, SIGNATURES, {}, {},
                certificate_schema=schema, binary_entries=registry())

    def render(self):
        certificate = self.certificate(2)
        assumptions = {"(in3[b,a,c,+])": "premise_1", "(in3[b,a,d,*])": "premise_2"}
        lines, manifest = _render_chapter_steps(
            certificate, "and_conclusion", assumptions, {"+": "add", "*": "mul"},
            ambient_variables={"a", "b", "c", "d", "+", "*"}, binary_definitions=registry())
        return "\n".join(lines), manifest

    def test_schema2_rule_step_records_the_and_definition(self):
        steps = {step["id"]: step for step in self.certificate(2)["steps"]}
        rule_step = steps["chapter_120_line_3_rule"]
        self.assertEqual(rule_step["action"], "integration_conjoin")
        self.assertEqual(rule_step["reformulation_definition"], "and23")
        self.assertEqual(steps["chapter_120_line_3"]["action"], "integration_compact")
        self.assertNotIn("reformulation_definition", steps["chapter_120_line_3"])

    def test_schema2_and_schema3_record_the_same_definition(self):
        def conjoin(schema):
            return next(step for step in self.certificate(schema)["steps"]
                        if step["action"] == "integration_conjoin")
        self.assertEqual(conjoin(2)["reformulation_definition"],
                         conjoin(3)["reformulation_definition"])

    def test_peano_chapter_renders_every_row(self):
        proof, manifest = self.render()
        self.assertEqual(len(manifest), 6)
        self.assertTrue(all(row["status"] == "emitted" for row in manifest))
        self.assertIn("    simp only [gl_and23]\n"
                      "    exact ⟨integration_premise_1, integration_premise_2⟩", proof)
        self.assertIn("simpa only [gl_implication5087] using row_3_rule", proof)
        for shortcut in ("sorry", "admit", "axiom", "grind"):
            self.assertNotIn(shortcut, proof)

    def test_kernel_checks_the_and_conclusion(self):
        proof, _ = self.render()
        source = (
            "abbrev GLTernaryRelation (α : Type) := α → α → α → Prop\n"
            "def gl_and23 {α : Type} (u_1 u_2 u_3 : α) (u_4 : GLTernaryRelation α) (u_5 : α)"
            " (u_6 : GLTernaryRelation α) : Prop :=\n"
            "  ((u_4 u_1 u_2 u_3) ∧ (u_6 u_1 u_2 u_5))\n"
            "def gl_implication5087 {α : Type} (u_1 u_2 u_3 : α) (u_4 : GLTernaryRelation α)"
            " (u_5 : α) (u_6 : GLTernaryRelation α) : Prop :=\n"
            "  ((u_4 u_1 u_2 u_3) → ((u_6 u_1 u_2 u_5) → (gl_and23 u_1 u_2 u_3 u_4 u_5 u_6)))\n"
            "example {α : Type} (a b c d : α) (add mul : GLTernaryRelation α)"
            " (premise_1 : add b a c) (premise_2 : mul b a d) : gl_and23 b a c add d mul := by\n"
            + proof + "\n  exact row_1\n")
        with tempfile.TemporaryDirectory(prefix="peano_conjoin_") as directory:
            path = Path(directory) / "PeanoConjoin.lean"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)],
                cwd=LEAN_PROJECT, env=lean_environment(), text=True, encoding="utf-8",
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout)


class IntegrationConjoinMetadataTests(unittest.TestCase):
    """Direct tests of `_integration_conjoin_metadata`."""

    def test_and_head_of_the_rule(self):
        row = conjoin_row("(implication5087[b,a,c,+,d,*])", "(&(in3[b,a,c,+])(in3[b,a,d,*]))_integration_goal")
        self.assertEqual(certificate_module._integration_conjoin_metadata(row, parse_mpl(RULE), registry()),
                         {"reformulation_definition": "and23"})

    def test_typed_equality_through_its_subset_implications(self):
        entries = {"subsetOf": {"arity": 2, "category": "implication",
                                "elements": ["(in[x,u_1])", "(in[x,u_2])"],
                                "signature": "(subsetOf[u_1,u_2])"}}
        rule = "(>[](subsetOf[X,Y])(>[](subsetOf[Y,X])(=[X,Y])))"
        row = conjoin_row(rule, "(&(subsetOf[X,Y])(subsetOf[Y,X]))_integration_goal")
        self.assertEqual(certificate_module._integration_conjoin_metadata(row, parse_mpl(rule), entries),
                         {"reformulation_definition": "="})

    def test_head_that_is_no_compiled_and_asserts(self):
        entries = registry()
        entries["and23"] = {**entries["and23"], "category": "existence"}
        row = conjoin_row("(implication5087[b,a,c,+,d,*])", "(&(in3[b,a,c,+])(in3[b,a,d,*]))_integration_goal")
        with self.assertRaises(AssertionError):
            certificate_module._integration_conjoin_metadata(row, parse_mpl(RULE), entries)

    def test_citation_that_is_no_conjunction_asserts(self):
        row = conjoin_row("(implication5087[b,a,c,+,d,*])", "(in3[b,a,c,+])")
        with self.assertRaises(AssertionError):
            certificate_module._integration_conjoin_metadata(row, parse_mpl(RULE), registry())

    def test_other_tag_asserts(self):
        row = ProofRow(3, parse_scoped_expression(RULE), "main", "reformulation for integration >[]",
                       (Dependency(parse_scoped_expression("(&(in3[b,a,c,+])(in3[b,a,d,*]))"), "main"),))
        with self.assertRaises(AssertionError):
            certificate_module._integration_conjoin_metadata(row, parse_mpl(RULE), registry())


if __name__ == "__main__":
    unittest.main()
