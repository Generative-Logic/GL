# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Scoped rows that cite a guarded projection before the projection of its guard witness.

A case branch mints w from a replayed main existence and v from a rule's
existence built on w, so v's projection is guarded by w. Two rows inside the
branch cite v's projections before w's: an implication application and an
equality substitution, both with no witness guard of their own. The scope
entry obtains w first and v second, and each row applies the projected
bundles through exactly those guard names.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from proof_export.lean import _render_chapter_steps
from tests.lean_toolchain import LEAN_PROJECT, lean_environment, lean_executable


DEFINITIONS = {
    "or99": {"arity": 3, "category": "or", "elements": ["(=[u_1,u_2])", "(=[u_1,u_3])"]},
    "ex1": {"arity": 2, "category": "existence", "elements": ["(in[1,u_1])", "(=[1,u_2])"]},
}
SOURCE = "(or99[x,y,z])"
CASE = "(=[x,y])"
REFUTATION = "!(=[x,z])"
EXISTENCE = "(ex1[N,x])"
FIRST_RULE = "(>[w](=[w,x])(ex1[N,w]))"
JOIN = "(>[v,w](=[v,w])(>[](=[w,x])(in[x,N])))"
RESULT = "(in[x,N])"
CHILD = "main_boundary_ordis_" + SOURCE + "_(" + CASE + ")"


def fixture(converged: str):
    """
    @brief Build a case branch whose two rows cite v's projections before w's.
    @details
    The branch projects w from the inherited existence, builds v's existence
    on w and projects v (guarded by w). An implication row applies the main
    rule `v = w, w = x ⇒ x ∈ N` to v's projection and then w's; an equality
    row turns v's membership into x's by v = w and w = x, citing v's
    projections first. The case converges on one of the two rows.
    @param converged Which row the case branch converges on: "implication" or
    "equality".
    @return The neutral certificate chapter and its main assumption names.
    """

    context = {"namespace": CHILD, "parent_namespace": "main", "scope_kind": "or_branch",
               "compact": {"mpl": SOURCE}, "template": {"mpl": "(>[]" + CASE + CASE + ")"}}
    steps = []

    def row(expression, action, namespace, dependencies, **metadata):
        step = {"id": f"chapter_1_line_{len(steps) + 1}", "source_line": len(steps) + 1,
                "source_tag": action, "action": action, "namespace": namespace,
                "conclusion": {"mpl": expression}, "dependencies": dependencies, **metadata}
        steps.append(step)
        return {"step": step["id"], "namespace": namespace, "expression": step["conclusion"],
                "source_kind": "local_step"}

    or_source = row(SOURCE, "assume", "main", [])
    refuted = row(REFUTATION, "assume", "main", [])
    given_existence = row(EXISTENCE, "assume", "main", [])
    rule_1 = row(FIRST_RULE, "assume", "main", [])
    join = row(JOIN, "assume", "main", [])
    local_existence = row(EXISTENCE, "scope_inherit", CHILD, [given_existence])
    first_body = row("!(>[w](in[w,N])!(=[w,x]))", "definition_expand", CHILD, [local_existence])
    w_link = row("(=[w,x])", "compound_project", CHILD, [first_body])
    built = row("(ex1[N,w])", "implication_apply", CHILD, [rule_1, w_link])
    second_body = row("!(>[v](in[v,N])!(=[v,w]))", "definition_expand", CHILD, [built])
    v_member = row("(in[v,N])", "compound_project", CHILD, [second_body])
    v_link = row("(=[v,w])", "compound_project", CHILD, [second_body])
    applied = row(RESULT, "implication_apply", CHILD, [join, v_link, w_link])
    substituted = row(RESULT, "equality_substitute", CHILD, [v_member, v_link, w_link])
    branch = applied if converged == "implication" else substituted
    row(RESULT, "or_eliminate", "main", [or_source, branch, refuted], or_definition_head="or99")
    chapter = {"steps": steps, "scope_contexts": [context],
               "variable_types": {"N": "set", "x": "element", "y": "element", "z": "element",
                                  "w": "element", "v": "element"}}
    assumptions = {SOURCE: "given_or", REFUTATION: "given_refutation", EXISTENCE: "given_witness",
                   FIRST_RULE: "given_rule_1", JOIN: "given_join"}
    return chapter, assumptions


def render(converged: str) -> str:
    """
    @brief Render the fixture chapter as Lean facts.
    @param converged Which row the case branch converges on.
    @return The rendered lines, joined.
    """

    chapter, assumptions = fixture(converged)
    lines, _ = _render_chapter_steps(chapter, "projection_order", assumptions, {},
                                     ambient_variables={"x", "y", "z"}, binary_definitions=DEFINITIONS)
    return "\n".join(lines)


def row_proof(rendered: str, row: str) -> list[str]:
    """
    @brief The tactic lines of one rendered row, from its `have` line to the next one.
    @param rendered The rendered chapter.
    @param row The row name, for example "row_13".
    @return The row's lines after its `have` line.
    """

    lines = rendered.split("\n")
    start = next(index for index, line in enumerate(lines) if line.startswith(f"  have {row} :"))
    end = next((index for index in range(start + 1, len(lines)) if lines[index].startswith("  have ")), len(lines))
    return lines[start + 1:end]


class ProjectionOrderRowTests(unittest.TestCase):
    def test_implication_row_applies_each_bundle_through_the_guard_the_entry_obtained(self):
        proof = row_proof(render("implication"), "row_13")
        obtains = [line for line in proof if "obtain" in line]
        self.assertEqual(len(obtains), 2)
        self.assertIn("obtain ⟨w, witness_guard_1⟩ := row_8", obtains[0])
        self.assertIn("obtain ⟨v, witness_guard_2⟩ := row_12", obtains[1])
        self.assertTrue(obtains[1].endswith(" w witness_guard_1"), obtains[1])
        self.assertEqual([line.strip() for line in proof if line.strip().startswith("exact ")],
                         ["exact witness_guard_2.2", "exact witness_guard_1"])

    def test_equality_row_applies_each_bundle_through_the_guard_the_entry_obtained(self):
        proof = row_proof(render("equality"), "row_14")
        obtains = [line for line in proof if "obtain" in line]
        self.assertEqual(len(obtains), 2)
        self.assertIn("obtain ⟨w, witness_guard_1⟩ := row_8", obtains[0])
        self.assertIn("obtain ⟨v, witness_guard_2⟩ := row_11", obtains[1])
        terms = [line.strip() for line in proof if line.strip().startswith("have equality_")]
        self.assertEqual(terms[0], "have equality_source := witness_guard_2.1")
        self.assertEqual(terms[1:], ["have equality_step_1 := witness_guard_2.2",
                                     "have equality_step_2 := witness_guard_1"])

    def test_kernel_accepts_both_rows(self):
        support = (LEAN_PROJECT / "GLExport" / "ProofSupport.lean").read_text(encoding="utf-8")
        source = (support + "\nopen GLExport\n"
                  "def gl_or99 {α : Type} (x y z : α) : Prop := x = y ∨ x = z\n"
                  "def gl_ex1 {α : Type} (N : α → Prop) (x : α) : Prop := ¬ (∀ w, N w → ¬ (w = x))\n")
        for converged, final in (("implication", "row_15"), ("equality", "row_15")):
            source += ("example {α : Type} (N : α → Prop) (x y z : α)\n"
                       " (given_or : gl_or99 x y z) (given_refutation : ¬ (x = z))\n"
                       " (given_witness : gl_ex1 N x)\n"
                       " (given_rule_1 : ∀ (w : α), w = x → gl_ex1 N w)\n"
                       " (given_join : ∀ (v w : α), v = w → w = x → N x) : N x := by\n"
                       + render(converged) + f"\n  exact {final}\n")
        with tempfile.TemporaryDirectory(prefix="projection_order_") as directory:
            path = Path(directory) / "ProjectionOrder.lean"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)], cwd=LEAN_PROJECT, env=lean_environment(),
                                    text=True, encoding="utf-8", stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + source)


if __name__ == "__main__":
    unittest.main()
