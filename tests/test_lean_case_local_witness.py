# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""An OR case with equality support whose fact rests on a witness of the case.

HWD1's xor convergence (run hwd, chapter 573) has this shape: its second case
is a conjunction of equalities, and inside it the proof unpacks an existence
and builds the case's fact from the witness. The convergence carries an
equality plan, so its Lean export takes the case's fact and equalities and
must first obtain the witness. The case assumption is no existence, so the
witness comes from the row that projects it inside the case
(D-826), as for a convergence without equalities.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from proof_export.certificate import _chapter_certificate
from proof_export.graph import Chapter, Dependency, ProofRow, parse_scoped_expression
from proof_export.lean import (
    _chapter_copy_sources,
    _chapter_replacements,
    _defer_main_or_eliminations_for_witnesses,
    _render_chapter_steps,
)
from proof_export.mpl import parse_mpl, to_mpl
from proof_export.or_convergence import convergence_cases
from tests.lean_toolchain import LEAN_PROJECT, lean_environment, lean_executable

OR_FACT = "(or97[x,y,A,R])"
DEFINITIONS = {
    "or97": {"arity": 4, "category": "or", "signature": "(or97[u_1,u_2,u_3,u_4])",
             "elements": ["(ex96[u_1,u_3,u_4])", "(and95[u_1,u_2,u_3])"]},
    "ex96": {"arity": 3, "category": "existence", "signature": "(ex96[u_1,u_2,u_3])",
             "elements": ["(in[1,u_2])", "(in2[u_1,1,u_3])"]},
    "and95": {"arity": 3, "category": "and", "signature": "(and95[u_1,u_2,u_3])",
              "elements": ["(=[u_1,u_2])", "(in[u_2,u_3])"]},
}
SIGNATURES = {
    "in": ("element", "set"),
    "in2": ("element", "element", "binary_relation"),
    "or97": ("element", "element", "set", "binary_relation"),
    "ex96": ("element", "set", "binary_relation"),
    "and95": ("element", "element", "set"),
}
(_, EXISTENCE_CASE), (_, EQUALITY_CASE) = convergence_cases(parse_mpl(OR_FACT), "main", DEFINITIONS)
EXISTENCE = "!(>[w](in[w,A])!(in2[y,w,R]))"
RULE_1 = "(>[u](ex96[u,A,R])(in[u,M]))"
RULE_2 = "(>[u](in2[u,y,R])(in[y,M]))"
RULE_3 = "(>[u](in2[y,u,R])(in2[u,y,R]))"
ASSUMPTIONS = {OR_FACT: "given_or", EXISTENCE: "given_witness", RULE_1: "given_rule_1",
               RULE_2: "given_rule_2", RULE_3: "given_rule_3"}
LEAN_DEFINITIONS = (
    "def gl_ex96 {α : Type} (u : α) (A : GLSet α) (R : GLBinaryRelation α) : Prop :=\n"
    "  ¬ ∀ (V : α), A V → ¬ R u V\n"
    "def gl_and95 {α : Type} (u v : α) (A : GLSet α) : Prop := u = v ∧ A v\n"
    "def gl_or97 {α : Type} (x y : α) (A : GLSet α) (R : GLBinaryRelation α) : Prop :=\n"
    "  gl_ex96 x A R ∨ gl_and95 x y A\n"
)


def proof_row(line, conclusion, namespace, tag, *dependencies):
    """
    @brief Build one GL proof row of the fixture chapter.
    @param line Source line of the row.
    @param conclusion Scoped MPL text of the row.
    @param namespace Namespace the row lives in.
    @param tag GL proof tag.
    @param dependencies Pairs of cited scoped MPL text and its namespace.
    @return The proof row.
    """
    return ProofRow(line, parse_scoped_expression(conclusion), namespace, tag,
                    tuple(Dependency(parse_scoped_expression(text), scope)
                          for text, scope in dependencies))


# Line 1 comes first and a row's dependencies sit on later lines, as in a GL
# chapter file. The second case projects the witness w from an existence
# (lines 9 and 10); line 7 names w, so it is guarded by w, and the case's fact
# (in[y,M]) on line 5 inherits that guard. With the case's equality x = y it
# supports the convergence's fact (in[x,M]).
ROWS = (
    proof_row(1, "(in[x,M])", "main", "or convergence", (OR_FACT, "main"), ("(in[x,M])", EXISTENCE_CASE),
              ("(in[y,M])", EQUALITY_CASE), ("(=[x,y])", EQUALITY_CASE)),
    proof_row(2, "(in[x,M])", EXISTENCE_CASE, "implication", (RULE_1, "main"), ("(ex96[x,A,R])", EXISTENCE_CASE)),
    proof_row(3, RULE_1, "main", "task formulation"),
    proof_row(4, "(ex96[x,A,R])", EXISTENCE_CASE, "or disintegration", (OR_FACT, "main")),
    proof_row(5, "(in[y,M])", EQUALITY_CASE, "implication", (RULE_2, "main"), ("(in2[w,y,R])", EQUALITY_CASE)),
    proof_row(6, RULE_2, "main", "task formulation"),
    proof_row(7, "(in2[w,y,R])", EQUALITY_CASE, "implication", (RULE_3, "main"), ("(in2[y,w,R])", EQUALITY_CASE)),
    proof_row(8, RULE_3, "main", "task formulation"),
    proof_row(9, "(in2[y,w,R])", EQUALITY_CASE, "disintegration", (EXISTENCE, EQUALITY_CASE)),
    proof_row(10, EXISTENCE, EQUALITY_CASE, "zoom in", (EXISTENCE, "main")),
    proof_row(11, EXISTENCE, "main", "task formulation"),
    proof_row(12, "(=[x,y])", EQUALITY_CASE, "disintegration", ("(&(=[x,y])(in[y,A]))", EQUALITY_CASE)),
    proof_row(13, "(&(=[x,y])(in[y,A]))", EQUALITY_CASE, "expansion", ("(and95[x,y,A])", EQUALITY_CASE)),
    proof_row(14, "(and95[x,y,A])", EQUALITY_CASE, "or disintegration", (OR_FACT, "main")),
    proof_row(15, OR_FACT, "main", "task formulation"),
)


def certify():
    """
    @brief Certify the fixture chapter.
    @return The chapter's neutral certificate.
    """
    with tempfile.TemporaryDirectory(prefix="case_local_witness_") as directory:
        path = Path(directory) / "1_single_chapter_proof.txt"
        path.write_text("\n".join("\t".join([to_mpl(row.conclusion.expression), row.namespace, row.tag])
                                  for row in ROWS), encoding="utf-8")
        return _chapter_certificate(Chapter(path, 1, "single_chapter_proof", ROWS), SIGNATURES,
                                    {}, {}, certificate_schema=3, binary_entries=DEFINITIONS)


def render(certificate):
    """
    @brief Render the certified fixture chapter as Lean facts.
    @param certificate The chapter's neutral certificate.
    @return The rendered lines, joined, and the manifest dispositions.
    """
    lines, manifest = _render_chapter_steps(certificate, "case_local_witness", ASSUMPTIONS,
                                            _chapter_replacements(certificate),
                                            ambient_variables={"x", "y", "A", "M", "R"},
                                            binary_definitions=DEFINITIONS,
                                            copy_sources=_chapter_copy_sources(certificate))
    return "\n".join(lines), manifest


class CaseLocalWitnessTests(unittest.TestCase):
    def test_the_convergence_carries_an_equality_plan(self):
        convergence = [step for step in certify()["steps"] if step["action"] == "or_eliminate"]
        self.assertEqual(len(convergence), 1)
        self.assertEqual(convergence[0]["or_equality_plan"],
                         [{"source": 0, "equalities": [], "retired": False},
                          {"source": 1, "equalities": [2], "retired": False}])

    def test_the_witness_comes_from_the_row_that_projects_it(self):
        rendered, manifest = render(certify())
        self.assertEqual(len(manifest), len(ROWS))
        case = rendered[rendered.index("    · have branch_compact := or_branch_2"):]
        self.assertIn("    · have branch_compact := or_branch_2\n"
                      "      obtain ⟨w, witness_guard_1⟩ := row_9 branch_compact\n"
                      "      have case_support_0 := row_5 branch_compact w witness_guard_1\n", case)
        self.assertNotIn("existsAndOfNotForallImpNot branch_compact", case)

    def test_kernel_accepts_the_chapter(self):
        rendered, _ = render(certify())
        support = (Path(__file__).resolve().parents[1] / "lean_export/GLExport/ProofSupport.lean"
                   ).read_text(encoding="utf-8")
        source = (support + "\nopen GLExport\n" + LEAN_DEFINITIONS
                  + "example {α : Type} (x y : α) (A M : GLSet α) (R : GLBinaryRelation α)\n"
                  + "    (given_or : gl_or97 x y A R) (given_witness : ¬ ∀ (w : α), A w → ¬ R y w)\n"
                  + "    (given_rule_1 : ∀ (u : α), gl_ex96 u A R → M u)\n"
                  + "    (given_rule_2 : ∀ (u : α), R u y → M y)\n"
                  + "    (given_rule_3 : ∀ (u : α), R y u → R u y) : True := by\n"
                  + "  classical\n" + rendered + "\n  trivial\n")
        with tempfile.TemporaryDirectory(prefix="case_local_witness_lean_") as directory:
            path = Path(directory) / "CaseLocalWitness.lean"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)], cwd=LEAN_PROJECT, env=lean_environment(),
                                    text=True, encoding="utf-8", stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + rendered)


class DualCaseWitnessTests(unittest.TestCase):
    """Two case witnesses extracted from one existence OR branch must keep distinct bundles."""

    RULE_STEP1 = "(>[u](in[u,A])(in[u,B]))"
    RULE_STEP2 = "(>[u](in2[x,u,R])(in[u,C]))"
    RULE_PAIR = "(>[u](in[u,B])(>[v](in[v,C])(in[x,M])))"
    ALT_IMPLICATION = "(>[](and95[x,y,A])(in[x,M]))"

    ROWS = (
        proof_row(1, "(in[x,M])", "main", "or convergence", (OR_FACT, "main"), ("(in[x,M])", EXISTENCE_CASE),
                  ("(in[x,M])", EQUALITY_CASE)),
        proof_row(2, "(in[x,M])", EXISTENCE_CASE, "implication", (RULE_PAIR, "main"),
                  ("(in[v,B])", EXISTENCE_CASE), ("(in[z,C])", EXISTENCE_CASE)),
        proof_row(3, RULE_PAIR, "main", "task formulation"),
        proof_row(4, "(in[v,B])", EXISTENCE_CASE, "implication", (RULE_STEP1, "main"),
                  ("(in[v,A])", EXISTENCE_CASE)),
        proof_row(5, RULE_STEP1, "main", "task formulation"),
        proof_row(6, "(in[v,A])", EXISTENCE_CASE, "disintegration",
                  ("!(>[v](in[v,A])!(in2[x,v,R]))", EXISTENCE_CASE)),
        proof_row(7, "!(>[v](in[v,A])!(in2[x,v,R]))", EXISTENCE_CASE, "expansion",
                  ("(ex96[x,A,R])", EXISTENCE_CASE)),
        proof_row(8, "(in[z,C])", EXISTENCE_CASE, "implication", (RULE_STEP2, "main"),
                  ("(in2[x,z,R])", EXISTENCE_CASE)),
        proof_row(9, RULE_STEP2, "main", "task formulation"),
        proof_row(10, "(in2[x,z,R])", EXISTENCE_CASE, "disintegration",
                  ("!(>[z](in[z,A])!(in2[x,z,R]))", EXISTENCE_CASE)),
        proof_row(11, "!(>[z](in[z,A])!(in2[x,z,R]))", EXISTENCE_CASE, "expansion",
                  ("(ex96[x,A,R])", EXISTENCE_CASE)),
        proof_row(12, "(ex96[x,A,R])", EXISTENCE_CASE, "or disintegration", (OR_FACT, "main")),
        proof_row(13, "(in[x,M])", EQUALITY_CASE, "implication", (ALT_IMPLICATION, "main"),
                  ("(and95[x,y,A])", EQUALITY_CASE)),
        proof_row(14, ALT_IMPLICATION, "main", "task formulation"),
        proof_row(15, "(and95[x,y,A])", EQUALITY_CASE, "or disintegration", (OR_FACT, "main")),
        proof_row(16, OR_FACT, "main", "task formulation"),
    )

    @classmethod
    def _certify(cls):
        """
        @brief Certify the dual-case-witness fixture chapter.
        @return The chapter's neutral certificate.
        """
        with tempfile.TemporaryDirectory(prefix="dual_case_witness_") as directory:
            path = Path(directory) / "1_single_chapter_proof.txt"
            path.write_text("\n".join("\t".join([to_mpl(row.conclusion.expression), row.namespace, row.tag])
                                      for row in cls.ROWS), encoding="utf-8")
            return _chapter_certificate(Chapter(path, 1, "single_chapter_proof", cls.ROWS), SIGNATURES,
                                        {}, {}, certificate_schema=3, binary_entries=DEFINITIONS)

    @classmethod
    def _render(cls, certificate):
        """
        @brief Render the certified dual-case-witness chapter as Lean facts.
        @param certificate The chapter's neutral certificate.
        @return The rendered lines joined, and the manifest dispositions.
        """
        assumptions = {
            OR_FACT: "given_or",
            cls.RULE_STEP1: "given_step1",
            cls.RULE_STEP2: "given_step2",
            cls.RULE_PAIR: "given_pair",
            cls.ALT_IMPLICATION: "given_alt",
        }
        lines, manifest = _render_chapter_steps(certificate, "dual_case_witness", assumptions,
                                                _chapter_replacements(certificate),
                                                ambient_variables={"x", "y", "A", "B", "C", "M", "R"},
                                                binary_definitions=DEFINITIONS,
                                                copy_sources=_chapter_copy_sources(certificate))
        return "\n".join(lines), manifest

    def test_dual_case_witnesses_keep_distinct_bundles(self):
        rendered, manifest = self._render(self._certify())
        self.assertEqual(len(manifest), len(self.ROWS))
        branch = rendered[rendered.index("    · have branch_compact := or_branch_1"):rendered.index("    · have branch_compact := or_branch_2")]
        self.assertIn("or_witness_bundle_1⟩ := existsAndOfNotForallImpNot branch_compact", branch)
        self.assertIn("or_witness_bundle_1_2⟩ := existsAndOfNotForallImpNot branch_compact", branch)
        self.assertIn("exact row_2 branch_compact v or_witness_bundle_1.1 z or_witness_bundle_1_2.2", branch)

    def test_kernel_accepts_dual_case_witness_chapter(self):
        rendered, _ = self._render(self._certify())
        support = (Path(__file__).resolve().parents[1] / "lean_export/GLExport/ProofSupport.lean"
                   ).read_text(encoding="utf-8")
        source = (support + "\nopen GLExport\n" + LEAN_DEFINITIONS
                  + "example {α : Type} (x y : α) (A B C M : GLSet α) (R : GLBinaryRelation α)\n"
                  + "    (given_or : gl_or97 x y A R)\n"
                  + "    (given_step1 : ∀ (u : α), A u → B u)\n"
                  + "    (given_step2 : ∀ (u : α), R x u → C u)\n"
                  + "    (given_pair : ∀ (u : α), B u → ∀ (v : α), C v → M x)\n"
                  + "    (given_alt : gl_and95 x y A → M x) : True := by\n"
                  + "  classical\n" + rendered + "\n  trivial\n")
        with tempfile.TemporaryDirectory(prefix="dual_case_witness_lean_") as directory:
            path = Path(directory) / "DualCaseWitness.lean"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)], cwd=LEAN_PROJECT, env=lean_environment(),
                                    text=True, encoding="utf-8", stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + rendered)


class SingleNonCaseWitnessInExistenceBranchTests(unittest.TestCase):
    """An existence OR branch whose sole witness comes from another existence must project it."""

    RULE_FROM_OTHER_EXISTENCE = "(>[u](in2[u,y,R])(in[x,M]))"
    RULE_FLIP = "(>[u](in2[y,u,R])(in2[u,y,R]))"
    ALT_IMPLICATION = "(>[](and95[x,y,A])(in[x,M]))"

    ROWS = (
        proof_row(1, "(in[x,M])", "main", "or convergence", (OR_FACT, "main"), ("(in[x,M])", EXISTENCE_CASE),
                  ("(in[x,M])", EQUALITY_CASE)),
        proof_row(2, "(in[x,M])", EXISTENCE_CASE, "implication", (RULE_FROM_OTHER_EXISTENCE, "main"),
                  ("(in2[w,y,R])", EXISTENCE_CASE)),
        proof_row(3, RULE_FROM_OTHER_EXISTENCE, "main", "task formulation"),
        proof_row(4, "(in2[w,y,R])", EXISTENCE_CASE, "implication", (RULE_FLIP, "main"),
                  ("(in2[y,w,R])", EXISTENCE_CASE)),
        proof_row(5, RULE_FLIP, "main", "task formulation"),
        proof_row(6, "(in2[y,w,R])", EXISTENCE_CASE, "disintegration", (EXISTENCE, EXISTENCE_CASE)),
        proof_row(7, EXISTENCE, EXISTENCE_CASE, "zoom in", (EXISTENCE, "main")),
        proof_row(8, EXISTENCE, "main", "task formulation"),
        proof_row(9, "(ex96[x,A,R])", EXISTENCE_CASE, "or disintegration", (OR_FACT, "main")),
        proof_row(10, "(in[x,M])", EQUALITY_CASE, "implication", (ALT_IMPLICATION, "main"),
                  ("(and95[x,y,A])", EQUALITY_CASE)),
        proof_row(11, ALT_IMPLICATION, "main", "task formulation"),
        proof_row(12, "(and95[x,y,A])", EQUALITY_CASE, "or disintegration", (OR_FACT, "main")),
        proof_row(13, OR_FACT, "main", "task formulation"),
    )

    @classmethod
    def _certify(cls):
        """
        @brief Certify the existence-branch non-case-witness fixture chapter.
        @return The chapter's neutral certificate.
        """
        with tempfile.TemporaryDirectory(prefix="non_case_witness_") as directory:
            path = Path(directory) / "1_single_chapter_proof.txt"
            path.write_text("\n".join("\t".join([to_mpl(row.conclusion.expression), row.namespace, row.tag])
                                      for row in cls.ROWS), encoding="utf-8")
            return _chapter_certificate(Chapter(path, 1, "single_chapter_proof", cls.ROWS), SIGNATURES,
                                        {}, {}, certificate_schema=3, binary_entries=DEFINITIONS)

    @classmethod
    def _render(cls, certificate):
        """
        @brief Render the certified existence-branch non-case-witness chapter as Lean facts.
        @param certificate The chapter's neutral certificate.
        @return The rendered lines joined, and the manifest dispositions.
        """
        assumptions = {
            OR_FACT: "given_or",
            EXISTENCE: "given_witness",
            cls.RULE_FROM_OTHER_EXISTENCE: "given_other_rule",
            cls.RULE_FLIP: "given_flip",
            cls.ALT_IMPLICATION: "given_alt",
        }
        lines, manifest = _render_chapter_steps(certificate, "non_case_witness", assumptions,
                                                _chapter_replacements(certificate),
                                                ambient_variables={"x", "y", "A", "M", "R"},
                                                binary_definitions=DEFINITIONS,
                                                copy_sources=_chapter_copy_sources(certificate))
        return "\n".join(lines), manifest

    def test_single_non_case_witness_projects_establishing_row(self):
        rendered, manifest = self._render(self._certify())
        self.assertEqual(len(manifest), len(self.ROWS))
        branch = rendered[rendered.index("    · have branch_compact := or_branch_1"):rendered.index("    · have branch_compact := or_branch_2")]
        self.assertIn("obtain ⟨w, witness_guard_1⟩ := row_6 branch_compact", branch)
        self.assertIn("exact row_2 branch_compact w witness_guard_1", branch)
        self.assertNotIn("existsAndOfNotForallImpNot branch_compact", branch)

    def test_kernel_accepts_single_non_case_witness_chapter(self):
        rendered, _ = self._render(self._certify())
        support = (Path(__file__).resolve().parents[1] / "lean_export/GLExport/ProofSupport.lean"
                   ).read_text(encoding="utf-8")
        source = (support + "\nopen GLExport\n" + LEAN_DEFINITIONS
                  + "example {α : Type} (x y : α) (A M : GLSet α) (R : GLBinaryRelation α)\n"
                  + "    (given_or : gl_or97 x y A R) (given_witness : ¬ ∀ (w : α), A w → ¬ R y w)\n"
                  + "    (given_other_rule : ∀ (u : α), R u y → M x)\n"
                  + "    (given_flip : ∀ (u : α), R y u → R u y)\n"
                  + "    (given_alt : gl_and95 x y A → M x) : True := by\n"
                  + "  classical\n" + rendered + "\n  trivial\n")
        with tempfile.TemporaryDirectory(prefix="non_case_witness_lean_") as directory:
            path = Path(directory) / "NonCaseWitness.lean"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)], cwd=LEAN_PROJECT, env=lean_environment(),
                                    text=True, encoding="utf-8", stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + rendered)

    def test_defer_main_or_elimination_until_main_witness_and_guards_early_use(self) -> None:
        """Direct test for `_defer_main_or_eliminations_for_witnesses` (positive + negative)."""
        existence_mpl = "!(>[m](in[m,A])!(in2[x,m,R]))"
        or_step = {
            "id": "chapter_1_line_10",
            "namespace": "main",
            "action": "or_eliminate",
            "conclusion": {"mpl": "(in[m,A])"},
            "dependencies": [{"step": "chapter_1_line_20"}],
        }
        expand_step = {
            "id": "chapter_1_line_5",
            "namespace": "main",
            "action": "definition_expand",
            "conclusion": {"mpl": existence_mpl},
            "dependencies": [],
        }
        project_step = {
            "id": "chapter_1_line_4",
            "namespace": "main",
            "action": "compound_project",
            "conclusion": {"mpl": "(in2[x,m,R])"},
            "dependencies": [{"step": "chapter_1_line_5", "expression": {"mpl": existence_mpl}}],
        }
        consumer_step = {
            "id": "chapter_1_line_1",
            "namespace": "main",
            "action": "implication",
            "conclusion": {"mpl": "(in[x,A])"},
            "dependencies": [{"step": "chapter_1_line_10"}],
        }
        sources = {"chapter_1_line_5": [parse_mpl("(in2[x,m,R])")]}
        reordered = _defer_main_or_eliminations_for_witnesses(
            [or_step, expand_step, project_step, consumer_step], sources, {"A", "R", "x"}
        )
        self.assertEqual(
            [step["id"] for step in reordered],
            ["chapter_1_line_5", "chapter_1_line_4", "chapter_1_line_10", "chapter_1_line_1"],
        )
        with self.assertRaises(AssertionError):
            _defer_main_or_eliminations_for_witnesses(
                [or_step, consumer_step, expand_step, project_step], sources, {"A", "R", "x"}
            )
        copy_or_step = {
            **or_step,
            "conclusion": {"mpl": "(in[m_copy,A])"},
        }
        reordered_copy = _defer_main_or_eliminations_for_witnesses(
            [copy_or_step, expand_step, project_step, consumer_step],
            sources,
            {"A", "R", "x"},
            copy_sources={"m_copy": "m"},
        )
        self.assertEqual(
            [step["id"] for step in reordered_copy],
            ["chapter_1_line_5", "chapter_1_line_4", "chapter_1_line_10", "chapter_1_line_1"],
        )


if __name__ == "__main__":
    unittest.main()
