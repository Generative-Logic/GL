# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""An existence OR case whose only witness comes from another existence.

ENT2's strong induction of row O3's even variant (theorem "FTA source 608",
chapter 784 `check_induction_condition`) has this shape: the OR fact is "b is
even or odd" and its first case is the existence "b is even". Inside that case
the proof never opens the case assumption's own existence: the strong
hypothesis, fired on the case assumption, gives another existence (the
exponent y of b), which is expanded and taken apart; a rule on y gives a
second existence (the successor x of y), taken apart as well, and the case's
conclusion is built from x. The case's fact is quantified over y alone, the
case's only witness. The Lean export must obtain y from the row that
establishes it, not from the case assumption, whose bundle does not hold y's
facts. The second case is the contrast: the same chain starts from the case
assumption's own witness, which is obtained from the case.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from proof_export.certificate import _chapter_certificate
from proof_export.graph import Chapter, Dependency, ProofRow, parse_scoped_expression
from proof_export.lean import _chapter_copy_sources, _chapter_replacements, _render_chapter_steps
from proof_export.mpl import parse_mpl, to_mpl
from proof_export.or_convergence import convergence_cases
from tests.lean_toolchain import LEAN_PROJECT, lean_environment, lean_executable

OR_FACT = "(or97[x,A,R,T])"
EXISTENCE_ELEMENTS = ["(in[1,u_2])", "(in2[u_1,1,u_3])"]
DEFINITIONS = {
    "or97": {"arity": 4, "category": "or", "signature": "(or97[u_1,u_2,u_3,u_4])",
             "elements": ["(ex96[u_1,u_2,u_3])", "(ex96[u_1,u_2,u_4])"]},
    "ex96": {"arity": 3, "category": "existence", "signature": "(ex96[u_1,u_2,u_3])",
             "elements": EXISTENCE_ELEMENTS},
    "ex95": {"arity": 3, "category": "existence", "signature": "(ex95[u_1,u_2,u_3])",
             "elements": EXISTENCE_ELEMENTS},
    "ex94": {"arity": 3, "category": "existence", "signature": "(ex94[u_1,u_2,u_3])",
             "elements": EXISTENCE_ELEMENTS},
}
SIGNATURES = {
    "in": ("element", "set"),
    "in2": ("element", "element", "binary_relation"),
    "or97": ("element", "set", "binary_relation", "binary_relation"),
    "ex96": ("element", "set", "binary_relation"),
    "ex95": ("element", "set", "binary_relation"),
    "ex94": ("element", "set", "binary_relation"),
}
(_, OTHER_WITNESS_CASE), (_, OWN_WITNESS_CASE) = convergence_cases(parse_mpl(OR_FACT), "main", DEFINITIONS)
# First case: the other existence's witness y, then the witness z of an
# existence about y. Second case: the case assumption's own witness v, then the
# witness t of an existence about v.
Y_EXISTENCE = "!(>[y](in[y,B])!(in2[x,y,S]))"
Z_EXISTENCE = "!(>[z](in[z,C])!(in2[y,z,Q]))"
V_EXISTENCE = "!(>[v](in[v,A])!(in2[x,v,T]))"
T_EXISTENCE = "!(>[t](in[t,C])!(in2[v,t,Q]))"
RULE_1 = "(>[u](ex96[u,A,R])(ex95[u,B,S]))"
RULE_2 = "(>[u](in[u,C])(in[x,M]))"
RULE_3 = "(>[u](in[u,B])(ex94[u,C,Q]))"
RULE_4 = "(>[u](in[u,A])(ex94[u,C,Q]))"
ASSUMPTIONS = {OR_FACT: "given_or", RULE_1: "given_rule_1", RULE_2: "given_rule_2", RULE_3: "given_rule_3",
               RULE_4: "given_rule_4"}
LEAN_DEFINITIONS = "".join(
    f"def gl_{head} {{α : Type}} (u : α) (A : GLSet α) (R : GLBinaryRelation α) : Prop :=\n"
    "  ¬ ∀ (V : α), A V → ¬ R u V\n" for head in ("ex94", "ex95", "ex96")) + (
    "def gl_or97 {α : Type} (x : α) (A : GLSet α) (R T : GLBinaryRelation α) : Prop :=\n"
    "  gl_ex96 x A R ∨ gl_ex96 x A T\n"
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
# chapter file. First case: rule 1 fired on the case assumption (line 12) gives
# the other existence ex95 (line 10), whose expansion is taken apart into the
# fact of its witness y (line 8); rule 3 on y gives the existence ex94 about y
# (line 6), taken apart into the fact of its witness z (line 4), and rule 2
# builds the case's fact from z (line 2). That fact cites the projection
# establishing z, which is guarded by y, so it is quantified over y alone. The
# second case runs the same chain from the case assumption's own expansion
# (line 19).
ROWS = (
    proof_row(1, "(in[x,M])", "main", "or convergence", (OR_FACT, "main"),
              ("(in[x,M])", OTHER_WITNESS_CASE), ("(in[x,M])", OWN_WITNESS_CASE)),
    proof_row(2, "(in[x,M])", OTHER_WITNESS_CASE, "implication", (RULE_2, "main"),
              ("(in[z,C])", OTHER_WITNESS_CASE)),
    proof_row(3, RULE_2, "main", "task formulation"),
    proof_row(4, "(in[z,C])", OTHER_WITNESS_CASE, "disintegration", (Z_EXISTENCE, OTHER_WITNESS_CASE)),
    proof_row(5, Z_EXISTENCE, OTHER_WITNESS_CASE, "expansion", ("(ex94[y,C,Q])", OTHER_WITNESS_CASE)),
    proof_row(6, "(ex94[y,C,Q])", OTHER_WITNESS_CASE, "implication", (RULE_3, "main"),
              ("(in[y,B])", OTHER_WITNESS_CASE)),
    proof_row(7, RULE_3, "main", "task formulation"),
    proof_row(8, "(in[y,B])", OTHER_WITNESS_CASE, "disintegration", (Y_EXISTENCE, OTHER_WITNESS_CASE)),
    proof_row(9, Y_EXISTENCE, OTHER_WITNESS_CASE, "expansion", ("(ex95[x,B,S])", OTHER_WITNESS_CASE)),
    proof_row(10, "(ex95[x,B,S])", OTHER_WITNESS_CASE, "implication", (RULE_1, "main"),
              ("(ex96[x,A,R])", OTHER_WITNESS_CASE)),
    proof_row(11, RULE_1, "main", "task formulation"),
    proof_row(12, "(ex96[x,A,R])", OTHER_WITNESS_CASE, "or disintegration", (OR_FACT, "main")),
    proof_row(13, "(in[x,M])", OWN_WITNESS_CASE, "implication", (RULE_2, "main"),
              ("(in[t,C])", OWN_WITNESS_CASE)),
    proof_row(14, "(in[t,C])", OWN_WITNESS_CASE, "disintegration", (T_EXISTENCE, OWN_WITNESS_CASE)),
    proof_row(15, T_EXISTENCE, OWN_WITNESS_CASE, "expansion", ("(ex94[v,C,Q])", OWN_WITNESS_CASE)),
    proof_row(16, "(ex94[v,C,Q])", OWN_WITNESS_CASE, "implication", (RULE_4, "main"),
              ("(in[v,A])", OWN_WITNESS_CASE)),
    proof_row(17, RULE_4, "main", "task formulation"),
    proof_row(18, "(in[v,A])", OWN_WITNESS_CASE, "disintegration", (V_EXISTENCE, OWN_WITNESS_CASE)),
    proof_row(19, V_EXISTENCE, OWN_WITNESS_CASE, "expansion", ("(ex96[x,A,T])", OWN_WITNESS_CASE)),
    proof_row(20, "(ex96[x,A,T])", OWN_WITNESS_CASE, "or disintegration", (OR_FACT, "main")),
    proof_row(21, OR_FACT, "main", "task formulation"),
)


def certify():
    """
    @brief Certify the fixture chapter.
    @return The chapter's neutral certificate.
    """
    with tempfile.TemporaryDirectory(prefix="case_other_existence_witness_") as directory:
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
    lines, manifest = _render_chapter_steps(certificate, "case_other_existence_witness", ASSUMPTIONS,
                                            _chapter_replacements(certificate),
                                            ambient_variables={"x", "A", "B", "C", "M", "Q", "R", "S", "T"},
                                            binary_definitions=DEFINITIONS,
                                            copy_sources=_chapter_copy_sources(certificate))
    return "\n".join(lines), manifest


def case_text(rendered, position):
    """
    @brief The Lean text of one case of the convergence.
    @param rendered The rendered chapter.
    @param position One-based case position.
    @return The case's lines, from its branch fact to the next case or the row's end.
    """
    start = rendered.index(f"    · have branch_compact := or_branch_{position}")
    end = rendered.find("    · have branch_compact := or_branch_", start + 1)
    return rendered[start:] if end < 0 else rendered[start:end]


class CaseOtherExistenceWitnessTests(unittest.TestCase):
    def test_the_witness_comes_from_its_establishing_row(self):
        rendered, manifest = render(certify())
        self.assertEqual(len(manifest), len(ROWS))
        case = case_text(rendered, 1)
        self.assertNotIn("existsAndOfNotForallImpNot branch_compact", case)
        self.assertIn("      obtain ⟨y, witness_guard_1⟩ := row_8 branch_compact\n", case)
        self.assertIn("      exact row_2 branch_compact y witness_guard_1", case)

    def test_the_case_witness_still_comes_from_the_case(self):
        rendered, _ = render(certify())
        case = case_text(rendered, 2)
        self.assertIn("existsAndOfNotForallImpNot branch_compact", case)

    def test_kernel_accepts_the_chapter(self):
        rendered, _ = render(certify())
        support = (Path(__file__).resolve().parents[1] / "lean_export/GLExport/ProofSupport.lean"
                   ).read_text(encoding="utf-8")
        source = (support + "\nopen GLExport\n" + LEAN_DEFINITIONS
                  + "example {α : Type} (x : α) (A B C M : GLSet α) (Q R S T : GLBinaryRelation α)\n"
                  + "    (given_or : gl_or97 x A R T)\n"
                  + "    (given_rule_1 : ∀ (u : α), gl_ex96 u A R → gl_ex95 u B S)\n"
                  + "    (given_rule_2 : ∀ (u : α), C u → M x)\n"
                  + "    (given_rule_3 : ∀ (u : α), B u → gl_ex94 u C Q)\n"
                  + "    (given_rule_4 : ∀ (u : α), A u → gl_ex94 u C Q) : True := by\n"
                  + "  classical\n" + rendered + "\n  trivial\n")
        with tempfile.TemporaryDirectory(prefix="case_other_existence_witness_lean_") as directory:
            path = Path(directory) / "CaseOtherExistenceWitness.lean"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)], cwd=LEAN_PROJECT, env=lean_environment(),
                                    text=True, encoding="utf-8", stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + rendered)


if __name__ == "__main__":
    unittest.main()
