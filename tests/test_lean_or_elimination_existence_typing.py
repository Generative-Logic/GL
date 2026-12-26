# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""An or elimination whose or variable is typed only through an existence premise.

ENT2's merge of row O3 (theorem list row 610, method or elimination) has this
shape: the merged theorem's premises are `preorder[N,+,i1,m]` and a shared
premise, and the or theorem that licenses the split needs `in[m,N]`. No merged
premise is a function premise holding m; the preorder is the existence
"there is p in N with in3[i1,p,m,+]", whose second element holds m in its third
term slot. The proof obtains the preorder's witness, projects that element and
types m with the addition's slot rule, as for a direct function premise.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from proof_export.lean import _or_elimination_case_split
from proof_export.mpl import parse_mpl
from tests.lean_toolchain import LEAN_PROJECT, lean_environment, lean_executable

ANCHOR = "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
BINARIES = {
    "AnchorFTA": {"signature": ["set", "element", "binary_relation", "ternary_relation", "ternary_relation",
                                "element", "element", "binary_relation"], "category": "and",
                  "elements": ["(NaturalNumbers[u_1,u_2,u_3,u_4,u_5])", "(in2[u_2,u_6,u_3])", "(in2[u_6,u_7,u_3])"]},
    "NaturalNumbers": {"signature": ["set", "element", "binary_relation", "ternary_relation", "ternary_relation"],
                       "category": "and",
                       "elements": ["(in[u_2,u_1])", "(fXYZ[u_4,u_1,u_1,u_1])", "(fXYZ[u_5,u_1,u_1,u_1])"]},
    "fXYZ": {"signature": ["ternary_relation", "set", "set", "set"], "category": "and",
             "elements": ["(implication11[u_1,u_2])", "(implication12[u_1,u_3])", "(implication13[u_1,u_4])"]},
    "implication11": {"category": "implication", "elements": ["(in3[1,2,3,u_1])", "(in[1,u_2])"]},
    "implication12": {"category": "implication", "elements": ["(in3[1,2,3,u_1])", "(in[2,u_2])"]},
    "implication13": {"category": "implication", "elements": ["(in3[1,2,3,u_1])", "(in[3,u_2])"]},
    "preorder": {"signature": ["set", "ternary_relation", "element", "element"], "category": "existence",
                 "elements": ["(in[1,u_1])", "(in3[u_3,1,u_4,u_2])"]},
    "even": {"signature": ["set", "ternary_relation", "element", "element"], "category": "existence",
             "elements": ["(in[1,u_1])", "(in3[u_3,1,u_4,u_2])"]},
    "or54": {"signature": ["set", "ternary_relation", "element", "element"], "category": "or",
             "elements": ["(even[u_1,u_2,u_3,u_4])", "!(even[u_1,u_2,u_3,u_4])"]},
}
# The two guard variants (m even, m not even) and the or theorem: every
# natural number is even or not.
CITATIONS = [
    parse_mpl(ANCHOR + "(>[w](preorder[N,+,i1,w])(>[](even[N,*,i2,w])(preorder[N,+,i0,w]))))"),
    parse_mpl(ANCHOR + "(>[w](preorder[N,+,i1,w])(>[]!(even[N,*,i2,w])(preorder[N,+,i0,w]))))"),
    parse_mpl(ANCHOR + "(>[x](in[x,N])(or54[N,*,i2,x])))"),
]
MERGED = parse_mpl(ANCHOR + "(>[m](preorder[N,+,i1,m])(preorder[N,+,i0,m])))")
LEAN_DEFINITIONS = (
    "def gl_implication11 {α : Type} (f : GLTernaryRelation α) (X : GLSet α) : Prop :=\n"
    "  ∀ (a b c : α), f a b c → X a\n"
    "def gl_implication12 {α : Type} (f : GLTernaryRelation α) (X : GLSet α) : Prop :=\n"
    "  ∀ (a b c : α), f a b c → X b\n"
    "def gl_implication13 {α : Type} (f : GLTernaryRelation α) (X : GLSet α) : Prop :=\n"
    "  ∀ (a b c : α), f a b c → X c\n"
    "def gl_fXYZ {α : Type} (f : GLTernaryRelation α) (X Y Z : GLSet α) : Prop :=\n"
    "  (gl_implication11 f X ∧ gl_implication12 f Y) ∧ gl_implication13 f Z\n"
    "def gl_NaturalNumbers {α : Type} (N : GLSet α) (zero : α) (succ : GLBinaryRelation α)\n"
    "    (add mul : GLTernaryRelation α) : Prop :=\n"
    "  (N zero ∧ gl_fXYZ add N N N) ∧ gl_fXYZ mul N N N\n"
    "def gl_preorder {α : Type} (N : GLSet α) (add : GLTernaryRelation α) (n m : α) : Prop :=\n"
    "  ¬ ∀ (p : α), N p → ¬ add n p m\n"
    "def gl_even {α : Type} (N : GLSet α) (mul : GLTernaryRelation α) (two m : α) : Prop :=\n"
    "  ¬ ∀ (k : α), N k → ¬ mul two k m\n"
    "def gl_or54 {α : Type} (N : GLSet α) (mul : GLTernaryRelation α) (two x : α) : Prop :=\n"
    "  gl_even N mul two x ∨ ¬ gl_even N mul two x\n"
)


class OrEliminationExistenceTypingTests(unittest.TestCase):
    def test_the_preorder_witness_types_the_or_variable(self):
        lines = _or_elimination_case_split(MERGED, CITATIONS, "or54", BINARIES, {})
        self.assertEqual(lines, [
            "    classical",
            "    intro m", "    intro or_elimination_premise_1",
            "    obtain ⟨or_elim_witness_1, or_elim_witness_bundle_1⟩ := "
            "existsAndOfNotForallImpNot or_elimination_premise_1",
            "    have or_elim_naturals : gl_NaturalNumbers N zero succ add mul := anchor.1.1",
            "    have or_elim_structure_add : gl_fXYZ add N N N := or_elim_naturals.1.2",
            "    have or_elim_structure_add_slot_3 : gl_implication13 add N := or_elim_structure_add.2",
            "    have or_elim_typing_m : N m := "
            "or_elim_structure_add_slot_3 one or_elim_witness_1 m or_elim_witness_bundle_1.2",
            "    have or_elim_cases := or_elim_parent_3 m or_elim_typing_m",
            "    simp only [gl_or54] at or_elim_cases",
            "    rcases or_elim_cases with or_case_1 | or_case_2",
            "    · exact or_elim_parent_1 m or_elimination_premise_1 or_case_1",
            "    · exact or_elim_parent_2 m or_elimination_premise_1 or_case_2",
        ])

    def test_a_function_premise_holding_the_variable_is_preferred(self):
        # With a direct in3 premise holding m the existence premise is not
        # opened: m is typed from the function premise.
        merged = parse_mpl(ANCHOR + "(>[m](preorder[N,+,i1,m])(>[a,b](in3[a,b,m,*])(preorder[N,+,i0,m]))))")
        citations = [
            parse_mpl(ANCHOR + "(>[w](preorder[N,+,i1,w])(>[c,d](in3[c,d,w,*])"
                      "(>[](even[N,*,i2,w])(preorder[N,+,i0,w])))))"),
            parse_mpl(ANCHOR + "(>[w](preorder[N,+,i1,w])(>[c,d](in3[c,d,w,*])"
                      "(>[]!(even[N,*,i2,w])(preorder[N,+,i0,w])))))"),
            CITATIONS[2],
        ]
        lines = _or_elimination_case_split(merged, citations, "or54", BINARIES, {})
        self.assertFalse(any("existsAndOfNotForallImpNot" in line for line in lines))
        self.assertIn("    have or_elim_typing_m : N m := or_elim_structure_mul_slot_3 a b m or_elimination_premise_2",
                      lines)

    def test_a_variable_no_premise_holds_asserts_naming_both_sources(self):
        # The preorder holds i1 and m, not the or variable's image k.
        merged = parse_mpl(ANCHOR + "(>[k,m](preorder[N,+,i1,m])(preorder[N,+,i0,k])))")
        citations = [
            parse_mpl(ANCHOR + "(>[v,w](preorder[N,+,i1,w])(>[](even[N,*,i2,v])(preorder[N,+,i0,v]))))"),
            parse_mpl(ANCHOR + "(>[v,w](preorder[N,+,i1,w])(>[]!(even[N,*,i2,v])(preorder[N,+,i0,v]))))"),
            CITATIONS[2],
        ]
        with self.assertRaises(AssertionError) as raised:
            _or_elimination_case_split(merged, citations, "or54", BINARIES, {})
        self.assertIn("in2 or in3 premise", str(raised.exception))
        self.assertIn("existence premise types k", str(raised.exception))

    def test_kernel_accepts_the_proof(self):
        lines = _or_elimination_case_split(MERGED, CITATIONS, "or54", BINARIES, {})
        support = (Path(__file__).resolve().parents[1] / "lean_export/GLExport/ProofSupport.lean"
                   ).read_text(encoding="utf-8")
        source = (support + "\nopen GLExport\n" + LEAN_DEFINITIONS
                  + "example {α : Type} (N : GLSet α) (zero : α) (succ : GLBinaryRelation α)\n"
                  + "    (add mul : GLTernaryRelation α) (one two : α)\n"
                  + "    (anchor : (gl_NaturalNumbers N zero succ add mul ∧ succ zero one) ∧ succ one two)\n"
                  + "    (or_elim_parent_1 : ∀ (w : α), gl_preorder N add one w → gl_even N mul two w →\n"
                  + "      gl_preorder N add zero w)\n"
                  + "    (or_elim_parent_2 : ∀ (w : α), gl_preorder N add one w → ¬ gl_even N mul two w →\n"
                  + "      gl_preorder N add zero w)\n"
                  + "    (or_elim_parent_3 : ∀ (x : α), N x → gl_or54 N mul two x) :\n"
                  + "    ∀ (m : α), gl_preorder N add one m → gl_preorder N add zero m := by\n"
                  + "\n".join(lines) + "\n")
        with tempfile.TemporaryDirectory(prefix="or_elimination_existence_typing_lean_") as directory:
            path = Path(directory) / "OrEliminationExistenceTyping.lean"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)], cwd=LEAN_PROJECT, env=lean_environment(),
                                    text=True, encoding="utf-8", stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
