# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Constructive reformulation across anchor and membership-clause shapes."""

import json
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from proof_export.certificate import (
    _defined_output_totality,
    _definition_from_expansion,
    _membership_body_key,
    binary_entries_with_overrides,
    is_occupied_integration_expansion,
)
from proof_export.graph import Chapter, Dependency, ProofRow, TheoremRecord, parse_scoped_expression
from proof_export.lean import _defined_output_proof_term, _membership_transport_term, _render_reformulated_theorem
from proof_export.membership_transport import membership_transport_plan
from proof_export.mpl import parse_mpl
from tests.lean_toolchain import LEAN_PROJECT, lean_environment, lean_executable


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/lean_certificates"


def singleton_certificate():
    return json.loads((FIXTURES / "fta_singleton_reformulation.json").read_text(encoding="utf-8"))


def singleton_with_membership_premise():
    certificate = singleton_certificate()
    theorem = certificate["theorems"][0]
    step = theorem["chapters"][0]["steps"][0]
    anchor = "(AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    prefix = "(>[N,i0,s,+,*,i1,i2,id]" + anchor
    target = prefix + "(>[v1](in[v1,N])(existence21[v1,N,+])))"
    source = prefix + "(>[v1](in[v1,N])(>[V1](EnumerationSet1[v1,V1])(interval[N,+,v1,v1,V1]))))"
    theorem["theorem"]["mpl"] = target
    theorem["variable_types"]["v1"] = "element"
    step["conclusion"]["mpl"] = target
    step["dependencies"][0]["theorem_reference"]["theorem"]["mpl"] = source
    totality = step["defined_output_totality"]
    totality["defining_expression"]["mpl"] = "(EnumerationSet1[v1,1])"
    totality["witness_elements"][0]["mpl"] = "(=[1,v1])"
    return certificate


def equality_output_certificate(binders, retained, equality):
    """The singleton's existence with an equality output: {i0} = u_2.

    The theorem keeps ``retained`` for the binders and states
    ``existence21[i0,V1]``; the cited source concludes ``equality`` from the
    retained premise and the singleton definition of ``V2``.
    """
    certificate = singleton_certificate()
    certificate["binary_definitions"]["existence21"] = {
        "arity": 2,
        "category": "existence",
        "elements": ["(EnumerationSet1[u_1,1])", "(=[1,u_2])"],
        "signature": ["element", "set"],
    }
    certificate["types"]["existence21"] = ["element", "set"]
    theorem = certificate["theorems"][0]
    step = theorem["chapters"][0]["steps"][0]
    prefix = "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    target = prefix + f"(>[{binders}]{retained}(existence21[i0,V1])))"
    source = prefix + f"(>[{binders}]{retained}(>[V2](EnumerationSet1[i0,V2]){equality})))"
    theorem["theorem"]["mpl"] = target
    theorem["variable_types"]["v1"] = "element"
    theorem["variable_types"]["V1"] = "set"
    step["conclusion"]["mpl"] = target
    step["dependencies"][0]["theorem_reference"]["theorem"]["mpl"] = source
    return certificate


WITNESS = "(fun (x_1 : α) => (x_1 = zero))"


class ConstructiveReformulationTests(unittest.TestCase):
    def render(self, certificate):
        return "\n".join(_render_reformulated_theorem(certificate["theorems"][0], certificate)[0])

    def test_anchor_only_fta_constructs_the_singleton_and_applies_its_source(self):
        text = self.render(singleton_certificate())
        self.assertIn("anchor : gl_AnchorFTA", text)
        self.assertIn("fun (x_1 : α) => (x_1 = zero)", text)
        self.assertIn("exact reformulationSource (fun (x_1 : α) => (x_1 = zero)) defined_output", text)
        self.assertNotIn("reformulation_premise_", text)
        self.assertNotIn("AnchorGauss", text)
        for forbidden in ("sorry", "admit", "grind", "axiom "):
            self.assertNotIn(forbidden, text)

    def test_one_retained_premise_is_introduced_and_passed_to_the_source(self):
        text = self.render(singleton_with_membership_premise())
        self.assertIn("intro v1", text)
        self.assertIn("intro reformulation_premise_1", text)
        self.assertIn("exact reformulationSource _ reformulation_premise_1", text)
        self.assertIn("defined_output_totality v1", text)

    def test_unmatched_retained_premise_is_rejected(self):
        certificate = singleton_with_membership_premise()
        step = certificate["theorems"][0]["chapters"][0]["steps"][0]
        source = step["dependencies"][0]["theorem_reference"]["theorem"]
        source["mpl"] = source["mpl"].replace("(in[v1,N])", "!(in[v1,N])")
        with self.assertRaisesRegex(AssertionError, "logical orderings"):
            self.render(certificate)

    def test_source_stating_the_equality_reversed_is_applied_through_symmetry(self):
        text = self.render(equality_output_certificate("v1,V1", "(EnumerationSet1[v1,V1])", "(=[V1,V2])"))
        self.assertIn(
            f"    have source_result : (V1 = {WITNESS}) := by\n"
            f"      exact reformulationSource _ _ reformulation_premise_1 {WITNESS} defined_output\n"
            f"    have output_result : ({WITNESS} = V1) := by\n"
            "      exact Eq.symm source_result\n",
            text,
        )

    def test_source_stating_the_definition_orientation_needs_no_symmetry(self):
        text = self.render(equality_output_certificate("v1,V1", "(EnumerationSet1[v1,V1])", "(=[V2,V1])"))
        self.assertIn(
            f"    have output_result : ({WITNESS} = V1) := by\n"
            f"      exact reformulationSource _ _ reformulation_premise_1 {WITNESS} defined_output\n",
            text,
        )
        self.assertNotIn("source_result", text)
        self.assertNotIn("Eq.symm", text)

    def test_symmetric_uniqueness_source_keeps_the_stated_orientation(self):
        # Both orientations apply to `P V1 → P V2 → V1 = V2`; no symmetry step.
        text = self.render(equality_output_certificate("V1", "(EnumerationSet1[i0,V1])", "(=[V1,V2])"))
        self.assertIn(f"exact reformulationSource {WITNESS} defined_output _ reformulation_premise_1", text)
        self.assertNotIn("Eq.symm", text)

    def test_source_equality_matching_neither_orientation_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "0 logical orderings"):
            self.render(equality_output_certificate("v1,V1", "(EnumerationSet1[v1,V1])", "(=[V1,V1])"))

    def test_existence_not_beginning_with_the_defined_output_is_rejected(self):
        certificate = equality_output_certificate("v1,V1", "(EnumerationSet1[v1,V1])", "(=[V2,V1])")
        certificate["binary_definitions"]["existence21"]["elements"].reverse()
        with self.assertRaisesRegex(AssertionError, "does not begin with the defined output"):
            self.render(certificate)

    def test_kernel_accepts_the_symmetry_step(self):
        text = self.render(equality_output_certificate("v1,V1", "(EnumerationSet1[v1,V1])", "(=[V1,V2])"))
        lines = text.splitlines()
        start = next(index for index, line in enumerate(lines) if "have source_result" in line)
        proof = "\n".join(line[2:] for line in lines[start:start + 4])
        support = (LEAN_PROJECT / "GLExport/ProofSupport.lean").read_text(encoding="utf-8")
        code = support + f"""
open GLExport
example {{α : Type}} (zero : α) (gl_EnumerationSet1 : α → GLSet α → Prop)
    (reformulationSource : ∀ (v1 : α) (V1 : GLSet α), gl_EnumerationSet1 v1 V1 →
      ∀ (V2 : GLSet α), gl_EnumerationSet1 zero V2 → V1 = V2)
    (v1 : α) (V1 : GLSet α) (reformulation_premise_1 : gl_EnumerationSet1 v1 V1)
    (defined_output : gl_EnumerationSet1 zero {WITNESS}) :
    ({WITNESS} = V1) := by
{proof}
  exact output_result
"""
        with tempfile.TemporaryDirectory(prefix="reformulation_symmetry_") as directory:
            path = Path(directory) / "ReformulationSymmetry.lean"
            path.write_text(code, encoding="utf-8")
            result = subprocess.run(
                [str(lean_executable()), str(path)], cwd=LEAN_PROJECT,
                env=lean_environment(),
                text=True, encoding="utf-8", stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout)

    def test_repeated_general_parameter_in_defining_expression_renders_and_kernel_checks(self):
        certificate = singleton_certificate()
        definitions = {
            "Append": {"arity": 4, "category": "and", "elements": [
                "(Forward[u_4,u_3,u_1,u_2])", "(Reverse[u_3,u_2,u_1,u_4])"]},
            "Forward": {"arity": 4, "category": "implication", "elements": [
                "(in2[1,2,u_1])", "(A[1,2,u_2,u_3,u_4])"]},
            "Reverse": {"arity": 4, "category": "implication", "elements": [
                "(B[1,2,u_1,u_2,u_3])", "(in2[1,2,u_4])"]},
            "A": {"arity": 5, "category": "or", "elements": [
                "(in2[u_1,u_2,u_3])", "(Pair[u_1,u_4,u_2,u_5])"]},
            "B": {"arity": 5, "category": "or", "elements": [
                "(in2[u_1,u_2,u_3])", "(Pair[u_2,u_4,u_1,u_5])"]},
            "Pair": {"arity": 4, "category": "and", "elements": [
                "(=[u_1,u_2])", "(=[u_3,u_4])"]},
        }
        certificate["binary_definitions"] = {
            **definitions,
            "existence21": {
                "arity": 3,
                "category": "existence",
                "elements": ["(Append[u_1,u_1,u_2,1])", "(Ordered[1,u_3])"],
                "signature": ["element", "binary_relation", "element"],
            },
        }
        certificate["types"].update({
            "Append": ["element", "element", "binary_relation", "binary_relation"],
            "Forward": ["binary_relation", "binary_relation", "element", "element"],
            "Reverse": ["binary_relation", "element", "element", "binary_relation"],
            "A": ["element", "element", "binary_relation", "element", "element"],
            "B": ["element", "element", "binary_relation", "element", "element"],
            "Pair": ["element", "element", "element", "element"],
            "Ordered": ["binary_relation", "element"],
            "existence21": ["element", "binary_relation", "element"],
        })
        theorem = certificate["theorems"][0]
        step = theorem["chapters"][0]["steps"][0]
        prefix = "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
        target = prefix + "(>[v1,V1](in2[i0,i0,V1])(existence21[v1,V1,i0])))"
        source = prefix + "(>[v1,V1](in2[i0,i0,V1])(>[V2](Append[v1,v1,V1,V2])(Ordered[V2,i0]))))"
        theorem["theorem"]["mpl"] = target
        theorem["variable_types"]["v1"] = "element"
        theorem["variable_types"]["V1"] = "binary_relation"
        step["conclusion"]["mpl"] = target
        step["dependencies"][0]["theorem_reference"]["theorem"]["mpl"] = source
        totality = _defined_output_totality(
            "Append",
            definitions,
            {"Append": ["element", "element", "binary_relation", "binary_relation"]},
        )
        totality["defining_expression"] = {"mpl": "(Append[v1,v1,V1,1])"}
        totality["witness_elements"] = [{"mpl": "(A[1,2,V1,v1,v1])"}]
        step["defined_output_totality"] = totality

        rendered_lines, _ = _render_reformulated_theorem(theorem, certificate)
        rendered = "\n".join(rendered_lines)
        self.assertIn("have defined_output_totality : (∀ (v1 : α) (V1 : GLBinaryRelation α),", rendered)
        self.assertIn("    intro v1 V1\n", rendered)
        self.assertIn("defined_output_totality v1 V1", rendered)
        self.assertNotIn("(v1 : α) (v1 : α)", rendered)

        totality_start = next(i for i, line in enumerate(rendered_lines) if line.startswith("  have defined_output_totality"))
        totality_lines = "\n".join(rendered_lines[totality_start:totality_start + 4])
        code = f"""
abbrev GLBinaryRelation (α : Type) := α → α → Prop
def gl_Pair {{α : Type}} (a b c d : α) : Prop := a = b ∧ c = d
def gl_A {{α : Type}} (x y : α) (f : α → α → Prop) (n a : α) : Prop := f x y ∨ gl_Pair x n y a
def gl_B {{α : Type}} (x y : α) (f : α → α → Prop) (a n : α) : Prop := f x y ∨ gl_Pair y a x n
def gl_Forward {{α : Type}} (g f : α → α → Prop) (n a : α) : Prop := ∀ x y, g x y → gl_A x y f n a
def gl_Reverse {{α : Type}} (f : α → α → Prop) (a n : α) (g : α → α → Prop) : Prop := ∀ x y, gl_B x y f a n → g x y
def gl_Append {{α : Type}} (n a : α) (f g : α → α → Prop) : Prop := gl_Forward g f n a ∧ gl_Reverse f a n g
example {{α : Type}} (v1 : α) (V1 : α → α → Prop) :
    gl_Append v1 v1 V1 (fun (x_1 : α) (x_2 : α) => gl_A x_1 x_2 V1 v1 v1) := by
{totality_lines}
  exact defined_output_totality v1 V1
"""
        with tempfile.TemporaryDirectory(prefix="reformulation_repeated_") as directory:
            path = Path(directory) / "ReformulationRepeatedParam.lean"
            path.write_text(code, encoding="utf-8")
            result = subprocess.run(
                [str(lean_executable()), str(path)], cwd=LEAN_PROJECT,
                env=lean_environment(),
                text=True, encoding="utf-8", stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout)

    def test_source_anchor_cannot_change(self):
        certificate = singleton_certificate()
        step = certificate["theorems"][0]["chapters"][0]["steps"][0]
        source = step["dependencies"][0]["theorem_reference"]["theorem"]
        source["mpl"] = source["mpl"].replace("AnchorFTA", "AnchorGauss")
        with self.assertRaises(AssertionError):
            self.render(certificate)

    def test_uncertified_totality_and_changed_witness_are_rejected(self):
        for change in ("acyclicity", "witness"):
            with self.subTest(change=change):
                certificate = singleton_certificate()
                totality = certificate["theorems"][0]["chapters"][0]["steps"][0]["defined_output_totality"]
                if change == "acyclicity":
                    totality["definition_dependency_acyclic"] = False
                else:
                    totality["witness_elements"][0]["mpl"] = "!(=[1,i0])"
                with self.assertRaises(AssertionError):
                    self.render(certificate)

    def test_kernel_checks_singleton_set_binary_relation_and_three_conditions(self):
        singleton = singleton_certificate()
        totality = singleton["theorems"][0]["chapters"][0]["steps"][0]["defined_output_totality"]
        unary = _defined_output_proof_term(totality, singleton["binary_definitions"])

        gauss = json.loads((FIXTURES / "lean_gauss_main_29.json").read_text(encoding="utf-8"))
        relation = next(
            theorem["chapters"][0]["steps"][0]["defined_output_totality"]
            for theorem in gauss["theorems"]
            if theorem["method"] == "reformulated statement"
            and theorem["chapters"][0]["steps"][0]["defined_output_totality"]["output_type"] == "binary_relation"
        )
        binary = _defined_output_proof_term(relation, gauss["binary_definitions"])

        definitions = {
            "Triple": {"arity": 4, "category": "and", "elements": [
                "(Forward[u_4,u_1])", "(Forward[u_4,u_2])", "(Forward[u_4,u_3])",
                "(Reverse[u_1,u_2,u_3,u_4])"]},
            "Forward": {"arity": 2, "category": "implication", "elements": [
                "(in[1,u_1])", "(in[1,u_2])"]},
            "Reverse": {"arity": 4, "category": "implication", "elements": [
                "(in[1,u_1])", "(in[1,u_2])", "(in[1,u_3])", "(in[1,u_4])"]},
        }
        triple = _defined_output_totality("Triple", definitions, {"Triple": ["set"] * 4})
        triple["defining_expression"] = {"mpl": "(Triple[u_1,u_2,u_3,u_4])"}
        triple["witness_elements"] = [{"mpl": item} for item in triple["witness_elements"]]
        three = _defined_output_proof_term(triple, definitions)
        code = f"""
example {{α : Type}} (a : α) :
    (∀ x : α, x = a → x = a) ∧ (∀ x : α, x = a → x = a) := by
  exact {unary}
example {{α : Type}} (P : α → Prop) (R : α → α → Prop) :
    ((∀ x y : α, P x ∧ R x y → P x) ∧
     (∀ x y : α, P x ∧ R x y → R x y)) ∧
    (∀ x : α, P x → ∀ y : α, R x y → P x ∧ R x y) := by
  exact {binary}
example {{α : Type}} (A B C : α → Prop) :
    (((∀ x : α, A x ∧ B x ∧ C x → A x) ∧
      (∀ x : α, A x ∧ B x ∧ C x → B x)) ∧
      (∀ x : α, A x ∧ B x ∧ C x → C x)) ∧
    (∀ x : α, A x → B x → C x → A x ∧ B x ∧ C x) := by
  exact {three}
"""
        lean = lean_executable()
        with tempfile.TemporaryDirectory(prefix="fta_reformulation_") as directory:
            path = Path(directory) / "DefinitionWitnesses.lean"
            path.write_text(code, encoding="utf-8")
            result = subprocess.run(
                [str(lean), str(path)], cwd=LEAN_PROJECT,
                env=lean_environment(),
                text=True, encoding="utf-8", stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout)

    def test_connective_alias_keys_preserve_order_polarity_ports_and_recursion(self):
        definitions = {
            "A": {"arity": 3, "category": "or", "elements": ["(in[u_1,u_2])", "(=[u_1,u_3])"]},
            "B": {"arity": 3, "category": "or", "elements": ["(in[u_3,u_1])", "(=[u_3,u_2])"]},
        }
        key = _membership_body_key(parse_mpl("(A[x,M,a])"), definitions)
        self.assertEqual(key, _membership_body_key(parse_mpl("(B[M,a,x])"), definitions))
        self.assertNotEqual(key, _membership_body_key(parse_mpl("(B[M,x,a])"), definitions))
        definitions["Triple"] = {"arity": 3, "category": "and", "elements": ["(P[u_1])", "(P[u_2])", "(P[u_3])"]}
        triple = _membership_body_key(parse_mpl("(Triple[x,y,z])"), definitions)
        self.assertEqual(triple, _membership_body_key(parse_mpl("(&(&(P[x])(P[y]))(P[z]))"), definitions))
        self.assertNotEqual(triple, _membership_body_key(parse_mpl("(&(P[x])(P[y])(P[z]))"), definitions))
        for mode in ("order", "polarity", "connective"):
            changed = deepcopy(definitions)
            if mode == "order":
                changed["B"]["elements"].reverse()
            elif mode == "polarity":
                changed["B"]["elements"][0] = "!" + changed["B"]["elements"][0]
            else:
                changed["B"]["category"] = "and"
            self.assertNotEqual(key, _membership_body_key(parse_mpl("(B[M,a,x])"), changed))
        definitions["B"]["elements"][0] = "(B[u_1,u_2,u_3])"
        with self.assertRaisesRegex(AssertionError, "recursive membership"):
            _membership_body_key(parse_mpl("(B[M,a,x])"), definitions)

    def test_membership_transport_preserves_leaves_scopes_and_or_order(self):
        a = ("atom", "P", ("x", "fixed"))
        b = ("atom", "=", ("y", "value"))
        c = ("atom", "Q", ("x", "x"))
        source = ("or", c, ("and", b, a))
        target = ("or", c, ("and", a, b))
        plan = membership_transport_plan(source, target)
        self.assertEqual(plan["children"][1]["sources"], [1, 0])
        self.assertIn("Or.elim", _membership_transport_term(plan, "source"))
        self.assertEqual(_membership_transport_term({"kind": "identity"}, "source"), "source")
        nested = ("and", ("and", a, b), c)
        self.assertIsNotNone(membership_transport_plan(nested, ("and", c, ("and", b, a))))
        for altered in (
            ("or", ("and", a, b), c),
            ("or", c, ("and", a, a)),
            ("or", c, ("and", a, ("not", b))),
            ("or", ("atom", "Q", ("x", "y")), ("and", a, b)),
            ("or", c, ("and", ("atom", "P", ("x", "other")), b)),
            ("or", c, ("and", ("atom", "Other", ("x", "fixed")), b)),
        ):
            with self.subTest(altered=altered):
                self.assertIsNone(membership_transport_plan(source, altered))
        self.assertIsNone(membership_transport_plan(nested, ("and", a, ("and", b, c))))
        self.assertIsNone(membership_transport_plan(("not", source), ("not", target)))
        self.assertIsNone(membership_transport_plan(
            ("implies", ("x",), a, source), ("implies", ("x",), a, target)))
        self.assertIsNone(membership_transport_plan(
            ("implies", ("x",), a, a), ("implies", ("y",), a, a)))
        with self.assertRaises(AssertionError):
            _membership_transport_term({"kind": "and", "sources": [0, 0],
                "children": [{"kind": "identity"}] * 2}, "source")
        with self.assertRaises(AssertionError):
            _membership_transport_term({"kind": "or", "sources": [1, 0],
                "children": [{"kind": "identity"}] * 2}, "source")

    def test_binary_output_conjunction_swap_is_checked_and_kernel_proved(self):
        definitions = {
            "Append": {"arity": 4, "category": "and", "elements": [
                "(Forward[u_4,u_3,u_1,u_2])", "(Reverse[u_3,u_2,u_1,u_4])"]},
            "Forward": {"arity": 4, "category": "implication", "elements": [
                "(in2[1,2,u_1])", "(A[1,2,u_2,u_3,u_4])"]},
            "Reverse": {"arity": 4, "category": "implication", "elements": [
                "(B[1,2,u_1,u_2,u_3])", "(in2[1,2,u_4])"]},
            "A": {"arity": 5, "category": "or", "elements": [
                "(in2[u_1,u_2,u_3])", "(Pair[u_1,u_4,u_2,u_5])"]},
            "B": {"arity": 5, "category": "or", "elements": [
                "(in2[u_1,u_2,u_3])", "(Pair[u_2,u_4,u_1,u_5])"]},
            "Pair": {"arity": 4, "category": "and", "elements": [
                "(=[u_1,u_2])", "(=[u_3,u_4])"]},
        }
        signatures = {"Append": ["element", "element", "binary_relation", "binary_relation"]}
        totality = _defined_output_totality("Append", definitions, signatures)
        self.assertEqual(totality["output_argument"], 4)
        self.assertEqual(totality["reverse_membership_transport"][0]["children"][1]["sources"], [1, 0])
        totality["defining_expression"] = {"mpl": "(Append[u_1,u_2,u_3,u_4])"}
        totality["witness_elements"] = [{"mpl": item} for item in totality["witness_elements"]]
        term = _defined_output_proof_term(totality, definitions)
        source = ("def gl_A {α : Type} (x y : α) (f : α → α → Prop) (n a : α) : Prop := f x y ∨ (x = n ∧ y = a)\n"
                  "def gl_B {α : Type} (x y : α) (f : α → α → Prop) (a n : α) : Prop := f x y ∨ (y = a ∧ x = n)\n"
                  "example {α : Type} (f : α → α → Prop) (n a : α) :\n"
                  " (∀ x y, gl_A x y f n a → gl_A x y f n a) ∧ (∀ x y, gl_B x y f a n → gl_A x y f n a) := by\n"
                  f"  exact {term}\n")
        with tempfile.TemporaryDirectory(prefix="append_transport_") as directory:
            path = Path(directory) / "AppendTransport.lean"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)],
                cwd=LEAN_PROJECT, env=lean_environment(),
                text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout)
        for mode in ("omitted", "altered"):
            corrupted = deepcopy(totality)
            if mode == "omitted":
                del corrupted["reverse_membership_transport"]
            else:
                corrupted["reverse_membership_transport"][0]["children"][1]["sources"] = [0, 1]
            with self.assertRaises(AssertionError):
                _defined_output_proof_term(corrupted, definitions)
        for changed_body in ("(Pair[u_2,u_4,u_1,u_4])", "!(Pair[u_2,u_4,u_1,u_5])"):
            changed = deepcopy(definitions)
            changed["B"]["elements"][1] = changed_body
            with self.assertRaisesRegex(AssertionError, "constructive defined output"):
                _defined_output_totality("Append", changed, signatures)
            with self.assertRaises(AssertionError):
                _defined_output_proof_term(totality, changed)

    def test_totality_and_kernel_accept_exact_or_aliases_but_reject_changed_body(self):
        definitions = {
            "Add": {"arity": 3, "category": "and", "elements": ["(Forward[u_3,u_1,u_2])", "(Reverse[u_1,u_2,u_3])"]},
            "Forward": {"arity": 3, "category": "implication", "elements": ["(in[1,u_1])", "(A[1,u_2,u_3])"]},
            "Reverse": {"arity": 3, "category": "implication", "elements": ["(B[u_1,u_2,1])", "(in[1,u_3])"]},
            "A": {"arity": 3, "category": "or", "elements": ["(in[u_1,u_2])", "(=[u_1,u_3])"]},
            "B": {"arity": 3, "category": "or", "elements": ["(in[u_3,u_1])", "(=[u_3,u_2])"]},
        }
        signatures = {"Add": ["set", "element", "set"]}
        totality = _defined_output_totality("Add", definitions, signatures)
        self.assertEqual(totality["output_argument"], 3)
        totality["defining_expression"] = {"mpl": "(Add[u_1,u_2,u_3])"}
        totality["witness_elements"] = [{"mpl": item} for item in totality["witness_elements"]]
        term = _defined_output_proof_term(totality, definitions)
        source = ("def gl_A {α : Type} (x : α) (M : α → Prop) (a : α) : Prop := M x ∨ x = a\n"
                  "def gl_B {α : Type} (M : α → Prop) (a x : α) : Prop := M x ∨ x = a\n"
                  "example {α : Type} (M : α → Prop) (a : α) :\n"
                  " (∀ x, gl_A x M a → gl_A x M a) ∧ (∀ x, gl_B M a x → gl_A x M a) := by\n"
                  f"  exact {term}\n")
        with tempfile.TemporaryDirectory(prefix="or_totality_") as directory:
            path = Path(directory) / "OrTotality.lean"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)],
                cwd=LEAN_PROJECT, env=lean_environment(),
                text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout)
        definitions["B"]["elements"][1] = "!(=[u_3,u_2])"
        with self.assertRaisesRegex(AssertionError, "constructive defined output"):
            _defined_output_totality("Add", definitions, signatures)
        with self.assertRaises(AssertionError):
            _defined_output_proof_term(totality, definitions)


def reformulation_row(target, source):
    return ProofRow(1, parse_scoped_expression(target), "main", "reformulated from",
                    (Dependency(parse_scoped_expression(source), "main"),))


class ReformulationDefinitionTests(unittest.TestCase):
    ANCHOR = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"

    def test_source_head_of_the_same_shape_as_a_premise_stays_in_the_body(self):
        # Restriction keeps the fold: the premise fold of x and the head fold
        # of the restriction y differ only in the sequence argument.
        source = (self.ANCHOR + "(>[9,10,11](limitSequence[1,4,9,10,11])"
                  "(>[12](fold[1,3,4,5,10,2,9,12])(fold[1,3,4,5,11,2,9,12]))))")
        target = (self.ANCHOR + "(>[10,9,12](fold[1,3,4,5,10,2,9,12])"
                  "(existence24[1,4,9,10,3,5,2,12])))")
        definition = _definition_from_expansion(reformulation_row(target, source))
        self.assertEqual(definition["head"], "existence24")
        self.assertEqual(definition["category"], "existence")
        self.assertEqual(definition["definition_source"], "reformulation_action")
        self.assertEqual(definition["elements"], [
            "(limitSequence[u_1,u_2,u_3,u_4,1])",
            "(fold[u_1,u_5,u_2,u_6,1,u_7,u_3,u_8])",
        ])

    def test_target_premise_matching_only_the_source_head_is_rejected(self):
        source = "(>[1,2](D[1,2])(H[2]))"
        target = "(>[2](H[2])(existence9[2]))"
        with self.assertRaises(AssertionError):
            _definition_from_expansion(reformulation_row(target, source))


class ReformulationBinaryDefinitionTests(unittest.TestCase):
    """A reformulation existence the binary holds keeps GL's own body."""

    ANCHOR = "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    # The source states the limit equality parameter first: V2 = V3.
    SOURCE = (ANCHOR + "(>[v1,V1,V2](limitSequence[N,+,v1,V1,V2])"
              "(>[V3](limitSequence[N,+,v1,V1,V3])(=[V2,V3]))))")
    TARGET = ANCHOR + "(>[v1,V1,V2](limitSequence[N,+,v1,V1,V2])(existence24[N,+,v1,V1,V2])))"
    GL_BODY = ["(limitSequence[u_1,u_2,u_3,u_4,1])", "(=[1,u_5])"]

    def overrides(self, binary):
        row = reformulation_row(self.TARGET, self.SOURCE)
        theorem = TheoremRecord(1, parse_mpl(self.TARGET), "reformulated statement", "-1",
                                (Chapter(Path("1_reformulated.txt"), 1, "main", (row,)),))
        with tempfile.TemporaryDirectory(prefix="reformulation_binary_") as directory:
            path = Path(directory) / "GL_binary.json"
            path.write_text(json.dumps(binary), encoding="utf-8")
            return binary_entries_with_overrides((), [(None, theorem)], path)

    def test_existence_in_the_binary_keeps_gl_body_against_a_reversed_row(self):
        entry = {"arity": 5, "category": "existence", "elements": list(self.GL_BODY),
                 "signature": "(existence24[u_1,u_2,u_3,u_4,u_5])"}
        _, overrides, entries = self.overrides({"existence24": entry})
        self.assertNotIn("existence24", overrides)
        self.assertEqual(entries["existence24"]["elements"], self.GL_BODY)

    def test_existence_missing_from_the_binary_is_reconstructed_from_its_row(self):
        _, overrides, entries = self.overrides({})
        self.assertEqual(overrides["existence24"]["elements"],
                         ["(limitSequence[u_1,u_2,u_3,u_4,1])", "(=[u_5,1])"])
        self.assertEqual(overrides["existence24"]["definition_source"], "reformulation_action")
        self.assertIs(entries["existence24"], overrides["existence24"])


class OccupiedIntegrationExpansionTests(unittest.TestCase):
    """The occupied integration form of D-503 fixes the existence's witness: no definition is read from it.

    Run hwd15_full1 (HWD rung 1.5, 2026-11-24) stopped in the FTA certificate on such a row of row 1.5's proof:
    `_definition_from_expansion` asserted that the witness d₃ is bound.
    """

    # mac[+,*,p,d,w,e] := exists t: d*w = t and p + t = e, as GL_binary_HWD1.json holds it.
    MAC = {"arity": 6, "category": "existence", "elements": ["(in3[u_4,u_5,1,u_2])", "(in3[u_3,1,u_6,u_1])"],
           "signature": "(mac[u_1,u_2,u_3,u_4,u_5,u_6])"}
    OCCUPIED = "(>[](in3[y₁,d,d₃,*])(in3[e₂,d₃,e₄,+]))"
    ONE_LEVEL = "!(>[t](in3[y₁,d,t,*])!(in3[e₂,t,e₄,+]))"
    GOAL = "(mac[+,*,e₂,y₁,d,e₄])"

    def row(self, expansion, tag="expansion for integration"):
        return ProofRow(27, parse_scoped_expression(expansion), "main", tag,
                        (Dependency(parse_scoped_expression(self.GOAL), "main"),))

    def test_a_fixed_witness_marks_the_occupied_form(self):
        source = parse_mpl(self.GOAL)
        self.assertTrue(is_occupied_integration_expansion(self.row(self.OCCUPIED), source))
        self.assertFalse(is_occupied_integration_expansion(self.row(self.ONE_LEVEL), source))
        # Only integration rows: an ordinary expansion with an unbound name stays an error of
        # `_definition_from_expansion`.
        self.assertFalse(is_occupied_integration_expansion(self.row(self.OCCUPIED, "expansion"), source))
        with self.assertRaises(AssertionError):
            _definition_from_expansion(self.row(self.OCCUPIED, "expansion"))

    def test_the_overrides_keep_gl_definition_beside_an_occupied_row(self):
        theorem = TheoremRecord(1, parse_mpl("(>[a](P[a])(Q[a]))"), "single chapter proof", "-1",
                                (Chapter(Path("581_single_chapter_proof.txt"), 581, "main", (self.row(self.OCCUPIED),)),))
        with tempfile.TemporaryDirectory(prefix="occupied_binary_") as directory:
            path = Path(directory) / "GL_binary.json"
            path.write_text(json.dumps({"mac": self.MAC}), encoding="utf-8")
            _, overrides, entries = binary_entries_with_overrides((), [(None, theorem)], path)
        self.assertNotIn("mac", overrides)
        self.assertEqual(entries["mac"]["elements"], self.MAC["elements"])


if __name__ == "__main__":
    unittest.main()
