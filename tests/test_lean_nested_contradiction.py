# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Contradiction discharge consumes exact ancestor prefixes, never sibling facts."""

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from proof_export.certificate import _schema3_action_metadata
from proof_export.graph import Chapter, Dependency, ProofRow, parse_scoped_expression
from proof_export.lean import (
    _helper_free_tokens,
    _initial_witness_guards,
    _render_chapter_steps,
    _witness_groups,
)
from tests.lean_toolchain import LEAN_PROJECT, lean_environment, lean_executable


class NestedContradictionTests(unittest.TestCase):
    def fixture(self, negative_child=False, extra_parent=False, same_scope=False,
                reverse_dependencies=False):
        outer = "main_boundary_outer"
        parent = outer + "_boundary_parent" if extra_parent else outer
        child = parent + "_boundary_child"
        positive = "(=[x,y])"
        negative = "!(=[x,y])"
        ancestor_premise, child_premise = ((positive, negative) if negative_child
                                          else (negative, positive))
        outer_template = f"(>[x]{ancestor_premise}(=[x,z]))"
        parent_tail = "(>[](=[z,z])(=[x,z]))" if extra_parent else "(=[x,z])"
        parent_template = f"(>[x]{ancestor_premise}{parent_tail})"
        child_tail = f"(>[]{child_premise}(=[x,z]))"
        if extra_parent:
            child_tail = f"(>[](=[z,z]){child_tail})"
        child_template = f"(>[x]{ancestor_premise}{child_tail})"
        contexts = {outer: {"namespace": outer, "template": {"mpl": outer_template}},
                    parent: {"namespace": parent, "template": {"mpl": parent_template}},
                    child: {"namespace": child, "template": {"mpl": child_template}}}
        for index, context in enumerate(contexts.values()):
            context["compact"] = {"mpl": f"(implication{90 + index}[y,z])"}
        contexts[outer]["parent_namespace"] = "main"
        if extra_parent:
            contexts[parent]["parent_namespace"] = outer
        contexts[child]["parent_namespace"] = parent
        steps = []
        for expression, scope in ((ancestor_premise, child if same_scope else outer),
                                  (child_premise, child)):
            index = len(steps) + 1
            steps.append({"id": f"chapter_1_line_{index}", "source_line": index,
                "namespace": scope, "scope_namespace": scope,
                "action": "integration_premise", "source_tag": "premise element",
                "conclusion": {"mpl": expression}, "dependencies": [{
                    "namespace": "main", "source_kind": "integration_goal_template",
                    "expression": deepcopy(contexts[scope]["template"])}]})
        dependencies = [{"step": step["id"], "namespace": step["namespace"],
                         "expression": step["conclusion"]} for step in steps]
        if reverse_dependencies:
            dependencies.reverse()
        steps.append({"id": "chapter_1_line_3", "source_line": 3,
            "namespace": parent, "action": "ex_falso", "source_tag": "contradiction",
            "conclusion": {"mpl": "!" + child_premise}, "dependencies": dependencies})
        chapter = {"steps": steps, "scope_contexts": list(contexts.values()),
                   "variable_types": {name: "element" for name in ("x", "y", "z")}}
        return chapter

    def render(self, chapter):
        lines, manifest = _render_chapter_steps(chapter, "nested_contradiction", {}, {},
            ambient_variables={"y", "z"})
        self.assertEqual(len(manifest), 3)
        return "\n".join(lines)

    def test_each_dependency_consumes_only_its_own_prefix(self):
        for negative_child in (False, True):
            for extra_parent in (False, True):
                for reverse_dependencies in (False, True):
                    with self.subTest(negative_child=negative_child,
                                     extra_parent=extra_parent,
                                     reverse_dependencies=reverse_dependencies):
                        proof = self.render(self.fixture(negative_child, extra_parent,
                            reverse_dependencies=reverse_dependencies))
                        self.assertIn("row_1 x scope_premise_1", proof)
                        self.assertNotIn("row_1 x scope_premise_1 contradiction_assumption", proof)
                        middle = " scope_premise_2" if extra_parent else ""
                        self.assertIn("row_2 x scope_premise_1" + middle
                                      + " contradiction_assumption", proof)
                        self.assertEqual(proof.count("intro contradiction_assumption"), 1)

    def test_siblings_with_identical_templates_are_rejected(self):
        chapter = self.fixture(same_scope=True)
        source = chapter["steps"][0]
        sibling = source["namespace"] + "_sibling"
        context = deepcopy(chapter["scope_contexts"][-1])
        context["namespace"] = sibling
        chapter["scope_contexts"].append(context)
        source["namespace"] = source["scope_namespace"] = sibling
        chapter["steps"][-1]["dependencies"][0]["namespace"] = sibling
        with self.assertRaisesRegex(AssertionError, "unrelated scopes"):
            self.render(chapter)

    def test_ancestor_names_with_mismatched_assumptions_are_rejected(self):
        chapter = self.fixture()
        template = "(>[x](=[x,z])(>[](=[x,y])(=[x,z])))"
        chapter["scope_contexts"][-1]["template"]["mpl"] = template
        chapter["steps"][1]["dependencies"][0]["expression"]["mpl"] = template
        with self.assertRaisesRegex(AssertionError, "incompatible scope assumptions"):
            self.render(chapter)

    def test_wrong_discharge_skipped_layer_and_child_binders_are_rejected(self):
        chapter = self.fixture()
        chapter["steps"][-1]["conclusion"]["mpl"] = "!(=[x,z])"
        with self.assertRaises(AssertionError):
            self.render(chapter)
        chapter = self.fixture(extra_parent=True)
        chapter["steps"][-1]["namespace"] = "main_boundary_outer"
        with self.assertRaises(AssertionError):
            self.render(chapter)
        chapter = self.fixture()
        template = "(>[x]!(=[x,y])(>[z](=[x,y])(=[x,z])))"
        chapter["scope_contexts"][-1]["template"]["mpl"] = template
        chapter["steps"][1]["dependencies"][0]["expression"]["mpl"] = template
        with self.assertRaises(AssertionError):
            self.render(chapter)

    def test_kernel_checks_ancestor_and_same_scope_evidence_for_both_polarities(self):
        root = Path(__file__).resolve().parent.parent
        source = ""
        for negative_child in (False, True):
            for extra_parent in (False, True):
                for same_scope in (False, True):
                    for reverse_dependencies in (False, True):
                        proof = self.render(self.fixture(negative_child, extra_parent,
                            same_scope, reverse_dependencies))
                        ancestor = "x = y" if negative_child else "¬ (x = y)"
                        conclusion = "¬ (¬ (x = y))" if negative_child else "¬ (x = y)"
                        middle = "z = z → " if extra_parent else ""
                        source += ("example {α : Type} (y z : α) : ∀ (x : α), "
                            + ancestor + " → " + middle + conclusion + " := by\n"
                            + proof + "\n  exact row_3\n\n")
        with tempfile.TemporaryDirectory(prefix="nested_contradiction_") as directory:
            path = Path(directory) / "NestedContradiction.lean"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)],
                cwd=LEAN_PROJECT, env=lean_environment(),
                text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout)

    def test_positive_product_contradiction_scope_certificate_and_lean_kernel(self):
        scope = "main_boundary_contradiction_(=[x,y])"
        chapter_obj = Chapter(Path("fixture.txt"), 0, "check_pos_contra", (
            ProofRow(1, parse_scoped_expression("(=[x,y])"), "main", "contradiction",
                     (Dependency(parse_scoped_expression("!(=[x,y])"), scope),
                      Dependency(parse_scoped_expression("(=[x,y])"), "main"))),
            ProofRow(2, parse_scoped_expression("!(=[x,y])"), scope, "task formulation", ()),
            ProofRow(3, parse_scoped_expression("(=[x,y])"), "main", "task formulation", ()),
        ))
        metadata, contexts = _schema3_action_metadata(chapter_obj, {}, {}, {})
        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0]["namespace"], scope)
        self.assertEqual(contexts[0]["scope_kind"], "contradiction_assumption")
        self.assertEqual(metadata[2], {"scope_namespace": scope})

        steps = [
            {
                "id": "chapter_1_line_1",
                "source_line": 1,
                "namespace": "main",
                "scope_namespace": "main",
                "action": "assume",
                "source_tag": "task formulation",
                "conclusion": {"mpl": "(=[x,y])"},
                "dependencies": [],
            },
            {
                "id": "chapter_1_line_2",
                "source_line": 2,
                "namespace": scope,
                "scope_namespace": scope,
                "action": "assume",
                "source_tag": "task formulation",
                "conclusion": {"mpl": "!(=[x,y])"},
                "dependencies": [],
            },
            {
                "id": "chapter_1_line_3",
                "source_line": 3,
                "namespace": "main",
                "action": "ex_falso",
                "source_tag": "contradiction",
                "conclusion": {"mpl": "(=[x,y])"},
                "dependencies": [
                    {"step": "chapter_1_line_2", "namespace": scope, "expression": {"mpl": "!(=[x,y])"}},
                    {"step": "chapter_1_line_1", "namespace": "main", "expression": {"mpl": "(=[x,y])"}},
                ],
            },
        ]
        lines, manifest = _render_chapter_steps(
            {"steps": steps, "scope_contexts": contexts, "variable_types": {"x": "element", "y": "element"}},
            "positive_contradiction_scope", {"(=[x,y])": "h_eq"}, {}, ambient_variables={"x", "y"})
        self.assertEqual(len(manifest), 3)
        proof = "\n".join(lines)
        self.assertIn("apply Classical.byContradiction", proof)
        self.assertIn("intro contradiction_assumption", proof)
        with tempfile.TemporaryDirectory(prefix="pos_contradiction_") as directory:
            path = Path(directory) / "PositiveContradiction.lean"
            lean_source = (
                "example {α : Type} (x y : α) (h_eq : x = y) : x = y := by\n"
                + proof + "\n  exact row_3\n"
            )
            path.write_text(lean_source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)],
                cwd=LEAN_PROJECT, env=lean_environment(),
                text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout)

    def test_witness_groups_and_initial_guards_collapse_coestablished_witnesses(self):
        groups_map = {("ns", "u"): ("u", "v"), ("ns", "v"): ("u", "v")}
        self.assertEqual(
            _witness_groups("ns", ("u", "v", "w", "u"), groups_map),
            [("u", "v"), ("w",)],
        )
        self.assertEqual(_witness_groups("other", ("u", "v"), None), [("u",), ("v",)])
        guards, next_index = _initial_witness_guards("ns", ("u", "v", "w"), groups_map)
        self.assertEqual(guards, {"u": "witness_guard_1", "v": "witness_guard_1", "w": "witness_guard_2"})
        self.assertEqual(next_index, 3)

    def test_scoped_multi_witness_counterexample_projection_and_lean_kernel(self):
        scope = "main_boundary_contradiction_(=[x,y])"
        contexts = [{
            "namespace": scope,
            "scope_kind": "contradiction_assumption",
            "compact": {"mpl": "(=[x,y])"},
            "template": {"mpl": "(>[]!(=[x,y])(=[x,y]))"},
        }]
        ce_expr = "!(>[u,v](=[u,x])(=[x,y]))"
        imp_expr = "(>[w](=[w,x])(=[w,y]))"
        steps = [
            {
                "id": "chapter_1_line_1",
                "source_line": 1,
                "namespace": "main",
                "scope_namespace": "main",
                "action": "assume",
                "source_tag": "task formulation",
                "conclusion": {"mpl": "(=[x,y])"},
                "dependencies": [],
            },
            {
                "id": "chapter_1_line_2",
                "source_line": 2,
                "namespace": "main",
                "scope_namespace": "main",
                "action": "assume",
                "source_tag": "task formulation",
                "conclusion": {"mpl": ce_expr},
                "dependencies": [],
            },
            {
                "id": "chapter_1_line_3",
                "source_line": 3,
                "namespace": "main",
                "scope_namespace": "main",
                "action": "assume",
                "source_tag": "task formulation",
                "conclusion": {"mpl": imp_expr},
                "dependencies": [],
            },
            {
                "id": "chapter_1_line_4",
                "source_line": 4,
                "namespace": scope,
                "scope_namespace": scope,
                "action": "scope_inherit",
                "source_tag": "zoom in",
                "conclusion": {"mpl": ce_expr},
                "dependencies": [
                    {"step": "chapter_1_line_2", "namespace": "main", "expression": {"mpl": ce_expr}},
                ],
            },
            {
                "id": "chapter_1_line_5",
                "source_line": 5,
                "namespace": scope,
                "scope_namespace": scope,
                "action": "compound_project",
                "source_tag": "disintegration",
                "conclusion": {"mpl": "(=[u,x])"},
                "dependencies": [
                    {"step": "chapter_1_line_4", "namespace": scope, "expression": {"mpl": ce_expr}},
                ],
            },
            {
                "id": "chapter_1_line_6",
                "source_line": 6,
                "namespace": scope,
                "scope_namespace": scope,
                "action": "compound_project",
                "source_tag": "disintegration",
                "conclusion": {"mpl": "!(=[x,y])"},
                "dependencies": [
                    {"step": "chapter_1_line_4", "namespace": scope, "expression": {"mpl": ce_expr}},
                ],
            },
            {
                "id": "chapter_1_line_7",
                "source_line": 7,
                "namespace": scope,
                "scope_namespace": scope,
                "action": "assume",
                "source_tag": "task formulation",
                "conclusion": {"mpl": "!(=[x,y])"},
                "dependencies": [],
            },
            {
                "id": "chapter_1_line_8",
                "source_line": 8,
                "namespace": scope,
                "scope_namespace": scope,
                "action": "implication_apply",
                "source_tag": "implication",
                "conclusion": {"mpl": "(=[u,y])"},
                "dependencies": [
                    {"step": "chapter_1_line_3", "namespace": "main", "source_kind": "local_step", "expression": {"mpl": imp_expr}},
                    {"step": "chapter_1_line_5", "namespace": scope, "source_kind": "local_step", "expression": {"mpl": "(=[u,x])"}},
                ],
            },
            {
                "id": "chapter_1_line_9",
                "source_line": 9,
                "namespace": "main",
                "action": "ex_falso",
                "source_tag": "contradiction",
                "conclusion": {"mpl": "(=[x,y])"},
                "dependencies": [
                    {"step": "chapter_1_line_6", "namespace": scope, "expression": {"mpl": "!(=[x,y])"}},
                    {"step": "chapter_1_line_1", "namespace": "main", "expression": {"mpl": "(=[x,y])"}},
                ],
            },
        ]
        variable_types = {"x": "element", "y": "element", "u": "element", "v": "element", "w": "element"}
        helper_free = _helper_free_tokens(
            {"steps": steps, "scope_contexts": contexts, "variable_types": variable_types},
            {},
        )
        self.assertEqual(helper_free, ["x", "y"])
        lines, manifest = _render_chapter_steps(
            {"steps": steps, "scope_contexts": contexts, "variable_types": variable_types},
            "scoped_multi_witness_contra",
            {"(=[x,y])": "h_eq", ce_expr: "h_ce", imp_expr: "h_imp"},
            {},
            ambient_variables={"x", "y"},
        )
        self.assertEqual(len(manifest), 9)
        proof = "\n".join(lines)
        self.assertIn("obtain ⟨u, v, scoped_witness_bundle⟩ := counterexample_exists", proof)
        self.assertIn("exact witness_guard_1.1", proof)
        self.assertIn("obtain ⟨u, v, contradiction_witness_guard_1⟩ := row_5 contradiction_assumption", proof)
        with tempfile.TemporaryDirectory(prefix="multi_wit_contra_") as directory:
            path = Path(directory) / "ScopedMultiWitnessContra.lean"
            lean_source = (
                "example {α : Type} (x y : α) (h_eq : x = y) "
                "(h_ce : ¬ (∀ (u _v : α), u = x → x = y)) "
                "(h_imp : ∀ (w : α), w = x → w = y) : x = y := by\n"
                + proof + "\n  exact row_9\n"
            )
            path.write_text(lean_source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)],
                cwd=LEAN_PROJECT, env=lean_environment(),
                text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout)

    def test_scope_inherit_from_contradiction_scope_referencing_ancestor_witness_and_lean_kernel(self):
        parent = "main_boundary_contradiction_(=[x,y])"
        child = f"{parent}_boundary_contradiction_(=[u,y])"
        grandchild = f"{child}_boundary_contradiction_(=[v,y])"
        contexts = [
            {
                "namespace": parent,
                "parent_namespace": "main",
                "scope_kind": "contradiction_assumption",
                "compact": {"mpl": "(=[x,y])"},
                "template": {"mpl": "(>[]!(=[x,y])(=[x,y]))"},
            },
            {
                "namespace": child,
                "parent_namespace": parent,
                "scope_kind": "contradiction_assumption",
                "compact": {"mpl": "(=[u,y])"},
                "template": {"mpl": "(>[]!(=[x,y])(>[u]!(=[u,y])(=[u,y])))"},
            },
            {
                "namespace": grandchild,
                "parent_namespace": child,
                "scope_kind": "contradiction_assumption",
                "compact": {"mpl": "(=[v,y])"},
                "template": {"mpl": "(>[]!(=[x,y])(>[u]!(=[u,y])(>[v]!(=[v,y])(=[v,y]))))"},
            },
        ]
        ce_expr = "!(>[u,v](=[u,v])(=[x,y]))"
        imp_expr = "(>[w1,w2](=[w1,w2])(=[w2,x]))"
        steps = [
            {
                "id": "chapter_1_line_1",
                "source_line": 1,
                "namespace": "main",
                "scope_namespace": "main",
                "action": "assume",
                "source_tag": "task formulation",
                "conclusion": {"mpl": "(=[x,y])"},
                "dependencies": [],
            },
            {
                "id": "chapter_1_line_2",
                "source_line": 2,
                "namespace": "main",
                "scope_namespace": "main",
                "action": "assume",
                "source_tag": "task formulation",
                "conclusion": {"mpl": ce_expr},
                "dependencies": [],
            },
            {
                "id": "chapter_1_line_3",
                "source_line": 3,
                "namespace": "main",
                "scope_namespace": "main",
                "action": "assume",
                "source_tag": "task formulation",
                "conclusion": {"mpl": imp_expr},
                "dependencies": [],
            },
            {
                "id": "chapter_1_line_4",
                "source_line": 4,
                "namespace": parent,
                "scope_namespace": parent,
                "action": "scope_inherit",
                "source_tag": "zoom in",
                "conclusion": {"mpl": ce_expr},
                "dependencies": [
                    {"step": "chapter_1_line_2", "namespace": "main", "expression": {"mpl": ce_expr}},
                ],
            },
            {
                "id": "chapter_1_line_5",
                "source_line": 5,
                "namespace": parent,
                "scope_namespace": parent,
                "action": "compound_project",
                "source_tag": "disintegration",
                "conclusion": {"mpl": "(=[u,v])"},
                "dependencies": [
                    {"step": "chapter_1_line_4", "namespace": parent, "expression": {"mpl": ce_expr}},
                ],
            },
            {
                "id": "chapter_1_line_6",
                "source_line": 6,
                "namespace": child,
                "scope_namespace": child,
                "action": "scope_inherit",
                "source_tag": "zoom in",
                "conclusion": {"mpl": "(=[u,v])"},
                "dependencies": [
                    {"step": "chapter_1_line_5", "namespace": parent, "expression": {"mpl": "(=[u,v])"}},
                ],
            },
            {
                "id": "chapter_1_line_7",
                "source_line": 7,
                "namespace": child,
                "scope_namespace": child,
                "action": "implication_apply",
                "source_tag": "implication",
                "conclusion": {"mpl": "(=[v,x])"},
                "dependencies": [
                    {"step": "chapter_1_line_3", "namespace": "main", "source_kind": "local_step", "expression": {"mpl": imp_expr}},
                    {"step": "chapter_1_line_6", "namespace": child, "source_kind": "local_step", "expression": {"mpl": "(=[u,v])"}},
                ],
            },
            {
                "id": "chapter_1_line_8",
                "source_line": 8,
                "namespace": grandchild,
                "scope_namespace": grandchild,
                "action": "scope_inherit",
                "source_tag": "zoom in",
                "conclusion": {"mpl": "(=[v,x])"},
                "dependencies": [
                    {"step": "chapter_1_line_7", "namespace": child, "expression": {"mpl": "(=[v,x])"}},
                ],
            },
            {
                "id": "chapter_1_line_9",
                "source_line": 9,
                "namespace": parent,
                "scope_namespace": parent,
                "action": "compound_project",
                "source_tag": "disintegration",
                "conclusion": {"mpl": "!(=[x,y])"},
                "dependencies": [
                    {"step": "chapter_1_line_4", "namespace": parent, "expression": {"mpl": ce_expr}},
                ],
            },
            {
                "id": "chapter_1_line_10",
                "source_line": 10,
                "namespace": "main",
                "action": "ex_falso",
                "source_tag": "contradiction",
                "conclusion": {"mpl": "(=[x,y])"},
                "dependencies": [
                    {"step": "chapter_1_line_9", "namespace": parent, "expression": {"mpl": "!(=[x,y])"}},
                    {"step": "chapter_1_line_1", "namespace": "main", "expression": {"mpl": "(=[x,y])"}},
                ],
            },
        ]
        variable_types = {"x": "element", "y": "element", "u": "element", "v": "element", "w1": "element", "w2": "element"}
        lines, manifest = _render_chapter_steps(
            {"steps": steps, "scope_contexts": contexts, "variable_types": variable_types},
            "scope_inherit_ancestor_witness",
            {"(=[x,y])": "h_eq", ce_expr: "h_ce", imp_expr: "h_imp"},
            {},
            ambient_variables={"x", "y"},
        )
        self.assertEqual(len(manifest), 10)
        proof = "\n".join(lines)
        self.assertIn("exact row_7 scope_premise_1 u scope_premise_2 v witness_guard_1", proof)
        self.assertNotIn("exact row_7 scope_premise_1 u scope_premise_2 u v witness_guard_1", proof)
        with tempfile.TemporaryDirectory(prefix="zoom_ancestor_wit_") as directory:
            path = Path(directory) / "ZoomAncestorWitness.lean"
            lean_source = (
                "example {α : Type} (x y : α) (h_eq : x = y) "
                "(h_ce : ¬ (∀ (u v : α), u = v → x = y)) "
                "(h_imp : ∀ (w1 w2 : α), w1 = w2 → w2 = x) : x = y := by\n"
                + proof + "\n  exact row_10\n"
            )
            path.write_text(lean_source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)],
                cwd=LEAN_PROJECT, env=lean_environment(),
                text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == "__main__":
    unittest.main()
