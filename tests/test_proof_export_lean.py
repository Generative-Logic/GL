# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Direct unit tests for the ordinary-type GL-to-Lean proof exporter."""

from __future__ import annotations

import copy
import os
import hashlib
from collections import Counter
import json
import re
import tempfile
import unittest
from pathlib import Path

from proof_export.certificate import (
    _constructed_or_definition,
    _negated_premises_last,
    _or_construction_disjuncts,
    _or_disjunct_positions,
    _chapter_certificate,
    _defined_output_totality,
    _merge_repeated_goal_expansions,
    _schema3_action_metadata,
    build_certificate,
    write_certificate,
)
from proof_export.graph import (
    Chapter,
    Dependency,
    ProofRow,
    ScopedExpression,
    TheoremRecord,
    load_theorem_records,
    parse_scoped_expression,
)
from proof_export.certificate import is_subset_implication
from proof_export.lean import (
    SOLVE_BY_ELIM_DEFAULT_DEPTH,
    _hypothesis_premise_search,
    _assert_manifest_coverage,
    _chapter_copy_sources,
    _chapter_replacements,
    _or_parent_arguments,
    _or_case_heads,
    _or_elimination_case_split,
    _context_application,
    _context_signature,
    _definition_body,
    _definition_order,
    _definition_variable_types,
    _extensionality_lemma,
    _external_reference_interfaces,
    _helper_free_tokens,
    _render_reformulated_theorem,
    _render_chapter_steps,
    _order_scope_projections,
    _render_scoped_proposition,
    _scope_entry_and_specializations,
    _scope_entry_with_guards,
    _scope_inheritance_proof,
    _scoped_dependency,
    _scoped_expression,
    lean_name,
    render_definitions,
    render_expression,
    render_gauss_theory,
    render_peano_theory,
    write_lean,
)
from proof_export.mpl import Implication, alpha_key, expression_json, iter_atoms, parse_mpl, to_mpl
from proof_export.types import (
    BINARY_RELATION,
    ELEMENT,
    SET,
    TERNARY_RELATION,
    infer_expression_variables,
    load_type_environment,
)


import run_tree

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
LEAN_FIXTURES = REPOSITORY_ROOT / "tests" / "fixtures" / "lean_certificates"
FULL_CERTIFICATE = LEAN_FIXTURES / "lean_full_65.json"
GAUSS_CERTIFICATE = LEAN_FIXTURES / "lean_gauss_main_29.json"


def _default_live_main_export() -> Path:
    """Resolve the first branch tip's connected Lean export under `files/runs/main/books/<tip>/lean_export`."""
    run_file = REPOSITORY_ROOT / "files" / "runs" / "main" / "run.json"
    if run_file.is_file():
        tips = run_tree.tips(json.loads(run_file.read_text(encoding="utf-8"))["batches"])
        if tips:
            return run_tree.book_dir(REPOSITORY_ROOT / "files/runs/main", tips[0], "main") / "lean_export"
    return REPOSITORY_ROOT / "files/runs/main/books/ENT2/lean_export"


LIVE_MAIN_EXPORT = Path(os.environ.get("GL_TEST_LEAN_EXPORT", str(_default_live_main_export())))
FTA_CERTIFICATE = LIVE_MAIN_EXPORT / "certificates/fta/certificate.json"
live_exports_present = unittest.skipUnless(
    FTA_CERTIFICATE.is_file()
    and (LIVE_MAIN_EXPORT / "GLExport/Generated/Peano.lean").is_file(),
    "No full-run Lean export on disk (run main.py with Lean installed)",
)
PEANO_CONFIG = REPOSITORY_ROOT / "files" / "runs" / "main" / "configs" / "ConfigPeano.json"
PEANO_BINARY = (
    REPOSITORY_ROOT
    / "tests"
    / "fixtures"
    / "GL_binaries"
    / "GL_binary_Peano.json"
)


class NeutralFrontendTests(unittest.TestCase):
    """Exercise graph loading, typing, certification, and stable serialization."""

    def test_explicit_citation_source_preserves_both_exported_proofs(self) -> None:
        theorem = "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(AnchorPeano[N,i0,s,+,*,i1]))"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            graph = root / "graph"
            graph.mkdir()
            (graph / "global_theorem_list.txt").write_text(
                f"{theorem}\tsingle chapter proof\t-1\n" * 2, encoding="utf-8")
            for index in range(2):
                (graph / f"{index}_single_chapter_proof.txt").write_text(
                    "(AnchorPeano[N,i0,s,+,*,i1])\tmain\ttask formulation\n", encoding="utf-8")
            selection = root / "selection.json"
            selection.write_text(json.dumps({
                "schema_version": 2, "id": "duplicate_proofs",
                "theorem_list_sha256": hashlib.sha256((graph / "global_theorem_list.txt").read_bytes()).hexdigest().upper(),
                "source_range": {"first": 0, "last": 1}, "excluded_sources": [],
                "citation_source_indices": [0],
            }), encoding="utf-8")
            certificate = build_certificate(selection, graph, PEANO_CONFIG, PEANO_BINARY)
            self.assertEqual([item["source_index"] for item in certificate["theorems"]], [0, 1])
            self.assertEqual(certificate["theorems"][0]["theorem"], certificate["theorems"][1]["theorem"])
            self.assertEqual(len(certificate["theorems"][0]["chapters"]), 1)
            self.assertEqual(len(certificate["theorems"][1]["chapters"]), 1)

    def test_synthetic_selection_builds_deterministically_without_gl(self) -> None:
        theorem = (
            "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
            "(AnchorPeano[N,i0,s,+,*,i1]))"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            graph = root / "graph"
            graph.mkdir()
            (graph / "global_theorem_list.txt").write_text(
                f"{theorem}\tsingle chapter proof\t-1\n",
                encoding="utf-8",
            )
            (graph / "0_single_chapter_proof.txt").write_text(
                "(AnchorPeano[N,i0,s,+,*,i1])\tmain\ttask formulation\n",
                encoding="utf-8",
            )
            selection = root / "selection.json"
            selection.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "theorems": [
                            {
                                "id": "synthetic_anchor_identity",
                                "name": "Synthetic anchor identity",
                                "method": "single chapter proof",
                                "self_contained": True,
                                "theorem": theorem,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            first = build_certificate(selection, graph, PEANO_CONFIG, PEANO_BINARY)
            second = build_certificate(selection, graph, PEANO_CONFIG, PEANO_BINARY)
            self.assertEqual(first, second)
            self.assertEqual(first["schema_version"], 2)
            self.assertEqual(first["theorems"][0]["chapters"][0]["steps"][0]["action"], "assume")
            first_path = root / "first.json"
            second_path = root / "second.json"
            write_certificate(first, first_path)
            write_certificate(second, second_path)
            self.assertEqual(first_path.read_bytes(), second_path.read_bytes())


def _full_certificate() -> dict[str, object]:
    """
    @brief Load the frozen acyclic Peano fixture certificate.
    @details The fixture records the excluded-pair era of the Peano corpus and
    avoids any dependency on a live GL run.
    @return Parsed schema-2 certificate.
    """

    return json.loads(FULL_CERTIFICATE.read_text(encoding="utf-8"))


def _gauss_certificate() -> dict[str, object]:
    """
    @brief Load the schema-3 Gauss main fixture certificate.
    @details The fixture includes its pinned Peano dependency closure and needs
    no processed-proof regeneration or GL execution during renderer tests.
    @return Parsed schema-3 Gauss certificate.
    """

    return json.loads(GAUSS_CERTIFICATE.read_text(encoding="utf-8"))


def _fta_certificate() -> dict[str, object]:
    """
    @brief Load the connected FTA certificate from the last complete full export.
    @details The default path is the full pipeline result. An explicit test-only
    output directory also permits replaying a captured complete proof graph.
    @return Parsed schema-3 FTA shortlist certificate.
    """

    return json.loads(FTA_CERTIFICATE.read_text(encoding="utf-8"))


class LeanOrdinaryTypeTests(unittest.TestCase):
    """Exercise the finite ordinary-type semantic encoding."""

    def test_nullary_compiled_fact_fixes_the_carrier_argument(self) -> None:
        rendered = render_expression(parse_mpl("(implication164[])"), {})
        self.assertEqual(rendered, "(gl_implication164 (α := α))")

    def test_peano_context_has_only_one_carrier_and_predicate_types(self) -> None:
        environment = load_type_environment(PEANO_CONFIG, PEANO_BINARY)
        self.assertEqual(
            environment.signatures["AnchorPeano"],
            (SET, ELEMENT, BINARY_RELATION, TERNARY_RELATION, TERNARY_RELATION, ELEMENT),
        )
        definitions = render_definitions(_full_certificate())
        self.assertIn("{α : Type u}", definitions)
        self.assertIn("(u_1 : GLSet α)", definitions)
        self.assertIn("(u_3 : GLBinaryRelation α)", definitions)
        self.assertNotIn("α → Type", definitions)
        self.assertNotIn("Sort", definitions)

    def test_typed_expression_rendering_uses_predicates_not_indexed_types(self) -> None:
        expression = parse_mpl("(>[v1](in[v1,N])(=[v1,i0]))")
        self.assertEqual(to_mpl(expression), "(>[v1](in[v1,N])(=[v1,i0]))")
        self.assertEqual(
            render_expression(
                expression,
                {"v1": ELEMENT, "N": SET, "i0": ELEMENT},
                {"N": "N", "i0": "zero"},
            ),
            "(∀ (v1 : α), ((N v1) → (v1 = zero)))",
        )

    def test_identifier_and_definition_rendering_are_deterministic(self) -> None:
        self.assertEqual(lean_name("+"), "add")
        self.assertEqual(lean_name("1"), "x_1")
        self.assertEqual(lean_name("theorem"), "glv_theorem")
        # The proof books' names: a subscript index stays, the bound mark is escaped; one name per variable.
        self.assertEqual(lean_name("a"), "a")
        self.assertEqual(lean_name("a₁"), "a₁")
        self.assertEqual(lean_name("ã"), "«ã»")
        self.assertEqual(lean_name("ã₂"), "«ã₂»")
        self.assertEqual(lean_name("P₁_copy"), "P₁_copy")
        names = ["a", "a₁", "a₂", "ã", "ã₁", "b"]
        self.assertEqual(len({lean_name(n) for n in names}), len(names))
        with self.assertRaises(AssertionError):
            lean_name("ab₁")
        body = _definition_body(
            "sample",
            {
                "category": "implication",
                "signature": [SET],
                "elements": ["(in[1,u_1])", "(=[1,1])"],
            },
            {"in": [ELEMENT, SET], "=": [ELEMENT, ELEMENT]},
        )
        self.assertEqual(body, "(∀ (x_1 : α), ((u_1 x_1) → (x_1 = x_1)))")

    def test_definition_cycles_are_rejected(self) -> None:
        with self.assertRaisesRegex(AssertionError, "cyclic GL binary definition closure"):
            _definition_order(
                {
                    "left": {"elements": ["(right[u_1])"]},
                    "right": {"elements": ["(left[u_1])"]},
                }
            )

    def test_hypothesis_premise_search_writes_the_depth_above_five_premises(self) -> None:
        five = [f"p_{index}" for index in range(1, 6)]
        self.assertEqual(
            _hypothesis_premise_search(five),
            "solve_by_elim* only [p_1, p_2, p_3, p_4, p_5]",
        )
        self.assertEqual(
            _hypothesis_premise_search(["p_1"]),
            "solve_by_elim* only [p_1]",
        )
        six = five + ["p_6"]
        self.assertEqual(
            _hypothesis_premise_search(six),
            "solve_by_elim* (maxDepth := 12) only [p_1, p_2, p_3, p_4, p_5, p_6]",
        )
        self.assertEqual(SOLVE_BY_ELIM_DEFAULT_DEPTH, 6)
        with self.assertRaises(AssertionError):
            _hypothesis_premise_search([])
        support = (
            Path(__file__).resolve().parent.parent
            / "lean_export" / "GLExport" / "ProofSupport.lean"
        ).read_text(encoding="utf-8")
        self.assertIn("import Lean.Meta.Tactic.SolveByElim\n", support)

    def test_proof_support_existence_elimination_is_explicit(self) -> None:
        source = (
            REPOSITORY_ROOT / "lean_export" / "GLExport" / "ProofSupport.lean"
        ).read_text(encoding="utf-8")
        self.assertNotIn("grind", source)
        self.assertIn("apply Classical.byContradiction", source)
        self.assertIn("exact ⟨value, p_value, q_value⟩", source)

    def test_proof_support_or_bridge_is_explicit(self) -> None:
        source = (
            REPOSITORY_ROOT / "lean_export" / "GLExport" / "ProofSupport.lean"
        ).read_text(encoding="utf-8")
        self.assertIn("theorem orIffNotAndNot", source)
        self.assertIn("cases disjunction with", source)
        self.assertIn("no_disjunction (Or.inr right_value)", source)
        self.assertNotIn("grind", source)

    def test_proof_support_extensionality_is_explicit(self) -> None:
        source = (
            REPOSITORY_ROOT / "lean_export" / "GLExport" / "ProofSupport.lean"
        ).read_text(encoding="utf-8")
        for lemma in (
            "setEqIffSubsets",
            "binaryRelationEqIffSubsets",
            "ternaryRelationEqIffSubsets",
        ):
            self.assertIn(f"theorem {lemma}", source)
        self.assertIn("exact propext ⟨subsets.1 x, subsets.2 x⟩", source)
        self.assertIn("exact propext ⟨subsets.1 x y z, subsets.2 x y z⟩", source)
        self.assertNotIn("grind", source)

    def test_equality_is_typed_per_occurrence(self) -> None:
        signatures = {"tset": (SET,), "tel": (ELEMENT,), "=": (ELEMENT, ELEMENT)}
        expressions = [
            parse_mpl("(&(tset[A])(=[A,B]))"),
            parse_mpl("(=[x,y])"),
            parse_mpl("(tel[z])"),
        ]
        self.assertEqual(
            infer_expression_variables(expressions, signatures),
            {"A": SET, "B": SET, "x": ELEMENT, "y": ELEMENT, "z": ELEMENT},
        )
        with self.assertRaisesRegex(AssertionError, "GL type conflict"):
            infer_expression_variables(
                [parse_mpl("(&(tset[A])(&(=[A,b])(tel[b])))")], signatures)

    def test_fixed_types_constrain_tokens_bound_outside(self) -> None:
        signatures = {"tset": (SET,), "tel": (ELEMENT,), "=": (ELEMENT, ELEMENT)}
        # A token only `=` joins takes the type known for its partner outside
        # the expression instead of the element default.
        self.assertEqual(
            infer_expression_variables(
                [parse_mpl("(=[x,A])")], signatures, {"A": SET, "unused": ELEMENT}),
            {"A": SET, "x": SET},
        )
        with self.assertRaisesRegex(AssertionError, "GL type conflict"):
            infer_expression_variables([parse_mpl("(tel[A])")], signatures, {"A": SET})

    def test_signatures_type_a_binder_from_its_own_implication(self) -> None:
        signatures = {"in": [ELEMENT, SET], "in2": [ELEMENT, ELEMENT, BINARY_RELATION]}
        # The chapter's V2 is a set; the cited closed implication binds its own
        # V2 as a relation and must not borrow the chapter's type.
        chapter_types = {"V2": SET, "v1": ELEMENT}
        closed = parse_mpl("(>[V2,v1](in2[v1,v1,V2])(in2[v1,v1,V2]))")
        self.assertEqual(
            render_expression(closed, chapter_types, signatures=signatures),
            "(∀ (V2 : GLBinaryRelation α) (v1 : α), "
            "((V2 v1 v1) → (V2 v1 v1)))",
        )
        self.assertEqual(
            render_expression(closed, chapter_types),
            "(∀ (V2 : GLSet α) (v1 : α), ((V2 v1 v1) → (V2 v1 v1)))",
        )
        # A binder with no atom in its implication keeps its name's type.
        wrapper = parse_mpl("(>[V2,x](in[x,S])(in[x,S]))")
        self.assertEqual(
            render_expression(wrapper, {"V2": SET, "S": SET}, signatures=signatures),
            "(∀ (V2 : GLSet α) (x : α), ((S x) → (S x)))",
        )

    def test_definition_variables_type_equality_per_occurrence(self) -> None:
        entry = {
            "category": "implication",
            "signature": [SET, SET],
            "elements": ["(in[1,u_1])", "(=[u_2,3])", "(=[1,4])"],
        }
        self.assertEqual(
            _definition_variable_types(entry, {"in": [ELEMENT, SET]}),
            {"u_1": SET, "u_2": SET, "1": ELEMENT, "3": SET, "4": ELEMENT},
        )
        with self.assertRaisesRegex(AssertionError, "GL type conflict"):
            _definition_variable_types(
                {"category": "and", "signature": [SET, ELEMENT],
                 "elements": ["(=[u_1,u_2])"]},
                {},
            )

    def test_type_environment_types_equality_per_occurrence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.json"
            binary = root / "binary.json"
            config.write_text(json.dumps({
                "in": {"arity": 2, "definition_sets": {
                    "1": ["(1)", True], "2": ["P(1)", True]}},
                "=": {"arity": 2, "definition_sets": {
                    "1": ["(1)", True], "2": ["(1)", True]}},
            }), encoding="utf-8")
            binary.write_text(json.dumps({
                "sameSets": {
                    "arity": 2, "category": "implication",
                    "signature": "(sameSets[u_1,u_2])",
                    "elements": ["(in[1,u_1])", "(=[u_1,u_2])"],
                },
                "sameElements": {
                    "arity": 2, "category": "implication",
                    "signature": "(sameElements[u_1,u_2])",
                    "elements": ["(=[u_1,u_2])", "(=[u_2,u_1])"],
                },
            }), encoding="utf-8")
            environment = load_type_environment(
                config, binary, root="sameSets", extra_roots=("sameElements",))
        self.assertEqual(environment.signatures["sameSets"], (SET, SET))
        self.assertEqual(environment.signatures["sameElements"], (ELEMENT, ELEMENT))
        self.assertEqual(environment.signatures["="], (ELEMENT, ELEMENT))

    def test_subset_implications_are_recognized(self) -> None:
        def entry(elements: list[str], category: str = "implication") -> dict:
            return {
                "category": category,
                "signature": "(subset[u_1,u_2])",
                "elements": elements,
            }

        self.assertTrue(is_subset_implication(entry(["(in[1,u_1])", "(in[1,u_2])"])))
        self.assertTrue(is_subset_implication(entry(["(in2[1,2,u_1])", "(in2[1,2,u_2])"])))
        self.assertTrue(is_subset_implication(
            entry(["(in3[1,2,3,u_1])", "(in3[1,2,3,u_2])"])))
        self.assertFalse(is_subset_implication(entry(["(in[1,u_2])", "(in[1,u_1])"])))
        self.assertFalse(is_subset_implication(entry(["(in[1,u_1])", "(in[2,u_2])"])))
        self.assertFalse(is_subset_implication(entry(["(in2[1,1,u_1])", "(in2[1,1,u_2])"])))
        self.assertFalse(is_subset_implication(
            entry(["(in[1,u_1])", "(in[1,u_2])"], category="and")))

    def test_extensionality_lemma_matches_the_equality_type(self) -> None:
        equality = parse_mpl("(=[A,B])")
        self.assertEqual(
            _extensionality_lemma(equality, {"A": SET, "B": SET}),
            "GLExport.setEqIffSubsets",
        )
        self.assertEqual(
            _extensionality_lemma(equality, {"A": BINARY_RELATION, "B": BINARY_RELATION}),
            "GLExport.binaryRelationEqIffSubsets",
        )
        self.assertEqual(
            _extensionality_lemma(equality, {"A": TERNARY_RELATION, "B": TERNARY_RELATION}),
            "GLExport.ternaryRelationEqIffSubsets",
        )
        with self.assertRaisesRegex(AssertionError, "no extensionality"):
            _extensionality_lemma(equality, {"A": ELEMENT, "B": ELEMENT})
        with self.assertRaisesRegex(AssertionError, "typed equality joins"):
            _extensionality_lemma(equality, {"A": SET, "B": ELEMENT})

    def test_helper_free_tokens_prefer_original_over_copy_alias(self) -> None:
        chapter = {
            "steps": [
                {
                    "action": "task_formulation",
                    "conclusion": {"mpl": "(=[v1,v1_copy])"},
                    "dependencies": [],
                }
            ],
            "variable_types": {"v1": ELEMENT, "v1_copy": ELEMENT},
        }
        self.assertEqual(
            _helper_free_tokens(chapter, {"v1_copy": "v1"}),
            ["v1"],
        )

    def test_helper_free_tokens_prefer_original_over_twin_predecessor_alias(self) -> None:
        # rec2 sorts before v9, yet the source is kept and the alias dropped.
        chapter = {
            "steps": [
                {
                    "action": "task_formulation",
                    "conclusion": {"mpl": "(=[v9,rec2])"},
                    "dependencies": [],
                }
            ],
            "variable_types": {"v9": ELEMENT, "rec2": ELEMENT},
        }
        self.assertEqual(
            _helper_free_tokens(chapter, {"rec2": "v9"}),
            ["v9"],
        )

    def test_chapter_replacements_render_copy_aliases_as_their_source(self) -> None:
        def alias_step(source: str, alias: str) -> dict[str, object]:
            return {"action": "variable_alias",
                    "variable_alias": {"source": source, "alias": alias}}

        replacements = _chapter_replacements(
            {"steps": [alias_step("v1", "v1_copy"), alias_step("v9", "rec2")]})
        self.assertEqual(replacements["v1_copy"], lean_name("v1"))
        self.assertEqual(replacements["rec2"], lean_name("v9"))
        with self.assertRaises(AssertionError):
            _chapter_replacements({"steps": [alias_step("v9", "rec3")]})

    def test_chapter_copy_sources_map_each_copy_to_its_first_source(self) -> None:
        def alias_step(source: str, alias: str) -> dict[str, object]:
            return {"action": "variable_alias",
                    "variable_alias": {"source": source, "alias": alias}}

        sources = _chapter_copy_sources({"steps": [
            {"action": "assume"},
            alias_step("v1", "v1_copy"),
            alias_step("v1_copy", "v1_copy_copy"),
            alias_step("v11", "rec2"),
        ]})
        self.assertEqual(sources, {"v1_copy": "v1", "v1_copy_copy": "v1", "rec2": "v11"})
        self.assertEqual(_chapter_copy_sources({"steps": [{"action": "assume"}]}), {})
        # One name cannot copy two sources, and a copy cannot copy itself.
        with self.assertRaises(AssertionError):
            _chapter_copy_sources({"steps": [alias_step("v1", "rec2"), alias_step("v2", "rec2")]})
        with self.assertRaises(AssertionError):
            _chapter_copy_sources({"steps": [alias_step("v1", "v1_copy"),
                                             alias_step("v1_copy", "v1")]})

    def test_helper_free_tokens_drop_a_copy_of_an_existence_witness(self) -> None:
        # rec2 copies the case witness q, which an existence projection binds:
        # neither is a parameter of the helper, although rec2 occurs free.
        existence = "!(>[q](in[q,N])!(in2[q,v3,s]))"
        chapter = {
            "steps": [
                {"id": "chapter_1_line_4", "action": "definition_expand",
                 "conclusion": {"mpl": existence}, "dependencies": []},
                {"id": "chapter_1_line_3", "action": "compound_project",
                 "conclusion": {"mpl": "(in2[q,v3,s])"},
                 "dependencies": [{"step": "chapter_1_line_4", "expression": {"mpl": existence}}]},
                {"id": "chapter_1_line_2", "action": "variable_alias",
                 "variable_alias": {"source": "q", "alias": "rec2"},
                 "conclusion": {"mpl": "(=[q,rec2])"}, "dependencies": []},
                {"id": "chapter_1_line_1", "action": "equality_substitute",
                 "conclusion": {"mpl": "(in2[rec2,v3,s])"}, "dependencies": []},
            ],
            "variable_types": {"q": ELEMENT, "rec2": ELEMENT, "v3": ELEMENT},
        }
        self.assertEqual(_helper_free_tokens(chapter, _chapter_replacements(chapter)), ["v3"])

    def test_helper_free_tokens_skip_integration_goal_marker_slots(self) -> None:
        # The zero chapter of G3 states a flattened rule as its compact and
        # cites the goal marker `bezEq[...,v1,v18,v2,v19]`: the open witness
        # slots v18 and v19 are bound by the rule, never helper parameters.
        chapter = {
            "steps": [
                {
                    "action": "reformulation_for_integration_flattened",
                    "conclusion": {"mpl": "(implication7[N,v1,*,v2,i1,+])"},
                    "dependencies": [
                        {
                            "expression": {
                                "mpl": "(bezEq[N,+,*,i1,v1,v18,v2,v19])",
                                "proof_scope": "integration_goal",
                            },
                        },
                    ],
                },
                {
                    "action": "task_formulation",
                    "conclusion": {"mpl": "(in[v1,N])"},
                    "dependencies": [
                        {
                            "expression": {
                                "mpl": "(in[v2,N])",
                                "proof_scope": "ordinary",
                            },
                        },
                    ],
                },
            ],
            "variable_types": {"v1": ELEMENT, "v2": ELEMENT, "v18": ELEMENT, "v19": ELEMENT},
        }
        self.assertEqual(_helper_free_tokens(chapter, {}), ["v1", "v2"])


class OrParentArgumentTests(unittest.TestCase):
    """Apply a constructed OR's first parent in its own premise order."""

    LAYERS = [["n", "or_parent_premise_1"], ["M", "or_parent_premise_2"],
              ["x", "or_parent_premise_3"]]

    def test_without_a_record_every_layer_precedes_every_case(self) -> None:
        self.assertEqual(_or_parent_arguments(self.LAYERS, 1, None), [
            "n", "or_parent_premise_1", "M", "or_parent_premise_2",
            "x", "or_parent_premise_3", "or_case_1"])

    def test_a_recorded_case_takes_its_place_between_layers(self) -> None:
        order = [["premise", 0], ["premise", 1], ["case", 1], ["premise", 2]]
        self.assertEqual(_or_parent_arguments(self.LAYERS, 1, order), [
            "n", "or_parent_premise_1", "M", "or_parent_premise_2",
            "or_case_1", "x", "or_parent_premise_3"])

    def test_reordered_layers_or_missing_cases_are_rejected(self) -> None:
        for order in ([["premise", 1], ["premise", 0], ["premise", 2], ["case", 1]],
                      [["premise", 0], ["premise", 1], ["premise", 2]],
                      [["premise", 0], ["case", 1], ["premise", 1], ["case", 1], ["premise", 2]]):
            with self.subTest(order=order), self.assertRaises(AssertionError):
                _or_parent_arguments(self.LAYERS, 1, order)

    def test_a_binder_named_before_its_case_precedes_the_layer_proof(self) -> None:
        # The parent binds x at its negated premise; the theorem binds it at
        # its third layer.
        order = [["premise", 0], ["premise", 1], ["binder", [2, 0]], ["case", 1], ["proof", 2]]
        self.assertEqual(_or_parent_arguments(self.LAYERS, 1, order), [
            "n", "or_parent_premise_1", "M", "or_parent_premise_2",
            "x", "or_case_1", "or_parent_premise_3"])

    def test_binders_named_twice_or_not_at_all_are_rejected(self) -> None:
        for order in ([["premise", 0], ["premise", 1], ["case", 1], ["proof", 2]],
                      [["premise", 0], ["binder", [1, 0]], ["premise", 1], ["case", 1], ["premise", 2]]):
            with self.subTest(order=order), self.assertRaises(AssertionError):
                _or_parent_arguments(self.LAYERS, 1, order)


class NegatedPremisesLastTests(unittest.TestCase):
    """The prover's reshuffle of an or parent, on parsed layers."""

    @staticmethod
    def _layers(expression: str) -> list[tuple[list[str], object]]:
        layers = []
        cursor = parse_mpl(expression)
        while isinstance(cursor, Implication):
            layers.append((list(cursor.bound_variables), cursor.premise))
            cursor = cursor.conclusion
        return layers

    def test_an_ordered_chain_keeps_its_order(self) -> None:
        layers = self._layers(
            "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
            "(>[x](in[x,N])(>[]!(=[i0,x])(preorder[N,+,i1,x]))))")
        self.assertEqual(_negated_premises_last(layers),
                         ([0, 1, 2], [["N", "i0", "s", "+", "*", "i1"], ["x"], []]))

    def test_a_negated_premise_moves_last_and_its_binder_to_the_first_use(self) -> None:
        layers = self._layers(
            "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
            "(>[x]!(=[i1,x])(>[](preorder[N,+,i1,x])(preorder[N,+,i0,x]))))")
        self.assertEqual(_negated_premises_last(layers),
                         ([0, 2, 1], [["N", "i0", "s", "+", "*", "i1"], ["x"], []]))


class OrEliminationCaseSplitTests(unittest.TestCase):
    """Render an or elimination by cases on totality, typing its variables from in2 or in3 premises."""

    ANCHOR = "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
    BINARIES = {
        "AnchorFTA": {"signature": ["set", "element", "binary_relation", "ternary_relation", "ternary_relation",
                                    "element", "element", "binary_relation"], "category": "and",
                      "elements": ["(NaturalNumbers[u_1,u_2,u_3,u_4,u_5])", "(in2[u_2,u_6,u_3])",
                                   "(in2[u_6,u_7,u_3])", "(identity[u_1,u_8])"]},
        "NaturalNumbers": {"signature": ["set", "element", "binary_relation", "ternary_relation", "ternary_relation"], "category": "and",
                           "elements": ["(in[u_2,u_1])", "(fXY[u_3,u_1,u_1])", "(fXYZ[u_4,u_1,u_1,u_1])",
                                        "(fXYZ[u_5,u_1,u_1,u_1])"]},
        "fXYZ": {"signature": ["ternary_relation", "set", "set", "set"], "category": "and",
                 "elements": ["(implication11[u_1,u_2])", "(implication12[u_1,u_3])", "(implication13[u_1,u_4])",
                              "(implication18[u_2,u_3,u_4,u_1])"]},
        "implication11": {"elements": ["(in3[1,2,3,u_1])", "(in[1,u_2])"]},
        "implication12": {"elements": ["(in3[1,2,3,u_1])", "(in[2,u_2])"]},
        "implication13": {"elements": ["(in3[1,2,3,u_1])", "(in[3,u_2])"]},
        "implication18": {"elements": ["(in[1,u_1])"]},
        "fXY": {"signature": ["binary_relation", "set", "set"], "category": "and",
                "elements": ["(implication0[u_1,u_2])", "(implication1[u_1,u_3])",
                             "(implication6[u_2,u_3,u_1])", "(implication7[u_2,u_1])"]},
        "implication0": {"elements": ["(in2[1,2,u_1])", "(in[1,u_2])"]},
        "implication1": {"elements": ["(in2[1,2,u_1])", "(in[2,u_2])"]},
        "implication6": {"elements": ["(in[1,u_1])", "(existence0[u_2,1,u_3])"]},
        "implication7": {"elements": ["(in[1,u_1])", "(in2[1,2,u_2])", "(in2[1,3,u_2])", "(=[2,3])"]},
        "or12": {"signature": ["set", "ternary_relation", "element", "element"], "category": "or",
                 "elements": ["(preorder[u_1,u_2,u_3,u_4])", "(preorder[u_1,u_2,u_4,u_3])"]},
        "or8": {"signature": ["element", "element", "set", "ternary_relation"], "category": "or",
                "elements": ["(=[u_1,u_2])", "(strictOrder[u_3,u_4,u_1,u_2])"]},
        "or20": {"signature": ["set", "ternary_relation", "element", "element", "element"], "category": "or",
                 "elements": ["(preorder[u_1,u_2,u_3,u_4])", "!(=[u_5,u_3])"]},
        "or21": {"signature": ["element", "element", "set", "ternary_relation"], "category": "or",
                 "elements": ["(=[u_1,u_2])", "(preorder[u_3,u_4,u_1,u_2])"]},
    }

    def citations(self, merged, guard_a, guard_b, head):
        variant = lambda guard: parse_mpl(self.ANCHOR + f"(>[w1,w2,w3](in3[w1,w2,w3,+])(>[]({guard})({head}))))")
        license_ = parse_mpl(self.ANCHOR + "(>[w1](in[w1,N])(>[w2](in[w2,N])(or12[N,+,w1,w2]))))")
        return parse_mpl(self.ANCHOR + merged + ")"), [variant(guard_a), variant(guard_b), license_]

    def test_totality_split_types_both_variables_and_closes_each_case(self) -> None:
        merged, citations = self.citations("(>[v1,v2,v3](in3[v1,v2,v3,+])(preorder[N,+,v1,v3]))",
                                           "preorder[N,+,w2,w3]", "preorder[N,+,w3,w2]", "preorder[N,+,w1,w3]")
        lines = _or_elimination_case_split(merged, citations, "or12", self.BINARIES, {})
        self.assertEqual(lines, [
            "    classical",
            "    intro v1", "    intro v2", "    intro v3", "    intro or_elimination_premise_1",
            "    have or_elim_naturals : gl_NaturalNumbers N zero succ add mul := anchor.1.1.1",
            "    have or_elim_structure_add : gl_fXYZ add N N N := or_elim_naturals.1.2",
            "    have or_elim_structure_add_slot_2 : gl_implication12 add N := or_elim_structure_add.1.1.2",
            "    have or_elim_typing_v2 : N v2 := or_elim_structure_add_slot_2 v1 v2 v3 or_elimination_premise_1",
            "    have or_elim_structure_add_slot_3 : gl_implication13 add N := or_elim_structure_add.1.2",
            "    have or_elim_typing_v3 : N v3 := or_elim_structure_add_slot_3 v1 v2 v3 or_elimination_premise_1",
            "    have or_elim_cases := or_elim_parent_3 v2 or_elim_typing_v2 v3 or_elim_typing_v3",
            "    simp only [gl_or12] at or_elim_cases",
            "    rcases or_elim_cases with or_case_1 | or_case_2",
            "    · exact or_elim_parent_1 v1 v2 v3 or_elimination_premise_1 or_case_1",
            "    · exact or_elim_parent_2 v1 v2 v3 or_elimination_premise_1 or_case_2",
        ])

    def test_successor_premise_types_both_variables(self) -> None:
        # A13's s(a) = b => a != b: the merged theorem's only premise is the
        # successor in2[v1,v2,s], so both variables of the totality or are
        # typed through the fXY structure of s.
        merged = parse_mpl(self.ANCHOR + "(>[v1,v2](in2[v1,v2,s])!(=[v1,v2])))")
        variant = lambda guard: parse_mpl(self.ANCHOR + f"(>[w1,w2](in2[w1,w2,s])(>[]({guard})!(=[w1,w2]))))")
        license_ = parse_mpl(self.ANCHOR + "(>[w1](in[w1,N])(>[w2](in[w2,N])(or12[N,+,w1,w2]))))")
        lines = _or_elimination_case_split(
            merged, [variant("preorder[N,+,w1,w2]"), variant("preorder[N,+,w2,w1]"), license_],
            "or12", self.BINARIES, {})
        self.assertEqual(lines, [
            "    classical",
            "    intro v1", "    intro v2", "    intro or_elimination_premise_1",
            "    have or_elim_naturals : gl_NaturalNumbers N zero succ add mul := anchor.1.1.1",
            "    have or_elim_structure_succ : gl_fXY succ N N := or_elim_naturals.1.1.2",
            "    have or_elim_structure_succ_slot_1 : gl_implication0 succ N := or_elim_structure_succ.1.1.1",
            "    have or_elim_typing_v1 : N v1 := or_elim_structure_succ_slot_1 v1 v2 or_elimination_premise_1",
            "    have or_elim_structure_succ_slot_2 : gl_implication1 succ N := or_elim_structure_succ.1.1.2",
            "    have or_elim_typing_v2 : N v2 := or_elim_structure_succ_slot_2 v1 v2 or_elimination_premise_1",
            "    have or_elim_cases := or_elim_parent_3 v1 or_elim_typing_v1 v2 or_elim_typing_v2",
            "    simp only [gl_or12] at or_elim_cases",
            "    rcases or_elim_cases with or_case_1 | or_case_2",
            "    · exact or_elim_parent_1 v1 v2 or_elimination_premise_1 or_case_1",
            "    · exact or_elim_parent_2 v1 v2 or_elimination_premise_1 or_case_2",
        ])

    def test_guard_order_sets_the_or_instantiation(self) -> None:
        merged, citations = self.citations("(>[v1,v2,v3](in3[v1,v2,v3,+])(preorder[N,+,v1,v3]))",
                                           "preorder[N,+,w3,w2]", "preorder[N,+,w2,w3]", "preorder[N,+,w1,w3]")
        lines = _or_elimination_case_split(merged, citations, "or12", self.BINARIES, {})
        self.assertEqual(lines[-5], "    have or_elim_cases := or_elim_parent_3 v3 or_elim_typing_v3 v2 or_elim_typing_v2")
        self.assertEqual(lines[-2:], ["    · exact or_elim_parent_1 v1 v2 v3 or_elimination_premise_1 or_case_1",
                                      "    · exact or_elim_parent_2 v1 v2 v3 or_elimination_premise_1 or_case_2"])

    def test_asymmetric_or_swaps_the_cases(self) -> None:
        merged = parse_mpl(self.ANCHOR + "(>[v1,v2,v3](in3[v1,v2,v3,+])(preorder[N,+,v1,v3])))")
        variant = lambda guard: parse_mpl(
            self.ANCHOR + f"(>[w1,w2,w3](in3[w1,w2,w3,+])(>[]({guard})(preorder[N,+,w1,w3]))))")
        license_ = parse_mpl(self.ANCHOR + "(>[w1](in[w1,N])(>[w2](in[w2,N])(or8[w1,w2,N,+]))))")
        lines = _or_elimination_case_split(
            merged, [variant("strictOrder[N,+,w2,w3]"), variant("=[w2,w3]"), license_], "or8", self.BINARIES, {})
        self.assertEqual(lines[-5], "    have or_elim_cases := or_elim_parent_3 v2 or_elim_typing_v2 v3 or_elim_typing_v3")
        self.assertEqual(lines[-4], "    simp only [gl_or8] at or_elim_cases")
        self.assertEqual(lines[-2:], ["    · exact or_elim_parent_2 v1 v2 v3 or_elimination_premise_1 or_case_1",
                                      "    · exact or_elim_parent_1 v1 v2 v3 or_elimination_premise_1 or_case_2"])

    def test_or_premise_without_a_typing_source_asserts(self) -> None:
        merged = parse_mpl(self.ANCHOR + "(>[v1,v2,v3](in3[v1,v2,v3,+])(preorder[N,+,v1,v3])))")
        variant = lambda guard: parse_mpl(
            self.ANCHOR + f"(>[w1,w2,w3](in3[w1,w2,w3,+])(>[]({guard})(preorder[N,+,w1,w3]))))")
        license_ = parse_mpl(self.ANCHOR + "(>[w1](in[w1,N])(>[w2](in2[w2,w1,s])(or12[N,+,w1,w2]))))")
        with self.assertRaises(AssertionError):
            _or_elimination_case_split(merged, [variant("preorder[N,+,w2,w3]"), variant("preorder[N,+,w3,w2]"),
                                                license_], "or12", self.BINARIES, {})

    def typed_merge_citations(self):
        # The 2026-11-12 FTA1 merge of x != m, m <= x => 0 <= m and
        # x != m, x <= m => 0 <= m over totality: no shared premise types x
        # or m, so the merged theorem states both typings in the guard's
        # place (D-684).
        variant = lambda guard: parse_mpl(
            self.ANCHOR + f"(>[w1,w2]!(=[w1,w2])(>[]({guard})(preorder[N,+,i0,w2]))))")
        license_ = parse_mpl(self.ANCHOR + "(>[w1](in[w1,N])(>[w2](in[w2,N])(or12[N,+,w1,w2]))))")
        return [variant("preorder[N,+,w2,w1]"), variant("preorder[N,+,w1,w2]"), license_]

    def test_stated_typings_discharge_the_or_premises(self) -> None:
        merged = parse_mpl(self.ANCHOR + "(>[v1,v2]!(=[v1,v2])(>[](in[v2,N])(>[](in[v1,N])(preorder[N,+,i0,v2])))))")
        lines = _or_elimination_case_split(merged, self.typed_merge_citations(), "or12", self.BINARIES, {})
        self.assertEqual(lines, [
            "    classical",
            "    intro v1", "    intro v2", "    intro or_elimination_premise_1",
            "    intro or_elimination_premise_2", "    intro or_elimination_premise_3",
            "    have or_elim_cases := or_elim_parent_3 v2 or_elimination_premise_2 v1 or_elimination_premise_3",
            "    simp only [gl_or12] at or_elim_cases",
            "    rcases or_elim_cases with or_case_1 | or_case_2",
            "    · exact or_elim_parent_1 v1 v2 or_elimination_premise_1 or_case_1",
            "    · exact or_elim_parent_2 v1 v2 or_elimination_premise_1 or_case_2",
        ])

    def test_merged_premise_past_the_shared_ones_that_is_no_typing_asserts(self) -> None:
        merged = parse_mpl(self.ANCHOR + "(>[v1,v2]!(=[v1,v2])(>[](preorder[N,+,v1,v2])(preorder[N,+,i0,v2]))))")
        with self.assertRaises(AssertionError):
            _or_elimination_case_split(merged, self.typed_merge_citations(), "or12", self.BINARIES, {})

    def test_leaves_that_are_not_the_guards_assert(self) -> None:
        merged, citations = self.citations("(>[v1,v2,v3](in3[v1,v2,v3,+])(preorder[N,+,v1,v3]))",
                                           "preorder[N,+,w2,w3]", "preorder[N,+,w1,w3]", "preorder[N,+,w1,w3]")
        with self.assertRaises(AssertionError):
            _or_elimination_case_split(merged, citations, "or12", self.BINARIES, {})

    def test_case_heads_select_the_renderer(self) -> None:
        self.assertEqual(_or_case_heads(self.BINARIES, {"or_definition_head": "or12"}), {"preorder"})
        self.assertEqual(_or_case_heads(self.BINARIES, {"or_definition_head": "or8"}), {"=", "strictOrder"})
        # Only the positive or over an equality and a preorder takes the dedicated proof.
        self.assertEqual(_or_case_heads(self.BINARIES, {"or_definition_head": "or21"}), {"=", "preorder"})
        self.assertEqual(_or_case_heads(self.BINARIES, {"or_definition_head": "or20"}), {"preorder", "!="})
        with self.assertRaises(AssertionError):
            _or_case_heads(self.BINARIES, {"or_definition_head": "fXYZ"})


class ConstructedOrDefinitionTests(unittest.TestCase):
    """Reconstruct OR operators from processed rows, negated disjuncts included."""

    @staticmethod
    def _or_theorem_record(head: str, parent_a: str, parent_b: str) -> TheoremRecord:
        """
        @brief Build a minimal one-row OR theorem record from MPL strings.
        @details Mirrors the processed-graph shape: one chapter, one
        ``or theorem`` row citing the two parent theorems.
        @param head Constructed OR theorem MPL.
        @param parent_a First cited parent theorem MPL.
        @param parent_b Second cited parent (companion) theorem MPL.
        @return Parsed theorem record with method ``or theorem``.
        """

        row = ProofRow(
            1,
            parse_scoped_expression(head),
            "main",
            "or theorem",
            (
                Dependency(parse_scoped_expression(parent_a), "main"),
                Dependency(parse_scoped_expression(parent_b), "main"),
            ),
        )
        chapter = Chapter(Path("0_or_theorem.txt"), 0, "or_theorem", (row,))
        return TheoremRecord(
            0,
            parse_scoped_expression(head).expression,
            "or theorem",
            "-1",
            (chapter,),
        )

    def test_negated_disjunct_keeps_polarity(self) -> None:
        # The live Peano or0 pair: second disjunct is NEGATED, so the
        # companion's premise is the double-negation-cancelled PLAIN atom.
        # A blind negation-node requirement rejects exactly this shape.
        head = (
            "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
            "(>[v1,v2](in2[v1,v2,s])(>[v3,v4](in2[v3,v4,s])(or0[v2,v4,v1,v3]))))"
        )
        parent_a = (
            "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
            "(>[w1,w2](in2[w1,w2,s])(>[w3,w4](in2[w3,w4,s])"
            "(>[]!(=[w2,w4])!(=[w1,w3])))))"
        )
        parent_b = (
            "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
            "(>[w1,w2](in2[w1,w2,s])(>[w3,w4](in2[w3,w4,s])"
            "(>[](=[w1,w3])(=[w2,w4])))))"
        )
        definition = _constructed_or_definition(
            self._or_theorem_record(head, parent_a, parent_b), {}, {}
        )
        self.assertEqual(definition["head"], "or0")
        self.assertEqual(definition["elements"], ["(=[u_1,u_2])", "!(=[u_3,u_4])"])
        self.assertEqual(definition["signature"], "(or0[u_1,u_2,u_3,u_4])")

    def test_positive_disjuncts_still_reconstruct(self) -> None:
        # All-positive binary OR: both parents carry literal negation premises.
        head = (
            "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
            "(>[v1](in[v1,N])(or1[v1,i0,s])))"
        )
        parent_a = (
            "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
            "(>[w1](in[w1,N])(>[]!(=[w1,i0])(in2[i0,w1,s]))))"
        )
        parent_b = (
            "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
            "(>[w1](in[w1,N])(>[]!(in2[i0,w1,s])(=[w1,i0]))))"
        )
        definition = _constructed_or_definition(
            self._or_theorem_record(head, parent_a, parent_b), {}, {}
        )
        self.assertEqual(definition["head"], "or1")
        self.assertEqual(
            definition["elements"], ["(=[u_1,u_2])", "(in2[u_2,u_1,u_3])"]
        )

    # One operator per canonical body: GL's or1 stores the disjuncts the other
    # way round, so the theorem names it with its arguments in that order.
    PERMUTED_HEAD = (
        "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
        "(>[v1](in[v1,N])(or1[i0,v1,s])))"
    )
    PERMUTED_PARENTS = (
        "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
        "(>[w1](in[w1,N])(>[]!(=[w1,i0])(in2[i0,w1,s]))))",
        "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
        "(>[w1](in[w1,N])(>[]!(in2[i0,w1,s])(=[w1,i0]))))",
    )
    STORED_OR1 = {
        "category": "or",
        "elements": ["(in2[u_1,u_2,u_3])", "(=[u_2,u_1])"],
        "signature": "(or1[u_1,u_2,u_3])",
    }

    def test_construction_disjuncts_follow_the_source_parent(self) -> None:
        record = self._or_theorem_record(self.PERMUTED_HEAD, *self.PERMUTED_PARENTS)
        or_atom, disjuncts, order = _or_construction_disjuncts(
            record.expression, record.chapters[0].rows[0]
        )
        self.assertEqual(or_atom.head, "or1")
        self.assertEqual(or_atom.arguments, ("i0", "v1", "s"))
        self.assertEqual([to_mpl(item) for item in disjuncts], ["(=[v1,i0])", "(in2[i0,v1,s])"])
        self.assertEqual(order, [["premise", 0], ["case", 1]])

    # FTA2 row 10: the folded premise !(hasMinimum[...]) stands before the
    # shared premise that binds x; the head switch places the companion's
    # new premise after that binder.
    REORDERED_HEAD = (
        "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
        "(>[v1](in[v1,N])(>[V1](subset[V1,N])(>[v2](in[v2,V1])(or17[N,+,V1,v2,v1])))))"
    )
    REORDERED_PARENTS = (
        "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
        "(>[w1](in[w1,N])(>[W1](subset[W1,N])(>[]!(hasMinimum[N,+,W1])"
        "(>[w2](in[w2,W1])!(preorder[N,+,w2,w1]))))))",
        "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
        "(>[w1](in[w1,N])(>[W1](subset[W1,N])(>[w2](in[w2,W1])"
        "(>[](preorder[N,+,w2,w1])(hasMinimum[N,+,W1]))))))",
    )

    def test_a_folded_premise_before_a_shared_premise_keeps_its_place(self) -> None:
        record = self._or_theorem_record(self.REORDERED_HEAD, *self.REORDERED_PARENTS)
        or_atom, disjuncts, order = _or_construction_disjuncts(
            record.expression, record.chapters[0].rows[0]
        )
        self.assertEqual(or_atom.head, "or17")
        self.assertEqual([to_mpl(item) for item in disjuncts],
                         ["(hasMinimum[N,+,V1])", "!(preorder[N,+,v2,v1])"])
        self.assertEqual(order, [["premise", 0], ["premise", 1], ["case", 1], ["premise", 2]])

    # x ≠ 1, 1 ≤ x ⇒ 0 ≤ x: the negated premise binds x, which the or theorem
    # binds at 1 ≤ x; the replay names x before the case.
    MOVED_BINDER_HEAD = (
        "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
        "(>[v1](preorder[N,+,i1,v1])(or77[i1,v1,N,+,i0])))"
    )
    MOVED_BINDER_PARENTS = (
        "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
        "(>[w1]!(=[i1,w1])(>[](preorder[N,+,i1,w1])(preorder[N,+,i0,w1]))))",
        "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
        "(>[w1](preorder[N,+,i1,w1])(>[]!(preorder[N,+,i0,w1])(=[i1,w1]))))",
    )

    def test_a_negated_premise_binding_a_shared_variable_names_it_first(self) -> None:
        record = self._or_theorem_record(self.MOVED_BINDER_HEAD, *self.MOVED_BINDER_PARENTS)
        or_atom, disjuncts, order = _or_construction_disjuncts(
            record.expression, record.chapters[0].rows[0]
        )
        self.assertEqual(or_atom.head, "or77")
        self.assertEqual([to_mpl(item) for item in disjuncts],
                         ["(=[i1,v1])", "(preorder[N,+,i0,v1])"])
        self.assertEqual(order, [["binder", [0, 0]], ["case", 1], ["proof", 0]])

    def test_a_parent_missing_a_shared_premise_is_rejected(self) -> None:
        source, companion = self.REORDERED_PARENTS
        record = self._or_theorem_record(
            self.REORDERED_HEAD, source.replace("(>[W1](subset[W1,N])", "(>[W1](in[W1,N])"), companion)
        with self.assertRaises(AssertionError):
            _or_construction_disjuncts(record.expression, record.chapters[0].rows[0])

    def test_disjunct_positions_place_each_construction_disjunct(self) -> None:
        record = self._or_theorem_record(self.PERMUTED_HEAD, *self.PERMUTED_PARENTS)
        or_atom, disjuncts, _ = _or_construction_disjuncts(
            record.expression, record.chapters[0].rows[0]
        )
        self.assertEqual(_or_disjunct_positions(self.STORED_OR1, or_atom, disjuncts), [1, 0])
        other = {**self.STORED_OR1, "elements": ["(in2[u_1,u_2,u_3])", "(=[u_1,u_2])"]}
        with self.assertRaises(AssertionError):
            _or_disjunct_positions(other, or_atom, disjuncts)

    def test_stored_operator_keeps_its_order_for_a_reversed_construction(self) -> None:
        record = self._or_theorem_record(self.PERMUTED_HEAD, *self.PERMUTED_PARENTS)
        definition = _constructed_or_definition(record, {"or1": self.STORED_OR1}, {})
        self.assertEqual(definition["elements"], self.STORED_OR1["elements"])
        self.assertEqual(definition["signature"], "(or1[u_1,u_2,u_3])")
        self.assertEqual(definition["arguments"], ["i0", "v1", "s"])
        # Without GL's entry the theorem must define the operator itself, in
        # its own order; a reordered head then contradicts it.
        with self.assertRaises(AssertionError):
            _constructed_or_definition(record, {}, {})

    def test_shared_binary_supplies_a_head_the_batch_binary_lacks(self) -> None:
        # The Peano certificate meets FTA's or heads: the batch binary lacks
        # them, the run's shared binary holds GL's stored order.
        record = self._or_theorem_record(self.PERMUTED_HEAD, *self.PERMUTED_PARENTS)
        definition = _constructed_or_definition(record, {}, {"or1": self.STORED_OR1})
        self.assertEqual(definition["elements"], self.STORED_OR1["elements"])
        self.assertEqual(definition["signature"], "(or1[u_1,u_2,u_3])")
        self.assertEqual(definition["arguments"], ["i0", "v1", "s"])


class LeanFullCertificateTests(unittest.TestCase):
    """Exercise complete theorem rendering and the strict trust boundary."""

    def test_full_certificate_is_exactly_the_acyclic_peano_corpus(self) -> None:
        certificate = _full_certificate()
        self.assertEqual(certificate["schema_version"], 2)
        self.assertEqual(
            certificate["corpus"]["coverage"],
            {
                "actions": 3247,
                "chapters": 143,
                "methods": {"single chapter proof": 22, "induction": 39, "or theorem": 4},
                "rows": 3247,
                "theorems": 65,
            },
        )
        self.assertEqual(
            {theorem["source_index"] for theorem in certificate["theorems"]},
            set(range(67)) - {24, 25},
        )
        self.assertEqual(
            [item["source_index"] for item in certificate["excluded_sources"]],
            [24, 25],
        )

    def test_full_render_is_deterministic_row_total_and_admission_free(self) -> None:
        certificate = _full_certificate()
        first_source, first_manifest = render_peano_theory(certificate)
        second_source, second_manifest = render_peano_theory(certificate)
        self.assertEqual(first_source, second_source)
        self.assertEqual(first_manifest, second_manifest)
        self.assertEqual(first_source.count("GL tag "), 3247)
        self.assertEqual(first_source.count("\ntheorem peano_"), 65)
        self.assertIn("have step_induction_assumption_", first_source)
        self.assertIn("exact typingRule", first_source)
        self.assertIn("exact zeroRule", first_source)
        self.assertIn("exact induction_successor", first_source)
        self.assertIn("apply induction_hypothesis", first_source)
        self.assertIn("exact inductionProperty", first_source)
        self.assertNotIn("grind", first_source)
        ordered = _assert_manifest_coverage(certificate, first_manifest)
        self.assertEqual(len(ordered), 65)
        for forbidden in ("sorry", "admit", "axiom ", "opaque ", "unsafe "):
            self.assertNotIn(forbidden, first_source.lower())

    def test_writer_emits_exact_manifest_and_rejects_a_trust_shortcut(self) -> None:
        certificate = _full_certificate()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_lean(certificate, output)
            manifest = json.loads(
                (output / "lean_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["backend"], "Lean 4 ordinary predicates")
            self.assertEqual(manifest["coverage"]["theorems"], 65)
            self.assertEqual(manifest["coverage"]["rows"], 3247)
            self.assertEqual(
                [item["source_index"] for item in manifest["excluded_sources"]],
                [24, 25],
            )

        malformed = copy.deepcopy(certificate)
        malformed["theorems"][0]["id"] = "axiom forbidden"
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(AssertionError, "forbidden trust shortcut"):
                write_lean(malformed, Path(temporary))


class LeanGaussCertificateTests(unittest.TestCase):
    """Exercise schema-3 Gauss scopes, reformulations, and total rendering."""

    def test_gauss_certificate_has_exact_main_coverage_and_constructive_outputs(self) -> None:
        certificate = _gauss_certificate()
        self.assertEqual(certificate["schema_version"], 3)
        self.assertEqual(
            certificate["corpus"]["coverage"],
            {
                "actions": 1511,
                "chapters": 33,
                "methods": {
                    "single chapter proof": 19,
                    "induction": 2,
                    "reformulated statement": 8,
                },
                "rows": 1511,
                "theorems": 29,
            },
        )
        self.assertEqual(
            {theorem["source_index"] for theorem in certificate["theorems"]},
            set(range(64, 93)),
        )
        totality = _defined_output_totality(
            "limitSet",
            certificate["binary_definitions"],
            certificate["types"],
        )
        self.assertEqual(totality["output_type"], "set")
        self.assertTrue(totality["definition_dependency_acyclic"])
        reformulated = [
            theorem
            for theorem in certificate["theorems"]
            if theorem["method"] == "reformulated statement"
        ]
        self.assertEqual(len(reformulated), 8)
        self.assertTrue(
            all(
                theorem["chapters"][0]["steps"][0]["defined_output_totality"]
                ["definition_dependency_acyclic"]
                for theorem in reformulated
            )
        )

    def test_schema3_metadata_revalidates_a_tracked_scoped_chapter(self) -> None:
        certificate = _gauss_certificate()
        theorem = next(
            theorem
            for theorem in certificate["theorems"]
            if theorem["source_index"] == 69
        )
        record = next(
            chapter for chapter in theorem["chapters"] if chapter["scope_contexts"]
        )

        def scoped(payload: dict[str, object]) -> ScopedExpression:
            return ScopedExpression(
                parse_mpl(str(payload["mpl"])),
                str(payload.get("source_mpl", payload["mpl"])),
                str(payload.get("proof_scope", "ordinary")),
            )

        rows = []
        for step in sorted(record["steps"], key=lambda item: item["source_line"]):
            dependencies = tuple(
                Dependency(scoped(dependency["expression"]), str(dependency["namespace"]))
                for dependency in step["dependencies"]
            )
            rows.append(
                ProofRow(
                    int(step["source_line"]),
                    scoped(step["conclusion"]),
                    str(step["namespace"]),
                    str(step["source_tag"]),
                    dependencies,
                )
            )
        chapter = Chapter(
            Path(str(record["source_file"])),
            int(record["number"]),
            str(record["role"]),
            tuple(rows),
        )
        metadata, contexts = _schema3_action_metadata(
            chapter,
            certificate["binary_definitions"],
            {},
            certificate["types"],
        )
        self.assertEqual(contexts, record["scope_contexts"])
        self.assertEqual(
            set(metadata),
            {
                step["source_line"]
                for step in record["steps"]
                if step["source_tag"]
                in {
                    "premise element",
                    "reformulation for integration >[bound]",
                    "reformulation for integration >[]",
                    "reformulation for integration and",
                    "validity name",
                }
            },
        )

    def test_schema3_or_case_scope_of_a_repeated_disjunct(self) -> None:
        """A case scope whose disjunct occurs twice in its source gets one context; a case that is no disjunct asserts."""

        def scoped(text: str) -> ScopedExpression:
            return ScopedExpression(parse_mpl(text), text, "ordinary")

        # At equal arguments the first two disjuncts of the source are one expression.
        definitions = {"or7": {"category": "or", "elements": ["(p[u_1])", "(p[u_2])", "(q[u_1])"]}}
        source = scoped("(or7[a,a])")

        def chapter_with_case(case: str) -> Chapter:
            namespace = f"main_boundary_ordis_(or7[a,a])_({case})"
            return Chapter(
                Path("synthetic.txt"),
                1,
                "single chapter proof",
                (
                    ProofRow(1, source, "main", "task formulation", ()),
                    ProofRow(2, scoped(case), namespace, "or disintegration", (Dependency(source, "main"),)),
                ),
            )

        metadata, contexts = _schema3_action_metadata(chapter_with_case("(p[a])"), definitions, {}, {})
        namespace = "main_boundary_ordis_(or7[a,a])_((p[a]))"
        self.assertEqual(metadata, {2: {"scope_namespace": namespace}})
        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0]["namespace"], namespace)
        self.assertEqual(contexts[0]["scope_kind"], "or_branch")
        self.assertEqual(contexts[0]["parent_namespace"], "main")
        self.assertEqual(contexts[0]["definition_head"], "or7")
        self.assertEqual(contexts[0]["template"]["mpl"], "(>[](p[a])(p[a]))")
        with self.assertRaises(AssertionError):
            _schema3_action_metadata(chapter_with_case("(q[b])"), definitions, {}, {})

    def test_gauss_context_and_scope_render_as_ordinary_predicates(self) -> None:
        certificate = _gauss_certificate()
        theorem = next(
            theorem
            for theorem in certificate["theorems"]
            if theorem["source_index"] == 69
        )
        chapter = next(
            chapter for chapter in theorem["chapters"] if chapter["scope_contexts"]
        )
        context = chapter["scope_contexts"][0]
        scoped = _scoped_expression(
            parse_mpl("(=[v3,v3])"),
            context,
            ("V4",),
        )
        self.assertIn(">[V4", to_mpl(scoped))
        rendered = _render_scoped_proposition(
            "(∃ (v11 : α), N v11)",
            context,
            chapter["variable_types"],
            {"N": "N", "+": "add"},
            ("V4",),
        )
        self.assertIn("∀ (V4 : GLSet α)", rendered)
        self.assertIn("∃ (v11 : α)", rendered)
        signature = "\n".join(_context_signature("AnchorGauss"))
        self.assertIn("identity : GLBinaryRelation α", signature)
        self.assertNotIn("α → Type", signature)
        self.assertIn("anchorPeanoOfGauss", _context_application("AnchorGauss", "peano_full_65"))
        self.assertIn("anchorPeanoOfGauss", _context_application("AnchorGauss", "peano_full_66"))

    def test_gauss_render_is_deterministic_row_total_and_axiom_free(self) -> None:
        certificate = _gauss_certificate()
        first_source, first_manifest = render_gauss_theory(certificate)
        second_source, second_manifest = render_gauss_theory(certificate)
        self.assertEqual(first_source, second_source)
        self.assertEqual(first_manifest, second_manifest)
        self.assertEqual(first_source.count("GL tag "), 1511)
        self.assertEqual(first_source.count("\ntheorem gauss_"), 29)
        self.assertIn("exact anchor.1.1", first_source)
        self.assertIn("have defined_output_totality", first_source)
        self.assertIn("intro no_defined_output", first_source)
        self.assertIn("exact typingRule", first_source)
        self.assertIn("exact zeroRule", first_source)
        self.assertIn("exact induction_successor", first_source)
        self.assertIn("apply induction_hypothesis", first_source)
        self.assertIn("exact inductionProperty", first_source)
        self.assertNotIn("grind", first_source)
        self.assertNotIn("α → Type", first_source)
        for forbidden in ("sorry", "admit", "axiom ", "opaque ", "unsafe "):
            self.assertNotIn(forbidden, first_source.lower())
        self.assertEqual(len(_assert_manifest_coverage(certificate, first_manifest)), 29)

    def test_reformulated_renderer_constructs_the_defined_output_directly(self) -> None:
        certificate = _gauss_certificate()
        theorem = next(
            theorem
            for theorem in certificate["theorems"]
            if theorem["method"] == "reformulated statement"
        )
        source, manifest = _render_reformulated_theorem(theorem, certificate)
        rendered = "\n".join(source)
        self.assertIn("fun (x_1 : α) =>", rendered)
        self.assertIn("defined_output output_result", rendered)
        self.assertIn("exact reformulationSource", rendered)
        self.assertIn("⟨definition_premise_0, definition_premise_1⟩", rendered)
        self.assertNotIn("grind", rendered)
        self.assertEqual(manifest["method"], "reformulated statement")


class RepeatedGoalExpansionTests(unittest.TestCase):
    """Two expansions of one subproof goal in one scope (the base chapter of an
    induction holds the parent block's and the base block's): the other
    expansion's bound names are mapped onto the expansion the discharge cites
    (`_merge_repeated_goal_expansions`)."""

    SUBPROOF = "main_boundary_(impG[a])_subproof_(impG[a])"
    GOAL = "(impG[a])_integration_goal"
    DEFINITIONS = {"impG": {"category": "implication", "signature": "(impG[u_1])",
                            "elements": ["(p[1,u_1])", "(q[1,2])", "(r[2,u_1])"]}}
    SIGNATURES = {"p": ("element", "element"), "q": ("element", "element"),
                  "r": ("element", "element"), "t": ("element", "element"),
                  "impG": ("element",)}
    THEOREM_T = "(>[u](p[u,a])(t[u,a]))"
    THEOREM_R = "(>[u](t[u,a])(>[v](q[u,v])(r[v,a])))"

    @staticmethod
    def expansion(level: str, swapped: bool = False) -> str:
        """The goal's expansion with the bound names w<level>_0, w<level>_1;
        `swapped` exchanges the arguments of its middle premise."""
        x, y = f"w{level}_0", f"w{level}_1"
        middle = f"(q[{y},{x}])" if swapped else f"(q[{x},{y}])"
        return f"(>[{x}](p[{x},a])(>[{y}]{middle}(r[{y},a])))_integration_goal"

    def row(self, line: int, conclusion: str, namespace: str, tag: str, *dependencies) -> ProofRow:
        return ProofRow(line, parse_scoped_expression(conclusion), namespace, tag,
                        tuple(Dependency(parse_scoped_expression(text), scope) for text, scope in dependencies))

    def chapter(self, other: str | None, cited_head: str = "(r[w4_1,a])") -> Chapter:
        """The base-chapter shape. With `other`, the parent block's expansion
        (bound names w3_*) stands before the cited one (w4_*), a premise element
        and a derived row use its name w3_0, and line 6 is line 4 once w3_0
        reads w4_0. Without it, the same proof with the cited expansion only and
        no line 6."""
        canonical = self.expansion("4")
        first = "w3_0" if other is not None else "w4_0"
        rows = [self.row(1, "(impG[a])", "main", "validity name", (cited_head, self.SUBPROOF))]
        if other is not None:
            rows.append(self.row(2, other, "main", "expansion for integration", (self.GOAL, "main")))
        rows += [
            self.row(3, canonical, "main", "expansion for integration", (self.GOAL, "main")),
            self.row(4, f"(p[{first},a])", self.SUBPROOF, "premise element",
                     (other if other is not None else canonical, "main")),
            self.row(5, "(q[w4_0,w4_1])", self.SUBPROOF, "premise element", (canonical, "main")),
        ]
        if other is not None:
            rows.append(self.row(6, "(p[w4_0,a])", self.SUBPROOF, "premise element", (canonical, "main")))
        rows += [
            self.row(7, f"(t[{first},a])", self.SUBPROOF, "implication",
                     (self.THEOREM_T, "main"), (f"(p[{first},a])", self.SUBPROOF)),
            self.row(8, "(r[w4_1,a])", self.SUBPROOF, "implication",
                     (self.THEOREM_R, "main"), (f"(t[{first},a])", self.SUBPROOF),
                     ("(q[w4_0,w4_1])", self.SUBPROOF)),
        ]
        return Chapter(Path("two_expansions.txt"), 1, "check_zero", tuple(rows), "0" * 64)

    def certificate(self, chapter: Chapter, *theorems: str) -> dict[str, object]:
        selected = {
            alpha_key(parse_mpl(text)): [{"theorem_id": f"t{index}", "source_index": index,
                                          "theorem": expression_json(parse_mpl(text))}]
            for index, text in enumerate((self.THEOREM_T, self.THEOREM_R, *theorems))
        }
        return _chapter_certificate(chapter, self.SIGNATURES, selected, {}, certificate_schema=3,
                                    binary_entries=self.DEFINITIONS)

    def test_the_other_expansion_takes_the_names_of_the_cited_one(self) -> None:
        certificate = self.certificate(self.chapter(self.expansion("3")))
        self.assertNotIn("w3_", json.dumps(certificate, ensure_ascii=False))
        steps = certificate["steps"]
        # Line 3 (the cited expansion) and line 6 repeat lines 2 and 4 once renamed.
        self.assertEqual(sorted(step["source_line"] for step in steps), [1, 2, 4, 5, 7, 8])
        self.assertEqual([step["source_tag"] for step in steps].count("expansion for integration"), 1)
        contexts = certificate["scope_contexts"]
        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0]["namespace"], self.SUBPROOF)
        self.assertEqual(parse_mpl(contexts[0]["template"]["mpl"]),
                         parse_scoped_expression(self.expansion("4")).expression)

    def test_a_theorem_row_outside_the_subproof_keeps_its_names(self) -> None:
        """A theorem row at main binds both a mapped name (w3_0) and its
        target (w4_0); a row inside the subproof cites it. Only the subproof
        is renamed: the theorem row and the citation of it stay as they are,
        and the citing row's own conclusion is instantiated."""
        both = "(>[w3_0](p[w3_0,a])(>[w4_0](p[w4_0,a])(t[w3_0,a])))"
        rows = [row for row in self.chapter(self.expansion("3")).rows if row.source_line != 7]
        rows.insert(-1, self.row(7, "(t[w3_0,a])", self.SUBPROOF, "implication", (both, "main"),
                                 ("(p[w3_0,a])", self.SUBPROOF), ("(p[w4_0,a])", self.SUBPROOF)))
        rows.append(self.row(9, both, "main", "theorem"))
        chapter = Chapter(Path("two_expansions.txt"), 1, "check_zero", tuple(rows), "0" * 64)
        steps = {step["source_line"]: step for step in self.certificate(chapter, both)["steps"]}
        self.assertEqual(steps[9]["conclusion"]["source_mpl"], both)
        self.assertEqual(parse_mpl(steps[7]["conclusion"]["mpl"]), parse_mpl("(t[w4_0,a])"))
        cited = [dependency for dependency in steps[7]["dependencies"]
                 if dependency["namespace"] == "main"]
        self.assertEqual(len(cited), 1)
        self.assertEqual(cited[0]["expression"]["source_mpl"], both)
        self.assertEqual(cited[0]["step"], "chapter_1_line_9")
        self.assertEqual(sorted(steps), [1, 2, 4, 5, 7, 8, 9])

    def test_a_chapter_with_one_expansion_is_returned_unchanged(self) -> None:
        chapter = self.chapter(None)
        self.assertIs(_merge_repeated_goal_expansions(chapter), chapter)
        self.assertEqual(len(self.certificate(chapter)["steps"]), 6)

    def test_expansions_that_differ_beyond_their_names_still_assert(self) -> None:
        chapter = self.chapter(self.expansion("3", swapped=True))
        self.assertIs(_merge_repeated_goal_expansions(chapter), chapter)
        with self.assertRaises(AssertionError):
            self.certificate(chapter)

    def test_expansions_whose_head_no_discharge_cites_still_assert(self) -> None:
        chapter = self.chapter(self.expansion("3"), cited_head="(r[a,a])")
        self.assertIs(_merge_repeated_goal_expansions(chapter), chapter)
        with self.assertRaises(AssertionError):
            self.certificate(chapter)


class LeanFTACertificateTests(unittest.TestCase):
    """The full FTA corpus imports proved dependencies and has no assumed externals."""

    @live_exports_present
    def test_fta_certificate_has_exact_internal_and_external_closure(self):
        certificate = _fta_certificate()
        indices = {item["source_index"] for item in certificate["theorems"]}
        theorem_list = REPOSITORY_ROOT / certificate["source"]["theorem_list"]
        self.assertEqual(hashlib.sha256(theorem_list.read_bytes()).hexdigest().upper(),
                         certificate["source"]["theorem_list_sha256"])
        records = load_theorem_records(theorem_list.parent)
        selected = [record for record in records if record.source_index in indices]
        rows = sum(sum(bool(line) for line in chapter.path.read_text(encoding="utf-8").splitlines())
                   for record in selected for chapter in record.chapters)
        coverage = certificate["corpus"]["coverage"]
        self.assertEqual(coverage["theorems"], len(selected))
        self.assertEqual(coverage["chapters"], sum(len(record.chapters) for record in selected))
        self.assertEqual(coverage["rows"], rows)
        # A row that states a compact adds its derived rule step.
        derived = sum(bool(step.get("derived_rule")) for theorem in certificate["theorems"]
                      for chapter in theorem["chapters"] for step in chapter["steps"])
        self.assertEqual(coverage["actions"], rows + derived)
        self.assertEqual(coverage["methods"], dict(Counter(record.method for record in selected)))
        self.assertEqual(set(certificate["corpus"]["target_source_indices"]), indices)
        self.assertEqual(certificate["corpus"]["support_source_indices"], [])
        self.assertTrue(certificate["corpus"]["combined_dependency_closure_acyclic"])
        self.assertEqual({d["id"].split("_")[0] for d in certificate["certificate_dependencies"]}, {"peano", "gauss"})
        self.assertTrue(all(d["theorem_list_scope"] == "same" for d in certificate["certificate_dependencies"]))

    @live_exports_present
    def test_dependency_references_are_actual_hashed_proved_theorems(self):
        certificate = _fta_certificate()
        for dependency in certificate["certificate_dependencies"]:
            matches = [path for path in (LIVE_MAIN_EXPORT / "certificates").glob("*/certificate.json")
                       if hashlib.sha256(path.read_bytes()).hexdigest().upper() == dependency["certificate_sha256"]]
            self.assertEqual(len(matches), 1, dependency["id"])
            path = matches[0]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest().upper(), dependency["certificate_sha256"])
            source = json.loads(path.read_text(encoding="utf-8"))
            by_index = {theorem["source_index"]: theorem for theorem in source["theorems"]}
            for reference in dependency["required_theorems"]:
                theorem = by_index[reference["source_index"]]
                self.assertEqual(reference["theorem_id"], theorem["id"])
                self.assertEqual(reference["theorem"]["mpl"], theorem["theorem"]["mpl"])
                self.assertTrue(theorem["chapters"])

    @live_exports_present
    def test_fta_render_is_deterministic_row_total_and_admission_free(self):
        certificate = _fta_certificate()
        source, manifest = render_gauss_theory(certificate)
        repeated, repeated_manifest = render_gauss_theory(certificate)
        self.assertEqual(source, repeated)
        self.assertEqual(manifest, repeated_manifest)
        self.assertEqual(source.count("GL tag "), certificate["corpus"]["coverage"]["actions"])
        self.assertEqual(source.count("\ntheorem fta_"), len(certificate["theorems"]))
        self.assertIn("import GLExport.Generated.Gauss", source)
        self.assertIn("anchorPeanoOfFTA", source)
        self.assertIn("anchorGaussOfFTA", source)
        self.assertIn("peano_source_", source)
        self.assertIn("gauss_source_", source)
        self.assertNotIn("(external_", source)
        self.assertNotIn("induction_N", source)
        # A nullary global-theorem compaction renders through the compiled
        # anchor and induction carriers, one introduction per compaction. The
        # cited theorem belongs to this certificate or to a preceding one (a
        # Peano theorem compiled inside an FTA proof). Whether the live proofs
        # contain one is a property of the run: chapters cite proved theorems
        # through their `theorem` leaf, and in-run OR theorems carry that leaf
        # since D-459. NullaryTheoremCompactionTests
        # (test_lean_nested_scopes.py) covers the rendering for every anchor.
        nullary_compactions = [
            step
            for theorem in certificate["theorems"]
            for chapter in theorem["chapters"]
            for step in chapter["steps"]
            if step.get("action") == "definition_compact"
            and not step["conclusion"].get("arguments")
            and step["dependencies"][0]["source_kind"] != "local_step"
        ]
        self.assertEqual(
            source.count("intro compiled_anchor compiled_induction"), len(nullary_compactions))
        self.assertEqual(len(_assert_manifest_coverage(certificate, manifest)), len(certificate["theorems"]))
        for forbidden in ("grind", "sorry", "admit", "axiom ", "opaque ", "unsafe "):
            self.assertNotIn(forbidden, source.lower())

    @live_exports_present
    def test_proved_dependencies_do_not_become_external_parameters(self):
        certificate = _fta_certificate()
        for theorem in certificate["theorems"]:
            interfaces, facts = _external_reference_interfaces(theorem["chapters"])
            self.assertEqual(interfaces, [])
            self.assertEqual(facts, {})

    @live_exports_present
    def test_writer_connects_all_modules_and_nat_instances(self):
        from proof_export.nat import write_nat_model
        certificates = [json.loads((LIVE_MAIN_EXPORT / f"certificates/{kind}/certificate.json").read_text(encoding="utf-8"))
                        for kind in ("peano", "gauss", "fta")]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for certificate in certificates[:2]:
                write_lean(certificate, output)
            generated = output / "GLExport/Generated"
            previous = {name: (generated / name).read_bytes() for name in ("Peano.lean", "Gauss.lean")}
            write_lean(certificates[-1], output)
            for name, content in previous.items():
                self.assertEqual((generated / name).read_bytes(), content)
            self.assertIn("import GLExport.Generated.Gauss", (generated / "FTA.lean").read_text(encoding="utf-8"))
            write_nat_model(certificates, output)
            root = (output / "GLExport.lean").read_text(encoding="utf-8")
            self.assertIn("import GLExport.NatResults", root)
            concrete = (output / "GLExport/NatResults.lean").read_text(encoding="utf-8")
            self.assertEqual(len(re.findall(r"^theorem ", concrete, re.M)), sum(len(c["theorems"]) for c in certificates))
            self.assertNotIn("(relationalInduction :", concrete)


def _generated_module(name: str) -> Path:
    """
    @brief Return the run-export path of one generated theory module.
    @details All three modules belong to the connected full run's export.
    @param name Module file name (`Peano.lean`, `Gauss.lean`, `FTA.lean`).
    @return Path inside the owning export's `GLExport/Generated/`.
    """

    return LIVE_MAIN_EXPORT / "GLExport" / "Generated" / name


def _generated_modules() -> list[Path]:
    """
    @brief List every generated `.lean` file of the connected full export.
    @return Sorted module paths of the connected full export.
    """

    return sorted(
        path
        for export in (LIVE_MAIN_EXPORT,)
        for path in (export / "GLExport" / "Generated").glob("*.lean")
    )


_LIVE_CERTIFICATE_FILES = {
    "Peano.lean": LIVE_MAIN_EXPORT / "certificates" / "peano" / "certificate.json",
    "Gauss.lean": LIVE_MAIN_EXPORT / "certificates" / "gauss" / "certificate.json",
    "FTA.lean": FTA_CERTIFICATE,
}
_LIVE_CERTIFICATES: dict[str, dict] = {}


def _expected_rows(tag_pattern: str, names, predicate=lambda step: True) -> int:
    """
    @brief Count the live certificate rows one module-scan test must find.
    @details The generated module of a corpus renders one `GL tag <tag>.`
    comment per certificate row, so the rows of the export's own certificate
    whose source tag matches `tag_pattern` are the exact number of proofs the
    scan has to see; counts follow the run instead of being pinned to one
    prover generation.
    @param tag_pattern Regex the row's `source_tag` must fully match.
    @param names Module file names whose certificates are counted.
    @param predicate Extra row filter (default: every row).
    @return Number of matching rows across the named corpora.
    """

    total = 0
    for name in names:
        if name not in _LIVE_CERTIFICATES:
            _LIVE_CERTIFICATES[name] = json.loads(
                _LIVE_CERTIFICATE_FILES[name].read_text(encoding="utf-8")
            )
        for theorem in _LIVE_CERTIFICATES[name]["theorems"]:
            for chapter in theorem["chapters"]:
                for step in chapter["steps"]:
                    if re.fullmatch(tag_pattern, step["source_tag"]) and predicate(step):
                        total += 1
    return total


def _or_witness_rows(certificate: dict) -> set[str]:
    """Find OR conclusions whose cited branch proof consumes its assumed witness.

    Follow the certificate dependency graph to a projection of the branch's
    own existential assumption. This expectation follows the proof input,
    independently of the generated Lean text or the renderer's witness flags.
    A variable copy names the token it copies (a copy of a copy names the
    first source), so a consequence that names a copy of the branch's witness
    still carries the witness: the twin partner's predecessor `rec2` copies
    the successor case's witness q.
    """
    expected = set()
    for theorem in certificate["theorems"]:
        for chapter in theorem["chapters"]:
            steps = {step["id"]: step for step in chapter["steps"]}
            contexts = {context["namespace"]: context for context in chapter.get("scope_contexts", [])}
            copy_sources = {}
            for step in chapter["steps"]:
                if step["action"] == "variable_alias":
                    alias = step["variable_alias"]
                    copy_sources[alias["alias"]] = copy_sources.get(alias["source"], alias["source"])
            for conclusion in chapter["steps"]:
                if conclusion["source_tag"] != "or convergence":
                    continue
                for branch in conclusion["dependencies"][1:]:
                    namespace = branch["namespace"]
                    if namespace == "main":
                        continue
                    premise = contexts[namespace]["template"]["premise"]
                    definition = certificate["binary_definitions"].get(premise.get("head"))
                    if definition is None or definition["category"] != "existence":
                        continue
                    pending = [branch["step"]]
                    seen = set()
                    while pending:
                        identity = pending.pop()
                        if identity in seen:
                            continue
                        seen.add(identity)
                        step = steps[identity]
                        supplied_witnesses = set()
                        for dependency in step["dependencies"]:
                            projection = steps.get(dependency.get("step"))
                            if projection is None or projection["action"] != "compound_project":
                                continue
                            for source in projection["dependencies"]:
                                expansion = steps.get(source.get("step"))
                                if expansion is not None and expansion["action"] == "definition_expand" and any(
                                    assumption["namespace"] == namespace
                                    and assumption["expression"]["mpl"] == premise["mpl"]
                                    for assumption in expansion["dependencies"]
                                ):
                                    supplied_witnesses.update(
                                        argument for atom in iter_atoms(parse_mpl(projection["conclusion"]["mpl"]))
                                        for argument in atom.arguments if argument not in premise["arguments"])
                        conclusion_arguments = {copy_sources.get(argument, argument)
                                                for atom in iter_atoms(parse_mpl(step["conclusion"]["mpl"]))
                                                for argument in atom.arguments}
                        if supplied_witnesses and not supplied_witnesses.intersection(conclusion_arguments):
                            # This consequence receives its existential projection
                            # directly and closes that witness inside the branch.
                            continue
                        if step["action"] == "compound_project" and step["namespace"] == namespace:
                            for dependency in step["dependencies"]:
                                if dependency.get("step") not in steps:
                                    continue
                                expansion = steps[dependency["step"]]
                                if expansion["action"] == "definition_expand" and any(
                                    source["namespace"] == namespace
                                    and source["expression"]["mpl"] == premise["mpl"]
                                    for source in expansion["dependencies"]
                                ):
                                    expected.add(conclusion["id"])
                        pending.extend(dependency["step"] for dependency in step["dependencies"]
                                       if dependency.get("step") in steps)
    return expected


SCOPE_TEMPLATE = "(>[v2,v5](in2[v2,v5,V2])(in[v2,V1]))"


def _scope_contexts() -> dict:
    """Return one validated scope-context record keyed by its namespace."""
    return {"boundary": {"namespace": "boundary", "template": {"mpl": SCOPE_TEMPLATE}}}


def _dependency(namespace: str) -> dict:
    """Return a minimal certificate dependency record in one namespace."""
    return {"namespace": namespace, "step": "chapter_1_line_9"}


def _scope_record(position: int, fact: str, witnesses: tuple, guards: tuple, existential: bool) -> tuple:
    """Return one same-scope record as the scope entry orders it."""
    return (position, _dependency("boundary"), fact, (), witnesses, guards, existential)


class ProjectionOrderTests(unittest.TestCase):
    """Order a row's cited projections by the witnesses their guards name."""

    def test_projection_follows_the_projection_establishing_its_guard_witness(self) -> None:
        guarded = _scope_record(1, "row_2", ("b1", "e"), (), False)
        needs_e = _scope_record(2, "row_7", ("b1",), ("e",), True)
        free = _scope_record(3, "row_9", ("u",), (), True)
        states_e = _scope_record(4, "row_20", ("e",), (), True)
        ordered = _order_scope_projections([guarded, needs_e, free, states_e], set())
        # Only e's projection moves: it is placed before the projection that
        # needs it; the independent projection keeps its cited place.
        self.assertEqual([record[2] for record in ordered], ["row_20", "row_7", "row_9", "row_2"])

    def test_cited_order_is_kept_when_nothing_depends_on_it(self) -> None:
        first = _scope_record(1, "row_5", ("v",), (), True)
        second = _scope_record(2, "row_6", ("w",), ("v",), True)
        fact = _scope_record(3, "row_8", ("v", "w"), (), False)
        records = [fact, first, second]
        self.assertEqual(_order_scope_projections(records, set()), [first, second, fact])

    def test_a_guard_the_entry_introduced_orders_nothing(self) -> None:
        # Both projections name each other's witness, but the row's own
        # witness v is already guarded, so only w's projection is needed first.
        needs_w = _scope_record(1, "row_5", ("x",), ("v", "w"), True)
        states_v = _scope_record(2, "row_6", ("v",), ("x",), True)
        states_w = _scope_record(3, "row_7", ("w",), (), True)
        ordered = _order_scope_projections([needs_w, states_v, states_w], {"v"})
        self.assertEqual([record[2] for record in ordered], ["row_7", "row_5", "row_6"])

    def test_projections_guarding_each_other_are_rejected(self) -> None:
        needs_w = _scope_record(1, "row_5", ("v",), ("w",), True)
        needs_v = _scope_record(2, "row_6", ("w",), ("v",), True)
        with self.assertRaisesRegex(AssertionError, "form a cycle"):
            _order_scope_projections([needs_w, needs_v], set())

    def test_a_transitive_chain_is_placed_from_its_end(self) -> None:
        # A needs B's witness, B needs C's: C, then B, then A.
        needs_y = _scope_record(1, "row_a", ("x",), ("y",), True)
        needs_z = _scope_record(2, "row_b", ("y",), ("z",), True)
        states_z = _scope_record(3, "row_c", ("z",), (), True)
        ordered = _order_scope_projections([needs_y, needs_z, states_z], set())
        self.assertEqual([record[2] for record in ordered], ["row_c", "row_b", "row_a"])

    def test_a_guard_naming_two_later_witnesses_follows_both(self) -> None:
        needs_two = _scope_record(1, "row_a", ("x",), ("y", "z"), True)
        states_y = _scope_record(2, "row_b", ("y",), (), True)
        states_z = _scope_record(3, "row_c", ("z",), (), True)
        ordered = _order_scope_projections([needs_two, states_y, states_z], set())
        self.assertEqual([record[2] for record in ordered], ["row_b", "row_c", "row_a"])

    def test_the_first_cited_projection_of_a_witness_establishes_it(self) -> None:
        # A and B both state w; A, cited first, establishes it. A's guard needs
        # x, whose projection C needs w: a cycle through A, although B could
        # state w without a guard.
        first_w = _scope_record(1, "row_a", ("w",), ("x",), True)
        second_w = _scope_record(2, "row_b", ("w",), (), True)
        states_x = _scope_record(3, "row_c", ("x",), ("w",), True)
        with self.assertRaisesRegex(AssertionError, "form a cycle"):
            _order_scope_projections([first_w, second_w, states_x], set())

    def test_a_projection_guarded_by_its_own_witness_is_rejected(self) -> None:
        own = _scope_record(1, "row_a", ("w",), ("w",), True)
        with self.assertRaisesRegex(AssertionError, "form a cycle"):
            _order_scope_projections([own], set())


class ScopeEntryTests(unittest.TestCase):
    """Exercise scope entry, cited-fact instantiation, and witness sharing."""

    def test_main_scope_row_needs_no_entry(self) -> None:
        self.assertEqual(
            _scope_entry_and_specializations("main", _scope_contexts(), (), (), [], {}),
            [],
        )

    def test_unknown_namespace_is_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            _scope_entry_and_specializations(
                "absent", _scope_contexts(), (), (), [], {}
            )

    def test_entry_introduces_prefix_and_instantiates_each_cited_scope_fact(self) -> None:
        lines = _scope_entry_and_specializations(
            "boundary",
            _scope_contexts(),
            ("V4",),
            (),
            [
                (_dependency("main"), "row_9", (), (), (), False),
                (_dependency("boundary"), "row_7", (), (), (), False),
            ],
            {},
        )
        self.assertEqual(
            lines,
            [
                "    intro V4",
                "    intro v2",
                "    intro v5",
                "    intro scope_premise_1",
                "    have scoped_fact_2 := row_7 v2 v5 scope_premise_1",
            ],
        )

    def test_each_cited_fact_is_instantiated_at_its_own_prefix(self) -> None:
        lines = _scope_entry_and_specializations(
            "boundary",
            _scope_contexts(),
            (),
            (),
            [(_dependency("boundary"), "row_7", ("V4",), (), (), False)],
            {},
        )
        self.assertIn("    have scoped_fact_1 := row_7 V4 v2 v5 scope_premise_1", lines)

    def test_guarded_row_introduces_its_witness_and_passes_it_on(self) -> None:
        lines = _scope_entry_and_specializations(
            "boundary",
            _scope_contexts(),
            (),
            ("w",),
            [(_dependency("boundary"), "row_7", (), ("w",), (), False)],
            {},
        )
        self.assertEqual(lines[-3:], [
            "    intro w",
            "    intro witness_guard_1",
            "    have scoped_fact_1 := row_7 v2 v5 scope_premise_1 w witness_guard_1",
        ])

    def test_consumer_obtains_one_witness_and_shares_it_with_guarded_facts(self) -> None:
        lines = _scope_entry_and_specializations(
            "boundary",
            _scope_contexts(),
            (),
            (),
            [
                (_dependency("boundary"), "row_7", (), ("w",), (), False),
                (_dependency("boundary"), "row_8", (), ("w",), (), True),
            ],
            {},
        )
        self.assertEqual(
            lines[-2:],
            [
                "    obtain ⟨w, witness_guard_1⟩ := row_8 v2 v5 scope_premise_1",
                "    have scoped_fact_1 := row_7 v2 v5 scope_premise_1 w witness_guard_1",
            ],
        )

    def test_guarded_fact_without_any_establishing_projection_is_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            _scope_entry_and_specializations(
                "boundary",
                _scope_contexts(),
                (),
                (),
                [(_dependency("boundary"), "row_7", (), ("w",), (), False)],
                {},
            )

    def test_projection_guarded_by_a_witness_no_cited_projection_states_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            AssertionError,
            re.escape("row_7 needs witness 'e' that no cited row establishes"),
        ):
            _scope_entry_and_specializations(
                "boundary",
                _scope_contexts(),
                (),
                (),
                [(_dependency("boundary"), "row_7", (), ("b1",), ("e",), True)],
                {},
            )

    def test_dependency_record_carries_prefix_witness_and_projection_flag(self) -> None:
        record = _scoped_dependency(
            _dependency("boundary"),
            "row_7",
            {"row_7": ("V4",)},
            {"row_7": ("w",)},
            {"row_7"},
            {"row_7": ("v5",)},
        )
        self.assertEqual(
            record[1:], ("row_7", ("V4",), ("w",), ("v5",), True)
        )
        absent = _scoped_dependency(
            _dependency("main"), "row_9", {}, {}, set(), {}
        )
        self.assertEqual(absent[1:], ("row_9", (), (), (), False))

    def test_nested_projection_consumes_existing_guard_before_new_witness(self) -> None:
        lines = _scope_entry_and_specializations(
            "boundary",
            _scope_contexts(),
            (),
            ("outer",),
            [
                (
                    _dependency("boundary"),
                    "row_8",
                    (),
                    ("inner",),
                    ("outer",),
                    True,
                )
            ],
            {},
        )
        self.assertEqual(
            lines[-1],
            (
                "    obtain ⟨inner, witness_guard_2⟩ := "
                "row_8 v2 v5 scope_premise_1 outer witness_guard_1"
            ),
        )

    def test_projection_guarded_by_a_later_cited_projection_is_obtained_after_it(self) -> None:
        # A guarded fact over b1 and e, the projection of b1 (guarded by e) and
        # the projection of e, cited in that order. The guard map numbers the
        # witnesses in the order they are obtained.
        dependencies = [
            (_dependency("boundary"), "row_2", (), ("b1", "e"), (), False),
            (_dependency("boundary"), "row_7", (), ("b1",), ("e",), True),
            (_dependency("boundary"), "row_20", (), ("e",), (), True),
        ]
        entry_lines, guards = _scope_entry_with_guards("boundary", _scope_contexts(), (), (), dependencies, {})
        self.assertEqual(guards, {"e": "witness_guard_1", "b1": "witness_guard_2"})
        self.assertEqual(
            entry_lines,
            _scope_entry_and_specializations("boundary", _scope_contexts(), (), (), dependencies, {}),
        )
        self.assertEqual(_scope_entry_with_guards("main", _scope_contexts(), (), (), [], {}), ([], {}))
        lines = _scope_entry_and_specializations(
            "boundary",
            _scope_contexts(),
            (),
            (),
            [
                (_dependency("boundary"), "row_2", (), ("b1", "e"), (), False),
                (_dependency("boundary"), "row_7", (), ("b1",), ("e",), True),
                (_dependency("boundary"), "row_20", (), ("e",), (), True),
            ],
            {},
        )
        self.assertEqual(
            lines[-3:],
            [
                "    obtain ⟨e, witness_guard_1⟩ := row_20 v2 v5 scope_premise_1",
                "    obtain ⟨b1, witness_guard_2⟩ := row_7 v2 v5 scope_premise_1 e witness_guard_1",
                "    have scoped_fact_1 := row_2 v2 v5 scope_premise_1 b1 witness_guard_2 e witness_guard_1",
            ],
        )

    @staticmethod
    def _case_and_subproof() -> dict:
        """Return a case scope and a subproof opened inside it."""
        return {
            "case": {"namespace": "case", "template": {"mpl": "(>[](p[x])(p[x]))"}},
            "case_boundary_sub": {"namespace": "case_boundary_sub",
                                  "template": {"mpl": "(>[](p[x])(>[v](in2[x,v,W])(in2[x,v,W])))"}},
            "other": {"namespace": "other", "template": {"mpl": "(>[](p[x])(p[x]))"}},
        }

    def test_entry_below_an_entered_scope_keeps_its_layers_and_guards(self) -> None:
        # The case and the guards of w and W are already introduced: only the
        # subproof's own layer is, numbered after the case's.
        lines = _scope_entry_and_specializations(
            "case_boundary_sub",
            self._case_and_subproof(),
            (),
            (),
            [(_dependency("case_boundary_sub"), "row_7", ("W",), ("w", "W"), (), False)],
            {},
            entered_namespace="case",
            entered_guards=("w", "W"),
        )
        self.assertEqual(lines, [
            "    intro v",
            "    intro scope_premise_2",
            "    have scoped_fact_1 := row_7 W scope_premise_1 v scope_premise_2 "
            "w witness_guard_1 witness_guard_2",
        ])

    def test_entry_below_a_scope_that_does_not_enclose_it_is_rejected(self) -> None:
        contexts = self._case_and_subproof()
        with self.assertRaises(AssertionError):
            _scope_entry_and_specializations(
                "case_boundary_sub", contexts, (), (), [], {}, entered_namespace="other")
        # The entered layers carry the scope prefix, so none is introduced again.
        with self.assertRaises(AssertionError):
            _scope_entry_and_specializations(
                "case_boundary_sub", contexts, ("W",), (), [], {}, entered_namespace="case")
        # Guards come only from an entered scope.
        with self.assertRaises(AssertionError):
            _scope_entry_and_specializations(
                "case_boundary_sub", contexts, (), (), [], {}, entered_guards=("w",))
        with self.assertRaises(AssertionError):
            _scope_entry_and_specializations(
                "main", contexts, (), (), [], {}, entered_namespace="case")


class ExplicitRowReplayTests(unittest.TestCase):
    """Every certificate row must replay its recorded facts explicitly."""

    @live_exports_present
    def test_disintegration_rows_project_the_cited_compound(self) -> None:
        """Every disintegration must expose its projection or contradiction."""

        emitted = 0
        classical_implications = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(
                encoding="utf-8"
            ).splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: GL tag disintegration\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                self.assertNotIn("grind", proof, f"{name}: {line}")
                if "projection_premise" in proof:
                    classical_implications += 1

        self.assertEqual(
            emitted, _expected_rows(r"disintegration", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )
        # The direct-implication shape (a cited negated conjunction) must be
        # exercised; how many rows take it varies with the prover generation.
        self.assertGreaterEqual(classical_implications, 1)

    @live_exports_present
    def test_equality1_rows_eliminate_each_cited_equality(self) -> None:
        """Every equality1 row must eliminate named certificate equalities."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(
                encoding="utf-8"
            ).splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: GL tag equality1\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                self.assertIn("have equality_source", proof, f"{name}: {line}")
                self.assertIn("cases equality_step_1", proof, f"{name}: {line}")
                self.assertNotIn("grind", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"equality1", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )

    @live_exports_present
    def test_theorem_or_elimination_splits_the_external_parent(self) -> None:
        """Every FTA OR elimination applies all three external interfaces.

        Antisymmetry types its OR parent's argument through the multiplicative
        preorder witness; every other split closes each case with a distinct
        guard variant.
        """

        source = _generated_module("FTA.lean").read_text(
            encoding="utf-8"
        ).splitlines()
        emitted = 0
        for index, line in enumerate(source):
            if not re.match(
                r"\s*--\s*chapter_\d+_line_\d+: GL tag or elimination\.",
                line,
            ):
                continue
            emitted += 1
            # The merged statement quantifies over α first; binders carry the
            # book's variable names (a, x, n, ...), not generic v1, v2.
            self.assertRegex(source[index + 1], r"have row_1 : \(∀ \([^\s:()]+ : α\)")
            body = []
            for part in source[index + 2 :]:
                if not part.startswith("    "):
                    break
                body.append(part)
            proof = "\n".join(body)
            if "preorder_witness" in proof:
                self.assertIn("multiplication_output_closed", proof, line)
            else:
                self.assertIn("have or_elim_cases := or_elim_parent_3 ", proof, line)
                self.assertIn("rcases or_elim_cases with or_case_1 | or_case_2", proof, line)
                closes = re.findall(r"^    · exact or_elim_parent_([12]) .* or_case_([12])$", proof, re.M)
                self.assertEqual(len(closes), 2, line)
                self.assertEqual({parent for parent, _ in closes}, {"1", "2"}, line)
                self.assertEqual({case for _, case in closes}, {"1", "2"}, line)
            self.assertIn("rcases or_elim_cases", proof, line)
            for parent in range(1, 4):
                self.assertIn(f"or_elim_parent_{parent}", proof, line)
            self.assertNotIn("grind", proof, line)

        self.assertEqual(
            emitted, _expected_rows(r"or elimination", ("FTA.lean",))
        )

    @live_exports_present
    def test_reformulated_rows_apply_the_cited_source_theorem(self) -> None:
        """Every theorem reformulation must apply its one cited source directly."""

        source = _generated_module("Gauss.lean").read_text(
            encoding="utf-8"
        ).splitlines()
        emitted = 0
        for index, line in enumerate(source):
            if not re.match(
                r"\s*--\s*chapter_\d+_line_\d+: GL tag reformulated from\.",
                line,
            ):
                continue
            emitted += 1
            body = []
            for part in source[index + 2 :]:
                if not part.startswith("    "):
                    break
                body.append(part)
            proof = "\n".join(body)
            self.assertIn("exact reformulationSource", proof, line)
            self.assertNotIn("grind", proof, line)

        self.assertEqual(
            emitted, _expected_rows(r"reformulated from", ("Gauss.lean",))
        )

    @live_exports_present
    def test_or_convergence_rows_eliminate_each_cited_branch(self) -> None:
        """Every OR convergence must expose all its certificate branch cases."""

        emitted = 0
        witness_rows = set()
        expected_witness_rows = set()
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            certificate = json.loads(_LIVE_CERTIFICATE_FILES[name].read_text(encoding="utf-8"))
            expected_witness_rows.update((name, identity) for identity in _or_witness_rows(certificate))
            expected_cases = {
                step["id"]: len(certificate["binary_definitions"][step["or_definition_head"]]["elements"])
                for theorem in certificate["theorems"]
                for chapter in theorem["chapters"]
                for step in chapter["steps"]
                if step["source_tag"] == "or convergence"
            }
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: GL tag or convergence\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                self.assertIn("rcases or_cases", proof, f"{name}: {line}")
                self.assertNotIn("grind", proof, f"{name}: {line}")
                identity = re.search(r"chapter_\d+_line_\d+", line).group(0)
                self.assertEqual(proof.count("· have branch_compact := or_branch_"),
                                 expected_cases[identity], f"{name}: {line}")
                if "existsAndOfNotForallImpNot" in proof:
                    identity = re.search(r"chapter_\d+_line_\d+", line).group(0)
                    witness_rows.add((name, identity))

        self.assertEqual(
            emitted, _expected_rows(r"or convergence", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )
        self.assertEqual(witness_rows, expected_witness_rows)

    @live_exports_present
    def test_or_theorem_rows_construct_the_disjunction_explicitly(self) -> None:
        """Every constructed OR must expose its case split and parent call."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: GL tag or theorem\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                self.assertIn("by_cases or_case_1", proof, f"{name}: {line}")
                self.assertIn("Or.in", proof, f"{name}: {line}")
                self.assertIn("or_parent_1", proof, f"{name}: {line}")
                self.assertNotIn("rename_i", proof, f"{name}: {line}")
                self.assertNotIn("grind", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"or theorem", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )

    @live_exports_present
    def test_or_disintegration_rows_return_the_branch_assumption(self) -> None:
        """Every OR branch entry must be the explicit identity implication."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: GL tag or disintegration\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                certificate = json.loads(_LIVE_CERTIFICATE_FILES[name].read_text(encoding="utf-8"))
                identifier = re.search(r"(chapter_\d+_line_\d+):", line).group(1)
                matches = [(step, chapter) for theorem in certificate["theorems"]
                           for chapter in theorem["chapters"] for step in chapter["steps"]
                           if step["id"] == identifier]
                self.assertEqual(len(matches), 1)
                step, chapter = matches[0]
                context = next(context for context in chapter["scope_contexts"]
                               if context["namespace"] == step["namespace"])
                cursor = parse_mpl(context["template"]["mpl"])
                layers = 0
                while isinstance(cursor, Implication):
                    last_premise = cursor.premise
                    layers += 1
                    cursor = cursor.conclusion
                self.assertEqual(to_mpl(last_premise), step["conclusion"]["mpl"])
                self.assertIn(f"exact scope_premise_{layers}", proof, f"{name}: {line}")
                self.assertNotIn("grind", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"or disintegration", ("Peano.lean", "Gauss.lean", "FTA.lean"), predicate=lambda step: "scope_namespace" in step)
        )

    @live_exports_present
    def test_bound_integration_reformulations_use_the_cited_equivalence(self) -> None:
        """Every bound reformulation must refute its universal directly."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+(_rule)?: "
                    r"GL tag reformulation for integration >\[bound\]\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                self.assertNotIn("grind", proof, f"{name}: {line}")
                # A row stating a compact folds its derived rule step, which
                # carries the refutation.
                if re.fullmatch(r"\s*simpa only \[gl_\w+\] using row_\d+_rule", proof):
                    continue
                self.assertIn(").2", proof, f"{name}: {line}")
                self.assertIn("universal_counterexample", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"reformulation for integration >\[bound\]", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )

    @live_exports_present
    def test_vacuous_truth_rows_eliminate_the_cited_contradiction(self) -> None:
        """Every vacuous truth must expose its cited complementary pair."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: GL tag vacuous truth\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                self.assertIn("False.elim", proof, f"{name}: {line}")
                self.assertNotIn("grind", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"vacuous truth", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )

    @live_exports_present
    def test_empty_integration_reformulations_use_the_cited_equivalence(self) -> None:
        """Every empty-bound reformulation must refute its universal directly."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+(_rule)?: "
                    r"GL tag reformulation for integration >\[\]\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                self.assertNotIn("grind", proof, f"{name}: {line}")
                # A row stating a compact folds its derived rule step, which
                # carries the refutation.
                if re.fullmatch(r"\s*simpa only \[gl_\w+\] using row_\d+_rule", proof):
                    continue
                self.assertIn(").2", proof, f"{name}: {line}")
                self.assertIn("universal_counterexample", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"reformulation for integration >\[\]", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )

    @live_exports_present
    def test_implication_rows_apply_the_cited_rule_and_premises(self) -> None:
        """Every implication must replay its ordered certificate application."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: GL tag implication\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                self.assertRegex(proof, r"(?m)^\s+apply \S+")
                self.assertNotIn("grind", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"implication", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )

    @live_exports_present
    def test_premise_element_rows_return_the_matching_scope_premise(self) -> None:
        """Every premise element must return its unique recorded scope layer."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: GL tag premise element\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                self.assertRegex(proof, r"exact scope_premise_\d+")
                self.assertNotIn("grind", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"premise element", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )

    @live_exports_present
    def test_contradiction_rows_apply_the_complementary_citations(self) -> None:
        """Every contradiction row must expose its cited inconsistent pair."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: GL tag contradiction\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                self.assertTrue(
                    "False.elim" in proof or "contradiction_assumption" in proof,
                    f"{name}: {line}",
                )
                self.assertNotIn("grind", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"contradiction", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )

    @live_exports_present
    def test_equality2_rows_chain_the_two_cited_equalities(self) -> None:
        """Every equality2 row must apply Eq.trans to its two cited facts."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: GL tag equality2\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                self.assertIn("Eq.trans", proof, f"{name}: {line}")
                self.assertNotIn("grind", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"equality2", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )

    @live_exports_present
    def test_scoped_task_formulation_rows_return_the_scope_premise(self) -> None:
        """Every scoped task formulation must be the explicit identity proof
        of its own assumption, the innermost scope premise it introduces."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: GL tag task formulation\.",
                    line,
                ):
                    continue
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                if not any("scope_premise_1" in part for part in body):
                    continue
                emitted += 1
                proof = "\n".join(body)
                innermost = max(
                    int(number)
                    for part in body
                    for number in re.findall(r"intro scope_premise_(\d+)", part)
                )
                self.assertIn(f"exact scope_premise_{innermost}", proof, f"{name}: {line}")
                self.assertNotIn("grind", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"task formulation", ("Peano.lean", "Gauss.lean", "FTA.lean"), predicate=lambda step: "scope_namespace" in step)
        )

    @live_exports_present
    def test_inequality_symmetry_rows_use_the_cited_fact_explicitly(self) -> None:
        """Every inequality-symmetry row must apply Eq.symm without search."""

        emitted = 0
        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: "
                    r"GL tag symmetry of inequality\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                self.assertTrue(body, f"{name}: empty inequality-symmetry proof")
                proof = "\n".join(body)
                self.assertIn("Eq.symm", proof, f"{name}: {line}")
                self.assertNotIn("grind", proof, f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"symmetry of inequality", ("Peano.lean", "Gauss.lean", "FTA.lean"))
        )

    @live_exports_present
    def test_generated_modules_contain_no_grind(self) -> None:
        """Every generated proof module of the run exports uses explicit proof terms only."""

        for name in ("Peano.lean", "Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(encoding="utf-8")
            self.assertNotIn("grind", source, name)

    @live_exports_present
    def test_schema3_integration_expansions_use_explicit_iff_terms(self) -> None:
        """All live Gauss and FTA integration expansions close explicitly."""

        emitted = 0
        for name in ("Gauss.lean", "FTA.lean"):
            source = _generated_module(name).read_text(
                encoding="utf-8"
            ).splitlines()
            for index, line in enumerate(source):
                if not re.match(
                    r"\s*--\s*chapter_\d+_line_\d+: "
                    r"GL tag expansion for integration\.",
                    line,
                ):
                    continue
                emitted += 1
                body = []
                for part in source[index + 2 :]:
                    if not part.startswith("    "):
                        break
                    body.append(part)
                proof = "\n".join(body)
                if "EqIffSubsets" in proof:
                    # A typed `=` goal expands to its two subsets by
                    # extensionality (I-267).
                    self.assertRegex(
                        proof,
                        r"exact GLExport\.(set|binaryRelation|ternaryRelation)"
                        r"EqIffSubsets _ _",
                        f"{name}: {line}",
                    )
                else:
                    self.assertIn("exact Iff.rfl", proof, f"{name}: {line}")
                self.assertNotRegex(proof, r"(?m)\bsimp\s*$", f"{name}: {line}")

        self.assertEqual(
            emitted, _expected_rows(r"expansion for integration", ("Gauss.lean", "FTA.lean"))
        )

    @live_exports_present
    def test_generated_directory_contains_no_bare_simp(self) -> None:
        """No generated Lean line may end in an unrestricted simp tactic."""

        for path in _generated_modules():
            for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                self.assertIsNone(
                    re.search(r"\bsimp\s*$", line),
                    f"{path.name}:{line_number}: {line}",
                )





class ScopeInheritanceTests(unittest.TestCase):
    def test_main_fact_is_reused_in_child_context(self) -> None:
        contexts = {"main_boundary_child": {"template": {"mpl": "(>[] (P[x]) (Q[x]))".replace(" ", "")}}}
        lines = _scope_inheritance_proof("main_boundary_child", contexts, (), (),
            ({"namespace": "main"}, "parent_fact", (), (), (), False), {})
        self.assertEqual(lines, ["    intro scope_premise_1", "    exact parent_fact"])

    def test_parent_fact_uses_only_its_prefix_of_child_assumptions(self) -> None:
        parent = "main_boundary_parent"
        child = parent + "_boundary_child"
        contexts = {
            parent: {"template": {"mpl": "(>[](P[x])(R[x]))"}},
            child: {"template": {"mpl": "(>[](P[x])(>[](Q[x])(R[x])))"}},
        }
        lines = _scope_inheritance_proof(child, contexts, (), (),
            ({"namespace": parent}, "parent_fact", (), (), (), False), {})
        self.assertEqual(lines, ["    intro scope_premise_1", "    intro scope_premise_2",
                                 "    exact parent_fact scope_premise_1"])
        contexts[child]["template"]["mpl"] = "(>[](Q[x])(R[x]))"
        with self.assertRaisesRegex(AssertionError, "source premise is absent"):
            _scope_inheritance_proof(child, contexts, (), (),
                ({"namespace": parent}, "parent_fact", (), (), (), False), {})

    def test_witness_guards_are_forwarded_without_minting_a_witness(self) -> None:
        child = "main_boundary_child"
        contexts = {child: {"template": {"mpl": "(>[](P[x])(R[x]))"}}}
        lines = _scope_inheritance_proof(child, contexts, (), ("w",),
            ({"namespace": "main"}, "parent_fact", (), ("w",), (), False), {})
        self.assertEqual(lines[-1], "    exact parent_fact w witness_guard_1")
        with self.assertRaisesRegex(AssertionError, "lacks a target guard"):
            _scope_inheritance_proof(child, contexts, (), (),
                ({"namespace": "main"}, "parent_fact", (), ("w",), (), False), {})

    def test_same_or_sibling_scope_is_rejected(self) -> None:
        child = "main_boundary_child"
        contexts = {child: {"template": {"mpl": "(>[](P[x])(R[x]))"}}}
        for source in (child, "main_boundary_sibling"):
            with self.assertRaises(AssertionError):
                _scope_inheritance_proof(child, contexts, (), (),
                    ({"namespace": source}, "parent_fact", (), (), (), False), {})

    def test_gauss_renderer_replays_a_zoom_in_step(self) -> None:
        certificate = _gauss_certificate()
        chapter = next(chapter for theorem in certificate["theorems"] for chapter in theorem["chapters"]
                       if chapter.get("scope_contexts") and any(step["namespace"] == "main" for step in chapter["steps"]))
        parent = next(step for step in chapter["steps"] if step["namespace"] == "main" and step["action"] == "assume")
        namespace = chapter["scope_contexts"][0]["namespace"]
        self.assertTrue(namespace.startswith("main_boundary_"))
        source_line = max(step["source_line"] for step in chapter["steps"]) + 1
        step_id = parent["id"].rsplit("_line_", 1)[0] + "_line_" + str(source_line)
        chapter["steps"].insert(len(chapter["steps"]) - 1, {
            "id": step_id, "source_line": source_line,
            "source_tag": "zoom in", "action": "scope_inherit", "namespace": namespace,
            "conclusion": copy.deepcopy(parent["conclusion"]),
            "dependencies": [{"expression": copy.deepcopy(parent["conclusion"]), "namespace": "main",
                              "source_kind": "local_step", "step": parent["id"]}],
        })
        rendered, manifest = render_gauss_theory(certificate)
        self.assertIn("GL tag zoom in", rendered)
        self.assertIn("explicit ancestor-scope inheritance", json.dumps(manifest))

    def test_processed_graph_keeps_zoom_in_expression_and_scope_pairs(self) -> None:
        from unittest import mock
        import process_proof_graphs
        from configuration_reader import configuration_reader
        from process_proof_graphs import create_processed_proof_graph
        from verifier import check_zoom_in
        from tests.test_harness import make_proof_line, make_state_minimal
        fixed_point = process_proof_graphs.process_to_fixed_point

        def with_fixture_registries(theorems, stacks, filename_groups_for, external_theorems, binary_dir, anchor_batches=None,
                                    sections=None):
            # A checkout holds the run's anchor registries only after a run; the tracked fixtures stand in.
            return fixed_point(theorems, stacks, filename_groups_for, external_theorems,
                               REPOSITORY_ROOT / "tests/fixtures/GL_binaries", anchor_batches=anchor_batches,
                               sections=sections)

        # The goal is the given first premise (a typing proof); the zoomed fact is the second premise.
        theorem = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(>[8](in[8,1])(in[7,1]))))"
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
                process_proof_graphs, "process_to_fixed_point", side_effect=with_fixture_registries):
            root = Path(temporary)
            raw = root / "raw"
            raw.mkdir()
            (raw / "global_theorem_list.txt").write_text(theorem + "\tsingle chapter proof\t-1\n", encoding="utf-8")
            fact = "(in[8,1])"
            goal_row = "\t".join(["(in[7,1])", "main", "task formulation"])
            parent_row = "\t".join([fact, "main", "task formulation"])
            child_row = "\t".join([fact, "main_boundary_child", "zoom in", fact, "main"])
            (raw / "0_single_chapter_proof.txt").write_text(
                goal_row + "\n" + parent_row + "\n" + child_row + "\n", encoding="utf-8")
            processed = root / "processed"
            create_processed_proof_graph(configuration_reader(REPOSITORY_ROOT / "files/runs/main/configs/ConfigVisu.json"),
                                         raw_dir=raw, proc_dir=processed, theorems_dir=root / "theorems")
            rows = [line.split("\t") for line in (processed / "0_single_chapter_proof.txt").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0][1], "main")
            zoom = next(row for row in rows if row[2] == "zoom in")
            parent = next(row for row in rows if row[1] == "main" and row[0] == zoom[3])
            self.assertEqual(parent[0], zoom[0])
            self.assertGreater(rows.index(parent), rows.index(zoom))
            self.assertEqual(zoom[0], zoom[3])
            self.assertEqual(zoom[1], "main_boundary_child")
            self.assertEqual(zoom[4], "main")
            lines = [make_proof_line(row[0], row[1], row[2], *row[3:]) for row in rows]
            self.assertTrue(check_zoom_in(next(row for row in lines if row.tag == "zoom in"), lines, make_state_minimal()))
            (raw / "0_single_chapter_proof.txt").write_text(
                child_row + "\n" + parent_row + "\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                create_processed_proof_graph(
                    configuration_reader(REPOSITORY_ROOT / "files/runs/main/configs/ConfigVisu.json"),
                    raw_dir=raw, proc_dir=root / "invalid_processed", theorems_dir=root / "invalid_theorems")

    def test_certificate_records_exact_parent_dependency(self) -> None:
        # The child scope is an implication subproof opened as a chapter opens
        # one (template, premise element, discharge): a schema-2 chapter with a
        # row outside main records its scope contexts through the scope pass,
        # which asserts on a scope that nothing opened.
        expression = parse_scoped_expression("(in[x,N])")
        child_scope = "main_boundary_(implication99[x,y,N])"
        template = parse_scoped_expression("(>[](in[y,N])(in[x,N]))_integration_goal")
        openers = (
            ProofRow(3, template, "main", "expansion for integration",
                     (Dependency(parse_scoped_expression("(implication99[x,y,N])_integration_goal"), "main"),)),
            ProofRow(4, parse_scoped_expression("(in[y,N])"), child_scope, "premise element",
                     (Dependency(template, "main"),)),
            ProofRow(5, parse_scoped_expression("(implication99[x,y,N])"), "main", "validity name",
                     (Dependency(expression, child_scope),)),
        )
        entries = {"implication99": {"arity": 3, "category": "implication",
                                     "elements": ["(in[u_2,u_3])", "(in[u_1,u_3])"],
                                     "signature": "(implication99[u_1,u_2,u_3])"}}
        signatures = {"in": (ELEMENT, SET), "implication99": (ELEMENT, ELEMENT, SET)}
        parent = ProofRow(1, expression, "main", "task formulation", ())
        child = ProofRow(2, expression, child_scope, "zoom in",
                         (Dependency(expression, "main"),))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "zoom.txt"
            path.write_text("(in[x,N])\tmain\ttask formulation\n", encoding="utf-8")
            chapter = Chapter(path, 0, "single_chapter_proof", (openers[2], child, openers[1], openers[0], parent))
            certificate = _chapter_certificate(chapter, signatures, {}, {}, certificate_schema=2,
                                               binary_entries=entries)
            zoom = next(step for step in certificate["steps"] if step["source_tag"] == "zoom in")
            self.assertEqual(zoom["action"], "scope_inherit")
            self.assertEqual(zoom["dependencies"][0]["namespace"], "main")
            self.assertEqual(zoom["dependencies"][0]["source_kind"], "local_step")
            self.assertEqual([context["namespace"] for context in certificate["scope_contexts"]], [child_scope])
            other = ProofRow(6, parse_scoped_expression("(in[y,N])"), "main", "task formulation", ())
            malformed = ProofRow(2, expression, child_scope, "zoom in",
                                 (Dependency(parse_scoped_expression("(in[y,N])"), "main"),))
            with self.assertRaises(AssertionError):
                _chapter_certificate(Chapter(path, 0, "single_chapter_proof",
                                             (openers[2], malformed, openers[1], openers[0], parent, other)),
                                     signatures, {}, {}, certificate_schema=2, binary_entries=entries)
            # The same zoom in a scope that nothing opened asserts in the scope pass.
            with self.assertRaises(AssertionError):
                _chapter_certificate(Chapter(path, 0, "single_chapter_proof", (child, parent)),
                                     signatures, {}, {}, certificate_schema=2, binary_entries=entries)

    def test_equality_contraposition_certificate_and_lean_tactics(self) -> None:
        child_scope = "main_boundary_(implication99[x,z,N])"
        template = parse_scoped_expression("(>[](in[z,N])(in[x,N]))_integration_goal")
        pos_expr = parse_scoped_expression("(in[x,N])")
        neg_expr = parse_scoped_expression("!(in[y,N])")
        pos_scoped = parse_scoped_expression("(in[z,N])")
        eq_main = parse_scoped_expression("!(=[x,y])")
        eq_scoped = parse_scoped_expression("!(=[z,y])")

        rows = (
            ProofRow(1, parse_scoped_expression("(implication99[x,z,N])"), "main", "validity name",
                     (Dependency(pos_expr, child_scope),)),
            ProofRow(2, eq_scoped, child_scope, "equality contraposition",
                     (Dependency(pos_scoped, child_scope), Dependency(neg_expr, "main"))),
            ProofRow(3, pos_expr, child_scope, "zoom in",
                     (Dependency(pos_expr, "main"),)),
            ProofRow(4, pos_scoped, child_scope, "premise element",
                     (Dependency(template, "main"),)),
            ProofRow(5, template, "main", "expansion for integration",
                     (Dependency(parse_scoped_expression("(implication99[x,z,N])_integration_goal"), "main"),)),
            ProofRow(6, eq_main, "main", "equality contraposition",
                     (Dependency(pos_expr, "main"), Dependency(neg_expr, "main"))),
            ProofRow(7, pos_expr, "main", "task formulation", ()),
            ProofRow(8, neg_expr, "main", "task formulation", ()),
        )
        entries = {"implication99": {"arity": 3, "category": "implication",
                                     "elements": ["(in[u_2,u_3])", "(in[u_1,u_3])"],
                                     "signature": "(implication99[u_1,u_2,u_3])"}}
        signatures = {"in": (ELEMENT, SET), "implication99": (ELEMENT, ELEMENT, SET)}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "eq_contra.txt"
            path.write_text("(in[x,N])\tmain\ttask formulation\n", encoding="utf-8")
            chapter = Chapter(path, 0, "single_chapter_proof", rows)
            certificate = _chapter_certificate(chapter, signatures, {}, {}, certificate_schema=2,
                                               binary_entries=entries)
            contra_steps = [s for s in certificate["steps"] if s["source_tag"] == "equality contraposition"]
            self.assertEqual(len(contra_steps), 2)
            for step in contra_steps:
                self.assertEqual(step["action"], "equality_contrapose")

            lines, _ = _render_chapter_steps(
                certificate,
                "test_eq_contra",
                {"(in[x,N])": "hx", "!(in[y,N])": "hny"},
                {"N": "N", "x": "x", "y": "y", "z": "z"},
                "AnchorPeano",
                ambient_variables={"N", "x", "y"},
                signatures={k: list(v) for k, v in signatures.items()},
            )
            rendered = "\n".join(lines)
            for expected in (
                "have eq_contra_pos := row_7",
                "have eq_contra_neg := row_8",
                "have eq_contra_pos := scoped_fact_1",
                "revert eq_contra_pos",
                "revert eq_contra_neg",
                "revert eq_contra_eq",
                "generalize x = eq_contra_arg_1",
                "generalize y = eq_contra_arg_2",
                "generalize z = eq_contra_arg_1",
                "cases eq_contra_eq",
                "exact eq_contra_neg eq_contra_pos",
                "have scoped_fact_1 := row_4 z scope_premise_1",
            ):
                self.assertIn(expected, rendered)

    def test_mpl_hash_expression_json_and_reflexive_equality_helper(self) -> None:
        import pickle
        from dataclasses import fields
        from proof_export.citation_policy import (
            is_reflexive_equality_expression,
            is_reflexive_equality_text,
        )
        from proof_export.mpl import Atom, Conjunction, Implication, Negation, expression_json, to_mpl

        a1 = parse_mpl("(in[x,N])")
        a2 = Atom("in", ("x", "N"))
        self.assertEqual(a1, a2)
        self.assertEqual(hash(a1), hash(a2))
        self.assertEqual([field.name for field in fields(a1)], ["head", "arguments"])

        compound = Implication(
            ("x",),
            Conjunction((a1, Negation(Atom("=", ("x", "y"))))),
            Atom("in", ("x", "N")),
        )
        unpickled = pickle.loads(pickle.dumps(compound))
        self.assertEqual(unpickled, compound)
        self.assertEqual(hash(unpickled), hash(compound))
        encoded = expression_json(compound)
        self.assertEqual(encoded["mpl"], to_mpl(compound))
        self.assertEqual(encoded["premise"]["mpl"], to_mpl(compound.premise))
        self.assertEqual(
            list(encoded),
            ["kind", "bound_variables", "premise", "conclusion", "mpl"],
        )

        for expr, expected in (
            (parse_mpl("(=[a,a])"), True),
            (parse_mpl("(=[a,b])"), False),
            (parse_mpl("!(=[a,a])"), False),
            (parse_mpl("(in[a,a])"), False),
            (Atom("=", ("a[b]", "a[b]")), False),
            (Atom("=", ("a,b", "a,b")), False),
            (compound, False),
        ):
            self.assertEqual(is_reflexive_equality_expression(expr), expected)
            self.assertEqual(is_reflexive_equality_text(to_mpl(expr)), expected)
        self.assertFalse(is_reflexive_equality_expression(Atom("=", ("a]b", "a]b"))))

    def test_infer_expression_variables_fast_and_equality_paths(self) -> None:
        from proof_export.types import infer_expression_variables

        signatures = {"in": (ELEMENT, SET)}
        no_eq = [parse_mpl("(in[x,N])")]
        self.assertEqual(infer_expression_variables(no_eq, signatures), {"N": SET, "x": ELEMENT})
        with self.assertRaises(AssertionError):
            infer_expression_variables(no_eq, signatures, fixed={"x": SET})

        with_eq = [parse_mpl("(&(=[a,b])(=[b,c])(in[a,N]))"), parse_mpl("(=[u,v])")]
        self.assertEqual(
            infer_expression_variables(with_eq, signatures, fixed={"v": SET, "unused": ELEMENT}),
            {"N": SET, "a": ELEMENT, "b": ELEMENT, "c": ELEMENT, "u": SET, "v": SET},
        )
        with self.assertRaises(AssertionError):
            infer_expression_variables([parse_mpl("(&(=[x,S])(in[x,S]))")], signatures)

    def test_chapter_certificate_heap_order_and_cycle_rejection(self) -> None:
        signatures = {"in": (ELEMENT, SET), "comp": (ELEMENT, SET)}
        entries = {
            "comp": {
                "arity": 2,
                "category": "implication",
                "elements": ["(in[u_1,u_2])", "(in[u_1,u_2])"],
                "signature": "(comp[u_1,u_2])",
            }
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "0_single_chapter_proof.txt"
            path.write_text("(in[x,N])\tmain\ttask formulation\n", encoding="utf-8")
            rows = (
                ProofRow(1, parse_scoped_expression("(in[x,N])"), "main", "task formulation", ()),
                ProofRow(
                    2,
                    parse_scoped_expression("(comp[x,N])"),
                    "main",
                    "expansion",
                    (Dependency(parse_scoped_expression("(in[x,N])"), "main"),),
                ),
                ProofRow(3, parse_scoped_expression("(in[y,N])"), "main", "task formulation", ()),
            )
            cert = _chapter_certificate(
                Chapter(path, 0, "single_chapter_proof", rows, source_sha256="PRESET"),
                signatures,
                {},
                {},
                certificate_schema=2,
                binary_entries=entries,
            )
            self.assertEqual(cert["source_sha256"], "PRESET")
            self.assertEqual([step["source_line"] for step in cert["steps"]], [3, 1, 2])

            forward_rows = (
                ProofRow(1, parse_scoped_expression("(in[x,N])"), "main", "task formulation", ()),
                ProofRow(2, parse_scoped_expression("(in[y,N])"), "main", "task formulation", ()),
                ProofRow(
                    3,
                    parse_scoped_expression("(comp[y,N])"),
                    "main",
                    "expansion",
                    (Dependency(parse_scoped_expression("(in[y,N])"), "main"),),
                ),
            )
            forward_cert = _chapter_certificate(
                Chapter(path, 0, "single_chapter_proof", forward_rows, source_sha256="PRESET"),
                signatures,
                {},
                {},
                certificate_schema=2,
                binary_entries=entries,
            )
            self.assertEqual([step["source_line"] for step in forward_cert["steps"]], [2, 3, 1])

            cyclic = (
                ProofRow(
                    1,
                    parse_scoped_expression("(in[a,N])"),
                    "main",
                    "expansion",
                    (Dependency(parse_scoped_expression("(in[b,N])"), "main"),),
                ),
                ProofRow(
                    2,
                    parse_scoped_expression("(in[b,N])"),
                    "main",
                    "expansion",
                    (Dependency(parse_scoped_expression("(in[a,N])"), "main"),),
                ),
            )
            with self.assertRaisesRegex(AssertionError, "topologically resolvable"):
                _chapter_certificate(
                    Chapter(path, 0, "single_chapter_proof", cyclic),
                    signatures,
                    {},
                    {},
                    certificate_schema=2,
                    binary_entries=entries,
                )

    def test_lean_name_free_tokens_and_unbound_witness_updates(self) -> None:
        from proof_export.lean import _free_tokens, lean_constant, lean_name, render_expression

        self.assertEqual(lean_name("in"), "glv_in")
        self.assertEqual(lean_constant("addToSet"), "gl_addToSet")
        expr = parse_mpl("(>[x](in[x,S])(in[y,S]))")
        self.assertEqual(_free_tokens(expr), frozenset({"S", "y"}))
        binder_free = parse_mpl("(>[](in[x,S])(in[x,S]))")
        self.assertEqual(
            render_expression(binder_free, {"x": ELEMENT, "S": SET}, {"x": "αx"}),
            "((S αx) → (S αx))",
        )

    def test_gauss_renderer_handles_or_theorem(self) -> None:
        """Gauss corpus theorems proved via or construction render without FTA assertions."""

        certificate = copy.deepcopy(_gauss_certificate())
        certificate["corpus"]["id"] = "gauss_synthetic_or"
        certificate["binary_definitions"]["or12"] = {
            "arity": 3,
            "category": "or",
            "elements": ["(=[u_1,u_2])", "!(=[u_1,u_3])"],
            "signature": ["element", "element", "element"],
        }
        certificate["types"]["or12"] = [ELEMENT, ELEMENT, ELEMENT]
        goal_mpl = "(>[N,i0,s,+,*,i1,i2,id](AnchorGauss[N,i0,s,+,*,i1,i2,id])(>[a,b,c](in3[a,b,c,+])(or12[i0,a,c])))"
        dep1_mpl = "(>[N,i0,s,+,*,i1,i2,id](AnchorGauss[N,i0,s,+,*,i1,i2,id])(>[a,b,c](in3[a,b,c,+])(>[]!(=[i0,a])!(=[i0,c]))))"
        dep2_mpl = "(>[N,i0,s,+,*,i1,i2,id](AnchorGauss[N,i0,s,+,*,i1,i2,id])(>[a,b,c](in3[a,b,c,+])(>[](=[i0,c])(=[i0,a]))))"
        goal_expr = expression_json(parse_mpl(goal_mpl))
        goal_expr["proof_scope"] = "ordinary"
        goal_expr["source_mpl"] = goal_mpl
        dep1_expr = expression_json(parse_mpl(dep1_mpl))
        dep2_expr = expression_json(parse_mpl(dep2_mpl))
        or_theorem = {
            "id": "gauss_source_999",
            "source_index": 999,
            "name": "Gauss source 999",
            "method": "or theorem",
            "induction_variable": "-",
            "theorem": goal_expr,
            "variable_types": {"+": TERNARY_RELATION, "*": TERNARY_RELATION, "N": SET, "i0": ELEMENT, "i1": ELEMENT, "i2": ELEMENT, "s": BINARY_RELATION, "id": BINARY_RELATION, "a": ELEMENT, "b": ELEMENT, "c": ELEMENT},
            "theorem_dependencies": [
                {"source_index": 113, "theorem_id": "gauss_source_113", "theorem": expression_json(parse_mpl(dep1_mpl))},
                {"source_index": 114, "theorem_id": "gauss_source_114", "theorem": expression_json(parse_mpl(dep2_mpl))},
            ],
            "external_dependencies": [],
            "source_tags": ["or theorem"],
            "chapters": [{
                "number": 999,
                "role": "or_theorem",
                "scope_contexts": [],
                "source_file": "999_or_theorem.txt",
                "source_sha256": "0" * 64,
                "variable_types": {},
                "steps": [{
                    "id": "chapter_999_line_1",
                    "source_line": 1,
                    "source_tag": "or theorem",
                    "action": "or_construct",
                    "namespace": "main",
                    "conclusion": goal_expr,
                    "constructed_or_definition": {
                        "arguments": ["i0", "a", "c"],
                        "arity": 3,
                        "category": "or",
                        "definition_source": "or_theorem_action",
                        "disjunct_positions": [0, 1],
                        "elements": ["(=[u_1,u_2])", "!(=[u_1,u_3])"],
                        "head": "or12",
                        "signature": "(or12[u_1,u_2,u_3])",
                    },
                    "dependencies": [
                        {"expression": dep1_expr, "namespace": "main", "source_kind": "selected_theorem", "theorem_reference": {"source_index": 113, "theorem_id": "gauss_source_113", "theorem": dep1_expr}},
                        {"expression": dep2_expr, "namespace": "main", "source_kind": "selected_theorem", "theorem_reference": {"source_index": 114, "theorem_id": "gauss_source_114", "theorem": dep2_expr}},
                    ],
                }],
            }],
        }
        certificate["theorems"].append(or_theorem)
        source, manifest = render_gauss_theory(certificate)
        repeated, repeated_manifest = render_gauss_theory(certificate)
        self.assertEqual(source, repeated)
        self.assertEqual(manifest, repeated_manifest)
        self.assertIn("theorem gauss_source_999", source)
        self.assertIn("GL tag or theorem.", source)
        self.assertIn("by_cases or_case_1", source)
        self.assertIn("Or.inl", source)
        self.assertIn("Or.inr", source)
        self.assertEqual(len(_assert_manifest_coverage(certificate, manifest)), len(certificate["theorems"]))
        for forbidden in ("sorry", "admit", "axiom ", "opaque ", "unsafe "):
            self.assertNotIn(forbidden, source.lower())

    def test_gauss_renderer_handles_or_elimination(self) -> None:
        """Gauss corpus theorems proved via or elimination render without FTA assertions."""

        certificate = copy.deepcopy(_gauss_certificate())
        certificate["corpus"]["id"] = "gauss_synthetic_or_elim"
        certificate["binary_definitions"]["or12"] = {
            "arity": 3,
            "category": "or",
            "elements": ["(=[u_1,u_2])", "!(=[u_1,u_3])"],
            "signature": ["element", "element", "element"],
        }
        certificate["types"]["or12"] = [ELEMENT, ELEMENT, ELEMENT]
        anchor = "(AnchorGauss[N,i0,s,+,*,i1,i2,id])"
        or_thm_mpl = f"(>[N,i0,s,+,*,i1,i2,id]{anchor}(>[a,c](in[a,N])(>[](in[c,N])(or12[i0,a,c]))))"
        var1_mpl = f"(>[N,i0,s,+,*,i1,i2,id]{anchor}(>[a,b,c](in3[a,b,c,+])(>[](=[i0,a])(=[a,a]))))"
        var2_mpl = f"(>[N,i0,s,+,*,i1,i2,id]{anchor}(>[a,b,c](in3[a,b,c,+])(>[]!(=[i0,c])(=[a,a]))))"
        merged_mpl = f"(>[N,i0,s,+,*,i1,i2,id]{anchor}(>[a,b,c](in3[a,b,c,+])(=[a,a])))"
        merged_expr = expression_json(parse_mpl(merged_mpl))
        merged_expr["proof_scope"] = "ordinary"
        merged_expr["source_mpl"] = merged_mpl
        var1_expr = expression_json(parse_mpl(var1_mpl))
        var2_expr = expression_json(parse_mpl(var2_mpl))
        or_thm_expr = expression_json(parse_mpl(or_thm_mpl))
        or_elim_theorem = {
            "id": "gauss_source_998",
            "source_index": 998,
            "name": "Gauss source 998",
            "method": "or elimination",
            "induction_variable": "-",
            "theorem": merged_expr,
            "variable_types": {"+": TERNARY_RELATION, "*": TERNARY_RELATION, "N": SET, "i0": ELEMENT, "i1": ELEMENT, "i2": ELEMENT, "s": BINARY_RELATION, "id": BINARY_RELATION, "a": ELEMENT, "b": ELEMENT, "c": ELEMENT},
            "theorem_dependencies": [
                {"source_index": 115, "theorem_id": "gauss_source_115", "theorem": var1_expr},
                {"source_index": 116, "theorem_id": "gauss_source_116", "theorem": var2_expr},
                {"source_index": 117, "theorem_id": "gauss_source_117", "theorem": or_thm_expr},
            ],
            "external_dependencies": [],
            "source_tags": ["or elimination"],
            "chapters": [{
                "number": 998,
                "role": "or_elimination",
                "scope_contexts": [],
                "source_file": "998_or_elimination.txt",
                "source_sha256": "0" * 64,
                "variable_types": {},
                "steps": [{
                    "id": "chapter_998_line_1",
                    "source_line": 1,
                    "source_tag": "or elimination",
                    "action": "or_eliminate_theorem",
                    "namespace": "main",
                    "or_definition_head": "or12",
                    "conclusion": merged_expr,
                    "dependencies": [
                        {"expression": var1_expr, "namespace": "main", "source_kind": "selected_theorem", "theorem_reference": {"source_index": 115, "theorem_id": "gauss_source_115", "theorem": var1_expr}},
                        {"expression": var2_expr, "namespace": "main", "source_kind": "selected_theorem", "theorem_reference": {"source_index": 116, "theorem_id": "gauss_source_116", "theorem": var2_expr}},
                        {"expression": or_thm_expr, "namespace": "main", "source_kind": "selected_theorem", "theorem_reference": {"source_index": 117, "theorem_id": "gauss_source_117", "theorem": or_thm_expr}},
                    ],
                }],
            }],
        }
        certificate["theorems"].append(or_elim_theorem)
        source, manifest = render_gauss_theory(certificate)
        self.assertIn("theorem gauss_source_998", source)
        self.assertIn("GL tag or elimination.", source)
        self.assertIn("or_elim_parent_3", source)
        self.assertEqual(len(_assert_manifest_coverage(certificate, manifest)), len(certificate["theorems"]))
        for forbidden in ("sorry", "admit", "axiom ", "opaque ", "unsafe "):
            self.assertNotIn(forbidden, source.lower())

    def test_match_equality_convergence_backtracks_overlapping_sources(self) -> None:
        """Exact-cover matching covers cited sources/equalities when greedy reuses a parent fact."""
        from proof_export.or_convergence import match_equality_convergence

        parent = "main"
        b0 = "main_boundary_ordis_(andGate[i0,i1,p,b,c1])_((and30[p,i0,b,c1]))"
        b1 = "main_boundary_ordis_(andGate[i0,i1,p,b,c1])_((and31[p,i0,b,i1,c1]))"
        b2 = "main_boundary_ordis_(andGate[i0,i1,p,b,c1])_((and31[b,i0,p,i1,c1]))"
        b3 = "main_boundary_ordis_(andGate[i0,i1,p,b,c1])_((and30[p,i1,b,c1]))"
        cases = [
            (parse_mpl("(and30[p,i0,b,c1])"), b0),
            (parse_mpl("(and31[p,i0,b,i1,c1])"), b1),
            (parse_mpl("(and31[b,i0,p,i1,c1])"), b2),
            (parse_mpl("(and30[p,i1,b,c1])"), b3),
        ]
        target = parse_mpl("(in3[y,c1,i0,*])")
        dependencies = [
            (parse_mpl("(in3[y,i0,i0,*])"), "main"),
            (parse_mpl("(=[c1,i0])"), b0),
            (parse_mpl("(in3[i0,i1,i0,*])"), "main"),
            (parse_mpl("(=[y,i0])"), b3),
            (parse_mpl("(=[c1,i1])"), b3),
            (parse_mpl("(in3[y,i0,i0,*])"), b1),
            (parse_mpl("(=[c1,i0])"), b1),
            (parse_mpl("(in3[c,i0,i0,*])"), "main"),
            (parse_mpl("(=[y,c])"), b2),
            (parse_mpl("(=[c1,i0])"), b2),
        ]
        plan = match_equality_convergence(target, parent, cases, dependencies)
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual([entry["source"] for entry in plan], [0, 5, 7, 2])
        self.assertEqual([entry["equalities"] for entry in plan], [[1], [6], [8, 9], [3, 4]])
        # Negative: dropping case 2's branch equality leaves dep 7 unreachable/unused.
        self.assertIsNone(match_equality_convergence(target, parent, cases, dependencies[:8] + dependencies[9:]))
        # Negative: moving case 2's equality to sibling branch b1 makes index 5 and 8 mutually exclusive.
        sibling_deps = list(dependencies)
        sibling_deps[8] = (parse_mpl("(=[y,c])"), b1)
        self.assertIsNone(match_equality_convergence(target, parent, cases, sibling_deps))


if __name__ == "__main__":
    unittest.main()
