# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A supplied OR conclusion that Peano proves by goal-driven OR integration at `main`.

Release 16's scratch run `r16scope` supplied Peano the conjecture
`(>[a,b](in2[a,b,s])!(&!(&(in[b,N])!(=[b,i0]))!(=[a,b])))`: for s(a) = b, b is a
natural number other than 0, or a = b. Peano proved it as `or1[y,N,i0,x]` in
chapter 118, whose `or branch proven` row integrates the theorem's own OR goal
in the goal-driven branch
`main_boundary_(or1[y,N,i0,x])_subproof_orint_(or1[y,N,i0,x])_((=[x,y]))`. The
branch assumes the peer complement `!(and7[y,N,i0])` and splits it into the
cases `!(in[y,N])` and `(=[y,i0])`; the first case is refuted by the positive
fact `(in[y,N])` at `main`. `tests/fixtures/peano_or_goal/` holds that chapter
byte for byte and, in `context.json`, the certificate inputs of its definition
closure and of its six cited theorems, as the run's export built them.

Before the repair the schema-2 certificate gave the chapter no scope contexts
(the renderer asserted `namespace in scope_contexts`), the schema-3 metadata
pass rejected the goal-driven namespace, and the OR convergence rejected a
negative case refuted by its positive complement.
"""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import proof_export.certificate as certificate_module
import proof_export.lean as lean_module
from proof_export.certificate import ACTION_BY_TAG
from proof_export.graph import Chapter, Dependency, ProofRow, ScopedExpression, _load_chapter
from proof_export.mpl import alpha_key, parse_mpl, to_mpl
from proof_export.or_convergence import convergence_cases
from tests.lean_toolchain import LEAN_PROJECT, lean_environment, lean_executable
from tests.test_lean_scoped_or import PARENT, introduction_fixture

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "peano_or_goal"
CHAPTER_FILE = FIXTURE / "118_single_chapter_proof.txt"
CONTEXT = json.loads((FIXTURE / "context.json").read_text(encoding="utf-8"))
GOAL = "(or1[y,N,i0,x])"
BARE = "orint_(or1[y,N,i0,x])_((=[x,y]))"
BRANCH = "main_boundary_" + GOAL + "_subproof_" + BARE
CASE = BRANCH + "_boundary_ordis_!(and7[y,N,i0])_((=[y,i0]))"
SCOPE_KEYS = {"scope_namespace", "scope_context", "or_definition_head", "branch_namespace",
              "selected_case", "or_equality_plan"}


def load_chapter() -> Chapter:
    """Chapter 118 as the processed proof graph holds it."""
    return _load_chapter(CHAPTER_FILE, 118, "single_chapter_proof")


def main_rows(chapter: Chapter) -> Chapter:
    """The chapter's rows that stand at `main` and cite only `main`: a chapter without a scope."""
    return replace(chapter, rows=tuple(
        row for row in chapter.rows
        if row.namespace == "main" and all(item.namespace == "main" for item in row.dependencies)))


def renamed(chapter: Chapter, old: str, new: str) -> Chapter:
    """The chapter with every namespace prefix `old` written `new`."""
    def name(namespace: str) -> str:
        return new + namespace[len(old):] if namespace.startswith(old) else namespace
    return replace(chapter, rows=tuple(
        replace(row, namespace=name(row.namespace),
                dependencies=tuple(replace(item, namespace=name(item.namespace)) for item in row.dependencies))
        for row in chapter.rows))


def signatures() -> dict[str, tuple[str, ...]]:
    """The signatures the certificate builder gives `_chapter_certificate`."""
    return {head: tuple(kinds) for head, kinds in CONTEXT["signatures"].items()}


def selected_theorems() -> dict[str, list[dict[str, object]]]:
    """The six cited Peano theorems, alpha-keyed as the certificate builder keys them."""
    references: dict[str, list[dict[str, object]]] = {}
    for reference in CONTEXT["theorem_references"]:
        references.setdefault(alpha_key(parse_mpl(reference["theorem"]["mpl"])), []).append(reference)
    return references


def chapter_certificate(chapter: Chapter | None = None) -> dict:
    """The schema-2 (Peano) certificate record of a chapter."""
    return certificate_module._chapter_certificate(
        chapter or load_chapter(), signatures(), selected_theorems(), {},
        certificate_schema=2, binary_entries=CONTEXT["binary_entries"])


def metadata(chapter: Chapter):
    """The schema-3 action metadata and scope contexts of a chapter."""
    return certificate_module._schema3_action_metadata(
        chapter, CONTEXT["binary_entries"], selected_theorems(), signatures())


def render_theorem():
    """Lean lines and manifest of the OR conclusion, rendered as `render_peano_theory` renders it."""
    theorem = {**CONTEXT["theorem"], "chapters": [chapter_certificate()]}
    return lean_module._render_single_chapter_theorem(
        theorem, "AnchorPeano", CONTEXT["binary_definitions"], signatures=CONTEXT["types"])


def cited_hypothesis(record: dict[str, object]) -> str:
    """A cited Peano theorem as a section variable with the declaration's own binders and statement."""
    header, _, _, _, _ = lean_module._theorem_header(record, {}, "AnchorPeano")
    binders = " ".join(line.strip() for line in header[1:-1])
    statement = header[-1].strip()
    assert statement.startswith(": ") and statement.endswith(" := by")
    return f"variable ({record['id']} : ∀ {binders}, {statement[2:-len(' := by')]})"


def run_lean(source: str, name: str) -> subprocess.CompletedProcess:
    """Compile one Lean file with the export's toolchain."""
    with tempfile.TemporaryDirectory(prefix="peano_or_goal_") as directory:
        path = Path(directory) / name
        path.write_text(source, encoding="utf-8")
        return subprocess.run([lean_executable(), str(path)], cwd=LEAN_PROJECT, env=lean_environment(),
                              text=True, encoding="utf-8", stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=600)


class PeanoOrGoalCertificateTests(unittest.TestCase):
    """The schema-2 certificate and Lean rendering of chapter 118."""

    def test_schema2_chapter_records_its_two_scope_contexts(self):
        contexts = {context["namespace"]: context for context in chapter_certificate()["scope_contexts"]}
        self.assertEqual(set(contexts), {BRANCH, CASE})
        branch = contexts[BRANCH]
        self.assertEqual((branch["scope_kind"], branch["parent_namespace"], branch["definition_head"],
                          branch["selected_case"]), ("or_integration", "main", "or1", 1))
        self.assertEqual(branch["template"]["mpl"], "(>[]!(and7[y,N,i0])(=[x,y]))")
        case = contexts[CASE]
        self.assertEqual((case["scope_kind"], case["parent_namespace"], case["definition_head"]),
                         ("or_branch", BRANCH, "and7"))

    def test_rows_outside_main_carry_their_scope_metadata(self):
        steps = {step["source_line"]: step for step in chapter_certificate()["steps"]}
        self.assertEqual({line for line, step in steps.items() if SCOPE_KEYS & set(step)}, {1, 28, 29, 32, 33})
        self.assertEqual((steps[1]["or_definition_head"], steps[1]["branch_namespace"], steps[1]["selected_case"]),
                         ("or1", BRANCH, 1))
        self.assertEqual(steps[33]["scope_namespace"], BRANCH)
        self.assertEqual(steps[32]["scope_namespace"], CASE)
        self.assertEqual((steps[28]["or_definition_head"], steps[29]["or_definition_head"]), ("and7", "and7"))

    def test_chapter_without_scope_records_nothing_new(self):
        record = chapter_certificate(main_rows(load_chapter()))
        self.assertNotIn("scope_contexts", record)
        self.assertFalse(any(SCOPE_KEYS & set(step) for step in record["steps"]))
        full = {step["id"]: step for step in chapter_certificate()["steps"]}
        self.assertEqual(len(record["steps"]), 51)
        for step in record["steps"]:
            self.assertEqual(step, full[step["id"]])

    def test_chapter_opens_scope(self):
        self.assertTrue(certificate_module._chapter_opens_scope(load_chapter()))
        self.assertFalse(certificate_module._chapter_opens_scope(main_rows(load_chapter())))
        only_citation = replace(load_chapter(), rows=tuple(
            row for row in load_chapter().rows if row.source_line == 1))
        self.assertTrue(certificate_module._chapter_opens_scope(only_citation))

    def test_schema2_scope_metadata_keeps_only_the_scope_fields(self):
        scope_metadata, contexts = certificate_module._schema2_scope_metadata(
            load_chapter(), CONTEXT["binary_entries"], selected_theorems(), signatures())
        self.assertEqual(set(scope_metadata), {1, 28, 29, 32, 33})
        self.assertTrue(all(set(record) <= certificate_module.SCOPE_METADATA_KEYS
                            for record in scope_metadata.values()))
        self.assertEqual([context["namespace"] for context in contexts],
                         [context["namespace"] for context in metadata(load_chapter())[1]])
        with self.assertRaises(AssertionError):
            certificate_module._schema2_scope_metadata(
                main_rows(load_chapter()), CONTEXT["binary_entries"], selected_theorems(), signatures())

    def test_every_row_renders_with_an_emitted_disposition(self):
        lines, manifest = render_theorem()
        chapter = manifest["chapters"][0]
        self.assertEqual(chapter["source_row_count"], 84)
        self.assertEqual(len(chapter["dispositions"]), 84)
        self.assertTrue(all(item["status"] == "emitted" for item in chapter["dispositions"]))
        proof = "\n".join(lines)
        self.assertEqual(proof.count("exact False.elim (branch_compact (row_55))"), 2)
        for shortcut in ("sorry", "admit", "axiom", "opaque", "unsafe"):
            self.assertNotIn(shortcut, proof)

    def test_kernel_checks_the_or_conclusion(self):
        lines, _ = render_theorem()
        definitions = lean_module.render_definitions(
            {"binary_definitions": CONTEXT["binary_definitions"], "types": CONTEXT["types"]})
        definitions = definitions.split("import GLExport.ProofSupport\n", 1)[1]
        cited = [cited_hypothesis(record) for record in CONTEXT["cited_theorems"]]
        source = "\n".join([
            (LEAN_PROJECT / "GLExport" / "ProofSupport.lean").read_text(encoding="utf-8"),
            definitions,
            "namespace GLExport", "universe u", "set_option linter.unusedVariables false",
            "section CitedTheorems", *cited,
            "include " + " ".join(str(record["id"]) for record in CONTEXT["cited_theorems"]),
            *lines, "end CitedTheorems", "end GLExport", ""])
        self.assertIn("theorem peano_source_058", source)
        result = run_lean(source, "PeanoOrGoal.lean")
        self.assertEqual(result.returncode, 0, result.stdout)


class GoalDrivenOrIntegrationTests(unittest.TestCase):
    """The goal-driven OR-integration family in the certificate's scope pass."""

    def test_split_subproof_payload(self):
        split = certificate_module._split_subproof_payload
        self.assertEqual(split(GOAL + "_subproof_" + BARE), (GOAL, BARE))
        self.assertEqual(split("!" + GOAL + "_subproof_" + BARE), ("!" + GOAL, BARE))
        self.assertEqual(split("(>[a](in[a,N])(=[a,b]))_subproof_(implication5[N,b])"),
                         ("(>[a](in[a,N])(=[a,b]))", "(implication5[N,b])"))
        for payload in (BARE, "(implication5[N,b])", "contradiction_!(in[x,N])", "ordis_(or4[N,x,s,i0])_((=[i0,x]))"):
            self.assertIsNone(split(payload))
        for payload in ("(or1[y,N,i0,x]_subproof_" + BARE, GOAL + "_subproof_"):
            with self.subTest(payload=payload), self.assertRaises(AssertionError):
                split(payload)

    def test_goal_prefix_changes_the_name_only(self):
        goal_driven_metadata, goal_driven_contexts = metadata(load_chapter())
        bare_metadata, bare_contexts = metadata(renamed(load_chapter(), BRANCH, "main_boundary_" + BARE))
        rename = lambda value: json.loads(json.dumps(value).replace(BRANCH, "main_boundary_" + BARE))
        self.assertEqual(len(goal_driven_contexts), 2)
        self.assertEqual(rename(goal_driven_contexts), bare_contexts)
        self.assertEqual({key: rename(value) for key, value in goal_driven_metadata.items()}, bare_metadata)

    def test_goal_driven_branch_below_main_asserts(self):
        chapter, definitions, _ = introduction_fixture()
        bare = PARENT + "_boundary_orint_(or99[x,y,z])_((=[x,y]))"
        goal_driven = PARENT + "_boundary_(or99[x,y,z])_subproof_orint_(or99[x,y,z])_((=[x,y]))"
        certificate_module._schema3_action_metadata(chapter, definitions, {}, {})
        with self.assertRaisesRegex(AssertionError, "on main only"):
            certificate_module._schema3_action_metadata(renamed(chapter, bare, goal_driven), definitions, {}, {})

    def test_goal_that_is_no_expression_asserts(self):
        for goal in ("(or1[y,N,i0 x])", "(or1[y,N,i0,x])(=[x,y])"):
            with self.subTest(goal=goal), self.assertRaises(AssertionError):
                metadata(renamed(load_chapter(), BRANCH, "main_boundary_" + goal + "_subproof_" + BARE))

    def test_goal_driven_branch_of_another_disjunct_asserts(self):
        other = "main_boundary_" + GOAL + "_subproof_orint_(or1[y,N,i0,x])_((=[y,x]))"
        with self.assertRaises(AssertionError):
            metadata(renamed(load_chapter(), BRANCH, other))


MIRROR_PARENT = "main_boundary_(implication97[y,z,w])"
MIRROR_CHILD = MIRROR_PARENT + "_boundary_ordis_!(and97[x,y,z,w])_(!(=[x,y]))"
MIRROR_SOURCE = "!(and97[x,y,z,w])"
MIRROR_CASE = "!(=[x,y])"
MIRROR_FACT = "(=[z,w])"
MIRROR_TEMPLATE = "(>[x]" + MIRROR_SOURCE + "(>[]" + MIRROR_FACT + MIRROR_CASE + "))"
MIRROR_DEFINITIONS = {
    "and97": {"arity": 4, "category": "and", "elements": ["(=[u_1,u_2])", "(=[u_3,u_4])"]},
    "implication97": {"arity": 3, "category": "implication",
                      "elements": ["!(and97[1,u_1,u_2,u_3])", "(=[u_2,u_3])", "!(=[1,u_1])"]},
}


def mirror_fixture(fact: str = MIRROR_FACT) -> dict:
    """An OR convergence over `¬(x = y ∧ z = w)` whose case `¬ z = w` is refuted by the fact `z = w`."""
    parent = {"namespace": MIRROR_PARENT, "compact": {"mpl": "(implication97[y,z,w])"},
              "template": {"mpl": MIRROR_TEMPLATE}, "definition_head": "implication97"}
    child = {"namespace": MIRROR_CHILD, "parent_namespace": MIRROR_PARENT, "scope_kind": "or_branch",
             "compact": {"mpl": MIRROR_SOURCE},
             "template": {"mpl": "(>[x]" + MIRROR_SOURCE + "(>[]" + MIRROR_FACT + "(>[]" + MIRROR_CASE
                                  + MIRROR_CASE + ")))"}}
    steps = []

    def row(expression, action, namespace, dependencies, **step_metadata):
        number = len(steps) + 1
        step = {"id": f"chapter_1_line_{number}", "source_line": number, "source_tag": action,
                "action": action, "namespace": namespace, "conclusion": {"mpl": expression},
                "dependencies": dependencies, **step_metadata}
        steps.append(step)
        return {"step": step["id"], "namespace": namespace, "expression": step["conclusion"]}

    template = {"namespace": "main", "source_kind": "integration_goal_template", "expression": {"mpl": MIRROR_TEMPLATE}}
    source = row(MIRROR_SOURCE, "integration_premise", MIRROR_PARENT, [template], scope_namespace=MIRROR_PARENT)
    refutation = row(fact, "integration_premise", MIRROR_PARENT, [template], scope_namespace=MIRROR_PARENT)
    branch = row(MIRROR_CASE, "or_branch", MIRROR_CHILD, [source], scope_namespace=MIRROR_CHILD)
    row(MIRROR_CASE, "or_eliminate", MIRROR_PARENT, [source, branch, refutation], or_definition_head="and97")
    return {"steps": steps, "scope_contexts": [parent, child],
            "variable_types": {name: "element" for name in ("x", "y", "z", "w")}}


EQUALITY_PARENT = "main_boundary_(implication96[N,n,g,Q])"
EQUALITY_OR = "(or96[i,n,Q])"
EQUALITY_TARGET = "(existence90[N,i,g])"
EQUALITY_SOURCE = "(existence90[N,n,g])"
EQUALITY_FACT = "(in[i,Q])"
EQUALITY_TEMPLATE = ("(>[i]" + EQUALITY_OR + "(>[]" + EQUALITY_SOURCE + "(>[]" + EQUALITY_FACT
                     + EQUALITY_TARGET + ")))")
EQUALITY_DEFINITIONS = {
    "or96": {"arity": 3, "category": "or", "signature": "(or96[u_1,u_2,u_3])",
             "elements": ["(=[u_1,u_2])", "!(in[u_1,u_3])"]},
    "existence90": {"arity": 3, "category": "existence", "signature": "(existence90[u_1,u_2,u_3])",
                    "elements": ["(in[1,u_1])", "(in2[u_2,1,u_3])"]},
    "implication96": {"arity": 4, "category": "implication", "signature": "(implication96[u_1,u_2,u_3,u_4])",
                      "elements": ["(or96[1,u_2,u_4])", "(existence90[u_1,u_2,u_3])", "(in[1,u_4])",
                                   "(existence90[u_1,1,u_3])"]},
}


def equality_fixture() -> dict:
    """An equality-supported OR convergence whose retired case `¬ i ∈ Q` is refuted by the fact `i ∈ Q`."""
    def scoped(text, goal=False):
        return ScopedExpression(parse_mpl(text), text + ("_integration_goal" if goal else ""),
                                "integration_goal" if goal else "ordinary")

    (_, equal_case), (_, retired_case) = convergence_cases(parse_mpl(EQUALITY_OR), EQUALITY_PARENT,
                                                           EQUALITY_DEFINITIONS)
    compact = "(implication96[N,n,g,Q])"
    rows = (
        ProofRow(1, scoped(EQUALITY_TEMPLATE, True), "main", "expansion for integration",
                 (Dependency(scoped(compact, True), "main"),)),
        ProofRow(2, scoped(EQUALITY_OR), EQUALITY_PARENT, "premise element",
                 (Dependency(scoped(EQUALITY_TEMPLATE, True), "main"),)),
        ProofRow(3, scoped(EQUALITY_SOURCE), EQUALITY_PARENT, "premise element",
                 (Dependency(scoped(EQUALITY_TEMPLATE, True), "main"),)),
        ProofRow(4, scoped(EQUALITY_FACT), EQUALITY_PARENT, "premise element",
                 (Dependency(scoped(EQUALITY_TEMPLATE, True), "main"),)),
        ProofRow(5, scoped("(=[i,n])"), equal_case, "or disintegration",
                 (Dependency(scoped(EQUALITY_OR), EQUALITY_PARENT),)),
        ProofRow(6, scoped("!(in[i,Q])"), retired_case, "or disintegration",
                 (Dependency(scoped(EQUALITY_OR), EQUALITY_PARENT),)),
        ProofRow(7, scoped(EQUALITY_TARGET), EQUALITY_PARENT, "or convergence",
                 (Dependency(scoped(EQUALITY_OR), EQUALITY_PARENT),
                  Dependency(scoped(EQUALITY_SOURCE), EQUALITY_PARENT),
                  Dependency(scoped("(=[i,n])"), equal_case),
                  Dependency(scoped(EQUALITY_FACT), EQUALITY_PARENT))),
        ProofRow(8, scoped(compact), "main", "validity name",
                 (Dependency(scoped(EQUALITY_TARGET), EQUALITY_PARENT),)),
    )
    chapter = Chapter(Path("or_equality_mirror_fixture.txt"), 1, "single_chapter_proof", rows)
    row_metadata, contexts = certificate_module._schema3_action_metadata(chapter, EQUALITY_DEFINITIONS, {}, {})
    steps, produced = [], {}
    for row in rows:
        if row.tag in {"expansion for integration", "validity name"}:
            continue
        dependencies = []
        for item in row.dependencies:
            entry = {"namespace": item.namespace, "expression": {"mpl": to_mpl(item.expression)}}
            if item.scoped_expression.proof_scope == "integration_goal":
                entry["source_kind"] = "integration_goal_template"
            else:
                entry["step"] = produced[(to_mpl(item.expression), item.namespace)]
            dependencies.append(entry)
        step = {"id": f"chapter_1_line_{row.source_line}", "source_line": row.source_line,
                "source_tag": row.tag, "action": ACTION_BY_TAG[row.tag], "namespace": row.namespace,
                "conclusion": {"mpl": to_mpl(row.conclusion.expression)}, "dependencies": dependencies,
                **row_metadata.get(row.source_line, {})}
        steps.append(step)
        produced[(to_mpl(row.conclusion.expression), row.namespace)] = step["id"]
    return {"steps": steps, "scope_contexts": contexts,
            "variable_types": {"N": "unary_relation", "n": "element", "g": "binary_relation",
                               "i": "element", "Q": "unary_relation"}}


class MirroredCaseRefutationTests(unittest.TestCase):
    """A negative case `¬ X` refuted by the positive fact `X` in an OR convergence."""

    def test_refutes_case(self):
        refutes = lean_module._refutes_case
        self.assertTrue(refutes(parse_mpl("!(=[x,y])"), parse_mpl("(=[x,y])")))
        self.assertTrue(refutes(parse_mpl("(=[x,y])"), parse_mpl("!(=[x,y])")))
        self.assertFalse(refutes(parse_mpl("(=[x,z])"), parse_mpl("!(=[x,y])")))
        self.assertFalse(refutes(parse_mpl("(=[x,y])"), parse_mpl("(=[x,y])")))
        self.assertFalse(refutes(parse_mpl("!(=[x,y])"), parse_mpl("!(=[x,y])")))

    def test_case_refutation(self):
        refutation = lean_module._case_refutation
        self.assertEqual(refutation(parse_mpl("(=[x,y])"), parse_mpl("!(=[x,y])"), "row_3 a"),
                         "False.elim (row_3 a branch_compact)")
        self.assertEqual(refutation(parse_mpl("!(=[x,y])"), parse_mpl("(=[x,y])"), "row_3 a"),
                         "False.elim (branch_compact (row_3 a))")
        for case, fact in (("!(=[x,y])", "(=[x,z])"), ("(=[x,y])", "(=[x,y])")):
            with self.subTest(case=case, fact=fact), self.assertRaises(AssertionError):
                refutation(parse_mpl(case), parse_mpl(fact), "row_3")

    def render_mirror(self, chapter):
        return lean_module._render_chapter_steps(chapter, "mirror", {}, {}, ambient_variables={"y", "z", "w"},
                                                 binary_definitions=MIRROR_DEFINITIONS)

    def test_kernel_checks_a_negative_case_refuted_by_its_positive_complement(self):
        lines, manifest = self.render_mirror(mirror_fixture())
        body = "\n".join(lines)
        self.assertIn("simp only [gl_and97, notAndIffNotOrNot, notNotIff] at or_cases", body)
        self.assertIn("exact False.elim (branch_compact (scoped_fact_3))", body)
        self.assertEqual(len(manifest), 4)
        source = ((LEAN_PROJECT / "GLExport" / "ProofSupport.lean").read_text(encoding="utf-8")
                  + "\nopen GLExport\n"
                  "def gl_and97 {α : Type} (x y z w : α) : Prop := (x = y ∧ z = w)\n"
                  "example {α : Type} (y z w : α) : ∀ x, ¬ gl_and97 x y z w → z = w → ¬ (x = y) := by\n"
                  + body + "\n  exact row_4\n")
        result = run_lean(source, "MirroredCase.lean")
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + source)

    def test_fact_that_is_no_complement_asserts(self):
        with self.assertRaises(AssertionError):
            self.render_mirror(mirror_fixture("(=[z,x])"))

    def test_kernel_checks_a_retired_case_refuted_by_its_positive_complement(self):
        chapter = equality_fixture()
        plan = chapter["steps"][-1]["or_equality_plan"]
        self.assertEqual(plan, [{"source": 0, "equalities": [1], "retired": False},
                                {"source": 2, "equalities": [], "retired": True}])
        lines, _ = lean_module._render_chapter_steps(chapter, "mirror_equality", {}, {},
            ambient_variables={"N", "n", "g", "Q"}, binary_definitions=EQUALITY_DEFINITIONS)
        body = "\n".join(lines)
        self.assertIn("exact False.elim (branch_compact (case_support_0))", body)
        source = ("def gl_existence90 {α : Type} (N : α → Prop) (i : α) (g : α → α → Prop) : Prop :="
                  " ∃ p, N p ∧ g i p\n"
                  "def gl_or96 {α : Type} (i n : α) (Q : α → Prop) : Prop := i = n ∨ ¬ Q i\n"
                  "example {α : Type} (N : α → Prop) (n : α) (g : α → α → Prop) (Q : α → Prop) :"
                  " ∀ i, gl_or96 i n Q → gl_existence90 N n g → Q i → gl_existence90 N i g := by\n"
                  + body + f"\n  exact row_{chapter['steps'][-1]['source_line']}\n")
        result = run_lean(source, "MirroredRetiredCase.lean")
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + source)


if __name__ == "__main__":
    unittest.main()
