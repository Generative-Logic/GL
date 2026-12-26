# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Contradiction scopes with a positive product.

A contradiction scope `contradiction_<P>` assumes the negation of its product
`P`, a double negation cancelled (D-1014): `S` for
`P = !S`, `!P` for a positive `P`. The certificate pairs each scope's
assumption with its closing row by that rule, and the Lean replay concludes a
positive product by classical contradiction from the scope's assumption. A
negated-compound scope may be nested inside a positive one and cite the outer
assumption; the negated form renders as before.
"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from proof_export.certificate import _schema3_action_metadata
from proof_export.graph import Chapter, Dependency, ProofRow, parse_scoped_expression
from proof_export.lean import _render_chapter_steps
from proof_export.mpl import parse_mpl, to_mpl
from tests.lean_toolchain import LEAN_PROJECT, lean_environment, lean_executable

OUTER = "main_boundary_contradiction_(p[x])"
INNER = OUTER + "_boundary_contradiction_!(r[x])"


def proof_row(line, conclusion, namespace, tag, *dependencies):
    return ProofRow(line, parse_scoped_expression(conclusion), namespace, tag,
                    tuple(Dependency(parse_scoped_expression(text), scope)
                          for text, scope in dependencies))


class PositiveProductMetadataTests(unittest.TestCase):
    def metadata(self, rows):
        chapter = Chapter(Path("fixture.txt"), 0, "check_induction_condition", tuple(rows))
        return _schema3_action_metadata(chapter, {}, {}, {})

    def single_rows(self, seed="!(p[x])"):
        return (
            proof_row(1, "(p[x])", "main", "contradiction",
                      ("!(q[x])", OUTER), ("(q[x])", "main")),
            proof_row(2, "!(q[x])", OUTER, "implication"),
            proof_row(3, seed, OUTER, "task formulation"),
            proof_row(4, "(q[x])", "main", "task formulation"),
        )

    def nested_rows(self, inner_seed="(r[x])"):
        return (
            proof_row(1, "(p[x])", "main", "contradiction",
                      ("!(r[x])", OUTER), ("(r[x])", "main")),
            proof_row(2, "!(r[x])", OUTER, "contradiction",
                      ("(p[x])", INNER), ("!(p[x])", OUTER)),
            proof_row(3, "(p[x])", INNER, "implication"),
            proof_row(4, inner_seed, INNER, "task formulation"),
            proof_row(5, "!(p[x])", OUTER, "task formulation"),
            proof_row(6, "(r[x])", "main", "task formulation"),
        )

    def test_a_positive_product_scope_assumes_the_negated_product(self):
        metadata, contexts = self.metadata(self.single_rows())
        self.assertEqual(len(contexts), 1)
        context = contexts[0]
        self.assertEqual(context["namespace"], OUTER)
        self.assertEqual(context["scope_kind"], "contradiction_assumption")
        self.assertNotIn("parent_namespace", context)
        self.assertEqual(to_mpl(parse_mpl(context["compact"]["mpl"])), "!(p[x])")
        self.assertEqual(to_mpl(parse_mpl(context["template"]["mpl"])), "(>[]!(p[x])!(p[x]))")
        self.assertEqual(metadata[3], {"scope_namespace": OUTER})

    def test_a_negated_compound_scope_nests_inside_a_positive_one(self):
        metadata, contexts = self.metadata(self.nested_rows())
        by_namespace = {context["namespace"]: context for context in contexts}
        self.assertEqual([context["namespace"] for context in contexts], [OUTER, INNER])
        inner = by_namespace[INNER]
        self.assertEqual(inner["parent_namespace"], OUTER)
        self.assertEqual(inner["scope_kind"], "contradiction_assumption")
        self.assertEqual(to_mpl(parse_mpl(inner["template"]["mpl"])),
                         "(>[]!(p[x])(>[](r[x])(r[x])))")
        self.assertEqual(metadata[4], {"scope_namespace": INNER})
        self.assertEqual(metadata[5], {"scope_namespace": OUTER})

    def test_the_product_itself_as_the_assumption_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "does not assume the negated product"):
            self.metadata(self.single_rows(seed="(p[x])"))

    def test_an_inner_assumption_of_the_wrong_polarity_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "does not assume the negated product"):
            self.metadata(self.nested_rows(inner_seed="!(r[x])"))


# The scope names of the rendering fixtures. The scope contexts are those the
# certificate records (see the metadata tests above).
POSITIVE = "main_boundary_contradiction_(=[x,y])"
NESTED = POSITIVE + "_boundary_contradiction_!(=[y,x])"
NEGATED = "main_boundary_contradiction_!(=[x,y])"


def contradiction_context(namespace, template, compact, parent=None):
    context = {"namespace": namespace, "scope_kind": "contradiction_assumption",
               "template": {"mpl": template}, "compact": {"mpl": compact}}
    if parent is not None:
        context["parent_namespace"] = parent
    return context


class ChapterBuilder:
    """Neutral certificate steps of one chapter, numbered from 1."""

    def __init__(self):
        self.steps = []

    def row(self, expression, action, namespace, dependencies=(), source_tag=None, **metadata):
        index = len(self.steps) + 1
        step = {"id": f"chapter_1_line_{index}", "source_line": index,
                "namespace": namespace, "action": action, "source_tag": source_tag or action,
                "conclusion": {"mpl": expression}, "dependencies": list(dependencies),
                **metadata}
        self.steps.append(step)
        return {"step": step["id"], "namespace": namespace,
                "source_kind": "local_step", "expression": step["conclusion"]}

    def chapter(self, contexts):
        return {"steps": self.steps, "scope_contexts": contexts,
                "variable_types": {"x": "element", "y": "element"}}


def render(chapter, assumptions):
    lines, manifest = _render_chapter_steps(chapter, "positive_contradiction", assumptions, {},
                                            ambient_variables={"x", "y"})
    assert len(manifest) == len(chapter["steps"])
    return "\n".join(lines)


def positive_chapter():
    """Given y = x, assume not x = y, derive not y = x there: x = y."""
    builder = ChapterBuilder()
    given = builder.row("(=[y,x])", "assume", "main")
    seed = builder.row("!(=[x,y])", "assume", POSITIVE, scope_namespace=POSITIVE)
    inside = builder.row("!(=[y,x])", "inequality_symmetric", POSITIVE, [seed])
    builder.row("(=[x,y])", "ex_falso", "main", [inside, given], source_tag="contradiction")
    return builder.chapter([contradiction_context(
        POSITIVE, "(>[]!(=[x,y])!(=[x,y]))", "!(=[x,y])")])


def nested_chapter():
    """Given y = x, assume not x = y; inside, assume y = x, derive x = y and
    refute it with the outer assumption (not y = x at the outer scope); with
    the given y = x the outer scope is refuted: x = y."""
    builder = ChapterBuilder()
    outer_seed = builder.row("!(=[x,y])", "assume", POSITIVE, scope_namespace=POSITIVE)
    inner_seed = builder.row("(=[y,x])", "assume", NESTED, scope_namespace=NESTED)
    inside = builder.row("(=[x,y])", "equality_symmetric", NESTED, [inner_seed])
    inner_product = builder.row("!(=[y,x])", "ex_falso", POSITIVE, [inside, outer_seed],
                                source_tag="contradiction")
    given = builder.row("(=[y,x])", "assume", "main")
    builder.row("(=[x,y])", "ex_falso", "main", [inner_product, given], source_tag="contradiction")
    return builder.chapter([
        contradiction_context(POSITIVE, "(>[]!(=[x,y])!(=[x,y]))", "!(=[x,y])"),
        contradiction_context(NESTED, "(>[]!(=[x,y])(>[](=[y,x])(=[y,x])))", "(=[y,x])",
                              parent=POSITIVE),
    ])


def negated_chapter():
    """The negated-compound form: given not y = x, assume x = y, derive
    y = x there: not x = y."""
    builder = ChapterBuilder()
    given = builder.row("!(=[y,x])", "assume", "main")
    seed = builder.row("(=[x,y])", "assume", NEGATED, scope_namespace=NEGATED)
    inside = builder.row("(=[y,x])", "equality_symmetric", NEGATED, [seed])
    builder.row("!(=[x,y])", "ex_falso", "main", [inside, given], source_tag="contradiction")
    return builder.chapter([contradiction_context(
        NEGATED, "(>[](=[x,y])(=[x,y]))", "(=[x,y])")])


def proof_of(text, fact):
    """The proof lines of one emitted fact, its `have` line excluded."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"  have {fact} "))
    end = next((i for i in range(start + 1, len(lines)) if not lines[i].startswith("    ")), len(lines))
    return lines[start + 1:end]


class PositiveProductRenderingTests(unittest.TestCase):
    def test_a_positive_product_is_concluded_by_contradiction(self):
        text = render(positive_chapter(), {"(=[y,x])": "premise"})
        self.assertEqual(proof_of(text, "row_4"), [
            "    apply Classical.byContradiction",
            "    intro contradiction_assumption",
            "    have scoped_contradiction := row_3 contradiction_assumption",
            "    exact scoped_contradiction row_1",
        ])

    def test_the_nested_scope_cites_the_outer_assumption(self):
        text = render(nested_chapter(), {"(=[y,x])": "premise"})
        inner = proof_of(text, "row_4")
        self.assertNotIn("    apply Classical.byContradiction", inner)
        self.assertEqual(inner[-4:], [
            "    intro contradiction_assumption",
            "    have scoped_contradiction := row_1 scope_premise_1",
            "    have scoped_contradiction_2 := row_3 scope_premise_1 contradiction_assumption",
            "    exact scoped_contradiction scoped_contradiction_2",
        ])
        self.assertEqual(proof_of(text, "row_6"), [
            "    apply Classical.byContradiction",
            "    intro contradiction_assumption",
            "    have scoped_contradiction := row_4 contradiction_assumption",
            "    exact scoped_contradiction row_5",
        ])

    def test_the_negated_form_introduces_its_assumption_only(self):
        text = render(negated_chapter(), {"!(=[y,x])": "premise"})
        self.assertNotIn("Classical.byContradiction", text)
        self.assertEqual(proof_of(text, "row_4"), [
            "    intro contradiction_assumption",
            "    have scoped_contradiction_2 := row_3 contradiction_assumption",
            "    exact row_1 scoped_contradiction_2",
        ])

    def test_a_positive_product_of_a_scope_assuming_it_is_rejected(self):
        """The negated form's scope assumes x = y; it cannot close into x = y."""
        chapter = negated_chapter()
        chapter["steps"][-1]["conclusion"]["mpl"] = "(=[x,y])"
        with self.assertRaisesRegex(AssertionError, "does not assume the negated product"):
            render(chapter, {"!(=[y,x])": "premise"})

    def test_kernel_checks_both_polarities_and_the_nested_scope(self):
        source = ""
        for chapter, premise, fact, statement in (
                (positive_chapter(), "y = x", "row_4", "x = y"),
                (nested_chapter(), "y = x", "row_6", "x = y"),
                (negated_chapter(), "¬ (y = x)", "row_4", "¬ (x = y)")):
            assumptions = {"!(=[y,x])" if premise.startswith("¬") else "(=[y,x])": "premise"}
            source += ("example {α : Type} (x y : α) (premise : " + premise + ") : "
                       + statement + " := by\n" + render(chapter, assumptions)
                       + f"\n  exact {fact}\n\n")
        with tempfile.TemporaryDirectory(prefix="positive_contradiction_") as directory:
            path = Path(directory) / "PositiveContradiction.lean"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run([lean_executable(), str(path)],
                cwd=LEAN_PROJECT, env=lean_environment(),
                text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + "\n" + source)


if __name__ == "__main__":
    unittest.main()
