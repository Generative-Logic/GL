"""Operation grouping retains formal rows, scope ownership and public outputs."""

import unittest
from unittest.mock import Mock, patch
import visu_helpers
from tests.project_notations import NOTATIONS, SLOT_LETTERS  # noqa: E402
import generate_full_proof_graph as generator
from collections import defaultdict
from proof_reader import (
    row_node,
    block_node,
    expanded_rows,
    schedule_nodes,
    unit_requirements,
    contracts_acyclically,
    reader_plan,
    reader_metrics,
    free_names,
    reachable,
    hypothesis_firings,
    integration_application,
    producers_first,
    private_support,
    firing_part,
    firing_premises,
    prepared_parts,
    repeated_rows,
    displayed,
)
from proof_reader_html import (
    render_reader_proof,
    complete_caption,
    notation_toggle_html,
    notation_preference_script,
    induction_part_numbers,
    theorem_citation_label,
    disintegration_witnesses,
    firing_header,
    preparation_header,
    prepared_marks,
    marker_html,
    displayed_users,
    step_link,
    step_list,
    common_list,
    block_link,
    firing_links,
    finishing_block,
    _free_witness_arguments,
)
from proof_hierarchy import resolved_dependencies, resolved_citations, theorem_alpha_keys


def disintegration_rows():
    return [
        [
            "(=[a,a])",
            "main",
            "implication",
            "(>[](in[a,N])(=[a,a]))",
            "main",
            "(in[a,N])",
            "main",
        ],
        ["(>[](in[a,N])(=[a,a]))", "main", "task formulation"],
        ["(in[a,N])", "main", "disintegration", "(&(in[a,N])(in[b,N]))", "main"],
        ["(&(in[a,N])(in[b,N]))", "main", "expansion", "(and9[a,b,N])", "main"],
        ["(and9[a,b,N])", "main", "task formulation"],
    ]


class ReaderPlanTests(unittest.TestCase):
    def test_induction_parts_share_the_parent_chapter_and_start_at_one(self):
        self.assertEqual(induction_part_numbers(300), ("300.1", "300.2", "300.3"))
        self.assertEqual(induction_part_numbers(0), ("0.1", "0.2", "0.3"))
        with self.assertRaises(AssertionError):
            induction_part_numbers(-1)

    def test_reflexivity_citation_shows_its_expression_and_axiom_without_a_row_link(self):
        rule = "(>[x](=[x,x])(in[x,N]))"
        rows = [["(in[a,N])", "main", "implication", rule, "main", "(=[a,a])", "main"]]
        readable = visu_helpers.ReadableForm({}, {}, NOTATIONS, structured_implications=True)
        with patch.object(generator, "_readable_form_for_render", readable), patch.object(
            generator, "_resolve_theorem_target", lambda expression: "chapter12.html"
        ):
            text = render_reader_proof(rows, "c20s0", generator, [rule])
        self.assertIn('data-text="(=[a,a])"', text)
        self.assertIn('<span class="citation-axiom">(reflexivity)</span>', text)
        self.assertIn('<span title="(=[a,a])">(reflexivity)</span>', text)
        self.assertNotIn('>(reflexivity)</a>', text)

    def test_theorem_citations_name_their_chapter(self):
        self.assertEqual(theorem_citation_label("chapter12.html"), "chapter 12")
        self.assertEqual(theorem_citation_label("chapter401.html"), "chapter 401")
        self.assertEqual(theorem_citation_label(None), "theorem")
        self.assertEqual(theorem_citation_label("../proofs/chapter12.html"), "chapter 12 ↗")
        self.assertEqual(theorem_citation_label("../../full_proof_graph/chapter8.html"), "chapter 8 ↗")
        for url in ("chapter12.html#entry3", "https://example.com/chapter12.html", "chapter.html"):
            with self.assertRaises(AssertionError):
                theorem_citation_label(url)
        rule = "(>[x](in[x,N])(=[x,x]))"
        rows = [
            ["(=[a,a])", "main", "implication", rule, "main", "(in[a,N])", "main"],
            ["(in[a,N])", "main", "task formulation"],
        ]
        readable = visu_helpers.ReadableForm({}, {}, NOTATIONS, structured_implications=True)
        with patch.object(generator, "_readable_form_for_render", readable), patch.object(
            generator, "_resolve_theorem_target", lambda expression: "chapter12.html"
        ):
            text = render_reader_proof(rows, "c20s0", generator, [rule])
        common = text.split('data-row-index="0"', 1)[1].split(
            'class="common-citations">', 1
        )[1].split("</span>", 1)[0]
        self.assertIn('href="chapter12.html"', common)
        self.assertIn(">(chapter 12)</a>", common)
        self.assertNotIn("(theorem)", text)

    def test_witness_arguments_respect_nested_lexical_binders(self):
        expression = visu_helpers.parse_mpl(
            "(&(in[v1,N])!(>[v2](in[v2,N])(in[v2,V1])))"
        )
        self.assertEqual(_free_witness_arguments(expression), {"v1", "N", "V1"})
        with self.assertRaises(AssertionError):
            _free_witness_arguments(object())

    def test_disintegration_witnesses_are_used_formal_binders_in_proof_order(self):
        source = "!(>[v7,V3,unused](in[v7,N])!(&(in[v7,V3])(in[V3,S])))"
        rows = [
            ["(in[V3,S])", "main", "disintegration", source, "main"],
            ["(in[v7,V3])", "main", "disintegration", source, "main"],
            [source, "main", "expansion", "(bundle[N,S])", "main"],
        ]
        block = {
            "kind": "disintegration",
            "members": frozenset(range(3)),
            "namespace": "main",
        }
        self.assertEqual(disintegration_witnesses(rows, block), ["v7", "V3"])
        self.assertNotIn("unused", disintegration_witnesses(rows, block))
        rebound = [
            ["(>[v7,V3](in[v7,N])(in[V3,S]))", "main", "disintegration", source, "main"]
        ]
        single = {
            "kind": "disintegration",
            "members": frozenset({0}),
            "namespace": "main",
        }
        self.assertEqual(disintegration_witnesses(rebound, single), [])
        universal = [
            [
                "(in[v7,N])",
                "main",
                "disintegration",
                "(>[v7](in[v7,N])(in[v7,S]))",
                "main",
            ]
        ]
        self.assertEqual(disintegration_witnesses(universal, single), [])
        with self.assertRaises(AssertionError):
            disintegration_witnesses(rows, dict(block, kind="integration"))
        with self.assertRaises(AssertionError):
            disintegration_witnesses(rows, dict(block, namespace="main_boundary_other"))
        with self.assertRaises(AssertionError):
            disintegration_witnesses([["(in[v7,N])", "main", "disintegration"]], single)

    def test_products_label_only_when_products_are_used(self):
        unused = [
            ["(=[a,a])", "main", "task formulation"],
            ["(in[a,N])", "main", "disintegration", "(&(in[a,N])(in[b,N]))", "main"],
            ["(&(in[a,N])(in[b,N]))", "main", "task formulation"],
        ]
        used = [["(=[b,b])", "main", "symmetry of equality", "(in[a,N])", "main"]] + unused[1:]
        readable = visu_helpers.ReadableForm({}, {}, NOTATIONS, structured_implications=True)
        with patch.object(generator, "_readable_form_for_render", readable):
            hidden = render_reader_proof(unused, "c1s0", generator, [])
            shown = render_reader_proof(used, "c1s0", generator, [])
        self.assertIn('data-block-kind="disintegration"', hidden)
        self.assertEqual(hidden.count('<span class="reader-label">From</span>'), 2)
        self.assertNotIn("Products of disintegration used in proof:", hidden)
        self.assertNotIn('class="block-products"', hidden)
        self.assertEqual(shown.count("Products of disintegration used in proof:"), 2)
        self.assertEqual(shown.count('class="block-products disintegration-products"'), 2)

    def test_supplied_registry_keys_render_like_computed_keys(self):
        source = "!(>[v7,V3](in[v7,N])!(in[V3,S]))"
        rows = [
            ["(&(in[v7,N])(in[V3,S]))", "main", "disintegration", source, "main"],
            [source, "main", "task formulation"],
        ]
        known = ["(>[x](P[x])(Q[x]))"]
        readable = visu_helpers.ReadableForm({}, {}, NOTATIONS, structured_implications=True)
        with patch.object(generator, "_readable_form_for_render", readable):
            computed = render_reader_proof(rows, "c1s0", generator, known)
            supplied = render_reader_proof(rows, "c1s0", generator, known, theorem_alpha_keys(known))
        self.assertEqual(computed, supplied)

    def test_witness_header_pairs_each_name_with_both_existence_halves(self):
        source = "!(>[v7,V3](in[v7,N])!(in[V3,S]))"
        rows = [
            ["(&(in[v7,N])(in[V3,S]))", "main", "disintegration", source, "main"],
            [source, "main", "task formulation"],
        ]
        readable = visu_helpers.ReadableForm({}, {}, NOTATIONS, structured_implications=True)
        with patch.object(generator, "_readable_form_for_render", readable):
            text = render_reader_proof(rows, "c359s0", generator, [])
        self.assertIn('data-block-witnesses="v7 V3"', text)
        self.assertEqual(text.count('class="reader-witnesses"'), 2)
        self.assertEqual(text.count('class="witness-row"'), 4)
        self.assertEqual(text.count('class="witness-half"'), 8)
        self.assertIn('<span class="witness-name"><strong class="witness-symbol">v7</strong> →</span>', text)
        self.assertIn('<span class="witness-name"><strong class="witness-symbol">v<sub>7</sub></strong> →</span>', text)
        self.assertIn('data-expression="(in[v7,N])"', text)
        self.assertIn('data-expression="(in[V3,S])"', text)
        self.assertEqual(text.count("Witnesses used in proof:"), 2)

    def test_notation_script_is_main_only_and_owns_the_checkbox(self):
        script = notation_preference_script(True)
        self.assertIn('id="common-notation-navigation"', script)
        self.assertIn("replaceState", script)
        self.assertIn("pageshow", script)
        self.assertIn("popstate", script)
        self.assertEqual(notation_preference_script(False), "")
        self.assertNotIn("onchange=", notation_toggle_html(True))

    def test_notation_switch_keeps_the_first_line_that_begins_below_the_header(self):
        script = notation_preference_script(True)
        lines = script.split("const readingLines = ", 1)[1].split(";", 1)[0]
        for selector in (".reader-section .proof-line", ".reader-section .proof-line .common-line",
                         ".reader-section .subproof-title", ".reader-section .subproof-title > .readable-grey > *",
                         ".reader-section .subproof-title > .readable-grey .block-products > *",
                         "#theorem-list .section-entries > li"):
            self.assertIn(selector, lines)
        self.assertNotIn("mpl", lines)
        handler = script.split("control.addEventListener('change'", 1)[1].split("window.addEventListener('resize'", 1)[0]
        self.assertIn("const uninterrupted = pinned && pinned.scrollY === window.scrollY", handler)
        self.assertIn("reading = pinned.returnTo ||", handler)
        below = handler.index("if (bounds.top >= toolbarBottom) {")
        covering = handler.index("covering = {node: node, top: bounds.top};")
        self.assertLess(below, covering)
        self.assertIn("if (reading === null) reading = covering;", handler)
        self.assertIn("if (bounds.height === 0 || bounds.bottom <= toolbarBottom) continue;", handler)
        self.assertIn("if (bounds.top >= window.innerHeight) break;", handler)
        self.assertIn("window.scrollBy(0, reading.node.getBoundingClientRect().top - reading.top)", handler)
        self.assertIn("pinned = reading ? {node: reading.node, scrollY: window.scrollY, returnTo: departure} : null;", handler)

    def test_notation_control_is_prominent_accessible_and_main_only(self):
        text = notation_toggle_html(True)
        self.assertIn('type="checkbox"', text)
        self.assertIn("<strong>Common notation</strong>", text)
        self.assertIn('aria-label="Common notation only"', text)
        self.assertIn("Click to read common notation only", text)
        self.assertEqual(notation_toggle_html(False), "")

    def test_disintegration_exports_only_public_products(self):
        rows = disintegration_rows()
        edges = resolved_dependencies(rows, [])
        citations = resolved_citations(rows, [])
        self.assertEqual(citations[2], [("local", 3)])
        tree = reader_plan(rows, edges)
        block = next(n for n in tree["children"] if n["kind"] == "disintegration")
        self.assertEqual(block["source"], ("(and9[a,b,N])", "main"))
        self.assertEqual(block["outputs"], [2])
        self.assertEqual(set(expanded_rows(tree)), set(range(5)))
        self.assertEqual(reader_metrics(tree, rows, {})["main_rows"], 4)
        self.assertEqual(reader_metrics(tree, rows, {})["proof_steps"], 5)
        reordered = [rows[i] for i in reversed(expanded_rows(tree))]
        self.assertEqual(
            expanded_rows(reader_plan(reordered, resolved_dependencies(reordered, []))),
            list(reversed(range(5))),
        )

    def test_integration_contains_complete_subproof(self):
        ns = "main_boundary_(>[](in[a,N])(in[a,N]))"
        rows = [
            [
                "(in[b,N])",
                "main",
                "implication",
                "(>[](in[a,N])(in[b,N]))",
                "main",
                "(in[a,N])",
                "main",
            ],
            ["(in[a,N])", "main", "validity name", "(in[a,N])", ns],
            ["(in[a,N])", ns, "premise element"],
            ["(>[](in[a,N])(in[b,N]))", "main", "reformulation for integration and"],
        ]
        tree = reader_plan(rows, {(3, 0), (1, 0), (2, 1)})
        block = tree["children"][0]
        self.assertEqual(block["kind"], "integration")
        self.assertTrue(any(n["kind"] == "subproof" for n in block["children"]))
        self.assertEqual(expanded_rows(tree)[-1], 0)
        self.assertEqual(reader_metrics(tree, rows, {})["main_rows"], 1)

    def test_compiled_integration_expansion_keeps_the_operation_block(self):
        rows = [
            ["(pair[a,b])", "main", "implication", "(>[](p[a])(pair[a,b]))", "main", "(p[a])", "main"],
            ["(>[](p[a])(pair[a,b]))", "main", "expansion", "(carrier[a,b])", "main"],
            ["(carrier[a,b])", "main", "reformulation for integration and"],
            ["(p[a])", "main", "task formulation"],
        ]
        tree = reader_plan(rows, resolved_dependencies(rows, []))
        block = next(node for node in tree["children"] if node["kind"] == "integration")
        self.assertEqual(block["members"], frozenset({0, 1, 2}))
        self.assertEqual(set(expanded_rows(tree)), set(range(4)))
        rows[2][2] = "task formulation"
        ordinary = reader_plan(rows, resolved_dependencies(rows, []))
        self.assertTrue(all(node["kind"] == "row" for node in ordinary["children"]))

    def test_or_siblings_are_consecutive_unless_a_case_needs_another_through_the_scope(self):
        a = block_node("ordis", [row_node(3)], namespace="main_boundary_ordis_a")
        b = block_node("orint", [row_node(1)], namespace="main_boundary_orint_b")
        result = schedule_nodes([a, row_node(2), b, row_node(0)], {(3, 0), (1, 0)}, 0)
        kinds = [n["kind"] for n in result]
        self.assertEqual(abs(kinds.index("ordis") - kinds.index("orint")), 1)
        # Card a feeds row 2, which card b needs: no consecutive cohort exists,
        # so each card is its own unit (D-820).
        self.assertEqual(schedule_nodes([a, row_node(2), b], {(3, 2), (2, 1)}), [a, row_node(2), b])
        # A cycle among the individual units still asserts.
        with self.assertRaisesRegex(AssertionError, "cyclic reader"):
            schedule_nodes([a, row_node(2), b], {(3, 2), (2, 3)})
        self.assertEqual(schedule_nodes([], set()), [])
        with self.assertRaises(AssertionError):
            block_node("subproof", [])
        with self.assertRaises(AssertionError):
            block_node("subproof", [row_node(1), row_node(1)])
        with self.assertRaises(AssertionError):
            reader_plan([], set())

    def test_or_header_names_target_not_the_parent_or_receipt(self):
        from unittest.mock import Mock

        ns = "main_boundary_orint_(or1[a,b])_((in[a,N]))"
        rows = [
            ["(or1[a,b])", "main", "or convergence", "(or1[a,b])", ns],
            [
                "(or1[a,b])",
                ns,
                "or branch proven",
                "(or1[a,b])_integration_goal",
                "main",
            ],
            ["(in[a,N])", ns, "task formulation"],
        ]
        readable = Mock()
        readable.presentation_base = readable
        readable.presentation.return_value = readable
        readable.formula.side_effect = lambda text: text
        with patch.object(generator, "_readable_form_for_render", readable), \
                patch.object(generator, "_or_entities_for_render", frozenset({"or1"})):
            text = render_reader_proof(rows, "c12s0", generator, [])
        header = text.split('data-closed-result="true"', 1)[1].split(
            '<div class="subproof-body">', 1
        )[0]
        self.assertIn(
            '<span class="reader-label">Goal:</span> <span class="clickable" data-text="(in[a,N])"',
            header,
        )
        self.assertIn("No additional case assumption.", header)

    def test_html_has_every_caption_links_headers_and_counts(self):
        rows = disintegration_rows()
        tree = reader_plan(rows, resolved_dependencies(rows, []))
        rows = [rows[i] for i in reversed(expanded_rows(tree))]
        definitions = {
            "and9": {
                "category": "and",
                "signature": "(and9[u_1,u_2,u_3])",
                "elements": ["(in[u_1,u_3])", "(in[u_2,u_3])"],
            }
        }
        readable = visu_helpers.ReadableForm(
            definitions, {}, NOTATIONS, structured_implications=True, slot_letters=SLOT_LETTERS
        )
        with patch.object(generator, "_readable_form_for_render", readable):
            text = render_reader_proof(rows, "c10s0", generator, [])
        # The unfolding of the given and9 reads like the given itself: it is a
        # repeat, not shown, and its citation names the given.
        given_index = next(i for i, row in enumerate(rows) if row[0] == "(and9[a,b,N])")
        unfolding_index = next(i for i, row in enumerate(rows) if row[2] == "expansion")
        self.assertNotIn(f'data-row-index="{unfolding_index}"', text)
        self.assertEqual(text.count("data-row-index="), 4)
        self.assertEqual(text.count('class="common-line"'), 4)
        given_badge = text.split(f'data-row-index="{given_index}"', 1)[1].split(
            'class="step-badge">(', 1)[1].split("/", 1)[0]
        self.assertIn('data-block-kind="disintegration"', text)
        self.assertIn('data-closed-result="true"', text)
        self.assertIn('class="block-number">10.<wbr>1.<wbr>1</span>', text)
        self.assertIn('data-main-rows="4"', text)
        self.assertIn('href="#c10s0-block-', text)
        self.assertIn("common-citations", text)
        common_line = text.split('class="common-line"', 1)[1].split(
            "</div></div></div>", 1
        )[0]
        self.assertLess(
            common_line.index("readable-grey"), common_line.index("common-citations")
        )
        self.assertIn('class="common-step-badge">(1/4)</span>', text)
        self.assertEqual(text.count('class="common-step-badge"'), 4)
        self.assertLess(
            common_line.index("common-step-badge"), common_line.index("readable-grey")
        )
        common_links = text.split('class="common-citations">')
        product_index = next(
            i for i, row in enumerate(rows) if row[2] == "disintegration"
        )
        consumer_index = next(
            i for i, row in enumerate(rows) if row[2] == "implication"
        )
        consumer_html = text.split(f'data-row-index="{consumer_index}"', 1)[1]
        consumer_common = consumer_html.split('class="common-citations">', 1)[1].split(
            "</span>", 1
        )[0]
        self.assertIn(f'href="#c10s0-entry{product_index}"', consumer_common)
        self.assertNotIn("-block-", consumer_common)
        product_common = text.split(f'data-row-index="{product_index}"', 1)[1].split(
            'class="common-citations">', 1
        )[1].split("</span>", 1)[0]
        self.assertIn(f'href="#c10s0-entry{given_index}"', product_common)
        self.assertIn(f">({given_badge})</a>", product_common)
        self.assertNotIn(f"entry{unfolding_index}", text)
        self.assertTrue(
            all(
                "-block-" not in part.split("</span>", 1)[0]
                for part in common_links[1:]
            )
        )
        self.assertIn(
            "rf-label rf-reads-label",
            complete_caption(["(in[a,N])", "main", "task formulation"], readable),
        )
        self.assertIn('<span class="reader-block-kind">Disintegration</span>', text)
        self.assertEqual(
            text.count(
                '<span class="reader-label">Products of disintegration used in proof:</span>'
            ),
            2,
        )
        self.assertIn('<span class="reader-label">From</span>', text)
        self.assertIn("Products of disintegration used in proof:", text)
        self.assertNotIn("Products used outside:", text)
        self.assertIn(
            "READS:",
            complete_caption(["(in[a,N])", "main", "task formulation"], readable),
        )


AND9 = {
    "and9": {
        "category": "and",
        "signature": "(and9[u_1,u_2,u_3])",
        "elements": ["(in[u_1,u_3])", "(in[u_2,u_3])"],
    }
}


def reading_of(table):
    """A common-notation reading from a table; expressions not listed read as themselves."""
    return lambda expression: table.get(expression, expression)


class RepeatedNotationTests(unittest.TestCase):
    def test_application_repeats_follow_the_displayed_mathematical_result(self):
        rows = [["raw-b", "main", "implication"], ["raw-a", "main", "implication"],
                ["raw-b", "main", "task formulation"]]
        self.assertEqual(repeated_rows(rows, [2, 1, 0], str), {0: 2})
        self.assertEqual(repeated_rows(rows, [2, 1, 0], str, lambda row: "x + 0 = x"), {0: 1})
        rows[0][1], rows[1][1] = "main_boundary_second", "main_boundary_first"
        self.assertEqual(repeated_rows(rows, [2, 1, 0], str, lambda row: "x + 0 = x"), {})

    def test_a_row_reading_like_an_earlier_row_of_its_scope_repeats_it(self):
        rows = [
            ["(q[a])", "main", "implication", "(>[](p[a])(q[a]))", "main", "(p[a])", "main"],
            ["(p[a])", "main", "expansion", "(c[a])", "main"],
            ["(>[](p[a])(q[a]))", "main", "task formulation"],
            ["(c[a])", "main", "task formulation"],
        ]
        read = reading_of({"(p[a])": "P(a)", "(c[a])": "P(a)"})
        self.assertEqual(repeated_rows(rows, [3, 2, 1, 0], read), {1: 3})
        # Reader order decides which of the two rows is shown.
        self.assertEqual(repeated_rows(rows, [1, 3, 2, 0], read), {3: 1})

    def test_a_restatement_in_a_nested_scope_repeats_the_enclosing_row(self):
        inner = "main_boundary_(c[a])"
        rows = [
            ["(q[a])", "main", "validity name", "(q[a])", inner],
            ["(q[a])", inner, "implication", "(>[](p[a])(q[a]))", "main", "(p[a])", inner],
            ["(p[a])", inner, "zoom in", "(p[a])", "main"],
            ["(>[](p[a])(q[a]))", "main", "task formulation"],
            ["(p[a])", "main", "task formulation"],
        ]
        repeats = repeated_rows(rows, [4, 3, 2, 1, 0], reading_of({}))
        # The zoom in restates the given; the scope's result restates its goal
        # at main, whose row comes after the scope's own row.
        self.assertEqual(repeats, {2: 4})

    def test_rows_of_unrelated_scopes_never_repeat_each_other(self):
        first, second = "main_boundary_s1", "main_boundary_s10"
        rows = [
            ["(p[a])", "main", "implication", "(>[](r[a])(p[a]))", "main", "(r[a])", "main"],
            ["(p[a])", second, "task formulation"],
            ["(p[a])", first, "task formulation"],
            ["(>[](r[a])(p[a]))", "main", "task formulation"],
            ["(r[a])", "main", "task formulation"],
        ]
        # s10 is no scope inside s1, the two cases are siblings, and a row at main
        # never repeats a row of a nested scope shown before it.
        self.assertEqual(repeated_rows(rows, [4, 3, 2, 1, 0], reading_of({})), {})

    def test_targets_and_imports_neither_repeat_nor_are_repeated(self):
        rows = [
            ["(p[a])", "main", "implication", "(>[](t[a])(p[a]))", "main", "(t[a])", "main"],
            ["(t[a])", "main", "task formulation"],
            ["(>[](t[a])(p[a]))", "main", "theorem"],
            ["(p[a])_integration_goal", "main", "reformulation for integration and"],
        ]
        read = reading_of({"(p[a])_integration_goal": "(p[a])", "(t[a])": "(>[](t[a])(p[a]))"})
        self.assertEqual(repeated_rows(rows, [3, 2, 1, 0], read), {})

    def test_an_achieved_row_neither_repeats_nor_is_repeated(self):
        # An induction base case: the goal (g[a,z]) is reached by the equality
        # rewrite of (g[a,n]) under n = z, and the notation hides the rewritten slot.
        rows = [
            ["(g[a,z])", "main", "equality1", "(g[a,n])", "main", "(=[n,z])", "main"],
            ["(g[a,n])", "main", "implication", "(>[](t[a])(g[a,n]))", "main", "(t[a])", "main"],
            ["(t[a])", "main", "task formulation"],
            ["(g[a,y])", "main", "expansion", "(g[a,z])", "main"],
        ]
        read = reading_of({"(g[a,z])": "G", "(g[a,n])": "G", "(g[a,y])": "G"})
        self.assertEqual(repeated_rows(rows, [2, 1, 0, 3], read), {0: 1, 3: 1})
        self.assertEqual(repeated_rows(rows, [2, 1, 0, 3], read, achieved={0}), {3: 1})
        self.assertEqual(repeated_rows(rows, [2, 0, 1, 3], read, achieved={0}), {3: 1})
        with self.assertRaisesRegex(AssertionError, "an achieved row is a row of the section"):
            repeated_rows(rows, [2, 1, 0, 3], read, achieved={4})

    def test_every_repeat_names_the_first_row_shown(self):
        rows = [
            ["(x[a])", "main", "expansion", "(y[a])", "main"],
            ["(y[a])", "main", "expansion", "(z[a])", "main"],
            ["(z[a])", "main", "task formulation"],
        ]
        read = reading_of({"(x[a])": "A", "(y[a])": "A", "(z[a])": "A"})
        self.assertEqual(repeated_rows(rows, [2, 1, 0], read), {1: 2, 0: 2})
        with self.assertRaisesRegex(AssertionError, "every row once"):
            repeated_rows(rows, [2, 1], read)
        with self.assertRaisesRegex(AssertionError, "every row once"):
            repeated_rows(rows, [2, 1, 1], read)

    def test_a_node_is_displayed_when_it_shows_a_row(self):
        rows = [
            ["(q[a])", "main", "implication", "(>[](p[a])(q[a]))", "main", "(p[a])", "main"],
            ["(p[a])", "main", "expansion", "(c[a])", "main"],
            ["(>[](p[a])(q[a]))", "main", "theorem"],
            ["(c[a])", "main", "task formulation"],
        ]
        repeats = {1: 3}
        self.assertTrue(displayed(row_node(0), rows, repeats))
        self.assertFalse(displayed(row_node(1), rows, repeats))
        self.assertFalse(displayed(row_node(2), rows, repeats))
        self.assertTrue(displayed(block_node("integration", [row_node(1), row_node(0)]), rows, repeats))
        hidden = block_node("disintegration", [row_node(2), row_node(1)])
        self.assertFalse(displayed(hidden, rows, repeats))
        root = block_node("root", [row_node(3), hidden, row_node(0)])
        metrics = reader_metrics(root, rows, repeats)
        self.assertEqual((metrics["main_rows"], metrics["proof_steps"]), (2, 4))
        self.assertNotIn("disintegration", metrics["blocks"])
        self.assertEqual(reader_metrics(root, rows, {})["main_rows"], 3)

    def render(self, rows):
        readable = visu_helpers.ReadableForm(
            AND9, {}, NOTATIONS, structured_implications=True, slot_letters=SLOT_LETTERS
        )
        tree = reader_plan(rows, resolved_dependencies(rows, []))
        rows = [rows[i] for i in reversed(expanded_rows(tree))]
        with patch.object(generator, "_readable_form_for_render", readable):
            return rows, render_reader_proof(rows, "c30s0", generator, [])

    def test_a_block_showing_no_row_is_not_drawn(self):
        rows, text = self.render([
            ["(=[a,a])", "main", "implication", "(>[](and9[a,b,N])(=[a,a]))", "main",
             "(and9[a,b,N])", "main"],
            ["(>[](and9[a,b,N])(=[a,a]))", "main", "task formulation"],
            ["(and9[a,b,N])", "main", "disintegration", "(&(and9[a,b,N])(in[c,N]))", "main"],
            ["(&(and9[a,b,N])(in[c,N]))", "main", "task formulation"],
            ["(&(in[a,N])(in[b,N]))", "main", "task formulation"],
        ])
        product = next(i for i, row in enumerate(rows) if row[2] == "disintegration")
        given = next(i for i, row in enumerate(rows) if row[0] == "(&(in[a,N])(in[b,N]))")
        consumer = next(i for i, row in enumerate(rows) if row[2] == "implication")
        # The only product of the disintegration reads like the given a ∈ ℕ ∧ b ∈ ℕ.
        self.assertNotIn("data-block-kind", text)
        self.assertNotIn(f'data-row-index="{product}"', text)
        self.assertEqual(text.count("data-row-index="), 4)
        self.assertIn('class="common-step-badge">(4/4)</span>', text)
        self.assertIn('data-main-rows="4"', text)
        self.assertIn('data-common-main-rows="4"', text)
        self.assertIn('data-proof-steps="5"', text)
        given_badge = text.split(f'data-row-index="{given}"', 1)[1].split(
            'class="step-badge">(', 1)[1].split("/", 1)[0]
        citations = text.split(f'data-row-index="{consumer}"', 1)[1].split(
            'class="common-citations">', 1)[1].split("</span>", 1)[0]
        self.assertIn(f'href="#c30s0-entry{given}"', citations)
        self.assertIn(f">({given_badge})</a>", citations)
        formal = text.split(f'data-row-index="{consumer}"', 1)[1].split('class="common-line"', 1)[0]
        self.assertIn(f'href="#c30s0-entry{given}"', formal)
        self.assertNotIn("-block-", text)
        self.assertNotIn("Expand all", text)

    def test_an_achieved_goal_reading_like_an_earlier_row_is_shown(self):
        # A row reaching a goal concludes its scope and is shown even when it reads
        # like the given it expands (`repeated_rows`, its achieved rows).
        rows, text = self.render([
            ["(&(in[a,N])(in[b,N]))", "main", "expansion", "(and9[a,b,N])", "main"],
            ["(and9[a,b,N])", "main", "task formulation"],
        ])
        for index in range(len(rows)):
            self.assertIn(f'data-row-index="{index}"', text)


HYPOTHESIS = "(>[w1](q[rec,w1])(r[w1]))"


def firing_rows():
    """Induction step at main: a given, a shared fact, the instance value b
    introduced by a disintegration, one path step, the firing, a later goal."""
    return [
        ["(t[a,b])", "main", "implication", "(>[w1,w2](m[w1])(>[](r[w2])(t[w1,w2])))", "main",
         "(m[a])", "main", "(r[b])", "main"],
        ["(r[b])", "main", "implication", HYPOTHESIS, "main", "(q[rec,b])", "main"],
        ["(q[rec,b])", "main", "implication", "(>[w1,w2](m[w1])(>[](s[w2])(q[rec,w2])))", "main",
         "(m[a])", "main", "(s[b])", "main"],
        ["(s[b])", "main", "disintegration", "!(>[b](s[b])!(u[b]))", "main"],
        ["!(>[b](s[b])!(u[b]))", "main", "expansion", "(e[a])", "main"],
        ["(e[a])", "main", "implication", "(>[w1](p[w1])(e[w1]))", "main", "(p[a])", "main"],
        ["(m[a])", "main", "implication", "(>[w1](p[w1])(m[w1]))", "main", "(p[a])", "main"],
        ["(>[w1,w2](m[w1])(>[](r[w2])(t[w1,w2])))", "main", "task formulation"],
        [HYPOTHESIS, "main", "recursion"],
        ["(>[w1,w2](m[w1])(>[](s[w2])(q[rec,w2])))", "main", "task formulation"],
        ["(>[w1](p[w1])(e[w1]))", "main", "task formulation"],
        ["(>[w1](p[w1])(m[w1]))", "main", "task formulation"],
        ["(p[a])", "main", "task formulation"],
    ]


CASE = "main_boundary_(c[a])"
CASE_HYPOTHESIS = "(>[w1](q[rec,w1])(>[](g[w1])(r[w1])))"


def case_rows():
    """The hypothesis fires inside a subproof: its first premise is prepared at
    main, its second inside the subproof, which then hands the result to main."""
    return [
        ["(t[b])", "main", "implication", "(>[w1](r[w1])(t[w1]))", "main", "(r[b])", CASE],
        ["(r[b])", CASE, "implication", CASE_HYPOTHESIS, "main", "(q[rec,b])", "main", "(g[b])", CASE],
        ["(g[b])", CASE, "implication", "(>[w1](c[a])(>[](s[w1])(g[w1])))", "main",
         "(c[a])", CASE, "(s[b])", "main"],
        ["(c[a])", CASE, "premise element"],
        ["(q[rec,b])", "main", "implication", "(>[w1](s[w1])(q[rec,w1]))", "main", "(s[b])", "main"],
        ["(s[b])", "main", "disintegration", "!(>[b](s[b])!(u[b]))", "main"],
        ["!(>[b](s[b])!(u[b]))", "main", "task formulation"],
        ["(>[w1](r[w1])(t[w1]))", "main", "task formulation"],
        [CASE_HYPOTHESIS, "main", "recursion"],
        ["(>[w1](c[a])(>[](s[w1])(g[w1])))", "main", "task formulation"],
        ["(>[w1](s[w1])(q[rec,w1]))", "main", "task formulation"],
    ]


def adjacency(edges):
    incoming, outgoing = defaultdict(set), defaultdict(set)
    for a, b in edges:
        incoming[b].add(a)
        outgoing[a].add(b)
    return incoming, outgoing


def blocks_of(node, kind):
    found, pending = [], [node]
    while pending:
        current = pending.pop()
        if current["kind"] == kind:
            found.append(current)
        pending.extend(c for c in current.get("children", []) if c["kind"] != "row")
    return found


class FiringBlockTests(unittest.TestCase):
    def test_free_names_skip_bound_variables_and_the_template_suffix(self):
        self.assertEqual(free_names(HYPOTHESIS), {"rec"})
        self.assertEqual(free_names("!(>[b](s[b])!(u[b]))"), frozenset())
        self.assertEqual(free_names("(&(s[b])!(u[c]))"), {"b", "c"})
        self.assertEqual(free_names("(p[a])_integration_goal"), {"a"})
        with self.assertRaises(AssertionError):
            free_names("(p[a]")

    def test_reachable_holds_the_start_and_everything_after_it(self):
        graph = defaultdict(set, {1: {2}, 2: {3}, 4: {1}})
        self.assertEqual(reachable([1], graph), {1, 2, 3})
        self.assertEqual(reachable([], graph), set())
        self.assertEqual(reachable([4, 3], graph), {1, 2, 3, 4})

    def test_firing_path_starts_where_the_instance_value_is_introduced(self):
        rows = firing_rows()
        incoming, outgoing = adjacency(resolved_dependencies(rows, []))
        firings = hypothesis_firings(rows, incoming, outgoing)
        self.assertEqual(set(firings), {1})
        path, ancestors = firings[1]
        self.assertEqual(path, {1, 2, 3})
        self.assertEqual(ancestors, {1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12})
        given = firing_rows()
        given[1] = ["(r[a])", "main", "implication", HYPOTHESIS, "main", "(q[rec,a])", "main"]
        given[2] = ["(q[rec,a])", "main", "implication", "(>[w1,w2](m[w1])(>[](s[w2])(q[rec,w2])))",
                    "main", "(m[a])", "main", "(s[a])", "main"]
        given[3] = ["(s[a])", "main", "disintegration", "!(>[b](s[b])!(u[b]))", "main"]
        given[0] = ["(t[a,b])", "main", "implication", "(>[w1,w2](m[w1])(>[](r[w2])(t[w1,w2])))",
                    "main", "(m[a])", "main", "(r[a])", "main"]
        incoming, outgoing = adjacency(resolved_dependencies(given, []))
        self.assertEqual(hypothesis_firings(given, incoming, outgoing)[1][0], {1})
        ordinary = firing_rows()
        ordinary[8][2] = "task formulation"
        incoming, outgoing = adjacency(resolved_dependencies(ordinary, []))
        self.assertEqual(hypothesis_firings(ordinary, incoming, outgoing), {})

    def test_firing_block_holds_the_path_and_what_serves_only_it(self):
        rows = firing_rows()
        edges = resolved_dependencies(rows, [])
        tree = reader_plan(rows, edges)
        (block,) = blocks_of(tree, "firing")
        self.assertEqual(block["members"], {1, 2, 3, 4, 5})
        self.assertEqual((block["goal"], block["firing"], block["outputs"]), (1, 1, [1]))
        self.assertEqual(expanded_rows(block)[-1], 1)
        self.assertIn(block, tree["children"])
        outside = {c["index"] for c in tree["children"] if c["kind"] == "row"}
        self.assertTrue({0, 6, 8} <= outside)
        self.assertEqual(reader_metrics(tree, rows, {})["main_rows"], 9)
        stored = [rows[i] for i in reversed(expanded_rows(tree))]
        again = reader_plan(stored, resolved_dependencies(stored, []))
        self.assertEqual(expanded_rows(again), list(range(len(rows) - 1, -1, -1)))

    def test_a_firing_in_a_subproof_is_prepared_in_the_enclosing_scope(self):
        rows = case_rows()
        tree = reader_plan(rows, resolved_dependencies(rows, []))
        (firing,) = blocks_of(tree, "firing")
        preparations = blocks_of(tree, "preparation")
        preparation = next(block for block in preparations if block["namespace"] == "main")
        continuation = next(block for block in preparations if block["namespace"] == CASE)
        self.assertEqual(len(preparations), 2)
        self.assertEqual(continuation["members"], {2})
        self.assertEqual(continuation["parts"], {"premises": [4, 2], "established": [2], "contributions": []})
        self.assertEqual(firing["children"], [continuation, row_node(1)])
        self.assertEqual((firing["namespace"], firing["members"]), (CASE, {1, 2}))
        self.assertEqual(preparation["namespace"], "main")
        self.assertEqual(preparation["members"], {4, 5})
        self.assertEqual((preparation["firing"], preparation["outputs"]), (1, [4]))
        self.assertEqual(preparation["parts"], {"premises": [4, 2], "established": [4],
                                                "contributions": [(2, [(5, (2,))])]})
        self.assertNotIn("goal", preparation)
        card = next(c for c in tree["children"] if c["kind"] == "subproof")
        self.assertIn(firing, card["children"])
        self.assertTrue(preparation["members"].isdisjoint(card["members"]))
        kinds = [c["kind"] for c in tree["children"] if c["kind"] != "row"]
        self.assertLess(kinds.index("preparation"), kinds.index("subproof"))
        self.assertEqual(reader_metrics(tree, rows, {})["main_rows"], 8)

    def test_an_integration_using_a_firing_holds_its_block(self):
        rows = [
            ["(k[b])", "main", "implication", "(>[](r[b])(k[b]))", "main", "(r[b])", "main"],
            ["(r[b])", "main", "implication", HYPOTHESIS, "main", "(q[rec,b])", "main"],
            ["(q[rec,b])", "main", "disintegration", "!(>[b](q[rec,b])!(u[b]))", "main"],
            ["(>[](r[b])(k[b]))", "main", "reformulation for integration and"],
            ["!(>[b](q[rec,b])!(u[b]))", "main", "task formulation"],
            [HYPOTHESIS, "main", "recursion"],
        ]
        tree = reader_plan(rows, resolved_dependencies(rows, []))
        (integration,) = blocks_of(tree, "integration")
        (firing,) = blocks_of(tree, "firing")
        self.assertIn(firing, integration["children"])
        self.assertEqual(firing["members"], {1, 2})
        self.assertEqual(integration["members"], {0, 1, 2, 3})

    def test_integration_application_follows_the_rule_to_a_reformulation(self):
        rows = [
            ["(pair[a,b])", "main", "implication", "(>[](p[a])(pair[a,b]))", "main", "(p[a])", "main"],
            ["(>[](p[a])(pair[a,b]))", "main", "expansion", "(carrier[a,b])", "main"],
            ["(carrier[a,b])", "main", "reformulation for integration and"],
            ["(p[a])", "main", "task formulation"],
        ]
        by_key = {(r[0], r[1]): i for i, r in enumerate(rows)}
        incoming, _ = adjacency(resolved_dependencies(rows, []))
        self.assertTrue(integration_application(rows, 0, by_key, incoming))
        self.assertFalse(integration_application(rows, 1, by_key, incoming))
        rows[2][2] = "task formulation"
        self.assertFalse(integration_application(rows, 0, by_key, incoming))

    def test_producers_come_first_and_ties_follow_the_spelling(self):
        rows = [["(z[a])", "main", "x"], ["(y[a])", "main", "x"], ["(a[a])", "main", "x"]]
        incoming = defaultdict(set, {0: {1}})
        self.assertEqual(producers_first([0, 1, 2], rows, incoming), [2, 1, 0])
        self.assertEqual(producers_first([2, 0, 1], rows, defaultdict(set)), [2, 1, 0])
        with self.assertRaisesRegex(AssertionError, "cyclic"):
            producers_first([0, 1], rows, defaultdict(set, {0: {1}, 1: {0}}))

    def test_private_support_adds_units_serving_only_the_selection(self):
        rows = [["(g[a])", "main", "implication"], ["(h[a])", "main", "implication"],
                ["(k[a])", "main", "implication"], ["(p[a])", "main", "task formulation"]]
        nodes = [row_node(i) for i in range(4)]
        outgoing = defaultdict(set, {1: {0}, 2: {0, 9}, 3: {1}})
        self.assertEqual(private_support(nodes, {0}, rows, outgoing), {0, 1})
        self.assertEqual(private_support(nodes, {0}, rows, outgoing, frozenset({9})), {0, 1, 2})

    def test_firing_part_never_selects_the_card_holding_the_firing(self):
        rows = case_rows()
        incoming, outgoing = adjacency(resolved_dependencies(rows, []))
        path, ancestors = hypothesis_firings(rows, incoming, outgoing)[1]
        card = block_node("subproof", [row_node(1), row_node(2), row_node(3)], namespace=CASE)
        nodes = [row_node(i) for i in (0, 4, 5, 6, 7, 8, 9, 10)] + [card]
        selected = firing_part(nodes, 1, path, ancestors, rows, outgoing)
        self.assertEqual({i for j in selected for i in nodes[j]["members"]}, {4, 5})
        inner = [row_node(1), row_node(2), row_node(3)]
        self.assertEqual(firing_part(inner, 1, path, ancestors, rows, outgoing), {0, 1})

    def test_firing_and_preparation_headers_name_finished_and_started_premises(self):
        from unittest.mock import Mock

        rows = case_rows()
        tree = reader_plan(rows, resolved_dependencies(rows, []))
        rows = [rows[i] for i in reversed(expanded_rows(tree))]
        firing_row = next(i for i, r in enumerate(rows) if r[0] == "(r[b])")
        readable = Mock()
        readable.presentation_base = readable
        readable.presentation.return_value = readable
        readable.formula.side_effect = lambda text: text
        readable.rule_application.side_effect = lambda head, rule, premises, **options: head if options.get("result_only") else rule
        with patch.object(generator, "_readable_form_for_render", readable):
            text = render_reader_proof(rows, "c3s0", generator, [])
        self.assertEqual(text.count('data-block-kind="firing"'), 1)
        self.assertEqual(text.count('data-block-kind="preparation"'), 2)
        self.assertEqual(text.count(f'data-firing-row="{firing_row}"'), 3)
        self.assertEqual(text.count('<span class="reader-block-kind">Firing of induction hypothesis</span>'), 1)
        self.assertEqual(
            text.count('<span class="reader-block-kind">Preparation of the induction hypothesis</span>'), 2)
        # Each header line exists once per notation.
        self.assertEqual(text.count('<span class="reader-label">Result:</span>'), 2)
        self.assertIn('class="block-number">3.<wbr>1.<wbr>', text)
        self.assertIn("Prepares premise 1 of 2 — finished in this block:", text)
        self.assertIn('Contributes to premise 2 of 2 — started in this block, finished in <a href="#c3s0-block-',
                      text)
        self.assertIn('The hypothesis fires in <a href="#c3s0-block-', text)
        self.assertIn(f'at <a href="#c3s0-entry{firing_row}">step ', text)
        self.assertIn('Premise 1 of 2 — finished in <a href="#c3s0-block-', text)
        self.assertIn('Premise 2 of 2 — started in <a href="#c3s0-block-', text)
        self.assertIn(', finished in <a href="#c3s0-block-', text)
        self.assertIn('Prepares premise 2 of 2 — finished in this block:', text)
        self.assertIn('; finished here at <a href="#c3s0-entry', text)
        self.assertEqual(text.count('class="prepared-part prepared-finished"'), 2)
        # The handed-on fact lies in a disintegration block of the preparation:
        # the fact and that block's title carry the started marker.
        self.assertEqual(text.count('class="prepared-part prepared-started"'), 2)
        self.assertIn('class="prepared-part prepared-started">At <a href="#c3s0-entry', text)

    def test_firing_premises_follow_the_citations_of_the_firing(self):
        rows = case_rows()
        by_key = {(r[0], r[1]): i for i, r in enumerate(rows)}
        self.assertEqual(firing_premises(rows, 1, by_key), [4, 2])
        del by_key[("(g[b])", CASE)]
        with self.assertRaisesRegex(AssertionError, "no row of the chapter"):
            firing_premises(rows, 1, by_key)

    def test_implicit_reflexivity_keeps_its_place_among_hypothesis_premises(self):
        rows = case_rows()
        rows[1][5:5] = ["(=[b,b])", CASE]
        by_key = {(row[0], row[1]): i for i, row in enumerate(rows)}
        incoming, outgoing = adjacency(resolved_dependencies(rows, []))
        parts = prepared_parts(rows, 1, frozenset({4, 5}), by_key, incoming, outgoing)
        self.assertEqual(parts["premises"], [("(=[b,b])", CASE), 4, 2])
        self.assertEqual(parts["established"], [4])
        self.assertEqual(parts["contributions"], [(2, [(5, (2,))])])

    def test_prepared_parts_split_finished_and_started_premises(self):
        rows = case_rows()
        by_key = {(r[0], r[1]): i for i, r in enumerate(rows)}
        incoming, outgoing = adjacency(resolved_dependencies(rows, []))
        self.assertEqual(
            prepared_parts(rows, 1, frozenset({4, 5}), by_key, incoming, outgoing),
            {"premises": [4, 2], "established": [4], "contributions": [(2, [(5, (2,))])]})
        # Without the first premise in the block, both premises are only started.
        self.assertEqual(
            prepared_parts(rows, 1, frozenset({5}), by_key, incoming, outgoing),
            {"premises": [4, 2], "established": [],
             "contributions": [(4, [(5, (4,))]), (2, [(5, (2,))])]})


def numbered(node, number):
    node["number"], node["anchor"] = number, "c3s0-block-" + number.replace(".", "-")
    node["common_number"] = number
    return node


def prepared_case():
    """A preparation at main finishing premise 1 (row 4, inside a nested block)
    and starting premise 2 (row 2) with the fact row 5; the firing block in the
    case finishes premise 2 and fires (row 1)."""
    inner = numbered(block_node("integration", [row_node(4)], goal=4, outputs=[4], namespace="main"), "3.1.1.1")
    preparation = numbered(block_node(
        "preparation", [row_node(5), inner], firing=1, outputs=[4], namespace="main",
        parts={"premises": [4, 2], "established": [4], "contributions": [(2, [(5, (2,))])]}), "3.1.1")
    firing = numbered(block_node("firing", [row_node(2), row_node(1)], goal=1, firing=1, outputs=[1],
                                 namespace=CASE), "3.1.2.1")
    anchors = {i: f"c3s0-entry{i}" for i in (1, 2, 4, 5, 8)}
    numbers = {5: 1, 4: 2, 2: 3, 1: 4, 8: 5}
    return preparation, inner, firing, anchors, numbers


class PreparationTests(unittest.TestCase):
    def test_step_and_block_links(self):
        self.assertEqual(step_link(7, {7: "c1s0-entry7"}, {7: 4}), '<a href="#c1s0-entry7">step 4</a>')
        # Common notation numbers only what it shows: a differing number or
        # destination rides on the link for the notation script to swap.
        self.assertEqual(step_link(7, {7: "c1s0-entry7"}, {7: 4}, lambda index: ("#c1s0-entry7", "step 4")),
                         '<a href="#c1s0-entry7">step 4</a>')
        self.assertEqual(step_link(7, {7: "c1s0-entry7"}, {7: 4}, lambda index: ("#c1s0-entry7", "step 2")),
                         '<a href="#c1s0-entry7" data-mixed-href="#c1s0-entry7" data-common-href="#c1s0-entry7"'
                         ' data-common-label="step 2">step 4</a>')
        self.assertEqual(step_link(7, {7: "c1s0-entry7"}, {7: 4}, lambda index: ("#c1s0-axiom7", "axiom 1")),
                         '<a href="#c1s0-entry7" data-mixed-href="#c1s0-entry7" data-common-href="#c1s0-axiom7"'
                         ' data-common-label="axiom 1">step 4</a>')
        block = {"number": "1.2", "common_number": "1.2", "anchor": "c1s0-block-1-2"}
        self.assertEqual(block_link(block), '<a href="#c1s0-block-1-2">block 1.2</a>')
        self.assertEqual(block_link(dict(block, common_number="1.1")),
                         '<a href="#c1s0-block-1-2" data-mixed-href="#c1s0-block-1-2" data-common-href="#c1s0-block-1-2"'
                         ' data-common-label="block 1.1">block 1.2</a>')
        with self.assertRaisesRegex(AssertionError, "common notation does not show"):
            block_link(dict(block, common_number=None))

    def test_firing_links_pair_each_firing_with_its_blocks(self):
        rows = case_rows()
        tree = reader_plan(rows, resolved_dependencies(rows, []))
        firing_blocks, preparations = firing_links(tree)
        (firing,) = blocks_of(tree, "firing")
        blocks = sorted(blocks_of(tree, "preparation"), key=lambda block: block["namespace"].count("_boundary_"))
        self.assertEqual(firing_blocks, {1: firing})
        self.assertEqual(dict(preparations), {1: blocks})
        self.assertEqual(len(blocks), 2)
        lonely = block_node("root", [block_node("preparation", [row_node(4)], firing=1, namespace="main")],
                            namespace="main")
        with self.assertRaisesRegex(AssertionError, "without the firing block"):
            firing_links(lonely)

    def test_continuation_links_both_ways_and_marks_the_finished_premise(self):
        outer, _, firing, anchors, numbers = prepared_case()
        continuation = numbered(block_node(
            "preparation", [row_node(2)], firing=1, outputs=[2], namespace=CASE,
            parts={"premises": [4, 2], "established": [2], "contributions": []}), "3.1.2.1.1")
        firing["children"] = [continuation, row_node(1)]
        preparations = [outer, continuation]
        self.assertIs(finishing_block(2, firing, preparations), continuation)
        outer_header, _ = preparation_header(outer, case_rows(), str, str, firing, preparations, anchors, numbers)
        inner_header, _ = preparation_header(continuation, case_rows(), str, str, firing, preparations, anchors, numbers)
        self.assertIn("finished in " + block_link(continuation), outer_header)
        self.assertIn("started in " + block_link(outer), inner_header)
        self.assertIn("Prepares premise 2 of 2 — finished in this block", inner_header)
        marks, _ = prepared_marks({1: firing}, {1: preparations}, {}, defaultdict(set), anchors, numbers)
        self.assertEqual(len(marks[2]), 1)
        self.assertIn("started in " + block_link(outer), marks[2][0][1])

    def test_a_firing_without_preceding_steps_has_no_empty_preparation(self):
        rows = case_rows()
        rows[2][2:] = ["task formulation"]
        tree = reader_plan(rows, resolved_dependencies(rows, []))
        firing = blocks_of(tree, "firing")[0]
        self.assertEqual(firing["children"], [row_node(1)])
        self.assertTrue(all(block["members"] for block in blocks_of(tree, "preparation")))

    def test_finishing_block_is_the_preparation_or_the_firing_block(self):
        preparation, _, firing, _, _ = prepared_case()
        self.assertIs(finishing_block(4, firing, [preparation]), preparation)
        self.assertIs(finishing_block(2, firing, [preparation]), firing)
        self.assertIsNone(finishing_block(8, firing, [preparation]))

    def test_displayed_users_follow_hidden_repeats(self):
        citers = defaultdict(set, {3: {4}, 4: {6}})
        self.assertEqual(displayed_users({3, 7}, {}, citers), {3, 7})
        self.assertEqual(displayed_users({3, 7}, {3: 0}, citers), {4, 7})
        self.assertEqual(displayed_users({3}, {3: 0, 4: 0}, citers), {6})
        with self.assertRaisesRegex(AssertionError, "no shown step"):
            displayed_users({3}, {3: 0}, defaultdict(set))

    def test_marker_html_styles_finished_and_started_lines(self):
        self.assertEqual(marker_html([("finished", "A", False), ("started", "B", False)]),
                         '<div class="prepared-part prepared-finished">A</div>'
                         '<div class="prepared-part prepared-started">B</div>')
        # A line led by a step common notation omits shows only where both notations are shown.
        self.assertEqual(marker_html([("started", "B", True)]),
                         '<div class="prepared-part prepared-started" data-common-omitted="true">B</div>')
        self.assertEqual(marker_html([]), "")
        with self.assertRaises(AssertionError):
            marker_html([("other", "A", False)])

    def test_common_list_hides_omitted_links_with_their_commas(self):
        hide = '<span data-common-omitted="true">'
        self.assertEqual(common_list([("A", False)]), "A")
        self.assertEqual(common_list([("A", False), ("B", True), ("C", False)]), f"A{hide}, B</span>, C")
        # Every link before the first kept one is omitted: its comma goes too.
        self.assertEqual(common_list([("A", True), ("B", False), ("C", False)]),
                         f"{hide}A</span>{hide}, </span>B, C")
        self.assertEqual(common_list([("A", True), ("B", True)]), f"{hide}A</span>{hide}, B</span>")
        with self.assertRaisesRegex(AssertionError, "empty list"):
            common_list([])

    def test_step_list_never_resolves_an_omitted_step_in_common_notation(self):
        anchors, numbers = {3: "c1s0-entry3", 5: "c1s0-entry5"}, {3: 1, 5: 2}

        def common_step(index):
            assert index != 5, "the omitted step has no common-notation target"
            return "#c1s0-entry3", "step 1"

        self.assertEqual(step_list([3, 5], anchors, numbers, common_step, lambda index: index == 5),
                         '<a href="#c1s0-entry3">step 1</a>'
                         '<span data-common-omitted="true">, <a href="#c1s0-entry5">step 2</a></span>')
        self.assertEqual(step_list([3, 5], anchors, numbers),
                         '<a href="#c1s0-entry3">step 1</a>, <a href="#c1s0-entry5">step 2</a>')
        with self.assertRaises(AssertionError):
            step_list([3, 5], anchors, numbers, common_step)   # without the predicate the step is resolved

    def test_a_block_link_in_text_common_notation_hides_has_no_common_number(self):
        block = {"number": "1.2", "common_number": None, "anchor": "c1s0-block-1-2"}
        self.assertEqual(block_link(block, common=False), '<a href="#c1s0-block-1-2">block 1.2</a>')
        with self.assertRaisesRegex(AssertionError, "common notation does not show"):
            block_link(block)

    def test_headers_and_marks_name_an_omitted_starting_step_only_where_both_notations_show(self):
        preparation, inner, firing, anchors, numbers = prepared_case()
        omitted = lambda index: index == 5   # the fact starting premise 2 is a copy identity
        hide = '<span data-common-omitted="true">'
        _, common = firing_header(firing, [1], "F", "C", [preparation], anchors, numbers, None, omitted)
        self.assertIn(f'{hide}started in <a href="#c3s0-block-3-1-1">block 3.1.1</a> '
                      f'({hide}<a href="#c3s0-entry5">step 1</a></span>), </span>finished here', common)
        # The firing block finishes premise 2: its mark names the starter only where both notations show.
        marks, _ = prepared_marks({1: firing}, {1: [preparation]}, {}, defaultdict(set), anchors, numbers,
                                  None, omitted)
        self.assertEqual(marks[2], [("finished", f"Premise 2 of 2 — finished here{hide}; started in "
                                     f'{hide}<a href="#c3s0-block-3-1-1">block 3.1.1</a></span></span>.', False)])
        # A continuation finishing the premise names the starter's omitted steps where both notations show.
        continuation = numbered(block_node(
            "preparation", [row_node(2)], firing=1, outputs=[2], namespace=CASE,
            parts={"premises": [4, 2], "established": [2], "contributions": []}), "3.1.2.1.1")
        firing["children"] = [continuation, row_node(1)]
        header, _ = preparation_header(continuation, case_rows(), str, str, firing, [preparation, continuation],
                                       anchors, numbers, None, None, omitted)
        self.assertIn('<span class="reader-prose" data-common-omitted="true">Premise 2 of 2 — started in '
                      '<a href="#c3s0-block-3-1-1">block 3.1.1</a>', header)
        # A started step inside a nested block leads that block's line, hidden where only common notation shows.
        preparation["children"] = [block_node("integration", [row_node(5)], goal=5, outputs=[5], namespace="main"),
                                   inner]
        _, cards = prepared_marks({1: firing}, {1: [preparation]}, {}, defaultdict(set, {5: {2}}), anchors, numbers,
                                  None, omitted)
        (line,) = cards[id(preparation["children"][0])]
        self.assertEqual((line[0], line[2]), ("started", True))
        self.assertTrue(line[1].startswith('At <a href="#c3s0-entry5">step 1</a>: Contributes to premise 2 of 2'))

    def test_firing_header_finishes_the_preparation(self):
        preparation, _, firing, anchors, numbers = prepared_case()
        formal, common = firing_header(firing, [1], "F", "C", [], anchors, numbers)
        self.assertEqual((formal, common), ('<span class="reader-label">Result:</span> F',
                                            '<span class="reader-label">Result:</span> C'))
        formal, common = firing_header(firing, [1], "F", "C", [preparation], anchors, numbers)
        lines = ('<span class="reader-prose">Premise 1 of 2 — finished in <a href="#c3s0-block-3-1-1">block 3.1.1</a>'
                 ' at <a href="#c3s0-entry4">step 2</a>.</span>'
                 '<span class="reader-prose">Premise 2 of 2 — started in <a href="#c3s0-block-3-1-1">block 3.1.1</a>'
                 ' (<a href="#c3s0-entry5">step 1</a>), finished here at <a href="#c3s0-entry2">step 3</a>.</span>')
        self.assertEqual(formal, '<span class="reader-label">Result:</span> F' + lines)
        self.assertEqual(common, '<span class="reader-label">Result:</span> C' + lines)
        preparation["parts"]["premises"].append(8)
        formal, _ = firing_header(firing, [1], "F", "C", [preparation], anchors, numbers)
        self.assertIn('Premise 3 of 3 — taken from <a href="#c3s0-entry8">step 5</a>.', formal)
        with self.assertRaises(AssertionError):
            firing_header(dict(firing, kind="integration"), [1], "F", "C", [], anchors, numbers)
        with self.assertRaises(AssertionError):
            firing_header(firing, [2], "F", "C", [], anchors, numbers)

    def test_firing_header_names_a_reflexivity_premise_without_a_step_link(self):
        preparation, _, firing, anchors, numbers = prepared_case()
        preparation["parts"]["premises"].insert(0, ("(=[b,b])", CASE))
        formal, common = firing_header(firing, [1], "F", "C", [preparation], anchors, numbers)
        for header in (formal, common):
            self.assertIn("Premise 1 of 3 — <code>(=[b,b])</code> holds by reflexivity.", header)
            self.assertIn("Premise 2 of 3 — finished in", header)

    def test_preparation_header_names_what_it_finishes_and_starts(self):
        preparation, _, firing, anchors, numbers = prepared_case()
        rows = case_rows()
        formal, common = preparation_header(preparation, rows, lambda e: "F" + e, lambda e: "C" + e,
                                            firing, [preparation], anchors, numbers)
        block = '<a href="#c3s0-block-3-1-2-1">block 3.1.2.1</a>'
        self.assertEqual(formal, (
            '<span class="reader-label">Prepares premise 1 of 2 — finished in this block:</span> '
            '<span class="block-products">F(q[rec,b])</span>'
            f'<span class="reader-label">Contributes to premise 2 of 2 — started in this block, finished in {block}'
            ' at <a href="#c3s0-entry2">step 3</a>:</span> <span class="block-products">F(g[b])</span>'
            f'<span class="reader-prose">The hypothesis fires in {block} at <a href="#c3s0-entry1">step 4</a>.</span>'))
        self.assertIn('<span class="block-products">C(q[rec,b])</span>', common)
        # A premise the block neither finishes nor starts gets no line.
        preparation["parts"]["premises"].append(8)
        again, _ = preparation_header(preparation, rows, lambda e: e, lambda e: e, firing, [preparation],
                                      anchors, numbers)
        self.assertNotIn("premise 3", again)
        self.assertIn("premise 1 of 3", again)
        with self.assertRaises(AssertionError):
            preparation_header(dict(preparation, goal=4), rows, str, str, firing, [preparation], anchors, numbers)

    def test_prepared_marks_mark_steps_and_the_nested_block_holding_them(self):
        preparation, inner, firing, anchors, numbers = prepared_case()
        rows_marked, cards_marked = prepared_marks({1: firing}, {1: [preparation]}, {}, defaultdict(set),
                                                   anchors, numbers)
        fires = ('<a href="#c3s0-block-3-1-2-1">block 3.1.2.1</a> at <a href="#c3s0-entry1">step 4</a>')
        first = f"Premise 1 of 2 — finished here; the hypothesis fires in {fires}."
        self.assertEqual(rows_marked[4], [("finished", first, False)])
        self.assertEqual(cards_marked[id(inner)], [("finished", f'At <a href="#c3s0-entry4">step 2</a>: {first}', False)])
        self.assertEqual(rows_marked[5], [(
            "started", 'Contributes to premise 2 of 2 — started here, finished in '
                       '<a href="#c3s0-block-3-1-2-1">block 3.1.2.1</a> at <a href="#c3s0-entry2">step 3</a>; '
                       'used at <a href="#c3s0-entry2">step 3</a>.', False)])
        self.assertEqual(rows_marked[2], [(
            "finished", 'Premise 2 of 2 — finished here; started in <a href="#c3s0-block-3-1-1">block 3.1.1</a>.',
            False)])
        self.assertNotIn(id(preparation), cards_marked)
        # A marked step hidden as a repeat is marked on the shown row it repeats.
        preparation, inner, firing, anchors, numbers = prepared_case()
        shown = preparation["children"][0]
        hidden_block = numbered(block_node(
            "preparation", [shown, row_node(6), inner], firing=1, outputs=[4], namespace="main",
            parts={"premises": [4, 2], "established": [4], "contributions": [(2, [(6, (2,))])]}), "3.1.1")
        rows_marked, _ = prepared_marks({1: firing}, {1: [hidden_block]}, {6: 5}, defaultdict(set),
                                        anchors, numbers)
        self.assertEqual([state for state, _, _ in rows_marked[5]], ["started"])
        self.assertNotIn(6, rows_marked)
        with self.assertRaisesRegex(AssertionError, "outside its block"):
            prepared_marks({1: firing}, {1: [hidden_block]}, {6: 9}, defaultdict(set), anchors, numbers)


if __name__ == "__main__":
    unittest.main()


class CaseRefutationPackingTests(unittest.TestCase):
    def test_closing_row_moves_into_its_case_after_outside_prerequisites(self):
        from proof_reader_html import pack_case_refutations

        scope = "main_boundary_ordis_first"
        case = block_node("ordis", [row_node(4)], namespace=scope, goal=4)
        other = block_node("ordis", [row_node(3)], namespace="main_boundary_ordis_second", goal=3)
        plan = block_node("root", [case, other, row_node(2), row_node(1), row_node(0)], namespace="main", goal=0)
        rows = [[str(i), "main", "contradiction" if i == 1 else "given"] for i in range(5)]
        rows[4][1], rows[3][1] = scope, other["namespace"]
        edges = {(4, 1), (2, 1), (1, 0), (3, 0)}
        original = [row[:] for row in rows]
        pack_case_refutations(plan, {scope: 1}, rows, edges)
        self.assertEqual(expanded_rows(case), [4, 1])
        self.assertEqual(expanded_rows(plan), [2, 4, 1, 3, 0])
        self.assertEqual(rows, original)
        self.assertEqual(case["members"], {4, 1})
        self.assertEqual(plan["members"], set(range(5)))
        # Only the packed closing row is marked as the case's receipt.
        leaves = {child["index"]: child for node in (case, other, plan) for child in node["children"] if child["kind"] == "row"}
        self.assertIs(leaves[1]["receipt"], True)
        self.assertEqual({index for index, leaf in leaves.items() if leaf.get("receipt")}, {1})

    def test_a_closing_row_cannot_be_duplicated_between_cases(self):
        from proof_reader_html import pack_case_refutations

        with self.assertRaisesRegex(AssertionError, "several case cards"):
            pack_case_refutations(block_node("root", [row_node(0)]), {"first": 1, "second": 1}, [["goal", "main", "given"]], set())

    def test_refuted_case_does_not_inherit_the_other_cases_conclusion(self):
        zero = "main_boundary_ordis_(or1[N,m,s,i0])_((=[i0,m]))"
        successor = "main_boundary_ordis_(or1[N,m,s,i0])_((inSequence[N,m,s]))"
        goal, disjunction, negated = "(=[P,Q])", "(or1[N,m,s,i0])", "!(=[i0,m])"
        rows = [
            [goal, "main", "or convergence", disjunction, "main", goal, successor, negated, "main"],
            [negated, "main", "contradiction", "(p[m])", zero, "!(p[m])", "main"],
            ["(p[m])", zero, "implication"],
            [goal, successor, "implication"],
        ]
        with patch.object(generator, "_or_entities_for_render", frozenset({"or1"})):
            _, scopes = generator._partition_stack_subproofs(rows)
        info = {scope["ns"]: scope["title_info"] for scope in scopes}
        self.assertEqual(info[zero]["goal_kind"], "contradiction")
        self.assertIsNone(info[zero]["goal_expr"])
        self.assertEqual(info[zero]["refuted_case"], negated)
        self.assertEqual(info[successor]["goal_expr"], goal)


# Two case analyses at main, as in HWD1's full adder (row 1.2a): a case of or2
# cites the receipt of the refuted case of or1, which holds at main.
OR1_CASE = "main_boundary_ordis_(or1[a,b])_((in[a,N]))"
OR2_FIRST = "main_boundary_ordis_(or2[c,d])_((in[c,N]))"
OR2_SECOND = "main_boundary_ordis_(or2[c,d])_((in[d,N]))"


def crossing_receipt_rows():
    """Three refuted cases; the first case of or2 cites the receipt of the case of or1."""
    return [
        ["(g[a])", "main", "equality1", "!(in[c,N])", "main", "!(in[d,N])", "main"],
        ["!(in[a,N])", "main", "contradiction", "(p[a])", OR1_CASE, "!(p[a])", "main"],
        ["(p[a])", OR1_CASE, "equality1", "(in[a,N])", OR1_CASE, "(=[a,a])", "main"],
        ["(in[a,N])", OR1_CASE, "or disintegration", "(or1[a,b])", "main"],
        ["!(in[c,N])", "main", "contradiction", "(q[c])", OR2_FIRST, "!(q[c])", "main"],
        ["(q[c])", OR2_FIRST, "equality1", "(in[c,N])", OR2_FIRST, "!(in[a,N])", "main"],
        ["(in[c,N])", OR2_FIRST, "or disintegration", "(or2[c,d])", "main"],
        ["!(in[d,N])", "main", "contradiction", "(r[d])", OR2_SECOND, "!(r[d])", "main"],
        ["(r[d])", OR2_SECOND, "equality1", "(in[d,N])", OR2_SECOND, "(=[a,a])", "main"],
        ["(in[d,N])", OR2_SECOND, "or disintegration", "(or2[c,d])", "main"],
        ["(or1[a,b])", "main", "task formulation"],
        ["(or2[c,d])", "main", "task formulation"],
        ["!(p[a])", "main", "task formulation"],
        ["!(q[c])", "main", "task formulation"],
        ["!(r[d])", "main", "task formulation"],
        ["(=[a,a])", "main", "task formulation"],
    ]


def card_membership(text):
    """
    The innermost block card around every element id and every local link of a page section.

    Returns (cards, owner, links, receipts): cards lists (kind, enclosing card index or None) per
    card in document order, owner maps an element id to its innermost card index or None, links
    lists (href, innermost card index or None) per local link, and receipts is the set of the ids
    of the rows marked as a packed case receipt (`data-case-receipt`).
    """
    from html.parser import HTMLParser
    cards, owner, links, receipts = [], {}, [], set()

    class Parser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack = []   # (is card, card index) per open div

        def innermost(self):
            return next((index for card, index in reversed(self.stack) if card), None)

        def handle_starttag(self, tag, attrs):
            data = dict(attrs)
            inner = self.innermost()
            if data.get("id"):
                owner[data["id"]] = inner
            if data.get("data-case-receipt") == "true":
                receipts.add(data["id"])
            if tag == "a" and data.get("href", "").startswith("#") and len(data["href"]) > 1:
                links.append((data["href"], inner))
            if tag == "div":
                card = "subproof-card" in data.get("class", "").split()
                if card:
                    cards.append((data["data-block-kind"], inner))
                self.stack.append((card, len(cards) - 1 if card else None))

        def handle_endtag(self, tag):
            if tag == "div":
                self.stack.pop()

    Parser().feed(text)
    return cards, owner, links, receipts


class CaseReceiptTests(unittest.TestCase):
    def test_a_receipt_another_case_cites_stays_in_its_card_and_is_marked(self):
        rows = crossing_receipt_rows()
        tree = reader_plan(rows, resolved_dependencies(rows, []))
        rows = [rows[i] for i in reversed(expanded_rows(tree))]
        readable = Mock()
        readable.presentation_base = readable
        readable.presentation.return_value = readable
        readable.formula.side_effect = lambda text: text
        readable.rule_application.side_effect = lambda expression, *args, **kwargs: expression
        with patch.object(generator, "_readable_form_for_render", readable), \
                patch.object(generator, "_or_entities_for_render", frozenset({"or1", "or2"})):
            text = render_reader_proof(rows, "c9s0", generator, [])
        index = {row[0]: i for i, row in enumerate(rows) if row[1] == "main"}
        anchor = {case: f"c9s0-entry{index[receipt]}"
                  for case, receipt in ((OR1_CASE, "!(in[a,N])"), (OR2_FIRST, "!(in[c,N])"), (OR2_SECOND, "!(in[d,N])"))}
        assumption = {case: f"c9s0-entry{i}" for i, row in enumerate(rows) for case in anchor
                      if row[1] == case and row[2] == "or disintegration"}
        cards, owner, links, receipts = card_membership(text)
        self.assertEqual([kind for kind, _ in cards], ["ordis"] * 3)
        # Every receipt closes its own card, the one or2's first case cites included, and only receipts are marked.
        for case in anchor:
            self.assertIsNotNone(owner[anchor[case]])
            self.assertEqual(owner[anchor[case]], owner[assumption[case]], case)
        self.assertEqual(receipts, set(anchor.values()))
        # The case of or2 cites the receipt of or1's case: its link lands in that sibling card, at the receipt.
        self.assertIn((f"#{anchor[OR1_CASE]}", owner[anchor[OR2_FIRST]]), links)
        for href, card in links:
            destination = owner[href[1:]]
            if card is not None and destination is not None and destination != card:
                self.assertIn(href[1:], receipts, href)
        # The refuted card's header names its closing step.
        self.assertIn(f'The contradiction closes this case at <a href="#{anchor[OR1_CASE]}"', text)


# The three linked OR-case cards of row 1.1c of HWD1 (processed chapter 470 of the shortcut run
# hwd1rt_audit1, before naming): cut down to the rows on the paths between them, each row's citations
# trimmed to the rows of the cut. A refuted xorGate case's receipt reduces the xor OR (or46), an
# andGate case uses it; that case's receipt reduces the andGate OR (or51), a second xorGate case uses it.
X1 = "main_boundary_ordis_(xorGate[i0,i1,v1,v2,v3])_((and31[v2,i1,v1,i0,v3]))"
A3 = "main_boundary_ordis_(andGate[i0,i1,v1,v2,v4])_((and31[v1,i0,v2,i1,v4]))"
X2 = "main_boundary_ordis_(xorGate[i0,i1,v1,v2,v3])_((and31[v1,i1,v2,i0,v3]))"
CHAPTER_470_CUT = [
    ["(in3[v1,v2,v6,+])", "main", "contradiction", "!(in3[v1,v2,v6,+])", "main"],
    ["!(in3[v1,v2,v6,+])", "main", "task formulation"],
    ["(xorGate[i0,i1,v1,v2,v3])", "main", "task formulation"],
    ["(andGate[i0,i1,v1,v2,v4])", "main", "task formulation"],
    ["!(and31[v2,i1,v1,i0,v3])", "main", "contradiction", "!(in3[v4,v2,v2,+])", X1, "(in3[v4,v2,v2,+])", X1],
    ["(or46[v1,i0,v2,v3,i1])", "main", "implication", "!(and31[v2,i1,v1,i0,v3])", "main"],
    ["!(and31[v1,i0,v2,i1,v4])", "main", "contradiction", "!(in2[v2,v2,s])", A3, "(in2[v2,v2,s])", A3],
    ["(or51[v1,i0,v2,v4,i1])", "main", "implication", "!(and31[v1,i0,v2,i1,v4])", "main"],
    ["!(in3[v4,v2,v2,+])", X1, "equality1", "!(in3[v1,v2,v6,+])", "main"],
    ["(in3[v4,v2,v2,+])", X1, "equality1", "(and31[v2,i1,v1,i0,v3])", X1],
    ["(and31[v2,i1,v1,i0,v3])", X1, "or disintegration", "(xorGate[i0,i1,v1,v2,v3])", "main"],
    ["(and31[v1,i0,v2,i1,v4])", A3, "or disintegration", "(andGate[i0,i1,v1,v2,v4])", "main"],
    ["(or46[v4,v4,v2,v3,v2])", A3, "equality1", "(or46[v1,i0,v2,v3,i1])", "main"],
    ["(in2[v2,v2,s])", A3, "equality1", "(and31[v1,i0,v2,i1,v4])", A3],
    ["!(in2[v2,v2,s])", A3, "equality1", "(or46[v4,v4,v2,v3,v2])", A3],
    ["(and31[v1,i1,v2,i0,v3])", X2, "or disintegration", "(xorGate[i0,i1,v1,v2,v3])", "main"],
    ["(or51[v3,v2,v2,v4,v3])", X2, "equality1", "(or51[v1,i0,v2,v4,i1])", "main", "(and31[v1,i1,v2,i0,v3])", X2],
]


class InterleavedOrCardTests(unittest.TestCase):
    def test_unit_requirements_projects_edges_the_terminal_and_the_opening_units(self):
        nodes = [row_node(0), row_node(1), row_node(2), block_node("ordis", [row_node(3), row_node(4)])]
        edges = {(1, 0), (2, 1), (3, 4), (4, 2)}
        self.assertEqual(unit_requirements(nodes, edges), {0: {1}, 1: {2}, 2: {3}, 3: set()})
        self.assertEqual(unit_requirements(nodes, edges, 0), {0: {1, 2, 3}, 1: {2}, 2: {3}, 3: set()})
        opened = unit_requirements(nodes, edges, 0, first=(nodes[3], nodes[2]))
        self.assertEqual(opened, {0: {1, 2, 3}, 1: {2}, 2: {3}, 3: set()})
        with self.assertRaisesRegex(AssertionError, "depends on a later unit"):
            unit_requirements(nodes, edges, first=(nodes[2], nodes[3]))
        with self.assertRaisesRegex(AssertionError, "opens the schedule twice"):
            unit_requirements(nodes, edges, first=(nodes[3], nodes[3]))
        with self.assertRaises(AssertionError):
            unit_requirements([row_node(0), row_node(0)], set())

    def test_contracts_acyclically_tells_an_orderable_graph_from_a_cycle(self):
        a = block_node("ordis", [row_node(3)], namespace="main_boundary_ordis_a")
        b = block_node("ordis", [row_node(1)], namespace="main_boundary_ordis_b")
        self.assertTrue(contracts_acyclically([a, row_node(2), b], {(3, 2), (2, 1)}))
        cohort = block_node("cohort", [a, b])
        self.assertFalse(contracts_acyclically([row_node(2), cohort], {(3, 2), (2, 1)}))
        self.assertTrue(contracts_acyclically([row_node(2), cohort], {(3, 2)}))
        self.assertTrue(contracts_acyclically([], set()))

    def test_interleaved_case_analyses_of_row_1_1c_read_card_by_card(self):
        rows = [list(row) for row in CHAPTER_470_CUT]
        edges = resolved_dependencies(rows, [])
        tree = reader_plan(rows, edges)
        order = expanded_rows(tree)
        self.assertEqual(sorted(order), list(range(len(rows))))
        positions = {index: position for position, index in enumerate(order)}
        self.assertTrue(all(positions[a] < positions[b] for a, b in edges))
        cards = {child["namespace"]: child for child in tree["children"] if child["kind"] == "ordis"}
        self.assertEqual(set(cards), {X1, A3, X2})
        sequence = [child.get("namespace") if child["kind"] == "ordis" else child["index"]
                    for child in tree["children"]]
        # Each card follows the receipt and reduced OR it needs: X1, receipt, or46, A3, receipt, or51, X2.
        self.assertLess(sequence.index(X1), sequence.index(4))
        self.assertLess(sequence.index(4), sequence.index(5))
        self.assertLess(sequence.index(5), sequence.index(A3))
        self.assertLess(sequence.index(A3), sequence.index(6))
        self.assertLess(sequence.index(6), sequence.index(7))
        self.assertLess(sequence.index(7), sequence.index(X2))
        self.assertEqual(sequence[-1], 0)
        # The former single cohort of the three cards would be a cycle.
        others = [child for child in tree["children"] if child["kind"] != "ordis"]
        cohort = block_node("cohort", list(cards.values()))
        self.assertFalse(contracts_acyclically(others + [cohort], edges, 0))
        with self.assertRaisesRegex(AssertionError, "cyclic reader"):
            schedule_nodes(others + [cohort], edges, 0, False)


class OrCaseTitleTests(unittest.TestCase):
    def test_an_or_case_scope_is_recognized_by_the_category_of_its_or(self):
        case = "main_boundary_ordis_(xorGate[i0,i1,a,b,c])_((and31[b,i1,a,i0,c]))"
        with patch.object(generator, "_or_entities_for_render", frozenset({"xorGate", "orGate"})):
            info = generator._scope_title_info(case, "main", None, {})
            introduction = generator._scope_title_info(
                "main_boundary_orint_(orGate[i0,i1,a,b,c])_((and30[a,i1,b,c]))", "main", None, {})
        self.assertEqual(info["kind"], "_ordis_ branch")
        self.assertEqual(info["or_expr"], "(xorGate[i0,i1,a,b,c])")
        self.assertEqual(info["disjunct"], "(and31[b,i1,a,i0,c])")
        self.assertIsNone(info["goal_expr"])
        self.assertEqual(introduction["kind"], "_orint_ subproof")
        self.assertEqual(introduction["or_expr"], "(orGate[i0,i1,a,b,c])")
        self.assertEqual(introduction["goal_expr"], "(and30[a,i1,b,c])")
        with patch.object(generator, "_or_entities_for_render", frozenset({"or1"})):
            numbered = generator._scope_title_info(
                "main_boundary_ordis_(or1[a,b])_((in[a,N]))", "main", None,
                {generator._norm_expr("(or1[a,b])"): "(p[a])"})
            negated = generator._scope_title_info(
                "main_boundary_ordis_!(and98[x,y,z,w])_((=[z,w]))", "main", None, {})
            plain = generator._scope_title_info("main_boundary_x", "main", None, {})
            with self.assertRaisesRegex(AssertionError, "names no OR entity"):
                generator._scope_title_info(case, "main", None, {})
            with self.assertRaisesRegex(AssertionError, "names no OR entity"):
                generator._scope_title_info("main_boundary_ordis_(and31[a,b,c,d,e])_((=[a,b]))", "main", None, {})
        self.assertEqual((numbered["kind"], numbered["goal_expr"]), ("_ordis_ branch", "(p[a])"))
        self.assertEqual((negated["kind"], negated["or_expr"], negated["disjunct"]),
                         ("_ordis_ branch", "!(and98[x,y,z,w])", "(=[z,w])"))
        self.assertEqual(plain["kind"], "subproof")
        with patch.object(generator, "_or_entities_for_render", frozenset()):
            with self.assertRaisesRegex(AssertionError, "names no OR entity"):
                generator._scope_title_info("main_boundary_orint_(or1[a,b])_((in[a,N]))", "main", None, {})

    def test_or_entity_names_reads_the_category_from_the_shared_registry(self):
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            registry = {"xorGate": {"category": "or"}, "or3": {"category": "or"},
                        "and31": {"category": "and"}, "implication9": {"category": "implication"}}
            (Path(folder) / visu_helpers.SHARED_DEFINITION_REGISTRY).write_text(json.dumps(registry), encoding="utf-8")
            self.assertEqual(generator.or_entity_names(folder), frozenset({"xorGate", "or3"}))
            self.assertEqual(generator.or_entity_names(Path(folder) / "absent"), frozenset())
            (Path(folder) / visu_helpers.SHARED_DEFINITION_REGISTRY).unlink()
            with self.assertRaisesRegex(AssertionError, "missing shared definition registry"):
                generator.or_entity_names(folder)


# A refuted positive-product scope (the existence head of an induction step
# block) with a negated-compound scope nested in it, and the negated-compound
# form alone. A scope `contradiction_<P>` assumes the negation of its product.
POSITIVE_SCOPE = "main_boundary_contradiction_(=[a,b])"
NESTED_SCOPE = POSITIVE_SCOPE + "_boundary_contradiction_!(=[c,e])"
NEGATED_SCOPE = "main_boundary_contradiction_!(=[a,b])"


def positive_product_rows():
    """Given a = c and e = c, assume a != b; inside, assume c = e, derive
    a = b and refute it with the outer assumption; from c != e follows
    e != c, which the given e = c refutes: a = b."""
    return [
        ["(=[a,b])", "main", "contradiction", "!(=[e,c])", POSITIVE_SCOPE, "(=[e,c])", "main"],
        ["!(=[e,c])", POSITIVE_SCOPE, "symmetry of inequality", "!(=[c,e])", POSITIVE_SCOPE],
        ["!(=[c,e])", POSITIVE_SCOPE, "contradiction", "(=[a,b])", NESTED_SCOPE, "!(=[a,b])", POSITIVE_SCOPE],
        ["(=[a,b])", NESTED_SCOPE, "equality1", "(=[c,e])", NESTED_SCOPE, "(=[a,c])", "main"],
        ["(=[c,e])", NESTED_SCOPE, "task formulation"],
        ["!(=[a,b])", POSITIVE_SCOPE, "task formulation"],
        ["(=[e,c])", "main", "task formulation"],
        ["(=[a,c])", "main", "task formulation"],
    ]


def negated_product_rows():
    """Given b != a, assume a = b, derive b = a there: a != b."""
    return [
        ["!(=[a,b])", "main", "contradiction", "(=[b,a])", NEGATED_SCOPE, "!(=[b,a])", "main"],
        ["(=[b,a])", NEGATED_SCOPE, "symmetry of equality", "(=[a,b])", NEGATED_SCOPE],
        ["(=[a,b])", NEGATED_SCOPE, "task formulation"],
        ["!(=[b,a])", "main", "task formulation"],
    ]


def render_reader_rows(rows):
    """Reader HTML of a processed section with an identity notation."""
    tree = reader_plan(rows, resolved_dependencies(rows, []))
    rows = [rows[i] for i in reversed(expanded_rows(tree))]
    readable = Mock()
    readable.presentation_base = readable
    readable.presentation.return_value = readable
    readable.formula.side_effect = lambda text: text
    readable.rule_application.side_effect = lambda expression, *args, **kwargs: expression
    with patch.object(generator, "_readable_form_for_render", readable), \
            patch.object(generator, "_or_entities_for_render", frozenset()):
        return render_reader_proof(rows, "c7s0", generator, [])


class ContradictionScopeReadingTests(unittest.TestCase):
    def test_a_scope_assumes_the_negation_of_its_product_in_either_polarity(self):
        from proof_reader_html import contradiction_seeds
        self.assertEqual(contradiction_seeds(positive_product_rows()),
                         {("!(=[a,b])", POSITIVE_SCOPE), ("(=[c,e])", NESTED_SCOPE)})
        self.assertEqual(contradiction_seeds(negated_product_rows()), {("(=[a,b])", NEGATED_SCOPE)})
        with self.assertRaisesRegex(AssertionError, "does not match its result"):
            contradiction_seeds([["(=[b,a])", "main", "contradiction",
                                  "!(=[b,a])", POSITIVE_SCOPE, "(=[b,a])", "main"]])

    def test_the_assumption_reads_as_assumed_and_the_closing_row_as_a_contradiction(self):
        from proof_reader_html import CONTRADICTION_SEED_PROSE, READER_PROSE, contradiction_seeds
        readable = visu_helpers.ReadableForm({}, {}, NOTATIONS, structured_implications=True)
        for rows in (positive_product_rows(), negated_product_rows()):
            seeds = contradiction_seeds(rows)
            for row in rows:
                caption = complete_caption(row, readable, (row[0], row[1]) in seeds)
                with self.subTest(row=row):
                    if row[2] == "contradiction":
                        self.assertIn(READER_PROSE["contradiction"], caption)
                    elif row[2] == "task formulation" and row[1] != "main":
                        self.assertIn(CONTRADICTION_SEED_PROSE, caption)
                        self.assertNotIn(READER_PROSE["task formulation"], caption)
                    elif row[2] == "task formulation":
                        self.assertIn(READER_PROSE["task formulation"], caption)
                        self.assertNotIn(CONTRADICTION_SEED_PROSE, caption)

    def test_a_positive_product_scope_renders_like_the_negated_form(self):
        from proof_reader_html import CONTRADICTION_SEED_PROSE, READER_PROSE
        for rows, scopes, givens in ((positive_product_rows(), 2, 2), (negated_product_rows(), 1, 1)):
            text = render_reader_rows(rows)
            cards, _, _, _ = card_membership(text)
            with self.subTest(scopes=scopes):
                self.assertEqual([kind for kind, _ in cards], ["subproof"] * scopes)
                self.assertEqual(text.count(CONTRADICTION_SEED_PROSE), scopes)
                self.assertEqual(text.count(READER_PROSE["task formulation"]), givens)
                self.assertEqual(text.count(READER_PROSE["contradiction"]), scopes)
