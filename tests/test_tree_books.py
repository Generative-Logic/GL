# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The run's per-branch proof books: independent 0..N-1 numbering, book_title, sibling links, up-to-date rule, and tree figure."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_tree
import tree_books
from generate_full_proof_graph import BookPart

# The tree: IncubatorA, then A; A forks into the tips B (custom book_title) and C (default title).
BATCHES = [
    {"name": "IncubatorA", "config": "IncubatorA"},
    {"name": "A", "config": "A", "parent": "IncubatorA"},
    {"name": "B", "config": "B", "parent": "A", "book_title": "Branch B Book"},
    {"name": "C", "config": "Cconfig", "parent": "A"},
]
ROWS = {"IncubatorA": ["(i1)", "(i2)"], "A": ["(a1)", "(a2)", "(a3)"], "B": ["(b1)"], "C": ["(c1)", "(c2)"]}


class TreeRun:
    """A scratch run with build records, compiled configs and processed views."""

    def __init__(self, root: Path):
        self.run = root / "files/runs/demo"
        self.configs = self.run / "configs"
        self.configs.mkdir(parents=True)
        for name, anchor in (("IncubatorA", "AnchorIncubator8"), ("A", "AnchorPeano"), ("B", "AnchorPeano"),
                             ("C", "AnchorPeano")):
            (self.configs / f"Config{name}.json").write_text(json.dumps({"anchor_name": anchor}), encoding="utf-8")
        self.ids = {}
        for name, precursors in (("IncubatorA", []), ("A", ["IncubatorA"]), ("B", ["IncubatorA", "A"]),
                                 ("C", ["IncubatorA", "A"])):
            self.record(name, precursors, f"id-{name}")
        self.view("B", incubator=True)
        self.view("C")

    def record(self, name, precursors, ident, built_on=None):
        folder = self.run / name
        folder.mkdir(parents=True, exist_ok=True)
        ids = dict(self.ids, **(built_on or {}))
        (folder / "batch.json").write_text(json.dumps({
            "schema": 1, "batch": name, "id": ident,
            "precursors": [{"batch": p, "id": ids[p]} for p in precursors]}), encoding="utf-8")
        self.ids[name] = ident

    def view(self, tip, incubator=False, rows=None):
        rows = dict(ROWS, **(rows or {}))
        families = [("processed_proof_graph", ["A", tip])] + (
            [("incubator/processed_proof_graph", ["IncubatorA"])] if incubator else [])
        for folder, batches in families:
            processed = self.run / "proof_graphs" / tip / folder
            processed.mkdir(parents=True, exist_ok=True)
            listed, sections = [], []
            for batch in batches:
                sections.append({"batch": batch, "id": self.ids[batch], "first": len(listed), "count": len(rows[batch])})
                listed += [f"{row}\tsingle chapter proof\t-1" for row in rows[batch]]
            (processed / "global_theorem_list.txt").write_text("\n".join(listed) + "\n", encoding="utf-8")
            (processed / "batch_sections.json").write_text(json.dumps({"schema": 1, "sections": sections}),
                                                           encoding="utf-8")


class TreeBooksTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.tree = TreeRun(Path(self.temporary.name))
        patcher = patch.dict(os.environ, {"GL_CONFIG_DIR": str(self.tree.configs)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def plans(self):
        states = tree_books.branch_states(self.tree.run, BATCHES)
        return states, tree_books._all_branch_plans(self.tree.run, BATCHES, states, self.tree.configs)

    def test_families_and_lean_folders(self):
        self.assertEqual([tree_books.family_of(b["name"]) for b in BATCHES], ["incubator", "main", "main", "main"])
        # Every branch keeps its Lean export under `lean_export/` inside its own book directory.
        self.assertEqual(tree_books.lean_folder(BATCHES, "B"), "lean_export")
        self.assertEqual(tree_books.lean_folder(BATCHES, "C"), "lean_export")
        with self.assertRaisesRegex(AssertionError, "A is no tip"):
            tree_books.lean_folder(BATCHES, "A")

    def test_each_branch_book_has_contiguous_numbering_and_independent_sections(self):
        states, plans = self.plans()
        self.assertEqual([state["reason"] for state in states], ["", ""])
        plan_b, plan_c = plans[("B", "main")], plans[("C", "main")]
        self.assertEqual([(s["batch"], s["start"], s["count"]) for s in plan_b["sections"]],
                         [("A", 0, 3), ("B", 3, 1)])
        self.assertEqual([(s["batch"], s["start"], s["count"]) for s in plan_c["sections"]],
                         [("A", 0, 3), ("C", 3, 2)])
        self.assertEqual((plan_b["title"], plan_c["title"]), ("Branch B Book", "C"))
        self.assertEqual(plan_b["numbers"], (0, 1, 2, 3))
        self.assertEqual(plan_c["numbers"], (0, 1, 2, 3, 4))
        self.assertEqual(plan_c["rows"], ("A", "A", "A", "C", "C"))
        self.assertEqual(plan_c["sections"][1]["config"], "Cconfig")
        self.assertEqual(plan_b["sections"][0]["anchor"], "AnchorPeano")
        # Branch C shares B's processed incubator graph without duplicating processing.
        self.assertEqual([(s["batch"], s["count"]) for s in plans[("B", "incubator")]["sections"]],
                         [("IncubatorA", 2)])
        self.assertEqual(plans[("C", "incubator")]["proc_dir"], self.tree.run / "proof_graphs/B/incubator/processed_proof_graph")

    def test_shared_sections_may_differ_across_independent_branch_books(self):
        self.tree.view("C", rows={"A": ["(a1)", "(a3)", "(a2)"]})
        states, plans = self.plans()
        self.assertEqual(plans[("B", "main")]["total"], 4)
        self.assertEqual(plans[("C", "main")]["total"], 5)
        self.assertNotEqual(tree_books._section_rows(states[0], "main")[:3],
                            tree_books._section_rows(states[1], "main")[:3])

    def test_the_plan_reads_the_anchors_from_the_config_folder_it_is_given(self):
        other = self.tree.run / "other_configs"
        other.mkdir()
        (other / "ConfigA.json").write_text(json.dumps({"anchor_name": "AnchorGauss"}), encoding="utf-8")
        for name in ("B", "C"):
            (other / f"Config{name}.json").write_text(json.dumps({}), encoding="utf-8")
        states = tree_books.branch_states(self.tree.run, BATCHES)
        plan = tree_books.book_plan(self.tree.run, BATCHES, "C", "main", states, other)
        self.assertEqual([(s["batch"], s["anchor"]) for s in plan["sections"]], [("A", "AnchorGauss"), ("C", "")])
        with self.assertRaises(FileNotFoundError):
            tree_books.book_plan(self.tree.run, BATCHES, "C", "main", states, self.tree.run / "no_configs")

    def test_stale_branch_is_greyed_and_omitted_from_sibling_links(self):
        # A runs again: C is rebuilt on it, while B still records the earlier A.
        self.tree.record("A", ["IncubatorA"], "id-A2")
        self.tree.record("C", ["IncubatorA", "A"], "id-C2")
        self.tree.view("C", incubator=True)
        states, plans = self.plans()
        self.assertEqual([state["reason"] for state in states], ["B was built on an earlier A", ""])
        self.assertIsNone(plans[("B", "main")])
        self.assertEqual([(s["batch"], s["start"]) for s in plans[("C", "main")]["sections"]], [("A", 0), ("C", 3)])
        bar = tree_books.sibling_books_bar(BATCHES, "C", states, "main",
                                           run_tree.book_dir(self.tree.run, "C", "main"), self.tree.run, plans)
        self.assertIn("<a class='book-library-link' href='../index.html'>Library</a>", bar)
        self.assertIn("<span class='book-sibling stale' title='B was built on an earlier A'>Branch B Book</span>", bar)
        self.assertIn("<span class='book-sibling current' aria-current='page'>C</span>", bar)
        self.assertIn("href='incubator/index.html'", bar)
        inc_bar = tree_books.sibling_books_bar(BATCHES, "C", states, "incubator",
                                               run_tree.book_dir(self.tree.run, "C", "incubator"), self.tree.run, plans)
        self.assertIn("<a class='book-library-link' href='../../index.html'>Library</a>", inc_bar)
        figure = tree_books.tree_figure(BATCHES, "C", states, "main",
                                        run_tree.book_dir(self.tree.run, "C", "main"), self.tree.run, plans)
        self.assertIn("<g class='tree-node left-out' data-batch='B'><title>B: out of date: B was built on an earlier A; "
                      "run branch B</title>", figure)
        self.assertNotIn("#section-B", figure)
        self.assertIn("href='#section-C'", figure)
        self.assertIn("href='incubator/index.html#section-IncubatorA'", figure)
        self.assertIn("left out: B (B was built on an earlier A)", tree_books.books_line(states))

    def test_inter_book_links_connect_up_to_date_sibling_branches(self):
        states, plans = self.plans()
        out_b = run_tree.book_dir(self.tree.run, "B", "main")
        bar_b = tree_books.sibling_books_bar(BATCHES, "B", states, "main", out_b, self.tree.run, plans)
        self.assertIn("<span class='book-sibling current' aria-current='page'>Branch B Book</span>", bar_b)
        self.assertIn("href='../C/index.html'>C</a>", bar_b)
        figure_b = tree_books.tree_figure(BATCHES, "B", states, "main", out_b, self.tree.run, plans)
        self.assertIn("href='../C/index.html#section-C'", figure_b)
        self.assertIn("href='#section-A'", figure_b)
        self.assertIn("href='#section-B'", figure_b)

    def test_a_view_processed_from_other_records_keeps_its_branch_out(self):
        self.tree.record("B", ["IncubatorA", "A"], "id-B2")
        states, plans = self.plans()
        self.assertEqual(states[0]["reason"], "its proof graphs were not processed from its current batches")
        self.assertEqual(states[1]["reason"], "")
        self.assertIsNone(plans[("B", "main")])
        self.assertIsNotNone(plans[("C", "incubator")])
        self.assertEqual(tree_books.books_line(states),
                         "\n[books] The run's proof books show branch C; left out: B (its proof graphs were not "
                         "processed from its current batches)")

    def test_another_branch_may_hold_a_branchs_incubator_graph(self):
        self.assertTrue(tree_books.incubator_available(self.tree.run, BATCHES, "C"))
        self.assertFalse(tree_books.incubator_available(self.tree.run, BATCHES, "B"))

    def test_the_layout_and_the_headings(self):
        self.assertEqual(tree_books.tree_layout(BATCHES),
                         {"IncubatorA": (0.5, 0), "A": (0.5, 1), "B": (0, 2), "C": (1, 2)})
        heading = tree_books.section_heading({"batch": "C", "config": "Cconfig", "anchor": "AnchorPeano", "start": 4,
                                              "count": 2}, 3)
        self.assertIn("<span class='section-number'>3.</span>C", heading)
        self.assertIn("config Cconfig · AnchorPeano · chapters 4–5", heading)
        self.assertIn("chapter 7</span>", tree_books.section_heading(
            {"batch": "B", "config": "B", "anchor": "", "start": 7, "count": 1}, 1))
        self.assertIn("no chapters", tree_books.section_heading(
            {"batch": "B", "config": "B", "anchor": "", "start": 7, "count": 0}, 1))

    def test_writing_books_renders_each_branch_preserving_lean_and_incubator_folders(self):
        book_b = run_tree.book_dir(self.tree.run, "B", "main")
        book_c = run_tree.book_dir(self.tree.run, "C", "main")
        (book_b / "lean_export").mkdir(parents=True)
        (book_b / "lean_export" / "kernel_check.log").write_text("exit 0\n", encoding="utf-8")
        (book_c / "lean_export").mkdir(parents=True)
        (book_c / "lean_export" / "kernel_check.log").write_text("$ lake build\n", encoding="utf-8")
        (book_b / "incubator").mkdir(parents=True)
        (book_b / "incubator" / "kept.html").write_text("inc", encoding="utf-8")
        (book_b / "chapter9.html").write_text("old", encoding="utf-8")
        parts = []

        def render(config, proc_dir, out_dir, sibling_graphs, lean_kernel_check_running, part):
            parts.append((Path(out_dir), Path(proc_dir).parent.name, part, sibling_graphs, lean_kernel_check_running))
            return {"entries": {part.numbers[row]: [f"<li>{part.numbers[row]}.</li>"] for row in part.rows},
                    "definitions": {}, "popups": {}, "lean": []}

        with patch.object(tree_books.generate_full_proof_graph, "generate_proof_graph_pages", side_effect=render), \
                patch.object(tree_books.generate_full_proof_graph, "tree_used_by",
                             side_effect=lambda config, proc_dir, numbers: {numbers[0]: {numbers[-1]}}):
            summary = tree_books.write_books("config", self.tree.run, BATCHES, "main", running="C")
        self.assertEqual(summary["books"]["B"],
                         {"tip": "B", "title": "Branch B Book", "sections": [("A", 3), ("B", 1)], "chapters": 4})
        self.assertEqual(summary["books"]["C"],
                         {"tip": "C", "title": "C", "sections": [("A", 3), ("C", 2)], "chapters": 5})
        self.assertEqual(summary["chapters"], 9)
        self.assertEqual(summary["left_out"], {})
        self.assertEqual(sorted(p.name for p in book_b.iterdir()), ["incubator", "lean_export"])
        (out_b, src_b, part_b, sibs_b, run_b), (out_c, src_c, part_c, _sibs_c, run_c) = parts
        self.assertEqual((out_b, out_c, src_b, src_c, run_b, run_c), (book_b, book_c, "B", "C", False, True))
        self.assertIsInstance(part_b, BookPart)
        self.assertEqual((sorted(part_b.rows), sorted(part_c.rows)), ([0, 1, 2, 3], [0, 1, 2, 3, 4]))
        self.assertEqual((part_b.lean_folder, part_c.lean_folder), ("lean_export", "lean_export"))
        self.assertEqual(part_b.used_by, {0: {3}})
        self.assertEqual(part_b.index["title"], "Branch B Book")
        self.assertIn("href='../C/index.html'", part_b.index["siblings"])
        self.assertEqual([s["batch"] for s in part_c.index["sections"]], ["A", "C"])
        self.assertIn("book-tree-picture", part_c.index["figure"])
        self.assertEqual([(Path(s["proc_dir"]).parent.parent.name, s["numbers"]) for s in sibs_b], [("B", (0, 1))])
        library = run_tree.library_file(self.tree.run)
        self.assertTrue(library.is_file())
        self.assertTrue((run_tree.books_dir(self.tree.run) / "gl-logo.png").is_file())
        self.assertTrue((run_tree.books_dir(self.tree.run) / "favicon.png").is_file())
        library_html = library.read_text(encoding="utf-8")
        self.assertIn("<h1>Proof Library</h1>", library_html)
        self.assertIn("href='B/index.html'", library_html)
        self.assertIn("href='C/index.html'", library_html)
        self.assertIn("href='B/incubator/index.html'", library_html)
        self.assertEqual(library_html.count("Lean 4 verified"), 2)

    def test_write_library_lists_up_to_date_and_stale_branches(self):
        self.tree.record("A", ["IncubatorA"], "id-A2")
        self.tree.record("C", ["IncubatorA", "A"], "id-C2")
        self.tree.view("C", incubator=True)
        library = tree_books.write_library(self.tree.run, BATCHES)
        self.assertEqual(library, run_tree.library_file(self.tree.run))
        text = library.read_text(encoding="utf-8")
        self.assertIn("1 of 2 proof books available", text)
        self.assertIn("<article class='library-book stale' data-tip='B'>", text)
        self.assertIn("Out of date: B was built on an earlier A", text)
        self.assertIn("href='C/index.html#section-C'", text)
        self.assertIn("href='C/incubator/index.html#section-IncubatorA'", text)

    def test_lean_verified_checks_missing_failed_multi_exit_and_running_logs(self):
        book_dir = run_tree.book_dir(self.tree.run, "B", "main")
        lean_dir = book_dir / tree_books.LEAN_FOLDER
        log = lean_dir / "kernel_check.log"
        self.assertFalse(tree_books._lean_verified(book_dir))
        self.assertFalse(tree_books._lean_verified(book_dir, running=True))
        lean_dir.mkdir(parents=True)
        log.write_text("$ lake build\n", encoding="utf-8")
        self.assertFalse(tree_books._lean_verified(book_dir, running=False))
        self.assertTrue(tree_books._lean_verified(book_dir, running=True))
        log.write_text("$ lake build\nexit 0\n", encoding="utf-8")
        self.assertTrue(tree_books._lean_verified(book_dir))
        log.write_text("$ lake build\nexit 0\n$ lean\nexit 0\n", encoding="utf-8")
        self.assertTrue(tree_books._lean_verified(book_dir))
        log.write_text("$ lake build\nexit 0\n$ lean\nexit 1\n", encoding="utf-8")
        self.assertFalse(tree_books._lean_verified(book_dir))
        self.assertFalse(tree_books._lean_verified(book_dir, running=True))

    def test_chapter_span_and_include_library_flag(self):
        self.assertEqual(tree_books._chapter_span({"start": 0, "count": 0}), "no chapters")
        self.assertEqual(tree_books._chapter_span({"start": 5, "count": 1}), "chapter 5")
        self.assertEqual(tree_books._chapter_span({"start": 0, "count": 4}), "chapters 0–3")
        with patch.object(tree_books.generate_full_proof_graph, "generate_proof_graph_pages",
                          return_value={"entries": {}, "definitions": {}, "popups": {}, "lean": []}), \
                patch.object(tree_books.generate_full_proof_graph, "tree_used_by", return_value={}):
            summary = tree_books.write_books("config", self.tree.run, BATCHES, "incubator", include_library=False)
        self.assertEqual(summary["family"], "incubator")
        self.assertFalse(run_tree.library_file(self.tree.run).exists())

    def test_the_command_line_names_a_run(self):
        with self.assertRaisesRegex(AssertionError, "usage"):
            tree_books.main([])
        with self.assertRaisesRegex(AssertionError, "usage"):
            tree_books.main(["main", "--books"])
        with self.assertRaisesRegex(AssertionError, "no run no_such_run"):
            tree_books.main(["no_such_run"])


if __name__ == "__main__":
    unittest.main()
