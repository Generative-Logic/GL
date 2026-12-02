# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The run's two books from its branches' views: sections, one numbering, the up-to-date rule, the tree picture."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tree_books
from generate_full_proof_graph import BookPart

# The tree: IncubatorA, then A; A forks into the tips B and C.
BATCHES = [{"name": "IncubatorA", "config": "IncubatorA"}, {"name": "A", "config": "A", "parent": "IncubatorA"},
           {"name": "B", "config": "B", "parent": "A"}, {"name": "C", "config": "Cconfig", "parent": "A"}]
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
        return states, {family: tree_books.book_plan(self.tree.run, BATCHES, family, states, self.tree.configs)
                        for family in tree_books.FAMILIES}

    def test_families_and_lean_folders(self):
        self.assertEqual([tree_books.family_of(b["name"]) for b in BATCHES], ["incubator", "main", "main", "main"])
        self.assertEqual(tree_books.lean_folder(BATCHES, "B"), "lean_export")
        self.assertEqual(tree_books.lean_folder(BATCHES, "C"), "lean_export_C")
        with self.assertRaisesRegex(AssertionError, "A is no tip"):
            tree_books.lean_folder(BATCHES, "A")

    def test_one_numbering_across_the_tree_with_each_section_rendered_once(self):
        states, plans = self.plans()
        self.assertEqual([state["reason"] for state in states], ["", ""])
        main = plans["main"]
        self.assertEqual([(s["batch"], s["source"], s["start"], s["count"]) for s in main["sections"]],
                         [("A", "B", 0, 3), ("B", "B", 3, 1), ("C", "C", 4, 2)])
        self.assertEqual(main["total"], 6)
        # Each branch's graph maps its rows by (batch, position in the batch's section).
        self.assertEqual(main["numbers"], {"B": [0, 1, 2, 3], "C": [0, 1, 2, 4, 5]})
        self.assertEqual(main["rows"]["C"], ["A", "A", "A", "C", "C"])
        self.assertEqual(main["sections"][2]["config"], "Cconfig")
        self.assertEqual(main["sections"][0]["anchor"], "AnchorPeano")
        incubator = plans["incubator"]
        self.assertEqual([(s["batch"], s["source"]) for s in incubator["sections"]], [("IncubatorA", "B")])
        self.assertEqual(list(incubator["graphs"]), ["B"])
        self.assertEqual(main["left_out"], {})

    def test_the_plan_reads_the_anchors_from_the_config_folder_it_is_given(self):
        # The GUI serves every run from one process, whose GL_CONFIG_DIR names no run's configs.
        other = self.tree.run / "other_configs"
        other.mkdir()
        (other / "ConfigA.json").write_text(json.dumps({"anchor_name": "AnchorGauss"}), encoding="utf-8")
        for name in ("B", "C"):
            (other / f"Config{name}.json").write_text(json.dumps({}), encoding="utf-8")
        states = tree_books.branch_states(self.tree.run, BATCHES)
        plan = tree_books.book_plan(self.tree.run, BATCHES, "main", states, other)
        self.assertEqual([(s["batch"], s["anchor"]) for s in plan["sections"]], [("A", "AnchorGauss"), ("B", ""), ("C", "")])
        self.assertEqual(plan["numbers"], self.plans()[1]["main"]["numbers"])
        with self.assertRaises(FileNotFoundError):
            tree_books.book_plan(self.tree.run, BATCHES, "main", states, self.tree.run / "no_configs")

    def test_a_shared_section_must_be_identical_in_every_branch(self):
        self.tree.view("C", rows={"A": ["(a1)", "(a3)", "(a2)"]})
        states = tree_books.branch_states(self.tree.run, BATCHES)
        with self.assertRaisesRegex(AssertionError, "the section A differs between the graphs of branches B and C"):
            tree_books.book_plan(self.tree.run, BATCHES, "main", states, self.tree.configs)

    def test_a_branch_built_on_an_earlier_precursor_is_left_out_and_greyed(self):
        # A runs again with other outputs: C is rebuilt on it, B still names the earlier A.
        self.tree.record("A", ["IncubatorA"], "id-A2")
        self.tree.record("C", ["IncubatorA", "A"], "id-C2")
        self.tree.view("C", incubator=True)
        states, plans = self.plans()
        self.assertEqual([state["reason"] for state in states], ["B was built on an earlier A", ""])
        main = plans["main"]
        self.assertEqual([(s["batch"], s["source"], s["start"]) for s in main["sections"]], [("A", "C", 0), ("C", "C", 3)])
        self.assertEqual(main["left_out"], {"B": "out of date: B was built on an earlier A; run branch B"})
        self.assertEqual(plans["incubator"]["sections"][0]["source"], "C")
        figure = tree_books.tree_figure(BATCHES, plans, "main", self.tree.run / "full_proof_graph",
                                        self.tree.run / "incubator/full_proof_graph")
        self.assertIn("<g class='tree-node left-out' data-batch='B'><title>B: out of date: B was built on an earlier A; "
                      "run branch B</title>", figure)
        self.assertNotIn("#section-B", figure)
        self.assertIn("href='#section-C'", figure)
        self.assertIn("href='../incubator/full_proof_graph/index.html#section-IncubatorA'", figure)
        self.assertIn("left out: B (B was built on an earlier A)", tree_books.books_line(states))

    def test_a_view_processed_from_other_records_keeps_its_branch_out(self):
        self.tree.record("B", ["IncubatorA", "A"], "id-B2")
        states, plans = self.plans()
        self.assertEqual(states[0]["reason"], "its proof graphs were not processed from its current batches")
        self.assertEqual(states[1]["reason"], "")
        # No current view holds the incubator graph now: its batch is left out with the reason.
        self.assertIn("IncubatorA", plans["incubator"]["left_out"])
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

    def test_writing_a_book_renders_each_section_once_and_the_index_last(self):
        book = self.tree.run / "full_proof_graph"
        for kept in ("lean_export", "lean_export_C", "lean_export_Gone"):
            (book / kept).mkdir(parents=True)
        (book / "lean_export" / "kernel_check.log").write_text("exit 0\n", encoding="utf-8")
        (book / "chapter9.html").write_text("old", encoding="utf-8")
        parts = []

        def render(config, proc_dir, out_dir, sibling_graphs, lean_kernel_check_running, part):
            parts.append((Path(proc_dir).parent.name, part, sibling_graphs, lean_kernel_check_running))
            return {"entries": {part.numbers[row]: [f"<li>{part.numbers[row]}.</li>"] for row in part.rows},
                    "definitions": {}, "popups": {}, "lean": []}

        with patch.object(tree_books.generate_full_proof_graph, "generate_proof_graph_pages", side_effect=render), \
                patch.object(tree_books.generate_full_proof_graph, "tree_used_by",
                             side_effect=lambda config, proc_dir, numbers: {numbers[0]: {numbers[-1]}}):
            summary = tree_books.write_book("config", self.tree.run, BATCHES, "main", running="C")
        self.assertEqual(summary, {"sections": [("A", 3), ("B", 1), ("C", 2)], "chapters": 6, "left_out": {}})
        self.assertEqual(sorted(p.name for p in book.iterdir()), ["lean_export", "lean_export_C"])
        (b, part_b, siblings, running_b), (c, part_c, _, running_c) = parts
        self.assertEqual((b, c, running_b, running_c), ("B", "C", False, True))
        self.assertIsInstance(part_b, BookPart)
        self.assertEqual((sorted(part_b.rows), sorted(part_c.rows)), ([0, 1, 2, 3], [3, 4]))
        self.assertEqual((part_b.lean_folder, part_c.lean_folder), ("lean_export", None))
        self.assertEqual(part_b.used_by, {0: {3, 5}})
        self.assertIsNone(part_b.index)
        self.assertEqual([s["batch"] for s in part_c.index["sections"]], ["A", "B", "C"])
        self.assertEqual(sorted(part_c.index["entries"]), [0, 1, 2, 3])
        self.assertIn("book-tree-picture", part_c.index["figure"])
        self.assertEqual([(Path(s["proc_dir"]).parent.parent.name, s["numbers"]) for s in siblings], [("B", [0, 1])])

    def test_the_command_line_names_a_run(self):
        with self.assertRaisesRegex(AssertionError, "usage"):
            tree_books.main([])
        with self.assertRaisesRegex(AssertionError, "usage"):
            tree_books.main(["main", "--books"])
        with self.assertRaisesRegex(AssertionError, "no run no_such_run"):
            tree_books.main(["no_such_run"])


if __name__ == "__main__":
    unittest.main()
