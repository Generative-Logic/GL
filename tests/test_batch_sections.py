# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The batch of every processed theorem: the view's attribution, the path-order join and the sections file."""
import json
import tempfile
import unittest
from pathlib import Path

import process_proof_graphs as ppg
import run_tree


def raw_folder(folder: Path, rows, runs=None):
    """Write a raw folder: one single-chapter proof per theorem row and, with `runs`, the view's attribution."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "global_theorem_list.txt").write_text(
        "".join(f"{row}\tsingle chapter proof\t-1\n" for row in rows), encoding="utf-8")
    for index, row in enumerate(rows):
        (folder / f"{index}_single_chapter_proof.txt").write_text(f"{row}\tmain\ttask formulation\n", encoding="utf-8")
    if runs is not None:
        run_tree.write_raw_batches(folder, runs)
    return folder


def run(batch, position, rows):
    return {"batch": batch, "id": f"id-{batch}", "position": position, "rows": rows}


class AttributionLoadTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_one_folder_gives_every_row_its_batch(self):
        folder = raw_folder(self.root / "raw", ["(a)", "(b)", "(c)"], [run("A", 0, 2), run("B", 3, 1)])
        theorems, stacks, attribution = ppg._load_raw_graph([folder], required=True)
        self.assertEqual([row[0] for row in theorems], ["(a)", "(b)", "(c)"])
        self.assertEqual(attribution, {"batches": [("A", "id-A"), ("B", "id-B")], "rows": ["A", "A", "B"]})
        self.assertEqual(len(stacks), 3)

    def test_interleaved_folders_join_in_path_order(self):
        # A and C write the first folder, B the second: the batches' rows follow the path A, B, C.
        first = raw_folder(self.root / "first", ["(a)", "(c)"], [run("A", 0, 1), run("C", 2, 1)])
        second = raw_folder(self.root / "second", ["(b)"], [run("B", 1, 1)])
        theorems, stacks, attribution = ppg._load_raw_graph([first, second], required=True)
        self.assertEqual([row[0] for row in theorems], ["(a)", "(b)", "(c)"])
        self.assertEqual(attribution["rows"], ["A", "B", "C"])
        self.assertEqual([batch for batch, _ in attribution["batches"]], ["A", "B", "C"])
        self.assertEqual(stacks["1_single_chapter_proof.txt"], [["(b)", "main", "task formulation"]])
        self.assertEqual(stacks["2_single_chapter_proof.txt"], [["(c)", "main", "task formulation"]])

    def test_a_run_folder_needs_a_complete_attribution(self):
        bare = raw_folder(self.root / "bare", ["(a)"])
        self.assertIsNone(ppg._load_raw_graph([bare], required=False)[2])
        with self.assertRaisesRegex(AssertionError, run_tree.RAW_BATCHES):
            ppg._load_raw_graph([bare], required=True)
        attributed = raw_folder(self.root / "attributed", ["(b)"], [run("B", 1, 1)])
        with self.assertRaisesRegex(AssertionError, "others none"):
            ppg._load_raw_graph([bare, attributed], required=False)
        # A list that grew after the view wrote the attribution no longer matches it.
        with open(attributed / "global_theorem_list.txt", "a", encoding="utf-8") as output:
            output.write("(c)\tsingle chapter proof\t-1\n")
        with self.assertRaisesRegex(AssertionError, "added 1 rows, its list holds 2"):
            ppg._load_raw_graph([attributed], required=True)


class SectionsTest(unittest.TestCase):
    def test_sections_are_the_batches_runs_in_path_order_empty_ones_included(self):
        attribution = {"batches": [("A", "a"), ("B", "b"), ("C", "c")], "rows": ["A", "A", "C"]}
        self.assertEqual(ppg.batch_sections(attribution),
                         [{"batch": "A", "id": "a", "first": 0, "count": 2},
                          {"batch": "B", "id": "b", "first": 2, "count": 0},
                          {"batch": "C", "id": "c", "first": 2, "count": 1}])

    def test_rows_out_of_their_batch_run_assert(self):
        for rows in (["A", "C", "A"], ["C", "A"], ["A", "D"]):
            with self.subTest(rows=rows), self.assertRaisesRegex(AssertionError, "one run per batch"):
                ppg.batch_sections({"batches": [("A", "a"), ("C", "c")], "rows": rows})

    def test_the_sections_file_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertIsNone(ppg.read_batch_sections(folder))
            path = ppg.write_batch_sections(folder, {"batches": [("A", "a")], "rows": ["A"]})
            self.assertEqual(path.name, ppg.BATCH_SECTIONS)
            self.assertEqual(ppg.read_batch_sections(folder), [{"batch": "A", "id": "a", "first": 0, "count": 1}])
            path.write_text(json.dumps({"schema": 9, "sections": []}), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "schema 9"):
                ppg.read_batch_sections(folder)


if __name__ == "__main__":
    unittest.main()
