# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The citation spelling of theorem-anchor implications in processed chapters."""

import re
import tempfile
import unittest
from pathlib import Path

import process_proof_graphs as ppg
from configuration_reader import configuration_reader

ROOT = Path(__file__).resolve().parent.parent
CONFIG = configuration_reader(ROOT / "files" / "runs" / "main" / "configs" / "ConfigVisu.json")
PEANO = "(AnchorPeano[1,2,3,4,5,6])"
# The Peano lemma (a + b = 0) => (0 = b) and its instance at a = 0, which keeps
# one bound variable.
LEMMA = f"(>[1,2,3,4,5,6]{PEANO}(>[7,8](in3[7,8,2,4])(=[2,8])))"
COPY = f"(>[1,2,3,4,5,6]{PEANO}(>[8](in3[2,8,2,4])(=[2,8])))"
PROCESSING_NAME = re.compile(r"(?<=[\[,])[vV]\d+(?=[\],])")


def prepare(theorem, rows):
    """Process a one-chapter raw graph; return the theorem rows and the chapter."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        raw = root / "raw_proof_graph"
        raw.mkdir()
        (root / "theorems").mkdir()
        (raw / "global_theorem_list.txt").write_text(f"{theorem}\tsingle chapter proof\t-1\n", encoding="utf-8")
        (raw / "0_single_chapter_proof.txt").write_text(
            "".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
        theorems, stacks, _, _, _ = ppg._prepare_processed_graph(
            CONFIG, raw, root / "processed_proof_graph", root / "theorems")
    return theorems, stacks["0_single_chapter_proof.txt"]


class MultipliedCopySpellingTests(unittest.TestCase):
    def test_a_multiplied_copy_is_spelled_as_its_citations(self):
        # The chapter's free variable and the copy's bound variable both take
        # the first processing number; the copy is an instance of the cited
        # lemma, so its row spells it as the row that cites it.
        theorem = f"(>[1,2,3,4,5,6]{PEANO}!(strictOrder[1,4,2,2]))"
        _, chapter = prepare(theorem, [
            ["!(strictOrder[1,4,2,2])", "main", "contradiction", "(=[2,force_lev_1_0])", "main",
             "!(=[2,force_lev_1_0])", "main", "(strictOrder[1,4,2,2])", "main"],
            ["(=[2,force_lev_1_0])", "main", "implication", COPY, "main", PEANO, "main",
             "(in3[2,force_lev_1_0,2,4])", "main"],
            [COPY, "main", "multiplied from", LEMMA, "main"],
        ])
        cited, produced, source = chapter[1][3], chapter[2][0], chapter[2][3]
        self.assertEqual(produced, cited)
        self.assertEqual(produced, "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[w1](in3[i0,w1,i0,+])(=[i0,w1])))")
        self.assertEqual(source, "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[w1,w2](in3[w1,w2,i0,+])(=[i0,w2])))")
        self.assertIn("v1", chapter[1][0])

    def test_the_goal_row_keeps_the_theorem_spelling(self):
        # A chapter whose goal row is itself a multiplied copy states its own
        # theorem: that row keeps the theorem list's spelling.
        theorems, chapter = prepare(COPY, [[COPY, "main", "multiplied from", LEMMA, "main"]])
        self.assertEqual(chapter[0][0], theorems[0][0])
        self.assertTrue(PROCESSING_NAME.search(chapter[0][0]))
        self.assertNotRegex(chapter[0][3], PROCESSING_NAME)


if __name__ == "__main__":
    unittest.main()
