# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The verifier finds a processed graph's configs and compiler registries in its run's folder.

A run keeps its configs in files/runs/<run>/configs; the view of its path,
files/runs/<run>/proof_graphs/<tip>/, holds its processed graphs and the
compiler registries they were compiled with (run_tree.replay).
"""

import os
import tempfile
import unittest
from pathlib import Path

import verifier


class RunFolderOfTest(unittest.TestCase):
    def test_the_nearest_folder_holding_the_name(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "runs" / "demo"
            view = run / "proof_graphs" / "FTA2"
            for folder in ("configs", "Peano/GL_binaries", "proof_graphs/FTA2/GL_binaries",
                           "proof_graphs/FTA2/processed_proof_graph",
                           "proof_graphs/FTA2/incubator/processed_proof_graph"):
                (run / folder).mkdir(parents=True)
            for graph in (view / "processed_proof_graph", view / "incubator" / "processed_proof_graph"):
                with self.subTest(graph=graph):
                    self.assertEqual(verifier._run_folder_of(str(graph), "configs", "x"), str(run / "configs"))
                    self.assertEqual(verifier._run_folder_of(str(graph), "GL_binaries", "x"),
                                     str(view / "GL_binaries"))

    def test_a_graph_outside_every_run_folder_uses_the_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            graph = Path(directory) / "fixture" / "processed_proof_graph"
            graph.mkdir(parents=True)
            self.assertEqual(verifier._run_folder_of(str(graph), "no_run_folder_holds_this_name", "fallback"), "fallback")

    def test_the_default_graphs_are_the_main_graphs_of_run_mains_branches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(verifier._main_run_branch_graphs(str(root)), [])
            views = root / "files" / "runs" / "main" / "proof_graphs"
            for tip in ("HWD1", "ENT1"):
                (views / tip / "processed_proof_graph").mkdir(parents=True)
            (views / "Gauss").mkdir()   # a view without a processed graph is no default graph
            self.assertEqual(verifier._main_run_branch_graphs(str(root)),
                             [os.path.join(str(views), tip, "processed_proof_graph") for tip in ("ENT1", "HWD1")])


if __name__ == "__main__":
    unittest.main()
