# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Direct orchestration regression tests for the accelerated frame."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "python"))

import run_modes


class FrameTest(unittest.TestCase):
    def test_a_batch_runs_its_stages_in_order_without_a_fixed_wait(self):
        calls: list[str] = []
        config = SimpleNamespace(parameters=SimpleNamespace(simple_facts_parameters=[], commutative_operators=[],
                                                            equivalence_round=False),
                                 raw_proof_graph_folder="raw_proof_graph", theorems_folder=None,
                                 generate_conjectures=True, external_conjectures_file="")

        def reject_sleep(_seconds: float) -> None:
            raise AssertionError("_run_batch must not insert a fixed filesystem wait")

        def native(_tag):
            calls.append("native")
            (Path(root) / "GL_binaries" / "GL_binary_Peano.json").write_text("{}\n", encoding="utf-8")

        with tempfile.TemporaryDirectory() as root, \
                patch.dict(os.environ, {"GL_OUTPUT_DIR": root}), \
                patch.object(run_modes, "configuration_reader", return_value=config), \
                patch.object(run_modes, "_find_gl_quick_exe", return_value=run_modes.PROJECT_ROOT / "fake_gl_quick"), \
                patch.object(run_modes.subprocess, "run", side_effect=lambda *_a, **_k: calls.append("conjecturer")), \
                patch.object(run_modes, "_seed_per_batch_binary", side_effect=lambda _tag: calls.append("seed")), \
                patch.object(run_modes, "run_gl_quick", side_effect=native), \
                patch.object(run_modes, "_merge_into_shared", side_effect=lambda _tag: calls.append("merge")), \
                patch.object(run_modes, "_keep_batch_lists", side_effect=lambda _tag, _folder: calls.append("keep")), \
                patch.object(run_modes.compilation_state, "migrate_batch",
                             side_effect=lambda *_a, **_k: calls.append("migration")), \
                patch.object(time, "sleep", side_effect=reject_sleep), \
                contextlib.redirect_stdout(io.StringIO()):
            (Path(root) / "GL_binaries").mkdir()
            run_modes._run_batch("Peano", [], add_cross_anchor=False)
        self.assertEqual(calls, ["conjecturer", "seed", "native", "keep", "migration", "merge"])


if __name__ == "__main__":
    unittest.main()
