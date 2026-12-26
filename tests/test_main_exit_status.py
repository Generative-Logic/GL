# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A run whose verifier reports failures ends in a failed process status."""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "python"))

import main  # noqa: E402
import run_modes  # noqa: E402


class VerifierExitStatusTests(unittest.TestCase):
    def test_failures_exit_with_status_one(self):
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as ctx:
            main._exit_on_verifier_failures(3)
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("3 failure(s)", err.getvalue())

    def test_an_airtight_run_returns(self):
        self.assertIsNone(main._exit_on_verifier_failures(0))

    def test_a_negative_count_asserts(self):
        with self.assertRaises(AssertionError):
            main._exit_on_verifier_failures(-1)

    def test_full_run_returns_main_and_incubator_failures(self):
        """The finalization's combined failure count (main plus incubator)
        is the full run's result; expensive stages are not run."""
        with mock.patch.object(run_modes, "RUN_INCUBATOR", False), \
                mock.patch.object(run_modes, "RUN_MAIN_PATH", False), \
                mock.patch.object(run_modes, "CLEAN_RUN", False), \
                mock.patch.object(run_modes, "batch_tracks_history", return_value=True), \
                mock.patch.object(run_modes, "convert_incubator_theorems"), \
                mock.patch.object(run_modes.run_tree, "replay"), \
                mock.patch.object(run_modes, "_finish_full_graphs", return_value=(10, 2)) as finish, \
                mock.patch.object(run_modes, "verify_run_hardware", return_value=0) as hw_check, \
                redirect_stdout(io.StringIO()):
            # Run main's tree has three branches; each finished branch adds its failures.
            self.assertEqual(run_modes.full_run(), 6)
        self.assertEqual(finish.call_count, 3)
        self.assertEqual(hw_check.call_count, 1)
        with mock.patch.object(run_modes, "RUN_INCUBATOR", False), \
                mock.patch.object(run_modes, "RUN_MAIN_PATH", False), \
                mock.patch.object(run_modes, "CLEAN_RUN", False), \
                mock.patch.object(run_modes, "batch_tracks_history", return_value=True), \
                mock.patch.object(run_modes, "convert_incubator_theorems"), \
                mock.patch.object(run_modes.run_tree, "replay"), \
                mock.patch.object(run_modes, "_finish_full_graphs", return_value=(10, 0)), \
                mock.patch.object(run_modes, "verify_run_hardware", return_value=0), \
                redirect_stdout(io.StringIO()) as out:
            self.assertEqual(run_modes.full_run(), 0)
        self.assertIn("airtight", out.getvalue())

    def test_full_run_adds_hardware_roundtrip_failures_on_full_tree_only(self):
        with mock.patch.object(run_modes, "RUN_INCUBATOR", False), \
                mock.patch.object(run_modes, "RUN_MAIN_PATH", False), \
                mock.patch.object(run_modes, "CLEAN_RUN", False), \
                mock.patch.object(run_modes, "batch_tracks_history", return_value=True), \
                mock.patch.object(run_modes, "convert_incubator_theorems"), \
                mock.patch.object(run_modes.run_tree, "replay"), \
                mock.patch.object(run_modes, "_finish_full_graphs", return_value=(10, 0)), \
                mock.patch.object(run_modes, "verify_run_hardware", return_value=2) as hw_check, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(run_modes.full_run(), 2)
        self.assertEqual(hw_check.call_count, 1)
        tip = run_modes.run_tree.tips(run_modes.default_batches())[0]
        with mock.patch.object(run_modes, "RUN_INCUBATOR", False), \
                mock.patch.object(run_modes, "RUN_MAIN_PATH", False), \
                mock.patch.object(run_modes, "CLEAN_RUN", False), \
                mock.patch.object(run_modes, "batch_tracks_history", return_value=True), \
                mock.patch.object(run_modes, "convert_incubator_theorems"), \
                mock.patch.object(run_modes.run_tree, "replay"), \
                mock.patch.object(run_modes, "_finish_full_graphs", return_value=(10, 0)), \
                mock.patch.object(run_modes, "verify_run_hardware", return_value=2) as hw_check, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(run_modes.full_run(branch=tip), 0)
        self.assertEqual(hw_check.call_count, 0)


if __name__ == "__main__":
    unittest.main()
