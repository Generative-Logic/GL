# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Direct tests of main.py's native unit-test gate."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "python"))

import main


class UnitTestGateTests(unittest.TestCase):
    """The gate runs the whole native harness."""

    def _gate_command(self, returncode: int = 0) -> list[str]:
        calls: list[list[str]] = []

        def fake_run(command, check):
            calls.append(list(command))
            return SimpleNamespace(returncode=returncode)

        with mock.patch.object(main.os.path, "exists", return_value=True), \
                mock.patch.object(main.subprocess, "run", side_effect=fake_run):
            main._run_unit_test_gate()
        self.assertEqual(len(calls), 1)
        return calls[0]

    def test_the_gate_runs_plain_unit_tests(self) -> None:
        command = self._gate_command()
        self.assertEqual(command[1:], ["--unit-tests"])

    def test_failing_gate_exits_with_the_harness_code(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            self._gate_command(returncode=3)
        self.assertEqual(raised.exception.code, 3)


class PeakModeConfigurationTests(unittest.TestCase):
    """Normal runs need no collector; capture inherits an explicit interpreter."""

    def test_unset_mode_leaves_collector_unset(self) -> None:
        with mock.patch.dict(main.os.environ, {}, clear=True):
            main._configure_peak_snapshot()
            self.assertNotIn("GL_PEAK_PYTHON", main.os.environ)

    def test_scan_leaves_collector_unset(self) -> None:
        with mock.patch.dict(main.os.environ, {"GL_PEAK_MODE": "scan"}, clear=True):
            main._configure_peak_snapshot()
            self.assertNotIn("GL_PEAK_PYTHON", main.os.environ)

    def test_capture_uses_pipeline_interpreter(self) -> None:
        with mock.patch.dict(main.os.environ, {"GL_PEAK_MODE": "capture"}, clear=True):
            main._configure_peak_snapshot()
            self.assertEqual(main.os.environ["GL_PEAK_PYTHON"], sys.executable)

    def test_capture_preserves_explicit_interpreter(self) -> None:
        with mock.patch.dict(main.os.environ, {"GL_PEAK_MODE": "capture", "GL_PEAK_PYTHON": "custom-python"}, clear=True):
            main._configure_peak_snapshot()
            self.assertEqual(main.os.environ["GL_PEAK_PYTHON"], "custom-python")

    def test_invalid_mode_asserts(self) -> None:
        with mock.patch.dict(main.os.environ, {"GL_PEAK_MODE": "both"}, clear=True):
            with self.assertRaises(AssertionError):
                main._configure_peak_snapshot()

    def test_empty_explicit_interpreter_asserts(self) -> None:
        with mock.patch.dict(main.os.environ, {"GL_PEAK_MODE": "capture", "GL_PEAK_PYTHON": ""}, clear=True):
            with self.assertRaises(AssertionError):
                main._configure_peak_snapshot()


if __name__ == "__main__":
    unittest.main()
