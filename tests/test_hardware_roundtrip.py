# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Unit tests for full-tree hardware compilation and reverse-compilation verification (`python/hardware_roundtrip.py`)."""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
for entry in (str(REPO_ROOT), str(REPO_ROOT / "python")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import hardware_roundtrip as hr  # noqa: E402
from configurator import hardware as hardware_view  # noqa: E402
from configurator import report as run_report_module  # noqa: E402
from tests.hardware_folder import make_hardware_folder  # noqa: E402

DEFINITIONS = REPO_ROOT / "files" / "definitions"
EXECUTABLE = REPO_ROOT / "GL_Quick_VS" / "GL_Quick" / "gl_quick.exe"
SUITE = Path(os.environ.get("GL_OSS_CAD_SUITE", Path.home() / "tools" / "oss-cad-suite"))


class HardwareRoundTripUnitTest(unittest.TestCase):
    """Direct tests of `locate_suite`, `_compile_one_candidate`, `discover_circuits`, `verify_folder_hardware`, `verify_run_hardware`, and `main`."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="gl_hw_rt_test_"))
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_locate_suite_uses_find_suite_conventional_fallback_and_asserts_when_missing(self) -> None:
        fake = self.root / "suite"
        (fake / "bin").mkdir(parents=True)
        for prog in hardware_view.SUITE_PROGRAMS:
            hardware_view.suite_program(fake, prog).write_bytes(b"")
        with patch.object(hardware_view, "find_suite", return_value=(fake, "setting")):
            self.assertEqual(hr.locate_suite(), fake)
        broken = self.root / "broken_suite"
        broken.mkdir()
        with patch.object(hardware_view, "find_suite", return_value=(broken, "environment")):
            with self.assertRaisesRegex(AssertionError, "OSS CAD Suite is required"):
                hr.locate_suite()
        with patch.object(hardware_view, "find_suite", return_value=(None, None)), \
                patch.object(Path, "home", return_value=self.root):
            with self.assertRaisesRegex(AssertionError, "OSS CAD Suite is required"):
                hr.locate_suite()
        conv = self.root / "tools" / "oss-cad-suite"
        (conv / "bin").mkdir(parents=True)
        with patch.object(hardware_view, "find_suite", return_value=(None, None)), \
                patch.object(Path, "home", return_value=self.root):
            with self.assertRaisesRegex(AssertionError, "has no "):
                hr.locate_suite()
        for prog in hardware_view.SUITE_PROGRAMS:
            hardware_view.suite_program(conv, prog).write_bytes(b"")
        with patch.object(hardware_view, "find_suite", return_value=(None, None)), \
                patch.object(Path, "home", return_value=self.root):
            self.assertEqual(hr.locate_suite(), conv)

    def test_a_run_without_a_suite_prints_one_notice_and_does_not_fail(self) -> None:
        folder = self.root / "mpls"
        folder.mkdir()
        run_dir = self.root / "runs" / "demo"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({"mpl_folder": str(folder)}), encoding="utf-8")
        work = self.root / "work"
        work.mkdir()
        (work / "summary.json").write_text("{}", encoding="utf-8")   # an earlier run's results
        no_tool = AssertionError("without a suite no circuit is compiled")
        with patch.object(hardware_view, "find_suite", return_value=(None, None)), \
                patch.object(Path, "home", return_value=self.root), \
                patch.object(hr, "verify_folder_hardware", side_effect=no_tool), \
                redirect_stdout(io.StringIO()) as out:
            self.assertIsNone(hr.installed_suite())
            self.assertEqual(hr.verify_run_hardware(run_dir, work_dir=work), 0)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith(hr.NOT_RUN), lines[0])
        self.assertIn(hardware_view.SUITE_DOWNLOAD, lines[0])
        self.assertFalse(work.exists())
        self.assertEqual(run_report_module.run_report(lines[0] + "\n", "", ["A"], "demo")["hardware"], "not run")

    def test_a_yosys_of_its_own_on_the_path_is_no_suite(self) -> None:
        """A package manager's Yosys comes without the suite's other programs; it does not fail a run."""
        prefix = self.root / "usr"
        yosys = hardware_view.suite_program(prefix, "yosys")
        yosys.parent.mkdir(parents=True)
        yosys.write_bytes(b"")
        run_dir = self.root / "runs" / "demo"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({"mpl_folder": str(self.root)}), encoding="utf-8")
        with patch.object(hardware_view, "find_suite", return_value=(prefix, "path")), \
                patch.object(Path, "home", return_value=self.root), redirect_stdout(io.StringIO()) as out:
            self.assertIsNone(hr.installed_suite())
            self.assertEqual(hr.verify_run_hardware(run_dir, work_dir=self.root / "work"), 0)
        self.assertEqual(len(out.getvalue().splitlines()), 1)
        self.assertIn(f"The OSS CAD Suite folder {prefix} (found on the PATH) has no ", out.getvalue())
        for program in hardware_view.SUITE_PROGRAMS:
            hardware_view.suite_program(prefix, program).write_bytes(b"")
        with patch.object(hardware_view, "find_suite", return_value=(prefix, "path")), \
                patch.object(Path, "home", return_value=self.root):
            self.assertEqual(hr.installed_suite(), prefix)

    def test_a_run_with_a_broken_suite_asserts(self) -> None:
        run_dir = self.root / "runs" / "demo"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({"mpl_folder": str(self.root)}), encoding="utf-8")
        broken = self.root / "broken_suite"
        broken.mkdir()
        with patch.object(hardware_view, "find_suite", return_value=(broken, "environment")):
            with self.assertRaisesRegex(AssertionError, "OSS CAD Suite is required"):
                hr.verify_run_hardware(run_dir, work_dir=self.root / "work")

    def test_zero_circuit_folder_passes_without_requiring_oss_cad_suite_and_missing_interfaces_asserts(self) -> None:
        missing_folder = self.root / "missing_interfaces"
        missing_folder.mkdir()
        with self.assertRaisesRegex(AssertionError, "interfaces.json"):
            hr.discover_circuits(missing_folder, EXECUTABLE, self.root / "disc_missing")

        empty_folder = self.root / "empty_mpls"
        empty_folder.mkdir()
        (empty_folder / "interfaces.json").write_text(
            json.dumps({"format": "gl-interfaces-1", "interfaces": []}), encoding="utf-8"
        )
        work = self.root / "work_empty"
        with patch.object(hr, "locate_suite", side_effect=AssertionError("suite must not be required for 0 circuits")), \
                redirect_stdout(io.StringIO()) as out:
            summary = hr.verify_folder_hardware(empty_folder, work, executable=EXECUTABLE)
        self.assertEqual((summary["compiled_count"], summary["passed_count"], summary["failed_count"]), (0, 0, 0))
        self.assertIn("0 circuits compiled", out.getvalue())
        self.assertTrue((work / "summary.json").is_file())

    def test_scratch_hardware_folder_discovers_and_verifies_all_circuits_and_detects_failure(self) -> None:
        folder = make_hardware_folder(self.root / "mpls")
        designs = self.root / "designs"
        name, sv_path, line = hr._compile_one_candidate(folder, "xorGate", EXECUTABLE, designs)
        self.assertEqual(name, "xorGate")
        self.assertIsNotNone(sv_path)
        self.assertTrue(line.startswith("[compile-hardware] xorGate:"))
        ref_name, ref_sv, ref_line = hr._compile_one_candidate(folder, "adderEq", EXECUTABLE, designs)
        self.assertEqual((ref_name, ref_sv), ("adderEq", None))
        self.assertTrue(ref_line.startswith("[compile-hardware] error adderEq:"))

        compiled = hr.discover_circuits(folder, EXECUTABLE, self.root / "disc")
        self.assertEqual([n for n, _p in compiled], ["xorGate", "andGate", "orGate", "fullAdder"])

        work = self.root / "verify_ok"
        with redirect_stdout(io.StringIO()) as out:
            summary = hr.verify_folder_hardware(folder, work, executable=EXECUTABLE, suite=SUITE, max_workers=4)
        self.assertEqual((summary["compiled_count"], summary["passed_count"], summary["failed_count"]), (4, 4, 0))
        self.assertIn("4/4 circuits compiled and reverse-compiled with exact identity", out.getvalue())
        self.assertEqual(run_report_module.run_report(out.getvalue(), "", ["A"], "demo")["hardware"],
                         {"passed": 4, "circuits": 4})

        # Failing reverse compilation returns non-zero failure count and reports the failing circuit.
        real_round_trip = hr.reverse_compiler.round_trip

        def failing_rt(report):
            if report["top"] == "fullAdder":
                return False, ["fullAdder: is NOT GL's fullAdder: synthetic mismatch"]
            return real_round_trip(report)

        with patch.object(hr.reverse_compiler, "round_trip", side_effect=failing_rt), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            fail_summary = hr.verify_folder_hardware(folder, self.root / "verify_fail", executable=EXECUTABLE, suite=SUITE)
        self.assertEqual((fail_summary["compiled_count"], fail_summary["passed_count"], fail_summary["failed_count"]), (4, 3, 1))
        self.assertIn("FAIL fullAdder:", out.getvalue())
        self.assertIn("FAIL fullAdder:", err.getvalue())

        # verify_run_hardware resolves mpl_folder from run.json and asserts when run.json is missing.
        run_dir = self.root / "runs" / "demo"
        run_dir.mkdir(parents=True)
        with self.assertRaisesRegex(AssertionError, "run.json"):
            hr.verify_run_hardware(run_dir)
        (run_dir / "run.json").write_text(json.dumps({"mpl_folder": str(folder)}), encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(hr.verify_run_hardware(run_dir, work_dir=self.root / "run_work", executable=EXECUTABLE, suite=SUITE), 0)

        # CLI main returns 0 on pass and 1 on failure.
        with redirect_stdout(io.StringIO()):
            self.assertEqual(hr.main(["--mpl-folder", str(folder), "--out", str(self.root / "cli_ok"),
                                      "--executable", str(EXECUTABLE), "--suite", str(SUITE), "--workers", "4"]), 0)
        with patch.object(hr.reverse_compiler, "round_trip", side_effect=failing_rt), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(hr.main(["--mpl-folder", str(folder), "--out", str(self.root / "cli_fail"),
                                      "--executable", str(EXECUTABLE), "--suite", str(SUITE), "--workers", "4"]), 1)

    def test_production_definitions_folder_compiles_and_round_trips_all_forty_eight_circuits(self) -> None:
        work = self.root / "prod_verify"
        with redirect_stdout(io.StringIO()) as out:
            summary = hr.verify_folder_hardware(DEFINITIONS, work, executable=EXECUTABLE, suite=SUITE, max_workers=6)
        self.assertEqual(summary["compiled_count"], 48, [c["name"] for c in summary["circuits"]])
        self.assertEqual(summary["failed_count"], 0, [c for c in summary["circuits"] if not c["passed"]])
        self.assertEqual(summary["passed_count"], 48)
        self.assertIn("48/48 circuits compiled and reverse-compiled with exact identity", out.getvalue())


if __name__ == "__main__":
    unittest.main()
