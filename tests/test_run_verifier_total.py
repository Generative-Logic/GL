# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The GUI's run report gives the run's verifier total: every check of every graph the run verified.

A run prints each verified graph's verifier report (`verifier.print_report`) and then its
own closing count; the GUI's run page shows the count that `configurator.report.run_report`
reads from the run's log.  Here the real full run and the real shortcut run with their
batches, their batch folder checks and their finalization stubbed (the stubbed batch
configs are bare tags, which hold no folders): the stub prints the verifier report of each graph, as
the finalization does, and returns the graphs' summed passed and failed checks.  The
report is then read from exactly what the run printed.  The counts are those of run hwd's
HWD1 shortcut of 2026-11-17, whose report said 77,403 checks where the verifier had run
77,448 (45 of them failed).
"""

import contextlib
import io
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import run_modes
import verifier
from configurator import report

MAIN_FAILING = (77403, 45)        # passed, failed checks of a main graph with failures
INCUBATOR_CLEAN = (211247, 0)
MAIN_CLEAN = (73966, 0)
INCUBATOR_OF_MAIN = (210911, 0)


def print_graph_report(passed, failed):
    """Print one graph's verifier report, as the finalization does, for a graph with these counts."""
    state = verifier.VerifierState()
    state.goal_reached = verifier.TagCounter(success=passed, failure=failed)
    verifier.print_report(state)


def finalization(graphs):
    """A stand-in for `run_modes._finish_full_graphs`: the graphs' verifier reports and summed counts."""
    def finish(config, run_main, run_incubator, *arguments, **options):
        for passed, failed in graphs:
            print_graph_report(passed, failed)
        return sum(passed for passed, _ in graphs), sum(failed for _, failed in graphs)
    return finish


def full_run_log(graphs):
    """What a full run prints when its finalization verifies these graphs, and its failure count."""
    printed = io.StringIO()
    schedule = [{"kind": "group", "base": "Peano", "incubators": ["IncubatorPeano1"], "mains": ["Peano"]}]
    with patch.object(run_modes, "CLEAN_RUN", False), \
            patch.object(run_modes, "RUN_MAIN_PATH", True), \
            patch.object(run_modes, "RUN_INCUBATOR", True), \
            patch.object(run_modes, "batch_schedule", return_value=schedule), \
            patch.object(run_modes, "family_tracks_history", return_value=True), \
            patch.object(run_modes, "_pipeline_steps", return_value=[]), \
            patch.object(run_modes, "check_supplied_batches"), \
            patch.object(run_modes, "_check_run_folders"), \
            patch.object(run_modes, "_execute_steps"), \
            patch.object(run_modes.run_tree, "replay"), \
            patch.object(run_modes, "batch_config_path", side_effect=lambda tag: tag), \
            patch.object(run_modes, "configuration_reader", side_effect=lambda tag: tag), \
            patch.object(run_modes, "_finish_full_graphs", side_effect=finalization(graphs)), \
            patch.object(run_modes, "verify_run_hardware", return_value=0), \
            contextlib.redirect_stdout(printed):
        failures = run_modes.full_run(batches=[{"name": "IncubatorPeano1", "config": "IncubatorPeano1"},
                                               {"name": "Peano", "config": "Peano", "parent": "IncubatorPeano1"}])
    return printed.getvalue(), failures


def shortcut_log(graphs):
    """What the shortcut of a run's last batch prints when its finalization verifies these graphs."""
    printed = io.StringIO()
    schedule = [{"kind": "standalone", "tag": "HWD1"}]
    steps = [{"kind": "batch", "tag": "HWD1", "label": "HWD1", "prev_tags": [], "add_cross_anchor": False,
              "facts": None, "incubator_externals": None, "incubator_facts": None}]
    with patch.dict(os.environ, {"GL_OUTPUT_DIR": "files/runs/demo"}), \
            patch.object(run_modes, "batch_schedule", return_value=schedule), \
            patch.object(run_modes, "_pipeline_steps", return_value=steps), \
            patch.object(run_modes, "config_directory", return_value=Path("configs")), \
            patch.object(run_modes, "check_supplied_batches"), \
            patch.object(run_modes, "_check_run_folders"), \
            patch.object(run_modes.run_tree, "shortcut_check",
                         return_value={"possible": True, "reason": "", "built_at": None}), \
            patch.object(run_modes.run_tree, "replay"), \
            patch.object(run_modes, "_execute_steps"), \
            patch.object(run_modes, "family_tracks_history", return_value=True), \
            patch.object(run_modes, "batch_config_path", side_effect=lambda tag: tag), \
            patch.object(run_modes, "configuration_reader", side_effect=lambda tag: tag), \
            patch.object(run_modes, "_finish_full_graphs", side_effect=finalization(graphs)), \
            contextlib.redirect_stdout(printed):
        failures = run_modes.shortcut_run(batches=[{"name": "HWD1", "config": "HWD1"}])
    return printed.getvalue(), failures


def reported_total(log, shortcut=False):
    """The verifier count the GUI's run page shows for a run with this log."""
    return report.run_report(log, "", ["HWD1"] if shortcut else ["IncubatorPeano1", "Peano"], "main",
                             shortcut=shortcut)["verifier"]


class RunVerifierTotalTests(unittest.TestCase):
    def test_a_failing_shortcut_reports_every_check(self):
        log, failures = shortcut_log([MAIN_FAILING])
        self.assertEqual(failures, 45)
        self.assertIn("Verifier: 77448 checks, 45 FAILED.", log)
        total = reported_total(log, shortcut=True)
        self.assertEqual(total, {"checks": 77448, "failures": 45}, f"the shortcut's report says {total}")

    def test_a_full_run_whose_main_graph_fails_reports_both_graphs(self):
        log, failures = full_run_log([MAIN_FAILING, INCUBATOR_CLEAN])
        self.assertEqual(failures, 45)
        total = reported_total(log)
        self.assertEqual(total, {"checks": 77448 + 211247, "failures": 45}, f"the full run's report says {total}")

    def test_a_verified_full_run_reports_the_sum_of_its_graphs(self):
        log, failures = full_run_log([MAIN_CLEAN, INCUBATOR_OF_MAIN])
        self.assertEqual(failures, 0)
        self.assertIn("All proof graphs verified.", log)
        self.assertEqual(reported_total(log), {"checks": 284877, "failures": 0})

    def test_a_run_that_stopped_before_its_total_reports_no_count(self):
        # The full run hwd1rt_full1 verified its incubator graph and then stopped in the main
        # graph's Lean export: the incubator's own headline is not the run's total.
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            print_graph_report(*INCUBATOR_CLEAN)
            print("Traceback (most recent call last):\nAssertionError")
        log = printed.getvalue()
        self.assertIn("211247 checks, 0 failures — airtight.", log)
        total = reported_total(log)
        self.assertIsNone(total, f"the stopped run's report says {total}")


if __name__ == "__main__":
    unittest.main()
