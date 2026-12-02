# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The shortcut runs the last batches of a branch again, in their own subfolders, from the batches above them."""

import contextlib
import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_modes

RUN_FILE_BATCHES = ["IncubatorPeano1", "Peano", "IncubatorFTA1", "FTA1", "FTA2"]


def chain(names, count=None):
    """The run file's batches of a linear run, its tip choosing `count` last batches for its shortcut."""
    batches = [dict({"name": name, "config": name}, **({"parent": names[k - 1]} if k else {}))
               for k, name in enumerate(names)]
    if count is not None:
        batches[-1]["shortcut_batches"] = count
    return batches


# The same run with a second branch: HWD1 below FTA1, beside FTA2.
FORKED = chain(RUN_FILE_BATCHES, 2) + [{"name": "HWD1", "config": "HWD1", "parent": "FTA1"}]
SCHEDULE = [{"kind": "group", "base": "Peano", "incubators": ["IncubatorPeano1"], "mains": ["Peano"]},
            {"kind": "group", "base": "FTA", "incubators": ["IncubatorFTA1"], "mains": ["FTA1", "FTA2"]}]


def batch_step(tag, **fields):
    """A batch step as `_pipeline_steps` writes it."""
    return {"kind": "batch", "tag": tag, "label": tag, "prev_tags": [], "add_cross_anchor": False, "facts": None,
            "incubator_externals": None, "incubator_facts": None, **fields}


STEPS = [batch_step("IncubatorPeano1"), batch_step("Peano", incubator_facts="Peano"),
         batch_step("IncubatorFTA1", incubator_externals=["Peano"]), batch_step("FTA1", incubator_facts="FTA"),
         batch_step("FTA2")]


class ShortcutRunTests(unittest.TestCase):
    def shortcut(self, count, named=None, possible=True, history=True, verified=(7, 0), batches=None, branch=None,
                 available=True):
        """Run `shortcut_run` with every stage recorded; return the calls, the failures and what it printed."""
        calls = []
        printed = io.StringIO()
        verdict = {"possible": possible, "reason": "" if possible else "Peano has no build record; run the full run "
                                                                       "first", "built_at": None}
        rm = run_modes
        with patch.dict(os.environ, {"GL_OUTPUT_DIR": "files/runs/demo"}), \
                patch.object(rm, "batch_schedule", return_value=SCHEDULE), \
                patch.object(rm, "_pipeline_steps", return_value=STEPS), \
                patch.object(rm, "config_directory", return_value=Path("configs")), \
                patch.object(rm, "_check_run_folders", side_effect=lambda tags: calls.append(("folders", tags))), \
                patch.object(rm.run_tree, "shortcut_check",
                             side_effect=lambda run_dir, first, precursors, config_dir:
                             calls.append(("check", run_dir.name, first, precursors)) or verdict), \
                patch.object(rm, "check_supplied_batches", side_effect=lambda tags: calls.append(("supplied", tags))), \
                patch.object(rm, "_execute_steps",
                             side_effect=lambda steps, run_dir, precursors, **options: calls.append(
                                 ("steps", [s["tag"] for s in steps], precursors["FTA1"], options))), \
                patch.object(rm, "family_tracks_history", return_value=history), \
                patch.object(rm.tree_books, "incubator_available",
                             side_effect=lambda run_dir, batches, tip: calls.append(("available", tip)) or available), \
                patch.object(rm, "_finalize_path",
                             side_effect=lambda run_dir, path, main, incubator, **options: calls.append(
                                 ("finalize", path, main, incubator, options["shortcut"], options["main_tags"],
                                  options["book_families"]))
                             or verified), \
                contextlib.redirect_stdout(printed):
            failures = rm.shortcut_run(batches=batches or chain(RUN_FILE_BATCHES, count), branch=branch,
                                       named=named)
        return calls, failures, printed.getvalue()

    def test_the_shortcut_checks_then_runs_its_batches_and_finishes_the_path(self):
        calls, failures, printed = self.shortcut(2)
        self.assertEqual(failures, 0)
        self.assertEqual(calls, [
            ("folders", RUN_FILE_BATCHES),
            ("check", "demo", "FTA1", ["IncubatorPeano1", "Peano", "IncubatorFTA1"]),
            ("supplied", ["FTA1", "FTA2"]),
            ("steps", ["FTA1", "FTA2"], ["IncubatorPeano1", "Peano", "IncubatorFTA1"],
             {"shortcut": True}),
            ("available", "FTA2"),
            ("finalize", RUN_FILE_BATCHES, True, False, True, ["Peano", "FTA1", "FTA2"], ("main", "incubator"))])
        self.assertIn("7 checks, 0 failures", printed)

    def test_a_shortcut_finishes_the_incubator_graph_no_other_branch_in_the_books_holds(self):
        calls, _, _ = self.shortcut(2, available=False)
        self.assertEqual(calls[-1][2:4], (True, True))

    def test_a_shortcut_from_an_incubator_runs_its_externals_and_finishes_its_book(self):
        calls, _, _ = self.shortcut(3)
        self.assertEqual(calls[1], ("check", "demo", "IncubatorFTA1", ["IncubatorPeano1", "Peano"]))
        self.assertEqual(calls[3][1], ["IncubatorFTA1", "FTA1", "FTA2"])
        self.assertEqual(calls[4][2:4], (True, True))
        self.assertNotIn(("available", "FTA2"), calls)

    def test_a_shortcut_that_cannot_run_stops_before_anything_changes(self):
        with self.assertRaisesRegex(AssertionError, "the shortcut cannot run: Peano has no build record"):
            self.shortcut(2, possible=False)

    def test_a_named_batch_is_checked_before_anything_changes(self):
        calls, _, _ = self.shortcut(2, named="FTA2")
        self.assertEqual(calls[1][2], "FTA1")
        for named, message in (("ENT1", "the branch has no batch ENT1"),
                               ("Peano", r"runs \['FTA1', 'FTA2'\], not Peano")):
            with self.subTest(named=named), self.assertRaisesRegex(AssertionError, message):
                self.shortcut(2, named=named)

    def test_a_shortcut_without_history_verifies_nothing_and_says_so(self):
        calls, failures, printed = self.shortcut(3, history=False, verified=(0, 0))
        self.assertEqual((failures, calls[-1][2:4]), (0, (False, False)))
        self.assertIn("No proof book or verifier for the shortcut's main graph", printed)
        self.assertIn("No proof book or verifier for the shortcut's incubator graph", printed)
        self.assertNotIn("verified", printed)

    def test_a_failing_shortcut_prints_its_counts(self):
        _calls, failures, printed = self.shortcut(2, verified=(5, 2))
        self.assertEqual(failures, 2)
        self.assertIn("Shortcut verification: 7 checks, 2 failures.", printed)

    def test_a_run_with_several_branches_runs_the_named_branchs_shortcut(self):
        with self.assertRaisesRegex(AssertionError, "2 branches, ending at FTA2, HWD1"):
            self.shortcut(1, batches=FORKED)
        calls, failures, printed = self.shortcut(1, batches=FORKED, branch="FTA2")
        self.assertEqual(failures, 0)
        self.assertEqual(calls[0], ("folders", RUN_FILE_BATCHES))
        self.assertEqual(calls[1], ("check", "demo", "FTA1", ["IncubatorPeano1", "Peano", "IncubatorFTA1"]))
        self.assertEqual(calls[-1][-1], ("main", "incubator"))
        with self.assertRaisesRegex(AssertionError, "--branch Peano"):
            self.shortcut(1, batches=FORKED, branch="Peano")


class ShortcutBatchArgumentTests(unittest.TestCase):
    """``main.py --shortcut [batch]`` reads the batch the command names."""

    def setUp(self):
        import main
        self.read = main._shortcut_batch

    def test_the_batch_after_the_option_is_named(self):
        self.assertEqual(self.read(["main.py", "--shortcut", "FTA2", "--fresh-lean"]), "FTA2")
        self.assertEqual(self.read(["main.py", "--fresh-lean", "--shortcut", "ENT1"]), "ENT1")

    def test_an_option_or_the_end_names_no_batch(self):
        self.assertIsNone(self.read(["main.py", "--shortcut", "--fresh-lean"]))
        self.assertIsNone(self.read(["main.py", "--fresh-lean", "--shortcut"]))
        self.assertIsNone(self.read(["main.py", "--shortcut", "--run-descriptor", "x"]))

    def test_no_stray_argument_follows_a_named_batch(self):
        with self.assertRaisesRegex(AssertionError, "stray argument ENT1"):
            self.read(["main.py", "--shortcut", "FTA2", "ENT1", "--fresh-lean"])
        self.assertEqual(self.read(["main.py", "--shortcut", "FTA2", "--run-descriptor", "x"]), "FTA2")

    def test_the_option_is_given_exactly_once(self):
        with self.assertRaisesRegex(AssertionError, "exactly once"):
            self.read(["main.py", "--shortcut", "FTA2", "--shortcut"])
        with self.assertRaisesRegex(AssertionError, "exactly once"):
            self.read(["main.py", "--fresh-lean"])


if __name__ == "__main__":
    unittest.main()


class OptionValueTests(unittest.TestCase):
    """``main.py --branch <tip>`` reads the value of an option that takes one."""

    def setUp(self):
        import main
        self.read = main._option_value

    def test_the_value_follows_the_option(self):
        self.assertEqual(self.read(["main.py", "--branch", "HWD1", "--fresh-lean"], "--branch"), "HWD1")
        self.assertEqual(self.read(["main.py", "--shortcut", "--branch", "ENT1"], "--branch"), "ENT1")
        self.assertIsNone(self.read(["main.py", "--fresh-lean"], "--branch"))

    def test_a_missing_value_or_a_repeated_option_asserts(self):
        for argv, message in ((["main.py", "--branch"], "requires a value"),
                              (["main.py", "--branch", "--fresh-lean"], "requires a value"),
                              (["main.py", "--branch", "A", "--branch", "B"], "at most once")):
            with self.subTest(argv=argv), self.assertRaisesRegex(AssertionError, message):
                self.read(argv, "--branch")
