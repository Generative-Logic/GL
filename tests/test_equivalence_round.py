# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The equivalence round of a batch: its order in the preparation, its files and its switch.

D-763: the conjecturer writes the round's candidates, the
batch's prover proves the lemmas in a round of its own, the merge process keeps
one conjecture per statement, and only then do the supplied rows join the list.
"""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_modes
from configuration_reader import ConfigurationParameters
from configurator import compiler

ROOT = Path(__file__).resolve().parents[1]
LEMMA = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,6,9])!(=[2,9])))"


class EquivalenceRoundTest(unittest.TestCase):
    def setUp(self):
        self.calls = []

    def patches(self, folder):
        """The native steps and the registry steps, recorded in order."""
        def native(command, cwd, check):
            self.calls.append(("process", command[1:]))
            if command[1] == "--conjecture":
                (folder / "conjectures.txt").write_text("generated\n", encoding="utf-8")
                (folder / run_modes.EQUIVALENCE_CANDIDATES).write_text("", encoding="utf-8")
                (folder / run_modes.EQUIVALENCE_ROUND_CONJECTURES).write_text(self.lemmas, encoding="utf-8")
        return [
            patch.object(run_modes.subprocess, "run", side_effect=native),
            patch.object(run_modes, "_find_gl_quick_exe", return_value=Path("gl_quick.exe")),
            patch.object(run_modes, "generate_anchor_connection",
                         side_effect=lambda tag, prev, folder, conjectures_name:
                         self.calls.append(("bridge", prev, conjectures_name))),
            patch.object(run_modes, "_seed_per_batch_binary", side_effect=lambda tag: self.calls.append("seed")),
            patch.object(run_modes, "run_gl_quick",
                         side_effect=lambda tag, extra_args:
                         self.calls.append(("round", extra_args))),
            patch.object(run_modes.compilation_state, "migrate_batch",
                         side_effect=lambda output, tag, folders: self.calls.append(("migration", folders)) or {}),
            patch.object(run_modes, "_merge_into_shared", side_effect=lambda tag: self.calls.append("shared")),
            patch.object(run_modes, "output_directory", return_value=folder),
        ]

    def prepare(self, folder, lemmas, round_on=True, supplied=""):
        self.lemmas = lemmas
        config = SimpleNamespace(generate_conjectures=True, external_conjectures_file=supplied,
                                 parameters=SimpleNamespace(equivalence_round=round_on))
        active = self.patches(folder)
        for item in active:
            item.start()
        try:
            run_modes._prepare_batch_conjectures("FTA1", config, folder, bridge_tags=["Peano", "Gauss"],
                                                 run_folders=["theorems"])
        finally:
            for item in reversed(active):
                item.stop()

    def test_the_round_runs_after_the_conjecturer_and_before_the_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.prepare(folder, LEMMA + "\n")
            round_list = (folder / run_modes.EQUIVALENCE_ROUND_CONJECTURES).as_posix()
            self.assertEqual(self.calls, [
                ("process", ["--conjecture", "FTA1"]),
                ("bridge", "Peano", run_modes.EQUIVALENCE_ROUND_CONJECTURES),
                ("bridge", "Gauss", run_modes.EQUIVALENCE_ROUND_CONJECTURES),
                "seed",
                ("round", ["--conjectures-file", round_list, "--equivalence-round"]),
                ("migration", ["theorems"]),
                "shared",
                ("process", ["--merge-conjectures", "FTA1"]),
            ])

    def test_without_lemmas_no_round_runs_and_the_merge_reads_an_empty_theorems_file(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.prepare(folder, "")
            self.assertEqual(self.calls, [("process", ["--conjecture", "FTA1"]),
                                          ("process", ["--merge-conjectures", "FTA1"])])
            self.assertEqual((folder / run_modes.EQUIVALENCE_ROUND_THEOREMS).read_text(encoding="utf-8"), "")

    def test_switched_off_neither_round_nor_merge_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.prepare(folder, LEMMA + "\n", round_on=False)
            self.assertEqual(self.calls, [("process", ["--conjecture", "FTA1"])])

    def test_the_supplied_rows_join_after_the_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            supplied = folder / "supplied.txt"
            supplied.write_text("(supplied)\n", encoding="utf-8")
            with patch.object(run_modes, "PROJECT_ROOT", folder):
                self.prepare(folder, "", supplied=str(supplied))
            self.assertEqual(self.calls[-1], ("process", ["--merge-conjectures", "FTA1"]))
            self.assertEqual((folder / "conjectures.txt").read_text(encoding="utf-8"), "generated\n(supplied)\n")

    def test_missing_candidates_assert(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(AssertionError, "the equivalence round needs"):
                run_modes._equivalence_round("FTA1", Path(directory))


class EquivalenceRoundSettingTest(unittest.TestCase):
    def test_the_reader_reads_the_switch(self):
        self.assertFalse(ConfigurationParameters.from_json({}).equivalence_round)
        self.assertTrue(ConfigurationParameters.from_json({"equivalence_round": True}).equivalence_round)
        with self.assertRaisesRegex(AssertionError, "equivalence_round must be true or false"):
            ConfigurationParameters.from_json({"equivalence_round": 1})

    def test_the_compile_refuses_the_switch_without_generation_or_in_an_incubator(self):
        compiler.check_equivalence_round({"tag": "FTA1", "conjecturer": {"equivalence_round": True}})
        compiler.check_equivalence_round({"tag": "FTA2", "generate_conjectures": False, "conjecturer": {}})
        with self.assertRaisesRegex(AssertionError, "merges generated conjectures"):
            compiler.check_equivalence_round({"tag": "FTA2", "generate_conjectures": False,
                                              "conjecturer": {"equivalence_round": True}})
        with self.assertRaisesRegex(AssertionError, "an incubator batch has no equivalence round"):
            compiler.check_equivalence_round({"tag": "IncubatorFTA1", "prover": {"incubator_mode": True},
                                              "conjecturer": {"equivalence_round": True, "incubator_mode": True}})


class AnchorConnectionListTest(unittest.TestCase):
    def test_the_connection_goes_to_the_named_list(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            anchors = {"FTA1": SimpleNamespace(short_mpl_normalized="(AnchorFTA[1,2,3,4,5,6,7,8])"),
                       "Peano": SimpleNamespace(short_mpl_normalized="(AnchorPeano[1,2,3,4,5,6])")}
            names = {"FTA1": "AnchorFTA", "Peano": "AnchorPeano"}
            with patch.object(run_modes, "batch_config_path", side_effect=lambda tag: tag), \
                    patch.object(run_modes, "configuration_reader",
                                 side_effect=lambda tag: {names[tag]: anchors[tag], "tag": tag}), \
                    patch.object(run_modes.expression_utils, "get_anchor_name", side_effect=lambda c: names[c["tag"]]):
                run_modes.generate_anchor_connection("FTA1", "Peano", folder,
                                                     conjectures_name=run_modes.EQUIVALENCE_ROUND_CONJECTURES)
            self.assertFalse((folder / "conjectures.txt").exists())
            self.assertEqual((folder / run_modes.EQUIVALENCE_ROUND_CONJECTURES).read_text(encoding="utf-8"),
                             "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(AnchorPeano[1,2,3,4,5,6]))\n")


class RunReportBatchSecondsTest(unittest.TestCase):
    def test_the_batch_total_counts_the_round_and_the_merge(self):
        from configurator import report
        timing = [
            {"stage": "native.conjecturer", "batch": "FTA1", "parent": "python.pipeline", "seconds": 2.0},
            {"stage": "native.FTA1.equivalence_round", "batch": "FTA1", "parent": "python.pipeline", "seconds": 10.0},
            {"stage": "native.ce_filter", "batch": "FTA1", "parent": "native.FTA1.equivalence_round", "seconds": 1.0},
            {"stage": "native.FTA1.equivalence_merge", "batch": "FTA1", "parent": "python.pipeline", "seconds": 0.5},
            {"stage": "native.FTA1", "batch": "FTA1", "parent": "python.pipeline", "seconds": 100.0},
            {"stage": "native.ce_filter", "batch": "FTA1", "parent": "native.FTA1", "seconds": 7.0},
        ]
        seconds = report.batch_seconds(timing, "FTA1")
        self.assertEqual(seconds["total"], 112.5)
        self.assertEqual(seconds["ce_filter"], 7.0)
        self.assertEqual(seconds["conjecturer"], 2.0)
        self.assertEqual(report.run_report(
            "Runtime prover (equivalence round): 9.5 seconds\nNumber proven theorems (equivalence round): 12\n"
            "Runtime prover: 80.0 seconds\nNumber proven theorems: 641\n",
            "\n".join(json.dumps(t) for t in timing), ["FTA1"], "main")["batches"][0]["prover"], 80.0)


class NativeAssertionTest(unittest.TestCase):
    """The guarded preconditions of the native round and merge: each assert fires on its input."""

    def check(self, test, variable, mode, expected):
        environment = dict(os.environ, **{variable: mode}, GL_UNIT_TEST_ONLY=test)
        result = subprocess.run([str(ROOT / "GL_Quick_VS/GL_Quick/gl_quick.exe"), "--unit-tests"], cwd=ROOT,
                                env=environment, capture_output=True)
        with self.subTest(mode=mode):
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"Assertion failed", result.stdout + result.stderr)
            self.assertIn(expected, result.stdout + result.stderr)

    def test_the_conjecturer_asserts_its_preconditions(self):
        for mode, expected in (
                ("fact_contradiction", b"parseFactTable: an atom is true in one fact and false in another"),
                ("fact_shape", b"parseFactTable: a fact is an atom or a negated atom"),
                ("fact_anchor", b"parseFactTable: the facts hold the anchor"),
                ("literal_text", b"parseLiteralText: the text of one literal"),
                ("candidates_line", b"readEquivalenceCandidatesFile: a member line has nine fields"),
                ("mirror_pair", b"pruneMirrorPairRows: a mirror pair row without its tab"),
                ("batch_anchor", b"onBatchAnchor: a theorem starts with its anchor implication"),
                ("earlier_theorems", b"earlierTheoremKeys: the batch's theorem lists exist"),
                ("lemma_row", b"lemmaRow: the anchor has one number set"),
                ("merge_spellings", b"mergeSpellings: a chain of atoms under the batch's anchor"),
                ("merge_switch_off", b"mergeEquivalentConjectures: a main batch with the equivalence round"),
                ("bridge_pairs", b"bridgeRows: one proof pair per member")):
            self.check("conjecturer.equivalence_assertion_probe", "GL_TEST_EQUIVALENCE_ASSERT", mode, expected)

    def test_the_round_theorems_file_must_open(self):
        self.check("compile_conjecture.write_round_theorems_assertion_probe", "GL_TEST_ROUND_THEOREMS", "unwritable",
                   b"writeRoundTheorems: the round's theorems file opens")

    def test_the_bridge_protection_asserts_its_preconditions(self):
        for test, variable, mode, expected in (
                ("compressor.keep_negated_siblings_open_spares_a_row_beside_its_open_negation", "GL_TEST_SIBLING_GUARD",
                 "not_open", b"keepNegatedSiblingsOpen: every wanted conjecture is open"),
                ("compressor.keep_negated_siblings_open_spares_a_row_beside_its_open_negation", "GL_TEST_SIBLING_GUARD",
                 "twice", b"keepNegatedSiblingsOpen: a conjecture is wanted once"),
                ("compressor.ce_filter_only_spares_protected_conjectures", "GL_TEST_PROTECTED_CONJECTURES", "outside",
                 b"runCeFilterOnly: every protected conjecture is one of the batch's conjectures"),
                ("compressor.intermittent_equivalence_merge_retires_what_the_step_names", "GL_TEST_SEAM_MERGE",
                 "protected", b"runIntermittentEquivalenceMerge: the merge retires open conjectures neither protected "
                              b"nor supplied only"),
                ("compressor.set_equivalence_merge_needs_both_callables", "GL_TEST_EQUIVALENCE_MERGE",
                 "empty", b"setEquivalenceMerge: a callable rule check and merge step"),
                ("compressor.record_survivor_spellings_names_every_spelling_before_the_grid_build",
                 "GL_TEST_SURVIVOR_SPELLINGS", "unprotected_bridge",
                 b"recordSurvivorSpellings: a lemma added only as a bridge is protected")):
            self.check(test, variable, mode, expected)

    def test_the_publisher_flushes_mail_only_with_its_steward(self):
        self.check("or_elimination.first_class_registration_outside_prove_assertion_probe",
                   "GL_TEST_PUBLISHER_STEWARD", "outside_prove",
                   b"updateGlobalSingleChapter: the mail flush runs inside prove, with the steward alive")

    def test_the_bridge_files_must_exist(self):
        for mode, expected in (
                ("no_bridges", b"loadEquivalenceBridges: the equivalence merge wrote the batch's bridge list"),
                ("no_round_files", b"equivalenceMergeSteps: the batch's conjecturer and round wrote their files")):
            self.check("compile_conjecture.bridge_files_assertion_probe", "GL_TEST_BRIDGE_FILES", mode, expected)


if __name__ == "__main__":
    unittest.main()
