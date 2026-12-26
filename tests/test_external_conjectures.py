# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""External conjectures are goals; they never enter the proved theorem pool."""

import tempfile
import unittest
import contextlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import commutative_laws
import run_modes
from configuration_reader import configuration_reader
from configurator import model, mpl_check


class ExternalConjectureTests(unittest.TestCase):
    def test_full_run_schedules_fta_after_gauss_and_the_ent_batches_last(self):
        calls = []
        batches = model.load_run("main")["batches"]
        with patch.object(run_modes, "CLEAN_RUN", False), \
                patch.object(run_modes, "RUN_INCUBATOR", False), \
                patch.object(run_modes, "RUN_MAIN_PATH", True), \
                patch.object(run_modes, "_run_unit",
                             side_effect=lambda step, run_dir, precursors:
                             calls.append((step, precursors))), \
                patch.object(run_modes.run_tree, "replay"), \
                patch.object(run_modes, "_finish_full_graphs", return_value=(0, 0)) as finish, \
                patch.object(run_modes, "verify_run_hardware", return_value=0), \
                contextlib.redirect_stdout(io.StringIO()):
            run_modes.full_run(batches=batches)
        steps = [step for step, _ in calls]
        # Supplied FTA1 and FTA2 follow Gauss; their shared anchor is connected once. The tree's branches,
        # ENT1 -> ENT2 and HWD1 -> HWD2 -> HWD3, follow FTA2, while FTAD discovers from IncubatorFTA1 -> IncubatorFTA2 below Gauss.
        self.assertEqual([step["tag"] for step in steps],
                         ["Peano", "Gauss", "FTA1", "FTA2", "ENT1", "ENT2", "HWD1", "HWD2", "HWD3", "FTAD"])
        fta1, fta2, ent1, ent2 = steps[2:6]
        ftad = steps[9]
        self.assertTrue(fta1["add_cross_anchor"])
        self.assertEqual(fta2["prev_tags"], ["Peano", "Gauss", "FTA1"])
        self.assertFalse(fta2["add_cross_anchor"])
        # ENT1 is a standalone stage after FTA2: no anchor connection of its
        # own, and the theorems folder its config names (no folder from the
        # orchestrator).
        self.assertEqual(ent1["prev_tags"], ["Peano", "Gauss", "FTA1", "FTA2"])
        self.assertFalse(ent1["add_cross_anchor"])
        self.assertNotIn("theorems_dir", ent1)
        # ENT2 is the next standalone stage; it follows ENT1 the same way.
        self.assertEqual(ent2["prev_tags"], ["Peano", "Gauss", "FTA1", "FTA2", "ENT1"])
        self.assertFalse(ent2["add_cross_anchor"])
        self.assertNotIn("theorems_dir", ent2)
        self.assertTrue(ftad["add_cross_anchor"])
        # Each incubator stage's first main batch converts the group's incubator facts, also with the incubators left out.
        self.assertEqual([step["incubator_facts"] for step in steps],
                         ["Peano", "Gauss", None, None, None, None, None, None, None, "FTA"])
        # Every batch's precursors are the batches of its root path before it, the incubators included.
        self.assertEqual([precursors for _, precursors in calls],
                         [run_modes.run_tree.precursors(batches)[step["tag"]] for step in steps])
        # Finalization writes branch outputs for ENT2, HWD3, and FTAD (the last branch writes run books).
        self.assertEqual([call.kwargs["main_tags"] for call in finish.call_args_list],
                         [["Peano", "Gauss", "FTA1", "FTA2", "ENT1", "ENT2"],
                          ["Peano", "Gauss", "FTA1", "FTA2", "HWD1", "HWD2", "HWD3"],
                          ["Peano", "Gauss", "FTAD"]])
        self.assertEqual((finish.call_args.kwargs["html"], finish.call_args.kwargs["lean_folder"]),
                         (True, "lean_export"))
        self.assertEqual(finish.call_args.kwargs["books"], run_modes.run_tree.book_dirs(
            run_modes.output_directory().resolve(), "FTAD"))

    def test_anchor_connection_binds_every_slot_of_the_current_anchor(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                run_modes.generate_anchor_connection("Gauss", "Peano", theorems_dir=target)
                run_modes.generate_anchor_connection("IncubatorGauss1", "Peano", theorems_dir=target)
            rows = (target / "conjectures.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(rows, [
            "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])(AnchorPeano[1,2,3,4,5,6]))",
            "(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21]"
            "(AnchorIncubator15[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21])(AnchorPeano[1,2,3,4,5,6]))",
        ])

    def test_finalization_worker_uses_utf8_even_with_a_legacy_parent_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".debug").mkdir()
            def spawn(command, **options):
                encoding = options["env"]["PYTHONIOENCODING"]
                options["stdout"].buffer.write("worker — complete\n".encode(encoding))
                # command = [python, -c, statement, result path, *arguments]; only
                # the rendering worker reports verification counts.
                result_path = Path(command[3])
                self.assertEqual(result_path.parent, root / ".debug")
                if "_finalize_incubator_worker" in command[2]:
                    result_path.write_text(json.dumps({"success": 2, "failure": 0}), encoding="utf-8")
                return SimpleNamespace(wait=lambda: 0)
            output = io.StringIO()
            with patch.object(run_modes, "PROJECT_ROOT", root), \
                    patch.dict(os.environ, {"PYTHONIOENCODING": "cp1252"}), \
                    patch.object(run_modes.subprocess, "Popen", side_effect=spawn), \
                    contextlib.redirect_stdout(output):
                self.assertEqual(run_modes._finish_full_graphs(None, False, True), (2, 0))
                self.assertEqual(os.environ["PYTHONIOENCODING"], "cp1252")
            self.assertIn("worker — complete", output.getvalue())

    def test_supplied_only_preserves_inputs_and_previous_proofs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "supplied.txt"
            source.write_text("(=[x,x])\n", encoding="utf-8")
            target = root / "pool"
            target.mkdir()
            for name in ("theorems.txt", "externally_provided_theorems.txt"):
                (target / name).write_text("previous proof\n", encoding="utf-8")
            (target / "mirror_pairs.txt").write_text("old batch metadata", encoding="utf-8")
            config = SimpleNamespace(generate_conjectures=False, external_conjectures_file=str(source))
            with patch.object(run_modes, "PROJECT_ROOT", root), patch.object(run_modes.subprocess, "run") as native:
                run_modes._prepare_batch_conjectures("FTA", config, target)
            native.assert_not_called()
            self.assertEqual((target / "conjectures.txt").read_text(), source.read_text())
            self.assertEqual((target / "mirror_pairs.txt").read_text(), "")
            for name in ("theorems.txt", "externally_provided_theorems.txt"):
                self.assertEqual((target / name).read_text(), "previous proof\n")

    def test_disabled_generation_requires_nonempty_external_input(self):
        with tempfile.TemporaryDirectory() as directory:
            config = SimpleNamespace(generate_conjectures=False, external_conjectures_file="")
            with self.assertRaisesRegex(AssertionError, "external conjectures are empty"):
                run_modes._prepare_batch_conjectures("FTA", config, Path(directory))

    def test_configured_external_file_must_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            config = SimpleNamespace(generate_conjectures=True,
                                     external_conjectures_file=str(Path(directory) / "missing.txt"))
            with self.assertRaisesRegex(AssertionError, "file is missing"):
                run_modes._prepare_batch_conjectures("FTA", config, Path(directory))

    def test_existing_batches_generate_and_fta_also_uses_supplied_goals(self):
        root = Path(__file__).resolve().parents[1]
        for tag in ("Peano", "Gauss", "IncubatorPeano1", "IncubatorPeano2",
                    "IncubatorGauss1", "IncubatorGauss2", "IncubatorGauss3", "IncubatorFTA1",
                    "IncubatorFTA2"):
            config = configuration_reader(root / "files/runs/main/configs" / f"Config{tag}.json")
            self.assertTrue(config.generate_conjectures)
            self.assertEqual(config.external_conjectures_file, "")
        # Peano now conjectures and proves all its lemmas without supplied rows.
        self.assertFalse((root / "files/definitions/peano.conjectures").exists())
        self.assertFalse((root / "files/runs/main/configs/ConjecturesPeano.txt").exists())
        # Discovery (FTAD) and supplied batches (FTA1, FTA2, ENT1) share the anchor;
        # ENT1 is a copy of FTA2 (formerly FTA3) with its own supplied goals.
        for tag, generated, compressed in (("FTA1", False, True), ("FTA2", False, False), ("ENT1", False, False),
                                           ("FTAD", True, True)):
            config = configuration_reader(root / "files/runs/main/configs" / f"Config{tag}.json")
            self.assertEqual(config.generate_conjectures, generated)
            self.assertEqual(config.external_conjectures_file, f"files/runs/main/configs/Conjectures{tag}.txt")
            self.assertTrue((root / config.external_conjectures_file).read_text().strip())
            self.assertEqual(config.theorems_folder, "theorems")
            raw = json.loads((root / "files/runs/main/configs" / f"Config{tag}.json").read_text(encoding="utf-8"))
            self.assertEqual(raw["anchor_name"], "AnchorFTA")
            self.assertEqual(raw["prover_parameters"]["skip_compression"], not compressed)
            self.assertEqual((raw["prover_parameters"]["weak_induction"],
                              raw["prover_parameters"]["strong_induction"]), (True, True))
            self.assertEqual([raw["appendToSequence"][slot] for slot in ("input_args", "output_args")],
                             [["n", "a", "f"], ["g"]])
        self.assertEqual(len((root / "files/runs/main/configs/ConjecturesFTAD.txt").read_text().splitlines()), 2)
        # No compiled config carries a retired prover setting: compression has one switch (D-717), and the
        # counterexample filter's settings of its removed hash-engine route are gone.
        for config_file in sorted((root / "files/runs/main/configs").glob("Config*.json")):
            raw = json.loads(config_file.read_text(encoding="utf-8"))
            for key in ("compress_or_theorems", "numberIterationsConjectureFiltering", "minNumOperatorsKeyCE",
                        "counterExampleBoundary"):
                self.assertNotIn(key, raw.get("prover_parameters", {}), config_file.name)
        # FTA3 and fta3.conjectures are retired; FTA1 proves `fta.conjectures` plus the
        # commutative operator laws, FTA2 proves `fta2.conjectures`, and FTAD discovers from scratch.
        self.assertFalse((root / "files/definitions/fta3.conjectures").exists())
        self.assertFalse((root / "files/runs/main/configs/ConfigFTA3.json").exists())
        self.assertFalse((root / "files/runs/main/configs/ConjecturesFTA3.txt").exists())
        conjectures = mpl_check.check_saved_folder(root / "files/definitions")["conjectures"]
        laws_fta1 = commutative_laws.laws_of_config(configuration_reader(root / "files/runs/main/configs/ConfigFTA1.json"))
        self.assertEqual(
            (root / "files/runs/main/configs/ConjecturesFTA1.txt").read_text(encoding="utf-8").splitlines(),
            [row["numbered"] for row in conjectures["fta"]["rows"]] + laws_fta1,
        )
        self.assertEqual(
            (root / "files/runs/main/configs/ConjecturesFTA2.txt").read_text(encoding="utf-8").splitlines(),
            [row["numbered"] for row in conjectures["fta2"]["rows"]],
        )
        # ENT1: the rows of ent1.conjectures, numbered; it declares the same two operators and holds their laws
        # as FTA1's theorems, while FTAD (independent of FTA1) is supplied those two laws directly.
        rows = conjectures["ent1"]["rows"]
        laws = commutative_laws.laws_of_config(configuration_reader(root / "files/runs/main/configs/ConfigENT1.json"))
        self.assertEqual(len(laws), 2)
        self.assertEqual((root / "files/runs/main/configs/ConjecturesENT1.txt").read_text(encoding="utf-8").splitlines(),
                         [row["numbered"] for row in rows])
        self.assertEqual((root / "files/runs/main/configs/ConjecturesFTAD.txt").read_text(encoding="utf-8").splitlines(),
                         laws)
        # ENT1 keeps every MPL of FTA2 as FTA2 states it.
        ent1 = json.loads((root / "files/runs/main/configs/ConfigENT1.json").read_text(encoding="utf-8"))
        fta2 = json.loads((root / "files/runs/main/configs/ConfigFTA2.json").read_text(encoding="utf-8"))
        mpls = [name for name, entry in fta2.items() if isinstance(entry, dict) and "definition_sets" in entry]
        self.assertIn("coprime", mpls)
        self.assertEqual({name: ent1.get(name) for name in mpls}, {name: fta2[name] for name in mpls})

    def test_supplied_conjectures_reads_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            goals = Path(directory) / "goals.txt"
            goals.write_text("(a)\n\n(b)\n", encoding="utf-8")
            config = SimpleNamespace(generate_conjectures=False, external_conjectures_file=str(goals))
            self.assertEqual(run_modes._supplied_conjectures("FTA", config), ["(a)", "(b)"])
            goals.write_text("\n", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "external conjectures are empty"):
                run_modes._supplied_conjectures("FTA", config)
            goals.write_text("not an expression\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                run_modes._supplied_conjectures("FTA", config)


if __name__ == "__main__":
    unittest.main()
