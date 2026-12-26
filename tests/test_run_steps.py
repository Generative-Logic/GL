# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The steps of a run: each batch in its own subfolder, its input composed from the batches before it.

Every test works in a scratch project below a temporary folder: a run's folder (the process's output root,
`GL_OUTPUT_DIR`) with run main's compiled configs (`GL_CONFIG_DIR`). The native batch is a stand-in that writes
what a batch writes; no native process runs.
"""

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_modes
import run_tree

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIGS = ROOT / "files" / "runs" / "main" / "configs"
ZERO_STATE = {"schema": 1, "next_counters": {"implication": 0, "existence": 0, "and": 0, "or": 0},
              "replacements": {}}


def write(path: Path, text: str) -> Path:
    """Write a text file with LF line ends, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


class ScratchRun:
    """A run `scratch` below a temporary project: run main's configs, and the environment that names them."""

    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.run = self.root / "files" / "runs" / "scratch"
        self.configs = self.run / "configs"
        self.configs.mkdir(parents=True)
        for config in SHIPPED_CONFIGS.glob("Config*.json"):
            shutil.copyfile(config, self.configs / config.name)

    def environment(self):
        return patch.dict(os.environ, {"GL_OUTPUT_DIR": str(self.run), "GL_CONFIG_DIR": str(self.configs)})

    def set_config(self, tag, **settings):
        """Change one config: each setting is written, or removed when its value is None."""
        path = self.configs / f"Config{tag}.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        for key, value in settings.items():
            if value is None:
                config.pop(key, None)
            else:
                config[key] = value
        path.write_text(json.dumps(config), encoding="utf-8")

    def stand_in(self, tag, rows, compressed_out=None):
        """A native batch: it appends `rows` to its pool or rewrites it, writes its chapters and registries."""
        def run_batch(tag_, **_options):
            assert tag_ == tag
            root = Path(os.environ["GL_OUTPUT_DIR"])
            layout = run_tree.batch_layout(self.configs, tag)
            folder = root / layout["theorems_folder"]
            for name in ("theorems.txt", "compiled_theorems.txt"):
                text = "".join(f"{row}\n" for row in rows)
                if layout["pool_mode"] == "append":
                    with open(folder / name, "a", encoding="utf-8", newline="\n") as output:
                        output.write(text)
                else:
                    write(folder / name, text)
            if compressed_out is not None:   # appended after the precursors' rows, as the compressor appends
                with open(folder / "compressed_out_theorems.txt", "a", encoding="utf-8", newline="\n") as output:
                    output.write("".join(f"{row}\n" for row in compressed_out))
            raw = root / layout["raw_folder"]
            write(raw / "global_theorem_list.txt", "".join(f"{row}\tsingle chapter proof\t-1\n" for row in rows))
            for index, row in enumerate(rows):
                write(raw / f"{index}_single_chapter_proof.txt", f"{row}\tmain\ttask formulation\n")
            for name in (f"GL_binary_{tag}.json", "GL_binary_shared.json"):
                write(root / "GL_binaries" / name, "{}\n")
            for name in (f"GL_compilation_state_{tag}.json", "GL_compilation_state_shared.json"):
                write(root / "GL_binaries" / name, json.dumps(ZERO_STATE) + "\n")
        return run_batch

    def unit(self, tag, precursors, rows, *, compressed_out=None, laws=None, **step):
        """Run one batch step through `_run_unit` with a stand-in native batch; return the law checks it made."""
        checks = []
        full = {"kind": "batch", "tag": tag, "label": tag, "prev_tags": [], "add_cross_anchor": False, "facts": None,
                "incubator_externals": None, "incubator_facts": None, **step}
        with self.environment(), \
                patch.object(run_modes, "_run_batch", side_effect=self.stand_in(tag, rows, compressed_out)), \
                patch.object(run_modes.commutative_laws, "laws_of_config", return_value=laws or []), \
                patch.object(run_modes.commutative_laws, "assert_laws_proved",
                             side_effect=lambda tag_, laws_, pool, removed: checks.append(
                                 (pool.read_text(encoding="utf-8"), list(removed)))), \
                contextlib.redirect_stdout(io.StringIO()):
            run_modes._run_unit(full, self.run, precursors)
        return checks


class OutputRootTest(unittest.TestCase):
    def test_the_output_root_is_set_for_a_while_and_comes_back(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"GL_OUTPUT_DIR": "files/runs/main"}):
            folder = Path(directory).resolve()
            with run_modes._output_root(folder) as root:
                self.assertEqual(root, folder)
                self.assertEqual(run_modes.output_directory(), folder)
            self.assertEqual(os.environ["GL_OUTPUT_DIR"], "files/runs/main")
            with self.assertRaises(RuntimeError), run_modes._output_root(folder):
                raise RuntimeError("a failing step")
            self.assertEqual(os.environ["GL_OUTPUT_DIR"], "files/runs/main")
            os.environ.pop("GL_OUTPUT_DIR")
            with run_modes._output_root(folder):
                self.assertEqual(os.environ["GL_OUTPUT_DIR"], str(folder))
            self.assertNotIn("GL_OUTPUT_DIR", os.environ)
            with self.assertRaisesRegex(AssertionError, "absolute"), run_modes._output_root(Path("relative")):
                pass

    def test_universal_text_has_one_line_end(self):
        self.assertEqual(run_modes._universal_text(b"(a)\r\n(b)\n(c)\r"), "(a)\n(b)\n(c)\n")


class UnitTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.s = ScratchRun(self.temporary.name)

    def test_a_batch_runs_in_its_subfolder_from_its_precursors_and_keeps_its_own_outputs(self):
        s = self.s
        s.set_config("Peano", external_conjectures_file=None)
        s.unit("Peano", [], ["(p1)", "(p2)"])
        s.set_config("FTA2", external_conjectures_file=None, theorems_folder=None)
        seen = {}
        original = s.stand_in("FTA2", ["(f1)"])

        def observing(tag, **options):
            root = Path(os.environ["GL_OUTPUT_DIR"])
            seen["root"] = root
            seen["pool"] = (root / "theorems" / "theorems.txt").read_text(encoding="utf-8")
            original(tag, **options)

        with patch.object(s, "stand_in", return_value=observing):
            s.unit("FTA2", ["Peano"], ["(f1)"])
        # The batch ran with its own subfolder as the output root, on the pool its precursor left.
        self.assertEqual(seen, {"root": s.run / "FTA2", "pool": "(p1)\n(p2)\n"})
        # FTA2 skips compression: its subfolder keeps its own row only, and its record names Peano's.
        self.assertEqual((s.run / "FTA2/theorems/theorems.txt").read_text(encoding="utf-8"), "(f1)\n")
        record = run_tree.read_record(s.run / "FTA2")
        self.assertEqual(record["precursors"], [{"batch": "Peano", "id": run_tree.read_record(s.run / "Peano")["id"]}])
        self.assertEqual(record["pool_mode"], "append")

    def test_the_law_check_reads_the_pool_and_every_compressed_out_list_of_the_folder(self):
        s = self.s
        s.set_config("Peano", external_conjectures_file=None)
        s.unit("Peano", [], ["(p1)"], compressed_out=["(law)"])
        s.set_config("FTA1", external_conjectures_file=None, theorems_folder=None)
        checks = s.unit("FTA1", ["Peano"], ["(f1)"], compressed_out=["(f removed)"], laws=["(law)"])
        self.assertEqual(checks, [("(f1)\n", [s.run / "Peano/theorems/compressed_out_theorems.txt",
                                              s.run / "FTA1/theorems/compressed_out_theorems.txt"])])
        # A batch without laws checks nothing.
        s.set_config("Gauss", external_conjectures_file=None)
        self.assertEqual(s.unit("Gauss", ["Peano", "FTA1"], ["(g1)"]), [])

    def test_the_incubator_externals_join_the_compiled_pools_of_the_main_batches_before_it(self):
        s = self.s
        s.set_config("Peano", external_conjectures_file=None, theorems_folder=None)
        s.unit("Peano", [], ["(Peano's theorem)"])
        for tag, folder in (("Peano2", "peano2"), ("Peano3", "peano3")):
            shutil.copyfile(s.configs / "ConfigPeano.json", s.configs / f"Config{tag}.json")
            s.set_config(tag, theorems_folder=folder)
        s.unit("Peano2", ["Peano"], ["(Peano2's theorem)"])
        s.unit("Peano3", ["Peano", "Peano2"], [])
        commands = []
        with s.environment(), \
                patch.object(run_modes, "_find_gl_quick_exe", return_value=s.root / "gl_quick.exe"), \
                patch.object(run_modes.subprocess, "run", side_effect=lambda command, **_: commands.append(command)):
            folder = write(s.root / "incubator_theorems" / "keep.txt", "").parent
            run_modes._write_incubator_externals(s.run, ["Peano", "Peano2"], ["Peano", "Peano2"], folder)
            self.assertEqual((folder / "externally_provided_theorems.txt").read_text(encoding="utf-8"),
                             "(Peano's theorem)\n(Peano2's theorem)\n")
            self.assertEqual([command[1:] for command in commands], [["--mirror-externals", str(folder)]])
            # Main batches that proved nothing leave the composed externals as they are.
            empty = write(s.root / "empty_theorems" / "keep.txt", "").parent
            run_modes._write_incubator_externals(s.run, ["Peano", "Peano2", "Peano3"], ["Peano3"], empty)
            self.assertFalse((empty / "externally_provided_theorems.txt").exists())
            self.assertEqual(len(commands), 1)
            with self.assertRaisesRegex(AssertionError, "not all precursors"):
                run_modes._write_incubator_externals(s.run, ["Peano"], ["Gauss"], empty)

    def test_the_incubator_facts_come_from_the_joined_incubator_folders(self):
        s = self.s
        for tag in ("IncubatorPeano1", "IncubatorPeano2"):
            s.set_config(tag, external_conjectures_file=None)
        s.unit("IncubatorPeano1", [], ["(i1)", "(i2)"])
        s.unit("IncubatorPeano2", ["IncubatorPeano1"], ["(i3)"])
        seen = {}

        def theorem_list(config, raw_dir, proc_dir, theorems_dir):
            seen.update(chapters=sorted(path.name for path in raw_dir.glob("*_single_chapter_proof.txt")),
                        pool=(theorems_dir / "theorems.txt").read_text(encoding="utf-8"), proc_dir=proc_dir)
            proc_dir.mkdir(parents=True, exist_ok=True)

        main = s.run / "Peano"
        with s.environment(), run_modes._output_root(main), \
                patch.object(run_modes.process_proof_graphs, "create_processed_theorem_list", side_effect=theorem_list), \
                patch.object(run_modes, "convert_incubator_theorems",
                             side_effect=lambda base, **options: seen.update(base=base, **options)):
            run_modes._convert_incubator_facts(s.run, ["IncubatorPeano1", "IncubatorPeano2"], "Peano", "Peano")
        self.assertEqual(seen["chapters"], ["0_single_chapter_proof.txt", "1_single_chapter_proof.txt",
                                            "2_single_chapter_proof.txt"])
        self.assertEqual(seen["pool"], "(i1)\n(i2)\n(i3)\n")
        self.assertEqual(seen["proc_dir"], main / "incubator" / "processed_proof_graph")
        self.assertEqual((seen["base"], seen["main_tag"], seen["processed_dir"], seen["out_dir"]),
                         ("Peano", "Peano", main / "incubator" / "processed_proof_graph", main / "simple_facts"))

    def test_the_finalization_reads_the_view_and_writes_the_runs_books(self):
        s = self.s
        s.set_config("Peano", external_conjectures_file=None)
        s.unit("Peano", [], ["(p1)"])
        seen = {}

        def finish(config, run_main, run_incubator, fresh_lean, **options):
            seen.update(root=Path(os.environ["GL_OUTPUT_DIR"]), main=run_main, incubator=run_incubator,
                        fresh_lean=fresh_lean, **options)
            seen["pool"] = (run_modes.output_folder("theorems") / "theorems.txt").read_text(encoding="utf-8")
            return 3, 0

        with s.environment(), patch.object(run_modes, "_finish_full_graphs", side_effect=finish):
            result = run_modes._finalize_path(s.run, ["Peano"], True, False, main_tags=["Peano"], shortcut=True,
                                              batches=chain("Peano"))
        self.assertEqual(result, (3, 0))
        self.assertEqual(seen["root"], s.run / "proof_graphs" / "Peano")
        self.assertEqual(seen["pool"], "(p1)\n")
        self.assertEqual((seen["main"], seen["incubator"], seen["fresh_lean"], seen["shortcut"], seen["main_tags"]),
                         (True, False, False, True, ["Peano"]))
        self.assertEqual(seen["books"], run_tree.book_dirs(s.run, "Peano"))
        # The path's Lean export goes into the main book, in the branch's own folder; no book is written here.
        self.assertEqual((seen["lean_folder"], seen["html"]), ("lean_export", False))
        self.assertEqual(seen["tree"]["tip"], "Peano")


def chain(*names):
    """The run file's batches of a linear run: each batch's parent is the batch before it."""
    return [dict({"name": name, "config": name}, **({"parent": names[k - 1]} if k else {}))
            for k, name in enumerate(names)]


class StepsTest(unittest.TestCase):
    """The full run and the shortcut execute one step list; the steps a batch owns ride on its step."""

    def steps(self, batches, incubator=True, main=True):
        anchors = {"IncubatorPeano1": "AnchorIncubator8", "IncubatorPeano2": "AnchorIncubator3",
                   "IncubatorFTA1": "AnchorIncubator8", "IncubatorFTA2": "AnchorIncubator8",
                   "IncubatorFTA3": "AnchorIncubator8",
                   "Peano": "AnchorPeano", "Peano2": "AnchorPeano", "Gauss": "AnchorGauss",
                   "FTA1": "AnchorFTA", "FTA2": "AnchorFTA", "FTAD": "AnchorFTA", "ENT1": "AnchorFTA"}
        with patch.object(run_modes, "batch_config_path", side_effect=lambda tag: tag), \
                patch.object(run_modes, "configuration_reader", side_effect=lambda tag: tag), \
                patch.object(run_modes.expression_utils, "get_anchor_name", side_effect=anchors.get), \
                patch.object(run_modes, "RUN_INCUBATOR", incubator), patch.object(run_modes, "RUN_MAIN_PATH", main):
            return run_modes._pipeline_steps(run_modes.batch_schedule(batches))

    def test_new_anchor_standalone_batch_generates_cross_anchor_bridges_and_ftad_joins_fta_group(self):
        steps = self.steps(["IncubatorPeano1", "Peano", "Gauss", "FTA1", "FTA2", "ENT1"])
        by_tag = {step["tag"]: step for step in steps if step["kind"] == "batch"}
        self.assertEqual((by_tag["Gauss"]["add_cross_anchor"], by_tag["Gauss"]["prev_tags"]), (True, ["Peano"]))
        self.assertEqual((by_tag["FTA1"]["add_cross_anchor"], by_tag["FTA1"]["prev_tags"]), (True, ["Peano", "Gauss"]))
        self.assertFalse(by_tag["FTA2"]["add_cross_anchor"])
        self.assertFalse(by_tag["ENT1"]["add_cross_anchor"])
        ftad_steps = self.steps(["IncubatorPeano1", "Peano", "Gauss", "IncubatorFTA1", "IncubatorFTA2", "FTAD"])
        ftad = {step["tag"]: step for step in ftad_steps if step["kind"] == "batch"}["FTAD"]
        self.assertEqual((ftad["facts"], ftad["incubator_facts"], ftad["add_cross_anchor"], ftad["prev_tags"]),
                         ("FTA", "FTA", True, ["Peano", "Gauss"]))

    def test_steps_flatten_the_schedule_in_run_order(self):
        steps = self.steps(["IncubatorPeano1", "IncubatorPeano2", "Peano", "IncubatorFTA1", "FTA1", "FTA2"])
        self.assertEqual([step["tag"] for step in steps],
                         ["IncubatorPeano1", "IncubatorPeano2", "Peano", "IncubatorFTA1", "FTA1", "FTA2"])
        batch = {step["tag"]: step for step in steps}
        self.assertEqual([batch[t]["add_cross_anchor"] for t in ("IncubatorPeano1", "IncubatorFTA1", "FTA1", "FTA2")],
                         [False, True, True, False])
        self.assertEqual(batch["FTA2"]["prev_tags"], ["Peano"])
        self.assertEqual((batch["Peano"]["facts"], batch["IncubatorFTA1"]["facts"]), ("Peano", None))
        # The incubator externals of a group come from every main batch run before it, at its first incubator.
        self.assertEqual({tag: step["incubator_externals"] for tag, step in batch.items()},
                         {"IncubatorPeano1": None, "IncubatorPeano2": None, "Peano": None,
                          "IncubatorFTA1": ["Peano"], "FTA1": None, "FTA2": None})
        # A group's first main batch converts the group's incubator facts.
        self.assertEqual({tag: step["incubator_facts"] for tag, step in batch.items()},
                         {"IncubatorPeano1": None, "IncubatorPeano2": None, "Peano": "Peano",
                          "IncubatorFTA1": None, "FTA1": "FTA", "FTA2": None})
        steps = self.steps(["IncubatorPeano1", "Peano", "Peano2", "ENT1", "IncubatorFTA1", "FTA1"])
        incubator = next(step for step in steps if step["tag"] == "IncubatorFTA1")
        self.assertEqual(incubator["incubator_externals"], ["Peano", "Peano2", "ENT1"])
        self.assertEqual(incubator["prev_tags"], ["Peano", "ENT1"])

    def test_second_incubator_stage_bridges_only_new_precursors_and_feeds_next_main(self):
        steps = self.steps(["IncubatorPeano1", "Peano", "IncubatorFTA1", "FTA1", "IncubatorFTA2", "FTAD"])
        batch = {step["tag"]: step for step in steps}
        self.assertEqual(batch["IncubatorFTA2"]["incubator_externals"], ["Peano", "FTA1"])
        self.assertEqual(batch["IncubatorFTA2"]["prev_tags"], ["FTA1"])
        self.assertTrue(batch["IncubatorFTA2"]["add_cross_anchor"])
        self.assertFalse(batch["FTAD"]["add_cross_anchor"])
        self.assertEqual(batch["FTAD"]["incubator_facts"], "FTA")

    def test_new_incubator_anchor_bridges_to_earlier_incubator_anchors_once(self):
        batches = ["IncubatorPeano1", "IncubatorPeano2", "Peano", "Gauss",
                   "IncubatorFTA1", "IncubatorFTA2", "IncubatorFTA3", "FTAD"]
        anchors = {
            "IncubatorPeano1": "AnchorIncubator15",
            "IncubatorPeano2": "AnchorIncubator8",
            "Peano": "AnchorPeano",
            "Gauss": "AnchorGauss",
            "IncubatorFTA1": "AnchorIncubator15",
            "IncubatorFTA2": "AnchorIncubator8M1",
            "IncubatorFTA3": "AnchorIncubator8M1",
            "FTAD": "AnchorFTA",
        }
        with patch.object(run_modes, "batch_config_path", side_effect=lambda tag: tag), \
                patch.object(run_modes, "configuration_reader", side_effect=lambda tag: tag), \
                patch.object(run_modes.expression_utils, "get_anchor_name", side_effect=anchors.get), \
                patch.object(run_modes, "RUN_INCUBATOR", True), patch.object(run_modes, "RUN_MAIN_PATH", True):
            steps = run_modes._pipeline_steps(run_modes.batch_schedule(batches))
        batch = {step["tag"]: step for step in steps if step["kind"] == "batch"}
        self.assertEqual(batch["IncubatorFTA2"]["prev_tags"],
                         ["Peano", "Gauss", "IncubatorPeano1", "IncubatorPeano2"])
        self.assertTrue(batch["IncubatorFTA2"]["add_cross_anchor"])
        self.assertEqual(batch["IncubatorFTA3"]["prev_tags"], [])
        self.assertFalse(batch["IncubatorFTA3"]["add_cross_anchor"])

    def test_the_switches_leave_out_batches(self):
        steps = self.steps(["IncubatorPeano1", "Peano"], incubator=False)
        self.assertEqual([(step["kind"], step.get("tag")) for step in steps], [("note", None), ("batch", "Peano")])
        self.assertEqual(steps[1]["incubator_facts"], "Peano")
        steps = self.steps(["IncubatorPeano1", "Peano"], main=False)
        self.assertEqual([(step["kind"], step.get("tag")) for step in steps],
                         [("batch", "IncubatorPeano1"), ("note", None)])

    def test_the_steps_of_a_tree_follow_the_tree_order_each_batch_once(self):
        fork = chain("IncubatorPeano1", "Peano", "IncubatorFTA1", "FTA1") + [
            {"name": "FTA2", "config": "FTA2", "parent": "FTA1"}, {"name": "ENT1", "config": "ENT1", "parent": "FTA1"}]
        anchors = {"IncubatorPeano1": "AnchorIncubator8", "IncubatorFTA1": "AnchorIncubator8",
                   "Peano": "AnchorPeano", "FTA1": "AnchorFTA", "FTA2": "AnchorFTA", "ENT1": "AnchorFTA"}
        for incubator in (True, False):
            with self.subTest(incubator=incubator), \
                patch.object(run_modes, "batch_config_path", side_effect=lambda tag: tag), \
                patch.object(run_modes, "configuration_reader", side_effect=lambda tag: tag), \
                patch.object(run_modes.expression_utils, "get_anchor_name", side_effect=anchors.get), \
                patch.object(run_modes, "RUN_INCUBATOR", incubator):
                steps = run_modes._tree_steps(fork, run_tree.tips(fork))
                path = run_modes._pipeline_steps(run_modes.batch_schedule(run_tree.root_path(fork, "ENT1")))
            ran = [step["tag"] for step in steps if step["kind"] == "batch"]
            self.assertEqual(ran, (["IncubatorPeano1", "Peano", "IncubatorFTA1", "FTA1", "FTA2", "ENT1"] if incubator
                                   else ["Peano", "FTA1", "FTA2", "ENT1"]))
            # Every step equals the one its own root path gives it; a note of a skipped group appears once.
            self.assertEqual([step for step in steps if step.get("tag") != "FTA2"], path)
            self.assertEqual(len([step for step in steps if step["kind"] == "note"]), 0 if incubator else 2)

    def test_each_batch_runs_with_its_own_precursors(self):
        calls = []
        steps = [{"kind": "note", "text": "skipped"},
                 {"kind": "batch", "tag": "A", "label": "A"}, {"kind": "batch", "tag": "B", "label": "B"}]
        printed = io.StringIO()
        with patch.object(run_modes, "_run_unit",
                          side_effect=lambda step, run_dir, precursors:
                          calls.append((step["tag"], run_dir, precursors))), \
                contextlib.redirect_stdout(printed):
            run_modes._execute_steps(steps, Path("run"), {"A": [], "B": ["A"]}, shortcut=True)
        self.assertEqual(calls, [("A", Path("run"), []), ("B", Path("run"), ["A"])])
        self.assertIn("skipped", printed.getvalue())
        self.assertIn("=== B (shortcut) ===", printed.getvalue())

    def test_main_batches_and_their_anchor_registries(self):
        rm = run_modes
        schedule = rm.batch_schedule(["IncubatorPeano1", "Peano", "IncubatorFTA1", "FTA1", "FTA2", "ENT1", "Next"])
        self.assertEqual(rm.main_batches(schedule), ["Peano", "FTA1", "FTA2", "ENT1", "Next"])
        anchors = {"Peano": "AnchorPeano", "FTA1": "AnchorFTA", "FTA2": "AnchorFTA", "ENT1": "AnchorFTA", "Next": ""}
        with patch.object(rm, "batch_config_path", side_effect=lambda tag: tag), \
                patch.object(rm, "configuration_reader", side_effect=lambda tag: tag), \
                patch.object(rm.expression_utils, "get_anchor_name", side_effect=anchors.get):
            self.assertEqual(rm._anchor_batches(["Peano", "FTA1", "FTA2"]), {"AnchorPeano": "Peano", "AnchorFTA": "FTA2"})
            self.assertEqual(rm._anchor_batches(["Peano", "FTA1", "FTA2", "ENT1"]),
                             {"AnchorPeano": "Peano", "AnchorFTA": "ENT1"})
            with self.assertRaisesRegex(AssertionError, "Next has no anchor"):
                rm._anchor_batches(["Peano", "Next"])


class FullRunTest(unittest.TestCase):
    def test_a_full_run_removes_the_shared_layout_runs_every_batch_and_finishes_its_path(self):
        with tempfile.TemporaryDirectory() as directory:
            s = ScratchRun(directory)
            write(s.run / "theorems" / "theorems.txt", "(an earlier layout)\n")
            write(s.run / "shortcut" / "full_input.zip", "capture")
            calls = []
            with s.environment(), \
                    patch.object(run_modes, "check_supplied_batches"), \
                    patch.object(run_modes, "_run_unit",
                                 side_effect=lambda step, run_dir, precursors:
                                 calls.append((step["tag"], precursors))), \
                    patch.object(run_modes, "_finalize_path",
                                 side_effect=lambda run_dir, path, main, incubator, **options:
                                 calls.append(("finalize", path, options["main_tags"])) or (4, 0)), \
                    patch.object(run_modes, "verify_run_hardware", return_value=0), \
                    patch.object(run_modes, "batch_tracks_history", return_value=True), \
                    contextlib.redirect_stdout(io.StringIO()):
                failures = run_modes.full_run(batches=chain("IncubatorPeano1", "Peano"))
            self.assertEqual(failures, 0)
            self.assertEqual(calls, [("IncubatorPeano1", []), ("Peano", ["IncubatorPeano1"]),
                                     ("finalize", ["IncubatorPeano1", "Peano"], ["Peano"])])
            self.assertFalse((s.run / "theorems").exists())
            self.assertFalse((s.run / "shortcut").exists())
            self.assertTrue((s.configs / "ConfigPeano.json").is_file())

    def tree_run(self, batches, branch=None):
        """A full or branch run of `batches` with every batch and finalization recorded."""
        calls = []
        printed = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            s = ScratchRun(directory)
            for tag in ("Peano2", "Peano3"):
                shutil.copyfile(s.configs / "ConfigPeano.json", s.configs / f"Config{tag}.json")
            write(s.run / "Gone" / "batch.json", "{}")
            with s.environment(), \
                    patch.object(run_modes, "check_supplied_batches"), \
                    patch.object(run_modes, "_run_unit",
                                 side_effect=lambda step, run_dir, precursors:
                                 calls.append((step["tag"], precursors, step["incubator_facts"]))), \
                    patch.object(run_modes, "_finalize_path",
                                 side_effect=lambda run_dir, path, main, incubator, **options:
                                 calls.append(("finalize", path, incubator, options["book_families"])) or (4, 1)), \
                    patch.object(run_modes, "verify_run_hardware", return_value=0), \
                    patch.object(run_modes, "batch_tracks_history", return_value=True), \
                    contextlib.redirect_stdout(printed):
                failures = run_modes.full_run(batches=batches, branch=branch)
            gone = not (s.run / "Gone").exists()
        return calls, failures, printed.getvalue(), gone

    def test_a_full_run_runs_every_batch_of_the_tree_once_and_finishes_every_branch(self):
        fork = chain("IncubatorPeano1", "Peano") + [{"name": "Peano2", "config": "Peano2", "parent": "Peano"},
                                                     {"name": "Peano3", "config": "Peano3", "parent": "Peano"}]
        calls, failures, printed, gone = self.tree_run(fork)
        self.assertEqual(calls, [
            ("IncubatorPeano1", [], None), ("Peano", ["IncubatorPeano1"], "Peano"),
            ("Peano2", ["IncubatorPeano1", "Peano"], None), ("Peano3", ["IncubatorPeano1", "Peano"], None),
            ("finalize", ["IncubatorPeano1", "Peano", "Peano2"], True, ()),
            # The second branch has the incubator batches of the first: its incubator graph is the one finished before.
            # The last branch finished writes the run's two books.
            ("finalize", ["IncubatorPeano1", "Peano", "Peano3"], False, ("main", "incubator"))])
        self.assertEqual(failures, 2)
        self.assertIn("Finishing branch Peano3 (its incubator graph is the one finished before), then the run's books",
                      printed)
        self.assertIn("Full run verification: 10 checks, 2 failures.", printed)
        self.assertTrue(gone)

    def test_a_branch_with_incubators_of_its_own_finishes_its_incubator_graph(self):
        fork = chain("IncubatorPeano1", "Peano") + [
            {"name": "Peano2", "config": "Peano2", "parent": "Peano"},
            {"name": "IncubatorFTA1", "config": "IncubatorFTA1", "parent": "Peano"},
            {"name": "FTA1", "config": "FTA1", "parent": "IncubatorFTA1"}]
        calls, _failures, _printed, _gone = self.tree_run(fork)
        self.assertEqual(calls[-1], ("finalize", ["IncubatorPeano1", "Peano", "IncubatorFTA1", "FTA1"], True,
                                     ("main", "incubator")))

    def test_a_branch_run_runs_its_root_path_and_keeps_the_other_folders(self):
        fork = chain("IncubatorPeano1", "Peano") + [{"name": "Peano2", "config": "Peano2", "parent": "Peano"},
                                                     {"name": "Peano3", "config": "Peano3", "parent": "Peano"}]
        calls, failures, printed, gone = self.tree_run(fork, branch="Peano3")
        self.assertEqual([call[0] for call in calls], ["IncubatorPeano1", "Peano", "Peano3", "finalize"])
        self.assertEqual(calls[-1], ("finalize", ["IncubatorPeano1", "Peano", "Peano3"], True, ("main", "incubator")))
        self.assertIn("Branch run verification: 5 checks, 1 failures.", printed)
        self.assertFalse(gone)
        with self.assertRaisesRegex(AssertionError, "--branch Peano:"):
            self.tree_run(fork, branch="Peano")


class FinalizeTipsTest(unittest.TestCase):
    """The finalization of some branches: each view, the incubator graph once per incubator set, the books last."""

    def finish(self, batches, ends, history=(True, True)):
        calls, printed = [], io.StringIO()
        with patch.object(run_modes, "_finalize_path",
                          side_effect=lambda run_dir, path, main, incubator, **options:
                          calls.append((path[-1], main, incubator, options["book_families"])) or (3, 0)), \
                contextlib.redirect_stdout(printed):
            failures = run_modes._finalize_tips(Path("run"), batches, ends, *history, fresh_lean=False,
                                                run_kind="Full run")
        return calls, failures, printed.getvalue()

    def test_every_branch_is_finished_and_the_last_writes_the_books(self):
        fork = chain("IncubatorPeano1", "Peano") + [{"name": "Peano2", "config": "Peano2", "parent": "Peano"},
                                                     {"name": "Peano3", "config": "Peano3", "parent": "Peano"}]
        calls, failures, printed = self.finish(fork, ["Peano2", "Peano3"])
        self.assertEqual(calls, [("Peano2", True, True, ()), ("Peano3", True, False, ("main", "incubator"))])
        self.assertEqual(failures, 0)
        self.assertIn("6 checks, 0 failures", printed)
        calls, _, printed = self.finish(fork, ["Peano3"], history=(True, False))
        self.assertEqual(calls, [("Peano3", True, False, ("main",))])
        self.assertIn("No proof book, verifier or Lean check for the incubator graph", printed)
        with self.assertRaisesRegex(AssertionError, "at least one branch"):
            self.finish(fork, [])

    def test_a_family_the_development_switches_leave_out_keeps_its_book(self):
        fork = chain("IncubatorPeano1", "Peano") + [{"name": "Peano2", "config": "Peano2", "parent": "Peano"},
                                                     {"name": "Peano3", "config": "Peano3", "parent": "Peano"}]
        with patch.object(run_modes, "RUN_MAIN_PATH", False):
            calls, failures, printed = self.finish(fork, ["Peano2", "Peano3"])
        self.assertEqual(calls, [("Peano2", False, True, ()), ("Peano3", False, False, ("incubator",))])
        self.assertEqual(failures, 0)
        self.assertIn("6 checks, 0 failures", printed)
        with patch.object(run_modes, "RUN_INCUBATOR", False):
            calls, _, _ = self.finish(fork, ["Peano3"])
        self.assertEqual(calls, [("Peano3", True, False, ("main",))])

    def test_finalize_branches_finishes_every_branch_that_is_one_build(self):
        fork = chain("Peano") + [{"name": "A", "config": "A", "parent": "Peano"},
                                 {"name": "B", "config": "B", "parent": "Peano"}]
        seen = {}
        with patch.object(run_modes, "output_directory", return_value=Path("run")), \
                patch.object(run_modes.run_tree, "stale_reason",
                             side_effect=lambda run_dir, path: "B was built on an earlier Peano" if path[-1] == "B" else ""), \
                patch.object(run_modes, "family_tracks_history", return_value=True), \
                patch.object(run_modes, "_finalize_tips",
                             side_effect=lambda run_dir, batches, ends, main, incubator, **options:
                             seen.update(ends=ends, main=main, incubator=incubator, **options) or 2):
            self.assertEqual(run_modes.finalize_branches(fork), 2)
        self.assertEqual((seen["ends"], seen["run_kind"], seen["fresh_lean"]), (["A"], "Full run", False))
        with patch.object(run_modes, "output_directory", return_value=Path("run")), \
                patch.object(run_modes.run_tree, "stale_reason", return_value="A has not run, or did not finish"), \
                self.assertRaisesRegex(AssertionError, "no branch of the run is one build"):
            run_modes.finalize_branches(fork)

    def test_the_main_book_is_written_with_the_books_line(self):
        printed = io.StringIO()
        tree = {"run_dir": "run", "batches": chain("Peano"), "tip": "Peano", "families": ["main"]}
        with patch.object(run_modes.tree_books, "branch_states", return_value=[]), \
                patch.object(run_modes.tree_books, "books_line", return_value="[books] line"), \
                patch.object(run_modes.tree_books, "write_books",
                             return_value={"chapters": 4, "books": {"Peano": {}}, "left_out": {}}) as book, \
                contextlib.redirect_stdout(printed):
            run_modes._write_main_book("config", tree, True, "main")
        self.assertEqual(book.call_args.args, ("config", Path("run"), chain("Peano"), "main"))
        self.assertEqual(book.call_args.kwargs, {"running": "Peano"})
        self.assertIn("[books] line", printed.getvalue())
        self.assertIn("main books: 4 chapters across 1 branch(es)", printed.getvalue())


class KeptListsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.folder = self.root / "theorems"
        self.folder.mkdir()
        (self.folder / "conjectures.txt").write_text("(generated)\n(law)\n")

    def keep_lists(self, tag, prover_parameters, write_filtered=True):
        if write_filtered:
            (self.folder / "filtered_conjectures.txt").write_text("(kept)\n")
        (self.root / f"Config{tag}.json").write_text(json.dumps({"prover_parameters": prover_parameters}))
        with patch.object(run_modes, "batch_config_path", side_effect=lambda t: self.root / f"Config{t}.json"):
            run_modes._keep_batch_lists(tag, self.folder)

    def test_a_batch_keeps_its_lists_under_its_tag(self):
        self.keep_lists("FTA1", {})
        self.assertEqual((self.folder / "conjectures_FTA1.txt").read_text(), "(generated)\n(law)\n")
        self.assertEqual((self.folder / "filtered_conjectures_FTA1.txt").read_text(), "(kept)\n")
        (self.folder / "filtered_conjectures.txt").unlink()
        self.keep_lists("IncubatorFTA1", {"skip_ce_filter": True}, write_filtered=False)
        self.assertTrue((self.folder / "conjectures_IncubatorFTA1.txt").is_file())
        self.assertFalse((self.folder / "filtered_conjectures_IncubatorFTA1.txt").exists())

    def test_a_filtering_batch_without_a_filtered_list_asserts(self):
        with self.assertRaisesRegex(AssertionError, "wrote no"):
            self.keep_lists("FTA1", {}, write_filtered=False)


class RunFolderTests(unittest.TestCase):
    """The folders a batch names lie below the output root, its own subfolder while it runs."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name).resolve()

    def configs(self, folders):
        configs = {tag: SimpleNamespace(theorems_folder=theorems, raw_proof_graph_folder=raw)
                   for tag, (theorems, raw) in folders.items()}
        return (patch.dict(os.environ, {"GL_OUTPUT_DIR": str(self.output)}),
                patch.object(run_modes, "batch_config_path", side_effect=lambda tag: tag),
                patch.object(run_modes, "configuration_reader", side_effect=lambda tag: configs[tag]))

    def test_the_run_folders_are_the_batches_folders_each_once(self):
        folders = {"IncubatorPeano1": ("incubator/theorems", "incubator/raw_proof_graph"),
                   "Peano": (None, "raw_proof_graph"), "Peano2": ("peano2/theorems", "peano2/raw"),
                   "Gauss": ("./theorems/", "raw_proof_graph")}
        environment, paths, reader = self.configs(folders)
        with environment, paths, reader:
            found = run_modes._run_folders(list(folders))
        self.assertEqual(found, [self.output / "incubator/theorems", self.output / "theorems",
                                 self.output / "peano2/theorems", self.output / "incubator/raw_proof_graph",
                                 self.output / "raw_proof_graph", self.output / "peano2/raw"])

    def test_a_folder_outside_the_output_root_asserts(self):
        environment, paths, reader = self.configs({"Peano": ("../elsewhere", "raw_proof_graph")})
        with environment, paths, reader, self.assertRaisesRegex(AssertionError, "stays inside"):
            run_modes._run_folders(["Peano"])


class SmallHelpersTest(unittest.TestCase):
    def test_the_verified_picture_names_the_check_count(self):
        art = run_modes._verified_art(1234)
        self.assertIn("All proof graphs verified.", art)
        self.assertIn("1234 checks, 0 failures", art)

    def test_the_closing_count_of_a_failing_run_counts_every_check(self):
        self.assertEqual(run_modes._verification_totals("Shortcut", 5, 2),
                         "\nShortcut verification: 7 checks, 2 failures.")
        self.assertEqual(run_modes._verification_totals("Full run", 0, 3),
                         "\nFull run verification: 3 checks, 3 failures.")

    def test_the_closing_count_asserts_without_a_failure_or_with_another_run_kind(self):
        for arguments in (("Shortcut", 7, 0), ("Shortcut", -1, 2), ("Incubator", 5, 2)):
            with self.subTest(arguments=arguments), self.assertRaises(AssertionError):
                run_modes._verification_totals(*arguments)


if __name__ == "__main__":
    unittest.main()
