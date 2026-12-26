# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The folders a batch's config names, and what the run and the main book read in them.

The run page's per-batch "Theorems folder" (`theorems_folder`) and "Raw proof
graph folder" (`raw_proof_graph_folder`) name, relative to the batch's folder
`files/runs/<run>/<batch>/` (the output root while the batch runs), where a
batch reads and writes its conjecture and theorem lists and its proof
chapters. These tests check that a batch's lists, its counterexample filter's
lists, its anchor connections, its equivalence round's lists, its kept lists
and its commutative-law check are in its theorems folder; that a run hands
each batch the folders it names in its own subfolder and gives an incubator
the compiled lists of the main batches before it; that the main book reads
the compiled lists, externals and chapters of every main batch's folders; and
that a folder the run cannot use (an incubator's folder of its own, a main
batch in an incubator folder, a background theorems folder, a folder that is
not a folder of its own inside the batch's folder) stops the run at its start
and the run page's compile. Every test works in a scratch project below a
temporary folder: its output root (`GL_OUTPUT_DIR`) and config folder
(`GL_CONFIG_DIR`) lie there, so none writes into a real run's folder.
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

import batch_folders
import run_modes

ROOT = Path(__file__).resolve().parents[1]
# The compiled batch configs of run main, which every scratch run starts from.
SHIPPED_CONFIGS = ROOT / "files" / "runs" / "main" / "configs"
# The compilation state of a batch that retired nothing.
ZERO_STATE = {"schema": 1, "next_counters": {"implication": 0, "existence": 0, "and": 0, "or": 0},
              "replacements": {}}


def chain(*names):
    """The run file's batches of a linear run: each batch's parent is the batch before it."""
    return [dict({"name": name, "config": name}, **({"parent": names[k - 1]} if k else {}))
            for k, name in enumerate(names)]


def scratch_project(directory) -> tuple:
    """A scratch project in a temporary folder: its root, its run's folder (the output root) and its config folder.

    The run's folder is `files/runs/scratch` below the root and its config folder `configs` inside it, as for a run
    of the project; the config folder is created.
    """
    root = Path(directory).resolve()
    run = root / "files" / "runs" / "scratch"
    configs = run / "configs"
    configs.mkdir(parents=True)
    return root, run, configs


def run_environment(root: Path, run: Path, configs: Path) -> list:
    """The patches that make `root` the project root, `run` the output root and `configs` the config folder."""
    return [patch.dict(os.environ, {"GL_OUTPUT_DIR": str(run), "GL_CONFIG_DIR": str(configs)}),
            patch.object(run_modes, "PROJECT_ROOT", root)]


def set_config(directory: Path, tag: str, **settings) -> None:
    """Change one scratch config: each setting is written, or removed when its value is None."""
    path = directory / f"Config{tag}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    for key, value in settings.items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
    path.write_text(json.dumps(config), encoding="utf-8")


def copy_configs(directory: Path) -> None:
    """Copy run main's compiled batch configs into `directory`."""
    for config in SHIPPED_CONFIGS.glob("Config*.json"):
        shutil.copyfile(config, directory / config.name)


def scratch_configs(directory: Path, tag: str, **settings) -> None:
    """Copy run main's batch configs into `directory`; the config of `tag` is changed by `settings` (`set_config`).

    The scratch config of `tag` has no supplied conjectures, so the batch's obligations are only what the faked
    native conjecturer writes. Its folders are named relative to the run's folder, as the run page names them.
    """
    copy_configs(directory)
    set_config(directory, tag, external_conjectures_file=None, **settings)


def native_patches(root: Path, run: Path, configs: Path, native) -> list:
    """The patches that stand in for the native processes and the registry bookkeeping of `_run_batch`.

    The native prover is `native(tag)`; after it the batch's registry is written, which `_run_batch` reads.
    """
    def prover(tag):
        native(tag)
        binaries = run / "GL_binaries"
        binaries.mkdir(parents=True, exist_ok=True)
        (binaries / f"GL_binary_{tag}.json").write_text("{}\n", encoding="utf-8")

    return run_environment(root, run, configs) + [
        patch.object(run_modes, "_find_gl_quick_exe", return_value=root / "gl_quick.exe"),
        patch.object(run_modes, "run_gl_quick", side_effect=prover),
        patch.object(run_modes, "_seed_per_batch_binary"),
        patch.object(run_modes.compilation_state, "migrate_batch", return_value={"retired": 0, "rewritten_files": 0}),
        patch.object(run_modes, "_merge_into_shared"),
        contextlib.redirect_stdout(io.StringIO())]


class BatchTheoremsFolderTest(unittest.TestCase):
    def test_batch_folders_are_the_config_folders_or_the_run_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            with contextlib.ExitStack() as stack:
                for active in run_environment(root, run, configs):
                    stack.enter_context(active)
                theorems = lambda folder: run_modes._batch_theorems_folder(SimpleNamespace(theorems_folder=folder))
                raw = lambda folder: run_modes._batch_raw_folder(SimpleNamespace(raw_proof_graph_folder=folder))
                self.assertEqual(theorems(None), run / "theorems")
                self.assertEqual(theorems("incubator/theorems"), run / "incubator" / "theorems")
                self.assertEqual(raw(None), run / "raw_proof_graph")
                self.assertEqual(raw("raw_proof_graph"), run / "raw_proof_graph")
                # A folder outside the run's folder is no batch folder.
                for outside in (str(root / "elsewhere"), "../elsewhere"):
                    with self.subTest(outside=outside), self.assertRaisesRegex(AssertionError, "stays inside it"):
                        theorems(outside)

    def test_a_filtering_batch_reads_and_writes_in_the_folder_its_config_names(self):
        # FTAD generates, filters, connects its anchor to Peano's and Gauss's and declares commutative laws. With a
        # folder of its own, every list it reads or writes is there, and the shared folder stays untouched.
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            shared, own = run / "theorems", run / "ftad_theorems"
            for folder in (shared, own):
                folder.mkdir(parents=True)
            scratch_configs(configs, "FTAD", theorems_folder="ftad_theorems")
            config_path = configs / "ConfigFTAD.json"   # with the equivalence round, whose lists lie there too
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["parameters"]["equivalence_round"] = True
            config_path.write_text(json.dumps(config), encoding="utf-8")
            round_files = (run_modes.EQUIVALENCE_CANDIDATES, run_modes.EQUIVALENCE_ROUND_CONJECTURES,
                           run_modes.EQUIVALENCE_ROUND_THEOREMS)
            merges = []

            def conjecturer(command, cwd, check):   # the conjecturer and the merge work in the batch's folder
                if command[1] == "--merge-conjectures":
                    self.assertEqual(command[1:], ["--merge-conjectures", "FTAD"])
                    self.assertTrue(all((own / name).is_file() for name in round_files), list(own.iterdir()))
                    merges.append(command[2])
                    return
                self.assertEqual(command[1:], ["--conjecture", "FTAD"])
                (own / "conjectures.txt").write_text("(generated)\n", encoding="utf-8")
                (own / "mirror_pairs.txt").write_text("", encoding="utf-8")
                for name in round_files[:2]:   # no class: no lemma for the round
                    (own / name).write_text("", encoding="utf-8")

            def native(tag):   # the prover reads the batch's list
                rows = (own / "conjectures.txt").read_text(encoding="utf-8").splitlines()
                self.assertGreater(len(rows), 1, "no anchor connection in the batch's own conjecture list")
                self.assertTrue(all(row.startswith("(>[") and "(AnchorFTA[" in row for row in rows[1:]), rows)
                (own / "filtered_conjectures.txt").write_text("(generated)\n", encoding="utf-8")

            laws = []
            with contextlib.ExitStack() as stack:
                for active in native_patches(root, run, configs, native) + [
                        patch.object(run_modes.subprocess, "run", side_effect=conjecturer),
                        patch.object(run_modes.commutative_laws, "assert_laws_proved",
                                     side_effect=lambda _tag, _laws, theorems, removed:
                                     laws.append((theorems, removed)))]:
                    stack.enter_context(active)
                run_modes._run_batch("FTAD", prev_tags=["Peano", "Gauss"])
                folder = run_modes._batch_theorems_folder(
                    run_modes.configuration_reader(run_modes.batch_config_path("FTAD")))
                run_modes._check_commutative_laws("FTAD", folder, [own / "compressed_out_theorems.txt"])
            self.assertEqual(folder, own)
            self.assertEqual(merges, ["FTAD"])
            self.assertTrue((own / "conjectures_FTAD.txt").is_file())
            self.assertEqual((own / "filtered_conjectures_FTAD.txt").read_text(encoding="utf-8"), "(generated)\n")
            self.assertEqual(laws, [(own / "theorems.txt", [own / "compressed_out_theorems.txt"])])
            self.assertEqual(list(shared.iterdir()), [])

    def test_theorems_folders_are_the_batches_folders_once_in_run_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            scratch_configs(configs, "FTA1", theorems_folder="fta1_theorems", raw_proof_graph_folder=None)
            set_config(configs, "Peano", theorems_folder=None, raw_proof_graph_folder="peano_raw")
            for tag in ("FTA2", "ENT1"):
                set_config(configs, tag, theorems_folder=None, raw_proof_graph_folder=None)
            with contextlib.ExitStack() as stack:
                for active in run_environment(root, run, configs):
                    stack.enter_context(active)
                tags = ["Peano", "FTA1", "FTA2", "IncubatorPeano1", "ENT1"]
                folders, raw = run_modes._theorems_folders(tags), run_modes._raw_folders(tags)
            self.assertEqual(folders, [run / "theorems", run / "fta1_theorems", run / "incubator" / "theorems"])
            self.assertEqual(raw, [run / "peano_raw", run / "raw_proof_graph", run / "incubator" / "raw_proof_graph"])


ANCHOR = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
PEANO_THEOREM = ANCHOR + "(>[7](in[7,1])(in[7,1])))"                        # in the compiled list of theorems
FTA1_THEOREM = ANCHOR + "(>[7](in[7,1])(>[8](in[8,1])(in[7,1]))))"          # in the compiled list of FTA1's folder
UNNEEDED = ANCHOR + "(>[7](in[7,1])(>[8](in[8,1])(>[9](in[9,1])(in[7,1])))))"  # in no list, cited by none
EXTERNAL = ANCHOR + "(>[7](in[7,1])(>[8](in[8,1])(in[8,1]))))"              # provided to FTA1, cited by its theorem
CELL = "(>[10](in[10,1])(in[10,1]))"


def write_main_graph(run: Path, own: Path, own_raw: Path = None) -> None:
    """Write a raw main graph of three theorems in the run's folder, and the compiled lists and externals of two folders.

    The run's `theorems` names PEANO_THEOREM as compiled; `own` names FTA1_THEOREM, and provides EXTERNAL, which the
    chapter of FTA1_THEOREM cites as a theorem. UNNEEDED is in neither list; its chapter alone has a disintegration.
    With `own_raw`, FTA1_THEOREM and its chapter are in that raw folder instead, numbered from 0 there.
    """
    raw = run / "raw_proof_graph"
    shared = run / "theorems"
    for folder in (raw, shared, own) + ((own_raw,) if own_raw else ()):
        folder.mkdir(parents=True, exist_ok=True)
    chapters = {PEANO_THEOREM: [f"{PEANO_THEOREM}\tmain\ttask formulation"],
                FTA1_THEOREM: [f"{FTA1_THEOREM}\tmain\ttask formulation", f"{EXTERNAL}\tmain\ttheorem"],
                UNNEEDED: [f"{UNNEEDED}\tmain\ttask formulation", f"{CELL}\tmain\tdisintegration\t{UNNEEDED}\tmain"]}
    layout = ([(raw, [PEANO_THEOREM, UNNEEDED]), (own_raw, [FTA1_THEOREM])] if own_raw
              else [(raw, [PEANO_THEOREM, FTA1_THEOREM, UNNEEDED])])
    for folder, theorems in layout:
        (folder / "global_theorem_list.txt").write_text(
            "".join(f"{theorem}\tsingle chapter proof\t-1\n" for theorem in theorems), encoding="utf-8")
        for index, theorem in enumerate(theorems):
            (folder / f"{index}_single_chapter_proof.txt").write_text("\n".join(chapters[theorem]) + "\n",
                                                                     encoding="utf-8")
    (shared / "compiled_theorems.txt").write_text(PEANO_THEOREM + "\n", encoding="utf-8")
    (shared / "compressed_external_theorems.txt").write_text("", encoding="utf-8")
    (own / "compiled_theorems.txt").write_text(FTA1_THEOREM + "\n", encoding="utf-8")
    (own / "compressed_external_theorems.txt").write_text(EXTERNAL + "\n", encoding="utf-8")


def book_configs(configs: Path, own_raw: str = None) -> None:
    """Scratch configs for the main book: Peano keeps the run's folders, FTA1 has `fta1_theorems` (and `own_raw`)."""
    scratch_configs(configs, "FTA1", theorems_folder="fta1_theorems", raw_proof_graph_folder=own_raw)
    set_config(configs, "Peano", theorems_folder=None, raw_proof_graph_folder=None)


def visu_config():
    """Run main's visualization configuration, which every graph of these tests is read with."""
    return run_modes.configuration_reader(SHIPPED_CONFIGS / "ConfigVisu.json")


def read_book(book: Path):
    """The book's theorem count, the tags of each chapter (sorted), and its external theorem lines."""
    theorems = (book / "global_theorem_list.txt").read_text(encoding="utf-8").splitlines()
    chapters = sorted(sorted(line.split("\t")[2] for line in path.read_text(encoding="utf-8").splitlines() if line)
                      for path in book.glob("*_single_chapter_proof.txt"))
    externals = (book / "external_theorems.txt").read_text(encoding="utf-8").splitlines()
    return len(theorems), chapters, externals


def attribute(main_tags):
    """Write what a view writes beside each main raw folder: which batch added its rows (all to its first batch)."""
    runs = {}
    for position, tag in enumerate(main_tags):
        folder = run_modes._batch_raw_folder(run_modes.configuration_reader(run_modes.batch_config_path(tag)))
        listed = folder / "global_theorem_list.txt"
        rows = len(listed.read_text(encoding="utf-8").splitlines()) if listed.is_file() and folder not in runs else 0
        runs.setdefault(folder, []).append({"batch": tag, "id": f"id-{tag}", "position": position, "rows": rows})
    for folder, entries in runs.items():
        run_modes.run_tree.write_raw_batches(folder, entries)


def book_patches():
    """The patches that leave the book's arrangement as the raw order (the tests check pruning and externals)."""
    processed = run_modes.process_proof_graphs
    return [patch.object(processed, "process_to_fixed_point",
                         side_effect=lambda ts, ss, *_, anchor_batches=None, sections=None: (ts, ss)),
            patch.object(processed, "order_main_hierarchies", side_effect=lambda ts, ss, *_: ss),
            contextlib.redirect_stdout(io.StringIO())]


class MainBookTheoremsFoldersTest(unittest.TestCase):
    """The main book prunes against the main batches' own compiled lists and reads their externals."""

    def finalize(self, root: Path, run: Path, configs: Path, main_tags: list) -> None:
        """Run the main graph's finalization on the raw graph in `run`; the steps after the book are faked."""
        config = run_modes.configuration_reader(configs / "ConfigVisu.json")
        with contextlib.ExitStack() as stack:
            for active in book_patches() + run_environment(root, run, configs) + [
                    patch.object(run_modes.lean_live, "write_main_export", return_value=None),
                    patch.object(run_modes, "_write_main_book"),
                    patch.object(run_modes.verifier, "run_verifier"),
                    patch.object(run_modes.verifier, "print_report"),
                    patch.object(run_modes.verifier, "get_totals", return_value=(0, 0))]:
                stack.enter_context(active)
            attribute(main_tags)
            self.assertEqual(run_modes._finish_full_graphs(config, True, False, main_tags=main_tags), (0, 0))

    def test_a_batch_beside_batches_of_the_shared_folder_keeps_its_theorems_and_its_externals(self):
        # Peano proves in the run's theorems folder, FTA1 in its own: the book keeps both batches' compiled
        # theorems, prunes the theorem no list names, and shows FTA1's external as one.
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            own = run / "fta1_theorems"
            book_configs(configs)
            write_main_graph(run, own)
            self.finalize(root, run, configs, ["Peano", "FTA1"])
            count, chapters, externals = read_book(run / "processed_proof_graph")
            self.assertEqual(count, 2)
            self.assertEqual(chapters, [["externally provided theorem", "task formulation"], ["task formulation"]])
            self.assertTrue(externals, "the book lists no external theorem")

    def test_a_batch_alone_in_its_own_folder_is_pruned_against_its_compiled_list(self):
        # FTA1 is the run's only main batch: the run's theorems folder has no compiled list, FTA1's folder has.
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            own = run / "fta1_theorems"
            book_configs(configs)
            write_main_graph(run, own)
            (run / "theorems" / "compiled_theorems.txt").unlink()
            self.finalize(root, run, configs, ["FTA1"])
            count, chapters, externals = read_book(run / "processed_proof_graph")
            # FTA1's chapter is in the book either way; its external must be shown as one.
            self.assertTrue(externals, "the book lists no external theorem")
            self.assertIn(["externally provided theorem", "task formulation"], chapters)
            self.assertEqual(count, 1)
            self.assertEqual(chapters, [["externally provided theorem", "task formulation"]])

    def test_the_processed_graph_reads_the_compiled_lists_and_externals_of_the_folders_it_is_given(self):
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            own = run / "fta1_theorems"
            write_main_graph(run, own)
            config = visu_config()
            raw, shared = run / "raw_proof_graph", run / "theorems"
            with contextlib.ExitStack() as stack:
                for active in book_patches() + run_environment(root, run, configs):
                    stack.enter_context(active)
                run_modes.process_proof_graphs.create_processed_proof_graph(
                    config, raw, root / "own_book", shared, batch_theorems_dirs=[own])
                run_modes.process_proof_graphs.create_processed_proof_graph(config, raw, root / "shared_book", shared)
            self.assertEqual(read_book(root / "own_book")[:2], (1, [["externally provided theorem", "task formulation"]]))
            self.assertTrue(read_book(root / "own_book")[2])
            self.assertEqual(read_book(root / "shared_book"), (1, [["task formulation"]], []))

    def test_folder_lines_are_the_stripped_lines_of_every_folder_that_has_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second, without = root / "first", root / "second", root / "without"
            for folder in (first, second, without):
                folder.mkdir()
            (first / "compiled_theorems.txt").write_text("(a)\n\n  (b)  \n", encoding="utf-8")
            (second / "compiled_theorems.txt").write_text("(b)\n(c)", encoding="utf-8")
            lines = run_modes.process_proof_graphs._folder_lines([first, without, second], "compiled_theorems.txt",
                                                                 required=False)
            self.assertEqual(lines, {"(a)", "(b)", "(c)"})
            self.assertEqual(run_modes.process_proof_graphs._folder_lines([without], "compiled_theorems.txt",
                                                                          required=False), set())
            # A run's folder has every list its set-up writes: one without it is an error.
            with self.assertRaisesRegex(AssertionError, "compiled_theorems.txt"):
                run_modes.process_proof_graphs._folder_lines([first, without], "compiled_theorems.txt", required=True)

    def test_pruning_keeps_what_the_folders_compiled_lists_need_and_removes_their_externals(self):
        rows = [[PEANO_THEOREM, "single chapter proof", "-1"], [FTA1_THEOREM, "single chapter proof", "-1"],
                [UNNEEDED, "single chapter proof", "-1"], [EXTERNAL, "single chapter proof", "-1"]]
        stacks = {"0_single_chapter_proof.txt": [[PEANO_THEOREM, "main", "task formulation"]],
                  "1_single_chapter_proof.txt": [[FTA1_THEOREM, "main", "task formulation"],
                                                 [EXTERNAL, "main", "theorem"]],
                  "2_single_chapter_proof.txt": [[UNNEEDED, "main", "task formulation"]],
                  "3_single_chapter_proof.txt": [[EXTERNAL, "main", "task formulation"]]}
        with tempfile.TemporaryDirectory() as directory:
            _root, run, _configs = scratch_project(directory)
            own = run / "fta1_theorems"
            write_main_graph(run, own)
            with contextlib.redirect_stdout(io.StringIO()):
                kept, chapters = run_modes.process_proof_graphs._prune_proof_graph(
                    rows, stacks, [run / "theorems", own], required=True)
        self.assertEqual([row[0] for row in kept], [PEANO_THEOREM, FTA1_THEOREM])
        self.assertEqual(chapters, {"0_single_chapter_proof.txt": stacks["0_single_chapter_proof.txt"],
                                    "1_single_chapter_proof.txt": stacks["1_single_chapter_proof.txt"]})

    def test_the_book_reads_the_raw_folder_of_every_main_batch(self):
        # FTA1 writes its chapters to a raw folder of its own; the book joins them after raw_proof_graph's.
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            own, own_raw = run / "fta1_theorems", run / "fta1_raw"
            book_configs(configs, own_raw="fta1_raw")
            write_main_graph(run, own, own_raw)
            self.finalize(root, run, configs, ["Peano", "FTA1"])
            count, chapters, externals = read_book(run / "processed_proof_graph")
            self.assertEqual(count, 2)
            self.assertEqual(chapters, [["externally provided theorem", "task formulation"], ["task formulation"]])
            self.assertTrue(externals, "the book lists no external theorem")

    def test_an_external_another_main_batch_proves_is_a_theorem_of_the_book(self):
        # Peano proves EXTERNAL in the run's theorems folder; FTA1's folder lists it as external. The book keeps
        # Peano's proof and FTA1's citation is a theorem citation.
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            own = run / "fta1_theorems"
            write_main_graph(run, own)
            raw, shared = run / "raw_proof_graph", run / "theorems"
            with open(raw / "global_theorem_list.txt", "a", encoding="utf-8") as f:
                f.write(f"{EXTERNAL}\tsingle chapter proof\t-1\n")
            (raw / "3_single_chapter_proof.txt").write_text(f"{EXTERNAL}\tmain\ttask formulation\n",
                                                            encoding="utf-8")
            (shared / "compiled_theorems.txt").write_text(f"{PEANO_THEOREM}\n{EXTERNAL}\n", encoding="utf-8")
            config = visu_config()
            with contextlib.ExitStack() as stack:
                for active in book_patches() + run_environment(root, run, configs):
                    stack.enter_context(active)
                run_modes.process_proof_graphs.create_processed_proof_graph(
                    config, raw, root / "book", shared, batch_theorems_dirs=[shared, own])
            self.assertEqual(read_book(root / "book"),
                             (3, [["task formulation"], ["task formulation"], ["task formulation", "theorem"]], []))

    def test_two_folders_listing_each_others_theorems_as_external_assert(self):
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            own = run / "fta1_theorems"
            write_main_graph(run, own)
            raw, shared = run / "raw_proof_graph", run / "theorems"
            (shared / "compressed_external_theorems.txt").write_text(FTA1_THEOREM + "\n", encoding="utf-8")
            (own / "compressed_external_theorems.txt").write_text(PEANO_THEOREM + "\n", encoding="utf-8")
            config = visu_config()
            with contextlib.ExitStack() as stack:
                for active in book_patches() + run_environment(root, run, configs):
                    stack.enter_context(active)
                with self.assertRaisesRegex(AssertionError, "external"):
                    run_modes.process_proof_graphs.create_processed_proof_graph(
                        config, raw, root / "book", shared, batch_theorems_dirs=[shared, own])

    def test_a_main_batch_folder_without_its_compiled_list_asserts(self):
        # The set-up writes every run folder's compiled list; a missing one is an error, not a graph left unpruned.
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            own = run / "fta1_theorems"
            write_main_graph(run, own)
            raw, shared = run / "raw_proof_graph", run / "theorems"
            (shared / "compiled_theorems.txt").unlink()
            config = visu_config()
            with contextlib.ExitStack() as stack:
                for active in book_patches() + run_environment(root, run, configs):
                    stack.enter_context(active)
                with self.assertRaisesRegex(AssertionError, "compiled_theorems.txt"):
                    run_modes.process_proof_graphs.create_processed_proof_graph(
                        config, raw, root / "book", shared, batch_theorems_dirs=[shared, own])

    def test_graph_externals_leave_out_what_another_folder_compiles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first", root / "second"
            # The second folder was given (a), which the first proves: (a) is no external of the graph.
            for folder, compiled, externals in ((first, "(a)\n", "(x)\n"), (second, "(b)\n", "(y)\n(a)\n")):
                folder.mkdir()
                (folder / "compiled_theorems.txt").write_text(compiled, encoding="utf-8")
                (folder / "compressed_external_theorems.txt").write_text(externals, encoding="utf-8")
            (second / "precompiled_external_theorems.txt").write_text("(z)\n", encoding="utf-8")
            externals = run_modes.process_proof_graphs._graph_externals
            self.assertEqual(externals([first, second], required=True, twins=False), {"(x)", "(y)"})
            self.assertEqual(externals([first, second], required=True, twins=True), {"(x)", "(y)", "(z)"})
            self.assertEqual(externals([second], required=True, twins=False), {"(y)", "(a)"})
            (first / "compressed_external_theorems.txt").write_text("(b)\n", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "each list a theorem the other proves as external"):
                externals([first, second], required=True, twins=False)

    def test_raw_folders_are_joined_in_run_order_with_their_chapters_renumbered(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first", root / "second"
            for folder in (first, second):
                folder.mkdir()
            (first / "global_theorem_list.txt").write_text(
                "(a)\tinduction\tx\n(b)\tsingle chapter proof\t-1\n", encoding="utf-8")
            for name in ("0_induction_typing", "1_check_zero", "2_check_induction_condition",
                         "3_single_chapter_proof"):
                (first / f"{name}.txt").write_text(f"{name}\tmain\ttask formulation\n", encoding="utf-8")
            (second / "global_theorem_list.txt").write_text("(c)\tsingle chapter proof\t-1\n", encoding="utf-8")
            (second / "0_single_chapter_proof.txt").write_text("second\tmain\ttask formulation\n", encoding="utf-8")
            load = lambda folders: run_modes.process_proof_graphs._load_raw_graph(folders, required=False)
            theorems, stacks, attribution = load([first, second])
            self.assertIsNone(attribution)
            self.assertEqual([row[0] for row in theorems], ["(a)", "(b)", "(c)"])
            self.assertEqual(stacks["4_single_chapter_proof.txt"], [["second", "main", "task formulation"]])
            self.assertEqual(stacks["3_single_chapter_proof.txt"], [["3_single_chapter_proof", "main", "task formulation"]])
            self.assertEqual(sorted(stacks), sorted(["0_induction_typing.txt", "1_check_zero.txt",
                                                     "2_check_induction_condition.txt", "3_single_chapter_proof.txt",
                                                     "4_single_chapter_proof.txt"]))
            self.assertEqual(load([second]), ([["(c)", "single chapter proof", "-1"]],
                                              {"0_single_chapter_proof.txt": [["second", "main", "task formulation"]]}, None))
            # A chapter file no theorem of its folder's list names cannot be renumbered.
            (second / "7_single_chapter_proof.txt").write_text("stray\tmain\ttask formulation\n", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "7_single_chapter_proof.txt"):
                load([first, second])


def write_registries(tag: str) -> None:
    """Write the registries and compilation states a native batch leaves below the output root."""
    binaries = run_modes.output_folder("GL_binaries")
    binaries.mkdir(parents=True, exist_ok=True)
    for name in (f"GL_binary_{tag}.json", "GL_binary_shared.json"):
        (binaries / name).write_text("{}\n", encoding="utf-8")
    for name in (f"GL_compilation_state_{tag}.json", "GL_compilation_state_shared.json"):
        (binaries / name).write_text(json.dumps(ZERO_STATE) + "\n", encoding="utf-8")


def run_patches(root: Path, run: Path, configs: Path, run_batch, commands: list, incubator: bool = False):
    """The patches under which `full_run` runs every batch in its own subfolder with a stand-in native batch.

    The composition of each batch's input, its subfolder and its build record are real. `run_batch(tag, **options)`
    stands in for `_run_batch`, with the batch's subfolder as the output root; the batch's registries are written
    after it. The native `--mirror-externals` call is recorded in `commands`; the law check and the finalization
    are faked.
    """
    def batch(tag, **options):
        run_batch(tag, **options)
        write_registries(tag)

    return run_environment(root, run, configs) + [
        patch.object(run_modes, "CLEAN_RUN", True),
        patch.object(run_modes, "RUN_INCUBATOR", incubator),
        patch.object(run_modes, "RUN_MAIN_PATH", True),
        patch.object(run_modes, "_find_gl_quick_exe", return_value=root / "gl_quick.exe"),
        patch.object(run_modes.subprocess, "run", side_effect=lambda command, **_: commands.append(command)),
        patch.object(run_modes, "convert_incubator_theorems"),
        patch.object(run_modes.process_proof_graphs, "create_processed_theorem_list"),
        patch.object(run_modes, "_run_batch", side_effect=batch),
        patch.object(run_modes, "_check_commutative_laws"),
        # The native compile of supplied conjectures (D-687) is not under test here: the scratch configs
        # name conjectures files they do not write (tests/test_supplied_conjectures.py covers the check).
        patch.object(run_modes, "check_supplied_batches"),
        patch.object(run_modes, "_finalize_path", return_value=(0, 0)),
        patch.object(run_modes, "verify_run_hardware", return_value=0),
        contextlib.redirect_stdout(io.StringIO())]


class RunFoldersTest(unittest.TestCase):
    """A run checks every folder its batches name; each batch receives and migrates its folders in its subfolder."""

    def full_run(self, root, run, configs, batches, run_batch=None, incubator=False):
        """Run `full_run` on the batches; return the recorded `_run_batch` calls and native commands."""
        calls, commands = [], []
        record = run_batch or (lambda tag, **kwargs: None)
        with contextlib.ExitStack() as stack:
            for active in run_patches(root, run, configs, lambda tag, **kwargs: calls.append((tag, kwargs)) or
                                      record(tag, **kwargs), commands, incubator):
                stack.enter_context(active)
            run_modes.full_run(batches=chain(*batches))
        return calls, commands

    def test_every_batch_receives_its_folders_in_its_subfolder(self):
        # The registry migration after a batch rewrites the lists in the folders the batch names, in its subfolder.
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            own, own_raw = run / "Peano" / "peano_theorems", run / "Peano" / "peano_raw"
            scratch_configs(configs, "Peano", theorems_folder="peano_theorems", raw_proof_graph_folder="peano_raw")
            calls, _commands = self.full_run(root, run, configs, ["Peano"])
            self.assertEqual([tag for tag, _kwargs in calls], ["Peano"])
            self.assertEqual(calls[0][1]["run_folders"], [own, own_raw])
            self.assertTrue((run / "Peano" / "batch.json").is_file())

    def test_a_batch_migrates_the_folders_of_the_run(self):
        # The migration runs in the run's folder, the output root, and rewrites the folders the run names too.
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            own = run / "fta1_theorems"
            own.mkdir(parents=True)
            scratch_configs(configs, "FTA1", theorems_folder="fta1_theorems", generate_conjectures=False)
            migrated = []
            with contextlib.ExitStack() as stack:
                for active in native_patches(root, run, configs, lambda tag: None) + [
                        patch.object(run_modes.compilation_state, "migrate_batch",
                                     side_effect=lambda output_dir, tag, **kwargs:
                                     migrated.append((output_dir, tag, kwargs)) or {"retired": 0, "rewritten_files": 0}),
                        patch.object(run_modes, "_prepare_batch_conjectures"),
                        patch.object(run_modes.subprocess, "run")]:
                    stack.enter_context(active)
                run_modes._run_batch("FTA1", prev_tags=[], add_cross_anchor=False, run_folders=[own, run / "raw"])
            self.assertEqual(migrated, [(run, "FTA1", {"folders": [own, run / "raw"]})])

    def assert_refused_at_start(self, batches, message, **settings_by_tag):
        """The run stops before it makes any folder or runs any batch when a batch's folders cannot be used."""
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            first = next(iter(settings_by_tag))
            scratch_configs(configs, first, **settings_by_tag[first])
            for tag, settings in list(settings_by_tag.items())[1:]:
                set_config(configs, tag, **settings)
            calls = []
            with contextlib.ExitStack() as stack:
                for active in run_patches(root, run, configs, lambda tag, **kwargs: calls.append(tag), [], True):
                    stack.enter_context(active)
                with self.assertRaisesRegex(AssertionError, message):
                    run_modes.full_run(batches=chain(*batches))
            self.assertEqual(calls, [])
            self.assertEqual([path.name for path in run.iterdir()], ["configs"], "the run made a folder first")

    def test_the_folder_check_names_every_problem_of_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            scratch_configs(configs, "IncubatorPeano1", theorems_folder="incubator_other")
            set_config(configs, "FTA1", raw_proof_graph_folder="fta1_raw")
            set_config(configs, "Gauss", theorems_folder="incubator/theorems")
            with contextlib.ExitStack() as stack:
                for active in run_environment(root, run, configs):
                    stack.enter_context(active)
                run_modes._check_run_folders(["Peano", "FTA1"])   # a main batch may name a folder of its own
                with self.assertRaisesRegex(AssertionError, "IncubatorPeano1: an incubator batch .*; "
                                                            "Gauss: incubator/theorems is the incubator batches'"):
                    run_modes._check_run_folders(["IncubatorPeano1", "Peano", "Gauss", "FTA1"])

    def test_a_background_folder_stops_the_run_at_its_start(self):
        self.assert_refused_at_start(["IncubatorPeano1", "IncubatorPeano2", "Peano"],
                                     "IncubatorPeano2: a background theorems folder",
                                     IncubatorPeano2={"background_theorems_folder": "theorems"})

    def test_an_anchor_that_extends_no_earlier_one_gets_no_connection(self):
        # Peano's anchor has six arguments, Gauss's eight: Peano cannot state Gauss's anchor. Unrelated theories may
        # share a run; the batch then builds on no theorem of the other.
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root, run, configs = scratch_project(directory)
            copy_configs(configs)
            with contextlib.ExitStack() as stack:
                for active in run_environment(root, run, configs):
                    stack.enter_context(active)
                self.assertIsNone(run_modes.generate_anchor_connection("Peano", "Gauss", theorems_dir=run))
                self.assertFalse((run / "conjectures.txt").exists())
                self.assertIsNone(run_modes.generate_anchor_connection("Gauss", "Peano", theorems_dir=run))
                self.assertIn("(AnchorPeano[", (run / "conjectures.txt").read_text(encoding="utf-8"))

    def test_an_incubator_folder_of_its_own_stops_the_run_at_its_start(self):
        self.assert_refused_at_start(["IncubatorPeano1", "IncubatorPeano2", "Peano"],
                                     "IncubatorPeano2: an incubator batch keeps its theorems in",
                                     IncubatorPeano2={"theorems_folder": "incubator_other"})
        self.assert_refused_at_start(["IncubatorPeano1", "IncubatorPeano2", "Peano"],
                                     "IncubatorPeano1: an incubator batch writes its proof chapters to",
                                     IncubatorPeano1={"raw_proof_graph_folder": None})

    def test_a_main_batch_in_an_incubator_folder_stops_the_run_at_its_start(self):
        self.assert_refused_at_start(["IncubatorPeano1", "IncubatorPeano2", "Peano"],
                                     "Peano: incubator/theorems is the incubator batches'",
                                     Peano={"theorems_folder": "incubator/theorems"})
        self.assert_refused_at_start(["IncubatorPeano1", "IncubatorPeano2", "Peano"],
                                     "Peano: incubator/raw_proof_graph is the incubator batches'",
                                     Peano={"raw_proof_graph_folder": "incubator/raw_proof_graph"})

    def test_an_incubator_receives_the_compiled_lists_of_the_main_batches_before_it(self):
        # Peano proves in a folder of its own; the Gauss incubators start from its compiled list.
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            scratch_configs(configs, "Peano", theorems_folder="peano_theorems")
            seen = {}

            def run_batch(tag, **kwargs):
                if tag == "Peano":
                    (run_modes.output_folder("peano_theorems") / "compiled_theorems.txt").write_text(
                        "(Peano's theorem)\n", encoding="utf-8")
                if tag == "IncubatorGauss1":
                    seen[tag] = (run_modes.output_folder("incubator/theorems") /
                                 "externally_provided_theorems.txt").read_text(encoding="utf-8")

            _calls, commands = self.full_run(root, run, configs, [
                "IncubatorPeano1", "IncubatorPeano2", "Peano", "IncubatorGauss1", "IncubatorGauss2", "IncubatorGauss3",
                "Gauss"], run_batch, incubator=True)
            self.assertEqual(seen, {"IncubatorGauss1": "(Peano's theorem)\n"})
            # The externals with their mirrors are rebuilt in the incubator's own subfolder.
            incubator = run / "IncubatorGauss1" / "incubator" / "theorems"
            self.assertEqual([command[1:] for command in commands], [["--mirror-externals", str(incubator)]])
            self.assertEqual((incubator / "externally_provided_theorems.txt").read_text(encoding="utf-8"),
                             "(Peano's theorem)\n")

    def test_an_incubator_receives_the_compiled_lists_of_every_main_batch_before_it(self):
        # Peano and Peano2 (a folder of its own) form one group; the Gauss incubator starts from both lists.
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            scratch_configs(configs, "Peano", theorems_folder=None)
            shutil.copyfile(configs / "ConfigPeano.json", configs / "ConfigPeano2.json")
            set_config(configs, "Peano2", theorems_folder="peano2")
            seen = {}

            def run_batch(tag, **kwargs):
                if tag in ("Peano", "Peano2"):
                    folder = run_modes.output_folder("theorems" if tag == "Peano" else "peano2")
                    (folder / "compiled_theorems.txt").write_text(f"({tag}'s theorem)\n", encoding="utf-8")
                if tag == "IncubatorGauss1":
                    seen[tag] = (run_modes.output_folder("incubator/theorems") /
                                 "externally_provided_theorems.txt").read_text(encoding="utf-8")

            calls, _commands = self.full_run(root, run, configs, ["IncubatorPeano1", "Peano", "Peano2",
                                                                  "IncubatorGauss1", "Gauss"], run_batch, incubator=True)
            self.assertEqual(seen, {"IncubatorGauss1": "(Peano's theorem)\n(Peano2's theorem)\n"})
            # The anchor connections still go to each group's first main batch.
            self.assertEqual(next(kwargs for tag, kwargs in calls if tag == "Gauss")["prev_tags"], ["Peano"])

    def test_one_folder_spelled_twice_is_one_folder_of_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root, run, configs = scratch_project(directory)
            scratch_configs(configs, "Gauss", theorems_folder="./theorems", raw_proof_graph_folder="./raw_proof_graph/")
            set_config(configs, "Peano", theorems_folder=None, raw_proof_graph_folder=None)
            with contextlib.ExitStack() as stack:
                for active in run_environment(root, run, configs):
                    stack.enter_context(active)
                tags = ["Peano", "Gauss"]
                self.assertEqual(run_modes._theorems_folders(tags), [run / "theorems"])
                self.assertEqual(run_modes._raw_folders(tags), [run / "raw_proof_graph"])
        self.assertEqual(batch_folders.resolved(run, "raw_proof_graph/../raw_proof_graph", "raw_proof_graph"),
                         batch_folders.resolved(run, None, "raw_proof_graph"))
        self.assertEqual(batch_folders.resolved(run, str(run / "x"), "theorems"), (run / "x").resolve())

    def test_a_raw_folder_that_is_no_folder_of_its_own_stops_the_run_and_empties_nothing(self):
        inside = "is no folder of its own inside the run's folder"
        for raw, message in ((".", f"Peano: its raw proof-graph folder \\. {inside}"),
                             ("..", f"Peano: its raw proof-graph folder \\.\\. {inside}"),
                             ("theorems", "Peano: its raw proof-graph folder theorems is the run's theorems")):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as directory:
                root, run, configs = scratch_project(directory)
                (run / "theorems").mkdir(parents=True)
                (root / "keep.txt").write_text("the user's\n", encoding="utf-8")
                (run / "keep.txt").write_text("the user's\n", encoding="utf-8")
                (run / "theorems" / "externally_provided_theorems.txt").write_text("(the user's)\n",
                                                                                   encoding="utf-8")
                scratch_configs(configs, "Peano", raw_proof_graph_folder=raw)
                with contextlib.ExitStack() as stack:
                    for active in run_patches(root, run, configs, lambda tag, **kwargs: None, []):
                        stack.enter_context(active)
                    with self.assertRaisesRegex(AssertionError, message):
                        run_modes.full_run(batches=chain("Peano"))
                self.assertTrue((root / "keep.txt").is_file() and (run / "keep.txt").is_file())
                self.assertTrue((configs / "ConfigPeano.json").is_file())
                self.assertEqual((run / "theorems" / "externally_provided_theorems.txt").read_text(
                    encoding="utf-8"), "(the user's)\n")

    def test_run_folder_problems_keep_every_batch_folder_dedicated(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as elsewhere:
            run = Path(directory).resolve() / "run"
            definitions, configs = run / "definitions", run / "configs"

            def problems(theorems, raw):
                return batch_folders.run_folder_problems(run, [("Peano", theorems, raw)], [definitions], [configs])

            self.assertEqual(problems(None, None), [])
            self.assertEqual(problems("peano_theorems", "peano_raw"), [])
            inside = "is no folder of its own inside the run's folder"
            refused = {".": inside, "..": inside, elsewhere: inside,
                       "definitions": "the run's MPL folder", "definitions/sub": "the run's MPL folder",
                       "configs": "the run's config folder", "GL_binaries": "the compiled registries",
                       "simple_facts": "the simple facts", "books": "the proof books",
                       "processed_proof_graph": "the main proof book",
                       "incubator/processed_proof_graph": "the incubator proof book"}
            for folder, reason in refused.items():
                with self.subTest(folder=folder):
                    self.assertTrue(any(reason in problem for problem in problems("peano_theorems", folder)),
                                    problems("peano_theorems", folder))
                    self.assertTrue(any(reason in problem for problem in problems(folder, "peano_raw")),
                                    problems(folder, "peano_raw"))
            # One folder holds theorem lists or proof chapters, never both, and no batch folder lies in another.
            self.assertTrue(problems("peano", "peano"))
            self.assertTrue(problems(None, "theorems"))
            self.assertTrue(problems("peano", "peano/raw"))
            self.assertTrue(problems("peano/theorems", "peano"))
            two = batch_folders.run_folder_problems(run, [("Peano", "a", "b"), ("Gauss", "b", None)],
                                                    [definitions], [configs])
            self.assertTrue(any(problem.startswith("Gauss: its theorems folder b is Peano's raw") for problem in two),
                            two)

    def test_a_run_raw_folder_without_its_theorem_list_asserts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first", root / "second"
            for folder in (first, second):
                folder.mkdir()
            (first / "global_theorem_list.txt").write_text("(a)\tsingle chapter proof\t-1\n", encoding="utf-8")
            (first / "0_single_chapter_proof.txt").write_text("(a)\tmain\ttask formulation\n", encoding="utf-8")
            load = run_modes.process_proof_graphs._load_raw_graph
            self.assertEqual(len(load([first, second], required=False)[0]), 1)
            run_modes.run_tree.write_raw_batches(first, [{"batch": "A", "id": "a", "position": 0, "rows": 1}])
            with self.assertRaisesRegex(AssertionError, "global_theorem_list.txt"):
                load([first, second], required=True)

    def test_an_unknown_method_chapter_has_the_writer_name(self):
        # proof_graph_writer.cpp writes an unknown method's chapter as <n>_unknown.txt.
        names = run_modes.process_proof_graphs._build_fname_list([["(a)", "frobnicate", "-1"],
                                                                  ["(b)", "single chapter proof", "-1"]])
        self.assertEqual(names, [["0_unknown.txt"], ["1_single_chapter_proof.txt"]])

    def test_an_anchor_connection_into_a_missing_folder_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root, run, configs = scratch_project(directory)
            copy_configs(configs)
            with contextlib.ExitStack() as stack:
                for active in run_environment(root, run, configs):
                    stack.enter_context(active)
                with self.assertRaises(OSError):
                    run_modes.generate_anchor_connection("Gauss", "Peano", theorems_dir=run / "missing")

    def test_the_orphan_external_note_names_a_batch_theorems_folder(self):
        # The proof page explains an external without a proof graph; its externals file is a batch's.
        import inspect
        import generate_full_proof_graph
        page = inspect.getsource(generate_full_proof_graph._generate_proof_graph_pages)
        self.assertNotIn("files/theorems/externally_provided_theorems.txt", page)
        self.assertIn("externally_provided_theorems.txt of a batch's theorems folder", page)

    def test_folder_problems_name_the_folders_a_run_cannot_use(self):
        problems = batch_folders.folder_problems
        incubator = ("incubator/theorems", "incubator/raw_proof_graph")
        self.assertEqual(problems("IncubatorPeano1", *incubator, None), [])
        self.assertEqual(problems("IncubatorPeano1", "./incubator/theorems/", "incubator/raw_proof_graph", None), [])
        self.assertEqual(len(problems("IncubatorPeano1", "other", None, None)), 2)
        self.assertEqual(problems("Peano", None, None, None), [])
        self.assertEqual(problems("Peano", "elsewhere", "peano_raw", None), [])
        self.assertEqual(len(problems("Peano", *incubator, None)), 2)
        # No proof book reads a background theorems folder.
        for tag in ("Peano", "IncubatorPeano1"):
            folders = incubator if tag.startswith("Incubator") else (None, None)
            background = problems(tag, *folders, "theorems")
            self.assertEqual(len(background), 1)
            self.assertTrue(background[0].startswith(f"{tag}: a background theorems folder"), background)


if __name__ == "__main__":
    unittest.main()
