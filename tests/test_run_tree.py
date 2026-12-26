# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A run's folder as a tree of batch subfolders (`run_tree`).

Every test works in a scratch project below a temporary folder: a run's folder
with its compiled configs and an MPL folder. A batch "runs" by the module's own
steps around a stand-in for the native batch: its input is composed from its
precursors' subfolders (`materialize`), the stand-in writes what the batch
would write, and only the batch's own outputs stay (`reduce_outputs`) with its
build record (`write_record`). No native process runs.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import compilation_state
import run_tree

ZERO_STATE = {"schema": 1, "next_counters": dict.fromkeys(compilation_state.CATEGORIES, 0), "replacements": {}}
ATOMS = {name: {"category": "atomic", "elements": [""], "arity": arity,
                "signature": f"({name}[{','.join(f'u_{i}' for i in range(1, arity + 1))}])"}
         for name, arity in (("in", 2), ("in3", 4))}
NUMBERED = {"category": "existence", "arity": 4, "signature": "(existence16[u_1,u_2,u_3,u_4])", "definedSet": "",
            "elements": ["(in[1,u_1])", "(in3[u_2,1,u_3,u_4])"]}
NAMED = {"category": "existence", "arity": 4, "signature": "(preorder[u_1,u_2,u_3,u_4])", "definedSet": "",
         "elements": ["(in[1,u_1])", "(in3[u_3,1,u_4,u_2])"]}
# A definition of F's own registry that names the compact F retires: F's migration rewrites it.
HOLDER = {"category": "and", "arity": 4, "signature": "(holder[u_1,u_2,u_3,u_4])",
          "elements": ["(existence16[u_1,u_3,u_4,u_2])"]}
RETIRING_STATE = {"schema": 1, "next_counters": dict(ZERO_STATE["next_counters"], existence=30),
                  "replacements": {"existence16": {"target": "preorder", "arguments": [1, 4, 2, 3]}}}


def write(path: Path, data) -> Path:
    """Write bytes, text or a JSON object to a file, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, dict):
        data = json.dumps(data, indent=2, sort_keys=True) + "\n"
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


class Scratch:
    """A scratch project with run `demo`: its configs, an MPL folder and the run's batch subfolders."""

    def __init__(self, root: Path):
        self.root = root
        self.run = root / "files/runs/demo"
        self.configs = self.run / "configs"
        self.definitions = root / "files/definitions"
        write(self.definitions / "peano.mpl", "(peano[a]) :=\n(in[a,a])\n")
        write(self.definitions / "fta.conjectures", "(source)\n")
        write(self.configs / "ConfigVisu.json", "{}\n")

    def config(self, tag, **settings):
        """Write `Config<tag>.json`; `prover` holds prover parameters, every other key is a top-level setting."""
        prover = settings.pop("prover", {})
        write(self.configs / f"Config{tag}.json", {"anchor_name": "AnchorDemo", "definitions_dir": str(self.definitions),
                                                    "prover_parameters": prover, **settings})

    def run_batch(self, tag, precursors, native, **settings):
        """Run one batch the way `run_modes._run_unit` does, with `native(root, layout)` standing in for its steps."""
        self.config(tag, **settings)
        materialized = run_tree.materialize(self.run, tag, precursors, self.configs)
        root = run_tree.batch_dir(self.run, tag)
        native(root, materialized)
        run_tree.reduce_outputs(self.run, tag, materialized)
        return run_tree.write_record(self.run, tag, precursors, materialized, self.configs)


def registries(root: Path, tag: str, registry=None, state=None) -> None:
    """Write what the native export, the migration and the merge leave in a batch's `GL_binaries`."""
    registry = ATOMS if registry is None else registry
    state = ZERO_STATE if state is None else state
    for name in (f"GL_binary_{tag}.json", "GL_binary_shared.json"):
        write(root / "GL_binaries" / name, registry)
    for name in (f"GL_compilation_state_{tag}.json", "GL_compilation_state_shared.json"):
        write(root / "GL_binaries" / name, state)


def chapters(root: Path, rows: list, folder="raw_proof_graph") -> None:
    """Write a batch's own raw folder: its theorem list and one single-chapter proof per row, numbered from 0."""
    for index, row in enumerate(rows):
        write(root / folder / f"{index}_single_chapter_proof.txt", f"{row}\tmain\ttask formulation\n")
    write(root / folder / "global_theorem_list.txt", "".join(f"{row}\tsingle chapter proof\t-1\n" for row in rows))


def appending(*rows, compiled=True):
    """A stand-in batch that appends rows to its pool (theorems.txt and, with `compiled`, compiled_theorems.txt)."""
    def native(root, layout):
        folder = root / layout["theorems_folder"]
        for name in ("theorems.txt",) + (("compiled_theorems.txt",) if compiled else ()):
            with open(folder / name, "ab") as output:
                output.write("".join(f"{row}\n" for row in rows).encode("utf-8"))
        registries(root, root.name)
        chapters(root, list(rows))
    return native


def rewriting(*rows):
    """A stand-in compressing batch that rewrites its pool to `rows`."""
    def native(root, layout):
        folder = root / layout["theorems_folder"]
        for name in ("theorems.txt", "compiled_theorems.txt"):
            write(folder / name, "".join(f"{row}\n" for row in rows))
        registries(root, root.name)
        chapters(root, list(rows))
    return native


class TreeTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.scratch = Scratch(Path(self.temporary.name).resolve())
        patcher = patch.object(run_tree, "PROJECT_ROOT", self.scratch.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def own(self, tag, relative):
        """The bytes a batch's subfolder holds at `relative`."""
        return (run_tree.batch_dir(self.scratch.run, tag) / relative).read_bytes()


def chain(*names):
    """The batches of a linear run: each batch's parent is the batch before it."""
    return [dict({"name": name, "config": name}, **({"parent": names[k - 1]} if k else {}))
            for k, name in enumerate(names)]


# The example tree: the common part P, G, F forks after F into the branches E (a tip) and H, whose batch X is a tip.
FORK = chain("P", "G", "F") + [{"name": "H", "config": "H", "parent": "F"}, {"name": "X", "config": "F", "parent": "H"},
                               {"name": "E", "config": "E", "parent": "F", "shortcut_batches": 2}]


class TreeOrderTest(unittest.TestCase):
    """The run file's batches as a tree: order, precursors, paths, tips and the shortcut's branch and count."""

    def test_a_linear_run_has_the_batches_before_as_precursors(self):
        self.assertEqual(run_tree.precursors(chain("A", "B", "C")), {"A": [], "B": ["A"], "C": ["A", "B"]})
        self.assertEqual(run_tree.tree_order(chain("A", "B", "C")), ["A", "B", "C"])
        self.assertEqual(run_tree.tips(chain("A", "B", "C")), ["C"])

    def test_every_batch_has_its_children_in_the_run_files_order(self):
        batches = [{"name": "R", "config": "R"}, {"name": "B", "config": "B", "parent": "R"},
                   {"name": "A", "config": "A", "parent": "R"}, {"name": "C", "config": "C", "parent": "A"}]
        self.assertEqual(run_tree._children(batches), {"R": ["B", "A"], "B": [], "A": ["C"], "C": []})
        self.assertEqual(run_tree._children([]), {})

    def test_the_tree_order_is_depth_first_with_siblings_in_list_order(self):
        self.assertEqual(run_tree.tree_order(FORK), ["P", "G", "F", "H", "X", "E"])
        self.assertEqual(run_tree.tips(FORK), ["X", "E"])
        self.assertEqual(run_tree.precursors(FORK)["X"], ["P", "G", "F", "H"])
        self.assertEqual(run_tree.precursors(FORK)["E"], ["P", "G", "F"])
        self.assertEqual(run_tree.root_path(FORK, "E"), ["P", "G", "F", "E"])
        swapped = FORK[:3] + FORK[5:] + FORK[3:5]   # E before H in the run file: E runs first
        self.assertEqual(run_tree.tree_order(swapped), ["P", "G", "F", "E", "H", "X"])
        self.assertEqual(run_tree.tree_order([]), [])

    def test_a_batch_set_that_is_no_tree_asserts_with_the_pages_message(self):
        cases = {"used twice": chain("A", "B") + [{"name": "A", "config": "A"}],
                 "no batch of the run": chain("A") + [{"name": "B", "config": "B", "parent": "Z"}],
                 "its own parent": [{"name": "A", "config": "A", "parent": "A"}],
                 "have no parent": chain("A") + [{"name": "B", "config": "B"}],
                 "form a cycle": [{"name": "A", "config": "A", "parent": "B"}, {"name": "B", "config": "B", "parent": "A"}],
                 "lies below the root": chain("R") + [{"name": "A", "config": "A", "parent": "B"},
                                                      {"name": "B", "config": "B", "parent": "A"}],
                 "has no name": [{"config": "A"}]}
        for message, batches in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(AssertionError, message):
                run_tree.tree_order(batches)
        with self.assertRaisesRegex(AssertionError, "no batch Z"):
            run_tree.root_path(FORK, "Z")

    def test_each_tip_has_its_shortcut_count(self):
        self.assertEqual(run_tree.shortcut_count(FORK, "E"), 2)
        self.assertEqual(run_tree.shortcut_count(FORK, "X"), 1)
        with self.assertRaisesRegex(AssertionError, "no tip"):
            run_tree.shortcut_count(FORK, "F")
        too_many = [dict(batch, shortcut_batches=5) if batch["name"] == "E" else batch for batch in FORK]
        with self.assertRaisesRegex(AssertionError, "1 to 4 last batches"):
            run_tree.shortcut_count(too_many, "E")

    def test_the_shortcut_runs_the_named_branch_or_the_only_one(self):
        self.assertEqual(run_tree.shortcut_branch(FORK, "X"), "X")
        self.assertEqual(run_tree.shortcut_branch(chain("A", "B"), None), "B")
        with self.assertRaisesRegex(AssertionError, "2 branches, ending at X, E"):
            run_tree.shortcut_branch(FORK, None)
        with self.assertRaisesRegex(AssertionError, "--branch H"):
            run_tree.shortcut_branch(FORK, "H")


class LayoutTest(TreeTest):

    def test_folders_of_the_run(self):
        run = self.scratch.run
        self.assertEqual(run_tree.batch_dir(run, "Peano"), run / "Peano")
        self.assertEqual(run_tree.view_dir(run, "ENT1"), run / "proof_graphs" / "ENT1")
        self.assertEqual(run_tree.book_dir(run, "ENT2"), run / "books" / "ENT2")
        self.assertEqual(run_tree.books_dir(run), run / "books")
        self.assertEqual(run_tree.library_file(run), run / "books" / "index.html")
        self.assertEqual(run_tree.book_dir(run, "ENT2", "incubator"), run / "books" / "ENT2" / "incubator")
        self.assertEqual(run_tree.book_dirs(run, "ENT2"), {"main": run / "books" / "ENT2",
                                                           "incubator": run / "books" / "ENT2" / "incubator"})
        for bad_tip in ("", ".", "..", "a/b", "a\\b"):
            with self.subTest(bad_tip=bad_tip), self.assertRaises(AssertionError):
                run_tree.book_dir(run, bad_tip)
        for name in ("books", "configs", "Proof_Graphs", "BOOKS", ""):
            with self.subTest(name=name), self.assertRaises(AssertionError):
                run_tree.batch_dir(run, name)
        batches = [{"name": "A", "config": "A"}, {"name": "B", "config": "B", "parent": "A", "book_title": " Custom Title "},
                   {"name": "C", "config": "C", "parent": "A"}]
        self.assertEqual(run_tree.book_title(batches, "B"), "Custom Title")
        self.assertEqual(run_tree.book_title(batches, "C"), "C")
        with self.assertRaisesRegex(AssertionError, "A is no tip"):
            run_tree.book_title(batches, "A")
        bad_title = [{"name": "A", "config": "A", "book_title": "   "}]
        with self.assertRaisesRegex(AssertionError, "non-empty text"):
            run_tree.book_title(bad_title, "A")

    def test_folder_names_are_one_spelling(self):
        self.assertEqual(run_tree.folder_name("./theorems/"), "theorems")
        self.assertEqual(run_tree.folder_name("incubator\\theorems"), "incubator/theorems")
        for value in ("", "/x", "C:/x", "../x", "a/../../x"):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                run_tree.folder_name(value)

    def test_the_layout_mirrors_the_native_compression_switches(self):
        cases = {(): "rewrite", ("skip_compression",): "append", ("incubator_mode",): "append",
                 ("ban_disintegration",): "append"}
        for switches, mode in cases.items():
            self.scratch.config("B", prover={key: True for key in switches})
            with self.subTest(switches=switches):
                self.assertEqual(run_tree.batch_layout(self.scratch.configs, "B"),
                                 {"theorems_folder": "theorems", "raw_folder": "raw_proof_graph", "generates": True,
                                  "pool_mode": mode})
        self.scratch.config("B", theorems_folder="incubator/theorems", raw_proof_graph_folder="./incubator/raw/",
                            generate_conjectures=False, prover={"skip_compression": False})
        self.assertEqual(run_tree.batch_layout(self.scratch.configs, "B"),
                         {"theorems_folder": "incubator/theorems", "raw_folder": "incubator/raw", "generates": False,
                          "pool_mode": "rewrite"})
        self.scratch.config("B", prover={"skip_compression": "yes"})
        with self.assertRaisesRegex(AssertionError, "compression switch"):
            run_tree.batch_layout(self.scratch.configs, "B")

    def test_the_view_of_the_first_branch(self):
        run = self.scratch.run
        fork = [{"name": "Peano", "config": "Peano"}, {"name": "ENT1", "config": "ENT1", "parent": "Peano"},
                {"name": "HWD1", "config": "HWD1", "parent": "Peano"}]
        with self.assertRaisesRegex(AssertionError, "holds no view"):
            run_tree.first_view(run, fork)
        (run / "proof_graphs" / "HWD1").mkdir(parents=True)
        with self.assertRaisesRegex(AssertionError, "ENT1 does not exist .*holds HWD1"):
            run_tree.first_view(run, fork)
        (run / "proof_graphs" / "ENT1").mkdir()
        self.assertEqual(run_tree.first_view(run, fork), run / "proof_graphs" / "ENT1")
        self.assertEqual(run_tree.first_view(run, list(reversed(fork))), run / "proof_graphs" / "HWD1")


class CompositionTest(TreeTest):
    def test_the_pool_follows_rewriting_and_appending_batches(self):
        s = self.scratch
        s.run_batch("A", [], rewriting("(a1)", "(a2)"))
        s.run_batch("B", ["A"], appending("(b1)"), prover={"skip_compression": True})
        # An appending batch keeps only its own rows; the composed ones went at its reduction.
        self.assertEqual(self.own("B", "theorems/theorems.txt"), b"(b1)\n")
        s.run_batch("C", ["A", "B"], appending("(c1)", compiled=False), prover={"incubator_mode": True})
        self.assertEqual(self.own("C", "theorems/compiled_theorems.txt"), b"")
        records = run_tree.read_records(s.run, ["A", "B", "C"])
        pool = run_tree.compose_pool(s.run, ["A", "B", "C"], records, "theorems")
        self.assertEqual(pool, {"theorems.txt": b"(a1)\n(a2)\n(b1)\n(c1)\n",
                                "compiled_theorems.txt": b"(a1)\n(a2)\n(b1)\n"})
        # A compressing batch rewrites the pool, whatever it was composed from.
        s.run_batch("D", ["A", "B", "C"], rewriting("(d1)"))
        records = run_tree.read_records(s.run, ["A", "B", "C", "D"])
        self.assertEqual(run_tree.compose_pool(s.run, ["A", "B", "C", "D"], records, "theorems")["theorems.txt"],
                         b"(d1)\n")
        # Another folder's pool is composed from the batches of that folder only.
        self.assertEqual(run_tree.compose_pool(s.run, ["A", "B"], records, "incubator/theorems"),
                         {"theorems.txt": b"", "compiled_theorems.txt": b""})

    def test_the_composed_input_is_written_into_a_fresh_subfolder(self):
        s = self.scratch
        s.run_batch("A", [], rewriting("(a1)"))
        stale = write(s.run / "B" / "stale.txt", "left by a failed attempt")
        s.config("B", prover={"skip_compression": True})
        materialized = run_tree.materialize(s.run, "B", ["A"], s.configs)
        self.assertFalse(stale.exists())
        self.assertEqual(self.own("B", "theorems/theorems.txt"), b"(a1)\n")
        self.assertEqual(materialized["rows"], {"theorems.txt": 1, "compiled_theorems.txt": 1,
                                                "compressed_out_theorems.txt": 0})
        self.assertEqual(self.own("B", "theorems/compressed_out_theorems.txt"), b"")
        self.assertEqual(sorted(materialized["inherited"]), ["theorems/compressed_external_theorems.txt",
                                                             "theorems/externally_provided_theorems.txt"])
        self.assertEqual(self.own("B", "GL_binaries/GL_compilation_state_shared.json"),
                         self.own("A", "GL_binaries/GL_compilation_state_shared.json"))
        self.assertTrue((s.run / "B" / "simple_facts").is_dir())

    def test_a_missing_precursor_record_stops_before_anything_changes(self):
        s = self.scratch
        s.config("B")
        kept = write(s.run / "B" / "theorems" / "theorems.txt", "(kept)\n")
        with self.assertRaisesRegex(AssertionError, "batch A has no build record"):
            run_tree.materialize(s.run, "B", ["A"], s.configs)
        self.assertTrue(kept.is_file())

    def test_externals_and_facts_come_from_the_nearest_precursor_that_wrote_them(self):
        s = self.scratch

        def first(root, layout):
            rewriting("(a1)")(root, layout)
            write(root / "theorems/externally_provided_theorems.txt", "(given)\n")
            write(root / "simple_facts/simple_facts_peano_5.txt", "(fact a)\n")
            write(root / "simple_facts/simple_facts_gauss_5.txt", "(fact g)\n")

        def second(root, layout):
            appending("(b1)")(root, layout)
            write(root / "simple_facts/simple_facts_gauss_5.txt", "(fact g2)\n")

        s.run_batch("A", [], first)
        s.run_batch("B", ["A"], second, prover={"skip_compression": True})
        # B left A's externals and Peano facts as composed: they went; its own Gauss facts stay.
        self.assertFalse((s.run / "B/theorems/externally_provided_theorems.txt").exists())
        self.assertFalse((s.run / "B/simple_facts/simple_facts_peano_5.txt").exists())
        self.assertEqual(self.own("B", "simple_facts/simple_facts_gauss_5.txt"), b"(fact g2)\n")
        records = run_tree.read_records(s.run, ["A", "B"])
        self.assertEqual(run_tree.compose_state(s.run, ["A", "B"], records, "theorems",
                                                "externally_provided_theorems.txt"), b"(given)\n")
        self.assertEqual(run_tree.compose_state(s.run, ["A", "B"], records, "theorems",
                                                "compressed_external_theorems.txt"), b"")
        self.assertEqual(run_tree.compose_facts(s.run, ["A", "B"]),
                         {"simple_facts_gauss_5.txt": b"(fact g2)\n", "simple_facts_peano_5.txt": b"(fact a)\n"})

    def test_a_batch_that_keeps_no_facts_file_keeps_no_facts_folder(self):
        s = self.scratch

        def first(root, layout):
            rewriting("(a1)")(root, layout)
            write(root / "simple_facts/simple_facts_peano_5.txt", "(fact a)\n")

        s.run_batch("O", [], rewriting("(o1)"))
        s.run_batch("A", ["O"], first)
        s.run_batch("B", ["O", "A"], appending("(b1)"), prover={"skip_compression": True})
        # O had no facts composed and wrote none; B left A's facts file as composed: both facts folders went.
        self.assertFalse((s.run / "O/simple_facts").exists())
        self.assertFalse((s.run / "B/simple_facts").exists())
        self.assertEqual(self.own("A", "simple_facts/simple_facts_peano_5.txt"), b"(fact a)\n")
        self.assertEqual(run_tree.compose_facts(s.run, ["O", "A", "B"]), {"simple_facts_peano_5.txt": b"(fact a)\n"})
        # The next batch gets the facts composed into a facts folder of its own, and the view holds them.
        s.config("C")
        run_tree.materialize(s.run, "C", ["O", "A", "B"], s.configs)
        self.assertEqual(self.own("C", "simple_facts/simple_facts_peano_5.txt"), b"(fact a)\n")
        view = run_tree.replay(s.run, ["O", "A", "B"], s.run / "proof_graphs" / "B")
        self.assertEqual((view / "simple_facts/simple_facts_peano_5.txt").read_bytes(), b"(fact a)\n")
        # A batch that removed its facts folder breaks the reduce's contract.
        s.config("D")
        materialized = run_tree.materialize(s.run, "D", ["O"], s.configs)
        (s.run / "D/simple_facts").rmdir()
        with self.assertRaisesRegex(AssertionError, "D removed its facts folder"):
            run_tree.reduce_outputs(s.run, "D", materialized)

    def test_facts_are_composed_only_from_finished_precursors(self):
        with self.assertRaisesRegex(AssertionError, "batch A has no build record"):
            run_tree.compose_facts(self.scratch.run, ["A"])

    def test_an_appending_batch_that_lost_composed_rows_asserts(self):
        s = self.scratch
        s.run_batch("A", [], rewriting("(a1)", "(a2)"))
        s.config("B", prover={"skip_compression": True})
        materialized = run_tree.materialize(s.run, "B", ["A"], s.configs)
        write(s.run / "B/theorems/theorems.txt", "(a1)\n")
        with self.assertRaisesRegex(AssertionError, "1 of its 2 composed rows"):
            run_tree.reduce_outputs(s.run, "B", materialized)

    def test_lists_are_read_through_the_retirements_the_batch_starts_with(self):
        s = self.scratch

        def retiring(root, layout):
            appending("(other)")(root, layout)
            registries(root, "R", {**ATOMS, "preorder": NAMED}, RETIRING_STATE)

        s.run_batch("A", [], rewriting("(existence16[a,b,c,d])"))
        # R retires existence16 in another theorems folder; A's pool in its own subfolder still names it.
        s.run_batch("R", ["A"], retiring, theorems_folder="other", prover={"skip_compression": True})
        self.assertEqual(self.own("A", "theorems/theorems.txt"), b"(existence16[a,b,c,d])\n")
        self.assertEqual(run_tree.shared_replacements(s.run, ["A", "R"]), RETIRING_STATE["replacements"])
        s.config("B", prover={"skip_compression": True})
        run_tree.materialize(s.run, "B", ["A", "R"], s.configs)
        self.assertEqual(self.own("B", "theorems/theorems.txt"), b"(preorder[a,d,b,c])\n")
        self.assertEqual(run_tree.migrated(b"(x)\r\n", RETIRING_STATE["replacements"]), b"(x)\r\n")

    def test_the_compressed_out_lists_of_a_folder(self):
        s = self.scratch

        def removing(root, layout):
            rewriting("(a1)")(root, layout)
            write(root / "theorems/compressed_out_theorems.txt", "(law)\n")

        s.run_batch("A", [], removing)
        s.run_batch("B", ["A"], rewriting("(b1)"))
        s.run_batch("C", ["A", "B"], rewriting("(c1)"), theorems_folder="other")
        self.assertEqual(run_tree.compressed_out_files(s.run, ["A", "B", "C"], "theorems"),
                         [s.run / "A/theorems/compressed_out_theorems.txt"])
        self.assertEqual(run_tree.compressed_out_files(s.run, ["A", "B", "C"], "other"), [])

    def test_the_input_holds_the_precursors_compressed_out_lists_and_the_subfolder_its_own(self):
        s = self.scratch

        def removing(*rows):
            def native(root, layout):
                rewriting("(p)")(root, layout)
                with open(root / "theorems/compressed_out_theorems.txt", "ab") as output:
                    output.write("".join(f"{row}\n" for row in rows).encode("utf-8"))
            return native

        s.run_batch("A", [], removing("(removed a)"))
        s.run_batch("B", ["A"], rewriting("(b1)"))
        # B removed none: its subfolder holds no list, though its input held A's.
        self.assertFalse((s.run / "B/theorems/compressed_out_theorems.txt").exists())
        s.config("C")
        materialized = run_tree.materialize(s.run, "C", ["A", "B"], s.configs)
        # C's conjecturer reads the run's compressed-out rows so far with the pool (D-770).
        self.assertEqual(self.own("C", "theorems/compressed_out_theorems.txt"), b"(removed a)\n")
        self.assertEqual(materialized["rows"]["compressed_out_theorems.txt"], 1)
        removing("(removed c)")(run_tree.batch_dir(s.run, "C"), materialized)
        run_tree.reduce_outputs(s.run, "C", materialized)
        self.assertEqual(self.own("C", "theorems/compressed_out_theorems.txt"), b"(removed c)\n")
        # A batch that lost composed rows of the list breaks the reduce's contract.
        s.config("D")
        materialized = run_tree.materialize(s.run, "D", ["A"], s.configs)
        write(s.run / "D/theorems/compressed_out_theorems.txt", "")
        with self.assertRaisesRegex(AssertionError, "0 of its 1 composed rows"):
            run_tree.reduce_outputs(s.run, "D", materialized)


class RecordTest(TreeTest):
    def test_the_record_names_inputs_precursors_and_outputs(self):
        s = self.scratch
        a = s.run_batch("A", [], rewriting("(a1)"))
        write(s.configs / "ConjecturesB.txt", "(goal)\n")
        b = s.run_batch("B", ["A"], appending("(b1)"), prover={"skip_compression": True},
                        external_conjectures_file="files/runs/demo/configs/ConjecturesB.txt")
        self.assertEqual(b["precursors"], [{"batch": "A", "id": a["id"]}])
        self.assertEqual((b["pool_mode"], b["generates"], b["theorems_folder"], b["raw_folder"]),
                         ("append", True, "theorems", "raw_proof_graph"))
        self.assertEqual(b["outputs"]["theorems/theorems.txt"], run_tree._digest(b"(b1)\n"))
        self.assertNotIn("batch.json", b["outputs"])
        self.assertEqual(run_tree.read_record(s.run / "B"), b)
        self.assertEqual(b["id"], run_tree.record_id(b))
        self.assertEqual(run_tree.record_id(dict(b, built_at="another time")), b["id"])
        self.assertNotEqual(run_tree.record_id(dict(b, outputs={})), b["id"])
        self.assertEqual(b["inputs"]["conjectures"], run_tree._digest(b"(goal)\n"))
        self.assertIsNone(a["inputs"]["conjectures"])

    def test_input_fingerprints_follow_the_config_the_mpls_and_the_compiled_goals(self):
        s = self.scratch
        s.config("A", external_conjectures_file="files/goals.txt")
        write(s.root / "files/goals.txt", "(goal)\n")
        before = run_tree.input_fingerprints(s.configs, "A")
        write(s.definitions / "fta.conjectures", "(an edited source)\n")
        self.assertEqual(run_tree.input_fingerprints(s.configs, "A"), before)
        write(s.definitions / "peano.mpl", "(peano[a]) :=\n(in[a,a])\n\n")
        self.assertNotEqual(run_tree.input_fingerprints(s.configs, "A")["definitions"], before["definitions"])
        write(s.root / "files/goals.txt", "(goal)\n(another)\n")
        self.assertNotEqual(run_tree.input_fingerprints(s.configs, "A")["conjectures"], before["conjectures"])
        write(s.configs / "ConfigVisu.json", "{\"changed\": 1}\n")
        self.assertNotEqual(run_tree.input_fingerprints(s.configs, "A")["visu"], before["visu"])
        (s.root / "files/goals.txt").unlink()
        with self.assertRaisesRegex(AssertionError, "supplied conjectures are missing"):
            run_tree.input_fingerprints(s.configs, "A")

    def test_a_record_of_another_schema_asserts(self):
        write(self.scratch.run / "A" / "batch.json", {"schema": 0})
        with self.assertRaisesRegex(AssertionError, "schema 0"):
            run_tree.read_record(self.scratch.run / "A")

    def test_the_native_registry_is_kept_only_when_the_migration_changed_it(self):
        binaries = write(self.scratch.root / "GL_binaries/GL_binary_F.json", "{}\n").parent
        self.assertFalse(run_tree.keep_native_registry(binaries, "F", b"{}\n"))
        self.assertFalse((binaries / "native_GL_binary_F.json").exists())
        self.assertTrue(run_tree.keep_native_registry(binaries, "F", b"{\"existence16\": {}}\n"))
        self.assertEqual((binaries / "native_GL_binary_F.json").read_bytes(), b"{\"existence16\": {}}\n")


class ShortcutCheckTest(TreeTest):
    def chain(self):
        s = self.scratch
        s.run_batch("A", [], rewriting("(a1)"))
        s.run_batch("B", ["A"], appending("(b1)"), prover={"skip_compression": True})
        s.run_batch("C", ["A", "B"], appending("(c1)"), prover={"skip_compression": True})

    def check(self, first="C", precursors=("A", "B")):
        return run_tree.shortcut_check(self.scratch.run, first, list(precursors), self.scratch.configs)

    def test_current_precursors_let_the_shortcut_run(self):
        self.chain()
        verdict = self.check()
        self.assertEqual((verdict["possible"], verdict["reason"]), (True, ""))
        self.assertEqual(verdict["built_at"], run_tree.read_record(self.scratch.run / "B")["built_at"])
        self.assertEqual(self.check("A", ()), {"possible": True, "reason": "", "built_at": None})

    def test_the_shortcut_batches_own_inputs_may_change(self):
        self.chain()
        self.scratch.config("C", prover={"skip_compression": True, "max_iterations": 9})
        self.assertTrue(self.check()["possible"])

    def test_a_changed_precursor_config_or_mpl_folder_refuses(self):
        self.chain()
        self.scratch.config("B", prover={"skip_compression": True, "max_iterations": 9})
        self.assertEqual(self.check()["reason"], "its config changed since batch B was run; run the full run first")
        self.scratch.config("B", prover={"skip_compression": True})
        self.assertTrue(self.check()["possible"])
        write(self.scratch.definitions / "new.mpl", "(new[a]) :=\n(in[a,a])\n")
        self.assertEqual(self.check()["reason"], "its MPL folder changed since batch A was run; run the full run first")

    def test_a_missing_record_a_new_order_or_a_rerun_precursor_refuses(self):
        self.chain()
        self.assertIn("X, which runs before C, has no build record", self.check(precursors=("A", "X", "B"))["reason"])
        self.assertIn("the batches before B changed since it was run (then: A)",
                      self.check(precursors=("B",))["reason"])
        # A runs again with other outputs: B was built from A's earlier ones.
        self.scratch.run_batch("A", [], rewriting("(a1)", "(a new theorem)"))
        self.assertEqual(self.check()["reason"], "batch A was run again after batch B; run the full run first")
        (self.scratch.run / "B" / "batch.json").unlink()
        self.assertIn("B, which runs before C, has no build record", self.check()["reason"])

    def test_the_batches_the_shortcut_runs(self):
        batches = ["IncubatorPeano1", "Peano", "FTA1", "FTA2"]
        self.assertEqual(run_tree.replayed_batches(batches, 2), ["FTA1", "FTA2"])
        self.assertEqual(run_tree.replay_for_shortcut(batches, 2, "FTA2"), ["FTA1", "FTA2"])
        self.assertEqual(run_tree.replay_for_shortcut(batches + ["ENT1"], 3, "ENT1"), ["FTA1", "FTA2", "ENT1"])
        with self.assertRaisesRegex(AssertionError, "the branch has no batch ENT1"):
            run_tree.replay_for_shortcut(batches, 2, "ENT1")
        with self.assertRaisesRegex(AssertionError, r"runs \['FTA1', 'FTA2'\], not Peano"):
            run_tree.replay_for_shortcut(batches, 2, "Peano")
        for count in (0, 5, "2"):
            with self.subTest(count=count), self.assertRaisesRegex(AssertionError, "1 to 4 last batches"):
                run_tree.replayed_batches(batches, count)


class ReplayTest(TreeTest):
    def view(self, path):
        return run_tree.replay(self.scratch.run, path, self.scratch.run / "proof_graphs" / path[-1])

    def test_the_view_joins_pools_chapters_lists_and_facts_as_one_root(self):
        s = self.scratch

        def generating(root, layout):
            rewriting("(a1)", "(a2)")(root, layout)
            folder = root / "theorems"
            for name, text in (("conjectures.txt", "(goal a)\n"), ("mirror_pairs.txt", "(m)\t(n)\n"),
                               ("precompiled_external_theorems.txt", "(compiled external)\n"),
                               ("compressed_out_theorems.txt", "(removed a)\n"), ("conjectures_A.txt", "(goal a)\n"),
                               ("vacuous_theorems.txt", "(vacuous a)\tpremise contradiction\n")):
                write(folder / name, text)
            write(root / "simple_facts/simple_facts_peano_5.txt", "(fact)\n")

        def second(root, layout):
            appending("(b1)", "(b2)")(root, layout)
            write(root / "theorems/conjectures.txt", "(goal b)\n")
            write(root / "theorems/vacuous_theorems.txt", "(vacuous b)\tretracted producer\n")

        def third(root, layout):
            rewriting("(c1)")(root, layout)
            write(root / "theorems/conjectures.txt", "(goal c)\n")
            with open(root / "theorems/compressed_out_theorems.txt", "ab") as output:
                output.write(b"(removed c)\n")

        s.run_batch("A", [], generating)
        s.run_batch("B", ["A"], second, prover={"skip_compression": True}, generate_conjectures=False)
        s.run_batch("C", ["A", "B"], third)
        view = self.view(["A", "B", "C"])
        theorems = view / "theorems"
        read = lambda name: (theorems / name).read_text(encoding="utf-8")
        self.assertEqual(read("theorems.txt"), "(c1)\n")
        self.assertEqual(read("vacuous_theorems.txt"),
                         "(vacuous a)\tpremise contradiction\n(vacuous b)\tretracted producer\n")
        self.assertEqual(read("conjectures.txt"), "(goal c)\n")
        # C generates: its conjecturer removed what A left besides the run's lists and the kept lists; the
        # compressed-out list is one of the run's lists (D-770).
        self.assertFalse((theorems / "mirror_pairs.txt").exists())
        self.assertFalse((theorems / "precompiled_external_theorems.txt").exists())
        self.assertEqual(read("compressed_out_theorems.txt"), "(removed a)\n(removed c)\n")
        self.assertEqual(read("conjectures_A.txt"), "(goal a)\n")
        self.assertEqual(read("externally_provided_theorems.txt"), "")
        # The chapters are numbered as the native writer numbers them in one folder.
        raw = view / "raw_proof_graph"
        self.assertEqual(sorted(p.name for p in raw.glob("*_single_chapter_proof.txt")),
                         [f"{n}_single_chapter_proof.txt" for n in range(5)])
        self.assertEqual((raw / "4_single_chapter_proof.txt").read_text(encoding="utf-8"),
                         "(c1)\tmain\ttask formulation\n")
        self.assertEqual(len((raw / "global_theorem_list.txt").read_text(encoding="utf-8").splitlines()), 5)
        self.assertEqual((view / "simple_facts/simple_facts_peano_5.txt").read_text(encoding="utf-8"), "(fact)\n")
        self.assertEqual(sorted(p.name for p in (view / "GL_binaries").iterdir()),
                         sorted(["GL_binary_shared.json", "GL_compilation_state_shared.json"]
                                + [f"{kind}_{tag}.json" for tag in "ABC"
                                   for kind in ("GL_binary", "GL_compilation_state")]))

    def test_a_partial_path_ends_where_it_is_cut(self):
        s = self.scratch
        s.run_batch("A", [], rewriting("(a1)"))
        s.run_batch("B", ["A"], appending("(b1)"), prover={"skip_compression": True})
        view = self.view(["A"])
        self.assertEqual((view / "theorems/theorems.txt").read_bytes(), b"(a1)\n")
        self.assertFalse((view / "GL_binaries/GL_binary_B.json").exists())

    def test_the_view_records_which_batch_added_which_raw_rows(self):
        s = self.scratch
        a = s.run_batch("A", [], rewriting("(a1)", "(a2)"))

        def incubating(root, layout):
            appending("(i1)")(root, layout)
            chapters(root, ["(i1)"], folder="incubator/raw_proof_graph")
            (root / "raw_proof_graph" / "global_theorem_list.txt").unlink()
            (root / "raw_proof_graph" / "0_single_chapter_proof.txt").unlink()

        i = s.run_batch("I", ["A"], incubating, prover={"skip_compression": True},
                        raw_proof_graph_folder="incubator/raw_proof_graph")
        b = s.run_batch("B", ["A", "I"], appending("(b1)"), prover={"skip_compression": True})
        view = self.view(["A", "I", "B"])
        self.assertEqual(run_tree.read_raw_batches(view / "raw_proof_graph"),
                         [{"batch": "A", "id": a["id"], "position": 0, "rows": 2},
                          {"batch": "B", "id": b["id"], "position": 2, "rows": 1}])
        self.assertEqual(run_tree.read_raw_batches(view / "incubator/raw_proof_graph"),
                         [{"batch": "I", "id": i["id"], "position": 1, "rows": 1}])
        # A batch's own raw folder has no attribution; only a view's has.
        self.assertIsNone(run_tree.read_raw_batches(s.run / "A" / "raw_proof_graph"))

    def test_the_attribution_covers_the_list_in_path_order(self):
        folder = self.scratch.root / "raw"
        write(folder / "global_theorem_list.txt", "(a)\tsingle chapter proof\t-1\n(b)\tsingle chapter proof\t-1\n")
        runs = [{"batch": "A", "id": "a", "position": 0, "rows": 1}, {"batch": "B", "id": "b", "position": 3, "rows": 1}]
        self.assertEqual(run_tree.write_raw_batches(folder, runs), folder / run_tree.RAW_BATCHES)
        self.assertEqual(run_tree.read_raw_batches(folder), runs)
        with self.assertRaisesRegex(AssertionError, "added 1 rows, its list holds 2"):
            run_tree.write_raw_batches(folder, runs[:1])
        with self.assertRaisesRegex(AssertionError, "not in path order"):
            run_tree.write_raw_batches(folder, list(reversed(runs)))
        write(folder / run_tree.RAW_BATCHES, {"schema": 0, "batches": runs})
        with self.assertRaisesRegex(AssertionError, "schema 0"):
            run_tree.read_raw_batches(folder)

    def test_the_view_repeats_each_batch_migration_on_the_whole_path(self):
        s = self.scratch

        def early(root, layout):
            rewriting("(existence16[a,b,c,d])")(root, layout)
            registries(root, "P", {**ATOMS, "existence16": NUMBERED})

        def retiring(root, layout):
            # F retires existence16 and its exported registry still names it in a definition: F's own migration
            # rewrites the registry and keeps the exported one, as run_modes._run_batch does.
            appending("(f1)")(root, layout)
            binaries = root / "GL_binaries"
            write(binaries / "GL_binary_F.json", {**ATOMS, "preorder": NAMED, "holder": HOLDER})
            write(binaries / "GL_compilation_state_F.json", RETIRING_STATE)
            exported = (binaries / "GL_binary_F.json").read_bytes()
            compilation_state.migrate_batch(root, "F", folders=[root / "other", root / "raw_proof_graph"])
            self.assertTrue(run_tree.keep_native_registry(binaries, "F", exported))

        s.run_batch("P", [], early)
        s.run_batch("F", ["P"], retiring, theorems_folder="other", prover={"skip_compression": True})
        view = self.view(["P", "F"])
        self.assertEqual((view / "theorems/theorems.txt").read_text(encoding="utf-8"), "(preorder[a,d,b,c])\n")
        self.assertEqual((view / "raw_proof_graph/0_single_chapter_proof.txt").read_text(encoding="utf-8"),
                         "(preorder[a,d,b,c])\tmain\ttask formulation\n")
        registry = json.loads((view / "GL_binaries/GL_binary_P.json").read_text(encoding="utf-8"))
        self.assertNotIn("existence16", registry)
        self.assertIn("preorder", registry)
        self.assertEqual(compilation_state.read_state(view / "GL_binaries", "P"), RETIRING_STATE)
        # P's own subfolder is never rewritten by a later batch.
        self.assertEqual(self.own("P", "theorems/theorems.txt"), b"(existence16[a,b,c,d])\n")

    def test_a_migration_that_disagrees_with_the_batch_asserts(self):
        s = self.scratch

        def wrong(root, layout):
            # F's registry still names the compact it retires: F skipped its own migration.
            appending("(f1)")(root, layout)
            registries(root, "F", {**ATOMS, "preorder": NAMED, "holder": HOLDER}, RETIRING_STATE)

        s.run_batch("P", [], rewriting("(p1)"))
        s.run_batch("F", ["P"], wrong, prover={"skip_compression": True})
        with self.assertRaisesRegex(AssertionError, "the view's migration gives F's registry otherwise"):
            self.view(["P", "F"])


class StaleReasonTest(TreeTest):
    def test_a_path_is_one_build_until_a_precursor_is_built_again_otherwise(self):
        s = self.scratch
        s.run_batch("A", [], rewriting("(a1)"))
        s.run_batch("B", ["A"], appending("(b1)"), prover={"skip_compression": True})
        s.run_batch("C", ["A", "B"], appending("(c1)"), prover={"skip_compression": True})
        self.assertEqual(run_tree.stale_reason(s.run, ["A", "B", "C"]), "")
        # B built again with the same outputs keeps its record id: C stays current.
        s.run_batch("B", ["A"], appending("(b1)"), prover={"skip_compression": True})
        self.assertEqual(run_tree.stale_reason(s.run, ["A", "B", "C"]), "")
        s.run_batch("B", ["A"], appending("(b1)", "(b2)"), prover={"skip_compression": True})
        self.assertEqual(run_tree.stale_reason(s.run, ["A", "B", "C"]), "C was built on an earlier B")
        self.assertEqual(run_tree.stale_reason(s.run, ["A", "C"]), "C was built after other batches (A, B)")
        self.assertEqual(run_tree.stale_reason(s.run, ["A", "D"]), "D has not run, or did not finish")


class LeftoversTest(TreeTest):
    def test_the_shared_layout_and_stale_batches_go(self):
        run = self.scratch.run
        for relative in ("theorems/theorems.txt", "incubator/theorems/theorems.txt", "shortcut/full_input.zip",
                         "GL_binaries/GL_binary_shared.json", "Old/batch.json", "A/batch.json",
                         "theorems_batch/batch.json", "proof_graphs/Old/theorems/theorems.txt",
                         "proof_graphs/A/theorems/theorems.txt", "books/Old/index.html", "books/A/index.html",
                         "books/index.html", "books/gl-logo.png", "books/favicon.png", "books/stray.txt",
                         "incubator/full_proof_graph/index.html", "full_proof_graph/index.html", "run.json"):
            write(run / relative, "x")
        removed = run_tree.remove_leftovers(run, ["A", "theorems_batch"], ["A"])
        self.assertEqual(removed, ["GL_binaries", "theorems", "shortcut", "full_proof_graph", "incubator",
                                   "Old", "proof_graphs/Old", "books/Old", "books/stray.txt"])
        for kept in ("A/batch.json", "theorems_batch/batch.json", "proof_graphs/A/theorems/theorems.txt",
                     "books/A/index.html", "books/index.html", "books/gl-logo.png", "books/favicon.png",
                     "run.json", "configs/ConfigVisu.json"):
            with self.subTest(kept=kept):
                self.assertTrue((run / kept).is_file())
        # A batch named like a folder of the shared layout keeps its subfolder.
        write(run / "simple_facts" / "batch.json", "x")
        self.assertEqual(run_tree.remove_leftovers(run, ["A", "theorems_batch", "simple_facts"], ["A"]), [])


class IncubatorReplayTest(TreeTest):
    def test_replay_incubator_matches_full_replay_and_migrates_retirements(self):
        s = self.scratch

        def inc_first(root, layout):
            folder = root / layout["theorems_folder"]
            with open(folder / "compiled_theorems.txt", "ab") as output:
                output.write(b"(existence16[a,b,c,d])\n")
            registries(root, "I1", registry={**ATOMS, "existence16": NUMBERED}, state=ZERO_STATE)
            chapters(root, ["!(existence16[1,6,2,4])"], folder=layout["raw_folder"])

        def main_retiring(root, layout):
            folder = root / layout["theorems_folder"]
            with open(folder / "compiled_theorems.txt", "ab") as output:
                output.write(b"(preorder[a,d,b,c])\n")
            registries(root, "M1", registry={**ATOMS, "preorder": NAMED}, state=RETIRING_STATE)
            chapters(root, ["(preorder[1,2,3,4])"], folder=layout["raw_folder"])
            compilation_state.migrate_batch(root, "M1", folders=[root / layout["theorems_folder"],
                                                                 root / layout["raw_folder"]])

        s.run_batch("I1", [], inc_first,
                    theorems_folder="incubator/theorems", raw_proof_graph_folder="incubator/raw_proof_graph",
                    prover={"skip_compression": True})
        s.run_batch("M1", ["I1"], main_retiring, prover={"skip_compression": True})

        full_view = self.scratch.root / "full_view"
        inc_view = self.scratch.root / "inc_view"
        run_tree.replay(s.run, ["I1", "M1"], full_view)
        run_tree.replay_incubator(s.run, ["I1", "M1"], inc_view)

        for sub in ("incubator/theorems", "incubator/raw_proof_graph"):
            full_files = {p.relative_to(full_view / sub).as_posix(): p.read_bytes()
                          for p in sorted((full_view / sub).rglob("*")) if p.is_file()}
            inc_files = {p.relative_to(inc_view / sub).as_posix(): p.read_bytes()
                         for p in sorted((inc_view / sub).rglob("*")) if p.is_file()}
            self.assertEqual(inc_files, full_files)
        self.assertIn("!(preorder[1,4,6,2])\tmain\ttask formulation\n",
                      (inc_view / "incubator/raw_proof_graph/0_single_chapter_proof.txt").read_text(encoding="utf-8"))
        self.assertFalse((inc_view / "theorems").exists())
        self.assertFalse((inc_view / "GL_binaries").exists())

    def test_replay_incubator_asserts_when_compilation_state_sidecar_is_missing(self):
        s = self.scratch
        s.run_batch("I1", [], appending("(i1)"),
                    theorems_folder="incubator/theorems", raw_proof_graph_folder="incubator/raw_proof_graph",
                    prover={"skip_compression": True})
        (run_tree.batch_dir(s.run, "I1") / "GL_binaries" / "GL_compilation_state_I1.json").unlink()
        with self.assertRaisesRegex(AssertionError, "native compiler omitted state: I1"):
            run_tree.replay_incubator(s.run, ["I1"], self.scratch.root / "broken_inc")

    def test_replay_raw_with_next_chapter_numbering_and_assertions(self):
        target = self.scratch.root / "raw_target"
        empty_src = self.scratch.root / "raw_empty"
        target.mkdir(parents=True)
        empty_src.mkdir(parents=True)

        self.assertEqual(run_tree._replay_raw_with_next(empty_src, target, None), (0, 0))

        src1 = self.scratch.root / "raw_src1"
        write(src1 / "0_single_chapter_proof.txt", "c0\n")
        write(src1 / "2_induction.txt", "c2\n")
        write(src1 / run_tree.RAW_LIST, "r1\nr2\n")
        self.assertEqual(run_tree._replay_raw_with_next(src1, target, None), (2, 3))
        self.assertTrue((target / "0_single_chapter_proof.txt").is_file())
        self.assertTrue((target / "2_induction.txt").is_file())

        src2 = self.scratch.root / "raw_src2"
        write(src2 / "0_or_theorem.txt", "c3\n")
        write(src2 / run_tree.RAW_LIST, "r3\n")
        self.assertEqual(run_tree._replay_raw_with_next(src2, target, 3), (1, 4))
        self.assertEqual((target / "3_or_theorem.txt").read_text(encoding="utf-8"), "c3\n")
        self.assertEqual((target / run_tree.RAW_LIST).read_text(encoding="utf-8"), "r1\nr2\nr3\n")

        src_dup = self.scratch.root / "raw_dup"
        write(src_dup / "0_or_theorem.txt", "dup\n")
        with self.assertRaisesRegex(AssertionError, "exists already"):
            run_tree._replay_raw_with_next(src_dup, target, 3)

        src_bad = self.scratch.root / "raw_bad"
        write(src_bad / "not_a_chapter.txt", "x\n")
        with self.assertRaisesRegex(AssertionError, "no chapter of a raw proof-graph folder"):
            run_tree._replay_raw_with_next(src_bad, target, 4)

        src_dir = self.scratch.root / "raw_dir"
        (src_dir / "0_dir_chapter").mkdir(parents=True)
        with self.assertRaisesRegex(AssertionError, "no chapter of a raw proof-graph folder"):
            run_tree._replay_raw_with_next(src_dir, target, 4)


if __name__ == "__main__":
    unittest.main()
