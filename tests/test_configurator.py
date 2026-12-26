# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Unit tests of the run configurator and the run plumbing it feeds.

Covers the MPL interface line reader, the batch-config folder, the
regular-expression compiler of the conjecture filters (several compiled
expressions must equal the hand-written ones they replace), the batch-config
compiler, the run-file check and selection, the batch schedule, and the
desktop launcher (shortcut texts, installation, reuse of a running GUI),
the server's ending of a connection the browser closed, the line ends of
the files the GUI writes, stopping a run started from the GUI, the run
report with the proof books, the run's memory limits (their values, the
environment that passes them to the prover, the check against this
computer) and the System load the GUI reads from the prover's memory status
file.
"""

import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import batch_folders
import configuration_reader
import contextlib
import io
import run_modes
import run_tree
from tests.batch_uses import with_uses  # noqa: E402
from configurator import catalog, compiler, filters, launcher, machine, model, mpl_check, report, server, variants

ROOT = Path(__file__).resolve().parent.parent
GIB = 1 << 30


def project_interfaces():
    """The interfaces of the project's MPL folder, files/definitions."""
    return model.folder_interfaces(model.DEFINITIONS_DIR)


def runnable_peano_mpls():
    """Run main's Peano MPLs: the anchor with every MPL it uses, so the native compiler compiles the batch.

    A batch with supplied conjectures is compiled by the native compiler when it is saved
    (`compiler.check_supplied_natively`); a batch without an MPL its anchor or conjectures use does not compile there.
    """
    main = json.loads((ROOT / "files" / "runs" / "main" / "run.json").read_text(encoding="utf-8"))
    return next(c for c in main["configs"] if c["name"] == "Peano")["mpls"]


def project_interfaces_without_letters():
    """The project's interfaces with no slot's name in proofs."""
    document = project_interfaces()
    document["interfaces"] = [model.without_preferred_names(i) for i in document["interfaces"]]
    return document

GAUSS_ANCHOR = ["N", "i0", "s", "+", "*", "i1", "i2", "id"]
# A conjectures file of one conjecture: 0 is the least natural number.
ROWS = "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])\n\t(>[n](in[n,N])\n\t\t(preorder[N,+,i0,n])))\n"
PEANO_ANCHOR = ["N", "i0", "s", "+", "*", "i1"]


def numbers(anchor):
    return model.anchor_numbers(anchor)


def tree_run(document):
    """A run of the current format from a document that lists its batches as format gl-run-4 did.

    Each batch, with its tag and its whole configuration, becomes a config of
    that name and a batch using it, whose parent is the batch before it
    (`model.upgrade_run`): the tests state linear runs the short way.
    """
    return model.upgrade_run(dict(document, format="gl-run-4"))


def chain(*names, count=None):
    """The run file's batches of a linear run, each using the config of its name; the tip's shortcut count if given."""
    batches = [dict({"name": name, "config": name}, **({"parent": names[k - 1]} if k else {}))
               for k, name in enumerate(names)]
    if count is not None:
        batches[-1][model.SHORTCUT_KEY] = count
    return batches


def config_named(run, name):
    """The config record of a run's config `name`."""
    return next(c for c in run["configs"] if c["name"] == name)


class MplInterfaceLineTest(unittest.TestCase):
    def test_split_returns_parameters_and_body(self):
        args, body = configuration_reader.split_mpl_definition(
            "(identity[X,id]) :=\n(>[x](in[x,X])\n  (in2[x,x,id]))", "identity")
        self.assertEqual(args, ["X", "id"])
        self.assertEqual(body, "(>[x](in[x,X])\n  (in2[x,x,id]))")

    def test_split_ignores_whitespace_in_the_line(self):
        args, _ = configuration_reader.split_mpl_definition("( fold [ N , s ] ) : =\r\nbody", "fold")
        self.assertEqual(args, ["N", "s"])

    def test_split_rejects_missing_or_foreign_line(self):
        for text, name in [("(&(in[a,M])(in[b,M]))", "EnumerationSet2"), ("(interval[N,+,n,m,M]) :=\nx", "fold"),
                           ("(fold[N,,s]) :=\nx", "fold"), ("(fold[N,N]) :=\nx", "fold")]:
            with self.subTest(text=text), self.assertRaises(AssertionError):
                configuration_reader.split_mpl_definition(text, name)

    def test_every_definition_file_has_its_interface_line(self):
        library = mpl_check.library(mpl_check.check_saved_folder(model.DEFINITIONS_DIR))
        names = [d["name"] for d in library]
        self.assertEqual(names[:4], ["in", "=", "in2", "in3"])
        files = sorted(p.stem for p in (ROOT / "files" / "definitions").glob("*.mpl"))
        self.assertEqual(sorted(names[4:]), files)
        fold = next(d for d in library if d["name"] == "fold")
        self.assertEqual((fold["args"], fold["file"], fold["ok"]), (["N", "s", "+", "op", "f", "n", "m", "p"], "fold.mpl", True))


class ConfigDirectoryTest(unittest.TestCase):
    def test_default_is_run_mains_configs(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GL_CONFIG_DIR", None)
            self.assertEqual(configuration_reader.config_directory(), ROOT / "files" / "runs" / "main" / "configs")
            self.assertEqual(configuration_reader.batch_config_path("Peano"),
                             ROOT / "files" / "runs" / "main" / "configs" / "ConfigPeano.json")

    def test_relative_setting_is_under_the_root(self):
        with patch.dict(os.environ, {"GL_CONFIG_DIR": "files/definitions"}):
            self.assertEqual(configuration_reader.config_directory(), ROOT / "files" / "definitions")

    def test_missing_folder_asserts(self):
        with patch.dict(os.environ, {"GL_CONFIG_DIR": "files/no_such_folder"}):
            with self.assertRaises(AssertionError):
                configuration_reader.config_directory()


class OutputDirectoryTest(unittest.TestCase):
    """Every output of a run lies below its output root, GL_OUTPUT_DIR (I-377)."""

    def test_default_is_run_mains_folder(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GL_OUTPUT_DIR", None)
            self.assertEqual(configuration_reader.output_directory(), ROOT / "files" / "runs" / "main")
            self.assertEqual(configuration_reader.output_folder("incubator/theorems"),
                             ROOT / "files" / "runs" / "main" / "incubator" / "theorems")

    def test_relative_setting_is_under_the_root(self):
        # While a batch runs, its own subfolder of the run's folder is the output root.
        with patch.dict(os.environ, {"GL_OUTPUT_DIR": "files/runs/hwv/Peano"}):
            self.assertEqual(configuration_reader.output_directory(), ROOT / "files" / "runs" / "hwv" / "Peano")
            self.assertEqual(configuration_reader.output_folder("GL_binaries"),
                             ROOT / "files" / "runs" / "hwv" / "Peano" / "GL_binaries")

    def test_absolute_setting_is_kept(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"GL_OUTPUT_DIR": directory}):
            self.assertEqual(configuration_reader.output_directory(), Path(directory))
            self.assertEqual(configuration_reader.output_folder("theorems"), Path(directory) / "theorems")

    def test_an_output_folder_outside_the_root_asserts(self):
        for value in ("", "/abs/theorems", "../theorems", "theorems/../../x", "C:/x"):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                configuration_reader.output_folder(value)


class RunFolderSettingsTest(unittest.TestCase):
    """A run compiles into its own folder; a batch's output folders stay inside it."""

    def test_default_compiled_configs_is_the_runs_configs_folder(self):
        self.assertEqual(model.default_compiled_configs("hwv"), "files/runs/hwv/configs")
        with self.assertRaises(AssertionError):
            model.default_compiled_configs("no such run")

    def test_output_folder_settings_stay_inside_the_batch_folder(self):
        for value in ("theorems", "incubator/raw_proof_graph", "incubator\\theorems", "shortcut/theorems"):
            compiler.check_output_folder("Peano", "theorems_folder", value)
        for value in ("", "/x", "C:/x", "../x", "theorems/../../x", "configs", "configs/x"):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                compiler.check_output_folder("Peano", "theorems_folder", value)

    def test_book_folders_lie_in_the_run_folder(self):
        with patch.object(model, "RUNS_DIR", Path("X") / "runs"):
            self.assertEqual(report.books_folder("hwv"), Path("X/runs/hwv/books"))
            self.assertEqual(report.book_folder("hwv", "ENT2", "main"), Path("X/runs/hwv/books/ENT2"))
            self.assertEqual(report.book_folder("hwv", "ENT2", "incubator"), Path("X/runs/hwv/books/ENT2/incubator"))
            for bad_tip in ("", ".", "..", "a/b"):
                with self.subTest(bad_tip=bad_tip), self.assertRaises(AssertionError):
                    report.book_folder("hwv", bad_tip, "main")
            for book in ("lean", "shortcut", "shortcut_incubator"):
                with self.subTest(book=book), self.assertRaises(AssertionError):
                    report.book_folder("hwv", "ENT2", book)

    def test_shortcut_status_asks_the_check_for_the_runs_last_batches(self):
        seen = {}

        def check(run_dir, first, precursors, config_dir):
            seen.update(run_dir=run_dir, first=first, precursors=precursors, config_dir=config_dir)
            return {"possible": False, "reason": "A has no build record; run the full run first", "built_at": None}

        with tempfile.TemporaryDirectory() as directory, patch.object(model, "RUNS_DIR", Path(directory)), \
                patch.object(server.run_tree, "shortcut_check", check):
            (Path(directory) / "demo").mkdir()
            (Path(directory) / "demo" / "run.json").write_text(json.dumps({
                "format": model.RUN_FORMAT, "name": "demo", "mpl_folder": "files/definitions",
                "compiled_configs": "files/runs/demo/configs", "configs": [], "batches": []}), encoding="utf-8")
            verdict = server.shortcut_status("demo", chain("A", "B", "C", count=2), None)
            self.assertEqual(seen["run_dir"], Path(directory) / "demo")
            with self.assertRaises(AssertionError):
                server.shortcut_status("demo", chain("A", count=2), None)
            # A run with two branches asks for one of them; each branch's shortcut counts from its own tip.
            fork = chain("A", "B", "C", count=2) + [{"name": "D", "config": "D", "parent": "A"}]
            with self.assertRaisesRegex(AssertionError, "2 branches"):
                server.shortcut_status("demo", fork, None)
            other = server.shortcut_status("demo", fork, "D")
        self.assertEqual((verdict["possible"], verdict["batches"], verdict["branch"]), (False, ["B", "C"], "C"))
        self.assertEqual((other["batches"], other["branch"]), (["D"], "D"))
        # The shortcut starts at the first batch it runs again, from the subfolders of the batches above it.
        self.assertEqual((seen["first"], seen["precursors"]), ("D", ["A"]))
        self.assertEqual(seen["config_dir"], model.PROJECT_ROOT / "files" / "runs" / "demo" / "configs")


class FilterCompilerTest(unittest.TestCase):
    def test_value_class_forms(self):
        self.assertEqual(filters.value_class([5]), "5")
        self.assertEqual(filters.value_class([2, 6, 7]), "[267]")
        self.assertEqual(filters.value_class([2, 12]), "(?:2|12)")

    def test_slot_rules_reproduce_hand_written_expressions(self):
        gauss = numbers(GAUSS_ANCHOR)
        # P07, P08, P01, P02, P13, P14, P30, P33 of the legacy configs.
        cases = [
            ("in2", ["1", "2", "3"], {"1": {"never": ["i0", "i1", "i2"]}, "2": {"never": ["i0", "i1", "i2"]}},
             r"\(in2\[(?:[267],\d+|\d+,[267]),\d+\]\)", gauss),
            ("in3", ["1", "2", "3", "4"], {"1": {"never": ["i0", "i1"]}, "2": {"never": ["i0", "i1", "i2"]},
                                           "3": {"never": ["i0", "i1", "i2"]}},
             r"\(in3\[(?:[26],\d+,\d+|\d+,[267],\d+|\d+,\d+,[267]),\d+\]\)", gauss),
            ("preorder", ["N", "+", "n", "m"], {"n": {"never": ["i0", "i1"]}, "m": {"never": ["i0", "i1"]}},
             r"\(preorder\[\d+,\d+,(?:[26],\d+|\d+,[26])\]\)", numbers(PEANO_ANCHOR)),
            ("preorder", ["N", "+", "n", "m"], {"+": {"never": ["*"]}}, r"\(preorder\[\d+,5,\d+,\d+\]\)", gauss),
            ("fold", ["N", "s", "+", "op", "f", "n", "m", "p"], {"s": {"never": ["id"]}},
             r"\(fold\[\d+,8,\d+,\d+,\d+,\d+,\d+,\d+\]\)", gauss),
            ("fold", ["N", "s", "+", "op", "f", "n", "m", "p"], {"+": {"only": ["+"]}},
             r"\(fold\[\d+,\d+,(?!4,)\d+,\d+,\d+,\d+,\d+,\d+\]\)", gauss),
            ("fXY", ["f", "X", "Y"], {"Y": {"only": ["N"]}}, r"\(fXY\[\d+,\d+,(?!1\])\d+\]\)", gauss),
            ("in", ["1", "2"], {"2": {"never": ["N"]}}, r"\(in\[\d+,1\]\)", gauss),
        ]
        for name, args, rules, expected, nums in cases:
            with self.subTest(name=name, rules=rules):
                self.assertEqual(filters.compile_slot_rules(name, args, rules, nums), expected)

    def test_combined_slot_rules_reject_exactly_the_violations(self):
        pattern = re.compile(filters.compile_slot_rules(
            "interval", ["N", "+", "n", "m", "M"],
            {"N": {"only": ["N"]}, "+": {"only": ["+"]}, "n": {"only": ["i0"]}, "m": {"never": ["i0", "i2"]}},
            numbers(GAUSS_ANCHOR)))
        self.assertIsNone(pattern.search("(interval[1,4,2,9,10])"))
        for bad in ["(interval[3,4,2,9,10])", "(interval[1,5,2,9,10])", "(interval[1,4,6,9,10])",
                    "(interval[1,4,2,7,10])", "(interval[1,4,2,2,10])"]:
            self.assertIsNotNone(pattern.search(bad), bad)
        self.assertIsNone(pattern.search("(interval[1,4,2,12,10])"))   # 12 is not 2

    def test_slot_values_agree_with_the_slot_pattern(self):
        # The anchor step of the conjecturer assigns only what slot_values admits; the pattern compiled from the
        # same rules must reject exactly the other assignments, a variable included where an "only" rule stands.
        gauss = numbers(GAUSS_ANCHOR)
        args = ["N", "+", "n", "m", "M"]
        rules = {"N": {"only": ["N"]}, "+": {"only": ["+", "*"]}, "n": {"never": ["i0", "i1"]},
                 "m": {"never": ["i2"]}, "M": {"uniform": True}}
        values = filters.slot_values_of(args, rules, gauss)
        self.assertEqual(values, {"1": {"only": [1]}, "2": {"only": [4, 5]}, "3": {"never": [2, 6]},
                                  "4": {"never": [7]}})
        pattern = re.compile(filters.compile_slot_rules("interval", args, rules, gauss))
        base = [1, 4, 9, 10, 11]
        for slot in range(len(args)):
            rule = values.get(str(slot + 1))
            for value in list(range(1, len(GAUSS_ANCHOR) + 1)) + [12]:      # every anchor argument and a variable
                atom = list(base)
                atom[slot] = value
                text = "(interval[" + ",".join(map(str, atom)) + "])"
                anchor_value = value <= len(GAUSS_ANCHOR)
                if rule is None:
                    admitted = True
                elif "only" in rule:
                    admitted = anchor_value and value in rule["only"]
                else:
                    admitted = not (anchor_value and value in rule["never"])
                with self.subTest(slot=slot, value=value):
                    self.assertEqual(pattern.search(text) is None, admitted, text)
        self.assertEqual(filters.slot_values_of(["1", "2"], {"2": {"uniform": True}}, gauss), {})
        with self.assertRaises(AssertionError):
            filters.slot_values_of(["1"], {"1": {"never": ["i0"], "only": ["i1"]}}, gauss)

    def test_compiled_slot_values_and_uniform_slots(self):
        interfaces = {i["name"]: i for i in model.ATOMIC_INTERFACES}
        rules = {"slots": {"in3": {"1": {"never": ["i0", "i1"]}, "4": {"uniform": True}},
                           "in2": {"3": {"only": ["s"]}}}}
        used = ["in2", "in3", "AnchorPeano"]
        config, _ = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, ["in2", "in3"])
        self.assertEqual(config["slot_values"], {"in2": {"3": {"only": [3]}}, "in3": {"1": {"never": [2, 6]}}})
        self.assertEqual(config["uniform_slots"], {"in3": [4]})
        config, _ = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, ["in3"])     # in2 not generated
        self.assertEqual(config["slot_values"], {"in3": {"1": {"never": [2, 6]}}})
        config, _ = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, [])          # generation off
        self.assertEqual((config["slot_values"], config["uniform_slots"]), ({}, {}))

    def test_slot_tuples_and_allowed_producer_pairs(self):
        interfaces = {i["name"]: i for i in model.ATOMIC_INTERFACES}
        interfaces.update({
            "ERS1": {"name": "ERS1", "args": [{"name": a} for a in ("a", "b", "X")]},
            "ERS2": {"name": "ERS2", "args": [{"name": a} for a in ("a", "b", "c", "d", "X")]},
            "appendToSequence": {"name": "appendToSequence", "args": [{"name": a} for a in ("n", "a", "f", "g")]},
        })
        used = ["ERS1", "ERS2", "appendToSequence", "AnchorPeano"]
        rules = {
            "slots": {"ERS2": {"a": {"only": ["i0", "i1"]}, "b": {"never": ["i1"]}}},
            "slot_tuples": {
                "ERS2": {
                    "slots": ["a", "b", "c", "d"],
                    "tuples": [["i0", "i0", "i1", "i0"], ["i0", "i1", "i0", "i0"], ["i0", "i0", "i0", "i1"]],
                }
            },
            "allowed_producer_pairs": {
                "appendToSequence": {
                    "slots": ["f", "g"],
                    "allow_same": True,
                    "pairs": [["ERS1", "ERS2"]],
                }
            },
        }
        config, _ = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, ["ERS1", "ERS2", "appendToSequence"])
        self.assertEqual(config["slot_tuples"], {
            "ERS2": {
                "slots": [1, 2, 3, 4],
                "tuples": [[2, 2, 2, 6], [2, 2, 6, 2], [2, 6, 2, 2]],
            }
        })
        # Column 1 intersected with only [2, 6] -> [2]; Column 2 intersected with never [6] -> [2].
        self.assertEqual(config["slot_values"]["ERS2"]["1"], {"only": [2]})
        self.assertEqual(config["slot_values"]["ERS2"]["2"], {"only": [2]})
        self.assertEqual(config["slot_values"]["ERS2"]["3"], {"only": [2, 6]})
        self.assertEqual(config["allowed_producer_pairs"], {
            "appendToSequence": {
                "slots": [3, 4],
                "allow_same": True,
                "pairs": [["ERS1", "ERS2"]],
            }
        })
        # Ungenerated producer drops the pair (so allowed_producer_pairs omits appendToSequence).
        config_no_ers1, _ = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, ["ERS2", "appendToSequence"])
        self.assertNotIn("allowed_producer_pairs", config_no_ers1)
        # Generation off omits both compiled sections.
        config_off, _ = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, [])
        self.assertNotIn("slot_tuples", config_off)
        self.assertNotIn("allowed_producer_pairs", config_off)
        # Negative validation checks.
        with self.assertRaises(AssertionError):  # disjoint slot_tuples vs slot_values "only"
            bad = json.loads(json.dumps(rules))
            bad["slots"]["ERS2"]["a"] = {"only": ["i1"]}
            filters.compile_filters(bad, interfaces, used, PEANO_ANCHOR, ["ERS2"])
        with self.assertRaises(AssertionError):  # wrong row length in slot_tuples
            bad = json.loads(json.dumps(rules))
            bad["slot_tuples"]["ERS2"]["tuples"] = [["i0", "i0"]]
            filters.compile_filters(bad, interfaces, used, PEANO_ANCHOR, ["ERS2"])
        with self.assertRaises(AssertionError):  # producer outside batch
            bad = json.loads(json.dumps(rules))
            bad["allowed_producer_pairs"]["appendToSequence"]["pairs"] = [["ERS1", "NoSuchMPL"]]
            filters.compile_filters(bad, interfaces, used, PEANO_ANCHOR, used)

    def test_allowed_producer_pairs_containment(self):
        interfaces = {i["name"]: i for i in model.ATOMIC_INTERFACES}
        interfaces.update({
            "emptyRelation": {"name": "emptyRelation", "args": [{"name": "X"}]},
            "ERS1": {"name": "ERS1", "args": [{"name": a} for a in ("a", "b", "X")]},
            "ERS2": {"name": "ERS2", "args": [{"name": a} for a in ("a", "b", "c", "d", "X")]},
            "ES1": {"name": "ES1", "args": [{"name": a} for a in ("a", "M")]},
            "ES2": {"name": "ES2", "args": [{"name": a} for a in ("a", "b", "M")]},
            "appendToSequence": {"name": "appendToSequence", "args": [{"name": a} for a in ("n", "a", "f", "g")]},
            "addToSet": {"name": "addToSet", "args": [{"name": a} for a in ("M", "a", "L")]},
        })
        used = ["emptyRelation", "ERS1", "ERS2", "ES1", "ES2", "appendToSequence", "addToSet", "AnchorPeano"]
        rules = {
            "allowed_producer_pairs": {
                "appendToSequence": {
                    "slots": ["f", "g"],
                    "allow_same": True,
                    "pairs": [["emptyRelation", "ERS1"], ["ERS1", "ERS2"]],
                    "containment": "sub",
                    "element_arity": 2,
                },
                "addToSet": {
                    "slots": ["M", "L"],
                    "allow_same": False,
                    "pairs": [["ES2", "ES1"]],
                    "containment": "sup",
                    "element_arity": 1,
                },
            }
        }
        # live_rules preserves both containment keys.
        live = filters.live_rules(rules, used)
        self.assertEqual(live["allowed_producer_pairs"]["appendToSequence"]["containment"], "sub")
        self.assertEqual(live["allowed_producer_pairs"]["appendToSequence"]["element_arity"], 2)
        self.assertEqual(live["allowed_producer_pairs"]["addToSet"]["containment"], "sup")
        self.assertEqual(live["allowed_producer_pairs"]["addToSet"]["element_arity"], 1)

        config, report = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, used)
        self.assertEqual(config["allowed_producer_pairs"]["appendToSequence"], {
            "slots": [3, 4],
            "allow_same": True,
            "pairs": [["ERS1", "ERS2"], ["emptyRelation", "ERS1"]],
            "containment": "sub",
            "element_arity": 2,
        })
        self.assertEqual(config["allowed_producer_pairs"]["addToSet"], {
            "slots": [1, 3],
            "allow_same": False,
            "pairs": [["ES2", "ES1"]],
            "containment": "sup",
            "element_arity": 1,
        })
        self.assertIn("sub, element_arity=2", report["allowed_producer_pairs"]["appendToSequence"])
        self.assertIn("sup, element_arity=1", report["allowed_producer_pairs"]["addToSet"])

        # Absent keys stay omitted in compiled output.
        plain = json.loads(json.dumps(rules))
        del plain["allowed_producer_pairs"]["addToSet"]["containment"]
        del plain["allowed_producer_pairs"]["addToSet"]["element_arity"]
        plain_cfg, plain_report = filters.compile_filters(plain, interfaces, used, PEANO_ANCHOR, used)
        self.assertNotIn("containment", plain_cfg["allowed_producer_pairs"]["addToSet"])
        self.assertNotIn("element_arity", plain_cfg["allowed_producer_pairs"]["addToSet"])
        self.assertNotIn("element_arity", plain_report["allowed_producer_pairs"]["addToSet"])

        # Negative validation checks.
        with self.assertRaises(AssertionError):  # containment without element_arity
            bad = json.loads(json.dumps(rules))
            del bad["allowed_producer_pairs"]["appendToSequence"]["element_arity"]
            filters.compile_filters(bad, interfaces, used, PEANO_ANCHOR, used)
        with self.assertRaises(AssertionError):  # element_arity without containment
            bad = json.loads(json.dumps(rules))
            del bad["allowed_producer_pairs"]["appendToSequence"]["containment"]
            filters.compile_filters(bad, interfaces, used, PEANO_ANCHOR, used)
        with self.assertRaises(AssertionError):  # invalid containment string
            bad = json.loads(json.dumps(rules))
            bad["allowed_producer_pairs"]["appendToSequence"]["containment"] = "eq"
            filters.compile_filters(bad, interfaces, used, PEANO_ANCHOR, used)
        with self.assertRaises(AssertionError):  # boolean element_arity
            bad = json.loads(json.dumps(rules))
            bad["allowed_producer_pairs"]["appendToSequence"]["element_arity"] = True
            filters.compile_filters(bad, interfaces, used, PEANO_ANCHOR, used)
        with self.assertRaises(AssertionError):  # element_arity < 1
            bad = json.loads(json.dumps(rules))
            bad["allowed_producer_pairs"]["appendToSequence"]["element_arity"] = 0
            filters.compile_filters(bad, interfaces, used, PEANO_ANCHOR, used)
        with self.assertRaises(AssertionError):  # producer non-output count not divisible by element_arity
            bad = json.loads(json.dumps(rules))
            bad["allowed_producer_pairs"]["addToSet"]["element_arity"] = 2
            filters.compile_filters(bad, interfaces, used, PEANO_ANCHOR, used)

    def test_producer_contains_slot(self):
        interfaces = {i["name"]: i for i in model.ATOMIC_INTERFACES}
        interfaces.update({
            "emptyRelation": {"name": "emptyRelation", "args": [{"name": "X"}]},
            "ERS1": {"name": "ERS1", "args": [{"name": a} for a in ("a", "b", "X")]},
            "ERS2": {"name": "ERS2", "args": [{"name": a} for a in ("a", "b", "c", "d", "X")]},
            "ES1": {"name": "ES1", "args": [{"name": a} for a in ("a", "M")]},
            "fold": {"name": "fold", "args": [{"name": a} for a in ("N", "s", "+", "op", "f", "n", "m", "p")]},
            "addToSet": {"name": "addToSet", "args": [{"name": a} for a in ("M", "a", "L")]},
        })
        used = ["emptyRelation", "ERS1", "ERS2", "ES1", "fold", "addToSet", "AnchorPeano"]
        rules = {
            "producer_contains_slot": {
                "fold": {
                    "producer_slot": "f",
                    "value_slot": "m",
                    "producers": ["ERS2", "emptyRelation", "ERS1"],
                    "element_arity": 2,
                    "coord_offset": 0,
                }
            }
        }
        live = filters.live_rules(rules, ["fold", "ERS1", "ERS2"])
        self.assertEqual(live["producer_contains_slot"]["fold"]["producers"], ["ERS2", "ERS1"])
        config, report = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, ["fold", "ERS1", "ERS2"])
        self.assertEqual(config["producer_contains_slot"], {
            "fold": {
                "producer_slot": 5,
                "value_slot": 7,
                "producers": ["ERS1", "ERS2"],
                "element_arity": 2,
                "coord_offset": 0,
            }
        })
        self.assertIn("slot 7 in slot 5", report["producer_contains_slot"]["fold"])
        # Ungenerated head or all producers ungenerated omits the section.
        cfg_no_head, _ = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, ["ERS1", "ERS2"])
        self.assertNotIn("producer_contains_slot", cfg_no_head)
        cfg_no_prod, _ = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, ["fold"])
        self.assertNotIn("producer_contains_slot", cfg_no_prod)
        cfg_absent, _ = filters.compile_filters({}, interfaces, used, PEANO_ANCHOR, used)
        self.assertNotIn("producer_contains_slot", cfg_absent)
        # Negative validation checks.
        cases = [
            lambda b: b["producer_contains_slot"]["fold"].update(extra=1),
            lambda b: b["producer_contains_slot"]["fold"].update(value_slot="f"),
            lambda b: b["producer_contains_slot"]["fold"].update(producer_slot="no_such_slot"),
            lambda b: b["producer_contains_slot"]["fold"].update(producers=[]),
            lambda b: b["producer_contains_slot"]["fold"].update(producers=["UnknownMPL"]),
            lambda b: b["producer_contains_slot"]["fold"].update(element_arity=True),
            lambda b: b["producer_contains_slot"]["fold"].update(element_arity=0),
            lambda b: b["producer_contains_slot"]["fold"].update(element_arity=22),
            lambda b: b["producer_contains_slot"]["fold"].update(coord_offset=True),
            lambda b: b["producer_contains_slot"]["fold"].update(coord_offset=-1),
            lambda b: b["producer_contains_slot"]["fold"].update(coord_offset=2),
            lambda b: b["producer_contains_slot"]["fold"].update(producers=["ES1"]),
        ]
        for mutate in cases:
            bad = json.loads(json.dumps(rules))
            mutate(bad)
            with self.assertRaises(AssertionError):
                filters.compile_filters(bad, interfaces, used, PEANO_ANCHOR, used)

    def test_only_rule_on_several_values(self):
        pattern = re.compile(filters.compile_slot_rules(
            "interval", ["N", "+", "n", "m", "M"], {"m": {"only": ["i1", "i2"]}}, numbers(["N", "i0", "s", "+", "*", "i1", "i2", "id", "i3"])))
        self.assertEqual(pattern.pattern, r"\(interval\[\d+,\d+,\d+,(?!6,)(?!7,)\d+,\d+\]\)")

    def test_differs_and_restated_and_group(self):
        self.assertEqual(filters.compile_differs("interval", ["N", "+", "n", "m", "M"], "M", "N"),
                         r"\(interval\[([^,\]]+),[^,\]]+,[^,\]]+,[^,\]]+,\1\]\)")
        self.assertIsNotNone(re.search(filters.compile_differs("fXY", ["f", "X", "Y"], "Y", "X"), "(fXY[3,9,9])"))
        self.assertIsNone(re.search(filters.compile_differs("fXY", ["f", "X", "Y"], "Y", "X"), "(fXY[3,9,1])"))
        self.assertEqual(filters.compile_restated("interval", 5),
                         r".*\(interval\[([^,]+),([^,]+),([^,]+),([^,]+),([^,\]]+)\]\).*\(interval\[\1,\2,\3,\4,(?!\5\])[^,\]]+\]\)\)*$")
        group = ["in3", "interval", "limitSequence", "fold", "preorder", "sequence", "limitSet"]
        self.assertEqual(filters.compile_group_limit({"max": 3, "mpls": group}),
                         r"(?:\((?:in3|interval|limitSequence|fold|preorder|sequence|limitSet)\[[^\]]*\]\).*?){4}")

    def test_conclusion_from_in(self):
        gauss, preorder = numbers(GAUSS_ANCHOR), ["N", "+", "n", "m"]
        others = ["=", "in3", "preorder", "strictOrder"]
        pattern = filters.compile_typing_conclusion_rules("preorder", preorder, {"n": {"conclusion_from_in": ["i0"]}},
                                                          gauss, others)
        self.assertEqual(pattern, r"(?:\(preorder\[\d+,\d+,2,\d+\]\)!?\(|"
                                  r"\((?:=|in3|preorder|strictOrder)\[[^\]]*\]\).*\(preorder\[\d+,\d+,2,\d+\]\)\)*$)")
        g = "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])"
        for row in (g + "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,2,11])))",                  # a + b = c ⇒ 0 ≤ c
                    g + "(>[9](preorder[1,4,6,9])(preorder[1,4,2,9])))",                      # 1 ≤ a ⇒ 0 ≤ a
                    g + "(>[9,10]!(=[9,10])(>[](in[9,1])(preorder[1,4,2,10]))))",            # a ≠ b, a ∈ N ⇒ 0 ≤ b
                    g + "(>[9,10](strictOrder[1,4,9,10])!(preorder[1,4,2,10])))",            # negated conclusion
                    g + "(>[9](preorder[1,4,2,9])(preorder[1,4,6,9])))",                      # 0 ≤ a as a premise
                    g + "(>[9](preorder[1,4,2,9])!(=[2,9])))",                                # 0 ≤ a before a negated head
                    g + "(>[9](in[9,1])(>[](preorder[1,4,2,9])(preorder[1,4,6,9]))))",       # beside a typing premise
                    g + "(>[9]!(preorder[1,4,2,9])(preorder[1,4,6,9])))"):                   # a negated premise
            self.assertIsNotNone(re.search(pattern, row), row)
        for row in (g + "(>[9](in[9,1])(preorder[1,4,2,9])))",                                # a ∈ N ⇒ 0 ≤ a
                    g + "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,9,11])))",                  # a + b = c ⇒ a ≤ c
                    g + "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,6,11])))",                  # the value 1 is not chosen
                    g + "(preorder[1,4,2,6]))"):                                              # no premise at all
            self.assertIsNone(re.search(pattern, row), row)
        two = filters.compile_typing_conclusion_rules(
            "preorder", preorder, {"n": {"conclusion_from_in": ["i0", "i1"]}, "m": {"conclusion_from_in": ["i2"]}},
            gauss, ["in3"])
        self.assertEqual(two, r"(?:\(preorder\[\d+,\d+,(?:[26],\d+|\d+,7)\]\)!?\(|"
                              r"\((?:in3)\[[^\]]*\]\).*\(preorder\[\d+,\d+,(?:[26],\d+|\d+,7)\]\)\)*$)")
        self.assertIsNone(filters.compile_typing_conclusion_rules("preorder", preorder, {"n": {"never": ["i0"]}}, gauss, others))
        # Without other generated MPLs no conclusion can stand beside a non-typing premise: the premise branch remains.
        self.assertEqual(filters.compile_typing_conclusion_rules("preorder", preorder,
                                                                 {"n": {"conclusion_from_in": ["i0"]}}, gauss, []),
                         r"\(preorder\[\d+,\d+,2,\d+\]\)!?\(")
        interfaces = {"in": {"args": [{"name": "1"}, {"name": "2"}]},
                      "preorder": {"args": [{"name": n} for n in preorder]}}
        rules = {"slots": {"preorder": {"n": {"conclusion_from_in": ["i0"]}}}}
        config, report = filters.compile_filters(rules, interfaces, ["in", "preorder", "AnchorGauss"], GAUSS_ANCHOR,
                                                 ["in", "preorder"])
        self.assertEqual(config["patterns_to_exclude"], [r"(?:\(preorder\[\d+,\d+,2,\d+\]\)!?\(|"
                                                         r"\((?:preorder)\[[^\]]*\]\).*\(preorder\[\d+,\d+,2,\d+\]\)\)*$)"])
        self.assertEqual(report["from_in"], {"preorder": config["patterns_to_exclude"][0]})
        with self.assertRaises(AssertionError):     # a value outside the anchor
            filters.compile_filters({"slots": {"preorder": {"n": {"conclusion_from_in": ["i9"]}}}}, interfaces,
                                    ["in", "preorder", "AnchorGauss"], GAUSS_ANCHOR, ["in", "preorder"])

    def test_uniform(self):
        in3 = ["1", "2", "3", "4"]
        slot = r"[^,\]]+"
        self.assertEqual(filters.compile_uniform("in3", in3, "4"),
                         rf"\(in3\[{slot},{slot},{slot},({slot})\]\).*\(in3\[{slot},{slot},{slot},(?!\1\]){slot}\]\)")
        self.assertEqual(filters.compile_uniform("in3", in3, "2"),
                         rf"\(in3\[{slot},({slot}),{slot},{slot}\]\).*\(in3\[{slot},(?!\1,){slot},{slot},{slot}\]\)")
        pattern = filters.compile_uniform("in3", in3, "4")
        for row in ("(in3[9,10,11,4])(in3[12,13,11,5])", "(in3[9,10,11,5])(preorder[1,4,9,11])(in3[12,13,14,4])",
                    "(in3[9,10,11,4])(in3[12,13,11,44])"):
            self.assertIsNotNone(re.search(pattern, row), row)
        for row in ("(in3[9,10,11,4])(in3[12,13,11,4])", "(in3[9,10,11,5])(in3[12,10,13,5])", "(in3[9,10,11,5])",
                    "(in3[9,10,11,5])(preorder[1,4,9,11])"):
            self.assertIsNone(re.search(pattern, row), row)
        interfaces = {i["name"]: i for i in model.ATOMIC_INTERFACES}
        rules = {"slots": {"in3": {"4": {"uniform": True}}}}
        config, report = filters.compile_filters(rules, interfaces, ["in3", "AnchorPeano"], PEANO_ANCHOR, ["in3"])
        self.assertEqual(config["patterns_to_exclude"], [pattern])
        self.assertEqual(report["uniform"], {"in3.4": pattern})
        config, report = filters.compile_filters(rules, interfaces, ["in3", "AnchorPeano"], PEANO_ANCHOR, [])
        self.assertEqual((config["patterns_to_exclude"], report["uniform"]), ([], {}))
        with self.assertRaises(AssertionError):     # the flag is true or absent
            filters.compile_filters({"slots": {"in3": {"4": {"uniform": False}}}}, interfaces, ["in3", "AnchorPeano"],
                                    PEANO_ANCHOR, ["in3"])

    def test_unnested(self):
        in3 = next(i for i in model.ATOMIC_INTERFACES if i["name"] == "in3")["args"]
        in2 = next(i for i in model.ATOMIC_INTERFACES if i["name"] == "in2")["args"]
        self.assertEqual(filters.nestable_slots(in3), (2, [0, 1]))
        self.assertEqual(filters.nestable_slots(in2), (1, [0]))
        # No result slot, or no argument slot of the result's type: the MPL cannot nest.
        self.assertIsNone(filters.nestable_slots([{"name": "n", "type": "(1)", "role": "input"},
                                                  {"name": "m", "type": "(1)", "role": "input"}]))
        self.assertIsNone(filters.nestable_slots([{"name": "M", "type": "P(1)", "role": "input"},
                                                  {"name": "m", "type": "(1)", "role": "output"}]))
        slot = r"[^,\]]+"
        self.assertEqual(filters.compile_unnested("in2", in2),
                         rf"(?:\(in2\[{slot},({slot}),{slot}\]\).*\(in2\[\1,{slot},{slot}\]\)"
                         rf"|\(in2\[({slot}),{slot},{slot}\]\).*\(in2\[{slot},\2,{slot}\]\))")
        pattern = filters.compile_unnested("in3", in3)
        for row in ("(in3[9,10,11,4])(in3[11,12,13,4])", "(in3[9,10,11,5])(in3[12,11,13,4])",
                    "(in3[11,10,9,4])(in3[12,13,11,5])", "(in3[10,11,9,4])(in3[12,13,11,5])"):
            self.assertIsNotNone(re.search(pattern, row), row)
        # Side by side, one value, one atom, and 11 against 1 or 111 (whole numbers only).
        for row in ("(in3[9,10,11,4])(in3[12,10,13,4])", "(in3[9,10,11,4])(in3[12,13,11,4])", "(in3[9,10,11,4])",
                    "(in3[9,10,11,4])(in3[1,12,13,4])", "(in3[9,10,11,4])(in3[111,12,13,4])"):
            self.assertIsNone(re.search(pattern, row), row)
        with self.assertRaises(AssertionError):
            filters.compile_unnested("preorder", [{"name": n, "type": "(1)", "role": "input"} for n in "nm"])

    def test_unnested_rule_compiles_for_generated_mpls(self):
        interfaces = {i["name"]: i for i in model.ATOMIC_INTERFACES}
        interfaces["preorder"] = {"args": [{"name": n, "type": "(1)", "role": "input"} for n in ["N", "+", "n", "m"]]}
        used = ["in2", "in3", "preorder", "AnchorPeano"]
        rules = {"unnested": ["in3", "in2"]}
        self.assertEqual(filters.live_rules(rules, ["in3"]), {"unnested": ["in3"]})
        config, report = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, ["in3", "preorder"])
        self.assertEqual(config["patterns_to_exclude"], [filters.compile_unnested("in3", interfaces["in3"]["args"])])
        self.assertEqual(list(report["unnested"]), ["in3"])
        config, report = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, [])
        self.assertEqual((config["patterns_to_exclude"], report["unnested"]), ([], {}))
        with self.assertRaises(AssertionError):     # an MPL without a result slot
            filters.compile_filters({"unnested": ["preorder"]}, interfaces, used, PEANO_ANCHOR, ["preorder"])
        with self.assertRaises(AssertionError):     # an MPL outside the batch
            filters.compile_filters({"unnested": ["fold"]}, interfaces, used, PEANO_ANCHOR, [])

    def test_two_equation_policy_reproduces_peano(self):
        peano = numbers(PEANO_ANCHOR)
        patterns = filters.compile_equalities(
            {"forbid": ["in", "in2", "preorder"], "conclusion_first": ["i0"], "first_avoids": ["i0", "i1"]}, peano)
        self.assertEqual(patterns[1], r"^[^=]*[^!]\(=\[[^=]*[^!]\(=\[(?!2,)[0-9]+,[0-9]+\]\)+$")
        self.assertEqual(patterns[2], r"^(?=[^=]*[^!]\(=\[[^=]*[^!]\(=\[)[^=]*\(=\[(?:[26],[0-9]+\]|[0-9]+,[26]\])")
        legacy = [r"^(?=[^=]*[^!]\(=\[[^=]*[^!]\(=\[).*\(in2?\[", r"^(?=[^=]*[^!]\(=\[[^=]*[^!]\(=\[).*\(preorder\["]
        samples = ["(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](=[7,8])(>[](in2[7,8,3])(=[8,7]))))",
                   "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](=[7,8])(>[](preorder[1,4,7,8])(=[8,7]))))",
                   "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](=[7,8])(>[](in3[7,8,9,4])(=[8,7]))))",
                   "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[]!(=[8,7])(=[7,8]))))"]
        for sample in samples:
            self.assertEqual(bool(re.search(patterns[0], sample)), any(re.search(p, sample) for p in legacy), sample)

    def test_compile_filters_lists_and_guards(self):
        interfaces = {"in": {"args": [{"name": "1"}, {"name": "2"}]}, "=": {"args": [{"name": "1"}, {"name": "2"}]},
                      "preorder": {"args": [{"name": n} for n in ["N", "+", "n", "m"]]}}
        used = ["in", "=", "preorder", "AnchorPeano"]
        generated = ["in", "=", "preorder"]
        config, report = filters.compile_filters(
            {"slots": {"preorder": {"+": {"never": ["*"]}}}, "never_conclusion": ["preorder", "in"],
             "only_conclusion": ["="], "forbidden_pairs": [["preorder", "in"], ["in", "preorder"]]},
            interfaces, used, PEANO_ANCHOR, generated)
        self.assertEqual(config["patterns_to_exclude"], [r"\(preorder\[\d+,5,\d+,\d+\]\)"])
        self.assertEqual(config["prohibited_heads"], ["in", "preorder"])
        self.assertEqual(config["only_in_head"], ["(=["])
        self.assertEqual(config["prohibited_combinations"], [["in", "preorder"]])
        self.assertEqual(report["slots"]["preorder"], config["patterns_to_exclude"][0])
        with self.assertRaises(AssertionError):
            filters.compile_filters({"slots": {"fold": {"s": {"never": ["id"]}}}}, interfaces, used, PEANO_ANCHOR,
                                    generated)
        with self.assertRaises(AssertionError):
            filters.compile_filters({"slots": {"preorder": {"+": {"never": ["id"]}}}}, interfaces, used, PEANO_ANCHOR,
                                    generated)
        with self.assertRaises(AssertionError):
            filters.compile_filters({}, interfaces, used, PEANO_ANCHOR, generated + ["fold"])

    def test_compile_filters_skips_slot_rules_of_ungenerated_mpls(self):
        # An MPL with count 0 keeps its slot rules in the run file; they are
        # checked but compile to nothing, since none of its atoms is ever built.
        interfaces = {"in": {"args": [{"name": "1"}, {"name": "2"}]},
                      "preorder": {"args": [{"name": n} for n in ["N", "+", "n", "m"]]}}
        used = ["in", "preorder", "AnchorPeano"]
        rules = {"slots": {"preorder": {"+": {"never": ["*"]}, "n": {"differs": ["m"]}}}}
        config, report = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, ["in"])
        self.assertEqual(config["patterns_to_exclude"], [])
        self.assertEqual(report["slots"], {})
        self.assertEqual(report["differs"], {})
        config, _ = filters.compile_filters(rules, interfaces, used, PEANO_ANCHOR, ["in", "preorder"])
        self.assertEqual(len(config["patterns_to_exclude"]), 2)
        with self.assertRaises(AssertionError):
            filters.compile_filters({"slots": {"preorder": {"+": {"never": ["id"]}}}}, interfaces, used,
                                    PEANO_ANCHOR, ["in"])

    # Every kind of rule, on generated and on ungenerated MPLs (count 0, as in run main's Peano).
    RULES = {"slots": {"in": {"2": {"never": ["N"]}}, "preorder": {"+": {"never": ["*"]}}},
             "restated": ["in2", "preorder"],
             "group_limits": [{"max": 3, "mpls": ["in2", "preorder"]}, {"max": 2, "mpls": ["preorder", "in"]},
                              {"max": 4, "mpls": ["in2", "="]}],
             "equalities": {"forbid": ["in", "in2", "preorder"], "first_avoids": ["i0"]},
             "never_conclusion": ["in", "preorder"], "only_conclusion": ["="],
             "forbidden_pairs": [["in", "preorder"], ["in2", "="]]}

    def test_live_rules_are_those_on_generated_mpls(self):
        self.assertEqual(filters.live_rules(self.RULES, ["in2", "="]), {
            "restated": ["in2"],
            "group_limits": [{"max": 3, "mpls": ["in2"]}, {"max": 4, "mpls": ["in2", "="]}],
            "equalities": {"forbid": ["in2"], "first_avoids": ["i0"]},
            "only_conclusion": ["="], "forbidden_pairs": [["in2", "="]]})
        self.assertEqual(filters.live_rules(self.RULES, []), {})              # generation off: no rule acts
        self.assertNotIn("equalities", filters.live_rules(self.RULES, ["in", "preorder"]))   # = not generated
        self.assertEqual(filters.live_rules({}, ["in"]), {})

    def test_rules_on_ungenerated_mpls_never_compile(self):
        interfaces = {name: {"args": [{"name": a} for a in args]} for name, args in
                      {"in": ["1", "2"], "in2": ["1", "2", "3"], "=": ["1", "2"],
                       "preorder": ["N", "+", "n", "m"]}.items()}
        used = ["in", "in2", "=", "preorder", "AnchorPeano"]
        config, report = filters.compile_filters(self.RULES, interfaces, used, PEANO_ANCHOR, ["in2", "="])
        self.assertEqual(config["prohibited_heads"], [])
        self.assertEqual(config["only_in_head"], ["(=["])
        self.assertEqual(config["prohibited_combinations"], [["in2", "="]])
        self.assertEqual(list(report["restated"]), ["in2"])
        self.assertEqual(report["group_limits"], [filters.compile_group_limit({"max": 3, "mpls": ["in2"]}),
                                                  filters.compile_group_limit({"max": 4, "mpls": ["in2", "="]})])
        for pattern in config["patterns_to_exclude"]:
            self.assertNotIn("preorder", pattern)
            self.assertNotIn("(?:in|", pattern)
        empty, report = filters.compile_filters(self.RULES, interfaces, used, PEANO_ANCHOR, [])
        self.assertEqual(empty, {"patterns_to_exclude": [], "slot_values": {}, "uniform_slots": {}, "only_in_head": [],
                                 "prohibited_combinations": [], "prohibited_heads": []})
        with self.assertRaises(AssertionError):     # a rule on an MPL outside the batch is still refused
            filters.compile_filters(dict(self.RULES, restated=["fold"]), interfaces, used, PEANO_ANCHOR, [])

    def test_prohibit_mixing_filters(self):
        interfaces = {
            name: {"args": [{"name": a} for a in args]}
            for name, args in {
                "in": ["1", "2"],
                "in2": ["1", "2", "3"],
                "EnumerationRelationSet1": ["1", "2", "3"],
                "sequence": ["N", "+", "n", "m", "seq"],
                "limitSequence": ["N", "+", "n", "f", "g"],
                "appendToSequence": ["n", "a", "f", "g"],
            }.items()
        }
        anchor = ["N", "0", "s", "+", "*", "1", "2", "id"]
        used = ["in", "in2", "EnumerationRelationSet1", "sequence", "limitSequence", "appendToSequence"]
        rules = {
            "slots": {
                "sequence": {
                    "m": {
                        "conclusion_only_from": {
                            "values": ["0"],
                            "premises": ["in", "EnumerationRelationSet1"],
                        }
                    }
                }
            },
            "forbidden_premise_pairs": [["appendToSequence", "limitSequence"]],
            "disjoint_slot_groups": [{
                "group_a": [
                    {"mpl": "sequence", "slot": "m"},
                    {"mpl": "in2", "slot": "2", "when": {"3": "s"}},
                ],
                "group_b": [
                    {"mpl": "appendToSequence", "slot": "a"},
                    {"mpl": "in2", "slot": "2", "when_not": {"3": "s"}},
                ],
            }],
        }
        config, report = filters.compile_filters(rules, interfaces, used, anchor, used)
        self.assertEqual(config["prohibited_premise_combinations"], [["limitSequence", "appendToSequence"]])
        self.assertEqual(config["disjoint_slot_groups"], [{
            "group_a": [
                {"mpl": "sequence", "slot": 4},
                {"mpl": "in2", "slot": 2, "when": [[3, 3]]},
            ],
            "group_b": [
                {"mpl": "appendToSequence", "slot": 2},
                {"mpl": "in2", "slot": 2, "when_not": [[3, 3]]},
            ],
        }])
        self.assertEqual(len(config["patterns_to_exclude"]), 1)
        pat = config["patterns_to_exclude"][0]
        self.assertRegex("(>[1,2,3,4,5,6,7,8](Anchor[1,2,3,4,5,6,7,8])(>[9,10](sequence[1,4,2,2,9])(in2[10,11,3])))", pat)
        self.assertRegex("(>[1,2,3,4,5,6,7,8](Anchor[1,2,3,4,5,6,7,8])(>[9,10,11](appendToSequence[9,10,11,12])(sequence[1,4,2,2,12])))", pat)
        self.assertNotRegex("(>[1,2,3,4,5,6,7,8](Anchor[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](EnumerationRelationSet1[2,9,10])(sequence[1,4,2,2,10]))))", pat)
        self.assertIn("conclusion_only_from", report)

        # Generation off or ungenerated partner drops optional top-level keys cleanly.
        off_cfg, _ = filters.compile_filters(rules, interfaces, used, anchor, [])
        self.assertNotIn("prohibited_premise_combinations", off_cfg)
        self.assertNotIn("disjoint_slot_groups", off_cfg)
        no_app_cfg, _ = filters.compile_filters(rules, interfaces, used, anchor, ["in", "sequence", "limitSequence"])
        self.assertNotIn("prohibited_premise_combinations", no_app_cfg)
        self.assertNotIn("disjoint_slot_groups", no_app_cfg)

        # Invalid premise pair or unknown slot raises AssertionError.
        with self.assertRaises(AssertionError):
            filters.compile_filters({"forbidden_premise_pairs": [["in2", "in2"]]}, interfaces, used, anchor, used)
        with self.assertRaises(AssertionError):
            filters.compile_filters({
                "disjoint_slot_groups": [{"group_a": [{"mpl": "sequence", "slot": "bad"}],
                                          "group_b": [{"mpl": "appendToSequence", "slot": "a"}]}]
            }, interfaces, used, anchor, used)

        # Valid propagate_a / propagate_b compilation, dead-MPL omission, and invalid edge assertions.
        prop_rules = {
            "disjoint_slot_groups": [{
                "group_a": [{"mpl": "sequence", "slot": "m"}],
                "group_b": [{"mpl": "appendToSequence", "slot": "a"}],
                "propagate_a": [{"mpl": "in2", "slots": ["1", "2"], "when": {"3": "s"}}],
                "propagate_b": [{"mpl": "in2", "slots": ["1", "2"], "when_not": {"3": "s"}}],
            }]
        }
        prop_compiled, _ = filters.compile_filters(prop_rules, interfaces, used, anchor, used)
        self.assertEqual(prop_compiled["disjoint_slot_groups"], [{
            "group_a": [{"mpl": "sequence", "slot": 4}],
            "group_b": [{"mpl": "appendToSequence", "slot": 2}],
            "propagate_a": [{"mpl": "in2", "slots": [1, 2], "when": [[3, 3]]}],
            "propagate_b": [{"mpl": "in2", "slots": [1, 2], "when_not": [[3, 3]]}],
        }])

        gen_no_in2 = ["sequence", "appendToSequence"]
        dead_prop, _ = filters.compile_filters(prop_rules, interfaces, used, anchor, gen_no_in2)
        self.assertEqual(dead_prop["disjoint_slot_groups"], [{
            "group_a": [{"mpl": "sequence", "slot": 4}],
            "group_b": [{"mpl": "appendToSequence", "slot": 2}],
        }])

        live_all = filters.live_rules(prop_rules, used)
        self.assertEqual(live_all["disjoint_slot_groups"], prop_rules["disjoint_slot_groups"])
        live_no_in2 = filters.live_rules(prop_rules, gen_no_in2)
        self.assertEqual(live_no_in2["disjoint_slot_groups"], [{
            "group_a": [{"mpl": "sequence", "slot": "m"}],
            "group_b": [{"mpl": "appendToSequence", "slot": "a"}],
        }])

        for bad_edge in (
            {"mpl": "in2", "slots": ["1", "1"]},
            {"mpl": "in2", "slots": ["1"]},
            {"mpl": "in2", "slots": ["1", "2", "3"]},
            {"mpl": "in2", "slots": "1"},
            {"mpl": "in2", "slots": ["1", "bad"]},
            {"mpl": "unknownMpl", "slots": ["1", "2"]},
        ):
            with self.assertRaises(AssertionError):
                filters.compile_filters({
                    "disjoint_slot_groups": [{
                        "group_a": [{"mpl": "sequence", "slot": "m"}],
                        "group_b": [{"mpl": "appendToSequence", "slot": "a"}],
                        "propagate_a": [bad_edge],
                    }]
                }, interfaces, used, anchor, used)

    def test_required_premises_filter(self):
        interfaces = {
            name: {"args": [{"name": a} for a in args]}
            for name, args in {
                "sequence": ["N", "+", "n", "m", "seq"],
                "fold": ["N", "s", "+", "op", "f", "n", "m", "p"],
                "in2": ["1", "2", "3"],
            }.items()
        }
        anchor = ["N", "0", "s", "+", "*", "1", "2", "id"]
        used = ["in2", "sequence", "fold"]
        rules = {
            "required_premises": [{
                "premise": "fold",
                "requires": "sequence",
                "shared_slots": [["f", "seq"], ["n", "n"], ["m", "m"]],
            }],
        }
        config, report = filters.compile_filters(rules, interfaces, used, anchor, used)
        self.assertEqual(config["required_premises"], [{
            "premise": "fold",
            "requires": "sequence",
            "shared_slots": [[5, 5], [6, 3], [7, 4]],
        }])
        self.assertEqual(report["required_premises"], ["fold requires sequence on 3 slots"])

        # Generation off or ungenerated premise/requires drops the optional key cleanly.
        off_cfg, _ = filters.compile_filters(rules, interfaces, used, anchor, [])
        self.assertNotIn("required_premises", off_cfg)
        no_fold_cfg, _ = filters.compile_filters(rules, interfaces, used, anchor, ["in2", "sequence"])
        self.assertNotIn("required_premises", no_fold_cfg)

        # Unknown MPL, identical premise/requires, invalid slot, empty shared_slots assert.
        for bad in (
            [{"premise": "missing", "requires": "sequence", "shared_slots": [["f", "seq"]]}],
            [{"premise": "fold", "requires": "fold", "shared_slots": [["f", "f"]]}],
            [{"premise": "fold", "requires": "sequence", "shared_slots": [["bad", "seq"]]}],
            [{"premise": "fold", "requires": "sequence", "shared_slots": []}],
            [{"premise": "fold", "requires": "sequence", "shared_slots": [["f", "seq"]], "conclusion_requires": []}],
            [{"premise": "fold", "requires": "sequence", "shared_slots": [["f", "seq"]],
              "conclusion_requires": [{"requires": "missing", "shared_slots": [["f", "seq"]]}]}],
            [{"premise": "fold", "requires": "sequence", "shared_slots": [["f", "seq"]],
              "conclusion_requires": [{"requires": "fold", "shared_slots": [["f", "f"]]}]}],
            [{"premise": "fold", "requires": "sequence", "shared_slots": [["f", "seq"]],
              "conclusion_requires": [{"requires": "sequence", "shared_slots": [["bad", "seq"]]}]}],
        ):
            with self.assertRaises(AssertionError):
                filters.compile_filters({"required_premises": bad}, interfaces, used, anchor, used)

        # Optional conclusion_requires: validates, deduplicates/sorts, drops ungenerated alternatives.
        ext_interfaces = dict(interfaces)
        ext_interfaces["EnumerationRelationSet1"] = {"args": [{"name": a} for a in ("a", "b", "X")]}
        ext_interfaces["appendToSequence"] = {"args": [{"name": a} for a in ("n", "a", "f", "g")]}
        ext_used = ["in2", "EnumerationRelationSet1", "sequence", "appendToSequence", "fold"]
        concl_rules = {
            "required_premises": [{
                "premise": "fold",
                "requires": "sequence",
                "shared_slots": [["m", "m"], ["f", "seq"], ["n", "n"]],
                "conclusion_requires": [
                    {"requires": "sequence", "shared_slots": [["f", "seq"], ["n", "n"], ["m", "m"]]},
                    {"requires": "EnumerationRelationSet1", "shared_slots": [["m", "a"], ["f", "X"], ["n", "a"]]},
                    {"requires": "appendToSequence", "shared_slots": [["f", "g"], ["m", "n"]]},
                ],
            }],
        }
        concl_cfg, concl_rep = filters.compile_filters(concl_rules, ext_interfaces, ext_used, anchor, ext_used)
        self.assertEqual(concl_cfg["required_premises"], [{
            "premise": "fold",
            "requires": "sequence",
            "shared_slots": [[5, 5], [6, 3], [7, 4]],
            "conclusion_requires": [
                {"requires": "EnumerationRelationSet1", "shared_slots": [[5, 3], [6, 1], [7, 1]]},
                {"requires": "appendToSequence", "shared_slots": [[5, 4], [7, 1]]},
                {"requires": "sequence", "shared_slots": [[5, 5], [6, 3], [7, 4]]},
            ],
        }])
        self.assertEqual(
            concl_rep["required_premises"],
            ["fold requires sequence on 3 slots (conclusion: 3 alternatives)"],
        )
        # Pruning an unused conclusion alternative omits it without dropping the rule.
        partial_gen_cfg, _ = filters.compile_filters(
            concl_rules, ext_interfaces, ext_used, anchor, ["sequence", "fold"]
        )
        self.assertEqual(len(partial_gen_cfg["required_premises"][0]["conclusion_requires"]), 1)
        self.assertEqual(
            partial_gen_cfg["required_premises"][0]["conclusion_requires"][0]["requires"],
            "sequence",
        )


class ExplanationExampleTest(unittest.TestCase):
    """Every explanation of the page carries examples, and the filter examples hold for the compiled expressions."""

    PEANO = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
    GAUSS = "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])"

    def check(self, pattern, rejected, kept):
        for row in rejected:
            self.assertIsNotNone(re.search(pattern, row), row)
        for row in kept:
            self.assertIsNone(re.search(pattern, row), row)

    def test_every_explanation_has_examples(self):
        for key, entry in filters.HELP.items():
            with self.subTest(key=key):
                self.assertTrue(entry["text"])
                self.assertTrue(entry["examples"] and all(entry["examples"]))
        for entry in catalog.CONJECTURER_PARAMETERS + catalog.PROVER_PARAMETERS:
            with self.subTest(key=entry["key"]):
                self.assertTrue(entry["help"] and entry["values"])
                self.assertTrue(entry["examples"] and all(entry["examples"]))
        self.assertTrue(catalog.NOTATION)

    def test_skip_compression_values_match_the_main_run(self):
        # The page's "values" line of Skip compression states the main run's batches: ENT1, ENT2, HWD1 to HWD3 and FTA2
        # skip compression, the other main batches compress (incubator batches never compress).
        entry = next(e for e in catalog.PROVER_PARAMETERS if e["key"] == "skip_compression")
        self.assertEqual(entry["values"], "Off in Peano, Gauss, FTA1 and FTAD; on in ENT1, ENT2, HWD1, HWD2, FTA2 and HWD3.")
        run = model.load_run("main")
        main_batches = {c["name"]: c["prover"].get("skip_compression", False)
                        for c in run["configs"] if not c["name"].startswith("Incubator")}
        self.assertEqual(main_batches, {"Peano": False, "Gauss": False, "FTA1": False, "ENT1": True,
                                        "ENT2": True, "HWD1": True, "HWD2": True, "HWD3": True, "FTAD": False,
                                        "FTA2": True})

    def test_keep_history_values_match_the_main_run(self):
        # The page's "values" line of Keep history states the main run's batches: on by default, the incubator
        # batches of run main prove without it (AGENTS.md Rule 16), and ticking it brings their book back.
        entry = next(e for e in catalog.PROVER_PARAMETERS if e["key"] == "trackHistory")
        self.assertTrue(entry["default"])
        self.assertEqual(entry["values"], "On by default; the incubator batches of run main prove without it. Ticking "
                                          "it for them brings the incubator book and its verifier check back.")
        run = model.load_run("main")
        off = sorted(c["name"] for c in run["configs"] if not c["prover"].get("trackHistory", entry["default"]))
        self.assertTrue(off and all(name.startswith("Incubator") for name in off), off)
        self.assertTrue(all(c["prover"].get("trackHistory", entry["default"]) for c in run["configs"]
                            if not c["name"].startswith("Incubator")))

    def test_the_run_descriptions_examples_name_no_release(self):
        # The examples of a run's description are read beside every run: they name no release, whose runs change.
        app = (ROOT / "python" / "configurator" / "static" / "app.js").read_text(encoding="utf-8")
        start = app.index('explanation("A note for people on what this run is for.')
        examples = app[start:app.index('"run-description")', start)]
        self.assertIsNone(re.search(r"v\d+\.\d+\.\d+|as released in", examples), examples)

    def test_slot_rule_examples(self):
        peano, gauss, in3 = numbers(PEANO_ANCHOR), numbers(GAUSS_ANCHOR), ["1", "2", "3", "4"]
        # preorder, slot n never 0, 1, 2 when negated (i0 2, i1 6, i2 7): not(0 <= a) rejected,
        # 0 <= a, not(a <= 0) and not(a <= b) kept.
        preorder = ["N", "+", "n", "m"]
        negated = filters.compile_negated_slot_rules("preorder", preorder, {"n": {"never_negated": ["i0", "i1", "i2"]}},
                                                     gauss)
        self.check(negated, ["!(preorder[1,4,2,9])", "(>[9](in3[9,9,9,4])!(preorder[1,4,7,9]))"],
                   ["(preorder[1,4,2,9])", "!(preorder[1,4,9,2])", "!(preorder[1,4,9,10])", "!(preorder[1,4,12,9])"])
        self.assertIsNone(filters.compile_negated_slot_rules("preorder", preorder, {"n": {"never": ["i0"]}}, gauss))
        # in3, slot 1 never 0: 0 + b = c and 0 · b = c rejected, a + b = c kept.
        self.check(filters.compile_slot_rules("in3", in3, {"1": {"never": ["i0"]}}, peano),
                   ["(in3[2,8,9,4])", "(in3[2,8,9,5])"], ["(in3[7,8,9,4])"])
        # in2, slot 3 never identity: id(x) = y rejected, s(x) = y kept.
        self.check(filters.compile_slot_rules("in2", ["1", "2", "3"], {"3": {"never": ["id"]}}, gauss),
                   ["(in2[9,10,8])"], ["(in2[9,10,3])"])
        # in3, slot 4 only +: a · b = c rejected; slot 2 only 1: a + 1 = c kept, a + b = c rejected.
        self.check(filters.compile_slot_rules("in3", in3, {"4": {"only": ["+"]}}, peano), ["(in3[7,8,9,5])"], ["(in3[7,8,9,4])"])
        self.check(filters.compile_slot_rules("in3", in3, {"2": {"only": ["i1"]}}, peano), ["(in3[7,8,9,4])"], ["(in3[7,6,9,4])"])
        # fXY, slot Y must differ from X: f: X → X rejected, f: X → N kept.
        self.check(filters.compile_differs("fXY", ["f", "X", "Y"], "Y", "X"), ["(fXY[9,10,10])"], ["(fXY[9,10,1])"])
        # preorder, slot n as conclusion only from in, value 0: a + b = c ⇒ 0 ≤ c, 1 ≤ a ⇒ 0 ≤ a and
        # a + b = c, 0 ≤ a ⇒ a ≤ c (the premise 0 ≤ a) rejected; a ∈ N ⇒ 0 ≤ a and a + b = c ⇒ a ≤ c kept.
        from_in = filters.compile_typing_conclusion_rules("preorder", preorder, {"n": {"conclusion_from_in": ["i0"]}},
                                                          gauss, ["=", "in3", "preorder"])
        self.check(from_in,
                   [self.GAUSS + "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,2,11])))",
                    self.GAUSS + "(>[9](preorder[1,4,6,9])(preorder[1,4,2,9])))",
                    self.GAUSS + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,2,9])(preorder[1,4,9,11]))))"],
                   [self.GAUSS + "(>[9](in[9,1])(preorder[1,4,2,9])))",
                    self.GAUSS + "(>[9,10,11](in3[9,10,11,4])(preorder[1,4,9,11])))"])
        # in3, slot 4 the same in every atom: a sum beside a product rejected, two products and one atom kept.
        g = self.GAUSS
        self.check(filters.compile_uniform("in3", in3, "4"),
                   [g + "(>[9,10,11](in3[9,10,11,4])(>[12,13](in3[12,13,11,5])(>[](preorder[1,4,10,12])(preorder[1,4,13,9])))))"],
                   [g + "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[12,10,13,5])(>[](preorder[1,4,9,12])(preorder[1,4,11,13])))))",
                    g + "(>[9,10,11](in3[9,10,11,5])(>[](preorder[1,4,6,9])(>[](preorder[1,4,7,10])(strictOrder[1,4,9,11])))))"])

    def test_shape_rule_examples(self):
        p, g, peano = self.PEANO, self.GAUSS, numbers(PEANO_ANCHOR)
        # At most 3 from in3: associativity (four sums) rejected, commutativity (two) kept.
        self.check(filters.compile_group_limit({"max": 3, "mpls": ["in3"]}),
                   [p + "(>[7,8,9](in3[7,8,9,4])(>[10,11](in3[9,10,11,4])(>[12](in3[8,10,12,4])(in3[7,12,11,4])))))"],
                   [p + "(>[7,8,9](in3[7,8,9,4])(in3[8,7,9,4])))"])
        # At most 2 from in2 and in3: s(a) = b, a + b = c ⇒ b + a = c rejected.
        self.check(filters.compile_group_limit({"max": 2, "mpls": ["in2", "in3"]}),
                   [p + "(>[7,8](in2[7,8,3])(>[9](in3[7,8,9,4])(in3[8,7,9,4]))))"], [])
        # interval restated: M = [0, n], K limit set of M ⇒ K = [0, n] rejected; ... ⇒ n ∈ K kept.
        self.check(filters.compile_restated("interval", 5),
                   [g + "(>[9,10](interval[1,4,2,9,10])(>[11](limitSet[1,4,10,9,11])(interval[1,4,2,9,11]))))"],
                   [g + "(>[9,10](interval[1,4,2,9,10])(>[11](interval[1,4,2,9,11])(in[9,11]))))"])
        # = restated would reject transitivity a = b, b = c ⇒ a = c.
        self.check(filters.compile_restated("=", 2), [p + "(>[7,8](=[7,8])(>[9](=[8,9])(=[7,9]))))"], [])
        # in3 never nested: a ≤ (a + b) + d and (a · b) · b < a ⇒ b ≤ a rejected;
        # two sums side by side and two sums with one value kept.
        in3 = next(i for i in model.ATOMIC_INTERFACES if i["name"] == "in3")["args"]
        self.check(filters.compile_unnested("in3", in3),
                   [g + "(>[9,10,11](in3[9,10,11,4])(>[12,13](in3[11,12,13,4])(preorder[1,4,9,13]))))",
                    g + "(>[9,10,11](in3[9,10,11,5])(>[12](in3[11,10,12,5])(>[](strictOrder[1,4,12,9])(preorder[1,4,10,9])))))"],
                   [g + "(>[9,10,11](in3[9,10,11,4])(>[12,13](in3[12,10,13,4])(>[](preorder[1,4,9,12])(preorder[1,4,11,13])))))",
                    g + "(>[9,10,11](in3[9,10,11,4])(>[12,13](in3[12,13,11,4])(>[](preorder[1,4,10,12])(preorder[1,4,13,9])))))"])
        # The two-equation policy, one example pair per part.
        [forbid] = filters.compile_equalities({"forbid": ["in2"]}, peano)
        self.check(forbid, [p + "(>[7,8](in2[7,8,3])(>[9](=[8,9])(=[2,9]))))"],
                   [p + "(>[7,8](in2[7,8,3])(>[9,10](in2[9,10,3])(>[]!(=[8,10])!(=[7,9])))))"])
        [first] = filters.compile_equalities({"first_avoids": ["i0", "i1"]}, peano)
        self.check(first, [p + "(>[7,8](in3[7,8,2,5])(>[](=[6,8])(=[2,7]))))"],
                   [p + "(>[7,8](=[7,8])(>[](in3[8,7,2,5])(=[2,8]))))"])
        [conclusion] = filters.compile_equalities({"conclusion_first": ["i0"]}, peano)
        self.check(conclusion, [p + "(>[7,8,9](in3[7,8,9,4])(>[](=[8,9])(=[7,9]))))"],
                   [p + "(>[7,8,9](in3[7,8,9,4])(>[](=[8,9])(=[2,7]))))"])


class BatchCompilerTest(unittest.TestCase):
    def setUp(self):
        self.interfaces = project_interfaces()
        self.definitions = {d["name"]: d for d in mpl_check.library(mpl_check.check_saved_folder(model.DEFINITIONS_DIR))}

    def batch(self, **extra):
        batch = {"tag": "Peano", "anchor": "AnchorPeano", "mpls": with_uses([
            {"name": "in", "count": 2, "max_size_building": 5, "max_size_finished": 5, "combinable": {"2": False}},
            {"name": "fold", "count": 1}, {"name": "AnchorPeano", "count": 0}]),
            "conjecturer": {"max_number_simple_expressions": 5}, "prover": {"maxIterationNumberProof": 22}}
        batch.update(extra)
        batch["mpls"] = with_uses(batch["mpls"])   # a given list too: compile_batch refuses a batch lacking a used MPL
        return batch

    def test_a_batch_with_generation_off_compiles_no_filter(self):
        rules = {"never_conclusion": ["in"], "forbidden_pairs": [["in", "fold"]], "restated": ["in"]}
        on, _ = compiler.compile_batch(self.batch(filters=rules), self.interfaces, self.definitions, "files/definitions")
        self.assertEqual((on["prohibited_heads"], on["prohibited_combinations"]), (["in"], [["in", "fold"]]))
        self.assertEqual(len(on["patterns_to_exclude"]), 1)
        off, _ = compiler.compile_batch(self.batch(filters=rules, generate_conjectures=False), self.interfaces,
                                        self.definitions, "files/definitions")
        self.assertEqual((off["patterns_to_exclude"], off["only_in_head"], off["prohibited_combinations"],
                          off["prohibited_heads"]), ([], [], [], []))

    def test_entries_follow_the_legacy_shape(self):
        config, _ = compiler.compile_batch(self.batch(), self.interfaces, self.definitions, "files/definitions")
        self.assertEqual(list(config)[:5], ["anchor_name", "definitions_dir", "in", "fold", "AnchorPeano"])
        self.assertEqual((config["anchor_name"], config["definitions_dir"]), ("AnchorPeano", "files/definitions"))
        self.assertEqual(config["in"], {
            "arity": 2, "definition_sets": {"1": ["(1)", True], "2": ["P(1)", False]}, "full_mpl": "(in[1,2])",
            "short_mpl": "(in[1,2])", "max_count_per_conjecture": 2, "input_args": ["1"], "output_args": [],
            "uniquely_definable": [], "max_size_expression_building": 5,
            "max_size_expression_finished": 5})
        self.assertEqual(config["fold"]["full_mpl"], "fold.mpl")
        self.assertEqual(config["fold"]["short_mpl"], "(fold[N,s,+,op,f,n,m,p])")
        self.assertEqual(config["fold"]["input_args"], ["m"])
        self.assertEqual(config["fold"]["output_args"], ["p"])
        self.assertEqual(config["parameters"], {"max_number_simple_expressions": 5})
        self.assertEqual(config["prover_parameters"], {"maxIterationNumberProof": 22})

    def test_entries_list_the_slots_never_inducted_on(self):
        # D-795: the slots an interface marks "induction": false reach the entry as no_induction,
        # in slot order; an interface without marks keeps the entry's former shape; any other value asserts.
        plain, _ = compiler.compile_batch(self.batch(), self.interfaces, self.definitions, "files/definitions")
        self.assertNotIn("no_induction", plain["fold"])
        self.assertNotIn("no_induction", plain["in"])
        marked = json.loads(json.dumps(self.interfaces))
        fold = next(i for i in marked["interfaces"] if i["name"] == "fold")
        for slot in fold["args"]:
            if slot["name"] in ("m", "n"):
                slot[model.INDUCTION] = False
        config, _ = compiler.compile_batch(self.batch(), marked, self.definitions, "files/definitions")
        self.assertEqual(config["fold"]["no_induction"], ["n", "m"])
        self.assertEqual({k: v for k, v in config["fold"].items() if k != "no_induction"}, plain["fold"])
        self.assertEqual(config["in"], plain["in"])
        self.assertEqual(list(config["fold"]).index("no_induction"), list(config["fold"]).index("uniquely_definable") + 1)
        fold["args"][0][model.INDUCTION] = True
        with self.assertRaises(AssertionError):
            compiler.compile_batch(self.batch(), marked, self.definitions, "files/definitions")

    def test_guards(self):
        with self.assertRaises(AssertionError):     # anchor missing from the batch
            compiler.compile_batch(self.batch(mpls=[{"name": "in", "count": 1}]), self.interfaces, self.definitions, "files/definitions")
        with self.assertRaises(AssertionError):     # unknown prover parameter
            compiler.compile_batch(self.batch(prover={"noSuchKnob": 1}), self.interfaces, self.definitions, "files/definitions")
        with self.assertRaises(AssertionError):     # deviation on an unknown slot
            compiler.compile_batch(self.batch(mpls=[{"name": "in", "count": 1, "combinable": {"q": True}},
                                                    {"name": "AnchorPeano", "count": 0}]),
                                   self.interfaces, self.definitions, "files/definitions")

    def test_max_operator_output_uses_compiles_and_parses(self):
        compiled, _ = compiler.compile_batch(
            self.batch(conjecturer={"max_number_simple_expressions": 5, "max_operator_output_uses": 2}),
            self.interfaces, self.definitions, "files/definitions")
        self.assertEqual(compiled["parameters"]["max_operator_output_uses"], 2)
        with self.assertRaises(AssertionError):
            compiler.compile_batch(
                self.batch(conjecturer={"max_number_simple_expressions": 5, "max_operator_output_uses": 0}),
                self.interfaces, self.definitions, "files/definitions")
        with self.assertRaises(AssertionError):
            compiler.compile_batch(
                self.batch(conjecturer={"max_number_simple_expressions": 5, "max_operator_output_uses": True}),
                self.interfaces, self.definitions, "files/definitions")

        self.assertEqual(configuration_reader.ConfigurationParameters.from_json({}).max_operator_output_uses, 1)
        self.assertEqual(
            configuration_reader.ConfigurationParameters.from_json({"max_operator_output_uses": 2}).max_operator_output_uses,
            2)
        for bad in (0, -1, True, "2"):
            with self.assertRaises(AssertionError):
                configuration_reader.ConfigurationParameters.from_json({"max_operator_output_uses": bad})

    def fta_batch(self, tag, operators=("+", "*")):
        return {"tag": tag, "anchor": "AnchorFTA", "mpls": with_uses([{"name": "in3", "count": 1},
                                                                       {"name": "AnchorFTA", "count": 0}]),
                "conjecturer": {"commutative_operators": list(operators)}}

    def test_a_law_is_supplied_once_per_run(self):
        # D-735: batches with one anchor share its laws; the first batch that
        # declares an operator is supplied its law, a later one holds it as that batch's theorem.
        first, second = self.fta_batch("FTA1"), self.fta_batch("FTA2")
        laws = compiler.batch_laws(first, self.interfaces)
        self.assertEqual(len(laws), 2)
        self.assertEqual(compiler.run_laws(tree_run({"batches": [self.batch(), first, second]}), self.interfaces),
                         {"Peano": [], "FTA1": laws, "FTA2": []})
        only_plus = self.fta_batch("FTA0", operators=("+",))
        self.assertEqual(compiler.run_laws(tree_run({"batches": [only_plus, first]}), self.interfaces),
                         {"FTA0": laws[:1], "FTA1": laws[1:]})
        # In a tree, a batch is supplied the laws no batch of its root path declares: two branches below Peano each
        # prove them, and a batch below FTA1 holds them as FTA1's theorems.
        fork = tree_run({"batches": [self.batch(), first]})
        fork["configs"] += [dict({"name": "FTA2"}, **{k: v for k, v in second.items() if k != "tag"})]
        fork["batches"] += [{"name": "FTA2", "config": "FTA2", "parent": "Peano"},
                            {"name": "FTA3", "config": "FTA2", "parent": "FTA1"}]
        self.assertEqual(compiler.run_laws(fork, self.interfaces),
                         {"Peano": [], "FTA1": laws, "FTA3": [], "FTA2": laws})

    def test_a_batch_supplied_no_law_names_no_law_file(self):
        configs = "files/runs/demo/configs"
        alone, _ = compiler.compile_batch(self.fta_batch("FTA1"), self.interfaces, self.definitions,
                                          "files/definitions", compiled_configs=configs)
        self.assertEqual(alone["external_conjectures_file"], configs + "/ConjecturesFTA1.txt")
        held, _ = compiler.compile_batch(self.fta_batch("FTA2"), self.interfaces, self.definitions,
                                         "files/definitions", compiled_configs=configs, supplied_laws=[])
        self.assertNotIn("external_conjectures_file", held)
        with self.assertRaises(AssertionError):     # a supplied law the batch does not declare
            compiler.compile_batch(self.fta_batch("FTA2", operators=("+",)), self.interfaces, self.definitions,
                                   "files/definitions", compiled_configs=configs,
                                   supplied_laws=compiler.batch_laws(self.fta_batch("FTA1"), self.interfaces))

    def test_default_anchor(self):
        self.assertEqual(compiler.default_anchor("Gauss"), "AnchorGauss")

    def test_tags_name_their_config(self):
        compiler.check_tag("IncubatorPeano1")
        # A tag names its config and its batch's folder, so the run folder's own entries are no tags, whatever
        # their capitals.
        for tag in ("Visu", "Bad-Tag", "", "configs", "Proof_Graphs", "BOOKS", "books"):
            with self.subTest(tag=tag), self.assertRaises(AssertionError):
                compiler.check_tag(tag)
        with self.assertRaises(AssertionError):
            compiler.compile_batch(self.batch(tag="Visu"), self.interfaces, self.definitions, "files/definitions")

    def test_two_tags_that_differ_only_in_capitals_do_not_compile(self):
        # A tag names its batch's folder, and the file systems of Windows and macOS do not tell capitals apart.
        run = model.load_run("main")
        run["batches"].append({"name": "ent1", "config": "ENT1", "parent": "FTA2"})
        with self.assertRaisesRegex(AssertionError, "differ only in capitals"):
            compiler.compile_run(run, self.interfaces)

    def test_a_batch_needs_its_anchor(self):
        for anchor in ("", "NoSuchAnchor"):
            with self.assertRaises(AssertionError):
                compiler.compile_batch(self.batch(anchor=anchor), self.interfaces, self.definitions, "files/definitions")

    def test_usage_values_have_their_types(self):
        for field, value in (("count", 1.5), ("count", -1), ("max_size_building", "5"), ("negation", "yes"),
                             ("negated_conclusion", 1), ("positive_premise", "no"),
                             ("special_shapes", "yes"), ("domain", 1),
                             ("incubator_equality_head", "no"), ("min_size", -1)):
            with self.subTest(field=field, value=value), self.assertRaises(AssertionError):
                compiler.compile_batch(self.batch(mpls=[{"name": "in", field: value}, {"name": "AnchorPeano", "count": 0}]),
                                       self.interfaces, self.definitions, "files/definitions")
        config, _ = compiler.compile_batch(self.batch(mpls=[{"name": "in", "count": 1, "min_size": 2, "negation": False},
                                                            {"name": "AnchorPeano", "count": 0}]),
                                           self.interfaces, self.definitions, "files/definitions")
        self.assertEqual((config["in"]["min_size_expression"], config["in"]["allow_negation"]), (2, False))
        self.assertNotIn("allow_negated_conclusion", config["in"])   # unset: the reader's default (no)

    def test_positive_premise_compiles_only_when_stated(self):
        # "May be a positive premise" is yes by default: only a stated value reaches the config.
        config, _ = compiler.compile_batch(self.batch(mpls=[{"name": "in", "count": 1, "negation": True},
                                                            {"name": "AnchorPeano", "count": 0}]),
                                           self.interfaces, self.definitions, "files/definitions")
        self.assertNotIn("allow_positive_premise", config["in"])
        config, _ = compiler.compile_batch(self.batch(mpls=[{"name": "in", "count": 1, "negation": True,
                                                             "positive_premise": False},
                                                            {"name": "AnchorPeano", "count": 0}]),
                                           self.interfaces, self.definitions, "files/definitions")
        self.assertIs(config["in"]["allow_positive_premise"], False)
        self.assertEqual(config["in"]["allow_negation"], True)

    def test_negated_conclusion_compiles_apart_from_negation(self):
        # The conclusion's switch is its own key: premise negation alone never sets it (Peano keeps its = premises).
        config, _ = compiler.compile_batch(self.batch(mpls=[{"name": "in", "count": 1, "negation": True},
                                                            {"name": "AnchorPeano", "count": 0}]),
                                           self.interfaces, self.definitions, "files/definitions")
        self.assertEqual(config["in"]["allow_negation"], True)
        self.assertNotIn("allow_negated_conclusion", config["in"])
        config, _ = compiler.compile_batch(self.batch(mpls=[{"name": "in", "count": 1, "negated_conclusion": True},
                                                            {"name": "AnchorPeano", "count": 0}]),
                                           self.interfaces, self.definitions, "files/definitions")
        self.assertEqual(config["in"]["allow_negated_conclusion"], True)
        self.assertNotIn("allow_negation", config["in"])

    def test_special_shapes_and_domain_compile_only_when_stated(self):
        # Special shapes and domain default to off: omitted when unset, written when set,
        # read back by configuration_reader, and include count=0 MPL slot rules in slot_values.
        config, _ = compiler.compile_batch(
            self.batch(mpls=[{"name": "in", "count": 1}, {"name": "AnchorPeano", "count": 0}]),
            self.interfaces, self.definitions, "files/definitions")
        self.assertNotIn("allow_special_shapes", config["in"])
        self.assertNotIn("allow_as_domain", config["in"])

        batch = self.batch(
            mpls=[{"name": "in", "count": 1, "domain": True},
                  {"name": "in3", "count": 0, "special_shapes": True},
                  {"name": "AnchorPeano", "count": 0}],
            filters={"slots": {"in3": {"4": {"only": ["+"]}}, "in": {"2": {"only": ["N"]}}}},
        )
        config, _ = compiler.compile_batch(batch, self.interfaces, self.definitions, "files/definitions")
        self.assertIs(config["in"]["allow_as_domain"], True)
        self.assertNotIn("allow_special_shapes", config["in"])
        self.assertIs(config["in3"]["allow_special_shapes"], True)
        self.assertNotIn("allow_as_domain", config["in3"])
        self.assertIn("in3", config.get("slot_values", {}))
        self.assertIn("in", config.get("slot_values", {}))

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ConfigTest.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            reader = configuration_reader.configuration_reader(path)
            self.assertIs(reader["in"].allow_as_domain, True)
            self.assertIs(reader["in"].allow_special_shapes, False)
            self.assertIs(reader["in3"].allow_special_shapes, True)
            self.assertIs(reader["in3"].allow_as_domain, False)
            self.assertIs(reader["AnchorPeano"].allow_special_shapes, False)

            bad = json.loads(json.dumps(config))
            bad["in"]["allow_as_domain"] = "yes"
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(AssertionError):
                configuration_reader.configuration_reader(path)

        # Invalid role/type combinations reject cleanly during batch compilation.
        for bad_mpl in (
            {"name": "in", "count": 0, "special_shapes": True},          # relation with 0 outputs
            {"name": "AnchorPeano", "count": 0, "special_shapes": True}, # 0 inputs and 0 outputs
            {"name": "interval", "count": 0, "special_shapes": True},    # P(1) output, not (1)
            {"name": "in3", "count": 0, "domain": True},                 # operator with output
            {"name": "AnchorPeano", "count": 0, "domain": True},         # 0 inputs
        ):
            mpls = [bad_mpl] + ([{"name": "AnchorPeano", "count": 0}] if bad_mpl["name"] != "AnchorPeano" else [])
            with self.subTest(bad_mpl=bad_mpl), self.assertRaises(AssertionError):
                compiler.compile_batch(self.batch(mpls=mpls), self.interfaces, self.definitions, "files/definitions")

        # Main batches accept non-(1) output operators for special_shapes, while
        # incubator_mode restricts allow_special_shapes to (1)-typed outputs.
        non_num_ifaces = json.loads(json.dumps(self.interfaces))
        seq_iface = next(i for i in non_num_ifaces["interfaces"] if i["name"] == "sequence")
        for slot in seq_iface["args"]:
            if slot["name"] == "m":
                slot["role"] = "input"
            elif slot["name"] == "seq":
                slot["role"] = "output"
        main_non_num, _ = compiler.compile_batch(
            self.batch(mpls=[
                {"name": "sequence", "count": 0, "special_shapes": True},
                {"name": "interval", "count": 0},
                {"name": "fXY", "count": 0},
                {"name": "in", "count": 0},
                {"name": "AnchorPeano", "count": 0},
            ]),
            non_num_ifaces,
            self.definitions,
            "files/definitions",
        )
        self.assertIs(main_non_num["sequence"]["allow_special_shapes"], True)
        with self.assertRaises(AssertionError):
            compiler.compile_batch(
                self.batch(
                    prover={"incubator_mode": True, "maxIterationNumberProof": 22},
                    mpls=[
                        {"name": "sequence", "count": 0, "special_shapes": True},
                        {"name": "interval", "count": 0},
                        {"name": "fXY", "count": 0},
                        {"name": "in", "count": 0},
                        {"name": "AnchorPeano", "count": 0},
                    ],
                ),
                non_num_ifaces,
                self.definitions,
                "files/definitions",
            )

    def test_incubator_equality_head_compiles_only_when_stated(self):
        # incubator_equality_head defaults to yes: omitted when unset, written when stated,
        # read back by configuration_reader, and restricted to single-output operators.
        config, _ = compiler.compile_batch(
            self.batch(mpls=[{"name": "in3", "count": 1}, {"name": "AnchorPeano", "count": 0}]),
            self.interfaces, self.definitions, "files/definitions")
        self.assertNotIn("incubator_equality_head", config["in3"])

        batch = self.batch(
            mpls=[{"name": "in3", "count": 1, "incubator_equality_head": False},
                  {"name": "in2", "count": 1, "incubator_equality_head": True},
                  {"name": "AnchorPeano", "count": 0}],
        )
        config, _ = compiler.compile_batch(batch, self.interfaces, self.definitions, "files/definitions")
        self.assertIs(config["in3"]["incubator_equality_head"], False)
        self.assertIs(config["in2"]["incubator_equality_head"], True)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ConfigTest.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            reader = configuration_reader.configuration_reader(path)
            self.assertIs(reader["in3"].incubator_equality_head, False)
            self.assertIs(reader["in2"].incubator_equality_head, True)
            self.assertIs(reader["AnchorPeano"].incubator_equality_head, True)

            bad = json.loads(json.dumps(config))
            bad["in3"]["incubator_equality_head"] = "no"
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(AssertionError):
                configuration_reader.configuration_reader(path)

        for bad_mpl in (
            {"name": "in", "count": 0, "incubator_equality_head": False},
            {"name": "AnchorPeano", "count": 0, "incubator_equality_head": False},
        ):
            mpls = [bad_mpl] + ([{"name": "AnchorPeano", "count": 0}] if bad_mpl["name"] != "AnchorPeano" else [])
            with self.subTest(bad_mpl=bad_mpl), self.assertRaises(AssertionError):
                compiler.compile_batch(self.batch(mpls=mpls), self.interfaces, self.definitions, "files/definitions")

    def test_incubator_back_reformulation_compiles_only_when_stated(self):
        # incubator_back_reformulation defaults to yes: omitted when unset, written when stated,
        # read back by configuration_reader, and restricted to single-output operators.
        config, _ = compiler.compile_batch(
            self.batch(mpls=[{"name": "in3", "count": 1}, {"name": "AnchorPeano", "count": 0}]),
            self.interfaces, self.definitions, "files/definitions")
        self.assertNotIn("incubator_back_reformulation", config["in3"])

        batch = self.batch(
            mpls=[{"name": "in3", "count": 1, "incubator_back_reformulation": False},
                  {"name": "in2", "count": 1, "incubator_back_reformulation": True},
                  {"name": "AnchorPeano", "count": 0}],
        )
        config, _ = compiler.compile_batch(batch, self.interfaces, self.definitions, "files/definitions")
        self.assertIs(config["in3"]["incubator_back_reformulation"], False)
        self.assertIs(config["in2"]["incubator_back_reformulation"], True)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ConfigTest.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            reader = configuration_reader.configuration_reader(path)
            self.assertIs(reader["in3"].incubator_back_reformulation, False)
            self.assertIs(reader["in2"].incubator_back_reformulation, True)
            self.assertIs(reader["AnchorPeano"].incubator_back_reformulation, True)

            bad = json.loads(json.dumps(config))
            bad["in3"]["incubator_back_reformulation"] = "no"
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(AssertionError):
                configuration_reader.configuration_reader(path)

        for bad_mpl in (
            {"name": "in", "count": 0, "incubator_back_reformulation": False},
            {"name": "AnchorPeano", "count": 0, "incubator_back_reformulation": False},
            {"name": "in3", "count": 1, "incubator_equality_head": False, "incubator_back_reformulation": True},
        ):
            mpls = [bad_mpl] + ([{"name": "AnchorPeano", "count": 0}] if bad_mpl["name"] != "AnchorPeano" else [])
            with self.subTest(bad_mpl=bad_mpl), self.assertRaises(AssertionError):
                compiler.compile_batch(self.batch(mpls=mpls), self.interfaces, self.definitions, "files/definitions")

    def test_incubator_broadcast_compiles_for_any_mpl_and_validates_type(self):
        # incubator_broadcast defaults to yes: omitted when unset, compiles for both relations and operators,
        # reads back via configuration_reader, and asserts on non-boolean values.
        config, _ = compiler.compile_batch(
            self.batch(mpls=[{"name": "in", "count": 1}, {"name": "in3", "count": 1}, {"name": "AnchorPeano", "count": 0}]),
            self.interfaces, self.definitions, "files/definitions")
        self.assertNotIn("incubator_broadcast", config["in"])
        self.assertNotIn("incubator_broadcast", config["in3"])

        batch = self.batch(
            mpls=[{"name": "in", "count": 1, "incubator_broadcast": False},
                  {"name": "in3", "count": 1, "incubator_broadcast": True},
                  {"name": "AnchorPeano", "count": 0}],
        )
        config, _ = compiler.compile_batch(batch, self.interfaces, self.definitions, "files/definitions")
        self.assertIs(config["in"]["incubator_broadcast"], False)
        self.assertIs(config["in3"]["incubator_broadcast"], True)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ConfigTest.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            reader = configuration_reader.configuration_reader(path)
            self.assertIs(reader["in"].incubator_broadcast, False)
            self.assertIs(reader["in3"].incubator_broadcast, True)
            self.assertIs(reader["AnchorPeano"].incubator_broadcast, True)

            bad = json.loads(json.dumps(config))
            bad["in"]["incubator_broadcast"] = "no"
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(AssertionError):
                configuration_reader.configuration_reader(path)

        with self.assertRaises(AssertionError):
            compiler.compile_batch(
                self.batch(mpls=[{"name": "in", "count": 1, "incubator_broadcast": "no"}, {"name": "AnchorPeano", "count": 0}]),
                self.interfaces, self.definitions, "files/definitions")

    def test_incubator_negated_head_contradiction_compiles_for_any_mpl_and_validates_type(self):
        # incubator_negated_head_contradiction defaults to no: omitted when unset, compiles for any MPL,
        # reads back via configuration_reader, and asserts on non-boolean values.
        config, _ = compiler.compile_batch(
            self.batch(mpls=[{"name": "in", "count": 1}, {"name": "in3", "count": 1}, {"name": "AnchorPeano", "count": 0}]),
            self.interfaces, self.definitions, "files/definitions")
        self.assertNotIn("incubator_negated_head_contradiction", config["in"])
        self.assertNotIn("incubator_negated_head_contradiction", config["in3"])

        batch = self.batch(
            mpls=[{"name": "in", "count": 1, "incubator_negated_head_contradiction": True},
                  {"name": "in3", "count": 1, "incubator_negated_head_contradiction": False},
                  {"name": "AnchorPeano", "count": 0}],
        )
        config, _ = compiler.compile_batch(batch, self.interfaces, self.definitions, "files/definitions")
        self.assertIs(config["in"]["incubator_negated_head_contradiction"], True)
        self.assertIs(config["in3"]["incubator_negated_head_contradiction"], False)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ConfigTest.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            reader = configuration_reader.configuration_reader(path)
            self.assertIs(reader["in"].incubator_negated_head_contradiction, True)
            self.assertIs(reader["in3"].incubator_negated_head_contradiction, False)
            self.assertIs(reader["AnchorPeano"].incubator_negated_head_contradiction, False)

            bad = json.loads(json.dumps(config))
            bad["in"]["incubator_negated_head_contradiction"] = "yes"
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(AssertionError):
                configuration_reader.configuration_reader(path)

        with self.assertRaises(AssertionError):
            compiler.compile_batch(
                self.batch(mpls=[{"name": "in", "count": 1, "incubator_negated_head_contradiction": "yes"},
                                 {"name": "AnchorPeano", "count": 0}]),
                self.interfaces, self.definitions, "files/definitions")

    def test_unknown_keys_assert(self):
        # A key the page does not know would be invisible there and silently left out of the configs.
        anchor = {"name": "AnchorPeano", "count": 0}
        cases = [
            ("usage", self.batch(mpls=[{"name": "in", "count": 1, "before_existence": 5}, anchor])),
            ("usage", self.batch(mpls=[{"name": "in", "count": 1, "existence": True}, anchor])),
            ("batch", dict(self.batch(), colour="blue")),
            ("filters", self.batch(filters={"never_head": ["in"]})),
            ("slot rule", self.batch(filters={"slots": {"in": {"2": {"never": ["N"], "always": ["N"]}}}})),
            ("group limit", self.batch(filters={"group_limits": [{"max": 1, "mpls": ["in"], "min": 0}]})),
        ]
        for what, batch in cases:
            with self.subTest(what=what), self.assertRaisesRegex(AssertionError, "unknown setting"):
                compiler.compile_batch(batch, self.interfaces, self.definitions, "files/definitions")
        with self.assertRaisesRegex(AssertionError, "unknown setting colour"):
            compiler.compile_run({"mpl_folder": "files/definitions", "batches": [], "colour": "blue"},
                                 self.interfaces, self.definitions, {})

    def test_parameter_values_have_their_kinds(self):
        bad = [("prover", {"maxIterationNumberProof": 2.5}), ("prover", {"weak_induction": 1}),
               ("conjecturer", {"max_values_for_def_sets": {"P(2)": 1}}),
               ("conjecturer", {"max_values_for_def_sets": {"(1)": "3"}}),
               ("conjecturer", {"max_complexity_if_anchor_parameter_connected_finished": {"(1)": [1]}}),
               ("conjecturer", {"simple_facts_parameters": ["a"]}),
               ("prover", {"never_fired_definition_sets": ["(2)"]}),
               ("prover", {"never_fired_definition_sets": ["(1)", "(1)"]}),
               ("prover", {"never_fired_definition_sets": "(1)"})]
        for section, value in bad:
            with self.subTest(value=value), self.assertRaises(AssertionError):
                compiler.compile_batch(self.batch(**{section: value}), self.interfaces, self.definitions, "files/definitions")
        compiler.compile_batch(self.batch(conjecturer={"max_complexity_if_anchor_parameter_connected_finished":
                                                       {"(1)": [4, 100], "P(1)": 3}},
                                          prover={"weak_induction": True}), self.interfaces, self.definitions, "files/definitions")
        config, _report = compiler.compile_batch(self.batch(prover={"never_fired_definition_sets": ["(1)", "P(1)"]}),
                                                 self.interfaces, self.definitions, "files/definitions")
        self.assertEqual(config["prover_parameters"]["never_fired_definition_sets"], ["(1)", "P(1)"])

    def test_visu_config_is_compiled_from_the_mpl_folder(self):
        run = tree_run({"mpl_folder": "files/definitions", "batches": [
            {"tag": "IncubatorPeano1", "anchor": "AnchorIncubator8"}, {"tag": "Peano", "anchor": "AnchorPeano"},
            {"tag": "Gauss", "anchor": "AnchorGauss"}, {"tag": "FTA", "anchor": "AnchorFTA"}]})
        self.assertEqual(compiler.external_anchors(run), ["AnchorPeano", "AnchorGauss"])
        self.assertEqual(compiler.external_anchors(tree_run({"batches": [{"tag": "FTA", "anchor": "AnchorFTA"}]})), [])
        # In a tree, an anchor is external when a main batch lies below its batch: Gauss and FTA forked after Peano
        # are tips, so only Peano's anchor is.
        fork = json.loads(json.dumps(run))
        next(b for b in fork["batches"] if b["name"] == "FTA")["parent"] = "Peano"
        self.assertEqual(compiler.external_anchors(fork), ["AnchorPeano"])
        visu = compiler.compile_visu(run, self.interfaces, self.definitions)
        self.assertEqual(list(visu)[:4], ["definitions_dir", "external_anchors", "in", "="])
        self.assertEqual(visu["definitions_dir"], "files/definitions")
        names = [n for n, v in visu.items() if isinstance(v, dict)]
        ok = [i["name"] for i in self.interfaces["interfaces"] if i["name"] in self.definitions and self.definitions[i["name"]]["ok"]]
        self.assertEqual(names, ok)
        self.assertTrue(all(set(visu[n]) <= set(compiler.VISU_FIELDS) for n in names))
        self.assertEqual((visu["appendToSequence"]["input_args"], visu["appendToSequence"]["output_args"]), (["n", "a", "f"], ["g"]))
        self.assertEqual(visu["fold"]["full_mpl"], "fold.mpl")
        # Every folder MPL carries its notation for the books; the atomic MPLs read as fixed.
        self.assertEqual(visu["fold"]["notation"], next(i for i in self.interfaces["interfaces"]
                                                        if i["name"] == "fold")["notation"])
        self.assertNotIn("notation", visu["in"])
        with self.assertRaises(AssertionError):     # a batch may not take the visu config's name
            compiler.compile_batch(self.batch(tag="Visu"), self.interfaces, self.definitions, "files/definitions")

    def test_anchor_chapter_title_reaches_only_the_visualization_config(self):
        named = json.loads(json.dumps(self.interfaces))
        anchor = next(i for i in named["interfaces"] if i["name"] == "AnchorPeano")
        anchor["anchor_chapter_title"] = "Peano arithmetic axioms"
        run = tree_run({"mpl_folder": "files/definitions", "batches": [{"tag": "Peano", "anchor": "AnchorPeano"}]})
        self.assertEqual(compiler.compile_visu(run, named, self.definitions)["AnchorPeano"]["anchor_chapter_title"],
                         "Peano arithmetic axioms")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ConfigVisu.json"
            path.write_text(json.dumps(compiler.compile_visu(run, named, self.definitions)), encoding="utf-8")
            reader = configuration_reader.configuration_reader(path)
            self.assertEqual(reader["AnchorPeano"].anchor_chapter_title, "Peano arithmetic axioms")
            self.assertEqual(reader["in"].anchor_chapter_title, "")
        batch, _ = compiler.compile_batch(self.batch(), named, self.definitions, "files/definitions")
        self.assertNotIn("anchor_chapter_title", batch["AnchorPeano"])
        for invalid in ("", "   ", 4):
            anchor["anchor_chapter_title"] = invalid
            with self.assertRaisesRegex(AssertionError, "nonempty text"):
                compiler.compile_visu(run, named, self.definitions)
        del anchor["anchor_chapter_title"]
        next(i for i in named["interfaces"] if i["name"] == "fold")["anchor_chapter_title"] = "Wrong owner"
        with self.assertRaisesRegex(AssertionError, "only an anchor"):
            compiler.compile_visu(run, named, self.definitions)

    def test_names_in_proofs_reach_the_visu_config_only(self):
        lettered = json.loads(json.dumps(self.interfaces))
        letters = {"in3": {"1": "a,b,c", "2": "b, c", "3": "c"}, "fold": {"m": "m,n,k", "p": "p"}}
        lists = {"in3": {"1": ["a", "b", "c"], "2": ["b", "c"], "3": ["c"]}, "fold": {"m": ["m", "n", "k"], "p": ["p"]}}
        for entry in lettered["interfaces"]:
            for slot in entry["args"]:
                slot.pop(model.PREFERRED_NAME, None)
                if slot["name"] in letters.get(entry["name"], {}):
                    slot[model.PREFERRED_NAME] = letters[entry["name"]][slot["name"]]
        run = tree_run({"mpl_folder": "files/definitions", "batches": [{"tag": "Peano", "anchor": "AnchorPeano"}]})
        visu = compiler.compile_visu(run, lettered, self.definitions)
        # The visu config lists each slot's letters in order of preference.
        self.assertEqual(visu["in3"]["preferred_names"], lists["in3"])
        self.assertEqual(visu["fold"]["preferred_names"], lists["fold"])
        self.assertNotIn("preferred_names", visu["in"])
        # The batch configs, which the prover reads, never carry them.
        batch = self.batch(mpls=self.batch()["mpls"] + [{"name": "in3", "count": 1}])
        config, _ = compiler.compile_batch(batch, lettered, self.definitions, "files/definitions")
        plain, _ = compiler.compile_batch(batch, project_interfaces_without_letters(), self.definitions, "files/definitions")
        self.assertEqual(config, plain)
        # The reader of the visu config hands them on per MPL.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ConfigVisu.json"
            path.write_text(json.dumps(visu), encoding="utf-8")
            reader = configuration_reader.configuration_reader(path)
            self.assertEqual(reader["in3"].preferred_names, {"1": ("a", "b", "c"), "2": ("b", "c"), "3": ("c",)})
            self.assertEqual(reader["in"].preferred_names, {})


    def test_folders_a_run_cannot_use_do_not_compile(self):
        incubator = {"theorems_folder": "incubator/theorems", "raw_proof_graph_folder": "incubator/raw_proof_graph"}
        compiler.compile_batch(self.batch(tag="IncubatorPeano1", **incubator), self.interfaces, self.definitions,
                               "files/definitions")
        refused = [("IncubatorPeano1", {**incubator, "theorems_folder": "theorems"},
                    "IncubatorPeano1: an incubator batch keeps its theorems in incubator/theorems"),
                   ("IncubatorPeano1", {"theorems_folder": "incubator/theorems"},
                    "IncubatorPeano1: an incubator batch writes its proof chapters to incubator/raw_proof_graph"),
                   ("Peano", {"theorems_folder": "incubator/theorems"},
                    "Peano: incubator/theorems is the incubator batches'"),
                   ("Peano", {"raw_proof_graph_folder": "./incubator/raw_proof_graph/"},
                    "Peano: incubator/raw_proof_graph is the incubator batches'")]
        for tag, folders, message in refused:
            with self.subTest(tag=tag, folders=folders), self.assertRaisesRegex(AssertionError, message):
                compiler.compile_batch(self.batch(tag=tag, **folders), self.interfaces, self.definitions,
                                       "files/definitions")
        compiler.compile_batch(self.batch(theorems_folder="peano/theorems", raw_proof_graph_folder="peano/raw"),
                               self.interfaces, self.definitions, "files/definitions")
        with self.assertRaisesRegex(AssertionError, "Peano: a background theorems folder"):
            compiler.compile_batch(self.batch(background_theorems_folder="theorems"), self.interfaces,
                                   self.definitions, "files/definitions")

    def test_a_run_refuses_a_batch_folder_that_is_not_its_own(self):
        main = model.load_run("main")
        names = ("IncubatorPeano1", "IncubatorPeano2", "Peano")
        family = [config_named(main, name) for name in names]
        run = dict(main, configs=family, batches=chain(*names))
        compiler.compile_run(run, self.interfaces)
        for raw, message in ((".", "names a folder relative to the batch's folder"),
                             ("theorems", "Peano: its raw proof-graph folder theorems is the run's theorems folder"),
                             ("GL_binaries", "Peano: its raw proof-graph folder GL_binaries is the compiled registries"),
                             ("books", "Peano: its raw proof-graph folder books is the proof books"),
                             ("books/raw", "lies in the proof books")):
            with self.subTest(raw=raw):
                peano = dict(family[2], raw_proof_graph_folder=raw)
                with self.assertRaisesRegex(AssertionError, message):
                    compiler.compile_run(dict(run, configs=family[:2] + [peano]), self.interfaces)
        # A batch's folders of its own, apart from every folder the run keeps, compile: they lie in its own subfolder.
        peano = dict(family[2], theorems_folder="peano/theorems", raw_proof_graph_folder="peano/raw")
        compiler.compile_run(dict(run, configs=family[:2] + [peano]), self.interfaces)

    def test_the_run_folders_lie_apart_from_its_mpl_and_config_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "files" / "runs" / "demo"
            mpls, configs = root / "mpls", root / "configs"
            problems = batch_folders.run_folder_problems(
                root, [("Peano", "mpls/peano", None), ("Gauss", None, "configs")], [mpls], [configs])
            self.assertEqual(len(problems), 2)
            self.assertIn("Peano: its theorems folder mpls/peano lies in the run's MPL folder (mpls)", problems[0])
            self.assertIn("Gauss: its raw proof-graph folder configs is the run's config folder (configs)", problems[1])
            # An MPL folder around the run's folder holds every batch folder.
            outer = batch_folders.run_folder_problems(root, [("Peano", None, None)], [root.parent], [configs])
            self.assertEqual(len(outer), 2)
            self.assertTrue(all("lies in the run's MPL folder" in problem for problem in outer), outer)
            self.assertEqual(batch_folders.run_folder_problems(
                root, [("Peano", "peano", "peano_raw")], [Path(directory).resolve() / "files" / "definitions"],
                [configs]), [])

    def test_the_folder_rules_of_one_batch_compare_names_in_the_run_folder(self):
        self.assertEqual(batch_folders.folder_problems("Peano", None, None, None), [])
        self.assertEqual(batch_folders.folder_problems("IncubatorGauss1", "./incubator/theorems/",
                                                       "incubator\\raw_proof_graph", None), [])
        self.assertEqual(batch_folders.folder_problems("IncubatorGauss1", None, None, None), [
            "IncubatorGauss1: an incubator batch keeps its theorems in incubator/theorems, not theorems (the default)",
            "IncubatorGauss1: an incubator batch writes its proof chapters to incubator/raw_proof_graph, not "
            "raw_proof_graph (the default)"])
        background = batch_folders.folder_problems("Peano", None, None, "theorems")
        self.assertEqual(len(background), 1)
        self.assertIn("Peano: a background theorems folder (theorems) is not supported", background[0])

    @staticmethod
    def setting_help(setting):
        """The help text of a Basics setting as the page shows it: the JavaScript string parts joined."""
        app = (ROOT / "python" / "configurator" / "static" / "app.js").read_text(encoding="utf-8")
        start = app.index(f'textSetting(b, "{setting}"')
        return re.sub(r'"\s*\+\s*"', "", app[start:app.index("]", start)])

    def test_the_raw_folder_help_says_it_lies_in_the_batchs_folder_and_starts_empty(self):
        help_text = self.setting_help("raw_proof_graph_folder")
        for part in ("inside its own folder", "it starts empty", "files/runs/main/Peano/raw_proof_graph"):
            self.assertIn(part, help_text)

    def test_the_theorems_folder_help_says_the_run_composes_it_and_keeps_the_batchs_own_lists(self):
        help_text = self.setting_help("theorems_folder")
        for part in ("inside its own folder files/runs/<run>/<batch>/", "the batches above it in the tree with the same "
                     "theorems folder proved", "keeps only the batch's own lists"):
            self.assertIn(part, help_text)

    def test_the_catalog_marks_the_incubator_only_settings(self):
        sections = (("conjecturer", catalog.CONJECTURER_PARAMETERS), ("prover", catalog.PROVER_PARAMETERS))
        marked = {section: sorted(e["key"] for e in entries if e["incubator_only"]) for section, entries in sections}
        self.assertEqual(marked, {"conjecturer": ["anchor_fact_letter", "fact_variable_kinds", "incubator_mode"],
                                  "prover": ["ban_disintegration", "incubator_mode", "skip_ce_filter", "skip_eq_classes"]})
        # Run main sets each of them in an incubator and in none of its main batches; a main batch that generates no
        # conjectures also skips the counterexample filter (the human: "No conjecturer - no CE filter").
        main = model.load_run("main")
        for section, keys in marked.items():
            for key in keys:
                setters = [c for c in main["configs"] if key in c[section]]
                self.assertTrue(setters and all(
                    c["name"].startswith("Incubator")
                    or (key == "skip_ce_filter" and c.get("generate_conjectures") is False) for c in setters),
                    (section, key, [c["name"] for c in setters]))

    def test_a_main_batch_skips_the_counterexample_filter_only_without_a_conjecturer(self):
        # The counterexample filter tests generated conjectures: run main skips it in the incubators and in the main
        # batches that generate none (the human: "No conjecturer - no CE filter"). The catalog marks it incubator-only,
        # so a main config copied from an incubator's, which generates conjectures, drops it.
        self.assertTrue(next(e for e in catalog.PROVER_PARAMETERS if e["key"] == "skip_ce_filter")["incubator_only"])
        main = model.load_run("main")
        skipping = [c["name"] for c in main["configs"]
                    if not c["name"].startswith("Incubator") and c["prover"].get("skip_ce_filter")]
        self.assertTrue(skipping)
        for config in main["configs"]:
            if config["name"] in skipping:
                self.assertIs(config.get("generate_conjectures"), False, config["name"])

    def test_a_run_with_replayed_batches_lets_a_main_batch_keep_folders_of_its_own(self):
        # Every batch keeps the folders its config names in its own subfolder, and the shortcut runs its batches
        # there again, so a run whose shortcut runs several batches compiles with a main batch in folders of its own.
        run = model.load_run("main")
        self.assertGreater(run_tree.shortcut_count(run["batches"], run_tree.tips(run["batches"])[0]), 1)
        peano = config_named(run, "Peano")
        peano.update(theorems_folder="peano/theorems", raw_proof_graph_folder="peano/raw")
        configs, _, _ = compiler.compile_run(run, self.interfaces)
        self.assertEqual((configs["Peano"]["theorems_folder"], configs["Peano"]["raw_proof_graph_folder"]),
                         ("peano/theorems", "peano/raw"))

FOLDER = ROOT / "files" / "definitions"


class BatchUsesTest(unittest.TestCase):
    """A batch uses every MPL its MPLs use (Rule 42: the configurator compiled a batch of in and AnchorPeano alone,
    and the native compiler stopped on it with "Definition argument count mismatch")."""

    def setUp(self):
        self.interfaces = project_interfaces()
        self.definitions = {d["name"]: d for d in mpl_check.library(mpl_check.check_saved_folder(model.DEFINITIONS_DIR))}

    def test_the_library_lists_what_each_mpl_uses(self):
        self.assertEqual(self.definitions["in"]["uses"], [])
        self.assertIn("NaturalNumbers", self.definitions["AnchorPeano"]["uses"])

    def test_a_batch_missing_an_mpl_its_anchor_uses_is_refused(self):
        batch = {"tag": "Peano", "anchor": "AnchorPeano",
                 "mpls": [{"name": "in", "count": 1}, {"name": "AnchorPeano", "count": 0}]}
        with self.assertRaisesRegex(AssertionError, "Peano: AnchorPeano uses NaturalNumbers, which the batch does not "
                                                    "use; use it in the batch too"):
            compiler.compile_batch(batch, self.interfaces, self.definitions, "files/definitions")

    def test_a_batch_using_every_mpl_its_mpls_use_compiles(self):
        batch = {"tag": "Peano", "anchor": "AnchorPeano",
                 "mpls": with_uses([{"name": "in", "count": 1}, {"name": "AnchorPeano", "count": 0}])}
        config, _ = compiler.compile_batch(batch, self.interfaces, self.definitions, "files/definitions")
        self.assertIn("NaturalNumbers", config)

class ParameterRangeTest(unittest.TestCase):
    """The compile refuses a setting outside the range its catalog entry states (Rule 42: the run page took 65536 for
    Facts matched per round, and only the native compiler stopped on it, after Save had kept the run as a draft)."""

    ENTRY = catalog.PROVER_BY_KEY["maxNumberFilteredStatements"]

    def test_a_value_outside_the_range_is_refused_with_the_label_and_the_range(self):
        for value in (0, 65536):
            with self.subTest(value=value), self.assertRaisesRegex(AssertionError, re.escape(
                    f"HWD2: Facts matched per round (maxNumberFilteredStatements) must be from 1 to 65535, found {value}")):
                compiler.check_parameter("HWD2", self.ENTRY, value)
        for value in (1, 16384, 65535):
            compiler.check_parameter("HWD2", self.ENTRY, value)

    def test_the_run_page_check_refuses_the_batch(self):
        # The page's check and Save compile each batch (compile_run, compile_batch); the setting fails there.
        definitions = {d["name"]: d for d in mpl_check.library(mpl_check.check_saved_folder(model.DEFINITIONS_DIR))}
        batch = {"tag": "Peano", "anchor": "AnchorPeano",
                 "mpls": with_uses([{"name": "in", "count": 1}, {"name": "AnchorPeano", "count": 0}]),
                 "prover": {"maxNumberFilteredStatements": 65536}}
        with self.assertRaisesRegex(AssertionError, "Peano: Facts matched per round .* must be from 1 to 65535"):
            compiler.compile_batch(batch, project_interfaces(), definitions, "files/definitions")
        batch["prover"]["maxNumberFilteredStatements"] = 65535
        config, _ = compiler.compile_batch(batch, project_interfaces(), definitions, "files/definitions")
        self.assertEqual(config["prover_parameters"], {"maxNumberFilteredStatements": 65535})

    def test_the_range_is_the_native_loaders_and_the_help_states_it(self):
        # ProverInitialization::initialize asserts 0 < value <= ExecutionParameters::MAX_FILTERED_POSITION_CODE.
        source = ROOT / "GL_Quick_VS" / "GL_Quick" / "src"
        self.assertIn(b"MAX_FILTERED_POSITION_CODE = UINT16_MAX;", (source / "parameters.hpp").read_bytes())
        loader = (source / "proof" / "prover_initialization.cpp").read_bytes()
        self.assertIn(b"filteredLimit > 0", loader)
        self.assertIn(b"filteredLimit <= ExecutionParameters::MAX_FILTERED_POSITION_CODE", loader)
        self.assertEqual(self.ENTRY["range"], [1, (1 << 16) - 1])
        self.assertTrue(self.ENTRY["help"].endswith("later facts take no part in that round. Allowed range 1 to 65535."))

    def test_a_range_is_two_ordered_whole_numbers_of_an_int_entry(self):
        stated = dict(key="k", default=1, group="g", label="l", help_text="h.", values="v", examples=["e"])
        self.assertEqual(catalog._p(kind=catalog.INT, value_range=(2, 3), **stated)["range"], [2, 3])
        self.assertIsNone(catalog._p(kind=catalog.INT, **stated)["range"])
        for kind, value_range in ((catalog.BOOL, (0, 1)), (catalog.INT, (3, 2)), (catalog.INT, (1,)), (catalog.INT, (1, 2.5))):
            with self.subTest(kind=kind, value_range=value_range), self.assertRaises(AssertionError):
                catalog._p(kind=kind, value_range=value_range, **stated)


class CheckSuppliedNativelyTest(unittest.TestCase):
    """Save and Run compile each batch's supplied conjectures under the batch's own config (Rule 42: a batch whose
    definitions stop the native compiler passed the MPL editor's Compile and stopped the run only at its start)."""

    def test_each_batch_is_checked_under_its_own_config_and_rows(self):
        seen = {}

        def check(tag, rows, config_dir):
            seen[tag] = (rows, json.loads((Path(config_dir) / f"Config{tag}.json").read_text(encoding="utf-8")))
            return []
        with patch("run_modes.check_supplied_rows", check):
            compiler.check_supplied_natively({"A": {"k": 1}, "B": {"k": 2}, "C": {"k": 3}},
                                             {"A": "(r1)\n(r2)\n", "B": "(s1)\n"}, FOLDER)
        where = FOLDER.resolve().as_posix()
        self.assertEqual(seen, {"A": (["(r1)", "(r2)"], {"k": 1, "definitions_dir": where}),
                                "B": (["(s1)"], {"k": 2, "definitions_dir": where})})

    def test_a_conjecture_the_compiler_cannot_compile_names_its_batch_and_number(self):
        with patch("run_modes.check_supplied_rows", lambda tag, rows, d: [(1, "no rule")] if tag == "A" else []):
            with self.assertRaisesRegex(AssertionError, "A: the native compiler cannot compile supplied conjecture 2: no rule"):
                compiler.check_supplied_natively({"A": {}, "B": {}}, {"A": "(r1)\n(r2)\n", "B": "(s1)\n"}, FOLDER)

    def test_a_batch_whose_definitions_stop_the_compiler_asserts(self):
        def check(tag, rows, config_dir):
            raise AssertionError(f"{tag}: the native compiler stopped on the batch's definitions, before the conjectures")
        with patch("run_modes.check_supplied_rows", check):
            with self.assertRaisesRegex(AssertionError, "B: the native compiler stopped on the batch's definitions"):
                compiler.check_supplied_natively({"B": {}}, {"B": "(s1)\n"}, FOLDER)

    def test_no_batch_with_rows_checks_nothing(self):
        with patch("run_modes.check_supplied_rows", lambda *args: self.fail("nothing to check")):
            compiler.check_supplied_natively({"A": {}}, {}, FOLDER)

    def test_save_keeps_a_run_whose_batch_does_not_compile_natively_a_draft(self):
        name = "test_" + uuid.uuid4().hex[:8]
        folder = f".debug/test_runs/{name}"
        main = model.load_run("main")
        fta2 = next(c for c in main["configs"] if c["name"] == "FTA2")
        self.assertIn("supplied_conjectures", fta2)
        run = {"description": "native batch check", "mpl_folder": main["mpl_folder"], "compiled_configs": folder,
               "configs": [fta2], "batches": [{"name": "FTA2", "config": "FTA2"}]}
        try:
            server.compile_and_write(name, run)     # the real native compiler compiles FTA2's supplied conjectures
            config = ROOT / folder / "ConfigFTA2.json"
            before = config.read_text(encoding="utf-8")
            changed = json.loads(json.dumps(run))
            changed["description"] = "changed"
            server.save_files(name, changed)

            def stopped(tag, rows, config_dir):
                raise AssertionError(f"{tag}: the native compiler stopped on the batch's definitions, before the conjectures")
            with patch("run_modes.check_supplied_rows", stopped):
                with self.assertRaisesRegex(AssertionError, "FTA2: the native compiler stopped on the batch's definitions"):
                    server.compile_saved(name)
            self.assertEqual(config.read_text(encoding="utf-8"), before)   # a draft keeps its last compiled configs
        finally:
            shutil.rmtree(model.run_dir(name), ignore_errors=True)
            shutil.rmtree(ROOT / folder, ignore_errors=True)

class RunFileTest(unittest.TestCase):
    """A throw-away run compiled into .debug, checked and selected like main.py does."""

    def setUp(self):
        self.name = "test_" + uuid.uuid4().hex[:8]
        self.folder = f".debug/test_runs/{self.name}"
        self.run = tree_run({"description": "", "mpl_folder": "files/definitions", "compiled_configs": self.folder,
                             "batches": [{"tag": "Peano", "anchor": "AnchorPeano",
                                          "mpls": with_uses([{"name": "in", "count": 1}, {"name": "AnchorPeano", "count": 0}])}]})
        model.save_run(self.name, self.run)
        configs, _, rows = compiler.compile_run(self.run, project_interfaces())
        compiler.write_compiled(self.run, configs, rows)

    def tearDown(self):
        shutil.rmtree(model.run_dir(self.name), ignore_errors=True)
        shutil.rmtree(ROOT / self.folder, ignore_errors=True)

    def test_check_and_select(self):
        self.assertEqual(compiler.check_compiled(self.run, project_interfaces()), ["Peano"])
        import main
        with patch.dict(os.environ, {}, clear=False):
            run = main._select_run(f"files/runs/{self.name}/run.json")
            self.assertEqual(run, {"name": self.name, "batches": chain("Peano")})
            self.assertEqual(os.environ["GL_CONFIG_DIR"], self.folder)
            self.assertEqual(os.environ["GL_OUTPUT_DIR"], f"files/runs/{self.name}")
            self.addCleanup((ROOT / ".debug" / "memory_status_run.json").unlink, missing_ok=True)
            # The default memory limits, and the status file of a caller that names no descriptor (main names one).
            self.assertEqual(os.environ["GL_RAM_LIMIT_BYTES"], str(16 * GIB))
            self.assertEqual(os.environ["GL_SSD_DELOAD_LIMIT_BYTES"], str(50 * GIB))
            self.assertEqual(os.environ["GL_MEMORY_STATUS_PATH"], str(ROOT / ".debug" / "memory_status.json"))
            # The run's memory summary starts empty.
            self.assertEqual(json.loads((ROOT / ".debug" / "memory_status_run.json").read_text(encoding="utf-8")),
                             {"schema": 1, "deload_started": False, "ssd_peak_bytes": 0, "batches": []})
            self.assertEqual(configuration_reader.batch_config_path("Peano"), ROOT / self.folder / "ConfigPeano.json")

    def test_select_passes_the_memory_limits_the_configs_never_hold(self):
        # The limits are not compiled: the run file changes, its configs stay what the run compiles to.
        model.save_run(self.name, dict(self.run, ram_limit_gib=24, ssd_deload_limit_gib=200))
        import main
        with patch.dict(os.environ, {}, clear=False):
            main._select_run(f"files/runs/{self.name}/run.json", run_descriptor="select_01")
            self.assertEqual(os.environ["GL_RAM_LIMIT_BYTES"], "25769803776")
            self.assertEqual(os.environ["GL_SSD_DELOAD_LIMIT_BYTES"], str(200 * GIB))
            self.assertEqual(os.environ["GL_MEMORY_STATUS_PATH"], str(ROOT / ".debug" / "memory_status_select_01.json"))
        model.save_run(self.name, dict(self.run, ram_limit_gib=0))
        with patch.dict(os.environ, {}, clear=False), self.assertRaisesRegex(AssertionError, "the RAM limit is a whole number"):
            main._select_run(f"files/runs/{self.name}/run.json")

    def test_stale_compile_asserts(self):
        path = ROOT / self.folder / "ConfigPeano.json"
        path.write_text(path.read_text(encoding="utf-8").replace('"max_count_per_conjecture": 1', '"max_count_per_conjecture": 2'),
                        encoding="utf-8")
        with self.assertRaises(AssertionError):
            compiler.check_compiled(self.run, project_interfaces())

    def test_extra_config_asserts(self):
        (ROOT / self.folder / "ConfigGauss.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(AssertionError):
            compiler.check_compiled(self.run, project_interfaces())

    def test_run_file_outside_files_runs_asserts(self):
        import main
        with self.assertRaises(AssertionError):
            main._select_run("files/config/ConfigPeano.json")


class RunsOutOfDateTest(unittest.TestCase):
    """The MPL editor names every run on its folder whose configs are not what it compiles to (`server.runs_out_of_date`).

    A save in the editor can leave a run out of date that the run page does not show; such a run does not start
    until it is saved again, and the editor named none of them (GUI finding, 2026-11-24).
    """

    def setUp(self):
        self.name = "test_" + uuid.uuid4().hex[:8]
        self.folder = f".debug/test_runs/{self.name}"
        self.document = {"description": "", "mpl_folder": "files/definitions", "compiled_configs": self.folder,
                         "batches": [{"tag": "Peano", "anchor": "AnchorPeano",
                                      "mpls": with_uses([{"name": "in", "count": 1}, {"name": "AnchorPeano", "count": 0}])}]}
        self.run = tree_run(self.document)
        model.save_run(self.name, self.run)
        configs, _, rows = compiler.compile_run(self.run, project_interfaces())
        compiler.write_compiled(self.run, configs, rows)
        self.addCleanup(shutil.rmtree, model.run_dir(self.name), ignore_errors=True)
        self.addCleanup(shutil.rmtree, ROOT / self.folder, ignore_errors=True)
        self.definitions = model.folder_path("files/definitions")

    def test_a_run_whose_configs_differ_is_named_with_its_files(self):
        self.assertNotIn(self.name, server.runs_out_of_date(self.definitions))
        path = ROOT / self.folder / "ConfigPeano.json"
        path.write_text(path.read_text(encoding="utf-8").replace('"max_count_per_conjecture": 1', '"max_count_per_conjecture": 2'),
                        encoding="utf-8")
        self.assertEqual(server.runs_out_of_date(self.definitions)[self.name], {"files": ["ConfigPeano.json"]})
        state = server.folder_state("files/definitions")
        self.assertIn(self.name, state["runs"])
        self.assertEqual(state["out_of_date"][self.name], {"files": ["ConfigPeano.json"]})
        answer = server.dispatch("GET", "/api/folder/runs", {"path": str(self.definitions)}, None)
        self.assertEqual((self.name in answer["runs"], answer["out_of_date"][self.name]), (True, {"files": ["ConfigPeano.json"]}))

    def test_a_run_that_does_not_compile_is_named_with_the_compilers_reason(self):
        document = json.loads(json.dumps(self.document))
        document["batches"][0]["mpls"].insert(1, {"name": "noSuchMpl", "count": 1})
        model.save_run(self.name, tree_run(document))
        self.assertEqual(server.runs_out_of_date(self.definitions)[self.name],
                         {"does_not_compile": "Peano: 'noSuchMpl' has no interface in the run's MPL folder"})

    def test_a_folder_no_run_uses_names_no_run(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(server.runs_out_of_date(Path(directory)), {})


class RunFormatTest(unittest.TestCase):
    """The previous run format converts on reading; Save writes the current one."""

    OLD = {"format": "gl-run-2", "name": "x", "description": "d", "mpl_folder": "files/definitions",
           "compiled_configs": "files/config",
           "batches": [{"tag": "Peano", "anchor": "AnchorPeano",
                        "mpls": [{"name": "in", "count": 0, "before_existence": 5, "after_existence": 4, "existence": True,
                                  "existence_position": 1, "existence_slots": [1], "combinable": {"2": False}},
                                 {"name": "AnchorPeano", "count": 0}],
                        "conjecturer": {"max_complexity_if_anchor_parameter_connected_before_existence": {"(1)": 4},
                                        "max_complexity_if_anchor_parameter_connected_after_existence": {"(1)": [2, 8]},
                                        "max_number_simple_expressions": 5}}]}

    def test_upgrade_renames_the_limits_and_drops_the_retired_settings(self):
        new = model.upgrade_run(self.OLD)
        self.assertEqual(new["format"], model.RUN_FORMAT)
        self.assertEqual(new["configs"][0]["mpls"][0], {"name": "in", "count": 0, "max_size_building": 5,
                                                        "max_size_finished": 4, "combinable": {"2": False}})
        self.assertEqual(new["configs"][0]["conjecturer"],
                         {"max_complexity_if_anchor_parameter_connected_building": {"(1)": 4},
                          "max_complexity_if_anchor_parameter_connected_finished": {"(1)": [2, 8]},
                          "max_number_simple_expressions": 5})
        self.assertEqual(self.OLD["format"], "gl-run-2")    # the input stays as it was
        self.assertIn("before_existence", self.OLD["batches"][0]["mpls"][0])

    def test_upgrade_moves_the_configs_and_the_output_folders_into_the_run_folder(self):
        old = dict(self.OLD, format="gl-run-3", name="demo", compiled_configs="files/runs/demo")
        old["batches"] = [dict(self.OLD["batches"][0], theorems_folder="files/incubator/theorems",
                               raw_proof_graph_folder="files\\incubator\\raw_proof_graph",
                               background_theorems_folder="elsewhere/theorems")]
        new = model.upgrade_run(old)
        self.assertEqual((new["format"], new["compiled_configs"]), (model.RUN_FORMAT, "files/runs/demo/configs"))
        batch = new["configs"][0]
        self.assertEqual((batch["theorems_folder"], batch["raw_proof_graph_folder"], batch["background_theorems_folder"]),
                         ("incubator/theorems", "incubator/raw_proof_graph", "elsewhere/theorems"))
        self.assertEqual(model.upgrade_run(dict(old, compiled_configs="files/config"))["compiled_configs"],
                         "files/runs/demo/configs")
        self.assertEqual(model.upgrade_run(dict(old, compiled_configs=".debug/x"))["compiled_configs"], ".debug/x")
        self.assertEqual(model.upgrade_run(self.OLD)["compiled_configs"], "files/runs/x/configs")

    def test_upgrade_turns_the_list_of_batches_into_configs_and_a_chain_of_batches(self):
        old = {"format": "gl-run-4", "name": "demo", "description": "d", "mpl_folder": "files/definitions",
               "compiled_configs": "files/runs/demo/configs",
               "batches": [{"tag": "A", "anchor": "AnchorPeano", "mpls": []},
                           {"tag": "B", "anchor": "AnchorPeano", "mpls": [], "prover": {"x": 1}}],
               "shortcut_batches": 2, "ram_limit_gib": 8}
        new = model.upgrade_run(old)
        self.assertEqual(list(new), ["format", "name", "description", "mpl_folder", "compiled_configs", "configs",
                                     "batches", "ram_limit_gib"])
        self.assertEqual(new["batches"], [{"name": "A", "config": "A"},
                                          {"name": "B", "config": "B", "parent": "A", "shortcut_batches": 2}])
        # Lossless: each config is the batch record it came from, its tag as its name.
        self.assertEqual([dict({"tag": c["name"]}, **{k: v for k, v in c.items() if k != "name"})
                          for c in new["configs"]], old["batches"])
        self.assertEqual(list(new["configs"][1]), ["name", "anchor", "mpls", "prover"])
        self.assertEqual((old["format"], old["shortcut_batches"]), ("gl-run-4", 2))   # the input stays as it was
        empty = model.upgrade_run({"format": "gl-run-4", "name": "e", "batches": []})
        self.assertEqual((empty["configs"], empty["batches"]), ([], []))

    def test_only_a_tip_holds_a_shortcut_choice_up_to_its_path(self):
        run = model.load_run("main")
        tip = next(b for b in run["batches"] if b["name"] == "ENT2")
        self.assertEqual(compiler.check_tree(run), run_tree.tree_order(run["batches"]))
        for record, message in (({"name": "FTA2", "shortcut_batches": 2}, "only a branch's tip does"),
                                ({"name": tip["name"], "shortcut_batches": 12}, "1 to 11 last batches"),
                                ({"name": tip["name"], "shortcut_batches": "2"}, "1 to 11 last batches"),
                                ({"name": "FTA2", "book_title": "Not a tip"}, "only a branch's tip does"),
                                ({"name": tip["name"], "book_title": "   "}, "non-empty text"),
                                ({"name": tip["name"], "colour": "blue"}, "unknown setting colour")):
            changed = json.loads(json.dumps(run))
            next(b for b in changed["batches"] if b["name"] == record["name"]).update(record)
            with self.subTest(record=record), self.assertRaisesRegex(AssertionError, message):
                compiler.check_tree(changed)

    def test_the_tree_rules_of_a_run(self):
        run = model.load_run("main")
        cases = [("a config that is not the run's", lambda r: r["batches"][3].update(config="Nope"),
                  "batch IncubatorGauss1: its config 'Nope' is no config of the run"),
                 ("a config name used twice", lambda r: r["configs"].append(dict(r["configs"][0])), "used twice"),
                 ("a config name that names no file", lambda r: r["configs"][0].update(name="a b"), "letters, digits"),
                 ("a second root", lambda r: r["batches"][-1].pop("parent"), "have no parent"),
                 ("a reserved batch name", lambda r: next(b for b in r["batches"] if b["name"] == "FTAD").update(name="Visu"), "reserved"),
                 ("an incubator that no main batch follows on its branch",
                  lambda r: r["batches"].append({"name": "IncubatorENT1", "config": "IncubatorFTA1", "parent": "FTA2"}),
                  "have no main batch after them")]
        for what, change, message in cases:
            changed = json.loads(json.dumps(run))
            change(changed)
            with self.subTest(what=what), self.assertRaisesRegex(AssertionError, message):
                compiler.check_tree(changed)
        # A config no batch uses is allowed; two batches may use one config, also on one branch.
        unused = json.loads(json.dumps(run))
        unused["configs"].append(dict(config_named(run, "FTA2"), name="Spare"))
        unused["batches"].append({"name": "FTA4", "config": "FTA2", "parent": "FTA2"})
        self.assertEqual(compiler.check_tree(unused)[-4:], ["FTA4", "IncubatorFTA1", "IncubatorFTA2", "FTAD"])

    def test_a_batch_compiles_from_its_configs_settings_under_its_own_name(self):
        run = model.load_run("main")
        fork = json.loads(json.dumps(run))
        fork["batches"].append({"name": "FTA4", "config": "FTA2", "parent": "FTA2"})
        fourth = fork["batches"][-1]
        self.assertIs(model.config_of(fork, fourth), next(c for c in fork["configs"] if c["name"] == "FTA2"))
        record = compiler.batch_record(fork, fourth)
        self.assertEqual(list(record)[0], "tag")
        self.assertEqual(record, dict({"tag": "FTA4"}, **{k: v for k, v in config_named(run, "FTA2").items()
                                                           if k != "name"}))
        with self.assertRaisesRegex(AssertionError, "batch FTA4: its config 'Nope' is no config of the run"):
            model.config_of(fork, dict(fourth, config="Nope"))

    def test_upgrade_takes_only_the_previous_format(self):
        with self.assertRaises(AssertionError):
            model.upgrade_run(model.upgrade_run(self.OLD))
        both = json.loads(json.dumps(self.OLD))
        both["batches"][0]["mpls"][0]["max_size_building"] = 3
        with self.assertRaises(AssertionError):
            model.upgrade_run(both)

    def test_a_background_folder_is_removed_on_reading_and_named(self):
        run = {"format": model.RUN_FORMAT, "batches": [],
               "configs": [{"name": "IncubatorPeano1", "background_theorems_folder": "files/x"}, {"name": "Peano"}]}
        shown, removed = model.drop_background_folders(run)
        self.assertEqual(shown["configs"], [{"name": "IncubatorPeano1"}, {"name": "Peano"}])
        self.assertEqual(removed, [("IncubatorPeano1", "files/x")])
        self.assertIn("background_theorems_folder", run["configs"][0])   # the input stays as it was
        self.assertEqual(model.drop_background_folders(shown), (shown, []))

    def test_a_retired_prover_setting_is_removed_on_reading_and_named(self):
        run = model.normalize_run({"format": model.RUN_FORMAT, "batches": [], "configs": [
            {"name": "FTA1", "prover": {"compress_or_theorems": True, "weak_induction": True}}, {"name": "FTA2"}]})
        shown, removed = model.drop_retired_settings(run)
        self.assertEqual([c["prover"] for c in shown["configs"]], [{"weak_induction": True}, {}])
        self.assertEqual(removed, [("FTA1", "compress_or_theorems", True)])
        self.assertIn("compress_or_theorems", run["configs"][0]["prover"])   # the input stays as it was
        self.assertEqual(model.drop_retired_settings(shown), (shown, []))
        with self.assertRaisesRegex(AssertionError, "a config without its prover record"):
            model.drop_retired_settings({"configs": [{"name": "A"}]})

    def test_the_page_receives_a_run_without_its_background_folder_and_what_was_removed(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(model, "RUNS_DIR", Path(directory) / "runs"):
            run = tree_run({"description": "", "mpl_folder": "files/definitions",
                            "compiled_configs": "files/runs/stale/configs",
                            "batches": [{"tag": "Peano", "anchor": "AnchorPeano", "background_theorems_folder": "theorems",
                                         "mpls": with_uses([{"name": "in", "count": 1}, {"name": "AnchorPeano", "count": 0}])}]})
            model.save_run("stale", run)
            answer = server.dispatch("GET", "/api/run", {"name": "stale"}, None)
            self.assertNotIn("background_theorems_folder", answer["run"]["configs"][0])
            self.assertEqual(answer["removed_background"], [{"config": "Peano", "folder": "theorems"}])
            self.assertIn("background_theorems_folder", model.load_run("stale")["configs"][0])   # the file keeps it

    def test_check_known_keys(self):
        self.assertIsNone(model.check_known_keys("here", {"a": 1}, ("a", "b")))
        with self.assertRaisesRegex(AssertionError, "here: unknown setting c"):
            model.check_known_keys("here", {"a": 1, "c": 2}, ("a", "b"))

    def test_load_converts_and_the_stored_format_tells_it(self):
        name = "test_" + uuid.uuid4().hex[:8]
        folder = model.run_dir(name)
        folder.mkdir(parents=True)
        try:
            (folder / "run.json").write_text(json.dumps(dict(self.OLD, name=name)), encoding="utf-8")
            self.assertEqual(model.stored_run_format(name), "gl-run-2")
            run = model.load_run(name)
            self.assertEqual(run["format"], model.RUN_FORMAT)
            self.assertEqual(server.dispatch("GET", "/api/run", {"name": name}, None)["upgraded_from"], "gl-run-2")
            model.save_run(name, run)
            self.assertEqual(model.stored_run_format(name), model.RUN_FORMAT)
            self.assertIsNone(server.dispatch("GET", "/api/run", {"name": name}, None)["upgraded_from"])
        finally:
            shutil.rmtree(folder, ignore_errors=True)


class NormalizeRunTest(unittest.TestCase):
    """Reading a run gives every config its filters, conjecturer and prover records, so no page has to add them."""

    def test_a_config_gets_the_records_it_lacks_after_its_own_keys(self):
        run = {"format": model.RUN_FORMAT, "batches": [], "configs": [{"name": "Peano", "prover": {"x": 1}},
                                                                      {"name": "Gauss"}]}
        normal = model.normalize_run(run)
        self.assertEqual(normal["configs"][0], {"name": "Peano", "prover": {"x": 1}, "filters": {}, "conjecturer": {}})
        self.assertEqual(list(normal["configs"][0]), ["name", "prover", "filters", "conjecturer"])
        self.assertEqual(normal["configs"][1], {"name": "Gauss", "filters": {}, "conjecturer": {}, "prover": {}})
        self.assertEqual(run["configs"][1], {"name": "Gauss"})   # the input stays as it was

    def test_a_run_with_every_record_reads_unchanged(self):
        run = json.loads((ROOT / "files" / "runs" / "main" / "run.json").read_text(encoding="utf-8"))
        if run["format"] in model.EARLIER_RUN_FORMATS:
            run = model.upgrade_run(run)
        self.assertEqual(model.normalize_run(run), run)

    def test_load_gives_a_run_file_without_records_its_records(self):
        name = "test_" + uuid.uuid4().hex[:8]
        try:
            model.save_run(name, tree_run({"description": "", "mpl_folder": "files/definitions",
                                           "compiled_configs": model.default_compiled_configs(name),
                                           "batches": [{"tag": "Peano", "anchor": "AnchorPeano", "mpls": []}]}))
            config = model.load_run(name)["configs"][0]
            self.assertEqual({k: config.get(k) for k in ("filters", "conjecturer", "prover")},
                             {"filters": {}, "conjecturer": {}, "prover": {}})
            stored = json.loads((model.run_dir(name) / "run.json").read_text(encoding="utf-8"))
            self.assertNotIn("filters", stored["configs"][0])   # reading changes no file
        finally:
            shutil.rmtree(model.run_dir(name), ignore_errors=True)


class MemoryLimitTest(unittest.TestCase):
    """A run's RAM limit and SSD deload limit: run settings in whole GiB that reach the prover through the environment."""

    RUN = tree_run({"description": "", "mpl_folder": "files/definitions", "compiled_configs": ".debug/test_runs/limits",
                    "batches": [{"tag": "Peano", "anchor": "AnchorPeano",
                                 "mpls": with_uses([{"name": "in", "count": 1}, {"name": "AnchorPeano", "count": 0}])}]})

    def test_limits_default_and_take_whole_numbers_of_gib(self):
        self.assertEqual(model.memory_limit_gib({}, model.RAM_LIMIT_KEY), 16)
        self.assertEqual(model.memory_limit_gib({}, model.SSD_LIMIT_KEY), 50)
        self.assertEqual(model.memory_limit_gib({"ram_limit_gib": 24}, model.RAM_LIMIT_KEY), 24)
        self.assertEqual(model.memory_limit_gib({"ssd_deload_limit_gib": 1}, model.SSD_LIMIT_KEY), 1)
        largest = model.memory_limit_gib({"ssd_deload_limit_gib": model.MAX_LIMIT_GIB}, model.SSD_LIMIT_KEY)
        self.assertLess(largest * model.GIB, 1 << 63, "the largest limit's byte count fits a signed 64-bit integer")
        for wrong in (0, -1, "16", True, 16.0, None, model.MAX_LIMIT_GIB + 1):
            with self.assertRaisesRegex(AssertionError, "the RAM limit is a whole number of GiB from 1"):
                model.memory_limit_gib({"ram_limit_gib": wrong}, model.RAM_LIMIT_KEY)
            with self.assertRaisesRegex(AssertionError, "the SSD deload limit is a whole number of GiB from 1"):
                model.memory_limit_gib({"ssd_deload_limit_gib": wrong}, model.SSD_LIMIT_KEY)
        with self.assertRaisesRegex(AssertionError, "not a memory limit"):
            model.memory_limit_gib({}, model.SHORTCUT_KEY)

    def test_status_file_is_named_after_the_run_descriptor(self):
        self.assertEqual(model.memory_status_path("gui_main_20261114_170000"),
                         ROOT / ".debug" / "memory_status_gui_main_20261114_170000.json")
        self.assertEqual(model.memory_status_path(None), ROOT / ".debug" / "memory_status.json")
        for wrong in ("", "a/b", "..", "x y", "a\\b"):
            with self.assertRaisesRegex(AssertionError, "a run descriptor holds"):
                model.memory_status_path(wrong)

    def test_environment_holds_the_byte_counts_and_the_status_file(self):
        self.assertEqual(model.memory_environment({"ram_limit_gib": 24}, "run_01"),
                         {"GL_RAM_LIMIT_BYTES": "25769803776", "GL_SSD_DELOAD_LIMIT_BYTES": "53687091200",
                          "GL_MEMORY_STATUS_PATH": str(ROOT / ".debug" / "memory_status_run_01.json")})
        with self.assertRaises(AssertionError):
            model.memory_environment({"ssd_deload_limit_gib": 0}, "run_01")

    def test_limits_are_checked_but_never_compiled(self):
        configs, reports, rows = compiler.compile_run(self.RUN, project_interfaces())
        limited = dict(self.RUN, ram_limit_gib=8, ssd_deload_limit_gib=200)
        self.assertEqual(compiler.compile_run(limited, project_interfaces()), (configs, reports, rows))
        for key in model.MEMORY_LIMITS:
            self.assertNotIn(key, json.dumps(configs))
        with self.assertRaisesRegex(AssertionError, "the SSD deload limit is a whole number"):
            compiler.compile_run(dict(self.RUN, ssd_deload_limit_gib=0), project_interfaces())
        with self.assertRaisesRegex(AssertionError, "unknown setting ram_limit"):   # the name is the run page's
            compiler.compile_run(dict(self.RUN, ram_limit=8), project_interfaces())


class MachineTest(unittest.TestCase):
    """This computer's RAM and free disk, read on every platform, and the run limits it cannot hold."""

    def test_physical_ram_on_this_computer_and_through_sysconf(self):
        self.assertGreater(machine.physical_ram_bytes(), 1 << 28)
        pages = {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 1000}
        for platform in ("linux", "darwin"):
            with patch.object(machine.sys, "platform", platform), \
                    patch.object(machine.os, "sysconf", side_effect=pages.__getitem__, create=True):
                self.assertEqual(machine.physical_ram_bytes(), 4096000)
        with patch.object(machine.sys, "platform", "linux"), \
                patch.object(machine.os, "sysconf", return_value=0, create=True), \
                self.assertRaisesRegex(AssertionError, "reports 0 bytes of physical RAM"):
            machine.physical_ram_bytes()

    def test_folder_bytes_counts_every_file_below_the_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            deload = Path(folder) / ".deload"
            (deload / "spill").mkdir(parents=True)
            (deload / "extent.bin").write_bytes(b"x" * 1000)
            (deload / "spill" / "requests_frontier_0.bin").write_bytes(b"y" * 24)
            self.assertEqual(machine.folder_bytes(deload), 1024)
            self.assertEqual(machine.folder_bytes(Path(folder) / "missing"), 0)
            real_stat = os.stat

            def deleted_after_the_listing(path, *args, **kwargs):
                if str(path).endswith("extent.bin"):
                    raise FileNotFoundError(path)
                return real_stat(path, *args, **kwargs)
            with patch.object(machine.os, "stat", side_effect=deleted_after_the_listing):
                self.assertEqual(machine.folder_bytes(deload), 24)

    def test_facts_count_the_deload_folder_as_free(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / ".deload").mkdir()
            (Path(folder) / ".deload" / "extent.bin").write_bytes(b"z" * 4096)
            with patch.object(model, "PROJECT_ROOT", Path(folder)), \
                    patch.object(machine, "physical_ram_bytes", return_value=31 * GIB), \
                    patch.object(machine.shutil, "disk_usage", return_value=SimpleNamespace(free=7 * GIB)) as usage:
                facts = machine.machine_facts()
        self.assertEqual(facts, {"ram_bytes": 31 * GIB, "free_bytes": 7 * GIB + 4096, "deload_bytes": 4096})
        usage.assert_called_once_with(Path(folder))
        real = machine.machine_facts()
        self.assertEqual(set(real), {"ram_bytes", "free_bytes", "deload_bytes"})
        self.assertTrue(real["ram_bytes"] > 0 and real["free_bytes"] >= real["deload_bytes"] >= 0, real)

    def test_gib_text(self):
        self.assertEqual(machine.gib_text(int(31.69 * GIB)), "31.7 GiB")
        self.assertEqual(machine.gib_text(0), "0.0 GiB")

    def test_limit_problems(self):
        facts = {"ram_bytes": int(31.69 * GIB), "free_bytes": int(140.9 * GIB), "deload_bytes": 0}
        self.assertEqual(machine.limit_problems({}, facts), [])
        self.assertEqual(machine.limit_problems({"ram_limit_gib": 31, "ssd_deload_limit_gib": 140}, facts), [])
        self.assertEqual(machine.limit_problems({"ram_limit_gib": 32, "ssd_deload_limit_gib": 141}, facts), [
            {"key": "ram_limit_gib",
             "message": "RAM limit 32 GiB is more than the 31.7 GiB of RAM this computer has; at most 31 GiB fits"},
            {"key": "ssd_deload_limit_gib",
             "message": "SSD deload limit 141 GiB is more than the 140.9 GiB free on the project drive; "
                        "at most 140 GiB fits"}])
        # A limit equal to what the computer has is accepted.
        self.assertEqual(machine.limit_problems({}, {"ram_bytes": 16 * GIB, "free_bytes": 50 * GIB, "deload_bytes": 0}), [])
        counted = machine.limit_problems({}, {"ram_bytes": 64 * GIB, "free_bytes": 40 * GIB, "deload_bytes": 3 * GIB})
        self.assertEqual(counted, [{"key": "ssd_deload_limit_gib", "message": "SSD deload limit 50 GiB is more than the "
                                    "40.0 GiB free on the project drive (the deload folder's 3.0 GiB counted as free); "
                                    "at most 40 GiB fits"}])
        with self.assertRaisesRegex(AssertionError, "the RAM limit is a whole number"):
            machine.limit_problems({"ram_limit_gib": 0}, facts)


class ScheduleTest(unittest.TestCase):
    MAIN = ["IncubatorPeano1", "IncubatorPeano2", "Peano", "IncubatorGauss1", "IncubatorGauss2",
            "IncubatorGauss3", "Gauss", "IncubatorFTA1", "FTA1", "FTA2", "ENT1", "ENT2"]

    def test_main_run_schedule(self):
        self.assertEqual(run_modes.batch_schedule(self.MAIN), [
            {"kind": "group", "base": "Peano", "incubators": ["IncubatorPeano1", "IncubatorPeano2"], "mains": ["Peano"]},
            {"kind": "group", "base": "Gauss", "incubators": ["IncubatorGauss1", "IncubatorGauss2", "IncubatorGauss3"],
             "mains": ["Gauss"]},
            {"kind": "group", "base": "FTA", "incubators": ["IncubatorFTA1"], "mains": ["FTA1", "FTA2"]},
            {"kind": "standalone", "tag": "ENT1"}, {"kind": "standalone", "tag": "ENT2"}])

    def test_further_main_batches_join_their_group(self):
        schedule = run_modes.batch_schedule(["IncubatorPeano1", "Peano", "Peano2", "Primes"])
        self.assertEqual(schedule[0]["mains"], ["Peano", "Peano2"])
        self.assertEqual(schedule[1], {"kind": "standalone", "tag": "Primes"})

    def test_incubators_need_their_main_batch(self):
        with self.assertRaises(AssertionError):
            run_modes.batch_schedule(["IncubatorPeano1", "Gauss"])
        with self.assertRaises(AssertionError):
            run_modes.batch_schedule(["Peano", "IncubatorGauss1"])

    def test_a_group_names_the_configs_its_facts_read(self):
        with self.assertRaises(AssertionError):     # Incubator<Base>1 missing
            run_modes.batch_schedule(["IncubatorPeano2", "Peano"])
        schedule = run_modes.batch_schedule(["IncubatorFTA1", "FTA1", "FTA2"])
        self.assertEqual(schedule, [{"kind": "group", "base": "FTA",
                                    "incubators": ["IncubatorFTA1"], "mains": ["FTA1", "FTA2"]}])

    def test_incubator_base_and_default_order(self):
        self.assertEqual(run_modes.incubator_base("IncubatorGauss3"), "Gauss")
        # Without a run file the tree is run main's: its tree order.
        expected_main = [
            "IncubatorPeano1", "IncubatorPeano2", "Peano",
            "IncubatorGauss1", "IncubatorGauss2", "IncubatorGauss3", "Gauss",
            "FTA1", "FTA2", "ENT1", "ENT2", "HWD1", "HWD2", "HWD3",
            "IncubatorFTA1", "IncubatorFTA2", "FTAD",
        ]
        self.assertEqual(run_tree.tree_order(run_modes.default_batches()), expected_main)

    def test_default_order_follows_the_main_run_file(self):
        # The order main.py runs without --run is the main run file's, whatever it holds.
        run = model.load_run("main")
        run["batches"] = chain("Peano", "ENT1")
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory)
            (runs / "main").mkdir()
            (runs / "main" / "run.json").write_text(json.dumps(run), encoding="utf-8")
            with patch.object(model, "RUNS_DIR", runs):
                self.assertEqual(run_modes.default_batches(), chain("Peano", "ENT1"))

    def units(self, batches, anchors=None):
        """The batch steps and precursors a full run of `batches` runs, each batch's own steps left out."""
        calls = []
        default_anchors = {"Peano": "AnchorPeano", "Primes": "AnchorPeano", "Gauss": "AnchorGauss",
                           "FTA1": "AnchorFTA", "FTA2": "AnchorFTA", "FTAD": "AnchorFTA", "Next": "AnchorFTA",
                           "IncubatorPeano1": "AnchorIncubator8", "IncubatorFTA1": "AnchorIncubator8"}
        anchor_map = {**default_anchors, **(anchors or {})}
        with patch.object(run_modes, "CLEAN_RUN", False), patch.object(run_modes, "RUN_INCUBATOR", False), \
                patch.object(run_modes, "_check_run_folders"), \
                patch.object(run_modes, "check_supplied_batches"), \
                patch.object(run_modes, "batch_config_path", side_effect=lambda tag: tag), \
                patch.object(run_modes, "configuration_reader", side_effect=lambda tag: tag), \
                patch.object(run_modes.expression_utils, "get_anchor_name", side_effect=anchor_map.get), \
                patch.object(run_modes, "_run_unit",
                             side_effect=lambda step, run_dir, precursors:
                             calls.append((step, precursors))), \
                patch.object(run_modes.run_tree, "replay"), \
                patch.object(run_modes, "_finish_full_graphs", return_value=(0, 0)), \
                patch.object(run_modes, "verify_run_hardware", return_value=0), \
                patch.object(run_modes, "batch_tracks_history", return_value=True), \
                contextlib.redirect_stdout(io.StringIO()):
            run_modes.full_run(batches=chain(*batches))
        return calls

    def test_full_run_follows_the_given_order(self):
        calls = self.units(["Peano", "Primes"])
        self.assertEqual([step["tag"] for step, _ in calls], ["Peano", "Primes"])
        self.assertEqual(calls[1][0]["prev_tags"], ["Peano"])
        self.assertFalse(calls[1][0]["add_cross_anchor"])
        self.assertEqual([precursors for _, precursors in calls], [[], ["Peano"]])
        new_anchor = self.units(["Peano", "Gauss", "FTA1"])
        self.assertEqual((new_anchor[2][0]["add_cross_anchor"], new_anchor[2][0]["prev_tags"]),
                         (True, ["Peano", "Gauss"]))

    def test_numbered_first_main_drives_conversion_and_later_anchor_lookup(self):
        calls = self.units(["IncubatorFTA1", "FTA1", "FTA2", "Next"])
        self.assertEqual([step["tag"] for step, _ in calls], ["FTA1", "FTA2", "Next"])
        # The group's first main batch, numbered, converts the group's incubator facts.
        self.assertEqual([step["incubator_facts"] for step, _ in calls], ["FTA", None, None])
        self.assertFalse(calls[0][0]["add_cross_anchor"])
        self.assertFalse(calls[1][0]["add_cross_anchor"])
        self.assertEqual(calls[2][0]["prev_tags"], ["FTA1"])
        # The incubator, left out, is still FTA1's precursor: its subfolder serves FTA1.
        self.assertEqual(calls[0][1], ["IncubatorFTA1"])
        ftad = self.units(["IncubatorFTA1", "FTAD"])
        self.assertEqual([(step["tag"], step["incubator_facts"], precursors) for step, precursors in ftad],
                         [("FTAD", "FTA", ["IncubatorFTA1"])])


class HelpTextTest(unittest.TestCase):
    """The help texts' statements about run main hold: a false text is a GUI bug (AGENTS.md Rule 42).

    The texts name only batches of run main, and the lines that list the
    batches setting a switch or a value list exactly the batches run main's
    run file gives that setting.
    """

    BATCH_WORD = re.compile(r"\b(?:Incubator[A-Z][A-Za-z]*\d*|Peano\d*|Gauss\d*|FTA(?:D|\d*)|ENT\d*|HWD\d*)\b")
    NUMBER_WORDS = {8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
                    14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen"}

    @classmethod
    def setUpClass(cls):
        cls.main_run = model.load_run("main")
        cls.tags = run_tree.tree_order(cls.main_run["batches"])
        cls.app = (ROOT / "python" / "configurator" / "static" / "app.js").read_text(encoding="utf-8")

    def unknown_batches(self, text):
        return [word for word in self.BATCH_WORD.findall(text) if word not in self.tags]

    def test_parameter_texts_name_batches_of_run_main(self):
        for entry in catalog.CONJECTURER_PARAMETERS + catalog.PROVER_PARAMETERS:
            for text in [entry["help"], entry["values"]] + entry["examples"]:
                self.assertEqual(self.unknown_batches(text), [], f"{entry['key']}: {text}")

    def test_filter_texts_name_batches_of_run_main(self):
        for key, entry in filters.HELP.items():
            for text in [entry["text"]] + entry.get("examples", []):
                self.assertEqual(self.unknown_batches(text), [], f"{key}: {text}")

    def test_the_run_page_introduces_run_main(self):
        count, first, ends = re.search(r"The run main has (\w+) batches, from (\w+) to the branch tips ([^:]+):",
                                       self.app).groups()
        self.assertEqual((count, first, ends),
                         (self.NUMBER_WORDS[len(self.tags)], self.tags[0],
                          self.listed(run_tree.tips(self.main_run["batches"]))))
        example = re.search(r"A batch with no incubators before it \(such as (\w+)\)", self.app).group(1)
        self.assertIn({"kind": "standalone", "tag": example}, run_modes.batch_schedule(self.tags))

    def batches(self, section, key, value):
        return [c["name"] for c in self.main_run["configs"] if c.get(section, {}).get(key) == value]

    @staticmethod
    def listed(tags):
        return tags[0] if len(tags) == 1 else ", ".join(tags[:-1]) + " and " + tags[-1]

    def test_the_incubator_lines_match_run_main(self):
        batches, listed = self.batches, self.listed
        for section, entries in (("conjecturer", catalog.CONJECTURER_BY_KEY), ("prover", catalog.PROVER_BY_KEY)):
            self.assertEqual(entries["incubator_mode"]["values"],
                             f"On in {listed(batches(section, 'incubator_mode', True))}.")
        self.assertEqual(catalog.PROVER_BY_KEY["axed_anchor_exception"]["values"],
                         f"On in {listed(batches('prover', 'axed_anchor_exception', True))}.")
        self.assertEqual(catalog.PROVER_BY_KEY["ban_disintegration"]["values"],
                         f"On in {listed(batches('prover', 'ban_disintegration', True))}, "
                         f"off in {listed(batches('prover', 'ban_disintegration', False))}.")
        self.assertEqual(catalog.CONJECTURER_BY_KEY["min_number_simple_expressions"]["values"],
                         f"1 in {listed(batches('conjecturer', 'min_number_simple_expressions', 1))}; "
                         f"2 in the other batches.")
        self.assertEqual(catalog.CONJECTURER_BY_KEY["fact_variable_kinds"]["values"],
                         f"{listed(batches('conjecturer', 'fact_variable_kinds', ['i']))}: i.")
        self.assertEqual(batches('conjecturer', 'anchor_fact_letter', True), [])
        self.assertEqual(catalog.CONJECTURER_BY_KEY["anchor_fact_letter"]["values"], "Off in every incubator.")

    def test_the_values_of_switches_and_operators_match_run_main(self):
        batches, listed = self.batches, self.listed
        operators = batches("conjecturer", "commutative_operators", ["+", "*"])
        self.assertEqual(catalog.CONJECTURER_BY_KEY["commutative_operators"]["values"],
                         f"{listed(operators)}: +, *. Every other batch: none.")
        self.assertEqual(catalog.PROVER_BY_KEY["strong_induction"]["values"],
                         f"On only in {listed(batches('prover', 'strong_induction', True))}, together with weak induction.")
        compressing = [c["name"] for c in self.main_run["configs"] if not c["name"].startswith("Incubator")
                       and not c["prover"].get("skip_compression", False)]
        self.assertEqual(catalog.PROVER_BY_KEY["skip_compression"]["values"],
                         f"Off in {listed(compressing)}; on in {listed(batches('prover', 'skip_compression', True))}.")
        rounds = batches("conjecturer", "equivalence_round", True)
        self.assertEqual(catalog.CONJECTURER_BY_KEY["equivalence_round"]["values"],
                         f"On in {listed(rounds)}. Every other batch: off." if rounds else "Off in every batch.")


class LauncherTest(unittest.TestCase):
    def test_powershell_quote_doubles_quotes(self):
        self.assertEqual(launcher._powershell_quote("it's"), "'it''s'")

    def test_windows_script_names_target_icon_and_minimized_window(self):
        script = launcher.windows_shortcut_script("C:/D/Generative Logic.lnk", "C:/Py thon/python.exe",
                                                  "C:/G L/gui.py", "C:/G L", "C:/G L/gl-icon.ico")
        lines = script.splitlines()
        self.assertEqual(lines[0], "$shortcut = (New-Object -ComObject WScript.Shell)"
                                   ".CreateShortcut('C:/D/Generative Logic.lnk')")
        self.assertIn("$shortcut.TargetPath = 'C:/Py thon/python.exe'", lines)
        self.assertIn("$shortcut.Arguments = '\"C:/G L/gui.py\"'", lines)
        self.assertIn("$shortcut.WorkingDirectory = 'C:/G L'", lines)
        self.assertIn("$shortcut.IconLocation = 'C:/G L/gl-icon.ico,0'", lines)
        self.assertIn("$shortcut.WindowStyle = 7", lines)
        self.assertEqual(lines[-1], "$shortcut.Save()")

    def test_linux_entry_and_macos_command(self):
        entry = launcher.linux_desktop_entry("/usr/bin/python3", "/g l/gui.py", "/g l", "/g l/icon.png")
        lines = entry.splitlines()
        self.assertEqual(lines[0], "[Desktop Entry]")
        self.assertIn('Exec="/usr/bin/python3" "/g l/gui.py"', lines)
        self.assertIn("Terminal=true", lines)
        self.assertIn("Path=/g l", lines)
        self.assertIn("Icon=/g l/icon.png", lines)
        command = launcher.macos_command_script("/usr/bin/python3", "/g l/gui.py", "/g l")
        self.assertEqual(command.splitlines(), ["#!/bin/sh", 'cd "/g l" && exec "/usr/bin/python3" "/g l/gui.py"'])

    def test_shortcut_python_is_a_console_interpreter(self):
        python = launcher.shortcut_python()
        self.assertTrue(python.is_file())
        self.assertNotEqual(python.name.lower(), "pythonw.exe")
        with patch.object(sys, "executable", str(ROOT / "missing" / "python.exe")):
            with self.assertRaises(AssertionError):
                launcher.shortcut_python()

    def test_install_writes_only_the_project_folder_launcher_on_linux_and_macos(self):
        # The icon belongs only in the GL folder: nothing on the desktop or in an application menu.
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as project:
            home, project = Path(home), Path(project)
            (home / "Desktop").mkdir()
            with patch.object(launcher, "PROJECT_LAUNCHER_DIR", project), patch.object(Path, "home", return_value=home):
                written = launcher.install_shortcut(platform="linux")
                self.assertEqual(written, project / "generative-logic.desktop")
                self.assertIn("Icon=" + str(launcher.ICON_PNG), written.read_text(encoding="utf-8"))
                written = launcher.install_shortcut(platform="darwin")
                self.assertEqual(written, project / "Generative Logic.command")
                self.assertIn(str(launcher.GUI_SCRIPT), written.read_text(encoding="utf-8"))
            self.assertEqual(sorted(p.name for p in project.iterdir()),
                             ["Generative Logic.command", "generative-logic.desktop"])
            self.assertEqual([p.relative_to(home).as_posix() for p in home.rglob("*")], ["Desktop"],
                             "nothing is written outside the GL folder")

    def test_project_launchers_are_ignored_by_git(self):
        ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        for name in ("/Generative Logic.lnk", "/Generative Logic.command", "/generative-logic.desktop"):
            self.assertIn(name, ignored)

    def test_double_click_installers(self):
        windows = (ROOT / "Install Generative Logic.cmd").read_bytes()
        self.assertIn(b"%GL_PYTHON% python\\gui.py --install-shortcut", windows)
        self.assertIn(b'start "" "%~dp0Generative Logic.lnk"', windows)
        self.assertNotIn(b"\n", windows.replace(b"\r\n", b""))   # CRLF throughout, as cmd.exe reads it
        macos = (ROOT / "Install Generative Logic.command").read_bytes()
        self.assertTrue(macos.startswith(b"#!/bin/sh\n"))
        self.assertNotIn(b"\r", macos)
        self.assertIn(b"python3 python/gui.py --install-shortcut", macos)

    @unittest.skipUnless(sys.platform.startswith("win"), "Windows shortcut")
    def test_install_writes_one_windows_shortcut_in_the_project_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(launcher, "PROJECT_LAUNCHER_DIR", Path(folder)):
                written = launcher.install_shortcut(platform="win32")
            self.assertEqual(written, Path(folder) / "Generative Logic.lnk")
            self.assertTrue(written.stat().st_size > 0)
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["Generative Logic.lnk"])

    def test_install_has_no_desktop_or_menu_target(self):
        # No code path writes outside the GL folder: the Desktop and Start-menu folders are not looked up.
        source = Path(launcher.__file__).read_text(encoding="utf-8")
        for name in ("GetFolderPath", "Desktop", "Programs", "applications"):
            self.assertNotIn(f"'{name}'", source)
            self.assertNotIn(f'"{name}"', source)

    def test_icons_exist(self):
        self.assertTrue(launcher.ICON_ICO.is_file())
        self.assertTrue(launcher.ICON_PNG.is_file())

    def test_port_holder_and_choice(self):
        http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        other = socket.socket()
        other.bind(("127.0.0.1", 0))
        other.listen()
        free = socket.socket()
        free.bind(("127.0.0.1", 0))
        free_port = free.getsockname()[1]
        free.close()
        try:
            ours, theirs = http.server_address[1], other.getsockname()[1]
            self.assertEqual(launcher.gui_on_port(ours), "ours")
            self.assertEqual(launcher.gui_on_port(theirs), "other")
            self.assertEqual(launcher.gui_on_port(free_port), "free")
            self.assertEqual(launcher.choose_port(ours), (ours, True))
            self.assertEqual(launcher.choose_port(theirs), (0, False))
            self.assertEqual(launcher.choose_port(free_port), (free_port, False))
        finally:
            http.shutdown()
            http.server_close()
            other.close()

    def test_project_endpoint_names_the_root(self):
        self.assertEqual(server.dispatch("GET", "/api/project", {}, None), {"root": str(model.PROJECT_ROOT)})


def abort_connection(connection):
    """Close a client's end of a connection at once, with a reset, as the system does for a browser that closes."""
    linger = struct.pack("HH", 1, 0) if sys.platform.startswith("win") else struct.pack("ii", 1, 0)
    connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
    connection.close()


def answer_of(connection):
    """Everything the server sends on a connection until it closes it."""
    received = b""
    while chunk := connection.recv(65536):
        received += chunk
    return received


class ClosedConnectionTest(unittest.TestCase):
    """A browser that closes a connection ends it: no error report, and the server goes on serving (Handler.handle).

    The server's error report is `socketserver`'s `handle_error`, which prints a traceback on the GUI's console;
    the test records what it would print instead.
    """

    def setUp(self):
        self.http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.reported = []
        self.http.handle_error = lambda request, client_address: self.reported.append(sys.exc_info()[1])
        self.accepted = threading.Semaphore(0)
        accept = self.http.process_request

        def process_request(request, client_address):
            accept(request, client_address)   # the connection's thread is started; it reads the request
            self.accepted.release()

        self.http.process_request = process_request
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.stopped = False

    def tearDown(self):
        if not self.stopped:
            self.stop()

    def stop(self):
        """Stop serving and wait until the thread of every connection has ended; return what was reported."""
        self.http.shutdown()
        self.http.server_close()   # joins every connection's thread
        self.stopped = True
        return self.reported

    def assert_still_serving(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.http.server_address[1]}/api/project", timeout=10) as reply:
            self.assertEqual(json.loads(reply.read()), {"root": str(model.PROJECT_ROOT)})

    def test_a_connection_closed_before_its_request_ends_without_a_report(self):
        client = socket.create_connection(self.http.server_address)
        self.assertTrue(self.accepted.acquire(timeout=10))
        abort_connection(client)   # the browser opened the connection, then closed before it sent a request
        self.assert_still_serving()
        self.assertEqual(self.stop(), [])

    def test_a_connection_closed_during_its_answer_ends_without_a_report(self):
        long_answer = {"text": "x" * (64 << 20)}   # far more than the connection buffers: the answer is still being written
        client = socket.create_connection(self.http.server_address)
        with patch.object(server, "dispatch", lambda method, path, query, body: long_answer):
            client.sendall(b"GET /api/long HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            start = b""
            while len(start) < 9:
                chunk = client.recv(9 - len(start))
                self.assertTrue(chunk, f"the server closed the connection after {start!r}")
                start += chunk
            self.assertEqual(start, b"HTTP/1.0 ")   # the answer has started to arrive
        abort_connection(client)   # the browser closed while it was receiving the answer
        self.assert_still_serving()
        self.assertEqual(self.stop(), [])

    def test_any_other_failure_of_a_request_is_still_reported(self):
        def fail(method, path, query, body):
            raise ValueError("a failure of the request's own work")

        client = socket.create_connection(self.http.server_address)
        with patch.object(server, "dispatch", fail):
            client.sendall(b"GET /api/fails HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            self.assertEqual(answer_of(client), b"")   # the connection ends without an answer
        client.close()
        reported = self.stop()
        self.assertEqual([type(error) for error in reported], [ValueError])
        self.assertEqual(str(reported[0]), "a failure of the request's own work")


class LineEndTest(unittest.TestCase):
    """GUI-written files keep their line ends, a new file takes its folder's (model.line_end_of, write_text_if_changed).

    A checkout with CRLF line ends got LF back from the run compile: git warned on every compiled file the compile
    changed, and the bytes of the config folder, which the build records fingerprint, differed between worktrees.
    """

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.folder)

    def put(self, name, data):
        path = self.folder / name
        path.write_bytes(data)
        return path

    def test_an_existing_file_keeps_its_own_line_end(self):
        crlf, lf = self.put("a.json", b"{\r\n}\r\n"), self.put("b.json", b"{\n}\n")
        self.assertEqual(model.line_end_of(self.folder, crlf), "\r\n")
        self.assertEqual(model.line_end_of(self.folder, lf), "\n")

    def test_a_new_file_takes_the_line_end_most_files_of_its_folder_use(self):
        new = self.folder / "new.txt"
        self.assertEqual(model.line_end_of(self.folder, new), "\n")   # an empty folder
        self.put("a.txt", b"x\r\n")
        self.put("b.txt", b"x\n")
        self.assertEqual(model.line_end_of(self.folder, new), "\n")   # no majority
        self.put("c.txt", b"x\r\ny\r\n")
        self.assertEqual(model.line_end_of(self.folder, new), "\r\n")
        self.assertEqual(model.line_end_of(self.folder), "\r\n")   # a file not named yet
        self.put("d.mpl", b"x\n")
        self.assertEqual(model.line_end_of(self.folder, None, "*.mpl"), "\n")   # only the matching files count
        self.assertEqual(model.line_end_of(self.folder / "missing"), "\n")   # a folder not made yet

    def test_a_changed_file_is_written_with_its_own_line_end(self):
        crlf = self.put("ConjecturesFTA2.txt", b"(a)\r\n(b)\r\n")
        self.assertTrue(model.write_text_if_changed(crlf, "(a)\n"))
        self.assertEqual(crlf.read_bytes(), b"(a)\r\n")
        lf = self.put("ConfigFTA2.json", b"{\n}\n")
        self.assertTrue(model.write_text_if_changed(lf, "{\n  \"a\": 1\n}\n"))
        self.assertEqual(lf.read_bytes(), b"{\n  \"a\": 1\n}\n")

    def test_an_unchanged_content_is_not_written_whatever_its_line_ends(self):
        path = self.put("ConfigPeano.json", b"{\r\n}\r\n")
        self.assertFalse(model.write_text_if_changed(path, "{\n}\n"))
        self.assertEqual(path.read_bytes(), b"{\r\n}\r\n")

    def test_a_new_file_takes_its_folder_s_line_end_and_a_named_one_wins(self):
        self.put("ConfigPeano.json", b"{\r\n}\r\n")
        new = self.folder / "ConjecturesPeano.txt"
        self.assertTrue(model.write_text_if_changed(new, "(a)\n"))
        self.assertEqual(new.read_bytes(), b"(a)\r\n")
        script = self.folder / "Generative Logic.command"
        self.assertTrue(model.write_text_if_changed(script, "#!/bin/sh\nexec gui\n", line_end="\n"))
        self.assertEqual(script.read_bytes(), b"#!/bin/sh\nexec gui\n")
        with self.assertRaises(AssertionError):   # the writer chooses the line ends
            model.write_text_if_changed(self.folder / "other.txt", "a\r\n")
        with self.assertRaises(AssertionError):
            model.write_text_if_changed(self.folder / "other.txt", "a\n", line_end="\r")

    def test_the_run_compile_keeps_the_line_ends_of_a_compiled_file(self):
        name = "test_" + uuid.uuid4().hex[:8]
        folder = f".debug/test_runs/{name}"
        run = tree_run({"description": "", "mpl_folder": "files/definitions", "compiled_configs": folder,
                        "batches": [{"tag": "Peano", "anchor": "AnchorPeano",
                                     "mpls": with_uses([{"name": "in", "count": 1}, {"name": "AnchorPeano", "count": 0}])}]})
        try:
            server.compile_and_write(name, run)
            config = ROOT / folder / "ConfigPeano.json"
            before = config.read_bytes()
            config.write_bytes(before.replace(b"\n", b"\r\n"))   # as a CRLF checkout holds it
            run["configs"][0]["mpls"][0]["count"] = 2
            server.compile_and_write(name, run)
            after = config.read_bytes()
            self.assertNotEqual(after.replace(b"\r\n", b"\n"), before)   # the compile changed the config
            self.assertEqual(after.count(b"\n"), after.count(b"\r\n"))   # every line end CRLF
        finally:
            shutil.rmtree(model.run_dir(name), ignore_errors=True)
            shutil.rmtree(ROOT / folder, ignore_errors=True)


class ServerSaveTest(unittest.TestCase):
    """Edits compile in memory; Save writes the run, then its configs when it compiles; the running run never changes."""

    def setUp(self):
        self.name = "test_" + uuid.uuid4().hex[:8]
        self.folder = f".debug/test_runs/{self.name}"
        self.run = tree_run({"description": "first", "mpl_folder": "files/definitions", "compiled_configs": self.folder,
                             "batches": [{"tag": "Peano", "anchor": "AnchorPeano",
                                          "mpls": with_uses([{"name": "in", "count": 1}, {"name": "AnchorPeano", "count": 0}])}]})
        server.compile_and_write(self.name, self.run)

    def tearDown(self):
        shutil.rmtree(model.run_dir(self.name), ignore_errors=True)
        shutil.rmtree(ROOT / self.folder, ignore_errors=True)

    def test_check_writes_nothing_and_configs_follow_the_saved_run(self):
        edited = json.loads(json.dumps(self.run))
        edited["description"] = "checked"
        edited["configs"][0]["mpls"][0]["count"] = 2
        out = server.check_run(edited, self.name)
        self.assertIn("Peano", out["reports"])
        self.assertEqual(model.load_run(self.name)["description"], "first")
        config = ROOT / self.folder / "ConfigPeano.json"
        before = config.read_text(encoding="utf-8")
        server.save_files(self.name, edited)
        self.assertEqual(model.load_run(self.name)["description"], "checked")
        self.assertEqual(config.read_text(encoding="utf-8"), before)
        server.compile_saved(self.name)
        self.assertNotEqual(config.read_text(encoding="utf-8"), before)
        with self.assertRaises(AssertionError):     # a run that does not compile answers with the reason
            server.check_run(dict(edited, configs=[dict(edited["configs"][0], anchor="NoSuchAnchor")]), self.name)

    def test_a_request_on_the_files_waits_while_another_request_holds_them(self):
        # On Windows a check reading the compiled configs while Save's compile replaced them failed on one side or the
        # other; requests on the project's files take turns, while status and the project root still answer.
        http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{http.server_address[1]}"

        def get(path):
            with urllib.request.urlopen(base + path, timeout=30) as reply:
                return json.loads(reply.read())

        answered = threading.Event()
        reader = threading.Thread(target=lambda: (get(f"/api/run?name={self.name}"), answered.set()))
        try:
            with server.FILES_LOCK:
                reader.start()
                self.assertFalse(answered.wait(1.0))   # another request holds the files
                self.assertEqual(get("/api/project"), {"root": str(model.PROJECT_ROOT)})
                self.assertIn("state", get("/api/status"))
            self.assertTrue(answered.wait(30))
        finally:
            reader.join(30)
            http.shutdown()
            http.server_close()

    def test_a_run_holding_a_retired_prover_setting_opens_and_saves_without_it(self):
        # A run file saved before GL retired compress_or_theorems (D-717): the compile names the retired setting, the
        # page receives the run without it and what was removed, and Save writes the run without it.
        held = json.loads(json.dumps(self.run))
        held["configs"][0]["prover"] = {"compress_or_theorems": True}
        model.save_run(self.name, held)
        with self.assertRaisesRegex(AssertionError, "Peano: prover parameter compress_or_theorems is retired"):
            server.compile_saved(self.name)
        answer = server.dispatch("GET", "/api/run", {"name": self.name}, None)
        self.assertEqual(answer["run"]["configs"][0]["prover"], {})
        self.assertEqual(answer["removed_retired"], [{"config": "Peano", "setting": "compress_or_theorems", "value": True,
                                                      "reason": model.RETIRED_PROVER_PARAMETERS["compress_or_theorems"]}])
        self.assertIsNone(server.check_run(answer["run"], self.name)["stale"])   # unsaved: the file still holds it
        server.save_files(self.name, answer["run"])
        server.compile_saved(self.name)
        self.assertNotIn("compress_or_theorems", model.load_run(self.name)["configs"][0]["prover"])
        self.assertEqual(server.dispatch("GET", "/api/run", {"name": self.name}, None)["removed_retired"], [])

    def test_a_run_holding_the_retired_premise_orderings_opens_and_saves_without_it(self):
        # A run file saved before GL retired sizeAllPermutationsAna (every rule gets its join record): the compile
        # names the retired setting, the page receives the run without it and what was removed, and Save writes the
        # run without it.
        held = json.loads(json.dumps(self.run))
        held["configs"][0]["prover"] = {"sizeAllPermutationsAna": 8}
        model.save_run(self.name, held)
        self.assertNotIn("sizeAllPermutationsAna", catalog.PROVER_BY_KEY)
        with self.assertRaisesRegex(AssertionError, "Peano: prover parameter sizeAllPermutationsAna is retired"):
            server.compile_saved(self.name)
        answer = server.dispatch("GET", "/api/run", {"name": self.name}, None)
        self.assertEqual(answer["run"]["configs"][0]["prover"], {})
        self.assertEqual(answer["removed_retired"], [{"config": "Peano", "setting": "sizeAllPermutationsAna", "value": 8,
                                                      "reason": model.RETIRED_PROVER_PARAMETERS["sizeAllPermutationsAna"]}])
        server.save_files(self.name, answer["run"])
        server.compile_saved(self.name)
        self.assertNotIn("sizeAllPermutationsAna", model.load_run(self.name)["configs"][0]["prover"])
        self.assertEqual(server.dispatch("GET", "/api/run", {"name": self.name}, None)["removed_retired"], [])

    def test_a_run_holding_the_wave1_retired_parameters_opens_and_saves_without_them(self):
        retired = {
            "allow_multiplication": False,
            "max_partition_size": 5,
            "enable_quiesce_skip": True,
            "enable_extent_deload": True,
        }
        held = json.loads(json.dumps(self.run))
        held["configs"][0]["prover"] = dict(retired)
        model.save_run(self.name, held)
        for key in retired:
            self.assertNotIn(key, catalog.PROVER_BY_KEY)
        with self.assertRaisesRegex(AssertionError, "Peano: prover parameter .* is retired"):
            server.compile_saved(self.name)
        answer = server.dispatch("GET", "/api/run", {"name": self.name}, None)
        self.assertEqual(answer["run"]["configs"][0]["prover"], {})
        self.assertEqual(answer["removed_retired"], [
            {"config": "Peano", "setting": key, "value": value,
             "reason": model.RETIRED_PROVER_PARAMETERS[key]}
            for key, value in retired.items()
        ])
        server.save_files(self.name, answer["run"])
        server.compile_saved(self.name)
        saved_prover = model.load_run(self.name)["configs"][0]["prover"]
        for key in retired:
            self.assertNotIn(key, saved_prover)
        self.assertEqual(server.dispatch("GET", "/api/run", {"name": self.name}, None)["removed_retired"], [])

    def test_a_run_that_does_not_compile_is_a_draft(self):
        config = (ROOT / self.folder / "ConfigPeano.json").read_text(encoding="utf-8")
        draft = json.loads(json.dumps(self.run))
        draft["description"] = "second"
        draft["configs"][0]["mpls"][0]["count"] = 1.5
        with self.assertRaises(AssertionError):
            server.compile_and_write(self.name, draft)
        self.assertEqual(model.load_run(self.name)["description"], "second")
        self.assertEqual((ROOT / self.folder / "ConfigPeano.json").read_text(encoding="utf-8"), config)
        with self.assertRaises(AssertionError):     # main.py --run refuses the draft
            compiler.check_compiled(model.load_run(self.name), project_interfaces())

    def test_check_reports_this_computer_and_save_keeps_limits_it_cannot_hold(self):
        small = {"ram_bytes": 8 * GIB, "free_bytes": 20 * GIB, "deload_bytes": 0}
        with patch.object(server.machine, "machine_facts", return_value=small):
            out = server.check_run(self.run, self.name)
        self.assertEqual({k: v for k, v in out["machine"].items() if k != "problems"}, small)
        self.assertEqual([p["key"] for p in out["machine"]["problems"]], ["ram_limit_gib", "ssd_deload_limit_gib"])
        self.assertTrue(out["machine"]["problems"][0]["message"].endswith("; at most 8 GiB fits"))
        self.assertTrue(out["machine"]["problems"][1]["message"].endswith("; at most 20 GiB fits"))
        # A run file may be prepared for another computer: Save writes it, and the configs do not change.
        config = (ROOT / self.folder / "ConfigPeano.json").read_text(encoding="utf-8")
        server.save_files(self.name, dict(self.run, ram_limit_gib=4096))
        server.compile_saved(self.name)
        self.assertEqual(model.load_run(self.name)["ram_limit_gib"], 4096)
        self.assertEqual((ROOT / self.folder / "ConfigPeano.json").read_text(encoding="utf-8"), config)
        # So does New run, which compiles and writes in one step.
        server.compile_and_write(self.name, dict(self.run, ram_limit_gib=2048))
        self.assertEqual(model.load_run(self.name)["ram_limit_gib"], 2048)
        self.assertEqual((ROOT / self.folder / "ConfigPeano.json").read_text(encoding="utf-8"), config)
        real = server.check_run(self.run, self.name)["machine"]
        self.assertGreater(real["ram_bytes"], 0)
        self.assertIsInstance(real["problems"], list)

    def test_memory_failure_names_the_allowed_failure(self):
        self.assertEqual(server.memory_failure("x\n[RAM-EXHAUSTED] pool=main\nAssertion failed: RAM exhausted\n"),
                         "RAM exhausted")
        self.assertEqual(server.memory_failure("[SSD-EXHAUSTED] deload_bytes=5\n"), "SSD exhausted")
        self.assertEqual(server.memory_failure("Assertion failed: off[RAM-EXHAUSTED] what=pool\n"), "RAM exhausted")
        self.assertEqual(server.memory_failure("[SSD-EXHAUSTED] a\n[RAM-EXHAUSTED] b\n"), "RAM exhausted")
        self.assertIsNone(server.memory_failure("Traceback (most recent call last):\n"))

    def test_status_names_the_memory_failure_of_a_run(self):
        running = server.RunProcess()
        folder = ROOT / ".debug" / f"test_run_{uuid.uuid4().hex}"
        running.launch([sys.executable, "-c", "import sys; print('[SSD-EXHAUSTED] deload_bytes=5', flush=True); "
                        "sys.exit(3)"], folder / "run.log", self.name)
        try:
            running.process.wait(timeout=60)
            status = running.status()
            self.assertEqual((status["state"], status["exit_code"], status["memory_failure"]),
                             ("finished", 3, "SSD exhausted"))
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_status_fields_match_the_prover(self):
        # The prover's writer (formatSystemLoadJson) and the reader name the same fields.
        source = (ROOT / "GL_Quick_VS" / "GL_Quick" / "src" / "infra" / "system_load.cpp").read_text(encoding="utf-8")
        body = source[source.index("std::string formatSystemLoadJson("):]
        body = body[:body.index("return std::string(buffer")]
        self.assertEqual(set(re.findall(r'\\"(\w+)\\": ', body)), set(server.STATUS_FIELDS))

    def test_start_refuses_limits_this_computer_cannot_hold(self):
        running = server.RunProcess()
        small = {"ram_bytes": 8 * GIB, "free_bytes": 100 * GIB, "deload_bytes": 0}
        with patch.object(server.machine, "machine_facts", return_value=small), \
                self.assertRaisesRegex(AssertionError, "cannot run on this computer: RAM limit 16 GiB is more than "
                                                       "the 8.0 GiB of RAM this computer has"):
            running.start(self.name)
        self.assertIsNone(running.process, "a refused run starts no process")

    def test_the_running_run_and_its_mpl_folder_are_locked(self):
        running = server.RunProcess()
        folder = ROOT / ".debug" / f"test_run_{uuid.uuid4().hex}"
        running.launch([sys.executable, "-c", "import time; time.sleep(600)"], folder / "run.log", self.name)
        running.folder = model.DEFINITIONS_DIR.resolve()
        try:
            with patch.object(server, "RUN_PROCESS", running):
                self.assertEqual(running.locks(run_name=self.name), self.name)
                self.assertIsNone(running.locks(run_name="other"))
                self.assertEqual(running.locks(folder=ROOT / "files" / "definitions"), self.name)
                self.assertIsNone(running.locks(folder=folder))
                with self.assertRaises(AssertionError):
                    server.compile_and_write(self.name, self.run)
                with self.assertRaises(AssertionError):
                    server.save_folder(str(model.DEFINITIONS_DIR), {}, [], None, {}, project_interfaces())
        finally:
            running.stop()
            shutil.rmtree(folder)
        self.assertIsNone(running.locks(run_name=self.name))


ZERO_LEAST = "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[n](in[n,N])(preorder[N,+,i0,n])))\n"
CANCELLATION = ("(>[N,i0,s,+,*,i1]\n\t(AnchorPeano[N,i0,s,+,*,i1])\n\t(>[a,b]\n\t\t(in2[a,b,s])\n\t\t(>[c,d]\n"
                "\t\t\t(in2[c,d,s])\n\t\t\t(>[e]\n\t\t\t\t(in3[e,b,d,+])\n\t\t\t\t(in3[e,a,c,+])\n\t\t\t)\n\t\t)\n\t)\n)\n")


class StaleCompileTest(unittest.TestCase):
    """A config folder its MPL folder left out of date: named by the compiler and by the page's check."""

    def setUp(self):
        self.name = "test_" + uuid.uuid4().hex[:8]
        self.folder = f".debug/test_runs/{self.name}"
        self.definitions = ROOT / ".debug" / "test_runs" / f"{self.name}_definitions"
        shutil.copytree(model.DEFINITIONS_DIR, self.definitions)
        (self.definitions / "stale.conjectures").write_text(ZERO_LEAST, encoding="utf-8")
        run = tree_run({"description": "", "mpl_folder": self.definitions.relative_to(ROOT).as_posix(),
                        "compiled_configs": self.folder,
                        "batches": [{"tag": "Peano", "anchor": "AnchorPeano", "supplied_conjectures": "stale",
                                     "mpls": runnable_peano_mpls()}]})
        server.compile_and_write(self.name, run)
        self.run = model.load_run(self.name)

    def tearDown(self):
        shutil.rmtree(model.run_dir(self.name), ignore_errors=True)
        shutil.rmtree(ROOT / self.folder, ignore_errors=True)
        shutil.rmtree(self.definitions, ignore_errors=True)

    def differences(self):
        configs, _, rows = compiler.compile_run(self.run, model.folder_interfaces(self.definitions))
        return compiler.compiled_differences(self.run, configs, rows)

    def test_a_freshly_compiled_folder_has_no_difference(self):
        self.assertEqual(self.differences(), [])
        self.assertEqual(server.check_run(self.run, self.name)["stale"], [])

    def test_changed_missing_and_left_over_files_differ(self):
        folder = ROOT / self.folder
        config = folder / "ConfigPeano.json"
        config.write_text(config.read_text(encoding="utf-8").replace('"max_count_per_conjecture": 1',
                                                                     '"max_count_per_conjecture": 2'), encoding="utf-8")
        (folder / "ConjecturesPeano.txt").unlink()
        (folder / "ConfigGauss.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.differences(), ["ConfigGauss.json", "ConfigPeano.json", "ConjecturesPeano.txt"])
        with self.assertRaisesRegex(AssertionError, re.escape(
                "is not what the run compiles to (ConfigGauss.json, ConfigPeano.json, ConjecturesPeano.txt); compile the run")):
            compiler.check_compiled(self.run, model.folder_interfaces(self.definitions))

    def test_a_changed_conjectures_file_leaves_its_compiled_file_named_until_the_run_is_compiled(self):
        (self.definitions / "stale.conjectures").write_text(CANCELLATION, encoding="utf-8")
        self.assertEqual(server.check_run(self.run, self.name)["stale"], ["ConjecturesPeano.txt"])
        # A run with unsaved changes gets no list: its Save compiles everything anyway.
        self.assertIsNone(server.check_run(dict(self.run, description="edited"), self.name)["stale"])
        self.assertIsNone(server.dispatch("POST", "/api/check", {"name": self.name},
                                          {"run": dict(self.run, description="edited")})["stale"])
        server.compile_saved(self.name)
        self.assertEqual(server.dispatch("POST", "/api/check", {"name": self.name}, {"run": self.run})["stale"], [])


class RunVariantTest(unittest.TestCase):
    """A run saved to a folder with everything that belongs to it comes back by loading the folder."""

    def setUp(self):
        self.tmp = ROOT / ".debug" / f"test_variant_{uuid.uuid4().hex[:8]}"
        project = self.tmp / "project"
        for part in ("definitions", "runs"):
            (project / "files" / part).mkdir(parents=True)
        # The MPLs the run and its conjectures file use, with every MPL those use, so the conjectures compile; the
        # batch names them all, as run main's Peano batch does, so the native compiler compiles it (Save checks it).
        uses = mpl_check.check_saved_folder(model.DEFINITIONS_DIR)["mpls"]
        batch_mpls = runnable_peano_mpls()
        needed, todo = set(), [m["name"] for m in batch_mpls if m["name"] in uses]
        while todo:
            name = todo.pop()
            if name not in needed:
                needed.add(name)
                todo += uses[name]["uses"]
        for name in sorted(needed):
            shutil.copy(model.DEFINITIONS_DIR / f"{name}.mpl", project / "files" / "definitions")
        (project / "files" / "definitions" / "rows.conjectures").write_text(ROWS, encoding="utf-8")
        default = project_interfaces()
        self.patches = [patch.object(model, "PROJECT_ROOT", project),
                        patch.object(model, "DEFINITIONS_DIR", project / "files" / "definitions"),
                        patch.object(model, "RUNS_DIR", project / "files" / "runs")]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        keep = ("in", "=", "in2", "in3", *needed)
        model.save_folder_interfaces(project / "files" / "definitions", {"description": "variant test",
                                     "interfaces": [i for i in default["interfaces"] if i["name"] in keep]})
        self.run = tree_run({"description": "variant test", "mpl_folder": "files/definitions",
                             "compiled_configs": "files/runs/alpha/configs",
                             "batches": [{"tag": "Peano", "anchor": "AnchorPeano", "supplied_conjectures": "rows",
                                          "mpls": batch_mpls}]})
        server.compile_and_write("alpha", self.run)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_save_and_load_bring_a_run_back(self):
        folder = self.tmp / "saved"
        manifest = variants.save("alpha", folder)
        self.assertEqual(sorted({f["role"] for f in manifest["files"]}), ["config", "conjectures", "definition", "interfaces", "run"])
        for path in ("run.json", "mpls/interfaces.json", "configs/ConfigPeano.json", "mpls/preorder.mpl",
                     "mpls/rows.conjectures", "configs/ConjecturesPeano.txt", variants.MANIFEST):
            self.assertTrue((folder / path).is_file(), path)
        definition = model.DEFINITIONS_DIR / "preorder.mpl"
        original = definition.read_bytes()
        model.save_run("alpha", dict(self.run, description="changed"))
        definition.write_bytes(original + b"\n")
        (model.DEFINITIONS_DIR / "rows.conjectures").write_text("other\n", encoding="utf-8")
        status = {(c["role"], c["key"]): c["status"] for c in variants.inspect(str(folder))["changes"]}
        self.assertEqual(status[("run", "alpha")], "differs")
        self.assertEqual(status[("definition", "preorder")], "differs")
        self.assertEqual(status[("definition", "AnchorPeano")], "same")
        self.assertEqual(status[("conjectures", "rows")], "differs")
        self.assertEqual(variants.load(str(folder)), "alpha")
        self.assertEqual(model.load_run("alpha")["description"], "variant test")
        self.assertEqual(definition.read_bytes(), original)
        self.assertEqual((model.DEFINITIONS_DIR / "rows.conjectures").read_text(encoding="utf-8"), ROWS)
        self.assertTrue(all(c["status"] == "same" for c in variants.inspect(str(folder))["changes"]))

    def test_a_new_run_starts_empty_or_as_a_copy_of_a_run(self):
        self.assertEqual(server.new_run_document("beta", "files/definitions"),
                         {"description": "", "mpl_folder": "files/definitions",
                          "compiled_configs": "files/runs/beta/configs", "configs": [], "batches": []})
        saved = model.load_run("alpha")
        copied = server.new_run_document("beta", "files/definitions", "alpha")
        self.assertEqual((copied["description"], copied["configs"], copied["batches"]),
                         ("variant test", saved["configs"], saved["batches"]))
        copied["configs"][0]["name"] = "Other"   # a copy: the source's configs and batches stay as they are
        copied["batches"][0]["name"] = "Other"
        self.assertEqual((model.load_run("alpha")["configs"][0]["name"], model.load_run("alpha")["batches"][0]["name"]),
                         ("Peano", "Peano"))
        out = server.dispatch("POST", "/api/new-run", {}, {"name": "beta", "mpl_folder": "files/definitions", "copy": "alpha"})
        self.assertIn("beta", out["runs"])
        self.assertEqual((model.load_run("beta")["configs"], model.load_run("beta")["batches"]),
                         (saved["configs"], saved["batches"]))
        for name, folder, source in (("beta", "files/definitions", None), ("gamma", "files/definitions", "nosuchrun"),
                                     ("gamma", "files/nosuchfolder", None)):
            with self.assertRaises(AssertionError):   # a taken name, an unknown run, a missing folder
                server.new_run_document(name, folder, source)

    def test_a_copy_takes_the_memory_limits(self):
        model.save_run("alpha", dict(model.load_run("alpha"), ram_limit_gib=24, ssd_deload_limit_gib=120))
        copied = server.new_run_document("beta", "files/definitions", "alpha")
        self.assertEqual((copied["ram_limit_gib"], copied["ssd_deload_limit_gib"]), (24, 120))
        model.save_run("alpha", {k: v for k, v in model.load_run("alpha").items() if k != "ram_limit_gib"})
        copied = server.new_run_document("gamma", "files/definitions", "alpha")
        self.assertNotIn("ram_limit_gib", copied)   # a limit at its default stays absent
        self.assertEqual(copied["ssd_deload_limit_gib"], 120)

    def test_delete_run_removes_its_folder_and_never_main(self):
        server.dispatch("POST", "/api/new-run", {}, {"name": "beta", "mpl_folder": "files/definitions", "copy": "alpha"})
        self.assertTrue((model.run_dir("beta") / "configs" / "ConfigPeano.json").is_file())
        # The run's outputs live in its folder and go with it.
        (model.run_dir("beta") / "theorems").mkdir()
        (model.run_dir("beta") / "theorems" / "theorems.txt").write_text("(theorem)", encoding="utf-8")
        out = server.dispatch("POST", "/api/delete-run", {}, {"name": "beta"})
        self.assertEqual(out["runs"], ["alpha"])
        self.assertFalse(model.run_dir("beta").exists())
        with self.assertRaisesRegex(AssertionError, "does not exist any more"):   # a page still showing it cannot save it back
            server.dispatch("POST", "/api/save", {"name": "beta"}, {"run": self.run})
        self.assertFalse(model.run_dir("beta").exists())
        with self.assertRaisesRegex(AssertionError, "does not exist"):
            server.delete_run("beta")
        server.dispatch("POST", "/api/new-run", {}, {"name": "main", "mpl_folder": "files/definitions", "copy": "alpha"})
        with self.assertRaisesRegex(AssertionError, "cannot be deleted"):
            server.delete_run("main")
        running = Mock()
        running.locks.return_value = "alpha"
        with patch.object(server, "RUN_PROCESS", running), self.assertRaisesRegex(AssertionError, "in progress"):
            server.delete_run("alpha")
        model.save_run("alpha", dict(model.load_run("alpha"), compiled_configs="files/elsewhere"))
        with self.assertRaisesRegex(AssertionError, "outside its folder"):
            server.delete_run("alpha")
        self.assertEqual(model.list_runs(), ["alpha", "main"])

    def test_layout_is_served_to_the_editor(self):
        out = server.dispatch("POST", "/api/layout", {}, {"text": "(p[a]) :=\n(&(q[a])(r[a]))", "conjectures": False})
        self.assertEqual(out, {"text": "(p[a]) :=\n(&\n\t(q[a])\n\t(r[a])\n)\n"})

    def test_a_save_needs_a_new_folder_and_a_compiling_run(self):
        taken = self.tmp / "taken"
        taken.mkdir()
        (taken / "note.txt").write_text("x", encoding="utf-8")
        with self.assertRaises(AssertionError):
            variants.save("alpha", taken)
        with self.assertRaises(AssertionError):
            variants.save("alpha", "relative/folder")
        broken = json.loads(json.dumps(self.run))
        broken["configs"][0]["mpls"][0]["count"] = 1.5
        model.save_run("alpha", broken)
        with self.assertRaises(AssertionError):
            variants.save("alpha", self.tmp / "fresh")
        self.assertFalse((self.tmp / "fresh").exists())

    def test_a_manifest_stays_inside_its_folder(self):
        folder = self.tmp / "saved"
        variants.save("alpha", folder)
        manifest = json.loads((folder / variants.MANIFEST).read_text(encoding="utf-8"))
        manifest["files"][0]["path"] = "../outside.json"
        (folder / variants.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(AssertionError):
            variants.read_manifest(str(folder))
        with self.assertRaises(AssertionError):     # no manifest: not a saved run
            variants.inspect(str(self.tmp))


class RunStopTest(unittest.TestCase):
    # The "run": starts a grandchild that loops forever, records its process id, then sleeps.
    RUN = ("import subprocess, sys, time, pathlib\n"
           "child = subprocess.Popen([sys.executable, '-c', 'import time\\nwhile True: time.sleep(0.2)'])\n"
           "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\n"
           "time.sleep(600)\n")

    def setUp(self):
        # Run logs lie inside the project (RunProcess.launch asserts it).
        self.folder = ROOT / ".debug" / f"test_run_{uuid.uuid4().hex}"
        self.folder.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.folder)

    @staticmethod
    def alive(pid):
        if sys.platform.startswith("win"):
            listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
            return str(pid) in listed.split()
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    def test_stop_ends_the_run_and_every_process_it_started(self):
        pid_file = self.folder / "grandchild.pid"
        run = server.RunProcess()
        self.assertEqual(run.status()["state"], "idle")
        run.launch([sys.executable, "-c", self.RUN, str(pid_file)], self.folder / "run.log", "demo")
        try:
            for _ in range(400):
                if pid_file.exists() and pid_file.read_text():
                    break
                time.sleep(0.05)
            grandchild = int(pid_file.read_text())
            self.assertEqual(run.status()["state"], "running")
            with self.assertRaises(AssertionError):
                run.launch([sys.executable, "-c", "pass"], self.folder / "other.log", "other")
        finally:
            status = run.stop()
        self.assertEqual(status["state"], "stopped")
        self.assertIsNone(status["report"])
        for _ in range(200):
            if not self.alive(grandchild):
                break
            time.sleep(0.05)
        self.assertFalse(self.alive(grandchild))
        seconds = run.status()["seconds"]
        time.sleep(1.1)
        self.assertEqual(run.status()["seconds"], seconds, "a stopped run's duration stays fixed")
        with self.assertRaises(AssertionError):
            run.stop()

    def test_log_outside_the_project_asserts(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(AssertionError):
                server.RunProcess().launch([sys.executable, "-c", "pass"], Path(folder) / "run.log", "demo")

    def test_finished_run_reports_its_batches(self):
        descriptor = f"test_{uuid.uuid4().hex}"
        timing = ROOT / ".debug" / f"frame_timing_{descriptor}.jsonl"
        timing.write_text("\n".join(json.dumps(r) for r in [
            {"batch": "Peano", "parent": "python.pipeline", "stage": "native.conjecturer", "seconds": 2.0},
            {"batch": "Peano", "parent": "python.pipeline", "stage": "native.Peano", "seconds": 5.0},
            # The stage leaves out the intermittent compression; the page shows the log's Runtime prover.
            {"batch": "Peano", "parent": "native.Peano", "stage": "native.prover", "seconds": 2.5}]), encoding="utf-8")
        try:
            run = server.RunProcess()
            run.launch([sys.executable, "-c", "print('Runtime prover: 3 seconds'); print('Number proven theorems: 7')"],
                       self.folder / "run.log", "demo",
                       descriptor, ["Peano", "Gauss"])
            run.process.wait(60)
            status = run.status()
        finally:
            timing.unlink()
        self.assertEqual((status["state"], status["exit_code"]), ("finished", 0))
        peano, gauss = status["report"]["batches"]
        self.assertEqual(peano, {"tag": "Peano", "theorems": 7, "conjecturer": 2.0, "ce_filter": None,
                                 "prover": 3.0, "total": 7.0})
        self.assertEqual(gauss["theorems"], None)
        self.assertTrue(isinstance(status["books"], list))

    def test_stop_request_without_a_run_asserts(self):
        with patch.object(server, "RUN_PROCESS", server.RunProcess()):
            with self.assertRaises(AssertionError):
                server.dispatch("POST", "/api/stop", {}, None)

    def test_a_failed_run_tells_its_own_book_from_an_earlier_runs(self):
        # The incubator book is an earlier run's; the run writes the main book's index page, then fails.
        runs = self.folder / "runs"
        (runs / "demo").mkdir(parents=True)
        (runs / "demo" / "run.json").write_text(json.dumps({
            "format": model.RUN_FORMAT, "name": "demo", "mpl_folder": "files/definitions",
            "compiled_configs": "files/runs/demo/configs",
            "configs": [{"name": "A"}], "batches": [{"name": "A", "config": "A", "book_title": "Branch A"}]}),
            encoding="utf-8")
        book, incubator = runs / "demo" / "books" / "A", runs / "demo" / "books" / "A" / "incubator"
        book.mkdir(parents=True)
        incubator.mkdir(parents=True)
        (incubator / "index.html").write_text("<p>earlier</p>", encoding="utf-8")
        earlier = time.time() - 3600
        os.utime(incubator / "index.html", (earlier, earlier))
        code = f"import pathlib, sys; pathlib.Path({str(book / 'index.html')!r}).write_text('<p>book</p>'); sys.exit(1)"
        with patch.object(model, "RUNS_DIR", runs):
            run = server.RunProcess()
            run.launch([sys.executable, "-c", code], self.folder / "run.log", "demo")
            run.process.wait(60)
            status = run.status()
        self.assertEqual((status["state"], status["exit_code"]), ("finished", 1))
        self.assertEqual(status["run_books"], [{"tip": "A", "title": "Branch A", "main": True, "incubator": True}])
        self.assertEqual(status["run_books_written"], {"A": {"main": True, "incubator": False}})


class RunReportTest(unittest.TestCase):
    LOG = ("Runtime prover: 6 seconds\nNumber proven theorems: 12\n"
           "Runtime intermittent compression (included in prover): 1 seconds\n"
           "Runtime prover: 3.5 seconds\nNumber proven theorems: 4\n"
           "          66702 checks, 0 failures — airtight.\n"
           "[lean-export] kernel check passed: files/full_proof_graph/lean_export\n"
           "\nFull run verification: 265663 checks, 2 failures.\nOverall runtime: 340.5 seconds\n")

    def test_report_reads_theorems_seconds_and_checks(self):
        timing = "\n".join(json.dumps(r) for r in [
            {"batch": "A", "parent": "python.pipeline", "stage": "native.conjecturer", "seconds": 1.5},
            {"batch": "A", "parent": "python.pipeline", "stage": "native.A", "seconds": 10.0},
            {"batch": "A", "parent": "native.A", "stage": "native.ce_filter", "seconds": 2.0},
            {"batch": "A", "parent": "native.A", "stage": "native.prover", "seconds": 5.0},
            {"batch": "A", "parent": "native.A", "stage": "native.compressor.intermittent", "seconds": 1.0},
            {"batch": "B", "parent": "python.pipeline", "stage": "native.B", "seconds": 4.0},
            {"batch": "B", "parent": "native.B", "stage": "native.prover", "seconds": 3.5}])
        result = report.run_report(self.LOG, timing, ["A", "B", "C"], "main")
        self.assertEqual(result["batches"], [
            {"tag": "A", "theorems": 12, "conjecturer": 1.5, "ce_filter": 2.0, "prover": 6.0, "total": 11.5},
            {"tag": "B", "theorems": 4, "conjecturer": None, "ce_filter": None, "prover": 3.5, "total": 4.0},
            {"tag": "C", "theorems": None, "conjecturer": None, "ce_filter": None, "prover": None, "total": None}])
        self.assertEqual(result["overall"], 340.5)
        self.assertEqual(result["verifier"], {"checks": 265663, "failures": 2})
        self.assertEqual(result["lean"], "passed")
        self.assertFalse(result["shortcut"])
        self.assertTrue(report.run_report(self.LOG, timing, ["A", "B", "C"], "main", shortcut=True)["shortcut"])

    def test_empty_log_and_timing(self):
        result = report.run_report("", "", ["A"], "main")
        self.assertEqual((result["overall"], result["verifier"], result["lean"], result["hardware"]),
                         (None, None, None, None))
        self.assertEqual(result["batches"][0]["theorems"], None)

    def test_more_batches_in_the_log_than_in_the_run_asserts(self):
        with self.assertRaises(AssertionError):
            report.run_report(self.LOG, "", ["A"], "main")

    def test_books_and_their_pages_are_served(self):
        with tempfile.TemporaryDirectory() as folder:
            runs = Path(folder)
            (runs / "demo").mkdir()
            (runs / "demo" / "run.json").write_text(json.dumps({
                "format": model.RUN_FORMAT, "name": "demo", "mpl_folder": "files/definitions",
                "compiled_configs": "files/runs/demo/configs",
                "configs": [{"name": "A"}], "batches": [{"name": "A", "config": "A", "book_title": "Demo Book"}]}),
                encoding="utf-8")
            book, incubator = runs / "demo" / "books" / "A", runs / "demo" / "books" / "A" / "incubator"
            book.mkdir(parents=True)
            incubator.mkdir(parents=True)
            (book / "index.html").write_text("<p>book</p>", encoding="utf-8")
            (book / "chapter 1.html").write_text("<p>chapter</p>", encoding="utf-8")
            (incubator / "index.html").write_text("<p>incubator book</p>", encoding="utf-8")
            with patch.object(model, "RUNS_DIR", runs):
                self.assertEqual(report.books("missing"), [])
                self.assertEqual(report.books_written("missing", 0), {})
                self.assertEqual(report.books("demo"),
                                 [{"tip": "A", "title": "Demo Book", "main": True, "incubator": True}])
                # A book counts as written by a run when its index page is not older than the run's start.
                written = (book / "index.html").stat().st_mtime
                os.utime(incubator / "index.html", (written - 60, written - 60))
                self.assertEqual(report.books_written("demo", written), {"A": {"main": True, "incubator": False}})
                self.assertEqual(report.books_written("demo", written + 1), {"A": {"main": False, "incubator": False}})
                self.assertEqual(report.books_written("demo", written - 120), {"A": {"main": True, "incubator": True}})
                (book / "index.html").unlink()
                self.assertEqual(report.books_written("demo", 0), {"A": {"main": False, "incubator": True}})
                (book / "index.html").write_text("<p>book</p>", encoding="utf-8")
                (runs / "demo" / "books" / "index.html").write_text("<p>library</p>", encoding="utf-8")
                http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
                threading.Thread(target=http.serve_forever, daemon=True).start()
                base = f"http://127.0.0.1:{http.server_address[1]}"
                try:
                    for library_url in ("/proofs/demo", "/proofs/demo/", "/proofs/demo/index.html"):
                        with urllib.request.urlopen(base + library_url) as answer:
                            self.assertEqual(answer.read(), b"<p>library</p>", library_url)
                            self.assertTrue(answer.headers["Content-Type"].startswith("text/html"))
                    with urllib.request.urlopen(base + "/proofs/demo/A/index.html") as answer:
                        self.assertEqual(answer.read(), b"<p>book</p>")
                        self.assertTrue(answer.headers["Content-Type"].startswith("text/html"))
                    with urllib.request.urlopen(base + "/proofs/demo/A/chapter%201.html") as answer:
                        self.assertEqual(answer.read(), b"<p>chapter</p>")
                    with urllib.request.urlopen(base + "/proofs/demo/A/incubator/") as answer:
                        self.assertEqual(answer.read(), b"<p>incubator book</p>")
                    for path in ("/proofs/demo/A/missing.html", "/proofs/demo/other/index.html",
                                 "/proofs/other/A/index.html", "/proofs/demo/A/%2e%2e/%2e%2e/run.json",
                                 "/proofs/demo/%2e%2e/run.json",
                                 "/proofs/demo/shortcut/index.html", "/proofs/main/index.html"):
                        with self.assertRaises(urllib.error.HTTPError) as caught:
                            urllib.request.urlopen(base + path)
                        self.assertEqual(caught.exception.code, 404, path)
                finally:
                    http.shutdown()
                    http.server_close()


def load_sample(batch="Peano", ram_used=6 * GIB, ssd_used=0, ssd_peak=0, deload=False, final=False):
    """One memory status sample of a batch, as the prover writes it."""
    return {"schema": 2, "batch": batch, "pid": 4242, "ram_limit_bytes": 16 * GIB, "ram_used_bytes": ram_used,
            "ssd_limit_bytes": 50 * GIB, "ssd_used_bytes": ssd_used, "ssd_peak_bytes": ssd_peak,
            "ssd_deload_started": deload, "final": final, "logical_cpus": 32, "cpu_gl_percent": 63.4,
            "cpu_machine_percent": 71.0}


def write_sample(path, sample):
    """Replace the memory status file atomically, waiting out a momentary reader, as the prover does."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(sample), encoding="utf-8")
    model.replace_file_atomically(temporary, path)


def hold_without_sharing(path):
    """Open `path` on Windows with no sharing at all, so every other open is refused (`PermissionError`) until
    the returned closer runs, as the instant of the prover's replacement of the memory status file refuses it."""
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                     wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    generic_read, no_sharing, open_existing, normal = 0x80000000, 0, 3, 0x80
    handle = kernel32.CreateFileW(str(path), generic_read, no_sharing, None, open_existing, normal, None)
    assert handle not in (None, wintypes.HANDLE(-1).value), f"{path}: no exclusive handle ({ctypes.get_last_error()})"
    return lambda: kernel32.CloseHandle(handle)


class SystemLoadTest(unittest.TestCase):
    """The System load of a GUI run: the prover's latest memory status sample, with what the run's samples showed."""

    def setUp(self):
        self.folder = ROOT / ".debug" / f"test_run_{uuid.uuid4().hex}"
        self.folder.mkdir(parents=True)
        self.paths = []
        self.run = server.RunProcess()
        self.launch()

    def tearDown(self):
        if self.run.process.poll() is None:
            self.run.stop()
        for path in self.paths:
            path.unlink(missing_ok=True)
        shutil.rmtree(self.folder)

    def launch(self):
        descriptor = f"test_{uuid.uuid4().hex}"
        self.run.launch([sys.executable, "-c", "import time; time.sleep(600)"], self.folder / f"{descriptor}.log",
                        "demo", descriptor, ["Peano", "Gauss"])
        self.assertEqual(self.run.status_path, model.memory_status_path(descriptor))
        self.paths.append(self.run.status_path)
        return self.run.status_path

    def load(self):
        return self.run.status()["system_load"]

    def test_nothing_before_the_first_sample(self):
        self.assertIsNone(self.load())
        self.assertIsNone(self.run.system_load(True))
        self.assertIsNone(server.RunProcess().status().get("system_load"))   # no run started yet

    def test_samples_before_and_after_deload(self):
        write_sample(self.run.status_path, load_sample())
        self.assertEqual(self.load(), {
            "batch": "Peano", "final": False, "ram_limit_bytes": 16 * GIB, "ram_used_bytes": 6 * GIB,
            "ssd_limit_bytes": 50 * GIB, "ssd_used_bytes": 0, "logical_cpus": 32, "cpu_gl_percent": 63.4,
            "cpu_machine_percent": 71.0, "deload_started": False, "ssd_peak_bytes": 0})
        write_sample(self.run.status_path, load_sample(ssd_used=2 * GIB, ssd_peak=3 * GIB, deload=True))
        load = self.run.system_load(True)
        self.assertEqual((load["deload_started"], load["ssd_used_bytes"], load["ssd_peak_bytes"]),
                         (True, 2 * GIB, 3 * GIB))

    def test_two_batches_keep_the_run_values(self):
        write_sample(self.run.status_path, load_sample(ssd_used=1 * GIB, ssd_peak=3 * GIB, deload=True, final=True))
        self.assertTrue(self.load()["deload_started"])
        write_sample(self.run.status_path, load_sample(batch="Gauss", ssd_peak=1 * GIB))   # a new batch starts afresh
        load = self.load()
        self.assertEqual((load["batch"], load["final"], load["ssd_used_bytes"]), ("Gauss", False, 0))
        self.assertTrue(load["deload_started"], "deload that started in a batch stays started for the run")
        self.assertEqual(load["ssd_peak_bytes"], 3 * GIB, "the run's peak, not the shown batch's")

    def test_the_last_sample_stays_after_the_run_until_the_next_starts(self):
        write_sample(self.run.status_path, load_sample(batch="Gauss", deload=True, ssd_peak=1 * GIB, final=True))
        seen = self.load()
        self.run.stop()
        self.assertEqual(self.load(), seen)
        self.run.status_path.unlink()
        self.assertEqual(self.load(), seen, "the server keeps the last sample after the run")
        self.launch()
        self.assertIsNone(self.load(), "a new run shows nothing until its first sample")

    def test_the_run_summary_covers_batches_no_page_watched(self):
        # main.py folds every finished batch into the run's summary: a deload in a batch the page never sampled
        # still counts, and so does that batch's peak.
        model.reset_memory_summary(self.run.status_path)
        self.paths.append(model.memory_run_summary_path(self.run.status_path))
        write_sample(self.run.status_path, load_sample(ssd_used=1 * GIB, ssd_peak=4 * GIB, deload=True, final=True))
        model.fold_memory_status(self.run.status_path, "Peano")
        write_sample(self.run.status_path, load_sample(batch="Gauss"))   # the page's first sample: no deload in it
        load = self.load()
        self.assertEqual((load["batch"], load["deload_started"], load["ssd_peak_bytes"]), ("Gauss", True, 4 * GIB))

    def test_a_status_file_gone_while_the_run_runs_asserts(self):
        write_sample(self.run.status_path, load_sample())
        self.load()
        self.run.status_path.unlink()
        with self.assertRaisesRegex(AssertionError, "disappeared while the run runs"):
            self.load()

    def test_a_new_run_never_shows_an_earlier_file_of_its_name(self):
        self.run.stop()
        descriptor = f"test_{uuid.uuid4().hex}"
        stale = model.memory_status_path(descriptor)
        self.paths.append(stale)
        write_sample(stale, load_sample(deload=True))
        self.run.launch([sys.executable, "-c", "import time; time.sleep(600)"], self.folder / "again.log", "demo", descriptor)
        self.assertFalse(stale.exists())
        self.assertIsNone(self.load())

    def test_status_file_contract(self):
        path = self.folder / "status.json"
        write_sample(path, load_sample())
        self.assertEqual(server.read_status_file(path)["cpu_gl_percent"], 63.4)
        broken = [({"extra": 1}, "exactly the fields"), ({"schema": 1}, "schema 1"), ({"pid": True}, "pid must be"),
                  ({"gpu_gl_percent": None}, "exactly the fields"),
                  ({"cpu_gl_percent": 100.5}, "cpu_gl_percent = 100.5 is not 0 to 100"),
                  ({"cpu_machine_percent": "71"}, "cpu_machine_percent must be"),
                  ({"ssd_used_bytes": 2, "ssd_peak_bytes": 1}, "a deload peak below the deload now"),
                  ({"ssd_limit_bytes": 0}, "not positive"), ({"batch": ""}, "no batch tag"),
                  ({"ram_used_bytes": -1}, "a negative count")]
        for change, message in broken:
            write_sample(path, dict(load_sample(), **change))
            with self.assertRaisesRegex(AssertionError, message):
                server.read_status_file(path)
        sample = load_sample()
        del sample["final"]
        write_sample(path, sample)
        with self.assertRaisesRegex(AssertionError, "exactly the fields"):
            server.read_status_file(path)


    @unittest.skipUnless(os.name == "nt", "only Windows refuses to open a file being replaced")
    def test_status_file_read_waits_out_the_provers_replacement(self):
        # The run page's server raised PermissionError when it opened the status file at the instant the
        # prover replaced it (run intermittent_01); the read now waits that instant out.
        path = self.folder / "status.json"
        write_sample(path, load_sample(batch="FTA1"))
        release = hold_without_sharing(path)
        closer = threading.Timer(0.3, release)
        started = time.monotonic()
        closer.start()
        self.assertEqual(server.read_status_file(path)["batch"], "FTA1")
        closer.join()
        self.assertGreaterEqual(time.monotonic() - started, 0.25, "the read waited for the replacement")

class MplFolderServerTest(unittest.TestCase):
    """The MPL editor's server side: opening, saving and saving-as a folder, the run gate and the console's log."""

    def setUp(self):
        self.tmp = ROOT / ".debug" / f"test_mpl_folder_{uuid.uuid4().hex[:8]}"
        self.folder = self.tmp / "mpls"
        self.folder.mkdir(parents=True)
        (self.folder / "succOf.mpl").write_bytes(b"(succOf[N,s,x,y]) :=\r\n(&\r\n\t(in[x,N])\r\n\t(in2[x,y,s])\r\n)\r\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def entry(self, name, args):
        return {"name": name, "args": [{"name": a, "type": "(1)", "combinable": True, "role": "", "unique": False} for a in args],
                "notation": {"reads": rf"\mathrm{{{name}}}(" + ", ".join(f"{{{a}}}" for a in args) + ")"}}

    def test_folder_paths_and_interfaces(self):
        self.assertEqual(model.folder_path("files/definitions"), ROOT / "files" / "definitions")
        self.assertEqual(model.stored_folder(ROOT / "files" / "definitions"), "files/definitions")
        self.assertEqual(model.stored_folder(self.tmp.parent.parent.parent), str(self.tmp.parent.parent.parent.resolve()))
        self.assertEqual([i["name"] for i in model.folder_interfaces(self.folder)["interfaces"]], ["in", "=", "in2", "in3"])
        document = model.atomic_interfaces_document()
        document["interfaces"][0] = dict(document["interfaces"][0], args=[])
        model.save_folder_interfaces(self.folder, document)
        self.assertEqual(model.folder_interfaces(self.folder)["interfaces"][0], model.ATOMIC_INTERFACES[0])

    def test_state_and_save_keep_line_ends_and_refuse_changed_files(self):
        state = server.folder_state(str(self.folder))
        self.assertEqual((state["mpls"], state["interfaces"]), ({"succOf": "(succOf[N,s,x,y]) :=\n(&\n\t(in[x,N])\n\t(in2[x,y,s])\n)\n"}, None))
        self.assertIn("no interfaces.json", state["check"]["problems"][0]["message"])
        interfaces = dict(model.atomic_interfaces_document(), interfaces=model.ATOMIC_INTERFACES + [self.entry("succOf", "Nsxy")])
        text = state["mpls"]["succOf"].replace("(in[x,N])", "(in[y,N])")
        after = server.save_folder(str(self.folder), {"succOf": text, "fresh": "(fresh[x,N]) :=\n(in[x,N])\n"}, [], interfaces,
                                   {"succOf": state["mpls"]["succOf"], "fresh": None}, None)
        self.assertEqual(sorted(after["mpls"]), ["fresh", "succOf"])
        self.assertIn(b"\r\n", (self.folder / "succOf.mpl").read_bytes())
        self.assertEqual((self.folder / "fresh.mpl").read_bytes(), b"(fresh[x,N]) :=\r\n(in[x,N])\r\n")
        with self.assertRaises(AssertionError):     # the editor read another text than the disk holds now
            server.save_folder(str(self.folder), {"succOf": text + "x"}, [], None, {"succOf": state["mpls"]["succOf"]},
                               after["interfaces"])
        with self.assertRaises(AssertionError):     # interfaces.json changed since
            server.save_folder(str(self.folder), {}, [], None, {}, None)
        with self.assertRaises(AssertionError):     # a name that is no MPL name
            server.save_folder(str(self.folder), {"../x": "y"}, [], None, {"../x": None}, after["interfaces"])
        gone = server.save_folder(str(self.folder), {}, ["fresh"], None, {"fresh": after["mpls"]["fresh"]}, after["interfaces"])
        self.assertEqual(sorted(gone["mpls"]), ["succOf"])

    def test_save_writes_the_types_the_bodies_give(self):
        interfaces = dict(model.atomic_interfaces_document(), interfaces=model.ATOMIC_INTERFACES + [self.entry("succOf", "Nsxy")])
        after = server.save_folder(str(self.folder), {}, [], interfaces, {}, None)
        types = lambda: [a["type"] for a in model.folder_interfaces(self.folder)["interfaces"][-1]["args"]]
        self.assertEqual(types(), ["P(1)", "P(x(1)(1))", "(1)", "(1)"])   # the page sent numbers everywhere
        self.assertEqual(after["check"]["problems"], [])
        # A body changes alone (no interfaces sent): y now names a set, and interfaces.json follows.
        text = after["mpls"]["succOf"].replace("\t(in2[x,y,s])", "\t(&\n\t\t(in2[x,x,s])\n\t\t(in[x,y])\n\t)")
        again = server.save_folder(str(self.folder), {"succOf": text}, [], None, {"succOf": after["mpls"]["succOf"]},
                                   after["interfaces"])
        self.assertEqual(types(), ["P(1)", "P(x(1)(1))", "(1)", "P(1)"])
        self.assertEqual(again["check"]["problems"], [])

    def test_save_as_creates_the_folder_and_its_interfaces(self):
        target = self.tmp / "new folder"
        state = server.save_mpl_as(str(target), "succ2", "(succ2[N,s,x,y]) :=\n(&\n\t(in[x,N])\n\t(in2[x,y,s])\n)\n",
                                   self.entry("succ2", "Nsxy"), False)
        self.assertEqual([i["name"] for i in state["interfaces"]["interfaces"]], ["in", "=", "in2", "in3", "succ2"])
        self.assertEqual([a["type"] for a in state["interfaces"]["interfaces"][-1]["args"]], ["P(1)", "P(x(1)(1))", "(1)", "(1)"])
        self.assertEqual(state["check"]["problems"], [])
        with self.assertRaises(AssertionError):     # an MPL of that name (capitals aside) is replaced only when confirmed
            server.save_mpl_as(str(target), "Succ2", "(Succ2[x,N]) :=\n(in[x,N])\n", self.entry("Succ2", "xN"), False)
        state = server.save_mpl_as(str(target), "Succ2", "(Succ2[x,N]) :=\n(in[x,N])\n", self.entry("Succ2", "xN"), True)
        self.assertEqual(list(state["mpls"]), ["Succ2"])
        self.assertEqual(sorted(p.name for p in target.glob("*.mpl")), ["Succ2.mpl"])

    def test_a_run_whose_mpls_do_not_compile_does_not_start(self):
        name = "test_" + uuid.uuid4().hex[:8]
        (self.folder / "AnchorPeano.mpl").write_bytes((model.DEFINITIONS_DIR / "AnchorPeano.mpl").read_bytes())
        (self.folder / "NaturalNumbers.mpl").write_text("(NaturalNumbers[N,i0,s,+,*]) :=\n(in[N,N]\n", encoding="utf-8")
        run = tree_run({"description": "", "mpl_folder": str(self.folder), "compiled_configs": f".debug/test_runs/{name}",
                        "batches": [{"tag": "Peano", "anchor": "AnchorPeano", "mpls": [{"name": "AnchorPeano", "count": 0}]}]})
        model.save_run(name, run)
        try:
            with self.assertRaises(AssertionError) as refused:
                server.RunProcess().start(name, False)
            self.assertIn("AnchorPeano, NaturalNumbers", str(refused.exception))
        finally:
            shutil.rmtree(model.run_dir(name), ignore_errors=True)

    def test_run_compiles_the_saved_run_before_it_starts(self):
        name = "test_" + uuid.uuid4().hex[:8]
        folder = f".debug/test_runs/{name}"
        run = tree_run({"description": "", "mpl_folder": "files/definitions", "compiled_configs": folder,
                        "batches": [{"tag": "Peano", "anchor": "AnchorPeano",
                                     "mpls": with_uses([{"name": "in", "count": 1}, {"name": "AnchorPeano", "count": 0}])}]})
        server.compile_and_write(name, run)
        visu = ROOT / folder / "ConfigVisu.json"
        visu.write_text("{}", encoding="utf-8")         # stale, as after an MPL saved since the last compile
        launched = []
        running = server.RunProcess()
        try:
            with patch.object(running, "launch", lambda *a, **k: launched.append(a) or {"state": "running"}):
                running.start(name, False)
            self.assertEqual(len(launched), 1)
            self.assertEqual(compiler.check_compiled(model.load_run(name), project_interfaces()), ["Peano"])
        finally:
            shutil.rmtree(model.run_dir(name), ignore_errors=True)
            shutil.rmtree(ROOT / folder, ignore_errors=True)

    def test_log_returns_complete_lines_from_an_offset(self):
        running = server.RunProcess()
        log = self.tmp / "run.log"
        code = "import sys, time; print('one', flush=True); sys.stdout.write('tw'); sys.stdout.flush(); time.sleep(600)"
        running.launch([sys.executable, "-c", code], log, "probe")
        try:
            deadline = time.time() + 30
            while time.time() < deadline and b"tw" not in log.read_bytes():
                time.sleep(0.1)
            first = running.log(0)
            self.assertEqual((first["text"], first["state"]), ("one\n", "running"))
            self.assertEqual(running.log(first["next"])["text"], "")
        finally:
            running.stop()
        self.assertEqual(running.log(first["next"])["text"], "tw")
        self.assertEqual(server.RunProcess().log(0)["state"], "idle")


class NativeCompilerMissingTest(unittest.TestCase):
    """Save and Compile in a GL folder without its native compiler: a message naming it, and nothing written."""

    MISSING = FileNotFoundError("Native executable not found. Looked for: GL_Quick_VS/GL_Quick/gl_quick.exe")

    def setUp(self):
        # A folder whose conjecture passes the Python check, so that the native check would hand it to the compiler:
        # the MPLs ROWS uses, with every MPL those use, their interfaces, and the conjectures file.
        self.tmp = ROOT / ".debug" / f"test_native_missing_{uuid.uuid4().hex[:8]}"
        self.folder = self.tmp / "mpls"
        self.folder.mkdir(parents=True)
        uses = mpl_check.check_saved_folder(model.DEFINITIONS_DIR)["mpls"]
        needed, todo = set(), ["AnchorPeano", "preorder"]
        while todo:
            name = todo.pop()
            if name not in needed:
                needed.add(name)
                todo += uses[name]["uses"]
        for name in sorted(needed):
            shutil.copy(model.DEFINITIONS_DIR / f"{name}.mpl", self.folder)
        keep = ("in", "=", "in2", "in3", *needed)
        model.save_folder_interfaces(self.folder, {"description": "native compiler test",
                                                   "interfaces": [i for i in project_interfaces()["interfaces"]
                                                                  if i["name"] in keep]})
        (self.folder / "rows.conjectures").write_text(ROWS, encoding="utf-8")
        self.state = server.folder_state(str(self.folder))
        self.assertEqual(self.state["check"]["problems"], [])
        self.assertIsNotNone(self.state["check"]["conjectures"]["rows"]["rows"][0]["numbered"])

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def files(self):
        return {path.name: path.read_bytes() for path in self.folder.iterdir()}

    def test_the_check_names_the_missing_compiler(self):
        use = "Save and Compile compile the folder's conjectures with it"
        with patch.object(run_modes, "_find_gl_quick_exe", return_value=Path("gl_quick.exe")):
            self.assertIsNone(server.assert_native_compiler(use, "nothing was saved"))
        with patch.object(run_modes, "_find_gl_quick_exe", side_effect=self.MISSING):
            with self.assertRaisesRegex(AssertionError, r"native compiler is missing \(Native executable not found\. "
                                                        r"Looked for: GL_Quick_VS/GL_Quick/gl_quick\.exe\); Save and "
                                                        r"Compile compile the folder's conjectures with it\. Build it "
                                                        r"first \(README, Rebuilding the native executable\); "
                                                        r"nothing was saved$"):
                server.assert_native_compiler(use, "nothing was saved")

    def test_save_writes_nothing_and_compile_checks_nothing(self):
        before, text = self.files(), self.state["mpls"]["preorder"]
        with patch.object(run_modes, "_find_gl_quick_exe", side_effect=self.MISSING):
            with self.assertRaisesRegex(AssertionError, "native compiler is missing.*nothing was saved"):
                server.save_folder(str(self.folder), {"preorder": text + "\n"}, [], None, {"preorder": text},
                                   self.state["interfaces"])
            self.assertEqual(self.files(), before)
            # A new conjectures file in a folder without one asks for the compiler too.
            (self.folder / "rows.conjectures").unlink()
            with self.assertRaisesRegex(AssertionError, "native compiler is missing.*nothing was saved"):
                server.save_folder(str(self.folder), {"more.conjectures": ROWS}, [], None, {"more.conjectures": None},
                                   self.state["interfaces"])
            self.assertFalse((self.folder / "more.conjectures").exists())
            (self.folder / "rows.conjectures").write_text(ROWS, encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "native compiler is missing.*the folder was not compiled"):
                server.dispatch("POST", "/api/folder/check", {},
                                {"mpls": self.state["mpls"], "conjectures": self.state["conjectures"],
                                 "interfaces": self.state["interfaces"], "native": True, "path": str(self.folder)})

    def test_a_folder_without_conjectures_needs_no_compiler(self):
        text = self.state["mpls"]["preorder"]
        with patch.object(run_modes, "_find_gl_quick_exe", side_effect=self.MISSING):
            # Deleting the folder's last conjectures file needs no compiler either.
            after = server.save_folder(str(self.folder), {"preorder": text + "\n"}, ["rows.conjectures"], None,
                                       {"preorder": text, "rows.conjectures": self.state["conjectures"]["rows"]},
                                       self.state["interfaces"])
            self.assertEqual((after["mpls"]["preorder"], after["conjectures"]), (text + "\n", {}))
            checked = server.dispatch("POST", "/api/folder/check", {},
                                      {"mpls": after["mpls"], "conjectures": {}, "interfaces": after["interfaces"],
                                       "native": True, "path": str(self.folder)})
            self.assertEqual(checked["problems"], [])


class DefinitionsFolderTest(unittest.TestCase):
    """The pipeline reads a batch's definitions in the MPL folder its config names (`definitions_dir`)."""

    def test_python_readers_follow_the_config(self):
        tmp = ROOT / ".debug" / f"test_defs_dir_{uuid.uuid4().hex[:8]}"
        (tmp / "mpls").mkdir(parents=True)
        try:
            shutil.copy(model.DEFINITIONS_DIR / "fXY.mpl", tmp / "mpls")
            (tmp / "mpls" / "fXY.mpl").write_text((model.DEFINITIONS_DIR / "fXY.mpl").read_text(encoding="utf-8")
                                                  .replace("(in[x,X])", "(in[x,Y])", 1), encoding="utf-8")
            config = json.loads((ROOT / "files" / "runs" / "main" / "configs" / "ConfigPeano.json").read_text(encoding="utf-8"))
            self.assertEqual(config["definitions_dir"], "files/definitions")
            config["definitions_dir"] = str(tmp / "mpls")
            (tmp / "ConfigPeano.json").write_text(json.dumps(config), encoding="utf-8")
            here = configuration_reader.configuration_reader(ROOT / "files" / "runs" / "main" / "configs" / "ConfigPeano.json")
            there = configuration_reader.configuration_reader(tmp / "ConfigPeano.json")
            self.assertEqual(there.definitions_dir, tmp / "mpls")
            self.assertNotEqual(here.data["fXY"].full_mpl, there.data["fXY"].full_mpl)
            self.assertIn("(in[x,Y])", there.data["fXY"].full_mpl)
            shortcut_config = {"anchor_name": "AnchorFTA", "definitions_dir": str(tmp / "mpls"),
                               "external_conjectures_file": str(tmp / "goals.txt")}
            (tmp / "ConfigFTA.json").write_text(json.dumps(shortcut_config), encoding="utf-8")
            (tmp / "ConfigVisu.json").write_text("{}\n", encoding="utf-8")
            (tmp / "goals.txt").write_text("(goal)\n", encoding="utf-8")
            # A batch's build record fingerprints the MPL folder its config names, not the project's.
            fingerprints = run_tree.input_fingerprints(tmp, "FTA")
            self.assertEqual(fingerprints["definitions"], run_tree._folder_digest(tmp / "mpls"))
            self.assertNotEqual(fingerprints["definitions"], run_tree._folder_digest(model.DEFINITIONS_DIR))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def check_native_assertion(self, mode, expected):
        environment = dict(os.environ, GL_TEST_INVALID_DEFINITIONS_FOLDER=mode,
                           GL_UNIT_TEST_ONLY="project_paths.definitions_folder_assertion_probe")
        result = subprocess.run([str(ROOT / "GL_Quick_VS/GL_Quick/gl_quick.exe"), "--unit-tests"], cwd=ROOT,
                                env=environment, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"Assertion failed", result.stdout + result.stderr)
        self.assertIn(expected, result.stdout + result.stderr)

    def test_native_output_folder_stays_inside_its_root(self):
        # gl::outputFolderFrom: an output folder is relative and stays inside the run's folder.
        for mode, expected in (("absolute", b"an output folder is relative to the run's folder"),
                               ("empty", b"an output folder is relative to the run's folder"),
                               ("parent", b"an output folder stays inside the run's folder")):
            environment = dict(os.environ, GL_TEST_INVALID_OUTPUT_FOLDER=mode,
                               GL_UNIT_TEST_ONLY="project_paths.output_folder_assertion_probe")
            result = subprocess.run([str(ROOT / "GL_Quick_VS/GL_Quick/gl_quick.exe"), "--unit-tests"], cwd=ROOT,
                                    env=environment, capture_output=True)
            with self.subTest(mode=mode):
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"Assertion failed", result.stdout + result.stderr)
                self.assertIn(expected, result.stdout + result.stderr)

    def test_native_folder_must_be_a_string_naming_a_folder(self):
        self.check_native_assertion("number", b"definitions_dir names a folder")
        self.check_native_assertion("missing", b"the batch config's MPL folder exists")


class MemorySummaryTest(unittest.TestCase):
    """The run's memory summary: every finished batch's final status, folded by main.py."""

    def setUp(self):
        self.status = ROOT / ".debug" / f"memory_status_test_{uuid.uuid4().hex}.json"
        self.summary = model.memory_run_summary_path(self.status)
        self.addCleanup(self.status.unlink, missing_ok=True)
        self.addCleanup(self.summary.unlink, missing_ok=True)

    def final(self, batch, deload, peak):
        self.status.write_text(json.dumps({"batch": batch, "final": True, "ssd_deload_started": deload,
                                           "ssd_peak_bytes": peak}), encoding="utf-8")

    def stored(self):
        return json.loads(self.summary.read_text(encoding="utf-8"))

    def test_summary_path_reset_and_fold(self):
        self.assertEqual(self.summary, self.status.with_name(self.status.stem + "_run.json"))
        model.reset_memory_summary(self.status)
        self.assertEqual(self.stored(), {"schema": 1, "deload_started": False, "ssd_peak_bytes": 0, "batches": []})
        self.final("Peano", False, 5)
        model.fold_memory_status(self.status, "Peano")
        self.final("Gauss", True, 3)
        model.fold_memory_status(self.status, "Gauss")
        self.assertEqual(self.stored(), {"schema": 1, "deload_started": True, "ssd_peak_bytes": 5,
                                         "batches": ["Peano", "Gauss"]})
        with self.assertRaisesRegex(AssertionError, "final memory status of batch FTA1"):
            model.fold_memory_status(self.status, "FTA1")   # the file holds Gauss's sample
        model.reset_memory_summary(self.status)             # a new run starts empty again
        self.assertEqual(self.stored()["batches"], [])

    def test_replace_moves_the_temporary_file_over_the_target(self):
        target = self.status.with_name(self.status.stem + "_replace.json")
        temporary = target.with_name(target.name + ".tmp")
        self.addCleanup(target.unlink, missing_ok=True)
        self.addCleanup(temporary.unlink, missing_ok=True)
        temporary.write_text("first", encoding="utf-8")
        model.replace_file_atomically(temporary, target)   # a new target
        temporary.write_text("second", encoding="utf-8")
        model.replace_file_atomically(temporary, target)   # an existing one
        self.assertEqual((target.read_text(encoding="utf-8"), temporary.exists()), ("second", False))
        with self.assertRaisesRegex(AssertionError, "not positive"):
            model.replace_file_atomically(temporary, target, deadline_seconds=0)

    @unittest.skipUnless(os.name == "nt", "only Windows refuses to replace an open file")
    def test_replace_waits_out_a_reader_and_stops_on_a_lasting_one(self):
        target = self.status.with_name(self.status.stem + "_replace.json")
        temporary = target.with_name(target.name + ".tmp")
        self.addCleanup(target.unlink, missing_ok=True)
        self.addCleanup(temporary.unlink, missing_ok=True)
        target.write_text("old", encoding="utf-8")
        temporary.write_text("new", encoding="utf-8")
        reader = target.open("rb")   # the run page's server, reading
        closer = threading.Timer(0.3, reader.close)
        started = time.monotonic()
        closer.start()
        model.replace_file_atomically(temporary, target)
        closer.join()
        self.assertGreaterEqual(time.monotonic() - started, 0.25, "the move waited for the reader")
        self.assertEqual(target.read_text(encoding="utf-8"), "new")
        temporary.write_text("newer", encoding="utf-8")
        with target.open("rb"):
            with self.assertRaisesRegex(AssertionError, "could not be replaced"):
                model.replace_file_atomically(temporary, target, deadline_seconds=0.2)
        self.assertEqual(target.read_text(encoding="utf-8"), "new")

    @unittest.skipUnless(os.name == "nt", "only Windows refuses to replace an open file")
    def test_written_text_waits_out_a_reader_of_its_target(self):
        # Windows refuses to replace a file another process holds open, if only for a moment: the run page's
        # Save (`write_text_if_changed`) and the MPL editor's Save (`_write_mpl`) wait that moment out.
        for name, write in (("run", lambda path, text: model.write_text_if_changed(path, text)),
                            ("mpl", lambda path, text: server._write_mpl(path, text, "\n"))):
            target = self.status.with_name(self.status.stem + f"_written_{name}.txt")
            self.addCleanup(target.unlink, missing_ok=True)
            target.write_text("old", encoding="utf-8")
            reader = target.open("rb")
            closer = threading.Timer(0.3, reader.close)
            started = time.monotonic()
            closer.start()
            write(target, "new")
            closer.join()
            self.assertGreaterEqual(time.monotonic() - started, 0.25, f"the {name} write waited for the reader")
            self.assertEqual(target.read_text(encoding="utf-8"), "new")
            self.assertFalse(target.with_name(target.name + ".tmp").exists())

    def test_read_replaced_file_reads_the_whole_text(self):
        target = self.status.with_name(self.status.stem + "_read.json")
        self.addCleanup(target.unlink, missing_ok=True)
        target.write_text("whole", encoding="utf-8")
        self.assertEqual(model.read_replaced_file(target), "whole")
        with self.assertRaisesRegex(AssertionError, "not positive"):
            model.read_replaced_file(target, deadline_seconds=0)

    @unittest.skipUnless(os.name == "nt", "only Windows refuses to open a file being replaced")
    def test_read_replaced_file_waits_out_a_refusal_and_stops_on_a_lasting_one(self):
        target = self.status.with_name(self.status.stem + "_read.json")
        self.addCleanup(target.unlink, missing_ok=True)
        target.write_text("whole", encoding="utf-8")
        release = hold_without_sharing(target)
        with self.assertRaises(PermissionError):   # the failure the run page's server met
            target.read_text(encoding="utf-8")
        closer = threading.Timer(0.3, release)
        started = time.monotonic()
        closer.start()
        self.assertEqual(model.read_replaced_file(target), "whole")
        closer.join()
        self.assertGreaterEqual(time.monotonic() - started, 0.25, "the read waited for the refusal to end")
        release = hold_without_sharing(target)
        try:
            with self.assertRaisesRegex(AssertionError, "refused to readers"):
                model.read_replaced_file(target, deadline_seconds=0.2)
        finally:
            release()

    def test_store_checks_the_summary(self):
        model.store_memory_summary(self.status, {"schema": 1, "deload_started": True, "ssd_peak_bytes": 9,
                                                 "batches": ["Peano"]})
        self.assertEqual(self.stored()["ssd_peak_bytes"], 9)
        for wrong in ({"schema": 1}, {"schema": 2, "deload_started": True, "ssd_peak_bytes": 0, "batches": []},
                      {"schema": 1, "deload_started": 1, "ssd_peak_bytes": 0, "batches": []},
                      {"schema": 1, "deload_started": True, "ssd_peak_bytes": -1, "batches": []}):
            with self.assertRaisesRegex(AssertionError, "not a memory summary"):
                model.store_memory_summary(self.status, wrong)

    def test_run_gl_quick_folds_its_batch(self):
        model.reset_memory_summary(self.status)
        self.final("Peano", True, 7)
        with patch.dict(os.environ, {"GL_MEMORY_STATUS_PATH": str(self.status)}), \
                patch.object(run_modes, "_find_gl_quick_exe", return_value=Path("gl_quick.exe")), \
                patch.object(run_modes.subprocess, "run") as native:
            run_modes.run_gl_quick("Peano")
        native.assert_called_once()
        self.assertEqual(self.stored(), {"schema": 1, "deload_started": True, "ssd_peak_bytes": 7, "batches": ["Peano"]})

    def test_fitting_text_names_the_largest_whole_limit(self):
        self.assertEqual(machine.fitting_text(int(15.8 * GIB)), "at most 15 GiB fits")
        self.assertEqual(machine.fitting_text(16 * GIB), "at most 16 GiB fits")
        self.assertEqual(machine.fitting_text(GIB - 1), "not even 1 GiB fits")
        with self.assertRaises(AssertionError):
            machine.fitting_text(-1)


if __name__ == "__main__":
    unittest.main()
