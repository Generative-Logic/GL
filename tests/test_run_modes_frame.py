# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Direct orchestration regression tests for the accelerated frame."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "python"))

import run_modes


class FrameTest(unittest.TestCase):
    def test_a_batch_runs_its_stages_in_order_without_a_fixed_wait(self):
        calls: list[str] = []
        config = SimpleNamespace(parameters=SimpleNamespace(simple_facts_parameters=[], commutative_operators=[],
                                                            equivalence_round=False),
                                 raw_proof_graph_folder="raw_proof_graph", theorems_folder=None,
                                 generate_conjectures=True, external_conjectures_file="")

        def reject_sleep(_seconds: float) -> None:
            raise AssertionError("_run_batch must not insert a fixed filesystem wait")

        def native(_tag):
            calls.append("native")
            (Path(root) / "GL_binaries" / "GL_binary_Peano.json").write_text("{}\n", encoding="utf-8")

        with tempfile.TemporaryDirectory() as root, \
                patch.dict(os.environ, {"GL_OUTPUT_DIR": root}), \
                patch.object(run_modes, "configuration_reader", return_value=config), \
                patch.object(run_modes, "_find_gl_quick_exe", return_value=run_modes.PROJECT_ROOT / "fake_gl_quick"), \
                patch.object(run_modes.subprocess, "run", side_effect=lambda *_a, **_k: calls.append("conjecturer")), \
                patch.object(run_modes, "_seed_per_batch_binary", side_effect=lambda _tag: calls.append("seed")), \
                patch.object(run_modes, "run_gl_quick", side_effect=native), \
                patch.object(run_modes, "_merge_into_shared", side_effect=lambda _tag: calls.append("merge")), \
                patch.object(run_modes, "_keep_batch_lists", side_effect=lambda _tag, _folder: calls.append("keep")), \
                patch.object(run_modes.compilation_state, "migrate_batch",
                             side_effect=lambda *_a, **_k: calls.append("migration") or {"retired": 0, "rewritten_files": 0}), \
                patch.object(time, "sleep", side_effect=reject_sleep), \
                contextlib.redirect_stdout(io.StringIO()):
            (Path(root) / "GL_binaries").mkdir()
            run_modes._run_batch("Peano", [], add_cross_anchor=False)
        self.assertEqual(calls, ["conjecturer", "seed", "native", "keep", "migration", "merge"])


def _existence(signature: str, elements: list, implications: list) -> dict:
    """@brief A registry entry of an existence, as the native export writes one."""
    return {"arity": signature.count(",") + 1, "category": "existence", "elements": elements,
            "implications": implications, "integration_implications": [], "signature": signature}


def _implication(signature: str, elements: list) -> dict:
    """@brief A registry entry of an implication, as the native export writes one."""
    return {"arity": signature.count(",") + 1, "category": "implication", "elements": elements,
            "integration_implications": [], "signature": signature}


# The shared registry after HWD2's migration: the migration renamed the
# numbered second part of adderEq to incEq and left its list empty.
_ADDER_ELEMENTS = ["(in3[u_3,u_4,1,u_1])", "(incEq[u_1,u_2,1,u_5,u_6,u_7,u_8])"]
_SHARED = {
    "adderEq": _existence("(adderEq[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])", _ADDER_ELEMENTS, []),
    "incEq": _existence("(incEq[u_1,u_2,u_3,u_4,u_5,u_6,u_7])",
                        ["(in3[u_3,u_4,1,u_1])", "(mac[u_1,u_2,u_5,u_6,u_7,1])"],
                        ["(implication7077[u_3,u_4,u_1,u_2,u_5,u_6,u_7])",
                         "(implication7078[u_1,u_2,u_5,u_6,u_7,u_3,u_4])"]),
    "implication7077": _implication("(implication7077[u_1,u_2,u_3,u_4,u_5,u_6,u_7])",
                                    ["(in3[u_1,u_2,1,u_3])", "!(mac[u_3,u_4,u_5,u_6,u_7,1])"]),
    "implication7078": _implication("(implication7078[u_1,u_2,u_3,u_4,u_5,u_6,u_7])",
                                    ["(mac[u_1,u_2,u_3,u_4,u_5,1])", "!(in3[u_6,u_7,1,u_1])"]),
    "existence12": _existence("(existence12[u_1,u_2,u_3])", ["(in[1,u_1])", "(and5[1,u_2,u_3])"], []),
}
_COMPLETED = ["(implication8437[u_3,u_4,u_1,u_2,u_5,u_6,u_7,u_8])",
              "(implication8438[u_1,u_2,u_5,u_6,u_7,u_8,u_3,u_4])"]


def _batch_registry() -> dict:
    """@brief HWD2's own registry: the shared entries, adderEq with the list its compile completed, and the two
    implication entities that compile minted for it."""
    batch = copy.deepcopy(_SHARED)
    batch["adderEq"]["implications"] = list(_COMPLETED)
    batch["implication8437"] = _implication("(implication8437[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
                                            ["(in3[u_1,u_2,1,u_3])", "!(incEq[u_3,u_4,1,u_5,u_6,u_7,u_8])"])
    batch["implication8438"] = _implication("(implication8438[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
                                            ["(incEq[u_1,u_2,1,u_3,u_4,u_5,u_6])", "!(in3[u_7,u_8,1,u_1])"])
    return batch


class MergeIntoSharedTest(unittest.TestCase):
    """The per-batch merge carries the existence-implication list a batch completed into the shared registry."""

    def _merge(self, shared: dict, batch: dict) -> dict:
        with tempfile.TemporaryDirectory() as root, \
                patch.dict(os.environ, {"GL_OUTPUT_DIR": root}), \
                contextlib.redirect_stdout(io.StringIO()):
            binaries = Path(root) / "GL_binaries"
            binaries.mkdir()
            (binaries / "GL_binary_shared.json").write_text(json.dumps(shared), encoding="utf-8")
            (binaries / "GL_binary_HWD2.json").write_text(json.dumps(batch), encoding="utf-8")
            run_modes._merge_into_shared("HWD2")
            return json.loads((binaries / "GL_binary_shared.json").read_text(encoding="utf-8"))

    def test_an_existence_without_a_shared_list_takes_the_list_the_batch_completed(self):
        merged = self._merge(_SHARED, _batch_registry())
        self.assertEqual(merged["adderEq"]["implications"], _COMPLETED)
        self.assertEqual(merged["adderEq"]["elements"], _ADDER_ELEMENTS)
        # The implication entities the list names are merged under the same names.
        self.assertEqual(merged["implication8437"], _batch_registry()["implication8437"])
        self.assertEqual(merged["implication8438"], _batch_registry()["implication8438"])
        # A list the shared registry already holds, and the empty list of an
        # existence with a numbered part, stay as they are.
        self.assertEqual(merged["incEq"], _SHARED["incEq"])
        self.assertEqual(merged["existence12"], _SHARED["existence12"])

    def test_a_shared_list_is_kept(self):
        shared = copy.deepcopy(_SHARED)
        shared["adderEq"]["implications"] = list(_COMPLETED)
        batch = _batch_registry()
        shared["implication8437"] = batch["implication8437"]
        shared["implication8438"] = batch["implication8438"]
        merged = self._merge(shared, batch)
        self.assertEqual(merged, shared)

    def test_a_list_of_another_statement_stops_the_merge(self):
        batch = _batch_registry()
        batch["adderEq"]["elements"] = ["(in3[u_3,u_4,1,u_1])", "(existence29[1,u_5,u_1,u_2,u_6,u_7,u_8])"]
        with self.assertRaises(AssertionError):
            self._merge(_SHARED, batch)

    def test_a_list_that_names_a_missing_implication_stops_the_merge(self):
        batch = _batch_registry()
        del batch["implication8438"]
        with self.assertRaises(AssertionError):
            self._merge(_SHARED, batch)


if __name__ == "__main__":
    unittest.main()
