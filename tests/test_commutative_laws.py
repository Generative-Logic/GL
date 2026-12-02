# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Declared commutative operators: their laws, the compile that supplies them and the end check."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import commutative_laws
from configurator import compiler, model

ROOT = Path(__file__).resolve().parent.parent
FTA_ARGS = ["N", "i0", "s", "+", "*", "i1", "i2", "id"]
FTA_PLUS = ("(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9,10,11](in3[9,10,11,4])(in3[10,9,11,4])))")
FTA_TIMES = ("(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
             "(>[9,10,11](in3[9,10,11,5])(in3[10,9,11,5])))")


def interfaces():
    return json.loads((ROOT / "files" / "definitions" / "interfaces.json").read_text(encoding="utf-8"))


class LawTests(unittest.TestCase):
    def test_anchor_arguments(self):
        self.assertEqual(commutative_laws.anchor_arguments("(AnchorFTA[N,i0,s,+,*,i1,i2,id])"), FTA_ARGS)
        for bad in ("(AnchorFTA)", "(AnchorFTA[N,,s])"):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                commutative_laws.anchor_arguments(bad)

    def test_laws_in_declaration_order(self):
        self.assertEqual(commutative_laws.commutative_laws("AnchorFTA", FTA_ARGS, ["+", "*"]), [FTA_PLUS, FTA_TIMES])
        self.assertEqual(commutative_laws.commutative_laws("AnchorFTA", FTA_ARGS, []), [])
        for operators in (["q"], ["+", "+"]):
            with self.subTest(operators=operators), self.assertRaises(AssertionError):
                commutative_laws.commutative_laws("AnchorFTA", FTA_ARGS, operators)

    def test_laws_of_config(self):
        anchor = SimpleNamespace(short_mpl_raw="(AnchorFTA[N,i0,s,+,*,i1,i2,id])")

        class Config(dict):
            pass

        declared = Config(AnchorFTA=anchor)
        declared.anchor_name = "AnchorFTA"
        declared.parameters = SimpleNamespace(commutative_operators=["*"])
        self.assertEqual(commutative_laws.laws_of_config(declared), [FTA_TIMES])
        none = Config()
        none.anchor_name = None
        none.parameters = SimpleNamespace(commutative_operators=[])
        self.assertEqual(commutative_laws.laws_of_config(none), [])

    def test_laws_proved_or_assert(self):
        with tempfile.TemporaryDirectory() as folder:
            theorems = Path(folder) / "theorems.txt"
            removed = Path(folder) / "compressed_out_theorems.txt"
            theorems.write_text("(>[1](AnchorFTA[1])(in[1,1]))\n" + FTA_PLUS + "\n", encoding="utf-8")
            removed.write_text("", encoding="utf-8")
            commutative_laws.assert_laws_proved("FTA", [FTA_PLUS], theorems, [removed])
            commutative_laws.assert_laws_proved("FTA", [FTA_PLUS], theorems, [])
            with self.assertRaises(AssertionError):
                commutative_laws.assert_laws_proved("FTA", [FTA_PLUS, FTA_TIMES], theorems, [removed])
            with self.assertRaises(AssertionError):
                commutative_laws.assert_laws_proved("FTA", [FTA_PLUS], Path(folder) / "missing.txt", [removed])
            with self.assertRaises(AssertionError):
                commutative_laws.assert_laws_proved("FTA", [FTA_PLUS], theorems, [Path(folder) / "missing.txt"])

    def test_law_removed_by_the_compressor_counts_as_proved(self):
        # The law may have been removed by the batch's compressor or by an earlier batch's (D-735).
        with tempfile.TemporaryDirectory() as folder:
            theorems = Path(folder) / "theorems.txt"
            removed = Path(folder) / "compressed_out_theorems.txt"
            earlier = Path(folder) / "earlier_compressed_out_theorems.txt"
            theorems.write_text(FTA_PLUS + "\n", encoding="utf-8")
            removed.write_text("(>[1](AnchorFTA[1])(in[1,1]))\n", encoding="utf-8")
            earlier.write_text(FTA_TIMES + "\n", encoding="utf-8")
            commutative_laws.assert_laws_proved("FTA", [FTA_PLUS, FTA_TIMES], theorems, [earlier, removed])
            with self.assertRaises(AssertionError):
                commutative_laws.assert_laws_proved("FTA", [FTA_PLUS, FTA_TIMES], theorems, [removed])


from tests.batch_uses import with_uses  # noqa: E402


class CompileTests(unittest.TestCase):
    def batch(self, **changes):
        batch = {"tag": "Peano", "anchor": "AnchorPeano",
                 "mpls": with_uses([{"name": "in3", "count": 1}, {"name": "AnchorPeano", "count": 0}]),
                 "conjecturer": {"commutative_operators": ["+"]}}
        batch.update(changes)
        return batch

    def test_batch_laws(self):
        law = ("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
               "(>[7,8,9](in3[7,8,9,4])(in3[8,7,9,4])))")
        self.assertEqual(compiler.batch_laws(self.batch(), interfaces()), [law])
        self.assertEqual(compiler.batch_laws(self.batch(conjecturer={}), interfaces()), [])

    @staticmethod
    def run_of(batch):
        """A run of the one batch `batch` (its config and the batch using it)."""
        return model.upgrade_run({"format": "gl-run-4", "description": "", "mpl_folder": "files/definitions",
                                  "compiled_configs": ".debug/test_laws", "batches": [batch]})

    def test_compile_supplies_the_laws(self):
        run = self.run_of(self.batch())
        configs, _, rows = compiler.compile_run(run, interfaces())
        self.assertEqual(configs["Peano"]["external_conjectures_file"], ".debug/test_laws/ConjecturesPeano.txt")
        self.assertEqual(rows["Peano"], "".join(law + "\n" for law in compiler.batch_laws(self.batch(), interfaces())))
        self.assertEqual(configs["Peano"]["parameters"]["commutative_operators"], ["+"])

    def test_cancellative_operators_are_distinct_anchor_arguments(self):
        compiler.check_cancellative_operators(self.batch(conjecturer={"cancellative_operators": ["+"]}), interfaces())
        compiler.check_cancellative_operators(self.batch(conjecturer={}), interfaces())
        for declared in (["q"], ["+", "+"]):
            with self.subTest(declared=declared), self.assertRaises(AssertionError):
                compiler.check_cancellative_operators(
                    self.batch(conjecturer={"cancellative_operators": declared}), interfaces())

    def test_operator_constants_are_pairs_of_anchor_arguments(self):
        good = {"operator_units": ["+=i0", "*=i1"], "operator_zeros": ["*=i0"]}
        compiler.check_operator_constants(self.batch(conjecturer=good), interfaces())
        compiler.check_operator_constants(self.batch(conjecturer={}), interfaces())
        for declared in ({"operator_units": ["+i0"]}, {"operator_units": ["q=i0"]}, {"operator_units": ["+=q"]},
                         {"operator_units": ["+=i0", "+=i1"]}, {"operator_zeros": ["=i0"]}):
            with self.subTest(declared=declared), self.assertRaises(AssertionError):
                compiler.check_operator_constants(self.batch(conjecturer=declared), interfaces())

    def test_compile_keeps_the_operator_constants(self):
        batch = self.batch(conjecturer={"operator_units": ["+=i0"], "operator_zeros": ["*=i0"]})
        run = self.run_of(batch)
        configs, _, _ = compiler.compile_run(run, interfaces())
        self.assertEqual(configs["Peano"]["parameters"]["operator_units"], ["+=i0"])
        self.assertEqual(configs["Peano"]["parameters"]["operator_zeros"], ["*=i0"])
        bad = self.run_of(self.batch(conjecturer={"operator_zeros": ["*=q"]}))
        with self.assertRaises(AssertionError):
            compiler.compile_run(bad, interfaces())

    def test_compile_keeps_the_cancellative_operators(self):
        batch = self.batch(conjecturer={"commutative_operators": ["+"], "cancellative_operators": ["+"]})
        run = self.run_of(batch)
        configs, _, _ = compiler.compile_run(run, interfaces())
        self.assertEqual(configs["Peano"]["parameters"]["cancellative_operators"], ["+"])
        bad = self.run_of(self.batch(conjecturer={"cancellative_operators": ["q"]}))
        with self.assertRaises(AssertionError):
            compiler.compile_run(bad, interfaces())

    def test_compile_rejects_bad_declarations(self):
        for batch in (self.batch(conjecturer={"commutative_operators": ["q"]}),
                      self.batch(mpls=[{"name": "in2", "count": 1}, {"name": "AnchorPeano", "count": 0}])):
            run = self.run_of(batch)
            with self.subTest(batch=batch), self.assertRaises(AssertionError):
                compiler.compile_run(run, interfaces())


if __name__ == "__main__":
    unittest.main()
