# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The external hardware check translates proved theorems and runs them through SymbiYosys and Icarus."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "python"))

import hardware_check  # noqa: E402
from hardware_check import UnsupportedTheorem  # noqa: E402
from proof_export.mpl import parse_mpl  # noqa: E402
from tests.hardware_folder import make_hardware_folder  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures" / "hardware"
THEOREMS = [line for line in (FIXTURES / "theorems.txt").read_text(encoding="utf-8").splitlines() if line]
ANCHOR = "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
SUITE = Path(os.environ.get("GL_OSS_CAD_SUITE", Path.home() / "tools" / "oss-cad-suite"))


def numbered(theorem: str) -> str:
    """Rename a theorem's variables to numbers in binding order, as theorems.txt writes them."""
    expression = parse_mpl(theorem)
    order: dict[str, str] = {}

    def visit(node) -> None:
        for name in getattr(node, "bound_variables", ()):
            order.setdefault(name, str(len(order) + 1))
        for child in (getattr(node, "premise", None), getattr(node, "conclusion", None), getattr(node, "inner", None)):
            if child is not None:
                visit(child)
        for part in getattr(node, "parts", ()):
            visit(part)
    visit(expression)
    return hardware_check.to_mpl(hardware_check.map_arguments(expression, lambda name: order.get(name, name)))


class TranslationTest(unittest.TestCase):
    """Theorems about the gates and the full adder become check modules over the design."""

    def setUp(self) -> None:
        self.design = hardware_check.load_design(FIXTURES / "fullAdder.hw.json", FIXTURES)

    def translate(self, theorem: str) -> hardware_check.Check:
        return hardware_check.CheckBuilder(FIXTURES, self.design, "hwd_check_t").translate(theorem)

    def test_a_design_with_an_array_is_refused_by_name(self) -> None:
        with self.assertRaisesRegex(AssertionError, "rippleCarry is an array of cells over words; the check of proved "
                                                    "theorems reads modules of bits, and the round trip is the test"):
            hardware_check.load_design(FIXTURES / "rippleCarry.hw.json", FIXTURES)

    def test_a_design_with_a_wiring_array_or_a_structure_of_arrays_is_refused_by_name(self) -> None:
        with self.assertRaisesRegex(AssertionError, "shiftLeft is a wiring array over words; the check of proved theorems "
                                                    "reads modules of bits"):
            hardware_check.load_design(FIXTURES / "bsStage.hw.json", REPO_ROOT / "files" / "definitions")
        description = Path(tempfile.mkdtemp(prefix="hardware_check_kinds_")) / "subtractor.hw.json"
        document = json.loads((FIXTURES / "subtractor.hw.json").read_text(encoding="utf-8"))
        document["modules"] = [module for module in document["modules"] if module["name"] == "subtractor"]
        description.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(AssertionError, "subtractor is a structure of arrays over words; the check of proved "
                                                    "theorems reads modules of bits"):
            hardware_check.load_design(description, REPO_ROOT / "files" / "definitions")

    def test_design_reads_ports_and_constant_slots(self) -> None:
        self.assertEqual(self.design["xorGate"].parameters, ("i0", "i1", "a", "b", "c"))
        self.assertEqual(self.design["fullAdder"].directions,
                         {"a": "input", "b": "input", "c": "input", "x": "output", "y": "output"})

    def test_gate_identity_becomes_instance_and_condition(self) -> None:
        check = self.translate(THEOREMS[0])
        self.assertEqual(check.inputs, ["v_a", "v_b"])
        self.assertIn("andGate inst_1 (.a(v_a), .b(v_b), .c(v_c));", check.text)
        self.assertIn("ok = (({31'd0, v_a} * {31'd0, v_b}) == {31'd0, v_c});", check.text)
        self.assertIn("always_comb assert (ok);", check.text)

    def test_half_adder_defines_intermediate_naturals(self) -> None:
        check = self.translate(THEOREMS[2])
        self.assertIn("n_e = 32'd2 * {31'd0, v_d};", check.text)
        self.assertIn("n_f = {31'd0, v_c} + n_e;", check.text)
        self.assertIn("ok = (({31'd0, v_a} + {31'd0, v_b}) == n_f);", check.text)

    def test_helper_predicate_unfolds_with_its_witnesses(self) -> None:
        check = self.translate(THEOREMS[5])
        self.assertEqual(check.inputs, ["v_a", "v_b", "v_c"])
        self.assertIn("fullAdder inst_1 (.a(v_a), .b(v_b), .c(v_c), .x(v_x), .y(v_y));", check.text)
        self.assertIn("n_u2_t = {31'd0, v_y} * 32'd2;", check.text)
        self.assertIn("ok = (({31'd0, v_x} + n_u2_t) == n_u1_l);", check.text)

    def test_every_ladder_row_translates_also_with_numbered_variables(self) -> None:
        for theorem in THEOREMS:
            named, numbers = self.translate(theorem), self.translate(numbered(theorem))
            self.assertEqual(len(named.inputs), len(numbers.inputs), theorem)
            self.assertEqual(re.sub(r"[vn]_\w+", "x", named.text.split("\n", 2)[2]),
                             re.sub(r"[vn]_\w+", "x", numbers.text.split("\n", 2)[2]), theorem)

    def test_swapped_constant_is_unsupported(self) -> None:
        theorem = ANCHOR + "(>[a,b,c](andGate[i1,i0,a,b,c])(in3[a,b,c,*])))"
        with self.assertRaisesRegex(UnsupportedTheorem, "slot i0 of andGate needs the anchor's 0"):
            self.translate(theorem)

    def test_undetermined_witness_is_unsupported(self) -> None:
        theorem = ANCHOR + "(>[a,b,c](andGate[i0,i1,a,b,c])!(>[z](in3[a,z,c,+])!(in3[z,z,z,+]))))"
        with self.assertRaisesRegex(UnsupportedTheorem, "no relation determines"):
            self.translate(theorem)

    def test_an_either_or_is_a_condition(self) -> None:
        either = ANCHOR + "(>[a,b,c](andGate[i0,i1,a,b,c])!(&!(=[c,i0])!(=[c,i1]))))"
        self.assertIn("ok = !((!((({31'd0, v_c}) == 32'd0))) && (!((({31'd0, v_c}) == 32'd1))));",
                      self.translate(either).text)
        premise = ANCHOR + "(>[a,b,c](andGate[i0,i1,a,b,c])(>[]!(&!(=[c,i0])!(=[c,i1]))(in3[a,b,c,*]))))"
        self.assertIn("!(!((!((({31'd0, v_c}) == 32'd0))) && (!((({31'd0, v_c}) == 32'd1)))))",
                      self.translate(premise).text)

    def test_an_either_or_with_a_rule_or_an_existence_is_unsupported(self) -> None:
        for negated in ("!(&(=[c,i0])(>[z](in3[c,c,z,+])(=[z,c])))", "!(&(=[c,i0])!(>[z](in3[c,c,z,+])!(=[z,c])))"):
            theorem = ANCHOR + f"(>[a,b,c](andGate[i0,i1,a,b,c]){negated}))"
            with self.assertRaisesRegex(UnsupportedTheorem, "variables of its own"):
                self.translate(theorem)

    def test_propositional_statements(self) -> None:
        for text, wanted in (("(=[a,b])", True), ("!(&!(=[a,b])!(=[a,c]))", True), ("(&(=[a,b])!(=[a,c]))", True),
                             ("(>[](=[a,b])(=[a,c]))", False), ("!(&(=[a,b])!(>[z](=[a,z])!(=[z,b])))", False)):
            self.assertEqual(hardware_check.propositional(parse_mpl(text)), wanted, text)

    def test_a_theorem_not_checked_is_counted_and_decides_nothing(self) -> None:
        def report(*entries: dict, caught: str = "hwd_check_1") -> dict:
            return {"top": "fullAdder", "theorems": list(entries), "equivalence": {"status": "pass"},
                    "round_trip": {"passed": True, "lines": []},
                    "mutants": [{"mutant": "row 0", "caught_by": caught, "reverse_caught": True}]}

        def checked(formal: str, module: str = "fullAdder") -> dict:
            return {"theorem": f"(>[1]({module}[1])(=[1,1]))", "check": "hwd_check_1", "symbiyosys": {"status": formal},
                    "icarus": {"status": "pass", "detail": "4 rows"}}
        unread = {"theorem": "(>[1](fullAdder[1])(=[1,1]))", "status": "unsupported",
                  "reason": "12 is not determined where it is used"}
        lines, passed = hardware_check.summary(report(checked("pass"), unread))
        self.assertTrue(passed)
        self.assertIn("not checked: 12 is not determined where it is used", lines)
        self.assertIn("theorems checked: 1 of 2, 1 of them about fullAdder", lines)
        self.assertFalse(hardware_check.summary(report(checked("fail"), unread))[1])
        self.assertFalse(hardware_check.summary(report(unread))[1], "a design none of whose theorems was checked passed")
        # Theorems about its gates alone say nothing about the design's wires, whatever they catch.
        lines, passed = hardware_check.summary(report(checked("pass", "xorGate"), unread))
        self.assertIn("theorems checked: 1 of 2, 0 of them about fullAdder", lines)
        self.assertFalse(passed)
        self.assertFalse(hardware_check.summary(report(checked("pass"), unread, caught=""))[1])

    def test_natural_at_a_hardware_input_is_unsupported(self) -> None:
        theorem = ANCHOR + "(>[a,b,c](in3[i1,i1,a,+])(>[d](andGate[i0,i1,a,b,d])(=[d,d]))))"
        with self.assertRaisesRegex(UnsupportedTheorem, "at a hardware input"):
            self.translate(theorem)

    def test_only_theorems_applying_the_design_are_translated(self) -> None:
        unrelated = ANCHOR + "(>[a,b,c](in3[a,b,c,+])(in3[b,a,c,+])))"
        results = hardware_check.translate([unrelated, THEOREMS[0]], FIXTURES, self.design)
        self.assertEqual([check.name for _, check, _ in results], ["hwd_check_1"])

    def test_existence_chain_of_the_full_adder(self) -> None:
        _, body = hardware_check.read_definition(FIXTURES, "fullAdder")
        witnesses, conjuncts = hardware_check.existence_chain(body)
        self.assertEqual(witnesses, ["t", "u", "v"])
        self.assertEqual(len(conjuncts), 4)
        self.assertIsNone(hardware_check.existence_chain(parse_mpl("(in3[a,b,c,+])")))

    def test_membership_names_only_the_anchors_naturals(self) -> None:
        builder = hardware_check.CheckBuilder(FIXTURES, self.design, "hwd_check_t")
        slots = ["N", "i0", "s", "+", "*", "i1", "i2", "id"]
        builder.values.update(zip(slots, hardware_check.anchor_roles(FIXTURES, "AnchorFTA")))
        self.assertTrue(builder.membership(parse_mpl("(in[c,N])")))
        self.assertFalse(builder.membership(parse_mpl("(in[c,id])")))
        self.assertFalse(builder.membership(parse_mpl("(in3[a,b,c,+])")))

    def test_typing_row_holds_by_construction(self) -> None:
        theorem = ANCHOR + "(>[a,b,c](xorGate[i0,i1,a,b,c])(in[c,N])))"
        for form in (theorem, numbered(theorem)):
            check = self.translate(form)
            self.assertEqual(len(check.inputs), 2, form)
            self.assertIn("ok = 1'b1;", check.text)
        self.assertIn("xorGate inst_1 (.a(v_a), .b(v_b), .c(v_c));", self.translate(theorem).text)

    def test_typing_premise_adds_no_condition(self) -> None:
        theorem = ANCHOR + "(>[a,b,c](andGate[i0,i1,a,b,c])(>[d](in[c,N])(>[e](in3[a,b,e,*])(=[e,c])))))"
        check = self.translate(theorem)
        self.assertIn("ok = ((n_e) == {31'd0, v_c});", check.text)
        self.assertNotIn("in[", check.text.split("\n", 2)[2])

    def test_membership_of_an_undetermined_value_is_unsupported(self) -> None:
        theorem = ANCHOR + "(>[a,b,c](andGate[i0,i1,a,b,c])(>[z](in[z,N])(in[z,N]))))"
        with self.assertRaisesRegex(UnsupportedTheorem, "z is not determined where it is used"):
            self.translate(theorem)

    def test_mutants_flip_every_truth_table_output(self) -> None:
        mutants = hardware_check.truth_table_mutants((FIXTURES / "fullAdder.sv").read_text(encoding="utf-8"))
        self.assertEqual(len(mutants), 12)
        self.assertEqual(mutants[0][0], "xorGate row 00: c = 1")
        self.assertIn("2'b00: c = 1'b1;", mutants[0][1])


def gate(kind: str, a: int, b: int, y: int) -> dict:
    """One two-input gate of a Yosys JSON netlist."""
    return {"type": kind, "port_directions": {"A": "input", "B": "input", "Y": "output"},
            "connections": {"A": [a], "B": [b], "Y": [y]}}


class DrawingOrderTest(unittest.TestCase):
    """The cells in the order that lists every word's bits upwards in netlistsvg's splits, without the tools."""

    # The words A (bits 2..5) and B (6..9) of a four-cell array; the gates in ABC's order, which read the bits 2, 1, 3,
    # 0; carry is an inner net of one bit.
    NETLIST = {"modules": {"rippleCarry": {
        "ports": {"A": {"direction": "input", "bits": [2, 3, 4, 5]}, "B": {"direction": "input", "bits": [6, 7, 8, 9]},
                  "c": {"direction": "input", "bits": [10]}, "S": {"direction": "output", "bits": [11, 12, 13, 14]}},
        "cells": {"g_carry": gate("$_AND_", 10, 15, 16), "g2": gate("$_XOR_", 4, 8, 13), "g1": gate("$_XOR_", 3, 7, 12),
                  "g3": gate("$_XOR_", 5, 9, 14), "g0": gate("$_XOR_", 2, 6, 11)},
        "netnames": {}}}}

    def test_cells_read_the_bits_of_a_word_in_index_order(self) -> None:
        ordered = hardware_check.drawing_order(self.NETLIST)
        self.assertEqual(list(ordered["modules"]["rippleCarry"]["cells"]), ["g0", "g1", "g2", "g3", "g_carry"])
        self.assertEqual(ordered["modules"]["rippleCarry"]["cells"]["g2"], self.NETLIST["modules"]["rippleCarry"]["cells"]["g2"])
        self.assertEqual(list(self.NETLIST["modules"]["rippleCarry"]["cells"])[0], "g_carry", "the netlist given is kept")

    def test_a_cell_is_placed_by_the_bits_it_reads_not_by_the_bits_it_drives(self) -> None:
        netlist = {"modules": {"top": {"ports": {"W": {"direction": "output", "bits": [2, 3]},
                                                 "a": {"direction": "input", "bits": [4]}},
                                       "cells": {"high": gate("$_AND_", 4, 4, 3), "low": gate("$_AND_", 4, 4, 2)},
                                       "netnames": {}}}}
        self.assertEqual(list(hardware_check.drawing_order(netlist)["modules"]["top"]["cells"]), ["high", "low"],
                         "a cell that reads no bit of a word keeps its place")


class ExternalToolsTest(unittest.TestCase):
    """SymbiYosys, Icarus Verilog and netlistsvg check the fixture design (needs the OSS CAD Suite)."""

    def setUp(self) -> None:
        self.assertTrue((SUITE / "bin").is_dir(), f"no OSS CAD Suite at {SUITE} (set GL_OSS_CAD_SUITE)")
        self.work = Path(tempfile.mkdtemp(prefix="hardware_check_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.work)

    def test_full_check_passes_on_the_correct_design(self) -> None:
        folder = make_hardware_folder(self.work / "mpls")
        report = hardware_check.check_design(FIXTURES / "fullAdder.sv", FIXTURES / "fullAdder.hw.json", folder,
                                             THEOREMS, self.work / "out", SUITE)
        lines, passed = hardware_check.summary(report)
        self.assertTrue(passed, "\n".join(lines))
        self.assertEqual(len(report["theorems"]), 6)
        self.assertTrue(report["round_trip"]["passed"], report["round_trip"]["lines"])
        self.assertEqual(sum(1 for mutant in report["mutants"] if mutant["reverse_caught"]), 12)
        self.assertIn("reverse compilation: every module comes back as itself", lines)
        self.assertTrue((self.work / "out" / "structure.svg").is_file())
        self.assertTrue((self.work / "out" / "gates.svg").is_file())

    def test_the_structure_drawing_keeps_an_eight_row_table_as_logic(self) -> None:
        shutil.copyfile(FIXTURES / "muxWord.sv", self.work / "muxWord.sv")
        views = hardware_check.synthesize(self.work / "muxWord.sv", "muxWord", self.work, SUITE, {"n": 1})
        structure = json.loads(Path(views["structure_json"]).read_text(encoding="utf-8"))
        kinds = {cell["type"] for cell in structure["modules"]["muxGate"]["cells"].values()}
        self.assertFalse({kind for kind in kinds if kind.startswith("$mem")}, kinds)
        self.assertEqual(hardware_check.YOSYS_PROCESSES, "proc -norom")

    def test_the_formal_jobs_prove_an_eight_row_table(self) -> None:
        """An eight-row table stays logic in the jobs: as a memory its rows were unknown to the induction step."""
        design = self.work / "muxWord.sv"
        shutil.copyfile(FIXTURES / "muxWord.sv", design)
        holds = self.work / "holds.sv"
        holds.write_text("module holds (input logic q, input logic a, input logic b);\n    logic c;\n"
                         "    muxGate gate (.q(q), .a(a), .b(b), .c(c));\n"
                         "    always_comb assert (c == (q ? b : a));\nendmodule\n", encoding="utf-8")
        proof = hardware_check.symbiyosys([design, holds], "holds", [], self.work, SUITE, "holds")
        self.assertEqual(proof.status, "pass", proof.detail)
        gates = hardware_check.synthesize(design, "muxGate", self.work, SUITE)["gates_verilog"]
        same = hardware_check.equivalence(design, Path(gates), "muxGate", self.work, SUITE)
        self.assertEqual(same.status, "pass", same.detail)

    def test_a_broken_gate_fails_its_theorem(self) -> None:
        source = (FIXTURES / "fullAdder.sv").read_text(encoding="utf-8")
        broken = self.work / "fullAdder.sv"
        broken.write_text(source.replace("2'b11: c = 1'b1;\n        endcase\nendmodule\n\n// orGate",
                                         "2'b11: c = 1'b0;\n        endcase\nendmodule\n\n// orGate"),
                          encoding="utf-8")
        self.assertNotEqual(broken.read_text(encoding="utf-8"), source)
        design = hardware_check.load_design(FIXTURES / "fullAdder.hw.json", FIXTURES)
        check = hardware_check.CheckBuilder(FIXTURES, design, "hwd_check_1").translate(THEOREMS[0])
        (self.work / "hwd_check_1.sv").write_text(check.text, encoding="utf-8")
        formal = hardware_check.symbiyosys([broken, self.work / "hwd_check_1.sv"], "hwd_check_1", [], self.work,
                                           SUITE, "hwd_check_1")
        simulation = hardware_check.icarus(broken, check, self.work, SUITE)
        self.assertEqual((formal.status, simulation.status), ("fail", "fail"))
        self.assertEqual(simulation.detail, "4 rows, 1 failing")


if __name__ == "__main__":
    unittest.main()
