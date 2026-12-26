# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The reverse compiler reads circuits, writes the expressions GL compiles, names them through GL and writes MPL."""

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

import reverse_compiler as rc  # noqa: E402
from configuration_reader import split_mpl_definition  # noqa: E402
from configurator import notation  # noqa: E402
from tests.hardware_folder import make_array_folder, make_hardware_folder  # noqa: E402

DEFINITIONS = REPO_ROOT / "files" / "definitions"
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "hardware"
CONFIG_DIR = REPO_ROOT / "files" / "runs" / "main" / "configs"
EXECUTABLE = REPO_ROOT / "GL_Quick_VS" / "GL_Quick" / "gl_quick.exe"
SUITE = Path(os.environ.get("GL_OSS_CAD_SUITE", Path.home() / "tools" / "oss-cad-suite"))


def body_of(name: str) -> str:
    """The body of an MPL of the definitions folder without whitespace."""
    text = (DEFINITIONS / f"{name}.mpl").read_text(encoding="utf-8")
    return re.sub(r"\s+", "", split_mpl_definition(text, name)[1])


def port(direction: str, bit) -> dict:
    return {"direction": direction, "bits": [bit]}


def cell(kind: str, **pins) -> dict:
    return {"hide_name": 1, "type": kind, "parameters": {}, "attributes": {},
            "connections": {pin: [bit] for pin, bit in pins.items()}}


def net(bit) -> dict:
    return {"hide_name": 0, "bits": [bit], "attributes": {}}


def gate_port_map() -> dict:
    return {"a": port("input", 2), "b": port("input", 3), "c": port("output", 4)}


# Gates as Yosys writes them after aigmap: AND and NOT cells only.
XOR = {"ports": gate_port_map(), "cells": {
    "n5": cell("$_NOT_", A=3, Y=5), "n6": cell("$_AND_", A=2, B=5, Y=6), "n7": cell("$_NOT_", A=2, Y=7),
    "n8": cell("$_AND_", A=7, B=3, Y=8), "n9": cell("$_NOT_", A=6, Y=9), "n10": cell("$_NOT_", A=8, Y=10),
    "n11": cell("$_AND_", A=9, B=10, Y=11), "n12": cell("$_NOT_", A=11, Y=4)},
    "netnames": {"a": net(2), "b": net(3), "c": net(4)}}
AND = {"ports": gate_port_map(), "cells": {"n5": cell("$_AND_", A=2, B=3, Y=4)},
       "netnames": {"a": net(2), "b": net(3), "c": net(4)}}
OR = {"ports": gate_port_map(), "cells": {
    "n5": cell("$_NOT_", A=2, Y=5), "n6": cell("$_NOT_", A=3, Y=6), "n7": cell("$_AND_", A=5, B=6, Y=7),
    "n8": cell("$_NOT_", A=7, Y=4)}, "netnames": {"a": net(2), "b": net(3), "c": net(4)}}
# The full adder as instances, in the alphabetical cell order Yosys writes.
FULL_ADDER = {"ports": {"a": port("input", 2), "b": port("input", 3), "c": port("input", 4),
                        "x": port("output", 5), "y": port("output", 6)},
              "cells": {"andGate_1": cell("andGate", a=2, b=3, c=8), "andGate_2": cell("andGate", a=7, b=4, c=9),
                        "orGate_1": cell("orGate", a=8, b=9, c=6), "xorGate_1": cell("xorGate", a=2, b=3, c=7),
                        "xorGate_2": cell("xorGate", a=7, b=4, c=5)},
              "netnames": {"a": net(2), "b": net(3), "c": net(4), "x": net(5), "y": net(6), "t": net(7),
                           "u": net(8), "v": net(9)}}
# The full adder's MPL body with the witnesses t and u bound in the other order: the order `chain_order` writes.
FULL_ADDER_U_FIRST = ("!(>[u](andGate[i0,i1,a,b,u])(>[t](xorGate[i0,i1,a,b,t])(>[v](andGate[i0,i1,t,c,v])"
                      "!(&(xorGate[i0,i1,t,c,x])(orGate[i0,i1,u,v,y])))))")


def write_circuit(folder: Path, modules: dict) -> Path:
    path = folder / "circuit.json"
    path.write_text(json.dumps({"creator": "test", "modules": modules}), encoding="utf-8")
    return path


class CircuitTest(unittest.TestCase):
    """Gate modules read as truth tables, instance modules as netlists, unsupported shapes as defined results."""

    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="gl_revc_"))
        self.modules = rc.load_circuit(write_circuit(self.folder, {
            "xorGate": XOR, "andGate": AND, "orGate": OR, "fullAdder": FULL_ADDER}))

    def test_gate_modules_evaluate_to_their_truth_tables(self) -> None:
        self.assertEqual(rc.module_kind(self.modules["xorGate"], self.modules), "table")
        self.assertEqual(rc.truth_table(self.modules["xorGate"]),
                         [((0, 0), (0,)), ((0, 1), (1,)), ((1, 0), (1,)), ((1, 1), (0,))])
        self.assertEqual([row[1][0] for row in rc.truth_table(self.modules["orGate"])], [0, 1, 1, 1])

    def test_truth_table_expression_is_the_gate_mpl_body(self) -> None:
        for name in ("xorGate", "andGate", "orGate"):
            module = self.modules[name]
            body = rc.table_body(module, rc.truth_table(module), rc.variable_names(module))
            self.assertEqual(body, body_of(name), name)

    def test_full_adder_is_offered_in_one_chain_order(self) -> None:
        module = self.modules["fullAdder"]
        self.assertEqual(rc.module_kind(module, self.modules), "netlist")
        net_ = rc.netlist(module, self.modules)
        self.assertEqual([a.callee for a in net_.binders], ["andGate", "andGate", "xorGate"])
        self.assertEqual(sorted(a.callee for a in net_.finals), ["orGate", "xorGate"])
        order = rc.chain_order(net_)
        self.assertEqual(sorted(order), [0, 1, 2])
        for position, index in enumerate(order):
            self.assertLessEqual(net_.depends[index], set(order[:position]))
        variables = rc.variable_names(module)
        witnesses = rc.witness_names(module, net_, variables)
        self.assertEqual([witnesses[net_.binders[i].witnesses[0]] for i in order], ["u", "t", "v"])
        texts = {id(a): rc.application_text(a, f"({a.callee}[i0,i1,a,b,c])", self.modules[a.callee],
                                            rc.variable_names(self.modules[a.callee]), variables, witnesses)
                 for a in net_.applications}
        self.assertEqual(rc.chain_body(order, net_, texts, witnesses), FULL_ADDER_U_FIRST)

    def test_instances_in_a_loop_have_no_chain_order(self) -> None:
        loop = {"ports": {"a": port("input", 2), "y": port("output", 6)},
                "cells": {"g1": cell("andGate", a=2, b=8, c=7), "g2": cell("andGate", a=7, b=2, c=8),
                          "g3": cell("xorGate", a=7, b=8, c=6)}}
        modules = rc.load_circuit(write_circuit(self.folder, {"xorGate": XOR, "andGate": AND, "loop": loop}))
        with self.assertRaisesRegex(rc.Unsupported, "loop"):
            rc.chain_order(rc.netlist(modules["loop"], modules))

    def test_yosys_circuit_of_the_emitted_full_adder_reads_back(self) -> None:
        modules = rc.load_circuit(REPO_ROOT / "tests" / "fixtures" / "reverse" / "fullAdder.circuit.json")
        self.assertEqual(rc.callees_first(modules, "fullAdder")[-1], "fullAdder")
        for name in ("xorGate", "andGate", "orGate"):
            module = modules[name]
            self.assertEqual(rc.module_kind(module, modules), "table")
            self.assertEqual(rc.table_body(module, rc.truth_table(module), rc.variable_names(module)), body_of(name))
        module = modules["fullAdder"]
        net_ = rc.netlist(module, modules)
        variables = rc.variable_names(module)
        witnesses = rc.witness_names(module, net_, variables)
        texts = {id(a): rc.application_text(a, f"({a.callee}[i0,i1,a,b,c])", modules[a.callee],
                                            rc.variable_names(modules[a.callee]), variables, witnesses)
                 for a in net_.applications}
        self.assertEqual(rc.chain_body(rc.chain_order(net_), net_, texts, witnesses), FULL_ADDER_U_FIRST)

    def test_a_masked_dont_care_bit_is_read_and_an_exposed_one_is_refused(self) -> None:
        masked = {"ports": gate_port_map(), "cells": {"n5": cell("$_MUX_", A=2, B="x", S="0", Y=5),
                                                      "n6": cell("$_AND_", A=5, B=3, Y=4)}}
        exposed = {"ports": gate_port_map(), "cells": {"n5": cell("$_MUX_", A=2, B="x", S=3, Y=4)}}
        modules = rc.load_circuit(write_circuit(self.folder, {"masked": masked, "exposed": exposed}))
        self.assertEqual([row[1][0] for row in rc.truth_table(modules["masked"])], [0, 0, 0, 1])
        with self.assertRaisesRegex(rc.Unsupported, "undefined"):
            rc.truth_table(modules["exposed"])

    def test_callees_come_first(self) -> None:
        self.assertEqual(rc.callees_first(self.modules, "fullAdder")[-1], "fullAdder")
        self.assertEqual(set(rc.callees_first(self.modules, "fullAdder")[:-1]), {"xorGate", "andGate", "orGate"})

    def test_unsupported_shapes_are_defined_results(self) -> None:
        wide = {"ports": {"a": {"direction": "input", "bits": [2, 3]}, "c": port("output", 4)}, "cells": {}}
        modules = rc.load_circuit(write_circuit(self.folder, {"wide": wide}))
        with self.assertRaisesRegex(rc.Unsupported, "2 bits"):
            rc.module_kind(modules["wide"], modules)
        mixed = dict(FULL_ADDER, cells=dict(FULL_ADDER["cells"], g=cell("$_NOT_", A=2, Y=10)))
        modules = rc.load_circuit(write_circuit(self.folder, {"xorGate": XOR, "andGate": AND, "orGate": OR,
                                                              "fullAdder": mixed}))
        with self.assertRaisesRegex(rc.Unsupported, "mixes"):
            rc.module_kind(modules["fullAdder"], modules)
        loop = {"ports": gate_port_map(), "cells": {"n5": cell("$_AND_", A=2, B=6, Y=5),
                                                    "n6": cell("$_AND_", A=5, B=3, Y=6),
                                                    "n7": cell("$_NOT_", A=6, Y=4)}}
        modules = rc.load_circuit(write_circuit(self.folder, {"loop": loop}))
        with self.assertRaisesRegex(rc.Unsupported, "loop"):
            rc.truth_table(modules["loop"])


# A binary as GL writes it: an inverter (or of two and rows) and a chain of two inverters.
ENTITIES = {
    "and90": {"category": "and", "signature": "(and90[u_1,u_2,u_3,u_4])", "arity": 4, "definedSet": "",
              "elements": ["(=[u_1,u_2])", "(=[u_3,u_4])"]},
    "or90": {"category": "or", "signature": "(or90[u_1,u_2,u_3,u_4])", "arity": 4, "definedSet": "",
             "elements": ["(and90[u_1,u_2,u_3,u_4])", "(and90[u_1,u_4,u_3,u_2])"]},
    "existence91": {"category": "existence", "signature": "(existence91[u_1,u_2,u_3,u_4])", "arity": 4,
                    "definedSet": "", "elements": ["(or90[u_3,u_1,1,u_2])", "(or90[1,u_1,u_4,u_2])"]},
}


class MplWriterTest(unittest.TestCase):
    """Binary entities become MPL: numbered parts expanded, named parts applied in the MPL's slot order."""

    def test_or_of_rows_becomes_a_truth_table(self) -> None:
        self.assertEqual(rc.entity_mpl(ENTITIES, "(or90[a,i0,c,i1])", {}),
                         "!(&!(&(=[a,i0])(=[c,i1]))!(&(=[a,i1])(=[c,i0])))")

    def test_existence_applies_a_named_part_in_its_slot_order(self) -> None:
        keep = {"or90": ("inv", [1, 3, 0, 2])}
        self.assertEqual(rc.entity_mpl(ENTITIES, "(existence91[i0,i1,a,y])", keep),
                         "!(>[t](inv[i0,i1,a,t])!(inv[i0,i1,t,y]))")

    def test_existence_expands_an_unnamed_part(self) -> None:
        text = rc.entity_mpl(ENTITIES, "(existence91[i0,i1,a,y])", {})
        self.assertTrue(text.startswith("!(>[t]!(&!(&(=[a,i0])(=[t,i1]))"), text)

    def test_automatic_notation_reads(self) -> None:
        slots = ["i0", "i1", "a", "b", "x", "y"]
        for outputs in (["x"], ["x", "y"]):
            reading = rc.automatic_notation("rcExistence41", ["a", "b"], outputs)
            self.assertEqual(notation.check_notation(reading, slots), [])
            self.assertIsNotNone(notation.reading(reading, slots, slots))

    def test_written_mpls_pass_the_editor_check_and_read_in_common_notation(self) -> None:
        out = Path(tempfile.mkdtemp(prefix="gl_revc_mpl_"))
        inverter = rc.CircuitModule("inv", [rc.Port("a", "input", 2), rc.Port("c", "output", 3)], [])
        twice = rc.CircuitModule("twice", [rc.Port("a", "input", 2), rc.Port("y", "output", 3)], [])
        recovered = [
            rc.Recovered(inverter, "table", {"a": "a", "c": "c"}, rows=[((0,), (1,)), ((1,), (0,))],
                         body="-", status="new", compact="(or90[a,i0,c,i1])"),
            rc.Recovered(twice, "netlist", {"a": "a", "y": "y"}, body="-", status="new",
                         compact="(existence91[i0,i1,a,y])")]
        report = rc.write_mpl(recovered, ENTITIES, DEFINITIONS, out, out / "circuit.json", "twice", "HWD1", None,
                              out / "binary.json")
        names = {entry["module"]: entry for entry in report["modules"]}
        self.assertEqual(names["inv"]["mpl"], "inv")
        self.assertEqual(names["twice"]["mpl"], "twice")
        self.assertTrue(names["twice"]["mpl_written"])
        self.assertEqual((out / "mpl" / "twice.mpl").read_text(encoding="utf-8"),
                         "(twice[i0,i1,a,y]) :=\n!(>[t](inv[i0,i1,a,t])!(inv[i0,i1,t,y]))\n")
        self.assertIsNotNone(names["twice"]["reading"])
        self.assertIn("inv", names["twice"]["reading"])
        self.assertTrue((out / "reverse_compilation.json").is_file())

    def test_round_trip_verdict(self) -> None:
        same = {"module": "xorGate", "status": "existing", "mpl_written": False, "mpl": "xorGate", "verified": True,
                "matches": ["xorGate"],
                "compact": "(xorGate[i0,i1,a,b,c])"}
        other = {"module": "fullAdder", "status": "new", "mpl_written": True, "mpl": "rcExistence41", "verified": False,
                 "matches": [],
                 "compact": "(existence41[i0,i1,a,b,c,x,y])"}
        self.assertTrue(rc.round_trip({"modules": [same]})[0])
        passed, lines = rc.round_trip({"modules": [same, other]})
        self.assertFalse(passed)
        self.assertIn("fullAdder: is NOT GL's fullAdder", lines[1])


class RoundTripTest(unittest.TestCase):
    """GL's own full adder comes back as itself; a flipped row or a rewired wire comes back as something else."""

    def trip(self, source: str) -> tuple:
        folder = Path(tempfile.mkdtemp(prefix="gl_revc_rt_"))
        (folder / "fullAdder.sv").write_text(source, encoding="utf-8")
        mpls = make_hardware_folder(folder / "mpls")
        trip = rc.round_trip_design(folder / "fullAdder.sv", "fullAdder", mpls, folder / "out", SUITE, EXECUTABLE)
        report = json.loads(Path(trip["report"]).read_text(encoding="utf-8"))
        return trip, {entry["module"]: entry for entry in report["modules"]}, folder / "out"

    def test_emitted_full_adder_round_trips(self) -> None:
        trip, modules, _out = self.trip((FIXTURES / "fullAdder.sv").read_text(encoding="utf-8"))
        self.assertTrue(trip["passed"], trip["lines"])
        self.assertEqual(len(trip["lines"]), 4)
        for name in ("xorGate", "andGate", "orGate", "fullAdder"):
            self.assertEqual((modules[name]["status"], modules[name]["mpl"]), ("existing", name))
        # Offered once, in another witness order than the MPL and with the OR applied by the name GL holds it under.
        self.assertEqual(modules["fullAdder"]["expression"],
                         FULL_ADDER_U_FIRST.replace("(orGate[i0,i1,u,v,y])", "(andGate[i1,i0,u,v,y])"))
        self.assertEqual(modules["orGate"]["compact"], "(andGate[i1,i0,a,b,c])")
        self.assertEqual(modules["orGate"]["matches"], ["orGate"])
        self.assertIsNotNone(modules["fullAdder"]["reading"])

    def test_rewired_full_adder_is_a_new_entity_with_its_own_mpl(self) -> None:
        source = (FIXTURES / "fullAdder.sv").read_text(encoding="utf-8")
        rewired = source.replace("andGate andGate_2 (.a(t), .b(c), .c(v));", "andGate andGate_2 (.a(a), .b(c), .c(v));")
        self.assertNotEqual(rewired, source)
        trip, modules, out = self.trip(rewired)
        self.assertFalse(trip["passed"])
        self.assertEqual(modules["andGate"]["mpl"], "andGate")
        self.assertEqual(modules["fullAdder"]["status"], "new")
        self.assertTrue(modules["fullAdder"]["mpl_written"])
        written = (out / "mpl" / f"{modules['fullAdder']['mpl']}.mpl").read_text(encoding="utf-8")
        self.assertIn("(andGate[i0,i1,a,c,", written)
        self.assertIsNotNone(modules["fullAdder"]["reading"])

    def test_flipped_row_turns_the_xor_into_the_or_and_the_adder_into_a_new_entity(self) -> None:
        source = (FIXTURES / "fullAdder.sv").read_text(encoding="utf-8")
        start = source.index("module xorGate")
        flipped = source[:start] + source[start:].replace("2'b11: c = 1'b0;", "2'b11: c = 1'b1;", 1)
        trip, modules, _out = self.trip(flipped)
        self.assertFalse(trip["passed"])
        self.assertEqual((modules["xorGate"]["status"], modules["xorGate"]["mpl"]), ("existing", "orGate"))
        self.assertEqual(modules["fullAdder"]["status"], "new")

    def test_command_line_round_trip_against_a_run_configuration(self) -> None:
        out = Path(tempfile.mkdtemp(prefix="gl_revc_cli_"))
        code = rc.main(["--sv", str(FIXTURES / "fullAdder.sv"), "--top", "fullAdder", "--tag", "HWD1",
                        "--config-dir", str(CONFIG_DIR), "--mpl-folder", str(DEFINITIONS), "--out", str(out),
                        "--executable", str(EXECUTABLE), "--suite", str(SUITE), "--verify"])
        self.assertEqual(code, 0)
        self.assertTrue((out / "binary").is_dir())


if __name__ == "__main__":
    unittest.main()


def word(direction: str, bits, offset: int = 0) -> dict:
    entry = {"direction": direction, "bits": list(bits)}
    if offset:
        entry["offset"] = offset
    return entry


def ripple(count: int) -> dict:
    """The ripple carry of `count` cells as Yosys writes the circuit of the emitted SystemVerilog.

    The carry word's elements 0..count are the nets 40..40+count: element 0 is the input bit C_0, the output
    word C holds the elements from 1 on (offset 1).
    """
    cells = {f"gen_fullAdder[{k}].fullAdder_1": cell("fullAdder", a=2 + k, b=20 + k, c=40 + k, x=60 + k, y=41 + k)
             for k in range(count)}
    return {"ports": {"A": word("input", range(2, 2 + count)), "B": word("input", range(20, 20 + count)),
                      "C_0": port("input", 40), "C": word("output", range(41, 41 + count), 1),
                      "S": word("output", range(60, 60 + count))}, "cells": cells}


def hidden(count: int) -> dict:
    """An adder of `count` cells whose carries stay inside, as Yosys writes its circuit: cin is net 40, cout the last carry."""
    cells = {f"gen[{k}].fa": cell("fullAdder", a=2 + k, b=20 + k, c=40 + k, x=60 + k, y=41 + k) for k in range(count)}
    return {"ports": {"A": word("input", range(2, 2 + count)), "B": word("input", range(20, 20 + count)),
                      "cin": port("input", 40), "S": word("output", range(60, 60 + count)),
                      "cout": port("output", 40 + count)}, "cells": cells}


FULL_ADDER_COMPACT = "(fullAdder[i0,i1,a,b,c,x,y])"
RIPPLE_COMPACT = "(rippleCarry[N,s,+,i0,i1,n,A,B,C,S])"
BIT_MODULES = {"xorGate": XOR, "andGate": AND, "orGate": OR, "fullAdder": FULL_ADDER}
EMITTED = (FIXTURES / "rippleCarry.sv").read_text(encoding="utf-8")
GATES_SV = EMITTED.split("// rippleCarry.mpl")[0]
HEAD = "module {name} #(\n    parameter int n = 0\n) (\n{ports}\n);\n"
ADDER_PORTS = ("    input  logic [n:0] A,\n    input  logic [n:0] B,\n    input  logic cin,\n"
               "    output logic [n:0] S,\n    output logic cout")
ADDER_LOOP = ("    for (genvar i = 0; i <= n; i++) begin : gen\n"
              "        fullAdder fa (.a(A[i]), .b(B[i]), .c(C[i]), .x(S[i]), .y(C[i + 1]));\n    end\n")
HIDDEN_ADDER = (HEAD.format(name="hiddenAdder", ports=ADDER_PORTS) + "    logic [n+1:0] C;\n    assign C[0] = cin;\n"
                "    assign cout = C[n+1];\n\n" + ADDER_LOOP + "endmodule\n")
MASK = (HEAD.format(name="mask", ports="    input  logic [n:0] A,\n    output logic [n:0] X")
        + "    for (genvar i = 0; i <= n; i = i + 1) begin : gen_andGate\n"
          "        andGate andGate_1 (.a(A[i]), .b(1'b1), .c(X[i]));\n    end\nendmodule\n")
NO_CARRY_IN = EMITTED.split("// rippleCarry.mpl")[1].split("\n", 1)[1].replace("module rippleCarry", "module noCarryIn") \
    .replace("    input  logic C_0,\n", "").replace("assign C_word[0] = C_0;", "assign C_word[0] = 1'b0;")


def read_source(folder: Path, text: str) -> dict:
    """The arrays of a SystemVerilog text, read with the suite's slang."""
    design = folder / "design.sv"
    design.write_text(text, encoding="utf-8")
    return rc.source_arrays(rc.source_tree(design, folder / "source", SUITE))


def name_node(text: str) -> dict:
    return {"kind": "IdentifierName", "identifier": text}


def number_node(text: str) -> dict:
    return {"kind": "IntegerLiteralExpression", "literal": text}


def plus_node(left: dict, right: dict) -> dict:
    return {"kind": "AddExpression", "left": left, "operatorToken": "+", "right": right}


def element_node(word_: str, index: dict) -> dict:
    return {"kind": "IdentifierSelectName", "identifier": word_, "selectors": [
        {"kind": "ElementSelect", "openBracket": "[", "selector": {"kind": "BitSelect", "expr": index}, "closeBracket": "]"}]}


class SourceNodeTest(unittest.TestCase):
    """The small readers of slang's syntax nodes: text, index, operand."""

    def test_source_text_joins_the_tokens(self) -> None:
        self.assertEqual(rc.source_text(plus_node(name_node("n"), number_node("1"))), "n+1")
        self.assertEqual(rc.source_text([name_node("a"), ",", element_node("C", name_node("i"))]), "a,C[i]")

    def test_source_index_reads_a_name_a_number_and_their_sum(self) -> None:
        self.assertEqual(rc.source_index(name_node("n"), "x"), ("n", 0))
        self.assertEqual(rc.source_index(number_node("0"), "x"), (None, 0))
        self.assertEqual(rc.source_index(plus_node(name_node("i"), number_node("1")), "x"), ("i", 1))
        self.assertEqual(rc.source_index(plus_node(number_node("1"), name_node("i")), "x"), ("i", 1))
        wrapped = {"kind": "SimplePropertyExpr", "expr": {"kind": "SimpleSequenceExpr", "expr": {
            "kind": "ParenthesizedExpression", "openParen": "(", "expression": name_node("i"), "closeParen": ")"}}}
        self.assertEqual(rc.source_index(wrapped, "x"), ("i", 0))
        with self.assertRaisesRegex(rc.Unsupported, r"m: the index i\+n is not a name, a number or a name plus a number"):
            rc.source_index(plus_node(name_node("i"), name_node("n")), "m")
        with self.assertRaisesRegex(rc.Unsupported, "the index 2i is not"):
            rc.source_index({"kind": "MultiplyExpression", "left": number_node("2"), "right": name_node("i")}, "m")

    def test_source_operand_reads_names_elements_slices_and_constants(self) -> None:
        self.assertEqual(rc.source_operand(name_node("cin"), "x"), ("name", "cin"))
        self.assertEqual(rc.source_operand(element_node("C", plus_node(name_node("i"), number_node("1"))), "x"),
                         ("element", "C", ("i", 1)))
        one = {"kind": "IntegerVectorExpression", "size": "1", "base": "'b", "value": "1"}
        self.assertEqual(rc.source_operand(one, "x"), ("const", "i1"))
        self.assertEqual(rc.source_operand(dict(one, value="0", base="'B"), "x"), ("const", "i0"))
        slice_ = {"kind": "IdentifierSelectName", "identifier": "W", "selectors": [{"kind": "ElementSelect", "selector": {
            "kind": "SimpleRangeSelect", "left": plus_node(name_node("n"), number_node("1")), "range": ":",
            "right": number_node("1")}}]}
        self.assertEqual(rc.source_operand(slice_, "x"), ("slice", "W", ("n", 1), (None, 1)))
        with self.assertRaisesRegex(rc.Unsupported, "m: 2'b1 is not a name, an element or a slice of a word"):
            rc.source_operand(dict(one, size="2"), "m")


class SourceArrayTest(unittest.TestCase):
    """A parametric module is read from its source as an array; its statement; Yosys's circuit against it."""

    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="gl_revc_source_"))
        self.modules = rc.load_circuit(write_circuit(self.folder, dict(BIT_MODULES, rippleCarry=ripple(4))))

    def read(self, text: str, name: str) -> rc.SourceArray:
        return read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)), text)[name]

    def test_source_tree_is_the_unelaborated_syntax(self) -> None:
        design = self.folder / "rippleCarry.sv"
        design.write_text(EMITTED, encoding="utf-8")
        tree = rc.source_tree(design, self.folder / "source", SUITE)
        names = [member["header"]["name"] for member in tree["syntaxTrees"][0]["root"]["members"]
                 if isinstance(member, dict) and member.get("kind") == "ModuleDeclaration"]
        self.assertEqual(names, ["xorGate", "andGate", "orGate", "fullAdder", "rippleCarry"])
        self.assertTrue((self.folder / "source" / "rippleCarry.cst.json").is_file())
        self.assertEqual(list(rc.source_arrays(tree)), ["rippleCarry"])

    def test_the_emitted_ripple_carry_is_read_from_its_loop(self) -> None:
        array = self.read(EMITTED, "rippleCarry")
        self.assertEqual((array.module, array.parameter, array.index, array.callee), ("rippleCarry", "n", "i", "fullAdder"))
        self.assertEqual(array.order, ["A", "B", "C_0", "C", "S"])
        self.assertEqual(array.bits, {"C_0": "input"})
        self.assertEqual({name: (w.direction, w.high, w.low) for name, w in array.words.items()},
                         {"A": ("input", 0, 0), "B": ("input", 0, 0), "C": ("output", 1, 1), "S": ("output", 0, 0),
                          "C_word": ("inner", 1, 0)})
        self.assertEqual(array.pins, {"a": ("word", "A", 0), "b": ("word", "B", 0), "c": ("word", "C_word", 0),
                                      "x": ("word", "S", 0), "y": ("word", "C_word", 1)})
        self.assertEqual((array.drives, array.slices, array.reads), ({"C_word": ("bit", "C_0")}, {"C": "C_word"}, []))

    def test_the_statement_of_the_ripple_carry_is_the_mpl(self) -> None:
        array = self.read(EMITTED, "rippleCarry")
        module = self.modules["rippleCarry"]
        variables = rc.variable_names(module)
        self.assertEqual(rc.array_top_name(module, variables), "n")
        self.assertEqual(rc.array_top_name(module, {"A": "n", "B": "top"}), "n1")
        net_ = rc.array_statement(array, variables, "n")
        self.assertEqual([(w.port, w.name, w.long, w.order, w.direction) for w in net_.words],
                         [("A", "A", False, 0, "input"), ("B", "B", False, 1, "input"), ("S", "S", False, 4, "output"),
                          ("C_word", "C", True, 3, "output")])
        self.assertEqual((net_.witness, net_.facts, net_.bits), (None, [], []))
        self.assertEqual(rc.array_parameters(net_, "n"), ["N", "s", "+", "i0", "i1", "n", "A", "B", "C", "S"])
        adder = self.modules["fullAdder"]
        self.assertEqual(rc.array_body(net_, FULL_ADDER_COMPACT, adder, rc.variable_names(adder), "n"),
                         body_of("rippleCarry"))

    def test_an_inner_word_is_the_witness_of_an_existence(self) -> None:
        array = self.read(GATES_SV + HIDDEN_ADDER, "hiddenAdder")
        modules = rc.load_circuit(write_circuit(self.folder, dict(BIT_MODULES, hiddenAdder=hidden(3))))
        variables = rc.variable_names(modules["hiddenAdder"])
        net_ = rc.array_statement(array, variables, "n")
        self.assertEqual(net_.witness, "C")
        self.assertEqual(net_.facts, [(("zero",), "cin", "C"), (("top", 1), "cout", "C")])
        self.assertEqual(net_.bits, [(2, "cin", "input"), (4, "cout", "output")])
        self.assertEqual(rc.array_parameters(net_, "n"), ["N", "s", "+", "i0", "i1", "n", "A", "B", "cin", "S", "cout"])
        adder = modules["fullAdder"]
        # The cells' part over all the words is the ripple carry's own body: GL names it rippleCarry.
        self.assertEqual(rc.array_body(net_, FULL_ADDER_COMPACT, adder, rc.variable_names(adder), "n", facts=False),
                         body_of("rippleCarry"))
        self.assertEqual(rc.witness_body(net_, RIPPLE_COMPACT, "n"),
                         "!(>[C](rippleCarry[N,s,+,i0,i1,n,A,B,C,S])!(&(in2[i0,cin,C])(>[m](in2[n,m,s])(in2[m,cout,C]))))")
        net_.facts = []
        with self.assertRaisesRegex(rc.Unsupported, "no assign connects the inner word C to a port"):
            rc.witness_body(net_, RIPPLE_COMPACT, "n")

    def test_a_constant_pin_and_a_constant_element_zero(self) -> None:
        array = self.read(GATES_SV + MASK, "mask")
        self.assertEqual(array.pins, {"a": ("word", "A", 0), "b": ("const", "i1"), "c": ("word", "X", 0)})
        net_ = rc.array_statement(array, {"A": "A", "X": "X"}, "n")
        gate = self.modules["andGate"]
        self.assertEqual(rc.array_body(net_, "(andGate[i0,i1,a,b,c])", gate, rc.variable_names(gate), "n"),
                         "(&(sequence[N,+,i0,n,A])(&(sequence[N,+,i0,n,X])"
                         "(>[i,a](in2[i,a,A])(>[c](in2[i,c,X])(andGate[i0,i1,a,i1,c])))))")
        # GL holds the OR as the AND with the constants exchanged: the cell is applied by that name.
        self.assertIn("(andGate[i1,i0,a,i1,c])",
                      rc.array_body(net_, "(andGate[i1,i0,a,b,c])", gate, rc.variable_names(gate), "n"))
        late = rc.ArrayNet("andGate", net_.words, {"a": ("word", "X", 1), "b": ("word", "A", 0), "c": ("word", "X", 0)})
        with self.assertRaisesRegex(rc.Unsupported, "meets no word at the cell's own index"):
            rc.array_body(late, "(andGate[i0,i1,a,b,c])", gate, rc.variable_names(gate), "n")
        array = self.read(GATES_SV + NO_CARRY_IN, "noCarryIn")
        self.assertEqual(array.drives, {"C_word": ("const", "i0")})
        net_ = rc.array_statement(array, {"A": "A", "B": "B", "C": "C", "S": "S"}, "n")
        self.assertEqual((net_.witness, net_.facts, net_.bits), (None, [(("zero",), "i0", "C_word")], []))
        adder = self.modules["fullAdder"]
        body = rc.array_body(net_, FULL_ADDER_COMPACT, adder, rc.variable_names(adder), "n")
        self.assertTrue(body.endswith("(fullAdder[i0,i1,a,b,c,x,y])))))))(in2[i0,i0,C]))))))"), body)

    def test_fact_text_states_an_element_of_a_word(self) -> None:
        names = {"W": "C"}
        self.assertEqual(rc.fact_text((("zero",), "cin", "W"), names, "n", "m"), "(in2[i0,cin,C])")
        self.assertEqual(rc.fact_text((("top", 0), "last", "W"), names, "n", "m"), "(in2[n,last,C])")
        self.assertEqual(rc.fact_text((("top", 1), "cout", "W"), names, "n", "m"), "(>[m](in2[n,m,s])(in2[m,cout,C]))")

    def test_sources_that_are_no_array_are_defined_results(self) -> None:
        def refused(pattern: str, text: str, name: str = "hiddenAdder", statement: bool = False) -> None:
            with self.assertRaisesRegex(rc.Unsupported, pattern):
                array = self.read(GATES_SV + text, name)
                self.assertTrue(statement, f"{pattern}: the source was read")
                rc.array_statement(array, {port_: port_ for port_ in array.order}, "n")

        refused("an array has one parameter, its top index; this module has 2",
                HIDDEN_ADDER.replace("parameter int n = 0", "parameter int n = 0, parameter int k = 1"))
        refused(r"the port A has the range \[3:0\]; a word is \[n:0\], \[n\+1:0\] or \[n\+1:1\]",
                HIDDEN_ADDER.replace("input  logic [n:0] A", "input  logic [3:0] A"))
        refused("the input A starts at index 1", HIDDEN_ADDER.replace("input  logic [n:0] A", "input  logic [n+1:1] A"))
        refused("the inner net logict; is no word from index 0", HIDDEN_ADDER.replace("    assign C[0]", "    logic t;\n    assign C[0]"))
        refused("an array has one loop over its indices; this module has 2", HIDDEN_ADDER.replace(ADDER_LOOP, ADDER_LOOP * 2))
        refused(r"the loop is not for \(genvar i = 0; i <= n; i\+\+\)", HIDDEN_ADDER.replace("i <= n", "i < n"))
        refused("an array's loop holds one instance of a module of bits",
                HIDDEN_ADDER.replace("fullAdder fa (", "fullAdder fb (.a(A[i]), .b(B[i]), .c(C[i]), .x(S[i]), .y(C[i]));\n"
                                                        "        fullAdder fa ("))
        refused(r"the connection \.c\(C\[i\+2\]\) is no element of a word at i or i \+ 1 inside the word's indices",
                HIDDEN_ADDER.replace(".c(C[i])", ".c(C[i + 2])"))
        refused(r"the connection \.x\(S\[i\+1\]\) is no element of a word",
                HIDDEN_ADDER.replace(".x(S[i])", ".x(S[i + 1])"))
        refused(r"the assign cout=C\[1\] is none of", HIDDEN_ADDER.replace("assign cout = C[n+1];", "assign cout = C[1];"))
        refused("AlwaysCombBlock|ProceduralBlock|is not read in an array",
                HIDDEN_ADDER.replace("    assign C[0] = cin;", "    always_comb C[0] = cin;"))
        refused("the word Z meets no cell", HIDDEN_ADDER.replace("    input  logic cin,", "    input  logic [n:0] Z,\n"
                                                                 "    input  logic cin,"), statement=True)
        refused("the one-bit ports en are no element of a word",
                HIDDEN_ADDER.replace("    input  logic cin,", "    input  logic en,\n    input  logic cin,"), statement=True)
        two = HIDDEN_ADDER.replace("    logic [n+1:0] C;", "    logic [n+1:0] C;\n    logic [n+1:0] D;") \
            .replace(".y(C[i + 1])", ".y(D[i + 1])")
        refused("two inner words, C and D; GL binds one witness per existence", two, statement=True)
        refused("no assign gives the output word C the elements of an inner word",
                NO_CARRY_IN.replace("    assign C = C_word[n+1:1];\n", ""), "noCarryIn", statement=True)
        refused("element 0 of the inner word C_word is given by no assign",
                NO_CARRY_IN.replace("    assign C_word[0] = 1'b0;\n", ""), "noCarryIn", statement=True)

    def test_yosys_circuit_is_checked_against_the_loop_at_every_cell_count(self) -> None:
        array = self.read(EMITTED, "rippleCarry")
        for count in (1, 2, 4):
            modules = rc.load_circuit(write_circuit(self.folder, dict(BIT_MODULES, rippleCarry=ripple(count))))
            self.assertEqual(rc.array_instance(array, modules["rippleCarry"], modules), count - 1)
        self.assertEqual(array.checked, [1, 2, 4])
        inner = self.read(GATES_SV + HIDDEN_ADDER, "hiddenAdder")
        for count in (1, 3):
            modules = rc.load_circuit(write_circuit(self.folder, dict(BIT_MODULES, hiddenAdder=hidden(count))))
            self.assertEqual(rc.array_instance(inner, modules["hiddenAdder"], modules), count - 1)

        def differs(pattern: str, circuit: dict, source: rc.SourceArray = array, name: str = "rippleCarry") -> None:
            modules = rc.load_circuit(write_circuit(self.folder, dict(BIT_MODULES, **{name: circuit})))
            with self.assertRaisesRegex(AssertionError, pattern):
                rc.array_instance(source, modules[name], modules)

        reversed_cells = ripple(3)
        reversed_cells["cells"] = dict(reversed(list(reversed_cells["cells"].items())))
        modules = rc.load_circuit(write_circuit(self.folder, dict(BIT_MODULES, rippleCarry=reversed_cells)))
        self.assertEqual(rc.array_instance(array, modules["rippleCarry"], modules), 2)
        other = ripple(3)
        other["cells"]["g"] = cell("andGate", a=2, b=20, c=60)
        differs("its cells are \\['andGate', 'fullAdder'\\], not instances of fullAdder alone", other)
        longer = ripple(3)
        longer["ports"]["A"] = word("input", [2, 3, 4, 5])
        differs("the word A has 4 elements from index 0 at 3 cells", longer)
        exchanged = ripple(3)
        for entry in exchanged["cells"].values():
            entry["connections"]["x"], entry["connections"]["y"] = entry["connections"]["y"], entry["connections"]["x"]
        differs("does not meet element", exchanged)
        broken = ripple(3)
        broken["cells"]["gen_fullAdder[1].fullAdder_1"]["connections"]["c"] = [99]
        differs("pin c of gen_fullAdder\\[1\\].fullAdder_1 does not meet element 1 of C_word", broken)
        same = ripple(3)
        for entry in same["cells"].values():
            entry["connections"].update(a=[2], b=[20], x=[60])
        differs("its cells stand at the indices", same)
        renamed = ripple(3)
        renamed["ports"] = dict(list(renamed["ports"].items())[::-1])
        differs("its ports are", renamed)
        wrong_out = hidden(3)
        wrong_out["ports"]["cout"] = port("output", 42)
        differs("the output cout is not element 3 of C", wrong_out, inner, "hiddenAdder")

    def test_a_module_of_words_without_its_source_is_refused(self) -> None:
        with self.assertRaisesRegex(rc.Unsupported, "rippleCarry: a module of words is read from its SystemVerilog source"):
            rc.recover(self.modules, "rippleCarry")
        fixed = {"ports": {"A": word("input", [2, 3]), "X": word("output", [5, 6])},
                 "cells": {f"g{k}": cell("andGate", a=2 + k, b="1", c=5 + k) for k in range(2)}}
        modules = rc.load_circuit(write_circuit(self.folder, dict(BIT_MODULES, fixed=fixed)))
        with self.assertRaisesRegex(rc.Unsupported, "its words have a fixed width, whose statement needs a concrete top index"):
            rc.recover(modules, "fixed", {})
        array = self.read(EMITTED, "rippleCarry")
        item = rc.recover(self.modules, "rippleCarry", {"rippleCarry": array})[-1]
        self.assertEqual((item.kind, item.cells, item.source is array), ("array", 4, True))
        self.assertEqual(item.parameters, ["N", "s", "+", "i0", "i1", "n", "A", "B", "C", "S"])

    def test_a_word_on_gates_is_refused(self) -> None:
        wide = {"ports": {"a": word("input", [2, 3]), "c": port("output", 4)}, "cells": {"n": cell("$_AND_", A=2, B=3, Y=4)}}
        modules = rc.load_circuit(write_circuit(self.folder, {"wide": wide}))
        with self.assertRaisesRegex(rc.Unsupported, "port a has 2 bits; a word is read on an array of cells only"):
            rc.module_kind(modules["wide"], modules)
        upwards = {"ports": {"A": dict(word("input", [2, 3]), upto=1), "c": port("output", 4)}, "cells": {}}
        with self.assertRaisesRegex(rc.Unsupported, "counts its bits upwards"):
            rc.load_circuit(write_circuit(self.folder, {"upwards": upwards}))
        ports = {p.name: p for p in self.modules["rippleCarry"].ports}
        self.assertEqual((ports["C"].bits, ports["C"].offset, ports["C_0"].bit), ((41, 42, 43, 44), 1, 40))

    def test_split_expressions_and_conjunction_leaves(self) -> None:
        self.assertEqual(rc._split_expressions("(a[x])!(b[y])!!(&(c[z])(d[z]))"), ["(a[x])", "!(b[y])", "!!(&(c[z])(d[z]))"])
        with self.assertRaises(AssertionError):
            rc._split_expressions("(a[x]")
        self.assertEqual(rc._conjunction_leaves("(&(a[x])(&!(&(b[y])(c[y]))(d[z])))"),
                         ["(a[x])", "!(&(b[y])(c[y]))", "(d[z])"])
        self.assertEqual(rc._conjunction_leaves("!(a[x])"), ["!(a[x])"])

    def test_array_definition_names_the_roles_of_the_parameters(self) -> None:
        parameters, body = split_mpl_definition((DEFINITIONS / "rippleCarry.mpl").read_text(encoding="utf-8"), "rippleCarry")
        self.assertEqual(rc.array_definition(parameters, re.sub(r"\s+", "", body)),
                         {"successor": "s", "shift": None, "set": "N", "plus": "+", "top": "n", "words": ["A", "B", "C", "S"], "bits": [],
                          "ports": ["A", "B", "C", "S"]})
        # The existence form of a long typing (the AND chain) and a bit every cell reads (the multiplexer's select).
        self.assertEqual(rc.array_definition(["N", "s", "+", "i0", "i1", "n", "X", "E"], body_of("andChain")),
                         {"successor": "s", "shift": None, "set": "N", "plus": "+", "top": "n", "words": ["X", "E"], "bits": [],
                          "ports": ["X", "E"]})
        self.assertEqual(rc.array_definition(["N", "+", "i0", "i1", "n", "q", "A", "B", "C"], body_of("muxWord")),
                         {"successor": None, "shift": None, "set": "N", "plus": "+", "top": "n", "words": ["A", "B", "C"], "bits": ["q"],
                          "ports": ["q", "A", "B", "C"]})
        mixed = body_of("andChain").replace("!(sequence[N,+,i0,m,E])", "(sequence[N,+,i0,m,E])")
        self.assertIsNone(rc.array_definition(["N", "s", "+", "i0", "i1", "n", "X", "E"], mixed))
        renamed = ("(&(sequence[M,p,i0,k,X])(&(sequence[M,p,i0,k,Y])"
                   "(>[i,a](in2[i,a,X])(>[c](in2[i,c,Y])(andGate[i0,i1,a,i1,c])))))")
        self.assertEqual(rc.array_definition(["M", "p", "i0", "i1", "k", "Y", "X"], renamed),
                         {"successor": None, "shift": None, "set": "M", "plus": "p", "top": "k", "words": ["Y", "X"], "bits": [],
                          "ports": ["Y", "X"]})
        self.assertIsNone(rc.array_definition(["i0", "i1", "a", "b", "c", "x", "y"], body_of("fullAdder")))
        self.assertIsNone(rc.array_definition(["M", "p", "i0", "i1", "k", "Y", "X", "extra"], renamed))
        other = ("(&(sequence[M,p,i0,k,X])(&(sequence[M,p,i0,k,Y])(&(in[k,M])"
                 "(>[i,a](in2[i,a,X])(>[c](in2[i,c,Y])(andGate[i0,i1,a,i1,c]))))))")
        self.assertIsNone(rc.array_definition(["M", "p", "i0", "i1", "k", "Y", "X"], other))
        self.assertIsNone(rc.array_definition(["N", "+", "i0", "n", "A"], "(sequence[N,+,i0,n,A])"))

    def test_an_array_matches_a_definition_by_the_roles_of_its_parameters(self) -> None:
        roles = {"successor": "f", "shift": None, "set": "M", "plus": "p", "top": "k", "words": ["X", "Y", "Z", "W"], "bits": [],
                 "ports": ["X", "Y", "Z", "W"]}
        own = (["M", "f", "p", "i0", "i1", "k", "X", "Y", "Z", "W"], "(rippleCarry[M,f,p,i0,i1,k,X,Y,Z,W])", roles)
        definitions = {"fullAdder": (["i0", "i1", "a", "b", "c", "x", "y"], FULL_ADDER_COMPACT, None),
                       "rippleCarry": own,
                       "swapped": (own[0], "(rippleCarry[M,f,p,i0,i1,k,Y,X,Z,W])", roles),
                       "elsewhere": (own[0], "(and77[M,f,p,i0,i1,k,X,Y,Z,W])", roles),
                       "constants": (own[0], "(rippleCarry[M,f,p,i1,i0,k,X,Y,Z,W])", roles)}
        words = ["A", "B", "C", "S"]
        self.assertEqual(rc.array_matches(RIPPLE_COMPACT, "n", words, definitions), ["rippleCarry"])
        # Inside a module the words stand in any order: both definitions are that entity over these words.
        self.assertEqual(rc.array_matches(RIPPLE_COMPACT, "n", None, definitions), ["rippleCarry", "swapped"])
        self.assertEqual(rc.array_matches("(rippleCarry[N,s,+,i0,i1,k,A,B,C,S])", "n", words, definitions), [])
        self.assertEqual(rc.array_matches("(rippleCarry[N,s,+,i0,i1,n,A,B,C,C])", "n", None, definitions), [])
        array = self.read(EMITTED, "rippleCarry")
        item = rc.recover(self.modules, "rippleCarry", {"rippleCarry": array})[-1]
        item.compact = RIPPLE_COMPACT
        self.assertEqual(rc.definition_matches(item, definitions), ["rippleCarry"])
        item.array.facts = [(("zero",), "i0", "C_word")]
        self.assertEqual(rc.definition_matches(item, definitions), [])
        adder = self.modules["fullAdder"]
        bits = rc.Recovered(adder, "netlist", rc.variable_names(adder), status="existing", compact=FULL_ADDER_COMPACT)
        self.assertEqual(rc.definition_matches(bits, definitions), ["fullAdder"])
        # A bit every cell reads is a port of the statement: it must stand where the definition's bit stands.
        mux_roles = {"successor": None, "shift": None, "set": "N", "plus": "+", "top": "n", "words": ["A", "B", "C"], "bits": ["q"],
                     "ports": ["q", "A", "B", "C"]}
        muxes = {"muxWord": (["N", "+", "i0", "i1", "n", "q", "A", "B", "C"], "(muxWord[N,+,i0,i1,n,q,A,B,C])", mux_roles)}
        self.assertEqual(rc.array_matches("(muxWord[N,+,i0,i1,n,q,A,B,C])", "n", ["q", "A", "B", "C"], muxes), ["muxWord"])
        self.assertEqual(rc.array_matches("(muxWord[N,+,i0,i1,n,q,A,B,C])", "n", ["A", "q", "B", "C"], muxes), [])
        self.assertEqual(rc.array_matches("(muxWord[N,+,i0,i1,n,A,q,B,C])", "n", None, muxes), ["muxWord"])


# An array of AND gates with one input tied to 1, as GL's binary holds it.
MASK_ENTITIES = {
    "implication71": {"category": "implication", "signature": "(implication71[u_1,u_2,u_3,u_4])", "arity": 4,
                      "definedSet": "", "elements": ["(in2[1,2,u_1])", "(in2[1,3,u_2])", "(andGate[u_3,u_4,2,u_4,3])"]},
    "and72": {"category": "and", "signature": "(and72[u_1,u_2,u_3,u_4,u_5,u_6,u_7])", "arity": 7, "definedSet": "",
              "elements": ["(sequence[u_1,u_2,u_3,u_4,u_5])", "(sequence[u_1,u_2,u_3,u_4,u_6])",
                           "(implication71[u_5,u_6,u_3,u_7])"]},
}


class WordMplWriterTest(unittest.TestCase):
    """A new array entity gets an MPL written from the binary: implications, parameters, interface, the editor's check."""

    def test_an_implication_binds_each_variable_where_it_first_stands(self) -> None:
        self.assertEqual(rc.entity_mpl(MASK_ENTITIES, "(implication71[A,X,i0,i1])", {}),
                         "(>[t,u](in2[t,u,A])(>[v](in2[t,v,X])(andGate[i0,i1,u,i1,v])))")
        late = {"implication5": {"category": "implication", "signature": "(implication5[u_1])", "arity": 1,
                                 "definedSet": "", "elements": ["(in[u_1,u_1])", "(in2[u_1,1,u_1])"]}}
        self.assertEqual(rc.entity_mpl(late, "(implication5[a])", {}), "(>[t](in[a,a])(in2[a,t,a]))")
        with self.assertRaisesRegex(AssertionError, "an implication needs a premise and a conclusion"):
            rc.entity_mpl({"implication6": dict(late["implication5"], signature="(implication6[u_1])",
                                                elements=["(in[u_1,u_1])"])}, "(implication6[a])", {})

    def test_a_new_array_gets_an_mpl_the_editor_accepts(self) -> None:
        folder = Path(tempfile.mkdtemp(prefix="gl_revc_word_"))
        array = read_source(folder, GATES_SV + MASK)["mask"]
        circuit = {"ports": {"A": word("input", [2, 3, 4]), "X": word("output", [5, 6, 7])},
                   "cells": {f"g{k}": cell("andGate", a=2 + k, b="1", c=5 + k) for k in range(3)}}
        modules = rc.load_circuit(write_circuit(folder, dict(BIT_MODULES, mask=circuit)))
        item = rc.recover(modules, "mask", {"mask": array})[-1]
        self.assertEqual((item.cells, item.parameters), (3, ["N", "s", "+", "i0", "i1", "n", "A", "X"]))
        item.body, item.status, item.compact = "-", "new", "(and72[N,+,i0,n,A,X,i1])"
        arguments = rc.parse_compact(item.compact)[2]
        self.assertEqual(rc.mpl_parameters(item, arguments), ["N", "+", "i0", "i1", "n", "A", "X"])
        with self.assertRaisesRegex(AssertionError, r"mask: \(and72\[N,\+,i0,n,A,i1\]\) does not name \['X'\]"):
            item.compact = "(and72[N,+,i0,n,A,i1])"
            rc.mpl_parameters(item, rc.parse_compact(item.compact)[2])
        item.compact = "(and72[N,+,i0,n,A,X,i1])"
        adder = modules["fullAdder"]
        bits = rc.Recovered(adder, "netlist", rc.variable_names(adder), compact=FULL_ADDER_COMPACT)
        self.assertEqual(rc.mpl_parameters(bits, ["i0", "i1", "a", "b", "c", "x", "y"]), ["i0", "i1", "a", "b", "c", "x", "y"])
        entries = {entry["name"]: entry for entry in json.loads((DEFINITIONS / "interfaces.json").read_text(
            encoding="utf-8"))["interfaces"]}
        entry = rc.word_interface_entry("mask", item, ["N", "+", "i0", "i1", "n", "A", "X"], entries)
        self.assertEqual([(a["name"], a["type"]) for a in entry["args"]],
                         [("N", "P(1)"), ("+", "P(x(1)(x(1)(1)))"), ("i0", "(1)"), ("i1", "(1)"), ("n", "(1)"),
                          ("A", "P(x(1)(1))"), ("X", "P(x(1)(1))")])
        self.assertEqual(entry["notation"]["reads"], "{X} = \\operatorname{mask}({n}, {A})")
        out = folder / "out"
        out.mkdir()
        report = rc.write_mpl([item], MASK_ENTITIES, DEFINITIONS, out, out / "circuit.json", "mask", "HWD1", None,
                              out / "binary.json")
        written = report["modules"][0]
        self.assertEqual((written["mpl"], written["mpl_written"], written["verified"]), ("mask", True, False))
        self.assertEqual((out / "mpl" / "mask.mpl").read_text(encoding="utf-8"),
                         "(mask[N,+,i0,i1,n,A,X]) :=\n(&(sequence[N,+,i0,n,A])(&(sequence[N,+,i0,n,X])"
                         "(>[t,u](in2[t,u,A])(>[v](in2[t,v,X])(andGate[i0,i1,u,i1,v])))))\n")
        self.assertIsNotNone(written["reading"])
        self.assertEqual(written["array"], {
            "cell": "andGate", "read_from": "its loop", "parameter": "n", "shift": None,
            "parameters": ["N", "s", "+", "i0", "i1", "n", "A", "X"], "cells": 3,
            "cells_checked": [3], "shifts_checked": [], "points_checked": [], "words": [{"name": "A", "long": False, "inner": False},
                                            {"name": "X", "long": False, "inner": False}], "facts": [], "part": None})
        passed, lines = rc.round_trip(report)
        self.assertFalse(passed)
        self.assertEqual(lines, ["mask: is NOT GL's mask: GL reads it as new (and72[N,+,i0,n,A,X,i1]) (MPL mask), read "
                                 "from its loop; Yosys's circuit agrees at 3 cells"])


class ArrayRoundTripTest(unittest.TestCase):
    """The ladder's ripple carry forward and back, an exchanged copy, and an adder that hides its carries."""

    @classmethod
    def setUpClass(cls) -> None:
        from configurator import hardware
        cls.hardware = hardware
        cls.root = Path(tempfile.mkdtemp(prefix="gl_revc_array_rt_"))
        cls.mpls = make_array_folder(cls.root / "mpls")
        cls.design = cls.root / "design"
        cls.design.mkdir()
        line, compiled = hardware.compile_design(cls.mpls, "rippleCarry", cls.design)
        assert compiled, line
        assert line.startswith("[compile-hardware] rippleCarry: 5 modules -> "), line

    def report_of(self, trip: dict) -> dict:
        return {entry["module"]: entry for entry in json.loads(Path(trip["report"]).read_text(encoding="utf-8"))["modules"]}

    def test_the_emitted_ripple_carry_round_trips_at_every_width(self) -> None:
        trip = rc.round_trip_design(self.design / "rippleCarry.sv", "rippleCarry", self.mpls, self.root / "out", SUITE,
                                    EXECUTABLE)
        self.assertTrue(trip["passed"], trip["lines"])
        self.assertEqual(len(trip["lines"]), 5)
        self.assertEqual(trip["lines"][-1], "rippleCarry: is GL's rippleCarry ((rippleCarry[N,s,+,i0,i1,n,A,B,C,S])), "
                                            "read from its loop; Yosys's circuit agrees at 1, 2, 4 cells")
        entry = self.report_of(trip)["rippleCarry"]
        self.assertEqual((entry["kind"], entry["status"], entry["mpl"], entry["matches"]),
                         ("array", "existing", "rippleCarry", ["rippleCarry"]))
        # The circuit comes back as the text of the MPL itself.
        self.assertEqual(entry["expression"], body_of("rippleCarry"))
        self.assertIsNotNone(entry["reading"])
        self.assertEqual((entry["array"]["cells"], entry["array"]["cells_checked"], entry["array"]["part"]),
                         (4, [1, 2, 4], None))

    def test_an_exchanged_ripple_carry_is_a_new_array_whose_mpl_compiles_and_round_trips(self) -> None:
        mutant = self.root / "exchanged"
        mutant.mkdir()
        source = (self.design / "rippleCarry.sv").read_text(encoding="utf-8")
        wired = ".x(S[i]), .y(C_word[i + 1])"
        self.assertEqual(source.count(wired), 1)
        (mutant / "rippleCarry.sv").write_text(source.replace(wired, ".x(C_word[i + 1]), .y(S[i])"), encoding="utf-8")
        trip = rc.round_trip_design(mutant / "rippleCarry.sv", "rippleCarry", self.mpls, self.root / "out_exchanged",
                                    SUITE, EXECUTABLE)
        self.assertFalse(trip["passed"])
        self.assertIn("rippleCarry: is NOT GL's rippleCarry", trip["lines"][-1])
        self.assertTrue(all(": is GL's " in line for line in trip["lines"][:-1]), trip["lines"])
        entry = self.report_of(trip)["rippleCarry"]
        self.assertTrue(entry["mpl_written"] and entry["mpl"] != "rippleCarry", entry)
        self.assertIsNotNone(entry["reading"])
        # The written MPL is an array the hardware compiler compiles, and its circuit comes back as that MPL.
        written = Path(entry["mpl_file"]).parent
        again = self.root / "exchanged_again"
        again.mkdir()
        line, compiled = self.hardware.compile_design(written, entry["mpl"], again)
        self.assertTrue(compiled, line)
        emitted = (again / f"{entry['mpl']}.sv").read_text(encoding="utf-8")
        self.assertRegex(emitted, r"\.x\(C_word\[(\w+) \+ 1\]\), \.y\(S\[\1\]\)")
        back = rc.round_trip_design(again / f"{entry['mpl']}.sv", entry["mpl"], written, self.root / "out_again", SUITE,
                                    EXECUTABLE)
        self.assertTrue(back["passed"], back["lines"])

    def test_an_adder_that_hides_its_carries_is_the_existence_of_the_carry_word(self) -> None:
        outside = self.root / "hidden"
        outside.mkdir()
        (outside / "hiddenAdder.sv").write_text(GATES_SV + HIDDEN_ADDER, encoding="utf-8")
        trip = rc.round_trip_design(outside / "hiddenAdder.sv", "hiddenAdder", self.mpls, self.root / "out_hidden", SUITE,
                                    EXECUTABLE, "rippleCarry")
        self.assertFalse(trip["passed"])
        entry = self.report_of(trip)["hiddenAdder"]
        self.assertEqual(entry["expression"],
                         "!(>[C](rippleCarry[N,s,+,i0,i1,n,A,B,C,S])!(&(in2[i0,cin,C])(>[m](in2[n,m,s])(in2[m,cout,C]))))")
        part = entry["array"]["part"]
        self.assertEqual((part["status"], part["compact"], part["matches"], part["expression"]),
                         ("existing", "(rippleCarry[N,s,+,i0,i1,n,A,B,C,S])", ["rippleCarry"], body_of("rippleCarry")))
        self.assertEqual((entry["status"], entry["mpl"], entry["mpl_written"], entry["verified"]),
                         ("new", "hiddenAdder", True, False))
        self.assertEqual(entry["array"]["cells_checked"], [1, 2, 4])
        text = Path(entry["mpl_file"]).read_text(encoding="utf-8")
        self.assertTrue(text.startswith("(hiddenAdder[N,s,+,i0,i1,n,A,B,cin,S,cout]) :=\n!(>["), text)
        self.assertIn("(rippleCarry[N,s,+,i0,i1,n,A,B,", text)
        self.assertIsNotNone(entry["reading"])
        self.assertIn("its cells are existing (rippleCarry[N,s,+,i0,i1,n,A,B,C,S]), which is rippleCarry", trip["lines"][-1])

    def test_an_array_with_a_constant_carry_in_is_a_new_entity_with_its_mpl(self) -> None:
        outside = self.root / "nocarry"
        outside.mkdir()
        (outside / "noCarryIn.sv").write_text(GATES_SV + NO_CARRY_IN, encoding="utf-8")
        trip = rc.round_trip_design(outside / "noCarryIn.sv", "noCarryIn", self.mpls, self.root / "out_nocarry", SUITE,
                                    EXECUTABLE, "rippleCarry")
        entry = self.report_of(trip)["noCarryIn"]
        self.assertEqual((entry["status"], entry["mpl"], entry["mpl_written"]), ("new", "noCarryIn", True))
        self.assertEqual(entry["array"]["facts"], ["(in2[i0,i0,C])"])
        self.assertIsNotNone(entry["reading"])


# The ladder's multiplexer word as the compiler emits it: q is one input every cell reads.
MUX_WORD = (HEAD.format(name="muxWord", ports="    input  logic q,\n    input  logic [n:0] A,\n    input  logic [n:0] B,\n"
                                              "    output logic [n:0] C")
            + "    for (genvar i = 0; i <= n; i++) begin : gen_muxGate\n"
              "        muxGate muxGate_1 (.q(q), .a(A[i]), .b(B[i]), .c(C[i]));\n    end\nendmodule\n")
MUX_GATE_PORTS = {"q": port("input", 2), "a": port("input", 3), "b": port("input", 4), "c": port("output", 5)}


def mux_word(count: int) -> dict:
    """The multiplexer word of `count` cells as Yosys writes the circuit: q is net 1, every cell's select."""
    cells = {f"gen_muxGate[{k}].muxGate_1": cell("muxGate", q=1, a=2 + k, b=20 + k, c=40 + k) for k in range(count)}
    return {"ports": {"q": port("input", 1), "A": word("input", range(2, 2 + count)), "B": word("input", range(20, 20 + count)),
                      "C": word("output", range(40, 40 + count))}, "cells": cells}


class WordFormsTest(unittest.TestCase):
    """The long typings' two forms, and a bit every cell reads: the multiplexer word and the AND chain of ladder 2."""

    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="gl_revc_forms_"))
        self.modules = rc.load_circuit(write_circuit(self.folder, dict(
            BIT_MODULES, muxGate={"ports": MUX_GATE_PORTS, "cells": {}}, muxWord=mux_word(4))))

    def test_typing_forms_offer_every_choice_the_for_all_form_first(self) -> None:
        words = [rc.ArrayWord("A", "A", False, 0), rc.ArrayWord("C_word", "C", True, 1), rc.ArrayWord("E", "E", True, 2)]
        self.assertEqual(rc.typing_forms(rc.ArrayNet("x", words[:1], {})), [frozenset()])
        self.assertEqual(rc.typing_forms(rc.ArrayNet("x", words, {})),
                         [frozenset(), frozenset({"E"}), frozenset({"C"}), frozenset({"C", "E"})])

    def test_long_typing_writes_the_for_all_and_the_existence_form(self) -> None:
        self.assertEqual(rc.long_typing("C", "n", "m", False), "(>[m](in2[n,m,s])(sequence[N,+,i0,m,C]))")
        self.assertEqual(rc.long_typing("E", "n", "m", True), "!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,E]))")
        self.assertIn(rc.long_typing("E", "n", "m", True), body_of("andChain"))

    def test_the_and_chain_offers_its_carry_word_in_both_forms(self) -> None:
        net_ = rc.ArrayNet("andGate", [rc.ArrayWord("X", "X", False, 0, "input"), rc.ArrayWord("E_word", "E", True, 2, "output")],
                           {"a": ("word", "E_word", 0), "b": ("word", "X", 0), "c": ("word", "E_word", 1)})
        gate = self.modules["andGate"]
        forms = [rc.array_body(net_, "(andGate[i0,i1,a,b,c])", gate, rc.variable_names(gate), "n", existence=forms)
                 for forms in rc.typing_forms(net_)]
        self.assertIn("(&(sequence[N,+,i0,n,X])(&(>[m](in2[n,m,s])(sequence[N,+,i0,m,E]))(>[i,a](in2[i,a,E])", forms[0])
        self.assertIn("(&(sequence[N,+,i0,n,X])(&!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,E]))(>[i,a](in2[i,a,E])", forms[1])
        self.assertEqual(forms[0].split("(>[i,a]")[1], forms[1].split("(>[i,a]")[1])

    def test_a_bit_every_cell_reads_is_a_parameter_of_the_statement(self) -> None:
        array = read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)), MUX_WORD)["muxWord"]
        self.assertEqual(array.pins, {"q": ("bit", "q"), "a": ("word", "A", 0), "b": ("word", "B", 0), "c": ("word", "C", 0)})
        net_ = rc.array_statement(array, rc.variable_names(self.modules["muxWord"]), "n")
        self.assertEqual((net_.pins["q"], net_.bits, net_.facts, net_.witness), (("bit", "q"), [(0, "q", "input")], [], None))
        self.assertEqual(rc.array_parameters(net_, "n"), ["N", "s", "+", "i0", "i1", "n", "q", "A", "B", "C"])
        self.assertEqual(rc.statement_ports(net_), ["q", "A", "B", "C"])
        mux = self.modules["muxGate"]
        self.assertEqual(rc.array_body(net_, "(muxGate[i0,i1,q,a,b,c])", mux, rc.variable_names(mux), "n"), body_of("muxWord"))
        for count in (1, 4):
            modules = rc.load_circuit(write_circuit(self.folder, dict(
                BIT_MODULES, muxGate={"ports": MUX_GATE_PORTS, "cells": {}}, muxWord=mux_word(count))))
            self.assertEqual(rc.array_instance(array, modules["muxWord"], modules), count - 1)
        loose = mux_word(3)
        loose["cells"]["gen_muxGate[1].muxGate_1"]["connections"]["q"] = [99]
        modules = rc.load_circuit(write_circuit(self.folder, dict(
            BIT_MODULES, muxGate={"ports": MUX_GATE_PORTS, "cells": {}}, muxWord=loose)))
        with self.assertRaisesRegex(AssertionError, r"pin q of gen_muxGate\[1\]\.muxGate_1 is not the input q"):
            rc.array_instance(array, modules["muxWord"], modules)
        # A one-bit output no cell reads stays a loose bit; a bit on a cell is read from an input only.
        with self.assertRaisesRegex(rc.Unsupported, "the one-bit ports z are no element of a word and no bit the cells read"):
            rc.array_statement(read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)), MUX_WORD.replace(
                "    input  logic q,", "    input  logic q,\n    output logic z,"))["muxWord"],
                {"q": "q", "z": "z", "A": "A", "B": "B", "C": "C"}, "n")
        with self.assertRaisesRegex(rc.Unsupported, r"the connection \.q\(q\) is no element of a word"):
            read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)),
                        MUX_WORD.replace("input  logic q,", "output logic q,"))


# A scratch structure over the incrementer: S = NOT(A + 1), its carry word C tied inside the incrementer.
INC_NOT_BODY = "!(>[E](incrementer[N,s,+,i0,i1,n,A,C,E])!(notWord[N,+,i0,i1,n,E,S]))"


class LadderTwoRoundTripTest(unittest.TestCase):
    """Ladder 2's multiplexer word (its eight-row gate and its shared select) and AND chain forward and back."""

    @classmethod
    def setUpClass(cls) -> None:
        from configurator import hardware
        cls.hardware = hardware
        cls.root = Path(tempfile.mkdtemp(prefix="gl_revc_ladder2_"))
        cls.mpls = make_array_folder(cls.root / "mpls", ("muxWord", "andChain", "incrementer", "subtractor", "eqComparator",
                                                         "shiftLeft", "shiftRight", "bsStage"))
        # A scratch definition over the incrementer, whose carry in is tied inside it: S = NOT(A + 1).
        (cls.mpls / "incNot.mpl").write_text("(incNot[N,s,+,i0,i1,n,A,C,S]) :=\n" + INC_NOT_BODY + "\n", encoding="utf-8")
        document = json.loads((cls.mpls / "interfaces.json").read_text(encoding="utf-8"))
        entry = next(entry for entry in document["interfaces"] if entry["name"] == "incrementer")
        document["interfaces"].append(dict(json.loads(json.dumps(entry)), name="incNot", notation={
            "reads": "{A} + 1 \\to ({S}, {C}) \\text{ is an inverted incrementer on } \\mbox{[0, {n}]}",
            "negated": "{A} + 1 \\to ({S}, {C}) \\text{ is not an inverted incrementer on } \\mbox{[0, {n}]}"}))
        (cls.mpls / "interfaces.json").write_text(json.dumps(document, indent=2), encoding="utf-8")

    def round_trip(self, name: str) -> dict:
        design = self.root / f"design_{name}"
        design.mkdir()
        line, compiled = self.hardware.compile_design(self.mpls, name, design)
        self.assertTrue(compiled, line)
        return rc.round_trip_design(design / f"{name}.sv", name, self.mpls, self.root / f"out_{name}", SUITE, EXECUTABLE)

    def test_the_multiplexer_word_and_its_eight_row_gate_round_trip(self) -> None:
        trip = self.round_trip("muxWord")
        self.assertTrue(trip["passed"], trip["lines"])
        self.assertEqual(trip["lines"], ["muxGate: is GL's muxGate ((muxGate[i0,i1,q,a,b,c]))",
                                         "muxWord: is GL's muxWord ((muxWord[N,+,i0,i1,n,q,A,B,C])), read from its loop; "
                                         "Yosys's circuit agrees at 1, 2, 4 cells"])
        circuit = json.loads((self.root / "out_muxWord" / "circuit" / "muxWord.circuit.json").read_text(encoding="utf-8"))
        self.assertEqual({entry["type"] for entry in circuit["modules"]["muxGate"]["cells"].values()}, {"$_AND_", "$_NOT_"})

    def test_the_and_chain_comes_back_in_the_existence_form_of_its_mpl(self) -> None:
        trip = self.round_trip("andChain")
        self.assertTrue(trip["passed"], trip["lines"])
        entries = {entry["module"]: entry for entry in json.loads(Path(trip["report"]).read_text(encoding="utf-8"))["modules"]}
        self.assertIn("!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,E]))", entries["andChain"]["expression"])
        self.assertEqual(entries["andChain"]["matches"], ["andChain"])

    def test_the_structures_of_arrays_round_trip(self) -> None:
        for name, parts in (("incrementer", ["halfAdderChain"]), ("subtractor", ["notWord", "rippleCarry"]),
                            ("eqComparator", ["andChain", "xnorWord"])):
            with self.subTest(name=name):
                trip = self.round_trip(name)
                self.assertTrue(trip["passed"], trip["lines"])
                self.assertEqual(trip["lines"][-1], f"{name}: is GL's {name} (({name}[N,s,+,i0,i1,n,"
                                 + {"incrementer": "A,C,S", "subtractor": "A,B,C,D", "eqComparator": "A,B,E"}[name]
                                 + "])), read from its instances; Yosys's circuit agrees at 1, 2, 4 cells")
                for part in parts:
                    self.assertTrue(any(line.startswith(f"{part}: is GL's {part} ") and line.endswith("agrees at 1, 2, 4 cells")
                                        for line in trip["lines"]), trip["lines"])
                entries = {e["module"]: e for e in json.loads(Path(trip["report"]).read_text(encoding="utf-8"))["modules"]}
                self.assertEqual(entries[name]["expression"], body_of(name))

    def test_a_structure_over_a_word_its_callee_ties_round_trips(self) -> None:
        trip = self.round_trip("incNot")
        self.assertTrue(trip["passed"], trip["lines"])
        self.assertTrue(trip["lines"][-1].startswith("incNot: is GL's incNot (("), trip["lines"])
        entries = {e["module"]: e for e in json.loads(Path(trip["report"]).read_text(encoding="utf-8"))["modules"]}
        self.assertEqual(entries["incNot"]["expression"], INC_NOT_BODY)
        self.assertEqual(entries["incNot"]["array"]["facts"], [])
        self.assertNotIn("C_0", (self.root / "design_incNot" / "incNot.sv").read_text(encoding="utf-8")
                         .split("module incNot")[1])

    def test_mutated_wiring_circuits_fail_the_round_trip(self) -> None:
        mutants = {
            "read_shifted_left": ("shiftLeft", "assign S[i + k] = A[i];", "assign S[i + k] = A[i + k];"),
            "read_shifted_right": ("shiftRight", "assign R[j - k] = A[j];", "assign R[j - k] = A[j - k];"),
            "condition_changed": ("shiftLeft", "if (i + k <= n) begin", "if (i + k < n) begin"),
            "offset_changed": ("shiftRight", "if (n < i + k && i <= n) begin", "if (n < i - k && i <= n) begin"),
            "targets_swapped": ("shiftLeft", None, None),
        }
        for label, (name, old, new) in mutants.items():
            with self.subTest(mutant=label):
                design = self.root / f"mutant_{label}"
                design.mkdir()
                line, compiled = self.hardware.compile_design(self.mpls, name, design)
                self.assertTrue(compiled, line)
                sv = design / f"{name}.sv"
                text = sv.read_text(encoding="utf-8")
                if old is None:
                    old_text = "assign S[i] = 1'b0;"
                    self.assertEqual(text.count(old_text), 1)
                    self.assertEqual(text.count("assign S[i + k] = A[i];"), 1)
                    text = text.replace(old_text, "@").replace("assign S[i + k] = A[i];", "assign S[i] = A[i];") \
                        .replace("@", "assign S[i + k] = 1'b0;")
                else:
                    self.assertEqual(text.count(old), 1, old)
                    text = text.replace(old, new)
                sv.write_text(text, encoding="utf-8")
                trip = rc.round_trip_design(sv, name, self.mpls, self.root / f"out_mutant_{label}", SUITE, EXECUTABLE)
                self.assertFalse(trip["passed"], trip["lines"])
                if label == "targets_swapped":
                    self.assertRegex(trip["lines"][0], r"^shiftLeft: the round trip cannot read the circuit: shiftLeft: "
                                                       r"(two loops set S\[\d\] at|a loop sets S\[\d\] at .*outside the word)")
                else:
                    self.assertTrue(trip["lines"][-1].startswith(f"{name}: is NOT GL's {name}: GL reads it as "),
                                    trip["lines"])

    def test_the_shifts_and_the_barrel_shifter_stage_round_trip(self) -> None:
        shifts = "Yosys's circuit agrees at 1, 2, 4 cells, each with the shift amounts 0, 1, 2, 5"
        for name, read in (("shiftLeft", "its clauses"), ("shiftRight", "its clauses"), ("bsStage", "its instances")):
            with self.subTest(name=name):
                trip = self.round_trip(name)
                self.assertTrue(trip["passed"], trip["lines"])
                self.assertTrue(trip["lines"][-1].startswith(f"{name}: is GL's {name} (("), trip["lines"])
                self.assertTrue(trip["lines"][-1].endswith(f", read from {read}; {shifts}"), trip["lines"])
                entries = {e["module"]: e for e in json.loads(Path(trip["report"]).read_text(encoding="utf-8"))["modules"]}
                self.assertEqual(entries[name]["expression"], body_of(name))
                self.assertEqual(entries[name]["array"]["shifts_checked"], [0, 1, 2, 5])
                self.assertEqual(entries[name]["array"]["points_checked"],
                                 [[cells, shift] for cells in (1, 2, 4) for shift in (0, 1, 2, 5)])
        self.assertTrue(any(line.startswith("shiftLeft: is GL's shiftLeft ") and line.endswith(shifts)
                            for line in trip["lines"]), trip["lines"])


# Ladder 2's NOT word and subtractor as the compiler emits them; the subtractor is a structure of arrays.
NOT_WORD = (HEAD.format(name="notWord", ports="    input  logic [n:0] A,\n    output logic [n:0] B")
            + "    for (genvar i = 0; i <= n; i++) begin : gen_notGate\n"
              "        notGate notGate_1 (.a(A[i]), .c(B[i]));\n    end\nendmodule\n")
SUBTRACTOR = (HEAD.format(name="subtractor", ports="    input  logic [n:0] A,\n    input  logic [n:0] B,\n"
                                                   "    output logic [n+1:1] C,\n    output logic [n:0] D")
              + "    logic [n:0] E;\n\n    notWord #(.n(n)) notWord_1 (.A(B), .B(E));\n"
                "    rippleCarry #(.n(n)) rippleCarry_1 (.A(A), .B(E), .C_0(1'b1), .C(C), .S(D));\nendmodule\n")
NOT_GATE = {"ports": {"a": port("input", 2), "c": port("output", 3)}, "cells": {"n": cell("$_NOT_", A=2, Y=3)}}


def not_word(count: int, first: int = 2, out: int = 20) -> dict:
    """The NOT word of `count` cells as Yosys writes it: A is nets first.., B nets out.."""
    cells = {f"gen_notGate[{k}].notGate_1": cell("notGate", a=first + k, c=out + k) for k in range(count)}
    return {"ports": {"A": word("input", range(first, first + count)), "B": word("output", range(out, out + count))},
            "cells": cells}


def subtractor(count: int) -> dict:
    """The subtractor of `count` cells: A nets 100.., B nets 200.., C (from 1) 300.., D 400.., the inner E 500.."""
    span = lambda start: list(range(start, start + count))  # noqa: E731
    return {"ports": {"A": word("input", span(100)), "B": word("input", span(200)), "C": word("output", span(300), 1),
                      "D": word("output", span(400))},
            "cells": {"notWord_1": {"hide_name": 0, "type": "notWord", "parameters": {}, "attributes": {},
                                    "connections": {"A": span(200), "B": span(500)}},
                      "rippleCarry_1": {"hide_name": 0, "type": "rippleCarry", "parameters": {}, "attributes": {},
                                        "connections": {"A": span(100), "B": span(500), "C_0": ["1"], "C": span(300),
                                                        "S": span(400)}}}}


class StructureOfArraysTest(unittest.TestCase):
    """A structure of arrays read from its source, stated over its callees, checked against Yosys's circuit."""

    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="gl_revc_soa_"))
        self.source = read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)),
                                  GATES_SV + EMITTED.split("// rippleCarry.mpl")[1].split("\n", 1)[1] + NOT_WORD + SUBTRACTOR)
        self.modules = rc.load_circuit(write_circuit(self.folder, dict(
            BIT_MODULES, notGate=NOT_GATE, notWord=not_word(4, 200, 500), rippleCarry=ripple(4), subtractor=subtractor(4))))

    def test_the_source_reads_the_structure_its_inner_word_and_its_instances(self) -> None:
        read = self.source["subtractor"]
        self.assertIsInstance(read, rc.SourceStructure)
        self.assertEqual((read.parameter, read.shift, read.order, read.bits), ("n", None, ["A", "B", "C", "D"], {}))
        self.assertEqual({name: (w.direction, w.high, w.low) for name, w in read.words.items()},
                         {"A": ("input", 0, 0), "B": ("input", 0, 0), "C": ("output", 1, 1), "D": ("output", 0, 0),
                          "E": ("inner", 0, 0)})
        self.assertEqual([(i.callee, i.name, i.parameters, i.pins) for i in read.instances],
                         [("notWord", "notWord_1", {"n": "n"}, {"A": ("name", "B"), "B": ("name", "E")}),
                          ("rippleCarry", "rippleCarry_1", {"n": "n"},
                           {"A": ("name", "A"), "B": ("name", "E"), "C_0": ("const", "i1"), "C": ("name", "C"),
                            "S": ("name", "D")})])
        self.assertIsInstance(self.source["rippleCarry"], rc.SourceArray)

    def test_the_statement_of_the_subtractor_is_its_mpl(self) -> None:
        items = {item.module.name: item for item in rc.recover(self.modules, "subtractor", self.source)}
        item = items["subtractor"]
        self.assertEqual((item.kind, item.top, item.shift, item.cells), ("array_structure", "n", None, 4))
        self.assertEqual(item.parameters, ["N", "s", "+", "i0", "i1", "n", "A", "B", "C", "D"])
        self.assertEqual([(w.port, w.name, w.long, w.direction) for w in item.array.words],
                         [("A", "A", False, "input"), ("B", "B", False, "input"), ("C", "C", True, "output"),
                          ("D", "D", False, "output"), ("E", "E", False, "inner")])
        self.assertEqual(item.array.facts, [(("zero",), "i1", "C")])
        self.assertEqual(rc.port_roles(item), {"A": ("word", "A", "whole"), "B": ("word", "B", "whole"),
                                               "C": ("word", "C", "rest"), "D": ("word", "D", "whole")})
        self.assertEqual(rc.port_roles(items["rippleCarry"])["C_0"], ("word", "C", "zero"))
        items["notWord"].compact = "(notWord[N,+,i0,i1,n,A,B])"
        items["rippleCarry"].compact = RIPPLE_COMPACT
        self.assertEqual(rc.structure_body(item.array, items, "n"), body_of("subtractor"))
        self.assertEqual(self.source["subtractor"].checked, [4])

    def test_yosys_circuit_is_checked_against_the_instances(self) -> None:
        def differs(pattern: str, circuit: dict) -> None:
            modules = rc.load_circuit(write_circuit(self.folder, dict(BIT_MODULES, subtractor=circuit)))
            with self.assertRaisesRegex(AssertionError, pattern):
                rc.structure_instance(self.source["subtractor"], modules["subtractor"], modules)

        self.assertEqual(rc.structure_instance(self.source["subtractor"], self.modules["subtractor"], self.modules), 3)
        open_carry = subtractor(3)
        open_carry["cells"]["rippleCarry_1"]["connections"]["C_0"] = ["0"]
        differs("no cell of rippleCarry meets the instance rippleCarry_1", open_carry)
        crossed = subtractor(3)
        crossed["cells"]["notWord_1"]["connections"]["A"] = list(range(100, 103))
        differs("no cell of notWord meets the instance notWord_1", crossed)
        other = subtractor(3)
        other["cells"]["notWord_1"]["type"] = "rippleCarry"
        differs("its cells are", other)

    def test_yosys_names_a_parametrized_module_by_its_source(self) -> None:
        paramod = "$paramod\\notWord\\n=s32'00000000000000000000000000000011"
        paramod2 = "$paramod\\notWord\\n=s32'00000000000000000000000000000001"
        circuit = dict(BIT_MODULES, notGate=NOT_GATE,
                       **{paramod: dict(not_word(4), attributes={"hdlname": "notWord"},
                                        parameter_default_values={"n": format(3, "032b")})},
                       top={"ports": {"X": word("input", [2, 3, 4, 5]), "Y": word("output", [6, 7, 8, 9])},
                            "cells": {"u": {"hide_name": 0, "type": paramod, "parameters": {}, "attributes": {},
                                            "connections": {"A": [2, 3, 4, 5], "B": [6, 7, 8, 9]}}}})
        modules = rc.load_circuit(write_circuit(self.folder, circuit))
        self.assertIn("notWord", modules)
        self.assertNotIn(paramod, modules)
        self.assertEqual(modules["top"].cells[0].type, "notWord")
        self.assertEqual(modules["top"].cells[0].callee_parameters, {"n": 3})
        self.assertEqual(len(modules["notWord"].all_elaborations()), 1)
        twice = dict(circuit, **{paramod2: dict(not_word(2), attributes={"hdlname": "notWord"},
                                                parameter_default_values={"n": format(1, "032b")})})
        grouped = rc.load_circuit(write_circuit(self.folder, twice))
        self.assertEqual(len(grouped["notWord"].all_elaborations()), 2)
        self.assertEqual([len(m.ports[0].bits) for m in grouped["notWord"].all_elaborations()], [4, 2])
        # check_circuit checks every elaboration of a multi-$paramod source module.
        source = read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)), GATES_SV + NOT_WORD)
        rc.check_circuit(source, grouped)
        self.assertEqual(source["notWord"].checked, [4, 2])
        # Without source, a module elaborated twice with two parameter values is still refused in recover.
        with self.assertRaisesRegex(rc.Unsupported, "notWord: elaborated twice in one circuit"):
            rc.recover(grouped, "notWord", None)

    def test_sources_that_are_no_structure_of_arrays_are_defined_results(self) -> None:
        def refused(pattern: str, text: str) -> None:
            with self.assertRaisesRegex(rc.Unsupported, pattern):
                read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)), text)

        refused("the parameter \\.n\\(k\\) is not passed on by name as a parameter of the module",
                SUBTRACTOR.replace("notWord #(.n(n))", "notWord #(.n(k))"))
        refused(r"the connection \.A\(B\[0\]\) is no port or inner word of subtractor, whole",
                SUBTRACTOR.replace(".A(B)", ".A(B[0])"))
        refused("the word ranges name \\['k', 'n'\\]; a structure of arrays has one top index",
                SUBTRACTOR.replace("parameter int n = 0", "parameter int n = 0,\n    parameter int k = 0")
                .replace("logic [n:0] E;", "logic [k:0] E;"))
        refused("is not read in a structure of arrays", SUBTRACTOR.replace("    logic [n:0] E;", "    assign D = A;\n    logic [n:0] E;"))

    def test_structure_definition_names_the_roles_through_its_callees(self) -> None:
        known = {name: (split_mpl_definition((DEFINITIONS / f"{name}.mpl").read_text(encoding="utf-8"), name)[0],
                        rc.array_definition(split_mpl_definition((DEFINITIONS / f"{name}.mpl").read_text(encoding="utf-8"),
                                                                 name)[0], body_of(name)))
                 for name in ("notWord", "rippleCarry", "halfAdderChain", "xnorWord", "andChain")}
        params = lambda name: split_mpl_definition((DEFINITIONS / f"{name}.mpl").read_text(encoding="utf-8"), name)[0]  # noqa: E731
        self.assertEqual(rc.structure_definition(params("subtractor"), body_of("subtractor"), known),
                         {"set": "N", "plus": "+", "successor": "s", "top": "n", "shift": None,
                          "words": ["A", "B", "C", "D"], "bits": [], "ports": ["A", "B", "C", "D"]})
        self.assertEqual(rc.structure_definition(params("eqComparator"), body_of("eqComparator"), known)["ports"],
                         ["A", "B", "E"])
        self.assertEqual(rc.structure_definition(params("incrementer"), body_of("incrementer"), known)["top"], "n")
        self.assertIsNone(rc.structure_definition(params("muxCell"), body_of("muxCell"), known))
        self.assertIsNone(rc.structure_definition(params("subtractor"), body_of("subtractor"), {}))
        self.assertIsNone(rc.structure_definition(params("subtractor"), body_of("subtractor").replace("(in2[i0,i1,C])",
                                                                                                    "(in2[n,i1,C])"), known))


# Ladder 2's shifts as the compiler emits them: wiring arrays with the top index n and the shift amount k.
SHIFT_HEAD = "module {name} #(\n    parameter int n = 0,\n    parameter int k = 0\n) (\n{ports}\n);\n"
SHIFT_LEFT = (SHIFT_HEAD.format(name="shiftLeft", ports="    input  logic [n:0] A,\n    output logic [n:0] S")
              + "    for (genvar i = 0; i <= n; i++) begin : gen_S_1\n        if (i < k && i <= n) begin\n"
                "            assign S[i] = 1'b0;\n        end\n    end\n"
                "    for (genvar i = 0; i <= n; i++) begin : gen_S_2\n        if (i + k <= n) begin\n"
                "            assign S[i + k] = A[i];\n        end\n    end\nendmodule\n")
SHIFT_RIGHT = (SHIFT_HEAD.format(name="shiftRight", ports="    input  logic [n:0] A,\n    output logic [n:0] R")
               + "    for (genvar i = 0; i <= n; i++) begin : gen_R_1\n        if (n < i + k && i <= n) begin\n"
                 "            assign R[i] = 1'b0;\n        end\n    end\n"
                 "    for (genvar j = 0; j <= n; j++) begin : gen_R_2\n        if (k <= j) begin\n"
                 "            assign R[j - k] = A[j];\n        end\n    end\nendmodule\n")


def shift_left(count: int, k: int) -> dict:
    """The left shift of `count` elements by `k` as Yosys writes it: A nets 2.., S constants and A's nets, no cell."""
    a = list(range(2, 2 + count))
    return {"ports": {"A": word("input", a), "S": word("output", ["0" if i < k else a[i - k] for i in range(count)])},
            "cells": {}, "parameter_default_values": {"n": format(count - 1, "032b"), "k": format(k, "032b")}}


class WiringTest(unittest.TestCase):
    """A wiring array read from its source, stated as its clauses, checked against Yosys's circuit."""

    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="gl_revc_wiring_"))
        self.source = read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)), SHIFT_LEFT + SHIFT_RIGHT)

    def test_the_source_reads_the_clauses_of_both_shifts(self) -> None:
        left = self.source["shiftLeft"]
        self.assertIsInstance(left, rc.SourceWiring)
        self.assertEqual((left.parameter, left.shift, left.order), ("n", "k", ["A", "S"]))
        self.assertEqual(left.clauses, [
            rc.SourceClause("i", [(("loop", 0), "<", ("param", "k")), (("loop", 0), "<=", ("param", "n"))],
                            ("S", ("loop", 0)), ("const", "i0")),
            rc.SourceClause("i", [(("loop", 1), "<=", ("param", "n"))], ("S", ("loop", 1)), ("word", "A", ("loop", 0)))])
        self.assertEqual(self.source["shiftRight"].clauses[1],
                         rc.SourceClause("j", [(("param", "k"), "<=", ("loop", 0))], ("R", ("loop", -1)),
                                         ("word", "A", ("loop", 0))))

    def test_the_statements_of_the_shifts_are_their_mpls(self) -> None:
        modules = rc.load_circuit(write_circuit(self.folder, {"shiftLeft": shift_left(4, 1)}))
        item = rc.recover(modules, "shiftLeft", self.source)[-1]
        self.assertEqual((item.kind, item.top, item.shift, item.cells), ("wiring", "n", "k", 4))
        self.assertEqual(item.parameters, ["N", "s", "+", "i0", "i1", "n", "k", "A", "S"])
        self.assertEqual(rc.wiring_body(item.array, "n"), body_of("shiftLeft"))
        self.assertEqual((self.source["shiftLeft"].checked, self.source["shiftLeft"].shifts), ([4], [1]))
        self.assertEqual(rc.port_roles(item), {"A": ("word", "A", "whole"), "S": ("word", "S", "whole")})
        right = rc.wiring_statement(self.source["shiftRight"], {"A": "A", "R": "R"}, "n", "k")
        self.assertEqual(rc.wiring_body(right, "n"), body_of("shiftRight"))
        self.assertEqual(rc.wiring_clause_text(self.source["shiftLeft"].clauses[0], {"A": "B", "S": "T"},
                                               {"n": "m", "k": "d"}, "d"),
                         "(>[i](strictOrder[N,+,i,d])(>[](preorder[N,+,i,m])(in2[i,i0,T])))")

    def test_yosys_circuit_is_checked_against_the_clauses_at_every_shift_amount(self) -> None:
        def check(circuit: dict) -> int:
            modules = rc.load_circuit(write_circuit(self.folder, {"shiftLeft": circuit}))
            return rc.wiring_instance(self.source["shiftLeft"], modules["shiftLeft"], modules)

        for k in range(6):
            self.assertEqual(check(shift_left(4, k)), 3)
        self.assertEqual(check(shift_left(1, 1)), 0)
        self.assertEqual(self.source["shiftLeft"].shifts, [0, 1, 2, 3, 4, 5, 1])
        wrong = shift_left(4, 1)
        wrong["ports"]["S"]["bits"][0] = "1"
        with self.assertRaisesRegex(AssertionError, r"S\[0\] is '1', the loops say '0'"):
            check(wrong)
        crossed = shift_left(4, 1)
        crossed["ports"]["S"]["bits"][1:3] = crossed["ports"]["S"]["bits"][2:0:-1]
        with self.assertRaisesRegex(AssertionError, r"S\[1\] is 3, the loops say 2"):
            check(crossed)
        gated = dict(shift_left(4, 1), cells={"g": cell("$_NOT_", A=2, Y=9)})
        with self.assertRaisesRegex(AssertionError, "it has cells"):
            check(gated)
        merged = shift_left(4, 1)
        merged["ports"]["A"]["bits"][3] = 2
        with self.assertRaisesRegex(AssertionError, "an input word's bit is a constant or another input's net"):
            check(merged)

    def test_sources_that_are_no_wiring_array_are_defined_results(self) -> None:
        def refused(pattern: str, text: str) -> None:
            with self.assertRaisesRegex(rc.Unsupported, pattern):
                read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)), text)

        refused("the condition i\+k!=n is no comparison < or <=", SHIFT_LEFT.replace("i + k <= n", "i + k != n"))
        refused("i\+1 is not the loop index i, i \+ k, i - k, n or k", SHIFT_LEFT.replace("S[i + k] = A[i]", "S[i + 1] = A[i]"))
        refused("sets an element to ~A\[i\], no element of an input word and no bit constant",
                SHIFT_LEFT.replace("= A[i];", "= ~A[i];"))
        refused("the port S is no word \[n:0\]", SHIFT_LEFT.replace("output logic [n:0] S", "output logic [n+1:0] S"))
        refused("sets A\[i\], no element of an output word", SHIFT_LEFT.replace("assign S[i] = 1'b0", "assign A[i] = 1'b0"))

    def test_source_term_wiring_element_source_text_kinds_and_shift_name(self) -> None:
        minus = {"kind": "SubtractExpression", "left": name_node("i"), "operatorToken": "-", "right": name_node("k")}
        self.assertEqual(rc.source_term(name_node("i"), "i", "n", "k", "x"), ("loop", 0))
        self.assertEqual(rc.source_term(plus_node(name_node("k"), name_node("i")), "i", "n", "k", "x"), ("loop", 1))
        self.assertEqual(rc.source_term(minus, "i", "n", "k", "x"), ("loop", -1))
        self.assertEqual(rc.source_term({"kind": "ParenthesizedExpression", "expression": name_node("n")}, "i", "n", "k", "x"),
                         ("param", "n"))
        with self.assertRaisesRegex(rc.Unsupported, "x: i\\+1 is not the loop index i, i \\+ k, i - k, n or k"):
            rc.source_term(plus_node(name_node("i"), number_node("1")), "i", "n", "k", "x")
        with self.assertRaisesRegex(rc.Unsupported, "x: i-k is not the loop index i or n$"):
            rc.source_term(minus, "i", "n", None, "x")
        self.assertEqual(rc.wiring_element(element_node("S", plus_node(name_node("i"), name_node("k"))), "i", "n", "k", "x"),
                         ("S", ("loop", 1)))
        self.assertIsNone(rc.wiring_element(name_node("S"), "i", "n", "k", "x"))
        self.assertEqual(rc.source_text_kinds([{"kind": "A", "x": {"kind": "B", "y": ["t", {"kind": "C"}]}}, "u"]),
                         {"A", "B", "C"})
        self.assertEqual(rc.shift_name({"A": "A"}, "n"), "k")
        self.assertEqual(rc.shift_name({"A": "A", "k": "k"}, "n"), "shift")

    def test_wiring_definition_names_the_shift_amount(self) -> None:
        params = lambda name: split_mpl_definition((DEFINITIONS / f"{name}.mpl").read_text(encoding="utf-8"), name)[0]  # noqa: E731
        self.assertEqual(rc.wiring_definition(params("shiftLeft"), body_of("shiftLeft")),
                         {"successor": None, "shift": "k", "set": "N", "plus": "+", "top": "n", "words": ["A", "S"],
                          "bits": [], "ports": ["A", "S"]})
        self.assertEqual(rc.wiring_definition(params("shiftRight"), body_of("shiftRight"))["ports"], ["A", "R"])
        self.assertIsNone(rc.array_definition(params("shiftLeft"), body_of("shiftLeft")))
        self.assertIsNone(rc.wiring_definition(params("rippleCarry"), body_of("rippleCarry")))
        self.assertIsNone(rc.wiring_definition(params("muxCell"), body_of("muxCell")))
        known = {name: (params(name), rc.array_definition(params(name), body_of(name)) or
                        rc.wiring_definition(params(name), body_of(name))) for name in ("shiftLeft", "muxWord")}
        self.assertEqual(rc.structure_definition(params("bsStage"), body_of("bsStage"), known),
                         {"set": "N", "plus": "+", "successor": None, "top": "n", "shift": "k", "words": ["A", "T"],
                          "bits": ["q"], "ports": ["q", "A", "T"]})


class WiringReadIndexTest(unittest.TestCase):
    """A wiring loop's statement says where it reads; the circuit check, the undriven and the malformed elements."""

    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="gl_revc_read_"))
        self.mutant = read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)),
                                  SHIFT_LEFT.replace("assign S[i + k] = A[i];", "assign S[i + k] = A[i + k];"))["shiftLeft"]
        self.gap = read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)),
                               SHIFT_LEFT.replace("if (i + k <= n)", "if (i + k < n)"))["shiftLeft"]
        self.twice = read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)),
                                 SHIFT_LEFT.replace("if (i < k && i <= n)", "if (i <= k && i <= n)"))["shiftLeft"]

    def check(self, read, circuit: dict) -> int:
        modules = rc.load_circuit(write_circuit(self.folder, {"shiftLeft": circuit}))
        return rc.wiring_instance(read, modules["shiftLeft"], modules)

    def test_a_read_away_from_the_loop_index_is_stated_where_it_reads(self) -> None:
        self.assertEqual(rc.wiring_clause_text(self.mutant.clauses[1], {"A": "A", "S": "S"}, {"n": "n", "k": "k"}, "k"),
                         "(>[i,j](in3[i,k,j,+])(>[a](in2[j,a,A])(>[](preorder[N,+,j,n])(in2[j,a,S]))))")
        self.assertNotEqual(rc.wiring_body(rc.wiring_statement(self.mutant, {"A": "A", "S": "S"}, "n", "k"), "n"),
                            body_of("shiftLeft"))
        right = read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)),
                            SHIFT_RIGHT.replace("= A[j];", "= A[j - k];"))["shiftRight"]
        self.assertEqual(rc.wiring_clause_text(right.clauses[1], {"A": "A", "R": "R"}, {"n": "n", "k": "k"}, "k"),
                         "(>[i,j](in3[i,k,j,+])(>[a](in2[i,a,A])(in2[i,a,R])))")

    def test_the_circuit_check_reads_the_value_at_the_sources_index(self) -> None:
        # The mutant's own circuit at n = 3, k = 1: S = 0, A[2], A[3], A[4 is outside]; with the right shift's nets it fails.
        mutant = {"ports": {"A": word("input", [2, 3, 4, 5]), "S": word("output", ["0", 3, 4, 5])}, "cells": {},
                  "parameter_default_values": {"n": format(3, "032b"), "k": format(1, "032b")}}
        self.assertEqual(self.check(self.mutant, mutant), 3)
        with self.assertRaisesRegex(AssertionError, r"S\[1\] is 2, the loops say 3"):
            self.check(self.mutant, shift_left(4, 1))

    def test_an_element_no_loop_sets_must_be_an_undriven_net(self) -> None:
        undriven = shift_left(4, 1)
        undriven["ports"]["S"]["bits"][3] = 9
        self.assertEqual(self.check(self.gap, undriven), 3)
        with self.assertRaisesRegex(AssertionError, r"no loop sets S\[3\] at n = 3, k = 1, yet it is 4, not an undriven net"):
            self.check(self.gap, shift_left(4, 1))

    def test_a_source_that_drives_an_element_twice_or_outside_its_word_is_unsupported(self) -> None:
        with self.assertRaisesRegex(rc.Unsupported, r"shiftLeft: two loops set S\[1\] at n = 3, k = 1; an element has one "
                                                    r"driver"):
            self.check(self.twice, shift_left(4, 1))
        outside = read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)),
                              SHIFT_LEFT.replace("if (i + k <= n) begin", "if (i <= n) begin"))["shiftLeft"]
        with self.assertRaisesRegex(rc.Unsupported, r"shiftLeft: a loop sets S\[4\] at n = 3, k = 1, outside the word"):
            self.check(outside, shift_left(4, 1))

    def test_check_circuit_checks_every_module_of_words_the_circuit_holds(self) -> None:
        source = read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=self.folder)), SHIFT_LEFT + SHIFT_RIGHT)
        modules = rc.load_circuit(write_circuit(self.folder, {"shiftLeft": shift_left(2, 1)}))
        rc.check_circuit(source, modules)
        self.assertEqual((source["shiftLeft"].checked, source["shiftLeft"].shifts, source["shiftRight"].checked), ([2], [1], []))
        wrong = shift_left(2, 1)
        wrong["ports"]["S"]["bits"][0] = "1"
        with self.assertRaisesRegex(AssertionError, r"S\[0\] is '1', the loops say '0'"):
            rc.check_circuit(source, rc.load_circuit(write_circuit(self.folder, {"shiftLeft": wrong})))


class NamedDefinitionsTest(unittest.TestCase):
    """The MPLs the reverse compiler writes by name must mean in the folder what it writes them for."""

    def test_the_named_definitions_are_the_folders_today(self) -> None:
        for name, (parameters, body) in rc.NAMED_DEFINITIONS.items():
            with self.subTest(name=name):
                own_parameters, own_body = split_mpl_definition((DEFINITIONS / f"{name}.mpl").read_text(encoding="utf-8"),
                                                                name)
                self.assertEqual((own_parameters, re.sub(r"\s+", "", own_body)), (parameters, body))
        rc.check_named_definitions(DEFINITIONS, list(rc.NAMED_DEFINITIONS))

    def test_a_folder_that_defines_one_otherwise_or_lacks_it_is_unsupported(self) -> None:
        changed = {"sequence": "(sequence[N,+,n,seq,m]) :=\n!(>[I](interval[N,+,n,m,I])!(fXY[seq,I,N]))\n",
                   "strictOrder": "(strictOrder[N,+,n,m]) :=\n(preorder[N,+,n,m])\n",
                   "preorder": "(preorder[N,+,n,m]) :=\n!(>[p](in[p,N])!(in3[m,p,n,+]))\n"}
        for name, text in changed.items():
            with self.subTest(name=name):
                folder = Path(tempfile.mkdtemp(prefix="gl_revc_named_"))
                (folder / f"{name}.mpl").write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(rc.Unsupported, rf"^{name}: the MPL folder defines \({re.escape(name)}\["
                                                            rf".*; the reverse compiler writes {name} with the meaning"):
                    rc.check_named_definitions(folder, [name])
        with self.assertRaisesRegex(rc.Unsupported, "preorder: the MPL folder has no preorder.mpl"):
            rc.check_named_definitions(Path(tempfile.mkdtemp(prefix="gl_revc_named_")), ["preorder"])


class StructureDirectTest(unittest.TestCase):
    """source_structure and structure_statement called directly."""

    def test_source_structure_reads_one_module_of_the_syntax_tree(self) -> None:
        folder = Path(tempfile.mkdtemp(prefix="gl_revc_direct_"))
        design = folder / "design.sv"
        design.write_text(NOT_WORD + SUBTRACTOR, encoding="utf-8")
        tree = rc.source_tree(design, folder / "source", SUITE)
        module = next(member for unit in tree["syntaxTrees"] for member in unit["root"]["members"]
                      if isinstance(member, dict) and member.get("kind") == "ModuleDeclaration"
                      and member["header"]["name"] == "subtractor")
        read = rc.source_structure(module)
        self.assertEqual((read.module, read.parameter, read.shift, read.order), ("subtractor", "n", None, ["A", "B", "C", "D"]))
        self.assertEqual([(i.callee, i.name) for i in read.instances], [("notWord", "notWord_1"), ("rippleCarry", "rippleCarry_1")])

    def test_structure_statement_maps_each_instance_onto_its_callee(self) -> None:
        folder = Path(tempfile.mkdtemp(prefix="gl_revc_direct_"))
        source = read_source(Path(tempfile.mkdtemp(prefix="gl_revc_sv_", dir=folder)),
                             GATES_SV + EMITTED.split("// rippleCarry.mpl")[1].split("\n", 1)[1] + NOT_WORD + SUBTRACTOR)
        modules = rc.load_circuit(write_circuit(folder, dict(
            BIT_MODULES, notGate=NOT_GATE, notWord=not_word(4, 200, 500), rippleCarry=ripple(4), subtractor=subtractor(4))))
        items = {item.module.name: item for item in rc.recover(modules, "rippleCarry", source)}
        items.update({item.module.name: item for item in rc.recover(modules, "notWord", source)})
        net = rc.structure_statement(source["subtractor"], {"A": "A", "B": "B", "C": "C", "D": "D"}, "n", None, items)
        self.assertEqual([(a.callee, a.drives, a.reads) for a in net.applications],
                         [("notWord", ["E"], []), ("rippleCarry", [], ["E"])])
        self.assertEqual(net.applications[1].variables["C"], "C")
        self.assertEqual(net.facts, [(("zero",), "i1", "C")])
        with self.assertRaisesRegex(rc.Unsupported, "the instance notWord_1 of notWord is no module of words"):
            rc.structure_statement(source["subtractor"], {"A": "A", "B": "B", "C": "C", "D": "D"}, "n", None,
                                   {"rippleCarry": items["rippleCarry"]})


class LadderThreeDirectTest(unittest.TestCase):
    """Direct unit tests for HWD ladder 3 reverse-compiler helpers: guarded arrays, untyped words, and prefix structures."""

    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="gl_revc_l3_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_source_header_parameters_unwrap_and_parse_mod_zero(self) -> None:
        header = {"parameters": {"declarations": [
            {"declarators": [{"name": "n", "initializer": {"expr": number_node("0")}},
                             {"name": "k", "initializer": {"expr": number_node("1")}}]}]}}
        self.assertEqual(rc.source_header_parameters(header, "m"), [("n", 0), ("k", 1)])
        bad_header = {"parameters": {"declarations": [
            {"declarators": [{"name": "k", "initializer": {"expr": name_node("n")}}]}]}}
        with self.assertRaisesRegex(rc.Unsupported, "is not an integer literal"):
            rc.source_header_parameters(bad_header, "m")
        wrapped = {"kind": "ParenthesizedExpression", "expression": name_node("i")}
        self.assertEqual(rc._unwrap_source_node(wrapped), name_node("i"))
        div_node = {"kind": "EqualityExpression",
                    "left": {"kind": "ModExpression", "left": name_node("i"), "right": name_node("e")},
                    "right": number_node("0")}
        self.assertEqual(rc._parse_mod_zero(div_node, "i", ["k", "e"]), ("div", None, "e"))
        lower_node = {"kind": "EqualityExpression",
                      "left": {"kind": "ModExpression",
                               "left": {"kind": "SubtractExpression", "left": name_node("i"), "right": name_node("k")},
                               "right": name_node("e")},
                      "right": number_node("0")}
        self.assertEqual(rc._parse_mod_zero(lower_node, "i", ["k", "e"]), ("lower_div_mod", "k", "e"))
        self.assertIsNone(rc._parse_mod_zero(name_node("i"), "i", ["k", "e"]))
        self.assertEqual(rc.modulus_name({"X": "X"}, "n", "k"), "e")
        self.assertEqual(rc.modulus_name({"e": "e"}, "n", "k"), "mod")

    def test_untyped_forms_and_sum_word_array_definition(self) -> None:
        params, body = split_mpl_definition((DEFINITIONS / "sumWord.mpl").read_text(encoding="utf-8"), "sumWord")
        roles = rc.array_definition(params, re.sub(r"\s+", "", body))
        self.assertEqual(roles, {"successor": None, "shift": None, "set": "N", "plus": "+", "top": "n",
                                 "words": ["A", "B", "C", "T"], "bits": [], "ports": ["A", "B", "C", "T"]})
        net = rc.ArrayNet("sumBit", [rc.ArrayWord("A", "A", False, 0, "input"),
                                     rc.ArrayWord("B", "B", False, 1, "input"),
                                     rc.ArrayWord("C", "C", False, 2, "input"),
                                     rc.ArrayWord("T", "T", False, 3, "output")], {})
        self.assertEqual(rc.untyped_forms(net), [frozenset(), frozenset({"A"}), frozenset({"B"}), frozenset({"C"})])
        net_with_witness = rc.ArrayNet("sumBit", net.words, {}, witness="C")
        self.assertEqual(rc.untyped_forms(net_with_witness), [frozenset()])

    def test_guarded_array_definition_and_structure_definition_on_ladder3(self) -> None:
        def load_mpl(name: str):
            params, body = split_mpl_definition((DEFINITIONS / f"{name}.mpl").read_text(encoding="utf-8"), name)
            return params, re.sub(r"\s+", "", body)

        self.assertEqual(rc.guarded_array_definition(*load_mpl("prefixLevel")),
                         {"successor": None, "shift": "k", "set": "N", "plus": "+", "top": "n",
                          "words": ["X", "Z", "H", "Q"], "bits": [], "ports": ["X", "Z", "H", "Q"]})
        self.assertEqual(rc.guarded_array_definition(*load_mpl("classLevel")),
                         {"successor": None, "shift": "k", "set": "N", "plus": "+", "top": "n",
                          "multiply": "*", "modulus": "e",
                          "words": ["X", "Z", "H", "Q"], "bits": [], "ports": ["X", "Z", "H", "Q"]})
        self.assertEqual(rc.guarded_array_definition(*load_mpl("downLevel")),
                         {"successor": None, "shift": "k", "set": "N", "plus": "+", "top": "n",
                          "multiply": "*", "modulus": "e",
                          "words": ["X", "Z", "G", "H"], "bits": [], "ports": ["X", "Z", "G", "H"]})
        self.assertIsNone(rc.guarded_array_definition(*load_mpl("rippleCarry")))
        self.assertIsNone(rc.guarded_array_definition(*load_mpl("shiftLeft")))
        self.assertIsNone(rc.guarded_array_definition(*load_mpl("loCell")))

        known = {}
        for name in ("generateWord", "propagateWord", "sumWord"):
            p, b = load_mpl(name)
            known[name] = (p, rc.array_definition(p, b))
        for name in ("prefixLevel", "classLevel", "downLevel"):
            p, b = load_mpl(name)
            known[name] = (p, rc.guarded_array_definition(p, b))
        for name in ("ks1", "ks2", "ks3", "ksAdder3", "bk1", "bk2", "bk3", "bkAdder3"):
            p, b = load_mpl(name)
            roles = rc.structure_definition(p, b, known)
            self.assertIsNotNone(roles, name)
            known[name] = (p, roles)
        self.assertEqual(known["ks1"][1]["computed"], "e")
        self.assertEqual(known["ksAdder3"][1]["ports"], ["A", "B", "c", "H", "T"])
        self.assertEqual(known["bk1"][1]["computed"], "t")
        self.assertEqual(known["bk2"][1]["multiply"], "*")
        self.assertEqual(known["bkAdder3"][1]["ports"], ["A", "B", "c", "H", "T"])

    def test_guarded_array_source_statement_helpers_bodies_and_instance(self) -> None:
        from configurator import hardware
        design = self.folder / "design"
        design.mkdir()
        line, compiled = hardware.compile_design(DEFINITIONS, "downLevel", design)
        self.assertTrue(compiled, line)
        tree = rc.source_tree(design / "downLevel.sv", self.folder / "src", SUITE)
        mod_node = next(m for u in tree["syntaxTrees"] for m in u["root"]["members"]
                        if isinstance(m, dict) and m.get("kind") == "ModuleDeclaration" and m["header"]["name"] == "downLevel")
        ga = rc.source_guarded_array(mod_node)
        self.assertEqual((ga.module, ga.parameter, ga.shift, ga.modulus, ga.shift_default), ("downLevel", "n", "k", "e", 1))
        self.assertEqual(len(ga.clauses), 2)
        self.assertEqual(ga.clauses[0].conditions, [rc.SourceGuardedCondition("div", modulus="e")])
        self.assertEqual(ga.clauses[1].conditions, [rc.SourceGuardedCondition("lower_div", shift="k", modulus="e")])
        # Guarded array without k <= i before ((i - k) % e) == 0 is refused.
        bad_sv = (design / "downLevel.sv").read_text(encoding="utf-8").replace(
            "(k <= i) && (((i - k) % e) == 0)", "(((i - k) % e) == 0)")
        bad_dir = self.folder / "bad_ga"
        bad_dir.mkdir()
        with self.assertRaisesRegex(rc.Unsupported, "requires k <= i"):
            read_source(bad_dir, bad_sv)
        # Check guarded_array_statement, guarded_array_helper_bodies, guarded_array_bodies, guarded_array_instance.
        circuit_path = rc.circuit_from_sv(design / "downLevel.sv", "downLevel", self.folder / "circ", SUITE,
                                          {"n": 3, "k": 1, "e": 2})
        modules = rc.load_circuit(circuit_path)
        self.assertEqual(rc.guarded_array_instance(ga, modules["downLevel"], modules), 3)
        self.assertEqual((ga.checked, ga.shifts, ga.moduli), ([4], [1], [2]))
        net = rc.guarded_array_statement(ga, {"X": "X", "Z": "Z", "G": "G", "H": "H"}, "n", "k", "e")
        self.assertTrue(net.uses_multiply and net.uses_lower_div)
        carry_item = rc.Recovered(modules["carryCell"], "netlist", rc.variable_names(modules["carryCell"]),
                                  compact="(carryCell[i0,i1,g,p,c,y])")
        idx_var, out_pairs, cands = rc.guarded_array_helper_bodies(net, 1, {"carryCell": carry_item})
        self.assertEqual((idx_var, out_pairs, len(cands)), ("i", [("H", "h")], 2))
        self.assertIn("(preorder[N,*,e,l])", cands[1])
        bodies = rc.guarded_array_bodies(net, "n", {1: (idx_var, out_pairs, "(finCell[N,i0,i1,+,*,k,e,i,X,Z,G,h])")})
        self.assertEqual(len(bodies), 3)
        self.assertEqual(bodies[1], body_of("downLevel"))
        # Broken circuit fails guarded_array_instance.
        broken = json.loads(circuit_path.read_text(encoding="utf-8"))
        broken["modules"]["downLevel"]["ports"]["H"]["bits"][0] = 999
        broken_path = self.folder / "broken.json"
        broken_path.write_text(json.dumps(broken), encoding="utf-8")
        with self.assertRaisesRegex(AssertionError, r"H\[0\] is 999"):
            rc.guarded_array_instance(ga, rc.load_circuit(broken_path)["downLevel"], rc.load_circuit(broken_path))


class LadderThreeRoundTripTest(unittest.TestCase):
    """All 28 circuits introduced in HWD ladder 3 forward-compile and reverse-compile with exact identity, and mutants fail."""

    HWD3_CIRCUITS = (
        "carryCell", "sumBit", "generateWord", "propagateWord", "sumWord",
        "prefixLevel", "classLevel", "downLevel",
        "ks1", "ks2", "ks3", "ks4", "ks5", "ks6",
        "ksAdder3", "ksAdder4", "ksAdder5", "ksAdder6",
        "bk1", "bk2", "bk3", "bk4", "bk5", "bk6",
        "bkAdder3", "bkAdder4", "bkAdder5", "bkAdder6",
    )

    @classmethod
    def setUpClass(cls) -> None:
        from configurator import hardware
        cls.hardware = hardware
        cls.root = Path(tempfile.mkdtemp(prefix="gl_revc_l3_rt_"))
        cls.config_dir = cls.root / "shared_config"
        cls.config_dir.mkdir()
        cls.tag = rc.folder_batch(DEFINITIONS, list(cls.HWD3_CIRCUITS), cls.config_dir)
        cls.definitions = rc.definition_compacts(EXECUTABLE, rc.PROJECT_ROOT, cls.config_dir, cls.tag, None,
                                                 DEFINITIONS, cls.root / "shared_defs")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_all_twenty_eight_ladder_three_circuits_round_trip_with_exact_identity(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        def check_one(name: str):
            design = self.root / f"design_{name}"
            design.mkdir()
            line, compiled = self.hardware.compile_design(DEFINITIONS, name, design)
            if not compiled:
                return name, False, [line]
            trip = rc.round_trip_design(design / f"{name}.sv", name, DEFINITIONS, self.root / f"out_{name}",
                                        SUITE, EXECUTABLE, config_dir=self.config_dir, tag=self.tag,
                                        definitions=self.definitions)
            return name, trip["passed"], trip["lines"]

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(check_one, self.HWD3_CIRCUITS))
        for name, passed, lines in results:
            with self.subTest(circuit=name):
                self.assertTrue(passed, f"{name}: {lines}")

    def test_mutated_ladder_three_circuits_fail_round_trip(self) -> None:
        mutants = {
            "sumWord_wrong_carry_pin": ("sumWord", ".c(C[i])", ".c(A[i])"),
            "prefixLevel_overlap_guard": ("prefixLevel", "if (i < k) begin", "if (i <= k) begin"),
            "downLevel_wrong_pass_word": ("downLevel", "assign H[i] = G[i];", "assign H[i] = X[i];"),
            "ks2_wrong_stride_const": ("ks2", "localparam int d = 2;", "localparam int d = 4;"),
            "bkAdder3_wrong_init_carry": ("bkAdder3", "assign V[0] = 1'b0;", "assign V[0] = 1'b1;"),
        }
        for label, (name, old, new) in mutants.items():
            with self.subTest(mutant=label):
                design = self.root / f"mutant_{label}"
                design.mkdir()
                line, compiled = self.hardware.compile_design(DEFINITIONS, name, design)
                self.assertTrue(compiled, line)
                sv = design / f"{name}.sv"
                text = sv.read_text(encoding="utf-8")
                self.assertGreaterEqual(text.count(old), 1, old)
                sv.write_text(text.replace(old, new, 1), encoding="utf-8")
                trip = rc.round_trip_design(sv, name, DEFINITIONS, self.root / f"out_mutant_{label}",
                                            SUITE, EXECUTABLE, config_dir=self.config_dir, tag=self.tag,
                                            definitions=self.definitions)
                self.assertFalse(trip["passed"], f"{label} unexpectedly passed: {trip['lines']}")

    def test_cell_compacts_and_batched_reverse_compile_handle_dual_gate_aliases(self) -> None:
        """`cell_compacts`, `prepare_round_trip_design` and `reverse_compile_recovered` round-trip dual-gate arrays together."""
        dummy_mod = rc.CircuitModule("mystery", [rc.Port("a", "input", 1), rc.Port("b", "input", 2), rc.Port("c", "output", 3)], [], {})
        dummy = rc.Recovered(dummy_mod, "table", {"a": "a", "b": "b", "c": "c"})
        dummy.compact = "(xorGate[i1,i0,a,b,c])"
        dummy.matches = ["xnorGate"]
        self.assertEqual(rc.cell_compacts(dummy), ["(xorGate[i1,i0,a,b,c])", "(xnorGate[i0,i1,a,b,c])"])

        # Shared batch holding BOTH xorGate and xnorGate (where xnorGate is an alias of xorGate):
        shared_cfg = self.root / "dual_cfg"
        shared_cfg.mkdir()
        tag = rc.folder_batch(DEFINITIONS, ["xorGate", "xnorWord", "eqComparator"], shared_cfg)
        defs = rc.definition_compacts(EXECUTABLE, REPO_ROOT, shared_cfg, tag, None, DEFINITIONS, self.root / "dual_defs")
        prepared = []
        for name in ("xnorWord", "eqComparator"):
            design = self.root / f"dual_{name}"
            design.mkdir()
            line, compiled = self.hardware.compile_design(DEFINITIONS, name, design)
            self.assertTrue(compiled, line)
            prepared.append(rc.prepare_round_trip_design(design / f"{name}.sv", name, DEFINITIONS,
                                                         self.root / f"dual_out_{name}", SUITE))
        reports = rc.reverse_compile_recovered(prepared, EXECUTABLE, REPO_ROOT, shared_cfg, tag, None, DEFINITIONS,
                                               self.root / "dual_shared", definitions=defs)
        for name, report in zip(("xnorWord", "eqComparator"), reports):
            passed, lines = rc.round_trip(report)
            self.assertTrue(passed, f"{name} failed under shared dual-gate batch: {lines}")

        # Negative: flipping xnorGate's truth table inside xnorWord must still fail under the shared batch.
        mut_dir = self.root / "dual_mut"
        mut_dir.mkdir()
        line, compiled = self.hardware.compile_design(DEFINITIONS, "xnorWord", mut_dir)
        self.assertTrue(compiled, line)
        sv = mut_dir / "xnorWord.sv"
        text = sv.read_text(encoding="utf-8")
        self.assertIn("2'b00: c = 1'b1;", text)
        sv.write_text(text.replace("2'b00: c = 1'b1;", "2'b00: c = 1'b0;", 1), encoding="utf-8")
        mut_trip = rc.round_trip_design(sv, "xnorWord", DEFINITIONS, self.root / "dual_mut_out", SUITE, EXECUTABLE,
                                        config_dir=shared_cfg, tag=tag, definitions=defs)
        self.assertFalse(mut_trip["passed"], f"mutated xnorWord unexpectedly passed: {mut_trip['lines']}")
