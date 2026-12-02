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
                         {"successor": "s", "set": "N", "plus": "+", "top": "n", "words": ["A", "B", "C", "S"]})
        renamed = ("(&(sequence[M,p,i0,k,X])(&(sequence[M,p,i0,k,Y])"
                   "(>[i,a](in2[i,a,X])(>[c](in2[i,c,Y])(andGate[i0,i1,a,i1,c])))))")
        self.assertEqual(rc.array_definition(["M", "p", "i0", "i1", "k", "Y", "X"], renamed),
                         {"successor": None, "set": "M", "plus": "p", "top": "k", "words": ["Y", "X"]})
        self.assertIsNone(rc.array_definition(["i0", "i1", "a", "b", "c", "x", "y"], body_of("fullAdder")))
        self.assertIsNone(rc.array_definition(["M", "p", "i0", "i1", "k", "Y", "X", "extra"], renamed))
        other = ("(&(sequence[M,p,i0,k,X])(&(sequence[M,p,i0,k,Y])(&(in[k,M])"
                 "(>[i,a](in2[i,a,X])(>[c](in2[i,c,Y])(andGate[i0,i1,a,i1,c]))))))")
        self.assertIsNone(rc.array_definition(["M", "p", "i0", "i1", "k", "Y", "X"], other))
        self.assertIsNone(rc.array_definition(["N", "+", "i0", "n", "A"], "(sequence[N,+,i0,n,A])"))

    def test_an_array_matches_a_definition_by_the_roles_of_its_parameters(self) -> None:
        roles = {"successor": "f", "set": "M", "plus": "p", "top": "k", "words": ["X", "Y", "Z", "W"]}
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
            "cell": "andGate", "parameter": "n", "parameters": ["N", "s", "+", "i0", "i1", "n", "A", "X"], "cells": 3,
            "cells_checked": [3], "words": [{"name": "A", "long": False, "inner": False},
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
