# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The MPL editor's Compile runs every compile stage a batch runs at its start.

The native check behind Compile (`gl_quick.exe --check-conjectures`) builds the batch's prover,
runs the stage the batch runs on its definitions before its first hash burst
(`Prover::checkDefinitionCompile`: the frozen public names and the reduced-or closure of every or
in the registry, `OrRuleCompiler::preMintReducedOrs`), and only then compiles the supplied
conjectures.  A definition every Python check accepts but the batch start stops on must therefore
stop Compile too, instead of being reported as compiling.

The test needs such a definition.  The gate below is a truth table of nine rows, written
right-nested: its or flattens to nine leaves, one more than `ExecutionParameters::kMaxReducedOrLeaves`
(8), a limit that only the reduced-or closure of the batch start checks.  The test copies the
project's definition folder and adds the gate under a scratch name of its own (`GATE`), so the
folder's own MPLs never meet it twice.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from configurator import server

ROOT = Path(__file__).resolve().parent.parent

GATE = "scratchNineRows"   # no MPL of the project's folder has this name (asserted)
ROWS = [("i0", "i0", "i0", "i0"), ("i0", "i0", "i1", "i1"), ("i0", "i1", "i0", "i1"), ("i0", "i1", "i1", "i0"),
        ("i1", "i0", "i0", "i1"), ("i1", "i0", "i1", "i0"), ("i1", "i1", "i0", "i0"), ("i1", "i1", "i1", "i1"),
        ("i0", "i0", "i0", "i1")]


def _gate():
    """@brief The gate's MPL file: its interface line, then the or of the nine rows, right-nested."""
    rows = [f"!(&(=[a,{a}])(&(=[b,{b}])(&(=[c,{c}])(=[d,{d}]))))" for a, b, c, d in ROWS]
    body = rows[-1]
    for row in reversed(rows[:-1]):
        body = f"(&{row}{body})"
    return f"({GATE}[i0,i1,a,b,c,d]) :=\n!{body}\n"


GATE_INTERFACE = {
    "name": GATE,
    "args": [{"name": "i0", "type": "(1)", "combinable": False, "role": "", "unique": False},
             {"name": "i1", "type": "(1)", "combinable": False, "role": "", "unique": False},
             {"name": "a", "type": "(1)", "combinable": True, "role": "input", "unique": False, "preferred_name": "a"},
             {"name": "b", "type": "(1)", "combinable": True, "role": "input", "unique": False, "preferred_name": "b"},
             {"name": "c", "type": "(1)", "combinable": True, "role": "input", "unique": False, "preferred_name": "c"},
             {"name": "d", "type": "(1)", "combinable": True, "role": "output", "unique": True, "preferred_name": "d"}],
    "notation": {"reads": "{d} = \\operatorname{rows}({a}, {b}, {c})",
                 "negated": "{d} \\ne \\operatorname{rows}({a}, {b}, {c})"}}

GATE_CONJECTURE = ("(>[N,i0,s,+,*,i1,i2,id]\n\t(AnchorFTA[N,i0,s,+,*,i1,i2,id])\n\t(>[a,b,c,d]\n"
                   f"\t\t({GATE}[i0,i1,a,b,c,d])\n\t\t(in3[a,b,d,*])\n\t)\n)\n")


class CheckCompileStagesTest(unittest.TestCase):
    def test_compile_stops_on_a_definition_the_batch_start_stops_on(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "mpls"
            shutil.copytree(ROOT / "files" / "definitions", folder)
            self.assertFalse((folder / f"{GATE}.mpl").exists(), f"the project's folder has an MPL {GATE}")
            (folder / f"{GATE}.mpl").write_text(_gate(), encoding="utf-8")
            document = json.loads((folder / "interfaces.json").read_text(encoding="utf-8"))
            self.assertNotIn(GATE, [entry["name"] for entry in document["interfaces"]])
            document["interfaces"].append(GATE_INTERFACE)
            (folder / "interfaces.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
            (folder / "gate.conjectures").write_text(GATE_CONJECTURE, encoding="utf-8")
            try:
                state = server.folder_state(str(folder), native=True)
            except AssertionError as stopped:
                self.assertIn("stopped on the batch's definitions, before the conjectures", str(stopped))
                self.assertIn("preMintReducedOrs: or leaf count exceeds kMaxReducedOrLeaves", str(stopped))
                return
        entry = state["check"]["conjectures"]["gate"]
        self.fail(f"Compile reported the gate conjecture as compiling: ok {entry['ok']}, "
                  f"problems {[p['message'] for p in state['check']['problems'] if p['mpl'] == 'gate.conjectures']}")


if __name__ == "__main__":
    unittest.main()
