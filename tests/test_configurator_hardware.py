# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Unit tests of the MPL editor's hardware view: the server module `configurator.hardware` and its page functions.

The tool setting and lookup run on fake suite folders; compiling and checking
run the project's own `gl_quick.exe --compile-hardware` with the OSS CAD
Suite (`GL_OSS_CAD_SUITE`, else `~/tools/oss-cad-suite`) and netlistsvg on a
scratch MPL folder and a scratch run laid out as a run tree
(`tests/hardware_folder.py`).  The page's evaluation functions run under node
(`tests/hardware_view_test.js`).  Every test keeps its settings file, outputs
and runs, their compiled configs included, in a scratch folder.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
for entry in (str(REPO_ROOT), str(REPO_ROOT / "python")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import hardware_check  # noqa: E402
from configurator import hardware, model, server  # noqa: E402
from proof_export.mpl import parse_mpl  # noqa: E402
from tests.hardware_folder import (make_array_folder, RECORD_ID, SWAPPED_LINE, THEOREMS, TIP, UNRELATED, make_hardware_folder,  # noqa: E402
                                   make_hardware_run, numbered_theorem, scratch_compiled_dir, view_theorems,
                                   write_book, write_record, write_view)

SUITE = Path(os.environ.get("GL_OSS_CAD_SUITE", Path.home() / "tools" / "oss-cad-suite"))
REAL_WHICH = shutil.which
ANCHOR = ["N", "i0", "s", "+", "*", "i1", "i2", "id"]
# Two more theorems of the main book that are not about the design: a + 0 = a and the commutativity of ·.
ZERO = "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])(>[a](in[a,N])(in3[a,i0,a,+])))"
TIMES = "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])(>[a,b,c](in3[a,b,c,*])(in3[b,a,c,*])))"


def without(*programs):
    """A `shutil.which` that finds every program but the given ones."""
    return lambda name, *args, **kwargs: None if name in programs else REAL_WHICH(name, *args, **kwargs)


def fork(run, tips):
    """Turn the scratch run's tree into HWD1 with the children `tips` (name to its config), in this order."""
    document = json.loads((run / "run.json").read_text(encoding="utf-8"))
    present = [config["name"] for config in document["configs"]]
    document["configs"] += [dict(document["configs"][0], name=config) for config in dict.fromkeys(tips.values())
                            if config not in present]
    document["batches"] += [{"name": tip, "config": config, "parent": TIP} for tip, config in tips.items()]
    (run / "run.json").write_text(json.dumps(document), encoding="utf-8")


def split_labels(svg):
    """The output labels of every split of a netlistsvg drawing, each split's from the top down."""
    namespace = "{http://www.w3.org/2000/svg}"
    splits = []
    for group in ElementTree.fromstring(svg).iter(f"{namespace}g"):
        if not (group.get("id") or "").startswith("cell_$split$"):
            continue
        ports = []
        for port in group.findall(f"{namespace}g"):
            text = port.find(f"{namespace}text")
            if text is not None:
                ports.append((float(re.fullmatch(r"translate\(([-\d.]+),([-\d.]+)\)", port.get("transform")).group(2)),
                              text.text))
        splits.append([label for _y, label in sorted(ports)])
    return splits


class HardwareCase(unittest.TestCase):
    """Each test in its own scratch place: settings file, outputs, runs and their configs, no `GL_OSS_CAD_SUITE`."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="gl_hardware_view_"))
        self.addCleanup(shutil.rmtree, self.root, True)
        self.enterContext(patch.object(hardware, "SETTINGS_PATH", self.root / "machine_settings.json"))
        self.enterContext(patch.object(hardware, "OUTPUT_ROOT", self.root / "hardware"))
        self.enterContext(patch.object(model, "RUNS_DIR", self.root / "runs"))
        self.enterContext(patch.object(model, "compiled_dir", scratch_compiled_dir))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop(hardware.SUITE_ENVIRONMENT, None)

    def fake_suite(self, missing=()):
        """A folder shaped like the OSS CAD Suite, its programs empty files, leaving out `missing`."""
        folder = self.root / "fake_suite"
        (folder / "bin").mkdir(parents=True, exist_ok=True)
        (folder / "lib").mkdir(exist_ok=True)
        for name in hardware.SUITE_PROGRAMS:
            if name not in missing:
                hardware.suite_program(folder, name).write_bytes(b"")
        return folder


class SettingsTest(HardwareCase):
    def test_read_settings_of_a_folder_without_settings_is_empty(self):
        self.assertEqual(hardware.read_settings(), {})

    def test_write_settings_then_read_settings_gives_them_back(self):
        self.assertTrue(hardware.write_settings({hardware.SUITE_KEY: "C:/suite"}))
        self.assertEqual(hardware.read_settings(), {hardware.SUITE_KEY: "C:/suite"})
        self.assertEqual(json.loads(hardware.SETTINGS_PATH.read_text(encoding="utf-8"))["format"], "gl-machine-1")
        self.assertFalse(hardware.write_settings({hardware.SUITE_KEY: "C:/suite"}))

    def test_read_settings_refuses_another_format_and_unknown_keys(self):
        hardware.SETTINGS_PATH.write_text(json.dumps({"format": "gl-run-4"}), encoding="utf-8")
        with self.assertRaisesRegex(AssertionError, "not a GL machine settings file"):
            hardware.read_settings()
        hardware.SETTINGS_PATH.write_text(json.dumps({"format": "gl-machine-1", "colour": "red"}), encoding="utf-8")
        with self.assertRaisesRegex(AssertionError, "unknown settings"):
            hardware.read_settings()

    def test_write_settings_refuses_unknown_keys(self):
        with self.assertRaisesRegex(AssertionError, "unknown settings"):
            hardware.write_settings({"colour": "red"})


class ToolsTest(HardwareCase):
    def test_suite_program_lies_in_bin(self):
        program = hardware.suite_program(Path("C:/suite"), "yosys")
        self.assertEqual(program.parent, Path("C:/suite") / "bin")
        self.assertEqual(program.name, "yosys.exe" if os.name == "nt" else "yosys")

    def test_suite_problem_without_a_folder_says_what_to_install(self):
        problem = hardware.suite_problem(None, None)
        self.assertEqual(problem, hardware.SUITE_MISSING)
        self.assertIn(hardware.SUITE_DOWNLOAD, problem)
        self.assertIn("Change…", problem)

    def test_suite_problem_names_a_missing_folder_with_its_source(self):
        problem = hardware.suite_problem(self.root / "nowhere", "environment")
        self.assertIn("does not exist", problem)
        self.assertIn("the environment variable GL_OSS_CAD_SUITE", problem)

    def test_suite_problem_names_the_missing_program(self):
        problem = hardware.suite_problem(self.fake_suite(missing=("sby",)), "setting")
        self.assertIn(str(Path("bin") / ("sby.exe" if os.name == "nt" else "sby")), problem)
        self.assertIn("not an OSS CAD Suite folder", problem)

    def test_a_complete_suite_has_no_problem(self):
        self.assertIsNone(hardware.suite_problem(self.fake_suite(), "setting"))

    def test_find_suite_takes_the_setting_first_then_the_environment_then_the_path(self):
        fake = self.fake_suite()
        with patch.object(hardware.shutil, "which", lambda name, *a, **k: str(fake / "bin" / "yosys.exe") if name == "yosys" else None):
            self.assertEqual(hardware.find_suite(), (fake.resolve(), "path"))
            os.environ[hardware.SUITE_ENVIRONMENT] = str(self.root / "from_environment")
            self.assertEqual(hardware.find_suite(), (self.root / "from_environment", "environment"))
            hardware.write_settings({hardware.SUITE_KEY: str(self.root / "from_setting")})
            self.assertEqual(hardware.find_suite(), (self.root / "from_setting", "setting"))

    def test_find_suite_finds_nothing_without_a_source(self):
        with patch.object(hardware.shutil, "which", without("yosys")):
            self.assertEqual(hardware.find_suite(), (None, None))

    def test_netlistsvg_program_is_the_one_on_the_path(self):
        with patch.object(hardware.shutil, "which", lambda name, *a, **k: "C:/npm/netlistsvg.cmd" if name == "netlistsvg" else None):
            self.assertEqual(hardware.netlistsvg_program(), "C:/npm/netlistsvg.cmd")
        with patch.object(hardware.shutil, "which", without("netlistsvg")):
            self.assertIsNone(hardware.netlistsvg_program())

    def test_tool_status_is_ready_with_both_tools_and_names_each_missing_one(self):
        hardware.write_settings({hardware.SUITE_KEY: str(self.fake_suite())})
        with patch.object(hardware.shutil, "which", lambda name, *a, **k: "C:/npm/netlistsvg.cmd" if name == "netlistsvg" else None):
            status = hardware.tool_status()
        self.assertTrue(status["ready"])
        self.assertEqual((status["suite"]["source"], status["suite"]["from"], status["suite"]["problem"]),
                         ("setting", "chosen here", None))
        hardware.write_settings({})
        with patch.object(hardware.shutil, "which", without("yosys", "netlistsvg")):
            status = hardware.tool_status()
        self.assertFalse(status["ready"])
        self.assertEqual(status["suite"]["problem"], hardware.SUITE_MISSING)
        self.assertEqual(status["netlistsvg"]["problem"], hardware.NETLISTSVG_MISSING)
        self.assertIn("npm install -g netlistsvg", hardware.NETLISTSVG_MISSING)

    def test_set_suite_folder_saves_a_suite_and_an_empty_text_clears_it(self):
        fake = self.fake_suite()
        status = hardware.set_suite_folder(f"  {fake}  ")
        self.assertEqual(hardware.read_settings(), {hardware.SUITE_KEY: str(fake)})
        self.assertEqual((status["suite"]["folder"], status["suite"]["source"]), (str(fake), "setting"))
        with patch.object(hardware.shutil, "which", without("yosys")):
            status = hardware.set_suite_folder("")
        self.assertEqual(hardware.read_settings(), {})
        self.assertEqual(status["suite"]["problem"], hardware.SUITE_MISSING)

    def test_set_suite_folder_refuses_a_relative_path_and_a_folder_that_is_no_suite(self):
        with self.assertRaisesRegex(AssertionError, "complete path"):
            hardware.set_suite_folder("tools/oss-cad-suite")
        with self.assertRaisesRegex(AssertionError, "not an OSS CAD Suite folder"):
            hardware.set_suite_folder(str(self.fake_suite(missing=("vvp",))))
        self.assertEqual(hardware.read_settings(), {})


class FolderTest(HardwareCase):
    def test_design_folder_lies_under_the_output_root_and_keeps_two_folders_apart(self):
        first, second = self.root / "one" / "mpls", self.root / "two" / "mpls"
        a, b = hardware.design_folder(first, "fullAdder"), hardware.design_folder(second, "fullAdder")
        self.assertEqual((a.name, a.parent.parent), ("fullAdder", hardware.OUTPUT_ROOT))
        self.assertTrue(a.parent.name.startswith("mpls_"))
        self.assertNotEqual(a, b)
        self.assertNotIn(first.resolve(), a.resolve().parents)
        self.assertEqual(a, hardware.design_folder(first, "fullAdder"))


class CompileTest(HardwareCase):
    """The native compiler, Yosys and netlistsvg on the scratch MPL folder."""

    def setUp(self):
        super().setUp()
        self.folder = make_hardware_folder(self.root / "mpls")
        hardware.write_settings({hardware.SUITE_KEY: str(SUITE)})

    def test_compile_design_writes_both_files_and_prints_one_line(self):
        out = self.root / "out"
        out.mkdir()
        line, compiled = hardware.compile_design(self.folder, "fullAdder", out)
        self.assertTrue(compiled)
        self.assertTrue(line.startswith("[compile-hardware] fullAdder: 4 modules -> "), line)
        self.assertTrue((out / "fullAdder.sv").is_file() and (out / "fullAdder.hw.json").is_file())

    def test_compile_design_gives_the_error_line_of_an_unsupported_construction(self):
        out = self.root / "out"
        out.mkdir()
        self.assertEqual(hardware.compile_design(self.folder, "swappedAdder", out), (SWAPPED_LINE, False))
        self.assertEqual(list(out.iterdir()), [])

    def test_compile_view_gives_the_systemverilog_the_design_and_both_drawings(self):
        view = hardware.compile_view(self.folder, "fullAdder")
        expected = (REPO_ROOT / "tests" / "fixtures" / "hardware" / "fullAdder.sv").read_text(encoding="utf-8")
        self.assertTrue(view["compiled"] and view["tools"]["ready"])
        self.assertEqual(view["systemverilog"].split("\n", 1)[1], expected.split("\n", 1)[1])
        self.assertEqual([m["name"] for m in view["design"]["modules"]], ["xorGate", "andGate", "orGate", "fullAdder"])
        structure = view["diagrams"]["structure"]["modules"]["fullAdder"]
        self.assertEqual(sorted(structure["cells"]), ["andGate_1", "andGate_2", "orGate_1", "xorGate_1", "xorGate_2"])
        self.assertTrue({"a", "b", "c", "t", "u", "v", "x", "y"} <= set(structure["netnames"]))
        gates = view["diagrams"]["gates"]["modules"]["fullAdder"]["cells"].values()
        self.assertEqual(sorted(cell["type"] for cell in gates), ["$_AND_", "$_AND_", "$_OR_", "$_XOR_", "$_XOR_"])
        self.assertIn('id="cell_xorGate_1"', view["diagrams"]["structure_svg"])
        self.assertIn('class="net_', view["diagrams"]["gates_svg"])
        self.assertTrue(view["round_trip"]["passed"], view["round_trip"]["lines"])
        self.assertEqual(len(view["round_trip"]["lines"]), 4)
        out = hardware.design_folder(self.folder, "fullAdder")
        self.assertEqual(view["output"], model.stored_folder(out))
        self.assertTrue((out / "structure.svg").is_file() and (out / "gates.svg").is_file())

    def test_compile_view_without_the_suite_keeps_the_systemverilog_and_says_what_to_install(self):
        hardware.write_settings({})
        with patch.object(hardware.shutil, "which", without("yosys")):
            view = hardware.compile_view(self.folder, "fullAdder")
        self.assertTrue(view["compiled"])
        self.assertIn("module fullAdder (", view["systemverilog"])
        self.assertIsNone(view["diagrams"])
        self.assertIsNone(view["round_trip"])
        self.assertEqual(view["tools"]["suite"]["problem"], hardware.SUITE_MISSING)

    def test_compile_view_without_netlistsvg_names_it(self):
        with patch.object(hardware.shutil, "which", without("netlistsvg")):
            view = hardware.compile_view(self.folder, "xorGate")
        self.assertIsNone(view["diagrams"])
        self.assertEqual(view["tools"]["netlistsvg"]["problem"], hardware.NETLISTSVG_MISSING)
        self.assertEqual(view["design"]["top"], "xorGate")

    def test_compile_view_of_an_unsupported_definition_gives_the_compilers_line(self):
        view = hardware.compile_view(self.folder, "swappedAdder")
        self.assertFalse(view["compiled"])
        self.assertEqual(view["line"], SWAPPED_LINE)
        self.assertIsNone(view["systemverilog"])
        self.assertIsNone(view["design"])

    def test_compile_view_empties_the_design_folder_first(self):
        stale = hardware.design_folder(self.folder, "fullAdder") / "check_old" / "hardware_check.json"
        stale.parent.mkdir(parents=True)
        stale.write_text("{}", encoding="utf-8")
        hardware.compile_view(self.folder, "fullAdder")
        self.assertFalse(stale.exists())

    def test_compile_view_refuses_an_mpl_that_uses_one_that_does_not_compile(self):
        text = (self.folder / "xorGate.mpl").read_text(encoding="utf-8")
        (self.folder / "xorGate.mpl").write_text(text.rstrip() + "(", encoding="utf-8")
        with self.assertRaisesRegex(AssertionError, "fullAdder uses MPLs that do not compile: xorGate"):
            hardware.compile_view(self.folder, "fullAdder")
        with self.assertRaisesRegex(AssertionError, "nand is no MPL"):
            hardware.compile_view(self.folder, "nand")

    def test__compile_answers_as_compile_view(self):
        view = hardware._compile(self.folder, "andGate", hardware.DEFAULT_CELLS)
        self.assertEqual(set(view), {"name", "folder", "output", "line", "compiled", "systemverilog", "design", "parameters",
                                     "width", "diagrams", "round_trip", "tools"})
        self.assertEqual(view["line"].split(" -> ")[0], "[compile-hardware] andGate: 1 module")

    def test_compile_view_of_a_specification_says_it_is_no_circuit(self):
        # adderEq states a + b + c = x + 2y in arithmetic: its first parameter + is no port, which the compiler named
        # instead of saying that the definition is no circuit.
        view = hardware.compile_view(self.folder, "adderEq")
        self.assertFalse(view["compiled"])
        self.assertEqual(view["line"], "[compile-hardware] error adderEq: adderEq is a specification, a statement about "
                                       "circuits, not a circuit: its body applies the atomic MPL in3 in (in3[a,b,t,+]), "
                                       "and a circuit applies MPLs of bits only; nothing is compiled to hardware")
        self.assertNotIn("is no port", view["line"])
        self.assertEqual(list(hardware.design_folder(self.folder, "adderEq").iterdir()), [])


class WidthTest(unittest.TestCase):
    """The widths an array is drawn at, without the tools."""

    def test_array_parameters_put_the_top_index_one_below_the_width(self):
        self.assertEqual(hardware.array_parameters({"n": 3}, 6), {"n": 5})
        self.assertEqual(hardware.array_parameters({"n": 3}, hardware.LEAST_CELLS), {"n": 0})
        self.assertEqual(hardware.array_parameters({"n": 3}, hardware.MOST_CELLS), {"n": hardware.MOST_CELLS - 1})
        self.assertEqual(hardware.array_parameters({}, 6), {}, "a module of bits has no width")
        self.assertEqual(hardware.DEFAULT_CELLS, 4)
        self.assertEqual(hardware.array_parameters({"n": 3, "k": 1}, 6), {"n": 5, "k": 1},
                         "a shift amount keeps the value the design is read at")
        self.assertEqual(hardware.array_parameters({"n": 3, "k": 1, "e": 2}, 6), {"n": 5, "k": 1, "e": 2},
                         "a shift amount and stride modulus keep the values the design is read at")

    def test_array_parameters_refuse_a_width_outside_the_range_and_four_parameters(self):
        for width in (0, hardware.MOST_CELLS + 1, "4", 2.5):
            with self.subTest(width=width), self.assertRaisesRegex(AssertionError, "an array is drawn at 1 to "):
                hardware.array_parameters({"n": 3}, width)
        with self.assertRaisesRegex(AssertionError, "a module of words has a top index and at most a shift amount and a modulus"):
            hardware.array_parameters({"n": 3, "k": 1, "e": 2, "m": 4}, 4)

    def test_the_wiring_check_of_the_hardware_compiler_covers_the_views_widest_drawing(self):
        header = (Path(hardware.__file__).resolve().parents[2] / "GL_Quick_VS" / "GL_Quick" / "src" / "hardware"
                  / "hardware_compiler.hpp").read_text(encoding="utf-8", errors="replace")
        bound = int(re.search(r"constexpr int kWiringCheckTopIndex = (\d+);", header).group(1))
        self.assertEqual(bound, hardware.MOST_CELLS, "the widest drawing's top index is MOST_CELLS - 1; the check goes one "
                                                     "beyond")

    def test_the_library_gives_the_page_the_widths(self):
        self.assertEqual(server.library_payload()["array_widths"],
                         {"least": hardware.LEAST_CELLS, "most": hardware.MOST_CELLS, "default": hardware.DEFAULT_CELLS})


class ArrayCompileTest(HardwareCase):
    """An array of cells over words: compiled, drawn and read back at four cells; no check of theorems yet."""

    def setUp(self):
        super().setUp()
        self.folder = make_array_folder(self.root / "mpls")
        hardware.write_settings({hardware.SUITE_KEY: str(SUITE)})

    def test_compile_view_of_the_ripple_carry_draws_and_reads_back_four_cells(self):
        view = hardware.compile_view(self.folder, "rippleCarry")
        expected = (REPO_ROOT / "tests" / "fixtures" / "hardware" / "rippleCarry.sv").read_text(encoding="utf-8")
        self.assertTrue(view["compiled"] and view["tools"]["ready"])
        self.assertTrue(view["line"].startswith("[compile-hardware] rippleCarry: 5 modules -> "), view["line"])
        self.assertEqual(view["systemverilog"].split("\n", 1)[1], expected.split("\n", 1)[1])
        top = view["design"]["modules"][-1]
        self.assertEqual((top["name"], top["kind"], top["parameter"], top["cell"]["module"]),
                         ("rippleCarry", "array", "n", "fullAdder"))
        self.assertEqual(view["parameters"], {"n": 3})
        structure = view["diagrams"]["structure"]["modules"]["rippleCarry"]
        self.assertEqual(sorted(cell["type"] for cell in structure["cells"].values() if cell["type"] != "$scopeinfo"),
                         ["fullAdder"] * 4)
        self.assertEqual(len(structure["ports"]["A"]["bits"]), 4)
        self.assertIn('class="net_', view["diagrams"]["gates_svg"])
        self.assertTrue(view["round_trip"]["passed"], view["round_trip"]["lines"])
        self.assertEqual(len(view["round_trip"]["lines"]), 5)
        self.assertTrue(view["round_trip"]["lines"][-1].endswith("Yosys's circuit agrees at 1, 2, 4 cells"),
                        view["round_trip"]["lines"])

    def test_compile_view_of_a_module_of_bits_has_no_parameters(self):
        view = hardware.compile_view(self.folder, "fullAdder", 6)
        self.assertEqual((view["parameters"], view["width"]), ({}, None))
        self.assertIsNone(hardware.compile_view(self.folder, "swappedAdder")["parameters"])

    def test_compile_view_draws_an_array_at_the_chosen_width(self):
        view = hardware.compile_view(self.folder, "rippleCarry", 6)
        self.assertEqual((view["parameters"], view["width"]), ({"n": 5}, 6))
        structure = view["diagrams"]["structure"]["modules"]["rippleCarry"]
        self.assertEqual(sorted(cell["type"] for cell in structure["cells"].values() if cell["type"] != "$scopeinfo"),
                         ["fullAdder"] * 6)
        self.assertEqual(len(structure["ports"]["A"]["bits"]), 6)
        self.assertEqual(len(view["diagrams"]["gates"]["modules"]["rippleCarry"]["ports"]["C"]["bits"]), 6)
        self.assertTrue(view["round_trip"]["passed"], view["round_trip"]["lines"])
        self.assertTrue(view["round_trip"]["lines"][-1].endswith("Yosys's circuit agrees at 1, 2, 4 cells"),
                        "the round trip reads an array at its own widths, whatever the view draws")

    def test_compile_view_draws_the_widest_array(self):
        view = hardware.compile_view(self.folder, "rippleCarry", hardware.MOST_CELLS)
        structure = view["diagrams"]["structure"]["modules"]["rippleCarry"]
        self.assertEqual(len(structure["ports"]["S"]["bits"]), hardware.MOST_CELLS)
        self.assertIn('class="net_', view["diagrams"]["gates_svg"])

    def test_compile_view_refuses_a_width_outside_the_range(self):
        for width in (0, hardware.MOST_CELLS + 1):
            with self.subTest(width=width), self.assertRaisesRegex(AssertionError, "an array is drawn at 1 to "):
                hardware.compile_view(self.folder, "rippleCarry", width)

    def test_the_drawings_list_every_words_bits_upwards(self):
        # netlistsvg lists a split's bits in the order the netlist's cells read them; ABC's gate netlist listed the
        # bits of A and B as 2, 1, 3, 0.
        view = hardware.compile_view(self.folder, "rippleCarry")
        for kind in ("structure_svg", "gates_svg"):
            splits = split_labels(view["diagrams"][kind])
            with self.subTest(drawing=kind):
                self.assertTrue(splits, "the drawing splits no word")
                for labels in splits:
                    self.assertEqual(labels, [str(k) for k in range(len(labels))], labels)

    def test_check_view_of_an_array_says_the_round_trip_is_its_test(self):
        make_hardware_run(model.RUNS_DIR, "hwdview", self.folder, book=False)
        answer = hardware.check_view(self.folder, "rippleCarry", "hwdview")
        self.assertEqual(answer["message"], "rippleCarry is an array of cells over words. The check of proved theorems "
                                            "against the circuit reads modules of bits only; the round trip above is the "
                                            "test of an array.")
        self.assertTrue(answer["compiled"]["round_trip"]["passed"], answer["compiled"]["round_trip"]["lines"])
        self.assertEqual(answer["theorems"], [])


class StructureOfArraysCompileTest(HardwareCase):
    """A structure of arrays (ladder 2's subtractor): compiled, drawn and read back; no check of theorems yet."""

    def setUp(self):
        super().setUp()
        self.folder = make_array_folder(self.root / "mpls", ("subtractor",))
        hardware.write_settings({hardware.SUITE_KEY: str(SUITE)})

    def test_compile_view_of_the_subtractor_draws_its_instances_and_reads_back(self):
        view = hardware.compile_view(self.folder, "subtractor")
        self.assertTrue(view["compiled"] and view["tools"]["ready"], view["line"])
        top = view["design"]["modules"][-1]
        self.assertEqual((top["name"], top["kind"], top["parameter"]), ("subtractor", "array_structure", "n"))
        self.assertEqual([instance["module"] for instance in top["instances"]], ["notWord", "rippleCarry"])
        self.assertEqual(view["parameters"], {"n": 3})
        structure = view["diagrams"]["structure"]["modules"]["subtractor"]
        self.assertEqual(sorted(cell for cell in structure["cells"]), ["notWord_1", "rippleCarry_1"])
        self.assertTrue(view["round_trip"]["passed"], view["round_trip"]["lines"])
        self.assertTrue(view["round_trip"]["lines"][-1].endswith("read from its instances; Yosys's circuit agrees at 1, 2, "
                                                                 "4 cells"), view["round_trip"]["lines"])

    def test_check_view_of_a_structure_of_arrays_says_the_round_trip_is_its_test(self):
        make_hardware_run(model.RUNS_DIR, "hwdview", self.folder, book=False)
        answer = hardware.check_view(self.folder, "subtractor", "hwdview")
        self.assertEqual(answer["message"], "subtractor is a structure of arrays over words. The check of proved theorems "
                                            "against the circuit reads modules of bits only; the round trip above is the "
                                            "test of a module of words.")


class ShiftCompileTest(HardwareCase):
    """A wiring array and a structure over it (ladder 2's shiftLeft and bsStage): compiled at a shift amount, read back."""

    def setUp(self):
        super().setUp()
        self.folder = make_array_folder(self.root / "mpls", ("bsStage",))
        hardware.write_settings({hardware.SUITE_KEY: str(SUITE)})

    def test_compile_view_of_the_left_shift_draws_it_at_one_shift_amount(self):
        view = hardware.compile_view(self.folder, "shiftLeft", 6)
        self.assertTrue(view["compiled"] and view["tools"]["ready"], view["line"])
        top = view["design"]["modules"][-1]
        self.assertEqual((top["name"], top["kind"], top["parameter"], top["shift"]), ("shiftLeft", "wiring", "n", "k"))
        self.assertEqual(view["parameters"], {"n": 5, "k": 1})
        self.assertTrue(view["round_trip"]["passed"], view["round_trip"]["lines"])
        self.assertTrue(view["round_trip"]["lines"][-1].endswith(
            "read from its clauses; Yosys's circuit agrees at 1, 2, 4 cells, each with the shift amounts 0, 1, 2, 5"),
            view["round_trip"]["lines"])

    def test_check_view_of_a_barrel_shifter_stage_says_the_round_trip_is_its_test(self):
        make_hardware_run(model.RUNS_DIR, "hwdview", self.folder, book=False)
        answer = hardware.check_view(self.folder, "bsStage", "hwdview")
        self.assertTrue(answer["compiled"]["round_trip"]["passed"], answer["compiled"]["round_trip"]["lines"])
        self.assertEqual(answer["compiled"]["parameters"], {"n": 3, "k": 1})
        self.assertEqual(answer["message"], "bsStage is a structure of arrays over words. The check of proved theorems "
                                            "against the circuit reads modules of bits only; the round trip above is the "
                                            "test of a module of words.")


class TheoremTest(HardwareCase):
    def setUp(self):
        super().setUp()
        self.folder = make_hardware_folder(self.root / "mpls")

    def test_theorem_files_name_each_branchs_view_and_theorems_folders_in_tree_order(self):
        run = make_hardware_run(model.RUNS_DIR, "hwdview", self.folder, book=False)
        self.assertEqual(hardware.theorem_files("hwdview"), [("main", view_theorems(run))])
        # The tree IncubatorHWD1 -> HWD1 -> {HWD2, Own -> Again}: HWD2 names the main folder another way, Own a folder
        # of its own, and Again uses HWD2's config (a config may serve several batches); the tips are HWD2 and Again.
        document = json.loads((run / "run.json").read_text(encoding="utf-8"))
        config = document["configs"][0]
        document["configs"] = [dict(config, name="IncubatorHWD1", theorems_folder="incubator/theorems"), config,
                               dict(config, name="HWD2", theorems_folder="./theorems/"),
                               dict(config, name="Own", theorems_folder="own")]
        document["batches"] = [{"name": "IncubatorHWD1", "config": "IncubatorHWD1"},
                               {"name": TIP, "config": TIP, "parent": "IncubatorHWD1"},
                               {"name": "HWD2", "config": "HWD2", "parent": TIP},
                               {"name": "Own", "config": "Own", "parent": TIP},
                               {"name": "Again", "config": "HWD2", "parent": "Own"}]
        (run / "run.json").write_text(json.dumps(document), encoding="utf-8")
        views = run / "proof_graphs"
        self.assertEqual(hardware.theorem_files("hwdview"),
                         [("incubator", views / "HWD2" / "incubator" / "theorems" / "theorems.txt"),
                          ("main", views / "HWD2" / "theorems" / "theorems.txt"),
                          ("incubator", views / "Again" / "incubator" / "theorems" / "theorems.txt"),
                          ("main", views / "Again" / "theorems" / "theorems.txt"),
                          ("main", views / "Again" / "own" / "theorems.txt")])
        document["batches"][1]["config"] = "nothing"
        (run / "run.json").write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(AssertionError, "its config 'nothing' is no config of the run"):
            hardware.theorem_files("hwdview")

    def test_bound_in_order_follows_the_text(self):
        expression = parse_mpl("(>[a,b](f[a,b])(&!(>[c](g[c])(h[c,a]))(>[d](k[d])(m[d]))))")
        self.assertEqual(hardware._bound_in_order(expression), ["a", "b", "c", "d"])

    def test_named_theorem_names_the_anchors_slots_and_letters_in_binding_order(self):
        self.assertEqual(hardware.named_theorem(numbered_theorem(THEOREMS[0]), ANCHOR), THEOREMS[0])
        named = hardware.named_theorem(numbered_theorem(THEOREMS[3]), ANCHOR)
        self.assertTrue(named.startswith("(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])(>[a,b,c](xorGate[i0,i1,a,b,c])"))
        self.assertIn("(>[e,f](andGate[i0,i1,c,e,f])", named)
        self.assertEqual(hardware.named_theorem(THEOREMS[3], ANCHOR), named)

    def test_named_theorem_refuses_a_theorem_without_its_anchor_or_with_a_free_name(self):
        with self.assertRaisesRegex(AssertionError, "not an anchored theorem"):
            hardware.named_theorem("(>[1,2](in3[1,2,2,+])(in3[2,1,2,+]))", ANCHOR)
        with self.assertRaisesRegex(AssertionError, "does not bind its anchor's 7 slots first"):
            hardware.named_theorem("(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(in[2,1]))", ANCHOR[:7])
        with self.assertRaisesRegex(AssertionError, "uses 99 without binding it"):
            hardware.named_theorem("(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(in[99,1]))", ANCHOR)

    def test_theorem_readings_read_every_proved_row_in_common_notation(self):
        numbered = [numbered_theorem(t) for t in THEOREMS]
        named, readings = hardware.theorem_readings(self.folder, numbered)
        self.assertEqual(named, [hardware.named_theorem(t, ANCHOR) for t in numbered])
        self.assertTrue(all(readings), readings)
        self.assertIn("and", readings[0])
        self.assertIn("2", readings[5])
        self.assertEqual(hardware.theorem_readings(self.folder, []), ([], []))

    def test_book_pages_link_each_theorem_to_its_chapter(self):
        make_hardware_run(model.RUNS_DIR, "hwdview", self.folder)
        numbered = [numbered_theorem(t) for t in [UNRELATED] + THEOREMS]
        pages = hardware.book_pages("hwdview", [("main", t) for t in numbered + [THEOREMS[1]]])
        self.assertEqual(pages, [f"/proofs/hwdview/{TIP}/chapter{n}.html" for n in range(7)] + [f"/proofs/hwdview/{TIP}/chapter2.html"])
        self.assertEqual(hardware.book_pages("hwdview", [("incubator", t) for t in numbered[:2]]), [None, None])
        self.assertEqual(hardware.book_pages("hwdview", [("main", numbered_theorem(ZERO))]), [None])
        self.assertEqual(hardware.book_pages("hwdview", []), [])

    def test_book_pages_follow_each_branch_book_and_resolve_shared_theorems_to_first_branch(self):
        # HWD1 -> {HWD2, HWD3, Late}: HWD2 and HWD3 each have their own branch book (0..7) sharing HWD1's 0..6 and
        # adding TIMES at chapter 7; ZERO is only in HWD3 if proved there; Late is out of date and in no book.
        run = make_hardware_run(model.RUNS_DIR, "tree", self.folder)
        fork(run, {"HWD2": "HWD2", "HWD3": "HWD2", "Late": "Late"})
        shared = [UNRELATED] + THEOREMS
        for tip, extra, built_on in (("HWD2", TIMES, RECORD_ID), ("HWD3", TIMES, RECORD_ID), ("Late", ZERO, "id-old")):
            write_record(run, tip, f"id-{tip}", [(TIP, built_on)])
            write_view(run, tip, shared + [extra], [(TIP, RECORD_ID, len(shared)), (tip, f"id-{tip}", 1)])
            (run / "configs" / f"Config{tip}.json").write_text(json.dumps({"anchor_name": "AnchorFTA"}), encoding="utf-8")
            if built_on == RECORD_ID:
                write_book(run, len(shared) + 1, tip=tip)
        pages = hardware.book_pages("tree", [("main", numbered_theorem(t)) for t in (UNRELATED, THEOREMS[5], TIMES, ZERO)])
        self.assertEqual(pages, ["/proofs/tree/HWD2/chapter0.html", "/proofs/tree/HWD2/chapter6.html",
                                 "/proofs/tree/HWD2/chapter7.html", None])
        # The plan reads the anchors from the run's compiled configs: a run without them cannot be planned.
        (run / "configs" / "ConfigHWD3.json").unlink()
        with self.assertRaises(FileNotFoundError):
            hardware.book_pages("tree", [("main", numbered_theorem(TIMES))])

    def test_book_pages_of_a_run_without_its_book_are_none(self):
        make_hardware_run(model.RUNS_DIR, "nobook", self.folder, book=False)
        self.assertEqual(hardware.book_pages("nobook", [("main", THEOREMS[0])]), [None])

    def test_changed_since_names_the_mpls_written_later(self):
        moment = time.time()
        past = moment - 100
        for name in ("xorGate", "andGate"):
            os.utime(self.folder / f"{name}.mpl", (past, past))
        os.utime(self.folder / "andGate.mpl", (moment + 100, moment + 100))
        self.assertEqual(hardware.changed_since(self.folder, ["xorGate", "andGate", "in3"], moment), ["andGate"])


class CheckTest(HardwareCase):
    """Check with the run's proved theorems: SymbiYosys, Icarus, the miter, the flipped rows."""

    def setUp(self):
        super().setUp()
        self.folder = make_hardware_folder(self.root / "mpls")
        hardware.write_settings({hardware.SUITE_KEY: str(SUITE)})

    def test_check_view_passes_the_six_ladder_rows_with_their_readings_and_proof_pages(self):
        make_hardware_run(model.RUNS_DIR, "hwdview", self.folder)
        answer = hardware.check_view(self.folder, "fullAdder", "hwdview")
        self.assertIsNone(answer["message"], answer["message"])
        self.assertTrue(answer["passed"], answer["summary"])
        self.assertEqual(len(answer["theorems"]), 6)
        for k, theorem in enumerate(answer["theorems"]):
            self.assertEqual((theorem["status"], theorem["symbiyosys"]["status"], theorem["icarus"]["status"]),
                             ("checked", "pass", "pass"), theorem)
            self.assertEqual(theorem["page"], f"/proofs/hwdview/{TIP}/chapter{k + 1}.html")
            self.assertTrue(theorem["common"])
        self.assertEqual(answer["equivalence"]["status"], "pass")
        self.assertTrue(answer["round_trip"]["passed"], answer["round_trip"]["lines"])
        self.assertEqual(answer["mutants"], {"caught": 12, "total": 12, "missed": [], "reverse_caught": 12,
                                             "reverse_missed": []})
        self.assertEqual(answer["changed"], [])
        self.assertTrue((model.PROJECT_ROOT / answer["report"]).is_file() or Path(answer["report"]).is_file())
        self.assertEqual(answer["files"], [model.stored_folder(view_theorems(model.RUNS_DIR / "hwdview"))])

    def test_check_view_of_a_run_without_theorems_says_so(self):
        run = make_hardware_run(model.RUNS_DIR, "hwdview", self.folder, book=False)
        view_theorems(run).unlink()
        answer = hardware.check_view(self.folder, "fullAdder", "hwdview")
        self.assertIn("has proved no theorems yet", answer["message"])
        self.assertIn("when it finishes a branch of its tree", answer["message"])
        self.assertEqual((answer["theorems"], answer["files"]), ([], []))

    def test_check_view_of_a_run_without_theorems_about_the_design_says_so(self):
        # Two branches, HWD2 and HWD3, both hold the unrelated theorem of their common batch: it counts once.
        run = make_hardware_run(model.RUNS_DIR, "hwdview", self.folder, book=False)
        fork(run, {"HWD2": "HWD2", "HWD3": "HWD3"})
        for tip in ("HWD2", "HWD3"):
            write_view(run, tip, [UNRELATED], [], book=False)
        answer = hardware.check_view(self.folder, "fullAdder", "hwdview")
        self.assertEqual(answer["message"], "Run hwdview proved 1 theorem; none of them applies fullAdder or a module it "
                                            "uses (andGate, fullAdder, orGate, xorGate).")
        self.assertEqual(answer["files"], [model.stored_folder(view_theorems(run, tip)) for tip in ("HWD2", "HWD3")])

    def test_check_view_of_a_specification_says_it_is_no_circuit(self):
        # A specification is refused by the compiler for what it is; the check names that, not a compile failure.
        make_hardware_run(model.RUNS_DIR, "hwdview", self.folder, book=False)
        answer = hardware.check_view(self.folder, "adderEq", "hwdview")
        self.assertFalse(answer["compiled"]["compiled"])
        self.assertEqual(answer["message"], "adderEq is a specification, a statement about circuits, not a circuit, so "
                                            "there is no circuit to check.")
        self.assertEqual(answer["theorems"], [])

    def test_check_view_without_the_tools_or_a_design_says_so(self):
        make_hardware_run(model.RUNS_DIR, "hwdview", self.folder, book=False)
        answer = hardware.check_view(self.folder, "swappedAdder", "hwdview")
        self.assertIn("does not compile to hardware", answer["message"])
        hardware.write_settings({})
        with patch.object(hardware.shutil, "which", without("yosys")):
            answer = hardware.check_view(self.folder, "fullAdder", "hwdview")
        self.assertIn("needs the hardware tools", answer["message"])

    def test_check_view_refuses_a_run_on_another_folder_and_a_missing_run(self):
        make_hardware_run(model.RUNS_DIR, "elsewhere", self.root / "other", book=False)
        with self.assertRaisesRegex(AssertionError, "works on the MPL folder .* not on this one"):
            hardware.check_view(self.folder, "fullAdder", "elsewhere")
        with self.assertRaisesRegex(AssertionError, "run nothing does not exist"):
            hardware.check_view(self.folder, "fullAdder", "nothing")


class RoutesTest(HardwareCase):
    def test_the_server_routes_reach_the_hardware_view(self):
        folder = make_hardware_folder(self.root / "mpls")
        fake = self.fake_suite()
        status = server.dispatch("POST", "/api/hardware/tools", {}, {"suite": str(fake)})
        self.assertEqual(status["suite"]["folder"], str(fake))
        self.assertEqual(server.dispatch("GET", "/api/hardware/tools", {}, None)["suite"]["source"], "setting")
        hardware.write_settings({hardware.SUITE_KEY: str(SUITE)})
        view = server.dispatch("POST", "/api/hardware/compile", {}, {"path": folder.as_posix(), "name": "orGate",
                                                                         "width": 4})
        self.assertEqual(view["design"]["top"], "orGate")
        make_hardware_run(model.RUNS_DIR, "hwdview", folder, book=False)
        view_theorems(model.RUNS_DIR / "hwdview").unlink()
        answer = server.dispatch("POST", "/api/hardware/check", {}, {"path": folder.as_posix(), "name": "orGate", "run": "hwdview",
                                                                       "width": 4})
        self.assertIn("has proved no theorems yet", answer["message"])

    def test_without_the_native_compiler_compile_and_check_name_it_and_do_nothing(self):
        import run_modes
        folder = make_hardware_folder(self.root / "mpls")
        hardware.write_settings({hardware.SUITE_KEY: str(SUITE)})
        missing = FileNotFoundError("Native executable not found. Looked for: GL_Quick_VS/GL_Quick/gl_quick.exe")
        with patch.object(run_modes, "_find_gl_quick_exe", side_effect=missing):
            with self.assertRaisesRegex(AssertionError, r"native compiler is missing \(Native executable not found\. "
                                                        r"Looked for: GL_Quick_VS/GL_Quick/gl_quick\.exe\); Compile to "
                                                        r"hardware translates the MPL with it\. Build it first .*; "
                                                        r"nothing was compiled to hardware$"):
                server.dispatch("POST", "/api/hardware/compile", {}, {"path": folder.as_posix(), "name": "orGate",
                                                                      "width": 4})
            make_hardware_run(model.RUNS_DIR, "hwdview", folder, book=False)
            with self.assertRaisesRegex(AssertionError, r"native compiler is missing .*; Check translates the MPL "
                                                        r"with it first\. Build it first .*; nothing was checked$"):
                server.dispatch("POST", "/api/hardware/check", {}, {"path": folder.as_posix(), "name": "orGate",
                                                                     "run": "hwdview", "width": 4})
        self.assertFalse(hardware.OUTPUT_ROOT.exists(), "nothing may be written without the native compiler")


class SynthesisTest(HardwareCase):
    def test_the_gate_netlist_holds_gates_only(self):
        work = self.root / "work"
        work.mkdir()
        shutil.copyfile(REPO_ROOT / "tests" / "fixtures" / "hardware" / "fullAdder.sv", work / "fullAdder.sv")
        views = hardware_check.synthesize(work / "fullAdder.sv", "fullAdder", work, SUITE)
        cells = json.loads(Path(views["gates_json"]).read_text(encoding="utf-8"))["modules"]["fullAdder"]["cells"]
        self.assertEqual(sorted(c["type"] for c in cells.values()), ["$_AND_", "$_AND_", "$_OR_", "$_XOR_", "$_XOR_"])


class PageFunctionsTest(unittest.TestCase):
    def test_the_pages_evaluation_functions_pass_under_node(self):
        node = shutil.which("node")
        self.assertIsNotNone(node, "node is required for this test: install Node.js from https://nodejs.org")
        done = subprocess.run([node, str(REPO_ROOT / "tests" / "hardware_view_test.js")], capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("32 of 32 tests passed", done.stdout)


if __name__ == "__main__":
    unittest.main()
