# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The MPL editor's hardware view: an MPL compiled to hardware, drawn, and checked against a run's proved theorems.

Compile to hardware (`compile_view`) runs the project's own
`gl_quick.exe --compile-hardware` on the open MPL, then Yosys and netlistsvg
(`hardware_check.synthesize`, `hardware_check.draw`): the page gets the
SystemVerilog, the compiler's circuit description (`.hw.json`), Yosys's
structure and gate netlists and their drawings, and evaluates the live view
from them in the browser.  Every compile with the tools is also reverse-compiled
(`reverse_compiler.round_trip_design`): the circuit must come back, through GL's
own compiler, as the definitions of its own names, so each compile tests both
directions.  An unsupported construction is the compiler's one error line, shown
word for word.

Check (`check_view`) compiles again and runs `hardware_check.check_design`
with the theorems a run proved: the theorems files of the views of the
branches of the run's tree (`theorem_files`), those of their theorems that
apply the design.  Each theorem is read in common notation
(`theorem_readings`) and linked to its page in the run's proof book when the
book states it (`book_pages`).

The hardware tools are machine-local: the OSS CAD Suite folder is a setting of
this GL folder (`SETTINGS_PATH`, changed in the GUI), else the environment
variable `GL_OSS_CAD_SUITE`, else the folder above `yosys` on the PATH
(`find_suite`); netlistsvg comes from the PATH.  A missing tool is a state of
a customer's computer, not an error: the view says what to install and how
(`tool_status`).  Outputs go to `files/hardware/` (`design_folder`), never into
the MPL folder.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from itertools import count
from pathlib import Path

import batch_folders
import generate_full_proof_graph
import hardware_check
import reverse_compiler
import run_tree
import tree_books
from configurator import model, mpl_check, notation, report
from proof_export.mpl import Atom, Conjunction, Implication, Negation, iter_atoms, map_arguments, parse_mpl, to_mpl

# The machine-local settings of this GL folder: the OSS CAD Suite folder.  Kept in the GL folder, never shipped
# (gitignored), so everything GL writes stays in its folder.
SETTINGS_PATH = model.PROJECT_ROOT / "files" / "machine_settings.json"
SETTINGS_FORMAT = "gl-machine-1"
SUITE_KEY = "oss_cad_suite"
# The variable the command line of `hardware_check.py` reads the suite from.
SUITE_ENVIRONMENT = "GL_OSS_CAD_SUITE"
# The programs of the suite the view runs (`hardware_check.tool`).
SUITE_PROGRAMS = ("yosys", "sby", "iverilog", "vvp", "slang")
SUITE_DOWNLOAD = "https://github.com/YosysHQ/oss-cad-suite-build/releases"
NODE_DOWNLOAD = "https://nodejs.org"
# Where the view writes: one folder per MPL folder and design (`design_folder`).
OUTPUT_ROOT = model.PROJECT_ROOT / "files" / "hardware"
# The widths, in cells, an array is drawn and read at in the view (`array_parameters`); its top index is the width less
# one.  The default is the width the round trip reads an array at.  Yosys and netlistsvg stay fast far beyond
# MOST_CELLS (the ripple carry, 2026-12-01: Yosys 4.7 s and both drawings 6.3 s at 32 cells, 4.1 s and 11 s at 64; the
# whole compile, the round trip included, 15.4 s at 4 cells and 18.6 s at 16); the bound keeps the live view usable,
# 65 input switches at 32 cells, and every word's number exact in the page, whose numbers are exact up to 53 bits.
LEAST_CELLS = 1
MOST_CELLS = 32
DEFAULT_CELLS = reverse_compiler.ROUND_TRIP_TOP_INDEX + 1
# What the native compiler's line says of a definition that is a specification, after the definition's name
# (`[compile-hardware] error adderEq: adderEq is a specification, …`); the editor's hardware view reads the same words.
SPECIFICATION = "is a specification, a statement about circuits, not a circuit"
# The name under which the proved theorems are read as one conjectures file (`theorem_readings`).
READINGS_FILE = "proved_theorems"
# The letters the readings name a theorem's variables with, after the anchor's slots: no i (an anchor numeral reads
# i<k>), no o (0), no s (the successor), no v and w (the processing's own names).
LETTERS = "abcdefghjklmnpqrtuxyz"

SUITE_MISSING = ("The OSS CAD Suite is not set up on this computer. GL uses its Yosys to draw the circuit diagrams, and "
                 "its SymbiYosys and Icarus Verilog to check the design against the proved theorems. Download the "
                 f"archive for this computer from {SUITE_DOWNLOAD} (on Windows oss-cad-suite-windows-x64-<date>.exe, "
                 "which unpacks itself), unpack it into a folder of your choice, and choose that folder with "
                 "Change…: the folder that holds bin and lib.")
NETLISTSVG_MISSING = ("netlistsvg is not installed: GL uses it to draw the circuit diagrams. Install Node.js from "
                      f"{NODE_DOWNLOAD}, run npm install -g netlistsvg in a terminal, then close the GUI's window and "
                      "start the GUI again, so that it finds the new program.")
# Where a suite folder came from, as the view names it.
SOURCES = {"setting": "chosen here", "environment": f"the environment variable {SUITE_ENVIRONMENT}",
           "path": "found on the PATH", "home": "the usual folder"}

# Compile and Check write into one design folder; one at a time.
_LOCK = threading.Lock()


def read_settings():
    """@brief The machine-local settings of this GL folder.

    @details
    `SETTINGS_PATH` holds one JSON object, format `gl-machine-1`, with the
    OSS CAD Suite folder under `oss_cad_suite`.  A GL folder where nothing was
    set has no such file.

    @return Dict of the settings (`oss_cad_suite` when set); empty when the file does not exist.
    @invariant An existing file has the format `gl-machine-1` and no other key (asserted).
    """
    if not SETTINGS_PATH.is_file():
        return {}
    document = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    assert document.get("format") == SETTINGS_FORMAT, f"{SETTINGS_PATH}: not a GL machine settings file"
    unknown = set(document) - {"format", SUITE_KEY}
    assert not unknown, f"{SETTINGS_PATH}: unknown settings {sorted(unknown)}"
    return {key: value for key, value in document.items() if key != "format"}


def write_settings(settings):
    """@brief Write the machine-local settings of this GL folder.

    @details
    Written only when the content changes (`model.write_text_if_changed`),
    with the format line first.

    @param settings Dict of the settings, `oss_cad_suite` at most.
    @return True when the file changed.
    @invariant Only known settings are written (asserted).
    """
    assert set(settings) <= {SUITE_KEY}, f"unknown settings {sorted(set(settings) - {SUITE_KEY})}"
    return model.write_text_if_changed(SETTINGS_PATH, model.dumps({"format": SETTINGS_FORMAT, **settings}))


def suite_program(folder, name):
    """@brief The path of one program in an OSS CAD Suite folder.

    @details
    The suite keeps its programs in `bin`, with `.exe` on Windows, as
    `hardware_check.tool` expects them.

    @param folder The suite's folder.
    @param name `yosys`, `sby`, `iverilog`, `vvp` or `slang`.
    @return The program's path; it may not exist.
    """
    return Path(folder) / "bin" / (f"{name}.exe" if os.name == "nt" else name)


def suite_problem(folder, source):
    """@brief What is wrong with a candidate OSS CAD Suite folder, in words for the view.

    @details
    A folder is usable when it holds every program the view runs
    (`SUITE_PROGRAMS` in `bin`).  The message names the first thing missing
    and where the folder came from, so the user knows what to change.

    @param folder The candidate folder, or None when no source names one.
    @param source Where it came from: a key of `SOURCES`, or None with no folder.
    @return None for a usable folder; else the message (`SUITE_MISSING` when there is no folder).
    """
    if folder is None:
        return SUITE_MISSING
    named = f"The OSS CAD Suite folder {folder} ({SOURCES[source]})"
    if not Path(folder).is_dir():
        return f"{named} does not exist. Choose the folder that holds bin and lib with Change…, or download the suite " \
               f"from {SUITE_DOWNLOAD}."
    for name in SUITE_PROGRAMS:
        program = suite_program(folder, name)
        if not program.is_file():
            return f"{named} has no {program.relative_to(folder)}: it is not an OSS CAD Suite folder. Choose the " \
                   f"folder that holds bin and lib with Change…, or download the suite from {SUITE_DOWNLOAD}."
    return None


def find_suite():
    """@brief The OSS CAD Suite folder this GL folder uses, and where it came from.

    @details
    In this order: the setting chosen in the GUI (`SETTINGS_PATH`), the
    environment variable `GL_OSS_CAD_SUITE`, the folder above `bin` of the
    `yosys` found on the PATH.  The first source that names a folder decides;
    whether that folder is usable is `suite_problem`'s answer.

    @return A pair (folder as a Path, source key of `SOURCES`), or (None, None) when no source names one.
    """
    settings = read_settings()
    if SUITE_KEY in settings:
        return Path(settings[SUITE_KEY]), "setting"
    if os.environ.get(SUITE_ENVIRONMENT):
        return Path(os.environ[SUITE_ENVIRONMENT]), "environment"
    yosys = shutil.which("yosys")
    if yosys:
        return Path(yosys).resolve().parent.parent, "path"
    return None, None


def netlistsvg_program():
    """@brief The netlistsvg program on the PATH.

    @details
    npm installs it into its global folder, which the Node.js installer puts
    on the PATH (`netlistsvg.cmd` on Windows); `hardware_check.draw` runs the
    same program.

    @return Its path, or None when it is not installed.
    """
    return shutil.which("netlistsvg")


def tool_status():
    """@brief The hardware tools of this computer, as the view shows them.

    @details
    The OSS CAD Suite folder of `find_suite` with what is wrong with it
    (`suite_problem`), and netlistsvg (`netlistsvg_program`).  Read anew at
    every call, so an installation or a changed setting shows at the next
    Compile to hardware.

    @return A dict: `suite` with `folder` (or None), `source` (a key of `SOURCES` or None), `from` (the source in
        words or None) and `problem` (None when usable, else what to do); `netlistsvg` with `program` (or None) and
        `problem`; `ready` (both usable); `settings` (the settings file, as the view names it).
    """
    folder, source = find_suite()
    problem = suite_problem(folder, source)
    program = netlistsvg_program()
    return {"suite": {"folder": None if folder is None else str(folder), "source": source,
                      "from": SOURCES.get(source), "problem": problem},
            "netlistsvg": {"program": program, "problem": None if program else NETLISTSVG_MISSING},
            "ready": problem is None and program is not None,
            "settings": model.stored_folder(SETTINGS_PATH)}


def set_suite_folder(text):
    """@brief The GUI's Change… of the OSS CAD Suite folder: save it as this GL folder's setting, or clear it.

    @details
    An empty text removes the setting, so the environment variable or the
    PATH decide again (`find_suite`).  A folder is saved only when it is a
    usable suite (`suite_problem`): a wrong folder is refused with what is
    missing.

    @param text The folder as the user typed or browsed it.
    @return The tool status after the change (`tool_status`).
    @invariant A relative path or a folder that is not a usable suite asserts with the reason.
    """
    settings = read_settings()
    text = text.strip()
    if not text:
        settings.pop(SUITE_KEY, None)
        write_settings(settings)
        return tool_status()
    folder = Path(text)
    assert folder.is_absolute(), f"choose the complete path of the OSS CAD Suite folder, not {text!r}"
    problem = suite_problem(folder, "setting")
    assert problem is None, problem
    settings[SUITE_KEY] = str(folder)
    write_settings(settings)
    return tool_status()


def design_folder(folder, name):
    """@brief The folder the hardware view writes one design of one MPL folder into.

    @details
    `files/hardware/<folder name>_<key>/<Name>/`, the key the first eight
    hexadecimal digits of the SHA-256 of the folder's stored form
    (`model.stored_folder`), so two MPL folders of the same name keep apart.
    It lies outside every MPL folder and is ignored by git.

    @param folder The MPL folder.
    @param name The MPL compiled to hardware.
    @return The design folder's path; it may not exist.
    """
    stored = model.stored_folder(folder)
    key = hashlib.sha256(stored.encode("utf-8")).hexdigest()[:8]
    leaf = re.sub(r"[^A-Za-z0-9_-]", "_", Path(folder).resolve().name) or "folder"
    return OUTPUT_ROOT / f"{leaf}_{key}" / name


def compile_design(folder, name, out):
    """@brief Run `gl_quick.exe --compile-hardware` on one MPL into a folder.

    @details
    The compiler prints one line: `[compile-hardware] <Name>: <k> modules ->
    <file>` and exit code 0, having written `<Name>.sv` and `<Name>.hw.json`;
    or, for a construction it does not support,
    `[compile-hardware] error <Definition>: …`, exit code 2 and no file.  Any
    other end is a broken folder or a compiler bug and stops here with the
    compiler's own words.  The compiler is the pipeline's
    (`run_modes._find_gl_quick_exe`); the server's routes assert that it
    exists before they call in here (`server.assert_native_compiler`), so a
    missing one is named with how to build it.

    @param folder The MPL folder (absolute).
    @param name The MPL.
    @param out The output folder; it exists.
    @return A pair (the compiler's line, True when it compiled).
    @invariant The compiler ends with exit code 0 or 2 and prints exactly one line of the documented form (asserted).
    """
    import run_modes
    done = subprocess.run([str(run_modes._find_gl_quick_exe()), "--compile-hardware", str(folder), name, str(out)],
                          cwd=model.PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    output = (done.stdout + done.stderr).strip()
    if done.returncode == 2:
        assert len(lines) == 1 and lines[0].startswith("[compile-hardware] error "), \
            f"gl_quick.exe --compile-hardware {name}: exit code 2 without its error line: {output[-2000:]}"
        return lines[0], False
    assert done.returncode == 0 and len(lines) == 1 and lines[0].startswith(f"[compile-hardware] {name}: "), \
        f"gl_quick.exe --compile-hardware {name} stopped with exit code {done.returncode}: {output[-2000:]}"
    return lines[0], True


def array_parameters(parameters, width):
    """@brief The parameter values the view draws and reads a design at: a module of words' top index from its width.

    @details
    A module of words has its top index n as its first parameter, and one
    cell (or element of each word) for each index 0..n, so `width` cells are
    drawn at n = width - 1.  A shift amount and a stride modulus (when the
    module has them) keep the values the design is read at
    (`reverse_compiler.ROUND_TRIP_SHIFT`, `ROUND_TRIP_MODULUS`).  A module of
    bits has no parameter, and a width does not concern it.

    @param parameters The design's parameters as `reverse_compiler.design_parameters` gives them, the top index
        first: nothing for a module of bits.
    @param width The number of cells, LEAST_CELLS to MOST_CELLS.
    @return Dict parameter name -> value, empty for a module of bits.
    @invariant A width outside LEAST_CELLS..MOST_CELLS and a design with more than three parameters assert.
    """
    assert isinstance(width, int) and LEAST_CELLS <= width <= MOST_CELLS, \
        f"an array is drawn at {LEAST_CELLS} to {MOST_CELLS} cells, not at {width!r}"
    assert len(parameters) <= 3, \
        f"a module of words has a top index and at most a shift amount and a modulus; this design has {sorted(parameters)}"
    values = dict(parameters)
    for parameter in list(values)[:1]:
        values[parameter] = width - 1
    return values


def _compile(folder, name, width):
    """@brief Compile to hardware without taking the view's lock: the body of `compile_view`, shared with `check_view`.

    @details
    The MPL and every MPL it uses must compile; the folder's MPLs are
    checked as saved (`mpl_check.check_folder`, its conjectures files left
    out: they do not concern the hardware).  Then the design folder is
    emptied, the native compiler writes into it, and with the tools there
    Yosys and netlistsvg add the two netlists and their drawings.  An array
    (a module of words with its top index as parameter) is drawn at `width`
    cells (`array_parameters`); its round trip reads it at the widths of
    `reverse_compiler.round_trip_design`, whatever width the view shows.

    @param folder The MPL folder (absolute).
    @param name The MPL.
    @param width The number of cells an array is drawn at (`array_parameters`).
    @return As `compile_view`.
    @invariant An MPL that is not in the folder, or that uses one that does not compile, asserts.
    """
    texts, interfaces, _conjectures = mpl_check.read_folder(folder)
    result = mpl_check.check_folder(texts, interfaces)
    assert name in result["mpls"], f"{name} is no MPL of {model.stored_folder(folder)}"
    failing = mpl_check.failing_uses(result, [name])
    others = [other for other in failing if other != name]
    assert not failing, (f"{name} uses MPLs that do not compile: {', '.join(others)}" if others else
                         f"{name} does not compile") + "; Compile lists the problems"
    out = design_folder(folder, name)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    line, compiled = compile_design(folder, name, out)
    tools = tool_status()
    payload = {"name": name, "folder": model.stored_folder(folder), "output": model.stored_folder(out), "line": line,
               "compiled": compiled, "systemverilog": None, "design": None, "parameters": None, "width": None,
               "diagrams": None, "round_trip": None, "tools": tools}
    if not compiled:
        return payload
    systemverilog = out / f"{name}.sv"
    payload["systemverilog"] = systemverilog.read_text(encoding="utf-8")
    payload["design"] = json.loads((out / f"{name}.hw.json").read_text(encoding="utf-8"))
    payload["parameters"] = array_parameters(reverse_compiler.design_parameters(systemverilog, name), width)
    payload["width"] = width if payload["parameters"] else None
    if tools["ready"]:
        suite, _source = find_suite()
        views = hardware_check.synthesize(systemverilog, name, out, suite, payload["parameters"])
        hardware_check.draw(Path(views["structure_json"]), out / "structure.svg")
        hardware_check.draw(Path(views["gates_json"]), out / "gates.svg")
        payload["diagrams"] = {
            "structure": json.loads(Path(views["structure_json"]).read_text(encoding="utf-8")),
            "structure_svg": (out / "structure.svg").read_text(encoding="utf-8"),
            "gates": json.loads(Path(views["gates_json"]).read_text(encoding="utf-8")),
            "gates_svg": (out / "gates.svg").read_text(encoding="utf-8")}
        trip = reverse_compiler.round_trip_design(systemverilog, name, folder, out / "reverse", suite)
        payload["round_trip"] = {"passed": trip["passed"], "lines": trip["lines"]}
    return payload


def compile_view(folder, name, width=DEFAULT_CELLS):
    """@brief Compile to hardware: the open MPL as SystemVerilog, its circuit description and its two drawings.

    @details
    The MPL and every MPL it uses must compile (the editor's Compile lists
    why not).  The design folder (`design_folder`) is emptied, then the
    native compiler writes into it (`compile_design`).  When the hardware
    tools are there (`tool_status`), Yosys makes the structure (one box per
    instance) and the AND/OR/XOR gate netlist, and netlistsvg draws both
    (`hardware_check.synthesize`, `draw`); without them the answer says what
    to install, the SystemVerilog shows all the same.  An array is drawn at
    `width` cells, the width the live view's control chose.

    @param folder The MPL folder (absolute), as saved: the editor saves first.
    @param name The MPL to compile.
    @param width The number of cells an array is drawn at, LEAST_CELLS to MOST_CELLS (`array_parameters`); a module
        of bits has no width.
    @return A dict: `name`, `folder` (stored form), `output` (the design folder as the view names it), `line` (the
        compiler's line, word for word), `compiled`, `systemverilog` and `design` (the `.hw.json` document; both None
        when it did not compile), `parameters` (the values the top module is drawn at: an array's top index, else
        empty; None when it did not compile), `width` (the cells an array is drawn at; None for a module of bits and
        when it did not compile), `diagrams` (None without the tools or without a compiled design; else `structure`
        and `gates`, Yosys's JSON netlists, with `structure_svg` and `gates_svg`, netlistsvg's drawings),
        `round_trip` (None without the tools or without a compiled design; else `passed` and `lines`, one per
        module, of `reverse_compiler.round_trip_design`) and `tools` (`tool_status`).
    @invariant An MPL that is not in the folder, or that uses one that does not compile, asserts; so does an array
        drawn at a width outside LEAST_CELLS..MOST_CELLS.
    """
    folder = Path(folder)
    assert folder.is_absolute() and folder.is_dir(), f"{folder} is not a folder"
    with _LOCK:
        return _compile(folder, name, width)


def theorem_files(run_name):
    """@brief The theorems files of a run: in the view of each branch of its tree, one per theorems folder.

    @details
    A run's batches form a tree (`run_tree`), and each batch keeps only its
    own outputs in its subfolder `files/runs/<run>/<batch>/`.  A branch, the
    path from the root batch to a tip, has its view
    `files/runs/<run>/proof_graphs/<tip>/` (`run_tree.view_dir`): the run
    writes it when it finishes the branch, joining the outputs of the
    branch's batches below one root (`run_tree.replay`), and the proof books
    are written from the views.  There every theorems folder of the branch's
    batches holds `theorems.txt` with the theorems those batches proved into
    it, as the last of them left it.  A batch writes into the folder its
    config names (`theorems_folder`, `theorems` when it names none; an
    incubator keeps `incubator/theorems`, `batch_folders`), and the folder
    belongs to the book of its batches (`tree_books.family_of`).  The
    branches come in tree order (`run_tree.tips`), the folders of a branch in
    the order of its path, each once.

    @param run_name The run.
    @return A list of pairs (book, path of a view's `theorems.txt`), the book `main` or `incubator`; a file does not
        exist before the run has finished its branch.
    @invariant The run's batches form one tree and name configs of the run (asserted by `run_tree` and
        `model.config_of`).
    """
    run = model.load_run(run_name)
    batches = {batch["name"]: batch for batch in run["batches"]}
    files = []
    for tip in run_tree.tips(run["batches"]):
        folders = {}
        for name in run_tree.root_path(run["batches"], tip):
            setting = model.config_of(run, batches[name]).get("theorems_folder") or batch_folders.MAIN_THEOREMS
            folders.setdefault(run_tree.folder_name(setting), tree_books.family_of(name))
        view = run_tree.view_dir(model.run_dir(run_name), tip)
        files += [(book, view / folder / "theorems.txt") for folder, book in folders.items()]
    return files


def _bound_in_order(expression):
    """@brief The variables an expression binds, in the order of its text.

    @details
    An implication's binder comes before its premise and its conclusion; the
    parts of a conjunction and the inside of a negation follow in text order.
    This is the order in which `theorems.txt` numbers a theorem's variables.

    @param expression A parsed expression (`proof_export.mpl`).
    @return The bound variables, in text order, each binding once.
    """
    if isinstance(expression, Implication):
        return list(expression.bound_variables) + _bound_in_order(expression.premise) + \
            _bound_in_order(expression.conclusion)
    if isinstance(expression, Conjunction):
        return [name for part in expression.parts for name in _bound_in_order(part)]
    if isinstance(expression, Negation):
        return _bound_in_order(expression.inner)
    return []


def named_theorem(theorem, anchor_parameters):
    """@brief A proved theorem with named variables, to be read in common notation.

    @details
    A run's `theorems.txt` numbers a theorem's variables 1, 2, 3, … in the
    order it binds them, the anchor's slots first.  The anchor's slots take
    the anchor's own parameter names (`N`, `i0`, `s`, `+`, …), so they read as
    the constants they are; every other variable takes the next letter of
    `LETTERS` in binding order that no anchor slot is named, then the letters
    again with 1, 2, … .  A theorem that already names its variables is
    renamed the same way.

    @param theorem The theorem as `theorems.txt` holds it.
    @param anchor_parameters The parameters of its anchor's interface line, in slot order.
    @return The theorem with the new names, whitespace-free.
    @invariant The theorem is an anchored implication whose first binder is exactly its anchor's arguments, and every
        argument is bound (asserted).
    """
    expression = parse_mpl("".join(theorem.split()))
    assert isinstance(expression, Implication) and isinstance(expression.premise, Atom) and \
        expression.premise.head.startswith("Anchor"), f"not an anchored theorem: {theorem}"
    assert list(expression.bound_variables) == list(expression.premise.arguments) and \
        len(anchor_parameters) == len(expression.premise.arguments), \
        f"the theorem does not bind its anchor's {len(anchor_parameters)} slots first: {theorem}"
    names = dict(zip(expression.premise.arguments, anchor_parameters))
    fresh = (name for round_ in count() for letter in LETTERS for name in [letter + (str(round_) if round_ else "")]
             if name not in anchor_parameters)
    for variable in _bound_in_order(expression):
        if variable not in names:
            names[variable] = next(fresh)
    unbound = sorted({argument for atom in iter_atoms(expression) for argument in atom.arguments} - set(names))
    assert not unbound, f"the theorem uses {', '.join(unbound)} without binding it: {theorem}"
    return to_mpl(map_arguments(expression, lambda variable: names[variable]))


def theorem_readings(folder, theorems):
    """@brief Proved theorems in common notation, read as the MPL editor reads supplied conjectures.

    @details
    Each theorem is named (`named_theorem`) and the named theorems are read as
    one conjectures file of the folder (`mpl_check.check_folder`, the reading
    of `notation.conjecture_readings`): the anchor premise dropped, the
    premises stacked before ⇒ and the conclusion, every atom through its MPL's
    notation.  A theorem whose MPLs do not all read gets no reading.

    @param folder The MPL folder the theorems are about.
    @param theorems The theorems as `theorems.txt` holds them.
    @return A pair of lists, one entry per theorem: the named theorems, and their readings (HTML) or None.
    @invariant Every theorem's anchor is an MPL of the folder, and the check reads one row per theorem (asserted).
    """
    texts, interfaces, _conjectures = mpl_check.read_folder(folder)
    anchors = {}
    named = []
    for theorem in theorems:
        anchor = parse_mpl("".join(theorem.split())).premise.head
        if anchor not in anchors:
            assert anchor in texts, f"the anchor {anchor} of a proved theorem is no MPL of {model.stored_folder(folder)}"
            anchors[anchor] = hardware_check.read_definition(Path(folder), anchor)[0]
        named.append(named_theorem(theorem, anchors[anchor]))
    if not named:
        return [], []
    result = mpl_check.check_folder(texts, interfaces, {READINGS_FILE: "\n".join(named)})
    rows = result["conjectures"][READINGS_FILE]["rows"]
    assert len(rows) == len(named), f"the readings hold {len(rows)} rows for {len(named)} theorems"
    return named, [row["common"] for row in rows]


def book_pages(run_name, theorems):
    """@brief The proof page of each theorem in the run's per-branch book of its theorems file.

    @details
    Each branch ending at `tip` of a run has its own self-contained proof book
    under `files/runs/<run>/books/<tip>/` (`main`) and optional `.../incubator/`
    (`incubator`), each numbered contiguously from chapter `0` (`tree_books`).
    For each family (`main` or `incubator`), up-to-date branches whose book has
    been written (`report.books`) are scanned via `tree_books.book_plan`, in
    reverse tree order so the first branch in tree order wins on statements
    several branches share.  The GUI serves each branch page under
    `/proofs/<run>/<tip>/chapter<N>.html` or
    `/proofs/<run>/<tip>/incubator/chapter<N>.html`.

    @param run_name The run.
    @param theorems Pairs (family, theorem): the family of the theorem's theorems file (`theorem_files`, `"main"` or
        `"incubator"`) and the theorem as `theorems.txt` holds it.
    @return One entry per theorem: the page's address, or None when no branch has written that book family or states
        such a theorem.
    @invariant Each graph of a written branch book has a book number for every row of its theorem list (asserted).
    """
    run = model.load_run(run_name)
    run_dir = model.run_dir(run_name)
    written_branches = report.books(run_name)
    states = tree_books.branch_states(run_dir, run["batches"])
    compiled_dir = model.compiled_dir(run)
    resolutions = {}
    for family in dict.fromkeys(family for family, _theorem in theorems):
        targets = {}
        prefix = "incubator/" if family == "incubator" else ""
        # Reverse tree order so the first branch in tree order keeps a statement shared across branches.
        for entry in reversed(written_branches):
            if not entry[family]:
                continue
            tip = entry["tip"]
            plan = tree_books.book_plan(run_dir, run["batches"], tip, family, states, compiled_dir)
            if plan is None:
                continue
            entries = generate_full_proof_graph.read_theorem_list(plan["proc_dir"] / "global_theorem_list.txt")
            numbers = plan["numbers"]
            assert len(entries) == len(numbers), \
                f"branch {tip}: the {family} book numbers {len(numbers)} rows, its theorem list holds {len(entries)}"
            targets.update({
                name: f"/proofs/{run_name}/{tip}/{prefix}chapter{number}.html"
                for (name, *_rest), number in zip(entries, numbers)
            })
        resolutions[family] = (targets, generate_full_proof_graph._theorem_shape_targets(targets))
    pages = []
    for family, theorem in theorems:
        targets, shapes = resolutions[family]
        pages.append(targets.get(theorem) or shapes.get(generate_full_proof_graph._alpha_normalize_theorem_expr(theorem)))
    return pages


def changed_since(folder, names, since):
    """@brief The MPL files among `names` changed after a moment.

    @details
    A run proves its theorems about the MPLs as they were when it ran.  An
    MPL file of the design or of the theorems written after the theorems
    file may say something else now: the view names it, so a failing check
    is read with that in mind.

    @param folder The MPL folder.
    @param names MPL names (atomic names allowed: they have no file).
    @param since A modification time (seconds since the epoch).
    @return The changed MPLs' names, sorted.
    """
    return sorted(name for name in set(names)
                  if (Path(folder) / f"{name}.mpl").is_file() and (Path(folder) / f"{name}.mpl").stat().st_mtime > since)


def check_view(folder, name, run_name, width=DEFAULT_CELLS):
    """@brief Check: the open MPL compiled to hardware and checked against the theorems a run proved.

    @details
    The run must work on this MPL folder, since its theorems are about the
    folder's definitions.  The MPL is compiled again (`_compile`), so the
    check reads exactly the saved MPLs.  The theorems files of the views of
    the run's branches (`theorem_files`) give the theorems, each once, in the
    order of the first file that holds it (branches share the theorems of
    their common batches); those that apply a module of the design
    (`hardware_check.uses_design`) are checked with
    `hardware_check.check_design` into `check_<run>/` of the design folder:
    SymbiYosys and Icarus per theorem, the netlist equivalence, the reverse
    compilation of the design and the flipped truth-table rows (each caught by a
    theorem and by reverse compilation).  Without the hardware tools, without a design, without
    theorems files (no branch finished) or without a theorem that applies the design, the answer
    says so plainly (`message`) and nothing is run.

    @param folder The MPL folder (absolute), as saved.
    @param name The MPL.
    @param run_name The run whose theorems are checked.
    @param width The number of cells an array is drawn at when it is compiled again (`compile_view`): the width the
        view shows, so the check keeps its drawings.
    @return A dict: `run`, `compiled` (as `compile_view`), `files` (the theorems files read, as the view names them),
        `message` (None when the check ran), `theorems` (per checked theorem: `theorem`, `named`, `common`, `page`,
        `status` (`checked` or `unsupported`), `reason`, `check`, `inputs`, `symbiyosys`, `icarus`),
        `equivalence`, `round_trip` (`passed`, `lines`), `mutants` (`caught`, `total`, `missed`, `reverse_caught`,
        `reverse_missed`), `passed`, `summary` (lines), `report` (the
        report file), `changed` (MPLs of the design or the theorems changed after their theorems file) and
        `seconds`.
    @invariant A run that does not exist or works on another MPL folder asserts.
    """
    folder = Path(folder)
    assert folder.is_absolute() and folder.is_dir(), f"{folder} is not a folder"
    assert run_name in model.list_runs(), f"run {run_name} does not exist"
    run = model.load_run(run_name)
    assert model.mpl_folder(run).resolve() == folder.resolve(), \
        f"run {run_name} works on the MPL folder {run['mpl_folder']}, not on this one: its theorems are about other " \
        "definitions; choose a run on this folder"
    started = time.perf_counter()
    with _LOCK:
        compiled = _compile(folder, name, width)
        answer = {"run": run_name, "compiled": compiled, "files": [], "message": None, "theorems": [],
                  "equivalence": None, "round_trip": None, "mutants": None, "passed": None, "summary": [],
                  "report": None, "changed": [], "seconds": None}
        if not compiled["compiled"]:
            specification = compiled["line"].startswith(f"[compile-hardware] error {name}: {name} {SPECIFICATION}")
            answer["message"] = f"{name} {SPECIFICATION}, so there is no circuit to check." if specification else \
                f"{name} does not compile to hardware (the compiler's line above), so there is nothing to check."
            return answer
        if not compiled["tools"]["ready"]:
            answer["message"] = "The check needs the hardware tools; see above what to install."
            return answer
        if compiled["parameters"]:
            kind = {module["name"]: module["kind"] for module in compiled["design"]["modules"]}[name]
            what = {"array": "an array of cells over words", "wiring": "a wiring array over words",
                    "guarded_array": "a guarded array over words",
                    "array_structure": "a structure of arrays over words"}[kind]
            answer["message"] = f"{name} is an array of cells over words. The check of proved theorems against the " \
                                "circuit reads modules of bits only; the round trip above is the test of an array." \
                if kind == "array" else \
                f"{name} is {what}. The check of proved theorems against the circuit reads " \
                "modules of bits only; the round trip above is the test of a module of words."
            return answer
        files = [(book, path) for book, path in theorem_files(run_name) if path.is_file()]
        answer["files"] = [model.stored_folder(path) for _book, path in files]
        if not files:
            answer["message"] = f"Run {run_name} has proved no theorems yet: none of its theorems files exists, " \
                                "since the run writes them when it finishes a branch of its tree. Start it on the run " \
                                "page; its theorems about the design are then checked here."
            return answer
        out = design_folder(folder, name)
        modules = hardware_check.load_design(out / f"{name}.hw.json", folder)
        proved, applying = set(), []
        for book, path in files:
            for line in path.read_text(encoding="utf-8").splitlines():
                theorem = line.strip()
                if theorem and theorem not in proved:
                    proved.add(theorem)
                    if hardware_check.uses_design(theorem, modules):
                        applying.append((book, path, theorem))
        if not applying:
            answer["message"] = f"Run {run_name} proved {len(proved)} theorem{'s' if len(proved) != 1 else ''}; none " \
                                f"of them applies {name} or a module it uses ({', '.join(sorted(modules))})."
            return answer
        suite, _source = find_suite()
        checked = hardware_check.check_design(out / f"{name}.sv", out / f"{name}.hw.json", folder,
                                              [theorem for _book, _path, theorem in applying],
                                              out / f"check_{run_name}", suite)
        named, readings = theorem_readings(folder, [theorem for _book, _path, theorem in applying])
        pages = book_pages(run_name, [(book, theorem) for book, _path, theorem in applying])
        assert len(checked["theorems"]) == len(applying), "the check reports one entry per theorem that applies"
        for (_book, _path, theorem), entry, name_form, reading, page in zip(applying, checked["theorems"], named,
                                                                            readings, pages):
            assert entry["theorem"] == theorem, "the check reports the theorems in their order"
            item = {"theorem": theorem, "named": name_form, "common": reading, "page": page}
            # The report's two kinds of entry (`hardware_check.check_design`, read so by `hardware_check.summary`).
            if entry.get("status") == "unsupported":
                item.update({"status": "unsupported", "reason": entry["reason"], "check": None, "inputs": None,
                             "symbiyosys": None, "icarus": None})
            else:
                item.update({"status": "checked", "reason": None, "check": entry["check"], "inputs": entry["inputs"],
                             "symbiyosys": entry["symbiyosys"], "icarus": entry["icarus"]})
            answer["theorems"].append(item)
        used = set(modules)
        for _book, _path, theorem in applying:
            used |= notation.heads(parse_mpl("".join(theorem.split())))
        oldest = min(path.stat().st_mtime for _book, path, _theorem in applying)
        answer["changed"] = changed_since(folder, used, oldest)
        caught = [mutant for mutant in checked["mutants"] if mutant["caught_by"]]
        reversed_ = [mutant for mutant in checked["mutants"] if mutant["reverse_caught"]]
        answer.update({"equivalence": checked["equivalence"],
                       "round_trip": {"passed": checked["round_trip"]["passed"],
                                      "lines": checked["round_trip"]["lines"]},
                       "mutants": {"caught": len(caught), "total": len(checked["mutants"]),
                                   "missed": [m["mutant"] for m in checked["mutants"] if not m["caught_by"]],
                                   "reverse_caught": len(reversed_),
                                   "reverse_missed": [m["mutant"] for m in checked["mutants"]
                                                      if not m["reverse_caught"]]},
                       "report": model.stored_folder(out / f"check_{run_name}" / "hardware_check.json")})
        answer["summary"], answer["passed"] = hardware_check.summary(checked)
    answer["seconds"] = round(time.perf_counter() - started, 1)
    return answer
