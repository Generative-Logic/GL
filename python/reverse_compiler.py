# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""@brief Reverse compiler: a circuit back into GL binary entities, their names and, for new ones, MPL.

@details
The hardware compiler (`gl_quick.exe --compile-hardware`) turns MPL into
SystemVerilog.  This module goes the other way, on a path of its own:

* **Circuit.**  The input is a circuit: a Yosys JSON netlist of single-bit
  ports and words (ports of several bits), gate cells (``$_AND_``,
  ``$_NOT_`` and the other fine-grained gates) and instances of the
  circuit's own modules.  `circuit_from_sv`
  makes one from SystemVerilog (hierarchy kept, every module's own logic
  mapped to AND and NOT gates); a circuit from any other source works the
  same.  Names in the circuit are never used to decide what a module is.
* **Recovery.**  A module of gates is evaluated on every input row: a total
  truth table (`truth_table`).  A module of instances is a netlist: each
  internal net is a witness, each instance an application (`netlist`).  A
  parametric module is an array: words over the indices 0..n and one cell
  for every index.  It is read from its source, before any elaboration
  (`source_tree`, `source_array`: slang's syntax tree keeps the parameter,
  the ranges and the loop), so the statement holds for every width and no
  width is guessed from; Yosys's circuit of it must then be that array at
  the widths it is built at (`array_instance`).  A word that the ports
  show completely is a parameter, an inner word a witness of an existence
  (`array_statement`); the expression types the words and states the cell
  for every index (`array_body`, `witness_body`), the shape of the
  ladder's ``rippleCarry.mpl``.  Callees are recovered before their
  callers.
* **GL binary first.**  Each recovered module becomes the expression GL's
  compiler reads (`table_body`, `chain_body`) and goes through GL's own
  compiler with the run's GL binary loaded (`gl_quick.exe --reverse-names`,
  `native_names`): a body GL already holds comes back under its existing
  name, public or numbered; a new body is minted as a numbered entity with
  its complete rule lists.  GL's reuse key holds a body whatever the order
  of the witnesses of its existence chain, the orientation of its
  equalities and which of several public names of one entity it applies,
  so each module is offered once (`chain_order`).  The exported binary
  holds every entity.
* **MPL.**  A module named by an existing MPL takes that MPL.  Any other
  entity gets an MPL written from its binary entry (`entity_mpl`): the
  numbered parts expanded into MPL, a public name chosen (`public_name`),
  its interface and an automatic common notation (`automatic_notation`), in
  an output MPL folder next to a copy of the source folder; the editor's
  checker reads the folder (`mpl_check.check_saved_folder`) and every
  module's definition reads in common notation
  (`notation.definition_reading`).
* **Round trip.**  With ``--verify``, every module of a circuit GL emitted
  must come back as the existing definition of its own name; anything else
  fails.

Unsupported circuit constructions (words of a fixed width, a module of
words that comes without its source, an array with two inner words, a
module mixing gates and instances, combinational loops, a netlist whose
last witness has no application after it) are a defined result
(`Unsupported`), reported with the module.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from configurator import compiler as batch_compiler
from configurator import model, mpl_check
from configurator import notation as notation_reader
from configuration_reader import split_mpl_definition
from hardware_check import run_tool, suite_environment, tool
from proof_export.mpl import parse_mpl

REPORT_FORMAT = "gl-reverse-compilation-2"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
def _not(a):
    """@brief Three-valued NOT: 0, 1, or None for an unknown (don't-care) value.

    @param a 0, 1 or None.
    @return The negation, None when unknown.
    """
    return None if a is None else 1 - a


def _and(a, b):
    """@brief Three-valued AND: 0 as soon as one input is 0.

    @param a 0, 1 or None.
    @param b 0, 1 or None.
    @return The conjunction, None when it depends on an unknown value.
    """
    return 0 if 0 in (a, b) else None if None in (a, b) else 1


def _or(a, b):
    """@brief Three-valued OR: 1 as soon as one input is 1.

    @param a 0, 1 or None.
    @param b 0, 1 or None.
    @return The disjunction, None when it depends on an unknown value.
    """
    return 1 if 1 in (a, b) else None if None in (a, b) else 0


def _xor(a, b):
    """@brief Three-valued XOR.

    @param a 0, 1 or None.
    @param b 0, 1 or None.
    @return The exclusive or, None when an input is unknown.
    """
    return None if None in (a, b) else a ^ b


def _mux(a, b, s):
    """@brief Three-valued multiplexer: B when S is 1, A when S is 0, their common value when S is unknown.

    @param a The value for S = 0.
    @param b The value for S = 1.
    @param s The select, 0, 1 or None.
    @return The selected value, None when it depends on an unknown value.
    """
    if s is None:
        return a if a == b else None
    return b if s else a


# Fine-grained Yosys gate cells: input pins in order and the gate's three-valued function (an unknown value,
# Yosys's don't-care `x`, is None; it may feed a gate only where it cannot change an output).
GATE_CELLS = {
    "$_BUF_": (("A",), lambda a: a),
    "$_NOT_": (("A",), _not),
    "$_AND_": (("A", "B"), _and),
    "$_OR_": (("A", "B"), _or),
    "$_XOR_": (("A", "B"), _xor),
    "$_NAND_": (("A", "B"), lambda a, b: _not(_and(a, b))),
    "$_NOR_": (("A", "B"), lambda a, b: _not(_or(a, b))),
    "$_XNOR_": (("A", "B"), lambda a, b: _not(_xor(a, b))),
    "$_ANDNOT_": (("A", "B"), lambda a, b: _and(a, _not(b))),
    "$_ORNOT_": (("A", "B"), lambda a, b: _or(a, _not(b))),
    "$_MUX_": (("A", "B", "S"), _mux),
}
UNKNOWN_BITS = ("x", "z")
# Cells that carry no logic: Yosys's record of a flattened instance.
IGNORED_CELLS = frozenset({"$scopeinfo"})
BIT_CONSTANTS = ("i0", "i1")
# The names an array's expression gives the number set, the successor function and the addition (the names of
# the ladder's MPLs; GL's reuse key does not depend on them).
STRUCTURE = ("N", "s", "+")
# The top index a width-parametric design is elaborated at for its round trip: four cells.
ROUND_TRIP_TOP_INDEX = 3
# Further top indices at which the round trip checks Yosys's circuit against the loop its source states.
ROUND_TRIP_WIDTHS = (0, 1)
# The MPL that types a word and the atomic MPL that reads a function value (the hardware compiler's names).
WORD_TYPING = "sequence"
FUNCTION_VALUE = "in2"
# slang's nodes that only wrap an expression, with the key of the wrapped expression.
SOURCE_WRAPPERS = {"ParenthesizedExpression": "expression", "SimplePropertyExpr": "expr", "SimpleSequenceExpr": "expr"}
# GL compiles a truth table as an or of its rows, at most kMaxReducedOrLeaves (8) rows (parameters.hpp): 3 inputs.
MAX_TABLE_INPUTS = 3
# An entity has at most MAX_ARITY (16) arguments (parameters.hpp); a module's expression may use the bit constants,
# its ports and its witnesses.
MAX_VARIABLES = 16
NUMBERED = re.compile(r"^(or|and|existence|implication)([0-9]+)$")
COMPACT = re.compile(r"^(!*)\(([^\[\]()]+)\[([^\[\]]*)\]\)$")
# Variable names the reverse compiler never writes: anchor constants and operations, GL's internal variable
# names (v<k>, w<k>, u_<k>) and the bit constants.
RESERVED_VARIABLE = re.compile(r"^(?:[vVwW][0-9]+|u_.*|comp_.*|i[0-9]+|s|N|id)$")
VARIABLE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
WITNESS_LETTERS = "tuvwrqpomlkjhgfed"


class Unsupported(Exception):
    """@brief A circuit construction the reverse compiler does not read yet, with the reason.

    @details Raised while a module is recovered: a multi-bit or bidirectional
    port, a cell of unknown type, a module mixing gate cells and instances, a
    combinational loop, a net without a driver or with two, a netlist whose
    last witness has no application after it.  It is a defined result,
    reported for the module, never a crash.
    """


@dataclass(frozen=True)
class Port:
    """@brief One port of a circuit module: a single bit or a word.

    @details For a single bit, ``bit`` is the Yosys net number (or a constant
    ``"0"`` / ``"1"`` when Yosys tied the port to a constant) and ``bits`` is
    empty.  For a word, ``bit`` is None, ``bits`` holds its elements from the
    lowest index and ``offset`` is that index (Yosys's ``offset``; 0 unless
    the range starts higher, as in ``[n+1:1]``).
    """

    name: str
    direction: str
    bit: object
    bits: tuple = ()
    offset: int = 0


@dataclass(frozen=True)
class Cell:
    """@brief One cell of a circuit module: a gate or an instance of another module.

    @details ``connections`` maps each pin to its list of bits, as Yosys
    writes them; ``index`` is the cell's position in the module.
    """

    name: str
    type: str
    connections: dict
    index: int


@dataclass
class CircuitModule:
    """@brief One module of a circuit: ports in declaration order, cells, visible net names.

    @details ``netnames`` maps a net number to the first visible name Yosys
    kept for it; names are only used to make the written MPL readable.
    """

    name: str
    ports: list
    cells: list
    netnames: dict = field(default_factory=dict)

    def inputs(self) -> list:
        """@brief The input ports in declaration order.

        @return The ports whose direction is ``input``.
        """
        return [port for port in self.ports if port.direction == "input"]

    def outputs(self) -> list:
        """@brief The output ports in declaration order.

        @return The ports whose direction is ``output``.
        """
        return [port for port in self.ports if port.direction == "output"]


@dataclass
class Application:
    """@brief One instance of a netlist module, read as an MPL application.

    @details ``connections`` maps each pin of the callee to a net reference of
    the caller: ``("port", name)``, ``("const", "i0" | "i1")`` or
    ``("wire", net)``.  ``witnesses`` are the internal nets the instance
    drives, in the callee's port order: the witnesses its binder introduces.
    """

    cell: Cell
    callee: str
    connections: dict
    witnesses: list


@dataclass
class Netlist:
    """@brief A module of instances: its applications and the dependencies among the binders.

    @details ``binders`` are the applications that drive witnesses, ``finals``
    the others; ``depends[i]`` holds the binders whose witnesses binder i
    reads (indices into ``binders``).
    """

    applications: list
    binders: list
    finals: list
    depends: list


@dataclass
class SourceWord:
    """@brief One word a parametric module declares in its source: a port or an inner net.

    @details ``direction`` is ``input``, ``output`` or ``inner``.  ``high`` is
    the word's last index minus the top index (0 for ``[n:0]``, 1 for
    ``[n+1:0]``), ``low`` its first index (0, or 1 for the output half
    ``[n+1:1]`` of a word whose element 0 is an input bit).
    """

    name: str
    direction: str
    high: int
    low: int


@dataclass
class SourceArray:
    """@brief A parametric module as its source states it: words over the indices and one cell for every index.

    @details ``parameter`` is the top index, ``index`` the loop variable,
    ``callee`` the cell module.  ``words`` maps each declared word to its
    `SourceWord` (ports in port order, then inner nets), ``bits`` each
    one-bit port to its direction, ``order`` lists the ports.  ``pins`` maps
    each port of the cell to ``("word", word, 0 | 1)`` (the element at the
    loop's index or at the next one) or ``("const", "i0" | "i1")``.  The
    continuous assigns: ``drives`` maps an inner word to what its element 0
    is (``("bit", input port)`` or ``("const", constant)``), ``reads`` lists
    ``(output bit, word, place)`` with the place ``("zero",)`` or
    ``("top", 0 | 1)``, ``slices`` maps an output word ``[n+1:1]`` to the
    inner word whose elements from 1 on it shows.  ``checked`` collects the
    cell counts at which an elaborated circuit was found to be this array
    (`array_instance`).
    """

    module: str
    parameter: str
    index: str
    callee: str
    words: dict
    bits: dict
    order: list
    pins: dict
    drives: dict
    reads: list
    slices: dict
    checked: list = field(default_factory=list)


@dataclass
class ArrayWord:
    """@brief One word of an array's statement.

    @details ``port`` is the word's declared name in the source (the key the
    cell's pins use), ``name`` its variable in the expression, ``long``
    whether it reaches the index after the top index, ``order`` its place
    among the module's ports (an inner word that is no port stands after
    them) and ``direction`` ``input``, ``output`` or ``inner``.
    """

    port: str
    name: str
    long: bool
    order: int
    direction: str = "input"


@dataclass
class ArrayNet:
    """@brief What an array module states: its words, its cell, and what its one-bit ports are.

    @details ``callee`` is the cell module; ``words`` the words in typing
    order (the words of the indices 0..n in port order, then the longer
    ones); ``pins`` maps each port of the cell to
    ``("word", declared word, 0 | 1)`` or ``("const", "i0" | "i1")``.
    ``witness`` is the declared name of the inner word that the ports do not
    show completely (None when every word is at the ports): an existence
    binds it.  ``facts`` lists ``(place, value, declared word)``: the word's
    element at the place (``("zero",)``, ``("top", 0)`` or ``("top", 1)``) is
    the value, a one-bit port's variable or a constant.  ``bits`` lists
    ``(port position, variable, direction)`` of the one-bit ports that are
    parameters of the statement.
    """

    callee: str
    words: list
    pins: dict
    witness: str | None = None
    facts: list = field(default_factory=list)
    bits: list = field(default_factory=list)


@dataclass
class Recovered:
    """@brief What the reverse compiler made of one circuit module.

    @details ``kind`` is ``table``, ``netlist`` or ``array``; ``variables``
    maps each port to the variable name the module's expression uses;
    ``body`` is the expression offered to GL; ``status`` and ``compact`` GL's
    answer for it; ``matches`` the hardware definitions GL compiles to
    exactly that compact (`definition_matches`); ``parameters`` are an
    array's expression parameters (`array_parameters`), ``source`` its
    reading from the source and ``cells`` the cell count of the circuit it
    was checked against.  An array with an inner word is named in two steps:
    ``part_body`` is its cells' statement over all its words, with GL's
    answer ``part_status``, ``part_compact`` and the definitions that part
    is (``part_matches``); ``body`` then binds the inner word.
    """

    module: CircuitModule
    kind: str
    variables: dict
    rows: list = field(default_factory=list)
    netlist: Netlist | None = None
    array: ArrayNet | None = None
    parameters: list = field(default_factory=list)
    body: str = ""
    status: str = ""
    compact: str = ""
    matches: list = field(default_factory=list)
    source: SourceArray | None = None
    cells: int | None = None
    part_body: str = ""
    part_status: str = ""
    part_compact: str = ""
    part_matches: list = field(default_factory=list)


def load_circuit(path: Path) -> dict:
    """@brief Read a Yosys JSON netlist into circuit modules.

    @details Every port is an input or an output: one bit, or a word (several
    bits, or a range that does not start at 0); `$scopeinfo` cells are left
    out; visible net names (``hide_name`` 0, one bit) are kept for readable
    witness names.

    @param path The Yosys JSON file.
    @return Dict module name -> `CircuitModule`, in the file's order.
    @invariant The file is a Yosys JSON netlist with a ``modules`` object (asserted).
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    assert "modules" in document, f"{path}: not a Yosys JSON netlist"
    modules = {}
    for name, body in document["modules"].items():
        ports = []
        for port_name, port in body.get("ports", {}).items():
            if port["direction"] not in ("input", "output"):
                raise Unsupported(f"{name}: port {port_name} is {port['direction']}")
            if len(port["bits"]) == 1 and not port.get("offset", 0):
                ports.append(Port(port_name, port["direction"], port["bits"][0]))
                continue
            if port.get("upto", 0):
                raise Unsupported(f"{name}: port {port_name} counts its bits upwards")
            ports.append(Port(port_name, port["direction"], None, tuple(port["bits"]), int(port.get("offset", 0))))
        cells = [Cell(cell_name, cell["type"], cell["connections"], index)
                 for index, (cell_name, cell) in enumerate(body.get("cells", {}).items())
                 if cell["type"] not in IGNORED_CELLS]
        netnames = {}
        for net_name, net in body.get("netnames", {}).items():
            if not net.get("hide_name", 0) and len(net["bits"]) == 1 and isinstance(net["bits"][0], int):
                netnames.setdefault(net["bits"][0], net_name)
        modules[name] = CircuitModule(name, ports, cells, netnames)
    return modules


def circuit_from_sv(design: Path, top: str, work: Path, suite: Path, parameters: dict | None = None) -> Path:
    """@brief Make the circuit of a SystemVerilog design with Yosys: hierarchy kept, own logic as AND and NOT gates.

    @details The design is copied into ``work``; Yosys reads it, keeps one
    module per SystemVerilog module (``hierarchy -check``), turns processes
    and word-level cells into gates (``proc``, ``techmap``) and every gate
    into AND and NOT (``aigmap``), and writes the JSON netlist.  A top with
    parameters (an array's top index) is elaborated at the given values
    (``-chparam``); the module keeps its name.

    @param design The SystemVerilog file.
    @param top Its top module.
    @param work The working folder (created).
    @param suite The OSS CAD Suite folder.
    @param parameters Dict parameter name -> integer value of the top module, or None.
    @return The circuit file ``<top>.circuit.json`` in ``work``.
    @invariant Yosys succeeds on the design (asserted; its log is ``<top>.circuit.yosys.log``).
    """
    work.mkdir(parents=True, exist_ok=True)
    local = work / design.name
    if design.resolve() != local.resolve():
        shutil.copyfile(design, local)
    circuit = work / f"{top}.circuit.json"
    values = "".join(f" -chparam {name} {int(value)}" for name, value in (parameters or {}).items())
    script = (f"read_verilog -sv {local.name}; hierarchy -check -top {top}{values}; proc; opt_clean; techmap; aigmap; "
              f"opt_clean; write_json {circuit.name}")
    code, _, _ = run_tool([tool(suite, "yosys"), "-q", "-p", script], work, suite_environment(suite),
                          f"{top}.circuit.yosys.log")
    assert code == 0 and circuit.is_file(), f"yosys failed on {design}; see {work / (top + '.circuit.yosys.log')}"
    return circuit


def callees_first(modules: dict, top: str) -> list:
    """@brief The modules the top reaches, each after every module it instantiates.

    @param modules The circuit's modules.
    @param top The top module's name.
    @return Module names, callees before callers, ties in the circuit's order.
    @invariant The top is a module of the circuit (asserted); instances form no cycle (`Unsupported`).
    """
    assert top in modules, f"the circuit has no module {top}"
    order, state = [], {}

    def visit(name):
        if state.get(name) == "done":
            return
        if state.get(name) == "active":
            raise Unsupported(f"{name}: instantiates itself through other modules")
        state[name] = "active"
        for cell in modules[name].cells:
            if cell.type in modules:
                visit(cell.type)
        state[name] = "done"
        order.append(name)

    visit(top)
    return order


def module_kind(module: CircuitModule, modules: dict) -> str:
    """@brief Whether a module is a table (gate cells only), a netlist (instances only) or an array (words).

    @param module The module.
    @param modules All modules of the circuit (an instance's type names one of them).
    @return ``table``, ``netlist`` or ``array``.
    @invariant Every cell is a known gate or an instance; a module does not mix both; a module with words
        consists of instances only (`Unsupported`).
    """
    unknown = sorted({cell.type for cell in module.cells if cell.type not in GATE_CELLS and cell.type not in modules})
    if unknown:
        raise Unsupported(f"{module.name}: cells of unknown type {', '.join(unknown)}")
    gates = any(cell.type in GATE_CELLS for cell in module.cells)
    instances = any(cell.type in modules for cell in module.cells)
    if gates and instances:
        raise Unsupported(f"{module.name}: mixes gate cells and module instances")
    wide = [port for port in module.ports if port.bits]
    if wide:
        if not instances:
            raise Unsupported(f"{module.name}: port {wide[0].name} has {len(wide[0].bits)} bits; a word is read on an "
                              "array of cells only, from its source")
        return "array"
    return "netlist" if instances else "table"


def truth_table(module: CircuitModule) -> list:
    """@brief Evaluate a module of gate cells on every input row.

    @details Inputs in port order, the first input the most significant bit,
    rows ascending (the order of the hardware compiler's case items).  Gates
    are evaluated in dependency order from the outputs, in three values: a
    don't-care bit (``x``, ``z``) is unknown, and it may only reach gates
    whose output it cannot change (a full ``case`` leaves such paths).

    @param module A table module.
    @return List of (input bits, output bits) per row.
    @invariant At least one input and at most `MAX_TABLE_INPUTS`; one driver per net; no loop; every output
        depends only on inputs and constants and is defined on every row (`Unsupported`).
    """
    inputs, outputs = module.inputs(), module.outputs()
    if not inputs:
        raise Unsupported(f"{module.name}: no input port")
    if not outputs:
        raise Unsupported(f"{module.name}: no output port")
    if len(inputs) > MAX_TABLE_INPUTS:
        raise Unsupported(f"{module.name}: {len(inputs)} inputs are too many for a truth table GL compiles "
                          f"(at most {MAX_TABLE_INPUTS})")
    drivers = {}
    for cell in module.cells:
        output = cell.connections["Y"]
        assert len(output) == 1, f"{module.name}.{cell.name}: a gate output of {len(output)} bits"
        if output[0] in drivers:
            raise Unsupported(f"{module.name}: net {output[0]} has two drivers")
        drivers[output[0]] = cell
    order, state = [], {}

    def visit(bit):
        if not isinstance(bit, int) or bit not in drivers or state.get(bit) == "done":
            return
        if state.get(bit) == "active":
            raise Unsupported(f"{module.name}: combinational loop through net {bit}")
        state[bit] = "active"
        cell = drivers[bit]
        for pin in GATE_CELLS[cell.type][0]:
            visit(cell.connections[pin][0])
        state[bit] = "done"
        order.append(cell)

    for port in outputs:
        visit(port.bit)
    rows = []
    for values in itertools.product((0, 1), repeat=len(inputs)):
        nets = {port.bit: value for port, value in zip(inputs, values)}

        def value_of(bit):
            if bit in ("0", "1"):
                return int(bit)
            if bit in UNKNOWN_BITS:
                return None
            if bit not in nets:
                raise Unsupported(f"{module.name}: an output depends on net {bit!r}, which no input or gate drives")
            return nets[bit]

        for cell in order:
            pins, function = GATE_CELLS[cell.type]
            nets[cell.connections["Y"][0]] = function(*(value_of(cell.connections[pin][0]) for pin in pins))
        result = tuple(value_of(port.bit) for port in outputs)
        if None in result:
            raise Unsupported(f"{module.name}: an output is undefined for the inputs {values}")
        rows.append((values, result))
    return rows


def netlist(module: CircuitModule, modules: dict) -> Netlist:
    """@brief Read a module of instances as applications, witnesses and binder dependencies.

    @details Each internal net is a witness, driven by exactly one instance
    output; a constant bit is ``i0`` or ``i1``; a port bit is the port.  An
    instance driving witnesses is a binder; the others are finals, ordered by
    the first output port they drive (the order a conjunction of outputs is
    written in).  Binder i depends on binder j when it reads a witness j
    drives.

    @param module A netlist module.
    @param modules All modules of the circuit.
    @return The `Netlist`.
    @invariant Every instance pin is one bit; every witness has one driver and every output port one driving
        instance; an instance never drives an input port or a constant, nor more than one witness; at most
        `MAX_VARIABLES` variables (`Unsupported`).
    """
    port_of = {port.bit: port for port in module.ports}
    applications, driver_of = [], {}
    for cell in module.cells:
        callee = modules[cell.type]
        connections = {}
        witnesses = []
        for pin in callee.ports:
            bits = cell.connections.get(pin.name)
            if bits is None or len(bits) != 1:
                raise Unsupported(f"{module.name}.{cell.name}: pin {pin.name} is not connected to one bit")
            bit = bits[0]
            if bit in ("0", "1"):
                reference = ("const", BIT_CONSTANTS[int(bit)])
            elif bit in port_of:
                reference = ("port", port_of[bit].name)
            elif isinstance(bit, int):
                reference = ("wire", bit)
            else:
                raise Unsupported(f"{module.name}.{cell.name}: pin {pin.name} is connected to {bit!r}")
            if pin.direction == "output":
                if reference[0] == "const" or (reference[0] == "port" and port_of[bit].direction == "input"):
                    raise Unsupported(f"{module.name}.{cell.name}: output {pin.name} drives {reference[1]}")
                if bit in driver_of:
                    raise Unsupported(f"{module.name}: net {reference[1]} has two drivers")
                driver_of[bit] = len(applications)
                if reference[0] == "wire":
                    witnesses.append(bit)
            connections[pin.name] = reference
        applications.append(Application(cell, cell.type, connections, witnesses))
    for port in module.outputs():
        if port.bit not in driver_of:
            raise Unsupported(f"{module.name}: output {port.name} is not driven by an instance")
    for application in applications:
        for pin, reference in application.connections.items():
            if reference[0] == "wire" and reference[1] not in driver_of:
                raise Unsupported(f"{module.name}.{application.cell.name}: net {reference[1]} has no driver")
    for application in applications:
        if len(application.witnesses) > 1:
            raise Unsupported(f"{module.name}.{application.cell.name}: drives {len(application.witnesses)} witnesses; "
                              "GL binds one witness per level of an existence chain")
    witnesses_count = sum(len(application.witnesses) for application in applications)
    if len(BIT_CONSTANTS) + len(module.ports) + witnesses_count > MAX_VARIABLES:
        raise Unsupported(f"{module.name}: {len(module.ports)} ports and {witnesses_count} witnesses are more "
                          f"variables than a GL entity takes ({MAX_VARIABLES} with i0 and i1)")
    binders = [a for a in applications if a.witnesses]
    output_position = {port.name: k for k, port in enumerate(module.outputs())}
    finals = sorted((a for a in applications if not a.witnesses),
                    key=lambda a: min(output_position[target] for kind, target in a.connections.values()
                                      if kind == "port" and target in output_position))
    binder_index = {id(a): i for i, a in enumerate(binders)}
    depends = []
    for application in binders:
        needs = set()
        for pin, reference in application.connections.items():
            if reference[0] == "wire" and reference[1] not in application.witnesses:
                needs.add(binder_index[id(applications[driver_of[reference[1]]])])
        depends.append(needs)
    return Netlist(applications, binders, finals, depends)


def chain_order(net: Netlist) -> list:
    """@brief The order in which a netlist's binders stand in its existence chain.

    @details Each binder comes after the binders whose witnesses it reads:
    at every step the first binder in (callee, cell position) order whose
    dependencies are placed.  Any such order names the same GL entity: GL's
    reuse key does not depend on the order of an existence chain's
    witnesses, so one order is enough.

    @param net The netlist.
    @return Binder indices, every binder once.
    @invariant The binders' dependencies form no cycle (`Unsupported`).
    """
    count = len(net.binders)
    key = [(net.binders[i].callee, net.binders[i].cell.index) for i in range(count)]
    order, placed = [], set()
    while len(order) < count:
        ready = [i for i in range(count) if i not in placed and net.depends[i] <= placed]
        if not ready:
            raise Unsupported("the instances form a combinational loop")
        first = min(ready, key=lambda i: key[i])
        order.append(first)
        placed.add(first)
    return order


def conjunction(parts: list) -> str:
    """@brief The MPL conjunction of parts, nested to the right: ``(&A(&B C))``.

    @param parts At least one MPL expression.
    @return The conjunction (the part itself for one part).
    """
    assert parts, "a conjunction of nothing"
    text = parts[-1]
    for part in reversed(parts[:-1]):
        text = f"(&{part}{text})"
    return text


def negation(text: str) -> str:
    """@brief The MPL negation of one expression, a double negation cancelled.

    @param text One MPL expression.
    @return ``!text``, or the expression under its ``!``.
    """
    return text[1:] if text.startswith("!") else "!" + text


def disjunction(parts: list) -> str:
    """@brief The MPL disjunction of parts: the negated conjunction of their negations.

    @param parts At least two MPL expressions.
    @return ``!(&!A(&!B !C))``, double negations cancelled.
    """
    assert len(parts) >= 2, "a disjunction needs two parts"
    return negation(conjunction([negation(part) for part in parts]))


def variable_names(module: CircuitModule) -> dict:
    """@brief The variable each port takes in the module's expression.

    @details The port's own name when it is a plain identifier GL does not
    reserve, else ``p<k>`` (k counts ports from 1).

    @param module The module.
    @return Dict port name -> variable name, distinct.
    """
    names, used = {}, set(BIT_CONSTANTS)
    for k, port in enumerate(module.ports, start=1):
        name = port.name if VARIABLE.match(port.name) and not RESERVED_VARIABLE.match(port.name) else f"p{k}"
        assert name not in used, f"{module.name}: two ports read as {name}"
        names[port.name] = name
        used.add(name)
    return names


def table_body(module: CircuitModule, rows: list, variables: dict) -> str:
    """@brief A truth table as the MPL expression GL compiles: one disjunct per row.

    @details A row is the conjunction of ``(=[port,i0])`` / ``(=[port,i1])``
    over the ports in declaration order (the orientation of the MPL gates);
    rows in ascending input order.

    @param module The table module.
    @param rows Its `truth_table`.
    @param variables Its `variable_names`.
    @return The expression.
    """
    inputs, outputs = module.inputs(), module.outputs()
    texts = []
    for in_bits, out_bits in rows:
        value = {port.name: bit for port, bit in zip(inputs, in_bits)}
        value.update({port.name: bit for port, bit in zip(outputs, out_bits)})
        texts.append(conjunction([f"(=[{variables[port.name]},{BIT_CONSTANTS[value[port.name]]}])"
                                  for port in module.ports]))
    return disjunction(texts)


def witness_names(module: CircuitModule, net: Netlist, variables: dict) -> dict:
    """@brief A readable, distinct variable for every witness of a netlist.

    @details The net's visible name when it is a plain identifier GL does not
    reserve and no port or earlier witness uses it, else the next free
    letter of `WITNESS_LETTERS`, then ``q<k>``.

    @param module The module.
    @param net Its netlist.
    @param variables Its `variable_names`.
    @return Dict net number -> variable name.
    """
    used = set(variables.values()) | set(BIT_CONSTANTS)
    names = {}
    letters = iter([letter for letter in WITNESS_LETTERS] + [f"q{k}" for k in range(1, 10000)])
    for application in net.binders:
        for bit in application.witnesses:
            name = module.netnames.get(bit, "")
            if not (VARIABLE.match(name) and not RESERVED_VARIABLE.match(name)) or name in used:
                name = next(letter for letter in letters if letter not in used)
            names[bit] = name
            used.add(name)
    return names


def application_text(application: Application, compact: str, callee: CircuitModule, callee_variables: dict,
                     caller_variables: dict, witnesses: dict) -> str:
    """@brief One instance as an MPL application of the name GL gave its callee.

    @details GL's compact for the callee, such as ``(xorGate[i0,i1,a,b,c])``,
    lists the callee's own variables in the order of the named entity's
    slots; each is replaced by what the instance connects to that port.

    @param application The instance.
    @param compact GL's compact for the callee's expression.
    @param callee The callee module.
    @param callee_variables The callee's `variable_names`.
    @param caller_variables The caller's `variable_names`.
    @param witnesses The caller's `witness_names`.
    @return The application, e.g. ``(xorGate[i0,i1,a,b,t])``.
    @invariant The compact names only the callee's port variables and the bit constants (asserted).
    """
    negations, name, arguments = parse_compact(compact)
    assert negations == 0, f"a callee compact is negated: {compact}"
    port_of_variable = {variable: port for port, variable in callee_variables.items()}
    texts = []
    for argument in arguments:
        if argument in BIT_CONSTANTS:
            texts.append(argument)
            continue
        assert argument in port_of_variable, f"{compact}: {argument} is not a port of {callee.name}"
        kind, target = application.connections[port_of_variable[argument]]
        texts.append(caller_variables[target] if kind == "port" else target if kind == "const" else witnesses[target])
    return f"({name}[{','.join(texts)}])"


def chain_body(order: list, net: Netlist, applications: dict, witnesses: dict) -> str:
    """@brief A netlist as the MPL expression GL compiles: an existence chain in a given binder order.

    @details ``∃w1 (A1 ∧ ∃w2 (A2 ∧ … ∧ (F1 ∧ F2)))`` written as
    ``!(>[w1]A1(>[w2]A2 … !(&F1 F2)))``: each binder introduces its witnesses
    with its application as the premise; the finals close the chain.  A
    netlist without witnesses is the conjunction of its applications.

    @param order Binder indices (`chain_order`).
    @param net The netlist.
    @param applications Dict id(application) -> its MPL text (`application_text`).
    @param witnesses Dict net -> witness variable.
    @return The expression.
    @invariant A chain with witnesses has at least one final application (`Unsupported`).
    """
    finals = [applications[id(a)] for a in net.finals]
    if not order:
        return conjunction(finals)
    if not finals:
        raise Unsupported("every instance drives a witness: the last witness has no application after it")
    text = negation(conjunction(finals))
    for index in reversed(order):
        binder = net.binders[index]
        text = f"(>[{','.join(witnesses[bit] for bit in binder.witnesses)}]{applications[id(binder)]}{text})"
    return "!" + text


def source_tree(design: Path, work: Path, suite: Path) -> dict:
    """@brief The syntax tree of a SystemVerilog file as slang parses it, before any elaboration.

    @details ``slang --parse-only --cst-json`` in the mode ``simple-tokens``:
    every construct is a JSON object with its ``kind``, every token its text.
    A parameter stays a name, a range stays an expression and a generate
    loop stays one loop, so a width-free module is read as it is written.

    @param design The SystemVerilog file.
    @param work The working folder (created).
    @param suite The OSS CAD Suite folder (its ``slang``).
    @return The parsed JSON document.
    @invariant slang accepts the file (asserted).
    """
    work.mkdir(parents=True, exist_ok=True)
    target = work / f"{design.stem}.cst.json"
    code, _, _ = run_tool([tool(suite, "slang"), "--parse-only", "--cst-json", str(target), "--cst-json-mode",
                           "simple-tokens", str(design.resolve())], work, suite_environment(suite), "slang.log")
    assert code == 0 and target.is_file(), f"slang failed on {design}; see {work / 'slang.log'}"
    return json.loads(target.read_text(encoding="utf-8"))


def source_text(node) -> str:
    """@brief The source text of a syntax node without whitespace: its tokens joined.

    @param node A node of slang's syntax tree: an object, a list or a token's text.
    @return The text.
    """
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(source_text(item) for item in node)
    return "".join(source_text(value) for key, value in node.items() if key != "kind")


def source_index(node, where: str) -> tuple:
    """@brief An index expression of the source as a name and an offset.

    @details ``n`` is ``("n", 0)``, ``i + 1`` is ``("i", 1)``, ``0`` is
    ``(None, 0)``; parentheses and slang's wrappers around a connection's
    expression are looked through.

    @param node The expression's syntax node.
    @param where What holds the expression, for the message.
    @return (name or None, offset).
    @invariant Any other expression is `Unsupported`, quoting it.
    """
    while isinstance(node, dict) and node.get("kind") in SOURCE_WRAPPERS:
        node = node[SOURCE_WRAPPERS[node["kind"]]]
    kind = node.get("kind") if isinstance(node, dict) else None
    if kind == "IdentifierName":
        return node["identifier"], 0
    if kind == "IntegerLiteralExpression" and str(node["literal"]).isdigit():
        return None, int(node["literal"])
    if kind == "AddExpression":
        left, right = source_index(node["left"], where), source_index(node["right"], where)
        if left[0] is None or right[0] is None:
            return left[0] or right[0], left[1] + right[1]
    raise Unsupported(f"{where}: the index {source_text(node)} is not a name, a number or a name plus a number")


def source_operand(node, where: str) -> tuple:
    """@brief One side of an assign or one connection of the cell, as the source writes it.

    @details A name (a one-bit port or a whole word), one element of a word
    (``W[i + 1]``), a slice of a word (``W[n+1:1]``) or a bit constant
    (``1'b0``, ``1'b1``).

    @param node The expression's syntax node.
    @param where What holds the expression, for the message.
    @return ``("name", identifier)``, ``("element", word, index)`` with the index of `source_index`,
        ``("slice", word, high index, low index)`` or ``("const", "i0" | "i1")``.
    @invariant Any other expression is `Unsupported`, quoting it.
    """
    while isinstance(node, dict) and node.get("kind") in SOURCE_WRAPPERS:
        node = node[SOURCE_WRAPPERS[node["kind"]]]
    kind = node.get("kind") if isinstance(node, dict) else None
    if kind == "IdentifierName":
        return "name", node["identifier"]
    if kind == "IntegerVectorExpression" and node.get("size") == "1" and str(node.get("base")).lower() == "'b" \
            and node.get("value") in ("0", "1"):
        return "const", BIT_CONSTANTS[int(node["value"])]
    if kind == "IdentifierSelectName":
        selectors = [selector for selector in node["selectors"] if isinstance(selector, dict)]
        selector = selectors[0].get("selector", {}) if len(selectors) == 1 else {}
        if selector.get("kind") == "BitSelect":
            return "element", node["identifier"], source_index(selector["expr"], where)
        if selector.get("kind") == "SimpleRangeSelect":
            return ("slice", node["identifier"], source_index(selector["left"], where),
                    source_index(selector["right"], where))
    raise Unsupported(f"{where}: {source_text(node)} is not a name, an element or a slice of a word, or 1'b0 / 1'b1")


def source_array(module: dict) -> SourceArray:
    """@brief Read a parametric module of the source as an array.

    @details The module has one parameter, its top index n.  A port is one
    bit or a word ``[n:0]`` or ``[n+1:0]``; an output may be the half
    ``[n+1:1]`` of a word whose element 0 is an input.  An inner net is a
    word from index 0.  A continuous assign gives element 0 of an inner word
    an input bit or a constant, gives an output bit one element of a word
    (index 0, n or n+1), or shows the elements from 1 on of an inner word as
    an output word ``[n+1:1]``.  One loop ``for (genvar i = 0; i <= n; i++)``
    holds one instance of the cell module with named connections, each an
    element ``W[i]`` or ``W[i + 1]`` of a declared word or a bit constant.
    Nothing is elaborated: the statement is the loop itself.

    @param module The ``ModuleDeclaration`` node of slang's syntax tree; it has a parameter list.
    @return The `SourceArray`.
    @invariant Every other construction is `Unsupported`, with the module and the construction's text.
    """
    header = module["header"]
    name = header["name"]
    parameters = [declarator["name"] for declaration in header["parameters"]["declarations"]
                  if isinstance(declaration, dict) for declarator in declaration.get("declarators", [])
                  if isinstance(declarator, dict)]
    if len(parameters) != 1:
        raise Unsupported(f"{name}: an array has one parameter, its top index; this module has {len(parameters)}")
    parameter = parameters[0]

    def span(data_type, what):
        dimensions = [dimension for dimension in data_type.get("dimensions", []) if isinstance(dimension, dict)]
        if not dimensions:
            return None
        selector = dimensions[0].get("specifier", {}).get("selector", {})
        if len(dimensions) != 1 or selector.get("kind") != "SimpleRangeSelect":
            raise Unsupported(f"{name}: {what} has the dimensions {source_text(dimensions)}; a word has one range")
        high = source_index(selector["left"], f"{name}: {what}")
        low = source_index(selector["right"], f"{name}: {what}")
        if high[0] != parameter or high[1] not in (0, 1) or low not in ((None, 0), (None, 1)) or low[1] > high[1]:
            raise Unsupported(f"{name}: {what} has the range [{source_text(selector)}]; a word is [{parameter}:0], "
                              f"[{parameter}+1:0] or [{parameter}+1:1]")
        return high[1], low[1]

    words, bits, order = {}, {}, []
    for port in header["ports"]["ports"]:
        if not isinstance(port, dict):
            continue
        head = port.get("header", {})
        if port.get("kind") != "ImplicitAnsiPort" or head.get("kind") != "VariablePortHeader" \
                or head.get("direction") not in ("input", "output") or head.get("dataType", {}).get("kind") != "LogicType":
            raise Unsupported(f"{name}: the port {source_text(port)} is not an input or output logic port")
        port_name = port["declarator"]["name"]
        found = span(head["dataType"], f"the port {port_name}")
        order.append(port_name)
        if found is None:
            bits[port_name] = head["direction"]
        elif found[1] == 1 and head["direction"] != "output":
            raise Unsupported(f"{name}: the input {port_name} starts at index 1; only an output is the half of a word")
        else:
            words[port_name] = SourceWord(port_name, head["direction"], found[0], found[1])
    drives, reads, slices, loops = {}, [], {}, []
    for member in module["members"]:
        kind = member.get("kind") if isinstance(member, dict) else None
        if kind == "DataDeclaration" and member.get("type", {}).get("kind") == "LogicType":
            found = span(member["type"], "an inner net")
            for declarator in member["declarators"]:
                if not isinstance(declarator, dict):
                    continue
                if found is None or found[1] != 0 or "initializer" in declarator or declarator["name"] in words \
                        or declarator["name"] in bits:
                    raise Unsupported(f"{name}: the inner net {source_text(member)} is no word from index 0 with a "
                                      "name of its own")
                words[declarator["name"]] = SourceWord(declarator["name"], "inner", found[0], 0)
        elif kind == "ContinuousAssign":
            for assignment in member["assignments"]:
                if not isinstance(assignment, dict):
                    continue
                where = f"{name}: the assign {source_text(assignment)}"
                if assignment.get("kind") != "AssignmentExpression":
                    raise Unsupported(f"{where} is no plain assignment")
                left = source_operand(assignment["left"], where)
                right = source_operand(assignment["right"], where)
                inner = left[1] if left[0] == "element" and left[1] in words and words[left[1]].direction == "inner" \
                    else None
                if inner is not None and left[2] == (None, 0) and inner not in drives \
                        and (right[0] == "const" or right[0] == "name" and bits.get(right[1]) == "input"):
                    drives[inner] = ("bit", right[1]) if right[0] == "name" else right
                elif left[0] == "name" and bits.get(left[1]) == "output" and right[0] == "element" \
                        and right[1] in words and words[right[1]].low == 0 \
                        and (right[2] == (None, 0) or right[2][0] == parameter and 0 <= right[2][1] <= words[right[1]].high):
                    reads.append((left[1], right[1], ("zero",) if right[2] == (None, 0) else ("top", right[2][1])))
                elif left[0] == "name" and left[1] in words and words[left[1]].low == 1 and left[1] not in slices \
                        and right[0] == "slice" and right[1] in words and words[right[1]].direction == "inner" \
                        and words[right[1]].high == 1 and right[2] == (parameter, 1) and right[3] == (None, 1):
                    slices[left[1]] = right[1]
                else:
                    raise Unsupported(f"{where} is none of: element 0 of an inner word from an input bit or a constant, "
                                      f"an output bit from a word's element 0, {parameter} or {parameter}+1, an output "
                                      f"word [{parameter}+1:1] from an inner word")
        elif kind == "LoopGenerate":
            loops.append(member)
        else:
            raise Unsupported(f"{name}: {kind} ({source_text(member)[:60]}) is not read in an array; inner words, "
                              "assigns and one loop are")
    if len(loops) != 1:
        raise Unsupported(f"{name}: an array has one loop over its indices; this module has {len(loops)}")
    loop = loops[0]
    index = loop.get("identifier")
    stop, step, where = loop.get("stopExpr", {}), loop.get("iterationExpr", {}), f"{name}: the loop"
    counted = step.get("kind") in ("PostincrementExpression", "PreincrementExpression") \
        and source_index(step["operand"], where) == (index, 0) \
        or step.get("kind") == "AssignmentExpression" and source_index(step["left"], where) == (index, 0) \
        and source_index(step["right"], where) == (index, 1)
    if "genvar" not in loop or source_index(loop["initialExpr"], where) != (None, 0) \
            or stop.get("kind") != "LessThanEqualExpression" or source_index(stop["left"], where) != (index, 0) \
            or source_index(stop["right"], where) != (parameter, 0) or not counted:
        raise Unsupported(f"{name}: the loop is not for (genvar {index} = 0; {index} <= {parameter}; {index}++)")
    block = loop["block"]
    members = [member for member in block.get("members", []) if isinstance(member, dict)] \
        if block.get("kind") == "GenerateBlock" else [block]
    instances = [instance for instance in members[0].get("instances", []) if isinstance(instance, dict)] \
        if len(members) == 1 else []
    if len(members) != 1 or members[0].get("kind") != "HierarchyInstantiation" or "parameters" in members[0] \
            or len(instances) != 1:
        raise Unsupported(f"{name}: the loop holds {source_text(members)[:80]}; an array's loop holds one instance of a "
                          "module of bits")
    pins = {}
    for connection in instances[0]["connections"]:
        if not isinstance(connection, dict):
            continue
        where = f"{name}: the connection {source_text(connection)}"
        if connection.get("kind") != "NamedPortConnection" or "expr" not in connection:
            raise Unsupported(f"{where} is not a named connection with an expression")
        operand = source_operand(connection["expr"], where)
        if operand[0] == "const":
            pins[connection["name"]] = operand
        elif operand[0] == "element" and operand[1] in words and words[operand[1]].low == 0 \
                and operand[2][0] == index and 0 <= operand[2][1] <= words[operand[1]].high:
            pins[connection["name"]] = ("word", operand[1], operand[2][1])
        else:
            raise Unsupported(f"{where} is no element of a word at {index} or {index} + 1 inside the word's indices")
    return SourceArray(name, parameter, index, members[0]["type"], words, bits, order, pins, drives, reads, slices)


def source_arrays(tree: dict) -> dict:
    """@brief The parametric modules of a source file, each read as an array.

    @details A module with a parameter list is read by `source_array`; a
    module without one is a module of bits, which the circuit reader
    recovers from Yosys's circuit.

    @param tree The document of `source_tree`.
    @return Dict module name -> `SourceArray`.
    """
    found = {}
    for unit in tree["syntaxTrees"]:
        for member in unit["root"]["members"]:
            if isinstance(member, dict) and member.get("kind") == "ModuleDeclaration" and "parameters" in member["header"]:
                array = source_array(member)
                found[array.module] = array
    return found


def array_statement(array: SourceArray, variables: dict, top: str) -> ArrayNet:
    """@brief What an array of the source states in GL's terms: which words are parameters, which one is a witness.

    @details A word that is a port is a parameter.  An inner word whose
    element 0 is an input bit and whose elements from 1 on are an output
    word is a parameter too, under the output word's name: the ports show
    all of it (the form the hardware compiler emits for a carry word).  With
    a constant as element 0 it is a parameter with the fact "element 0 is
    that constant".  Any other inner word is the witness of an existence;
    what the assigns say about its elements, and about the elements of the
    other words, are the statement's facts.  Every one-bit port must stand
    in a fact or be the element 0 of a word.

    @param array The array as read from the source.
    @param variables The variable of each port (`variable_names` of the module).
    @param top The variable of the top index.
    @return The `ArrayNet`.
    @invariant Two inner words that are witnesses, a word no cell meets, an output half without its inner
        word and a one-bit port that is no element of a word are `Unsupported`.
    """
    position = {port: k for k, port in enumerate(array.order)}
    shown = {inner: port for port, inner in array.slices.items()}
    used = set(variables.values()) | set(STRUCTURE) | set(BIT_CONSTANTS) | {top}
    words, facts, absorbed, witness = [], [], set(), None
    for name, word in array.words.items():
        if word.low == 1:
            if name not in array.slices:
                raise Unsupported(f"{array.module}: no assign gives the output word {name} the elements of an inner word")
            continue
        if not any(entry[0] == "word" and entry[1] == name for entry in array.pins.values()):
            raise Unsupported(f"{array.module}: the word {name} meets no cell")
        if word.direction != "inner":
            words.append(ArrayWord(name, variables[name], word.high == 1, position[name], word.direction))
            continue
        drive = array.drives.get(name)
        if name in shown:
            if drive is None:
                raise Unsupported(f"{array.module}: element 0 of the inner word {name} is given by no assign")
            words.append(ArrayWord(name, variables[shown[name]], True, position[shown[name]], "output"))
            if drive[0] == "bit":
                absorbed.add(drive[1])
            else:
                facts.append((("zero",), drive[1], name))
            continue
        if witness is not None:
            raise Unsupported(f"{array.module}: two inner words, {witness} and {name}; GL binds one witness per existence")
        witness = name
        variable = next(candidate for candidate in [name, "C", "D", "E", "F", "G", "H"] + [f"q{k}" for k in range(1, 100)]
                        if VARIABLE.match(candidate) and not RESERVED_VARIABLE.match(candidate) and candidate not in used)
        used.add(variable)
        words.append(ArrayWord(name, variable, word.high == 1, len(array.order) + len(words), "inner"))
        if drive is not None:
            facts.append((("zero",), variables[drive[1]] if drive[0] == "bit" else drive[1], name))
    for bit, word, place in array.reads:
        facts.append((place, variables[bit], word))
    stated = {fact[1] for fact in facts}
    loose = [bit for bit in array.bits if bit not in absorbed and variables[bit] not in stated]
    if loose:
        raise Unsupported(f"{array.module}: the one-bit ports {', '.join(loose)} are no element of a word")
    bits = [(position[bit], variables[bit], direction) for bit, direction in array.bits.items() if bit not in absorbed]
    words = sorted((word for word in words if not word.long), key=lambda word: word.order) \
        + sorted((word for word in words if word.long), key=lambda word: word.order)
    return ArrayNet(array.callee, words, dict(array.pins), witness, facts, bits)


def array_instance(array: SourceArray, module: CircuitModule, modules: dict) -> int:
    """@brief Check that an elaborated circuit module is the array its source states, and give its top index.

    @details Yosys builds the module at one width.  Its cells must all be
    the array's cell; with k cells the top index is k - 1, and every word
    port must have the elements its range gives at that index.  Each cell
    is placed by a pin that meets a word element the ports show; then every
    pin of every cell must meet the element the loop names (the word at the
    cell's index or at the next one) or its constant, the elements of an
    inner word being the nets the cells share, each one net.  The assigns
    must hold on the same nets.  One cell is checked like any other number.

    @param array The array as read from the source.
    @param module The module in Yosys's circuit.
    @param modules All modules of that circuit.
    @return The top index of the circuit (cells minus one); the cell count is appended to ``array.checked``.
    @invariant The circuit agrees with the source in every point (asserted: the two are readings of one file).
    """
    where = f"{module.name}: Yosys's circuit is not the array its source states"
    cells, callee = module.cells, modules[array.callee]
    assert cells and all(cell.type == array.callee for cell in cells), \
        f"{where}: its cells are {sorted({cell.type for cell in cells})}, not instances of {array.callee} alone"
    top = len(cells) - 1
    ports = {port.name: port for port in module.ports}
    assert list(ports) == array.order, f"{where}: its ports are {list(ports)}, the source's {array.order}"
    net = {}
    for name, word in array.words.items():
        if word.direction == "inner":
            continue
        port = ports[name]
        found = list(port.bits) if port.bits else [port.bit]
        assert len(found) == top + word.high - word.low + 1 and port.offset == word.low, \
            f"{where}: the word {name} has {len(found)} elements from index {port.offset} at {len(cells)} cells"
        for k, bit in enumerate(found):
            net[(array.slices.get(name, name), word.low + k)] = bit
    for word, drive in array.drives.items():
        net[(word, 0)] = ports[drive[1]].bit if drive[0] == "bit" else str(BIT_CONSTANTS.index(drive[1]))

    def bit_of(cell, pin):
        assert len(cell.connections.get(pin, ())) == 1, f"{where}: pin {pin} of {cell.name} is not one bit"
        return cell.connections[pin][0]

    place = {}
    for cell in cells:
        for pin, entry in array.pins.items():
            if entry[0] != "word":
                continue
            elements = [element for (word, element), bit in net.items() if word == entry[1] and bit == bit_of(cell, pin)]
            if len(elements) == 1:
                place[cell.name] = elements[0] - entry[2]
                break
        assert cell.name in place, f"{where}: no word element at a port places the cell {cell.name}"
    assert sorted(place.values()) == list(range(len(cells))), \
        f"{where}: its cells stand at the indices {sorted(place.values())}"
    assert {port.name for port in callee.ports} == set(array.pins), \
        f"{where}: the source connects {sorted(array.pins)} of the cell's ports {[port.name for port in callee.ports]}"
    for cell in cells:
        for pin, entry in array.pins.items():
            bit = bit_of(cell, pin)
            if entry[0] == "const":
                assert bit == str(BIT_CONSTANTS.index(entry[1])), f"{where}: pin {pin} of {cell.name} is not {entry[1]}"
            else:
                element = (entry[1], place[cell.name] + entry[2])
                assert net.setdefault(element, bit) == bit, \
                    f"{where}: pin {pin} of {cell.name} does not meet element {element[1]} of {element[0]}"
    for bit, word, at in array.reads:
        element = 0 if at == ("zero",) else top + at[1]
        assert net.get((word, element)) == ports[bit].bit, f"{where}: the output {bit} is not element {element} of {word}"
    wires = [bit for bit in net.values() if isinstance(bit, int)]
    assert len(wires) == len(set(wires)), f"{where}: two word elements are one net"
    array.checked.append(len(cells))
    return top


def array_top_name(module: CircuitModule, variables: dict) -> str:
    """@brief The variable an array's expression gives its top index.

    @param module The array module.
    @param variables Its `variable_names`.
    @return ``n``, or the first of ``top``, ``n1``, ``n2``, … that no port uses.
    """
    used = set(variables.values())
    return next(name for name in ["n", "top"] + [f"n{k}" for k in range(1, 100)] if name not in used)


def array_parameters(net: ArrayNet, top: str) -> list:
    """@brief The parameters of an array's expression, in the order an MPL of the ladder lists them.

    @details The number set, the successor function and the addition under
    the names `STRUCTURE` gives them, the bit constants, the top index, then
    the module's ports in port order: its words (a word shown by an input
    bit and an output word stands at the output word's place) and its
    one-bit ports.  The witness word is no parameter.

    @param net The array's statement.
    @param top Its top index variable.
    @return The parameter names.
    """
    ports = [(word.order, word.name) for word in net.words if word.port != net.witness] \
        + [(order, variable) for order, variable, _direction in net.bits]
    return list(STRUCTURE) + list(BIT_CONSTANTS) + [top] + [name for _order, name in sorted(ports)]


def fact_text(fact: tuple, variable_of: dict, top: str, bound: str) -> str:
    """@brief One fact of an array's statement as MPL: an element of a word is a value.

    @details Element 0 is ``(in2[i0,v,W])``, the element at the top index
    ``(in2[n,v,W])``, the element after it
    ``(>[m](in2[n,m,s])(in2[m,v,W]))``.

    @param fact ``(place, value, declared word)`` of `ArrayNet.facts`.
    @param variable_of Dict declared word -> its variable.
    @param top The top index variable.
    @param bound A free name for the index after the top index.
    @return The expression.
    """
    place, value, word = fact
    if place == ("zero",):
        return f"({FUNCTION_VALUE}[{BIT_CONSTANTS[0]},{value},{variable_of[word]}])"
    if place == ("top", 0):
        return f"({FUNCTION_VALUE}[{top},{value},{variable_of[word]}])"
    assert place == ("top", 1), f"a fact at {place}"
    return (f"(>[{bound}]({FUNCTION_VALUE}[{top},{bound},{STRUCTURE[1]}])"
            f"({FUNCTION_VALUE}[{bound},{value},{variable_of[word]}]))")


def array_body(net: ArrayNet, compact: str, callee: CircuitModule, callee_variables: dict, top: str,
               facts: bool = True) -> str:
    """@brief An array as the MPL expression GL compiles: word typings, one cell clause and the facts.

    @details The conjunction of ``(sequence[N,+,i0,n,W])`` for every word of
    the indices 0..n, ``(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))`` for every
    word that reaches the next index, and the cell clause: a chain of
    implications whose premises read the words in the cell module's port
    order, ``(in2[i,a,W])`` at the cell's index and, after
    ``(in2[i,j,s])``, ``(in2[j,y,W])`` at the next index, and whose
    conclusion applies the name GL gave the cell module.  With ``facts`` the
    array's facts follow (`fact_text`).  This is the shape of the ladder's
    ``rippleCarry.mpl``; GL's reuse key holds it whatever the bound names
    and the order of the typings and premises.

    @param net The array's statement (`array_statement`), every word a variable.
    @param compact GL's compact for the cell module.
    @param callee The cell module.
    @param callee_variables The cell module's `variable_names`.
    @param top The top index variable (`array_top_name`).
    @param facts Whether the facts are part of the conjunction (not for the cells' part of an array with a witness).
    @return The expression.
    @invariant The first premise reads a word at the cell's index (`Unsupported` when every port of the cell
        meets the next index or a constant).
    """
    variable_of = {word.port: word.name for word in net.words}
    used = set(variable_of.values()) | set(STRUCTURE) | set(BIT_CONSTANTS) | {top} | {bit[1] for bit in net.bits}

    def fresh(preferred):
        name = next(candidate for candidate in list(preferred) + [f"q{k}" for k in range(1, 10000)]
                    if candidate not in used and VARIABLE.match(candidate))
        used.add(name)
        return name

    index, following, bound = fresh("ik"), fresh("jl"), fresh("mo")
    typings = [f"({WORD_TYPING}[N,+,i0,{top},{word.name}])" for word in net.words if not word.long]
    typings += [f"(>[{bound}]({FUNCTION_VALUE}[{top},{bound},s])({WORD_TYPING}[N,+,i0,{bound},{word.name}]))"
                for word in net.words if word.long]
    value, premises = {}, []
    stepped = False
    for pin in callee.ports:
        entry = net.pins[pin.name]
        if entry[0] == "const":
            continue
        _, word, offset = entry
        value[pin.name] = fresh([callee_variables[pin.name]] + list(WITNESS_LETTERS))
        if offset == 1 and not stepped:
            premises.append(([following], f"({FUNCTION_VALUE}[{index},{following},s])"))
            stepped = True
        at = following if offset == 1 else index
        premises.append(([value[pin.name]], f"({FUNCTION_VALUE}[{at},{value[pin.name]},{variable_of[word]}])"))
    if not premises or premises[0][1].endswith(",s])"):
        raise Unsupported(f"the first port of the cell {callee.name} meets no word at the cell's own index")
    premises[0] = ([index] + premises[0][0], premises[0][1])
    negations, name, arguments = parse_compact(compact)
    assert negations == 0, f"a cell compact is negated: {compact}"
    port_of_variable = {variable: port for port, variable in callee_variables.items()}
    texts = []
    for argument in arguments:
        if argument in BIT_CONSTANTS:
            texts.append(argument)
            continue
        assert argument in port_of_variable, f"{compact}: {argument} is not a port of {callee.name}"
        entry = net.pins[port_of_variable[argument]]
        texts.append(entry[1] if entry[0] == "const" else value[port_of_variable[argument]])
    text = f"({name}[{','.join(texts)}])"
    for binder, premise in reversed(premises):
        text = f"(>[{','.join(binder)}]{premise}{text})"
    leaves = typings + [text]
    if facts:
        leaves += [fact_text(fact, variable_of, top, bound) for fact in net.facts]
    return conjunction(leaves)


def witness_body(net: ArrayNet, part: str, top: str) -> str:
    """@brief An array with an inner word as the MPL expression GL compiles: an existence of that word.

    @details ``!(>[W]PART!(FACTS))``: there is a word W with the cells'
    statement PART, the compact GL gave the array over all its words, and
    the facts, what the assigns say about the words' elements.  The inner
    wires of a netlist are witnesses in the same way.

    @param net The array's statement; it has a witness.
    @param part GL's compact for the cells' part (`array_body` without the facts).
    @param top The top index variable.
    @return The expression.
    @invariant The array has a fact (`Unsupported`: a word no port and no output bit meets says nothing).
    """
    assert net.witness is not None, "witness_body: the array has an inner word"
    variable_of = {word.port: word.name for word in net.words}
    if not net.facts:
        raise Unsupported(f"no assign connects the inner word {net.witness} to a port")
    used = set(variable_of.values()) | set(STRUCTURE) | set(BIT_CONSTANTS) | {top} | {bit[1] for bit in net.bits}
    bound = next(candidate for candidate in ["m", "o"] + [f"q{k}" for k in range(1, 100)] if candidate not in used)
    texts = [fact_text(fact, variable_of, top, bound) for fact in net.facts]
    return f"!(>[{variable_of[net.witness]}]{part}{negation(conjunction(texts))})"


def _split_expressions(text: str) -> list:
    """@brief The expressions that stand side by side in a compact MPL text.

    @param text One or more expressions without whitespace, each ``!``s and one bracketed group.
    @return The expressions in order.
    @invariant The brackets match (asserted).
    """
    parts, start, depth = [], 0, 0
    for k, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            assert depth >= 0, f"unmatched bracket in {text!r}"
            if depth == 0:
                parts.append(text[start:k + 1])
                start = k + 1
    assert depth == 0 and start == len(text), f"unmatched bracket in {text!r}"
    return parts


def _conjunction_leaves(text: str) -> list:
    """@brief The leaves of a compact MPL conjunction tree, left to right.

    @param text One expression without whitespace.
    @return Its leaves; the expression itself when it is no conjunction.
    """
    if not text.startswith("(&"):
        return [text]
    return [leaf for part in _split_expressions(text[2:-1]) for leaf in _conjunction_leaves(part)]


def array_definition(parameters: list, body: str) -> dict | None:
    """@brief The roles of the parameters of a definition of the array shape, or None for any other definition.

    @details The shape the hardware compiler compiles as an array
    (`HardwareCompiler::compileArray`): a conjunction of word typings
    ``(sequence[N,+,i0,n,W])``, long typings
    ``(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))`` and one cell clause, a chain
    of implications with ``in2`` premises.  The typings name the number set,
    the addition, the top index and the words; the long typings or the cell
    clause's step ``(in2[i,j,s])`` name the successor function.

    @param parameters The definition's parameters.
    @param body Its body without whitespace.
    @return None, or a dict: ``set``, ``plus``, ``successor`` (None when the cells meet no next index), ``top`` and
        ``words`` (the word parameters in parameter order).
    """
    words, roles, clauses = set(), {"successor": None}, []
    typing = re.compile(r"^\(sequence\[([^,\[\]]+),([^,\[\]]+),i0,([^,\[\]]+),([^,\[\]]+)\]\)$")
    long_typing = re.compile(r"^\(>\[([^,\[\]]+)\]\(in2\[([^,\[\]]+),([^,\[\]]+),([^,\[\]]+)\]\)(\(sequence\[.*\]\))\)$")
    leaves = _conjunction_leaves(body)
    if len(leaves) < 2:
        return None
    for leaf in leaves:
        match = typing.match(leaf)
        if match:
            roles.update(set=match.group(1), plus=match.group(2), top=match.group(3))
            words.add(match.group(4))
            continue
        match = long_typing.match(leaf)
        inner = typing.match(match.group(5)) if match else None
        if inner and match.group(3) == match.group(1) == inner.group(3):
            roles.update(set=inner.group(1), plus=inner.group(2), top=match.group(2), successor=match.group(4))
            words.add(inner.group(4))
            continue
        if not leaf.startswith("(>["):
            return None
        clauses.append(leaf)
    if len(clauses) != 1 or not words or "top" not in roles:
        return None
    for function in re.findall(r"\(in2\[[^,\[\]]+,[^,\[\]]+,([^,\[\]]+)\]\)", clauses[0]):
        if function not in words:
            roles["successor"] = function
    roles["words"] = [parameter for parameter in parameters if parameter in words]
    known = set(BIT_CONSTANTS) | words | {roles["set"], roles["plus"], roles["top"], roles["successor"]}
    return roles if set(parameters) <= known else None


def parse_compact(text: str) -> tuple:
    """@brief Split a compact ``!(name[a,b])`` into its negations, name and arguments.

    @param text A compact as GL writes it.
    @return (number of leading ``!``, name, list of arguments).
    @invariant The text is a compact (asserted).
    """
    match = COMPACT.match(text)
    assert match is not None, f"not a compact: {text!r}"
    arguments = match.group(3).split(",") if match.group(3) else []
    return len(match.group(1)), match.group(2), arguments


def native_names(executable: Path, project: Path, config_dir: Path, tag: str, binary: Path | None, bodies: list,
                 work: Path, label: str, export: Path | None = None) -> list:
    """@brief Let GL's compiler name expressions: ``gl_quick.exe --reverse-names``.

    @details Writes the expressions one per line, runs the native mode with
    the batch's configuration folder and the GL binary loaded, and reads one
    (status, compact) per expression: ``existing`` when the name was in the
    binary or the configuration before, ``new`` when GL minted it.  With
    ``export`` the native mode writes the resulting GL binary there.

    @param executable ``gl_quick.exe``.
    @param project The project folder (the native mode's working folder).
    @param config_dir The batch configuration folder (``GL_CONFIG_DIR``).
    @param tag The batch tag.
    @param binary The GL binary to load, or None for none.
    @param bodies The expressions, in order; later ones may apply names GL returned for earlier ones.
    @param work The folder for the call's files.
    @param label The call's file stem.
    @param export Folder for the resulting GL binary, or None.
    @return List of (status, compact), one per expression.
    @invariant The native mode succeeds and answers every expression (asserted; its log is ``<label>.native.log``).
    """
    work.mkdir(parents=True, exist_ok=True)
    bodies_file, report = work / f"{label}.bodies.txt", work / f"{label}.names.txt"
    bodies_file.write_text("".join(body + "\n" for body in bodies), encoding="utf-8")
    command = [str(executable), "--reverse-names", tag, str(binary) if binary else "-", str(bodies_file), str(report)]
    if export is not None:
        command.append(str(export))
    environment = dict(os.environ)
    environment["GL_CONFIG_DIR"] = str(config_dir)
    completed = subprocess.run(command, cwd=project, env=environment, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
    log = work / f"{label}.native.log"
    log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    assert completed.returncode == 0, f"gl_quick.exe --reverse-names failed with {completed.returncode}; see {log}"
    answers = []
    for k, line in enumerate(report.read_text(encoding="utf-8").splitlines(), start=1):
        number, status, compact = line.split("\t")
        assert int(number) == k and status in ("existing", "new"), f"{report}: line {k} is {line!r}"
        answers.append((status, compact))
    assert len(answers) == len(bodies), f"{report}: {len(answers)} answers for {len(bodies)} expressions"
    return answers


def numbered_name(name: str) -> bool:
    """@brief Whether a name is one GL's compiler numbers (``or<N>``, ``and<N>``, ``existence<N>``, ``implication<N>``).

    @param name An entity name.
    @return True for a numbered name.
    """
    return NUMBERED.match(name) is not None


def entity_mpl(binary: dict, compact: str, keep: dict) -> str:
    """@brief Write a GL binary entity, applied to given variables, as an MPL expression.

    @details Each element of the entity is a compact over the entity's
    parameters ``u_<k>`` and its own witnesses (digits).  A numbered part is
    expanded in place unless ``keep`` gives it an MPL name; a public name
    stays an application.  ``and`` is a conjunction, ``or`` a disjunction,
    ``existence`` an existence chain level: ``!(>[w]P !(rest))`` with an
    application as its premise, ``implication`` a chain of implications over
    its premises with its last element as the conclusion, each bound
    variable bound where it first stands.  Witnesses and bound variables get
    the next free letters.

    @param binary The GL binary (dict name -> entry).
    @param compact The entity applied to variables, e.g. ``(or58[a,i0,b,c,i1])``.
    @param keep Dict numbered name -> (the MPL name that stands for it, the position in the numbered entity's
        argument list of each MPL parameter, in the MPL's parameter order).
    @return The MPL expression.
    @invariant Every name is in the binary, every argument is a parameter or a witness, the category is
        ``and``, ``or``, ``existence`` or ``implication`` (asserted).
    """
    negations, name, arguments = parse_compact(compact)
    assert negations == 0, f"a negated entity: {compact}"
    used = set(arguments)
    letters = iter([letter for letter in WITNESS_LETTERS] + [f"q{k}" for k in range(1, 10000)])

    def fresh():
        name_ = next(letter for letter in letters if letter not in used)
        used.add(name_)
        return name_

    def expand(entity_name, values):
        assert entity_name in binary, f"{entity_name} is not in the GL binary"
        entry = binary[entity_name]
        _, signature_name, parameters = parse_compact(entry["signature"])
        assert signature_name == entity_name and len(parameters) == len(values), \
            f"{entity_name}: signature {entry['signature']} for {len(values)} values"
        mapping = dict(zip(parameters, values))
        witnesses, parts, introduced = {}, [], []
        for element in entry["elements"]:
            element_negations, head, element_arguments = parse_compact(element)
            mapped = []
            introduced.append([])
            for argument in element_arguments:
                if argument in mapping:
                    mapped.append(mapping[argument])
                else:
                    assert argument.isdigit(), f"{entity_name}: argument {argument} of {element}"
                    if argument not in witnesses:
                        witnesses[argument] = fresh()
                        introduced[-1].append(witnesses[argument])
                    mapped.append(witnesses[argument])
            if head in keep:
                mpl_name, order = keep[head]
                text = f"({mpl_name}[{','.join(mapped[k] for k in order)}])"
            elif numbered_name(head):
                text = expand(head, mapped)
            else:
                text = f"({head}[{','.join(mapped)}])"
            for _ in range(element_negations):
                text = negation(text)
            parts.append(text)
        category = entry["category"]
        if category == "and":
            assert not witnesses, f"{entity_name}: an and with witnesses"
            return conjunction(parts)
        if category == "or":
            assert not witnesses, f"{entity_name}: an or with witnesses"
            return disjunction(parts)
        if category == "implication":
            assert len(parts) >= 2, f"{entity_name}: an implication needs a premise and a conclusion"
            binders = introduced[:-2] + [introduced[-2] + introduced[-1]]
            text = parts[-1]
            for binder, premise in zip(reversed(binders), reversed(parts[:-1])):
                text = f"(>[{','.join(binder)}]{premise}{text})"
            return text
        assert category == "existence", f"{entity_name}: category {category} is not written as MPL yet"
        assert witnesses and len(parts) >= 2, f"{entity_name}: an existence needs a witness and two parts"
        premise = next((p for p in parts if p.startswith("(") and not p.startswith(("(&", "(>"))), parts[0])
        rest = [p for p in parts if p is not premise]
        return f"!(>[{','.join(witnesses.values())}]{premise}{negation(conjunction(rest))})"

    return expand(name, arguments)


def public_name(module: CircuitModule, compact: str, taken: set) -> str:
    """@brief The MPL name of an entity GL had no MPL for.

    @details The circuit module's own name when it can name an MPL and no
    MPL of the folder has it, else ``rc`` and the numbered name with its
    first letter capitalized (``rcOr58``), else that with ``_<k>``.

    @param module The circuit module.
    @param compact GL's compact for it.
    @param taken Names of the folder's MPLs and of names already chosen.
    @return The name.
    """
    candidates = [module.name] if mpl_check.valid_name(module.name) else []
    base = parse_compact(compact)[1]
    candidates.append("rc" + base[:1].upper() + base[1:])
    for candidate in candidates:
        if candidate not in taken and mpl_check.valid_name(candidate):
            return candidate
    k = 2
    while f"{candidates[-1]}_{k}" in taken:
        k += 1
    return f"{candidates[-1]}_{k}"


def automatic_notation(name: str, inputs: list, outputs: list) -> dict:
    """@brief The common notation GL chooses for an MPL it wrote: the function of the inputs gives the outputs.

    @details One output reads ``{c} = \\operatorname{name}({a}, {b})``, several
    read ``\\operatorname{name}({a}, {b}) = ({x}, {y})`` (the full adder's form);
    the negated reading has ``\\ne``.

    @param name The MPL name.
    @param inputs Input variables in order.
    @param outputs Output variables in order.
    @return The notation entry ``{"reads": …, "negated": …}``.
    """
    call = f"\\operatorname{{{name}}}({', '.join('{' + v + '}' for v in inputs)})"
    if len(outputs) == 1:
        left, right = "{" + outputs[0] + "}", call
    else:
        left, right = call, "(" + ", ".join("{" + v + "}" for v in outputs) + ")"
    return {"reads": f"{left} = {right}", "negated": f"{left} \\ne {right}"}


def interface_entry(name: str, module: CircuitModule, variables: dict) -> dict:
    """@brief The ``interfaces.json`` entry of an MPL the reverse compiler wrote.

    @details Slots ``i0``, ``i1`` (the bit constants), then the ports in
    declaration order: inputs with role ``input``, outputs with the unique
    flag, every slot a number ``(1)``.  A single output also has role
    ``output``; several outputs have no role (an MPL has at most one output
    slot; the full adder's ``x`` and ``y`` are written the same way), which
    the hardware compiler reads as output ports all the same.

    @param name The MPL name.
    @param module The circuit module.
    @param variables Its `variable_names`.
    @return The entry.
    """
    args = [{"name": c, "type": "(1)", "combinable": False, "role": "", "unique": False} for c in BIT_CONSTANTS]
    single = len(module.outputs()) == 1
    for port in module.ports:
        variable = variables[port.name]
        output = port.direction == "output"
        role = ("output" if single else "") if output else "input"
        args.append({"name": variable, "type": "(1)", "combinable": True, "role": role,
                     "unique": output, "induction": False, "preferred_name": variable})
    return {"name": name, "args": args,
            "notation": automatic_notation(name, [variables[p.name] for p in module.inputs()],
                                           [variables[p.name] for p in module.outputs()])}


def word_interface_entry(name: str, item: Recovered, parameters: list, entries: dict) -> dict:
    """@brief The ``interfaces.json`` entry of an MPL the reverse compiler wrote for an array.

    @details The slots are the MPL's parameters.  The number set, the
    addition, an index and a word take the types the folder gives the
    slots of the word typing (`WORD_TYPING`), the successor function the
    type of the function slot of `FUNCTION_VALUE`; a bit constant and a
    one-bit port are numbers ``(1)``.  A one-bit input has role ``input``,
    a one-bit output the unique flag (and role ``output`` when it is the
    only one); words carry no role: the hardware compiler takes their
    directions from the cell.  The notation is the automatic one, the top
    index first: the inputs give the outputs.

    @param name The MPL name.
    @param item The recovered array module.
    @param parameters The MPL's parameters (`mpl_parameters`).
    @param entries The folder's interface entries by name.
    @return The entry.
    @invariant The folder holds the word typing and the function value (asserted).
    """
    assert WORD_TYPING in entries and FUNCTION_VALUE in entries, \
        f"the MPL folder has no {WORD_TYPING} or no {FUNCTION_VALUE}: a word cannot be typed"
    typing, value = entries[WORD_TYPING]["args"], entries[FUNCTION_VALUE]["args"]
    types = {STRUCTURE[0]: typing[0]["type"], STRUCTURE[1]: value[2]["type"], STRUCTURE[2]: typing[1]["type"],
             item.parameters[5]: typing[2]["type"]}
    words = {word.name: word for word in item.array.words if word.port != item.array.witness}
    bits = {variable: direction for _order, variable, direction in item.array.bits}
    single = sum(1 for direction in bits.values() if direction == "output") == 1
    args = []
    for parameter in parameters:
        if parameter in words:
            args.append({"name": parameter, "type": typing[4]["type"], "combinable": True, "role": "", "unique": False})
        elif parameter in bits:
            output = bits[parameter] == "output"
            args.append({"name": parameter, "type": "(1)", "combinable": True,
                         "role": ("output" if single else "") if output else "input", "unique": output})
        else:
            args.append({"name": parameter, "type": types.get(parameter, "(1)"), "combinable": parameter == item.parameters[5],
                         "role": "", "unique": False})
    ports = [name_ for name_ in item.parameters[6:] if name_ in parameters]
    outputs = [p for p in ports if (words[p].direction if p in words else bits[p]) == "output"]
    inputs = [item.parameters[5]] + [p for p in ports if p not in outputs]
    return {"name": name, "args": args, "notation": automatic_notation(name, inputs, outputs)}


def mpl_parameters(item: Recovered, arguments: list) -> list:
    """@brief The parameters of the MPL written for a module GL had no MPL for.

    @details A module of bits: the bit constants, then its ports.  An
    array: the parameters of its statement (`array_parameters`) that GL's
    compact names; a statement without a word one index longer, for
    example, does not use the successor function.

    @param item The recovered module.
    @param arguments The arguments of GL's compact for it.
    @return The parameter names, in order.
    @invariant The compact names every port, and for a module of bits both constants (asserted).
    """
    if item.kind == "array":
        parameters = [parameter for parameter in item.parameters if parameter in arguments]
        needed = item.parameters[6:]
    else:
        parameters = list(BIT_CONSTANTS) + [item.variables[port.name] for port in item.module.ports]
        needed = parameters
    missing = [parameter for parameter in needed if parameter not in arguments]
    assert not missing, f"{item.module.name}: {item.compact} does not name {missing}"
    return parameters


def batch_mpls(config_dir: Path, tag: str, folder: Path) -> list:
    """@brief The MPLs of a folder that a batch configures.

    @details A batch config names each of its MPLs as a top-level key
    (`configurator.compiler.compile_batch`); those with a definition file
    in the folder are the batch's MPLs.

    @param config_dir The batch configuration folder.
    @param tag The batch tag (``Config<tag>.json``).
    @param folder The MPL folder.
    @return MPL names, in the config's order.
    """
    config = json.loads((config_dir / f"Config{tag}.json").read_text(encoding="utf-8"))
    return [name for name in config if (folder / f"{name}.mpl").is_file()]


def hardware_definitions(folder: Path, names: list) -> list:
    """@brief The MPLs among ``names`` that are hardware: the bit constants first, every other slot a port.

    @details The hardware compiler's port rule: slots ``i0``, ``i1`` first,
    then at least one slot, each an input (role ``input``) or a unique output.

    @param folder The MPL folder (its ``interfaces.json``).
    @param names MPL names of the folder.
    @return The hardware MPLs, in the given order.
    @invariant Every name has an interface entry (asserted).
    """
    interfaces = {entry["name"]: entry for entry in model.load_interfaces_file(folder / model.INTERFACES_FILE)["interfaces"]}
    found = []
    for name in names:
        assert name in interfaces, f"{name}.mpl has no interface in {folder}"
        args = interfaces[name]["args"]
        constants = [arg["name"] for arg in args[:2]] == list(BIT_CONSTANTS)
        ports = len(args) > 2 and all(arg.get("role") == "input" or arg.get("unique") for arg in args[2:])
        if constants and ports:
            found.append(name)
    return found


def definition_compacts(executable: Path, project: Path, config_dir: Path, tag: str, binary: Path | None,
                        mpl_folder: Path, out: Path) -> dict:
    """@brief Which GL entity each hardware definition of the batch is: GL's compact of its own body.

    @details Every hardware definition's body (`hardware_definitions` of
    `batch_mpls`, and the batch's definitions of the array shape,
    `array_definition`) goes through GL's compiler as an expression of its own
    parameters (``definitions.*`` in ``out``).  Two definitions whose bodies
    GL holds as one entity come back under one name: with the bit constants
    as parameters, ``orGate`` is ``andGate`` with ``i0`` and ``i1``
    exchanged.  A batch without hardware definitions gives an empty table.

    @param executable ``gl_quick.exe``.
    @param project The project folder.
    @param config_dir The batch configuration folder.
    @param tag The batch tag.
    @param binary The run's GL binary, or None.
    @param mpl_folder The MPL folder.
    @param out The output folder.
    @return Dict definition -> (its parameters, GL's compact of its body, its array roles or None).
    """
    batch = batch_mpls(config_dir, tag, mpl_folder)
    bits = set(hardware_definitions(mpl_folder, batch))
    names, parameters, bodies, roles = [], {}, [], {}
    for name in batch:
        params, body = split_mpl_definition((mpl_folder / f"{name}.mpl").read_text(encoding="utf-8"), name)
        body = re.sub(r"\s+", "", body)
        shape = None if name in bits else array_definition(params, body)
        if name not in bits and shape is None:
            continue
        names.append(name)
        parameters[name], roles[name] = params, shape
        bodies.append(body)
    if not names:
        return {}
    answers = native_names(executable, project, config_dir, tag, binary, bodies, out, "definitions")
    return {name: (parameters[name], compact, roles[name]) for name, (_status, compact) in zip(names, answers)}


def array_matches(compact: str, top: str, words: list | None, definitions: dict) -> list:
    """@brief The definitions of the array shape that GL compiles to exactly a given compact.

    @details A definition matches when its own compact names the same GL
    entity and its parameters read as the compact's arguments so that its
    number set, addition, successor function, top index and bit constants
    are the statement's and its words are words of the statement, one for
    one.  With ``words`` the definition's words must also be those words in
    that order: the module's ports are then the definition's parameters.

    @param compact GL's compact for the statement.
    @param top The statement's top index variable.
    @param words The statement's words in port order, or None when any order will do (the cells' part of a module
        with an inner word).
    @param definitions `definition_compacts`.
    @return Matching definition names, in the table's order.
    """
    _, entity, arguments = parse_compact(compact)
    found = []
    for name, (_parameters, own, roles) in definitions.items():
        if roles is None:
            continue
        _, own_entity, own_arguments = parse_compact(own)
        if own_entity != entity or len(own_arguments) != len(arguments):
            continue
        rename = dict(zip(own_arguments, arguments))
        fixed = {roles["set"]: STRUCTURE[0], roles["plus"]: STRUCTURE[2], roles["top"]: top}
        fixed.update({constant: constant for constant in BIT_CONSTANTS})
        if roles["successor"] is not None:
            fixed[roles["successor"]] = STRUCTURE[1]
        mapped = [rename.get(word) for word in roles["words"]]
        if any(rename.get(role, value) != value for role, value in fixed.items()) or None in mapped \
                or len(set(mapped)) != len(mapped) or words is not None and mapped != words:
            continue
        found.append(name)
    return found


def definition_matches(item: Recovered, definitions: dict) -> list:
    """@brief The definitions that GL compiles to exactly a module's compact.

    @details A definition matches when GL compiles its own body to the
    module's compact, its parameters read as the bit constants and the
    module's ports in order: the module and the definition are one GL
    entity applied to the same arguments.  An array module whose words are
    all at its ports is compared with the definitions of the array shape
    (`array_matches`); an array with an inner word or with facts has no
    such definition.

    @param item The named module.
    @param definitions `definition_compacts`.
    @return Matching definition names, in the table's order.
    """
    if item.kind == "array":
        if item.array.witness is not None or item.array.facts:
            return []
        words = [word.name for word in sorted(item.array.words, key=lambda word: word.order)]
        return array_matches(item.compact, item.parameters[5], words, definitions)
    found = []
    ports = list(BIT_CONSTANTS) + [item.variables[p.name] for p in item.module.ports]
    for name, (parameters, compact, roles) in definitions.items():
        if roles is not None or len(parameters) != len(ports) or parameters[:2] != list(BIT_CONSTANTS):
            continue
        rename = dict(zip(parameters, ports))
        _, entity, arguments = parse_compact(compact)
        if f"({entity}[{','.join(rename[a] for a in arguments)}])" == item.compact:
            found.append(name)
    return found


def recover(modules: dict, top: str, source: dict | None = None) -> list:
    """@brief Recover every module the top reaches, callees first.

    @details A module of gates is a table, a module of instances a netlist.
    A module the source reads as an array (`source_arrays`) takes its
    statement from the source (`array_statement`), and the circuit must be
    that array at its width (`array_instance`).  A module of words without
    such a reading is not read: its width would be one number, and the
    statement for it needs a concrete top index.

    @param modules The circuit.
    @param top The top module.
    @param source The arrays of the circuit's source by module name, or None for a circuit without its source.
    @return `Recovered` per module, callees first (no expressions yet).
    @invariant A module of words that the source does not read as an array is `Unsupported`.
    """
    recovered = []
    for name in callees_first(modules, top):
        module = modules[name]
        kind = "array" if source and name in source else module_kind(module, modules)
        item = Recovered(module, kind, variable_names(module))
        if kind == "table":
            item.rows = truth_table(module)
        elif kind == "array":
            if not source or name not in source:
                raise Unsupported(f"{name}: a module of words is read from its SystemVerilog source, where its parameter "
                                  "and its loop over the indices stand; this circuit comes without that source, or its "
                                  "words have a fixed width, whose statement needs a concrete top index")
            item.source = source[name]
            top_name = array_top_name(module, item.variables)
            item.array = array_statement(item.source, item.variables, top_name)
            item.parameters = array_parameters(item.array, top_name)
            item.cells = array_instance(item.source, module, modules) + 1
        else:
            item.netlist = netlist(module, modules)
        recovered.append(item)
    return recovered


def reverse_compile(circuit: Path, top: str, executable: Path, project: Path, config_dir: Path, tag: str,
                    binary: Path | None, mpl_folder: Path, out: Path, source: dict | None = None) -> dict:
    """@brief Reverse-compile a circuit: GL binary entities, their names, MPL for the new ones.

    @details First GL names the batch's hardware definitions themselves
    (`definition_compacts`), which shows which public names are one entity.
    Modules are recovered callees first and named level by level (a level's
    callers apply its callees' names): each module is offered once, a table
    as the disjunction of its rows, a netlist as its existence chain in one
    order (`chain_order`) applying the names GL gave its callees, an array
    as its word typings, cell clause and facts (`array_body`).  An array
    with an inner word takes two levels: first its cells' part over all its
    words, then the existence of the inner word applying the name GL gave
    that part (`witness_body`).  Every level's call compiles all
    expressions so far, and the last call exports the GL binary
    (``out/binary``).  Each module's matching definitions are recorded
    (`definition_matches`).  A module that matches a definition takes its
    MPL (its own name first); one GL names by a public entity takes that
    entity's MPL; every other module gets an MPL written from its binary
    entry into ``out/mpl`` (a copy of the source folder plus the new MPLs
    and their interfaces), which the editor's checker must accept.  Each
    module's definition is read in common notation.

    @param circuit The circuit (Yosys JSON).
    @param top Its top module.
    @param executable ``gl_quick.exe``.
    @param project The project folder.
    @param config_dir The batch configuration folder.
    @param tag The batch tag.
    @param binary The run's GL binary, or None.
    @param mpl_folder The MPL folder of the batch's definitions.
    @param out The output folder (created).
    @param source The arrays of the circuit's source by module name (`source_arrays`), or None.
    @return The report (format `REPORT_FORMAT`), also written as ``out/reverse_compilation.json``.
    @invariant The written MPL folder has no problem in the editor's checker (asserted).
    """
    out.mkdir(parents=True, exist_ok=True)
    modules = load_circuit(circuit)
    recovered = recover(modules, top, source)
    by_name = {item.module.name: item for item in recovered}
    definitions = definition_compacts(executable, project, config_dir, tag, binary, mpl_folder, out)
    depth, part_level = {}, {}
    for item in recovered:
        callees = [cell.type for cell in item.module.cells if cell.type in modules]
        level = 1 + max((depth[c] for c in callees), default=-1)
        if item.kind == "array" and item.array.witness is not None:
            part_level[item.module.name], level = level, level + 1
        depth[item.module.name] = level
    levels = sorted(set(depth.values()) | set(part_level.values()))
    bodies, named = [], []
    exported = out / "binary"
    for level in levels:
        for item in recovered:
            name = item.module.name
            cell = by_name[item.array.callee] if item.kind == "array" else None
            if part_level.get(name) == level:
                item.part_body = array_body(item.array, cell.compact, cell.module, cell.variables, item.parameters[5],
                                            facts=False)
                bodies.append(item.part_body)
                named.append((item, True))
            if depth[name] != level:
                continue
            if item.kind == "table":
                item.body = table_body(item.module, item.rows, item.variables)
            elif item.kind == "array" and item.array.witness is not None:
                item.body = witness_body(item.array, item.part_compact, item.parameters[5])
            elif item.kind == "array":
                item.body = array_body(item.array, cell.compact, cell.module, cell.variables, item.parameters[5])
            else:
                net = item.netlist
                witnesses = witness_names(item.module, net, item.variables)
                texts = {id(a): application_text(a, by_name[a.callee].compact, by_name[a.callee].module,
                                                 by_name[a.callee].variables, item.variables, witnesses)
                         for a in net.applications}
                item.body = chain_body(chain_order(net), net, texts, witnesses)
            bodies.append(item.body)
            named.append((item, False))
        answers = native_names(executable, project, config_dir, tag, binary, bodies, out, f"names_{level}",
                               export=exported if level == levels[-1] else None)
        for (item, part), (status, compact) in zip(named, answers):
            if part:
                item.part_status, item.part_compact = status, compact
                item.part_matches = array_matches(compact, item.parameters[5], None, definitions)
            else:
                item.status, item.compact = status, compact
                item.matches = definition_matches(item, definitions)
    binary_file = exported / f"GL_binary_{tag}.json"
    assert binary_file.is_file(), f"the native mode wrote no {binary_file}"
    entities = json.loads(binary_file.read_text(encoding="utf-8"))
    return write_mpl(recovered, entities, mpl_folder, out, circuit, top, tag, binary, binary_file)


def write_mpl(recovered: list, entities: dict, mpl_folder: Path, out: Path, circuit: Path, top: str, tag: str,
              binary: Path | None, binary_file: Path) -> dict:
    """@brief Take or write the MPL of every recovered module, read each in common notation, write the report.

    @details A module that matches hardware definitions (`definition_matches`)
    takes the MPL of its own name when that is one of them, else the first;
    a module GL names by a public entity with an MPL in the source folder
    takes that MPL.  Every other module (a new entity, or one GL already held
    under a numbered name) gets an MPL written from its binary entry
    (`entity_mpl`), named by `public_name`, with its parameters
    (`mpl_parameters`) and its interface entry (`interface_entry`, for an
    array `word_interface_entry`); callers refer to it by that name.  When
    an MPL is written, the output folder ``out/mpl`` is a copy of the source
    folder plus these MPLs; otherwise every module is read from the source
    folder.

    @param recovered The named modules, callees first.
    @param entities The exported GL binary.
    @param mpl_folder The source MPL folder.
    @param out The output folder.
    @param circuit The circuit file (for the report).
    @param top The top module.
    @param tag The batch tag.
    @param binary The GL binary loaded, or None.
    @param binary_file The exported GL binary.
    @return The report.
    @invariant The editor's checker finds no problem in the output folder (asserted).
    """
    existing = {path.stem for path in mpl_folder.glob("*.mpl")}
    interfaces = model.load_interfaces_file(mpl_folder / model.INTERFACES_FILE)
    given = {entry["name"]: entry for entry in interfaces["interfaces"]}
    taken = set(existing)
    keep, written = {}, {}
    authors, signature = {}, {}
    for item in recovered:
        _, name, arguments = parse_compact(item.compact)
        if item.matches or (not numbered_name(name) and name in existing):
            continue
        assert numbered_name(name), f"{item.module.name}: public name {name} without an MPL in {mpl_folder}"
        if name not in keep:
            parameters = mpl_parameters(item, arguments)
            mpl_name = public_name(item.module, item.compact, taken)
            keep[name] = (mpl_name, [arguments.index(p) for p in parameters])
            taken.add(mpl_name)
            authors[item.module.name] = mpl_name
            signature[item.module.name] = parameters
        written[item.module.name] = keep[name][0]
    folder = out / "mpl"
    if folder.exists():
        shutil.rmtree(folder)
    if authors:
        shutil.copytree(mpl_folder, folder, ignore=shutil.ignore_patterns("*.conjectures"))
    else:
        folder = mpl_folder
    for item in recovered:
        if item.module.name not in authors:
            continue
        mpl_name = authors[item.module.name]
        parameters = signature[item.module.name]
        own = {numbered: entry for numbered, entry in keep.items() if entry[0] != mpl_name}
        body = entity_mpl(entities, item.compact, own)
        text = f"({mpl_name}[{','.join(parameters)}]) :=\n{body}\n"
        (folder / f"{mpl_name}.mpl").write_text(text, encoding="utf-8")
        interfaces["interfaces"].append(word_interface_entry(mpl_name, item, parameters, given) if item.kind == "array"
                                        else interface_entry(mpl_name, item.module, item.variables))
    if authors:
        (folder / model.INTERFACES_FILE).write_text(json.dumps(interfaces, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
        result = mpl_check.check_saved_folder(folder)
        problems = [p for p in result["problems"] if p["mpl"] in written.values()]
        assert not problems, f"the written MPLs have problems: {problems}"
    entries = {entry["name"]: entry for entry in interfaces["interfaces"]}
    notations = {name: entry["notation"] for name, entry in entries.items() if not entry.get("atomic")}
    slots = {name: [arg["name"] for arg in entry["args"]] for name, entry in entries.items()}
    modules_report = []
    for item in recovered:
        name = parse_compact(item.compact)[1]
        if item.module.name in written:
            mpl_name = written[item.module.name]
        elif item.matches:
            mpl_name = item.module.name if item.module.name in item.matches else item.matches[0]
        else:
            mpl_name = name
        source = folder / f"{mpl_name}.mpl"
        parameters, body = split_mpl_definition(source.read_text(encoding="utf-8"), mpl_name)
        reading, uncovered = notation_reader.definition_reading(mpl_name, parameters, parse_mpl("".join(body.split())),
                                                                 notations, slots)
        array = None
        if item.kind == "array":
            net = item.array
            variable_of = {word.port: word.name for word in net.words}
            array = {"cell": net.callee, "parameter": item.source.parameter, "parameters": item.parameters,
                     "cells": item.cells, "cells_checked": sorted(set(item.source.checked)),
                     "words": [{"name": word.name, "long": word.long, "inner": word.port == net.witness}
                               for word in sorted(net.words, key=lambda word: word.order)],
                     "facts": [fact_text(fact, variable_of, item.parameters[5], "m") for fact in net.facts],
                     "part": None if net.witness is None else {
                         "expression": item.part_body, "status": item.part_status, "compact": item.part_compact,
                         "matches": item.part_matches}}
        modules_report.append({
            "module": item.module.name, "kind": item.kind, "array": array,
            "inputs": [item.variables[p.name] for p in item.module.inputs()],
            "outputs": [item.variables[p.name] for p in item.module.outputs()],
            "rows": len(item.rows) if item.kind == "table" else None,
            "expression": item.body,
            "status": item.status, "compact": item.compact, "binary_name": name, "matches": item.matches,
            "verified": item.module.name in item.matches,
            "mpl": mpl_name, "mpl_written": item.module.name in written, "mpl_file": str(source),
            "reading": reading, "uncovered": uncovered})
    report = {"format": REPORT_FORMAT, "circuit": str(circuit), "top": top, "tag": tag,
              "binary_loaded": str(binary) if binary else None, "binary_written": str(binary_file),
              "mpl_folder": str(folder), "modules": modules_report}
    (out / "reverse_compilation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    return report


def round_trip(report: dict) -> tuple:
    """@brief Whether every module came back as the definition of its own name.

    @details A module passes when GL compiles it to exactly the compact GL
    gives the definition of the module's name (`definition_matches`): the
    circuit module and the MPL are one GL entity with the same arguments.
    GL may name that entity by another definition: with the bit constants as
    parameters, ``orGate`` is ``andGate`` with ``i0`` and ``i1`` exchanged.
    An array's line says that its loop was read from the source and at which
    cell counts Yosys's circuit agreed with it; with an inner word it names
    what GL holds the cells as.

    @param report A `reverse_compile` report of a circuit GL emitted.
    @return (passed, lines): one line per module.
    """
    lines, passed = [], True
    for entry in report["modules"]:
        passed = passed and entry["verified"]
        note = ""
        if entry.get("array"):
            counts = ", ".join(str(count) for count in entry["array"]["cells_checked"])
            note = f", read from its loop; Yosys's circuit agrees at {counts} cells"
            if entry["array"]["part"]:
                part = entry["array"]["part"]
                note += f"; its cells are {part['status']} {part['compact']}" \
                        + (f", which is {', '.join(part['matches'])}" if part["matches"] else "")
        if entry["verified"]:
            lines.append(f"{entry['module']}: is GL's {entry['module']} ({entry['compact']}){note}")
        else:
            same = f", which is {', '.join(entry['matches'])}" if entry["matches"] else ""
            lines.append(f"{entry['module']}: is NOT GL's {entry['module']}: GL reads it as {entry['status']} "
                         f"{entry['compact']}{same} (MPL {entry['mpl']}){note}")
    return passed, lines


def folder_batch(folder: Path, top: str, directory: Path) -> str:
    """@brief A batch of its own for a design of an MPL folder, written as a config the native mode reads.

    @details The MPL editor's native-check batch (`configurator.compiler.native_check_batch`): the
    folder's first anchor that compiles (in the order of ``interfaces.json``), the top MPL, every MPL it
    uses in turn and the atomic MPLs, generation off; compiled by the run configurator's own batch
    compiler into ``Config<NATIVE_CHECK_TAG>.json`` in ``directory``.  The hardware definitions do not
    depend on the anchor; a batch needs one.

    @param folder The MPL folder.
    @param top The design's top MPL.
    @param directory The config folder to write into (exists).
    @return The batch tag.
    @invariant The top compiles and the folder has an anchor that compiles (asserted).
    """
    texts, interfaces, _conjectures = mpl_check.read_folder(folder)
    result = mpl_check.check_folder(texts, interfaces)
    assert top in result["mpls"] and result["mpls"][top]["ok"], f"{top} does not compile in {folder}"
    anchors = [entry["name"] for entry in interfaces["interfaces"]
               if entry["name"].startswith("Anchor") and entry["name"] in result["mpls"]
               and result["mpls"][entry["name"]]["ok"]]
    assert anchors, f"{folder} has no anchor that compiles"
    batch = batch_compiler.native_check_batch(anchors[0], [top], result, interfaces)
    definitions = {d["name"]: d for d in mpl_check.library(result)}
    config, _report = batch_compiler.compile_batch(batch, interfaces, definitions, str(folder.resolve()), None,
                                                   directory.as_posix())
    tag = batch_compiler.NATIVE_CHECK_TAG
    (directory / f"Config{tag}.json").write_text(model.dumps(config), encoding="utf-8")
    return tag


def design_parameters(design: Path, top: str) -> dict:
    """@brief The parameter values an emitted design's top module is elaborated at.

    @details The hardware compiler writes ``<top>.hw.json`` beside ``<top>.sv``.  A top module of kind
    ``array`` has its top index as its one parameter and is read at `ROUND_TRIP_TOP_INDEX`; any other
    top, and a design without the JSON file (a circuit from elsewhere), has no parameter.

    @param design The SystemVerilog file.
    @param top Its top module.
    @return Dict parameter name -> value; empty for a design of bits.
    """
    description = design.parent / f"{top}.hw.json"
    if not description.is_file():
        return {}
    modules = {module["name"]: module for module in json.loads(description.read_text(encoding="utf-8"))["modules"]}
    assert top in modules, f"{description} has no module {top}"
    return {modules[top]["parameter"]: ROUND_TRIP_TOP_INDEX} if modules[top]["kind"] == "array" else {}


def round_trip_design(design: Path, top: str, folder: Path, out: Path, suite: Path,
                      executable: Path | None = None, against: str | None = None) -> dict:
    """@brief The round trip of an emitted design: its circuit must come back as the folder's definitions.

    @details The step the hardware compile and the external check run after every compile, so both
    directions are tested each time.  The source is read before any elaboration (`source_tree`,
    `source_arrays`): a parametric module is an array whose statement is its loop.  Yosys makes the
    circuit of the emitted SystemVerilog (`circuit_from_sv`; an array top at the top index
    `ROUND_TRIP_TOP_INDEX`), a batch of the folder's own definitions is compiled (`folder_batch`), and
    the circuit is reverse-compiled against it with no run binary (`reverse_compile`); every module
    must come back as the existing MPL of its own name (`round_trip`).  For an array top Yosys's
    circuits at the top indices `ROUND_TRIP_WIDTHS` are checked against the loop as well
    (`array_instance`), one cell included.  A circuit from elsewhere, whose top is no MPL of the
    folder, is read the same way against the batch of an MPL of the folder (``against``); it does not
    pass as its own name, and the report says what GL reads it as.

    @param design The emitted SystemVerilog.
    @param top Its top module (the MPL compiled).
    @param folder The MPL folder it was compiled from.
    @param out The output folder; emptied first.
    @param suite The OSS CAD Suite folder.
    @param executable ``gl_quick.exe``; None for the pipeline's (`run_modes._find_gl_quick_exe`).
    @param against The MPL of the folder whose batch names the circuit (the MPL and every MPL it uses); None
        for the top itself, an emitted design.
    @return A dict: ``passed``, ``lines`` (one per module), ``report`` (the report file).
    """
    if executable is None:
        import run_modes
        executable = Path(run_modes._find_gl_quick_exe())
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    source = source_arrays(source_tree(design, out / "source", suite))
    parameters = {}
    if top in source:
        parameters = {source[top].parameter: ROUND_TRIP_TOP_INDEX}
        for width in ROUND_TRIP_WIDTHS:
            modules = load_circuit(circuit_from_sv(design, top, out / f"circuit_{width}", suite,
                                                   {source[top].parameter: width}))
            array_instance(source[top], modules[top], modules)
    circuit = circuit_from_sv(design, top, out / "circuit", suite, parameters)
    config = out / "config"
    config.mkdir()
    tag = folder_batch(folder, against or top, config)
    report = reverse_compile(circuit, top, executable, PROJECT_ROOT, config, tag, None, folder, out, source)
    passed, lines = round_trip(report)
    return {"passed": passed, "lines": lines, "report": str(out / "reverse_compilation.json")}


def main(argv: list | None = None) -> int:
    """@brief Command line: reverse-compile a circuit, optionally as the round-trip check of an emitted design.

    @param argv Arguments (default: the process's).
    @return 0, or with ``--verify`` 1 when a module did not come back as itself.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0].replace("@brief ", ""))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--circuit", help="a Yosys JSON netlist")
    source.add_argument("--sv", help="SystemVerilog; Yosys makes its circuit first")
    parser.add_argument("--top", required=True, help="the top module")
    parser.add_argument("--tag", required=True, help="the batch whose definitions GL names against, e.g. HWD1")
    parser.add_argument("--config-dir", required=True, help="the run's compiled configuration folder")
    parser.add_argument("--binary", help="the run's GL binary (GL_binary_<Tag>.json); none when absent")
    parser.add_argument("--mpl-folder", required=True, help="the run's MPL folder")
    parser.add_argument("--out", required=True, help="the output folder")
    parser.add_argument("--executable", default="GL_Quick_VS/GL_Quick/gl_quick.exe")
    parser.add_argument("--suite", default=os.environ.get("GL_OSS_CAD_SUITE"),
                        help="the OSS CAD Suite folder for --sv (default: GL_OSS_CAD_SUITE)")
    parser.add_argument("--verify", action="store_true",
                        help="round trip: every module must come back as the existing MPL of its own name")
    parser.add_argument("--chparam", action="append", default=[], metavar="NAME=VALUE",
                        help="with --sv: the value Yosys builds a parametric top at, such as n=7 for an array of "
                             "eight cells (default: four cells); the statement is read from the loop all the same")
    arguments = parser.parse_args(argv)
    project = Path.cwd()
    out = Path(arguments.out).resolve()
    if arguments.sv:
        assert arguments.suite, "no OSS CAD Suite folder: pass --suite or set GL_OSS_CAD_SUITE"
        values = {}
        for text in arguments.chparam:
            assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=[0-9]+", text), f"--chparam takes NAME=VALUE, not {text!r}"
            values[text.split("=")[0]] = int(text.split("=")[1])
        design, suite = Path(arguments.sv).resolve(), Path(arguments.suite)
        source = source_arrays(source_tree(design, out / "source", suite))
        if arguments.top in source and not values:
            values = {source[arguments.top].parameter: ROUND_TRIP_TOP_INDEX}
        circuit = circuit_from_sv(design, arguments.top, out / "circuit", suite, values)
    else:
        circuit, source = Path(arguments.circuit).resolve(), None
    report = reverse_compile(circuit, arguments.top, Path(arguments.executable).resolve(), project,
                             Path(arguments.config_dir).resolve(), arguments.tag,
                             Path(arguments.binary).resolve() if arguments.binary else None,
                             Path(arguments.mpl_folder).resolve(), out, source)
    for entry in report["modules"]:
        written = "written" if entry["mpl_written"] else "taken"
        print(f"{entry['module']}: {entry['kind']}, {entry['status']} {entry['compact']}, MPL {entry['mpl']} ({written})")
    if not arguments.verify:
        return 0
    passed, lines = round_trip(report)
    print("\n".join(lines))
    print("round trip: " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
