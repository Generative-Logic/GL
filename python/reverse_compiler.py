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
  ladder's ``rippleCarry.mpl``.  A parametric module that instantiates
  modules of words is a structure of arrays, read from its instances
  (`source_structure`, `structure_statement`, `structure_body`,
  `structure_instance`).  Callees are recovered before their callers.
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
from hardware_check import YOSYS_PROCESSES, run_tool, suite_environment, tool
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
# The shift amount a design with one is elaborated at for its round trip (and drawn at in the hardware view).
ROUND_TRIP_SHIFT = 1
# The stride modulus a guarded array with one is elaborated at for its round trip (and drawn at in the hardware view).
ROUND_TRIP_MODULUS = 2
# The kinds of `.hw.json` a module of words has: its top index is a parameter.
DESIGN_WORD_KINDS = ("array", "array_structure", "wiring", "guarded_array")
# Further shift amounts at which the round trip checks Yosys's circuit of a top with a shift amount, each at every top
# index it checks (ROUND_TRIP_WIDTHS and ROUND_TRIP_TOP_INDEX): none, two, and more than the word has elements.
ROUND_TRIP_SHIFTS = (0, 2, 5)
# Positive shift amounts checked when a shift parameter has a positive default (k >= 1, e.g. prefix trees).
ROUND_TRIP_POSITIVE_SHIFTS = (1, 2, 4)
# Valid (shift, modulus) pairs checked for guarded arrays with a stride modulus (0 < k < e, e > 0).
ROUND_TRIP_MODULUS_PAIRS = ((1, 2), (2, 4))
# The MPL that types a word and the atomic MPL that reads a function value (the hardware compiler's names).
WORD_TYPING = "sequence"
FUNCTION_VALUE = "in2"
# The recovered kinds of a module of words, and where the statement of each is read from in the source.
WORD_KINDS = ("array", "array_structure", "wiring", "guarded_array")
READ_FROM = {"array": "its loop", "array_structure": "its instances", "wiring": "its clauses",
             "guarded_array": "its guarded clauses"}
# The MPLs of the order of the naturals and the atomic MPLs of arithmetic and membership a wiring or guarded-array
# clause states its conditions and steps with: (strictOrder[N,+,a,b]) a < b, (preorder[N,+,a,b]) a <= b,
# (preorder[N,*,e,i]) e | i, (lowerInClass[N,+,*,k,e,i]) k <= i & e | (i - k), (in3[a,k,b,+]) a + k = b, (in[a,N]).
STRICT_ORDER = "strictOrder"
PREORDER = "preorder"
LOWER_IN_CLASS = "lowerInClass"
ARITHMETIC = "in3"
MEMBERSHIP = "in"
MULTIPLICATION = "*"
# The meaning the reverse compiler gives the MPLs it writes by name: each one's parameters and body (without whitespace)
# as `files/definitions` defines it; a folder that defines one otherwise is refused (`check_named_definitions`).  The
# hardware compiler holds the same definitions (`HardwareCompiler::checkNamedDefinition`).
NAMED_DEFINITIONS = {
    WORD_TYPING: (["N", "+", "n", "m", "seq"], "!(>[I](interval[N,+,n,m,I])!(fXY[seq,I,N]))"),
    STRICT_ORDER: (["N", "+", "n", "m"], "(&(preorder[N,+,n,m])!(=[n,m]))"),
    PREORDER: (["N", "+", "n", "m"], "!(>[p](in[p,N])!(in3[n,p,m,+]))"),
    LOWER_IN_CLASS: (["N", "+", "*", "k", "e", "i"], "!(>[l](in3[l,k,i,+])!(preorder[N,*,e,l]))"),
}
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
    writes them; ``index`` is the cell's position in the module.  For an
    instance of a ``$paramod`` specialization, ``callee_parameters`` holds
    the integer parameter values Yosys elaborated that specialization at.
    """

    name: str
    type: str
    connections: dict
    index: int
    callee_parameters: dict = field(default_factory=dict)


@dataclass
class CircuitModule:
    """@brief One module of a circuit: ports in declaration order, cells, visible net names.

    @details ``netnames`` maps a net number to the first visible name Yosys
    kept for it; names are only used to make the written MPL readable.
    ``parameters`` maps each parameter Yosys elaborated the module at to its
    value (a wiring array's or guarded array's circuit needs its shift amount
    and stride modulus).  When Yosys elaborates one parametric source module
    at several parameter tuples in the same circuit (multiple ``$paramod``
    entries sharing one ``hdlname``), ``extra_elaborations`` holds the
    remaining `CircuitModule` elaborations so every elaboration is verified
    against the source.
    """

    name: str
    ports: list
    cells: list
    netnames: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    extra_elaborations: list = field(default_factory=list)

    def all_elaborations(self) -> list:
        """@brief Every elaboration of this source module in the circuit, primary first.

        @details Returns ``[self]`` concatenated with ``self.extra_elaborations``
        so circuit checks and dependency walks inspect every Yosys ``$paramod``
        specialization grouped under this source module name.

        @return List of `CircuitModule` instances (length 1 for a single elaboration).
        """
        return [self] + self.extra_elaborations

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
    loop's index or at the next one), ``("bit", port)`` (a one-bit input
    every cell reads, a multiplexer's select) or ``("const", "i0" | "i1")``.  The
    continuous assigns: ``drives`` maps an inner word to what its element 0
    is (``("bit", input port)`` or ``("const", constant)``), ``reads`` lists
    ``(output bit, word, place)`` with the place ``("zero",)`` or
    ``("top", 0 | 1)``, ``slices`` maps an output word ``[n+1:1]`` to the
    inner word whose elements from 1 on it shows.  ``checked`` collects the
    cell counts at which an elaborated circuit was found to be this array
    (`array_instance`).  ``shift`` is None: an array of cells has no shift
    amount.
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
    shift: str | None = None
    shifts: list = field(default_factory=list)


@dataclass
class SourceClause:
    """@brief One loop of a wiring array as its source states it: under conditions, one word element is set.

    @details ``index`` is the loop's genvar.  A term is ``("loop", m)``, the
    loop index plus m (-1, 0 or 1) shift amounts, or ``("param", name)``, the
    top index or the shift amount.  ``conditions`` lists ``(left, relation,
    right)`` with the relation ``<`` or ``<=``; ``target`` is ``(word,
    term)``; ``value`` ``("word", word, term)`` or ``("const", "i0" | "i1")``.
    """

    index: str
    conditions: list
    target: tuple
    value: tuple


@dataclass
class SourceWiring:
    """@brief A parametric module of the source that assigns word elements in loops: a wiring array.

    @details ``parameter`` is the top index (the name the word ranges use),
    ``shift`` the other parameter or None; ``shift_default`` is the default
    integer value of ``shift`` from the module header (0 for shifts);
    ``words`` maps each word port to its `SourceWord` (all of the indices
    0..n), ``order`` lists the ports, ``clauses`` the `SourceClause` in
    source order.  ``checked`` and ``shifts`` collect the cell counts and
    shift amounts at which an elaborated circuit was found to be this wiring
    (`wiring_instance`).
    """

    module: str
    parameter: str
    shift: str | None
    words: dict
    order: list
    clauses: list
    checked: list = field(default_factory=list)
    shifts: list = field(default_factory=list)
    shift_default: int = 0


@dataclass(frozen=True)
class SourceGuardedCondition:
    """@brief One guard conjunct of a guarded-array loop.

    @details ``kind`` is ``<``, ``<=``, ``div`` (``(i % e) == 0``) or
    ``lower_div`` (``(k <= i) && (((i - k) % e) == 0)``).  For ``<`` and
    ``<=``, ``left`` and ``right`` are terms of `source_term`; for ``div``,
    ``modulus`` names the stride modulus parameter; for ``lower_div``,
    ``shift`` and ``modulus`` name the shift and stride modulus parameters.
    """

    kind: str
    left: tuple | None = None
    right: tuple | None = None
    shift: str | None = None
    modulus: str | None = None


@dataclass(frozen=True)
class SourceGuardedCall:
    """@brief One bit-module instantiation inside a guarded-array loop.

    @details ``callee`` is the instantiated bit module, ``name`` the instance
    name, and ``pins`` maps each pin to ``("word", word_name, term)`` or
    ``("const", "i0" | "i1")``.
    """

    callee: str
    name: str
    pins: dict


@dataclass
class SourceGuardedClause:
    """@brief One loop of a guarded array: under conditions, instantiate bit cells or assign a word element.

    @details Either ``calls`` is non-empty (one or more bit-module instances
    forming the clause's cell helper) and ``target``/``value`` are None, or
    ``calls`` is empty and ``target``/``value`` describe a direct element
    assign as in `SourceClause`.
    """

    index: str
    conditions: list
    calls: list = field(default_factory=list)
    target: tuple | None = None
    value: tuple | None = None


@dataclass
class SourceGuardedArray:
    """@brief A parametric module whose loops instantiate bit cells or assign elements under index guards.

    @details ``parameter`` is the top index, ``shift`` the shift parameter or
    None, ``modulus`` the stride modulus parameter or None, ``shift_default``
    the header default of ``shift``.  ``words`` maps each port to its
    `SourceWord` (all ``[n:0]``), ``order`` lists ports, ``clauses`` holds
    the `SourceGuardedClause` list.  ``checked``, ``shifts`` and ``moduli``
    record every elaborated circuit checked by `guarded_array_instance`.
    """

    module: str
    parameter: str
    shift: str | None
    modulus: str | None
    words: dict
    order: list
    clauses: list
    shift_default: int = 1
    checked: list = field(default_factory=list)
    shifts: list = field(default_factory=list)
    moduli: list = field(default_factory=list)


@dataclass(frozen=True)
class SourceLocalParam:
    """@brief One ``localparam int`` declaration in a structure of arrays.

    @details ``kind`` is ``succ`` (``x + 1``), ``double`` (``x + x`` or
    ``1 + 1``) or ``const`` (non-negative integer literal).  ``operand`` is
    ``("name", ident)`` or ``("const", "i1")`` for ``succ``/``double``;
    ``value`` holds the integer for ``const``.
    """

    name: str
    kind: str
    operand: tuple | None = None
    value: int | None = None


@dataclass
class SourceInstance:
    """@brief One instance of a structure of arrays as its source states it.

    @details ``callee`` is the instantiated module, ``name`` the instance's
    name (it decides nothing), ``parameters`` maps each parameter of the
    callee to the caller's parameter/localparam name (``str``) or integer
    constant (``0`` or ``1``), ``pins`` maps each port of the callee to
    ``("name", net)``, ``("slice", net, high_index, low_index)`` or
    ``("const", "i0" | "i1")``.
    """

    callee: str
    name: str
    parameters: dict
    pins: dict


@dataclass
class SourceStructure:
    """@brief A parametric module that instantiates modules of words, as its source states it: a structure of arrays.

    @details ``parameter`` is the top index (the name the word ranges use),
    ``shift`` the module's other parameter, the shift amount, or None,
    ``shift_default`` its header default.  ``words`` maps each declared word
    to its `SourceWord` (ports in port order, then inner words), ``bits``
    each one-bit port to its direction, ``order`` lists the ports,
    ``instances`` the `SourceInstance` in source order, ``localparams`` the
    `SourceLocalParam` declarations in source order, and ``drives`` maps an
    inner word whose element 0 is tied by ``assign W[0] = ...`` to
    ``("bit", input_port)`` or ``("const", "i0" | "i1")``.  ``checked`` and
    ``shifts`` collect the checked elaboration points.
    """

    module: str
    parameter: str
    shift: str | None
    words: dict
    bits: dict
    order: list
    instances: list
    checked: list = field(default_factory=list)
    shifts: list = field(default_factory=list)
    localparams: list = field(default_factory=list)
    drives: dict = field(default_factory=dict)
    shift_default: int = 0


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
    ``("word", declared word, 0 | 1)``, ``("bit", variable)`` (a one-bit
    parameter every cell reads) or ``("const", "i0" | "i1")``.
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
class WiringNet:
    """@brief What a wiring array states: its words and its clauses as MPL.

    @details ``words`` are `ArrayWord` (every port a word over 0..n, input or
    output); ``clauses`` the clause expressions (`wiring_clause_text`), in
    source order.  A wiring array has no one-bit ports, facts or witness.
    """

    words: list
    clauses: list
    bits: list = field(default_factory=list)
    facts: list = field(default_factory=list)
    witness: None = None


@dataclass
class GuardedArrayNet:
    """@brief What a guarded array states: its words, its guarded clauses and its helper specifications.

    @details ``words`` are `ArrayWord` (every port a word over 0..n),
    ``clauses`` the `SourceGuardedClause` entries, ``variable_of`` maps each
    declared word to its variable, ``parameter_of`` maps each header
    parameter (top, shift, modulus) to its variable, and ``uses_multiply``
    records whether any clause uses ``*`` (divisibility or lower-in-class).
    ``helpers`` maps each cell-call clause index to its helper metadata
    (outer variables, bound variables, candidate MPL helper bodies) so
    `reverse_compile` names the helper existences first and substitutes the
    resulting compacts into the guarded-array clauses.
    """

    words: list
    clauses: list
    variable_of: dict
    parameter_of: dict
    uses_multiply: bool
    uses_lower_div: bool
    shift: str | None = None
    helpers: dict = field(default_factory=dict)
    bits: list = field(default_factory=list)
    facts: list = field(default_factory=list)
    witness: None = None


@dataclass
class StructureApplication:
    """@brief One instance of a structure of arrays in GL's terms: the callee and its variables read as the caller's.

    @details ``callee`` is the instantiated module; ``variables`` maps each
    variable of the callee's statement that a pin or parameter meets to the
    caller's variable; ``drives`` and ``reads`` are the caller's inner words
    (declared names) the instance drives and reads; ``top_variable`` is the
    caller variable passed to the callee's top index (used when typing extra
    driven inner words of a multi-output instance).
    """

    callee: str
    variables: dict
    drives: list
    reads: list
    top_variable: str = ""


@dataclass
class StructureNet:
    """@brief What a structure of arrays states: its words, its one-bit ports, its applications, its integer witnesses and its facts.

    @details ``words`` are `ArrayWord` (the word parameters in port order, a
    word whose element 0 is an input bit or a constant under the name of its
    output part, then the inner words with direction ``inner``, which are
    witnesses); ``bits`` lists ``(port position, variable, direction)`` of
    the one-bit ports that are parameters; ``applications`` the
    `StructureApplication` in source order; ``facts`` ``(("zero",), value,
    declared word)`` for element-0 ties; ``param_witnesses`` lists
    ``(variable, premise_mpl)`` for integer witnesses introduced by
    ``localparam`` declarations (``(in2[n,m,s])`` or ``(in[d,N])``);
    ``arithmetic_facts`` lists ``(in3[a,a,c,+])`` doubling facts;
    ``computed_affine`` is ``(scale, constant)`` when the structure exports a
    computed integer parameter (``scale * shift + constant``), else None;
    ``uses_multiply`` records whether any callee uses ``*``; ``roles`` maps
    each port of the module to its part of the statement.
    """

    words: list
    bits: list
    applications: list
    facts: list
    roles: dict
    witness: None = None
    param_witnesses: list = field(default_factory=list)
    arithmetic_facts: list = field(default_factory=list)
    computed: str | None = None
    computed_affine: tuple | None = None
    uses_multiply: bool = False


@dataclass
class Recovered:
    """@brief What the reverse compiler made of one circuit module.

    @details ``kind`` is ``table``, ``netlist``, ``array``, ``wiring``,
    ``guarded_array`` or ``array_structure``; ``variables`` maps each port
    to the variable name the module's expression uses; ``body`` is the
    expression offered to GL; ``status`` and ``compact`` GL's answer for it;
    ``matches`` the hardware definitions GL compiles to exactly that compact
    (`definition_matches`); ``parameters`` are a word module's expression
    parameters (`array_parameters`), ``top`` its top-index variable,
    ``shift`` its shift variable (or None), ``modulus`` its stride modulus
    variable (or None), ``computed`` its exported computed-integer variable
    (or None), and ``ports`` the variables of its ports among them.
    """

    module: CircuitModule
    kind: str
    variables: dict
    rows: list = field(default_factory=list)
    netlist: Netlist | None = None
    array: ArrayNet | None = None
    parameters: list = field(default_factory=list)
    top: str = ""
    shift: str | None = None
    modulus: str | None = None
    computed: str | None = None
    ports: list = field(default_factory=list)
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
    helper_compacts: dict = field(default_factory=dict)


def load_circuit(path: Path) -> dict:
    """@brief Read a Yosys JSON netlist into circuit modules.

    @details Every port is an input or an output: one bit, or a word (several
    bits, or a range that does not start at 0); `$scopeinfo` cells are left
    out; visible net names (``hide_name`` 0, one bit) are kept for readable
    witness names.  A module Yosys elaborated with parameters below the top
    (``$paramod...``, an array, guarded array or structure instantiated by a
    caller) is named by its source module, the attribute ``hdlname`` Yosys
    gives it, and so are the instances of it.  Multiple ``$paramod``
    elaborations of one source module (with different parameter values, such
    as prefix-tree stages at distinct strides) are grouped under that source
    module name (`CircuitModule.extra_elaborations`) and each caller cell
    keeps the callee specialization's decoded parameter values in
    `Cell.callee_parameters`.

    @param path The Yosys JSON file.
    @return Dict module name -> `CircuitModule`, in the file's order.
    @invariant The file is a Yosys JSON netlist with a ``modules`` object, every ``$paramod`` module has its
        ``hdlname``, parameter default values are integers or binary bitstrings, and multiple elaborations of one
        source module share the same port names and directions in order (asserted).
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    assert "modules" in document, f"{path}: not a Yosys JSON netlist"
    source_name, raw_params = {}, {}
    for raw_name, body in document["modules"].items():
        if raw_name.startswith("$paramod"):
            assert body.get("attributes", {}).get("hdlname"), f"{path}: the module {raw_name} has no hdlname"
            source_name[raw_name] = body["attributes"]["hdlname"]
        values = body.get("parameter_default_values") or {}
        assert all(isinstance(value, int) or re.fullmatch(r"[01]+", str(value)) for value in values.values()), \
            f"{path}: the module {raw_name} has parameter values {values} that are no numbers"
        raw_params[raw_name] = {key: value if isinstance(value, int) else int(value, 2) for key, value in values.items()}
    modules = {}
    for raw_name, body in document["modules"].items():
        name = source_name.get(raw_name, raw_name)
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
        cells = [Cell(cell_name, source_name.get(cell["type"], cell["type"]), cell["connections"], index,
                      dict(raw_params.get(cell["type"], {})))
                 for index, (cell_name, cell) in enumerate(body.get("cells", {}).items())
                 if cell["type"] not in IGNORED_CELLS]
        netnames = {}
        for net_name, net in body.get("netnames", {}).items():
            if not net.get("hide_name", 0) and len(net["bits"]) == 1 and isinstance(net["bits"][0], int):
                netnames.setdefault(net["bits"][0], net_name)
        elaborated = CircuitModule(name, ports, cells, netnames, dict(raw_params[raw_name]))
        if name not in modules:
            modules[name] = elaborated
        else:
            primary = modules[name]
            assert [(p.name, p.direction) for p in elaborated.ports] == [(p.name, p.direction) for p in primary.ports], \
                f"{path}: elaborations of {name} disagree on ports"
            primary.extra_elaborations.append(elaborated)
    return modules


def circuit_from_sv(design: Path, top: str, work: Path, suite: Path, parameters: dict | None = None) -> Path:
    """@brief Make the circuit of a SystemVerilog design with Yosys: hierarchy kept, own logic as AND and NOT gates.

    @details The design is copied into ``work``; Yosys reads it, keeps one
    module per SystemVerilog module (``hierarchy -check``), turns processes
    and word-level cells into gates (``proc``, ``techmap``) and every gate
    into AND and NOT (``aigmap``), and writes the JSON netlist.  ``proc``
    runs as `hardware_check.YOSYS_PROCESSES`, with ``-norom``: a case
    statement stays logic, so a truth table of eight rows is gates like any
    other, not a read-only memory.  A top with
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
    script = (f"read_verilog -sv {local.name}; hierarchy -check -top {top}{values}; {YOSYS_PROCESSES}; opt_clean; techmap; "
              f"aigmap; opt_clean; write_json {circuit.name}")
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
        for variant in modules[name].all_elaborations():
            for cell in variant.cells:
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
    element ``W[i]`` or ``W[i + 1]`` of a declared word, a one-bit input port
    (every cell reads the same bit) or a bit constant.  Nothing is
    elaborated: the statement is the loop itself.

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
        elif operand[0] == "name" and bits.get(operand[1]) == "input":
            pins[connection["name"]] = ("bit", operand[1])
        elif operand[0] == "element" and operand[1] in words and words[operand[1]].low == 0 \
                and operand[2][0] == index and 0 <= operand[2][1] <= words[operand[1]].high:
            pins[connection["name"]] = ("word", operand[1], operand[2][1])
        else:
            raise Unsupported(f"{where} is no element of a word at {index} or {index} + 1 inside the word's indices, "
                              "no one-bit input and no bit constant")
    return SourceArray(name, parameter, index, members[0]["type"], words, bits, order, pins, drives, reads, slices)


def source_header_parameters(header: dict, where: str) -> list:
    """@brief The parameter names and integer defaults declared in a module header.

    @details Walks ``header["parameters"]["declarations"]`` in declaration
    order; a parameter without an initializer defaults to 0.

    @param header The module header node of slang's syntax tree.
    @param where The module name, for error messages.
    @return List of ``(name, default_int)`` pairs.
    @invariant Every parameter default initializer is an integer literal (`Unsupported` otherwise).
    """
    found = []
    for declaration in header["parameters"]["declarations"]:
        if not isinstance(declaration, dict):
            continue
        for declarator in declaration.get("declarators", []):
            if not isinstance(declarator, dict):
                continue
            default = 0
            if "initializer" in declarator:
                parsed = source_index(declarator["initializer"]["expr"], f"{where}: parameter {declarator['name']}")
                if parsed[0] is not None:
                    raise Unsupported(f"{where}: parameter {declarator['name']} default {source_text(declarator['initializer'])} "
                                      "is not an integer literal")
                default = parsed[1]
            found.append((declarator["name"], default))
    return found


def source_structure(module: dict) -> SourceStructure:
    """@brief Read a parametric module of the source that instantiates modules: a structure of arrays.

    @details The module has one or two parameters: the top index, the name
    every word range uses, and optionally the shift amount.  A port is one
    bit or a word ``[n:0]``, ``[n+1:0]``, or an output ``[n+1:1]``; an inner
    net is a word from index 0.  Members may also include ``localparam int``
    declarations (``x + 1``, ``x + x``, ``1 + 1``, or a non-negative integer
    literal), ``assign W[0] = <input bit | 1'b0 | 1'b1>`` tying element 0 of
    an inner word, and module instances with named parameter assignments
    (header parameters, localparams, or integer ``0`` / ``1``) and named
    connections (whole port or inner word, word slice ``W[n+1:1]`` or
    ``W[n:0]``, or a bit constant).  Nothing is elaborated.

    @param module The ``ModuleDeclaration`` node of slang's syntax tree; it has a parameter list.
    @return The `SourceStructure`.
    @invariant Every other construction is `Unsupported`, with the module and the construction's text.
    """
    header = module["header"]
    name = header["name"]
    header_params = source_header_parameters(header, name)
    parameters = [param for param, _ in header_params]
    defaults = dict(header_params)
    if len(parameters) not in (1, 2):
        raise Unsupported(f"{name}: a structure of arrays has a top index and at most a shift amount; this module has "
                          f"{len(parameters)} parameters")

    def span(data_type, what):
        dimensions = [dimension for dimension in data_type.get("dimensions", []) if isinstance(dimension, dict)]
        if not dimensions:
            return None
        selector = dimensions[0].get("specifier", {}).get("selector", {})
        if len(dimensions) != 1 or selector.get("kind") != "SimpleRangeSelect":
            raise Unsupported(f"{name}: {what} has the dimensions {source_text(dimensions)}; a word has one range")
        high = source_index(selector["left"], f"{name}: {what}")
        low = source_index(selector["right"], f"{name}: {what}")
        if high[0] not in parameters or high[1] not in (0, 1) or low not in ((None, 0), (None, 1)) or low[1] > high[1]:
            raise Unsupported(f"{name}: {what} has the range [{source_text(selector)}]; a word is [n:0], [n+1:0] or "
                              "[n+1:1], n a parameter")
        return high[0], high[1], low[1]

    words, bits, order, tops = {}, {}, [], set()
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
            continue
        if found[2] == 1 and head["direction"] != "output":
            raise Unsupported(f"{name}: the input {port_name} starts at index 1; only an output is the half of a word")
        words[port_name] = SourceWord(port_name, head["direction"], found[1], found[2])
        tops.add(found[0])
    instances, localparams, localparam_names, drives = [], [], set(), {}
    valid_params = set(parameters)

    def unwrap(node):
        while isinstance(node, dict) and node.get("kind") in SOURCE_WRAPPERS:
            node = node[SOURCE_WRAPPERS[node["kind"]]]
        return node

    for member in module["members"]:
        kind = member.get("kind") if isinstance(member, dict) else None
        if kind == "DataDeclaration" and member.get("type", {}).get("kind") == "LogicType":
            found = span(member["type"], "an inner net")
            for declarator in member["declarators"]:
                if not isinstance(declarator, dict):
                    continue
                if found is None or found[2] != 0 or "initializer" in declarator or declarator["name"] in words \
                        or declarator["name"] in bits or declarator["name"] in valid_params:
                    raise Unsupported(f"{name}: the inner net {source_text(member)} is no word from index 0 with a "
                                      "name of its own")
                words[declarator["name"]] = SourceWord(declarator["name"], "inner", found[1], 0)
                tops.add(found[0])
        elif kind == "ParameterDeclarationStatement":
            decl = member.get("parameter", {})
            decls = [d for d in decl.get("declarators", []) if isinstance(d, dict)]
            if decl.get("keyword") != "localparam" or len(decls) != 1 or "initializer" not in decls[0]:
                raise Unsupported(f"{name}: {source_text(member)[:60]} is not a localparam declaration")
            lp_name = decls[0]["name"]
            if lp_name in valid_params or lp_name in words or lp_name in bits:
                raise Unsupported(f"{name}: localparam {lp_name} reuses an existing name")
            expr = unwrap(decls[0]["initializer"]["expr"])
            ekind = expr.get("kind") if isinstance(expr, dict) else None
            if ekind == "IntegerLiteralExpression" and str(expr.get("literal", "")).isdigit():
                localparams.append(SourceLocalParam(lp_name, "const", value=int(expr["literal"])))
            elif ekind == "AddExpression":
                left, right = unwrap(expr["left"]), unwrap(expr["right"])
                lk = left.get("kind") if isinstance(left, dict) else None
                rk = right.get("kind") if isinstance(right, dict) else None
                if lk == "IntegerLiteralExpression" and str(left.get("literal")) == "1" \
                        and rk == "IntegerLiteralExpression" and str(right.get("literal")) == "1":
                    localparams.append(SourceLocalParam(lp_name, "double", operand=("const", BIT_CONSTANTS[1])))
                elif lk == "IdentifierName" and rk == "IdentifierName" \
                        and left["identifier"] == right["identifier"] and left["identifier"] in valid_params:
                    localparams.append(SourceLocalParam(lp_name, "double", operand=("name", left["identifier"])))
                elif lk == "IdentifierName" and left["identifier"] in valid_params \
                        and rk == "IntegerLiteralExpression" and str(right.get("literal")) == "1":
                    localparams.append(SourceLocalParam(lp_name, "succ", operand=("name", left["identifier"])))
                elif rk == "IdentifierName" and right["identifier"] in valid_params \
                        and lk == "IntegerLiteralExpression" and str(left.get("literal")) == "1":
                    localparams.append(SourceLocalParam(lp_name, "succ", operand=("name", right["identifier"])))
                else:
                    raise Unsupported(f"{name}: localparam {lp_name} = {source_text(expr)} is not x + 1, x + x, 1 + 1 or a constant")
            else:
                raise Unsupported(f"{name}: localparam {lp_name} = {source_text(expr)} is not x + 1, x + x, 1 + 1 or a constant")
            localparam_names.add(lp_name)
            valid_params.add(lp_name)
        elif kind == "ContinuousAssign":
            for assignment in member["assignments"]:
                if not isinstance(assignment, dict):
                    continue
                where = f"{name}: the assign {source_text(assignment)}"
                if assignment.get("kind") != "AssignmentExpression":
                    raise Unsupported(f"{name}: ContinuousAssign ({source_text(member)[:60]}) is not read in a structure of arrays")
                left = source_operand(assignment["left"], where)
                right = source_operand(assignment["right"], where)
                inner = left[1] if left[0] == "element" and left[1] in words and words[left[1]].direction == "inner" \
                    else None
                if inner is not None and left[2] == (None, 0) and inner not in drives \
                        and (right[0] == "const" or right[0] == "name" and bits.get(right[1]) == "input"):
                    drives[inner] = ("bit", right[1]) if right[0] == "name" else right
                else:
                    raise Unsupported(f"{name}: ContinuousAssign ({source_text(member)[:60]}) is not read in a structure of "
                                      "arrays; only element 0 of an inner word from an input bit or a constant is")
        elif kind == "HierarchyInstantiation":
            assigned = {}
            for assignment in (member.get("parameters") or {}).get("parameters", []):
                if not isinstance(assignment, dict):
                    continue
                expr = unwrap(assignment.get("expr", {}))
                ekind = expr.get("kind") if isinstance(expr, dict) else None
                if assignment.get("kind") == "NamedParamAssignment" and ekind == "IdentifierName" \
                        and expr["identifier"] in valid_params:
                    assigned[assignment["name"]] = expr["identifier"]
                elif assignment.get("kind") == "NamedParamAssignment" and ekind == "IntegerLiteralExpression" \
                        and str(expr.get("literal")) in ("0", "1"):
                    assigned[assignment["name"]] = int(expr["literal"])
                else:
                    raise Unsupported(f"{name}: the parameter {source_text(assignment)} is not passed on by name as a "
                                      "parameter of the module")
            listed = [instance for instance in member.get("instances", []) if isinstance(instance, dict)]
            if len(listed) != 1:
                raise Unsupported(f"{name}: {source_text(member)[:80]} declares {len(listed)} instances; one per statement")
            pins = {}
            for connection in listed[0]["connections"]:
                if not isinstance(connection, dict):
                    continue
                where = f"{name}: the connection {source_text(connection)}"
                if connection.get("kind") != "NamedPortConnection" or "expr" not in connection:
                    raise Unsupported(f"{where} is not a named connection with an expression")
                operand = source_operand(connection["expr"], where)
                if operand[0] not in ("name", "const", "slice") \
                        or (operand[0] == "name" and operand[1] not in words and operand[1] not in bits) \
                        or (operand[0] == "slice" and operand[1] not in words):
                    raise Unsupported(f"{where} is no port or inner word of {name}, whole, and no bit constant")
                pins[connection["name"]] = operand
            instances.append(SourceInstance(member["type"], listed[0]["decl"]["name"], assigned, pins))
        else:
            raise Unsupported(f"{name}: {kind} ({source_text(member)[:60]}) is not read in a structure of arrays; inner "
                              "words and instances are")
    if len(tops) != 1:
        raise Unsupported(f"{name}: the word ranges name {sorted(tops) or 'no parameter'}; a structure of arrays has one "
                          "top index")
    top = next(iter(tops))
    shift = next((parameter for parameter in parameters if parameter != top), None)
    shift_default = defaults.get(shift, 0) if shift is not None else 0
    return SourceStructure(name, top, shift, words, bits, order, instances,
                           localparams=localparams, drives=drives, shift_default=shift_default)


def source_term(node, index: str, top: str, shift: str | None, where: str) -> tuple:
    """@brief An index or a condition's side in a wiring loop, as the source writes it.

    @details The loop index ``i`` is ``("loop", 0)``, ``i + k`` (either
    order) ``("loop", 1)``, ``i - k`` ``("loop", -1)``, the top index or the
    shift amount ``("param", name)``; parentheses and slang's wrappers are
    looked through.

    @param node The expression's syntax node.
    @param index The loop's genvar.
    @param top The module's top index parameter.
    @param shift The module's shift amount parameter, or None.
    @param where What holds the expression, for the message.
    @return The term.
    @invariant Any other expression is `Unsupported`, quoting it.
    """
    while isinstance(node, dict) and node.get("kind") in SOURCE_WRAPPERS:
        node = node[SOURCE_WRAPPERS[node["kind"]]]
    kind = node.get("kind") if isinstance(node, dict) else None
    name = lambda part: part.get("identifier") if isinstance(part, dict) and part.get("kind") == "IdentifierName" else None  # noqa: E731
    if kind == "IdentifierName" and node["identifier"] == index:
        return "loop", 0
    if kind == "IdentifierName" and node["identifier"] in (top, shift):
        return "param", node["identifier"]
    if shift is not None and kind == "AddExpression" and {name(node["left"]), name(node["right"])} == {index, shift}:
        return "loop", 1
    if shift is not None and kind == "SubtractExpression" and (name(node["left"]), name(node["right"])) == (index, shift):
        return "loop", -1
    if shift is None:
        raise Unsupported(f"{where}: {source_text(node)} is not the loop index {index} or {top}")
    raise Unsupported(f"{where}: {source_text(node)} is not the loop index {index}, {index} + {shift}, {index} - {shift}, "
                      f"{top} or {shift}")


def wiring_element(node, index: str, top: str, shift: str | None, where: str) -> tuple | None:
    """@brief An element of a word in a wiring loop, ``W[i]``, ``W[i + k]`` or ``W[i - k]``, or None for anything else.

    @details Parentheses and slang's wrappers are looked through; a name
    with one bit select is an element, its index read by `source_term`.  Any
    other node (a whole word, a constant, an operator) is no element: the
    caller decides what it is, a constant or an unsupported value.

    @param node The expression's syntax node.
    @param index The loop's genvar.
    @param top The module's top index parameter.
    @param shift The module's shift amount parameter, or None.
    @param where What holds the expression, for the message.
    @return (word, term of `source_term`), or None when the node is no element of a word.
    @invariant An element whose index is no term is `Unsupported` (`source_term`).
    """
    while isinstance(node, dict) and node.get("kind") in SOURCE_WRAPPERS:
        node = node[SOURCE_WRAPPERS[node["kind"]]]
    if not isinstance(node, dict) or node.get("kind") != "IdentifierSelectName":
        return None
    selectors = [selector for selector in node["selectors"] if isinstance(selector, dict)]
    selector = selectors[0].get("selector", {}) if len(selectors) == 1 else {}
    if selector.get("kind") != "BitSelect":
        return None
    return node["identifier"], source_term(selector["expr"], index, top, shift, where)


def source_wiring(module: dict) -> SourceWiring:
    """@brief Read a parametric module of the source that sets word elements in loops: a wiring array.

    @details One or two parameters: the top index (the name every word range
    uses) and the shift amount.  Every port is a word ``[n:0]``.  Every
    member is one loop ``for (genvar i = 0; i <= n; i++)`` whose block holds
    either one ``assign`` or one ``if`` whose condition is comparisons
    ``<`` / ``<=`` joined by ``&&`` and whose block holds one ``assign``; the
    assign sets an element of an output word to an element of an input word
    or to a bit constant, each index a term (`source_term`).  Nothing is
    elaborated.

    @param module The ``ModuleDeclaration`` node of slang's syntax tree; it has a parameter list.
    @return The `SourceWiring`.
    @invariant Every other construction is `Unsupported`, with the module and the construction's text.
    """
    header = module["header"]
    name = header["name"]
    header_params = source_header_parameters(header, name)
    parameters = [param for param, _ in header_params]
    defaults = dict(header_params)
    if len(parameters) not in (1, 2):
        raise Unsupported(f"{name}: a wiring array has a top index and at most a shift amount; this module has "
                          f"{len(parameters)} parameters")
    words, order, tops = {}, [], set()
    for port in header["ports"]["ports"]:
        if not isinstance(port, dict):
            continue
        head = port.get("header", {})
        if port.get("kind") != "ImplicitAnsiPort" or head.get("kind") != "VariablePortHeader" \
                or head.get("direction") not in ("input", "output") or head.get("dataType", {}).get("kind") != "LogicType":
            raise Unsupported(f"{name}: the port {source_text(port)} is not an input or output logic port")
        port_name = port["declarator"]["name"]
        dimensions = [d for d in head["dataType"].get("dimensions", []) if isinstance(d, dict)]
        selector = dimensions[0].get("specifier", {}).get("selector", {}) if len(dimensions) == 1 else {}
        high = source_index(selector["left"], f"{name}: the port {port_name}") if "left" in selector else None
        low = source_index(selector["right"], f"{name}: the port {port_name}") if "right" in selector else None
        if selector.get("kind") != "SimpleRangeSelect" or high is None or high[0] not in parameters or high[1] != 0 \
                or low != (None, 0):
            raise Unsupported(f"{name}: the port {port_name} is no word [n:0], n a parameter; every port of a wiring array is")
        words[port_name] = SourceWord(port_name, head["direction"], 0, 0)
        order.append(port_name)
        tops.add(high[0])
    if len(tops) != 1:
        raise Unsupported(f"{name}: the word ranges name {sorted(tops) or 'no parameter'}; a wiring array has one top index")
    top = next(iter(tops))
    shift = next((parameter for parameter in parameters if parameter != top), None)
    clauses = []
    for member in module["members"]:
        if not isinstance(member, dict):
            continue
        if member.get("kind") != "LoopGenerate":
            raise Unsupported(f"{name}: {member.get('kind')} ({source_text(member)[:60]}) is not read in a wiring array; "
                              "loops are")
        index, where = member.get("identifier"), f"{name}: the loop {source_text(member)[:60]}"
        stop, step = member.get("stopExpr", {}), member.get("iterationExpr", {})
        counted = step.get("kind") in ("PostincrementExpression", "PreincrementExpression") \
            and source_index(step["operand"], where) == (index, 0)
        if "genvar" not in member or source_index(member["initialExpr"], where) != (None, 0) \
                or stop.get("kind") != "LessThanEqualExpression" or source_index(stop["left"], where) != (index, 0) \
                or source_index(stop["right"], where) != (top, 0) or not counted:
            raise Unsupported(f"{where} is not for (genvar {index} = 0; {index} <= {top}; {index}++)")
        block = member["block"]
        inside = [item for item in block.get("members", []) if isinstance(item, dict)] \
            if block.get("kind") == "GenerateBlock" else [block]
        conditions = []
        if len(inside) == 1 and inside[0].get("kind") == "IfGenerate" and "elseClause" not in inside[0]:
            pending = [inside[0]["condition"]]
            while pending:
                node = pending.pop(0)
                while isinstance(node, dict) and node.get("kind") in SOURCE_WRAPPERS:
                    node = node[SOURCE_WRAPPERS[node["kind"]]]
                if node.get("kind") == "LogicalAndExpression":
                    pending[:0] = [node["left"], node["right"]]
                    continue
                relation = {"LessThanExpression": "<", "LessThanEqualExpression": "<="}.get(node.get("kind"))
                if relation is None:
                    raise Unsupported(f"{where}: the condition {source_text(node)} is no comparison < or <=")
                conditions.append((source_term(node["left"], index, top, shift, where), relation,
                                   source_term(node["right"], index, top, shift, where)))
            then = inside[0]["block"]
            inside = [item for item in then.get("members", []) if isinstance(item, dict)] \
                if then.get("kind") == "GenerateBlock" else [then]
        assignments = [a for a in inside[0].get("assignments", []) if isinstance(a, dict)] \
            if len(inside) == 1 and inside[0].get("kind") == "ContinuousAssign" else []
        if len(assignments) != 1 or assignments[0].get("kind") != "AssignmentExpression":
            raise Unsupported(f"{where} holds {source_text(inside)[:80]}; a wiring loop holds one assign, under one if or "
                              "not")
        left, right = assignments[0]["left"], assignments[0]["right"]
        target = wiring_element(left, index, top, shift, where)
        if target is None or target[0] not in words or words[target[0]].direction != "output":
            raise Unsupported(f"{where} sets {source_text(left)}, no element of an output word")
        value = wiring_element(right, index, top, shift, where)
        if value is not None and value[0] in words and words[value[0]].direction == "input":
            value_term = ("word",) + value
        elif value is None and source_text(right) in ("1'b0", "1'b1"):
            value_term = source_operand(right, where)
        else:
            raise Unsupported(f"{where} sets an element to {source_text(right)}, no element of an input word and no bit "
                              "constant")
        clauses.append(SourceClause(index, conditions, target, value_term))
    if not clauses:
        raise Unsupported(f"{name}: a wiring array has a loop; this module has none")
    return SourceWiring(name, top, shift, words, order, clauses,
                        shift_default=defaults.get(shift, 0) if shift is not None else 0)


def _unwrap_source_node(node):
    """@brief Peel parentheses and slang expression wrappers off a syntax node.

    @details Repeatedly replaces ``node`` by its inner child while its ``kind``
    is listed in `SOURCE_WRAPPERS` (parenthesized expressions and property/sequence
    wrappers), returning the underlying syntax node unchanged when no wrapper
    remains.

    @param node A slang syntax node.
    @return The unwrapped inner node.
    """
    while isinstance(node, dict) and node.get("kind") in SOURCE_WRAPPERS:
        node = node[SOURCE_WRAPPERS[node["kind"]]]
    return node


def _parse_mod_zero(node, index: str, candidates: list) -> tuple | None:
    """@brief Read ``(i % e) == 0`` or ``((i - k) % e) == 0`` from a guard conjunct, or None.

    @details Unwraps parentheses around ``node``, checks for an equality against
    literal ``0`` (either side) of a modulo expression whose divisor is a
    parameter in ``candidates``, and distinguishes plain ``i % e == 0`` from
    shifted ``(i - k) % e == 0`` where ``k`` is another parameter in
    ``candidates``.

    @param node A slang expression node.
    @param index The loop's genvar name.
    @param candidates Header parameters other than the top index.
    @return ``("div", None, modulus)``, ``("lower_div_mod", shift, modulus)``, or None when not a modulo-zero test.
    """
    node = _unwrap_source_node(node)
    if not isinstance(node, dict) or node.get("kind") != "EqualityExpression":
        return None
    left, right = _unwrap_source_node(node["left"]), _unwrap_source_node(node["right"])
    if isinstance(right, dict) and right.get("kind") == "IntegerLiteralExpression" and str(right.get("literal")) == "0":
        mod_node = left
    elif isinstance(left, dict) and left.get("kind") == "IntegerLiteralExpression" and str(left.get("literal")) == "0":
        mod_node = right
    else:
        return None
    if not isinstance(mod_node, dict) or mod_node.get("kind") != "ModExpression":
        return None
    dividend, divisor = _unwrap_source_node(mod_node["left"]), _unwrap_source_node(mod_node["right"])
    if not isinstance(divisor, dict) or divisor.get("kind") != "IdentifierName" or divisor["identifier"] not in candidates:
        return None
    modulus = divisor["identifier"]
    if isinstance(dividend, dict) and dividend.get("kind") == "IdentifierName" and dividend["identifier"] == index:
        return "div", None, modulus
    if isinstance(dividend, dict) and dividend.get("kind") == "SubtractExpression":
        sub_l, sub_r = _unwrap_source_node(dividend["left"]), _unwrap_source_node(dividend["right"])
        if isinstance(sub_l, dict) and sub_l.get("kind") == "IdentifierName" and sub_l["identifier"] == index \
                and isinstance(sub_r, dict) and sub_r.get("kind") == "IdentifierName" \
                and sub_r["identifier"] in candidates and sub_r["identifier"] != modulus:
            return "lower_div_mod", sub_r["identifier"], modulus
    return None


def source_guarded_array(module: dict) -> SourceGuardedArray:
    """@brief Read a parametric module whose loops instantiate bit cells or assign elements under index guards.

    @details The module has 1 to 3 parameters: the top index (the name every
    word range ``[n:0]`` uses), an optional shift amount, and an optional
    stride modulus (identified from ``% e == 0`` in the loop guards).  Every
    port is a word ``[n:0]``.  Every member is a loop
    ``for (genvar i = 0; i <= n; i++)`` with an optional ``if`` whose
    conjuncts are comparisons (``<``, ``<=``), divisibility
    (``(i % e) == 0``), or lower-in-class
    (``(k <= i) && (((i - k) % e) == 0)``), holding either one direct word
    element assign or one or more unparametrized instances of bit modules
    connected to word elements ``W[i]`` / ``W[i - k]`` / ``W[i + k]`` and bit
    constants.  Nothing is elaborated.

    @param module The ``ModuleDeclaration`` node of slang's syntax tree.
    @return The `SourceGuardedArray`.
    @invariant Every other construction is `Unsupported`, quoting it.
    """
    header = module["header"]
    name = header["name"]
    header_params = source_header_parameters(header, name)
    parameters = [param for param, _ in header_params]
    defaults = dict(header_params)
    if len(parameters) not in (1, 2, 3):
        raise Unsupported(f"{name}: a guarded array has 1 to 3 parameters (top, shift, modulus); this module has "
                          f"{len(parameters)}")
    words, order, tops = {}, [], set()
    for port in header["ports"]["ports"]:
        if not isinstance(port, dict):
            continue
        head = port.get("header", {})
        if port.get("kind") != "ImplicitAnsiPort" or head.get("kind") != "VariablePortHeader" \
                or head.get("direction") not in ("input", "output") or head.get("dataType", {}).get("kind") != "LogicType":
            raise Unsupported(f"{name}: the port {source_text(port)} is not an input or output logic port")
        port_name = port["declarator"]["name"]
        dimensions = [d for d in head["dataType"].get("dimensions", []) if isinstance(d, dict)]
        selector = dimensions[0].get("specifier", {}).get("selector", {}) if len(dimensions) == 1 else {}
        high = source_index(selector["left"], f"{name}: the port {port_name}") if "left" in selector else None
        low = source_index(selector["right"], f"{name}: the port {port_name}") if "right" in selector else None
        if selector.get("kind") != "SimpleRangeSelect" or high is None or high[0] not in parameters or high[1] != 0 \
                or low != (None, 0):
            raise Unsupported(f"{name}: the port {port_name} is no word [n:0], n a parameter; every port of a guarded array is")
        words[port_name] = SourceWord(port_name, head["direction"], 0, 0)
        order.append(port_name)
        tops.add(high[0])
    if len(tops) != 1:
        raise Unsupported(f"{name}: the word ranges name {sorted(tops) or 'no parameter'}; a guarded array has one top index")
    top = next(iter(tops))
    rest = [parameter for parameter in parameters if parameter != top]
    loops = []
    for member in module["members"]:
        if not isinstance(member, dict):
            continue
        if member.get("kind") != "LoopGenerate":
            raise Unsupported(f"{name}: {member.get('kind')} ({source_text(member)[:60]}) is not read in a guarded array; "
                              "loops are")
        index, where = member.get("identifier"), f"{name}: the loop {source_text(member)[:60]}"
        stop, step = member.get("stopExpr", {}), member.get("iterationExpr", {})
        counted = step.get("kind") in ("PostincrementExpression", "PreincrementExpression") \
            and source_index(step["operand"], where) == (index, 0)
        if "genvar" not in member or source_index(member["initialExpr"], where) != (None, 0) \
                or stop.get("kind") != "LessThanEqualExpression" or source_index(stop["left"], where) != (index, 0) \
                or source_index(stop["right"], where) != (top, 0) or not counted:
            raise Unsupported(f"{where} is not for (genvar {index} = 0; {index} <= {top}; {index}++)")
        block = member["block"]
        inside = [item for item in block.get("members", []) if isinstance(item, dict)] \
            if block.get("kind") == "GenerateBlock" else [block]
        raw_conds = []
        if len(inside) == 1 and inside[0].get("kind") == "IfGenerate" and "elseClause" not in inside[0]:
            pending = [inside[0]["condition"]]
            while pending:
                node = _unwrap_source_node(pending.pop(0))
                if isinstance(node, dict) and node.get("kind") == "LogicalAndExpression":
                    pending[:0] = [node["left"], node["right"]]
                    continue
                raw_conds.append(node)
            then = inside[0]["block"]
            inside = [item for item in then.get("members", []) if isinstance(item, dict)] \
                if then.get("kind") == "GenerateBlock" else [then]
        loops.append((index, where, raw_conds, inside))
    if not loops:
        raise Unsupported(f"{name}: a guarded array has at least one loop; this module has none")
    moduli_seen = set()
    for index, _where, raw_conds, _inside in loops:
        for node in raw_conds:
            parsed = _parse_mod_zero(node, index, rest)
            if parsed is not None:
                moduli_seen.add(parsed[2])
    if len(rest) == 0:
        shift, modulus, shift_default = None, None, 0
    elif len(rest) == 1:
        if moduli_seen:
            shift, modulus, shift_default = None, rest[0], 0
        else:
            shift, modulus, shift_default = rest[0], None, defaults[rest[0]]
    else:
        if len(moduli_seen) != 1:
            raise Unsupported(f"{name}: a three-parameter guarded array identifies one stride modulus by % == 0; found "
                              f"{sorted(moduli_seen)}")
        modulus = next(iter(moduli_seen))
        shift = next(p for p in rest if p != modulus)
        shift_default = defaults[shift]
    clauses = []
    has_call = False
    for index, where, raw_conds, inside in loops:
        conditions = []
        lower_divs = []
        for node in raw_conds:
            parsed = _parse_mod_zero(node, index, rest)
            if parsed is not None:
                kind, sh, mod = parsed
                if mod != modulus:
                    raise Unsupported(f"{where}: modulo parameter {mod} disagrees with stride modulus {modulus}")
                if kind == "div":
                    conditions.append(SourceGuardedCondition("div", modulus=mod))
                else:
                    if sh != shift:
                        raise Unsupported(f"{where}: shifted modulo uses {sh}, not shift {shift}")
                    lower_divs.append((sh, mod))
                continue
            relation = {"LessThanExpression": "<", "LessThanEqualExpression": "<="}.get(
                node.get("kind") if isinstance(node, dict) else None)
            if relation is None:
                raise Unsupported(f"{where}: the condition {source_text(node)} is no comparison < / <= or modulo-zero test")
            conditions.append(SourceGuardedCondition(relation,
                                                     source_term(node["left"], index, top, shift, where),
                                                     source_term(node["right"], index, top, shift, where)))
        for sh, mod in lower_divs:
            guard = SourceGuardedCondition("<=", ("param", sh), ("loop", 0))
            if guard not in conditions:
                raise Unsupported(f"{where}: (({index} - {sh}) % {mod}) == 0 requires {sh} <= {index} in the same guard")
            pos = conditions.index(guard)
            conditions[pos] = SourceGuardedCondition("lower_div", shift=sh, modulus=mod)
        if not inside:
            raise Unsupported(f"{where}: empty loop body")
        if len(inside) == 1 and inside[0].get("kind") == "ContinuousAssign":
            assignments = [a for a in inside[0].get("assignments", []) if isinstance(a, dict)]
            if len(assignments) != 1 or assignments[0].get("kind") != "AssignmentExpression":
                raise Unsupported(f"{where} holds {source_text(inside)[:80]}; a direct-assign clause holds one assign")
            left, right = assignments[0]["left"], assignments[0]["right"]
            target = wiring_element(left, index, top, shift, where)
            if target is None or target[0] not in words or words[target[0]].direction != "output":
                raise Unsupported(f"{where} sets {source_text(left)}, no element of an output word")
            value = wiring_element(right, index, top, shift, where)
            if value is not None and value[0] in words and words[value[0]].direction == "input":
                value_term = ("word",) + value
            elif value is None and source_text(right) in ("1'b0", "1'b1"):
                value_term = source_operand(right, where)
            else:
                raise Unsupported(f"{where} sets an element to {source_text(right)}, no element of an input word and no bit "
                                  "constant")
            clauses.append(SourceGuardedClause(index, conditions, target=target, value=value_term))
            continue
        calls = []
        for item in inside:
            if item.get("kind") != "HierarchyInstantiation" or "parameters" in item:
                raise Unsupported(f"{where} holds {source_text(item)[:80]}; a guarded clause holds bit-module instances or "
                                  "one assign")
            listed = [inst for inst in item.get("instances", []) if isinstance(inst, dict)]
            if len(listed) != 1:
                raise Unsupported(f"{where}: {source_text(item)[:80]} declares {len(listed)} instances; one per statement")
            pins = {}
            for connection in listed[0]["connections"]:
                if not isinstance(connection, dict):
                    continue
                cwhere = f"{where}: the connection {source_text(connection)}"
                if connection.get("kind") != "NamedPortConnection" or "expr" not in connection:
                    raise Unsupported(f"{cwhere} is not a named connection with an expression")
                element = wiring_element(connection["expr"], index, top, shift, cwhere)
                if element is not None:
                    if element[0] not in words:
                        raise Unsupported(f"{cwhere} names {element[0]}, no word port of {name}")
                    pins[connection["name"]] = ("word", element[0], element[1])
                elif source_text(connection["expr"]) in ("1'b0", "1'b1"):
                    pins[connection["name"]] = source_operand(connection["expr"], cwhere)
                else:
                    raise Unsupported(f"{cwhere} is no word element at {index} / {index} +/- {shift} and no bit constant")
            calls.append(SourceGuardedCall(item["type"], listed[0]["decl"]["name"], pins))
        has_call = True
        clauses.append(SourceGuardedClause(index, conditions, calls=calls))
    if not has_call:
        raise Unsupported(f"{name}: a guarded array has at least one cell-instantiating clause")
    return SourceGuardedArray(name, top, shift, modulus, words, order, clauses, shift_default=shift_default)


def source_arrays(tree: dict) -> dict:
    """@brief The parametric modules of a source file, each read as a module of words.

    @details A module with a parameter list that instantiates modules at top
    level is a structure of arrays (`source_structure`); one whose loops
    instantiate modules under ``if`` guards is a guarded array
    (`source_guarded_array`); one whose loops instantiate a module without
    guards is an array (`source_array`); one whose loops instantiate nothing
    is a wiring array (`source_wiring`).  A module without a parameter list
    is a module of bits, which the circuit reader recovers from Yosys's
    circuit.

    @param tree The document of `source_tree`.
    @return Dict module name -> `SourceArray`, `SourceStructure`, `SourceWiring` or `SourceGuardedArray`.
    """
    found = {}
    for unit in tree["syntaxTrees"]:
        for member in unit["root"]["members"]:
            if isinstance(member, dict) and member.get("kind") == "ModuleDeclaration" and "parameters" in member["header"]:
                kinds = {item.get("kind") for item in member["members"] if isinstance(item, dict)}
                all_kinds = source_text_kinds(member["members"])
                if "HierarchyInstantiation" in kinds:
                    read = source_structure(member)
                elif "HierarchyInstantiation" in all_kinds and "IfGenerate" in all_kinds:
                    read = source_guarded_array(member)
                elif "HierarchyInstantiation" in all_kinds:
                    read = source_array(member)
                else:
                    read = source_wiring(member)
                found[read.module] = read
    return found


def source_text_kinds(node) -> set:
    """@brief Every node kind in a part of slang's syntax tree.

    @details Walks objects and lists to any depth; a token (a string) has no
    kind.  `source_arrays` asks whether a module's loops instantiate a
    module anywhere inside them: an array of cells does, a wiring array does
    not.

    @param node A node, a list or a token.
    @return The set of ``kind`` values below it.
    """
    if isinstance(node, list):
        return set().union(*(source_text_kinds(item) for item in node)) if node else set()
    if not isinstance(node, dict):
        return set()
    found = {node["kind"]} if "kind" in node else set()
    for key, value in node.items():
        if key != "kind":
            found |= source_text_kinds(value)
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
    in a fact, be the element 0 of a word or be a bit every cell reads (its
    pins then name the bit's variable).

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
    shared = {entry[1] for entry in array.pins.values() if entry[0] == "bit"}
    loose = [bit for bit in array.bits if bit not in absorbed and bit not in shared and variables[bit] not in stated]
    if loose:
        raise Unsupported(f"{array.module}: the one-bit ports {', '.join(loose)} are no element of a word and no bit "
                          "the cells read")
    bits = [(position[bit], variables[bit], direction) for bit, direction in array.bits.items() if bit not in absorbed]
    words = sorted((word for word in words if not word.long), key=lambda word: word.order) \
        + sorted((word for word in words if word.long), key=lambda word: word.order)
    pins = {pin: ("bit", variables[entry[1]]) if entry[0] == "bit" else entry for pin, entry in array.pins.items()}
    return ArrayNet(array.callee, words, pins, witness, facts, bits)


def array_instance(array: SourceArray, module: CircuitModule, modules: dict) -> int:
    """@brief Check that an elaborated circuit module is the array its source states, and give its top index.

    @details Yosys builds the module at one width.  Its cells must all be
    the array's cell; with k cells the top index is k - 1, and every word
    port must have the elements its range gives at that index.  Each cell
    is placed by a pin that meets a word element the ports show; then every
    pin of every cell must meet the element the loop names (the word at the
    cell's index or at the next one) or its constant, the elements of an
    inner word being the nets the cells share, each one net; a pin the
    source gives a one-bit input meets that input's net in every cell.  The
    assigns must hold on the same nets.  One cell is checked like any other
    number.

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
            elif entry[0] == "bit":
                assert bit == ports[entry[1]].bit, f"{where}: pin {pin} of {cell.name} is not the input {entry[1]}"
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


def port_roles(item) -> dict:
    """@brief What each port of a recovered module of words is in its statement.

    @details A word port is ``("word", variable, "whole")``; the output part
    ``[n+1:1]`` of a word whose element 0 is an input bit is
    ``("word", variable, "rest")`` and that input bit ``("word", variable,
    "zero")``, both under the word's variable; any other one-bit port is
    ``("bit", variable)``.  An array reads this from its source and its
    statement; a structure of arrays has it in its statement
    (`structure_statement`).

    @param item A `Recovered` module of kind ``array``, ``wiring``, ``guarded_array`` or ``array_structure``.
    @return Dict port -> role.
    @invariant The module is a module of words (asserted).
    """
    if item.kind == "array_structure":
        return dict(item.array.roles)
    if item.kind in ("wiring", "guarded_array"):
        return {word.port: ("word", word.name, "whole") for word in item.array.words}
    assert item.kind == "array", f"{item.module.name} is no module of words"
    source, variable_of = item.source, {word.port: word.name for word in item.array.words}
    zero = {drive[1]: inner for inner, drive in source.drives.items() if drive[0] == "bit" and inner in variable_of
            and inner in source.slices.values()}
    roles = {}
    for port in source.order:
        if port in source.slices:
            roles[port] = ("word", variable_of[source.slices[port]], "rest")
        elif port in source.words:
            roles[port] = ("word", variable_of[port], "whole")
        elif port in zero:
            roles[port] = ("word", variable_of[zero[port]], "zero")
        else:
            roles[port] = ("bit", item.variables[port])
    return roles


def structure_statement(structure: SourceStructure, variables: dict, top: str, shift: str | None,
                        by_name: dict) -> StructureNet:
    """@brief What a structure of arrays of the source states in GL's terms.

    @details Every instance meets its callee's ports (`port_roles` of the
    callee, recovered before it): a whole word or the output part of a
    split word meets a word (or slice ``W[n+1:1]`` of an inner word, or
    ``W[n:0]`` of a long word into a read-only input) of the caller; a
    callee's bit meets a one-bit input of the caller; the input bit of a
    split callee word meets a constant or a one-bit input of the caller
    (absorbed when the caller's word is an output port ``[n+1:1]``, or a
    fact ``(in2[i0,v,W])`` matching ``assign W[0] = v`` when ``W`` is an
    inner word).  ``localparam int`` declarations are resolved by affine
    arithmetic in the caller's shift: ``x + 1`` introduces a successor
    witness ``(in2[n,m,s])``; a constant matching a callee's exported
    computed integer binds that callee slot as a witness ``(in[d,N])``;
    a doubling ``x + x`` or ``1 + 1`` becomes a witness with
    ``(in3[x,x,e,+])`` when a callee's computed integer passes through, or
    exports as this module's computed integer otherwise.

    @param structure The structure as read from the source.
    @param variables The variable of each port (`variable_names` of the module).
    @param top The variable of the top index.
    @param shift The variable of the shift amount, or None.
    @param by_name The recovered modules by name; every callee is among them.
    @return The `StructureNet`.
    @invariant A callee that is no module of words, a pin or slice of the wrong kind, a mismatched parameter,
        an unused constant localparam, or an inner word not driven by one instance are `Unsupported`.
    """
    name = structure.module
    position = {port: k for k, port in enumerate(structure.order)}
    used = set(variables.values()) | set(STRUCTURE) | {MULTIPLICATION} | set(BIT_CONSTANTS) | {top} \
        | ({shift} if shift else set())

    def fresh_name(preferred: list) -> str:
        chosen = next(candidate for candidate in preferred + [f"q{k}" for k in range(1, 1000)]
                      if VARIABLE.match(candidate) and not RESERVED_VARIABLE.match(candidate) and candidate not in used)
        used.add(chosen)
        return chosen

    inner = {}
    for word, declared in structure.words.items():
        if declared.direction == "inner":
            inner[word] = fresh_name([word] + list("EFGHXYZW"))
    caller_parameter = {structure.parameter: top}
    affine = {}
    top_offset = {structure.parameter: 0}
    if structure.shift is not None:
        caller_parameter[structure.shift] = shift
        affine[structure.shift] = (1, 0)
    lp_vars = {}
    for lp in structure.localparams:
        lp_var = fresh_name([lp.name] + list("mdefgtpq"))
        lp_vars[lp.name] = lp_var
        caller_parameter[lp.name] = lp_var
        if lp.kind == "const":
            affine[lp.name] = (0, lp.value)
        elif lp.kind == "double":
            if lp.operand == ("const", BIT_CONSTANTS[1]):
                affine[lp.name] = (0, 2)
            else:
                if lp.operand[1] not in affine:
                    raise Unsupported(f"{name}: localparam {lp.name} doubles {lp.operand[1]}, whose affine value is unknown")
                scale, const = affine[lp.operand[1]]
                affine[lp.name] = (2 * scale, 2 * const)
        elif lp.kind == "succ":
            if lp.operand[1] not in top_offset:
                raise Unsupported(f"{name}: localparam {lp.name} takes successor of {lp.operand[1]}, not {structure.parameter}")
            top_offset[lp.name] = top_offset[lp.operand[1]] + 1
    # Evaluate every callee's computed integer in caller's affine basis and match against const localparams.
    const_lps = [lp for lp in structure.localparams if lp.kind == "const"]
    double_lps = [lp for lp in structure.localparams if lp.kind == "double"]
    captured_const_lps = set()
    inst_computed_binding = {}
    unbound_computed = []
    for idx, instance in enumerate(structure.instances):
        callee = by_name.get(instance.callee)
        if callee is None or callee.kind not in WORD_KINDS:
            raise Unsupported(f"{name}: the instance {instance.name} of {instance.callee} is no module of words; a "
                              "structure of arrays instantiates arrays")
        if callee.computed is None:
            continue
        c_scale, c_const = callee.array.computed_affine
        if callee.source.shift is None:
            inst_aff = (0, c_const)
        else:
            sh_arg = instance.parameters.get(callee.source.shift)
            if isinstance(sh_arg, int):
                inst_aff = (0, c_scale * sh_arg + c_const)
            elif sh_arg in affine:
                s_sc, s_co = affine[sh_arg]
                inst_aff = (c_scale * s_sc, c_scale * s_co + c_const)
            else:
                raise Unsupported(f"{name}: instance {instance.name} passes {sh_arg!r} as {callee.source.shift}, "
                                  "whose affine value is unknown")
        matched_lp = next((lp for lp in const_lps if lp.name not in captured_const_lps and affine[lp.name] == inst_aff), None)
        if matched_lp is not None:
            captured_const_lps.add(matched_lp.name)
            inst_computed_binding[idx] = lp_vars[matched_lp.name]
        else:
            unbound_computed.append((idx, callee.computed, inst_aff))
    unused_const = [lp.name for lp in const_lps if lp.name not in captured_const_lps]
    if unused_const:
        raise Unsupported(f"{name}: localparam constant(s) {', '.join(unused_const)} match no callee's computed integer")
    if len(unbound_computed) > 1:
        raise Unsupported(f"{name}: {len(unbound_computed)} instances have unbound computed integers")
    exported_computed = None
    computed_affine = None
    exported_double_lp = None
    if unbound_computed:
        idx, callee_comp_var, inst_aff = unbound_computed[0]
        exported_computed = fresh_name([callee_comp_var] + list("etd"))
        computed_affine = inst_aff
        inst_computed_binding[idx] = exported_computed
    elif double_lps:
        exported_double_lp = double_lps[-1].name
        exported_computed = lp_vars[exported_double_lp]
        computed_affine = affine[exported_double_lp]
    param_witnesses, arithmetic_facts = [], []
    for lp in structure.localparams:
        var = lp_vars[lp.name]
        if lp.kind == "succ":
            param_witnesses.append((var, f"({FUNCTION_VALUE}[{caller_parameter[lp.operand[1]]},{var},{STRUCTURE[1]}])"))
        elif lp.kind == "const":
            param_witnesses.append((var, f"({MEMBERSHIP}[{var},{STRUCTURE[0]}])"))
        elif lp.kind == "double":
            op_var = BIT_CONSTANTS[1] if lp.operand == ("const", BIT_CONSTANTS[1]) else caller_parameter[lp.operand[1]]
            arithmetic_facts.append(f"({ARITHMETIC}[{op_var},{op_var},{var},{STRUCTURE[2]}])")
            if lp.name != exported_double_lp:
                param_witnesses.append((var, f"({MEMBERSHIP}[{var},{STRUCTURE[0]}])"))
    applications, facts, absorbed, roles, long_words, inside = [], [], {}, {}, set(), set()
    checked_inner_drives = set()
    uses_multiply = False
    for idx, instance in enumerate(structure.instances):
        callee = by_name[instance.callee]
        if getattr(callee.array, "uses_multiply", False):
            uses_multiply = True
        callee_roles = port_roles(callee)
        if set(instance.pins) != set(callee_roles):
            raise Unsupported(f"{name}: the instance {instance.name} connects {sorted(instance.pins)}, not the ports "
                              f"{sorted(callee_roles)} of {instance.callee}")
        mapping, drives, reads = {}, [], []
        callee_parameters = {callee.source.parameter: callee.top}
        if callee.source.shift is not None:
            callee_parameters[callee.source.shift] = callee.shift
        if getattr(callee.source, "modulus", None) is not None:
            callee_parameters[callee.source.modulus] = callee.modulus
        if set(instance.parameters) != set(callee_parameters):
            raise Unsupported(f"{name}: the instance {instance.name} passes the parameters {sorted(instance.parameters)} "
                              f"on, not {sorted(callee_parameters)} of {instance.callee}")
        for parameter, given in instance.parameters.items():
            if isinstance(given, int):
                mapping[callee_parameters[parameter]] = BIT_CONSTANTS[given]
            elif given in caller_parameter:
                mapping[callee_parameters[parameter]] = caller_parameter[given]
            else:
                raise Unsupported(f"{name}: the instance {instance.name} passes {given} on as {parameter}")
        if idx in inst_computed_binding:
            mapping[callee.computed] = inst_computed_binding[idx]
        inst_top_var = mapping[callee.top]
        rest = {role[1]: instance.pins[pin] for pin, role in callee_roles.items() if role[0] == "word" and role[2] != "zero"}
        zeros = {role[1] for role in callee_roles.values() if role[0] == "word" and role[2] == "zero"}
        for pin, role in callee_roles.items():
            pin_value = instance.pins[pin]
            where = f"{name}: the connection .{pin} of {instance.name}"
            if role[0] == "bit":
                if pin_value[0] != "name" or structure.bits.get(pin_value[1]) != "input":
                    raise Unsupported(f"{where} meets the bit {role[1]} of {instance.callee}, not a one-bit input")
                mapping[role[1]] = variables[pin_value[1]]
                roles.setdefault(pin_value[1], ("bit", variables[pin_value[1]]))
                continue
            if role[2] == "zero":
                word = rest[role[1]][1]
                declared_target = structure.words[word]
                if declared_target.direction == "inner":
                    expected_drive = structure.drives.get(word)
                    actual_drive = ("bit", pin_value[1]) if pin_value[0] == "name" and structure.bits.get(pin_value[1]) == "input" \
                        else pin_value if pin_value[0] == "const" else None
                    if actual_drive is None or expected_drive != actual_drive:
                        raise Unsupported(f"{where} does not match element 0 assign of inner word {word}")
                    checked_inner_drives.add(word)
                    if pin_value[0] == "const":
                        facts.append((("zero",), pin_value[1], word))
                    else:
                        facts.append((("zero",), variables[pin_value[1]], word))
                        roles.setdefault(pin_value[1], ("bit", variables[pin_value[1]]))
                elif pin_value[0] == "const":
                    facts.append((("zero",), pin_value[1], word))
                elif pin_value[0] == "name" and structure.bits.get(pin_value[1]) == "input":
                    absorbed[pin_value[1]] = word
                else:
                    raise Unsupported(f"{where} meets element 0 of a split word, not a constant or a one-bit input")
                continue
            callee_word = next(w for w in callee.array.words if w.name == role[1])
            if pin_value[0] == "slice":
                word, slice_high, slice_low = pin_value[1], pin_value[2], pin_value[3]
                declared = structure.words[word]
                if role[2] == "rest":
                    if declared.direction != "inner" or declared.high != 1 or declared.low != 0 \
                            or slice_high != (structure.parameter, 1) or slice_low != (None, 1):
                        raise Unsupported(f"{where} passes slice {word}[{slice_high}:{slice_low}] to split output {role[1]}")
                elif role[2] == "whole" and callee_word.direction == "input":
                    if declared.low != 0 or declared.high != 1 \
                            or slice_high != (structure.parameter, 0) or slice_low != (None, 0):
                        raise Unsupported(f"{where} passes unsupported slice {word} to input word {role[1]}")
                else:
                    raise Unsupported(f"{where} passes a slice to {role[1]} of {instance.callee}")
            elif pin_value[0] == "name" and pin_value[1] in structure.words:
                word = pin_value[1]
                declared = structure.words[word]
            else:
                raise Unsupported(f"{where} meets the word {role[1]} of {instance.callee}, not a word of {name}")
            variable = inner.get(word) or variables[word]
            mapping[role[1]] = variable
            if role[2] == "rest" or declared.high == 1:
                long_words.add(word)
            if role[2] == "rest" and role[1] not in zeros:
                inside.add(word)
            if declared.direction == "inner":
                target_list = drives if callee_word.direction == "output" else reads
                if word not in target_list:
                    target_list.append(word)
            else:
                roles.setdefault(word, ("word", variable, "rest" if declared.low == 1 else "whole"))
        applications.append(StructureApplication(instance.callee, mapping, drives, reads, inst_top_var))
    unchecked_drives = set(structure.drives) - checked_inner_drives
    if unchecked_drives:
        raise Unsupported(f"{name}: inner word element-0 assigns {sorted(unchecked_drives)} match no split callee instance")
    for bit, word in absorbed.items():
        roles[bit] = ("word", variables[word], "zero")
    for word, declared in structure.words.items():
        if declared.low == 1 and word not in absorbed.values() and not any(fact[2] == word for fact in facts) \
                and word not in inside:
            raise Unsupported(f"{name}: the output word {word} from index 1 has no element 0: no instance gives it a "
                              "constant or an input bit, and no instance states it")
    for word in inner:
        driving = [application for application in applications if word in application.drives]
        if len(driving) != 1:
            raise Unsupported(f"{name}: the inner word {word} is driven by {len(driving)} instances; a witness by one")
    loose = [bit for bit in structure.bits if bit not in absorbed and bit not in roles]
    if loose:
        raise Unsupported(f"{name}: the one-bit ports {', '.join(loose)} meet no instance")
    words = [ArrayWord(word, variables[word], word in long_words, position[word], declared.direction)
             for word, declared in structure.words.items() if declared.direction != "inner"]
    words += [ArrayWord(word, inner[word], word in long_words, len(structure.order) + k, "inner")
              for k, word in enumerate(inner)]
    bits = [(position[bit], variables[bit], direction) for bit, direction in structure.bits.items() if bit not in absorbed]
    return StructureNet(words, bits, applications, facts, roles,
                        param_witnesses=param_witnesses, arithmetic_facts=arithmetic_facts,
                        computed=exported_computed, computed_affine=computed_affine,
                        uses_multiply=uses_multiply)


def structure_instance(structure: SourceStructure, module: CircuitModule, modules: dict) -> int:
    """@brief Check that an elaborated circuit module is the structure of arrays its source states, and give its top index.

    @details Yosys builds the module at one width (and shift amount when it
    has one).  Its cells must be the source's instances, module for module;
    each instance is placed on a cell of its module whose ``$paramod``
    parameter values agree with the caller's parameters and evaluated
    ``localparam`` expressions, and whose every pin meets what the source
    connects: port bits, inner word bits, word slices (``U[n+1:1]``,
    ``H[n:0]``) or constants, agreeing with any ``assign W[0] = ...``.
    Cell names decide nothing.

    @param structure The structure as read from the source.
    @param module The module in Yosys's circuit.
    @param modules All modules of that circuit.
    @return The top index of the circuit; the cell count (top index plus one) is appended to ``structure.checked``.
    @invariant The circuit agrees with the source in every point (asserted: the two are readings of one file).
    """
    where = f"{module.name}: Yosys's circuit is not the structure its source states"
    ports = {port.name: port for port in module.ports}
    assert list(ports) == structure.order, f"{where}: its ports are {list(ports)}, the source's {structure.order}"
    assert sorted(cell.type for cell in module.cells) == sorted(instance.callee for instance in structure.instances), \
        f"{where}: its cells are {sorted(cell.type for cell in module.cells)}"
    tops = {len(ports[word].bits or [ports[word].bit]) - declared.high + declared.low - 1
            for word, declared in structure.words.items() if declared.direction != "inner"}
    assert len(tops) == 1, f"{where}: its word ports give the top indices {sorted(tops)}"
    top = next(iter(tops))
    param_vals = {structure.parameter: top}
    if structure.shift is not None:
        assert structure.shift in module.parameters, f"{where}: it has no value of {structure.shift}"
        param_vals[structure.shift] = module.parameters[structure.shift]
    for lp in structure.localparams:
        if lp.kind == "const":
            param_vals[lp.name] = lp.value
        elif lp.kind == "succ":
            param_vals[lp.name] = param_vals[lp.operand[1]] + 1
        else:
            val = 1 if lp.operand == ("const", BIT_CONSTANTS[1]) else param_vals[lp.operand[1]]
            param_vals[lp.name] = val + val
    nets = {name: list(port.bits) if port.bits else [port.bit] for name, port in ports.items()}
    for word, declared in structure.words.items():
        if declared.direction == "inner":
            nets[word] = [None] * (top + declared.high + 1)
    for word, drive in structure.drives.items():
        nets[word][0] = ports[drive[1]].bit if drive[0] == "bit" else str(BIT_CONSTANTS.index(drive[1]))

    def match_slice(target_bits, start, bits):
        if start < 0 or start + len(bits) > len(target_bits):
            return None
        updated = list(target_bits)
        for offset, bit in enumerate(bits):
            existing = updated[start + offset]
            if existing is None:
                updated[start + offset] = bit
            elif existing != bit:
                return None
        return updated

    free = list(module.cells)
    for instance in structure.instances:
        expected_params = {p: (v if isinstance(v, int) else param_vals[v]) for p, v in instance.parameters.items()}
        placed = None
        for cell in free:
            if cell.type != instance.callee:
                continue
            if cell.callee_parameters and any(
                    cell.callee_parameters.get(p) != expected_v
                    for p, expected_v in expected_params.items()):
                continue
            trial = {k: list(v) for k, v in nets.items()}
            fits = True
            for pin, value in instance.pins.items():
                bits = list(cell.connections.get(pin, []))
                if value[0] == "const":
                    fits = fits and bits == [str(BIT_CONSTANTS.index(value[1]))]
                elif value[0] == "name":
                    updated = match_slice(trial[value[1]], 0, bits) if len(bits) == len(trial[value[1]]) else None
                    if updated is None:
                        fits = False
                    else:
                        trial[value[1]] = updated
                else:
                    _, word, high_idx, low_idx = value
                    hi = (param_vals[high_idx[0]] if high_idx[0] else 0) + high_idx[1]
                    lo = (param_vals[low_idx[0]] if low_idx[0] else 0) + low_idx[1]
                    updated = match_slice(trial[word], lo, bits) if len(bits) == hi - lo + 1 else None
                    if updated is None:
                        fits = False
                    else:
                        trial[word] = updated
                if not fits:
                    break
            if fits:
                placed, nets = cell, trial
                break
        assert placed is not None, f"{where}: no cell of {instance.callee} meets the instance {instance.name}"
        free.remove(placed)
    inner_bits = []
    for word, declared in structure.words.items():
        if declared.direction != "inner":
            continue
        assert all(bit is not None for bit in nets[word]), f"{where}: inner word {word} has an unconnected bit"
        start = 1 if word in structure.drives else 0
        inner_bits.extend(nets[word][start:])
    assert all(isinstance(bit, int) for bit in inner_bits) and len(inner_bits) == len(set(inner_bits)), \
        f"{where}: an inner word's bits"
    structure.checked.append(top + 1)
    if structure.shift is not None:
        structure.shifts.append(module.parameters[structure.shift])
    return top


def check_circuit(source: dict, modules: dict) -> None:
    """@brief Check every module of an elaborated circuit that the source reads as a module of words against its reading.

    @details Each module of the circuit that the source reads (including all
    ``$paramod`` elaborations of one source module) is checked by the check
    of its kind: an array of cells by `array_instance`, a structure of arrays
    by `structure_instance`, a wiring array by `wiring_instance`, a guarded
    array by `guarded_array_instance`; each records the cell count (and shift
    amount / stride modulus) it was found at.  A module of the source that
    the circuit does not hold (one the top does not reach) is not checked.

    @param source The source's modules of words (`source_arrays`).
    @param modules The circuit.
    @invariant Each agrees with its source (`array_instance`, `structure_instance`, `wiring_instance`,
        `guarded_array_instance`; asserted).
    """
    for name, read in source.items():
        if name not in modules:
            continue
        for variant in modules[name].all_elaborations():
            if isinstance(read, SourceStructure):
                structure_instance(read, variant, modules)
            elif isinstance(read, SourceWiring):
                wiring_instance(read, variant, modules)
            elif isinstance(read, SourceGuardedArray):
                guarded_array_instance(read, variant, modules)
            else:
                array_instance(read, variant, modules)


def wiring_statement(wiring: SourceWiring, variables: dict, top: str, shift: str | None) -> WiringNet:
    """@brief What a wiring array of the source states in GL's terms: its words and its clauses as MPL.

    @details Every port is a word over 0..n under its port's variable, in
    port order; each loop becomes one clause (`wiring_clause_text`), the
    source's top index and shift amount read as the module's variables.

    @param wiring The wiring as read from the source.
    @param variables The variable of each port (`variable_names` of the module).
    @param top The variable of the top index.
    @param shift The variable of the shift amount, or None.
    @return The `WiringNet`.
    @invariant A word no clause meets is `Unsupported`.
    """
    met = {clause.target[0] for clause in wiring.clauses} | {clause.value[1] for clause in wiring.clauses
                                                             if clause.value[0] == "word"}
    loose = [word for word in wiring.order if word not in met]
    if loose:
        raise Unsupported(f"{wiring.module}: the words {', '.join(loose)} meet no clause")
    words = [ArrayWord(word, variables[word], False, k, wiring.words[word].direction) for k, word in enumerate(wiring.order)]
    variable_of = {word.port: word.name for word in words}
    parameter_of = {wiring.parameter: top}
    if wiring.shift is not None:
        parameter_of[wiring.shift] = shift
    clauses = [wiring_clause_text(clause, variable_of, parameter_of, shift) for clause in wiring.clauses]
    return WiringNet(words, clauses)


def wiring_clause_text(clause: SourceClause, variable_of: dict, parameter_of: dict, shift: str | None) -> str:
    """@brief One loop of a wiring array as the MPL clause it states.

    @details The loop index is a bound variable; every other index the loop
    names, ``i + k`` or ``i - k``, is a variable defined by a step,
    ``(in3[i,k,j,+])`` or ``(in3[j,k,i,+])`` (j - k exists exactly when
    k <= j, so that condition is the step's own and no premise); a read
    ``V[x]`` is the premise ``(in2[x,a,V])`` at the index the source reads
    at; every other condition is a premise ``(strictOrder[N,+,a,b])``
    (a < b) or ``(preorder[N,+,a,b])`` (a <= b); the assign is the conclusion
    ``(in2[t,v,W])``, v the value read or the constant.  A read at the loop
    index stands first, a read at another index after the step that
    defines it; then the steps, the conditions, the conclusion, each
    variable bound where it first stands.  Ladder 2's ``shiftLeft.mpl`` and
    ``shiftRight.mpl`` (reads at the loop index) read so character for
    character; a loop that reads elsewhere, ``S[i + k] = A[i + k]``, is
    another statement.

    @param clause The loop as read from the source.
    @param variable_of Dict word -> its variable.
    @param parameter_of Dict source parameter -> its variable (the top index, the shift amount).
    @param shift The shift amount variable, or None.
    @return The clause expression.
    """
    used = set(variable_of.values()) | set(STRUCTURE) | set(BIT_CONSTANTS) | set(parameter_of.values())

    def fresh(preferred):
        name = next(candidate for candidate in list(preferred) + [f"q{k}" for k in range(1, 10000)]
                    if candidate not in used and VARIABLE.match(candidate) and not RESERVED_VARIABLE.match(candidate))
        used.add(name)
        return name

    loop = fresh([clause.index] + list("ijlpqrt"))
    terms = [term for condition in clause.conditions for term in (condition[0], condition[2])] + [clause.target[1]]
    if clause.value[0] == "word":
        terms.append(clause.value[2])
    steps = [m for kind, m in dict.fromkeys(term for term in terms if term[0] == "loop" and term[1] != 0)]
    premises, bound = [], set()

    def premise(text, names):
        new = [name for name in names if name not in bound]
        bound.update(new)
        premises.append((new, text))

    value = fresh("abcdefgh") if clause.value[0] == "word" else None
    variable = {("loop", 0): loop}

    def read():
        premise(f"({FUNCTION_VALUE}[{variable[clause.value[2]]},{value},{variable_of[clause.value[1]]}])",
                [variable[clause.value[2]], value])

    if value is not None and clause.value[2] == ("loop", 0):
        read()
    for m in steps:
        variable[("loop", m)] = fresh("jilpqrt")
        if m == 1:
            premise(f"({ARITHMETIC}[{loop},{shift},{variable[('loop', 1)]},{STRUCTURE[2]}])", [loop, variable[("loop", 1)]])
        else:
            premise(f"({ARITHMETIC}[{variable[('loop', -1)]},{shift},{loop},{STRUCTURE[2]}])",
                    [variable[("loop", -1)], loop])
    if value is not None and clause.value[2] != ("loop", 0):
        read()
    side = lambda term: variable[term] if term[0] == "loop" else parameter_of[term[1]]  # noqa: E731
    existence = (("param", next((p for p, v in parameter_of.items() if v == shift), None)), "<=", ("loop", 0))
    for condition in clause.conditions:
        if -1 in steps and condition == existence:
            continue
        mpl = STRICT_ORDER if condition[1] == "<" else PREORDER
        premise(f"({mpl}[{STRUCTURE[0]},{STRUCTURE[2]},{side(condition[0])},{side(condition[2])}])",
                [side(condition[0]), side(condition[2])])
    written = value if value is not None else clause.value[1]
    text = f"({FUNCTION_VALUE}[{side(clause.target[1])},{written},{variable_of[clause.target[0]]}])"
    for names, premise_text in reversed(premises):
        text = f"(>[{','.join(name for name in names if name in variable.values() or name == value)}]{premise_text}{text})"
    return text


def wiring_body(net: WiringNet, top: str) -> str:
    """@brief A wiring array as the MPL expression GL compiles: the word typings and the clauses.

    @details One typing ``(sequence[N,+,i0,n,W])`` per word in port order,
    then the clauses in source order, joined by `conjunction`: the shape of
    ladder 2's ``shiftLeft.mpl``.

    @param net The statement (`wiring_statement`).
    @param top The top index variable.
    @return ``(&(sequence[N,+,i0,n,W]) ... C1 C2 ...)``, the words in port order.
    """
    typings = [f"({WORD_TYPING}[{STRUCTURE[0]},{STRUCTURE[2]},{BIT_CONSTANTS[0]},{top},{word.name}])" for word in net.words]
    return conjunction(typings + list(net.clauses))


def wiring_instance(wiring: SourceWiring, module: CircuitModule, modules: dict) -> int:
    """@brief Check that an elaborated circuit module is the wiring its source states, and give its top index.

    @details Yosys builds the module at a top index and a shift amount (the
    module's parameter values) as wires and constants alone: no cell.  Each
    loop is run at that width and shift amount, its element read and set at
    the indices the source names.  A source whose loops set an element
    twice, or set or read one outside its word, at these values is a
    malformed circuit (`Unsupported`).  Then every element a loop sets must
    be the net of the element the loop reads or the constant, every element
    no loop sets an undriven net of its own, and the input words' bits nets
    of their own.

    @param wiring The wiring as read from the source.
    @param module The module in Yosys's circuit.
    @param modules All modules of that circuit.
    @return The top index; the cell count (top index plus one) and the shift amount are appended to ``wiring.checked``
        and ``wiring.shifts``.
    @invariant A source that drives an element twice or reaches outside a word is `Unsupported`; otherwise the circuit
        agrees with the source in every point (asserted: the two are readings of one file).
    """
    where = f"{module.name}: Yosys's circuit is not the wiring its source states"
    assert not module.cells, f"{where}: it has cells {[cell.name for cell in module.cells]}"
    ports = {port.name: port for port in module.ports}
    assert list(ports) == wiring.order, f"{where}: its ports are {list(ports)}, the source's {wiring.order}"
    bits = {name: list(port.bits) if port.bits else [port.bit] for name, port in ports.items()}
    tops = {len(found) - 1 for found in bits.values()}
    assert len(tops) == 1, f"{where}: its words have the top indices {sorted(tops)}"
    top = next(iter(tops))
    shift = 0
    if wiring.shift is not None:
        assert wiring.shift in module.parameters, f"{where}: it has no value of {wiring.shift}"
        shift = module.parameters[wiring.shift]
    at = f"{wiring.parameter} = {top}" + (f", {wiring.shift} = {shift}" if wiring.shift is not None else "")
    expected = {}
    for clause in wiring.clauses:
        for loop in range(top + 1):
            value_of = lambda term: loop + term[1] * shift if term[0] == "loop" else (top if term[1] == wiring.parameter else shift)  # noqa: E731
            if not all((value_of(a) < value_of(b)) if relation == "<" else (value_of(a) <= value_of(b))
                       for a, relation, b in clause.conditions):
                continue
            element = value_of(clause.target[1])
            if not 0 <= element <= top:
                raise Unsupported(f"{module.name}: a loop sets {clause.target[0]}[{element}] at {at}, outside the word")
            if clause.value[0] == "const":
                value = str(BIT_CONSTANTS.index(clause.value[1]))
            else:
                index = value_of(clause.value[2])
                if not 0 <= index <= top:
                    raise Unsupported(f"{module.name}: a loop reads {clause.value[1]}[{index}] at {at}, outside the word")
                value = bits[clause.value[1]][index]
            if (clause.target[0], element) in expected:
                raise Unsupported(f"{module.name}: two loops set {clause.target[0]}[{element}] at {at}; an element has one "
                                  "driver")
            expected[(clause.target[0], element)] = value
    inputs = [bit for word, declared in wiring.words.items() if declared.direction == "input" for bit in bits[word]]
    assert all(isinstance(bit, int) for bit in inputs) and len(inputs) == len(set(inputs)), \
        f"{where}: an input word's bit is a constant or another input's net"
    every = [bit for found in bits.values() for bit in found]
    for word, declared in wiring.words.items():
        if declared.direction != "output":
            continue
        for element, bit in enumerate(bits[word]):
            if (word, element) not in expected:
                assert isinstance(bit, int) and every.count(bit) == 1, \
                    f"{where}: no loop sets {word}[{element}] at {at}, yet it is {bit!r}, not an undriven net of its own"
                continue
            assert expected[(word, element)] == bit, \
                f"{where}: {word}[{element}] is {bit!r}, the loops say {expected[(word, element)]!r}"
    wiring.checked.append(top + 1)
    if wiring.shift is not None:
        wiring.shifts.append(shift)
    return top


def guarded_array_statement(array: SourceGuardedArray, variables: dict, top: str, shift: str | None,
                            modulus: str | None) -> GuardedArrayNet:
    """@brief What a guarded array of the source states in GL's terms: words, clauses, and helper structure.

    @details Every port is a word over ``0..n`` in port order; every word
    must appear in at least one clause.  Records whether any clause uses
    multiplication (``div`` or ``lower_div``) and whether any clause uses
    ``lower_div`` (`LOWER_IN_CLASS`).

    @param array The guarded array as read from the source.
    @param variables The variable of each port (`variable_names` of the module).
    @param top The variable of the top index.
    @param shift The variable of the shift amount, or None.
    @param modulus The variable of the stride modulus, or None.
    @return The `GuardedArrayNet`.
    @invariant A word met by no clause is `Unsupported`.
    """
    met = set()
    uses_multiply = False
    uses_lower_div = False
    for clause in array.clauses:
        for cond in clause.conditions:
            if cond.kind in ("div", "lower_div"):
                uses_multiply = True
            if cond.kind == "lower_div":
                uses_lower_div = True
        if clause.target is not None:
            met.add(clause.target[0])
            if clause.value[0] == "word":
                met.add(clause.value[1])
        for call in clause.calls:
            for entry in call.pins.values():
                if entry[0] == "word":
                    met.add(entry[1])
    loose = [word for word in array.order if word not in met]
    if loose:
        raise Unsupported(f"{array.module}: the words {', '.join(loose)} meet no clause")
    words = [ArrayWord(word, variables[word], False, k, array.words[word].direction) for k, word in enumerate(array.order)]
    variable_of = {word.port: word.name for word in words}
    parameter_of = {array.parameter: top}
    if array.shift is not None:
        parameter_of[array.shift] = shift
    if array.modulus is not None:
        parameter_of[array.modulus] = modulus
    return GuardedArrayNet(words, list(array.clauses), variable_of, parameter_of, uses_multiply, uses_lower_div,
                           shift=shift)


def guarded_array_helper_bodies(net: GuardedArrayNet, clause_index: int, by_name: dict) -> tuple:
    """@brief Build the outer binder metadata and candidate cell-helper MPL bodies for one cell-call clause.

    @details For a guarded-array clause whose body instantiates one or more
    bit modules, collects the driven output elements ``(word, bit_var)`` at
    ``i``, the step variable ``l`` (when any input reads ``W[i - k]`` or
    ``W[i + k]``), and each distinct input read ``(word, offset)`` across all
    calls.  Returns ``(index_var, output_pairs, candidate_bodies)`` where
    every candidate is an existence over the read bit values (and ``l``) with
    the conjunction of the callee applications as its body; when the clause
    carries a ``lower_div`` guard and reads ``i - k``, a second candidate
    conjoins ``(preorder[N,*,e,l])`` inside the existence so GL recognizes
    ``finCell`` alongside plain helpers.

    @param net The `GuardedArrayNet`.
    @param clause_index Index of the clause in ``net.clauses``.
    @param by_name Recovered modules by name (every cell callee is already named by GL).
    @return ``(index_var, output_pairs, candidate_bodies)``.
    @invariant Every cell output pin drives an output word at the loop index ``("loop", 0)`` (`Unsupported` otherwise).
    """
    clause = net.clauses[clause_index]
    assert clause.calls, "guarded_array_helper_bodies requires a cell-call clause"
    used = set(net.variable_of.values()) | set(STRUCTURE) | {MULTIPLICATION} | set(BIT_CONSTANTS) \
        | set(net.parameter_of.values())

    def fresh(preferred):
        chosen = next(candidate for candidate in list(preferred) + [f"q{k}" for k in range(1, 10000)]
                      if candidate not in used and VARIABLE.match(candidate) and not RESERVED_VARIABLE.match(candidate))
        used.add(chosen)
        return chosen

    index_var = fresh([clause.index] + list("ijlpqrt"))
    output_map = {}
    output_pairs = []
    input_reads = []
    input_map = {}
    step_offsets = []
    for call in clause.calls:
        callee_item = by_name[call.callee]
        for port in callee_item.module.ports:
            entry = call.pins[port.name]
            if port.direction == "output":
                if entry[0] != "word" or entry[2] != ("loop", 0):
                    raise Unsupported(f"guarded clause output pin {call.callee}.{port.name} does not drive a word at index {clause.index}")
                if entry[1] not in output_map:
                    out_var = fresh([entry[1].lower(), callee_item.variables[port.name]] + list(WITNESS_LETTERS))
                    output_map[entry[1]] = out_var
                    output_pairs.append((entry[1], out_var))
            elif entry[0] == "word":
                _, word, term = entry
                if term[0] != "loop":
                    raise Unsupported(f"guarded clause input pin {call.callee}.{port.name} uses non-loop index {term}")
                offset = term[1]
                if offset != 0 and offset not in step_offsets:
                    step_offsets.append(offset)
                if (word, offset) not in input_map:
                    in_var = fresh([word.lower(), callee_item.variables[port.name]] + list(WITNESS_LETTERS))
                    input_map[(word, offset)] = in_var
                    input_reads.append((word, offset, in_var))
    if len(step_offsets) > 1:
        raise Unsupported("guarded clause reads both i + k and i - k in one helper")
    step_var = None
    step_premise = None
    if step_offsets:
        shift_var = net.shift
        assert shift_var is not None, "guarded clause shifts index without a shift parameter"
        step_var = fresh(list("lmjpqrt"))
        if step_offsets[0] == -1:
            step_premise = f"({ARITHMETIC}[{step_var},{shift_var},{index_var},{STRUCTURE[2]}])"
        else:
            step_premise = f"({ARITHMETIC}[{index_var},{shift_var},{step_var},{STRUCTURE[2]}])"
    call_texts = []
    for call in clause.calls:
        callee_item = by_name[call.callee]
        negations, cname, arguments = parse_compact(callee_item.compact)
        assert negations == 0, f"a cell compact is negated: {callee_item.compact}"
        port_of_var = {var: pname for pname, var in callee_item.variables.items()}
        args = []
        for argument in arguments:
            if argument in BIT_CONSTANTS:
                args.append(argument)
                continue
            pname = port_of_var[argument]
            port = next(p for p in callee_item.module.ports if p.name == pname)
            entry = call.pins[pname]
            if entry[0] == "const":
                args.append(entry[1])
            elif port.direction == "output":
                args.append(output_map[entry[1]])
            else:
                args.append(input_map[(entry[1], entry[2][1])])
        call_texts.append(f"({cname}[{','.join(args)}])")
    binders = []
    if step_var is not None:
        binders.append((step_var, step_premise))
    for word, offset, in_var in input_reads:
        idx_expr = index_var if offset == 0 else step_var
        binders.append((in_var, f"({FUNCTION_VALUE}[{idx_expr},{in_var},{net.variable_of[word]}])"))

    def wrap_existence(inner_conj):
        text = negation(inner_conj)
        for bvar, premise in reversed(binders):
            text = f"(>[{bvar}]{premise}{text})"
        return "!" + text

    base_conj = conjunction(call_texts)
    candidates = [wrap_existence(base_conj)]
    lower_cond = next((c for c in clause.conditions if c.kind == "lower_div"), None)
    if lower_cond is not None and step_var is not None and step_offsets == [-1]:
        mod_var = net.parameter_of[lower_cond.modulus]
        div_premise = f"({PREORDER}[{STRUCTURE[0]},{MULTIPLICATION},{mod_var},{step_var}])"
        candidates.append(wrap_existence(conjunction([div_premise] + call_texts)))
    return index_var, output_pairs, candidates


def guarded_array_bodies(net: GuardedArrayNet, top: str, helper_compacts: dict) -> list:
    """@brief Candidate MPL bodies for a guarded array once its cell helpers are named by GL.

    @details Joins the word typings ``(sequence[N,+,i0,n,W])`` with every
    clause expression.  A cell-call clause applies the compact GL returned
    for its helper (`helper_compacts[clause_index]`).  A direct-assign clause
    offers its canonical output-read form first, then its form with an
    explicit ``(in[i,N])`` guard and its input-read orientation so existing
    guarded-array definitions match regardless of redundant membership guards
    or symmetric read/write orientation.

    @param net The `GuardedArrayNet`.
    @param top The top index variable.
    @param helper_compacts Dict clause index -> ``(index_var, output_pairs, helper_compact)``.
    @return Non-empty list of candidate MPL body strings (canonical form first).
    """
    typings = [f"({WORD_TYPING}[{STRUCTURE[0]},{STRUCTURE[2]},{BIT_CONSTANTS[0]},{top},{word.name}])" for word in net.words]

    def cond_mpl(cond: SourceGuardedCondition, index_var: str) -> str:
        side = lambda term: index_var if term == ("loop", 0) else net.parameter_of[term[1]]  # noqa: E731
        if cond.kind == "<":
            return f"({STRICT_ORDER}[{STRUCTURE[0]},{STRUCTURE[2]},{side(cond.left)},{side(cond.right)}])"
        if cond.kind == "<=":
            return f"({PREORDER}[{STRUCTURE[0]},{STRUCTURE[2]},{side(cond.left)},{side(cond.right)}])"
        if cond.kind == "div":
            return f"({PREORDER}[{STRUCTURE[0]},{MULTIPLICATION},{net.parameter_of[cond.modulus]},{index_var}])"
        assert cond.kind == "lower_div", f"unexpected guarded condition {cond.kind}"
        return (f"({LOWER_IN_CLASS}[{STRUCTURE[0]},{STRUCTURE[2]},{MULTIPLICATION},"
                f"{net.parameter_of[cond.shift]},{net.parameter_of[cond.modulus]},{index_var}])")

    clause_variants = []
    for k, clause in enumerate(net.clauses):
        if clause.calls:
            index_var, output_pairs, compact = helper_compacts[k]
            text = compact
            for cond in reversed(clause.conditions):
                text = f"(>[]{(cond_mpl(cond, index_var))}{text})"
            for pos in range(len(output_pairs) - 1, -1, -1):
                word, out_var = output_pairs[pos]
                binder = f"{index_var},{out_var}" if pos == 0 else out_var
                text = f"(>[{binder}]({FUNCTION_VALUE}[{index_var},{out_var},{net.variable_of[word]}]){text})"
            clause_variants.append([text])
            continue
        # Direct-assign clause in a guarded array.
        used = set(net.variable_of.values()) | set(STRUCTURE) | {MULTIPLICATION} | set(BIT_CONSTANTS) \
            | set(net.parameter_of.values())
        index_var = next(c for c in [clause.index] + list("ijlpqrt") if c not in used and VARIABLE.match(c))
        used.add(index_var)
        val_var = next(c for c in [clause.target[0].lower()] + list("habcdefg") if c not in used and VARIABLE.match(c))
        target_word, target_term = clause.target
        if target_term != ("loop", 0):
            raise Unsupported(f"guarded array direct assign target {target_word} uses shifted index {target_term}")
        conds_text = [cond_mpl(cond, index_var) for cond in clause.conditions]
        if clause.value[0] == "const":
            base_body = f"({FUNCTION_VALUE}[{index_var},{clause.value[1]},{net.variable_of[target_word]}])"
            v1 = base_body
            for ct in reversed(conds_text):
                v1 = f"(>[]{ct}{v1})"
            v1 = f"(>[{index_var}]({MEMBERSHIP}[{index_var},{STRUCTURE[0]}]){v1})"
            if conds_text:
                v0 = base_body
                for ct in reversed(conds_text):
                    v0 = f"(>[]{ct}{v0})"
                v0 = f"(>[{index_var}]{conds_text[0]}{v0[len(f'(>[]{conds_text[0]}'):]}"
                clause_variants.append([v0, v1])
            else:
                clause_variants.append([v1])
        else:
            _, src_word, src_term = clause.value
            if src_term != ("loop", 0):
                raise Unsupported(f"guarded array direct assign source {src_word} uses shifted index {src_term}")
            tgt_atom = f"({FUNCTION_VALUE}[{index_var},{val_var},{net.variable_of[target_word]}])"
            src_atom = f"({FUNCTION_VALUE}[{index_var},{val_var},{net.variable_of[src_word]}])"

            def chain(first_atom, last_atom, with_in):
                body = last_atom
                for ct in reversed(conds_text):
                    body = f"(>[]{ct}{body})"
                if with_in:
                    body = f"(>[]({MEMBERSHIP}[{index_var},{STRUCTURE[0]}]){body})"
                return f"(>[{index_var},{val_var}]{first_atom}{body})"

            clause_variants.append([
                chain(tgt_atom, src_atom, False),
                chain(tgt_atom, src_atom, True),
                chain(src_atom, tgt_atom, False),
            ])
    return [conjunction(typings + list(choice)) for choice in itertools.product(*clause_variants)]


def guarded_array_instance(array: SourceGuardedArray, module: CircuitModule, modules: dict) -> int:
    """@brief Check that an elaborated circuit module is the guarded array its source states, and give its top index.

    @details Simulates every guarded loop over ``0..top`` at the module's
    elaborated parameter values ``(top, shift, modulus)``: checks single
    driver, in-bounds word accesses, exact 1-to-1 matching of Yosys cell
    instances and pins, direct wire assignments, distinct input nets, and
    undriven output nets where no clause fires.

    @param array The guarded array as read from the source.
    @param module The module in Yosys's circuit.
    @param modules All modules of that circuit.
    @return The top index; records cell count, shift and modulus on ``array``.
    @invariant A source that drives an element twice or accesses outside a word is `Unsupported`; otherwise the circuit
        agrees with the source in every point (asserted).
    """
    where = f"{module.name}: Yosys's circuit is not the guarded array its source states"
    ports = {port.name: port for port in module.ports}
    assert list(ports) == array.order, f"{where}: its ports are {list(ports)}, the source's {array.order}"
    bits = {name: list(port.bits) if port.bits else [port.bit] for name, port in ports.items()}
    tops = {len(found) - 1 for found in bits.values()}
    assert len(tops) == 1, f"{where}: its words have the top indices {sorted(tops)}"
    top = next(iter(tops))
    shift = 0
    if array.shift is not None:
        assert array.shift in module.parameters, f"{where}: it has no value of {array.shift}"
        shift = module.parameters[array.shift]
    modulus = None
    if array.modulus is not None:
        assert array.modulus in module.parameters, f"{where}: it has no value of {array.modulus}"
        modulus = module.parameters[array.modulus]
        assert modulus > 0, f"{where}: stride modulus {array.modulus} = {modulus} must be positive"
    at = f"{array.parameter} = {top}" + (f", {array.shift} = {shift}" if array.shift is not None else "") \
        + (f", {array.modulus} = {modulus}" if array.modulus is not None else "")
    expected_direct = {}
    expected_cells = []
    driven = set()

    def eval_term(loop, term):
        if term[0] == "loop":
            return loop + term[1] * shift
        return top if term[1] == array.parameter else shift

    def eval_cond(loop, cond: SourceGuardedCondition) -> bool:
        if cond.kind == "<":
            return eval_term(loop, cond.left) < eval_term(loop, cond.right)
        if cond.kind == "<=":
            return eval_term(loop, cond.left) <= eval_term(loop, cond.right)
        if cond.kind == "div":
            return (loop % modulus) == 0
        assert cond.kind == "lower_div", f"unexpected condition {cond.kind}"
        return shift <= loop and ((loop - shift) % modulus) == 0

    for clause in array.clauses:
        for loop in range(top + 1):
            if not all(eval_cond(loop, cond) for cond in clause.conditions):
                continue
            if clause.target is not None:
                elem = eval_term(loop, clause.target[1])
                if not 0 <= elem <= top:
                    raise Unsupported(f"{module.name}: a loop sets {clause.target[0]}[{elem}] at {at}, outside the word")
                if clause.value[0] == "const":
                    val = str(BIT_CONSTANTS.index(clause.value[1]))
                else:
                    src_idx = eval_term(loop, clause.value[2])
                    if not 0 <= src_idx <= top:
                        raise Unsupported(f"{module.name}: a loop reads {clause.value[1]}[{src_idx}] at {at}, outside the word")
                    val = bits[clause.value[1]][src_idx]
                if (clause.target[0], elem) in driven:
                    raise Unsupported(f"{module.name}: two loops drive {clause.target[0]}[{elem}] at {at}; an element has one driver")
                driven.add((clause.target[0], elem))
                expected_direct[(clause.target[0], elem)] = val
                continue
            for call in clause.calls:
                assert call.callee in modules, f"{where}: cell module {call.callee} missing from circuit"
                callee = modules[call.callee]
                callee_dirs = {p.name: p.direction for p in callee.ports}
                assert set(call.pins) == set(callee_dirs), \
                    f"{where}: call {call.callee} connects {sorted(call.pins)}, not {sorted(callee_dirs)}"
                pin_bits = {}
                for pin_name, entry in call.pins.items():
                    if entry[0] == "const":
                        assert callee_dirs[pin_name] == "input", f"{where}: output pin {call.callee}.{pin_name} tied to constant"
                        pin_bits[pin_name] = str(BIT_CONSTANTS.index(entry[1]))
                    else:
                        _, word, term = entry
                        idx = eval_term(loop, term)
                        if not 0 <= idx <= top:
                            raise Unsupported(f"{module.name}: a loop accesses {word}[{idx}] at {at}, outside the word")
                        if callee_dirs[pin_name] == "output":
                            if array.words[word].direction != "output":
                                raise Unsupported(f"{module.name}: cell drives input word {word}[{idx}] at {at}")
                            if (word, idx) in driven:
                                raise Unsupported(f"{module.name}: two loops drive {word}[{idx}] at {at}; an element has one driver")
                            driven.add((word, idx))
                        else:
                            if array.words[word].direction != "input":
                                raise Unsupported(f"{module.name}: cell reads output word {word}[{idx}] at {at}")
                        pin_bits[pin_name] = bits[word][idx]
                expected_cells.append((call.callee, pin_bits))
    inputs = [bit for word, declared in array.words.items() if declared.direction == "input" for bit in bits[word]]
    assert all(isinstance(bit, int) for bit in inputs) and len(inputs) == len(set(inputs)), \
        f"{where}: an input word's bit is a constant or another input's net"
    for (word, elem), expected_bit in expected_direct.items():
        assert bits[word][elem] == expected_bit, \
            f"{where}: {word}[{elem}] is {bits[word][elem]!r}, the loops say {expected_bit!r} at {at}"
    assert len(module.cells) == len(expected_cells), \
        f"{where}: circuit has {len(module.cells)} cells, loops instantiate {len(expected_cells)} at {at}"
    free = list(module.cells)
    for callee_type, pin_bits in expected_cells:
        matched = None
        for cell in free:
            if cell.type != callee_type or len(cell.connections) != len(pin_bits):
                continue
            if all(len(cell.connections.get(p, ())) == 1 and cell.connections[p][0] == b for p, b in pin_bits.items()):
                matched = cell
                break
        assert matched is not None, f"{where}: no cell of {callee_type} matches {pin_bits} at {at}"
        free.remove(matched)
    cell_nets = {bit for cell in module.cells for conns in cell.connections.values() for bit in conns}
    every = [bit for found in bits.values() for bit in found]
    for word, declared in array.words.items():
        if declared.direction != "output":
            continue
        for elem, bit in enumerate(bits[word]):
            if (word, elem) not in driven:
                assert isinstance(bit, int) and every.count(bit) == 1 and bit not in cell_nets, \
                    f"{where}: no loop drives {word}[{elem}] at {at}, yet it is {bit!r}, not an undriven net of its own"
    array.checked.append(top + 1)
    if array.shift is not None:
        array.shifts.append(shift)
    if array.modulus is not None:
        array.moduli.append(modulus)
    return top


def structure_body(net: StructureNet, by_name: dict, top: str) -> str:
    """@brief A structure of arrays as the MPL expression GL compiles: its applications under the existence of its witnesses.

    @details Each application applies the name GL gave its callee
    (`parse_compact` of the callee's compact), the callee's variables read
    as the caller's; the number structure (including ``*`` when present) and
    the bit constants stay.  Integer witnesses from ``localparam``
    declarations (`StructureNet.param_witnesses`) bind outermost, followed
    by inner-word binders in dependency order.  When an instance drives
    several inner words ``[W_1, ..., W_k]``, each earlier word ``W_j``
    (``j < k``) is introduced with ``(sequence[N,+,i0,TOP,W_j])`` and the
    last ``W_k`` with the instance application itself.  The remaining
    applications, element-0 facts and doubling facts close the chain.

    @param net The statement (`structure_statement`).
    @param by_name The recovered modules by name, named by GL.
    @param top The top index variable.
    @return The expression.
    @invariant Every callee compact names only variables the instance maps, the number structure and the constants
        (asserted); a chain whose every application binds an inner word and has no facts is `Unsupported`.
    """
    variable_of = {word.port: word.name for word in net.words}
    fixed = set(STRUCTURE) | {MULTIPLICATION} | set(BIT_CONSTANTS)
    texts = []
    for application in net.applications:
        negations, name, arguments = parse_compact(by_name[application.callee].compact)
        assert negations == 0, f"a callee compact is negated: {by_name[application.callee].compact}"
        missing = [argument for argument in arguments if argument not in application.variables and argument not in fixed]
        assert not missing, f"{application.callee}: the compact names {missing}, which no pin meets"
        texts.append(f"({name}[{','.join(application.variables.get(argument, argument) for argument in arguments)}])")
    binders = [k for k, application in enumerate(net.applications) if application.drives]
    finals = [texts[k] for k in range(len(texts)) if k not in binders] \
        + [fact_text(fact, variable_of, top, "m") for fact in net.facts] \
        + list(net.arithmetic_facts)
    if not binders and not net.param_witnesses:
        return conjunction(finals)
    if not finals:
        raise Unsupported("every instance drives an inner word: the last witness has no application after it")
    order, placed = [], set()
    while len(order) < len(binders):
        ready = [k for k in binders if k not in order
                 and all(word in placed for word in net.applications[k].reads if word in variable_of)]
        if not ready:
            raise Unsupported("the instances form a combinational loop over inner words")
        order.append(ready[0])
        placed.update(net.applications[ready[0]].drives)
    text = negation(conjunction(finals))
    for k in reversed(order):
        drives = net.applications[k].drives
        inst_top = net.applications[k].top_variable or top
        text = f"(>[{variable_of[drives[-1]]}]{texts[k]}{text})"
        for earlier in reversed(drives[:-1]):
            typing = f"({WORD_TYPING}[{STRUCTURE[0]},{STRUCTURE[2]},{BIT_CONSTANTS[0]},{inst_top},{variable_of[earlier]}])"
            text = f"(>[{variable_of[earlier]}]{typing}{text})"
    for wvar, premise in reversed(net.param_witnesses):
        text = f"(>[{wvar}]{premise}{text})"
    return "!" + text


def modulus_name(variables: dict, top: str, shift: str | None) -> str:
    """@brief The variable a guarded array's expression gives its stride modulus.

    @details Prefers the ladder's name ``e`` when no port, top index or shift
    variable uses it, then falls back to ``mod``, ``e1``, ``e2``, … so every
    parameter variable in the generated expression stays distinct.

    @param variables The module's `variable_names`.
    @param top Its top index variable.
    @param shift Its shift amount variable, or None.
    @return ``e``, or the first of ``mod``, ``e1``, ``e2``, … not already used.
    """
    used = set(variables.values()) | {top} | ({shift} if shift else set())
    return next(candidate for candidate in ["e", "mod"] + [f"e{j}" for j in range(1, 100)] if candidate not in used)


def shift_name(variables: dict, top: str) -> str:
    """@brief The variable a module of words' expression gives its shift amount.

    @details The ladder's name ``k`` when no port and not the top index uses
    it; the expression's variables must be distinct.

    @param variables The module's `variable_names`.
    @param top Its top index variable.
    @return ``k``, or the first of ``shift``, ``k1``, ``k2``, … that no port and not the top index uses.
    """
    used = set(variables.values()) | {top}
    return next(candidate for candidate in ["k", "shift"] + [f"k{j}" for j in range(1, 100)] if candidate not in used)


def array_top_name(module: CircuitModule, variables: dict) -> str:
    """@brief The variable an array's expression gives its top index.

    @param module The array module.
    @param variables Its `variable_names`.
    @return ``n``, or the first of ``top``, ``n1``, ``n2``, … that no port uses.
    """
    used = set(variables.values())
    return next(name for name in ["n", "top"] + [f"n{k}" for k in range(1, 100)] if name not in used)


def statement_ports(net) -> list:
    """@brief The variables of a word-level statement's ports, in port order.

    @details The words that are no witness (a word shown by an input bit and
    an output word stands at the output word's place) and the one-bit ports
    that are parameters of the statement.

    @param net The statement (`ArrayNet`): ``words`` (`ArrayWord`) and ``bits``.
    @return The variables.
    """
    ports = [(word.order, word.name) for word in net.words if word.direction != "inner"] \
        + [(order, variable) for order, variable, _direction in net.bits]
    return [name for _order, name in sorted(ports)]


def array_parameters(net, top: str, shift: str | None = None, modulus: str | None = None,
                     multiply: bool = False, computed: str | None = None) -> list:
    """@brief The parameters of the expression of a module of words, in the order an MPL of the ladder lists them.

    @details The number set, the successor function and the addition under
    the names `STRUCTURE` gives them (plus ``*`` when ``multiply`` is True),
    the bit constants, the top index, the shift amount and stride modulus
    when the module has them, then the module's ports in port order
    (`statement_ports`), and finally the exported computed integer parameter
    when present.  A witness word is no parameter.

    @param net The module's statement (`ArrayNet`, `WiringNet`, `GuardedArrayNet`, `StructureNet`).
    @param top Its top index variable.
    @param shift Its shift amount variable, or None.
    @param modulus Its stride modulus variable, or None.
    @param multiply Whether the statement uses multiplication ``*``.
    @param computed Its exported computed integer variable, or None.
    @return The parameter names.
    """
    return (list(STRUCTURE) + ([MULTIPLICATION] if multiply else []) + list(BIT_CONSTANTS) + [top]
            + ([shift] if shift else []) + ([modulus] if modulus else [])
            + statement_ports(net) + ([computed] if computed else []))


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


def typing_forms(net) -> list:
    """@brief The ways an array's statement can type its long words: every choice of the for-all or the existence form.

    @details A word over the indices 0..n+1 has two MPL forms with one
    meaning (the successor is a function): ``(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))``
    (``rippleCarry``) and ``!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,W]))``
    (``andChain``).  The circuit does not say which one its MPL wrote, and
    GL's reuse key keeps an implication and an existence apart, so the
    reverse compiler offers every choice (`reverse_compile`) and keeps the
    one a definition of the folder has.

    @param net A word-level statement with ``words`` (`ArrayWord`, ``long`` for the words of the indices 0..n+1).
    @return One frozenset per choice, the variables of the long words written as an existence; the empty choice (every
        long word in the for-all form) first.
    """
    long = [word.name for word in net.words if word.long]
    return [frozenset(name for name, chosen in zip(long, choice) if chosen)
            for choice in itertools.product((False, True), repeat=len(long))]


def long_typing(word: str, top: str, bound: str, existence: bool) -> str:
    """@brief The typing of a word over the indices 0..n+1, in the for-all or the existence form.

    @details Both forms say that the word is typed up to the index m after
    the top index (the successor of n); the successor is a function, so they
    state the same word, and GL's reuse key keeps the two forms apart
    (`typing_forms` offers both).

    @param word The word's variable.
    @param top The top index variable n.
    @param bound A free name for the index m after the top index.
    @param existence True for ``!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,W]))``, False for
        ``(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))``.
    @return The expression.
    """
    step = f"({FUNCTION_VALUE}[{top},{bound},{STRUCTURE[1]}])"
    typing = f"({WORD_TYPING}[{STRUCTURE[0]},{STRUCTURE[2]},{BIT_CONSTANTS[0]},{bound},{word}])"
    return f"!(>[{bound}]{step}!{typing})" if existence else f"(>[{bound}]{step}{typing})"


def untyped_forms(net: ArrayNet) -> list:
    """@brief Candidate untyped read-only input word subsets for an array statement.

    @details Always lists the empty set first (all words typed with
    ``sequence``); when the array has no inner witness and no facts, also
    lists each single read-only ``[n:0]`` input word so definitions whose
    prefix-input word is untyped (such as ``sumWord``'s carry input ``C``)
    match their existing MPL while new arrays still type every word.

    @param net The `ArrayNet`.
    @return List of frozensets of word variable names, ``frozenset()`` first.
    """
    forms = [frozenset()]
    if net.witness is None and not net.facts:
        for word in net.words:
            if word.direction == "input" and not word.long:
                forms.append(frozenset({word.name}))
    return forms


def array_body(net: ArrayNet, compact: str, callee: CircuitModule, callee_variables: dict, top: str,
               facts: bool = True, existence: frozenset = frozenset(), untyped: frozenset = frozenset()) -> str:
    """@brief An array as the MPL expression GL compiles: word typings, one cell clause and the facts.

    @details The conjunction of ``(sequence[N,+,i0,n,W])`` for every word of
    the indices 0..n not in ``untyped``, the long typing (`long_typing`) of
    every word that reaches the next index, in the for-all form or, for the
    words in ``existence``, the existence form, and the cell clause: a chain
    of implications whose premises read the words in the cell module's port
    order, ``(in2[i,a,W])`` at the cell's index and, after
    ``(in2[i,j,s])``, ``(in2[j,y,W])`` at the next index, and whose
    conclusion applies the name GL gave the cell module to these values,
    the bit constants and the bits every cell reads.  With ``facts`` the
    array's facts follow (`fact_text`).  This is the shape of the ladder's
    ``rippleCarry.mpl``; GL's reuse key holds it whatever the bound names
    and the order of the typings and premises.

    @param net The array's statement (`array_statement`), every word a variable.
    @param compact GL's compact for the cell module.
    @param callee The cell module.
    @param callee_variables The cell module's `variable_names`.
    @param top The top index variable (`array_top_name`).
    @param facts Whether the facts are part of the conjunction (not for the cells' part of an array with a witness).
    @param existence The variables of the long words typed in the existence form (`typing_forms`).
    @param untyped Read-only ``[n:0]`` input word variables omitted from the word typings (`untyped_forms`).
    @return The expression.
    @invariant The first premise reads a word at the cell's index (`Unsupported` when every port of the cell
        meets the next index, a shared bit or a constant).
    """
    variable_of = {word.port: word.name for word in net.words}
    used = set(variable_of.values()) | set(STRUCTURE) | set(BIT_CONSTANTS) | {top} | {bit[1] for bit in net.bits}

    def fresh(preferred):
        name = next(candidate for candidate in list(preferred) + [f"q{k}" for k in range(1, 10000)]
                    if candidate not in used and VARIABLE.match(candidate))
        used.add(name)
        return name

    index, following, bound = fresh("ik"), fresh("jl"), fresh("mo")
    typings = [f"({WORD_TYPING}[N,+,i0,{top},{word.name}])"
               for word in net.words if not word.long and word.name not in untyped]
    typings += [long_typing(word.name, top, bound, word.name in existence) for word in net.words if word.long]
    value, premises = {}, []
    stepped = False
    for pin in callee.ports:
        entry = net.pins[pin.name]
        if entry[0] in ("const", "bit"):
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
        texts.append(entry[1] if entry[0] in ("const", "bit") else value[port_of_variable[argument]])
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
    ``(>[m](in2[n,m,s])(sequence[N,+,i0,m,W]))`` or
    ``!(>[m](in2[n,m,s])!(sequence[N,+,i0,m,W]))`` and one cell clause, a
    chain of implications with ``in2`` premises.  The typings name the
    number set, the addition, the top index and the words; the long typings
    or the cell clause's step ``(in2[i,j,s])`` name the successor function; a
    parameter the cell's application receives that has no other role is a
    bit every cell reads.

    @param parameters The definition's parameters.
    @param body Its body without whitespace.
    @return None, or a dict: ``set``, ``plus``, ``successor`` (None when the cells meet no next index), ``top``,
        ``shift`` (None: an array of cells has no shift amount), ``words`` (the word parameters in parameter
        order), ``bits`` (the one-bit parameters every cell reads, in parameter order) and ``ports`` (the words and
        the bits in parameter order).
    """
    words, roles, clauses = set(), {"successor": None, "shift": None}, []
    typing = re.compile(r"^\(sequence\[([^,\[\]]+),([^,\[\]]+),i0,([^,\[\]]+),([^,\[\]]+)\]\)$")
    long_typing = re.compile(r"^(!?)\(>\[([^,\[\]]+)\]\(in2\[([^,\[\]]+),([^,\[\]]+),([^,\[\]]+)\]\)(!?)(\(sequence\[.*\]\))\)$")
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
        inner = typing.match(match.group(7)) if match and match.group(1) == match.group(6) else None
        if inner and match.group(4) == match.group(2) == inner.group(3):
            roles.update(set=inner.group(1), plus=inner.group(2), top=match.group(3), successor=match.group(5))
            words.add(inner.group(4))
            continue
        if not leaf.startswith("(>["):
            return None
        clauses.append(leaf)
    if len(clauses) != 1 or not words or "top" not in roles or re.search(rf"\({FUNCTION_VALUE}\[[^\[\]]*\]\)\)*$", clauses[0]):
        return None
    in2_atoms = re.findall(r"\(in2\[([^,\[\]]+),([^,\[\]]+),([^,\[\]]+)\]\)", clauses[0])
    used_as_index = {arg0 for arg0, _arg1, _function in in2_atoms}
    for _arg0, arg1, function in in2_atoms:
        if function in words:
            continue
        if arg1 in used_as_index:
            if roles["successor"] not in (None, function):
                return None
            roles["successor"] = function
        elif function in parameters:
            words.add(function)
        else:
            return None
    known = set(BIT_CONSTANTS) | words | {roles["set"], roles["plus"], roles["top"], roles["successor"]}
    cell = re.search(r"\(([A-Za-z][A-Za-z0-9]*)\[([^\[\]]*)\]\)\)*$", clauses[0])
    bits = {argument for argument in (cell.group(2).split(",") if cell else []) if argument in parameters} - known
    roles["words"] = [parameter for parameter in parameters if parameter in words]
    roles["bits"] = [parameter for parameter in parameters if parameter in bits]
    roles["ports"] = [parameter for parameter in parameters if parameter in words or parameter in bits]
    return roles if set(parameters) <= known | bits else None


def guarded_array_definition(parameters: list, body: str) -> dict | None:
    """@brief The roles of the parameters of a guarded array, or None for any other definition.

    @details The shape `HardwareCompiler::compileGuardedArray` compiles: a
    conjunction of ``(sequence[N,+,i0,n,W])`` word typings and one or more
    guarded implication clauses whose premises read word elements
    ``(in2[i,v,W])``, optional ``(in[i,N])``, and index guards
    (``strictOrder``, ``preorder`` over ``+`` or ``*``, ``lowerInClass``),
    and whose conclusions are either a word element ``(in2[i,v,W])`` or a
    cell-helper application.  At least one guard and at least one
    cell-helper conclusion are required, keeping the shape disjoint from
    plain arrays and wiring arrays.

    @param parameters The definition's parameters.
    @param body Its body without whitespace.
    @return None, or a roles dict with optional ``multiply`` and ``modulus`` keys when used.
    """
    from proof_export.mpl import Atom, Implication
    typing = re.compile(r"^\(sequence\[([^,\[\]]+),([^,\[\]]+),i0,([^,\[\]]+),([^,\[\]]+)\]\)$")
    roles = {"successor": None, "shift": None}
    multiply, modulus = None, None
    words, clauses = set(), []
    for leaf in _conjunction_leaves(body):
        match = typing.match(leaf)
        if match and roles.get("top", match.group(3)) == match.group(3):
            roles.update(set=match.group(1), plus=match.group(2), top=match.group(3))
            words.add(match.group(4))
            continue
        if not leaf.startswith("(>["):
            return None
        clauses.append(leaf)
    if len(words) < 2 or not clauses or "top" not in roles:
        return None
    has_guard, has_helper = False, False
    helper_checks = []
    for clause in clauses:
        node = parse_mpl(clause)
        bound = set()
        while isinstance(node, Implication):
            bound.update(node.bound_variables)
            premise = node.premise
            if not isinstance(premise, Atom):
                return None
            args = premise.arguments
            if premise.head == FUNCTION_VALUE:
                if len(args) != 3 or args[2] not in words:
                    return None
            elif premise.head == MEMBERSHIP:
                if len(args) != 2 or args[1] != roles["set"]:
                    return None
            elif premise.head == STRICT_ORDER:
                if len(args) != 4 or args[0] != roles["set"] or args[1] != roles["plus"]:
                    return None
                has_guard = True
                for side in (args[2], args[3]):
                    if side in parameters and side != roles["top"]:
                        if roles["shift"] not in (None, side):
                            return None
                        roles["shift"] = side
            elif premise.head == PREORDER:
                if len(args) != 4 or args[0] != roles["set"]:
                    return None
                has_guard = True
                if args[1] == roles["plus"]:
                    for side in (args[2], args[3]):
                        if side in parameters and side != roles["top"]:
                            if roles["shift"] not in (None, side):
                                return None
                            roles["shift"] = side
                elif args[1] in parameters and args[2] in parameters:
                    if multiply not in (None, args[1]) or modulus not in (None, args[2]):
                        return None
                    multiply, modulus = args[1], args[2]
                else:
                    return None
            elif premise.head == LOWER_IN_CLASS:
                if len(args) != 6 or args[0] != roles["set"] or args[1] != roles["plus"]:
                    return None
                if args[2] not in parameters or args[3] not in parameters or args[4] not in parameters:
                    return None
                has_guard = True
                if multiply not in (None, args[2]) or roles["shift"] not in (None, args[3]) or modulus not in (None, args[4]):
                    return None
                multiply, roles["shift"], modulus = args[2], args[3], args[4]
            else:
                return None
            node = node.conclusion
        if not isinstance(node, Atom):
            return None
        if node.head == FUNCTION_VALUE:
            if len(node.arguments) != 3 or node.arguments[2] not in words:
                return None
        else:
            has_helper = True
            helper_checks.append((bound, node.arguments))
    if not has_guard or not has_helper:
        return None
    known_names = set(BIT_CONSTANTS) | words | {roles["set"], roles["plus"], roles["top"]}
    if roles["shift"] is not None:
        known_names.add(roles["shift"])
    if multiply is not None:
        roles["multiply"] = multiply
        known_names.add(multiply)
    if modulus is not None:
        roles["modulus"] = modulus
        known_names.add(modulus)
    for bound, args in helper_checks:
        if any(arg not in bound and arg not in known_names for arg in args):
            return None
    if set(parameters) - known_names:
        return None
    roles["words"] = [parameter for parameter in parameters if parameter in words]
    roles["bits"] = []
    roles["ports"] = list(roles["words"])
    return roles


def wiring_definition(parameters: list, body: str) -> dict | None:
    """@brief The roles of the parameters of a wiring array, or None for any other definition.

    @details The shape the hardware compiler compiles as a wiring array
    (`HardwareCompiler::compileWiring`): a conjunction of word typings
    ``(sequence[N,+,i0,n,W])`` and clauses, chains of implications that end
    in a word element ``(in2[x,v,W])``.  The typings name the number set,
    the addition, the top index and the words; the one parameter left that
    is no constant is the shift amount.

    @param parameters The definition's parameters.
    @param body Its body without whitespace.
    @return None, or a dict as `array_definition` gives one: ``successor`` None, ``shift`` the shift amount or None,
        ``bits`` empty, ``ports`` the words in parameter order.
    """
    typing = re.compile(r"^\(sequence\[([^,\[\]]+),([^,\[\]]+),i0,([^,\[\]]+),([^,\[\]]+)\]\)$")
    end = re.compile(rf"\({FUNCTION_VALUE}\[[^,\[\]]+,[^,\[\]]+,([^,\[\]]+)\]\)\)*$")
    roles, words, clauses = {"successor": None, "shift": None}, set(), []
    for leaf in _conjunction_leaves(body):
        match = typing.match(leaf)
        if match and roles.get("top", match.group(3)) == match.group(3):
            roles.update(set=match.group(1), plus=match.group(2), top=match.group(3))
            words.add(match.group(4))
            continue
        written = end.search(leaf)
        if not leaf.startswith("(>[") or written is None:
            return None
        clauses.append(written.group(1))
    if not clauses or not words or not set(clauses) <= words:
        return None
    rest = [parameter for parameter in parameters
            if parameter not in words and parameter not in BIT_CONSTANTS
            and parameter not in (roles["set"], roles["plus"], roles["top"])]
    if len(rest) > 1:
        return None
    roles["shift"] = rest[0] if rest else None
    roles["words"] = [parameter for parameter in parameters if parameter in words]
    roles["bits"] = []
    roles["ports"] = list(roles["words"])
    return roles


def structure_definition(parameters: list, body: str, known: dict) -> dict | None:
    """@brief The roles of the parameters of a structure of arrays, or None for any other definition.

    @details The shape the hardware compiler compiles as a structure of
    arrays (`HardwareCompiler::compileArrayStructure`): applications of
    definitions of words (``known``: arrays, wiring arrays, guarded arrays
    or structures of arrays read before), element-0 facts ``(in2[i0,v,W])``,
    successor witnesses ``(in2[n,m,s])``, integer typings ``(in[d,N])``,
    inner word typings ``(sequence[N,+,i0,n,W])`` and doubling facts
    ``(in3[a,a,c,+])``, under an existence chain or conjunction.  Each
    argument takes the role its callee's slot has.

    @param parameters The definition's parameters.
    @param body Its body without whitespace.
    @param known Dict definition -> (its parameters, its roles) of the definitions of words read so far.
    @return None, or a dict as `array_definition` gives one, with optional ``multiply``, ``modulus`` and ``computed``.
    """
    from proof_export.mpl import Atom, Conjunction, Implication, Negation
    tree = parse_mpl(body)
    atoms, bound = [], set()

    def walk(node):
        if isinstance(node, Implication):
            bound.update(node.bound_variables)
            walk(node.premise)
            walk(node.conclusion)
        elif isinstance(node, Conjunction):
            for part in node.parts:
                walk(part)
        elif isinstance(node, Negation):
            walk(node.inner)
        elif isinstance(node, Atom):
            atoms.append(node)

    walk(tree)
    roles = {"set": None, "plus": None, "successor": None, "top": None, "shift": None}
    multiply, modulus, computed = None, None, None
    words, bits, applied = set(), set(), False
    # Identify a computed integer parameter from (in3[a,a,c,+]) before reading callee slots.
    for atom in atoms:
        if atom.head == ARITHMETIC and len(atom.arguments) == 4 and atom.arguments[0] == atom.arguments[1]:
            if atom.arguments[2] in parameters:
                if computed not in (None, atom.arguments[2]):
                    return None
                computed = atom.arguments[2]
    for atom in atoms:
        if atom.head not in known:
            continue
        callee_parameters, callee_roles = known[atom.head]
        if len(callee_parameters) != len(atom.arguments):
            return None
        for slot, argument in zip(callee_parameters, atom.arguments):
            if slot in BIT_CONSTANTS:
                continue
            if callee_roles.get("multiply") == slot:
                if multiply not in (None, argument) or argument not in parameters:
                    return None
                multiply = argument
            elif callee_roles.get("modulus") == slot:
                if argument in bound or argument == computed:
                    continue
                if modulus not in (None, argument) or argument not in parameters:
                    return None
                modulus = argument
            elif callee_roles.get("computed") == slot:
                if argument in bound:
                    continue
                if computed not in (None, argument) or argument not in parameters:
                    return None
                computed = argument
            elif callee_roles["top"] == slot:
                if argument in bound:
                    continue
                if roles["top"] not in (None, argument) or argument not in parameters:
                    return None
                roles["top"] = argument
            elif callee_roles["shift"] == slot:
                if argument in bound or argument in BIT_CONSTANTS:
                    continue
                if roles["shift"] not in (None, argument) or argument not in parameters:
                    return None
                roles["shift"] = argument
            elif slot in (callee_roles["set"], callee_roles["plus"], callee_roles["successor"]):
                role = next(key for key in ("set", "plus", "successor") if callee_roles[key] == slot)
                if roles[role] not in (None, argument) or argument not in parameters:
                    return None
                roles[role] = argument
            elif slot in callee_roles["words"]:
                if argument in parameters:
                    words.add(argument)
            elif slot in callee_roles["bits"]:
                if argument in parameters:
                    bits.add(argument)
                elif argument not in BIT_CONSTANTS:
                    return None
            else:
                return None
        applied = True
    if not applied or roles["top"] is None:
        return None
    for atom in atoms:
        if atom.head in known:
            continue
        args = atom.arguments
        if atom.head == FUNCTION_VALUE:
            if len(args) != 3:
                return None
            if args[0] == BIT_CONSTANTS[0] and (args[1] in BIT_CONSTANTS or args[1] in parameters):
                if args[1] in parameters and args[1] not in BIT_CONSTANTS:
                    bits.add(args[1])
                continue
            if args[0] == roles["top"] and args[1] in bound and args[2] in parameters and args[2] not in words:
                if roles["successor"] not in (None, args[2]):
                    return None
                roles["successor"] = args[2]
                continue
            return None
        if atom.head == MEMBERSHIP:
            if len(args) != 2 or args[0] not in bound or args[1] != roles["set"]:
                return None
            continue
        if atom.head == WORD_TYPING:
            if len(args) != 5 or args[0] != roles["set"] or args[1] != roles["plus"] or args[2] != BIT_CONSTANTS[0] \
                    or (args[3] != roles["top"] and args[3] not in bound) or args[4] not in bound:
                return None
            continue
        if atom.head == ARITHMETIC:
            if len(args) != 4 or args[0] != args[1] or args[3] != roles["plus"] \
                    or (args[0] not in bound and args[0] not in BIT_CONSTANTS and args[0] != roles["shift"]) \
                    or (args[2] not in bound and args[2] != computed):
                return None
            continue
        return None
    if multiply is not None:
        roles["multiply"] = multiply
    if modulus is not None:
        roles["modulus"] = modulus
    if computed is not None:
        roles["computed"] = computed
    known_names = set(BIT_CONSTANTS) | words | bits | {value for value in roles.values() if value is not None}
    if set(parameters) - known_names:
        return None
    roles["words"] = [parameter for parameter in parameters if parameter in words]
    roles["bits"] = [parameter for parameter in parameters if parameter in bits]
    roles["ports"] = [parameter for parameter in parameters if parameter in words or parameter in bits]
    return roles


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
             MULTIPLICATION: typing[1]["type"], item.top: typing[2]["type"]}
    if item.shift is not None:
        types[item.shift] = typing[2]["type"]
    if item.modulus is not None:
        types[item.modulus] = typing[2]["type"]
    if item.computed is not None:
        types[item.computed] = typing[2]["type"]
    words = {word.name: word for word in item.array.words if word.direction != "inner"}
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
            args.append({"name": parameter, "type": types.get(parameter, "(1)"), "combinable": parameter == item.top,
                         "role": "", "unique": False})
    ports = [name_ for name_ in item.ports if name_ in parameters]
    outputs = [p for p in ports if (words[p].direction if p in words else bits[p]) == "output"]
    inputs = [item.top] + [p for p in ports if p not in outputs]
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
    if item.kind in WORD_KINDS:
        parameters = [parameter for parameter in item.parameters if parameter in arguments]
        needed = item.ports
    else:
        parameters = list(BIT_CONSTANTS) + [item.variables[port.name] for port in item.module.ports]
        needed = parameters
    missing = [parameter for parameter in needed if parameter not in arguments]
    assert not missing, f"{item.module.name}: {item.compact} does not name {missing}"
    return parameters


def check_named_definitions(folder: Path, names: list) -> None:
    """@brief Check that the MPL folder defines the MPLs the reverse compiler writes by name as it reads them.

    @details The word typing ``sequence`` and the orders ``strictOrder`` and
    ``preorder`` are written into the statements of modules of words by
    their names, with the meaning `NAMED_DEFINITIONS` gives them (the
    definitions of `files/definitions`).  Each named MPL's interface line
    and body, whitespace removed, must be that definition.

    @param folder The MPL folder.
    @param names The names to check, keys of `NAMED_DEFINITIONS`.
    @invariant A folder without one of them, or that defines one otherwise, is `Unsupported`, naming the MPL.
    """
    for name in names:
        parameters, body = NAMED_DEFINITIONS[name]
        path = folder / f"{name}.mpl"
        if not path.is_file():
            raise Unsupported(f"{name}: the MPL folder has no {name}.mpl; the statements of modules of words apply {name}")
        own_parameters, own_body = split_mpl_definition(path.read_text(encoding="utf-8"), name)
        own_body = re.sub(r"\s+", "", own_body)
        if own_parameters != parameters or own_body != body:
            raise Unsupported(f"{name}: the MPL folder defines ({name}[{','.join(own_parameters)}]) as {own_body}; the "
                              f"reverse compiler writes {name} with the meaning ({name}[{','.join(parameters)}]) := {body}")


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
    `batch_mpls`, the batch's definitions of the array shape,
    `array_definition`, and of the wiring shape, `wiring_definition`, and the structures of arrays over them,
    `structure_definition`) goes through GL's compiler as an expression of its own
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
    texts = {}
    for name in batch:
        params, body = split_mpl_definition((mpl_folder / f"{name}.mpl").read_text(encoding="utf-8"), name)
        texts[name] = (params, re.sub(r"\s+", "", body))
    shapes = {name: array_definition(*texts[name]) or wiring_definition(*texts[name]) or guarded_array_definition(*texts[name])
              for name in batch if name not in bits}
    words = {name: (texts[name][0], shape) for name, shape in shapes.items() if shape is not None}
    open_ = [name for name in batch if name not in bits and name not in words]
    while True:
        found = {name: structure_definition(texts[name][0], texts[name][1], words) for name in open_}
        found = {name: roles for name, roles in found.items() if roles is not None}
        if not found:
            break
        words.update({name: (texts[name][0], roles) for name, roles in found.items()})
        open_ = [name for name in open_ if name not in found]
    names = [name for name in batch if name in bits or name in words]
    parameters = {name: texts[name][0] for name in names}
    roles = {name: words[name][1] if name in words else None for name in names}
    bodies = [texts[name][1] for name in names]
    if not names:
        return {}
    answers = native_names(executable, project, config_dir, tag, binary, bodies, out, "definitions")
    return {name: (parameters[name], compact, roles[name]) for name, (_status, compact) in zip(names, answers)}


def array_matches(compact: str, top: str, ports: list | None, definitions: dict, shift: str | None = None,
                  modulus: str | None = None, computed: str | None = None) -> list:
    """@brief The definitions of the array shape that GL compiles to exactly a given compact.

    @details A definition matches when its own compact names the same GL
    entity and its parameters read as the compact's arguments so that its
    number set, addition, multiplication, successor function, top index,
    shift amount, stride modulus, computed integer parameter and bit
    constants are the statement's and its ports (words and one-bit
    parameters) are ports of the statement, one for one.  With ``ports`` the
    definition's ports must also be those variables in that order: the
    module's ports are then the definition's parameters.

    @param compact GL's compact for the statement.
    @param top The statement's top index variable.
    @param ports The statement's port variables in port order (`statement_ports`), or None when any order will do
        (the cells' part of a module with an inner word).
    @param definitions `definition_compacts`.
    @param shift The statement's shift amount variable, or None.
    @param modulus The statement's stride modulus variable, or None.
    @param computed The statement's exported computed integer variable, or None.
    @return Matching definition names, in the table's order.
    """
    _, entity, arguments = parse_compact(compact)
    found = []
    for name, (_parameters, own, roles) in definitions.items():
        if roles is None or (roles["shift"] is None) != (shift is None) \
                or (roles.get("modulus") is None) != (modulus is None) \
                or (roles.get("computed") is None) != (computed is None):
            continue
        _, own_entity, own_arguments = parse_compact(own)
        if own_entity != entity or len(own_arguments) != len(arguments):
            continue
        rename = dict(zip(own_arguments, arguments))
        fixed = {roles["set"]: STRUCTURE[0], roles["plus"]: STRUCTURE[2], roles["top"]: top}
        fixed.update({constant: constant for constant in BIT_CONSTANTS})
        if roles["successor"] is not None:
            fixed[roles["successor"]] = STRUCTURE[1]
        if roles.get("multiply") is not None:
            fixed[roles["multiply"]] = MULTIPLICATION
        if shift is not None:
            fixed[roles["shift"]] = shift
        if modulus is not None:
            fixed[roles["modulus"]] = modulus
        if computed is not None:
            fixed[roles["computed"]] = computed
        mapped = [rename.get(port) for port in roles["ports"]]
        if any(rename.get(role, value) != value for role, value in fixed.items()) or None in mapped \
                or len(set(mapped)) != len(mapped) or ports is not None and mapped != ports:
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
    (`array_matches`), its ports in port order; an array with an inner word
    or with facts has no such definition.  A structure of arrays, a wiring
    array and a guarded array are compared with the definitions of their
    shapes in the same way.

    @param item The named module.
    @param definitions `definition_compacts`.
    @return Matching definition names, in the table's order.
    """
    if item.kind == "array":
        if item.array.witness is not None or item.array.facts:
            return []
        return array_matches(item.compact, item.top, item.ports, definitions)
    if item.kind in ("array_structure", "wiring", "guarded_array"):
        return array_matches(item.compact, item.top, item.ports, definitions, item.shift, item.modulus, item.computed)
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
    A module the source reads as an array, guarded array, wiring array or
    structure of arrays (`source_arrays`) takes its statement from the
    source, and every elaboration of that module in the circuit must agree
    with the source.  A module of words without such a reading is refused.

    @param modules The circuit.
    @param top The top module.
    @param source The arrays of the circuit's source by module name, or None for a circuit without its source.
    @return `Recovered` per module, callees first (no expressions yet).
    @invariant A module of words that the source does not read as an array is `Unsupported`.
    """
    recovered, by_name = [], {}
    for name in callees_first(modules, top):
        module = modules[name]
        if source and name in source:
            kind = "array_structure" if isinstance(source[name], SourceStructure) else \
                "wiring" if isinstance(source[name], SourceWiring) else \
                "guarded_array" if isinstance(source[name], SourceGuardedArray) else "array"
        else:
            if module.extra_elaborations:
                raise Unsupported(f"{name}: elaborated twice in one circuit, with two parameter values")
            kind = module_kind(module, modules)
        item = Recovered(module, kind, variable_names(module))
        if kind == "table":
            item.rows = truth_table(module)
        elif kind == "wiring":
            item.source = source[name]
            item.top = array_top_name(module, item.variables)
            if item.source.shift is not None:
                item.shift = shift_name(item.variables, item.top)
            item.array = wiring_statement(item.source, item.variables, item.top, item.shift)
            item.parameters = array_parameters(item.array, item.top, item.shift)
            item.ports = statement_ports(item.array)
            item.cells = wiring_instance(item.source, module, modules) + 1
            for extra in module.extra_elaborations:
                wiring_instance(item.source, extra, modules)
        elif kind == "guarded_array":
            item.source = source[name]
            item.top = array_top_name(module, item.variables)
            if item.source.shift is not None:
                item.shift = shift_name(item.variables, item.top)
            if item.source.modulus is not None:
                item.modulus = modulus_name(item.variables, item.top, item.shift)
            item.array = guarded_array_statement(item.source, item.variables, item.top, item.shift, item.modulus)
            item.parameters = array_parameters(item.array, item.top, item.shift, item.modulus, item.array.uses_multiply)
            item.ports = statement_ports(item.array)
            item.cells = guarded_array_instance(item.source, module, modules) + 1
            for extra in module.extra_elaborations:
                guarded_array_instance(item.source, extra, modules)
        elif kind == "array_structure":
            item.source = source[name]
            item.top = array_top_name(module, item.variables)
            if item.source.shift is not None:
                item.shift = shift_name(item.variables, item.top)
            item.array = structure_statement(item.source, item.variables, item.top, item.shift, by_name)
            item.computed = item.array.computed
            item.parameters = array_parameters(item.array, item.top, item.shift,
                                               multiply=item.array.uses_multiply, computed=item.computed)
            item.ports = statement_ports(item.array)
            item.cells = structure_instance(item.source, module, modules) + 1
            for extra in module.extra_elaborations:
                structure_instance(item.source, extra, modules)
        elif kind == "array":
            if not source or name not in source:
                raise Unsupported(f"{name}: a module of words is read from its SystemVerilog source, where its parameter "
                                  "and its loop over the indices stand; this circuit comes without that source, or its "
                                  "words have a fixed width, whose statement needs a concrete top index")
            item.source = source[name]
            top_name = array_top_name(module, item.variables)
            item.array = array_statement(item.source, item.variables, top_name)
            item.parameters = array_parameters(item.array, top_name)
            item.top, item.ports = top_name, statement_ports(item.array)
            item.cells = array_instance(item.source, module, modules) + 1
            for extra in module.extra_elaborations:
                array_instance(item.source, extra, modules)
        else:
            item.netlist = netlist(module, modules)
        recovered.append(item)
        by_name[name] = item
    return recovered


def cell_compacts(cell: Recovered) -> list:
    """@brief Candidate compacts for a recovered bit-module cell inside an array implication.

    @details GL's reuse key resolves public aliases inside ``and`` and
    ``existence`` bodies, whereas an ``implication`` keeps each applied
    predicate name literally (`CompilationReuse::registryReuseKey`).  When a
    batch holds dual gates such as ``xorGate`` and ``xnorGate``, ``xnorGate``
    compiles to the winner's compact ``(xorGate[i1,i0,a,b,c])``, while
    ``xnorWord``'s cell clause applies ``(xnorGate[i0,i1,a,b,x])``.  Returns
    ``cell.compact`` first (the default for new arrays), followed by one
    compact per synonym in ``cell.matches`` (discovered purely from
    `definition_compacts`, never from ``cell.module.name``).

    @param cell The recovered bit-module cell.
    @return Non-empty list of compact application strings, ``cell.compact`` first.
    """
    compacts = [cell.compact]
    _, winner, _ = parse_compact(cell.compact)
    ports = list(BIT_CONSTANTS) + [cell.variables[port.name] for port in cell.module.ports]
    for match in cell.matches:
        if match == winner:
            continue
        candidate = f"({match}[{','.join(ports)}])"
        if candidate not in compacts:
            compacts.append(candidate)
    return compacts


def reverse_compile_recovered(prepared: list, executable: Path, project: Path, config_dir: Path, tag: str,
                              binary: Path | None, mpl_folder: Path, work_dir: Path,
                              definitions: dict | None = None) -> list:
    """@brief Name and write MPL reports for one or more already-recovered circuits in shared native calls.

    @details Runs GL's ``--reverse-names`` once per hierarchy level across
    every circuit in ``prepared`` (deduplicating identical expression strings
    in deterministic order), exports the resulting GL binary once at the last
    level, and runs `write_mpl` for each circuit.  Used both by single-design
    `reverse_compile` and by full-tree `hardware_roundtrip.verify_folder_hardware`.

    @param prepared Non-empty list of ``(circuit, top, out, modules, recovered)`` tuples.
    @param executable ``gl_quick.exe``.
    @param project The project folder.
    @param config_dir The batch configuration folder.
    @param tag The batch tag.
    @param binary The run's GL binary, or None.
    @param mpl_folder The MPL folder of the batch's definitions.
    @param work_dir Folder for the native calls' ``names_<level>.*`` files and exported binary.
    @param definitions Optional precomputed `definition_compacts` table for ``(config_dir, tag, mpl_folder)``.
    @return List of reverse-compilation reports (format `REPORT_FORMAT`), one per entry in ``prepared``.
    @invariant ``prepared`` is non-empty and every written MPL folder passes the editor's checker (asserted).
    """
    assert prepared, "reverse_compile_recovered requires at least one prepared circuit"
    work_dir.mkdir(parents=True, exist_ok=True)
    if definitions is None:
        definitions = definition_compacts(executable, project, config_dir, tag, binary, mpl_folder, work_dir)
    contexts = []
    all_levels = set()
    for circuit, top, out, modules, recovered in prepared:
        out.mkdir(parents=True, exist_ok=True)
        by_name = {item.module.name: item for item in recovered}
        depth, part_level = {}, {}
        for item in recovered:
            callees = [cell.type for variant in item.module.all_elaborations() for cell in variant.cells if cell.type in modules]
            level = 1 + max((depth[c] for c in callees), default=-1)
            if (item.kind == "array" and item.array.witness is not None) or item.kind == "guarded_array":
                part_level[item.module.name], level = level, level + 1
            depth[item.module.name] = level
        all_levels.update(depth.values())
        all_levels.update(part_level.values())
        contexts.append((circuit, top, out, recovered, by_name, depth, part_level))
    levels = sorted(all_levels)
    all_offers = []
    unique_bodies = []
    seen_bodies = set()
    exported = work_dir / "binary"

    def add_offer(design_idx, item, part, body):
        all_offers.append((design_idx, item, part, body))
        if body not in seen_bodies:
            seen_bodies.add(body)
            unique_bodies.append(body)

    for level in levels:
        for design_idx, (_circuit, _top, _out, recovered, by_name, depth, part_level) in enumerate(contexts):
            for item in recovered:
                name = item.module.name
                cell = by_name[item.array.callee] if item.kind == "array" else None
                if part_level.get(name) == level:
                    if item.kind == "guarded_array":
                        for clause_idx, clause in enumerate(item.array.clauses):
                            if not clause.calls:
                                continue
                            index_var, output_pairs, cands = guarded_array_helper_bodies(item.array, clause_idx, by_name)
                            item.array.helpers[clause_idx] = (index_var, output_pairs)
                            for body in cands:
                                add_offer(design_idx, item, ("helper", clause_idx), body)
                    else:
                        for cell_compact in cell_compacts(cell):
                            for forms in typing_forms(item.array):
                                add_offer(design_idx, item, True,
                                          array_body(item.array, cell_compact, cell.module, cell.variables, item.top,
                                                     facts=False, existence=forms))
                if depth[name] != level:
                    continue
                if item.kind == "table":
                    bodies = [table_body(item.module, item.rows, item.variables)]
                elif item.kind == "array" and item.array.witness is not None:
                    bodies = [witness_body(item.array, item.part_compact, item.top)]
                elif item.kind == "array":
                    bodies = [array_body(item.array, cell_compact, cell.module, cell.variables, item.top,
                                         existence=eforms, untyped=uforms)
                              for cell_compact in cell_compacts(cell)
                              for uforms in untyped_forms(item.array)
                              for eforms in typing_forms(item.array)]
                elif item.kind == "guarded_array":
                    bodies = guarded_array_bodies(item.array, item.top, item.helper_compacts)
                elif item.kind == "array_structure":
                    bodies = [structure_body(item.array, by_name, item.top)]
                elif item.kind == "wiring":
                    bodies = [wiring_body(item.array, item.top)]
                else:
                    net = item.netlist
                    witnesses = witness_names(item.module, net, item.variables)
                    texts = {id(a): application_text(a, by_name[a.callee].compact, by_name[a.callee].module,
                                                     by_name[a.callee].variables, item.variables, witnesses)
                             for a in net.applications}
                    bodies = [chain_body(chain_order(net), net, texts, witnesses)]
                for body in bodies:
                    add_offer(design_idx, item, False, body)
        answers = native_names(executable, project, config_dir, tag, binary, unique_bodies, work_dir,
                               f"names_{level}", export=exported if level == levels[-1] else None)
        answer_by_body = dict(zip(unique_bodies, answers))
        # Each module (or part/helper) keeps the best matching form, else its first form.
        chosen = {}
        helper_chosen = {}
        for design_idx, item, part, body in all_offers:
            status, compact = answer_by_body[body]
            if isinstance(part, tuple) and part[0] == "helper":
                clause_idx = part[1]
                key = (design_idx, id(item), clause_idx)
                _, ename, _ = parse_compact(compact)
                rank = 2 if (status == "existing" and not numbered_name(ename)) else 1 if status == "existing" else 0
                if key not in helper_chosen or rank > helper_chosen[key][0]:
                    helper_chosen[key] = (rank, item, clause_idx, compact)
                continue
            if part:
                matches = array_matches(compact, item.top, None, definitions)
            else:
                item.compact = compact
                matches = definition_matches(item, definitions)
            key = (design_idx, id(item), part)
            if key not in chosen or (matches and not chosen[key][5]):
                chosen[key] = (item, part, body, status, compact, matches)
        for _rank, item, clause_idx, compact in helper_chosen.values():
            index_var, output_pairs = item.array.helpers[clause_idx]
            item.helper_compacts[clause_idx] = (index_var, output_pairs, compact)
        for item, part, body, status, compact, matches in chosen.values():
            if part:
                item.part_body, item.part_status, item.part_compact, item.part_matches = body, status, compact, matches
            else:
                item.body, item.status, item.compact, item.matches = body, status, compact, matches
    binary_file = exported / f"GL_binary_{tag}.json"
    assert binary_file.is_file(), f"the native mode wrote no {binary_file}"
    entities = json.loads(binary_file.read_text(encoding="utf-8"))
    return [write_mpl(recovered, entities, mpl_folder, out, circuit, top, tag, binary, binary_file)
            for circuit, top, out, recovered, _by_name, _depth, _part_level in contexts]


def reverse_compile(circuit: Path, top: str, executable: Path, project: Path, config_dir: Path, tag: str,
                    binary: Path | None, mpl_folder: Path, out: Path, source: dict | None = None,
                    definitions: dict | None = None) -> dict:
    """@brief Reverse-compile a circuit: GL binary entities, their names, MPL for the new ones.

    @details First GL names the batch's hardware definitions themselves
    (`definition_compacts`, reused when ``definitions`` is supplied), which
    shows which public names are one entity.  Modules are recovered callees
    first and named level by level via `reverse_compile_recovered`.  Every
    level's call compiles all expressions so far, and the last call exports
    the GL binary (``out/binary``).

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
    @param definitions Optional precomputed `definition_compacts` table for ``(config_dir, tag, mpl_folder)``.
    @return The report (format `REPORT_FORMAT`), also written as ``out/reverse_compilation.json``.
    @invariant The written MPL folder has no problem in the editor's checker (asserted).
    """
    out.mkdir(parents=True, exist_ok=True)
    modules = load_circuit(circuit)
    recovered = recover(modules, top, source)
    kinds = {item.kind for item in recovered}
    uses_lower_div = any(item.kind == "guarded_array" and item.array.uses_lower_div for item in recovered)
    check_named_definitions(mpl_folder, ([WORD_TYPING] if kinds & set(WORD_KINDS) else [])
                            + ([STRICT_ORDER, PREORDER] if kinds & {"wiring", "guarded_array"} else [])
                            + ([LOWER_IN_CLASS] if uses_lower_div else []))
    return reverse_compile_recovered([(circuit, top, out, modules, recovered)], executable, project, config_dir, tag,
                                     binary, mpl_folder, out, definitions=definitions)[0]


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
        interfaces["interfaces"].append(word_interface_entry(mpl_name, item, parameters, given) if item.kind in WORD_KINDS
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
        if item.kind in WORD_KINDS:
            net = item.array
            variable_of = {word.port: word.name for word in net.words}
            modulus_param = getattr(item.source, "modulus", None)
            points = [list(point) for point in sorted(set(zip(item.source.checked, item.source.shifts, item.source.moduli)))] \
                if modulus_param is not None else \
                [list(point) for point in sorted(set(zip(item.source.checked, item.source.shifts)))]
            array = {"cell": net.callee if item.kind == "array" else None, "read_from": READ_FROM[item.kind],
                     "parameter": item.source.parameter, "shift": item.source.shift, "parameters": item.parameters,
                     "cells": item.cells, "cells_checked": sorted(set(item.source.checked)),
                     "shifts_checked": sorted(set(item.source.shifts)),
                     "points_checked": points,
                     "words": [{"name": word.name, "long": word.long, "inner": word.direction == "inner"}
                               for word in sorted(net.words, key=lambda word: word.order)],
                     "facts": [fact_text(fact, variable_of, item.top, "m") for fact in net.facts],
                     "part": None if net.witness is None else {
                         "expression": item.part_body, "status": item.part_status, "compact": item.part_compact,
                         "matches": item.part_matches}}
            if modulus_param is not None:
                array["modulus"] = modulus_param
                array["moduli_checked"] = sorted(set(item.source.moduli))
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
    cell counts Yosys's circuit agreed with it (with a shift amount: each
    count with every shift amount checked, or the pairs checked when not
    every combination was); with an inner word it names what GL holds the
    cells as.

    @param report A `reverse_compile` report of a circuit GL emitted.
    @return (passed, lines): one line per module.
    """
    lines, passed = [], True
    for entry in report["modules"]:
        passed = passed and entry["verified"]
        note = ""
        if entry.get("array"):
            array = entry["array"]
            counts = ", ".join(str(count) for count in array["cells_checked"])
            note = f", read from {array['read_from']}; Yosys's circuit agrees at {counts} cells"
            if array.get("modulus") is not None:
                note += " at (cells, shift, modulus) " + ", ".join(
                    f"({point[0]}, {point[1]}, {point[2]})" for point in array["points_checked"])
            elif array["shift"] is not None:
                shifts = ", ".join(str(shift) for shift in array["shifts_checked"])
                every = len(array["points_checked"]) == len(array["cells_checked"]) * len(array["shifts_checked"])
                note += f", each with the shift amounts {shifts}" if every else \
                    " at (cells, shift amount) " + ", ".join(f"({cells}, {shift})" for cells, shift in array["points_checked"])
            if array["part"]:
                part = array["part"]
                note += f"; its cells are {part['status']} {part['compact']}" \
                        + (f", which is {', '.join(part['matches'])}" if part["matches"] else "")
        if entry["verified"]:
            lines.append(f"{entry['module']}: is GL's {entry['module']} ({entry['compact']}){note}")
        else:
            same = f", which is {', '.join(entry['matches'])}" if entry["matches"] else ""
            lines.append(f"{entry['module']}: is NOT GL's {entry['module']}: GL reads it as {entry['status']} "
                         f"{entry['compact']}{same} (MPL {entry['mpl']}){note}")
    return passed, lines


def folder_batch(folder: Path, top: str | list, directory: Path) -> str:
    """@brief A batch of its own for one or more designs of an MPL folder, written as a config the native mode reads.

    @details The MPL editor's native-check batch (`configurator.compiler.native_check_batch`): the
    folder's first anchor that compiles (in the order of ``interfaces.json``), the requested top MPL(s),
    every MPL they use in turn and the atomic MPLs, generation off; compiled by the run configurator's own
    batch compiler into ``Config<NATIVE_CHECK_TAG>.json`` in ``directory``.  The hardware definitions do not
    depend on the anchor; a batch needs one.

    @param folder The MPL folder.
    @param top One top MPL name or a non-empty list of top MPL names.
    @param directory The config folder to write into (exists).
    @return The batch tag.
    @invariant Every requested top compiles and the folder has an anchor that compiles (asserted).
    """
    tops = [top] if isinstance(top, str) else list(top)
    assert tops, "folder_batch requires at least one top MPL"
    texts, interfaces, _conjectures = mpl_check.read_folder(folder)
    result = mpl_check.check_folder(texts, interfaces)
    for name in tops:
        assert name in result["mpls"] and result["mpls"][name]["ok"], f"{name} does not compile in {folder}"
    anchors = [entry["name"] for entry in interfaces["interfaces"]
               if entry["name"].startswith("Anchor") and entry["name"] in result["mpls"]
               and result["mpls"][entry["name"]]["ok"]]
    assert anchors, f"{folder} has no anchor that compiles"
    batch = batch_compiler.native_check_batch(anchors[0], tops, result, interfaces)
    definitions = {d["name"]: d for d in mpl_check.library(result)}
    config, _report = batch_compiler.compile_batch(batch, interfaces, definitions, str(folder.resolve()), None,
                                                   directory.as_posix())
    tag = batch_compiler.NATIVE_CHECK_TAG
    (directory / f"Config{tag}.json").write_text(model.dumps(config), encoding="utf-8")
    return tag


def design_parameters(design: Path, top: str) -> dict:
    """@brief The parameter values an emitted design's top module is elaborated at.

    @details The hardware compiler writes ``<top>.hw.json`` beside ``<top>.sv``.  A top module of words
    (kind ``array``, ``array_structure``, ``wiring`` or ``guarded_array``, `DESIGN_WORD_KINDS`) has its top
    index as its first parameter, read at `ROUND_TRIP_TOP_INDEX`, a shift amount as its second when it has
    one (key ``shift``), read at `ROUND_TRIP_SHIFT`, and a stride modulus as its third when it has one (key
    ``modulus``), read at `ROUND_TRIP_MODULUS`; any other top, and a design without the JSON file, has no
    parameter.

    @param design The SystemVerilog file.
    @param top Its top module.
    @return Dict parameter name -> value, the top index first; empty for a design of bits.
    """
    description = design.parent / f"{top}.hw.json"
    if not description.is_file():
        return {}
    modules = {module["name"]: module for module in json.loads(description.read_text(encoding="utf-8"))["modules"]}
    assert top in modules, f"{description} has no module {top}"
    module = modules[top]
    if module["kind"] not in DESIGN_WORD_KINDS:
        return {}
    values = {module["parameter"]: ROUND_TRIP_TOP_INDEX}
    if "shift" in module:
        values[module["shift"]] = ROUND_TRIP_SHIFT
    if "modulus" in module:
        values[module["modulus"]] = ROUND_TRIP_MODULUS
    return values


def prepare_round_trip_design(design: Path, top: str, folder: Path, out: Path, suite: Path) -> tuple:
    """@brief Parse, elaborate across the full parameter grid, verify, and recover one emitted design.

    @details Empties and creates ``out``, parses the unelaborated slang
    syntax tree (`source_tree`, `source_arrays`), elaborates Yosys across
    every ``(width, shift, modulus)`` test point and verifies each against
    the source (`check_circuit`), elaborates the primary circuit, recovers
    all reachable modules (`recover`), and validates the folder's named
    definitions (`check_named_definitions`).

    @param design The emitted SystemVerilog file.
    @param top Its top module name.
    @param folder The MPL folder it was compiled from.
    @param out Output folder for slang and Yosys artifacts (emptied first).
    @param suite Path to OSS CAD Suite.
    @return Tuple ``(circuit, top, out, modules, recovered)`` ready for `reverse_compile_recovered`.
    @invariant Raises `Unsupported` when the source or circuit uses an unsupported or malformed construct.
    """
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    source = source_arrays(source_tree(design, out / "source", suite))
    parameters = {}
    if top in source:
        read = source[top]
        modulus_param = getattr(read, "modulus", None)
        shift_default = getattr(read, "shift_default", 0)
        if modulus_param is not None:
            parameters = {read.parameter: ROUND_TRIP_TOP_INDEX,
                          **({read.shift: ROUND_TRIP_SHIFT} if read.shift is not None else {}),
                          modulus_param: ROUND_TRIP_MODULUS}
            for width in (*ROUND_TRIP_WIDTHS, ROUND_TRIP_TOP_INDEX):
                for sh_val, mod_val in ROUND_TRIP_MODULUS_PAIRS:
                    values = {read.parameter: width,
                              **({read.shift: sh_val} if read.shift is not None else {}),
                              modulus_param: mod_val}
                    if values == parameters:
                        continue
                    name = f"circuit_{width}_{sh_val}_{mod_val}"
                    check_circuit(source, load_circuit(circuit_from_sv(design, top, out / name, suite, values)))
        else:
            if read.shift is None:
                shifts = [None]
            elif shift_default > 0:
                shifts = sorted({ROUND_TRIP_SHIFT, *ROUND_TRIP_POSITIVE_SHIFTS})
            else:
                shifts = sorted({ROUND_TRIP_SHIFT, *ROUND_TRIP_SHIFTS})
            parameters = {read.parameter: ROUND_TRIP_TOP_INDEX,
                          **({read.shift: ROUND_TRIP_SHIFT} if read.shift is not None else {})}
            for width in (*ROUND_TRIP_WIDTHS, ROUND_TRIP_TOP_INDEX):
                for value in shifts:
                    values = {read.parameter: width, **({read.shift: value} if value is not None else {})}
                    if values == parameters:
                        continue
                    name = f"circuit_{width}" + ("" if value is None else f"_{value}")
                    check_circuit(source, load_circuit(circuit_from_sv(design, top, out / name, suite, values)))
    circuit = circuit_from_sv(design, top, out / "circuit", suite, parameters)
    modules = load_circuit(circuit)
    recovered = recover(modules, top, source)
    kinds = {item.kind for item in recovered}
    uses_lower_div = any(item.kind == "guarded_array" and item.array.uses_lower_div for item in recovered)
    check_named_definitions(folder, ([WORD_TYPING] if kinds & set(WORD_KINDS) else [])
                            + ([STRICT_ORDER, PREORDER] if kinds & {"wiring", "guarded_array"} else [])
                            + ([LOWER_IN_CLASS] if uses_lower_div else []))
    return circuit, top, out, modules, recovered


def round_trip_design(design: Path, top: str, folder: Path, out: Path, suite: Path,
                      executable: Path | None = None, against: str | None = None,
                      config_dir: Path | None = None, tag: str | None = None,
                      definitions: dict | None = None) -> dict:
    """@brief The round trip of an emitted design: its circuit must come back as the folder's definitions.

    @details The step the hardware compile, external check and full-tree
    verification run after every compile, so both directions are tested each
    time.  Runs `prepare_round_trip_design`, compiles or reuses the folder
    batch (`folder_batch`), names every recovered module through
    `reverse_compile_recovered`, and checks exact identity (`round_trip`).

    @param design The emitted SystemVerilog.
    @param top Its top module (the MPL compiled).
    @param folder The MPL folder it was compiled from.
    @param out The output folder; emptied first.
    @param suite The OSS CAD Suite folder.
    @param executable ``gl_quick.exe``; None for the pipeline's (`run_modes._find_gl_quick_exe`).
    @param against The MPL of the folder whose batch names the circuit; None for the top itself.
    @param config_dir Optional pre-compiled batch config folder shared across designs of one folder.
    @param tag Optional batch tag for ``config_dir``.
    @param definitions Optional precomputed `definition_compacts` table for ``(config_dir, tag, folder)``.
    @return A dict: ``passed``, ``lines``, ``report``.
    """
    if executable is None:
        import run_modes
        executable = Path(run_modes._find_gl_quick_exe())
    try:
        prepared = prepare_round_trip_design(design, top, folder, out, suite)
        if config_dir is None or tag is None:
            config = out / "config"
            config.mkdir()
            tag = folder_batch(folder, against or top, config)
            config_dir = config
        report = reverse_compile_recovered([prepared], executable, PROJECT_ROOT, config_dir, tag, None, folder, out,
                                           definitions=definitions)[0]
    except Unsupported as reason:
        return {"passed": False, "lines": [f"{top}: the round trip cannot read the circuit: {reason}"], "report": None}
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
            if source[arguments.top].shift is not None:
                values[source[arguments.top].shift] = ROUND_TRIP_SHIFT
            if getattr(source[arguments.top], "modulus", None) is not None:
                values[source[arguments.top].modulus] = ROUND_TRIP_MODULUS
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
