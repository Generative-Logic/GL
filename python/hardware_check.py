# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""@brief External check of a compiled hardware design against the theorems GL proved about it.

@details
`gl_quick.exe --compile-hardware` turns MPL definitions into SystemVerilog.
This module checks the emitted file with external hardware tools, against
the very statements GL proved about the definitions, translated by a path
separate from the compiler:

* every proved theorem that applies a module of the design becomes a check
  module: the anchor premise is dropped, the anchor's constants ``i0``,
  ``i1``, ``i2`` read as 0, 1, 2, hardware premises become instances of the
  emitted modules, arithmetic relations (``in3`` with the anchor's ``+`` or
  ``*``, ``in2`` with its successor, ``=``) become 32-bit natural values
  or conditions, membership in the anchor's naturals (``in[x,N]``) holds
  by construction, and helper predicates are unfolded from their MPL bodies;
  the module's output ``ok`` is the theorem's implication;
* SymbiYosys proves ``ok`` for every input (``always_comb assert (ok)``);
* Icarus Verilog runs every input row of the same check module;
* Yosys synthesizes the design into AND, OR and XOR gates, SymbiYosys proves
  that netlist equivalent to the emitted SystemVerilog (a miter), and
  netlistsvg draws the structure and the gate netlist;
* the circuit Yosys makes of the emitted design is reverse-compiled through
  GL's own compiler (`reverse_compiler.round_trip_design`): every module must
  come back as the definition of its own name;
* every truth-table row of the emitted design is flipped once; Icarus shows
  which flips the checks catch, and the reverse compilation of each flipped
  copy must fail.

The tools come from a YosysHQ OSS CAD Suite folder handed to each child
process (`suite_environment`); the machine's PATH is never changed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from configuration_reader import split_mpl_definition
from proof_export.mpl import Atom, Conjunction, Expression, Implication, Negation, map_arguments, parse_mpl, to_mpl

BIT_CONSTANTS = {"i0": 0, "i1": 1}
SYSTEMVERILOG_KEYWORDS = frozenset((
    "always", "always_comb", "always_ff", "always_latch", "and", "assert", "assign", "assume", "begin", "bit",
    "buf", "byte", "case", "casex", "casez", "cell", "class", "config", "const", "cover", "default", "do",
    "edge", "else", "end", "endcase", "endfunction", "endmodule", "endtask", "enum", "for", "force",
    "foreach", "forever", "fork", "function", "generate", "genvar", "if", "initial", "inout", "input",
    "int", "integer", "interface", "join", "localparam", "logic", "longint", "module", "nand", "negedge",
    "nor", "not", "or", "output", "package", "parameter", "posedge", "property", "real", "reg", "repeat",
    "return", "shortint", "signed", "struct", "supply0", "supply1", "task", "time", "tri", "type",
    "typedef", "union", "unique", "unsigned", "var", "void", "wait", "while", "wire", "xnor", "xor"))
MAX_EXHAUSTIVE_INPUTS = 20
# How every Yosys script of the hardware tools turns processes into logic: `proc` without `proc_rom`, so the case of a
# truth table of eight rows (the multiplexer gate) stays logic instead of a read-only memory ($meminit, $memrd_v2) that
# no drawing or truth table reader shows as gates.  The reverse compiler's circuits use the same fragment.
YOSYS_PROCESSES = "proc -norom"
# The kinds of module of words in a `.hw.json`, and what each is called: the check of proved theorems reads modules of
# bits; a module of words is tested by its round trip.
WORD_MODULE_KINDS = {"array": "an array of cells over words", "wiring": "a wiring array over words",
                     "guarded_array": "a guarded array over words",
                     "array_structure": "a structure of arrays over words"}


class UnsupportedTheorem(Exception):
    """@brief A theorem the external check cannot translate, with the reason.

    @details Raised by `CheckBuilder` when a statement uses a construction
    outside the supported fragment (a natural number at a hardware input, an
    existential witness that no relation determines, a universal premise, a
    constant passed to the wrong constant slot).  It is a defined result of
    the translation, reported per theorem, never a crash.
    """


@dataclass(frozen=True)
class HardwareModule:
    """@brief One module of a compiled design, as the external check sees it.

    @details The MPL parameter order with the bit constants, and the
    direction of every port, read from the compiler's ``.hw.json`` and the
    definition's interface line.
    """

    name: str
    parameters: tuple[str, ...]
    directions: dict[str, str]


@dataclass
class Check:
    """@brief One theorem translated into a SystemVerilog check module.

    @details ``inputs`` are the 1-bit ports in declaration order, ``text`` the
    complete module source, ``theorem`` the MPL it was translated from.
    """

    name: str
    theorem: str
    inputs: list[str]
    text: str


@dataclass
class ToolResult:
    """@brief The outcome of one external tool run.

    @details ``status`` is ``pass``, ``fail`` or ``error``; ``detail`` holds the
    tool's verdict line or the counts it reported; ``log`` is the file that
    keeps the complete output.
    """

    status: str
    seconds: float
    detail: str
    log: str


@dataclass
class _Value:
    """@brief What a theorem variable stands for while a check is built.

    @details ``kind`` is ``const`` (``number`` holds it), ``bit`` (a 1-bit
    signal ``signal``), ``nat`` (a 32-bit natural ``signal``), ``anchor``
    (an operation or set of the anchor: ``role`` names it) or ``fresh``
    (bound, not yet determined).
    """

    kind: str
    signal: str = ""
    number: int = 0
    role: str = ""


def read_definition(folder: Path, name: str) -> tuple[list[str], Expression]:
    """@brief Read an MPL definition file into its parameters and its parsed body.

    @details The file's first line is its interface line (invariant I-353);
    the body is parsed by the strict parser after its whitespace is removed.

    @param folder The MPL folder.
    @param name The definition's name; the file is ``<folder>/<name>.mpl``.
    @return A pair (parameter names in slot order, body expression).
    @invariant The file exists and starts with its own interface line (asserted).
    """
    path = folder / f"{name}.mpl"
    assert path.is_file(), f"{name}: no {path}"
    parameters, body = split_mpl_definition(path.read_text(encoding="utf-8"), name)
    return parameters, parse_mpl("".join(body.split()))


def anchor_roles(folder: Path, anchor: str) -> list[_Value]:
    """@brief The meaning of each slot of an anchor, read from its parameter names.

    @details The anchor's own slot names say what a slot is, the convention
    the common notation already reads (``i0`` as 0): ``i<k>`` is the number
    k, ``+`` and ``*`` are addition and multiplication, ``s`` is the
    successor; every other slot (the set ``N``, ``id``) is a named anchor
    object that the check never computes with.

    @param folder The MPL folder holding ``<anchor>.mpl``.
    @param anchor The anchor's name.
    @return One value per slot, in slot order.
    """
    parameters, _ = read_definition(folder, anchor)
    roles = []
    for parameter in parameters:
        number = re.fullmatch(r"i(\d+)", parameter)
        if number:
            roles.append(_Value("const", number=int(number.group(1))))
        elif parameter in ("+", "*"):
            roles.append(_Value("anchor", role=parameter))
        elif parameter == "s":
            roles.append(_Value("anchor", role="successor"))
        else:
            roles.append(_Value("anchor", role=parameter))
    return roles


def load_design(hw_json: Path, folder: Path) -> dict[str, HardwareModule]:
    """@brief Read the modules of a compiled design.

    @details The compiler's ``.hw.json`` gives each module's ports and
    directions; the definition's interface line gives the full parameter
    order with the bit constants, which a theorem's arguments follow.

    @param hw_json The ``<Name>.hw.json`` written by ``--compile-hardware``.
    @param folder The MPL folder the design was compiled from.
    @return Dict module name -> module.
    @invariant The JSON has format ``gl-hardware-1``, every module is a module
        of bits (a truth table or a structure, not a module of words of
        `WORD_MODULE_KINDS`) and its ports are its non-constant parameters in
        order (asserted).
    """
    document = json.loads(hw_json.read_text(encoding="utf-8"))
    assert document["format"] == "gl-hardware-1", f"{hw_json}: format {document['format']!r}"
    design = {}
    for module in document["modules"]:
        assert module["kind"] not in WORD_MODULE_KINDS, \
            (f"{module['name']} is {WORD_MODULE_KINDS.get(module['kind'])}; the check of proved theorems reads modules "
             "of bits, and the round trip is the test of a module of words")
        parameters, _ = read_definition(folder, module["name"])
        ports = [port["name"] for port in module["ports"]]
        assert ports == [p for p in parameters if p not in BIT_CONSTANTS], \
            f"{module['name']}: ports {ports} are not the parameters {parameters} without i0, i1"
        design[module["name"]] = HardwareModule(module["name"], tuple(parameters),
                                                {port["name"]: port["direction"] for port in module["ports"]})
    return design


def existence_chain(expression: Expression) -> tuple[list[str], list[Expression]] | None:
    """@brief Read an existence in MPL's encoding as its witnesses and conjuncts.

    @details ``!(>[w1](P1)(>[w2](P2)...(F)))`` states "there are w1, w2, ... with
    P1, P2, ... and not F"; a final ``F`` of the form ``!(X)`` contributes X.
    The definitions of the HWD ladder (``fullAdder``, ``mac``, ``adderEq``)
    have this shape.

    @param expression An expression.
    @return (witnesses, conjuncts) when the expression is such an existence, else None.
    """
    if not (isinstance(expression, Negation) and isinstance(expression.inner, Implication)):
        return None
    witnesses, conjuncts = [], []
    node = expression.inner
    while isinstance(node, Implication):
        witnesses.extend(node.bound_variables)
        conjuncts.append(node.premise)
        node = node.conclusion
    conjuncts.append(node.inner if isinstance(node, Negation) else Negation(node))
    return witnesses, conjuncts


def propositional(expression: Expression) -> bool:
    """@brief Whether a statement is built from atoms by negation and conjunction alone.

    @details An either-or is one: MPL writes "a or b" as ``!(&!(a)!(b))``.
    Such a statement binds no variable of its own, so its negation is the
    SystemVerilog negation of its condition.

    @param expression The statement.
    @return True without an implication and without an existence in it.
    """
    if isinstance(expression, Negation):
        return propositional(expression.inner)
    if isinstance(expression, Conjunction):
        return all(propositional(part) for part in expression.parts)
    return isinstance(expression, Atom)


def systemverilog_name(prefix: str, variable: str) -> str:
    """@brief A SystemVerilog identifier for a theorem variable.

    @details ``prefix`` plus the variable with every character outside
    ``[A-Za-z0-9_]`` spelled as ``_x<hex>_``, so distinct variables keep
    distinct names.

    @param prefix ``v_`` for signals, ``n_`` for natural values.
    @param variable The MPL variable name (``a``, ``9``, ``u3_t``).
    @return The identifier.
    """
    return prefix + "".join(ch if ch.isalnum() and ch.isascii() or ch == "_" else f"_x{ord(ch):x}_"
                            for ch in variable)


class CheckBuilder:
    """@brief Translates one proved theorem into a check module over a compiled design.

    @details Walks the theorem's implication chain.  A premise either
    determines new values (a hardware instance's outputs, the result of a
    relation whose inputs are known) or is a condition; the conclusion is a
    condition.  The check module computes ``ok = premise conditions ->
    conclusion`` for every input; its inputs are the theorem variables that
    feed hardware inputs without being determined by anything else.
    """

    def __init__(self, folder: Path, design: dict[str, HardwareModule], name: str) -> None:
        """@brief Start an empty check.

        @param folder The MPL folder (helper predicates and the anchor are read from it).
        @param design The compiled design's modules.
        @param name The check module's name.
        @return None.
        """
        self.folder = folder
        self.design = design
        self.name = name
        self.values: dict[str, _Value] = {}
        self.inputs: list[str] = []
        self.wires: list[str] = []
        self.instances: list[str] = []
        self.naturals: list[str] = []
        self.assignments: list[str] = []
        self.unfolded = 0
        self.theorem = ""

    def translate(self, theorem: str) -> Check:
        """@brief Translate a complete theorem.

        @param theorem The theorem's MPL (any whitespace).
        @return The check module.
        @invariant The theorem is an implication whose first premise is its anchor (asserted).
        """
        expression = parse_mpl("".join(theorem.split()))
        assert isinstance(expression, Implication) and isinstance(expression.premise, Atom) \
            and expression.premise.head.startswith("Anchor"), f"{theorem}: not an anchored theorem"
        roles = anchor_roles(self.folder, expression.premise.head)
        assert len(roles) == len(expression.premise.arguments), f"{theorem}: anchor arity"
        self.theorem = to_mpl(expression)
        for variable, role in zip(expression.premise.arguments, roles):
            self.values[variable] = role
        condition = self.walk(expression.conclusion)
        return Check(self.name, to_mpl(expression), [v for v in self.inputs], self.render(condition))

    def walk(self, expression: Expression) -> str:
        """@brief The condition of an implication chain: premises imply the conclusion.

        @param expression An implication or a conclusion.
        @return A SystemVerilog boolean expression.
        """
        if isinstance(expression, Implication):
            for variable in expression.bound_variables:
                self.bind(variable)
            conditions = self.premise(expression.premise)
            conclusion = self.walk(expression.conclusion)
            if not conditions:
                return conclusion
            return f"(!({' && '.join(conditions)}) || {conclusion})"
        return self.claim(expression)

    def bind(self, variable: str) -> None:
        """@brief Declare a bound variable, not yet determined.

        @param variable The variable.
        @return None.
        @invariant A variable is bound once per check (asserted).
        """
        assert variable not in self.values, f"{variable} bound twice"
        self.values[variable] = _Value("fresh")

    def premise(self, expression: Expression) -> list[str]:
        """@brief Take a premise: determine what it determines, return its conditions.

        @param expression The premise.
        @return The conditions it adds (empty when it only determines values).
        """
        if isinstance(expression, Atom):
            return self.premise_atom(expression)
        if isinstance(expression, Conjunction):
            return [condition for part in expression.parts for condition in self.premise(part)]
        chain = existence_chain(expression)
        if chain is not None:
            witnesses, conjuncts = chain
            for witness in witnesses:
                self.bind(witness)
            return [condition for part in conjuncts for condition in self.premise(part)]
        if isinstance(expression, Negation) and propositional(expression.inner):
            return [f"!({self.claim(expression.inner)})"]
        raise UnsupportedTheorem(f"premise {to_mpl(expression)} is not supported")

    def premise_atom(self, atom: Atom) -> list[str]:
        """@brief Take one atomic premise.

        @param atom The premise.
        @return Its conditions.
        """
        if atom.head in self.design:
            return self.instance(atom)
        if self.membership(atom):
            return []
        if self.determines(atom):
            self.determine(atom)
            return []
        if self.relation(atom) is not None:
            return [self.claim(atom)]
        return self.premise(self.unfold(atom))

    def claim(self, expression: Expression) -> str:
        """@brief The condition stating a conclusion.

        @param expression The conclusion.
        @return A SystemVerilog boolean expression.
        """
        if isinstance(expression, Implication):
            return self.walk(expression)
        if isinstance(expression, Conjunction):
            return " && ".join(f"({self.claim(part)})" for part in expression.parts)
        chain = existence_chain(expression)
        if chain is not None:
            return self.existence(*chain)
        if isinstance(expression, Negation):
            if not propositional(expression.inner):
                raise UnsupportedTheorem(f"the negation of a statement with variables of its own, "
                                         f"{to_mpl(expression)}, is not supported")
            return f"!({self.claim(expression.inner)})"
        assert isinstance(expression, Atom)
        if expression.head in self.design:
            conditions = self.instance(expression, claim=True)
            assert conditions, f"{to_mpl(expression)}: a module without outputs"
            return " && ".join(conditions)
        if self.membership(expression):
            self.natural(expression.arguments[0])  # the value must be one the check computes with
            return "1'b1"
        relation = self.relation(expression)
        if relation is None:
            return self.claim(self.unfold(expression))
        left, right, result = relation
        return f"(({left}) == {result})" if right is None else f"(({left} {right}) == {result})"

    def existence(self, witnesses: list[str], conjuncts: list[Expression]) -> str:
        """@brief The condition of an existence whose witnesses its relations determine.

        @details A conjunct that determines a witness from known values does so
        (a total function: "there is t with t = d·w and R(t)" is "R(d·w)");
        the others become conditions once their values are known.

        @param witnesses The existence's witnesses.
        @param conjuncts Its conjuncts.
        @return The condition.
        """
        for witness in witnesses:
            self.bind(witness)
        pending, conditions = list(conjuncts), []
        while pending:
            progress = False
            for part in list(pending):
                if isinstance(part, Atom) and part.head not in self.design and self.determines(part):
                    self.determine(part)
                elif isinstance(part, Atom) and part.head in self.design and self.instance_determines(part):
                    conditions.extend(self.instance(part))
                elif self.known(part):
                    conditions.append(self.claim(part))
                else:
                    continue
                pending.remove(part)
                progress = True
            if not progress:
                raise UnsupportedTheorem(
                    f"no relation determines the witnesses of {', '.join(to_mpl(p) for p in pending)}")
        if len(conditions) == 1:
            return conditions[0]
        return " && ".join(f"({c})" for c in conditions) if conditions else "1'b1"

    def membership(self, atom: Atom) -> bool:
        """@brief Whether an atom states that a value is a natural number.

        @details ``in[x,N]`` with the anchor's set of naturals, the slot the
        anchor names ``N`` (`anchor_roles`). Every value the check computes
        with is a natural number by construction: a bit, a constant or an
        unsigned 32-bit natural. So the statement holds for any known x and
        determines nothing. As a premise it adds no condition (`premise_atom`);
        as a conclusion it is ``1'b1`` once x is known, and unsupported while
        x is undetermined (`claim`). The supplied typing row of the full adder,
        "an xor output is a natural number", has this conclusion.

        @param atom The atom.
        @return True for a membership in the anchor's ``N``, False for any other atom.
        """
        return atom.head == "in" and len(atom.arguments) == 2 and self.role(atom.arguments[1]) == "N"

    def relation(self, atom: Atom) -> tuple[str, str | None, str] | None:
        """@brief Read an arithmetic relation whose values are all known.

        @details ``in3[x,y,z,op]`` with the anchor's ``+`` or ``*``,
        ``in2[x,y,s]`` with its successor, ``=[x,y]``.

        @param atom The atom.
        @return (left operand, "op right operand" or None, result) for a known
            relation, None when the atom is not such a relation.
        """
        if atom.head == "in3" and self.role(atom.arguments[3]) in ("+", "*"):
            x, y, z = atom.arguments[:3]
            return self.natural(x), f"{self.role(atom.arguments[3])} {self.natural(y)}", self.natural(z)
        if atom.head == "in2" and self.role(atom.arguments[2]) == "successor":
            return self.natural(atom.arguments[0]), "+ 32'd1", self.natural(atom.arguments[1])
        if atom.head == "=":
            return self.natural(atom.arguments[0]), None, self.natural(atom.arguments[1])
        return None

    def determines(self, atom: Atom) -> bool:
        """@brief Whether an arithmetic relation determines one undetermined variable.

        @param atom The atom.
        @return True for ``in3``/``in2`` with only the result undetermined, or ``=`` with one side undetermined.
        """
        if atom.head == "in3" and self.role(atom.arguments[3]) in ("+", "*"):
            return self.is_fresh(atom.arguments[2]) and all(self.is_known(a) for a in atom.arguments[:2])
        if atom.head == "in2" and self.role(atom.arguments[2]) == "successor":
            return self.is_fresh(atom.arguments[1]) and self.is_known(atom.arguments[0])
        if atom.head == "=":
            left, right = atom.arguments
            return self.is_fresh(left) != self.is_fresh(right) and (self.is_known(left) or self.is_known(right))
        return False

    def determine(self, atom: Atom) -> None:
        """@brief Make the undetermined variable of a relation a computed natural.

        @param atom A relation for which `determines` holds.
        @return None.
        """
        if atom.head == "=":
            left, right = atom.arguments
            target, source = (left, self.natural(right)) if self.is_fresh(left) else (right, self.natural(left))
            self.natural_value(target, source)
        elif atom.head == "in2":
            self.natural_value(atom.arguments[1], f"{self.natural(atom.arguments[0])} + 32'd1")
        else:
            x, y, z, operation = atom.arguments
            self.natural_value(z, f"{self.natural(x)} {self.role(operation)} {self.natural(y)}")

    def natural_value(self, variable: str, source: str) -> None:
        """@brief Declare a 32-bit natural computed from known values.

        @param variable The variable.
        @param source Its SystemVerilog expression.
        @return None.
        """
        signal = systemverilog_name("n_", variable)
        self.naturals.append(signal)
        self.assignments.append(f"{signal} = {source};")
        self.values[variable] = _Value("nat", signal=signal)

    def instance_determines(self, atom: Atom) -> bool:
        """@brief Whether a hardware application inside an existence has all its inputs known.

        @param atom The application.
        @return True when every input argument is known.
        """
        module = self.design[atom.head]
        return all(self.is_known(argument) for parameter, argument in zip(module.parameters, atom.arguments)
                   if module.directions.get(parameter) == "input")

    def instance(self, atom: Atom, claim: bool = False) -> list[str]:
        """@brief Instantiate a module of the design for a hardware application.

        @details Constant slots must receive the anchor's same constant (0 at
        ``i0``, 1 at ``i1``) and are not connected.  An input receives a
        constant literal, a known bit, or an undetermined variable, which
        becomes an input of the check.  An output determines an undetermined
        variable; an output whose variable is already known gets a wire of its
        own and a condition equating the two.  As a conclusion (``claim``)
        every argument must already be known.

        @param atom The application.
        @param claim True when the application is a conclusion.
        @return The conditions it adds.
        """
        module = self.design[atom.head]
        if len(atom.arguments) != len(module.parameters):
            raise UnsupportedTheorem(f"{to_mpl(atom)}: {module.name} takes {len(module.parameters)} arguments")
        connections, conditions = [], []
        index = len(self.instances) + 1
        for parameter, argument in zip(module.parameters, atom.arguments):
            value = self.values.get(argument)
            if parameter in BIT_CONSTANTS:
                if value is None or value.kind != "const" or value.number != BIT_CONSTANTS[parameter]:
                    raise UnsupportedTheorem(f"{to_mpl(atom)}: slot {parameter} of {module.name} needs the "
                                             f"anchor's {BIT_CONSTANTS[parameter]}, not {argument}")
                continue
            if module.directions[parameter] == "input":
                if claim and self.is_fresh(argument):
                    raise UnsupportedTheorem(f"{to_mpl(atom)}: {argument} is undetermined in a conclusion")
                connections.append(f".{parameter}({self.bit(argument)})")
            elif self.is_fresh(argument) and not claim:
                signal = systemverilog_name("v_", argument)
                self.wires.append(signal)
                self.values[argument] = _Value("bit", signal=signal)
                connections.append(f".{parameter}({signal})")
            else:
                if self.is_fresh(argument):
                    raise UnsupportedTheorem(f"{to_mpl(atom)}: {argument} is undetermined in a conclusion")
                signal = f"w_{index}_{parameter}"
                self.wires.append(signal)
                connections.append(f".{parameter}({signal})")
                conditions.append(f"({{31'd0, {signal}}} == {self.natural(argument)})")
        self.instances.append(f"{module.name} inst_{index} ({', '.join(connections)});")
        return conditions

    def bit(self, variable: str) -> str:
        """@brief The 1-bit signal for a variable at a hardware input.

        @details A constant 0 or 1 is a literal; a known bit is its signal; an
        undetermined variable becomes an input of the check.

        @param variable The variable.
        @return The SystemVerilog expression.
        """
        value = self.values.get(variable)
        if value is None:
            raise UnsupportedTheorem(f"{variable} is not bound")
        if value.kind == "const" and value.number in (0, 1):
            return f"1'b{value.number}"
        if value.kind == "fresh":
            signal = systemverilog_name("v_", variable)
            self.inputs.append(signal)
            self.values[variable] = _Value("bit", signal=signal)
            return signal
        if value.kind == "bit":
            return value.signal
        raise UnsupportedTheorem(f"{variable} ({value.kind}) at a hardware input")

    def natural(self, variable: str) -> str:
        """@brief The 32-bit natural value of a known variable.

        @param variable The variable.
        @return The SystemVerilog expression.
        """
        value = self.values.get(variable)
        if value is None or value.kind == "fresh":
            raise UnsupportedTheorem(f"{variable} is not determined where it is used")
        if value.kind == "const":
            return f"32'd{value.number}"
        if value.kind == "bit":
            return f"{{31'd0, {value.signal}}}"
        if value.kind == "nat":
            return value.signal
        raise UnsupportedTheorem(f"{variable} is the anchor's {value.role}, not a number")

    def role(self, variable: str) -> str:
        """@brief The anchor role of a variable, or an empty string.

        @param variable The variable.
        @return ``+``, ``*``, ``successor``, another slot name, or "".
        """
        value = self.values.get(variable)
        return value.role if value is not None and value.kind == "anchor" else ""

    def is_fresh(self, variable: str) -> bool:
        """@brief Whether a variable is bound and not yet determined.

        @param variable The variable.
        @return True when undetermined.
        """
        value = self.values.get(variable)
        return value is not None and value.kind == "fresh"

    def is_known(self, variable: str) -> bool:
        """@brief Whether a variable has a value the check can compute with.

        @param variable The variable.
        @return True for constants, bits and naturals.
        """
        value = self.values.get(variable)
        return value is not None and value.kind in ("const", "bit", "nat")

    def known(self, expression: Expression) -> bool:
        """@brief Whether every value an expression's atoms use is known or bound inside it.

        @param expression The expression.
        @return True when it can be stated as a condition now.
        """
        inner_bound: set[str] = set()

        def visit(node: Expression) -> bool:
            if isinstance(node, Atom):
                return all(argument in inner_bound or self.is_known(argument)
                           or (argument in self.values and self.values[argument].kind == "anchor")
                           for argument in node.arguments)
            if isinstance(node, Conjunction):
                return all(visit(part) for part in node.parts)
            if isinstance(node, Implication):
                inner_bound.update(node.bound_variables)
                return visit(node.premise) and visit(node.conclusion)
            return visit(node.inner)
        return visit(expression)

    def unfold(self, atom: Atom) -> Expression:
        """@brief Replace a helper predicate by its MPL body.

        @details Parameters take the atom's arguments; every name bound inside
        the body gets the prefix ``u<k>_`` so it cannot meet a theorem variable.

        @param atom An application of a definition of the MPL folder that is not hardware.
        @return The body with the arguments in place.
        """
        path = self.folder / f"{atom.head}.mpl"
        if not path.is_file():
            raise UnsupportedTheorem(f"{to_mpl(atom)}: {atom.head} is neither hardware, arithmetic nor a definition "
                                     f"of the MPL folder")
        parameters, body = read_definition(self.folder, atom.head)
        assert len(parameters) == len(atom.arguments), f"{to_mpl(atom)}: arity of {atom.head}"
        self.unfolded += 1
        mapping = dict(zip(parameters, atom.arguments))
        prefix = f"u{self.unfolded}_"
        return map_arguments(body, lambda name: mapping.get(name, prefix + name))

    def render(self, condition: str) -> str:
        """@brief The complete check module.

        @param condition The theorem's condition.
        @return SystemVerilog source.
        """
        ports = [f"    input  logic {signal}," for signal in self.inputs] + ["    output logic ok"]
        lines = ["// Check of a theorem GL proved, written by python/hardware_check.py; do not edit.",
                 f"// {self.theorem}", f"module {self.name} (", *ports, ");"]
        lines += [f"    logic {signal};" for signal in self.wires]
        lines += [f"    {instance}" for instance in self.instances]
        lines += [f"    logic [31:0] {signal};" for signal in self.naturals]
        lines += ["    always_comb begin", *[f"        {a}" for a in self.assignments],
                  f"        ok = {condition};", "    end", "`ifdef FORMAL", "    always_comb assert (ok);",
                  "`endif", "endmodule"]
        return "\n".join(lines) + "\n"


def uses_design(theorem: str, design: dict[str, HardwareModule]) -> bool:
    """@brief Whether a theorem applies a module of the design.

    @param theorem The theorem's MPL.
    @param design The design's modules.
    @return True when one of its atoms is a design module.
    """
    return any(re.search(rf"\({re.escape(name)}\[", theorem) for name in design)


def translate(theorems: list[str], folder: Path, design: dict[str, HardwareModule]) \
        -> list[tuple[str, Check | None, str]]:
    """@brief Translate every theorem that applies the design.

    @param theorems Proved theorems, one MPL each.
    @param folder The MPL folder.
    @param design The design's modules.
    @return One (theorem, check or None, reason) per theorem that applies the design, in order.
    """
    results = []
    for theorem in theorems:
        if not uses_design(theorem, design):
            continue
        builder = CheckBuilder(folder, design, f"hwd_check_{len(results) + 1}")
        try:
            results.append((theorem, builder.translate(theorem), ""))
        except UnsupportedTheorem as reason:
            results.append((theorem, None, str(reason)))
    return results


def suite_environment(suite: Path) -> dict[str, str]:
    """@brief The environment a child process needs to run the OSS CAD Suite's tools.

    @details What the suite's ``environment.ps1`` sets, for the child only:
    ``YOSYSHQ_ROOT``, its ``bin`` and ``lib`` folders first on PATH, and its
    Python for the script launchers.

    @param suite The suite's folder.
    @return The child environment.
    @invariant The folder holds the suite's ``bin`` (asserted).
    """
    assert (suite / "bin").is_dir(), f"{suite}: not an OSS CAD Suite folder (no bin)"
    environment = dict(os.environ)
    environment["YOSYSHQ_ROOT"] = str(suite)
    environment["PATH"] = os.pathsep.join([str(suite / "bin"), str(suite / "lib"), environment.get("PATH", "")])
    python = suite / "lib" / ("python3.exe" if os.name == "nt" else "python3")
    environment["PYTHON_EXECUTABLE"] = str(python)
    return environment


def tool(suite: Path, name: str) -> str:
    """@brief The absolute path of one of the suite's programs.

    @param suite The suite's folder.
    @param name ``yosys``, ``sby``, ``iverilog``, ``vvp`` or ``slang``.
    @return The path.
    @invariant The program exists (asserted).
    """
    path = suite / "bin" / (f"{name}.exe" if os.name == "nt" else name)
    assert path.is_file(), f"{path}: missing from the OSS CAD Suite"
    return str(path)


def run_tool(command: list[str], work: Path, environment: dict[str, str], log_name: str) -> tuple[int, str, float]:
    """@brief Run one external tool in a folder, keeping its whole output in a log file.

    @param command The command.
    @param work The working folder.
    @param environment The child environment.
    @param log_name The log file's name in ``work``.
    @return (exit code, output, seconds).
    """
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=work, env=environment, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
    output = completed.stdout + completed.stderr
    (work / log_name).write_text(output, encoding="utf-8")
    return completed.returncode, output, time.perf_counter() - started


def symbiyosys(files: list[Path], top: str, script: list[str], work: Path, suite: Path, name: str) -> ToolResult:
    """@brief Prove a design's assertions with SymbiYosys (k-induction, Yices).

    @details The files' processes run as `YOSYS_PROCESSES` before ``prep``, as
    in the drawings: ``prep``'s own ``proc`` makes a truth table of eight or
    more rows a read-only memory, whose contents the induction step does not
    know, and the job then ends undecided on a true statement.

    @param files The SystemVerilog files.
    @param top The top module.
    @param script The Yosys script lines; empty for ``read -formal`` of the files, their processes and ``prep -top``.
    @param work The working folder.
    @param suite The OSS CAD Suite folder.
    @param name The job's name.
    @return ``pass`` on a proof, ``fail`` on a counterexample, ``error`` otherwise.
    """
    lines = script or [f"read -formal {' '.join(f.name for f in files)}", f"hierarchy -top {top}", YOSYS_PROCESSES,
                       f"prep -top {top}"]
    config = ["[options]", "mode prove", "", "[engines]", "smtbmc yices", "", "[script]", *lines, "",
              "[files]", *[str(f) for f in files], ""]
    (work / f"{name}.sby").write_text("\n".join(config), encoding="utf-8")
    code, output, seconds = run_tool([tool(suite, "sby"), "-f", f"{name}.sby"], work, suite_environment(suite),
                                     f"{name}.sby.log")
    verdict = re.search(r"DONE \((PASS|FAIL|ERROR|UNKNOWN|TIMEOUT)[^)]*\)", output)
    status = {"PASS": "pass", "FAIL": "fail"}.get(verdict.group(1) if verdict else "", "error")
    return ToolResult(status, round(seconds, 2), verdict.group(0) if verdict else f"exit {code}",
                      str(work / f"{name}.sby.log"))


def icarus(design: Path, check: Check, work: Path, suite: Path) -> ToolResult:
    """@brief Run a check module on every input row with Icarus Verilog.

    @param design The emitted SystemVerilog.
    @param check The check.
    @param work The working folder (the check's source is written there).
    @param suite The OSS CAD Suite folder.
    @return ``pass`` when ``ok`` holds on every row, ``fail`` with the failing rows' count otherwise.
    @invariant The check has at most `MAX_EXHAUSTIVE_INPUTS` inputs (asserted).
    """
    count = len(check.inputs)
    assert count <= MAX_EXHAUSTIVE_INPUTS, f"{check.name}: {count} inputs are too many to enumerate"
    connections = ", ".join(f".{signal}(inputs[{i}])" for i, signal in enumerate(check.inputs))
    bench = "\n".join([
        f"module {check.name}_bench;",
        f"    logic [{max(count, 1) - 1}:0] inputs;", "    logic ok;", "    integer failures;",
        f"    {check.name} dut ({connections}{', ' if connections else ''}.ok(ok));",
        "    initial begin", "        failures = 0;",
        f"        for (int i = 0; i < {2 ** count}; i++) begin",
        f"            inputs = i[{max(count, 1) - 1}:0];", "            #1;",
        "            if (ok !== 1'b1) begin", "                failures = failures + 1;",
        "                $display(\"FAIL %b\", inputs);", "            end", "        end",
        f"        $display(\"RESULT {2 ** count} %0d\", failures);", "        $finish;", "    end",
        "endmodule", ""])
    source = work / f"{check.name}.sv"
    source.write_text(check.text, encoding="utf-8")
    (work / f"{check.name}_bench.sv").write_text(bench, encoding="utf-8")
    environment = suite_environment(suite)
    compiled = f"{check.name}.vvp"
    code, output, first = run_tool([tool(suite, "iverilog"), "-g2012", "-o", compiled, str(design), source.name,
                                    f"{check.name}_bench.sv"], work, environment, f"{check.name}.iverilog.log")
    if code != 0:
        return ToolResult("error", round(first, 2), f"iverilog exit {code}", str(work / f"{check.name}.iverilog.log"))
    code, output, second = run_tool([tool(suite, "vvp"), "-n", compiled], work, environment,
                                    f"{check.name}.vvp.log")
    result = re.search(r"RESULT (\d+) (\d+)", output)
    if code != 0 or result is None:
        return ToolResult("error", round(first + second, 2), f"vvp exit {code}", str(work / f"{check.name}.vvp.log"))
    rows, failures = int(result.group(1)), int(result.group(2))
    return ToolResult("pass" if failures == 0 else "fail", round(first + second, 2),
                      f"{rows} rows, {failures} failing", str(work / f"{check.name}.vvp.log"))


def synthesize(design: Path, top: str, work: Path, suite: Path, parameters: dict | None = None) -> dict[str, str]:
    """@brief Yosys views of the design: its structure, and a netlist of AND, OR and XOR gates.

    @details The structure keeps the hierarchy (one box per instance, as the
    MPL wrote it); the gate netlist is flattened and mapped by ABC.  Both are
    written as Yosys JSON for netlistsvg; the gate netlist also as Verilog
    for the equivalence check.  Flattening leaves one empty `$scopeinfo` cell
    per former instance (Yosys 0.71), which netlistsvg would draw as an empty
    box named after the instance; they carry no logic and are deleted before
    the gate netlist is written.  The structure turns processes into logic
    with `YOSYS_PROCESSES`, as the reverse compiler's circuits do, so the
    truth table of eight rows is drawn as gates, not as a read-only memory.
    A top with parameters (a module of words' top index and shift amount)
    is elaborated at the given values in both views.

    @param design The emitted SystemVerilog.
    @param top Its top module.
    @param work The working folder.
    @param suite The OSS CAD Suite folder.
    @param parameters Dict parameter name -> integer value of the top module, or None.
    @return Paths: ``structure_json``, ``gates_json``, ``gates_verilog``, ``gates_stat``.
    @invariant The design lies in ``work`` and Yosys succeeds on it (asserted).
    """
    assert design.parent == work, f"{design} must lie in {work}"
    environment = suite_environment(suite)
    values = "".join(f" -chparam {name} {int(value)}" for name, value in (parameters or {}).items())
    script = (f"read_verilog -sv {design.name}; hierarchy -top {top}{values}; {YOSYS_PROCESSES}; opt_clean; "
              f"write_json structure.json; "
              f"design -reset; read_verilog -sv {design.name}; hierarchy -check -top {top}{values}; synth -flatten; "
              f"abc -g AND,OR,XOR; "
              f"opt_clean; delete t:$scopeinfo; write_verilog -noattr gates.v; write_json gates.json; "
              f"tee -o gates_stat.txt stat")
    code, _, _ = run_tool([tool(suite, "yosys"), "-q", "-p", script], work, environment, "yosys.log")
    assert code == 0, f"yosys failed on {design}; see {work / 'yosys.log'}"
    return {"structure_json": str(work / "structure.json"), "gates_json": str(work / "gates.json"),
            "gates_verilog": str(work / "gates.v"), "gates_stat": str(work / "gates_stat.txt")}


def equivalence(design: Path, gates: Path, top: str, work: Path, suite: Path, name: str = "equivalence") -> ToolResult:
    """@brief Prove a gate netlist equivalent to the emitted SystemVerilog (SymbiYosys miter).

    @param design The emitted SystemVerilog (the reference).
    @param gates The netlist's Verilog.
    @param top The top module of both.
    @param work The working folder.
    @param suite The OSS CAD Suite folder.
    @param name The job's name.
    @return The SymbiYosys result.
    """
    script = [f"read_verilog -sv {design.name}", f"hierarchy -top {top}", YOSYS_PROCESSES,
              f"prep -flatten -top {top}", f"rename {top} gold",
              "design -stash gold", f"read_verilog {gates.name}", f"prep -flatten -top {top}",
              f"rename {top} gate", "design -stash gate", "design -copy-from gold -as gold gold",
              "design -copy-from gate -as gate gate", "miter -equiv -flatten -make_assert gold gate miter",
              "hierarchy -top miter"]
    return symbiyosys([design, gates], "miter", script, work, suite, name)


def drawing_order(netlist: dict) -> dict:
    """@brief A Yosys JSON netlist with its cells in the order that lists every word's bits upwards in a drawing.

    @details netlistsvg draws a word that feeds single bits to several cells
    through one split and lists the split's outputs in the order the cells
    read them, cell by cell in the order of the netlist.  ABC writes the gate
    netlist's cells in no index order, so the gate drawing of the ripple carry
    listed the bits of A and B as 2, 1, 3, 0.  Here the cells of every module
    are sorted, stably, by the lowest and then the highest position of a bit
    they read from a word (a port of the module with more than one bit), the
    position counted from bit 0 as the split counts it; a cell that reads no
    bit of a word follows them in its own order.  A cell that reads bits of
    one index only (every cell of an array of cells, every gate of its gate
    netlist) is then listed in index order.  The cells' contents, the ports
    and the nets stay as they are: the drawn circuit is the same.

    @param netlist A Yosys JSON netlist (`write_json`).
    @return A copy whose modules list their cells in that order.
    """
    ordered = json.loads(json.dumps(netlist))
    for module in ordered["modules"].values():
        positions = {}
        for port in module["ports"].values():
            if len(port["bits"]) > 1:
                for position, bit in enumerate(port["bits"]):
                    positions.setdefault(bit, position)
        unread = (len(positions), len(positions))

        def key(entry, positions=positions, unread=unread):
            cell = entry[1]
            read = [positions[bit] for name, connection in cell["connections"].items()
                    if cell["port_directions"][name] == "input" for bit in connection if bit in positions]
            return (min(read), max(read)) if read else unread
        module["cells"] = dict(sorted(module["cells"].items(), key=key))
    return ordered


def draw(netlist_json: Path, svg: Path) -> None:
    """@brief Draw a Yosys JSON netlist with netlistsvg, every word's bits listed upwards.

    @details netlistsvg draws `<svg stem>_drawn.json` beside the drawing:
    the netlist with its cells in drawing order (`drawing_order`), so the
    splits and joins of a word list its bits 0, 1, 2, ... from the top.

    @param netlist_json The netlist.
    @param svg The drawing to write.
    @return None.
    @invariant netlistsvg is installed and succeeds (asserted).
    """
    program = shutil.which("netlistsvg")
    assert program is not None, "netlistsvg is not installed (npm install -g netlistsvg)"
    drawn = svg.with_name(f"{svg.stem}_drawn.json")
    drawn.write_text(json.dumps(drawing_order(json.loads(netlist_json.read_text(encoding="utf-8")))), encoding="utf-8")
    completed = subprocess.run([program, str(drawn), "-o", str(svg)], capture_output=True, text=True)
    assert completed.returncode == 0 and svg.is_file(), f"netlistsvg failed: {completed.stderr}"


def truth_table_mutants(source: str) -> list[tuple[str, str]]:
    """@brief Every copy of the emitted design with one truth-table output bit flipped.

    @param source The emitted SystemVerilog.
    @return (label, mutated source) pairs, one per output assignment of every case item.
    """
    lines = source.split("\n")
    mutants, module = [], ""
    for number, line in enumerate(lines):
        header = re.match(r"\s*module (\w+)", line)
        if header:
            module = header.group(1)
        item = re.match(r"(\s*\d+'b([01]+):\s*)(.*)$", line)
        if not item:
            continue
        for assignment in re.finditer(r"(\w+) = 1'b([01])", item.group(3)):
            flipped = "1" if assignment.group(2) == "0" else "0"
            start = len(item.group(1)) + assignment.start(2)
            mutated = lines[:number] + [line[:start] + flipped + line[start + 1:]] + lines[number + 1:]
            mutants.append((f"{module} row {item.group(2)}: {assignment.group(1)} = {flipped}", "\n".join(mutated)))
    return mutants


def check_design(design: Path, hw_json: Path, folder: Path, theorems: list[str], out: Path, suite: Path) -> dict:
    """@brief Check a compiled design against the theorems GL proved, with external tools.

    @details Writes every check module, its SymbiYosys job, its Icarus bench,
    the structure and gate drawings, the equivalence job, the reverse
    compilation of the design (``reverse/``, `reverse_compiler.round_trip_design`),
    the mutant runs (each also reverse-compiled) and ``hardware_check.json``
    (the report) into ``out``.

    @param design The emitted SystemVerilog.
    @param hw_json The compiler's design description.
    @param folder The MPL folder the design was compiled from.
    @param theorems The proved theorems (only those applying the design are checked).
    @param out The output folder (created).
    @param suite The OSS CAD Suite folder.
    @return The report.
    """
    out.mkdir(parents=True, exist_ok=True)
    modules = load_design(hw_json, folder)
    top = json.loads(hw_json.read_text(encoding="utf-8"))["top"]
    shutil.copyfile(design, out / design.name)
    local = out / design.name
    report: dict = {"format": "gl-hardware-check-1", "design": str(design), "top": top, "theorems": []}
    checks = []
    for theorem, check, reason in translate(theorems, folder, modules):
        entry = {"theorem": theorem}
        if check is None:
            entry.update({"status": "unsupported", "reason": reason})
        else:
            (out / f"{check.name}.sv").write_text(check.text, encoding="utf-8")
            formal = symbiyosys([local, out / f"{check.name}.sv"], check.name, [], out, suite, check.name)
            simulation = icarus(local, check, out, suite)
            entry.update({"check": check.name, "inputs": len(check.inputs), "symbiyosys": formal.__dict__,
                          "icarus": simulation.__dict__})
            checks.append(check)
        report["theorems"].append(entry)
    views = synthesize(local, top, out, suite)
    draw(Path(views["structure_json"]), out / "structure.svg")
    draw(Path(views["gates_json"]), out / "gates.svg")
    report["views"] = {**views, "structure_svg": str(out / "structure.svg"), "gates_svg": str(out / "gates.svg")}
    report["equivalence"] = equivalence(local, Path(views["gates_verilog"]), top, out, suite).__dict__
    from reverse_compiler import round_trip_design
    report["round_trip"] = round_trip_design(local, top, folder, out / "reverse", suite)
    mutants = []
    source = local.read_text(encoding="utf-8")
    for index, (label, text) in enumerate(truth_table_mutants(source), start=1):
        mutant_folder = out / f"mutant_{index}"
        mutant_folder.mkdir(exist_ok=True)
        (mutant_folder / design.name).write_text(text, encoding="utf-8")
        caught_by = next((check.name for check in checks
                          if icarus(mutant_folder / design.name, check, mutant_folder, suite).status != "pass"), "")
        reverse = round_trip_design(mutant_folder / design.name, top, folder, mutant_folder / "reverse", suite)
        mutants.append({"mutant": label, "caught_by": caught_by, "reverse_caught": not reverse["passed"]})
    report["mutants"] = mutants
    (out / "hardware_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def summary(report: dict) -> tuple[list[str], bool]:
    """@brief Human-readable lines of a report and whether everything passed.

    @details A theorem the translation cannot state on single bits (one about
    another circuit's gates, say) is not checked: it is listed with its reason
    and counted, and it decides nothing.  What the checked theorems must cover
    is measured by the mutants: each has to be caught by one of them.  Mutants
    flip truth tables and not wires, so one checked theorem at least has to
    apply the design's top module itself.

    @param report A report of `check_design`.
    @return (lines, passed): passed means a theorem about the top module was checked, every checked theorem passes both tools,
        the netlist is equivalent, the design's circuit reverse-compiles to the
        definitions of its own names, and every mutant is caught by a theorem and by reverse compilation.
    """
    lines, passed, checked, about_top = [], True, 0, 0
    for entry in report["theorems"]:
        if entry.get("status") == "unsupported":
            lines.append(f"not checked: {entry['reason']}")
            continue
        checked += 1
        about_top += uses_design(entry["theorem"], {report["top"]: None})
        formal, simulation = entry["symbiyosys"]["status"], entry["icarus"]["status"]
        lines.append(f"{entry['check']}: SymbiYosys {formal}, Icarus {simulation} ({entry['icarus']['detail']})")
        passed = passed and formal == "pass" and simulation == "pass"
    lines.append(f"theorems checked: {checked} of {len(report['theorems'])}, {about_top} of them about {report['top']}")
    passed = passed and about_top > 0
    lines.append(f"netlist equivalence: {report['equivalence']['status']}")
    passed = passed and report["equivalence"]["status"] == "pass"
    trip = report["round_trip"]
    lines.append("reverse compilation: " + ("every module comes back as itself" if trip["passed"] else
                                            "FAIL — " + "; ".join(trip["lines"])))
    passed = passed and trip["passed"]
    caught = sum(1 for mutant in report["mutants"] if mutant["caught_by"])
    lines.append(f"flipped truth-table rows caught: {caught} of {len(report['mutants'])}")
    reversed_ = sum(1 for mutant in report["mutants"] if mutant["reverse_caught"])
    lines.append(f"flipped truth-table rows caught by reverse compilation: {reversed_} of {len(report['mutants'])}")
    passed = passed and caught == len(report["mutants"]) and reversed_ == len(report["mutants"])
    return lines, passed


def main(argv: list[str] | None = None) -> int:
    """@brief Command line: check a compiled design against proved theorems.

    @param argv Arguments (default: the process's).
    @return 0 when everything passed, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0].replace("@brief ", ""))
    parser.add_argument("--sv", required=True, help="the SystemVerilog written by gl_quick.exe --compile-hardware")
    parser.add_argument("--hw", required=True, help="its .hw.json")
    parser.add_argument("--mpl-folder", required=True, help="the MPL folder the design was compiled from")
    parser.add_argument("--theorems", required=True, help="proved theorems, one MPL per line")
    parser.add_argument("--out", required=True, help="the output folder")
    parser.add_argument("--suite", default=os.environ.get("GL_OSS_CAD_SUITE"),
                        help="the OSS CAD Suite folder (default: GL_OSS_CAD_SUITE)")
    arguments = parser.parse_args(argv)
    assert arguments.suite, "no OSS CAD Suite folder: pass --suite or set GL_OSS_CAD_SUITE"
    theorems = [line.strip() for line in Path(arguments.theorems).read_text(encoding="utf-8").splitlines()
                if line.strip()]
    report = check_design(Path(arguments.sv).resolve(), Path(arguments.hw).resolve(),
                          Path(arguments.mpl_folder).resolve(), theorems, Path(arguments.out).resolve(),
                          Path(arguments.suite))
    lines, passed = summary(report)
    print("\n".join(lines))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
