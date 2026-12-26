# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The MPL editor's Compile: a check of every MPL of a folder before any run.

An MPL folder holds definition files `<Name>.mpl` and `interfaces.json`.
The check reads the folder as the editor holds it (unsaved texts included)
and lists every problem with its MPL, line and column, so the page can show
it under the editor and jump to it:

* the file name and the interface line `(Name[a,b]) :=` on line 1, read by
  `configuration_reader.split_mpl_definition`, the pipeline's own reader;
* brackets and the grammar of `docs/agentic_swdd/03_mpl.md` (a conjunction
  joins exactly two expressions, an implication holds one premise and one
  conclusion, negation is a prefix);
* names: an MPL uses only the atomic MPLs and the MPLs of its folder, with
  the arity of their interface lines, and no MPL uses itself, directly or
  through others;
* variables: every argument is a parameter of the interface line or bound by
  an enclosing implication, every bound variable occurs in its premise, an
  existence `!(>[x] ...)` binds one witness, no name is bound twice, and
  every parameter is used;
* `interfaces.json`: one interface per MPL, naming the slots of its interface
  line, with known slot types and roles and at most one output;
* slot types: each parameter's type follows from the slots it fills in the
  body — the atomic MPLs fix the types of their slots, every MPL of the
  folder passes on the types of its own — so a parameter that fills slots of
  two types is a problem, and so is a type in `interfaces.json` that differs
  from the computed one.  The editor's Save writes the computed types
  (`with_computed_types`); nobody chooses them;
* the notation: every MPL says how it reads in common notation (its
  `notation` in `interfaces.json`, `configurator/notation.py`); one without
  a notation, or with a template that does not read, is a problem, and every
  definition that compiles is read in common notation with its quantifiers;
* supplied conjectures: a file `<name>.conjectures` of the folder holds
  conjectures a batch is given, written with named variables (`_conjectures`):
  every row is checked like a body, binds every variable and starts with its
  batch's anchor; past the anchor it may take any form a body may take (an
  AND or OR conclusion, an existence premise or conclusion); each is
  numbered for the pipeline and read in common notation.

A body the check accepts is also parsed by `proof_export.mpl.parse_mpl`, the
proof processor's parser, so the editor never accepts what the pipeline's
readers reject.  The native compiler stays the final authority when a batch
compiles the definitions.
"""

import copy
import re
from pathlib import Path

import preferred_names
from configuration_reader import _MPL_INTERFACE_LINE, split_mpl_definition
from configurator import catalog
from configurator import model
from configurator import notation
from proof_export.mpl import parse_mpl

INTERFACES_LABEL = "interfaces.json"
# The ending of a supplied-conjectures file of an MPL folder, and of its label in problems and editor tabs.
CONJECTURES_SUFFIX = ".conjectures"
_MPL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HEAD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|=")
_VARIABLE = re.compile(r"[A-Za-z0-9_]+|[+*]")
# Names the native compiler gives the definitions it builds (or<N>, existence<N>, ...).
_COMPILER_NAME = re.compile(r"^(or|and|existence|implication)[0-9]+$")
# Prefixes of the prover's internal variables (03_mpl.md, Variable conventions).
_RESERVED_PREFIXES = ("u_", "it_", "int_", "repl_lev_")
_ROLES = ("", "input", "output")
_TYPE_NAMES = {label: name for label, name, _help in catalog.VALUE_TYPES}


def _a(label):
    """@brief A slot type in words with its article ("a number"); an unknown label as it is written."""
    name = _TYPE_NAMES.get(label, label)
    return ("an " if name[:1] in "aeiou" else "a ") + name


def valid_name(name):
    """@brief Whether a name can name an MPL file: an identifier that is neither atomic nor a compiler name.

    @param name A proposed MPL name.
    @return True when the name is allowed.
    """
    return bool(_MPL_NAME.match(name)) and name not in model.ATOMIC_NAMES and not _COMPILER_NAME.match(name)


def valid_conjectures_name(name):
    """@brief Whether a name can name a conjectures file `<name>.conjectures`: letters, digits and _, not starting with a digit.

    @param name A proposed name, without the ending.
    @return True when the name is allowed.
    """
    return bool(_MPL_NAME.match(name))


class _Syntax(Exception):
    """A grammar error at a position of the canonical body."""

    def __init__(self, index, message):
        super().__init__(message)
        self.index = index
        self.message = message


class _Atom:
    def __init__(self, head, head_index, arguments, index):
        self.head, self.head_index, self.arguments, self.index = head, head_index, arguments, index


class _Conjunction:
    def __init__(self, left, right, index):
        self.left, self.right, self.index = left, right, index


class _Implication:
    def __init__(self, bound, premise, conclusion, index):
        self.bound, self.premise, self.conclusion, self.index = bound, premise, conclusion, index


class _Negation:
    def __init__(self, inner, index):
        self.inner, self.index = inner, index


def canonical(text, first_line):
    """@brief Strip the whitespace of a part of a definition file, keeping each kept character's position.

    @details
    The compiler strips all whitespace of a definition before parsing it, so
    `(in [x, N])` reads as `(in[x,N])`; the check reads the same canonical
    text and reports positions in the file as written.

    @param text The complete file text (lines separated by "\n").
    @param first_line True for the interface line (line 1), False for the body (lines 2 and later).
    @return A pair (canonical string, list of (line, column) per character, both 1-based).
    """
    kept, where = [], []
    line, column = 1, 0
    for character in text:
        if character == "\n":
            line, column = line + 1, 0
            if first_line:
                break
            continue
        column += 1
        if (line == 1) != first_line or character.isspace():
            continue
        kept.append(character)
        where.append((line, column))
    return "".join(kept), where


class _Parser:
    """Recursive descent over a canonical body, following the grammar of 03_mpl.md."""

    def __init__(self, text):
        self.s = text

    def at(self, index, token):
        return self.s.startswith(token, index)

    def expect(self, index, token, message):
        if not self.at(index, token):
            raise _Syntax(index, message)
        return index + len(token)

    def expression(self, index):
        if index >= len(self.s):
            raise _Syntax(index, "the definition ends where an expression is expected")
        if self.s[index] == "!":
            inner, end = self.expression(index + 1)
            return _Negation(inner, index), end
        if self.s[index] != "(":
            raise _Syntax(index, f"expected an expression, which starts with ( or !, but found {self.s[index]!r}")
        if self.at(index, "(&"):
            left, end = self.expression(index + 2)
            right, end = self.expression(end)
            if end < len(self.s) and self.s[end] in "(!":
                raise _Syntax(end, "a conjunction (& ...) joins exactly two expressions; nest a further (& ...) for a third")
            return _Conjunction(left, right, index), self.expect(end, ")", "expected ) to close the conjunction")
        if self.at(index, "(>"):
            bound, end = self.names(self.expect(index + 2, "[", "an implication starts with (>[ followed by its bound variables"))
            premise, end = self.expression(end)
            conclusion, end = self.expression(end)
            if end < len(self.s) and self.s[end] in "(!":
                raise _Syntax(end, "an implication (>[...] premise conclusion) holds exactly one premise and one conclusion; "
                                   "nest a further (>[] ...) for another premise")
            return _Implication(bound, premise, conclusion, index), self.expect(end, ")", "expected ) to close the implication")
        match = _HEAD.match(self.s, index + 1)
        if not match and self.at(index + 1, "!"):
            raise _Syntax(index, "a negation is a prefix, !(...), with no bracket around it: write !(...) instead of (!(...))")
        if not match and self.at(index + 1, "("):
            raise _Syntax(index, "a bracket around an expression is not MPL: ( opens an MPL name with its arguments, (& or (>[")
        if not match:
            raise _Syntax(index + 1, "expected an MPL name after (")
        arguments, end = self.names(self.expect(match.end(), "[", f"expected [ after the MPL name {match.group()}"))
        return _Atom(match.group(), index + 1, arguments, index), \
            self.expect(end, ")", f"expected ) after the arguments of {match.group()}")

    def names(self, index):
        """Read a comma-separated list of variable names up to "]"; return [(name, index)] and the index after "]"."""
        found = []
        if self.at(index, "]"):
            return found, index + 1
        while True:
            match = _VARIABLE.match(self.s, index)
            if not match:
                raise _Syntax(index, "expected a variable name: letters, digits and _, or + or *")
            found.append((match.group(), index))
            index = match.end()
            if self.at(index, "]"):
                return found, index + 1
            index = self.expect(index, ",", "expected , or ] after a variable name")


def _brackets(text, where):
    """@brief Positions of unmatched brackets in a canonical body, as (index, message) pairs."""
    stack, found = [], []
    pairs = {")": "(", "]": "["}
    for index, character in enumerate(text):
        if character in "([":
            stack.append((character, index))
        elif character in ")]":
            if stack and stack[-1][0] == pairs[character]:
                stack.pop()
            elif stack:
                opened, at = stack[-1]
                found.append((index, f"this {character} does not close the {opened} of line {where[at][0]}, "
                                     f"column {where[at][1]}"))
                return found
            else:
                found.append((index, f"this {character} closes nothing"))
                return found
    found += [(at, f"this {opened} is never closed") for opened, at in stack]
    return found


def _position(where, index):
    """@brief The (line, column) of a canonical index; one past the last character for the end."""
    if index < len(where):
        return where[index]
    if not where:
        return (2, 1)
    line, column = where[-1]
    return (line, column + 1)


def _problem(mpl, position, message, related=None):
    line, column = position if position else (None, None)
    return {"mpl": mpl, "line": line, "column": column, "message": message, "related": related}


def _interface(name, text, problems):
    """@brief Check the file name and line 1 of one MPL.

    @return The parameter list with each parameter's position, or None when line 1 is not a valid interface line.
    """
    if not _MPL_NAME.match(name):
        problems.append(_problem(name, (1, 1), f"{name}.mpl: an MPL name starts with a letter or _ and uses letters, digits and _"))
        return None
    if name in model.ATOMIC_NAMES or _COMPILER_NAME.match(name):
        problems.append(_problem(name, (1, 1), f"{name} is reserved: " + (
            "it is an atomic MPL" if name in model.ATOMIC_NAMES else "the compiler names the definitions it builds so")))
        return None
    header, where = canonical(text, True)
    match = _MPL_INTERFACE_LINE.match(header)
    if "\n" not in text or not match:
        problems.append(_problem(name, (1, 1), f"line 1 must be the interface line ({name}[a,b,...]) := and the body must follow "
                                               "on the next lines"))
        return None
    if match.group("name") != name:
        problems.append(_problem(name, where[match.start("name")], f"the interface line names {match.group('name')}, "
                                                                   f"but the file is {name}.mpl: the two must be equal"))
        return None
    parameters, start = [], match.start("args")
    for raw in match.group("args").split(",") if match.group("args") else []:
        parameters.append((raw, start))
        start += len(raw) + 1
    bad = False
    for raw, index in parameters:
        if not _VARIABLE.fullmatch(raw):
            problems.append(_problem(name, where[index] if index < len(where) else (1, 1),
                                     f"{raw!r} is not a parameter name: letters, digits and _, or + or *"))
            bad = True
    seen = set()
    for raw, index in parameters:
        if raw in seen and raw:
            problems.append(_problem(name, where[index], f"the parameter {raw} appears twice in the interface line"))
            bad = True
        seen.add(raw)
    if bad:
        return None
    args, _body = split_mpl_definition(text, name)
    assert args == [p for p, _ in parameters]
    return [(p, where[index]) for p, index in parameters]


def _body(name, text, problems):
    """@brief Parse the body of one MPL (lines 2 and later).

    @return A triple (tree, position list, the body as `proof_export.mpl` parses it), or (None, None, None) after a
        bracket or grammar problem.
    """
    body, where = canonical(text, False)
    if not body:
        problems.append(_problem(name, (2, 1), "the definition has no body: write its expression from line 2 on"))
        return None, None, None
    unmatched = _brackets(body, where)
    if unmatched:
        problems += [_problem(name, _position(where, index), message) for index, message in unmatched]
        return None, None, None
    try:
        tree, end = _Parser(body).expression(0)
        if end != len(body):
            raise _Syntax(end, "the body holds more than one expression; join them with (& ...)")
    except _Syntax as error:
        problems.append(_problem(name, _position(where, error.index), error.message))
        return None, None, None
    return tree, where, parse_mpl(body)


def _atoms(node):
    """@brief The atoms of a parse tree, in the order of the text."""
    if isinstance(node, _Atom):
        return [node]
    if isinstance(node, _Negation):
        return _atoms(node.inner)
    if isinstance(node, _Conjunction):
        return _atoms(node.left) + _atoms(node.right)
    return _atoms(node.premise) + _atoms(node.conclusion)


def _semantics(name, parameters, tree, where, arity, interface_lines, problems):
    """@brief Check names, arities and variables of one parsed MPL; return the folder MPLs it uses, in order.

    @details A supplied conjecture is checked the same way with `parameters` None: it has no parameters, so it binds
    every variable it uses.
    """
    params = {p for p, _ in parameters or []}
    used_params, uses = set(), []
    what = "an MPL" if parameters is not None else "a conjecture"

    def at(index):
        return _position(where, index)

    def walk(node, bound):
        if isinstance(node, _Atom):
            if node.head not in arity:
                problems.append(_problem(name, at(node.head_index), f"unknown MPL {node.head}: {what} may use only the atomic "
                                         "MPLs (in, =, in2, in3) and the MPLs of its folder"))
            else:
                if node.head in interface_lines and node.head not in uses:
                    uses.append(node.head)
                if len(node.arguments) != arity[node.head]:
                    related = {"mpl": node.head, "line": 1, "column": 1} if node.head in interface_lines else None
                    problems.append(_problem(name, at(node.head_index), f"{node.head} takes {arity[node.head]} argument"
                                             f"{'s' if arity[node.head] != 1 else ''}, found {len(node.arguments)}", related))
            for argument, index in node.arguments:
                if argument in bound:
                    continue
                if argument in params:
                    used_params.add(argument)
                    continue
                problems.append(_problem(name, at(index), f"{argument} is neither a parameter of the interface line nor bound "
                                         "by an enclosing (>[...])" if parameters is not None else
                                         f"{argument} is not bound by an enclosing (>[...]): a conjecture binds every "
                                         "variable, the anchor's included"))
            return
        if isinstance(node, _Negation):
            inner = node.inner
            if isinstance(inner, _Implication) and len(inner.bound) > 1:
                problems.append(_problem(name, at(inner.index), "an existence !(>[...] ...) binds one witness: nest one "
                                         "(>[x] ...) per witness under the same negation"))
            walk(inner, bound)
            return
        if isinstance(node, _Conjunction):
            walk(node.left, bound)
            walk(node.right, bound)
            return
        inner_bound = set(bound)
        premise_names = {a for atom in _atoms(node.premise) for a, _ in atom.arguments}
        for variable, index in node.bound:
            if variable in inner_bound and variable not in bound:
                problems.append(_problem(name, at(index), f"{variable} is bound twice in this (>[...])"))
            elif variable in bound:
                problems.append(_problem(name, at(index), f"{variable} is already bound by an enclosing (>[...]); choose a new name"))
            elif variable in params:
                problems.append(_problem(name, at(index), f"{variable} is a parameter of the interface line; bind a new name"))
            if variable.startswith(_RESERVED_PREFIXES):
                problems.append(_problem(name, at(index), f"{variable}: names starting with {', '.join(_RESERVED_PREFIXES)} "
                                         "are the prover's own"))
            if variable not in premise_names:
                problems.append(_problem(name, at(index), f"{variable} is bound here but its premise does not mention it: "
                                         "the premise must constrain every bound variable"))
            inner_bound.add(variable)
        walk(node.premise, inner_bound)
        walk(node.conclusion, inner_bound)

    walk(tree, set())
    for parameter, position in parameters or []:
        if parameter not in used_params:
            problems.append(_problem(name, position, f"the parameter {parameter} is not used in the body"))
    return uses


def _slot_types(trees, interface_lines, problems):
    """@brief Every parameter's slot type, computed from the slots it fills in the body.

    @details
    The atomic MPLs fix the types of their slots (`model.ATOMIC_INTERFACES`);
    an MPL of the folder passes on the types computed for its own parameters,
    so an MPL is computed after the MPLs it uses.  A parameter takes the type
    of the slots it fills.  One that fills slots of two types is a problem at
    its second use, pointing at the first, and its type stays unknown, as does
    a type reached only through an MPL with an unknown type or through a
    cycle (reported on its own).

    @param trees Dict name -> (parse tree, position list) of the MPLs whose body parses and whose line 1 is valid.
    @param interface_lines Dict name -> the parameters of line 1 with their positions (`_interface`).
    @param problems The problem list; a conflicting use is appended.
    @return Dict name -> one type label per parameter (None when unknown), for every MPL in `trees`.
    """
    fixed = {i["name"]: [a["type"] for a in i["args"]] for i in model.ATOMIC_INTERFACES}
    types = {}

    def of(name):
        if name in fixed:
            return fixed[name]
        if name not in trees:
            return None
        if name in types:
            return types[name]
        types[name] = None   # a cycle back to this MPL finds no types
        tree, where = trees[name]
        found = {p: [] for p, _ in interface_lines[name]}
        for atom in _atoms(tree):
            slots = of(atom.head)
            if slots is None or len(slots) != len(atom.arguments):
                continue
            for k, ((argument, index), slot) in enumerate(zip(atom.arguments, slots)):
                if argument in found and slot is not None:
                    found[argument].append((slot, atom.head, k, index))
        computed = []
        for parameter, _position_on_line in interface_lines[name]:
            uses = found[parameter]
            clash = next((u for u in uses if u[0] != uses[0][0]), None)
            if clash is None:
                computed.append(uses[0][0] if uses else None)
                continue
            first, here = _position(where, uses[0][3]), _position(where, clash[3])
            problems.append(_problem(name, here, f"{parameter} is {_a(clash[0])} here (slot {clash[2] + 1} of {clash[1]}) "
                                     f"but {_a(uses[0][0])} on line {first[0]} (slot {uses[0][2] + 1} of {uses[0][1]}): "
                                     "a parameter has one type", {"mpl": name, "line": first[0], "column": first[1]}))
            computed.append(None)
        types[name] = computed
        return computed

    for name in sorted(trees, key=natural_key):
        of(name)
    return types


def _type_mismatches(types, interface_lines, interfaces, problems):
    """@brief A slot whose type in `interfaces.json` differs from the computed one is a problem.

    @details
    The editor's Save writes the computed types, so a differing type comes
    from a file changed outside the editor; Compile then saves the computed
    one.  An interface that names other slots than line 1 is reported by
    `_interface_entries`.

    @param types The computed types (`_slot_types`).
    @param interface_lines Dict name -> the parameters of line 1 with their positions.
    @param interfaces The folder's interface document, or None.
    @param problems The problem list; a differing type is appended at its parameter on line 1.
    """
    if interfaces is None:
        return
    entries = {e["name"]: e for e in interfaces["interfaces"]}
    for name in sorted(types, key=natural_key):
        entry = entries.get(name)
        if entry is None or [a["name"] for a in entry["args"]] != [p for p, _ in interface_lines[name]]:
            continue
        for slot, computed, (_parameter, position) in zip(entry["args"], types[name], interface_lines[name]):
            if computed is not None and slot["type"] != computed:
                problems.append(_problem(name, position, f"slot {slot['name']}: {INTERFACES_LABEL} makes it "
                                         f"{_a(slot['type'])}, its uses {_a(computed)}; Compile saves the computed type"))


def _interface_entries(names, interface_lines, interfaces, problems):
    """@brief Check `interfaces.json` against the folder's MPLs and their interface lines."""
    if interfaces is None:
        if names:
            problems.append(_problem(None, None, f"the folder has MPL files but no {INTERFACES_LABEL}: open it in the MPL "
                                     "editor and Save to create it"))
        return
    labels = {label for label, _name, _help in catalog.VALUE_TYPES}
    fixed = {i["name"]: i for i in model.ATOMIC_INTERFACES}
    entries = {}
    for entry in interfaces["interfaces"]:
        if entry["name"] in entries:
            problems.append(_problem(None, None, f"{INTERFACES_LABEL} holds two interfaces for {entry['name']}"))
        entries[entry["name"]] = entry
    for entry_name, entry in entries.items():
        if entry_name in fixed:
            if model.without_preferred_names(entry) != fixed[entry_name]:
                problems.append(_problem(None, None, f"{INTERFACES_LABEL} changes the fixed interface of the atomic MPL {entry_name}"))
        elif entry_name not in names:
            problems.append(_problem(None, None, f"{INTERFACES_LABEL} holds an interface for {entry_name}, but the folder has "
                                     f"no {entry_name}.mpl"))
    for name in sorted(interface_lines):
        line = [p for p, _ in interface_lines[name]]
        entry = entries.get(name)
        if entry is None:
            problems.append(_problem(name, (1, 1), f"{name} has no interface in {INTERFACES_LABEL}"))
            continue
        slots = [a["name"] for a in entry["args"]]
        if slots != line:
            problems.append(_problem(name, (1, 1), f"{INTERFACES_LABEL} gives {name} the slots {', '.join(slots)}, its interface "
                                     f"line {', '.join(line)}"))
            continue
        for slot in entry["args"]:
            if slot["type"] not in labels:
                problems.append(_problem(name, (1, 1), f"slot {slot['name']}: unknown type {slot['type']!r}"))
            if slot["role"] not in _ROLES:
                problems.append(_problem(name, (1, 1), f"slot {slot['name']}: unknown role {slot['role']!r}"))
            if model.INDUCTION in slot and slot[model.INDUCTION] is not False:
                problems.append(_problem(name, (1, 1), f"slot {slot['name']}: {model.INDUCTION} is false (never induct on "
                                         f"it) or absent (induction allowed), found {slot[model.INDUCTION]!r}"))
        outputs = [a["name"] for a in entry["args"] if a["role"] == "output"]
        if len(outputs) > 1:
            problems.append(_problem(name, (1, 1), f"{name} has {len(outputs)} output slots ({', '.join(outputs)}); an MPL has "
                                     "at most one: write one MPL per result"))
        inputs = [a for a in entry["args"] if a["role"] == "input"]
        if "symmetric" in entry and not (len(inputs) == 2 and not outputs):
            problems.append(_problem(name, (1, 1), "only a relation with two inputs and no output is symmetric or not"))


def _preferred_names(interface_lines, interfaces, types, problems):
    """@brief Check the letters the slots give their variables in the proof books (`preferred_name`).

    @details
    A slot's names in proofs are letters in order of preference, separated by
    commas (`a,b,c,d,e`; `preferred_names.letter_list`), on any slot of any
    MPL, the atomic MPLs included.  Each is one Latin letter
    (`preferred_names.is_letter`), none twice in a list, none of v, V, w and
    W, which spell the processing's own names (`preferred_names.PROCESSING_LETTERS`),
    and none the name of an anchor slot (an MPL whose name starts with
    `Anchor`): those names (N, s, ...) are constants of the proofs.  One
    letter names variables of one type in the whole folder, so every name of
    the proofs has one type.  A slot's type is the one Compile computed from
    the body, else the one `interfaces.json` gives.  A problem of an atomic
    MPL is a folder problem.

    @param interface_lines Dict name -> the parameters of line 1 with their positions.
    @param interfaces The folder's interface document, or None.
    @param types The computed slot types (`_slot_types`).
    @param problems The problem list; preferred-name problems are appended.
    """
    if interfaces is None:
        return
    anchors = {a["name"] for e in interfaces["interfaces"] if e["name"].startswith("Anchor") for a in e["args"]}
    uses = {}
    for entry in interfaces["interfaces"]:
        name, atomic = entry["name"], entry["name"] in model.ATOMIC_NAMES
        if not atomic and (name not in interface_lines or [a["name"] for a in entry["args"]] != [p for p, _ in interface_lines[name]]):
            continue   # reported by _interface_entries
        computed = types.get(name) or [None] * len(entry["args"])
        for slot, kind in zip(entry["args"], computed):
            if model.PREFERRED_NAME not in slot:
                continue
            where = (None, None) if atomic else (name, (1, 1))
            subject = f"{name}: slot {slot['name']}" if atomic else f"slot {slot['name']}"
            letters = preferred_names.letter_list(slot[model.PREFERRED_NAME])
            wrong = [letter for letter in letters if not preferred_names.is_letter(letter)]
            if not letters or wrong:
                problems.append(_problem(where[0], where[1], f"{subject}: the names in proofs "
                                         f"{slot[model.PREFERRED_NAME]!r} are not Latin letters separated by commas"))
                continue
            if len(set(letters)) < len(letters):
                problems.append(_problem(where[0], where[1], f"{subject}: a name in proofs stands twice in the list"))
                continue
            processing = [letter for letter in letters if letter in preferred_names.PROCESSING_LETTERS]
            if processing:
                problems.append(_problem(where[0], where[1], f"{subject}: {', '.join(processing)} may not name "
                                         "variables in proofs: v, V, w and W spell the processing's own names (v1, w1)"))
                continue
            constants = [letter for letter in letters if letter in anchors]
            if constants:
                problems.append(_problem(where[0], where[1], f"{subject}: {', '.join(constants)} names a slot of an "
                                         "anchor, a constant of the proofs; choose another letter"))
                continue
            for letter in letters:
                uses.setdefault(letter, {}).setdefault(kind or slot["type"], []).append(f"{name}'s slot {slot['name']}")
    for letter in sorted(uses):
        if len(uses[letter]) > 1:
            parts = "; ".join(f"{_a(kind)}: {', '.join(names)}" for kind, names in sorted(uses[letter].items()))
            problems.append(_problem(None, None, f"the name in proofs {letter} names slots of different types ({parts}); "
                                     "a letter names one type"))


def _notations(interface_lines, interfaces, expressions, problems):
    """@brief Check every MPL's notation and read every definition in common notation.

    @details
    The notation is obligatory: an MPL without one, or with one whose
    templates do not read (`notation.check_notation`), is a problem on line 1,
    so the MPLs that use it and the runs on it do not compile.  An MPL with no
    problem so far whose atoms all read is read in common notation, laid out
    as the proof books lay out a formula (`notation.definition_reading`, HTML);
    an atom whose MPL reads by a slot value its notation has no case for is a
    problem of the reading MPL, pointing at the other, and leaves the MPL
    without a reading.

    @param interface_lines Dict name -> the parameters of line 1 with their positions.
    @param interfaces The folder's interface document, or None.
    @param expressions Dict name -> the body as `proof_export.mpl` parses it.
    @param problems The problem list; notation problems are appended.
    @return A triple: dict name -> the definition in common notation (HTML), for every MPL that could be read; dict
        name -> notation of the atomic MPLs and of every MPL whose notation reads; dict name -> slot names of the
        same MPLs.
    """
    slots = {i["name"]: [a["name"] for a in i["args"]] for i in model.ATOMIC_INTERFACES}
    readable = dict(notation.ATOMIC_NOTATIONS)
    if interfaces is None:
        return {}, readable, slots
    entries = {e["name"]: e for e in interfaces["interfaces"]}
    for name in sorted(interface_lines, key=natural_key):
        entry, line = entries.get(name), [p for p, _ in interface_lines[name]]
        if entry is None or [a["name"] for a in entry["args"]] != line:
            continue   # reported by _interface_entries
        slots[name] = line
        if "notation" not in entry:
            problems.append(_problem(name, (1, 1), f"{name} has no notation: write how it reads in common notation in the "
                                     "Notation box under its interface"))
            continue
        found = notation.check_notation(entry["notation"], line)
        problems += [_problem(name, (1, 1), f"notation: {message}") for message in found]
        if not found:
            readable[name] = entry["notation"]
    with_problems = {p["mpl"] for p in problems}
    common = {}
    for name in sorted(expressions, key=natural_key):
        if name in with_problems or name not in readable or not notation.heads(expressions[name]) <= readable.keys():
            continue
        html, uncovered = notation.definition_reading(name, slots[name], expressions[name], readable, slots)
        for head, slot, value in uncovered:
            problems.append(_problem(name, (1, 1), f"{head} reads by its slot {slot}, and its notation has no case for "
                                     f"{value}: add one, or an otherwise reading", {"mpl": head, "line": 1, "column": 1}))
        if html is not None:
            common[name] = html
    return common, readable, slots


def natural_key(text):
    """@brief Sort key for names as the page sorts them: case aside, digits by value."""
    return [(0, int(part)) if part.isdigit() else (1, part.casefold()) for part in re.split(r"(\d+)", text) if part] + [(2, text)]


def _canonical_file(text):
    """@brief The whitespace-free text of a whole file, with the place of each kept character.

    @details A conjectures file has no interface line: every line holds
    conjectures, laid out freely, so all whitespace goes, as the native
    compiler drops it.

    @param text The file text, lines separated by "\n".
    @return A pair (canonical string, list of (line, column) per character, both 1-based).
    """
    kept, where = [], []
    for line, content in enumerate(text.split("\n"), start=1):
        for column, character in enumerate(content, start=1):
            if not character.isspace():
                kept.append(character)
                where.append((line, column))
    return "".join(kept), where


def _resume(body, index):
    """@brief Where the next conjecture of a conjectures file starts after one that does not parse.

    @details The file's brackets match (checked before its conjectures are
    parsed), so a conjecture that starts with `(`, after any `!`, ends at the
    `)` that closes that bracket; text that starts with neither is stray and
    ends at the next `(` or `!`.  So one broken conjecture costs only its own
    reading, and the editor reads the others while it is being fixed.

    @param body The file's whitespace-free text, its brackets matching.
    @param index Where the conjecture that does not parse starts.
    @return The index after it: where the next conjecture starts, or the end of the text.
    @invariant A `(` without its `)` asserts: the bracket check excludes it.
    """
    start = index
    while start < len(body) and body[start] == "!":
        start += 1
    if start < len(body) and body[start] == "(":
        depth = 0
        for k in range(start, len(body)):
            depth += 1 if body[k] == "(" else -1 if body[k] == ")" else 0
            if depth == 0:
                return k + 1
        assert False, "a ( without its ) in a file whose brackets match"
    following = [k for k in range(index + 1, len(body)) if body[k] in "(!"]
    return following[0] if following else len(body)


def numbered(node, scope=None, count=None):
    """@brief A parsed conjecture as the pipeline reads it: without whitespace, its variables numbered.

    @details The variables are numbered 1, 2, 3, ... in the order the
    conjecture binds them, the order of the text (an implication's bound
    variables before its premise, the premise before the conclusion), each
    binding its own number: the numbering the conjecture generator gives its
    conjectures, so the anchor's slots are 1 to its arity.

    @param node A parse tree (`_Parser`) that binds every variable it uses.
    @param scope Dict variable -> number of the bindings around the node (None at the top).
    @param count One-element list holding the last number given (None at the top).
    @return The conjecture with numbers for names.
    @invariant A variable bound nowhere around its use asserts.
    """
    scope, count = scope or {}, count or [0]
    if isinstance(node, _Atom):
        assert all(a in scope for a, _ in node.arguments), f"{node.head}: an argument is not bound"
        return f"({node.head}[{','.join(scope[a] for a, _ in node.arguments)}])"
    if isinstance(node, _Negation):
        return "!" + numbered(node.inner, scope, count)
    if isinstance(node, _Conjunction):
        return f"(&{numbered(node.left, scope, count)}{numbered(node.right, scope, count)})"
    inner, numbers = dict(scope), []
    for variable, _index in node.bound:
        count[0] += 1
        numbers.append(str(count[0]))
        inner[variable] = numbers[-1]
    return f"(>[{','.join(numbers)}]{numbered(node.premise, inner, count)}{numbered(node.conclusion, inner, count)})"


def layout_lines(node, depth=0, prefix=""):
    """@brief The lines of a parsed expression in the layout of the MPL files, as (depth, text) pairs.

    @details
    An atom, negated or not, takes one line.  A conjunction `(&` or an
    implication `(>[x,y]`, after its negations, opens a line; its two parts
    follow one level deeper, and its `)` closes it on a line of its own at the
    opener's depth — the layout of `prime.mpl` and `hasMinimum.mpl`.

    @param node A parse tree (`_Parser`).
    @param depth The nesting depth of the node (0 for a whole expression).
    @param prefix The negations in front of the node.
    @return The list of (depth, text) lines.
    """
    if isinstance(node, _Negation):
        return layout_lines(node.inner, depth, prefix + "!")
    if isinstance(node, _Atom):
        return [(depth, f"{prefix}({node.head}[{','.join(a for a, _ in node.arguments)}])")]
    if isinstance(node, _Conjunction):
        opener, parts = "(&", (node.left, node.right)
    else:
        opener, parts = f"(>[{','.join(v for v, _ in node.bound)}]", (node.premise, node.conclusion)
    lines = [(depth, prefix + opener)]
    for part in parts:
        lines += layout_lines(part, depth + 1)
    return lines + [(depth, ")")]


def _parsed_for_layout(body, where):
    """@brief The parse trees of a whitespace-free text, one per expression, for `lay_out`.

    @details
    The text is the whitespace-free form `_canonical_file` makes of a file,
    with the place of each character, so a problem names the line and column
    the user sees.  Lay out never guesses at a broken text: Compile lists such
    a text's problems, and Lay out asserts with the first one.

    @param body The text without whitespace.
    @param where The (line, column) of each character of `body`.
    @return The parse trees in text order.
    @invariant Unmatched brackets or a grammar problem assert with its place: Lay out reads only what parses.
    """
    unmatched = _brackets(body, where)
    assert not unmatched, ("Lay out reads only a text whose brackets match: line {}, column {}: {}".format(
        *_position(where, unmatched[0][0]), unmatched[0][1]))
    trees, index = [], 0
    while index < len(body):
        try:
            tree, index = _Parser(body).expression(index)
        except _Syntax as error:
            line, column = _position(where, error.index)
            assert False, f"Lay out reads only a text that parses: line {line}, column {column}: {error.message}"
        trees.append(tree)
    return trees


def lay_out(text, conjectures):
    """@brief A definition file or a conjectures file laid out as the MPL files are: the MPL editor's Lay out.

    @details
    The compiler ignores whitespace, so the layout changes no meaning.  A
    conjectures file lays out each conjecture (`layout_lines`), a blank line
    between two; a definition file keeps its interface line, line 1, as
    written and lays out its body below it.  One tab per level.

    @param text The file text, "\n" line ends.
    @param conjectures True for a conjectures file, False for a definition file.
    @return The laid-out text, ending with a line break.
    @invariant An empty text, unmatched brackets, a grammar problem or a definition body of more than one expression
        assert with the reason (Compile lists the problems with their places).
    """
    if conjectures:
        body, where = _canonical_file(text)
        assert body, "Lay out found no conjecture in the file"
        trees, header = _parsed_for_layout(body, where), None
    else:
        header = text.split("\n", 1)[0].rstrip()
        body, where = canonical(text, False)
        assert body, "Lay out found no body below the interface line"
        trees = _parsed_for_layout(body, where)
        assert len(trees) == 1, "the body holds more than one expression; join them with (& ...) before Lay out"
    blocks = ["\n".join("\t" * depth + line for depth, line in layout_lines(tree)) for tree in trees]
    return (header + "\n" if header is not None else "") + "\n\n".join(blocks) + "\n"


def _unnamed_variables(expression, entries):
    """@brief The variables an expression binds that no slot gives a name in proofs.

    @details
    The proof books name a variable by the letters of a slot it stands in
    (`preferred_names.Namer.name`): any slot holding the variable serves.  A
    variable none of whose slots has letters keeps its processing name, and
    the book's naming step stops on it (`process_proof_graphs.name_book`),
    after the batch has run.  Only the variables a `(>[...])` of the
    expression binds are checked, each binding on its own, as the pipeline
    numbers them (`numbered`): a name bound twice side by side is two
    variables.  A variable the expression leaves free is named elsewhere: a
    definition's parameter stands for a variable of the expression that uses
    the definition, and the anchor's arguments, free in a conjecture's
    conclusion, are the constants of the proofs.  An MPL without an interface
    entry gives its slots no letters.

    @param expression A parse tree: a definition's body, or a supplied conjecture's conclusion (below its anchor).
    @param entries Dict MPL name -> the slots of its interface entry (`args` of the folder's interface document).
    @return One triple per unnamed variable, in order of first appearance: the variable, the index of its first
        occurrence in an atom in the canonical text, and the slots that hold it as `(MPL name, slot name)` pairs in
        order of appearance, without repeats.
    """
    held = {}

    def walk(node, scope):
        if isinstance(node, _Atom):
            slots = entries.get(node.head, [])
            for position, (argument, index) in enumerate(node.arguments):
                if argument not in scope:
                    continue   # free in the expression: named where it is bound
                slot = slots[position] if position < len(slots) else {"name": str(position + 1)}
                first, places, named = held.get(scope[argument], (index, [], False))
                place = (node.head, slot["name"])
                held[scope[argument]] = (first, places if place in places else places + [place],
                                         named or bool(slot.get(model.PREFERRED_NAME)))
        elif isinstance(node, _Negation):
            walk(node.inner, scope)
        elif isinstance(node, _Conjunction):
            walk(node.left, scope)
            walk(node.right, scope)
        else:
            inner = dict(scope)
            inner.update((variable, (variable, index)) for variable, index in node.bound)
            walk(node.premise, inner)
            walk(node.conclusion, inner)

    walk(expression, {})
    return [(binding[0], first, places) for binding, (first, places, named) in held.items() if not named]


def _naming_problems(mpl, expression, where, entries):
    """@brief A problem for each variable an expression binds that no slot gives a name in proofs.

    @details
    One rule for the bound variables of a definition's body and of a
    supplied conjecture (`_unnamed_variables`): each problem stands at the
    variable's first occurrence, lists the slots that hold it and points at
    the interface of the first of their MPLs, where the user gives a slot
    letters.  Compile reports it, since the proof books would stop on the
    variable only after the batch has run (`process_proof_graphs.name_book`).

    @param mpl The file the problems belong to: the MPL's name, or a conjectures file's label (`<name>.conjectures`).
    @param expression The parse tree checked: a definition's body, or a conjecture's conclusion.
    @param where The position list of the canonical text the tree was parsed from (`canonical`).
    @param entries Dict MPL name -> the slots of its interface entry (`args` of the folder's interface document).
    @return The problems, in order of the variables' first appearance; empty when every bound variable is named.
    """
    problems = []
    for variable, place, holders in _unnamed_variables(expression, entries):
        listed = ", ".join(f"{head}'s slot {slot}" for head, slot in holders)
        problems.append(_problem(mpl, _position(where, place), f"{variable} stands only in slots without names in "
                                 f"proofs ({listed}): give one of them letters, the proof books name a variable by "
                                 "the letters of its slots", {"mpl": holders[0][0], "line": 1, "column": 1}))
    return problems


def _conjectures(conjectures, arity, interface_lines, failing, first, readable, slots, entries, problems):
    """@brief Check every conjectures file of a folder, number its conjectures and read each in common notation.

    @details A file `<name>.conjectures` holds conjectures a batch is given,
    written with named variables, whitespace and line breaks free.  Each is a
    complete formula: names, arities and variables are checked as in a body
    (`_semantics`), and it binds every variable; it starts with an anchor over
    the variables it binds first, `(>[N,i0,…](AnchorPeano[N,i0,…]) …)`, which
    the run's compile compares with the batch's anchor; no conjecture repeats
    another; every MPL it uses compiles; and each of its variables stands in
    a slot with names in proofs (`_naming_problems` on its conclusion), since the proof book
    of a batch that proves it names the variable by those letters.  Past the anchor its form is
    free: a conjunction or a disjunction as the conclusion, an existence as a
    premise or as the conclusion — forms the conjecture generator never
    produces, which a batch may still prove.  A conjecture without a problem is numbered for the
    pipeline (`numbered`) and read in common notation as the proof books title
    a theorem (`notation.conjecture_readings`).

    @param conjectures Dict file name (without `.conjectures`) -> text, "\n" line ends.
    @param arity Dict MPL name -> arity of the atomic MPLs and of the folder's MPLs with a valid line 1.
    @param interface_lines Dict MPL name -> the parameters of line 1 with their positions.
    @param failing The names of the MPLs that do not compile.
    @param first Dict MPL name -> its first problem, the target of a use that does not compile.
    @param readable Dict MPL name -> notation of every MPL whose notation reads (`_notations`).
    @param slots Dict MPL name -> slot names of the same MPLs.
    @param entries Dict MPL name -> the slots of its interface entry, or None for a folder without `interfaces.json`
        (its conjectures are not checked for names in proofs).
    @param problems The problem list; each problem is appended with the file's label (`peano.conjectures`) as `mpl`.
    @return Dict file name -> `rows` (per conjecture in file order: `line` and `column` of its first character,
        `end_line` and `end_column` of its last, `anchor`, and `numbered` and `common` (HTML), both None for a
        conjecture with a problem), `uses` (the folder MPLs used) and `ok`.
    """
    found, pending = {}, []
    for name in sorted(conjectures, key=natural_key):
        label = name + CONJECTURES_SUFFIX
        own, rows, uses, seen = [], [], [], {}
        if not valid_conjectures_name(name):
            own.append(_problem(label, (1, 1), f"{label}: the name of a conjectures file uses letters, digits and _, and "
                                "starts with a letter or _"))
        body, where = _canonical_file(conjectures[name])
        if not body:
            own.append(_problem(label, (1, 1), "the file holds no conjecture yet: write one, such as "
                                "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[n](in[n,N])(preorder[N,+,i0,n])))"))
        unmatched = _brackets(body, where)
        own += [_problem(label, _position(where, index), message) for index, message in unmatched]
        index = 0
        while body and not unmatched and index < len(body):
            try:
                tree, end = _Parser(body).expression(index)
            except _Syntax as error:
                own.append(_problem(label, _position(where, error.index), error.message))
                index = _resume(body, index)   # the conjectures after it are read on
                continue
            at, row = _position(where, index), []
            used = _semantics(label, None, tree, where, arity, interface_lines, row)
            uses += [u for u in used if u not in uses]
            anchor = tree.premise.head if isinstance(tree, _Implication) and isinstance(tree.premise, _Atom) else None
            if anchor not in interface_lines or [a for a, _ in tree.premise.arguments] != [b for b, _ in tree.bound]:
                row.append(_problem(label, at, "a conjecture starts with its batch's anchor over the variables it binds "
                                    "first, such as (>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1]) …)"))
                anchor = None
            for used_name in used:
                if used_name in failing:
                    origin = first.get(used_name) or {"line": 1, "column": 1}
                    row.append(_problem(label, at, f"uses {used_name}, which does not compile",
                                        {"mpl": used_name, "line": origin["line"] or 1, "column": origin["column"] or 1}))
            if not row and entries is not None:
                row += _naming_problems(label, tree.conclusion, where, entries)
            text = numbered(tree) if not row else None
            if text is not None and text in seen:
                row.append(_problem(label, at, f"repeats the conjecture of line {seen[text][0]}",
                                    {"mpl": label, "line": seen[text][0], "column": seen[text][1]}))
                text = None
            if text is not None:
                seen[text] = at
                pending.append((name, len(rows), body[index:end]))
            last = _position(where, end - 1)
            rows.append({"line": at[0], "column": at[1], "end_line": last[0], "end_column": last[1], "anchor": anchor,
                         "numbered": text, "common": None})
            own += row
            index = end
        found[name] = {"rows": rows, "uses": uses, "own": own}
    readings = notation.conjecture_readings([row for _name, _k, row in pending], readable, slots)
    for (name, k, _row), (html, uncovered) in zip(pending, readings):
        entry = found[name]
        for head, slot, value in uncovered:
            entry["own"].append(_problem(name + CONJECTURES_SUFFIX, (entry["rows"][k]["line"], entry["rows"][k]["column"]),
                                         f"{head} reads by its slot {slot}, and its notation has no case for {value}: name "
                                         "the anchor's slots as the anchor does, or add a case", {"mpl": head, "line": 1, "column": 1}))
        if uncovered:
            entry["rows"][k]["numbered"] = None
        entry["rows"][k]["common"] = html
    for entry in found.values():
        own = entry.pop("own")
        problems += own
        entry["ok"] = not own
    return found


def check_folder(texts, interfaces, conjectures=None):
    """@brief Check every MPL of a folder and its interfaces.

    @details
    Each MPL is checked on its own, then against the folder: the names it
    uses, cycles among the folder's MPLs, and `interfaces.json`.  A body
    whose names and variables are sound is checked for names in proofs as a
    conjecture is (`_naming_problems`): every variable it binds stands in a
    slot with letters, since a proof book that unfolds the definition names
    the variable by them.  An MPL that
    uses one with problems gets a problem of its own, pointing at the other
    MPL, so the page can open both.  The folder's conjectures files are
    checked against its MPLs (`_conjectures`); their problems name the file
    as `<name>.conjectures`.

    @param texts Dict MPL name -> complete file text, lines separated by "\n" (the folder as the editor holds it).
    @param interfaces The folder's interface document, or None when the folder has no `interfaces.json`.
    @param conjectures Dict conjectures-file name (without `.conjectures`) -> text, as the editor holds it; None for none.
    @return A dict with `problems` (sorted list of problems: `mpl`, `line`, `column`, `message`, `related`),
        `mpls` (name -> `args` (None when line 1 is broken), `uses` (folder MPLs it uses), `types` (the computed
        slot types, one label or None per parameter; None when line 1 or the body is broken) and `ok`) and
        `conjectures` (file name -> its rows, uses and `ok`, as `_conjectures` gives them).
    """
    problems = []
    lower = {}
    for name in texts:
        lower.setdefault(name.casefold(), []).append(name)
    for group in lower.values():
        for name in group[1:]:
            problems.append(_problem(name, (1, 1), f"{name} and {group[0]} differ only in capitals; Windows keeps one file "
                                     "for both"))
    interface_lines = {}
    for name in sorted(texts, key=natural_key):
        parameters = _interface(name, texts[name], problems)
        if parameters is not None:
            interface_lines[name] = parameters
    arity = {i["name"]: len(i["args"]) for i in model.ATOMIC_INTERFACES}
    arity.update({name: len(parameters) for name, parameters in interface_lines.items()})
    entries = None if interfaces is None else {entry["name"]: entry["args"] for entry in interfaces["interfaces"]}
    uses, trees, expressions = {}, {}, {}
    for name in sorted(texts, key=natural_key):
        own = []
        tree, where, expression = _body(name, texts[name], own)
        if tree is not None and name in interface_lines:
            uses[name] = _semantics(name, interface_lines[name], tree, where, arity, interface_lines, own)
            trees[name] = (tree, where)
            expressions[name] = expression
            if not own and entries is not None:
                own += _naming_problems(name, tree, where, entries)
        problems += own
    _interface_entries(set(texts), interface_lines, interfaces, problems)
    types = _slot_types(trees, interface_lines, problems)
    _type_mismatches(types, interface_lines, interfaces, problems)
    _preferred_names(interface_lines, interfaces, types, problems)
    common, readable, slots = _notations(interface_lines, interfaces, expressions, problems)

    broken = {p["mpl"] for p in problems if p["mpl"] is not None}
    for name in sorted(uses, key=natural_key):
        cycle = _cycle(name, uses)
        if cycle:
            problems.append(_problem(name, (1, 1), "uses itself: " + " → ".join(cycle),
                                     {"mpl": cycle[1], "line": 1, "column": 1} if len(cycle) > 2 else None))
            broken.add(name)
    failing = _closure_failing(uses, broken, texts)
    first = {}
    for p in problems:
        if p["mpl"] is not None and p["mpl"] not in first:
            first[p["mpl"]] = p
    for name in sorted(uses, key=natural_key):
        for used in uses[name]:
            if used in failing and used != name and name not in broken:
                origin = first.get(used) or {"line": 1, "column": 1}
                problems.append(_problem(name, (1, 1), f"uses {used}, which does not compile",
                                         {"mpl": used, "line": origin["line"] or 1, "column": origin["column"] or 1}))
    supplied = _conjectures(conjectures or {}, arity, interface_lines, failing, first, readable, slots, entries, problems)
    problems.sort(key=_problem_order)
    with_problems = {p["mpl"] for p in problems}
    return {"problems": problems,
            "mpls": {name: {"args": [p for p, _ in interface_lines[name]] if name in interface_lines else None,
                            "uses": uses.get(name, []), "types": types.get(name), "common": common.get(name),
                            "ok": name not in with_problems}
                     for name in sorted(texts, key=natural_key)},
            "conjectures": supplied}


def _problem_order(problem):
    """@brief The order of the problem list: by file (natural order, folder problems first), line, column and message."""
    return ([] if problem["mpl"] is None else natural_key(problem["mpl"]), problem["line"] or 0, problem["column"] or 0,
            problem["message"])


def with_conjecture_problems(result, found):
    """@brief A folder check with problems added at given conjectures.

    @details
    A problem found outside the folder's own check (the native compiler's,
    `compiler.native_conjecture_problems`) stands at its conjecture like the
    check's own: the conjecture is no longer numbered or read, its file is
    not ok, and the problem list keeps its order.

    @param result A `check_folder` result; changed in place.
    @param found A list of triples (conjectures file name without `.conjectures`, row index in that file, message).
    @return The result.
    """
    for name, k, message in found:
        entry = result["conjectures"][name]
        row = entry["rows"][k]
        result["problems"].append(_problem(name + CONJECTURES_SUFFIX, (row["line"], row["column"]), message))
        row["numbered"] = None
        row["common"] = None
        entry["ok"] = False
    result["problems"].sort(key=_problem_order)
    return result


def with_computed_types(document, result):
    """@brief The interface document with the slot types the check computed from the bodies.

    @details
    The types are never chosen: the editor's Save writes them, so every run
    on the folder compiles its configs with the types the definitions give.
    A slot whose type the check could not compute (a broken body, a
    conflicting use, an MPL used through a cycle) keeps the document's type,
    and the check's problem says why.

    @param document An interface document (`interfaces.json`).
    @param result The `check_folder` result for the folder's texts and this document.
    @return A copy of the document in which every slot with a computed type has it.
    """
    computed = copy.deepcopy(document)
    for entry in computed["interfaces"]:
        info = result["mpls"].get(entry["name"])
        if info is None or info["types"] is None or info["args"] != [a["name"] for a in entry["args"]]:
            continue   # an atomic interface, or one the check reports as not matching its MPL
        for slot, label in zip(entry["args"], info["types"]):
            if label is not None:
                slot["type"] = label
    return computed


def _cycle(start, uses):
    """@brief A path start -> ... -> start through the folder MPLs' uses, or None."""
    path, seen = [start], set()

    def visit(node):
        for nxt in uses.get(node, []):
            if nxt == start:
                return path + [start]
            if nxt not in seen and nxt in uses:
                seen.add(nxt)
                path.append(nxt)
                found = visit(nxt)
                if found:
                    return found
                path.pop()
        return None

    return visit(start)


def _closure_failing(uses, broken, texts):
    """@brief The MPLs with problems of their own or using such an MPL, directly or through others."""
    failing = set(broken) | {name for name in texts if name not in uses}
    changed = True
    while changed:
        changed = False
        for name, used in uses.items():
            if name not in failing and any(u in failing for u in used):
                failing.add(name)
                changed = True
    return failing


def failing_uses(result, names):
    """@brief The MPLs among `names` and everything they use that do not compile.

    @param result A `check_folder` result.
    @param names MPL names a run uses (atomic names allowed).
    @return Sorted names of the folder MPLs in that closure with problems, and names that are not in the folder.
    """
    mpls, todo, seen = result["mpls"], [n for n in names if n not in model.ATOMIC_NAMES], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        todo += mpls[name]["uses"] if name in mpls else []
    return sorted((n for n in seen if n not in mpls or not mpls[n]["ok"]), key=natural_key)


def read_folder(folder):
    """@brief Read an MPL folder from disk: its definition texts, its interface document and its conjectures files.

    @param folder Absolute folder path.
    @return A triple (dict name -> definition text with "\n" line ends, interface document or None when the folder
        has no `interfaces.json`, dict name -> text of each `<name>.conjectures` file).
    """
    folder = Path(folder)
    texts = {path.stem: path.read_text(encoding="utf-8").replace("\r\n", "\n") for path in sorted(folder.glob("*.mpl"))}
    conjectures = {path.name[:-len(CONJECTURES_SUFFIX)]: path.read_text(encoding="utf-8").replace("\r\n", "\n")
                   for path in sorted(folder.glob("*" + CONJECTURES_SUFFIX))}
    path = folder / model.INTERFACES_FILE
    return texts, model.load_interfaces_file(path) if path.is_file() else None, conjectures


def check_saved_folder(folder):
    """@brief Check an MPL folder as saved on disk.

    @param folder Absolute folder path.
    @return The `check_folder` result.
    """
    return check_folder(*read_folder(folder))


def library(result):
    """@brief The MPLs a run on a folder can name: the atomic MPLs and every MPL whose line 1 is valid.

    @details
    An MPL with problems elsewhere is listed with `ok` False: a run may
    compile its configs with it, but does not start (`failing_uses`).

    @param result A `check_folder` result.
    @return A list of dicts with `name`, `args`, `file` (None for an atomic MPL), `ok` and `uses`: the folder MPLs
        the MPL's body names (empty for an atomic MPL).
    """
    entries = [{"name": i["name"], "args": [a["name"] for a in i["args"]], "file": None, "ok": True, "uses": []}
               for i in model.ATOMIC_INTERFACES]
    for name, info in result["mpls"].items():
        if info["args"] is not None:
            entries.append({"name": name, "args": info["args"], "file": f"{name}.mpl", "ok": info["ok"],
                            "uses": list(info["uses"])})
    return entries

