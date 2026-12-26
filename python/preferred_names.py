# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The names the proof books give variables: letters per MPL slot, an index, a tilde for a bound variable.

Every slot of an MPL may carry a list of preferred letters (its
`preferred_name` in the folder's `interfaces.json`, letters in order of
preference such as `a,b,c,d,e`, set in the MPL editor; compiled into
`ConfigVisu.json` as the entry's `preferred_names`, slot → letters). The proof
processing names the variables of the processed proof graph with these
letters; the verifier, the Lean export and the books read exactly these
names.

A name is spelled as one token of the processed graph: a Latin letter, the
combining tilde U+0303 when the variable is bound inside its expression, then
an index in subscript digits (`a`, `ã`, `a₁`, `ã₁`). No name holds an ASCII
digit, so no name meets an anchor numeral (`i0`, `i1`) or a name a checker
mints for itself (`v1`, `b1`); the letters v, V, w and W, which spell the
processing's own names, are no preferred letters.

`Namer` gives the names. It reads the atoms of an expression premises first,
then the conclusion; among the premises, those whose input variables no other
premise outputs come first, then the next layer of this dataflow, ties in order
of appearance. A variable takes the letters of the first slot that gives some,
the slots of `in` and `=` last (`LAST_RESORT`): the first free letter of the
list, then the list again with index 1 (`a₁`, `b₁`, …), then index 2, and so
on. A compiled name's slot gives the letters of the slot its parameter fills in
the name's definition (`inherited_letters`). A proof keeps its theorem's names.
There is no default letter: a variable no slot names keeps its processing name,
and the processing stops on it (`process_proof_graphs.name_book`).
"""

import re
from functools import lru_cache

# The names the processing gives variables before their book names: v1 and V1 for a
# variable of a proof or a theorem, w1 and W1 for a variable bound inside one expression.
PROCESSING_NAME = re.compile(r"[vVwW][0-9]+")
# A processing name standing anywhere in a cell of the processed graph.
PROCESSING_NAME_IN_TEXT = re.compile(r"(?<![A-Za-z0-9_])[vVwW][0-9]+(?![0-9])")
_ARGUMENT = re.compile(r"(?<=[\[,])([^,\[\]]+)(?=[\],])")
_PROC_ALL_RE = re.compile(r"(?<=[\[,])([vVwW][0-9]+)(?:_copy)*(?=[\],])")
_PROC_VV_RE = re.compile(r"(?<=[\[,])([vV][0-9]+)(?:_copy)*(?=[\],])")
_PROC_WW_RE = re.compile(r"(?<=[\[,])([wW][0-9]+)(?:_copy)*(?=[\],])")
_ATOM = re.compile(r"\(([A-Za-z][A-Za-z0-9_]*|=)\[([^\[\]]+)\]\)")
_COPY = "_copy"
# A row or dependency naming an integration goal: the goal's expression with this suffix.
INTEGRATION_GOAL = "_integration_goal"

# The bound mark: a combining tilde over the letter (ã).
TILDE = "̃"
# The index digits: when every letter of a list is taken, the list again with index 1, 2, ...
SUBSCRIPT_DIGITS = "₀₁₂₃₄₅₆₇₈₉"
# The letters of the processing's own names (v1, w1): no preferred letter.
PROCESSING_LETTERS = "vVwW"
# The typing and equality relations: their slots give letters only to a variable no other slot names, so
# a typing premise (a ∈ ℕ), which comes first, does not take the letters of the slots that say what a is.
LAST_RESORT = ("in", "=")


def is_letter(text):
    """@brief Whether a text is a valid preferred letter: exactly one Latin letter.

    @details
    A preferred letter is one ASCII letter, upper or lower case: it is the
    whole name of the first variable that takes it, and with the bound mark
    and an index it spells every other one (`ã₁`).

    @param text One entry of a slot's preferred letters.
    @return True for one letter A-Z or a-z, False otherwise.
    """
    return isinstance(text, str) and len(text) == 1 and ("a" <= text <= "z" or "A" <= text <= "Z")


def letter_list(text):
    """@brief The entries of a slot's preferred letters, as the editor stores them.

    @details
    The editor stores a slot's letters as one text, the letters in order of
    preference separated by commas (`a,b,c,d,e`); spaces around them are
    ignored. The entries are not checked here: Compile checks each is one
    Latin letter other than v, V, w and W (`configurator.mpl_check`).

    @param text The slot's `preferred_name` text.
    @return The entries in order, empty ones dropped.
    """
    return [entry.strip() for entry in text.split(",") if entry.strip()]


def subscript(number):
    """@brief Spell an index in subscript digits: 12 gives ₁₂.

    @details
    An index tells apart the variables that take one letter (`a`, `a₁`,
    `a₂`). It is spelled in the subscript digits U+2080..U+2089, so a name
    never holds an ASCII digit.

    @param number The index, at least 1.
    @return The index in subscript digits.
    """
    assert isinstance(number, int) and number >= 1, f"an index counts from 1: {number!r}"
    return "".join(SUBSCRIPT_DIGITS[int(digit)] for digit in str(number))


def with_bound_mark(name):
    """@brief The name a bound variable carries: ã for a, ã₁ for a₁.

    @details
    The tilde follows the letter, before the index, as the combining mark of
    that letter. A theorem cited inside a proof carries it on every variable,
    so removing the marks gives the theorem list's entry.

    @param name A book name without the mark.
    @return The name with the mark after its letter.
    """
    assert name and is_letter(name[0]) and TILDE not in name, f"not an unmarked book name: {name!r}"
    return name[0] + TILDE + name[1:]


def split_copy(token):
    """@brief Split a copy's name into the name it copies and its copy suffixes.

    @details
    The prover names a copy of a variable `<name>_copy`, a copy of a copy
    `<name>_copy_copy`; a copy keeps the name of the variable it copies.

    @param token An argument of an expression.
    @return The copied name and the suffixes: (`v3`, `_copy`) for `v3_copy`, (`v3`, ``) for `v3`.
    """
    if not token.endswith(_COPY):
        return token, ""
    base = token[:-len(_COPY)]
    while base.endswith(_COPY):
        base = base[:-len(_COPY)]
    return base, token[len(base):]


def _expression_end(text, start):
    """@brief Where the expression starting at a position ends.

    @details
    An expression is an atom or a compound in parentheses, possibly negated
    by leading `!` signs; it ends at the parenthesis matching its first one.

    @param text Text holding the expression.
    @param start Position of its first character, `(` or `!`.
    @return Position of its last character, the matching `)`.
    @invariant An expression starts there and its parentheses balance (asserted).
    """
    while text[start] == "!":
        start += 1
    assert text[start] == "(", f"no expression at {start} of {text}"
    depth = 0
    for position in range(start, len(text)):
        if text[position] == "(":
            depth += 1
        elif text[position] == ")":
            depth -= 1
            if depth == 0:
                return position
    assert False, f"unbalanced expression: {text}"


def implication_chain(expression):
    """@brief The premises and the conclusion of an implication chain.

    @details
    `(>[b1]P1(>[b2]P2C))` gives the premises `P1`, `P2` and the conclusion
    `C`: an implication is peeled while the conclusion is one again. Any
    other text, a scope text among them, is a conclusion without premises.

    @param expression An expression, or a scope text holding expressions.
    @return The premises in order and the conclusion.
    @invariant Each peeled implication is exactly its binders, premise and conclusion (asserted).
    """
    premises = []
    while expression.startswith("(>["):
        premise_start = expression.index("]", 3) + 1
        premise_end = _expression_end(expression, premise_start)
        conclusion_end = _expression_end(expression, premise_end + 1)
        assert conclusion_end == len(expression) - 2 and expression[-1] == ")", \
            f"not one implication: {expression}"
        premises.append(expression[premise_start:premise_end + 1])
        expression = expression[premise_end + 1:conclusion_end + 1]
    return premises, expression


def atoms(text):
    """@brief The atoms of a text, in order of appearance.

    @details
    An atom is a name with its arguments, `(in3[a,b,c,+])` or `(=[a,b])`.
    Implications, conjunctions and negations around atoms are no atoms, and
    the binder list of an implication holds no arguments of an atom.

    @param text An expression or a scope text.
    @return (name, arguments) of every atom, in order.
    """
    return [(match.group(1), match.group(2).split(",")) for match in _ATOM.finditer(text)]


def _free_name(letters, used, bound):
    """@brief The name a variable takes from its slot's letters, given the names in use.

    @details
    The first letter of the list that is free, then the list again with
    index 1 (`a₁`, `b₁`, …), then index 2, and so on. A bound variable's names
    carry the tilde.

    @param letters The slot's letters, in order of preference.
    @param used Names in use, the constants among them.
    @param bound True for a variable bound inside one expression.
    @return The name.
    """
    mark = TILDE if bound else ""
    index = 0
    while True:
        for letter in letters:
            name = letter + mark + (subscript(index) if index else "")
            if name not in used:
                return name
        index += 1


def inherited_letters(head, index, configured, definitions, memo):
    """@brief The letters a slot gives its variables, through compiled names.

    @details
    A configured MPL's slot gives the letters the MPL editor set (none when it
    set none). A compiled name (`and0`, `implication122`, …) is no configured
    MPL: its slot gives the letters of the first slot holding the slot's
    parameter in the name's definition, the slots of `in` and `=` last, found
    the same way, so a set the definition reads as `x ∈ X` takes the letters
    of `in`'s second slot. Answers are kept in `memo`.

    @param head An atom's name.
    @param index The slot's position, from 0.
    @param configured MPL name → its slots' letters (an empty tuple for a slot without letters), every configured
           MPL included.
    @param definitions Compiled name → definition with `signature` and `elements` (the shared GL binary registry).
    @param memo (head, index) → letters, shared between calls.
    @return The letters, in order of preference; empty when no slot gives any.
    @invariant Every head is a configured MPL or a compiled name (asserted).
    """
    key = (head, index)
    if key not in memo:
        memo[key] = ()
        found = ()
        if head in configured:
            found = configured[head][index]
        else:
            assert head in definitions, f"{head} is neither a configured MPL nor a compiled name"
            definition = definitions[head]
            parameter = _ARGUMENT.findall(definition["signature"])[index]
            holders = [(operator, position) for element in definition["elements"]
                       for operator, arguments in atoms(element)
                       for position, argument in enumerate(arguments) if argument == parameter]
            for operator, position in sorted(holders, key=lambda holder: holder[0] in LAST_RESORT):
                found = inherited_letters(operator, position, configured, definitions, memo)
                if found:
                    break
        memo[key] = found
    return memo[key]


class Namer:
    """@brief Names variables of the processed proof graph by the letters of their slots."""

    def __init__(self, descriptions, definitions):
        """@brief Read the letters and roles of the slots.

        @details
        A configured MPL gives each slot its letters (`preferred_names`, slot
        name → letters in order of preference) and its role (input, output).
        A compiled name (`and0`, `existence2`, …) gives the letters of the slots
        its parameters fill in its definition (`inherited_letters`). The
        arguments of the anchors are the constants of the proofs.

        @param descriptions MPL name → `configuration_reader.ExpressionDescription`.
        @param definitions Compiled name → definition with `signature` and
               `elements`, as the shared GL binary registry stores it.
        """
        self._definitions = definitions
        self._memo = {}
        self._letters = {}
        self._slots = {}
        self._inputs = {}
        self._outputs = {}
        constants = set()
        for name, description in descriptions.items():
            slots = _ARGUMENT.findall(description.short_mpl_raw)
            self._slots[name] = slots
            self._letters[name] = tuple(tuple(description.preferred_names.get(slot, ())) for slot in slots)
            self._inputs[name] = tuple(description.indices_input_args)
            self._outputs[name] = tuple(description.indices_output_args)
            if name.startswith("Anchor"):
                constants.update(slots)
        self.constants = frozenset(constants)

    def letters(self, operator, index):
        """@brief The letters a slot gives its variables, in order of preference.

        @param operator The atom's name.
        @param index The slot's position, from 0.
        @return The slot's letters (`inherited_letters`); empty when the slot gives none.
        @invariant An atom of a configured MPL has the MPL's arity (asserted).
        """
        letters = self._letters.get(operator)
        assert letters is None or index < len(letters), f"{operator} has {len(letters)} slots, not {index + 1}"
        return inherited_letters(operator, index, self._letters, self._definitions, self._memo)

    def slots_of(self, text, variable):
        """@brief The slots a variable stands in, for a report on a variable no slot names.

        @param text An expression or a scope text.
        @param variable A processing name.
        @return `MPL.slot` for every slot holding the variable (or a copy of it), sorted.
        """
        return sorted({f"{operator}.{self._slots[operator][index]}" if operator in self._slots else operator
                       for operator, arguments in atoms(text) for index, argument in enumerate(arguments)
                       if split_copy(argument)[0] == variable})

    def _flow(self, premise, roles):
        """@brief The variables a premise holds in slots of one role.

        @param premise The premise's atoms.
        @param roles MPL name → positions of the slots of the role.
        @return The copied names (`split_copy`) in those slots, the constants left out.
        """
        found = set()
        for operator, arguments in premise:
            for index in roles.get(operator, ()):
                base = split_copy(arguments[index])[0]
                if base not in self.constants:
                    found.add(base)
        return found

    def ordered_atoms(self, expression):
        """@brief The atoms of an expression in naming order.

        @details
        The premises of the implication chain come first, by layers of their
        dataflow: a premise none of whose input variables another remaining
        premise outputs belongs to the current layer. The layer's premises
        leave in order of appearance, and the next layer follows; when no
        premise qualifies (a cycle), the first remaining one forms the layer.
        The conclusion's atoms come last. Anchors and compiled names have no
        roles. An integration goal's marker (`INTEGRATION_GOAL`) is read as
        its goal's expression.

        @param expression An expression, an integration goal's marker or a scope text.
        @return (name, arguments) of every atom, in naming order.
        """
        if expression.endswith(INTEGRATION_GOAL):
            expression = expression[:-len(INTEGRATION_GOAL)]
        premises, conclusion = implication_chain(expression)
        units = [atoms(premise) for premise in premises]
        inputs = [self._flow(unit, self._inputs) for unit in units]
        outputs = [self._flow(unit, self._outputs) for unit in units]
        order = []
        remaining = list(range(len(units)))
        while remaining:
            layer = [one for one in remaining
                     if not any(inputs[one] & outputs[other] for other in remaining if other != one)]
            layer = layer or remaining[:1]
            order.extend(layer)
            remaining = [one for one in remaining if one not in layer]
        return [atom for one in order for atom in units[one]] + atoms(conclusion)

    def name(self, expression, variables, taken, bound=False):
        """@brief Name variables of an expression by the letters of their slots.

        @details
        Each variable takes the letters of the first slot giving some that
        holds it in naming order (`ordered_atoms`), the slots of `in` and `=`
        only when no other slot names it (`LAST_RESORT`); a copy
        (`split_copy`) counts as the variable it copies. The names follow in
        that order, each
        the first free one of its letters (`_free_name`). There is no default
        letter: a variable that no slot names gets no name here and keeps its
        processing name, on which the processing stops.

        @param expression The expression the variables stand in.
        @param variables The variables to name, in a fixed order, without repeats.
        @param taken Names in use: the constants and earlier names.
        @param bound True for variables bound inside the expression (the tilde).
        @return Variable → name, for every variable a slot names.
        """
        wanted = set(variables)
        assert len(wanted) == len(variables), f"repeated variables {variables}"
        letters = {}
        walk = self.ordered_atoms(expression)
        for last in (False, True):
            for operator, arguments in walk:
                if (operator in LAST_RESORT) != last:
                    continue
                for index, argument in enumerate(arguments):
                    base = split_copy(argument)[0]
                    if base in wanted and base not in letters:
                        slot_letters = self.letters(operator, index)
                        if slot_letters:
                            letters[base] = slot_letters
        used = set(taken)
        names = {}
        for variable, slot_letters in letters.items():
            names[variable] = _free_name(slot_letters, used, bound)
            used.add(names[variable])
        return names

    def theorem_names(self, expression):
        """@brief Name the variables of a theorem.

        @details
        Every processing name (`PROCESSING_NAME`) of the theorem is a variable
        of it, and the constants are taken.

        @param expression The theorem, an anchored implication.
        @return Processing name → book name, for every variable a slot names.
        """
        return self.name(expression, processing_names(expression), self.constants)


@lru_cache(maxsize=65536)
def _processing_names_cached(text, kinds="vVwW"):
    """@brief Cached helper extracting unique processing names from a text.

    @details Matches argument-position `[vVwW][0-9]+(?:_copy)*` tokens directly
    and deduplicates in first-appearance order as an immutable tuple.

    @param text An expression or a scope text containing `[`.
    @param kinds The allowed initial characters (default `"vVwW"`).
    @return Tuple of unique base processing names in order of first appearance.
    """
    if kinds == "vVwW":
        return tuple(dict.fromkeys(_PROC_ALL_RE.findall(text)))
    if kinds == "vV":
        return tuple(dict.fromkeys(_PROC_VV_RE.findall(text)))
    if kinds == "wW":
        return tuple(dict.fromkeys(_PROC_WW_RE.findall(text)))
    return tuple(dict.fromkeys(base for base in _PROC_ALL_RE.findall(text) if base[0] in kinds))


def processing_names(text, kinds="vVwW"):
    """@brief The processing names a text holds, in order of first appearance.

    @param text An expression or a scope text.
    @param kinds The initials to collect: `vV` for proof variables, `wW` for bound ones.
    @return The names (a copy counts as the name it copies), without repeats.
    """
    if "[" not in text:
        return []
    return list(_processing_names_cached(text, kinds))


def rename(text, names):
    """@brief Replace the processing names of a text by book names.

    @details
    Every argument and binder that is a processing name with a book name, or
    a copy of one, is replaced; a copy keeps its suffix (`a_copy`). Other
    arguments stay, a processing name without a book name among them: the
    processing stops on it (`process_proof_graphs.name_book`).

    @param text An expression or a scope text.
    @param names Processing name → book name.
    @return The renamed text.
    """
    if not names or "[" not in text:
        return text

    def replace(match):
        token = match.group(1)
        base, copies = split_copy(token)
        mapped = names.get(base)
        return token if mapped is None else mapped + copies
    return _ARGUMENT.sub(replace, text)
