# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The template language of the MPLs' common notation, shared by the MPL editor and the proof books.

Every MPL says in its folder's `interfaces.json` how it reads in common
notation (its `notation`, checked by `configurator.notation`).  A reading
is a template in a small LaTeX subset over the MPL's slot names.  `parse`
reads a template into nodes; `visu_helpers.ReadableForm` lays the nodes out
in the books' spelling: HTML for the proof pages and the MPL editor's
common notation, Unicode text for titles and the editor's previews.

The language:
- `{a}` is the argument of slot `a`;
- the commands of `SYMBOLS` become symbols (`\\le` ≤, `\\in` ∈, `\\cup` ∪,
  `\\cdot` ·, `\\to` →, `\\{` and `\\}` braces, ...), those of `NAMES` names
  (`\\gcd`, `\\min`, `\\max`, `\\bmod` mod);
- `\\text{...}` holds the words of a sentence, `\\mathrm{...}` and
  `\\operatorname{...}` a name; `\\mathbb{N}` is ℕ (also Z, Q, R, C);
- `x_0` and `x^2` set a subscript or a superscript; `{a}^{{n}}` sets the
  argument of one slot as the superscript (a power, aⁿ), `{x}_{{i}}` as the
  subscript;
- `\\prod_{i=0}^{k}` and `\\sum_{i=0}^{k}` set a product or sum with stacked
  bounds (both bounds or none) before the term it applies to;
- `\\mbox{...}` keeps a unit on one line at every width (an interval, a
  set, a pair); `f|_{...}` is the restriction of `f`; `\\\\` starts the
  reading's next line;
- every other character is kept as written, and a run of spaces is one space.

The layout follows the reading's own structure: a reading that opens with
∀, ∃ or ∄ has its binder (up to the first `:` outside brackets) on one line;
∧ outside brackets separates the parts of a conjunction, each kept on one
line, which the books set one under the other; `+`, `\\cdot`, `\\operatorname{div}`,
`\\bmod` and a slot standing between two operands build terms, so an
argument that is itself a sum or product gets its parentheses.
"""

import re
from dataclasses import dataclass

# Commands without an argument and the symbol they become.
SYMBOLS = {
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "lt": "<", "gt": ">", "ne": "≠", "neq": "≠",
    "nleq": "≰", "ngeq": "≱", "nless": "≮", "ngtr": "≯", "ll": "≪", "gg": "≫", "mid": "∣", "nmid": "∤",
    "in": "∈", "notin": "∉", "ni": "∋", "subseteq": "⊆", "nsubseteq": "⊈", "subset": "⊂", "supseteq": "⊇",
    "equiv": "≡", "approx": "≈", "cup": "∪", "cap": "∩", "setminus": "∖", "times": "×", "cdot": "·",
    "pm": "±", "circ": "∘", "to": "→", "mapsto": "↦", "Rightarrow": "⇒", "Leftrightarrow": "⇔",
    "iff": "⟺", "forall": "∀", "exists": "∃", "nexists": "∄", "land": "∧", "wedge": "∧", "lor": "∨",
    "vee": "∨", "neg": "¬", "lnot": "¬", "emptyset": "∅", "varnothing": "∅", "infty": "∞",
    "ldots": "…", "dots": "…", "cdots": "⋯", "colon": ":", "{": "{", "}": "}",
}
# Commands that are spaces.
SPACES = frozenset({" ", "quad"})
# Commands without an argument that become a name, set upright.
NAMES = {"gcd": "gcd", "min": "min", "max": "max", "bmod": "mod"}
DOUBLE_STRUCK = {"N": "ℕ", "Z": "ℤ", "Q": "ℚ", "R": "ℝ", "C": "ℂ"}
BIG_OPERATORS = {"prod": "∏", "sum": "∑"}
SUBSCRIPTS = dict(zip("0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"))
SUPERSCRIPTS = dict(zip("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"))
QUANTIFIERS = frozenset({"∀", "∃", "∄"})

# The fixed readings of the atomic MPLs, over their slot names 1, 2, ...
ATOMIC_SLOTS = {"in": ("1", "2"), "=": ("1", "2"), "in2": ("1", "2", "3"), "in3": ("1", "2", "3", "4")}
ATOMIC_NOTATIONS = {
    "in": {"reads": "{1} \\in {2}", "negated": "{1} \\notin {2}"},
    "=": {"reads": "{1} = {2}", "negated": "{1} \\ne {2}"},
    "in2": {"reads": "{3}({1}) = {2}", "negated": "{3}({1}) \\ne {2}"},
    "in3": {"by": "4", "cases": {"+": {"reads": "{1} + {2} = {3}", "negated": "{1} + {2} \\ne {3}"},
                                 "*": {"reads": "{1} \\cdot {2} = {3}", "negated": "{1} \\cdot {2} \\ne {3}"}},
            "otherwise": {"reads": "{4}({1}, {2}) = {3}", "negated": "{4}({1}, {2}) \\ne {3}"}},
}


@dataclass(frozen=True)
class Slot:
    """`{name}`: the argument of a slot."""

    name: str


@dataclass(frozen=True)
class Glyph:
    """A symbol: a command's symbol or a character written in the template."""

    text: str


@dataclass(frozen=True)
class Letters:
    """A run of letters or a run of digits written in the template: an operand."""

    text: str


@dataclass(frozen=True)
class Words:
    """`\\text{...}`: the words of a sentence."""

    text: str


@dataclass(frozen=True)
class Name:
    """An upright name: `\\gcd`, `\\min`, `\\mathrm{...}`, `\\operatorname{...}`, ..."""

    text: str


@dataclass(frozen=True)
class DoubleStruck:
    """`\\mathbb{N}` and its siblings."""

    letter: str


@dataclass(frozen=True)
class Space:
    """A run of spaces."""


@dataclass(frozen=True)
class Script:
    """A subscript or superscript of letters and digits."""

    text: str
    superscript: bool


@dataclass(frozen=True)
class SlotScript:
    """A subscript or superscript that is the argument of one slot: `{a}^{{n}}` (a power), `{x}_{{i}}`."""

    slot: str
    superscript: bool


@dataclass(frozen=True)
class Big:
    """A product or sum: its symbol and, with bounds, its index and the nodes of both bounds."""

    symbol: str
    index: str | None
    lower: tuple
    upper: tuple


@dataclass(frozen=True)
class Box:
    """`\\mbox{...}`: a unit kept on one line."""

    content: tuple


@dataclass(frozen=True)
class Restriction:
    """`|_{...}`: the restriction of the operand before it to a domain."""

    content: tuple


@dataclass(frozen=True)
class Break:
    """`\\\\`: the reading's next line."""


_LETTERS = re.compile(r"[A-Za-z]+")
_DIGITS = re.compile(r"[0-9]+")
_OPENING, _CLOSING = frozenset("([{"), frozenset(")]}")


class _Parser:
    """One template read into nodes, with the problems found on the way."""

    def __init__(self, template, slots):
        """
        @brief Start reading a template.

        @param template The template text.
        @param slots The MPL's slot names.
        """
        self.source, self.slots = template, list(slots)
        self.at, self.problems = 0, []

    def problem(self, message, at=None):
        """
        @brief Record a problem at a character of the template, counted from 1.

        @param message The problem.
        @param at Index of the character; the cursor's when None.
        """
        self.problems.append(f"{message} (character {(self.at if at is None else at) + 1})")

    def nodes(self, opened=None):
        """
        @brief The nodes up to the brace that closes the group opened at `opened`, or to the end.

        @details Inside a group the closing brace is consumed; a group that is
        never closed is a problem at its opening brace, and a `}` outside
        every group is a problem where it stands.

        @param opened Index of the group's opening brace; None for the whole template.
        @return The list of nodes.
        """
        out = []
        while self.at < len(self.source):
            char = self.source[self.at]
            if char == "}":
                self.at += 1
                if opened is not None:
                    return out
                self.problem("this } closes nothing; write \\} for a brace", self.at - 1)
            elif char == "\\":
                node = self.command(opened)
                if node is not None:
                    out.append(node)
            elif char == "{":
                out.append(self.slot())
            elif char in "_^":
                out.append(self.script(char == "^"))
            elif char == "|" and self.source[self.at + 1:self.at + 2] == "_":
                out.append(self.restriction(out))
            elif char.isspace():
                while self.at < len(self.source) and self.source[self.at].isspace():
                    self.at += 1
                out.append(Space())
            elif _LETTERS.match(self.source, self.at) or _DIGITS.match(self.source, self.at):
                run = (_LETTERS.match(self.source, self.at) or _DIGITS.match(self.source, self.at)).group(0)
                # A letter the reading writes itself may be any letter: where it meets a variable of the
                # same letter, the books write another one (`visu_helpers._reading_letter_map`).
                out.append(Letters(run))
                self.at += len(run)
            else:
                out.append(Glyph(char))
                self.at += 1
        if opened is not None:
            self.problem("this { is never closed", opened)
        return out

    def group(self):
        """
        @brief The raw text of the `{...}` group at the cursor (no nesting), or None after a problem.

        @return The text between the braces.
        """
        if self.source[self.at:self.at + 1] != "{":
            self.problem("a {…} argument is missing here")
            return None
        end = self.source.find("}", self.at + 1)
        nested = self.source.find("{", self.at + 1)
        if end < 0 or 0 <= nested < end:
            self.problem("this { is never closed" if end < 0 else "a {…} holds a slot name or words, no braces")
            self.at = len(self.source)
            return None
        text = self.source[self.at + 1:end]
        self.at = end + 1
        return text

    def nested(self):
        """
        @brief The nodes of the `{...}` group at the cursor, a template of its own; a single character without braces.

        @return The list of nodes.
        """
        if self.source[self.at:self.at + 1] == "{":
            opened = self.at
            self.at += 1
            return self.nodes(opened)
        if self.at >= len(self.source):
            self.problem("a {…} argument is missing here")
            return []
        start = self.at
        self.at += 1
        inner = _Parser(self.source[start], self.slots)
        found = inner.nodes()
        self.problems += [re.sub(r"\(character \d+\)$", f"(character {start + 1})", p) for p in inner.problems]
        return found

    def slot(self):
        """
        @brief The slot `{name}` at the cursor.

        @return A `Slot`, or a `Glyph` of the text after a problem.
        """
        start = self.at
        name = self.group()
        if name is None:
            return Glyph("")
        if name not in self.slots:
            self.problem(f"{{{name}}} is not a slot of the MPL ({', '.join(self.slots)}); "
                         "write \\{ and \\} for braces", start)
            return Glyph(name)
        return Slot(name)

    def command(self, opened):
        """
        @brief The command at the cursor (a backslash).

        @param opened Index of the enclosing group's brace, None at the top level.
        @return Its node, or None after a problem.
        """
        start = self.at
        self.at += 1
        match = _LETTERS.match(self.source, self.at)
        name = match.group(0) if match else self.source[self.at:self.at + 1]
        self.at += len(name)
        if name == "\\":
            if opened is not None:
                self.problem("a line break \\\\ stands between the lines of the reading, not inside {…}", start)
                return None
            return Break()
        if name in SYMBOLS:
            return Glyph(SYMBOLS[name])
        if name in SPACES:
            return Space()
        if name in NAMES:
            return Name(NAMES[name])
        if name == "text":
            words = self.group()
            return None if words is None else Words(re.sub(r"\s+", " ", words))
        if name in ("mathrm", "operatorname"):
            words = self.group()
            return None if words is None else Name(words)
        if name == "mathbb":
            letter = self.group()
            if letter is None:
                return None
            if letter not in DOUBLE_STRUCK:
                self.problem(f"\\mathbb{{{letter}}}: one of {', '.join(DOUBLE_STRUCK)}", start)
                return None
            return DoubleStruck(letter)
        if name == "mbox":
            return Box(tuple(self.nested()))
        if name in BIG_OPERATORS:
            return self.big(name, start)
        self.problem(f"\\{name} is not a command of the notation", start)
        return None

    def big(self, name, start):
        """
        @brief A product or sum after its command: its bounds, and a check that a term follows.

        @param name `prod` or `sum`.
        @param start Index of the command's backslash.
        @return The `Big` node.
        """
        limits = {}
        while self.source[self.at:self.at + 1] in ("_", "^") and self.source[self.at] not in limits:
            mark = self.source[self.at]
            self.at += 1
            limits[mark] = self.nested()
        index, lower = None, ()
        if limits:
            if set(limits) != {"_", "^"}:
                self.problem(f"\\{name} takes both bounds, as in \\{name}_{{i=0}}^{{k}}, or none", start)
            lower = [node for node in limits.get("_", []) if node != Space()]
            if len(lower) >= 2 and isinstance(lower[0], Letters) and len(lower[0].text) == 1 \
                    and lower[0].text.isalpha() and lower[1] == Glyph("="):
                index = lower[0].text
                lower = limits["_"][limits["_"].index(Glyph("=")) + 1:]
            elif "_" in limits:
                self.problem(f"the lower bound of \\{name} names its index, as in \\{name}_{{i=0}}^{{k}}", start)
        rest = self.source[self.at:].lstrip()
        if not (rest[:1] == "{" or rest[:1].isalnum()):
            self.problem(f"\\{name} needs the term it applies to after it, as in \\{name}_{{i=0}}^{{k}} {{f}}(i)", start)
        return Big(BIG_OPERATORS[name], index, tuple(trimmed(lower)), tuple(trimmed(limits.get("^", []))))

    def restriction(self, before):
        """
        @brief The restriction `|_{...}` at the cursor, which follows its function directly.

        @param before The nodes read so far in this group.
        @return The `Restriction` node.
        """
        start = self.at
        self.at += 2
        if not before or not isinstance(before[-1], (Slot, Letters)):
            self.problem("a restriction |_{…} follows its function directly, as in {f}|_{\\le {n}}", start)
        return Restriction(tuple(self.nested()))

    def script(self, superscript):
        """
        @brief The subscript or superscript at the cursor.

        @param superscript True for `^`.
        @return The `Script` node.
        """
        kind, forms = ("superscript", SUPERSCRIPTS) if superscript else ("subscript", SUBSCRIPTS)
        start = self.at
        self.at += 1
        if self.source[self.at:self.at + 2] == "{{":
            # The script is the argument of one slot, `^{{n}}`: a template group holding exactly that slot.
            opened = self.at
            self.at += 1
            inner = trimmed(self.nodes(opened))
            if len(inner) != 1 or not isinstance(inner[0], Slot):
                self.problem(f"a {kind} of braces holds one slot, as in {{a}}^{{{{n}}}}", start)
                return Script("", superscript)
            return SlotScript(inner[0].name, superscript)
        if self.source[self.at:self.at + 1] == "{":
            text = self.group()
            text = "" if text is None else text
        else:
            text = self.source[self.at:self.at + 1]
            self.at += 1
        missing = [c for c in text if c not in forms]
        if not text or missing:
            self.problem(f"a {kind} holds letters and digits that have a {kind} form; "
                         f"{' '.join(missing) or 'nothing'} has none", start)
        return Script(text, superscript)


def trimmed(nodes):
    """
    @brief The nodes without the spaces at both ends.

    @param nodes A sequence of nodes.
    @return The trimmed list.
    """
    nodes = list(nodes)
    while nodes and nodes[0] == Space():
        nodes.pop(0)
    while nodes and nodes[-1] == Space():
        nodes.pop()
    return nodes


def parse(template, slots):
    """
    @brief Read a template into nodes.

    @details Every problem is located by its character, counted from 1: an
    unknown command or slot, a brace that closes nothing or is never closed,
    a script without a Unicode form, a product without its index or its
    term, a restriction away from its function, a line break inside braces.

    @param template The template text.
    @param slots The MPL's slot names.
    @return A pair (nodes as a tuple without spaces at both ends, list of problems).
    """
    parser = _Parser(template, slots)
    nodes = parser.nodes()
    return tuple(trimmed(nodes)), parser.problems


def readings(notation):
    """
    @brief Every (label, reading) of a notation: its own, or one per case and the otherwise one.

    @param notation A notation (templates as text or as nodes).
    @return A list of pairs; the label is "" for a notation of one reading.
    """
    if "by" in notation:
        parts = [(f"case {value}", reading) for value, reading in notation["cases"].items()]
        return parts + ([("otherwise", notation["otherwise"])] if "otherwise" in notation else [])
    return [("", notation)]


def choose(notation, arguments):
    """
    @brief The reading of a notation for an atom's arguments.

    @param notation A notation (templates as text or as nodes).
    @param arguments Dict slot name -> the atom's argument.
    @return The reading (a dict with `reads` and maybe `negated`), or None when the
        notation reads by a slot whose value has no case and there is no otherwise reading.
    """
    if "by" not in notation:
        return notation
    return notation["cases"].get(arguments[notation["by"]], notation.get("otherwise"))


def parse_notation(notation, slots):
    """
    @brief A notation with every template read into nodes.

    @param notation A notation as `interfaces.json` holds it (its shape checked).
    @param slots The MPL's slot names.
    @return A pair (the notation with node tuples in place of the templates, list of problems by template).
    """
    problems = []

    def parsed(reading, label):
        out = {}
        for key in ("reads", "negated"):
            if key in reading:
                out[key], found = parse(reading[key], slots)
                problems.extend(f"{label}{key}: {p}" for p in found)
        return out

    if "by" not in notation:
        return parsed(notation, ""), problems
    result = {"by": notation["by"], "cases": {value: parsed(reading, f"case {value}: ")
                                              for value, reading in notation["cases"].items()}}
    if "otherwise" in notation:
        result["otherwise"] = parsed(notation["otherwise"], "otherwise: ")
    return result, problems
