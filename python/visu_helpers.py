# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Readable form of MPL for the HTML proof export, plus anchor expansion.

The grey "Readable version" lines of the proof pages are built here: the
caption under every chapter title, the RULE / APPLIED line under every
implication row and the reformulation lines. Expressions are parsed with the
strict MPL parser of `proof_export.mpl`; numbered compiled names (`and<N>`,
`or<N>`, `existence<N>`, `implication<N>`) are unfolded from the GL binaries
until a named definition is met; every MPL renders through its notation, the
common-notation template its MPL folder's `interfaces.json` gives it (the
template language is `notation_template`), and a named definition is never
unfolded; and an implication
chain renders as "from <conditions> follows <head>" after the variables that
its premises define (`f(a) = b`, `a + b = c`, a fold, a quotient or a
remainder) have been substituted into the rest.

Every caption has two spellings: HTML for the pages and plain Unicode text for
the browser-tab title.
"""

from __future__ import annotations

from common_proof_view import mode_link_attributes, original_copy_name

import html as html_lib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import expression_utils
import notation_template
from preferred_names import LAST_RESORT, SUBSCRIPT_DIGITS, TILDE, inherited_letters, subscript
from proof_export.mpl import (Atom, Conjunction, Implication, Negation,
                              map_arguments, parse_mpl)


# ---------------------------------------------------------------------------
# Spelling: the two output forms
# ---------------------------------------------------------------------------

_SUBSCRIPT_DIGITS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_FROM_SUBSCRIPT_DIGITS = str.maketrans(SUBSCRIPT_DIGITS, "0123456789")
_INDEXED_TOKEN = re.compile(r"([vVwWyY])(\d+)((?:_copy)*)")
# A name of the books (`preferred_names`): a letter, the bound mark, an index in
# subscript digits, copies (`a`, `ã₁`, `b_copy`).
_BOOK_NAME = re.compile(r"([A-Za-z])(" + TILDE + r"?)([" + SUBSCRIPT_DIGITS + r"]*)((?:_copy)*)")
_ANCHOR_NUMERAL = re.compile(r"i(\d+)((?:_copy)*)")
_COMPILED_NAME = re.compile(r"(and|or|existence|implication)\d+")
# Relations whose MPL already reads plainly; a row showing one needs no
# "READS:" caption.
_PLAIN_RELATIONS = frozenset({"in", "=", "in2", "in3", "preorder", "strictOrder"})


def _leading_span_end(html: str) -> int:
    """
    @brief Find where the span that opens a formula fragment closes.

    @details Formula HTML nests only `span` elements (a fence's vector curve
    is an `svg` inside a span), so counting opening and closing span tags
    from the start finds the end of the first element. The fragment must
    begin with a span that closes inside it.

    @param html Formula HTML that begins with a `span` element.
    @return Index just past the closing tag of the leading span.
    """
    assert html.startswith("<span"), "the fragment must begin with a span"
    depth = 0
    for tag in re.finditer(r"</?span\b[^>]*>", html):
        depth += -1 if tag.group().startswith("</") else 1
        if depth == 0:
            return tag.end()
    assert False, f"Unclosed leading span in formula HTML: {html!r}"


# Combining accents in literal text; book-variable display uses a hat.
_MARKED = re.compile("([A-Za-z0-9])([\u0302\u0303]+)")
_COPY_MARKS = re.compile("ᶜ+")
_MULTI_SPACE = re.compile(r" {2,}")
# The spacing forms of the combining marks, drawn above a digit.
_SPACING_MARKS = {"\u0302": "\u02c6", "\u0303": "\u02dc"}
# A word whose hyphens each stand between two letters or digits (`ripple-carry`), kept as one group by `split`.
_HYPHENATED = re.compile(r"([^\W_]+(?:-[^\W_]+)+)")
_EXPANDED_DEFINITION = None


def _html_marks(text: str) -> str:
    """
    @brief Render accents and copy superscripts in escaped HTML.

    @details The page font (Palatino, which stands in when Newsreader is
    absent) has no mark positioning: it draws a combining tilde or hat beside
    the base and into a capital letter. A marked letter keeps its marks and
    takes a font that places them (`rf-acc`: Cambria Math, Cambria, STIX Two
    Text), so the text copies as written. No font places a mark over a digit,
    so a marked digit is written plain and the style draws the spacing forms
    above it (`rf-acc-digit`, `data-acc`). A run of Unicode superscript c
    characters becomes one superscript element marking a copied symbol.

    @param text Escaped HTML text.
    @return The text with every marked letter or digit wrapped.
    """
    if "\u0302" not in text and "\u0303" not in text and _COPY_MARK not in text:
        return text
    if "\u0302" in text or "\u0303" in text:
        def wrap(match):
            base, marks = match.group(1), match.group(2)
            if base.isdigit():
                spacing = "".join(_SPACING_MARKS[mark] for mark in marks)
                return f'<span class="rf-acc-digit" data-acc="{spacing}">{base}</span>'
            return f'<span class="rf-acc">{base}{marks}</span>'
        text = _MARKED.sub(wrap, text)
    if _COPY_MARK in text:
        text = _COPY_MARKS.sub(
            lambda match: '<sup class="rf-copy">' + "c" * len(match.group()) + "</sup>",
            text,
        )
    return text


class _Spelling:
    """Leaf spellings of one output form: HTML for pages, Unicode text for titles."""

    def __init__(self, as_html: bool) -> None:
        """
        @brief Choose the output form.

        @details HTML spelling escapes text and marks indices, the natural
        numbers, keywords, labels and the large operators with the classes of
        the page style; text spelling uses Unicode subscript digits and inline
        bounds.

        @param as_html True for HTML, False for plain Unicode text.
        @return None.
        """
        self.as_html = as_html

    def text(self, value: str) -> str:
        """
        @brief Spell literal text.

        @details HTML escapes `<`, `>` and `&` and sets marked letters and
        digits apart (`_html_marks`); text keeps the value unchanged.

        @param value Literal text.
        @return The spelled text.
        """
        if not self.as_html:
            return value
        if ("&" not in value and "<" not in value and ">" not in value
                and "\u0302" not in value and "\u0303" not in value and _COPY_MARK not in value):
            return value
        return _html_marks(html_lib.escape(value, quote=False))

    def words(self, value: str) -> str:
        """
        @brief Spell the words of a sentence, a notation's `\\text{…}`.

        @details A word with a hyphen between two letters or digits
        (`ripple-carry`, `non-increasing`) is one word: a browser may break a
        line after a hyphen, so HTML keeps such a word on one line (`unit`)
        and spells every part as literal text (`text`), the hyphen included,
        so the word copies as written. A hyphen with a space, a symbol or the
        end of the text beside it is literal text. Text keeps the value
        unchanged.

        @param value The words (`notation_template.Words.text`).
        @return The spelled words.
        """
        if not self.as_html:
            return value
        # `split` alternates the text between hyphenated words (even places) and the words (odd places).
        return "".join(self.unit(self.text(part)) if place % 2 else self.text(part)
                       for place, part in enumerate(_HYPHENATED.split(value)))

    def indexed(self, letter: str, digits: str, copies: int) -> str:
        """
        @brief Spell an indexed variable such as v1 as v with subscript 1.

        @details HTML uses a `sub` element; text uses Unicode subscript digits.
        A copy carries a superscript c after the indexed symbol.

        @param letter Variable letter.
        @param digits Index digits.
        @param copies Number of `_copy` suffixes.
        @return The spelled variable.
        """
        if self.as_html:
            return f"{self.text(letter)}<sub>{digits}</sub>{self.text(_COPY_MARK * copies)}"
        return _copy_marked(letter + digits.translate(_SUBSCRIPT_DIGITS), copies)

    def script(self, text: str, superscript: bool) -> str:
        """
        @brief Spell the subscript or superscript of a notation (`p_0`, `x^2`).

        @details HTML uses a `sub` or `sup` element; text uses the Unicode
        forms of `notation_template.SUBSCRIPTS` and `SUPERSCRIPTS`, which
        Compile requires of every character of a script.

        @param text The script's letters and digits.
        @param superscript True for a superscript, False for a subscript.
        @return The spelled script.
        @invariant Every character has a Unicode form of its kind.
        """
        if self.as_html:
            tag = "sup" if superscript else "sub"
            return f"<{tag}>{self.text(text)}</{tag}>"
        forms = notation_template.SUPERSCRIPTS if superscript else notation_template.SUBSCRIPTS
        assert text and all(character in forms for character in text), f"no script form for {text!r}"
        return "".join(forms[character] for character in text)

    def naturals(self) -> str:
        """
        @brief Spell the natural-numbers carrier as a blackboard-bold N.

        @details HTML wraps the glyph in the `bb-N` class that thickens it.

        @return The spelled carrier.
        """
        return '<span class="bb-N">ℕ</span>' if self.as_html else "ℕ"

    def keyword(self, word: str, leading: bool) -> str:
        """
        @brief Spell a sentence keyword (`from`, `follows`).

        @details HTML marks it with the `rf-kw` class, whose style supplies
        the spacing (`rf-lead` drops the left space of an opening keyword);
        text separates it by single spaces.

        @param word Keyword.
        @param leading True when the keyword opens the caption.
        @return The spelled keyword including its spacing.
        """
        if self.as_html:
            return f'<span class="rf-kw{" rf-lead" if leading else ""}">{word}</span>'
        return f"{word} " if leading else f" {word} "

    def label(self, word: str, leading: bool) -> str:
        """
        @brief Spell a caption label (`RULE:`, `APPLIED:`, ...).

        @details HTML marks it with the `rf-label` class (`rf-lead` drops the
        left space of an opening label); text separates it by spaces.

        @param word Label text including its colon.
        @param leading True when the label opens the caption.
        @return The spelled label.
        """
        if self.as_html:
            return f'<span class="rf-label{" rf-lead" if leading else ""}">{word}</span>'
        return f"{word} " if leading else f"   {word} "

    def power(self, base: str, exponent: str) -> str:
        """
        @brief Spell a power: a base with an exponent that is a spelled term.

        @details HTML sets the exponent in a `sup` element. Text writes the
        Unicode superscript forms of `notation_template.SUPERSCRIPTS` when
        every character of the exponent has one (`aⁿ`, `2¹⁰`); otherwise
        `base^exponent`, the exponent parenthesized unless it is one symbol,
        a letter or digit with subscript digits (`a^m`, `2^v₁`, `a^(m + 1)`).

        @param base The spelled base, parenthesized by the caller when it is compound; empty for a
            superscript that follows a closing bracket of the template.
        @param exponent The spelled exponent.
        @return The spelled power.
        """
        if self.as_html:
            return f"{base}<sup>{exponent}</sup>"
        forms = notation_template.SUPERSCRIPTS
        if exponent and all(character in forms for character in exponent):
            return base + "".join(forms[character] for character in exponent)
        one_symbol = re.fullmatch(r"[A-Za-z0-9][₀-₉ᶜ]*", exponent) is not None
        return f"{base}^{exponent}" if one_symbol else f"{base}^({exponent})"

    def big_operator(self, symbol: str, lower: str, upper: str, body: str, index: str = "i") -> str:
        """
        @brief Spell a sum or product with its bounds.

        @details HTML stacks the upper bound, the symbol and `index = lower`
        vertically; text writes `∑(index=lower..upper) body`.

        @param symbol `∑` or `∏`.
        @param lower Spelled lower bound.
        @param upper Spelled upper bound.
        @param body Spelled summand or factor.
        @param index The index letter: a fold's `i`, or the one a notation names.
        @return The spelled large operator.
        """
        if self.as_html:
            return (f'<span class="rf-big"><span class="rf-big-hi">{upper}</span>'
                    f'<span class="rf-big-sym">{symbol}</span>'
                    f'<span class="rf-big-lo">{self.text(index)} = {lower}</span></span> {body}')
        return f"{symbol}({index}={lower}..{upper}) {body}"

    def nowrap(self, text: str) -> str:
        """
        @brief Keep a formula part on one line.

        @details HTML wraps it in the `rf-nb` class (`white-space: nowrap`),
        so a caption breaks only between premises, connectives and keywords,
        never inside a relation or between a large operator and its operand;
        text is unchanged.

        @param text Spelled formula part.
        @return The protected part.
        """
        return f'<span class="rf-nb">{text}</span>' if self.as_html else text

    def unit(self, text: str) -> str:
        """
        @brief Keep a short formula unit on one line at every width.

        @details A mapping pair `a ↦ b`, an interval `[a, b]`, a short set
        `{a, b}` or `{x ∈ X : x ≤ n}`, a restriction or a substitution `w = v`
        reads as one symbol. HTML wraps it in the `rf-unit` class
        (`white-space: nowrap`), which, unlike `rf-nb`, stays in force on
        phones, where formula pieces may otherwise wrap between words; text is
        unchanged.

        @param text Spelled unit.
        @return The protected unit.
        """
        return f'<span class="rf-unit">{text}</span>' if self.as_html else text

    def line_break(self) -> str:
        """
        @brief Start a new line inside a caption.

        @details HTML emits a `br` element; text separates by three spaces.

        @return The line break.
        """
        return "<br>" if self.as_html else "   "

    def big_parentheses(self, inner: str) -> str:
        """
        @brief Parenthesize a large operator used as an operand.

        @details HTML enlarges the parentheses to the height of the stacked
        bounds and keeps the opening parenthesis on one line with the stacked
        symbol (`rf-unit`): the symbol is a box of its own, before which a
        line may otherwise break. Text uses ordinary parentheses.

        @param inner Spelled large operator, beginning with its stacked symbol.
        @return The parenthesized operand.
        """
        if self.as_html:
            assert inner.startswith('<span class="rf-big">'), "a large operator begins with its symbol"
            end = _leading_span_end(inner)
            return (self.unit(f'<span class="rf-bigparen">(</span>{inner[:end]}')
                    + f'{inner[end:]}<span class="rf-bigparen">)</span>')
        return f"({inner})"

    def parentheses(self, inner: str) -> str:
        """
        @brief Enclose a formula with fences matching its rendered height.

        @details Multiline implication and conjunction HTML use stretched vector curves;
        ordinary inline formulas and plain text retain literal parentheses.
        Hidden text preserves the parentheses for assistive reading and copying.
        An already enclosed complete group keeps its existing pair; adjoining
        grouped expressions still receive their own enclosing pair when needed.

        @param inner Complete formatted formula, including nested implication grids.
        @return The same formula enclosed by a matched pair of parentheses.
        """
        enclosed = inner
        if self.as_html:
            while enclosed.startswith('<span class="common-compact"') and _leading_span_end(enclosed) == len(enclosed):
                enclosed = enclosed[enclosed.index('>') + 1:-7]
        if (self.as_html and enclosed.startswith('<span class="rf-parentheses">')
                and _leading_span_end(enclosed) == len(enclosed)):
            return inner
        if self.as_html and any(marker in inner for marker in
                                ("rf-implication", "rf-conjunction", "rf-premises", "rf-lines")):
            left = ('<span class="rf-fence"><span class="rf-fence-text">(</span>'
                    '<svg viewBox="0 0 12 100" preserveAspectRatio="none" aria-hidden="true">'
                    '<path d="M10 1 C2 18 2 82 10 99"/></svg></span>')
            right = ('<span class="rf-fence"><span class="rf-fence-text">)</span>'
                     '<svg viewBox="0 0 12 100" preserveAspectRatio="none" aria-hidden="true">'
                     '<path d="M2 1 C10 18 10 82 2 99"/></svg></span>')
            return (f'<span class="rf-parentheses">{left}'
                    f'<span class="rf-paren-content">{inner}</span>{right}</span>')
        return f"({inner})"

    def restriction(self, function: str, domain: str) -> str:
        """
        @brief Spell the restriction of a function to a domain.

        @details HTML writes the domain as a subscript after a bar and keeps
        function, bar and subscript on one line (`rf-unit`), since a line may
        otherwise break after the bar or inside the subscript; text writes
        `f|domain`.

        @param function Spelled function.
        @param domain Spelled domain description.
        @return The spelled restriction.
        """
        if self.as_html:
            return self.unit(f"{function}|<sub>{domain}</sub>")
        return f"{function}|{domain}"

    def negation(self, inner: str) -> str:
        """
        @brief Negate a formula, keeping the sign with its bracketed operand.

        @details The negation sign precedes the parenthesized formula. A
        stretched HTML bracket group is a box of its own, and a line may break
        before any box, which would leave the sign alone at a line end; HTML
        therefore sets sign and group side by side in one `rf-negation` row,
        in which the group narrows by the width of the sign. Literal
        parentheses and plain text keep the sign attached to `(` as ordinary
        text does.

        @param inner Complete formatted formula to negate.
        @return `¬` followed by the parenthesized formula.
        """
        group = self.parentheses(inner)
        if self.as_html and 'rf-parentheses' in group:
            return f'<span class="rf-negation">¬{group}</span>'
        return "¬" + group


_HTML = _Spelling(True)
_TEXT = _Spelling(False)

# One superscript c per copy suffix, after the complete symbol.
_COPY_MARK = "ᶜ"
# The display accent for a variable bound inside its formula.
_BOUND_ACCENT = "\u0302"


def _copy_marked(text: str, copies: int) -> str:
    """
    @brief Append one superscript c for each copy of a symbol.

    @details Anchor handling makes fresh copies of symbols (`i1_copy`,
    `a_copy`); each `_copy` suffix adds one superscript c after the whole
    symbol, so `12ᶜ` is a copy of 12 and repeated copies remain distinct.

    @param text The symbol's spelling without the suffixes.
    @param copies Number of `_copy` suffixes.
    @return The marked symbol (unchanged for no copy).
    """
    assert isinstance(copies, int) and copies >= 0, "copy count must be a nonnegative integer"
    return text + _COPY_MARK * copies


@lru_cache(maxsize=16384)
def _display_token_cached(token: str, as_html: bool) -> str:
    """
    @brief Cached worker for `display_token` keyed by `(token, as_html)`.
    @details Maps anchor numerals, indexed variables, carrier `N`, `*`,
    book names with optional bound marks, and trailing `_copy` suffixes,
    preserving invalid copy-on-bound-variable assertions.
    @param token MPL argument token.
    @param as_html True for HTML spelling, False for plain text spelling.
    @return The spelled token.
    """
    spelling = _HTML if as_html else _TEXT
    match = _ANCHOR_NUMERAL.fullmatch(token)
    if match:
        return spelling.text(_copy_marked(match.group(1), len(match.group(2)) // 5))
    match = _INDEXED_TOKEN.fullmatch(token)
    if match:
        copies = len(match.group(3)) // 5
        assert not (copies and match.group(1) in "wW"), "a bound variable cannot be copied"
        return spelling.indexed(match.group(1), match.group(2), copies)
    if token == "N":
        return spelling.naturals()
    if token == "*":
        return spelling.text("·")
    match = _BOOK_NAME.fullmatch(token)
    if match:
        letter = match.group(1) + (_BOUND_ACCENT if match.group(2) else "")
        copies = len(match.group(4)) // 5
        assert not (copies and match.group(2)), "a bound variable cannot be copied"
        index = match.group(3)
        return (spelling.indexed(letter, index.translate(_FROM_SUBSCRIPT_DIGITS), copies)
                if index else spelling.text(_copy_marked(letter, copies)))
    base = token
    copies = 0
    while base.endswith("_copy") and len(base) > 5:
        base = base[:-5]
        copies += 1
    return spelling.text(_copy_marked(base, copies))


def display_token(token: str, spelling: _Spelling) -> str:
    """
    @brief Spell one MPL argument token for a readable caption.

    @details Anchor numerals `i<k>` become the digit string, indexed variables
    (`v`, `V`, `w`, `W`, `y`, `Y` with digits) get subscripts, the carrier `N`
    becomes ℕ, the multiplication slot `*` becomes `·`, and every `_copy`
    suffix adds a superscript c (`_copy_marked`). A name of the books keeps
    its letter and index (HTML `sub`); its stored bound mark is displayed as
    a hat and a copy suffix follows the indexed symbol. The formal token is
    never rewritten. Any other token is spelled literally apart from copies.

    @param token MPL argument token.
    @param spelling Output form.
    @return The spelled token.
    @invariant A variable bound inside an implication cannot carry a copy suffix.
    """
    return _display_token_cached(token, spelling.as_html)


def text_token(token: str) -> str:
    """
    @brief Spell one MPL argument token as plain Unicode text, as the books' titles spell it.

    @details The text spelling of `display_token`: `i2` is 2, `v1` is v₁,
    `N` is ℕ, `*` is ·; bound variables display a hat and copies a
    superscript c. Other names stay as written. The MPL editor's
    common notation (`configurator.notation`) spells its arguments this way,
    so the editor and the proof books read alike.

    @param token MPL argument token.
    @return The spelled token.
    """
    return display_token(token, _TEXT)


# ---------------------------------------------------------------------------
# Terms: the values substitution builds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Leaf:
    """A plain argument token."""

    token: str


@dataclass(frozen=True)
class _Apply:
    """A function application `f(a)` (from `in2[a,b,f]`)."""

    function: object
    argument: object


@dataclass(frozen=True)
class _Operation:
    """A binary operation `a op b` (from `in3`, `quotient`, `remainder`)."""

    operator: str
    left: object
    right: object


@dataclass(frozen=True)
class _Big:
    """A sum or product `∑/∏_{i=lower}^{upper} f(i)` (from a standard fold)."""

    operation: str
    function: str
    lower: object
    upper: object


@dataclass(frozen=True)
class _Fold:
    """A fold with a non-standard traversal, kept in explicit notation."""

    slots: tuple


@dataclass(frozen=True)
class _Power:
    """A power `aⁿ`: a base raised to an exponent (from a notation's slot superscript, `{a}^{{n}}`)."""

    base: object
    exponent: object


_INFIX_PRECEDENCE = {"+": 1, "*": 2, "div": 2, "mod": 2}
_INFIX_SYMBOL = {"+": "+", "*": "·", "div": "div", "mod": "mod"}


def _term_precedence(term: object) -> int:
    """
    @brief Binding strength of a term for parenthesization.

    @details Sums and products bind loosest (they extend to the right),
    addition next, multiplication, quotient and remainder next, and leaves,
    applications and prefix operations tightest.

    @param term A term.
    @return 0 for a large operator, 1 or 2 for infix operations, 3 otherwise.
    """
    if isinstance(term, _Big):
        return 0
    if isinstance(term, _Operation) and term.operator in _INFIX_PRECEDENCE:
        return _INFIX_PRECEDENCE[term.operator]
    return 3


def _term_tokens(term: object) -> set[str]:
    """
    @brief Collect the argument tokens a term mentions.

    @details Used by the usage and cycle analysis of substitutions.

    @param term A term.
    @return Set of tokens.
    """
    if isinstance(term, _Leaf):
        return {term.token}
    if isinstance(term, _Apply):
        return _term_tokens(term.function) | _term_tokens(term.argument)
    if isinstance(term, _Operation):
        return {term.operator} | _term_tokens(term.left) | _term_tokens(term.right)
    if isinstance(term, _Big):
        return {term.function} | _term_tokens(term.lower) | _term_tokens(term.upper)
    if isinstance(term, _Power):
        return _term_tokens(term.base) | _term_tokens(term.exponent)
    assert isinstance(term, _Fold), f"unknown term {term!r}"
    tokens: set[str] = set()
    for slot in term.slots:
        tokens |= _term_tokens(slot)
    return tokens


def _substitute_term(term: object, values: dict[str, object]) -> object:
    """
    @brief Replace defined tokens of a term by their values.

    @details Values must already be fully resolved; the result is then fully
    resolved too.

    @param term A term.
    @param values Resolved values of the substituted variables.
    @return The substituted term.
    """
    if isinstance(term, _Leaf):
        return values.get(term.token, term)
    if isinstance(term, _Apply):
        return _Apply(_substitute_term(term.function, values),
                      _substitute_term(term.argument, values))
    if isinstance(term, _Operation):
        return _Operation(term.operator, _substitute_term(term.left, values),
                          _substitute_term(term.right, values))
    if isinstance(term, _Big):
        return _Big(term.operation, term.function, _substitute_term(term.lower, values),
                    _substitute_term(term.upper, values))
    if isinstance(term, _Power):
        return _Power(_substitute_term(term.base, values), _substitute_term(term.exponent, values))
    assert isinstance(term, _Fold), f"unknown term {term!r}"
    return _Fold(tuple(_substitute_term(slot, values) for slot in term.slots))


def _bind_term(term: object, binding: dict[str, str]) -> object:
    """
    @brief Instantiate a mathematical term with the matched rule's variables.

    @details Rename every variable position, including function names, binary
    operators and fold functions. Apply the binding once, so two rule variables
    mapping to the same actual variable cannot capture each other's values.
    Intermediate definitions are already resolved before this renaming.

    @param term Algebraic term of the rule's conclusion after substitutions.
    @param binding Rule-variable to actual-variable binding from `_rule_binding`.
    @return The instantiated mathematical term.
    @invariant A term is a leaf, application, operation, big operator, power or fold.
    """
    if isinstance(term, _Leaf):
        return _Leaf(binding.get(term.token, term.token))
    if isinstance(term, _Apply):
        return _Apply(_bind_term(term.function, binding), _bind_term(term.argument, binding))
    if isinstance(term, _Operation):
        return _Operation(binding.get(term.operator, term.operator),
                          _bind_term(term.left, binding), _bind_term(term.right, binding))
    if isinstance(term, _Big):
        return _Big(binding.get(term.operation, term.operation),
                    binding.get(term.function, term.function),
                    _bind_term(term.lower, binding), _bind_term(term.upper, binding))
    if isinstance(term, _Power):
        return _Power(_bind_term(term.base, binding), _bind_term(term.exponent, binding))
    assert isinstance(term, _Fold), f"unknown term {term!r}"
    return _Fold(tuple(_bind_term(slot, binding) for slot in term.slots))


def _fold_value(arguments: tuple[str, ...]) -> object:
    """
    @brief The value of an eight-argument fold `fold[N,s,+,op,f,n,m,p]`.

    @details An ordinary successor traversal over an additive interval with
    `op` addition or multiplication is a sum or product of `f(i)` for `i`
    from `n` to `m`, both bounds included; every other fold keeps its first
    seven slots in explicit notation.

    @param arguments The fold's eight arguments.
    @return A `_Big` or `_Fold` term.
    @invariant The fourth argument alone selects accumulation (I-257).
    """
    assert len(arguments) == 8, f"fold requires eight arguments: {arguments!r}"
    _domain, successor, addition, operation, function, lower, upper, _result = arguments
    if successor == "s" and addition == "+" and operation in ("+", "*"):
        return _Big(operation, function, _Leaf(lower), _Leaf(upper))
    return _Fold(tuple(_Leaf(token) for token in arguments[:7]))


# Argument counts of the MPLs that define a value (`_output_definition`); an
# atom of one of them with another count is a malformed expression.
_DEFINING_ARITY = {"in2": 3, "in3": 4, "fold": 8, "quotient": 6, "remainder": 6}


def _output_definition(atom: Atom) -> tuple[str, object] | None:
    """
    @brief The variable a positive atom defines, with its defining value.

    @details `in2[a,b,f]` defines `b = f(a)`, `in3[a,b,c,op]` defines
    `c = a op b`, a fold defines its result, `quotient[N,+,*,a,d,q]` defines
    `q = a div d` and `remainder[N,+,*,a,d,r]` defines `r = a mod d`. Every
    other atom defines nothing; that is an ordinary, defined outcome.

    @param atom An atom.
    @return `(variable, value term)` or None when the atom defines nothing.
    @invariant A defining atom carries its MPL's argument count.
    """
    head, arguments = atom.head, atom.arguments
    expected = _DEFINING_ARITY.get(head)
    assert expected is None or len(arguments) == expected, f"{head} needs {expected} arguments: {arguments!r}"
    if head == "in2":
        return arguments[1], _Apply(_Leaf(arguments[2]), _Leaf(arguments[0]))
    if head == "in3":
        return arguments[2], _Operation(arguments[3], _Leaf(arguments[0]), _Leaf(arguments[1]))
    if head == "fold":
        value = _fold_value(arguments)
        return arguments[7], value
    if head in ("quotient", "remainder"):
        operator = "div" if head == "quotient" else "mod"
        return arguments[5], _Operation(operator, _Leaf(arguments[3]), _Leaf(arguments[4]))
    return None


# ---------------------------------------------------------------------------
# Formulas and chains
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Disjunction:
    """A disjunction of signed parts (from a compiled `or<N>` or a negated conjunction)."""

    parts: tuple


@dataclass(frozen=True)
class _Existence:
    """`∃ variables: part1 ∧ part2 ∧ …` (from a compiled or a raw existence)."""

    variables: tuple[str, ...]
    parts: tuple


# Formula binding strengths: relations 4, conjunction 3, disjunction 2,
# function-type statements 1 (`f: X → Y`, parenthesized inside ∧ and ∨),
# quantified formulas and implications 0.
_RELATION, _AND, _OR, _TYPE, _QUANTIFIED = 4, 3, 2, 1, 0


@dataclass(frozen=True)
class _Chain:
    """A flattened implication: bound variables, premises and head."""

    bound: tuple[str, ...]
    premises: tuple
    head: object
    anchor_slots: frozenset


def _flatten_chain(expression: object) -> _Chain:
    """
    @brief Flatten nested implications into one premise chain.

    @details `(>[a](P)(>[b](Q)(H)))` becomes bound `(a, b)`, premises
    `(P, Q)` and head `H`. A name bound again (a multiplied rule can bind the
    same variable twice) is listed once: binders form one flat set, as in
    the verifier. A leading anchor premise (`Anchor…[…]`) is dropped and the
    variables of its binder become anchor slots, which are constants of the
    caption and never substituted.

    @param expression Parsed expression; a non-implication has no premises.
    @return The flattened chain.
    """
    bound: list[str] = []
    premises: list[object] = []
    anchor_slots: frozenset = frozenset()
    node = expression
    first = True
    while isinstance(node, Implication):
        if first and _is_anchor(node.premise):
            anchor_slots = frozenset(node.bound_variables)
        else:
            bound.extend(name for name in node.bound_variables if name not in bound)
            premises.append(node.premise)
        first = False
        node = node.conclusion
    return _Chain(tuple(bound), tuple(premises), node, anchor_slots)


def _is_anchor(expression: object) -> bool:
    """
    @brief Whether an expression is an anchor atom.

    @param expression Parsed expression.
    @return True for `(Anchor…[…])`.
    """
    return isinstance(expression, Atom) and expression.head.startswith("Anchor")


def _conjunction_parts(node: Conjunction) -> list[object]:
    """
    @brief The parts of a conjunction with nested conjunctions flattened.

    @param node Conjunction node.
    @return Ordered list of non-conjunction parts.
    """
    parts: list[object] = []
    for part in node.parts:
        if isinstance(part, Conjunction):
            parts.extend(_conjunction_parts(part))
        else:
            parts.append(part)
    return parts


@lru_cache(maxsize=16384)
def _names_in_one(expression: object) -> frozenset[str]:
    """
    @brief Collect all atom arguments and implication binders in one immutable expression.
    @details Performs one non-recursive depth-first traversal over `Atom`,
    `Implication`, `Conjunction`, and `Negation` nodes.
    @param expression Parsed MPL expression tree.
    @return Frozenset of argument and binder tokens.
    """
    names: set[str] = set()
    stack = [expression]
    while stack:
        node = stack.pop()
        if isinstance(node, Atom):
            names.update(node.arguments)
        elif isinstance(node, Implication):
            names.update(node.bound_variables)
            stack.append(node.premise)
            stack.append(node.conclusion)
        elif isinstance(node, Conjunction):
            stack.extend(node.parts)
        elif isinstance(node, Negation):
            stack.append(node.inner)
        else:
            assert False, f"unknown MPL node {node!r}"
    return frozenset(names)


def _names_in(*expressions) -> set[str]:
    """
    @brief The argument and binder tokens of parsed MPL expressions.

    @details A caption takes them (`_Caption`), so the bound names it mints
    and the letters its readings write never meet them.

    @param expressions Parsed MPL expressions.
    @return Every atom argument and every bound variable of an implication.
    """
    if len(expressions) == 1:
        return set(_names_in_one(expressions[0]))
    names: set[str] = set()
    for expression in expressions:
        names.update(_names_in_one(expression))
    return names


def _atoms_of(expression: object):
    """
    @brief Iterate the atoms of an MPL expression in syntax order.

    @param expression Parsed MPL expression.
    @return Iterator over atoms.
    """
    if isinstance(expression, Atom):
        yield expression
    elif isinstance(expression, Conjunction):
        for part in expression.parts:
            yield from _atoms_of(part)
    elif isinstance(expression, Implication):
        yield from _atoms_of(expression.premise)
        yield from _atoms_of(expression.conclusion)
    else:
        assert isinstance(expression, Negation), f"unknown MPL node {expression!r}"
        yield from _atoms_of(expression.inner)


SHARED_DEFINITION_REGISTRY = "GL_binary_shared.json"


def read_shared_definition_registry(gl_binaries_dir) -> dict[str, dict]:
    """
    @brief Read the run's shared compiled-definition registry.

    @details After every batch the pipeline merges each non-atomic entry of the
    batch registry into `GL_binary_shared.json` (`run_modes._merge_into_shared`),
    and a name keeps one definition across batches, so the shared file alone
    holds every definition a proof page can name; the per-batch files add only
    atomic relations. A missing directory is a graph without compiled names and
    yields an empty registry; a directory without the shared file asserts.

    @param gl_binaries_dir Directory holding the GL binary JSON files.
    @return Mapping from definition name to its registry entry, as stored.
    @invariant Callers select the non-atomic entries themselves.
    """
    directory = Path(gl_binaries_dir)
    if not directory.exists():
        return {}
    path = directory / SHARED_DEFINITION_REGISTRY
    assert path.is_file(), f"missing shared definition registry {path}"
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_compiled_definitions(gl_binaries_dir, registry: dict[str, dict] | None = None) -> dict[str, dict]:
    """
    @brief Read the compiled-name and user definitions from the GL binaries.

    @details Every entry of the shared registry that is not atomic — the
    compiled names `and<N>`, `or<N>`, `existence<N>`, `implication<N>` and
    the user definitions (`interval`, `residual`, …) — is kept with its
    category, signature and elements, the same entries
    `generate_full_proof_graph.build_gl_binary_map` renders. A missing
    directory is a graph without compiled names and yields an empty registry.

    @param gl_binaries_dir Directory holding the GL binary JSON files.
    @param registry Optional preloaded shared definition registry.
    @return Mapping from definition name to its definition entry.
    @see read_shared_definition_registry
    """
    if registry is None:
        registry = read_shared_definition_registry(gl_binaries_dir)
    definitions: dict[str, dict] = {}
    for name, entry in registry.items():
        if entry["category"] != "atomic":
            definitions[name] = {
                "category": entry["category"],
                "signature": entry["signature"],
                "elements": list(entry["elements"]),
            }
    return definitions


@lru_cache(maxsize=8192)
def _parsed_compiled_entry(
    category: str,
    signature_str: str,
    elements_strs: tuple[str, ...],
) -> tuple[bool, tuple[str, ...], tuple[object, ...], tuple[str, ...], tuple[str, ...], str | None, int, tuple[tuple[int, str], ...]]:
    """
    @brief Parse and pre-analyze a compiled definition's signature, elements, digits, and anchor layout.
    @details Parses the signature and element expressions once per compiled entry,
    collects ordered bound digits and any `u_` parameters missing from the
    signature, and extracts leading anchor metadata for `implication` theorems.
    @param category Definition category (`and`, `or`, `existence`, `implication`).
    @param signature_str Canonical MPL signature string.
    @param elements_strs Tuple of canonical MPL element strings.
    @return Tuple `(sig_is_atom, sig_args, elements, digits, bad_u_params, anchor_head, anchor_len, anchor_digit_positions)`.
    """
    signature = parse_mpl(signature_str)
    if not isinstance(signature, Atom):
        return False, (), (), (), (), None, 0, ()
    sig_args = signature.arguments
    sig_set = set(sig_args)
    elements = tuple(parse_mpl(element) for element in elements_strs)
    digits: list[str] = []
    seen_digits: set[str] = set()
    bad_u_params: list[str] = []
    for element in elements:
        for found in _atoms_of(element):
            for token in found.arguments:
                if token.isdigit():
                    if token not in seen_digits:
                        seen_digits.add(token)
                        digits.append(token)
                elif token.startswith("u_") and token not in sig_set:
                    bad_u_params.append(token)
    anchor_head: str | None = None
    anchor_len = 0
    anchor_digit_positions: tuple[tuple[int, str], ...] = ()
    if category == "implication" and elements and _is_anchor(elements[0]):
        anchor = elements[0]
        anchor_head = anchor.head
        anchor_len = len(anchor.arguments)
        anchor_digit_positions = tuple(
            (position, token) for position, token in enumerate(anchor.arguments) if token.isdigit()
        )
    return (
        True,
        sig_args,
        elements,
        tuple(digits),
        tuple(bad_u_params),
        anchor_head,
        anchor_len,
        anchor_digit_positions,
    )


def _instantiate(entry: dict, atom: Atom, rename,
                 anchor_signatures: dict[str, tuple[str, ...]]) -> tuple[str, list[object], list[str], list[str]]:
    """
    @brief Instantiate a compiled definition's elements for one atom.

    @details The signature's `u_k` parameters take the atom's arguments. A
    compiled theorem (an implication whose first element is an anchor over
    bound digits, such as `implication2525[]`) gives those digits the
    anchor's canonical slot names (`N`, `i0`, `s`, `+`, `*`, …), so they read
    as the constants they are. Every other bound digit takes `rename(digit)`.

    @param entry Binary entry with category, signature and elements.
    @param atom The compiled-name atom.
    @param rename Callback naming a bound digit: `(digit) -> name`.
    @param anchor_signatures Anchor name → canonical slot names.
    @return `(category, instantiated elements, anchor slot names, other bound
    names in digit order)`.
    @invariant Every parameter of the elements belongs to the signature, and
    every anchor of a compiled theorem has its canonical slot names.
    """
    category = entry["category"]
    (
        sig_is_atom,
        sig_args,
        elements,
        digits,
        bad_u_params,
        anchor_head,
        anchor_len,
        anchor_digit_positions,
    ) = _parsed_compiled_entry(category, entry["signature"], tuple(entry["elements"]))
    assert sig_is_atom and len(sig_args) == len(atom.arguments), (
        f"compiled name {atom.head} used with the wrong arity: {atom.arguments!r}")
    assert not bad_u_params, (
        f"compiled name {atom.head}: parameter {bad_u_params[0]} not in its signature")
    names: dict[str, str] = {}
    anchor_names: list[str] = []
    if anchor_head is not None:
        assert anchor_head in anchor_signatures, f"anchor without canonical slot names: {anchor_head}"
        canonical = anchor_signatures[anchor_head]
        assert len(canonical) == anchor_len, f"anchor arity mismatch: {elements[0]!r}"
        for position, token in anchor_digit_positions:
            slot_name = canonical[position]
            names[token] = slot_name
            anchor_names.append(slot_name)
    for digit in digits:
        if digit not in names:
            names[digit] = rename(digit)
    subst = dict(names)
    subst.update(zip(sig_args, atom.arguments))
    parts = [map_arguments(element, lambda token: subst.get(token, token))
             for element in elements]
    anchor_set = set(anchor_names)
    others = [names[digit] for digit in digits if names[digit] not in anchor_set]
    return category, parts, anchor_names, others


def _expanded_atoms(node: object, definitions: dict[str, dict],
                    anchor_signatures: dict[str, tuple[str, ...]], sign: bool = True):
    """
    @brief Iterate `(atom, positive)` pairs with compiled names expanded.

    @details Compiled names are replaced by their instantiated elements
    (bound digits keep their digit names, which never collide with proof
    variables); user predicates and relations stay atoms. Used to see where
    a variable really occurs inside compiled names. Compiled definitions are
    acyclic, so the recursion terminates.

    @param node MPL node or display node.
    @param definitions Compiled-name definitions.
    @param anchor_signatures Anchor name → canonical slot names.
    @param sign Whether the node occurs positively.
    @return Iterator over `(atom, positive)`.
    """
    if isinstance(node, Atom):
        if _COMPILED_NAME.fullmatch(node.head):
            entry = definitions.get(node.head)
            assert entry is not None, f"compiled name without a GL binary definition: {node.head}"
            _category, parts, _anchor, _names = _instantiate(
                entry, node, lambda digit: digit, anchor_signatures)
            for part in parts:
                yield from _expanded_atoms(part, definitions, anchor_signatures, sign)
        else:
            yield node, sign
    elif isinstance(node, Negation):
        yield from _expanded_atoms(node.inner, definitions, anchor_signatures, not sign)
    elif isinstance(node, Conjunction):
        for part in node.parts:
            yield from _expanded_atoms(part, definitions, anchor_signatures, sign)
    elif isinstance(node, Implication):
        yield from _expanded_atoms(node.premise, definitions, anchor_signatures, not sign)
        yield from _expanded_atoms(node.conclusion, definitions, anchor_signatures, sign)
    else:
        assert False, f"unknown node {node!r}"


# The anchor operations: total on the naturals, so a value built from them
# needs no domain condition.
_TOTAL_OPERATIONS = frozenset({"s", "+", "*"})


def _restricted(token: str, chain: _Chain, index: int) -> bool:
    """
    @brief Whether a premise other than the one at `index` mentions `token`.

    @details Such a premise restricts the argument of a definition (a typing,
    an order, a sequence statement, …), so reading `F(x)` presupposes no more
    than the chain states.

    @param token Argument token.
    @param chain Flattened implication.
    @param index Premise excluded from the search.
    @return True when another premise mentions the token.
    """
    for other_index, premise in enumerate(chain.premises):
        if other_index == index:
            continue
        for atom in _atoms_of(premise):
            if token in atom.arguments:
                return True
    return False


def _same_application(first: Atom, second: Atom) -> bool:
    """
    @brief Whether two defining atoms apply one operation to the same arguments.

    @details `in2[a,b,F]` and `in2[a,c,F]` both state F(a); `in3[a,b,c,op]` and
    `in3[a,b,d,op]` both state `a op b`; folds, quotients and remainders with
    the same inputs likewise.

    @param first A defining atom.
    @param second Any atom.
    @return True when both atoms state a value of the same application.
    """
    if first.head != second.head or len(first.arguments) != len(second.arguments):
        return False
    inputs = {"in2": (0, 2), "in3": (0, 1, 3), "fold": tuple(range(7)),
              "quotient": tuple(range(5)), "remainder": tuple(range(5))}.get(first.head)
    if inputs is None:
        return False
    return all(first.arguments[k] == second.arguments[k] for k in inputs)


def _substitutable(chain: _Chain, index: int) -> bool:
    """
    @brief Whether the defining premise at `index` may be substituted away.

    @details Substituting `y := value` removes the premise, so the value must
    say everything the premise said:
    - `in2[x,y,F]` with F an anchor operation (`s`), `in3[a,b,c,op]` with
      `op` one of `+`, `·`: total operations, always defined;
    - `in2[x,y,F]` with any other F (a sequence, a relation, `id`): only when
      another premise restricts `x`, else "∀ x: F(x) = …" would claim F is
      defined everywhere (a subset relation `F ⊆ G` would read `F = G`);
    - a fold: when its function is `id` or another premise mentions it (its
      sequence statement), else the product's existence would vanish;
    - quotient and remainder never: `a div d` presupposes `d ≠ 0`.
    In addition the defined variable must not be typed `y ∈ ℕ` by a premise
    (the typing would turn into `s(x) ∈ ℕ`), and no other premise or the
    head may state a value of the same application (`s(w1) = w2` beside
    `s(w1) = w1` would make the rule read as a tautology).

    @param chain Flattened implication.
    @param index Index of a positive defining premise.
    @return True when the premise may be substituted.
    @invariant `_output_definition(chain.premises[index])` is not None.
    """
    premise = chain.premises[index]
    definition = _output_definition(premise)
    assert definition is not None, f"not a defining premise: {premise!r}"
    head, arguments = premise.head, premise.arguments
    if head in ("quotient", "remainder"):
        return False
    if head == "in3" and arguments[3] not in _TOTAL_OPERATIONS:
        return False
    if (head == "in2" and arguments[2] not in _TOTAL_OPERATIONS
            and not _restricted(arguments[0], chain, index)):
        return False
    if head == "fold" and arguments[4] != "id" and not _restricted(arguments[4], chain, index):
        return False
    variable = definition[0]
    others = [other for other_index, other in enumerate(chain.premises) if other_index != index]
    for other in others + [chain.head]:
        if not isinstance(other, Atom):
            continue
        if other.head == "in" and other.arguments == (variable, "N"):
            return False
        if _same_application(premise, other):
            return False
    return True


def _definitions(chain: _Chain, definitions: dict[str, dict],
                 anchor_signatures: dict[str, tuple[str, ...]],
                 outer: dict[str, object], keep_head_result: bool = False) -> dict[str, object]:
    """
    @brief The substitutions of a chain: defined variable → resolved value.

    @details Candidates are the bound, non-anchor result variables of
    positive defining premises (`_output_definition`) that `_substitutable`
    admits, the first definition winning. A candidate is dropped when
    - it would close a cycle of definitions;
    - another candidate resolves to the same value (premises `f(a) = b` and
      `f(a) = c` stay explicit, else the chain collapses to `f(a) = f(a)`);
    - nothing else uses its variable (the premise then still carries a domain
      condition such as "s(w1) is defined");
    - its variable occurs elsewhere only as a typed element `x ∈ S` (the
      premise is then the subject of the chain, as in "from w1 + w2 = w3
      follows w3 ∈ ℕ");
    - its variable is the result of another defining atom whose value equals
      its own (`V(w1) = w2` substituted into `V(w1) = w2 ∨ …` would read
      `V(w1) = V(w1)`).
    Occurrences are read with compiled names expanded. The checks repeat
    until stable; every drop turns a premise back into a condition.

    @param chain Flattened implication.
    @param definitions Compiled-name definitions.
    @param anchor_signatures Anchor name → canonical slot names.
    @param outer Substitutions of an enclosing caption (already resolved).
    @param keep_head_result Keep the single result slot of an algebraic head
           explicit, retaining its defining premise; other intermediates may
           still be substituted.
    @return Resolved values of the kept substitutions (outer values applied).
    """
    substitutable = set(chain.bound) - set(chain.anchor_slots)
    if keep_head_result and isinstance(chain.head, Atom):
        head_definition = _output_definition(chain.head)
        if head_definition is not None:
            substitutable.discard(head_definition[0])
    candidates: dict[str, tuple[int, object]] = {}
    for index, premise in enumerate(chain.premises):
        if isinstance(premise, Atom):
            definition = _output_definition(premise)
            if (definition is not None and definition[0] in substitutable
                    and definition[0] not in candidates and _substitutable(chain, index)):
                candidates[definition[0]] = (index, definition[1])
    kept: dict[str, tuple[int, object]] = {}
    for variable, candidate in candidates.items():
        if not _reaches(_term_tokens(candidate[1]), variable, kept):
            kept[variable] = candidate
    while True:
        values = _resolve(kept, outer)
        dropped: set[str] = set()
        by_value: dict[object, list[str]] = {}
        for variable, resolved in values.items():
            by_value.setdefault(resolved, []).append(variable)
        for group in by_value.values():
            if len(group) > 1:
                dropped.update(group)
        defining = {index for index, _value in kept.values()}
        rest = [chain.head] + [premise for index, premise in enumerate(chain.premises)
                               if index not in defining]
        occurrences: dict[str, list[tuple[Atom, int]]] = {}
        for node in rest:
            for atom, _positive in _expanded_atoms(node, definitions, anchor_signatures):
                for position, token in enumerate(atom.arguments):
                    occurrences.setdefault(token, []).append((atom, position))
        used: set[str] = set(occurrences)
        frontier = [token for token in used if token in kept]
        while frontier:
            for dependency in _term_tokens(kept[frontier.pop()][1]):
                if dependency not in used:
                    used.add(dependency)
                    if dependency in kept:
                        frontier.append(dependency)
        for variable in kept:
            if variable not in used:
                dropped.add(variable)
                continue
            places = occurrences.get(variable, [])
            if places and all(atom.head == "in" and position == 0 for atom, position in places):
                dropped.add(variable)
                continue
            for atom, position in places:
                definition = _output_definition(atom)
                if (definition is not None and definition[0] == variable
                        and _substitute_term(_substitute_term(definition[1], values), outer)
                        == values[variable]):
                    dropped.add(variable)
                    break
        if not dropped:
            return values
        for variable in dropped:
            del kept[variable]


def _inclusion(chain: _Chain) -> tuple[str, str] | None:
    """
    @brief Recognize `∀ x, y: F(x) = y ⇒ G(x) = y`, the inclusion `F ⊆ G`.

    @details The chain binds exactly `x` and `y` (anchor slots aside), its one
    premise is `in2[x,y,F]` and its head `in2[x,y,G]` with F, G different and
    not bound by the chain: every pair of F is a pair of G.

    @param chain Flattened implication.
    @return `(F, G)`, or None for any other chain.
    """
    if len(chain.premises) != 1:
        return None
    premise, head = chain.premises[0], chain.head
    if not (isinstance(premise, Atom) and isinstance(head, Atom)
            and premise.head == "in2" and head.head == "in2"):
        return None
    x, y, first = premise.arguments
    second = head.arguments[2]
    bound = set(chain.bound) - set(chain.anchor_slots)
    if (head.arguments[:2] != (x, y) or x == y or bound != {x, y}
            or first == second or first in bound or second in bound):
        return None
    return first, second


def _reaches(tokens: set[str], target: str, kept: dict[str, tuple[int, object]]) -> bool:
    """
    @brief Whether `target` is reachable from `tokens` through kept definitions.

    @param tokens Starting tokens.
    @param target Variable searched for.
    @param kept Kept definitions (variable → (premise index, value)).
    @return True when adding the definition would close a cycle.
    """
    seen: set[str] = set()
    frontier = list(tokens)
    while frontier:
        token = frontier.pop()
        if token == target:
            return True
        if token in seen:
            continue
        seen.add(token)
        if token in kept:
            frontier.extend(_term_tokens(kept[token][1]))
    return False


def _resolve(kept: dict[str, tuple[int, object]], outer: dict[str, object]) -> dict[str, object]:
    """
    @brief Fully resolve kept definitions into closed values.

    @details Definitions are acyclic, so resolution terminates; outer
    substitutions apply inside the values.

    @param kept Kept definitions (variable → (premise index, value)).
    @param outer Substitutions of an enclosing caption.
    @return Variable → value with every kept and outer variable substituted.
    """
    resolved: dict[str, object] = {}

    def resolve(variable: str) -> object:
        if variable not in resolved:
            value = kept[variable][1]
            inner = {token: resolve(token) for token in _term_tokens(value) if token in kept}
            resolved[variable] = _substitute_term(_substitute_term(value, inner), outer)
        return resolved[variable]

    for variable in kept:
        resolve(variable)
    return resolved


def _defining_premises(chain: _Chain, own: dict[str, object]) -> set[int]:
    """
    @brief Indices of the premises consumed by the kept substitutions.

    @details The first premise defining a substituted variable is consumed;
    a later premise with the same result stays as a condition.

    @param chain Flattened implication.
    @param own Substitutions kept for this chain.
    @return Premise indices that do not appear as conditions.
    """
    consumed: set[int] = set()
    seen: set[str] = set()
    for index, premise in enumerate(chain.premises):
        if isinstance(premise, Atom):
            definition = _output_definition(premise)
            if definition is not None and definition[0] in own and definition[0] not in seen:
                seen.add(definition[0])
                consumed.add(index)
    return consumed


# ---------------------------------------------------------------------------
# Rule matching
# ---------------------------------------------------------------------------

from proof_export.rule_matching import _binders_of, _unify_token, _unify, _rule_binding, _match_rule


@lru_cache(maxsize=16384)
def _rule_binding_cached(rule: str, premises: tuple[str, ...], derived: str) -> tuple[tuple[str, str], ...] | None:
    """
    @brief Cached pure structural binding from rule variables to row tokens.
    @details Parses the canonical MPL rule, premises, and derived strings via
    `parse_mpl` and returns immutable `(rule_var, actual_token)` pairs from `_rule_binding`.
    @param rule Cited rule MPL string.
    @param premises Row premise MPL strings in row order.
    @param derived Derived expression MPL string.
    @return Immutable item pairs of the matched variable binding, or None.
    """
    match = _rule_binding(parse_mpl(rule), [parse_mpl(p) for p in premises], parse_mpl(derived))
    return None if match is None else tuple(match[1].items())


# ---------------------------------------------------------------------------
# The renderer
# ---------------------------------------------------------------------------

class _Caption:
    """Per-caption state: spelling, fresh bound names and their display order."""

    def __init__(self, definitions: dict[str, dict], spelling: _Spelling, taken=frozenset(),
                 binding: dict[str, str] | None = None, copy_aliases=None, collapse_copies=False, emphasized_tokens=frozenset()) -> None:
        """
        @brief Start one caption.

        @details Bound variables of expanded compiled names get fresh internal
        names; on display each is named as the proof books name a bound
        variable (`preferred_names`): the first free letter of the first slot
        that gives letters (`prefer`), then the letters again with index 1,
        and so on, with the bound mark (`x̃`, `x̃₁`). There is no default
        letter: a fresh name no slot names stops the page. The names of the
        captioned expressions are taken, so a caption never reuses one.

        @param definitions Compiled-name definitions.
        @param spelling Output form.
        @param taken The argument and binder tokens of the expressions the caption reads.
        @param binding Optional one-pass instantiation of a rule's mathematical variables.
        @param copy_aliases Scope-local copy names used only for common spelling.
        @param collapse_copies Whether common-only uses the original copy name.
        @param emphasized_tokens Free witness tokens to render in bold within this caption.
        @return None.
        """
        self.definitions = definitions
        self.spelling = spelling
        self.taken = set(taken)
        self.minted = 0
        self.fresh_letters: dict[str, tuple[str, ...]] = {}
        self.display_names: dict[str, str] = {}
        self.binding = {} if binding is None else binding
        self.used_tokens: set[str] = set()
        self.copy_aliases = {} if copy_aliases is None else copy_aliases
        self.collapse_copies = collapse_copies
        self.protected = set()
        self.emphasized_tokens = frozenset(emphasized_tokens)
        self.used_template_letters = False
        self.used_popup = False

    def fresh(self) -> str:
        """
        @brief Mint a fresh internal name for a bound variable.

        @details Internal names start with `§` and avoid every token already
        taken by the caption, including internal names supplied by an enclosing
        definition window. The name has no letters until a slot gives some (`prefer`).

        @return The internal name.
        """
        self.minted += 1
        name = f"§{self.minted}"
        while name in self.taken:
            self.minted += 1
            name = f"§{self.minted}"
        self.fresh_letters[name] = ()
        return name

    def prefer(self, name: str, letters: tuple[str, ...]) -> None:
        """
        @brief Give a fresh name the letters of a slot it fills.

        @details The first slot giving letters wins: the expansion's atoms are
        offered in reading order (`ReadableForm._prefer_letters`).

        @param name A fresh internal name (`fresh`).
        @param letters The slot's letters, in order of preference (`preferred_names`).
        @return None.
        """
        assert name in self.fresh_letters, f"{name} is no fresh name of this caption"
        if not self.fresh_letters[name]:
            self.fresh_letters[name] = tuple(letters)

    def token(self, token: str, binding_applied: bool = False, bound: bool = False) -> str:
        """
        @brief Spell a token, naming fresh names on first display.

        @details A fresh name takes, with the bound mark, the first of its
        letters that no token of the captioned expressions and no fresh name
        shown before holds, then its letters again with index 1, and so on.

        @param token Argument token or fresh internal name.
        @param binding_applied Whether this token already belongs to an instantiated term.
        @param bound Whether this token labels a rule binder rather than its applied value.
        @return The spelled token.
        @invariant A slot names every fresh name shown (asserted): there is no default letter.
        """
        if not binding_applied:
            token = self.binding.get(token, token)
        self.used_tokens.add(token)
        if token not in self.fresh_letters:
            mixed = display_token(token, self.spelling)
            original = original_copy_name(token, self.copy_aliases) if self.collapse_copies and not bound and token not in self.protected else token
            if original != token and self.spelling.as_html:
                mixed = (f'<span class="copy-mixed" data-copy-token="{html_lib.escape(token, quote=True)}">{mixed}</span>'
                         f'<span class="copy-common">{display_token(original, self.spelling)}</span>')
            if self.spelling.as_html and token in self.emphasized_tokens and token not in self.protected and not bound:
                return f'<strong class="witness-symbol">{mixed}</strong>'
            return mixed
        if token not in self.display_names:
            self.display_names[token] = self._free_name(token)
        return display_token(self.display_names[token], self.spelling)

    def _free_name(self, name: str) -> str:
        """
        @brief The name a fresh name takes if it is shown now.

        @details The first of its letters, with the bound mark, that no token of
        the captioned expressions and no fresh name shown before holds, then
        its letters again with index 1, and so on (`preferred_names`).

        @param name A fresh internal name (`fresh`).
        @return The stored book name, such as `x̃` or `x̃₁`, before display spelling.
        @invariant A slot names the fresh name (asserted): there is no default letter.
        """
        letters = self.fresh_letters[name]
        assert letters, ("a bound variable of an expanded compiled name stands in no named slot; "
                         "give its slots letters in the MPL editor")
        shown = set(self.display_names.values())
        index = 0
        while True:
            for letter in letters:
                candidate = letter + TILDE + (subscript(index) if index else "")
                if candidate not in self.taken and candidate not in shown:
                    return candidate
            index += 1

    def avoided_letters(self) -> set[str]:
        """
        @brief The letters a reading must not write as its own: those of the caption's variables.

        @details A reading may bind letters of its own (`∃ m, n ∈ ℕ: …`). A
        letter that a variable of the captioned expressions or a fresh name
        carries would read as that variable, so `ReadableForm._read` writes
        it numbered (`_reading_letter_map`). A fresh name carries the letter
        it shows, or, before it is shown, the letter it would take now
        (`_free_name`); the other letters of its list stay free for the
        reading. A fresh name no slot names yet carries none.

        @return The letters of the captioned tokens that are names of the books and the letters of the fresh names.
        """
        letters = {match.group(1) for match in map(_BOOK_NAME.fullmatch, self.taken) if match}
        letters |= {shown[0] for shown in self.display_names.values()}
        return letters | {self._free_name(name)[0] for name, given in self.fresh_letters.items()
                          if given and name not in self.display_names}

    def term(self, term: object, last: bool = True, binding_applied: bool = False) -> str:
        """
        @brief Spell a term.

        @details Infix operands are parenthesized when they bind no tighter
        than the operation (grouping of equal operations stays visible, as in
        associativity laws); a large operator used as an operand gets
        enlarged parentheses unless nothing follows it (`2 · ∑ i`); function
        arguments need no extra parentheses.

        @param term A term.
        @param last True when nothing follows the term in its formula side.
        @param binding_applied Whether the whole term has already been instantiated.
        @return The spelled term.
        """
        spelling = self.spelling
        if self.binding and not binding_applied:
            term = _bind_term(term, self.binding)
        if isinstance(term, _Leaf):
            return self.token(term.token, binding_applied=True)
        if isinstance(term, _Apply):
            return (f"{self.term(term.function, binding_applied=True)}"
                    f"({self.term(term.argument, binding_applied=True)})")
        if isinstance(term, _Operation):
            if term.operator in _INFIX_PRECEDENCE:
                precedence = _INFIX_PRECEDENCE[term.operator]
                left = self.operand(term.left, precedence, last=False, binding_applied=True)
                right = self.operand(term.right, precedence, last=last, binding_applied=True)
                return f"{left} {spelling.text(_INFIX_SYMBOL[term.operator])} {right}"
            return (f"{self.token(term.operator, binding_applied=True)}"
                    f"({self.term(term.left, binding_applied=True)}, {self.term(term.right, binding_applied=True)})")
        if isinstance(term, _Big):
            assert term.operation in ("+", "*"), f"unknown big operator {term.operation!r}"
            symbol = "∑" if term.operation == "+" else "∏"
            lower = self.term(term.lower, binding_applied=True)
            upper = self.term(term.upper, binding_applied=True)
            body = "i" if term.function == "id" else f"{self.token(term.function, binding_applied=True)}(i)"
            return spelling.big_operator(symbol, lower, upper, body)
        if isinstance(term, _Power):
            base = self.term(term.base, last=False, binding_applied=True)
            if isinstance(term.base, _Big):
                base = spelling.big_parentheses(base)
            elif _term_precedence(term.base) < 3 or isinstance(term.base, _Power):
                base = f"({base})"
            return spelling.power(base, self.term(term.exponent, binding_applied=True))
        assert isinstance(term, _Fold), f"unknown term {term!r}"
        if (len(term.slots) == 7 and all(isinstance(slot, _Leaf) for slot in term.slots[1:5])
                and term.slots[1].token == "s" and term.slots[2].token == "+"
                and term.slots[3].token in ("+", "*")):
            return self.term(_Big(term.slots[3].token, term.slots[4].token,
                                  term.slots[5], term.slots[6]), last, binding_applied=True)
        return "fold(" + ", ".join(self.term(slot, binding_applied=True) for slot in term.slots) + ")"

    def operand(self, term: object, parent_precedence: int, last: bool,
                binding_applied: bool = False) -> str:
        """
        @brief Spell an operand of an infix operation with its parentheses.

        @details A large operator extends to the right, so it needs its
        enlarged parentheses only when something follows it.

        @param term Operand term.
        @param parent_precedence Precedence of the enclosing operation.
        @param last True when nothing follows the operand in its formula side.
        @param binding_applied Whether the operand is already instantiated.
        @return The spelled operand.
        """
        if self.binding and not binding_applied:
            term = _bind_term(term, self.binding)
        rendered = self.term(term, last, binding_applied=True)
        if isinstance(term, _Big):
            return rendered if last else self.spelling.big_parentheses(rendered)
        if _term_precedence(term) <= parent_precedence:
            return f"({rendered})"
        return rendered


def _implication_columns(premises: list[str], conclusion: str) -> str:
    """
    @brief Lay out an implication with a premise column and a right-hand head.

    @details Every supplied premise retains its complete formatted expression.
    A large arrow joins the indented premise column to the conclusion without
    introducing textual line-number labels or changing mathematical scope.

    @param premises Nonempty formatted HTML premises in original order.
    @param conclusion Formatted HTML conclusion.
    @return Accessible inline group containing the complete implication.
    @invariant Neither premises nor conclusion are omitted or abbreviated.
    """
    assert premises and conclusion, "an implication needs premises and a head"
    if len(premises) == 1 and any(marker in premises[0] for marker in
                                  ("rf-implication", "rf-conjunction", "rf-premises")):
        premises = [_HTML.parentheses(premises[0])]
    items = "".join(f"<span class='rf-premise'>{item}</span>" for item in premises)
    group = "<span class='rf-premises'>" + items + "</span>"
    if len(premises) > 1:
        group = _HTML.parentheses(group)
    return ("<span class='rf-implication'>" + group
            + "<span class='rf-arrow' aria-label='implies'>⇒</span>"
            + f"<span class='rf-conclusion'><span class='rf-conclusion-content'>{conclusion}</span></span></span>")


def _continued_lines(lines: list[str]) -> str:
    """
    @brief Lay out a formula of several lines: its first line and indented continuations.

    @details A notation that starts a new line (`\\\\`, a product followed by
    "with primes …") breaks only at its own seams: each continuation starts
    a new, indented line, so it never reads as a separate premise or
    conjunct.

    @param lines Formatted HTML of the lines, the first one first.
    @return One inline group holding every line.
    @invariant There are at least two lines and none is empty.
    """
    assert len(lines) >= 2 and all(lines), "a continued formula has two or more nonempty lines"
    return ("<span class='rf-lines'><span class='rf-line'>" + lines[0] + "</span>"
            + "".join("<span class='rf-line rf-continued'>" + line + "</span>" for line in lines[1:])
            + "</span>")


class ReadableForm:
    """Renderer of the grey readable captions for one proof graph."""

    def __init__(self, compiled_definitions: dict[str, dict],
                 anchor_signatures: dict[str, tuple[str, ...]],
                 notations: dict[str, tuple[tuple[str, ...], dict]],
                 structured_implications: bool = False,
                 slot_letters: dict[str, tuple] | None = None) -> None:
        """
        @brief Create a renderer over the compiled-name definitions and the MPL notations of a graph.

        @details The definitions come from `load_compiled_definitions`, the
        anchor signatures from the visualizer configuration (`N`, `i0`, `s`,
        `+`, `*`, … per anchor), the notations from `reading_notations` over
        the run's `ConfigVisu.json`. Captions are cached per renderer because
        chapter pages repeat rules.

        @param compiled_definitions Compiled name → category, signature, elements.
        @param anchor_signatures Anchor name → canonical slot names.
        @param notations MPL name → (slot names, parsed notation), the atomic MPLs included.
        @param structured_implications Use recursive HTML premise and conjunction columns.
        @param slot_letters MPL name → the letters each slot gives its variables, in order of
            preference, or an empty tuple (`reading_letters`); the bound variables of an expanded
            compiled name take them. None: no slot gives letters (the MPL editor's previews).
        @return None.
        """
        self.definitions = compiled_definitions
        self.letter_memo: dict[tuple[str, int], tuple[str, ...]] = {}
        self.anchor_signatures = anchor_signatures
        self.notations = notations
        self.structured_implications = structured_implications
        self.slot_letters = slot_letters or {}
        self.cache: dict[tuple, str] = {}
        self._definitions_cache: dict[tuple, dict[str, object]] = {}
        self._presentation_caches: dict[tuple, dict[tuple, str]] = {}
        self.copy_aliases = {}
        self.collapse_copies = False
        self.annotate_compacts = False
        self.popup_depth = 0
        self.common_popups = {}
        self.presentation_base = self
        self.emphasized_tokens = frozenset()
        self._presentation_caches[self._presentation_key()] = self.cache

    def _presentation_key(self) -> tuple:
        """
        @brief Immutable cache key identifying this renderer's presentation settings.
        @details Used by `presentation()` to share per-setting caption caches
        within a `ReadableForm` tree without cross-setting aliasing.
        @return Hashable key over `(copy_aliases, annotate_compacts, collapse_copies, emphasized_tokens)`.
        """
        return (
            tuple(sorted(self.copy_aliases.items())),
            self.annotate_compacts,
            self.collapse_copies,
            self.emphasized_tokens,
        )

    def _chain_definitions(self, chain: _Chain, outer: dict[str, object],
                           keep_head_result: bool = False) -> dict[str, object]:
        """
        @brief Return resolved chain substitutions, memoized when there are no outer bindings.
        @details Caches pure top-level chains by `(chain, keep_head_result)` and
        falls back to uncached `_definitions` when enclosing `outer` values apply.
        @param chain Flattened implication.
        @param outer Enclosing algebraic substitutions.
        @param keep_head_result Keep the algebraic head's own result slot explicit.
        @return Mapping from substituted variable to resolved term.
        """
        if not outer:
            key = (chain, keep_head_result)
            cached = self._definitions_cache.get(key)
            if cached is None:
                cached = _definitions(chain, self.definitions, self.anchor_signatures, outer, keep_head_result)
                self._definitions_cache[key] = cached
            return cached
        return _definitions(chain, self.definitions, self.anchor_signatures, outer, keep_head_result)

    def presentation(self, copy_aliases=None, annotate_compacts=None, collapse_copies=None, emphasized_tokens=None):
        """
        @brief Make a presentation renderer sharing definitions and per-setting caption cache.

        @details The original renderer remains the comparison basis for mixed
        repeat identities. Scope-specific copies affect spelling only; matching
        a rule still uses the complete formal expressions. Popup payloads are
        shared across the book and selected separately for each generated page;
        scopes with identical presentation settings safely reuse one cache.

        @param copy_aliases Effective copy names for this proof scope, or current mapping.
        @param annotate_compacts Whether common compact formulas receive right-click definitions.
        @param collapse_copies Whether common-only spelling uses original copy names.
        @param emphasized_tokens Free witness names to emphasize, or the current selection.
        @return Independent caption renderer with the requested presentation settings.
        """
        from copy import copy
        renderer = copy(self)
        renderer.copy_aliases = dict(self.copy_aliases) if copy_aliases is None else dict(copy_aliases)
        renderer.annotate_compacts = self.annotate_compacts if annotate_compacts is None else annotate_compacts
        renderer.collapse_copies = self.collapse_copies if collapse_copies is None else collapse_copies
        renderer.emphasized_tokens = self.emphasized_tokens if emphasized_tokens is None else frozenset(emphasized_tokens)
        renderer.cache = self._presentation_caches.setdefault(renderer._presentation_key(), {})
        return renderer

    def _caption(self, spelling, taken=frozenset(), binding=None):
        """
        @brief Create caption state with this scope's presentation settings.
        @details Formal token usage and binding are kept separate from copy spelling.
        @param spelling HTML or text spelling.
        @param taken Names already present in the displayed expressions.
        @param binding Optional one-pass application binding.
        @return New independent caption state.
        """
        return _Caption(self.definitions, spelling, taken, binding,
                        self.copy_aliases, self.collapse_copies, self.emphasized_tokens)

    def _atom(self, atom, negated, values, caption):
        """
        @brief Read one compact formula and attach its substituted common definition.

        @details Popup computation uses a separate caption and does not change
        the parent formula's variable usage or naming. Only named compact
        readings receive a definition popup: atomic expressions and numbered
        forms already unfolded in common notation do not. Named readings inside
        an unfolded formula remain eligible. Expanding the payload does not recursively attach
        payloads to invisible formulas.

        @param atom Actual compact or atomic application.
        @param negated Whether its displayed occurrence is negated.
        @param values Algebraic substitutions active at this occurrence.
        @param caption Current formula's spelling and application binding.
        @return Rendered formula and its binding strength.
        """
        text, strength = self._atom_reading(atom, negated, values, caption)
        if not (caption.spelling.as_html and self.annotate_compacts and not self.popup_depth):
            return text, strength
        if atom.head not in self.notations or atom.head in ('in', '=', 'in2', 'in3'):
            return text, strength
        assert atom.head in self.definitions, f"Compact expression has no popup definition: {atom.head}"
        caption.used_popup = True
        taken = caption.taken | set(caption.display_names.values()) | set(caption.binding.values())
        for value in values.values():
            taken |= _term_tokens(value)
        pure_popup = (
            not values
            and not caption.binding
            and caption.minted == 0
            and not caption.protected
        )
        if pure_popup:
            popup_key = ("popup", atom, negated, text, frozenset(taken))
            cached_key = self.cache.get(popup_key)
            if cached_key is not None and cached_key in self.common_popups:
                return (
                    f'<span class="common-compact" data-common-definition="{cached_key}" '
                    f'data-mpl-name="{html_lib.escape(atom.head, quote=True)}">{text}</span>'
                ), strength
        global _EXPANDED_DEFINITION
        if _EXPANDED_DEFINITION is None:
            from common_definition_expansion import expanded_definition
            _EXPANDED_DEFINITION = expanded_definition
        expanded = _EXPANDED_DEFINITION(atom, self, taken)
        if negated:
            expanded = expanded.inner if isinstance(expanded, Negation) else Negation(expanded)
        state = _Caption(caption.definitions, caption.spelling, caption.taken | _names_in(expanded),
                         dict(caption.binding), caption.copy_aliases, caption.collapse_copies, caption.emphasized_tokens)
        state.minted = caption.minted
        state.fresh_letters = dict(caption.fresh_letters)
        state.display_names = dict(caption.display_names)
        state.used_tokens = set(caption.used_tokens)
        state.protected = set(caption.protected)
        self.popup_depth += 1
        try:
            body = self._formula(expanded, values, state)[0]
        finally:
            self.popup_depth -= 1
        key = sha256((text + '\0' + body).encode('utf-8')).hexdigest()[:24]
        payload = {'title': text, 'body': body}
        assert key not in self.common_popups or self.common_popups[key] == payload
        self.common_popups[key] = payload
        if pure_popup:
            self.cache[popup_key] = key
        return f'<span class="common-compact" data-common-definition="{key}" data-mpl-name="{html_lib.escape(atom.head, quote=True)}">{text}</span>', strength

    def _chain(self, chain, caption, substitute, nested, outer=None,
               keep_head_result=False, abbreviate_inclusion=True):
        """
        @brief Render an implication while protecting its locally bound variables.
        @details A free copy alias never renames a binder inside a rule.
        @param chain Flattened implication.
        @param caption Current caption state.
        @param substitute Whether algebraic definitions are substituted.
        @param nested Whether to show the bound-variable quantifier.
        @param outer Enclosing algebraic substitutions.
        @param keep_head_result Existing result-slot presentation policy.
        @param abbreviate_inclusion Whether inclusion may use a subset sign.
        @return Rendered formula and binding strength.
        """
        protected = caption.protected
        caption.protected = protected | {name for name in chain.bound if name not in caption.binding}
        try:
            return self._chain_core(chain, caption, substitute, nested, outer,
                                    keep_head_result, abbreviate_inclusion)
        finally:
            caption.protected = protected

    def _existence(self, node, negated, values, caption):
        """
        @brief Render existence with its bound variables protected from copy aliases.
        @details Protection is local to this formula and restored for its siblings.
        @param node Existential formula with its bound variables.
        @param negated Whether the existence is negated.
        @param values Active algebraic substitutions.
        @param caption Current caption state.
        @return Rendered formula and binding strength.
        """
        protected = caption.protected
        caption.protected = protected | set(node.variables)
        try:
            return self._existence_core(node, negated, values, caption)
        finally:
            caption.protected = protected

    # -- public captions ------------------------------------------------------

    def theorem(self, expression: str, as_html: bool = True) -> str:
        """
        @brief Caption of a theorem: "from <conditions> follows <head>".

        @details The anchor premise is dropped and variables defined by
        premises are substituted (see `_definitions`), so a closed formula
        such as `v1 + v2 = v2 + v1` remains, with the premises that are real
        conditions (typing, order, sets, …) listed after `from`.

        @param expression Theorem in MPL.
        @param as_html True for the page spelling, False for the tab title.
        @return The caption.
        """
        key = ("theorem", expression, as_html)
        if key not in self.cache:
            parsed = parse_mpl(expression)
            caption = self._caption(_HTML if as_html else _TEXT, _names_in(parsed))
            self.cache[key] = self._chain(_flatten_chain(parsed), caption,
                                          substitute=True, nested=False)[0]
        return self.cache[key]

    def rule_application(self, derived: str, rule: str, premises: list[str],
                         as_html: bool = True, *,
                         citation_urls: tuple[str | None, ...] | None = None,
                         include_result: bool = False, result_only: bool = False,
                         common_citation_urls: tuple[str | None, ...] | None = None) -> str:
        """
        @brief Caption of an implication row: the rule and its application.

        @details The rule uses its simplified mathematical form. The
        application, on its own line, is the instantiation
        of the rule's variables that remain in that rendering (`w1 = v4,
        w2 = v2`, from the verifier's binding, `_rule_binding`), so the rule
        as shown turns into the row by renaming; variables substituted away
        and unchanged names are left out, and a rule with nothing to
        instantiate shows no substitution equalities. With proof citation
        URLs, the rule itself links to its source and the actual premise
        formulas appear beside the substitutions, each linked to its source.
        Citation order is the stored row order; it is not rule-matching order.
        The result is the very same simplified head under that binding,
        for every head shape, including equalities, named relations, negations
        and quantified formulas. No temporary output alias is introduced.
        A variable that cannot be eliminated stays visible in the rule and
        its application. Inclusion rules use their pointwise implication so
        the applied input and output do not disappear behind a subset sign.

        @param derived The row's derived expression.
        @param rule The cited implication.
        @param premises The row's premise expressions in row order.
        @param as_html True for the page spelling, False for plain text.
        @param citation_urls Optional HTML destinations for the rule followed
               by its premises; None entries denote sources with no proof page.
        @param common_citation_urls Optional common-only destinations in the same source order.
        @param include_result Append the result in the rule's algebraic notation.
        @param result_only Return just that mathematical result, for comparing displayed rows.
        @return The caption.
        @invariant The premises instantiate the rule exactly (the verifier's
        implication check); otherwise this asserts.
        """
        assert citation_urls is None or (as_html and len(citation_urls) == len(premises) + 1), (
            "Rule citations must provide one HTML destination per cited source")
        assert common_citation_urls is None or (citation_urls is not None and len(common_citation_urls) == len(citation_urls)), "Common citation destinations must match their sources"
        premises_tuple = tuple(premises)
        key = ("rule", derived, rule, premises_tuple, as_html, citation_urls, include_result, result_only, common_citation_urls)
        if key in self.cache:
            return self.cache[key]
        spelling = _HTML if as_html else _TEXT
        binding_items = _rule_binding_cached(rule, premises_tuple, derived)
        assert binding_items is not None, (
            f"implication row does not instantiate its rule: derived {derived!r}, "
            f"rule {rule!r}, premises {premises!r}")
        binding = dict(binding_items)
        rule_expression = parse_mpl(rule)
        chain = _flatten_chain(rule_expression)
        rule_tpl_key = ("rule_tpl", rule, as_html)
        cached_tpl = self.cache.get(rule_tpl_key)
        if cached_tpl is not None:
            rule_text, used_tokens = cached_tpl
            token_state = self._caption(spelling)
        else:
            derived_expression = parse_mpl(derived)
            premise_expressions = [parse_mpl(premise) for premise in premises]
            taken = _names_in(rule_expression, derived_expression, *premise_expressions)
            taken_key = ("rule_tpl_taken", rule, as_html, frozenset(taken))
            cached_taken = self.cache.get(taken_key)
            if cached_taken is not None:
                rule_text, used_tokens = cached_taken
                token_state = self._caption(spelling)
            else:
                caption_state = self._caption(spelling, taken)
                rule_text = self._chain(chain, caption_state, substitute=True, nested=False,
                                        abbreviate_inclusion=False)[0]
                used_tokens = frozenset(caption_state.used_tokens)
                token_state = caption_state
                if caption_state.minted == 0 and not caption_state.used_template_letters and not caption_state.used_popup:
                    self.cache[rule_tpl_key] = (rule_text, used_tokens)
                else:
                    self.cache[taken_key] = (rule_text, used_tokens)
        substituted = self._chain_definitions(chain, {})
        shown = [
            variable for variable in chain.bound
            if variable in used_tokens and variable not in chain.anchor_slots
            and variable not in substituted and binding.get(variable, variable) != variable]
        if citation_urls is not None and citation_urls[0] is not None:
            attributes = mode_link_attributes(citation_urls[0], common_citation_urls[0]) if common_citation_urls is not None else ""
            rule_text = (f'<a class="common-rule-link" href="{html_lib.escape(citation_urls[0], quote=True)}"{attributes}>'
                         f"{rule_text}</a>")
        caption = f"{spelling.label('RULE:', True)}{rule_text}"
        if shown:
            pairs = ", ".join(spelling.unit(f"{token_state.token(variable, bound=True)} = "
                                            f"{token_state.token(binding[variable])}")
                              for variable in shown)
            caption += f"{spelling.line_break()}{spelling.label('APPLIED WITH:', True)}{pairs}"
        if citation_urls is not None and premises:
            applied = []
            for position, (premise, url) in enumerate(zip(premises, citation_urls[1:], strict=True), start=1):
                premise_text = self.formula(premise)
                if url is not None:
                    attributes = mode_link_attributes(url, common_citation_urls[position]) if common_citation_urls is not None else ""
                    premise_text = (f'<a class="common-premise-link" href="{html_lib.escape(url, quote=True)}"{attributes}>'
                                    f"{premise_text}</a>")
                applied.append(premise_text)
            separator = " " if shown else spelling.line_break()
            caption += (f'<span class="applied-premises">{separator}{spelling.label("PREMISES:", True)}'
                        + "; ".join(applied) + "</span>")
        if include_result or result_only:
            result_state = self._caption(spelling,
                                    _names_in(parse_mpl(derived), *(parse_mpl(p) for p in premises)), binding=binding)
            result_text = self._head(chain.head, substituted, substituted, result_state)
            if result_only:
                self.cache[key] = result_text
                return result_text
            if as_html:
                result_text = (f'<span class="application-result">'
                               f"<span class='rf-label rf-reads-label'>READS:</span>{result_text}</span>")
            else:
                result_text = spelling.label("READS:", True) + result_text
            caption += spelling.line_break() + result_text
        self.cache[key] = caption
        return caption

    def reading(self, expression: str, as_html: bool = True) -> str:
        """
        @brief Caption "READS: …" of a row without a rule, or "".

        @details The row's own expression in mathematical notation, for rows
        whose MPL is not already a plain relation: compiled names,
        definitions, quantified formulas and conjunctions get a reading; a
        plain relation (`in`, `=`, `in2`, `in3`, an order, or the negation of
        one) and an anchor need none, which is their defined rendering.

        @param expression The row's expression in MPL.
        @param as_html True for the page spelling, False for plain text.
        @return The caption, or "" for a plain relation or an anchor.
        @invariant A plain relation without a caption still carries its
        argument count.
        """
        key = ("reading", expression, as_html)
        if key not in self.cache:
            node = parse_mpl(expression)
            plain = node.inner if isinstance(node, Negation) else node
            if isinstance(plain, Atom) and (plain.head in _PLAIN_RELATIONS or _is_anchor(plain)):
                self._check_arity(plain)
                self.cache[key] = ""
            else:
                spelling = _HTML if as_html else _TEXT
                caption = self._caption(spelling, _names_in(node))
                text = self._formula(node, {}, caption)[0]
                self.cache[key] = f"{spelling.label('READS:', True)}{text}"
        return self.cache[key]

    def formula(self, expression: str, as_html: bool = True) -> str:
        """
        @brief The mathematical reading of an expression, without a label.

        @details The `READS` text for any expression, plain relations
        included; used for subproof titles and goal lines.

        @param expression Expression in MPL.
        @param as_html True for the page spelling, False for plain text.
        @return The reading.
        """
        key = ("formula", expression, as_html)
        if key not in self.cache:
            parsed = parse_mpl(expression)
            caption = self._caption(_HTML if as_html else _TEXT, _names_in(parsed))
            self.cache[key] = self._formula(parsed, {}, caption)[0]
        return self.cache[key]

    def reformulation(self, statement: str, source: str, label: str,
                      as_html: bool = True) -> str:
        """
        @brief Caption of a reformulation row: both forms, literally.

        @details Both expressions render without substitution, so the change
        of form stays visible (substitution could make the two forms read
        alike).

        @param statement The reformulated expression.
        @param source The expression it was reformulated from.
        @param label Label between them, e.g. `REFORMULATED FROM:`.
        @param as_html True for the page spelling, False for plain text.
        @return The caption.
        """
        key = ("reformulation", statement, source, label, as_html)
        if key not in self.cache:
            spelling = _HTML if as_html else _TEXT
            statement_node, source_node = parse_mpl(statement), parse_mpl(source)
            first = self._chain(_flatten_chain(statement_node),
                                self._caption(spelling, _names_in(statement_node)),
                                substitute=False, nested=False)[0]
            second = self._chain(_flatten_chain(source_node),
                                 self._caption(spelling, _names_in(source_node)),
                                 substitute=False, nested=False)[0]
            self.cache[key] = f"{first}{spelling.label(label, False)}{second}"
        return self.cache[key]

    # -- chains ---------------------------------------------------------------

    def _chain_core(self, chain: _Chain, caption: _Caption, substitute: bool, nested: bool,
               outer: dict[str, object] | None = None,
               keep_head_result: bool = False, abbreviate_inclusion: bool = True) -> tuple[str, int]:
        """
        @brief Spell a flattened implication.

        @details With substitution, the variables `_definitions` keeps are
        replaced by their values everywhere and their defining premises
        disappear. When the head's own result is substituted the head reads
        "value = head value" (and an equation head puts its substituted side
        first), so the given form stands left of the derived one. A top-level
        chain reads "from C1, C2 follows H"; a nested chain reads
        "∀ vars: C1 ∧ C2 ⇒ H", with typing conditions folded into the
        quantifier when every quantified variable has one.

        @param chain Flattened implication.
        @param caption Per-caption state.
        @param substitute Whether defined variables are substituted.
        @param nested True inside a formula, False for a top-level caption.
        @param outer Substitutions of the enclosing caption, which stay in force
        inside a nested chain.
        @param keep_head_result Preserve the algebraic conclusion's single
               result variable and its defining premise in an applied rule.
        @param abbreviate_inclusion Use the subset abbreviation in references;
               applied rules keep the pointwise input and output explicit.
        @return `(text, strength)`.
        """
        spelling = caption.spelling
        outer = outer or {}
        inclusion = _inclusion(chain)
        if inclusion is not None and abbreviate_inclusion:
            first, second = (caption.term(_substitute_term(_Leaf(name), outer)) for name in inclusion)
            return spelling.nowrap(f"{first} ⊆ {second}"), _RELATION
        own = self._chain_definitions(chain, outer, keep_head_result) if substitute else {}
        values = dict(outer)
        values.update(own)
        defining = _defining_premises(chain, own)
        conditions = [premise for index, premise in enumerate(chain.premises)
                      if index not in defining]
        if self.structured_implications and spelling.as_html:
            conditions = [part for condition in conditions
                          for part in (_conjunction_parts(condition)
                                       if isinstance(condition, Conjunction) else [condition])]
            conditions = self._display_parts(conditions, spelling)

        if not nested:
            parts = [self._formula_in(condition, values, caption, _TYPE)
                     for condition in conditions]
            listed = ", ".join(parts)
            head = self._head(chain.head, values, own, caption)
            if not conditions:
                return head, _QUANTIFIED
            if self.structured_implications and spelling.as_html:
                return _implication_columns(parts, head), _QUANTIFIED
            return (f"{spelling.keyword('from', True)}{listed}"
                    f"{spelling.keyword('follows', False)}{head}"), _QUANTIFIED
        quantified = [variable for variable in chain.bound
                      if variable not in own and variable not in chain.anchor_slots]
        typings: dict[str, Atom] = {}
        for condition in conditions:
            if (isinstance(condition, Atom) and condition.head == "in"
                    and condition.arguments[0] in quantified
                    and condition.arguments[0] not in typings):
                typings[condition.arguments[0]] = condition
        if quantified and all(variable in typings for variable in quantified):
            folded = set(id(typing) for typing in typings.values())
            conditions = [condition for condition in conditions if id(condition) not in folded]
            binder = ", ".join(
                f"{caption.token(variable)} ∈ "
                f"{caption.term(_substitute_term(_Leaf(typings[variable].arguments[1]), values))}"
                for variable in quantified)
        else:
            binder = ", ".join(caption.token(variable) for variable in quantified)
        parts = [self._formula_in(condition, values, caption, _AND)
                 for condition in conditions]
        listed = " ∧ ".join(parts)
        if conditions:
            head = self._head(chain.head, values, own, caption, context=_OR)
            body, strength = f"{listed} ⇒ {head}", _QUANTIFIED
            if self.structured_implications and spelling.as_html:
                body = _implication_columns(parts, head)
        else:
            head_text, head_strength = self._head_with_strength(chain.head, values, own, caption)
            body, strength = head_text, head_strength
        if quantified:
            return f"∀ {binder}: {body}", _QUANTIFIED
        return body, strength

    def _head(self, head: object, values: dict[str, object], own: dict[str, object],
              caption: _Caption, context: int = _QUANTIFIED) -> str:
        """
        @brief Spell the head of a chain, parenthesized for its context.

        @param head Head expression.
        @param values All substitutions in force.
        @param own Substitutions kept for this chain.
        @param caption Per-caption state.
        @param context Minimal binding strength the position requires.
        @return The spelled head.
        """
        text, strength = self._head_with_strength(head, values, own, caption)
        return caption.spelling.parentheses(text) if strength < context else text

    def _head_with_strength(self, head: object, values: dict[str, object],
                            own: dict[str, object], caption: _Caption) -> tuple[str, int]:
        """
        @brief Spell the head of a chain and report its binding strength.

        @details A positive defining atom whose result is substituted reads
        "value of the result = head value"; a positive equation with exactly
        one substituted side puts that side first; every other head is an
        ordinary formula.

        @param head Head expression.
        @param values All substitutions in force.
        @param own Substitutions kept for this chain.
        @param caption Per-caption state.
        @return `(text, strength)`.
        """
        if isinstance(head, Atom):
            definition = _output_definition(head)
            if definition is not None and definition[0] in own:
                given = caption.term(values[definition[0]])
                derived = caption.term(_substitute_term(definition[1], values))
                return f"{given} = {derived}", _RELATION
            if head.head == "=" and len(head.arguments) == 2:
                left, right = head.arguments
                if right in own and left not in own:
                    return (f"{caption.term(values[right])} = "
                            f"{caption.term(_substitute_term(_Leaf(left), values))}"), _RELATION
        return self._formula(head, values, caption)

    # -- formulas -------------------------------------------------------------

    def _formula_in(self, node: object, values: dict[str, object], caption: _Caption,
                    context: int) -> str:
        """
        @brief Spell a formula, parenthesized for its context.

        @details Parenthesized when it binds looser than the context requires
        (relations 4, conjunction 3, disjunction 2, function types 1,
        quantified formulas 0).

        @param node Formula node (MPL or display node).
        @param values Substitutions in force.
        @param caption Per-caption state.
        @param context Minimal binding strength the position requires.
        @return The spelled formula.
        """
        text, strength = self._formula(node, values, caption)
        return caption.spelling.parentheses(text) if strength < context else text

    def _display_parts(self, parts, spelling: _Spelling) -> list[object]:
        """
        @brief Retain the first occurrence of an exact conjunct in structured HTML.

        @details Conjunction is idempotent, including beneath negation. Equality
        is checked on complete parsed formulas before notation or bound-name
        rendering, never on displayed text. Different formal expressions remain
        distinct even when they have the same spelling. Plain text and legacy
        rendering retain every original occurrence; empty premise lists stay empty.

        @param parts Ordered parsed conjuncts or implication premises.
        @param spelling Output spelling of the current caption.
        @return Stable display list without altering the original parsed formulas.
        """
        if self.structured_implications and spelling.as_html:
            return list(dict.fromkeys(parts))
        return list(parts)

    def _conjunction(self, parts: list[str], spelling: _Spelling) -> str:
        """
        @brief Keep every conjunct on its own indented line in structured HTML.

        @details Each member owns a complete formula, including its recursively
        formatted implications and conjunctions. Explicit conjunction signs
        preserve the logical connective. Plain text and the legacy book keep
        their inline spelling; a single member needs no conjunction container.

        @param parts Nonempty ordered list of complete rendered conjuncts.
        @param spelling HTML or plain-text spelling for this caption.
        @return One formula retaining every member and conjunction connective.
        @invariant Empty conjunctions and empty members assert.
        """
        return self._stacked(parts, spelling, "∧")

    def _disjunction(self, parts: list[str], spelling: _Spelling) -> str:
        """
        @brief Keep every disjunct on its own indented line in structured HTML.

        @details The ∨ counterpart of `_conjunction`: in the structured book and
        the MPL editor each alternative stands on its own line in brackets, the
        ∨ sign at the start of every line after the first; plain text and the
        legacy book keep `a ∨ b`.

        @param parts Nonempty ordered list of complete rendered disjuncts.
        @param spelling HTML or plain-text spelling for this caption.
        @return One formula retaining every alternative and its connective.
        @invariant Empty disjunctions and empty members assert.
        """
        return self._stacked(parts, spelling, "∨")

    def _stacked(self, parts: list[str], spelling: _Spelling, sign: str) -> str:
        """
        @brief Join the members of a conjunction or disjunction: inline, or one per line in brackets.

        @details Structured HTML sets every member on its own indented line, the
        connective at the start of every line after the first, the whole group
        in stretched brackets (`rf-conjunction`; a disjunction also carries
        `rf-disjunction`). Plain text, the legacy book and a single member are
        joined inline.

        @param parts Nonempty ordered list of complete rendered members.
        @param spelling HTML or plain-text spelling for this caption.
        @param sign `∧` or `∨`.
        @return One formula retaining every member and connective.
        @invariant Empty groups and empty members assert.
        """
        assert parts and all(parts), "A conjunction or disjunction requires nonempty members"
        if not self.structured_implications or not spelling.as_html or len(parts) == 1:
            return f" {sign} ".join(parts)
        members = "".join(
            '<span class="rf-conjunct"><span class="rf-conjunction-sign">'
            + (sign if index else "")
            + '</span><span class="rf-conjunct-body">' + part + "</span></span>"
            for index, part in enumerate(parts)
        )
        kind = "rf-conjunction" if sign == "∧" else "rf-conjunction rf-disjunction"
        return spelling.parentheses(f'<span class="{kind}">' + members + "</span>")

    def _formula(self, node: object, values: dict[str, object],
                 caption: _Caption) -> tuple[str, int]:
        """
        @brief Spell a formula and report its binding strength.

        @details Raw MPL: a negated implication `!(>[b](P)(Q))` is the
        existence "∃ b: P ∧ ¬Q"; a negated conjunction of negations is a
        disjunction; double negation cancels; any other negated compound is
        "¬(…)". Atoms go through `_atom`.

        @param node Formula node.
        @param values Substitutions in force.
        @param caption Per-caption state.
        @return `(text, strength)`.
        """
        if isinstance(node, Atom):
            return self._atom(node, False, values, caption)
        if isinstance(node, Conjunction):
            return self._conjunction(
                [self._formula_in(part, values, caption, _AND)
                 for part in self._display_parts(_conjunction_parts(node), caption.spelling)],
                caption.spelling), _AND
        if isinstance(node, _Disjunction):
            # ∨ is associative: a disjunction inside a disjunction needs no
            # parentheses of its own; every other compound part keeps them. In
            # structured HTML every alternative stands on its own line.
            texts = []
            for part in node.parts:
                text, strength = self._formula(part, values, caption)
                texts.append(text if strength in (_RELATION, _OR) else caption.spelling.parentheses(text))
            return self._disjunction(texts, caption.spelling), _OR
        if isinstance(node, _Existence):
            return self._existence(node, False, values, caption)
        if isinstance(node, Implication):
            return self._chain(_flatten_chain(node), caption, substitute=True, nested=True,
                               outer=values)
        assert isinstance(node, Negation), f"unknown formula node {node!r}"
        inner = node.inner
        if isinstance(inner, Negation):
            return self._formula(inner.inner, values, caption)
        if isinstance(inner, Atom):
            return self._atom(inner, True, values, caption)
        if isinstance(inner, Implication):
            chain = _flatten_chain(inner)
            inclusion = _inclusion(chain)
            if inclusion is not None:
                first, second = (caption.term(_substitute_term(_Leaf(name), values))
                                 for name in inclusion)
                return caption.spelling.nowrap(f"{first} ⊈ {second}"), _RELATION
            head = chain.head.inner if isinstance(chain.head, Negation) else Negation(chain.head)
            return self._existence(_Existence(chain.bound, chain.premises + (head,)),
                                   False, values, caption)
        if isinstance(inner, Conjunction):
            parts = _conjunction_parts(inner)
            if all(isinstance(part, Negation) for part in parts):
                return self._formula(_Disjunction(tuple(part.inner for part in parts)),
                                     values, caption)
        if isinstance(inner, _Existence):
            return self._existence(inner, True, values, caption)
        return caption.spelling.negation(self._formula(inner, values, caption)[0]), _RELATION

    def _existence_core(self, node: _Existence, negated: bool, values: dict[str, object],
                   caption: _Caption) -> tuple[str, int]:
        """
        @brief Spell `∃ variables: part1 ∧ part2 ∧ …`, or its negation with `∄`.

        @details A single variable typed by the first part `in[y, S]` reads
        "∃ y ∈ S: rest"; otherwise "∃ y: part1 ∧ part2". Without bound
        variables only the conjunction remains.

        @param node Existence node.
        @param negated Whether the existence is negated.
        @param values Substitutions in force.
        @param caption Per-caption state.
        @return `(text, strength)`.
        """
        if not node.variables:
            body = self._conjunction(
                [self._formula_in(part, values, caption, _AND)
                 for part in self._display_parts(node.parts, caption.spelling)],
                caption.spelling)
            return (caption.spelling.negation(body), _RELATION) if negated else (body, _AND)
        quantifier = "∄" if negated else "∃"
        parts = self._display_parts(node.parts, caption.spelling)
        first = parts[0]
        if (len(node.variables) == 1 and len(parts) > 1 and isinstance(first, Atom)
                and first.head == "in" and first.arguments[0] == node.variables[0]):
            binder = (f"{caption.token(node.variables[0])} ∈ "
                      f"{caption.term(_substitute_term(_Leaf(first.arguments[1]), values))}")
            parts = parts[1:]
        else:
            binder = ", ".join(caption.token(variable) for variable in node.variables)
        context = _OR if len(parts) == 1 else _AND
        body = self._conjunction(
            [self._formula_in(part, values, caption, context) for part in parts],
            caption.spelling)
        return f"{quantifier} {binder}: {body}", _QUANTIFIED

    def _atom_reading(self, atom: Atom, negated: bool, values: dict[str, object],
              caption: _Caption) -> tuple[str, int]:
        """
        @brief Spell one atom through the notation of its MPL.

        @details Every MPL of the run reads through its notation, the
        common-notation template its MPL folder's `interfaces.json` gives it
        (the atomic `in`, `=`, `in2` and `in3` through
        `notation_template.ATOMIC_NOTATIONS`): `M = [n, m]`, `f: X → Y`,
        `a div d = q`, `m = min M`, …; a notation that reads by a slot takes
        the reading of the slot's value. A named definition is never
        unfolded; only a numbered compiled name expands from the GL binaries,
        and that expansion stops at every named definition it contains.
        Arguments carry the substitutions. A negated atom reads through the
        notation's negated template, or as ¬(…) of its reading.

        @param atom The atom.
        @param negated Whether the atom is negated.
        @param values Substitutions in force.
        @param caption Per-caption state.
        @return `(text, strength)`.
        @invariant An atom whose MPL has no notation is a numbered compiled
        name with a GL binary definition; a notation that reads by a slot has
        a reading for the slot's value.
        """
        if atom.head not in self.notations:
            assert _COMPILED_NAME.fullmatch(atom.head), f"MPL without a notation: {atom.head}"
            return self._compiled(atom, negated, values, caption)
        self._check_arity(atom)
        slots, notation = self.notations[atom.head]
        arguments = dict(zip(slots, atom.arguments))
        selection = {slot: caption.binding.get(value, value) for slot, value in arguments.items()}
        chosen = notation_template.choose(notation, selection)
        assert chosen is not None, (f"{atom.head}: its notation has no reading for slot "
                                    f"{notation['by']} = {arguments[notation['by']]}")
        if negated and "negated" in chosen:
            return self._read(chosen["negated"], arguments, values, caption)
        return self._read(chosen["reads"], arguments, values, caption, negate=negated)

    def _check_arity(self, atom: Atom) -> None:
        """
        @brief Assert that an atom carries one argument per slot of its MPL.

        @details A notation addresses arguments by slot, so an atom with
        another number of arguments cannot be read; it asserts instead of
        falling through to another reading.

        @param atom An atom whose MPL has a notation.
        @invariant `len(atom.arguments)` is the number of slots of the MPL.
        """
        slots = self.notations[atom.head][0]
        assert len(atom.arguments) == len(slots), f"{atom.head} needs {len(slots)} arguments: {atom.arguments!r}"

    def atom_reading(self, head: str, arguments, negated: bool = False, as_html: bool = True) -> str:
        """
        @brief One atom in common notation, through its MPL's notation.

        @details The MPL editor reads its notations with it (previews, the
        definition's head), so they read as the books read them.

        @param head The MPL's name (one of the renderer's notations).
        @param arguments The atom's arguments, one per slot.
        @param negated True for the negated atom.
        @param as_html True for the page spelling, False for plain text.
        @return The reading.
        """
        caption = self._caption(_HTML if as_html else _TEXT, set(arguments))
        return self._atom(Atom(head, tuple(arguments)), negated, {}, caption)[0]

    def _read(self, nodes: tuple, arguments: dict[str, str], values: dict[str, object],
              caption: _Caption, negate: bool = False) -> tuple[str, int]:
        """
        @brief Lay out one reading of a notation with an atom's arguments.

        @details The reading's lines (`\\\\`) stand one under the other in
        structured HTML, each continuation indented (`_continued_lines`), and
        side by side elsewhere. A line that opens with ∀, ∃ or ∄ keeps its
        binder, up to the first `:` outside brackets, on one line; the rest
        splits at ∧ outside brackets into parts, each kept on one line and set
        as a conjunction (`_conjunction`), in structured HTML one under the
        other in brackets. Binding strength: a reading whose first line has a
        binder is quantified, one with several lines or parts a conjunction,
        a statement `f: X → Y` a type, every other one a relation. A reading
        negated here is ¬(…); a one-part reading keeps the sign on its line.

        @param nodes The template's nodes (`notation_template.parse`).
        @param arguments Slot name → the atom's argument.
        @param values Substitutions in force.
        @param caption Per-caption state.
        @param negate True to negate the reading as ¬(…).
        @return `(text, strength)`.
        """
        spelling = caption.spelling
        if _template_letters_frozen(tuple(nodes)):
            caption.used_template_letters = True
            # A letter the reading writes itself (∃ m, n …) that a variable of the caption carries is
            # numbered (m₁), so it never reads as that variable.
            mapping = _reading_letter_map(nodes, caption.avoided_letters(), caption.taken)
            if mapping:
                nodes = _renamed_template(nodes, mapping)
        lines = _analyze_template(tuple(nodes))
        texts, quantified = [], False
        single_line = len(lines) == 1
        for number, (binder_code, part_codes, is_type) in enumerate(lines):
            parts = [self._eval_compiled_piece(code, arguments, values, caption) for code in part_codes]
            if single_line and binder_code is None and len(parts) == 1:
                if negate:
                    return spelling.nowrap(spelling.negation(parts[0])), _RELATION
                return spelling.nowrap(parts[0]), _TYPE if is_type else _RELATION
            text = self._conjunction([spelling.nowrap(part) for part in parts], spelling)
            if binder_code is not None:
                quantified = quantified or number == 0
                binder_text = self._eval_compiled_piece(binder_code, arguments, values, caption)
                text = f"{spelling.nowrap(binder_text)} {text}"
            texts.append(text)
        if len(texts) == 1:
            text = texts[0]
        elif self.structured_implications and spelling.as_html:
            text = _continued_lines(texts)
        else:
            text = " ".join(texts)
        if negate:
            return spelling.negation(text), _RELATION
        return text, _QUANTIFIED if quantified else _AND

    def _piece(self, nodes, arguments: dict[str, str], values: dict[str, object],
               caption: _Caption) -> str:
        """
        @brief Spell a run of template nodes, a part of a reading's line.

        @details Operands (slots, letters and digits, an application `f(x)`)
        joined by `+`, `·`, div, mod or a slot standing between two of them
        form a term (`_side`), which `_Caption.term` spells, so a substituted
        argument gets the parentheses it needs; a term beside `\\text{…}`
        words is a word of the sentence (`_word`). Symbols and names are
        literal text, words too, but a hyphenated word is kept on one line
        (`_Spelling.words`); `\\mbox{…}` is a unit kept on one line; `|_{…}`
        restricts the term spelled just before it; a product or sum takes
        the operand after it (`_big_body`). A run of spaces is one space.

        @param nodes The nodes (a part, a binder or a group's content).
        @param arguments Slot name → the atom's argument.
        @param values Substitutions in force.
        @param caption Per-caption state.
        @return The spelled text.
        """
        return self._eval_compiled_piece(_compile_piece(tuple(nodes)), arguments, values, caption)

    def _eval_operand_spec(self, spec: tuple, arguments: dict[str, str],
                           values: dict[str, object]) -> object:
        """
        @brief Instantiate a pre-compiled operand instruction into a term tree.
        @details Applies algebraic substitutions from `values` at slot and power
        positions and constructs nested `_Apply` and `_Power` nodes.
        @param spec Tuple `(is_slot, name_or_text, inner_spec_or_None, exp_slot_or_None)`.
        @param arguments Slot name → the atom's argument.
        @param values Substitutions in force.
        @return Instantiated term tree.
        """
        is_slot, name_or_text, inner_spec, exp_slot = spec
        if is_slot:
            tok = arguments[name_or_text]
            term = values.get(tok, _Leaf(tok))
        else:
            term = _Leaf(name_or_text)
        if inner_spec is not None:
            term = _Apply(term, self._eval_operand_spec(inner_spec, arguments, values))
        if exp_slot is not None:
            exp_tok = arguments[exp_slot]
            term = _Power(term, values.get(exp_tok, _Leaf(exp_tok)))
        return term

    def _eval_compiled_piece(self, ops: tuple, arguments: dict[str, str],
                             values: dict[str, object], caption: _Caption) -> str:
        """
        @brief Execute pre-compiled template instructions for one reading piece.
        @details Replays literal fragments, operand terms, dynamic slot operators,
        large operators (including `id(index)` contraction), boxes, and
        restrictions, preserving multi-space collapse and edge stripping.
        @param ops Pre-compiled instruction tuple from `_compile_piece`.
        @param arguments Slot name → the atom's argument.
        @param values Substitutions in force.
        @param caption Per-caption state.
        @return The spelled text with runs of spaces collapsed and stripped.
        """
        spelling = caption.spelling
        as_html = spelling.as_html
        out: list[str] = []
        for op in ops:
            tag = op[0]
            if tag == _OP_LIT:
                out.append(op[1] if as_html else op[2])
            elif tag == _OP_SIDE:
                _, operand_specs, operator_specs, beside_words = op
                if not operator_specs:
                    term = self._eval_operand_spec(operand_specs[0], arguments, values)
                else:
                    operands = [self._eval_operand_spec(s, arguments, values) for s in operand_specs]
                    operators = [arguments[val] if is_s else val for is_s, val in operator_specs]
                    term = _operation_tree(operands, operators)
                out.append(self._word(term, caption) if beside_words else caption.term(term))
            elif tag == _OP_BIG_PLAIN:
                _, html_sym, text_sym, body_spec, scripts = op
                sym_text = html_sym if as_html else text_sym
                body = caption.term(self._eval_operand_spec(body_spec, arguments, values))
                for s_text, s_sup in scripts:
                    body += spelling.script(s_text, s_sup)
                out.append(f"{sym_text} {body}")
            elif tag == _OP_BIG_INDEXED:
                _, symbol, big_index, lower_ops, upper_ops, body_spec, scripts = op
                term = self._eval_operand_spec(body_spec, arguments, values)
                identity = (isinstance(term, _Apply) and term.function == _Leaf("id")
                            and term.argument == _Leaf(big_index))
                body = caption.term(term.argument if identity else term)
                for s_text, s_sup in scripts:
                    body += spelling.script(s_text, s_sup)
                out.append(spelling.big_operator(
                    symbol,
                    self._eval_compiled_piece(lower_ops, arguments, values, caption),
                    self._eval_compiled_piece(upper_ops, arguments, values, caption),
                    body,
                    big_index,
                ))
            elif tag == _OP_SCRIPT:
                _, s_text, s_sup = op
                out.append(spelling.script(s_text, s_sup))
            elif tag == _OP_SLOTSCRIPT:
                _, slot_name, is_sup = op
                tok = arguments[slot_name]
                spelled = caption.term(values.get(tok, _Leaf(tok)))
                if is_sup:
                    out.append(spelling.power("", spelled))
                else:
                    out.append(f"<sub>{spelled}</sub>" if as_html else f"_{spelled}")
            elif tag == _OP_BOX:
                out.append(spelling.unit(self._eval_compiled_piece(op[1], arguments, values, caption)))
            else:
                assert tag == _OP_RESTRICTION
                assert out, "a restriction follows the term it restricts"
                out.append(spelling.restriction(out.pop(), self._eval_compiled_piece(op[1], arguments, values, caption)))
        joined = "".join(out)
        if "  " in joined:
            joined = _MULTI_SPACE.sub(" ", joined)
        return joined.strip()

    def _side(self, nodes: list, index: int, arguments: dict[str, str],
              values: dict[str, object]) -> tuple[object, int]:
        """
        @brief The term that starts at an operand: operands joined by operations.

        @details `+` binds looser than `·`, div and mod; a slot standing
        between two operands is the operation its argument names (`+`, `*`,
        or another, spelled as a function of both); equal precedences group
        from the left.

        @param nodes The nodes.
        @param index Position of the first operand.
        @param arguments Slot name → the atom's argument.
        @param values Substitutions in force.
        @return `(term, position after it)`.
        """
        operands, operators = [], []
        term, index = self._operand(nodes, index, arguments, values)
        operands.append(term)
        while True:
            at = _skip_spaces(nodes, index)
            operator = _template_operator(nodes, at, arguments)
            after = _skip_spaces(nodes, at + 1)
            if operator is None or after >= len(nodes) or not _starts_operand(nodes[after]):
                break
            term, index = self._operand(nodes, after, arguments, values)
            operators.append(operator)
            operands.append(term)
        return _operation_tree(operands, operators), index

    def _operand(self, nodes: list, index: int, arguments: dict[str, str],
                 values: dict[str, object]) -> tuple[object, int]:
        """
        @brief The operand at a position: a slot's argument (substituted) or written letters and digits,
        applied to the operand in the parentheses that follow it directly, raised to the slot superscript
        that follows it directly (`{a}^{{n}}`).

        @param nodes The nodes.
        @param index Position of a slot or of letters.
        @param arguments Slot name → the atom's argument.
        @param values Substitutions in force.
        @return `(term, position after it)`.
        """
        node = nodes[index]
        if isinstance(node, notation_template.Slot):
            term = _substitute_term(_Leaf(arguments[node.name]), values)
        else:
            assert isinstance(node, notation_template.Letters), f"{node!r} is no operand"
            term = _Leaf(node.text)
        index += 1
        if (index + 1 < len(nodes) and nodes[index] == notation_template.Glyph("(")
                and _starts_operand(nodes[index + 1])):
            inner, after = self._operand(nodes, index + 1, arguments, values)
            if after < len(nodes) and nodes[after] == notation_template.Glyph(")"):
                term, index = _Apply(term, inner), after + 1
        if (index < len(nodes) and isinstance(nodes[index], notation_template.SlotScript)
                and nodes[index].superscript):
            exponent = _substitute_term(_Leaf(arguments[nodes[index].slot]), values)
            return _Power(term, exponent), index + 1
        return term, index

    def _big_body(self, nodes: list, index: int, big, arguments: dict[str, str],
                  values: dict[str, object], caption: _Caption) -> tuple[str, int]:
        """
        @brief The term a product or sum applies to: the operand after it, with its scripts.

        @details The identity `id` applied to the index reads as the index
        alone (`∑ i`, as a fold of the identity reads).

        @param nodes The nodes.
        @param index Position after the product or sum.
        @param big The `notation_template.Big` node.
        @param arguments Slot name → the atom's argument.
        @param values Substitutions in force.
        @param caption Per-caption state.
        @return `(spelled term, position after it)`.
        @invariant An operand follows (Compile checks it).
        """
        index = _skip_spaces(nodes, index)
        assert index < len(nodes) and _starts_operand(nodes[index]), "a product or sum is followed by its term"
        term, index = self._operand(nodes, index, arguments, values)
        identity = (big.index is not None and isinstance(term, _Apply) and term.function == _Leaf("id")
                    and term.argument == _Leaf(big.index))
        body = caption.term(term.argument if identity else term)
        while index < len(nodes) and isinstance(nodes[index], notation_template.Script):
            body += caption.spelling.script(nodes[index].text, nodes[index].superscript)
            index += 1
        return body, index

    def _word(self, term: object, caption: _Caption) -> str:
        """
        @brief Spell a term that stands in a sentence.

        @details An operation or a large operator is parenthesized, so a
        compound argument stays one subject ("(v₁ + v₂) is prime"); leaves
        and applications need nothing.

        @param term The term.
        @param caption Per-caption state.
        @return The spelled term.
        """
        if isinstance(term, _Big):
            return caption.spelling.big_parentheses(caption.term(term))
        if isinstance(term, (_Operation, _Fold)):
            return f"({caption.term(term)})"
        return caption.term(term)

    def _prefer_letters(self, parts: list, names: list[str], caption: _Caption) -> None:
        """
        @brief Give the fresh names of an expansion the letters of their slots.

        @details The expansion's atoms are read in syntax order, the atoms of
        `in` and `=` last (`preferred_names.LAST_RESORT`); a fresh name takes
        the letters of the first slot that gives some (`slot_letters`, through
        compiled names `preferred_names.inherited_letters`), so the bound
        variable of `∃ x̃: s(x̃) = n` is named by in2's input.

        @param parts The instantiated elements of a compiled name.
        @param names The fresh names the instantiation minted.
        @param caption Per-caption state.
        @return None.
        """
        fresh = set(names)
        found_atoms = [found for part in parts for found in _atoms_of(part)]
        for last in (False, True):
            for found in found_atoms:
                if (found.head in LAST_RESORT) != last:
                    continue
                for position, token in enumerate(found.arguments):
                    if token in fresh:
                        letters = inherited_letters(found.head, position, self.slot_letters, self.definitions,
                                                    self.letter_memo)
                        if letters:
                            caption.prefer(token, letters)

    def _compiled(self, atom: Atom, negated: bool, values: dict[str, object],
                  caption: _Caption) -> tuple[str, int]:
        """
        @brief Unfold a numbered compiled name through its definition in the
        GL binaries.

        @details `and` is a conjunction, `or` a disjunction, `existence`
        "∃ y: first ∧ body" and `implication` a nested chain
        "∀ …: … ⇒ …"; bound digits get fresh caption names. The unfolding
        continues through nested numbered names and stops at every named
        definition, which reads through its notation (`_atom`).

        @param atom Numbered compiled-name atom.
        @param negated Whether the atom is negated.
        @param values Substitutions in force.
        @param caption Per-caption state.
        @return `(text, strength)`.
        @invariant Every compiled name in a proof graph has its binary entry.
        """
        entry = self.definitions.get(atom.head)
        assert entry is not None, (
            f"predicate without a notation or a GL binary definition: {atom.head}")
        category, parts, anchor_names, names = _instantiate(
            entry, atom, lambda _digit: caption.fresh(), self.anchor_signatures)
        self._prefer_letters(parts, names, caption)
        if category == "existence":
            assert len(parts) == 2, f"existence {atom.head} needs two elements"
            return self._existence(_Existence(tuple(names), tuple(parts)), negated, values, caption)
        if category == "implication":
            node = parts[-1]
            for premise in reversed(parts[1 if anchor_names else 0:-1]):
                node = Implication((), premise, node)
            if anchor_names:
                node = Implication(tuple(anchor_names), parts[0],
                                   Implication(tuple(names), node.premise, node.conclusion)
                                   if isinstance(node, Implication) and names else node)
            elif isinstance(node, Implication):
                node = Implication(tuple(names), node.premise, node.conclusion)
        elif len(parts) == 1:
            node = parts[0]
        elif category == "and":
            node = Conjunction(tuple(parts))
        else:
            assert category == "or", f"unknown compiled category {category!r}"
            node = _Disjunction(tuple(parts))
        if not negated:
            return self._formula(node, values, caption)
        if isinstance(node, Implication) and _inclusion(_flatten_chain(node)) is not None:
            return self._formula(Negation(node), values, caption)
        if isinstance(node, (Conjunction, _Disjunction, Implication)):
            return caption.spelling.negation(self._formula(node, values, caption)[0]), _RELATION
        return self._formula(Negation(node), values, caption)


def reading_notations(entries) -> dict[str, tuple[tuple[str, ...], dict]]:
    """
    @brief The notations a `ReadableForm` reads atoms through: the given MPLs' and the atomic MPLs', parsed.

    @details The books take the run's MPLs from its `ConfigVisu.json`
    (`generate_full_proof_graph._notations`), the MPL editor the folder it
    edits; the atomic MPLs read as `notation_template.ATOMIC_NOTATIONS`.

    @param entries Iterable of `(name, slots, notation)`: an MPL, its slot names and its
        notation as `interfaces.json` holds it.
    @return MPL name → (slot names, the notation with its templates read into nodes).
    @invariant Every template reads (Compile checked it); a problem asserts.
    """
    atomic = [(name, notation_template.ATOMIC_SLOTS[name], notation)
              for name, notation in notation_template.ATOMIC_NOTATIONS.items()]
    parsed_notations = {}
    for name, slots, notation in [*atomic, *entries]:
        parsed, problems = notation_template.parse_notation(notation, slots)
        assert not problems, f"{name}: the notation does not read: {problems}"
        parsed_notations[name] = (tuple(slots), parsed)
    return parsed_notations


_OP_LIT = 0
_OP_SIDE = 1
_OP_BIG_PLAIN = 2
_OP_BIG_INDEXED = 3
_OP_SCRIPT = 4
_OP_SLOTSCRIPT = 5
_OP_BOX = 6
_OP_RESTRICTION = 7


def _compile_operand(nodes: tuple, index: int) -> tuple[tuple, int]:
    """
    @brief Pre-compile an operand span from template nodes starting at `index`.
    @details Captures a slot or literal base, optional parenthesized inner
    operand application, and optional trailing slot superscript power.
    @param nodes Tuple of template nodes.
    @param index Position of a `Slot` or `Letters` node.
    @return `(operand_spec, next_index)` matching `_operand` parse structure.
    """
    node = nodes[index]
    if isinstance(node, notation_template.Slot):
        base_spec = (True, node.name)
    else:
        assert isinstance(node, notation_template.Letters), f"{node!r} is no operand"
        base_spec = (False, node.text)
    index += 1
    inner_spec = None
    if (index + 1 < len(nodes) and nodes[index] == notation_template.Glyph("(")
            and _starts_operand(nodes[index + 1])):
        cand_inner, after = _compile_operand(nodes, index + 1)
        if after < len(nodes) and nodes[after] == notation_template.Glyph(")"):
            inner_spec = cand_inner
            index = after + 1
    exp_slot = None
    if (index < len(nodes) and isinstance(nodes[index], notation_template.SlotScript)
            and nodes[index].superscript):
        exp_slot = nodes[index].slot
        index += 1
    return (base_spec[0], base_spec[1], inner_spec, exp_slot), index


def _compile_side(nodes: tuple, index: int) -> tuple[tuple, tuple, int]:
    """
    @brief Pre-compile a sequence of operands joined by template operators starting at `index`.
    @details Records operand spans and binary operators (`+`, `*`, `div`, `mod`,
    or dynamic `Slot` operator names) so `_operation_tree` runs over resolved terms.
    @param nodes Tuple of template nodes.
    @param index Position of the first operand.
    @return `(operand_specs, operator_specs, next_index)`.
    """
    operand_specs = []
    operator_specs = []
    op_spec, index = _compile_operand(nodes, index)
    operand_specs.append(op_spec)
    while True:
        at = _skip_spaces(nodes, index)
        op_node = nodes[at] if at < len(nodes) else None
        if op_node == notation_template.Glyph("+"):
            parsed_op = (False, "+")
        elif op_node == notation_template.Glyph("·"):
            parsed_op = (False, "*")
        elif isinstance(op_node, notation_template.Name) and op_node.text in ("div", "mod"):
            parsed_op = (False, op_node.text)
        elif isinstance(op_node, notation_template.Slot):
            parsed_op = (True, op_node.name)
        else:
            parsed_op = None
        after = _skip_spaces(nodes, at + 1)
        if parsed_op is None or after >= len(nodes) or not _starts_operand(nodes[after]):
            break
        next_op, index = _compile_operand(nodes, after)
        operator_specs.append(parsed_op)
        operand_specs.append(next_op)
    return tuple(operand_specs), tuple(operator_specs), index


@lru_cache(maxsize=4096)
def _compile_piece(nodes: tuple) -> tuple:
    """
    @brief Compile a template piece into an instruction tuple for fast repeated evaluation.
    @details Precomputes literal HTML/text fragments, operand spans, big operators,
    boxes, and restrictions once per distinct template node sequence.
    @param nodes Tuple of template nodes for one piece.
    @return Immutable tuple of instructions interpreted by `ReadableForm._eval_compiled_piece`.
    """
    ops: list[tuple] = []
    index = 0
    n = len(nodes)
    while index < n:
        node = nodes[index]
        if _starts_operand(node):
            start = index
            operand_specs, operator_specs, index = _compile_side(nodes, index)
            beside_words = _beside_words(nodes, start, -1) or _beside_words(nodes, index - 1, 1)
            ops.append((_OP_SIDE, operand_specs, operator_specs, beside_words))
            continue
        if isinstance(node, notation_template.Big):
            cursor = _skip_spaces(nodes, index + 1)
            assert cursor < n and _starts_operand(nodes[cursor]), "a product or sum is followed by its term"
            body_spec, cursor = _compile_operand(nodes, cursor)
            scripts: list[tuple[str, bool]] = []
            while cursor < n and isinstance(nodes[cursor], notation_template.Script):
                scripts.append((nodes[cursor].text, nodes[cursor].superscript))
                cursor += 1
            if node.index is None:
                ops.append((_OP_BIG_PLAIN, _HTML.text(node.symbol), _TEXT.text(node.symbol), body_spec, tuple(scripts)))
            else:
                ops.append((
                    _OP_BIG_INDEXED,
                    node.symbol,
                    node.index,
                    _compile_piece(tuple(node.lower)),
                    _compile_piece(tuple(node.upper)),
                    body_spec,
                    tuple(scripts),
                ))
            index = cursor
            continue
        if isinstance(node, notation_template.Space):
            ops.append((_OP_LIT, " ", " "))
        elif isinstance(node, notation_template.Words):
            ops.append((_OP_LIT, _HTML.words(node.text), node.text))
        elif isinstance(node, (notation_template.Glyph, notation_template.Name)):
            ops.append((_OP_LIT, _HTML.text(node.text), node.text))
        elif isinstance(node, notation_template.DoubleStruck):
            if node.letter == "N":
                ops.append((_OP_LIT, _HTML.naturals(), "ℕ"))
            else:
                glyph = notation_template.DOUBLE_STRUCK[node.letter]
                ops.append((_OP_LIT, _HTML.text(glyph), glyph))
        elif isinstance(node, notation_template.Script):
            ops.append((_OP_SCRIPT, node.text, node.superscript))
        elif isinstance(node, notation_template.SlotScript):
            ops.append((_OP_SLOTSCRIPT, node.slot, node.superscript))
        elif isinstance(node, notation_template.Box):
            ops.append((_OP_BOX, _compile_piece(tuple(node.content))))
        else:
            assert isinstance(node, notation_template.Restriction), f"no layout for {node!r} inside a line"
            ops.append((_OP_RESTRICTION, _compile_piece(tuple(node.content))))
        index += 1
    return tuple(ops)


@lru_cache(maxsize=4096)
def _template_letters_frozen(nodes: tuple) -> frozenset[str]:
    """
    @brief Cached frozenset of self-written letters in `nodes`.
    @details Allows `ReadableForm._read` to skip `avoided_letters` when a
    template writes no operand, script, or big-operator index letters of its own.
    @param nodes Tuple of template nodes.
    @return Frozenset of letters introduced by the template itself.
    """
    return frozenset(_template_letters(nodes))


@lru_cache(maxsize=4096)
def _analyze_template(nodes: tuple) -> tuple[tuple[tuple | None, tuple[tuple, ...], bool], ...]:
    """
    @brief Pre-split and compile a template's lines, binders, conjunction parts, and type flag.
    @details Splits at line breaks and conjunctions outside brackets, separates
    leading quantifier binders up to `:`, and records single-line type statements.
    @param nodes Tuple of template nodes.
    @return Tuple of `(compiled_binder_or_None, compiled_parts_tuple, is_type)` per line.
    """
    raw_lines = _template_split(nodes, notation_template.Break())
    single_line = len(raw_lines) == 1
    analyzed = []
    for line in raw_lines:
        binder, body = _template_binder(line)
        raw_parts = _template_split(body, notation_template.Glyph("∧"))
        is_type = single_line and binder is None and len(raw_parts) == 1 and _template_type(body)
        compiled_binder = _compile_piece(tuple(binder)) if binder is not None else None
        compiled_parts = tuple(_compile_piece(tuple(part)) for part in raw_parts)
        analyzed.append((compiled_binder, compiled_parts, is_type))
    return tuple(analyzed)


def _template_letters(nodes) -> dict[str, set[str]]:
    """
    @brief The letters a reading writes itself, by where they stand.

    @details A reading writes letters of its own in operands (`∃ m, n`), in
    scripts (`p_k`), as the index of a product or sum and inside its bounds,
    units and restrictions; `\\text{…}` words and names are no letters of
    this kind.

    @param nodes A template's nodes.
    @return Letter → the places it stands: "operand", "sub", "sup".
    """
    found: dict[str, set[str]] = {}

    def add(text: str, place: str) -> None:
        for character in text:
            if character.isalpha():
                found.setdefault(character, set()).add(place)

    for node in nodes:
        if isinstance(node, notation_template.Letters):
            add(node.text, "operand")
        elif isinstance(node, notation_template.Script):
            add(node.text, "sup" if node.superscript else "sub")
        elif isinstance(node, notation_template.Big):
            add(node.index or "", "operand")
            for part in (node.lower, node.upper):
                for letter, places in _template_letters(part).items():
                    found.setdefault(letter, set()).update(places)
        elif isinstance(node, (notation_template.Box, notation_template.Restriction)):
            for letter, places in _template_letters(node.content).items():
                found.setdefault(letter, set()).update(places)
    return found


def _reading_letter_map(nodes, avoided: set[str], taken: set[str]) -> dict[str, int]:
    """
    @brief Which letters a reading writes numbered, so none reads as a variable of its caption.

    @details A letter the reading writes itself and a variable of the caption
    carries (`_Caption.avoided_letters`) keeps its letter and takes the
    smallest index from 1 that no token of the caption holds with it: the
    reading's `m` is written `m₁`, as a variable keeps the letter its slot
    gives and is numbered (`preferred_names`).

    @param nodes A template's nodes.
    @param avoided The letters of the caption's variables.
    @param taken The tokens of the captioned expressions (`_Caption.taken`).
    @return Letter → its index, empty when nothing clashes.
    """
    mapping: dict[str, int] = {}
    for letter in sorted(set(_template_letters(nodes)) & avoided):
        index = 1
        while letter + subscript(index) in taken:
            index += 1
        mapping[letter] = index
    return mapping


def _renamed_template(nodes, mapping: dict[str, int]) -> tuple:
    """
    @brief A template's nodes with the letters it writes itself numbered.

    @details An operand and a product's index write the index in subscript
    digits after the letter (`m₁`), which the books spell as a numbered
    name; a script writes it in plain digits after the letter, which the
    script's spelling lowers with it (`p_{k1}`).

    @param nodes A template's nodes.
    @param mapping Letter → index (`_reading_letter_map`).
    @return The nodes, every written letter of the mapping numbered; slots, words and names unchanged.
    """
    def operand(text: str) -> str:
        return "".join(character + subscript(mapping[character]) if character in mapping else character
                       for character in text)

    def script(text: str) -> str:
        return "".join(character + str(mapping[character]) if character in mapping else character
                       for character in text)

    out = []
    for node in nodes:
        if isinstance(node, notation_template.Letters):
            out.append(notation_template.Letters(operand(node.text)))
        elif isinstance(node, notation_template.Script):
            out.append(notation_template.Script(script(node.text), node.superscript))
        elif isinstance(node, notation_template.Big):
            out.append(notation_template.Big(node.symbol, operand(node.index) if node.index else node.index,
                                             _renamed_template(node.lower, mapping),
                                             _renamed_template(node.upper, mapping)))
        elif isinstance(node, notation_template.Box):
            out.append(notation_template.Box(_renamed_template(node.content, mapping)))
        elif isinstance(node, notation_template.Restriction):
            out.append(notation_template.Restriction(_renamed_template(node.content, mapping)))
        else:
            out.append(node)
    return tuple(out)


def reading_letters(entries) -> dict[str, tuple]:
    """
    @brief The letters each slot of an MPL gives its variables, for a `ReadableForm`.

    @details The books take them from the run's `ConfigVisu.json`
    (`preferred_names`, slot name → letters in order of preference,
    `generate_full_proof_graph`).

    @param entries Iterable of `(name, slots, letters)`: an MPL, its slot names and its slot name → letters map.
    @return MPL name → the letters of each slot (empty for a slot giving none), for every MPL.
    """
    return {name: tuple(tuple(letters.get(slot, ())) for slot in slots) for name, slots, letters in entries}


def _bracket_step(node) -> int:
    """
    @brief How a template node changes the bracket depth.

    @param node A template node.
    @return 1 for an opening bracket, -1 for a closing one, 0 otherwise.
    """
    if isinstance(node, notation_template.Glyph):
        if node.text in ("(", "[", "{"):
            return 1
        if node.text in (")", "]", "}"):
            return -1
    return 0


def _template_split(nodes, separator) -> list[list]:
    """
    @brief Split template nodes at a separator; a `∧` counts outside brackets only.

    @details Lines split at every line break; the parts of a line at `∧`
    outside brackets. Each piece loses the spaces at its ends.

    @param nodes The nodes.
    @param separator `notation_template.Break()` or `notation_template.Glyph("∧")`.
    @return The pieces, at least one.
    """
    pieces, current, depth = [], [], 0
    for node in nodes:
        if node == separator and (depth == 0 or isinstance(node, notation_template.Break)):
            pieces.append(notation_template.trimmed(current))
            current = []
            continue
        depth += _bracket_step(node)
        current.append(node)
    pieces.append(notation_template.trimmed(current))
    return pieces


def _template_binder(line: list) -> tuple[list | None, list]:
    """
    @brief A line's binder: from its ∀, ∃ or ∄ up to the first `:` outside brackets.

    @param line The nodes of one line.
    @return `(binder nodes, the rest)`, or `(None, line)` for a line without a binder.
    """
    if not line or not (isinstance(line[0], notation_template.Glyph)
                        and line[0].text in notation_template.QUANTIFIERS):
        return None, line
    depth = 0
    for index, node in enumerate(line):
        depth += _bracket_step(node)
        if depth == 0 and node == notation_template.Glyph(":"):
            return line[:index + 1], notation_template.trimmed(line[index + 1:])
    return None, line


def _template_type(nodes: list) -> bool:
    """
    @brief Whether a part states a function type `f: X → Y`: a `:` and after it a `→`, outside brackets.

    @param nodes The nodes of one part.
    @return True for a type statement.
    """
    depth, colon = 0, False
    for node in nodes:
        depth += _bracket_step(node)
        if depth == 0 and node == notation_template.Glyph(":"):
            colon = True
        elif depth == 0 and colon and node == notation_template.Glyph("→"):
            return True
    return False


def _starts_operand(node) -> bool:
    """
    @brief Whether a template node is an operand: a slot, or letters or digits written in the template.

    @param node A template node.
    @return True for an operand.
    """
    return isinstance(node, (notation_template.Slot, notation_template.Letters))


def _skip_spaces(nodes: list, index: int) -> int:
    """
    @brief The first position at or after `index` that holds no space.

    @param nodes The nodes.
    @param index A position.
    @return That position, or `len(nodes)`.
    """
    while index < len(nodes) and nodes[index] == notation_template.Space():
        index += 1
    return index


def _beside_words(nodes: list, position: int, step: int) -> bool:
    """
    @brief Whether the nearest node beside a position, spaces skipped, is `\\text{…}` words.

    @param nodes The nodes.
    @param position The position to look from.
    @param step -1 to look back, 1 to look ahead.
    @return True when words stand there.
    """
    index = position + step
    while 0 <= index < len(nodes) and nodes[index] == notation_template.Space():
        index += step
    return 0 <= index < len(nodes) and isinstance(nodes[index], notation_template.Words)


def _template_operator(nodes: list, at: int, arguments: dict[str, str]) -> str | None:
    """
    @brief The operation at a position after an operand, if one stands there.

    @details `+` is addition, `·` (`\\cdot`) multiplication, the names div
    and mod quotient and remainder; a slot is the operation its argument
    names (the caller checks that an operand follows).

    @param nodes The nodes.
    @param at The position.
    @param arguments Slot name → the atom's argument.
    @return The operation's token (`+`, `*`, `div`, `mod` or a slot's argument), or None.
    """
    if at >= len(nodes):
        return None
    node = nodes[at]
    if node == notation_template.Glyph("+"):
        return "+"
    if node == notation_template.Glyph("·"):
        return "*"
    if isinstance(node, notation_template.Name) and node.text in ("div", "mod"):
        return node.text
    if isinstance(node, notation_template.Slot):
        return arguments[node.name]
    return None


def _operation_tree(operands: list, operators: list) -> object:
    """
    @brief Join operands by binary operations: `·`, div and mod before `+`, equal precedences from the left.

    @details An operation that is no infix operation (a slot naming another
    function) binds tightest; `_Caption.term` spells it as a function of
    both operands.

    @param operands The operand terms, one more than operations.
    @param operators The operations' tokens between them.
    @return The term.
    """
    def precedence(operator: str) -> int:
        return _INFIX_PRECEDENCE.get(operator, 3)

    terms, pending = [operands[0]], []
    for operator, operand in zip(operators, operands[1:]):
        while pending and precedence(pending[-1]) >= precedence(operator):
            right = terms.pop()
            terms.append(_Operation(pending.pop(), terms.pop(), right))
        pending.append(operator)
        terms.append(operand)
    while pending:
        right = terms.pop()
        terms.append(_Operation(pending.pop(), terms.pop(), right))
    return terms[0]


# ---------------------------------------------------------------------------
# Anchor expansion (used by the anchor symbol map)
# ---------------------------------------------------------------------------

def expand_expr(expr: str):
    expanded_expr = expr[:]
    magic_string = "@19023847@"

    for core_expr in expression_utils.get_configuration_data():
        index = expr.find(r"(" + core_expr + r"[")
        if index != -1:
            index += 1
            replacing_args = expression_utils.get_args(expr[index:])
            args_to_be_replaced = expression_utils.get_args(
                expression_utils.get_configuration_data()[core_expr].short_mpl_raw)

            replacement_map = {}
            for ind in range(len(args_to_be_replaced)):
                replacement_map[args_to_be_replaced[ind]] = replacing_args[ind] + magic_string

            expanded_expr = (
                expression_utils.replace_keys_in_string(
                    expression_utils.get_configuration_data()[core_expr].full_mpl[:], replacement_map))
            expanded_expr = expanded_expr.replace(magic_string, "")

    return expanded_expr
