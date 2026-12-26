# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Unit tests of the common-notation template language (`notation_template`): nodes, problems, readings."""

import unittest

import notation_template as nt

SLOTS = ["N", "+", "f", "n", "m", "a", "b"]


def nodes(template, slots=SLOTS):
    """The nodes of a template that reads."""
    parsed, problems = nt.parse(template, slots)
    assert not problems, problems
    return parsed


class ParseTest(unittest.TestCase):
    def test_slots_symbols_names_words_and_letters(self):
        self.assertEqual(nodes(r"\gcd({a}, {b}) \ne 1"), (
            nt.Name("gcd"), nt.Glyph("("), nt.Slot("a"), nt.Glyph(","), nt.Space(), nt.Slot("b"), nt.Glyph(")"),
            nt.Space(), nt.Glyph("≠"), nt.Space(), nt.Letters("1")))
        self.assertEqual(nodes(r"  {a} \text{ is   odd} \mathbb{N} \operatorname{div}  "), (
            nt.Slot("a"), nt.Space(), nt.Words(" is odd"), nt.Space(), nt.DoubleStruck("N"), nt.Space(), nt.Name("div")))
        self.assertEqual(nodes(r"km2\{\}\ \quad x"), (nt.Letters("km"), nt.Letters("2"), nt.Glyph("{"), nt.Glyph("}"),
                                                       nt.Space(), nt.Space(), nt.Space(), nt.Letters("x")))

    def test_shift_symbols(self):
        r"""The shift signs: a notation such as "{a} = {b} \ll {n}" compiles."""
        self.assertEqual(nodes(r"{a} = {b} \ll {n}"), (
            nt.Slot("a"), nt.Space(), nt.Glyph("="), nt.Space(), nt.Slot("b"), nt.Space(), nt.Glyph("≪"), nt.Space(),
            nt.Slot("n")))
        self.assertEqual(nodes(r"{a} \gg {m}")[2], nt.Glyph("≫"))

    def test_boxes_restrictions_lines_scripts_and_products(self):
        self.assertEqual(nodes(r"{b} = \mbox{[{n}, {m}]}")[-1],
                         nt.Box((nt.Glyph("["), nt.Slot("n"), nt.Glyph(","), nt.Space(), nt.Slot("m"), nt.Glyph("]"))))
        self.assertEqual(nodes(r"{f}|_{\le {n}}")[-1], nt.Restriction((nt.Glyph("≤"), nt.Space(), nt.Slot("n"))))
        self.assertEqual(nodes(r"{a} \\ {b}"), (nt.Slot("a"), nt.Space(), nt.Break(), nt.Space(), nt.Slot("b")))
        self.assertEqual(nodes(r"p_0 x^{2}"), (nt.Letters("p"), nt.Script("0", False), nt.Space(), nt.Letters("x"),
                                              nt.Script("2", True)))
        self.assertEqual(nodes(r"\prod_{i={n}}^{{m}} {f}(i)")[0], nt.Big("∏", "i", (nt.Slot("n"),), (nt.Slot("m"),)))
        self.assertEqual(nodes(r"\sum p")[0], nt.Big("∑", None, (), ()))

    def test_problems_are_located(self):
        def problems(template):
            return nt.parse(template, SLOTS)[1]
        self.assertEqual(problems(r"\mbox{a \\ b}"),
                         ["a line break \\\\ stands between the lines of the reading, not inside {…} (character 9)"])
        self.assertEqual(problems(r"{a} |_{n}"),
                         ["a restriction |_{…} follows its function directly, as in {f}|_{\\le {n}} (character 5)"])
        self.assertEqual(problems(r"\prod_{i=0} p"),
                         ["\\prod takes both bounds, as in \\prod_{i=0}^{k}, or none (character 1)"])
        self.assertEqual(problems(r"\prod_{0}^{k} p"),
                         ["the lower bound of \\prod names its index, as in \\prod_{i=0}^{k} (character 1)"])
        self.assertEqual(problems(r"\sum_{i=0}^{k} = 1"),
                         ["\\sum needs the term it applies to after it, as in \\sum_{i=0}^{k} {f}(i) (character 1)"])
        # A reading may write any letter of its own; the books rename one that meets a variable.
        self.assertEqual(problems(r"\exists y: {a}"), [])
        self.assertEqual(problems(r"\mbox{{a}"), ["this { is never closed (character 6)"])
        self.assertEqual(problems(r"\text{every value}"), [])   # words may hold any letter

    def test_trimmed(self):
        self.assertEqual(nt.trimmed([nt.Space(), nt.Slot("a"), nt.Space(), nt.Slot("b"), nt.Space()]),
                         [nt.Slot("a"), nt.Space(), nt.Slot("b")])
        self.assertEqual(nt.trimmed([nt.Space()]), [])


class NotationTest(unittest.TestCase):
    ORDER = {"by": "+", "cases": {"+": {"reads": r"{n} \le {m}"}, "*": {"reads": r"{n} \mid {m}"}},
             "otherwise": {"reads": r"{n} \preceq {m}"}}

    def test_readings_and_choose(self):
        self.assertEqual([label for label, _ in nt.readings(self.ORDER)], ["case +", "case *", "otherwise"])
        self.assertEqual(nt.readings({"reads": "x"}), [("", {"reads": "x"})])
        self.assertEqual(nt.choose(self.ORDER, {"+": "*"}), {"reads": r"{n} \mid {m}"})
        self.assertEqual(nt.choose(self.ORDER, {"+": "s"}), {"reads": r"{n} \preceq {m}"})
        self.assertIsNone(nt.choose({"by": "+", "cases": {"+": {"reads": "x"}}}, {"+": "s"}))
        self.assertEqual(nt.choose({"reads": "x"}, {}), {"reads": "x"})

    def test_parse_notation(self):
        parsed, problems = nt.parse_notation(self.ORDER, ["N", "+", "n", "m"])
        self.assertEqual(parsed["by"], "+")
        self.assertEqual(parsed["cases"]["+"]["reads"], (nt.Slot("n"), nt.Space(), nt.Glyph("≤"), nt.Space(), nt.Slot("m")))
        self.assertEqual(problems, ["otherwise: reads: \\preceq is not a command of the notation (character 5)"])
        parsed, problems = nt.parse_notation({"reads": "{n}", "negated": r"\neg {n}"}, ["n"])
        self.assertEqual((parsed, problems), ({"reads": (nt.Slot("n"),), "negated": (nt.Glyph("¬"), nt.Space(), nt.Slot("n"))},
                                              []))

    def test_atomic_notations_read(self):
        for name, notation in nt.ATOMIC_NOTATIONS.items():
            self.assertEqual(nt.parse_notation(notation, nt.ATOMIC_SLOTS[name])[1], [], name)


if __name__ == "__main__":
    unittest.main()
