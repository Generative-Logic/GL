# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The book names of variables: the naming core and the processing's final naming."""

import re
import tempfile
import unittest
from pathlib import Path

import preferred_names as pn
import process_proof_graphs as ppg
from configuration_reader import configuration_reader

ROOT = Path(__file__).resolve().parent.parent
CONFIG = configuration_reader(ROOT / "files" / "runs" / "main" / "configs" / "ConfigVisu.json")
T = pn.TILDE
ANCHOR = "(AnchorPeano[N,i0,s,+,*,i1])"


class _Description:
    """A configured MPL as `Namer` reads it."""

    def __init__(self, short_mpl, inputs=(), outputs=(), letters=None):
        self.short_mpl_raw = short_mpl
        self.indices_input_args = list(inputs)
        self.indices_output_args = list(outputs)
        self.preferred_names = letters or {}


# add[a,b,c]: c = a + b, inputs a, b, output c; member[x,M]: x in M, letters on M only; in and =: the
# last-resort slots; odd: no letters.
DESCRIPTIONS = {
    "AnchorTest": _Description("(AnchorTest[N,s])"),
    "add": _Description("(add[1,2,3])", (0, 1), (2,), {"1": ("a", "b"), "2": ("b", "a"), "3": ("c", "d")}),
    "member": _Description("(member[1,2])", (0,), (), {"2": ("M", "L")}),
    "in": _Description("(in[1,2])", (), (), {"1": ("x", "y"), "2": ("X",)}),
    "=": _Description("(=[1,2])", (), (), {"1": ("x", "y"), "2": ("y", "x")}),
    "odd": _Description("(odd[1,2])"),
}
# and0's first parameter stands in in's slot and add's: add's letters win; its second only in in's.
DEFINITIONS = {"and0": {"signature": "(and0[u_1,u_2])", "elements": ["(in[u_1,u_2])", "(add[u_1,u_1,u_1])"]},
               "and1": {"signature": "(and1[u_1])", "elements": ["(and0[1,u_1])"]},
               "and2": {"signature": "(and2[u_1])", "elements": ["(odd[u_1,u_1])"]}}
ADDITION = "(>[v1,v2,v4,v5](add[v4,v1,v5])(>[](add[v1,v2,v4])(member[v5,N])))"


def namer():
    return pn.Namer(DESCRIPTIONS, DEFINITIONS)


class SpellingTests(unittest.TestCase):
    def test_subscript_index(self):
        self.assertEqual(pn.subscript(1), "₁")
        self.assertEqual(pn.subscript(12), "₁₂")
        with self.assertRaises(AssertionError):
            pn.subscript(0)

    def test_bound_mark_follows_the_letter(self):
        self.assertEqual(pn.with_bound_mark("a"), "a" + T)
        self.assertEqual(pn.with_bound_mark("a₁"), "a" + T + "₁")
        with self.assertRaises(AssertionError):
            pn.with_bound_mark("a" + T)

    def test_copy_suffixes(self):
        self.assertEqual(pn.split_copy("v3_copy"), ("v3", "_copy"))
        self.assertEqual(pn.split_copy("v3_copy_copy"), ("v3", "_copy_copy"))
        self.assertEqual(pn.split_copy("i1"), ("i1", ""))

    def test_letters_and_lists(self):
        self.assertTrue(pn.is_letter("a") and pn.is_letter("Z"))
        self.assertFalse(pn.is_letter("ab") or pn.is_letter("1") or pn.is_letter("ä") or pn.is_letter(""))
        self.assertEqual(pn.letter_list("a,b, c,,d "), ["a", "b", "c", "d"])
        self.assertEqual(pn.letter_list(""), [])

    def test_first_free_letter_then_the_list_with_an_index(self):
        self.assertEqual(pn._free_name(("a", "b"), set(), False), "a")
        self.assertEqual(pn._free_name(("a", "b"), {"a"}, False), "b")
        self.assertEqual(pn._free_name(("a", "b"), {"a", "b"}, False), "a₁")
        self.assertEqual(pn._free_name(("a", "b"), {"a", "b", "a₁"}, False), "b₁")
        self.assertEqual(pn._free_name(("a", "b"), {"a", "b", "a₁", "b₁"}, False), "a₂")
        self.assertEqual(pn._free_name(("a", "b"), {"a"}, True), "a" + T)
        self.assertEqual(pn._free_name(("a",), {"a" + T}, True), "a" + T + "₁")


class ExpressionTests(unittest.TestCase):
    def test_expression_end(self):
        self.assertEqual(pn._expression_end("!(a[x])(b[y])", 0), 6)
        self.assertEqual(pn._expression_end("(>[](a[x])(b[y]))", 0), 16)
        with self.assertRaises(AssertionError):
            pn._expression_end("x(a[x])", 0)
        with self.assertRaises(AssertionError):
            pn._expression_end("((a[x])", 0)

    def test_implication_chain(self):
        self.assertEqual(pn.implication_chain("(>[v1](in[v1,N])(>[v2]!(in[v2,N])(=[v1,v2])))"),
                         (["(in[v1,N])", "!(in[v2,N])"], "(=[v1,v2])"))
        self.assertEqual(pn.implication_chain("main_boundary_subproof_(in[v1,N])"),
                         ([], "main_boundary_subproof_(in[v1,N])"))
        with self.assertRaises(AssertionError):
            pn.implication_chain("(>[v1](in[v1,N])(=[v1,v1])(=[v1,v1]))")

    def test_atoms_in_order(self):
        self.assertEqual(pn.atoms("(>[v1](in3[v1,v2,v3,+])!(=[v3,v1]))"),
                         [("in3", ["v1", "v2", "v3", "+"]), ("=", ["v3", "v1"])])

    def test_processing_names(self):
        text = "(>[w1](in[w1,v2])(in3[v2_copy,v1,w1,+]))"
        self.assertEqual(pn.processing_names(text), ["w1", "v2", "v1"])
        self.assertEqual(pn.processing_names(text, "vV"), ["v2", "v1"])
        self.assertEqual(pn.processing_names("(in3[i1,rec,N,+])"), [])
        self.assertIsNotNone(pn.PROCESSING_NAME_IN_TEXT.search("(in[a,v12])"))
        self.assertIsNone(pn.PROCESSING_NAME_IN_TEXT.search("(in[av1,b])"))
        self.assertIsNone(pn.PROCESSING_NAME_IN_TEXT.search("(in[i0,N])"))
        self.assertEqual(pn.processing_names("main"), [])
        self.assertEqual(pn._processing_names_cached("(>[w1](in[w1,v2_copy_copy])(in[v2,V3]))", "V"), ("V3",))

    def test_rename_and_replace_keys_in_string_helpers(self):
        import expression_utils
        names = {"v1": "a", "v2": "b₁", "w1": "x" + T}
        self.assertEqual(pn.rename("(>[w1](in[w1,v1])(in3[v1_copy,v2,i1,+]))", names),
                         "(>[x" + T + "](in[x" + T + ",a])(in3[a_copy,b₁,i1,+]))")
        self.assertEqual(pn.rename("main", names), "main")
        self.assertEqual(pn.rename("(in[v3,N])", {}), "(in[v3,N])")
        # A processing name without a book name stays: the processing stops on it.
        self.assertEqual(pn.rename("(in[v3,N])", names), "(in[v3,N])")
        self.assertEqual(expression_utils.replace_keys_in_string("main", {"x": "y"}), "main")
        self.assertEqual(expression_utils.replace_keys_in_string("(in[1,10])", {"1": "a", "10": "b"}), "(in[a,b])")
        with self.assertRaises(AssertionError):
            expression_utils.replace_keys_in_string("(in[a,b])", {"a,b": "x"})

    def test_is_theorem_anchor_implication_fast_path(self):
        self.assertTrue(ppg.is_theorem_anchor_implication("(>[N](AnchorPeano[N])(in[a,N]))"))
        self.assertFalse(ppg.is_theorem_anchor_implication("(>[a](in[a,N])(in[a,N]))"))
        self.assertFalse(ppg.is_theorem_anchor_implication("(>[N](AnchorPeano[N](in[a,N]))"))
        self.assertFalse(ppg.is_theorem_anchor_implication("(>[N](AnchorPeano[N])"))
        self.assertFalse(ppg.is_theorem_anchor_implication(""))


class NamerTests(unittest.TestCase):
    def test_letters_constants_and_compiled_names(self):
        names = namer()
        self.assertEqual(names.constants, {"N", "s"})
        self.assertEqual(names.letters("add", 2), ("c", "d"))
        self.assertEqual(names.letters("member", 0), ())
        self.assertEqual(names.letters("odd", 1), ())
        with self.assertRaises(AssertionError):
            names.letters("add", 3)
        # A compiled name's slot gives the letters of the slot holding its parameter, in and = last, also
        # through another compiled name; a parameter in no lettered slot gives none.
        self.assertEqual(names.letters("and0", 0), ("a", "b"))
        self.assertEqual(names.letters("and0", 1), ("X",))
        self.assertEqual(names.letters("and1", 0), ("X",))
        self.assertEqual(names.letters("and2", 0), ())
        with self.assertRaises(AssertionError):
            names.letters("unknown", 0)

    def test_inherited_letters_directly(self):
        configured = {"in": (("x",), ("X",)), "add": (("a",), ("b",), ("c",))}
        memo = {}
        self.assertEqual(pn.inherited_letters("and0", 0, configured, DEFINITIONS, memo), ("a",))
        self.assertEqual(memo[("and0", 0)], ("a",))
        self.assertEqual(pn.inherited_letters("in", 1, configured, DEFINITIONS, {}), ("X",))
        with self.assertRaises(AssertionError):
            pn.inherited_letters("member", 0, configured, DEFINITIONS, {})

    def test_dataflow_orders_the_premises(self):
        # The first premise needs v4, which the second outputs: the second is read first.
        self.assertEqual([arguments for _, arguments in namer().ordered_atoms(ADDITION)],
                         [["v1", "v2", "v4"], ["v4", "v1", "v5"], ["v5", "N"]])
        # A cycle: the first remaining premise goes first.
        cycle = "(>[v1,v2](add[v1,v1,v2])(>[](add[v2,v2,v1])(member[v1,N])))"
        self.assertEqual([arguments for _, arguments in namer().ordered_atoms(cycle)],
                         [["v1", "v1", "v2"], ["v2", "v2", "v1"], ["v1", "N"]])
        # An integration goal's marker reads as its goal.
        self.assertEqual(namer().ordered_atoms(ADDITION + pn.INTEGRATION_GOAL), namer().ordered_atoms(ADDITION))
        self.assertEqual(pn.rename(ADDITION + pn.INTEGRATION_GOAL, {"v1": "a", "v2": "b", "v4": "c", "v5": "d"}),
                         "(>[a,b,c,d](add[c,a,d])(>[](add[a,b,c])(member[d,N])))" + pn.INTEGRATION_GOAL)

    def test_first_free_letter_of_the_first_lettered_slot(self):
        variables = ["v1", "v2", "v4", "v5"]
        self.assertEqual(namer().name(ADDITION, variables, {"N", "s"}),
                         {"v1": "a", "v2": "b", "v4": "c", "v5": "d"})
        # Every letter of the lists taken: the lists again with index 1.
        self.assertEqual(namer().name(ADDITION, variables, {"a", "b", "c", "d"}),
                         {"v1": "a₁", "v2": "b₁", "v4": "c₁", "v5": "d₁"})

    def test_in_and_equality_name_last_and_bound_names_carry_the_tilde(self):
        # v1 stands in in's first slot first, but member names v2 and in only v1, which nothing else names.
        expression = "(>[v1,v2](in[v1,v2])(member[v1_copy,v2]))"
        self.assertEqual(namer().name(expression, ["v1", "v2"], set()), {"v1": "x", "v2": "M"})
        self.assertEqual(namer().name(expression, ["v1"], {"x"}, bound=True), {"v1": "x" + T})
        self.assertEqual(namer().name(expression, ["v1"], {"x" + T}, bound=True), {"v1": "y" + T})
        self.assertEqual(namer().name(expression, ["v1"], {"x" + T, "y" + T}, bound=True), {"v1": "x" + T + "₁"})

    def test_a_variable_no_slot_names_gets_no_name(self):
        self.assertEqual(namer().name("(>[v1,v2](member[v1,v2])(odd[v1,v1]))", ["v1", "v2"], set()), {"v2": "M"})
        self.assertEqual(namer().name("(and2[v1])", ["v1"], set()), {})
        self.assertEqual(namer().name("(and0[v1,v2])", ["v1", "v2"], set()), {"v1": "a", "v2": "X"})
        with self.assertRaises(AssertionError):
            namer().name("(member[v1,N])", ["v1", "v1"], set())

    def test_project_letters(self):
        names = pn.Namer(CONFIG.data, {})
        self.assertEqual(names.theorem_names(THEOREM), {"v1": "a", "v2": "b", "v3": "c", "v4": "d"})
        self.assertEqual(names.theorem_names(f"(>[N,i0,s,+,*,i1]{ANCHOR}(>[v1](in[v1,N])(=[v1,v1])))"),
                         {"v1": "x"})
        self.assertEqual(names.letters("in3", 0), ("a", "b", "c", "d", "e"))
        self.assertFalse(set(names.constants) & {"a", "b", "c", "d", "e", "x", "f"})


THEOREM = (f"(>[N,i0,s,+,*,i1]{ANCHOR}(>[v1,v2](in[v1,N])(>[](in[v2,N])"
           "(>[v3](in3[v1,v2,v3,+])(>[v4](in3[v2,v1,v4,+])(=[v3,v4]))))))")
CITED = THEOREM.replace("v", "w")
NAMED = (f"(>[N,i0,s,+,*,i1]{ANCHOR}(>[a,b](in[a,N])(>[](in[b,N])"
         "(>[c](in3[a,b,c,+])(>[d](in3[b,a,d,+])(=[c,d]))))))")
INDUCTION = f"(>[N,i0,s,+,*,i1]{ANCHOR}(>[v1](in[v1,N])(>[v2](in3[v1,i0,v2,+])(=[v2,v1]))))"
BOUND = "(>[w1](in[w1,N])(in3[w1,v1,v5,+]))"


def book(theorem_method_column="-1", extra_chapter=None, extra_row=None):
    theorems = [[THEOREM, "single chapter proof", theorem_method_column], [INDUCTION, "induction", "v1"]]
    stacks = {
        "0_single_chapter_proof.txt": [
            [THEOREM, "main", "theorem"],
            ["(in[v1,N])", "main", "task formulation"],
            ["(in3[v1,v2,v3,+])", "main", "task formulation"],
            ["(in3[v3,v1,v5,+])", "main", "implication", CITED, "main", "(in3[v1,v2,v3,+])", "main"],
            [BOUND, "main_boundary_subproof_(in[v5,N])", "implication", BOUND, "main"],
            [THEOREM, "main", "zoom in", THEOREM, "main"],
            [],
        ],
        "2_check_zero.txt": [["(in3[i0,i0,v3,+])", "main", "task formulation"]],
    }
    if extra_row:
        stacks["0_single_chapter_proof.txt"].append(extra_row)
    if extra_chapter:
        stacks[extra_chapter] = [["(in[v1,N])", "main", "task formulation"]]
    raw = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(=[7,7])))"
    return theorems, stacks, {THEOREM, CITED, raw}


class NameBookTests(unittest.TestCase):
    def test_book_names(self):
        theorems, stacks, externals = book()
        names = pn.Namer(CONFIG.data, {})
        named_theorems, named_stacks, named_externals = ppg.name_book(names, theorems, stacks, externals)
        self.assertEqual(named_theorems[0], [NAMED, "single chapter proof", "-1"])
        self.assertEqual(named_theorems[1][2], "a")  # the induction variable
        cited = re.sub(r"(?<=[\[,])([abcd])(?=[\],])", lambda match: match.group(1) + T, NAMED)
        bound = f"(>[a{T}](in[a{T},N])(in3[a{T},a,e,+]))"
        self.assertEqual(named_stacks["0_single_chapter_proof.txt"], [
            [NAMED, "main", "theorem"],
            ["(in[a,N])", "main", "task formulation"],
            ["(in3[a,b,c,+])", "main", "task formulation"],
            # The new variable takes the first letter of its slot's list the theorem left free.
            ["(in3[c,a,e,+])", "main", "implication", cited, "main", "(in3[a,b,c,+])", "main"],
            [bound, "main_boundary_subproof_(in[e,N])", "implication", bound, "main"],
            [NAMED, "main", "zoom in", NAMED, "main"],
            [],
        ])
        # A citation without its tildes is the theorem list's entry.
        self.assertEqual(cited.replace(T, ""), NAMED)
        # The induction chapter keeps a and c of its theorem; its own variable takes the next free letter.
        self.assertEqual(named_stacks["2_check_zero.txt"], [["(in3[i0,i0,d,+])", "main", "task formulation"]])
        self.assertEqual(named_externals, sorted({NAMED, cited, "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(=[7,7])))"}))

    def test_left_processing_names_assert(self):
        names = pn.Namer(CONFIG.data, {})
        with self.assertRaises(AssertionError):
            ppg.name_book(names, *book(theorem_method_column="v7"))

    def test_a_variable_no_slot_names_stops_the_book(self):
        # NaturalNumbers' slots give no letters: a variable standing only there keeps its processing name.
        names = pn.Namer(CONFIG.data, {})
        with self.assertRaises(AssertionError) as stop:
            ppg.name_book(names, *book(extra_row=["(NaturalNumbers[N,i0,v9,+,*])", "main", "task formulation"]))
        self.assertIn("v9 in NaturalNumbers.s", str(stop.exception))

    def test_chapter_without_theorem_asserts(self):
        names = pn.Namer(CONFIG.data, {})
        with self.assertRaises(AssertionError):
            ppg.name_book(names, *book(extra_chapter="9_debug.txt"))

    def test_theorem_with_proof_and_bound_variables_asserts(self):
        names = pn.Namer(CONFIG.data, {})
        mixed = f"(>[N,i0,s,+,*,i1]{ANCHOR}(>[v1](in[v1,N])(=[w1,v1])))"
        with self.assertRaises(AssertionError):
            ppg.name_book(names, *book(extra_row=["(in[v1,N])", "main", "implication", mixed, "main"]))


class ChapterTheoremNamesTests(unittest.TestCase):
    def test_chapter_names_theorem_variables_as_the_theorem_list(self):
        # 7 is typed in no configured slot of the theorem, but a set in the chapter: the
        # chapter still names it as the theorem list does, its own variable 8 after it.
        raw_theorem = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](and0[7,1])(and1[7,2])))"
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw_proof_graph"
            raw.mkdir()
            (raw / "global_theorem_list.txt").write_text(f"{raw_theorem}\tsingle chapter proof\t-1\n", encoding="utf-8")
            (raw / "0_single_chapter_proof.txt").write_text(
                f"{raw_theorem}\tmain\ttheorem\n(in[8,7])\tmain\ttask formulation\n", encoding="utf-8")
            theorems, stacks, _, _, _ = ppg._prepare_processed_graph(
                CONFIG, raw, Path(directory) / "processed_proof_graph", None)
        self.assertEqual(theorems[0][0], f"(>[N,i0,s,+,*,i1]{ANCHOR}(>[v1](and0[v1,N])(and1[v1,i0])))")
        self.assertEqual(stacks["0_single_chapter_proof.txt"][1][0], "(in[v2,v1])")

    def test_chained_copy_variables_keep_base_when_double_copy_appears_first(self):
        # Regression: Priority 4 in _prepare_processed_graph must resolve shorter _copy
        # names before longer chained ones so `9_copy_copy` appearing earlier than `9_copy`
        # still derives `b_copy_copy` rather than `<temp>_copy`.
        raw_theorem = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(in[7,1])))"
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw_proof_graph"
            raw.mkdir()
            (raw / "global_theorem_list.txt").write_text(
                f"{raw_theorem}\tsingle chapter proof\t-1\n", encoding="utf-8")
            (raw / "0_single_chapter_proof.txt").write_text(
                f"{raw_theorem}\tmain\ttheorem\n"
                "(in[9,1])\tmain\ttask formulation\n"
                "(in[9_copy_copy,1])\tmain\tequality1\t(in[9,1])\tmain\t(=[9,9_copy_copy])\tmain\n"
                "(=[9,9_copy_copy])\tmain\tequality2\t(=[9,9_copy])\tmain\t(=[9_copy,9_copy_copy])\tmain\n"
                "(=[9,9_copy])\tmain\tvariable copy\n"
                "(=[9_copy,9_copy_copy])\tmain\tvariable copy\n",
                encoding="utf-8",
            )
            theorems, stacks, externals = ppg._prepare_processed_graph(
                CONFIG, raw, Path(directory) / "processed_proof_graph", None)[:3]
            names = pn.Namer(CONFIG.data, {})
            _, named_stacks, _ = ppg.name_book(names, theorems, stacks, externals)
        rows = named_stacks["0_single_chapter_proof.txt"]
        copy_rows = [r[0] for r in rows if r and len(r) >= 3 and r[2] == "variable copy"]
        # Both variable copies must share the same base variable letter: y = y_copy and y_copy = y_copy_copy.
        self.assertEqual(sorted(copy_rows), ["(=[y,y_copy])", "(=[y_copy,y_copy_copy])"])


if __name__ == "__main__":
    unittest.main()
