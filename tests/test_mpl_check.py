# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Unit tests of the MPL editor's Compile (`configurator.mpl_check`).

Each test builds a small folder in memory: definition texts as the editor
holds them and an interface document.  The shipped definitions are checked
too: every MPL the main run uses must compile.
"""

import unittest
from pathlib import Path

from configurator import model, mpl_check

ROOT = Path(__file__).resolve().parent.parent

SUCC_OF = "(succOf[N,s,x,y]) :=\n(&\n\t(in[x,N])\n\t(in2[x,y,s])\n)\n"
HAS_PRED = "(hasPred[N,s,y]) :=\n!(>[x]\n\t(in[x,N])\n\t!(in2[x,y,s])\n)\n"
TWO_STEPS = "(twoSteps[N,s,x,z]) :=\n!(>[y]\n\t(succOf[N,s,x,y])\n\t!(succOf[N,s,y,z])\n)\n"


SET, FUNCTION, NUMBER = "P(1)", "P(x(1)(1))", "(1)"
# The tests' slot names carry the types their bodies give them: N a set of numbers, s a function, the rest numbers.
TYPE_OF = {"N": SET, "s": FUNCTION}


def entry(name, args, outputs=()):
    """An interface entry with valid slot settings, the types its body gives and a notation naming it with its slots;
    `outputs` names the output slots."""
    return {"name": name, "args": [{"name": a, "type": TYPE_OF.get(a, NUMBER), "combinable": True,
                                    "role": "output" if a in outputs else "", "unique": False} for a in args],
            "notation": {"reads": rf"\mathrm{{{name}}}(" + ", ".join(f"{{{a}}}" for a in args) + ")"}}


def named(name, args, letters):
    """An interface entry (`entry`) whose slots carry names in proofs (slot -> letters, `a,b`)."""
    built = entry(name, args)
    for slot in built["args"]:
        if slot["name"] in letters:
            slot[model.PREFERRED_NAME] = letters[slot["name"]]
    return built


# The names in proofs the shipped folder gives the atomic MPLs' number slots: a variable a body binds in such a slot
# has letters, as Compile asks of every bound variable.
ATOMIC_LETTERS = {"in": {"1": "x,y,z,t,u"}, "=": {"1": "x,y,z,t,u", "2": "y,z,t,u,x"},
                  "in2": {"1": "x,y,z,t,u", "2": "y,z,t,u,x"}, "in3": {"1": "a,b,c,d,e", "2": "b,c,d,e,a", "3": "c,d,e,a,b"}}


def interfaces(*entries):
    atomic = [dict(i, args=[dict(a, **({model.PREFERRED_NAME: ATOMIC_LETTERS[i["name"]][a["name"]]}
                                       if a["name"] in ATOMIC_LETTERS[i["name"]] else {})) for a in i["args"]])
              for i in model.ATOMIC_INTERFACES]
    return {"format": model.INTERFACES_FORMAT, "interfaces": atomic + list(entries)}


# twoSteps binds y in succOf's slots x and y, which therefore carry letters.
BASE = [named("succOf", ["N", "s", "x", "y"], {"x": "x,y", "y": "y,x"}), entry("hasPred", ["N", "s", "y"]),
        entry("twoSteps", ["N", "s", "x", "z"])]


def check(texts, docs="base"):
    """Check a folder; by default its interfaces are the valid ones of the folder's MPLs."""
    if docs == "base":
        docs = interfaces(*(e for e in BASE if e["name"] in texts))
    return mpl_check.check_folder(texts, docs)


def messages(result, mpl=None):
    return [p["message"] for p in result["problems"] if mpl is None or p["mpl"] == mpl]


class ValidFolderTest(unittest.TestCase):
    def test_valid_folder_has_no_problems(self):
        result = check({"succOf": SUCC_OF, "hasPred": HAS_PRED, "twoSteps": TWO_STEPS})
        self.assertEqual(result["problems"], [])
        two_steps = dict(result["mpls"]["twoSteps"])
        common = two_steps.pop("common")
        self.assertEqual(two_steps, {"args": ["N", "s", "x", "z"], "uses": ["succOf"],
                                     "types": [SET, FUNCTION, NUMBER, NUMBER], "ok": True})
        self.assertTrue(common.startswith('<span class="rf-nb">twoSteps(<span class="bb-N">ℕ</span>, s, x, z)</span> :⟺ ∃ y: '))
        self.assertIn("succOf(", common)

    def test_whitespace_is_ignored_as_by_the_compiler(self):
        spaced = "( succOf [ N , s , x , y ] ) :=\n( &\n  ( in [ x , N ] )\n  ( in2 [ x, y, s ] ) )\n"
        self.assertEqual(check({"succOf": spaced}, interfaces(entry("succOf", ["N", "s", "x", "y"])))["problems"], [])

    def test_every_mpl_of_the_main_run_compiles(self):
        texts, docs, _conjectures = mpl_check.read_folder(ROOT / "files" / "definitions")
        self.assertIsNotNone(docs, "files/definitions has its interfaces.json")
        result = check(texts, docs)
        run = model.load_run("main")
        used = sorted({u["name"] for c in run["configs"] for u in c["mpls"]})
        self.assertEqual(mpl_check.failing_uses(result, used), [])


class InterfaceLineTest(unittest.TestCase):
    def test_missing_interface_line(self):
        result = check({"succOf": "(&\n\t(in[x,N])\n\t(in2[x,y,s])\n)\n"})
        self.assertIn("line 1 must be the interface line", messages(result, "succOf")[0])
        self.assertIsNone(result["mpls"]["succOf"]["args"])

    def test_name_must_equal_the_file_name(self):
        result = check({"succOf": SUCC_OF.replace("(succOf[", "(successor[")})
        problem = result["problems"][0]
        self.assertEqual((problem["line"], problem["column"]), (1, 2))
        self.assertIn("names successor, but the file is succOf.mpl", problem["message"])

    def test_repeated_parameter(self):
        result = check({"succOf": SUCC_OF.replace("[N,s,x,y]) :=", "[N,s,x,x]) :=")})
        self.assertIn("the parameter x appears twice", messages(result, "succOf")[0])

    def test_reserved_names(self):
        for name in ("in2", "existence3", "or12"):
            result = check({name: f"({name}[x,N]) :=\n(in[x,N])\n"}, interfaces())
            self.assertIn("is reserved", messages(result, name)[0], name)

    def test_names_differing_only_in_capitals(self):
        result = check({"succOf": SUCC_OF, "SuccOf": SUCC_OF.replace("(succOf[", "(SuccOf[")})
        self.assertTrue(any("differ only in capitals" in m for m in messages(result)))


class GrammarTest(unittest.TestCase):
    def test_unclosed_bracket_is_located(self):
        result = check({"succOf": "(succOf[N,s,x,y]) :=\n(&\n\t(in[x,N])\n\t(in2[x,y,s]\n)\n"})
        problem = result["problems"][0]
        self.assertEqual((problem["line"], problem["column"]), (2, 1))
        self.assertIn("never closed", problem["message"])

    def test_stray_closing_bracket(self):
        result = check({"succOf": SUCC_OF + ")\n"})
        self.assertIn("closes nothing", messages(result, "succOf")[0])
        self.assertEqual(result["problems"][0]["line"], 6)

    def test_conjunction_of_three(self):
        text = "(succOf[N,s,x,y]) :=\n(&\n\t(in[x,N])\n\t(in[y,N])\n\t(in2[x,y,s])\n)\n"
        result = check({"succOf": text})
        problem = result["problems"][0]
        self.assertEqual((problem["line"], problem["column"]), (5, 2))
        self.assertIn("exactly two expressions", problem["message"])

    def test_implication_with_two_premises(self):
        text = "(hasPred[N,s,y]) :=\n!(>[x]\n\t(in[x,N])\n\t(in[y,N])\n\t!(in2[x,y,s])\n)\n"
        self.assertIn("exactly one premise and one conclusion", messages(check({"hasPred": text}), "hasPred")[0])

    def test_bracketed_negation(self):
        text = "(hasPred[N,s,y]) :=\n(!(>[x]\n\t(in[x,N])\n\t!(in2[x,y,s])\n))\n"
        result = check({"hasPred": text})
        problem = result["problems"][0]
        self.assertEqual((problem["line"], problem["column"]), (2, 1))
        self.assertIn("negation is a prefix", problem["message"])

    def test_two_expressions_in_one_body(self):
        result = check({"succOf": "(succOf[N,s,x,y]) :=\n(in[x,N])\n(in2[x,y,s])\n"})
        self.assertIn("more than one expression", messages(result, "succOf")[0])

    def test_empty_body(self):
        result = check({"succOf": "(succOf[N,s,x,y]) :=\n"})
        self.assertIn("has no body", messages(result, "succOf")[0])


class NamesTest(unittest.TestCase):
    def test_unknown_mpl(self):
        result = check({"succOf": SUCC_OF.replace("(in2[x,y,s])", "(after[x,y,s])")})
        problem = result["problems"][0]
        self.assertEqual((problem["line"], problem["column"]), (4, 3))
        self.assertIn("unknown MPL after", problem["message"])

    def test_wrong_arity_points_at_the_used_interface(self):
        text = TWO_STEPS.replace("(succOf[N,s,x,y])", "(succOf[N,x,y])")
        result = check({"succOf": SUCC_OF, "twoSteps": text})
        problem = [p for p in result["problems"] if p["mpl"] == "twoSteps"][0]
        self.assertIn("succOf takes 4 arguments, found 3", problem["message"])
        self.assertEqual(problem["related"], {"mpl": "succOf", "line": 1, "column": 1})

    def test_self_use_and_cycles(self):
        self_use = "(loop[N,x]) :=\n(&\n\t(in[x,N])\n\t(loop[N,x])\n)\n"
        result = check({"loop": self_use}, interfaces(entry("loop", ["N", "x"])))
        self.assertTrue(any(m.startswith("uses itself: loop → loop") for m in messages(result, "loop")))
        first = "(ping[N,x]) :=\n(&\n\t(in[x,N])\n\t(pong[N,x])\n)\n"
        second = "(pong[N,x]) :=\n(&\n\t(in[x,N])\n\t(ping[N,x])\n)\n"
        result = check({"ping": first, "pong": second}, interfaces(entry("ping", ["N", "x"]), entry("pong", ["N", "x"])))
        cycle = [p for p in result["problems"] if p["mpl"] == "ping" and p["message"].startswith("uses itself")][0]
        self.assertEqual(cycle["message"], "uses itself: ping → pong → ping")
        self.assertEqual(cycle["related"], {"mpl": "pong", "line": 1, "column": 1})

    def test_using_a_broken_mpl_is_a_problem_pointing_at_it(self):
        broken = SUCC_OF.replace("(in2[x,y,s])", "(in2[x,y])")
        result = check({"succOf": broken, "twoSteps": TWO_STEPS})
        cascade = [p for p in result["problems"] if p["mpl"] == "twoSteps"][0]
        self.assertEqual(cascade["message"], "uses succOf, which does not compile")
        self.assertEqual(cascade["related"], {"mpl": "succOf", "line": 4, "column": 3})
        self.assertEqual(mpl_check.failing_uses(result, ["twoSteps"]), ["succOf", "twoSteps"])
        self.assertEqual(mpl_check.failing_uses(result, ["in", "hasPred"]), ["hasPred"])


class VariablesTest(unittest.TestCase):
    def test_unbound_variable(self):
        result = check({"succOf": SUCC_OF.replace("(in[x,N])", "(in[w,N])")})
        self.assertTrue(any("w is neither a parameter" in m for m in messages(result, "succOf")))

    def test_rebinding_a_parameter_or_an_enclosing_variable(self):
        result = check({"hasPred": HAS_PRED.replace(">[x]", ">[y]").replace("(in[x,N])", "(in[y,N])")})
        self.assertTrue(any("y is a parameter of the interface line" in m for m in messages(result, "hasPred")))
        nested = "(hasPred[N,s,y]) :=\n!(>[x]\n\t(in[x,N])\n\t!(>[x]\n\t\t(in[x,N])\n\t\t(in2[x,y,s])\n\t)\n)\n"
        self.assertTrue(any("already bound by an enclosing" in m for m in messages(check({"hasPred": nested}), "hasPred")))

    def test_bound_variable_missing_from_its_premise(self):
        text = "(hasPred[N,s,y]) :=\n!(>[x]\n\t(in[y,N])\n\t!(in2[x,y,s])\n)\n"
        self.assertTrue(any("its premise does not mention it" in m for m in messages(check({"hasPred": text}), "hasPred")))

    def test_existence_binds_one_witness(self):
        text = "(pair[N,s]) :=\n!(>[x,y]\n\t(in2[x,y,s])\n\t!(in[x,N])\n)\n"
        result = check({"pair": text}, interfaces(entry("pair", ["N", "s"])))
        self.assertTrue(any("binds one witness" in m for m in messages(result, "pair")))

    def test_existence_whose_second_part_does_not_hold_the_witness_compiles(self):
        # The shape of shifterPos: the second part is a named definition (here the conjunction succOf) without the
        # witness x. The batch compiler gives such an existence no existence implications; Compile accepts it.
        text = "(succOfPos[N,s,y,z]) :=\n!(>[x]\n\t(in2[x,y,s])\n\t!(succOf[N,s,y,z])\n)\n"
        result = check({"succOf": SUCC_OF, "succOfPos": text},
                       interfaces(entry("succOf", ["N", "s", "x", "y"]), entry("succOfPos", ["N", "s", "y", "z"])))
        self.assertEqual(result["problems"], [])

    def test_unused_parameter_is_located_on_line_one(self):
        result = check({"succOf": SUCC_OF.replace("[N,s,x,y]) :=", "[N,s,x,y,z]) :=")},
                       interfaces(entry("succOf", ["N", "s", "x", "y", "z"])))
        problem = result["problems"][0]
        self.assertEqual((problem["line"], problem["column"], problem["message"]),
                         (1, 17, "the parameter z is not used in the body"))

    def test_reserved_variable_prefix(self):
        text = HAS_PRED.replace("x", "u_1")
        self.assertTrue(any("the prover's own" in m for m in messages(check({"hasPred": text}), "hasPred")))


class InterfacesTest(unittest.TestCase):
    def test_no_interfaces_file(self):
        result = check({"succOf": SUCC_OF}, None)
        self.assertIn("no interfaces.json", messages(result)[0])
        self.assertEqual(check({}, None)["problems"], [])

    def test_missing_mismatched_and_orphaned_interfaces(self):
        docs = interfaces(entry("succOf", ["N", "s", "y", "x"]), entry("gone", ["x"]))
        result = check({"succOf": SUCC_OF, "hasPred": HAS_PRED}, docs)
        found = messages(result)
        self.assertIn("interfaces.json holds an interface for gone, but the folder has no gone.mpl", found)
        self.assertIn("hasPred has no interface in interfaces.json", found)
        self.assertIn("interfaces.json gives succOf the slots N, s, y, x, its interface line N, s, x, y", found)

    def test_slot_settings(self):
        bad = entry("succOf", ["N", "s", "x", "y"], outputs=("x", "y"))
        bad["args"][0]["type"] = "Q(1)"
        bad["symmetric"] = True
        found = messages(check({"succOf": SUCC_OF}, interfaces(bad)), "succOf")
        self.assertIn("slot N: unknown type 'Q(1)'", found)
        self.assertTrue(any("2 output slots" in m for m in found))
        self.assertIn("only a relation with two inputs and no output is symmetric or not", found)

    def test_induction_mark(self):
        # D-795: a slot may say "induction": false; absent allows induction; anything else is a problem.
        good = entry("succOf", ["N", "s", "x", "y"])
        good["args"][2][model.INDUCTION] = False
        self.assertEqual(messages(check({"succOf": SUCC_OF}, interfaces(good)), "succOf"), [])
        bad = entry("succOf", ["N", "s", "x", "y"])
        bad["args"][3][model.INDUCTION] = True
        self.assertIn("slot y: induction is false (never induct on it) or absent (induction allowed), found True",
                      messages(check({"succOf": SUCC_OF}, interfaces(bad)), "succOf"))


def with_atomic_letters(docs, name, letters):
    """The interface document with an atomic MPL's slots given names in proofs (slot -> letters)."""
    for i, item in enumerate(docs["interfaces"]):
        if item["name"] == name:
            docs["interfaces"][i] = dict(item, args=[dict(a, **({model.PREFERRED_NAME: letters[a["name"]]}
                                                                if a["name"] in letters else {})) for a in item["args"]])
    return docs


class PreferredNamesTest(unittest.TestCase):
    def test_letter_lists_on_any_slot_compile(self):
        # Inputs, outputs and slots without a role alike; the atomic MPLs' slots too.
        docs = with_atomic_letters(interfaces(named("succOf", ["N", "s", "x", "y"],
                                                    {"N": "M,L", "s": "f,g,h", "x": "m,n", "y": "n,m"})),
                                   "in3", {"1": "a,b,c,d,e", "2": "b,c,d,e,a", "3": "c,d,e,a,b"})
        self.assertEqual(check({"succOf": SUCC_OF}, docs)["problems"], [])

    def test_each_entry_is_one_latin_letter_none_twice(self):
        docs = interfaces(named("succOf", ["N", "s", "x", "y"], {"x": "m,mm", "y": "1", "s": ",", "N": "M,L,M"}))
        found = messages(check({"succOf": SUCC_OF}, docs), "succOf")
        self.assertIn("slot x: the names in proofs 'm,mm' are not Latin letters separated by commas", found)
        self.assertIn("slot y: the names in proofs '1' are not Latin letters separated by commas", found)
        self.assertIn("slot s: the names in proofs ',' are not Latin letters separated by commas", found)
        self.assertIn("slot N: a name in proofs stands twice in the list", found)

    def test_the_processing_letters_are_no_names_in_proofs(self):
        docs = with_atomic_letters(interfaces(named("succOf", ["N", "s", "x", "y"], {"x": "m,v", "y": "W"})),
                                   "in", {"1": "x,w"})
        found = messages(check({"succOf": SUCC_OF}, docs))
        self.assertIn("slot x: v may not name variables in proofs: v, V, w and W spell the processing's own names "
                      "(v1, w1)", found)
        self.assertIn("slot y: W may not name variables in proofs: v, V, w and W spell the processing's own names "
                      "(v1, w1)", found)
        self.assertIn("in: slot 1: w may not name variables in proofs: v, V, w and W spell the processing's own "
                      "names (v1, w1)", found)

    def test_an_anchor_slot_name_is_no_letter(self):
        anchor = entry("AnchorT", ["N", "s"])
        docs = interfaces(named("succOf", ["N", "s", "x", "y"], {"x": "m,s"}), anchor)
        self.assertIn("slot x: s names a slot of an anchor, a constant of the proofs; choose another letter",
                      messages(check({"succOf": SUCC_OF}, docs), "succOf"))

    def test_a_letter_names_one_type(self):
        # A number slot and a set slot both list X: a letter of two types.
        docs = with_atomic_letters(interfaces(named("succOf", ["N", "s", "x", "y"], {"x": "m,X", "N": "X,Y"})),
                                   "in2", {"1": "m"})
        docs = with_atomic_letters(docs, "in3", {"1": "m,n"})
        found = messages(check({"succOf": SUCC_OF}, docs))
        self.assertEqual([m for m in found if "names slots of different types" in m],
                         ["the name in proofs X names slots of different types (a number: succOf's slot x; a set of "
                          "numbers: succOf's slot N); a letter names one type"])
        # in2's, in3's and succOf's number slots all list m: one letter of one type, no problem.
        self.assertFalse(any("the name in proofs m" in m for m in found))

    def test_an_atomic_entry_differs_from_its_fixed_interface_only_by_its_letters(self):
        docs = with_atomic_letters(interfaces(), "in3", {"1": "a,b"})
        self.assertEqual(check({}, docs)["problems"], [])
        docs["interfaces"][3]["args"][0]["role"] = "output"
        self.assertIn("interfaces.json changes the fixed interface of the atomic MPL in3", messages(check({}, docs)))


class AtomicLettersModelTest(unittest.TestCase):
    def test_atomic_entry_keeps_only_the_stored_letters(self):
        stored = dict(model.ATOMIC_INTERFACES[3], args=[dict(a, role="", unique=True) for a in model.ATOMIC_INTERFACES[3]["args"]])
        stored["args"][2][model.PREFERRED_NAME] = "c"
        built = model.atomic_entry(stored)
        self.assertEqual(model.without_preferred_names(built), model.ATOMIC_INTERFACES[3])
        self.assertEqual([a.get(model.PREFERRED_NAME) for a in built["args"]], [None, None, "c", None])
        with self.assertRaises(AssertionError):
            model.atomic_entry(dict(stored, name="gcd"))
        # Letters follow their slot by name; a slot the stored entry lacks gets none.
        self.assertEqual(model.atomic_entry(dict(stored, args=stored["args"][2:]))["args"][2][model.PREFERRED_NAME], "c")
        self.assertEqual(model.atomic_entry(dict(stored, args=[])), model.ATOMIC_INTERFACES[3])

    def test_save_keeps_the_atomic_letters(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            docs = with_atomic_letters(interfaces(), "in2", {"1": "x", "2": "y"})
            docs["interfaces"][2]["args"][0]["combinable"] = False   # the rest of an atomic entry is fixed
            model.save_folder_interfaces(folder, docs)
            saved = model.folder_interfaces(folder)["interfaces"][2]
            self.assertEqual(model.without_preferred_names(saved), model.ATOMIC_INTERFACES[2])
            self.assertEqual([a.get(model.PREFERRED_NAME) for a in saved["args"]], ["x", "y", None])


class NotationTest(unittest.TestCase):
    def test_every_definition_reads_in_common_notation(self):
        # The proof books' layout: the head through the MPL's notation, :⟺, the body with its quantifiers and
        # each conjunct on a line of its own in brackets.
        result = check({"succOf": SUCC_OF, "hasPred": HAS_PRED})
        succ = result["mpls"]["succOf"]["common"]
        self.assertTrue(succ.startswith('<span class="rf-nb">succOf(<span class="bb-N">ℕ</span>, s, x, y)</span> :⟺ '))
        self.assertIn("rf-conjunction", succ)
        self.assertIn("s(x) = y", succ)
        has_pred = result["mpls"]["hasPred"]["common"]
        self.assertIn(":⟺ ∃ x ∈ ", has_pred)
        self.assertIn("s(x) = y", has_pred)

    def test_a_missing_notation_is_a_problem_for_the_mpl_and_its_users(self):
        bare = named("succOf", ["N", "s", "x", "y"], {"y": "y"})   # names twoSteps' bound y
        del bare["notation"]
        result = check({"succOf": SUCC_OF, "twoSteps": TWO_STEPS}, interfaces(bare, entry("twoSteps", ["N", "s", "x", "z"])))
        self.assertIn("succOf has no notation: write how it reads in common notation in the Notation box under its interface",
                      messages(result, "succOf"))
        self.assertIn("uses succOf, which does not compile", messages(result, "twoSteps"))
        self.assertIsNone(result["mpls"]["twoSteps"]["common"])
        self.assertEqual(mpl_check.failing_uses(result, ["twoSteps"]), ["succOf", "twoSteps"])

    def test_a_broken_template_is_a_problem(self):
        broken = entry("succOf", ["N", "s", "x", "y"])
        broken["notation"] = {"reads": r"{s}({x}) = {z}"}
        found = messages(check({"succOf": SUCC_OF}, interfaces(broken)), "succOf")
        self.assertEqual(found, ["notation: reads: {z} is not a slot of the MPL (N, s, x, y); write \\{ and \\} for braces "
                                 "(character 12)"])

    def test_a_value_its_notation_has_no_case_for_is_a_problem_of_the_user(self):
        order = "(order[N,+,n,m]) :=\n!(>[p]\n\t(in[p,N])\n\t!(in3[n,p,m,+])\n)\n"
        use = "(below[N,*,n,m]) :=\n(order[N,*,n,m])\n"
        docs = interfaces(dict(entry("order", ["N", "+", "n", "m"]), notation={"by": "+", "cases": {"+": {"reads": r"{n} \le {m}"}}}),
                          entry("below", ["N", "*", "n", "m"]))
        for entry_ in docs["interfaces"][-2:]:
            entry_["args"][1]["type"] = "P(x(1)(x(1)(1)))"
        result = check({"order": order, "below": use}, docs)
        problem = [p for p in result["problems"] if p["mpl"] == "below"][0]
        self.assertEqual(problem["message"], "order reads by its slot +, and its notation has no case for *: add one, or an "
                                             "otherwise reading")
        self.assertEqual(problem["related"], {"mpl": "order", "line": 1, "column": 1})
        self.assertTrue(result["mpls"]["order"]["common"].startswith('<span class="rf-nb">n ≤ m</span> :⟺ ∃ p ∈ '))
        self.assertIn("n + p = m", result["mpls"]["order"]["common"])


class SlotTypesTest(unittest.TestCase):
    def test_types_follow_the_body_through_the_folder(self):
        result = check({"succOf": SUCC_OF, "hasPred": HAS_PRED, "twoSteps": TWO_STEPS})
        self.assertEqual(result["mpls"]["succOf"]["types"], [SET, FUNCTION, NUMBER, NUMBER])   # in and in2 fix them
        self.assertEqual(result["mpls"]["hasPred"]["types"], [SET, FUNCTION, NUMBER])
        self.assertEqual(result["mpls"]["twoSteps"]["types"], [SET, FUNCTION, NUMBER, NUMBER])  # passed on by succOf

    def test_a_parameter_used_with_two_types(self):
        text = "(mixed[N,x]) :=\n(&\n\t(in[x,N])\n\t(in[N,x])\n)\n"
        result = check({"mixed": text}, interfaces(entry("mixed", ["N", "x"])))
        conflict = [p for p in result["problems"] if p["message"].startswith("N is")][0]
        self.assertEqual(conflict["message"], "N is a number here (slot 1 of in) but a set of numbers on line 3 (slot 2 of in): "
                                              "a parameter has one type")
        self.assertEqual((conflict["line"], conflict["column"]), (4, 6))
        self.assertEqual(conflict["related"], {"mpl": "mixed", "line": 3, "column": 8})
        self.assertEqual(result["mpls"]["mixed"]["types"], [None, None])
        self.assertFalse(result["mpls"]["mixed"]["ok"])

    def test_a_type_through_a_broken_use_stays_unknown(self):
        broken = SUCC_OF.replace("(in2[x,y,s])", "(in2[x,y])")
        result = check({"succOf": broken, "twoSteps": TWO_STEPS})
        self.assertEqual(result["mpls"]["succOf"]["types"], [SET, None, NUMBER, None])
        self.assertEqual(result["mpls"]["twoSteps"]["types"], [SET, None, NUMBER, None])

    def test_a_stored_type_that_differs_is_a_problem_and_save_takes_the_computed_one(self):
        stale = entry("succOf", ["N", "s", "x", "y"])
        stale["args"][0]["type"] = NUMBER
        docs = interfaces(stale)
        result = check({"succOf": SUCC_OF}, docs)
        problem = result["problems"][0]
        self.assertEqual((problem["line"], problem["column"], problem["message"]),
                         (1, 9, "slot N: interfaces.json makes it a number, its uses a set of numbers; Compile saves the "
                                "computed type"))
        typed = mpl_check.with_computed_types(docs, result)
        self.assertEqual(typed, interfaces(entry("succOf", ["N", "s", "x", "y"])))
        self.assertEqual(docs["interfaces"][-1]["args"][0]["type"], NUMBER)   # the document itself is left as it is
        self.assertEqual(check({"succOf": SUCC_OF}, typed)["problems"], [])


class LayOutTest(unittest.TestCase):
    """The MPL editor's Lay out: a file laid out as the MPL files are (`mpl_check.lay_out`)."""

    def test_a_definition_file_comes_back_in_its_own_layout(self):
        # prime.mpl is written in the MPL files' layout: lay out its whitespace-free body and get the file back.
        text = (model.DEFINITIONS_DIR / "prime.mpl").read_text(encoding="utf-8").replace("\r\n", "\n")
        header, body = text.split("\n", 1)
        compact = header + "\n" + "".join(body.split())
        self.assertEqual(mpl_check.lay_out(compact, False), text)
        self.assertEqual(mpl_check.lay_out(text, False), text)

    def test_conjectures_are_laid_out_one_after_the_other(self):
        text = ("(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[a,b](in2[a,b,s])(&(in[a,N])(in[b,N]))))"
                "  (>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(>[a](in[a,N])(>[]!(>[p](in[p,N])!(in2[p,a,s]))!(=[a,i0]))))")
        self.assertEqual(mpl_check.lay_out(text, True),
                         "(>[N,i0,s,+,*,i1]\n\t(AnchorPeano[N,i0,s,+,*,i1])\n\t(>[a,b]\n\t\t(in2[a,b,s])\n\t\t(&\n"
                         "\t\t\t(in[a,N])\n\t\t\t(in[b,N])\n\t\t)\n\t)\n)\n\n"
                         "(>[N,i0,s,+,*,i1]\n\t(AnchorPeano[N,i0,s,+,*,i1])\n\t(>[a]\n\t\t(in[a,N])\n\t\t(>[]\n"
                         "\t\t\t!(>[p]\n\t\t\t\t(in[p,N])\n\t\t\t\t!(in2[p,a,s])\n\t\t\t)\n\t\t\t!(=[a,i0])\n\t\t)\n\t)\n)\n")

    def test_layout_lines_keep_negations_on_their_opener(self):
        tree, _end = mpl_check._Parser("!!(&!(P[x])(Q[x]))").expression(0)
        self.assertEqual(mpl_check.layout_lines(tree), [(0, "!!(&"), (1, "!(P[x])"), (1, "(Q[x])"), (0, ")")])

    def test_each_expression_is_parsed_or_its_problem_placed(self):
        body, where = mpl_check._canonical_file("(P[x])\n(&(P[x])(Q[x]))")
        self.assertEqual([mpl_check.layout_lines(tree) for tree in mpl_check._parsed_for_layout(body, where)],
                         [[(0, "(P[x])")], [(0, "(&"), (1, "(P[x])"), (1, "(Q[x])"), (0, ")")]])
        for text, reason in (("(P[x])\n(&(P[x])", "brackets match: line 2,"),
                             ("(P[x])\n(>[a](in[a,N]))", "parses: line 2,")):
            body, where = mpl_check._canonical_file(text)
            with self.assertRaises(AssertionError) as raised:
                mpl_check._parsed_for_layout(body, where)
            self.assertIn(reason, str(raised.exception), text)

    def test_a_text_that_does_not_parse_is_not_laid_out(self):
        for text, conjectures, reason in (("(>[a](in[a,N])", True, "brackets match"),
                                          ("(>[a](in[a,N]))", True, "parses: line 1, column"),
                                          ("", True, "no conjecture"),
                                          ("(p[a]) :=\n(q[a])(r[a])", False, "more than one expression"),
                                          ("(p[a]) :=\n", False, "no body")):
            with self.assertRaises(AssertionError) as raised:
                mpl_check.lay_out(text, conjectures)
            self.assertIn(reason, str(raised.exception), text)


class NamesInProofsOfConjecturesTest(unittest.TestCase):
    """Compile names a conjecture variable that no slot gives a name in proofs."""

    CONJECTURE = "(>[N,s](AnchorT[N,s])(>[x,y](succOf[N,s,x,y])(hasPred[N,s,y])))"

    def folder(self, letters):
        """A folder whose anchor is AnchorT; `letters` gives slots their names in proofs as {(MPL, slot): letters}."""
        anchor = "(AnchorT[N,s]) :=\n(>[x,y]\n\t(in2[x,y,s])\n\t(in[y,N])\n)\n"
        entries = [entry("AnchorT", ["N", "s"]), entry("succOf", ["N", "s", "x", "y"]), entry("hasPred", ["N", "s", "y"])]
        for item in entries:
            for slot in item["args"]:
                if (item["name"], slot["name"]) in letters:
                    slot[model.PREFERRED_NAME] = letters[(item["name"], slot["name"])]
        return mpl_check.check_folder({"AnchorT": anchor, "succOf": SUCC_OF, "hasPred": HAS_PRED}, interfaces(*entries),
                                      {"t": self.CONJECTURE})

    def test_a_variable_without_a_lettered_slot_is_a_problem(self):
        result = self.folder({("succOf", "x"): "x"})
        found = [p for p in result["problems"] if p["mpl"] == "t.conjectures"]
        self.assertEqual([p["message"] for p in found],
                         ["y stands only in slots without names in proofs (succOf's slot y, hasPred's slot y): give one "
                          "of them letters, the proof books name a variable by the letters of its slots"])
        self.assertEqual((found[0]["line"], found[0]["column"]), (1, self.CONJECTURE.index("s,x,y])") + 5))
        self.assertEqual(found[0]["related"], {"mpl": "succOf", "line": 1, "column": 1})
        self.assertFalse(result["conjectures"]["t"]["ok"])
        self.assertIsNone(result["conjectures"]["t"]["rows"][0]["numbered"])

    def test_one_lettered_slot_names_the_variable(self):
        result = self.folder({("succOf", "x"): "x", ("hasPred", "y"): "y"})
        self.assertEqual([p for p in result["problems"] if p["mpl"] == "t.conjectures"], [])
        self.assertTrue(result["conjectures"]["t"]["ok"])

    def test_the_anchor_s_constants_need_no_letters(self):
        tree, _end = mpl_check._Parser(self.CONJECTURE).expression(0)
        lettered = {"succOf": [{"name": "N"}, {"name": "s"}, {"name": "x", model.PREFERRED_NAME: "x"}, {"name": "y"}],
                    "hasPred": [{"name": "N"}, {"name": "s"}, {"name": "y", model.PREFERRED_NAME: "y"}]}
        self.assertEqual(mpl_check._unnamed_variables(tree.conclusion, lettered), [])
        self.assertEqual(mpl_check._unnamed_variables(tree.conclusion, {}),
                         [("x", self.CONJECTURE.index("s,x,y])") + 2, [("succOf", "3")]),
                          ("y", self.CONJECTURE.index("s,x,y])") + 4, [("succOf", "4"), ("hasPred", "3")])])

    def test_every_conjecture_of_the_main_folder_has_named_variables(self):
        texts, docs, conjectures = mpl_check.read_folder(ROOT / "files" / "definitions")
        result = mpl_check.check_folder(texts, docs, conjectures)
        self.assertEqual([p["message"] for p in result["problems"] if "without names in proofs" in p["message"]], [])


class NamesInProofsOfDefinitionsTest(unittest.TestCase):
    """Compile names a variable a definition binds that no slot gives a name in proofs (Rule 42: valEq bound x in
    placeVal's slot v alone, which had no letters; Compile passed, and the run stopped after the prover, in the proof
    processing's name_book)."""

    MESSAGE = ("y stands only in slots without names in proofs (succOf's slot y, succOf's slot x): give one of them "
               "letters, the proof books name a variable by the letters of its slots")

    def folder(self, letters, texts=None):
        """succOf with `letters` on its slots (slot -> letters), the definitions `texts` (twoSteps by default)."""
        texts = texts or {"twoSteps": TWO_STEPS}
        return check(dict(texts, succOf=SUCC_OF),
                     interfaces(named("succOf", ["N", "s", "x", "y"], letters), *(entry(name, args) for name, args in
                                (("twoSteps", ["N", "s", "x", "z"]), ("sides", ["N", "s", "x"])) if name in texts)))

    def test_a_bound_variable_without_a_lettered_slot_is_a_problem(self):
        result = self.folder({})
        found = [p for p in result["problems"] if p["mpl"] == "twoSteps"]
        self.assertEqual([p["message"] for p in found], [self.MESSAGE])
        self.assertEqual((found[0]["line"], found[0]["column"]), (3, 16))   # y's first slot: (succOf[N,s,x,y])
        self.assertEqual(found[0]["related"], {"mpl": "succOf", "line": 1, "column": 1})
        self.assertFalse(result["mpls"]["twoSteps"]["ok"])
        self.assertEqual(mpl_check.failing_uses(result, ["twoSteps"]), ["twoSteps"])

    def test_one_lettered_slot_names_it_and_the_parameters_need_none(self):
        # y stands in succOf's lettered slot x too; the parameter z stands only in succOf's slot y, without letters.
        result = self.folder({"x": "x"})
        self.assertEqual(messages(result, "twoSteps"), [])
        self.assertTrue(result["mpls"]["twoSteps"]["ok"])

    def test_each_binding_is_a_variable_of_its_own(self):
        # Two existences side by side bind y: the first in succOf's lettered slot x, the second only in its slot y.
        sides = ("(sides[N,s,x]) :=\n(&\n\t!(>[y]\n\t\t(succOf[N,s,y,x])\n\t\t!(succOf[N,s,y,y])\n\t)\n"
                 "\t!(>[y]\n\t\t(succOf[N,s,x,y])\n\t\t!(succOf[N,s,x,y])\n\t)\n)\n")
        found = [p for p in self.folder({"x": "x"}, {"sides": sides})["problems"] if p["mpl"] == "sides"]
        self.assertEqual([(p["line"], p["column"], p["message"]) for p in found],
                         [(8, 17, "y stands only in slots without names in proofs (succOf's slot y): give one of them "
                                  "letters, the proof books name a variable by the letters of its slots")])

    def test_naming_problems_of_a_body(self):
        tree, where, _expression = mpl_check._body("twoSteps", TWO_STEPS, [])
        bare = {"succOf": entry("succOf", ["N", "s", "x", "y"])["args"]}
        self.assertEqual(mpl_check._naming_problems("twoSteps", tree, where, bare),
                         [{"mpl": "twoSteps", "line": 3, "column": 16, "message": self.MESSAGE,
                           "related": {"mpl": "succOf", "line": 1, "column": 1}}])
        lettered = {"succOf": named("succOf", ["N", "s", "x", "y"], {"y": "y"})["args"]}
        self.assertEqual(mpl_check._naming_problems("twoSteps", tree, where, lettered), [])


if __name__ == "__main__":
    unittest.main()
