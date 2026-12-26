# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Unit tests of the supplied conjectures of an MPL folder.

A file `<name>.conjectures` of an MPL folder holds conjectures a batch is
given, written with named variables.  The MPL editor's Compile checks them
and reads each in common notation (`configurator.mpl_check`,
`configurator.notation`); the run's compile numbers them into
`Conjectures<Tag>.txt` beside the batch config (`configurator.compiler`);
the editor's server reads and writes the files (`configurator.server`).
"""

import html
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_modes
from configurator import compiler, model, mpl_check, notation, server

ROOT = Path(__file__).resolve().parent.parent
PEANO = "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])"
# Successor cancellation, laid out as an MPL file: each implication opens a line, its premise and conclusion
# follow one tab further in, and its ) closes it on a line of its own.
CANCELLATION = ("(>[N,i0,s,+,*,i1]\n\t(AnchorPeano[N,i0,s,+,*,i1])\n\t(>[a,b]\n\t\t(in2[a,b,s])\n\t\t(>[c,d]\n"
                "\t\t\t(in2[c,d,s])\n\t\t\t(>[e]\n\t\t\t\t(in3[e,b,d,+])\n\t\t\t\t(in3[e,a,c,+])\n\t\t\t)\n\t\t)\n\t)\n)\n")
CANCELLATION_NUMBERED = ("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[9,10](in2[9,10,3])"
                         "(>[11](in3[11,8,10,4])(in3[11,7,9,4])))))")
ZERO_LEAST = PEANO + "(>[n](in[n,N])(preorder[N,+,i0,n])))"
ZERO_LEAST_M = PEANO + "(>[m](in[m,N])(preorder[N,+,i0,m])))"   # the same conjecture, another name
FTA = "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])"
# Supplied FTA rows in which a negated implication that binds no variable arises: each compiles, the negation as the
# conjunction of its premise and its negated conclusion (D-688).
NEGATED_IMPLICATIONS = [
    # an existence whose rest is an implication without a binder (rung 1.8's row)
    FTA + "(>[a](in[a,N])!(>[g](in[g,N])(>[](preorder[N,+,g,a])!(=[g,a])))))",
    # a disjunct that is a universal whose rest is an implication without a binder (the FTA2 I2 draft)
    FTA + "(>[n](in[n,N])!(>[p](in[p,N])!(&(preorder[N,+,i1,p])(>[d](in[d,N])(>[](preorder[N,+,i1,d])"
          "(preorder[N,+,p,d])))))))",
    # a disjunct that is an implication without a binder
    FTA + "(>[a](in[a,N])!(&(>[](preorder[N,+,i1,a])(=[a,i1]))!(=[a,i0]))))",
    # a written negated implication without a binder
    FTA + "(>[a](in[a,N])!(>[](preorder[N,+,i1,a])!(=[a,i1]))))",
    # an existence whose rest is a disjunction with an implication without a binder as a disjunct
    FTA + "(>[a](in[a,N])!(>[g](in[g,N])!(&(preorder[N,+,g,a])(>[](preorder[N,+,i1,g])(=[g,a]))))))",
    # an existence whose rest is an implication without a binder, as a premise
    FTA + "(>[a](in[a,N])(>[]!(>[g](in[g,N])(>[](preorder[N,+,g,a])!(=[g,a])))(=[a,a]))))",
]
# Rows whose implications without a binder are never negated.
COMPILED_BEFORE = [
    FTA + "(>[a](in[a,N])!(>[g](in[g,N])!(>[](preorder[N,+,g,a])(=[g,a])))))",
    FTA + "(>[a](in[a,N])!(>[g](in[g,N])(>[h](in[h,N])!(in3[g,h,a,+])))))",
    FTA + "(>[a](in[a,N])!(&(>[g](in[g,N])!(in3[g,g,a,+]))!(=[a,i0]))))",
    FTA + "(>[a](in[a,N])(>[]!(>[b](in[b,N])!(in2[b,a,s]))!(=[a,i0]))))",
    FTA + "(>[a](in[a,N])(&(in[a,N])(>[](preorder[N,+,i1,a])(=[a,a])))))",
    FTA + "(>[a](in[a,N])!(&!(&(in[a,N])(>[](preorder[N,+,i1,a])(=[a,a])))!(=[a,i0]))))",
]
# An existence that binds two witnesses in one binder: the native compiler binds one witness per existence (MPL
# cookbook, section 5) and still stops on it; Compile reports it at its place.
TWO_WITNESSES = FTA + "(>[a](in[a,N])!(>[g](in[g,N])(>[h,k](in2[h,k,s])(=[g,h])))))"
TWO_WITNESSES_PEANO = ("(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])!(>[8](in[8,1])(>[9,10](in2[9,10,3])"
                       "(=[8,9])))))")


def parsed(text):
    tree, end = mpl_check._Parser(text).expression(0)
    assert end == len(text)
    return tree


def project_check(conjectures):
    """Check files/definitions as saved, with the given conjectures files."""
    texts, interfaces, _saved = mpl_check.read_folder(ROOT / "files" / "definitions")
    return mpl_check.check_folder(texts, interfaces, conjectures)


def problems_of(result, name):
    return [(p["line"], p["column"], p["message"]) for p in result["problems"] if p["mpl"] == name + ".conjectures"]


def plain(fragment):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


class NamesAndNumbersTest(unittest.TestCase):
    def test_canonical_file_drops_whitespace_and_keeps_places(self):
        text, where = mpl_check._canonical_file("(a [x])\n\t(b)\n")
        self.assertEqual(text, "(a[x])(b)")
        self.assertEqual(where, [(1, 1), (1, 2), (1, 4), (1, 5), (1, 6), (1, 7), (2, 2), (2, 3), (2, 4)])
        self.assertEqual(mpl_check._canonical_file(" \n\t\n"), ("", []))

    def test_numbered_follows_the_binding_order(self):
        self.assertEqual(mpl_check.numbered(parsed(re.sub(r"\s", "", CANCELLATION))), CANCELLATION_NUMBERED)
        # Each binding takes its own number, sibling scopes included, in the order of the text.
        self.assertEqual(mpl_check.numbered(parsed("(>[N](AnchorX[N])(&!(>[x](in[x,N])!(=[x,x]))!(>[x](in[x,N])!(=[x,x]))))")),
                         "(>[1](AnchorX[1])(&!(>[2](in[2,1])!(=[2,2]))!(>[3](in[3,1])!(=[3,3]))))")

    def test_numbered_asserts_on_a_free_variable(self):
        with self.assertRaises(AssertionError):
            mpl_check.numbered(parsed("(>[x](in[x,N])(=[x,x]))"))

    def test_conjectures_file_names(self):
        for name in ("peano", "fta2", "_draft"):
            self.assertTrue(mpl_check.valid_conjectures_name(name), name)
        for name in ("", "2x", "a.b", "a b"):
            self.assertFalse(mpl_check.valid_conjectures_name(name), name)


class CheckTest(unittest.TestCase):
    def test_a_named_conjecture_is_numbered_and_read(self):
        result = project_check({"succ": CANCELLATION})
        self.assertEqual(problems_of(result, "succ"), [])
        info = result["conjectures"]["succ"]
        self.assertEqual((info["ok"], info["uses"]), (True, ["AnchorPeano"]))
        row = info["rows"][0]
        self.assertEqual((row["line"], row["column"], row["anchor"], row["numbered"]), (1, 1, "AnchorPeano", CANCELLATION_NUMBERED))
        self.assertEqual((row["end_line"], row["end_column"]), (13, 1))   # the ) of the anchor's implication
        self.assertEqual(plain(row["common"]), "e + s(a) = s(c) ⇒ e + a = c")

    def test_rows_follow_one_another_freely(self):
        result = project_check({"two": CANCELLATION + "\n" + ZERO_LEAST + "  " + ZERO_LEAST_M})
        rows, third = result["conjectures"]["two"]["rows"], len(ZERO_LEAST) + 3
        self.assertEqual([(r["line"], r["column"]) for r in rows], [(1, 1), (15, 1), (15, third)])
        self.assertEqual(problems_of(result, "two"), [(15, third, "repeats the conjecture of line 15")])
        self.assertEqual(plain(rows[1]["common"]), "n ∈ ℕ ⇒ 0 ≤ n")

    def test_any_form_past_the_anchor_compiles(self):
        # Forms the conjecture generator never produces: an AND conclusion, an OR conclusion, an existence as a
        # premise and as the conclusion, a conjunction as a premise.
        forms = [(PEANO + "(>[a,b](in2[a,b,s])(&(in[a,N])(in[b,N]))))", "s(a) = b ⇒ ( a ∈ ℕ ∧ b ∈ ℕ )"),
                 (PEANO + "(>[a](in[a,N])!(&!(=[a,i0])!(preorder[N,+,i1,a]))))", "a ∈ ℕ ⇒ ( a = 0 ∨ 1 ≤ a )"),
                 (PEANO + "(>[a](in[a,N])(>[]!(>[b](in[b,N])!(in2[b,a,s]))!(=[a,i0]))))",
                  "( a ∈ ℕ (∃ b ∈ ℕ : s(b) = a ) ) ⇒ a ≠ 0"),
                 (PEANO + "(>[a](in[a,N])!(>[b](in[b,N])!(in2[a,b,s]))))", "a ∈ ℕ ⇒ ∃ b ∈ ℕ : s(a) = b"),
                 (PEANO + "(>[a,b](&(in[a,N])(in2[a,b,s]))(in[b,N])))", "( a ∈ ℕ s(a) = b ) ⇒ b ∈ ℕ")]
        result = project_check({"forms": "\n".join(text for text, _reading in forms)})
        self.assertEqual(problems_of(result, "forms"), [])
        rows = result["conjectures"]["forms"]["rows"]
        self.assertEqual([plain(r["common"]) for r in rows], [reading for _text, reading in forms])
        self.assertEqual(rows[0]["numbered"],
                         "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(&(in[7,1])(in[8,1]))))")

    def test_each_problem_at_its_place(self):
        text = (PEANO + "\n\t(>[a](in[a,N])\n\t\t(&(=[a,b])(=[a,a]))))\n"   # b free
                "(>[a](in[a,N])(=[a,a]))\n"                                 # no anchor
                "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1])(nothing[a]))\n")   # unknown MPL, a free
        found = problems_of(project_check({"bad": text}), "bad")
        self.assertEqual([p for p in found if "conjunction" in p[2]], [])   # an AND conclusion is no problem
        self.assertIn((3, 10, "b is not bound by an enclosing (>[...]): a conjecture binds every variable, the anchor's "
                              "included"), found)
        self.assertIn((4, 1, "a conjecture starts with its batch's anchor over the variables it binds first, such as "
                             "(>[N,i0,s,+,*,i1](AnchorPeano[N,i0,s,+,*,i1]) …)"), found)
        self.assertIn((5, 47, "unknown MPL nothing: a conjecture may use only the atomic MPLs (in, =, in2, in3) and the "
                              "MPLs of its folder"), found)

    def test_a_file_that_cannot_be_read_row_by_row(self):
        self.assertEqual(problems_of(project_check({"open": PEANO}), "open"), [(1, 1, "this ( is never closed")])
        empty = problems_of(project_check({"empty": "\n"}), "empty")
        self.assertEqual(len(empty), 1)
        self.assertTrue(empty[0][2].startswith("the file holds no conjecture yet"))
        self.assertTrue(problems_of(project_check({"2bad": ZERO_LEAST}), "2bad")[0][2].startswith("2bad.conjectures: the name"))

    def test_a_conjecture_that_does_not_parse_leaves_the_others_read(self):
        broken = PEANO + "(&(in[a,N])))"   # a conjunction of one part
        result = project_check({"mid": ZERO_LEAST + "\n" + broken + "\n" + CANCELLATION})
        rows = result["conjectures"]["mid"]["rows"]
        self.assertEqual([(r["line"], plain(r["common"])) for r in rows],
                         [(1, "n ∈ ℕ ⇒ 0 ≤ n"), (3, "e + s(a) = s(c) ⇒ e + a = c")])
        self.assertEqual([p[0] for p in problems_of(result, "mid")], [2])
        stray = project_check({"stray": ZERO_LEAST + "x" + CANCELLATION})
        self.assertEqual(len(stray["conjectures"]["stray"]["rows"]), 2)
        self.assertEqual(problems_of(stray, "stray"),
                         [(1, len(ZERO_LEAST) + 1, "expected an expression, which starts with ( or !, but found 'x'")])

    def test_resume_after_a_conjecture_that_does_not_parse(self):
        self.assertEqual(mpl_check._resume("(a[x])(b[y])", 0), 6)        # past the bracket that closes the conjecture
        self.assertEqual(mpl_check._resume("!(a[x])(b[y])", 0), 7)       # a negation's ! included
        self.assertEqual(mpl_check._resume("x(b[y])", 0), 1)             # stray text: up to the next conjecture
        self.assertEqual(mpl_check._resume("(a[x])x", 6), 7)             # stray text at the end
        with self.assertRaises(AssertionError):
            mpl_check._resume("(a[x]", 0)

    def test_an_anchor_slot_named_otherwise_is_not_read(self):
        result = project_check({"plus": ZERO_LEAST.replace("+", "plus")})
        self.assertEqual(problems_of(result, "plus"), [(1, 1, "preorder reads by its slot +, and its notation has no case for "
                                                              "plus: name the anchor's slots as the anchor does, or add a case")])
        self.assertEqual(result["conjectures"]["plus"]["rows"][0]["common"], None)
        self.assertFalse(result["conjectures"]["plus"]["ok"])

    def test_a_used_mpl_that_does_not_compile(self):
        texts, interfaces, _saved = mpl_check.read_folder(ROOT / "files" / "definitions")
        texts = dict(texts, preorder=texts["preorder"].replace("(in3[", "(in3[x,", 1))
        result = mpl_check.check_folder(texts, interfaces, {"z": ZERO_LEAST})
        self.assertIn((1, 1, "uses preorder, which does not compile"), problems_of(result, "z"))

    def test_conjecture_readings_report_the_atoms_they_cannot_read(self):
        texts, interfaces, _saved = mpl_check.read_folder(ROOT / "files" / "definitions")
        entries = {e["name"]: e for e in interfaces["interfaces"]}
        notations = dict(notation.ATOMIC_NOTATIONS, preorder=entries["preorder"]["notation"])
        slots = {i["name"]: [a["name"] for a in i["args"]] for i in model.ATOMIC_INTERFACES}
        slots["preorder"] = [a["name"] for a in entries["preorder"]["args"]]
        notations["AnchorPeano"], slots["AnchorPeano"] = entries["AnchorPeano"]["notation"], [a["name"] for a in entries["AnchorPeano"]["args"]]
        (read, none), (unread, missing) = notation.conjecture_readings(
            [ZERO_LEAST, ZERO_LEAST.replace("+", "plus")], notations, slots)
        self.assertEqual((plain(read), none), ("n ∈ ℕ ⇒ 0 ≤ n", []))
        self.assertEqual((unread, missing), (None, [("preorder", "+", "plus")]))

    def test_the_folder_is_read_with_its_conjectures_files(self):
        texts, _interfaces, conjectures = mpl_check.read_folder(ROOT / "files" / "definitions")
        self.assertIn("preorder", texts)
        self.assertTrue(all(mpl_check.valid_conjectures_name(name) for name in conjectures))


class RunCompileTest(unittest.TestCase):
    def setUp(self):
        self.supplied = project_check({"succ": CANCELLATION, "zero": ZERO_LEAST})["conjectures"]

    def test_supplied_file_names_the_compiled_file(self):
        self.assertEqual(compiler.supplied_file("Peano", "AnchorPeano", "succ", self.supplied, "files/runs/demo"),
                         "files/runs/demo/ConjecturesPeano.txt")

    def test_supplied_file_refuses_what_the_batch_cannot_prove(self):
        bad = project_check({"plus": ZERO_LEAST.replace("+", "plus")})["conjectures"]
        for anchor, name, supplied, message in (
                ("AnchorPeano", "missing", self.supplied, "not a conjectures file of the run's MPL folder"),
                ("AnchorPeano", "plus", bad, "plus.conjectures does not compile"),
                ("AnchorGauss", "succ", self.supplied, "stated under AnchorPeano, the batch's anchor is AnchorGauss"),
                ("AnchorPeano", "succ", None, "need the MPL folder's check")):
            with self.subTest(name=name, anchor=anchor), self.assertRaisesRegex(AssertionError, message):
                compiler.supplied_file("Peano", anchor, name, supplied, "files/runs/demo")


from tests.batch_uses import with_uses  # noqa: E402


class RunFilesTest(unittest.TestCase):
    """A run in a scratch project: compile, write and check its supplied conjectures."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        project = self.tmp / "project"
        definitions = project / "files" / "definitions"
        shutil.copytree(model.DEFINITIONS_DIR, definitions, ignore=shutil.ignore_patterns("*.conjectures"))
        (definitions / "succ.conjectures").write_text(CANCELLATION, encoding="utf-8")
        self.patches = [patch.object(model, "PROJECT_ROOT", project), patch.object(model, "DEFINITIONS_DIR", definitions),
                        patch.object(model, "RUNS_DIR", project / "files" / "runs")]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        self.run = model.upgrade_run({"format": "gl-run-4", "description": "", "mpl_folder": str(definitions),
                                      "compiled_configs": "files/runs/demo",
                                      "batches": [{"tag": "Peano", "anchor": "AnchorPeano", "supplied_conjectures": "succ",
                                                   "mpls": with_uses([{"name": "in3", "count": 2},
                                                                      {"name": "AnchorPeano", "count": 0}])}]})
        self.folder = model.compiled_dir(self.run)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_compile_writes_the_numbered_conjectures_beside_the_config(self):
        configs, _reports, rows = compiler.compile_run(self.run, model.folder_interfaces(model.DEFINITIONS_DIR))
        self.assertEqual(configs["Peano"]["external_conjectures_file"], "files/runs/demo/ConjecturesPeano.txt")
        self.assertEqual(rows, {"Peano": CANCELLATION_NUMBERED + "\n"})
        self.assertIn("ConjecturesPeano.txt", compiler.write_compiled(self.run, configs, rows))
        self.assertEqual((self.folder / "ConjecturesPeano.txt").read_text(encoding="utf-8"), CANCELLATION_NUMBERED + "\n")
        self.assertEqual(compiler.check_compiled(self.run, model.folder_interfaces(model.DEFINITIONS_DIR)), ["Peano"])
        (self.folder / "ConjecturesPeano.txt").write_text("(edited)\n", encoding="utf-8")
        with self.assertRaisesRegex(AssertionError, "is not what the run compiles to"):
            compiler.check_compiled(self.run, model.folder_interfaces(model.DEFINITIONS_DIR))

    def test_a_batch_without_supplied_conjectures_leaves_no_file(self):
        configs, _reports, rows = compiler.compile_run(self.run, model.folder_interfaces(model.DEFINITIONS_DIR))
        compiler.write_compiled(self.run, configs, rows)
        del self.run["configs"][0]["supplied_conjectures"]
        configs, _reports, rows = compiler.compile_run(self.run, model.folder_interfaces(model.DEFINITIONS_DIR))
        self.assertEqual(rows, {})
        self.assertNotIn("external_conjectures_file", configs["Peano"])
        self.assertIn("ConjecturesPeano.txt", compiler.write_compiled(self.run, configs, rows))
        self.assertFalse((self.folder / "ConjecturesPeano.txt").exists())

    def test_the_editor_reads_and_writes_conjectures_files(self):
        folder = model.DEFINITIONS_DIR
        self.assertEqual(server.file_of(folder, "succ.conjectures"), folder / "succ.conjectures")
        self.assertEqual(server.file_of(folder, "preorder"), folder / "preorder.mpl")
        for key in ("../x.conjectures", "a.b", "in"):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                server.file_of(folder, key)
        state = server.folder_state(str(folder))
        self.assertEqual(state["conjectures"], {"succ": CANCELLATION})
        self.assertTrue(state["check"]["conjectures"]["succ"]["ok"])
        after = server.save_folder(str(folder), {"zero.conjectures": ZERO_LEAST + "\n"}, ["succ.conjectures"], None,
                                   {"zero.conjectures": None, "succ.conjectures": CANCELLATION}, state["interfaces"])
        self.assertEqual(after["conjectures"], {"zero": ZERO_LEAST + "\n"})
        self.assertFalse((folder / "succ.conjectures").exists())
        with self.assertRaisesRegex(AssertionError, "changed on disk"):
            server.save_folder(str(folder), {"zero.conjectures": ZERO_LEAST}, [], None, {"zero.conjectures": "(other)"},
                               after["interfaces"])


class NativeCheckTest(unittest.TestCase):
    """The native compiler's check of supplied conjectures: `run_modes.check_supplied_rows`, the MPL editor's
    Compile (`compiler.native_conjecture_problems`) and the start of a run (`run_modes.check_supplied_batches`)."""

    def test_the_reason_an_assertion_states(self):
        msvc = '[check-conjectures] ready\nAssertion failed: n == 1 && "the reason", file C:/src/a.cpp, line 5\n'
        self.assertEqual(run_modes.assertion_message(msvc), "the reason")
        glibc = "gl_quick: a.cpp:5: f: Assertion `n == 1' failed."
        self.assertEqual(run_modes.assertion_message(glibc), glibc)
        with self.assertRaisesRegex(AssertionError, "without an assertion"):
            run_modes.assertion_message("[check-conjectures] ready\nSegmentation fault")

    def test_the_line_before_an_assertion(self):
        family = "Uncovered contraposition family: bitWord source (implication5[x]) premise (in2[i,a,A])"
        stop = 'Assertion failed: false && "contraposition: disintegration family cannot cover every binder", file a.cpp'
        output = "\n".join(["[INIT] compiling core expression map...", "", family, stop, ""])
        self.assertEqual(run_modes.line_before_assertion(output), family)
        self.assertEqual(run_modes.line_before_assertion(stop + "\n"), "")
        with self.assertRaisesRegex(AssertionError, "without an assertion"):
            run_modes.line_before_assertion("Segmentation fault")

    def test_a_stop_on_the_definitions_names_what_the_compiler_stopped_on(self):
        family = "Uncovered contraposition family: bitWord source (implication5[x]) premise (in2[i,a,A])"
        stop = 'Assertion failed: false && "contraposition: disintegration family cannot cover every binder", file a.cpp'

        class Stopped:
            returncode = 3
            stdout = "[INIT] compiling core expression map...\n"
            stderr = family + "\n" + stop + "\n"

        with patch.object(run_modes.subprocess, "run", return_value=Stopped()):
            with self.assertRaises(AssertionError) as stopped:
                run_modes.check_supplied_rows("Peano", [CANCELLATION_NUMBERED])
        message = str(stopped.exception)
        self.assertIn("the native compiler stopped on the batch's definitions", message)
        self.assertIn("cannot cover every binder", message)
        self.assertIn(family, message)

    def test_the_rows_after_one_that_does_not_compile_are_checked(self):
        rows = [CANCELLATION_NUMBERED, TWO_WITNESSES_PEANO, CANCELLATION_NUMBERED, TWO_WITNESSES_PEANO]
        failures = run_modes.check_supplied_rows("Peano", rows)
        self.assertEqual([index for index, _reason in failures], [1, 3])
        for _index, reason in failures:
            self.assertIn("binds exactly one witness", reason)
        self.assertEqual(run_modes.check_supplied_rows("Peano", [CANCELLATION_NUMBERED]), [])

    def test_compile_reports_what_the_native_compiler_cannot_compile(self):
        rows = NEGATED_IMPLICATIONS + COMPILED_BEFORE + [TWO_WITNESSES]
        result = project_check({"rows": "\n".join(rows)})
        self.assertEqual(problems_of(result, "rows"), [])   # the Python check accepts every row
        folder = ROOT / "files" / "definitions"
        compiler.native_conjecture_problems(folder, model.folder_interfaces(folder), result)
        found = problems_of(result, "rows")
        self.assertEqual([(line, column) for line, column, _message in found], [(len(rows), 1)])
        self.assertIn("the native compiler cannot compile this conjecture", found[0][2])
        self.assertIn("binds exactly one witness", found[0][2])
        entry = result["conjectures"]["rows"]
        self.assertFalse(entry["ok"])
        self.assertTrue(all(row["numbered"] for row in entry["rows"][:-1]))
        self.assertIsNone(entry["rows"][-1]["numbered"])
        self.assertIsNone(entry["rows"][-1]["common"])

    def test_a_run_stops_before_its_first_batch_on_a_conjecture_that_does_not_compile(self):
        with tempfile.TemporaryDirectory() as directory:
            config = json.loads((ROOT / "files" / "runs" / "main" / "configs" / "ConfigPeano.json").read_text(encoding="utf-8"))
            supplied = Path(directory) / "ConjecturesPeano.txt"
            config["external_conjectures_file"] = str(supplied)
            (Path(directory) / "ConfigPeano.json").write_text(json.dumps(config), encoding="utf-8")
            supplied.write_text(CANCELLATION_NUMBERED + "\n" + TWO_WITNESSES_PEANO + "\n", encoding="utf-8")
            with patch.dict(os.environ, {"GL_CONFIG_DIR": directory}):
                with self.assertRaisesRegex(AssertionError, r"Peano: conjecture 2 of .*binds exactly one witness"):
                    run_modes.check_supplied_batches(["Peano"])
                supplied.write_text(CANCELLATION_NUMBERED + "\n", encoding="utf-8")
                run_modes.check_supplied_batches(["Peano"])


if __name__ == "__main__":
    unittest.main()
