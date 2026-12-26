# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Tests for the Lean twin pages of the HTML proof graph (``lean_pages``)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

import lean_pages  # noqa: E402


MODULE = """/- license -/

namespace GLExport

universe u

private theorem peano_source_001_check_zero
    {α : Type u}
    : True := by
  -- chapter_1_line_1: GL tag task formulation.
  exact trivial

theorem peano_source_001
    {α : Type u}
    : True := by
  exact trivial  -- done

theorem peano_source_010
    {α : Type u}
    : True := by
  exact trivial

end GLExport
"""


class SliceTests(unittest.TestCase):
    def test_public_theorem_and_its_private_helpers_are_kept_together(self) -> None:
        source = lean_pages.slice_theorem_source(MODULE, "peano_source_001")
        self.assertIn("private theorem peano_source_001_check_zero", source)
        self.assertIn("theorem peano_source_001\n", source)
        self.assertNotIn("peano_source_010", source)
        self.assertTrue(source.endswith("exact trivial  -- done\n"))

    def test_last_theorem_ends_at_the_module_end(self) -> None:
        source = lean_pages.slice_theorem_source(MODULE, "peano_source_010")
        self.assertEqual(source, "theorem peano_source_010\n    {α : Type u}\n    : True := by\n  exact trivial\n")

    def test_unknown_theorem_asserts(self) -> None:
        with self.assertRaises(AssertionError):
            lean_pages.slice_theorem_source(MODULE, "peano_source_999")

    def test_module_index_prefix_matching_and_missing_end_assert(self) -> None:
        text = MODULE + """
theorem peano_source_01
    {α : Type u}
    : True := by
  exact trivial

end GLExport
"""
        indexed = lean_pages._index_module_declarations(text)
        # Underscore boundary: peano_source_01 must not slice peano_source_010.
        short_src = indexed.slice("peano_source_01")
        self.assertIn("theorem peano_source_01\n", short_src)
        self.assertNotIn("peano_source_010", short_src)
        # Helper + main theorem match MODULE expectations.
        self.assertEqual(indexed.slice("peano_source_001"), lean_pages.slice_theorem_source(text, "peano_source_001"))
        # Missing `end ` after last theorem asserts cleanly.
        broken = "theorem only_one : True := by\n  exact trivial\n"
        with self.assertRaisesRegex(AssertionError, "no end line"):
            lean_pages._index_module_declarations(broken).slice("only_one")


class CertificateHeaderReaderTests(unittest.TestCase):
    def test_reads_compact_pretty_multi_chunk_and_rejects_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compact = root / "compact.json"
            compact.write_text('{"theorems":[],"source":{"theorem_list_sha256":"ABC123"}}', encoding="utf-8")
            self.assertEqual(lean_pages._read_certificate_theorem_list_sha256(compact), "ABC123")

            pretty = root / "pretty.json"
            pretty.write_text('{\n  "source" : {\n    "theorem_list_sha256" : "DEF456"\n  },\n  "theorems": []\n}', encoding="utf-8")
            self.assertEqual(lean_pages._read_certificate_theorem_list_sha256(pretty), "DEF456")

            # Span across the 262144-byte streaming chunk boundary with nested braces in prefix.
            pad = "x" * 262130
            spanning = root / "spanning.json"
            spanning.write_text(
                f'{{"binary_definitions":{{"a":{{"k":"{pad}"}}}},"source":{{"config":"c","theorem_list_sha256":"CHUNK789"}},"theorems":[]}}',
                encoding="utf-8",
            )
            self.assertEqual(lean_pages._read_certificate_theorem_list_sha256(spanning), "CHUNK789")

            missing = root / "missing.json"
            missing.write_text('{"binary_definitions":{},"theorems":[]}', encoding="utf-8")
            with self.assertRaises(KeyError):
                lean_pages._read_certificate_theorem_list_sha256(missing)

            # Nested "source" object and a binary definition literally named "source" must be skipped.
            nested = root / "nested.json"
            ws = " " * 96
            quoted_val = r'"v \"quote\""'
            nested.write_text(
                f'{{"binary_definitions":{{"source":{{"arity":1}},"other":{{"source":{{"theorem_list_sha256":"WRONG"}},"k":{quoted_val}}}}},"source"{ws}:{ws}{{"theorem_list_sha256":"RIGHT"}},"theorems":[]}}',
                encoding="utf-8",
            )
            self.assertEqual(lean_pages._read_certificate_theorem_list_sha256(nested), "RIGHT")


class HighlightTests(unittest.TestCase):
    def test_comments_and_keywords_are_marked_and_html_is_escaped(self) -> None:
        rendered = lean_pages.highlight_lean("  exact f <x>  -- tag <b>\n")
        self.assertIn('<span class="lk">exact</span>', rendered)
        self.assertIn('<span class="lc">-- tag &lt;b&gt;</span>', rendered)
        self.assertIn("&lt;x&gt;", rendered)
        self.assertNotIn("<b>", rendered)

    def test_keywords_inside_comments_are_not_marked(self) -> None:
        rendered = lean_pages.highlight_lean("-- exact here\n")
        self.assertEqual(rendered, '<span class="lc">-- exact here</span>')

    def test_multiline_mixed_quotes_and_comment_keywords(self) -> None:
        src = 'theorem foo & "bar" : Prop := by\n  -- private have exact\n  have h : True := by exact trivial\r\n'
        rendered = lean_pages.highlight_lean(src)
        lines = rendered.split("\n")
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], '<span class="lk">theorem</span> foo &amp; &quot;bar&quot; : <span class="lk">Prop</span> := <span class="lk">by</span>')
        self.assertEqual(lines[1], '  <span class="lc">-- private have exact</span>')
        self.assertEqual(lines[2], '  <span class="lk">have</span> h : <span class="lk">True</span> := <span class="lk">by</span> <span class="lk">exact</span> trivial')
        self.assertEqual(lean_pages.highlight_lean("by--exact\n"), '<span class="lk">by</span><span class="lc">--exact</span>')
        self.assertEqual(lean_pages.highlight_lean(""), "")


def _write_export(root: Path, graph_hash: str, kernel_exit: int = 0, folder: str = lean_pages.EXPORT_FOLDER) -> None:
    export = root / "full" / folder
    (export / "certificates" / "peano").mkdir(parents=True)
    (export / "GLExport" / "Generated").mkdir(parents=True)
    (export / lean_pages.KERNEL_LOG).write_text(f"$ lake build\nexit {kernel_exit}\n", encoding="utf-8")
    (export / lean_pages.TOOLCHAIN_FILE).write_text("leanprover/lean4:v4.30.0-rc2\n", encoding="utf-8")
    (export / "GLExport" / "Generated" / "Peano.lean").write_text(MODULE, encoding="utf-8")
    (export / "certificates" / "peano" / "certificate.json").write_text(
        json.dumps({"source": {"theorem_list_sha256": graph_hash}}), encoding="utf-8",
    )
    (export / "lean_manifest.json").write_text(json.dumps({"theorems": [
        {"id": "peano_source_001", "method": "induction", "source_index": 1, "chapters": [
            {"role": "check_zero", "source_chapter": "1_check_zero.txt", "dispositions": [
                {"status": "emitted"}, {"status": "emitted"}]}]},
        {"id": "peano_source_010", "method": "single chapter proof", "source_index": 10, "chapters": [
            {"role": "single_chapter_proof", "source_chapter": "12_single_chapter_proof.txt", "dispositions": [{"status": "emitted"}]}]},
    ]}), encoding="utf-8")


class LoadTests(unittest.TestCase):
    def test_export_of_this_graph_is_read_and_a_foreign_corpus_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proc = root / "proc"
            proc.mkdir()
            (proc / "global_theorem_list.txt").write_bytes(b"row\n")
            graph_hash = hashlib.sha256(b"row\n").hexdigest().upper()
            _write_export(root, graph_hash)
            view = lean_pages.load_lean_export(root / "full", proc)
            self.assertIsNotNone(view)
            self.assertEqual(sorted(view.theorems), [1, 10])
            self.assertEqual(view.row_facts, 3)
            self.assertEqual(view.theorems[1].chapters, (("check_zero", "1_check_zero.txt", 2),))
            self.assertIn("private theorem peano_source_001_check_zero", view.theorems[1].source)
            # A folder whose corpora were built from another graph holds nothing for this one.
            (proc / "global_theorem_list.txt").write_bytes(b"other\n")
            with self.assertRaises(AssertionError):
                lean_pages.load_lean_export(root / "full", proc)

    def test_absent_export_means_no_pages_and_a_failed_log_asserts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proc = root / "proc"
            proc.mkdir()
            (proc / "global_theorem_list.txt").write_bytes(b"row\n")
            (root / "full").mkdir()
            self.assertIsNone(lean_pages.load_lean_export(root / "full", proc))
            _write_export(root, hashlib.sha256(b"row\n").hexdigest().upper(), kernel_exit=1)
            with self.assertRaises(AssertionError):
                lean_pages.load_lean_export(root / "full", proc)

    def test_a_running_kernel_check_has_no_exit_code_yet(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proc = root / "proc"
            proc.mkdir()
            (proc / "global_theorem_list.txt").write_bytes(b"row\n")
            _write_export(root, hashlib.sha256(b"row\n").hexdigest().upper())
            log = root / "full" / lean_pages.EXPORT_FOLDER / lean_pages.KERNEL_LOG
            with self.assertRaisesRegex(AssertionError, "still running"):
                lean_pages.load_lean_export(root / "full", proc, kernel_check_running=True)
            log.write_text("$ lake build\nBuilding GLExport\n", encoding="utf-8")
            view = lean_pages.load_lean_export(root / "full", proc, kernel_check_running=True)
            self.assertEqual(sorted(view.theorems), [1, 10])
            with self.assertRaisesRegex(AssertionError, "stale Lean export"):
                lean_pages.load_lean_export(root / "full", proc)

    def test_a_tree_books_branch_export_is_read_from_its_own_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proc = root / "proc"
            proc.mkdir()
            (proc / "global_theorem_list.txt").write_bytes(b"row\n")
            _write_export(root, hashlib.sha256(b"row\n").hexdigest().upper(), folder="lean_export_HWD1")
            self.assertIsNone(lean_pages.load_lean_export(root / "full", proc))
            view = lean_pages.load_lean_export(root / "full", proc, folder="lean_export_HWD1")
            self.assertEqual((view.folder, sorted(view.theorems)), ("lean_export_HWD1", [1, 10]))
            self.assertIn("href='lean_export_HWD1/kernel_check.log'", lean_pages.render_index_summary(view, "HWD1"))
            self.assertIn("Lean 4 export of branch HWD1: 2 theorems", lean_pages.render_index_summary(view, "HWD1"))


class RenderTests(unittest.TestCase):
    def test_links_follow_presence(self) -> None:
        view = lean_pages.LeanTheoremView(1, "peano_source_001", "single chapter proof", "m.lean", "man.json", "c.json", "theorem x", ())
        export = lean_pages.LeanExportView("lean_export", "tc", 1, {1: view})
        self.assertEqual(lean_pages.nav_link(export, 1, 7), "<a href='chapter7_lean.html'>Lean 4 proof</a>")
        self.assertEqual(lean_pages.nav_link(export, 2, 8), "")
        self.assertEqual(lean_pages.nav_link(None, 1, 7), "")
        self.assertIn("chapter7_lean.html", lean_pages.toc_link(export, 1, 7))
        self.assertEqual(lean_pages.render_index_summary(None), "")
        self.assertIn("1 theorems and 1 named row facts", lean_pages.render_index_summary(export))

    def test_page_carries_the_source_and_the_links(self) -> None:
        view = lean_pages.LeanTheoremView(
            1, "peano_source_001", "single chapter proof", "GLExport/Generated/Peano.lean", "lean_manifest.json",
            "certificates/peano/certificate.json", "theorem peano_source_001 : True := by\n  exact trivial\n",
            (("single_chapter_proof", "1_single_chapter_proof.txt", 2),),
        )
        export = lean_pages.LeanExportView("lean_export", "leanprover/lean4:v4.30.0-rc2", 2, {1: view})
        page = lean_pages.render_lean_page(
            view, export, 7, "chapter7.html", "(&gt;[N](in[N]))", "readable", "<style></style>", "<!-- l -->", "  <!-- m -->", "  <div>f</div>",
        )
        for needle in (
            "chapter7.html", "lean_export/GLExport/Generated/Peano.lean", "lean_export/certificates/peano/certificate.json",
            "lean_export/lean_manifest.json", "lean_export/kernel_check.log", "peano_source_001",
            '<span class="lk">theorem</span>', "v4.30.0-rc2", "2 row facts",
        ):
            self.assertIn(needle, page)


if __name__ == "__main__":
    unittest.main()
