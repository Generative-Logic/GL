# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Lean twin pages of the HTML proof graph.

A pipeline run with a Lean toolchain leaves `<full_proof_graph>/lean_export/`
next to the HTML pages: the certificates, the generated Lean modules, the
manifests and the kernel-check log. This module reads that folder and gives
every theorem chapter a companion page, `chapter<N>_lean.html`, in the same
visual style: the theorem's own Lean declarations sliced from the generated
module (its private induction helpers and the public theorem), one named fact
per proof row, with the row's GL tag and source line as comments, and links to
the raw module, the certificate, the manifest and the kernel-check log.
"""

from __future__ import annotations

import bisect
import hashlib
import html
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


EXPORT_FOLDER = "lean_export"
KERNEL_LOG = "kernel_check.log"
TOOLCHAIN_FILE = "lean-toolchain"

# One entry per corpus kind: the manifest the writer emits, the generated
# module its facts live in, and the certificate the corpus was rendered from.
CORPUS_FILES = {
    "peano": ("lean_manifest.json", "GLExport/Generated/Peano.lean"),
    "gauss": ("lean_gauss_manifest.json", "GLExport/Generated/Gauss.lean"),
    "fta": ("lean_fta_manifest.json", "GLExport/Generated/FTA.lean"),
}

_DECLARATION = re.compile(r"^(?:private )?theorem (\S+)")
_HIGHLIGHT_TOKEN = re.compile(
    r"(--[^\n]*)|\b(theorem|private|have|intro|exact|apply|simp|simpa|only|using|at|fun|by|"
    r"show|refine|cases|rcases|obtain|constructor|left|right|calc|Classical|"
    r"Type|Prop|Or|And|Iff|Eq|False|True)\b"
)
_JSON_STRUCTURAL = re.compile(r'"(?:\\.|[^"\\])*"|[{}[\]":,]')


@dataclass(frozen=True)
class LeanTheoremView:
    """
    @brief Everything one Lean twin page needs about one theorem.
    @details Assembled by `load_lean_export` from the manifest, the module and
    the certificate path of the theorem's corpus. Paths are relative to the
    export folder so the page can link them.
    """

    source_index: int
    theorem_id: str
    method: str
    module: str
    manifest: str
    certificate: str
    source: str
    chapters: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class LeanExportView:
    """
    @brief The export folder of one proof graph, as the pages see it.
    @details `theorems` is keyed by source index (the theorem's position in
    `global_theorem_list.txt`, the same index the chapter numbering follows).
    """

    folder: str
    toolchain: str
    row_facts: int
    theorems: dict[int, LeanTheoremView]


class _ModuleIndex:
    """Single-pass declaration index for one generated Lean module."""

    def __init__(
        self,
        lines: list[str],
        starts: list[tuple[int, str]],
        ends: list[int],
        by_prefix: dict[str, list[int]],
    ) -> None:
        """
        @brief Store parsed declaration boundaries for repeated theorem slicing.
        @details Constructed once per generated Lean module so every manifest
        theorem can be sliced in O(1) lookup plus slice join without rescanning
        the full module.
        @param lines Complete module lines from `splitlines()`.
        @param starts Ordered `(line_index, declaration_name)` top-level headers.
        @param ends Ordered line indices beginning with `end `.
        @param by_prefix Theorem ID or underscore prefix to matching `starts` indices.
        @return None.
        @invariant Each index list in `by_prefix` is strictly increasing in module order.
        """
        self.lines = lines
        self.starts = starts
        self.ends = ends
        self.by_prefix = by_prefix

    def slice(self, theorem_id: str) -> str:
        """
        @brief Slice all declarations belonging to `theorem_id` from the module.
        @details Emits matching private helpers and public theorem in module order,
        terminated at the next declaration or next `end ` line.
        @param theorem_id The manifest's theorem identifier (`peano_source_003`).
        @return The theorem's Lean source, ending in one newline.
        @invariant Every matched theorem produces at least one declaration block.
        """
        positions = self.by_prefix.get(theorem_id)
        assert positions, f"theorem {theorem_id!r} is not declared in the module"
        blocks: list[str] = []
        for position in positions:
            start, name = self.starts[position]
            if position + 1 < len(self.starts):
                end = self.starts[position + 1][0]
            else:
                end_pos = bisect.bisect_right(self.ends, start)
                assert end_pos < len(self.ends), f"module has no end line after {name}"
                end = self.ends[end_pos]
            blocks.append("\n".join(self.lines[start:end]).rstrip())
        return "\n\n".join(blocks) + "\n"


def _index_module_declarations(module_text: str) -> _ModuleIndex:
    """
    @brief Scan a generated Lean module once and index its theorem declarations.
    @details Records every top-level `theorem` / `private theorem` header and
    every `end ` marker in a single pass, mapping each declaration name and its
    underscore-delimited prefixes to declaration indices.
    @param module_text Complete generated module source.
    @return Pre-indexed module handle ready for `slice`.
    @invariant Prefix lookup matches `name == tid or name.startswith(tid + "_")`.
    """
    lines = module_text.splitlines()
    starts: list[tuple[int, str]] = []
    ends: list[int] = []
    by_prefix: dict[str, list[int]] = defaultdict(list)
    for index, line in enumerate(lines):
        if line.startswith("end "):
            ends.append(index)
        elif line.startswith(("theorem ", "private theorem ")):
            match = _DECLARATION.match(line)
            if match is not None:
                name = match.group(1)
                position = len(starts)
                starts.append((index, name))
                by_prefix[name].append(position)
                cut = name.find("_")
                while cut >= 0:
                    by_prefix[name[:cut]].append(position)
                    cut = name.find("_", cut + 1)
    return _ModuleIndex(lines, starts, ends, dict(by_prefix))


def _read_certificate_theorem_list_sha256(certificate_path: Path) -> str:
    """
    @brief Read `certificate["source"]["theorem_list_sha256"]` without loading multi-MB theorem arrays.
    @details Streams UTF-8 chunks of `certificate.json` while tracking JSON string
    literals and container nesting depth, examining keys only at root object depth 1.
    Nested objects (such as inside `binary_definitions` or `theorems`) are skipped by
    depth without inspecting their keys; when the top-level `"source"` value is reached,
    only that object is decoded with `json.JSONDecoder.raw_decode`. Falls back to
    `json.loads` at EOF so malformed JSON or missing keys preserve identical errors.
    @param certificate_path Path to a corpus `certificate.json`.
    @return Upper-case theorem list SHA-256 string recorded in the certificate.
    @invariant Returns the exact same string as `str(json.loads(...)["source"]["theorem_list_sha256"])`.
    """
    chunk_size = 262144
    decoder = json.JSONDecoder()
    chunks: list[str] = []
    buf = ""
    depth = 0
    expect_key = False
    last_key: str | None = None
    pos = 0
    with certificate_path.open("r", encoding="utf-8") as handle:
        eof = False
        while True:
            while pos >= len(buf) and not eof:
                chunk = handle.read(chunk_size)
                if not chunk:
                    eof = True
                else:
                    chunks.append(chunk)
                    buf = "".join(chunks)
            if pos >= len(buf) and eof:
                break
            match = _JSON_STRUCTURAL.search(buf, pos)
            if match is None:
                pos = len(buf)
                continue
            token = match.group()
            if token == '"':
                if eof:
                    break
                pos = match.start()
                chunk = handle.read(chunk_size)
                if not chunk:
                    eof = True
                else:
                    chunks.append(chunk)
                    buf = "".join(chunks)
                continue
            pos = match.end()
            if depth == 0 and token != "{":
                break
            if token in ("{", "["):
                depth += 1
                if depth == 1 and token == "{":
                    expect_key = True
                    last_key = None
            elif token in ("}", "]"):
                depth -= 1
                expect_key = False
                if depth == 0:
                    break
            elif token == "," and depth == 1:
                expect_key = True
                last_key = None
            elif token == ":" and depth == 1 and expect_key:
                expect_key = False
                if last_key == "source":
                    while True:
                        while pos < len(buf) and buf[pos].isspace():
                            pos += 1
                        if pos < len(buf):
                            try:
                                obj, _end = decoder.raw_decode(buf, pos)
                                return str(obj["theorem_list_sha256"])
                            except json.JSONDecodeError:
                                pass
                        chunk = handle.read(chunk_size)
                        if not chunk:
                            eof = True
                            break
                        chunks.append(chunk)
                        buf = "".join(chunks)
                    break
            elif depth == 1 and expect_key and token.startswith('"'):
                last_key = json.loads(token) if "\\" in token else token[1:-1]
    certificate = json.loads(buf if eof else certificate_path.read_text(encoding="utf-8"))
    return str(certificate["source"]["theorem_list_sha256"])


def slice_theorem_source(module_text: str, theorem_id: str) -> str:
    """
    @brief Cut one theorem's declarations out of a generated Lean module.
    @details
    The writer emits every declaration at the top level of the module: the
    public theorem `theorem <id>` and, for an induction theorem, its private
    helpers `<id>_induction_typing`, `<id>_check_zero` and
    `<id>_check_induction_condition` before it. A declaration ends where the
    next top-level declaration or the module's `end` line begins. The
    theorem's declarations are returned in module order, blank-line separated.
    @param module_text Complete generated module.
    @param theorem_id The manifest's theorem identifier (`peano_source_003`).
    @return The theorem's Lean source, ending in one newline.
    """

    return _index_module_declarations(module_text).slice(theorem_id)


def highlight_lean(source: str) -> str:
    """
    @brief Escape Lean source for HTML and mark comments and keywords.
    @details Comments (`-- …` to the end of the line) become `<span class="lc">`,
    keywords `<span class="lk">`; everything else is escaped text. The keyword
    pass skips comments in one single-pass regex over the escaped lines.
    @param source Lean source text.
    @return HTML for a `<pre>` block.
    """

    escaped = html.escape("\n".join(source.splitlines()))
    return _HIGHLIGHT_TOKEN.sub(
        lambda match: (
            f'<span class="lc">{match.group(1)}</span>'
            if match.group(1) is not None
            else f'<span class="lk">{match.group(2)}</span>'
        ),
        escaped,
    )


def _sha256(path: Path) -> str:
    """
    @brief Upper-case SHA-256 of a file, the certificate's hash convention.
    @param path File to hash.
    @return Hex digest in upper case.
    """

    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def load_lean_export(out_dir: Path, proc_dir: Path, kernel_check_running: bool = False,
                     folder: str = EXPORT_FOLDER) -> LeanExportView | None:
    """
    @brief Read the export folder of one proof graph.
    @details
    No export folder means the run had no Lean toolchain (the maintainer's
    policy: one notice, no export) — the pages then carry no Lean links. An
    export folder is read for every corpus whose certificate was built from
    exactly this graph: the certificate's `source.theorem_list_sha256` must
    equal the hash of `<proc_dir>/global_theorem_list.txt` (the shortcut's
    folder also holds the copied Peano and Gauss corpora of the full run,
    whose source indices would otherwise collide with the shortcut's). The
    pipeline renders the main pages while the export's kernel check runs; its
    log then holds the command line and no exit code yet, and the pipeline
    fails afterwards if the check fails. Otherwise the log must record success
    for every command, so a failing log is a stale folder and asserts.
    @param out_dir The proof graph's HTML folder.
    @param proc_dir The proof graph's processed folder (for the list hash).
    @param kernel_check_running Whether this export's kernel check is still
           running (the pipeline's main HTML stage).
    @param folder The export folder's name inside `out_dir`: `lean_export`,
           or in a tree book `lean_export_<tip>` for a branch other than the
           run's first (`tree_books.lean_folder`).
    @return The export view, or None when the folder is absent.
    """

    export_dir = out_dir / folder
    log = export_dir / KERNEL_LOG
    if not log.is_file():
        return None
    exits = [
        int(line.split()[1])
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.startswith("exit ")
    ]
    if kernel_check_running:
        assert not exits, f"{log} records an exit code while its kernel check is still running"
    else:
        assert exits and all(code == 0 for code in exits), f"stale Lean export: {log} records a failure"
    toolchain = (export_dir / TOOLCHAIN_FILE).read_text(encoding="utf-8").strip()
    graph_hash = _sha256(proc_dir / "global_theorem_list.txt")
    theorems: dict[int, LeanTheoremView] = {}
    row_facts = 0
    for kind, (manifest_name, module_name) in CORPUS_FILES.items():
        certificate_path = export_dir / "certificates" / kind / "certificate.json"
        manifest_path = export_dir / manifest_name
        if not certificate_path.is_file() or not manifest_path.is_file():
            continue
        if _read_certificate_theorem_list_sha256(certificate_path) != graph_hash:
            continue
        module_index = _index_module_declarations((export_dir / module_name).read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for theorem in manifest["theorems"]:
            source_index = int(theorem["source_index"])
            assert source_index not in theorems, f"source index {source_index} exported twice"
            chapters = tuple(
                (
                    str(chapter["role"]),
                    str(chapter["source_chapter"]),
                    sum(1 for row in chapter["dispositions"] if row["status"] == "emitted"),
                )
                for chapter in theorem["chapters"]
            )
            row_facts += sum(rows for _, _, rows in chapters)
            theorems[source_index] = LeanTheoremView(
                source_index=source_index,
                theorem_id=str(theorem["id"]),
                method=str(theorem["method"]),
                module=module_name,
                manifest=manifest_name,
                certificate=f"certificates/{kind}/certificate.json",
                source=module_index.slice(str(theorem["id"])),
                chapters=chapters,
            )
    assert theorems, f"{export_dir} holds no corpus of this proof graph"
    return LeanExportView(folder, toolchain, row_facts, theorems)


def lean_page_name(chapter_num: int) -> str:
    """
    @brief File name of a chapter's Lean twin page.
    @param chapter_num The chapter number of the HTML page.
    @return `chapter<N>_lean.html`.
    """

    return f"chapter{chapter_num}_lean.html"


def nav_link(export: LeanExportView | None, source_index: int, chapter_num: int) -> str:
    """
    @brief The chapter page's navigation link to its Lean twin.
    @param export The export view, or None without an export.
    @param source_index The theorem's source index.
    @param chapter_num The chapter number.
    @return An anchor element, or the empty string when the theorem has no twin.
    """

    if export is None or source_index not in export.theorems:
        return ""
    return f"<a href='{lean_page_name(chapter_num)}'>Lean 4 proof</a>"


def toc_link(export: LeanExportView | None, source_index: int, chapter_num: int) -> str:
    """
    @brief The index entry's link to a chapter's Lean twin.
    @param export The export view, or None without an export.
    @param source_index The theorem's source index.
    @param chapter_num The chapter number.
    @return A small trailing anchor, or the empty string.
    """

    if export is None or source_index not in export.theorems:
        return ""
    return (
        f" <a href='{lean_page_name(chapter_num)}' style='font-size:0.8em; color:var(--gl-text-muted);'>"
        "[Lean 4]</a>"
    )


def render_index_summary(export: LeanExportView | None, branch: str | None = None) -> str:
    """
    @brief The index page's one-paragraph summary of the Lean export.
    @details A tree book names the branch whose graph the export certifies:
    every branch in the book has its own export, and its chapters link it.
    @param export The export view, or None without an export.
    @param branch The branch's tip in a tree book, or None for a book of one graph.
    @return A paragraph element, or the empty string.
    """

    if export is None:
        return ""
    title = "Lean 4 export" if branch is None else f"Lean 4 export of branch {html.escape(branch)}"
    return (
        '  <p style="color:var(--gl-text-muted); margin:0.2em 0 1em 0;">'
        f"{title}: {len(export.theorems)} theorems and {export.row_facts} named row facts, "
        f"kernel-checked with <code>{html.escape(export.toolchain)}</code> — "
        f"<a href='{export.folder}/{KERNEL_LOG}'>kernel check log</a>. "
        "Every chapter links its Lean twin.</p>"
    )


def render_lean_page(
    view: LeanTheoremView,
    export: LeanExportView,
    chapter_num: int,
    html_filename: str,
    statement_html: str,
    readable_html: str,
    common_style: str,
    license_source_comment: str,
    license_head_meta: str,
    license_footer: str,
) -> str:
    """
    @brief Render one Lean twin page.
    @details Same stylesheet, navigation bar and footer as the chapter page;
    the theorem statement and readable caption of the chapter; a card with the
    Lean identifiers, method, chapters, toolchain and links; then the sliced
    Lean source with comments and keywords marked.
    @param view The theorem's export view.
    @param export The proof graph's export view.
    @param chapter_num The chapter number.
    @param html_filename The chapter page the twin belongs to.
    @param statement_html Escaped MPL statement of the theorem.
    @param readable_html The readable caption, already HTML.
    @param common_style The generator's shared `<style>` block.
    @param license_source_comment The generator's HTML license comment.
    @param license_head_meta The generator's license `<meta>` block.
    @param license_footer The generator's footer block.
    @return The complete page.
    """

    folder = export.folder
    chapter_rows = "".join(
        f"<tr><td style='padding:0.15em 1em 0.15em 0;'>{html.escape(role.replace('_', ' '))}</td>"
        f"<td style='padding:0.15em 1em 0.15em 0;'><code>{html.escape(source_chapter)}</code></td>"
        f"<td style='padding:0.15em 0;'>{rows} row facts</td></tr>"
        for role, source_chapter, rows in view.chapters
    )
    return f"""<!DOCTYPE html>
{license_source_comment}
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Lean 4 proof — chapter {chapter_num}</title>
  <link rel="icon" type="image/png" href="favicon.png">
{license_head_meta}
  {common_style}
  <style>
    pre.lean {{ background:var(--gl-surface-sunken); border:1px solid var(--gl-rule); border-radius:6px; padding:1em; overflow-x:auto; line-height:1.45; font-size:0.92em; }}
    pre.lean .lc {{ color:var(--gl-text-muted); font-style:italic; }}
    pre.lean .lk {{ color:var(--gl-link); }}
    .lean-card {{ background:var(--gl-surface-sunken); border:1px solid var(--gl-rule); border-radius:6px; padding:0.8em 1em; margin:1em 0; color:var(--gl-text); }}
    .lean-card td {{ vertical-align:top; }}
  </style>
</head>
<body>
  <nav>
    <a href="index.html">Index</a> <a href="tags.html">Reasoning rules</a>
    <a href="{html_filename}">Proof (HTML)</a>
    <a href="{folder}/{view.module}">Lean module</a>
    <a href="{folder}/{view.certificate}">Certificate</a>
    <a href="{folder}/{view.manifest}">Manifest</a>
    <a href="{folder}/{KERNEL_LOG}">Kernel check log</a>
  </nav>
  <h1>Chapter {chapter_num} — Lean 4 proof: <span>{statement_html}</span></h1>
  <div style="margin-left:20px; color:var(--gl-text-muted); font-family:var(--gl-font-math); font-weight:bold; font-size:1.3em;">{readable_html}</div>
  <div class="lean-card">
    <p style="margin:0 0 0.6em 0;">The same proof, replayed in Lean 4 and accepted by its kernel. Every proof
    row of the HTML chapter is one named fact (<code>row_&lt;line&gt;</code>) whose comment names the GL
    reasoning rule and the source line; the public theorem at the end states the chapter's result over one
    abstract carrier with ordinary predicates. No <code>sorry</code>, no added axiom.</p>
    <table style="border-collapse:collapse;">
      <tr><td style='padding:0.15em 1em 0.15em 0;'>Lean theorem</td><td style='padding:0.15em 0;'><code>{html.escape(view.theorem_id)}</code></td></tr>
      <tr><td style='padding:0.15em 1em 0.15em 0;'>Method</td><td style='padding:0.15em 0;'>{html.escape(view.method)}</td></tr>
      <tr><td style='padding:0.15em 1em 0.15em 0;'>Toolchain</td><td style='padding:0.15em 0;'><code>{html.escape(export.toolchain)}</code></td></tr>
    </table>
    <table style="border-collapse:collapse; margin-top:0.5em;">{chapter_rows}</table>
  </div>
  <pre class="lean"><code>{highlight_lean(view.source)}</code></pre>
{license_footer}
</body>
</html>"""


def write_lean_page(out_dir: Path, page_html: str, chapter_num: int) -> Path:
    """
    @brief Write one Lean twin page next to its chapter page.
    @param out_dir The proof graph's HTML folder.
    @param page_html The rendered page.
    @param chapter_num The chapter number.
    @return The written path.
    """

    path = out_dir / lean_page_name(chapter_num)
    path.write_text(page_html, encoding="utf-8")
    return path
