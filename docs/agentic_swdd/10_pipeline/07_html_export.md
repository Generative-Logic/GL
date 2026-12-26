<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Pipeline · Stage 7 — HTML export `[DRAFT]`

> **Input:** `processed_proof_graph/*.txt` and `batch_sections.json` of the views `files/runs/<run>/proof_graphs/<tip>/` of every branch in the books (from stage 6); each branch's self-contained books are written to `files/runs/<run>/books/<tip>/` (`run_tree.book_dirs`) alongside the Proof Library at `files/runs/<run>/books/index.html` (`run_tree.library_file`).
> **Output:** `files/runs/<run>/books/index.html`, `files/runs/<run>/books/<tip>/index.html`, `tags.html`, `chapter<N>.html` — self-contained per-branch navigable, hyperlinked HTML proof-graph exports numbered from `0` per branch with configurable `book_title`, inter-book sibling navigation, and run-tree links; optional `files/runs/<run>/books/<tip>/incubator/` when incubator batches keep history.
> **Owner:** `tree_books.py` (`write_books`, `write_book`, `write_library`), `generate_full_proof_graph.py` (pages) and `visu_helpers.py`.

---

## What this stage does

Turns the tab-separated processed-proof-graph chapters into a human-facing HTML site. The output is a set of interlinked pages:

- **Index** (`index.html`) — opens with the run's tree (see *Tree books*), then lists every theorem with a link to its chapter page, one section per batch (`<section class='book-section' id='section-<batch>'>` with its heading and a `ul.section-entries` of its entries), in the book's order; induction entries contain links to their three proof parts. The filter (`#theorem-search`) hides entries across all sections and a section whose entries it hides all.
- **Tags legend** (`tags.html`) — per-tag explanation pages, referenced from every proof step. Below 640 px its reasoning-rules and readable-notation tables show one entry per block (`_generate_tags_page`), so the page never scrolls sideways on a phone.
- **Chapter pages** (`chapter<N>.html`) — one page per theorem; an induction theorem combines its typing, zero, and condition chapter files into three sections on that page. Main and incubator rows follow the recursively expanded reverse-stored processed order, with intact child cards interleaved between their prerequisites and consumers. Unsupported books retain rows reversed within separately rendered scopes. Rows tagged `theorem` supply citations but are omitted from the visible step list; they remain physical processed-proof rows. `generate_full_proof_graph.py` and `generate_proof_graph_pages` own this grouping.

Every expression on a chapter page is clickable. Named expressions (`NaturalNumbers`, `fXY`, `fXYZ`, `implication<N>`, `existence<N>`, `or<N>`) expand in-place to their compiled-MPL form — the expansion table is a JavaScript constant `GL_BINARY_MAP` embedded in each page, holding exactly the definitions that page's expressions name ([D-538](../40_decisions.md#d-538)). Theorem citations link to the cited theorem's chapter. Tag names link to their `tags.html` section.

This stage is treated as a first-class output: the customer-facing deliverable of a GL run is the HTML site, not the raw theorem list.

---


**Batches without history.** A graph family (main or incubator) whose batches prove with the prover parameter `trackHistory` off writes its theorem list but no chapter; `run_modes.full_run` then skips this stage for that family (`family_tracks_history`, [D-656](../40_decisions.md#d-656)). The incubator batches of run `main` are such batches ([D-884](../40_decisions.md#d-884)): a run of `main` writes no incubator book.

## The artefact layout

From `files/runs/main/books/` after a run:

```
index.html                  Proof Library listing all branch books and the clickable run tree
<tip>/
  index.html                branch theorem index with sibling bar and run tree
  tags.html                 tag glossary page
  chapter0.html             first theorem's proof in this branch's numbering
  chapter1.html
  ...
  chapter<N>.html
  lean_export/              connected Lean 4 export and kernel check for this branch
  incubator/                optional branch incubator book when incubator batches keep history
  favicon.png / gl-logo.png brand assets
```

`chapter<N>.html` is named by the **book chapter number** N: in a run's book, the chapter's position in the book's one numbering across the run's tree, section after section (see *Tree books*); in a book of one graph (`generate_proof_graph_pages` without a part), the theorem's position in `global_theorem_list.txt` from 0 (`book_chapter_numbers`, [D-591](../40_decisions.md#d-591)); headings, navigation, citations, "used by" lists, row identifiers and the Lean twin page use the same N. If theorem 42 is an induction, its three source files (for example `61_induction_typing`, `62_check_zero`, `63_check_induction_condition`) render into the **single page `chapter42.html`**, whose sections `#sub0`, `#sub1`, `#sub2` read 42.1 to 42.3, and the next theorem is `chapter43.html`. The processed files keep their own numbers, which the verifier and the Lean code (`chapter_<k>_line_<j>`) use. HTML page count = theorem count.

---

## Style conventions

All generated pages share one theme, defined in [`proof_theme.py`](../../../python/proof_theme.py) ([D-539](../40_decisions.md#d-539)):

- **Color roles, not colors.** The generators' CSS and inline styles name roles only (`var(--gl-bg)`, `var(--gl-text)`, `var(--gl-link)`, `var(--gl-goal)`, `var(--gl-target)`, `var(--gl-external)`, `var(--gl-namespace)`, the card depths `--gl-depth-1`..`--gl-depth-6`,...). `THEME_TOKENS_CSS` defines every role twice: the day side (warm paper, ink text, soft eucalyptus links, ember goals) is the default; the night side (dusk violet, cream text, gold goals) applies under `prefers-color-scheme: dark`. Glows use `rgb(var(--gl-goal-rgb) / alpha)`. Common-notation mode draws its lines in `--gl-text-common`, a softer ink than body text, distinct from the orange captions of mixed mode (about 9:1 on paper instead of 15:1), at weight 500; titles and index captions keep 600 and achieved goals 700 (`proof_reader_html.STYLE`).
- **Type.** Interface text in a geometric sans (`--gl-font-ui`: Jost, Futura, Century Gothic,...), MPL in monospace (`--gl-font-mono`), common notation in a book serif (`--gl-font-math`: Newsreader, Palatino,...). No web font is linked; every family falls back to an installed relative.
- **Skin.** `THEME_SKIN_CSS` closes the last style block of every page (index, chapters, tag page, Lean pages): the sticky reader header with its horizon-gradient rule and brand mark (`gl-logo.png`), section headings, cards, pill controls, rule-name plaques. It overrides only look, never the reading mechanics of the earlier rules.
- Regression: `tests/test_proof_theme.py` (every referenced role defined on both sides, no literal palette in the generators); the browser test `header_semantics` compares the achieved-goal color with the page's own `--gl-goal`.

In mixed mode the common-notation formulas, their explanation and block labels, and the legend sample use the warm orange `--gl-text-common-mixed` role (separate day/night values). Common-only mode retains its existing colors. The mixed-mode legend has no dotted or dashed underlines; its links remain clickable. In common-only mode `visibility:hidden` hides the legend and removes its links from keyboard focus while reserving its layout space. The toolbar, navigation, checkbox and chapter buttons therefore keep the same size and position across notation changes.

The theme is embedded inline as `<style>` blocks — no external CSS file. This keeps chapter pages self-contained and portable.

---

## Page structure — `index.html`

Header — including the page's `GL_BINARY_MAP` JS constant (the definitions the page's own expressions name). Sample snippet (entries of the current run's `index.html`):

```javascript
const GL_BINARY_MAP = {
    "AnchorPeano": {
        "signature": "(AnchorPeano[x1,x2,x3,x4,x5,x6])",
        "mpl": "(&(NaturalNumbers[x1,x2,x3,x4,x5])(in2[x2,x6,x3]))"
    },
    "NaturalNumbers": {
        "signature": "(NaturalNumbers[x1,x2,x3,x4,x5])",
        "mpl": "(&(in[x2,x1])(&(fXY[x3,x1,x1])(&(implication4[x1,x2,x3])(&(implication5[x1,x3])(...)))))"
    },
    "existence0": {"signature": "(existence0[x1,x2,x3])", "mpl": "!(>[y1](in[y1,x1])!(in2[x2,y1,x3]))"},
    ...
}
```

Body — theorems in processed theorem-list order, each entry linking to its chapter page and induction parts where applicable.

A `processText(input)` JavaScript function (embedded in every generated page) pretty-prints MPL expressions with indentation on click, so an inline expression like `(&(NaturalNumbers[...])(in2[...]))` expands to a multi-line indented form.

---

## Lean twin pages — `chapter<N>_lean.html`

A run with a Lean toolchain leaves each branch's Lean export inside its own main book:
`<out_dir>/lean_export/` (`tree_books.lean_folder`; written by `python/proof_export/live.py`,
`write_main_export`, in the branch's finalization; `tree_books.write_book` empties the book folder while preserving `lean_export/` and `incubator/`). [`lean_pages.py`](../../../python/lean_pages.py) reads it —
`load_lean_export(out_dir, proc_dir)` takes every corpus whose certificate
was built from exactly this graph (its `source.theorem_list_sha256` equals the
hash of `<proc_dir>/global_theorem_list.txt`; an export folder can also hold
corpora of other graphs, whose indices would otherwise collide),
reads the named folder (`folder`; a book part passes its branch's), verifies the green `kernel_check.log` (or running command without exit code while the kernel check is still running;
[D-540](../40_decisions.md#d-540)), reads each corpus's `certificate["source"]["theorem_list_sha256"]` without decoding its multi-megabyte theorem array (`_read_certificate_theorem_list_sha256`), indexes each matching `.lean` module's declarations in one pass (`_index_module_declarations`, prefix lookup on underscore boundaries), and slices every theorem's declarations (`_ModuleIndex.slice`, same public API via `slice_theorem_source`) out of the module. Every exported chapter
gets `chapter<N>_lean.html` (N the page's book chapter number) in the chapter style: the theorem statement and
readable caption, a card (Lean identifier, method, chapters with row-fact
counts, toolchain), links to the raw module, certificate, manifest and
kernel-check log, and the highlighted source (`highlight_lean`: single-pass HTML escaping plus comment/keyword highlighting). The chapter page's navigation gains
`Lean 4 proof`, the index entry a `[Lean 4]` link and the index a one-line
export summary per branch (`render_index_summary(export, branch)`: "Lean 4 export of
branch <tip>"). A chapter links the export of the branch its section was drawn from. Without an export (no toolchain) none of this appears —
[`lean_pages.py`](../../../python/lean_pages.py) (`load_lean_export`) returns None and every hook renders the empty string.
Regression: `tests/test_lean_pages.py`.

## Page structure — `chapter<N>.html`

Head — includes title (the theorem's MPL expression + a human-readable caption). Sample:

```html
<title>(>[N,0,s](AnchorPeano[N,0,s,+,*,1])(>[v1](in[v1,N])(>[]!(=[v1,0])(existence2[N,v1,s]))))</title>
<title>from v1 ∈ N, v1 ≠ 0 follows (existence2[N,v1,s])</title>
```

Two `<title>` tags — the second is the human-readable form. The MPL in the first gets rendered in the tab, the readable caption shows in the page header.

Body — layout:

- **Header card** — theorem expression (clickable to re-expand), theorem metadata (method, anchor, induction variable if any). In a run's book the line `Section <batch>` (`.chapter-section`, linking `index.html#section-<batch>`) follows the readable title, and Previous / Next follow the book's numbering across the tree (chapter N-1 and N+1, whichever branch drew it). Theorem expression spans carry `data-parts` so right-click surfaces the GL binary expansion.
- **Proof steps** — one per chapter-file row, except imports (cited theorems) and repeats (see [Repeated common notation](#repeated-common-notation)). Each step is a `proof-line` `<div>` containing:
 - `step-badge` — global step index in the form `(K/M)` where `M` is the **chapter-wide common total** across the main stack and every subproof. Replaces the prior per-section badging — a row's badge is its position in the chapter as a whole, not within its enclosing scope.
 - Each badge wraps in an `<a class='step-badge-link' href='#cNsXm-entryK'>` permalink so any single step can be deep-linked.
 - `proof-line-content` — the derived expression + the rule citation + any referenced premises.
 - Dep-glow highlighting — dependency links glow on hover to visually trace the justification chain.
 - Ingredient links resolve dependencies by `(expression, namespace)` tuple, not by expression alone (commit — fixes wrong-target on or-convergence rows where the same expression exists in multiple branch scopes).
 - Ingredient links use the exact `(expression, namespace)` row anchor when available; entering a collapsed card opens its ancestors before scrolling to that row.
 - Subproof cards for nested reasoning. Each card has its own collapsed/expanded state, plus a chapter-level expand/collapse-all control. Card expansion is also auto-triggered when a same-page link points inside the card.
- **Goal-alias meta-line** — every proof section (main stack, OR-introduction subproof, OR-elimination branch, nested subproof) carries a meta-line of the form `Goal alias: <expr> (<ns>)` showing the inner-most theorem head the section is trying to derive (commit; resolves it to the inner-most head rather than the full implication; makes the namespace tag dead text). The induction-method `variable typing` subsection's goal alias uses `(in[v,N])`.
- **Subproof title explanations** — under each subproof title, a textual gloss explains what the subproof is doing:
 - **General-implication subproofs**: list each premise, show the head, name the implication being emitted, with the symbolic clause shown in **sequent shorthand `A, B ⊢ C`** rather than as a tautology.
 - **OR-introduction / OR-elimination subproofs**: textual explanation + symbolic `A ∨ B` example + the `or<N>`'s full MPL expansion in brackets.
- **Legacy readable captions (unsupported books)** — a grey line (`.readable-grey`) inside each row's content column, directly under the row it explains: `RULE: … APPLIED: …` under an implication row, `… REFORMULATED FROM: …` under a reformulation row, `READS: …` under every other row whose expression is not a plain relation. See [Readable captions](#readable-captions).
- **Used-by panel** — opt-in side panel showing every step that depends on the current step.
- **Achieved-goal highlight** — the **last** non-theorem display row matching the goal-alias is rendered in gold (`.goal-highlight`); the prior generator highlighted the first match, which under multi-derivation chapters pointed at a row that wasn't the actual conclusion.
- **Subproof step ordering** matches the main proof body (earliest → latest); previously some subproofs rendered in reverse-discovery order.
- **Line-wrap toggle** — long expressions wrap rather than overflow.
- **Chapter statistics** — at the bottom: step counts, tag breakdown.

Step tags link to the corresponding `tags.html` section. Cited theorems link to their chapter page. Named expressions in-place-expand via the `GL_BINARY_MAP` + `processText`.

### Namespace tags — display only, unclickable

Every `(<ns>)` validity tag in a proof line is **non-interactive display text**, rendered as `<span class="validity-tag">…</span>` with no click handler and no jump target ([`generate_full_proof_graph.py::_format_validity_tag`](../../../python/generate_full_proof_graph.py)). The `namespace_anchor_map` parameter is accepted for call-site compatibility but intentionally ignored — the prior subproof-cross-link path turned non-`main` namespaces into `<a class="ns-jump">` links, which were removed because they produced jump destinations that were sometimes confusing for readers (every cell carries a `(ns)` tag, so the screen filled with hyperlinks).

The user reading a chapter inspects the namespace label as a scope annotation, not as a navigation target. Subproof cards are still independently navigable via their headers; `(<ns>)` tags do not duplicate that navigation.

A nested namespace is one long token without spaces. `_format_validity_tag` puts a line-break opportunity (`<wbr>`) before each `_boundary_` segment and the label's style allows wrapping within the row width (`white-space: normal; max-width: 100%`), so a label too long for a deeply nested card continues on the next line at a segment boundary instead of scrolling the page sideways; a segment itself never breaks. Labels that fit stay on one line.

**Truthfulness by construction (post `D-56`).** Chapter rows are emitted at the lifted (closest-to-`main`-with-origin) validity by `proof/proof_reconstructor.cpp::buildStack` — see [`10_pipeline/04_prover.md`](04_prover.md#buildstack-chapter-walker-d-51-algorithm--lifting-per-d-56). Every `(<ns>)` label therefore names the scope where the derivation actually lives. Pre-lifting, a tag could name a deep boundary scope while the origin actually lived at `main` (a falsified label); post-lifting, the label is honest.

### External-theorem links and orphan handling

Theorem citations split into three styles depending on resolution:

- **Same-batch internal** (mint green): the cited theorem has a chapter in this branch book (`files/runs/<run>/books/<tip>/`). Standard same-tab link, no decoration.
- **Cross-batch external** (lavender, `↗` superscript, opens in new tab): the cited theorem is registered in this pipeline's `external_theorems.txt` AND a sibling pipeline (e.g. main-pipeline citing incubator output, or vice versa) has a chapter for it. Resolved via `sibling_graphs` parameter passed into `generate_proof_graph_pages` (`run_modes.py` plumbs main + incubator dirs in both directions)..
- **Orphan external** (lavender, dashed underline, no `↗`, `cursor: help`): registered as external in this pipeline but no chapter exists locally or in any sibling. Right-click reveals a popup with the explanation `"This theorem is external — registered for this pipeline but no chapter exists here or in any sibling pipeline."` Commit.

The legend (`tags.html`) covers all three styles. The legend itself was rearranged into a 3×3 grid with parenthesised `(Namespace)` labels.

The cross-batch / orphan distinction is computed at HTML-generation time by:

1. Reading `external_theorems.txt` from this pipeline (registers what this pipeline calls external).
2. For each sibling in `sibling_graphs`, reading the sibling's processed-graph dir to find its chapter list.
3. Matching cited expressions via `_resolve_theorem_target` against this pipeline's chapters first, then sibling chapters, then orphan-marking the rest.

---

## Rendering helpers — the key functions

(Selected — the full list is long; these are the highest-leverage.)

| Function | File | Role |
|---|---|---|
| `_alpha_normalize_theorem_expr` | [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) | Canonical α-rename for theorem-expression comparison. |
| `_resolve_theorem_target` | [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) | Given a theorem expression, find its chapter target (URL fragment). |
| (w-rename — none here) | — | The HTML generator no longer carries its own w-rename helper. The processed proof graph already renders bound vars whose raw form was `\d+` as `w<N>` / `W<N>` (per-cell counter, see [`06_process_proof_graph.md` §Pass 2](06_process_proof_graph.md#pass-2-ww-rename-of-bound-vars-whose-raw-form-is-d)) AND renders cited theorem-anchor implications' non-anchor inner bvars in `w / W` form via case-preserving letter swap (see [`06_process_proof_graph.md` §Pass 3](06_process_proof_graph.md#pass-3-vw-rename-of-cited-theorem-anchor-implications)). HEAD cells (column 0) and `global_theorem_list.txt` keep `v / V`. The generator renders cells as-is. |
| `_strip_i_prefix` | [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) | Strip `i`-prefix from constants (`i0 → 0`, `i1 → 1`) for readability. |
| `_row_caption_html` / `_readable_theorem` | [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) | The grey caption of a chapter row / of a theorem (heading, index, Lean twin page, tab title), through the graph's `visu_helpers.ReadableForm`. |
| `_format_validity_tag` | [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) | Render a validity-name scope marker. |
| `format_stack_entries` | [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) | Top-level formatter for a chapter's stack of proof lines. |
| `wrap_clickable` | [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) | Make an expression clickable (JavaScript expansion handler). |
| `_diff_highlight_html` | [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) | Render a diff between two expressions with `.arg-changed` spans — used to highlight what changed in an `equality1` or `multiplied from` step. |
| `rename_expr_peano` / `rename_expr_gauss` | [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) / [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) | Per-anchor display renaming (e.g. `i0 → 0`, `i1 → 1`, `i2 → 2`). |
| `infer_anchor_kind_from_theorem` | [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) | Determine anchor type from a theorem expression (used to pick the right rename function). |
| `build_anchor_symbol_replacement_map` | [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) | Build the map of anchor-slot names to display strings for a given anchor application. |

---

## Readable captions

The suppression rules in this section describe the retained compatibility renderer for unsupported books. Supported-book common notation is complete per displayed row, as described below.

The grey lines translate MPL into mathematical notation; the legend entry "Readable version" links to the notation key at the top of `tags.html` (`_READABLE_NOTATION_HTML`). [`visu_helpers.py`](../../../python/visu_helpers.py) builds them in `ReadableForm`, created once per graph by `_generate_proof_graph_pages` from the graph's GL binaries (`load_compiled_definitions`) and the anchor slot names of the visualizer configuration (`_anchor_signatures`). Every caption has an HTML spelling and a plain Unicode spelling (browser-tab title).

| Where | Caption | Method |
|---|---|---|
| Chapter heading, index entry, Lean twin page, tab title | the theorem | `ReadableForm.theorem` (via `_readable_theorem`) |
| Implication row | `RULE: <rule>`, a second line `APPLIED WITH: w1 = v4, …`, and `READS: <derived>` when the derived expression is not a plain relation | `ReadableForm.rule_application`, `ReadableForm.reading` |
| `reformulated from` / `incubator back reformulation` row | `<statement> REFORMULATED FROM: <source>` (`BACK-REFORMULATED FROM:`) | `ReadableForm.reformulation` |
| Any other row | `READS: <expression>`, omitted for a plain relation (`in`, `=`, `in2`, `in3`, orders, their negations) and anchors, and for an `expansion` row that would repeat the reading of its source or unfolds an anchor or `NaturalNumbers` | `ReadableForm.reading` |
| Subproof card | `PROVES: <implication>` (implication subproof), `ASSERTS: <disjunct> OF: <or>` (OR introduction), `CASE: <disjunct> OF: <or>` (OR elimination); the goal-alias line gets the goal's reading | `_subproof_title_reading`, `ReadableForm.formula` |

`_row_caption_html` places a row caption inside the row's `proof-line-content`, under the row it explains.

**Variable names.** The processed graph names variables by their slots' letters ([`06_process_proof_graph.md`](06_process_proof_graph.md), *Book names*), and the pages show those names: `display_token` spells a name of the books (`_BOOK_NAME`: a letter, the bound mark, a subscript index) with its letter, a displayed hat for the stored bound mark, and the index as an index (HTML `sub`; `â₁`). A copy (`a_copy`, `i1_copy`) carries a superscript c after the whole symbol (`aᶜ`, `1ᶜ`; HTML `sup.rf-copy`), one c per `_copy` suffix. A variable bound inside an implication cannot be copied; `display_token` asserts on a copy suffix on a bound name, so the hat and superscript c never combine. This is shared common-notation spelling for proof books, titles and editor previews; stored MPL names, proof identities and the verifier/Lean inputs retain their existing encoding. The bound variables a caption mints for an expanded compiled name (`_Caption.fresh`, formerly `y<k>` / `Y<k>`) are named the same way: they take the letters of the first slot of the expansion that gives some (`ReadableForm._prefer_letters`; `slot_letters` from `ConfigVisu.json`'s `preferred_names`, `reading_letters`; a compiled name's slot through its definition, `preferred_names.inherited_letters`; the slots of `in` and `=` last), then the first letter of the list, with the bound mark, that no name of the captioned expressions and no earlier fresh name holds, then the list again with index 1 (`_Caption.token`, `_names_in`). There is no default letter: a fresh name no slot names stops the page (asserted), as a variable no slot names stops the processing. No processing name reaches a page: `read_stack` and `read_theorem_list` stop on one (`preferred_names.PROCESSING_NAME_IN_TEXT`); `display_token` still spells an indexed `v`/`w` token with its index, for the MPL editor's previews, which show a folder's own parameter names. **Marks on the page.** The page's math font (Palatino where Newsreader is absent) places no combining mark: it drew the tilde beside and into a capital letter. A marked letter is therefore set in a font that places marks (`_html_marks`, class `rf-acc`: Cambria Math, Cambria, STIX Two Text) and keeps its displayed hat, so common notation copies as written. Literal marked digits use `rf-acc-digit` and `data-acc`; copies of anchor numerals instead use the same superscript c as other copies. The monospace MPL lines place marks correctly and stay unchanged. Row keys and anchors compare expressions as they are written, whitespace aside (`_norm_expr` and the page's other key normalizations): case separates `p` from `P` and `n` from `N`.

**Notation.** Expressions are parsed by the strict parser of [`python/proof_export/mpl.py`](../../proof_export/mpl.py). **Every MPL reads through its notation** ([D-616](../40_decisions.md#d-616); maintainer, 2026-11-01: "Proof books must use MPL latex forms"): the common-notation template its MPL folder's `interfaces.json` gives it ([`04_configs.md`](../04_configs.md#runs-mpl-folders-and-the-run-configurator), *Notation*), which the run's compile copies into `ConfigVisu.json` (`notation`) and `generate_full_proof_graph._notations` hands to `ReadableForm` (`visu_helpers.reading_notations`); the atomic MPLs read as `notation_template.ATOMIC_NOTATIONS` (`in2[a,b,f]` → `f(a) = b`, `in3[a,b,c,op]` → `a + b = c` / `a · b = c`, another operation slot `op(a, b) = c`). `ReadableForm._atom` picks the reading (by a slot's value where the notation reads by one: `preorder` on `+` ≤, on `*` ∣; fold on `*` ∏, on `+` ∑, otherwise `fold(…)`) and lays its template out (`_read`, `_piece`): a line break `\\` sets the continuation as an indented line in the structured book (`_continued_lines`); a reading that opens with ∀, ∃ or ∄ keeps its binder up to the first `:` on one line (`_template_binder`); ∧ outside brackets separates parts, each one no-break unit (`rf-nb`), joined by `_conjunction` (in the structured book one under the other, in brackets); `\mbox{…}` is a unit that never breaks (`rf-unit`), `f|_{…}` a restriction, `\prod` / `\sum` with bounds the stacked large operator over the operand after it (`_big_body`: the identity `id` applied to the index reads as the index, as a fold of the identity does). Operands (slots, letters, digits, `f(x)`) joined by `+`, `\cdot`, `\operatorname{div}`, `\bmod` or a slot between two operands build terms (`_side`, `_operation_tree`), so `_Caption.term` gives a substituted argument its parentheses (`∃ m, n ∈ ℕ: (v₁ + v₂) · m = v₁ · n ± 1`); a slot superscript right after an operand (`{a}^{{n}}`, `notation_template.SlotScript`) makes it a power term (`_Power`, spelled by `_Spelling.power`): a compound base is parenthesized (`(x + y)ⁿ`), the exponent is the slot's substituted argument, set in `sup` in HTML and in Unicode superscript forms in text, else after `^` (`a^m`, `a^(s(n))`); a term beside `\text{…}` words is a word of the sentence and a compound one is parenthesized (`(v₁ + v₂) is prime`, `_word`); in HTML a word of `\text{…}` with a hyphen between two letters or digits is one unit (`rf-unit`, `_Spelling.words`), so no line breaks after its hyphen (`ripple-carry`). Strength: a binder makes the reading quantified, several lines or parts a conjunction, a `f: X → Y` statement a type (parenthesized inside ∧ / ∨), every other reading a relation. A negated atom reads through the notation's `negated` template, otherwise as ¬(…), a one-part reading keeping the sign in its unit. A notation may write letters of its own (`∃ m, n ∈ ℕ`, `p_k`, the index of `\prod`); where such a letter is the letter of a variable of the same caption (`_Caption.avoided_letters`: the names of the captioned expressions and the letter each fresh name of the caption shows, or, before it is shown, would take now; the other letters of a fresh name's list stay free), `_read` keeps the letter and numbers it with the smallest index that no token of the caption holds, the index as an index after an operand and as digits inside a script (`_reading_letter_map`, `_renamed_template`): `(bez1[N,+,*,i1,n,m])` reads `∃ m₁, n₁ ∈ ℕ: n · m₁ = m · n₁ ± 1` ([D-669](../40_decisions.md#d-669)). **A named definition is never unfolded.** Only the numbered compiled names expand from their binary entry: `and<N>` → `∧`, `or<N>` → `∨`, `existence<N>` → `∃ x̃ ∈ S: …`, `implication<N>` → `∀ …: … ⇒ …`; the expansion stops at every named definition it meets, which reads through its template. Their bound digits get fresh names `y<k>` (element positions, `_ELEMENT_SLOTS`) / `Y<k>` (sets, functions), numbered in order of display; a compiled theorem (`implication<N>[]` whose first element is an anchor) gives the anchor slots their canonical names. `∀ x, y: F(x) = y ⇒ G(x) = y` reads `F ⊆ G` (`_inclusion`; negated `F ⊈ G`). Tokens: `i<k>` → `k`, `N` → ℕ, `*` → `·`, indices as subscripts, `_copy` → a superscript c after the complete symbol; changeable/bound variables carry a hat and cannot be copied (`display_token`). A negated existence reads `∄`; a negated conjunction of negations is a disjunction; nested disjunctions are flattened. A large operator gets enlarged parentheses only when something follows it (`(∏ V(i)) · x`, but `2 · ∑ i`). In HTML every relation is a no-break unit (`rf-nb`), so a caption wraps only between premises, connectives and keywords.

**Substitution (theorem and rule captions).** A chain reads `from C1, C2 follows H` after simplification: a bound variable that a positive premise defines is replaced by its value everywhere and that premise disappears, when the value says everything the premise said (`_substitutable`): values of the anchor operations `s`, `+`, `·` always; `F(x)` for any other relation (a sequence, `id`, a set variable) only when another premise restricts `x` (`_restricted`), since "∀ x: F(x) = …" would claim F defined everywhere; a fold only when its function is `id` or another premise mentions it (its sequence statement); quotient and remainder never (`a div d` presupposes `d ≠ 0`). A variable typed `y ∈ ℕ` by a premise stays a variable, and a definition stays a premise when another atom states a value of the same application (`_same_application`: `s(w1) = w2` beside `s(w1) = w1`). So `v1 + v2 = v3 ⇒ v2 + v1 = v3` reads `v1 + v2 = v2 + v1`, the F3 product step reads `from V1: [0, s(v1)] → ℕ follows (∏_{i=0}^{v1} V1(i)) · V1(s(v1)) = ∏_{i=0}^{s(v1)} V1(i)`, and `v1 mod v2 = v3 ∧ v2 ∣ v1 ⇒ v3 = 0` keeps its premise. A definition is further kept only when it is acyclic, its value differs from every other kept definition, its variable is used elsewhere (otherwise the premise still states a domain condition), the variable is not used only as a typed element, and no other atom becomes `E = E`; occurrences are read with compiled names expanded. A later premise defining the same variable stays as an equation. When the head's own result is substituted, the given form stands left: `value = head value`. A nested implication reads `∀ y ∈ S: … ⇒ …`, typing folded into the quantifier when every quantified variable has one; substitutions of the enclosing caption stay in force inside it. Binders form one flat set, as in the verifier; since [D-461](../40_decisions.md#d-461) no proof-graph cell binds a name twice. Reformulation captions render both forms without substitution, so the change of form stays visible.

**Inline application links.** `complete_caption` passes the reader's existing scoped citation destinations to `ReadableForm.rule_application`: the rule formula links to its cited source, and actual premise formulas appear beside the substitution equalities with their own links in mixed mode. The applied-premise list is hidden in common-notation-only mode. The original numbered citations on the right remain unchanged. Destinations follow the stored citation order, including when rule matching uses a different premise order; the caption cache includes the destinations so identical expressions from different scopes cannot reuse another scope's links. A registered external source without a proof page remains plain text. Formula links enclose the complete rendered formula, with the same purple hover background for local and other-chapter destinations; rule and premise links have no dotted underline.

**Human-style rule instantiation.** The rule and its firing result share one simplified mathematical head. `rule_application` renders that head once in rule variables and once with a binding-aware `_Caption`; `_bind_term` instantiates operands, functions, operator slots and fold slots once, with capture-free naming and precedence determined after binding. This applies to every head shape, not just an operator's output slot: equalities, named relations, order, negation, existence and compound heads use the same route. Temporary variables eliminated in the rule never reappear as output aliases. APPLIED WITH names only visible rule variables whose values change; a necessary variable remains explicit rather than silently disappearing. An applied inclusion uses its pointwise form `F(x) = y ⇒ G(x) = y`; theorem references may still use `F ⊆ G`. The chapter 247 examples read `rec + s(0) = s(rec + 0)` and `P = f ∪ {s(y₂) ↦ P(s(y₂))}`. Duplicate detection compares the same displayed result, including a rule-instantiated result, rather than an independently rendered stored expression. Formal proof rows, scopes and certificates are unchanged; citations of a repeated reading continue to name its earlier displayed row.

**Applied part.** `rule_application` matches the row against its rule (`_rule_binding` over `_match_rule`: the verifier's implication-check semantics, every name bound anywhere in the rule mapping consistently, the anchor premise included) and lists, on its own line, the instantiation of the rule's chain variables that remain in the rule's rendering and change name (`w2 = v7, w4 = v1`), so the rule as shown turns into the row by renaming; variables substituted away are left out, and a rule with nothing to instantiate shows no substitution equalities. In mixed mode its actual premise formulas remain visible beside them or on their own line; common-only mode hides that list.

**Failure contract.** No fallbacks (Rule 19): an unparsable expression, a compiled name without its binary entry, an anchor without configured slot names, an MPL without a notation (even when the GL binaries hold its body), an atom with another argument count than its MPL's slots (`ReadableForm._check_arity`, also for plain relations that get no caption), an atom whose notation reads by a slot and has no reading for its value, a compiled-name arity mismatch, or an implication row whose premises do not instantiate its rule asserts. Captions are presentation only; the verifier reads `processed_proof_graph/` and never the HTML. Regression: `tests/test_readable_form.py` (renderer and generator hooks), `tests/test_html_readable_symbols.py` (order glyphs), `tests/test_fold_completion.py` (sums and products).

**Review.** An independent browser review of the v0.12.0 re-render (screenshots, about 150 grey lines checked against their rows) found no wrong operation, direction, bound or negation and no raw MPL; its findings — inclusions read as equations, tautological uniqueness rules, a vanished `mod` premise, typed compound terms, the prime copy mark, misaligned RULE / APPLIED halves, breaks inside formulas, repeated readings, missing subproof readings and notation key, caption weight — drove the rules above.

---

## The embedded `GL_BINARY_MAP`

Every generated page embeds the compiled-expression definitions its own expressions name — the data required to render an expansion when the user right-clicks a named expression ([D-538](../40_decisions.md#d-538)). Source: `files/runs/main/GL_binaries/GL_binary_shared.json`, the run's shared registry, which holds every non-atomic entry of every batch (`visu_helpers.read_shared_definition_registry`, read by `build_gl_binary_map` and by `visu_helpers.load_compiled_definitions` for the grey captions).

The popup expands only the names listed in the clicked expression's `data-parts` attribute, so `generate_full_proof_graph.embed_page_definitions` collects the names of the page's `data-parts` attributes and replaces the popup script's single marker with those entries in name order. A page carries about 45 entries (≈6 KB) instead of all 3,349 (691 KB); every page stays self-contained and works offline without a sibling file.

---

## Weaknesses

### Known & tracked

- **HTML export is first-class output** (per the project conventions). Any change that degrades the HTML — visually or in clickable-link correctness — is customer-facing. Renderer unit tests and the generated-book headless browser suite (`.scripts/html_browser_tests.py`) check HTML structure, navigation, notation switching and layout; they do not certify the mathematical completeness of captions alone.

### Suspected fragility

- **No standalone caption-semantic certificate.** Complete generated-HTML audits check row order, scope ancestry, citation direction and link targets, and caption rendering has unit tests. These checks do not establish that the grey text alone contains a complete proof or that every displayed mathematical abbreviation has the exact source meaning. Every displayed formal row receives common-notation rendering. A caption-only proof requires a separate semantic and completeness contract; visual readability also needs reader-facing evaluation.
- **What the notations do not carry stays code.** The values substituted for a defined result are built by `_output_definition` for `in2`, `in3`, `fold`, `quotient` and `remainder` only (`f(a)`, `a + b`, `∑` / `∏` with stacked bounds or `fold(…)`, `a div d`, `a mod d`), not read from their notations, so a changed notation of one of them changes its atom's reading but not its substituted values; a new MPL's bound digits in a compiled definition name elements only when `_ELEMENT_SLOTS` lists its element positions. A notation reads by one slot: fold reads by its operation alone, so a fold over another successor or addition (none occurs in the runs) would read as a sum or product, while its substituted value keeps the explicit `fold(…)` of `_fold_value`.
- **Substitution presupposes definedness heuristically.** A value `F(x)` of a non-total relation is substituted when another premise mentions `x` (a typing, an order, a sequence statement); that premise need not prove `x` in the domain of F, so a reader still takes `F(x)` as defined. The rule removes the unrestricted cases (inclusions, appended sequences, `id`), not every partial one.
- **Fresh names index across a caption.** A letter's index counts on across independent conjuncts (`x̃₃ … x̃₆`), where restarting per conjunct would read shorter.
- **Graphs older than the binder fix rebind names.** The v0.12.0 incubator graph has 3,515 cells (1,524 `multiplied from` copies and the 1,991 implication rows citing them) that rebind a name an enclosing binder binds ([D-461](../40_decisions.md#d-461)). Captions read a chain's binders as one set, as the prover does, so such a cell reads as the instance GL applied; new graphs carry none ([I-290](../30_invariants.md#i-290)).
- **Theme follows the operating system.** The day or night side is chosen by `prefers-color-scheme`; a page has no switch of its own, and an embedding page (the website's proof windows) cannot force one side.

### Not exercised by tests

- **Per-tag rendering correctness.** Each tag has a specific `format_stack_entries` branch — 30 tag descriptions in `tag_descriptions.json` (post-) plus the meta-tags from the verifier registry that don't surface as row tags. A regression in one (e.g. `or disintegration` — which has nested branch blocks) would only be caught by looking at the relevant chapter.
- **Cross-links.** When a chapter cites another theorem, the link target is computed from the theorem's expression. A rename drift (in either the processor or the generator) could produce dead links. Complete generated-HTML artifact audits check link destinations and local citation direction; interactive browser acceptance separately checks navigation.
- **Matryoshka subproof nesting.** `_render_subproof_card` recurses through `nested_subproofs`. `tests/test_proof_hierarchy.py` directly checks nested card placement, preserved identifiers, continuous numbering and rejection of noncontiguous scopes. Full artifact audits compare actual HTML row order and card ancestry with the processed artifact and every certificate edge.

---

## Matryoshka subproof structure (D-37)

Sub-proofs nest arbitrarily deep. The renderer detects nesting purely from primary namespace ancestry: a row at namespace `A_boundary_<X>` is a child of the scope at namespace `A`. No tag-level marker is required — `validity name` rows provide rich titles when present, but OR-branch sub-subproofs (introduced by `or branch proven` / `or disintegration` rows) are detected via the namespace pattern alone.

Two functions:

- `_partition_stack_subproofs(stack, scope_ns)` at [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) — recursive. Returns `(own_rows, subproofs)` where each subproof has a `nested_subproofs` field (the recursive structure).
- `_render_subproof_card(sp, prefix, depth)` at [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) — also recursive. Renders one card. Main-book bodies interleave rows and nested cards according to processed order; other books retain rows followed by child cards.

Title inference for a child scope `child_ns` under parent `parent_ns`:

1. **Validity-name lookup.** Scan parent-scope rows for `validity name` rows whose `row[4] == child_ns`. If found, the row's `row[0]` is the implication expression (used as title) and `row[3]` is the goal alias.
2. **`_orint_` payload pattern.** If the child payload matches `orint_(<OR>[…])_((<disjunct>))`, render as "OR-introduction subproof — branch where `<disjunct>` is asserted (of OR `(<OR>[…])`)".
3. **`_ordis_` payload pattern.** If the child payload matches `ordis_(<OR>[…])_((<disjunct>))`, or `ordis_!(<name>[…])_((<disjunct>))` for a negated conjunction split as an integration premise ([D-460](../40_decisions.md#d-460)), render as "OR-elimination branch — case `<disjunct>` (of OR `(<OR>[…])`)".
4. **Fallback.** Use the raw payload as the title.

`<OR>` is recognized by its entity's category, never by its spelling: a name the run's shared registry lists with category `or` (`or_entity_names`, read once per render into `_or_entities_for_render`), a numbered `or<N>` or a configured disjunction such as the HWD gates `andGate`, `orGate`, `xorGate` ([D-821](../40_decisions.md#d-821)). An `_orint_` or `_ordis_` payload that names no such entity asserts, since the prover opens OR cases for category-or entities only ([I-245](../30_invariants.md#i-245)).

Per-depth CSS classes `.subproof-depth-1` through `.subproof-depth-5` differentiate nested cards visually (color shift + indent per level). Depth >5 falls through a CSS `:not` rule with a generic look.

Example: chapter `1209_single_chapter_proof.txt` (the FTA-rung-1 forward direction) renders as:
- 3 depth-1 cards (impl24, impl25, impl26 subproofs).
- 5 depth-2 cards nested inside their parents:
 - 2 `_ordis_` branches under impl24 (case-split of `(or2[i0,v2,i1])`).
 - 2 `_ordis_` branches under impl25 (case-split of `(or2[i0,v4,i1])`).
 - 1 `_orint_` subproof under impl26 (sub-implication for `(or2[i1,v5,i0])`).

All collapsed by default (the existing `.subproof-card.collapsed` toggle behaviour); each card opens independently on click.

---

## Open questions

- **OPEN-16 — RESOLVED.** Induction renders as **one HTML page per theorem**, not three. The generator aggregates the three source chapter files (`<N>_induction_typing.txt`, `<N+1>_check_zero.txt`, `<N+2>_check_induction_condition.txt`) into a single `chapter<M>.html` page with sub-sections. HTML page count therefore equals theorem count; induction contributes three source files and a single-chapter theorem contributes one.
- **OPEN-17 — RESOLVED.** No sitemap is generated by the HTML export. The pages do include `<meta name="robots" content="index, follow, noai, noimageai">` at [`generate_full_proof_graph.py`](../../../python/generate_full_proof_graph.py) — so crawl behaviour is controlled by meta-robots (allow search indexing; forbid AI training crawlers via `noai` and `noimageai`). Crawlers must reach chapter pages through the index link graph, not a sitemap. For bot-traffic control: the `noai`/`noimageai` directives block compliant crawlers (GPTBot, ClaudeBot, CCBot) but not scrapers disguised as humans — that needs Cloudflare-level control.

---

## See also

- [`10_pipeline/06_process_proof_graph.md`](06_process_proof_graph.md) — upstream producer.
- [`10_pipeline/08_verifier.md`](08_verifier.md) — consumes the same processed proof graph, independently.
- [`20_core_concepts/08_proof_tags.md`](../20_core_concepts/08_proof_tags.md) — tag definitions referenced by the generator's per-tag rendering branches.
- — HTML proof visualization is strategic priority.

## Reverse citation index

`generate_full_proof_graph.py` and `_build_used_by` index renamed theorem
identities once in source order. Each citation selects the first matching record
other than its own, retaining duplicate-identity and self-citation behavior while
avoiding a full theorem-list scan for every reference. Chapter numbers and all
rendered links remain unchanged.

The public `generate_proof_graph_pages` entry reads `GL_binary_shared.json` once per graph render (passing the registry to `build_gl_binary_map`, `visu_helpers.load_compiled_definitions`, and `or_entity_names`) and confines clickable-string and
parsed-chapter caches to one render via a context-local token. Chapter reads
return independent mutable rows; cached payloads are immutable tuples. Success,
exceptions, and nested calls restore the previous cache. Pure alpha-normalization,
index-prefix formatting, `_extract_expr_parts`, `_format_validity_tag`, and `_mpl_clickable_html` use bounded value caches. `proof_reader_html.render_reader_proof` invokes `proof_hierarchy.resolved_citations` once to derive both `edges` and `citation_sources`, and `resolved_citations` precomputes scoped row keys, alpha aliases, and reflexivity flags before resolving pending rows. `ReadableForm` caches parsed compiled-definition templates (`_parsed_compiled_entry`), pre-analyzed notation templates (`_analyze_template`, `_compile_piece`), `_rule_binding_cached`, token display (`_display_token_cached`), pure rule templates (`rule_tpl` vs `rule_tpl_taken`), pure popup hashes, and per-presentation-setting caption caches (`_presentation_caches`).
No link cache is retained across graphs.

## Single-chapter proof heading

The machine contract calls every non-induction one-chapter derivation a `single chapter proof` and stores it as `<N>_single_chapter_proof.txt`. The final HTML keeps the human proof depiction: it reads the processed chapter's first row, renders **Contradiction Proof** when that goal row is tagged `contradiction`, and renders **Direct Proof** otherwise. Later contradiction rows are dependency subproofs and never relabel the enclosing chapter.

### Fold values

`visu_helpers.py` and `_fold_value` interpret the eight-argument Fold signature. Ordinary successor traversal over an additive interval reads as a sum for additive accumulation and a product for multiplicative accumulation, from the lower to the upper bound, both included; the identity function reads as the index `i`, any other function as `f(i)`. The value substitutes into a containing expression (a product used as an operand gets enlarged parentheses). Other traversals or accumulation operations keep explicit `fold(…)` notation. The HTML spelling stacks the upper bound, the symbol and `i = lower` (`rf-big` classes).

## Proof-row link identities

Local proof links name only rows actually rendered by `format_stack_entries` in `generate_full_proof_graph.py`. Hidden theorem-import rows retain their cross-chapter theorem links and do not acquire nonexistent local targets; a hidden repeat links to the row it repeats ([Repeated common notation](#repeated-common-notation)). `render_stack_with_subproofs` includes the induction-part prefix in every nested subproof identifier, so separate parts of one theorem page cannot mint the same anchor. Proof rows remain unchanged. Main-book section placement follows the recursive processed order described below.


## Inline main-book subproof cards

`is_reader_theorem` in `proof_hierarchy.py` selects main and ordered incubator theorem anchors (`ORDERED_BOOK_ANCHORS`). The proof-section wrappers pass that selection to `render_stack_with_subproofs`. `_render_scope_contents` emits ordinary rows and complete child cards in the processed expanded order, recursively. Each child stays collapsed initially; expand/collapse-all acts on every card inside the main proof section. Existing cross-scope row links still open every collapsed ancestor.

`format_stack_entries` accepts preserved per-scope entry indices, the scope's selected goal highlight and its complete local anchor map when rendering fragments between child cards. The shared expanded line counter is not restarted at a card boundary. Goal labels describe targets and are not new proof steps. Main and incubator use the same recursive scope placement. The processed graph, verifier and connected Lean remain the mathematical source; the renderer introduces no new inference.



## Main-book operation blocks and common notation

`proof_reader_html.py`, `render_reader_proof`, renders the main Peano/Gauss/FTA book from the same `proof_reader.reader_plan` used for processed ordering. Integration, disintegration, firing-of-induction-hypothesis and scope cards nest in one tree. Each header names its goal, the disintegration source and products consumed outside the block, or the firing's result. OR headers distinguish their case from their actual goal. Original tags and proof rows remain inside; headers are never supplied to the verifier or Lean as inferences.

### Firing of the induction hypothesis

A firing is an `implication` row whose applied rule (its first citation) is a `recursion` row, the induction hypothesis of a step chapter. `proof_reader.py`, `hypothesis_firings`, finds its *instance values*: the free names of its premises and conclusion that neither the hypothesis nor an assumption on the firing's scope path contains (task formulation, recursion, premise element, case assumption, anchor handling). Those are the values the hypothesis is applied to; in I5's step they are the shortened sequences, their product and the second predecessor. A row introduces an instance value when the value is free in it and in none of the rows it cites; the *path rows* are the firing and every row on a dependency path from an introducing row to the firing ([D-671](../40_decisions.md#d-671)).

`firing_part` selects the units (rows, operation blocks, scope cards) of one scope that belong to the firing: every unit holding a path row, then, alternately to a fixed point, the units lying between selected units (the block stays contiguous, so its contraction cannot cycle) and the units whose results serve only the selection (`private_support`, the integration rule). Assumption rows, the hypothesis, cited theorems and `zoom in` rows never join. Steps from before the instance exists (general facts, the givens' unpacking) and steps after the firing stay outside. A firing without instance values gets the firing and the steps serving only it.

Scopes are never split. In the firing's own scope the block (`kind` `firing`, `goal` = `firing` = the firing row) ends with the firing; its header reads **Result:** and the firing's conclusion. Its preceding children, when nonempty, form a nested preparation block followed by the firing row, preserving their existing order. This makes the remaining preparation inside an OR case a distinct block: the outer preparation links to it, and its header and finishing markers link back to the preparation and steps that started each premise. Every enclosing scope on the way to main that holds a path step gets a preparation block (`kind` `preparation`, titled *Preparation of the induction hypothesis*, without `goal`), whose card holding the firing stays outside. `prepared_parts` records the firing's premises in citation order (`firing_premises`), those finished inside the block, and those only started there: completed outside from facts the block hands on, block rows cited by a row outside the block on which the premise rests. The preparation header (`preparation_header`) names them, "Prepares premise k of n — finished in this block" and "Contributes to premise k of n — started in this block, finished in block B at step C", and ends with "The hypothesis fires in block B at step N". The firing block's header adds one line per premise: where it is finished and which preparation started it with which steps (`firing_header`, `firing_links`, `finishing_block`). `prepared_marks` marks the finishing steps (solid border) and the handed-on steps (dashed border) on the steps and on the titles of the nested blocks holding them, so an unfolded block shows them among its own lines; a step hidden as a repeat is marked on the row it repeats, which lies in the same block (asserted), and "used at" follows hidden repeats to shown steps (`displayed_users`). In I5 the first premise (the first sequence without its last prime is a factorization of the quotient) is finished at main before the case split; the second is started there (m₁ is a value of Q, n₁ · m₁ = n, 1 ≤ m₁, …) and finished inside the successor case, where the hypothesis fires. A started step that common notation omits (a copy identity, such as a strong step's copy axiom `(=[rec,rec_copy])`; `common_proof_view.common_view_plan`) keeps its link in these lists where both notations are shown and is hidden with its comma where only common notation is shown (`step_list`, `common_list`, `data-common-omitted`); a clause, continuation line, nested-block marker or starter preparation naming such steps alone is hidden there as a whole. A premise, firing, receipt or first user is named through `common_step`, which asserts for a step common notation does not show ([D-822](../40_decisions.md#d-822)).

Integration and firing blocks of one scope form in one pass in `producers_first` order: an operation precedes the operations depending on it, independent ones follow their (namespace, expression) spelling rather than their row position. Processing (`order_main_hierarchies`, run last on the named rows) and the HTML see the same rows, with the same spelling, in different positions and therefore build the same tree; a premise integration nests inside the firing, a firing whose result only an integration uses nests inside that integration. See [I-374](../30_invariants.md#i-374).

`complete_caption` provides common notation under every displayed row, including plain relations and scope metadata. Its right citation column uses the exact dispositions returned by `proof_hierarchy.resolved_citations`, shared with the ordering graph. Common-notation citations target the exact retained proof row, opening every enclosing block needed to expose it. Formal MPL citations to externally used operation products retain their closed result-header destination; only enclosing ancestors open for those header links. Achieved MPL goals are orange and their common notation is bold.

Chapter-based part and block numbering adds one component per level. Common-notation mode hides MPL, namespace labels and the READS label, brightens mathematical text, and shows each row's (position/total) badge on the left in the same color. Independent numbered citations stay on the right. Mixed mode retains READS and the formal badge. `visu_helpers.ReadableForm`, `_chain`, lays out multiline HTML implications as indented premises, a large right arrow and the complete head; plain-text notation and unsupported legacy layouts retain their original spelling. Quantifiers and complete expressions remain present.

Block titles support mouse and keyboard activation with `aria-expanded`. Expand/collapse-all controls act within one physical proof section. Initial fragments, history navigation and later citation clicks reveal only the necessary ancestor cards. The section and chapter statistics display both collapsed main rows and total formal proof steps.

### Repeated common notation

A row whose expression reads in common notation exactly like a row shown before it in its own scope or an enclosing one is a *repeat* (`proof_reader.py`, `repeated_rows`; the reading is the text the page shows: `ReadableForm.formula` for an ordinary row and the instantiated result of `ReadableForm.rule_application` for an application). Typical repeats: the unfolding of a numbered compiled name right after the row stating the name (`expansion` after `disintegration`), since common notation unfolds numbered names anyway; a fact restated in a nested scope (`zoom in`, a case assumption already known outside). `render_reader_proof` shows only the earlier row: a repeat gets no line, number or anchor of its own, and every citation of it carries the earlier row's number and anchor (`numbers` and `anchors` alias it); a formal citation of a block's product keeps the closed block header as its destination. Rows of sibling scopes never stand in for each other, integration targets (TO PROVE) and imports take no part, and a block left without a shown row is not drawn (`displayed`). Badge totals and main rows count shown rows; `data-proof-steps` still counts every formal row, and the processed graph, the verifier and Lean keep every row. A row reaching a goal concludes its scope and is always shown, even when it reads like an earlier row (the equality rewrite of a known fact into the goal's spelling, when the rewritten argument is hidden by the notation, such as the anchor's zero slot in an induction base case); it is never a repeat (asserted). See [D-672](../40_decisions.md#d-672) and [I-375](../30_invariants.md#i-375).

### Browser tests

Every HTML-affecting change must pass `.scripts/html_browser_tests.py` (AGENTS.md, *Proof HTML browser tests*), which the release preparation runs through the shared queue as a test step after its full run (Rule 47; a landing on `main` does not run it). It serves the book on localhost, drives headless Chrome over the DevTools protocol with real mouse and keyboard input (`.scripts/html_browser_cdp.py`, every click hit-tested), selects its examples from the book's own markers (proof-step counts, block kinds, citations) and checks the cases of [html_browser_acceptance.md](../../testing/html_browser_acceptance.md) that a script can decide; `--list` prints which cases each test covers. A run of the 22 tests on run `main`'s two books takes about six minutes (343 s on 2026-11-21) and writes `report.json` and screenshots under . Structural Python unit tests of the generator remain separate.

### Common-notation assurance boundary

Formal acceptance applies to the retained processed graph. The notation renderer is tested for expression preservation and reviewed visually; these checks do not constitute an independent formal proof of the grey prose's semantic completeness. Reader headers summarize actual certified operations and never replace their evidence.


The index and chapter pages share `proof_reader_html.notation_toggle_html`, a bold, bordered checkbox callout inviting the reader into common-notation mode. Index theorem captions remain direct chapter links when MPL is hidden. Citation links appear to the right of each common-notation line: a step of the same proof reads as its number in the notation shown (next paragraphs), an axiom of the axioms card as `(axiom 2)` in common notation, a theorem as the chapter that proves it, `(chapter 12)` (`proof_reader_html.py`, `theorem_citation_label`; a theorem page is always `chapter<N>.html`, and a theorem without a page in the book has no link). Disintegration headers use the label **Products of disintegration used in proof**; their selection remains the products used outside the block.


Multiline implication parentheses use paired vector fences sized to the complete formula height in visu_helpers._Spelling.parentheses. Inline and plain-text parentheses retain their exact spelling; hidden literal fences preserve accessible reading.

Structured proof-book HTML recursively stacks every conjunction member and every disjunction alternative on its own indented line, the connective (∧, ∨) at the start of every line after the first (`ReadableForm._conjunction`, `_disjunction`, both through `_stacked`; maintainer, 2026-11-01: "we forgot one entry per line like for ands for OR expressions"). Nested implications retain a separate indented premise list, arrow and conclusion; explicit conjunction signs, quantifiers and full-height parentheses retain grouping. Plain-text notation and unsupported legacy rendering stay unchanged. See visu_helpers.py, ReadableForm._conjunction and ReadableForm._chain.

The notation preference is carried by the explicit common/mixed notation query parameter in book links. proof_reader_html.py, notation_preference_script, restores the checkbox and body mode, and preserves the choice through index, chapter, Lean and tag-page navigation, reloads and copied links without requiring shared storage for local files. Fragment identifiers and unrelated query fields remain unchanged; downloads and links outside the book are excluded. History restores the state encoded by each visited address. Every generated supported-book page includes the shared initialization script exactly once.

Implication layout uses content-sized flexible premise and conclusion groups; the arrow does not inherit an equally wide empty premise column. The premise group and the conclusion share the line two to one, each at most its natural width, and the conclusion moves below the premises only when their narrowest forms do not fit beside the arrow (`_READABLE_CAPTION_CSS` in `generate_full_proof_graph.py`). Formulas break only between words. At most 480 px wide, formula pieces may wrap between words, so each side claims at least its natural width or its share of the line (premises 40 %, conclusion 50 %, 6em at least) before it stays beside the arrow, and a common-notation formula takes the full row width below its badge. There the bracket columns (0.3em), the conjunction sign column (0.65em) and the conjunction indent (none) also narrow, since each level of a nested conjunction adds one of each and two bracket pairs: a six-level chain of existences, a bracket lemma's opened form, then fits 320 px (`READABLE_CAPTION_CSS` in `proof_theme.py`). A negation sign, a restriction bar with its subscript and the opening parenthesis before a large operator never part from their operands (`_Spelling.negation`, `_Spelling.restriction`, `_Spelling.big_parentheses` in `visu_helpers.py`). Index and chapter pages end with one viewport of tail space inside the body, so the last entries scroll under the floating header and a notation switch at the end keeps its reading position. Default index caption links inherit bold grey from their container and brighten in common-only mode. Induction index subentries and chapter headings use induction_part_numbers: the parent chapter plus .1 for typing, .2 for zero and .3 for induction. Physical filenames, source graph identifiers and fragment anchors stay stable.

The implication arrow and conclusion stretch to the full group height and center their contents vertically. A dedicated conclusion-content wrapper keeps the complete formula in one inline formatting context, preserving subscript/superscript placement inside the flex container. Premises remain a centered vertical list.

Structured common notation uses conjunction idempotence to display exact repeated parsed conjuncts once, including under negation and in implication premise lists. ReadableForm._display_parts compares complete formal syntax before name rendering or substitution; it never merges different formulas because their displayed strings coincide. Original MPL, citations, all proof rows, plain-text notation, GL/Lean inputs remain unchanged.

Operation names and explanatory From/Goal/Case/product labels have dedicated semantic spans and stronger color/weight, separate from normally weighted MPL formulas and independently emphasized achieved goals. The upper-right proof legend (`proof-legend mpl-only`) is visible in mixed mode and hidden in common-notation-only mode. The complete navigation/legend/notation header is sticky at the viewport top on main chapter pages; the index groups its navigation, title and control in the same floating container. A jump to a row or block header — a citation, a permalink, Back or Forward — opens its closed ancestors and places it below the floating header (`revealProofHash`, `placeBelowHeader` in `generate_full_proof_graph.py`); a link to the address's own fragment fires no `hashchange`, so the in-page click handler reveals and places its target the same way instead of leaving it to the browser's scroll, which would leave it under the header. Chapter Back and Forward buttons own an independent local-jump trail (`glChapterJumps` in the current browser history entry). A local link records its departure reading and viewport offset, opens its target and uses `replaceState`, so local jumps add no Chrome chapter-history entries. The buttons restore that reading, reopen its enclosing cards and disable unavailable directions; a new jump after Back drops the forward part of the trail. Leaving an entry, a button records the reading again by the line the entry names while that line still begins in view below the header (`chapterPosition` with the entry's line), else by the first line that begins there: a jump's destination, centred below the header, stays the line Forward returns to and emphasizes ([D-823](../40_decisions.md#d-823)). Chapter links keep normal browser navigation, and the per-entry trail survives reload and chapter-history traversal. On an explicit checkbox change after the toolbar reaches its sticky position, notation_preference_script captures the first reading line that begins below the floating header — a proof row, block header or index entry, or a common-notation line inside a row or block header, which both modes show — and restores that element's vertical offset after changing presentation (only when no line begins in view, the innermost line reaching below the header's lower edge serves). A line whose top lies behind the header would vanish behind it when the new mode shortens it; a tall header filling the screen still offers its inner lines. A switch back without scrolling in between keeps the same line, so a round trip returns to the starting view. Before the toolbar reaches its sticky position, changing notation keeps the document offset so the toolbar itself cannot move. It leaves disclosure state and proof identity intact; above the proof, when no reading item is visible, no scroll correction is needed.

Multiline premise lists and conjunction groups receive full-height matching parentheses. The shared formatter recognizes a complete already-enclosed outer group without confusing it with several adjacent enclosed expressions, so scope parentheses do not duplicate an existing pair. Plain-text and legacy rendering remain unchanged. Right-side citation groups use their intrinsic content width and shrink only when space is constrained; individual references never split. The navigation script measures the full floating toolbar after mode changes and window resizing, uses that height for proof-target clearance, and anchors reading position beneath its lower edge.

Disintegration headers present externally used products in two columns, Facts and Rules (`proof_reader_html.disintegration_product_columns`). Only a positive outer explicit MPL implication `(>[…]…)` is a rule; compact MPL names, negated implications and expressions containing nested implications remain facts in both notations. A compact product and its explicit rule form remain separate when both are used, even when their common readings coincide. Order is preserved within each category.

Witnesses used in proof is a two-column table: each actual witness name points to both halves of the existence that introduced it (`disintegration_witness_details`, `disintegration_witness_table`). A source `!(>[x] A B)` describes x by A and not B, cancelling the outer double negation when B is negative. The binder owning each name supplies its halves, including nested chains. Only names free in a retained projection are listed; unused and rebound names and positive universal variables are excluded. First introduction order and existing witness identities remain. MPL uses original names; common notation uses the same source halves with normal mathematical spelling. Headers introduce no evidence or new proof rows; the graph and certificates remain unchanged.

## Incubator reader and proof targets

Main and incubator use the same reader controls, recursive notation, operation blocks, witness summaries and popup definitions. `python/proof_export/corpora.py`, `ORDERED_BOOK_ANCHORS`, selects main anchors plus the incubator anchors AnchorIncubator3, AnchorIncubator8, AnchorIncubator11 and AnchorIncubator15 without expanding the connected Lean corpus. The processor serializes the reshuffled graph; `proof_reader_html.py`, `render_reader_proof`, retains its exact expanded-order assertion. Main sibling links are regenerated whenever incubator chapter numbers change.

`proof_reader_html.py`, `complete_caption`, keeps a TO PROVE label on every retained integration-goal expression. Common-only omits anchor constructions and their targets; mixed retains them. Removing the machine suffix never turns a target into an established fact. The reader's MPL spans carry the constituent names from `generate_full_proof_graph.py`, `_extract_expr_parts`, in data-parts so the shared right-click popup can show compiled definitions in rows, headers and citations.

Reader prose is generated from the recorded step tag and retained in both notation modes. Integration targets remain explicitly TO PROVE. OR-introduction cases list the actual negated-premise assumption rows; their selected disjunct is the goal. OR-disintegration with no convergence target must have a recorded parent-scope refutation: its header says contradiction and case refuted, never Goal = Case by default. Mixed mode restores the existing subproof and OR explanation paragraphs. The corrected metadata comes from `generate_full_proof_graph.py`, `_partition_stack_subproofs`; `proof_reader_html.py`, `complete_caption` and `render_reader_proof`, render it without changing formal rows.

An explicit parent-scope refutation citing a case takes precedence over the common OR-convergence goal when `generate_full_proof_graph._partition_stack_subproofs` classifies that case. A refuted OR case includes and highlights its recorded parent-scope contradiction receipt as the last row of its card, not the assumed disjunct or an intermediate supporting formula. `proof_reader_html.pack_case_refutations` moves that existing reader row into the case and schedules the display units after their original prerequisites. This final HTML-only permutation preserves every row, dependency, recorded scope and source anchor; the processed graph stays unchanged. Preparation metadata follows the displayed membership. Its header links to the closing proof step inside the card; no new formal row is created.

Every refuted case keeps its receipt in its card, also when another case reaches it ([D-824](../40_decisions.md#d-824), the maintainer's decision): when interleaved case analyses use each other's refutations, a case of one analysis cites the receipt of a refuted case of the other, or shows a row of its own as that receipt (a repeat), and its link opens the other case's card at the closing row, a row of the enclosing scope. `pack_case_refutations` marks the row it packs (`receipt`), and `render_reader_proof` writes the mark on the row (`data-case-receipt="true"`). The browser check of OR-case scope isolation (B36, `static_pages`) allows a link of one case into a sibling case only at a marked row, after checking that each marked row is a `contradiction` row, the last row of its card's body and the step its card's header names. HWD1's full-adder chapter (main-book chapter 472 of run `main`) has 18 such links into its seven receipts.

The floating chapter header includes prominent Expand all and Collapse all buttons acting on every nested card across all proof parts. Section controls remain available with the same prominent styling. The index retains its notation switch without chapter-only block actions.

OR case headers combine the label and assumption instruction into one introductory line in each notation, without repeating Case above Assume this case.

Step captions describe recorded completed derivations. A validity-name result says Obtained as a result of a subproof; imperatives do not make established results sound like new proof obligations. Actual integration targets keep TO PROVE and case headers still identify the assumptions.

The reader follows an ordinary `expansion` row back to its recorded integration carrier when identifying a construction block (`proof_reader.py`, `reader_plan`). An ordinary expansion without an integration ancestor does not create an integration block. Certificate audits derive exact coverage from the current registry, so newly certified strong-induction chapters remain covered.

The graph audit maps certificate actions back to physical proof rows. A recorded integration carrier may have a derived-rule action plus its compact-fold action at the same source line; the audit validates that exact pair, retains every inter-row dependency, and omits only their internal same-row edge. Missing rows, duplicate action identifiers and other duplicate source-line shapes assert. These extra Lean actions do not inflate the processed proof-step KPI.

### Induction chapter introductions and summary totals

`proof_reader_html.induction_strategy_html` uses the chapter's registered method and induction variable to explain its three obligations at the top, with links to typing, zero and step. Typing establishes the variable in the naturals under the theorem's premises; the zero case proves the claim or excludes inconsistent premises. The weak step assumes the claim at rec with s(rec) equal to the current variable (rec is its predecessor). The strong step keeps that successor seed but assumes the claim at every smaller natural number, allowing the other non-anchor theorem variables to vary. This follows `ProofGridBuilder::createAuxyImplication` and `createStrongAuxyImplication`; it adds no proof premise or inference. The actual hypothesis remains in the proof.

Reader chapters show the formal step total only beside the collapsed main-row count. `_compute_chapter_stats` omits the duplicate total there and keeps the reasoning-rule and cited-theorem counts. Legacy pages without the reader summary retain their standalone total.

### Rule and disintegration source links

Renamed theorem lookup is built from the direct statement-to-page map (`generate_full_proof_graph._theorem_shape_targets`). Multiple chapter entries for the identical statement retain that map’s canonical target instead of making the renamed rule appear ambiguous; distinct statements sharing the loose normalized shape remain unresolved. No chapter or proof identity changes.

The From expression in each disintegration header links through its exact recorded (expression, namespace) source. MPL follows the normal public-header target; common notation opens the retained derivation row, following existing repeat aliases. Imported sources link to their theorem page when available; an import with no available proof page remains unlinked. The common source link uses the full-formula hover styling without a dotted underline (`proof_reader_html.render_reader_proof`).

Proof-reader citations consult the local theorem map and then the connected peer-book map. A peer chapter label carries ↗, and proof-reference links carry the selected notation across that book boundary. Peer renamed-form lookup also uses canonical exact targets; a missing local page does not hide an available peer proof.

### Explicit unfolding source

`proof_reader_html.complete_caption` precedes each displayed definition expansion with UNFOLDING and the common reading of its recorded source, including the actual proof variables. Its existing scoped citation destination makes that source clickable when available. The expanded result remains the recorded result; named definitions inside it retain their normal common notation. Integration targets still read TO PROVE. Repeated-row suppression, formal rows and proof certificates are unchanged.

### Visible link destinations

`revealProofTarget` emphasizes the actual destination of a local jump, an arriving fragment or chapter Back/Forward: its text starts 18 percent larger and returns smoothly to normal over 1.8 seconds with a fading background and glow. `finishProofJump` settles the preceding destination before recording a departure, so temporary enlargement does not become a saved navigation position. The next jump restarts the effect. Reduced-motion mode uses only the fading highlight. Existing block opening and public-header rules still apply.

Disintegration product and witness columns remain side by side on narrow screens. Wide formulas retain their readable natural width inside individually scrollable cells; they never widen the page or force short relations into one-word vertical stacks.

### Common-only omissions and source aliases

`common_proof_view.common_view_plan` describes a separate presentation over the unchanged reader tree. Common-only hides anchor integration blocks and their private rows, and omits citations of their anchor results. It does not mention the theorem's anchor: the given anchor row and its argument copies (`anchor handling`) at main are hidden and their citations omitted, and the anchor's disintegration gives way to the axioms card (next section). It hides equality and negated-equality symmetry rows; `common_source` follows their exact recorded scoped source transitively, including existing display-repeat aliases. Mixed rows and source URLs remain in the document and are restored by `notation_preference_script` when the notation changes. Common notation numbers only what it shows (maintainer, 2026-11-10: "What is disturbing: common keeps line numbers of mixed"): `render_reader_proof` numbers the axioms card's items first (facts, then rules, as the card lists them), then the rows it shows in reading order (`common_numbers`), so the numbers run from 1 without gaps and the badge totals count only them; a block gets a hierarchical number that counts only the blocks common notation shows (`common_number`, set by `assign`). Mixed notation keeps the complete numbering. Both numberings are in the page: each row has a mixed badge (`step-badge`) and a common badge (`common-step-badge`, empty on a row common notation hides); a citation carries its common label (`data-common-label`); a header's step and block links (`step_link`, `block_link`) carry their common label and destination the same way, and `notation_preference_script` swaps the link texts; a block title writes both numbers in `number-mixed` / `number-common` spans (`number_label`) that the notation class shows or hides. A header naming a step or block common notation does not show asserts. Collapsed-main-row summaries reflect the selected view; formal totals remain the complete graph's totals. Non-anchor integration targets still display TO PROVE.

Links store separate mixed and common destinations and labels. A removed numbered citation disappears only in common-only; an inline formula whose link is omitted keeps its expression as unlinked text. Old local fragments naming hidden symmetry rows resolve to the original source. If a notation change hides the current reading, the viewport follows its retained source or the adjacent visible reading.

### Local anchor disintegrations and the axioms card

Every chapter part opens with what it is given ([D-686](../40_decisions.md#d-686), [I-376](../30_invariants.md#i-376)): processing and the reader plan put the anchor row first, the anchor's disintegration block (`proof_reader.reader_plan`, flagged `axioms`) directly after it, then the theorem's premises in the theorem's order, the induction assumptions and the negated conclusion of a proof by contradiction ([`06_process_proof_graph.md`](06_process_proof_graph.md#given-rows-open-each-chapter-part)). Mixed notation shows this explicitly: the anchor row, then its collapsible disintegration block with the original local source link.

Common notation does not mention the anchor, as a human proof at most lists the axioms it rests on. The anchor row and its block are hidden; `proof_reader_html.axioms_card` shows an **Axiomatic foundations used in this proof** card in their place, one per proof part: a Facts and a Rules column (`product_kind`), each only when it holds an item, every item with its common-notation number as plain text, not a link to itself (the card's items come first in that numbering), then the witness table when the disintegration names witnesses. A product that repeats another product (`proof_reader.repeated_rows`: a compiled name and its unfolding read the same) is listed once, under the product it repeats, and its citations land on that item (`render_reader_proof`, `card_item_of`). A part whose proof uses no axiom directly shows no card. A citation of an exported product resolves to its card item (`common_proof_view.common_source`, disposition `axiom`; fragment `<section>-axiom<row>`) and reads `(axiom N)`, a header link `axiom N` (`common_step`), and a hidden block header's `data-common-target` names the card, so a notation switch keeps the reading position. A disintegration that proves the chapter goal itself (an incubator theorem `0 ∈ ℕ`) is not flagged `axioms`, closes the proof and keeps the block in both notations. The generator creates no separate anchor pages or index entries (withdrawn 2026-11-07). `common_definition_expansion.py`, `expanded_definition`, retains capture-free argument substitution for right-click common-definition windows.

An uninterrupted notation round trip retains the original view's reading position even when that row is absent in the other view. The alternate view pins its surviving source or adjacent retained reading; the next toggle restores the original row and offset. A user scroll begins a new position pair.

### Common definitions and copy presentation

`ReadableForm.presentation` separates the book's display settings from the original renderer used to compare mixed readings. In common HTML, each compact occurrence carries a stable definition identifier. `ReadableForm._atom` renders its expanded definition with the same actual arguments, algebraic substitutions and rule binding in an independent caption; this cannot affect the enclosing rule's variable-usage list. `common_definition_popup.embed_common_definitions` embeds only that page's referenced definitions, with safe JSON escaping. Right-click opens a closable common-notation dialog; atomic relations have no artificial definition.

`common_proof_view.scoped_copy_names` reads each variable-copy equality as original on the left and copy on the right, including named twin-predecessor copies. A namespace inherits only its ancestors' copies, never a sibling's. `original_copy_name` follows aliases transitively and recognizes explicit copy suffixes. Common-only uses the original spelling, hides copy equalities and their numbered citations, and retains the real destinations of steps using those variables. Positive equalities that become identities solely by copy substitution are omitted too; mathematical equalities and negated equalities are not collapsed by reasoning. Mixed retains copy names, equalities and original URLs. Implication and existence binders are protected from free-copy aliases. Formal rows, source identities, theorem matching and the certificate remain unchanged.

On phone widths, a deeply nested disintegration From link retains its relation units and scrolls horizontally inside its bounded link box. This prevents shortened copy names from letting the conjunction grid collapse to one word per line while keeping the page within the viewport.

Witness tables emphasize the current witness in the name column and its free occurrences in both defining halves. `witness_mpl_html` preserves the formal text and binder scopes while adding display-only emphasis. Common readings use `ReadableForm.presentation` with `emphasized_tokens`; function positions are included, and locally rebound or longer names are not emphasized. Other proof text keeps its existing weight.

Common-definition popups attach only to named compact readings. Numbered forms already expanded by `ReadableForm._compiled` have no redundant outer popup; named expressions within them remain inspectable. `_Caption.fresh` avoids internal names already supplied by the enclosing caption, and the popup caption reserves the newly expanded expression's names too. This keeps an existing function argument distinct from a newly introduced interval witness.

## Tree books

A run's per-branch proof books are assembled from the views of its branches ([D-1060](../40_decisions.md#d-1060), [D-818](../40_decisions.md#d-818), [I-397](../30_invariants.md#i-397)). `python/tree_books.py`:

- **Branches in the books** (`branch_states`). A branch is in the books when every batch of its root path has a build record built on exactly the current records of its precursors (`run_tree.stale_reason`) and its view's main graph was processed from exactly those records (its `batch_sections.json` names the path's main batches with their current record ids). A view's incubator graph counts when it was processed from the current records of the path's incubator batches; another branch holding the identical incubator batches can supply that graph.
- **The plan of a book** (`book_plan`). Each branch `tip` and family (`main` or `incubator`) has its own plan over the batches on `tip`'s root path belonging to that family, numbered contiguously `0.. total - 1`. Each book is self-contained over its branch's own theorems, titled with its configured `book_title` (default `<tip>`). A section's anchor comes from its batch's compiled config in the folder the caller names (`write_book`, `config_directory`, or `model.compiled_dir` for the MPL editor's hardware view `configurator/hardware.py::book_pages`, which resolves theorems across all branch books).
- **Writing the books and library** (`write_books`, `write_book`, `write_library`). `_clear` empties each branch book folder while keeping `lean_export/` and (for main books) `incubator/`; `generate_proof_graph_pages(..., part=...)` renders the branch's sections once with sibling-family links (`sibling_graphs`), `.book-siblings` navigation (`sibling_books_bar`, prepended by a `Library` link to `../index.html` or `../../index.html`), and interactive SVG (`tree_figure`). After writing a family's books, `write_books` calls `write_library` to emit `files/runs/<run>/books/index.html` (`run_tree.library_file`) with cards for every branch in tree order, Lean 4 verification badges, section links, and the clickable batch tree (`_library_tree_figure`). `run_tree.remove_leftovers` preserves `run_tree.LIBRARY_FILES` (`index.html`, `gl-logo.png`, `favicon.png`) in `books/`.
- **The tree picture** (`_render_tree_svg`, `tree_figure`, `tree_layout`). An inline SVG laid out as the run page lays out the tree (`app.js`, `treeLayout`): the root on top, children below, siblings left to right, a parent over the middle of its children. On a branch book, nodes on the branch link to local `#section-<batch>` anchors (or the branch's incubator book dashed), while nodes exclusive to sibling branches jump directly to the sibling branch's book (`../<tip>/index.html#section-<batch>`); out-of-date batches are grey without a link and carry a tooltip explaining why. On the Proof Library page, every up-to-date node jumps directly to its branch book section.
- **When the books are written.** Each branch's finalization writes its processed graph and Lean export (`files/runs/<run>/books/<tip>/lean_export/`); the run writes the per-branch books and `books/index.html` cleanly with the `[books]` log line naming the shown and left-out branches (`run_modes._finalize_tips`).
- **Command line.** `python python/tree_books.py <run>` rebuilds all branch books and the Proof Library from the current views; `--finalize` first finishes every branch whose path is one build (`run_modes.finalize_branches`), then writes the books. No batch runs.

Each branch tip (`ENT2`, `HWD3`, `FTAD` in the 17-batch run `main`) produces its own self-contained proof book under `books/<tip>/` (with its Lean export inside `books/<tip>/lean_export/`), alongside the Proof Library `books/index.html`, verified with `0` verifier failures and passing Lean 4 kernel checks (`exit 0`). Unit tests: `tests/test_tree_books.py`, `tests/test_run_tree.py`, `tests/test_configurator.py`, `tests/test_proof_export_lean.py`; browser suite case B100 (`.scripts/html_browser_tests.py`, `book_sections`).

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
