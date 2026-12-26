# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Visual theme of the proof books: color roles, type families and the skin.

Every color of a proof page names a role (`--gl-link`, `--gl-goal`, ...). The
day side, warm paper, is the default; the night side, a dusk sky, follows the
reader's dark-mode setting. The generators' own CSS refers only to these roles,
so one theme definition serves the index, chapter, tag and Lean pages.

`THEME_TOKENS_CSS` opens every page's first style block. `THEME_SKIN_CSS`
closes the last one: it carries the look (type, header band, cards, controls)
and wins over the layout rules before it, which keep the reading mechanics.
No web font is linked — the pages stay self-contained — so every family falls
back to a locally installed relative (Futura / Century Gothic, Palatino,
Cascadia / Menlo / Consolas).
"""

THEME_TOKENS_CSS = """
:root {
  color-scheme: light dark;
  --gl-font-ui: "Jost", "Futura", "Futura PT", "Century Gothic", "Avenir Next", "Segoe UI", system-ui, sans-serif;
  --gl-font-math: "Newsreader", "Palatino Linotype", "Book Antiqua", Palatino, "STIX Two Text", Cambria, Georgia, serif;
  --gl-font-mono: "IBM Plex Mono", "Cascadia Mono", "SF Mono", Menlo, Consolas, "DejaVu Sans Mono", monospace;
  --gl-horizon: linear-gradient(90deg, #7E2716 0%, #C2452A 16%, #E5672D 34%, #FFB54A 52%, #EF9AB3 74%, #5B2A55 100%);
  --gl-bg: #F7EEDF; --gl-bg-rgb: 247 238 223; --gl-glow-rgb: 255 176 74;
  --gl-surface: #FFF9EF; --gl-surface-hover: #FBF0DC; --gl-surface-sunken: #F0E3CC;
  --gl-rule: #E2CCA8; --gl-rule-strong: #CDB088;
  --gl-text: #22162A; --gl-text-common: #4A3A4D; --gl-text-common-mixed: #A65018; --gl-text-soft: #3B2C40; --gl-prose: #4A3A4D; --gl-label: #3B2C40;
  --gl-text-muted: #6E5B68; --gl-text-quiet: #725F6B; --gl-text-faint: #7A6672;
  --gl-accent: #A8391F;
  --gl-link: #386460; --gl-link-strong: #2C514D;
  --gl-goal: #B5420F; --gl-goal-rgb: 229 103 45; --gl-goal-bg: #FBE2AE;
  --gl-target: #7A2E86; --gl-target-rgb: 122 46 134;
  --gl-external: #8E3D63;
  --gl-namespace: #7A5A12; --gl-namespace-rgb: 194 140 30;
  --gl-changed: #B23A1E;
  --gl-control-bg: #E8EDEA; --gl-control-bg-hover: #D8E1DD; --gl-control-border: #386460;
  --gl-tint: rgb(34 22 42 / 0.045); --gl-shadow: rgb(74 38 20 / 0.24);
  --gl-depth-1: #386460; --gl-depth-1-bg: #FFF9EF;
  --gl-depth-2: #D9792E; --gl-depth-2-bg: #FFF6E8;
  --gl-depth-3: #A6466A; --gl-depth-3-bg: #FCF1EE;
  --gl-depth-4: #3E6E9E; --gl-depth-4-bg: #F4F2EE;
  --gl-depth-5: #C2452A; --gl-depth-5-bg: #FCF0E6;
  --gl-depth-6: #7A6672; --gl-depth-6-bg: #F6EEE4;
}
@media (prefers-color-scheme: dark) {
  :root {
    --gl-bg: #1C1124; --gl-bg-rgb: 28 17 36; --gl-glow-rgb: 229 103 45;
    --gl-surface: #26182E; --gl-surface-hover: #301F39; --gl-surface-sunken: #160D1C;
    --gl-rule: #3D2A46; --gl-rule-strong: #573E60;
    --gl-text: #F7EEDF; --gl-text-common: #DCCBD3; --gl-text-common-mixed: #F2B879; --gl-text-soft: #EADCCF; --gl-prose: #D8C6CF; --gl-label: #E6D2DA;
    --gl-text-muted: #AE95A6; --gl-text-quiet: #A58C9C; --gl-text-faint: #93798C;
    --gl-accent: #FF9B5A;
    --gl-link: #96BCB4; --gl-link-strong: #BAD6D0;
    --gl-goal: #FFB54A; --gl-goal-rgb: 255 181 74; --gl-goal-bg: #3E2A16;
    --gl-target: #E39AE6; --gl-target-rgb: 227 154 230;
    --gl-external: #EF9AB3;
    --gl-namespace: #F2CC6B; --gl-namespace-rgb: 242 204 107;
    --gl-changed: #FF8A5B;
    --gl-control-bg: #2F4643; --gl-control-bg-hover: #3A5652; --gl-control-border: #96BCB4;
    --gl-tint: rgb(255 240 220 / 0.045); --gl-shadow: rgb(0 0 0 / 0.55);
    --gl-depth-1: #96BCB4; --gl-depth-1-bg: #26182E;
    --gl-depth-2: #F8923C; --gl-depth-2-bg: #2C1B2C;
    --gl-depth-3: #EF9AB3; --gl-depth-3-bg: #2E1A30;
    --gl-depth-4: #8FB0E0; --gl-depth-4-bg: #241A33;
    --gl-depth-5: #E5672D; --gl-depth-5-bg: #2E1A26;
    --gl-depth-6: #AE95A6; --gl-depth-6-bg: #281C2E;
  }
}
"""

THEME_SKIN_CSS = """
body {
  font-family: var(--gl-font-ui);
  line-height: 1.5;
  background-color: var(--gl-bg);
  background-image:
    radial-gradient(1000px 460px at 6% -60px, rgb(var(--gl-glow-rgb) / 0.17), transparent 72%),
    radial-gradient(760px 380px at 104% -40px, rgb(var(--gl-target-rgb) / 0.07), transparent 70%);
  background-repeat: no-repeat;
  color: var(--gl-text);
}
::selection { background: rgb(var(--gl-goal-rgb) / 0.30); }
:focus-visible { outline: 2px solid var(--gl-goal); outline-offset: 3px; }
a:hover { color: var(--gl-link-strong); }

h1 { font-weight: 500; font-size: 1.5rem; line-height: 1.4; letter-spacing: 0.01em; margin: 1em 0 0.45em; color: var(--gl-text); }
h1 .clickable { font-family: var(--gl-font-mono); font-weight: 500; font-size: 0.84em; color: var(--gl-text-soft); }
h2 { font-weight: 600; font-size: 1rem; letter-spacing: 0.16em; text-transform: uppercase; color: var(--gl-accent); margin: 1.8em 0 0.8em; }
h2::before { content: ""; display: inline-block; width: 1.7em; height: 3px; margin: 0 0.65em 0.2em 0; vertical-align: middle; border-radius: 2px; background: var(--gl-horizon); }
h3 { font-weight: 600; letter-spacing: 0.02em; }

nav a, nav a:link, nav a:visited { font-weight: 600; font-size: 0.78rem; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--gl-link); margin-right: 1.3em; padding: 0.3em 0; border-bottom: 1.5px solid transparent; }
nav a:hover { border-bottom-color: currentColor; }
nav::before { content: ""; display: inline-block; width: 1.9em; height: 1.9em; margin: 0 1.1em 0 0; vertical-align: middle;
  background: url(gl-logo.png) center / contain no-repeat; }

.reader-toolbar {
  background: rgb(var(--gl-bg-rgb) / 0.97);
  -webkit-backdrop-filter: saturate(1.15) blur(8px); backdrop-filter: saturate(1.15) blur(8px);
  border-bottom: 3px solid transparent; border-image: var(--gl-horizon) 1;
  box-shadow: 0 16px 30px -26px var(--gl-shadow);
  margin: 0 -2rem; padding: 0.7rem 2rem 0.45rem;
}
.reader-toolbar > div:first-child > div { font-size: 0.8rem; letter-spacing: 0.02em; }

.common-notation-control { border: 1.5px solid var(--gl-control-border); border-radius: 16px; background: var(--gl-control-bg);
  color: var(--gl-text); box-shadow: 0 8px 22px -18px var(--gl-shadow); font-weight: 600; }
.common-notation-control strong { color: var(--gl-link-strong); letter-spacing: 0.03em; }
.common-notation-control:hover { background: var(--gl-control-bg-hover); }

.reader-page-control, .subproof-controls button {
  font-family: var(--gl-font-ui); font-weight: 600; font-size: 0.78rem; letter-spacing: 0.13em; text-transform: uppercase;
  border: 1.5px solid var(--gl-control-border); border-radius: 999px; padding: 0.55rem 1.15rem;
  background: var(--gl-surface); color: var(--gl-link-strong); box-shadow: 0 1px 0 var(--gl-tint);
}
.reader-page-control:hover, .subproof-controls button:hover { background: var(--gl-control-bg); color: var(--gl-link-strong); border-color: var(--gl-control-border); }

.clickable, .mpl-line, .mpl-only, #expr-content { font-family: var(--gl-font-mono); }
.mpl-line, .proof-line-content > .clickable, .proof-line-content > a > .clickable { font-size: 0.88em; line-height: 1.6; }
.readable-grey { font-family: var(--gl-font-math); }
.rf-label, .reader-label, .reader-prose, .rf-target-label { font-family: var(--gl-font-ui); }
.rf-label { letter-spacing: 0.14em; }
.step-badge, .common-step-badge, .block-number { font-family: var(--gl-font-mono); }
.step-badge { font-size: 0.68rem; color: var(--gl-text-faint); }
.validity-tag { font-family: var(--gl-font-ui); letter-spacing: 0.02em; }

a.proof-tag, a.proof-tag:link, a.proof-tag:visited {
  font-family: var(--gl-font-ui); font-size: 0.86em; letter-spacing: 0.04em; color: var(--gl-text);
  border: 1px solid var(--gl-rule-strong); border-radius: 5px; padding: 0.02em 0.4em; background: var(--gl-surface-sunken);
}
a.proof-tag:hover { color: var(--gl-link-strong); border-color: var(--gl-link); }

.step-output {
  background: var(--gl-surface); border: 1px solid var(--gl-rule); border-radius: 18px; padding: 0.4em 1.2em 1em;
  box-shadow: 0 1px 0 var(--gl-tint), 0 18px 36px -32px var(--gl-shadow);
}
.step-output > .reader-section.subproofs-section { border-top: 0; padding-top: 0.2em; }
.reader-section h3 { font-size: 1.12rem; margin: 0.6em 0 0.4em; }
.reader-section h3 .block-number { color: var(--gl-accent); }
.reader-section .reader-counts { font-size: 0.86rem; letter-spacing: 0.03em; }
.subproof-card { border: 1px solid var(--gl-rule); border-left-width: 4px; border-radius: 14px;
  box-shadow: 0 1px 0 var(--gl-tint), 0 12px 26px -24px var(--gl-shadow); }
.subproof-depth-1 { border-left-color: var(--gl-depth-1); background: var(--gl-depth-1-bg); }
.subproof-depth-2 { border-left-color: var(--gl-depth-2); background: var(--gl-depth-2-bg); }
.subproof-depth-3 { border-left-color: var(--gl-depth-3); background: var(--gl-depth-3-bg); }
.subproof-depth-4 { border-left-color: var(--gl-depth-4); background: var(--gl-depth-4-bg); }
.subproof-depth-5 { border-left-color: var(--gl-depth-5); background: var(--gl-depth-5-bg); }
.subproof-title { color: var(--gl-text); }
.reader-section .reader-block-kind { font-size: 0.82em; letter-spacing: 0.14em; text-transform: uppercase; color: var(--gl-link-strong); }
.subproof-explanation { border-left-color: var(--gl-rule-strong); border-radius: 0 8px 8px 0; }
.chapter-stats { border-top: 1px dashed var(--gl-rule-strong); border-radius: 12px; background: var(--gl-surface-sunken);
  font-size: 0.82rem; letter-spacing: 0.02em; }
.used-by-panel { border-radius: 0 10px 10px 0; }

#theorem-list .section-entries { list-style: none; padding: 0; }
#theorem-list .section-entries > li { padding: 0.55em 0 0.75em; border-bottom: 1px solid var(--gl-rule); }
#theorem-list .clickable { font-size: 0.92em; overflow-wrap: anywhere; }
#theorem-list .section-entries > li:last-child { border-bottom: 0; }
/* A tree book: the sibling-book bar and run tree at the top of the index, a heading per section (tree_books.py). */
.book-siblings { display: flex; flex-wrap: wrap; align-items: center; gap: 0.45em; margin: 0.4em 0 0.9em 0; }
.book-library-link { display: inline-block; padding: 0.25em 0.7em; border-radius: 999px; border: 1px solid var(--gl-rule-strong); background: var(--gl-surface-sunken); font-size: 0.9em; font-weight: 600; margin-right: 0.35em; }
.book-library-link:hover, .book-library-link:focus { background: var(--gl-surface-hover); border-color: var(--gl-link); }
.book-siblings-label { color: var(--gl-text-muted); font-size: 0.9em; font-weight: 600; margin-right: 0.2em; }
.book-sibling { display: inline-block; padding: 0.25em 0.7em; border-radius: 999px; border: 1px solid var(--gl-rule-strong); background: var(--gl-surface); font-size: 0.9em; }
a.book-sibling:hover, a.book-sibling:focus { background: var(--gl-surface-hover); border-color: var(--gl-link); }
.book-sibling.current { background: var(--gl-surface-sunken); border-color: var(--gl-goal); color: var(--gl-text); font-weight: 600; }
.book-sibling.stale { background: var(--gl-surface-sunken); border-color: var(--gl-rule); color: var(--gl-text-faint); opacity: 0.7; }
.book-family-switch { margin-left: auto; font-size: 0.9em; }
.book-breadcrumb { color: var(--gl-text-muted); font-size: 0.9em; font-weight: 500; }
.library-page { max-width: 1120px; }
.library-header { display: flex; align-items: center; gap: 1rem; margin: 0 0 1.4rem 0; padding-bottom: 1rem; border-bottom: 2px solid var(--gl-rule); }
.library-header h1 { margin: 0; }
.library-subtitle { margin: 0.25em 0 0 0; color: var(--gl-text-muted); font-size: 0.95rem; }
.library-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 1rem; margin: 1.2rem 0 2rem 0; }
.library-book { display: flex; flex-direction: column; gap: 0.7rem; padding: 1.1rem 1.25rem; border: 1px solid var(--gl-rule); border-radius: 16px; background: var(--gl-surface); box-shadow: 0 1px 0 var(--gl-tint), 0 14px 28px -26px var(--gl-shadow); }
.library-book.stale { background: var(--gl-surface-sunken); opacity: 0.78; }
.library-book-header { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 0.45rem; }
.library-book-title { margin: 0; font-size: 1.18rem; font-weight: 600; color: var(--gl-text); }
.library-book-meta { color: var(--gl-text-muted); font-size: 0.88rem; margin: 0; }
.library-lean-badge { display: inline-block; padding: 0.14em 0.55em; border-radius: 999px; border: 1px solid var(--gl-goal); color: var(--gl-goal); font-size: 0.78rem; font-weight: 600; }
.library-book-sections { display: flex; flex-wrap: wrap; gap: 0.35rem; margin: 0; padding: 0; list-style: none; }
.library-book-sections li { margin: 0; }
.library-book-sections a { display: inline-block; padding: 0.18em 0.55em; border-radius: 999px; border: 1px solid var(--gl-rule-strong); background: var(--gl-surface-sunken); font-size: 0.82rem; }
.library-book-sections a:hover, .library-book-sections a:focus { background: var(--gl-surface-hover); border-color: var(--gl-link); }
.library-book-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 0.6rem; margin-top: auto; padding-top: 0.4rem; }
.library-book-link, .library-incubator-link { display: inline-block; padding: 0.35em 0.85em; border-radius: 999px; border: 1px solid var(--gl-control-border); font-size: 0.88rem; font-weight: 600; }
.library-book-link { background: var(--gl-control-bg); color: var(--gl-link-strong); }
.library-book-link:hover, .library-book-link:focus { background: var(--gl-control-bg-hover); }
.library-incubator-link { background: var(--gl-surface); }
.library-incubator-link:hover, .library-incubator-link:focus { background: var(--gl-surface-hover); border-color: var(--gl-link); }
.book-tree { margin: 0.4em 0 1.2em 0; }
.book-tree summary { cursor: pointer; color: var(--gl-text-muted); font-weight: 600; }
.book-tree-picture { display: block; max-width: 100%; height: auto; margin: 0.5em 0; }
.book-tree-picture .tree-edge { fill: none; stroke: var(--gl-rule-strong); stroke-width: 1.5; }
.book-tree-picture .tree-edge.on-branch { stroke: var(--gl-goal); stroke-width: 2; }
.book-tree-picture .tree-node rect { fill: var(--gl-surface); stroke: var(--gl-link); stroke-width: 1.5; }
.book-tree-picture .tree-node.on-branch rect { stroke: var(--gl-goal); stroke-width: 2; }
.book-tree-picture .tree-node.other-branch rect { stroke: var(--gl-link); }
.book-tree-picture .tree-node.other-book rect { stroke: var(--gl-text-muted); stroke-dasharray: 5 3; }
.book-tree-picture .tree-node.left-out rect { fill: var(--gl-surface-sunken); stroke: var(--gl-text-faint); }
.book-tree-picture .tree-node.left-out { opacity: 0.55; }
.book-tree-picture a:hover rect, .book-tree-picture a:focus rect { fill: var(--gl-surface-hover); stroke: var(--gl-goal); }
.book-tree-picture text { text-anchor: middle; font-family: var(--gl-font-ui); }
.book-tree-picture .tree-node-name { fill: var(--gl-text); font-size: 13px; font-weight: 600; }
.book-tree-picture .tree-node-count { fill: var(--gl-text-muted); font-size: 11px; }
.book-tree-note { color: var(--gl-text-faint); font-size: 0.85em; margin: 0; }
.book-section { scroll-margin-top: calc(var(--reader-toolbar-height, 0px) + 1rem); }
.book-section-heading { margin: 1.4em 0 0.4em 0; }
.book-section-heading .section-number { color: var(--gl-text-muted); margin-right: 0.3em; }
.book-section-heading .section-meta { display: block; color: var(--gl-text-muted); font-size: 0.6em; font-weight: 500; }
.chapter-section { color: var(--gl-text-muted); font-size: 0.9em; margin: 0.2em 0 0.6em 0; }
#theorem-search:focus { border-color: var(--gl-link) !important; box-shadow: 0 0 0 3px rgb(var(--gl-goal-rgb) / 0.18); }

dialog { border-radius: 14px !important; }
dialog::backdrop { background: rgb(20 12 26 / 0.42); }
pre.lean, .lean-card { border-radius: 14px; }
"""


# Style of the grey readable captions, shared by the chapter, index and Lean
# pages and the MPL editor's common notation (the GUI serves it as
# /readable.css): the caption block, its labels (RULE: / APPLIED: / …), the
# sentence keywords (from / follows), the stacked sum and product, and the
# blackboard-bold ℕ. The Unicode ℕ glyph in Arial / system sans-serif is a
# fixed-weight stylistic character (font-weight has no effect: the font carries
# one weight for U+2115), so text-stroke plus text-shadow thicken it.
# No bracketed group, conjunct column, premise group or conclusion shrinks
# below its unbreakable content (min-content), or a bracket or the arrow would
# cross the text. Formulas break only between words: break-word, unlike
# anywhere, never lowers a box's narrowest width, so no column collapses to
# single characters. For the wrap decision an implication's premise group
# claims its natural width but at most half the line, and the conclusion its
# narrowest width; the premises then take the free space first, up to their
# natural width, and the conclusion the rest. So a long row narrows before it
# wraps, and short premises are never squeezed by a wide conclusion, which
# moves with its arrow onto the next line instead. On phone widths, formula
# pieces may wrap between words, brackets and indents tighten and the
# statement title shrinks, so a statement fits without sideways scrolling.
READABLE_CAPTION_CSS = """
      .readable-grey { color: var(--gl-text-muted); font-weight: normal; font-size: 0.95em; line-height: 1.6; margin-top: 0.25em; overflow-wrap: normal; word-break: normal; }
      .readable-grey.readable-title { font-weight: bold; font-size: 2.2em; margin: 0.15em 0 1.1em 20px; line-height: 1.45; }
      .readable-grey.readable-index { font-size: 1.15em; margin: 0.1em 0 0.2em 20px; }
      .readable-grey.reads { color: var(--gl-text-quiet); }
      .readable-grey.subproof-reads { margin: 0.1em 0 0.4em 0; }
      .rf-implication { display:inline-flex; flex-wrap:wrap; align-items:stretch; gap:0.35em 0.65em; max-width:100%; vertical-align:middle; white-space:normal; }
      /* Premise group and conclusion share the line two to one, each at most
         its natural width (a premise group is a column of formulas, which
         wrapping makes tall); the conclusion moves below only when their
         narrowest forms do not fit beside the arrow. */
      .rf-implication > :first-child { flex:2 1 0%; min-width:min-content; max-width:max-content; }
      .rf-conjunction { display:inline-flex; flex-direction:column; gap:0.45em; padding-left:0.2em; max-width:100%; box-sizing:border-box; vertical-align:middle; }
      .rf-conjunct { display:grid; grid-template-columns:1em minmax(min-content,1fr); gap:0.35em; align-items:baseline; }
      .rf-conjunct-body { min-width:0; white-space:normal; overflow-wrap:break-word; }
      .rf-premises { display:flex; flex:0 1 auto; flex-direction:column; justify-content:center; padding-left:0.3em; gap:0.45em; min-width:0; }
      .rf-premise, .rf-conclusion { white-space:normal; overflow-wrap:break-word; min-width:0; }
      .rf-arrow { display:flex; align-items:center; flex:0 0 auto; line-height:1; font-size:2.2em; font-weight:700; padding:0 0.1em; }
      .rf-conclusion { display:flex; align-items:center; flex:1 1 0%; min-width:min-content; max-width:max-content; }
      .rf-conclusion-content { display:block; min-width:0; max-width:100%; }
      .rf-parentheses { display:inline-grid; grid-template-columns:0.6em minmax(min-content,1fr) 0.6em; align-items:stretch; gap:0.15em; max-width:100%; vertical-align:middle; }
      .rf-paren-content { align-self:center; min-width:0; }
      .rf-lines { display:inline-flex; flex-direction:column; gap:0.2em; max-width:100%; vertical-align:middle; }
      .rf-continued { padding-left:1.6em; }
      .rf-fence { display:block; position:relative; min-height:1.4em; align-self:stretch; }
      .rf-fence svg { position:absolute; inset:0; width:100%; height:100%; overflow:visible; }
      .rf-fence path { fill:none; stroke:currentColor; stroke-width:1.6; vector-effect:non-scaling-stroke; }
      .rf-fence-text { position:absolute; width:1px; height:1px; overflow:hidden; clip-path:inset(50%); }

      .readable-grey sub { font-size: 0.7em; }
      .rf-copy { font-size: 0.7em; line-height: 0; vertical-align: super; }
      .rf-acc { font-family: "Cambria Math", Cambria, "STIX Two Text", "Times New Roman", serif; }
      .rf-acc-digit { position: relative; display: inline-block; }
      .rf-acc-digit::after { content: attr(data-acc); position: absolute; left: 0; right: 0; top: -0.22em; text-align: center; pointer-events: none; }
      .rf-nb { white-space: nowrap; }
      .rf-unit { white-space: nowrap; }
      .rf-negation { display:inline-flex; align-items:center; max-width:100%; vertical-align:middle; }
      .rf-label { font-size: 0.72em; letter-spacing: 0.08em; color: var(--gl-text-faint); margin: 0 0.55em 0 1.4em; vertical-align: 0.08em; }
      .rf-kw { font-weight: normal; font-style: italic; color: var(--gl-text-quiet); margin: 0 0.4em; }
      .rf-label.rf-lead, .rf-kw.rf-lead { margin-left: 0; }
      .rf-big { display: inline-flex; flex-direction: column; align-items: center; vertical-align: middle; margin: 0 2px; line-height: 1; }
      .rf-big-hi, .rf-big-lo { font-size: 0.6em; }
      .rf-big-sym { font-size: 1.8em; line-height: 0.8; margin: 2px 0 6px 0; }
      .rf-big-lo { margin-top: 2px; }
      .rf-bigparen { font-size: 2em; vertical-align: middle; font-weight: normal; }
     .bb-N {
     font-weight: 900;
     font-size: 1.1em;
     letter-spacing: 0.02em;
     -webkit-text-stroke: 0.6px currentColor;
     text-shadow:
       0.4px 0 0 currentColor,
       -0.4px 0 0 currentColor,
       0 0.4px 0 currentColor,
       0 -0.4px 0 currentColor;
     }
      @media (max-width: 480px) {
        .rf-nb { white-space: normal; }
        /* Formula pieces now wrap between words, so a side squeezed beside the
           arrow could shrink to one word per line: each side claims at least
           its natural width or its share of the line (6em at least), and the
           conclusion moves below when both claims do not fit. */
        .rf-implication > :first-child { flex-basis:max(40%, 6em); }
        .rf-conclusion { flex-basis:max(50%, 6em); }
        /* Each level of a nested conjunction (a chain of existences, each
           a bracketed conjunction inside a bracketed member) adds a sign
           column, two bracket pairs and an indent; narrow, they let a
           six-level chain, a bracket lemma's opened form, fit 320 px. */
        .rf-parentheses { grid-template-columns:0.3em minmax(min-content,1fr) 0.3em; gap:0.03em; }
        .rf-conjunct { grid-template-columns:0.65em minmax(min-content,1fr); gap:0.1em; }
        .rf-conjunction { padding-left:0; }
        .readable-grey.readable-title { font-size: 1.3em; margin-left: 4px; }
        .readable-grey.readable-index { margin-left: 4px; }
      }
"""
