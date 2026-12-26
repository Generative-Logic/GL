# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Common-notation presentation of a lossless reader operation tree."""
import html
import re
from collections import defaultdict
from proof_reader import (reader_plan, expanded_rows, reader_metrics, repeated_rows, displayed, schedule_nodes,
                          prepared_parts, given_units)
from proof_hierarchy import resolved_citations, theorem_alpha_keys
from proof_export.mpl import Atom, Conjunction, Implication, Negation, parse_mpl, to_mpl
from visu_helpers import display_token, _HTML
from common_proof_view import common_view_plan, common_source, mode_link_attributes, anchor_given


STYLE = """
.witness-symbol { font-weight:800; }
.copy-common { display:none; }
.common-notation-only .copy-common { display:inline; }
.common-notation-only .copy-mixed { display:none; }
.common-notation-only .readable-grey sup.rf-copy { display:none; }

.reader-section .proof-line { align-items:flex-start; }
.readable-grey.readable-index { font-weight:700; }
body:not(.common-notation-only) .readable-grey { color:var(--gl-text-common-mixed); }
body:not(.common-notation-only) .readable-grey .reader-prose,
body:not(.common-notation-only) .readable-grey .reader-label,
body:not(.common-notation-only) .readable-grey .rf-label { color:inherit; }
.readable-index a.common-index-link, .readable-index a.common-index-link:link,
.readable-index a.common-index-link:visited { color:inherit; font-weight:inherit; }
.common-notation-only [data-common-omitted="true"],
.common-notation-only .common-citations a[data-common-href=""] { display:none !important; }
.readable-grey a.common-unlinked:not([href]):hover { color:inherit; cursor:inherit; background:none; box-shadow:none; }
.common-line { display:flex; align-items:baseline; gap:0.7em; width:100%; }
.common-citations { flex:0 1 auto; min-width:2.5em; max-width:100%; margin-left:auto; text-align:right; font-size:0.85em; }
.common-citations a { white-space:nowrap; }
.common-citations a { margin-right:0.35em; }
.readable-grey .common-rule-link, .readable-grey .common-premise-link { display:inline-block; max-width:100%; box-sizing:border-box; vertical-align:middle; }
.readable-grey .common-rule-link.dep-glow, .readable-grey .common-premise-link.dep-glow,
.readable-grey .common-rule-link:hover, .readable-grey .common-premise-link:hover { border-left:0; padding-left:0; }
.readable-grey .common-rule-link { color:inherit; text-decoration:none; border-bottom:none; }
.readable-grey .common-premise-link { color:inherit; text-decoration:none; border-bottom:none; }
.readable-grey .common-rule-link:hover, .readable-grey .common-premise-link:hover { color:var(--gl-link-strong); }
.readable-grey .common-source-link { display:inline-block; max-width:100%; box-sizing:border-box; vertical-align:middle; color:inherit; text-decoration:none; border-bottom:none; }
.readable-grey .common-source-link:hover, .readable-grey .common-source-link.dep-glow { border-left:0; padding-left:0; color:var(--gl-link-strong); }
.definition-unfolding { display:block; margin:0.3em 0 0.45em; }
.applied-premises { margin-left:0.6em; }
.common-notation-only .applied-premises { display:none; }
.common-step-badge { display:none; white-space:nowrap; font-size:0.75em; font-weight:600; flex:0 0 auto; }
.common-notation-only .common-step-badge { display:block; color:inherit; }
.common-notation-only .common-line { color:var(--gl-text); }
.common-notation-only .common-citations a { color:inherit; }
.common-notation-only .rf-reads-label { display:none; }
.rf-target-label { color:var(--gl-target); font-weight:800; }
.reader-prose { display:block; margin-bottom:0.2em; color:var(--gl-prose); font-weight:700; font-family:var(--gl-font-ui); }
.common-notation-only .reader-prose { color:var(--gl-label); }
.common-line .readable-grey { flex:1; min-width:0; }
.reader-section .subproof-title { display:block; }
.reader-section .reader-block-kind { color:var(--gl-link-strong); font-size:1.12em; font-weight:800; }
.reader-section .reader-label { display:block; margin:0.6em 0 0.25em; color:var(--gl-label); font-size:1em; font-weight:800; letter-spacing:0.015em; }
.reader-section .prepared-part { display:block; margin:0.25em 0 0.35em; padding:0.1em 0.6em; border-left:4px solid var(--gl-goal); color:var(--gl-label); font-family:var(--gl-font-ui); font-size:0.95em; font-weight:800; }
.reader-section .prepared-started { border-left-style:dashed; border-left-color:var(--gl-target); }
.reader-section .proof-line, .reader-section .subproof-title, h2[id] { scroll-margin-top:calc(var(--reader-toolbar-height, 0px) + 1rem); }
.reader-section .subproof-title .readable-grey { display:block; margin-left:1.6em; }
.reader-section .subproof-card.collapsed > .subproof-body { display:none; }
.reader-section .subproof-card:not(.collapsed) > .subproof-body { display:block; }
.reader-section .subproof-card:not(.collapsed) > .subproof-title .subproof-toggle { transform:none; }
.reader-section .subproof-title .mpl-line { font-weight:400; line-height:1.6; overflow-wrap:anywhere; white-space:normal; }
.reader-section .goal-mpl { color:var(--gl-goal); font-weight:bold; }
.reader-section .goal-common { font-weight:bold; }
.reader-section .reader-witnesses { display:grid; white-space:normal; grid-template-columns:max-content minmax(0,1fr); gap:0.65em 0.9em; max-width:100%; }
.reader-section .block-products { display:flex; flex-direction:column; gap:0.3em; }
.reader-section .disintegration-products { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:1.2em; }
.product-category, .product-list, .disintegration-product, .witness-definition, .witness-half { display:block; min-width:0; max-width:100%; }
.product-category + .product-category { border-left:1px solid var(--gl-rule); padding-left:1em; }
.product-category-title { display:block; font-family:var(--gl-font-ui); font-weight:700; margin:0 0 0.45em; }
.product-list { display:flex; flex-direction:column; gap:0.45em; }
.product-empty { font-family:var(--gl-font-ui); font-size:0.85em; opacity:0.7; }
.axioms-card { display:none; }
.common-notation-only .axioms-card { display:block; margin:0.8em 0 1em; padding:0.8em 1.1em; border:1px solid var(--gl-rule); border-radius:8px; background:var(--gl-surface); }
.reader-section .axioms-card .reader-block-kind { display:block; margin-bottom:0.5em; }
.reader-section .axioms-products[data-columns="1"] { grid-template-columns:minmax(0,1fr); }
.axiom-number { font-size:0.8em; font-weight:600; margin-right:0.35em; }
.reader-section .axioms-card, .reader-section .axiom-item { scroll-margin-top:calc(var(--reader-toolbar-height, 0px) + 1rem); }
.number-common { display:none; }
.common-notation-only .number-common { display:inline; }
.common-notation-only .number-mixed { display:none; }
.witness-row { display:contents; }
.witness-name { white-space:nowrap; }
.witness-definition { border-left:1px solid var(--gl-rule); padding-left:0.7em; }
.witness-half + .witness-half { margin-top:0.3em; }
@media (max-width:760px) {
  .disintegration-product, .witness-half { overflow-x:auto; }
  .disintegration-product > span, .witness-half-content { display:inline-block; min-width:max-content; }
}

.reader-section .block-number { color:var(--gl-prose); margin-right:0.7em; font-variant-numeric:tabular-nums; }
.common-notation-only .mpl-line, .common-notation-only .mpl-only,
.common-notation-only .step-badge-link, .common-notation-only .step-badge,
.common-notation-only .validity-tag { display:none !important; }
.common-notation-only .readable-grey { color:var(--gl-text-common); font-size:1.08em; font-weight:500; line-height:1.8; }
.common-notation-only .readable-grey.readable-index, .common-notation-only .readable-grey.readable-title { font-weight:600; }
.common-notation-only .readable-title { font-size:1.8em; }
.common-notation-only .goal-common { font-weight:700; }
.common-notation-only .proof-line { padding:0.65em 0; }
.common-notation-only .rf-label { color:var(--gl-prose); }
.common-notation-only .proof-line-content { width:100%; }
.reader-page-controls { display:flex; flex-wrap:wrap; gap:0.75rem; margin:0.55rem 0; }
body:not(:has(.reader-section .subproof-card)) .reader-page-control[data-proof-action] { display:none; }
.reader-page-control, .reader-history-control, .subproof-controls button { border:2px solid var(--gl-link); border-radius:6px; padding:0.6rem 1rem; background:var(--gl-control-bg); color:var(--gl-text); font-size:1rem; font-weight:750; cursor:pointer; }
.reader-page-control:hover, .reader-history-control:not(:disabled):hover, .subproof-controls button:hover { background:var(--gl-control-bg-hover); }
.reader-page-control:focus-visible, .reader-history-control:focus-visible, .subproof-controls button:focus-visible { outline:2px solid var(--gl-goal); outline-offset:3px; }
.reader-history-control:disabled { opacity:0.45; cursor:default; }
.reader-toolbar { position:sticky; top:0; z-index:100; background:var(--gl-bg); padding:0.6rem 0; box-shadow:0 4px 12px #0006; }
.reader-toolbar > div:first-child { flex-wrap:wrap; gap:0.8em; }
.common-notation-only .proof-legend { visibility:hidden; }
.reader-toolbar .common-notation-control { margin:0.8em 0 0.25em; }
@media (max-width:760px) {
  .reader-toolbar > div:first-child > div { grid-template-columns:repeat(2, minmax(0,1fr)) !important; justify-items:start !important; font-size:0.8em; }
}
@media (max-width:480px) {
  .readable-grey .disintegration-source-link { overflow-x:auto; }
  .readable-grey .disintegration-source-link .rf-nb { white-space:nowrap; }
  .common-notation-only .readable-title { font-size:1.3em; }
  .common-line { flex-wrap:wrap; }
  .common-line .readable-grey { flex:1 0 100%; }
  .reader-section .proof-line { flex-wrap:wrap; }
  .reader-section .proof-line > .step-badge-link, .reader-section .proof-line > .proof-line-content { flex:1 0 100%; }
  .common-citations { flex:1 0 100%; }
  .reader-section .reader-block-kind { display:inline-block; }
}
.common-notation-control { display:flex; align-items:center; gap:0.9em; margin:1.2em 0; padding:0.9em 1.1em; width:fit-content; max-width:100%; box-sizing:border-box; border:2px solid var(--gl-link); border-radius:9px; background:var(--gl-control-bg); color:var(--gl-text); font-size:1.12em; font-weight:700; cursor:pointer; }
.common-notation-control input { width:1.4em; height:1.4em; accent-color:var(--gl-link); cursor:pointer; }
.common-notation-control strong { display:block; font-size:1.15em; color:var(--gl-link-strong); }
.common-notation-control .notation-invitation { display:block; margin-top:0.2em; font-size:0.9em; font-weight:500; }
.common-notation-control:focus-within { outline:2px solid var(--gl-text); outline-offset:3px; }
.reader-section .reader-counts { color:var(--gl-prose); margin:0.7em 0; }
.induction-strategy { margin:1em 0 1.5em; padding:0.9em 1.1em; border:1px solid var(--gl-rule); border-radius:8px; background:var(--gl-surface); color:var(--gl-text-soft); line-height:1.6; }
.induction-strategy h2 { margin:0 0 0.5em; font-size:1.12em; letter-spacing:normal; text-transform:none; }
.induction-strategy ol { margin:0; padding-left:1.3em; }
.induction-strategy li { margin:0.45em 0; }
.induction-strategy .induction-formula { font-family:var(--gl-font-math); white-space:nowrap; }
"""


def induction_part_numbers(chapter_number):
    """
    @brief Number induction parts beneath their reader chapter.

    @details Typing, the zero case and the induction condition use the same
    parent chapter and consecutive one-based parts, independent of file indices.

    @param chapter_number Nonnegative integer identifying the reader chapter.
    @return Three displayed numbers for typing, zero and induction condition.
    @invariant Physical proof filenames and fragment identifiers stay unchanged.
    """
    assert isinstance(chapter_number, int) and chapter_number >= 0
    return tuple(f"{chapter_number}.{part}" for part in (1, 2, 3))


def induction_strategy_html(method, variable, chapter_number):
    """
    @brief Explain the induction strategy used by this chapter.

    @details The registered proof method and induction variable determine the
    explanation. Both kinds have a typing proof and a zero case. The weak
    step assumes the claim at the predecessor; the strong step assumes it
    at every smaller natural number with the other theorem variables
    universally quantified. Both step blocks seed s(rec) = variable.

    @param method Registered method, induction or strong induction.
    @param variable This chapter's recorded induction variable.
    @param chapter_number Parent chapter number for the three part links.
    @return A visible introduction with links to typing, zero and step.
    @invariant This describes existing proof obligations and adds no premise.
    @see ProofGridBuilder::createAuxyImplication, createStrongAuxyImplication
    """
    assert method in ("induction", "strong induction"), "unknown induction method"
    assert isinstance(variable, str) and variable, "missing induction variable"
    parts = induction_part_numbers(chapter_number)
    shown = display_token(variable, _HTML)
    current = f'<span class="induction-formula">{shown}</span>'
    successor = f'<span class="induction-formula">s(rec) = {shown}</span>'
    predecessor = f'<span class="induction-formula">rec = {shown} − 1</span>'
    natural = f'<span class="induction-formula">{shown} ∈ ℕ</span>'
    zero = f'<span class="induction-formula">{shown} = 0</span>'
    strong = method == "strong induction"
    kind = "strong" if strong else "weak"
    title = "Strong induction" if strong else "Weak induction"
    if strong:
        step = (f"For a nonzero {current}, GL fixes a predecessor with {successor} ({predecessor}). "
                "The induction hypothesis assumes the theorem’s claim for every smaller natural number, "
                "under its corresponding premises. The other theorem variables may take the values needed "
                "by each smaller instance, while the underlying number structure stays fixed. "
                f"GL uses these smaller instances to prove the claim at {current}.")
    else:
        step = (f"For a nonzero {current}, GL fixes a predecessor with {successor}, so {predecessor}. "
                "It assumes the theorem’s claim at rec, under the corresponding premises, "
                f"and proves the claim at {current}.")
    return (
        f'<section class="induction-strategy" data-induction-kind="{kind}" '
        f'data-induction-variable="{html.escape(variable, quote=True)}">'
        f'<h2>{title} on {current}</h2><ol>'
        f'<li><a href="#sub0"><b>{parts[0]} Typing proof</b></a>: '
        f'From the theorem’s premises, establish {natural}, so induction applies to {current}.</li>'
        f'<li><a href="#sub1"><b>{parts[1]} Zero case</b></a>: '
        f'Check the theorem when {zero}: prove the required claim, or show that its premises '
        'cannot hold in this case.</li>'
        f'<li><a href="#sub2"><b>{parts[2]} Induction step</b></a>: {step}</li>'
        '</ol></section>'
    )


_CHAPTER_PAGE = re.compile(r"chapter(\d+)\.html")


def theorem_citation_label(url):
    """
    @brief Name the chapter a theorem citation leads to.

    @details A citation of an earlier theorem reads as the chapter that proves
    it, for example "chapter 12", so the reader sees where the link goes
    before following it. A relative peer-book destination carries an arrow.
    A theorem without an available chapter keeps the word "theorem".

    @param url Relative chapter page URL, in this book or a peer, or None.
    @return "chapter N", with an arrow for a peer book, or "theorem" for None.
    @invariant Every theorem page of the book is named ``chapterN.html``.
    """
    if url is None:
        return "theorem"
    assert not url.startswith(("/", "\\")) and not any(c in url for c in ("\\", ":", "?", "#")), f"not a relative chapter URL: {url}"
    match = _CHAPTER_PAGE.fullmatch(url.rsplit("/", 1)[-1])
    assert match, f"theorem citation outside a chapter page: {url}"
    return f"chapter {match.group(1)}" + (" ↗" if "/" in url else "")


def notation_preference_script(enabled):
    """
    @brief Carry the selected notation through navigation in connected proof books.

    @details The explicit common/mixed URL parameter travels with book links,
    including index, chapter, Lean and tag pages. It works for local files without
    assuming shared browser storage. Fragments, other query fields, downloads and
    links outside the proof books are preserved. Checkbox and body state are restored
    on load and browser history traversal. Mode changes retain the viewport
    position of the first reading line that begins below the floating header:
    a proof row, a block header, an index entry, or a common-notation line
    inside a row or block header, which both modes show; a line whose top lies
    behind the header would vanish behind it when the mode shortens it, and a
    tall header filling the screen still offers its inner lines. Only when no
    line begins in view does the innermost line reaching below the header's
    lower edge serve. A switch back without scrolling in between keeps the
    same line, so a round trip returns to the starting view. Before the
    toolbar reaches its sticky position, keep the document offset instead:
    moving the reading line there would move the toolbar itself.

    @param enabled Whether this generated book supports common notation.
    @return Initialization script, or no script for a legacy book.
    """
    if not enabled:
        return ""
    return r"""<script id="common-notation-navigation">
document.addEventListener('DOMContentLoaded', function() {
  const parameter = 'notation';
  const directory = new URL('.', window.location.href).href;
  const control = document.getElementById('common-notation-toggle');
  const toolbar = control ? control.closest('.reader-toolbar') : null;
  if (control && !toolbar) throw new Error('Notation control requires its reader toolbar');

  function updateToolbarSpacing() {
    if (toolbar) document.documentElement.style.setProperty('--reader-toolbar-height', toolbar.getBoundingClientRect().height + 'px');
  }

  function applyNotation(common, updateAddress) {
    document.body.classList.toggle('common-notation-only', common);
    if (control) control.checked = common;
    updateToolbarSpacing();
    const mode = common ? 'common' : 'mixed';
    document.querySelectorAll('a[href^="#"]').forEach(function(link) {
      if (link.hasAttribute('data-common-href')) return;
      const target = document.getElementById(decodeURIComponent(link.getAttribute('href').slice(1)));
      if (!target || !target.hasAttribute('data-common-target')) return;
      link.dataset.mixedHref = link.getAttribute('href');
      link.dataset.commonHref = target.dataset.commonTarget;
      const label = target.dataset.commonReferenceLabel || '';
      if (/^step \d+$/.test(link.textContent)) link.dataset.commonLabel = /^\d+$/.test(label) ? 'step ' + label : label;
    });
    document.querySelectorAll('a[data-common-href]').forEach(function(link) {
      if (!link.hasAttribute('data-mixed-label')) link.dataset.mixedLabel = link.textContent;
      const href = common ? link.dataset.commonHref : link.dataset.mixedHref;
      if (href) link.setAttribute('href', href); else link.removeAttribute('href');
      link.classList.toggle('common-unlinked', !href);
      if (link.hasAttribute('data-common-label')) link.textContent = common ? link.dataset.commonLabel : link.dataset.mixedLabel;
    });
    let mainRows = 0, formalRows = 0;
    document.querySelectorAll('.reader-section[data-common-main-rows]').forEach(function(section) {
      if (!section.hasAttribute('data-mixed-main-rows')) section.dataset.mixedMainRows = section.dataset.mainRows;
      section.dataset.mainRows = common ? section.dataset.commonMainRows : section.dataset.mixedMainRows;
      mainRows += Number(section.dataset.mainRows); formalRows += Number(section.dataset.proofSteps);
      section.querySelector(':scope > .reader-counts').textContent = 'Main rows: ' + section.dataset.mainRows + ' · All proof steps: ' + section.dataset.proofSteps;
    });
    const counts = document.getElementById('chapter-reader-counts');
    if (counts) counts.textContent = 'Collapsed main rows: ' + mainRows + ' · All proof steps: ' + formalRows;

    if (updateAddress) {
      const address = new URL(window.location.href);
      address.searchParams.set(parameter, mode);
      window.history.replaceState(window.history.state, '', address.href);
    }
    document.querySelectorAll('a[href]').forEach(function(link) {
      const href = link.getAttribute('href');
      if (href.startsWith('#') || link.hasAttribute('download')) return;
      const target = new URL(href, document.baseURI);
      const peerReference = target.origin === window.location.origin &&
        (link.matches('.common-rule-link, .common-premise-link, .common-source-link, .disintegration-source-link, .theorem-link') ||
         link.parentElement.classList.contains('common-citations') || link.closest('.mpl-line'));
      if (new URL('.', target).href !== directory && !peerReference) return;
      const filename = target.pathname.slice(target.pathname.lastIndexOf('/') + 1);
      if (!/^(?:index|tags|chapter\d+(?:_lean)?)\.html$/.test(filename)) return;
      target.searchParams.set(parameter, mode);
      link.setAttribute('href', target.href);
    });
  }

  function restoreNotation() {
    const mode = new URL(window.location.href).searchParams.get(parameter);
    if (mode !== null && mode !== 'common' && mode !== 'mixed') {
      throw new Error('Unknown proof notation mode: ' + mode);
    }
    applyNotation(mode === 'common', false);
  }

  const readingLines = '.reader-section .proof-line, .reader-section .proof-line .common-line, '
    + '.reader-section .subproof-title, .reader-section .subproof-title > .readable-grey > *, '
    + '.reader-section .subproof-title > .readable-grey .block-products > *, #theorem-list .section-entries > li';
  let pinned = null;
  if (control) control.addEventListener('change', function() {
    const toolbarBounds = toolbar.getBoundingClientRect();
    const toolbarBottom = toolbarBounds.bottom;
    let reading = null;
    const uninterrupted = pinned && pinned.scrollY === window.scrollY;
    if (toolbarBounds.top > 0) {
      pinned = null;
    } else if (uninterrupted && pinned.node.getBoundingClientRect().height > 0) {
      reading = pinned.returnTo || {node: pinned.node, top: pinned.node.getBoundingClientRect().top};
    } else {
      let covering = null;
      for (const node of document.querySelectorAll(readingLines)) {
        const bounds = node.getBoundingClientRect();
        if (bounds.height === 0 || bounds.bottom <= toolbarBottom) continue;
        if (bounds.top >= window.innerHeight) break;
        if (bounds.top >= toolbarBottom) {
          reading = {node: node, top: bounds.top};
          break;
        }
        covering = {node: node, top: bounds.top};
      }
      if (reading === null) reading = covering;
    }
    const departure = uninterrupted && pinned ? {node: pinned.node, top: pinned.node.getBoundingClientRect().top} : reading;
    const candidates = [...document.querySelectorAll(readingLines)];
    applyNotation(control.checked, true);
    if (reading && reading.node.getBoundingClientRect().height === 0) {
      const origin = reading.node.closest('[data-common-target]');
      const destination = origin && origin.dataset.commonTarget;
      const target = destination && destination.startsWith('#') ? document.getElementById(destination.slice(1)) : null;
      const position = candidates.indexOf(reading.node);
      const nearby = candidates.slice(position + 1).find(n => n.getBoundingClientRect().height > 0)
        || candidates.slice(0, position).reverse().find(n => n.getBoundingClientRect().height > 0);
      const replacement = target && target.getBoundingClientRect().height > 0 ? target : nearby;
      reading = replacement ? {node: replacement, top: reading.top} : null;
    }
    if (reading) window.scrollBy(0, reading.node.getBoundingClientRect().top - reading.top);
    pinned = reading ? {node: reading.node, scrollY: window.scrollY, returnTo: departure} : null;
  });
  window.addEventListener('resize', updateToolbarSpacing);
  window.addEventListener('pageshow', restoreNotation);
  window.addEventListener('popstate', restoreNotation);
  restoreNotation();
});
</script>"""


def notation_toggle_html(enabled, proof_controls=False):
    """
    @brief Invite readers to switch the index or chapter to common notation.

    @details The complete label is clickable and keyboard focus is visible.
    Chapter controls include an independent Back/Forward history of local
    link jumps, with unavailable directions disabled. Unsupported books
    deliberately retain their established controls.

    @param enabled Whether this page belongs to a supported proof book.
    @param proof_controls Whether to include local-jump and whole-chapter buttons.
    @return Accessible checkbox and optional chapter actions, or no unsupported controls.
    """
    if not enabled:
        return ""
    toggle = (
        '<label class="common-notation-control">'
        '<input id="common-notation-toggle" type="checkbox" '
        'aria-label="Common notation only">'
        "<span><strong>Common notation</strong>"
        '<span class="notation-invitation">Click to read common notation only</span></span></label>'
    )
    if proof_controls:
        toggle += '<div class="reader-page-controls" role="group" aria-label="Chapter navigation and proof blocks">'
        for action, label, description in (("back", "← Back", "Previous jump in this chapter"),
                                            ("forward", "Forward →", "Next jump in this chapter")):
            toggle += (f'<button type="button" class="reader-history-control" data-chapter-history="{action}" '
                       f'title="{description}" aria-label="{description}" disabled>{label}</button>')
        for action, label, state in (("expand", "Expand all", "true"), ("collapse", "Collapse all", "false")):
            toggle += (
                f'<button type="button" class="reader-page-control" data-proof-action="{action}" '
                f'title="{label} proof blocks throughout this chapter" '
                f'onclick="document.querySelectorAll(&quot;.reader-section .subproof-card&quot;).forEach(c=>window.setProofCardOpen(c,{state}))">{label}</button>')
        toggle += '</div>'
    return toggle


CONTRADICTION_SEED_PROSE = "Assumed for the proof by contradiction: the negation of what is proved."

READER_PROSE = {
    "task formulation": "Given in this proof.",
    "recursion": "From the induction hypothesis.",
    "or branch assumption": "Assumed as a negated premise for this OR-introduction case.",
    "or disintegration": "Assumed as this case of the disjunction.",
    "implication": "Derived by applying the rule to the cited premises.",
    "expansion": "Obtained by unfolding the definition.",
    "helper formulation": "Holds by the definition: one part of the conjunction fails.",
    "disintegration": "Extracted from the cited expression.",
    "equality1": "Obtained by substitution using the cited equalities.",
    "equality2": "Obtained by combining the cited equalities.",
    "symmetry of equality": "The cited equality is reversed.",
    "symmetry of inequality": "The cited inequality is reversed.",
    "equality contraposition": "Obtained by equality contraposition.",
    "contradiction": "The cited expressions contradict each other.",
    "vacuous truth": "The implication follows because its premises are contradictory.",
    "contraposition": "Obtained by contraposition.",
    "implication composition": "Obtained by composing the cited implications.",
    "implication grouping": "The premises of the cited implication are grouped.",
    "compilation": "The expression is written using its defined name.",
    "multiplied from": "An instance of the cited theorem.",
    "variable copy": "Copied with the recorded variable substitution.",
    "zoom in": "The cited result is inherited in this scope.",
    "validity name": "Obtained as a result of a subproof.",
    "premise element": "A premise supplied for the construction.",
    "expansion for integration": "The definition is unfolded for the goal.",
    "reformulated from": "A reformulation of the cited result.",
    "incubator back reformulation": "The cited equality is expressed in operator notation.",
    "or branch proven": "The disjunction follows from the proved branch.",
    "or convergence": "The cases yield the same conclusion.",
    "or theorem": "The resulting disjunction.",
    "or elimination": "The conclusion follows by combining the cases.",
    "anchor handling": "The anchor is specialized as recorded.",
    "definition projection": "A defining property extracted from the cited expression.",
    "table join": "The cited tables combined row by row; impossible combinations are left out.",
    "theorem": "Previously established theorem.",
    "externally provided theorem": "Supplied theorem."
}


def contradiction_seeds(rows):
    """
    @brief Collect the hypothesised seeds of the section's proofs by contradiction.

    @details Two row layouts exist (verifier ``check_contradiction``). A
    main-scope contradiction row proves the negation of its seed and cites the
    seed as its fifth field with its namespace as the sixth; the seed is a
    ``task formulation`` row at ``main``. A scope-carrying row has exactly four
    cited fields and refutes the assumption of the marked child scope named by
    its second field: for a ``contradiction_<P>`` payload the row proves the
    product ``P`` and the seed, a ``task formulation`` row of that child
    scope, is the negation of ``P`` with a double negation cancelled (``S``
    for ``P = !S``, ``!P`` for a positive ``P``,
    D-1014); an ``ordis_`` payload refutes an OR case,
    whose assumption has its own case reading and is no seed. A seed is an
    assumption to be refuted, so its reading must not say that it is given.

    @param rows Complete processed proof section.
    @return Set of ``(expression, namespace)`` pairs of the seeds.
    @invariant A main-scope seed is cited with the ``main`` namespace; a
               scope-carrying row names a ``_boundary_`` child scope whose
               payload is ``contradiction_`` or ``ordis_``.
    """
    seeds = set()
    for row in rows:
        if row[2] != "contradiction":
            continue
        if len(row) >= 9:
            assert row[8] == "main", f"Contradiction seed outside main: {row}"
            seeds.add((row[7], row[8]))
            continue
        assert len(row) == 7, f"Contradiction row with {len(row) - 3} cited fields: {row}"
        scope = row[4]
        cut = scope.rfind("_boundary_")
        assert cut >= 0, f"Scope-carrying contradiction outside a boundary scope: {row}"
        payload = scope[cut + len("_boundary_"):]
        if payload.startswith("contradiction_"):
            assert payload == "contradiction_" + row[0], f"Contradiction scope does not match its result: {row}"
            seeds.add((row[0][1:] if row[0].startswith("!") else "!" + row[0], scope))
        else:
            assert payload.startswith("ordis_"), f"Unknown contradiction scope payload: {row}"
    return seeds


def complete_caption(row, readable, contradiction_seed=False, citation_urls=None, common_citation_urls=None):
    """
    @brief Render common notation for every displayed formal row.

    @details Rule applications retain their rule and substitutions as well as
    their result. Plain relations and structural scope rows also have a reading.
    Integration targets keep an explicit TO PROVE label in both notation modes.
    The seed of a proof by contradiction reads as an assumption, not as given.
    Definition unfoldings identify their recorded source in common notation
    before the expanded result, using the same scoped citation destination.

    @param row One complete formal proof row.
    @param readable Graph-specific mathematical notation renderer.
    @param contradiction_seed Whether the row is a contradiction seed
           (``contradiction_seeds``); only a ``task formulation`` row can be one.
    @param citation_urls Optional ordered proof destinations for inline rule
           and premise links, additional to the numbered citations.
    @param common_citation_urls Optional mode-specific destinations in the same source order.
    @return Complete common-notation HTML, without a per-line number.
    """
    assert not contradiction_seed or row[2] == "task formulation", f"Contradiction seed with tag {row[2]}"
    expression = row[0].removesuffix("_integration_goal")
    if row[0].endswith("_integration_goal"):
        return f"<span class='rf-label rf-target-label reader-prose'>TO PROVE:</span>{readable.formula(expression)}"
    if row[2] == "implication":
        result = readable.rule_application(
            row[0], row[3], row[5::2], citation_urls=citation_urls, include_result=True,
            common_citation_urls=common_citation_urls)
    else:
        reading = readable.formula(expression)
        result = f"<span class='rf-label rf-reads-label'>READS:</span>{reading}"
        if row[2] in ("expansion", "expansion for integration"):
            assert len(row) == 5, "An unfolding requires exactly one recorded source"
            source = row[3].removesuffix("_integration_goal")
            source_reading = readable.formula(source)
            source_data = (f' data-source-expression="{html.escape(source, quote=True)}"'
                           f' data-source-namespace="{html.escape(row[4], quote=True)}"')
            if citation_urls is not None:
                assert len(citation_urls) == 1, "An unfolding requires one citation destination"
                if citation_urls[0]:
                    source_reading = (
                        f'<a class="common-source-link expansion-source-link"'
                        f' href="{html.escape(citation_urls[0], quote=True)}"'
                        + (mode_link_attributes(citation_urls[0], common_citation_urls[0]) if common_citation_urls is not None else '')
                        + f'>{source_reading}</a>')
            result = (f'<span class="definition-unfolding"{source_data}>'
                      '<span class="rf-label">UNFOLDING:</span>'
                      + source_reading + '</span>' + result)
        elif row[2] in ("reformulated from", "incubator back reformulation"):
            result += (
                "<br><span class='rf-label'>REFORMULATED FROM:</span>"
                + readable.formula(row[3].removesuffix("_integration_goal"))
            )
    if row[2].startswith("reformulation for integration"):
        prose = "The construction is established from the cited components."
    elif contradiction_seed:
        prose = CONTRADICTION_SEED_PROSE
    else:
        assert row[2] in READER_PROSE, f"Missing common-notation prose for {row[2]}"
        prose = READER_PROSE[row[2]]
    return f'<span class="reader-prose">{prose}</span>' + result


def _free_witness_arguments(expression):
    """
    @brief Collect free argument names with exact lexical binder scope.

    @details A binder covers its own implication premise and conclusion. Names
    used only inside a nested binder are not uses of an outer witness. The parser
    supplies immutable formula nodes; no printed-name comparison is involved.

    @param expression One parsed formal expression.
    @return Set of free argument tokens, possibly empty for a closed formula.
    """
    result = set()
    pending = [(expression, frozenset())]
    while pending:
        node, bound = pending.pop()
        if isinstance(node, Atom):
            result.update(
                argument for argument in node.arguments if argument not in bound
            )
        elif isinstance(node, Conjunction):
            pending.extend((part, bound) for part in node.parts)
        elif isinstance(node, Negation):
            pending.append((node.inner, bound))
        else:
            assert isinstance(node, Implication), "Unknown formal expression"
            nested = bound | frozenset(node.bound_variables)
            pending.extend(((node.premise, nested), (node.conclusion, nested)))
    return result


def disintegration_witness_details(rows, block):
    """
    @brief Describe each used witness by both halves of its own existence.

    @details A negated implication !(>[x] A B) supplies A and not B for x.
    Use the exact binder that introduces the witness, preserving nested binders
    and cancelling the outer double negation of a negative conclusion. Names
    must occur free in a retained projection; unused and rebound names are not
    witnesses. Scan in proof order and retain each witness's first introduction.

    @param rows Complete reverse-stored processed proof section.
    @param block Disintegration node with its original members and namespace.
    @return Ordered dictionaries containing name, source and the two MPL halves.
    @invariant These are descriptions of recorded sources, never new proof rows.
    @see disintegration_witnesses
    """
    assert block["kind"] == "disintegration"
    details = []
    seen = set()
    for index in sorted(block["members"], reverse=True):
        row = rows[index]
        assert row[1] == block["namespace"], "A disintegration block cannot mix scopes"
        if row[2] != "disintegration":
            continue
        assert len(row) == 5, "Disintegration requires its single formal source"
        source = parse_mpl(row[3])
        if not isinstance(source, Negation) or not isinstance(source.inner, Implication):
            continue
        used = _free_witness_arguments(parse_mpl(row[0]))
        cursor = source.inner
        while isinstance(cursor, Implication):
            second = cursor.conclusion.inner if isinstance(cursor.conclusion, Negation) else Negation(cursor.conclusion)
            for name in cursor.bound_variables:
                if name in used and name not in seen:
                    details.append(dict(name=name, source=to_mpl(Negation(cursor)),
                                        first=to_mpl(cursor.premise), second=to_mpl(second)))
                    seen.add(name)
            cursor = cursor.conclusion
    return details


def disintegration_witnesses(rows, block):
    """
    @brief List the actual existential witnesses used by a disintegration block.

    @details Names follow their first retained projection in proof order. The
    details helper also retains the existence halves used by the header.

    @param rows Complete reverse-stored processed proof section.
    @param block Disintegration reader node with its original members.
    @return Deterministically ordered witness names.
    @invariant No witness is inferred from common notation or invented.
    @see disintegration_witness_details
    """
    return [entry["name"] for entry in disintegration_witness_details(rows, block)]


def product_kind(expression):
    """
    @brief Classify one disintegration product as a fact or a rule.

    @details Only an explicit positive outer MPL implication is a rule. A
    compact name stays a fact even when its common reading contains an arrow.

    @param expression Canonical product expression.
    @return `rule` for a positive outer implication, else `fact`.
    """
    return "rule" if isinstance(parse_mpl(expression), Implication) else "fact"


def disintegration_product_columns(expressions, readings):
    """
    @brief Present disintegration products in Facts and Rules columns.

    @details Only an explicit positive outer MPL implication is a rule
    (`product_kind`). Keep both representations when both are exported; no
    reading-based merge is performed. Original order is preserved within each
    category.

    @param expressions Canonical product expressions in their existing order.
    @param readings Already rendered product HTML in the same order.
    @return Two-column HTML with the existing block-products container.
    @invariant Every supplied product occurs once, with its reading intact.
    """
    assert len(expressions) == len(readings), "Every product requires one reading"
    groups = {"fact": [], "rule": []}
    for expression, reading in zip(expressions, readings, strict=True):
        kind = product_kind(expression)
        groups[kind].append(f'<span class="disintegration-product" data-product-expression="{html.escape(expression, quote=True)}">{reading}</span>')
    columns = []
    for kind, label in (("fact", "Facts"), ("rule", "Rules")):
        products = "".join(groups[kind]) if groups[kind] else '<span class="product-empty">None</span>'
        columns.append(f'<span class="product-category" data-product-kind="{kind}">'
                       f'<span class="product-category-title">{label}</span>'
                       f'<span class="product-list">{products}</span></span>')
    return '<span class="block-products disintegration-products">' + "".join(columns) + '</span>'


def axioms_card(anchor, items, witness_table):
    """
    @brief Show the axioms a proof uses as one card in common notation.

    @details Common notation does not mention the theorem's anchor; the
    products its disintegration hands to the proof are listed instead, the way
    a human proof lists the axioms it rests on. The card has a Facts and a
    Rules column, each only when it holds an item (`product_kind`), every item
    with its common-notation number in plain text and the fragment that
    citations of it land on (the item does not link to itself), followed by
    the witness table when the disintegration names witnesses.
    The items are numbered as common notation numbers its steps: first, facts
    before rules, ahead of the rows it shows.
    Mixed notation hides the card and shows the anchor row and its
    disintegration block instead.

    @param anchor Fragment identifier of the card.
    @param items Ordered tuples (expression, item fragment identifier,
           common-notation number, common reading HTML), one per exported product.
    @param witness_table Common witness table HTML, or empty text.
    @return Common-only card HTML.
    @invariant A card without items asserts: no card is shown when the proof
               uses no axiom.
    """
    assert items, "an axioms card lists at least one axiom"
    groups = {"fact": [], "rule": []}
    for expression, item, number, reading in items:
        groups[product_kind(expression)].append(
            f'<span class="disintegration-product axiom-item" id="{html.escape(item, quote=True)}"'
            f' data-product-expression="{html.escape(expression, quote=True)}">'
            f'<span class="axiom-number">({number})</span> {reading}</span>')
    columns = [
        f'<span class="product-category" data-product-kind="{kind}">'
        f'<span class="product-category-title">{label}</span>'
        f'<span class="product-list">{"".join(groups[kind])}</span></span>'
        for kind, label in (("fact", "Facts"), ("rule", "Rules")) if groups[kind]
    ]
    return (
        f'<div class="axioms-card" id="{html.escape(anchor, quote=True)}" data-block-kind="axioms">'
        '<span class="reader-block-kind">Axiomatic foundations used in this proof</span>'
        f'<div class="readable-grey"><span class="block-products disintegration-products axioms-products" data-columns="{len(columns)}">'
        + "".join(columns) + "</span>" + witness_table + "</div></div>"
    )


def witness_mpl_html(expression, witness, bound=frozenset()):
    """
    @brief Emphasize a witness's free occurrences in displayed MPL.

    @details Render the same canonical expression with escaped HTML, adding
    emphasis only to the complete argument token. Locally rebound names and
    longer names with the same prefix keep their ordinary weight. Formal
    expression attributes and proof identities are not modified.

    @param expression Canonical MPL string or parsed subtree during recursion.
    @param witness Nonempty free witness name to emphasize.
    @param bound Names bound by enclosing implications.
    @return Escaped MPL display with strong elements around the witness tokens.
    """
    assert witness, 'A witness name is required'
    node = parse_mpl(expression) if isinstance(expression, str) else expression
    if isinstance(node, Atom):
        arguments = [f'<strong class="witness-symbol">{html.escape(name)}</strong>'
                     if name == witness and name not in bound else html.escape(name)
                     for name in node.arguments]
        return '(' + html.escape(node.head) + '[' + ','.join(arguments) + '])'
    if isinstance(node, Conjunction):
        return '(&amp;' + ''.join(witness_mpl_html(part, witness, bound) for part in node.parts) + ')'
    if isinstance(node, Implication):
        nested = bound | set(node.bound_variables)
        return ('(&gt;[' + html.escape(','.join(node.bound_variables)) + ']'
                + witness_mpl_html(node.premise, witness, nested)
                + witness_mpl_html(node.conclusion, witness, nested) + ')')
    assert isinstance(node, Negation)
    return '!' + witness_mpl_html(node.inner, witness, bound)


def disintegration_witness_table(details, name_reading, expression_reading, witness_expression_reading=None):
    """
    @brief Show witness names beside both defining halves of their existences.

    @details The left column maps each witness to the right column's two
    expressions. Both notations use the same source records and polarity;
    rendering functions supply only the corresponding display spelling.

    @param details Ordered witness records from disintegration_witness_details.
    @param name_reading Renderer for one free witness name.
    @param expression_reading Renderer for one canonical MPL expression.
    @param witness_expression_reading Optional renderer taking expression and the current witness name.
    @return Witness label and two-column description table.
    @invariant Every listed witness has exactly two nonempty defining halves.
    """
    assert details, "A witness table requires at least one witness"
    names = html.escape(" ".join(entry["name"] for entry in details), quote=True)
    parts = ['<span class="reader-label">Witnesses used in proof:</span>',
             f'<span class="reader-witnesses" data-witnesses="{names}">']
    for entry in details:
        name, source = html.escape(entry["name"], quote=True), html.escape(entry["source"], quote=True)
        parts.append(f'<span class="witness-row" data-witness="{name}" data-existence="{source}">'
                     f'<span class="witness-name"><strong class="witness-symbol">{name_reading(entry["name"])}</strong> →</span>'
                     '<span class="witness-definition">')
        for half in ("first", "second"):
            expression = entry[half]
            assert expression, "A witness description requires both existence halves"
            parts.append(f'<span class="witness-half" data-half="{half}" data-expression="{html.escape(expression, quote=True)}">'
                         + '<span class="witness-half-content">' + (witness_expression_reading(expression, entry["name"]) if witness_expression_reading is not None else expression_reading(expression)) + '</span></span>')
        parts.append('</span></span>')
    return "".join(parts) + '</span>'


def number_label(mixed, common):
    """
    @brief Show a step or block number in the notation the reader has chosen.

    @details Mixed notation numbers every formal row and block; common notation
    numbers only what it shows, so the two can differ. Both numbers are written,
    each in a span the notation mode shows or hides (`number-mixed`,
    `number-common`); equal numbers are written once.

    @param mixed Mixed-notation number, a step number or a dotted block number.
    @param common Common-notation number of the same step or block.
    @return HTML text of the number.
    """
    if str(mixed) == str(common):
        return html.escape(str(mixed))
    return (f'<span class="number-mixed">{html.escape(str(mixed))}</span>'
            f'<span class="number-common">{html.escape(str(common))}</span>')


def step_link(index, anchors, numbers, common_step=None):
    """
    @brief Link one displayed proof step by its number.

    @details A hidden repeat is linked through the row it repeats, whose anchor
    and number it shares (`repeated_rows`). Common notation numbers only what it
    shows, so a step can have another number and, when common notation shows
    it elsewhere (an axioms-card item, the source of a hidden symmetry row),
    another destination there. The link then carries both, and the notation
    script swaps its text and destination (`mode_link_attributes`).

    A step common notation shows on the axioms card reads "axiom N" there.

    @param index Row index of the step.
    @param anchors Row index to the HTML anchor of each displayed row.
    @param numbers Row index to the displayed step number of each displayed row.
    @param common_step Optional row index to the pair of its common-notation
           fragment and link text ("step N" or "axiom N"); without it the link
           has one numbering.
    @return HTML link text "step N" to the step's anchor.
    """
    mixed, label = f"#{anchors[index]}", f"step {numbers[index]}"
    if common_step is None:
        return f'<a href="{mixed}">{label}</a>'
    common_url, common_label = common_step(index)
    swapped = common_label if common_label != label else None
    return f'<a href="{mixed}"{mode_link_attributes(mixed, common_url, swapped)}>{label}</a>'


def common_list(items):
    """
    @brief Join links with commas so that the links common notation omits disappear there with their commas.

    @details Every link shows where both notations are shown. Where only
    common notation is shown, a link it omits (a step it does not show, such as
    a copy identity, `common_proof_view.common_view_plan`, or a block that shows
    none of its rows) is hidden together with the comma before it
    (`data-common-omitted`), and the comma before the first link that stays is
    hidden too when every link before it is omitted. The list then reads
    "step 3, step 7" in common notation, never ", step 7" or "step 3, , step 7".

    @param items Sequence of pairs of a link's HTML and whether common notation omits it, in display order.
    @return HTML of the comma-separated list; where every link is omitted, nothing shows in common notation.
    @invariant The list is not empty (asserted).
    """
    assert items, "an empty list of links"
    first_kept = next((k for k, (_, omitted) in enumerate(items) if not omitted), None)
    parts = []
    for k, (link, omitted) in enumerate(items):
        separator = ", " if k else ""
        if omitted:
            parts.append(f'<span data-common-omitted="true">{separator}{link}</span>')
        elif k == first_kept and separator:
            parts.append(f'<span data-common-omitted="true">{separator}</span>{link}')
        else:
            parts.append(separator + link)
    return "".join(parts)


def step_list(indices, anchors, numbers, common_step=None, common_omitted=None):
    """
    @brief Link a list of displayed proof steps, comma-separated, each as `step_link` links it.

    @details A step that common notation omits (`common_omitted`) keeps its
    link to its displayed row where both notations are shown and is hidden
    where only common notation is shown (`common_list`); it is never resolved
    through `common_step`, which has no common-notation target for it.

    @param indices Row indices of the steps, in display order.
    @param anchors Row index to the HTML anchor of each displayed row.
    @param numbers Row index to the displayed step number of each displayed row.
    @param common_step Optional row index to its common-notation fragment and link text (`step_link`).
    @param common_omitted Optional predicate: whether common notation omits a row; without it no step is omitted.
    @return HTML of the list.
    @invariant The list is not empty (asserted by `common_list`).
    """
    items = []
    for index in indices:
        omitted = common_omitted is not None and common_omitted(index)
        items.append((step_link(index, anchors, numbers, None if omitted else common_step), omitted))
    return common_list(items)


def block_link(node, common=True):
    """
    @brief Link one numbered reader block by its number.

    @details The numbers and the anchor are the ones the reader's numbering
    pass assigned; a block that shows no row has neither and is never linked.
    Common notation numbers only the blocks it shows; when that number differs,
    the link carries it and the notation script swaps the text
    (`mode_link_attributes`). A link in text that common notation hides
    (`common_list`, `data-common-omitted`) has no common-notation number to
    carry: it links the block by its number in both notations.

    @param node Reader block after numbering, with its `number` and `common_number`.
    @param common False for a link in text that common notation hides.
    @return HTML link text "block N" to the block's header.
    @invariant A link common notation shows, to a block common notation does not show, asserts.
    """
    if not common:
        return f'<a href="#{node["anchor"]}">block {node["number"]}</a>'
    assert node["common_number"] is not None, "a header links a block common notation does not show"
    mixed = f'#{node["anchor"]}'
    common_label = f'block {node["common_number"]}' if node["common_number"] != node["number"] else None
    return f'<a href="{mixed}"{mode_link_attributes(mixed, mixed, common_label)}>block {node["number"]}</a>'


def firing_links(plan):
    """
    @brief Pair every firing of the induction hypothesis with its reader blocks.

    @details A firing has one firing block in its own scope, a preparation
    inside it when steps precede the firing, and one preparation block in
    each enclosing scope holding steps that lead to it
    (`proof_reader.reader_plan`).

    @param plan Reader tree.
    @return Pair of mappings: firing row to its firing block, and firing row to
            the list of its preparation blocks, outermost first.
    @invariant Every preparation has the firing block of its firing (asserted).
    """
    firing_blocks, preparations = {}, defaultdict(list)
    pending = [plan]
    while pending:
        node = pending.pop()
        if node["kind"] == "row":
            continue
        pending.extend(node["children"])
        if node["kind"] == "firing":
            firing_blocks[node["firing"]] = node
        elif node["kind"] == "preparation":
            preparations[node["firing"]].append(node)
    for firing, blocks in preparations.items():
        assert firing in firing_blocks, "a preparation without the firing block of its firing"
        blocks.sort(key=lambda block: block["namespace"].count("_boundary_"))
    return firing_blocks, preparations


def finishing_block(premise, firing_block, preparations):
    """
    @brief Find the block that finishes one premise of a hypothesis firing.

    @details A premise is finished in the preparation that establishes it, or
    in the firing block when it is one of its steps; otherwise it is a fact the
    firing takes from elsewhere.

    @param premise Row index of the premise.
    @param firing_block Firing block of the firing.
    @param preparations Preparation blocks of the firing.
    @return The finishing block, or None for a premise finished in no block of the firing.
    """
    for block in preparations:
        if premise in block["parts"]["established"]:
            return block
    return firing_block if premise in firing_block["members"] else None


def firing_header(node, outputs, formal, common, preparations, anchors, numbers, common_step=None,
                  common_omitted=None):
    """
    @brief Compose the header lines of a firing-of-induction-hypothesis block.

    @details The block lies in the firing's own scope and ends with the firing,
    its goal; the header shows the firing's result. When steps leading to the
    firing lie in enclosing scopes, their preparation blocks hold them
    (`preparation_header`); a nested preparation holds this block's own work
    before the firing. One line
    per premise, numbered as the firing cites them, says where the premise is
    finished and which preparation started it with which steps. Headers
    summarize recorded steps and add no inference. A started step common
    notation omits (a copy identity) is named only where both notations are
    shown (`step_list`); a preparation that started the premise with such
    steps alone is named there only.

    @param node Firing reader block (`proof_reader.reader_plan`), numbered.
    @param outputs Row indices shown as the block's products: the firing alone.
    @param formal Rendered MPL product of the block.
    @param common Rendered common-notation product of the block.
    @param preparations Preparation blocks of the firing, outermost first.
    @param anchors Row index to the HTML anchor of each displayed row.
    @param numbers Row index to the displayed step number of each displayed row.
    @param common_step Optional row index to its common-notation fragment and number (`step_link`).
    @param common_omitted Optional predicate: whether common notation omits a row (`step_list`).
    @return Pair of the MPL header and the common-notation header.
    @invariant The block's goal and only product is its firing (asserted).
    """
    assert node["kind"] == "firing"
    assert node["goal"] == node["firing"] and outputs == [node["firing"]]
    label = '<span class="reader-label">Result:</span> '
    formal, common = label + formal, label + common
    if not preparations:
        return formal, common
    premises = preparations[0]["parts"]["premises"]
    lines = ""
    for k, premise in enumerate(premises, start=1):
        if isinstance(premise, tuple):
            expression, _scope = premise
            lines += (f'<span class="reader-prose">Premise {k} of {len(premises)} — '
                      f'<code>{html.escape(expression)}</code> holds by reflexivity.</span>')
            continue
        finished_in = finishing_block(premise, node, preparations)
        if finished_in is node:
            where = f"finished here at {step_link(premise, anchors, numbers, common_step)}"
        elif finished_in is not None:
            where = f"finished in {block_link(finished_in)} at {step_link(premise, anchors, numbers, common_step)}"
        else:
            where = f"taken from {step_link(premise, anchors, numbers, common_step)}"
        starts = ""
        for block in preparations:
            facts = dict(block["parts"]["contributions"]).get(premise, [])
            if facts:
                ordered = sorted((f for f, _ in facts), key=lambda f: numbers[f])
                steps = step_list(ordered, anchors, numbers, common_step, common_omitted)
                if common_omitted is not None and all(common_omitted(fact) for fact in ordered):
                    starts += (f'<span data-common-omitted="true">started in {block_link(block, common=False)} '
                               f'({steps}), </span>')
                else:
                    starts += f"started in {block_link(block)} ({steps}), "
        lines += (f'<span class="reader-prose">Premise {k} of {len(premises)} — '
                  f"{starts}{where}.</span>")
    return formal + lines, common + lines


def preparation_header(node, rows, formal_of, common_of, firing_block, preparations, anchors, numbers, common_row_of=None,
                       common_step=None, common_omitted=None):
    """
    @brief Compose the header lines of a preparation of the induction hypothesis.

    @details A preparation block holds steps leading to a firing of the
    hypothesis, in its own scope or an enclosing one (`proof_reader.prepared_parts`). Its
    header names each part of the firing it prepares, numbered as the firing
    cites its premises, and says what the block finishes and what it only
    starts: "Prepares premise k of n — finished in this block" for a premise
    established inside it, "Contributes to premise k of n — started in this
    block, finished in block B at step C" for a premise completed in a deeper
    block from facts this block hands on (those steps carry markers,
    `prepared_marks`). It ends with the block and the step where the
    hypothesis fires. Headers summarize recorded steps and add no inference.
    A started step common notation omits (a copy identity) is named only where
    both notations are shown (`step_list`); a line naming such steps alone is
    shown there only.

    @param node Preparation reader block (`proof_reader.reader_plan`), numbered.
    @param rows Complete processed chapter in reader storage order.
    @param formal_of Callable rendering an expression in MPL.
    @param common_of Callable rendering an expression in common notation.
    @param common_row_of Optional row-index renderer preserving each premise's own copy scope.
    @param firing_block Firing block of the preparation's firing, numbered.
    @param preparations Preparation blocks of the firing, outermost first.
    @param anchors Row index to the HTML anchor of each displayed row.
    @param numbers Row index to the displayed step number of each displayed row.
    @param common_step Optional row index to its common-notation fragment and number (`step_link`).
    @param common_omitted Optional predicate: whether common notation omits a row (`step_list`).
    @return Pair of the MPL header and the common-notation header.
    @invariant A preparation has no goal and never contains the firing row.
    """
    assert node["kind"] == "preparation" and "goal" not in node
    parts = node["parts"]
    total = len(parts["premises"])
    started = dict(parts["contributions"])
    formal = common = ""
    for k, premise in enumerate(parts["premises"], start=1):
        if premise in parts["established"]:
            label = f"Prepares premise {k} of {total} — finished in this block:"
        elif premise in started:
            finished_in = finishing_block(premise, firing_block, preparations)
            place = f" in {block_link(finished_in)}" if finished_in is not None else ""
            label = (f"Contributes to premise {k} of {total} — started in this block, finished{place} at "
                     f"{step_link(premise, anchors, numbers, common_step)}:")
        else:
            continue
        label = f'<span class="reader-label">{label}</span> '
        expression = rows[premise][0]
        formal += label + '<span class="block-products">' + formal_of(expression) + "</span>"
        common += label + '<span class="block-products">' + (common_row_of(premise) if common_row_of is not None else common_of(expression)) + "</span>"
        if premise in parts["established"]:
            for earlier in preparations:
                facts = dict(earlier["parts"]["contributions"]).get(premise, [])
                if facts:
                    ordered = sorted((f for f, _ in facts), key=lambda f: numbers[f])
                    steps = step_list(ordered, anchors, numbers, common_step, common_omitted)
                    alone = common_omitted is not None and all(common_omitted(fact) for fact in ordered)
                    hidden = ' data-common-omitted="true"' if alone else ""
                    continued = (f'<span class="reader-prose"{hidden}>Premise {k} of {total} — '
                                 f'started in {block_link(earlier, common=not alone)} ({steps}); finished here at '
                                 f'{step_link(premise, anchors, numbers, common_step)}.</span>')
                    formal += continued
                    common += continued
    prose = (
        f'<span class="reader-prose">The hypothesis fires in {block_link(firing_block)} at '
        f'{step_link(node["firing"], anchors, numbers, common_step)}.</span>'
    )
    return formal + prose, common + prose


def displayed_users(users, repeats, citers):
    """
    @brief Resolve the steps citing a fact to the ones the reader sees.

    @details A hidden repeat (`repeated_rows`) is not shown; the steps citing
    it stand for it, followed until a shown step is reached.

    @param users Row indices citing the fact.
    @param repeats Hidden repeat row index to the earlier row it repeats.
    @param citers Row index to the set of the row indices citing it.
    @return Set of shown row indices standing for the users.
    @invariant Some shown step stands for the users (asserted).
    """
    found, pending, seen = set(), list(users), set()
    while pending:
        user = pending.pop()
        if user in seen:
            continue
        seen.add(user)
        if user in repeats:
            pending.extend(citers[user])
        else:
            found.add(user)
    assert found, "a cited fact reaches no shown step"
    return found


def prepared_marks(firing_blocks, preparations, repeats, citers, anchors, numbers, common_step=None,
                   common_omitted=None):
    """
    @brief Mark the steps that finish or start the premises of a hypothesis firing.

    @details In every preparation block (`proof_reader.prepared_parts`) each
    such step gets one line per premise it serves, linking the preparations
    that started a premise when this block finishes it: a premise finished inside
    the block ("Premise k of n — finished here; the hypothesis fires in block
    B at step F"), or a fact handed on to a premise only started in the block
    ("Contributes to premise k of n — started here, finished in block B at step
    C; used at step U", U the first displayed step citing it toward that
    premise). In the firing block, a premise that a preparation started and
    the firing block finishes is marked "Premise k of n — finished here;
    started in block P". When the marked step lies inside a nested block, that
    block's title carries the same line led by the step's link, so an unfolded
    block shows every finished and started part among its own lines. A marked
    step hidden as a repeat is marked on the row it repeats, which lies in the
    same block, and a hidden user is followed to the shown steps citing it
    (`displayed_users`). Each line records its state, `finished` or
    `started`, which styles it. Where only common notation is shown, a step it
    omits (a copy identity, `common_omitted`) has its row hidden with the row's
    lines, a nested block's line led by such a step is hidden, and a
    preparation that started a premise with such steps alone is not named as a
    starter (`common_list`).

    @param firing_blocks Firing row to its firing block (`firing_links`), numbered.
    @param preparations Firing row to its preparation blocks, outermost first.
    @param repeats Hidden repeat row index to the earlier row it repeats.
    @param citers Row index to the set of the row indices citing it.
    @param anchors Row index to the HTML anchor of each displayed row.
    @param numbers Row index to the displayed step number of each displayed row.
    @param common_step Optional row index to its common-notation fragment and number (`step_link`).
    @param common_omitted Optional predicate: whether common notation omits a row; without it no step is omitted.
    @return Pair of mappings: row index to its marker lines, and the identity
            (`id`) of a nested block to its marker lines; a line is a triple of
            its state, its HTML text and whether common notation hides it.
    """
    rows_marked, cards_marked = defaultdict(list), defaultdict(list)

    def omitted(index):
        return common_omitted is not None and common_omitted(index)

    def mark(block, index, state, text):
        shown = repeats.get(index, index)
        assert shown in block["members"], "a marked step repeats a row outside its block"
        rows_marked[shown].append((state, text, False))
        holder = next(child for child in block["children"] if shown in child["members"])
        if holder["kind"] != "row":
            hidden = omitted(shown)
            link = step_link(shown, anchors, numbers, None if hidden else common_step)
            cards_marked[id(holder)].append((state, f"At {link}: {text}", hidden))

    def starter_links(starters, premise):
        # A starter whose facts toward the premise are all omitted is named where both notations are shown only.
        items = []
        for starter in starters:
            alone = all(omitted(fact) for fact, _ in dict(starter["parts"]["contributions"])[premise])
            items.append((block_link(starter, common=not alone), alone))
        links = common_list(items)
        return links, all(alone for _, alone in items)

    for firing, blocks in preparations.items():
        firing_block = firing_blocks[firing]
        fires = f"{block_link(firing_block)} at {step_link(firing, anchors, numbers, common_step)}"
        premises = blocks[0]["parts"]["premises"]
        total = len(premises)
        for block in blocks:
            parts = block["parts"]
            for premise in parts["established"]:
                k = premises.index(premise) + 1
                starters = [earlier for earlier in blocks
                            if premise in dict(earlier["parts"]["contributions"])]
                started = ""
                if starters:
                    links, alone = starter_links(starters, premise)
                    started = (f'<span data-common-omitted="true">; started in {links}</span>' if alone
                               else f"; started in {links}")
                mark(block, premise, "finished",
                     f"Premise {k} of {total} — finished here{started}; the hypothesis fires in {fires}.")
            for premise, facts in parts["contributions"]:
                k = premises.index(premise) + 1
                finished_in = finishing_block(premise, firing_block, blocks)
                place = f" in {block_link(finished_in)}" if finished_in is not None else ""
                for fact, users in facts:
                    first = min(displayed_users(users, repeats, citers), key=lambda user: numbers[user])
                    mark(block, fact, "started",
                         f"Contributes to premise {k} of {total} — started here, finished{place} at "
                         f"{step_link(premise, anchors, numbers, common_step)}; used at "
                         f"{step_link(first, anchors, numbers, common_step)}.")
        for k, premise in enumerate(premises, start=1):
            starters = [block for block in blocks if premise in dict(block["parts"]["contributions"])]
            if starters and finishing_block(premise, firing_block, blocks) is firing_block:
                links, alone = starter_links(starters, premise)
                started = (f'<span data-common-omitted="true">; started in {links}</span>' if alone
                           else f"; started in {links}")
                mark(firing_block, premise, "finished", f"Premise {k} of {total} — finished here{started}.")
    return rows_marked, cards_marked


def marker_html(lines):
    """
    @brief Render the marker lines of one step or nested block.

    @details Each line becomes one block element styled by its state, so a
    finished premise and a started one look different in both notations. A
    line common notation hides (led by a step it omits, `prepared_marks`)
    carries `data-common-omitted` and shows only where both notations are shown.

    @param lines Sequence of triples of a state (`finished` or `started`), HTML text and whether common notation hides the line.
    @return HTML of the marker lines, empty text for none.
    @invariant Every state is `finished` or `started` (asserted).
    """
    assert all(state in ("finished", "started") for state, _, _ in lines)
    omitted = ' data-common-omitted="true"'
    return "".join(
        f'<div class="prepared-part prepared-{state}"{omitted if hidden else ""}>{text}</div>'
        for state, text, hidden in lines
    )


def pack_case_refutations(plan, receipts, rows, edges):
    """
    @brief Put each OR case's closing refutation inside its reader card.

    @details The refutation is recorded at the parent scope because it discharges
    the case assumption. Its displayed row belongs at the end of that case's
    card, also when another case cites it (interleaved case analyses): such a
    link opens the card at its closing row, a row of the parent scope. Move the
    row once and mark its leaf (`receipt`), so the page can tell the closing
    row from the case's own reasoning; then schedule the reader units with
    their original dependency edges, so outside prerequisites precede the
    completed card; the main scope still opens with its given units
    (`proof_reader.given_units`). Stored rows, namespaces, source identifiers
    and the processed graph stay unchanged. Empty operation wrappers disappear
    after their sole row moves.

    @param plan Reader tree built from the processed proof, modified in place.
    @param receipts OR-disintegration namespace to its closing refutation row.
    @param rows Original formal proof rows, with their recorded namespaces.
    @param edges Original producer-to-consumer dependency pairs.
    @return None.
    @invariant Every row appears once and every dependency precedes its consumer.
    @invariant A refutation row closes exactly one displayed case, and only a
               packed refutation's leaf carries the `receipt` mark.
    """
    assert len(set(receipts.values())) == len(receipts), "one refutation closes several case cards"
    nodes, pending = [], [plan]
    while pending:
        node = pending.pop()
        if node["kind"] != "row":
            nodes.append(node)
            pending.extend(node["children"])
    cases = {node["namespace"]: node for node in nodes if node["kind"] == "ordis"}
    for namespace, receipt in receipts.items():
        assert namespace in cases, "refuted case has no reader card"
        case = cases[namespace]
        assert rows[receipt][2] == "contradiction"
        holders = [(node, child) for node in nodes for child in node["children"]
                   if child["kind"] == "row" and child["index"] == receipt]
        assert len(holders) == 1, "refutation must have exactly one reader row"
        parent, row = holders[0]
        assert parent is not case, "case refutation has already been packed"
        parent["children"].remove(row)
        row["receipt"] = True
        case["children"].append(row)
        case["refutation"] = receipt

    incoming, outgoing = defaultdict(set), defaultdict(set)
    for producer, consumer in edges:
        incoming[consumer].add(producer)
        outgoing[producer].add(consumer)
    by_key = {(row[0], row[1]): i for i, row in enumerate(rows)}
    for node in reversed(nodes):
        children = [child for child in node["children"] if child["members"]]
        terminal = (0 if node["kind"] == "root" else
                    node["goal"] if node["kind"] in ("integration", "firing") else
                    node.get("refutation"))
        first = given_units(children, rows, anchor_given(rows, range(len(rows)))) if node["kind"] == "root" else ()
        node["children"] = schedule_nodes(children, edges, terminal, first=first)
        node["members"] = frozenset(i for child in children for i in child["members"])
        if node["kind"] == "preparation":
            node["parts"] = prepared_parts(rows, node["firing"], node["members"], by_key, incoming, outgoing)
            node["outputs"] = sorted(node["parts"]["established"], reverse=True)
    order = expanded_rows(plan)
    assert sorted(order) == list(range(len(rows))), "case packing changed formal row coverage"
    positions = {index: position for position, index in enumerate(order)}
    assert all(positions[a] < positions[b] for a, b in edges), "case packing introduced a forward dependency"
    assert order[-1] == 0, "case packing moved the final proof goal"


def render_reader_proof(rows, prefix, generator, known_theorems, known_theorem_keys=None):
    """
    @brief Render the complete checked proof as nested collapsible operations.

    @details Public products have header anchors for formal citations.
    Common-notation citations always target the retained derivation row, allowing
    navigation to reveal it through every enclosing collapsed block.
    Common notation owns its right citation column and left row/total badge.
    A row whose common notation repeats an earlier row shown in its scope or an
    enclosing one (`repeated_rows`) is not shown; its citations carry the number
    and anchor of that earlier row, and a block left without a shown row is not
    drawn. A refuted OR case includes its parent-scope closing row, marked
    `data-case-receipt`, also when another case cites it; a final
    presentation-only scheduling pass places the card after its prerequisites.

    @param rows Complete processed proof section in reverse storage order.
    @param prefix Unique chapter and section identifier.
    @param generator HTML module providing graph-specific notation and theorem links.
    @param known_theorems Complete theorem registry including external statements.
    @param known_theorem_keys Alpha keys of exactly that registry, computed once by a
           caller that renders many chapters; computed here when not supplied.
    @return HTML section with formal rows, common notation and reader-only headers.
    @invariant Every proof row that is neither an import nor a repeat has exactly
               one rendered row and caption; a repeat is cited as the row it repeats.
    """
    if known_theorem_keys is None:
        known_theorem_keys = theorem_alpha_keys(known_theorems)
    citation_sources = resolved_citations(rows, known_theorems, known_theorem_keys)
    edges = {
        (source, consumer)
        for consumer, citations in citation_sources.items()
        for kind, source in citations
        if kind == "local"
    }
    plan = reader_plan(rows, edges)
    order = expanded_rows(plan)
    assert order == list(
        range(len(rows) - 1, -1, -1)
    ), "HTML tree differs from processed order"
    readable = generator._readable_form_for_render
    cached_mpl_clickable = getattr(generator, "_mpl_clickable_html", None)
    local_mpl_cache = {}
    row_indices = {(row[0], row[1]): index for index, row in enumerate(rows)}
    seeds = contradiction_seeds(rows)
    public = {}
    scopes = {}
    scope_titles = {}
    _, parsed_scopes = generator._partition_stack_subproofs(rows)
    pending_scopes = list(parsed_scopes)
    while pending_scopes:
        scope = pending_scopes.pop()
        scope_titles[scope["ns"]] = scope["title_info"]
        pending_scopes.extend(scope["nested_subproofs"])
    pending = [plan]
    while pending:
        node = pending.pop()
        if node["kind"] == "row":
            continue
        if node["kind"] in ("root", "subproof", "orint", "ordis"):
            info = scope_titles.get(node["namespace"], {})
            goal_expression = info.get("goal_expr")
            if info.get("goal_kind") == "contradiction":
                scopes[node["namespace"]] = None
            elif goal_expression:
                scopes[node["namespace"]] = next(
                    (
                        i
                        for i in sorted(node["members"])
                        if rows[i][1] == node["namespace"]
                        and generator._norm_expr(rows[i][0])
                        == generator._norm_expr(goal_expression)
                    ),
                    None,
                )
            else:
                scopes[node["namespace"]] = node["goal"]
        pending.extend(node["children"])
    achieved_goals = {index for index in scopes.values() if index is not None}
    refutation_receipts = {}
    for namespace, info in scope_titles.items():
        if info.get("goal_kind") == "contradiction":
            receipts = [index for index, row in enumerate(rows)
                        if row[1] == info["refutation_namespace"]
                        and row[2] == "contradiction" and row[0] == info["refuted_case"]]
            assert len(receipts) == 1, "A refuted case must have one recorded closing receipt"
            refutation_receipts[namespace] = receipts[0]
            achieved_goals.add(receipts[0])
    case_receipts = {namespace: receipt for namespace, receipt in refutation_receipts.items()
                     if namespace.rsplit("_boundary_", 1)[-1].startswith("ordis_")}
    if case_receipts:
        pack_case_refutations(plan, case_receipts, rows, edges)
        order = expanded_rows(plan)
    comparison = readable.presentation_base
    repeats = repeated_rows(
        rows, order, comparison.formula,
        lambda row: comparison.rule_application(row[0], row[3], row[5::2], result_only=True),
        achieved=achieved_goals)
    view = common_view_plan(rows, plan, citation_sources)
    scoped_readable = {namespace: readable.presentation(copy_aliases=aliases, collapse_copies=True)
                       for namespace, aliases in view["copies"].items()}
    visible = [i for i in order if rows[i][2] != "theorem" and i not in repeats]
    common_visible = set(visible) - view["hidden"]
    common_main_rows = sum(bool(child["members"] & common_visible) for child in plan["children"])
    numbers = {i: j + 1 for j, i in enumerate(visible)}
    anchors = {i: f"{prefix}-entry{i}" for i in visible}
    for index, earlier in repeats.items():
        numbers[index] = numbers[earlier]
        anchors[index] = anchors[earlier]
    # Common notation numbers only what it shows: the axioms card's items first
    # (facts, then rules, as the card lists them), then every row it shows. A
    # product repeating another product (`repeated_rows`) reads the same and is
    # listed once, under the product it repeats.
    axioms = next((child for child in plan["children"]
                   if child.get("axioms") and child["outputs"] and displayed(child, rows, repeats)), None)
    card_items = [] if axioms is None else sorted(
        (index for index in axioms["outputs"] if repeats.get(index) not in axioms["outputs"]),
        key=lambda index: product_kind(rows[index][0].removesuffix("_integration_goal")) == "rule")
    card_set = frozenset(card_items)
    common_order = card_items + [i for i in visible if i in common_visible]
    common_numbers = {i: j + 1 for j, i in enumerate(common_order)}
    for index, earlier in repeats.items():
        if earlier in common_numbers:
            common_numbers[index] = common_numbers[earlier]

    def axiom_item(index):
        """
        @brief Name the fragment of one axioms-card item.
        @details The card lists the products of the anchor's disintegration (`axioms_card`).
        @param index Row index of an exported product of that disintegration.
        @return Fragment identifier, unique in the page.
        """
        return f"{prefix}-axiom{index}"

    def card_item_of(index):
        """
        @brief Find the axioms-card item that shows one exported product.
        @details A product repeating another product is listed under that one.
        @param index Row index of an exported product of the anchor's disintegration.
        @return Row index of the card item showing it.
        @invariant A product without its card item asserts.
        """
        item = index if index in card_set else repeats.get(index)
        assert item in card_set, f"an axiom without its card item: {rows[index][0]}"
        return item

    def common_step(index):
        """
        @brief Locate a step a block header names as common notation shows it.
        @details The step resolves through the common-only aliases (`common_source`):
        an anchor product to its axioms-card item, a symmetry row to its source.
        @param index Row index of the step.
        @return Pair of the step's common-notation fragment and its link text,
                "axiom N" for an axioms-card item, else "step N".
        @invariant A step common notation does not show asserts.
        """
        kind, source = common_source(index, view, repeats)
        assert kind in ("local", "axiom"), f"a header names a step common notation does not show: {rows[index][0]}"
        if kind == "axiom":
            item = card_item_of(source)
            return "#" + axiom_item(item), f"axiom {common_numbers[item]}"
        return "#" + anchors[source], f"step {common_numbers[source]}"

    def common_omitted(index):
        """
        @brief Whether common notation omits a step a header lists (a copy identity, `common_view_plan`).
        @param index Row index of the step.
        @return True when the step resolves to an omitted row (`common_source`).
        """
        return common_source(index, view, repeats)[0] == "omitted"

    # A row reaching a goal concludes its scope and is shown even when it reads
    # like an earlier row (`repeated_rows`, its `achieved` rows).
    assert achieved_goals.isdisjoint(repeats), "an achieved goal repeats an earlier row"
    match = re.fullmatch(r"c(\d+)s(\d+)", prefix)
    section = f"{match[1]}.{int(match[2]) + 1}" if match else prefix or "1"

    def assign(node, number, common_number):
        """
        @brief Assign hierarchical block numbers and exported-product anchors.

        @details Row identities remain independent of presentation numbering. A
        block that shows no row is not drawn and gets no number. Common
        notation numbers only the blocks it shows; a block it hides has no
        common number.

        @param node Reader node to annotate.
        @param number Hierarchical section number.
        @param common_number Hierarchical number in common notation, or None.
        @return None.
        """
        node["number"] = number
        node["common_number"] = common_number
        node["anchor"] = f"{prefix}-block-{number.replace('.', '-')}"
        for index in node.get("outputs", []):
            public.setdefault(index, []).append(node)
        ordinal = common_ordinal = 0
        for child in node.get("children", []):
            if child["kind"] != "row" and displayed(child, rows, repeats):
                ordinal += 1
                shown = common_number is not None and bool(child["members"] & common_visible)
                common_ordinal += shown
                assign(child, f"{number}.{ordinal}", f"{common_number}.{common_ordinal}" if shown else None)

    assign(plan, section, section)
    firing_blocks, preparations = firing_links(plan)
    citers = defaultdict(set)
    for producer, consumer in edges:
        citers[producer].add(consumer)
    rows_marked, cards_marked = prepared_marks(firing_blocks, preparations, repeats, citers, anchors, numbers,
                                               common_step, common_omitted)

    def target(index, consumer):
        """
        @brief Resolve a local citation to its row or closed public header.

        @details A consumer inside a block can inspect its own primitive rows.
        Consumers outside land on the outermost header exporting that product.

        @param index Producer row index.
        @param consumer Consumer row index, or None for a header input.
        @return Local fragment or external theorem URL.
        """
        if rows[index][2] == "theorem":
            return (generator._resolve_theorem_target(rows[index][0])
                    or generator._resolve_sibling_theorem_target(rows[index][0]))
        for block in public.get(index, []):
            if consumer not in block["members"]:
                return "#" + block["anchor"]
        return "#" + anchors[index]

    def common_reference(index):
        """
        @brief Resolve a cited row for common-only presentation.
        @details Common notation cites by its own numbers (`common_numbers`); an
        axioms-card item reads "axiom N", as a theorem reads "chapter N".
        @param index Actual source index before display aliases.
        @return Common destination and citation label, or None and empty text.
        """
        kind, source = common_source(index, view, repeats)
        if kind == "omitted":
            return None, ""
        if kind == "axiom":
            item = card_item_of(source)
            return "#" + axiom_item(item), f"axiom {common_numbers[item]}"
        if kind == "theorem":
            url = generator._resolve_theorem_target(source) or generator._resolve_sibling_theorem_target(source)
            return url, theorem_citation_label(url)
        assert kind == "local"
        url = "#" + anchors[source] if source in anchors else target(source, None)
        return url, str(common_numbers[source]) if source in common_numbers else theorem_citation_label(url)

    def common_target_attributes(index):
        """
        @brief Annotate a hidden row so old fragment and header links can resolve it.
        @details Private anchor-construction work has no common destination.
        @param index Displayed row index.
        @return Escaped destination metadata, or empty attributes for a retained row.
        """
        if index not in view["hidden"]:
            return ""
        url, label = common_reference(index) if index in view["aliases"] or index in view["omitted"] else (None, "")
        return (f' data-common-target="{html.escape(url or "", quote=True)}"'
                f' data-common-reference-label="{html.escape(label, quote=True)}"')

    def citations(row, consumer):
        """
        @brief Collect the row's own proof citations with independent link labels.

        @details Integration templates are targets, not derived proof premises;
        unproved optional OR companions have no fabricated proof link.

        @param row Formal row whose dependency cells are displayed.
        @param consumer Consumer row index.
        @return Ordered source tuples with formal and both readable-view destinations and labels.
        """
        result = []
        for (expression, namespace), (kind, index) in zip(
            zip(row[3::2], row[4::2]), citation_sources[consumer], strict=True
        ):
            if kind == "local":
                url = target(index, consumer)
                label = str(numbers[index]) if index in numbers else theorem_citation_label(url)
            else:
                assert kind in ("theorem", "template", "optional", "reflexivity")
                url = (
                    (generator._resolve_theorem_target(expression)
                     or generator._resolve_sibling_theorem_target(expression))
                    if kind == "theorem"
                    else None
                )
                label = "reflexivity" if kind == "reflexivity" else theorem_citation_label(url)
            common_url = (
                "#" + anchors[index] if kind == "local" and index in anchors else url
            )
            common_only_url, common_only_label = common_url, label
            if kind == "local" and consumer not in view["hidden"]:
                common_only_url, common_only_label = common_reference(index)
            result.append((expression, namespace, url, label, common_url, common_only_url, common_only_label))
        return result

    def mpl(expression, witness=None):
        """
        @brief Render an expandable MPL expression without an implicit outer link.

        @details All proof citation destinations are assigned explicitly.

        @param expression Exact formal expression.
        @param witness Optional free witness name to emphasize in the visible MPL only.
        @return Escaped interactive MPL span.
        """
        if witness is None:
            if cached_mpl_clickable is not None:
                return cached_mpl_clickable(expression)
            cached = local_mpl_cache.get(expression)
            if cached is not None:
                return cached
        escaped = html.escape(expression, quote=True)
        parts = html.escape(generator._extract_expr_parts(expression), quote=True)
        shown = (generator._strip_i_prefix(witness_mpl_html(expression, witness)) if witness is not None
                 else html.escape(generator._strip_i_prefix(expression)))
        rendered = (
            f'<span class="clickable" data-text="{escaped}" data-parts="{parts}">'
            f"{shown}</span>"
        )
        if witness is None:
            local_mpl_cache[expression] = rendered
        return rendered

    def leaf(index, receipt=False):
        """
        @brief Render one retained formal row and its common-notation counterpart.

        @details Imports are intentionally represented by external citations only,
        and a repeat by the earlier row it repeats (`repeated_rows`). The closing
        refutation packed into its case card carries `data-case-receipt`: a row of
        the parent scope shown in the card, which another case may cite.

        @param index Index of a row in the complete graph.
        @param receipt Whether the row is a packed case receipt (`pack_case_refutations`).
        @return One proof-line element, or empty text for a theorem import or a repeat.
        """
        row = rows[index]
        if row[2] == "theorem" or index in repeats:
            return ""
        refs = citations(row, index)
        links = " ".join(
            f'<a href="{html.escape(common_url, quote=True)}" title="{html.escape(expr, quote=True)}"'
            + mode_link_attributes(common_url, common_only_url, f"({common_only_label})" if common_only_label != label else None) + f'>({label})</a>'
            if common_url else f'<span title="{html.escape(expr, quote=True)}">(reflexivity)</span>'
            for expr, ns, url, label, common_url, common_only_url, common_only_label in refs
            if common_url or label == "reflexivity"
        )
        ingredients = []
        for expr, ns, url, label, common_url, common_only_url, common_only_label in refs:
            text = mpl(expr)
            if url:
                text = f'<a href="{html.escape(url, quote=True)}">{text}</a>'
            if label == "reflexivity":
                text += ' <span class="citation-axiom">(reflexivity)</span>'
            ingredients.append(text + generator._format_validity_tag(ns))
        tag = row[2].lower().replace(" ", "-").replace("(", "").replace(")", "")
        goal = index in achieved_goals
        goal_class = " goal-mpl" if goal else ""
        common_class = " goal-common" if goal else ""
        deps = " ".join(
            ref[2][1:] for ref in refs if ref[2] and ref[2].startswith("#")
        )
        marks = marker_html(rows_marked.get(index, []))
        return (
            f'<div class="proof-line" id="{anchors[index]}" data-row-index="{index}" data-deps="{deps}" data-common-omitted="{str(index in view["hidden"]).lower()}"{common_target_attributes(index)}'
            + (' data-case-receipt="true"' if receipt else '') + '>'
            f'<a class="step-badge-link" href="#{anchors[index]}"><span class="step-badge">({numbers[index]}/{len(visible)})</span></a>'
            f'<div class="proof-line-content">{marks}<div class="mpl-line">'
            f'<span class="{goal_class.strip()}">{mpl(row[0])}</span>{generator._format_validity_tag(row[1])} '
            f'<a class="proof-tag" data-tag="{html.escape(row[2], quote=True)}" href="tags.html#{tag}"><b>{html.escape(row[2])}</b></a> '
            + " &nbsp; ".join(ingredients)
            + '</div><div class="common-line">'
            + (f'<span class="common-step-badge">({common_numbers[index]}/{len(common_order)})</span>'
               if index in common_visible else '<span class="common-step-badge"></span>')
            + f'<div class="readable-grey{common_class}">{complete_caption(row, scoped_readable[row[1]], row[2] == "task formulation" and (row[0], row[1]) in seeds, tuple(ref[4] for ref in refs), tuple(ref[5] for ref in refs))}</div>'
            + f'<span class="common-citations">{links}</span></div></div></div>'
        )

    def render(node):
        """
        @brief Render a semantic node recursively without flattening nested scopes.

        @details Each summary exposes the goal or externally consumed products;
        its body retains every original primitive row in the planned order.

        @param node Reader node with assigned section number and anchor.
        @return Nested row or collapsed card HTML, or empty text for a block that
                shows no row.
        """
        kind = node["kind"]
        if kind == "row":
            return leaf(node["index"], node.get("receipt", False))
        if not displayed(node, rows, repeats):
            return ""
        body = "".join(render(child) for child in node["children"])
        if kind == "root":
            return body
        label = {
            "integration": "Integration",
            "disintegration": "Disintegration",
            "firing": "Firing of induction hypothesis",
            "preparation": "Preparation of the induction hypothesis",
            "orint": "OR introduction",
            "ordis": "OR case",
            "subproof": "Subproof",
        }[kind]
        outputs = node.get(
            "outputs", [node["goal"]] if node.get("goal") is not None else []
        )
        notation = scoped_readable[node["namespace"]]
        output_mpl, output_common = [], []
        for index in outputs:
            expression = rows[index][0].removesuffix("_integration_goal")
            goal = index in achieved_goals
            output_mpl.append(
                f'<span class="{"goal-mpl" if goal else ""}">{mpl(expression)}</span>'
            )
            output_common.append(
                f'<span data-common-omitted="{str(index in view["hidden"]).lower()}" class="{"goal-common" if goal else ""}">{scoped_readable[rows[index][1]].formula(expression)}</span>'
            )
        formal = '<span class="block-products">' + "".join(output_mpl) + "</span>"
        common = '<span class="block-products">' + "".join(output_common) + "</span>"
        info = scope_titles.get(node["namespace"], {})
        if kind in ("orint", "ordis", "subproof") and info.get("goal_expr"):
            goal_expression = info["goal_expr"].removesuffix("_integration_goal")
            formal = mpl(goal_expression)
            common = notation.formula(goal_expression)
        witness_details = disintegration_witness_details(rows, node) if kind == "disintegration" else []
        witnesses = [entry["name"] for entry in witness_details]
        if kind == "disintegration":
            source, namespace = node["source"]
            source_index = row_indices.get((source, namespace))
            if source_index is None:
                source_url = common_source_url = (generator._resolve_theorem_target(source)
                                                  or generator._resolve_sibling_theorem_target(source))
            else:
                source_url = target(source_index, None)
                common_source_url = "#" + anchors[source_index] if source_index in anchors else source_url
            source_formal = mpl(source)
            source_common = scoped_readable[namespace].formula(source)
            source_data = (f' data-source-expression="{html.escape(source, quote=True)}"'
                           f' data-source-namespace="{html.escape(namespace, quote=True)}"')
            if source_url:
                source_formal = (f'<a class="disintegration-source-link" href="{html.escape(source_url, quote=True)}"'
                                 f'{source_data}>{source_formal}</a>')
            if common_source_url:
                common_only_source = common_reference(source_index)[0] if source_index is not None and node["members"] & common_visible else common_source_url
                source_common = (f'<a class="common-source-link disintegration-source-link" href="{html.escape(common_source_url, quote=True)}"'
                                 + mode_link_attributes(common_source_url, common_only_source)
                                 + f'{source_data}>{source_common}</a>')
            witness_formal = witness_common = ""
            if witnesses:
                witness_formal = disintegration_witness_table(witness_details, html.escape, mpl, mpl)
                witness_common = disintegration_witness_table(
                    witness_details, lambda name: notation._caption(_HTML).token(name), notation.formula,
                    lambda expression, name: notation.presentation(emphasized_tokens={name}).formula(expression))
            expressions = [rows[index][0].removesuffix("_integration_goal") for index in outputs]
            formal = disintegration_product_columns(expressions, output_mpl) if outputs else ""
            common = disintegration_product_columns(expressions, output_common) if outputs else ""
            # A block whose products nothing outside uses lists no products, and
            # shows no products label above an empty list.
            products_label = (
                '<span class="reader-label">Products of disintegration used in proof:</span>'
                if outputs else ""
            )
            formal = (
                '<span class="reader-label">From</span> '
                + source_formal
                + witness_formal
                + (products_label + formal if outputs else "")
            )
            common = (
                '<span class="reader-label">From</span> '
                + source_common
                + witness_common
                + (products_label + common if outputs else "")
            )
        elif kind == "firing":
            formal, common = firing_header(node, outputs, formal, common,
                                           preparations.get(node["firing"], []), anchors, numbers, common_step,
                                           common_omitted)
        elif kind == "preparation":
            formal, common = preparation_header(
                node, rows, mpl, notation.formula, firing_blocks[node["firing"]],
                preparations[node["firing"]], anchors, numbers,
                lambda index: scoped_readable[rows[index][1]].formula(rows[index][0]), common_step,
                common_omitted)
        else:
            formal = '<span class="reader-label">Goal:</span> ' + formal
            common = '<span class="reader-label">Goal:</span> ' + common
            if kind in ("orint", "ordis"):
                assert "case_expressions" in info and "or_expr" in info
                if info.get("goal_kind") == "contradiction":
                    formal = '<span class="reader-label">Goal:</span> Contradiction (case refuted)'
                    common = '<span class="reader-label">Goal:</span> &#8869; (case refuted)'
                    receipt = refutation_receipts[node["namespace"]]
                    closing = (
                        '<span class="reader-prose">The contradiction closes this case at '
                        f'{step_link(receipt, anchors, numbers, common_step)}.</span>')
                    formal += closing
                    common += closing
                assumptions = info["case_expressions"]
                case_formal = ", ".join(mpl(expression) for expression in assumptions)
                case_common = ", ".join(notation.formula(expression) for expression in assumptions)
                case_prose = "For this case, assume the negated premises:" if kind == "orint" else "Assume this case:"
                if not assumptions:
                    case_prose = "No additional case assumption."
                formal = (
                    '<span class="reader-label">' + case_prose + '</span> '
                    + case_formal
                    + '<span class="reader-label">Disjunction:</span> ' + mpl(info["or_expr"])
                    + "<br>" + formal)
                common = (
                    '<span class="reader-label">' + case_prose + '</span> '
                    + case_common
                    + '<span class="reader-label">Disjunction:</span> ' + notation.formula(info["or_expr"])
                    + "<br>" + common)
            if kind in ("orint", "ordis", "subproof"):
                formal += generator._subproof_explanation(info)
        firing_attribute = (
            f' data-firing-row="{node["firing"]}"' if kind in ("firing", "preparation") else ""
        )
        marks = marker_html(cards_marked.get(id(node), []))
        block_number = number_label(node["number"], node["common_number"] if node["common_number"] is not None
                                    else node["number"]).replace(".", ".<wbr>")
        common_empty = not bool(node["members"] & common_visible)
        common_card_target = common_target_attributes(node["goal"]) if common_empty and node.get("goal") is not None else (' data-common-target=""' if common_empty else '')
        card = ""
        if node.get("axioms") and outputs:
            # Common notation shows the axioms card in place of the anchor's disintegration.
            card = axioms_card(
                f"{prefix}-axioms",
                [(rows[index][0].removesuffix("_integration_goal"), axiom_item(index), common_numbers[index],
                  scoped_readable[rows[index][1]].formula(rows[index][0].removesuffix("_integration_goal")))
                 for index in outputs if index in card_set],
                witness_common)
            common_card_target = f' data-common-target="#{prefix}-axioms"'
        return (
            f'<div class="subproof-card collapsed reader-block" data-common-omitted="{str(common_empty).lower()}" data-block-kind="{kind}"{firing_attribute} data-block-witnesses="{html.escape(" ".join(witnesses), quote=True)}" data-formal-rows="{len(node["members"])}">'
            f'<div class="subproof-title" id="{node["anchor"]}"{common_card_target} data-closed-result="true" role="button" tabindex="0" aria-expanded="false">'
            f'<span class="subproof-toggle">▼</span><span class="block-number">{block_number}</span><span class="reader-block-kind">{label}</span>'
            f'{marks}<div class="mpl-line">{formal}</div><div class="readable-grey">{common}</div></div>'
            f'<div class="subproof-body">{body}</div></div>'
            + card
        )

    metrics = reader_metrics(plan, rows, repeats)
    controls = (
        '<div class="subproof-controls">'
        '<button type="button" onclick="this.closest(&quot;.reader-section&quot;).querySelectorAll(&quot;.subproof-card&quot;).forEach(c=>window.setProofCardOpen(c,true))">Expand all</button>'
        '<button type="button" onclick="this.closest(&quot;.reader-section&quot;).querySelectorAll(&quot;.subproof-card&quot;).forEach(c=>window.setProofCardOpen(c,false))">Collapse all</button></div>'
    )
    if all(child["kind"] == "row" or not displayed(child, rows, repeats)
           for child in plan["children"]):
        controls = ""
    return (
        f'<section class="reader-section subproofs-section" data-main-rows="{metrics["main_rows"]}" data-common-main-rows="{common_main_rows}" data-proof-steps="{len(rows)}">'
        f'<h3><span class="block-number">{section}</span>Proof</h3>{controls}'
        f'<div class="reader-counts">Main rows: {metrics["main_rows"]} · All proof steps: {len(rows)}</div>'
        + render(plan)
        + "</section>"
    )
