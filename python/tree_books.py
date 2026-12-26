# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A run's per-branch proof books, assembled from the views of its branches.

A run's batches form a tree (`run_tree`); every branch, a root-to-tip path,
has its view `proof_graphs/<tip>/` with its processed graphs, whose
`batch_sections.json` names the batch of every processed theorem
(`process_proof_graphs.write_batch_sections`), and its own self-contained
proof book directory `books/<tip>/` (`run_tree.book_dirs`).  Within each
branch's book directory sit up to two families: the main book at
`books/<tip>/` and, when the branch's incubator batches keep proof history, the
incubator book at `books/<tip>/incubator/`.  A batch belongs to the incubator
book when its name starts with `Incubator` (`family_of`).

Each branch book contains only the sections of that branch's root-to-tip path,
numbered contiguously from chapter `0`, with its Lean export in
`books/<tip>/lean_export/` (`lean_folder`).  Every book opens with a sibling
navigation bar linking every up-to-date branch book of the run by its human
title (`run_tree.book_title`) and a run-tree picture whose nodes jump to
sections in this book, in this branch's sibling-family book, or directly to the
corresponding branch's book when the batch lives on another branch.

A branch appears in the books only when it is up to date: every batch of its
path has a build record built on the current records of its precursors
(`run_tree.stale_reason`), its view's main graph was processed from those
records, and a branch whose incubator graph was already processed on another
branch with the exact same incubator batches reuses that view's processed
incubator graph (`branch_states`).

`python python/tree_books.py <run> [--finalize]` rebuilds all per-branch proof
books of run `<run>` from its current views; `--finalize` first finishes the
view of every branch whose batches form one build (processing, verifier,
Lean), as a full run's finalization does, without running a batch.
"""

import html
import json
import os
import shutil
import sys
from pathlib import Path

import generate_full_proof_graph
import process_proof_graphs
import proof_theme
import run_tree
from configuration_reader import config_directory

FAMILIES = ("main", "incubator")
# A family's processed graph inside a view.
PROCESSED = {"main": "processed_proof_graph", "incubator": "incubator/processed_proof_graph"}
LEAN_FOLDER = "lean_export"
# The tree picture's geometry, as the run page's canvas lays a tree out (app.js, treeLayout), smaller.
NODE_W, NODE_H, COLUMN, ROW, PAD = 150, 38, 166, 54, 12


def family_of(batch: str) -> str:
    """@brief The book family a batch's chapters belong to.

    @details
    A run's schedule groups `Incubator<Base><digits>` batches before their main
    batch by name (`run_modes.batch_schedule`); their theorems form the
    incubator graph and book, every other batch's the main ones.

    @param batch The batch's name.
    @return `incubator` or `main`.
    @invariant `batch` is a non-empty string (asserted).
    """
    assert isinstance(batch, str) and batch, f"batch name must be non-empty text, found {batch!r}"
    return "incubator" if batch.startswith("Incubator") else "main"


def lean_folder(batches: list, tip: str) -> str:
    """@brief The folder of a branch's Lean export inside that branch's main book.

    @details
    Every branch has its own main book directory (`files/runs/<run>/books/<tip>/`),
    so every branch stores its connected Lean export under `lean_export/` inside
    its own book folder.

    @param batches The run file's batches.
    @param tip A tip of the run.
    @return The Lean export folder name `lean_export`.
    @invariant The tip is a tip of the run (asserted).
    """
    ends = run_tree.tips(batches)
    assert tip in ends, f"{tip} is no tip of the run; its branches end at {', '.join(ends)}"
    return LEAN_FOLDER


def _record_ids(run_dir: Path, path: list) -> dict:
    """@brief The current build-record identifier of every batch on a path.

    @param run_dir The run's folder.
    @param path Batch names, each with its record.
    @return Dict mapping batch name to build-record identifier.
    """
    return {tag: run_tree.read_record(run_tree.batch_dir(run_dir, tag))["id"] for tag in path}


def branch_states(run_dir: Path, batches: list) -> list:
    """@brief Every branch of a run, whether it is up to date, and the sections its view holds.

    @details
    A branch is in the books when its path is one consistent build
    (`run_tree.stale_reason`) and its view's main graph was processed from
    exactly the current records of the path's main batches
    (`process_proof_graphs.read_batch_sections`).  A family's graph counts only
    when it was processed from the current records of the path's batches of
    that family; a branch's incubator graph may be absent from its own view
    when another branch's view holds the exact same incubator batches.

    @param run_dir The run's folder.
    @param batches The run file's batches.
    @return Per tip in tree order a dict: `tip`, `path`, `view`, `reason`
            (empty when the branch is up to date, else why not) and `sections`
            (per family the view's current sections, or None).
    """
    states = []
    for tip in run_tree.tips(batches):
        path = run_tree.root_path(batches, tip)
        view = run_tree.view_dir(run_dir, tip)
        reason = run_tree.stale_reason(run_dir, path)
        sections = {family: None for family in FAMILIES}
        if not reason:
            ids = _record_ids(run_dir, path)
            for family in FAMILIES:
                found = process_proof_graphs.read_batch_sections(view / PROCESSED[family])
                expected = [(tag, ids[tag]) for tag in path if family_of(tag) == family]
                if found is not None and [(section["batch"], section["id"]) for section in found] == expected:
                    sections[family] = found
            if sections["main"] is None and any(family_of(tag) == "main" for tag in path):
                reason = "its proof graphs were not processed from its current batches"
        states.append({"tip": tip, "path": path, "view": view, "reason": reason, "sections": sections})
    return states


def _section_rows(state: dict, family: str) -> list:
    """@brief The processed theorem rows of a view's graph of one family.

    @param state A branch state (`branch_states`) whose view holds the family's graph.
    @param family `main` or `incubator`.
    @return The lines of its `global_theorem_list.txt`.
    """
    listed = state["view"] / PROCESSED[family] / "global_theorem_list.txt"
    return listed.read_text(encoding="utf-8").splitlines()


def _family_holder(run_dir: Path, state: dict, family: str, states: list):
    """@brief Locate the up-to-date branch state holding `family`'s processed graph for `state`.

    @details
    For the `main` family, only `state` itself holds its own branch's main
    graph.  For the `incubator` family, `state` holds it when processed into
    its own view; otherwise another up-to-date branch state whose processed
    incubator sections match the exact incubator batches and build identifiers of
    `state["path"]` is returned.

    @param run_dir The run's folder.
    @param state The target branch's state dictionary (`branch_states`).
    @param family `main` or `incubator`.
    @param states All branch states of the run.
    @return Matching branch state holding the processed graph, or None when none applies.
    @invariant `state` is up to date (empty `reason`, asserted).
    """
    assert not state["reason"], f"branch {state['tip']} is out of date: {state['reason']}"
    needed_batches = [tag for tag in state["path"] if family_of(tag) == family]
    if not needed_batches:
        return None
    if state["sections"][family] is not None:
        return state
    if family != "incubator":
        return None
    ids = _record_ids(run_dir, needed_batches)
    expected = [(tag, ids[tag]) for tag in needed_batches]
    for other in states:
        if other["sections"]["incubator"] is None:
            continue
        held = [(section["batch"], section["id"]) for section in other["sections"]["incubator"]]
        if held == expected:
            return other
    return None


def book_plan(run_dir: Path, batches: list, tip: str, family: str, states: list, config_dir: Path):
    """@brief Plan one branch's proof book for one family with contiguous chapter numbers from 0.

    @details
    Plans a single self-contained book for branch `tip` in `family`: only the
    batches on `tip`'s root path belonging to `family` become sections,
    numbered contiguously `0 .. total - 1`.  A section's anchor is read from its
    compiled config in `config_dir`.  Returns None when `tip` is out of date or
    when `tip` has no current processed graph for `family` (for instance, a
    branch without incubator history).

    @param run_dir The run's folder.
    @param batches The run file's batches.
    @param tip A tip batch name of the run.
    @param family `main` or `incubator`.
    @param states All branch states of the run (`branch_states`).
    @param config_dir Compiled configuration folder holding `Config<batch>.json`.
    @return Dict (`family`, `tip`, `title`, `sections`, `total`, `proc_dir`,
            `numbers`, `rows`), or None when that branch has no book in `family`.
    @invariant `tip` is a tip of the run, `family` is in `FAMILIES`, and every
               row of the branch's processed graph is covered by its sections (asserted).
    """
    ends = run_tree.tips(batches)
    assert tip in ends, f"{tip} is no tip of the run; its branches end at {', '.join(ends)}"
    assert family in FAMILIES, f"unknown proof book family {family!r}; expected {', '.join(FAMILIES)}"
    state = next(candidate for candidate in states if candidate["tip"] == tip)
    if state["reason"]:
        return None
    holder = _family_holder(run_dir, state, family, states)
    if holder is None:
        return None
    configs = {batch["name"]: batch["config"] for batch in batches}
    total_rows = len(_section_rows(holder, family))
    sections, numbers, row_batches, start = [], [], [], 0
    for section in holder["sections"][family]:
        name, first, count = section["batch"], section["first"], section["count"]
        assert first == start, (
            f"branch {tip} ({family}): section {name} starts at row {first}, expected {start}")
        config = json.loads((Path(config_dir) / f"Config{name}.json").read_text(encoding="utf-8"))
        sections.append({"batch": name, "config": configs[name], "anchor": config.get("anchor_name", ""),
                         "source": tip, "first": first, "count": count, "start": start})
        numbers.extend(range(start, start + count))
        row_batches.extend([name] * count)
        start += count
    assert start == total_rows, f"the sections of branch {tip} cover {start} of {total_rows} {family} rows"
    return {"family": family, "tip": tip, "title": run_tree.book_title(batches, tip), "sections": sections,
            "total": start, "proc_dir": holder["view"] / PROCESSED[family], "numbers": tuple(numbers),
            "rows": tuple(row_batches)}


def tree_layout(batches: list) -> dict:
    """@brief The tree picture's layout: the root at the top, children one row below, siblings left to right.

    @details
    As the run page lays its tree out (`app.js`, `treeLayout`): depth first
    in the run file's order, a batch without children takes the next column, a
    parent stands over the middle of its first and last child.

    @param batches The run file's batches (one tree, asserted by `run_tree.tree_order`).
    @return Batch name to (column, level); the column may be a half.
    """
    run_tree.tree_order(batches)
    children = {batch["name"]: [] for batch in batches}
    for batch in batches:
        if "parent" in batch:
            children[batch["parent"]].append(batch["name"])
    at, column = {}, [0]

    def visit(name, level):
        xs = [visit(child, level + 1) for child in children[name]]
        if xs:
            x = (xs[0] + xs[-1]) / 2
        else:
            x = column[0]
            column[0] += 1
        at[name] = (x, level)
        return x

    for batch in batches:
        if "parent" not in batch:
            visit(batch["name"], 0)
    return at


def _chapters(count: int) -> str:
    """@brief A chapter count in words.

    @param count The count.
    @return `1 chapter`, `n chapters` or `no chapters`.
    """
    return "no chapters" if count == 0 else "1 chapter" if count == 1 else f"{count} chapters"


def _chapter_span(section: dict) -> str:
    """@brief Describe a section's chapter range in words for tree tooltips.

    @details
    Formats zero-count sections as `no chapters`, single-chapter sections as
    `chapter <start>`, and multi-chapter sections using an en-dash span
    `chapters <start>–<end>` for compact SVG node tooltips.

    @param section Section dictionary containing `start` and `count`.
    @return Text such as `chapters 0–3`, `chapter 5`, or `no chapters`.
    """
    count, start = section["count"], section["start"]
    if count == 0:
        return "no chapters"
    if count == 1:
        return f"chapter {start}"
    return f"chapters {start}–{start + count - 1}"


def sibling_books_bar(batches: list, tip: str, states: list, family: str, out_dir: Path, run_dir: Path,
                      branch_plans: dict) -> str:
    """@brief Render the navigation bar linking the library and every branch book of the run by its human title.

    @details
    Prepends a relative link back to the run's Proof Library (`books/index.html`)
    followed by every branch tip in tree order using `run_tree.book_title`:
    the active branch appears as the current item, other up-to-date branches
    having a book in `family` link directly via relative paths to their
    `index.html`, and out-of-date or absent branches appear greyed with an
    explanatory tooltip.  When the current branch also has a book in the
    sibling family (`incubator` from `main` or `main` from `incubator`),
    includes a direct switch link.

    @param batches The run file's batches.
    @param tip The current branch tip whose index displays this bar.
    @param states All branch states (`branch_states`).
    @param family `main` or `incubator`.
    @param out_dir Output folder of the current book.
    @param run_dir Run folder.
    @param branch_plans Mapping `(tip, family) -> book_plan or None`.
    @return HTML `<nav class='book-siblings'>...</nav>` element.
    @invariant `tip` is a tip of the run (asserted).
    """
    ends = run_tree.tips(batches)
    assert tip in ends, f"{tip} is no tip of the run; its branches end at {', '.join(ends)}"
    out_dir = Path(out_dir)
    library_href = html.escape(
        os.path.relpath(run_tree.library_file(run_dir), out_dir).replace(os.sep, "/"),
        quote=True,
    )
    items = [
        f"  <a class='book-library-link' href='{library_href}'>Library</a>",
        "<span class='book-siblings-label'>Books:</span>",
    ]
    for state in states:
        other_tip = state["tip"]
        title = run_tree.book_title(batches, other_tip)
        escaped_title = html.escape(title)
        if other_tip == tip:
            items.append(f"<span class='book-sibling current' aria-current='page'>{escaped_title}</span>")
            continue
        plan = branch_plans.get((other_tip, family))
        if plan is not None:
            target = run_tree.book_dir(run_dir, other_tip, family) / "index.html"
            href = html.escape(os.path.relpath(target, out_dir).replace(os.sep, "/"), quote=True)
            items.append(f"<a class='book-sibling' href='{href}'>{escaped_title}</a>")
        else:
            reason = state["reason"] or f"no {family} proof graph on branch {other_tip}"
            items.append(
                f"<span class='book-sibling stale' title='{html.escape(reason, quote=True)}'>{escaped_title}</span>")
    other_family = "incubator" if family == "main" else "main"
    if branch_plans.get((tip, other_family)) is not None:
        other_target = run_tree.book_dir(run_dir, tip, other_family) / "index.html"
        other_href = html.escape(os.path.relpath(other_target, out_dir).replace(os.sep, "/"), quote=True)
        other_label = "Incubator book" if other_family == "incubator" else "Main book"
        items.append(f"<a class='book-family-switch' href='{other_href}'>{other_label}</a>")
    return "  <nav class='book-siblings' aria-label='Proof books of this run'>" + " ".join(items) + "</nav>\n"


def _render_tree_svg(batches: list, edge_classes_fn, resolve_node_fn) -> str:
    """@brief Render the batch-tree SVG from geometry (`tree_layout`) and caller node/edge resolvers.

    @details
    Computes grid coordinates via `tree_layout(batches)` and emits curved cubic
    Bezier parent-child edges followed by batch nodes in `tree_order` with
    HTML-escaped names, chapter counts, and optional `<a href>` wrappers so both
    per-branch books (`tree_figure`) and the Proof Library (`_library_tree_figure`)
    share one SVG renderer.

    @param batches The run file's batches in tree layout order.
    @param edge_classes_fn Callable `(parent, name) -> str` returning the CSS class string for an edge.
    @param resolve_node_fn Callable `(name) -> (href_or_None, classes, count, tooltip)` per batch node.
    @return The `<svg class='book-tree-picture'>...</svg>` HTML fragment.
    """
    at = tree_layout(batches)
    columns = max(x for x, _ in at.values()) + 1
    depth = max(level for _, level in at.values())
    width, height = int(columns * COLUMN + 2 * PAD), int((depth + 1) * ROW + PAD)
    left = lambda name: PAD + at[name][0] * COLUMN + (COLUMN - NODE_W) / 2
    top = lambda name: PAD / 2 + at[name][1] * ROW
    edges, nodes = [], []
    for batch in batches:
        if "parent" in batch:
            parent, name = batch["parent"], batch["name"]
            x1, y1 = left(parent) + NODE_W / 2, top(parent) + NODE_H
            x2, y2 = left(name) + NODE_W / 2, top(name)
            bend = max(10, (y2 - y1) / 2)
            edge_cls = edge_classes_fn(parent, name)
            edges.append(f"<path class='{edge_cls}' d='M {x1:g} {y1:g} C {x1:g} {y1 + bend:g}, {x2:g} {y2 - bend:g}, "
                         f"{x2:g} {y2:g}'/>")
    for name in run_tree.tree_order(batches):
        x, y = left(name), top(name)
        label = html.escape(name)
        href, classes, count, tooltip = resolve_node_fn(name)
        shape = (f"<title>{html.escape(tooltip)}</title>"
                 f"<rect x='{x:g}' y='{y:g}' width='{NODE_W}' height='{NODE_H}' rx='8'/>"
                 f"<text class='tree-node-name' x='{x + NODE_W / 2:g}' y='{y + 16:g}'>{label}</text>"
                 f"<text class='tree-node-count' x='{x + NODE_W / 2:g}' y='{y + 30:g}'>{html.escape(count)}</text>")
        group = f"<g class='{classes}' data-batch='{label}'>{shape}</g>"
        nodes.append(group if href is None else
                     f"<a href='{html.escape(href, quote=True)}' aria-label='{html.escape(tooltip, quote=True)}'>"
                     f"{group}</a>")
    return (f"<svg class='book-tree-picture' width='{width}' height='{height}' viewBox='0 0 {width} {height}' "
            f"role='img' aria-label='The run&#39;s tree of batches'>{''.join(edges)}{''.join(nodes)}</svg>")


def _stale_node_tooltip(name: str, kind: str, states: list) -> str:
    """@brief Explain why batch `name` has no rendered section link in the tree diagram.

    @details
    Finds all branch states whose root path contains `name`, prefers the first
    out-of-date branch to report its `stale_reason`, and otherwise notes that
    the family's proof graph was not processed in a current view along with the
    branch tip to run.

    @param name Batch name.
    @param kind `main` or `incubator`.
    @param states All branch states (`branch_states`).
    @return Human-readable tooltip text.
    """
    on_nodes = [state for state in states if name in state["path"]]
    first_stale = next((state for state in on_nodes if state["reason"]), on_nodes[0])
    reason = (f"out of date: {first_stale['reason']}; run branch {first_stale['tip']}"
              if first_stale["reason"] else
              f"its {kind} proof graph was not processed in a current view; run branch {first_stale['tip']}")
    return f"{name}: {reason}"


def _first_branch_section(name: str, kind: str, states: list, branch_plans: dict):
    """@brief Find the first up-to-date branch book holding batch `name` in family `kind`.

    @details
    Walks `states` in tree order over branches whose path contains `name`, reads
    their planned `kind` book from `branch_plans`, and returns the matching
    section dictionary paired with that branch tip for cross-branch SVG links.

    @param name Batch name.
    @param kind `main` or `incubator`.
    @param states All branch states (`branch_states`).
    @param branch_plans Mapping `(tip, family) -> book_plan or None`.
    @return Pair `(section_dict, tip)` or `(None, None)`.
    """
    for candidate_state in states:
        if name not in candidate_state["path"]:
            continue
        plan = branch_plans.get((candidate_state["tip"], kind))
        if plan is None:
            continue
        section = next((s for s in plan["sections"] if s["batch"] == name), None)
        if section is not None:
            return section, candidate_state["tip"]
    return None, None


def tree_figure(batches: list, tip: str, states: list, family: str, out_dir: Path, run_dir: Path,
                branch_plans: dict) -> str:
    """@brief The run-tree picture at the top of a branch book's index, linking local and sibling sections.

    @details
    Draws the run's full batch tree: nodes on branch `tip` are highlighted
    (`on-branch`) and link to local sections (`#section-<batch>`) or this
    branch's sibling-family book (`other-book`); nodes belonging only to sibling
    branches link directly to the first up-to-date sibling branch book holding
    them (`other-branch`); out-of-date or absent nodes are drawn grey with a
    tooltip explaining why.

    @param batches The run file's batches.
    @param tip The current branch tip whose index displays this figure.
    @param states All branch states (`branch_states`).
    @param family The family (`main` or `incubator`) of this book.
    @param out_dir This book's output folder.
    @param run_dir The run's folder.
    @param branch_plans Mapping `(tip, family) -> book_plan or None`.
    @return The figure's HTML.
    @invariant `tip` is a tip of the run (asserted).
    """
    ends = run_tree.tips(batches)
    assert tip in ends, f"{tip} is no tip of the run; its branches end at {', '.join(ends)}"
    out_dir = Path(out_dir)
    current_state = next(state for state in states if state["tip"] == tip)
    current_path = set(current_state["path"])

    def resolve_node(name: str):
        kind = family_of(name)
        if name in current_path:
            plan = branch_plans.get((tip, kind))
            section = next((s for s in plan["sections"] if s["batch"] == name), None) if plan is not None else None
            target_tip = tip if section is not None else None
        else:
            section, target_tip = _first_branch_section(name, kind, states, branch_plans)
        if section is None:
            return None, "tree-node left-out", "out of date", _stale_node_tooltip(name, kind, states)
        span = _chapter_span(section)
        if target_tip == tip:
            if kind == family:
                tooltip, href, classes = f"{name}: {span} in this book", f"#section-{name}", "tree-node on-branch"
            else:
                rel = os.path.relpath(run_tree.book_dir(run_dir, tip, kind) / "index.html", out_dir).replace(os.sep, "/")
                tooltip, href, classes = f"{name}: {span} in the {kind} book", f"{rel}#section-{name}", "tree-node on-branch other-book"
        else:
            target_title = run_tree.book_title(batches, target_tip)
            rel = os.path.relpath(run_tree.book_dir(run_dir, target_tip, kind) / "index.html", out_dir).replace(os.sep, "/")
            tooltip = f"{name}: {span} in {target_title} ({kind} book)"
            href = f"{rel}#section-{name}"
            classes = "tree-node other-branch" + ("" if kind == family else " other-book")
        return href, classes, _chapters(section["count"]), tooltip

    svg = _render_tree_svg(
        batches,
        lambda parent, name: "tree-edge on-branch" if parent in current_path and name in current_path else "tree-edge",
        resolve_node,
    )
    other = "incubator" if family == "main" else "main"
    branch_title = html.escape(run_tree.book_title(batches, tip))
    return (f"  <details class='book-tree' open><summary>Run tree ({branch_title})</summary>\n"
            f"  {svg}\n"
            f"  <p class='book-tree-note'>A batch on this branch opens its section here or in this branch&#39;s "
            f"{other} book (dashed); a batch on another branch opens that branch&#39;s book; a grey batch is out of "
            f"date or unrendered, and its tooltip says why.</p></details>\n")


def _library_tree_figure(batches: list, states: list, books_root: Path, run_dir: Path, branch_plans: dict) -> str:
    """@brief Render the interactive batch-tree SVG for the Proof Library landing page.

    @details
    Maps each batch node via `_first_branch_section` to its first up-to-date
    branch book (main or incubator) using paths relative to `books_root`, marks
    missing or stale batches with `_stale_node_tooltip`, and delegates geometry
    to `_render_tree_svg`.

    @param batches The run file's batches.
    @param states All branch states (`branch_states`).
    @param books_root The run's `books/` folder (`run_tree.books_dir`).
    @param run_dir The run's folder.
    @param branch_plans Mapping `(tip, family) -> book_plan or None`.
    @return HTML `<details class='book-tree' open>...</details>` element.
    """
    def resolve_node(name: str):
        kind = family_of(name)
        section, target_tip = _first_branch_section(name, kind, states, branch_plans)
        if section is None:
            return None, "tree-node left-out", "out of date", _stale_node_tooltip(name, kind, states)
        target_title = run_tree.book_title(batches, target_tip)
        rel = os.path.relpath(run_tree.book_dir(run_dir, target_tip, kind) / "index.html", books_root).replace(os.sep, "/")
        tooltip = f"{name}: {_chapter_span(section)} in {target_title} ({kind} book)"
        classes = "tree-node on-branch" if kind == "main" else "tree-node on-branch other-book"
        return f"{rel}#section-{name}", classes, _chapters(section["count"]), tooltip

    svg = _render_tree_svg(batches, lambda _parent, _name: "tree-edge", resolve_node)
    return (f"  <details class='book-tree' open><summary>Run tree</summary>\n"
            f"  {svg}\n"
            f"  <p class='book-tree-note'>Select any batch node to jump directly to its section in its branch book "
            f"(dashed nodes open the branch&#39;s incubator book; grey nodes are out of date or unrendered).</p></details>\n")


def _lean_verified(book_dir: Path, running: bool = False) -> bool:
    """@brief Return True when a branch book's Lean export is verified or actively kernel-checking.

    @details
    Inspects all `exit <code>` lines in `lean_export/kernel_check.log` using the
    same check as `lean_pages.load_lean_export`: when `running` is True every
    recorded exit code must be `0` (including an empty in-progress log), and when
    `running` is False at least one `exit ` line must appear and all recorded
    exit codes must equal `0`.

    @param book_dir Branch main book folder.
    @param running True when this branch's `lake build` kernel check is still running.
    @return True when `kernel_check.log` exists and satisfies the verification condition.
    """
    log = book_dir / LEAN_FOLDER / "kernel_check.log"
    if not log.is_file():
        return False
    exits = [
        int(line.split()[1])
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.startswith("exit ")
    ]
    if running:
        return all(code == 0 for code in exits)
    return bool(exits) and all(code == 0 for code in exits)


def write_library(run_dir: Path, batches: list, *, states: list = None, branch_plans: dict = None,
                  running: str = None) -> Path:
    """@brief Write the Proof Library landing page at `files/runs/<run>/books/index.html`.

    @details
    Creates a unified library index listing every branch book of the run in tree
    order with its configured `book_title`, chapter count, Lean 4 verification
    badge when `lean_export/kernel_check.log` passed, section quick-links,
    optional incubator book links, and the interactive run-tree SVG.

    @param run_dir The run's folder (`files/runs/<run>`).
    @param batches The run file's batches.
    @param states Optional precomputed `branch_states(run_dir, batches)`.
    @param branch_plans Optional precomputed `_all_branch_plans(...)`.
    @param running Tip whose Lean kernel check is still running while the books are written, or None.
    @return Path to the written `books/index.html`.
    """
    run_dir = Path(run_dir).resolve()
    config_dir = config_directory()
    if states is None:
        states = branch_states(run_dir, batches)
    if branch_plans is None:
        branch_plans = _all_branch_plans(run_dir, batches, states, config_dir)
    books_root = run_tree.books_dir(run_dir)
    books_root.mkdir(parents=True, exist_ok=True)
    logo_src = Path(__file__).resolve().parent / "configurator" / "static" / "gl-logo-small.png"
    assert logo_src.is_file(), f"missing library logo asset: {logo_src}"
    for asset in ("gl-logo.png", "favicon.png"):
        shutil.copy2(logo_src, books_root / asset)
    available = sum(1 for state in states if branch_plans.get((state["tip"], "main")) is not None)
    cards = []
    for state in states:
        tip = state["tip"]
        title = html.escape(run_tree.book_title(batches, tip))
        main_plan = branch_plans.get((tip, "main"))
        inc_plan = branch_plans.get((tip, "incubator"))
        if main_plan is None:
            reason = state["reason"] or f"no main proof graph on branch {tip}"
            cards.append(
                f"    <article class='library-book stale' data-tip='{html.escape(tip, quote=True)}'>\n"
                f"      <div class='library-book-header'><h2 class='library-book-title'>{title}</h2></div>\n"
                f"      <p class='library-book-meta'>Out of date: {html.escape(reason)}</p>\n"
                f"    </article>"
            )
            continue
        book_dir = run_tree.book_dir(run_dir, tip, "main")
        main_href = html.escape(os.path.relpath(book_dir / "index.html", books_root).replace(os.sep, "/"), quote=True)
        verified_badge = ("<span class='library-lean-badge'>Lean 4 verified</span>"
                          if _lean_verified(book_dir, running=(tip == running)) else "")
        section_links = "".join(
            f"<li><a href='{main_href}#section-{html.escape(section['batch'], quote=True)}'>"
            f"{html.escape(section['batch'])} ({section['count']})</a></li>"
            for section in main_plan["sections"]
        )
        actions = [f"<a class='library-book-link' href='{main_href}'>Open book</a>"]
        if inc_plan is not None:
            inc_href = html.escape(
                os.path.relpath(run_tree.book_dir(run_dir, tip, "incubator") / "index.html", books_root).replace(os.sep, "/"),
                quote=True,
            )
            actions.append(
                f"<a class='library-incubator-link' href='{inc_href}'>Incubator ({_chapters(inc_plan['total'])})</a>"
            )
        cards.append(
            f"    <article class='library-book' data-tip='{html.escape(tip, quote=True)}'>\n"
            f"      <div class='library-book-header'>\n"
            f"        <h2 class='library-book-title'>{title}</h2>\n"
            f"        {verified_badge}\n"
            f"      </div>\n"
            f"      <p class='library-book-meta'>Branch {html.escape(tip)} · {_chapters(main_plan['total'])} · "
            f"{len(main_plan['sections'])} section{'s' if len(main_plan['sections']) != 1 else ''}</p>\n"
            f"      <ul class='library-book-sections'>{section_links}</ul>\n"
            f"      <div class='library-book-actions'>{' '.join(actions)}</div>\n"
            f"    </article>"
        )
    figure = _library_tree_figure(batches, states, books_root, run_dir, branch_plans)
    run_label = html.escape(run_dir.name)
    book_word = "book" if len(states) == 1 else "books"
    document = f"""<!DOCTYPE html>
{generate_full_proof_graph.LICENSE_SOURCE_COMMENT}
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Proof Library — {run_label}</title>
  <link rel="icon" type="image/png" href="favicon.png">
{generate_full_proof_graph.LICENSE_HEAD_META}
  <style>
{proof_theme.THEME_TOKENS_CSS}
    body {{ font-family: var(--gl-font-ui); margin: 2rem; background: var(--gl-bg); color: var(--gl-text); }}
    a, a:link, a:visited {{ text-decoration: none; color: var(--gl-link); }}
{proof_theme.THEME_SKIN_CSS}
  </style>
</head>
<body class="library-page">
  <header class="library-header">
    <img src="gl-logo.png" alt="Generative Logic" width="40" height="40" />
    <div>
      <h1>Proof Library</h1>
      <p class="library-subtitle">Run {run_label} · {available} of {len(states)} proof {book_word} available</p>
    </div>
  </header>
{figure}
  <section class="library-grid" aria-label="Proof books">
{chr(10).join(cards)}
  </section>
{generate_full_proof_graph.LICENSE_FOOTER}
</body>
</html>
"""
    library_path = run_tree.library_file(run_dir)
    library_path.write_text(document, encoding="utf-8")
    return library_path


def section_heading(section: dict, number: int) -> str:
    """@brief A section's heading on the book's index.

    @details
    The heading carries the section's number, its batch, the batch's config
    when its name differs, its anchor and its chapter range; the anchor the
    tree's nodes link to is the section element's id (`write_tree_index`).

    @param section The section (`book_plan`).
    @param number Its number in the book, from 1.
    @return The heading's HTML.
    """
    meta = []
    if section["config"] != section["batch"]:
        meta.append(f"config {html.escape(section['config'])}")
    if section["anchor"]:
        meta.append(html.escape(section["anchor"]))
    count, start = section["count"], section["start"]
    meta.append("no chapters" if count == 0 else f"chapter {start}" if count == 1 else
                f"chapters {start}–{start + count - 1}")
    return (f"  <h2 class='book-section-heading'><span class='section-number'>{number}.</span>"
            f"{html.escape(section['batch'])}<span class='section-meta'>{' · '.join(meta)}</span></h2>")


def books_line(states: list) -> str:
    """@brief The log line naming the branches the run's books show and those left out.

    @param states The run's branch states (`branch_states`).
    @return The line.
    """
    shown = [state["tip"] for state in states if not state["reason"]]
    left = [f"{state['tip']} ({state['reason']})" for state in states if state["reason"]]
    return (f"\n[books] The run's proof books show branch{'es' if len(shown) != 1 else ''} "
            f"{', '.join(shown) or 'none'}" + (f"; left out: {'; '.join(left)}" if left else ""))


def incubator_available(run_dir: Path, batches: list, tip: str) -> bool:
    """@brief Whether another up-to-date branch's view holds the exact incubator batches of branch `tip`.

    @details
    A shortcut that runs no incubator batch finishes its branch's main graph
    only; its view is made anew, so the incubator graph of `tip` must come
    from another up-to-date branch whose processed incubator sections match
    `tip`'s exact incubator batches and build identifiers (`_family_holder`).
    When none does, the branch's own finalization processes its incubator
    graph.

    @param run_dir The run's folder.
    @param batches The run file's batches.
    @param tip The branch being finished.
    @return True when every incubator batch of the branch's path has its matching sections in another current view.
    """
    states = branch_states(run_dir, batches)
    state = next(candidate for candidate in states if candidate["tip"] == tip)
    if state["reason"]:
        return False
    needed = [tag for tag in state["path"] if family_of(tag) == "incubator"]
    if not needed:
        return False
    ids = _record_ids(run_dir, needed)
    expected = [(tag, ids[tag]) for tag in needed]
    for other in states:
        if other["tip"] == tip or other["reason"] or other["sections"]["incubator"] is None:
            continue
        if [(section["batch"], section["id"]) for section in other["sections"]["incubator"]] == expected:
            return True
    return False


def _clear(out_dir: Path, keep: set) -> None:
    """@brief Empty a branch book's folder while keeping preserved subdirectories such as `lean_export` or `incubator`.

    @param out_dir The book's folder.
    @param keep Entry names directly inside `out_dir` to leave untouched.
    @return None.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for child in sorted(out_dir.iterdir()):
        if child.name in keep:
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _all_branch_plans(run_dir: Path, batches: list, states: list, config_dir: Path) -> dict:
    """@brief Compute `book_plan` for every `(tip, family)` pair across all up-to-date branches.

    @details
    Iterates over every branch state in `states` and both book families
    (`FAMILIES`: `main` and `incubator`), precomputing a uniform lookup table so
    `sibling_books_bar`, `tree_figure`, and `write_library` share consistent
    cross-branch plans without re-reading disk manifests.

    @param run_dir The run's folder.
    @param batches The run file's batches.
    @param states All branch states (`branch_states`).
    @param config_dir Compiled configuration folder.
    @return Dict `(tip, family) -> book_plan or None`.
    """
    plans = {}
    for state in states:
        tip = state["tip"]
        for family in FAMILIES:
            plans[(tip, family)] = book_plan(run_dir, batches, tip, family, states, config_dir)
    return plans


def write_book(config, run_dir: Path, batches: list, tip: str, family: str, *,
               states: list = None, branch_plans: dict = None, running: bool = False) -> dict:
    """@brief Write one branch's self-contained proof book into `files/runs/<run>/books/<tip>/` (or `.../incubator/`).

    @details
    Clears stale files in the branch's book folder while preserving its
    `lean_export/` subfolder and, when writing the main book, its nested
    `incubator/` book subfolder so parallel main/incubator book rendering never
    clobbers sibling outputs.  Renders the branch's entire graph once with
    contiguous `0..total-1` chapter numbers, sibling-family cross-links,
    inter-branch sibling bar, and full-tree navigation SVG.

    @param config Visualizer configuration of the run (`ConfigVisu.json`).
    @param run_dir The run's folder.
    @param batches The run file's batches.
    @param tip The branch tip whose book is written.
    @param family `main` or `incubator`.
    @param states Optional precomputed `branch_states(run_dir, batches)`.
    @param branch_plans Optional precomputed `_all_branch_plans(...)`.
    @param running Whether this branch's Lean kernel check is still running.
    @return Dict: `tip`, `title`, `sections` (`(batch, count)` list), and `chapters`.
    @invariant `tip` is up to date and holds a planned graph for `family` (asserted).
    """
    run_dir = Path(run_dir).resolve()
    config_dir = config_directory()
    if states is None:
        states = branch_states(run_dir, batches)
    if branch_plans is None:
        branch_plans = _all_branch_plans(run_dir, batches, states, config_dir)
    plan = branch_plans.get((tip, family))
    assert plan is not None, (
        f"branch {tip} holds no current {family} proof graph: {books_line(states).strip()}")
    out_dir = run_tree.book_dir(run_dir, tip, family)
    other = "incubator" if family == "main" else "main"
    keep = {LEAN_FOLDER, "incubator"} if family == "main" else set()
    _clear(out_dir, keep)
    export = lean_folder(batches, tip) if family == "main" else None
    has_export = export is not None and (out_dir / export / "kernel_check.log").is_file()
    used_by = generate_full_proof_graph.tree_used_by(config, plan["proc_dir"], plan["numbers"])
    other_plan = branch_plans.get((tip, other))
    siblings = ([] if other_plan is None else [{
        "proc_dir": other_plan["proc_dir"],
        "out_dir": run_tree.book_dir(run_dir, tip, other),
        "numbers": other_plan["numbers"],
    }])
    siblings_bar = sibling_books_bar(batches, tip, states, family, out_dir, run_dir, branch_plans)
    figure = tree_figure(batches, tip, states, family, out_dir, run_dir, branch_plans)
    index = {
        "entries": {},
        "definitions": {},
        "popups": {},
        "lean": [],
        "title": plan["title"],
        "siblings": siblings_bar,
        "figure": figure,
        "sections": [dict(section, heading=section_heading(section, number))
                     for number, section in enumerate(plan["sections"], 1)],
    }
    part = generate_full_proof_graph.BookPart(
        numbers=plan["numbers"], rows=frozenset(range(plan["total"])), total=plan["total"],
        used_by=used_by, sections=plan["rows"],
        binaries_dir=run_tree.view_dir(run_dir, tip) / run_tree.BINARIES,
        lean_folder=export if has_export else None, branch=tip, index=index)
    generate_full_proof_graph.generate_proof_graph_pages(
        config, proc_dir=plan["proc_dir"], out_dir=out_dir, sibling_graphs=siblings,
        lean_kernel_check_running=running, part=part)
    return {"tip": tip, "title": plan["title"],
            "sections": [(section["batch"], section["count"]) for section in plan["sections"]],
            "chapters": plan["total"]}


def write_books(config, run_dir: Path, batches: list, family: str, running: str = None,
                include_library: bool = True) -> dict:
    """@brief Write all up-to-date branch proof books of one family (`main` or `incubator`) in tree order.

    @details
    Computes `branch_states` and all per-branch plans once so every branch
    book renders consistent sibling-bar and run-tree inter-book links.  Any
    stale branch whose book folder still holds an earlier `index.html` for
    `family` has those stale pages cleared while leaving `lean_export/`
    cleanup to `run_tree.remove_leftovers`.  When `include_library` is True,
    refreshes `books/index.html` via `write_library` after writing the family's
    books; parallel main/incubator finalization sets `include_library=False`
    on the incubator worker whenever a main book is also being written so only
    one process writes `books/index.html`.

    @param config Visualizer configuration of the run (`ConfigVisu.json`).
    @param run_dir The run's folder.
    @param batches The run file's batches.
    @param family `main` or `incubator`.
    @param running Tip whose Lean kernel check is still running while the books are written, or None.
    @param include_library Whether to write the unified Proof Library `books/index.html`.
    @return Dict: `family`, `books` (`tip -> write_book summary`), `chapters` (sum across written books),
            and `left_out` (`tip -> reason`).
    @invariant At least one up-to-date branch holds a proof graph in `family` (asserted).
    """
    run_dir = Path(run_dir).resolve()
    states = branch_states(run_dir, batches)
    branch_plans = _all_branch_plans(run_dir, batches, states, config_directory())
    targets = [state["tip"] for state in states if branch_plans.get((state["tip"], family)) is not None]
    assert targets, (f"no branch of the run in the books holds its {family} proof graph: "
                     f"{books_line(states).strip()}")
    written, left_out = {}, {}
    for state in states:
        tip = state["tip"]
        if branch_plans.get((tip, family)) is None:
            left_out[tip] = state["reason"] or f"no {family} proof graph"
            stale_dir = run_tree.book_dir(run_dir, tip, family)
            if (stale_dir / "index.html").exists():
                keep = {LEAN_FOLDER, "incubator"} if family == "main" else set()
                _clear(stale_dir, keep)
            continue
        written[tip] = write_book(config, run_dir, batches, tip, family,
                                  states=states, branch_plans=branch_plans, running=(tip == running))
    if include_library:
        write_library(run_dir, batches, states=states, branch_plans=branch_plans, running=running)
    return {"family": family, "books": written,
            "chapters": sum(item["chapters"] for item in written.values()),
            "left_out": left_out}


def main(argv: list) -> int:
    """@brief Rebuild a run's per-branch proof books from its current views, optionally finishing the views first.

    @details
    `python python/tree_books.py <run> [--finalize]`.  The run's configs
    and its folder become the configuration and output roots, as `main.py`
    sets them (`GL_CONFIG_DIR`, `GL_OUTPUT_DIR`).  With `--finalize` every
    branch whose batches form one build is finished as a full run's
    finalization finishes it (`run_modes.finalize_branches`: views,
    processing, verifier, Lean export and kernel check, then the books);
    without it only the books are written.  No batch runs.

    @param argv The arguments after the script's name.
    @return The verifier failures with `--finalize`, else 0.
    @invariant The run exists (asserted).
    """
    assert argv and set(argv[1:]) <= {"--finalize"}, "usage: tree_books.py <run> [--finalize]"
    root = Path(__file__).resolve().parent.parent
    run_dir = root / "files" / "runs" / argv[0]
    assert (run_dir / "run.json").is_file(), f"no run {argv[0]}: {run_dir / 'run.json'} does not exist"
    os.chdir(root)
    os.environ["GL_CONFIG_DIR"] = f"files/runs/{argv[0]}/configs"
    os.environ["GL_OUTPUT_DIR"] = f"files/runs/{argv[0]}"
    import run_modes
    from configuration_reader import batch_config_path, configuration_reader
    batches = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["batches"]
    if "--finalize" in argv:
        return run_modes.finalize_branches(batches)
    config = configuration_reader(batch_config_path("Visu"))
    states = branch_states(run_dir, batches)
    print(books_line(states).strip())
    branch_plans = _all_branch_plans(run_dir, batches, states, config_directory())
    active = [family for family in FAMILIES
              if any(branch_plans.get((state["tip"], family)) is not None for state in states)]
    for family in active:
        summary = write_books(config, run_dir, batches, family,
                              include_library=(family == "main" or "main" not in active))
        desc = ", ".join(f"{tip} ({info['chapters']})" for tip, info in summary["books"].items())
        print(f"[books] {family} books: {desc}"
              + (f"; left out: {', '.join(summary['left_out'])}" if summary["left_out"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
