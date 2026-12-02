# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A run's two proof books, assembled from the views of its branches.

A run's batches form a tree (`run_tree`); every branch, a root-to-tip path,
has its view `proof_graphs/<tip>/` with its processed graphs, whose
`batch_sections.json` names the batch of every processed theorem
(`process_proof_graphs.write_batch_sections`).  A run has two books, the
main book `full_proof_graph/` and the incubator book
`incubator/full_proof_graph/` (`run_tree.BOOKS`); a batch belongs to the
incubator book when its name starts with `Incubator`, as the run's
schedule decides (`run_modes.batch_schedule`).

A book has one section per batch, in tree order, and one chapter numbering
across the tree in section order; its pages stay `chapter<N>.html`.  A
section is rendered once, from the first branch in tree order whose path
holds it; a section several branches share is identical in each of their
graphs (asserted).  A branch is in the books only when it is up to date:
every batch of its path has a build record built on the current records of
its precursors (`run_tree.stale_reason`) and its view's main graph was
processed from exactly those records.  A batch of no such branch is drawn
grey in the tree picture at the top of each book's index, with the reason.
Each branch's Lean export lies in the main book: `lean_export/` for the
run's first branch, `lean_export_<tip>/` for every other (`lean_folder`).

`python python/tree_books.py <run> [--finalize]` rebuilds the two books of
run `<run>` from its current views; `--finalize` first finishes the view of
every branch whose batches form one build (processing, verifier, Lean), as
a full run's finalization does, without running a batch.
"""

import html
import json
import os
import shutil
import sys
from pathlib import Path

import generate_full_proof_graph
import process_proof_graphs
import run_tree
from configuration_reader import config_directory

FAMILIES = ("main", "incubator")
# A family's processed graph inside a view.
PROCESSED = {"main": "processed_proof_graph", "incubator": "incubator/processed_proof_graph"}
LEAN_FOLDER = "lean_export"
# The tree picture's geometry, as the run page's canvas lays a tree out (app.js, treeLayout), smaller.
NODE_W, NODE_H, COLUMN, ROW, PAD = 150, 38, 166, 54, 12


def family_of(batch: str) -> str:
    """@brief The book a batch's chapters belong to.

    @details
    A run's schedule groups `Incubator<Base><n>` batches before their main
    batch by name (`run_modes.batch_schedule`); their theorems form the
    incubator graph and book, every other batch's the main ones.

    @param batch The batch's name.
    @return `incubator` or `main`.
    """
    return "incubator" if batch.startswith("Incubator") else "main"


def lean_folder(batches: list, tip: str) -> str:
    """@brief The folder of a branch's Lean export inside the run's main book.

    @details
    The run's first branch keeps the folder a run of one branch has,
    `lean_export/`; every other branch has `lean_export_<tip>/`, so each
    branch's chapters link their own certified export and Lake keeps each
    branch's build folder between runs.

    @param batches The run file's batches.
    @param tip A tip of the run.
    @return The folder's name.
    @invariant The tip is a tip of the run (asserted).
    """
    ends = run_tree.tips(batches)
    assert tip in ends, f"{tip} is no tip of the run; its branches end at {', '.join(ends)}"
    return LEAN_FOLDER if tip == ends[0] else f"{LEAN_FOLDER}_{tip}"


def _record_ids(run_dir: Path, path: list) -> dict:
    """@brief The current build-record id of every batch of a path.

    @param run_dir The run's folder.
    @param path Batch names, each with its record.
    @return Batch name to record id.
    """
    return {tag: run_tree.read_record(run_tree.batch_dir(run_dir, tag))["id"] for tag in path}


def branch_states(run_dir: Path, batches: list) -> list:
    """@brief Every branch of a run, whether it is in the books, and the sections its view's graphs hold.

    @details
    A branch is in the books when its path is one consistent build
    (`run_tree.stale_reason`) and its view's main graph was processed from
    exactly the current records of the path's main batches (its sections'
    batches and ids, `process_proof_graphs.read_batch_sections`).  A family's
    graph of the view counts only when it was processed from the current
    records of the path's batches of that family; the incubator graph of a
    view may be absent, when another branch's view holds it.

    @param run_dir The run's folder.
    @param batches The run file's batches.
    @return Per tip in tree order a dict: `tip`, `path`, `view`, `reason`
            (empty when the branch is in the books, else why not) and
            `sections` (per family the view's current sections, or None).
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

    @param state A branch state (`branch_states`) whose view has the family's graph.
    @param family `main` or `incubator`.
    @return The lines of its `global_theorem_list.txt`.
    """
    listed = state["view"] / PROCESSED[family] / "global_theorem_list.txt"
    return listed.read_text(encoding="utf-8").splitlines()


def book_plan(run_dir: Path, batches: list, family: str, states: list, config_dir: Path) -> dict:
    """@brief The sections of one book in tree order, the branch each is rendered from, and the book's numbering.

    @details
    The book's sections are the batches of the family on the paths of the
    branches in the books, in tree order.  Each is rendered from the first
    such branch in tree order whose view holds the family's graph with that
    section, and its chapters take the next numbers of the book.  Every
    graph of the family in the books maps its rows to book numbers by
    (batch, position inside the batch's section), so a branch's chapters
    cite and are cited by the book's numbers; a section shared by several
    graphs must hold the same theorems in the same order in each (asserted).
    A batch of the family that is in no such section is left out, with the
    reason: its branches are out of date, or no current view holds its graph.
    A section's anchor is read from its batch's compiled config in
    `config_dir`: the pipeline passes its config folder (`config_directory`),
    the GUI's hardware view the run's (`model.compiled_dir`), since the GUI
    serves every run from one process.

    @param run_dir The run's folder.
    @param batches The run file's batches.
    @param family `main` or `incubator`.
    @param states The run's branch states (`branch_states`).
    @param config_dir The run's compiled-config folder, holding `Config<batch>.json` of every batch of a section.
    @return Dict: `family`; `sections` (in tree order: `batch`, `config`,
            `anchor`, `source` (the tip it is rendered from), `first` (its
            first row in that graph), `count`, `start` (its first book
            number)); `total`; `graphs` (tip to processed folder, for every
            graph of the family in the books); `numbers` (tip to the book
            number of every row of its graph); `rows` (tip to the batch of
            every row); `left_out` (batch to reason).
    @invariant A shared section is identical in every graph holding it, and every row of a graph in the books
               has a book number (asserted).
    """
    in_books = [state for state in states if not state["reason"]]
    holders = [state for state in in_books if state["sections"][family] is not None]
    configs = {batch["name"]: batch["config"] for batch in batches}
    sections, left_out, start = [], {}, 0
    rows_of = {state["tip"]: _section_rows(state, family) for state in holders}
    for name in run_tree.tree_order(batches):
        if family_of(name) != family:
            continue
        on_branches = [state for state in states if name in state["path"]]
        if not any(state in in_books for state in on_branches):
            first = next(state for state in on_branches if state["reason"])
            left_out[name] = f"out of date: {first['reason']}; run branch {first['tip']}"
            continue
        sources = [state for state in holders if name in [s["batch"] for s in state["sections"][family]]]
        if not sources:
            tip = next(state["tip"] for state in on_branches if state in in_books)
            left_out[name] = f"its proof graph was not processed in a current view; run branch {tip}"
            continue
        held = {}
        for state in sources:
            section = next(s for s in state["sections"][family] if s["batch"] == name)
            held[state["tip"]] = (section, rows_of[state["tip"]][section["first"]:section["first"] + section["count"]])
        source = sources[0]["tip"]
        for tip, (_, theorem_rows) in held.items():
            assert theorem_rows == held[source][1], (
                f"the section {name} differs between the graphs of branches {source} and {tip}: a batch shared by "
                f"several branches must have the same theorems in the same order in each")
        section = held[source][0]
        config = json.loads((Path(config_dir) / f"Config{name}.json").read_text(encoding="utf-8"))
        sections.append({"batch": name, "config": configs[name], "anchor": config.get("anchor_name", ""),
                         "source": source, "first": section["first"], "count": section["count"], "start": start})
        start += section["count"]
    starts = {section["batch"]: section["start"] for section in sections}
    numbers, row_batches = {}, {}
    for state in holders:
        tip, mapped, owners = state["tip"], [], []
        for section in state["sections"][family]:
            mapped.extend(starts[section["batch"]] + offset for offset in range(section["count"]))
            owners.extend([section["batch"]] * section["count"])
        assert len(mapped) == len(rows_of[tip]), f"the sections of branch {tip} do not cover its {family} graph"
        numbers[tip], row_batches[tip] = mapped, owners
    return {"family": family, "sections": sections, "total": start, "left_out": left_out,
            "graphs": {state["tip"]: state["view"] / PROCESSED[family] for state in holders},
            "numbers": numbers, "rows": row_batches}


def tree_layout(batches: list) -> dict:
    """@brief The tree picture's layout: the root at the top, children one row below, siblings left to right.

    @details
    As the run page lays its tree out (`app.js`, `treeLayout`): depth first
    in the run file's order, a batch without children takes the next
    column, a parent stands over the middle of its first and last child.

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


def tree_figure(batches: list, plans: dict, family: str, out_dir: Path, sibling_dir: Path) -> str:
    """@brief The tree picture at the top of a book's index: every batch of the run, each a node that opens its section.

    @details
    An inline SVG in the books' theme (`proof_theme` roles only): a node of
    this book's family links to its section (`#section-<batch>`), a node of
    the other family to its section in the other book; a batch left out of
    its book is drawn grey, without a link, its tooltip saying why.  Each
    node names its batch and its number of chapters.

    @param batches The run file's batches.
    @param plans Both books' plans (`book_plan`), by family.
    @param family The family of the book whose index shows the picture.
    @param out_dir The book's folder.
    @param sibling_dir The other book's folder.
    @return The figure's HTML.
    """
    at = tree_layout(batches)
    columns = max(x for x, _ in at.values()) + 1
    depth = max(level for _, level in at.values())
    width, height = int(columns * COLUMN + 2 * PAD), int((depth + 1) * ROW + PAD)
    left = lambda name: PAD + at[name][0] * COLUMN + (COLUMN - NODE_W) / 2
    top = lambda name: PAD / 2 + at[name][1] * ROW
    sibling = os.path.relpath(sibling_dir, out_dir).replace(os.sep, "/")
    edges, nodes = [], []
    for batch in batches:
        if "parent" in batch:
            parent, name = batch["parent"], batch["name"]
            x1, y1 = left(parent) + NODE_W / 2, top(parent) + NODE_H
            x2, y2 = left(name) + NODE_W / 2, top(name)
            bend = max(10, (y2 - y1) / 2)
            edges.append(f"<path class='tree-edge' d='M {x1:g} {y1:g} C {x1:g} {y1 + bend:g}, {x2:g} {y2 - bend:g}, "
                         f"{x2:g} {y2:g}'/>")
    for name in run_tree.tree_order(batches):
        kind = family_of(name)
        plan = plans[kind]
        section = next((s for s in plan["sections"] if s["batch"] == name), None)
        x, y = left(name), top(name)
        label = html.escape(name)
        if section is None:
            tooltip = f"{name}: {plan['left_out'][name]}"
            href, classes, count = None, "tree-node left-out", "out of date"
        else:
            last = section["start"] + section["count"] - 1
            span = (f"chapters {section['start']}–{last}" if section["count"] > 1 else
                    f"chapter {section['start']}" if section["count"] else "no chapters")
            book = "this book" if kind == family else f"the {kind} book"
            tooltip = f"{name}: {span} in {book}"
            href = f"#section-{name}" if kind == family else f"{sibling}/index.html#section-{name}"
            classes = "tree-node" + ("" if kind == family else " other-book")
            count = _chapters(section["count"])
        shape = (f"<title>{html.escape(tooltip)}</title>"
                 f"<rect x='{x:g}' y='{y:g}' width='{NODE_W}' height='{NODE_H}' rx='8'/>"
                 f"<text class='tree-node-name' x='{x + NODE_W / 2:g}' y='{y + 16:g}'>{label}</text>"
                 f"<text class='tree-node-count' x='{x + NODE_W / 2:g}' y='{y + 30:g}'>{html.escape(count)}</text>")
        group = f"<g class='{classes}' data-batch='{label}'>{shape}</g>"
        nodes.append(group if href is None else
                     f"<a href='{html.escape(href, quote=True)}' aria-label='{html.escape(tooltip, quote=True)}'>"
                     f"{group}</a>")
    other = "incubator" if family == "main" else "main"
    return (f"  <details class='book-tree' open><summary>Run tree</summary>\n"
            f"  <svg class='book-tree-picture' width='{width}' height='{height}' viewBox='0 0 {width} {height}' "
            f"role='img' aria-label='The run&#39;s tree of batches'>{''.join(edges)}{''.join(nodes)}</svg>\n"
            f"  <p class='book-tree-note'>A batch of this book opens its section; a batch of the {other} book "
            f"opens it there (dashed); a grey batch is out of date, and its tooltip says why.</p></details>\n")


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
    """@brief Whether another branch's view holds a current incubator graph with every incubator batch of a branch.

    @details
    A shortcut that runs no incubator batch finishes its branch's main graph
    only; its view is made anew, so the incubator book's sections of the
    branch must come from another branch in the books whose view holds them
    (`book_plan`).  When none does, the branch's own finalization processes
    its incubator graph.

    @param run_dir The run's folder.
    @param batches The run file's batches.
    @param tip The branch being finished.
    @return True when every incubator batch of the branch's path has its section in another current view.
    """
    needed = [tag for tag in run_tree.root_path(batches, tip) if family_of(tag) == "incubator"]
    held = {section["batch"] for state in branch_states(run_dir, batches)
            if state["tip"] != tip and not state["reason"] and state["sections"]["incubator"] is not None
            for section in state["sections"]["incubator"]}
    return set(needed) <= held


def _clear(out_dir: Path, keep: set) -> None:
    """@brief Empty a book's folder but the Lean exports of the branches in the book.

    @details
    A Lean export folder (`lean_export`, `lean_export_<tip>`) of a branch in
    the book stays, its Lake build folder included; one of a branch that is
    no longer in the book goes with the pages.

    @param out_dir The book's folder.
    @param keep The names of the Lean export folders that stay.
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


def write_book(config, run_dir: Path, batches: list, family: str, running: str = None) -> dict:
    """@brief Write one of a run's two books from the views of its branches in the books.

    @details
    The book's folder is emptied (`_clear`), the "used by" lists of every
    graph of the book are joined in the book's numbering
    (`generate_full_proof_graph.tree_used_by`), and each branch that is the
    source of a section renders its sections as one `BookPart`, in tree
    order; the last writes the index: the tree picture (`tree_figure`), then
    the sections with their headings (`section_heading`).  The other book's
    graphs are the peers its citations link into, numbered as that book
    numbers them.  A branch's chapters link its Lean export
    (`lean_folder`) when the export holds a kernel-check log.

    @param config Visualizer configuration of the run (`ConfigVisu.json`).
    @param run_dir The run's folder.
    @param batches The run file's batches.
    @param family `main` or `incubator`.
    @param running The tip whose Lean kernel check is still running while the book is written, or None.
    @return Dict: `sections` (batch, count) in book order, `chapters` (the book's chapter count) and
            `left_out` (batch to reason).
    @invariant Some branch in the books holds the family's graph (asserted).
    """
    run_dir = Path(run_dir).resolve()
    states = branch_states(run_dir, batches)
    plans = {name: book_plan(run_dir, batches, name, states, config_directory()) for name in FAMILIES}
    plan = plans[family]
    books = run_tree.book_dirs(run_dir)
    out_dir, other = Path(books[family]), "incubator" if family == "main" else "main"
    sources = list(dict.fromkeys(section["source"] for section in plan["sections"]))
    assert sources, (f"no branch of the run in the books holds its {family} proof graph: "
                     f"{books_line(states).strip()}")
    lean = {tip: lean_folder(batches, tip) for tip in plan["graphs"]} if family == "main" else {}
    _clear(out_dir, set(lean.values()))
    used_by = {}
    for tip, proc_dir in plan["graphs"].items():
        for cited, citing in generate_full_proof_graph.tree_used_by(config, proc_dir, plan["numbers"][tip]).items():
            used_by.setdefault(cited, set()).update(citing)
    siblings = [{"proc_dir": proc_dir, "out_dir": Path(books[other]), "numbers": plans[other]["numbers"][tip]}
                for tip, proc_dir in plans[other]["graphs"].items()]
    figure = tree_figure(batches, plans, family, out_dir, Path(books[other]))
    collected = {"entries": {}, "definitions": {}, "popups": {}, "lean": []}
    for position, tip in enumerate(sources):
        rows = frozenset(row for section in plan["sections"] if section["source"] == tip
                         for row in range(section["first"], section["first"] + section["count"]))
        index = None
        if position == len(sources) - 1:
            index = {"entries": dict(collected["entries"]), "definitions": dict(collected["definitions"]),
                     "popups": dict(collected["popups"]), "lean": list(collected["lean"]), "figure": figure,
                     "sections": [dict(section, heading=section_heading(section, number))
                                  for number, section in enumerate(plan["sections"], 1)]}
        export = lean.get(tip)
        has_export = export is not None and (out_dir / export / "kernel_check.log").is_file()
        part = generate_full_proof_graph.BookPart(
            numbers=tuple(plan["numbers"][tip]), rows=rows, total=plan["total"], used_by=used_by,
            sections=tuple(plan["rows"][tip]), binaries_dir=run_tree.view_dir(run_dir, tip) / run_tree.BINARIES,
            lean_folder=export if has_export else None, branch=tip, index=index)
        result = generate_full_proof_graph.generate_proof_graph_pages(
            config, proc_dir=plan["graphs"][tip], out_dir=out_dir, sibling_graphs=siblings,
            lean_kernel_check_running=tip == running, part=part)
        collected["entries"].update(result["entries"])
        collected["definitions"] = {**result["definitions"], **collected["definitions"]}
        collected["popups"] = {**result["popups"], **collected["popups"]}
        collected["lean"].extend(result["lean"])
    return {"sections": [(section["batch"], section["count"]) for section in plan["sections"]],
            "chapters": plan["total"], "left_out": plan["left_out"]}


def main(argv: list) -> int:
    """@brief Rebuild a run's two books from its current views, optionally finishing the views first.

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
    for family in FAMILIES:
        summary = write_book(config, run_dir, batches, family)
        print(f"[books] {family} book: {summary['chapters']} chapters in {len(summary['sections'])} sections "
              f"({', '.join(f'{batch} {count}' for batch, count in summary['sections'])})"
              + (f"; left out: {', '.join(summary['left_out'])}" if summary["left_out"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
