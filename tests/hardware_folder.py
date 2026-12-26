# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Scratch inputs of the hardware view's tests: an MPL folder with the HWD ladder's MPLs, a run on it, a proof book.

The MPL folder holds the six HWD MPLs of `tests/fixtures/hardware` (the three
gates, the full adder and the helpers `mac` and `adderEq`), the anchor
`AnchorFTA` and the MPLs it uses, copied from `files/definitions` with their
interfaces, and `swappedAdder`, a full adder whose first application swaps
the constants i0 and i1, which the hardware compiler refuses.  A run on the
folder is laid out as a run tree writes it (`python/run_tree.py`): a tree of
one batch, `HWD1`, with its build record, and the view of its branch
`proof_graphs/HWD1/`, whose `theorems/theorems.txt` carries the fixture's six
proved rows with numbered variables; with a book, the view's processed graph
lists them with its sections, the run's compiled config of `HWD1` names its
anchor, and a minimal main book states them in chapters 1 to 6.  The run file
names its compiled configs inside the project, as every run file does; the
tests point `model.compiled_dir` at the run's own folder (`scratch_compiled_dir`).
Test scaffolding only: tests write these folders in scratch places (AGENTS.md
Rules 39 to 41 allow scratch folders written by tests).
"""

import json
import re
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "hardware"
DEFINITIONS = REPO_ROOT / "files" / "definitions"
HWD_MPLS = ("xorGate", "andGate", "orGate", "fullAdder", "mac", "adderEq")
ANCHOR_MPLS = ("AnchorFTA", "NaturalNumbers", "fXY", "fXYZ", "identity")
THEOREMS = [line for line in (FIXTURES / "theorems.txt").read_text(encoding="utf-8").splitlines() if line]
SWAPPED_LINE = ("[compile-hardware] error swappedAdder: the application (xorGate[i1,i0,a,b,t]) gives the constant slot "
                "i0 of xorGate the argument i1; a constant slot receives the same constant")
# A theorem of the book that is not about the design: chapter 0.
UNRELATED = "(>[N,i0,s,+,*,i1,i2,id](AnchorFTA[N,i0,s,+,*,i1,i2,id])(>[a,b,c](in3[a,b,c,+])(in3[b,a,c,+])))"
# The scratch run's one batch, its root and its tip, and its build record's id.
TIP = "HWD1"
RECORD_ID = "id-HWD1"


def make_hardware_folder(target):
    """Write the scratch MPL folder into `target` (created) and return it."""
    target = Path(target)
    target.mkdir(parents=True)
    project = json.loads((DEFINITIONS / "interfaces.json").read_text(encoding="utf-8"))
    fixture = json.loads((FIXTURES / "interfaces.json").read_text(encoding="utf-8"))
    for name in ANCHOR_MPLS:
        shutil.copyfile(DEFINITIONS / f"{name}.mpl", target / f"{name}.mpl")
    for name in HWD_MPLS:
        shutil.copyfile(FIXTURES / f"{name}.mpl", target / f"{name}.mpl")
    adder = (FIXTURES / "fullAdder.mpl").read_text(encoding="utf-8")
    assert "(fullAdder[" in adder and "(xorGate[i0,i1,a,b,t])" in adder
    (target / "swappedAdder.mpl").write_text(adder.replace("(fullAdder[", "(swappedAdder[")
                                             .replace("(xorGate[i0,i1,a,b,t])", "(xorGate[i1,i0,a,b,t])"), encoding="utf-8")
    entries = [i for i in project["interfaces"] if i.get("atomic") or i["name"] in ANCHOR_MPLS]
    hwd = {i["name"]: i for i in fixture["interfaces"]}
    entries += [hwd[name] for name in HWD_MPLS]
    entries.append(dict(hwd["fullAdder"], name="swappedAdder"))
    (target / "interfaces.json").write_text(json.dumps({"format": project["format"], "description": "Scratch folder of "
                                                        "the hardware view's tests.", "interfaces": entries}, indent=2),
                                            encoding="utf-8")
    return target


def make_array_folder(target, tops=("rippleCarry",)):
    """Write the scratch MPL folder plus the ladder's word-level MPLs `tops` into `target` and return it.

    Each of `tops` (the ladder's array `rippleCarry` by default) and every MPL it uses in turn that the scratch folder
    lacks (the word typing `sequence` and what that needs) are copied from `files/definitions` with their interfaces.
    """
    target = make_hardware_folder(target)
    project = {i["name"]: i for i in json.loads((DEFINITIONS / "interfaces.json").read_text(encoding="utf-8"))["interfaces"]}
    document = json.loads((target / "interfaces.json").read_text(encoding="utf-8"))
    pending = list(tops)
    while pending:
        name = pending.pop()
        source = DEFINITIONS / f"{name}.mpl"
        if (target / f"{name}.mpl").is_file() or not source.is_file():
            continue
        shutil.copyfile(source, target / f"{name}.mpl")
        document["interfaces"].append(project[name])
        pending.extend(re.findall(r"\(([A-Za-z][A-Za-z0-9]*)\[", source.read_text(encoding="utf-8")))
    (target / "interfaces.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    return target


def numbered_theorem(theorem):
    """A theorem with its variables numbered 1, 2, 3, ... in binding order, as a run's theorems.txt writes it."""
    from proof_export.mpl import map_arguments, parse_mpl, to_mpl
    expression = parse_mpl(theorem)
    order = {}

    def visit(node):
        for name in getattr(node, "bound_variables", ()):
            order.setdefault(name, str(len(order) + 1))
        for child in (getattr(node, "premise", None), getattr(node, "conclusion", None), getattr(node, "inner", None)):
            if child is not None:
                visit(child)
        for part in getattr(node, "parts", ()):
            visit(part)
    visit(expression)
    return to_mpl(map_arguments(expression, lambda name: order[name]))


def scratch_compiled_dir(run):
    """The compiled-config folder of a scratch run: `configs` of its own folder, which `model.RUNS_DIR` places."""
    from configurator import model
    return model.run_dir(run["name"]) / model.CONFIGS_FOLDER


def view_theorems(run, tip=TIP):
    """The theorems file of the view of a run's branch, `proof_graphs/<tip>/theorems/theorems.txt`."""
    return Path(run) / "proof_graphs" / tip / "theorems" / "theorems.txt"


def write_record(run, batch, ident, precursors=()):
    """Write a batch's build record into its subfolder: its id and its precursors' ids, as a run writes it."""
    (Path(run) / batch).mkdir(parents=True, exist_ok=True)
    (Path(run) / batch / "batch.json").write_text(json.dumps({
        "schema": 1, "batch": batch, "id": ident,
        "precursors": [{"batch": precursor, "id": precursor_id} for precursor, precursor_id in precursors]}),
        encoding="utf-8")


def write_view(run, tip, rows, sections, book=True):
    """Write the view of a run's branch: its theorems file with `rows` numbered and, with `book`, its processed graph.

    `sections` lists (batch, record id, row count) in path order and covers `rows`; the processed graph lists the
    rows with letters, as processing names them, and carries the sections.
    """
    view = Path(run) / "proof_graphs" / tip
    view_theorems(run, tip).parent.mkdir(parents=True)
    view_theorems(run, tip).write_text("".join(numbered_theorem(t) + "\n" for t in rows), encoding="utf-8")
    if book:
        processed = view / "processed_proof_graph"
        processed.mkdir()
        (processed / "global_theorem_list.txt").write_text("".join(f"{t}\tdirect\t\n" for t in rows), encoding="utf-8")
        first, listed = 0, []
        for batch, ident, count in sections:
            listed.append({"batch": batch, "id": ident, "first": first, "count": count})
            first += count
        assert first == len(rows), "the sections cover the view's rows"
        (processed / "batch_sections.json").write_text(json.dumps({"schema": 1, "sections": listed}), encoding="utf-8")


def write_book(run, chapters, tip=TIP):
    """Write a minimal main book for `tip` of `chapters` pages (`chapter0.html` to `chapter<chapters - 1>.html`)."""
    book = Path(run) / "books" / tip
    book.mkdir(parents=True, exist_ok=True)
    (book / "index.html").write_text("<!doctype html><title>book</title>", encoding="utf-8")
    for number in range(chapters):
        (book / f"chapter{number}.html").write_text(
            f"<!doctype html><title>chapter {number}</title><h1>Chapter {number}</h1>", encoding="utf-8")


def make_hardware_run(runs, name, folder, book=True):
    """Write a run `name` on `folder` into the runs folder `runs`, laid out as a run tree writes it.

    The run file (format gl-run-5) holds one config and one batch, `HWD1`; its subfolder holds the build record.  The
    view of its branch holds the unrelated theorem and the six fixture rows, numbered; with `book`, the view's
    processed graph lists them with letters as the batch's one section, `configs/ConfigHWD1.json` names the anchor and
    the main book states the unrelated theorem as chapter 0 and the six rows as chapters 1 to 6.  Returns the run's
    folder.
    """
    run = Path(runs) / name
    run.mkdir(parents=True)
    document = {"format": "gl-run-5", "name": name, "description": "", "mpl_folder": Path(folder).as_posix(),
                "compiled_configs": f"files/runs/{name}/configs",
                "configs": [{"name": TIP, "anchor": "AnchorFTA", "mpls": [{"name": n} for n in HWD_MPLS]}],
                "batches": [{"name": TIP, "config": TIP}]}
    (run / "run.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    write_record(run, TIP, RECORD_ID)
    rows = [UNRELATED] + THEOREMS
    write_view(run, TIP, rows, [(TIP, RECORD_ID, len(rows))], book)
    if book:
        (run / "configs").mkdir()
        (run / "configs" / f"Config{TIP}.json").write_text(json.dumps({"anchor_name": "AnchorFTA"}), encoding="utf-8")
        write_book(run, len(rows), tip=TIP)
    return run
