# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The report of a run the GUI started: per-batch run time, theorems, checks, proof books.

A run writes its log (standard output of `main.py`) and its stage timing
(`.debug/frame_timing_<descriptor>.jsonl`, one JSON line per measured stage).
The report reads both after the run: per batch the theorems proved and the
seconds of the conjecturer, the counterexample filter, the prover and the
whole batch; for the run its wall-clock time, the verifier's checks and the
Lean kernel check.  It also says which proof books of a run exist, so the
page can offer to open them.
"""

import json
import re

import run_tree
import tree_books
from configurator import model

# The two proof-book families per branch under `files/runs/<run>/books/<tip>/` (`main` and `incubator`).
BOOKS = run_tree.BOOKS

# The run's verifier total, the last count a run prints when its verification
# completed: the count line after "All proof graphs verified." of the verified
# picture (`run_modes._verified_art`), or "Full run verification: N checks, M
# failures." / "Shortcut verification: …" (`run_modes._verification_totals`).
# Each verified graph's own headline (`verifier.print_report`) counts that graph
# alone and never stands for the run.
RUN_VERIFIER_TOTAL = re.compile(r"(?:All proof graphs verified\.\s+|verification: )(\d+) checks, (\d+) failures")


def books_folder(run_name):
    """@brief The folder holding all proof books and the Proof Library page of a run.

    @details
    Every run stores its branch proof books (`<tip>/`) and its unified Proof
    Library (`index.html`) under `files/runs/<run>/books/`.  The GUI serves this
    root under `/proofs/<run>/`.

    @param run_name The run's name.
    @return The run's `books/` folder.
    """
    return run_tree.books_dir(model.run_dir(run_name))


def book_folder(run_name, tip, family="main"):
    """@brief The folder of one proof book of a branch of a run.

    @details
    Every run keeps its outputs in its own folder, and each branch `tip` of the
    run keeps its main proof book under `files/runs/<run>/books/<tip>/` and
    its incubator book under `files/runs/<run>/books/<tip>/incubator/`
    (`run_tree.book_dir`).  The GUI serves them under `/proofs/<run>/<tip>/`.

    @param run_name The run's name.
    @param tip The branch's tip batch name.
    @param family Either `"main"` or `"incubator"`.
    @return The book's folder.
    @invariant `tip` is a safe single folder name and `family` is one of `BOOKS` (asserted).
    """
    assert family in BOOKS, f"no proof book {family!r}"
    return run_tree.book_dir(model.run_dir(run_name), tip, family)


def books(run_name):
    """@brief Which per-branch proof books of a run exist, in tree order of the run's tips.

    @details
    Loads the run's tree from `run.json` and checks each tip's `index.html` for
    both the main and incubator book families, paired with the branch's human
    `book_title` (`run_tree.book_title`).  Returns an empty list when no
    `run.json` exists for `run_name` (such as synthetic test run names).

    @param run_name The run's name.
    @return List of dicts `{"tip", "title", "main", "incubator"}` in tree order.
    """
    if not (model.run_dir(run_name) / "run.json").is_file():
        return []
    batches = model.load_run(run_name)["batches"]
    return [
        {
            "tip": tip,
            "title": run_tree.book_title(batches, tip),
            "main": (book_folder(run_name, tip, "main") / "index.html").is_file(),
            "incubator": (book_folder(run_name, tip, "incubator") / "index.html").is_file(),
        }
        for tip in run_tree.tips(batches)
    ]


def books_written(run_name, since):
    """@brief Which per-branch proof books of a run were written at or after `since`.

    @details
    A run writes each of its branch books' index pages anew once its proofs
    are processed.  A run that fails before then leaves the books of an earlier
    run in place; one that fails after leaves its own.  The run page's end
    dialog uses this map per tip so a failed run never offers an earlier run's
    book as its own.  Returns an empty map when no `run.json` exists for
    `run_name`.

    @param run_name The run's name.
    @param since A moment in seconds since the epoch: the start of the run.
    @return Dict mapping each branch tip to `{"main": bool, "incubator": bool}`.
    """
    if not (model.run_dir(run_name) / "run.json").is_file():
        return {}
    batches = model.load_run(run_name)["batches"]
    written = {}
    for tip in run_tree.tips(batches):
        written[tip] = {
            family: ((page := book_folder(run_name, tip, family) / "index.html").is_file()
                     and page.stat().st_mtime >= since)
            for family in tree_books.FAMILIES
        }
    return written


def batch_seconds(timing_lines, tag):
    """@brief Seconds of one batch's stages, summed over the stage-timing lines.

    @details
    Stages: `native.conjecturer` (Python launches the conjecturer), the
    batch executable `native.<tag>` with its child `native.ce_filter`, and for
    a batch with the equivalence round the round's executable
    `native.<tag>.equivalence_round` and the merge `native.<tag>.equivalence_merge`
    (D-763).  The batch total is conjecturer, round,
    merge and batch executable.  A batch without conjecture generation has no
    conjecturer stage (0 s); a batch without counterexample filtering has no
    filter stage; the filter stage counts the main run's filter only (the
    round's stages name the round as parent).  The prover's seconds are the
    log's `Runtime prover` (`run_report`), not a stage: the stage
    `native.prover` leaves out the intermittent compression (D-533), which
    `Runtime prover` includes.

    @param timing_lines Decoded stage-timing records.
    @param tag The batch tag.
    @return Dict with `conjecturer`, `ce_filter` and `total` seconds; a stage
        the batch did not run is None.
    """
    def total(stage, parent=None):
        found = [r["seconds"] for r in timing_lines
                 if r["stage"] == stage and r["batch"] == tag and (parent is None or r["parent"] == parent)]
        return sum(found) if found else None

    conjecturer = total("native.conjecturer")
    executable = total(f"native.{tag}")
    preparation = sum(total(stage) or 0.0 for stage in (f"native.{tag}.equivalence_round",
                                                          f"native.{tag}.equivalence_merge"))
    return {"conjecturer": conjecturer,
            "ce_filter": total("native.ce_filter", f"native.{tag}"),
            "total": None if executable is None else executable + (conjecturer or 0.0) + preparation}


def run_report(log_text, timing_text, batches, run_name, shortcut=False):
    """@brief The report of a run from its log and its stage timing.

    @details
    The log names, in run order, the theorems each batch proved
    (`Number proven theorems: N`) and the seconds of its prover run
    (`Runtime prover: S seconds`, printed by `ProofRunReporter::reportCompletion`
    from "Prover started." to the prover's completion report, intermittent
    compression included: the number the ledgers and the landing table
    quote); its end carries the run's verifier total
    (`RUN_VERIFIER_TOTAL`: every passed and failed check of the graphs the
    run verified), the Lean kernel check and `Overall runtime`.  A run that
    ended early reports the batches it reached; the others have no numbers,
    and a run that stopped before its verifier total has no verifier count,
    even when a graph's own verifier headline was printed.  A shortcut
    reports the batches it replayed.

    @param log_text The run's log.
    @param timing_text The run's stage-timing file (JSON lines).
    @param batches The batch tags the run executed, in run order.
    @param run_name The run's name, whose books are listed.
    @param shortcut Whether the run was the run's shortcut.
    @return Dict: `batches` (one dict per batch: `tag`, `theorems`, `prover`
        and the seconds of `batch_seconds`), `overall` seconds, `verifier`
        (`checks`, `failures`), `lean` (`passed` / `failed`) and `hardware`
        (a full tree run's hardware round trip: `passed` of `circuits`, or
        "not run" on a computer without the OSS CAD Suite), each None when
        the log does not have it, `shortcut` and `books`.
    """
    timing = [json.loads(line) for line in timing_text.splitlines() if line.strip()]
    theorems = [int(n) for n in re.findall(r"Number proven theorems:\s*(\d+)", log_text)]
    assert len(theorems) <= len(batches), "the log names more batches than the run has"
    provers = [float(s) for s in re.findall(r"Runtime prover:\s*([0-9][0-9.]*(?:[eE][-+]?[0-9]+)?)", log_text)]
    assert len(provers) <= len(batches), "the log names more prover runs than the run has batches"
    rows = [dict(tag=tag, theorems=theorems[k] if k < len(theorems) else None,
                 prover=provers[k] if k < len(provers) else None, **batch_seconds(timing, tag))
            for k, tag in enumerate(batches)]
    overall = re.findall(r"Overall runtime:\s*([0-9.]+)", log_text)
    checks = RUN_VERIFIER_TOTAL.findall(log_text)
    lean = re.findall(r"\[lean-export\] kernel check (passed|failed)", log_text)
    circuits = re.findall(r"^\[hardware-roundtrip\] .*: (\d+)/(\d+) circuits ", log_text, re.MULTILINE)
    hardware = ({"passed": int(circuits[-1][0]), "circuits": int(circuits[-1][1])} if circuits else
                "not run" if "[hardware-roundtrip] not run: " in log_text else None)
    return {"batches": rows,
            "overall": float(overall[-1]) if overall else None,
            "verifier": {"checks": int(checks[-1][0]), "failures": int(checks[-1][1])} if checks else None,
            "lean": lean[-1] if lean else None,
            "hardware": hardware,
            "shortcut": shortcut,
            "books": books(run_name)}
