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
from configurator import model

# A run's proof books, relative to its folder `files/runs/<run>/`: the main and the incubator book, which the full run
# and the shortcut both write.
BOOKS = run_tree.BOOKS

# The run's verifier total, the last count a run prints when its verification
# completed: the count line after "All proof graphs verified." of the verified
# picture (`run_modes._verified_art`), or "Full run verification: N checks, M
# failures." / "Shortcut verification: …" (`run_modes._verification_totals`).
# Each verified graph's own headline (`verifier.print_report`) counts that graph
# alone and never stands for the run.
RUN_VERIFIER_TOTAL = re.compile(r"(?:All proof graphs verified\.\s+|verification: )(\d+) checks, (\d+) failures")


def book_folder(run_name, book):
    """@brief The folder of one proof book of a run.

    @details
    Every run keeps its outputs in its own folder, so its books are its own:
    the full run and the shortcut both write the run's main and incubator
    books (`run_tree.book_dirs`); the shortcut's replace the full run's.  The
    GUI serves them under `/proofs/<run>/<book>/`.

    @param run_name The run's name.
    @param book A key of `BOOKS`.
    @return The book's folder.
    @invariant The book is one of `BOOKS` (asserted).
    """
    assert book in BOOKS, f"no proof book {book!r}"
    return model.run_dir(run_name) / BOOKS[book]


def books(run_name):
    """@brief Which proof books of a run exist: each book's index page.

    @param run_name The run's name.
    @return Dict book name -> True when its `index.html` exists.
    """
    return {name: (book_folder(run_name, name) / "index.html").is_file() for name in BOOKS}


def books_written(run_name, since):
    """@brief Which proof books of a run were written at or after a moment: each book's index page.

    @details
    A run writes each of its books' index pages anew once its proofs are
    processed.  A run that fails before then leaves the books of an earlier
    run in place; one that fails after (the verifier reported failures, so
    `main.py` exits with 1 once every output is written) leaves its own.
    The run page's end dialog tells the two apart with this answer, so a
    failed run never offers an earlier run's book as its own.

    @param run_name The run's name.
    @param since A moment in seconds since the epoch: the start of the run.
    @return Dict book name -> True when its `index.html` exists and was modified at or after `since`.
    """
    pages = {name: book_folder(run_name, name) / "index.html" for name in BOOKS}
    return {name: page.is_file() and page.stat().st_mtime >= since for name, page in pages.items()}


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
        (`checks`, `failures`) and `lean` (`passed` / `failed`), each None
        when the log does not have it, `shortcut` and `books`.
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
    return {"batches": rows,
            "overall": float(overall[-1]) if overall else None,
            "verifier": {"checks": int(checks[-1][0]), "failures": int(checks[-1][1])} if checks else None,
            "lean": lean[-1] if lean else None,
            "shortcut": shortcut,
            "books": books(run_name)}
