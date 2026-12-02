# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.




import sys
import time

import multiprocessing

# Force UTF-8 for stdout/stderr so non-ASCII glyphs (em-dash, ASCII-art tail
# characters) survive shell redirection on Windows. Without this, Python falls
# back to the console's locale (often cp1252) and writes 0x97 instead of the
# UTF-8 em-dash, which then renders as a black-block in editors that read the
# log as UTF-8.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import os
import subprocess
from pathlib import Path

# The pipeline's Python modules live in python/ beside this file.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "python"))

from assertion_guard import require_assertions
import run_modes
from frame_timing import (
    StageTimer,
    configure_frame_timing,
    record_frame_timing,
)


# Path to the native gl_quick binary. Resolved relative to this file so
# the gate works identically when main.py is invoked from a worktree
# (`.worktree/<name>/`) or from the main repo. Windows-only suffix on
# Windows; POSIX paths elsewhere.
_GL_QUICK_EXE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "GL_Quick_VS", "GL_Quick",
    "gl_quick.exe" if os.name == "nt" else "gl_quick",
)


def _configure_peak_snapshot() -> None:
    """
    @brief Configure the optional two-pass resident snapshot mode.

    @details
    An unset or empty mode leaves ordinary process measurements unchanged.
    Scan and capture are explicit, mutually exclusive modes; only capture
    needs the external collector, using this pipeline's interpreter unless
    the caller supplied a nonempty interpreter path.

    @return None. Capture mode supplies GL_PEAK_PYTHON in the child environment.
    @invariant Invalid modes and empty explicit collector paths assert.
    """
    mode = os.environ.get("GL_PEAK_MODE", "")
    assert mode in ("", "scan", "capture"), "GL_PEAK_MODE must be scan or capture"
    if mode == "capture":
        interpreter = os.environ.get("GL_PEAK_PYTHON", sys.executable)
        assert interpreter, "GL_PEAK_PYTHON must name a Python interpreter"
        os.environ["GL_PEAK_PYTHON"] = interpreter


def _run_unit_test_gate():
    """Run the in-tree C++ unit-test harness; abort on any failure.

    @brief Gate a pipeline run on the native unit tests.

    @details
    Invokes ``gl_quick --unit-tests``. The harness
    runs synthetic proof inputs with configuration-backed fixtures, without
    a real pipeline proof run. The first failure aborts main.py before any
    pipeline work, so regressions are caught before the prover starts.

    Skipped silently when the binary does not exist yet (typical fresh
    clone before first build) so the bootstrap-cycle isn't blocked.

    @return None; a failing gate exits the process with the harness's code.
    """
    if not os.path.exists(_GL_QUICK_EXE):
        print(
            f"[main.py] {_GL_QUICK_EXE} not found; skipping unit-test gate.",
            file=sys.stderr,
        )
        return
    proc = subprocess.run(
        [_GL_QUICK_EXE, "--unit-tests"],
        check=False)
    if proc.returncode != 0:
        print(
            f"[main.py] Unit tests failed (exit {proc.returncode}). Aborting.",
            file=sys.stderr,
        )
        sys.exit(proc.returncode)


# Path to the Python verifier unit-test harness. Resolved relative to this
# file so the gate works identically from a worktree (`.worktree/<name>/`)
# and the main repo.
_VERIFIER_TEST_HARNESS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "tests", "test_harness.py",
)


def _run_verifier_unit_test_gate():
    """Run the Python verifier-side unit-test harness; abort on any failure.

    Invokes ``python tests/test_harness.py`` which imports every sibling
    ``test_verifier_<group>.py`` module and runs the full suite against the
    live ``verifier.py`` checkers: mostly subtle-error tests, plus positive
    sanity tests that prove the fixture rig is intact. Each failure test
    feeds a malformed ``ProofLine`` into the relevant ``TAG_CHECKERS`` entry
    (or ``verify_chapter`` for chapter-level meta-checks) and asserts the
    verifier reports a failure. Runtime is <5 s — comparable to the C++
    harness — so a regression in any checker surfaces before any pipeline
    work rather than after a 10–60-minute prover run.

    Skipped silently when ``tests/test_harness.py`` is absent (matches the
    fresh-clone fall-through used by ``_run_unit_test_gate``). Black-box:
    the harness imports ``verifier.py`` symbols and calls them as-is — zero
    modifications to verifier logic, in keeping with invariant I-16.
    """
    if not os.path.exists(_VERIFIER_TEST_HARNESS):
        print(
            f"[main.py] {_VERIFIER_TEST_HARNESS} not found; "
            "skipping verifier unit-test gate.",
            file=sys.stderr,
        )
        return
    # Flush the parent's buffered stdout/stderr before launching the harness
    # subprocess so its output does not interleave with anything still sitting
    # unflushed in the parent buffer (stdout is block-buffered when redirected
    # to a file).
    sys.stdout.flush()
    sys.stderr.flush()
    proc = subprocess.run(
        [sys.executable, _VERIFIER_TEST_HARNESS], check=False)
    if proc.returncode != 0:
        print(
            f"[main.py] Verifier unit tests failed "
            f"(exit {proc.returncode}). Aborting.",
            file=sys.stderr,
        )
        sys.exit(proc.returncode)


_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def _read_version() -> str:
    """Return the release-version string from the `VERSION` file at the repo root.

    Falls back to ``unknown`` when the file is absent (out-of-tree invocation
    or unstamped working copy).
    """
    path = os.path.join(_REPO_ROOT, "VERSION")
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
            return text if text else "unknown"
    except OSError:
        return "unknown"


def main():

    run_started_ns = time.perf_counter_ns()

    if "--version" in sys.argv[1:]:
        print(f"Generative Logic {_read_version()}")
        return

    # --shortcut runs the last batches of one branch of the run's tree again
    # (as many as its tip's shortcut_batches, chosen in the run configurator),
    # each in its own subfolder files/runs/<run>/<batch>/, from the subfolders
    # of the batches before them, which must still be what the run builds now;
    # it then writes the run's books without a Lean export.
    shortcut_mode = "--shortcut" in sys.argv[1:]

    # `--shortcut <batch>` names the batch a development step is about; the
    # shortcut checks it against the run before anything changes.
    shortcut_batch = _shortcut_batch(sys.argv) if shortcut_mode else None

    # --branch <tip>: only the root path of that tip runs (a branch run), and
    # its finalization writes the run's books; with --shortcut it names the
    # branch whose shortcut runs (needed when the run has several branches).
    branch = _option_value(sys.argv, "--branch")

    # --fresh-lean removes Lake's build folder before the Lean kernel check, so
    # every module is rebuilt; by default Lake rebuilds only the modules whose
    # sources or imports changed since the last run (its own content hashes).
    # The shortcut exports no Lean, so the flag belongs to full runs only.
    fresh_lean = "--fresh-lean" in sys.argv[1:]
    assert not (fresh_lean and shortcut_mode), \
        "--fresh-lean applies to full runs; the shortcut exports no Lean"

    # Phase 2 runs on the processor; there is no route to choose. A command
    # line that names one is refused rather than ignored.
    assert "--GPU" not in sys.argv[1:] and "--phase2-backend" not in sys.argv[1:], \
        "Phase 2 runs on the processor: main.py takes neither --GPU nor --phase2-backend"

    descriptor_positions = [
        index for index, argument in enumerate(sys.argv)
        if argument == "--run-descriptor"
    ]
    assert len(descriptor_positions) <= 1, \
        "--run-descriptor must be supplied at most once"
    if descriptor_positions:
        descriptor_position = descriptor_positions[0]
        assert descriptor_position + 1 < len(sys.argv), \
            "--run-descriptor requires a value"
        run_descriptor = sys.argv[descriptor_position + 1]
    else:
        run_descriptor = time.strftime("%Y%m%d_%H%M%S")
    assert run_descriptor and all(
        character.isalnum() or character in "-_"
        for character in run_descriptor
    ), "run descriptor must contain only letters, digits, hyphens, or underscores"

    # --run <run file>: the run configuration (files/runs/<run>/run.json,
    # written by the run configurator, python python/gui.py). It names the batches
    # in order and the folder of their compiled configs. Without --run the
    # shipped main run is used.
    run_positions = [
        index for index, argument in enumerate(sys.argv)
        if argument == "--run"
    ]
    assert len(run_positions) <= 1, "--run must be supplied at most once"
    if run_positions:
        assert run_positions[0] + 1 < len(sys.argv), "--run requires a run file"
        run_file = sys.argv[run_positions[0] + 1]
    else:
        run_file = DEFAULT_RUN_FILE

    start_time = time.time()

    # Wipe .debug/hashburst_trace.txt once per main.py session so each
    # full run starts with a clean trace. The C++ side (prover.cpp:2384)
    # only truncates conditionally on the first burst of a matching LB,
    # which would let stale traces from prior sessions survive when the
    # current session's target batch (e.g. IncubatorGauss1) is not run.
    # Truncating here gives "clean per main.py" semantics while still
    # preserving the trace across sibling gl_quick.exe invocations
    # within the same session (the previous truncate-at-process-start
    # in main.cpp wiped IncubatorGauss1's trace as soon as the
    # following Gauss-main batch started).
    os.makedirs(".debug", exist_ok=True)
    frame_timing_path = os.path.abspath(
        os.path.join(".debug", f"frame_timing_{run_descriptor}.jsonl")
    )
    configure_frame_timing(frame_timing_path)
    print(f"[frame-timing] {frame_timing_path}")

    startup_started_ns = time.perf_counter_ns()
    memory_log_path = os.path.abspath(
        os.path.join(".debug", f"memory_{run_descriptor}.log")
    )
    os.environ["GL_MEMORY_LOG_PATH"] = memory_log_path
    with open(memory_log_path, "w", encoding="utf-8") as memory_log:
        memory_log.write("# GL static-pool memory report\n\n")
        memory_log.write(f"Run descriptor: `{run_descriptor}`\n\n")
        memory_log.write(
            "Each peak is the independent high-water mark of one physical "
            "pool during one batch. Pool peaks are not additive.\n"
        )
    print(f"[memory-log] {memory_log_path}")
    open(".debug/hashburst_trace.txt", "w").close()
    open(".debug/trap.log", "w").close()

    # Wipe the whole of `.rt/` once per main.py session so each full run
    # starts with a clean view of the runtime-measurement artefacts. A
    # non-empty `.rt/` after a run is then unambiguous: every file was
    # written by THIS run. The folder holds the per-LB `<chain>.log`
    # snapshot of a pathological hashburst, the per-batch
    # `_aggregate_<tag>.log` cross-burst table, and `burst_phases.log`.
    # All three are written only when `RT_MEASUREMENT` is 1; the C++ side
    # never wipes the folder, it rewrites or appends in place.
    # When RT_MEASUREMENT == 0 (the default) no files are ever written
    # and this wipe is a no-op. See `docs/_meta/rt_measurement.md`.
    os.makedirs(".rt", exist_ok=True)
    for _stale in os.listdir(".rt"):
        _stale_path = os.path.join(".rt", _stale)
        if os.path.isfile(_stale_path):
            os.remove(_stale_path)
    record_frame_timing(
        "python.startup",
        (time.perf_counter_ns() - startup_started_ns) / 1_000_000_000.0,
        parent="run.total",
    )

    # C++ unit-test gate. Synthetic in-memory inputs, no real proof runs;
    # safe to run pre-pipeline. First failure aborts main.py before any
    # proof work.
    _configure_peak_snapshot()
    with StageTimer("python.unit_tests.cpp", parent="run.total"):
        _run_unit_test_gate()

    # Python verifier-side unit-test gate. Runs with the C++ gate, before the
    # pipeline: its fixtures are the frozen, test-owned tests/fixtures/ copies
    # (independent of the live run's GL_binaries/ the pipeline regenerates), so
    # the gate no longer waits on a populated GL_binaries/. First failure
    # aborts main.py before any 10-60-minute proof work.
    with StageTimer("python.unit_tests.verifier", parent="run.total"):
        _run_verifier_unit_test_gate()

    # One diagnostics log per pipeline run: the prover processes append
    # observation-only telemetry ([PHASE2-TIMING], [PHASE13-*],
    # [DELOAD], [SPLIT]) with batch and hashburst markers; truncating here
    # keeps exactly this run's telemetry in the file.
    diagnostics_log = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".debug", "run_diagnostics.log")
    os.makedirs(os.path.dirname(diagnostics_log), exist_ok=True)
    with open(diagnostics_log, "w", encoding="utf-8"):
        pass

    # Rule 31: temporary Rule-30 traps write to the dedicated trap file,
    # never stdout/stderr; truncate it once per pipeline run so the file
    # carries exactly this run's trap lines.
    traps_log = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".debug", "traps.log")
    with open(traps_log, "w", encoding="utf-8"):
        pass

    # The chain-selected section audit (GL_RT_AUDIT_CHAIN) appends to its own
    # file; truncate it once per pipeline run like the trap file.
    audit_log = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".debug", "rt_audit.log")
    with open(audit_log, "w", encoding="utf-8"):
        pass

    # The run's batch order and its compiled configs: checked against the run
    # file, then every Python stage and native process of the pipeline reads
    # the configs from the run's folder (GL_CONFIG_DIR) and writes below its
    # output root (GL_OUTPUT_DIR). The unit-test gates above select their
    # stable tests/fixtures/native_config inputs inside the native test
    # process; run selection sets the production configs, and the run's
    # memory limits with its memory status file for the prover.
    run = _select_run(run_file, run_descriptor)

    with StageTimer("python.pipeline", parent="run.total"):
        if shortcut_mode:
            verifier_failures = run_modes.shortcut_run(
                batches=run["batches"], branch=branch, named=shortcut_batch)
        else:
            verifier_failures = run_modes.full_run(fresh_lean=fresh_lean,
                                                   batches=run["batches"], branch=branch)

    end_time = time.time()
    record_frame_timing(
        "run.total",
        (time.perf_counter_ns() - run_started_ns) / 1_000_000_000.0,
        parent="root",
    )

    print(f"Overall runtime: {end_time - start_time:.5f} seconds")
    _exit_on_verifier_failures(verifier_failures)




DEFAULT_RUN_FILE = "files/runs/main/run.json"


def _select_run(run_file: str, run_descriptor: str | None = None) -> dict:
    """@brief Check a run's compiled configs and point the pipeline at the run's folder and memory limits.

    @details
    Loads the run file and its MPL folder's interfaces, asserts that the run's
    config folder holds exactly what the run compiles to
    (``configurator.compiler.check_compiled``) and that every MPL the run
    uses compiles (``configurator.mpl_check``), and sets, for every later
    Python stage and native process, ``GL_CONFIG_DIR`` to the run's config
    folder ``files/runs/<run>/configs`` and ``GL_OUTPUT_DIR`` to the run's
    folder ``files/runs/<run>``, below which each batch runs in its own
    subfolder (``run_tree``), for the full run and the shortcut alike.  Runs
    therefore never overwrite each other's outputs.  The run file must be
    ``files/runs/<run>/run.json``.

    The run's memory limits are run settings, never batch settings: they
    reach the prover as ``GL_RAM_LIMIT_BYTES`` and
    ``GL_SSD_DELOAD_LIMIT_BYTES`` (decimal byte counts), and
    ``GL_MEMORY_STATUS_PATH`` names the file the prover writes its memory,
    and CPU load to, which the GUI shows as the run's System load
    (``configurator.model.memory_environment``).  They are set after the
    unit-test gates, so a unit-test process never writes the GUI's file.
    The run's memory summary starts empty here
    (``configurator.model.reset_memory_summary``); every batch's final
    status joins it when the batch ends.
    Whether this computer can hold the limits is the GUI's check; the
    command line runs what the run file says.

    @param run_file Run file path, relative to the project root or absolute.
    @param run_descriptor The run descriptor, naming the memory status file
            ``.debug/memory_status_<descriptor>.json``; ``main`` always passes
            one (by default the run's start time), None (a caller that names
            none) gives ``.debug/memory_status.json``.
    @return Dict: ``name`` and ``batches`` (the run file's batches, the nodes of
            the run's tree: ``name``, ``config``, optional ``parent`` and, on a
            tip, ``shortcut_batches``).
    """
    from configurator import compiler, model, mpl_check
    path = Path(run_file)
    path = (path if path.is_absolute() else model.PROJECT_ROOT / path).resolve()
    run_name = path.parent.name
    assert path == (model.run_dir(run_name) / "run.json").resolve(), \
        f"a run file is files/runs/<run>/run.json, found {run_file}"
    run = model.load_run(run_name)
    order = compiler.check_compiled(run, model.folder_interfaces(model.mpl_folder(run)))
    failing = mpl_check.failing_uses(mpl_check.check_saved_folder(model.mpl_folder(run)),
                                     sorted({u["name"] for c in run["configs"] for u in c["mpls"]}))
    assert not failing, f"run {run_name} uses MPLs that do not compile: {', '.join(failing)}; "                         "open its MPL folder in the MPL editor and Compile"
    folder = model.compiled_dir(run_name).relative_to(model.PROJECT_ROOT).as_posix()
    os.environ["GL_CONFIG_DIR"] = folder
    os.environ["GL_OUTPUT_DIR"] = model.run_dir(run_name).relative_to(model.PROJECT_ROOT).as_posix()
    os.environ.update(model.memory_environment(run, run_descriptor))
    model.reset_memory_summary(Path(os.environ["GL_MEMORY_STATUS_PATH"]))
    print(f"[run] {run_name}: {', '.join(order)} (configs in {folder}, outputs in {os.environ['GL_OUTPUT_DIR']})")
    print(f"[memory] RAM limit {model.memory_limit_gib(run, model.RAM_LIMIT_KEY)} GiB, SSD deload limit "
          f"{model.memory_limit_gib(run, model.SSD_LIMIT_KEY)} GiB; status file {os.environ['GL_MEMORY_STATUS_PATH']}")
    return {"name": run_name, "batches": run["batches"]}


def _option_value(argv: list, option: str) -> str | None:
    """@brief Read the value of a command-line option that takes one, such as ``--branch <tip>``.

    @details
    The option may appear at most once, and when it does, its value follows
    it: a word that is no other option.  ``main.py --branch HWD1`` runs the
    branch that ends at HWD1; ``main.py --branch --shortcut`` is refused,
    since it names no branch.

    @param argv The command line, program name first (``sys.argv``).
    @param option The option, with its two dashes.
    @return The value, or None when the command line does not hold the option.
    @invariant The option appears at most once and is followed by its value (asserted).
    """
    positions = [index for index, argument in enumerate(argv) if argument == option]
    assert len(positions) <= 1, f"{option} must be supplied at most once"
    if not positions:
        return None
    position = positions[0]
    assert position + 1 < len(argv) and not argv[position + 1].startswith("--"), f"{option} requires a value"
    return argv[position + 1]


def _shortcut_batch(argv: list) -> str | None:
    """@brief Read the batch named after ``--shortcut``.

    @details
    ``main.py --shortcut <batch>`` names the batch a development iteration is
    about (FTA2 or ENT1); before the shortcut changes anything, the branch
    must hold it and the shortcut must run it, as one of the branch's last
    ``shortcut_batches`` batches (``run_modes.shortcut_run``,
    ``run_tree.replay_for_shortcut``). The argument after ``--shortcut``
    names the batch unless it is missing or another option (``--branch``,
    ``--run-descriptor`` and the like): ``main.py --shortcut --branch ENT2`` names
    none, and the shortcut runs the run file's choice as always. After a
    named batch only an option may follow, so a second batch or a typo is
    never silently ignored.

    @param argv The command line, program name first (``sys.argv``).
    @return The named batch, or None when the command names none.
    @invariant ``--shortcut`` appears exactly once; no stray argument follows
               a named batch (asserted).
    """
    assert argv[1:].count("--shortcut") == 1, "--shortcut must be supplied exactly once"
    position = argv.index("--shortcut", 1)
    following = argv[position + 1] if position + 1 < len(argv) else None
    if following is None or following.startswith("--"):
        return None
    stray = argv[position + 2] if position + 2 < len(argv) else None
    assert stray is None or stray.startswith("--"), \
        f"--shortcut {following}: stray argument {stray}; name at most one batch"
    return following


def _exit_on_verifier_failures(failures: int) -> None:
    """End a run whose verifier reported failures in a failed process status.

    @brief Make the process status agree with the verifier's verdict.

    @details
    A full run or a shortcut verifies its proof graphs at the end and
    prints the report, but a printed failure alone lets a CI job, a shell
    script or a release step that checks the exit status accept rejected
    proofs. Called after every output and timing record is written, this
    exits with status 1 when the verifier reported any failure, so the run
    fails while its outputs stay complete for inspection; an airtight run
    returns normally.

    @param failures The verifier failure count the run reported (main and
                    incubator graphs for a full run, the shortcut graph for
                    a shortcut); never negative.
    @return None when ``failures`` is 0; otherwise the process exits with 1.
    """
    assert failures >= 0, "a verifier failure count is never negative"
    if failures:
        print(f"[main.py] The verifier reported {failures} failure(s); "
              "exiting with status 1.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":


    require_assertions("main.py")
    multiprocessing.freeze_support()
    main()

