# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""@brief Full-tree hardware compilation and reverse-compilation identity verification.

@details
Every full tree run (`run_modes.full_run` with ``branch is None``) verifies
every hardware circuit in the run's MPL folder back and forth:

1. **Discovery & forward compilation (`discover_circuits`).**  Every
   non-atomic definition in ``<mpl_folder>/interfaces.json`` is passed to
   ``gl_quick.exe --compile-hardware``.  Clean exit-code-2 refusals
   (specifications, single-index helpers, anchors, non-circuit math
   definitions) are skipped; crashes or malformed folders assert.  Every
   compiled circuit produces ``<Name>.sv`` and ``<Name>.hw.json``.
2. **Reverse compilation & identity check (`verify_folder_hardware`).**
   One shared native-check batch (`reverse_compiler.folder_batch`) and one
   shared definition-compact table (`reverse_compiler.definition_compacts`)
   are built for all compiled circuits of the folder; every circuit is then
   elaborated with Yosys across its width/shift/modulus test grid, read
   from its unelaborated slang syntax tree, and reverse-compiled through
   ``gl_quick.exe --reverse-names`` (`reverse_compiler.round_trip_design`).
   Every module of every circuit must come back as the existing GL entity
   of its own name.
3. **Gate semantics (`verify_run_hardware`).**  Returns the count of
   circuits that failed round-trip identity verification.  Results and
   artifacts are written under ``.debug/hardware_roundtrip/<run>/`` so
   failing circuits stay inspectable without polluting ``files/runs/<run>/``.
4. **The suite is optional, as the Lean toolchain is.**  On a computer
   without an OSS CAD Suite (`installed_suite` is None) the run prints one
   notice (`NOT_RUN`), leaves this stage out and does not fail; the proofs do
   not depend on it.  A suite that is set up but broken asserts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "python"))

from configurator import hardware as hardware_view  # noqa: E402
from configurator import model  # noqa: E402
import reverse_compiler  # noqa: E402

SUMMARY_FORMAT = "gl-hardware-roundtrip-1"
# How the notice of a full tree run without an OSS CAD Suite starts; the run report reads it.
NOT_RUN = "[hardware-roundtrip] not run: "
DEFAULT_MAX_WORKERS = min(8, os.cpu_count() or 4)


def installed_suite() -> Path | None:
    """@brief The OSS CAD Suite folder of this computer, or None when it has none.

    @details
    Consults `configurator.hardware.find_suite` first (machine setting, then
    ``GL_OSS_CAD_SUITE``, then ``yosys`` on ``PATH``), then the conventional
    installation path ``~/tools/oss-cad-suite``.  None is a defined answer,
    not a failure: the suite is optional, and a run does not fail on a
    computer without it, as with the Lean toolchain
    (`proof_export.live`).  A ``yosys`` on ``PATH`` without the rest of the
    suite, such as a package manager's, is no suite and names none.  A folder
    the setting or the environment names, or an existing conventional folder,
    must pass `configurator.hardware.suite_problem` (asserted — a broken
    suite is never silently bypassed).

    @return Path to the validated OSS CAD Suite root folder, or None.
    @invariant A suite that is set up is complete (asserted).
    """
    folder, source = hardware_view.find_suite()
    if folder is None or source == "path" and hardware_view.suite_problem(folder, source) is not None:
        folder, source = Path.home() / "tools" / "oss-cad-suite", "home"
        if not folder.is_dir():
            return None
    problem = hardware_view.suite_problem(folder, source)
    assert problem is None, f"OSS CAD Suite is required for full-tree hardware round-trip verification: {problem}"
    return folder


def locate_suite() -> Path:
    """@brief The OSS CAD Suite folder of a caller that cannot do without it.

    @details `installed_suite`; a computer without a suite asserts with
    installation instructions.

    @return Path to the validated OSS CAD Suite root folder.
    @invariant A usable OSS CAD Suite folder exists (asserted).
    """
    suite = installed_suite()
    assert suite is not None, (
        f"OSS CAD Suite is required for full-tree hardware round-trip verification: {hardware_view.SUITE_MISSING}")
    return suite


def _compile_one_candidate(mpl_folder: Path, name: str, executable: Path, designs_dir: Path) -> tuple:
    """@brief Attempt forward hardware compilation of one non-atomic MPL definition.

    @details
    Invokes ``gl_quick.exe --compile-hardware <mpl_folder> <name> <out>``.
    Exit code 0 must print the documented success line and write both
    ``<name>.sv`` and ``<name>.hw.json``; exit code 2 must print the
    documented refusal line and leave no files.  Any other exit code
    (crash, assertion, broken folder) asserts immediately.

    @param mpl_folder Absolute path to the MPL folder.
    @param name Definition name from ``interfaces.json``.
    @param executable Path to ``gl_quick.exe``.
    @param designs_dir Parent directory holding per-circuit output subfolders.
    @return ``(name, sv_path, line)`` when compiled, or ``(name, None, line)`` when cleanly refused.
    @invariant Exit code is 0 or 2 and output matches the compiler contract (asserted).
    """
    out = designs_dir / name
    out.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [str(executable), "--compile-hardware", str(mpl_folder), name, str(out)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    output = (completed.stdout + completed.stderr).strip()
    if completed.returncode == 2:
        assert len(lines) == 1 and lines[0].startswith("[compile-hardware] error "), \
            f"gl_quick.exe --compile-hardware {name}: exit code 2 without error line: {output[-2000:]}"
        assert not any(out.iterdir()), f"gl_quick.exe --compile-hardware {name}: wrote files despite exit code 2"
        shutil.rmtree(out)
        return name, None, lines[0]
    sv_path = out / f"{name}.sv"
    hw_json = out / f"{name}.hw.json"
    assert completed.returncode == 0 and len(lines) == 1 and lines[0].startswith(f"[compile-hardware] {name}: ") \
        and sv_path.is_file() and hw_json.is_file(), \
        f"gl_quick.exe --compile-hardware {name} failed (exit {completed.returncode}): {output[-2000:]}"
    return name, sv_path, lines[0]


def discover_circuits(mpl_folder: Path, executable: Path, designs_dir: Path,
                      max_workers: int = DEFAULT_MAX_WORKERS) -> list:
    """@brief Forward-compile every hardware circuit in an MPL folder.

    @details
    Reads ``interfaces.json`` in ``mpl_folder`` and tests every non-atomic
    entry with ``gl_quick.exe --compile-hardware`` in parallel, returning
    every compiled circuit in ``interfaces.json`` order.  A missing
    ``interfaces.json`` is a broken MPL folder and asserts.

    @param mpl_folder Absolute path to the MPL folder.
    @param executable Path to ``gl_quick.exe``.
    @param designs_dir Directory where compiled ``<Name>/<Name>.sv`` and ``<Name>.hw.json`` are written.
    @param max_workers Maximum parallel compiler worker threads.
    @return List of ``(name, sv_path)`` pairs in ``interfaces.json`` order for every compiled circuit.
    @invariant ``mpl_folder`` is a directory holding ``interfaces.json`` and ``executable`` is a file (asserted).
    """
    mpl_folder = Path(mpl_folder).resolve()
    executable = Path(executable).resolve()
    assert mpl_folder.is_dir(), f"{mpl_folder} is not a directory"
    assert executable.is_file(), f"native executable not found: {executable}"
    interfaces_path = mpl_folder / model.INTERFACES_FILE
    assert interfaces_path.is_file(), f"{mpl_folder} has no {model.INTERFACES_FILE}"
    interfaces = model.load_interfaces_file(interfaces_path)["interfaces"]
    candidates = [entry["name"] for entry in interfaces if not entry.get("atomic")]
    if not candidates:
        return []
    designs_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(max_workers, len(candidates)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda name: _compile_one_candidate(mpl_folder, name, executable, designs_dir), candidates))
    return [(name, sv_path) for name, sv_path, _line in results if sv_path is not None]


def verify_folder_hardware(mpl_folder: Path, work_dir: Path, executable: Path | None = None,
                           suite: Path | None = None, max_workers: int = DEFAULT_MAX_WORKERS) -> dict:
    """@brief Compile and reverse-compile every circuit in an MPL folder and verify identity.

    @details
    Empties and creates ``work_dir``, discovers and forward-compiles every
    circuit in ``mpl_folder`` (`discover_circuits`), runs slang parsing,
    multi-point Yosys elaboration, circuit checks and recovery in parallel
    (`reverse_compiler.prepare_round_trip_design`), builds one shared
    native-check batch (`reverse_compiler.folder_batch`) and one shared
    definition-compact table (`reverse_compiler.definition_compacts`), and
    names every recovered circuit in shared level-by-level native calls
    (`reverse_compiler.reverse_compile_recovered`) followed by per-circuit
    identity verification (`reverse_compiler.round_trip`).  Writes
    ``<work_dir>/summary.json`` and prints a concise ``[hardware-roundtrip]``
    report (plus failure details to stderr for any circuit whose round trip
    did not pass).

    @param mpl_folder The MPL folder to verify.
    @param work_dir Scratch/report folder (emptied first).
    @param executable Path to ``gl_quick.exe``, or None for `run_modes._find_gl_quick_exe`.
    @param suite Path to OSS CAD Suite, or None for `locate_suite` (only required when circuits > 0).
    @param max_workers Maximum parallel worker threads.
    @return Summary dict: ``format``, ``mpl_folder``, ``compiled_count``, ``passed_count``, ``failed_count``,
        ``seconds``, and ``circuits`` (one entry per compiled circuit in order).
    """
    started = time.perf_counter()
    mpl_folder = Path(mpl_folder).resolve()
    work_dir = Path(work_dir).resolve()
    if executable is None:
        import run_modes
        executable = Path(run_modes._find_gl_quick_exe()).resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    compiled = discover_circuits(mpl_folder, executable, work_dir / "designs", max_workers=max_workers)
    display_folder = model.stored_folder(mpl_folder)
    if not compiled:
        elapsed = round(time.perf_counter() - started, 3)
        summary = {
            "format": SUMMARY_FORMAT,
            "mpl_folder": display_folder,
            "compiled_count": 0,
            "passed_count": 0,
            "failed_count": 0,
            "seconds": elapsed,
            "circuits": [],
        }
        (work_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[hardware-roundtrip] {display_folder}: 0 circuits compiled; nothing to reverse-compile ({elapsed:.2f} s)")
        return summary

    if suite is None:
        suite = locate_suite()
    suite = Path(suite).resolve()

    reverse_root = work_dir / "reverse"
    reverse_root.mkdir()

    def prepare_one(item: tuple) -> tuple:
        name, sv_path = item
        try:
            prepared = reverse_compiler.prepare_round_trip_design(sv_path, name, mpl_folder, reverse_root / name, suite)
            return name, sv_path, prepared, None
        except reverse_compiler.Unsupported as reason:
            return name, sv_path, None, f"{name}: the round trip cannot read the circuit: {reason}"

    workers = max(1, min(max_workers, len(compiled)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        prepared_entries = list(pool.map(prepare_one, compiled))

    prepared_ok = [prepared for _name, _sv, prepared, err in prepared_entries if err is None]
    reports_by_name = {}
    unsupported_by_name = {}
    if prepared_ok:
        shared_config = work_dir / "shared_config"
        shared_config.mkdir()
        circuit_names = [name for name, _sv in compiled]
        tag = reverse_compiler.folder_batch(mpl_folder, circuit_names, shared_config)
        definitions = reverse_compiler.definition_compacts(
            executable, PROJECT_ROOT, shared_config, tag, None, mpl_folder, work_dir / "shared_definitions"
        )
        try:
            reports = reverse_compiler.reverse_compile_recovered(
                prepared_ok, executable, PROJECT_ROOT, shared_config, tag, None, mpl_folder,
                work_dir / "shared_reverse", definitions=definitions,
            )
            for prepared, report in zip(prepared_ok, reports):
                reports_by_name[prepared[1]] = (report, str(prepared[2] / "reverse_compilation.json"))
        except reverse_compiler.Unsupported:
            # Isolate each circuit individually so the offending circuit(s) are attributed cleanly in summary.json.
            for prepared in prepared_ok:
                try:
                    report = reverse_compiler.reverse_compile_recovered(
                        [prepared], executable, PROJECT_ROOT, shared_config, tag, None, mpl_folder,
                        prepared[2], definitions=definitions,
                    )[0]
                    reports_by_name[prepared[1]] = (report, str(prepared[2] / "reverse_compilation.json"))
                except reverse_compiler.Unsupported as reason:
                    unsupported_by_name[prepared[1]] = f"{prepared[1]}: the round trip cannot read the circuit: {reason}"

    circuit_results = []
    for name, sv_path, _prepared, err in prepared_entries:
        failure_line = err if err is not None else unsupported_by_name.get(name)
        if failure_line is not None:
            circuit_results.append({
                "name": name,
                "sv": str(sv_path),
                "passed": False,
                "lines": [failure_line],
                "report": None,
            })
            continue
        report, report_path = reports_by_name[name]
        passed, lines = reverse_compiler.round_trip(report)
        circuit_results.append({
            "name": name,
            "sv": str(sv_path),
            "passed": bool(passed),
            "lines": list(lines),
            "report": report_path,
        })

    passed_count = sum(1 for entry in circuit_results if entry["passed"])
    failed = [entry for entry in circuit_results if not entry["passed"]]
    elapsed = round(time.perf_counter() - started, 3)
    summary = {
        "format": SUMMARY_FORMAT,
        "mpl_folder": display_folder,
        "compiled_count": len(circuit_results),
        "passed_count": passed_count,
        "failed_count": len(failed),
        "seconds": elapsed,
        "circuits": circuit_results,
    }
    (work_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[hardware-roundtrip] {display_folder}: {passed_count}/{len(circuit_results)} circuits compiled and "
          f"reverse-compiled with exact identity ({elapsed:.2f} s)")
    for entry in failed:
        header = f"[hardware-roundtrip] FAIL {entry['name']}:"
        print(header)
        print(header, file=sys.stderr)
        for line in entry["lines"]:
            print(f"  {line}")
            print(f"  {line}", file=sys.stderr)
    return summary


def verify_run_hardware(run_dir: Path, work_dir: Path | None = None, executable: Path | None = None,
                        suite: Path | None = None, max_workers: int = DEFAULT_MAX_WORKERS) -> int:
    """@brief Verify all hardware circuits of a run's MPL folder during a full tree run.

    @details
    Reads ``<run_dir>/run.json`` to resolve the run's MPL folder via
    `configurator.model.folder_path`, runs `verify_folder_hardware` into
    ``.debug/hardware_roundtrip/<run_name>/`` (or ``work_dir`` when given),
    and returns the number of failing circuits so `run_modes.full_run` fails
    the full tree run on any mismatch.  Without a given suite and without one
    on this computer (`installed_suite`) it prints one notice (`NOT_RUN`),
    with what an incomplete suite on the ``PATH`` lacks, removes the results
    an earlier run left and returns 0.

    @param run_dir The run folder (``files/runs/<run>``) containing ``run.json``.
    @param work_dir Optional scratch/report folder; defaults to ``.debug/hardware_roundtrip/<run_dir.name>``.
    @param executable Optional path to ``gl_quick.exe``.
    @param suite Optional path to OSS CAD Suite; default: this computer's (`installed_suite`).
    @param max_workers Maximum parallel worker threads.
    @return Number of circuits that failed reverse-compilation identity verification (0 on full pass, and
        0 when the computer has no suite).
    @invariant ``<run_dir>/run.json`` exists and declares ``mpl_folder`` (asserted).
    """
    run_dir = Path(run_dir).resolve()
    run_file = run_dir / "run.json"
    assert run_file.is_file(), f"full-tree hardware round-trip requires {run_file}"
    document = json.loads(run_file.read_text(encoding="utf-8"))
    assert "mpl_folder" in document and document["mpl_folder"], f"{run_file} has no mpl_folder"
    mpl_folder = model.folder_path(document["mpl_folder"])
    target_work = Path(work_dir) if work_dir is not None else PROJECT_ROOT / ".debug" / "hardware_roundtrip" / run_dir.name
    if suite is None:
        suite = installed_suite()
        if suite is None:
            if target_work.exists():
                shutil.rmtree(target_work)
            found, source = hardware_view.find_suite()   # a Yosys on the PATH that belongs to no complete suite
            print(f"{NOT_RUN}this computer has no OSS CAD Suite, so the circuits of {model.stored_folder(mpl_folder)} "
                  "were not compiled and read back. The proofs do not depend on this check. To include it, unpack the "
                  f"suite from {hardware_view.SUITE_DOWNLOAD} and set {hardware_view.SUITE_ENVIRONMENT} to the folder "
                  "that holds bin and lib." + ("" if found is None else f" {hardware_view.suite_problem(found, source)}"))
            return 0
    summary = verify_folder_hardware(mpl_folder, target_work, executable=executable, suite=suite, max_workers=max_workers)
    return summary["failed_count"]


def main(argv: list | None = None) -> int:
    """@brief Command line: forward-compile and reverse-compile every circuit in an MPL folder.

    @details Parses ``--mpl-folder``, ``--out``, ``--executable``, ``--suite``,
    and ``--workers``, invokes `verify_folder_hardware`, and maps its failure
    count to process exit status ``0`` (all circuits exact identity) or ``1``.

    @param argv Command-line arguments (default: ``sys.argv[1:]``).
    @return 0 when every circuit passes exact identity, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description="Compile and reverse-compile every hardware circuit in an MPL folder.")
    parser.add_argument("--mpl-folder", default="files/definitions", help="MPL folder to verify")
    parser.add_argument("--out", default=".debug/hardware_roundtrip/cli", help="Scratch and summary output folder")
    parser.add_argument("--executable", help="Path to gl_quick.exe (default: auto-detected)")
    parser.add_argument("--suite", help="Path to OSS CAD Suite (default: setting / GL_OSS_CAD_SUITE / ~/tools/oss-cad-suite)")
    parser.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS, help="Parallel worker threads")
    args = parser.parse_args(argv)
    summary = verify_folder_hardware(
        Path(args.mpl_folder),
        Path(args.out),
        executable=Path(args.executable) if args.executable else None,
        suite=Path(args.suite) if args.suite else None,
        max_workers=args.workers,
    )
    return 0 if summary["failed_count"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
