# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Local web server of the run configurator.

Serves two pages from `configurator/static/` and a small JSON interface
they call: the run configurator (`index.html`) and the MPL editor
(`mpl.html`).  The run page compiles every edit in memory to show what it
compiles to; files change only when the user saves: Save writes the run file,
then compiles the run and writes its batch configs.  The MPL editor edits an
MPL folder (definition files and `interfaces.json`); its Compile checks every
MPL of the folder (`configurator/mpl_check.py`) and its Save writes the
folder; its hardware view compiles an MPL to SystemVerilog, draws it and
checks it against a run's theorems (`configurator/hardware.py`).  The menu saves a run with everything that belongs to it into a
folder and loads such a folder back (`configurator/variants.py`).  The Run
button starts `main.py --run <run file>` as a child process — the full run of
the run's tree, with `--branch <tip>` the branch the page ticks, or with
`--shortcut` a branch's shortcut when the batches before the ones it runs
again are still what the run builds (`run_tree.shortcut_check`) — unless an
MPL the run uses does not compile or
this computer cannot hold the run's memory limits (`configurator/machine.py`);
both pages show its log in their console, the run page its System load (the
memory and CPU load the prover writes to the run's memory status file),
and the Stop button stops it with every process it started.  Every run keeps
its configs and outputs in its own folder `files/runs/<run>/`, each batch's in
a subfolder of its own; the pages serve a run's proof books from there.

Only 127.0.0.1 is served.  A request the user's input cannot satisfy (an
assertion of the compiler, an unknown file) answers with HTTP 400 and the
message, which the page shows next to the control; the server keeps running.
A browser that closes a connection (a closed tab or browser) ends that
connection, whether it was waiting for a request or receiving an answer, and
the server goes on serving the others (`Handler.handle`).
"""

import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import run_tree
import proof_theme
from configurator import catalog
from configurator import compiler
from configurator import filters
from configurator import hardware
from configurator import machine
from configurator import model
from configurator import mpl_check
from configurator import notation
from configurator import report
from configurator import variants

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml",
                 ".json": "application/json; charset=utf-8", ".txt": "text/plain; charset=utf-8",
                 ".lean": "text/plain; charset=utf-8", ".log": "text/plain; charset=utf-8",
                 ".woff2": "font/woff2", ".ico": "image/x-icon"}
# How the operating system tells the server that the browser closed a connection, at the server's next read or
# write on it: Windows names the connection aborted (WinError 10053) or reset (10054), Linux and macOS reset or a
# broken pipe.
CLIENT_CLOSED = (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)
# The memory status file the prover of every batch writes (`model.memory_status_path`): each field with its types.
STATUS_SCHEMA = 2
_NUMBER = (int, float)
STATUS_FIELDS = {"schema": (int,), "batch": (str,), "pid": (int,), "ram_limit_bytes": (int,), "ram_used_bytes": (int,),
                 "ssd_limit_bytes": (int,), "ssd_used_bytes": (int,), "ssd_peak_bytes": (int,),
                 "ssd_deload_started": (bool,), "final": (bool,), "logical_cpus": (int,), "cpu_gl_percent": _NUMBER,
                 "cpu_machine_percent": _NUMBER}


# The prover's line before each allowed memory failure's assert, and the failure's name.
MEMORY_FAILURES = {"[RAM-EXHAUSTED]": "RAM exhausted", "[SSD-EXHAUSTED]": "SSD exhausted"}


def memory_failure(log_text):
    """@brief The allowed memory failure that ended a run, read from the run's log.

    @details
    A run may stop on memory in two ways, each announced by one prover line
    just before its assert: `[RAM-EXHAUSTED]` and `[SSD-EXHAUSTED]`
    (`MEMORY_FAILURES`).  The run page names the
    failure beside the exit code.  A line may carry another stream's text in
    front of the marker, so a marker anywhere in a line counts; the last one
    in the log wins.

    @param log_text The run's whole log.
    @return "RAM exhausted" or "SSD exhausted"; None when the log announces no memory failure.
    """
    found = None
    for line in log_text.splitlines():
        for marker, name in MEMORY_FAILURES.items():
            if marker in line:
                found = name
    return found


def read_status_file(path):
    """@brief Read and check the memory status file the prover writes, the source of a run's System load.

    @details
    The prover of every batch replaces the file atomically about once a
    second and once more at the batch's end, so it is read whole, waiting out
    the instant of a replacement, which on Windows refuses the open
    (`model.read_replaced_file`).  Its
    fields: `schema` (2), `batch` (the batch's tag), `pid` (the batch's
    process), `ram_limit_bytes` and `ram_used_bytes` (GL's memory pools in
    use), `ssd_limit_bytes`, `ssd_used_bytes` (deload files on disk now) and
    `ssd_peak_bytes` (the batch's most so far), `ssd_deload_started` (the
    batch moved live logic-block state to the SSD to stay within the RAM
    limit), `final` (written at the batch's end), `logical_cpus`, `cpu_gl_percent` (the batch process's CPU
    over the last sample of about a second, as a share of all logical
    processors) and `cpu_machine_percent` (the whole machine's CPU over the
    same interval).
    Each batch is a new process and starts its values afresh; `main.py` runs
    the batches one after another into the same file.

    @param path The file (`model.memory_status_path`).
    @return The status as a dict.
    @invariant The file holds exactly these fields with their types, schema 2, a batch tag, a positive process id,
        limits and processor count, counts that are not negative, a deload peak not below the deload now, and
        percentages from 0 to 100 (asserted).
    """
    status = json.loads(model.read_replaced_file(path))
    assert type(status) is dict and set(status) == set(STATUS_FIELDS), \
        f"{path}: a memory status holds exactly the fields {sorted(STATUS_FIELDS)}, found {status!r}"
    for key, kinds in STATUS_FIELDS.items():
        assert type(status[key]) in kinds, \
            f"{path}: {key} must be of type {' or '.join(k.__name__ for k in kinds)}, found {status[key]!r}"
    assert status["schema"] == STATUS_SCHEMA, f"{path}: memory status schema {status['schema']}, not {STATUS_SCHEMA}"
    assert status["batch"] and status["pid"] > 0, f"{path}: no batch tag or process id: {status!r}"
    assert status["ram_limit_bytes"] > 0 and status["ssd_limit_bytes"] > 0 and status["logical_cpus"] > 0, \
        f"{path}: a limit or the processor count is not positive: {status!r}"
    assert status["ram_used_bytes"] >= 0 and 0 <= status["ssd_used_bytes"] <= status["ssd_peak_bytes"], \
        f"{path}: a negative count, or a deload peak below the deload now: {status!r}"
    for key in ("cpu_gl_percent", "cpu_machine_percent"):
        assert 0 <= status[key] <= 100, f"{path}: {key} = {status[key]!r} is not 0 to 100"
    return status


class RunProcess:
    """The one pipeline run the GUI may have started, with its log and its System load."""

    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.log_path = None
        self.command = None
        self.started = None
        self.run_name = None
        self.stopped = False
        self.ended = None
        self.descriptor = None
        self.batches = None
        self.report = None
        self.folder = None
        self.shortcut = False
        self.branch = None
        # The run's memory status file and what the run's samples of it showed so far (`system_load`).
        self.status_path = None
        self.last_sample = None
        self.deload_started = False
        self.memory_failure = None
        self.ssd_peak_bytes = 0

    def start(self, run_name, shortcut=False, branch=None):
        """@brief Start `main.py --run files/runs/<run>/run.json` unless a run is already active.

        @details
        A run whose MPLs (with every MPL they use) do not all compile does not
        start: the MPL editor's Compile lists their problems.  Nor does a run
        whose memory limits this computer cannot hold (`machine.limit_problems`;
        the run page lists them under Problems).  The saved run
        is compiled first (`compile_saved`), so its configs follow the MPL
        folder as saved — an MPL saved since the last compile changes the
        run's `ConfigVisu.json` — and `main.py --run` finds what the run
        compiles to.  Without a branch the full run runs every batch of the
        run's tree once; a branch (`--branch <tip>`, the tip ticked on the run
        page) runs the root path of that tip.  The shortcut (`--shortcut`)
        runs the last batches of one branch again — the ticked one, or the
        only one — from the subfolders of the batches before them; it starts
        only when those are still what the run builds as compiled now
        (`shortcut_status`), else the answer gives the reason, which asks for
        a full run first.

        @param run_name The run to execute.
        @param shortcut True to start a branch's shortcut instead of a full or branch run.
        @param branch The tip of the branch to run, or None for the whole tree (the only branch for the shortcut).
        @return A status dict as `status()` returns.
        @invariant A branch is a tip of the saved run (asserted).
        """
        run = model.load_run(run_name)
        failing = mpl_check.failing_uses(mpl_check.check_saved_folder(model.mpl_folder(run)), run_mpls(run))
        assert not failing, f"run {run_name} uses MPLs that do not compile: {', '.join(failing)}; " \
                            "the MPL editor's Compile shows why"
        problems = machine.limit_problems(run, machine.machine_facts())
        assert not problems, f"run {run_name} cannot run on this computer: " \
                             f"{'; '.join(p['message'] for p in problems)}; lower the limit on the run page"
        compile_saved(run_name)
        tree = run["batches"]
        if branch is not None:
            assert branch in run_tree.tips(tree), \
                f"run {run_name} has no branch ending at {branch}; its branches end at {', '.join(run_tree.tips(tree))}"
        if shortcut:
            verdict = shortcut_status(run_name, tree, branch)
            assert verdict["possible"], f"the shortcut of run {run_name} cannot run: {verdict['reason']}"
            batches = verdict["batches"]
        else:
            batches = run_tree.tree_order(tree) if branch is None else run_tree.root_path(tree, branch)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        descriptor = f"gui_{run_name}{'_' + branch if branch else ''}{'_shortcut' if shortcut else ''}_{stamp}"
        run_file = (model.run_dir(run_name) / "run.json").relative_to(model.PROJECT_ROOT).as_posix()
        command = [sys.executable, "main.py", "--run", run_file, "--run-descriptor", descriptor]
        if branch is not None:
            command += ["--branch", branch]
        if shortcut:
            command.append("--shortcut")
        status = self.launch(command, model.PROJECT_ROOT / ".debug" / f"run_{descriptor}.log", run_name,
                             descriptor, batches, shortcut, branch)
        with self.lock:
            self.folder = model.mpl_folder(run).resolve()
        return status

    def launch(self, command, log_path, run_name, descriptor=None, batches=None, shortcut=False, branch=None):
        """@brief Start a command as the GUI's run, its output written to a log file.

        @details
        On Linux and macOS the run gets its own process group, so `stop`
        reaches every process it starts; on Windows `stop` follows the
        process tree.

        @param command The command line (list).
        @param log_path File that receives standard output and error.
        @param run_name The run's name, for the status.
        @param descriptor The run descriptor `main.py` names its stage-timing file and its memory status file
            after; None for a command that writes neither (no run report, no System load).
        @param batches The batch tags the command executes, in run order, for the run report.
        @param shortcut Whether the command is the run's shortcut, for the run report.
        @param branch The tip of the branch the command runs (`--branch`), or None for the whole tree or, for the
            shortcut, the run's only branch; the page names the run by it.
        @return A status dict as `status()` returns.
        @invariant At most one run is active; the log lies inside the project.
        """
        with self.lock:
            assert self.process is None or self.process.poll() is not None, "a run is already in progress"
            assert model.PROJECT_ROOT in log_path.parents, f"the run log {log_path} must lie inside the project"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path, self.command, self.run_name, self.stopped = log_path, command, run_name, False
            self.descriptor, self.batches, self.report, self.folder = descriptor, batches, None, None
            self.shortcut, self.branch = shortcut, branch
            # A new run shows no System load until its first batch writes its status file; a file of the same name
            # from an earlier run (a run restarted within the second of its descriptor) never shows as this run's.
            self.status_path = model.memory_status_path(descriptor) if descriptor is not None else None
            self.last_sample, self.deload_started, self.ssd_peak_bytes = None, False, 0
            self.memory_failure = None
            if self.status_path is not None:
                self.status_path.unlink(missing_ok=True)
            log = open(log_path, "w", encoding="utf-8")
            self.process = subprocess.Popen(command, cwd=model.PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=not sys.platform.startswith("win"))
            log.close()
            self.started, self.ended = time.time(), None
        return self.status()

    def locks(self, run_name=None, folder=None):
        """@brief Whether the active run forbids changing a run or an MPL folder.

        @details
        A run reads its batch configs and its MPL folder until it ends, so
        neither the running run nor its MPL folder may change meanwhile;
        other runs and folders may.

        @param run_name A run the page wants to save, or None.
        @param folder An MPL folder the editor wants to write, or None.
        @return The running run's name when it is affected, else None.
        """
        with self.lock:
            if self.process is None or self.process.poll() is not None or self.run_name is None:
                return None
            if run_name == self.run_name or (folder is not None and Path(folder).resolve() == self.folder):
                return self.run_name
            return None

    def active_run(self):
        """@brief The name of the run in progress, or None."""
        with self.lock:
            return self.run_name if self.process is not None and self.process.poll() is None else None

    def stop(self):
        """@brief Stop the active run together with every process it started.

        @details
        The batch in progress is left incomplete; the next run starts it again.

        @return A status dict as `status()` returns (state `stopped`).
        @invariant A run is in progress.
        """
        with self.lock:
            assert self.process is not None and self.process.poll() is None, "no run is in progress"
            stop_process_tree(self.process)
            self.stopped = True
        return self.status()

    def log(self, start):
        """@brief The run log from a byte offset on, for the pages' console.

        @details
        While the run goes only complete lines are returned, so a line is
        never shown in two halves; the page asks again from `next`.

        @param start Byte offset the page has shown up to.
        @return A dict with `text`, `next` (the new offset), `log` (project path or None), `state` and `exit_code`.
        """
        with self.lock:
            if self.process is None or not self.log_path.exists():
                return {"text": "", "next": 0, "log": None, "state": "idle", "exit_code": None}
            code = self.process.poll()
            with open(self.log_path, "rb") as log:
                log.seek(start)
                data = log.read()
            if code is None:
                data = data[:data.rfind(b"\n") + 1]
            state = "running" if code is None else "stopped" if self.stopped else "finished"
            return {"text": data.decode("utf-8", errors="replace").replace("\r\n", "\n"), "next": start + len(data),
                    "log": self.log_path.relative_to(model.PROJECT_ROOT).as_posix(), "state": state, "exit_code": code}

    def system_load(self, running):
        """@brief The run's System load: its latest memory status sample, with what the run's samples showed so far.

        @details
        Called by `status` with the lock held, so about once a second while
        the run page follows the run.  The run's memory status file
        (`model.memory_status_path`) appears when the run's first batch
        writes it and then always holds the latest sample, between two batches
        the last batch's final one.  Two values cover the whole run instead of
        the batch whose sample is shown: whether SSD deload to stay within the
        RAM limit has started in any sample read so far or in any finished
        batch (the run's summary, `model.memory_run_summary_path`; the run page
        opens its System load popup on it, once per run) and the most deload
        any of them showed.  After the run
        the last sample stays until the next run starts, also when the file is
        gone by then.

        @param running Whether the run's process still runs.
        @return None before the first sample, and for a command started without a descriptor; else a dict with the
            latest sample's `batch`, `final`, `ram_limit_bytes`, `ram_used_bytes`, `ssd_limit_bytes`,
            `ssd_used_bytes`, `logical_cpus`, `cpu_gl_percent` and `cpu_machine_percent` (`read_status_file`),
            and the run's `deload_started` and `ssd_peak_bytes`.
        @invariant While the run runs, its status file stays once written: the prover replaces it, never removes it
            (asserted).
        """
        if self.status_path is not None and self.status_path.is_file():
            sample = read_status_file(self.status_path)
            self.last_sample = sample
            self.deload_started = self.deload_started or sample["ssd_deload_started"]
            self.ssd_peak_bytes = max(self.ssd_peak_bytes, sample["ssd_peak_bytes"])
        else:
            assert self.last_sample is None or not running, \
                f"the memory status file {self.status_path} disappeared while the run runs"
        # The run's summary (main.py folds every finished batch into it) covers
        # the batches no page watched; it appears when main.py selects the run.
        summary_path = None if self.status_path is None else model.memory_run_summary_path(self.status_path)
        if summary_path is not None and summary_path.is_file():
            summary = json.loads(model.read_replaced_file(summary_path))
            self.deload_started = self.deload_started or summary["deload_started"]
            self.ssd_peak_bytes = max(self.ssd_peak_bytes, summary["ssd_peak_bytes"])
        if self.last_sample is None:
            return None
        shown = {key: value for key, value in self.last_sample.items()
                 if key not in ("schema", "pid", "ssd_deload_started", "ssd_peak_bytes")}
        return dict(shown, deload_started=self.deload_started, ssd_peak_bytes=self.ssd_peak_bytes)

    def status(self, books_of=None):
        """@brief State of the started run (running, finished or stopped, with its exit code) and the log's last lines.

        @param books_of The run whose proof books the answer lists (the run the page shows); None for the started run's.
        @return A dict with `state`, `exit_code`, `run`, `shortcut`, `branch` (the tip of a branch run or of the
            shortcut's ticked branch, else None), `command`, `log`, `seconds`, `tail`, `report`, `books` (of
            `books_of`), `run_books` (of the started run), `run_books_written` (which of them the started run wrote,
            `report.books_written`), `system_load` (`system_load`) and `memory_failure` (`memory_failure`, for a run
            that ended with an error; else None); only `state` and `books` before any run started.
        """
        with self.lock:
            if self.process is None:
                return {"state": "idle", "books": report.books(books_of) if books_of else []}
            code = self.process.poll()
            if code is not None and self.ended is None:
                self.ended = time.time()
                if code != 0 and not self.stopped:
                    self.memory_failure = memory_failure(
                        self.log_path.read_text(encoding="utf-8", errors="replace"))
                if self.descriptor is not None and not self.stopped:
                    timing = model.PROJECT_ROOT / ".debug" / f"frame_timing_{self.descriptor}.jsonl"
                    self.report = report.run_report(self.log_path.read_text(encoding="utf-8", errors="replace"),
                                                    timing.read_text(encoding="utf-8") if timing.is_file() else "",
                                                    self.batches, self.run_name, self.shortcut)
            tail = []
            if self.log_path.exists():
                tail = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            state = "running" if code is None else "stopped" if self.stopped else "finished"
            return {"state": state, "exit_code": code,
                    "run": self.run_name, "shortcut": self.shortcut, "branch": self.branch,
                    "command": " ".join(self.command),
                    "log": self.log_path.relative_to(model.PROJECT_ROOT).as_posix(),
                    "seconds": round((self.ended or time.time()) - self.started), "tail": tail,
                    "report": self.report, "books": report.books(books_of or self.run_name),
                    "run_books": report.books(self.run_name),
                    "run_books_written": report.books_written(self.run_name, self.started),
                    "system_load": self.system_load(code is None),
                    "memory_failure": self.memory_failure}


def stop_process_tree(process, grace=10):
    """@brief Stop a process and every process it started, and wait until it has ended.

    @details
    Windows: `taskkill /T /F` ends the process tree.  Linux and macOS: the
    process leads its own group (`start_new_session`); the group gets
    SIGTERM, and SIGKILL when it has not ended after `grace` seconds.

    @param process A `subprocess.Popen` started by `RunProcess.launch`.
    @param grace Seconds the group has to end after SIGTERM.
    @return The process's exit code.
    """
    if sys.platform.startswith("win"):
        done = subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, text=True)
        assert done.returncode == 0 or process.poll() is not None, f"taskkill failed: {done.stdout} {done.stderr}"
        return process.wait(60)
    os.killpg(process.pid, signal.SIGTERM)
    try:
        return process.wait(grace)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        return process.wait(60)


RUN_PROCESS = RunProcess()


def library_payload():
    """@brief Everything the pages need once: atomic interfaces and readings, runs, parameter catalog, value types.

    @details `array_widths` gives the hardware view's width control its range and its first value: the cells an
    array is drawn at (`hardware.LEAST_CELLS`, `MOST_CELLS`, `DEFAULT_CELLS`).
    """
    return {
        "array_widths": {"least": hardware.LEAST_CELLS, "most": hardware.MOST_CELLS, "default": hardware.DEFAULT_CELLS},
        "atomic": model.ATOMIC_INTERFACES,
        "atomic_readings": notation.atomic_readings(),
        "runs": model.list_runs(),
        "catalog": {"conjecturer": catalog.CONJECTURER_PARAMETERS, "prover": catalog.PROVER_PARAMETERS},
        "value_types": [{"label": t, "name": n, "help": h} for t, n, h in catalog.VALUE_TYPES],
        "usage_fields": [{"field": f, "key": k, "default": d} for f, k, d in compiler.USAGE_FIELDS],
        "filter_help": filters.HELP,
        "notation": catalog.NOTATION,
        "theme_css": proof_theme.THEME_TOKENS_CSS,
    }


def compiled_folder_name(run):
    """@brief The run's config folder as the page shows it: relative to the project when it lies inside."""
    folder = model.compiled_dir(run)
    return folder.relative_to(model.PROJECT_ROOT).as_posix() if model.PROJECT_ROOT in folder.parents else str(folder)


def run_mpls(run):
    """@brief The MPL names a run's configs use, sorted.

    @details
    Every config of the run compiles, also one no batch uses yet
    (`compiler.compile_run`), so the MPLs of every config count.

    @param run The run document.
    @return The MPL names, sorted.
    """
    return sorted({u["name"] for c in run["configs"] for u in c["mpls"]})


def runs_on(folder):
    """@brief The runs whose MPL folder is `folder`.

    @param folder Absolute folder path.
    @return Sorted run names.
    """
    folder = Path(folder).resolve()
    return [r for r in model.list_runs() if model.mpl_folder(model.load_run(r)).resolve() == folder]


def runs_out_of_date(folder):
    """@brief The runs on an MPL folder whose config folder is not what they compile to from the folder as saved.

    @details
    A save in the MPL editor can leave the configs of every run on the folder
    out of date, also of runs the user is not looking at: a batch's
    conjectures file, an MPL or `interfaces.json` changed, while each run's
    run file stayed as it was.  The run page names the out-of-date files of
    the run it shows (`check_run`), and a run that is out of date does not
    start until Save on its run page compiles it again (`compiler.check_compiled`).
    The MPL editor names the runs with this answer, so that a change to a
    file several runs read reaches all of them.  Each run on the folder
    (`runs_on`) is compiled in memory from the saved folder, as `check_run`
    compiles it, and its config folder compared (`compiler.compiled_differences`).
    A run that does not compile is a draft (`compile_saved`): the compiler
    stops it with an assertion, whose reason is what the run page shows for
    it, and that reason is its entry here.

    @param folder Absolute path of the MPL folder.
    @return Dict run name -> `{"files": [...]}`, the sorted names of the differing files, for a run that compiles
        but whose config folder differs, or `{"does_not_compile": reason}` for a run that does not compile; a run
        whose config folder holds exactly what it compiles to is not listed.
    """
    folder = Path(folder)
    result = mpl_check.check_saved_folder(folder)
    definitions = {d["name"]: d for d in mpl_check.library(result)}
    interfaces = model.folder_interfaces(folder)
    out = {}
    for name in runs_on(folder):
        run = model.load_run(name)
        try:
            configs, _reports, rows = compiler.compile_run(run, interfaces, definitions, result["conjectures"])
        except AssertionError as stopped:   # a draft run: both outcomes are the contract, as on the run page
            out[name] = {"does_not_compile": str(stopped)}
            continue
        files = compiler.compiled_differences(run, configs, rows)
        if files:
            out[name] = {"files": files}
    return out


def folder_payload(folder):
    """@brief What the run page needs of a run's MPL folder, as saved.

    @param folder Absolute folder path.
    @return A dict with `mpl_folder` (stored form), `interfaces`, `definitions` (`mpl_check.library`) and
        `mpl_check` (the folder's problems and per-MPL uses, from which the page picks the run's).
    """
    assert Path(folder).is_dir(), f"the MPL folder {folder} does not exist"
    result = mpl_check.check_saved_folder(folder)
    return {"mpl_folder": model.stored_folder(folder), "interfaces": model.folder_interfaces(folder),
            "definitions": mpl_check.library(result), "mpl_check": result}


def shortcut_status(run_name, batches, branch):
    """@brief Whether the shortcut of a branch of run `run_name` can run its last batches again now, and why not.

    @details
    The shortcut runs the last batches of one branch again in their own
    subfolders — as many as the tip's shortcut choice says
    (`run_tree.shortcut_count`) — from the subfolders of the batches before
    them (`run_tree.shortcut_check`): each of those must have its build
    record, built from the config, supplied conjectures, MPL folder and
    `ConfigVisu.json` the run compiles to now, after the batches before it as
    they are.  The configs and supplied conjectures of the batches the
    shortcut runs may differ, since it prepares those batches from them
    again.  The run page asks with its tree and shortcut choices as shown,
    possibly unsaved, and its ticked branch; the inputs are the saved ones.
    Every reason asks for a full run first.

    @param run_name The run's name.
    @param batches The run's batches as the page shows them: the nodes of its tree.
    @param branch The tip of the branch, or None for a run with one branch (`run_tree.shortcut_branch`).
    @return The verdict of `run_tree.shortcut_check` (`possible`, `reason`, `built_at`) with `batches`, the batches the
        shortcut runs, and `branch`, the tip of its branch.
    @invariant The batches form one tree and the branch is one of its tips (asserted).
    """
    tip = run_tree.shortcut_branch(batches, branch)
    path = run_tree.root_path(batches, tip)
    replayed = run_tree.replayed_batches(path, run_tree.shortcut_count(batches, tip))
    run = model.load_run(run_name)
    verdict = run_tree.shortcut_check(model.run_dir(run_name), replayed[0], path[:path.index(replayed[0])],
                                      model.compiled_dir(run))
    return dict(verdict, batches=replayed, branch=tip)


def check_run(run, name):
    """@brief Compile the page's run in memory, writing nothing, and name the out-of-date files of its config folder.

    @details
    The page shows what every rule compiles to while it is edited; files
    change only when the user saves.  The interfaces and definitions come
    from the run's MPL folder as saved (the MPL editor saves them).  A run
    that does not compile answers with the compiler's reason (HTTP 400).  The
    answer also carries this computer's RAM and free disk, which the page
    shows beside the run's memory limits, and the limits the computer cannot
    hold, which the page lists under Problems and which keep its Run from
    starting; Save stays possible.

    When the page's run is the saved run, the answer also names the files of
    its config folder that are not what it compiles to now
    (`compiler.compiled_differences`), for instance after a batch's
    conjectures file changed in the MPL editor.  The page then keeps the run
    unsaved, naming those files, until Save compiles it again.  A run with
    unsaved changes gets no list: its Save compiles everything anyway.

    @param run The run document being edited.
    @param name The run's name; its run file exists.
    @return A dict with the per-config filter reports, the config folder, `stale`: None for a run with unsaved
        changes, else the sorted names of the differing files (empty when the folder is up to date), and
        `machine`: the machine facts (`machine.machine_facts`) with their `problems` (`machine.limit_problems`).
    """
    folder = model.mpl_folder(run)
    result = mpl_check.check_saved_folder(folder)
    definitions = {d["name"]: d for d in mpl_check.library(result)}
    configs, reports, rows = compiler.compile_run(run, model.folder_interfaces(folder), definitions, result["conjectures"])
    stale = compiler.compiled_differences(run, configs, rows) if model.load_run(name) == run else None
    facts = machine.machine_facts()
    return {"reports": reports, "folder": compiled_folder_name(run), "stale": stale,
            "machine": dict(facts, problems=machine.limit_problems(run, facts))}


def save_files(run_name, run):
    """@brief Write the page's run file, as the user's Save.

    @details
    The run file keeps every state, also one that does not compile yet (an
    incubator added before its main batch); the batch configs follow with
    `compile_saved`.  The run in progress cannot change: its batches read
    their configs until it ends.

    @param run_name The run's name.
    @param run The run document.
    @return A dict with the runs present afterwards.
    """
    running = RUN_PROCESS.locks(run_name=run_name)
    assert running is None, f"run {running} is in progress and reads these configs until it ends; stop it or wait"
    model.save_run(run_name, run)
    return {"runs": model.list_runs()}


def compile_saved(run_name):
    """@brief Compile the saved run with its saved interface file and write its batch configs.

    @details
    A saved run that does not compile stays a draft: its configs keep their
    last compiled state, the answer is the compiler's reason, and neither the
    page's Run nor `main.py --run` (`check_compiled`) runs it.  A run compiles
    only when the native compiler compiles each batch's supplied conjectures
    under the batch's own config (`compiler.check_supplied_natively`), as the
    run checks them at its start.

    @param run_name The run's name.
    @return A dict with the changed config files, the per-batch filter reports and the folder.
    @invariant The configs are written only from a run that compiles.
    """
    running = RUN_PROCESS.locks(run_name=run_name)
    assert running is None, f"run {running} is in progress and reads these configs until it ends; stop it or wait"
    run = model.load_run(run_name)
    configs, reports, rows = compiler.compile_run(run, model.folder_interfaces(model.mpl_folder(run)))
    if rows:
        assert_native_compiler("Save and Run compile each batch's supplied conjectures with it", "the run was not compiled")
    compiler.check_supplied_natively(configs, rows, model.mpl_folder(run))
    changed = compiler.write_compiled(run, configs, rows)
    return {"changed": changed, "reports": reports, "folder": compiled_folder_name(run)}


def new_run_document(name, mpl_folder, source=None):
    """@brief The run file of a new run: empty, or a copy of a saved run's configs and tree.

    @details
    Every run keeps its configs and outputs in its own folder
    `files/runs/<run>/`; it compiles into `files/runs/<run>/configs`.  A copy
    takes the description, every config, with all its settings, every batch
    of the tree, with each branch's shortcut choice, and the memory limits of
    the saved run `source`; the MPL folder is the one chosen for the new run,
    so a copied config using an MPL that folder lacks leaves the new run a
    draft whose problems the run page lists.

    @param name The new run's name.
    @param mpl_folder The new run's MPL folder as the page names it: relative to the project, or absolute.
    @param source The name of the saved run to copy; None for an empty run.
    @return The run document.
    @invariant A name already taken, a folder that does not exist or a source that is not a run asserts.
    """
    assert name not in model.list_runs(), f"run {name} exists already"
    folder = model.folder_path(mpl_folder)
    assert folder.is_dir(), f"the MPL folder {folder} does not exist; choose a folder"
    run = {"description": "", "mpl_folder": model.stored_folder(folder),
           "compiled_configs": model.default_compiled_configs(name), "configs": [], "batches": []}
    if source:
        assert source in model.list_runs(), f"run {source} does not exist; choose a run to copy"
        original = model.load_run(source)
        run["description"] = original.get("description", "")
        run["configs"], run["batches"] = copy.deepcopy(original["configs"]), copy.deepcopy(original["batches"])
        for key in model.MEMORY_LIMITS:
            if key in original:
                run[key] = original[key]
    return run


def compile_and_write(run_name, run):
    """@brief Save a run (a draft when it does not compile) and write its batch configs when it compiles.

    @param run_name The run's name.
    @param run The run document.
    @return As `compile_saved`.
    """
    save_files(run_name, run)
    return compile_saved(run_name)


def delete_run(run_name):
    """@brief Delete a saved run: its folder, with its run file, its compiled configs and every output.

    @details
    A run keeps its run file, its compiled batch configs and its outputs
    (each batch's subfolder, the views of its paths and its proof books) in
    its own folder `files/runs/<run>/`; deleting the run deletes that folder.  Run
    main is the shipped configuration, which `main.py`, the tests and the
    tools read, so it is never deleted.  The run in progress reads its
    configs until it ends.  The MPL folder belongs to every run that names it
    and stays.

    @param run_name The run's name.
    @return A dict with the runs present afterwards.
    @invariant Deleting main, a run that does not exist, the run in progress,
        or a run whose configs are compiled outside its own folder asserts.
    """
    assert run_name in model.list_runs(), f"run {run_name} does not exist"
    assert run_name != "main", "run main is the shipped configuration and cannot be deleted"
    running = RUN_PROCESS.locks(run_name=run_name)
    assert running is None, f"run {running} is in progress and reads its configs until it ends; stop it or wait"
    folder = model.run_dir(run_name).resolve()
    compiled = model.compiled_dir(model.load_run(run_name)).resolve()
    assert folder in compiled.parents, (f"run {run_name} compiles into {compiled}, outside its folder {folder}; "
                                        "delete those configs by hand")
    shutil.rmtree(folder)
    return {"runs": model.list_runs()}


def choose_folder(initial):
    """@brief Ask for a folder with the operating system's folder dialog, shown by a Tk child process.

    @details
    The GUI server runs on the user's computer, so the dialog opens on the
    user's desktop.  A child process keeps Tk out of the server's threads.

    @param initial The folder the dialog opens in.
    @return The chosen folder, or "" when the user cancelled the dialog.
    @invariant Python's tkinter is installed.
    """
    code = ("import sys, tkinter, tkinter.filedialog as fd; root = tkinter.Tk(); root.withdraw(); "
            "root.attributes('-topmost', True); print(fd.askdirectory(initialdir=sys.argv[1], mustexist=False) or '')")
    done = subprocess.run([sys.executable, "-c", code, initial], capture_output=True, text=True)
    assert done.returncode == 0, f"the folder dialog needs Python's tkinter: {done.stderr.strip()[-400:]}"
    chosen = done.stdout.strip()
    return str(Path(chosen)) if chosen else ""


def choose_mpl_file(initial):
    """@brief Ask for an MPL file with the operating system's file dialog, shown by a Tk child process.

    @param initial The folder the dialog opens in.
    @return The chosen file, or "" when the user cancelled the dialog.
    @invariant Python's tkinter is installed.
    """
    code = ("import sys, tkinter, tkinter.filedialog as fd; root = tkinter.Tk(); root.withdraw(); "
            "root.attributes('-topmost', True); print(fd.askopenfilename(initialdir=sys.argv[1], "
            "filetypes=[('MPL definition', '*.mpl')]) or '')")
    done = subprocess.run([sys.executable, "-c", code, initial], capture_output=True, text=True)
    assert done.returncode == 0, f"the file dialog needs Python's tkinter: {done.stderr.strip()[-400:]}"
    chosen = done.stdout.strip()
    return str(Path(chosen)) if chosen else ""


def assert_native_compiler(use, stopped):
    """@brief Assert that GL's native compiler exists, before an editor action hands it work.

    @details
    Save and Compile have the native compiler compile every supplied
    conjecture of the folder (`compiler.native_conjecture_problems`); a
    run's Save and Run have it compile each batch's supplied conjectures
    under the batch's own config (`compiler.check_supplied_natively`); the
    hardware view's Compile to hardware and Check have it translate the MPL
    (`hardware.compile_design`).  A GL folder without it, such as a source
    checkout before its first build, stops here, before the action does
    anything, with one message that names the missing file, the action's use
    of it, how to get it and what did not happen.  The page shows the message
    as "Not saved: …", "Compile failed: …" or in the hardware view.

    @param use The action's use of the compiler, a clause after the missing file: "Save and Compile compile the
        folder's conjectures with it", "Compile to hardware translates the MPL with it".
    @param stopped What did not happen, the message's last words: "nothing was saved", "the folder was not
        compiled", "nothing was compiled to hardware", "nothing was checked".
    @return Nothing.
    @invariant Asserts when the native compiler is missing.
    @see save_folder, dispatch
    """
    import run_modes
    try:
        run_modes._find_gl_quick_exe()
    except FileNotFoundError as missing:
        raise AssertionError(f"GL's native compiler is missing ({missing}); {use}. Build it first (README, Rebuilding "
                             f"the native executable); {stopped}") from None


def folder_state(folder, native=False):
    """@brief An MPL folder as the editor opens it: every definition text, `interfaces.json`, the conjectures files and the check.

    @param folder The folder, absolute or relative to the project.
    @param native True after a Save: the check also has the native compiler compile every conjecture
        (`compiler.native_conjecture_problems`).
    @return A dict with `folder` (stored form), `path`, `mpls` (name -> text, "\n" line ends), `conjectures` (name
        -> text of each `<name>.conjectures`), `interfaces` (None when the folder has none), `check`
        (`mpl_check.check_folder`), `runs` (runs on the folder) and `out_of_date` (`runs_out_of_date`).
    """
    folder = model.folder_path(folder)
    assert folder.is_dir(), f"{folder} is not a folder"
    texts, interfaces, conjectures = mpl_check.read_folder(folder)
    check = mpl_check.check_folder(texts, interfaces, conjectures)
    if native:
        check = compiler.native_conjecture_problems(folder, interfaces, check)
    return {"folder": model.stored_folder(folder), "path": str(folder), "mpls": texts, "conjectures": conjectures,
            "interfaces": interfaces, "check": check, "runs": runs_on(folder), "out_of_date": runs_out_of_date(folder)}


def _line_end(folder, path=None):
    """@brief The line end to write: the file's own, else the one most definition files of the folder use."""
    return model.line_end_of(folder, path, "*.mpl")


def file_of(folder, key):
    """@brief The file the MPL editor means by a key: `<key>.mpl` for an MPL, the file itself for a conjectures file.

    @details
    The editor holds the definitions of a folder by their MPL names and its
    conjectures files by their file names, `<name>.conjectures`; no MPL name
    holds a dot, so the two never meet.

    @param folder The MPL folder.
    @param key An MPL name, or the name of a conjectures file with its ending.
    @return The file's path.
    @invariant A key that is neither an MPL name nor a conjectures file name asserts.
    """
    if key.endswith(mpl_check.CONJECTURES_SUFFIX):
        assert mpl_check.valid_conjectures_name(key[:-len(mpl_check.CONJECTURES_SUFFIX)]), \
            f"{key!r} is not the name of a conjectures file"
        return Path(folder) / key
    assert mpl_check.valid_name(key), f"{key!r} is not an MPL name"
    return Path(folder) / f"{key}.mpl"


def _write_mpl(path, text, line_end):
    """@brief Write a definition text with the given line end, through a temporary file.

    @details The temporary file is moved over the target by `model.replace_file_atomically`, which waits out
    another process that holds the target open for a moment (Windows refuses the move then).

    @param path The definition or conjectures file.
    @param text The text, lines ended by "\\n" only.
    @param line_end The line end to write.
    @return Nothing.
    """
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text.replace("\n", line_end), encoding="utf-8", newline="")
    model.replace_file_atomically(temporary, path)


def save_folder(path, writes, deletes, interfaces, expect, expect_interfaces):
    """@brief The MPL editor's Save: write and delete definition files and write `interfaces.json`.

    @details
    The editor sends the texts it read for every file it changes; a file
    changed on disk meanwhile (another editor, a text editor) stops the save
    before anything is written.  The files are definitions and the folder's
    conjectures files, named as the editor names them (`file_of`).  Each file keeps its line ends; a new file
    takes the line end most files of the folder use.  `interfaces.json` gets
    the slot types the saved bodies give (`mpl_check.with_computed_types`),
    also when only a body changed.  The folder of a run in progress cannot
    change.  A folder that keeps a conjectures file after the save needs the
    native compiler, which compiles its conjectures after the write: without
    it the save stops before anything is written (`assert_native_compiler`).

    @param path Absolute folder path.
    @param writes Dict key -> new text ("\n" line ends) of the files to write: an MPL name, or a conjectures file's name.
    @param deletes Keys of the files to delete.
    @param interfaces The interface document to write, or None to keep the saved one (its types computed again).
    @param expect Dict name -> the text the editor read (None: the file did not exist), for every written or
        deleted name.
    @param expect_interfaces The interface document the editor read, or None when there was none.
    @return The folder state after the save (`folder_state`), its conjectures compiled by the native compiler too.
    """
    folder = Path(path)
    assert folder.is_absolute() and folder.is_dir(), f"{path} is not a folder"
    running = RUN_PROCESS.locks(folder=folder)
    assert running is None, f"run {running} is in progress and reads this MPL folder until it ends; stop it or wait"
    on_disk = {p.stem: p for p in folder.glob("*.mpl")}
    on_disk.update({p.name: p for p in folder.glob("*" + mpl_check.CONJECTURES_SUFFIX)})
    paths = {name: file_of(folder, name) for name in list(writes) + list(deletes)}
    for name in deletes:
        assert name in on_disk, f"{paths[name].name} is not in {folder}"
    for name in list(writes) + list(deletes):
        current = on_disk[name].read_text(encoding="utf-8").replace("\r\n", "\n") if name in on_disk else None
        assert current == expect.get(name), f"{paths[name].name} changed on disk since the editor read it; open the folder again"
    interfaces_file = folder / model.INTERFACES_FILE
    current = model.load_interfaces_file(interfaces_file) if interfaces_file.is_file() else None
    assert current == expect_interfaces, f"{model.INTERFACES_FILE} changed on disk since the editor read it; open the folder again"
    conjectures_after = ({name for name in on_disk if name.endswith(mpl_check.CONJECTURES_SUFFIX)} - set(deletes)) \
        | {name for name in writes if name.endswith(mpl_check.CONJECTURES_SUFFIX)}
    if conjectures_after:
        assert_native_compiler("Save and Compile compile the folder's conjectures with it", "nothing was saved")
    line_ends = {name: _line_end(folder, on_disk.get(name)) for name in writes}
    for name in deletes:
        on_disk[name].unlink()
    for name, text in writes.items():
        _write_mpl(paths[name], text, line_ends[name])
    document = interfaces if interfaces is not None else current
    if document is not None:
        texts, _saved, _conjectures = mpl_check.read_folder(folder)
        typed = mpl_check.with_computed_types(document, mpl_check.check_folder(texts, document))
        if interfaces is not None or typed != current:
            model.save_folder_interfaces(folder, typed)
    return folder_state(folder, native=True)


def save_mpl_as(path, name, text, interface, replace):
    """@brief The MPL editor's Save MPL as: write one MPL into a folder of the user's choice.

    @details
    The folder is created when it does not exist.  Its `interfaces.json` gets
    the MPL's interface, with the slot types the bodies of the target folder
    give; a folder without one gets it now, with the atomic interfaces.  An
    MPL of the same name (capitals aside) is replaced only when the user
    confirmed it.

    @param path Absolute path of the target folder.
    @param name The MPL's name in the target folder (the text's interface line names it).
    @param text The definition text ("\n" line ends).
    @param interface The MPL's interface entry.
    @param replace True when the user confirmed replacing an existing MPL of that name.
    @return The target folder's state (`folder_state`).
    """
    folder = Path(path)
    assert folder.is_absolute(), f"choose a complete folder path, found {path!r}"
    assert mpl_check.valid_name(name), f"{name!r} is not an MPL name"
    assert interface["name"] == name, "the interface must carry the MPL's name"
    running = RUN_PROCESS.locks(folder=folder)
    assert running is None, f"run {running} is in progress and reads this MPL folder until it ends; stop it or wait"
    folder.mkdir(parents=True, exist_ok=True)
    existing = {p.stem.casefold(): p for p in folder.glob("*.mpl")}
    target = folder / f"{name}.mpl"
    line_end = _line_end(folder, existing.get(name.casefold()))
    if name.casefold() in existing:
        assert replace, f"{existing[name.casefold()].name} exists in {folder}"
        existing[name.casefold()].unlink()
    _write_mpl(target, text, line_end)
    document = model.folder_interfaces(folder)
    document["interfaces"] = [i for i in document["interfaces"] if i["name"] != name] + [interface]
    texts, _saved, _conjectures = mpl_check.read_folder(folder)
    model.save_folder_interfaces(folder, mpl_check.with_computed_types(document, mpl_check.check_folder(texts, document)))
    return folder_state(folder)


# The pages' requests run on threads of their own (ThreadingHTTPServer). On Windows a file one request reads cannot be
# replaced by another (os.replace: access denied), and a file being replaced cannot be opened (permission denied): a
# run page's check that read a run's compiled configs while Save compiled them failed on one side or the other. Every
# API request therefore holds FILES_LOCK, except the ones that read no file this server writes and must answer
# meanwhile: the run's status and log (polled while a run writes them), stopping a run, the project root, the
# library and the two text helpers the MPL editor asks while the user types, and the folder dialogs (a dialog waits
# for the user).
FILES_LOCK = threading.Lock()
UNLOCKED_REQUESTS = frozenset({("GET", "/api/status"), ("GET", "/api/log"), ("POST", "/api/stop"),
                               ("GET", "/api/project"), ("GET", "/api/library"), ("POST", "/api/notation/preview"),
                               ("POST", "/api/layout"), ("POST", "/api/browse"), ("POST", "/api/browse-file")})


class Handler(BaseHTTPRequestHandler):
    """Static files under `/`, JSON under `/api/`."""

    def log_message(self, *args):
        pass

    def handle(self):
        """@brief Answer the requests of one connection; a connection the browser closed ends here.

        @details
        A browser may open a connection before it has a request for it, and it closes its connections when
        its tab or the browser closes, also a connection whose request it has not sent yet or whose answer
        it is still receiving.  The server's next read of a request, or write of an answer, on such a connection then
        raises one of `CLIENT_CLOSED`.  That is the end of the connection, as an orderly close would be: the
        request was not received, or its answer has no reader left.  The connection's thread ends without
        an error report and the server goes on serving the other connections.  Every other exception still
        reaches the error report of `socketserver` (a traceback on the console).

        @return None.
        @invariant `CLIENT_CLOSED` comes only from the browser's connection: answering a request opens no
            connection or pipe of the server's own.
        """
        try:
            super().handle()
        except CLIENT_CLOSED:
            return   # the browser closed the connection: nothing is left to read or to answer on it

    def _send(self, code, body, content_type):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, payload):
        self._send(code, json.dumps(payload, ensure_ascii=False), "application/json; charset=utf-8")

    def _body(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

    def do_GET(self):
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path.startswith("/api/"):
            self._api("GET", url.path, query, None)
            return
        if url.path == "/theme.css":
            self._send(200, proof_theme.THEME_TOKENS_CSS, CONTENT_TYPES[".css"])
            return
        if url.path == "/readable.css":   # the proof books' formula layout, for the MPL editor's common notation
            self._send(200, proof_theme.READABLE_CAPTION_CSS, CONTENT_TYPES[".css"])
            return
        if url.path == "/gl-logo.png":
            self._send(200, (STATIC_DIR / "gl-logo-small.png").read_bytes(), CONTENT_TYPES[".png"])
            return
        folder, name = STATIC_DIR, "index.html" if url.path in ("/", "") else url.path.lstrip("/")
        if url.path.startswith("/proofs/"):
            # A run's Proof Library (/proofs/<run>/...) or a branch proof book (/proofs/<run>/<tip>/<file>),
            # read from files/runs/<run>/books/.
            parts = url.path.split("/", 3)
            run_name = parts[2] if len(parts) > 2 else ""
            if run_name not in model.list_runs():
                self._send(404, "not found", "text/plain; charset=utf-8")
                return
            folder = report.books_folder(run_name)
            name = unquote(parts[3]) if len(parts) > 3 else ""
            name = name or "index.html"
            if name.endswith("/"):
                name += "index.html"
        path = (folder / name).resolve()
        if path.is_dir() and folder.resolve() in path.parents:
            path = (path / "index.html").resolve()
        if folder.resolve() not in path.parents or not path.is_file():
            self._send(404, "not found", "text/plain; charset=utf-8")
            return
        self._send(200, path.read_bytes(), CONTENT_TYPES.get(path.suffix, "application/octet-stream"))

    def do_POST(self):
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        self._api("POST", url.path, query, self._body())

    def _api(self, method, path, query, body):
        try:
            if (method, path) in UNLOCKED_REQUESTS:
                payload = dispatch(method, path, query, body)
            else:
                with FILES_LOCK:
                    payload = dispatch(method, path, query, body)
        except AssertionError as error:
            # Invalid user input at the GUI boundary: report it to the page.
            self._json(400, {"error": str(error)})
            return
        self._json(200, payload)


def dispatch(method, path, query, body):
    """@brief Route one API request.

    @param method `GET` or `POST`.
    @param path Request path below `/api/`.
    @param query Query parameters.
    @param body Decoded JSON body of a POST.
    @return The JSON payload of the answer.
    """
    if (method, path) == ("GET", "/api/library"):
        return library_payload()
    if (method, path) == ("GET", "/api/project"):
        return {"root": str(model.PROJECT_ROOT)}
    if (method, path) == ("GET", "/api/run"):
        # The page shows a run of the previous format converted, a run without the background theorems folders
        # no run can use and without the prover settings GL retired; each stays unsaved until Save writes it.
        run, removed = model.drop_background_folders(model.load_run(query["name"]))
        run, retired = model.drop_retired_settings(run)
        stored = model.stored_run_format(query["name"])
        upgraded_from = stored if stored != model.RUN_FORMAT else None
        return ({"run": run, "upgraded_from": upgraded_from,
                 "removed_background": [{"config": config, "folder": folder} for config, folder in removed],
                 "removed_retired": [{"config": config, "setting": key, "value": value,
                                      "reason": model.RETIRED_PROVER_PARAMETERS[key]}
                                     for config, key, value in retired]}
                | folder_payload(model.mpl_folder(run)))
    if (method, path) == ("GET", "/api/mpl-folder"):
        return folder_payload(model.folder_path(query["path"]))
    if (method, path) == ("POST", "/api/check"):
        return check_run(body["run"], query["name"])
    if (method, path) == ("POST", "/api/save"):
        # A run is created only by New run or Load run from folder; a page still showing a deleted run cannot bring it back.
        assert query["name"] in model.list_runs(), (f"run {query['name']} does not exist any more; "
                                                    "New run… creates a run")
        return save_files(query["name"], body["run"])
    if (method, path) == ("POST", "/api/compile"):
        return compile_saved(query["name"])
    if (method, path) == ("GET", "/api/variant/suggest"):
        return {"folder": str(variants.folder_suggestion(query["name"]))}
    if (method, path) == ("POST", "/api/variant/save"):
        return variants.save(body["name"], body["folder"])
    if (method, path) == ("GET", "/api/variant/inspect"):
        return variants.inspect(query["folder"])
    if (method, path) == ("POST", "/api/variant/load"):
        running = RUN_PROCESS.active_run()
        assert running is None, f"run {running} is in progress and reads these files; stop it or wait"
        name = variants.load(body["folder"])
        return {"run": name, "runs": model.list_runs()}
    if (method, path) == ("POST", "/api/browse"):
        return {"folder": choose_folder(body["initial"])}
    if (method, path) == ("POST", "/api/browse-file"):
        return {"file": choose_mpl_file(body["initial"])}
    if (method, path) == ("GET", "/api/folder"):
        return folder_state(query["path"])
    if (method, path) == ("GET", "/api/folder/runs"):
        folder = model.folder_path(query["path"])
        return {"runs": runs_on(folder), "out_of_date": runs_out_of_date(folder)}
    if (method, path) == ("POST", "/api/folder/check"):
        result = mpl_check.check_folder(body["mpls"], body["interfaces"], body["conjectures"])
        # Compile of a saved folder: the native compiler compiles its conjectures too (the readings beside a
        # conjectures file, checked as the user types, do not ask for it).
        if body.get("native"):
            if body["conjectures"]:
                assert_native_compiler("Save and Compile compile the folder's conjectures with it", "the folder was not compiled")
            result = compiler.native_conjecture_problems(model.folder_path(body["path"]), body["interfaces"], result)
        return result
    if (method, path) == ("POST", "/api/notation/preview"):
        return notation.preview(body["notation"], body["slots"])
    if (method, path) == ("POST", "/api/layout"):
        return {"text": mpl_check.lay_out(body["text"], bool(body.get("conjectures")))}
    if (method, path) == ("GET", "/api/hardware/tools"):
        return hardware.tool_status()
    if (method, path) == ("POST", "/api/hardware/tools"):
        return hardware.set_suite_folder(body["suite"])
    if (method, path) == ("POST", "/api/hardware/compile"):
        assert_native_compiler("Compile to hardware translates the MPL with it", "nothing was compiled to hardware")
        return hardware.compile_view(model.folder_path(body["path"]), body["name"], body["width"])
    if (method, path) == ("POST", "/api/hardware/check"):
        assert_native_compiler("Check translates the MPL with it first", "nothing was checked")
        return hardware.check_view(model.folder_path(body["path"]), body["name"], body["run"], body["width"])
    if (method, path) == ("POST", "/api/folder/save"):
        return save_folder(body["path"], body["writes"], body["deletes"], body["interfaces"], body["expect"],
                           body["expect_interfaces"])
    if (method, path) == ("POST", "/api/folder/save-as"):
        return save_mpl_as(body["path"], body["name"], body["text"], body["interface"], bool(body.get("replace")))
    if (method, path) == ("POST", "/api/new-run"):
        name = body["name"]
        run = new_run_document(name, body["mpl_folder"], body.get("copy") or None)
        return compile_and_write(name, run) | {"runs": model.list_runs()}
    if (method, path) == ("POST", "/api/delete-run"):
        return delete_run(body["name"])
    if (method, path) == ("POST", "/api/start"):
        return RUN_PROCESS.start(body["name"], bool(body.get("shortcut")), body.get("branch") or None)
    if (method, path) == ("POST", "/api/shortcut"):
        assert body["name"] in model.list_runs(), f"run {body['name']} does not exist"
        return shortcut_status(body["name"], body["batches"], body.get("branch") or None)
    if (method, path) == ("POST", "/api/stop"):
        return RUN_PROCESS.stop()
    if (method, path) == ("GET", "/api/status"):
        return RUN_PROCESS.status(query.get("name") or None)
    if (method, path) == ("GET", "/api/log"):
        return RUN_PROCESS.log(int(query.get("from", "0")))
    raise AssertionError(f"unknown request {method} {path}")


def serve(port, open_browser):
    """@brief Serve the GUI on 127.0.0.1 until interrupted.

    @details
    The console window that runs this function serves the GUI: its title
    and first lines say so, and closing it stops the GUI.

    @param port TCP port; 0 picks a free one.
    @param open_browser True to open the default browser on the page.
    """
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    if sys.platform.startswith("win"):
        import ctypes
        ctypes.windll.kernel32.SetConsoleTitleW("Generative Logic - run configurator (close to stop)")
    print(f"GL run configurator: {url}", flush=True)
    print("This window serves the GUI. Close it (or press Ctrl+C) to stop the GUI.", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    server.server_close()
