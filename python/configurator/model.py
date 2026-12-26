# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Files the run configurator and the MPL editor read and write.

* MPL folders: definition files `<Name>.mpl`, whose first line is the
  definition's interface, `(Name[a,b,c]) :=`, followed by the body, and the
  folder's `interfaces.json`: per MPL its argument slots (type, combinable,
  role, uniquely definable, optionally never inducted on) and, for a relation
  with two inputs, whether it is symmetric.  The project's MPL folder is `files/definitions`; any other
  folder works the same way.  A folder where no MPL was saved yet has no
  `interfaces.json` and only the atomic interfaces.
* run folders `files/runs/<run>/`: the run file `run.json` (the run's MPL
  folder, its named configs, each holding everything a batch config says,
  in GUI terms, its batches as the nodes of a tree, each naming its config
  and its parent, with each branch's shortcut choice on its tip, and its RAM
  limit and SSD deload limit, which reach the prover through the
  environment), the compiled `Config<Batch>.json` files in the run file's
  `compiled_configs` folder,
  `files/runs/<run>/configs`, and every output of the run: one subfolder per
  batch `files/runs/<run>/<batch>/` with the batch's own theorem lists, proof
  chapters, compiler registries, counterexample facts and build record, the
  views `proof_graphs/<tip>/` and the proof books (`run_tree`).  Runs
  therefore coexist without overwriting each other's outputs.

The four atomic MPLs have no definition file; their interfaces are fixed here
and written into every interface file.
"""

import json
import os
import re
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFINITIONS_DIR = PROJECT_ROOT / "files" / "definitions"
RUNS_DIR = PROJECT_ROOT / "files" / "runs"

INTERFACES_FORMAT = "gl-interfaces-1"
INTERFACES_FILE = "interfaces.json"
RUN_FORMAT = "gl-run-5"
# The earlier run formats `load_run` converts (`upgrade_run`), oldest first.  gl-run-2 named its size limits after
# the retired existence step and could still carry the retired existence settings; gl-run-3 named the output
# folders of a batch relative to the project (`files/theorems`) and compiled run main into `files/config`; gl-run-4
# held an ordered list of batches, each with its whole configuration under its tag.
EARLIER_RUN_FORMATS = ("gl-run-2", "gl-run-3", "gl-run-4")
# The records of a config the pages edit and the compiler reads; reading a run gives a config each one it lacks.
BATCH_RECORDS = ("filters", "conjecturer", "prover")
RENAMED_USAGE_FIELDS = {"before_existence": "max_size_building", "after_existence": "max_size_finished"}
RETIRED_USAGE_FIELDS = ("existence", "existence_position", "existence_slots")
RENAMED_CONJECTURER_PARAMETERS = {
    "max_complexity_if_anchor_parameter_connected_before_existence": "max_complexity_if_anchor_parameter_connected_building",
    "max_complexity_if_anchor_parameter_connected_after_existence": "max_complexity_if_anchor_parameter_connected_finished",
}

# A config's output-folder settings, relative to the folder files/runs/<run>/<batch>/ of each of its batches
# (run_tree); the finalization's view joins the folders of a path's batches below one root.
FOLDER_SETTINGS = ("theorems_folder", "raw_proof_graph_folder", "background_theorems_folder")
# The key of a tip in the run file's batches naming how many last batches of its branch the branch's shortcut
# replays (1 when absent; `run_tree.shortcut_count`).
SHORTCUT_KEY = "shortcut_batches"
# The key of a tip in the run file's batches naming its human-configured proof-book title (the tip name when absent;
# `run_tree.book_title`).
BOOK_TITLE_KEY = "book_title"
# The folder below a run's folder that holds its compiled configs.
CONFIGS_FOLDER = "configs"
# The run-file keys of the run's two memory limits, in whole GiB: the RAM GL's memory may take and the SSD space its
# deload may take.  Each maps to its value when the key is absent (the run page removes a key set to it) and to its
# name in messages.
RAM_LIMIT_KEY = "ram_limit_gib"
SSD_LIMIT_KEY = "ssd_deload_limit_gib"
MEMORY_LIMITS = {RAM_LIMIT_KEY: (16, "RAM limit"), SSD_LIMIT_KEY: (50, "SSD deload limit")}
GIB = 1 << 30
# The largest limit the prover accepts: 2^46 bytes (`isValidMemoryLimitText`, memory_infra/ram_budget.cpp).
MAX_LIMIT_GIB = 1 << 16

_NAME = re.compile(r"^[A-Za-z0-9_]+$")

ATOMIC_INTERFACES = [
    {"name": "in", "atomic": True, "args": [
        {"name": "1", "type": "(1)", "combinable": True, "role": "input", "unique": False},
        {"name": "2", "type": "P(1)", "combinable": True, "role": "", "unique": False}]},
    {"name": "=", "atomic": True, "symmetric": True, "args": [
        {"name": "1", "type": "(1)", "combinable": True, "role": "input", "unique": False},
        {"name": "2", "type": "(1)", "combinable": True, "role": "input", "unique": False}]},
    {"name": "in2", "atomic": True, "args": [
        {"name": "1", "type": "(1)", "combinable": True, "role": "input", "unique": False},
        {"name": "2", "type": "(1)", "combinable": True, "role": "output", "unique": True},
        {"name": "3", "type": "P(x(1)(1))", "combinable": False, "role": "", "unique": False}]},
    {"name": "in3", "atomic": True, "args": [
        {"name": "1", "type": "(1)", "combinable": True, "role": "input", "unique": False},
        {"name": "2", "type": "(1)", "combinable": True, "role": "input", "unique": False},
        {"name": "3", "type": "(1)", "combinable": True, "role": "output", "unique": True},
        {"name": "4", "type": "P(x(1)(x(1)(1)))", "combinable": False, "role": "", "unique": False}]},
]
ATOMIC_NAMES = [i["name"] for i in ATOMIC_INTERFACES]
# The slot field naming the letter the proof books give a variable in that slot (an input or an output).
PREFERRED_NAME = "preferred_name"
# The optional slot field `"induction": false`: GL never inducts on a variable that occurs at this slot anywhere in a
# conjecture (D-795).  The field is written only to mark a slot; an absent field allows induction.
INDUCTION = "induction"


def without_preferred_names(entry):
    """@brief An interface entry without its slots' preferred names.

    @details
    An atomic MPL's interface is fixed except for the letters its inputs and
    output give variables in the proof books, so an atomic entry is compared
    with `ATOMIC_INTERFACES` after this.

    @param entry An interface entry (`name`, `args`, ...).
    @return A copy whose slots carry no `preferred_name`.
    """
    return dict(entry, args=[{k: v for k, v in a.items() if k != PREFERRED_NAME} for a in entry["args"]])


def atomic_entry(stored):
    """@brief The fixed interface of an atomic MPL with the preferred names a stored entry gives its slots.

    @details
    The fixed interface wins: every other setting of the stored entry is
    dropped, and a slot takes the preferred name of the stored slot of the
    same name (the atomic slots are named 1, 2, ...), so an entry changed
    outside the editor is written back fixed.

    @param stored The atomic MPL's entry as `interfaces.json` or the page holds it.
    @return The entry of `ATOMIC_INTERFACES` for its name, each slot with the stored slot's preferred name.
    @invariant The stored entry names an atomic MPL.
    """
    fixed = {i["name"]: i for i in ATOMIC_INTERFACES}
    assert stored["name"] in fixed, f"{stored['name']} is not an atomic MPL"
    held = {a["name"]: a[PREFERRED_NAME] for a in stored["args"] if PREFERRED_NAME in a}
    entry = fixed[stored["name"]]
    return dict(entry, args=[dict(a, **({PREFERRED_NAME: held[a["name"]]} if a["name"] in held else {}))
                             for a in entry["args"]])


def folder_path(stored):
    """@brief Absolute path of an MPL folder as a run file stores it.

    @param stored A path relative to the project (`files/definitions`) or an absolute path.
    @return The absolute folder path.
    """
    path = Path(stored)
    return path if path.is_absolute() else PROJECT_ROOT / path


def stored_folder(path):
    """@brief How a run file stores an MPL folder: relative to the project (with /) inside it, else absolute.

    @param path A folder path.
    @return The stored form.
    """
    path, root = Path(path).resolve(), PROJECT_ROOT.resolve()
    return path.relative_to(root).as_posix() if root in path.parents else str(path)


def mpl_folder(run):
    """@brief The absolute MPL folder of a run (the run file's `mpl_folder`)."""
    return folder_path(run["mpl_folder"])


def atomic_interfaces_document():
    """@brief The interface document of a folder where no MPL was saved yet: the atomic interfaces only."""
    return {"format": INTERFACES_FORMAT, "description": "Interfaces of the MPLs in this folder.",
            "interfaces": [dict(i, args=[dict(a) for a in i["args"]]) for i in ATOMIC_INTERFACES]}


def dumps(document):
    """@brief Serialize a GUI file the way the batch configs are written (two-space JSON)."""
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def line_end_of(folder, path=None, pattern="*"):
    """@brief The line end a text file of a folder is written with: the file's own, else the one its folder uses.

    @details
    An existing file keeps its line end: CRLF when its bytes hold one, else LF.  A checkout with CRLF line ends then
    gets CRLF files back from the GUI, git sees no line-end change, and the byte fingerprints of the folder
    (`run_tree.input_fingerprints`) stay as they were when the content did.  A new file takes the line end that
    more than half of the folder's files matching `pattern` use, and LF when the folder has none of them or no
    majority.  The MPL editor's Save chooses the line end of a definition file this way (`server._line_end`,
    pattern `*.mpl`).

    @param folder The folder of the file.
    @param path The file to write, or None for a file not named yet.
    @param pattern Which files of the folder count for a new file (a glob, not recursive).
    @return "\\r\\n" or "\\n".
    """
    if path is not None and Path(path).is_file():
        return "\r\n" if b"\r\n" in Path(path).read_bytes() else "\n"
    files = [f for f in Path(folder).glob(pattern) if f.is_file()] if Path(folder).is_dir() else []
    crlf = sum(1 for f in files if b"\r\n" in f.read_bytes())
    return "\r\n" if crlf * 2 > len(files) else "\n"


def write_text_if_changed(path, text, line_end=None):
    """@brief Write a file only when its content differs, so editors are not told to reload for nothing.

    @details
    The content is compared without its line ends, and a changed file is written with the line end it had, a new
    one with the line end of most files of its folder (`line_end_of`): the run compile, the run page's Save and the
    MPL editor's `interfaces.json` thus keep a checkout's line ends.  A caller whose file needs one fixed line end
    (a shell launcher) names it.  The new content is written to a temporary file and moved over the target by
    `replace_file_atomically`, which waits out another process that holds the target open for a moment (Windows
    refuses the move then).

    @param path Destination path; parent folders are created.
    @param text The complete new content, lines ended by "\\n" only.
    @param line_end "\\n" or "\\r\\n" to write regardless of the file and its folder; None to keep them.
    @return True when the file was written.
    @invariant The text holds no carriage return: its line ends are chosen here.
    """
    path = Path(path)
    assert "\r" not in text, f"{path.name}: the text to write holds a carriage return"
    assert line_end in (None, "\n", "\r\n"), f"{path.name}: unknown line end {line_end!r}"
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    line_end = line_end or line_end_of(path.parent, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text.replace("\n", line_end), encoding="utf-8", newline="")
    replace_file_atomically(temporary, path)
    return True


def load_interfaces_file(path):
    """@brief Load an interface document from a path and check its format.

    @param path Path of an interface file.
    @return The document, with `interfaces` as an ordered list.
    """
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    assert document.get("format") == INTERFACES_FORMAT, f"{path}: not a GL interface file"
    return document


def folder_interfaces(folder):
    """@brief The interface document of an MPL folder.

    @details
    A folder's `interfaces.json` is created when its first MPL is saved
    (`save_folder_interfaces`); until then the folder has the atomic
    interfaces only.

    @param folder Absolute folder path.
    @return The document, with `interfaces` as an ordered list.
    """
    path = Path(folder) / INTERFACES_FILE
    return load_interfaces_file(path) if path.is_file() else atomic_interfaces_document()


def save_folder_interfaces(folder, document):
    """@brief Write a folder's `interfaces.json`; the atomic interfaces are always the fixed ones.

    @details
    An atomic entry is written as its fixed interface (`ATOMIC_INTERFACES`)
    with the preferred names the document gives its slots (`atomic_entry`):
    those saved letters are preserved; the MPL editor displays atomic
    interfaces read-only.

    @param folder Absolute folder path.
    @param document The interface document.
    @return True when the file changed.
    """
    document = dict(document)
    document["format"] = INTERFACES_FORMAT
    document["interfaces"] = [atomic_entry(i) if i["name"] in ATOMIC_NAMES else i for i in document["interfaces"]]
    return write_text_if_changed(Path(folder) / INTERFACES_FILE, dumps(document))


VISU_CONFIG = "ConfigVisu.json"


def compiled_dir(run):
    """@brief Folder a run's compiled batch configs live in (the run file's `compiled_configs`).

    @details
    A run made by the run configurator compiles into its own folder,
    `files/runs/<run>/configs` (`default_compiled_configs`).

    @param run The run document, or the name of a saved run.
    @return Absolute folder path inside the project.
    @invariant The setting is a relative path inside the project.
    """
    if isinstance(run, str):
        run = load_run(run)
    relative = Path(run["compiled_configs"])
    assert not relative.is_absolute() and ".." not in relative.parts, \
        f"compiled_configs must be a folder inside the project, found {run['compiled_configs']!r}"
    return PROJECT_ROOT / relative


def default_compiled_configs(name):
    """@brief The config folder of run `name` as its run file stores it: `files/runs/<run>/configs`.

    @details
    Every run keeps its compiled configs in the folder `configs` of its own
    folder (`run_dir`), next to its run file and its outputs; the run file
    names it relative to the project (`compiled_configs`).  A new run, also
    a copy of another run, compiles there (`server.new_run_document`).

    @param name The run's name.
    @return The folder relative to the project, with `/`.
    """
    return (run_dir(name) / CONFIGS_FOLDER).relative_to(PROJECT_ROOT).as_posix()


def config_of(run, batch):
    """@brief The config record a batch of a run uses.

    @details
    A run's batches name their configs (`config`); two batches may name the
    same one.  The batch's compiled `Config<Batch>.json` is what this record
    compiles to (`compiler.compile_run`).

    @param run The run document.
    @param batch A batch record of the run (`name`, `config`).
    @return The config record of that name.
    @invariant The run has a config of that name (asserted, naming the batch).
    """
    found = [config for config in run["configs"] if config["name"] == batch["config"]]
    assert found, f"batch {batch['name']}: its config {batch['config']!r} is no config of the run"
    return found[0]


def memory_limit_gib(run, key):
    """@brief One of a run's two memory limits, in whole GiB: its RAM limit or its SSD deload limit.

    @details
    The run page sets both as plain numbers; nothing sizes them
    automatically.  The RAM limit bounds the memory GL's memory pools take
    together: what does not fit moves to the SSD (deload).  The SSD deload
    limit bounds the space the deload files take; a run whose deload would
    pass it stops.  The run file holds a limit only when it differs from its
    default (`MEMORY_LIMITS`: 16 GiB of RAM, 50 GiB of SSD); the page removes
    a key set to the default.  The limits are never compiled into the batch
    configs: `main.py` passes them to the prover in the environment
    (`memory_environment`).  Whether this computer can hold them is the
    server's check (`configurator.machine.limit_problems`); this function
    checks only the value.

    @param run The run document.
    @param key `RAM_LIMIT_KEY` or `SSD_LIMIT_KEY`.
    @return The limit in GiB (1 GiB = 2^30 bytes).
    @invariant A whole number from 1 to `MAX_LIMIT_GIB`, 65,536 GiB, the prover's largest limit (asserted);
        a key that is not a memory limit asserts.
    """
    assert key in MEMORY_LIMITS, f"{key!r} is not a memory limit of a run"
    default, name = MEMORY_LIMITS[key]
    value = run.get(key, default)
    assert type(value) is int and 1 <= value <= MAX_LIMIT_GIB, \
        f"the {name} is a whole number of GiB from 1 to {MAX_LIMIT_GIB}, found {key} = {value!r}"
    return value


def memory_status_path(descriptor):
    """@brief The memory status file of a pipeline run: `.debug/memory_status_<descriptor>.json` in the project.

    @details
    The prover of every batch of the run replaces this file about once a
    second and at the batch's end with its memory and CPU load
    (`server.read_status_file` names the fields); the GUI shows it as the
    run's System load.  `main.py` names the file after the run descriptor, as
    its other per-run files under `.debug/`, and passes it to the prover
    (`memory_environment`); the GUI starts `main.py` with a descriptor and
    so knows the file.  `main.py` always has a descriptor (by default the
    run's start time); a caller that names none, such as a test of
    `main._select_run`, gets `.debug/memory_status.json`.

    @param descriptor The run descriptor (`main.py --run-descriptor`), or None.
    @return The absolute path of the file.
    @invariant A descriptor holds letters, digits, hyphens and underscores only (asserted), as `main.py` requires.
    """
    if descriptor is None:
        return PROJECT_ROOT / ".debug" / "memory_status.json"
    assert re.fullmatch(r"[A-Za-z0-9_-]+", descriptor), \
        f"a run descriptor holds letters, digits, hyphens and underscores only, found {descriptor!r}"
    return PROJECT_ROOT / ".debug" / f"memory_status_{descriptor}.json"


def memory_run_summary_path(status_path):
    """@brief The run's memory summary beside its memory status file: `<status file stem>_run.json`.

    @details
    Each batch is a new prover process whose status file starts afresh, and
    the run page sees a batch only through the samples it happens to read.
    `main.py` folds every batch's final status into this summary
    (`fold_memory_status`), so the run's own values — whether SSD deload to
    stay within the RAM limit started, and the most deload — are right also
    for batches no page watched.

    @param status_path The run's memory status file (`memory_status_path`).
    @return The summary's path, in the same folder.
    """
    status_path = Path(status_path)
    return status_path.with_name(status_path.stem + "_run.json")


def replace_file_atomically(temporary, path, deadline_seconds=5.0):
    """@brief Move a completely written temporary file over its target in one step, waiting out a reader.

    @details
    Windows refuses to replace a file another process holds open, and Python
    opens files without delete sharing: the run page's server reads the run's
    memory summary about once a second while `main.py` replaces it after
    every batch.  A refused move (`PermissionError`) is therefore tried again
    every 10 ms; a refusal that lasts `deadline_seconds` is no reader's
    instant and stops the run (asserted), as the prover's status writer does
    (`replaceFileAtomically`).  Elsewhere the first move succeeds.

    @param temporary The written file, in the target's folder.
    @param path The target; replaced when it exists.
    @param deadline_seconds How long the move may stay refused; positive.
    @return Nothing.
    @invariant On return `path` holds the temporary file's content and the temporary file is gone.
    """
    assert deadline_seconds > 0, f"deadline_seconds = {deadline_seconds!r} is not positive"
    deadline = time.monotonic() + deadline_seconds
    while True:
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            assert time.monotonic() < deadline, \
                f"{path}: another process held it open for {deadline_seconds} s, so it could not be replaced"
            time.sleep(0.01)


def read_replaced_file(path, deadline_seconds=5.0):
    """@brief Read a whole file that another process replaces in one step, waiting out a replacement.

    @details
    The prover replaces the run's memory status file about once a second
    (`replaceFileAtomically`) and `main.py` the run's memory summary after
    every batch (`replace_file_atomically`), while the run page's server reads
    both.  On Windows the moment of a replacement refuses other opens of the
    file: the replaced file is pending deletion, and the open fails with
    `PermissionError`.  A refused open is therefore tried again every 10 ms; a
    refusal that lasts `deadline_seconds` is no replacement's instant and stops
    the read (asserted), as a lasting reader stops the writers.  Elsewhere the
    first open succeeds.

    @param path The file; it exists.
    @param deadline_seconds How long the open may stay refused; positive.
    @return The file's text, decoded as UTF-8.
    @invariant The text is read in one piece from one open of the file.
    """
    assert deadline_seconds > 0, f"deadline_seconds = {deadline_seconds!r} is not positive"
    deadline = time.monotonic() + deadline_seconds
    while True:
        try:
            return Path(path).read_text(encoding="utf-8")
        except PermissionError:
            assert time.monotonic() < deadline, \
                f"{path}: refused to readers for {deadline_seconds} s, longer than a replacement takes"
            time.sleep(0.01)


def store_memory_summary(status_path, summary):
    """@brief Write a run's memory summary (`memory_run_summary_path`), replacing it in one step.

    @details
    The run page may read it at any moment, so it is written to a temporary
    file and moved into place (`replace_file_atomically`, which waits out
    a read of the page's server).

    @param status_path The run's memory status file.
    @param summary A dict with `schema` (1), `deload_started`, `ssd_peak_bytes` and `batches`.
    @return Nothing.
    @invariant The summary holds exactly these fields with their types (asserted).
    """
    assert set(summary) == {"schema", "deload_started", "ssd_peak_bytes", "batches"} and summary["schema"] == 1 \
        and type(summary["deload_started"]) is bool and type(summary["ssd_peak_bytes"]) is int \
        and summary["ssd_peak_bytes"] >= 0 and type(summary["batches"]) is list, f"not a memory summary: {summary!r}"
    path = memory_run_summary_path(status_path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(summary) + "\n", encoding="utf-8", newline="\n")
    replace_file_atomically(temporary, path)


def reset_memory_summary(status_path):
    """@brief Start a run's memory summary: no deload yet, no batch.

    @details
    `main.py` calls it when it selects the run, before the first batch, so a
    summary left by an earlier run with the same descriptor never carries
    over.

    @param status_path The run's memory status file.
    @return Nothing.
    """
    store_memory_summary(status_path, {"schema": 1, "deload_started": False, "ssd_peak_bytes": 0, "batches": []})


def fold_memory_status(status_path, batch):
    """@brief Fold a finished batch's final memory status into the run's summary.

    @details
    Called by `run_modes.run_gl_quick` after the batch's prover has ended:
    its status file then holds the batch's final sample.  The summary's
    `deload_started` turns true when any batch moved state to the SSD to stay
    within the RAM limit, `ssd_peak_bytes` keeps the most any batch's deload
    reached, and `batches` lists the folded batches in run order.

    @param status_path The run's memory status file.
    @param batch The batch tag the prover just ran.
    @return Nothing.
    @invariant The status file holds this batch's final sample and the summary exists (`reset_memory_summary`)
        (asserted).
    """
    status = json.loads(Path(status_path).read_text(encoding="utf-8"))
    assert status["batch"] == batch and status["final"] is True, \
        f"{status_path}: the final memory status of batch {batch} is expected, found {status!r}"
    summary = json.loads(memory_run_summary_path(status_path).read_text(encoding="utf-8"))
    summary["deload_started"] = summary["deload_started"] or status["ssd_deload_started"]
    summary["ssd_peak_bytes"] = max(summary["ssd_peak_bytes"], status["ssd_peak_bytes"])
    summary["batches"].append(batch)
    store_memory_summary(status_path, summary)


def memory_environment(run, descriptor):
    """@brief The environment variables that pass a run's memory limits and its status file to the prover.

    @details
    The memory limits are run settings (`memory_limit_gib`), not batch
    settings: every native process of the run reads them from its
    environment, which `main.py` sets after selecting the run.  The batch
    configs never hold them, so a changed limit leaves the configs and the
    shortcut's fingerprints of them as they are.

    @param run The run document.
    @param descriptor The run descriptor, or None (`memory_status_path`).
    @return Dict: `GL_RAM_LIMIT_BYTES` and `GL_SSD_DELOAD_LIMIT_BYTES`, the limits as decimal byte counts, and
        `GL_MEMORY_STATUS_PATH`, the absolute path of the run's memory status file.
    """
    return {"GL_RAM_LIMIT_BYTES": str(memory_limit_gib(run, RAM_LIMIT_KEY) * GIB),
            "GL_SSD_DELOAD_LIMIT_BYTES": str(memory_limit_gib(run, SSD_LIMIT_KEY) * GIB),
            "GL_MEMORY_STATUS_PATH": str(memory_status_path(descriptor))}


def run_dir(name):
    """@brief Folder of run `name` (run file and compiled configs)."""
    assert _NAME.match(name), f"invalid run name {name!r}"
    return RUNS_DIR / name


def list_runs():
    """@brief Names of the runs present."""
    return sorted(p.parent.name for p in RUNS_DIR.glob("*/run.json"))


def stored_run_format(name):
    """@brief The format a run file was saved in.

    @details
    `load_run` converts a run of the previous format; the run configurator
    asks for the stored format to tell the user that Save writes the
    converted run in the current format.

    @param name The run's name.
    @return The `format` string of `files/runs/<name>/run.json`.
    """
    return json.loads((run_dir(name) / "run.json").read_text(encoding="utf-8")).get("format")


def upgrade_run(document):
    """@brief Convert a run document of an earlier format to the current one, one format at a time.

    @details
    Format `gl-run-2` named the two size limits of an MPL's usage after the
    retired existence step (`before_existence`, `after_existence`) and the two
    complexity limits likewise; `gl-run-3` names them after what they limit
    (`RENAMED_USAGE_FIELDS`, `RENAMED_CONJECTURER_PARAMETERS`), and the
    retired existence settings (`RETIRED_USAGE_FIELDS`) are dropped.

    Format `gl-run-3` kept the outputs of every run in the same folders below
    `files/`: a batch named its output folders relative to the project
    (`files/theorems`, `files/incubator/raw_proof_graph`), and run main
    compiled into `files/config`, every other run into `files/runs/<run>`.
    Since `gl-run-4` every run keeps its configs and outputs in its own
    folder: an output folder `files/X` becomes `X`, relative to the run's
    folder (a value outside `files/` stays, and the compile names it), and
    the shipped config folders become `files/runs/<run>/configs`.

    Format `gl-run-4` held an ordered list of batches, each with its whole
    configuration under its tag.  Since `gl-run-5` a run holds named configs
    and its batches as the nodes of a tree: each batch of the list becomes a
    config named by its tag (the same record, `name` for `tag`) and a batch
    of that name using it, whose parent is the batch before it; the run's
    shortcut choice (`shortcut_batches`) moves onto its last batch, the tip
    of its one branch.  The configs stand before the batches.

    Every other key stays as it is, and a renamed key keeps its place, so the
    converted file differs only where it must.

    @param document A run document of a format of `EARLIER_RUN_FORMATS`, naming its run (`name`).
    @return A new run document of format `RUN_FORMAT`.
    @invariant A document of another format, or a `gl-run-2` document holding a limit under both names, asserts.
    """
    assert document.get("format") in EARLIER_RUN_FORMATS, \
        f"not a run of an earlier format ({', '.join(EARLIER_RUN_FORMATS)}): {document.get('format')!r}"
    def renamed(record, names, where):
        for old, new in names.items():
            assert not (old in record and new in record), f"{where} holds both {old} and {new}"
        return {names.get(k, k): v for k, v in record.items()}

    upgraded = json.loads(json.dumps(document))
    if upgraded["format"] == "gl-run-2":
        for batch in upgraded.get("batches", []):
            batch["mpls"] = [renamed({k: v for k, v in usage.items() if k not in RETIRED_USAGE_FIELDS},
                                     RENAMED_USAGE_FIELDS, f"{batch.get('tag')}: {usage.get('name')}")
                             for usage in batch.get("mpls", [])]
            if "conjecturer" in batch:
                batch["conjecturer"] = renamed(batch["conjecturer"], RENAMED_CONJECTURER_PARAMETERS, batch.get("tag"))
        upgraded["format"] = "gl-run-3"
    if upgraded["format"] == "gl-run-3":
        name = upgraded.get("name")
        assert name, "a run file of format gl-run-3 names its run"
        if upgraded.get("compiled_configs") in ("files/config", f"files/runs/{name}"):
            upgraded["compiled_configs"] = f"files/runs/{name}/{CONFIGS_FOLDER}"
        for batch in upgraded.get("batches", []):
            for setting in FOLDER_SETTINGS:
                value = batch.get(setting)
                if isinstance(value, str) and value.replace("\\", "/").startswith("files/"):
                    batch[setting] = value.replace("\\", "/")[len("files/"):]
        upgraded["format"] = "gl-run-4"
    assert upgraded["format"] == "gl-run-4", upgraded["format"]
    listed = upgraded.get("batches", [])
    configs = [dict({"name": batch.get("tag")}, **{k: v for k, v in batch.items() if k != "tag"}) for batch in listed]
    tree = [dict({"name": batch.get("tag"), "config": batch.get("tag")},
                 **({"parent": listed[index - 1].get("tag")} if index else {}))
            for index, batch in enumerate(listed)]
    if SHORTCUT_KEY in upgraded:
        assert tree, f"a run without batches holds {SHORTCUT_KEY}"
        tree[-1][SHORTCUT_KEY] = upgraded[SHORTCUT_KEY]
    converted = {}
    for key, value in upgraded.items():
        if key == "batches":
            converted["configs"] = configs
            converted["batches"] = tree
        elif key != SHORTCUT_KEY:
            converted[key] = value
    if "batches" not in upgraded:
        converted["configs"], converted["batches"] = [], []
    converted["format"] = RUN_FORMAT
    return converted


def check_known_keys(where, record, known):
    """@brief Assert that a record of a run file holds only the keys its kind defines.

    @details
    The run configurator shows and edits the keys it knows; a key it does not
    know (a setting a later GL version retired, a misspelling) would be
    invisible in the page and silently left out of the compiled configs.  The
    compiler therefore refuses it, naming where it sits.

    @param where Where the record sits, for the message (`Peano: in`, ...).
    @param record The record (a dict).
    @param known The keys the record's kind defines.
    @return None.
    @invariant A key outside `known` asserts.
    """
    unknown = sorted(set(record) - set(known))
    assert not unknown, f"{where}: unknown setting {', '.join(unknown)}, not one this GL version knows"


def normalize_run(document):
    """@brief The run with every config holding its `filters`, `conjecturer` and `prover` records.

    @details
    A run file the page saved holds the three records (`BATCH_RECORDS`) in
    every config; one written elsewhere (a script, a test, an older tool) may
    lack some.  An absent record means to the compiler what an empty one
    means, so reading gives a config an empty record for each it lacks, after
    its own keys.  The page then never adds one while it draws a tab, which
    left the run differing from its last save without a recorded change.

    @param document A run document of the current format.
    @return A new run document (its records shared with the input); a run whose configs hold every record is equal
        to the input.
    """
    return dict(document, configs=[dict(config, **{k: {} for k in BATCH_RECORDS if k not in config})
                                   for config in document["configs"]])


def drop_background_folders(document):
    """@brief The run without the background theorems folders its configs name, and what was removed.

    @details
    No run can use a background theorems folder: the run's compile and its
    start refuse one (`batch_folders.folder_problems`), because no proof book
    reads that folder, and the run page offers no field for it. The page
    therefore shows a run file that still names one without it, tells which
    config named which folder, and keeps the run unsaved until Save writes it
    without it, as it shows a run of an earlier format converted
    (`upgrade_run`).

    @param document A run document.
    @return A pair: a new run document whose configs lack
        `background_theorems_folder` (the input stays as it was), and the
        removed settings as `(config, folder)` pairs in the order of the configs.
    """
    removed = [(config["name"], config["background_theorems_folder"]) for config in document["configs"]
               if "background_theorems_folder" in config]
    configs = [{k: v for k, v in config.items() if k != "background_theorems_folder"} for config in document["configs"]]
    return dict(document, configs=configs), removed


# Prover parameters a GL version retired, each with what took its place. A run file saved before may still hold
# one; the run page shows such a run without it, and Save writes the run without it (`drop_retired_settings`).
RETIRED_PROVER_PARAMETERS = {
    "compress_or_theorems": "or theorem compression is part of every compression, D-717",
    "numberIterationsConjectureFiltering": "the counterexample filter judges by the fact join and runs no inference "
                                           "round, D-852",
    "minNumOperatorsKeyCE": "the counterexample filter installs no rule, D-852",
    "counterExampleBoundary": "no code read it; the filter's numbers come from its fact files, "
                              "D-852",
    "sizeAllPermutationsAna": "every rule gets its join record; the join installs one premise order, "
                              "D-1034",
    "allow_multiplication": "implication multiplication was retired, D-1267",
    "max_partition_size": "implication multiplication partitioning was retired, "
                          "D-1267",
    "enable_quiesce_skip": "idle-block skipping is always on, D-1267",
    "enable_extent_deload": "single preallocated page file deload is always on, "
                            "D-1267",
}


def drop_retired_settings(document):
    """@brief The run without the prover parameters this GL version retired, and what was removed.

    @details
    A prover parameter that a later GL version retired
    (`RETIRED_PROVER_PARAMETERS`) can still sit in a run file saved before.
    The compile refuses it (`compiler.compile_batch`), and the run page has no
    field for it, so without this step such a run could neither run nor be
    saved again. The page therefore shows the run without it, tells which
    config held which setting and what took its place, and keeps the run
    unsaved until Save writes it without it, as it does for a background
    theorems folder (`drop_background_folders`).

    @param document A run document whose configs hold their three records (`normalize_run`).
    @return A pair: a new run document whose prover records lack the retired
        parameters (the input stays as it was), and the removed settings as
        `(config, parameter, value)` triples in the order of the configs, then record order.
    @invariant Every config holds its prover record; a config without one asserts.
    """
    assert all("prover" in config for config in document["configs"]), "a config without its prover record"
    removed = [(config["name"], key, value) for config in document["configs"]
               for key, value in config["prover"].items() if key in RETIRED_PROVER_PARAMETERS]
    configs = [dict(config, prover={k: v for k, v in config["prover"].items() if k not in RETIRED_PROVER_PARAMETERS})
               for config in document["configs"]]
    return dict(document, configs=configs), removed


def load_run(name):
    """@brief Load run file `files/runs/<name>/run.json` and check its format.

    @details
    A run saved in an earlier format is converted on reading
    (`upgrade_run`), and every config gets the records it lacks
    (`normalize_run`); the file itself changes when the run is saved.

    @param name The run's name.
    @return The run document in the current format, every config with its three records.
    """
    document = json.loads((run_dir(name) / "run.json").read_text(encoding="utf-8"))
    if document.get("format") in EARLIER_RUN_FORMATS:
        document = upgrade_run(dict(document, name=document.get("name", name)))
    assert document.get("format") == RUN_FORMAT, f"{name}: not a GL run file"
    assert isinstance(document.get("configs"), list) and isinstance(document.get("batches"), list), \
        f"{name}: a run file of format {RUN_FORMAT} lists its configs and its batches"
    return normalize_run(document)


def save_run(name, document):
    """@brief Write run file `files/runs/<name>/run.json`.

    @return True when the file changed.
    """
    document = dict(document)
    assert "mpl_folder" in document, f"run {name} names no MPL folder"
    document["format"] = RUN_FORMAT
    document["name"] = name
    return write_text_if_changed(run_dir(name) / "run.json", dumps(document))


def anchor_numbers(anchor_args):
    """@brief Map the anchor's argument names to the numbers a generated conjecture gives them.

    @details
    The conjecturer binds every anchor slot in slot order to the variables
    1, 2, 3, ..., so in `AnchorGauss[N,i0,s,+,*,i1,i2,id]` zero is 2, one is 6
    and two is 7.  The regex filters are written against these numbers.

    @param anchor_args Argument names of the batch's anchor, in slot order.
    @return Dict from argument name to its number.
    """
    return {arg: position for position, arg in enumerate(anchor_args, start=1)}
