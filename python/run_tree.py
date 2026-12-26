# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A run's folder as a tree of batch subfolders, each holding only its batch's own outputs.

A run's folder `files/runs/<run>/` holds its run file `run.json`, its
compiled configs `configs/`, one subfolder per batch `<batch>/`, the
finalization views `proof_graphs/<tip>/` and one self-contained proof book per
branch `books/<tip>/` (`RUN_ENTRIES`).  A batch's subfolder is its output root
(`GL_OUTPUT_DIR`) while its steps run; afterwards it holds only what the batch
itself wrote, and its build record `batch.json`.  Every stage (conjecturer, counterexample filter, prover,
compressor, the Python steps) stays as it is: before a batch runs, its
input is composed from the subfolders of its precursors and written into its
own subfolder (`materialize`), so every file a stage reads holds exactly what
one shared output root would hold at that moment; after the batch, the
inherited part goes again (`reduce_outputs`).  A precursor's subfolder is
never written by a later batch.

The composition rule over the precursors, in order: a theorems folder's
`theorems.txt` and `compiled_theorems.txt` start empty; a precursor that
compresses rewrites them (its file is the pool), one that does not appends
its rows (`compose_pool`).  The externals of a theorems folder, the
counterexample facts and the compiler's shared registry come from the
nearest precursor that has them (`compose_state`, `compose_facts`).  Raw
proof chapters are never composed: a batch's raw folder starts empty.  Texts
a later batch retired a compact of are read through the latest retirements
(`compilation_state.rewrite_references`), as the shared root's in-place
migration would have left them.

A run's batches form a directed tree (the run file's `batches`: each batch
names its `config` and, but for the one root, its `parent`).  The tree order
is depth first from the root, siblings in their order in the run file
(`tree_order`); a full run runs every batch once in that order.  The
precursors of a batch are the batches of its root path before it
(`precursors`, the one place that derives them); a tip (a batch without
children) ends a branch.

The finalization reads the outputs of a whole root-to-tip path as one root:
`replay` rebuilds, below `proof_graphs/<tip>/`, exactly the shared output
root the path's batches would have written, renumbering the chapters and
running the compiler's registry migration after each batch as it ran.  The
shortcut runs the last batches of one branch again in their own subfolders
(`shortcut_branch`, `shortcut_count`); it starts only when the build records
of the batches before them still match the run as it compiles now
(`shortcut_check`).

The precursors of a batch are a parameter of every function that reads or
writes a batch subfolder; only `precursors` derives them from the tree.
"""

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path, PurePosixPath

import batch_folders
import compilation_state

# The project root, against which a batch config's MPL folder and supplied conjectures are named.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RECORD = "batch.json"
RECORD_SCHEMA = 1
VIEWS = "proof_graphs"
BOOKS_DIR = "books"
LIBRARY_FILES = frozenset({"index.html", "gl-logo.png", "favicon.png"})
BOOK_TITLE_KEY = "book_title"
# The entries of a run's folder that are no batch subfolder; a batch name must differ from each, ignoring capitals.
RUN_ENTRIES = (BOOKS_DIR, "configs", VIEWS, "run.json")
# Relative locations of the two families inside one branch's proof book `files/runs/<run>/books/<tip>/`.
BOOKS = {"main": ".", "incubator": "incubator"}
# The folders of the layout in which every batch wrote into one shared folder and of the shared tree books;
# a full run removes them at its start.
OLD_LAYOUT = ("GL_binaries", "simple_facts", "theorems", "raw_proof_graph", "processed_proof_graph", "shortcut",
              "full_proof_graph", "incubator", "incubator/theorems", "incubator/raw_proof_graph",
              "incubator/processed_proof_graph")
BINARIES = "GL_binaries"
FACTS = "simple_facts"
# The compiler's shared registry and compilation state, which every batch writes after its merge.
SHARED_FILES = ("GL_binary_shared.json", "GL_compilation_state_shared.json")
# A batch's registry as the native batch exported it, kept when the batch's own migration changed it.
NATIVE_PREFIX = "native_"
# The theorem pool of a theorems folder: rewritten by a compressing batch, appended to by any other.
POOL_FILES = ("theorems.txt", "compiled_theorems.txt")
# The externals of a theorems folder: a batch reads them as the nearest precursor with the folder left them.
STATE_FILES = ("externally_provided_theorems.txt", "compressed_external_theorems.txt")
# Lists every batch appends to.  Nothing reads the vacuous list during a run; a batch's conjecturer reads the
# compressed-out list with the pool as the earlier batches' theorems (D-770), so a batch's input holds it.
APPENDED_FILES = ("vacuous_theorems.txt", "compressed_out_theorems.txt")
# The appended list a batch's input composes from its precursors' own lists (`materialize`).
COMPRESSED_OUT = "compressed_out_theorems.txt"
# What a run's start writes into every theorems folder of the shared root.
SETUP_FILES = POOL_FILES + STATE_FILES + APPENDED_FILES
# What a generating batch's conjecturer keeps in its theorems folder (`keptByTheoremsFolderCleanup`, conjecturer.cpp):
# the run's records, the appended lists among them.
KEPT_BY_CLEANUP = POOL_FILES + STATE_FILES + APPENDED_FILES
KEPT_LIST = re.compile(r"(?:conjectures|filtered_conjectures)_.+\.txt")
CHAPTER = re.compile(r"(\d+)_(.+)")
RAW_LIST = "global_theorem_list.txt"
# Beside a view's raw theorem list: which batch of the path added which of its rows (`replay`).
RAW_BATCHES = "global_theorem_batches.json"
RAW_BATCHES_SCHEMA = 1


def folder_name(value: str) -> str:
    """@brief A batch folder setting as one name: relative, with `/`, without `./` or a trailing `/`.

    @details
    A batch config names its theorems and raw proof-graph folders relative
    to its output root; two spellings of one folder (`./theorems/`,
    `theorems`) are one folder of the composition and of the view.

    @param value The setting.
    @return The folder's name.
    @invariant The setting is relative and stays inside the output root (asserted).
    """
    path = PurePosixPath(value.replace("\\", "/"))
    assert value and not path.is_absolute() and ".." not in path.parts and ":" not in value and path.parts, \
        f"a batch folder is relative to its batch's folder and stays inside it, found {value!r}"
    return path.as_posix()


def batch_dir(run_dir: Path, tag: str) -> Path:
    """@brief A batch's subfolder of its run's folder: `files/runs/<run>/<batch>/`.

    @details
    The subfolder is the batch's output root while its steps run and holds
    its own outputs and build record afterwards.

    @param run_dir The run's folder.
    @param tag The batch's name.
    @return The subfolder.
    @invariant The name is no entry of the run's folder (`RUN_ENTRIES`, asserted).
    """
    assert tag and tag.lower() not in {entry.lower() for entry in RUN_ENTRIES}, \
        f"the batch name {tag!r} is an entry of the run's folder ({', '.join(RUN_ENTRIES)})"
    return Path(run_dir) / tag


def view_dir(run_dir: Path, tip: str) -> Path:
    """@brief The finalization view of the path that ends at batch `tip`: `files/runs/<run>/proof_graphs/<tip>/`.

    @param run_dir The run's folder.
    @param tip The path's last batch.
    @return The view's folder.
    """
    return Path(run_dir) / VIEWS / tip


def first_view(run_dir: Path, batches: list) -> Path:
    """@brief The view of a run's first branch, for tools that read a run's joined outputs.

    @details
    Every path of the run's tree has its view `proof_graphs/<tip>/`, which
    joins the outputs of the path's batches as one output root (`replay`):
    the pools, lists and chapters a tool reads.  The first branch, the first
    tip in tree order, is the one whose path a full run finishes first.

    @param run_dir The run's folder.
    @param batches The run file's batches.
    @return The view's folder.
    @invariant The view exists: a full run of the run wrote it (asserted, naming the views the folder holds).
    """
    view = view_dir(run_dir, tips(batches)[0])
    held = sorted(path.name for path in (Path(run_dir) / VIEWS).glob("*") if path.is_dir())
    assert view.is_dir(), (f"{view} does not exist ({Path(run_dir) / VIEWS} holds {', '.join(held) or 'no view'}); "
                           f"a full run of the run writes it")
    return view


def books_dir(run_dir: Path) -> Path:
    """@brief The proof-books folder of a run: `files/runs/<run>/books/`.

    @details
    Holds every branch's proof book subfolder (`book_dir`) alongside the
    run's Proof Library landing page (`library_file`).

    @param run_dir The run's folder.
    @return The run's proof-books directory.
    """
    return Path(run_dir) / BOOKS_DIR


def library_file(run_dir: Path) -> Path:
    """@brief The Proof Library landing page of a run: `files/runs/<run>/books/index.html`.

    @details
    Lists every branch proof book of the run and links into each branch's main
    and optional incubator books as well as the interactive run tree.

    @param run_dir The run's folder.
    @return Path to the library's `index.html`.
    """
    return books_dir(run_dir) / "index.html"


def book_dir(run_dir: Path, tip: str, family: str = "main") -> Path:
    """@brief The folder of one branch's main or incubator proof book.

    @details
    Each branch ending at `tip` has its own main proof book at
    `files/runs/<run>/books/<tip>/` and, when its incubator batches keep
    history, its own incubator proof book at
    `files/runs/<run>/books/<tip>/incubator/`.

    @param run_dir The run's folder.
    @param tip The branch's tip batch name.
    @param family Either `"main"` or `"incubator"`.
    @return The branch's proof book folder for that family.
    @invariant `tip` is non-empty and `family` is one of `BOOKS` (asserted).
    """
    assert isinstance(tip, str) and tip and "/" not in tip and "\\" not in tip and tip not in (".", ".."), \
        f"branch tip must be a single folder name, found {tip!r}"
    assert family in BOOKS, f"unknown proof book family {family!r}; expected {', '.join(BOOKS)}"
    base = Path(run_dir) / BOOKS_DIR / tip
    return base if BOOKS[family] == "." else base / BOOKS[family]


def book_dirs(run_dir: Path, tip: str) -> dict:
    """@brief The folders of one branch's two proof books (`main` and `incubator`).

    @details
    The branch's main book is `files/runs/<run>/books/<tip>/`, and its
    incubator book is `files/runs/<run>/books/<tip>/incubator/`.

    @param run_dir The run's folder.
    @param tip The branch's tip batch name.
    @return Dict mapping `main` and `incubator` to the branch's book folders.
    @invariant `tip` is non-empty text (asserted by `book_dir`).
    """
    return {book: book_dir(run_dir, tip, book) for book in BOOKS}


def book_title(batches: list, tip: str) -> str:
    """@brief The display title of a branch's proof book: the tip's `book_title`, or `tip` when absent.

    @details
    Only a tip batch of the run tree may hold `book_title`. When present, it
    must be a non-empty string whose trimmed value names the branch's proof
    book on the run page, in the book header, and in sibling-book links.

    @param batches The run file's batches.
    @param tip A tip batch name of the run.
    @return The trimmed book title, or `tip` when unset.
    @invariant `tip` is a tip of the run and any configured title is non-empty text (asserted).
    """
    ends = tips(batches)
    assert tip in ends, f"{tip} is no tip of the run: only a branch's tip holds a book title"
    record = next(batch for batch in batches if batch["name"] == tip)
    if BOOK_TITLE_KEY not in record:
        return tip
    title = record[BOOK_TITLE_KEY]
    assert isinstance(title, str) and title.strip(), \
        f"the book title of branch {tip} must be non-empty text, found {title!r}"
    return title.strip()


def _children(batches: list) -> dict:
    """@brief Every batch's children, in the order of the run file.

    @param batches The run file's batches (`name`, optional `parent`), checked by `tree_order`.
    @return Dict batch name to the names of the batches whose parent it is.
    """
    children = {batch["name"]: [] for batch in batches}
    for batch in batches:
        if "parent" in batch:
            children[batch["parent"]].append(batch["name"])
    return children


def tree_order(batches: list) -> list:
    """@brief A run's batches in tree order, after checking that they form one tree.

    @details
    A run file's `batches` are the nodes of a directed tree: each names
    itself (`name`) and, unless it is the root, its parent (`parent`).  The
    tree order is depth first from the root, the children of a batch in
    their order in the run file: the order a full run runs the batches in,
    each once.  The checks are the run's compile rules on its tree, with the
    messages the run page shows: every batch has a name of its own, every
    parent names a batch, no batch is its own parent, exactly one batch has
    no parent, and every batch lies below that root (no cycle).

    @param batches The run file's batches, in its order.
    @return The batch names in tree order.
    @invariant The batches form one tree (asserted, naming what does not fit).
    """
    names = [batch.get("name") for batch in batches]
    for name in names:
        assert isinstance(name, str) and name, f"a batch of the run has no name: {name!r}"
    twice = sorted({name for name in names if names.count(name) > 1})
    assert not twice, f"the batch name {', '.join(twice)} is used twice; every batch has a name of its own"
    for batch in batches:
        if "parent" in batch:
            parent = batch["parent"]
            assert parent != batch["name"], f"batch {batch['name']} is its own parent"
            assert parent in names, f"batch {batch['name']}: its parent {parent!r} is no batch of the run"
    roots = [batch["name"] for batch in batches if "parent" not in batch]
    assert roots or not batches, "every batch has a parent, so the batches form a cycle: a run has exactly one root"
    assert len(roots) <= 1, (f"the batches {', '.join(roots)} have no parent: a run has exactly one root, so connect "
                             f"all but one of them to a batch")
    children, order, pending = _children(batches), [], list(roots)
    while pending:
        name = pending.pop()
        order.append(name)
        pending.extend(reversed(children[name]))
    unreached = [name for name in names if name not in order]
    assert not unreached, (f"the batches {', '.join(unreached)} form a cycle: none of them lies below the root "
                           f"{roots[0]}")
    return order


def precursors(batches: list) -> dict:
    """@brief The precursors of every batch of a run: the batches of its root path before it, in order.

    @details
    The one place that derives precursors from a run's tree; every other
    function takes a batch's precursors as a list.  For a linear run they
    are the batches before it.

    @param batches The run file's batches (`name`, optional `parent`).
    @return Dict batch name to the list of the batches from the root down to its parent.
    @invariant The batches form one tree (asserted by `tree_order`).
    """
    parents = {batch["name"]: batch.get("parent") for batch in batches}
    found = {}
    for name in tree_order(batches):
        parent = parents[name]
        found[name] = [] if parent is None else found[parent] + [parent]
    return found


def root_path(batches: list, name: str) -> list:
    """@brief The path from a run's root down to one of its batches, the batch last.

    @param batches The run file's batches.
    @param name A batch of the run.
    @return The batch's precursors followed by the batch.
    @invariant The run has the batch (asserted).
    """
    found = precursors(batches)
    assert name in found, f"the run has no batch {name}; its batches are {', '.join(found)}"
    return found[name] + [name]


def tips(batches: list) -> list:
    """@brief The tips of a run's tree, each ending one branch: the batches without children, in tree order.

    @param batches The run file's batches.
    @return The tip names in tree order; a linear run has one, its last batch.
    """
    children = _children(batches)
    return [name for name in tree_order(batches) if not children[name]]


def shortcut_count(batches: list, tip: str) -> int:
    """@brief How many last batches of a branch its shortcut runs again: the tip's `shortcut_batches`.

    @details
    The shortcut of a branch always runs its tip again and, without gaps, the
    batches before it on the root path the run page ticks; the tip's
    `shortcut_batches` counts them, 1 when absent.  Only a tip holds the key.

    @param batches The run file's batches.
    @param tip A tip of the run.
    @return The count.
    @invariant The tip is a tip, and its count a whole number from 1 to the length of its root path (asserted).
    """
    assert tip in tips(batches), f"{tip} is no tip of the run: only a branch's last batch has a shortcut choice"
    record = next(batch for batch in batches if batch["name"] == tip)
    count, length = record.get("shortcut_batches", 1), len(root_path(batches, tip))
    assert type(count) is int and 1 <= count <= length, \
        f"the shortcut of branch {tip} replays 1 to {length} last batches, found shortcut_batches = {count!r}"
    return count


def shortcut_branch(batches: list, branch) -> str:
    """@brief The branch a shortcut runs: the one named, or the only branch of a run with one.

    @details
    `main.py --shortcut --branch <tip>` names the branch; a run with one tip
    needs no name.  A run with several branches cannot guess which one a
    development iteration is about, so a shortcut that names none stops
    before anything changes.

    @param batches The run file's batches.
    @param branch The tip `--branch` names, or None.
    @return The tip of the branch the shortcut runs.
    @invariant A named branch is a tip, and a run with several tips names one (asserted, naming the tips).
    """
    ends = tips(batches)
    if branch is not None:
        assert branch in ends, f"--branch {branch}: the run's branches end at {', '.join(ends)}, not at {branch}"
        return branch
    assert len(ends) == 1, (f"the run has {len(ends)} branches, ending at {', '.join(ends)}: name the one whose "
                            f"shortcut runs (--branch <tip>, or tick its box on the run page)")
    return ends[0]


def batch_layout(config_dir: Path, tag: str) -> dict:
    """@brief Where a batch writes and how it treats the theorem pool, from its compiled config.

    @details
    The theorems and raw proof-graph folders are the config's settings, by
    default `theorems` and `raw_proof_graph`.  The pool mode mirrors the
    native batch (`run_modes::fullRun`): a batch whose prover parameters set
    none of `ban_disintegration`, `incubator_mode` and `skip_compression`
    compresses and rewrites `theorems.txt` and `compiled_theorems.txt`
    (`rewrite`); any other batch appends its rows (`append`).  A batch
    generates conjectures unless `generate_conjectures` is false.

    @param config_dir The run's compiled-config folder.
    @param tag The batch's tag.
    @return Dict `theorems_folder`, `raw_folder`, `generates`, `pool_mode`.
    @invariant The settings have their types (asserted).
    """
    config = json.loads((Path(config_dir) / f"Config{tag}.json").read_text(encoding="utf-8"))
    prover = config.get("prover_parameters", {})
    switches = [prover.get(key, False) for key in ("ban_disintegration", "incubator_mode", "skip_compression")]
    assert all(type(value) is bool for value in switches), f"{tag}: a compression switch is not true or false"
    generates = config.get("generate_conjectures", True)
    assert type(generates) is bool, f"{tag}: generate_conjectures is not true or false"
    return {"theorems_folder": folder_name(config.get("theorems_folder", "theorems")),
            "raw_folder": folder_name(config.get("raw_proof_graph_folder", "raw_proof_graph")),
            "generates": generates, "pool_mode": "append" if any(switches) else "rewrite"}


def _digest(data: bytes) -> str:
    """@brief SHA-256 of some bytes, as lowercase hex.

    @param data The bytes.
    @return The digest.
    """
    return hashlib.sha256(data).hexdigest()


def _folder_digest(folder: Path) -> str:
    """@brief One SHA-256 over every file of an MPL folder but its `*.conjectures` sources.

    @details
    The digest covers each file's path relative to the folder and its bytes,
    in path order.  The supplied-conjecture sources are left out: a batch
    reads the rows the run compiles from them (`Conjectures<Tag>.txt`), whose
    digest the record holds of its own.

    @param folder The folder.
    @return The digest.
    @invariant The folder exists (asserted).
    """
    assert Path(folder).is_dir(), f"no MPL folder {folder}"
    hasher = hashlib.sha256()
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file() and path.suffix != ".conjectures":
            hasher.update(path.relative_to(folder).as_posix().encode("utf-8") + b"\0")
            hasher.update(_digest(path.read_bytes()).encode("ascii") + b"\n")
    return hasher.hexdigest()


def input_fingerprints(config_dir: Path, tag: str) -> dict:
    """@brief The digests of what a batch was built from, as the run compiles it now.

    @details
    A batch's outputs follow from its compiled config `Config<Tag>.json`,
    its supplied conjectures (the compiled rows its config names,
    `external_conjectures_file`), the MPL folder its config names
    (`definitions_dir`, every file but the `*.conjectures` sources) and the
    run's `ConfigVisu.json`, which the incubator theorem list a main batch's
    facts come from is processed with — and from its precursors' outputs,
    which the record names separately.

    @param config_dir The run's compiled-config folder.
    @param tag The batch's tag.
    @return Dict `config`, `conjectures` (None without supplied conjectures), `definitions`, `visu`.
    @invariant The files named exist (asserted).
    """
    config_path = Path(config_dir) / f"Config{tag}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    supplied = config.get("external_conjectures_file", "")
    definitions = Path(config.get("definitions_dir", "files/definitions"))
    visu = Path(config_dir) / "ConfigVisu.json"
    assert not supplied or (PROJECT_ROOT / supplied).is_file(), f"{tag}: its supplied conjectures are missing: {supplied}"
    assert visu.is_file(), f"no ConfigVisu.json in {config_dir}"
    return {"config": _digest(config_path.read_bytes()),
            "conjectures": _digest((PROJECT_ROOT / supplied).read_bytes()) if supplied else None,
            "definitions": _folder_digest(definitions if definitions.is_absolute() else PROJECT_ROOT / definitions),
            "visu": _digest(visu.read_bytes())}


def read_record(folder: Path) -> dict:
    """@brief Read a batch subfolder's build record.

    @param folder The batch's subfolder.
    @return The record.
    @invariant The record exists and has the current schema (asserted, naming the batch).
    """
    path = Path(folder) / RECORD
    assert path.is_file(), (f"batch {Path(folder).name} has no build record {path}: it has not run, or did not finish, "
                            f"with this layout; run the full run first")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record.get("schema") == RECORD_SCHEMA, f"{path} has schema {record.get('schema')}, not {RECORD_SCHEMA}"
    return record


def record_id(record: dict) -> str:
    """@brief The identity of a build record: one SHA-256 over its content, its output digests included.

    @details
    The id covers everything but the id itself and the time the record was
    written, so two builds with the same inputs, precursors and outputs have
    one id.  A later batch's record names each precursor's id; a precursor
    built again with other outputs breaks that chain (`shortcut_check`).

    @param record The record, with or without its id.
    @return The id.
    """
    content = {key: value for key, value in record.items() if key not in ("id", "built_at")}
    return _digest(json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def output_digests(folder: Path) -> dict:
    """@brief The digest of every file in a batch's subfolder but its build record.

    @param folder The batch's subfolder.
    @return Dict relative path (with `/`) to SHA-256, in path order.
    """
    folder = Path(folder)
    return {path.relative_to(folder).as_posix(): _digest(path.read_bytes())
            for path in sorted(folder.rglob("*")) if path.is_file() and path.relative_to(folder).as_posix() != RECORD}


def read_records(run_dir: Path, precursors: list) -> dict:
    """@brief The build records of some precursors.

    @param run_dir The run's folder.
    @param precursors Batch tags.
    @return Dict tag to record.
    @invariant Each record exists (asserted by `read_record`).
    """
    return {tag: read_record(batch_dir(run_dir, tag)) for tag in precursors}


def _lines(data: bytes) -> list:
    """@brief The complete rows of a list file, each with its line end.

    @param data The file's bytes.
    @return The rows.
    @invariant The last row ends with its line end (asserted): a native writer or a Python step wrote it whole.
    """
    assert not data or data.endswith(b"\n"), "a list file ends inside a row"
    return data.splitlines(keepends=True)


def compose_pool(run_dir: Path, precursors: list, records: dict, folder: str) -> dict:
    """@brief A theorems folder's pool files as the precursors leave them.

    @details
    Start empty; for each precursor in order whose theorems folder is
    `folder`, a compressing one's file is the pool (`rewrite`), any other's
    rows follow it (`append`).  A precursor's subfolder holds the whole file
    of a compressing batch and only its own rows otherwise
    (`reduce_outputs`).

    @param run_dir The run's folder.
    @param precursors The precursors in order.
    @param records Their build records by tag.
    @param folder The theorems folder, as `folder_name` writes it.
    @return Dict file name (`POOL_FILES`) to its bytes.
    @invariant Every precursor with the folder has both files (asserted).
    """
    pools = {name: b"" for name in POOL_FILES}
    for tag in precursors:
        record = records[tag]
        if record["theorems_folder"] != folder:
            continue
        for name in POOL_FILES:
            path = batch_dir(run_dir, tag) / folder / name
            assert path.is_file(), f"batch {tag} has no {path}"
            own = path.read_bytes()
            _lines(own)
            pools[name] = own if record["pool_mode"] == "rewrite" else pools[name] + own
    return pools


def compose_state(run_dir: Path, precursors: list, records: dict, folder: str, name: str) -> bytes:
    """@brief A theorems folder's externals file as the nearest precursor with the folder leaves it.

    @details
    A batch keeps an externals file only when it changed it
    (`reduce_outputs`); a precursor with the folder but without the file left
    it as its own precursors did.  Without a precursor that wrote it, the
    file is empty, as a run's set-up writes it.

    @param run_dir The run's folder.
    @param precursors The precursors in order.
    @param records Their build records by tag.
    @param folder The theorems folder.
    @param name The file (`STATE_FILES`).
    @return The file's bytes.
    """
    for tag in reversed(precursors):
        path = batch_dir(run_dir, tag) / folder / name
        if records[tag]["theorems_folder"] == folder and path.is_file():
            return path.read_bytes()
    return b""


def compose_facts(run_dir: Path, precursors: list) -> dict:
    """@brief The counterexample facts the precursors leave: per file name, the nearest precursor's.

    @details
    A main batch whose group has incubators converts their facts into its
    own `simple_facts` before it proves; every later batch reads them from
    there.  A batch keeps its `simple_facts` folder only when it kept a
    facts file (`reduce_outputs`); a precursor without the folder leaves
    the facts as its own precursors did.

    @param run_dir The run's folder.
    @param precursors The precursors in order.
    @return Dict file name to bytes.
    @invariant Every precursor has its build record, and its `simple_facts`
               folder, where present, holds files only (asserted).
    """
    read_records(run_dir, precursors)
    facts = {}
    for tag in precursors:
        folder = batch_dir(run_dir, tag) / FACTS
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                assert path.is_file(), f"{path} is no facts file"
                facts[path.name] = path.read_bytes()
    return facts


def compressed_out_files(run_dir: Path, precursors: list, folder: str) -> list:
    """@brief The theorems the compressor removed from a theorems folder's pool, as each precursor's own list.

    @details
    A compressing batch appends the pool rows its compressor removes to
    `compressed_out_theorems.txt` of its theorems folder; its subfolder keeps
    only its own list.  A batch that removed none has no list.

    @param run_dir The run's folder.
    @param precursors The precursors in order.
    @param folder The theorems folder.
    @return The lists of the precursors whose theorems folder is `folder`, in order, those that exist.
    """
    records = read_records(run_dir, precursors)
    paths = [batch_dir(run_dir, tag) / folder / "compressed_out_theorems.txt" for tag in precursors
             if records[tag]["theorems_folder"] == folder]
    return [path for path in paths if path.is_file()]


def shared_replacements(run_dir: Path, precursors: list) -> dict:
    """@brief The compiler's retirements a batch starts with: its last precursor's shared compilation state.

    @param run_dir The run's folder.
    @param precursors The precursors in order.
    @return The retired names with their replacements; empty without precursors.
    @invariant The last precursor wrote its shared state (asserted).
    """
    if not precursors:
        return {}
    binaries = batch_dir(run_dir, precursors[-1]) / BINARIES
    assert (binaries / SHARED_FILES[1]).is_file(), f"batch {precursors[-1]} has no {binaries / SHARED_FILES[1]}"
    return compilation_state.read_state(binaries, "shared")["replacements"]


def migrated(data: bytes, replacements: dict) -> bytes:
    """@brief A list file read through the compiler's retirements, as the shared root's migration leaves it.

    @param data The file's bytes.
    @param replacements Retired names with their replacements.
    @return The bytes with every retired operator replaced; the same bytes without retirements.
    """
    if not replacements:
        return data
    return compilation_state.rewrite_references(data.decode("utf-8"), replacements).encode("utf-8")


def materialize(run_dir: Path, tag: str, precursors: list, config_dir: Path) -> dict:
    """@brief Make a batch's subfolder fresh and write the input its precursors compose into it.

    @details
    The subfolder is removed when present and created again.  Into it go:
    the batch's theorems folder with the composed pool (`compose_pool`),
    externals (`compose_state`) and compressed-out list (the own lists of
    the precursors with the folder, in order, `compressed_out_files`: the
    run-cumulative list the batch's conjecturer reads, D-770; empty without
    one), the counterexample facts (`compose_facts`) and, from the last
    precursor, the compiler's shared registry and compilation state.  Every
    list is read through the retirements the batch starts with
    (`shared_replacements`).  The raw proof-graph folder is not composed:
    the batch's chapters start at 0 in its own folder.  The returned
    description of the input is what `reduce_outputs` and `write_record`
    need.

    @param run_dir The run's folder.
    @param tag The batch's tag.
    @param precursors The batch's precursors in order.
    @param config_dir The run's compiled-config folder.
    @return Dict: the batch's layout (`batch_layout`), `rows` (row count of
            each pool file and of the compressed-out list as written) and
            `inherited` (relative path to the digest of every externals and
            facts file written).
    @invariant Every precursor has its build record (asserted).
    """
    layout = batch_layout(config_dir, tag)
    records = read_records(run_dir, precursors)
    replacements = shared_replacements(run_dir, precursors)
    root = batch_dir(run_dir, tag)
    if root.exists():
        shutil.rmtree(root)
    theorems = root / layout["theorems_folder"]
    theorems.mkdir(parents=True)
    rows, inherited = {}, {}
    for name, data in compose_pool(run_dir, precursors, records, layout["theorems_folder"]).items():
        data = migrated(data, replacements)
        (theorems / name).write_bytes(data)
        rows[name] = len(_lines(data))
    composed = b""
    for path in compressed_out_files(run_dir, precursors, layout["theorems_folder"]):
        own = path.read_bytes()
        _lines(own)
        composed += own
    data = migrated(composed, replacements)
    (theorems / COMPRESSED_OUT).write_bytes(data)
    rows[COMPRESSED_OUT] = len(_lines(data))
    for name in STATE_FILES:
        data = migrated(compose_state(run_dir, precursors, records, layout["theorems_folder"], name), replacements)
        (theorems / name).write_bytes(data)
        inherited[f"{layout['theorems_folder']}/{name}"] = _digest(data)
    facts = root / FACTS
    facts.mkdir()
    for name, data in compose_facts(run_dir, precursors).items():
        (facts / name).write_bytes(data)
        inherited[f"{FACTS}/{name}"] = _digest(data)
    binaries = root / BINARIES
    binaries.mkdir()
    if precursors:
        source = batch_dir(run_dir, precursors[-1]) / BINARIES
        for name in SHARED_FILES:
            assert (source / name).is_file(), f"batch {precursors[-1]} has no {source / name}"
            shutil.copyfile(source / name, binaries / name)
    return dict(layout, rows=rows, inherited=inherited)


def reduce_outputs(run_dir: Path, tag: str, materialized: dict) -> None:
    """@brief Leave only the batch's own outputs in its subfolder.

    @details
    A pool file of an appending batch keeps the rows after the ones
    composed into it, counted, not compared: the batch's own registry
    migration may have rewritten the composed rows.  A compressing batch's
    pool files stay whole.  The compressed-out list keeps the rows after the
    composed ones, likewise counted, and goes when the batch appended none.
    An externals or facts file the batch left as it
    was composed goes; one it changed stays.  Everything the batch wrote
    besides (its lists, chapters, registries) stays.  A folder the removals
    leave empty goes, and so does the `simple_facts` folder when it is
    empty: a batch's subfolder holds `simple_facts` only when the batch
    kept a facts file (`compose_facts`, `replay`).

    @param run_dir The run's folder.
    @param tag The batch's tag.
    @param materialized The description `materialize` returned.
    @return None.
    @invariant The pool files and the compressed-out list hold at least the
               composed rows, no composed file is gone, and the
               `simple_facts` folder `materialize` made is there (asserted).
    """
    root = batch_dir(run_dir, tag)
    theorems = root / materialized["theorems_folder"]
    if materialized["pool_mode"] == "append":
        for name in POOL_FILES:
            path = theorems / name
            assert path.is_file(), f"{tag} removed its pool file {path}"
            lines = _lines(path.read_bytes())
            count = materialized["rows"][name]
            assert len(lines) >= count, f"{tag} appends to {path}, which holds {len(lines)} of its {count} composed rows"
            path.write_bytes(b"".join(lines[count:]))
    # The compressed-out list keeps the rows the batch appended; a batch that appended none has no list.
    path = theorems / COMPRESSED_OUT
    assert path.is_file(), f"{tag} removed its compressed-out list {path}"
    lines = _lines(path.read_bytes())
    count = materialized["rows"][COMPRESSED_OUT]
    assert len(lines) >= count, f"{tag} appends to {path}, which holds {len(lines)} of its {count} composed rows"
    if len(lines) > count:
        path.write_bytes(b"".join(lines[count:]))
    else:
        path.unlink()
    removed = []
    for relative, digest in materialized["inherited"].items():
        path = root / relative
        assert path.is_file(), f"{tag} removed the composed file {path}"
        if _digest(path.read_bytes()) == digest:
            path.unlink()
            removed.append(path)
    facts = root / FACTS
    assert facts.is_dir(), f"{tag} removed its facts folder {facts}"
    # Deepest first, so a folder that only held an emptied folder is seen empty too.
    for folder in sorted({facts} | {path.parent for path in removed}, key=lambda folder: len(folder.parts),
                         reverse=True):
        if not any(folder.iterdir()):
            folder.rmdir()


def write_record(run_dir: Path, tag: str, precursors: list, materialized: dict, config_dir: Path) -> dict:
    """@brief Write a batch's build record, last, after the batch succeeded.

    @details
    The record names the batch, the digests of what it was built from
    (`input_fingerprints`), its layout and pool mode, its precursors with
    their record ids, the digest of every output file and its own id
    (`record_id`), and the time it was written.  A batch subfolder without a
    record belongs to a batch that did not finish.

    @param run_dir The run's folder.
    @param tag The batch's tag.
    @param precursors The batch's precursors in order.
    @param materialized The description `materialize` returned.
    @param config_dir The run's compiled-config folder.
    @return The record.
    @invariant Every precursor has its record (asserted).
    """
    root = batch_dir(run_dir, tag)
    records = read_records(run_dir, precursors)
    record = {"schema": RECORD_SCHEMA, "batch": tag, "inputs": input_fingerprints(config_dir, tag),
              "theorems_folder": materialized["theorems_folder"], "raw_folder": materialized["raw_folder"],
              "generates": materialized["generates"], "pool_mode": materialized["pool_mode"],
              "precursors": [{"batch": p, "id": records[p]["id"]} for p in precursors],
              "outputs": output_digests(root)}
    record["id"] = record_id(record)
    record["built_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (root / RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def keep_native_registry(binaries: Path, tag: str, exported: bytes) -> bool:
    """@brief Keep a batch's registry as the native batch exported it when the batch's migration changed it.

    @details
    The compiler's migration of a batch that retires a compact rewrites
    every registry from the batch's exported one (`migrate_batch`).  The
    view repeats that migration on the earlier batches' registries, from the
    same exported registry, so it is kept beside the migrated one as
    `native_GL_binary_<tag>.json` (a name no registry reader takes).

    @param binaries The batch's `GL_binaries` folder.
    @param tag The batch's tag.
    @param exported The registry's bytes before the migration.
    @return True when the exported registry was kept.
    """
    if (binaries / f"GL_binary_{tag}.json").read_bytes() == exported:
        return False
    (binaries / f"{NATIVE_PREFIX}GL_binary_{tag}.json").write_bytes(exported)
    return True


def _clear_for_conjecturer(folder: Path) -> None:
    """@brief Remove from a theorems folder what a generating batch's conjecturer removes.

    @details
    The conjecturer keeps the pool, the externals, the vacuous and
    compressed-out lists and the kept conjecture lists of earlier batches,
    and removes every other file and folder (`keptByTheoremsFolderCleanup`,
    conjecturer.cpp).

    @param folder The view's theorems folder.
    @return None.
    """
    for entry in sorted(folder.iterdir()):
        if entry.name in KEPT_BY_CLEANUP or (entry.is_file() and KEPT_LIST.fullmatch(entry.name)):
            continue
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def _append(path: Path, data: bytes) -> None:
    """@brief Append bytes to a file, creating it.

    @param path The file.
    @param data The bytes.
    @return None.
    """
    with open(path, "ab") as output:
        output.write(data)


def _replay_theorems(source: Path, target: Path, record: dict) -> None:
    """@brief Apply one batch's theorems-folder outputs to the view's folder, as the batch changed the shared one.

    @details
    A generating batch's conjecturer first clears the folder
    (`_clear_for_conjecturer`).  Then a compressing batch's pool files
    replace the view's, an appending batch's rows follow them; the vacuous
    and compressed-out rows follow the view's; every other file the batch
    keeps (its lists, its changed externals, its compiled externals) replaces
    the view's.

    @param source The batch's own theorems folder.
    @param target The view's folder.
    @param record The batch's build record.
    @return None.
    """
    if record["generates"]:
        _clear_for_conjecturer(target)
    for path in sorted(source.iterdir()):
        assert path.is_file(), f"{path}: a theorems folder holds files only"
        data = path.read_bytes()
        if path.name in POOL_FILES and record["pool_mode"] == "append" or path.name in APPENDED_FILES:
            _append(target / path.name, data)
        else:
            (target / path.name).write_bytes(data)


def _replay_raw_with_next(source: Path, target: Path, start: int | None = None) -> tuple[int, int]:
    """@brief Apply one batch's chapters and theorem-list rows, returning row count and next chapter number.

    @details
    Accepts a pre-tracked `start` chapter index to avoid rescanning `target`
    on every precursor batch during `replay` and `replay_incubator`.
    When `start` is `None`, scans `target` once via `os.scandir`.
    @param source The batch's own raw folder.
    @param target The view's raw folder.
    @param start Next chapter number in `target`, or `None` to scan `target`.
    @return `(rows, next_start)` where `rows` is the batch's added row count.
    @invariant Every chapter file is valid and destinations do not already exist (asserted).
    """
    if start is None:
        max_existing = -1
        for entry in os.scandir(target):
            match = CHAPTER.fullmatch(entry.name)
            if match:
                number = int(match.group(1))
                if number > max_existing:
                    max_existing = number
        start = max_existing + 1
    next_start = start
    rows = 0
    for entry in sorted(os.scandir(source), key=lambda item: item.name):
        if entry.name == RAW_LIST:
            data = Path(entry.path).read_bytes()
            rows = len(_lines(data))
            _append(target / RAW_LIST, data)
            continue
        match = CHAPTER.fullmatch(entry.name)
        assert match and entry.is_file(), f"{Path(entry.path)} is no chapter of a raw proof-graph folder"
        chapter_number = start + int(match.group(1))
        if chapter_number >= next_start:
            next_start = chapter_number + 1
        renamed = target / f"{chapter_number}_{match.group(2)}"
        assert not renamed.exists(), f"{renamed} exists already"
        shutil.copyfile(entry.path, renamed)
    return rows, next_start


def _replay_raw(source: Path, target: Path) -> int:
    """@brief Apply one batch's chapters and theorem-list rows to the view's raw folder.

    @details
    The native writer numbers a batch's chapters from the largest number in
    its folder plus one; the batch's own folder started empty, so its
    chapter `<n>_<part>` takes that number plus `n` in the view, and its
    theorem-list rows follow the view's.

    @param source The batch's own raw folder.
    @param target The view's raw folder.
    @return How many theorem-list rows the batch added, every line of its list.
    @invariant The batch's folder holds its theorem list and numbered chapters only, and its list ends with a
               complete row (asserted).
    """
    return _replay_raw_with_next(source, target)[0]


def write_raw_batches(folder: Path, entries: list) -> Path:
    """@brief Write which batch of a path added which rows of a raw folder's theorem list.

    @details
    The view of a path joins the theorem lists of the path's batches in path
    order (`replay`), so the list's rows come in runs, one per batch whose
    raw folder it is.  `global_theorem_batches.json` beside the list names
    each run: the batch, its build record's id, its position in the path and
    its row count (every line of the batch's list).  Processing carries the
    batch of every row into the processed graph's sections
    (`process_proof_graphs.write_batch_sections`), and the books read them.

    @param folder The view's raw proof-graph folder.
    @param entries The runs in path order: dicts `batch`, `id`, `position`, `rows`.
    @return The written file.
    @invariant The runs' rows add up to the list's lines, and their positions increase (asserted).
    """
    listed = Path(folder) / RAW_LIST
    lines = len(_lines(listed.read_bytes())) if listed.is_file() else 0
    assert sum(entry["rows"] for entry in entries) == lines, \
        f"{folder}: the batches added {sum(entry['rows'] for entry in entries)} rows, its list holds {lines}"
    positions = [entry["position"] for entry in entries]
    assert positions == sorted(set(positions)), f"{folder}: the batches are not in path order: {positions}"
    path = Path(folder) / RAW_BATCHES
    path.write_text(json.dumps({"schema": RAW_BATCHES_SCHEMA, "batches": entries}, indent=1) + "\n",
                    encoding="utf-8")
    return path


def read_raw_batches(folder: Path):
    """@brief Read which batch added which rows of a raw folder's theorem list, when a view wrote it.

    @details
    Only a view's raw folder has `global_theorem_batches.json`
    (`write_raw_batches`); a batch's own raw folder, and a graph processed
    outside a run, have none.

    @param folder A raw proof-graph folder.
    @return The runs in path order (`batch`, `id`, `position`, `rows`), or None when the folder has no such file.
    @invariant A present file has the current schema (asserted).
    """
    path = Path(folder) / RAW_BATCHES
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document.get("schema") == RAW_BATCHES_SCHEMA, \
        f"{path} has schema {document.get('schema')}, not {RAW_BATCHES_SCHEMA}"
    return document["batches"]


def replay(run_dir: Path, path: list, view: Path) -> Path:
    """@brief Rebuild, below `view`, the shared output root the batches of a path would have written.

    @details
    The view is made fresh.  First the folders a run's set-up wrote: every
    batch's theorems folder with its empty lists (`SETUP_FILES`), every raw
    folder, `simple_facts` and `GL_binaries`.  Then, batch by batch in path
    order, the batch's own outputs are applied: its theorems folder
    (`_replay_theorems`), its chapters (`_replay_raw`), its facts (none
    when it kept no facts folder), and its registry and compilation state; then the compiler's migration runs on
    the view as it ran after the batch (`compilation_state.migrate_batch`,
    from the registry the batch exported), and the batch's shared registry
    and state replace the view's.  The incubator theorem list a main batch's
    facts came from is not applied: the finalization processes the graphs
    again.  Beside every raw folder's theorem list goes the record of which
    batch added which rows, with the ids of the build records the view was
    made from (`write_raw_batches`); the processed graphs carry them on
    (`process_proof_graphs.write_batch_sections`), so the books can tell
    whether a view's graphs belong to the current records.

    @param run_dir The run's folder.
    @param path The path's batches in order, its tip last.
    @param view The view's folder.
    @return The view's folder.
    @invariant Every batch of the path has its build record, and the
               migration gives each batch's registry exactly as its
               subfolder holds it (asserted).
    """
    view = Path(view)
    if view.exists():
        shutil.rmtree(view)
    records = read_records(run_dir, path)
    theorems = list(dict.fromkeys(records[tag]["theorems_folder"] for tag in path))
    raw = list(dict.fromkeys(records[tag]["raw_folder"] for tag in path))
    for folder in theorems:
        (view / folder).mkdir(parents=True, exist_ok=True)
        for name in SETUP_FILES:
            (view / folder / name).write_bytes(b"")
    for folder in raw:
        (view / folder).mkdir(parents=True, exist_ok=True)
    binaries = view / BINARIES
    for folder in (view / FACTS, binaries):
        folder.mkdir(parents=True, exist_ok=True)
    folders = [view / folder for folder in dict.fromkeys(theorems + raw)]
    added = {folder: [] for folder in raw}
    next_chapters = dict.fromkeys(raw, 0)
    for position, tag in enumerate(path):
        record, source = records[tag], batch_dir(run_dir, tag)
        _replay_theorems(source / record["theorems_folder"], view / record["theorems_folder"], record)
        rows = 0
        if (source / record["raw_folder"]).is_dir():
            rows, next_chapters[record["raw_folder"]] = _replay_raw_with_next(
                source / record["raw_folder"], view / record["raw_folder"], next_chapters[record["raw_folder"]])
        added[record["raw_folder"]].append({"batch": tag, "id": record["id"], "position": position, "rows": rows})
        if (source / FACTS).is_dir():   # a batch that kept no facts file has no facts folder (`reduce_outputs`)
            for fact in sorted((source / FACTS).iterdir()):
                shutil.copyfile(fact, view / FACTS / fact.name)
        own = source / BINARIES
        registry = f"GL_binary_{tag}.json"
        exported = own / f"{NATIVE_PREFIX}{registry}"
        shutil.copyfile(exported if exported.is_file() else own / registry, binaries / registry)
        shutil.copyfile(own / f"GL_compilation_state_{tag}.json", binaries / f"GL_compilation_state_{tag}.json")
        compilation_state.migrate_batch(view, tag, folders=folders)
        assert (binaries / registry).read_bytes() == (own / registry).read_bytes(), \
            f"the view's migration gives {tag}'s registry otherwise than {tag}'s own migration"
        for name in SHARED_FILES:
            shutil.copyfile(own / name, binaries / name)
    for folder, entries in added.items():
        write_raw_batches(view / folder, entries)
    return view


def replay_incubator(run_dir: Path, precursors: list, view: Path) -> Path:
    """@brief Materialize only the incubator theorems and raw proof-graph folders for a prefix.

    @details Builds the exact `incubator/theorems` and `incubator/raw_proof_graph`
    directories produced by `replay(run_dir, precursors, view)` without copying
    main theorems, main chapters, simple facts, or `GL_binary_*.json` registries.
    Any operator retirements across `precursors` still rewrite incubator `.txt`
    files using each batch's recorded compilation state.
    @param run_dir The run's folder.
    @param precursors Ordered precursor batch tags.
    @param view Target view folder to create fresh.
    @return The created view folder path.
    @invariant `view/incubator/theorems` and `view/incubator/raw_proof_graph` are
               byte-identical to `replay(run_dir, precursors, view)`.
    """
    view = Path(view)
    if view.exists():
        shutil.rmtree(view)
    records = read_records(run_dir, precursors)
    inc_theorems = view / batch_folders.INCUBATOR_THEOREMS
    inc_raw = view / batch_folders.INCUBATOR_RAW
    inc_theorems.mkdir(parents=True, exist_ok=True)
    for name in SETUP_FILES:
        (inc_theorems / name).write_bytes(b"")
    inc_raw.mkdir(parents=True, exist_ok=True)
    added = []
    next_chapter = 0
    prior_replacements: dict = {}
    for position, tag in enumerate(precursors):
        record, source = records[tag], batch_dir(run_dir, tag)
        if record["theorems_folder"] == batch_folders.INCUBATOR_THEOREMS:
            _replay_theorems(source / record["theorems_folder"], inc_theorems, record)
        if record["raw_folder"] == batch_folders.INCUBATOR_RAW:
            rows = 0
            if (source / record["raw_folder"]).is_dir():
                rows, next_chapter = _replay_raw_with_next(
                    source / record["raw_folder"], inc_raw, next_chapter)
            added.append({"batch": tag, "id": record["id"], "position": position, "rows": rows})
        own_binaries = source / BINARIES
        assert (own_binaries / f"GL_compilation_state_{tag}.json").is_file(), f"native compiler omitted state: {tag}"
        state = compilation_state.read_state(own_binaries, tag)
        replacements = state["replacements"]
        assert prior_replacements.keys() <= replacements.keys()
        if any(prior_replacements.get(name) != rec for name, rec in replacements.items()):
            markers_bytes = tuple(f"({name}[".encode("utf-8") for name in replacements)
            for folder in (inc_theorems, inc_raw):
                for path in sorted(folder.rglob("*.txt")):
                    raw = path.read_bytes()
                    if not any(marker in raw for marker in markers_bytes):
                        continue
                    original = raw.decode("utf-8")
                    updated = compilation_state.rewrite_references(original, replacements)
                    if updated != original:
                        path.write_bytes(updated.encode("utf-8"))
        prior_replacements = compilation_state.read_state(own_binaries, "shared")["replacements"]
    write_raw_batches(inc_raw, added)
    return view


def stale_reason(run_dir: Path, path: list) -> str:
    """@brief Why a root path's batches are not one consistent build, or the empty text when they are.

    @details
    A branch's batches form one build when every batch of its root path has
    its build record and was built after exactly the batches before it on
    the path, as their current records are: each precursor entry of its
    record names the precursor's current record id.  Record ids are
    deterministic and leave out the time, so a precursor run again with the
    same outputs keeps the branches below it current.  The first difference
    is the reason, written for a reader of the books' tree picture.

    @param run_dir The run's folder.
    @param path The branch's root path, its tip last (`root_path`).
    @return The empty text when the path is one build, else why not.
    @invariant A present record has the current schema (asserted by `read_record`).
    """
    records = {}
    for index, tag in enumerate(path):
        folder = batch_dir(run_dir, tag)
        if not (folder / RECORD).is_file():
            return f"{tag} has not run, or did not finish"
        record = read_record(folder)
        before = [entry["batch"] for entry in record["precursors"]]
        if before != path[:index]:
            return f"{tag} was built after other batches ({', '.join(before) or 'none'})"
        for entry in record["precursors"]:
            if records[entry["batch"]]["id"] != entry["id"]:
                return f"{tag} was built on an earlier {entry['batch']}"
        records[tag] = record
    return ""


def remove_leftovers(run_dir: Path, batches: list, tips: list) -> list:
    """@brief Remove what a run's folder holds besides its run file, configs, books and the batches it has.

    @details
    The folders of the shared layout (`OLD_LAYOUT`) go, unless one is a
    batch's subfolder of this layout (it holds a build record); so do the
    subfolders of batches the run no longer has (subfolders with a build
    record) and the views of paths whose tip the run no longer has.

    @param run_dir The run's folder.
    @param batches The run's batch names.
    @param tips The run's tips (`tips`; for a linear run, its last batch).
    @return The removed folders, relative to the run's folder.
    """
    run_dir = Path(run_dir)
    removed = []
    for relative in OLD_LAYOUT:
        folder = run_dir / relative
        if folder.is_dir() and not (folder / RECORD).is_file():
            shutil.rmtree(folder)
            removed.append(relative)
    if run_dir.is_dir():
        for folder in sorted(run_dir.iterdir()):
            if folder.is_dir() and (folder / RECORD).is_file() and folder.name not in batches:
                shutil.rmtree(folder)
                removed.append(folder.name)
    views = run_dir / VIEWS
    if views.is_dir():
        for folder in sorted(views.iterdir()):
            if folder.name not in tips:
                shutil.rmtree(folder)
                removed.append(f"{VIEWS}/{folder.name}")
    books = books_dir(run_dir)
    if books.is_dir():
        for entry in sorted(books.iterdir()):
            if entry.is_dir():
                if entry.name not in tips:
                    shutil.rmtree(entry)
                    removed.append(f"{BOOKS_DIR}/{entry.name}")
            elif entry.name not in LIBRARY_FILES:
                entry.unlink()
                removed.append(f"{BOOKS_DIR}/{entry.name}")
    return removed


def replayed_batches(path: list, count: int) -> list:
    """@brief The batches of a branch its shortcut runs again: the last `count` of its root path.

    @details
    The shortcut always runs the branch's tip and, without gaps, as many
    batches before it as the tip's `shortcut_batches` chooses
    (`shortcut_count`).

    @param path The branch's root path, its tip last (`root_path`).
    @param count How many last batches the shortcut runs.
    @return The last `count` batches of the path, in path order.
    @invariant 1 <= count <= len(path) (asserted).
    """
    assert type(count) is int and 1 <= count <= len(path), \
        f"the shortcut runs 1 to {len(path)} last batches of the branch, found {count!r}"
    return list(path[-count:])


def replay_for_shortcut(path: list, count: int, named) -> list:
    """@brief The batches the shortcut runs, checked against the batch the command names.

    @details
    `main.py --shortcut <batch>` names the batch a development iteration is
    about (FTA2 or ENT1 in run main); the branch must hold it and the
    shortcut must run it, so a typo, or a batch the tip's shortcut choice
    leaves out, stops the shortcut before anything changes.  A command that
    names no batch runs the tip's choice without this check.

    @param path The branch's root path, its tip last.
    @param count How many last batches the shortcut runs (the tip's `shortcut_batches`).
    @param named The batch named after `--shortcut`, or None when the command names none.
    @return The batches the shortcut runs, in path order.
    @invariant A named batch is a batch of the branch that the shortcut runs (asserted).
    @see replayed_batches
    """
    replayed = replayed_batches(path, count)
    if named is not None:
        assert named in path, \
            f"--shortcut {named}: the branch has no batch {named}; its batches are {list(path)}"
        assert named in replayed, f"--shortcut {named}: the shortcut runs {replayed}, not {named}"
    return replayed


def shortcut_check(run_dir: Path, first: str, precursors: list, config_dir: Path) -> dict:
    """@brief Whether the shortcut can start at batch `first`, from its precursors' subfolders, and why not.

    @details
    The shortcut runs `first` and the batches after it again; it reads its
    input from the subfolders of `first`'s precursors.  Those must be what
    the run builds now: each precursor has its build record, built from the
    config, supplied conjectures, MPL folder and `ConfigVisu.json` the run
    compiles to now (`input_fingerprints`), after exactly the batches that
    precede it now, whose records still carry the ids it was built from.
    The first difference is the reason; each asks for a full run first.  The
    supplied conjectures and configs of `first` and the batches after it may
    differ: the shortcut runs them again.

    @param run_dir The run's folder.
    @param first The shortcut's first batch.
    @param precursors `first`'s precursors in order.
    @param config_dir The run's compiled-config folder.
    @return Dict `possible` (bool), `reason` (empty when possible) and
            `built_at`: when the last precursor's record was written, or
            None without precursors or when the shortcut cannot run.
    """
    refuse = lambda reason: {"possible": False, "built_at": None,
                             "reason": f"{reason}; run the full run first"}
    names = {"config": "its config", "conjectures": "its supplied conjectures", "definitions": "its MPL folder",
             "visu": "the run's ConfigVisu.json"}
    records = {}
    for index, tag in enumerate(precursors):
        folder = batch_dir(run_dir, tag)
        if not (folder / RECORD).is_file():
            return refuse(f"{tag}, which runs before {first}, has no build record: it has not run with this layout, "
                          f"or did not finish")
        record = read_record(folder)
        current = input_fingerprints(config_dir, tag)
        changed = [names[key] for key in names if record["inputs"].get(key) != current[key]]
        if changed:
            return refuse(f"{' and '.join(changed)} changed since batch {tag} was run")
        before = [entry["batch"] for entry in record["precursors"]]
        if before != precursors[:index]:
            return refuse(f"the batches before {tag} changed since it was run (then: {', '.join(before) or 'none'})")
        for entry in record["precursors"]:
            if records[entry["batch"]]["id"] != entry["id"]:
                return refuse(f"batch {entry['batch']} was run again after batch {tag}")
        records[tag] = record
    return {"possible": True, "reason": "",
            "built_at": records[precursors[-1]]["built_at"] if precursors else None}
