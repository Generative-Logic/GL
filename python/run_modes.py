# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.


import batch_folders
import contextlib
import expression_utils
import json
import re
import sys
import shutil
import os
import tempfile
from configuration_reader import (batch_config_path, config_directory, configuration_reader,
                                  output_directory, output_folder)
from pathlib import Path
import subprocess
import process_proof_graphs
import run_tree
import tree_books
import verifier
from proof_export import live as lean_live
from proof_export.graph import lean_export_cache
from proof_layout_search import layout_search_cache
from proof_processing import finalization_chapter_cache
import compilation_state
import commutative_laws
from incubator_to_simple_facts import convert_incubator_theorems
from frame_timing import StageTimer
from hardware_roundtrip import verify_run_hardware

# wherever this file lives, assume the project root is its parent folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Cross-platform native-binary lookup. Windows builds end with `.exe`
# (MSBuild output); Linux/macOS builds (e.g. via the Makefile in
# GL_Quick_VS/GL_Quick/) drop the extension. Try the platform's
# canonical name first, then fall back to the other so a developer
# who built one and Python is invoked from the other layout still
# works.
def _find_gl_quick_exe() -> Path:
    base = PROJECT_ROOT / 'GL_Quick_VS' / 'GL_Quick'
    if sys.platform.startswith('win'):
        candidates = [base / 'gl_quick.exe', base / 'gl_quick']
    else:
        candidates = [base / 'gl_quick', base / 'gl_quick.exe']
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Native executable not found. Looked for: "
        + ", ".join(str(c) for c in candidates)
    )


def run_gl_quick(anchor_id: str = "", extra_args=None):
    exe_path = _find_gl_quick_exe()
    cmd = [str(exe_path)]
    if anchor_id:
        cmd.append(anchor_id)
    # Optional batch flags after the tag: the equivalence round's
    # --conjectures-file <list> --equivalence-round (`_equivalence_round`,
    # see run_modes.cpp::fullRun).
    if extra_args:
        cmd.extend(str(arg) for arg in extra_args)

    # Inherit parent's stdout/stderr -> prints live instead of at the end
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    # The batch's final memory status joins the run's summary, so the run page
    # knows the run-wide values also for batches no page watched.
    from configurator import model as configurator_model
    configurator_model.fold_memory_status(Path(os.environ["GL_MEMORY_STATUS_PATH"]), anchor_id)


_SPONTANEOUS_CATEGORIES = {"implication", "existence", "or", "and"}

# The lines `gl_quick.exe --check-conjectures` writes (run_modes::checkConjecturesRun).
_CHECK_READY = "[check-conjectures] ready"
_CHECK_COMPILED = re.compile(r"^\[check-conjectures\] compiled (\d+)\s*$", re.M)


def assertion_message(output: str) -> str:
    """@brief The reason a native assertion states, from the output of the process it stopped.

    @details
    A failed native assertion prints one line naming it: MSVC writes
    ``Assertion failed: <condition>, file <path>, line <n>``, the C library
    of Linux and macOS ``... Assertion `<condition>' failed``.  GL's
    assertions carry their reason as a string in the condition
    (``condition && "reason"``); that string is the reason, else the line.

    @param output The process's standard output and standard error.
    @return The reason of the first assertion line.
    @invariant The output names an assertion (asserted, with the output's end).
    """
    lines = [line for line in output.splitlines() if "Assertion" in line]
    assert lines, f"the native process stopped without an assertion: {output[-600:]}"
    quoted = re.search(r'"([^"]+)"', lines[0])
    return quoted.group(1) if quoted else lines[0].strip()


def line_before_assertion(output: str) -> str:
    """@brief The line a native process wrote directly before its first assertion line.

    @details
    The native compiler says what it stopped on in a line of its own before
    it asserts (``Uncovered contraposition family: <definition> source ...``
    before the assertion "contraposition: disintegration family cannot cover
    every binder"); the assertion's reason alone names no definition.  The
    line is the last line with text above the first assertion line.  A
    process that wrote nothing before its assertion has no such line: the
    result is then the empty text, a defined answer.

    @param output The process's standard output and standard error.
    @return The line, without surrounding blanks, or the empty text.
    @invariant The output names an assertion (asserted, with the output's end).
    """
    lines = output.splitlines()
    first = next((index for index, line in enumerate(lines) if "Assertion" in line), None)
    assert first is not None, f"the native process stopped without an assertion: {output[-600:]}"
    written = [line.strip() for line in lines[:first] if line.strip()]
    return written[-1] if written else ""


def check_supplied_rows(tag: str, rows: list, config_dir=None) -> list:
    """@brief Compile supplied conjectures with the native compiler, as batch ``tag`` compiles them.

    @details
    Runs ``gl_quick.exe --check-conjectures <tag> <rows file>``
    (``run_modes::checkConjecturesRun``): it builds the batch's prover from
    ``Config<tag>.json`` in the config folder and compiles the rows through
    ``StructuralCompiler::compileConjecture``, the call of the batch itself,
    naming each row it compiled.  A row the compiler cannot compile stops the
    process at the compiler's assertion; the row is recorded with the
    assertion's reason and the check goes on with the rows after it.  The MPL
    editor's Compile checks its folder's conjectures with it
    (``configurator.compiler.native_conjecture_problems``); every run checks
    its batches' supplied conjectures with it before the first batch proves
    (``check_supplied_batches``).

    @param tag The batch tag naming the config.
    @param rows Numbered conjectures, one complete expression each.
    @param config_dir The config folder; None for the run's own (``GL_CONFIG_DIR``, else run main's).
    @return One pair (row index, reason) per row the compiler cannot compile, in row order; empty when all compile.
    @invariant The batch's definitions compile, and every stop is an assertion (asserted).
    """
    assert rows, "check_supplied_rows: at least one row"
    environment = dict(os.environ)
    if config_dir is not None:
        environment["GL_CONFIG_DIR"] = str(config_dir)
    failures, start = [], 0
    with tempfile.TemporaryDirectory(prefix="gl_check_conjectures_") as directory:
        path = Path(directory) / "rows.txt"
        while start < len(rows):
            path.write_text("".join(row + "\n" for row in rows[start:]), encoding="utf-8")
            done = subprocess.run([str(_find_gl_quick_exe()), "--check-conjectures", tag, str(path)],
                                  cwd=PROJECT_ROOT, env=environment, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")
            output = done.stdout + "\n" + done.stderr
            assert _CHECK_READY in done.stdout, (f"{tag}: the native compiler stopped on the batch's definitions, "
                                                 f"before the conjectures: {assertion_message(output)}"
                                                 f" (its line before: {line_before_assertion(done.stderr)})")
            compiled = [int(number) for number in _CHECK_COMPILED.findall(done.stdout)]
            assert compiled == list(range(1, len(compiled) + 1)), f"{tag}: the check named its conjectures out of order"
            if done.returncode == 0:
                assert len(compiled) == len(rows) - start, \
                    f"{tag}: the check compiled {len(compiled)} of {len(rows) - start} conjectures"
                break
            failures.append((start + len(compiled), assertion_message(output)))
            start += len(compiled) + 1
    return failures


def check_supplied_batches(tags: list) -> None:
    """@brief Compile every batch's supplied conjectures with the native compiler before the first batch proves.

    @details
    A supplied conjecture the native compiler cannot compile stops its batch
    only when that batch starts, after every batch before it.  The run
    therefore checks them all at its start (``check_supplied_rows``, against
    each batch's own config) and stops at once, naming each one.  A batch
    without supplied conjectures has nothing to check.

    @param tags The batches the run proves, in run order.
    @return None.
    @invariant Every supplied conjecture compiles (asserted, naming each one that does not).
    """
    problems = []
    for tag in tags:
        config = configuration_reader(batch_config_path(tag))
        rows = _supplied_conjectures(tag, config)
        if not rows:
            continue
        for index, reason in check_supplied_rows(tag, rows):
            problems.append(f"{tag}: conjecture {index + 1} of {config.external_conjectures_file} "
                            f"({rows[index][:160]}): {reason}")
    assert not problems, ("the native compiler cannot compile these supplied conjectures (the MPL editor's Compile "
                          "shows each at its place):\n" + "\n".join(problems))


def _seed_per_batch_binary(tag: str) -> None:
    """Pre-batch: copy GL_binary_shared.json to GL_binary_<tag>.json so the C++
    prover loads cross-batch persistent compact-operator names at startup.
    The folder is the batch's own ``GL_binaries`` below its output root, where
    the run composed its last precursor's shared registry
    (``run_tree.materialize``); a batch without precursors has none yet, so
    an empty object is written and the C++ loader sees a valid (but empty)
    JSON file. Python is the sole writer of the shared file and the sole
    creator of the per-batch file; the C++ prover only reads at startup and
    overwrites this same path at end of run via ``exportCompiledExpressionsJSON``.
    """
    bin_dir = output_folder("GL_binaries")
    bin_dir.mkdir(parents=True, exist_ok=True)
    shared = bin_dir / "GL_binary_shared.json"
    target = bin_dir / f"GL_binary_{tag}.json"
    if shared.exists():
        shutil.copyfile(shared, target)
    else:
        target.write_text("{}\n", encoding="utf-8")
    compilation_state.seed_state(output_directory(), tag)


def _merge_into_shared(tag: str) -> None:
    """Post-batch: read GL_binary_<tag>.json and add any new entries with a
    spontaneous category (``implication`` / ``existence`` / ``or`` / ``and``)
    into GL_binary_shared.json. Atomic entries are excluded by the category
    check; everything else with a spontaneous category is merged.

    Applies to EVERY tag — incubator and main alike. Incubator allocations
    safely contribute to shared and every batch sees the same compiled-
    expression space, because ``ExpressionAnalyzer::repetitionExclusionMap``
    is keyed by ``(elements, category)`` — without that an incubator-allocated
    implication with elements E and a main-batch existence with the same
    elements E would collide on lookup, causing the main batch to compile its
    existence body as an implication — see [D-61] and
    [D-60].

    Why no name-prefix filter. Restricting the merge to names matching
    ``^(existence|implication|or|and)\\d+$`` so anchor entries like
    ``AnchorIncubator`` would not leak into shared would be too
    aggressive: hand-defined entities such as ``preorder`` / ``sequence`` /
    ``interval`` / ``limitSet`` / ``fXY`` / ``fold`` / ``constSeq`` etc. are
    transitive dependencies of spontaneous-allocator operators (e.g.
    ``implication20`` carries ``(preorder[u_2,u_3,u_4,1])`` in its elements),
    and Peano's MPL does not define them. With those entities filtered out
    of shared, Peano boots without ``preorder`` in ``compiledExpressions``
    and the prover asserts at ``prover.hpp::resolveCoreOrCrash`` when an
    implication walk reaches ``preorder``. Category-only is the correct
    filter; anchor entries are inert in batches whose theorems do not name
    them (Peano references ``AnchorPeano``, never ``AnchorIncubator``).

    Compilation migration runs before this merge: retired numbered entries
    and their references have already been replaced. Surviving entries are
    not overwritten, so every retained name keeps its original definition.
    The compilation-state sidecar preserves monotone issued-number counters.

    One field of a surviving entry is taken from the batch: the
    existence-implication list of an existence (I-209). When the batch's
    replacement renamed a numbered element of an existence to a public name,
    the native compile gave the existence its two compacts
    (``ExistenceRuleCompiler::compileRenamedExistenceImplications``), while
    the migration renamed the same element in the shared entry and left its
    list empty. So an existence whose shared list is empty takes the batch's
    list when the batch's entry has one; both entries then state the same
    elements (asserted). The implication entities the list names are the
    batch's, merged under the same names in this same pass (asserted
    present). The next batch reads the list verbatim; the native compile
    stops on an existence that should carry a list and does not.

    @param tag The batch whose registry ``GL_binary_<tag>.json`` is merged.
    @return None.
    @invariant An existence list taken from the batch belongs to an entry
               with the shared entry's elements, and every implication it
               names is in the shared registry afterwards (asserted).
    """
    bin_dir = output_folder("GL_binaries")
    shared = bin_dir / "GL_binary_shared.json"

    per_batch = bin_dir / f"GL_binary_{tag}.json"
    if not per_batch.exists():
        return

    try:
        batch_entries = json.loads(per_batch.read_bytes()) or {}
    except (json.JSONDecodeError, OSError) as e:
        print(f"[merge_into_shared] failed to read {per_batch}: {e}")
        return

    shared_entries = {}
    shared_valid = False
    if shared.exists():
        try:
            shared_entries = json.loads(shared.read_bytes()) or {}
            shared_valid = True
        except (json.JSONDecodeError, OSError):
            shared_entries = {}

    added = 0
    completed = []
    for name, entry in batch_entries.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("category") not in _SPONTANEOUS_CATEGORIES:
            continue
        if name in shared_entries:
            shared_entry = shared_entries[name]
            if entry["category"] == "existence" and not shared_entry["implications"] and entry["implications"]:
                assert shared_entry["elements"] == entry["elements"], (
                    f"[merge_into_shared] {tag}: the batch completed the list of {name}, "
                    f"whose shared entry states other elements")
                shared_entry["implications"] = list(entry["implications"])
                completed.append(name)
            continue
        shared_entries[name] = entry
        added += 1
    for name in completed:
        for compact in shared_entries[name]["implications"]:
            for match in compilation_state.ATOM.finditer(compact):
                assert match.group(1) in shared_entries, (
                    f"[merge_into_shared] {tag}: the list of {name} names {match.group(1)}, "
                    f"which the shared registry lacks")

    if added > 0 or completed or not shared_valid:
        bin_dir.mkdir(parents=True, exist_ok=True)
        compilation_state.write_registry_json(shared, shared_entries)
    print(f"[merge_into_shared] {tag}: +{added} new entries, {len(completed)} existence lists completed "
          f"(shared total: {len(shared_entries)})")


def generate_anchor_connection(current_tag: str, prev_tag: str, theorems_dir: Path,
                               conjectures_name: str = "conjectures.txt"):
    """@brief Connect a batch's anchor to an earlier main batch's anchor, when it extends it.

    @details
    The connection is the implication A -> B from the current batch's anchor A
    to the earlier batch's anchor B (e.g. AnchorGauss -> AnchorPeano), appended
    to a conjecture list of the current batch's theorems folder
    (``conjectures.txt``, or the equivalence round's list): proved, it lets the
    batch use the earlier batch's theorems. Every batch config names its anchor
    (``expression_utils.get_anchor_name`` asserts it). The test compares the
    normalized anchors, whose arguments are slot positions (1, 2, ...): A
    extends B when B has no more slots than A, and slot k of A is slot k of B.
    The contract has two outcomes. When A extends B, the implication, bound
    over every argument of A, binds every variable of both. When it does not,
    the batch's theory does not extend the earlier one and there is no
    connection: nothing is written, so unrelated theories can share a run,
    each building on its own theorems only.

    @param current_tag The batch the connection starts from.
    @param prev_tag An earlier main batch.
    @param theorems_dir The current batch's theorems folder.
    @param conjectures_name The list the connection is appended to.
    @return None.
    """
    # 1. Load Configurations
    config_current = configuration_reader(batch_config_path(current_tag))
    config_prev = configuration_reader(batch_config_path(prev_tag))

    # 2. Get Anchor Expressions (Normalized: e.g. (Anchor[1,2,3]))
    anchor_name_current = expression_utils.get_anchor_name(config_current)
    anchor_name_prev = expression_utils.get_anchor_name(config_prev)

    expr_A = config_current[anchor_name_current].short_mpl_normalized  # Current (e.g. Gauss)
    expr_B = config_prev[anchor_name_prev].short_mpl_normalized  # Previous (e.g. Peano)

    # 3. Get Arguments
    args_A = expression_utils.get_args(expr_A)
    args_B = expression_utils.get_args(expr_B)

    # 4. A extends B when B's arguments are among A's: the implication's
    # quantification over A then covers every variable of B. Otherwise the two
    # theories are unrelated and get no connection.
    if not set(args_B).issubset(set(args_A)):
        print(f"No anchor implication between {current_tag} and {prev_tag}: {anchor_name_current} {args_A} does not "
              f"extend {anchor_name_prev} {args_B}")
        return

    # 5. Create Implication A -> B (Current -> Previous)
    # e.g., (> [1,2,3] (AnchorGauss[1,2,3]) (AnchorPeano[1]))
    # Every slot of A binds at its premise, used by B or not (I-4).
    quantified_vars = args_A

    implication = f"(>[{','.join(quantified_vars)}]{expr_A}{expr_B})"

    # 6. Append to the conjecture list
    with open(theorems_dir / conjectures_name, "a", encoding="utf-8") as f:
        f.write(implication + "\n")
    print(f"Attached anchor implication between {current_tag} and {prev_tag}: {implication}")

def _rebuild_compressed_externals(theorems_dir: Path):
    """Rebuild compressed_external_theorems.txt = originals + mirrored variants."""
    ext_thm_path = theorems_dir / "externally_provided_theorems.txt"
    if not ext_thm_path.exists():
        ext_thm_path.touch()

    comp_ext_path = theorems_dir / "compressed_external_theorems.txt"
    comp_ext_path.write_text("")

    # Delegate to C++ --mirror-externals mode, which joins the folder to the
    # project root: an absolute folder stays itself.
    exe_path = _find_gl_quick_exe()
    subprocess.run([str(exe_path), "--mirror-externals", str(theorems_dir)],
                   cwd=PROJECT_ROOT, check=True)


def _batch_theorems_folder(config) -> Path:
    """@brief The theorems folder a batch reads and writes its lists in.

    @details
    The run page's "Theorems folder" (`theorems_folder` of the batch config)
    names it relative to the batch's folder, `theorems` when the config names
    none; it lies below the process's output root (`output_folder`): the
    batch's subfolder `files/runs/<run>/<batch>/` while its steps run, the
    view `files/runs/<run>/proof_graphs/<tip>/` in the finalization
    (`run_tree`). The native side resolves the same setting (the config sniff
    of `run_modes::fullRun`, the conjecturer's `theorems_folder`, both
    through `gl::outputFolder`), so a batch's conjecture lists, its
    counterexample filter's lists (`mirror_pairs.txt`,
    `filtered_conjectures.txt`), its anchor connections, its kept lists and
    its theorem lists all live in this folder.

    @param config The batch's loaded config (`configuration_reader`).
    @return The folder below the output root, resolved: two spellings of one
            folder give one path.
    @invariant The setting stays inside the batch's folder (asserted by `output_folder`).
    """
    return output_folder(config.theorems_folder or batch_folders.MAIN_THEOREMS).resolve()


def _theorems_folders(tags: list) -> list:
    """@brief The theorems folders of some batches below the output root, each once, in run order.

    @details
    Each batch's folder is the one its config names (`_batch_theorems_folder`),
    resolved, so two spellings of one folder count once. The main book reads
    the compiled theorem lists and externals of the main batches' folders in
    the finalization's view (`_finish_full_graphs`).

    @param tags Batch tags in run order.
    @return The distinct folders, in the order of the first batch naming each.
    """
    folders = []
    for tag in tags:
        folder = _batch_theorems_folder(configuration_reader(batch_config_path(tag)))
        if folder not in folders:
            folders.append(folder)
    return folders


def _check_run_folders(tags: list) -> None:
    """@brief Assert, before a run sets anything up, that it can use every batch's folders.

    @details
    The rules of one batch are `batch_folders.folder_problems`: no background
    theorems folder, an incubator batch keeps the incubator folders, and a
    main batch stays out of them. The rules of the run are
    `batch_folders.run_folder_problems`: the batches name their folders
    relative to their own subfolders, and the finalization's view joins every
    batch's folders below one root (`run_tree.replay`), so, compared below
    the run's folder, every batch folder is a folder of its own apart from the
    folders a batch or the view keeps something else in (its MPL folders, its
    config folder, the registries, simple facts and books), one folder holds
    theorem lists or proof chapters but never both, and no folder lies in
    another. Every folder lies in a batch subfolder the run makes fresh, so
    no file of the user's can be in it. Checking every batch at the start
    makes a folder the run cannot use fail at once, not after the stages
    before its batch; the run page's compile refuses the same places.

    @param tags The run's batch tags in run order.
    @return None.
    @invariant Every batch's folders are usable (asserted, with every problem).
    """
    problems, folders, mpl_folders = [], [], []
    for tag in tags:
        config = configuration_reader(batch_config_path(tag))
        problems += batch_folders.folder_problems(tag, config.theorems_folder, config.raw_proof_graph_folder,
                                                  config.background_theorems_folder)
        folders.append((tag, config.theorems_folder, config.raw_proof_graph_folder))
        mpl_folders.append(config.definitions_dir)
    problems += batch_folders.run_folder_problems(output_directory(), folders, mpl_folders, [config_directory()])
    assert not problems, "; ".join(problems)


def _batch_raw_folder(config) -> Path:
    """@brief The raw proof-graph folder a batch writes its chapters to.

    @details
    The run page's "Raw proof graph folder" (`raw_proof_graph_folder` of the
    batch config) names it relative to the batch's folder; the configuration
    reader gives `raw_proof_graph` when the config names none. It lies below
    the process's output root (`output_folder`). The native prover writes the
    batch's theorem list rows and chapters there; the batch's own folder
    starts empty, so its chapters are numbered from 0.

    @param config The batch's loaded config (`configuration_reader`).
    @return The folder below the output root, resolved: two spellings of one
            folder give one path.
    @invariant The setting stays inside the batch's folder (asserted by `output_folder`).
    """
    return output_folder(config.raw_proof_graph_folder or batch_folders.MAIN_RAW).resolve()


def _raw_folders(tags: list) -> list:
    """@brief The raw proof-graph folders of some batches below the output root, each once, in run order.

    @details
    Each batch's folder is the one its config names (`_batch_raw_folder`),
    resolved, so two spellings of one folder count once. The main book joins
    the main batches' folders of the finalization's view in this order
    (`_finish_full_graphs`).

    @param tags Batch tags in run order.
    @return The distinct folders, in the order of the first batch naming each.
    """
    folders = []
    for tag in tags:
        folder = _batch_raw_folder(configuration_reader(batch_config_path(tag)))
        if folder not in folders:
            folders.append(folder)
    return folders


def _run_folders(tags: list) -> list:
    """@brief Every theorems and raw proof-graph folder some batches name below the output root, each once.

    @details
    The registry migration after a batch rewrites the lists of these folders
    besides the output root's standard ones (`compilation_state.migrate_batch`,
    I-226): a main batch with folders of its own keeps its lists there. A
    batch's migration runs with its own subfolder as the output root, so it
    rewrites only its own folders; the finalization's view repeats each
    batch's migration on the whole path (`run_tree.replay`).

    @param tags Batch tags in run order.
    @return The theorems folders in the order of the first batch naming each,
            then the raw proof-graph folders likewise, each folder once.
    """
    return list(dict.fromkeys(_theorems_folders(tags) + _raw_folders(tags)))


def _keep_batch_lists(tag: str, theorems_dir: Path) -> None:
    """@brief Keep a generating batch's conjecture lists under its tag.

    @details
    Several batches share one theorems folder name (Peano, Gauss, FTA1 and
    FTA2 use ``theorems``), and each rewrites ``conjectures.txt`` and
    ``filtered_conjectures.txt``, so in the finalization's view only the last
    batch's lists would remain. After a generating batch's native run its two
    lists are copied to ``conjectures_<tag>.txt`` and
    ``filtered_conjectures_<tag>.txt`` beside them, in the batch's own
    subfolder; the view keeps every batch's (``conj::keptByTheoremsFolderCleanup``,
    ``run_tree._clear_for_conjecturer``). A batch that skips the
    counterexample filter (``skip_ce_filter``, the incubators) writes no
    filtered list and keeps only its conjectures.

    @param tag The batch tag.
    @param theorems_dir The theorems folder the batch's lists are in.
    @return None.
    @invariant A filtering batch has written its filtered list.
    """
    raw = json.loads(batch_config_path(tag).read_text(encoding="utf-8"))
    shutil.copyfile(theorems_dir / "conjectures.txt", theorems_dir / f"conjectures_{tag}.txt")
    if not raw["prover_parameters"].get("skip_ce_filter", False):
        filtered = theorems_dir / "filtered_conjectures.txt"
        assert filtered.is_file(), f"{tag} filters its conjectures but wrote no {filtered}"
        shutil.copyfile(filtered, theorems_dir / f"filtered_conjectures_{tag}.txt")


def batch_tracks_history(tag: str) -> bool:
    """@brief Whether a batch proves with history.

    @details
    Reads the prover parameter ``trackHistory`` of the batch's compiled
    configuration (``Config<Tag>.json`` in the run's configuration folder); a
    configuration without the key keeps history, like the native default. A
    batch without history writes its theorem-list rows but no proof chapter,
    so the proof book, the verifier and the Lean check of its graph family
    are skipped.

    @param tag Batch tag.
    @return True when the batch keeps its proof history.
    @invariant The value is a JSON boolean (asserted).
    """
    config = json.loads(batch_config_path(tag).read_text(encoding="utf-8"))
    value = config.get("prover_parameters", {}).get("trackHistory", True)
    assert isinstance(value, bool), f"{tag}: trackHistory must be true or false, found {value!r}"
    return value


def family_tracks_history(tags: list) -> bool:
    """@brief Whether the batches of one proof-graph family keep history.

    @details
    The batches of one proof book (the incubator batches, or the main batches,
    whose raw proof-graph folders the main book joins) share one book and one
    taint closure, and the batches that share a raw folder share its chapter
    numbering. A batch without history writes theorem-list rows without
    chapters, which would shift the chapter pairing of a later batch with
    history in the same folder, so the batches of a family either all keep
    history or none does (asserted, with the offending settings). A family
    without batches keeps history.

    @param tags Batch tags of one family.
    @return True when every batch of the family keeps history.
    @invariant All batches of the family agree (asserted).
    @see batch_tracks_history
    """
    values = {tag: batch_tracks_history(tag) for tag in tags}
    assert len(set(values.values())) <= 1, (
        "the batches of one proof-graph family must agree on trackHistory "
        f"(Keep history in the run configurator): {values}")
    return all(values.values())


def _supplied_conjectures(tag: str, config) -> list:
    """@brief Read a batch's supplied conjectures.

    @details
    The rows of the configuration's ``external_conjectures_file``, blank lines
    dropped, each a complete parenthesized expression. A batch that disables
    generation must supply at least one row. Read by the full run's
    preparation (``_prepare_batch_conjectures``).

    @param tag Configuration suffix, for the failure message.
    @param config Loaded batch configuration with its input policy.
    @return The supplied rows in file order (empty without an input file).
    @invariant Every row is parenthesized; disabling generation requires a
               nonempty input (asserted).
    """
    external = []
    if config.external_conjectures_file:
        source = PROJECT_ROOT / config.external_conjectures_file
        assert source.is_file(), f"External conjectures file is missing: {source}"
        external = [line.strip() for line in source.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        assert all(line.startswith("(") and line.endswith(")") for line in external)
    assert config.generate_conjectures or external, (
        f"{tag}: generation is disabled but external conjectures are empty")
    return external


EQUIVALENCE_CANDIDATES = "equivalence_candidates.txt"
EQUIVALENCE_ROUND_CONJECTURES = "equivalence_round_conjectures.txt"
EQUIVALENCE_ROUND_THEOREMS = "equivalence_round_theorems.txt"


def _equivalence_round(tag: str, theorems_dir: Path, bridge_tags=(), run_folders=()) -> None:
    """@brief Prove a batch's literal equivalences in a round of its own prover, then merge its conjectures.

    @details
    The batch's conjecturer has written the round's candidates
    (``equivalence_candidates.txt``) and the lemmas no earlier batch proved
    (``equivalence_round_conjectures.txt``). When there are such lemmas, the
    round appends the anchor connections to earlier batches (so the round's
    prover uses their theorems), seeds the batch's compiler registry, runs the
    batch's prover on the list (``--equivalence-round``: no supplied
    conjectures, no compression, its proved rows appended to ``theorems.txt``
    and listed in ``equivalence_round_theorems.txt``), then migrates and merges
    the registry like after the batch's main run. Without such lemmas the
    round's theorems file is written empty. Then the merge process
    (``--merge-conjectures``) keeps one conjecture per statement up to the
    classes proved both ways (D-763). It runs before the
    supplied conjectures join the list, so a supplied row is never merged.

    The round runs in the batch's own subfolder, like the batch's main run,
    and its migration rewrites only that subfolder. Its exported registry is
    not kept beside the migrated one (``run_tree.keep_native_registry``): the
    batch's main run is seeded again from the shared registry the round's
    merge left, and its compilation state carries the round's retirements, so
    the finalization's view applies the retirements of both in its one
    migration of the batch, from the main run's export (``run_tree.replay``).

    @param tag The batch tag.
    @param theorems_dir The batch's theorems folder.
    @param bridge_tags The earlier main batches the batch connects its anchor to.
    @param run_folders The batch's theorems and raw proof-graph folders below its output root (`_run_folders`).
    @return None.
    @invariant The conjecturer wrote both of its round files (asserted).
    """
    candidates = theorems_dir / EQUIVALENCE_CANDIDATES
    round_list = theorems_dir / EQUIVALENCE_ROUND_CONJECTURES
    assert candidates.is_file() and round_list.is_file(), \
        f"{tag}: the equivalence round needs the conjecturer's {candidates.name} and {round_list.name}"
    lemmas = [line for line in round_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    if lemmas:
        for prev_tag in bridge_tags:
            generate_anchor_connection(tag, prev_tag, theorems_dir, conjectures_name=EQUIVALENCE_ROUND_CONJECTURES)
        print(f"Equivalence round for {tag}: {len(lemmas)} lemmas.")
        with StageTimer("python.binary_seed", parent="python.pipeline", batch=tag):
            _seed_per_batch_binary(tag)
        os.environ["GL_FRAME_BATCH"] = tag
        with StageTimer(f"native.{tag}.equivalence_round", parent="python.pipeline", batch=tag):
            run_gl_quick(tag, extra_args=["--conjectures-file", round_list.as_posix(), "--equivalence-round"])
        with StageTimer("python.binary_merge", parent="python.pipeline", batch=tag):
            migration = compilation_state.migrate_batch(output_directory(), tag, folders=list(run_folders))
            print(f"[compilation] {tag} equivalence round: {migration}")
            _merge_into_shared(tag)
    else:
        (theorems_dir / EQUIVALENCE_ROUND_THEOREMS).write_text("", encoding="utf-8")
        print(f"Equivalence round for {tag}: no lemma to prove.")
    with StageTimer(f"native.{tag}.equivalence_merge", parent="python.pipeline", batch=tag, excluded=True):
        subprocess.run([str(_find_gl_quick_exe()), "--merge-conjectures", tag], cwd=PROJECT_ROOT, check=True)


def _prepare_batch_conjectures(tag: str, config, theorems_dir: Path, bridge_tags=(), run_folders=()) -> None:
    """@brief Prepare generated and externally supplied proof obligations.

    @details
    An empty external input contributes no conjectures. A batch that disables
    generation must supply a nonempty file. Supplied rows enter only the
    conjecture file; earlier proved theorems and external premises are untouched.
    Generated mirror metadata is empty for a supplied-only batch. A batch's
    goals are its generated and supplied rows only: a conjecture an earlier
    batch kept but did not prove is not handed on (D-679). The native
    conjecturer writes into the batch's theorem folder below the process's
    output root (``GL_OUTPUT_DIR``), the folder ``theorems_dir`` names. A
    generating batch with the equivalence round (``equivalence_round``) runs
    its round and its merge right after the conjecturer (``_equivalence_round``),
    before the supplied rows join the list.

    @param tag Configuration suffix passed to the native conjecturer.
    @param config Loaded batch configuration with its input policy.
    @param theorems_dir Destination folder for this batch's proof obligations:
           the batch's theorem folder (`output_folder`).
    @param bridge_tags The earlier main batches the batch connects its anchor to, for the equivalence round.
    @param run_folders The batch's theorems and raw proof-graph folders below its output root, for the round's
           migration.
    @return None.
    @invariant Disabling generation requires nonempty external conjectures.
    """
    external = _supplied_conjectures(tag, config)
    theorems_dir.mkdir(parents=True, exist_ok=True)
    destination = theorems_dir / "conjectures.txt"
    if config.generate_conjectures:
        print(f"Conjecture creation started for {tag}.")
        with StageTimer("native.conjecturer", parent="python.pipeline", batch=tag, excluded=True):
            subprocess.run([str(_find_gl_quick_exe()), "--conjecture", tag],
                           cwd=PROJECT_ROOT, check=True)
        print(f"Conjecture creation finished for {tag}.")
        if config.parameters.equivalence_round:
            _equivalence_round(tag, theorems_dir, bridge_tags, run_folders)
    else:
        source = PROJECT_ROOT / config.external_conjectures_file
        assert destination.resolve() != source.resolve(), "External input must remain durable"
        destination.write_text("", encoding="utf-8")
        (theorems_dir / "mirror_pairs.txt").write_text("", encoding="utf-8")
    if external:
        with destination.open("a", encoding="utf-8") as output:
            output.write("\n".join(external) + "\n")
        print(f"Loaded {len(external)} external conjectures for {tag}.")


def _run_batch(tag: str, prev_tags: list, simple_facts_fn=None, add_cross_anchor: bool = True,
               run_folders: list = ()):
    """@brief Run one batch: its proof obligations, anchor connections, prover and registry merge.

    @details
    The batch runs below the process's output root (`output_folder`), its own
    subfolder `files/runs/<run>/<batch>/`, into which the run composed its
    input (`run_tree.materialize`).  The batch's theorem folder is the one
    its config names (default `theorems`, `_batch_theorems_folder`).  Every
    list of the batch is in that folder: its conjecture lists, its
    counterexample filter's lists (`mirror_pairs.txt`,
    `filtered_conjectures.txt`), its equivalence round's lists
    (`_equivalence_round`), its anchor connections, its kept lists and its
    theorem lists.  `add_cross_anchor` is False for the 2nd, 3rd, …
    batches of the same tag: the cross-anchor implication is added once per
    tag (it is identical across that tag's batches), and re-emitting it
    pollutes the next batch's conjectures.txt.

    ``run_folders`` are the batch's theorems and raw proof-graph folders
    below its output root; the registry migration after the native run
    rewrites the lists in them besides the standard folders
    (``compilation_state.migrate_batch``).  When that migration changes the
    registry the native batch exported, the exported one is kept beside it
    (``run_tree.keep_native_registry``): the finalization's view repeats the
    migration from it.

    @param tag The batch tag.
    @param prev_tags The main batches before this one, for anchor connections.
    @param simple_facts_fn Simple-fact generator of the batch's base, or None.
    @param add_cross_anchor Whether this batch adds the anchor connections.
    @param run_folders The batch's theorems and raw proof-graph folders (`_run_folders`).
    @return None.
    @invariant The batch's config exists (asserted by the reader).
    """
    config = configuration_reader(batch_config_path(tag))
    target_dir = _batch_theorems_folder(config)
    # A. Create Simple Facts when the schedule names a generator for the
    # batch's base (SIMPLE_FACTS_MAP; empty in this pipeline, whose fact
    # tables come from the incubator_facts step).
    if simple_facts_fn:
        with StageTimer(
            "python.simple_facts", parent="python.pipeline", batch=tag
        ):
            for n in config.parameters.simple_facts_parameters:
                simple_facts_fn(n)

    # B. Prepare this batch's proof obligations (and its equivalence round).
    _prepare_batch_conjectures(tag, config, target_dir,
                               bridge_tags=prev_tags if add_cross_anchor else [],
                               run_folders=run_folders)

    # C. Connect to Previous Anchors (Current -> Prev) — only on first batch per tag
    if add_cross_anchor:
        with StageTimer(
            "python.anchor_connections", parent="python.pipeline", batch=tag
        ):
            for prev_tag in prev_tags:
                generate_anchor_connection(tag, prev_tag, theorems_dir=target_dir)

    # D. Run Native Prover. The conjecturer subprocess has exited and closed
    # every output handle before subprocess.run returns, so its files are
    # immediately available to the next process without a fixed delay.
    print(f"Running GL_Quick for {tag}...")
    # Cross-batch persistent naming: hand the shared spontaneous-operator
    # registry to the C++ prover by copying GL_binary_shared.json into the
    # per-batch file the prover reads on startup. The prover overwrites this
    # same path at end of run with the inherited entries plus any new ones
    # it allocated.
    with StageTimer("python.binary_seed", parent="python.pipeline", batch=tag):
        _seed_per_batch_binary(tag)
    os.environ["GL_FRAME_BATCH"] = tag
    with StageTimer(f"native.{tag}", parent="python.pipeline", batch=tag):
        run_gl_quick(tag)
    if config.generate_conjectures:
        _keep_batch_lists(tag, target_dir)
    # Fold any newly-allocated spontaneous entries from this batch back into
    # the shared registry so the next batch starts with them.
    with StageTimer("python.binary_merge", parent="python.pipeline", batch=tag):
        binaries = output_folder("GL_binaries")
        exported = (binaries / f"GL_binary_{tag}.json").read_bytes()
        migration = compilation_state.migrate_batch(output_directory(), tag, folders=list(run_folders))
        if migration["retired"] > 0:
            run_tree.keep_native_registry(binaries, tag, exported)
        print(f"[compilation] {tag}: {migration}")
        _merge_into_shared(tag)


def _check_commutative_laws(tag: str, theorems_dir: Path, removed: list) -> None:
    """@brief Assert after a batch that it proved the commutative laws its conjecturer folded by.

    @details
    The conjecturer folded spellings by the batch's declared commutative
    laws; each must be a proved theorem after the batch: in the pool of its
    theorems folder (`theorems.txt`, as the batch leaves it), or among the
    theorems a compressor removed from that pool, by the batch or by an
    earlier batch of the folder (`compressed_out_theorems.txt` of each). A
    law the compile supplied to an earlier batch of the run is that batch's
    theorem (configurator.compiler.run_laws, D-735).

    @param tag The batch's tag.
    @param theorems_dir The batch's theorems folder, below its output root.
    @param removed The `compressed_out_theorems.txt` files of the batch and
           of its precursors with its theorems folder, those that exist.
    @return None.
    @invariant Every law is proved (asserted by `commutative_laws.assert_laws_proved`).
    """
    laws = commutative_laws.laws_of_config(configuration_reader(batch_config_path(tag)))
    if laws:
        commutative_laws.assert_laws_proved(tag, laws, theorems_dir / "theorems.txt", removed)
        print(f"[COMMUTATIVE] {tag}: {len(laws)} declared law(s) proved")


@contextlib.contextmanager
def _output_root(folder: Path):
    """@brief Make a folder the output root (`GL_OUTPUT_DIR`) of this process and its children for a while.

    @details
    Every Python stage resolves its output folders when it runs
    (`configuration_reader.output_directory`), and every native process the
    pipeline starts reads the root from its environment at its start, so a
    batch's steps run below the batch's subfolder and the finalization below
    its view.  The previous root comes back afterwards, also when a step
    fails.

    @param folder The output root, absolute.
    @return A context manager.
    @invariant The folder is absolute (asserted).
    """
    folder = Path(folder)
    assert folder.is_absolute(), f"an output root is absolute here, found {folder}"
    before = os.environ.get("GL_OUTPUT_DIR")
    os.environ["GL_OUTPUT_DIR"] = str(folder)
    try:
        yield folder
    finally:
        if before is None:
            del os.environ["GL_OUTPUT_DIR"]
        else:
            os.environ["GL_OUTPUT_DIR"] = before


def _universal_text(data: bytes) -> str:
    """@brief A list file's text as Python reads it in text mode: every line end one `\\n`.

    @param data The file's bytes.
    @return The text.
    """
    return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def _write_incubator_externals(run_dir: Path, precursors: list, mains: list, theorems_dir: Path) -> None:
    """@brief Give the first incubator batch of a group the compiled theorems of the main batches before it.

    @details
    The source is the compiled pool (`compiled_theorems.txt`, compact form —
    it keeps existence2 / or0 as compact heads), not theorems.txt (expanded):
    chapter rows cite rules in compact form, and the verifier's `origin`
    check looks them up by alpha-canonical match against the externals
    registry; the shared compact-name dictionary of the registry carries
    the names across batches.  For each theorems folder of the main batches
    before the group, in the order of the first naming it, the pool its
    precursors leave (`run_tree.compose_pool`, read through the latest
    retirements) is one part; the parts, joined, become the batch's
    `externally_provided_theorems.txt`, from which the externals with their
    mirrors are rebuilt (`_rebuild_compressed_externals`).  Nothing proved
    leaves the composed externals as they are.

    @param run_dir The run's folder.
    @param precursors The incubator batch's precursors in order.
    @param mains The main batches before the group, in run order.
    @param theorems_dir The incubator batch's theorems folder, in its subfolder.
    @return None.
    @invariant Every main batch is a precursor (asserted).
    """
    assert set(mains) <= set(precursors), f"the main batches {mains} are not all precursors of {precursors}"
    records = run_tree.read_records(run_dir, precursors)
    replacements = run_tree.shared_replacements(run_dir, precursors)
    folders = list(dict.fromkeys(records[tag]["theorems_folder"] for tag in mains))
    parts = [_universal_text(run_tree.migrated(
        run_tree.compose_pool(run_dir, precursors, records, folder)["compiled_theorems.txt"], replacements))
        for folder in folders]
    content = "".join(part if not part or part.endswith("\n") else part + "\n"
                      for part in parts[:-1]) + parts[-1]
    if content.strip():
        with open(theorems_dir / "externally_provided_theorems.txt", "w", encoding="utf-8") as destination:
            destination.write(content)
        _rebuild_compressed_externals(theorems_dir)


def _convert_incubator_facts(run_dir: Path, precursors: list, base: str, main_tag: str) -> None:
    """@brief Turn the incubator theorems before a group's first main batch into its counterexample facts.

    @details
    The incubator theorem list is processed from the incubator chapters and
    lists of every incubator batch before the main batch, earlier groups'
    included, as one folder holds them: the precursors' outputs are joined
    into a scratch view (`run_tree.replay_incubator`), whose incubator folders the
    processing reads.  The processed theorem list goes into the main batch's
    own `incubator/processed_proof_graph`, and the facts converted from it
    into its own `simple_facts` (passing the precursor incubator batch configs
    so per-incubator operator flags such as `incubator_equality_head` and
    `allow_special_shapes` govern equality-head fact extraction), which its
    counterexample filter reads and every later batch inherits
    (`run_tree.compose_facts`).  The incubator book itself is arranged once, in
    the finalization.

    @param run_dir The run's folder.
    @param precursors The main batch's precursors in order.
    @param base The group's base, the facts' family.
    @param main_tag The group's first main batch, whose subfolder is the output root.
    @return None.
    """
    processed = output_folder("incubator/processed_proof_graph")
    configuration_visu = configuration_reader(batch_config_path("Visu"))
    incubator_config_paths = [
        batch_config_path(precursor)
        for precursor in precursors
        if configuration_reader(batch_config_path(precursor)).parameters.incubator_mode
    ]
    with tempfile.TemporaryDirectory(prefix="gl_incubator_input_") as scratch:
        with StageTimer("python.incubator_input", parent="python.pipeline", batch=base):
            view = run_tree.replay_incubator(run_dir, precursors, Path(scratch) / "view")
        theorems = view / batch_folders.INCUBATOR_THEOREMS
        with StageTimer("python.incubator_theorem_list", parent="python.pipeline", batch=base):
            process_proof_graphs.create_processed_theorem_list(
                configuration_visu, raw_dir=view / batch_folders.INCUBATOR_RAW, proc_dir=processed,
                theorems_dir=theorems)
        with StageTimer("python.incubator_conversion", parent="python.pipeline", batch=base):
            convert_incubator_theorems(base, theorems_dir=theorems, main_tag=main_tag, processed_dir=processed,
                                       out_dir=output_folder("simple_facts"),
                                       incubator_config_paths=incubator_config_paths)


def _run_unit(step: dict, run_dir: Path, precursors: list) -> None:
    """@brief Run one batch in its own subfolder: compose its input, run its steps, keep its own outputs.

    @details
    The batch's subfolder is made fresh and receives the input its
    precursors compose (`run_tree.materialize`); with it as the output root
    (`_output_root`) the batch's steps run unchanged: for a group's first
    incubator batch the incubator externals (`_write_incubator_externals`),
    for a group's first main batch the incubator facts
    (`_convert_incubator_facts`), then the batch itself (`_run_batch`) and
    its commutative-law check (`_check_commutative_laws`).  Then only the
    batch's own outputs stay (`run_tree.reduce_outputs`), and its build
    record is written last (`run_tree.write_record`).

    @param step The batch step (`_pipeline_steps`).
    @param run_dir The run's folder.
    @param precursors The batch's precursors in order.
    @return None.
    """
    tag = step["tag"]
    with StageTimer("python.batch_input", parent="python.pipeline", batch=tag):
        materialized = run_tree.materialize(run_dir, tag, precursors, config_directory())
    root = run_tree.batch_dir(run_dir, tag)
    with _output_root(root.resolve()):
        theorems_dir = _batch_theorems_folder(configuration_reader(batch_config_path(tag)))
        if step["incubator_externals"]:
            _write_incubator_externals(run_dir, precursors, step["incubator_externals"], theorems_dir)
        if step["incubator_facts"]:
            _convert_incubator_facts(run_dir, precursors, step["incubator_facts"], tag)
        _run_batch(tag, prev_tags=step["prev_tags"],
                   simple_facts_fn=SIMPLE_FACTS_MAP.get(step["facts"]) if step["facts"] else None,
                   add_cross_anchor=step["add_cross_anchor"],
                   run_folders=_run_folders([tag]))
        own = theorems_dir / "compressed_out_theorems.txt"
        _check_commutative_laws(tag, theorems_dir, run_tree.compressed_out_files(
            run_dir, precursors, materialized["theorems_folder"]) + ([own] if own.is_file() else []))
    with StageTimer("python.batch_outputs", parent="python.pipeline", batch=tag):
        run_tree.reduce_outputs(run_dir, tag, materialized)
        run_tree.write_record(run_dir, tag, precursors, materialized, config_directory())


# Development switches of a full run. CLEAN_RUN removes, at the run's start, the folders of the shared layout, the
# subfolders of batches the run no longer has and the views of tips it no longer has (run_tree.remove_leftovers).
# RUN_INCUBATOR and RUN_MAIN_PATH run the incubator and the main batches; a batch left out does not run, its
# subfolder and build record from an earlier run serve the batches after it, and its family gets no proof book.
CLEAN_RUN = True
RUN_INCUBATOR = True
RUN_MAIN_PATH = True

SIMPLE_FACTS_MAP = {}


def default_batches() -> list:
    """@brief The batches of a full run that names no run file: the shipped main run's tree.

    @details
    The batches of the shipped main run, read from its run file
    (``files/runs/main/run.json``, ``configurator.model.load_run``): the
    tree ``main.py`` passes when it is given no ``--run``.

    @return The run file's batches (`name`, `config`, optional `parent` and `shortcut_batches`).
    """
    from configurator import model
    return model.load_run("main")["batches"]


def incubator_base(tag: str) -> str:
    """@brief Base tag an incubator batch serves: ``IncubatorGauss3`` -> ``Gauss``.

    @param tag An incubator batch tag (prefix ``Incubator``).
    @return The tag without the prefix and trailing digits.
    """
    assert tag.startswith("Incubator"), tag
    return tag[len("Incubator"):].rstrip("0123456789")


def batch_schedule(batches: list) -> list:
    """@brief Group a run's ordered batches into the stages ``full_run`` executes.

    @details
    An incubator batch (tag ``Incubator<Base><digits>``) produces ground facts
    for the main batch of its base (``<Base>`` or a tag starting with
    ``<Base>``, such as ``FTA1``, ``FTA2``, or ``FTAD``), so consecutive
    incubator batches wait for the next main batch, which must match that
    base; together they form a group, and further main batches of the same
    base directly after it join the group.  A main batch with no incubator
    batches before it, whose base does not extend the group before it, is a
    standalone stage (for example ``ENT1`` in run ``main``, after the FTA
    group, or a supplied-only ``FTA1`` batch): it reads the preceding proved
    pool.

    @param batches Ordered batch tags of the run.
    @return Stages: ``{"kind": "group", "base", "incubators", "mains"}`` or
        ``{"kind": "standalone", "tag"}``.
    @invariant Incubator batches without a matching main batch assert; a
        group's incubators share one base and include ``Incubator<Base>1``;
        each group's main batches start with that base; conversion reads the
        actual first main batch configuration.
    """
    schedule, pending = [], []
    for tag in batches:
        if tag.startswith("Incubator"):
            pending.append(tag)
            continue
        if pending:
            inc_bases = {incubator_base(t) for t in pending}
            assert len(inc_bases) == 1, \
                f"incubator batches {pending} mix different bases: {sorted(inc_bases)}"
            base = next(iter(inc_bases))
            assert tag.startswith(base), \
                f"incubator batches {pending} are followed by {tag}, not by their main batch"
            seen_base = any(stage["kind"] == "group" and stage["base"] == base for stage in schedule)
            assert seen_base or f"Incubator{base}1" in pending, \
                f"the incubator batches of {base} must include Incubator{base}1, found {pending}"
            schedule.append({"kind": "group", "base": base, "incubators": pending, "mains": [tag]})
            pending = []
        elif schedule and schedule[-1]["kind"] == "group" and tag.startswith(schedule[-1]["base"]):
            schedule[-1]["mains"].append(tag)
        else:
            schedule.append({"kind": "standalone", "tag": tag})
    assert not pending, f"incubator batches {pending} have no main batch after them"
    return schedule


def main_batches(schedule: list) -> list:
    """@brief List the main batches of a batch schedule in run order.

    @details
    A standalone stage contributes its batch, a group its main batches; the
    incubator batches are not main batches. The list is what the full run's
    finalization and the shortcut read registries and anchors from.

    @param schedule Stages as ``batch_schedule`` returns them.
    @return The main batch tags in run order.
    """
    return [tag for stage in schedule
            for tag in ([stage["tag"]] if stage["kind"] == "standalone" else stage["mains"])]


def _anchor_batches(main_tags: list) -> dict:
    """@brief Map each main anchor to the last main batch of the run that has it.

    @details
    A main anchor's proof registry is the GL binary of its last batch:
    ``AnchorFTA``'s registry is ENT1's (``GL_binary_ENT1.json``) in run main,
    which holds the compact names of FTA1 and FTA2 too. Graph processing and the Lean export
    read the registries through this map, in the full run and in the shortcut.

    @param main_tags Actual main batches in run order (``main_batches``).
    @return Anchor name mapped to the tag of its last main batch.
    @invariant Every main batch's configuration names an anchor.
    """
    anchor_batches = {}
    for tag in main_tags:
        anchor = expression_utils.get_anchor_name(configuration_reader(batch_config_path(tag)))
        assert anchor, f"main batch {tag} has no anchor"
        anchor_batches[anchor] = tag
    return anchor_batches


def _pipeline_steps(schedule: list) -> list:
    """@brief Flatten a batch schedule into the ordered steps of a run.

    @details
    The full run executes every step; the shortcut executes the steps from
    its first batch on (`shortcut_run`).  Steps:

    * ``batch`` — one batch (`_run_unit`), with the main batches before its
      stage (``prev_tags``), whether it adds the anchor connections, the
      base whose simple-fact generator a group's main batch runs
      (``facts``), and the steps that belong to the batch: for a group's
      first incubator batch, when main batches ran before the group, those
      main batches, whose compiled theorems become the incubator's externals
      (``incubator_externals``); for a group's first main batch the group's
      base, whose incubator theorems become its counterexample facts
      (``incubator_facts``); else None;
    * ``note`` — a line the run prints for a skipped part.

    A group adds anchor connections on its first incubator batch of each
    anchor, bridging to earlier main batches and to any earlier incubator
    anchor representative not yet seen on that anchor (non-extending pairs
    remain no-ops inside ``generate_anchor_connection``). Any main batch,
    grouped or standalone, adds anchor connections when its anchor has not yet
    appeared in any earlier main batch on the path, connecting to the first
    main batch of every earlier main anchor. The module switches
    ``RUN_INCUBATOR`` and ``RUN_MAIN_PATH`` leave out the incubator or main
    batches.

    @param schedule Stages as ``batch_schedule`` returns them.
    @return The steps in run order, each a dict with ``kind`` and its fields.
    @invariant Each batch tag appears in at most one ``batch`` step, and every
        main batch's configuration names an anchor (asserted).
    """
    # run_main_tags lists the first main batch of every earlier group and every
    # earlier standalone batch, for incubator anchor connections;
    # seen_main_anchors maps each main anchor already introduced to its first
    # main batch tag; earlier_mains lists every main batch already run, whose
    # compiled lists seed the incubators.
    steps, run_main_tags, run_mains = [], [], []
    seen_bases = set()
    seen_main_anchors = {}
    seen_incubator_anchors = {}
    bridged_incubator_pairs = set()

    def batch(tag, label, prev_tags, add_cross_anchor, facts=None, externals=None, incubator_facts=None):
        """One batch step."""
        return {"kind": "batch", "tag": tag, "label": label, "prev_tags": prev_tags,
                "add_cross_anchor": add_cross_anchor, "facts": facts, "incubator_externals": externals,
                "incubator_facts": incubator_facts}

    def main_bridge(tag, default_prev):
        """Return cross-anchor (prev_tags, add_cross_anchor) for a main batch, recording its anchor."""
        anchor = expression_utils.get_anchor_name(configuration_reader(batch_config_path(tag)))
        assert anchor, f"main batch {tag} has no anchor"
        if anchor not in seen_main_anchors:
            bridge_prev = list(seen_main_anchors.values())
            seen_main_anchors[anchor] = tag
            return bridge_prev, bool(bridge_prev)
        return list(default_prev), False

    for stage in schedule:
        prev_tags, earlier_mains = list(run_main_tags), list(run_mains)
        if stage["kind"] == "standalone":
            # A standalone batch reads the preceding proved pool and its
            # supplied conjectures; if it introduces a new main anchor, it
            # still generates and proves bridges to all prior main anchors.
            bridge_prev, add_bridge = main_bridge(stage["tag"], prev_tags)
            if RUN_MAIN_PATH:
                steps.append(batch(stage["tag"], stage["tag"], bridge_prev, add_bridge))
            run_main_tags.append(stage["tag"])
            run_mains.append(stage["tag"])
            continue
        base = stage["base"]
        first_stage_for_base = base not in seen_bases
        seen_bases.add(base)
        if RUN_INCUBATOR:
            # Main proved theorems become the incubator externals once per
            # incubator stage, at its FIRST incubator batch; later incubator
            # batches of the stage read the earlier ones' proved theorems through
            # the pool. Cross-anchor is attached once per (anchor, prev_tag)
            # pair across all incubator stages of the group.
            for index, incubator in enumerate(stage["incubators"]):
                anchor = expression_utils.get_anchor_name(configuration_reader(batch_config_path(incubator)))
                bridge_prev = [p for p in prev_tags if (anchor, p) not in bridged_incubator_pairs]
                if anchor not in seen_incubator_anchors:
                    for prev_inc_tag in seen_incubator_anchors.values():
                        if (anchor, prev_inc_tag) not in bridged_incubator_pairs:
                            bridge_prev.append(prev_inc_tag)
                    seen_incubator_anchors[anchor] = incubator
                steps.append(batch(incubator, f"Incubator {base}: {incubator}", bridge_prev,
                                   bool(bridge_prev),
                                   externals=earlier_mains if index == 0 and earlier_mains else None))
                for p in bridge_prev:
                    bridged_incubator_pairs.add((anchor, p))
        else:
            steps.append({"kind": "note", "text": f"\n=== Skipping Incubator {base} ==="})
        if first_stage_for_base:
            run_main_tags.append(stage["mains"][0])
        run_mains.extend(stage["mains"])
        if not RUN_MAIN_PATH:
            steps.append({"kind": "note", "text": f"\n=== Skipping Main {base} ==="})
            continue
        # Main stage(s) in run order. Every stage's first main batch converts
        # all preceding incubator theorems into its counterexample facts; a main
        # batch adds cross-anchor bridges whenever its anchor is new on the path.
        for j, main_tag in enumerate(stage["mains"]):
            bridge_prev, add_bridge = main_bridge(main_tag, prev_tags)
            steps.append(batch(main_tag, main_tag, bridge_prev, add_bridge, facts=base,
                               incubator_facts=base if j == 0 else None))
    tags = [step["tag"] for step in steps if step["kind"] == "batch"]
    assert len(tags) == len(set(tags)), f"a batch appears twice in the run: {tags}"
    return steps


def _tree_steps(batches: list, tips: list) -> list:
    """@brief The steps of the batches on the root paths of some tips, each batch once, in tree order.

    @details
    A batch's step (`_pipeline_steps`) follows from the batches before it on
    its root path: the main batches before its stage for the anchor
    connections and the incubator externals, its group and its place in it.
    So the steps of the root path of every tip are computed (each path is a
    run the pipeline can run, `batch_schedule`), and the steps of the paths
    are merged, tips in tree order, each batch's step and each note at its
    first occurrence.  A batch two paths share has one step on both
    (asserted).  The tips of a whole tree give every batch once in tree
    order, the full run; one tip gives its branch.

    @param batches The run file's batches.
    @param tips Tips of the run, in tree order.
    @return The steps, as `_pipeline_steps` writes them.
    @invariant The batch steps follow the tree order, each batch once, its step the same on every path (asserted).
    """
    merged, seen = [], {}
    for tip in tips:
        for step in _pipeline_steps(batch_schedule(run_tree.root_path(batches, tip))):
            if step["kind"] == "note":
                if step not in merged:
                    merged.append(step)
                continue
            if step["tag"] in seen:
                assert seen[step["tag"]] == step, \
                    f"batch {step['tag']} would run otherwise on the path to {tip}: {step} != {seen[step['tag']]}"
                continue
            seen[step["tag"]] = step
            merged.append(step)
    ran = [step["tag"] for step in merged if step["kind"] == "batch"]
    assert ran == [name for name in run_tree.tree_order(batches) if name in seen], \
        f"the steps {ran} do not follow the tree order"
    return merged


def _execute_steps(steps: list, run_dir: Path, precursors: dict, shortcut: bool = False) -> None:
    """@brief Execute run steps (`_pipeline_steps`), each batch in its own subfolder of the run's folder.

    @details
    Every batch runs in `files/runs/<run>/<batch>/` from the input its
    precursors compose (`_run_unit`); a note is printed.  Every batch
    heading of a shortcut says so.

    @param steps The steps to execute, in order.
    @param run_dir The run's folder.
    @param precursors Each batch's precursors in order, by name (`run_tree.precursors`).
    @param shortcut Whether the steps are the shortcut's.
    @return None.
    """
    for step in steps:
        if step["kind"] == "note":
            print(step["text"])
            continue
        assert step["kind"] == "batch", step
        print(f"\n=== {step['label']}{' (shortcut)' if shortcut else ''} ===")
        _run_unit(step, run_dir, precursors[step["tag"]])


def _finalize_path(run_dir: Path, path: list, run_main: bool, run_incubator: bool, *, main_tags: list,
                   batches: list, fresh_lean: bool = False, shortcut: bool = False,
                   book_families: tuple = ()) -> tuple[int, int]:
    """@brief Finish the proof graphs of a root-to-tip path: its view, processing, verifier and Lean; then the books.

    @details
    The view of the path (`run_tree.replay`) rebuilds below
    `files/runs/<run>/proof_graphs/<tip>/` the single output root the path's
    batches would have written; with it as the output root the finalization
    runs as it always did (`_finish_full_graphs`): the processed graphs lie
    in the view, the registries and configs are found from them.  The main
    graph's Lean export goes into the branch's own proof book folder
    (`files/runs/<run>/books/<tip>/lean_export/`, `tree_books.lean_folder`).
    The last path a run finishes writes every up-to-date branch's proof books
    of the families `book_families` names, from the views of every branch in
    the books (`tree_books.write_books`).

    @param run_dir The run's folder.
    @param path The path's batches in order, its tip last (`run_tree.root_path`).
    @param run_main Whether the main graph is finished.
    @param run_incubator Whether the incubator graph is finished.
    @param main_tags The path's main batches in order.
    @param batches The run file's batches.
    @param fresh_lean Whether the Lean export removes Lake's build folder first.
    @param shortcut Whether the path's last batches ran as the shortcut (no Lean).
    @param book_families The books this finalization writes afterwards (`main`, `incubator`); empty for none.
    @return Combined verifier success and failure counts.
    """
    view = run_tree.view_dir(run_dir, path[-1])
    with StageTimer("python.view", parent="python.pipeline", batch=path[-1]):
        run_tree.replay(run_dir, path, view)
    configuration_visu = configuration_reader(batch_config_path("Visu"))
    run_dir = Path(run_dir).resolve()
    with _output_root(view.resolve()):
        return _finish_full_graphs(configuration_visu, run_main, run_incubator, fresh_lean, main_tags=main_tags,
                                   shortcut=shortcut, books=run_tree.book_dirs(run_dir, path[-1]),
                                   html=bool(book_families),
                                   lean_folder=tree_books.lean_folder(batches, path[-1]),
                                   tree={"run_dir": str(run_dir), "batches": batches, "tip": path[-1],
                                         "families": list(book_families)})


def full_run(fresh_lean: bool = False, batches: list = None, branch: str = None) -> int:
    """@brief Run the unified pipeline and return the verifier's failure count.

    @details
    The run's batches form a tree (the run file's `batches`, ``main.py
    --run``).  A full run runs every batch once, in tree order; a branch run
    (``main.py --branch <tip>``) runs the root path of one tip.  Each batch
    runs the step its root path gives it (`_tree_steps`, from
    `batch_schedule` and `_pipeline_steps`): for each group the incubator
    batches produce ground-level facts for counterexample filtering, then the
    group's main batches prove theorems; a standalone batch such as ENT1 in
    run main (supplied conjectures only, weak and strong induction) consumes
    its supplied conjectures and the preceding proved pool.  The process's
    output root (``GL_OUTPUT_DIR``) is the run's folder; every batch runs in
    its own subfolder of it, from the input its precursors (its root path)
    compose (`run_tree`).  Before anything is set up, the run's start checks
    that it can use the folders of the batches it runs
    (`_check_run_folders`); a full run also removes the leftovers of the
    shared layout, of batches and of tips the run no longer has
    (`run_tree.remove_leftovers`).

    The finalization finishes the path of every tip that ran, in tree order
    (`_finalize_tips`): its view, processing, verifier and Lean; the last
    one then writes the run's two proof books from every branch in the books
    (`tree_books`), a branch run's included the other branches still up to
    date.  A full tree run (`branch is None`) then forward-compiles and
    reverse-compiles every hardware circuit in the run's MPL folder and
    verifies exact identity (`verify_run_hardware`).  The verifier failures
    and any hardware round-trip failures are summed and returned, so that
    ``main.py`` ends a failing run in a failed process status.

    @param fresh_lean Whether the Lean export removes Lake's build folder
           ``.lake`` before the kernel check (``main.py --fresh-lean``); by
           default Lake rebuilds only what changed since the last run.
    @param batches The run file's batches (`name`, `config`, optional `parent`); ``default_batches()`` when omitted.
    @param branch A tip whose branch alone runs, or None for the whole tree.
    @return The verifier failures of every finished graph plus (for full tree runs) any hardware round-trip failures.
    @invariant A named branch is a tip of the run (asserted).
    """
    batches = default_batches() if batches is None else list(batches)
    ends = run_tree.tips(batches)
    if branch is not None:
        assert branch in ends, f"--branch {branch}: the run's branches end at {', '.join(ends)}, not at {branch}"
        ends = [branch]
    on_paths = {name for tip in ends for name in run_tree.root_path(batches, tip)}
    names = [name for name in run_tree.tree_order(batches) if name in on_paths]
    # A folder the run cannot use stops it here, before anything is set up.
    _check_run_folders(names)
    # A family whose batches prove without history gets no proof book, no
    # verifier and no Lean check: those read the proof chapters.
    incubators = [name for name in names if name.startswith("Incubator")]
    incubator_history = family_tracks_history(incubators)
    main_history = family_tracks_history([name for name in names if name not in incubators])

    # A supplied conjecture the native compiler cannot compile stops the run
    # now, not when its batch starts.
    steps = _tree_steps(batches, ends)
    with StageTimer("python.supplied_check", parent="python.pipeline"):
        check_supplied_batches([step["tag"] for step in steps if step["kind"] == "batch"])

    run_dir = output_directory().resolve()
    # 1. Global Setup: the run's folder keeps its run file, its configs, its
    # books and the subfolders of its batches. A branch run leaves the other
    # branches' folders as they are.
    if not CLEAN_RUN:
        print("Skipping cleanup (--no-clean).")
    elif branch is None:
        with StageTimer("python.global_setup", parent="python.pipeline"):
            removed = run_tree.remove_leftovers(run_dir, names, ends)
        if removed:
            print(f"[run] removed from {run_dir}: {', '.join(removed)}")

    # 2. Run the steps in tree order: each group runs its incubator batches,
    # then its main batches; a standalone batch runs on its own.
    _execute_steps(steps, run_dir, run_tree.precursors(batches))

    # 3. Finalization, path by path, then the books.
    failures = _finalize_tips(run_dir, batches, ends, main_history, incubator_history, fresh_lean=fresh_lean,
                              run_kind="Full run" if branch is None else "Branch run")

    # 4. Full tree runs compile and reverse-compile every hardware circuit in
    # the run's MPL folder and verify exact identity back to GL.
    if branch is None:
        with StageTimer("python.hardware_roundtrip", parent="python.pipeline"):
            failures += verify_run_hardware(run_dir)
    return failures


def _finalize_tips(run_dir: Path, batches: list, ends: list, main_history: bool, incubator_history: bool, *,
                   fresh_lean: bool, run_kind: str) -> int:
    """@brief Finish the views of some branches in tree order, write the run's books, and report the verifier.

    @details
    Each tip's path is finished by `_finalize_path` (view, processing,
    verifier, Lean).  The incubator graph of a path depends on its incubator
    batches only, so a later path whose incubator batches an earlier one had
    finishes no incubator graph.  The last path writes the run's two books
    from the views of every branch in the books (`tree_books.write_book`):
    a family whose batches prove without history has no chapters, hence no
    book, and a family the development switches `RUN_MAIN_PATH` and
    `RUN_INCUBATOR` leave out keeps its earlier book, as it keeps its earlier
    graphs.  The verifier counts of every path are summed.

    @param run_dir The run's folder.
    @param batches The run file's batches.
    @param ends The tips to finish, in tree order.
    @param main_history Whether the main batches prove with history.
    @param incubator_history Whether the incubator batches prove with history.
    @param fresh_lean Whether the Lean export removes Lake's build folder first.
    @param run_kind `Full run` or `Branch run`, naming the closing count of a failing run.
    @return The verifier failures of every finished graph together.
    @invariant At least one tip is finished (asserted).
    """
    assert ends, "a finalization finishes at least one branch"
    skipped = [family for family, ran, kept in (("main", RUN_MAIN_PATH, main_history),
                                                ("incubator", RUN_INCUBATOR, incubator_history))
               if ran and not kept]
    for family in skipped:
        print(f"\n--- No proof book, verifier or Lean check for the {family} graph: its batches "
              f"proved without history (trackHistory off); the run's earlier books are stale ---")
    families = tuple(family for family, kept in (("main", RUN_MAIN_PATH and main_history),
                                                 ("incubator", RUN_INCUBATOR and incubator_history)) if kept)
    all_success = all_failure = 0
    finished = []
    with layout_search_cache(), finalization_chapter_cache(), lean_export_cache():
        for index, tip in enumerate(ends):
            path = run_tree.root_path(batches, tip)
            schedule = batch_schedule(path)
            own = frozenset(t for stage in schedule if stage["kind"] == "group" for t in stage["incubators"])
            incubator_graph = index == 0 or (bool(own) and own not in finished)
            finished.append(own)
            last = index == len(ends) - 1
            print(f"\n[branch] Finishing branch {tip}"
                  f"{'' if incubator_graph else ' (its incubator graph is the one finished before)'}"
                  f"{', then the run' + chr(39) + 's books' if last and families else ''}")
            success, failure = _finalize_path(
                run_dir, path, RUN_MAIN_PATH and main_history, RUN_INCUBATOR and incubator_history and incubator_graph,
                main_tags=main_batches(schedule), batches=batches, fresh_lean=fresh_lean,
                book_families=families if last else ())
            all_success += success
            all_failure += failure

    # The verified message stands unless every enabled graph was skipped; a
    # failure prints the run's counts instead.
    verified_any = len(skipped) < int(RUN_MAIN_PATH) + int(RUN_INCUBATOR)
    if all_failure == 0 and (verified_any or not skipped):
        print(_verified_art(all_success))
    elif all_failure:
        print(_verification_totals(run_kind, all_success, all_failure))
    return all_failure


def finalize_branches(batches: list, fresh_lean: bool = False) -> int:
    """@brief Finish every branch of a run whose batches form one build, without running a batch, then the books.

    @details
    The finalization of a full run on the batch subfolders as they are:
    every tip whose root path is one consistent build
    (`run_tree.stale_reason`) is finished in tree order (`_finalize_tips`):
    its view is made again, its graphs processed, verified, Lean-exported
    and kernel-checked, and the last writes the run's two books.  The
    maintainer's and the tests' way to rebuild the books after a change to
    processing or HTML (`tree_books.main`, `--finalize`).

    @param batches The run file's batches.
    @param fresh_lean Whether the Lean export removes Lake's build folder first.
    @return The verifier failures of every finished graph together.
    @invariant Some branch is one build (asserted, naming each branch's reason).
    """
    run_dir = output_directory().resolve()
    reasons = {tip: run_tree.stale_reason(run_dir, run_tree.root_path(batches, tip))
               for tip in run_tree.tips(batches)}
    ends = [tip for tip, reason in reasons.items() if not reason]
    assert ends, f"no branch of the run is one build: {reasons}; run the full run"
    names = [name for name in run_tree.tree_order(batches)
             if any(name in run_tree.root_path(batches, tip) for tip in ends)]
    incubators = [name for name in names if name.startswith("Incubator")]
    return _finalize_tips(run_dir, batches, ends, family_tracks_history([n for n in names if n not in incubators]),
                          family_tracks_history(incubators), fresh_lean=fresh_lean, run_kind="Full run")


def _verified_art(success: int) -> str:
    """@brief The closing picture of a run whose proof graphs all verified.

    @details
    The full run and the shortcut end with it when every verifier check of
    every proof graph they produced passed; a failure prints the counts
    instead (`_verification_totals`). Its count line is the run's verifier
    total, which the GUI's run report reads after the line
    ``All proof graphs verified.`` (`configurator.report.run_report`).

    @param success The passed checks of every verified graph; with no
           failure, these are all of its checks.
    @return The text to print.
    """
    return (
        "\n"
        "                    *  .  *\n"
        "                   . *\\|/* .\n"
        "                *   * \\|/ *   *\n"
        "                 .  */|\\*  .\n"
        "                *  . /|\\ .  *\n"
        "                   . *|* .\n"
        "                     |||\n"
        "                     |||\n"
        "            All proof graphs verified.\n"
        f"        {success} checks, 0 failures — airtight.\n"
    )


def _verification_totals(run_kind: str, success: int, failure: int) -> str:
    """@brief The closing count of a run whose proof graphs did not all verify.

    @details
    The full run and the shortcut end with this line, instead of the
    verified picture (`_verified_art`), when a verifier check of a proof
    graph they produced failed. Like the verifier's own headline
    (`verifier.print_report`), it counts every recorded check, passed or
    failed, here over all graphs the run verified. It is the run's verifier
    total, the last count the run prints, and the GUI's run report reads it
    (`configurator.report.run_report`); a graph's own headline counts that
    graph alone.

    @param run_kind The run's name in the line: ``Full run``, ``Branch run`` or ``Shortcut``.
    @param success The passed checks of every verified graph.
    @param failure The failed checks of every verified graph.
    @return The text to print, ``<run_kind> verification: N checks, M failures.``
            after an empty line, where N is ``success + failure``.
    @invariant The run kind is one of the three, at least one check failed and
               no count is negative (asserted).
    """
    assert run_kind in ("Full run", "Branch run", "Shortcut"), f"unknown run kind {run_kind!r}"
    assert success >= 0 and failure > 0, \
        f"the closing count belongs to a run with failures, found {success} passed and {failure} failed checks"
    return f"\n{run_kind} verification: {success + failure} checks, {failure} failures."


def _finalize_incubator_worker(result_path: str, verify: bool, shortcut: bool, tree_path: str,
                               html: bool = True) -> None:
    """@brief Write the run's incubator book and verify the view's incubator graph, in its own process.

    @details
    Reads completed processed graphs and writes only incubator HTML, its timing
    records, and the requested result file. Separate process state isolates the
    renderer's configuration and link maps from simultaneous main rendering; the
    Proof Library (`books/index.html`) is written here only when no main book is
    being written concurrently.
    The view's graphs lie below the process's output root (`output_folder`);
    the book lies in the run's folder and is assembled from the views of
    every branch in the books (`tree_books.write_book`).  A finalization
    that processed no incubator graph of its own writes the book without a
    verifier; one that writes no book only verifies.

    @param result_path JSON destination for the verifier success/failure totals.
    @param verify Whether the view's incubator graph was processed here and is verified.
    @param shortcut Whether the graphs are the shortcut's (headings and timing names).
    @param tree_path JSON file with the run's folder (`run_dir`) and its batches (`batches`), read with `html`.
    @param html Whether the run's incubator book is written.
    @return None.
    @invariant All processed inputs are complete before this worker starts.
    @see _finish_full_graphs
    """
    family = "shortcut_incubator" if shortcut else "incubator"
    with StageTimer(f"python.finalization.{family}", parent="python.finalization", batch=family):
        proc_dir = output_folder("incubator/processed_proof_graph")
        config = configuration_reader(batch_config_path("Visu"))
        if html:
            tree = json.loads(Path(tree_path).read_text(encoding="utf-8"))
            print(f"\n--- Generating {'Shortcut ' if shortcut else ''}Incubator Proof Graph HTML ---")
            with StageTimer(f"python.html.{family}", parent=f"python.finalization.{family}", batch=family):
                summary = tree_books.write_books(
                    config, Path(tree["run_dir"]), tree["batches"], "incubator",
                    include_library=("main" not in tree.get("families", ())),
                )
            print(f"[books] incubator books: {summary['chapters']} chapters across {len(summary['books'])} branch(es)")
        success = failure = 0
        if verify:
            print(f"\n--- Running {'Shortcut ' if shortcut else ''}Incubator Proof Graph Verifier ---")
            with StageTimer(f"python.verifier.{family}", parent=f"python.finalization.{family}", batch=family):
                state = verifier.run_verifier(str(proc_dir))
                verifier.print_report(state)
                success, failure = verifier.get_totals(state)
        Path(result_path).write_text(json.dumps({"success": success, "failure": failure}), encoding="utf-8")


def _write_main_book(config, tree: dict, running: bool, family: str) -> None:
    """@brief Write the run's main book from the views of every branch in the books, naming them in the log.

    @details
    The `[books]` line names the branches the run's books show and those
    left out with the reason (`tree_books.books_line`); the main book is
    written in the parent process (`tree_books.write_book`) while the
    incubator book's child writes the other one.

    @param config Visualizer configuration of the run.
    @param tree The run's folder (`run_dir`), its batches and the finishing tip (`tip`).
    @param running Whether the finishing tip's Lean kernel check is still running.
    @param family `main` or `shortcut`, naming the timing stage.
    @return None.
    """
    run_dir = Path(tree["run_dir"])
    with StageTimer(f"python.html.{family}", parent=f"python.finalization.{family}", batch=family):
        print(tree_books.books_line(tree_books.branch_states(run_dir, tree["batches"])))
        summary = tree_books.write_books(config, run_dir, tree["batches"], "main",
                                         running=tree["tip"] if running else None)
    print(f"[books] main books: {summary['chapters']} chapters across {len(summary['books'])} branch(es)")


def _process_incubator_worker(shortcut: bool = False) -> None:
    """@brief Arrange the incubator book once, in its own process.

    @details
    Runs the complete incubator processing (pruning, renaming and the book
    arrangement) on the raw incubator graph after the last batch. The runs
    between the incubator and main batches wrote only the theorem list
    (``process_proof_graphs.create_processed_theorem_list``). The graph lies
    below the process's output root (`output_folder`), the view of the run's
    path (`run_tree.replay`).

    @param shortcut Whether the graph is the shortcut's (timing names).
    @return None.
    @see _finish_full_graphs
    """
    family = "shortcut_incubator" if shortcut else "incubator"
    config = configuration_reader(batch_config_path("Visu"))
    with StageTimer(f"python.processed_graph.{family}", parent="python.finalization", batch=family):
        process_proof_graphs.create_processed_proof_graph(
            config, raw_dir=output_folder("incubator/raw_proof_graph"),
            proc_dir=output_folder("incubator/processed_proof_graph"),
            theorems_dir=output_folder("incubator/theorems"))


def _start_finalization_worker(prefix: str, statement: str, arguments: list[str]):
    """@brief Start one finalization step in its own Python process.

    @details
    The child runs ``statement`` with the result path and ``arguments`` as
    ``sys.argv[1:]``, inherits the environment (and with it the frame-timing
    ledger) and writes its output to a log retained under ``.debug/``.

    @param prefix File-name prefix of the retained log.
    @param statement Python statement the child executes.
    @param arguments Further string arguments after the result path.
    @return The running process, its open log file and its result path.
    @see _join_finalization_worker
    """
    worker_log = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=prefix, suffix=".log",
        dir=PROJECT_ROOT / ".debug", delete=False)
    result_path = Path(worker_log.name).with_suffix(".json")
    worker_environment = dict(os.environ)
    worker_environment["PYTHONIOENCODING"] = "utf-8"
    # The worker imports the pipeline's modules, which live in python/.
    worker_environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(PROJECT_ROOT / "python"), worker_environment.get("PYTHONPATH")]))
    process = subprocess.Popen([sys.executable, "-c", statement, str(result_path), *arguments],
                               cwd=PROJECT_ROOT, env=worker_environment,
                               stdout=worker_log, stderr=subprocess.STDOUT)
    return process, worker_log, result_path


def _join_finalization_worker(worker, label: str = "Incubator finalization") -> None:
    """@brief Wait for a finalization process, print its log and require success.

    @param worker The process, log file and result path of
           ``_start_finalization_worker``.
    @param label Human-readable worker name included in the failure assertion.
    @return None.
    @invariant A failed child asserts with its retained log's path.
    """
    process, worker_log, _ = worker
    return_code = process.wait()
    worker_log.close()
    print(Path(worker_log.name).read_text(encoding="utf-8"), end="")
    assert return_code == 0, f"{label} failed: {worker_log.name}"


def _verify_main_worker(result_path: str, proc_dir: str, shortcut: bool) -> None:
    """@brief Verify the main or shortcut processed proof graph in its own process.

    @details
    Runs ``verifier.run_verifier`` on ``proc_dir`` concurrently with main HTML
    book generation (``_write_main_book``), emits the standard verifier report
    to the worker's retained log, records ``python.verifier.<family>`` in the
    frame-timing ledger, and writes ``{"success": ..., "failure": ...}`` to
    ``result_path``.

    @param result_path JSON destination for the verifier success and failure totals.
    @param proc_dir Processed main proof-graph directory to verify.
    @param shortcut Whether the run is a shortcut run (heading and timing family name).
    @return None.
    @invariant ``proc_dir`` holds a completed processed proof graph before this worker starts.
    @see _finish_full_graphs, _join_finalization_worker
    """
    family = "shortcut" if shortcut else "main"
    title = "Shortcut " if shortcut else ""
    print(f"\n--- Running {title}Proof Graph Verifier ---")
    with StageTimer(f"python.verifier.{family}", parent=f"python.finalization.{family}", batch=family):
        state = verifier.run_verifier(proc_dir)
        verifier.print_report(state)
        success, failure = verifier.get_totals(state)
    Path(result_path).write_text(json.dumps({"success": success, "failure": failure}), encoding="utf-8")


def _finish_full_graphs(config, run_main: bool, run_incubator: bool, fresh_lean: bool = False, main_tags=None,
                        shortcut: bool = False, books: dict = None, html: bool = False,
                        lean_folder: str = lean_live.EXPORT_FOLDER, tree: dict = None) -> tuple[int, int]:
    """@brief Finish independent main and incubator outputs concurrently.

    @details
    A child arranges the incubator book while the parent processes the main
    graph; both sibling registries exist once the parent has joined it. A second
    child then writes the run's incubator book and verifies the incubator graph
    while the parent writes the Lean export, starts its kernel check in the
    background, and (when `html` enables the main book) spawns
    `_verify_main_worker` concurrently with writing the run's main book
    (`_write_main_book`), joins `_verify_main_worker`, and finally waits for
    the kernel check, whose failure fails the run. When `html` omits the main
    book, main verification stays in-process. The parent awaits and closes
    every started child and the kernel check on every exit path without
    masking a primary exception, and retains the child logs. Failed child
    execution asserts with its log.
    The graphs lie below the process's output root (`output_folder`), the
    view of the run's path (`_finalize_path`); the Lean export goes into the
    main book's folder `books` names, as `lean_folder`. The shortcut finishes
    its graphs the same way but exports no Lean: the connected Lean
    certificate is the full run's.  With `html` the finalization writes the
    run's books of the families `tree` names afterwards, from the views of
    every branch in the books (`tree_books.write_book`); the main book is
    written while this path's kernel check runs, and the incubator book's
    child starts even when this view processed no incubator graph.

    @param config Fixed visualization configuration for main output.
    @param run_main Whether the main graph is enabled.
    @param run_incubator Whether the incubator graph is enabled.
    @param fresh_lean Whether the Lean export removes Lake's build folder first.
    @param main_tags Actual main batches in run order, whose theorems and raw
           proof-graph folders the main book reads (`_theorems_folders`,
           `_raw_folders`); None uses canonical batch names and the output
           root's `theorems` and `raw_proof_graph` folders.
    @param shortcut Whether the graphs are the shortcut's (no Lean; headings and timing names).
    @param books The two books' folders (`run_tree.book_dirs`); None for the
           output root's `full_proof_graph` and `incubator/full_proof_graph`.
    @param html Whether the run's books are written (`tree` names the run).
    @param lean_folder The main graph's Lean export folder in the main book (`tree_books.lean_folder`).
    @param tree With `html`: the run's folder (`run_dir`), its batches, the finishing tip (`tip`) and the
           books to write (`families`).
    @return Combined verifier success and failure counts.
    @invariant Main HTML follows the Lean export and both processed registries;
               output trees and renderer state are separate.
    @see _process_incubator_worker, _finalize_incubator_worker, _verify_main_worker
    """
    if books is None:
        books = {"main": output_folder("full_proof_graph"), "incubator": output_folder("incubator/full_proof_graph")}
    assert not html or tree is not None, "the run's books need the run's tree"
    incubator_book = html and "incubator" in tree["families"]
    anchor_batches = None if main_tags is None else _anchor_batches(main_tags)
    batch_theorems_dirs = None if main_tags is None else _theorems_folders(main_tags)
    batch_raw_dirs = None if main_tags is None else _raw_folders(main_tags)
    main_proc = output_folder("processed_proof_graph")
    main_out = Path(books["main"])
    family = "shortcut" if shortcut else "main"
    title = "Shortcut " if shortcut else ""
    tree_flag = "1" if shortcut else "0"
    success = failure = 0
    with StageTimer("python.finalization", parent="python.pipeline"):
        processing = main_verifier = rendering = kernel = None
        try_succeeded = False
        try:
            if run_incubator:
                processing = _start_finalization_worker(
                    "incubator_processing_",
                    "import sys, run_modes; run_modes._process_incubator_worker(sys.argv[2] == '1')", [tree_flag])
            if run_main:
                print(f"\n--- Generating {title}Proof Graph ---")
                with StageTimer(f"python.processed_graph.{family}", parent="python.finalization", batch=family):
                    process_proof_graphs.create_processed_proof_graph(
                        config, raw_dir=output_folder("raw_proof_graph"), proc_dir=main_proc,
                        theorems_dir=output_folder("theorems"), anchor_batches=anchor_batches,
                        batch_theorems_dirs=batch_theorems_dirs, batch_raw_dirs=batch_raw_dirs)
            if processing is not None:
                worker, processing = processing, None
                _join_finalization_worker(worker)
            if run_incubator or incubator_book:
                handle, tree_path = tempfile.mkstemp(prefix="finalization_tree_", suffix=".json",
                                                     dir=PROJECT_ROOT / ".debug")
                with os.fdopen(handle, "w", encoding="utf-8") as output:
                    output.write(json.dumps(tree or {}))
                rendering = _start_finalization_worker(
                    "incubator_finalize_",
                    "import sys, run_modes; run_modes._finalize_incubator_worker("
                    "sys.argv[1], sys.argv[2] == '1', sys.argv[3] == '1', sys.argv[4], sys.argv[5] == '1')",
                    ["1" if run_incubator else "0", tree_flag, str(tree_path), "1" if incubator_book else "0"])
            if run_main:
                with StageTimer(f"python.finalization.{family}", parent="python.finalization", batch=family):
                    if shortcut:
                        lean_live.skip_export(main_out, "Development shortcut: run the full pipeline for Lean "
                                                        "certification.", lean_folder)
                    else:
                        with StageTimer("python.lean_export.main", parent="python.finalization.main", batch="main"):
                            export_dir = lean_live.write_main_export(main_proc, main_out,
                                                                     config_directory(),
                                                                     output_folder("GL_binaries"),
                                                                     fresh_lean=fresh_lean,
                                                                     anchor_batches=anchor_batches,
                                                                     folder=lean_folder)
                            if export_dir is not None:
                                kernel = lean_live.start_kernel_check(lean_live.find_lake(), export_dir)
                    if html and "main" in tree["families"]:
                        main_verifier = _start_finalization_worker(
                            "main_verifier_",
                            "import sys, run_modes; run_modes._verify_main_worker("
                            "sys.argv[1], sys.argv[2], sys.argv[3] == '1')",
                            [str(main_proc), tree_flag])
                        _write_main_book(config, tree, kernel is not None, family)
                        worker, main_verifier = main_verifier, None
                        _join_finalization_worker(worker, label="Main verifier finalization")
                        result = json.loads(worker[2].read_text(encoding="utf-8"))
                        assert set(result) == {"success", "failure"}
                        assert all(type(value) is int and value >= 0 for value in result.values())
                        success, failure = result["success"], result["failure"]
                    else:
                        print(f"\n--- Running {title}Proof Graph Verifier ---")
                        with StageTimer(f"python.verifier.{family}", parent=f"python.finalization.{family}",
                                        batch=family):
                            state = verifier.run_verifier(str(main_proc))
                            verifier.print_report(state)
                            success, failure = verifier.get_totals(state)
                    if kernel is not None:
                        check, kernel = kernel, None
                        with StageTimer("python.lean_kernel_wait.main", parent="python.finalization.main",
                                        batch="main"):
                            lean_live.finish_kernel_check(check)
            elif html and "main" in tree["families"]:
                _write_main_book(config, tree, False, family)
            try_succeeded = True
        finally:
            cleanup_error = None
            if kernel is not None:
                try:
                    lean_live.finish_kernel_check(kernel)
                except BaseException as exc:
                    if cleanup_error is None:
                        cleanup_error = exc
            for worker, label in ((processing, "Incubator finalization"),
                                  (main_verifier, "Main verifier finalization"),
                                  (rendering, "Incubator finalization")):
                if worker is not None:
                    try:
                        _join_finalization_worker(worker, label=label)
                    except BaseException as exc:
                        if cleanup_error is None:
                            cleanup_error = exc
            if try_succeeded and cleanup_error is not None:
                raise cleanup_error
        if rendering is not None:
            result = json.loads(rendering[2].read_text(encoding="utf-8"))
            assert set(result) == {"success", "failure"}
            assert all(type(value) is int and value >= 0 for value in result.values())
            success += result["success"]
            failure += result["failure"]
    return success, failure


def shortcut_run(*, batches: list, branch: str = None, named: str = None) -> int:
    """@brief Run a branch's last batches again in their own subfolders, from their precursors' subfolders.

    @details
    The shortcut belongs to one branch of the run's tree: the one ``main.py
    --branch`` names, or the only one (`run_tree.shortcut_branch`).  It runs
    the last batches of the branch's root path, as many as its tip's
    ``shortcut_batches`` chooses (`run_tree.shortcut_count`,
    `run_tree.replay_for_shortcut`, which also checks the batch the command
    names), exactly as the full run runs them (`_execute_steps`): each in its
    own subfolder of the run's folder, the process's output root, from the
    input its precursors compose, its conjectures prepared from its config
    and supplied conjectures as they are now.  Before anything changes, the
    subfolders of the batches before the first of them must be what the run
    builds now (`run_tree.shortcut_check`): each with its build record, built
    from the configs, supplied conjectures and MPLs the run compiles to now,
    after the batches before it as they are; otherwise it asserts with the
    reason.  The configs and supplied conjectures of the batches the
    shortcut runs may change freely (D-721).  Then the path's main graph
    and, when an incubator batch ran or no other branch in the books holds
    them (`tree_books.incubator_available`), its incubator graph are
    finished without Lean, and the run's books are written from every
    branch in them (`_finalize_path`).

    @param batches The run file's batches.
    @param branch The tip whose branch's shortcut runs, or None for the only branch.
    @param named The batch ``main.py --shortcut <batch>`` names, or None when it names none.
    @return The shortcut graphs' verifier failure count.
    @invariant The branch is a tip (named, or the only one), a named batch is one the shortcut runs, the first
               batch is a step of the pipeline, and the batches before it are current (asserted before anything
               changes).
    @see run_tree.shortcut_check
    """
    batches = list(batches)
    run_dir = output_directory().resolve()
    tip = run_tree.shortcut_branch(batches, branch)
    path = run_tree.root_path(batches, tip)
    schedule = batch_schedule(path)
    replayed = run_tree.replay_for_shortcut(path, run_tree.shortcut_count(batches, tip), named)
    precursors = run_tree.precursors(batches)
    _check_run_folders(path)
    verdict = run_tree.shortcut_check(run_dir, replayed[0], precursors[replayed[0]], config_directory())
    assert verdict["possible"], f"the shortcut cannot run: {verdict['reason']}"
    steps = _pipeline_steps(schedule)
    starts = [index for index, step in enumerate(steps) if step["kind"] == "batch" and step["tag"] == replayed[0]]
    assert starts, f"the shortcut's first batch {replayed[0]} does not run in this pipeline"
    steps = steps[starts[0]:]
    ran = [step["tag"] for step in steps if step["kind"] == "batch"]
    tag = "+".join(replayed)

    # Every batch the shortcut runs reads its supplied conjectures, which the
    # native compiler checks first.
    with StageTimer("python.supplied_check", parent="python.pipeline", batch=tag):
        check_supplied_batches(ran)
    _execute_steps(steps, run_dir, precursors, shortcut=True)

    # The branch's graphs: the main graph always, the incubator graph when an
    # incubator batch ran again or no other branch in the books holds it; then
    # the run's books from every branch in them. A family whose batches proved
    # without history has no book and no verifier check, and the shortcut says
    # so instead of a verified picture.
    incubators = [t for stage in schedule if stage["kind"] == "group" for t in stage["incubators"]]
    mains = main_batches(schedule)
    replayed_incubator = bool(set(ran) & set(incubators))
    main_history = family_tracks_history(mains)
    incubator_kept = family_tracks_history(incubators)
    incubator_history = incubator_kept and bool(incubators) and (
        replayed_incubator or not tree_books.incubator_available(run_dir, batches, tip))
    skipped = [family for family, replayed_family, kept in (("main", True, main_history),
                                                            ("incubator", replayed_incubator, incubator_kept))
               if replayed_family and not kept]
    for family in skipped:
        print(f"\n--- No proof book or verifier for the shortcut's {family} graph: its batches proved without "
              f"history (trackHistory off) ---")
    families = tuple(family for family, kept in (("main", main_history), ("incubator", incubator_kept)) if kept)
    success_count, failure_count = _finalize_path(run_dir, path, main_history, incubator_history,
                                                  main_tags=mains, batches=batches, shortcut=True,
                                                  book_families=families)
    if failure_count:
        print(_verification_totals("Shortcut", success_count, failure_count))
    elif len(skipped) < 1 + int(replayed_incubator):
        print(_verified_art(success_count))
    return failure_count
