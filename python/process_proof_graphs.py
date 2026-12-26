# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.


import json
import re
import shutil
from pathlib import Path
from functools import cache

from configuration_reader import configuration_reader, output_folder
import expression_utils
import preferred_names
import run_tree
from expression_utils import replace_keys_in_string
from proof_convergence import process_to_fixed_point
from proof_export.corpora import INCUBATOR_ANCHORS
from proof_export.mpl import Atom, Conjunction, Implication, Negation, parse_mpl, to_mpl
from proof_hierarchy import cite_case_facts_locally, localize_case_derivations, order_main_hierarchies
from visu_helpers import read_shared_definition_registry

# Assume the project root is the folder containing this file
PROJECT_ROOT = Path(__file__).resolve().parent.parent


_ALL_ARGS_RE = re.compile(r'(?<=[\[,])([^,\[\]]+)(?=[\],])')
_REC_DIGITS_RE = re.compile(r"rec\d+")
_DIGITS_RE = re.compile(r'\d+')
_ANCHOR_EXPR_RE = re.compile(r'\(Anchor([A-Za-z0-9_]+)\[(.*?)\]\)')
_ANCHOR_HEAD_RE = re.compile(r'\(Anchor([A-Za-z0-9_]+)\[')
_V_LOWER_RE = re.compile(r"v\d+")
_V_UPPER_RE = re.compile(r"V\d+")
_I_DIGIT_RE = re.compile(r'^i(\d+)$')


def get_all_args(expr: str) -> list[str]:
    """Extracts all arguments from an expression."""
    if not expr or "[" not in expr:
        return []
    return list(dict.fromkeys(_ALL_ARGS_RE.findall(expr)))


# Matches a single non-meta sub-expression of the form (opname[a1,a2,...]).
# Skips '&' and '>' meta-shapes (their first char isn't a letter).
_OP_SUBEXPR_RE = re.compile(r'\(([A-Za-z][A-Za-z0-9_]*)\[([^\[\]]+)\]\)')


def classify_args_by_defset(expr: str, config) -> dict[str, str]:
    """For every arg in expr, infer 'digit' / 'set' / 'unknown' from the
    operator + position context.

    Walks every (opName[args]) sub-expression, looks up
    config[opName].definition_sets[1-based position]. The defset text is
    something like '(1)' (digit / element of N) or 'P(...)' (set / power
    set of something). Anchor* sub-expressions are skipped — their args
    are concrete pre-renamed names handled by the anchor-mapping step.

    First-observed-type wins per arg. Cross-type usage is silently tolerated
    (a raw bound-variable index can legitimately appear in different
    implication scopes within the same chapter and end up in slots of
    incompatible defset; the per-chapter merge in create_processed_proof_graph
    treats this as "first wins" because there is no globally-correct case
    for a variable used both ways and the rendering is purely visual).

    Returns: {arg: 'digit' | 'set' | 'unknown'}.
    """
    if not expr:
        return {}
    out: dict[str, str] = {}
    for m in _OP_SUBEXPR_RE.finditer(expr):
        op_name = m.group(1)
        if op_name.startswith("Anchor"):
            continue
        if op_name not in config:
            continue
        defsets = config[op_name].definition_sets  # {pos_str: (text, _, _)}
        op_args = [a.strip() for a in m.group(2).split(",")]
        for idx, arg in enumerate(op_args):
            pos_key = str(idx + 1)
            if pos_key not in defsets:
                continue
            defset_text = defsets[pos_key][0]
            if defset_text == "(1)":
                tag = "digit"
            elif defset_text.startswith("P("):
                tag = "set"
            else:
                tag = "unknown"
            prior = out.get(arg)
            if prior is None or prior == "unknown":
                out[arg] = tag
            # else: prior in {'digit','set'} and (tag in {'digit','set','unknown'})
            # — keep prior. First-observed wins, including across digit/set
            # conflicts. See docstring.
    return out


def _mint_typed_var(arg: str, arg_type: dict[str, str], counters: dict[str, int]) -> str:
    """Pick the case (v / V) based on arg_type and bump the matching counter.

    counters is a mutable dict with keys 'digit' and 'set'; both start at 1.
    'unknown' falls back to 'digit' (lowercase v) since most undeducible
    args turn out to be digits in practice.

    Recursion-variable preservation: `rec` (and `rec<N>` for nested
    inductions) is the prover's free recursion-step variable and must
    not be renamed — it is the conceptual placeholder for "the
    predecessor witness" in induction-step rows (e.g. `(in2[rec, v1, s])`).
    Renaming it to a generic `v<N>` loses the visual cue that the row
    is the induction-step hypothesis. Counters are not bumped for
    preserved names.
    """
    if arg == "rec" or _REC_DIGITS_RE.fullmatch(arg):
        return arg
    tag = arg_type.get(arg, "unknown")
    if tag == "set":
        name = f"V{counters['set']}"
        counters["set"] += 1
    else:
        name = f"v{counters['digit']}"
        counters["digit"] += 1
    return name


def w_rename_impl_local(raw_cell: str, current_cell: str, config) -> str:
    """Per-cell rename of bound vars whose RAW form is `\\d+` to w<N> /
    W<N>. Bvars whose raw form is anything else (`repl_lev_*`,
    `it_0_lev_*`, …) keep their Pass-1 v/V name with the chapter-
    global counter.

    Walks `raw_cell` and `current_cell` in parallel through their
    non-anchor `(>[bvars]…)` brackets. For each bvar position, if the
    RAW bvar matches `^\\d+$`, the corresponding current bvar (a
    v-name) gets w-renamed; otherwise it stays.

    Counter resets per cell-call (so context is local to one
    implication tree). Within a call the counter is monotonic — same
    raw `\\d+` appearing in two nested `>[…]` of the same cell maps
    to the same w-name (preserves shadow when the prover wrote it).
    """
    if '(>[' not in current_cell:
        return current_cell

    raw_lists = _collect_non_anchor_bvar_lists(raw_cell)
    cur_lists = _collect_non_anchor_bvar_lists(current_cell)

    if len(raw_lists) != len(cur_lists):
        return current_cell

    arg_types = classify_args_by_defset(current_cell, config)
    digit_n = 1
    set_n = 1
    rmap: dict[str, str] = {}
    for raw_bvars, cur_bvars in zip(raw_lists, cur_lists):
        if len(raw_bvars) != len(cur_bvars):
            continue
        for rb, cb_name in zip(raw_bvars, cur_bvars):
            if not _DIGITS_RE.fullmatch(rb):
                continue
            if cb_name in rmap:
                continue
            t = arg_types.get(cb_name, 'unknown')
            if t == 'set':
                rmap[cb_name] = f'W{set_n}'
                set_n += 1
            else:
                rmap[cb_name] = f'w{digit_n}'
                digit_n += 1

    if not rmap:
        return current_cell
    return replace_keys_in_string(current_cell, rmap)


def _collect_non_anchor_bvar_lists(cell: str) -> list[list[str]]:
    """Walk `cell` and return the bvar list of every non-anchor
    `(>[bvars]…)` in order of appearance (skips anchor implications)."""
    out: list[list[str]] = []
    i = 0
    while i < len(cell):
        if cell.startswith('(>[', i):
            cb = cell.find(']', i + 3)
            if cb < 0:
                i += 1
                continue
            impl_end = _find_matching_paren(cell, i)
            if impl_end < 0:
                i += 1
                continue
            inner = cell[cb + 1:impl_end]
            if not inner.startswith('(Anchor'):
                bvars = [v.strip() for v in cell[i + 3:cb].split(',') if v.strip()]
                out.append(bvars)
            i = cb + 1
        else:
            i += 1
    return out


_VW_SWAP_PATTERN = re.compile(r'(?<=[\[,])([vV])(\d+)(?=[\],])')


def _v_to_w_in_theorem_citation(expr: str) -> str:
    """Case-preserving v->w / V->W swap on every [vV]\\d+ token at argument
    positions of `expr`. Caller must guarantee `expr` is a theorem-anchor
    implication being cited, or the head of a `multiplied from` row (an
    instance of the theorem it cites) — never the chapter's own HEAD claim,
    never the global theorem registry.

    Anchor slot names (N, i0, s, +, *, i1, i2, id, ...) never match
    [vV]\\d+, so they are left alone. `<digit>_copy` forms (e.g. `v1_copy`)
    are also left alone — the lookahead requires `,` or `]` immediately
    after the digits, which `_copy` violates.

    Counterpart: verifier.py defines _revert_w_to_v_in_theorem_citation as
    the symmetric inverse, used at every chapter-cell-to-registry lookup
    site so the chapter's w/W form maps back to the registry's v/V form
    by exact string equality.
    """
    return _VW_SWAP_PATTERN.sub(
        lambda m: ('w' if m.group(1) == 'v' else 'W') + m.group(2),
        expr,
    )


def get_anchor_mapping_from_expr(expr_str: str, config: configuration_reader) -> dict:
    """Finds Anchor in theorem string and maps its args to config's short_mpl_raw."""
    repl_map = {}
    if not expr_str:
        return repl_map

    for match in _ANCHOR_EXPR_RE.finditer(expr_str):
        anchor_name = "Anchor" + match.group(1)
        stack_args = get_all_args(match.group(0))

        if anchor_name in config:
            short_mpl_raw = config[anchor_name].short_mpl_raw
            config_args = get_all_args(short_mpl_raw)
            for s_arg, c_arg in zip(stack_args, config_args):
                if s_arg not in repl_map:
                    repl_map[s_arg] = c_arg

    return repl_map


def _find_matching_paren(expr: str, start: int) -> int:
    """Return the index of the ')' matching '(' at position *start*."""
    depth = 0
    for i in range(start, len(expr)):
        if expr[i] == '(':
            depth += 1
        elif expr[i] == ')':
            depth -= 1
            if depth == 0:
                return i
    return -1


def disintegrate_implication_full(expr: str) -> tuple[list[str], str]:
    """Peel implication layers and return (premises, head)."""
    premises: list[str] = []

    while expr.startswith('(>['):
        try:
            bracket_close = expr.index(']', 3)
        except ValueError:
            break

        premise_start = bracket_close + 1
        if premise_start >= len(expr) or expr[premise_start] != '(':
            break

        premise_end = _find_matching_paren(expr, premise_start)
        if premise_end < 0:
            break

        body_start = premise_end + 1
        if body_start >= len(expr) or expr[body_start] != '(':
            break

        body_end = _find_matching_paren(expr, body_start)
        if body_end < 0:
            break

        premises.append(expr[premise_start:premise_end + 1])
        expr = expr[body_start:body_end + 1]

    return premises, expr


def is_theorem_anchor_implication(expr: str) -> bool:
    """True only for theorem implications whose first premise is an Anchor expression."""
    if not expr or not expr.startswith("(>["):
        return False
    bracket_close = expr.find("]", 3)
    if bracket_close < 0:
        return False
    premise_start = bracket_close + 1
    if not expr.startswith("(Anchor", premise_start):
        return False
    premise_end = _find_matching_paren(expr, premise_start)
    if premise_end < 0:
        return False
    body_start = premise_end + 1
    if body_start >= len(expr) or expr[body_start] != "(":
        return False
    return _find_matching_paren(expr, body_start) >= 0


def rename_external_theorem(raw_expr: str, config) -> str:
    """Rename a raw external-theorem expression to v/V form using the
    visualizer config's anchor definitions.

    Externals are theorems pulled in from a sibling batch (e.g. an incubator
    chapter cites a Peano-batch theorem). They arrive in *raw numeric* form
    where every argument is a digit-string placeholder
    (`(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(>[7](in[7,1])(=[7,2])))`). To
    render them consistently with internally-proven theorems and to keep
    HTML cross-citation matching robust, we rename:

    - **Anchor-slot positions** (positions 1..arity of the first premise's
      Anchor expression) get the anchor's canonical slot names from
      `config[anchor_name].short_mpl_raw` — e.g. `1->N, 2->i0, 3->s,
      4->+, 5->*, 6->i1` for AnchorPeano.
    - **Non-anchor bound variables** (the inner `>[...]` binders' names)
      get typed names via `_mint_typed_var` — `v1, v2, ...` for digit-
      typed positions, `V1, V2, ...` for set-typed. The case-preserving
      v->w/V->W swap in iteration 5 of `create_processed_proof_graph`
      then converts these to `w<N>/W<N>` for citation form, matching how
      internal-theorem citations are emitted.

    Returns the renamed expression. If the expression is not a theorem-
    anchor implication, has no recognizable external anchor, or the anchor
    is not declared in `config.external_anchors`, returns the input
    unchanged so the caller's downstream fallback (chapter-local repl_map)
    still applies.

    See ConfigVisu.json's `external_anchors` field. Default behaviour when
    the field is empty (no externals declared): no-op.
    """
    if not is_theorem_anchor_implication(raw_expr):
        return raw_expr

    premises, _ = disintegrate_implication_full(raw_expr)
    if not premises:
        return raw_expr

    anchor_match = _ANCHOR_HEAD_RE.match(premises[0])
    if not anchor_match:
        return raw_expr
    anchor_name = "Anchor" + anchor_match.group(1)

    declared = list(getattr(config, "external_anchors", []) or [])
    if anchor_name not in declared:
        return raw_expr
    if anchor_name not in config:
        return raw_expr

    anchor_short_mpl = config[anchor_name].short_mpl_raw
    anchor_slot_names = get_all_args(anchor_short_mpl)
    raw_anchor_args = get_all_args(premises[0])

    repl_map: dict[str, str] = {}
    for raw_arg, slot_name in zip(raw_anchor_args, anchor_slot_names):
        repl_map.setdefault(raw_arg, slot_name)

    arg_types = classify_args_by_defset(raw_expr, config)
    counters = {"digit": 1, "set": 1}
    for a in get_all_args(raw_expr):
        if a not in repl_map:
            repl_map[a] = _mint_typed_var(a, arg_types, counters)

    return replace_keys_in_string(raw_expr, repl_map)


def theorem_rename_map(raw_expr: str, config) -> dict[str, str]:
    """
    @brief Map every token of one closed theorem expression to its
    theorem-local display name.
    @details
    Anchor slots take the anchor's configured names
    (`get_anchor_mapping_from_expr`); every other token, in order of first
    appearance, takes a typed name from `_mint_typed_var` (`v<N>` for a
    number, `V<N>` for a set or relation, counted separately). The map
    depends on the expression alone. It names the global theorem list, and a
    chapter cell holding a theorem implication that is not in that list
    verbatim — for example a compact implication's canonical reconstruction of
    a proved theorem in a different variable numbering. Such a theorem binds
    all its variables, so the chapter's own map, whose names belong to the
    chapter's variables, never applies to it.
    @param raw_expr Raw closed theorem expression (anchor implication).
    @param config Configuration reader with anchors and definition sets.
    @return Token-to-name replacement map for `replace_keys_in_string`.
    """

    repl_map = get_anchor_mapping_from_expr(raw_expr, config)
    arg_types = classify_args_by_defset(raw_expr, config)
    counters = {"digit": 1, "set": 1}
    for a in get_all_args(raw_expr):
        if a not in repl_map:
            repl_map[a] = _mint_typed_var(a, arg_types, counters)
    return repl_map


def strip_anchor_vars_from_outer_implication(expr: str) -> str:
    """For anchored theorem implications, clear the outer >[...] binder list."""
    if not is_theorem_anchor_implication(expr):
        return expr

    try:
        bracket_close = expr.index(']', 3)
    except ValueError:
        return expr

    return '(>[]' + expr[bracket_close + 1:]


def normalize_anchor_implications(raw_theorems, raw_stacks):
    """No-op: anchor implications are kept with their original >[...] binder lists."""
    return raw_theorems, raw_stacks


def _build_fname_list(theorems):
    """
    Given a list of theorem entries [expr, method, var, ...],
    return a parallel list of (fname_list) for each entry: the chapter files
    the native writer (`proof_graph_writer.cpp`) names for it in list order.
    A method the writer does not know gets one chapter `<n>_unknown.txt`, as
    the writer writes it.
    """
    result = []
    idx = 0
    for parts in theorems:
        method = parts[1].lower() if len(parts) > 1 else ""
        if method in ("induction", "strong induction"):
            fnames = [
                f"{idx}_induction_typing.txt",
                f"{idx + 1}_check_zero.txt",
                f"{idx + 2}_check_induction_condition.txt",
            ]
            idx += 3
        elif method == "single chapter proof":
            fnames = [f"{idx}_single_chapter_proof.txt"]
            idx += 1
        elif method == "debug":
            fnames = [f"{idx}_debug.txt"]
            idx += 1
        elif method == "reformulated statement":
            fnames = [f"{idx}_reformulated_statement.txt"]
            idx += 1
        elif method == "incubator back reformulation":
            fnames = [f"{idx}_back_reformulated_statement.txt"]
            idx += 1
        elif method == "or theorem":
            fnames = [f"{idx}_or_theorem.txt"]
            idx += 1
        elif method == "or elimination":
            fnames = [f"{idx}_or_elimination.txt"]
            idx += 1
        elif method == "proved not broadcast":
            fnames = [f"{idx}_proved_not_broadcast.txt"]
            idx += 1
        else:
            fnames = [f"{idx}_unknown.txt"]
            idx += 1
        result.append(fnames)
    return result


def _folder_lines(folders, name, *, required):
    """
    @brief The lines one list file holds across theorems folders.

    @details Reads the file `name` in each folder, in the given order, and
    collects its non-empty lines, stripped. The view of a run's path writes
    every list a theorems folder holds before it applies the batches' outputs
    (`run_tree.replay`), so a required file that is missing asserts. A folder without a file that is not required adds
    none: a graph processed outside a run has no compiled list, and the exe
    writes the compiled twins of the externals only for a batch that has
    externals.

    @param folders The theorems folders, in run order.
    @param name The list file's name, such as `compiled_theorems.txt`.
    @param required Whether every folder holds the file (a run's folders).
    @return The set of the lines of all the folders' files.
    @invariant A required file exists in every folder (asserted).
    @see _prune_proof_graph, _graph_externals
    """
    lines = set()
    for folder in folders:
        path = folder / name
        assert not required or path.is_file(), f"the run folder {folder} has no {name}"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        lines.add(line)
    return lines


def _graph_externals(theorems_dirs, *, required, twins):
    """
    @brief The external theorems of a graph whose batches keep several theorems folders.

    @details A folder's externals (`compressed_external_theorems.txt`, and with
    `twins` the exe's compiled twins `precompiled_external_theorems.txt`) are
    the theorems its batches were given, not proved. A theorem another folder of
    the graph lists as compiled is proved in the graph, so it is no external:
    each folder's externals minus the other folders' compiled lists. A single
    folder keeps all its externals. Two folders that each list a theorem the
    other compiles as external make the graph prove what it assumes, which
    asserts.

    @param theorems_dirs The graph's theorems folders, in run order.
    @param required Whether every folder holds its compiled list and externals
           (a run's folders, `_folder_lines`).
    @param twins Whether the compiled twins count as externals too.
    @return The graph's external theorems.
    @invariant No two folders list each other's compiled theorems as external
               (asserted).
    @see _prune_proof_graph, _prepare_processed_graph
    """
    compiled = [_folder_lines([folder], "compiled_theorems.txt", required=required) for folder in theorems_dirs]
    listed = [_folder_lines([folder], "compressed_external_theorems.txt", required=required)
              | (_folder_lines([folder], "precompiled_external_theorems.txt", required=False) if twins else set())
              for folder in theorems_dirs]
    for i in range(len(theorems_dirs)):
        for j in range(i + 1, len(theorems_dirs)):
            assert not (listed[i] & compiled[j] and listed[j] & compiled[i]), (
                f"the theorems folders {theorems_dirs[i]} and {theorems_dirs[j]} each list a theorem the other "
                f"proves as external")
    externals = set()
    for i, folder_externals in enumerate(listed):
        others = set().union(*(compiled[j] for j in range(len(theorems_dirs)) if j != i))
        externals |= folder_externals - others
    return externals


def _load_raw_graph(raw_dirs, *, required):
    """
    @brief Load the raw theorem list, chapters and batch attribution of a graph from its raw proof-graph folders.

    @details A raw folder holds its theorem list (`global_theorem_list.txt`)
    and the chapters of its theorems, named in list order by
    `_build_fname_list`. A view's raw folder also holds which batch of the
    path added which rows of its list (`run_tree.write_raw_batches`): then
    every theorem row has its batch. One folder is read as it lies. Several
    folders (main batches with raw folders of their own) are joined: with
    the batch attribution, row by row in path order of the batches that
    added them, so each batch's rows follow its precursors' (a batch's
    section, `write_batch_sections`); without it, in the order of each
    folder's first batch (`run_modes._raw_folders`), a folder shared by
    batches that are not neighbours in the run joining once, at its first
    batch, with all its rows. Every chapter takes the name its theorem's
    position in the joined list gives, so the joined chapters pair with the
    joined list as one folder's do. A chapter file that no theorem of its
    folder's list names cannot be placed, which asserts. Every batch of a
    run writes its folder's theorem list, and the view of a run's path
    writes the attribution beside it, so a run folder without either
    asserts; a folder read outside a run without a list adds no theorem.

    @param raw_dirs The graph's raw proof-graph folders, in the order of each
           folder's first batch.
    @param required Whether every folder holds its theorem list and batch
           attribution (a run's folders).
    @return The raw theorem rows, the raw chapters by file name, and the
            attribution: None without one, else a dict `rows` (the batch of
            every theorem row) and `batches` (every batch the folders name,
            in path order, as pairs of name and build-record id).
    @invariant With several folders, every chapter file belongs to a theorem
               of its folder's list (asserted); a required theorem list and
               attribution exist, the attribution covers every line of its
               list, and the folders have it all or none (asserted).
    @see _prepare_processed_graph
    """
    folders = []
    for raw_dir in raw_dirs:
        theorems, owners = [], []
        global_list_path = raw_dir / "global_theorem_list.txt"
        assert not required or global_list_path.is_file(), (
            f"the run's raw proof-graph folder {raw_dir} has no global_theorem_list.txt")
        runs = run_tree.read_raw_batches(raw_dir)
        assert not required or runs is not None, (
            f"the run's raw proof-graph folder {raw_dir} has no {run_tree.RAW_BATCHES}")
        lines = []
        if global_list_path.exists():
            with open(global_list_path, "r", encoding="utf-8") as f:
                lines = [line.rstrip("\n\r").split("\t") for line in f]
        line_owners = None
        if runs is not None:
            line_owners = [run for run in runs for _ in range(run["rows"])]
            assert len(line_owners) == len(lines), (
                f"{raw_dir}: the batches added {len(line_owners)} rows, its list holds {len(lines)}")
        for index, parts in enumerate(lines):
            if len(parts) >= 3:
                theorems.append(parts)
                owners.append(None if line_owners is None else line_owners[index])
        stacks = {}
        for file in raw_dir.glob("*.txt"):
            if file.name in ("global_theorem_list.txt",):
                continue
            stack = []
            with open(file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n\r")
                    stack.append(line.split("\t") if line else [])
            stacks[file.name] = stack
        folders.append((raw_dir, theorems, stacks, runs, owners))
    attributed = {runs is not None for _dir, _theorems, _stacks, runs, _owners in folders}
    assert len(attributed) <= 1, "some raw folders of the graph have a batch attribution, others none"
    attribution = None
    if attributed == {True}:
        runs = sorted((run for folder in folders for run in folder[3]), key=lambda run: run["position"])
        assert len({run["batch"] for run in runs}) == len(runs), "a batch adds rows to two raw folders"
        attribution = {"batches": [(run["batch"], run["id"]) for run in runs]}
    if len(folders) == 1:
        raw_dir, theorems, stacks, _runs, owners = folders[0]
        if attribution is not None:
            attribution["rows"] = [owner["batch"] for owner in owners]
        return theorems, stacks, attribution
    # Each row: its folder and its position in that folder's list; with the attribution, in path order.
    order = [(index, row) for index, folder in enumerate(folders) for row in range(len(folder[1]))]
    if attribution is not None:
        order.sort(key=lambda item: folders[item[0]][4][item[1]]["position"])
        attribution["rows"] = [folders[index][4][row]["batch"] for index, row in order]
    own_names = [_build_fname_list(folder[1]) for folder in folders]
    for (raw_dir, _theorems, stacks, _runs, _owners), names in zip(folders, own_names):
        placed = {name for row_names in names for name in row_names}
        assert set(stacks) <= placed, (
            f"{raw_dir}: chapter files no theorem of its list names: {sorted(set(stacks) - placed)}")
    joined = [folders[index][1][row] for index, row in order]
    raw_stacks = {}
    for (index, row), new_names in zip(order, _build_fname_list(joined)):
        stacks = folders[index][2]
        for name, new_name in zip(own_names[index][row], new_names):
            if name in stacks:
                raw_stacks[new_name] = stacks[name]
    return joined, raw_stacks, attribution


def _prune_proof_graph(raw_theorems, raw_stacks, theorems_dirs, required):
    """
    @brief Keep the theorems the graph's compiled lists need, without its externals.

    @details The kept theorems are those the compiled theorem lists
    (`compiled_theorems.txt`) of the graph's theorems folders name: for the
    main graph the folders of the run's main batches, for any other graph the
    folder beside its raw proof-graph folder (`_prepare_processed_graph`). A
    breadth-first walk adds every raw theorem a kept theorem's chapters cite,
    a reformulated statement's source and an or-elimination's variant
    citation included. The graph's externals (`_graph_externals`) are
    imported, not proved here, and leave the graph. When no compiled list
    names a raw theorem, the graph stays whole. The chapters of the remaining
    theorems are renumbered.

    @param raw_theorems Raw theorem rows: expression, method, variable field.
    @param raw_stacks Raw chapters by file name.
    @param theorems_dirs The graph's theorems folders, in run order.
    @param required Whether every folder holds its lists (a run's folders).
    @return The remaining theorem rows and their chapters under their new
            file names.
    @see _folder_lines, _graph_externals
    """
    essential = _folder_lines(theorems_dirs, "compiled_theorems.txt", required=required)
    if not essential:
        return raw_theorems, raw_stacks

    all_thm_exprs = set(t[0] for t in raw_theorems)

    # Map each theorem → its old stack filenames
    fname_lists = _build_fname_list(raw_theorems)
    expr_to_old_fnames: dict[str, list[str]] = {}
    for i, parts in enumerate(raw_theorems):
        expr_to_old_fnames.setdefault(parts[0], []).extend(fname_lists[i])

    # Precompute var-field deps (reformulated → source theorem)
    var_deps: dict[str, set[str]] = {}
    for parts in raw_theorems:
        expr = parts[0]
        method = parts[1].lower() if len(parts) > 1 else ""
        var_field = parts[2] if len(parts) > 2 else ""
        if method == "reformulated statement" and var_field in all_thm_exprs:
            var_deps.setdefault(expr, set()).add(var_field)
        # An or-elimination row depends on its variant citation by contract
        # (its other citations sit in the chapter cells and are collected by
        # get_deps' exact-match scan like any raw theorem expression).
        if method == "or elimination" and var_field in all_thm_exprs:
            var_deps.setdefault(expr, set()).add(var_field)

    # ---- Collect dependencies from proof stacks (exact match) ----
    def get_deps(expr):
        deps = set()
        for fname in expr_to_old_fnames.get(expr, []):
            for row in raw_stacks.get(fname, []):
                for cell in row:
                    if cell in all_thm_exprs:
                        deps.add(cell)
        # Var-field deps
        deps.update(var_deps.get(expr, set()))
        deps.discard(expr)
        return deps

    # ---- BFS from essential theorems ----
    needed = set()
    queue = list(essential & all_thm_exprs)
    if not queue:
        return raw_theorems, raw_stacks
    visited = set(queue)
    while queue:
        thm = queue.pop(0)
        needed.add(thm)
        for dep in get_deps(thm):
            if dep not in visited:
                visited.add(dep)
                queue.append(dep)

    # ---- Remove external theorems (imported, not proved here) ----
    external_theorems = _graph_externals(theorems_dirs, required=required, twins=False)
    if external_theorems:
        to_remove = external_theorems & all_thm_exprs
        needed -= to_remove

    # ---- Filter theorems and re-index stack files ----
    filtered_theorems = [t for t in raw_theorems if t[0] in needed]
    new_fname_lists = _build_fname_list(filtered_theorems)

    filtered_stacks = {}
    for i, parts in enumerate(filtered_theorems):
        old_fnames = expr_to_old_fnames.get(parts[0], [])
        new_fnames = new_fname_lists[i]
        for old_fn, new_fn in zip(old_fnames, new_fnames):
            if old_fn in raw_stacks:
                filtered_stacks[new_fn] = raw_stacks[old_fn]

    removed = len(raw_theorems) - len(filtered_theorems)
    print(f"Proof graph pruning: kept {len(filtered_theorems)}, removed {removed} unused theorems.")
    return filtered_theorems, filtered_stacks


SCOPE_BOUNDARY = "_boundary_"
INDUCTION_SCOPE_PREFIX = "is_"
INT_SCOPE_PREFIX = "int_scope_"
IF_SCOPE_PREFIX = "if_"
# Payload prefixes of the prover's search fences the processed graph deletes:
# induction scopes (D-519), int scopes
# (D-578) and the `_if_` scopes of induction hypothesis firings
# (D-723).
STRIPPED_SCOPE_PREFIXES = (INDUCTION_SCOPE_PREFIX, INT_SCOPE_PREFIX, IF_SCOPE_PREFIX)
# Raw-only tags that hand a statement from such a scope to an enclosing one.
SCOPE_EXIT_TAGS = ("induction scope", "int scope")
IDENTITY_TAGS = ("zoom in",) + SCOPE_EXIT_TAGS


def strip_induction_scope_segments(scope: str) -> str:
    """
    @brief Delete every induction-scope, int-scope and `_if_`-scope segment
    from one validity name.

    @details An induction scope `<parent>_boundary_is_<chain>_<names>` is the
    prover's search fence around one admission of an induction hypothesis; it
    carries no assumption (D-519). An int scope
    `<parent>_boundary_int_scope_<premise>_<witness>` is the fence around one
    premise-bound integration (D-578) and carries no
    assumption either. An `_if_` scope `<parent>_boundary_if_<premises>` holds
    the head of one induction hypothesis firing at its parent and what follows
    from it (D-723); it carries no
    assumption either. The processed graph shows the rows of all three at the
    nearest enclosing scope. The name is split at `_boundary_` (no payload
    contains it, I-139); every segment whose payload starts with `is_`,
    `int_scope_` or `if_` is removed and every other segment keeps its place,
    so an OR branch or subproof opened inside such a scope moves up with it.

    @param scope A validity name `main(_boundary_<payload>)*`.
    @return The name without induction-scope, int-scope and `_if_`-scope
            segments.
    @invariant Pure; a name without such segments is returned unchanged.
    @see strip_induction_scopes
    """
    parts = scope.split(SCOPE_BOUNDARY)
    kept = [parts[0]] + [part for part in parts[1:]
                         if not part.startswith(STRIPPED_SCOPE_PREFIXES)]
    return SCOPE_BOUNDARY.join(kept)


def _chapter_scope_cells(row):
    """
    @brief List the positions of a chapter row's validity names.

    @details A row is `expression, validity, tag, (dependency, validity)*`:
    its own validity sits at position 1 and each dependency's at an even
    position from 4 on.

    @param row One chapter row (a list of cells).
    @return The positions holding validity names.
    """
    positions = [1] if len(row) >= 2 else []
    positions.extend(range(4, len(row), 2))
    return positions


def _reachable_rows(rows, keys):
    """
    @brief Find the rows a chapter's goal row reaches through its citations.

    @details Starts at the first non-empty row and follows each dependency
    `(expression, validity)` cell to the row with that key, depth first.

    @param rows Chapter rows; empty rows are skipped.
    @param keys The key of each row, `None` for an empty or removed row.
    @return The set of reached row positions.
    """
    by_key = {}
    for index, key in enumerate(keys):
        if key is not None and key not in by_key:
            by_key[key] = index
    start = next((i for i, key in enumerate(keys) if key is not None), None)
    reached = set()
    if start is None:
        return reached
    pending = [start]
    while pending:
        index = pending.pop()
        if index in reached:
            continue
        reached.add(index)
        row = rows[index]
        for j in range(3, len(row) - 1, 2):
            target = by_key.get((row[j], row[j + 1]))
            if target is not None and target not in reached:
                pending.append(target)
    return reached


def _postorder_citation_ranks(rows, keys):
    """
    @brief Compute bottom-up postorder citation ranks for chapter rows.

    @details Walks the chapter's dependency graph iteratively from each
    canonical row in file order, visiting cited dependencies left to right,
    and assigns strictly increasing integer ranks as rows finish. In an
    acyclic chapter, every cited dependency finishes before the row that
    cites it (`ranks[dep] < ranks[row]`). Uses an explicit frame stack so
    long chapters require no recursion.

    @param rows Chapter rows; empty rows are skipped.
    @param keys Parallel sequence of `(statement, scope)` keys or `None`.
    @return Dict mapping each canonical row index in `keys` to its
            non-negative integer postorder rank.
    @invariant Every canonical row index receives a unique rank in
               `0 .. len(by_key) - 1`; if the graph is acyclic, every
               citation edge `(u -> v)` satisfies `ranks[v] < ranks[u]`.
    @see strip_induction_scopes, _has_citation_cycle.
    """
    by_key = {}
    for i, key in enumerate(keys):
        if key is not None:
            by_key.setdefault(key, i)
    state = {}
    ranks = {}
    next_rank = 0
    for root in by_key.values():
        if root in state:
            continue
        state[root] = 1
        frames = [(root, 3)]
        while frames:
            i, j = frames[-1]
            row = rows[i]
            if j >= len(row) - 1:
                state[i] = 2
                ranks[i] = next_rank
                next_rank += 1
                frames.pop()
                continue
            frames[-1] = (i, j + 2)
            target = by_key.get((row[j], row[j + 1]))
            if target is None or state.get(target, 0) != 0:
                continue
            state[target] = 1
            frames.append((target, 3))
    return ranks


def strip_induction_scopes(stack):
    """
    @brief Remove the induction scopes, int scopes and `_if_` scopes from one
    raw chapter.

    @details The raw graph keeps the prover's induction scopes (D-519), int
    scopes (D-578) and `_if_` scopes
    (D-723); the
    processed graph deletes them. Every validity name loses its
    `_boundary_is_...`, `_boundary_int_scope_...` and `_boundary_if_...`
    segments. A row that
    thereby cites itself — a `zoom in` of a source into such a scope, the
    `induction scope` row depositing a goal reached in a leaf (or in an `_if_`
    scope) at the fence's root, or the `int scope` row promoting a statement
    of a finished int scope
    to its parent — is an identity: its place is taken by the row it cites
    (following identities to the first real derivation), which leaves its own
    place, so the goal row stays first. Of rows with one key after the merge,
    the one whose resolved raw source finishes earliest in bottom-up citation
    postorder (`_postorder_citation_ranks`) stays — preferring an unstripped row
    (originally at that scope) on ties and guaranteeing acyclicity for any
    closed acyclic raw chapter while keeping the goal row first — and rows
    that only the dropped rows reached are dropped with them. A chapter
    without such scopes is returned unchanged.

    @param stack Raw chapter rows, each a list of cells; empty rows allowed.
    @return The chapter rows without induction scopes, int scopes and `_if_`
            scopes.
    @invariant No `_boundary_is_`, `_boundary_int_scope_` or `_boundary_if_`
               segment and no `induction scope` or `int scope` row remains; the
               citations form no cycle; each key names one row.
    @see strip_induction_scope_segments
    """
    markers = tuple(SCOPE_BOUNDARY + prefix for prefix in STRIPPED_SCOPE_PREFIXES)
    if not any(marker in row[c] for row in stack for c in _chapter_scope_cells(row) for marker in markers) \
            and not any(len(row) > 2 and row[2] in SCOPE_EXIT_TAGS for row in stack):
        return stack
    raw_keys = [(row[0], row[1]) if len(row) >= 2 else None for row in stack]
    reachable_before = _reachable_rows(stack, raw_keys)
    rows = [list(row) for row in stack]
    for row in rows:
        for c in _chapter_scope_cells(row):
            row[c] = strip_induction_scope_segments(row[c])
    raw_index = {}
    for index, key in enumerate(raw_keys):
        if key is not None:
            raw_index.setdefault(key, index)
    postorder_ranks = _postorder_citation_ranks(stack, raw_keys)

    def is_identity(index):
        row = rows[index]
        return (len(row) == 5 and row[2] in IDENTITY_TAGS
                and (row[3], row[4]) == (row[0], row[1]))

    for index, row in enumerate(rows):
        if len(row) > 2 and row[2] in SCOPE_EXIT_TAGS:
            assert is_identity(index), "an induction scope or int scope row cites its statement at the leaf"
    raw_is_identity = [is_identity(i) for i in range(len(rows))]
    keys = [
        (row[0], row[1]) if len(row) >= 2 and raw_index[raw_keys[i]] == i else None
        for i, row in enumerate(rows)
    ]
    source_index = list(range(len(rows)))
    removed = set()
    for index in range(len(rows)):
        if index in removed or keys[index] is None or not raw_is_identity[index]:
            continue
        source = index
        visited = {index}
        while raw_is_identity[source]:
            raw_dependency = (stack[source][3], stack[source][4])
            assert raw_dependency in raw_index, "an identity row's source is in its chapter"
            source = raw_index[raw_dependency]
            assert source not in visited, "identity rows form no cycle"
            visited.add(source)
        if source in removed or any(visited_idx < index for visited_idx in visited):
            removed.add(index)
            continue
        for dropped in visited:
            if dropped != index:
                removed.add(dropped)
        rows[index] = list(rows[source])
        keys[index] = keys[source]
        source_index[index] = source
    for index in removed:
        keys[index] = None
    best_by_key = {}
    for index, key in enumerate(keys):
        if key is None:
            continue
        rank = postorder_ranks[source_index[index]]
        unstripped = raw_keys[source_index[index]][1] == key[1]
        prev = best_by_key.get(key)
        if prev is None or (rank, not unstripped) < (prev[0], not prev[1]):
            best_by_key[key] = (rank, unstripped, index)
    goal_index = next((i for i, key in enumerate(keys) if key is not None), None)
    for index, key in enumerate(keys):
        if key is None:
            continue
        _, _, winner = best_by_key[key]
        if index == winner:
            continue
        if index == goal_index:
            rows[index] = list(rows[winner])
            keys[winner] = None
            best_by_key[key] = (best_by_key[key][0], best_by_key[key][1], index)
        else:
            keys[index] = None
    reachable_after = _reachable_rows(rows, keys)
    for index in reachable_before:
        if keys[index] is not None and index not in reachable_after:
            keys[index] = None
    result = [rows[index] for index in range(len(rows))
              if keys[index] is not None or not stack[index]]
    for row in result:
        for c in _chapter_scope_cells(row):
            for marker in markers:
                assert marker not in row[c], "no induction scope or int scope survives processing"
        assert not (len(row) > 2 and row[2] in SCOPE_EXIT_TAGS), \
            "no induction scope or int scope row survives processing"
    assert len({(row[0], row[1]) for row in result if len(row) >= 2}) \
        == sum(1 for row in result if len(row) >= 2), \
        "each key names one row after induction-scope and int-scope removal"
    if not _has_citation_cycle(stack):
        cycle = _find_citation_cycle(result)
        if cycle is not None:
            goal = (stack[0][0], stack[0][1]) if stack and len(stack[0]) >= 2 else ("?", "?")
            detail = " -> ".join(f"[{idx}]{result[idx][0]}@{result[idx][1]}({result[idx][2] if len(result[idx]) > 2 else ''})"
                                 for idx in cycle)
            assert False, (
                f"induction-scope and int-scope removal creates no citation cycle "
                f"(goal={goal[0]}@{goal[1]} cycle={detail})"
            )
    return result


def _find_citation_cycle(rows):
    """
    @brief Return one citation cycle inside a chapter, or `None` if acyclic.

    @details Each row cites the rows keyed by its dependency cells; walks
    depth first with an explicit frame stack so long chapters need no
    recursion. When a back-edge reaches an active frame, slices the active
    stack from that target to the current row and closes it with the target.

    @param rows Chapter rows; empty rows are skipped, the first row of a key
                stands for it.
    @return A list of row indices starting and ending at the repeated node,
            or `None` when the citations are acyclic.
    """
    by_key = {}
    for i, row in enumerate(rows):
        if len(row) >= 2:
            by_key.setdefault((row[0], row[1]), i)
    state = {}
    for root in by_key.values():
        if root in state:
            continue
        state[root] = 1
        frames = [(root, 3)]
        while frames:
            i, j = frames[-1]
            row = rows[i]
            if j >= len(row) - 1:
                state[i] = 2
                frames.pop()
                continue
            frames[-1] = (i, j + 2)
            target = by_key.get((row[j], row[j + 1]))
            if target is None or state.get(target) == 2:
                continue
            if state.get(target) == 1:
                path = [frame[0] for frame in frames]
                start = path.index(target)
                return path[start:] + [target]
            state[target] = 1
            frames.append((target, 3))
    return None


def _has_citation_cycle(rows):
    """
    @brief Whether a chapter's citations form a cycle.

    @details Delegates to `_find_citation_cycle` so cycle detection and
    diagnostic reporting share one traversal.

    @param rows Chapter rows; empty rows are skipped, the first row of a key
                stands for it.
    @return True iff some row reaches itself through citations.
    """
    return _find_citation_cycle(rows) is not None


_ANCHOR_ATOM = re.compile(r"\(Anchor[A-Za-z0-9]*\[([^\]]*)\]\)")


def _specialized_binders(expression, fixed):
    """
    @brief Replace some binders of an expression by fixed arguments and drop them from their binder lists.

    @details Every occurrence of a key of `fixed` is replaced by its value;
    each key leaves the binder list that introduced it. A value that some
    binder of the expression already names would be captured, so it asserts.

    @param expression Parsed MPL expression.
    @param fixed Binder name -> fixed argument.
    @return The rebuilt expression.
    @invariant No fixed argument is bound anywhere inside the expression.
    """
    if isinstance(expression, Atom):
        return Atom(expression.head, tuple(fixed.get(argument, argument) for argument in expression.arguments))
    if isinstance(expression, Negation):
        return Negation(_specialized_binders(expression.inner, fixed))
    if isinstance(expression, Conjunction):
        return Conjunction(tuple(_specialized_binders(part, fixed) for part in expression.parts))
    assert isinstance(expression, Implication)
    assert not set(fixed.values()).intersection(expression.bound_variables), "a fixed argument would be captured"
    return Implication(tuple(name for name in expression.bound_variables if name not in fixed),
                       _specialized_binders(expression.premise, fixed),
                       _specialized_binders(expression.conclusion, fixed))


def specialize_helper_formulations(stack):
    """
    @brief Restate every applied helper formulation with the chapter's anchor arguments.

    @details A `helper formulation` row states a guarded helper for every
    set and operation, because it holds by the definition of the conjunction
    it refutes (D-648). An `implication` row that
    applies it fixes each of its binders: matching the helper's conclusion
    against the row's conclusion gives the values. A binder whose value is
    an argument of the chapter's anchor (the arguments of its `Anchor...`
    atoms, such as `N` and `+`) is replaced by that value and leaves the
    binder list; the other binders stay bound. The applying row then cites
    that restated helper, which is added as its own dependency-free row in
    place of the general one, once per distinct restatement. The general
    row stays only while a row cites it unchanged. Rows citing the helper
    with any other tag keep the general form.

    @param stack Processed chapter rows (lists of cells), renaming done.
    @return The rows with restated helpers and updated citations.
    @invariant A matched conclusion has the helper's shape: the same heads,
    signs and arguments outside the binders, one value per binder.
    """
    helpers = {(row[0], row[1]) for row in stack if len(row) >= 3 and row[2] == "helper formulation"}
    if not helpers:
        return stack
    anchor_arguments = set()
    for row in stack:
        for cell in [row[0]] + row[3::2]:
            for match in _ANCHOR_ATOM.finditer(cell):
                anchor_arguments.update(match.group(1).split(","))
    restated = {}
    general_cited = set()
    citations = {}
    for index, row in enumerate(stack):
        for column in range(3, len(row) - 1, 2):
            key = (row[column], row[column + 1])
            if key not in helpers:
                continue
            if row[2] != "implication" or column != 3:
                general_cited.add(key)
                continue
            helper = parse_mpl(row[column])
            binders, conclusion = [], helper
            while isinstance(conclusion, Implication):
                binders.extend(conclusion.bound_variables)
                conclusion = conclusion.conclusion
            target = parse_mpl(row[0])
            values = {}

            def match(pattern, actual):
                assert type(pattern) is type(actual), f"{row[0]} does not apply {row[column]}"
                if isinstance(pattern, Negation):
                    match(pattern.inner, actual.inner)
                    return
                assert isinstance(pattern, Atom) and pattern.head == actual.head \
                    and len(pattern.arguments) == len(actual.arguments), f"{row[0]} does not apply {row[column]}"
                for formal, value in zip(pattern.arguments, actual.arguments):
                    if formal in binders:
                        assert values.setdefault(formal, value) == value, f"{formal} has two values in {row[0]}"
                    else:
                        assert formal == value, f"{row[0]} does not apply {row[column]}"

            match(conclusion, target)
            fixed = {binder: value for binder, value in values.items() if value in anchor_arguments}
            if not fixed:
                general_cited.add(key)
                continue
            text = to_mpl(_specialized_binders(helper, fixed))
            restated.setdefault(key, [])
            if text not in restated[key]:
                restated[key].append(text)
            citations[(index, column)] = text
    result = []
    for index, row in enumerate(stack):
        key = (row[0], row[1]) if len(row) >= 3 and row[2] == "helper formulation" else None
        if key in restated:
            if key in general_cited:
                result.append(list(row))
            result.extend([text, row[1], "helper formulation"] for text in restated[key])
            continue
        updated = list(row)
        for (cited_index, column), text in citations.items():
            if cited_index == index:
                updated[column] = text
        result.append(updated)
    return result


def _prepare_processed_graph(config: configuration_reader, raw_dir, proc_dir, theorems_dir,
                             batch_theorems_dirs=None, batch_raw_dirs=None):
    """
    @brief Load, prune and rename a raw proof graph for processing.

    @details Empties the processed folder, loads the raw theorem list and
    chapters, prunes theorems nothing needs, normalises anchored theorem
    implications, deletes the prover's induction scopes and int scopes, applies the variable
    renaming iterations and the external-theorem tags, and writes the processed
    `external_theorems.txt`. Arranging the book and writing its chapters and
    theorem list is left to the caller. The chapters come from the raw folders of
    the graph's batches, joined in run order (`_load_raw_graph`); the compiled
    lists the pruning keeps and the externals it removes, tags and renames come
    from their theorems folders (`_graph_externals`), which must hold their
    lists. The main graph's main batches name both (`run_modes._theorems_folders`,
    `run_modes._raw_folders`); any other graph reads its raw folder and the
    theorems folder it is given, by default the one beside its raw folder.

    @param config Visualizer configuration of the graph.
    @param raw_dir Raw proof-graph folder, or None for the main graph.
    @param proc_dir Processed folder, or None for the main graph.
    @param theorems_dir Theorem folder, or None for the folder beside the raw
           proof-graph folder.
    @param batch_theorems_dirs The theorems folders of the graph's batches, in
           run order, or None for `theorems_dir`.
    @param batch_raw_dirs The raw proof-graph folders of the graph's batches,
           in run order, or None for `raw_dir`.
    @return The renamed theorem rows, the renamed chapters by file name, the
            external theorem set, the processed folder, and the batch
            attribution of the kept rows (`_load_raw_graph`; None without
            one): `rows` parallel to the theorem rows.
    @see create_processed_proof_graph, create_processed_theorem_list
    """
    expression_utils.set_configuration(config)
    # These results depend only on the expression and this fixed configuration.
    # Caches die with the call; chapter-specific replacement maps remain local.
    arguments_for = cache(get_all_args)
    types_for = cache(lambda cell: classify_args_by_defset(cell, config))
    is_theorem = cache(is_theorem_anchor_implication)
    rename_local = cache(lambda raw, current: w_rename_impl_local(raw, current, config))
    citation_form = cache(_v_to_w_in_theorem_citation)

    if raw_dir is None:
        raw_dir = output_folder("raw_proof_graph")
    if proc_dir is None:
        proc_dir = output_folder("processed_proof_graph")
    if theorems_dir is None:
        theorems_dir = raw_dir.parent / "theorems"

    if proc_dir.exists():
        # Remove contents but keep the directory itself — on Windows, the
        # top-level dir can briefly hold a handle (indexer / explorer) that
        # blocks os.rmdir even when the directory is empty.
        for child in proc_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    else:
        proc_dir.mkdir(parents=True, exist_ok=True)

    # Load the raw theorem list, every chapter and the batch of every theorem into RAM.
    assert batch_raw_dirs is None or batch_raw_dirs, "a graph's batches name no raw proof-graph folder"
    raw_theorems, raw_stacks, attribution = _load_raw_graph(
        [raw_dir] if batch_raw_dirs is None else list(batch_raw_dirs), required=batch_raw_dirs is not None)

    # -------------------------------------------------------------------------
    # STEP 0: Prune proof graph — remove unused non-essential theorems
    # -------------------------------------------------------------------------
    assert batch_theorems_dirs is None or batch_theorems_dirs, "a graph's batches name no theorems folder"
    theorems_dirs = [theorems_dir] if batch_theorems_dirs is None else list(batch_theorems_dirs)
    run_folders = batch_theorems_dirs is not None
    loaded = raw_theorems
    raw_theorems, raw_stacks = _prune_proof_graph(raw_theorems, raw_stacks, theorems_dirs, run_folders)
    if attribution is not None:
        # The pruning keeps exactly the rows whose theorem it needs, in their order.
        kept = {row[0] for row in raw_theorems}
        attribution["rows"] = [batch for row, batch in zip(loaded, attribution["rows"]) if row[0] in kept]
        assert len(attribution["rows"]) == len(raw_theorems), "the pruning kept rows the attribution cannot follow"

    # -------------------------------------------------------------------------
    # STEP 1: Normalize anchored theorem implications before local renaming
    # -------------------------------------------------------------------------
    raw_theorems, raw_stacks = normalize_anchor_implications(raw_theorems, raw_stacks)

    # -------------------------------------------------------------------------
    # STEP 1b: Delete the prover's induction scopes (D-519) and int scopes
    # (D-578) from every validity name before any
    # renaming reads a scope cell.
    # -------------------------------------------------------------------------
    raw_stacks = {name: strip_induction_scopes(stack)
                  for name, stack in raw_stacks.items()}

    # Rebuild derived indices from (possibly filtered) raw_theorems
    raw_thm_to_idx = {thm[0]: i for i, thm in enumerate(raw_theorems)}

    # -------------------------------------------------------------------------
    # External-theorem rename map. Loaded once here so iteration 4 can use it
    # in the same fallback branch where internal-theorem rename via
    # raw_thm_to_idx fails (externals aren't in that index because they
    # come from a sibling batch's compiled output).
    #
    # The renamed form uses v/V for non-anchor bound vars; iteration 5's
    # v->w swap then converts to citation-form w/W, matching how internally-
    # proven theorems are emitted into chapter cells.
    # -------------------------------------------------------------------------
    # Every folder of the graph's batches adds its externals and the exe's
    # load-time compiled twins of them (written by run_modes.cpp::fullRun),
    # less what another folder proves (`_graph_externals`). Base-form externals
    # compile against the run's live registry at load; chapter citations carry
    # those compiled forms, so the external registry must hold both shapes for
    # the verifier's textual origin match.
    raw_external_set = _graph_externals(theorems_dirs, required=run_folders, twins=True)
    external_renames: dict[str, str] = {}
    for raw_ext in raw_external_set:
        renamed_ext = rename_external_theorem(raw_ext, config)
        if renamed_ext != raw_ext:
            external_renames[raw_ext] = renamed_ext

    fname_to_raw_thm = {fname: parts[0]
                        for parts, fnames in zip(raw_theorems, _build_fname_list(raw_theorems)) for fname in fnames}

    ram_stacks = {name: [row.copy() for row in stack]
                  for name, stack in raw_stacks.items()}

    # -------------------------------------------------------------------------
    # ITERATION 1: Handle 'u_' variables in unanchored implications
    # -------------------------------------------------------------------------
    for fname, stack in ram_stacks.items():
        raw_stack = raw_stacks[fname]
        for r_idx, row in enumerate(stack):
            for c_idx, cell in enumerate(row):
                if c_idx == 2 or cell == "main":
                    continue

                orig_cell = raw_stack[r_idx][c_idx]
                is_impl = orig_cell.startswith("(>[")
                is_theorem_impl = is_theorem(orig_cell)

                # Rename implication-local variables for every non-theorem implication.
                # Theorem implications are handled later via the global theorem list.
                if is_impl and not is_theorem_impl:
                    args = arguments_for(cell)
                    has_u = any(a.startswith("u_") for a in args)

                    if has_u:
                        repl_map = {}
                        for a in args:
                            if a.startswith("u_"):
                                repl_map[a] = a[2:]  # Remove 'u_'
                            else:
                                repl_map[a] = "c_" + a  # Add 'c_'
                        ram_stacks[fname][r_idx][c_idx] = replace_keys_in_string(cell, repl_map)

    # -------------------------------------------------------------------------
    # ITERATION 2: Build a universal replacement map per stack
    # -------------------------------------------------------------------------
    stack_repl_maps = {}
    for fname, stack in ram_stacks.items():
        raw_stack = raw_stacks[fname]
        repl_map = {}

        # Priority 1 and 2: the theorem proved by this stack. The chapter names
        # the theorem's anchor arguments and variables exactly as the global
        # theorem list does (theorem_rename_map), so the final naming
        # (name_book) gives them the theorem's book names; the chapter's own
        # variables are numbered after them.
        raw_thm_expr = fname_to_raw_thm.get(fname)
        if raw_thm_expr:
            repl_map.update(theorem_rename_map(raw_thm_expr, config))

        # Per-chapter type classification, from the union of the theorem
        # expression and every chapter cell, for the chapter's own variables
        # (Priority 3). Independent counters per the "v for digit, V for set" scheme.
        chapter_arg_type: dict[str, str] = {}
        if raw_thm_expr:
            chapter_arg_type.update(types_for(raw_thm_expr))
        for r_idx_pre, row_pre in enumerate(stack):
            for c_idx_pre, cell_pre in enumerate(row_pre):
                if c_idx_pre == 2 or cell_pre == "main":
                    continue
                cell_types = types_for(cell_pre)
                for a_pre, t_pre in cell_types.items():
                    prior = chapter_arg_type.get(a_pre)
                    if prior is None or prior == "unknown":
                        chapter_arg_type[a_pre] = t_pre
                    # else: keep prior. First-observed wins (raw bound-vars
                    # can legitimately appear in cross-type slots across
                    # implication scopes within the same chapter; visual
                    # rendering picks one and lives with the imperfection).

        counters = {"digit": 1 + sum(1 for name in repl_map.values() if _V_LOWER_RE.fullmatch(name)),
                    "set": 1 + sum(1 for name in repl_map.values() if _V_UPPER_RE.fullmatch(name))}

        # Priority 2.5: Anchor handling — assign N_copy names to x-prefixed vars
        for row in raw_stack:
            if len(row) >= 3 and row[2] == "anchor handling":
                target_expr = row[0]
                anc_match = _ANCHOR_HEAD_RE.match(target_expr)
                if anc_match:
                    anchor_name = "Anchor" + anc_match.group(1)
                    if anchor_name in config:
                        short_mpl_raw = config[anchor_name].short_mpl_raw
                        # Raw findall preserves positional ordering (no dedup)
                        target_args = _ALL_ARGS_RE.findall(target_expr)
                        config_args = _ALL_ARGS_RE.findall(short_mpl_raw)
                        for t_arg, c_arg in zip(target_args, config_args):
                            if t_arg.startswith("x") and t_arg not in repl_map:
                                m = _I_DIGIT_RE.match(c_arg)
                                if m:
                                    repl_map[t_arg] = f"{m.group(1)}_copy"

        # Priority 3: Iterate over remaining args in chapter lines
        for r_idx, row in enumerate(stack):
            for c_idx, cell in enumerate(row):
                if c_idx == 2 or cell == "main":
                    continue

                orig_cell = raw_stack[r_idx][c_idx]
                is_impl = orig_cell.startswith("(>[")
                is_theorem_impl = is_theorem(orig_cell)

                # Ignore theorem implications here. They are replaced wholesale later
                # so they stay aligned with the globally renamed theorem list.
                if is_impl and is_theorem_impl:
                    continue

                # ALL other expressions (including Iteration 1's modified unanchored implications) are processed!
                args = arguments_for(cell)
                for a in args:
                    if a not in repl_map:
                        repl_map[a] = _mint_typed_var(a, chapter_arg_type, counters)

        # Priority 4: Derive _copy variable names from their base variable.
        # Process shortest names first so chained copies (`x_copy` -> `x_copy_copy`)
        # always read their derived parent regardless of first-appearance order.
        for a in sorted(repl_map.keys(), key=len):
            if a.endswith("_copy"):
                base = a[:-5]
                copies = "_copy"
                while base not in repl_map and base.endswith("_copy"):
                    base = base[:-5]
                    copies += "_copy"
                if base in repl_map:
                    repl_map[a] = repl_map[base] + copies

        stack_repl_maps[fname] = repl_map

    # Generate the processed version of the global theorem list
    renamed_theorems = [row.copy() for row in raw_theorems]
    for i, thm_row in enumerate(renamed_theorems):
        raw_thm_expr = thm_row[0]

        thm_repl_map = theorem_rename_map(raw_thm_expr, config)
        renamed_theorems[i][0] = replace_keys_in_string(raw_thm_expr, thm_repl_map)

        # Also rename the induction variable (field 2) for induction theorems
        method = thm_row[1].lower() if len(thm_row) > 1 else ""
        if method in ("induction", "strong induction") and len(thm_row) > 2:
            raw_ind_var = thm_row[2]
            renamed_theorems[i][2] = thm_repl_map.get(raw_ind_var, raw_ind_var)

    # -------------------------------------------------------------------------
    # ITERATION 3: Apply the replacement maps
    # -------------------------------------------------------------------------
    for fname, stack in ram_stacks.items():
        repl_map = stack_repl_maps[fname]
        raw_stack = raw_stacks[fname]
        replace_cell = cache(lambda cell: replace_keys_in_string(cell, repl_map))

        for r_idx, row in enumerate(stack):
            for c_idx, cell in enumerate(row):
                if c_idx == 2 or cell == "main":
                    continue

                orig_cell = raw_stack[r_idx][c_idx]
                is_impl = orig_cell.startswith("(>[")
                is_theorem_impl = is_theorem(orig_cell)

                # Do not apply the local chapter map to theorem implications.
                if is_impl and is_theorem_impl:
                    continue

                # Apply map to the current cell (Iter 1 mods are safely mapped here)
                ram_stacks[fname][r_idx][c_idx] = replace_cell(cell)

    # -------------------------------------------------------------------------
    # ITERATION 4½: w/W rename of bound vars whose RAW form is `\d+`,
    # per-cell counter starting at 1. Bvars whose raw form is anything
    # else (`repl_lev_*`, `it_0_lev_*`, …) keep their Pass-1 v-name
    # with the chapter-global counter. Free vars unchanged. Applies
    # to every cell whose raw form contains `(>[`, except theorem-
    # anchor-implications (replaced wholesale in ITER 4).
    # -------------------------------------------------------------------------
    for fname, stack in ram_stacks.items():
        raw_stack = raw_stacks[fname]
        for r_idx, row in enumerate(stack):
            for c_idx, cell in enumerate(row):
                if c_idx == 2 or cell == "main":
                    continue
                orig_cell = raw_stack[r_idx][c_idx]
                if '(>[' not in orig_cell:
                    continue
                is_impl = orig_cell.startswith("(>[")
                is_theorem_impl = is_theorem(orig_cell)
                if is_impl and is_theorem_impl:
                    continue
                ram_stacks[fname][r_idx][c_idx] = rename_local(
                    orig_cell, ram_stacks[fname][r_idx][c_idx])

    # -------------------------------------------------------------------------
    # ITERATION 4: Deal with anchored implications across the global context
    # -------------------------------------------------------------------------
    for fname, stack in ram_stacks.items():
        raw_stack = raw_stacks[fname]
        for r_idx, row in enumerate(stack):
            for c_idx, cell in enumerate(row):
                if c_idx == 2 or cell == "main":
                    continue

                orig_cell = raw_stack[r_idx][c_idx]
                is_impl = orig_cell.startswith("(>[")
                is_theorem_impl = is_theorem(orig_cell)

                # Replace theorem implications with their global renamed version.
                if is_impl and is_theorem_impl:
                    if orig_cell in raw_thm_to_idx:
                        global_idx = raw_thm_to_idx[orig_cell]
                        ram_stacks[fname][r_idx][c_idx] = renamed_theorems[global_idx][0]
                    elif orig_cell in external_renames:
                        # External-theorem citation: use the v/V renamed form
                        # built from ConfigVisu.external_anchors. Iteration 5
                        # below converts v/V -> w/W as for internal cites.
                        ram_stacks[fname][r_idx][c_idx] = external_renames[orig_cell]
                    else:
                        # A theorem implication outside the theorem list (an
                        # or theorem's source implication, a compact's
                        # reconstruction in another numbering) binds all its
                        # variables: it takes its own theorem-local names.
                        ram_stacks[fname][r_idx][c_idx] = replace_keys_in_string(
                            cell, theorem_rename_map(cell, config))

    # -------------------------------------------------------------------------
    # ITERATION 5: v->w / V->W on cited theorem-anchor implications.
    # Applies to cells at column index >= 3 (the rest fields, i.e. the cited
    # dependencies) and to the head of every `multiplied from` row but the
    # chapter's goal row: a multiplied copy is an instance of the theorem it
    # cites, not a claim of the chapter, and the rows that cite the copy name
    # it in citation form, so its head takes that form too and a citation
    # stays the exact text of the row it cites. Every other column 0 keeps
    # v/V — that is the "title" form, kept consistent with the global
    # theorem registry. global_theorem_list.txt is built independently from
    # renamed_theorems and stays in v/V.
    #
    # The case-preserving letter swap preserves the digit (v3 -> w3,
    # V5 -> W5), so a chapter row's cited theorem-anchor implication and
    # its registry counterpart share the same digit numbering. The
    # verifier's _revert_w_to_v_in_theorem_citation undoes this swap at
    # every registry-lookup site, restoring exact-string equality with
    # the v/V form stored in state.global_theorems / state.external_theorems.
    # -------------------------------------------------------------------------
    for fname, stack in ram_stacks.items():
        for r_idx, row in enumerate(stack):
            # A zoom in dependency names the exact parent row, so it keeps
            # the same theorem spelling as the result rather than a citation alias.
            if len(row) >= 3 and row[2] == "zoom in":
                continue
            multiplied_copy = r_idx > 0 and len(row) >= 3 and row[2] == "multiplied from"
            for c_idx, cell in enumerate(row):
                if c_idx in (1, 2):                 # 1=ns, 2=tag — skip
                    continue
                if c_idx == 0 and not multiplied_copy:
                    continue
                if cell == "main":                  # namespace cell — skip
                    continue
                if not is_theorem(cell):
                    continue
                ram_stacks[fname][r_idx][c_idx] = citation_form(cell)

    # Applied helper formulations are restated with the chapter's anchor arguments.
    for fname in ram_stacks:
        ram_stacks[fname] = specialize_helper_formulations(ram_stacks[fname])

    # -------------------------------------------------------------------------
    # Fix tags for external theorems
    # -------------------------------------------------------------------------
    # Reuse the raw_external_set loaded earlier (just before iteration 4)
    # so we don't re-read compressed_external_theorems.txt twice.
    external_set = set(raw_external_set)

    # Collect renamed versions of external theorems.
    # Three sources:
    #   (a) v/V rename forms produced by external_renames (precomputed,
    #       used by iteration 4 for the chapter-cell substitution).
    #   (b) w/W forms produced by iteration 5's swap from those v/V cells.
    #   (c) any other renames that landed via the fallback path.
    renamed_external = set(external_renames.values())
    # Also collect w/W forms by re-applying the iteration-5 swap to each
    # external_renames value — these are what end up in chapter cells.
    renamed_external.update(_v_to_w_in_theorem_citation(v) for v in external_renames.values())
    for i, thm_row in enumerate(renamed_theorems):
        raw_expr = raw_theorems[i][0] if i < len(raw_theorems) else ""
        if raw_expr in external_set:
            renamed_external.add(thm_row[0])

    # Also collect renamed forms of external theorems from chapter content
    # (after iteration 4, these may have been renamed via fallback chapter maps)
    for fname, stack in ram_stacks.items():
        raw_stack = raw_stacks[fname]
        for r_idx, row in enumerate(stack):
            for c_idx, cell in enumerate(row):
                if c_idx == 2 or cell == "main":
                    continue
                orig_cell = raw_stack[r_idx][c_idx]
                if orig_cell in external_set and cell != orig_cell:
                    renamed_external.add(cell)

    all_external = external_set | renamed_external

    if all_external:
        # Fix tags: any line referencing an external theorem as "theorem" or "broadcast"
        for fname, stack in ram_stacks.items():
            for r_idx, row in enumerate(stack):
                if len(row) >= 3:
                    expr = row[0]
                    tag = row[2]
                    if expr in all_external and tag in ("theorem", "broadcast"):
                        ram_stacks[fname][r_idx][2] = "externally provided theorem"

    # Write renamed external theorems for verifier consumption.
    # sorted() because all_external is a set; iterating it directly would emit
    # rows in per-process hash order, making the file differ run to run.
    processed_ext_path = proc_dir / "external_theorems.txt"
    with open(processed_ext_path, "w", encoding="utf-8") as f:
        for expr in sorted(all_external):
            f.write(expr + "\n")

    return renamed_theorems, ram_stacks, all_external, proc_dir, attribution


def _name_chapter(namer, theorem_names, theorem_form, is_theorem, theorem, stack):
    """
    @brief Give the variables of one chapter their book names.

    @details The chapter keeps its theorem's names: it names the theorem's
    variables exactly as the theorem list does (`_prepare_processed_graph`).
    Every other proof variable (`v`/`V`) is new to the chapter: row by row,
    cell by cell (the tag excepted), it takes the first free letter of its
    slot's letters (`preferred_names.Namer.name`). A theorem cell takes the
    theorem's names (`theorem_form`). The bound variables (`w`/`W`) of any
    other cell are named inside that cell and carry the tilde. A cell's names
    depend on its text and the chapter's names only, so a dependency stays the
    text of the row it cites. A variable no slot names keeps its processing
    name (`name_book` stops on it).

    @param namer Namer of the book's configuration.
    @param theorem_names Theorem → its processing name → book name map.
    @param theorem_form Theorem cell → its named text.
    @param is_theorem Cell → whether it is a theorem (`is_theorem_anchor_implication`).
    @param theorem The chapter's theorem as the theorem list states it.
    @param stack The chapter's rows.
    @return The chapter's rows with book names.
    """
    names = dict(theorem_names(theorem))
    taken = set(namer.constants) | set(names.values())
    for row in stack:
        for column, cell in enumerate(row):
            if column == 2 or "[" not in cell or is_theorem(cell):
                continue
            new = [variable for variable in preferred_names.processing_names(cell, "vV") if variable not in names]
            if new:
                fresh = namer.name(cell, new, taken)
                names.update(fresh)
                taken.update(fresh.values())
    forms = {}

    def form(cell):
        if cell not in forms:
            if is_theorem(cell):
                forms[cell] = theorem_form(cell)
            elif "[" not in cell:
                forms[cell] = cell
            else:
                bound = preferred_names.processing_names(cell, "wW")
                if bound:
                    cell_names = dict(names)
                    cell_names.update(namer.name(cell, bound, (), bound=True))
                    forms[cell] = preferred_names.rename(cell, cell_names)
                else:
                    forms[cell] = preferred_names.rename(cell, names)
        return forms[cell]

    return [[cell if column == 2 else form(cell) for column, cell in enumerate(row)] for row in stack]


def name_book(namer, theorems, stacks, external_theorems):
    """
    @brief Give every variable of a processed book its book name.

    @details The processing names variables `v1`/`V1` (a proof's or a
    theorem's) and `w1`/`W1` (bound inside one expression, and the variables
    of a cited theorem). This last step names them by the letters of their
    MPL slots (`preferred_names`): each takes the first free letter of its
    slot's list; the theorem list, the induction variable included, holds
    these names. A theorem cell carries
    the theorem's names, with the tilde on every variable when it is a
    citation (its variables `w`/`W`), so removing the tildes gives the theorem
    list's entry. Each chapter keeps its theorem's names and names its new
    variables the same way (`_name_chapter`). The external theorems keep their raw forms
    and take the same names. Theorems and chapters correspond through their
    file names (`_build_fname_list`). There is no default letter: a variable
    no slot names keeps its processing name, and the step stops, naming the
    variable's slots, so the MPL editor can give one of them letters.

    @param namer Namer of the book's configuration (`preferred_names.Namer`).
    @param theorems Theorem rows in book order: statement, method, induction variable or source.
    @param stacks Chapter file name → rows.
    @param external_theorems The external theorems' spellings: raw, `v`/`V` and `w`/`W` forms.
    @return The theorem rows, the chapters and the sorted external theorem spellings, with book names.
    @invariant No processing name is left (asserted, with the slots of each unnamed variable).
    """
    theorem_names = cache(namer.theorem_names)

    @cache
    def theorem_form(text):
        names = theorem_names(text)
        kinds = {variable[0] in "wW" for variable in names}
        assert len(kinds) <= 1, f"a theorem with proof and bound variables: {text}"
        if kinds == {True}:
            names = {variable: preferred_names.with_bound_mark(name) for variable, name in names.items()}
        return preferred_names.rename(text, names)

    named_theorems = []
    for row in theorems:
        named = [theorem_form(row[0])] + row[1:]
        if row[1].lower() in ("induction", "strong induction"):
            assert row[2] in preferred_names.processing_names(row[0]), \
                f"induction variable {row[2]} is no variable of {row[0]}"
            named[2] = theorem_names(row[0]).get(row[2], row[2])
        named_theorems.append(named)
    chapter_theorem = {}
    for row, chapters in zip(theorems, _build_fname_list(theorems)):
        for chapter in chapters:
            chapter_theorem[chapter] = row[0]
    assert set(stacks) <= set(chapter_theorem), f"chapters without a theorem: {sorted(set(stacks) - set(chapter_theorem))}"
    is_theorem = cache(is_theorem_anchor_implication)
    named_stacks = {chapter: _name_chapter(namer, theorem_names, theorem_form, is_theorem, chapter_theorem[chapter], stack)
                    for chapter, stack in stacks.items()}
    named_externals = sorted({theorem_form(text) for text in external_theorems})
    bad_cells = set()
    seen_cells = set()
    search_proc = preferred_names.PROCESSING_NAME_IN_TEXT.search
    for row in named_theorems:
        for cell in row:
            if cell not in seen_cells:
                seen_cells.add(cell)
                if search_proc(cell):
                    bad_cells.add(cell)
    for stack in named_stacks.values():
        for row in stack:
            for cell in row:
                if cell not in seen_cells:
                    seen_cells.add(cell)
                    if search_proc(cell):
                        bad_cells.add(cell)
    for cell in named_externals:
        if cell not in seen_cells:
            seen_cells.add(cell)
            if search_proc(cell):
                bad_cells.add(cell)
    if bad_cells:
        cells = [cell for row in named_theorems for cell in row]
        cells += [cell for stack in named_stacks.values() for row in stack for cell in row]
        left = [cell for cell in cells + named_externals if cell in bad_cells]
        unnamed = sorted({f"{variable} in {', '.join(namer.slots_of(cell, variable)) or 'no slot'}"
                          for cell in left[:20] for variable in preferred_names.processing_names(cell)})
        assert not left, (f"{len(left)} cells keep processing names: no slot names their variables; give one of "
                          f"these slots letters in the MPL editor: {unnamed[:12]}; first cells: {left[:3]}")
    return named_theorems, named_stacks, named_externals


def _write_theorem_list(proc_dir, theorems):
    """
    @brief Write a processed graph's `global_theorem_list.txt`.

    @details One tab-separated line per theorem row (statement, method,
    induction variable), in the given order.

    @param proc_dir Processed proof-graph folder.
    @param theorems Theorem rows in book order.
    @return None.
    """
    with open(proc_dir / "global_theorem_list.txt", "w", encoding="utf-8") as f:
        for thm in theorems:
            f.write("\t".join(thm) + "\n")


BATCH_SECTIONS = "batch_sections.json"
BATCH_SECTIONS_SCHEMA = 1


def batch_sections(attribution):
    """
    @brief The sections of a processed graph: per batch of its path, its run of processed rows.

    @details A section is a batch: the theorems it proved that the graph
    keeps. The book arrangement keeps every batch's rows together and the
    batches in path order (`proof_processing.order_main_book` with the
    rows' sections), so the processed theorem list consists of one run per
    batch, in the order the attribution names the batches. A batch whose
    rows the pruning removed has an empty section at its place.

    @param attribution The graph's batch attribution (`_load_raw_graph`,
           `rows` after pruning): `batches` (name and record id, in path
           order) and `rows` (the batch of every processed row, in processed
           order).
    @return One dict per batch, in path order: `batch`, `id` (its build
            record's), `first` (its first row) and `count`.
    @invariant The rows consist of one run per batch in the attribution's
               order (asserted).
    """
    rows = attribution["rows"]
    sections, first = [], 0
    for batch, record in attribution["batches"]:
        count = 0
        while first + count < len(rows) and rows[first + count] == batch:
            count += 1
        sections.append({"batch": batch, "id": record, "first": first, "count": count})
        first += count
    assert first == len(rows), (f"the processed rows are not one run per batch in path order: row {first} belongs "
                                f"to {rows[first] if first < len(rows) else None}")
    return sections


def write_batch_sections(proc_dir, attribution):
    """
    @brief Write a processed graph's `batch_sections.json`: which batch proved which processed rows.

    @details The books number and title their chapters by section, one
    section per batch (`tree_books`); the verifier and the Lean export read
    the theorem list as it is, so the batches are a file of their own. Each
    section names its batch's build-record id: the books show a view's graph
    only while those records are the run's current ones.

    @param proc_dir Processed proof-graph folder.
    @param attribution The graph's batch attribution after processing (`batch_sections`).
    @return The written file.
    """
    path = Path(proc_dir) / BATCH_SECTIONS
    document = {"schema": BATCH_SECTIONS_SCHEMA, "sections": batch_sections(attribution)}
    path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    return path


def read_batch_sections(proc_dir):
    """
    @brief Read a processed graph's sections, when its processing wrote them.

    @details A graph processed from a view has them (`write_batch_sections`);
    one processed outside a run, or before the sections existed, has none.

    @param proc_dir Processed proof-graph folder.
    @return The sections (`batch`, `id`, `first`, `count`, in path order), or None without the file.
    @invariant A present file has the current schema (asserted).
    """
    path = Path(proc_dir) / BATCH_SECTIONS
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document.get("schema") == BATCH_SECTIONS_SCHEMA, \
        f"{path} has schema {document.get('schema')}, not {BATCH_SECTIONS_SCHEMA}"
    return document["sections"]


def create_processed_proof_graph(config: configuration_reader,
                                 raw_dir=None, proc_dir=None,
                                 theorems_dir=None, anchor_batches=None,
                                 batch_theorems_dirs=None, batch_raw_dirs=None):
    """
    @brief Process a raw proof graph into its arranged proof book.

    @details Prepares the graph (`_prepare_processed_graph`), lets a row inside
    an OR case cite the case's own fact instead of the convergence the case
    feeds (`proof_hierarchy.cite_case_facts_locally`) and derive inside the
    case a parent-scope fact resting on those convergences
    (`proof_hierarchy.localize_case_derivations`), arranges the book
    (`process_to_fixed_point`, then the reader hierarchies of
    `order_main_hierarchies`), gives every variable its book name
    (`name_book`), arranges the named chapters' reader hierarchies once more,
    and writes every chapter, the theorem list and the external theorems.
    The second arrangement is needed because the reader plan orders
    independent operations by their spelling (`proof_reader.producers_first`)
    and naming can change that order; the HTML plans the named rows and asserts
    the stored order (`proof_reader_html.render_reader_proof`), so the stored
    order must come from the named rows. Names stay as the first arrangement's
    reading order gave them. A graph from a view's raw folders knows the batch
    of every theorem (`_load_raw_graph`): the arrangement keeps each batch's
    theorems together, in path order (its sections), and the sections are
    written beside the theorem list (`write_batch_sections`).

    @param config Visualizer configuration of the graph.
    @param raw_dir Raw proof-graph folder, or None for the main graph.
    @param proc_dir Processed folder, or None for the main graph.
    @param theorems_dir Theorem folder, or None for the main graph.
    @param anchor_batches Exact last batch per anchor, or canonical batch names when None.
    @param batch_theorems_dirs The theorems folders of the graph's batches in
           run order, whose compiled lists and externals the graph reads, or
           None for the folder beside the raw proof-graph folder.
    @param batch_raw_dirs The raw proof-graph folders of the graph's batches
           in run order, whose chapters the graph joins, or None for `raw_dir`.
    @return None.
    @see create_processed_theorem_list
    """
    renamed_theorems, ram_stacks, all_external, proc_dir, attribution = _prepare_processed_graph(
        config, raw_dir, proc_dir, theorems_dir, batch_theorems_dirs, batch_raw_dirs)
    # A row inside an OR case cites the case's own fact, never the convergence the case feeds, and derives for
    # itself a parent-scope fact that rests on those convergences.
    ram_stacks = {name: localize_case_derivations(cite_case_facts_locally(stack)) for name, stack in ram_stacks.items()}

    binary_dir = output_folder("GL_binaries")
    renamed_theorems, ram_stacks = process_to_fixed_point(
        renamed_theorems, ram_stacks, _build_fname_list, all_external,
        binary_dir, anchor_batches=anchor_batches,
        sections=None if attribution is None else attribution["rows"])

    ram_stacks = order_main_hierarchies(
        renamed_theorems, ram_stacks, _build_fname_list(renamed_theorems), all_external)

    namer = preferred_names.Namer(config.data, read_shared_definition_registry(binary_dir))
    renamed_theorems, ram_stacks, external_lines = name_book(namer, renamed_theorems, ram_stacks, all_external)
    ram_stacks = order_main_hierarchies(
        renamed_theorems, ram_stacks, _build_fname_list(renamed_theorems), external_lines)

    for fname, stack in ram_stacks.items():
        with open(proc_dir / fname, "w", encoding="utf-8") as f:
            for row in stack:
                f.write("\t".join(row) + "\n")

    _write_theorem_list(proc_dir, renamed_theorems)
    with open(proc_dir / "external_theorems.txt", "w", encoding="utf-8") as f:
        for expr in external_lines:
            f.write(expr + "\n")
    if attribution is not None:
        write_batch_sections(proc_dir, attribution)

    print(f"Success: Processed proof graphs have been written to {proc_dir}")


def create_processed_theorem_list(config: configuration_reader, raw_dir, proc_dir, theorems_dir):
    """
    @brief Write only the renamed theorem list of the incubator book.

    @details Between the incubator and the main batches the run needs only the
    incubator's processed theorem list: the simple-fact conversion reads
    nothing else. The incubator arrangement (`process_incubator_book`) permutes
    theorems and rows but changes no theorem row, so the prepared list holds the
    lines of the arranged list in the prover's order. The book itself is
    arranged once, after the last batch (`create_processed_proof_graph`).
    No chapter is written.

    @param config Visualizer configuration of the graph.
    @param raw_dir Incubator raw proof-graph folder.
    @param proc_dir Incubator processed folder.
    @param theorems_dir Incubator theorem folder.
    @return None.
    @invariant Every theorem is anchored on an incubator anchor (asserted).
    @see create_processed_proof_graph
    """
    renamed_theorems, _, _, proc_dir, _ = _prepare_processed_graph(config, raw_dir, proc_dir, theorems_dir)
    for theorem in renamed_theorems:
        expression = parse_mpl(theorem[0])
        assert isinstance(expression, Implication) and isinstance(expression.premise, Atom)
        assert expression.premise.head in INCUBATOR_ANCHORS, \
            f"the theorem list alone serves the incubator book only: {theorem[0]}"
    _write_theorem_list(proc_dir, renamed_theorems)
    print(f"Success: Incubator theorem list has been written to {proc_dir}")
