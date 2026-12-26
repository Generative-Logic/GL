# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

from __future__ import annotations

"""
configuration_reader.py

Default behavior:
- Initializes to an EMPTY configuration (no expressions, no patterns) unless a config file
  path is explicitly provided and exists.

Reads (when a config is provided):
  - Core expression definitions
  - Top-level "parameters" block (all params except 'debug')
    * includes: simple_facts_parameters (List[int])
  - Top-level "patterns_to_exclude": list of regex strings (JSON-escaped)
  - Top-level "only_in_head": list of LITERAL substrings (e.g., "(=[")
  - Top-level "prohibited_combinations": list of 2-string arrays
      e.g., [["in3","preorder"], ["foo","bar"]]
    -> exposed as List[Set[str]] with each pair turned into a 2-element set

Main class: configuration_reader
- Behaves like a Mapping[str, ExpressionDescription] for expressions.
- Exposes:
    .parameters                  -> ConfigurationParameters
    .patterns_to_exclude_raw     -> List[str]
    .patterns_to_exclude         -> List[re.Pattern] (compiled as regex)
    .only_in_head_raw            -> List[str] (literal substrings)
    .only_in_head_patterns       -> List[re.Pattern] (compiled with re.escape)
    .prohibited_combinations     -> List[Set[str]]
    .anchor_id                   -> str (Extracted from filename, e.g. "Peano" from "ConfigPeano.json")
"""

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Dict, Any, Iterator, Optional, List, Mapping, Tuple, Set, Union
from collections.abc import Mapping as MappingABC
import json
import os
import re

# ---------- Paths (adjust if your layout differs) ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Default config is NOW EMPTY by default: no file loaded unless explicitly provided.
DEFAULT_CONFIG: Optional[Path] = None
DEFAULT_DEFS_DIR = PROJECT_ROOT / "files" / "definitions"


# -------- helpers --------
def _normalize_mpl(s: str) -> str:
    """Normalize MPL-like text by removing newlines, spaces, and tabs."""
    return s.replace("\n", "").replace(" ", "").replace("\t", "")


MAIN_RUN_DIR = PROJECT_ROOT / "files" / "runs" / "main"


def config_directory() -> Path:
    """@brief Folder the current run reads its batch configs from.

    @details
    ``main.py --run <run file>`` sets the environment variable
    ``GL_CONFIG_DIR`` to the folder of that run's compiled configs,
    ``files/runs/<run>/configs``, so every Python stage and every native
    process of the pipeline reads the same ``Config<Tag>.json`` files and the
    run's ``ConfigVisu.json``; unset, run main's ``files/runs/main/configs``
    is used.  A relative setting is relative to the project root.  The C++
    twin is ``gl::configDirectory`` in ``project_paths.hpp``.

    @return The batch-config folder.
    @invariant A setting that names no existing folder asserts.
    """
    setting = os.environ.get("GL_CONFIG_DIR", "")
    if not setting:
        return MAIN_RUN_DIR / "configs"
    chosen = Path(setting)
    folder = chosen if chosen.is_absolute() else PROJECT_ROOT / chosen
    assert folder.is_dir(), f"GL_CONFIG_DIR names no folder: {setting}"
    return folder


def output_directory() -> Path:
    """@brief Folder the current process writes its run outputs below: its output root.

    @details
    Every run keeps its outputs in its own folder, so runs coexist.
    ``main.py --run`` sets the environment variable ``GL_OUTPUT_DIR`` to the
    run's folder ``files/runs/<run>``; unset, run main's folder is used.  A
    relative setting is relative to the project root.  While a batch runs,
    the pipeline makes the batch's subfolder ``files/runs/<run>/<batch>`` the
    output root, and in the finalization the view of the run's path
    ``files/runs/<run>/proof_graphs/<tip>`` (``run_modes._output_root``,
    ``run_tree``): below it lie the theorem folders, raw proof chapters,
    processed graphs, compiler registries (``GL_binaries``) and
    counterexample facts (``simple_facts``).  The C++ twin is
    ``gl::outputDirectory`` in ``project_paths.hpp``.

    @return The output root (it may not exist yet; the run creates its folders).
    """
    setting = os.environ.get("GL_OUTPUT_DIR", "")
    if not setting:
        return MAIN_RUN_DIR
    chosen = Path(setting)
    return chosen if chosen.is_absolute() else PROJECT_ROOT / chosen


def output_folder(relative: str) -> Path:
    """@brief An output folder of the current process: ``output_directory()/<relative>``.

    @details
    The pipeline names its output folders relative to the output root
    (``theorems``, ``incubator/raw_proof_graph``, ``GL_binaries``, …), and so
    do the folder settings of a batch config (``theorems_folder``,
    ``raw_proof_graph_folder``, ``background_theorems_folder``).  The C++
    twin is ``gl::outputFolder``.

    @param relative A folder relative to the output root, with ``/``.
    @return The absolute folder.
    @invariant The folder lies inside the output root: relative, without ``..`` (asserted).
    """
    path = PurePosixPath(relative.replace("\\", "/"))
    assert relative and not path.is_absolute() and ".." not in path.parts and ":" not in relative, \
        f"an output folder is relative to the run's folder and stays inside it, found {relative!r}"
    return output_directory() / Path(*path.parts)


def batch_config_path(tag: str) -> Path:
    """@brief Path of the config of batch ``tag``: ``config_directory()/Config<tag>.json``.

    @param tag The batch tag, for example ``Peano`` or ``IncubatorGauss3``.
    @return The config path (existence is the caller's question).
    """
    return config_directory() / f"Config{tag}.json"


_MPL_INTERFACE_LINE = re.compile(r"^\((?P<name>[^\[\]()]+)\[(?P<args>[^\[\]()]*)\]\):=$")


def split_mpl_definition(text: str, expected_name: str) -> Tuple[List[str], str]:
    """@brief Split the text of an MPL definition file into its interface and its body.

    @details
    Every file in ``files/definitions`` starts with its interface line, written
    as in the paper: ``(NaturalNumbers[N,i0,s,+,*]) :=``.  The line names the
    definition and its parameters in slot order; the body on the following
    lines uses those names.  Whitespace inside the line is ignored.  The C++
    twin is ``ce::stripMplInterfaceLine`` in ``compiler.hpp``.

    @param text The complete file content.
    @param expected_name The definition name the file must declare (its file stem).
    @return A pair (list of parameter names, body text after the interface line).
    @invariant A missing or malformed interface line, or one naming another
        definition, asserts: the definition library is broken.
    """
    first, separator, body = text.partition("\n")
    header = "".join(first.split())
    match = _MPL_INTERFACE_LINE.match(header)
    assert separator and match, f"{expected_name}.mpl must start with its interface line, found {first!r}"
    assert match.group("name") == expected_name, \
        f"{expected_name}.mpl declares the interface of {match.group('name')}"
    arguments = match.group("args").split(",") if match.group("args") else []
    assert all(arguments) and len(set(arguments)) == len(arguments), \
        f"{expected_name}.mpl: empty or repeated parameter in {first!r}"
    return arguments, body


def make_anchor_signature(signature: str) -> str:
    """
    '(AnchorPeano[N,i0,s,+,*,i1])' -> '(AnchorPeano[1,2,3,4,5,6])'.
    Keeps the head and '(...[ ... ])' structure; only the arg list is replaced with 1..n.
    """
    s = signature.strip()
    l = s.find('[')
    r = s.rfind(']')
    if l == -1 or r == -1 or r < l:
        raise ValueError(f"Bad signature format: {signature!r}")
    args_str = s[l + 1:r].strip()
    n = 0 if args_str == "" else sum(1 for a in args_str.split(',') if a.strip() != "")
    new_args = ",".join(str(i) for i in range(1, n + 1))
    return f"{s[:l+1]}{new_args}{s[r:]}"


def _parse_args_list(spec: Dict[str, Any], key: str) -> List[str]:
    """
    Read spec[key] as a JSON array (or tolerate a comma-separated string),
    return a List[str] of non-empty, stripped items. Missing/None -> [].
    Order is preserved; duplicates are kept.
    """
    raw = spec.get(key, [])
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        return [t for t in (p.strip() for p in raw.split(',')) if t]
    return []


def _parse_int_list(raw: Any) -> List[int]:
    """
    Parse a JSON value into List[int]. Accepts a list of ints/strings or a comma-separated string.
    Invalid items are ignored.
    """
    out: List[int] = []
    if raw is None:
        return out
    if isinstance(raw, list):
        for v in raw:
            try:
                out.append(int(str(v).strip()))
            except (TypeError, ValueError):
                pass
        return out
    if isinstance(raw, str):
        for tok in raw.split(','):
            tok = tok.strip()
            if not tok:
                continue
            try:
                out.append(int(tok))
            except ValueError:
                pass
        return out
    return out


def _coerce_definition_sets(raw: Any) -> Dict[str, Tuple[str, bool, bool]]:
    """
    Accept formats:
      Legacy: {"1": "(1)", ...}
      Two:    {"1": ["(1)", true], ...}
      Three:  {"1": ["(1)", true, true], ...}
    Returns {key: (text, combinable_flag, connectable_flag)}.
    Missing flags default to True.
    The third flag (connectable) controls whether the anchor position is
    available for conjecture mapping. When False, no expression can map
    to this anchor arg during conjecture generation, but the prover still
    sees the full anchor.
    """
    out: Dict[str, Tuple[str, bool, bool]] = {}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        key = str(k)
        if isinstance(v, (list, tuple)):
            if len(v) == 0:
                out[key] = ("", True, True)
            elif len(v) == 1:
                out[key] = (str(v[0]), True, True)
            elif len(v) == 2:
                out[key] = (str(v[0]), bool(v[1]), True)
            else:
                out[key] = (str(v[0]), bool(v[1]), bool(v[2]))
        else:
            out[key] = (str(v), True, True)
    return out


def _extract_arg_list(signature_raw: str) -> List[str]:
    """
    From a short_mpl string like '(fold[N,s,+,op,f,n,m,p])',
    return ['N','s','+','f','n','m','p'] (whitespace-insensitive).
    Returns [] if brackets are missing.
    """
    s = _normalize_mpl(signature_raw)
    l = s.find('[')
    r = s.rfind(']')
    if l == -1 or r == -1 or r < l:
        return []
    inside = s[l + 1:r]
    if not inside:
        return []
    return [tok for tok in (part.strip() for part in inside.split(',')) if tok]


def _align_and_sort_args(names: List[str], ordered_args: List[str]) -> Tuple[List[str], List[int]]:
    """
    Return (sorted_names, sorted_indices), ordered by the 0-based first occurrence
    of each name in `ordered_args`. Missing names are dropped; duplicates are kept.
    Sorting is stable for ties (same index).
    """
    first_index: Dict[str, int] = {}
    for i, arg in enumerate(ordered_args):
        if arg not in first_index:
            first_index[arg] = i

    triples = [(first_index[n], pos, n) for pos, n in enumerate(names) if n in first_index]
    triples.sort(key=lambda t: (t[0], t[1]))  # sort by index, then original position for stability

    sorted_indices = [idx for idx, _, _ in triples]
    sorted_names = [n for _, _, n in triples]
    return sorted_names, sorted_indices


def _build_index_list(names: List[str], ordered_args: List[str]) -> List[int]:
    """
    For each name in `names`, return the 0-based index of its FIRST occurrence in ordered_args.
    Names not present are skipped (i.e., produce no index). Output order matches `names`.
    """
    first_index: Dict[str, int] = {}
    for i, arg in enumerate(ordered_args):  # zero-based
        if arg not in first_index:
            first_index[arg] = i
    return [first_index[n] for n in names if n in first_index]


def _compile_patterns(lst: List[str]) -> List[re.Pattern]:
    """Compile regex strings; ignore empties; keep only successfully compiled patterns."""
    compiled: List[re.Pattern] = []
    for pat in lst:
        s = str(pat).strip()
        if not s:
            continue
        try:
            compiled.append(re.compile(s))
        except re.error:
            # Ignore invalid regex entries silently (or log if desired)
            pass
    return compiled


def _compile_literal_substrings(lst: List[str]) -> List[re.Pattern]:
    """
    Compile a list of literal substring markers into regex patterns
    using re.escape so special chars are matched literally.
    """
    out: List[re.Pattern] = []
    for s in lst:
        s = str(s)
        if not s:
            continue
        out.append(re.compile(re.escape(s)))
    return out


def _parse_prohibited_combinations(block: Any) -> List[Set[str]]:
    """
    Accepts a list of 2-or-more-element arrays/tuples like:
        [["in3","preorder"], ["foo","bar","baz"]]
    Returns a List[Set[str]], one distinct-member set per entry. Invalid entries ignored.
    """
    res: List[Set[str]] = []
    if isinstance(block, list):
        for item in block:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                members = [str(elem).strip() for elem in item]
                if all(members) and len(set(members)) == len(members):
                    res.append(set(members))
    return res


# -------- configuration objects --------
@dataclass(frozen=True)
class ConfigurationParameters:
    min_number_simple_expressions: int = 2
    max_number_simple_expressions: int = 0
    max_size_mapping_def_set: int = 0
    max_number_args_expr: int = 0
    operator_threshold: int = 0
    max_operator_output_uses: int = 1
    max_values_for_def_sets: Dict[str, int] = field(default_factory=dict)
    max_values_for_uncomb_def_sets: Dict[str, int] = field(default_factory=dict)
    max_values_for_def_sets_prior_connection: Dict[str, int] = field(default_factory=dict)
    max_complexity_if_anchor_parameter_connected: Dict[str, int] = field(default_factory=dict)
    max_size_binary_list: int = 0
    simple_facts_parameters: List[int] = field(default_factory=list)
    fact_variable_kinds: List[str] = field(default_factory=list)
    # The main anchor's numbers take one copy letter more in the fact table
    # (incubator_to_simple_facts.py, _anchor_copy_letter).
    anchor_fact_letter: bool = False
    incubator_mode: bool = False
    # Anchor arguments declared commutative operators (run configurator); their laws are supplied
    # conjectures of the batch and must be proved (commutative_laws.assert_laws_proved).
    commutative_operators: List[str] = field(default_factory=list)
    # The batch proves the equivalences of its literals in a round of its own and merges its conjectures
    # through them (run_modes._equivalence_round, D-763).
    equivalence_round: bool = False

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> "ConfigurationParameters":
        # ignore 'debug' if present
        equivalence_round = d.get("equivalence_round", False)
        assert isinstance(equivalence_round, bool), \
            f"equivalence_round must be true or false, found {equivalence_round!r}"
        max_operator_output_uses = d.get("max_operator_output_uses", 1)
        assert (
            isinstance(max_operator_output_uses, int)
            and not isinstance(max_operator_output_uses, bool)
            and max_operator_output_uses >= 1
        ), f"max_operator_output_uses must be an integer >= 1, found {max_operator_output_uses!r}"
        return ConfigurationParameters(
            min_number_simple_expressions=int(d.get("min_number_simple_expressions", 2)),
            max_number_simple_expressions=int(d.get("max_number_simple_expressions", 0)),
            max_size_mapping_def_set=int(d.get("max_size_mapping_def_set", 0)),
            max_number_args_expr=int(d.get("max_number_args_expr", 0)),
            operator_threshold=int(d.get("operator_threshold", 0)),
            max_operator_output_uses=max_operator_output_uses,
            max_values_for_def_sets=dict(d.get("max_values_for_def_sets", {})),
            max_values_for_uncomb_def_sets=dict(d.get("max_values_for_uncomb_def_sets", {})),
            max_values_for_def_sets_prior_connection=dict(d.get("max_values_for_def_sets_prior_connection", {})),
            max_complexity_if_anchor_parameter_connected=dict(
                d.get("max_complexity_if_anchor_parameter_connected", {})
            ),
            max_size_binary_list=int(d.get("max_size_binary_list", 0)),
            simple_facts_parameters=_parse_int_list(d.get("simple_facts_parameters", [])),
            fact_variable_kinds=list(d.get("fact_variable_kinds", [])),
            anchor_fact_letter=bool(d.get("anchor_fact_letter", False)),
            incubator_mode=bool(d.get("incubator_mode", False)),
            commutative_operators=list(d.get("commutative_operators", [])),
            equivalence_round=equivalence_round,
        )


@dataclass(frozen=True)
class ExpressionDescription:
    """
    Data for a core expression.
    """
    arity: int = 0
    definition_sets: Dict[str, Tuple[str, bool, bool]] = field(default_factory=dict)
    full_mpl: str = ""
    handle: str = ""
    short_mpl_raw: str = ""
    short_mpl_normalized: str = ""
    max_count_per_conjecture: int = 0
    max_size_expression: int = 0
    min_size_expression: int = 1
    allow_special_shapes: bool = False
    allow_as_domain: bool = False
    incubator_equality_head: bool = True
    incubator_back_reformulation: bool = True
    incubator_broadcast: bool = True
    incubator_negated_head_contradiction: bool = False
    input_args: List[str] = field(default_factory=list)
    output_args: List[str] = field(default_factory=list)
    uniquely_definable: List[str] = field(default_factory=list)
    indices_input_args: List[int] = field(default_factory=list)   # 0-based positions
    indices_output_args: List[int] = field(default_factory=list)  # 0-based positions
    indices_uniquely_definable: List[int] = field(default_factory=list)  # 0-based positions
    # The common-notation template of the MPL (ConfigVisu.json only; `notation_template`);
    # empty in batch configs and for the atomic MPLs, whose notations are fixed.
    notation: Dict[str, object] = field(default_factory=dict)
    # Slot name -> the letters, in order of preference, the proof books give a variable in that slot
    # (ConfigVisu.json only; `preferred_names`); empty for an MPL whose slots give none.
    preferred_names: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    anchor_chapter_title: str = ""


class configuration_reader(MappingABC):
    """
    Mapping-like registry of expressions + configuration parameters + exclusion/marker patterns.

    On construction:
      - If no config path is provided (or the file does not exist), initialize EMPTY.
      - Otherwise, read the JSON config and populate structures as usual.
    """

    def __init__(
        self,
        config_path: Optional[Union[Path, str]] = DEFAULT_CONFIG,
        definitions_dir: Optional[Union[Path, str]] = DEFAULT_DEFS_DIR,
    ) -> None:
        self.config_path: Optional[Path] = Path(config_path) if config_path else None
        self.definitions_dir: Path = Path(definitions_dir) if definitions_dir else (PROJECT_ROOT / "files" / "definitions")
        self.data: Dict[str, ExpressionDescription] = {}
        self.parameters: ConfigurationParameters = ConfigurationParameters()
        self.patterns_to_exclude_raw: List[str] = []
        self.patterns_to_exclude: List[re.Pattern] = []
        self.only_in_head_raw: List[str] = []
        self.only_in_head_patterns: List[re.Pattern] = []
        self.prohibited_combinations: List[Set[str]] = []
        self.prohibited_premise_combinations: List[Set[str]] = []
        self.prohibited_heads: List[str] = []
        self.slot_tuples: Dict[str, Any] = {}
        self.allowed_producer_pairs: Dict[str, Any] = {}
        self.producer_contains_slot: Dict[str, Any] = {}
        self.disjoint_slot_groups: List[Any] = []
        self.required_premises: List[Any] = []
        self.external_anchors: List[str] = []
        self.theorems_folder: Optional[str] = None
        self.background_theorems_folder: Optional[str] = None
        self.anchor_name: Optional[str] = None
        self.raw_proof_graph_folder: str = "raw_proof_graph"
        self.anchor_id: str = ""
        self.generate_conjectures: bool = True
        self.external_conjectures_file: str = ""

        # Auto-load if a valid path is supplied and exists; otherwise remain empty.
        if self.config_path and self.config_path.exists():
            stem = self.config_path.stem
            if stem.startswith("Config"):
                self.anchor_id = stem[6:]
            self.load_from_config()
        else:
            # Empty init (no-op) — structures already set to defaults above.
            pass

    # ---------- public API ----------

    def load_from_config(self, path: Optional[Union[Path, str]] = None) -> None:
        """
        (Re)load expressions, parameters, and patterns from the JSON configuration file.
        If `path` is provided, update self.config_path first.
        If no config path is set or file missing, reset to EMPTY and return.
        """
        if path is not None:
            self.config_path = Path(path)
        if not self.config_path or not self.config_path.exists():
            # reset to empty
            self.data.clear()
            self.parameters = ConfigurationParameters()
            self.patterns_to_exclude_raw = []
            self.patterns_to_exclude = []
            self.only_in_head_raw = []
            self.only_in_head_patterns = []
            self.prohibited_combinations = []
            self.prohibited_premise_combinations = []
            self.slot_tuples = {}
            self.allowed_producer_pairs = {}
            self.producer_contains_slot = {}
            self.disjoint_slot_groups = []
            self.required_premises = []
            return

        obj: Dict[str, Any] = json.loads(self.config_path.read_text(encoding="utf-8"))

        # --- parameters (top-level) ---
        params_block = obj.pop("parameters", {})
        self.parameters = ConfigurationParameters.from_json(params_block)

        # --- patterns_to_exclude (top-level, regex strings) ---
        patterns_block = obj.pop("patterns_to_exclude", [])
        if isinstance(patterns_block, list):
            self.patterns_to_exclude_raw = [str(x) for x in patterns_block]
        elif isinstance(patterns_block, str):
            self.patterns_to_exclude_raw = [patterns_block]
        else:
            self.patterns_to_exclude_raw = []
        self.patterns_to_exclude = _compile_patterns(self.patterns_to_exclude_raw)

        # --- only_in_head (top-level, literal substrings) ---
        only_head_block = obj.pop("only_in_head", [])
        if isinstance(only_head_block, list):
            self.only_in_head_raw = [str(x) for x in only_head_block]
        elif isinstance(only_head_block, str):
            self.only_in_head_raw = [only_head_block]
        else:
            self.only_in_head_raw = []
        self.only_in_head_patterns = _compile_literal_substrings(self.only_in_head_raw)

        # --- slot_values / uniform_slots / slot_tuples / allowed_producer_pairs (top-level) ---
        # Parsed here so compiler/prover keys do not leak into self.data expression lookup.
        self.slot_values = obj.pop("slot_values", {})
        self.uniform_slots = obj.pop("uniform_slots", {})
        assert isinstance(self.slot_values, dict) and isinstance(self.uniform_slots, dict), \
            f"{self.config_path}: slot_values and uniform_slots are objects"
        self.slot_tuples = obj.pop("slot_tuples", {})
        self.allowed_producer_pairs = obj.pop("allowed_producer_pairs", {})
        assert isinstance(self.slot_tuples, dict) and isinstance(self.allowed_producer_pairs, dict), \
            f"{self.config_path}: slot_tuples and allowed_producer_pairs are objects"
        self.producer_contains_slot = obj.pop("producer_contains_slot", {})
        assert isinstance(self.producer_contains_slot, dict), \
            f"{self.config_path}: producer_contains_slot is an object"
        self.disjoint_slot_groups = obj.pop("disjoint_slot_groups", [])
        assert isinstance(self.disjoint_slot_groups, list), f"{self.config_path}: disjoint_slot_groups is an array"
        self.required_premises = obj.pop("required_premises", [])
        assert isinstance(self.required_premises, list), f"{self.config_path}: required_premises is an array"

        # --- prohibited_combinations / prohibited_premise_combinations ---
        self.prohibited_combinations = _parse_prohibited_combinations(obj.pop("prohibited_combinations", []))
        self.prohibited_premise_combinations = _parse_prohibited_combinations(
            obj.pop("prohibited_premise_combinations", [])
        )

        # Reuse _parse_args_list helper which handles ["a", "b"] or "a,b"
        self.prohibited_heads = _parse_args_list(obj, "prohibited_heads")

        # --- external_anchors (top-level, list of anchor-expression names) ---
        # Used by the proof-graph processor to identify external-theorem
        # citations whose first premise is one of these anchors and to apply
        # proper variable renaming. See ConfigVisu.json's external_anchors
        # field; defaults to [] when absent.
        self.external_anchors = _parse_args_list(obj, "external_anchors")

        # --- optional folder overrides ---
        self.theorems_folder = obj.pop("theorems_folder", None)
        self.background_theorems_folder = obj.pop("background_theorems_folder", None)
        self.anchor_name = obj.pop("anchor_name", None)
        # The run's MPL folder (run configurator): the batch's definition files are read there.
        folder = obj.pop("definitions_dir", None)
        if folder is not None:
            self.definitions_dir = Path(folder) if Path(folder).is_absolute() else PROJECT_ROOT / folder
        self.generate_conjectures = obj.pop("generate_conjectures", True)
        self.external_conjectures_file = obj.pop("external_conjectures_file", "")
        assert type(self.generate_conjectures) is bool
        assert isinstance(self.external_conjectures_file, str)
        # Top-level string setting: must be popped here — a plain `get` on the
        # reader searches only the expression map, so an un-popped folder key
        # would silently resolve to its caller-side default for every config.
        self.raw_proof_graph_folder = obj.pop(
            "raw_proof_graph_folder", "raw_proof_graph")

        # --- expressions ---
        new_map: Dict[str, ExpressionDescription] = {}

        for name, spec in obj.items():
            # skip anything non-object (paranoia)
            if not isinstance(spec, dict):
                continue

            # --- arity ---
            arity = int(spec.get("arity", 0))

            # --- definition_sets ---
            definition_sets: Dict[str, Tuple[str, bool]] = _coerce_definition_sets(spec.get("definition_sets", {}))

            # --- full_mpl (definition): inline or file path -> normalized text ---
            full_mpl_value = self._read_full_mpl_from_config(str(spec.get("full_mpl", "")).strip())
            full_mpl_norm = _normalize_mpl(full_mpl_value)

            # --- handle: from JSON (ensure it ends with '[' if present) ---
            handle = str(spec.get("handle", f"({name}[")).strip()
            if handle and not handle.endswith("["):
                if handle.endswith(name):
                    handle = f"({name}["
                elif handle.endswith("("):
                    handle = f"{handle}{name}["
                else:
                    handle = handle + "["

            # --- short_mpl fields ---
            short_mpl_raw = str(spec.get("short_mpl", "")).strip()
            if short_mpl_raw:
                try:
                    short_mpl_normalized = make_anchor_signature(_normalize_mpl(short_mpl_raw))
                except ValueError:
                    short_mpl_normalized = _normalize_mpl(short_mpl_raw)
            else:
                short_mpl_normalized = ""

            # --- extras ---
            max_count_per_conjecture = int(spec.get("max_count_per_conjecture", 0))
            max_size_expression = int(spec.get("max_size_expression", 0))
            min_size_expression = int(spec.get("min_size_expression", 1))
            allow_special_shapes = spec.get("allow_special_shapes", False)
            allow_as_domain = spec.get("allow_as_domain", False)
            incubator_equality_head = spec.get("incubator_equality_head", True)
            incubator_back_reformulation = spec.get("incubator_back_reformulation", True)
            incubator_broadcast = spec.get("incubator_broadcast", True)
            incubator_negated_head_contradiction = spec.get("incubator_negated_head_contradiction", False)
            assert isinstance(allow_special_shapes, bool), f"{name}: allow_special_shapes must be boolean"
            assert isinstance(allow_as_domain, bool), f"{name}: allow_as_domain must be boolean"
            assert isinstance(incubator_equality_head, bool), f"{name}: incubator_equality_head must be boolean"
            assert isinstance(incubator_back_reformulation, bool), (
                f"{name}: incubator_back_reformulation must be boolean"
            )
            assert isinstance(incubator_broadcast, bool), f"{name}: incubator_broadcast must be boolean"
            assert isinstance(incubator_negated_head_contradiction, bool), (
                f"{name}: incubator_negated_head_contradiction must be boolean"
            )
            input_args: List[str] = _parse_args_list(spec, "input_args")
            output_args: List[str] = _parse_args_list(spec, "output_args")
            uniquely_definable: List[str] = _parse_args_list(spec, "uniquely_definable")

            # Build index lists based on the RAW short_mpl argument order (0-based)
            ordered_args = _extract_arg_list(short_mpl_raw)

            # Keep args & indices aligned + ascending by signature position
            input_args, indices_input_args = _align_and_sort_args(input_args, ordered_args)
            output_args, indices_output_args = _align_and_sort_args(output_args, ordered_args)
            uniquely_definable, indices_uniquely_definable = _align_and_sort_args(
                uniquely_definable, ordered_args
            )

            anchor_chapter_title = spec.get("anchor_chapter_title", "")
            assert isinstance(anchor_chapter_title, str), "Anchor chapter title must be text"
            assert not anchor_chapter_title or str(name).startswith("Anchor"), "Only anchors have a chapter title"

            new_map[str(name)] = ExpressionDescription(
                arity=arity,
                definition_sets=definition_sets,
                full_mpl=full_mpl_norm,
                handle=handle,
                short_mpl_raw=short_mpl_raw,
                short_mpl_normalized=short_mpl_normalized,
                max_count_per_conjecture=max_count_per_conjecture,
                max_size_expression=max_size_expression,
                min_size_expression=min_size_expression,
                allow_special_shapes=allow_special_shapes,
                allow_as_domain=allow_as_domain,
                incubator_equality_head=incubator_equality_head,
                incubator_back_reformulation=incubator_back_reformulation,
                incubator_broadcast=incubator_broadcast,
                incubator_negated_head_contradiction=incubator_negated_head_contradiction,
                input_args=input_args,
                output_args=output_args,
                uniquely_definable=uniquely_definable,
                indices_input_args=indices_input_args,
                indices_output_args=indices_output_args,
                indices_uniquely_definable=indices_uniquely_definable,
                notation=dict(spec.get("notation", {})),
                anchor_chapter_title=anchor_chapter_title.strip(),
                preferred_names={slot: tuple(letters) for slot, letters in spec.get("preferred_names", {}).items()},
            )

        self.data = new_map

    # Mapping interface for expressions
    def __getitem__(self, key: str) -> ExpressionDescription:
        return self.data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def get(self, key: str, default: Optional[ExpressionDescription] = None) -> Optional[ExpressionDescription]:
        return self.data.get(key, default)

    def items(self):
        return self.data.items()

    def keys(self):
        return self.data.keys()

    def values(self):
        return self.data.values()

    # ---------- helpers ----------

    def _read_full_mpl_from_config(self, raw: str) -> str:
        """
        If 'raw' looks like a path/filename (endswith .txt or contains a path sep),
        read file content. Otherwise treat it as inline MPL text (may be empty).

        Resolution order for relative filenames:
          1) <definitions_dir>/<basename>
          2) <project_root>/<raw>
          3) <project_root>/<basename>
        """
        if not raw:
            return ""
        looks_like_file = raw.endswith(".mpl") or ("/" in raw) or ("\\" in raw)
        if not looks_like_file:
            return raw  # inline MPL text

        p = Path(raw)
        candidates = []
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.extend([
                self.definitions_dir / p.name,
                PROJECT_ROOT / raw,
                PROJECT_ROOT / p.name,
            ])
        for c in candidates:
            if c.is_file():
                _arguments, body = split_mpl_definition(c.read_text(encoding="utf-8"), c.stem)
                return body
        # Fall back to the raw content
        return raw


__all__ = [
    "ConfigurationParameters",
    "ExpressionDescription",
    "configuration_reader",
    "PROJECT_ROOT",
    "DEFAULT_CONFIG",
    "DEFAULT_DEFS_DIR",
]
