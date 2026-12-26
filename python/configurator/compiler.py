# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Compile a run (run file + interface file) into one batch config per batch.

A run holds named configs and its batches as the nodes of a tree, each batch
naming its config; two batches may use one config.  Every batch compiles to
`files/runs/<run>/configs/Config<Batch>.json` from its config, which has
exactly the shape of the hand-written configs that predate the GUI, so the
prover, the conjecturer and the Python stages read it unchanged.  Expression
entries follow the config's MPL order, which the conjecturer uses as its
enumeration order.  A batch's supplied conjectures, written with named
variables in a conjectures file of the run's MPL folder, compile to
`Conjectures<Batch>.txt` beside its config: one conjecture per line, its
variables numbered as the conjecturer numbers them.
"""

import re
import tempfile
from pathlib import Path, PurePosixPath

import batch_folders
import preferred_names
import run_tree

from configurator import catalog
from configurator import filters
from configurator import model
from configurator import mpl_check
import commutative_laws

# Per-MPL usage fields of a batch: GUI name -> (config key, loader default).
USAGE_FIELDS = [
    ("count", "max_count_per_conjecture", 0),
    ("max_size_building", "max_size_expression_building", 0),
    ("max_size_finished", "max_size_expression_finished", 0),
    ("min_size", "min_size_expression", 1),
    ("negation", "allow_negation", False),
    ("negated_conclusion", "allow_negated_conclusion", False),
    ("positive_premise", "allow_positive_premise", True),
    ("special_shapes", "allow_special_shapes", False),
    ("domain", "allow_as_domain", False),
    ("incubator_equality_head", "incubator_equality_head", True),
    ("incubator_back_reformulation", "incubator_back_reformulation", True),
    ("incubator_broadcast", "incubator_broadcast", True),
    ("incubator_negated_head_contradiction", "incubator_negated_head_contradiction", False),
]

# Batch settings outside the MPL entries: GUI name -> config key.
BATCH_SETTINGS = [
    ("generate_conjectures", "generate_conjectures"),
    ("supplied_conjectures", "external_conjectures_file"),
    ("theorems_folder", "theorems_folder"),
    ("background_theorems_folder", "background_theorems_folder"),
    ("raw_proof_graph_folder", "raw_proof_graph_folder"),
]
# The compiled supplied conjectures of a batch, beside its config.
CONJECTURES_FILE = "Conjectures{tag}.txt"
# The batch tag of the config the MPL editor's Compile builds to compile its folder's conjectures natively.
NATIVE_CHECK_TAG = "NativeCheck"
# The keys a run, a config, a batch of the tree and an MPL usage record may hold (`model.check_known_keys`).  A
# batch compiles from the record `{"tag": <batch>, ...its config's settings}` (`batch_record`), whose keys are
# BATCH_KEYS.
RUN_KEYS = ("format", "name", "description", "mpl_folder", "compiled_configs", "configs", "batches",
            *model.MEMORY_LIMITS)
CONFIG_KEYS = ("name", "anchor", "mpls", "filters", "conjecturer", "prover") + tuple(f for f, _ in BATCH_SETTINGS)
BATCH_KEYS = ("tag",) + CONFIG_KEYS[1:]
TREE_KEYS = ("name", "config", "parent", model.SHORTCUT_KEY, model.BOOK_TITLE_KEY)
USAGE_KEYS = ("name", "combinable") + tuple(f for f, _, _ in USAGE_FIELDS)
# A config's name: letters, digits and _, like a batch's.
NAME = re.compile(r"[A-Za-z0-9_]+")


def default_anchor(tag):
    """@brief The anchor a batch uses when its config names none: `Anchor<tag>`.

    @details
    `ProverInitialization::initialize` prepends `Anchor` to the batch tag;
    `anchor_name` overrides it.  The GUI always shows the anchor, and the
    compiler always writes `anchor_name`, so a config states its anchor.

    @param tag Batch tag such as `Peano` or `IncubatorGauss3`.
    @return The derived anchor name.
    """
    return "Anchor" + tag


# A batch tag names its config Config<Tag>.json; this tag would replace the run's ConfigVisu.json.
VISU_TAG = "Visu"
RESERVED_TAGS = (VISU_TAG,)
# The fields of an MPL the proof processing, the proof books and the verifier read from ConfigVisu.json.
VISU_FIELDS = ("arity", "definition_sets", "full_mpl", "short_mpl", "input_args", "output_args", "symmetric",
               "uniquely_definable", "notation", "preferred_names", "anchor_chapter_title")
TYPE_LABELS = tuple(label for label, _name, _help in catalog.VALUE_TYPES)


def check_tag(tag):
    """@brief Assert that a batch name can name a batch config and a batch's folder.

    @details
    The batch's name (its tag) becomes the file name `Config<Batch>.json` in
    the run's config folder, so it uses letters, digits and `_` only, and it
    is not `Visu`: `ConfigVisu.json` is the run's configuration for the proof
    processing, the proof books and the verifier (`compile_visu`).  The name
    also names the batch's folder `files/runs/<run>/<batch>/`
    (`run_tree.batch_dir`), so it is none of the run folder's own entries
    (`run_tree.RUN_ENTRIES`: `configs`, `full_proof_graph`, `incubator`,
    `proof_graphs`), whatever its capitals: the file systems of Windows and
    macOS do not tell them apart.

    @param tag The batch name.
    @return None.
    @invariant Violations assert with a message the GUI shows.
    """
    assert re.fullmatch(r"[A-Za-z0-9_]+", tag or ""), f"the batch name {tag!r} may use letters, digits and _ only"
    assert tag not in RESERVED_TAGS, f"the batch name {tag} is reserved: Config{tag}.json is the verifier's configuration"
    entries = {entry.lower(): entry for entry in run_tree.RUN_ENTRIES}
    assert tag.lower() not in entries, (f"the batch name {tag} is reserved: the batch's folder would be the run "
                                        f"folder's {entries[tag.lower()]}")


def check_usage(batch_tag, name, field, value):
    """@brief Assert that one usage value of an MPL in a batch has its field's type and range.

    @details
    Counts and sizes are whole numbers from 0 (the minimum size likewise),
    negation, negated conclusion, positive premise, special shapes, domain,
    incubator equality head, incubator broadcast, and incubator negated-head
    contradiction are yes or no.

    @param batch_tag The batch, for the message.
    @param name The MPL, for the message.
    @param field The usage field (`USAGE_FIELDS`).
    @param value The value the run states.
    @return None.
    """
    where = f"{batch_tag}: {name}"
    if field in ("negation", "negated_conclusion", "positive_premise", "special_shapes", "domain",
                 "incubator_equality_head", "incubator_back_reformulation", "incubator_broadcast",
                 "incubator_negated_head_contradiction"):
        assert isinstance(value, bool), f"{where}: {field} must be yes or no, found {value!r}"
    else:
        assert type(value) is int and value >= 0, \
            f"{where}: {field} must be a whole number from 0, found {value!r}"


def check_parameter(batch_tag, entry, value):
    """@brief Assert that a parameter value has the kind its catalog entry declares, within the entry's range.

    @details
    A whole number whose entry states a range (`range`, `catalog._p`) lies
    within it, both ends included: the native loader stops on a value outside
    (for `maxNumberFilteredStatements`, `ProverInitialization::initialize`),
    so the compile refuses it first, naming the setting as the page shows it.

    @param batch_tag The batch, for the message.
    @param entry The parameter's catalog entry (`key`, `kind`, `label`, `range`).
    @param value The value the run states.
    @return None.
    """
    where, kind = f"{batch_tag}: {entry['key']}", entry["kind"]
    if kind == catalog.BOOL:
        assert isinstance(value, bool), f"{where} must be on or off, found {value!r}"
    elif kind == catalog.INT:
        assert type(value) is int, f"{where} must be a whole number, found {value!r}"
        if entry["range"] is not None:
            low, high = entry["range"]
            assert low <= value <= high, (f"{batch_tag}: {entry['label']} ({entry['key']}) must be from {low} to {high}, "
                                          f"found {value}")
    elif kind == catalog.INT_LIST:
        assert isinstance(value, list) and all(type(v) is int for v in value), f"{where} must list whole numbers, found {value!r}"
    elif kind == catalog.STR_LIST:
        assert isinstance(value, list) and all(isinstance(v, str) and v for v in value), f"{where} must list names, found {value!r}"
    elif kind == catalog.TYPE_SET:
        assert isinstance(value, list) and all(v in TYPE_LABELS for v in value), f"{where} must list value types, found {value!r}"
        assert len(set(value)) == len(value), f"{where} lists a value type twice: {value!r}"
    else:
        pair = kind == catalog.TYPE_PAIR
        assert isinstance(value, dict) and set(value) <= set(TYPE_LABELS), f"{where} must map value types, found {value!r}"
        for label, number in value.items():
            if pair and isinstance(number, list):
                assert len(number) == 2 and all(type(v) is int for v in number), f"{where} ({label}) must be two whole numbers"
            else:
                assert type(number) is int, f"{where} ({label}) must be a whole number, found {number!r}"


def interface_by_name(interfaces):
    """@brief Index an interface document's list by MPL name."""
    return {i["name"]: i for i in interfaces["interfaces"]}


def expression_entry(interface, usage, definitions, incubator_mode=False):
    """@brief Build one batch-config expression entry from an interface and a batch's usage of it.

    @details
    The interface gives arity, `definition_sets` (type and combinable flag per
    slot, with the batch's combinable deviations applied), `full_mpl`,
    `short_mpl`, the input/output argument lists in slot order,
    `uniquely_definable`, `no_induction` (the slots the interface marks
    `"induction": false`, in slot order, written only when it marks one, so
    an entry without marks keeps its former shape; D-795)
    and `symmetric`.  The usage gives the conjecture
    generation fields; a usage field absent from the batch is left out of the
    entry, so the conjecturer applies its own default, except the count, which
    every entry states. When `allow_special_shapes` is enabled, incubator mode
    additionally restricts the single output slot to `(1)`.

    @param interface      The MPL's interface (from the run's interface file).
    @param usage          The batch's usage record of this MPL (dict with `name`).
    @param definitions    Dict MPL name -> library record from `mpl_check.library`.
    @param incubator_mode Whether the owning batch runs in incubator mode.
    @return The entry as a dict in the key order of the hand-written configs.
    """
    name = interface["name"]
    args = interface["args"]
    deviations = usage.get("combinable", {})
    for field, _key, _default in USAGE_FIELDS:
        if field in usage:
            check_usage(usage.get("batch", ""), name, field, usage[field])
    assert set(deviations) <= {a["name"] for a in args}, f"{name}: combinable deviation for an unknown slot"
    signature = "(" + name + "[" + ",".join(a["name"] for a in args) + "])"
    assert name in definitions, f"{name}: no {name}.mpl with a valid interface line in the run's MPL folder"
    definition = definitions[name]
    assert definition["args"] == [a["name"] for a in args], \
        f"{name}: interface arguments {[a['name'] for a in args]} differ from the definition's interface line"
    entry = {
        "arity": len(args),
        "definition_sets": {str(i): [a["type"], bool(deviations.get(a["name"], a["combinable"]))]
                            for i, a in enumerate(args, start=1)},
        "full_mpl": signature if name in model.ATOMIC_NAMES else definition["file"],
        "short_mpl": signature,
        "max_count_per_conjecture": usage.get("count", 0),
        "input_args": [a["name"] for a in args if a["role"] == "input"],
        "output_args": [a["name"] for a in args if a["role"] == "output"],
    }
    if "symmetric" in interface:
        entry["symmetric"] = bool(interface["symmetric"])
    entry["uniquely_definable"] = [a["name"] for a in args if a.get("unique")]
    for a in args:
        assert a.get(model.INDUCTION, False) is False, \
            f"{name}: slot {a['name']}: {model.INDUCTION} is false or absent, found {a[model.INDUCTION]!r}"
    marked = [a["name"] for a in args if model.INDUCTION in a]
    if marked:
        entry["no_induction"] = marked
    for field, key, _default in USAGE_FIELDS[1:]:
        if field in usage:
            entry[key] = usage[field]
    if entry.get("allow_special_shapes"):
        output_slots = [a for a in args if a["role"] == "output"]
        assert len(output_slots) == 1 and len(entry["input_args"]) >= 1, (
            f"{name}: special_shapes requires an operator with at least one input and one output"
        )
        if incubator_mode:
            assert output_slots[0]["type"] == "(1)", (
                f"{name}: incubator special_shapes requires a (1)-typed output"
            )
    if entry.get("allow_as_domain"):
        assert len(entry["output_args"]) == 0 and len(entry["input_args"]) in (1, 2), (
            f"{name}: domain requires a one- or two-input relation with no output"
        )
    if "incubator_equality_head" in entry:
        assert len(entry["output_args"]) == 1 and len(entry["input_args"]) >= 1, (
            f"{name}: incubator_equality_head requires an operator with at least one input and one output"
        )
    if "incubator_back_reformulation" in entry:
        assert len(entry["output_args"]) == 1 and len(entry["input_args"]) >= 1, (
            f"{name}: incubator_back_reformulation requires an operator with at least one input and one output"
        )
        assert not (entry["incubator_back_reformulation"] and entry.get("incubator_equality_head") is False), (
            f"{name}: incubator_back_reformulation cannot be yes when incubator_equality_head is no"
        )
    return entry


def supplied_file(tag, anchor, name, supplied, compiled_configs):
    """@brief Check a batch's supplied conjectures and name the file the run's compile writes them to.

    @details
    The batch names a conjectures file `<name>.conjectures` of the run's MPL
    folder.  It must compile (the MPL editor's Compile shows its problems),
    and every conjecture in it must be stated under the batch's anchor, for
    the batch proves its goals under that anchor.  Its conjectures, numbered,
    go to `Conjectures<Tag>.txt` beside the batch config (`write_compiled`);
    the config's `external_conjectures_file` names that file.

    @param tag The batch's tag.
    @param anchor The batch's anchor.
    @param name The batch's `supplied_conjectures`: the name of a conjectures file of the run's MPL folder.
    @param supplied The `conjectures` of the MPL folder's check (`mpl_check.check_folder`).
    @param compiled_configs The run's `compiled_configs`: its config folder, relative to the project.
    @return The compiled file's path relative to the project.
    @invariant A file that is missing, does not compile or holds a conjecture under another anchor asserts.
    """
    assert isinstance(name, str) and name, f"{tag}: supplied_conjectures must name a conjectures file"
    assert supplied is not None, f"{tag}: its supplied conjectures need the MPL folder's check"
    assert name in supplied, (f"{tag}: its supplied conjectures {name} are not a conjectures file of the run's MPL folder "
                              f"({name}.conjectures); choose one under Basics")
    assert supplied[name]["ok"], f"{tag}: {name}.conjectures does not compile; the MPL editor's Compile shows why"
    for row in supplied[name]["rows"]:
        assert row["anchor"] == anchor, (f"{tag}: the conjecture on line {row['line']} of {name}.conjectures is stated under "
                                         f"{row['anchor']}, the batch's anchor is {anchor}")
    assert compiled_configs, f"{tag}: the run names no config folder for its supplied conjectures"
    return (PurePosixPath(compiled_configs) / CONJECTURES_FILE.format(tag=tag)).as_posix()


def check_output_folder(tag, field, value):
    """@brief Assert that a batch's output-folder setting names a folder inside its batch's folder.

    @details
    Every batch keeps its outputs in its own folder `files/runs/<run>/<batch>/`
    (the process's output root, `GL_OUTPUT_DIR`, while the batch runs), so a
    batch names its theorem, raw proof graph and background theorem folders
    relative to it, such as `theorems` or `incubator/raw_proof_graph`.  The
    finalization joins every batch's folders below one root, which the run's
    folder stands for in the compile's folder rules
    (`batch_folders.run_folder_problems`); there the run's `configs` folder
    holds its compiled configs and is no output folder of a batch.

    @param tag The batch tag, for the message.
    @param field The setting (`theorems_folder`, `raw_proof_graph_folder`, `background_theorems_folder`).
    @param value The setting's value.
    @return None.
    @invariant The value is relative, stays inside the batch's folder and does not start with `configs` (asserted).
    """
    path = PurePosixPath(value.replace("\\", "/"))
    assert not path.is_absolute() and ":" not in value and ".." not in path.parts and path.parts, \
        (f"{tag}: {field} names a folder relative to the batch's folder files/runs/<run>/<batch>/, such as theorems; "
         f"found {value!r}")
    assert path.parts[0] != model.CONFIGS_FOLDER, \
        f"{tag}: {field} cannot lie in the run's {path.parts[0]} folder; found {value!r}"


def batch_record(run, batch):
    """@brief The record a batch of a run compiles from: its name as the tag, then its config's settings.

    @details
    A batch compiles to `Config<Batch>.json` from the config it names
    (`model.config_of`); the config's settings stand in the record in their
    order, its name replaced by the batch's.  A run converted from the
    earlier format (`model.upgrade_run`) gives every batch the record its
    batch held there, so it compiles to the same config.

    @param run The run document.
    @param batch A batch of the run's tree (`name`, `config`).
    @return The record (`tag` first, then every config key but `name`).
    """
    config = model.config_of(run, batch)
    return dict({"tag": batch["name"]}, **{key: value for key, value in config.items() if key != "name"})


def compile_batch(batch, interfaces, definitions, mpl_folder, supplied=None, compiled_configs=None,
                  supplied_laws=None, as_batch=True):
    """@brief Compile one batch of a run into its config document.

    @details
    The record holds the batch's name as its tag and its config's settings
    (`batch_record`).  The checks of a batch name and of the folders its kind
    keeps (an incubator batch, named `Incubator<Base><n>`, the incubator
    folders) belong to a batch; a config no batch uses is checked without
    them (`as_batch` false), under its own name, so its problems and its
    compiled filter rules show on the run page before a batch uses it.

    @param batch The batch's record (`batch_record`), or a config's record with its name as the tag.
    @param interfaces The run's interface document.
    @param definitions Dict MPL name -> definition record.
    @param mpl_folder The run's MPL folder as the run file stores it; the config names it as `definitions_dir`,
        where the pipeline reads the batch's definition files.
    @param supplied The `conjectures` of the MPL folder's check; needed when the batch has supplied conjectures.
    @param compiled_configs The run's config folder; needed when the batch has supplied conjectures.
    @param supplied_laws The laws of its commutative operators the batch is supplied (`run_laws`): a law a
        precursor of the batch declares is not supplied again. None for a batch compiled on its own, which is
        supplied all its laws.
    @param as_batch True for a batch of the run; False for a config no batch uses.
    @return A pair (config dict, report dict) where the report carries the
        compiled filter rules for display next to the GUI controls.
    """
    by_name = interface_by_name(interfaces)
    tag = batch["tag"]
    if as_batch:
        check_tag(tag)
    model.check_known_keys(tag, batch, BATCH_KEYS)
    anchor = batch.get("anchor")
    assert anchor, f"{tag} has no anchor: choose one under Basics"
    assert anchor in by_name, f"{tag}: its anchor {anchor} has no interface in the run's MPL folder; the MPL editor gives it one"
    config = {"anchor_name": anchor, "definitions_dir": mpl_folder}
    for field, key in BATCH_SETTINGS:
        if field in batch:
            value = batch[field]
            if field == "generate_conjectures":
                assert isinstance(value, bool), f"{tag}: generate_conjectures must be on or off"
            elif field == "supplied_conjectures":
                value = supplied_file(tag, anchor, value, supplied, compiled_configs)
            else:
                assert isinstance(value, str) and value, f"{tag}: {field} must name a file or folder"
                check_output_folder(tag, field, value)
            config[key] = value
    # The folders the run cannot use (batch_folders.folder_problems): every run refuses them with the same sentence.
    # Which folders a batch keeps depends on its kind, named by the batch; a config no batch uses has no kind yet.
    if as_batch:
        problems = batch_folders.folder_problems(tag, batch.get("theorems_folder"), batch.get("raw_proof_graph_folder"),
                                                 batch.get("background_theorems_folder"))
        assert not problems, "; ".join(problems)
    used = [u["name"] for u in batch["mpls"]]
    assert len(set(used)) == len(used), f"{batch['tag']}: an MPL is listed twice"
    assert anchor in used, f"{batch['tag']}: the anchor {anchor} is not among the batch's MPLs"
    incubator_mode = bool(batch.get("prover", {}).get("incubator_mode", False))
    for usage in batch["mpls"]:
        model.check_known_keys(f"{tag}: {usage['name']}", usage, USAGE_KEYS)
        assert usage["name"] in by_name, f"{batch['tag']}: {usage['name']!r} has no interface in the run's MPL folder"
        config[usage["name"]] = expression_entry(
            by_name[usage["name"]], dict(usage, batch=tag), definitions, incubator_mode=incubator_mode
        )
    # The native compiler compiles a batch's definitions from the batch's own entries: an MPL whose body names an MPL
    # the batch does not use stops it ("Definition argument count mismatch"), so the batch must use that MPL too.
    for name in used:
        missing = [u for u in definitions[name]["uses"] if u not in used]
        assert not missing, (f"{tag}: {name} uses {', '.join(missing)}, which the batch does not use; "
                             f"use {'it' if len(missing) == 1 else 'them'} in the batch too")
    anchor_args = [a["name"] for a in by_name[anchor]["args"]]
    # The conjecturer runs only when the batch generates conjectures; a filter rule acts on MPLs active via count, special shapes, or domain.
    generated = ([] if batch.get("generate_conjectures") is False
                 else [u["name"] for u in batch["mpls"]
                       if (u.get("count") or 0) > 0 or u.get("special_shapes") or u.get("domain")])
    compiled_filters, report = filters.compile_filters(batch.get("filters", {}), by_name, used, anchor_args, generated)
    config.update(compiled_filters)
    parameters = {k: v for k, v in batch.get("conjecturer", {}).items()}
    assert set(parameters) <= set(catalog.CONJECTURER_BY_KEY), \
        f"{batch['tag']}: unknown conjecturer parameter {sorted(set(parameters) - set(catalog.CONJECTURER_BY_KEY))}"
    for key, value in parameters.items():
        check_parameter(tag, catalog.CONJECTURER_BY_KEY[key], value)
    if "max_operator_output_uses" in parameters:
        assert parameters["max_operator_output_uses"] >= 1, \
            f"{tag}: max_operator_output_uses must be at least 1, found {parameters['max_operator_output_uses']!r}"
    config["parameters"] = parameters
    check_cancellative_operators(batch, interfaces)
    check_operator_constants(batch, interfaces)
    check_equivalence_round(batch)
    laws = batch_laws(batch, interfaces)
    if laws:
        assert "in3" in used, f"{tag}: commutative operators need in3 among the batch's MPLs, whose inputs they swap"
    if supplied_laws is None:
        supplied_laws = laws
    assert set(supplied_laws) <= set(laws), f"{tag}: a supplied law that is not one of the batch's own laws"
    if supplied_laws:
        if "supplied_conjectures" not in batch:
            assert compiled_configs, f"{tag}: the run names no config folder for the laws of its commutative operators"
            config["external_conjectures_file"] = (PurePosixPath(compiled_configs)
                                                   / CONJECTURES_FILE.format(tag=tag)).as_posix()
    prover = {k: v for k, v in batch.get("prover", {}).items()}
    retired = sorted(set(prover) & set(model.RETIRED_PROVER_PARAMETERS))
    assert not retired, (f"{batch['tag']}: prover parameter {', '.join(retired)} is retired "
                         f"({'; '.join(model.RETIRED_PROVER_PARAMETERS[k] for k in retired)}); open the run in the "
                         "run configurator and Save, which writes the run without it")
    assert set(prover) <= set(catalog.PROVER_BY_KEY), \
        f"{batch['tag']}: unknown prover parameter {sorted(set(prover) - set(catalog.PROVER_BY_KEY))}"
    for key, value in prover.items():
        check_parameter(tag, catalog.PROVER_BY_KEY[key], value)
    config["prover_parameters"] = prover
    return config, report


def native_check_batch(anchor, uses, result, interfaces):
    """@brief The batch under which the MPL editor's Compile has the native compiler compile a folder's conjectures.

    @details
    A conjectures file belongs to no batch until a run gives it to one.  The
    check therefore compiles the conjectures of one anchor under a batch of
    their own: the anchor, the folder MPLs the conjectures use, every MPL
    those use in turn, and the atomic MPLs, with generation off.  The native
    compiler then knows every MPL the conjectures name, and compiles no
    other definition of the folder.

    @param anchor The anchor the conjectures start with; it compiles.
    @param uses The folder MPLs the conjectures use.
    @param result The folder's `mpl_check.check_folder` result: each MPL's `uses` and `ok`.
    @param interfaces The folder's interface document.
    @return The batch record, tagged `NATIVE_CHECK_TAG`, its MPLs in the order of the interface document.
    @invariant The anchor and every MPL the conjectures use, directly or in turn, compile (asserted).
    """
    needed, pending = set(), [anchor] + list(uses)
    while pending:
        name = pending.pop()
        if name in needed:
            continue
        assert result["mpls"][name]["ok"], f"{name} does not compile, so no conjecture that uses it is checked"
        needed.add(name)
        pending += result["mpls"][name]["uses"]
    return {"tag": NATIVE_CHECK_TAG, "anchor": anchor, "generate_conjectures": False,
            "mpls": [{"name": i["name"]} for i in interfaces["interfaces"]
                     if i["name"] in needed or i["name"] in model.ATOMIC_NAMES]}


def native_conjecture_problems(folder, interfaces, result):
    """@brief Have the native compiler compile a folder's conjectures and add each one it cannot compile to the check.

    @details
    The MPL editor's Compile and Save check every conjecture of the folder
    with the native compiler as well, so a conjecture the Python check
    accepts but the pipeline's compiler cannot compile is reported at its
    place, not when its batch starts.  For each anchor, the conjectures that
    pass the Python check are compiled under `native_check_batch`, its config
    written to a scratch config folder (`run_modes.check_supplied_rows`).

    @param folder The MPL folder as saved: Compile saves first.
    @param interfaces The folder's interface document; None only for a folder without conjectures to check.
    @param result A `mpl_check.check_folder` result of the same folder; changed in place.
    @return The result, with a problem at each conjecture the native compiler cannot compile
        (`mpl_check.with_conjecture_problems`).
    """
    groups, uses = {}, {}
    for name, entry in result["conjectures"].items():
        for k, row in enumerate(entry["rows"]):
            if row["numbered"] is not None:
                groups.setdefault(row["anchor"], []).append((name, k))
                uses.setdefault(row["anchor"], set()).update(entry["uses"])
    if not groups:
        return result
    assert interfaces is not None, "a folder with conjectures to check has its interfaces.json"
    definitions = {d["name"]: d for d in mpl_check.library(result)}
    from run_modes import check_supplied_rows
    found = []
    with tempfile.TemporaryDirectory(prefix="gl_native_check_") as directory:
        for anchor, entries in groups.items():
            # A file's uses cover all its conjectures; those of a conjecture with a problem may not compile.
            usable = {name for name in uses[anchor] if result["mpls"][name]["ok"]}
            config, _report = compile_batch(native_check_batch(anchor, usable, result, interfaces), interfaces,
                                            definitions, str(Path(folder).resolve()), None, Path(directory).as_posix())
            (Path(directory) / f"Config{NATIVE_CHECK_TAG}.json").write_text(model.dumps(config), encoding="utf-8")
            rows = [result["conjectures"][name]["rows"][k]["numbered"] for name, k in entries]
            for index, reason in check_supplied_rows(NATIVE_CHECK_TAG, rows, directory):
                found.append(entries[index] + (f"the native compiler cannot compile this conjecture: {reason}",))
    return mpl_check.with_conjecture_problems(result, found)


def check_supplied_natively(configs, rows, folder):
    """@brief Have the native compiler compile each batch's supplied conjectures under the batch's own compiled config.

    @details
    Every run checks its batches' supplied conjectures at its start
    (`run_modes.check_supplied_batches`), each against the batch's own config,
    and stops when one does not compile.  The run configurator's Save and Run
    compile the run first (`server.compile_saved`) and check the same way
    before they write the configs, so such a run stays a draft whose reason
    the run page shows, before any batch starts.  The batch's own config
    matters: the MPL editor's Compile checks a conjectures file under a batch
    of its own (`native_conjecture_problems`), which has neither the batch's
    other MPLs nor its parameters, and the native compiler can stop on a
    batch's definitions where that scratch batch compiles.

    @param configs The run's compiled configs (`compile_run`): batch name -> config.
    @param rows The batches' supplied conjectures (`compile_run`): batch name -> the text of its
        `Conjectures<Batch>.txt`, one numbered conjecture per line; empty when no batch has any.
    @param folder The run's MPL folder (`model.mpl_folder`): each checked config names it by its absolute path as
        `definitions_dir`, so the native compiler reads the folder the configurator compiled, whatever its working
        folder (`native_conjecture_problems` does the same).
    @return None.
    @invariant Each checked batch's definitions and every supplied conjecture of it compile natively (asserted,
        naming the batch and each conjecture that does not: `run_modes.check_supplied_rows` asserts when the batch's
        definitions stop the compiler before its conjectures).
    """
    from concurrent.futures import ThreadPoolExecutor
    from run_modes import check_supplied_rows
    if not rows:
        return
    with tempfile.TemporaryDirectory(prefix="gl_batch_check_") as directory:
        for name in rows:
            config = dict(configs[name], definitions_dir=Path(folder).resolve().as_posix())
            (Path(directory) / f"Config{name}.json").write_text(model.dumps(config), encoding="utf-8")
        # One native process per batch, side by side: each reads only its own config and rows.
        with ThreadPoolExecutor(max_workers=len(rows)) as pool:
            checks = {name: pool.submit(check_supplied_rows, name, text.splitlines(), directory)
                      for name, text in rows.items()}
        for name, check in checks.items():
            failures = check.result()
            assert not failures, f"{name}: the native compiler cannot compile " + "; ".join(
                f"supplied conjecture {index + 1}: {reason}" for index, reason in failures)


def batch_laws(batch, interfaces):
    """@brief The numbered laws of a batch's declared commutative operators.

    @details
    A batch's conjecturer parameter `commutative_operators` names anchor
    arguments; each gets its law `a op b = c ⇒ b op a = c` under the batch's
    anchor (`commutative_laws.commutative_laws`). The compile appends the laws
    to the batch's `Conjectures<Tag>.txt`, after its supplied conjectures, and
    the pipeline asserts after the batch that it proved them.

    @param batch The batch record of the run file; its anchor has an interface.
    @param interfaces The run's interface document.
    @return The laws, in declaration order; empty when the batch declares none.
    @invariant A name that is no argument of the anchor, or is declared twice, asserts.
    """
    operators = batch.get("conjecturer", {}).get("commutative_operators", [])
    by_name = interface_by_name(interfaces)
    assert batch.get("anchor") in by_name,         f"{batch['tag']}: its anchor {batch.get('anchor')} has no interface in the run's MPL folder; the MPL editor gives it one"
    arguments = [a["name"] for a in by_name[batch["anchor"]]["args"]]
    return commutative_laws.commutative_laws(batch["anchor"], arguments, operators)


def run_laws(run, interfaces):
    """@brief The laws each batch of a run is supplied: those of its config that no precursor of it declares.

    @details
    A law is a statement under the batch's anchor (`batch_laws`). Batches that
    share an anchor and declare the same commutative operator have the same
    law; on every root-to-tip path the first of them is supplied it and proves
    it (the pipeline asserts that, `commutative_laws.assert_laws_proved`). A
    batch below it holds it as a theorem of that precursor, so its
    conjecturer's fold still rests on a proved law, and it does not prove the
    same statement a second time: a second proof of an identical theorem
    could only cite the first, which the verifier counts as a theorem citing
    itself (D-735).  The precursors of a batch are its root path
    (`run_tree.precursors`); two branches below a fork each prove a law none
    of their common precursors declares.

    @param run The run document; its batches form one tree.
    @param interfaces The run's interface document.
    @return Dict batch name -> the laws that batch is supplied, in declaration order (possibly empty), in tree order.
    @invariant On every root-to-tip path every law of every batch is supplied to exactly one batch, the first that
        has it.
    """
    declared = {batch["name"]: batch_laws(batch_record(run, batch), interfaces) for batch in run["batches"]}
    precursors = run_tree.precursors(run["batches"])
    return {name: [law for law in declared[name] if not any(law in declared[p] for p in precursors[name])]
            for name in precursors}


def check_cancellative_operators(batch, interfaces):
    """@brief Assert that a batch's declared cancellative operators are distinct anchor arguments.

    @details
    A batch's conjecturer parameter `cancellative_operators` names anchor
    arguments whose operator's result and one input fix the other input. The
    prover resolves each name to its anchor position
    (`ce::resolveOperatorAnchorPositions`) and looks a known value up for an
    existence's witness in such an input before naming a new one; it asserts
    on a wrong name as well. Checking here reports the wrong name when the
    run configurator compiles, before any batch runs.

    @param batch The batch record of the run file; its anchor has an interface.
    @param interfaces The run's interface document.
    @return None.
    @invariant A name that is no argument of the anchor, or is declared twice, asserts.
    """
    operators = batch.get("conjecturer", {}).get("cancellative_operators", [])
    anchor = batch["anchor"]
    arguments = [a["name"] for a in interface_by_name(interfaces)[anchor]["args"]]
    for name in operators:
        assert name in arguments, \
            f"{batch['tag']}: the cancellative operator {name} is not an argument of {anchor} ({', '.join(arguments)})"
    assert len(set(operators)) == len(operators), f"{batch['tag']}: a cancellative operator is declared twice"


def check_operator_constants(batch, interfaces):
    """@brief Assert that a batch's declared units and zeros of operators are pairs of anchor arguments.

    @details
    A batch's conjecturer parameters `operator_units` and `operator_zeros` list
    entries `op=c`: an operator and its unit (e op x = x = x op e) or its zero
    (z op x = z = x op z), both arguments of the batch's anchor. The
    conjecturer resolves each name to its anchor position
    (`Conjecturer::resolveOperatorConstants`) and asserts on a wrong entry as
    well; checking here reports it when the run configurator compiles, before
    any batch runs (D-764).

    @param batch The batch record of the run file; its anchor has an interface.
    @param interfaces The run's interface document.
    @return None.
    @invariant An entry that is not op=c, a name that is no argument of the anchor, or an operator listed twice
               in one parameter asserts.
    """
    anchor = batch["anchor"]
    arguments = [a["name"] for a in interface_by_name(interfaces)[anchor]["args"]]
    for key in ("operator_units", "operator_zeros"):
        operators = []
        for entry in batch.get("conjecturer", {}).get(key, []):
            operator, sign, constant = entry.partition("=")
            assert sign and operator and constant, f"{batch['tag']}: {key} entry {entry!r} is not op=c"
            for name in (operator, constant):
                assert name in arguments, \
                    f"{batch['tag']}: {key} names {name}, not an argument of {anchor} ({', '.join(arguments)})"
            operators.append(operator)
        assert len(set(operators)) == len(operators), f"{batch['tag']}: {key} lists an operator twice"


def check_equivalence_round(batch):
    """@brief Assert that a batch with the equivalence round generates conjectures and is no incubator.

    @details
    The conjecturer parameter `equivalence_round` makes the batch's
    conjecturer write the lemmas of the literal classes its pool shows on the
    fact table, the pipeline prove them in a round of the batch's prover before
    its main run, and the merge keep one conjecture per statement up to the
    classes proved both ways (D-763). Without generation
    there is no pool to merge; an incubator batch makes the facts the round
    reads and is not meant for it. Checking here reports a wrong setting when
    the run configurator compiles, before any batch runs.

    @param batch The batch record of the run file.
    @return None.
    @invariant The switch on in a batch without generation or in an incubator batch asserts.
    """
    if not batch.get("conjecturer", {}).get("equivalence_round", False):
        return
    tag = batch["tag"]
    assert batch.get("generate_conjectures") is not False, \
        f"{tag}: the equivalence round merges generated conjectures; switch on Generate conjectures or switch it off"
    assert not batch.get("conjecturer", {}).get("incubator_mode", False) \
        and not batch.get("prover", {}).get("incubator_mode", False), \
        f"{tag}: an incubator batch has no equivalence round"


def external_anchors(run):
    """@brief The anchors whose theorems batches below them in the run's tree cite.

    @details
    The theorems a main batch proves reach every main batch below it in the
    tree, where the proof processing renames their anchor variables into
    citation form (`process_proof_graphs`, `config.external_anchors`).  So
    the external anchors are the anchors of every main batch (not an
    incubator) that has a main batch below it, in tree order: Peano's,
    Gauss's and FTA's in the run main, where FTA2 cites FTA1's theorems,
    ENT1 those of both and ENT2 those of all three.

    @param run The run document; its batches form one tree.
    @return The anchor names, each once, in tree order.
    """
    main = lambda name: not name.startswith("Incubator")
    below = {name: [] for name in run_tree.tree_order(run["batches"])}
    for name, before in run_tree.precursors(run["batches"]).items():
        for precursor in before:
            below[precursor].append(name)
    anchors = []
    for name in below:
        anchor = model.config_of(run, next(b for b in run["batches"] if b["name"] == name))["anchor"]
        if main(name) and any(main(other) for other in below[name]) and anchor not in anchors:
            anchors.append(anchor)
    return anchors


def compile_visu(run, interfaces, definitions):
    """@brief Compile the run's `ConfigVisu.json`, read by the proof processing, the proof books and the verifier.

    @details
    The stages after the prover handle the theorems of every batch at once,
    so they read one configuration for the whole run: every MPL of the run's
    MPL folder that compiles, with the fields they read (`VISU_FIELDS`: arity,
    slot types, the file, the interface line's signature, inputs, outputs,
    uniquely definable slots, symmetry) as the batch configs state them and,
    for the books' common notation, each folder MPL's notation, the
    folder as `definitions_dir`, and the run's `external_anchors`.  An MPL
    whose slots give names in proofs, an atomic one too, states them as
    `preferred_names` (slot name -> letters in order of preference), read by
    the proof processing (`preferred_names`). An anchor may also supply an
    `anchor_chapter_title` for its axioms chapter. The batch configs never
    carry this presentation metadata. It is
    compile output like the batch configs, never written by hand.

    @param run The run document.
    @param interfaces The run's interface document (its MPL folder's `interfaces.json`).
    @param definitions Definition index (`mpl_check.library`) of the run's MPL folder.
    @return The config document.
    """
    config = {"definitions_dir": run["mpl_folder"], "external_anchors": external_anchors(run)}
    for interface in interfaces["interfaces"]:
        name = interface["name"]
        if name in definitions and definitions[name]["ok"]:
            entry = expression_entry(interface, {"name": name}, definitions)
            if name not in model.ATOMIC_NAMES:
                assert "notation" in interface, f"{name} compiles without a notation"
                entry["notation"] = interface["notation"]
            letters = {a["name"]: preferred_names.letter_list(a[model.PREFERRED_NAME])
                       for a in interface["args"] if model.PREFERRED_NAME in a}
            if letters:
                entry["preferred_names"] = letters
            if "anchor_chapter_title" in interface:
                title = interface["anchor_chapter_title"]
                assert name.startswith("Anchor"), f"{name}: only an anchor can name an axioms chapter"
                assert isinstance(title, str) and title.strip(), f"{name}: anchor chapter title must be nonempty text"
                entry["anchor_chapter_title"] = title.strip()
            config[name] = {field: entry[field] for field in VISU_FIELDS if field in entry}
    return config


def check_tree(run):
    """@brief Assert the run's compile rules on its configs and its tree, and return its batches in tree order.

    @details
    A run's configs have names of their own (letters, digits and `_`) and
    the keys a config defines (`CONFIG_KEYS`).  Its batches form one tree
    (`run_tree.tree_order`: names of their own, parents that are batches, one
    root, no cycle), hold the keys a batch of the tree defines (`TREE_KEYS`)
    and name configs of the run; a batch's name is a batch tag (`check_tag`),
    and no two differ only in capitals, since a name names the batch's
    folder.  Only a tip holds a shortcut choice, from 1 to the length of its
    root path (`run_tree.shortcut_count`).  Every root-to-tip path is a run
    the pipeline can run (`run_modes.batch_schedule`: incubators before
    their main batch, named as it reads them).  A config may be unused.

    @param run The run document.
    @return The batch names in tree order.
    @invariant Every rule holds (asserted, with the message the run page shows).
    """
    names = [config.get("name") for config in run["configs"]]
    for config in run["configs"]:
        name = config.get("name")
        assert isinstance(name, str) and NAME.fullmatch(name), \
            f"the config name {name!r} may use letters, digits and _ only"
        model.check_known_keys(f"config {name}", config, CONFIG_KEYS)
    twice = sorted({name for name in names if names.count(name) > 1})
    assert not twice, f"the config name {', '.join(twice)} is used twice; every config has a name of its own"
    order = run_tree.tree_order(run["batches"])
    for batch in run["batches"]:
        model.check_known_keys(f"batch {batch['name']}", batch, TREE_KEYS)
        check_tag(batch["name"])
        assert batch.get("config") in names, \
            f"batch {batch['name']}: its config {batch.get('config')!r} is no config of the run"
    # A name names the batch's folder, and two names that differ only in capitals name one folder on Windows and macOS.
    assert len({name.lower() for name in order}) == len(order), \
        f"two batch names differ only in capitals, so they would name one folder: {sorted(order, key=str.lower)}"
    ends = run_tree.tips(run["batches"])
    for batch in run["batches"]:
        if model.SHORTCUT_KEY in batch:
            assert batch["name"] in ends, (f"batch {batch['name']} holds a shortcut choice, but only a branch's tip "
                                           f"does; its branch continues below it")
        if model.BOOK_TITLE_KEY in batch:
            assert batch["name"] in ends, (f"batch {batch['name']} holds a book title, but only a branch's tip does; "
                                           f"its branch continues below it")
    from run_modes import batch_schedule
    for tip in ends:
        run_tree.shortcut_count(run["batches"], tip)
        run_tree.book_title(run["batches"], tip)
        batch_schedule(run_tree.root_path(run["batches"], tip))
    return order


def compile_run(run, interfaces, definitions=None, supplied=None):
    """@brief Compile every batch of a run, the run's `ConfigVisu.json` and its batches' supplied conjectures.

    @details
    The run's configs and tree are checked first (`check_tree`).  Each batch
    then compiles on its own from its config (`batch_record`,
    `compile_batch`), with the laws no precursor of it declares
    (`run_laws`); a config no batch uses is checked on its own as well
    (`compile_batch` with `as_batch` false), so its problems and its
    compiled filter rules show on the run page.  Then the run's batch
    folders are checked together (`batch_folders.run_folder_problems`), and a
    run whose folders the run cannot use together does not compile.  A
    batch names its folders relative to its own folder
    `files/runs/<run>/<batch>/`; the rules compare them below the run's
    folder, which holds the run's config folder (`files/runs/<run>/configs`,
    D-696).

    @param run The run document.
    @param interfaces The run's interface document.
    @param definitions Optional definition index (`mpl_check.library`); read from the run's MPL folder when omitted.
    @param supplied The `conjectures` of the same check, given with `definitions`.
    @return A triple (dict batch name -> config, the batches' names in tree order and `Visu`; dict config name ->
        filter report; dict batch name -> the text of its `Conjectures<Batch>.txt`, one numbered conjecture per
        line, for every batch with supplied conjectures or supplied laws: the supplied conjectures, then the laws of
        its commutative operators that no precursor of it declares, `run_laws`).
    """
    if definitions is None:
        result = mpl_check.check_saved_folder(model.mpl_folder(run))
        definitions = {d["name"]: d for d in mpl_check.library(result)}
        supplied = result["conjectures"]
    model.check_known_keys("the run", run, RUN_KEYS)
    # The memory limits are checked here but compiled nowhere: main.py passes them to the prover in its environment.
    for key in model.MEMORY_LIMITS:
        model.memory_limit_gib(run, key)
    order = check_tree(run)
    configs, reports, rows = {}, {}, {}
    supplied_laws = run_laws(run, interfaces)
    records = {batch["name"]: batch_record(run, batch) for batch in run["batches"]}
    used = {}
    for name in order:
        batch = next(b for b in run["batches"] if b["name"] == name)
        record, laws = records[name], supplied_laws[name]
        configs[name], report = compile_batch(record, interfaces, definitions, run["mpl_folder"], supplied,
                                              run.get("compiled_configs"), laws)
        used.setdefault(batch["config"], report)
        if "supplied_conjectures" in record or laws:
            given = supplied[record["supplied_conjectures"]]["rows"] if "supplied_conjectures" in record else []
            rows[name] = "".join(row["numbered"] + "\n" for row in given) + "".join(law + "\n" for law in laws)
    for config in run["configs"]:
        if config["name"] in used:
            reports[config["name"]] = used[config["name"]]
        else:
            record = dict({"tag": config["name"]}, **{key: value for key, value in config.items() if key != "name"})
            _document, reports[config["name"]] = compile_batch(record, interfaces, definitions, run["mpl_folder"],
                                                               supplied, run.get("compiled_configs"), None,
                                                               as_batch=False)
    # The run's folders together (batch_folders.run_folder_problems): compared below the run's folder, as the
    # finalization's view joins them, every batch folder is a folder of its own, of one kind, in no other folder
    # of the run. The run's folder holds its config folder.
    assert "compiled_configs" in run, "the run names no config folder (compiled_configs)"
    problems = batch_folders.run_folder_problems(
        model.compiled_dir(run).parent,
        [(name, records[name].get("theorems_folder"), records[name].get("raw_proof_graph_folder")) for name in order],
        [model.mpl_folder(run)], [model.compiled_dir(run)])
    assert not problems, "; ".join(problems)
    configs[VISU_TAG] = compile_visu(run, interfaces, definitions)
    return configs, reports, rows


def write_compiled(run, configs, rows):
    """@brief Write the compiled configs and supplied conjectures into the run's config folder, removing those of deleted batches.

    @details
    The folder is the run file's `compiled_configs` (a run compiles into its
    own folder, `files/runs/<run>/configs`), `ConfigVisu.json` included; a
    batch with supplied conjectures gets `Conjectures<Tag>.txt`.

    @param run The run document.
    @param configs Dict tag -> config document.
    @param rows Dict batch tag -> text of its compiled supplied conjectures (`compile_run`).
    @return The list of files that changed.
    """
    folder = model.compiled_dir(run)
    changed = []
    for tag, config in configs.items():
        if tag != VISU_TAG:
            check_tag(tag)
        path = folder / f"Config{tag}.json"
        if model.write_text_if_changed(path, model.dumps(config)):
            changed.append(path.name)
    for tag, text in rows.items():
        path = folder / CONJECTURES_FILE.format(tag=tag)
        if model.write_text_if_changed(path, text):
            changed.append(path.name)
    for stale in folder.glob("Config*.json"):
        if stale.stem[len("Config"):] not in configs:
            stale.unlink()
            changed.append(stale.name)
    for stale in folder.glob(CONJECTURES_FILE.format(tag="*")):
        if stale.name not in {CONJECTURES_FILE.format(tag=tag) for tag in rows}:
            stale.unlink()
            changed.append(stale.name)
    return changed


def check_compiled(run, interfaces):
    """@brief Assert that the run's config folder holds exactly what the run compiles to.

    @details
    `main.py --run` calls this before pointing the pipeline at the folder, so a
    run file edited after its last compile, or a compiled config edited by
    hand, stops the run instead of running something else than the run file
    says.  Open the run in the GUI (or `python python/gui.py --compile <run>`) to
    compile it.

    @param run The run document.
    @param interfaces The run's interface document.
    @return The batch names in tree order (`run_tree.tree_order`).
    """
    configs, _, rows = compile_run(run, interfaces)
    differing = compiled_differences(run, configs, rows)
    assert not differing, (f"{model.compiled_dir(run)} is not what the run compiles to ({', '.join(differing)}); "
                           "compile the run")
    return run_tree.tree_order(run["batches"])


def compiled_differences(run, configs, rows):
    """@brief The files of a run's config folder that are not what the run compiles to.

    @details
    A run compiles to one `Config<Batch>.json` per batch and `ConfigVisu.json`,
    and to a `Conjectures<Batch>.txt` per batch with supplied conjectures or
    commutative operators (`compile_run`).  A file differs when it is missing,
    when its text is not the compiled text, or when it is a config or a
    supplied-conjectures file the run does not compile to (one of a removed
    batch).  The run file is not the only input: the MPL folder can change
    after a compile, for instance a batch's conjectures file saved in the MPL
    editor, and leave the folder out of date while the run file is not.
    `check_compiled` asserts that nothing differs; the run page names what
    does (`server.check_run`) and offers Save, which compiles again.

    @param run The run document.
    @param configs Dict tag -> config document: `compile_run`'s first result for the run.
    @param rows Dict batch tag -> text of its `Conjectures<Tag>.txt`: `compile_run`'s third result.
    @return The names of the differing files, sorted; empty when the folder holds exactly what the run compiles to.
    """
    folder = model.compiled_dir(run)
    wanted = {f"Config{tag}.json": model.dumps(config) for tag, config in configs.items()}
    wanted.update({CONJECTURES_FILE.format(tag=tag): text for tag, text in rows.items()})
    present = {path.name for pattern in ("Config*.json", CONJECTURES_FILE.format(tag="*")) for path in folder.glob(pattern)}
    differing = {name for name, text in wanted.items()
                 if name not in present or (folder / name).read_text(encoding="utf-8") != text}
    return sorted(differing | (present - set(wanted)))
