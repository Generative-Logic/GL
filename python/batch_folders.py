# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The theorems and raw proof-graph folders a batch may name.

A batch's config names where it reads and writes its conjecture and theorem
lists (`theorems_folder`) and its proof chapters (`raw_proof_graph_folder`),
relative to its own folder `files/runs/<run>/<batch>/`, its output root while
it runs (D-696, I-377, D-799); the run page offers both
on a batch's Basics tab. A main batch may keep the standard folders or name
folders of its own: the run composes its pool there from the batches before
it, the registry migration rewrites it, and the main book reads it in the
view that joins the run's batches below one root (`run_tree.replay`). The
incubator batches use the incubator folders, which the run seeds, converts
and builds the incubator book from, so an incubator keeps them and a main
batch stays out of them. No batch names a background theorems folder: no
proof book reads one. The run page's compile and the run's start refuse a
batch whose folders break these rules (`folder_problems`).

The view joins every batch's folders below one root, and a generating batch's
conjecturer removes from its theorems folder every file and folder but the
run's lists. So, compared below one root, every batch folder is a folder of
its own that the run keeps nothing else in, one folder holds theorem lists or
proof chapters but never both, and no folder of the run lies in another. The
run page's compile and the run's start refuse a run whose folders break these
rules (`run_folder_problems`). A batch's folders lie in its subfolder, which
the run makes fresh for every batch, so no file of the user's can be in one.
"""

from pathlib import Path, PurePosixPath

MAIN_THEOREMS = "theorems"
MAIN_RAW = "raw_proof_graph"
INCUBATOR_THEOREMS = "incubator/theorems"
INCUBATOR_RAW = "incubator/raw_proof_graph"
THEOREMS_KIND = "theorems folder"
RAW_KIND = "raw proof-graph folder"

# The folders a batch uses for its lists or chapters when its config names none, relative to its folder, with their
# kinds; the incubator batches use the incubator folders.
STANDARD_FOLDERS = (
    (MAIN_THEOREMS, THEOREMS_KIND, f"the run's theorems folder {MAIN_THEOREMS}"),
    (MAIN_RAW, RAW_KIND, f"the run's raw proof-graph folder {MAIN_RAW}"),
    (INCUBATOR_THEOREMS, THEOREMS_KIND, f"the incubator batches' theorems folder {INCUBATOR_THEOREMS}"),
    (INCUBATOR_RAW, RAW_KIND, f"the incubator batches' raw proof-graph folder {INCUBATOR_RAW}"),
)

# The folders the run keeps something else in, relative to a batch's folder or the view's root (D-696): the run's
# compiled configs, the compiled registries, the simple facts and the proof books' processed and full graphs.
RESERVED_FOLDERS = (
    ("configs", "the run's config folder"),
    ("GL_binaries", "the compiled registries"),
    ("simple_facts", "the simple facts"),
    ("processed_proof_graph", "the main proof book"),
    ("full_proof_graph", "the main proof book"),
    ("incubator/processed_proof_graph", "the incubator proof book"),
    ("incubator/full_proof_graph", "the incubator proof book"),
)


def resolved(root, folder, default):
    """@brief A batch's folder as one absolute path.

    @details
    The config names the folder relative to the batch's folder, or names
    none, which is the default folder. Resolving makes two spellings of one folder
    equal (`./theorems/`, `theorems`); an absolute folder stays itself.

    @param root The root the folders are compared below.
    @param folder The folder the config names, or None.
    @param default The folder a config that names none uses.
    @return The absolute, resolved folder.
    """
    return (Path(root) / (folder or default)).resolve()


def folder_problems(tag, theorems_folder, raw_folder, background_folder):
    """@brief Why a run cannot use a batch's folders; empty when it can.

    @details
    No batch names a background theorems folder: the prover would take the
    theorems of that folder as proved, but no proof book reads it, so they
    would stand in the batch's chapters without a proof. An incubator batch
    (tag `Incubator<Base><n>`) keeps `incubator/theorems` and
    `incubator/raw_proof_graph`. A main batch keeps the standard folders or
    folders of its own, but not an incubator folder. Every folder is named
    relative to the batch's folder, so the rules compare the names, written
    with `/` (`./theorems/` is `theorems`); the compile refuses a folder that
    leaves the batch's folder (`compiler.check_output_folder`). Each problem is
    one sentence that names the batch, the folder it must keep and the value
    it has.

    @param tag The batch tag.
    @param theorems_folder The batch's `theorems_folder`, or None.
    @param raw_folder The batch's `raw_proof_graph_folder`, or None.
    @param background_folder The batch's `background_theorems_folder`, or None.
    @return The problems, in the order background, theorems folder, raw folder.
    """
    def shown(folder, default):
        return folder or f"{default} (the default)"

    theorems = PurePosixPath((theorems_folder or MAIN_THEOREMS).replace("\\", "/"))
    raw = PurePosixPath((raw_folder or MAIN_RAW).replace("\\", "/"))
    problems = []
    if background_folder:
        problems.append(f"{tag}: a background theorems folder ({background_folder}) is not supported: no proof book "
                        f"reads it, so the theorems the batch took from it would stand without a proof; batches that "
                        f"build on each other share a theorems folder")
    if tag.startswith("Incubator"):
        if theorems != PurePosixPath(INCUBATOR_THEOREMS):
            problems.append(f"{tag}: an incubator batch keeps its theorems in {INCUBATOR_THEOREMS}, not "
                            f"{shown(theorems_folder, MAIN_THEOREMS)}")
        if raw != PurePosixPath(INCUBATOR_RAW):
            problems.append(f"{tag}: an incubator batch writes its proof chapters to {INCUBATOR_RAW}, not "
                            f"{shown(raw_folder, MAIN_RAW)}")
        return problems
    if theorems == PurePosixPath(INCUBATOR_THEOREMS):
        problems.append(f"{tag}: {INCUBATOR_THEOREMS} is the incubator batches' theorems folder; a main batch keeps "
                        f"{MAIN_THEOREMS} or a folder of its own")
    if raw == PurePosixPath(INCUBATOR_RAW):
        problems.append(f"{tag}: {INCUBATOR_RAW} is the incubator batches' proof-chapter folder; a main batch keeps "
                        f"{MAIN_RAW} or a folder of its own")
    return problems


def run_folder_problems(root, batches, mpl_folders, config_folders):
    """@brief Why a run cannot use its batches' folders together; empty when it can.

    @details
    The finalization's view joins every batch's folders below one root
    (`run_tree.replay`), and a generating batch's conjecturer removes from
    its theorems folder every file and folder but the run's lists
    (`keptByTheoremsFolderCleanup` in `conjecturer.cpp`). So, compared below
    one root, every batch folder is a folder of its own inside it: not the
    root itself, no folder outside it, and neither one of, nor a folder in,
    nor a folder around a folder the run keeps something else in: the run's
    MPL folders, its config folders and `RESERVED_FOLDERS`. One folder holds
    theorem lists or proof chapters, never both: a raw folder is no theorems
    folder of the run, the shared ones of `STANDARD_FOLDERS` included, and the
    reverse. No folder of the run lies in another, since clearing the outer one
    would remove or refuse the inner one. Batches of one kind may share a
    folder. Folders are compared resolved (`resolved`), so two spellings of
    one folder are one folder.

    Each problem is one sentence that names the batch, its folder and the
    folder it collides with. A folder gets its first problem only, and a
    folder with a problem takes no part in the later comparisons, so one
    wrong folder is reported once.

    @param root The root the batches' folders are compared below, the run's
           folder `files/runs/<run>` (it holds the run's config folder).
    @param batches The run's batches in run order, each a tuple
           `(tag, theorems_folder, raw_folder)` with the folders as the batch
           config names them, relative to the batch's folder, None for the
           default.
    @param mpl_folders The folders the run's batches read their MPLs in, as
           absolute paths.
    @param config_folders The folders of the run's compiled batch configs, as
           absolute paths; empty for a run that is compiled but not written.
    @return The problems, in run order, a batch's theorems folder before its
            raw folder.
    @see folder_problems
    """
    root = Path(root).resolve()
    reserved = {}
    for folder, description in ([(Path(f).resolve(), "the run's MPL folder") for f in mpl_folders]
                                + [(Path(f).resolve(), "the run's config folder") for f in config_folders]
                                + [(resolved(root, f, None), d) for f, d in RESERVED_FOLDERS]):
        reserved.setdefault(folder, description)
    used = [(resolved(root, folder, None), kind, description) for folder, kind, description in STANDARD_FOLDERS]
    clears = "the run clears a batch's folders, so each is a folder of its own inside the run's folder"
    apart = "a batch folder stays apart from every folder the run keeps something else in"
    nested = "no folder of the run lies in another, since clearing the outer one would remove or refuse the inner one"

    def relation(folder, other):
        """How `folder` stands to `other`: "is", "lies in", "holds", or "" when they are apart."""
        if folder == other:
            return "is"
        if other in folder.parents:
            return "lies in"
        return "holds" if folder in other.parents else ""

    def path_of(folder):
        """A folder as messages name it: relative to the run's folder inside it, else absolute."""
        return folder.relative_to(root).as_posix() if root in folder.parents else str(folder)

    def collisions(folder, kind):
        """Every reason the folder cannot be a batch folder of `kind`, the gravest first."""
        if root not in folder.parents:
            yield f"is no folder of its own inside the run's folder; {clears}"
        for other, description in reserved.items():
            how = relation(folder, other)
            if how:
                yield f"{how} {description} ({path_of(other)}); {apart}"
        for other, other_kind, description in used:
            how = relation(folder, other)
            if how == "is" and kind != other_kind:
                yield f"is {description}; one folder holds theorem lists or proof chapters, never both"
            elif how in ("lies in", "holds"):
                yield f"{how} {description}; {nested}"

    problems = []
    for tag, theorems_folder, raw_folder in batches:
        for named, default, kind in ((theorems_folder, MAIN_THEOREMS, THEOREMS_KIND), (raw_folder, MAIN_RAW, RAW_KIND)):
            folder, shown = resolved(root, named, default), named or f"{default} (the default)"
            found = list(collisions(folder, kind))
            if found:
                problems.append(f"{tag}: its {kind} {shown} {found[0]}")
            elif not any(other == folder and other_kind == kind for other, other_kind, _ in used):
                used.append((folder, kind, f"{tag}'s {kind} {shown}"))
    return problems
