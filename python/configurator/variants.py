# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A saved run variant: everything that belongs to a run, in a folder of the user's choice.

The run configurator's menu saves the saved state of a run into a new folder
and loads such a folder back into the project.  The folder holds

* `run.json`, the run file;
* `mpls/<Name>.mpl`, `mpls/interfaces.json` and `mpls/<name>.conjectures`,
  the run's MPL folder with the conjectures its batches are given;
* `configs/Config<Tag>.json` and `configs/Conjectures<Tag>.txt`, the batch
  configs and supplied conjectures compiled from them (only a run that
  compiles is saved);
* `gl_run_variant.json`, the manifest listing them, written last.

Loading copies the run file and the MPL folder's files to their places (the
MPL folder the run file names); the configs are compiled again from them, so
a loaded run is always one the current compiler accepts.
"""

import json
import re
import shutil
import time
from pathlib import Path

from configurator import compiler
from configurator import model
from configurator import mpl_check

FORMAT = "gl-run-variant-3"
MANIFEST = "gl_run_variant.json"
_DEFINITION_NAME = re.compile(r"^[A-Za-z0-9_]+$")


def folder_suggestion(run_name):
    """@brief A new folder for saving a run: `<Documents>/GL run variants/<run>_<date>_<time>`.

    @param run_name The run's name.
    @return The suggested folder path (it need not exist).
    """
    documents = Path.home() / "Documents"
    base = documents if documents.is_dir() else Path.home()
    return base / "GL run variants" / f"{run_name}_{time.strftime('%Y%m%d_%H%M')}"


def entries(run_name, run):
    """@brief The files of a run variant other than its configs: role, key, project path and folder path.

    @param run_name The run's name.
    @param run The run document.
    @return A list of dicts with `role` (run, interfaces, definition, conjectures), `key`, `target` (absolute
        path) and `path` (relative path inside the variant folder).
    """
    folder = model.mpl_folder(run)
    found = [{"role": "run", "key": run_name, "target": model.run_dir(run_name) / "run.json", "path": "run.json"}]
    if (folder / model.INTERFACES_FILE).is_file():
        found.append({"role": "interfaces", "key": model.INTERFACES_FILE, "target": folder / model.INTERFACES_FILE,
                      "path": f"mpls/{model.INTERFACES_FILE}"})
    for path in sorted(folder.glob("*.mpl")):
        found.append({"role": "definition", "key": path.stem, "target": path, "path": f"mpls/{path.name}"})
    for path in sorted(folder.glob("*" + mpl_check.CONJECTURES_SUFFIX)):
        found.append({"role": "conjectures", "key": path.name[:-len(mpl_check.CONJECTURES_SUFFIX)], "target": path,
                      "path": f"mpls/{path.name}"})
    return found


def save(run_name, folder):
    """@brief Write the saved state of a run into a new folder.

    @details
    The folder must not exist yet or be empty, so nothing is ever
    overwritten.  Only a run that compiles is saved, its configs compiled
    from the saved files; the check comes before anything is written.

    @param run_name The run's name.
    @param folder Absolute path of the folder to create.
    @return The manifest written.
    """
    folder = Path(folder)
    assert folder.is_absolute(), f"choose a complete folder path, found {str(folder)!r}"
    assert not folder.exists() or (folder.is_dir() and not any(folder.iterdir())), \
        f"{folder} is not empty; choose a new folder"
    run = model.load_run(run_name)
    configs, _reports, rows = compiler.compile_run(run, model.folder_interfaces(model.mpl_folder(run)))
    files = entries(run_name, run)
    for entry in files:
        assert entry["target"].is_file(), f"{entry['target']} is missing"
        destination = folder / entry["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(entry["target"], destination)
    listed = [{"role": e["role"], "key": e["key"], "path": e["path"]} for e in files]
    for tag, config in configs.items():
        path = f"configs/Config{tag}.json"
        model.write_text_if_changed(folder / path, model.dumps(config))
        listed.append({"role": "config", "key": tag, "path": path})
    for tag, text in rows.items():
        path = f"configs/{compiler.CONJECTURES_FILE.format(tag=tag)}"
        model.write_text_if_changed(folder / path, text)
        listed.append({"role": "config", "key": tag, "path": path})
    manifest = {"format": FORMAT, "run": run_name, "mpl_folder": run["mpl_folder"],
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": listed}
    model.write_text_if_changed(folder / MANIFEST, model.dumps(manifest))
    return manifest


def read_manifest(folder):
    """@brief Read a variant folder's manifest and check it.

    @param folder The variant folder.
    @return The manifest.
    """
    path = Path(folder) / MANIFEST
    assert Path(folder).is_absolute(), f"choose a complete folder path, found {str(folder)!r}"
    assert path.is_file(), f"{folder} holds no saved run (no {MANIFEST})"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest.get("format") == FORMAT, f"{path} is not a GL run variant of this version ({FORMAT})"
    for entry in manifest["files"]:
        relative = Path(entry["path"])
        assert not relative.is_absolute() and ".." not in relative.parts, f"{entry['path']!r} leaves the folder"
        assert (Path(folder) / relative).is_file(), f"{folder}: {entry['path']} is missing"
    return manifest


def target_of(manifest, entry):
    """@brief The project path a variant file is loaded to.

    @param manifest The variant's manifest.
    @param entry One file entry of the manifest (not a config).
    @return The absolute project path.
    """
    role, key = entry["role"], entry["key"]
    if role == "run":
        return model.run_dir(key) / "run.json"
    if role == "interfaces":
        return model.folder_path(manifest["mpl_folder"]) / model.INTERFACES_FILE
    if role == "definition":
        assert _DEFINITION_NAME.match(key), f"invalid definition name {key!r}"
        return model.folder_path(manifest["mpl_folder"]) / f"{key}.mpl"
    assert role == "conjectures", f"unknown file role {role!r}"
    assert mpl_check.valid_conjectures_name(key), f"invalid conjectures file name {key!r}"
    return model.folder_path(manifest["mpl_folder"]) / f"{key}{mpl_check.CONJECTURES_SUFFIX}"


def runs_using(mpl_folder, except_run):
    """@brief The other runs whose MPL folder is the given one (stored form)."""
    folder = model.folder_path(mpl_folder).resolve()
    return [r for r in model.list_runs() if r != except_run and model.mpl_folder(model.load_run(r)).resolve() == folder]


def inspect(folder):
    """@brief What loading a variant folder would change in the project.

    @param folder The variant folder.
    @return A dict with the run name, the save time, the MPL folder and one change per file: its role, key,
        path, `status` (new, same, differs) and, for the folder's interfaces, the other runs on the folder.
    """
    manifest = read_manifest(folder)
    changes = []
    for entry in manifest["files"]:
        if entry["role"] == "config":
            continue
        target = target_of(manifest, entry)
        source = (Path(folder) / entry["path"]).read_bytes()
        status = "new" if not target.exists() else "same" if target.read_bytes() == source else "differs"
        change = {"role": entry["role"], "key": entry["key"], "target": str(target), "status": status}
        if entry["role"] == "interfaces":
            change["shared_with"] = runs_using(manifest["mpl_folder"], manifest["run"])
        changes.append(change)
    return {"run": manifest["run"], "saved_at": manifest["saved_at"], "mpl_folder": manifest["mpl_folder"],
            "changes": changes}


def load(folder):
    """@brief Copy a variant's run file and MPL folder files to their places.

    @details
    The configs are not copied: the caller compiles the loaded run, so its
    configs are always what the current compiler makes of it.

    @param folder The variant folder.
    @return The loaded run's name.
    """
    manifest = read_manifest(folder)
    for entry in manifest["files"]:
        if entry["role"] == "config":
            continue
        target = target_of(manifest, entry)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(folder) / entry["path"], target)
    return manifest["run"]
