# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""The project MPL folder's notations, read for `visu_helpers.ReadableForm` as the books read them."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

import visu_helpers  # noqa: E402


def project_notations():
    """The notations of `files/definitions/interfaces.json`, the atomic MPLs' included, parsed."""
    document = json.loads((ROOT / "files" / "definitions" / "interfaces.json").read_text(encoding="utf-8"))
    return visu_helpers.reading_notations((entry["name"], [slot["name"] for slot in entry["args"]], entry["notation"])
                                          for entry in document["interfaces"] if entry.get("notation"))


NOTATIONS = project_notations()


def project_slot_letters():
    """The letters each slot of the project's MPLs gives its variables, from `files/runs/main/configs/ConfigVisu.json`, as the
    books read them (`generate_full_proof_graph._slot_letters`)."""
    from configuration_reader import configuration_reader
    import expression_utils
    config = configuration_reader(ROOT / "files" / "runs" / "main" / "configs" / "ConfigVisu.json")
    return visu_helpers.reading_letters((name, tuple(expression_utils.get_args(entry.short_mpl_raw)), entry.preferred_names)
                                        for name, entry in config.data.items())


SLOT_LETTERS = project_slot_letters()
