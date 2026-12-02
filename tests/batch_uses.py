# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""A test batch's MPL list completed with every MPL its MPLs use, so the run configurator compiles it.

The configurator refuses a batch that lacks an MPL one of its MPLs uses (`compiler.compile_batch`): the native
compiler compiles a batch's definitions from the batch's own entries and stops on such a batch. Tests that state
a small batch name only the MPLs they are about; `with_uses` appends the rest, each with count 0, after them.
"""
import functools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from configurator import mpl_check  # noqa: E402


@functools.lru_cache(maxsize=1)
def _uses():
    """Each MPL of the project's MPL folder, files/definitions, with the folder MPLs its body names."""
    return {name: info["uses"] for name, info in mpl_check.check_saved_folder(ROOT / "files" / "definitions")["mpls"].items()}


def with_uses(mpls):
    """The MPL list `mpls`, then every folder MPL its MPLs use, in turn, that it does not list, each with count 0."""
    uses = _uses()
    listed = [m["name"] for m in mpls]
    added, todo = [], list(listed)
    while todo:
        for used in uses.get(todo.pop(0), []):
            if used not in listed and used not in added:
                added.append(used)
                todo.append(used)
    return [dict(m) for m in mpls] + [{"name": name, "count": 0} for name in added]
