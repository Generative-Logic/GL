# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Package marker for the Python unit-test suite.

The verifier-side test layer lives entirely under this package; see
``tests/test_harness.py`` for the registry + runner + fixtures and each
``tests/test_verifier_<group>.py`` for the per-tag-group failure tests.
The full-suite entry point is ``python tests/test_harness.py``; each
``test_verifier_<group>.py`` is also standalone-runnable for development.
"""

import sys as _sys
from pathlib import Path as _Path

# The modules under test live in python/; every route into the tests imports this package first.
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "python"))
