#!/bin/sh
# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschraenkt).
# Licensed under the Business Source License 1.1 - see the LICENSE file.
# Production use requires a commercial license - see https://generative-logic.com/license.
# Contributions require CLA - see CONTRIBUTING.md.
#
# Double-click installer of the GL GUI on macOS (Finder opens it in Terminal):
# puts the "Generative Logic" launcher in this folder, and nowhere else
# (python3 python/gui.py --install-shortcut), then serves the GUI from this Terminal
# window; closing the window stops the GUI. Needs Python 3.10 or newer.
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null 2>&1; then
    echo "Generative Logic needs Python 3.10 or newer: https://www.python.org/downloads/"
    exit 1
fi
if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
    echo "Generative Logic needs Python 3.10 or newer; python3 is $(python3 --version 2>&1)."
    exit 1
fi
python3 python/gui.py --install-shortcut || exit 1
echo "Done: the Generative Logic launcher is in this folder."
exec python3 python/gui.py
