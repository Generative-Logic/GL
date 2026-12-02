# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt)
#
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Tests for ``run_modes.batch_tracks_history`` and ``family_tracks_history`` —
the pipeline's reading of the prover parameter ``trackHistory``."""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

import run_modes  # noqa: E402


def _configs(folder: Path, settings: dict) -> None:
    """Write one ``Config<Tag>.json`` per tag; ``None`` leaves the key out."""
    for tag, value in settings.items():
        prover = {} if value is None else {"trackHistory": value}
        (folder / f"Config{tag}.json").write_text(
            json.dumps({"prover_parameters": prover}), encoding="utf-8")


def _with_config_dir(folder: Path, test) -> None:
    previous = os.environ.get("GL_CONFIG_DIR")
    os.environ["GL_CONFIG_DIR"] = str(folder)
    try:
        test()
    finally:
        if previous is None:
            del os.environ["GL_CONFIG_DIR"]
        else:
            os.environ["GL_CONFIG_DIR"] = previous


def test_batch_reads_track_history_with_native_default() -> None:
    """Off and on are read as configured; a missing key keeps history."""
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        _configs(folder, {"A": False, "B": True, "C": None})

        def check():
            assert run_modes.batch_tracks_history("A") is False
            assert run_modes.batch_tracks_history("B") is True
            assert run_modes.batch_tracks_history("C") is True
        _with_config_dir(folder, check)


def test_batch_rejects_a_non_boolean_setting() -> None:
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        _configs(folder, {"A": 0})

        def check():
            try:
                run_modes.batch_tracks_history("A")
            except AssertionError:
                return
            raise AssertionError("a non-boolean trackHistory was accepted")
        _with_config_dir(folder, check)


def test_family_agrees_or_asserts() -> None:
    """A family keeps history when every batch does, drops it when none does,
    keeps it when empty, and asserts on mixed settings."""
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        _configs(folder, {"On1": True, "On2": None, "Off1": False, "Off2": False})

        def check():
            assert run_modes.family_tracks_history(["On1", "On2"]) is True
            assert run_modes.family_tracks_history(["Off1", "Off2"]) is False
            assert run_modes.family_tracks_history([]) is True
            try:
                run_modes.family_tracks_history(["On1", "Off1"])
            except AssertionError as error:
                assert "must agree" in str(error)
                return
            raise AssertionError("a family with mixed history settings was accepted")
        _with_config_dir(folder, check)


if __name__ == "__main__":
    test_batch_reads_track_history_with_native_default()
    test_batch_rejects_a_non_boolean_setting()
    test_family_agrees_or_asserts()
    print("ok")
