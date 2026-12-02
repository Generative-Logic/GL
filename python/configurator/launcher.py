# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Desktop launcher of the run configurator: the GL icon, and one GUI per project.

`python python/gui.py --install-shortcut` puts a "Generative Logic" icon in the GL
folder itself, and nowhere else.  A double-click runs `gui.py`
with the Python that installed the shortcut: the GUI opens in the browser,
and the console window that serves it waits minimized in the taskbar —
closing it stops the GUI.  A second double-click finds the GUI of this
project already serving on the preferred port and only opens the browser
on it.
"""

import json
import os
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from configurator import model

SHORTCUT_NAME = "Generative Logic"
PREFERRED_PORT = 8765
ICON_ICO = Path(__file__).resolve().parent / "static" / "gl-icon.ico"
ICON_PNG = Path(__file__).resolve().parent / "static" / "gl-icon.png"
GUI_SCRIPT = model.PROJECT_ROOT / "python" / "gui.py"
# The project folder's own launcher goes here (tests point it elsewhere).
PROJECT_LAUNCHER_DIR = model.PROJECT_ROOT


def _powershell_quote(text):
    """@brief A PowerShell single-quoted literal of `text`.

    @details
    Inside single quotes PowerShell takes every character literally except
    the quote itself, which is doubled.

    @param text Any value; converted with `str`.
    @return The quoted literal.
    """
    return "'" + str(text).replace("'", "''") + "'"


def windows_shortcut_script(link, python, gui, workdir, icon):
    """@brief PowerShell text that writes one Windows shortcut (.lnk) to the GUI.

    @details
    The shortcut runs `python gui` in `workdir` with a minimized console
    window (window style 7) and shows `icon`.  WScript.Shell is the Windows
    component that writes shortcut files.

    @param link Path of the .lnk file to write.
    @param python Python interpreter to run (the one installing the shortcut).
    @param gui Path of `gui.py`.
    @param workdir The project root.
    @param icon Path of the .ico file.
    @return The PowerShell script text.
    """
    return "\n".join([
        "$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut(" + _powershell_quote(link) + ")",
        "$shortcut.TargetPath = " + _powershell_quote(python),
        "$shortcut.Arguments = " + _powershell_quote('"' + str(gui) + '"'),
        "$shortcut.WorkingDirectory = " + _powershell_quote(workdir),
        "$shortcut.IconLocation = " + _powershell_quote(str(icon) + ",0"),
        "$shortcut.WindowStyle = 7",
        "$shortcut.Description = " + _powershell_quote("Generative Logic run configurator"),
        "$shortcut.Save()",
    ])


def linux_desktop_entry(python, gui, workdir, icon):
    """@brief Text of a freedesktop.org desktop entry that starts the GUI in a terminal.

    @details
    The terminal serves the GUI; closing it stops the GUI.

    @param python Python interpreter to run.
    @param gui Path of `gui.py`.
    @param workdir The project root.
    @param icon Path of the PNG icon.
    @return The desktop entry text.
    """
    return "\n".join([
        "[Desktop Entry]",
        "Type=Application",
        f"Name={SHORTCUT_NAME}",
        "Comment=Generative Logic run configurator",
        f'Exec="{python}" "{gui}"',
        f"Path={workdir}",
        f"Icon={icon}",
        "Terminal=true",
        "Categories=Science;Education;",
        "",
    ])


def macos_command_script(python, gui, workdir):
    """@brief Text of a macOS `.command` file that starts the GUI in Terminal.

    @details
    Finder opens a `.command` file in Terminal; closing the Terminal window
    stops the GUI.

    @param python Python interpreter to run.
    @param gui Path of `gui.py`.
    @param workdir The project root.
    @return The shell script text.
    """
    return "\n".join(["#!/bin/sh", f'cd "{workdir}" && exec "{python}" "{gui}"', ""])


def shortcut_python():
    """@brief The interpreter a shortcut runs: the Python running this installation.

    @details
    `python.exe`, never `pythonw.exe`: the GUI is served from a console
    window, which the user closes to stop it.

    @return Absolute path of the interpreter.
    @invariant The interpreter file exists.
    """
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    assert python.is_file(), f"no Python interpreter at {python}"
    return python


def install_shortcut(platform=None):
    """@brief Write the GUI's launcher in the project folder, the only place GL puts its icon, and return its path.

    @details
    The launcher makes the GL folder itself show the icon; a double-click
    starts the GUI.  Nothing is written on the desktop, in the Start menu or
    in an application menu (maintainer, 2026-11-15: the icon belongs only in
    the folder where GL is installed).  Like every launcher it holds this
    machine's paths, so git ignores it.  Windows: `Generative Logic.lnk`, a
    shortcut that runs the installing Python on `gui.py` with a minimized
    console window.  Linux: `generative-logic.desktop`, executable, run in a
    terminal.  macOS: `Generative Logic.command`, executable (Terminal shows
    the GUI's console; no custom icon).

    @param platform `sys.platform` value; this platform when None.
    @return The written launcher's path, in `PROJECT_LAUNCHER_DIR`.
    @invariant Only `PROJECT_LAUNCHER_DIR` is written.
    """
    platform = platform or sys.platform
    python, root = shortcut_python(), model.PROJECT_ROOT
    if platform.startswith("win"):
        link = PROJECT_LAUNCHER_DIR / f"{SHORTCUT_NAME}.lnk"
        script = windows_shortcut_script(link, python, GUI_SCRIPT, root, ICON_ICO)
        done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                              capture_output=True, text=True)
        assert done.returncode == 0 and link.is_file(), f"shortcut {link} not written: {done.stderr.strip()}"
        return link
    if platform == "darwin":
        path = PROJECT_LAUNCHER_DIR / f"{SHORTCUT_NAME}.command"
        model.write_text_if_changed(path, macos_command_script(python, GUI_SCRIPT, root), line_end="\n")
    else:
        path = PROJECT_LAUNCHER_DIR / "generative-logic.desktop"
        model.write_text_if_changed(path, linux_desktop_entry(python, GUI_SCRIPT, root, ICON_PNG), line_end="\n")
    path.chmod(0o755)   # a shell script or desktop entry, started by double-click
    return path


def gui_on_port(port):
    """@brief Who answers on a local port: this project's GUI, another program, or nobody.

    @details
    A GUI answers `/api/project` with its project root, so a GUI of another
    checkout is not mistaken for this one.

    @param port TCP port on 127.0.0.1.
    @return `"ours"` when the GUI of this project serves there, `"other"` when
        something else listens, `"free"` when nothing does.
    """
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/project", timeout=2) as answer:
            root = json.loads(answer.read().decode("utf-8")).get("root")
    except urllib.error.HTTPError:
        return "other"
    except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
        return _listening(port)
    return "ours" if root and os.path.normcase(root) == os.path.normcase(str(model.PROJECT_ROOT)) else "other"


def _listening(port):
    """@brief Whether a program accepts connections on a local port.

    @details
    Used when the port gave no answer of this project's GUI: a program that
    accepts the connection holds the port.

    @param port TCP port on 127.0.0.1.
    @return `"other"` when a program accepts connections there, `"free"` otherwise.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        return "other" if probe.connect_ex(("127.0.0.1", port)) == 0 else "free"


def choose_port(preferred=PREFERRED_PORT):
    """@brief The port to serve on, or the running GUI of this project to reuse.

    @details
    The preferred port when it is free; the running GUI when it is this
    project's; any free port (0) when another program holds it.

    @param preferred The port a launcher uses when it is free.
    @return `(port, reuse)`: reuse True means this project's GUI already serves on `port`.
    """
    holder = gui_on_port(preferred)
    if holder == "ours":
        return preferred, True
    return (preferred, False) if holder == "free" else (0, False)
