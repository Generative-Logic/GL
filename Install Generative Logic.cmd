@echo off
rem Generative Logic: A deterministic reasoning and knowledge generation engine.
rem Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschraenkt).
rem Licensed under the Business Source License 1.1 - see the LICENSE file.
rem Production use requires a commercial license - see https://generative-logic.com/license.
rem Contributions require CLA - see CONTRIBUTING.md.
rem
rem Double-click installer of the GL GUI: puts the "Generative Logic" icon in this
rem folder, and nowhere else (python python\gui.py --install-shortcut),
rem then opens the GUI. Needs Python 3.10 or newer (python.org).
setlocal
cd /d "%~dp0"
set "GL_PYTHON="
py -3 --version >nul 2>nul && set "GL_PYTHON=py -3"
if not defined GL_PYTHON (python --version >nul 2>nul && set "GL_PYTHON=python")
if not defined GL_PYTHON (
    echo Generative Logic needs Python 3.10 or newer: https://www.python.org/downloads/
    echo Install it, then double-click this file again.
    pause
    exit /b 1
)
%GL_PYTHON% -c "import sys; sys.exit(sys.version_info < (3, 10))"
if errorlevel 1 (
    echo Generative Logic needs Python 3.10 or newer; this computer has:
    %GL_PYTHON% --version
    echo Install a newer one from https://www.python.org/downloads/ and double-click this file again.
    pause
    exit /b 1
)
%GL_PYTHON% python\gui.py --install-shortcut
if errorlevel 1 (
    echo The icons could not be written; the lines above say why.
    pause
    exit /b 1
)
echo.
echo Done: the Generative Logic icon is in this folder.
echo The GUI opens in your browser now; next time, double-click the icon.
start "" "%~dp0Generative Logic.lnk"
pause
