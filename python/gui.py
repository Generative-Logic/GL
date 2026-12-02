# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Start the GL run configurator in the browser, or compile a run without it.

    python python/gui.py                     open the GUI in the browser (port 8765; a GUI
                                      of this project already serving there is reused)
    python python/gui.py --port 0            serve on any free port
    python python/gui.py --no-browser        serve without opening a browser
    python python/gui.py --compile main      compile run `main` and exit
    python python/gui.py --install-shortcut  put a "Generative Logic" icon in this folder (and
                                      nowhere else) that opens the GUI
"""

import argparse
import os
import sys


def main(argv=None):
    """@brief Parse the command line and serve the GUI or compile one run.

    @param argv Arguments without the program name; `sys.argv[1:]` when None.
    @return Process exit code.
    """
    parser = argparse.ArgumentParser(description="GL run configurator")
    parser.add_argument("--port", type=int)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--compile", metavar="RUN")
    parser.add_argument("--install-shortcut", action="store_true")
    arguments = parser.parse_args(argv)
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the project root
    sys.path.insert(0, os.path.join(os.getcwd(), "python"))
    from configurator import compiler, launcher, model, server
    if arguments.install_shortcut:
        print("shortcut", launcher.install_shortcut())
        return 0
    if arguments.compile:
        run = model.load_run(arguments.compile)
        configs, _, rows = compiler.compile_run(run, model.folder_interfaces(model.mpl_folder(run)))
        for name in compiler.write_compiled(run, configs, rows):
            print("wrote", name)
        return 0
    port = arguments.port
    if port is None:
        port, reuse = launcher.choose_port()
        if reuse:
            url = f"http://127.0.0.1:{port}/"
            print(f"The GL run configurator of this project already runs: {url}")
            if not arguments.no_browser:
                import webbrowser
                webbrowser.open(url)
            return 0
    server.serve(port, not arguments.no_browser)
    return 0


if __name__ == "__main__":
    sys.exit(main())
