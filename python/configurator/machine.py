# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""This computer's memory and disk, against which the run page checks a run's memory limits.

A run's RAM limit and SSD deload limit are plain run settings
(`model.memory_limit_gib`).  The run page shows this computer's physical RAM
and the free space of the project drive beside them, and lists a limit the
computer cannot hold under Problems (`server.check_run`); the GUI's Run
refuses such a run (`server.RunProcess.start`).  Save does not: a run file
may be prepared for another computer.  The compile and `main.py` stay
independent of the machine they run on.

Every reading works on Windows, Linux and macOS: the physical RAM through
`GlobalMemoryStatusEx` on Windows and `sysconf` elsewhere, the free space
through `shutil.disk_usage`.
"""

import ctypes
import os
import shutil
import sys

from configurator import model

# The prover's deload folder, relative to the project (the pipeline's working folder); every batch empties it.
DELOAD_FOLDER = ".deload"


class MemoryStatusEx(ctypes.Structure):
    """The Windows `MEMORYSTATUSEX` record `GlobalMemoryStatusEx` fills."""
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def physical_ram_bytes():
    """@brief The physical RAM of this computer, in bytes.

    @details
    Windows: `GlobalMemoryStatusEx` (kernel32), its `ullTotalPhys`.  Linux and
    macOS: `sysconf`, the page size times the number of physical pages.  The
    RAM limit of a run must not exceed it (`limit_problems`).

    @return The byte count.
    @invariant The operating system answers with a positive count (asserted).
    """
    if sys.platform == "win32":
        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)), "GlobalMemoryStatusEx failed"
        total = status.ullTotalPhys
    else:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    assert total > 0, f"the operating system reports {total} bytes of physical RAM"
    return total


def folder_bytes(folder):
    """@brief The total size of the files below a folder, in bytes.

    @details
    Counts the prover's deload folder, whose space the run's SSD deload
    limit may count as free: every batch empties the folder when it starts.
    A folder that does not exist holds nothing.  The prover deletes deload
    files while it runs, so a file can go between the listing and its size;
    such a file occupies nothing any more and counts 0.

    @param folder The folder (a path).
    @return The byte count, 0 for a folder that does not exist or holds no file.
    """
    total = 0
    for root, _folders, files in os.walk(folder):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except FileNotFoundError:
                continue   # deleted by the running prover after the listing: it occupies nothing
    return total


def machine_facts():
    """@brief This computer's physical RAM and the space the run's SSD deload may take on the project drive.

    @details
    The deload writes its files into the project's `.deload` folder, so the
    SSD limit is checked against the free space of the project's drive.  The
    folder's present content counts as free too: every batch empties it when
    it starts, a run in progress included.

    @return Dict: `ram_bytes` (physical RAM), `free_bytes` (free space of the project drive plus the deload folder's
        content) and `deload_bytes` (the deload folder's content).
    """
    deload = folder_bytes(model.PROJECT_ROOT / DELOAD_FOLDER)
    return {"ram_bytes": physical_ram_bytes(), "free_bytes": shutil.disk_usage(model.PROJECT_ROOT).free + deload,
            "deload_bytes": deload}


def gib_text(count):
    """@brief A byte count in GiB with one decimal, as the run page writes it: `31.7 GiB`.

    @param count The byte count.
    @return The text.
    """
    return f"{count / model.GIB:.1f} GiB"


def fitting_text(available_bytes):
    """@brief What a limit may be on this computer: the largest whole number of GiB that fits the bytes it has.

    @details
    The run page's problem message ends with it, so a refused limit comes
    with the value to type.  Below 1 GiB nothing fits; the message says so.

    @param available_bytes The physical RAM or the free disk bytes, >= 0.
    @return "at most N GiB fits" or "not even 1 GiB fits".
    """
    assert available_bytes >= 0, f"available bytes are never negative, found {available_bytes}"
    fits = available_bytes // model.GIB
    return f"at most {fits} GiB fits" if fits >= 1 else "not even 1 GiB fits"


def limit_problems(run, facts):
    """@brief The memory limits of a run this computer cannot hold.

    @details
    The RAM limit must not exceed the physical RAM, the SSD deload limit not
    the free space of the project drive, the deload folder's content counted
    as free (`machine_facts`).  A limit equal to what the computer has is
    accepted.  Each message names the largest whole number of GiB that fits,
    so a computer below a default (16 GiB of RAM on a 16 GB laptop, which
    reports a little less) shows what to set.  The run page lists every
    problem; the GUI's Run refuses a run with one, its Save does not.

    @param run The run document.
    @param facts The machine facts (`machine_facts`, or fixed ones in a test).
    @return A list of dicts, one per limit the computer cannot hold, in the order RAM, SSD: `key` (the run-file key)
        and `message`.
    """
    problems = []
    ram = model.memory_limit_gib(run, model.RAM_LIMIT_KEY)
    if ram * model.GIB > facts["ram_bytes"]:
        problems.append({"key": model.RAM_LIMIT_KEY,
                         "message": f"RAM limit {ram} GiB is more than the {gib_text(facts['ram_bytes'])} of RAM "
                                    f"this computer has; {fitting_text(facts['ram_bytes'])}"})
    ssd = model.memory_limit_gib(run, model.SSD_LIMIT_KEY)
    if ssd * model.GIB > facts["free_bytes"]:
        counted = (f" (the deload folder's {gib_text(facts['deload_bytes'])} counted as free)"
                   if facts["deload_bytes"] else "")
        problems.append({"key": model.SSD_LIMIT_KEY,
                         "message": f"SSD deload limit {ssd} GiB is more than the {gib_text(facts['free_bytes'])} "
                                    f"free on the project drive{counted}; {fitting_text(facts['free_bytes'])}"})
    return problems
