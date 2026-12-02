# Generative Logic

Generative Logic (GL) is a deterministic architecture for automated mathematical reasoning. From axiomatic definitions written in MPL (Mathematical Programming Language) it explores their consequences: it generates conjectures, discards those a counterexample refutes and proves what it can by rule matching — a join of each rule's premises over sorted fact rows — over a grid of logic blocks. It also proves lists of goals a user supplies, without hints for their proofs. Every proof GL publishes is checked by an independent verifier, and the proofs of the main proof graph also by Lean 4's kernel.

Release v0.14.0, "Hardware design and verification 0.1", brings GL's first application, hardware design: a circuit is designed in MPL, a word-level circuit once for every width; GL proves the design correct, compiles it to SystemVerilog, checks the emitted circuit with open-source hardware tools and reads it back into MPL.

- Paper: <https://arxiv.org/abs/2508.00017>
- Site:  <https://generative-logic.com>
- Author: Dr. Nikolai Sergeev — Generative Logic UG (haftungsbeschränkt)

## Hardware design and verification (HWD) — the flagship project

GL is first a design tool. A circuit is designed as a definition in MPL, the language the mathematics is written in, and a word-level circuit is designed once, for every width. The design, its specification and the proof that one meets the other are objects of one system, and the proof covers every instance the compiler emits. What are usually separate tools become one chain:

1. **Write.** In the MPL editor of GL's graphical interface (`python python/gui.py`) a circuit is written as a truth table (the XOR, AND and OR gates), as a structure of connected parts (the full adder) or as an array of cells over words of any width (the ripple-carry adder).
2. **Prove.** The batch HWD1 of the standard run is given the circuits' properties as goals, without hints for their proofs, and proves them from the Peano axioms and GL's definitions: what each gate computes; that the full adder satisfies a + b + c = sum + 2 · carry; and, by induction, that the ripple-carry adder adds — for every width, the value of the word A plus the value of the word B plus the carry in equals the value of the sum word plus the carry out at its place value. These proofs pass the independent verifier and Lean 4's kernel like every other proof of the main proof graph.
3. **Compile.** *Compile to hardware* in the editor turns the MPL into restricted SystemVerilog and a circuit description, and shows the SystemVerilog beside its MPL, with circuit drawings and a clickable live view.
4. **Check.** *Check* turns the proved theorems into SystemVerilog assertions about the emitted modules: SymbiYosys proves them, Icarus Verilog simulates every input row, and Yosys proves the synthesized gates equivalent to the emitted design. As a test of the check itself, every copy of a design with one flipped truth-table output must be caught, and is.
5. **Reverse-compile.** The reverse compiler reads a circuit (a Yosys netlist) back into GL. It recovers truth tables, structures and arrays, and GL's own compiler names each module: as the definition GL already has, or as a new entity, for which MPL is written. Every Compile and every Check runs this round trip: each emitted module must come back as its own definition.

Steps 3 to 5 run on demand, from the editor or from the command line (`python/hardware_check.py`, `python/reverse_compiler.py`). They need the open-source OSS CAD Suite (Yosys, SymbiYosys, Icarus Verilog, slang) and netlistsvg; without them the editor still shows the SystemVerilog.

**What this version does not do.** Circuits are combinational: there are no registers, clocks or memories. The external tools check the theorems about the gates and the full adder; the theorems about the ripple-carry array are proved by GL and checked by the verifier and by Lean, and the array's own external test is the round trip. The reverse compiler recognises a circuit by its structure and has been tested only on circuits GL emitted. GL does not prove that the emitted SystemVerilog equals the MPL: that rests on the external check and the round trip.

**Where it leads.** The formal part of HWD — the gates, the full adder and the ripple-carry adder of every width, written in MPL and proved against Peano arithmetic — is at the same time the base layer of a symbolic computer algebra system with full provenance, in which every result carries a proof an independent checker can replay. Proved exact arithmetic of this kind is what cryptographic implementations rest on, what exact financial computation needs, and what any application needs whose results must be audited rather than trusted. The computer algebra system itself is not built yet.

## Mathematics

The standard run `main` is a tree of batches; each batch builds on the theorems of the batches before it.

| Batch | What GL proves | Where the conjectures come from |
|---|---|---|
| Peano | Commutativity and associativity of + and ·, and distributivity, on the natural numbers | GL conjectures them; 7 lemmas are supplied |
| Gauss | The summation formula n · (n + 1) = 2 · Σ i, in its division-free form | GL conjectures it |
| FTA1, FTA2 | The Fundamental Theorem of Arithmetic: every natural number n ≥ 2 has a factorization into primes, written as a non-increasing sequence, and two such factorizations of the same number are equal (first proved in v0.13.0) | FTA1 conjectures part of the path itself; FTA2 is given 56 lemmas, the theorem's two halves among them |
| ENT1 | Elementary number theory, the road to the arithmetic of cryptography: the greatest common divisor exists, Bézout's identity, coprime numbers, the least common multiple, and linear Diophantine equations — a · x = b · y + c has a solution exactly when gcd(a, b) divides c, with all its solutions | Supplied goals |
| HWD1 | The gates, the full adder and the ripple-carry adder of every width (see above) | Supplied goals |

A supplied goal comes without hints: GL finds the order of the goals and their proofs itself. **FTA discovery** — GL finding the path to the Fundamental Theorem of Arithmetic by itself — is under way: of the 101 lemmas the proof was first given, 56 are still supplied.

Before the main batches, incubator batches compute ground facts about small numbers; the counterexample filter uses them to discard false conjectures.

## How to read on

- **The paper** (<https://arxiv.org/abs/2508.00017>) and this README are the entry points for a human reader.
- **The user design document** [`docs/user_swdd/index.html`](docs/user_swdd/index.html) explains how GL works, concept by concept, with diagrams.
- **The agent-oriented design document** [`docs/agentic_swdd/SwDD.md`](docs/agentic_swdd/SwDD.md) is a dense, cross-linked reference written for an AI coding assistant (or a close-reading human) changing the project. It maps the ten stages of a run and the three on-demand hardware stages, names every load-bearing invariant with a stable anchor, lists known weaknesses and gotchas, and walks one theorem through the whole pipeline. GL's natural user works alongside such an assistant: paste an error message and the relevant chapter section into it.
- **The MPU 0.3 (Join Edition) booklet** [`docs/MPU/index.html`](docs/MPU/index.html) maps the live prover onto silicon — the logic block as a core, the static memory hierarchy as on-die SRAM with on-demand SSD paging, the mail between blocks as an on-chip network, and the split of a logic block, with the join's work cut into numbered chunks, as the lever for parallelism — with an order-of-magnitude estimate of what building a Mathematical Processing Unit (MPU) would cost. It is written for a hardware and computer-architecture audience.
- **The road to the Fundamental Theorem of Arithmetic** is recorded in [`docs/fta_ladder/`](docs/fta_ladder/): the early rungs, the FTA shortlist ([`fta_shortlist.md`](docs/fta_ladder/fta_shortlist.md)), the conjecture list the proof of v0.13.0 rested on ([`fta_conjectures.md`](docs/fta_ladder/fta_conjectures.md)) and the state of FTA discovery ([`fta_discovery_full_list.md`](docs/fta_ladder/fta_discovery_full_list.md)).

## Independent checking

Every run checks its own proofs twice. The **verifier** (`python/verifier.py`) is an independent checker with one entry per proof-graph tag in its `TAG_CHECKERS` table; on a clean release every category reports `failure 0`. Tag semantics: [`docs/agentic_swdd/20_core_concepts/08_proof_tags.md`](docs/agentic_swdd/20_core_concepts/08_proof_tags.md); the algorithm: [`docs/agentic_swdd/10_pipeline/08_verifier.md`](docs/agentic_swdd/10_pipeline/08_verifier.md).

When a **Lean 4** toolchain is installed, every full run (`python main.py`) also exports the proofs of its main proof graph as one connected Lean project per branch of the run — `files/runs/main/full_proof_graph/lean_export/` for the first branch and `lean_export_HWD1/` for the hardware branch — and kernel-checks each with `lake build`. A project covers the batches of its branch — Peano, Gauss, FTA1 and FTA2 in both, then the number-theory batches in the first and HWD1 in the second: typed, hashed certificates replayed over ordinary predicates, with no `sorry`, `admit`, added axiom, opaque proof or unsafe declaration, and every public theorem instantiated on Lean's natural numbers. Every theorem page of the main proof graph links its Lean twin. Without Lean the run prints one notice and produces no Lean export; the development shortcut (`--shortcut`) produces none either. Details and the manual commands: [`python/proof_export/README.md`](python/proof_export/README.md).

The incubator batches of run `main` prove without history: a run writes their theorem lists, which the counterexample filter reads, and no incubator proof graph. Tick *Keep history* in the incubator configs on the run page to get the incubator book and its verifier check; it has no Lean export.

---

# Run Mode & How to Run

## Run mode

`python main.py` orchestrates the full ten-stage pipeline end-to-end (MPL definitions → conjecturer → CE filter → prover → compressor → process-proof-graph → HTML export → verifier → Lean export; plus the incubator counterpart for ground-fact discovery) over every batch of run `main`: the incubators, Peano, Gauss, FTA1, FTA2, ENT1, ENT2 and HWD1. Peano, Gauss and FTA1 generate their conjectures (Peano is also given the lemmas of `peano.conjectures`). FTA2, ENT1, ENT2 and HWD1 skip the conjecturer and prove only their supplied conjectures: the conjectures files `fta.conjectures`, `ent1.conjectures`, `ent2.conjectures` and `hwd1.conjectures` in `files/definitions/`, which the run compiles into `files/runs/main/configs/Conjectures<batch>.txt` (for example `ConjecturesFTA2.txt`, named by `ConfigFTA2.json`). Each stage is documented in its own chapter under [`docs/agentic_swdd/10_pipeline/`](docs/agentic_swdd/10_pipeline/) — read those if you need to understand or modify a specific stage. The Lean export runs inside the full run whenever a Lean toolchain is installed (`lake` on the PATH or under `ELAN_HOME/bin`, by default `~/.elan/bin`); see *Lean 4 (optional)* below.

**A run is a tree of batches.** Run `main` has two branches, which share the batches up to FTA2: one continues with ENT1 and ends at ENT2, the other ends at HWD1. A full run runs every batch once, in tree order. Every batch writes its outputs into its own subfolder `files/runs/<run>/<batch>/`, from the input the batches above it in the tree composed, and records what it was built from in `batch.json` there. The finalization joins the subfolders of each branch into the branch's view, `files/runs/<run>/proof_graphs/<tip>/` (the theorem pool, processed graphs and compiler registries of the branch), and checks every branch with the verifier and, where Lean is installed, with Lean's kernel. It then writes one main proof book, `files/runs/<run>/full_proof_graph/`, which joins every branch that is up to date: one section per batch, in tree order, below a picture of the tree in which a batch of an out-of-date branch is drawn grey, with the reason. The incubator book, `files/runs/<run>/incubator/full_proof_graph/`, is written only when the incubator configs keep history (off in run `main`).

`python main.py --branch <tip>` runs one branch alone, for example `python main.py --branch HWD1`; the books it writes still show the other branches that are up to date. `python main.py --shortcut` is a development mode: it runs only the last batches of a branch again — the ones the branch's Shortcut boxes tick — in their own subfolders, from the subfolders a previous full run left for the batches above them, and writes the run's proof books without a Lean export. A run with several branches, such as `main`, needs the branch named: `python main.py --shortcut --branch HWD1`. `python main.py --version` prints the version.

Reference timing (2026-12-01, one laptop with a 32-thread Intel i9-13900HX, Windows): a full run of run `main`, both of its branches, takes 525.3 s on the processor's 32 logical cores (measured once; 398.8 s in WSL 2 with Ubuntu 26.04 on the same laptop); its Phase 2 matches the rules by a join over each block's facts. The verifier reports zero failures and the Lean kernel check passes.

## The graphical interface — run configurator and MPL editor

The graphical interface runs in a web browser and has two pages, switched at the top left: **Run**, the run configurator (`http://127.0.0.1:8765/`), and **MPL editor** (`http://127.0.0.1:8765/mpl.html`). Start it with `python python/gui.py`, which serves it on port 8765 and opens the browser (`--port 0` takes any free port, `--no-browser` opens no browser), or by double-click after the one-time install (see *Quick start*); a second start reuses the GUI of this folder that is already serving. `python python/gui.py --compile <run>` compiles a run's configs without opening the GUI.

**The run page.** A run (`files/runs/<run>/run.json`) is a tree of batches, each using one of the run's named configs: the run page shows the configs as cards and the tree below them, and a card dragged onto a batch makes a new batch of that config below it, so the tree can fork into branches that share the batches above the fork. For each config you choose its MPLs, the conjecture rules (which values a slot may take, which MPLs may meet, what may be a conclusion — no regular expressions), the definition-set limits and the prover parameters, *Keep history* among them. Each setting and section has an Explanation button that unfolds what it does, with examples. Each run also has a RAM limit and an SSD deload limit (see *Prerequisites*). Save (top bar or Ctrl+S) writes the run and compiles its batch configs into the run's own folder `files/runs/<run>/configs/`; every run also writes all its outputs — theorems, proof graphs, proof books — into its folder `files/runs/<run>/`, so many runs coexist without touching each other (the shipped run is `main`). Undo steps back one change at a time, Redo forward again, and Undo all returns to the last save. The menu saves a run with everything that belongs to it into a folder of your choice and loads such a folder back.

**Running from the page.** A run starts only when the MPLs it uses compile; its log appears in the console at the bottom of the page. The page's Run button runs the run as `python main.py --run files/runs/<run>/run.json` does (without `--run`, `main.py` runs run `main`): every batch once, then every branch's proof checks and the proof books; its Stop button ends a run early. A tip's Branch box runs that branch alone (`--branch <tip>`). The branch's Shortcut boxes choose the batches its shortcut runs again (always the tip and, without gaps, the ones above it), and a drop-down beside Run chooses the full run, the default, or the shortcut (`--shortcut`), which runs those batches again from the folders the batches above them left and says why it cannot run while a full run is needed first. While a run goes, the System load window in the bottom-right corner shows its RAM, CPU and SSD use; when it finishes, the GUI shows its per-batch run times and opens the proof books. A config that differs from what its run compiles to stops the run.

**The MPL editor.** A run uses the MPLs of its MPL folder (the project's is `files/definitions`, chosen when the run is created): every MPL definition starts with its interface line, for example `(NaturalNumbers[N,i0,s,+,*]) :=`, and the folder's `interfaces.json` gives the slots their types and flags. The MPL editor edits a folder in several tabs, with indentation that follows the brackets and a Lay out command; its Compile saves the changes, checks every MPL of the folder and lists the problems below the editor, each a link to its place. The folder also holds the conjectures batches are given besides the ones they generate (conjectures files such as `peano.conjectures`, variables named freely, laid out as the definitions are, and free in form past the batch's anchor — an AND or OR conclusion, an existence premise), which the editor checks and shows in common notation; a config chooses its file under Basics. The editor's **Hardware** view turns the MPL shown into SystemVerilog (*Compile to hardware*) and checks the design against the theorems a run proved (*Check*); see *Hardware tools (optional)* below.

## What a release contains — source and proofs

A release carries the source, the pre-built binaries, the configuration, the documentation and the **proofs** of the release's full run — the browsable HTML proof graphs, the Lean 4 exports, the theorem lists and the run's other outputs under `files/`. The proofs are committed with the source, at the paths a run writes them (main graph: `files/runs/main/full_proof_graph/index.html`), and the same files are attached to the release as `GL_proofs_<version>.zip`, a download of the proofs alone.

- **Check the repository:** `sha256sum -c SHA256SUMS` checks every file of the repository, the proofs and `PROOFS.sha256` included (on Windows in Git Bash). The release turns git's line-ending conversion off (`.gitattributes`), so every clone and source download carries exactly the hashed bytes.
- **Check the download:** `GL_proofs_<version>.zip.sha256` beside it and the repository's `PROOFS.sha256` hold the archive's SHA-256 (`sha256sum -c GL_proofs_<version>.zip.sha256`; in Windows PowerShell `Get-FileHash GL_proofs_<version>.zip`), so the tagged repository pins exactly one proof archive. Unzipped (`unzip GL_proofs_<version>.zip`; on Windows `tar -xf GL_proofs_<version>.zip`), every file lands where a run writes it and `sha256sum -c PROOFS_SHA256SUMS` checks each one; they are the repository's proof files, byte for byte.
- **Check the proofs themselves:** `python python/verifier.py` re-checks every proof step of the main graph of every branch of run `main`, one report per branch; with an argument it checks one graph, for example `python python/verifier.py files/runs/main/proof_graphs/HWD1/processed_proof_graph`. The views are named after the tips: `proof_graphs/ENT2/` holds the first branch's graph, `proof_graphs/HWD1/` the second's; a run whose incubator batches keep history also writes `proof_graphs/ENT2/incubator/processed_proof_graph`, checked the same way. `lake build` in `files/runs/main/full_proof_graph/lean_export/` and in `lean_export_HWD1/` beside it re-checks the Lean exports in Lean's kernel. Nothing has to be regenerated.
- **Or regenerate them:** `python main.py` runs the whole pipeline. The published proofs come from a full run on Windows; to compare a run with them, compare the theorem lists of the branches, `files/runs/main/proof_graphs/ENT2/theorems/theorems.txt` and `files/runs/main/proof_graphs/HWD1/theorems/theorems.txt`, rather than the HTML pages.

## Prerequisites

**Python 3.10 or newer.** The pipeline uses only Python's standard library; no package has to be installed.

**A web browser** for the graphical interface.

**Hardware.** A 64-bit PC; no GPU is needed. In v0.14.0 a full run's prover peaked at about 6.3 GB of memory (6.0 GB in WSL) with the default RAM limit: 16 GB of RAM is recommended. A computer with 8 GB has not been measured; the RAM limit (below) bounds GL's memory pools, not the whole process (see the 6 GiB measurement below). Each run has two memory settings on its run page: a RAM limit (16 GiB by default) and an SSD deload limit (50 GiB by default). At the RAM limit GL moves logic-block state to the SSD instead of stopping: with the RAM limit at 6 GiB, a full run of run `main` proved the same theorems in 506 s (525 s with the default limit; each measured once, on the reference laptop with 32 GB of RAM), moved 2.2 GiB of logic-block state to the SSD and read it back, all in its first batch, and its prover still peaked at 6.0 GB; no run has been measured on a computer with 8 GB. The run page shows the computer's RAM and the free space of the project drive beside the limits; a limit the computer cannot hold is listed under Problems with the largest whole number of GiB that fits, and Run refuses the run until it is lowered (Save does not, so a run can be prepared for another computer). A computer with 16 GB of RAM reports a little less than 16 GiB, so there the RAM limit must be lowered; a lower limit moves more state to the SSD. Free disk space: a run writes its proofs and other outputs into its run folder (about 0.6 GB for v0.14.0), and the logic-block state it moves out of RAM goes to `.deload/` (kept after the run and replaced by the next one; 1.1 GB at its peak in v0.14.0's full run, 1.4 GB with a RAM limit of 6 GiB, 0.2 GB after it).

**Windows runtime.** The shipped `gl_quick.exe` needs the Microsoft Visual C++ 2015–2022 Redistributable (x64), which most Windows PCs already have; without it the executable cannot start (Windows names `MSVCP140.dll` or `VCRUNTIME140.dll` as missing) and `python main.py` stops at its unit-test gate. Download: <https://aka.ms/vs/17/release/vc_redist.x64.exe>.

**Native executable.** The release bundles pre-built binaries for **Windows** (`gl_quick.exe`) and **Linux** (`gl_quick`, ELF 64-bit, mimalloc-linked) under `GL_Quick_VS/GL_Quick/`; before shipping, each passes the native unit tests. The Linux binary is built on Ubuntu 26.04: it needs glibc 2.38 or newer, the C++ library of GCC 13.2 or newer (`libstdc++.so.6` with `GLIBCXX_3.4.32`, package `libstdc++6`) and mimalloc 3 (`libmimalloc.so.3`, package `libmimalloc3`); on an older distribution, such as Ubuntu 24.04 with mimalloc 2, build it from source. If your platform's binary is absent or doesn't run on your system, build from source per the instructions below — a full build takes several minutes on the 32-thread reference laptop (a Windows rebuild about two minutes). macOS binaries are not bundled; macOS users always build from source. A continuous-integration job builds the macOS binary and passes the unit tests; the full-run measurement above comes from Windows.

If you prefer to rebuild any of the binaries yourself — or you're on a platform where the shipped binary doesn't run — see *Rebuilding the native executable* below.

**Hardware tools (optional).** Only the MPL editor's Hardware view and the hardware command-line tools need the OSS CAD Suite and netlistsvg (with Node.js); a pipeline run does not. See *Hardware tools (optional)* below.

## Quick start

**The graphical interface** — to see and change what GL runs, from the repository root (where `main.py` lives):

- Without installing anything: `python python/gui.py` opens it in the browser.
- To start it by double-click from then on, install its icon once: double-click **Install Generative Logic** in this folder (`Install Generative Logic.cmd` on Windows, `Install Generative Logic.command` on macOS), or run

  ```bash
  python python/gui.py --install-shortcut
  ```

  This puts a **Generative Logic** icon in this folder, and nowhere else; the installer then opens the GUI. A double-click on the icon opens the GUI in the browser; a small console window serves it, minimized in the taskbar, and closing that window stops the GUI. A fresh clone needs this step because an icon has to know where Python and the clone are on this computer. After moving the folder, install again. Windows may first ask whether to run a file from the internet (More info → Run anyway); macOS opens a downloaded `.command` file after a right-click → Open. On Linux, run the line above.

**A full run** from the command line, on Windows / macOS / Linux:

```bash
python main.py
```

This runs every batch of both branches; no GPU or Lean toolchain is needed.

Use a plain `python` command: GL's checks are `assert` statements, so `main.py` and `verifier.py` refuse to start under `python -O` or with `PYTHONOPTIMIZE` set. A run whose verifier reports a failure ends with exit status 1.

What happens:

- Two unit-test gates run before any pipeline work. The native `gl_quick` binary executes its in-tree C++ unit-test suite; `tests/test_harness.py` runs the verifier-side Python suite. The first failing test aborts `main.py` before any proof run starts.
- For each batch that generates conjectures, the native conjecturer (`gl_quick --conjecture`, multi-threaded) generates them; a batch's configuration can add supplied ones, and FTA2, ENT1, ENT2 and HWD1 use only their supplied lists.
- Python calls the native prover executable — `gl_quick.exe` on Windows, `gl_quick` on Linux/macOS. Selection is automatic via `python/run_modes.py::_find_gl_quick_exe()`; you don't pick.
- Python post-processes the raw proof graphs and renders the HTML pages.
- Python verifies every chapter row of every branch against its tag's structural checker, no human in the loop.
- With a Lean toolchain installed, Python exports each branch's main proof graph to Lean and runs Lean's kernel check on it.

Outputs:

- Generated HTML lives under `files/runs/main/full_proof_graph/index.html` (plus `chapter*.html`) for the main batches of both branches.
- Incubator-batch HTML lives under `files/runs/main/incubator/full_proof_graph/`; a run writes it only when its incubator configs keep history (*Keep history* on the run page, off in run `main`).

## Lean 4 (optional) — independent kernel checking of the main proofs

When a Lean 4 toolchain is installed, every full run exports the proofs of its main proof graph to Lean and kernel-checks them. `python main.py` writes one connected project per branch of the run: `files/runs/main/full_proof_graph/lean_export/` for the first branch and `lean_export_HWD1/` beside it for the second. Each covers Peano, Gauss and the batches of its branch on the FTA anchor, each later batch calling the earlier batches' proved theorems, plus every public theorem instantiated on Lean's natural numbers. Every theorem page of the main proof graph links its Lean twin (`chapter<N>_lean.html`); the incubator graph has no Lean export. Lake keeps each project's build folder `.lake/` between runs and rebuilds only the modules whose sources or imports changed; `python main.py --fresh-lean` removes it first and rebuilds everything. The development shortcut produces no Lean export. Without a toolchain the run prints one notice and produces no Lean export — nothing else changes. The pinned toolchain version is in the repository's `lean_export/lean-toolchain`, which every export copies; `elan` installs it on first use.

| Platform | Install command |
|---|---|
| Windows | `winget install --id LeanProver.Elan` (then reopen the terminal) |
| Linux / macOS / WSL2 | `curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf \| sh` |

GL looks for `lake` on the `PATH` or under `ELAN_HOME/bin` (by default `~/.elan/bin`). A failing kernel check stops the run: the Lean export is a verification gate, never decoration.

## Hardware tools (optional) — compile, check and reverse-compile circuits

The MPL editor's Hardware view (*Compile to hardware*, *Check*) and the two command-line tools below use open-source hardware tools that GL does not bundle. A pipeline run does not need them. Without them, *Compile to hardware* still shows the SystemVerilog, and the view says what to install.

- **OSS CAD Suite** (YosysHQ), from <https://github.com/YosysHQ/oss-cad-suite-build/releases>: GL runs its `yosys`, `sby` (SymbiYosys, with the Yices solver), `iverilog` and `vvp` (Icarus Verilog) and `slang`. Unpack it into a folder of your choice. The Hardware view finds the suite's folder (the one that holds `bin` and `lib`) in this order: the folder chosen with Change… in the view (a setting of this GL folder, kept in `files/machine_settings.json`), the environment variable `GL_OSS_CAD_SUITE`, the folder above the `bin` of a `yosys` on the PATH.
- **netlistsvg** draws the circuit diagrams. Install Node.js (<https://nodejs.org>), run `npm install -g netlistsvg`, then close the GUI's window and start the GUI again, so that it finds the new program on the PATH.

The view writes its files to `files/hardware/`, never into the MPL folder. The same steps run from the command line, from the repository root. The two Python tools read the suite's folder from `--suite` or from `GL_OSS_CAD_SUITE` only.

```bash
# MPL to hardware: writes <Name>.sv (restricted SystemVerilog) and <Name>.hw.json (circuit description)
GL_Quick_VS/GL_Quick/gl_quick.exe --compile-hardware <MPL folder> <Name> <output folder>

# External check against proved theorems (a file with one MPL per line; only those that apply the design are checked)
python python/hardware_check.py --sv <Name>.sv --hw <Name>.hw.json --mpl-folder <MPL folder> \
    --theorems <theorems file> --out <output folder> [--suite <OSS CAD Suite folder>]

# Reverse compilation of a circuit into GL definitions; --verify: every module must come back as the MPL of its own name
python python/reverse_compiler.py (--circuit <Yosys JSON netlist> | --sv <SystemVerilog file>) --top <module> \
    --tag <batch> --config-dir <compiled configs> --mpl-folder <MPL folder> --out <output folder> \
    [--binary <GL_binary_<batch>.json>] [--executable <gl_quick>] [--suite <OSS CAD Suite folder>] [--verify] [--chparam NAME=VALUE]
```

For the shipped hardware design: `<MPL folder>` is `files/definitions`, `<Name>` for example `fullAdder`, a theorems file `files/runs/main/proof_graphs/HWD1/theorems/theorems.txt`, `--tag HWD1` and `--config-dir files/runs/main/configs`. `hardware_check.py` exits with status 0 when every check passed. On Linux and macOS the native executable is `GL_Quick_VS/GL_Quick/gl_quick`; pass it to `reverse_compiler.py` with `--executable`.

## Rebuilding the native executable (if needed)

The native prover is a C++17 project: Visual Studio 2022 builds it on Windows, the Makefile on Linux and macOS.

**Windows (Visual Studio 2022)**

Prerequisite — mimalloc: the `.vcxproj` links mimalloc via [vcpkg](https://github.com/microsoft/vcpkg). The prebuilt mimalloc package is **not bundled** in the release (it is Windows-only and large); restore it once with `vcpkg install` from the directory that holds `vcpkg.json`. The Visual Studio project always defines `USE_MIMALLOC`; the `USE_MIMALLOC=0` opt-out exists only for the Makefile builds below.

1. Open `GL_Quick_VS/GL_Quick.sln` in Visual Studio.
2. Build Release x64 (recommended).
3. The binary will be at `GL_Quick_VS/GL_Quick/gl_quick.exe` (this is the path the Python code expects).

**Linux**

Prerequisites: a C++17 compiler (`g++` or `clang++`; the release's Linux binary is built with g++ 15), `make`, and `libmimalloc-dev`. On Debian/Ubuntu:

```bash
sudo apt-get install -y build-essential libmimalloc-dev
```

Build (parallel, all CPUs):

```bash
cd GL_Quick_VS/GL_Quick
make -j$(nproc)
```

**macOS**

Prerequisites: Xcode command-line tools (`clang++` is the system compiler) and mimalloc:

```bash
xcode-select --install
brew install mimalloc
```

Build (parallel, all CPUs):

```bash
cd GL_Quick_VS/GL_Quick
make -j$(sysctl -n hw.ncpu)
```

The Makefile uses `c++` which resolves to `clang++` on macOS by default. To force `g++` (e.g. from Homebrew): `make CXX=g++-14 -j$(sysctl -n hw.ncpu)`.

Running `make` again after editing a source file or a header, or with other options (`USE_MIMALLOC`, `CXX`), rebuilds what the change affects; `make clean` is not needed.

**Why mimalloc is required by default.** GL's prover is a deterministic computational architecture — the same inputs must produce bit-identical proof graphs across platforms, and that parity is tested with the same allocator, mimalloc, on Windows and Linux. The Windows MSVC build (which ships the prebuilt `gl_quick.exe`) hardcodes `USE_MIMALLOC` in its `.vcxproj`; the Makefile defaults to `USE_MIMALLOC=1` so the Linux/macOS build matches it. If you don't care about cross-platform parity (single-host runs only) build with `make USE_MIMALLOC=0 -j$(nproc)` to skip the mimalloc dependency.

**The build itself**

The Makefile invokes one `c++` process per translation unit and links them into a single `gl_quick` binary in `GL_Quick_VS/GL_Quick/`.

If you don't want to use `make`, one process can compile and link everything with the Makefile's flags (the Makefile adds only a warning switch):

```bash
c++ -std=c++17 -O3 -DUSE_MIMALLOC -Isrc src/*.cpp src/compiler/*.cpp src/proof/*.cpp src/inference/*.cpp src/logical_block/*.cpp src/infra/*.cpp src/memory_infra/*.cpp src/hardware/*.cpp src/tests/*.cpp -o gl_quick -rdynamic -lmimalloc -ldl
```

The bundled `json.hpp` (nlohmann/json) lives in `src/` and is included as `<json.hpp>`, so the `-Isrc` flag is required either way.

If you place the binary somewhere else or name it differently, update the path in `python/run_modes.py` (function `_find_gl_quick_exe()`).

## Troubleshooting

- `FileNotFoundError: Native executable not found. Looked for: ...gl_quick.exe, ...gl_quick` — your platform's expected binary is missing. Rebuild per the platform-specific instructions above. The finder checks both names in priority order based on `sys.platform`.
- `error while loading shared libraries: libmimalloc.so.3: cannot open shared object` — the shipped Linux binary needs mimalloc 3. Install it (`sudo apt-get install -y libmimalloc3` where the distribution has it), or build from source with your distribution's `libmimalloc-dev` (see *Rebuilding the native executable*).
- `cannot open include file: 'mimalloc.h'` (compile-time, Linux) — same root cause; the `-dev` package wasn't installed. The Makefile defaults to `USE_MIMALLOC=1`; build with `make USE_MIMALLOC=0` to opt out.
- No HTML output — check that every batch's subfolder `files/runs/main/<batch>/` holds its `batch.json`, that each branch's view (`files/runs/main/proof_graphs/ENT2/` and `files/runs/main/proof_graphs/HWD1/`) holds its `processed_proof_graph/`, and that `files/runs/main/full_proof_graph/` is created. Running `python main.py` regenerates these.
- The run page lists a RAM or SSD deload limit under Problems and Run refuses the run — the limit is more than this computer has; lower it to the value the message names.
- The Hardware view says the OSS CAD Suite or netlistsvg is missing — install them as in *Hardware tools (optional)*; after installing netlistsvg, close the GUI's window and start the GUI again.
- `no OSS CAD Suite folder: pass --suite or set GL_OSS_CAD_SUITE` — the command-line hardware tools read neither the GUI's setting nor the PATH; pass `--suite` or set the variable.
- Slow run — make sure you're using a Release build of the native binary; performance varies by CPU. Reference: 525.3 s for a full run of run `main` on a 32-thread i9-13900HX laptop (Windows, 2026-12-01, measured once; 398.8 s in WSL 2 on the same laptop).

**Stuck?** An AI coding assistant (Claude Code, Cursor, Codex, Copilot, etc.) can often help with build and runtime issues: paste the error message, the command you ran, and your platform. The agent-oriented [`docs/agentic_swdd/SwDD.md`](docs/agentic_swdd/SwDD.md) is written to give such an assistant the context to navigate the codebase.

## Paths recap

- Entry point: `main.py`
- Python pipeline: `python/` (every module except `main.py`)
- Graphical interface: `python/gui.py` (run configurator `http://127.0.0.1:8765/`, MPL editor `http://127.0.0.1:8765/mpl.html`; runs in `files/runs/`; MPL folders such as `files/definitions` with their `interfaces.json` and conjectures files)
- Hardware command-line tools: `python/hardware_check.py`, `python/reverse_compiler.py`; the Hardware view's outputs: `files/hardware/`
- Native executable: `GL_Quick_VS/GL_Quick/gl_quick.exe` (Windows) / `GL_Quick_VS/GL_Quick/gl_quick` (Linux/macOS)
- Native source: `GL_Quick_VS/GL_Quick/src/`
- Native build (Linux/macOS): `GL_Quick_VS/GL_Quick/Makefile`
- Native build (Windows): `GL_Quick_VS/GL_Quick.sln`
- A batch's outputs: `files/runs/main/<batch>/`; a branch's view: `files/runs/main/proof_graphs/<tip>/` (`ENT2`, `HWD1`)
- Output HTML (main, every branch): `files/runs/main/full_proof_graph/`
- Lean exports: `files/runs/main/full_proof_graph/lean_export/` (first branch) and `lean_export_HWD1/` (second branch)
- Output HTML (incubator, only with *Keep history* ticked in the incubator configs): `files/runs/main/incubator/full_proof_graph/`

---

# Licensing 📜

From v0.14.0 Generative Logic is licensed under the **Business Source License 1.1**. The source is public, but this is not an open-source licence. The [LICENSE](LICENSE) file is authoritative; this section is a summary.

**Free under the licence**

- Reading, copying, modifying and redistributing the source, under the same licence.
- Non-production use by anyone, companies included: testing and evaluating GL, also on your own designs, as long as the results are not used in a product or service.
- Research and teaching at universities, other educational institutions and non-profit research organizations, where the work is not done for, or paid for by, a commercial party; and personal use without commercial intent.

**Needs the commercial licence**

- Commercial use: using GL, or proofs, hardware descriptions, check results or other output produced with it, in the design, verification, certification, manufacture or operation of a product or service that is sold, licensed, offered or used commercially. This includes a company's internal development and verification flow, and training a machine-learning model for a commercial product or service.

The commercial licence also brings a limited warranty and IP indemnity. For details and a quote see **https://generative-logic.com/license** or write to **info@generative-logic.com**.

**Each version becomes open source.** Four years after its release a version changes to the GNU Affero General Public License, version 3 or later. The releases up to v0.13.0 were published under the AGPLv3 and stay under it.

**The published proofs** are part of the licensed work and carry the same licence.

**Contributing**

All contributions require a signed Contributor License Agreement (CLA).
See `legal/CONTRIBUTOR_LICENSE_AGREEMENT.md` for details.

---

# 3rd party notices

- **nlohmann/json** — © Niels Lohmann — MIT. <https://github.com/nlohmann/json>
- **mimalloc** — © Microsoft Corporation — MIT.
- **Jost**, **Newsreader** and **IBM Plex Mono** (fonts bundled with the user design document and the MPU booklet, in `docs/user_swdd/assets/fonts/` and `docs/MPU/assets/fonts/`) — SIL Open Font License 1.1; each folder's `FONTS.txt` names the copyrights and sources, and the licence texts lie beside it.
- **Lean 4** (optional, kernel-checks the exported proofs; not bundled) — © Microsoft Corporation, Lean FRO — Apache-2.0. <https://github.com/leanprover/lean4>
- **OSS CAD Suite** (YosysHQ: Yosys, SymbiYosys, Yices, Icarus Verilog, slang), **netlistsvg** and **Node.js** (optional, used by the hardware tools; not bundled) — see each tool's own licence.
