<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Overview — GL in one page `[DRAFT]`

> If you read only one file in this documentation, read this one.

---

## What GL is

**Generative Logic (GL)** is a deterministic computer architecture for automated mathematical reasoning. It starts from a small set of user-supplied axiomatic definitions written in MPL (Mathematical Programming Language), and systematically explores their deductive neighbourhood — enumerating conjectures, discarding those refuted by counterexamples among the named small numerals, and attempting to prove or disprove each survivor by hash-based inference over a distributed grid of logic blocks. All human steering is pre-start (the MPL axioms and the batch configuration that carves out the region of exploration); once the run begins, no goal-setting and no theorem-by-theorem guidance — the system discovers and proves theorems autonomously, with full provenance for every emitted fact.

GL is *not* a general theorem prover in the LEAN / Coq / Isabelle sense. It does not interpret tactics, does not accept human-written proofs as input, and does not aim for expressiveness parity with those systems. Its value comes from the opposite direction: a fixed, auditable execution model whose proof graphs are fully mechanical and designed to be verified, cached, and shipped as a commodity. The output of a GL run is a corpus of theorems plus the provenance-complete proof graph that derived each one — human-readable as HTML, machine-verifiable by an independent external checker.

Canonical results on the current public release:

- **Peano batch** — commutativity and associativity of `+` and `*`, distributivity, ≈58 theorems.
- **Gauss batch** — the autonomous-discovery summation formula in its division-free form `n · (n+1) = 2 · Σ i`.
- **Branching milestone** — rung 1 of the Fundamental Theorem of Arithmetic ladder (`{0,1} = [0,1]` — the set equality of enumerated and interval forms, the first OR-branching milestone). The historical launching example is the OR theorem `or0[7,2,1,3]` ("∀n ∈ N: n = 0 ∨ ∃ predecessor"); see [`20_core_concepts/07_or_branching.md`](20_core_concepts/07_or_branching.md).

The next milestone is the Fundamental Theorem of Arithmetic (FTA). See `docs/fta_ladder/README.md` for the rung-by-rung index and `docs/fta_ladder/rung<N>/current_proof_state.md` for each rung's in-flight state.

---

## The data arrow

A single GL run is entered via `python main.py [--run files/runs/<run>/run.json]`, which is a thin wrapper around `run_modes.full_run` (Python) — the actual batch driver; the run file (default: the main run) names the batches in order. Every run keeps its compiled configs and every output in its own folder `files/runs/<run>/` (written `<run>/` below), so runs coexist and never overwrite each other ([D-696](40_decisions.md#d-696)). `full_run` drives a fixed eight-stage pipeline per batch:

```
              definitions (MPL)         config (JSON)
                    │                        │
                    ▼                        ▼
              ┌──────────────────────────────────────┐
              │  1.  Conjecture generation           │   conjecturer.cpp
              │      combinatorial enumeration        │   <run>/theorems/conjectures.txt
              │      over regularised structures      │
              └──────────────────────────────────────┘
                              │
                              ▼
              ┌──────────────────────────────────────┐
              │  2.  Counterexample (CE) filter      │   conjecturer.cpp (C++ path)
              │      peek-and-prune against small     │   <run>/simple_facts/*.txt
              │      arithmetic tables                │   <run>/theorems/filtered_conjectures.txt
              └──────────────────────────────────────┘
                              │
                              ▼
              ┌──────────────────────────────────────┐
              │  3.  Prover phase                    │   prover.cpp + logical_block/
              │      definition compilation +         │   compiler.cpp (setup)
              │      batched LB execution            │   Prover state
              │      (warm-up + main iterations)     │   <run>/theorems/theorems.txt
              └──────────────────────────────────────┘
                              │
                              ▼
              ┌──────────────────────────────────────┐
              │  4.  Compressor                      │   compressor.cpp
              │      greedy redundancy elimination    │   (prunes theorems.txt)
              └──────────────────────────────────────┘
                              │
                              ▼
              ┌──────────────────────────────────────┐
              │  5.  Raw proof graph emission        │   proof/proof_reconstructor.cpp
              │      per-theorem chapter txt         │   <run>/raw_proof_graph/*.txt
              └──────────────────────────────────────┘
                              │
                              ▼
              ┌──────────────────────────────────────┐
              │  6.  Process proof graph             │   process_proof_graphs.py
              │      variable renaming, pruning       │   <run>/processed_proof_graph/*.txt
              └──────────────────────────────────────┘
                              │
                              ▼
              ┌──────────────────────────────────────┐
              │  7.  Lean export + HTML export       │   proof_export/live.py (with a Lean toolchain)
              │      kernel-checked Lean twins,       │   <run>/books/<tip>/lean_export/
              │      navigable hyperlinked proofs     │   tree_books.py + generate_full_proof_graph.py + lean_pages.py
              │      and unified Proof Library        │   <run>/books/<tip>/*.html, chapter<N>_lean.html, <run>/books/index.html
              └──────────────────────────────────────┘
                              │
                              ▼
              ┌──────────────────────────────────────┐
              │  8.  External verifier               │   verifier.py
              │      independent proof checker        │   stdout: per-tag tally
              └──────────────────────────────────────┘
```

Definition compilation (`compiler.cpp`, producing `<run>/GL_binaries/GL_binary_<Tag>.json`) is folded into the prover's startup — not a separate orchestrated stage. The earlier per-conjecturer normalisation/reshuffle write (`reshuffled_conjectures.txt` / `reshuffled_mirrored_conjectures.txt`) is a runtime workaround inside the conjecturer's emit logic, not a true stage; both files remain on disk but the conjecturer writes them itself.

Stages 1–5 execute inside the C++ binary `gl_quick.exe`. Stages 6–8 are Python, driven by `run_modes.full_run` directly. `run_modes.full_run` invokes `gl_quick.exe --conjecture <tag>` for stage 1, then `gl_quick.exe <tag>` for stages 2+3+4+5 (inside that second invocation, the C++ `run_modes::fullRun(anchor)` in `run_modes.cpp` is the in-binary sub-orchestrator chaining CE filter → prover → compressor → raw emission), then runs stages 6–8 as Python itself.

Multi-batch runs (IncubatorPeano → Peano → IncubatorGauss → main Gauss) loop the pipeline. Within a track, the next batch consumes the previous one's `theorems.txt` directly as proved theorems. Across tracks, a main batch's proved theorems seed the next incubator batch as **external** rules (the incubator-side term for main theorems it loads); incubators feed only their `simple_facts/*.txt` back to the next main batch, indirectly via the CE filter, never as theorems.

---

## Entry points

**Runtime project root.** `project_paths.cpp`, `projectRoot`, resolves the actual
running executable through the operating system and uses its deployed
`GL_Quick_VS/GL_Quick/gl_quick(.exe)` location to select one project tree.
Configuration, definitions, simple facts, theorem pools and proof exports all
share it; native data paths never use a build-time source filename. Copying a
matching executable into another complete worktree therefore relocates these
paths together. `main.py` and `run_modes.py` continue to launch from that same
worktree. Unit tests set their working directory to this resolved root, even
when launched from an unrelated directory. Unexpected executable layout or
failed discovery asserts. `.scripts/tests/test_project_paths.py` checks copied
execution and the relative-path/layout rejection contracts.


| Path | Purpose |
|---|---|
| `main.py` | Top-level Python entry. Checks the run file (`--run`, default `files/runs/main/run.json`), points `GL_CONFIG_DIR` at its compiled configs (`files/runs/<run>/configs`) and `GL_OUTPUT_DIR` at the run's folder `files/runs/<run>`, and calls `run_modes.full_run` with its tree of batches and the branch `--branch <tip>` names (none: the whole tree), or, invoked as `main.py --shortcut [batch]`, `run_modes.shortcut_run` with the tree, the branch and the named batch; before anything changes, the shortcut checks that the branch's shortcut runs the named batch (`run_tree.replay_for_shortcut`, [D-721](40_decisions.md#d-721), [D-798](40_decisions.md#d-798)). |
| `run_modes.py` → `full_run` | Orchestrates the full multi-batch pipeline (incubator batches included, with their own configs, theorem storage and CE tables) over the run's tree of batches: every batch runs once, in tree order, in its own subfolder `files/runs/<run>/<batch>/`, from the input its precursors (its root path) compose (`_run_unit`, `run_tree.materialize`), and keeps only its own outputs with its build record; the finalization joins the subfolders of each branch into the view `files/runs/<run>/proof_graphs/<tip>/`, finishes every branch (verifier, Lean) and writes each branch's self-contained proof books (`books/<tip>/`, optional `books/<tip>/incubator/`) plus the Proof Library (`books/index.html`) (`_finalize_path`; [D-799](40_decisions.md#d-799), [D-798](40_decisions.md#d-798), [D-1060](40_decisions.md#d-1060)); `--branch <tip>` runs and finishes one branch alone. |
| `run_modes.py` → `shortcut_run` | Runs the last `shortcut_batches` batches of one branch (its tip's choice, the run page's Shortcut boxes; always the tip) again, each in its own subfolder, from the subfolders the batches above them left, exactly as `full_run` runs them ([D-697](40_decisions.md#d-697)), then finishes the run's books, which then show that branch, without Lean. Before anything changes it checks those subfolders against the run as it compiles now (`run_tree.shortcut_check`: each has its build record, was built from the same config, supplied conjectures, MPL folder and `ConfigVisu.json`, after the same batches) and refuses with the reason; the configs and supplied conjectures of the batches it runs may change between shortcuts ([D-721](40_decisions.md#d-721)); refresh with a full run. |
| `gl_quick.exe <tag>` | Native prover (single batch). Invoked as a subprocess by `run_modes.py`. Reads its configs from `GL_CONFIG_DIR` and writes below `GL_OUTPUT_DIR` (`project_paths.cpp`, `outputFolder`). Optional batch-path flags `--conjectures-file <path>` / `--externals-file <path>` override the conjecture-list file and the external-theorems load file. |
| `gl_quick.exe --conjecture <tag>` | Conjecturer only — writes `conjectures.txt` in the batch's theorems folder below the output root (`<run>/<batch>/theorems` by default). |
| `gl_quick.exe --mirror-externals <theorems folder>` | Rebuild `compressed_external_theorems.txt` of a theorems folder (relative to the project) without running the prover. |
| `gl_quick.exe --check-conjectures <tag> <rows file>` | Compile supplied conjectures as batch `<tag>` compiles them, one line per compiled conjecture (`run_modes::checkConjecturesRun`); the MPL editor's Compile and the start of every run call it. |
| `gl_quick.exe --compile-hardware <MPL folder> <Name> <output folder>` | The hardware compiler: `<Name>` and every definition it applies to `<Name>.sv` (restricted SystemVerilog) and `<Name>.hw.json`; exit code 2 with one error line for an unsupported construction ([`10_pipeline/11_hardware_compiler.md`](10_pipeline/11_hardware_compiler.md)). The MPL editor's hardware view runs it on demand ([`04_configs.md`](04_configs.md#runs-mpl-folders-and-the-run-configurator), *The hardware view*). |
| `gl_quick.exe --reverse-names <tag> <GL binary or -> <bodies file> <report file> [<export folder>]` | The reverse compiler's naming step: loads batch `<tag>` (`GL_CONFIG_DIR`) and the GL binary, compiles each body with GL's own compiler and reports `<k>	<existing|new>	<compact>`; with an export folder writes the resulting GL binary (`run_modes::reverseNamesRun`, [`10_pipeline/13_reverse_compiler.md`](10_pipeline/13_reverse_compiler.md)). |
| `verifier.py` | External proof checker. Reads a processed graph (the pipeline's: `<run>/proof_graphs/<tip>/processed_proof_graph/`), the nearest `GL_binaries/` above it (the view's) and the nearest `configs/` (the run's). Emits a per-tag tally to stdout. Its default graph `files/runs/main/processed_proof_graph` is the earlier shared layout's: name the graph. |
| `analyze_incubator.py` | Standalone post-run analysis of incubator batch — compares proved vs. conjectured. |

---

## Artefact layout

```
files/
  definitions/         MPL definitions — user-authored input; each file starts with its interface line (Name[args]) :=
  config/              tag_descriptions.json, hand-kept, shared by every run
  runs/<run>/          everything of one run; runs coexist (main, hwv, ...) and never touch each other's folders
   run.json            the run file: named configs, the tree of batches using them, each branch's shortcut choice,
                       the MPL folder (edited in the run configurator)
   configs/            batch configurations compiled from run.json, one Config<Batch>.json per batch of the tree,
                       including ConfigVisu.json (the run's config after the prover, compiled from its MPL folder)
                       and the supplied conjecture rows Conjectures<Batch>.txt
   <batch>/            one subfolder per batch, holding only that batch's own outputs (python/run_tree.py): the
                       batch ran with it as its output root, from the input its precursors composed into it
    batch.json                             its build record: the digests of its config, supplied conjectures, MPL
                                           folder and ConfigVisu.json, its layout, its precursors and its outputs
    GL_binaries/                           its compiled definition structures and compilation state; the shared
                                           registry it leaves for the batches after it
    simple_facts/                          the counterexample facts it prepared (a group's main batches; a batch
                                           that kept no facts file has no such folder)
    theorems/          its theorem files (the folder its config names; the incubators' incubator/theorems)
     conjectures.txt                          conjecturer output (unfiltered)
     filtered_conjectures.txt               conjectures that survived CE filter
     conjectures_<tag>.txt                     the generating batch's conjectures.txt, kept under its tag
     filtered_conjectures_<tag>.txt            the filtering generating batch's filtered_conjectures.txt, likewise
     reshuffled_conjectures.txt                canonical forms of the pool before the relation rules (no later step prunes it)
     reshuffled_mirrored_conjectures.txt       mirrors of the above (also folded into conjectures.txt for proving)
     theorems.txt                    the pool: a compressing batch's whole kept pool, an appending batch's own rows
                                     (FTA2, ENT1, ENT2, HWD1, HWD2 and HWD3 append uncompressed)
     equivalence_candidates.txt             literal classes of a batch with equivalence_round on, each member's lemma rows
     equivalence_round_conjectures.txt      the lemma rows its equivalence round proves (bridges of earlier batches added)
     equivalence_round_theorems.txt         the rows its equivalence round proved, read by the merge
     equivalence_bridges.txt                the lemma rows the round left unproved: protected goals of the main run
     equivalence_added_bridges.txt          those of them no conjecture states: proved without broadcast
     compiled_theorems.txt                  compiled root index, line-paired with theorems.txt (graph pruning)
     externally_provided_theorems.txt       external theorems the batch loads, when it changed them (an incubator:
                                           the main batches' theorems)
     compressed_external_theorems.txt       rebuilt by the batch (originals + mirrors, compressor-pruned), when changed
    raw_proof_graph/   its theorem-list rows and chapters, numbered from 0 (the incubators' incubator/raw_proof_graph)
    incubator/processed_proof_graph/       a group's first main batch: the incubator theorem list its facts came from
   proof_graphs/<tip>/ the view of the branch ending at <tip>, one per tip of the tree: the outputs of the batches of
                       its root path joined below one root as one shared output root would hold them, the registry
                       migrations repeated (run_tree.replay); the finalization of the branch runs with it as the
                       output root; a branch finished after the first keeps its Lean export here
    theorems/  raw_proof_graph/  GL_binaries/  simple_facts/
    incubator/         the incubator batches' theorems/, raw_proof_graph/ and processed_proof_graph/
    processed_proof_graph/
     <N>_single_chapter_proof.txt
     <N>_check_zero.txt + <N+1>_check_induction_condition.txt + <N+2>_induction_typing.txt   (induction triad)
     <N>_reformulated_statement.txt
     <N>_back_reformulated_statement.txt
     <N>_or_theorem.txt
     global_theorem_list.txt                every theorem + its method + its reference
     external_theorems.txt                  raw + renamed external theorems for verifier
   books/              self-contained per-branch proof books (<tip>/) plus the Proof Library landing page (index.html)
    <tip>/             the main book of branch <tip> (index.html with sibling bar and run tree, chapter<N>.html, tags.html),
                       numbered contiguously 0..N-1 over that branch's root-to-tip path ([D-1060](40_decisions.md#d-1060))
     chapter<N>_lean.html                  the chapter's Lean twin (only when the run exported to Lean)
     lean_export/                          the branch's Lean export: selections, certificates/, a Lake project
                                           (GLExport/Generated/*.lean, manifests), kernel_check.log —
                                           written by python/proof_export/live.py when a Lean toolchain is installed
     incubator/                            the branch's incubator book (when the branch's incubators keep history)
  hardware/<MPL folder name>_<key>/<Name>/
                       the MPL editor's hardware view (python/configurator/hardware.py, design_folder): <Name>.sv,
                       <Name>.hw.json, Yosys's structure.json / gates.json / gates.v and their drawings, and
                       check_<run>/ of a check against a run's theorems; emptied at every compile, gitignored
  machine_settings.json
                       this GL folder's machine-local settings (the OSS CAD Suite folder, set in the GUI), gitignored
```

Everything in a run's folder except `run.json` and `configs/` is run output and gitignored (`/files/runs/*/*/` in `.gitignore`, `configs/` excepted). A full run removes, at its start, the folders of the earlier shared layout, the subfolders of batches the run no longer has and the views of tips it no longer has (`run_tree.remove_leftovers`). Only `files/definitions/` (an MPL folder with its `interfaces.json` and conjectures files), the run files `files/runs/<run>/run.json` and `tag_descriptions.json` are user-authored input; the batch configs `files/runs/<run>/configs/Config<Batch>.json` are compiled from the run file by the run configurator (`python python/gui.py`, [`04_configs.md`](04_configs.md#runs-mpl-folders-and-the-run-configurator)). A batch's folder settings (`theorems_folder`, `raw_proof_graph_folder`) name folders relative to the batch's folder `files/runs/<run>/<batch>/`; the run page's compile and the run's start refuse a folder the run cannot use and every `background_theorems_folder` (`python/batch_folders.py`, [D-722](40_decisions.md#d-722)). Deleting a run in the run configurator deletes its folder; run main cannot be deleted.

---

## Key source files

Python (`main.py` at the root, every other module in `python/`; each carries the licence header):

| File | Role |
|---|---|
| `main.py` | Entry point. |
| `gui.py` | The run configurator: serves `python/configurator/` (local browser GUI: the run configurator edits runs, their configs and their tree of batches, the MPL editor an MPL folder's definitions and its interfaces.json; saves them with their compiled batch configs, and saves or loads a run with everything that belongs to it in a folder, `python/configurator/variants.py`; `--compile <run>` compiles without the GUI; `--install-shortcut` puts a double-click icon in the project folder, and nowhere else, as do the double-click installers `Install Generative Logic.cmd` (Windows) and `Install Generative Logic.command` (macOS)). |
| `run_modes.py` | Orchestration. |
| `configuration_reader.py` | Reads JSON config, exposes `input_args` / `output_args` / `definition_sets` / `theorems_folder` and, from `ConfigVisu.json`, each MPL's `notation`. |
| `expression_utils.py` | String-parsing helpers surviving from the pre-C++-conjecturer era. |
| `incubator_to_simple_facts.py` | Converts proved incubator theorems to CE-filter tables (one name per number). |
| `process_proof_graphs.py` | Variable renaming + pruning + global theorem list generation. |
| `generate_full_proof_graph.py` | Processed proof graph → navigable HTML. |
| `visu_helpers.py` | HTML rendering helpers; `ReadableForm`, the common-notation renderer of the proof books and the MPL editor, which reads every MPL through its notation. |
| `notation_template.py` | The template language of the MPLs' common notation (a LaTeX subset): `parse` reads a notation's templates into nodes with located problems; the atomic MPLs' fixed notations. |
| `verifier.py` | **Independent** external proof checker. Must not import from prover or `expression_utils`. |
| `analyze_incubator.py` | Standalone post-run analysis. |
| `assertion_guard.py` | `require_assertions`: every Python entry point stops with status 2 under `python -O` / `PYTHONOPTIMIZE`, which would remove the assert statements GL's checks are made of ([D-454](40_decisions.md#d-454)). |
| `parameters.py` | A single debug flag, kept around for historical reasons. |

C++ (under `GL_Quick_VS/GL_Quick/src/`, each carries the licence header):

| File | Role |
|---|---|
| `main.cpp` | Binary entry. Parses `--mirror-externals` / `--conjecture` / `--check-conjectures` / `--compile-hardware` / `--reverse-names` / `--ce-only` / `--unit-tests`, else runs one batch. Dispatches. |
| `hardware/hardware_compiler.cpp/.hpp` | The hardware compiler behind `--compile-hardware`: MPL truth tables and gate structures to SystemVerilog and the `gl-hardware-1` JSON ([`10_pipeline/11_hardware_compiler.md`](10_pipeline/11_hardware_compiler.md)). |
| `run_modes.cpp` | Thin C++ orchestrator — `fullRun(anchor_id)` runs prover → compressor → raw graph. |
| `parameters.hpp` | `ProverParameters`, `ExecutionParameters`. |
| `compiler.cpp/.hpp` | MPL → compiled `CoreExpressionConfig`, anchors, `makeAnchorSignature`. |
| `memory.hpp`, `memory_infra/hash_memory.hpp` | Private logical-block and hash state; named operation owners and diagnostic/serialization readers retain the existing physical storage and deload layout. |
| `prover.cpp/.hpp` | Small private-state coordinator; phase orchestration and retained batch lifetimes. |
| `compiler/` | Parsing, normalization, definition/reuse ownership, structural and rule-family compilation, persistence and type analysis. |
| `logical_block/`, `inference/` | Focused statement, scope, equivalence, case, admission, rejected-source and hash algorithms; the Phase 2 join (`inference/join_core.hpp`, `inference/join_firing.cpp`). |
| `proof/` | Grid construction, phase-two execution, barriers, publication, reconstruction and graph writing. |
| `proof/proof_reconstructor.cpp`, `proof/proof_graph_writer.cpp` | Proof reconstruction and chapter export; compiled-definition persistence belongs to `compiler/compilation_persistence.cpp`. |
| `conjecturer.cpp/.hpp` | C++ conjecture generator (replaces the retired Python `create_expressions.py`). |
| `compressor.cpp/.hpp` | Post-proof redundancy elimination. `Compressor::run`, `isDerivable`. |

Build: MSBuild (VS 2022 Community); no GPU toolkit is needed (the GPU route and Vulkan were removed, [D-897](40_decisions.md#d-897)). Single output binary: `GL_Quick_VS/GL_Quick/gl_quick.exe`. See the *Build and run* section of [`AGENTS.md`](../../AGENTS.md) for the exact build command.

---

## Core idea — why this architecture

GL's central bet is that **mathematical inference is saturation over indexed memory**, not a search problem. Traditional theorem provers explore a search tree of tactics or rewrites; GL fires every applicable rule against everything a logic block knows:

1. Every proved expression is stored in a per-LB statement list, encoded by its structural signature.
2. Compiled implications (the axioms + previously-proved theorems) are installed as rules `premise_signature → conclusion_template`: keyed in the per-LB **hash memories** and recorded in the LB's join rule store.
3. On every step (Phase 2), a join binds every rule's premises against the LB's sorted known expressions; each complete binding fires the implication and the conclusion is emitted.

The upshot: each step is deterministic. Exploration happens by breadth — multiple LBs firing in parallel, communicating via the mail system between cycles.

This design has consequences that shape everything else in the codebase:

- **Expressions are structurally canonical.** Normalisation (`reshuffledTheorems`) and compilation (`CoreExpressionConfig`) ensure hash-signature uniqueness. Two theorems that differ only in bound-variable names must hash identically.
- **Provenance is first-class.** Every hit records who cited whom, into `exprOriginMap` — the raw material for the proof graph.
- **Scope is explicit.** A proof under a hypothesis lives in its own `validityName` scope, which is literally a stack of names encoded via `NameMap::encodePush`. Escalating a conclusion from a hypothesis scope to its parent requires explicit integration.

The **Logic Block grid** abstraction (see [`20_core_concepts/01_logic_blocks.md`](20_core_concepts/01_logic_blocks.md)) is what makes this scale: each LB is a self-contained rule engine with local memory, communicating only between cycles. The grid is conceptually distributed (maps naturally onto an ASIC fabric; for the silicon roadmap).

---

## Where to look for what

When you (future agent) hit a specific question, this table points you at the right chapter:

| Question | Chapter |
|---|---|
| *What does the MPL in `files/definitions/NaturalNumbers.mpl` mean?* | [`10_pipeline/01_mpl_definitions.md`](10_pipeline/01_mpl_definitions.md) |
| *Why did conjecturer emit this specific theorem?* | [`10_pipeline/02_conjecturer.md`](10_pipeline/02_conjecturer.md) |
| *Why did the CE filter keep / drop this conjecture?* | [`10_pipeline/03_ce_filter.md`](10_pipeline/03_ce_filter.md) |
| *What is the prover doing when it runs stage 5?* | [`10_pipeline/04_prover.md`](10_pipeline/04_prover.md) |
| *What is `multiplyImplication` (retired)?* | [`10_pipeline/04_prover.md`](10_pipeline/04_prover.md) (retired in `D-1267`) |
| *Why did the compressor eliminate this theorem?* | [`10_pipeline/05_compressor.md`](10_pipeline/05_compressor.md) |
| *How does a raw chapter become a processed chapter?* | [`10_pipeline/06_process_proof_graph.md`](10_pipeline/06_process_proof_graph.md) |
| *Why did the verifier report a failure on tag X?* | [`10_pipeline/08_verifier.md`](10_pipeline/08_verifier.md) + [`20_core_concepts/08_proof_tags.md`](20_core_concepts/08_proof_tags.md) |
| *What is a Logic Block, operationally?* | [`20_core_concepts/01_logic_blocks.md`](20_core_concepts/01_logic_blocks.md) |
| *How does the mail system ensure consistency?* | [`20_core_concepts/03_mail_system.md`](20_core_concepts/03_mail_system.md) |
| *What are scope names and how are they encoded?* | [`20_core_concepts/04_validity_stack.md`](20_core_concepts/04_validity_stack.md) |
| *What does `!(=[a,b])` propagate under an equivalence class?* | [`20_core_concepts/05_equivalence_classes.md`](20_core_concepts/05_equivalence_classes.md) |
| *What happens on a case split via OR?* | [`20_core_concepts/07_or_branching.md`](20_core_concepts/07_or_branching.md) |
| *What does the `variable copy` tag mean?* | [`20_core_concepts/08_proof_tags.md`](20_core_concepts/08_proof_tags.md) |
| *Can I make this change safely?* | [`30_invariants.md`](30_invariants.md) — check for a relevant I-row before touching code. |
| *Why is the code written this way and not another?* | [`40_decisions.md`](40_decisions.md) |
| *What keeps biting us?* | [`50_gotchas.md`](50_gotchas.md) |

---

## What this overview does not cover

- The full MPL grammar (see [`10_pipeline/01_mpl_definitions.md`](10_pipeline/01_mpl_definitions.md)).
- The per-tag verifier algorithms (see [`10_pipeline/08_verifier.md`](10_pipeline/08_verifier.md) + [`20_core_concepts/08_proof_tags.md`](20_core_concepts/08_proof_tags.md)).
- The incubator's role in generating future CE tables (see [`10_pipeline/09_incubator.md`](10_pipeline/09_incubator.md)).
- The RT campaign, the FTA ladder, or the ASIC roadmap — all tracked in project entries.
- Commercial licensing terms — see [https://generative-logic.com/license](https://generative-logic.com/license).

---

## Weaknesses

### Known & tracked

- **Induction-typing soundness — shipped.** The prover historically scheduled induction on bound variables without first verifying membership in `N`. For a bound variable that appears only in negations, existence heads, or bare equalities, this was unsound. **Fix shipped:** the prover now proves `(in[digitArg, N])` as an auxiliary triad before promoting an induction theorem; chapters of the form `<N>_induction_typing.txt` carry the typing derivation; the verifier's `induction typing` checker walks every `method = induction` row and verifies its accompanying typing chapter. See [I-18](30_invariants.md#i-18) and the historical record in [`docs/agentic_swdd/induction_typing_plan.md`](induction_typing_plan.md).
- **`<run>/GL_binaries/` is regenerated every run.** Not tracked in git: a fresh checkout runs the pipeline before the verifier. Each batch's per-batch JSON file is rewritten end-to-end during that batch. Consequence: examples in this document that quote GL-binary JSON fragments must be regenerated when definitions change.

### Suspected fragility

- **No tested single-tag regression.** The verifier emits a per-tag tally, but there is no CI that fails the build when any row goes non-zero. A silent regression in a single checker can persist across multiple commits before the maintainer notices.
- **Incubator ⟷ main cross-contamination.** A recent Gauss incubator config change affected Peano CE behaviour — suggesting the two pipelines share more state than intended (probably through the simple-facts fact-table loader).. Unresolved.

### Not exercised by tests

- **Multi-batch runs past two batches.** The `run_modes.full_run` loop is designed for arbitrarily many batches in a tree of any shape; the routine `main` tree runs `Peano -> Gauss`, then splits into the fast supplied FTA trunk `FTA1 -> FTA2 -> {ENT1 -> ENT2, HWD1}` and the parallel discovery branch `IncubatorFTA1 -> IncubatorFTA2 -> FTAD` ([D-1061](40_decisions.md#d-1061); see [`10_pipeline/04_prover.md`](10_pipeline/04_prover.md#batch-subfolders-the-view-and-the-shortcut)). `tests/test_external_conjectures.py` pins the batch order with the native and finalization steps mocked, `tests/test_run_steps.py` the steps and finalizations of a forked tree; no unit test runs two real batches end to end.
- **Non-`main` namespace handling in the verifier.** The verifier has 27 hardcoded `line.namespace == "main"` checks. Any future proof graph that legitimately uses non-`main` namespaces outside the already-enumerated cases would silently fail all those checkers. (Related: [`10_pipeline/08_verifier.md`](10_pipeline/08_verifier.md) weaknesses subsection.)


Compiled registries have a schema-1 `GL_compilation_state_<Tag>.json` companion
containing next-number counters and numbered-to-public replacement records.
`compilation_state.py` migrates active references before cross-batch merging;
every batch's subfolder keeps this state with its compiled definitions, which the shortcut reads.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
