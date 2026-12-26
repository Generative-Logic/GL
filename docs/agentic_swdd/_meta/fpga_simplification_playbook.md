<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# FPGA Simplification Playbook

This playbook governs the permanent background campaign to shrink and generalize the Phase 1, Phase 2, and Phase 3 prover compute cores so they map cleanly onto field-programmable gate array fabric and direct application-specific integrated circuit synthesis while keeping proof output, runtime, memory, and static hardware guarantees unchanged or better.

## Mission and hardware context

The primary blocker for both field-programmable gate array mapping and direct silicon synthesis is the code footprint of the Phase 1, Phase 2, and Phase 3 compute cores: control-path size, lookup and synthesis area, and instruction footprint. Simplifying and unifying redundant structure removes dead code, exposes true shared primitives, and reduces hardware and maintenance cost simultaneously.

Batches land onto `main` one by one on arrival as soon as each cohesive batch passes every verification gate. The campaign never waits for all subsystems to be finished before landing completed work.

## Primary key performance indicators

All code-size measurements come from `.scripts/check_prover_code_size.py`, rooted at the four compute-core entry points (`Prover::performElemPhase1`, `Prover::performElem2`, `Prover::performElemPhase2`, and `Prover::performElemPhase3`) using the same call graph as `.scripts/check_prover_fpga_static.py`:

- **Executable lexical code tokens (`exec_tokens`):** Comment-free, whitespace-normalized C++ lexical tokens excluding `#include` lines. Every string literal (including raw strings) and character literal counts as one token, and every multi-character operator counts as one token.
- **Executable lines (`exec_lines`):** Comment-free non-blank lines excluding `#include` lines.
- **Tracked scopes:** Both `reachable_phase123_functions` (primary compute-core metric) and `total_prod` (all prover production files excluding `tests/`, `json.hpp`, and host-only driver files excluded by `check_prover_fpga_static.py`), plus per-file and per-subsystem breakdowns. Full-file `code_tokens` and `code_lines` (including `#include` lines) are reported alongside the primary metrics for visibility.

Every batch must hold these hard invariants flat or better:

- Identical theorem counts on every batch of the full run compared to the current `main` baseline.
- Zero verifier failures and all Lean 4 kernel checks passing.
- Equal or faster prover runtime (no batch regression beyond run-to-run noise).
- Equal or lower peak memory and zero new deloading.
- Zero reachable heap allocations (`.scripts/check_prover_fpga_static.py` passes with zero violations).
- Zero reachable recursion or recursive lambdas (`.scripts/check_prover_no_recursion.py` passes with zero strongly connected components).

## Anti-gaming rules

The code-size metric exists to force real structural unification and dead-code removal, never cosmetic compression. The `--anti-gaming-check` flag in `.scripts/check_prover_code_size.py` and adversarial code review enforce all of the following rules:

1. **No identifier shortening.** Keep descriptive variable, parameter, struct, and function names. On any modified file with at least twenty identifiers, a drop of more than eight percent in average non-keyword identifier length fails the check.
2. **No multi-statement single-line packing.** Keep normal formatting with one statement per line. Increasing the count of non-`for`-header lines carrying two or more semicolons by more than two on any modified file or across modified files fails the check.
3. **No comment or documentation stripping.** Preserve Doxygen blocks and meaningful inline comments. Deleting comments to distort totals fails the check when a shrinking file drops more than twenty comment lines and loses more than twenty-five percent of its comment-to-executable-line ratio.
4. **No preprocessor macro stuffing.** Do not replace functions or typed code with `#define` macros to hide tokens or obscure structure. Adding `#define` directives in modified or added files fails the check unless explicitly justified and approved.
5. **No hiding code outside measured roots.** Do not move compute-core logic into excluded files, generated blobs, or unmeasured helper paths.
6. **No counting header pruning toward the primary metric.** Unused `#include` removal is welcome for compile speed, but `#include` lines are excluded from `exec_tokens` and `exec_lines` so header trimming cannot inflate the primary simplification score.

## Two-tier discipline: structural simplification versus behavioral generalization

Separate every proposed change into one of two tiers before editing code:

- **Tier 1 (semantics-preserving structural simplification):** Dead code removal, duplicate helper and pass unification, shared indexing, lookup, sorting, and backtracking primitives, and provably equivalent redundant-branch elimination. Tier 1 work is authorized within an active simplification batch without altering prover behavior.
- **Tier 2 (behavioral generalization or semantic branch removal):** Removing a special-case pass, relaxing a scope or visibility filter, or replacing a semantic branch with a broader rule. Tier 2 changes require a written subsumption proof establishing why every removed behavior is mathematically subsumed, plus explicit maintainer approval before any code is modified. Unchanged theorem counts on the current `main` workload alone never prove that a semantic branch is redundant.

## Aggressive-speed policy

Explicit maintainer policy for this campaign favors aggressive speed over merge-conflict avoidance. Do not artificially shrink batches, leave obvious adjacent duplicates behind, or throttle progress merely because another parallel branch may touch the same files. Merge conflicts are handled by the maintainer on integration; each batch should simplify a cohesive, substantial area of Phase 1, Phase 2, or Phase 3 so executable lines and lexical code tokens drop substantially on every landing.

## Mandatory pre-analysis and batch-by-batch workflow

Every batch follows the same six steps:

1. **Refresh baseline:** Record the current `main` snapshot with `.scripts/check_prover_code_size.py --write-baseline <path> --top 25` before making code edits.
2. **Write deep pre-analysis first:** Before writing code, add the batch's mental model, exact overlap matrix, invariant audit (scope filters, sort tie-breakers, copy-before-mint lifetimes, canonical equivalence checks, and witness budgets), and extraction strategy to [`fpga_simplification_analysis.md`](fpga_simplification_analysis.md).
3. **Implement cleanly:** Keep all new code zero-heap, zero-recursion, assertion-driven (no defensive fallbacks), and fully documented with Doxygen blocks and direct unit tests for every new main-pipeline function.
4. **Run fast static and script checks:**
 - `.scripts/check_prover_code_size.py --diff <baseline> --anti-gaming-check <baseline> --top 25`
 - `.scripts/check_prover_fpga_static.py`
 - `.scripts/check_prover_no_recursion.py`
 - `.scripts/find_debug_dumps.py --fail-on-traps`
 - `.scripts/sanitize_swdd.py --self-test` and `.scripts/sanitize_swdd.py --dry-run`
 - Unit tests for `.scripts/tests/test_check_prover_*.py`
5. **Run build, native unit tests, and full dump-free tree run through the shared queue:** Execute the normalized Windows Release x64 build, `gl_quick.exe --unit-tests`, and the full `main` run (`.scripts/gui_run.py --run main`) with dump matching targeted at `"__no_dump_target__"`. Confirm exact theorem counts, zero verifier failures, all Lean 4 checks passing, zero trace bytes, and equal or better runtime and peak memory.
6. **Update living analysis and run adversarial review:** Record the actual before/after code-size numbers, runtime, memory, and updated roadmap in [`fpga_simplification_analysis.md`](fpga_simplification_analysis.md) before spawning an adversarial diff review after the full tree run passes. Apply any review fixes, re-verify, and leave the branch pushed and ready for landing on maintainer instruction.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
