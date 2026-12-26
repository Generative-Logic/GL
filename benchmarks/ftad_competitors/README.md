# Non-AI Symbolic Competitor Benchmarks for the FTAD Study

This folder contains the exact problem encodings, benchmark generator, runner
script, and recorded local results for the non-AI symbolic prover and theory
explorer comparisons reported in Section 5 of the paper
*Configuration-Driven Automated Rediscovery of the Fundamental Theorem of
Arithmetic: Interactive Theory Exploration with Generative Logic*.

## Contents

- `generate_benchmarks.py` -- deterministic stdlib-only generator that produces
  all files under `generated/`.
- `run_competitors.py` -- portable runner for all six external systems across
  Suites A, B, and C.
- `generated/suite_a/` -- 8 cold FTA milestones (`M1`--`M8`), each posed without
  the others, in SMT-LIB 2.6 (`smt/*.smt2`) and pure first-order TPTP FOF
  (`tptp/*.p`).
- `generated/suite_b/` -- 25 dependency-ordered FTA steps (`L01`--`L25`) in
  SMT-LIB 2.6 (`smt/*.smt2`) and TPTP FOF (`tptp/*.p`), where each step
  receives all preceding steps as axioms.
- `generated/suite_c/` -- Peano arithmetic inputs for TheSy (`peano_gl.th`) and
  CCLemma (`peano_gl.ceg`). Suite C also runs three example files that come with
  the two tools: TheSy's `theories/nat.th`, CCLemma's `examples/add.ceg` and
  `examples/mtp.ceg`.
- `results_competitors.json` -- the complete per-problem results, with output
  snippets, recorded on the reference laptop; `results_competitors.md` -- their
  summary per solver.

## Encoding Summary

- **SMT-LIB 2.6 (`UFDT`, used by Vampire, cvc5, and Z3):** native algebraic
  datatypes `Nat` (`Z`, `S`) and `ListNat` (`Nil`, `Cons`), with all six
  recursive functions (`add`, `mul`, `prod`, `in_list`, `prime_list`, `noninc`)
  defined via standard SMT-LIB 2.6 `define-fun-rec` and `match`. Proved Peano
  arithmetic laws are supplied as background axioms, matching GL's `Peano`
  batch; relational predicates (`le`, `lt`, `dvd`, `is_prime`, `coprime`,
  `bez1`, `rem_rel`) match GL's MPL definitions, and `prime_factor_seq` states
  GL's `primeFactorSeq` for lists, where GL has sequences on an interval of
  positions.
- **TPTP FOF (used by E Prover):** pure first-order encoding without an
  induction schema or predecessor exhaustiveness axiom, serving as a
  non-inductive first-order baseline.

## Solver Versions, Flags, and Core Usage

Reference measurements were collected on an Intel Core i9-13900HX laptop
(24 cores, 32 logical processors, 32 GiB RAM, Windows 11 Home, WSL2 Ubuntu
exposing all 32 logical processors):

| System | Version | Environment | Cores | Flags / Budget |
|---|---:|---|---:|---|
| Vampire | 5.1.2 | WSL2 Ubuntu | 32 | `--input_syntax smtlib2 --mode portfolio --schedule induction --cores 0 -t 30` |
| E Prover | 3.6.5 | WSL2 Ubuntu | 32 | `--auto-schedule=Auto --tstp-format --cpu-limit=30` (30 s wall cap) |
| cvc5 | 1.5.0 | Windows x64 | 1 | `--quant-ind --tlimit=30000` (Windows build lacks `<sys/wait.h>` portfolio mode) |
| Z3 | 5.5.0 | Windows x64 | 1 | `-T:30` (parallel cube-and-conquer targets `QF_BV`/SAT only, not quantified `UFDT`) |
| TheSy | commit `a85b011` (2021-04-29) of <https://github.com/eytans/TheSy>, compiler warnings removed | WSL2 Ubuntu | 1 | 60 s wall cap per theory |
| CCLemma | commit `0ba31e3` (2024-07-07) of <https://github.com/cole-k/cc-lemma> | WSL2 Ubuntu | 1 | 60 s wall cap per task |

## Reproducing

Run both scripts in this folder.

1. Regenerate the benchmark files (optional; identical files are tracked under `generated/`):

   ```bash
   python generate_benchmarks.py
   ```

2. Run the benchmark suite. It writes `results_competitors.json` and
   `results_competitors.md` anew, over the recorded results:

   ```bash
   python run_competitors.py
   ```

   Set the binary paths with the flags `--vampire`, `--eprover`, `--cvc5`,
   `--z3`, `--thesy` and `--cclemma` or the environment variables `VAMPIRE_BIN`,
   `EPROVER_BIN`, `CVC5_BIN`, `Z3_BIN`, `THESY_BIN` and `CCLEMMA_BIN`. Without
   them cvc5 and Z3 are taken from the `PATH`, and so are Vampire and E Prover
   when they run natively; the others, and Vampire and E Prover inside WSL2, are
   looked for below `~/tools/`. The three example files have flags and variables
   of their own (`--thesy-nat`, `--cclemma-add`, `--cclemma-mtp`; `THESY_NAT`,
   `CCLEMMA_ADD`, `CCLEMMA_MTP`). On Windows, Vampire, E Prover, TheSy and
   CCLemma run inside the WSL2 distribution `Ubuntu`; `--wsl-distro` names
   another one.

   Use `--preflight` for a fast smoke check: four representative problems
   (`M1`, `M3`, `L22`, `L23`), 3 seconds for each problem and prover, no
   results written.
