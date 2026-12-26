<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# External hardware check `[DRAFT]`

## Purpose

[`hardware_check.py`](../../../python/hardware_check.py) checks a design emitted by the hardware compiler (`gl_quick.exe --compile-hardware`, [chapter 11](11_hardware_compiler.md)) with external hardware tools, against the theorems GL proved about the design's MPL definitions. It is the second, independent leg of the HWD guarantee: GL proves a statement about the MPL construction (checked by the verifier and the Lean kernel); this module checks the same statement on the emitted SystemVerilog, by a translation path that shares no code with the compiler. A compiler error that changes a module's behaviour shows up as a failed check.

## Data flow

Inputs: the emitted `<Top>.sv`, the compiler's `<Top>.hw.json` (format `gl-hardware-1`), the MPL folder the design was compiled from, the proved theorems (one MPL per line, typically `theorems.txt` of a branch's view `files/runs/<run>/proof_graphs/<tip>/theorems/`, which joins the theorems of the branch's batches), and an OSS CAD Suite folder. The design is a design of bits: `load_design` asserts, naming the module, when the description holds a module of words (an array, a wiring array or a structure of arrays, `WORD_MODULE_KINDS`), whose test is its round trip. `check_design` writes into one output folder:

| Output | Producer |
|---|---|
| `hwd_check_<k>.sv` | `CheckBuilder.translate`: one check module per theorem that applies a module of the design (`uses_design`) |
| `hwd_check_<k>.sby` and its log | `symbiyosys`: k-induction with Yices, proving `always_comb assert (ok)` |
| `hwd_check_<k>_bench.sv` and its logs | `icarus`: every input row of the check, counting rows where `ok` is not 1 |
| `structure.json`, `structure.svg` | `synthesize`, `draw`: Yosys `hierarchy`/`proc -norom` (`YOSYS_PROCESSES`, the fragment the reverse compiler's circuits use too, so the multiplexer gate's eight-row table is drawn as gates, not as a read-only memory) keeps one box per instance (the MPL's own structure), netlistsvg draws it; `draw` hands netlistsvg `<drawing>_drawn.json`, the netlist with its cells in drawing order (`drawing_order`: sorted by the lowest and highest index of a word bit they read), so every split and join lists a word's bits 0, 1, 2, … from the top (ABC's gate netlist otherwise listed them as 2, 1, 3, 0) |
| `gates.v`, `gates.json`, `gates.svg` | `synthesize`, `draw`: Yosys `synth -flatten` and ABC mapping to AND, OR and XOR gates; the empty `$scopeinfo` cells flattening leaves (one per former instance, which netlistsvg would draw as empty boxes) are deleted before writing |
| `equivalence.sby` and its log | `equivalence`: a Yosys `miter -equiv` of the emitted design against `gates.v`, proved by SymbiYosys |
| `reverse/` | `reverse_compiler.round_trip_design` ([chapter 13](13_reverse_compiler.md)): the circuit Yosys makes of the emitted design, reverse-compiled through GL's own compiler against a batch of the MPL folder's definitions; every module must come back as the definition of its own name |
| `mutant_<k>/` | `truth_table_mutants`: one copy of the design per flipped truth-table output, run against the checks in Icarus until one fails, and reverse-compiled (`mutant_<k>/reverse/`): its round trip must fail |
| `hardware_check.json` | the report (format `gl-hardware-check-1`); `summary` turns it into lines and one verdict |

The tools run as child processes with `suite_environment`: `YOSYSHQ_ROOT`, the suite's `bin` and `lib` first on that child's PATH, and the suite's Python for the script launchers. The machine's PATH is never changed.

Callers: the command line (`main`, the suite from `--suite` or `GL_OSS_CAD_SUITE`) and the MPL editor's hardware view (`configurator/hardware.py`): its Compile to hardware runs `synthesize` and `draw` into the design folder (an array at the width the view's control chose, `hardware.array_parameters`), its Check runs `check_design` with the theorems of a chosen run, read from the views of the branches of its tree ([`04_configs.md`](../04_configs.md#runs-mpl-folders-and-the-run-configurator), *The hardware view*).

## Translation of a theorem

A theorem is an implication whose first premise is its anchor. `CheckBuilder` walks the implication chain:

- **Anchor slots** take their meaning from the anchor's own parameter names (`anchor_roles`): `i<k>` is the number k, `+` and `*` are addition and multiplication, `s` is the successor. This is the naming convention the common notation already reads, and the one the hardware compiler uses for its bit constants.
- **Hardware premise** (an application of a module of the design): an instance of the emitted module. The constant slots `i0`, `i1` must receive the anchor's 0 and 1. An input receives a constant literal, a known bit, or a variable not yet determined, which becomes an input of the check module. An output determines a variable not yet determined; an output whose variable is already known gets its own wire and a condition equating the two.
- **Arithmetic** (`in3` with the anchor's `+` or `*`, `in2` with its successor, `=`): with exactly the result undetermined it computes a 32-bit natural (`logic [31:0] n_<name>`); with every value known it is a condition.
- **Membership in the naturals** (`in[x,N]` with the anchor's set of naturals, the slot the anchor names `N`; `membership`): every value the check computes with is a natural number by construction (bits, constants and 32-bit naturals are unsigned). As a premise it adds no condition; as a conclusion it is `1'b1` once x is known and unsupported while x is undetermined. The supplied typing row of the full adder ("an xor output is a natural number") has this conclusion.
- **Helper predicate** (any other definition of the MPL folder, such as `adderEq` or `mac`): replaced by its MPL body, parameters substituted and bound names prefixed `u<k>_` (`unfold`).
- **Existence in a conclusion** (`!(>[w](P)...!(Q))`, read by `existence_chain`): a relation that determines a witness from known values defines it, since the relations are total functions ("there is t with t = d·w and R(t)" is "R(d·w)"); the remaining conjuncts are conditions.

The check module's output is `ok = premise conditions → conclusion`; inputs are 1-bit, naturals 32-bit, so the arithmetic of the ladder's small values cannot overflow.

## Unsupported statements

`UnsupportedTheorem` is a defined result, reported per theorem with its reason: a natural number at a hardware input, a witness no relation determines, a universal premise (a rule), a constant passed to the wrong constant slot, an application of something that is neither hardware, arithmetic nor a definition of the folder. The negation of anything built from atoms by negation and conjunction is translated (`propositional`), so an either-or conclusion, "a gate's output is 0 or 1", is checked; the negation of a conjunction that holds an implication or an existence is unsupported, since it binds variables of its own. `summary` lists an unsupported theorem as not checked and counts it; it does not fail the design, since run `main` proves many theorems that name a gate beside other circuits or words ([D-1273](../40_decisions.md#d-1273)). The overall verdict requires that every checked theorem passes both tools and that at least one of them applies the design's top module: the flipped copies change truth tables, not wires, so checked theorems about the gates alone would say nothing about how they are connected. It also requires the netlist equivalence, the design's reverse compilation to come back as the definitions of its own names, and every flipped copy to be caught both by a theorem and by reverse compilation: the check exercises the compiler and the reverse compiler at every run.

## Weaknesses

### Known & tracked

- **Fixed 32-bit naturals.** Adequate for bits and small sums; word-level rungs (ripple-carry adder for every width) need widths derived from the statement.
- **Exhaustive simulation only up to `MAX_EXHAUSTIVE_INPUTS` (20) inputs.** Larger checks rely on SymbiYosys alone.
- **Mutants cover truth-table outputs only.** Structural mutants (a swapped or rewired connection) are not generated; the reverse compiler's round trip fails on a rewired design (its tests rewire one), but the check does not generate such copies itself.

### Suspected fragility

- `truth_table_mutants` reads case items by text pattern (`<n>'b<bits>: <output> = 1'b<bit>`); a change of the compiler's emission layout must keep that pattern or update the reader.
- EQY, YosysHQ's equivalence front end, needs `make`, which the Windows OSS CAD Suite does not ship; the miter path replaces it. If EQY is wanted later, `make` must be installed.

### Not exercised by tests

- Theorems whose conclusion is a hardware application (symmetries such as `xorGate(a,b,c) ⇒ xorGate(b,a,c)`); the code path exists (`instance(..., claim=True)`), the ladder's rows do not use it.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
