<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Pipeline · Stage 2 — Counterexample filter `[DRAFT]`

> Normalisation/reshuffle is no longer a separately orchestrated stage — it is a workaround inside the conjecturer's emit logic. The `reshuffled_*.txt` files are still written, but the conjecturer writes them itself.

> **Input:** `conjectures.txt` of the batch's theorems folder (conjecturer output; the folder its config's `theorems_folder` names below the output root, the batch's subfolder: `files/runs/<run>/<batch>/theorems` by default) + `mirror_pairs.txt` (conjecturer-written mirror pairing for the mirror-refutation pass; read by `Prover::loadMirrorPartners`, which `Prover::runCeFilterOnly` calls, from the counterexample filter's folder `Prover::filteredConjecturesDirectory`, where the filtered conjectures also go: the batch's theorems folder, where the batch's conjecturer, or `_prepare_batch_conjectures` for a supplied-only batch, writes them) + `simple_facts/simple_facts_<anchor>_<n>.txt` below the output root (fact tables, composed into the batch's subfolder from the batches before it, `run_tree.compose_facts`) + `parameters.skip_ce_filter` / `parameters.mirror_refutation` flags.
> **Output:** `filtered_conjectures.txt` of the batch's theorems folder (surviving conjectures; `files/runs/<run>/<batch>/theorems` by default), kept after a generating batch as `filtered_conjectures_<tag>.txt`. The shortcut runs a batch again in the same subfolder, so its files lie where the full run's lay.
> **Owner:** `filter.cpp` (`Prover::filterConjecturesWithCE`, `Prover::runCeFactJoinRound`), `inference/ce_fact_join.hpp` (`CeFactJoin`, `ceReadJoinRule`, `CeJoinVisitor`) and `proof/counterexample_filter.cpp` (`CounterexampleFilter`); the matching is the shared join core's (`inference/join_core.hpp`, `joinDescend`). Public surface (top-level entry points):
> - `CounterexampleFilter::readSimpleFacts` ([`proof/counterexample_filter.cpp`](../../../GL_Quick_VS/GL_Quick/src/proof/counterexample_filter.cpp)) — load the active anchor's files of the `simple_facts` folder below the output root (the batch's subfolder); the file selection is `gl::simpleFactsFilesIn` ([`project_paths.cpp`](../../../GL_Quick_VS/GL_Quick/src/project_paths.cpp)), shared with the conjecturer's truth tables (`Conjecturer::readFactTable`, [D-763](../40_decisions.md#d-763)).
> - `Prover::filterConjecturesWithCE` ([`filter.cpp`](../../../GL_Quick_VS/GL_Quick/src/filter.cpp)) — top-level orchestrator (the per-fact-file loop body).
> - `CounterexampleFilter::saveFilteredConjectures` ([`proof/counterexample_filter.cpp`](../../../GL_Quick_VS/GL_Quick/src/proof/counterexample_filter.cpp)) — write survivors.
>
> Internal surface (only called from inside `filterConjecturesWithCE`):
> - `CeFactJoin::build` / `CeFactJoin::reset` ([`inference/ce_fact_join.hpp`](../../../GL_Quick_VS/GL_Quick/src/inference/ce_fact_join.hpp)) — the fact table's lines read as rows and sorted, with their names, for the pass; released after it ([The fact join](#the-fact-join)).
> - `Prover::runCeFactJoinRound` ([`filter.cpp`](../../../GL_Quick_VS/GL_Quick/src/filter.cpp)) — judge one round: `ceReadJoinRule`, `CeFactJoin::judge`.
>
> The CE-only `ContradictionItem` row type lives in [`filter.hpp`](../../../GL_Quick_VS/GL_Quick/src/filter.hpp). `filterConjecturesWithCE` and `runCeFactJoinRound` are `Prover` members (declared in `prover.hpp`); the join is the prover's member `Prover::ceFactJoin`; the `CounterexampleFilter` functions above are members of `CounterexampleFilter` (`proof/counterexample_filter.hpp`), which the prover owns as `Prover::counterexampleFilter`.
> **Entry site:** invoked near the top of `Prover::analyzeExpressions` after reading `conjectures.txt`, gated on `!parameters.skip_ce_filter`. Seen at [`prover.cpp`](../../../GL_Quick_VS/GL_Quick/src/prover.cpp).

---

## What happens here

The counterexample (CE) filter is a pre-prover pruning stage. It takes the conjecturer's candidate list and tests each candidate against a pre-computed fact table over the incubator's named numerals (the natural-number carrier itself is not finite). If a candidate can be shown to *contradict* the facts, it is dropped before the expensive main-prover phase ever sees it.

Two observations explain why this is load-bearing:

1. **Small-numeral testing is cheap.** A fact table of size 5 (ground facts about the named numerals `0`..`4`; the natural-number carrier itself is not finite) has a few hundred rows. The fact join judges one conjecture against it by reading sorted rows, with nothing built per conjecture ([The fact join](#the-fact-join)).
2. **Prover runtime on garbage is expensive.** Without the CE filter, the main prover would attempt to prove tautologically-false conjectures and waste its full warm-up + main-iteration budget before giving up. The prover has no affordance for "try briefly then move on"; it grinds.

The pass runs on the processor; its measured cost is under [The fact join](#the-fact-join). The runtime comparison retained in `docs/GPU/batched_gpu_plan.md` measured the hash-engine route, which is removed ([D-852](../40_decisions.md#d-852)).

---

## The fact tables — `simple_facts/*.txt`

One file per model size per anchor. Filename pattern (case-insensitive on the `<actual_name>` part):

```
simple_facts_<actual_name>.txt
simple_facts_<actual_name>_<n>.txt
```

The C++ reader derives `<actual_name>` from the anchor — for `AnchorPeano`, that is `peano`; for `AnchorGauss`, `gauss`. The optional `_<n>` suffix distinguishes multiple tables. When multiple files match, they are read in ascending `n` order and applied as a sequence — each pass shrinks the surviving set.

The files are not tracked: every full run regenerates them from the incubator results (`run_modes._convert_incubator_facts` calls `incubator_to_simple_facts.py::convert_incubator_theorems` for each group's first main batch, which writes them into its own subfolder `files/runs/<run>/<batch>/simple_facts/`; every later batch receives them composed into its subfolder, `run_tree.compose_facts`). The converter reads every incubator result, so a fact of the Peano incubators (such as `!(inSequence[N,i0,s])`) also reaches the Gauss table. Sizes on run `rc_full_02` (2026-11-25): Peano 451 and 624 rows, Gauss 548, FTA 899 (see [One name per number](#one-name-per-number)).

### What the fact table contains

Sample prefix of `simple_facts_peano_5.txt`:

```text
(AnchorPeano[N,i0,s,+,*,i1])
!(=[i4,i5])
!(=[i0,i4])
!(=[i0,i5])
!(=[i0,i1])
!(=[i0,i2])
!(=[i0,i3])
!(=[i1,i4])
```

Decoded:

- **Anchor** at line 1, once, in the names of the numbers it names (`i0` = 0, `i1` = 1).
- **Inequalities.** Every pair of distinct numbers is asserted unequal; `(=[i2,i2])` stands once per number.
- **Operator rows.** `(in2[i0,i1,s])` is `s(0) = 1`, `(in3[i1,i1,i2,+])` is `1 + 1 = 2`; the negated rows (`!(in2[i4,i0,s])`, `!(in3[...])`) say what does not hold inside the model.
- **Other incubator facts**, such as `(in[i4,N])`, `!(inSequence[N,i0,s])` or Gauss's and FTA's `fold`, `preorder` and `strictOrder` rows.

`CeFactJoin::build` reads the fact lines directly as rows: every line is one atom (asserted), and the hash engine never sees them ([D-852](../40_decisions.md#d-852)). The tables carry no implication lines: the hand-written "0 is not a successor" rows gave way to the incubator fact `!(inSequence[N,i0,s])` ([D-623](../40_decisions.md#d-623)).

### One name per number

Every number of a table has one name, `i<k>` ([D-853](../40_decisions.md#d-853)): the incubator configs of run `main` set `fact_variable_kinds` to the one letter `i`, and `incubator_to_simple_facts.py::convert_incubator_theorems` then writes every fact once, the anchor's fact once and x = x once per number. The incubator never proves a positive equality (its conjecturer skips x = x), so a batch whose main configuration defines `=` (every current batch) gets x = x for every number of the table from the converter ([D-608](../40_decisions.md#d-608)). A one-name table takes no anchor letter (asserted).

**Why one name is enough.** The fact join lets two variables take one value and one row serve two premises ([The fact join](#the-fact-join)), so one name per number is enough for it.

**Sizes** (run `rc_full_02`, 2026-11-25): Peano 451 and 624 rows (2,339 and 3,350 with the name copies), Gauss 548 (7,545), FTA 899 (17,087). The table now grows with the facts alone.

**Name copies (the earlier way, still in the generator).** With several letters (`fact_variable_kinds` `i, j` or `i, j, k`) `_expand_with_copies` writes every fact in every letter combination of its value positions (operator rows with pairwise distinct names and at least one `i`, no letter other than `i` more than `max_j` = 2 times), keeps the operator rows that need more names than the letters give in their all-i form ([D-607](../40_decisions.md#d-607), [D-761](../40_decisions.md#d-761)) and, with `anchor_fact_letter`, gives the anchor's numbers one letter more ([D-710](../40_decisions.md#d-710)). No config of run `main` uses them; the fact join is built for the one-name table (a positive equality between two different names asserts in `CeFactJoin::build`).

### The fact join

The pass judges conjectures by the fact join alone, without the hash engine ([D-854](../40_decisions.md#d-854), [D-855](../40_decisions.md#d-855)). The join reads a chain of atoms: a conjecture whose premises after the anchor and whose conclusion are each one expression `(name[arguments])` or its negation, with no expression nested inside; every generated conjecture of run `main` is one.

**The rows.** `CeFactJoin::build` ([`inference/ce_fact_join.hpp`](../../../GL_Quick_VS/GL_Quick/src/inference/ce_fact_join.hpp)) reads the fact table's lines once per pass ([D-852](../40_decisions.md#d-852)). Every line is one atom, `(name[arguments])` or `!(name[arguments])` with no expression inside; a line that is not one asserts. Its predicate and then its arguments, left to right, are interned in the join's name table (`CeFactJoin::names`, a `ColdStringTable` on the join's arena), so a name's id is the order of its first appearance in the table. The table names every number once ([One name per number](#one-name-per-number)), so a positive equality between two different names asserts. The rows go into one contiguous byte-bump allocation on the join's own transient arena (`CeFactJoin::arena`, an `LbArena` bound to the main pool `staticMemory` on first use; the join's table `CeFactJoin::table`, a `JoinRowTable` of the shared join core, points at the allocation and counts the rows), each row a `JoinRow`: a predicate id, a sign, an arity and the argument name ids, with `source` 0; they are sorted in place by these in that order (`JoinRowTable::rowLess`), and repeats are dropped (`JoinRowTable::sameContent`). The table has no reflexive predicate (the fact table lists `x = x` as rows), no chain and no further sort order, so no read writes it and every worker reads it at the same time ([D-901](../40_decisions.md#d-901)). `CeFactJoin::reset` releases the name table and the arena after the pass; the next pass interns from id 1 again. No heap allocation. The rows that begin with given leading arguments are then one range, found by two binary searches (`JoinRowTable::rowsLike`).

**Reading a conjecture.** `ceReadJoinRule` reads the conjecture's text on the thread that judges it, with spans into the text and stack arrays, into a `CeJoinRule`: the premises after the anchor and the conclusion as atoms of the shared join core (`JoinAtom`). An argument that a `>[...]` after the anchor binds is a variable, numbered by first appearance; an argument that is one of the anchor's arguments is fixed to the fact tables' name of that slot (`N`, `i0`, `s`, `+`, `*`, `i1`, `i2`, `id`). Names are looked up in the join's name table without minting; a name no fact uses gets id 0, which no row carries. The reader returns false for anything else: an expression nested in a premise or in the conclusion (such as an AND or OR conclusion, or an existence premise or conclusion), or an argument that is neither. Such a conjecture is kept unjudged ([D-855](../40_decisions.md#d-855)): it survives the pass, it is marked held out, so the never-fired filter does not judge it, it is counted in the `[CE-PASS]` field `unread`, and the run log prints `CE filter: N conjectures with a nested expression are kept unjudged.` Run `main` has 22 such conjectures (FTA2 6, ENT1 8, ENT2 8), all supplied and all in batches without a fact table, so no pass meets them; in the batches that run the filter (Peano, Gauss, FTA1, HWD1) no conjecture is nested.

**Judging.** `CeFactJoin::judge` assigns values to the variables premise by premise with the shared join core's descent (`joinDescend`, the free join, [D-901](../40_decisions.md#d-901)). At every step it takes, of the premises not yet matched, the one with the fewest candidate rows (`JoinRowTable::candidates`: the rows of its predicate, sign and arity that begin with its known leading arguments; the first of them on a tie), goes through those rows, keeps a row that agrees with the fixed names and the values assigned so far (`joinBindAtom`), assigns the row's other arguments and goes one premise deeper; a premise without a candidate ends the branch. When every premise is matched the assignment is one firing (`CeJoinVisitor::complete`), and the conjecture is refuted when the conclusion with the opposite sign is a row (`joinAtomRow`, `JoinRowTable::holds`; a conclusion argument without a value is 0, which no row carries). Two variables may take one value and one row may serve two premises, so no copy of the conjecture is needed. The walk stops at the first counterexample. A conjecture nothing can refute (`refutable`: a variable of the conclusion appears in no premise, or no row has the conclusion's predicate with the opposite sign, its arity and its leading fixed names, read as the candidates of the opposite conclusion while no variable is bound) stops at its first firing, because the pass needs only whether it fired. `judge` reads the rows only and allocates nothing.

**In the pass.** `Prover::filterConjecturesWithCE` builds the rows from the fact table's lines and hands each round (the first round, then the deferred mirror partners; [The filtering loop](#the-filtering-loop)) to `Prover::runCeFactJoinRound`. In a round, conjectures are taken eight at a time (one chunk); for each the round reads it (`ceReadJoinRule`) and judges it (`CeFactJoin::judge`), writing only the conjecture's own outcome record (`CeJoinOutcome`: read, refuted, firings) and its `[CE-CLONE]` line (`formatCeCloneLineTo`, into the round's line buffer, from the row as the round will leave it). After the round the calling thread applies the outcomes in index order: it marks a refuted conjecture's row of the contradiction table, adds the conjecture's firings to its row and marks an unread conjecture held out; then it writes the round's lines in that order with one call. The mirror rounds, the mirror refutation and the never-fired filter work on the table the rounds leave. The pass does not use the hash engine. `ContradictionItem::firings` of a joined conjecture is the number of assignments visited: zero exactly when no assignment makes every premise a row.

**No heap on the join path.** The rows lie on the join's own arena (above). The round keeps its outcome records, its line buffer, the line lengths and a mark per conjecture in byte-bump allocations on the calling thread's gen-scratch slot and releases them before it returns, and its shared state on its stack; a pool worker keeps its own scratch blocks until the next executor task on its slot releases them; `judge` (with the core's `joinDescend` and the `CeJoinVisitor`), `refutable` and `ceReadJoinRule` use stack arrays and spans. The pass function itself holds the conjecture list, the contradiction table and its per-pass arrays (firings, held-out marks, the second round) in `std::vector`s: it is the still-heap caller (Rule 28).

**Rounds on the parked worker pool.** `runCeFactJoinRound` creates no thread. A round of at most one chunk (eight conjectures) is judged on the calling thread alone; any other round by the calling thread and up to `min(logicalCores - 1, chunks - 1)` workers of the process's fact-join pool `ceJoinWorkerPool` (`ParkedWorkerPool`). `ProverInitialization::initialize` starts the pool with `logicalCores - 1` parked workers once per batch (`startCeJoinWorkerPool`): a parked worker wakes within 0.13 ms, while a thread created during a library load (the GPU context warm-up, removed with the GPU route) began only when that load ended ([D-856](../40_decisions.md#d-856), [G-91](../50_gotchas.md#g-91)). The `[CE-PASS]` fields `inline_rounds` and `pool_rounds` count the rounds judged on the calling thread alone and the rounds judged with pool workers.

**Checked from outside.** `.scripts/ce_filter_oracle.py` joins each conjecture's premises over the fact rows in Python, with no part of the prover, and compares its verdicts and fired-or-not answers with the `[CE-CLONE]` lines of a run.

**Measured** (full GPU runs of run `main`, `st_full_01` → `fj_full_01`): the six passes together 7.87 → 0.04 s (Peano 2.59 → 0.008 and 1.02 → 0.005, Gauss 0.77 → 0.007, FTA1's equivalence round 2.43 → 0.004, FTA1 0.60 → 0.015, HWD1 0.47 → 0.005), of which the join's pools are 0.016 s. Every conjecture of the run is judged by the join. Every verdict and every fired-or-not answer equals `st_full_01`, and `.scripts/ce_filter_oracle.py` agrees with every pass. With the join alone and the rounds on the calling thread during the GPU context warm-up ([D-855](../40_decisions.md#d-855); run `sj_full_03`): the six passes together 0.05 s (Peano 0.008 and 0.005 s, Gauss 0.004 s, FTA1's equivalence round 0.003 s, FTA1 0.029 s, HWD1 0.004 s), FTA1's equivalence-round pass 0.003 s where the run before the rule (`sj_full_02`) took 1.454 s, and `inline_rounds` equal to the rounds of every pass (2, 2, 2, 1, 1, 1): the warm-up was at work during every pass, so the whole filter ran on one thread, FTA1's 3,625 conjectures in 0.020 s. Every verdict and every firing count equals `fj_full_01`, and the oracle agrees with every pass. With the parked worker pool ([D-856](../40_decisions.md#d-856); branch run `mc_run_02`): every round of more than one chunk on the pool during the warm-up, FTA1's join 0.0026 s and its pass 0.0061 s (`main_seconds`; 0.0100 s with the fact load), every verdict and firing count as in `sj_full_03`.

### Growth pattern

A table has one row per fact, so it grows with the incubator's facts: Peano has 451 rows for the numbers up to 5 and 624 up to 6. The fact join builds nothing per conjecture: a conjecture costs the assignments it visits.

The AnchorIncubator pipeline is how these tables get *built* — see [`10_pipeline/09_incubator.md`](09_incubator.md). The main pipeline only consumes them.

---

## The filtering loop

The entry point is in the prover's initialisation routine, gated on `!parameters.skip_ce_filter` (the flag is false by default; the incubator pipeline sets it to `true` because the incubator is the facts' *producer*, not consumer).

High-level flow:

```
readSimpleFacts()                         # returns vector<vector<string>>, one inner vector per file
for each fact_file in simple_facts_files:
    filteredConjectures = filterConjecturesWithCE(filteredConjectures, fact_file_contents)
saveFilteredConjectures(filteredConjectures)
```

The per-file filter is where the real work lives. Flow of `filterConjecturesWithCE` ([`filter.cpp`](../../../GL_Quick_VS/GL_Quick/src/filter.cpp)):

1. **Set up the contradiction table.**
 - Clear + reserve `contradictionTable` — one `ContradictionItem(conjecture, false)` per input conjecture. The calling thread of a round sets a conjecture's `successful` flag to `true` when the join refutes it.
2. **Build the rows** (`CeFactJoin::build`): the fact table's lines read as rows, their names interned in the join's name table, sorted and without repeats, in one allocation on the join's own arena ([The fact join](#the-fact-join)).
3. **The rounds.** `Prover::runCeFactJoinRound` judges the first round, then the second round of deferred mirror partners whose partner survived (**Mirror rounds** below). A round reads and judges its conjectures, on the calling thread or in a pool of workers, and the calling thread applies the outcomes in index order ([The fact join](#the-fact-join)). A conjecture the join does not read is held out: it survives the pass. After both rounds the pass adds the firings of every conjecture a round handled to `Prover::ceFiringsByConjecture` and every held-out conjecture to `Prover::ceHeldOutConjectures`, and the run log gets `CE filter: N conjectures,...` and, when some were not read, `CE filter: N conjectures with a nested expression are kept unjudged.`
4. **Tear-down.** `CeFactJoin::reset` releases the rows and the name table.
5. **Mirror refutation** (gated on `parameters.mirror_refutation`, default on — [D-229](../40_decisions.md#d-229)). The single-threaded flip pass `applyMirrorRefutations` ([`filter.cpp`](../../../GL_Quick_VS/GL_Quick/src/filter.cpp)) snapshots which slots the join refuted in this pass and, for each, flips the `contradictionTable` slots of its mirror partners to refuted as well. Pairing comes from `mirror_pairs.txt` (conjecturer-written, both columns byte-identical to `conjectures.txt` lines), loaded once per batch by `Prover::loadMirrorPartners` (from `runCeFilterOnly`, through `loadMirrorPairs`) from the counterexample filter's folder (see *Filter artifact routing*) into the symmetric `mirrorPartnerMap` member. Only CE-confirmed refutations seed — no cascading — so the flip set is a pure function of the CE verdicts plus the pairs file. One summary line per pass: `CE filter: mirror refutation flipped N conjectures.` Refutation-side only; no mirror ever re-enters as a proof step ([I-81](../30_invariants.md#i-81) / D-112). Across multiple fact files the passes compose: a flipped conjecture drops out of the next pass's input.
 **Mirror rounds** ([D-611](../40_decisions.md#d-611)). With mirror refutation on, the conjectures are judged in two rounds (`planMirrorRounds`): for a pair whose members are each other's only partner present in the pass, the higher index is deferred and judged in the second round only when the lower one survived the first; a refuted lower member decides it through the flip pass. Conjectures with several partners present, an absent partner or themselves as partner are judged in the first round, so the verdicts equal judging every conjecture. `[CE-PASS]` reports `deferred` and `skipped`.
6. **Collect survivors.** For each `i`, if `contradictionTable[i].successful == false` (no contradiction discovered, no mirror flip), the conjecture is kept.

### Never-fired survivors

The filter can only refute. A conjecture whose premises never hold together over the numbers of the fact files (vacuous there, such as one with the premise `¬(0 ≤ x)`) has no assignment that makes every premise a fact row, so no counterexample appears and the conjecture survives. The never-fired filter ([D-714](../40_decisions.md#d-714)) reads each conjecture's firing count, `ContradictionItem::firings`: the assignments the fact join visited that make every premise a row, zero exactly when there is none ([The fact join](#the-fact-join)). `filterConjecturesWithCE` adds each conjecture's count to `Prover::ceFiringsByConjecture` after its rounds (a mirror partner its partner's refutation decided was not judged and adds nothing), and the count is a field of the `[CE-CLONE]` line. After the last pass `runCeFilterOnly` drops every survivor whose firing count is zero in every pass and that `neverFiredJudgeable` admits, writing each dropped row as a `[CE-NEVER-FIRED] batch=<tag> <row>` line to the run diagnostics log and printing `CE filter: never-fired survivors dropped N, kept M.` (`dropNeverFiredSurvivors`). A conjecture a round held out, one the join does not read, is collected in `Prover::ceHeldOutConjectures` after the rounds and is never judged: its zero firings show nothing about its premises, so the filter keeps it (a held-out conjecture that fired asserts; [D-855](../40_decisions.md#d-855)).

`neverFiredJudgeable` admits a survivor only when the facts could have instantiated it. The facts name numbers only, so every variable other than the anchor's arguments must have a definition set the batch lists in `prover_parameters.never_fired_definition_sets` (run configurator: *Counterexample filter → Drop never-fired conjectures over*, one check box per value type; FTA1 ticks *Number*, `(1)`); a variable's set is that of its slot in an atom other than an equality, or the equality's for a variable only equalities mention. Its premises after the anchor and its conclusion must be atoms or negated atoms, and the conclusion not the anchor. A conjecture over a set of numbers is therefore never judged: the contrapositive spelling of the well-ordering lemma, `a ∈ ℕ, A ⊆ ℕ, b ∈ A, b ≤ a ⇒ A has a minimum`, is true and not vacuous but can never fire on number facts. An empty list judges nothing (every other batch).

Measured on the B7 trial of FTA discovery step 28 (13,827 FTA1 rows, four fact letters, investigation run `ftad_b7_ijkl_vac_02`): of 5,404 survivors the filter dropped 2,553 and kept 2,851: all 2,496 rows vacuous over ℕ (classified by brute force over 0..5), 16 false rows, and 41 true rows whose premises need numbers above the fact table, at no filter time. A larger incubator table answers the latter.

### Conjecture filter: redundant, self-cancelling and subsumed survivors

The counterexample filter refutes false conjectures; it keeps true ones that say nothing new. After the never-fired filter, a batch whose `prover_parameters.redundancy_filter_hash_bursts` is positive (run configurator: *Counterexample filter → Conjecture filter rounds*; run main: 3 in Gauss, FTA1 and FTA2) runs the conjecture filter ([D-757](../40_decisions.md#d-757), `filterRedundantConjectures` in `compressor.cpp`) on the survivors, before `filtered_conjectures.txt` is written. A conjecture `A, P1, …, Pn ⇒ H` whose premises after the anchor and whose conclusion are atoms gets n + 1 check blocks, built like compressor nodes ([`05_compressor.md`](05_compressor.md)): one per premise, holding the anchor, the anchor definition's atoms (`s(0) = 1`, `s(1) = 2`, …) and the other premises, with the missing premise as goal; and one holding every premise, with the head as goal. The rules are the earlier batches' proved and external theorems and the batch's anchor bridges. Unlike a compressor node, a check block holds the copied anchor (`ProofGridBuilder::handleCheckBlockAnchor`), so a rule binds a lemma variable to an anchor value. A premise check that derives its goal makes the conjecture redundant (`2 ≤ y, 1 ≤ y ⇒ …`: `1 ≤ y` follows from `2 ≤ y`). The full check's verdicts follow in this order: facts that contradict each other drop the conjecture; equality classes that join a conjecture variable with an anchor value (an anchor argument at a `(1)` slot, `anchorNumberValues`; FTA and Gauss: 0, 1, 2; Peano: 0, 1) force that variable, and a forced conjecture stays only when its head equates one of its variables with an anchor value, in either orientation and whichever variable the check found forced (`forcedAnchorValues`, `equatesVariableWithAnchorValue`, [D-765](../40_decisions.md#d-765)). Under `a + b = c, c ≤ b`, which forces a = 0, `… ⇒ a = 0` stays, and `… ⇒ b ∣ c`, `… ⇒ b = c`, `… ⇒ b ∣ a` and `… ⇒ ¬(1 = a)` go: each follows from the premises and the link `a = 0`. Without a forced variable, classes that join two of the conjecture's variables make it self-cancelling (`x + y = z, u + y = z ⇒ x ≤ u`: the cancellation law makes x and u equal). A kept forced conjecture is not judged for self-cancellation at all, so a class {a, c, 0}, or the classes {a, 0} and {b, c}, keep `… ⇒ a = 0`; a head equating two variables stays as D-757 judges it only when no variable is forced (`… ⇒ b = c` under {a, 0} goes as `forced a 0`). The test applies wherever the filter runs (Gauss, FTA1, FTA2 in run main). Every drop writes a `[CONJ-FILTER] batch=<tag> reason=<premise P | forced a c | equal a b | contradictory premises> <row>` line to the run diagnostics log, and the run log gets the line `Conjecture filter: dropped N (redundant premise R, forced F, self-cancelling S), kept M (forced equality E), seconds T.` The `--ce-only` path loads the same rules (`run_modes::loadTheoremRows`).

**The fewer-premise test** ([D-766](../40_decisions.md#d-766)). On the check blocks' survivors, pass 1 then drops every survivor R that another survivor S with fewer premises subsumes (`dropSubsumedConjectures`, `conjectureSubsumes`): S has R's anchor, and a one-to-one renaming of S's variables to variables of R maps S's conclusion onto R's conclusion and every premise of S onto a premise of R. The anchor's arguments map to themselves, premise order does not matter, and the two inputs of an `in3` atom (`a op b = c`) over a declared commutative operator (`commutative_operators`) may be exchanged: the batch's commutative law states exactly that, the conjecturer folds the two spellings into one row ([D-659](../40_decisions.md#d-659)), and `readAtomChainConjecture` records each such atom's twin. No other expression has a twin, also one with the same two-input shape (`ce::twoInputOperationSlot`): `residual[n,m,p,+]`, defined as p + m = n, does not let n and m trade places. Both survived the counterexample filter, so both are probably true, and R, the weakening of S by its extra premises, says nothing S does not (`a + b = c, 1 ≤ b, 1 ≤ c ⇒ a < c` beside `a + b = c, 1 ≤ b ⇒ a < c`); the risk is a false S, which takes R with it. The chains are judged in ascending premise count, and R cites the first S in list order that stays, so a chain S ⊂ R ⊂ T drops R and T, both citing S. A supplied conjecture, a row of the batch's `external_conjectures_file` (the commutative laws, FTA2's supplied lemmas), is never dropped, but it subsumes. The batch's `conjectures.txt` merges these rows with the generated rows, so `run_modes::loadSuppliedConjectures` reads the file again for `Prover::runCeFilterOnly`, which asserts, before any check block runs, that every supplied row is one of the batch's conjectures; `run_modes::ceOnlyRun` merges the supplied rows into its list, as a full run does (`--conjecture <Tag>` writes the generated rows only). Only chains of atoms take part (`readAtomChainConjecture`, which reads them for the check blocks too, `redundancyChecks`): an anchor bridge has no premise after its anchor and takes no part. Each drop writes `[CONJ-FILTER] batch=<tag> reason=subsumed <S> <row>` (S's text) to the run diagnostics log, and the run log gets `Conjecture filter: subsumed N, kept M, seconds T.` Pass 2 does not run the test: it depends on the texts alone, and pass 1 has judged every pair of the conjectures the prover gets (the head-switched mirrors the grid adds are not judged).

**Pass 2, at the compression seams** ([D-758](../40_decisions.md#d-758)). Many conjectures become redundant or self-cancelling only through lemmas the batch proves itself. With the same switch, every compression seam of the batch ([`05_compressor.md`](05_compressor.md)) runs the filter again (`Prover::runIntermittentConjectureFilter`): on the registered conjectures that are still open (`TheoremPublisher::conjectureOpen`: active goal block, no settlement waiting in the block's settled-goal inbox, the head's goal row at `main` present), with the whole pool the compressor received at that seam and the anchor bridges as rules. Every open conjecture with the premises of a dropped one is retired (`TheoremPublisher::retireUselessConjecture`): its head is marked on its goal block (`Memory::retiredGoalHeads`), so the block never proves it in the bursts before its drain ([D-767](../40_decisions.md#d-767)); its goal closes through the settled-goal inbox like a subsumed or companion's, its twins and induction blocks switch off, and it is never published (asserted). In a premise set some full check found forced, a conjecture whose head equates one of its variables with an anchor value goes only with a premise or contradictory verdict of the set (`premiseSetRetirements`, [D-765](../40_decisions.md#d-765)), and so does the negation `… ⇒ ¬(a = 0)` of such a head while `… ⇒ a = 0` is open: retiring the negation would put `a = 0` into the shared goal block's inbox, whose drain closes the kept `… ⇒ a = 0` as disproved, and would switch off the twins both heads share. A negation without that open sibling goes with the set's first verdict. Pass 1 still drops such a negation as forced: no goal block exists yet. Each retirement writes `[CONJ-FILTER] batch=<tag> pass=2 seam=<k> reason=<r> <row>` to the run diagnostics log; each seam writes `[CONJ-FILTER] pass=2 seam=<k> open=<n> dropped=<d> retired=<r> seconds=<s>` to the run log.

**In the equivalence round** ([D-763](../40_decisions.md#d-763)). A batch whose conjecturer parameter `equivalence_round` is on (run main: FTA1) runs this filter twice: first in its equivalence round, on the round's own list (`equivalence_round_conjectures.txt`: the lemma rows of its literal classes and, with cross-anchor bridges on, the earlier batches' bridges; never the supplied rows), then in its main run on the merged list. Every row of the round's list is protected (below); a lemma whose premise forces a variable to an anchor value while its head does not equate them (`0 = x ⇒ 0 ∣ x`) still leaves as `forced`, its class merges nothing, and the lemma returns to the batch's main run as a bridge, whose forced test drops it again. The round has no pass 2: it skips compression, so it has no seams. The round saves its proved rows to `theorems.txt` (a proved row and its head switch as one or theorem), so the main run's pass 1 and prover hold them among the earlier theorems.

### Protected conjectures (bridges)

A protected conjecture ([D-770](../40_decisions.md#d-770), [I-391](../30_invariants.md#i-391); `Prover::setProtectedConjectures`) is a goal the batch keeps until its proof: in an equivalence round every row of its list, in the main run of a batch with the round every bridge of `equivalence_bridges.txt` (`run_modes::loadEquivalenceBridges`; `--ce-only`, which runs no round, protects nothing). Each must be one of the batch's conjectures (asserted). Pass 1 drops it only by a counterexample (a refuted protected row is false: `[CONJ-BRIDGE] batch=<tag> refuted <row>`) or by the forced test of the check blocks ([D-765](../40_decisions.md#d-765): `[CONJ-BRIDGE] batch=<tag> forced <a> <c> <row>`; `filterRedundantConjectures` takes the protected rows as its forced-test-only set): a forced lemma only restates an anchor value and, proved, is a rule that fires on every object equal to it (the first implementation proved `0 = x ⇒ 0 ∣ x` in FTA1's round, and ENT1's prover then passed the run's cap). The never-fired rule never sees a protected row (`Prover::unprotectedRows`, `Prover::rejoinProtectedRows`; `Prover::refutedProtectedRows` names the refuted ones); the check blocks' other verdicts and the fewer-premise test keep it like a supplied row (it still subsumes others). `Prover::recordSurvivorSpellings` records its registered spelling before the grid build; pass 2 leaves it out of the conjectures it judges (its run-log line `[CONJ-FILTER] pass=2 seam=<k> open=<n> judged=<j>...` counts the open conjectures and the judged ones). Neither pass 2 nor the equivalence merge retires a conjecture while an open conjecture on its premise chain with the negated head is not retired with it, a protected one included (`keepNegatedSiblingsOpen`): the retirement would put that head into the shared settled-goal inbox and close it as disproved ([D-279](../40_decisions.md#d-279)). After its proof a bridge that is also a conjecture of the batch is an ordinary theorem, which compression may remove. A lemma the merge added only as a bridge (`equivalence_added_bridges.txt`, `Prover::setBridgeOnlyConjectures`) is proved without broadcast, and so is its head-switched mirror: a single-chapter proof, a direct proof at the grid build included (`TheoremPublisher::publishDirectProof`), registers in the proved-not-broadcast tier whatever its level verdict ([I-198](../30_invariants.md#i-198)), logged `Proved, not broadcast (bridge only): <row>`, and the pre-split merge never takes it as a guard variant; an induction proof closes its goal and is recorded without a registration, logged `Proved by induction, not broadcast (bridge only): <row>`. Neither circulates, feeds the or construction or reaches `theorems.txt`; both count as proved for the merge (`Prover::publishedProvedRows`), and after the batch's vacuity certificate `run_modes::fullRun` appends them to `compressed_out_theorems.txt` for a later batch's lookup of earlier lemmas (logged `Proved rows of the lemmas added only as bridges and of their mirrors, not broadcast: N`).

**The merge after a proof event.** In the main run of a batch with the round, the prover asks after every burst whether the session's proofs complete a merge rule (`Prover::equivalenceMergeDue`, `run_modes::equivalenceMergeSteps`, `conj::Conjecturer::mergeRuleMembers`): a bridge-only induction proof completes one without a new published row, and a rule the grid build's direct proofs completed is new at the first check. A new rule stops the prove loop after that burst, and the equivalence merge runs (`Prover::runIntermittentEquivalenceMerge`, [`02_conjecturer.md`](02_conjecturer.md#equivalent-literals-candidates-round-and-merge)): it hands the step the open conjectures, neither protected nor supplied, and the session's proved rows (`Prover::publishedProvedRows`: no `proved not broadcast` row), retires the rows the step names but those the sibling guard keeps, settles the owed prune and logs `[CONJ-MERGE] batch=<tag> proof=<k> reason=<twin kept=<row> | lemma class=<class>> <row>` in the run diagnostics and `[CONJ-MERGE] proof=<k> open=<n> proved=<p> wanted=<w> retired=<r> seconds=<s>` in the run log; its time is part of the prover's (`Runtime equivalence merge (included in prover):...`, with the rule checks' time and count). The merge needs no compression; when a compression is due after the same burst, the merge runs first, then the compression and pass 2.

The pass runs no hash burst and makes no clone. The hash-engine route that did (one burst per conjecture with an obligatory request stump of length 0, rule copies, GPU groups of shared blocks, [D-612](../40_decisions.md#d-612), [D-613](../40_decisions.md#d-613)) is removed ([D-852](../40_decisions.md#d-852)).

### Runtime census

Every pass writes a permanent wall-time census to the run diagnostics log: one `[CE-CLONE]` line per conjecture a round handled, read or not (its index, its verdict and its firings), one `[CE-NEVER-FIRED]` line per survivor the never-fired filter drops and one `[CE-PASS]` line (stage walls, counts, and `joined`, `join_seconds`, `unread`, `inline_rounds` and `pool_rounds`: the conjectures the fact join judged, the wall of its rounds, the conjectures it did not read and kept unjudged, the rounds judged on the calling thread alone and the rounds judged with pool workers). The pass adds no `[KERNEL-SEAMS]` line, because it calls no kernel. Field reference: [`_meta/rt_measurement.md`](../_meta/rt_measurement.md#counterexample-filter-census-and-kernel-seams); decision [D-614](../40_decisions.md#d-614).

### Data flow diagram

```
fact table lines + conjectures / mirror pairs
                 |
                 v
   filterConjecturesWithCE (processor)
                 |-- CeFactJoin::build: the lines read as rows, names interned,
                 |        sorted, one allocation on the join's own arena
                 |
                 |-- runCeFactJoinRound: first round, then deferred mirror partners
                 |        calling thread (one chunk), or the calling thread and the parked
                 |        fact-join pool (started at the parameter load): read -> judge
                 |        -> one outcome record per conjecture (scratch)
                 |        calling thread: apply outcomes in index order
                 |        (not read -> held out, survives)
                 |
                 |-- CeFactJoin::reset
                 v
   contradictionTable -> applyMirrorRefutations -> filtered_conjectures.txt
```

---

## Parameters & knobs

| Parameter | Type | Default | Effect |
|---|---|---|---|
| `parameters.skip_ce_filter` | `bool` | `false` | Skip CE filtering entirely. Set to `true` for incubator batches via config. |
| `parameters.simple_facts_parameters` | `vector<int>` | config-driven | Not read by any native code. It acts one stage earlier: `python/incubator_to_simple_facts.py` (`convert_incubator_theorems`) reads the incubator batch's value and writes one fact file per entry n, with the facts whose largest number is at most n. The filter's numbers are therefore bounded by the incubator batch's value. |
| `prover_parameters.never_fired_definition_sets` | list of definition-set labels | `[]` | The never-fired filter: a survivor whose variables (anchor arguments aside) all have a listed definition set and whose firing count is zero is dropped (see [Never-fired survivors](#never-fired-survivors)). FTA1: `["(1)"]`. |
| `prover_parameters.redundancy_filter_hash_bursts` | `int` | `0` | The conjecture filter's hash bursts per check block, for pass 1 after the counterexample filter and pass 2 at every compression seam (see [Conjecture filter](#conjecture-filter-redundant-self-cancelling-and-subsumed-survivors)); `0` turns both off, and with pass 1 its fewer-premise test. Positive only in a main batch with earlier theorems (asserted). Run main: 3 in Gauss, FTA1, FTA2. |
| `parameters.mirror_refutation` | `bool` | `true` | Mirror-refutation heuristic ([D-229](../40_decisions.md#d-229)): after each pass's rounds, `applyMirrorRefutations` flips the `contradictionTable` slots of every CE-refuted conjecture's mirror partners (pairing from `mirror_pairs.txt`, loaded once by `loadMirrorPartners` from `runCeFilterOnly` via `loadMirrorPairs`). `false` disables the pass entirely — the pairs file is not even loaded. |
| `parameters.logicalCores` | `unsigned` | host logical cores | Bound on a join round's workers: a round with a pool takes `min(max(1, logicalCores), chunks)` workers (a chunk is eight conjectures); a round judged on the calling thread takes none. |

---

## Relationship to the incubator pipeline

The incubator pipeline (separate six-stage pipeline; see [`09_incubator.md`](09_incubator.md)) is the *producer* of the `simple_facts/*.txt` tables for a given anchor-plus-model-size tuple. It enumerates every in-model fact by autonomous proof, then writes the results as a table for future main-pipeline consumption.

In other words: the CE filter is *fast* because someone else (the incubator) did the *slow* work in advance and froze the result to disk. Memory file records the current state of the incubator campaign (71% of conjectures proved/disproved at time of writing).

---

## Weaknesses

### Known & tracked

- **Historically ~80% of Gauss runtime.** the project conventions records the original figure. The per-conjecture thread pool (see Decisions) roughly halved CE wall-clock (Gauss CE 51.8s → 30.1s, Peano 37.3s → 16.2s on a 32-core host). The fact join judges all six passes of run `main` in 0.04 s together (run `fj_full_01`, [D-854](../40_decisions.md#d-854)), so the filter is no runtime target.
- **A supplied conjecture with a nested expression is not judged.** The join reads only chains of atoms. A conjecture with an expression nested in a premise or in its conclusion (an AND or OR conclusion, an existence premise or conclusion) survives the pass unjudged and is held out of the never-fired filter, so a false one reaches the prover ([D-855](../40_decisions.md#d-855)). Run `main` has 22 such conjectures (FTA2 6, ENT1 8, ENT2 8), all supplied and all in batches without a fact table; a batch that runs the filter and is given one shows it in the `[CE-PASS]` field `unread` and in the run-log line `CE filter: N conjectures with a nested expression are kept unjudged.`
- **Incubator ⟷ main cross-contamination.** A Gauss incubator config change affected Peano CE behaviour — pipeline isolation is suspect. Memory file.
- **The fewer-premise test trusts the subsuming row.** A survivor S that the counterexample filter cannot refute but that is false still drops every survivor it subsumes ([D-766](../40_decisions.md#d-766)); the prover then proves neither. A larger fact table narrows the risk.

### Suspected fragility

- **Anchor-name-based filename inference.** `gl::simpleFactsFilesIn` (called by `readSimpleFacts`) derives `<actual_name>` from the anchor string by removing the `Anchor` prefix and lowercasing. The conjecturer's truth tables read the same selection but assert that it is not empty (`parseFactTable`), so a batch with `equivalence_round` on fails loud where the filter stays silent. A typo in the anchor name, or a non-`Anchor*` anchor identifier, silently falls back to a no-match (empty `hits`), yielding zero fact files read and zero filtering. The only symptom is "no filtering happened" — no warning printed.
- **`simple_facts_parameters` semantics.** The native code parses the field into the conjecturer's parameter struct and never reads it. The fact-file writer `python/incubator_to_simple_facts.py` (`convert_incubator_theorems`) does read it, from the incubator batch's config: one fact file per entry n, cut at the facts whose largest number is at most n. A false conjecture whose smallest counterexample needs a larger number survives the filter; over `·` such a survivor can keep an induction step block growing until the prover stops (`IncubatorFTA1` was raised from `[5]` to `[6]` for this reason, and to `[11]`, every fact of `AnchorIncubator11`, by [D-859](../40_decisions.md#d-859); `x · y = z, 2 ≤ y, y < x ⇒ 2 ∣ z` still survives, its smallest counterexample 5 · 3 = 15 lies past 11).
- **The generator still writes name copies** when `fact_variable_kinds` holds several letters; no config of run `main` uses them. The fact join reads a table's names as distinct values and asserts on a positive equality between two different names, so it is built and measured for the one-name table only.

### Not exercised by tests

- **`skip_ce_filter = true` path.** Used by incubator batches; not unit-tested per se. A regression in the non-CE-filtering codepath would surface only when running an incubator batch.
- **Multiple fact files applied sequentially.** The code reads all matching files and applies them in ascending `n` order, treating each as a shrinking pass. No regression test asserts the final survivor set is the same as if all facts had been loaded in one pass — it *should* be, but the ordering invariant is not verified.

---

## Open questions

- **OPEN-10 — RESOLVED.** `Prover::filterConjecturesWithCE` builds the join's rows once per pass from the fact table's lines (`CeFactJoin::build`); no conjecture receives a clone, and nothing is loaded per worker.
- **OPEN-11 — RESOLVED.** No per-conjecture timeout exists, and the pass reads no burst count. A conjecture costs the assignments its join visits, which the fact rows bound: the walk stops at the first counterexample, at the first firing of a conjecture nothing can refute, or at the end of its assignments, with no cap ([D-855](../40_decisions.md#d-855)).
- **Judging a nested conjecture.** A supplied conjecture with an expression nested in a premise or in its conclusion passes the filter unjudged ([D-855](../40_decisions.md#d-855)). Whether such a conjecture should be judged, and by what (a reader of nested expressions in the join, or the hash engine that replaces the current one), is open; no batch of run `main` that runs the filter has one.

---

## See also

- [`10_pipeline/02_conjecturer.md`](02_conjecturer.md) — producer of `conjectures.txt`.
- [`10_pipeline/04_prover.md`](04_prover.md) — consumer of `filtered_conjectures.txt`.
- [`10_pipeline/09_incubator.md`](09_incubator.md) — producer of the `simple_facts/*` tables.
- — j-copy requirement history.
- — isolation weakness.
- — standard debugging approach for CE filter issues.

## Filter artifact routing

`filter.cpp` / `CounterexampleFilter::saveFilteredConjectures` writes
`filtered_conjectures.txt` to the analyzer's `filteredConjecturesDirectory`, and
`prover.cpp` / `Prover::loadMirrorPartners` reads `mirror_pairs.txt` from it.
`run_modes.cpp` / `fullRun` and `ceOnlyRun` set it to the batch's theorems
folder (`THEOREMS_FOLDER`: the folder the batch config's `theorems_folder`
names below the run's output root, `theorems` by default, where the batch's
conjecturer writes `mirror_pairs.txt`;
[D-722](../40_decisions.md#d-722)).
The prover's own default, the `theorems/` folder of the output root
(`gl::outputFolder`), serves the unit tests. Every batch, in the full run and
in the shortcut alike, runs with its own fresh subfolder as the output root
(`run_modes._run_unit`), where its own preparation writes its
`mirror_pairs.txt`, so its survivors lie beside its actual input, and no batch
reads another batch's `mirror_pairs.txt`. The in-memory filtered list and all proof
decisions are unchanged.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
