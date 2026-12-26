<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Pipeline · Stage 4 — Compressor `[DRAFT]`

> **Input:** the batch's proved-theorem set (in-memory after stage 3).
> **Output:** a minimal subset of proved theorems that preserves derivability of every individual theorem; persisted as the pruned `theorems.txt` of the batch's theorems folder below its output root (`files/runs/<run>/<batch>/theorems/` by default) and (when externals are being rebuilt) the pruned `compressed_external_theorems.txt` there.
> **Owner:** `compressor.cpp` / `compressor.hpp`.
> **Entry:** `Compressor::run` at [`compressor.cpp`](../../../GL_Quick_VS/GL_Quick/src/compressor.cpp).

---

## What this stage does

After the prover finishes its phase, it typically has many *redundant* theorems — theorems whose statement is derivable from other theorems in the set via the already-proved implications. The compressor identifies such redundancies and removes them, producing a minimal-as-possible essential subset.

The compressor is **not** a proof-graph optimiser (it does not simplify the per-theorem proof). It is a *theorem-set* optimiser — a pruner over the full list.

Two phases:

1. **Phase 1** — Build per-theorem proof graphs. For each theorem, spin up an independent LB with every *other* theorem as a hash-memory rule, *target theorem's premises* as fuel, *target theorem's head* as proof goal. Run hash bursts. Extract a lightweight dependency graph (`CompressorNode`).
2. **Phase 2** — Greedy elimination. Count per-theorem usage. Sort ascending by usage, then theorem text. Give every theorem that files an input-slot admission demand one demand graph per demand, derivable through each other theorem whose demand covers it ([D-716](../40_decisions.md#d-716)). For each candidate, tentatively add to the dead set; check that the head graph and the demand graphs of every removed theorem (the candidate's included) remain derivable from their premises and the surviving theorems. If yes, keep dead. If not, mark essential.

End result: the non-dead theorems are the compressed set.

---

## Phase 1 — per-theorem proof graphs

### Setup

Entry at [`compressor.cpp`](../../../GL_Quick_VS/GL_Quick/src/compressor.cpp). Flags flipped:

```
analyzer.parameters.compressor_mode    = true
analyzer.parameters.ban_disintegration = true
```

Pass B disintegration is disabled — the compressor needs only the hash-rule path to measure derivability. This is one of the two correct uses of `ban_disintegration`; contrast with [I-7](../30_invariants.md#i-7) for the incubator case.

**No disintegration, no integration ([D-662](../40_decisions.md#d-662)).** A node derives its head only by firing the remaining theorems on the facts its premises give, in every compressing batch alike. The target theorem's premises are seeded at status 1 and no witness of any kind is minted: `ban_disintegration` keeps forced disintegration off, and in `compressor_mode` `DisintegrationProcessor::disintegrateExpr2` skips its admission pass, so no algebra (`it_`) or integration (`int_`) witness exists. The goal's necessity check and the transfer of unary integration demands stay off (`IntegrationProcessor::checkNecessityForEquality` and `UnaryIntegrationProcessor::transferUnaryIntegrationDemands` return under `ban_disintegration`), no goal demand is served, and Phase 2 counts nothing built from an integration goal marker (below). The reason: a later batch holds a removed theorem's premises as derived facts and needs its head as a fact, and GL opens a derived fact or builds a defined statement only when something requests it; a derivation that needs a disintegration or an integration exists only where the head is a goal. Measured: with nodes that opened premises and demanded instances with forced witnesses, ran the goal's necessity check, counted the goal's integration and derived a reformulated statement from its source, in every batch, FTA proved 210 of its 224 theorems (run `ftadc_unp_full_01`); every lost proof cited a Peano or Gauss lemma removed through a derivation that exists only where the lemma's head is a goal, and without the integration seeds and the reformulation derivations FTA proved all 224 (run `ftadc_unp_fwd_full_01`).

**Direct proofs only ([D-695](../40_decisions.md#d-695)).** A node proves its head directly: no proof by contradiction, no induction, no integration. `IntegrationProcessor::prepareIntegration` returns at its entry in `compressor_mode`, so the node's goal opens no reductio (`contradiction_` scope), implication subproof, OR case split or admission key; `ImplicationSubproofs::prepareNegatedCompoundContradiction` asserts that it is never reached in compressor mode, and a node has no recursion block, so no induction. The reason is D-662's: a later batch holds the removed theorem's premises as facts, never its head as a goal. Measured on FTA discovery step A22 (`a < b ⇒ ¬(b < a)`, written by FTA1's totality addon): FTA1's last compression removed it because its node assumed `b < a` in a reductio scope and reached `b = a` through Peano's antisymmetry; FTA2's goal block of supplied F5 row 53 holds the same facts but no goal `¬(b < a)`, never derived it, and lost F5 row 53, F3 row 100 and I4 (runs `ftad_a22_asym_01`, `ftad_a22_dump_01`, traps `ftad_a22_comptrap_01`).

**No anchor handling ([D-718](../40_decisions.md#d-718)).** A node holds its theorem's premises and goal and no copy of its anchor: no rule in it binds a variable to the value of an anchor slot (0 or 1 on the Peano anchor). A later batch holds this batch's anchor as an external anchor and never copies it (`axed_anchor_exception` off), so a step that needs the copy exists only in the node, and a theorem removed through it is lost to the later batch. The copy the main prover's `prehandleAnchor` gives a goal block is unchanged. Superseded: [D-665](../40_decisions.md#d-665) gave each node the copy of its theorem's goal block. The node creation and seeding are shared functions (`createIndependentNode`, `seedIndependentNode`) that the conjecture filter's check blocks use too ([D-757](../40_decisions.md#d-757), [`03_ce_filter.md`](03_ce_filter.md#conjecture-filter-redundant-self-cancelling-and-subsumed-survivors)); a check block reads the whole rule pool (`TheoremStore::bindWholePoolReader`) and does get the copied anchor (`ProofGridBuilder::handleCheckBlockAnchor`), because dropping a conjecture is no step a later batch must redo.

### Reentrant lifecycle

Compression owns a separate proof scope. `Prover::prove` leaves the batch's
`proofBurstNumber` unchanged in compressor mode, preserving the age of induction
usefulness tests when ordinary proving resumes. `Prover::setCompressionMode`
saves and restores the batch's `ban_disintegration` value as well as its history
policy. `Prover::destroyCompressionBlock` removes a completed node from
`pendingDischarge` after the steward joins and before its address can be reused.
The remaining batch blocks keep their pending work. These lifecycle guarantees
also apply to batch-end compression. In shared-store mode, threshold-triggered
compression is connected and completes at the same quiescent boundaries.

### Per-theorem LB creation

For each of `N` proved theorems, create an independent `Memory` (named `CompressorNode_<i>`):

```cpp
Memory* lb = analyzer.createCompressionBlock();
lb->level    = 0;
lb->isActive = true;
lb->setExprKey("CompressorNode_" + std::to_string(i));
```

`Compressor::runPhase1` parses every target's premise chain and head. In shared mode it builds one separate immutable source for the complete pool through `TheoremStore::installCompressionPool`. Each node registers the OTHER theorem inputs in their existing order with `RuleIndexOp::Arrival`: it keeps its own identifiers and history but writes no private theorem indexes. `bindCompressionReader` records the target's own text locally and opens an empty arrival window over the complete cumulative source. Every premise pattern, chain and head/marker record applies the original-owner exclusion. Copies also supplied by another original remain usable: the exclusion reads the rule owners of the source's join records in the pool of all rules (`StoreSide::allowsCopy` through `exclusiveTheoremOriginal(const JoinRuleStore& source, StoreRuleId copy)`), so a copy another input also owns stays visible. The private setup remains a unit-test-only comparison path; production uses the shared setup.


The complete source rule-loading loop shares one existing rule-index staging window.
It closes before seeding, so every installed rule is visible to the next stage.
Premise and goal deposits share a second window, which closes before proving.
Nested installs retain the outer window; removers retain their existing
flush-before-read behavior. This changes flush frequency, preserving the
sequential records, key identities, and insertion order. Both closes assert
that they own the single outer window. The direct setup test
(`rule_index_staging.compressor_setup_windows_match_per_install_flushes`)
compares the join records of every pool, the premise patterns of the three
pools that keep them, the overall memory's `originals` and the decoded origin
rows against the per-install-flush path, before and after seeding.

```cpp
// One source index for the whole compression pool.
sharedTheorems->installCompressionPool(all_theorems, analyzer.hashRules());
// Per node: register OTHER inputs, preserving its own history and identifiers.
inputPolicy.kind = RuleIndexOp::Kind::Arrival;
analyzer.hashRules().addToHashMemory(..., inputPolicy);
sharedTheorems->bindCompressionReader(*lb, StrSpan(all_theorems[i]));
```

**Setup on every worker slot ([D-664](../40_decisions.md#d-664)).** `Compressor::runPhase1` first creates every block on its own thread, in node order, with the batch-wide records: block creation, the definition sets, the typed-equality entities, and the `CompressorNode`'s theorem, head and premises. Each node's setup — its rule installs, the rule statement rows, the premise and goal seeds and the seed witness mark — writes only that block, so it is one `BlockTask` bound to the block, run on every worker slot by `runBlockTasksInOrder` with `releaseSlotScratch` after each task, the grid build's seeding sweep ([D-650](../40_decisions.md#d-650)). Every block receives its writes in their sequential order through per-block interners and per-slot scratch and staging; a node is a root, so no write climbs to another block. Measured on the FTA shortcut: setup 6.26 s on one thread → 0.43 s wall, every extracted graph identical.

Split the target theorem into premises + head:

```cpp
const std::string& targetHead = theoremHeads[i];
CompressorNode pNode;
pNode.originalTheorem = theorem;
// pNode.head = targetHead; pNode.premises = targetChain
```

Run hash bursts. When the hash engine derives new expressions, their provenance is recorded in `exprOriginMap`. After the burst stabilises, walk `exprOriginMap` to build `pNode.graph` — an adjacency map from each derived expression to its dependency lists. The walk runs in chunks of twice the worker count: a chunk's blocks are reloaded (a no-op when resident) and destroyed on the calling thread, while their origin maps are decoded and assembled on every worker slot — a graph reads only its own block and writes only its own `CompressorNode`. In a compressor burst a node whose last burst changed nothing is skipped like any quiescent block ([D-194](../40_decisions.md#d-194)): it is a root without mail, so its own `hasWork` alone decides.

### The `CompressorNode` data structure

```text
CompressorNode {
    originalTheorem: string          // the full implication
    head:            ExpressionWithValidity
    premises:        set<ExpressionWithValidity>
    graph:           map<ExpressionWithValidity, vector<vector<ExpressionWithValidity>>>
                                     // expression and scope → alternative dependency lists
}
```

The `graph`'s value type is a *list of alternative dep-sets* because the hash engine may have found multiple derivation paths for the same expression. Each inner list is one way to derive the expression; at `isDerivable` time, *any* of them suffices.

---

## Phase 2 — Greedy elimination

Entry at [`compressor.cpp`](../../../GL_Quick_VS/GL_Quick/src/compressor.cpp).

Steps:

1. **Count per-theorem usage** across all `CompressorNode.graph` dependency entries whose expression text matches a theorem. Repeated entries each count, independently of their scope.
2. **Sort candidates** ascending by usage, then lexicographically by theorem text. Least-used first — these are the cheapest to attempt removing (least likely to break anything).
3. **Demand graphs** ([D-716](../40_decisions.md#d-716), replacing [D-689](../40_decisions.md#d-689)'s keep-every-source rule). A theorem installed as a received rule files an input-slot admission demand for each (premise, input slot) pair that qualifies the input-slot route (D-288) or the theorem-relation route (D-370) (`AdmissionPolicy::theoremInputSlotDemandSlots`); the demand is the marked premise with `marker` at the slot, its commutative twin (D-681), filed whenever the other premises (`subkey`, anchor included) match live facts, and no consequence of the head (`theoremDemands`). Each demand gets a graph: its premises are the subkey, its head the demand, and every other theorem whose demand covers it is one alternative through that theorem alone. A demand covers another (`demandCovers`) when an injective renaming maps its marked key onto the other's key or twin and its subkey into the other's subkey: wherever the covered demand fires, the coverer fires and files the same keys, so in a later batch's proof the coverer replaces the covered theorem's demand by plain firing. A demand no other theorem covers keeps its theorem. The log prints `Demand sources: N (demands: D, filed by no other theorem: U)` before the passes and `Demand sources kept: K` after them.
4. **Greedy loop.** For each candidate `t`:
 - Tentatively add `t` to the `dead` set.
 - Test whether the head graph and the demand graphs of every theorem in `dead` (`t`'s included) are derivable from their premises and the surviving theorem seeds: a node holds no rule of its own theorem, a surviving theorem's node derives its head through that theorem, and a surviving theorem files its own demands. If every tested graph remains derivable, keep `t` dead. Otherwise, mark `t` essential and remove it from `dead`.
5. **Result.** The non-dead set is the output — the minimal-essential set under this greedy heuristic.

### Settlers: a satisfied or, contradictory premises

Every compression ([D-711](../40_decisions.md#d-711), [D-717](../40_decisions.md#d-717)). A theorem's head graph has further targets beside its head (`nodeSettlers`, `CompressorNode::settlers`, all at `main`): the disjuncts of an or head (`orHeadLeaves`) and the negation of every premise. `CompressorReachability::reachedTarget` returns the first target the least fixed point reaches (0 the head, then the settlers), and `isDerivable` holds when it reaches any. A reached disjunct means the or is satisfied wherever its premises hold: the survivors give that disjunct by firing, and such an or opens no case split, is not parked and excludes nothing new ([D-438](../40_decisions.md#d-438)). A reached negation of a premise means the premises never hold together where the survivors fire. No node is added. The settlers, the exclusion-step nodes and the covers below are used only in a batch whose config sets `prover_parameters.compress_or_theorems` (the main run: FTA1; Phase 1 prints `Or theorem compression: on` or `off`). The log prints `Or theorems: N in the pool, K kept (removed through the head: h, a disjunct: d, contradictory premises: c, every exclusion step with its case split covered: s). Kept only for a missing cover: m. Other theorems removed through contradictory premises: v`.

### Exclusion-step nodes of an or theorem

Every compression ([D-712](../40_decisions.md#d-712), [D-717](../40_decisions.md#d-717)). An or theorem `P ⇒ d1 ∨ … ∨ dk` stands for its k exclusion steps `P, ¬dj (all j ≠ i) ⇒ di` (`orExclusionSteps`). Phase 1 builds one more node per step (premises `P` and the negated other disjuncts, goal `di`, the or theorem's own rule held out) and keeps its graph in `exclusion_graphs`; the log prints `Exclusion-step nodes: M`. In Phase 2 a theorem's requirement is: every demand graph, and the head graph or, for an or theorem, every exclusion-step graph. The or goes when the surviving theorems give each step by firing and its case split is covered (next section). `OrTheoremBuilder::constructOrTheoremsFromPairs` does not rebuild an or theorem the compressor removed, so a surviving parent stays in the list.

### Covers: a removed or theorem keeps its case split

Every compression ([D-713](../40_decisions.md#d-713), [D-717](../40_decisions.md#d-717)). Removing an or theorem `P ⇒ d ∨ e` through its exclusion steps would lose its case split, which a block opens on a demand for `d` or `e`. `Compressor::runPhase2` therefore asks for a cover of every disjunct in the demand key language (`AdmissionPolicy::ordis2KeyEligible`): `orCoverNodes` copies the step node that seeds `¬d` once per or fact that holds `d`, and keeps in each copy only those uses of the seeded `¬d` that are exclusions on that or fact. A copy that still reaches the step's target shows a surviving or fact `S` with the disjunct `d` whose other disjunct leads to `e` (or to `d`, or to a contradiction) by firing; a demand for `d` then opens `S` in place of the removed or. The requirement of an or theorem's step route is: every step graph derivable, and for every step that needs a cover, one cover graph derivable. An or theorem with three or more disjuncts is not removed through its steps. Log lines: `Cover nodes: C (steps that need a cover: r of s)`, and in the or line `every exclusion step with its case split covered: s` and `Kept only for a missing cover: m`.

### Removed theorems still need a derivation

`Compressor::runPhase2` checks every removed theorem's graph. Removing a theorem removes its unconditional theorem seed; it does not remove the obligation to derive its head from the remaining seeds and its own premises. Thus two mutually dependent theorems cannot both disappear merely because both were tentatively marked dead. The check is a least fixed point, so an unseeded cycle proves neither endpoint.

---

## `CompressorReachability` — the derivability oracle

Signature:

```cpp
CompressorReachability(const CompressorNode& node,
                       const std::vector<std::string>& theorems);
static CompressorReachability fromTheoremIndex(
    const CompressorNode& node,
    const std::unordered_map<std::string, std::size_t>& theoremIndex);
bool isDerivable(const std::set<std::string>& deadTheorems) const;
const std::vector<std::pair<std::string, std::size_t>>& theoremSeeds() const;
```

`Compressor::runPhase2` pre-splits each `TheoremDemand` once, buckets candidates by `markedKey.head` for `demandCovers` matching, and constructs one immutable index per extracted graph (in parallel using a prebuilt `theoremIndex` map to preserve exact theorem-index seed ordering while scanning only occurring `main` nodes) before testing candidates. Each complete expression and scope pair gets a local integer index; each alternative derivation gets a head index, a dependency count, and one reverse link per dependency occurrence. Repeated dependencies retain repeated links and counter units. Premises and empty alternatives become unconditional seeds. An integration goal marker `<goal>_integration_goal` has no recorded derivation and is no seed ([D-662](../40_decisions.md#d-662)): the chain it starts (`expansion for integration`, `reformulation for integration`, `expansion`) builds the goal's introduction rule from its definition, which exists only where the statement is a goal, so a head reached only through it is not derivable. A reformulated statement's node likewise holds no derivation from its source theorem: the publisher's reformulation step (`TheoremPublisher::reformulateTheorem`) is no step a later batch repeats on a fact. Only main-scope theorem seeds that occur in the graph are retained.

Each query creates independent Boolean reachability state, remaining dependency counts, and a queue. It seeds premises, unconditional derivations, and surviving theorem expressions. A newly reachable expression enters the queue once and decrements only its consumers' counters. A zero counter reaches that alternative's head. The query succeeds as soon as the target is reached, or returns false when the queue is exhausted.

**Which graphs a candidate test reads ([D-664](../40_decisions.md#d-664)).** A graph's answer depends on the dead set only through the theorem seeds it retains (`theoremSeeds`), and every graph the tests read is derivable under the current dead set: the read set starts empty and grows only by accepted removals. A candidate is therefore tested only against the removed theorems' graphs that retain it, plus its own graph. The kept set is unchanged; `runPhase2` prints `Compressor Phase 2 breakdown seconds: ordering= indexing= elimination=`.

This computes the same least fixed point as repeatedly scanning the string graph. An unseeded cycle cannot make its first member reachable. Removed theorems may still be derived through graph edges; removal affects their initial theorem seed only. Scope identities are unchanged. The query emits no proof rows and cannot change candidate ordering or provenance.

Defined at [`compressor.cpp`](../../../GL_Quick_VS/GL_Quick/src/compressor.cpp).

Measured on matched full native runs of the former CUDA route on 2026-09-06, the indexed oracle
and shared parser results reduced Peano compression from 20.0558 to 4.3120
seconds and Gauss from 4.4198 to 1.3710 seconds. All 3,490 captured output
files remained byte-identical; the full verifier and Lean kernel checks passed.
Exact commands, phase timings, and comparison evidence are in
[`rt_parts_plan.md`](../rt_parts_plan.md). `Compressor::run` prints separate
Phase 1 and Phase 2 durations for future attribution.

The Phase 1 report also separates parsing, logic-block creation, the node
setup (its wall, then rule installation, rule-statement registration and
premise/goal seeding as worker-seconds summed over the nodes), the complete
`prove` call, the graph extraction (its wall, then origin decoding and graph
assembly as worker-seconds) and logic-block destruction. No timer enters the
statified inference functions. The complete `prove` duration includes work
outside its individual logged hash-burst iterations, so the two measurements
must not be treated as interchangeable.

The full attribution run on 2026-09-06 measured 5.39595 seconds in Phase 1:
3.003492 seconds installing rules, 1.159563 seconds seeding premises and goals,
1.053759 seconds in the complete prover call, and 0.179136 seconds across all
other stages. Graph decoding, assembly, and snapshot release together took
only 0.1143974 seconds. Setup therefore accounts for the largest remaining
cost on this workload; the detailed per-batch evidence is in
[`rt_parts_plan.md`](../rt_parts_plan.md).

---

## When the compressor runs — and when it doesn't

**History.** The compressor reads the history of its own blocks in every mode: `Prover::setCompressionMode` turns `trackHistory` (and the process switch `gl::history_mode`) on at its entry and restores the batch's value at its exit, so a batch proving without history is compressed exactly as one with history ([D-656](../40_decisions.md#d-656)).

In shared-store mode, an enabled batch compresses at its configured thresholds and after the prover; the comparison mode compresses only after the prover.

**The compression seam also runs pass 2 of the conjecture filter on its own doubling schedule.** Theorem compression advances additively (`CompressionThreshold::recordAdditive`, next threshold `kept + max(compression_min_threshold, received / 2)`), while pass 2 of the conjecture filter stays on the doubling `CompressionThreshold::record` schedule (`filterSchedule` in `Prover::analyzeExpressions`), counting theorems removed by earlier compressions since the last filter seam (`compressedOutSinceFilter`) so frequent theorem compression keeps redundant rules out of the store without adding extra pass-2 sweeps or delaying pass-2 seams ([D-1185](../40_decisions.md#d-1185)). At each threshold compression `Prover::analyzeExpressions` (`proveStage`) retires the compressed-out inputs (`TheoremStore::retireInputs`), resets the store chain marks and then, in a batch whose `redundancy_filter_hash_bursts` is positive and whose `filterSchedule` is due, runs `Prover::runIntermittentConjectureFilter` with the pool the compressor received as rules: open conjectures whose premises the check blocks find redundant, forced to an anchor value (except the heads that equate a variable with an anchor value and the negations of those that stay open, [D-765](../40_decisions.md#d-765)) or self-cancelling are retired ([D-758](../40_decisions.md#d-758), [`03_ce_filter.md`](03_ce_filter.md#conjecture-filter-redundant-self-cancelling-and-subsumed-survivors)). The seam's wall time, filter included, is the batch's `Runtime intermittent compression`; the filter's own share is the `Runtime intermittent conjecture filter` line. The flag `skipCompression` is set by `run_modes::fullRun` based on the config:

```cpp
if (pp.contains("ban_disintegration") && pp["ban_disintegration"].get<bool>()) {
    skipCompression = true;
}
if (pp.contains("incubator_mode") && pp["incubator_mode"].get<bool>()) {
    skipCompression = true;
}
if (pp.contains("skip_compression") && pp["skip_compression"].get<bool>()) {
    skipCompression = true;
}
```

So the compressor is skipped whenever `ban_disintegration`, `incubator_mode` or `skip_compression` is active. The incubator has its own post-processing (see [`10_pipeline/09_incubator.md`](09_incubator.md)). `skip_compression` was set by `ConfigFTA.json` from [D-248](../40_decisions.md#d-248) on; since [D-662](../40_decisions.md#d-662) compression is enabled for FTA discovery. In the standard root FTA1 compresses like Peano and Gauss, while FTA2 sets `skip_compression=true`, disabling both intermittent and final compression.

**Output folder.** A compressing batch writes its pool into its configured theorems folder: `TheoremPublisher::saveProvedTheoremsFiltered` rewrites `theorems.txt` and `compiled_theorems.txt` there, and `Compressor::runPhase2` appends the removed theorems to its `compressed_out_theorems.txt` (`run_modes::fullRun` passes `THEOREMS_FOLDER` to both). In shortcut mode that folder is `files/runs/main/shortcut/theorems`, so a replayed FTA batch never touches the main pool `files/runs/main/theorems`. `run_modes.shortcut_run` starts the replay with an empty `compressed_out_theorems.txt`, as `_setup_theorem_folder` does for a full run.

---

## Per-run debug dumps

Historical compressor investigations used the following development artifacts:

```
files/debug/compressor_graph_TARGET.txt           — the full CompressorNode of a target theorem
files/debug/compressor_hash_memory_TARGET.txt     — hash memory state after phase 1 target burst
files/debug/compressor_input.txt                   — the input theorem list fed to the compressor
files/debug/compressor_isderivable_TARGET_node36.txt ... — per-node isDerivable trace dumps
files/debug/compressor_origins_TARGET.txt         — origin map snapshot
files/debug/compressor_phase2_target.txt          — Phase 2 decision trace
```

The current `compressor.cpp` has no writers for these files. They are historical examples, not current observability. Any new temporary instrumentation follows the repository's dedicated trap-file contract.

---

## Weaknesses

### Known & tracked

- **Phase 1 rule storage scales O(N²).** For `N` proved theorems, each of `N` LBs loads all `N` theorems. Pool sharing or streaming would require a separate design. Current batch counts and memory costs must be measured, not inferred from earlier releases; the memory question remains OPEN-5 in `AGENT_SwDD.md`.
- **Greedy is not optimal.** The greedy order (least-used first) is a heuristic, not an optimum. A different order could produce a strictly smaller set. Current expectation: the reduction is "good enough" because the true minimum is not materially smaller on Peano/Gauss corpora. Not measured.

### Suspected fragility

- **Compiler optimization is enabled.** The current translation unit contains no active `#pragma optimize` directive.
- **`ban_disintegration` double meaning.** The compressor uses `ban_disintegration = true` as its Pass-B-disable flag. The incubator uses `incubator_mode = true` with its own gate. Confusing — the same end (Pass B off) is reached through two different mechanisms. See [I-7](../30_invariants.md#i-7).
- **Per-LB hash-memory installation is slow.** Every LB rebuilds the entire implication table via `addToHashMemory` for every rule. There is no sharing.

### Not exercised by tests

- **Full greedy-order regression coverage.** The comparator explicitly breaks usage-count ties by theorem text. Existing generic stable-sort tests alone do not pin the complete elimination result.
- **Workload-dependent performance.** The indexed oracle has direct cyclic, repeated-dependency, scope, empty-alternative, and removed-seed tests. A generated test compares 4,096 candidate sets against an independent string-set fixed-point implementation. Runtime still depends on the measured graph sizes and candidate sets; full-run timings are recorded in [`rt_parts_plan.md`](../rt_parts_plan.md).

---

## Open questions

- The history-off description retained above and I-368 conflicts with the maintainer's permanent-history instruction. This experiment keeps `trackHistory=true` in every batch; resolving the historical option is outside this configuration experiment.

- **OPEN-5.** What is the current Phase 1 memory footprint on the Gauss batch? Measure before FTA (where theorem counts spike). Answer belongs here.
- **OPEN-13 — RESOLVED.** `Compressor::runPhase2` sorts candidates by ascending usage count, then lexicographic theorem text; the stable sort preserves input order only for identical comparator keys. The final `essential_list` is sorted lexicographically by expanded theorem text, not by content hash. Both orders are deterministic on identical input.

---

## See also

- [`10_pipeline/04_prover.md`](04_prover.md) — producer of the uncompressed theorem set.
- [`10_pipeline/06_process_proof_graph.md`](06_process_proof_graph.md) — consumer of the compressed set + per-theorem proof graphs.
- the project conventions — "Compressor" section.
- [I-7](../30_invariants.md#i-7) — Pass B gating.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
