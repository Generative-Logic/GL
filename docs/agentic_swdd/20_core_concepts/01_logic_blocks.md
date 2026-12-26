<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Core concept — Logic blocks `[DRAFT]`

> The Logic Block (LB) is the unit of execution in the GL grid. Every proof state lives in some LB's `Memory`. Every inter-step communication goes through mail. The LB-grid model is what makes GL both logically clean (no shared state inside a cycle) and forward-compatible with the ASIC roadmap — each LB maps to a silicon core.

---

## Runtime operation owners
`LogicBlockOperations` coordinates one block's existing processing sequence through focused statement, admission, integration, equivalence, case, watch, goal and mail interfaces. These classes borrow the target `Memory` at each call. They do not replace its physical stores, change parent/child links or retain a Prover reference. Scratch collection and scope-guard classes remain local to the same calls; their private fields are accessible only to their operation owners and test fixtures. Shared passive scope/result records keep their original layout.

## What an LB is

A Logic Block is a self-contained hash-inference engine. Each LB owns:

- A **hash memory and a rule store** — the overall `HashMemory` (rule chains, premise patterns, admission state) and the join rule store whose records are its installed rules, in four pools (all rules, local, new local, mailed this burst).
- A set of **known expressions** — `intKnownStatements` (packed-key presence is known membership; flags carry `local` and `fullyDisintegrated`), the integer statement registries `intEncodedStatements` / `intLocalEncodedStatements{,Delta}` (string form reconstructed on demand via `decodeExpression`), and the packed-key indexes `intLocalEncodedStatementsSet` / `intStatementLevelsMap`.
- An **origin map** — `exprOriginMap`, recording provenance for every emission.
- An **equivalence-class registry** — `equivalenceClassesMap`, one per validity.
- A **validity stack** — `stackOfValidity`, the active scope IDs for this LB.
- A **name map** — `NameMap`, the scope-ID encoder.
- A **mailbox pair** — `mailIn` as mail-pool `RoutingColdMail`; `mailOut` plus its private interner as deloadable `DeloadableMailOut` in the LB arena.
- A **parent pointer** — `parentMemory`, or `nullptr` for the root.
- **Children (down-edges)** — held in `SimpleMapStore` (parent → child by interned routing key), off the `Memory` shell, no longer a member map.
- A **status** — `isActive`, `primedForContradiction`, `toBeProved`, etc.

The class that holds all of this is `Memory`, defined at [`memory.hpp`](../../../GL_Quick_VS/GL_Quick/src/memory.hpp). The name `Memory` is the current name; historically it was `BodyOfProves`, renamed during the `analyze_expressions` monolith split.

---

## The hierarchy

An `Prover` has one root LB: `body`. Child LBs are created dynamically for the following proof structures; OR branching is the scope-level exception:

1. **Target proofs** — `ProofGridBuilder::addTheoremToMemory` stores a conjecture's head as a goal in its innermost premise LB. The `exprKey` identifies that premise, not the head; conjectures with the same premise chain can share the LB. A negated-head contradiction proof uses a separate child whose key includes `__contradiction__` and the negated head.
2. **Hypothesis LBs** — when the prover assumes a premise, a child LB opens with the premise as its `exprKey` and the assumed-premise's scope as its validity.
3. **OR branch scopes, not LBs** — `_ordis_` and `_orint_` branches are validity scopes inside the current LB. An `_ordis_` branch is seeded only with its selected disjunct.
4. **Integration LBs** — created during reformulation-for-integration.
5. **Auxiliary LBs** — for recursion sub-goals (induction base, step, and now typing).
6. **Compressor LBs** — one per theorem during Phase 1 of the compressor. These are independent trees rooted at fresh `Memory` instances, not children of the main prover body.

The `parentMemory` pointer walks the tree of logic blocks. Validity-scope ancestry inside one logic block is instead represented by `NameMap::parentOf`; OR case convergence promotes to that validity parent without changing logic blocks.

---

## The one-cycle-at-a-time execution model

A GL run proceeds in cycles:

1. **Cycle start.** Each active LB pulls the prior retained `MailLog` window from its ancestors into `mailIn` and advances its cumulative cursors.
2. **Per-LB execution.** `proveKernel` runs the elementary step over every active LB on a pool of `logicalCores` real worker threads (work-stealing over a shared `active` vector), as three barriered phase sweeps — `performElemPhase1` (mail absorb) → `performElemPhase2` (the hashburst) → `performElemPhase3` (post-burst absorb), with a join between each ([`logical_block/var_type_table.hpp`](../../../GL_Quick_VS/GL_Quick/src/logical_block/var_type_table.hpp), [`proof/phase2_executor.cpp`](../../../GL_Quick_VS/GL_Quick/src/proof/phase2_executor.cpp), [D-114](../40_decisions.md#d-114)). The hashburst (phase 2) is where, per LB:
 - Bind every installed rule's premises against the block's sorted known expressions by the join (`JoinFiring::fireBlock`).
 - On a complete binding, fire the rule into a firing record (`HashRuleEvaluator::fireRuleRecord`); the finalize applies the records — the conclusion instances reach `addStatement` with their origins.
 - Enqueue outgoing messages into `mailOut`.
3. **Cycle end.** After phase 3 joins, an all-active-at-grid-build batch retires the delivered blob/ref window; a batch with any initially dormant LB keeps full history. The commit barrier then serializes each non-empty `mailOut` into the next retained window and clears it.
4. **Next cycle** — loop until no LB produces anything new, or an iteration budget is exhausted.

**Key property.** LBs never read each other's state *during* a cycle. All cross-LB observation happens via mail, at cycle boundaries. This is both the correctness guarantee (no data races) and the parallelism affordance (the sequential inner loop can become parallel without changing semantics; for the ASIC roadmap).

---

## Memory — the fields

Selected fields of `Memory` (not exhaustive — the struct is large):

| Field | Type | Role |
|---|---|---|
| `exprKey` | accessor over `int32_t exprKeyId` | The expression this LB is proving or storing — statified: a 4-byte id into the never-deloaded `skeletonInterner`, decoded byte-identically by `exprKey` (0 = empty root sentinel; [I-97](../30_invariants.md#i-97)). |
| `varDefSetsView` | accessor over `int32_t varDefSetsId` | The definition sets of the LB's variables: a `name:label;name:label` record, stored like the key in the never-deloaded `skeletonInterner` (0 = none: root sentinel, CE clones). Chain, recursion and contradiction LBs hold their key's arguments, typed from the key chain from the root down to them; compressor LBs hold their target theorem's variables. Written once at creation; read by the typed-equality lookups ([I-267](../30_invariants.md#i-267)). |
| `level` | `int` | Scope depth relative to root. |
| `isActive` | `bool` | Whether this LB participates in the cycle. |
| `primedForContradiction` | `bool` | Keeps LB alive in `deactivateRecursively` for contradiction discharge. |
| `directProofBlock` | `bool` | Set at creation by the premise-chain walk (`ProofGridBuilder::recordTheoremSeeding`) on every premise block, the shared anchor block included, and on the goal block: the blocks of a conjecture's direct proof. Only such a block, with every block above it up to the root, installs a bracket lemma and forces its heads ([D-778](../40_decisions.md#d-778), [D-881](../40_decisions.md#d-881)). |
| `sharedPremiseBlock` | `bool` | Cached single-threaded at the start of `ProofGridBuilder::runRecordedSeeding` (`proof/proof_grid_builder.cpp`) as `directProofBlock && ProofGridBuilder::premiseBlockIsShared(this)` before any seed tasks execute; read-only thereafter. Used by `ProofGridBuilder::recordTheoremSeeding` and the five guarded runtime copy emitters (`isBlockAnchorArgument` and `suppressSharedPremiseMainAnchorCopy` in `memory.hpp`) to keep head-only fixed-constant copies and runtime `main`-scope anchor-constant copies off shared premise blocks ([D-1204](../40_decisions.md#d-1204)). |
| `intToBeProved` | `TypedColdSetMap<StatementKey, int>` on the persistent arena | Goals yet to derive — packed `(originalId, validityId)` keys ([D-130](../40_decisions.md#d-130)). |
| `intKnownStatements` | Cold packed-key map | `(originalId, validityId)` key presence is membership; `StatementFlags` carries `local` and `fullyDisintegrated` ([I-85](../30_invariants.md#i-85)). |
| `intEncodedStatements` | `SharedExpressionList` | The statement registry — encoded rows, string form on demand via `decodeExpression`. |
| `intLocalEncodedStatements{,Delta}`, `intLocalEncodedStatementsSet` | local-only variants | Written only when `addStatement(local=true)`. The `Set` variant ([`memory.hpp`](../../../GL_Quick_VS/GL_Quick/src/memory.hpp)) is a `ColdHashSet<PodKeyStore<int64_t>>` for packed-key membership, maintained beside the shared expression lists — used by the D-29 disintegration gate ([I-7](../30_invariants.md#i-7) clause 2). |
| `intStatementLevelsMap` | `TypedColdSetMap<StatementKey, int>` | Per-statement set of LB depths (`Memory::level` values, anchor=0, child=1, …) whose state contributed to the derivation of that statement. Levels propagate as union(rule.levels, premise.levels) at every firing. Read by `logical_block/goal_processor.hpp::dischargeToBeProved`'s registration verdict `allLevelsInvolved` (goal closure is level-free) — see [`02_glossary.md::levels`](../02_glossary.md#levels) and [I-51](../30_invariants.md#i-51). |
| `overallHashMemory` | `HashMemory` | This LB's one hash memory: rule chains, premise patterns and admission state of the pool of all rules. |
| `joinRules` | `JoinRuleStore` (alias into `lbMemory`) | The installed rules as join rule records, each carrying the bits of the pools it is in: all rules, local, new local (installed since the last burst), mailed this burst ([`02_hash_engine.md`](02_hash_engine.md#the-join-rule-store-and-its-pools)). The local and the new local pool keep their premise patterns in `lbMemory.localPremisePatterns` / `localDeltaPremisePatterns`. |
| (scope chains) | `NameMap::parentOf` / `ancContains` | Not a `Memory` field: a scope's ancestor chain is a walk of the `NameMap`'s paged parent-pointer forest ([I-104](../30_invariants.md#i-104)). |
| `nameMap` | `NameMap` | Scope-ID encoder. |
| `equivalenceClassesMap` | Cold blob map keyed by validity id | Equality-class registry, keyed by scope id ([D-134](../40_decisions.md#d-134)); probe via the non-minting `classesAt`. |
| `mailIn` | `RoutingColdMail` | Inter-LB inbox staging on the never-deloaded mail pool; cleared after phase-1 absorb. |
| `mailOut` | `DeloadableMailOut` | Inter-LB outbox + private ids on the LB's deloadable main-pool arena; shell pending bit selects serial commit reload. |
| `sameIterationInternalMail` | `ColdMail` | Per-block internal delivery, including integration revival and OR convergence. Populated during hashburst body by `applyEquivalenceClassToRejectedMapIntegration` / `revisitRejectedIntegration2`; drained at top of next hashburst with `status=1` absorb. Not routed across LBs. See [`03_mail_system.md`](03_mail_system.md#integration-revival-channel). |
| `parentMemory` | `Memory*` | Up-pointer. |
| (down-edges) | `SimpleMapStore` (off-shell, not a `Memory` member) | Children, by interned routing key. |
| `exprOriginMap` | `TypedColdBlobMap<int64_t, IdOrigin>` (packed origin-interner keys to history records) | Provenance (id form per `D-131`; decode via `Memory::originInterner`). |
| `startInt`, `startIntRepl`, `startIntPi` | counter snapshots | Used by Pass B freshness checks. |

---

## LB lifecycle

1. **Birth.** The analyzer owns its root `body`; child and compressor logic blocks use `LbStore::create<Memory>` and retain a stable address in the logic-block pool.
2. **Registration.** Inserted into `permanentBodies` and linked under its parent in `SimpleMapStore` (`linkChild`).
3. **Active execution.** Participates in cycles while `isActive == true`.
4. **Deactivation.** `deactivateRecursively` — the LB and its descendants are marked inactive when their target is proved or the scope discharges. This active-to-inactive transition is permanent. A proved induction step whose proof covers every premise level also switches off its conjecture's other step and contradiction blocks; the premise chain stays alive ([D-517](../40_decisions.md#d-517)). Two kinds of block can wait before their first burst. An induction zero block waits for the step. A weak step with [predecessor checks](../10_pipeline/04_prover.md#predecessor-transfer) waits for them all to close. Both consume accumulated ancestor mail on activation, so the grid retains full mail history. Neither a cancelled step nor a discharged block may start ([I-112](../30_invariants.md#i-112)).
5. **Tear-down.** `ProofGridBuilder::destroyGrid` in [`proof/proof_grid_builder.hpp`](../../../GL_Quick_VS/GL_Quick/src/proof/proof_grid_builder.hpp) releases child cold hash memory, destroys child nodes through `LbStore::destroy`, empties the root hash memory in place, and clears tree links and mail logs. The analyzer-owned root survives this operation.

Closed-scope cleanup stays at the end-of-burst `pendingWipeScopes` drain. `Memory::wipeSubtree` in [`memory.cpp`](../../../GL_Quick_VS/GL_Quick/src/memory.cpp) filters `intEncodedStatements`, `intLocalEncodedStatements`, and `intLocalEncodedStatementsDelta` with one stable forward scan each, using the existing closed-scope bitmap. Each surviving row moves at most once through `PagedVector::setAt`; one `truncate` releases the dead tail after all source rows are read. Scope membership, survivor order, whole-record bytes, and `Restructured` dirty-state behavior are preserved; repeated interior erase shifts are avoided.

---

## Per-batch grid — the `permanentBodies` model

For the main prover, `permanentBodies` is the full vector of all grid LBs, active or dormant. The outer `prove` loop iterates cycles over the current active subset. Cross-LB mail is the pull model — each LB's `mailOut` is committed to its [`MailLog`](03_mail_system.md#the-pull-model) chain at the cycle-end barrier and pulled by descendants in phase 1. The completed-grid dormant scan fixes either rolling delivered-window retirement or full-history catch-up for the batch ([I-161](../30_invariants.md#i-161)). The old per-core `boxes` + `sendMail` / `smashMail` machinery is deleted ([D-137](../40_decisions.md#d-137)); `MailLog` lives on `Prover`, not `Memory`.

The counterexample filter makes no logic block: it judges conjectures by the fact join over the fact table's lines ([`10_pipeline/03_ce_filter.md`](../10_pipeline/03_ce_filter.md#the-fact-join)).

The grid runs in parallel: `logicalCores = std::max(1u, std::thread::hardware_concurrency)` (the old `=1` hardcode is commented out), so `proveKernel` spawns real worker threads over three barriered phase sweeps per cycle.

---

## Compressor LBs vs main LBs

Different from main LBs in that each compressor LB:

- Is a freshly-allocated `Memory` not connected to the main hierarchy.
- Has *all* proved theorems loaded as implication rules (`addToHashMemory` × N).
- Runs hash bursts to extract a per-theorem derivation graph, then is discarded.
- Records the definition sets of its target theorem's variables, since its key (`CompressorNode_<i>`) has no arguments ([I-267](../30_invariants.md#i-267)).
- Lifetime: milliseconds to seconds per LB; explicit `delete` at end of Phase 1.

See [`10_pipeline/05_compressor.md`](../10_pipeline/05_compressor.md) for detail.

---

## The ASIC correspondence

The LB model maps cleanly to silicon. Every LB becomes a core:

- **Hash memory** → on-die SRAM per core.
- **wholeExpressions / intKnownStatements** → per-core register file.
- **mailIn / mailOut** → network-on-chip packets between cores.
- **Cycle boundaries** → clock edges at the fabric level.

Post-FTA roadmap targets a per-block memory reduction through finer LB split and static memory — enough, if large enough, to cross the on-die SRAM threshold and enable a meaningful silicon prototype. The history is not a lever: it is permanent ([I-44](../30_invariants.md#i-44)). No reduction factor is measured yet.

---

## Weaknesses

### Known & tracked

- **Parallel grid is live.** `logicalCores = std::max(1u, std::thread::hardware_concurrency)` — the old `=1` hardcode is commented out, so `proveKernel` runs real worker threads, and since the LB-split barriers ([D-114](../40_decisions.md#d-114)) each cycle is three barriered phase sweeps. Cross-LB writes during the parallel phase stay forbidden ([I-28](../30_invariants.md#i-28)) — ancestor-direction effects go through the class-level deferred-action collectors, drained sorted after the join. Cross-LB mail uses the pull model: commits run single-threaded at the post-join barrier, and the phase-1 pull reads frozen logs ([I-94](../30_invariants.md#i-94)). (`smashMail` and the parallel-drain question it raised are retired.)
- **`Memory` monolith.** ≈1430 lines in `memory.hpp`. Refactor on the post-FTA plan — split into concerns (proof state, hash engine, mail, scope). Premature before FTA.

### Suspected fragility

- **Child-LB book-keeping is implicit.** Child LBs are linked under their parent in `SimpleMapStore` by an interned routing key (`std::to_string(index)` or similar) — a per-parent counter that is not itself audited. A bug that miscounts (or collides keys) would corrupt the hierarchy silently.
- **`parentMemory` null-check discipline.** Every walk-up path must handle the root case. A missing null check in a new walk-up site crashes.
- **`startInt` / `startIntRepl` / `startIntPi` freshness.** Three parallel counters. The Pass B freshness check assumes `savedStartInt` compares monotonically — but with three counters, care is needed that the *right* one is being checked. See [I-17](../30_invariants.md#i-17).

### Not exercised by tests

- **LB deactivation correctness.** The `deactivateRecursively` + `primedForContradiction` interplay is not unit-tested. Regression would show up as incorrect discharge, but potentially silently (wrong proof emitted).
- **Compressor Phase 1 LB teardown.** `destroyGrid` walks the tree and deletes. A cycle (unlikely but not forbidden) would loop forever; a dangling pointer (possible if a mail queue held a reference) would fault.

---

## See also

- [`10_pipeline/04_prover.md`](../10_pipeline/04_prover.md) — main prover operation.
- [`10_pipeline/05_compressor.md`](../10_pipeline/05_compressor.md) — compressor Phase 1 LBs.
- [`20_core_concepts/02_hash_engine.md`](02_hash_engine.md) — per-LB `HashMemory`.
- [`20_core_concepts/03_mail_system.md`](03_mail_system.md) — inter-LB messaging.
- [`20_core_concepts/04_validity_stack.md`](04_validity_stack.md) — per-LB scope stack.
-, — ASIC roadmap.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
