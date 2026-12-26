<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Core concept — Mail system `[DRAFT]`

> **Id-form / mint-at-commit status (current).** All retained mail carries integer ids, not `std::string`. `mailOut` uses one dedicated per-LB int32 `ColdStringTable` for its statements, origin keys, and dependencies; that table deloads with the outbox. `mailIn` and committed blobs use the global `mailInterner` on the never-deloaded mail pool. Internal mail (`ColdMail`) carries per-LB `NameMap` / `originInterner` ids. The commit seam translates the producer's private `mailOutInterner` ids into global ids. The global table is frozen during parallel phases and resets only at the safe rolling-window seam. See [I-91](../30_invariants.md#i-91), [I-101](../30_invariants.md#i-101), [I-102](../30_invariants.md#i-102), `I-127`, `I-162`, and `I-163` ([30_invariants.md](../30_invariants.md)).

> **Statification and retention status (current).** `MailLog` is statified onto a dedicated, never-deloaded **mail pool** ([D-141](../40_decisions.md#d-141), [I-95](../30_invariants.md#i-95)). `mailIn` is `RoutingColdMail` on a self-owned mail-pool arena: phase 1 claim/reloads the LB first, then pulls, absorbs, and clears the inbox under that claim. `mailOut` plus its private interner is `DeloadableMailOut` inside `LbMemory` on the main pool ([D-205](../40_decisions.md#d-205)); at the end of `Prover::performElemPhase3` — AFTER `hashburst_dump::dumpExit` (Rule 14) and while still holding `WorkerOwned` — active producing logic blocks stage their canonically sorted `mailOut` with private string identifiers into the never-deloaded `StagedMailOutStore` on `mailMemory` (`PoolPurpose::Sealed`) and call `clearMailOut` before releasing `Idle` ([D-926](../40_decisions.md#d-926)). `ProofBarrier::finish` Seam Window A commits staged mail deterministically without reloading evicted logic blocks, falling back to `claimAndLoadForWork` only for unstaged outboxes (`shared_anchor_facts` `incubatorAnchorLb` or direct unit tests). Internal-mail channels remain deloadable `ColdMail`. Retention has the same two fixed per-batch modes: zero initially dormant LBs rolls delivered history/global ids; any initially dormant LB keeps both for catch-up.

> **Pull-model status.** The push/broadcast routing this chapter historically described — `mailOut → sendMail → per-core boxes → smashMail → every descendant's mailIn` — has been **replaced by a pull model** ([D-137](../40_decisions.md#d-137)) and the push machinery deleted. Each LB stores each emitted batch once in `MailLog`; a receiver pulls un-ingested batches from its `parentMemory`-chain ancestors in `performElemPhase1`, tracking a per-(recipient, ancestor) cursor. A retained ref chain is append-only within its current rolling window, or for the whole execution batch when dormant catch-up is required. `mailIn`/`mailOut` survive as per-LB staging buffers. Delivery, scopes, gates, and latencies are byte-preserved.

> **ASIC 0.1 reshuffle status (final branch state, 2026-05-20).** `Mail::implications` has been **removed** ([D-78](../40_decisions.md#d-78)); implications travel as the compact `(implication<N>[…])` form on `Mail::statements`, deposited by the D-76 deferred-compaction drain after `pool.join`, recovered receiver-side via `status=3` disintegration. The mail-absorb block was relocated post-fixpoint by commit and then **reverted to pre-fixpoint** on 2026-05-20 ([D-79](../40_decisions.md#d-79)) — the post-fixpoint experiment added two PKs of latency for the contradiction-LB rule arrival (one PK from the D-76 deferred broadcast plus one PK from post-hashburst absorb), which pushed `__contradiction__(=[a,b])` LBs past `MAX_NAME_IDS` during the Peano-incube combinatorial substitution phase before they could discharge. The pre-fixpoint position restored the same-burst absorb-fixpoint semantics; only the one PK from the D-76 deferred broadcast remains as residual latency vs main HEAD. The per-LB same-burst staging — the mailed rule pool of the join rule store (`JoinRuleStore::kPoolMailed`) and `externalStatements` / `intExternalStatements` — is cleared and refilled by the pre-fixpoint absorb and read by the same burst's Phase 2 join (its mailed rules and its mail rows).

> LBs communicate between cycles via mail. This is what keeps per-LB execution in a single cycle race-free while still letting the grid as a whole converge — observations made by one LB this cycle become observable to others only next cycle.

---

## Why mail

Two design goals compete:

1. **Parallelism.** The LB grid is the architectural abstraction for distributed execution (current build: real worker threads over `logicalCores`; roadmap ASIC). Multiple LBs compute in parallel.
2. **Determinism.** Proof results must be reproducible. An LB must not observe a partial update to another LB's state, or race on shared data.

Mail resolves the tension by pinning all inter-LB observation to cycle boundaries. Within a cycle, each LB sees only its own state as it was at cycle start. At cycle end, outgoing messages are merged into recipients' inboxes; next cycle, they become observable.

---

## The `Mail` struct

Defined at [`memory.hpp`](../../../GL_Quick_VS/GL_Quick/src/memory.hpp). Fields:

| Field | Type | Role |
|---|---|---|
| `statements` | `set<pair<ExpressionWithValidity, levels>>` | Expressions to be delivered — each becomes an `addStatement` call on the recipient. The `ExpressionWithValidity` (`memory.hpp::ExpressionWithValidity`, fields `original` and `validityName`) carries the install scope per element. For routing-channel traffic (`mailIn`/`mailOut`) the `validityName` is `"main"` by [I-26](../30_invariants.md#i-26) sender contract; per-LB `sameIterationInternalMail` traffic may carry non-main scopes. Migrated 2026-05-07 — was previously `set<pair<string, levels>>` with `"main"` hardcoded at the receiver. Compact-form implications `(implication<N>[…])` arrive here too (post-`Mail::implications` deletion). |
| `exprOriginMap` | `map<ExpressionWithValidity, list<Origin>>` | Provenance entries to merge into the recipient's origin map. |
| `~~implications~~` | ~~removed~~ | The `set<tuple<chain, head, args, levels, theorem>>` tuple channel was deleted. Implications now travel only as the compact `(implication<N>[…])` form via `statements` ([D-78](../40_decisions.md#d-78)). |

Every `Memory` has two routing endpoints with different residency. `mailIn` is a mail-pool `RoutingColdMail`; `mailOut` is a main-pool `DeloadableMailOut` containing its own string table. Both carry id-form statements and origins and neither carries disintegration signals or expanded implications. An eligible `Memory::insertMailOutStatement` deposit, or an `addMailOutOrigin` write, sets `mailOutPending` and refreshes an always-resident logical-byte snapshot. At the tail of `Prover::performElemPhase3` (after `hashburst_dump::dumpExit` and before releasing `stewardClaim`), `StagedMailOutStore::stageBlock` serializes `mailOut` in canonical sort order with private string identifiers onto the calling worker slot's mail-pool arena and calls `clearMailOut`, leaving no outgoing mail on the evicted logic block (`shared_anchor_facts` anchor blocks and direct barrier tests excepted). The single-threaded commit barrier commits staged records globally without reloading evicted logic blocks, falling back to `claimAndLoadForWork` only if an unstaged `mailOutPending` bit remains, and immediately releases staging storage via `StagedMailOutStore::closeAndRelease` before Seam Window B opens. No persistent heap `Mail` is introduced.

In addition, every `Memory` carries **two per-LB internal-mail instances** for the cross-cycle revival path ([D-19](../40_decisions.md#d-19), with the two-channel split landing in the follow-up consolidation 2026-05-24 — see [D-90](../40_decisions.md#d-90)):

- **`sameIterationInternalMail`** — the ephemeral hashburst-output channel. Filled from the burst's rule firings (the `HashRuleEvaluator::fireRuleRecord` records of the join) and during the **pre-burst** `standardProcessing` call by `dischargeToBeProved`'s parent-scope emissions (routed via the `internalMailOut` parameter). Drained by the same step's **post-burst** `standardProcessing` call. Lifecycle: one elementary step. Was named `internalMailIn` until commit 2 of the follow-up consolidation; renamed mechanically to disambiguate from `nextIterationInternalMail`.
- **`nextIterationInternalMail`** — the cross-iteration deferral channel. Filled by the **post-burst** `standardProcessing` call's `dischargeToBeProved` (via `internalMailOut`), and by `addExprToMemoryBlock`'s vacuous-truth path (the registration drains' settled/reformulated-head deposits are removed — the compact broadcast re-derives the head at the chain LB; [D-324](../40_decisions.md#d-324)). Drained at the start of the next step's **pre-burst** `standardProcessing` call, alongside `mailIn`. Lifecycle: cross-iteration; carries one-step-delayed emissions.

**Storage: both internal channels are cold and deloadable.** `sameIterationInternalMail` and `nextIterationInternalMail` are `ColdMail` aliases into `LbMemory`, deload-registered at bases 455 / 505 and `survivesDischarge` ([I-102](../30_invariants.md#i-102)). They carry per-LB id-form statements, origins, and packed `disintegrationSignals`; the always-empty `expandedImplications` column is absent. Writers use the cold doors and the absorb reads the columns directly. A transient heap `Mail` exists only for dump/test materialisation, not persistent execution storage.

**Replay during absorption.** A source replay created while an internal input snapshot is being absorbed is written to that standard-processing call's output channel, together with its saved integration depth and paired history. The input clear therefore cannot erase work created by one of its own statements. Outside absorption, source replays use the ordinary same-iteration channel. Only a delivery carrying a saved assignment consumes a pending replay receipt; an ordinary arrival of the same source in the other channel remains an ordinary arrival. Pending depth comparisons read the actual delivery in either internal channel; the temporary destination pointer is reset before leaving absorption and is never serialized.

**Internal disintegration signals.** The packed integer stores disintegration permission in bits 0-1, the exact recursion-head flag in bit 2, residual OR-source continuation in bit 3, and `iteration + 1` in bits 4 and above; the high word holds the original integration depth plus one in bits 32-61 and the forced-assumption flag in bit 62 (the released case of a conjecture premise's OR cohort, absorbed at status 0 with `force_` witnesses, [D-527](../40_decisions.md#d-527)); the forced flag is sticky like continuation. Disintegration and recursion flags keep the existing ordered last-write behavior; generation minimum-merges; continuation is sticky across duplicate head writers. The absorb activates continuation only after the ordinary deposit door has an admitted known form, including known canonical or ancestor duplicates. This does not grant case-opening permission. Missing signals decode to false flags and generation -1. `ColdMail::packSignals` asserts representable generation capacity. Both deload formats preserve the same column.

Both internal channels use the `Mail` struct (since 2026-05-07 — [D-53](../40_decisions.md#d-53), renumbered from main's D-46; pre-unification the integration-revival channel was a separate `struct InternalMail` with a `set<tuple<string, levels, validityName>>` `statements` shape). Revival emissions carry per-element scope in the EWV's `validityName` (typically non-main; e.g. Branch A inside an OR integration). Neither internal channel has an outbox counterpart — they are per-LB, produced and consumed within the same LB across cycle boundaries.

The two-channel split exists to disambiguate "this fires this step" (sameIter) from "this fires next step" (nextIter) — a single channel could not carry both lifecycles without subtle clear-ordering bugs. See the [Integration-revival channel](#integration-revival-channel) section below.

---

## The cycle-boundary protocol

1. **Cycle start (phase-1 pull, then pre-burst absorb).** `mailIn` starts empty; the **phase-1 pull** (`MailLog::pull`, see [The pull model](#the-pull-model)) fills it first — walking this LB's `parentMemory` chain and merging each ancestor's un-ingested batches (statements + exprOriginMap) into `mailIn`, then advancing the per-(recipient, ancestor) cursor. `nextIterationInternalMail` holds the previous step's cross-iter deferral emissions (vacuous-truth, post-burst discharge). `mailOut` is empty. `sameIterationInternalMail` is empty (was drained by the prior step's post-burst pass). The **pre-burst `standardProcessing`** call then runs:
 - Drains `mailIn` (status=3) into the statement registries as NON-local rows (`isLocal` is `status == 0 || status == 1` at the `addStatement` door, so mail-arrived rows never enter `intLocalEncodedStatementsDelta` and are never re-forwarded by `fillMailOut`). Status=3 disintegration admits the two rule-carrier shapes and positive compiled ORs when the recipient has explicit goals or active primed contradiction work. The rule carriers are: compact `(implication<N>[…])` forms recover their `(chain, head, …)` and install into the pool of all rules and the mailed pool of the join rule store; negated compact existences `!(existence<N>[…])` (universals in De-Morgan clothing) likewise disintegrate and install their universal rule — witness-free, so the name-mint concern behind the gate does not apply ([D-225](../40_decisions.md#d-225)). An eligible positive OR registers its on-demand exclusion source and follows the ordinary case gates. Other entries, including named negated conjunctions at status 3, are absorbed as bare statements; regular facts land in `overallHashMemory` + `externalStatements`/`intExternalStatements`. **Each row is offered RAW; the deposit door canonicalizes it** ([I-217](../30_invariants.md#i-217)): `addExprToMemoryBlock` rewrites every non-goal, non-equality, non-anchor deposit under the classes at its own scope (`canonicalFormAtScope`, shared walk core with `filterIterationsCore`), ends a deposit whose canonical form is already known, and otherwise registers the canonical form — LOCAL iff an applied equality is a local statement here (then the row rides the local delta and the raw form's mailed origin line ships to `mailOut`), the canonical form gains an `equality1` bridge, the applied pairs' class levels union into the level run — and reports the registered row, from which the status-3 `intExternalStatements` staging is taken only when the row stayed non-local (the retired drain-side `canonicalizeMailArrival` of I-203 is deleted). EXCEPTION: a statement whose mail side column carries flag 5 enters the door at STATUS 5 — full disintegration with witness minting at the carried generation stamp, carrier non-local, admitted products local ([I-195](../30_invariants.md#i-195); the receiver half of the flag-5 relay).
 - Drains `nextIterationInternalMail` (status=1) into the same delta. Status=1 routes through the full disintegration pipeline so rewritten constituents re-fire.
 - Merges `mailIn.exprOriginMap` and `nextIterationInternalMail.exprOriginMap` into `body.exprOriginMap` via `addOrigin` (D-49). The bulk merge applies `addOriginId`'s duplicate and cap policy line by line but stages the accepted lines (`OriginAbsorbBatch`, `memory.hpp`) and writes them after the merge loop, either by one in-place rebuild of the map (new keys minted in first-acceptance order) or by the same splices as the one-by-one writes, whichever its cost estimate finds cheaper (`OriginAbsorbBatch::rebuildPays`); key ids and bytes are those of the one-by-one writes, and a large absorb moves the origin pool's tail once instead of once per line ([D-497](../40_decisions.md#d-497)). `EquivalenceClass::equalityOriginMap` and `SP_ABSORB_EQORIGIN_SYNC` were retired in `D-1267`; `Memory::exprOriginMap` is the single source of truth for equality origins.
 - Merges `mailIn.expandedImplications` into `body.expandedImplications`. (`nextIterationInternalMail.expandedImplications` is always empty — no producer writes to it.)
 - Clears `mailIn.statements`/`exprOriginMap`/`expandedImplications` and `nextIterationInternalMail.statements`/`exprOriginMap` immediately after drain, before applying equivalence classes.
 - Applies equivalence classes (`applyEquiClasses`), discharges `toBeProved` with `internalMailOut = sameIterationInternalMail` (so OR-integration / NotOrScope parent-scope emissions land in sameIter and feed the same step's hashburst — zero-delay routing). Populates `mailOut.statements` and `mailOut.exprOriginMap` via `fillMailOut`. Clears `changedClassesThisStep`.
2. **Cycle body.** Phase 2's join reads the mailed rule pool against local rows, the all-rules pool against new local and mail rows, the local pool against the mail rows (`intExternalStatements`) and the new-local pool unseeded ([`02_hash_engine.md`](02_hash_engine.md), *Batches*). The per-step delta containers (`intLocalEncodedStatementsDelta`, the new local rule pool with its premise patterns `localDeltaPremisePatterns`) are cleared once per block by the finalize, before the merge (`Phase2Executor::performElemPhase2`). The join is a single pass over the block's rows. Every rule firing's output is deposited into `body.sameIterationInternalMail` (single-channel write — the pre-2026-05-24 parallel direct `mailOut` deposit has been retired), absorbed by the post-burst `standardProcessing` rather than into `intKnownStatements`; the request skip-set is therefore fixed across the pass, so one pass reaches the fixpoint.
3. **Post-burst absorb.** `standardProcessing` runs a second time with `externalMailIn = nullptr`, `internalMailIn = body.sameIterationInternalMail` (hashburst output + same-step revival deposits), and `internalMailOut = body.nextIterationInternalMail` (so OR-integration / NotOrScope emissions during this absorb land in nextIter for next-step processing — the documented one-step-delayed contract). Same recipe as pre-burst: drain → clear → apply → discharge → fillMailOut → clear `changedClassesThisStep`.
4. **Cycle end (retire + interner reset + commit barrier).** During `performElemPhase3`, after `hashburst_dump::dumpExit` (Rule 14) and before claim release, non-anchor blocks in non-compressor bursts stage their outgoing mailbox onto `StagedMailOutStore` (on the mail pool) with private string identifiers and clear `mailOut` (`D-926`). After the single-pass burst joins, rolling mode asserts every `mailIn` is empty, retires the delivered `MailLog` window, then resets the global interner. `mailOut` / `StagedMailOutStore` do not block that reset because they carry private id tables. The single-threaded commit barrier builds a transient mail-pool index over staged entries, walks `bodies` in deterministic order to re-intern strings globally in canonical order and commit blobs without reloading evicted logic blocks (falling back to `claimAndLoadForWork` only for any unstaged `mailOutPending`, such as `shared_anchor_facts` anchor mail), then closes and releases `StagedMailOutStore`. Post-barrier root deposits explicitly claim/reload the root and retain the existing next-iteration latency.
5. **End of `proveKernel`.** *(retired)* The `smashMail` per-core consolidation is gone; the commit barrier in step 4 is now the single-threaded mail seam, and receivers pick up the committed batches via their own phase-1 pull next cycle.

Key property: **LB execution during cycle N cannot depend on any state produced by other LBs in cycle N.** The commit barrier (cycle end) plus the next cycle's phase-1 pull is the synchronisation point.

---

## The pull model

The cross-LB carrier is `MailLog` on `Prover` ([`mail_log.hpp`](../../../GL_Quick_VS/GL_Quick/src/mail_log.hpp)). Logically it stores each producer's retained batches plus `cursor[recipient, ancestor]`, the cumulative number of batches that edge has ingested. Physically those roles are five cold containers on the dedicated mail pool (the `Prover`-owned `mailArena{ &mailMemory }`). All five are pure runtime containers — never in `LbMemory::visitContainers`, so never deloaded, dirty-tracked, or reshuffled. Keys are the `uintptr_t` of a `const Memory*` and are never dereferenced.

The retained batches use three containers forming **independent per-LB chains**. Each chain is append-only inside its retained-history window, so a commit is O(1) and never touches another LB's bytes:

- **`mailBlobChunks`** — `std::deque<PagedVector<char>>`: append-only chunks (default `1 GiB` per chunk, `MailLog::kDefaultMaxBlobChunkBytes`) of every retained committed batch's `Codec<Mail>` blob (statements + exprOriginMap + the per-statement flag side column, global interner ids), keeping every individual `PagedVector<char>` strictly below the signed 32-bit element limit even in full-history batches with dormant blocks.
- **`mailRefs`** — `PagedVector<BlobRef>` (`{uint32 start; uint32 len; int32 prev; int32 chunk}`): one ref per retained batch; each LB's refs form a newest-first back-linked chain via `prev`, locating the blob in `mailBlobChunks[chunk]`.
- **`mailHeads`** — `TypedColdMap<int64_t, MailHead>` (`{int32 lastRef; int32 count}`): producing-LB key → its chain head. `commit` appends the blob + a ref and bumps the head; `pull` reads the head and walks the `count − cursor` newest refs, decoding each STRAIGHT into the recipient's `mailIn` (`readBlobInto` → `Codec<Mail>::deserializeInto`, no transient heap `Mail`; the test `pull<Mail>` path keeps `readBlob` + `mergeBatchInto`) ([D-143](../40_decisions.md#d-143)).

> **Why not one `TypedColdBlobMap`.** A single CSR would concatenate every LB's run, so a commit to any non-tail LB shifts later bytes. Independent per-LB ref chains preserve O(1) commit within either retention mode ([D-141](../40_decisions.md#d-141)).

The routing index is the other three containers:

- **`mailEdges`** — `ColdMultiMap<int64_t, int64_t>`: recipient → its ancestor-key list (set once at registration via `appendToTail`). It exists because a hash map cannot enumerate the cursor's keys by recipient prefix — it is what the pull walks to find a recipient's ancestors (the heap prototype read them from `cursor[recipient]`'s keys).
- **`mailCursor`** — `TypedColdMap<CursorKey, int32_t>`: the `cursor` map, flattened to a packed `(recipient, ancestor)` key. Every cell is pre-created at registration (`insert`), advanced by the parallel pull via `setValueAtRelaxed` (the disjoint no-dirty write).
- **`mailProducers`** — `ColdHashSet<PodKeyStore<int64_t>>`: every logic-block key that appears as an ancestor in at least one registered edge (`MailLog::hasReaders`). Because no logic block is born after grid build, readerless leaf blocks skip staging into `StagedMailOutStore`, global `mailInterner` minting, and `MailLog` commit — clearing `mailOut` directly in `Prover::performElemPhase3` (after `hashburst_dump::dumpExit`), `ProofBarrier::finish`, and `ProofGridBuilder::prepareBatch` ([D-1188](../40_decisions.md#d-1188)).

The mail pool is never deloaded, so the pointer-valued keys and grant-order layout carry **no canonical-bytes obligation** — proof output stays content-deterministic via the downstream set-merge + the absorb's pre-fold origin sort, exactly as before ([I-103](../30_invariants.md#i-103) governs deload streams only, of which the mail log has none).

**Lifecycle.**
- **Register and select mode** (single-threaded, at `buildGrid`): every LB pre-creates its ancestor edges and zero cursors. After all LBs exist and anchor prehandling is complete, a one-time scan selects rolling mode iff every `permanentBodies` entry is active. No LB is born after this point.
- **Stage** (`fillMailOut`, unchanged): writes `body.mailOut` in phase 1 and phase 3.
- **Retire** (post-phase-3, pre-commit): rolling mode asserts every `mailIn` is empty, clears delivered blob/ref pages, resets each retained-chain head to `-1`, and resets the global `mailInterner`, while preserving routing, cursors, and cumulative producer counts. Full-history mode skips the complete step. The interner arena reuses its physical blocks, so its peak becomes the largest one-window dictionary rather than cumulative distinct strings.
- **Commit** (the cycle-end barrier): commits off-arena staged records from `StagedMailOutStore` in deterministic `bodies` order (re-interning private strings globally in canonical `Codec<Mail>` order without reloading evicted logic blocks), falling back to `mailOutPending` `claimAndLoadForWork` only for unstaged outboxes (`shared_anchor_facts` `incubatorAnchorLb` or direct barrier unit tests), then releases all staging blocks via `closeAndRelease`.
- **Pull** (`MailLog::pull` in `performElemPhase1`): for each registered ancestor, decode the `count - cursor` retained refs straight into `body.mailIn`, then advance the cumulative cursor to the ancestor's cumulative count.

**Why this is the dual of the old routing.** `buildParentChildrenMap` gave each sender its transitive descendants; `sendMail` pushed to all of them (both deleted with the push model). "Pull from every `parentMemory`-chain ancestor" reaches the identical sender→receiver set ([I-57](../30_invariants.md#i-57)). The *content* delivered to each receiver is unchanged — only the storage moved from O(descendants) copies to one.

**Dormant LBs and the fixed retention gate.** A parked induction-zero LB never runs while dormant, so its cursors stay behind. On wake (`activateZeroCondition`), its first phase-1 pull must catch up its ancestors' whole logs. Therefore any initially dormant LB fixes full-history mode for the whole execution batch. If every LB starts active, every relevant reader pulls a retained window before the post-phase-3 retirement seam; an LB that later deactivates cannot reactivate ([I-112](../30_invariants.md#i-112)). Rolling is therefore safe only for the all-active-at-build case and never switches dynamically ([I-161](../30_invariants.md#i-161)).

**`mailPeek` — the fold-free pending-mail poll (quiescent-burst skip).** `MailLog::mailPeek(recipient)` is the pull's ancestor walk WITHOUT the fold: it returns `true` the instant any registered ancestor's committed batch count exceeds the recipient's cursor for that edge (`mailHeads[A].count > mailCursor[(X, A)]`) — i.e. `pull` would deliver at least one batch — and decodes/merges nothing and advances no cursor. It is the case-B wake of the quiescent-burst skip ([D-194](../40_decisions.md#d-194)): a converged LB with pending mail must still be swept so its phase-1 pull runs. Because it reads only the never-deloaded mail pool (`mailHeads` / `mailEdges` / `mailCursor`, [I-101](../30_invariants.md#i-101)), it never forces a reload of a cold recipient and never reads residency ([I-106](../30_invariants.md#i-106)). It is evaluated single-threaded at `proveKernel`'s active-build — the same program point the pull runs at the start of phase 1 — so a cross-LB commit at iteration N wakes the recipient at the N+1 active-build, the identical iteration the reference would pull: no mail latency is added ([I-55](../30_invariants.md#i-55) preserved).

### Three behaviour-preservation rules

1. **Load-time broadcast → store once.** `broadcastTheorems` (previous-batch externals + proved-theorem rules) and the `buildGrid` startup dispatch reach *all* LBs, not just one producer's descendants. They store the seed batch once in the **root's** log (every descendant pulls it on the normal walk) and **self-inject the root's `mailIn`** directly (the root has no ancestor to pull from). Single-threaded at load, before any pull, so the batch is in place for burst 1. **Incubator batches** ([D-332](../40_decisions.md#d-332), [I-220](../30_invariants.md#i-220)): an LB strictly below the anchor LB registers no root edge, so the root's log — the in-run compacts, the theorem-origin rows, the load-time batch of theorems proved by earlier incubator batches — is read by the anchor LB alone. Positive anchor-to-anchor bridges and nested incubator-derived theorems that `anchorOnlyRule` rejects use the anchor LB's log, at load and in-run: copied source anchors exist below the anchor, so the bridge rule must meet them there. The externals batch is also stored in the anchor LB's log (`broadcastTheorems`'s `store` parameter) and self-injected there, so it still reaches the anchor LB and every LB below it. The anchor LB relays the root batches' origin rows (history only, never the statements) into its own `mailOut.exprOriginMap` at its status-3 absorb (`relaysAbsorbedHistory`), so an LB below the anchor keeps receiving the compacts' `compilation` rows and the `theorem` rows its chapters cite, one cycle later. **A discharged store** ([D-646](../40_decisions.md#d-646)) gets the batch in its log only: no self-inject and no wake. A store discharged before the between-warm-up-and-main broadcast (warm-up closed every goal) never runs again ([I-112](../30_invariants.md#i-112)), so its inbox would never drain and the rolling-history retirement's every-`mailIn`-empty assert ([I-162](../30_invariants.md#i-162)) would fire.
2. **Theorem mail is committed in its own barrier ([D-654](../40_decisions.md#d-654)).** The compact-implication drain and the `updateGlobalSingleChapter`/`updateGlobal` `"theorem"`-origin sends run *after* the commit sweep and append to the root's `mailOut` (incubator: nested compacts also to the anchor LB's). `ProofBarrier::finish` commits those two mailboxes a second time at the end of its drain window, so a theorem proved in cycle N is pulled in cycle N+1, like the per-step delta (committed at the seam it is produced, pulled next cycle). Before this change the drain mail rode the next barrier's commit, a net two-cycle delivery ([G-50](../50_gotchas.md#g-50); [G-49](../50_gotchas.md#g-49) for the contradiction-LB sensitivity to that delay).
3. **Field coverage.** `statements` + `exprOriginMap` + the per-statement flag side column (`statementFlags_`, [D-284](../40_decisions.md#d-284)) reach `mailIn`; the heap `mergeBatchInto` twin carries only the first two (heap `Mail` has no flag column — the heap `Codec<Mail>` paths emit an empty flag section and drop a decoded one, exactly like `disintegrationSignals` stays internal-channel-only). Copying the whole `Mail` would deliver `expandedImplications` cross-LB for the first time — a forbidden semantics change (Rule 8).

### Race-safety

Commits happen ONLY at the single-threaded post-join barrier, so the batch logs are frozen during the parallel phase-1 sweep. The pull does concurrent **reads** of the frozen `mailBatches` runs + `mailEdges` lists plus **one disjoint write per edge** to advance the recipient's own `mailCursor` cells (and writes its own `mailIn`), with no insert/rehash (every cursor cell pre-created) — race-free. See [I-94](../30_invariants.md#i-94).

**Statified race-safety (current).** The pull is race-free by three properties: (1) retained mail-pool pages are frozen throughout each parallel phase; retirement and commit occur only after the join; (2) every read accessor and `Codec<Mail>::deserializeInto` is pure during the pull; the global mail interner is frozen and never mints in parallel; (3) the cursor advance uses `setValueAtRelaxed`, writing only the recipient's disjoint value slot and skipping the shared dirty flag. The next retirement cannot run until all workers have finished reading the current window ([I-94](../30_invariants.md#i-94), [I-161](../30_invariants.md#i-161)).

### Detached blobs — the shared anchor facts

`MailLog::appendDetachedBlob` stores one serialized batch in the mail blob chunks without linking it into any LB's chain: no pull delivers it and no cursor counts it. `MailLog::readBlobInto` decodes such a blob into an LB's inbox by its `(chunk, start, len)` position. The shared anchor facts of an incubator batch are kept this way, one blob per fact (`SharedFact::blobChunk`, `SharedFact::blobStart`, `SharedFact::blobLen`; [`10_pipeline/09_incubator.md`](../10_pipeline/09_incubator.md), [D-868](../40_decisions.md#d-868)). `MailLog::commitBlob` is the commit of an already serialized batch; the two `commit` overloads end in it, and the anchor LB's commit calls it with what stays mail and the relay flags written into the blob (`setMailBlobStatementFlags`). A grid with detached blobs keeps full history: the rolling release would free them.

---

## Main-only gate for `Mail::statements`

`Mail::statements` is **MAIN-ONLY** by contract. Only expressions whose install validity is `"main"` are mailed; non-main expressions stay local to the deriving LB. The pre-existing companion gate on `Mail::implications` is retired with the channel itself (see [D-78](../40_decisions.md#d-78)) — implications now travel as compact `(implication<N>[…])` strings on `Mail::statements`, subject to the same gate.

Sender-side enforcement:

- **Statements (including compact implications)**: `addStatement` at `logical_block/statement_memory.hpp` (the `local` branch in `addStatement`'s body) gates on `validityName == "main"` before pushing into `memoryBlock.mailOut.statements`. The D-76 deferred-compaction drain in `proveKernel` also deposits the compact `(implication<N>[…])` form into `mailOut.statements` at `validityName == "main"` only (the queue holds main-scope implications only by the senders' gates above).
- **(Retired) Implications**: on main HEAD, `addExprToMemoryBlock`'s post-disintegration loop gated `mailOut.implications.insert` on `impValidity == "main" && allowedForMail(impStr, memoryBlock)`. The channel is removed on this branch ([D-78](../40_decisions.md#d-78)); the equivalent compact-form deposit goes through `Mail::statements`'s gate above.

Receiver-side enforcement:

- **`mailIn.statements`** absorb at `performElementaryLogicalStep` reads `validityName` from the EWV in each tuple's first element AND carries a per-element `assert(vName == "main")` as the runtime enforcement of I-26 for the statements channel. For routing-channel traffic the EWV always carries `"main"` by sender convention; the assert traps any sender that ever pushes non-main into `mailOut.statements` (it would propagate via `smashMail` into `mailIn.statements` and surface here). Non-`"main"` reaches a `Mail`-shaped absorb only through the separate `sameIterationInternalMail` drain block (in the same pre-fixpoint absorb region, `status=1`); that block has no main-only assert because revival traffic is validity-aware by design. Migrated 2026-05-07.

### The witness gate (`allowedForMail`)

Every circulating statement or compact rule is rejected if its text contains an ordinary integration name, `int_<depth>_lev_<level>_<serial>`. This applies at every depth and block level, including mixed forced/integration expressions. `force_lev_<level>_<serial>` witnesses are eligible by class, subject to the existing main-scope and routing conditions. Algebraic-name behavior is unchanged.

`logical_block/block_mail_processor.cpp` / `BlockMailProcessor::allowedForMail` is a pure lexical predicate. No ancestor-level exception, whole-expression permission store or marker permission store exists. The former container tags 21 and 22 remain retired; firing records no longer propagate transitive mail permission. Internal mail still transports local work and source replay. Proof-history rows continue to flow at their original scopes, including rows mentioning integration witnesses needed to audit an eligible conclusion.

### Flag-5 relay staging (sender side)

When a local (status-0/1) disintegration leaves an existence group without any admitted witness, `disintegrateExpr2` selects the HIGHEST such groups — an uncovered group whose enclosing group is covered, or the top compound (`selectRelayWitnesses` over the per-witness records `WitnessMetaStore` collects at the mint sites; `logical_block/statement_memory.cpp`) — and returns their instantiated compacts on `DisintProducts::relayCompacts`. `addExprToMemoryBlock` stages them (main scope only, never from a mailed status-3/5 deposit) into the per-LB `pendingRelayIter` / `pendingRelayLevels` side tables (deload tags 811..815), keyed by the compact's NameMap id with the disintegration's witness-generation stamp (min-merged) and the staging deposit's level run.

`fillMailOut` consumes the staging: a shipped delta statement found in pending-relay gets flag 5 + the generation stamp on its deposit (`Memory::setMailOutStatementFlag`); staged compacts that did not ship through the delta (unregistered nested compacts, or ones whose gate qualified later) are direct-deposited in decoded-lex order, gated by `allowedForMail`, with the staged level run, the flag, and the same per-key origin mirror the delta loop ships (`copyOriginRowsToMailOut` — the D-45 paired-origin requirement at receivers). Shipped entries erase; refused candidates stay staged and re-try next pass. See [D-284](../40_decisions.md#d-284); the receiver half is the status-5 absorb.

### Flag-6 unconditional-ordis staging (sender side)

An OR reached by existence unfolding from a conjecture premise (the conjecture-premise permission, every non-anchor premise) is marked during the publication walk (`CollectedArena::markUnconditionalOrdis`) and returned on `DisintProducts::unconditionalOrdis`. `addExprToMemoryBlock` stages each one published at `main` by a local seeding deposit into `LbMemory::pendingUnconditionalOrdis` (deload tag 906, keyed by the OR's NameMap id). `fillMailOut` sets flag 6 (`kMailStatementFlagUnconditionalOrdis`, no generation stamp) on the OR's shipped delta row and erases the staging. The receiver absorbs the row at status 3 with the conjecture-premise permission: with proof work it opens the case split without any demand and forces its cases, otherwise the OR stays passive; the carrier registers non-local and never re-stages. Flags 5 and 6 never meet on one statement ([D-528](../40_decisions.md#d-528)).

**Why the gate exists.** Hashmem rules are tied to the hypothesis stack at their install scope. A rule at `v=main_boundary_(impl24[…])` is conditional on the impl24 hypothesis being active; shipping it to another LB and reinstalling at `v=main` discards that conditionality and produces unsound rule firings. Receivers re-derive non-main rules from their own disintegration of the mailed v=main statements — yielding properly-scoped origins via `trackExpansionHistory` and properly-scoped admission via `addToHashMemory`.

**`mailOut.exprOriginMap` is NOT main-gated** — provenance entries for ALL scopes (main and non-main) flow through mail. Receivers' `body.exprOriginMap` (post-merge) carries the sender's full provenance graph at every validity it lived at, so the visualizer's `buildStack` walk can resolve cross-LB dependency chains even when the depending rule lives at a sub-scope.

**Canonicalization-dropped rows still ship their history** ([D-286](../40_decisions.md#d-286)). `cleanUpExpressions`' `filterIterations` sweep prunes statements carrying a non-canonical equivalence-class member from the local lists AND the per-step delta — and it runs earlier than `fillMailOut` in the same phase-3 `standardProcessing` call, so a statement registered and dropped within one burst would otherwise never be walked by any mail pass. Since `equality1` rewrite rows citing such a statement DO mail, the drop site calls `copyOriginRowsToMailOut` for each dropped delta row before removing it: the statement stays unmailed (the canonicalization policy is unchanged) but its origin history reaches every descendant, keeping the receiver-side citation chains closed. **A dropped merge travels as a statement** (experiment [D-544](../40_decisions.md#d-544)): a positive equality at `main` names the member it merges, so the sweep always drops it; `EqualityPropagation::shipDroppedMerge` inserts it into `mailOut.statements` with its levels row (and the from-premise bit of a forced product), under the statement channel's witness gate, so every descendant merges the same class. Without this, a receiver that cannot re-derive the cited statement — an induction-zero block that only catch-up-absorbs mail — holds a permanently dangling citation and `buildStack` asserts (the C6 Step-10 export crash).

**Or-converged branch derivations ship before the per-branch removal** ([D-311](../40_decisions.md#d-311)). `ordisMerge`'s convergence step 2 removes the converged expression from every branch scope with `removeExpressionFromMemoryBlock(state=0)`, which erases the branch rows from the per-step delta — and the cohort's last-released branch ([I-174](../30_invariants.md#i-174)) converges in the very step it derives, so that branch's `equality1` row would never be walked by any mail pass while the `or convergence` row citing it ships. Same shape as D-286, same cure: `copyOriginRowsToMailOut` for each branch derivation before the removal. Without it a descendant walking the mailed convergence row — the IncubatorGauss3 contradiction LB under `(EnumerationSet2[2,6,10])` — holds a permanently dangling citation for the last branch and `buildStack` asserts.

History note. The implications-side gate landed with [D-34](../40_decisions.md#d-34) in 2026-05-02. Pre-D-34, `logical_block/block_mail_processor.cpp` only consulted `allowedForMail` (which gates on expression shape, not validity); non-main rules shipped silently and got reinstalled at `v=main` at the receiver, with origins keyed at the sender's deeper scope. The visualizer's firing-time lookup at `(rule, "main")` found no exprOriginMap entry and asserted (`buildStack: no origin found`). The crash was latent until D-34's `ordisMerge` unblocked the FTA-rung-1 §4.1 chain and reached the contradiction LB's saved-theorem visualization.

### Additive compact-implication deposit (ASIC 0.1 prep, [D-76](../40_decisions.md#d-76))

At every site that pushes a tuple onto `mailOut.implications` (the eight `updateGlobalSingleChapter` / `updateGlobal` broadcast sites — both proven-theorem broadcast and the internal-implication-to-children path; the latter is automatic because `sendMail` / `smashMail` copy `mailOut.statements`), the prover *additionally* records that implication for deferred compaction via `recordPendingCompaction`; a single-threaded pass after `pool.join` (sorted `pendingCompactionQueue`) then compiles it to its compact `(implication<N>[...])` form via `compileImplicationToCompact` and deposits it as a `mailOut.statements` element at `validityName == "main"`, flushed per originating core via `sendMail` (compiling inline at the broadcast sites raced the global name-allocation state on the parallel contradiction path — [D-76](../40_decisions.md#d-76), [I-28](../30_invariants.md#i-28)) (consistent with the main-only `Mail::statements` contract — the implications channel is itself main-only by [I-26](../30_invariants.md#i-26), so "its respective namescope" is always `"main"` here). The existing implication tuple is left untouched — the deposit is purely additive.

Each such deposit also emits a paired `compilation` origin into `mailOut.exprOriginMap` keyed by the compact form, with the original expanded implication as the single antecedent (both at `"main"`). This origin doubles as the receiver's mandatory paired-origin record (the `mailIn.statements` absorb hard-asserts a paired origin under `trackHistory`, [D-45](../40_decisions.md#d-45); hypothesis-scope constituent deposits satisfy it with a terminal internal-only `hypothesis` origin line, [D-259](../40_decisions.md#d-259)); it is gated on `parameters.trackHistory`, mirroring the adjacent `theorem`-origin idiom.

**Antecedent body is the binary's canonical reconstruction, not the queued `original`.** `compileImplicationToCompact` dedups alpha-equivalent inputs to the same `implication<N>` name; the binary stores only the first-seen body. Citing the queued `original` as the `compilation` row's `rest[0]` can produce a string that is alpha-equivalent to but not structurally identical with the binary's stored body (specifically: the inner `>[w_i,w_j]` group's binder list paired with body args in opposite order from the binder declaration). The verifier's `check_compilation` reconstructs from the binary's `elements` and compares modulo `_normalize_with_unchangeables`; the normalizer does not try binder permutations, so non-canonical citations are rejected. The drain must therefore look up `compiledExpressions[ce::extractExpressionUniversal(compactImpl)]`, split `elements` into `(key=elements[:-1], head=elements[-1])`, and pass `this->reconstructImplicationFullBind(key, head)` as the antecedent. See [I-52](../30_invariants.md#i-52), [D-81](../40_decisions.md#d-81), [G-47](../50_gotchas.md#g-47).

Non-functional by construction: the compact statement is a fresh synthetic `(implication<N>[…])` atom absorbed at `status=3` (no disintegration), is no existing rule's premise, no goal, and is never negated, so it cannot change which theorems prove; its history line is read by a decision only through the readers [I-44](../30_invariants.md#i-44) lists. It is preparatory for ASIC 0.1. The new tag is validated by `check_compilation` (see [`08_proof_tags.md`](08_proof_tags.md#compilation) / [`../10_pipeline/08_verifier.md`](../10_pipeline/08_verifier.md)).

**Level set on the compact-form deposit MUST be empty.** The `pair<ExpressionWithValidity, std::set<int>>` inserted into `mailOut.statements` by the deferred-compaction drain has to carry `std::set<int>` (empty) for the level component, exactly as every retired `mailOut.implications.insert` site did. The receiver's `addExprToMemoryBlock(..., status=3, levels=<from mail>,...)` forwards this set into the level run of the recovered rule's join record data via `addToHashMemory`, and at every subsequent firing the rule contributes its installation levels into the derived-statement union (see [`02_glossary.md::levels`](../02_glossary.md#levels) and [`02_hash_engine.md::Fire = emit`](02_hash_engine.md#the-match-fire-cycle)). A non-empty deposited set silently pollutes every derivation that ever fires against the recovered rule — the rule fires, the head is derived, the goal still closes, but the `allLevelsInvolved` registration verdict refuses the promotion because `levels.size > memoryBlock.level + 1`. This swallowed 345 incube theorems before [D-77](../40_decisions.md#d-77) fixed the drain. See [I-51](../30_invariants.md#i-51) and [G-46](../50_gotchas.md#g-46).

---

## Hashburst mail-deposit honors ref's Site F dedup for statements, never for history

**Current state ([I-56](../30_invariants.md#i-56), [D-652](../40_decisions.md#d-652)).** The producer `HashRuleEvaluator::fireRuleRecord` (`inference/hash_rule_evaluator.cpp`) marks each head firing `alreadyKnown` when the Site F scan finds the head known at the hit's scope or an ancestor. `HashRuleEvaluator::applyFiringRecords` then deposits, for every firing, the history line into `sameIterationInternalMail`'s `exprOriginMap`, within the per-key cap; the statement and the disintegration signal only when the head is not known. A known fact's later derivations are therefore part of its history. In a batch that is no incubator and no compressor batch the join records no binding whose head the block already knows in raw form at the head's scope or an ancestor (`join_drop_known_heads`, `FiringPremises::dropKnownHead`), except the heads `HashRuleEvaluator::knownHeadKept` keeps (an induction-hypothesis head, a gated OR copy's firing, a head that ends the block's burst), so such a later derivation writes no history line ([D-903](../40_decisions.md#d-903)); the incubators skip a head known at `main` (`join_skip_known_heads`, [D-872](../40_decisions.md#d-872)). The rest of this section is the 2026-05-25 record of why the gate once suppressed the history line too: under the backtracking chapter walker, every extra line multiplied the search; the bottom-up chapter walk ([I-365](../30_invariants.md#i-365)) reads each line once.

The follow-up consolidation (commit 17) rewired the hashburst rule-firing site at `memory.cpp::checkLocalEncodedMemoryStatic` to deposit derived statements + their history lines to `sameIterationInternalMail` directly, instead of calling `addExprToMemoryBlock` (which used to be the path on ref). The motivation was the "single mailOut writer policy" — `fillMailOut` becomes the sole writer to outbound mail by draining the internal mail channel post-burst.

The unintended consequence: `addExprToMemoryBlock`'s Site F early-return at function entry (`logical_block/statement_memory.cpp::4141-4145` in ref) — which suppresses BOTH the statement insert AND any new origin write when the head is already known at any ancestor scope — is bypassed by the mail-deposit path. `addOrigin(sameIterationInternalMail.exprOriginMap, …)` only dedupes on (key, ENTIRE-origin-tuple), so every distinct (rule, premise) firing for the same head lands as a separate origin line. Over five iterations, common atoms like `(in[*,1])` hit the 30-origin cap; `(=[*,*])` atoms reach 21+; the rest is exponential `buildStack` candidate exploration at chapter export.

The fix lifts ref's Site F check into the mail-deposit site, gating both writes on the same ancestor-scope `intKnownStatements` scan that ref runs at `addExprToMemoryBlock` entry:

```cpp
bool alreadyKnown = false;
if (!parameters.compressor_mode) {
    const int16_t origId = memoryBlock.nameMap.encode(rplExpr2);
    const int16_t valId  = memoryBlock.nameMap.encode(expressionListValidityName);
    for (int16_t anc : memoryBlock.nameMap.ancestorsOf[valId]) {
        if (memoryBlock.intKnownStatements.count(packStatementKey(origId, anc))) {
            alreadyKnown = true;
            break;
        }
    }
}
if (!alreadyKnown) {
    /* existing sameIterationInternalMail.statements.insert + addOrigin block */
}
```

Compressor mode keeps multiples — same `!compressor_mode` carve-out ref uses.

**Companion fixes (across commits in 2026-05-25 — "runs through 5 iterations" milestone and the subsequent Peano-main fix).** Four smaller pieces carry the documentation-only chain that the delta loop alone misses:

1. `trackExpansionHistory` (in `disintegrateExprCore2`) — paired `mailOut.exprOriginMap` writes at both the expansion-origin and disintegration-origin sites in `logical_block/disintegration_processor.cpp::disintegrateExprCore2`. Ships expansion-conjunction histories so the chain in receivers' `exprOriginMap` is complete after one mail round.
2. LB-creation paired writes at the three `addExprToMemoryBlock(... task formulation...)` sites in `recordTheoremSeeding` (chain-walk LB, reformulated-contradiction LB, standard-contradiction LB), each in the recorded seed task of the block it creates ([D-650](../40_decisions.md#d-650)). Pushes each LB's own task-formulation origin into its `mailOut` at LB creation time so the buildGrid dispatch carries them.
3. `buildGrid` runs `sendMail` over `permanentBodies` before the existing `smashMail(boxes)` — dispatches the LB-creation paired writes into the per-core mailbox slots so `smashMail` has content to drain into descendants' `mailIn` before step 1 begins.
4. `prepareIntegrationCore2` paired writes at all seven local `mb.exprOriginMap` addOrigin sites in `logical_block/integration_processor.hpp::prepareIntegrationCore2` — Case A `implication-expansion` + `premise-element`, Case OR `or-branch-goal` + `or-branch-assumption`, Case B `expansion-integration` + `iiv` + `iivHash`. Ships the integration-instruction-related documentation rows so descendant LBs that fire the integration rule via hashburst (and cite the integration-instruction string as origin dep) have the key entry available in their own `exprOriginMap` for `buildStack`'s chain walk at chapter export. Restoration of this set fixed the `(>[pi_lev_0_1](in[pi_lev_0_1,u_1])(>[](in2[pi_lev_0_1,u_6,u_3])(existence2[u_1,u_6,u_3])))` `buildStack` crash on Peano main. See [D-91](../40_decisions.md#d-91).

The big conjunction example below — the canonical `expansion of (NaturalNumbers[1,2,3,4,5])` documentation-only entry — is addressed by item 1 (the paired write at the expansion-origin site in `trackExpansionHistory`).

---

### Documentation-only chain example

The canonical case is the big conjunction produced by `expansion` of a compact form like `(NaturalNumbers[1,2,3,4,5])`:

```text
(NaturalNumbers[1,2,3,4,5])
  expansion →  (&(&(&…(in[2,1])(fXY[3,1,1]))(implication4[1,2,3])…(implication17[1,3,5,4])))
                  | disintegration ⇣ (one per element)
                  ├─ (in[2,1])
                  ├─ (fXY[3,1,1])
                  ├─ (implication4[1,2,3])
                  ├─ …
                  └─ (implication17[1,3,5,4])
```

The compact `NaturalNumbers[…]` and the disintegration products (`(in[2,1])`, `(implication4[1,2,3])`, …) are real statements: they enter `intEncodedStatements` + `intLocalEncodedStatementsDelta` and are shipped by the delta loop. The big conjunction is *not* a statement — `disintegrateExprCore2`'s `trackExpansionHistory` lambda only records `expansion | (NaturalNumbers[…])` in `exprOriginMap` and `disintegration | <conjunction>` in each child's origin. The conjunction is referenced as a dep by every child but never added to any delta channel.

If the conjunction's expansion-origin line is **not** shipped to children, `buildStack` (chapter export, `proof/proof_reconstructor.cpp::buildStack`) walks bottom-up from each child, follows the disintegration dep to the conjunction, looks it up in the child's `exprOriginMap`, finds no entry, and asserts. This bit on 2026-05-25: both `__contradiction__(=[2,6])` (the diagnostic-trap target) and `__contradiction__(in2[10,10,3])` (the actual crash site) had every atomic disintegration product in `intEncodedStatements` + an origin entry citing the conjunction, but zero entries for the conjunction itself.

> **Historical — retired 2026-05-25 (see [D-92](../40_decisions.md#d-92)).** The transitive walk described below was the first attempt and is no longer in the code: `shipExprHistoryTransitively` is an empty stub whose former body is kept under `#if 0` as the record. The current shipment contract is the delta loop plus the sanctioned direct writers listed in [I-64](../30_invariants.md#i-64) — ship-before-drop at every delta-dropping site ([D-286](../40_decisions.md#d-286), [D-311](../40_decisions.md#d-311)).

**The shipment contract — transitive walk in `fillMailOut` (historical).** For each delta entry that fillMailOut ships, the function (a) writes the entry's own origin lines to `mailOut.exprOriginMap`, and (b) walks every dep referenced by those origins via `shipExprHistoryTransitively`. The walk is recursive:

```text
shipExprHistoryTransitively(dep):
    if dep already in mailOut.exprOriginMap:  return        # done — also breaks cycles
    if dep not in this LB's exprOriginMap:
        # Ancestor-only deps (e.g. child contradiction LB's anchor-handling
        # cites the original anchor whose task-formulation lives in the
        # parent AnchorIncubator LB): the ancestor's own fillMailOut ships
        # the entry to all its descendants — a superset of this LB's
        # descendants — so re-shipping is redundant.
        for each ancestor LB on chain to root:
            if dep in ancestor.exprOriginMap:  return       # ancestor will ship
        assert                                              # bug — Rule 19
    ship every origin line of dep
    for each sub-dep of each shipped origin:
        shipExprHistoryTransitively(sub-dep)
```

The early-return on "already in mailOut" is the dedup mechanism — each documentation-only key walks exactly once per `fillMailOut` call regardless of how many delta entries cite it. The mid-step `addOrigin(mailOut, dep, …)` runs *before* the recursive sub-dep calls, so a cycle (dep → … → dep) hits the early return on its second visit. The assert is per Rule 19: a dep cited by a shipped origin must have its own entry in the LB's `exprOriginMap` — silent skip would re-create the symptom this fix exists to remove.

**Coverage.** The walk picks up every link in the chapter chain that lives only in `exprOriginMap`, including multiple levels of nested expansion (e.g. `AnchorIncubator` → anchor-level conjunction → contains `NaturalNumbers` → expands into NaturalNumbers conjunction → disintegrates into atomic facts). Each level's expansion-conjunction is reached transitively from the atomic-fact delta entry that cited it.

**Cost.** Bounded by the visited set (the mailOut-presence check). Worst case the walk visits every key in `exprOriginMap` once per `fillMailOut` call. For the IncubatorPeano 5-iter run, the contradiction LB's `exprOriginMap` has ~4 000 entries; the walk's runtime contribution is in the noise vs the hashburst fixpoint itself.

**Why not a separate `localExprOriginDelta`.** An alternative is a sister-delta tracking new `exprOriginMap` keys per step, paralleling `intLocalEncodedStatementsDelta`. This would let fillMailOut iterate both deltas without recursion. Rejected because it adds bookkeeping at every `addOrigin(memoryBlock.exprOriginMap, …)` site (~30 call sites) for no behavioural improvement — the transitive walk reaches the same set of keys for free, and is local to `fillMailOut`.

See [I-56](../30_invariants.md#i-56) and [D-92](../40_decisions.md#d-92).

---

## Proven-theorem rule delivery — receiver-local head materialisation, and the residual one PK of latency on this branch (G-48)

Once a theorem `(>[bound](Anchor[bound])head)` is proved (typically by a contradiction LB's discharge calling `updateGlobalSingleChapter`), the prover does **not** emit `head` as a statement at the proving site. What is broadcast is the **rule** — the full implication — and it reaches every receiver whose hashMemory the rule belongs in. Each receiver then **materialises the head locally** at its own hashburst by firing the rule against its in-scope antecedents. There is no "head-as-statement" mail mechanism — `head` only ever enters a receiver as the local derivation of `addExprToMemoryBlockKernel` (`status=0/1`, `isLocal=true`).

### Reference path *(historical — the push-model flow this comparison was written against; `sendMail` / `buildParentChildrenMap` / the per-core mailboxes are all deleted)*

1. **Rule broadcast (proving LB's PK).** The proving LB calls `TheoremPublisher::updateGlobalSingleChapter(theorem, coreId)` (`proof/theorem_publisher.cpp::updateGlobalSingleChapter`). After disintegrating `(chain, head)` and doing a local `addStatement(head, *memoryBlockR, false, …)` at the chain-resolved ancestor (book-keeping; `local=false` so no mail emission), the function pushes the implication tuple onto `mailOut.implications` and calls `sendMail(this->body, mailOut, …)`. `sendMail` looks up `this->body` in the routing index; `buildParentChildrenMap` (`logical_block/statement_memory.hpp::buildParentChildrenMap`) computes the **transitive descendants** of each LB, so the entry for `this->body` covers every reachable LB in the grid. The tuple lands in every descendant's per-core mailbox slot.
2. **Receiver-side absorb (each descendant's next PK, pre-hashburst).** Every LB whose `mailIn.implications` received the tuple absorbs it at the top of its burst by calling `addToHashMemory(chain, head, …, "implication", true, orImpl, "main")`. The rule is now in the receiver's own `overallHashMemory`.
3. **Head materialised by receiver's hashburst (same PK as absorb).** The hashburst fires the new rule because the antecedent `(Anchor[..])` is in scope by anchor inheritance. The head reaches `addExprToMemoryBlockKernel` with `status=0/1` → `isLocal=true` → `addNegatedEquality`/`addEquality`/etc. with `local=true`. The local branch inserts into both `intLocalEncodedStatementsDelta` AND `memoryBlock.mailOut.statements` at `validityName == "main"` (`logical_block/equivalence_processor.cpp::addEquality`, `addNegatedEquality`).
4. **Side-effect: the head also reaches the receiver's children via regular sends.** Each receiver's `sendMail(receiver, receiver.mailOut, …)` at end of that PK delivers the locally-derived raw `head` to the receiver's own children. So a deeper-tree descendant gets `head` *twice* — once via its own rule-fire at the same PK, and once via its parent's `mailOut.statements` at the next PK. The first delivery is the load-bearing one for discharge.

For `__contradiction__(=[7,10])` under `(AnchorIncubator[..])` on ref's burst 3, this is exactly what fires: the implication tuple for `head=!(=[2,6])` arrives in its `mailIn.implications`; its own hashburst at burst 3 absorbs the rule and fires it locally; `!(=[2,6])` lands in its `intEncodedStatements`; the assumed `(=[7,10])` propagates `7↔10` across the existence/typing chain to produce `(=[2,6])` somewhere; X∧¬X reached; the `primedForContradiction` discharge sets `isActive = false` by end of burst 3.

### deltas — one PK of residual latency

The branch deletes `Mail::implications`. The rule no longer travels as the inline implication tuple. The proving LB pushes the original implication string onto the deferred-compaction queue via `recordPendingCompaction` ([D-76](../40_decisions.md#d-76)); a single-threaded drain after `pool.join` (still inside the proving PK) compiles the compact form and deposits `(implication<N>[…])` into `mailOut.statements`. The drain runs after the parallel workers, but the mailbox slots fill late enough that the next `smashMail` consolidation lands the compact form in receivers' `mailIn.statements` **one PK later** than the inline implication tuple would have arrived on main HEAD. On the reshuffle data, `(implication46[])` arrives at the contradiction LB's burst 4 `mailIn.statements`; on ref the equivalent tuple arrived at burst 3 `mailIn.implications`. This one PK of latency is unavoidable as long as compact-form compilation is deferred for I-28 safety.

The receiver-side absorb runs **pre-fixpoint** on this branch (post-fixpoint experiment was reverted on 2026-05-20 — see [D-79](../40_decisions.md#d-79)). So once the compact form arrives at the receiver's `mailIn.statements` at burst K, it is absorbed at the top of burst K via `addExprToMemoryBlock(... status=3,...)`, disintegrated back into `(chain, head, …)`, and installed (hash memories and join rule records) before the burst's Phase 2 join runs. The rule then fires in the same burst K's hashburst — no additional PK of latency from the absorb position itself.

For `__contradiction__(=[7,10])` on the reshuffle: `(implication46[])` arrives at burst 4 mailIn.statements, pre-fixpoint absorb at burst 4 recovers `!(=[2,6])` as a rule, burst 4 hashburst fires it locally, the LB discharges by end of burst 4. The Peano-incube nameMap overflow at burst 5 (which existed when the absorb was post-fixpoint) is gone with this branch state. The remaining one PK of delay vs ref (burst 4 discharge here vs burst 3 on ref) is acceptable for Peano-incube; whether it stays acceptable at FTA scale is open.

The user's design intent (Generative Logic, 2026-05-20): the head is materialised **only** by local rule-firing in each receiver's own hashburst; there is no separate "head-as-statement" delivery to add. The fix landed for the two-PK-latency case is the absorb-position revert; the residual one PK from the D-76 deferred broadcast is a separate decision and a separate fix if it bites at FTA.

**Current state.** Under the pull model the residual cycle came from the barrier order: the commit sweep ran before the theorem drains and the compaction drain, so their mail waited for the next barrier and a theorem proved in cycle N reached the other blocks in cycle N+2. [D-654](../40_decisions.md#d-654) commits the root's (and the incubator anchor LB's) mailbox again after those drains, so the compact is pulled in cycle N+1; compilation stays single-threaded after the join.

---

## Who receives what

The delivery rules depend on scope and channel:

- **`mailOut.statements`** — main-only by contract (see above). Committed once to the sender's `MailLog` log at the cycle-end barrier; **pulled** by every descendant (each walks its own `parentMemory` chain). Each recipient adds the statement to its own `wholeExpressions` and runs the usual admission logic. Compact-form implications travel here too. In incubator mode the root's log has a single reader, the anchor LB ([I-220](../30_invariants.md#i-220)).
- **(Retired) `mailOut.implications`** — channel deleted on this branch ([D-78](../40_decisions.md#d-78)). The compact-form deposit on `mailOut.statements` is the sole carrier for implication content.
- **`mailOut.exprOriginMap`** — carries entries for ALL scopes per the [`logical_block/disintegration_processor.cpp`](../../../GL_Quick_VS/GL_Quick/src/logical_block/disintegration_processor.cpp), `DisintegrationProcessor::disintegrateExprCoreView` and its `trackExpansionHistory` invariant. Propagates along the same routing paths as statements/implications and merges into the recipient's `exprOriginMap` at the same keys.
- **Statements at non-main scopes** never enter `mailOut`. They stay local to the deriving LB. If a sibling/child needs the same fact, it re-derives via its own disintegration of the mailed v=main statements.

Under the pull model the routing backbone is the receiver's `parentMemory`-chain walk in `MailLog::pull`, not a precomputed descendant map. `buildParentChildrenMap` survived the push model's deletion for a while as a vestige (its product was threaded through the compressor and CE-filter call shapes but never read) and is now deleted outright (2026-07-03, with `indexCE` and the `ParentChildrenMap` alias); its transitive-descendants set was the exact inverse of the ancestor walk, which is why delivery was unchanged when the pull model replaced it.

The routing constraint is normative: see [I-57](../30_invariants.md#i-57). Every expression that lands in an LB's `mailIn` was authored by one of that LB's direct `parentMemory`-chain ancestors. A debugger looking for the producer of a malformed mail item can therefore enumerate exactly the ancestor chain — no sibling-subtree search needed.

---

## Per-core mailboxes *(historical — deleted with the push model)*

The push model gave each recipient one mailbox slot per worker core (`boxes` = `PerCoreMailboxes`, `unordered_map<Memory*, vector<Mail>>`, built by `buildPerCoreMailboxes`), so a worker could write its slot lock-free during the parallel phase; `smashMail` then consolidated the slots into each recipient's `mailIn` after the join. **The pull model removes all of this** — there is no outbound copy to a recipient, so no per-core slot and no consolidation. Worker threads still run `proveKernel`'s phases over the shared `bodies` vector (`logicalCores` threads, `next.fetch_add(1)` dispatch); the parallel-phase race-safety now rests on the commit-at-seam / read-frozen-logs discipline ([I-94](../30_invariants.md#i-94)) rather than per-core slots. The non-determinism investigation that produced [D-39](../40_decisions.md#d-39) (a worker walking into another LB's `exprOriginMap`) is still addressed by the deferred-action collector pattern below.

---

## Integration-revival channel

`sameIterationInternalMail` is the second inbox introduced with the `rejectedMapIntegration` mechanism ([D-19](../40_decisions.md#d-19)). It exists so that integration-side rejection recovery does not have to route through the grid-broadcast `mailOut → smashMail → mailIn` pipeline.

**Producers.**

- `applyEquivalenceClassToRejectedMapIntegration` — on an equivalence-class rewrite that produces a marker-form matching an existing `admissionMapIntegration` or `admissionSetIntegration` entry, emits the rewritten concrete constituent + siblings to `sameIterationInternalMail` (`emitIntegrationRevivalToInternalMailIn` retired in Exp 1).
- `revisitRejectedIntegration2` — fired at `admissionMapIntegration` insert (`logical_block/rejected_source_replay.cpp`, with u_-strip on the key) and at `admissionSetIntegration` insert (`logical_block/rejected_source_replay.cpp`, key already bare). Emits any matching `rejectedMapIntegration` entries.

**Consumers.** The hashburst entry absorbs `sameIterationInternalMail` at the top, immediately before the legacy `mailIn` absorb, with `status=1` (full disintegration pipeline — unlike legacy `mailIn` whose `status=3` disintegration is shape-gated to compact implications, negated compact existences, and positive compiled ORs whose recipient satisfies `hasOrProofWork`; see [D-19](../40_decisions.md#d-19) rationale and [D-225](../40_decisions.md#d-225)).

**Lifecycle asymmetry.** Legacy `mailIn` is cleared at the end of each hashburst (`logical_block/statement_memory.hpp`) — inserts come from between-cycle routing. `sameIterationInternalMail` is cleared at the **top** of each hashburst, immediately after absorb, because its inserts happen *during* cycle body (from eq-class rewrites and admission-key revisits triggered inside `addStatement`). See [I-21](../30_invariants.md#i-21).

**Scope.** As of 2026-05-07 ([D-53](../40_decisions.md#d-53) unification, renumbered from main's D-46), `Mail::statements` is `set<pair<ExpressionWithValidity, levels>>` carrying scope per element, and the integration-revival channel `Memory::sameIterationInternalMail` uses the same struct. `mailOut.statements.insert` is still gated on `validityName == "main"` at the routing senders (so the EWV always carries the literal `"main"` for routing traffic), and the receiver absorb reads `validityName` from the EWV. `sameIterationInternalMail` senders push EWVs with the actual revival scope (typically non-main; e.g. Branch A inside an OR integration). The two channels are now distinguished only by lifecycle (top-of-burst vs end-of-burst absorb, [I-21](../30_invariants.md#i-21)) and absorb status (`status=1` vs `status=3`) — not by struct type. The standalone `struct InternalMail` was deleted.

---

## The parallel-smashMail episode *(historical — smashMail deleted)*

`smashMail` is gone, so the old caution against parallelising its drain is moot. The lesson it taught is exactly what the pull model adopts: a single-threaded **commit barrier** at the cycle-end seam plus per-LB pulls — the "explicit commit barriers" the RT campaign had flagged as the sound alternative to a parallel drain.

---

## Class-level deferred-action collectors

Mail (now the pull model — each LB's log, pulled by its descendants) is the right channel for **descendant-direction** cycle communication: a statement or origin entry produced by one LB and consumed by the LBs that pull from it (its descendants). It is not the right channel for **ancestor-direction** writes from a descendant LB — a descendant's ancestors do not pull from it. Forcing ancestor writes through mail would require a separate upward channel.

The codebase's accepted pattern for ancestor-direction effects is the **class-level deferred-action collector**: a `std::vector<…>` field on `Prover` (not on `Memory`), guarded by a `std::mutex`, drained inside `proveKernel` after `pool.join` (single-threaded), in sorted order. Each entry typically holds `(emitter LB pointer, payload)`; the drain walks `emitter->parentMemory` and applies the payload to ancestors directly — race-free because no worker threads remain.

Existing collectors:

| Collector | Mutex | Producer | Drain action |
|---|---|---|---|
| `inductionMemoryBlocks` | `inductionMemoryBlocksMutex` | `addStatement` `isPartOfRecursion` branch ([`proof/proof_barrier.cpp`](../../../GL_Quick_VS/GL_Quick/src/proof/proof_barrier.cpp)) | `activateZeroCondition` (touches the parent's `SimpleMapStore` edges) |
| `deferredAncestorAdmissions` | `deferredAncestorAdmissionsMutex` | `updateAdmissionMap3`'s strict-ancestor admission seed, staged when `g_inParallelWorkerPhase` ([`logical_block/admission_memory.cpp`](../../../GL_Quick_VS/GL_Quick/src/logical_block/admission_memory.cpp)) | `drainDeferredAncestorAdmissions` — replays `updateAdmissionMap` on the pre-resolved ancestor ([D-187](../40_decisions.md)) |
| `updateGlobalTuples` | `updateGlobalMutex` | `updateGlobal` calls from worker threads | apply to global theorem registry |
| `updateGlobalSingleChapterTuples` | `updateGlobalSingleChapterMutex` | `dischargeToBeProved` (non-recursion-proven) **and** `dischargeContradiction` (incubator branch) — both enqueue rather than call `updateGlobalSingleChapter` inline ([D-145](../40_decisions.md#d-145)) | direct theorem emission |

Drain block lives in `proveKernel` after `pool.join` ([`logical_block/var_type_table.hpp`](../../../GL_Quick_VS/GL_Quick/src/logical_block/var_type_table.hpp)). Sort key per collector is chosen so that arrival-order variation across worker threads cannot affect the drain output. See [I-28](../30_invariants.md#i-28) for the rule, [D-39](../40_decisions.md#d-39) for the worked example.

The former `pendingAncestorOrigins` collector — the [D-39](../40_decisions.md#d-39) deferred ancestor-origin queue, which walked `emitter->parentMemory` and wrote `addOrigin(ancestor->exprOriginMap, …)` into every ancestor — was **retired by [D-51](../40_decisions.md#d-51)**, which localised the contradiction record to the `__contradiction__` LB (mail flows parent → children only); its struct, field, mutex, and drain loop are all gone.

---

### OR convergence during absorption

The input and output internal channels of `standardProcessing` have distinct lifetimes. An absorption-time `ordisMerge` deposit uses that call's `internalMailOut`, supplied through the central deposit door, for both the parent statement and its convergence history. Otherwise a newly appended input row would lie outside the consumed snapshot and disappear at the input clear. Pre-burst output is same-iteration; post-burst output is next-iteration. Convergence outside absorption retains its existing same-iteration destination. See [D-353](../40_decisions.md#d-353).

## Weaknesses

### Known & tracked

- **Statification-phase concurrency (RESOLVED).** `MailLog` is race-free without a lock: retained pages are frozen during parallel pulls; retirement and commit are single-threaded after the join; the global mail interner is frozen during pulls; and `setValueAtRelaxed` advances disjoint cursor cells without a shared dirty write.
- **The externalStatements leak (FIX PENDING).** Mail arrivals are never equivalence-class-canonicalized at the door: the absorb drain's `status == 3` external-mail staging pushes each mailed statement verbatim into `intExternalStatements` ("raw mailIn expressions 1:1"), which `performElem2`'s join reads directly as mail rows — so a non-canonical class member mailed from an ancestor participates in the hashburst for its arrival burst, bypassing the registry's one-representative collapse (the parallel `addStatement` registry offer IS class-filtered, including the C6-era swallow-without-substitute eqfilter gap — two faces of the same missing door-side canonicalization). Full write-up, evidence, and the agreed fix direction: `docs/fta_ladder/C_RT_investigation.md`, section "The externalStatements leak".

### Suspected fragility

- **Per-cycle broadcast STORAGE cost — fixed.** The push model copied every main-scope emission into every descendant's `mailIn` (O(grid-size) stored copies per emission), the FTA-scale bottleneck. The pull model stores each emission once in the producer's log; this weakness is resolved (the point of [D-137](../40_decisions.md#d-137)).
- **Empty-batch skip relies on `mailOut` emptiness.** The commit barrier skips an LB whose `mailOut` is empty (to avoid empty batches). This is correct only because the sole writers of a non-root LB's `mailOut` are `fillMailOut` (per-step delta). A future writer that put content into a non-root LB's `mailOut` outside `fillMailOut` would still be committed (non-empty → committed), but the assumption is worth stating.
- **Over-pull to all descendants.** A proven rule is available to every descendant (each pulls the root's log), not just those that need it — memory traded for simplicity, as before. Resolved for incubator batches by [D-332](../40_decisions.md#d-332) (the root's log reaches only the anchor LB); still the case for the main batches.
- **Origin-map merge.** Merging an ancestor batch's `exprOriginMap` into the recipient's `mailIn` (then into `body.exprOriginMap`) must preserve per-expression unique-dependency semantics. A duplicate-key handling bug would produce either lost origins (verifier fails on `origin` check) or bloated origin maps (verifier passes but slowly). `mergeBatchInto`'s `std::find` dedup mirrors the old `smashMail` merge.
- **Mail-payload history-record order is not pinned (open, user-accepted 2026-06-10).** A dump-on A/B against main head from the same starting disk state — Gauss-induction-LB trap, 56 dump blocks, 227 MB traces — showed the identical line multiset but FOUR lines swapped, all inside `-- mailIn.exprOriginMap`: the same two history records for one statement (an `implication` origin and a `disintegration` origin) shipped in opposite order in 2 blocks. Every artifact (theorems, raw + processed chapters, verifier output, hash-burst lines) and every receiver-side `exprOriginMap` section stayed byte-identical — `addOrigin`'s dedup absorbs the merge-order difference. Root cause not identified: all membership gates migrated by [D-128](../40_decisions.md#d-128) are set-equal by construction, so the suspect is a subtler interaction in `fillMailOut`'s per-key shipping order. Evidence preserved in  / `hashburst_gauss_main.txt` (local). If this resurfaces: retarget the dump at the parent LB (`(in2[9,10,3])` chain) and diff its `mailOut` population at the source.

### Not exercised by tests

- **Cycle-boundary invariant.** No test explicitly asserts "a statement emitted in cycle N is NOT visible in cycle N to a non-emitting LB". The invariant is upheld by construction (LBs don't read each other's state intra-cycle), but a refactor that introduced shared state would violate it silently.
- **Pull order across ancestors.** `MailLog::pull` iterates the recipient's ancestors in `cursor` (`unordered_map`) order, so the order origins land in `mailIn.exprOriginMap` is unspecified. This is washed out downstream: statements merge set-wise, and the absorb sorts each origin vector before the capped `addOrigin` fold, so the persistent `exprOriginMap` is order-independent. The determinism anchor is that pre-fold sort, not the pull order.

---

## Open questions

*(OPEN-21 / OPEN-22 below describe the retired push carrier — `buildPerCoreMailboxes` and `smashMail`, both deleted. Kept as historical record of the design they resolved.)*

- **OPEN-21 — RESOLVED (push model, now retired).** `buildPerCoreMailboxes` iterated `index` to give each recipient `std::vector<Mail>(logicalCores)` slots, so a worker wrote its own slot lock-free during the parallel phase; `smashMail` consolidated the per-core slots into each recipient's `mailIn` after the join. The pull model replaces this with one log per LB + per-LB pulls (no per-core slots).
- **OPEN-22 — RESOLVED (push model, now retired).** `smashMail`'s drain was deterministic by recipient `exprKey` sort + set-based intra-recipient merge. The pull model's determinism instead rests on set-based statement merge + the absorb's pre-fold origin sort (see Weaknesses → *Pull order across ancestors*).

---

## See also

- [`mail_log.hpp`](../../../GL_Quick_VS/GL_Quick/src/mail_log.hpp) — the `MailLog` containers and `registerLb` / `commit` / `pull` / `retireDeliveredBatches` lifecycle.
- [`40_decisions.md#d-137`](../40_decisions.md#d-137) — the pull-model decision.
- [`30_invariants.md#i-94`](../30_invariants.md#i-94) — the commit-at-seam / frozen-logs race-safety rule.
- [`20_core_concepts/01_logic_blocks.md`](01_logic_blocks.md) — the LB; `mailIn`/`mailOut` are now per-LB staging.
- [`10_pipeline/04_prover.md`](../10_pipeline/04_prover.md) — the cycle-driver `prove`.
- — RT campaign roadmap including mail redesign considerations.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
