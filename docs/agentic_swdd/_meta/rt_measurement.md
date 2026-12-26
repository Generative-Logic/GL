<!--
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-->

<!-- GL-AGENT-BANNER -->
> **Agent-oriented documentation.** This document is written for AI agents working with the GL codebase. Human readers: see the [paper](https://arxiv.org/abs/2508.00017) and the [README](../../../README.md). The document is intentionally dense, cross-linked, and weakness-explicit — agents thrive on that, humans usually don't.


# Runtime measurement infrastructure for prover phases `[DRAFT]`

> Status: Living. Permanent, compile-time-gated instrumentation layer for
> diagnosing pathological logical blocks (LBs) whose single hash burst
> never finishes. Source-of-truth design document — every claim here
> should match the code in `src/infra/rt_tracker.hpp` / `src/infra/rt_tracker.cpp` and the
> `RT_SCOPE` call sites inside `performElemPhase1`, `performElem2`, the finalize
> `performElemPhase2` and `performElemPhase3`.

---

## Purpose

Some LBs spend effectively forever inside a single hash burst — one call of
`prover.cpp` / `Prover::performElemPhase3` (or a call in either earlier phase). We cannot
wait for the call to return to find out which LB is the offender and where
inside it the time goes. The infrastructure here lets a human, while the
run is still in progress, `ls .rt/` and immediately see (a) the list of
pathological LBs, and (b) for each of them a per-section timing table that
attributes the elapsed time to phases of `performElemPhase1`, `performElem2`,
the finalize `performElemPhase2` and `performElemPhase3`.

Two design choices come from that purpose:

- **Online refresh.** The per-LB file is rewritten in place every time a
 measurement boundary is crossed, so the table shown on disk always
 reflects the current state of the still-running call. The rewrite uses
 write-to-tmp + `std::filesystem::rename` so no reader ever sees a
 partially-written file.
- **Per-call snapshots.** Each logical-block snapshot describes **one** call of
`performElemPhase1`, `performElem2`, `performElemPhase2` or `performElemPhase3`. A later call of the
same LB overwrites that snapshot. Separately, the cross-burst aggregate retains
exclusive section times across calls and workers, including calls too short to
produce a snapshot; its worker-seconds are distinct from phase-barrier wall time.

The non-goal is production telemetry. The infrastructure is gated by a compile-time macro. Its current setting and
threshold are recorded below; when disabled it compiles to zero instructions.

---

## Measurement hygiene — the sacred dump

A runtime measurement is taken with the hashburst dump targeted at nothing:
`isTargetLB` names an impossible innermost key (e.g. `__no_dump_target__`,
full-chain shape kept), so no LB matches and 0 GB is written. A dumped
block's phase 1 and phase 3 carry the dump I/O (measured 2026-09-11:
~70 s on the 9.6 GB D2 dividend-block trace, ~10 s on a 1.9 GB trace),
which contaminates both the `[RT-LB]` rows of that block and the batch's
`Runtime prover`. A diagnosis run that needs the trace is a separate run
and never the RT reference (AGENTS.md Rule 14).

Follow the [runtime investigation playbook](rt_investigation_playbook.md) for reference selection, crash diagnosis, slowest-block selection and the approval boundary for fixes.

## Compile-time gate and tunables

The switch and `RTMeasurementParameters` entries live in
[`parameters.hpp`](../../../GL_Quick_VS/GL_Quick/src/parameters.hpp) so they are
selected at compile time. Releases ship the layer off; a runtime investigation
switches it on (`1`). `main` carries `1` (a runtime campaign left it on;
release preparation sets `0`). The checked-in trigger is `360000` seconds, so no
per-call `.rt/<chain>.log` snapshot is written: the aggregate and
`.rt/burst_phases.log` carry the measurements. Lower the trigger only to watch one long call live (see
*Probing with a low trigger* below).

```cpp
#define RT_MEASUREMENT 0                                  // master gate
static constexpr int RT_TIME_TRIGGER_SECONDS = 360000;  // dump threshold (per-call snapshots effectively off)
static constexpr int RT_MIN_PERCENTAGE       = 0;         // table filter (0 = every row)
static constexpr int RT_MAX_SECTIONS         = 4096;      // per-call row storage (heap block per tracker)
```

| Symbol | Type | Current setting | What it controls |
|---|---|---|---|
| `RT_MEASUREMENT` | preprocessor macro | `0` (releases; a runtime investigation sets `1`) | Master gate. `0` removes every `RT_SCOPE` call site at compile time; `1` activates them. Matches the `GL_DISINT_PROFILE` convention in [`compiler.hpp`](../../../GL_Quick_VS/GL_Quick/src/compiler.hpp). |
| `RT_TIME_TRIGGER_SECONDS` | `static constexpr int` | `360000` | A `.rt/<chain>.log` file is written only after the current phase-helper call has been running this many wall-clock seconds without returning. Calls that complete under the threshold leave no artefact. |
| `RT_MIN_PERCENTAGE` | `static constexpr int` | `0` | Sections whose self-time share is below this percentage of total elapsed are folded into a single trailing "(other sections each < N % of total)" line instead of appearing as their own row. `0` shows every row. |
| `RT_MAX_SECTIONS` | `static constexpr int` | `4096` | Capacity of the tracker's per-call `Section[]` row storage (one heap block per tracker, allocated in the constructor — a cold per-burst allocation, never on the per-scope path). |

The macro is a `#define` (rather than a `static constexpr bool`) on
purpose: every `RT_SCOPE` call site sits inside an `#if RT_MEASUREMENT`
block, so when the gate is `0` the preprocessor strips the calls and the
build is byte-identical to one where the class never existed.

---

## Lifecycle — one call, one tracker

Each phase helper (`performElemPhase1`, `performElem2`, `performElemPhase3`)
and the finalize (`Phase2Executor::performElemPhase2`) constructs its own
per-call tracker. A split Phase 2 block measures one part per call; phases
1 and 3 and the finalize measure one logical block
(*The finalize tree* below). The destructor contributes to the cross-burst aggregate;
individual scope times remain local to the call. Specifically:

- **Construction** records `t_start = steady_clock::now`, walks
 `body.parentMemory` to the root sentinel (empty `exprKey` + `nullptr`
 `parentMemory`, per [Rule 12](../../../AGENTS.md)), and stores both the
 human-readable LB chain and a filesystem-safe sanitized form used as
 the eventual filename. No file is opened yet.
- **Section storage** is a `Section[RT_MAX_SECTIONS]` block owned by the
 tracker (`std::unique_ptr`, one allocation per tracker construction — at
 a few thousand rows the array no longer fits a worker's stack frame
 beside the door recursion). Each `Section` carries `{const char* label;
 int64_t self_ns; int hits; int64_t iterations; int parentIdx}` — no
 string allocation. A direct-mapped `(label pointer, parent) -> row`
 cache (`kRowCacheSize` 4096 slots) sits in front of the linear row scan
 so a scope open stays O(1) at thousands of rows.
- **Scope opening / closing** updates only the open-scope stack and the
 per-section running total. The exclusive-time model means each
 section's `self_ns` counts only the time the scope was the
 innermost-active one; time spent inside nested scopes is attributed
 to those nested rows.
- **Trigger and refresh** are checked on every scope close and on
 every `tracker.refreshIfTriggered` call inside long inner loops.
 Once `now − t_start` first crosses `RT_TIME_TRIGGER_SECONDS`, the
 table is written to `.rt/<chain>.log.tmp` and renamed over the live
 filename. Subsequent crossings overwrite the file with the latest
 snapshot.
- **Destruction** closes outstanding measurement state, contributes to the
 cross-burst aggregate and, if a live dump was emitted, writes a final snapshot
 marked finished. Calls that never reached the trigger leave no per-call file.

A new call to the same LB in a later burst starts a fresh tracker; the
older `.rt/<chain>.log` is overwritten the first time the new call
crosses the threshold.

---

## Code layout — `src/infra/`

The RT tracker and the existing hashburst dump both live under
`GL_Quick_VS/GL_Quick/src/infra/` (a small sub-tree dedicated to
diagnostic / instrumentation infrastructure that the main pipeline
calls *into* but does not otherwise interact with). The folder
collects code that is operationally independent of the prover's
algorithm — moving it out of `src/` keeps the top-level source
listing focused on the pipeline itself. The Makefile globs
`src/*.cpp`, `src/infra/*.cpp`, and `src/tests/*.cpp`; the Visual
Studio `.vcxproj` lists every file explicitly. Code in `src/infra/`
includes its own headers as `"infra/<name>.hpp"` (full path under
the `-Isrc` include root), and callers in `src/` do the same.

## Relationship to the hashburst dump (Rule 14)

The hashburst dump in
[`hashburst_dump.cpp`](../../../GL_Quick_VS/GL_Quick/src/infra/hashburst_dump.cpp)
remains untouched. It is a separate diagnostic tool, with separate
output (), separate targeting (a hard-coded
LB chain match), and separate semantics (state snapshot, not timing).
The ordinary RT aggregate is an independent timing mechanism. (The optional
`GL_FTA_BLOWUP_TRACE` per-call audit and `GL_RT_AUDIT_CHAIN` / `RTTracker::auditChainSelects`
were retired in `D-1270`.) The complete-chain
`isTargetLB` matcher is retargetable under Rule 14; all other sacred dump edits
require explicit user consent. Runtime observation does not authorize changes
to proof behavior.

Every EXIT frame ends with the `phase2.statementUpload` section (added on the
maintainer's request, 2026-10-05). It listed, for each GPU projection of the
target block, the rows sent to the device and the premise-core rows the premise
patterns held back. The GPU route is removed
([D-897](../40_decisions.md#d-897))
and the protected dump is unchanged, so every EXIT frame writes the section's
zero-count header.

For per-call section trees captured from trap logs (),
`.scripts/rt_audit_tree.py` renders the inclusive tree.

---

## Class shape

Two cooperating types in `namespace gl::rt_tracker`:

- **`RTTracker`** — the per-call state. Owns the fixed
 heap-allocated `Section[RT_MAX_SECTIONS]` block, the open-scope index
 stack, the wall-clock start time, and the human-readable / sanitized
 chain strings. Non-copyable, non-movable; only stack construction
 is supported. Two constructors: a production one that reads
 `RTMeasurementParameters` for the trigger and the
 display-threshold defaults, and a test-only one that takes both
 values explicitly so unit tests in `src/tests/test_rt_tracker.cpp`
 can exercise the trigger logic in milliseconds rather than waiting
 the configured production threshold.
- **`RTScope`** — RAII helper. Constructor calls
 `RTTracker::openSection_(label)`, destructor calls
 `RTTracker::closeSection_(index)`. Non-copyable. Holds only a
 pointer back to its tracker and the integer section index it
 opened. `RTScopeHere` is the same on the thread's tracker.
- **`RTRecordKinds`** — per-kind accumulator over a record loop
 (`RT_RECORD_KINDS` / `RT_RECORD_KIND`). Each record calls
 `next(label)` once where its kind is known; `RTTracker::switchSection_`
 closes the previous record's kind section and opens the new one with
 one shared clock read, so a record costs one read instead of two per
 leaf scope. Kind sections are ordinary rows (hits = records of the
 kind); scopes opened during a record nest under its kind; the
 destructor closes the last kind.

**Exclusive-time stack model.** The tracker keeps an `open_stack_`
of section indices, one per nested `RTScope` currently alive, with
the innermost at the top. On every scope open or close (and at the
moment `refreshIfTriggered` decides to dump), the wall-clock delta
since the last event is added to the **top-of-stack** section's
`self_ns`, then `t_last_event_` is updated to *now*. Time spent
inside a nested scope therefore lands in that nested row, not in
the parent row — so parents reflect only their own work and the
column percentages do not double-count. A scope close validates
that the closing index equals the top-of-stack index; mismatch
asserts (per Rule 19) and surfaces RTScope objects being destroyed
out of construction order.

**Label storage.** Each section stores its label as a `const char*`
pointer, not a `std::string`. The `RT_SCOPE("LITERAL")` macro
mandates a string literal so the underlying storage lives in the
binary's read-only segment and outlives the tracker. The macro's
sole purpose for the call-site author is to make this contract
hard to misuse — a manually-constructed `RTScope` taking a
`someString.c_str` would also compile, but the convention is to
always go through the macro.

**Chain-to-filename sanitization.** `buildChainHuman_` walks
`body.parentMemory` to the root sentinel (Rule 12 chain match:
empty `exprKey` + `nullptr parent`), collects every `exprKey` into
a vector, reverses to root → leaf order, and joins with ` -> `. The
sentinel renders as the literal `(root)`. `sanitizeForFilename_`
takes that human string and replaces every filesystem-unsafe
character (`/ \: *? " < > | [ ],` plus whitespace) with
`_`. If the result exceeds `MAX_CHAIN_FILENAME_LEN` (120
characters, conservative so the full absolute path stays well
under Windows `MAX_PATH = 260` even from a deep worktree root),
the leading prefix is kept (still naming the outermost LB) and a
12-hex-char suffix derived from `std::hash<std::string>{}(chain)`
is appended for uniqueness.

**Atomic rewrite.** `refreshIfTriggered` checks `now - t_start_`
against `trigger_seconds_`; if at least the threshold has elapsed,
`writeSnapshot_` charges remaining time to the top-of-stack
section, sorts the section array by descending `self_ns`, writes
the rendered table to `.rt/<chain>.log.tmp` via `std::ofstream` +
explicit flush, then `std::filesystem::rename`s the temp file over
the live `.rt/<chain>.log`. `std::filesystem::rename` is atomic on
both Windows and POSIX for within-same-filesystem moves — a
concurrent reader sees either the previous complete snapshot or
the new complete snapshot, never a half-written file. The
function asserts (per Rule 19) on any I/O failure rather than
silently returning a sentinel.

**Write throttle — first write is exempt.** Between trigger firings,
`refreshIfTriggered` rate-limits the on-disk rewrite to at most once
per second (`now - t_last_refresh_ >= 1 s`) so inner-loop refreshes do
not thrash the file. The throttle applies only *after* the first write.
`t_last_refresh_` is seeded to construction time (`t_start_`), so without
an exemption the initial refresh computes ~0 ms-since-last and is wrongly
throttled — a tracker whose triggered lifetime is under a second would
then never write at all (and `~RTTracker`, which emits its final snapshot
only when `ever_dumped_`, would also stay silent). The gate is therefore
`ever_dumped_ && since_last_ms < 1000`: the first snapshot always lands,
subsequent ones throttle. (Before this fix the over-trigger unit test
passed only when a stale `.rt/` file happened to linger — masking the gap
on MSVC and surfacing it as a hard failure on the g++/Linux build.)

**Heap per call — exempt from Rule 28.** The tracker allocates on every
call of a home: the row block and the row cache (see *Section storage*
above) and the two `std::string` chain members at construction; one path
string per section and the growing aggregate rows and index in the fold
at destruction; the string and file streams of a triggered snapshot and of
the audit rows. Only the per-scope path (open, close, switch, iteration
note) allocates nothing; the open stack is the fixed
`int open_stack_[RT_MAX_OPEN_DEPTH]` array. The tracker is debug
infrastructure, exempt from Rule 28 beside the Rule-14 hashburst dump
(maintainer, 2026-11-21): a heap-free home stays heap-free with
`RT_MEASUREMENT` at `0`, the release setting.

**Two clock reads per scope.** A scope reads the clock once on opening
and once on closing; the close's timestamp also feeds the trigger check
(`refreshIfTriggered(now)`), so the check costs no read of its own.

**One live tracker per thread.** The constructor asserts that no other
tracker is live on its thread, and the destructor that the thread's live
tracker is itself: a home never runs inside another home on one thread,
and the `_HERE` scopes always find the home that owns the call.

## File format

Byte-accurate example of a populated `.rt/<sanitized>.log`:

```
LB chain (root -> leaf):
  (root)
  (AnchorPeano[N,i0,s,+,*,i1])
  (=[s(rec),zero])
  (=[v0,zero])

Total elapsed in this call : 245.30 s   (still running)
Trigger threshold          : 120 s
Display threshold          : 2 % of total

Section                                            | seconds | %total | hits | iter
---------------------------------------------------+---------+--------+------+-------
JOIN_FIRE_BLOCK                                    |  187.32 |  76.36 |    1 |      -
FIXPOINT_LOOP                                      |   43.21 |  17.62 |    1 |      1
PRE_FIXPOINT_MAIL_ABSORB                           |   12.45 |   5.08 |    1 |      -
---------------------------------------------------+---------+--------+------+-------
(8 sections each < 2 % of total; 2.32 s / 0.94 % combined)
```

Columns:

- **Section.** The label passed to `RT_SCOPE("...")`, left-padded
 to 50 columns. Labels are written in `SHOUT_SNAKE_CASE` so they
 group naturally when sorted alphabetically.
- **seconds.** `self_ns / 1e9`, fixed two decimals. Exclusive
 self-time — only the wall-clock spent inside that scope's own
 code, not in nested children.
- **%total.** `100 * self_seconds / total_elapsed`. Denominator is
 wall-clock elapsed in the current call, not the sum of recorded
 section times, so the column shows the section's true share of
 the call (and the rows do not need to sum to exactly 100 — any
 gap reflects time the tracker did not attribute to a scope,
 which is itself diagnostic information).
- **hits.** Number of times an `RTScope` opened with this exact
 label pointer during the current call. Typically 1 for top-level
 phase labels; higher for labels used inside loops.
- **iter.** Iteration count accumulated via `noteIterations(n)`
 while this scope was open. Rendered as `-` when the caller never
 called `noteIterations`. The combination `seconds / iter` gives
 the average per-iteration cost.

Rows are sorted by descending `seconds`. The `RT_MIN_PERCENTAGE`
filter is applied after sorting: any row whose `%total` is below
the threshold is folded into a single trailing
`(N sections each < M % of total; X.XX s / Y.YY % combined)` line
showing how many small rows were dropped and what fraction of the
call they collectively account for. A run with `RT_MIN_PERCENTAGE
= 0` shows every row and never emits the fold-down line.

The header is reprinted on every refresh. A live snapshot says
`(still running)`; the destructor writes a final `(finished)` snapshot
when the call crossed the trigger. Calls below the trigger still
contribute to the aggregate.

## Where the scopes live

The elementary step is three phase helpers — see
[D-113](../40_decisions.md#d-113).
On the **live path** `proveKernel` drives them as three barriered sweeps (phase 1
for all active LBs → phase 2 for all → phase 3 for all,
[D-114](../40_decisions.md#d-114)).
The single-LB orchestrator `performElementaryLogicalStep` (which called all three
inline and declared the per-call tracker) became dead under the barriered driver
and has been **removed**. Each of `performElemPhase1`, `performElem2`,
`performElemPhase2` (the finalize) and `performElemPhase3` owns a per-call
`RT_TRACKER_DECL(body)`. The phase helpers bracket their work with `RT_SCOPE` /
`RT_SCOPE_HERE` (and loops with `RT_NOTE_ITERATIONS_HERE`); the `_HERE` forms
resolve the active tracker from the thread-local `g_currentThreadTracker`, so a
function reached from a tracker home records under that home's tracker.

Canonical comparison coverage includes two whole-function scopes in
`logical_block/canonical_template_matcher.hpp`: `CANONICAL_MATCH_QUERY` surrounds `matchingCanonicalTemplates`
from entry through every return, and `CANONICAL_MATCH_INDEX_SYNC` surrounds
`ensureCanonicalTemplateIndex`. `CANONICAL_MATCH_REBUILD` measures only each
projection-rebuild iteration inside the query; it does not cover its enclosing
class scans, pending selection, sorting or result collection. The existing
`CANONICAL_CLASS_VIEW` surrounds the whole `rebuildCanonicalScope` function.
Inside it `CLASS_VIEW_MERGE` builds one component: `CLASS_VIEW_SEED` is the first input's members, levels and
origin lines, `CLASS_VIEW_PAIR_MERGE` one call of `mergeTwoEquivalenceClasses` for a further input, whose
`EQ_MERGE_PAIRS` covers the walk over the member pairs (it notes the pair count as iterations) and
`EQ_MERGE_FOLD` the fold of members, levels and origins; `CLASS_VIEW_REUSE_TEST` is the test whether a
one-input component keeps its previous record and `CLASS_VIEW_REUSE` the copy of a kept record.

The per-burst offer of the stored case demands (`WAITING_OR_CASE_DEMANDS`, in the finalize) splits a gated OR
case build (`WAITING_GATED_OR_CASE`) into `WAITING_GATED_OR_RULE` (one held rule), `WAITING_GATED_OR_TEMPLATE`
(the template match and the premises it already binds), `WAITING_GATED_OR_DIRECT` (a build without a join),
`WAITING_GATED_OR_POSTINGS` (the lists per argument position and value), `WAITING_GATED_OR_JOIN` and
`WAITING_GATED_OR_BINDINGS` (the builds of the collected bindings). Inside a build `DEMAND_BUILD_INSTANTIATE`,
`DEMAND_BUILD_RULE_LOOKUP`, `DEMAND_BUILD_PREMISE_LOOKUP`, `DEMAND_BUILD_KNOWN_CHECK` and `DEMAND_BUILD_WRITE`
cover the steps of `RejectedSourceReplay::buildRuleInstance`.

The OR exclusion (`OR_IMPLICATION_EVALUATE`) reports in `selectOrImplication` the kinds
`OR_SELECT_GATES`, `OR_SELECT_LEAVES`, `OR_SELECT_DECIDE` and the scopes `OR_SELECT_CARRIERS`
(a full walk over an entry's carriers) and `OR_SELECT_REPRESENTATIVE` (the representative of
an entry), and in `materializeOrImplication` the kinds `OR_MAT_DIRECT`, `OR_MAT_PREMISES`,
`OR_MAT_RULE`, `OR_MAT_LEVELS`, `OR_MAT_KNOWN`, `OR_MAT_FLAGS`, `OR_MAT_HISTORY`, `OR_MAT_DELIVER`.
The depth scan of the parked existences (`SRQ_DEPTH`) reports its identity reads as
`SRQ_DEPTH_CANONICAL`; the revival of joint parks (`PH3_REVIVE_JOINT_PARKS`) reports the joint
search as `REVIVE_JOINT_AVAILABLE`; the discover pass (`DISINT_DISCOVER`) reports the build of a
template as `DISCOVER_TEMPLATE_BUILD` and an instantiation as `DISCOVER_TEMPLATE_INSTANCE`.
`CANONICAL_COMPARISON_INVALIDATION` measures the complete call to
`CanonicalUseIndexes::invalidateComparisonMember`, including its token decoding,
all comparison stores and queue updates, inside the class-view timer.
Whole-function worker time is the sum of a scope's exclusive row and all its
descendant rows. Nested function totals overlap and must not be added together.

`CANONICAL_REFRESH_CLASSES` covers all of `refreshCanonicalClasses`, including
class-view rebuilding, the one-pass write of the rebuilt runs
(`CANONICAL_RUNS_FLUSH`, the whole of `flushCanonicalRuns`) and the
`CANONICAL_DEPENDENT_IDENTITIES` envelope.
The dependent consumers have whole-function scopes:
`CANONICAL_PROCESSED_OR_LEDGER`, `CANONICAL_BRANCHED_OR_SOURCES`,
`CANONICAL_EXISTENCE_COMPLETIONS`, `CANONICAL_SOURCE_USES`,
`CANONICAL_WATCH_LEDGERS` and `CANONICAL_ANCESTOR_NEGATIONS`.
`CANONICAL_SOURCE_KEY_REFRESH` covers each source-key dependency/index refresh.
`CANONICAL_OR_CACHE_INVALIDATION` covers the inline cache-invalidation loop in
`refreshCanonicalClasses`. Aggregate paths distinguish calls inside dependent
maintenance from calls through other entry points. Consumer figures include
their complete nested work; filter by the containing envelope to dissect that
envelope without attributing other callers' work to it.

Phase 1, Phase 3 and the finalize record their full call trees. Phase 2 records
each `performElem2` call. The aggregate sums exclusive worker elapsed time, including any wait
inside a scope; it is not operating-system CPU execution time. The per-call
snapshot filename identifies the chain, so it is not a complete history of
successive calls or split parts. The labelled scopes, in execution order:

| # | Label | Owner | Brackets |
|---|----------------------------------------|-------|----------|
| 1 | `PRE_FIXPOINT_MAIL_ABSORB` | `performElemPhase1` | The working-memory / external-statement reset and pre-burst `standardProcessing` call. Class deltas survive to their consumers. |
| — | `DOOR_CANONICALIZE` | `addExprToMemoryBlock` (nested) | The canonical door's `canonicalFormAtScope` call plus the raw-line / bridge / skip bookkeeping for a changed deposit — inside every absorb row's door call (both `standardProcessing` calls) and every direct deposit. |
| 3 | `JOIN_FIRE_BLOCK` | `performElem2` | The join of one block part (`JoinFiring::fireBlock`); its interior scopes nest under it: the row build `JOIN_BUILD_ROWS` (`JOIN_ROWS_COLLECT`, `JOIN_ROWS_SORT`, `JOIN_ROWS_FLAGS`), the orders `JOIN_BUILD_ORDERS` and their sorts `JOIN_SORT_ORDER`, the rule pools `JOIN_OWN_RULES`, `JOIN_STORE_RULES`, `JOIN_NEW_LOCAL_RULES`, and the bindings `JOIN_FIRE_BINDING`. The labels `REQGEN_BATCH1_WORKING_MEMORY`, `REQGEN_BATCH23_NEW_THIS_BURST`, `REQGEN_BATCH4_LOCAL_X_MAIL_SINGLES`, `REQGEN_BATCH5_LOCAL_HASH_DELTA`, `STATIC_REQGEN_FIRE_EVAL` and the nested `STATIC_REQGEN_*` scopes belonged to the processor request search, removed ([D-898](../40_decisions.md#d-898)); aggregates of older runs still show them. |
| — | `PH2_FINALIZE` | `performElemPhase2` | The whole finalize call, root of its own tracker; its sections are listed in *The finalize tree* below. |
| 9 | `POST_FIXPOINT_MAIL_FLUSH` | `performElemPhase3` | The post-burst `standardProcessing` call. Outgoing mail accumulates until the single-threaded commit barrier. |
| 10| `REACT_TO_HYPO` | `performElemPhase3` | Just the `reactToHypo(body)` call. |
| 11| `END_OF_BURST_SANITIZE` | `performElemPhase3` | Goal sanitization, goal and OR lifecycle drains, pending subtree wipes, and ancestor-known cleanup. Hash-memory sanitization is handled by the install and equivalence-class hooks. |

### Phase-1/3 atomic split (rt_investigation extension)

The tracker is additionally homed in `performElemPhase1` and
`performElemPhase3` (one `RT_TRACKER_DECL(body)` per call), so the phase-1
absorb and the phase-3 flush / sanitize record with full path attribution
in the cross-burst aggregate. Phase 2 keeps its `performElem2` home
untouched; the door scopes below no-op when the door runs with no tracker
active (the post-join barrier seams) and record under `PH2_FINALIZE` when the
finalize reaches them. New labelled scopes, grouped by owner:

- **Phase helpers:** `PH1_CLAIM_LOAD`, `PH1_MAIL_PULL` (nested: the pass of
 `IntegrationProcessor::retireInstructionsInsideComputedCompounds`, which
 first re-checks the marked recipe compound premises under
 `COMPUTED_COMPOUND_EVALUATE`, then retires instructions under
 `COMPUTED_COMPOUND_RETIRE` and their orphan subproofs under
 `COMPUTED_COMPOUND_RETIRE_SUBPROOFS`), `PH3_CLAIM_LOAD`;
 the per-burst steps after each phase's `standardProcessing`:
 `PH1_SHARED_KEYS_COLLECT` / `PH3_SHARED_KEYS_COLLECT`,
 `PH1_SHARE_BATCH_BYTES` / `PH3_SHARE_BATCH_BYTES`,
 `PH1_PACK_ORIGIN_PREFIXES` / `PH3_PACK_ORIGIN_PREFIXES`,
 `PH1_COMPACT_IF_FRAGMENTED` / `PH3_COMPACT_IF_FRAGMENTED`,
 `PH3_COLLECT_IGNORED_OR_ROOTS`,
 `PH3_SAMPLE_PARKED_SOURCES`;
 under `END_OF_BURST_SANITIZE`: `SANITIZE_TOBEPROVED`,
 `DRAIN_DISPROVED_GOALS`, `DRAIN_DEAD_OR_BRANCHES`,
 `RETIRE_DUPLICATE_OR_COHORTS`, `FREEZE_RESOLVED_OR_BRANCHES`,
 `DRAIN_PENDING_OR_RELEASES`, `RETIRE_SETTLED_IMPLICATION_SUBPROOFS`,
 `WIPE_SUBTREES`,
 `SWEEP_ANCESTOR_KNOWN_ROWS` (with `SWEEP_SCAN` / `SWEEP_REMOVE` nested; the
 state-0 statement remover reports `RMEXPR_LOCAL_ERASE`,
 `RMEXPR_ENCODED_ERASE`, `RMEXPR_WATERLINES`).
- **`standardProcessing`:** `SP_ABSORB_ORIGINS_EXT` / `_INT` (`SP_ABSORB_EQORIGIN_SYNC` retired in `D-1267`), `SP_ABSORB_STMTS_EXT` / `_INT`
 (`iter` = mailed statement count; nested `SP_ABSORB_STMT_ROW`,
 `SP_ABSORB_ROW_ORIGIN_MIN`, `SP_ABSORB_STAGE_EXTERNAL`),
 `SP_CLEAR_INTERNAL_MAIL`, `SP_APPLY_EQUI_CLASSES`,
 `SP_ENRICH_RECURSION_PRODUCTS`, `SP_CLEANUP_EXPRESSIONS`,
 `SP_DISCHARGE_CONTRADICTION`, `SP_DISCHARGE_TOBEPROVED`,
 `SP_DISCHARGE_CONTRA_SCOPES`, `SP_FILL_MAILOUT`,
 `SP_CLEAR_CHANGED_CLASSES`, `SP_USEFULNESS_TEST` (a weak step block's
 induction usefulness test, D-521).
 Scopes of the containment decisions of 2026-12-09: `SERVED_GOAL_GATE`
 (the served gate of route 3), `RETIRE_SUPERSEDED_CANDIDATE_SCAN` and
 `SUPERSEDED_CANDIDATE_TEST` (the superseded-candidate sweep),
 `RETIRE_SERVED_INT_SCOPES`, `USEFULNESS_CONTRADICTION_CHECK` and
 `USEFULNESS_RETIRE_HYPOTHESIS` (the contradiction kind of the usefulness
 test), `RETIRED_HYPOTHESIS_GOAL` (the dead-goal reason).
- **Deposit door (`addExprToMemoryBlock`):** `DOOR_ADD_EXPR` (self-time =
 gates + glue) with children `DOOR_CANONICALIZE` (pre-existing),
 `DOOR_GOAL_CHECK_NECESSITY`, `DOOR_PREPARE_INTEGRATION`,
 `DOOR_UPDATE_ADMISSION3`, `DOOR_CHECK_EQUIVALENCE`, `DOOR_DISINTEGRATE`,
 `DOOR_INSTALL_IMPLICATION`, `DOOR_GOALS_CHECK_NECESSITY`,
 `DOOR_STATEMENT_ROW` (per product statement; children
 `DOOR_ADD_STATEMENT`, `DOOR_ADMISSION_INTEGRATION`,
 `DOOR_ADMISSION_RECURSION`, `DOOR_ORDIS_MERGE`).
- **`addStatement`:** `ADDSTMT_ADD_EQUALITY`, `ADDSTMT_ADD_NEGATED_EQUALITY`,
 `ADDSTMT_COUNT_PATTERNS`, `ADDSTMT_UPDATE_EQUI_CLASSES`,
 `ADDSTMT_APPLY_TO_NEGEQ`.
- **`applyEquiClasses`:** the hook scopes of both class loops
 `AEC_HOOK_REJECTED_INTEGRATION`, `AEC_HOOK_ADMISSION_INTEGRATION`,
 `AEC_HOOK_REJECTED_ALGEBRA`, `AEC_HOOK_REJECTED_ORDIS`,
 `AEC_HOOK_ADMISSION_ALGEBRA`, `AEC_HOOK_COMPACT_IMPLICATIONS`
 (`AEC_PASS2` wraps the non-delta class loop); inside the compact hook
 `HOOK_CANONICALIZE`, `HOOK_REMOVE_EXPANSION`, `HOOK_EXPAND_CANONICAL`,
 `HOOK_EXPAND_UNCHANGED`, with `RCE_REMOVE_RULES` / `RCE_EXPANDED_ERASE`
 under the removal and `FINISH_EXPANDED_ERASE` at the apply's end; inside
 the rejected-ordis hook's un-know `RESET_RESENT_REGISTRIES` (one per
 reset, with `RESET_LEVELS_ERASE` and `RESET_KNOWN_ERASE`) and
 `RESET_VECTOR_SCANS` (one statement-list sweep per hook call,
 `eraseResentRows`); the statement batch
 `AEC_BATCH_TABLE` (once per apply), `AEC_BATCH_SCAN`,
 `AEC_BATCH_CLOSURE`, `AEC_BATCH_DRAIN` (with `AEC_BATCH_ORDIS` nested
 under it), and the per-row `AEC_NEGEQ_EXPANSION`.
 Under `AEC_NEGEQ_EXPANSION` and the door's `ADDSTMT_APPLY_TO_NEGEQ` the expander reports
 `AEC_NEGEQ_CLASS_INDEX` (the per-round index of the classes that hold a side) and the kinds
 `NEGEQ_ENTRY`, `NEGEQ_PUSH_FRAME`, `NEGEQ_STEP`, `NEGEQ_OWN_CHECK`, `NEGEQ_DESCENDANTS`,
 `NEGEQ_DEPOSIT_CHECK`, `NEGEQ_SIDE_CLASSES`, `NEGEQ_CLASS_LOAD`, `NEGEQ_PRODUCT_BUILD`,
 `NEGEQ_KNOWN_CHECK`, `NEGEQ_OTHER_CHECKS`, `NEGEQ_PUBLISH`. Under `AEC_BATCH_CLOSURE`:
 `AEC_CLOSURE_MEMBER_SCOPES`, `AEC_CLOSURE_SCOPE_CACHE`, `AEC_CLOSURE_READ_SPELLINGS`, and in
 `stageReadSpellings` the kinds `RSP_SEED`, `RSP_CANDIDATES`, `RSP_SCOPE_CLASSES`,
 `RSP_CANONICAL`, `RSP_SPELLINGS` and the label `RSP_STAGE_PRODUCT`.
- **`fillMailOut`:** `FMO_DELTA_ROW` (per delta row; nested
 `FMO_COPY_ORIGIN_ROWS`), `FMO_RELAY_DIRECT_DEPOSIT`; `iter` on the
 caller's `SP_FILL_MAILOUT` row = delta size.
- **`dischargeToBeProved`:** `DTP_DELTA_ROW` (per delta row),
 `DTP_ANCESTOR_GOAL_SCAN`; `iter` on `SP_DISCHARGE_TOBEPROVED` = delta
 snapshot size.
- **`disintegrateExpr2`:** compare the complete `DOOR_DISINTEGRATE`
 subtree across versions. Existing `CORE_EXISTENCE_PATH` /
 `CORE_EXISTENCE_RECURSE` and history scopes remain. The former
 `CORE_INSTRUCTION_RENAME` copy loop is replaced by instruction views. `SOURCE_DEMAND_FILTER` covers lookup maintenance and
 matching-key collection; `SOURCE_DEMAND_ORDER_AND_WAKE` covers the
 unchanged ordered replay path. Investigation-only discovery/publication/
 retirement subdivisions are removed before final optimization verification.
 Their saved profiles remain evidence; changing child scopes changes the
 wrapper's exclusive time, so exclusive wrapper rows are not comparable.
- **`cleanUpExpressions`** (under `SP_CLEANUP_EXPRESSIONS`; one call per
 step sweeps every scheduled scope): `CUE_CLASS_VIEWS` (the class views of
 all scheduled scopes; `iter` = classes), `CUE_GROUP_ROWS` (one walk of each
 of the three registries grouping the rows of the scheduled scopes by scope;
 `iter` = rows walked), `CUE_VALIDITY` (one per scheduled scope that holds
 classes; `iter` = the classes at that scope, probed per row in class order)
 with children `CUE_LOCAL_FILTER`, `CUE_LOCAL_DELTA_FILTER` and
 `CUE_STMTS_FILTER` (`filterIterations` over that scope's own rows in the
 local registry, its delta and the statement registry; `iter` = the scope's
 rows), then once per call `CUE_LOCAL_REBUILD` (packed-key set re-mint + the
 two local lists rebuilt from the kept rows), `CUE_STMTS_REBUILD`, and
 `CUE_WATERLINE_REPAIR` (only when a row was dropped). Profiles taken before
 the single-pass cleanup walked and rebuilt the whole registries inside every
 `CUE_VALIDITY`, so their `CUE_*` rows are not comparable row by row.
- **`installExpandedImplication`** (under `DOOR_INSTALL_IMPLICATION`):
 `INSTALL_CANON_GATE` (self = `canonicalizeCompact`; nested
 `INSTALL_CANON_EXPAND` when K* is expanded instead, with
 `CANON_EXPAND_DEPS` / `CANON_EXPAND_DISINT` / `CANON_EXPAND_INSTALLS` /
 `CANON_EXPAND_REGISTER`), `INSTALL_DECOMPOSE`, the `addToHashMemory`
 build `INSTALL_HASHMEM` (one scope for every pool: a status-3 install
 enters the pool of all rules and the mailed pool, a local install the pool
 of all rules, the local and the new local pool, each from one build —
 there are no per-pool scopes), `INSTALL_ORIGIN_ROW`
 (status-3 D-274 row), `INSTALL_INDEX_PAIR` (the `expandedImplications`
 pair) and `INSTALL_INDEX_COMPACT` (`appendCompactExpansion`).
- **`installAncestorCanonicalCompacts`** (under `AEC_INSTALL_ANCESTOR_COMPACTS`):
 `ANCESTOR_PROJECTION_STAMP` (the stamp of a target scope, computed once per
 target scope per call and again after an expansion) and
 `ANCESTOR_PROJECTION_HIT_TEST` (the memo test of a triple); the self time
 is the full computation of the triples the memo does not skip, nested
 expansions under the `CANON_EXPAND_*` rows
 ([D-1058](../40_decisions.md#d-1058)).
- **`addToHashMemory`** (under whichever caller scope is open): `HM_COPY` (self =
 arena setup + `idsRun` extraction; `HM_MULTIPLY`, `HM_COPY_HISTORY`, `HM_COPY_DISINT`, and `HM_REMARGS_MINT` retired with `multiplyImplication` in `D-1267`) with live child `HM_COPY_OWNER_MINT`
 (the interner encode),
 `HM_ORIGINALS_CHAIN`, `HM_TRIGGERS` (`iter` = triggers; the overall
 memory's triggers, run only when the install enters the pool of all
 rules),
 `HM_ADMISSION_NORMKEYS` (`makeNormalizedKeysForAdmission`, self = the
 qualification logic; children = the four passes `ADM_PASS_ORDIS2` /
 `ADM_PASS_INPUT_SLOT` / `ADM_PASS_ORDIS` / `ADM_PASS_REGULAR`, each holding
 the marker-variant installer's `ADM_WHOLEKEY` (the variant's one sorted
 premise ordering, `sortedPremiseOrdering`; the name is kept: children
 `ADM_WK_ENCODE` / `ADM_WK_VALUE_VARIANT` /
 `ADM_WK_KEYIDS` / `ADM_WK_LMV_FIELDS` (the remaining-argument and
 original ids of the rule data) / `ADM_JOIN_RECORD` (the variant's join
 record))),
 `HM_UPDATE_ADMISSION_MAP` (children `UAM_RENAME_CHAIN`,
 `UAM_PREPARE_INTEGRATION`, `UAM_ADMISSION_BLOB`,
 `UAM_REVISIT_PARKED` (the replay of the sources parked under a key to
 which the call added a demand value)),
 `HM_SHAPE_DETECT`, `HM_WHOLEKEY_RECORDS` (the copy's one sorted premise
 ordering, `sortedPremiseOrdering`; the name is kept: `HM_WK_ENCODE` (the
 `encodeExpression` twin per premise), `HM_WK_VALUE_VARIANT` (rename pairs
 from `joinAtomsFromEncoded`'s variable names + `replaceKeysScratch` + the
 value-id mint), `HM_WK_LMV_FIELDS` (remaining-arg ids + the `productOf`
 scan), `HM_JOIN_RECORD` (the copy's join record)).
- **Rule-index staging** (D-333): the install
 sites' originals and premise-pattern labels (`HM_ORIGINALS_CHAIN`,
 `HM_PREMISE_PATTERNS`) hold the stage call; the cold
 writes happen once per window in `RULE_STAGING_FLUSH` (under
 `SP_FLUSH_RULE_STAGING` after the two absorbs, `AEC_FLUSH_RULE_STAGING`
 after the apply, or the unarmed `addToHashMemory`'s own exit), one child
 per section (`FLUSH_ORIGINALS`, `FLUSH_PREMISE_PATTERNS`; `iter` =
 staged keys of the section), each
 containing the
 store's in-place rebuild: `CSR_REBUILD_EMIT` (the one emit pass over the
 intact store, `iter` = keys) and `CSR_REBUILD_WRITE` (the backward tail
 write, `iter` = pool bytes behind the first produced key). The scratch
 twin used by the unit tests carries `CSR_REBUILD_EMIT` /
 `CSR_REBUILD_REFILL`.
- **Removed sections.** `HM_LMV_APPEND`, `HM_REMARGS_BATCH`,
 `ADM_LMV_APPEND`, `ADM_REMARGS_BATCH`, `FLUSH_LMV`, `FLUSH_REMARGS`,
 `FLUSH_REMARGS_OWNERS` and their children (`LMV_SERIALIZE`, `LMV_STAGE`,
 `LMV_LOOKUP`, `LMV_WRITE`, `RAB_SORT_DEDUP`, `RAB_STAGE`) timed the rule
 records of `encodedMap` and the remaining-arguments map with its owners;
 they are gone with those maps
 ([D-904](../40_decisions.md#d-904)).
 `HM_WHOLEKEY_OWNER`, `HM_SUBKEYS` (with `HM_SK_ENCODE`, `HM_SK_NORMKEY`,
 `HM_SK_WRITE_SHORT`, `HM_SK_WRITE_MERGE`), `ADM_SUBKEYS` (with
 `ADM_SK_ENCODE`, `ADM_SK_NORMKEY`, `ADM_SK_WRITE_SHORT`,
 `ADM_SK_WRITE_MERGE`), `ADM_WHOLEKEY_OWNER`, `FLUSH_WHOLEKEY_OWNERS`,
 `FLUSH_SUBKEYS` and `SKM_SIGNATURE` timed the whole-key and subkey
 indexes; they are gone with those indexes, in the same decision.
 `HM_WK_NORMKEY` and `ADM_WK_NORMKEY` timed the normalized keys of every
 sorted ordering; they are gone with the key builder's normalized keys.
 `FLUSH_COPY_OWNERS` timed the copy-owner map's flush; it is gone with the
 map, whose ownership now rides the join records. `HM_COPY_OWNERS` now
 times only a removal's ownership release (`releaseCopyOwner`). A log
 written before that has these rows; a later one does not.
- **Cold writers** (under their callers): `addOwnerToRun` (the originals
 chain) =
 `OWNER_LOOKUP` / `OWNER_MERGE` (`iter` = existing owners peeked and
 copied) / `OWNER_WRITE`.
- **The cold blob store** (`cold_hash_map.hpp`, under every writer):
 `CSR_MINT_KEY` (key append + index insert on a new key), `CSR_APPEND_RUN`
 (a new key's run), `CSR_REPLACE_RUN` (an existing key's run rewrite,
 containing `CSR_POOL_SHIFT_WRITE` — the blob-pool tail memmove plus the
 payload write, `iter` = pool bytes moved — and `CSR_BLOBSTARTS_SHIFT` —
 the blob-start column splice plus its suffix renumbering, `iter` = start
 entries behind the run), `CSR_RUNSTARTS_SHIFT` (every later key's run
 start renumbered, `iter` = keys behind).

`RT_MAX_SECTIONS` was raised to 192 for the deeper (label, parent) row space, then to 512 when the `HM_*` hash-memory install scopes (opened under every install caller) overflowed 192, then to 4096 (heap-backed, row cache) for the atomic install dissection, whose per-permutation / per-subkey / per-writer / per-store rows multiply by the four hash-memory targets and the admission passes; the original wording follows for the
space. The aggregate fold keys its rows through a path index
(`AggState::index`) and the dump's path buffer holds 2 KB, since the
install paths run past the former 255-character cap. The per-LB `.rt/<chain>.log` files are per-call and shared across
the three phase homes of one LB — a phase-1 file can be overwritten by the
same LB's phase-3 call once the trigger fires; the aggregate is the
authoritative report for this split.

The two surviving hashburst trap blocks bracket the live path (Rule 14, dump
unchanged — only the call-site location followed its bracketed code): ENTRY at
the top of `performElemPhase1`, EXIT at the bottom of `performElemPhase3`. (The
EARLY-EXIT trap that briefly lived in `performElemPhase2` was removed once the
deactivation deferral made it dead —
[D-114](../40_decisions.md#d-114).)
They sit *between* the labelled scopes and are not wrapped, and execute in well
under a millisecond each. **Parallel-split note:** the `performElem2` tracker is
per call, so at `splitCount > 1` each of an LB's N parts would build its own
tracker and they would overwrite one another's `.rt/<chain>.log`. RT is therefore
used with `disable_lb_split` (`splitCount == 1`), where each LB has exactly one
`performElem2` call and one tracker.

The burst's scratch lives in the per-slot scratch arenas (`scratchArenas`,
`genScratchArenas`), released at `performElem2`'s exit; the caller-owned
expression arena and request buffer of earlier versions are gone.

### The finalize tree

The finalize `Phase2Executor::performElemPhase2` — one call per logical block
per burst, its time printed as `fin=` in the `[RT-LB]` rows of
`.rt/burst_phases.log` — owns a tracker of its own: in the finalize pool of
`Phase2Executor::execute` and, in a join batch's two-sweep burst, in
`Phase2Executor::runJoinBlock`. Its root
section `PH2_FINALIZE` covers the whole call; the root's exclusive row is the
glue between the sections. The sections, in execution order (all under
`PH2_FINALIZE`; `iter` where noted):

- `FIN_CE_FIRING_COUNT` — a counterexample clone's head-firing count (the
 never-fired filter's input); counterexample filtering only.
- `FIN_DELTA_CLEARS` — the per-step delta clears before the merge
 (`intLocalEncodedStatementsDelta`, the new local rule pool with its premise
 patterns, the staging vectors).
- `FIN_APPLY_FIRING_RECORDS` — the `HashRuleEvaluator::applyFiringRecords`
 call; its exclusive row is the call's setup and the freeing of its scratch
 containers. Children:
 - `FIN_COLLECT_RECORDS` — walking the parts' record chains into the pointer
 list (`iter` = records).
 - `FIN_SORT_RECORDS` — the canonical sort, all of it in the
 `PagedSortedOrdinals` constructor (`iter` = records sorted; `-` for a
 chain that arrives canonical, `firingRecordsCanonical`, which no
 production caller passes: every route sorts here).
 - `FIN_DEPOSIT_LOOP` — the record loop (`iter` = records). An
 `RTRecordKinds` accumulator gives each record's time to the section of
 its kind, with one clock read per record boundary (hits = records of
 the kind); the loop's exclusive row is the time before the first
 record's boundary. The kinds:
 - `FIN_STAGE_ORDIS2_DEMAND` — an ordis2 demand record staged on
 `admissionKeysOrdis2`;
 - `FIN_HYPOTHESIS_HEAD` — an induction hypothesis firing: the `_if_`
 scope checks, the strong-step gate, the open `_if_` scope identity,
 the `_if_` scope payload and mint, then the deposits;
 - `FIN_GATED_OR_COPY_HEAD` — a gated OR copy: grounding its gate, the
 level runs, the deposit scope with the finalize's own known-head check
 (`StatementKnowledge::ancestorKnown` at a moved deposit scope; every
 other head carries its producer's `alreadyKnown`), then the deposits.
 The join's known-head drop keeps every gated OR copy
 (`HashRuleEvaluator::knownHeadKept`), so this kind sees all of them;
 - `FIN_PLAIN_HEAD` — every other head: the deposits only;
 - `FIN_STAGE_MARKER` — a marker staged on `deferredIntegrationPreps`
 and `admissionKeysAlgebra`.

 The deposits of a head go into `sameIterationInternalMail`: the
 statement (`insertInternalStatement`), the history row
 (`addInternalMailOrigin`) and the disintegration signal
 (`setInternalDisintegrationSignal`). A head kind's `iter` counts the
 heads that deposited a statement (not already known). The dispatch and
 lookup that decide a record's kind run before its boundary and count
 with the previous record.
- `FIN_DRAIN_ALGEBRA` — `AdmissionMemory::drainAdmissionKeysAlgebra`
 (`iter` = staged records); its exclusive row includes the commutative-twin
 test. Per demand text `FIN_ALGEBRA_FILE_DEMAND` (template key, `admissionMap`
 insert, status, variables cache), `FIN_ALGEBRA_REVISIT_REJECTED`
 (`revisitRejected2`: the parked-existence replays, whose existing
 `PARK_DEMAND_PREFILTER`, `CANONICAL_MATCH_QUERY` and `SOURCE_REPLAY_QUEUE`
 (`queueParkedExistence`) scopes nest inside) and `FIN_ALGEBRA_REVISIT_ORDIS`
 (`revisitRejectedOrdis`); after the records `FIN_ALGEBRA_WAITING_INSTANCES`
 (`buildWaitingInstances`), `FIN_ALGEBRA_FILE_MARKED_GROUPS`
 (`fileMarkedPremiseGroups`) and `FIN_ALGEBRA_RECHECK_MARKED_GROUPS`
 (`recheckMarkedPremiseGroups`).
- `FIN_DRAIN_INTEGRATION` — `drainDeferredIntegrationPreps` (`iter` = staged
 records): per record `FIN_INTEGRATION_KNOWN_CHECK`
 (`knownVersionSettlesMarkedPremise`, D-568) and `FIN_INTEGRATION_PREPARE`
 (`prepareIntegration`).
- `FIN_DRAIN_ORDIS2` — `drainAdmissionKeysOrdis2` (`iter` = staged records):
 per record `FIN_ORDIS2_NEAR_MISS` (`serveGoalNearMiss`) or
 `FIN_ORDIS2_DEMAND_INSERT` (template key, `admissionMapOrdis2` insert) and
 `FIN_ORDIS2_REVISIT` (`revisitRejectedOrdis2`).
- `FIN_STAGING_CLEARS` — the post-drain clears of the three staging vectors.

Every existing `RT_SCOPE_HERE` scope the steps reach (doors, admission,
canonical-template and cold-store scopes) records under these sections. The
aggregate puts every path whose root is exactly `PH2_FINALIZE` in its own
*finalize tree* (`phaseOfAggPath`), apart from the phase-2 tree. The tree's wall
is the summed elapsed time of the finalize pools, from starting a pool's threads
to joining them (`addRtFinalizeWallSeconds`, called by `Phase2Executor::execute` and `Prover::executeFusedBurst`; `Prover::executeJoinBurst` retired in `D-1267`); it lies
inside the phase-2 wall. A pool worker marks its thread
(`setRtFinalizePoolThread`, also around `Phase2Executor::runUnsplitPhase2` and `Prover::executeFusedBurst`'s last-part finalize);
a finalize tracker folded on an unmarked thread, which has no pool and no wall,
counts in the tree and is also summed apart, so the header line's ratio divides
only the pool calls by the pool wall:

```
Finalize tree              : 45.20 s attributed / 30.02 s wall = 1.34x parallel (5.08 s ran outside a finalize pool, without a wall; the ratio counts the pool calls only)
```

The parenthesis appears only when some finalize time ran outside a pool; the
wall reads `-` when no pool ran. Each aggregate row keeps the part of its time
folded outside a pool, so a finalize row's `wall~s` is its pool time's share of
the tree's pool time times the pool wall (the uniform estimate of the other
trees); a row with no pool time shows `-`, and the pool rows' shares add up to
the pool wall. `setRtFinalizePoolThread` asserts that every call changes the
mark, and `dumpRtAggregate` asserts that finalize time in a pool comes with a
registered pool wall. The finalize tracker allocates per call like every
tracker (*Heap per call — exempt from Rule 28*); with `RT_MEASUREMENT` at `0`
the finalize compiles without it and stays heap-free.

## Parent-keyed sections

Sections are keyed by **(label, parent)** — the parent being the section
that was innermost-open when the label first opened under it. One label
opened under two different enclosing scopes therefore yields two
separately-attributed rows, rendered `PARENT > LABEL` in every table.
This keeps a scope that several enclosing scopes reach from collapsing their
attribution: `JOIN_FIRE_BINDING` under `JOIN_OWN_RULES` and under
`JOIN_STORE_RULES` are distinct rows. A scope's inclusive total is its own row plus its
children's rows.

## The cross-burst aggregate

The per-LB `.rt/<chain>.log` files are per-call snapshots: trigger-gated,
overwritten by the LB's next burst — they cannot give run totals. The
**aggregate** closes that gap: every `RTTracker` destructor folds its
sections into one process-wide table keyed by the FULL open-scope path
(root → leaf labels joined with " > ", so a shared interior label stays
attributed to the batch that owns the chain) — trigger-independent, so
EVERY burst contributes — and
`main.cpp` writes it once at end of batch to `.rt/_aggregate_<tag>.log`
(`gl::rt_tracker::dumpRtAggregate`). The header carries the tracker-call
count and the summed burst lifetimes ("burst-seconds"; bursts run in
parallel, so the sum exceeds wall-clock); rows carry cumulative seconds,
% of total attributed time, hits, and iteration counts.

**Wall lines and the `wall~s` column.** `proveKernel` registers each iteration's barrier-to-barrier wall for all three phases (`addRtPhaseWallSeconds` — phases 1 and 3 at the post-phase-3 barrier, phase 2 at the phase-2 barrier). The header prints one line per phase tree (`Phase-1 tree`, `Phase-3 tree`, `Phase-2 tree`) as `attributed / wall = N× parallel`, the sweep's effective parallelism. A fourth line, `Finalize tree`, does the same for the finalize calls against the finalize pools' wall and names the finalize time that ran outside a pool (*The finalize tree*). `%ph` is a row's share of its own phase tree and `wall~s` is that share times the phase's wall — the row's estimated single-timeline contribution under uniform parallelism within the phase. The three phase walls do not cover the iteration's single-threaded seams (the post-Phase-2 heap collection, the `[RT-LB]` report, the mail commit sweep, the post-join drains including the proved-theorem drain, and the discharge barrier); no tracker row covers them either. Their total per iteration is the run log's `dt` (the `proveKernel` wall) minus the three phase walls of the same iteration (`[PHASE2-TIMING]`, `[PHASE13-TIMING]`). The always-on `[KERNEL-SEAMS]` line (next section but one) measures the two largest of them directly: the kernel setup before phase 1 and the post-phase-3 barrier with its steps.

The aggregate is **split-safe**: at `splitCount > 1` each of an LB's N
parts builds its own tracker and their sections sum correctly in the
aggregate (the per-LB *files* still collide — that caveat is unchanged).
An aggregate-only measurement run therefore does NOT need
`disable_lb_split` and can profile the production-shaped run.

The aggregate is additive-only, mutex-guarded on the cold per-burst
destructor path, and read by nothing in the prover — a dump-only
telemetry sink, never a proof input (the Rule 16 discipline). It is the
one documented exception to I-59's per-call scope.

## Operational use

**Flipping the gate on.** Edit `parameters.hpp`:

```cpp
#define RT_MEASUREMENT 1                                  // was 0
```

Keep the production split configuration for the aggregate and phase-1/3
measurements. Only phase-2 per-call files have the split-part filename
collision described above; disabling splitting changes the measured workload.
If the compile-time setting changes, build using the normalized Windows
incremental `MSBuild -t:Build` command in the repository build instructions. Reuse an
executable whose native source and build inputs already match. The enabled
scopes observe the existing phase paths without changing proof decisions.

**Probing with a low trigger.** During investigation, lower the trigger
to capture shorter LBs (e.g. 5 seconds):

```cpp
static constexpr int RT_TIME_TRIGGER_SECONDS = 5;         // checked in: 360000
```

Then rebuild and re-run. Every LB whose `performElem2` call (its hashburst)
exceeds 5 seconds writes a snapshot to `.rt/<sanitized-chain>.log`.

**Watching mid-run requires explicit authorization.** Rule 29 permits completion-driven notification by default; it does not authorize live process, timing or log inspection. Use the [completion transport protocol](agent_execution_queue.md#completion-watcher-lifetime-and-transport). If the maintainer explicitly requests live timing, inspect the exact full-chain files needed for the investigation and preserve those snapshots with the run evidence.

The `.rt/` listing grows as slow blocks cross the threshold. Snapshot writes are throttled and require a scope boundary or explicit refresh; a long inner operation can leave a `(still running)` file stale. Its displayed elapsed time is the last observed duration, not the operation's current or final duration. Diagnostic printing and dump I/O are excluded from the runtime reference.

**Drilling deeper.** Once a phase row dominates a file (e.g.
`JOIN_FIRE_BLOCK` at 80 % of total), add a nested set of
`RT_SCOPE` calls inside that phase's source block to split its
self-time across sub-phases. Per the exclusive-time stack model the
new inner rows show their own work and the original outer row drops to
just the time outside any nested scope. The first inner pass typically
identifies the offender within one or two iterations.

**Completion.** Preserve the requested measurement configuration and report
any diagnostic target or temporary instrumentation that remains. Turning off
measurement or undoing configuration edits requires the maintainer's
authorization. A future runtime measurement must first target the sacred dump
at nothing; its diagnostic run stays separate from the timing reference.

**Clean-slate per session.** `main.py` wipes `.rt/*.log` at start so
each pipeline run begins with no leftover files. The C++ side never
wipes the folder; sibling `gl_quick.exe` invocations within the same
`main.py` session do not overwrite each other's empty state.

---

## Detailed Phase 2 timeline observations

`GL_PHASE2_RT=1` enables the separate, permanent NVTX observation layer in `infra/phase2_trace.hpp` / `Phase2TraceScope`: ranges and marks for NVIDIA Nsight Systems. Absent or `0` disables it; other values assert. The process setting is immutable after first use. Stack-owned scopes maintain thread-local nesting, close at existing boundaries, and add no proof-state mutation, interner mint or capacity change. The existing `RTTracker`, aggregate and sacred dump are untouched.

**An opt-in build.** The NVTX headers (`nvtx3`) are not among the build's prerequisites. MSBuild `-p:GlNvtxInclude=<directory holding nvtx3>` or `make NVTX_INCLUDE=<directory>` adds that directory and defines `GL_NVTX` (Nsight Systems ships the headers under `target-linux-x64/nvtx/include`). A build without `GL_NVTX` asserts on `GL_PHASE2_RT=1`, because it could not emit the ranges; an ordinary build therefore has no timeline layer.

The batch range uses the actual executable batch argument (`main.cpp`); unit tests return before that range. `Prover::proveKernel` assigns one observation-only call number and brackets the complete Phase 2 window (`GL.Phase2`); `Phase2Executor::execute` nests the pass (`GL.Phase2.Pass`), the firing pool's workers and tasks (`GL.Phase2.CpuWorker`, `GL.Phase2.CpuTask`), the finalize pool (`GL.Phase2.CpuPool`) and each `performElemPhase2` call (`GL.Phase2.Finalize`), so worker and finalize ranges keep separate thread timelines.

The permanent diagnostics stream contains `[PHASE2-IDENTITY]`, `[PHASE2-LB]` and `[PHASE2-TASK]` only when enabled. Identity is process + call + task; the call's LB ordinal resolves to its full chain through the root. `[PHASE2-LB-WORK]` gives every active block's unthresholded join work (the rows its join tried) per call. The device ranges, the GPU task and request-kind records and the window annotations of the GPU route went with it ([D-897](../40_decisions.md#d-897)).

`.scripts/phase2_timeline_report.py` consumes an exported Nsight Systems SQLite database. It was written for the former CUDA route: it reads the export's CUDA kernel and CUDA API tables, which a capture of the current build does not have. GL NVTX ranges give per-call wall intervals and inclusive/exclusive host-stage totals. Host sums across worker threads can overlap.

For an FTA-only Systems capture use a full run of a `GL_NVTX` build with NVTX capture `FTA`, `GL_PHASE2_RT=1`, and `NSYS_NVTX_PROFILER_REGISTER_ONLY=0` because these scope labels use ASCII messages rather than registered-string handles. Timeline observations and other measurements are separate runs; profiling overhead belongs in the run record. NVTX capture semantics follow the [Systems guide](https://docs.nvidia.com/nsight-systems/UserGuide/).

## Counterexample-filter census and kernel seams

A permanent, always-on observation layer beside the compile-time trackers ([D-614](../40_decisions.md#d-614)). Every line goes to the run diagnostics log (, kept per run as `diagnostics_<descriptor>.log` by the queue supervisor), is written at a single-threaded seam, and is read by no prover decision (the I-44 discipline). It needs no rebuild and no environment switch, so every run, release runs included, carries it.

- **`[KERNEL-SEAMS]`**, one per `Prover::proveKernel` call, every batch: `setup_seconds` (entry to the phase-1 start), `barrier_seconds` and its five steps `barrier_mail_seconds` (mail-log roll and commit sweep), `barrier_drain_seconds` (post-join drains in the seam window), `barrier_quiesce_seconds` (scratch release, steward quiesce, batch byte promotion), `barrier_discharge_seconds` (discharge fold and the per-block discharge of blocks that deactivated in the burst), `barrier_tail_seconds` (discharge hand-over, registry rewrite, head prefetch), then `kernel_seconds` and `active_logical_blocks`. The phase walls stay in `[PHASE13-TIMING]` / `[PHASE2-TIMING]`; kernel total minus setup, phases and barrier is the small remainder between the measurement points. Source: `infra/kernel_timing.hpp` (`KernelTiming`, `BarrierTiming`, `formatKernelSeamsLine`), `ProofBarrier::finish` (returns its `BarrierTiming`), `Prover::lastKernelTiming`.
- **`[CE-CLONE]`**, one per conjecture a fact-join round handled, read or not, in conjecture order: `index`, the verdict `refuted` (before mirror flips) and `firings` (the assignments the join visited that make every premise a row, the never-fired filter's input).
- **`[CE-PASS]`**, one per fact file: batch, pass, conjectures, facts (the join's rows without repeats), `refuted_by_filter`, `mirror_flipped`, `deferred` (mirror partners held for the second round), `skipped` (deferred partners never run because their partner was refuted; they have no `[CE-CLONE]` line), survivors, then the stage walls `load_seconds` (the join's rows, `CeFactJoin::build`), `main_seconds` (the run-log `overall`), `release_seconds` (`CeFactJoin::reset`), `mirror_seconds`, `collect_seconds`, `total_seconds`, then `joined` (the conjectures the fact join judged, D-854), `join_seconds` (the wall of its rounds, part of `main_seconds`), `unread` (the conjectures the join does not read, an expression nested in a premise or in the conclusion, kept unjudged and held out, D-855), `inline_rounds` (the rounds judged on the calling thread alone: at most one chunk of eight conjectures), and `pool_rounds` (the rounds judged with the parked fact-join pool).

Tests: `test_filter.cpp` (`ce_*_line*`), `test_rt_tracker.cpp` (`kernel_seams_line_*`).

## Weaknesses

### Suspected fragility

- **Per-phase trackers, per-call files.** Since the rt_investigation extension, all three phase helpers and the finalize home a tracker (`performElemPhase1`, `performElem2`, `performElemPhase2`, `performElemPhase3`), so phase-1/3 and finalize rows record with full path attribution. The per-LB `.rt/<chain>.log` files are still per-call and one LB's phase and finalize trackers share one filename — the aggregate is the authoritative cross-phase report. The `disable_lb_split` caveat remains for phase-2 per-LB FILES only; the aggregate and the phase-1/3 trackers are split-safe (phases 1/3 are always one call per LB).
- **Section labels are `const char*` literals.** The tracker stores label
 pointers, not strings. A dynamic label would dangle once its source
 string goes out of scope. The `RT_SCOPE` macro takes a string literal
 exactly to make this hard to misuse, but the class accepts any
 `const char*` — a future caller could pass `someStr.c_str` and read
 freed memory at dump time.
- **The timeline report reads only CUDA captures.** `.scripts/phase2_timeline_report.py` reads the CUDA kernel and CUDA API tables of an Nsight Systems export; a capture of the current build has none. The NVTX ranges themselves need a `GL_NVTX` build (*Detailed Phase 2 timeline observations*).
- **`RT_MAX_SECTIONS = 4096` is a hard cap.** Adding deeply nested scopes
 (the design anticipates two or three levels deep) can in principle
 exhaust the array. The class asserts on overflow per
 [Rule 19](../../../AGENTS.md); no silent dropping.
- **Per-call files do not support cross-call totals.** Each triggered phase-helper
 call rewrites the shared file from scratch; if the same LB hangs for two
 bursts in a row, only the second burst's table survives. This is by
 design (per-call scope is the contract) but means a longitudinal
 comparison requires `cp .rt/<chain>.log .rt/<chain>__burst1.log` by
 hand between bursts.

### Not exercised by tests

- The class itself ships with positive + negative unit tests under
 `src/tests/test_rt_tracker.cpp` (the finalize tree's line, wall, ratio,
 row shares and pool accounting in the `aggregate_finalize_*` tests, the
 record-kind accumulator in `record_kinds_attribute_each_record_to_its_kind`,
 the time-point trigger check in `refresh_if_triggered_tests_the_given_time`),
 and `disable_lb_split` has a
 default-false unit test in `src/tests/test_lb_split.cpp`. The
 `performElem2` call sites are exercised by hand (build with
 `RT_MEASUREMENT = 1` and `disable_lb_split: true`, lower the trigger, run
 `main.py`, inspect `.rt/`). There is no automated integration test
 verifying that the expected section labels appear, because the call
 boundaries are pure source-level annotations and any
 drift is caught by ordinary review.


### Operating-system CPU accounting

Selected opt-in scopes (the Phase 2 window `GL.Phase2` and the firing pool's workers `GL.Phase2.CpuWorker`) also read current-thread user/system CPU counters and emit `GL.Phase2.ThreadCpu.*` NVTX marks before closing. Windows uses `GetThreadTimes` and `QueryThreadCycleTime`; Linux uses `getrusage(RUSAGE_THREAD)` and explicitly has no cycle count. Failed operating-system calls assert. Disabled observation scopes make no accounting calls.

These CPU counters exclude periods when their thread is not executing, but include the observer itself. Units are nanoseconds; actual accounting resolution is supplied by the operating system and short scopes can report zero. Windows cycles are retained as cycles and never converted to seconds. `.scripts/phase2_timeline_report.py` / `thread_cpu_summary` subtracts nested measured scopes on the same thread for exclusive totals. Different threads can execute concurrently, so worker CPU seconds are not elapsed Phase 2 seconds; `W - C` for a scope (elapsed minus its thread's CPU seconds) is the time the thread did not execute, not every form of waiting, since an active wait still consumes CPU.


### GPU-route reconciliation and hardware counters — removed

The reconciliation of GPU runtime-call intervals with device activity and the hardware-counter method of the CUDA route went with the GPU route ([D-897](../40_decisions.md#d-897)); their last text is in the Git tag `gpu-hash-route-last`. Method references for the thread accounting above: [Microsoft thread CPU accounting](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getthreadtimes), [Microsoft scheduled cycle accounting](https://learn.microsoft.com/en-us/windows/win32/api/realtimeapiset/nf-realtimeapiset-querythreadcycletime).


### Broad labels and stale active paths

A parent runtime scope can include multiple sequential calls; its label does not attribute all self time to the named first call. The removed OR/contrapositive join formerly ran inside `SP_APPLY_EQUI_CLASSES` without inner timing boundaries. Current supporting implications are compiled and use ordinary disintegration. When live inspection is authorized, use native stacks and the tracker's complete block chain to locate any unobserved interval before proposing an optimization.

---

<!-- GL-PAGE-FOOTER -->
**Generative Logic** — © 2025-2026 Generative Logic UG (haftungsbeschränkt). Licensed under the Business Source License 1.1; production use requires a [commercial license](https://generative-logic.com/license). Source: [github.com/Generative-Logic/GL](https://github.com/Generative-Logic/GL) · Paper: [arxiv.org/abs/2508.00017](https://arxiv.org/abs/2508.00017)
