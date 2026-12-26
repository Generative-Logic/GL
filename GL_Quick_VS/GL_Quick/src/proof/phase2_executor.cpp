/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../logical_block/theorem_store.hpp"
#include "phase2_executor.hpp"
#include "../project_paths.hpp"
#include "../infra/peak_heap.hpp"
#include "../infra/phase2_trace.hpp"
#include "../infra/diagnostics_log.hpp"

#include "../parameters.hpp"
#include "../infra/hashburst_dump.hpp"
#include "../infra/rt_tracker.hpp"
#include "../infra/memory_census.hpp"
#include "../memory_infra/global_memory_manager.hpp"
#include "../memory_infra/scratch_arena.hpp"
#include "worker_context.hpp"
#include "../memory_infra/lb_deload.hpp"
#include "../memory_infra/deload_stats.hpp"
#include <iostream>
#include <fstream>
#include <array>
#include <numeric>
#include <algorithm>
#include <optional>
#include <utility>
#include <filesystem>
#include <stdexcept>
#include <deque>
#include <sstream>
#include <unordered_set>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#ifdef USE_MIMALLOC
#include <mimalloc.h>
#endif


namespace gl {

/// @brief Bind the phase2 executor operation inputs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param phase2CumulativeSeconds Borrowed double interface or state; must outlive this component.
/// @param phase2MeasuredIterations Borrowed uint64_t interface or state; must outlive this component.
/// @param requestGenerator The prover's request gates, read by the join engine; must outlive this component.
/// @param ruleEvaluator Borrowed HashRuleEvaluator interface or state; must outlive this component.
/// @param anchorID_ Borrowed std::string interface or state; must outlive this component.
/// @param logicalCores Borrowed unsigned interface or state; must outlive this component.
/// @param steward Borrowed std::unique_ptr interface or state; must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @param canonicalizer The prover's canonicalizer, read by the join engine's canonical-row assert; must outlive this component.
/// @return None; construction binds the supplied references.
Phase2Executor::Phase2Executor(const ProverParameters& parameters, double& phase2CumulativeSeconds, uint64_t& phase2MeasuredIterations, HashRequestGenerator& requestGenerator, HashRuleEvaluator& ruleEvaluator, std::string& anchorID_, unsigned& logicalCores, std::unique_ptr<MemorySteward>& steward, AdmissionMemory& admissionMemory, const Canonicalizer& canonicalizer) : parameters(parameters), phase2CumulativeSeconds(phase2CumulativeSeconds), phase2MeasuredIterations(phase2MeasuredIterations), ruleEvaluator(ruleEvaluator), anchorID_(anchorID_), logicalCores(logicalCores), steward(steward), admissionMemory(admissionMemory), joinFiring(parameters, ruleEvaluator, canonicalizer, requestGenerator) {}

/// @brief One burst part of phase 2 — the join fires the block, writing its
        ///        firing records to a per-part buffer.
        ///
        /// @details
        /// The inner unit of phase 2 — one `(LB, part)` task in `execute`'s
        /// flat executor pool, and the phase 2 of a join batch's block
        /// (`runJoinBlock`). Every batch matches by the join, so this fires the
        /// block by `JoinFiring::fireBlock`: a whole block as one part, or one
        /// of the parts of a block the work statistic flagged, which claim
        /// chunks of the block's numbered work from one shared counter.
        /// Each firing's deposit is captured onto the task's sealed-page record
        /// chain (`sealedPages.appendRecord`; it does **not** apply them — the
        /// per-LB finalize `performElemPhase2` hands all of an LB's sealed part
        /// sets, in part order, to `applyFiringRecords` after the pool join).
        /// The per-step delta clears are likewise NOT done here — the finalize
        /// clears them once per LB before the merge (so every part still reads
        /// the deltas it fires from). Read-only on the LB ([D-116]) so
        /// concurrent parts on one LB never race. The arena buffers are
        /// per-thread scratch (caller-owned, released at this function's exit),
        /// and `sealedPages` — records and their strings alike — is the task's
        /// own output slot.
        ///
        /// @param body          The shared LB (read for firing; deposits go to
        ///                      the sealed-page record chain, not the LB).
        /// @param coreId        Worker core id: the slot of the scratch arenas
        ///                      the join uses.
        /// @param partCount     Total concurrent parts of this LB this burst
        ///                      (`>= 1`); more than one exactly when the parts
        ///                      share `joinChunkClaims`.
        /// @param splitStump    The part's place among its siblings
        ///                      (`ordinal`, which the join packs into the doom
        ///                      line, and `total`); default for an unsplit
        ///                      block.
        /// @param sealedPages   This task's page set: record chain + the sealed
        ///                      strings/spans the records reference. Bound and
        ///                      `Filling` at entry; the caller seals it after
        ///                      this returns.
        /// @param doomLine      External per-LB packed (position, ordinal) doom
        ///                      line, shared by all the LB's parts (lives OUTSIDE
        ///                      the LB so the burst stays read-only on the LB).
        ///                      `kNoDoomLine` at burst start; the join lowers it
        ///                      by CAS-min to the chunk of a binding whose head
        ///                      `burstDeactivates`.
        /// @param joinChunkClaims The block's next free chunk of the join's
        ///                      numbered work, shared by the parts of a block
        ///                      the join fires split (`JoinFiring::fireBlock`);
        ///                      nullptr for an unsplit block.
        /// @return (void). The split-policy marker is this part's work figure
        ///         (`gl::HashRequestGenerator::growthMatchCount()`, the rows the
        ///         join tried), read by the worker from the thread_local right
        ///         after this call; `proveKernel` SUMS the LB's parts into its
        ///         total work, which the end-of-iteration `isStraggler` pass
        ///         consumes.
        /// @invariant Asserts that a split part carries its place among the
        ///            block's parts and an unsplit part none.
        /// @see `performElemPhase2` — the orchestrator that calls this and merges.
        /// @see `isStraggler` — consumes the LB's summed work.
        /// @see `JoinFiring::fireBlock` — the matcher.
void Phase2Executor::performElem2(const Memory& body, unsigned coreId,
    int partCount,
    const SplitStumpRef& splitStump,
    SealedPageSet& sealedPages,
    std::atomic<int64_t>& doomLine,
    std::atomic<int64_t>* joinChunkClaims) {

    // The burst reads the rule indexes: every staged install write was
    // flushed at its window's close (D-333), so this
    // slot's stagings are empty.
    assert(ruleStagings().slotIsEmpty(coreId)
        && "performElem2: staged rule-index writes reached the burst - a flush seam was missed");
    assert(partCount >= 1 && "performElem2: partCount is the LB's part count (>= 1)");
    assert((partCount == 1) == (joinChunkClaims == nullptr)
        && "performElem2: the parts of a split block share its chunk claims");
    // The doom line identifies its winner by the part's invocation ordinal; an
    // unsplit part is ordinal 0 of no siblings (default SplitStumpRef), a
    // split part one of the block's `partCount` parts.
    assert(((joinChunkClaims == nullptr)
            ? (splitStump.ordinal == 0 && splitStump.total == 0)
            : (splitStump.total == partCount && splitStump.ordinal < splitStump.total))
        && "performElem2: a part carries its place among the block's parts");

    // Per-call RT tracker home: the JOIN_FIRE_BLOCK scope below records into
    // the thread-local tracker this declares. Stripped to nothing when
    // RT_MEASUREMENT == 0. See D-110, I-59.
    RT_TRACKER_DECL(body);

    // Work counter reset: zero the per-part tally at the start of this part;
    // the join's work is added below and the worker reads it after this call
    // to drive the split policy. See D-109.
    gl::HashRequestGenerator::resetGrowthMatchCount();

    // The join engine: seeded joins over the block's rule pools and the
    // theorem store's sides, each with the novelty term of its batch: the
    // rules mailed this burst with a local row; all rules with a new local
    // row, or with a mail row and a local row; the local rules with a mail
    // row; the new local rules with any rows. Phase 3 discharges what the
    // burst proved (I-66); the burst only lowers the external `doomLine`.
    {
        RT_SCOPE_HERE("JOIN_FIRE_BLOCK");
        const int64_t work = joinFiring.fireBlock(body, coreId, sealedPages, doomLine,
            joinChunkClaims, static_cast<int32_t>(splitStump.ordinal));
        // The part's work figure for the split policy.
        gl::HashRequestGenerator::addGrowthMatchCount(work);
    }

    // Per-step delta clears are deliberately NOT done here. A later part of a
    // multi-part LB still reads the new local rule pool /
    // body.intLocalEncodedStatementsDelta; clearing per-part would wipe the
    // input the next part needs. performElemPhase2 clears them ONCE, after every part
    // and before the merge (D-126).

    // Return this slot's string and request-generation scratch blocks to the
    // pool and bump both generations, so any view that escaped this executor
    // asserts at its access site (I-116). No retention — the next executor on
    // this slot re-acquires lazily. performElem2 is single-exit, so this runs
    // on every path.
    releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), coreId);
}

/// @brief Build a block's shared Phase 2 join snapshot onto @p prepArena.
/// @details Delegates to `JoinFiring::prepareBlock` under `JOIN_FIRE_BLOCK` RT timing.
/// @param body      Read-only logic block.
/// @param prepArena Owner's generation scratch arena.
/// @param out       Prepared block snapshot populated onto @p prepArena.
/// @return Nothing.
void Phase2Executor::prepareJoinBlock(const Memory& body, ScratchArena& prepArena,
                                      JoinPreparedBlock& out) const {
    RT_TRACKER_DECL(body);
    RT_SCOPE_HERE("JOIN_FIRE_BLOCK");
    joinFiring.prepareBlock(body, prepArena, out);
}

/// @brief Fire one part of an already-prepared Phase 2 join snapshot on @p coreId.
/// @details Binds `WorkerContext::coreId`, calls `JoinFiring::firePreparedBlock`, and
/// optionally frees slot scratch before returning.
/// @param body              Read-only logic block.
/// @param prepared          Prebuilt immutable join snapshot.
/// @param coreId            Worker scratch slot.
/// @param sealedPages       Task's sealed page set.
/// @param doomLine          Shared atomic minimum termination line.
/// @param joinChunkClaims   Shared chunk counter, or `nullptr`.
/// @param ordinal           Part ordinal among workers.
/// @param releaseScratch    Whether to release scratch arenas/stagings before return.
/// @param onChunkAdvance    Optional owner hook invoked on chunk advance.
/// @param onChunkAdvanceCtx Opaque context passed to @p onChunkAdvance.
/// @return Binding work steps tried by this part.
int64_t Phase2Executor::firePreparedJoinPart(const Memory& body,
                                             const JoinPreparedBlock& prepared,
                                             unsigned coreId, SealedPageSet& sealedPages,
                                             std::atomic<int64_t>& doomLine,
                                             std::atomic<int64_t>* joinChunkClaims,
                                             int32_t ordinal, bool releaseScratch,
                                             void (*onChunkAdvance)(void*),
                                             void* onChunkAdvanceCtx) {
    assert(ruleStagings().slotIsEmpty(coreId)
        && "firePreparedJoinPart: staged rule-index writes reached the burst - a flush seam was missed");
    WorkerContext::setCoreId(static_cast<int>(coreId));
    RT_TRACKER_DECL(body);
    gl::HashRequestGenerator::resetGrowthMatchCount();
    int64_t work = 0;
    {
        RT_SCOPE_HERE("JOIN_FIRE_BLOCK");
        work = joinFiring.firePreparedBlock(body, prepared, coreId, sealedPages, doomLine,
                                            joinChunkClaims, ordinal, onChunkAdvance,
                                            onChunkAdvanceCtx);
        gl::HashRequestGenerator::addGrowthMatchCount(work);
    }
    if (releaseScratch) {
        releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), coreId);
    }
    return work;
}

/// @brief Whether an LB is a straggler that should split into parts next
        ///        iteration — the split TRIGGER.
        ///
        /// @details The idle-core fair-share test. `totalWork / cores` is the
        /// ideally-balanced per-core load for this iteration's active main-path LBs;
        /// an LB whose own work exceeds it is, alone, a makespan bottleneck that
        /// leaves cores idle, so parallelising it across `cores` is justified. The
        /// second clause is the setup break-even (`minSplitWork`): below it a
        /// part's share of the work is smaller than the fixed per-part setup, so
        /// splitting provably cannot help — this suppresses splitting when the whole
        /// iteration is trivially cheap. Fair-share is masking-resistant (one
        /// straggler lifts the bar by only `work / cores`) and self-limiting (at
        /// most `cores - 1` LBs can exceed it -> "a few"). Integer arithmetic only,
        /// so the verdict is a deterministic function of the (deterministic) work
        /// totals — the property that keeps two runs byte-identical. Pure function of
        /// its arguments; `static` so it is unit-testable without an analyzer.
        ///
        /// @param work         This LB's total work this iteration = sum of its
        ///                     parts' work figures (split-invariant, D-117; `>= 0`).
        /// @param totalWork    Sum of `work` over all active LBs (`>= 0`).
        /// @param cores        `logicalCores` (`>= 1`).
        /// @param minSplitWork The setup break-even floor (`>= 0`).
        /// @return `true` iff this LB should run split next iteration (its part
        ///         count from `JoinFiring::splitParts`); `false` to run it
        ///         unsplit.
        /// @see `execute` — the end-of-iteration stats pass that calls this.
        /// @see `Memory::numberOfParts` — the per-LB state this drives.
bool Phase2Executor::isStraggler(int64_t work, int64_t totalWork,
    int cores, int64_t minSplitWork) {
    assert(cores >= 1 && "isStraggler: cores is the machine core count (>= 1)");
    // Idle-core fair-share: an LB whose work alone exceeds the ideally-balanced
    // per-core load leaves cores idle, so splitting it across cores is justified.
    // The floor suppresses splitting a trivially cheap iteration (per-part work
    // below the fixed setup cost). Integer division -> deterministic verdict.
    const int64_t fairShare = totalWork / static_cast<int64_t>(cores);
    return work > fairShare && work >= minSplitWork;
}

/// @brief Phase 2 finalize — merge one LB's flat executor parts and drain
        ///        the staged buffers.
        ///
        /// @details
        /// The executors already ran in `proveKernel`'s **flat** (LB, part)
        /// work-stealing pool, each read-only on the LB
        /// ([D-116]) and appending its records to its own sealed page set;
        /// `proveKernel` hands this LB's sealed part sets in part order and
        /// calls this once per LB after the pool join. Reads `isActive` (the
        /// phase-1 absorb may have discharged the LB, in which case it generated
        /// no executor tasks and `partCount` is 0): if active, clears the
        /// per-step delta containers once and merges via the deterministic
        /// `joinChunk`-order `applyFiringRecords` (partition- and
        /// thread-order-independent, [D-117]). Always drains the staged
        /// algebra-admission and integration-prep buffers
        /// (`drainAdmissionKeysAlgebra` / `drainDeferredIntegrationPreps`) before
        /// phase 3's post-burst absorb. Single-LB — `proveKernel` runs it as an
        /// across-LB sweep (I-28-safe), so it may freely mutate `body`. The split
        /// decision (which LBs are stragglers next iteration) lives in
        /// `proveKernel`'s end-of-iteration stats pass via `isStraggler`, NOT here;
        /// every burst runs to completion, so `performElemPhase2` always applies a
        /// COMPLETE burst (D-201). With `RT_MEASUREMENT` on, each call owns one
        /// runtime tracker whose sections form the aggregate's finalize tree
        /// (root section `PH2_FINALIZE`, I-59).
        ///
        /// @param body      The LB being finalized.
        /// @param parts     This LB's sealed part sets in part order; the
        ///                  records ride each set's chain (merged in deterministic
        ///                  `joinChunk` order by `applyFiringRecords`).
        /// @param partCount Number of part sets (`0` for a phase-1-discharged
        ///                  LB — nothing to merge, drains still run).
        /// @param doomLine  The LB's final packed doom line (`kNoDoomLine` when
        ///                  no doom trigger fired this burst). When set, the
        ///                  merge takes ONLY the winning part's chain — the part
        ///                  named by `doomLineOrdinal` — and the other parts'
        ///                  records are discarded unread (sound: the trigger
        ///                  guarantees phase 3 discharges the LB, so sibling
        ///                  records are wasted-once-doomed).
        /// @return (void)
        /// @see `performElem2` — the per-part executor that ran in the flat pool.
        /// @see `applyFiringRecords` — the deterministic chunk-order deposit merge.
        /// @see `isStraggler` — the split trigger (applied in `proveKernel`).
void Phase2Executor::performElemPhase2(Memory& body,
    SealedPageSet* const* parts, int32_t partCount,
    int64_t doomLine) {
    gl::Phase2TraceScope phase2FinalizeTrace("GL.Phase2.Finalize", partCount);
    // One runtime tracker per finalize call (I-59). Its sections, and every
    // thread-tracker scope the steps below reach, record under the root
    // PH2_FINALIZE: the aggregate's finalize tree.
    RT_TRACKER_DECL(body);
    RT_SCOPE("PH2_FINALIZE");
    // Per-LB finalize of the FLAT executor pool: apply this LB's captured firing
    // records and drain the per-burst admission / integration staging. The
    // executors already ran in proveKernel's flat (LB, part) sweep, each read-only
    // on its LB (D-116) and appending its records to its own sealed page set;
    // `parts` hands THIS LB's sealed part sets in part order. This step is
    // single-LB and runs after the pool join, so it may freely mutate the LB. The
    // split decision (which LBs are stragglers next iteration) lives in proveKernel's
    // end-of-iteration stats pass via isStraggler, not here.

    // ENTRANCE isActive gate. performElemPhase1's absorb may have discharged the
    // LB (primed/CE contradiction, vacuous-truth induction step, toBeProved
    // match), flipping body.isActive=false; such an LB generated no executor
    // tasks, so partCount is 0 and the merge is skipped. Only the merge stages
    // admission, integration and demand records, so the drains below find
    // nothing to replay for it (asserted in the else branch).
    if (body.isActive) {
        // Per-step delta clears — ONCE per LB, before the merge (kept here, not
        // in performElem2, so a later part's request generation still sees the
        // deltas; D-126). Pre-merge, so admissionKeysAlgebra
        // / deferredIntegrationPreps are reset before applyFiringRecords fills
        // them.
        {
            RT_SCOPE("FIN_DELTA_CLEARS");
            body.intLocalEncodedStatementsDelta.clear();
            // The new local rule pool and its premise patterns.
            body.lbMemory.localDeltaPremisePatterns.resetToFresh();
            body.lbMemory.localDeltaPremisePatternsOwnerlessPending = false;
            body.joinRules.resetPool(JoinRuleStore::kPoolNewLocal);
            body.admissionKeysAlgebra.clear();
            body.deferredIntegrationPreps.clear();
            body.admissionKeysOrdis2.clear();
            body.catchPermissionRecords.clear();
        }

        // Merge the parts' captured deposits in deterministic joinChunk order
        // with producer/finalize deduplication (D-938): the
        // same firing SET merges identically regardless of how it was split or
        // in what thread order parts completed. Bracket-lemma heads still sort
        // canonically so Phase 2 execution stays deterministic.
        //
        // Doom line set: the join stopped the block this burst, at the chunk
        // of the lexicographic-minimum (chunk, ordinal) trigger — a pure
        // function of the block's numbered work. The merge takes the records
        // up to that chunk from every part and leaves the later ones out: the
        // trigger guarantees phase 3 discharges the LB, so later records are
        // wasted-once-doomed, and the cut keeps the merged set deterministic
        // whichever part fired a record.
        RT_SCOPE("FIN_APPLY_FIRING_RECORDS");
        if (doomLine != kNoDoomLine) {
            // The join numbers its work in chunks, and a block's parts fire
            // disjoint chunks: the records up to the stop line's chunk, from
            // every part, are the records the unsplit block fires before it
            // stops.
            assert(partCount > 0
                && "performElemPhase2: a doom trigger implies a fired part");
            const int64_t lastChunk = doomLinePosition(doomLine);
            assert(lastChunk >= 0 && lastChunk <= INT32_MAX
                && "performElemPhase2: the stop line's chunk fits the record field");
            ruleEvaluator.applyFiringRecords(body, parts, partCount,
                                             static_cast<int32_t>(lastChunk));
        } else {
            ruleEvaluator.applyFiringRecords(body, parts, partCount);
        }
    } else {
        // Every finalize ends by clearing the staged records, and only the
        // merge above stages them. So a block that phase 1 discharged has
        // none, whatever discharged it (a registered contradiction, a
        // vacuous-truth or goal closure, a counterexample refutation), and
        // the drains below find nothing: a registered contradiction block
        // does no further work here (D-816).
        assert(body.admissionKeysAlgebra.empty()
            && body.deferredIntegrationPreps.empty()
            && body.admissionKeysOrdis2.empty() && body.catchPermissionRecords.empty()
            && "performElemPhase2: a block discharged in phase 1 has no staged records");
    }

    // Quiescence (D-194): admission-map churn this burst is a
    // mutation the phase-3 statement-count diff cannot see — a marker firing
    // registers an admission template without depositing a statement, yet it can
    // enable a fresh it_/int_ admission (and thus a firing) next burst. Flag it
    // so the LB stays awake. Read while the staging vectors still hold this
    // burst's records, before the drains below consume them.
    if (!body.admissionKeysAlgebra.empty() || !body.deferredIntegrationPreps.empty()
        || !body.admissionKeysOrdis2.empty() || !body.catchPermissionRecords.empty())
        body.mutatedThisBurst = true;

    // Drain the per-burst admission / integration / demand records (replay
    // in firing order before phase 3's post-burst standardProcessing
    // absorb). Run for every LB, active or discharged in phase 1. Each
    // drain's `iter` is its staged record count.
    {
        RT_SCOPE("FIN_DRAIN_ALGEBRA");
        RT_NOTE_ITERATIONS(static_cast<int64_t>(body.admissionKeysAlgebra.size()));
        admissionMemory.drainAdmissionKeysAlgebra(body);
    }
    {
        RT_SCOPE("FIN_DRAIN_INTEGRATION");
        RT_NOTE_ITERATIONS(static_cast<int64_t>(body.deferredIntegrationPreps.size()));
        admissionMemory.drainDeferredIntegrationPreps(body);
    }
    {
        RT_SCOPE("FIN_DRAIN_ORDIS2");
        RT_NOTE_ITERATIONS(static_cast<int64_t>(body.admissionKeysOrdis2.size()));
        admissionMemory.drainAdmissionKeysOrdis2(body);
    }
    // The permissions the catch gate rules fired wake the parked
    // candidates of their catchers (D-880).
    {
        RT_SCOPE("FIN_DRAIN_CATCH_PERMISSIONS");
        RT_NOTE_ITERATIONS(static_cast<int64_t>(body.catchPermissionRecords.size()));
        admissionMemory.drainCatchPermissions(body);
    }
    // Route 7 reads facts, not demands: a value witness of a weak step block
    // parked before its function's statement or its index's successor fact
    // arrived wakes here (D-887).
    {
        RT_SCOPE("FIN_STEP_VALUE_WAKE");
        admissionMemory.wakeStepFunctionValues(body);
    }

    // The drained staging vectors carried sealed views into the tasks' page
    // sets; clear them NOW, before the post-join sweep frees the pages, so
    // no dangling view ever sits in a Memory container — and no staging can
    // leak across iterations into a later drain whose pages are long freed.
    // (The pre-merge clears above remain: they keep the D-126 delta contract
    // of an active block. An inactive block has nothing staged, as the else
    // branch above asserts.)
    RT_SCOPE("FIN_STAGING_CLEARS");
    body.admissionKeysAlgebra.clear();
    body.deferredIntegrationPreps.clear();
    body.admissionKeysOrdis2.clear();
    body.catchPermissionRecords.clear();

}

/// @brief Execute and finalize the current burst's phase-two work.
/// @details One flat work-stealing pool fires every active block's parts by
/// the join (`performElem2`), a second pool finalizes every block
/// (`performElemPhase2`), and a single-threaded pass sets each block's split
/// for the next iteration (`isStraggler`). The caller retains the trace
/// lifetime and joins phase one before this call.
/// @param active Logical blocks selected at the burst boundary.
/// @param workers Existing worker count.
/// @param phase2TraceCall Existing trace sequence identifier.
/// @param phase2Started Start time captured after phase one.
/// @param phase2Trace Caller-owned trace finished at the boundary.
/// @param trapPh2Ns Per-block phase-two timings when runtime measurement is enabled.
/// @param trapFinNs Per-block finalization timings when runtime measurement is enabled.
/// @param trapWork Per-block work totals when runtime measurement is enabled.
/// @return Nothing.
/// @invariant All executor and finalizer workers join before returning.
void Phase2Executor::execute(const std::vector<Memory*>& active, unsigned workers, uint64_t phase2TraceCall, std::chrono::steady_clock::time_point phase2Started, Phase2TraceScope& phase2Trace
#if RT_MEASUREMENT
, std::vector<int64_t>& trapPh2Ns, std::vector<int64_t>& trapFinNs, std::vector<int64_t>& trapWork
#endif
) {
    if (gl::phase2TraceEnabled()) {
        const std::lock_guard<std::mutex> diagnosticsLock(diagnosticsLogMutex());
        diagnosticsLog() << "[PHASE2-IDENTITY] call=" << phase2TraceCall
            << " anchor=" << anchorID_
            << " measured_iteration=" << phase2MeasuredIterations + 1 << '\n';
        for (std::size_t li = 0; li < active.size(); ++li) {
            diagnosticsLog() << "[PHASE2-LB] call=" << phase2TraceCall
                << " li=" << li << " chain=";
            for (const Memory* p = active[li]; p != nullptr; p = p->parentMemory) {
                if (p != active[li]) diagnosticsLog() << " <- ";
                const std::string key = p->exprKey();
                diagnosticsLog() << (key.empty() ? "(root)" : key);
            }
            diagnosticsLog() << '\n';
        }
    }


    // Phase 2 opens TWO working-set windows (D-196): an EXECUTOR window over
    // the real dispatch atomic (`next` over the flat `execOrder` task list —
    // the parts of a split LB repeat its entry: the enqueue dedup and the
    // claim CAS collapse them, and split LBs are ineligible victims anyway),
    // then, after the executor join, a FINALIZE window over `nextLi` /
    // `active`. The steward thus sees the heaviest phase and prefetches and
    // evicts in real time instead of every phase-2 reload running inline on
    // workers. The unified handshake uses the single stewardClaim word.

    // ---- Phase 2: FLAT executor pool + per-LB finalize ----
    // FLAT parallelism, never nested: one work-stealing pool over the flat list of
    // (LB, part) executor tasks. No LB spawns sub-threads, so the cores are never
    // oversubscribed by nesting. With the read-only fixpoint (D-116), distinct
    // tasks on one LB only READ it (the shared NameMap is read via lookup) and each
    // writes its OWN sealed page set's record chain, so same-LB tasks never race;
    // tasks on different LBs are independent.
    //
    // The split is decided BEFORE the iteration (the end-of-iteration stats pass
    // below, D-201): a straggler (numberOfParts > 1) runs as that many parts, which
    // claim chunks of the LB's numbered work from one shared counter
    // (`JoinFiring::fireBlock`), so the parts end together whatever the chunks
    // cost. The merge is partition-independent (applyFiringRecords sorts,
    // D-117 / I-77), so how a block was split cannot matter.
    //
    // disable_lb_split and the incubator run UNSPLIT; the CE filter is unaffected
    // (its own single-part loop in filter.cpp).
    struct ExecTask {
        Memory* lb;
        std::size_t li;          // index into `active`
        int partCount;           // concurrent parts of this LB this burst
        SplitStumpRef part;      // the part's place among them; default when unsplit
        std::atomic<int64_t>* doomLine;  // the LB's shared packed (position, ordinal) stop line
        std::atomic<int>* partsLeft;
        std::atomic<int64_t>* joinChunkClaims = nullptr;  // a split LB's shared chunk counter
    };
    const bool joinSplit = parameters.lb_split && !parameters.disable_lb_split
        && parameters.join_block_split;
    // A straggler splits into at most logicalCores parts, so the whole-machine
    // core count bounds the per-LB part count (Rule 19 -- a machine past the
    // named constant stops HERE).
    assert(static_cast<int>(logicalCores) <= gl::HashRequestGenerator::kMaxSplitParts
        && "logicalCores exceeds kMaxSplitParts - raise the named constant "
           "deliberately for a machine with more cores than the ceiling");

    if (!active.empty()) {
    const std::size_t M = active.size();
    // Per-LB phase-2 early-exit doom lines, EXTERNAL to the LB so the hashburst
    // stays strictly read-only on it (I-66). One packed (position, ordinal)
    // atomic per LB, shared by all its parts and lowered only by CAS-min; sized
    // once so the &doomLines[li] handed to tasks stay stable (the vector is
    // never resized; std::atomic is not movable).
    std::vector<std::atomic<int64_t>> doomLines(M);
    // Per-LB next free chunk of the join's numbered work, shared by the
    // parts of a split LB; like the doom lines, external to the LB.
    std::vector<std::atomic<int64_t>> joinChunkClaims(M);
    // Per-LB remaining-parts counter (working-set pager): each executor part
    // decrements it after sealing, and the part that drops it to zero releases the
    // LB's claim to Idle -- so an executor-done LB becomes deloadable immediately,
    // bounding the phase-2 resident set to the working set (I-114).
    std::vector<std::atomic<int>> partsRemaining(M);
    for (std::size_t li = 0; li < M; ++li) {
        doomLines[li].store(kNoDoomLine, std::memory_order_relaxed);
        joinChunkClaims[li].store(0, std::memory_order_relaxed);
        partsRemaining[li].store(0, std::memory_order_relaxed);
    }

    // One sealed record set per task. Deque: SealedPageSet is non-movable, so
    // the views' owner pointers stay stable (D-164).
    std::deque<SealedPageSet> pageStore;
    std::vector<std::vector<SealedPageSet*>> keptParts(M);
    // Per-LB total work this iteration = SUM of its parts' work figures
    // (split-invariant, D-117) -- the straggler classifier's input (the end-of-
    // iteration stats pass below). lbMaxSub is the busiest single part, kept only
    // for the split-ineffective self-control report.
    std::vector<int64_t> lbTotalSub(M, 0);
    std::vector<int64_t> lbMaxSub(M, 0);
    // Doom-line latch: 1 when any of this LB's parts hit a burst early-exit
    // (a burstDeactivates trigger). An early-exited part stops at a
    // timing-dependent overshoot past the published line in its own stream
    // (I-191 protects the merged CONTENT, not the tallies), so a doomed LB's
    // work tally is not a deterministic work figure — the straggler statistic
    // below excludes it. Whether a doom trigger fires at all IS deterministic
    // (the winning line's position is always reached by its part), so the
    // exclusion keeps the split set a pure function of proof state (I-160).
    std::vector<char> lbDoomed(M, 0);

    // Task build. A straggler (numberOfParts > 1, set last iteration by the stats
    // pass below) dispatches one part per numberOfParts; every other LB one
    // unsplit part.
    std::vector<ExecTask> tasks;
    for (std::size_t li = 0; li < M; ++li) {
        Memory* b = active[li];
        if (!b->isActive) continue;  // discharged in phase 1 -> no executor tasks
        if (joinSplit && b->numberOfParts > 1) {
            const NameId parts = static_cast<NameId>(b->numberOfParts);
            for (NameId k = 0; k < parts; ++k)
                tasks.push_back(ExecTask{ b, li,
                    /*partCount=*/static_cast<int>(parts), SplitStumpRef{ k, parts },
                    &doomLines[li], &partsRemaining[li], &joinChunkClaims[li] });
            continue;
        }
        tasks.push_back(ExecTask{ b, li,
            /*partCount=*/1, SplitStumpRef{},
            &doomLines[li], &partsRemaining[li] });
    }
    for (const ExecTask& t : tasks)
        partsRemaining[t.li].fetch_add(1, std::memory_order_relaxed);

    gl::Phase2TraceScope phase2PassTrace("GL.Phase2.Pass", 1);
    if (gl::phase2TraceEnabled()) {
        const std::lock_guard<std::mutex> diagnosticsLock(diagnosticsLogMutex());
        for (std::size_t task = 0; task < tasks.size(); ++task)
            diagnosticsLog() << "[PHASE2-TASK] call=" << phase2TraceCall
                << " pass=1 task=" << task << " li=" << tasks[task].li
                << " parts=" << tasks[task].partCount << '\n';
    }

    for (std::size_t i = 0; i < tasks.size(); ++i) pageStore.emplace_back();
    // Per-(LB, part) work tally: each worker reads
    // gl::HashRequestGenerator::growthMatchCount() right after its performElem2
    // returns (the rows this part's join tried). See D-109.
    std::vector<int64_t> taskSubMatches(tasks.size(), 0);
#if RT_MEASUREMENT
    // [RT phase measurement] per-task compute wall time (the burst call only;
    // claim/load IO excluded).
    std::vector<int64_t> taskNs(tasks.size(), 0);
#endif
    // Flat executor order for the pager window: one entry per task.
    std::vector<Memory*> execOrder;
    execOrder.reserve(tasks.size());
    for (const ExecTask& t : tasks) execOrder.push_back(t.lb);

    if (!tasks.empty()) {
        std::atomic<std::size_t> next{ 0 };
        // EXECUTOR window: the pool's real dispatch atomic is the pager cursor,
        // so the steward prefetches upcoming tasks' LBs and evicts behind the
        // executor sweep in real time.
        gl::memory_census::markPhase(gl::PoolPhase::Phase2Execute);
        steward->beginPhaseWindow(/*phase=*/2, &next, &execOrder, workers,
                                  lbdeload::kDeloadDirectory);
        auto worker = [this, &tasks, &pageStore, &taskSubMatches,
#if RT_MEASUREMENT
                       &taskNs,
#endif
                       &next, workers, phase2TraceCall](unsigned coreId) {
            const unsigned cid = workers ? (coreId % workers) : 0U;
            // The phase-2 executor pool runs in parallel like phases 1/3, so
            // publish this worker's slot. Every gl::WorkerContext::coreId()-resolved per-slot
            // arena consumer reached from performElem2 must pick THIS worker's
            // slot, not the single reserved slot every unpublished worker would
            // share (that slot is single-threaded-only).
            gl::WorkerContext::setCoreId(static_cast<int>(cid));
            gl::Phase2TraceScope phase2WorkerTrace("GL.Phase2.CpuWorker", phase2TraceCall, gl::phase2TraceEnabled(), true);
            for (;;) {
                std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= tasks.size()) break;
                const ExecTask& t = tasks[i];
                gl::Phase2TraceScope phase2CpuTaskTrace("GL.Phase2.CpuTask", i);
                // Unified working-set handshake: claim this LB so the steward
                // will not deload it under us, reloading if it is cold. A split
                // sibling that already owns it returns immediately (resident).
                steward->claimAndLoadForWork(*t.lb, /*phase=*/2,
                                             lbdeload::kDeloadDirectory);
                // The task's exclusive write window on its page set opens here
                // and closes at the seal below -- the records' strings then cross
                // the pool join read-only.
                SealedPageSet& ps = pageStore[i];
                ps.bind(&staticMemory());
#if RT_MEASUREMENT
                // [RT phase measurement] compute wall time of this
                // task; index i belongs to exactly this worker (race-free).
                const auto trapT0 = std::chrono::steady_clock::now();
#endif
                // A burst part: an unsplit LB, or one part of a straggler. Runs
                // to completion unless the LB's doom line stops it at a
                // deterministic chunk.
                performElem2(*t.lb, cid, t.partCount, t.part, ps,
                             *t.doomLine, t.joinChunkClaims);
                ps.seal();
                taskSubMatches[i] = gl::HashRequestGenerator::growthMatchCount();
#if RT_MEASUREMENT
                // [RT phase measurement]
                taskNs[i] = std::chrono::duration_cast<
                    std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - trapT0).count();
#endif
                // Last part of this LB to finish releases its claim to Idle (all
                // parts have sealed -> no part still reads it), so the steward may
                // now deload it. The finalize re-claims + reloads it.
                if (t.partsLeft->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    assert(t.lb->stewardClaim.load(std::memory_order_relaxed)
                               == static_cast<uint8_t>(
                                      Memory::StewardClaim::WorkerOwned)
                           && "phase-2 executor release of an LB not held "
                              "WorkerOwned");
                    t.lb->stewardClaim.store(
                        static_cast<uint8_t>(Memory::StewardClaim::Idle),
                        std::memory_order_release);
                }
            }
            };
        gl::Phase2TraceScope phase2CpuPoolTrace("GL.Phase2.CpuPool", 1);
        std::vector<std::thread> pool;
        pool.reserve(workers);
        for (unsigned t = 0; t < workers; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();
        // Close the executor window at its join (its cursor and order die with
        // this block; queued stale tasks drop on the generation).
        steward->endPhaseWindow();
    }

    // Latch the doom lines (post-join relaxed loads see the final CAS-min
    // values).
    for (std::size_t li = 0; li < M; ++li)
        if (doomLines[li].load(std::memory_order_relaxed) != kNoDoomLine)
            lbDoomed[li] = 1;

    // ---- Keep every part, single-threaded: its records go to its LB's
    // finalize, its work figure to its LB's split-invariant TOTAL (the
    // straggler classifier's input); lbMaxSub tracks the busiest single part
    // for the split-ineffective report ----
    gl::Phase2TraceScope phase2PassOutputsTrace("GL.Phase2.PassOutputs", 1);
    for (std::size_t i = 0; i < tasks.size(); ++i) {
        const ExecTask& t = tasks[i];
        const std::size_t li = t.li;
#if RT_MEASUREMENT
        trapPh2Ns[li] += taskNs[i];
#endif
        keptParts[li].push_back(&pageStore[i]);
        lbTotalSub[li] += taskSubMatches[i];
        if (taskSubMatches[i] > lbMaxSub[li]) lbMaxSub[li] = taskSubMatches[i];
    }
    phase2PassOutputsTrace.finish();

    // ---- Finalize every LB ----
    gl::Phase2TraceScope phase2FinalizeSweepTrace("GL.Phase2.FinalizeSweep", 1);
    {
        std::atomic<std::size_t> nextLi{ 0 };
        // FINALIZE window: nextLi is a real fetch_add dispatch cursor over
        // `active` -- the pager tracks the finalize sweep like phases 1/3.
        gl::memory_census::markPhase(gl::PoolPhase::Phase2Finalize);
        steward->beginPhaseWindow(/*phase=*/2, &nextLi, &active, workers,
                                  lbdeload::kDeloadDirectory);
        auto finalizeWorker = [this, &active, &keptParts, &doomLines, &nextLi
#if RT_MEASUREMENT
                               , &trapFinNs
#endif
                               ](unsigned tIdx) {
            // The finalize pool runs in parallel like phases 1/3, so publish this
            // worker's slot. The per-slot scratch / gen arenas reached deep in the
            // drains must pick THIS worker's arena, not the single reserved slot
            // every worker would otherwise share. For the same reason the worker
            // is a parallel worker: a goal registered here whose admission seed
            // climbs to an ancestor block is sealed for the barrier's drain
            // instead of written into that block while its own finalize may run
            // on another worker (I-28, AdmissionMemory::updateAdmissionMap3).
            gl::WorkerContext::setCoreId(static_cast<int>(tIdx));
            gl::WorkerContext::setParallelWorkerPhase(true);
#if RT_MEASUREMENT
            // The finalize calls of this worker count against the pool's
            // registered wall (the aggregate's finalize line).
            gl::rt_tracker::setRtFinalizePoolThread(true);
#endif
            for (;;) {
                const std::size_t li = nextLi.fetch_add(1, std::memory_order_relaxed);
                if (li >= active.size()) break;
                Memory* b = active[li];
                // Make the LB resident before finalize writes it: an active LB was
                // released to Idle by its last executor part; an inactive one (no
                // executor task) may be cold. The handshake reloads it.
                steward->claimAndLoadForWork(
                    *b, /*phase=*/2, lbdeload::kDeloadDirectory);
                // Hand the LB's sealed part sets, in part order, to the finalize
                // (applyFiringRecords reads each chain in append order, then
                // sorts - the merge is partition-independent). Empty for a
                // phase-1-discharged LB: nothing deposits. The LB's final doom
                // line rides along: when a doom trigger fired, the finalize
                // merges the records up to its chunk. The pool has joined, so
                // this relaxed load sees the final CAS-min value.
                const int count = static_cast<int>(keptParts[li].size());
                assert(count <= gl::HashRequestGenerator::kMaxSplitParts
                    && "LB part count exceeds kMaxSplitParts - raise the named "
                       "constant deliberately, never cap the split silently");
#if RT_MEASUREMENT
                // [RT phase measurement] finalize wall time; each li
                // is finalized by exactly one worker (race-free).
                const auto trapT0 = std::chrono::steady_clock::now();
#endif
                gl::Phase2TraceScope phase2LbFinalizeTrace("GL.Phase2.LBFinalize", li, gl::phase2TraceEnabled(), true);
                performElemPhase2(*b, keptParts[li].data(), count,
                                  doomLines[li].load(std::memory_order_relaxed));
#if RT_MEASUREMENT
                trapFinNs[li] += std::chrono::duration_cast<
                    std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - trapT0).count();
#endif
                // Phase 2 is done with this LB: release the claim so the steward
                // may reclaim it.
                assert(b->stewardClaim.load(std::memory_order_relaxed)
                           == static_cast<uint8_t>(
                                  Memory::StewardClaim::WorkerOwned)
                       && "phase-2 finalize release of an LB not held WorkerOwned");
                b->stewardClaim.store(
                    static_cast<uint8_t>(Memory::StewardClaim::Idle),
                    std::memory_order_release);
                // The finalize task is over: hand this slot's scratch
                // blocks back to the pool (no retention across tasks).
                releaseSlotScratch(scratchArenas(), genScratchArenas(),
                                   ruleStagings(), tIdx);
            }
#if RT_MEASUREMENT
            gl::rt_tracker::setRtFinalizePoolThread(false);
#endif
            gl::WorkerContext::setParallelWorkerPhase(false);
            };
        std::vector<std::thread> pool;
        pool.reserve(workers);
#if RT_MEASUREMENT
        // [RT phase measurement] the finalize pool's elapsed time: the
        // finalize tree's wall in the aggregate.
        const auto finalizePoolStarted = std::chrono::steady_clock::now();
#endif
        for (unsigned t = 0; t < workers; ++t) pool.emplace_back(finalizeWorker, t);
        for (auto& th : pool) th.join();
#if RT_MEASUREMENT
        gl::rt_tracker::addRtFinalizeWallSeconds(std::chrono::duration<double>(
            std::chrono::steady_clock::now() - finalizePoolStarted).count());
#endif
        steward->endPhaseWindow();
        // Records consumed -- free the parts' pages in one sweep. After this
        // point any straggler view asserts at its access site.
        for (const std::vector<SealedPageSet*>& sets : keptParts)
            for (SealedPageSet* set : sets) set->freePages();
    }
    phase2FinalizeSweepTrace.finish();
    phase2PassTrace.finish();

    // ---- End-of-iteration straggler classification (the split TRIGGER) ----
    // Set each LB's split for the NEXT iteration from this iteration's completed,
    // deterministic work totals. work(L) = sum of L's parts' work figures
    // (split-invariant, D-117). A straggler is an LB whose work exceeds the ideally-
    // balanced per-core load T / logicalCores (so it alone leaves cores idle) AND
    // clears the setup break-even floor; it runs as `JoinFiring::splitParts` parts
    // next iteration, every other LB unsplit. Integer arithmetic only, over a
    // fixed-order single-threaded sweep -> the split set is a deterministic function
    // of proof state (two runs stay byte-identical). Recomputed every iteration, so an
    // LB whose work falls back below the bar returns to unsplit. A doomed LB
    // (burst early-exit) contributes NOTHING: its tally was cut at a
    // timing-dependent overshoot, so folding it into T (or classifying it)
    // would make the statistic — and any borderline straggler verdict —
    // a race outcome.
    if (joinSplit) {
        updateStragglerSplits(active, lbTotalSub, lbMaxSub, lbDoomed);
    }
#if RT_MEASUREMENT
    // [RT phase measurement] carry the split-invariant work totals out
    // to the post-phase-3 report (lbTotalSub is scoped to this block).
    for (std::size_t li = 0; li < M; ++li) trapWork[li] = lbTotalSub[li];
#endif
    if (gl::phase2TraceEnabled()) {
        const std::lock_guard<std::mutex> diagnosticsLock(diagnosticsLogMutex());
        for (std::size_t li = 0; li < M; ++li)
            diagnosticsLog() << "[PHASE2-LB-WORK] call=" << phase2TraceCall
                << " li=" << li << " work=" << lbTotalSub[li] << '\n';
    }

    }  // active non-empty

    phase2Trace.finish();
    const double phase2IterationSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - phase2Started).count();
    phase2CumulativeSeconds += phase2IterationSeconds;
    ++phase2MeasuredIterations;
    diagnosticsLog() << "[PHASE2-TIMING] iteration_seconds=" << phase2IterationSeconds
              << " cumulative_seconds=" << phase2CumulativeSeconds
              << " iterations=" << phase2MeasuredIterations
              << " active_logical_blocks=" << active.size() << std::endl;
#if RT_MEASUREMENT
    gl::rt_tracker::addRtPhaseWallSeconds(2, phase2IterationSeconds);
#endif

#ifdef USE_MIMALLOC
    // Return the heap Phase 2 freed (its task lists and their scratch,
    // allocated and freed on this thread) to the operating system before
    // phase 3, instead of letting the allocator keep it committed and resident
    // until the next Phase 2 reuses it (D-426).
    mi_collect(true);
#endif
}

/// @brief Update each active block's split count for the next burst from
///        completed Phase 2 work totals.
///
/// @details
/// Runs single-threaded at the end of a burst once all workers have joined.
/// Sums the deterministic work figures of non-doomed blocks, tests each
/// block against the idle-core fair-share trigger (`isStraggler`) with the
/// maximum of `parameters.min_split_work` and `JoinFiring::kSplitMinimumWork`,
/// assigns `JoinFiring::splitParts` or `1`, and writes `[SPLIT]` onset or
/// ineffective diagnostics to the diagnostics log.
///
/// @param active      Active logical blocks of the completed burst.
/// @param lbTotalSub  Per-block summed work totals (aligned with @p active).
/// @param lbMaxSub    Per-block busiest-part work totals (aligned with @p active).
/// @param lbDoomed    Per-block doom flags (non-zero when burstDeactivates fired).
/// @return Nothing.
/// @invariant All vector parameters share @p active.size(); deterministic
///            function of proof state.
/// @see isStraggler, execute, Prover::executeFusedBurst.
void Phase2Executor::updateStragglerSplits(const std::vector<Memory*>& active,
                                           const std::vector<int64_t>& lbTotalSub,
                                           const std::vector<int64_t>& lbMaxSub,
                                           const std::vector<char>& lbDoomed) {
    const std::size_t M = active.size();
    assert(lbTotalSub.size() == M && lbMaxSub.size() == M && lbDoomed.size() == M
        && "updateStragglerSplits: per-LB arrays must match active.size()");
    int64_t T = 0;
    for (std::size_t li = 0; li < M; ++li)
        if (!lbDoomed[li]) T += lbTotalSub[li];
    const int64_t fairShare = T / static_cast<int64_t>(logicalCores);
    std::ostream& splitLog = diagnosticsLog();
    for (std::size_t li = 0; li < M; ++li) {
        if (lbDoomed[li]) {
            active[li]->numberOfParts = 1;
            continue;
        }
        const int64_t minimumWork =
            std::max<int64_t>(static_cast<int64_t>(parameters.min_split_work),
                              JoinFiring::kSplitMinimumWork);
        const bool straggler = gl::Phase2Executor::isStraggler(
            lbTotalSub[li], T, static_cast<int>(logicalCores), minimumWork);
        const bool wasUnsplit = active[li]->numberOfParts == 1;
        active[li]->numberOfParts = straggler
            ? JoinFiring::splitParts(lbTotalSub[li], static_cast<int>(logicalCores))
            : 1;
        if (straggler && wasUnsplit)
            splitLog << "[SPLIT] straggler: work=" << lbTotalSub[li]
                     << " T=" << T
                     << " parts=" << active[li]->numberOfParts
                     << " lb=" << active[li]->exprKey() << "\n";
        if (straggler && lbMaxSub[li] > fairShare)
            splitLog << "[SPLIT] ineffective: work=" << lbTotalSub[li]
                     << " maxPart=" << lbMaxSub[li]
                     << " parts=" << active[li]->numberOfParts
                     << " fairShare=" << fairShare
                     << " lb=" << active[li]->exprKey() << "\n";
    }
}

/// @brief Run Phase 2 (fire + finalize) of one unsplit block on the calling worker.
///
/// @details
/// Executes `performElem2` (if active) into a task-local `SealedPageSet`,
/// merges and drains via `performElemPhase2`, frees the sealed pages, and
/// releases per-slot scratch arenas. When @p manageClaim is true, claims and
/// loads the block under phase 2 before firing and releases the claim to `Idle`
/// on exit; when false, the caller already holds `WorkerOwned` on this thread
/// (e.g., inside a fused Phase 1+2+3 single-claim burst) and retains ownership
/// on return.
///
/// @param body                The block to fire and finalize.
/// @param coreId              The calling worker's slot.
/// @param registryLimit       Demand-built rule registry boundary visible during
///                            Phase 2, or `-1` for an unrestricted view.
/// @param fireNanoseconds     Receives the time of the firing step.
/// @param finalizeNanoseconds Receives the time of the finalize step.
/// @param workOut             Receives the block's firing work figure (`0` if inactive).
/// @param doomedOut           Receives whether a burst early-exit doom trigger fired.
/// @param manageClaim         True to acquire and release `stewardClaim`; false when
///                            the caller owns the claim across phases.
/// @return Nothing.
/// @invariant Record pages are freed and slot scratch arenas returned on exit.
/// @see runJoinBlock, performElem2, performElemPhase2, Prover::runSingleBlockBurst.
void Phase2Executor::runUnsplitPhase2(Memory& body, unsigned coreId, int32_t registryLimit,
                                      int64_t& fireNanoseconds, int64_t& finalizeNanoseconds,
                                      int64_t& workOut, bool& doomedOut, bool manageClaim) {
    assert(registryLimit >= -1 && "runUnsplitPhase2: valid registry boundary or unrestricted (-1)");
    WorkerContext::setCoreId(static_cast<int>(coreId));
    if (manageClaim) {
        if (steward) steward->claimAndLoadForWork(body, /*phase=*/2, lbdeload::kDeloadDirectory);
    } else if (steward) {
        assert(body.stewardClaim.load(std::memory_order_acquire)
                   == static_cast<uint8_t>(Memory::StewardClaim::WorkerOwned)
               && body.claimHolder.load(std::memory_order_acquire) == std::this_thread::get_id()
               && "runUnsplitPhase2: caller must hold WorkerOwned on this thread");
    }
    const auto started = std::chrono::steady_clock::now();
    SealedPageSet pages;
    SealedPageSet* parts[1] = { &pages };
    std::atomic<int64_t> doomLine{ kNoDoomLine };
    int32_t partCount = 0;
    workOut = 0;
    doomedOut = false;
    WorkerContext::setDemandBuiltReadLimit(registryLimit);
    if (body.isActive) {
        pages.bind(&staticMemory());
        performElem2(body, coreId, /*partCount=*/1, SplitStumpRef{}, pages, doomLine);
        pages.seal();
        partCount = 1;
        workOut = gl::HashRequestGenerator::growthMatchCount();
        doomedOut = (doomLine.load(std::memory_order_relaxed) != kNoDoomLine);
    }
    const auto fired = std::chrono::steady_clock::now();
    WorkerContext::setParallelWorkerPhase(true);
    WorkerContext::setPhase2Finalize(true);
#if RT_MEASUREMENT
    gl::rt_tracker::setRtFinalizePoolThread(true);
#endif
    performElemPhase2(body, parts, partCount, doomLine.load(std::memory_order_relaxed));
#if RT_MEASUREMENT
    gl::rt_tracker::setRtFinalizePoolThread(false);
#endif
    WorkerContext::setPhase2Finalize(false);
    WorkerContext::setParallelWorkerPhase(false);
    WorkerContext::setDemandBuiltReadLimit(-1);
    const auto finalized = std::chrono::steady_clock::now();
    if (manageClaim && steward) {
        assert(body.stewardClaim.load(std::memory_order_relaxed)
                   == static_cast<uint8_t>(Memory::StewardClaim::WorkerOwned)
               && "runUnsplitPhase2: release of a block not held WorkerOwned");
        body.stewardClaim.store(static_cast<uint8_t>(Memory::StewardClaim::Idle),
                                std::memory_order_release);
    }
    if (partCount == 1) pages.freePages();
    releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), coreId);
    fireNanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(fired - started).count();
    finalizeNanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(finalized - fired).count();
}

/// @brief Run phase 2 of one block of a join batch on the calling worker:
///        fire the block's rules, then apply the records.
///
/// @details
/// `execute` fires every block in one sweep and
/// applies the records in a second sweep, so each block is claimed twice and
/// the records of all blocks exist at once. A join batch fires every block as
/// one unsplit part that reads only its own block, so this function does both
/// steps under one claim: `performElem2` writes the block's firing records to
/// a page set of its own, `performElemPhase2` applies them, and the pages are
/// freed. A block that phase 1 discharged fires nothing; its finalize still
/// runs, as in `execute`.
///
/// Both steps read the demand-built rule registry up to @p registryLimit,
/// the count after the burst's phase 1, because other blocks' phase 3 runs
/// at the same time. The finalize is marked as such
/// (`WorkerContext::setPhase2Finalize`), so a registration from it asserts.
///
/// @param body                The block; claimed here, released before the
///                            return.
/// @param coreId              The calling worker's slot.
/// @param registryLimit       Demand-built rules visible to this call (the
///                            registry's count after phase 1).
/// @param fireNanoseconds     Receives the time of the firing step.
/// @param finalizeNanoseconds Receives the time of the finalize step.
/// @return Nothing.
/// @invariant The batch runs the join engine on the processor; the block's
///            claim is `Idle` and its record pages are freed on return.
/// @see execute, runUnsplitPhase2, performElem2, performElemPhase2, Prover::executeFusedBurst.
void Phase2Executor::runJoinBlock(Memory& body, unsigned coreId, int32_t registryLimit,
                                  int64_t& fireNanoseconds, int64_t& finalizeNanoseconds) {
    assert(parameters.inference_engine == InferenceEngine::join
        && "runJoinBlock: a join batch");
    assert(registryLimit >= 0 && "runJoinBlock: the registry boundary of this burst");
    int64_t workOut = 0;
    bool doomedOut = false;
    runUnsplitPhase2(body, coreId, registryLimit, fireNanoseconds, finalizeNanoseconds,
                     workOut, doomedOut, /*manageClaim=*/true);
}

#if RT_MEASUREMENT
thread_local bool Phase2Executor::g_crtArmed = false;
thread_local NameId Phase2Executor::g_crtPreorderId = 0;
thread_local NameId Phase2Executor::g_crtFiveId = 0;
std::atomic<int64_t> Phase2Executor::g_crtAttempts{ 0 };
std::atomic<int64_t> Phase2Executor::g_crtAttemptsUnlinked{ 0 };
std::atomic<int64_t> Phase2Executor::g_crtAccepted{ 0 };
std::atomic<int64_t> Phase2Executor::g_crtAcceptedUnlinked{ 0 };
#endif

#if RT_MEASUREMENT
/// @brief Clear the target block's observation counters at burst entry.
/// @details Performs the four relaxed atomic stores in their order.
/// @return No value.
void Phase2Executor::resetTargetCounters() {
        g_crtAttempts.store(0, std::memory_order_relaxed);
        g_crtAttemptsUnlinked.store(0, std::memory_order_relaxed);
        g_crtAccepted.store(0, std::memory_order_relaxed);
        g_crtAcceptedUnlinked.store(0, std::memory_order_relaxed);
}
/// @brief Read the target block accepted observation counter.
/// @details Uses the relaxed atomic load at the diagnostic output site.
/// @return Current observation count.
int64_t Phase2Executor::targetAccepted() { return g_crtAccepted.load(std::memory_order_relaxed); }
/// @brief Read the target block acceptedunlinked observation counter.
/// @details Uses the relaxed atomic load at the diagnostic output site.
/// @return Current observation count.
int64_t Phase2Executor::targetAcceptedUnlinked() { return g_crtAcceptedUnlinked.load(std::memory_order_relaxed); }
/// @brief Read the target block attempts observation counter.
/// @details Uses the relaxed atomic load at the diagnostic output site.
/// @return Current observation count.
int64_t Phase2Executor::targetAttempts() { return g_crtAttempts.load(std::memory_order_relaxed); }
/// @brief Read the target block attemptsunlinked observation counter.
/// @details Uses the relaxed atomic load at the diagnostic output site.
/// @return Current observation count.
int64_t Phase2Executor::targetAttemptsUnlinked() { return g_crtAttemptsUnlinked.load(std::memory_order_relaxed); }
#endif

}
