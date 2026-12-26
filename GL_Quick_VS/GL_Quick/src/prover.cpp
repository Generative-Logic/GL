/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include <climits>
#include "logical_block/theorem_store.hpp"
#include "project_paths.hpp"
#include "prover.hpp"
#include "proof/parked_worker_pool.hpp"
#include "compressor.hpp"
#include "infra/peak_heap.hpp"
#include "infra/phase2_trace.hpp"
#include "infra/diagnostics_log.hpp"
#include "infra/history_mode.hpp"

#include "parameters.hpp"
#include "infra/hashburst_dump.hpp"
#include "infra/rt_tracker.hpp"
#include "infra/memory_census.hpp"
#include "memory_infra/global_memory_manager.hpp"
#include "memory_infra/scratch_arena.hpp"
#include "memory_infra/lb_deload.hpp"
#include "memory_infra/deload_stats.hpp"
#include <iostream>
#include <fstream>
#include <array>
#include <numeric>
#include <algorithm>
#include <utility>
#include <filesystem>
#include <exception>
#include <stdexcept>
#include <sstream>
#include <set>
#include <unordered_set>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <cmath>
#include <chrono>
#include <cstdio>
#ifdef USE_MIMALLOC
#include <mimalloc.h>
#endif

namespace gl {
    //Declarations


    // Assumes n, m > 0.



/// @brief Construct the prover for a named anchor batch.
///
/// @details
/// One-shot constructor. Steps performed:
/// 1. Default-initialize the per-batch state slots (parameters, body LB,
///    permutation/mapping caches, dependency tracker, mailboxes,
///    contradiction table, etc.) via the member initialiser list.
/// 2. Locate the batch config `gl::batchConfigPath(anchorID)` via a search-path walk
///    (the default search list covers typical run environments).
/// 3. Load the JSON config into `coreExpressionMap` via
///    `ce::modifyCoreExpressionMap` and build `anchorInfo` via
///    `ce::initAnchor` (which asserts the anchor key exists).
/// 4. Populate the `operators` and `expressionsFromConfig` sets from
///    `coreExpressionMap` so hot-path classification queries are O(log N).
/// 5. Seed the per-batch counters (`implCounter`, `existenceCounter`,
///    `andCounter`, `orCounter`, `variableCounter`) from
///    `ProverParameters` defaults; these get bumped on every fresh
///    expression-name mint during the run.
/// 6. Build `allMappingsAna` for the fixed arity range so the static
///    request pipeline does not have to enumerate at runtime.
///
/// Construction does **not** run the pipeline — it only loads
/// configuration and prepares the per-batch state. The pipeline is
/// driven by `run_modes::fullRun(anchorID)`.
///
/// @param anchorID Short anchor name (e.g. `"Peano"`, `"Gauss"`,
///                 `"IncubatorPeano"`). The `"Anchor"` prefix is added
///                 internally by `ce::initAnchor`.
/// @pre  The batch config `gl::batchConfigPath(anchorID)` exists and is well-formed.
/// @post `coreExpressionMap`, `anchorInfo`, `operators`,
///       `expressionsFromConfig`, and the per-batch counters are
///       populated. The body LB tree is empty (no theorem loaded yet).
/// @invariant [I-1](../../docs/agentic_swdd/30_invariants.md#i-1) — every
///            theorem-load path must call
///            `StructuralCompiler::compileLoadedTheorem` (which runs
///            `precompileStructuralOperators`) before disintegration.
///            That call is in the per-theorem load site, not the
///            constructor.
/// @see [`ce::modifyCoreExpressionMap`](compiler.hpp#modifycoreexpressionmap),
///      [`ce::initAnchor`](compiler.hpp#initanchor).
// Default constructor definition
Prover::Prover(
    std::string anchorID,
    std::optional<std::filesystem::path> glBinaryFile,
    const PrecompiledDefinitions* precompiledDefinitions)
    :parameters(),
    body(),
    allMappingsAna(),
    globalDependencies(),
    inductionMemoryBlocks(),
    contradictionTable()
{
    proverInitialization.initialize(anchorID, glBinaryFile, precompiledDefinitions);
    // One discover template memo per worker slot, the shape of the worker
    // scratch registries the initialization set up
    // (D-1110).
    discoveryTemplateStore.open(genScratchArenas().slotCount());
}








// =================== Main driver ===================

// Per-split-part submatch counter — the hashburst work metric. See prover.hpp.
// I-28 detect-and-defer trial: set true only inside a parallel phase-1/phase-3
// worker task (the runPhase wrappers); gates updateAdmissionMap3's ancestor write.

// Absorb-door scratch accessor: the phase-1/phase-3 workers publish their
// coreId here on entry; prefixArgumentsWithU reads it to pick its per-slot
// scratch arena. -1 (the default, never overwritten on single-threaded setup
// threads) maps to the reserved scratch slot.

#if RT_MEASUREMENT
// [RT phase measurement] C15 submatch-attribution state (see prover.hpp).







#endif







/// @brief Phase 1 of the elementary step — pre-hashburst mail absorb.
///
/// @details
/// The first of the three phases the elementary step is split into for
/// the LB split. Runs the ENTRY hashburst-dump trap
/// (Rule 14 — relocated here unchanged, follows its bracketed code)
/// and runs the pre-burst
/// `standardProcessing` (`PRE_FIXPOINT_MAIL_ABSORB`): empties the
/// per-burst mailed rule pool / `intExternalStatements` staging and
/// refills them from this cycle's
/// `mailIn` + `nextIterationInternalMail`. After this phase the LB's
/// request-generation inputs are current; the phase may discharge the
/// LB (flip `isActive`) via the absorb's `dischargeToBeProved` or
/// contradiction sweep. A contradiction block whose contradiction the
/// sweep registers does no further work in this burst
/// (D-816).
///
/// `PHASE13_DEEP_TIMING` attributes claim/load, routing pull, external
/// and internal origin/statement absorption, equivalence processing,
/// discharge, and cleanup into per-worker rows. These are summed worker
/// times and remain explicitly separate from the complete barrier wall.
///
/// @param body        The LB being stepped.
/// @param coreId      The worker core id (routes `standardProcessing`).
/// @param manageClaim True to acquire and release `stewardClaim`; false when
///                    the caller holds `WorkerOwned` across fused phases.
/// @return (void)
/// @see `performElemPhase2`, `performElemPhase3` — the other phases.
/// @see `standardProcessing` — the absorb pipeline this phase invokes.
void Prover::performElemPhase1(Memory& body, unsigned coreId, bool manageClaim) {
    // Publish this worker's slot for the absorb door's per-slot scratch arena
    // (read deep in disintegration by prefixArgumentsWithU).
    gl::WorkerContext::setCoreId(static_cast<int>(coreId));
    // Per-call phase-1 tracker: feeds the cross-burst aggregate so the
    // pre-burst absorb (standardProcessing and the deposit-door tree under
    // it) is attributed down to its atomic sections. Per-LB `.rt` files stay
    // trigger-gated; the aggregate records every call.
    RT_TRACKER_DECL(body);
#if PHASE13_DEEP_TIMING
    const auto recordPhase1Detail =
        [this, coreId](Phase13TimingSlot slot,
                       std::chrono::steady_clock::time_point started) {
            // No rows bound = the defined no-measurement state (unit tests
            // run phase helpers outside proveKernel's binding) —
            // same contract as standardProcessing's recordPhase13Detail.
            if (phase13TimingRows == nullptr) return;
            assert(coreId < phase13TimingWorkers
                && "Phase 1 timing row is not bound to this worker");
            phase13TimingRows[
                static_cast<std::size_t>(coreId) * kPhase13TimingSlotCount
                + static_cast<std::size_t>(slot)] +=
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - started).count();
        };
    const auto claimLoadStarted = std::chrono::steady_clock::now();
#endif
    // Unified working-set handshake (the user's "a worker uploads itself"):
    // claim this LB and make it resident before ANYTHING reads it — the dump
    // trap below included. All three phases use the same handshake
    // (I-114). It reloads a cold LB, making room first
    // via the load<->evict exchange, and bounds its `Busy` wait with the
    // stuck-assert (I-113). The claim is released at the end
    // of the body so the steward may reclaim the LB once done.
    {
        RT_SCOPE("PH1_CLAIM_LOAD");
        if (manageClaim) {
            if (steward)
                steward->claimAndLoadForWork(body, /*phase=*/1,
                                             lbdeload::kDeloadDirectory);
        } else if (steward) {
            assert(body.stewardClaim.load(std::memory_order_acquire)
                       == static_cast<uint8_t>(Memory::StewardClaim::WorkerOwned)
                   && body.claimHolder.load(std::memory_order_acquire)
                          == std::this_thread::get_id()
                   && "performElemPhase1: caller must hold WorkerOwned on this thread");
        }
    }
#if PHASE13_DEEP_TIMING
    recordPhase1Detail(Phase13TimingSlot::claimLoad, claimLoadStarted);
    const auto burstSetupStarted = std::chrono::steady_clock::now();
#endif

    // Quiescence SLEEP detector reset (D-194): the per-burst
    // non-statement mutation flag starts clean, and the statement-count baseline
    // is snapped BEFORE the pre-burst mail absorb below, so any mail-absorbed
    // deposit this burst counts as work (keeps the LB awake). Read back at
    // phase-3 exit to decide whether hasWork clears.
    body.mutatedThisBurst = false;
    body.encodedCountAtBurstStart = body.intEncodedStatementsCount();

    // ENTRY trap — delegate to hashburst_dump (relocated into phase 1 with the
    // performElem phase split; the dump sections / file path / target predicate
    // are unchanged, Rule 14). Mirrored in `feedback_dump_structure_immutable.md`.
    if (hashburst_dump::isTargetLB(body)) {
        hashburst_dump::dumpEntry(body, this->definitions.entries());
#if RT_MEASUREMENT
        // [RT phase measurement] fresh per-burst attribution tallies;
        // burst separator in the hit log (truncate on the first burst of a run).
        phase2Executor.resetTargetCounters();
        {
            static std::atomic<int> crtBurstNo{ 0 };
            const int b = crtBurstNo.fetch_add(1, std::memory_order_relaxed);
            std::ofstream hf(".debug/c15_successful_submatches.txt",
                             b == 0 ? std::ios::trunc : std::ios::app);
            hf << "== target-LB burst " << (b + 1) << " ==\n";
        }
#endif
    }

    // The per-step delta-class tracker `changedClassesThisStep` is
    // deliberately NOT cleared here: its sole clear is the tail of
    // `standardProcessing` (Step 7), after every consumer has read it. A
    // delta minted OUTSIDE any `standardProcessing` call — LB seeding
    // (`addTheoremToMemory` copy axioms / equality premises), post-join
    // barrier deposits — must survive to this step's `applyEquiClasses`,
    // which back-applies it to every pre-existing statement (Pass 1). An
    // entry clear here discards exactly those deltas unconsumed (the
    // waterline seeded at class creation then hides the pre-existing
    // statements from Pass 2 forever).

    { RT_SCOPE_HERE("PRE_FIXPOINT_MAIL_ABSORB");
    // ===================================================================
    // PRE-FIXPOINT MAIL ABSORB.
    // Absorbing mail before the fixpoint avoids one PK of latency between
    // a proven implication arriving at a receiver's mailIn and its rule
    // firing locally — the latency that pushes the Peano-incube
    // `__contradiction__(=[a,b])` LBs past MAX_NAME_IDS before they can
    // discharge.
    //
    // Mail arriving at this PK is absorbed FIRST, so the resulting
    // rules/facts are visible to THIS burst's request generation and
    // fixpoint. The persistent per-LB fields (the mailed rule pool,
    // externalStatements, intExternalStatements) serve as
    // same-burst staging: cleared and refilled by this absorb, read by
    // the request-gen blocks below. D-76 deferred compact-form broadcast
    // and the Mail::implications deletion stay unchanged.
    // ===================================================================

    // Empty the per-burst external scratch, then refill from THIS cycle's
    // fresh mail below. These are NOT persistent across bursts (unlike the
    // local-premise containers); this absorb is their sole writer.
    body.joinRules.resetPool(JoinRuleStore::kPoolMailed);
    body.intExternalStatements.clear();
#if PHASE13_DEEP_TIMING
    recordPhase1Detail(Phase13TimingSlot::burstSetup, burstSetupStarted);
    const auto routingMailPullStarted = std::chrono::steady_clock::now();
#endif

    // The sameIterationInternalMail absorb runs AFTER the hashburst loop
    // (the game resets after hashburst). The mailIn (parent-emitted)
    // absorb that follows STAYS in its pre-hashburst position.

    // Pre-hashburst absorb pipeline — a single `standardProcessing`
    // call routing three mail channels:
    //
    //   - externalMailIn = &body.mailIn — external arrivals from
    //     other LBs' mail, delivered by the MailLog phase-1 pull (status=3).
    //   - internalMailIn = body.nextIterationInternalMail —
    //     cross-iteration deferred emissions from the previous
    //     step's pre-burst discharge AND post-burst discharge
    //     AND the vacuous-truth path inside addExprToMemoryBlock
    //     AND the updateGlobalSingleChapter siblings (status=1).
    //   - internalMailOut = body.sameIterationInternalMail —
    //     any discharge parent-scope emission during THIS absorb
    //     writes here; it then feeds the same step's hashburst
    //     rule firings (which also write to sameIter) and gets
    //     drained by the post-burst standardProcessing call.
    //     Zero-delay routing for pre-burst discharge emissions.
    //
    // The pre-burst call runs the full pipeline — mailIn-derived
    // statements get applied and discharged in the same step they
    // arrive, rather than waiting for the post-burst block's
    // first-pass.

    // New mail system (D-137): pull every un-ingested ancestor
    // batch into mailIn before this absorb drains it. The pull reads ancestors'
    // frozen logs and writes only this LB's own cursor row and its own mailIn —
    // parallel-safe, because commits happen only at the single-threaded
    // post-join seam. Compressor LBs are isolated/flat and never registered,
    // so they are gated out.
    int64_t trackedMailInBlocks = 0;
    if (!parameters.compressor_mode) {
        RT_SCOPE("PH1_MAIL_PULL");
        // The pull takes every commit of the block's stream, so the block's
        // theorem-store window this burst ends at the stream's latest segment
        // (D-663).
        if (body.theoremStore != nullptr) {
            body.theoremStoreCursorBefore = body.theoremStoreCursor;
            body.theoremStoreCursor = body.theoremStore->latestSegment(*body.theoremStoreStream);
            body.theoremStore->refreshReaderPremisesAfterRefill(body);
        }
        // Rules the pull made visible may compute a compound operator whose
        // definition an earlier preparation opened (D-893), and statements
        // that became known since the last check may name its value
        // (D-1044): the instructions
        // filed inside it leave before the absorb can fill them, and the
        // open subproofs that match their held implication parts and that no
        // present request can use are queued for the wipe drain of the
        // standardProcessing call below
        // (D-1049).
        integrationProcessor.retireInstructionsInsideComputedCompounds(body);
        this->mailLog.pull(&body, body.mailIn);
        // The anchor facts this block needs arrive like pulled mail: their
        // blobs are decoded into the inbox the absorb below drains
        // (D-868).
        if (body.readsSharedFacts) {
            RT_SCOPE("PH1_SHARED_FACT_INTAKE");
            // A block whose last burst changed nothing and that pulled no
            // mail is as its last intake saw it: only the facts and the store
            // rules that came since can give it something to take in.
            const bool unchanged = !body.hasWork && body.mailIn.empty();
            sharedFactIntake.run(body, coreId, unchanged);
        }
        trackedMailInBlocks = body.mailIn.blocksHeld();
        const int64_t simultaneousMailInBlocks =
            routingMailInBlocksInFlight.fetch_add(
                trackedMailInBlocks, std::memory_order_relaxed)
            + trackedMailInBlocks;
        int64_t observedPeak =
            peakRoutingMailInBlocks.load(std::memory_order_relaxed);
        while (simultaneousMailInBlocks > observedPeak
            && !peakRoutingMailInBlocks.compare_exchange_weak(
                observedPeak, simultaneousMailInBlocks,
                std::memory_order_relaxed)) {
        }
    }
#if PHASE13_DEEP_TIMING
    recordPhase1Detail(Phase13TimingSlot::routingMailPull,
                       routingMailPullStarted);
#endif

    // mailIn is HOT (I-101): the absorb reads its canonical
    // sorted snapshots directly — no transient heap Mail. Cleared here, after the
    // drain returns; nothing between standardProcessing's drain and its return
    // reads it.
    logicBlockOperations.standardProcessing(body,
                             /*externalMailIn=*/&body.mailIn,
                             /*internalMailIn =*/body.nextIterationInternalMail,
                             /*internalMailOut=*/body.sameIterationInternalMail,
                             coreId);
#if PHASE13_DEEP_TIMING
    const auto routingMailCleanupStarted =
        std::chrono::steady_clock::now();
#endif
    body.mailIn.clear();
    if (!parameters.compressor_mode) {
        const int64_t beforeRelease = routingMailInBlocksInFlight.fetch_sub(
            trackedMailInBlocks, std::memory_order_relaxed);
        assert(beforeRelease >= trackedMailInBlocks
            && "routing mailIn attribution counter underflow");
    }
#if PHASE13_DEEP_TIMING
    recordPhase1Detail(Phase13TimingSlot::routingMailCleanup,
                       routingMailCleanupStarted);
#endif
    } // RT_SCOPE PRE_FIXPOINT_MAIL_ABSORB

    if (memoryCompressionActive) {
        RT_SCOPE("PH1_SHARED_KEYS_COLLECT");
        body.lbMemory.sharedNativeKeys.collect(compactionScratchArenas().forSlot(coreId));
    }
    // Rows nominated before the last barrier now find their bytes in the batch
    // dictionary.
    if (memoryCompressionActive || batchBytesPendingDrain) {
        RT_SCOPE("PH1_SHARE_BATCH_BYTES");
        body.lbMemory.shareBatchBytesAfterPhase1(genScratchArenas().forSlot(coreId));
    }
    if (memoryCompressionActive) {
        RT_SCOPE("PH1_PACK_ORIGIN_PREFIXES");
        body.lbMemory.originStrings.keyStore().packPrefixes(genScratchArenas().forSlot(coreId));
    }
    if (body.isActive) {
        RT_SCOPE("PH1_SYNC_JOIN_RULE_INDEX");
        JoinFiring::syncRuleIndexMeta(body.lbMemory.ownJoinRuleIndex, body.joinRules,
                                      body.nameMap, body.ruleInterner);
    }

    // Return whole blocks of freed pages before phase 2 reads this LB (the
    // per-burst resets above free pages the refill may not reuse). The page
    // pack is content-invisible (I-107) and runs under this worker's
    // exclusive claim.
    if (memoryCompressionActive) {
        RT_SCOPE("PH1_COMPACT_IF_FRAGMENTED");
        steward::compactIfFragmented(body.lbMemory,
                                     compactionScratchArenas().forSlot(coreId));
    }

    // Release the claim — phase 1 is done with this LB, so it is deloadable
    // again (the steward may now reclaim it).
#if PHASE13_DEEP_TIMING
    const auto releaseClaimStarted = std::chrono::steady_clock::now();
#endif
    if (manageClaim && steward) {
        assert(body.stewardClaim.load(std::memory_order_relaxed)
                   == static_cast<uint8_t>(Memory::StewardClaim::WorkerOwned)
               && "phase-1 release of an LB not held WorkerOwned");
        body.stewardClaim.store(
            static_cast<uint8_t>(Memory::StewardClaim::Idle),
            std::memory_order_release);
    }
#if PHASE13_DEEP_TIMING
    recordPhase1Detail(Phase13TimingSlot::releaseClaim,
                       releaseClaimStarted);
#endif
}



/// @brief Phase 3 of the elementary step — post-hashburst absorb
///        and shared scope cleanup.
///
/// @details
/// Runs the post-burst `standardProcessing` (`POST_FIXPOINT_MAIL_FLUSH`)
/// absorbing the hashburst's `sameIterationInternalMail` deposits — this
/// is where the authoritative deactivation / discharge fires (I-66) when
/// a closing head was deposited. The LB's `mailOut` is left populated for
/// the post-join `MailLog` commit barrier in `proveKernel` to drain.
/// Standard processing owns hypothesis reaction and ordered scope
/// cleanup. This wrapper owns the temporary exclusion, its completion
/// assertion, quiescence bookkeeping and EXIT hashburst dump (Rule 14).
/// `PHASE13_DEEP_TIMING` attributes the standard-processing substeps,
/// reaction, each sanitize/drain seam, quiescence bookkeeping, and the
/// working-set claim/release into contention-free per-worker rows.
///
/// A contradiction block whose contradiction is registered
/// (`Memory::contradictionRegistered`) does no further proof work
/// (D-816): when phase 1 registered it,
/// this phase binds no exclusion and runs neither standard processing nor the
/// joint-park revival; when this phase's standard processing registers it,
/// that call returns after the contradiction sweep and the revival and the
/// excluded branches' wipe check are skipped. The maintenance steps and the
/// EXIT dump run in every case.
///
/// @param body        The LB being stepped.
/// @param coreId      Worker core id (routes `standardProcessing`).
/// @param manageClaim True to acquire and release `stewardClaim`; false when
///                    the caller holds `WorkerOwned` across fused phases.
/// @return (void)
/// @see `performElemPhase1`, `performElemPhase2` — the other phases.
/// @see `Memory::contradictionRegistered`.
/// @brief Capture the transient input-version stamp for the Phase-3 quiescent sweeps.
///
/// @details
/// Reads the write/mutation epochs of every block container, the canonical
/// equivalence-class version, the theorem-store cursor/refill/segment state,
/// an order-independent digest of `body.phase3IgnoredOrRoots`, and the active
/// mode flags consumed by the eleven quiescent sweeps in `performElemPhase3`.
/// Performs zero allocations and never mutates @p body.
///
/// @param body Resident logical block at the Phase-3 quiescence seam.
/// @return Populated `Memory::QuiescentPhase3Stamp` with `valid == true`.
/// @invariant Pure read; zero heap; order-independent over `phase3IgnoredOrRoots`.
/// @see performElemPhase3, Memory::QuiescentPhase3Stamp.
Memory::QuiescentPhase3Stamp Prover::captureQuiescentPhase3Stamp(const Memory& body) const {
    uint64_t storeOriginalsEpoch = 0;
    int32_t storeEnd = 0;
    if (theoremStoreMode() == 1 && body.theoremStore != nullptr) {
        const Memory* storeBlock = body.theoremStore->storeBlock(*body.theoremStoreStream);
        storeEnd = body.theoremStore->chainEndOfSegment(*body.theoremStoreStream, body.theoremStoreCursor);
        if (storeBlock != nullptr) {
            storeOriginalsEpoch = storeBlock->overallHashMemory.originals.inner().writeEpoch();
        }
    }
    int32_t ignoredCount = 0;
    uint64_t ignoredHash = 0;
    if (body.phase3IgnoredOrRoots != nullptr) {
        ignoredCount = body.phase3IgnoredOrRoots->count();
        for (int32_t id = 1; id <= ignoredCount; ++id) {
            uint64_t x = static_cast<uint64_t>(body.phase3IgnoredOrRoots->decode(id)) + 0x9e3779b97f4a7c15ull;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
            x = x ^ (x >> 31);
            ignoredHash ^= x;
        }
    }
    const uint8_t modeFlags = static_cast<uint8_t>(
        (parameters.ban_disintegration ? 1u : 0u)
        | (parameters.compressor_mode ? 2u : 0u)
        | (parameters.skip_eq_classes ? 4u : 0u)
        | (parameters.inference_engine == InferenceEngine::hash ? 8u : 0u)
        | (theoremStoreMode() == 1 ? 16u : 0u));
    return Memory::QuiescentPhase3Stamp{
        true,
        body.primedForContradiction,
        modeFlags,
        body.intKnownStatements.inner().writeEpoch(),
        body.intToBeProved.inner().writeEpoch(),
        body.expandedImplications.inner().writeEpoch(),
        body.intValidityNamesToFilter.writeEpoch(),
        body.pendingWipeScopes.writeEpoch(),
        body.frozenOrBranches.writeEpoch(),
        body.orLiveBranches.writeEpoch(),
        body.canonicalEquivalenceClassesMap.inner().writeEpoch(),
        body.intWeakVariables.writeEpoch(),
        body.lbMemory.statementLevelsMutEpoch,
        body.equalityIntroductionRequests.inner().writeEpoch(),
        body.equalityIntroductionLevels.inner().writeEpoch(),
        body.existenceReplays.inner().writeEpoch(),
        body.integrationPrepared.writeEpoch(),
        body.lbMemory.goalNearMisses.writeEpoch(),
        body.lbMemory.integrationRuleGoals.inner().writeEpoch(),
        body.overallHashMemory.originals.inner().writeEpoch(),
        body.overallHashMemory.admissionMap.inner().writeEpoch(),
        body.overallHashMemory.admissionMapIntegration.inner().writeEpoch(),
        body.overallHashMemory.admissionMapOrdis2.inner().writeEpoch(),
        body.overallHashMemory.admissionSetIntegration.inner().writeEpoch(),
        body.overallHashMemory.productsOfRecursionIds.inner().writeEpoch(),
        body.overallHashMemory.rejectedMap.inner().writeEpoch(),
        body.overallHashMemory.rejectedMapIntegration.inner().writeEpoch(),
        body.overallHashMemory.rejectedMapOrdis2.inner().writeEpoch(),
        storeOriginalsEpoch,
        ignoredHash,
        body.intEncodedStatements.eraseEpoch(),
        body.intEncodedStatements.size(),
        body.lbMemory.canonicalUses.version,
        storeEnd,
        body.theoremStoreCursor,
        body.theoremStoreRefills,
        body.recursionAuxyImplId,
        body.stepHeadContradictionScope,
        ignoredCount,
        DemandBuiltRuleRegistry::instance().count(),
    };
}

void Prover::performElemPhase3(Memory& body, unsigned coreId, bool manageClaim) {
    // Publish this worker's slot for the absorb door's per-slot scratch arena
    // (read deep in disintegration by prefixArgumentsWithU).
    gl::WorkerContext::setCoreId(static_cast<int>(coreId));
#if PHASE13_DEEP_TIMING
    const auto recordPhase3Detail =
        [this, coreId](Phase13TimingSlot slot,
                       std::chrono::steady_clock::time_point started) {
            // No rows bound = the defined no-measurement state — same
            // contract as standardProcessing's recordPhase13Detail.
            if (phase13TimingRows == nullptr) return;
            assert(coreId < phase13TimingWorkers
                && "Phase 3 timing row is not bound to this worker");
            phase13TimingRows[
                static_cast<std::size_t>(coreId) * kPhase13TimingSlotCount
                + static_cast<std::size_t>(slot)] +=
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - started).count();
        };
    const auto claimLoadStarted = std::chrono::steady_clock::now();
#endif
    // Per-call phase-3 tracker: feeds the cross-burst aggregate so the
    // post-burst absorb, the discharge machinery, and the end-of-burst
    // sanitize drains are attributed down to their atomic sections.
    RT_TRACKER_DECL(body);
    // Unified working-set handshake (all phases equivalent): claim + load
    // this LB before phase 3 reads it.
    {
        RT_SCOPE("PH3_CLAIM_LOAD");
        if (manageClaim) {
            if (steward)
                steward->claimAndLoadForWork(body, /*phase=*/3,
                                             lbdeload::kDeloadDirectory);
        } else if (steward) {
            assert(body.stewardClaim.load(std::memory_order_acquire)
                       == static_cast<uint8_t>(Memory::StewardClaim::WorkerOwned)
                   && body.claimHolder.load(std::memory_order_acquire)
                          == std::this_thread::get_id()
                   && "performElemPhase3: caller must hold WorkerOwned on this thread");
        }
    }
#if PHASE13_DEEP_TIMING
    recordPhase3Detail(Phase13TimingSlot::claimLoad, claimLoadStarted);
#endif

    assert(body.phase3IgnoredOrRoots == nullptr
        && "Phase 3 exclusion context is already bound");
    ScratchArena& phase3Arena = genScratchArenas().forSlot(coreId);
    DirtyState phase3Dirty = DirtyState::Clean;
    ColdHashSet<PodKeyStore<NameId>> ignoredOrRoots(&phase3Arena, &phase3Dirty);
    PagedVector<NameId> ignoredLiveRoots(&phase3Arena, &phase3Dirty);
    // A contradiction block that registered its contradiction in this burst's
    // phase 1 does no further proof work
    // (D-816): no exclusion context, no
    // standard processing and no revival of joint-parked premises or of
    // output-parked instructions. The maintenance steps below and the EXIT
    // dump still run; the barrier discharge of this burst empties what the
    // skipped work leaves.
    if (!body.contradictionRegistered()) {
        {
            RT_SCOPE("PH3_COLLECT_IGNORED_OR_ROOTS");
            caseProcessor.collectPhase3IgnoredOrRoots(body, ignoredOrRoots);
        }
        for (int32_t id = 1; id <= ignoredOrRoots.count(); ++id) {
            const NameId root = ignoredOrRoots.decode(id);
            if (body.orLiveBranches.lookup(root) != 0)
                ignoredLiveRoots.push_back(root);
        }
        body.phase3IgnoredOrRoots = ignoredOrRoots.empty() ? nullptr : &ignoredOrRoots;

        { RT_SCOPE_HERE("POST_FIXPOINT_MAIL_FLUSH");
        logicBlockOperations.standardProcessing(body,
                                 /*externalMailIn=*/nullptr,
                                 /*internalMailIn =*/body.sameIterationInternalMail,
                                 /*internalMailOut=*/body.nextIterationInternalMail,
                                 coreId);

        // mailOut is no longer flushed here. It accumulates this step's fillMailOut
        // output (phase 1 + phase 3) and is drained once, single-threaded, by the
        // commit barrier in proveKernel (D-137). Clearing it here
        // would leave that commit nothing to ship.
        } // RT_SCOPE POST_FIXPOINT_MAIL_FLUSH
    }

    // A call that registered the contradiction just now returned after the
    // contradiction sweep, before the scope cleanup: its block skips the
    // revivals and the wipe check of the excluded live branches; the barrier
    // discharge removes the block's statements with the rest of its work.
    bool ranQuiescentPasses = false;
    if (!body.contradictionRegistered()) {
        // Joint-parked premises (D-730,
        // D-731) are revived here, once per burst, in
        // phase 3, a parallel worker phase: a preparation whose admission seeds
        // an ancestor block is deferred to the post-join drain (I-28).
        { RT_SCOPE_HERE("PH3_REVIVE_JOINT_PARKS");
          integrationProcessor.reviveJointParkedPremises(body); }

        // Instructions parked until the operator output their consumers wait
        // for is known are prepared again here, once per burst, in phase 3
        // (D-784).
        { RT_SCOPE_HERE("PH3_REVIVE_OUTPUT_PARKS");
          integrationProcessor.reviveUnprovedOutputParks(body); }

        { RT_SCOPE_HERE("PH3_TYPED_EQ_IF_SCOPE_SUBPROOFS");
          integrationProcessor.prepareTypedEqualityGoalsInIfScopes(body); }

        for (int32_t id = 0; id < ignoredLiveRoots.size(); ++id) {
            assert(body.intValidityNamesToFilter.lookup(ignoredLiveRoots[id]) != 0
                && "an excluded live OR branch must close and be wiped in this phase");
        }

        // Quiescent existence & OR-demand wakes run only when the block would
        // otherwise sleep: non-stalling blocks keep advancing forward with zero
        // overhead, while stalling blocks prepare rule-demanded atomic-bodied
        // existences (if witnessing atoms already hold) or wake parked ORs
        // concluding open goals or prepared subgoals.
        const bool isQuiescent = body.isActive && !body.mutatedThisBurst
            && body.intEncodedStatementsCount() == body.encodedCountAtBurstStart
            && body.sameIterationInternalMail.empty()
            && body.nextIterationInternalMail.empty();
        if (isQuiescent) {
            const Memory::QuiescentPhase3Stamp preStamp = captureQuiescentPhase3Stamp(body);
            if (!(body.quiescentPhase3Stamp == preStamp)) {
                ranQuiescentPasses = true;
                {
                    RT_SCOPE_HERE("PH3_WITNESSED_EXISTENCES");
                    integrationProcessor.prepareWitnessedAtomicExistences(body);
                }
                if (!body.mutatedThisBurst) {
                    RT_SCOPE_HERE("PH3_GOAL_ORDIS2_WAKE");
                    integrationProcessor.wakeGoalDemandedParkedOrs(body);
                }
                if (!body.mutatedThisBurst) {
                    RT_SCOPE_HERE("PH3_GOAL_DECOMPOSED_OPERAND");
                    integrationProcessor.demandGoalDecomposedOperands(body);
                }
                if (!body.mutatedThisBurst) {
                    RT_SCOPE_HERE("PH3_GOAL_BRIDGE_OPERAND");
                    integrationProcessor.demandGoalBridgeOperands(body);
                }
                if (!body.mutatedThisBurst) {
                    RT_SCOPE_HERE("PH3_GOAL_NEAR_MISS_REDUCTIO");
                    integrationProcessor.prepareGoalNearMissImplicationReductios(body);
                }
                if (!body.mutatedThisBurst) {
                    RT_SCOPE_HERE("PH3_GOAL_TARGET_ALGEBRA");
                    integrationProcessor.demandGoalTargetAlgebraOperands(body);
                }
                if (!body.mutatedThisBurst) {
                    RT_SCOPE_HERE("PH3_GOAL_EQUALITY_INTRO");
                    integrationProcessor.demandGoalEqualityIntroductions(body);
                }
                if (!body.mutatedThisBurst) {
                    RT_SCOPE_HERE("PH3_GOAL_RULE_IMPLICATION_REDUCTIO");
                    integrationProcessor.prepareGoalRuleImplicationReductios(body);
                }
                if (!body.mutatedThisBurst) {
                    RT_SCOPE_HERE("PH3_QUIESCENT_PARKED_ALGEBRA_WITNESS");
                    integrationProcessor.wakeQuiescentParkedAlgebraWitnesses(body);
                }
                if (!body.mutatedThisBurst) {
                    RT_SCOPE_HERE("PH3_QUIESCENT_RULE_EQ_REDUCTIO");
                    integrationProcessor.prepareQuiescentRuleEqualityReductios(body);
                }
                if (!body.mutatedThisBurst) {
                    RT_SCOPE_HERE("PH3_QUIESCENT_DEEP_PREIMAGE_WITNESS");
                    integrationProcessor.demandQuiescentDeepPreimageWitnesses(body);
                }
                if (!body.mutatedThisBurst
                    && body.intEncodedStatementsCount() == body.encodedCountAtBurstStart
                    && body.sameIterationInternalMail.empty()
                    && body.nextIterationInternalMail.empty()) {
                    body.quiescentPhase3Stamp = captureQuiescentPhase3Stamp(body);
                }
            }
        }
    }

    // Goal back tracking: a block with open goals looks at the premises its
    // one-shot catchers left waiting at every end of phase 3; when it would
    // go to sleep (the fold below would clear hasWork), it seeds its open
    // goals as wanted statements and searches the rules that conclude them.
    // Whatever the module changes keeps the block awake. A block whose goals
    // are all closed retires its open wanted statements: nothing is left to
    // back track for, so nothing keeps it awake.
    if (goalBacktrack.enabled(body)) {
        RT_SCOPE("PH3_GOAL_BACKTRACK");
        if (goalBacktrack.reviewAtPhase3End(body)) body.mutatedThisBurst = true;
        const bool wouldSleep = !body.mutatedThisBurst
            && body.intEncodedStatementsCount() == body.encodedCountAtBurstStart
            && body.sameIterationInternalMail.empty()
            && body.nextIterationInternalMail.empty();
        if (wouldSleep && goalBacktrack.seedAndSearch(body)) body.mutatedThisBurst = true;
    } else if (body.lbMemory.goalBacktrackWanted.count() != 0) {
        RT_SCOPE("PH3_GOAL_BACKTRACK_RETIRE");
        goalBacktrack.retireWithoutGoal(body);
    }

    if (!body.contradictionRegistered() && body.isActive && !body.mutatedThisBurst
        && body.intEncodedStatementsCount() == body.encodedCountAtBurstStart
        && body.sameIterationInternalMail.empty()
        && body.nextIterationInternalMail.empty()) {
        RT_SCOPE_HERE("PH3_QUIESCENT_JOIN_COLLISION_COPY");
        const bool allowMainScope = !simpleMapStore.anyChild(&body, [](Memory*) { return true; });
        integrationProcessor.depositQuiescentJoinCollisionCopies(body, allowMainScope);
    }
    if (ranQuiescentPasses && !body.contradictionRegistered() && body.isActive
        && !body.mutatedThisBurst
        && body.intEncodedStatementsCount() == body.encodedCountAtBurstStart
        && body.sameIterationInternalMail.empty()
        && body.nextIterationInternalMail.empty()) {
        body.quiescentPhase3Stamp = captureQuiescentPhase3Stamp(body);
    }

#if PHASE13_DEEP_TIMING
    const auto quiescenceAndDumpsStarted =
        std::chrono::steady_clock::now();
#endif

    // Quiescence SLEEP (D-194): the burst has finished
    // mutating. Clear hasWork unless this burst produced work — a statement
    // deposit / equi-class rewrite / subtree-wipe erase (count changed vs the
    // phase-1 baseline), a flagged non-statement mutation (admission churn or
    // wipe), or a pending emission on an INTERNAL mail channel (revival on
    // sameIter, a cross-iteration deferral on nextIter — both are inputs this
    // LB's own NEXT burst absorbs). A sound over-approximation: when any of
    // these holds the LB stays dirty and is swept again next iteration
    // (Rule 19 — a missed wake would be unsound, an extra sweep is merely
    // slow). Reads only this LB's own resident/never-deloaded state; no
    // residency input (I-106 / I-108).
    //
    // mailOut is deliberately NOT in this fold. It is OUTGOING-ONLY under the
    // pull model (I-64: fillMailOut and the deposit doors write it; the
    // single-threaded commit barrier is its sole consumer): no burst path
    // derives local state from it — the one historical burst-path read, the
    // retired transitive-ship dedup, is dead code — so pending mailOut content
    // can never make this LB's NEXT burst productive. And the barrier's commit
    // sweep iterates `bodies` regardless of sweep status, so that content is
    // committed whether or not this LB sweeps. Including it was never a valid
    // activity signal, and it false-fired the shadow check on the ROOT: the
    // post-join drains (the updateGlobal* theorem sends, the D-76 compaction
    // flush) append to the root's mailOut AFTER the barrier, so a genuinely
    // no-op root burst saw "mailOut non-empty" here and re-armed hasWork.
    const bool sleepMutated = body.mutatedThisBurst;
    const int32_t sleepCountNow = body.intEncodedStatementsCount();
    body.lastEncodedStatementCount = sleepCountNow;
    const bool sleepSameIterNonEmpty = !body.sameIterationInternalMail.empty();
    const bool sleepNextIterNonEmpty = !body.nextIterationInternalMail.empty();
    body.hasWork =
          sleepMutated
       || sleepCountNow != body.encodedCountAtBurstStart
       || sleepSameIterNonEmpty
       || sleepNextIterNonEmpty;

    if (memoryCompressionActive) {
        RT_SCOPE("PH3_SHARED_KEYS_COLLECT");
        body.lbMemory.sharedNativeKeys.collect(compactionScratchArenas().forSlot(coreId));
    }
    // Rows minted this iteration share bytes the batch dictionary holds; the
    // rest is nominated for the barrier.
    if (memoryCompressionActive) {
        RT_SCOPE("PH3_SHARE_BATCH_BYTES");
        body.lbMemory.shareBatchBytesAfterPhase3(batchByteCandidates(),
                                                 genScratchArenas().forSlot(coreId));
    }
    if (memoryCompressionActive) {
        RT_SCOPE("PH3_PACK_ORIGIN_PREFIXES");
        body.lbMemory.originStrings.keyStore().packPrefixes(genScratchArenas().forSlot(coreId));
    }
    // Scope cleanup and shared-key collection can leave whole blocks of free
    // pages. Pack them while this worker still owns the block exclusively;
    // virtual page identities and proof content remain unchanged.
    if (memoryCompressionActive) {
        RT_SCOPE("PH3_COMPACT_IF_FRAGMENTED");
        steward::compactIfFragmented(body.lbMemory,
                                     compactionScratchArenas().forSlot(coreId));
    }
    {
        RT_SCOPE("PH3_SAMPLE_PARKED_SOURCES");
        body.sampleParkedSourceStorage();
    }


    // EXIT trap — delegate to hashburst_dump (relocated here from the inline
    // performElem tail with the phase split; dump unchanged, Rule 14).
    if (hashburst_dump::isTargetLB(body)) {
        hashburst_dump::dumpExit(body);
        // No abort — let the pipeline run to completion. The trap
        // continues firing for every EXIT of this LB; the trace
        // accumulates all of them.
#if RT_MEASUREMENT
        // Per-burst submatch attribution for the hashburst dump's target LB.
        // File-bound like the phase report beside it, never stdout.
        std::filesystem::create_directories(".rt");
        std::ofstream c15Log(".rt/burst_phases.log", std::ios::app);
        c15Log << "[C15-SUB] accepted="
                  << phase2Executor.targetAccepted()
                  << " acceptedUnlinkedDiv="
                  << phase2Executor.targetAcceptedUnlinked()
                  << " attempts="
                  << phase2Executor.targetAttempts()
                  << " attemptsUnlinkedDiv="
                  << phase2Executor.targetAttemptsUnlinked()
                  << "\n";
#endif
    }

    // Stage outgoing mail off the deloadable arena AFTER dumpExit (Rule 14)
    // and BEFORE releasing stewardClaim to Idle so ProofBarrier::finish can
    // commit without reloading evicted logic blocks (D-926).
    if (stagedMailOut.isOpen()
        && !parameters.compressor_mode
        && body.mailOutPending
        && !stagedMailOut.isExcluded(&body)) {
        if (mailLog.hasReaders(&body)) {
            stagedMailOut.stageBlock(body, coreId, genScratchArenas().forSlot(coreId));
        } else {
            body.clearMailOut();
        }
    }

    // Release the claim — phase 3 is done with this LB; deloadable again
    // (the steward may now reclaim it).
#if PHASE13_DEEP_TIMING
    recordPhase3Detail(Phase13TimingSlot::quiescenceAndDumps,
                       quiescenceAndDumpsStarted);
    const auto releaseClaimStarted = std::chrono::steady_clock::now();
#endif
    if (manageClaim && steward) {
        assert(body.stewardClaim.load(std::memory_order_relaxed)
                   == static_cast<uint8_t>(Memory::StewardClaim::WorkerOwned)
               && "phase-3 release of an LB not held WorkerOwned");
        body.stewardClaim.store(
            static_cast<uint8_t>(Memory::StewardClaim::Idle),
            std::memory_order_release);
    }
#if PHASE13_DEEP_TIMING
    recordPhase3Detail(Phase13TimingSlot::releaseClaim,
                       releaseClaimStarted);
#endif
}



// Count disjuncts in an expanded OR expression like !(&!(&!(d1)!(d2))!(d3))
// Parses the nested right-associative !(&...) structure.
static int countOrDisjuncts(const std::string& expr) {
    if (expr.size() < 4 || expr.substr(0, 3) != "!(&") return 1;
    // Strip !(&...) → inner content (two children, each starting with !)
    std::string inner = expr.substr(3, expr.size() - 4);
    // Find end of first child by tracking paren depth
    int depth = 0;
    bool seenOpen = false;
    for (size_t i = 0; i < inner.size(); ++i) {
        if (inner[i] == '(' || inner[i] == '[') { depth++; seenOpen = true; }
        if (inner[i] == ')' || inner[i] == ']') depth--;
        if (seenOpen && depth == 0) {
            return countOrDisjuncts(inner.substr(0, i + 1)) + 1;
        }
    }
    return 1; // malformed fallback
}



/// @brief Adopt the discover templates the workers finished in this
///        burst's sweep into the batch store and log the adoption
///        (D-1110).
///
/// @details
/// The seam of `executeFusedBurst`, right after the sweep's pool returned and the
/// steward's phase window closed: the main thread is alone, the slot memos
/// hold what the workers built, and no block's statement drain runs. Calls
/// `DiscoveryTemplateStore::adopt` (which asserts the seam) and writes one
/// `[DISCOVERY-TEMPLATES]` line to the run diagnostics: the templates
/// adopted, the batch store's template count and arena blocks, and the
/// blocks the slot memos held before they were emptied.
///
/// @return Nothing.
/// @see DiscoveryTemplateStore::adopt, executeFusedBurst.
void Prover::adoptDiscoveryTemplates() {
    const DiscoveryTemplateAdoption adoption = discoveryTemplateStore.adopt();
    diagnosticsLog() << "[DISCOVERY-TEMPLATES] adopted=" << adoption.adopted
        << " batch_templates=" << adoption.batchTemplates
        << " batch_blocks=" << adoption.batchBlocks
        << " slot_blocks=" << adoption.slotBlocks
        << " generation=" << adoption.generation
        << " drops=" << adoption.drops << '\n';
}

/// @brief Tie the batch store of discover templates to the registry's
///        current generation before a burst's sweep
///        (D-1110).
///
/// @details
/// The seam of both burst executors before their sweep, after the burst's
/// compile seams (`proveKernel`'s reduced-OR closure, the barrier's drains):
/// the main thread is alone and the slot memos are empty. Calls
/// `DiscoveryTemplateStore::alignGeneration` with
/// `CompiledDefinitionRegistry::discoverWalkGeneration`, which empties the
/// batch store when a seam moved the generation since its templates were
/// built.
///
/// @return Nothing.
/// @see DiscoveryTemplateStore::alignGeneration, adoptDiscoveryTemplates,
///      executeFusedBurst.
void Prover::alignDiscoveryTemplates() {
    discoveryTemplateStore.alignGeneration(definitions.discoverWalkGeneration());
}

/// @brief Run Phases 1, 2 (fire + finalize) and 3 of one unsplit logic block
///        under a single `stewardClaim` on the calling worker.
///
/// @details
/// Claims and loads @p body once at entry (if `steward` is present), invokes
/// `performElemPhase1` (`manageClaim = false`), `Phase2Executor::runUnsplitPhase2`
/// (`manageClaim = false`), and `performElemPhase3` (`manageClaim = false`) back
/// to back, returning slot scratch arenas after each phase and releasing
/// `stewardClaim` to `Idle` once at exit.
///
/// @param body               The unsplit logic block to step through a full burst.
/// @param slot               Calling worker slot index.
/// @param phase1Nanoseconds  Receives Phase 1 duration on this worker.
/// @param fireNanoseconds    Receives Phase 2 fire duration on this worker.
/// @param finalizeNanoseconds Receives Phase 2 finalize duration on this worker.
/// @param phase3Nanoseconds  Receives Phase 3 duration on this worker.
/// @param workOut            Receives Phase 2 firing work figure (`0` if inactive).
/// @param doomedOut          Receives whether a burst early-exit doom trigger fired.
/// @return Nothing.
/// @invariant Block claim ends `Idle` (when `steward` is live) and slot scratch
///            blocks are returned before return.
/// @see performElemPhase1, Phase2Executor::runUnsplitPhase2, performElemPhase3,
///      executeFusedBurst.
void Prover::runSingleBlockBurst(Memory& body, unsigned slot,
                                 int64_t& phase1Nanoseconds,
                                 int64_t& fireNanoseconds,
                                 int64_t& finalizeNanoseconds,
                                 int64_t& phase3Nanoseconds,
                                 int64_t& workOut, bool& doomedOut) {
    const auto elapsedNs = [](std::chrono::steady_clock::time_point from) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - from).count();
    };
    if (steward) steward->claimAndLoadForWork(body, /*phase=*/1, lbdeload::kDeloadDirectory);

    const auto p1Start = std::chrono::steady_clock::now();
    gl::WorkerContext::setParallelWorkerPhase(true);
    this->performElemPhase1(body, slot, /*manageClaim=*/false);
    gl::WorkerContext::setParallelWorkerPhase(false);
    releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), slot);
    phase1Nanoseconds = elapsedNs(p1Start);

    phase2Executor.runUnsplitPhase2(body, slot, /*registryLimit=*/-1,
                                    fireNanoseconds, finalizeNanoseconds,
                                    workOut, doomedOut, /*manageClaim=*/false);

    const auto p3Start = std::chrono::steady_clock::now();
    gl::WorkerContext::setParallelWorkerPhase(true);
    this->performElemPhase3(body, slot, /*manageClaim=*/false);
    gl::WorkerContext::setParallelWorkerPhase(false);
    releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), slot);
    phase3Nanoseconds = elapsedNs(p3Start);

    if (steward) {
        assert(body.stewardClaim.load(std::memory_order_relaxed)
                   == static_cast<uint8_t>(Memory::StewardClaim::WorkerOwned)
               && "runSingleBlockBurst: release of a block not held WorkerOwned");
        body.stewardClaim.store(static_cast<uint8_t>(Memory::StewardClaim::Idle),
                                std::memory_order_release);
    }
}

/// @brief Run one burst of any batch in a single fused sweep.
///
/// @details
/// Executes Phase 1 + Phase 2 (fire + finalize) + Phase 3 under a single
/// `stewardClaim` per active logic block inside one worker pool and one
/// `MemorySteward` phase window. In deterministic LPT order (split blocks first,
/// descending previous work and statement count), owners start Phase 1 and Phase 2
/// (`prepareJoinBlock` -> `firePreparedJoinPart`). Once a block advances past chunk 0,
/// the owner prebuilds row orders and opens an `InFlightSlot` so idle workers help
/// steal chunks before waiting for remaining helpers; the block owner runs
/// `performElemPhase2`, frees part page sets, runs `performElemPhase3`, and releases
/// the block to `Idle`. Unsplit non-helping execution runs via `runSingleBlockBurst`.
/// After the pool joins, updates `numberOfParts` via `Phase2Executor::updateStragglerSplits`.
///
/// @param active           The burst's active blocks in deterministic grid order.
/// @param workers          Number of worker threads; worker `s` uses slot `s`.
/// @param phase1Seconds    Receives Phase 1's attributed share of the sweep wall time.
/// @param phase2Seconds    Receives Phase 2's attributed share of the sweep wall time.
/// @param phase3Seconds    Receives Phase 3's attributed share of the sweep wall time.
/// @param phase2StartedOut Receives `started + phase1Seconds`.
/// @param trapPh1Ns        Per-block phase-1 worker times (RT measurement builds).
/// @param trapPh2Ns        Per-block phase-2 fire worker times (RT measurement builds).
/// @param trapFinNs        Per-block finalize worker times (RT measurement builds).
/// @param trapPh3Ns        Per-block phase-3 worker times (RT measurement builds).
/// @param trapWork         Per-block split-invariant work totals (RT measurement builds).
/// @param skipped          Optional quiescent-skipped blocks for steward eviction.
/// @return Nothing.
/// @invariant Every worker joins, every block claim is `Idle`, and slot scratch arenas
///            are returned before exit.
/// @see proveKernel, runSingleBlockBurst, Phase2Executor::updateStragglerSplits.
void Prover::executeFusedBurst(const std::vector<Memory*>& active, unsigned workers,
    double& phase1Seconds, double& phase2Seconds, double& phase3Seconds,
    std::chrono::steady_clock::time_point& phase2StartedOut
#if RT_MEASUREMENT
    , std::vector<int64_t>& trapPh1Ns, std::vector<int64_t>& trapPh2Ns,
    std::vector<int64_t>& trapFinNs, std::vector<int64_t>& trapPh3Ns,
    std::vector<int64_t>& trapWork
#endif
    , const std::vector<Memory*>* skipped
) {
    assert(workers >= 1 && "executeFusedBurst: requires at least one worker");
    const auto started = std::chrono::steady_clock::now();
    const auto elapsedNs = [](std::chrono::steady_clock::time_point from) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - from).count();
    };
    if (active.empty()) {
        phase1Seconds = 0.0;
        phase2Seconds = 0.0;
        phase3Seconds = 0.0;
        phase2StartedOut = started;
        ++phase2MeasuredIterations;
        diagnosticsLog() << "[PHASE2-TIMING] iteration_seconds=0"
            << " cumulative_seconds=" << phase2CumulativeSeconds
            << " iterations=" << phase2MeasuredIterations
            << " active_logical_blocks=0" << std::endl;
        return;
    }

    const bool joinSplit = parameters.lb_split && !parameters.disable_lb_split
        && parameters.join_block_split && !parameters.compressor_mode;
    assert(static_cast<int>(logicalCores) <= gl::HashRequestGenerator::kMaxSplitParts
        && "logicalCores exceeds kMaxSplitParts - raise the named constant "
           "deliberately for a machine with more cores than the ceiling");

    ensureCeJoinWorkerPoolStarted();
    const unsigned poolWorkers =
        (std::min)(workers, ceJoinWorkerPool().workerCount() + 1);
    const unsigned helpers = poolWorkers > 1 ? poolWorkers - 1 : 0u;
    const bool dynamicHelp = joinSplit && poolWorkers > 1;

    const int32_t burstStart = DemandBuiltRuleRegistry::instance().count();
    const std::size_t M = active.size();
    std::vector<int> isSplit(M, 0);
    std::vector<int64_t> prevWork(M, 0);
    std::vector<int64_t> stmtCount(M, 0);
    std::vector<std::size_t> dispatchOrder(M);
    for (std::size_t li = 0; li < M; ++li) {
        isSplit[li] = (joinSplit && active[li]->numberOfParts > 1) ? 1 : 0;
        const auto it = lastBurstWorkByBlock.find(active[li]);
        prevWork[li] = (it != lastBurstWorkByBlock.end()) ? it->second : 0;
        stmtCount[li] = active[li]->lastEncodedStatementCount;
        dispatchOrder[li] = li;
    }
    std::sort(dispatchOrder.begin(), dispatchOrder.end(),
        [&](std::size_t a, std::size_t b) {
            if (isSplit[a] != isSplit[b]) return isSplit[a] > isSplit[b];
            if (prevWork[a] != prevWork[b]) return prevWork[a] > prevWork[b];
            if (stmtCount[a] != stmtCount[b]) return stmtCount[a] > stmtCount[b];
            return a < b;
        });
    std::vector<Memory*> dispatchBlocks(M);
    for (std::size_t u = 0; u < M; ++u) dispatchBlocks[u] = active[dispatchOrder[u]];

    std::vector<int64_t> lbTotalSub(M, 0);
    std::vector<int64_t> lbMaxSub(M, 0);
    std::vector<char> lbDoomed(M, 0);

    struct InFlightSlot {
        std::mutex mu;
        std::condition_variable doneCv;
        bool open = false;
        std::atomic<bool> openHint{ false };
        int activeHelpers = 0;
        int usedParts = 0;
        int maxParts = 0;
        const Memory* body = nullptr;
        JoinPreparedBlock* prepared = nullptr;
        std::atomic<int64_t> doomLine{ kNoDoomLine };
        std::atomic<int64_t> joinChunkClaims{ 0 };
        std::deque<std::optional<SealedPageSet>> partPages;
        std::vector<int64_t> partWork;
#if RT_MEASUREMENT
        std::vector<int64_t> partNs;
#endif
    };

    std::deque<InFlightSlot> inFlight;
    if (dynamicHelp) {
        inFlight.resize(poolWorkers);
        for (unsigned s = 0; s < poolWorkers; ++s) {
            inFlight[s].maxParts = static_cast<int>(poolWorkers);
            for (unsigned p = 0; p < poolWorkers; ++p) inFlight[s].partPages.emplace_back();
            inFlight[s].partWork.assign(poolWorkers, 0);
#if RT_MEASUREMENT
            inFlight[s].partNs.assign(poolWorkers, 0);
#endif
        }
    }

    std::vector<int64_t> phase1Ns(poolWorkers, 0), fireNs(poolWorkers, 0),
        finalizeNs(poolWorkers, 0), phase3Ns(poolWorkers, 0);
    alignDiscoveryTemplates();
    theoremStore.syncJoinRuleIndexes();
    {
        std::atomic<std::size_t> dispatchCursor{ 0 };
        std::atomic<std::size_t> blocksRemaining{ M };
        std::atomic<int> openInFlightCount{ 0 };
        std::mutex helpMutex;
        std::condition_variable helpCv;

        gl::memory_census::markPhase(gl::PoolPhase::Phase1);
        if (steward)
            steward->beginPhaseWindow(/*phase=*/1, &dispatchCursor, &dispatchBlocks, poolWorkers,
                                      lbdeload::kDeloadDirectory, skipped);

        struct FusedBurstCtx {
            Prover* prover;
            const std::vector<Memory*>* active;
            const std::vector<std::size_t>* dispatchOrder;
            unsigned poolWorkers;
            bool dynamicHelp;
            int32_t burstStart;
            std::atomic<std::size_t>* dispatchCursor;
            std::atomic<std::size_t>* blocksRemaining;
            std::atomic<int>* openInFlightCount;
            std::mutex* helpMutex;
            std::condition_variable* helpCv;
            std::deque<InFlightSlot>* inFlight;
            std::vector<int64_t>* lbTotalSub;
            std::vector<int64_t>* lbMaxSub;
            std::vector<char>* lbDoomed;
            std::vector<int64_t>* phase1Ns;
            std::vector<int64_t>* fireNs;
            std::vector<int64_t>* finalizeNs;
            std::vector<int64_t>* phase3Ns;
#if RT_MEASUREMENT
            std::vector<int64_t>* trapPh1Ns;
            std::vector<int64_t>* trapPh2Ns;
            std::vector<int64_t>* trapFinNs;
            std::vector<int64_t>* trapPh3Ns;
#endif
        };

        FusedBurstCtx ctx{
            this, &active, &dispatchOrder, poolWorkers, dynamicHelp, burstStart,
            &dispatchCursor, &blocksRemaining, &openInFlightCount, &helpMutex, &helpCv,
            &inFlight, &lbTotalSub, &lbMaxSub, &lbDoomed,
            &phase1Ns, &fireNs, &finalizeNs, &phase3Ns
#if RT_MEASUREMENT
            , &trapPh1Ns, &trapPh2Ns, &trapFinNs, &trapPh3Ns
#endif
        };

        struct OpenHelperCtx {
            InFlightSlot* slot;
            JoinPreparedBlock* prep;
            FusedBurstCtx* fctx;
        };

        const ParkedWorkerPool::IndexedJob worker = [](unsigned cid, void* opaque) {
            FusedBurstCtx& fctx = *static_cast<FusedBurstCtx*>(opaque);
            const auto elapsedNs = [](std::chrono::steady_clock::time_point from) {
                return std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - from).count();
            };
            const auto openSlotForHelpers = [](void* raw) {
                OpenHelperCtx& octx = *static_cast<OpenHelperCtx*>(raw);
                JoinFiring::prebuildOrders(*octx.prep);
                {
                    std::lock_guard<std::mutex> lk(octx.slot->mu);
                    octx.slot->open = true;
                    octx.slot->openHint.store(true, std::memory_order_release);
                    octx.fctx->openInFlightCount->fetch_add(1, std::memory_order_acq_rel);
                }
                {
                    std::lock_guard<std::mutex> hlk(*octx.fctx->helpMutex);
                    octx.fctx->helpCv->notify_all();
                }
            };

            gl::WorkerContext::setBurstStartDemandBuiltCount(fctx.burstStart);
            const std::size_t totalBlocks = fctx.dispatchOrder->size();

            for (;;) {
                // 1. Help any open Phase 2 Join straggler first.
                if (fctx.dynamicHelp && fctx.openInFlightCount->load(std::memory_order_acquire) > 0) {
                    bool helped = false;
                    for (unsigned offset = 1; offset < fctx.poolWorkers; ++offset) {
                        const unsigned s = (cid + offset) % fctx.poolWorkers;
                        InFlightSlot& st = (*fctx.inFlight)[s];
                        if (!st.openHint.load(std::memory_order_relaxed)) continue;
                        int ordinal = -1;
                        const Memory* helpBody = nullptr;
                        const JoinPreparedBlock* helpPrep = nullptr;
                        {
                            std::lock_guard<std::mutex> lk(st.mu);
                            if (st.open && st.usedParts < st.maxParts) {
                                ordinal = st.usedParts++;
                                ++st.activeHelpers;
                                helpBody = st.body;
                                helpPrep = st.prepared;
                                if (st.usedParts == st.maxParts) {
                                    st.open = false;
                                    st.openHint.store(false, std::memory_order_release);
                                    fctx.openInFlightCount->fetch_sub(1, std::memory_order_acq_rel);
                                }
                            }
                        }
                        if (ordinal < 0) continue;

                        SealedPageSet& ps = st.partPages[static_cast<std::size_t>(ordinal)].emplace();
                        ps.bind(&staticMemory());
                        const auto fireStart = std::chrono::steady_clock::now();
                        const int64_t partWork = fctx.prover->phase2Executor.firePreparedJoinPart(
                            *helpBody, *helpPrep, cid, ps, st.doomLine, &st.joinChunkClaims,
                            ordinal, /*releaseScratch=*/true);
                        ps.seal();
                        const int64_t fire = elapsedNs(fireStart);
                        (*fctx.fireNs)[cid] += fire;
                        st.partWork[static_cast<std::size_t>(ordinal)] = partWork;
#if RT_MEASUREMENT
                        st.partNs[static_cast<std::size_t>(ordinal)] = fire;
#endif
                        {
                            std::lock_guard<std::mutex> lk(st.mu);
                            if (st.open) {
                                st.open = false;
                                st.openHint.store(false, std::memory_order_release);
                                fctx.openInFlightCount->fetch_sub(1, std::memory_order_acq_rel);
                            }
                            --st.activeHelpers;
                            if (st.activeHelpers == 0 && !st.open) {
                                st.doneCv.notify_one();
                            }
                        }
                        helped = true;
                        break;
                    }
                    if (helped) continue;
                }

                // 2. Claim the next LPT-ordered block.
                if (fctx.dispatchCursor->load(std::memory_order_relaxed) < totalBlocks) {
                    const std::size_t u = fctx.dispatchCursor->fetch_add(1, std::memory_order_relaxed);
                    if (u < totalBlocks) {
                        const std::size_t li = (*fctx.dispatchOrder)[u];
                        Memory& b = *(*fctx.active)[li];
                        if (!fctx.dynamicHelp) {
                            int64_t p1 = 0, fire = 0, finStep = 0, p3 = 0, work = 0;
                            bool doomed = false;
                            fctx.prover->runSingleBlockBurst(b, cid, p1, fire, finStep, p3, work, doomed);
                            (*fctx.lbTotalSub)[li] = work;
                            (*fctx.lbMaxSub)[li] = work;
                            (*fctx.lbDoomed)[li] = doomed ? 1 : 0;
                            (*fctx.phase1Ns)[cid] += p1;
                            (*fctx.fireNs)[cid] += fire;
                            (*fctx.finalizeNs)[cid] += finStep;
                            (*fctx.phase3Ns)[cid] += p3;
#if RT_MEASUREMENT
                            (*fctx.trapPh1Ns)[li] += p1;
                            (*fctx.trapPh2Ns)[li] += fire;
                            (*fctx.trapFinNs)[li] += finStep;
                            (*fctx.trapPh3Ns)[li] += p3;
#endif
                        } else {
                            gl::WorkerContext::setCoreId(static_cast<int>(cid));
                            if (fctx.prover->steward)
                                fctx.prover->steward->claimAndLoadForWork(
                                    b, /*phase=*/1, lbdeload::kDeloadDirectory);

                            const auto p1Start = std::chrono::steady_clock::now();
                            gl::WorkerContext::setParallelWorkerPhase(true);
                            fctx.prover->performElemPhase1(b, cid, /*manageClaim=*/false);
                            gl::WorkerContext::setParallelWorkerPhase(false);
                            releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), cid);
                            const int64_t p1 = elapsedNs(p1Start);
                            (*fctx.phase1Ns)[cid] += p1;
#if RT_MEASUREMENT
                            (*fctx.trapPh1Ns)[li] += p1;
#endif

                            if (!b.isActive) {
                                const auto finStart = std::chrono::steady_clock::now();
                                gl::WorkerContext::setCoreId(static_cast<int>(cid));
                                gl::WorkerContext::setParallelWorkerPhase(true);
                                gl::WorkerContext::setPhase2Finalize(true);
#if RT_MEASUREMENT
                                gl::rt_tracker::setRtFinalizePoolThread(true);
#endif
                                fctx.prover->phase2Executor.performElemPhase2(b, nullptr, 0, kNoDoomLine);
#if RT_MEASUREMENT
                                gl::rt_tracker::setRtFinalizePoolThread(false);
#endif
                                gl::WorkerContext::setPhase2Finalize(false);
                                gl::WorkerContext::setParallelWorkerPhase(false);
                                releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), cid);
                                const int64_t finStep = elapsedNs(finStart);
                                (*fctx.finalizeNs)[cid] += finStep;
#if RT_MEASUREMENT
                                (*fctx.trapFinNs)[li] += finStep;
#endif

                                const auto p3Start = std::chrono::steady_clock::now();
                                gl::WorkerContext::setParallelWorkerPhase(true);
                                fctx.prover->performElemPhase3(b, cid, /*manageClaim=*/false);
                                gl::WorkerContext::setParallelWorkerPhase(false);
                                releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), cid);
                                const int64_t p3 = elapsedNs(p3Start);
                                (*fctx.phase3Ns)[cid] += p3;
#if RT_MEASUREMENT
                                (*fctx.trapPh3Ns)[li] += p3;
#endif
                            } else {
                                ScratchArena& ownerGen = genScratchArenas().forSlot(cid);
                                const ArenaOffset prepMark = ownerGen.cursor();
                                JoinPreparedBlock prep;
                                fctx.prover->phase2Executor.prepareJoinBlock(b, ownerGen, prep);

                                InFlightSlot& my = (*fctx.inFlight)[cid];
                                my.body = &b;
                                my.prepared = &prep;
                                my.doomLine.store(kNoDoomLine, std::memory_order_relaxed);
                                my.joinChunkClaims.store(0, std::memory_order_relaxed);
                                my.usedParts = 1;
                                my.activeHelpers = 0;
                                my.open = false;
                                my.openHint.store(false, std::memory_order_relaxed);

                                OpenHelperCtx openCtx{ &my, &prep, &fctx };
                                void (*onChunkAdvance)(void*) = nullptr;
                                void* onChunkAdvanceCtx = nullptr;
                                if (b.numberOfParts > 1) {
                                    openSlotForHelpers(&openCtx);
                                } else {
                                    onChunkAdvance = openSlotForHelpers;
                                    onChunkAdvanceCtx = &openCtx;
                                }

                                SealedPageSet& ownPages = my.partPages[0].emplace();
                                ownPages.bind(&staticMemory());
                                const auto fireStart = std::chrono::steady_clock::now();
                                const int64_t ownWork = fctx.prover->phase2Executor.firePreparedJoinPart(
                                    b, prep, cid, ownPages, my.doomLine, &my.joinChunkClaims,
                                    /*ordinal=*/0, /*releaseScratch=*/false,
                                    onChunkAdvance, onChunkAdvanceCtx);
                                ownPages.seal();
                                const int64_t ownFire = elapsedNs(fireStart);
                                (*fctx.fireNs)[cid] += ownFire;
                                my.partWork[0] = ownWork;
#if RT_MEASUREMENT
                                my.partNs[0] = ownFire;
#endif

                                int partCount = 1;
                                {
                                    std::unique_lock<std::mutex> lk(my.mu);
                                    if (my.open) {
                                        my.open = false;
                                        my.openHint.store(false, std::memory_order_release);
                                        fctx.openInFlightCount->fetch_sub(1, std::memory_order_acq_rel);
                                    }
                                    my.doneCv.wait(lk, [&] { return my.activeHelpers == 0; });
                                    partCount = my.usedParts;
                                }
                                my.body = nullptr;
                                my.prepared = nullptr;

                                int64_t totalWork = 0;
                                int64_t maxWork = 0;
                                for (int p = 0; p < partCount; ++p) {
                                    const int64_t pw = my.partWork[static_cast<std::size_t>(p)];
                                    totalWork += pw;
                                    if (pw > maxWork) maxWork = pw;
#if RT_MEASUREMENT
                                    (*fctx.trapPh2Ns)[li] += my.partNs[static_cast<std::size_t>(p)];
#endif
                                }
                                const int64_t finalDoom = my.doomLine.load(std::memory_order_relaxed);
                                (*fctx.lbTotalSub)[li] = totalWork;
                                (*fctx.lbMaxSub)[li] = maxWork;
                                (*fctx.lbDoomed)[li] = (finalDoom != kNoDoomLine) ? 1 : 0;

                                ownerGen.popTo(prepMark);
                                releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), cid);

                                SealedPageSet* ptrs[gl::HashRequestGenerator::kMaxSplitParts];
                                for (int p = 0; p < partCount; ++p)
                                    ptrs[p] = &(*my.partPages[static_cast<std::size_t>(p)]);

                                const auto finStart = std::chrono::steady_clock::now();
                                gl::WorkerContext::setCoreId(static_cast<int>(cid));
                                gl::WorkerContext::setParallelWorkerPhase(true);
                                gl::WorkerContext::setPhase2Finalize(true);
#if RT_MEASUREMENT
                                gl::rt_tracker::setRtFinalizePoolThread(true);
#endif
                                fctx.prover->phase2Executor.performElemPhase2(b, ptrs, partCount, finalDoom);
#if RT_MEASUREMENT
                                gl::rt_tracker::setRtFinalizePoolThread(false);
#endif
                                gl::WorkerContext::setPhase2Finalize(false);
                                gl::WorkerContext::setParallelWorkerPhase(false);
                                for (int p = 0; p < partCount; ++p) {
                                    ptrs[p]->freePages();
                                    my.partPages[static_cast<std::size_t>(p)].reset();
                                }
                                releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), cid);
                                const int64_t finStep = elapsedNs(finStart);
                                (*fctx.finalizeNs)[cid] += finStep;
#if RT_MEASUREMENT
                                (*fctx.trapFinNs)[li] += finStep;
#endif

                                const auto p3Start = std::chrono::steady_clock::now();
                                gl::WorkerContext::setParallelWorkerPhase(true);
                                fctx.prover->performElemPhase3(b, cid, /*manageClaim=*/false);
                                gl::WorkerContext::setParallelWorkerPhase(false);
                                releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(), cid);
                                const int64_t p3 = elapsedNs(p3Start);
                                (*fctx.phase3Ns)[cid] += p3;
#if RT_MEASUREMENT
                                (*fctx.trapPh3Ns)[li] += p3;
#endif
                            }

                            if (fctx.prover->steward) {
                                assert(b.stewardClaim.load(std::memory_order_relaxed)
                                           == static_cast<uint8_t>(Memory::StewardClaim::WorkerOwned)
                                       && "executeFusedBurst: release of a block not held WorkerOwned");
                                b.stewardClaim.store(static_cast<uint8_t>(Memory::StewardClaim::Idle),
                                                     std::memory_order_release);
                            }
                        }

                        if (fctx.blocksRemaining->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            std::lock_guard<std::mutex> hlk(*fctx.helpMutex);
                            fctx.helpCv->notify_all();
                        }
                        continue;
                    }
                }

                // 3. No block left to start: sleep until either a block opens for
                //    helping or all blocks finish.
                if (fctx.blocksRemaining->load(std::memory_order_acquire) == 0) break;
                if (!fctx.dynamicHelp) break;
                if (fctx.openInFlightCount->load(std::memory_order_acquire) > 0) {
                    std::this_thread::yield();
                    continue;
                }
                std::unique_lock<std::mutex> hlk(*fctx.helpMutex);
                fctx.helpCv->wait(hlk, [&] {
                    return fctx.openInFlightCount->load(std::memory_order_acquire) > 0
                        || fctx.blocksRemaining->load(std::memory_order_acquire) == 0;
                });
            }

            gl::WorkerContext::setBurstStartDemandBuiltCount(-1);
        };

        ceJoinWorkerPool().runIndexed(helpers, worker, &ctx);

        if (steward) steward->endPhaseWindow();
        adoptDiscoveryTemplates();
        for (gl::GlobalMemoryManager* manager : { &gl::staticMemory(),
                &gl::persistentMemory(), &gl::mailMemory(), &gl::lbMemory() })
            manager->trimRecycledBlocks(gl::kRecycledWarmBytes);
        gl::memory_census::markPhase(gl::PoolPhase::Barrier);
    }

#ifdef USE_MIMALLOC
    mi_collect(true);
#endif

    for (std::size_t li = 0; li < M; ++li) {
        lastBurstWorkByBlock[active[li]] = lbDoomed[li] ? 0 : lbTotalSub[li];
    }
    if (joinSplit) {
        phase2Executor.updateStragglerSplits(active, lbTotalSub, lbMaxSub, lbDoomed);
    }
#if RT_MEASUREMENT
    for (std::size_t li = 0; li < M; ++li) trapWork[li] = lbTotalSub[li];
#endif

    const double sweepSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    int64_t p1Total = 0, fireTotal = 0, finalizeTotal = 0, phase3Total = 0;
    for (unsigned s = 0; s < poolWorkers; ++s) {
        p1Total += phase1Ns[s];
        fireTotal += fireNs[s];
        finalizeTotal += finalizeNs[s];
        phase3Total += phase3Ns[s];
    }
    const int64_t workerTotal = p1Total + fireTotal + finalizeTotal + phase3Total;
    double finalizeSeconds = 0.0;
    if (workerTotal > 0) {
        const double perWorkerNs = sweepSeconds / static_cast<double>(workerTotal);
        phase1Seconds = perWorkerNs * static_cast<double>(p1Total);
        finalizeSeconds = perWorkerNs * static_cast<double>(finalizeTotal);
        phase2Seconds = perWorkerNs * static_cast<double>(fireTotal) + finalizeSeconds;
        phase3Seconds = perWorkerNs * static_cast<double>(phase3Total);
    } else {
        phase1Seconds = sweepSeconds;
        phase2Seconds = 0.0;
        phase3Seconds = 0.0;
    }
    phase2StartedOut = started + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(phase1Seconds));
    phase2CumulativeSeconds += phase2Seconds;
    ++phase2MeasuredIterations;
    diagnosticsLog() << "[PHASE2-TIMING] iteration_seconds=" << phase2Seconds
        << " cumulative_seconds=" << phase2CumulativeSeconds
        << " iterations=" << phase2MeasuredIterations
        << " active_logical_blocks=" << active.size() << std::endl;
#if RT_MEASUREMENT
    gl::rt_tracker::addRtPhaseWallSeconds(2, phase2Seconds);
    gl::rt_tracker::addRtFinalizeWallSeconds(finalizeSeconds);
#endif
}

/// @brief Drive one outer iteration over every LB in `bodies` — the
/// prover's main parallel hash-burst loop.
///
/// @details
/// Spawns a worker pool sized at `logicalCores`; the cycle runs as three
/// barriered phase sweeps (`performElemPhase1` -> join -> phase 2 -> join ->
/// `performElemPhase3` -> join), each a work-stealing sweep over the active LBs.
/// Phase 2 is the **flat (LB, part) executor pool** (one work-stealing pool over
/// every active LB's parts — a straggler contributes `logicalCores` expression
/// buckets, everything else one part) followed by a per-LB finalize
/// (`performElemPhase2`), in a <= 2-round loop: round 1 runs the producers +
/// unsplit bursts, round 2 runs the stragglers' buckets. The split is decided by
/// the end-of-iteration `isStraggler` stats pass (D-201).
/// Cross-LB state mutations are forbidden during the worker phase per
/// [I-28](../../docs/agentic_swdd/30_invariants.md#i-28); each worker writes only
/// to its own LB's local state and to the per-thread collectors
/// (`updateGlobalTuples`, the `updateGlobalSingleChapterPages` sealed set, the
/// per-core-slot mail outboxes).
///
/// After `pool.join()`, the post-parallel collector phase runs:
/// 1. The `MailLog` commit barrier — appends each LB's `mailOut` as one
///    batch (statements + exprOriginMap) to its log, which descendants pull
///    at the next iteration's phase 1; the per-item validity assert per
///    [I-26](../../docs/agentic_swdd/30_invariants.md#i-26) runs at the
///    receiver-side absorb.
/// 2. `updateGlobal` / `updateGlobalSingleChapter` — drains the per-thread
///    tuple queues into the global theorem list / dependencies.
/// 3. Equivalence-class merger pass — folds any new equalities
///    discovered this iteration.
///
/// The loop continues until either:
/// - no LB produced any new statement this iteration
///   (`Memory::deltaNumberStatements == 0` everywhere), or
/// - the iteration cap from `parameters` is reached.
///
/// @param bodies        LB pointers to iterate over.
/// @param iteration     Outer iteration counter.
/// @param ...           Routing parameters.
/// @invariant [I-26](../../docs/agentic_swdd/30_invariants.md#i-26),
///            [I-28](../../docs/agentic_swdd/30_invariants.md#i-28).
/// @see `performElemPhase1` / `performElemPhase2` / `performElemPhase3` — the per-LB phase workers.
/// @see `MailLog` — the per-LB pull logs that carry cross-LB mail (commit barrier here).
void Prover::proveKernel(const std::vector<Memory*>& bodies) {
    // The opt-in capture seam owns the full allocation walk.
    peak_snapshot::RootScope peakRoots(this,
        [](void* context) {
            auto& analyzer=*static_cast<Prover*>(context);
            assert(analyzer.steward);
            analyzer.steward->quiesce();
        },
        [](void* context) {
            auto& analyzer=*static_cast<Prover*>(context);
            GlobalMemoryManager* managers[]={&staticMemory(),&persistentMemory(),&mailMemory(),&lbMemory(),&runMemory()};
            const char* poolNames[]={"Main","Persistent","Mail","LogicBlockBodies","ContiguousRuns"};
            for(std::size_t index=0;index<std::size(managers);++index) {
                peak_snapshot::Scope pools("Pools");
                peak_snapshot::Scope pool(poolNames[index]);
                managers[index]->observeResidentRanges();
            }
            const auto observe=[](Memory& block) {
                peak_snapshot::Scope object("Memory");
                peak_snapshot::note(&block,sizeof(block),0);
                { peak_snapshot::Scope state("lbMemory");
                  { peak_snapshot::Scope arena("arena"); block.lbMemory.manager.observeResidentRanges(); }
                  if(block.lbMemory.manager.resident())
                      block.lbMemory.visitLiveBytes([](const char*,int64_t){});
                }
                { peak_snapshot::Scope goals("intToBeProved");
                  { peak_snapshot::Scope arena("arena"); block.persistentArena.observeResidentRanges(); }
                  block.intToBeProved.liveBytes();
                }
                { peak_snapshot::Scope mail("mailIn");
                  block.mailIn.arena_.observeResidentRanges();
                  if(block.mailIn.arenaInited_) {
                    peak_snapshot::measure("statements",block.mailIn.statements_,[&]{return block.mailIn.statements_.liveBytes();});
                    peak_snapshot::measure("origins",block.mailIn.origins_,[&]{return block.mailIn.origins_.liveBytes();});
                    peak_snapshot::measure("statementFlags",block.mailIn.statementFlags_,[&]{return block.mailIn.statementFlags_.liveBytes();});
                  }
                }
            };
            observe(analyzer.body);
            analyzer.lbStore.observeLiveSlots([&](void* slot){observe(*static_cast<Memory*>(slot));});
            { peak_snapshot::Scope owner("MailLog");
              analyzer.mailArena.observeResidentRanges();
              peak_snapshot::measure("mailBlobChunks",analyzer.mailLog.mailBlobChunks,[&]{return analyzer.mailLog.blobPoolLiveBytes();});
              peak_snapshot::measure("mailRefs",analyzer.mailLog.mailRefs,[&]{return analyzer.mailLog.mailRefs.liveBytes();});
              peak_snapshot::measure("mailHeads",analyzer.mailLog.mailHeads,[&]{return analyzer.mailLog.mailHeads.liveBytes();});
              peak_snapshot::measure("mailEdges",analyzer.mailLog.mailEdges,[&]{return analyzer.mailLog.mailEdges.liveBytes();});
              peak_snapshot::measure("mailCursor",analyzer.mailLog.mailCursor,[&]{return analyzer.mailLog.mailCursor.liveBytes();});
              peak_snapshot::measure("mailProducers",analyzer.mailLog.mailProducers,[&]{return analyzer.mailLog.mailProducers.liveBytes();});
            }
            { peak_snapshot::Scope owner("StagedMailOut");
              analyzer.stagedMailOut.observeResidentRanges();
            }
            { peak_snapshot::Scope owner("SimpleMapStore");
              analyzer.simpleMapArena.observeResidentRanges();
              peak_snapshot::measure("edges",analyzer.simpleMapStore.edges,[&]{return analyzer.simpleMapStore.edges.liveBytes();});
              peak_snapshot::measure("heads",analyzer.simpleMapStore.heads,[&]{return analyzer.simpleMapStore.heads.liveBytes();});
            }
            { peak_snapshot::Scope owner("skeletonInterner"); skeletonInterner().liveBytes(); }
            { peak_snapshot::Scope owner("mailInterner"); mailInterner().liveBytes(); }
            { peak_snapshot::Scope owner("batchByteDictionary"); batchByteDictionary().liveBytes(); }
            { peak_snapshot::Scope owner("batchByteCandidates");
              for(unsigned i=0;i<batchByteCandidates().stripeCount();++i)
                  peak_snapshot::measure("stripe",batchByteCandidates().stripe(i),[&]{return batchByteCandidates().stripe(i).liveBytes();}); }
            { peak_snapshot::Scope owner("stringScratch");
              for(unsigned i=0;i<scratchArenas().slotCount();++i) scratchArenas().forSlot(i).observeResidentRanges(); }
            { peak_snapshot::Scope owner("containerScratch");
              for(unsigned i=0;i<genScratchArenas().slotCount();++i) genScratchArenas().forSlot(i).observeResidentRanges(); }
            { peak_snapshot::Scope owner("dischargeScratch"); analyzer.dischargeScratch.observeResidentRanges(); }
            { peak_snapshot::Scope owner("ExpressionAnalyzerHeap");
                peak_snapshot::field("compiledExpressions",analyzer.definitions.entries());
                peak_snapshot::field("coreExpressionMap",analyzer.definitions.configurations());
                peak_snapshot::measure("updateGlobalTuples",analyzer.updateGlobalTuples,[&]{return analyzer.updateGlobalTuples.bytesAllocated();});
                peak_snapshot::field("globalTheoremList",analyzer.globalTheoremList);
                peak_snapshot::field("globalTheoremProducers",analyzer.globalTheoremProducers);
                peak_snapshot::field("retractedVacuousTheorems",analyzer.retractedVacuousTheorems);
                peak_snapshot::field("fullTheoremList",analyzer.fullTheoremList);
                peak_snapshot::field("lastCompressionSurvivors",analyzer.lastCompressionSurvivors);
                peak_snapshot::measure("inductionMemoryBlocks",analyzer.inductionMemoryBlocks,[&]{return analyzer.inductionMemoryBlocks.bytesAllocated();});
                peak_snapshot::measure("pendingTwinDeactivations",analyzer.pendingTwinDeactivations,[&]{return analyzer.pendingTwinDeactivations.bytesAllocated();});
                peak_snapshot::measure("pendingSubtreeDeactivations",analyzer.pendingSubtreeDeactivations,[&]{return analyzer.pendingSubtreeDeactivations.bytesAllocated();});
                peak_snapshot::measure("allMappingsAna",analyzer.allMappingsAna,[&]{return analyzer.allMappingsAna.bytesUsed();});
                peak_snapshot::field("permanentBodies",analyzer.permanentBodies);
                peak_snapshot::field("pendingCompactionQueue",analyzer.pendingCompactionQueue);
                peak_snapshot::field("pendingDischarge",analyzer.pendingDischarge);
                peak_snapshot::field("stewardEvictionPlan",analyzer.stewardEvictionPlan);
                peak_snapshot::field("operators",analyzer.definitions.operatorNames());
                peak_snapshot::field("expressionsFromConfig",analyzer.definitions.configuredNames());
            }
        });


    if (bodies.empty()) return;
    // Observation-only kernel seams (KernelTiming): entry to phase 1 and the
    // post-phase-3 barrier, written as one [KERNEL-SEAMS] line per call.
    const auto kernelStarted = std::chrono::steady_clock::now();

    // Every deactivateUnnecessary walk runs in this kernel's theorem drains
    // or in the in-run or seam, and is settled there; an owed sweep at entry
    // means a walk ran outside them, and its prune would miss the barrier
    // discharge (D-451).
    assert(!deactivationSweepOwed
        && "proveKernel entry: a deactivateUnnecessary walk outside the theorem drains left its sweep unsettled");

    // The reserved single-threaded slot serves the seams between iterations;
    // no scope on it is open here, so its blocks go back to the pool before
    // this iteration's phases draw from it.
    const unsigned seamScratchSlot = genScratchArenas().slotCount() - 1;
    releaseSlotScratch(scratchArenas(), genScratchArenas(), ruleStagings(),
                       seamScratchSlot);


    // Reduced-or closure for every or already in the registry (GL-binary
    // load, external-theorem precompile, prior seams) BEFORE this
    // iteration's bursts can flat-consume an or statement. Single-threaded
    // here — workers spawn later (I-137); idempotent, so the per-iteration
    // re-run costs one deduping registry scan.
    orRuleCompiler.preMintReducedOrs();
    // Every entity carries its contraposition records, supporting
    // implications and disintegration package before the sweep, so a seam
    // that prepares an entity for the first time prepares one no discover
    // template has read (D-1110).
    assert(definitions.walkFieldsPrepared()
        && "proveKernel: every compiled entity is prepared before the sweep");
    definitions.syncStaticImage();

    const unsigned workers = logicalCores;

    // Active set at this cycle's start. The barriered phases run phase 1 / 2 / 3
    // over exactly the LBs a per-LB loop would have stepped
    // (active when pulled): intra-cycle deactivation only flips active -> inactive
    // (a child's reactivation is in the post-join drain, I-28), and an LB never
    // reads another's state intra-cycle, so collecting the set once here matches
    // the old `if(!isActive) continue` admission. See D-114.
    std::vector<Memory*> active;
    active.reserve(bodies.size());
    std::vector<Memory*> allActive;
    allActive.reserve(bodies.size());
    // Quiescent-burst skip (D-194): sweep an active LB iff it
    // may produce work this burst. `skipEnabled` gates the whole filter off during
    // warm-up (belt) and when the config disables it. An eligible LB is
    // skipped only when it has NO producer-side
    // work (hasWork clear) AND NO un-ingested ancestor mail (mailPeek false); a
    // compressor node, a root unregistered in the mail log, is skipped on hasWork
    // alone (D-664). mailPeek is polled fresh
    // each iteration, so a cross-LB commit at iteration N wakes the recipient at
    // the N+1 active-build — the identical iteration the reference would pull, so
    // no mail latency is added (I-55). The predicate reads ONLY never-deloaded
    // logical state (hasWork on the LB slab, mailPeek on the mail pool); it never
    // reads resident() / blocksInUse() — the I-106 / I-108 / D-149 determinism
    // doctrine. A skipped LB stays isActive and keeps its claim/pager state
    // untouched: it is unswept this round, not deactivated, so the pager's sweep
    // window never includes it and it evicts and stays evicted at 4 GiB.

    // A compressor node is a root that receives no mail: it is not registered
    // in the mail log, and only its own hasWork can wake it
    // (D-664).
    const bool skipEnabled = !warmUpPhase;
    const auto quiescent = [this](Memory* b) {
        if (parameters.compressor_mode) {
            assert(b->parentMemory == nullptr
                && "proveKernel: a compressor node is a root without mail");
            return !b->hasWork;
        }
        // A block that reads shared anchor facts wakes when the store grew
        // since its last intake, as the anchor's mail woke it before the
        // facts left it (D-868).
        if (b->readsSharedFacts && gl::sharedFactStore().count() > b->sharedFactsSeen) return false;
        return !b->hasWork && !mailLog.mailPeek(b);
    };
    std::vector<Memory*> skippedBlocks;
    int skipped = 0;
    for (Memory* b : bodies) {
        if (!(b && b->isActive)) continue;
        if (parameters.compressor_mode) {
            assert(b != &this->body && b->parentMemory == nullptr
                && "proveKernel: compressor_mode requires root blocks distinct from body");
        }
        allActive.push_back(b);
        if (skipEnabled && quiescent(b)) { ++skipped; skippedBlocks.push_back(b); continue; }
        active.push_back(b);
    }
    lastSweptCount = static_cast<int>(active.size());
    lastSkippedCount = skipped;
    if (parameters.compressor_mode && steward->allowsSsdDeload()) {
        for (auto it = permanentBodies.rbegin(); it != permanentBodies.rend(); ++it) {
            Memory* pb = *it;
            assert(pb != nullptr
                && "proveKernel: null block in permanentBodies");
            if (pb->dischargedForever || pb->numberOfParts > 1) continue;
            const uint8_t claim = pb->stewardClaim.load(std::memory_order_acquire);
            assert(claim != static_cast<uint8_t>(Memory::StewardClaim::WorkerOwned)
                && "proveKernel: parked permanentBodies block is WorkerOwned in compressor mode");
            if (claim == static_cast<uint8_t>(Memory::StewardClaim::Dumped)) continue;
            skippedBlocks.push_back(pb);
        }
    }

#if RT_MEASUREMENT
    // [RT phase measurement - file-bound, see .rt/burst_phases.log]
    // Per-LB wall-time ledgers for this iteration, indexed like `active`:
    // phase-1 sweep, phase-2 executor compute, phase-2 finalize, phase-3 sweep,
    // plus a copy of the split-invariant submatch work for the report.
    std::vector<int64_t> trapPh1Ns(active.size(), 0);
    std::vector<int64_t> trapPh2Ns(active.size(), 0);
    std::vector<int64_t> trapFinNs(active.size(), 0);
    std::vector<int64_t> trapPh3Ns(active.size(), 0);
    std::vector<int64_t> trapWork(active.size(), 0);
#endif

    // Once-per-batch LB-size telemetry (this batch's first kernel barrier,
    // single-threaded): the active-LB count and the resident LBs' blocksHeld
    // distribution — raw inputs for later tuning constants (Rule 16 / I-44,
    // never a prover input). Gathered only on the first barrier via the guard.
    if (deloadStats().lbHistogramPending()) {
        std::vector<int64_t> blocksHeld;
        blocksHeld.reserve(active.size());
        for (Memory* b : active)
            if (b->lbMemory.manager.resident())
                blocksHeld.push_back(b->lbMemory.manager.blocksHeld());
        deloadStats().reportLbHistogram(static_cast<int>(active.size()),
                                        blocksHeld);
    }

    // Active-LB eviction is now CONTINUOUS — the steward drains the working
    // set in every phase window (the working-set pager,
    // D-161), not via a barrier-armed plan. No
    // kernel-entry arming step.

    // Fresh per-iteration staging page set for deferred cross-LB admission seeds
    // (I-28): emplace a Filling set BEFORE phase-1 (single-threaded), sealed +
    // freed + reset by the post-join drain below. Non-movable SealedPageSet in a
    // std::optional stays at a stable address so its SealedString views hold.
    deferredAncestorPages.emplace();
    deferredAncestorPages->bind(&staticMemory());

    // Fresh per-iteration staging page set for proven single-chapter theorems (Part B of
    // the row-338 statification): dischargeToBeProved / dischargeContradiction
    // seal each theorem's bytes here so they cross the parallel -> join boundary
    // verbatim (the LB deloads after its burst); drained by
    // drainUpdateGlobalSingleChapter below. Non-movable in a std::optional -> stable
    // address for its SealedString views.
    updateGlobalSingleChapterPages.emplace();
    updateGlobalSingleChapterPages->bind(&staticMemory());

    if (!parameters.compressor_mode) {
        const Memory* const excludedAnchorLb =
            (parameters.shared_anchor_facts && parameters.incubator_mode)
                ? blockMailProcessor.incubatorAnchorLb()
                : nullptr;
        stagedMailOut.open(workers, excludedAnchorLb);
    }

    if (gl::sharedFactStore().active() && gl::sharedFactStore().count() > 0) {
        theoremStore.forEachStoreBlock([](const Memory& sb) {
            gl::sharedFactStore().prepareStoreRuleIndex(sb);
        });
    }

    // Barriered phase model replaced by single-claim fused sweep (Phase 1 ->
    // Phase 2 execute+finalize -> Phase 3 per LB). All cross-LB mail still
    // waits for the barrier seam below (I-28).
#if PHASE13_DEEP_TIMING
    std::vector<int64_t> phase1DetailRows(
        static_cast<std::size_t>(workers) * kPhase13TimingSlotCount, 0);
    std::vector<int64_t> phase3DetailRows(
        static_cast<std::size_t>(workers) * kPhase13TimingSlotCount, 0);
    static constexpr const char* phase13TimingLabels[] = {
        "claim_load",
        "burst_setup",
        "routing_mail_pull",
        "external_origin_absorb",
        "external_statement_absorb",
        "internal_origin_absorb",
        "internal_statement_absorb",
        "internal_mail_clear",
        "apply_equivalence_classes",
        "enrich_products_of_recursion",
        "cleanup_expressions",
        "discharge_contradiction",
        "discharge_to_be_proved",
        "discharge_contradiction_scopes",
        "fill_mail_out",
        "changed_classes_clear",
        "routing_mail_cleanup",
        "sanitize_to_be_proved",
        "drain_disproved_goals",
        "drain_dead_or_branches",
        "freeze_resolved_or_branches",
        "drain_pending_or_releases",
        "wipe_subtrees",
        "sweep_ancestor_known_rows",
        "quiescence_and_dumps",
        "release_claim"
    };
    static_assert(sizeof(phase13TimingLabels) / sizeof(phase13TimingLabels[0])
                      == kPhase13TimingSlotCount,
                  "Phase 1/3 timing labels must cover every slot");
    const auto printPhase13Detail =
        [workers](int phase, double barrierSeconds,
                  const std::vector<int64_t>& rows) {
            int64_t categorizedNs = 0;
            diagnosticsLog() << "[PHASE13-DETAIL] phase=" << phase
                      << " barrier_seconds=" << barrierSeconds;
            for (std::size_t slot = 0; slot < kPhase13TimingSlotCount; ++slot) {
                int64_t slotNs = 0;
                for (unsigned worker = 0; worker < workers; ++worker) {
                    slotNs += rows[static_cast<std::size_t>(worker)
                                       * kPhase13TimingSlotCount
                                   + slot];
                }
                categorizedNs += slotNs;
                diagnosticsLog() << ' ' << phase13TimingLabels[slot] << "_worker_seconds="
                          << static_cast<double>(slotNs) / 1e9;
            }
            diagnosticsLog() << " categorized_worker_seconds="
                      << static_cast<double>(categorizedNs) / 1e9
                      << std::endl;
        };
#endif

    double phase1IterationSeconds = 0.0;
    double phase2IterationSeconds = 0.0;
    double phase3IterationSeconds = 0.0;
    auto phase1Started = std::chrono::steady_clock::now();
    auto phase2Started = phase1Started;
    auto phase3Started = phase1Started;
    executeFusedBurst(active, workers, phase1IterationSeconds, phase2IterationSeconds,
        phase3IterationSeconds, phase2Started
#if RT_MEASUREMENT
        , trapPh1Ns, trapPh2Ns, trapFinNs, trapPh3Ns, trapWork
#endif
        , &skippedBlocks
    );
    phase3Started = phase2Started
        + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(phase2IterationSeconds));
    diagnosticsLog() << "[PHASE13-TIMING] phase1_seconds="
              << phase1IterationSeconds
              << " phase3_seconds=" << phase3IterationSeconds
              << " active_logical_blocks=" << active.size() << std::endl;
#if RT_MEASUREMENT
    // Register this iteration's phase wall-clock with the RT aggregate so
    // its header can state attributed worker-seconds against the single
    // timeline (effective parallelism per phase).
    gl::rt_tracker::addRtPhaseWallSeconds(1, phase1IterationSeconds);
    gl::rt_tracker::addRtPhaseWallSeconds(3, phase3IterationSeconds);
#endif
#if PHASE13_DEEP_TIMING
    printPhase13Detail(1, phase1IterationSeconds, phase1DetailRows);
    printPhase13Detail(3, phase3IterationSeconds, phase3DetailRows);
#endif


#if RT_MEASUREMENT
    // [RT phase measurement - file-bound, see .rt/burst_phases.log]
    // Per-iteration per-LB wall-time report: per-phase totals, then the top LBs
    // by summed wall time with their FULL parentMemory chain (Rule 12 - the
    // [SPLIT] lines print only the ambiguous leaf exprKey). Observation only.
    //
    // Written to `.rt/burst_phases.log`, never stdout: this is measurement the
    // acceleration campaigns read, and the main run log stays free of it. The
    // per-batch / per-section split lives beside it in `.rt/_aggregate_<tag>.log`.
    // Each block's line carries its statement count after the burst
    // (`statements=`, read without reloading a deloaded block) beside its
    // phase times: the first suspect of a slow block is its expression count.
    if (!active.empty()) {
        auto trapSec = [](int64_t ns) {
            return static_cast<double>(ns) / 1e9; };
        std::filesystem::create_directories(".rt");
        std::ofstream phaseLog(".rt/burst_phases.log", std::ios::app);
        int64_t s1 = 0, s2 = 0, sf = 0, s3 = 0;
        for (std::size_t li = 0; li < active.size(); ++li) {
            s1 += trapPh1Ns[li]; s2 += trapPh2Ns[li];
            sf += trapFinNs[li]; s3 += trapPh3Ns[li];
        }
        phaseLog << "[BURST-PH] ph1=" << trapSec(s1) << "s ph2=" << trapSec(s2)
                  << "s fin=" << trapSec(sf) << "s ph3=" << trapSec(s3) << "s\n";
        std::vector<std::size_t> trapOrder(active.size());
        for (std::size_t li = 0; li < trapOrder.size(); ++li) trapOrder[li] = li;
        std::sort(trapOrder.begin(), trapOrder.end(),
            [&](std::size_t a, std::size_t b) {
                const int64_t ta = trapPh1Ns[a] + trapPh2Ns[a]
                                 + trapFinNs[a] + trapPh3Ns[a];
                const int64_t tb = trapPh1Ns[b] + trapPh2Ns[b]
                                 + trapFinNs[b] + trapPh3Ns[b];
                return ta > tb; });
        const std::size_t trapTopK = trapOrder.size();
        for (std::size_t k = 0; k < trapTopK; ++k) {
            const std::size_t li = trapOrder[k];
            const int64_t tot = trapPh1Ns[li] + trapPh2Ns[li]
                              + trapFinNs[li] + trapPh3Ns[li];
            std::string chain;
            for (const Memory* p = active[li]; p != nullptr;
                 p = p->parentMemory) {
                if (!chain.empty()) chain += " <- ";
                const std::string key = p->exprKey();
                chain += key.empty() ? std::string("(root)") : key;
            }
            phaseLog << "[RT-LB] tot=" << trapSec(tot)
                      << "s ph1=" << trapSec(trapPh1Ns[li])
                      << "s ph2=" << trapSec(trapPh2Ns[li])
                      << "s fin=" << trapSec(trapFinNs[li])
                      << "s ph3=" << trapSec(trapPh3Ns[li])
                      << "s work=" << trapWork[li]
                      << " statements=" << active[li]->lastEncodedStatementCount
                      << " chain=" << chain << "\n";
        }
    }
#endif

    const gl::BarrierTiming barrierTiming =
        proofBarrier.finish(bodies, allActive, active, workers, seamScratchSlot, &skippedBlocks, proofBurstNumber);
    lastKernelTiming.setup =
        std::chrono::duration<double>(phase1Started - kernelStarted).count();
    lastKernelTiming.phase1 = phase1IterationSeconds;
    lastKernelTiming.phase2 =
        std::chrono::duration<double>(phase3Started - phase2Started).count();
    lastKernelTiming.phase3 = phase3IterationSeconds;
    lastKernelTiming.barrier = barrierTiming;
    lastKernelTiming.total = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - kernelStarted).count();
    diagnosticsLog() << gl::formatKernelSeamsLine(lastKernelTiming, active.size())
                     << std::endl;
}


























// Turn optimizations OFF for just this section
//#pragma optimize("", off)

/// @brief Execute complete proof iterations and optionally yield for compression.
/// @details The readiness predicate runs at the post-barrier iteration seam.
/// Steward teardown completes before the caller can compress or resume. Auxiliary
/// compressor runs retain their uninterrupted execution contract.
/// @param numberIterations Number of iterations available in this call.
/// @param bodies Participating logical blocks.
/// @param compressionReady Optional normal-batch compression readiness predicate.
/// @param startingIteration Diagnostic index restored when continuing a proof stage.
/// @param totalStageIterations Total iterations in the enclosing proof stage, or `-1`
///        when this call is self-contained (`startingIteration + numberIterations`).
/// @return Completed iteration count and the compression request verdict.
/// @invariant The batch proof-burst counter counts only actual normal iterations.
Prover::ProofProgress Prover::prove(int numberIterations,
    const std::vector<Memory*>& bodies, const std::function<bool()>& compressionReady,
    int startingIteration, int totalStageIterations) {
    assert(numberIterations >= 0 && startingIteration >= 0
        && numberIterations <= INT_MAX - startingIteration
        && "prove requires a valid iteration range");
    const int effectiveTotal = (totalStageIterations >= 0)
        ? totalStageIterations
        : (startingIteration + numberIterations);
    assert(effectiveTotal >= startingIteration + numberIterations
        && "prove: totalStageIterations must cover this call's iteration range");
    assert((!compressionReady || !parameters.compressor_mode)
        && "compression readiness belongs only to the normal batch");

    // Steward scope (D-159): the background memory
    // custodian lives exactly as long as this iteration loop. Started
    // parked; every kernel barrier quiesces it before reading state;
    // the guard quiesces + stops + destroys it before prove() returns,
    // so destroyGrid and every post-prove reader see a steward-free world.
    assert(!steward && "nested prove() steward scopes");
    // Plans never cross prove scopes: a plan computed at a previous
    // scope's final barrier was never armed and is dropped here (the
    // kernel re-plans from live state at its next pressured barrier).
    stewardEvictionPlan.clear();
    lastBurstWorkByBlock.clear();
    steward = std::make_unique<MemorySteward>(parameters.allow_ssd_deload);
    // The worker count sizes the I/O executor pool (steward::ioThreadCountFor
    // — 4 executors at 32 workers).
    steward->start(logicalCores);
    // FORENSIC EXHAUSTION TRAP: at a main-pool wall, grantLocked prints the
    // pool counters and this census (the grid + steward view) to stderr
    // BEFORE the exhaustion assert aborts — resolving policy-missed-victims
    // versus pinned-working-set at the point of death. The census runs under
    // the pool mutex; printExhaustionCensus is manager-mutex-free by
    // construction (its contract). Cleared first in the scope guard so no
    // post-prove grant ever runs a reporter over a stale grid reference.
    staticMemory().setExhaustionReporter(
        [&bodies, s = steward.get()](int64_t inUse, int64_t total) {
            printExhaustionCensus(bodies, s, inUse, total);
        });
    // GRANT BACKPRESSURE (D-422): a grant from any pool that would leave
    // fewer free bytes of the shared RAM budget than the emergency floor first
    // evicts one idle logic block behind the open window's cursor, so growth
    // inside claimed blocks (and of the never-deloaded pools) cannot outrun
    // the SSD evictions. Cleared with the reporter below, while the steward
    // still lives. In compressor mode, chain parked permanentBodies eviction so
    // the parked main grid can yield RAM before any compressor node is evicted
    // in-window, and restore the steward-free parked valve on teardown.
    assert((!parameters.compressor_mode
            || parkedGridValveInstalled == parameters.allow_ssd_deload)
        && "prove: parked grid valve state must match allow_ssd_deload in compressor mode");
    const bool restoreParkedValve =
        parameters.compressor_mode && parkedGridValveInstalled;
    if (steward->allowsSsdDeload()) {
        if (parameters.compressor_mode) {
            ramBudget().setPressureValve(
                [this, s = steward.get()] {
                    return relieveParkedGridPressure(lbdeload::kDeloadDirectory)
                        || s->relieveGrantPressure(lbdeload::kDeloadDirectory);
                },
                steward->emergencyFloorBlocks() * staticMemory().blockBytes(),
                [this, s = steward.get()] {
                    return relieveParkedGridPressure(lbdeload::kDeloadDirectory)
                        || s->relieveGrantPressure(lbdeload::kDeloadDirectory, true);
                });
        } else {
            ramBudget().setPressureValve(
                [s = steward.get()] {
                    return s->relieveGrantPressure(lbdeload::kDeloadDirectory);
                },
                steward->emergencyFloorBlocks() * staticMemory().blockBytes(),
                [s = steward.get()] {
                    return s->relieveGrantPressure(lbdeload::kDeloadDirectory, true);
                });
        }
    }
    struct StewardScope {
        std::unique_ptr<MemorySteward>& s;
        Prover* owner;
        bool restoreParkedValve;
        ~StewardScope() {
            // TEARDOWN LOAD-SHEDDING: after the last iteration, the final
            // barrier's head-prefetch loads (and any straggler window tasks)
            // are pure waste — there is no next iteration to warm, no window
            // is open (the planner cannot evict to make room), and the
            // executor load path has no valve. Discard everything queued but
            // unstarted (defined load-shedding, the ring-drop doctrine);
            // in-flight tasks finish and the quiesce below waits for them.
            // The unbudgeted, undiscarded form of these loads was the 4 GiB
            // teardown wall (D-196).
            s->discardQueuedIoTasks();
            // The final barrier may have re-armed the grant trigger; the
            // chapter export's post-prove reloads acquire blocks and would
            // fire a trigger pointing at this stopped steward (the
            // wake-without-work assert). No armed trigger may outlive its
            // steward — post-prove block traffic is not a steward signal
            // (D-158).
            staticMemory().disarmGrantTrigger();
            s->quiesce();
            s->stop();
            // The exhaustion reporter clears LAST — after every teardown
            // action that can still grant (the in-flight executor loads the
            // quiesce just waited out), so a teardown exhaustion prints a
            // full census. Lifetime: the reporter captures prove()'s
            // `bodies` reference (alive for the whole prove scope, including
            // this guard) and the steward pointer (alive until the reset
            // below) — both outlive every possible invocation.
            staticMemory().setExhaustionReporter(nullptr);
            ramBudget().setPressureValve(nullptr, 0);
            s.reset();
            if (restoreParkedValve) owner->installParkedGridPressureValve();
        }
    } stewardScope{ steward, this, restoreParkedValve };

    for (Memory* b : bodies) {
        if (b && b->isActive)
            b->lastEncodedStatementCount = b->intEncodedStatementsCount();
    }

    const int64_t initTotalBlocks = staticMemory().totalBlocks();
    const int64_t initUsedBlocks = initTotalBlocks - staticMemory().freeBlocks();
    memoryCompressionActive = steward::compressionMaintenanceActive(
        initUsedBlocks, initTotalBlocks, memoryCompressionActive);

    for (int completed = 0; completed < numberIterations; ++completed) {
        const int it = startingIteration + completed;
        // Count only the batch's proof bursts, including warm-up. Auxiliary
        // compressor bursts leave induction-test ages intact.
        if (!parameters.compressor_mode) ++proofBurstNumber;
        // Debug: count total expressions across all active bodies
        std::size_t totalExprs = 0;
        std::size_t activeBodies = 0;
        for (std::size_t bi = 0; bi < bodies.size(); ++bi) {
            if (bodies[bi] && bodies[bi]->isActive) {
                // Deload-tolerant count: most LBs are cold between
                // iterations and must not reload just to be counted.
                totalExprs += static_cast<std::size_t>(
                    bodies[bi]->lastEncodedStatementCount);
                ++activeBodies;
            }
        }
        std::cout << "Hash burst: " << it
                  << "  active_bodies=" << activeBodies
                  << "  total_exprs=" << totalExprs << std::endl;
        std::cout.flush();
        // Mirror the burst boundary into the diagnostics log so its telemetry
        // lines stay attributable to their hashburst.
        diagnosticsLog() << "--- hashburst " << it
                         << " active_bodies=" << activeBodies
                         << " total_exprs=" << totalExprs
                         << " ---" << std::endl;

        // Publish the burst index so every RTTracker constructed by the
        // upcoming proveKernel captures it in its `.rt/<chain>.log`
        // header. Written here on the main thread between bursts; read
        // by worker threads inside the phase helpers. No
        // concurrent write while workers run, so plain int is safe.
        ::gl::rt_tracker::g_currentHashburstIndex = it;

        auto burstStart = std::chrono::high_resolution_clock::now();
        proveKernel(bodies);
        auto burstEnd = std::chrono::high_resolution_clock::now();
        double burstSec = std::chrono::duration<double>(burstEnd - burstStart).count();
        // active_bodies (above) is the PRE-skip count; swept is the post-skip
        // sweep size and skipped the quiescent LBs excluded this iteration
        // (D-194). Telemetry only (Rule 16 / I-44).
        std::cout << "  dt=" << burstSec << "s"
                  << "  swept=" << lastSweptCount
                  << "  skipped=" << lastSkippedCount << std::endl;
        std::cout.flush();

        // End-of-iteration tree-wide deactivation ran inside ProofBarrier::finish
        // right before the discharge loop so every newly deactivated block
        // (including quiescent-skipped blocks) discharges in the same barrier.
        maybeAdvanceStratum(bodies, it, effectiveTotal - 1 - it);
        if (compressionReady && compressionReady())
            return ProofProgress{completed + 1, true};
    }
    return ProofProgress{numberIterations, false};
}

/// @brief Advance definition-depth stratified block activation when the
///        active frontier closes, goes quiescent, stalls without new
///        theorems, or reaches the remaining-burst reserve.
///
/// @details
/// Runs after `proveKernel` on normal (non-compressor, non-incubator,
/// non-warm-up) bursts while at least one higher stratum remains in
/// `stratumLevels`. Updates `burstsSinceStratumProgress` by comparing
/// `globalTheoremList.size()` against `stratumLastTheoremCount`, and
/// checks whether any active block still has an open main goal
/// (`ScopeLifecycle::mainGoalCount(*b) > 0 || b->primedForContradiction`).
/// Advances when the frontier has no open goal (`"closed"`), when
/// `lastSweptCount == 0` (`"quiescent"`), when
/// `burstsSinceStratumProgress >= kStratumQuietBursts` (`"quiet"`), or
/// when @p remainingBurstsAfterThis is nonnegative and at most
/// `kFinalStratumReserveBursts + (remainingStrata - 1) * kStratumQuietBursts`
/// (`"budget"`).
/// Skips over any stratum whose parked blocks were all already retired
/// while parked. Every woken block asserts `!dischargedForever &&
/// !isActive && stratumActivationBurst <= proofBurstNumber`, clears
/// `pendingStratumActivation`, sets `isActive = true` and `hasWork = true`,
/// and converts `stratumActivationBurst` from the recorded park burst into
/// `proofBurstNumber - stratumActivationBurst` (total bursts spent parked) so
/// `InductionUsefulness` measures its active burst age accurately. Logs `[STRATUM]` to `diagnosticsLog()` and
/// `std::cout`.
///
/// @param bodies                   Batch logical-block list.
/// @param completedBurst           Diagnostic index of the burst that just finished.
/// @param remainingBurstsAfterThis Bursts remaining in the current stage after
///                                 @p completedBurst, or `-1` when unbounded.
/// @return `true` iff at least one stratum boundary was crossed.
/// @invariant Runs single-threaded between bursts; never wakes a block
///            that does not carry `pendingStratumActivation` (zero blocks
///            and retired blocks stay inactive). Asserts
///            `remainingBurstsAfterThis >= -1`.
/// @see ProofGridBuilder::prepareBatch, InductionUsefulness::settle.
bool Prover::maybeAdvanceStratum(const std::vector<Memory*>& bodies, int completedBurst,
    int remainingBurstsAfterThis) {
    assert(remainingBurstsAfterThis >= -1
        && "maybeAdvanceStratum: remainingBurstsAfterThis must be -1 or nonnegative");
    if (parameters.compressor_mode || parameters.incubator_mode || warmUpPhase) return false;
    if (activeStratumIndex + 1 >= stratumLevels.size()) return false;

    const std::size_t currentTheoremCount = globalTheoremList.size();
    if (currentTheoremCount > stratumLastTheoremCount) {
        stratumLastTheoremCount = currentTheoremCount;
        burstsSinceStratumProgress = 0;
    } else {
        ++burstsSinceStratumProgress;
    }

    bool frontierHasOpenGoal = false;
    for (const Memory* b : bodies) {
        if (!b || !b->isActive) continue;
        if (ScopeLifecycle::mainGoalCount(*b) > 0 || b->primedForContradiction) {
            frontierHasOpenGoal = true;
            break;
        }
    }

    const std::size_t remainingStrata = stratumLevels.size() - 1 - activeStratumIndex;
    const int64_t budgetThreshold = static_cast<int64_t>(kFinalStratumReserveBursts)
        + static_cast<int64_t>(remainingStrata - 1) * static_cast<int64_t>(kStratumQuietBursts);
    const char* reason = nullptr;
    if (!frontierHasOpenGoal) {
        reason = "closed";
    } else if (lastSweptCount == 0) {
        reason = "quiescent";
    } else if (burstsSinceStratumProgress >= kStratumQuietBursts) {
        reason = "quiet";
    } else if (remainingBurstsAfterThis >= 0
               && static_cast<int64_t>(remainingBurstsAfterThis) <= budgetThreshold) {
        reason = "budget";
    } else {
        return false;
    }

    bool advanced = false;
    std::size_t totalActivated = 0;
    std::size_t remaining = 0;
    while (activeStratumIndex + 1 < stratumLevels.size()) {
        ++activeStratumIndex;
        const uint16_t nextStratum = stratumLevels[activeStratumIndex];
        std::size_t activatedThisStratum = 0;
        remaining = 0;
        for (Memory* b : bodies) {
            if (!b || !b->pendingStratumActivation) continue;
            if (b->activationStratum <= nextStratum) {
                assert(!b->dischargedForever && !b->isActive
                    && "maybeAdvanceStratum: parked block must be live and inactive");
                assert(b->stratumActivationBurst <= proofBurstNumber
                    && "maybeAdvanceStratum: park burst cannot follow wake burst");
                b->pendingStratumActivation = false;
                b->isActive = true;
                b->hasWork = true;
                b->stratumActivationBurst = proofBurstNumber - b->stratumActivationBurst;
                ++activatedThisStratum;
            } else {
                ++remaining;
            }
        }
        advanced = true;
        totalActivated += activatedThisStratum;
        if (activatedThisStratum > 0 || remaining == 0) break;
    }
    stratumLastTheoremCount = currentTheoremCount;
    burstsSinceStratumProgress = 0;

    std::ostringstream line;
    line << "[STRATUM] burst=" << completedBurst
         << " reason=" << reason
         << " stratum=" << stratumLevels[activeStratumIndex]
         << " activated=" << totalActivated
         << " remaining=" << remaining;
    diagnosticsLog() << line.str() << std::endl;
    std::cout << line.str() << std::endl;
    return advanced;
}













/// @brief Load the batch's mirror pairs into `mirrorPartnerMap` for the
///        counterexample filter's mirror-refutation pass (D-229).
///
/// @details
/// Reads `mirror_pairs.txt` from the counterexample filter's folder,
/// `filteredConjecturesDirectory`: the batch's theorems folder below the
/// output root, where its conjecturer writes the file. A shortcut's output
/// root is the run's shortcut folder, where the capture and the replayed
/// batch's preparation put the file. `loadMirrorPairs` asserts that the file
/// exists. The map is replaced with both directions of every pair and the
/// number of partner keys is printed. `runCeFilterOnly` calls it once, before
/// its fact-file passes, only when the filter runs (`!skip_ce_filter`) and
/// `parameters.mirror_refutation` is on; the map is read-only afterwards.
///
/// @return No value; a missing file asserts in `loadMirrorPairs`.
/// @see runCeFilterOnly, loadMirrorPairs, applyMirrorRefutations
void Prover::loadMirrorPartners() {
    mirrorPartnerMap = loadMirrorPairs(filteredConjecturesDirectory / "mirror_pairs.txt");
    std::cout << "CE filter: " << mirrorPartnerMap.size()
              << " mirror-partner keys loaded." << std::endl;
}

/// @brief Name the batch's protected conjectures (D-770).
///
/// @details Replaces the protected set; `runCeFilterOnly` checks that every
/// protected row is one of the batch's conjectures, and `analyzeExpressions`
/// records the registered spelling of every protected row that reaches the
/// grid. See the declaration for what the protection covers.
/// @param rows The protected rows, spelled as the batch's conjectures.
/// @return No value.
/// @see runCeFilterOnly, runIntermittentConjectureFilter,
///      runIntermittentEquivalenceMerge.
void Prover::setProtectedConjectures(const std::vector<std::string>& rows) {
    protectedConjectures_ = std::unordered_set<std::string>(rows.begin(), rows.end());
    protectedRegistered_.clear();
}

/// @brief Name the batch's lemmas added only as bridges
///        (D-770).
///
/// @details Replaces the set; `analyzeExpressions` checks that each row is
/// protected and hands the spellings of its proof to the publisher. See the
/// declaration.
/// @param rows The lemmas added only as bridges, spelled as the batch's
///        conjectures.
/// @return No value.
/// @see analyzeExpressions, TheoremPublisher::bridgeOnlyConjectures.
void Prover::setBridgeOnlyConjectures(const std::vector<std::string>& rows) {
    bridgeOnlyConjectures_ = std::unordered_set<std::string>(rows.begin(), rows.end());
}

/// @brief The bridge-only lemmas the session proved, each once, sorted.
///
/// @details The proved-not-broadcast rows whose text is a bridge-only
/// spelling (`TheoremPublisher::bridgeOnlyConjectures`) and the bridge-only
/// lemmas an induction proved (`TheoremPublisher::bridgeOnlyInductionProofs`),
/// read under the theorem-list lock (D-770). `fullRun`
/// writes them to `compressed_out_theorems.txt` after the vacuity
/// certificate; see the declaration for the file's readers.
/// @return The proved bridge-only lemmas.
/// @see publishedProvedRows, run_modes::fullRun.
std::vector<std::string> Prover::provedBridgeOnlyRows() {
    std::vector<std::string> rows;
    {
        std::lock_guard<std::mutex> lock(theoremListMutex);
        for (const auto& row : globalTheoremList)
            if (std::get<1>(row) == "proved not broadcast"
                && theoremPublisher.bridgeOnlyConjectures.count(std::get<0>(row)) != 0)
                rows.push_back(std::get<0>(row));
    }
    rows.insert(rows.end(), theoremPublisher.bridgeOnlyInductionProofs.begin(),
        theoremPublisher.bridgeOnlyInductionProofs.end());
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

/// @brief Hand the prover the equivalence merge of a batch's main run
///        (D-770).
///
/// @details `analyzeExpressions` then asks @p rules after every burst
/// (`equivalenceMergeDue`) and, when a merge rule is new, stops the prove
/// loop after that burst for `runIntermittentEquivalenceMerge` with @p step.
/// @param rules The rule check; not empty.
/// @param step The merge step; not empty.
/// @return No value.
/// @invariant Both are callable (asserted).
/// @see runIntermittentEquivalenceMerge, publishedProvedRows.
void Prover::setEquivalenceMerge(EquivalenceRuleCheck rules, EquivalenceMergeStep step) {
    assert(rules && step && "setEquivalenceMerge: a callable rule check and merge step");
    equivalenceRuleCheck_ = std::move(rules);
    equivalenceMergeStep_ = std::move(step);
}

/// @brief The rows a merge counts as proved.
///
/// @details Every row of the published list except the `proved not
/// broadcast` tier (I-198), read under the theorem-list lock, and the
/// bridge-only lemmas the session proved without broadcast
/// (`provedBridgeOnlyRows`): they are proved for the merge alone. Sorted and
/// unique; the spelling of the round's theorems file
/// (`run_modes::writeRoundTheorems`), so the merge keys the session's proofs
/// as it keys the round's (D-770).
/// @return The proved rows.
/// @see runIntermittentEquivalenceMerge, analyzeExpressions.
std::vector<std::string> Prover::publishedProvedRows() {
    std::vector<std::string> proved = provedBridgeOnlyRows();
    {
        std::lock_guard<std::mutex> lock(theoremListMutex);
        for (const auto& row : globalTheoremList)
            if (std::get<1>(row) != "proved not broadcast") proved.push_back(std::get<0>(row));
    }
    std::sort(proved.begin(), proved.end());
    proved.erase(std::unique(proved.begin(), proved.end()), proved.end());
    return proved;
}

/// @brief Record the spellings the grid and the publisher give the batch's
///        protected, supplied and bridge-only survivors
///        (D-770).
///
/// @details See the declaration. Runs before the grid build, so the direct
/// proofs the grid build publishes (`TheoremPublisher::publishDirectProof`)
/// already see the bridge-only spellings. The registered spelling is the one
/// `ProofGridBuilder::prepareBatch` registers: `canonicalConjecture` of the
/// compiled row, for a head-switched mirror as for its source.
///
/// @param survivors The survivors of the conjecture filter, compiled.
/// @param protectedRows Per survivor, whether it is protected.
/// @param suppliedRows Per survivor, whether it is supplied.
/// @param bridgeOnlyRows Per survivor, whether it was added only as a bridge.
/// @return No value.
/// @invariant One flag per survivor in each vector; a bridge-only survivor is
///            protected (both asserted).
/// @see analyzeExpressions, ProofGridBuilder::canonicalConjecture,
///      OrTheoremBuilder::headSwitchOne.
void Prover::recordSurvivorSpellings(const std::vector<std::string>& survivors,
    const std::vector<bool>& protectedRows, const std::vector<bool>& suppliedRows,
    const std::vector<bool>& bridgeOnlyRows) {
    assert(protectedRows.size() == survivors.size() && suppliedRows.size() == survivors.size()
        && bridgeOnlyRows.size() == survivors.size()
        && "recordSurvivorSpellings: one flag per survivor");
    protectedRegistered_.clear();
    suppliedRegistered_.clear();
    theoremPublisher.bridgeOnlyConjectures.clear();
    theoremPublisher.bridgeOnlyInductionProofs.clear();
    const auto addPublicationSpellings = [&](const std::string& compiled) {
        const std::string registered = proofGridBuilder.canonicalConjecture(compiled);
        std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
        const std::string head = ce::disintegrateImplication(registered, chain, definitions.configurations());
        std::vector<std::string> ky;
        for (const auto& link : chain) ky.push_back(std::get<0>(link));
        theoremPublisher.bridgeOnlyConjectures.insert(compiled);
        theoremPublisher.bridgeOnlyConjectures.insert(registered);
        theoremPublisher.bridgeOnlyConjectures.insert(
            gl::ImplicationBuilder::reconstructImplicationFullBind(ky, head));
    };
    for (std::size_t i = 0; i < survivors.size(); ++i) {
        assert((!bridgeOnlyRows[i] || protectedRows[i])
            && "recordSurvivorSpellings: a lemma added only as a bridge is protected");
        if (protectedRows[i]) protectedRegistered_.insert(proofGridBuilder.canonicalConjecture(survivors[i]));
        if (suppliedRows[i]) suppliedRegistered_.insert(proofGridBuilder.canonicalConjecture(survivors[i]));
        if (!bridgeOnlyRows[i]) continue;
        addPublicationSpellings(survivors[i]);
        const std::string mirror = orTheoremBuilder.headSwitchOne(survivors[i]);
        if (!mirror.empty()) addPublicationSpellings(mirror);
    }
}

/// @brief Whether the session's proofs completed a merge rule since the last
///        check (D-770).
///
/// @details See the declaration. The rule check runs on every call; its wall
/// time and count go to the batch's report line.
/// @param knownRules The rules known so far, ascending; replaced by the rules
///        found.
/// @return Whether a rule outside @p knownRules was found.
/// @invariant The rule check is set (asserted).
/// @see setEquivalenceMerge, publishedProvedRows.
bool Prover::equivalenceMergeDue(std::vector<std::size_t>& knownRules) {
    assert(equivalenceRuleCheck_ && "equivalenceMergeDue: the rule check is set");
    const auto started = std::chrono::steady_clock::now();
    std::vector<std::size_t> rules = equivalenceRuleCheck_(publishedProvedRows());
    const bool grew = !std::includes(knownRules.begin(), knownRules.end(), rules.begin(), rules.end());
    knownRules = std::move(rules);
    ++equivalenceRuleChecks;
    equivalenceRuleCheckSeconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    return grew;
}

/// @brief The rows that are not protected, in order.
/// @details See the declaration.
/// @param rows The rows to sift.
/// @return The rows of @p rows outside `protectedConjectures_`.
/// @see rejoinProtectedRows, runCeFilterOnly.
std::vector<std::string> Prover::unprotectedRows(const std::vector<std::string>& rows) const {
    std::vector<std::string> judged;
    for (const std::string& row : rows)
        if (protectedConjectures_.count(row) == 0) judged.push_back(row);
    return judged;
}

/// @brief Put the protected rows back beside the rows a filter kept.
/// @details See the declaration.
/// @param before The rows before the filter ran on their unprotected part.
/// @param kept The unprotected rows the filter kept.
/// @return The rows of @p before that are protected or kept, in the order of
///         @p before.
/// @see unprotectedRows, runCeFilterOnly.
std::vector<std::string> Prover::rejoinProtectedRows(const std::vector<std::string>& before,
    const std::vector<std::string>& kept) const {
    const std::unordered_set<std::string> keptRows(kept.begin(), kept.end());
    std::vector<std::string> rows;
    for (const std::string& row : before)
        if (protectedConjectures_.count(row) != 0 || keptRows.count(row) != 0) rows.push_back(row);
    return rows;
}

/// @brief The protected rows a counterexample refuted.
/// @details See the declaration.
/// @param theorems The batch's conjectures.
/// @param survivors The rows the counterexample filter kept.
/// @return The protected rows of @p theorems missing from @p survivors, in
///         the order of @p theorems.
/// @see runCeFilterOnly.
std::vector<std::string> Prover::refutedProtectedRows(const std::vector<std::string>& theorems,
    const std::vector<std::string>& survivors) const {
    const std::unordered_set<std::string> kept(survivors.begin(), survivors.end());
    std::vector<std::string> refuted;
    for (const std::string& row : theorems)
        if (protectedConjectures_.count(row) != 0 && kept.count(row) == 0) refuted.push_back(row);
    return refuted;
}

/// @brief The conjecture filter's test that every premise is needed, leaving
///        the batch's filter state as it was.
///
/// @details See the declaration. The saved copies of the firing and
/// held-out records and of the contradiction table are compared whole after
/// the test (D-987).
/// @param factFiles The lines of every fact file, in pass order.
/// @param conjectures The survivors to judge, in list order.
/// @param spared The supplied and protected conjectures, never judged.
/// @param dropped Receives the dropped conjectures with their reasons.
/// @return The kept conjectures, in list order.
/// @invariant The filter state and the join's inactivity are unchanged on
///            return (asserted).
/// @see dropUnneededPremiseConjectures, runCeFilterOnly.
std::vector<std::string> Prover::runUnneededPremiseTest(
    const std::vector<std::vector<std::string>>& factFiles,
    const std::vector<std::string>& conjectures, const std::unordered_set<std::string>& spared,
    std::vector<RedundantConjecture>& dropped) {
    assert(!ceFactJoin.active && "runUnneededPremiseTest: no counterexample pass is open");
    const std::unordered_map<std::string, int64_t> firingsBefore = ceFiringsByConjecture;
    const std::unordered_set<std::string> heldOutBefore = ceHeldOutConjectures;
    const std::vector<ContradictionItem> tableBefore = contradictionTable;
    const int passesBefore = cePassCount;
    std::vector<std::string> kept = dropUnneededPremiseConjectures(ceFactJoin, factFiles, conjectures,
        spared, definitions.configurations(), dropped, requiredPremises);
    const auto sameRow = [](const ContradictionItem& a, const ContradictionItem& b) {
        return a.expr == b.expr && a.successful == b.successful && a.firings == b.firings;
    };
    assert(ceFiringsByConjecture == firingsBefore && ceHeldOutConjectures == heldOutBefore
        && std::equal(contradictionTable.begin(), contradictionTable.end(), tableBefore.begin(),
               tableBefore.end(), sameRow)
        && cePassCount == passesBefore && !ceFactJoin.active
        && "runUnneededPremiseTest: the reduced conjectures leave no trace in the batch's filter state");
    return kept;
}

/// @brief Run the counterexample filter, the never-fired rule and the
///        conjecture filter on a batch's conjectures and save the survivors.
///
/// @details The conjecture filter runs when `redundancy_filter_hash_bursts`
/// is positive, after the never-fired rule and before the survivors are
/// saved (D-757): first its test that every premise is needed
/// (`runUnneededPremiseTest`, D-987), then its check
/// blocks (`filterRedundantConjectures`), then its fewer-premise test on
/// their survivors (`dropSubsumedConjectures`, D-766, with the constant
/// instances of D-988). Neither the first nor the
/// last test drops a row of @p suppliedConjectures; an anchor bridge takes
/// no part in them. The supplied rows are checked against @p theorems before
/// any of the three runs. A protected conjecture (`setProtectedConjectures`,
/// a bridge or a lemma row of the equivalence round, D-770) leaves
/// only by a counterexample or by the forced test of the check blocks
/// (D-765): the never-fired rule never sees it, the test that every premise
/// is needed does not judge it, the check blocks' other verdicts keep it,
/// and the fewer-premise test keeps it like a supplied row. A protected row
/// that leaves is logged as `[CONJ-BRIDGE]
/// batch=<tag> refuted <row>` or `[CONJ-BRIDGE] batch=<tag> forced <a> <c>
/// <row>`.
/// @param theorems The batch's conjectures (raw MPL).
/// @param provedTheorems The earlier batches' proved theorems.
/// @param externalTheorems The batch's external theorems.
/// @param suppliedConjectures The batch's supplied conjectures (the rows of
///        its `external_conjectures_file`), spelled as @p theorems spells
///        them.
/// @return The surviving conjectures.
/// @invariant Every protected conjecture is one of @p theorems (asserted).
///            With the conjecture filter on, the batch is no incubator, has
///            a proved or external theorem, and every supplied conjecture is
///            one of @p theorems (asserted).
/// @see filterRedundantConjectures, dropSubsumedConjectures.
std::vector<std::string> Prover::runCeFilterOnly(
    const std::vector<std::string>& theorems,
    const std::vector<std::string>& provedTheorems,
    const std::vector<std::string>& externalTheorems,
    const std::vector<std::string>& suppliedConjectures) {

    auto t0 = std::chrono::high_resolution_clock::now();
    std::cout << "Counter example based filtering started." << std::endl;
    // The filters run with the public names frozen, as in `analyzeExpressions`
    // (which froze them already); the `--ce-only` path arrives unfrozen.
    compilationReuse.freezePublicNames();

    std::vector<std::string> filteredConjectures = theorems;
    {
        const std::unordered_set<std::string> batchConjectures(theorems.begin(), theorems.end());
        for (const std::string& row : protectedConjectures_)
            assert(batchConjectures.count(row) != 0
                && "runCeFilterOnly: every protected conjecture is one of the batch's conjectures");
    }
    ceFactFiles_.clear();
    if (!parameters.skip_ce_filter) {
        ceFiringsByConjecture.clear();
        ceHeldOutConjectures.clear();
        if (parameters.mirror_refutation) {
            loadMirrorPartners();
        }
        std::vector<std::vector<std::string>> simpleFactsLists = counterexampleFilter.readSimpleFacts();
        ceFactFiles_ = simpleFactsLists;
        std::cout << "CE filter: " << filteredConjectures.size() << " conjectures, "
                  << simpleFactsLists.size() << " fact files." << std::endl;
        for (const auto& simpleFacts : simpleFactsLists)
        {
            filteredConjectures = filterConjecturesWithCE(filteredConjectures, simpleFacts);
            std::cout << "CE filter: " << filteredConjectures.size() << " survived." << std::endl;
        }
        // A protected conjecture a counterexample refutes is false: it goes,
        // logged.
        for (const std::string& row : refutedProtectedRows(theorems, filteredConjectures))
            diagnosticsLog() << "[CONJ-BRIDGE] batch=" << anchorID_ << " refuted " << row << '\n';
        // The never-fired filter (D-714): a survivor
        // over the batch's covered definition sets whose rule fired no
        // conclusion has no fact instance of its premises. A conjecture the
        // fact join held out (one it does not read) is not judged
        // (D-855). The dropped rows go to the run diagnostics
        // log. The protected conjectures sit out the rule and rejoin the
        // survivors in list order (D-770).
        if (parameters.neverFiredDefinitionSetCount > 0) {
            std::vector<std::string> dropped;
            filteredConjectures = rejoinProtectedRows(filteredConjectures,
                dropNeverFiredSurvivors(unprotectedRows(filteredConjectures), ceFiringsByConjecture,
                    ceHeldOutConjectures, parameters, definitions.configurations(), dropped));
            for (const std::string& row : dropped)
                diagnosticsLog() << "[CE-NEVER-FIRED] batch=" << anchorID_ << ' ' << row << '\n';
            std::cout << "CE filter: never-fired survivors dropped " << dropped.size()
                      << ", kept " << filteredConjectures.size() << "." << std::endl;
        }
        // Within each canonical operator-existence special-shape group, drop
        // surviving non-spared rows whose domain tuple is covered by another
        // surviving row across all fact files (breaking equal-extension ties by
        // smaller total domain arity, then canonical predicate text).
        {
            std::unordered_set<std::string> domainSpared(
                suppliedConjectures.begin(), suppliedConjectures.end());
            domainSpared.insert(protectedConjectures_.begin(), protectedConjectures_.end());
            std::vector<RedundantConjecture> domainSubsumed;
            filteredConjectures = dropSubsumedDomainSpecialShapes(
                filteredConjectures, simpleFactsLists, ceHeldOutConjectures, domainSpared,
                definitions.configurations(), domainSubsumed);
            for (const RedundantConjecture& row : domainSubsumed)
                diagnosticsLog() << "[CE-DOMAIN-SUBSUMED] batch=" << anchorID_
                                 << " reason=" << row.reason << ' ' << row.conjecture << '\n';
            if (!domainSubsumed.empty()) {
                std::cout << "CE filter: domain-subsumed special shapes dropped "
                          << domainSubsumed.size() << ", kept "
                          << filteredConjectures.size() << "." << std::endl;
            }
        }
        // The conjecture filter (D-757). First the test
        // that every premise is needed drops every conjecture with a premise
        // whose removal leaves a conjecture the facts confirm
        // (D-987). Then check blocks
        // with the earlier batches' theorems and the batch's anchor bridges as
        // rules drop every conjecture with a premise its other premises
        // derive, every conjecture whose premises force a variable to an
        // anchor value unless its head is that equality
        // (D-765) and every conjecture whose premises
        // make two variables equal. The fewer-premise test then drops every
        // survivor another survivor with fewer premises and the same
        // conclusion, or of which it is a constant instance, subsumes (D-766,
        // D-988).
        if (parameters.redundancy_filter_hash_bursts > 0) {
            assert(!parameters.incubator_mode
                && !(provedTheorems.empty() && externalTheorems.empty())
                && "the conjecture filter runs in a main batch with earlier theorems");
            // The supplied conjectures (the batch's supplied file: the
            // commutative laws, FTA2's supplied lemmas), which neither the
            // test that every premise is needed nor the fewer-premise test
            // drops. Each must be spelled as the batch's conjecture list
            // spells it, or the protection would miss it: checked before
            // any of the filter's tests runs.
            const std::unordered_set<std::string> batchConjectures(theorems.begin(), theorems.end());
            std::unordered_set<std::string> supplied;
            for (const std::string& row : suppliedConjectures) {
                assert(batchConjectures.count(row) != 0
                    && "every supplied conjecture is one of the batch's conjectures");
                supplied.insert(row);
            }
            // The supplied and the protected rows: the test that every
            // premise is needed does not judge them, and the fewer-premise
            // test keeps them, though they may subsume others.
            std::unordered_set<std::string> spared = supplied;
            spared.insert(protectedConjectures_.begin(), protectedConjectures_.end());

            // The test that every premise is needed, on the fact files the
            // counterexample passes read; it leaves the batch's filter state
            // as it was (asserted in `runUnneededPremiseTest`).
            std::vector<RedundantConjecture> unneeded;
            filteredConjectures = runUnneededPremiseTest(simpleFactsLists, filteredConjectures, spared, unneeded);
            for (const RedundantConjecture& row : unneeded)
                diagnosticsLog() << "[CONJ-FILTER] batch=" << anchorID_ << " reason=" << row.reason
                                 << ' ' << row.conjecture << '\n';

            const auto& configurations = definitions.configurations();
            std::vector<std::string> rules;
            std::unordered_set<std::string> seenRules;
            const auto appendRule = [&](const std::string& input, bool compile) {
                std::string rule = input;
                if (compile) structuralCompiler.compileLoadedTheorem(rule);
                if (seenRules.insert(rule).second) rules.push_back(std::move(rule));
            };
            {
                CompiledDefinitionRegistry::StaticImageSyncDeferGuard deferSync(definitions);
                for (const auto& theorem : provedTheorems) appendRule(theorem, true);
                for (const auto& theorem : externalTheorems) appendRule(theorem, true);
                for (const auto& theorem : theorems)
                    if (isAnchorBridge(theorem, configurations)) appendRule(theorem, false);
            }
            definitions.syncStaticImage();
            std::vector<RedundantConjecture> dropped;
            std::vector<std::vector<ForcedValue>> forced;
            // A protected conjecture leaves by the forced test alone: a
            // forced lemma is an instance of an anchor value and, proved,
            // a rule that fires on every object equal to it (D-765).
            filteredConjectures = filterRedundantConjectures(*this, filteredConjectures, rules,
                parameters.redundancy_filter_hash_bursts, dropped, forced, protectedConjectures_);
            for (const RedundantConjecture& row : dropped) {
                diagnosticsLog() << "[CONJ-FILTER] batch=" << anchorID_ << " reason=" << row.reason
                                 << ' ' << row.conjecture << '\n';
                if (protectedConjectures_.count(row.conjecture) != 0)
                    diagnosticsLog() << "[CONJ-BRIDGE] batch=" << anchorID_ << ' ' << row.reason
                                     << ' ' << row.conjecture << '\n';
            }

            // The fewer-premise test and proved symmetric-predicate deduplication;
            // an anchor bridge takes no part in it (no premise after its anchor).
            // It keeps the supplied and the protected rows, which may subsume
            // others. When counterexample fact files exist, anchor-slot typing
            // facts let typed general rows subsume their untyped anchor-constant
            // instances.
            const std::vector<int16_t> commutativePositions(parameters.commutativeAnchorPositions,
                parameters.commutativeAnchorPositions + parameters.commutativeAnchorPositionCount);
            std::unordered_set<std::string> anchorTypingFacts;
            std::vector<SymmetricPredicateRule> symmetricRules;
            std::vector<UnaryImplicationRule> implicationRules;
            DomainTypingTable domainTyping;
            std::string batchAnchorName;
            if (!filteredConjectures.empty()) {
                std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> firstChain;
                (void)ce::disintegrateImplication(filteredConjectures.front(), firstChain, configurations);
                assert(!firstChain.empty() && "runCeFilterOnly: a conjecture starts with its anchor");
                const std::string& firstAnchor = std::get<0>(firstChain.front());
                batchAnchorName = ce::extractExpression(firstAnchor);
                if (!simpleFactsLists.empty())
                    anchorTypingFacts = anchorTypingFactsFromFactFiles(firstAnchor, simpleFactsLists);
                symmetricRules = extractSymmetricPredicateRules(rules, firstAnchor, configurations);
                implicationRules = extractDefinitionalImplicationRules(configurations, definitions.entries());
                for (UnaryImplicationRule& rule :
                     extractDefinitionalExistentialImplicationRules(
                         firstAnchor, configurations, definitions.entries())) {
                    implicationRules.push_back(std::move(rule));
                }
                for (UnaryImplicationRule& rule :
                     extractUnaryImplicationRules(rules, firstAnchor, configurations, simpleFactsLists)) {
                    implicationRules.push_back(std::move(rule));
                }
                domainTyping = extractDomainTypingRules(
                    firstAnchor, configurations, rules, anchorTypingFacts);
            }
            const AdmissionPolicy demandPolicy(definitions, parameters);
            const SubsumptionDemandContext demandContext{
                &demandPolicy, &definitions, &parameters, batchAnchorName
            };
            std::vector<RedundantConjecture> subsumed;
            filteredConjectures = dropSubsumedConjectures(filteredConjectures, spared, configurations,
                commutativePositions, subsumed, anchorTypingFacts, symmetricRules, implicationRules, {},
                batchAnchorName.empty() ? nullptr : &demandContext,
                batchAnchorName.empty() ? nullptr : &domainTyping);
            for (const RedundantConjecture& row : subsumed)
                diagnosticsLog() << "[CONJ-FILTER] batch=" << anchorID_ << " reason=" << row.reason
                                 << ' ' << row.conjecture << '\n';
        }
        counterexampleFilter.saveFilteredConjectures(filteredConjectures);
    }

    std::cout << "Counter example based filtering finished." << std::endl;
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> dt = t1 - t0;
    std::cout << "Runtime counter example based filtering: " << dt.count() << " seconds\n";

    return filteredConjectures;
}

/// @brief Retire open conjectures subsumed or symmetry-equivalent under
///        the current broadcast proved theorem pool, definitional
///        implications, and proved unary implications.
///
/// @details Builds a read-only rule-extraction pool from @p rules plus
/// `provedBridgeOnlyRows()` solely for `extractSymmetricPredicateRules`,
/// `extractUnaryImplicationRules` (using `ceFactFiles_` when loaded), and
/// `extractDomainTypingRules` (with `extractDefinitionalImplicationRules`
/// read from `definitions`). Populates `candidates`, `symSpared`, and
/// `provedSubsumers` strictly from broadcast @p rules — never from
/// `provedBridgeOnlyRows()`, so a bridge-only row can never directly retire a
/// broadcastable open conjecture (I-198, I-391) — places
/// `suppliedRegistered_` rows into `symSpared`, constructs a
/// `SubsumptionDemandContext` preserving D-716 input-slot admission demands
/// on implication-based subsumption and cross-bucket weakening, runs
/// `dropSubsumedConjectures`, guards every retirement through
/// `keepNegatedSiblingsOpen` against @p openAll, retires accepted rows with
/// `TheoremPublisher::retireUselessConjecture`, and logs each retirement to
/// `diagnosticsLog()` with @p logPrefix.
/// @param rules Current broadcast proved/external theorem pool plus anchor bridges.
/// @param openAll Every open conjecture at the seam, protected included.
/// @param open Unprotected open conjectures eligible for retirement.
/// @param logPrefix Seam label appended to `[CONJ-FILTER] batch=<tag>`.
/// @return Number of open conjectures retired.
/// @invariant Returns `0` immediately when @p open is empty; every
///            retired row lies in @p open (asserted via
///            `keepNegatedSiblingsOpen`); no row in `provedBridgeOnlyRows()`
///            enters `candidates`, `symSpared`, or `provedSubsumers`.
/// @see runIntermittentConjectureFilter, dropSubsumedConjectures,
///      extractDomainTypingRules, SubsumptionDemandContext,
///      keepNegatedSiblingsOpen.
std::size_t Prover::retireSubsumedOpenConjectures(
    const std::vector<std::string>& rules,
    const std::vector<std::string>& openAll,
    const std::vector<std::string>& open,
    const std::string& logPrefix) {
    if (open.empty()) return 0;
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> firstChain;
    (void)ce::disintegrateImplication(open.front(), firstChain, definitions.configurations());
    assert(!firstChain.empty() && std::get<0>(firstChain.front()).rfind("(Anchor", 0) == 0
        && "retireSubsumedOpenConjectures: an open conjecture starts with its anchor");
    const std::string& firstAnchor = std::get<0>(firstChain.front());
    const std::vector<int16_t> commutativePositions(parameters.commutativeAnchorPositions,
        parameters.commutativeAnchorPositions + parameters.commutativeAnchorPositionCount);
    std::vector<std::string> broadcastRules;
    std::unordered_set<std::string> seenBroadcast;
    broadcastRules.reserve(rules.size());
    for (const std::string& rule : rules)
        if (seenBroadcast.insert(rule).second) broadcastRules.push_back(rule);

    // Bridge-only rows are read solely to extract symmetry, implication, and
    // domain-typing rules; they never enter candidates/symSpared/provedSubsumers
    // (I-198, I-391).
    std::vector<std::string> ruleExtractPool = broadcastRules;
    std::unordered_set<std::string> seenExtract = seenBroadcast;
    for (const std::string& bridgeRule : provedBridgeOnlyRows())
        if (seenExtract.insert(bridgeRule).second) ruleExtractPool.push_back(bridgeRule);

    const std::vector<SymmetricPredicateRule> symmetricRules =
        extractSymmetricPredicateRules(ruleExtractPool, firstAnchor, definitions.configurations());
    std::vector<UnaryImplicationRule> implicationRules =
        extractDefinitionalImplicationRules(definitions.configurations(), definitions.entries());
    for (UnaryImplicationRule& rule : extractDefinitionalExistentialImplicationRules(
             firstAnchor, definitions.configurations(), definitions.entries())) {
        implicationRules.push_back(std::move(rule));
    }
    for (UnaryImplicationRule& rule : extractUnaryImplicationRules(
             ruleExtractPool, firstAnchor, definitions.configurations(), ceFactFiles_)) {
        implicationRules.push_back(std::move(rule));
    }
    const DomainTypingTable domainTyping =
        extractDomainTypingRules(firstAnchor, definitions.configurations(), ruleExtractPool);

    std::vector<std::string> candidates;
    std::unordered_set<std::string> seenCandidates;
    std::unordered_set<std::string> symSpared;
    std::unordered_set<std::string> provedSubsumers;
    candidates.reserve(broadcastRules.size() + open.size());
    for (const std::string& rule : broadcastRules) {
        if (seenCandidates.insert(rule).second) candidates.push_back(rule);
        symSpared.insert(rule);
        provedSubsumers.insert(rule);
    }
    for (const std::string& conjecture : open) {
        if (seenCandidates.insert(conjecture).second) candidates.push_back(conjecture);
        if (suppliedRegistered_.count(conjecture) != 0) symSpared.insert(conjecture);
    }
    const AdmissionPolicy demandPolicy(definitions, parameters);
    const SubsumptionDemandContext demandContext{
        &demandPolicy, &definitions, &parameters, ce::extractExpression(firstAnchor)
    };
    std::vector<RedundantConjecture> symDropped;
    (void)dropSubsumedConjectures(candidates, symSpared, definitions.configurations(),
        commutativePositions, symDropped, {}, symmetricRules, implicationRules, provedSubsumers,
        &demandContext, &domainTyping);
    std::size_t retired = 0;
    for (const RedundantConjecture& row : keepNegatedSiblingsOpen(
             openAll, symDropped, definitions.configurations())) {
        theoremPublisher.retireUselessConjecture(row.conjecture);
        diagnosticsLog() << "[CONJ-FILTER] batch=" << anchorID_ << ' ' << logPrefix
                         << " reason=" << row.reason << ' ' << row.conjecture << '\n';
        ++retired;
    }
    return retired;
}

/// @brief Pass 2 of the conjecture filter at one compression seam: retire
///        every open conjecture the batch's lemmas so far show to be useless.
///
/// @details See the declaration for the full contract
/// (D-758).
/// @param pool The theorems the compressor received at this seam,
///        structural operators precompiled; not empty.
/// @param registered The batch's conjectures as the grid registered them,
///        each once, in registration order.
/// @param anchorBridges The batch's anchor bridges (raw MPL).
/// @param seam The seam's number in the batch, from 1.
/// @return The number of retired conjectures.
/// @invariant Single-threaded between `prove` calls of a main batch with the
///            filter on; no owed sweep on entry or exit (asserted).
/// @see TheoremPublisher::conjectureOpen,
///      TheoremPublisher::retireUselessConjecture, filterRedundantConjectures.
std::size_t Prover::runIntermittentConjectureFilter(const std::vector<std::string>& pool,
    const std::vector<std::string>& registered,
    const std::vector<std::string>& anchorBridges, uint32_t seam) {
    assert(steward == nullptr && !parameters.compressor_mode && !parameters.incubator_mode
        && parameters.redundancy_filter_hash_bursts > 0 && seam > 0 && !pool.empty()
        && !deactivationSweepOwed
        && "runIntermittentConjectureFilter: a main batch's compression seam with the filter on");
    const auto started = std::chrono::steady_clock::now();

    // The open conjectures; the protected ones (D-770) are
    // not judged, but stay open beside the others.
    std::vector<std::string> openAll;
    std::vector<std::string> open;
    for (const std::string& conjecture : registered) {
        if (!theoremPublisher.conjectureOpen(conjecture)) continue;
        assert(theoremPublisher.retiredConjectures.count(conjecture) == 0
            && "runIntermittentConjectureFilter: a retired conjecture is never open");
        openAll.push_back(conjecture);
        if (protectedRegistered_.count(conjecture) == 0) open.push_back(conjecture);
    }

    // The rules: the whole pool the compressor received (earlier lemmas, the
    // batch's proved rows, externals) and the batch's anchor bridges.
    std::vector<std::string> rules;
    std::unordered_set<std::string> seenRules;
    for (const std::string& theorem : pool)
        if (seenRules.insert(theorem).second) rules.push_back(theorem);
    for (const std::string& bridge : anchorBridges)
        if (seenRules.insert(bridge).second) rules.push_back(bridge);

    std::vector<RedundantConjecture> dropped;
    std::vector<std::vector<ForcedValue>> forced;
    (void)filterRedundantConjectures(*this, open, rules,
        parameters.redundancy_filter_hash_bursts, dropped, forced);
    assert(forced.size() == open.size()
        && "runIntermittentConjectureFilter: one forced list per open conjecture");

    // A verdict belongs to the premise set; a forced set keeps the heads that
    // equate a variable with an anchor value and the negations of those kept
    // heads that stay open (D-758, D-765); a conjecture whose negated-head
    // sibling stays open, a protected one included, stays open too (D-279).
    std::size_t retired = 0;
    std::unordered_set<std::string> retiredNow;
    for (const RedundantConjecture& row : keepNegatedSiblingsOpen(openAll,
             premiseSetRetirements(open, dropped, forced, definitions.configurations()),
             definitions.configurations())) {
        theoremPublisher.retireUselessConjecture(row.conjecture);
        retiredNow.insert(row.conjecture);
        diagnosticsLog() << "[CONJ-FILTER] batch=" << anchorID_ << " pass=2 seam=" << seam
                         << " reason=" << row.reason << ' ' << row.conjecture << '\n';
        ++retired;
    }

    // Retire open conjectures equivalent (under newly proved symmetric predicate
    // rules or subsumption) to an earlier kept open survivor, supplied row, or
    // already-proved theorem in @p rules (D-1130).
    std::vector<std::string> remainingOpenAll;
    std::vector<std::string> remainingOpen;
    remainingOpenAll.reserve(openAll.size());
    remainingOpen.reserve(open.size());
    for (const std::string& conjecture : openAll)
        if (retiredNow.count(conjecture) == 0) remainingOpenAll.push_back(conjecture);
    for (const std::string& conjecture : open)
        if (retiredNow.count(conjecture) == 0) remainingOpen.push_back(conjecture);

    retired += retireSubsumedOpenConjectures(
        rules, remainingOpenAll, remainingOpen, "pass=2 seam=" + std::to_string(seam));
    // The retirement walks owe the tree-wide prune; settle it before the next
    // burst, as the theorem drains and the in-run or seam do (D-451).
    if (deactivationSweepOwed) {
        deactivationSweepOwed = false;
        scopeLifecycle.deactivateRecursively();
    }

    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    intermittentConjectureFilterSeconds += seconds;
    intermittentConjecturesRetired += retired;
    std::cout << "[CONJ-FILTER] pass=2 seam=" << seam << " open=" << openAll.size()
              << " judged=" << open.size()
              << " dropped=" << dropped.size() << " retired=" << retired
              << " seconds=" << seconds << std::endl;
    return retired;
}

/// @brief The equivalence merge after a proof event: retire the open
///        conjectures a merge rule the session completed makes twins of a
///        kept row (D-770).
///
/// @details See the declaration for the full contract. The merge step sees
/// the open conjectures other than the protected and the supplied ones and
/// the session's proved rows (`publishedProvedRows`). Each row it names must
/// be one it was given. The rows whose retirement would settle an open
/// negated-head sibling as disproved stay (`keepNegatedSiblingsOpen`); the
/// others retire.
/// @param registered The batch's conjectures as the grid registered them,
///        each once, in registration order.
/// @param point The merge's place in the batch for the logs; not empty.
/// @return The number of retired conjectures.
/// @invariant Single-threaded between `prove` calls of a main batch with a
///            merge step; no owed sweep on entry or exit; every row the step
///            names is an open conjecture neither protected nor supplied,
///            named once (asserted).
/// @see setEquivalenceMerge, keepNegatedSiblingsOpen,
///      TheoremPublisher::retireUselessConjecture.
std::size_t Prover::runIntermittentEquivalenceMerge(const std::vector<std::string>& registered,
                                                    const std::string& point) {
    assert(steward == nullptr && !parameters.compressor_mode && !parameters.incubator_mode
        && equivalenceMergeStep_ && !point.empty() && !deactivationSweepOwed
        && "runIntermittentEquivalenceMerge: a main batch between prove calls with a merge step");
    const auto started = std::chrono::steady_clock::now();

    std::vector<std::string> openAll;
    std::vector<std::string> open;
    for (const std::string& conjecture : registered) {
        if (!theoremPublisher.conjectureOpen(conjecture)) continue;
        assert(theoremPublisher.retiredConjectures.count(conjecture) == 0
            && "runIntermittentEquivalenceMerge: a retired conjecture is never open");
        openAll.push_back(conjecture);
        // A supplied row is never merged, as before the run (D-763).
        if (protectedRegistered_.count(conjecture) == 0 && suppliedRegistered_.count(conjecture) == 0)
            open.push_back(conjecture);
    }
    const std::vector<std::string> proved = publishedProvedRows();

    const std::unordered_set<std::string> candidates(open.begin(), open.end());
    std::vector<RedundantConjecture> wanted;
    for (const auto& [row, reason, cited] : equivalenceMergeStep_(open, proved)) {
        assert(candidates.count(row) != 0
            && "runIntermittentEquivalenceMerge: the merge retires open conjectures neither protected nor supplied only");
        wanted.push_back(RedundantConjecture{ row,
            reason + (reason == "twin" ? " kept=" : " class=") + cited });
    }

    std::size_t retired = 0;
    for (const RedundantConjecture& row :
         keepNegatedSiblingsOpen(openAll, wanted, definitions.configurations())) {
        theoremPublisher.retireUselessConjecture(row.conjecture);
        diagnosticsLog() << "[CONJ-MERGE] batch=" << anchorID_ << ' ' << point
                         << " reason=" << row.reason << ' ' << row.conjecture << '\n';
        ++retired;
    }
    // The retirement walks owe the tree-wide prune; settle it before the next
    // burst, as pass 2 does (D-451).
    if (deactivationSweepOwed) {
        deactivationSweepOwed = false;
        scopeLifecycle.deactivateRecursively();
    }

    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    ++intermittentEquivalenceMerges;
    intermittentEquivalenceMergeSeconds += seconds;
    intermittentEquivalenceRetired += retired;
    std::cout << "[CONJ-MERGE] " << point << " open=" << open.size()
              << " proved=" << proved.size() << " wanted=" << wanted.size()
              << " retired=" << retired << " seconds=" << seconds << std::endl;
    return retired;
}



// Turn optimizations OFF for just this section
//#pragma optimize("", off)
/// @brief Run the compile stage a batch runs on its definitions before
///        its first hash burst.
///
/// @details
/// The definition half of the supplied-conjecture check
/// (`run_modes::checkConjecturesRun`, before it reports ready). A
/// batch freezes the public names when its proof starts
/// (`analyzeExpressions`) and closes the reduced ors of every or of
/// its registry before its first burst (`proveKernel` calls
/// `OrRuleCompiler::preMintReducedOrs`, which also compiles the
/// subset exclusions). The prover's constructor has compiled the
/// batch's definitions; this runs the same two steps on them, so a
/// definition the batch would stop on (an or without its K-rule
/// compacts) stops the check at the same assertion, before any
/// conjecture is named.
///
/// @return None.
/// @invariant Every or of the registry has its K-rule compacts
///            (asserted by `OrRuleCompiler::preMintReducedOrs`).
/// @see checkSuppliedConjectures, proveKernel,
///      OrRuleCompiler::preMintReducedOrs.
void Prover::checkDefinitionCompile() {
    compilationReuse.freezePublicNames();
    orRuleCompiler.preMintReducedOrs();
    definitions.syncStaticImage();
}

/// @brief Compile supplied conjectures exactly as the batch compiles them,
///        naming each conjecture once it has compiled.
///
/// @details
/// The supplied-conjecture check of the MPL editor's Compile and of
/// the start of every run (`run_modes::checkConjecturesRun`, reached
/// through `gl_quick.exe --check-conjectures`). Like
/// `analyzeExpressions`, it freezes the public names and compiles
/// each conjecture through `StructuralCompiler::compileConjecture`;
/// it then runs the batch's later compile stages on it: the spelling
/// the grid registers (`ProofGridBuilder::canonicalConjecture`), the
/// head-switched mirror the grid adds to the pool
/// (`OrTheoremBuilder::headSwitchOne`) with its spelling, and the
/// reduced-or closure of the registry the first burst runs
/// (`OrRuleCompiler::preMintReducedOrs`). After each conjecture it
/// writes `[check-conjectures] compiled <k>` (k counted from 1) and
/// flushes, so a reader learns which conjecture stopped the compiler:
/// a conjecture a batch would stop on stops the process at the same
/// assertion, before its line.
///
/// @param conjectures The conjectures, numbered as a batch reads them,
///        in order.
/// @param out Receives one line per compiled conjecture.
/// @return None.
/// @invariant At least one conjecture (asserted).
/// @see analyzeExpressions, StructuralCompiler::compileConjecture,
///      ProofGridBuilder::prepareBatch, checkDefinitionCompile.
void Prover::checkSuppliedConjectures(const std::vector<std::string>& conjectures, std::ostream& out) {
    assert(!conjectures.empty() && "checkSuppliedConjectures: at least one conjecture");
    compilationReuse.freezePublicNames();
    for (std::size_t k = 0; k < conjectures.size(); ++k) {
        std::string conjecture = conjectures[k];
        structuralCompiler.compileConjecture(conjecture);
        proofGridBuilder.canonicalConjecture(conjecture);
        const std::string mirror = orTheoremBuilder.headSwitchOne(conjecture);
        if (!mirror.empty()) proofGridBuilder.canonicalConjecture(mirror);
        orRuleCompiler.preMintReducedOrs();
        definitions.syncStaticImage();
        out << "[check-conjectures] compiled " << (k + 1) << "\n";
        out.flush();
    }
}

/// @brief Name anonymous definition bodies through the batch's own
///        compiler: the compact of a definition the registry holds, or a new
///        numbered entity with its complete rule lists.
///
/// @details
/// The naming step of the reverse compiler (`run_modes::reverseNamesRun`,
/// reached through `gl_quick.exe --reverse-names`). A body is an anonymous MPL
/// definition body whose free variables are its parameters: the truth table of
/// a recovered gate (a negated conjunction, compiled as an or), the gate
/// structure of a recovered module (a chain of existences, one witness each),
/// a conjunction or an implication. Like `checkSuppliedConjectures` it freezes
/// the public names; then it compiles each body through
/// `StructuralCompiler::compileExpression`. A body canonically equal to a
/// definition of the registry returns that definition's compact, its arguments
/// mapped onto the body's variables, the first public name before any numbered
/// one (`CompilationReuse::excludeRepetitions`, I-226, I-323); any other body
/// mints a numbered entity (`or<N>`, `and<N>`, `existence<N>`,
/// `implication<N>`) with the rules its mint compiles. The reduced-or closure,
/// the subset exclusions and the supporting families a batch adds before its
/// first burst follow at once (`OrRuleCompiler::preMintReducedOrs`, I-185), so
/// every entity of the registry is complete after each body. A later body may
/// apply a name an earlier body returned.
///
/// After each body it writes the line `<k>\t<status>\t<compact>` (k counted
/// from 1) and flushes. The status is `existing` when the compact's operator
/// was in the registry before the first body was compiled, `new` otherwise. A
/// body the compiler cannot compile stops the process at the compiler's
/// assertion, before its line, so a reader learns which body stopped it.
///
/// @param bodies The anonymous bodies, in order.
/// @param out Receives one line per compiled body.
/// @return None.
/// @invariant At least one body (asserted). Each body compiles to one positive
///            compact naming a registered entity, and applies only operators
///            the registry holds: compiling it registers no new atomic
///            operator (asserted).
/// @see checkSuppliedConjectures, checkDefinitionCompile,
///      StructuralCompiler::compileExpression,
///      CompilationReuse::excludeRepetitions,
///      OrRuleCompiler::preMintReducedOrs.
void Prover::reverseNames(const std::vector<std::string>& bodies, std::ostream& out) {
    assert(!bodies.empty() && "reverseNames: at least one body");
    compilationReuse.freezePublicNames();
    // The compiler registers an operator it does not know as a new atomic
    // operator, so the atomic count stays fixed exactly when every body
    // applies registered operators only.
    const auto atomicOperatorCount = [this] {
        std::size_t count = 0;
        for (const auto& entry : definitions.entries())
            if (entry.second.category == "atomic") ++count;
        return count;
    };
    std::set<std::string> namesBefore;
    for (const auto& entry : definitions.entries()) namesBefore.insert(entry.first);
    const std::size_t atomicOperators = atomicOperatorCount();
    for (std::size_t k = 0; k < bodies.size(); ++k) {
        const std::string compact = structuralCompiler.compileExpression(bodies[k]);
        assert(!compact.empty() && compact.front() == '(' && ce::expressionIsSimple(compact)
            && "reverseNames: a body compiles to one positive compact");
        assert(atomicOperatorCount() == atomicOperators
            && "reverseNames: a body applies an operator the registry does not hold");
        orRuleCompiler.preMintReducedOrs();
        definitions.syncStaticImage();
        const std::string name = extractExpressionUniversalSpan(StrSpan(compact)).toStdString();
        assert(definitions.compiledEntity(StrSpan(name)) != nullptr
            && "reverseNames: the compact names a registered entity");
        out << (k + 1) << '\t' << (namesBefore.count(name) != 0 ? "existing" : "new")
            << '\t' << compact << '\n';
        out.flush();
    }
}

/// @brief Find and mark the single-valued relation slots of the batch's
///        configured definitions (D-891).
///
/// @details Runs the batch's uniqueness probes together for
/// `kUniquenessProbeBursts` bursts (the probe blocks read no theorem source),
/// and records every slot a probe found single-valued on its definition's
/// entity, then
/// writes one line to the run log: `Uniqueness probe: N relation slots, M
/// single-valued: <name>:<slot> ..., seconds T.`, slots counted from 1.
/// @return The number of slots marked.
/// @invariant Single-threaded seam before any burst of the batch;
///            compression mode is off on entry and on exit.
/// @see uniquenessProbes, runUniquenessProbes,
///      CompiledDefinitionRegistry::recordSingleValuedSlot.
int Prover::markSingleValuedSlots() {
    const auto started = std::chrono::steady_clock::now();
    const std::vector<UniquenessProbe> probes = uniquenessProbes(definitions);
    const std::vector<char> singleValued = runUniquenessProbes(*this, probes, kUniquenessProbeBursts);
    assert(singleValued.size() == probes.size()
        && "markSingleValuedSlots: one verdict per probe");
    std::string marked;
    int count = 0;
    for (std::size_t p = 0; p < probes.size(); ++p) {
        if (singleValued[p] == 0) continue;
        definitions.recordSingleValuedSlot(probes[p].definition, probes[p].slot);
        marked += ' ' + probes[p].definition + ':' + std::to_string(probes[p].slot + 1);
        ++count;
    }
    std::cout << "Uniqueness probe: " << probes.size() << " relation slots, " << count
              << " single-valued:" << marked << ", seconds "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
              << "." << std::endl;
    definitions.syncStaticImage();
    return count;
}

/// @brief Prove the standard batch, pausing only between complete bursts for
///        a compression seam, an equivalence merge or both.
/// @details Each pool snapshot matches the batch-end eligible input selection,
/// without changing live publication order or archived proof rows. Removed inputs
/// are retired in the shared source before the remaining proof iterations resume.
/// With an equivalence merge set (`setEquivalenceMerge`), the rule check runs
/// after every burst and a new merge rule pauses the loop for
/// `runIntermittentEquivalenceMerge` (D-770).
/// @param theorems Batch conjectures.
/// @param provedTheorems Earlier-batch proved inputs.
/// @param externalTheorems External input lemmas.
/// @param suppliedConjectures The batch's supplied conjectures, which the
///        conjecture filter's fewer-premise test never drops
///        (`runCeFilterOnly`).
/// @param compressionStep Driver-owned compressor operation, or empty when disabled.
/// @return Nothing.
void Prover::analyzeExpressions(const std::vector<std::string>& theorems,
    const std::vector<std::string>& provedTheorems,
    const std::vector<std::string>& externalTheorems,
    const std::vector<std::string>& suppliedConjectures,
    const CompressionStep& compressionStep) {
    assert(!compressionStep || theoremStoreMode() == 1);
    assert(provedTheorems.size() <= SIZE_MAX - externalTheorems.size());
    CompressionThreshold schedule(provedTheorems.size() + externalTheorems.size(),
        parameters.compression_min_threshold);
    CompressionThreshold filterSchedule(provedTheorems.size() + externalTheorems.size(),
        parameters.compression_min_threshold);
    size_t compressedOutSinceFilter = 0;
    uint32_t intermittentFilterCount = 0;
    compressionThresholdValue = schedule.value();
    intermittentCompressionSeconds = 0.0;
    intermittentCompressionCount = 0;
    intermittentConjectureFilterSeconds = 0.0;
    intermittentConjecturesRetired = 0;
    intermittentEquivalenceMerges = 0;
    intermittentEquivalenceMergeSeconds = 0.0;
    intermittentEquivalenceRetired = 0;
    // No commutative law is in force before the broadcast below: grid
    // seeding, the counterexample filter and the warm-up read the known
    // witness values without exchanged inputs (D-804).
    parameters.commutativeLawPositionCount = 0;

    compilationReuse.freezePublicNames();

    const auto startupSeconds = [](std::chrono::steady_clock::time_point from,
                                   std::chrono::steady_clock::time_point to) {
        return std::chrono::duration<double>(to - from).count();
    };
    const auto purgeStarted = std::chrono::steady_clock::now();
    // Statification: one gl_quick invocation = one batch — empty the
    // deload directory at batch START only (end-of-run files stay on
    // disk for post-run inspection). The accumulated manifest resets
    // with it.
    // Close any prior batch's extent file BEFORE the purge deletes it (an open
    // handle blocks the delete on Windows), then purge + reopen a fresh one.
    staticMemory().closeExtentFile();
    lbdeload::purgeDeloadDirectory(lbdeload::kDeloadDirectory);
    staticMemory().resetDeloadRegistry();
    if (parameters.allow_ssd_deload) {
        // Start at zero bytes and grow lazily in kExtentGrowChunkBytes steps on
        // the first slab allocation (`allocateExtentSlab`), avoiding eager
        // preallocation/truncation on batches that never evict to disk.
        staticMemory().openExtentFile(
            std::filesystem::path(lbdeload::kDeloadDirectory) / "extent.bin",
            0);
    }
    pendingDischarge.clear();
    stewardEvictionPlan.clear();
    // The single-valued relation slots, which the weak step block's value
    // witnesses read (D-891).
    const auto probeStarted = std::chrono::steady_clock::now();
    if (parameters.weak_induction) (void)markSingleValuedSlots();
    const auto ceFilterStarted = std::chrono::steady_clock::now();

    // 1. CE Filtering — extracted to `runCeFilterOnly` so the `--ce-only`
    // fast-iteration entry point can reuse the exact same code path. Returns
    // the surviving conjectures (== `theorems` when `skip_ce_filter` is true).
    std::vector<std::string> filteredConjectures =
        runCeFilterOnly(theorems, provedTheorems, externalTheorems, suppliedConjectures);
    const auto preparationStarted = std::chrono::steady_clock::now();

    // The protected, the supplied and the bridge-only survivors, by position,
    // before compilation respells them.
    for (const std::string& row : bridgeOnlyConjectures_)
        assert(protectedConjectures_.count(row) != 0
            && "analyzeExpressions: a lemma added only as a bridge is a protected conjecture");
    const std::unordered_set<std::string> supplied(suppliedConjectures.begin(), suppliedConjectures.end());
    std::vector<bool> protectedSurvivor(filteredConjectures.size(), false);
    std::vector<bool> suppliedSurvivor(filteredConjectures.size(), false);
    std::vector<bool> bridgeOnlySurvivor(filteredConjectures.size(), false);
    for (std::size_t i = 0; i < filteredConjectures.size(); ++i) {
        protectedSurvivor[i] = protectedConjectures_.count(filteredConjectures[i]) != 0;
        suppliedSurvivor[i] = supplied.count(filteredConjectures[i]) != 0;
        bridgeOnlySurvivor[i] = bridgeOnlyConjectures_.count(filteredConjectures[i]) != 0;
    }

    // The grid builder takes compiled conjectures only: every premise and
    // the head a simple atom. A supplied conjecture may take any form past
    // its anchor (an AND or OR head, an existence or conjunction premise).
    {
        CompiledDefinitionRegistry::StaticImageSyncDeferGuard deferSync(definitions);
        for (std::string& conjecture : filteredConjectures)
            structuralCompiler.compileConjecture(conjecture);
    }
    definitions.syncStaticImage();

    // Pass 2 and the equivalence merge name the protected and the supplied
    // rows in their registered spelling; a lemma added only as a bridge is
    // proved without broadcast, so every route that publishes its proof,
    // the grid build's direct proofs included, must know its spellings
    // before the grid build (D-770).
    recordSurvivorSpellings(filteredConjectures, protectedSurvivor, suppliedSurvivor, bridgeOnlySurvivor);

    // A conjecture that restates a theorem the batch loaded as proved opens no
    // goal block: it would be proved through that theorem alone
    // (D-809). The drop follows the spellings'
    // record, whose flags go by the survivors' positions.
    for (const auto& [conjecture, theorem] :
         proofGridBuilder.dropKnownTheorems(filteredConjectures, provedTheorems)) {
        std::cout << "[KNOWN-THEOREM] batch=" << anchorID_ << " conjecture " << conjecture
                  << " restates the proved theorem " << theorem << "; no goal block" << std::endl;
    }

    // =========================================================================
    // Helper: compile existence heads and register conjectures into grid
    // =========================================================================
    // Maps a compiled conjecture to its canonical spelling where the two differ.
    std::unordered_map<std::string, std::string> rawToCompiled;

    const int preIterations = std::min(parameters.maxIterationNumberProof, 2);
    const int availableProofBursts = std::max(0, parameters.maxIterationNumberProof - preIterations);
    stratumLevels.clear();
    activeStratumIndex = 0;
    burstsSinceStratumProgress = 0;
    stratumLastTheoremCount = 0;
    proofGridBuilder.prepareBatch(filteredConjectures, rawToCompiled,
        orTheoremBuilder, globalDependencies,
        blockMailProcessor, dormantLogicBlocksAtGridBuild, rollingMailHistoryEnabled,
        stratumLevels, availableProofBursts, /*enableStratification=*/!compressionStep,
        /*parkImmediately=*/preIterations == 0);
    const auto preparationDone = std::chrono::steady_clock::now();
    startupTimings.extentPurgeSeconds = startupSeconds(purgeStarted, probeStarted);
    startupTimings.uniquenessProbeSeconds = startupSeconds(probeStarted, ceFilterStarted);
    startupTimings.ceFilterSeconds = startupSeconds(ceFilterStarted, preparationStarted);
    startupTimings.batchPreparationSeconds = startupSeconds(preparationStarted, preparationDone);
    std::cout << "Runtime batch preparation: " << startupTimings.batchPreparationSeconds
              << " seconds" << std::endl;

    // Pass 2 of the conjecture filter judges, at each compression seam, the
    // conjectures as the grid registered them (the canonical spelling where
    // it differs, the head-switched mirrors included), each once, with the
    // batch's anchor bridges among the rules as pass 1 has them
    // (D-758).
    // The equivalence merge (D-770) reads the same
    // registered list; the protected and the supplied rows are named in
    // their registered spelling (`recordSurvivorSpellings`). The merge is
    // bound to proof events, not to compression.
    const bool intermittentConjectureFilter =
        compressionStep && parameters.redundancy_filter_hash_bursts > 0;
    const bool intermittentEquivalenceMerge = static_cast<bool>(equivalenceMergeStep_);
    assert(intermittentEquivalenceMerge == static_cast<bool>(equivalenceRuleCheck_)
        && "analyzeExpressions: the merge step comes with its rule check");
    std::vector<std::string> registeredConjectures;
    std::vector<std::string> anchorBridges;
    if (intermittentConjectureFilter || intermittentEquivalenceMerge) {
        std::unordered_set<std::string> seenRegistered;
        for (const std::string& conjecture : filteredConjectures) {
            const auto canonical = rawToCompiled.find(conjecture);
            const std::string& registered =
                canonical == rawToCompiled.end() ? conjecture : canonical->second;
            if (seenRegistered.insert(registered).second)
                registeredConjectures.push_back(registered);
        }
    }
    if (intermittentConjectureFilter) {
        for (const std::string& theorem : theorems)
            if (isAnchorBridge(theorem, definitions.configurations()))
                anchorBridges.push_back(theorem);
    }

    int64_t initialWitnessCounterSum = 0;
    const size_t initialBodyCount = permanentBodies.size();
    for (const Memory* memory : permanentBodies) initialWitnessCounterSum += memory->startInt;
    std::cout << "Prover started." << std::endl;
    auto t0 = std::chrono::high_resolution_clock::now();

    // =========================================================================
    // SINGLE PASS: prove → compress → head-switch (orPairsFromHeadSwitch only).
    //
    // The head-switched mirrors of every structurally-qualifying conjecture
    // were folded into the conjecture pool already (see the pre-emit pass at
    // the top of analyzeExpressions, just before compileAndRegister). So one
    // prove call is enough — there is nothing the legacy big-iteration second
    // pass would have reached that the first pass does not. The post-prove
    // head-switch block here exists solely to populate `orPairsFromHeadSwitch`
    // for run_modes.cpp's OR-theorem construction. See D-24.
    // =========================================================================

    std::vector<std::string> compressionPool;
    // Lazy single-pass compile caches: preserves exact warm-up registry order
    // while avoiding recompiling all loaded inputs on repeated compressionDue checks
    // and again at broadcast.
    std::vector<std::string> cachedCompiledProved;
    std::vector<std::string> cachedCompiledExternals;
    bool cachedCompiledProvedReady = false;
    bool cachedCompiledExternalsReady = false;
    const auto ensureCompiledProved = [&]() -> const std::vector<std::string>& {
        if (!cachedCompiledProvedReady) {
            cachedCompiledProved = provedTheorems;
            {
                CompiledDefinitionRegistry::StaticImageSyncDeferGuard deferSync(definitions);
                for (auto& pt : cachedCompiledProved)
                    structuralCompiler.compileLoadedTheorem(pt);
            }
            definitions.syncStaticImage();
            cachedCompiledProvedReady = true;
        }
        return cachedCompiledProved;
    };
    const auto ensureCompiledExternals = [&]() -> const std::vector<std::string>& {
        if (!cachedCompiledExternalsReady) {
            cachedCompiledExternals = externalTheorems;
            {
                CompiledDefinitionRegistry::StaticImageSyncDeferGuard deferSync(definitions);
                for (auto& et : cachedCompiledExternals)
                    structuralCompiler.compileLoadedTheorem(et);
            }
            definitions.syncStaticImage();
            cachedCompiledExternalsReady = true;
        }
        return cachedCompiledExternals;
    };
    bool compressionCacheValid = false;
    size_t cachedLastPoolSize = 0;
    size_t cachedLastGlobalSize = 0;
    size_t cachedLastThreshold = 0;
    uint64_t cachedLastNonAppendEpoch = 0;
    int32_t cachedLastRetiredCount = 0;
    const auto buildBroadcastPool = [&](std::vector<std::string>& outPool) {
        const auto vacuous = theoremPublisher.classifyVacuousPremisePairs(false);
        std::unordered_set<std::string> excludedVacuous;
        for (const auto& row : vacuous) excludedVacuous.insert(std::get<0>(row));
        auto published = globalTheoremList;
        std::sort(published.begin(), published.end());
        std::unordered_set<std::string> variants;
        for (const auto& row : published) if (std::get<1>(row) == "or elimination") {
            variants.insert(std::get<2>(row));
            variants.insert(std::get<3>(row));
        }
        outPool.clear();
        std::unordered_set<std::string> seen;
        const auto append = [&](const std::string& theorem) {
            if (!theoremStore.inputRetired(StrSpan(theorem)) && seen.insert(theorem).second)
                outPool.push_back(theorem);
        };
        for (const auto& theorem : ensureCompiledProved()) append(theorem);
        for (const auto& row : published) {
            const auto& theorem = std::get<0>(row);
            if (std::get<1>(row) == "proved not broadcast" || variants.count(theorem)
                || excludedVacuous.count(theorem)) continue;
            append(theorem);
        }
        for (const auto& theorem : ensureCompiledExternals()) append(theorem);
    };
    const auto compressionDue = [&] {
        // The upper bound avoids compiling inputs before compression can be due.
        const size_t received = provedTheorems.size() + externalTheorems.size();
        assert(globalTheoremList.size() <= SIZE_MAX - received);
        if (!schedule.ready(received + globalTheoremList.size())) return false;
        const size_t curGlobalSize = globalTheoremList.size();
        const size_t curThreshold = schedule.value();
        const uint64_t curNonAppendEpoch = theoremPublisher.nonAppendMutationEpoch();
        const int32_t curRetiredCount = theoremStore.retiredInputCount();
        if (compressionCacheValid
            && curNonAppendEpoch == cachedLastNonAppendEpoch
            && curRetiredCount == cachedLastRetiredCount
            && curThreshold == cachedLastThreshold
            && curGlobalSize >= cachedLastGlobalSize
            && cachedLastPoolSize + (curGlobalSize - cachedLastGlobalSize) < curThreshold) {
            return false;
        }
        buildBroadcastPool(compressionPool);
        const bool due = schedule.ready(compressionPool.size());
        if (due) {
            compressionCacheValid = false;
            return true;
        }
        cachedLastPoolSize = compressionPool.size();
        cachedLastGlobalSize = curGlobalSize;
        cachedLastThreshold = curThreshold;
        cachedLastNonAppendEpoch = curNonAppendEpoch;
        cachedLastRetiredCount = curRetiredCount;
        compressionCacheValid = true;
        return false;
    };
    // The proof event of the equivalence merge: a burst whose proofs make a
    // member a merge rule that was none (D-770). The rules
    // are asked after every burst (`equivalenceMergeDue`). Known from the
    // start are the rules the merge before the run applied: the rule check
    // over no session row (the round's and the earlier batches' lemmas). A
    // rule the grid build's direct proofs completed is new at the first
    // check.
    std::vector<std::size_t> knownMergeRules;
    if (intermittentEquivalenceMerge)
        knownMergeRules = equivalenceRuleCheck_(std::vector<std::string>());
    // The prove loop stops after a burst for a compression, for the
    // equivalence merge, or for both.
    bool compressionRequested = false;
    bool equivalenceMergeRequested = false;
    std::function<bool()> compressionReady;
    if (compressionStep || intermittentEquivalenceMerge) compressionReady = [&] {
        equivalenceMergeRequested = intermittentEquivalenceMerge && equivalenceMergeDue(knownMergeRules);
        compressionRequested = compressionStep && compressionDue();
        return compressionRequested || equivalenceMergeRequested;
    };
    const auto runLightweightSubsumptionSweep = [&](const std::vector<std::string>& pool,
                                                      const std::string& logPrefix,
                                                      const std::string& summaryLabel) {
        assert(!deactivationSweepOwed
            && "analyzeExpressions: no owed sweep before lightweight subsumption seam");
        const auto subStarted = std::chrono::steady_clock::now();
        std::vector<std::string> openAll;
        std::vector<std::string> open;
        for (const std::string& conjecture : registeredConjectures) {
            if (!theoremPublisher.conjectureOpen(conjecture)) continue;
            assert(theoremPublisher.retiredConjectures.count(conjecture) == 0
                && "analyzeExpressions: a retired conjecture is never open");
            openAll.push_back(conjecture);
            if (protectedRegistered_.count(conjecture) == 0) open.push_back(conjecture);
        }
        std::vector<std::string> sweepRules;
        std::unordered_set<std::string> seenSweepRules;
        sweepRules.reserve(pool.size() + anchorBridges.size());
        for (const std::string& theorem : pool)
            if (seenSweepRules.insert(theorem).second) sweepRules.push_back(theorem);
        for (const std::string& bridge : anchorBridges)
            if (seenSweepRules.insert(bridge).second) sweepRules.push_back(bridge);
        const std::size_t retired = retireSubsumedOpenConjectures(
            sweepRules, openAll, open, logPrefix);
        if (deactivationSweepOwed) {
            deactivationSweepOwed = false;
            scopeLifecycle.deactivateRecursively();
        }
        const double subSeconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - subStarted).count();
        intermittentConjectureFilterSeconds += subSeconds;
        intermittentConjecturesRetired += retired;
        std::cout << "[CONJ-FILTER] " << summaryLabel
                  << " open=" << openAll.size()
                  << " retired=" << retired
                  << " seconds=" << subSeconds << std::endl;
    };
    const auto proveStage = [&](int iterations) {
        int completed = 0;
        while (completed < iterations) {
            const ProofProgress progress = prove(iterations - completed, permanentBodies,
                compressionReady, completed, iterations);
            assert(progress.completedIterations > 0
                && progress.completedIterations <= iterations - completed);
            completed += progress.completedIterations;
            if (!progress.compressionRequested) continue;
            assert((compressionRequested || equivalenceMergeRequested) && steward == nullptr
                && !parameters.compressor_mode);
            if (equivalenceMergeRequested) {
                runIntermittentEquivalenceMerge(registeredConjectures,
                    "proof=" + std::to_string(intermittentEquivalenceMerges + 1));
                if (intermittentConjectureFilter && !compressionRequested) {
                    std::vector<std::string> mergePool;
                    buildBroadcastPool(mergePool);
                    runLightweightSubsumptionSweep(mergePool,
                        "pass=2 merge-subsumed proof="
                            + std::to_string(intermittentEquivalenceMerges),
                        "pass=2 merge-subsumed proof="
                            + std::to_string(intermittentEquivalenceMerges));
                }
            }
            if (!compressionRequested) continue;
            const auto started = std::chrono::steady_clock::now();
            const size_t threshold = schedule.value();
            const auto survivors = compressionStep(compressionPool);
            std::unordered_set<std::string> input(compressionPool.begin(), compressionPool.end());
            std::unordered_set<std::string> kept;
            for (const auto& theorem : survivors) {
                const bool unique = kept.insert(theorem).second;
                assert(input.count(theorem) != 0 && unique
                    && "compression survivors must be unique members of their input pool");
            }
            std::vector<std::string> removed;
            for (const auto& theorem : compressionPool)
                if (!kept.count(theorem)) removed.push_back(theorem);
            theoremStore.retireInputs(removed, hashRuleInstaller);
            for (Memory* block : permanentBodies) if (block->theoremStore == &theoremStore) {
                block->storeGoalScanChainMark = 0;
                block->storeContradictionChainMark = 0;
                ++block->theoremStoreRefills;
            }
            // Pass 2 of the conjecture filter stays on its own doubling schedule,
            // tracking theorems removed by earlier compressions since the last
            // filter seam so frequent theorem compression neither slows the prover
            // with extra Pass-2 sweeps nor delays Pass-2 seams.
            assert(compressionPool.size() <= SIZE_MAX - compressedOutSinceFilter);
            const size_t filterPoolSize = compressionPool.size() + compressedOutSinceFilter;
            const bool filterDue = intermittentConjectureFilter
                && filterSchedule.ready(filterPoolSize);
            const size_t filterThreshold = filterSchedule.value();
            if (filterDue) {
                ++intermittentFilterCount;
                runIntermittentConjectureFilter(compressionPool, registeredConjectures,
                    anchorBridges, intermittentFilterCount);
                filterSchedule.record(filterPoolSize, survivors.size());
                compressedOutSinceFilter = 0;
            } else {
                if (intermittentConjectureFilter) {
                    runLightweightSubsumptionSweep(compressionPool,
                        "pass=2 compress-seam",
                        "pass=2 subsumed-only burst=" + std::to_string(proofBurstNumber));
                }
                assert(removed.size() <= SIZE_MAX - compressedOutSinceFilter);
                compressedOutSinceFilter += removed.size();
            }
            schedule.recordAdditive(compressionPool.size(), survivors.size());
            compressionThresholdValue = schedule.value();
            intermittentCompressionSeconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            ++intermittentCompressionCount;
            std::cout << "[COMPRESS] burst=" << proofBurstNumber
                      << " pool=" << compressionPool.size() << " kept=" << survivors.size()
                      << " T=" << threshold << " next_T=" << schedule.value()
                      << " filter_due=" << (filterDue ? 1 : 0)
                      << " filter_T=" << filterThreshold
                      << " next_filter_T=" << filterSchedule.value() << std::endl;
        }
    };

    // ----- PROVE (warm-up + main) -----
    {
        if (preIterations > 0) {
            std::cout << "Phase 1: Running " << preIterations << " warm-up iterations..." << std::endl;
            // Quiescence: warm-up bursts never skip (D-194) —
            // they are productive priming and the belt keeps every active LB swept.
            this->warmUpPhase = true;
            proveStage(preIterations);
            this->warmUpPhase = false;
        }

        const int remainingIterations = availableProofBursts;

        // Compile the proved theorems for loading before broadcasting (I-1):
        // a theorem of an earlier batch may contain !(&...) (OR) or !(>[...])
        // (existence) that need compilation BEFORE disintegration, and an AND
        // conclusion compiles to the and<N> its proving batch installed.
        std::vector<std::string> incubatorFilteredProved;
        if (parameters.incubator_mode && !anchorInfo.name.empty()) {
            incubatorFilteredProved = BlockMailProcessor::filterReachableIncubatorProvedTheorems(
                provedTheorems, theorems, externalTheorems, anchorInfo.name);
            if (incubatorFilteredProved.size() < provedTheorems.size()) {
                std::cout << "[INIT] skipped " << (provedTheorems.size() - incubatorFilteredProved.size())
                          << " proved theorems with unreachable incubator anchors." << std::endl;
            }
            {
                CompiledDefinitionRegistry::StaticImageSyncDeferGuard deferSync(definitions);
                for (auto& pt : incubatorFilteredProved) {
                    structuralCompiler.compileLoadedTheorem(pt);
                }
            }
            definitions.syncStaticImage();
            const std::size_t beforeBroadcastFilter = incubatorFilteredProved.size();
            incubatorFilteredProved = BlockMailProcessor::filterBroadcastableIncubatorProvedTheorems(
                incubatorFilteredProved, this->definitions);
            if (incubatorFilteredProved.size() < beforeBroadcastFilter) {
                std::cout << "[INIT] skipped " << (beforeBroadcastFilter - incubatorFilteredProved.size())
                          << " proved theorems with incubator_broadcast=false." << std::endl;
            }
        }
        const std::vector<std::string>& compiledProved =
            (parameters.incubator_mode && !anchorInfo.name.empty())
                ? incubatorFilteredProved
                : ensureCompiledProved();

        if (!compiledProved.empty()) {
            std::cout << "Injecting " << compiledProved.size() << " proved theorems via broadcast..." << std::endl;
            // Theorems proved by earlier batches: stored in the root's log
            // (every LB outside incubator mode; only the anchor LB inside it --
            // D-332). In incubator mode a
            // nested rule (anchorOnlyRule false) goes to the anchor LB's log
            // instead, so the premise LBs below the anchor receive it.
            blockMailProcessor.broadcastTheorems(compiledProved, "broadcast", this->body,
                parameters.incubator_mode ? blockMailProcessor.incubatorAnchorLb() : nullptr,
                /*collectInstalledSpellings=*/false);
        }

        if (!externalTheorems.empty()) {
            // Same load compile as provedTheorems — externals may carry raw
            // !(&...) / !(>...) that would otherwise reach LB memory
            // uncompiled, or an AND conclusion.
            const std::vector<std::string>& compiledExternals = ensureCompiledExternals();
            // Keep the compiled twins for the post-run registry export —
            // base-form externals are registry-independent on the wire, but
            // chapter citations carry these compiled forms.
            this->precompiledExternalsExport = compiledExternals;
            std::cout << "Injecting " << compiledExternals.size()
                      << " external theorems via broadcast..." << std::endl;
            // Externals are multi-premise pool lemmas that fire in the premise
            // LBs below the anchor, so they must reach EVERY LB: in incubator
            // mode the root's log has one reader (the anchor LB), hence the
            // batch is stored in the anchor LB's log, which the anchor LB
            // (self-injected) and every LB below it read.
            Memory& externalsStore = parameters.incubator_mode
                ? *blockMailProcessor.incubatorAnchorLb()
                : this->body;
            const std::vector<std::string> installedExternals =
                blockMailProcessor.broadcastTheorems(compiledExternals, "externally provided theorem",
                                    externalsStore, nullptr);
            // A fired external is cited by its installed spelling, the rule
            // of the compact it compiled to. Where the compile reused an
            // entry of another premise order (an earlier batch's own
            // conjecture), that spelling is not the twin; the export lists
            // it too, so the processed graph's external registry holds every
            // spelling a chapter can cite.
            for (const std::string& installed : installedExternals) {
                if (std::find(this->precompiledExternalsExport.begin(), this->precompiledExternalsExport.end(),
                        installed) == this->precompiledExternalsExport.end())
                    this->precompiledExternalsExport.push_back(installed);
            }
        }

        // A declared commutative operator whose law the batch was not supplied
        // was proved by an earlier batch (D-735, I-369): its law is a line of
        // `theorems.txt`, which the broadcast above installs in every block,
        // or the compressor removed it as derivable from the kept theorems the
        // broadcast installs. From here on the known witness value check also
        // reads a known statement with that operator's two inputs exchanged
        // (`AdmissionMemory::witnessValueKnownAtScope`,
        // D-804). The list rests on exact text
        // equality with the law rows the run compile supplied; the line
        // printed here is the only sign of a drift.
        const std::vector<int16_t> lawsInForce = ce::commutativePositionsWithoutSuppliedLaw(
            anchorInfo.name, anchorInfo.arity, parameters.commutativeAnchorPositions,
            parameters.commutativeAnchorPositionCount, theorems);
        assert(static_cast<int32_t>(lawsInForce.size()) <= ProverParameters::kMaxCommutativeAnchorPositions
            && "analyzeExpressions: more commutative laws in force than anchor arguments");
        std::cout << "[INIT] commutative laws in force, anchor positions:";
        for (std::size_t i = 0; i < lawsInForce.size(); ++i) {
            assert(std::binary_search(parameters.commutativeAnchorPositions,
                    parameters.commutativeAnchorPositions + parameters.commutativeAnchorPositionCount,
                    lawsInForce[i])
                && "analyzeExpressions: a commutative law in force is a declared commutative operator");
            parameters.commutativeLawPositions[i] = lawsInForce[i];
            std::cout << ' ' << lawsInForce[i];
        }
        parameters.commutativeLawPositionCount = static_cast<int32_t>(lawsInForce.size());
        std::cout << std::endl;

        if (remainingIterations > 0) {
            if (preIterations > 0 && stratumLevels.size() >= 2) {
                proofGridBuilder.parkHigherStrata(stratumLevels, proofBurstNumber);
            }
            stratumLastTheoremCount = globalTheoremList.size();
            burstsSinceStratumProgress = 0;
            std::cout << "Phase 2: Running remaining " << remainingIterations << " iterations..." << std::endl;
            proveStage(remainingIterations);
        }
    }


    // The batch-end compression remains with the driver after proof export
    // preparation. Intermittent passes leave all published and archived rows intact.

    // ----- HEAD SWITCH (orPairsFromHeadSwitch only) -----
    // The mirrors themselves are already in the conjecture pool (pre-emit
    // pass) and were proved in the single prove call above. The walk here
    // exists solely to populate `orPairsFromHeadSwitch` (class member) so
    // run_modes.cpp:267+ can construct OR theorems from (existence,
    // companion) pairs.
    {
        std::vector<std::tuple<std::string, std::string, std::string, std::string>> snapshot;
        {
            std::lock_guard<std::mutex> lock(theoremListMutex);
            snapshot = globalTheoremList;
        }

        for (const auto& tpl : snapshot) {
            const std::string& theorem = std::get<0>(tpl);
            // Zero-circulation contract: proved-not-broadcast rows never
            // seed the export seam's or construction either.
            if (std::get<1>(tpl) == "proved not broadcast") continue;
            std::string rebuilt = orTheoremBuilder.headSwitchOne(theorem);
            if (rebuilt.empty()) continue;

            std::cout << "Head switch: " << rebuilt << std::endl;
            orPairsFromHeadSwitch.push_back({theorem, rebuilt});
        }
    }
    proofRunReporter.reportCompletion(initialBodyCount, initialWitnessCounterSum, t0);
    if (intermittentCompressionCount != 0)
        std::cout << "Runtime intermittent compression (included in prover): "
                  << intermittentCompressionSeconds << " seconds" << std::endl;
    if (intermittentConjectureFilter && intermittentCompressionCount != 0)
        std::cout << "Runtime intermittent conjecture filter (included in intermittent compression): "
                  << intermittentConjectureFilterSeconds << " seconds, "
                  << intermittentConjecturesRetired << " conjectures retired" << std::endl;
    if (intermittentEquivalenceMerge)
        std::cout << "Runtime equivalence merge (included in prover): "
                  << intermittentEquivalenceMergeSeconds << " seconds, "
                  << intermittentEquivalenceMerges << " merges, "
                  << intermittentEquivalenceRetired << " conjectures retired; rule checks "
                  << equivalenceRuleCheckSeconds << " seconds over "
                  << equivalenceRuleChecks << " bursts" << std::endl;
}



















/// @brief Destroy the prover and ensure no dangling parked-grid valve
///        remains registered on `gl::ramBudget()` (see the declaration).
///
/// @details
/// Clears the process-global pressure valve if `parkedGridValveInstalled` is
/// still true (such as during stack unwinding before `setCompressionMode(false)`
/// runs), preventing use-after-free on `permanentBodies`. Asserts
/// `std::uncaught_exceptions() > 0` on non-unwinding destruction so unbalanced
/// compression-mode transitions fail loudly (Rule 19).
///
/// @return No value.
/// @invariant After destruction, `gl::ramBudget()` holds no callback capturing
///            `this`.
/// @see setCompressionMode, installParkedGridPressureValve.
Prover::~Prover() {
    if (parkedGridValveInstalled) {
        ramBudget().setPressureValve(nullptr, 0);
        parkedGridValveInstalled = false;
        assert(std::uncaught_exceptions() > 0
            && "~Prover: destroyed with parked-grid pressure valve still installed");
    }
}

/// @brief Evict one eligible parked block from `permanentBodies` under grant
///        pressure while `compressor_mode` is active (see the declaration).
///
/// @details
/// Times `steward::evictOneParkedBlock` over `permanentBodies`, updating
/// `deloadStats()` inline-evict latency and `emergencyEvictCount` only when a
/// block is evicted.
///
/// @param directory Deload directory for the raw eviction dump.
/// @return `true` if a parked block was evicted, `false` if none qualified.
/// @invariant Requires `parameters.compressor_mode` and
///            `parameters.allow_ssd_deload` (asserted).
/// @see steward::evictOneParkedBlock, installParkedGridPressureValve.
bool Prover::relieveParkedGridPressure(const std::string& directory) {
    assert(parameters.compressor_mode && parameters.allow_ssd_deload
        && "relieveParkedGridPressure: requires active compression mode with SSD deload");
    const auto evStart = std::chrono::steady_clock::now();
    if (!steward::evictOneParkedBlock(MemoryOrderView(&permanentBodies), directory))
        return false;
    deloadStats().recordWorkerInlineEvict(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - evStart).count());
    deloadStats().emergencyEvictCount.fetch_add(1, std::memory_order_relaxed);
    return true;
}

/// @brief Install the steward-free parked-grid pressure valve on `ramBudget()`
///        (see the declaration).
///
/// @details
/// Installs a callback invoking `relieveParkedGridPressure` over
/// `lbdeload::kDeloadDirectory` with floor
/// `steward::kEmergencyFloorBlocks * staticMemory().blockBytes()`, allowing
/// auxiliary compression phases between `prove()` calls to evict idle parked
/// `permanentBodies` blocks.
///
/// @return No value.
/// @invariant Requires `parameters.compressor_mode`,
///            `parameters.allow_ssd_deload`, and `steward == nullptr`
///            (asserted).
/// @see relieveParkedGridPressure, setCompressionMode, prove.
void Prover::installParkedGridPressureValve() {
    assert(parameters.compressor_mode && parameters.allow_ssd_deload
            && steward == nullptr
        && "installParkedGridPressureValve: requires steward-free compression mode with SSD deload");
    ramBudget().setPressureValve(
        [this] {
            return relieveParkedGridPressure(lbdeload::kDeloadDirectory);
        },
        steward::kEmergencyFloorBlocks * staticMemory().blockBytes());
}

/// @brief Set the compressor execution flags and parked-grid pressure valve
///        together (see the declaration).
///
/// @details
/// Saves and updates `ban_disintegration`, `warmUpPhase`, and `trackHistory`
/// (along with `gl::history_mode`), installs the steward-free parked-grid
/// pressure valve on entry when `parameters.allow_ssd_deload` is true, and
/// clears it on exit before restoring the batch flags.
///
/// @param enabled Whether compression is entering its hash-burst phase.
/// @return No value.
/// @invariant Entering and leaving alternate outside `prove()` with
///            `steward == nullptr` (asserted).
/// @see installParkedGridPressureValve, relieveParkedGridPressure.
void Prover::setCompressionMode(bool enabled) {
    if (enabled) {
        assert(!compressionForcedHistory && "setCompressionMode: compression entered twice");
        assert(steward == nullptr && "setCompressionMode: enter outside prove()");
        assert(!parkedGridValveInstalled
            && "setCompressionMode: parked grid valve already installed");
        banDisintegrationOutsideCompression = parameters.ban_disintegration;
        warmUpOutsideCompression = warmUpPhase;
        warmUpPhase = false;
        parameters.ban_disintegration = true;
        trackHistoryOutsideCompression = parameters.trackHistory;
        compressionForcedHistory = true;
        parameters.trackHistory = true;
        parameters.compressor_mode = true;
        gl::history_mode::setEnabled(parameters.trackHistory);
        if (parameters.allow_ssd_deload) {
            installParkedGridPressureValve();
            parkedGridValveInstalled = true;
        }
    } else {
        assert(compressionForcedHistory && "setCompressionMode: compression left without entering");
        assert(steward == nullptr && "setCompressionMode: leave outside prove()");
        if (parkedGridValveInstalled) {
            ramBudget().setPressureValve(nullptr, 0);
            parkedGridValveInstalled = false;
        }
        compressionForcedHistory = false;
        parameters.ban_disintegration = banDisintegrationOutsideCompression;
        warmUpPhase = warmUpOutsideCompression;
        parameters.trackHistory = trackHistoryOutsideCompression;
        parameters.compressor_mode = false;
        gl::history_mode::setEnabled(parameters.trackHistory);
    }
}

/// @brief Create an independent source for one compressor pool.
/// @details The normal native source remains intact and serves the batch again
/// when it resumes.
/// @return An empty source owned by the caller, with explicit clear at teardown.
/// @invariant Called during compressor mode after all prior execution has joined.
std::unique_ptr<TheoremStore> Prover::createCompressionTheoremStore() {
    assert(parameters.compressor_mode && theoremStoreMode() == 1
        && "shared compressor source requires active shared-store compression");
    return std::make_unique<TheoremStore>(lbStore, statementMemory,
        integrationProcessor, parameters, proofBurstNumber);
}

} // namespace gl
