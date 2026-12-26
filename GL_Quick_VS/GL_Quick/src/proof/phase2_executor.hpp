/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../infra/phase2_trace.hpp"
#include "../proof/cached_proof_stack.hpp"
#include "../proof/theorem_usage_graph.hpp"
#include "../proof/proof_reconstructor.hpp"
#include "../proof/proof_graph_writer.hpp"
#include "../proof/theorem_publisher.hpp"
#include "../proof/proof_grid_builder.hpp"
#include "../proof/or_theorem_builder.hpp"
#include "../proof/or_elimination_builder.hpp"
#include "../proof/counterexample_filter.hpp"
#include "../inference/encoded_expression_normalizer.hpp"
#include "../logical_block/admission_memory.hpp"
#include "../logical_block/integration_processor.hpp"
#include "../logical_block/implication_subproofs.hpp"
#include "../logical_block/rejected_source_replay.hpp"
#include "../inference/hash_rule_installer.hpp"
#include "../inference/join_firing.hpp"
#include "../logical_block/compact_rule_processor.hpp"
#include "../logical_block/statement_memory.hpp"
#include "../logical_block/equivalence_processor.hpp"
#include "../logical_block/equality_propagation.hpp"
#include "../logical_block/equivalence_admission_rewriter.hpp"
#include "../logical_block/watch_processor.hpp"
#include "../logical_block/case_ledger.hpp"
#include "../logical_block/case_processor.hpp"
#include "../logical_block/disintegration_processor.hpp"
#include "../logical_block/or_implication_processor.hpp"
#include "../logical_block/proof_history.hpp"
#include "../logical_block/unary_integration_processor.hpp"
#include "../logical_block/goal_processor.hpp"
#include "../logical_block/scope_lifecycle.hpp"
#include "../logical_block/logic_block_operations.hpp"
#include "../logical_block/block_mail_processor.hpp"
#include "../logical_block/anchor_scope_queries.hpp"
#include "../logical_block/equivalence_queries.hpp"
#include "../logical_block/block_key_reader.hpp"
#include "../logical_block/phase13_timing_slot.hpp"
#include "../logical_block/watch_ledger.hpp"
#include "../project_paths.hpp"
#include "../infra/hashburst_dump.hpp"
#include "../memory.hpp"
#include "../filter.hpp"
#include "../compilation_state.hpp"
#include "../compiler/expression_parser.hpp"
#include "../compiler/compilation_normalizer.hpp"
#include "../compiler/compilation_persistence.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../inference/hash_key_builder.hpp"
#include "../inference/hash_rule_index.hpp"
#include "../inference/hash_rule_classifier.hpp"
#include "../inference/hash_request_generator.hpp"
#include "../inference/hash_rule_evaluator.hpp"
#include "../inference/burst_stop_line.hpp"
#include "../logical_block/logic_block_identity.hpp"
#include "../logical_block/statement_knowledge.hpp"
#include "../logical_block/deferred_ancestor_admission.hpp"
#include "../logical_block/update_global_single_chapter_record.hpp"
#include "../logical_block/or_implication_refuter.hpp"
#include "../logical_block/or_implication_selection.hpp"
#include "../logical_block/watch_bridge.hpp"
#include "../logical_block/canonical_form_cache.hpp"
#include "../logical_block/compact_canon_pair.hpp"
#include "../logical_block/numeric_less.hpp"
#include "../logical_block/implication_subproof_outcome.hpp"
#include "../logical_block/collected_record.hpp"
#include "../logical_block/collected_arena.hpp"
#include "../logical_block/new_variable_store.hpp"
#include "../logical_block/witness_meta_store.hpp"
#include "../logical_block/rejection_record.hpp"
#include "../logical_block/rejection_store.hpp"
#include "../logical_block/scanned_token_runs.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../logical_block/scope_type_resolver.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../logical_block/canonical_template_matcher.hpp"
#include "../logical_block/rejected_source_memory.hpp"
#include "../logical_block/integration_instruction_builder.hpp"
#include "../logical_block/unary_rule_memory.hpp"
#include "../logical_block/admission_marker_builder.hpp"
#include "../compiler/existence_rule_compiler.hpp"
#include "../compiler/implication_builder.hpp"
#include "../compiler/or_rule_compiler.hpp"
#include "../compiler/structural_compiler.hpp"
#include "../compiler/supporting_rule_compiler.hpp"
#include "../compiler/compilation_reuse.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../proof/worker_context.hpp"
#include "../proof/variable_copy_detector.hpp"
#include "../infra/rt_tracker.hpp"
#include "../infra/hashburst_dump.hpp"
#include "../memory_infra/steward.hpp"
#include "../memory_infra/lb_store.hpp"
#include "../mail_log.hpp"
#include "../simple_map_store.hpp"
#include "../memory_infra/or_implication_match_index.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>
namespace gl {
namespace tests { struct Phase2ExecutorFixture; }
/// @brief Phase2 Executor operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class Phase2Executor {
friend struct tests::Phase2ExecutorFixture;
public:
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
Phase2Executor(const ProverParameters& parameters, double& phase2CumulativeSeconds, uint64_t& phase2MeasuredIterations, HashRequestGenerator& requestGenerator, HashRuleEvaluator& ruleEvaluator, std::string& anchorID_, unsigned& logicalCores, std::unique_ptr<MemorySteward>& steward, AdmissionMemory& admissionMemory, const Canonicalizer& canonicalizer);

public:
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
void performElem2(const Memory& body, unsigned coreId,
            int partCount,
            const SplitStumpRef& splitStump,
            SealedPageSet& sealedPages,
            std::atomic<int64_t>& doomLine,
            std::atomic<int64_t>* joinChunkClaims = nullptr);

/// @brief Build a block's shared Phase 2 join snapshot onto @p prepArena.
/// @details Delegates to `JoinFiring::prepareBlock` under phase-2 RT tracking.
/// @param body      Read-only logic block.
/// @param prepArena Owner's generation scratch arena holding prepared buffers.
/// @param out       Prepared block snapshot initialized and populated onto @p prepArena.
/// @return Nothing.
void prepareJoinBlock(const Memory& body, ScratchArena& prepArena, JoinPreparedBlock& out) const;

/// @brief Fire one part of an already-prepared Phase 2 join snapshot on @p coreId.
/// @details Runs `JoinFiring::firePreparedBlock` on @p coreId and releases slot scratch when @p releaseScratch is set.
/// @param body              Read-only logic block.
/// @param prepared          Prebuilt immutable join snapshot.
/// @param coreId            Worker scratch slot.
/// @param sealedPages       Task's sealed page set receiving emitted firing records.
/// @param doomLine          Shared atomic minimum termination line.
/// @param joinChunkClaims   Shared chunk claim counter, or `nullptr` for unsplit whole-block run.
/// @param ordinal           Part ordinal among workers.
/// @param releaseScratch    True for helpers releasing scratch immediately upon return.
/// @param onChunkAdvance    Optional owner hook fired after advancing past chunk 0.
/// @param onChunkAdvanceCtx Opaque context passed to @p onChunkAdvance.
/// @return Binding work steps tried by this part.
int64_t firePreparedJoinPart(const Memory& body, const JoinPreparedBlock& prepared,
                             unsigned coreId, SealedPageSet& sealedPages,
                             std::atomic<int64_t>& doomLine,
                             std::atomic<int64_t>* joinChunkClaims,
                             int32_t ordinal, bool releaseScratch,
                             void (*onChunkAdvance)(void*) = nullptr,
                             void* onChunkAdvanceCtx = nullptr);

public:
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
static bool isStraggler(int64_t work, int64_t totalWork,
            int cores, int64_t minSplitWork);

public:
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
        /// per-step delta containers once and merges via the canonical-sorted
        /// `applyFiringRecords` (partition- and thread-order-independent,
        /// [D-117]). Always drains the staged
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
        ///                  records ride each set's chain (consumed / index-
        ///                  sorted by `applyFiringRecords`).
        /// @param partCount Number of part sets (`0` for a phase-1-discharged
        ///                  LB — nothing to merge, drains still run).
        /// @param doomLine  The LB's final packed doom line (`kNoDoomLine` when
        ///                  no doom trigger fired this burst). When set, the
        ///                  join stopped the block: the merge takes every
        ///                  part's records up to the line's chunk
        ///                  (`doomLinePosition`) and leaves the later ones out
        ///                  (sound: the trigger guarantees phase 3 discharges
        ///                  the LB, so later records are wasted-once-doomed).
        /// @return (void)
        /// @see `performElem2` — the per-part executor that ran in the flat pool.
        /// @see `applyFiringRecords` — the canonical-order deposit merge.
        /// @see `isStraggler` — the split trigger (applied in `proveKernel`).
void performElemPhase2(Memory& body,
            SealedPageSet* const* parts, int32_t partCount,
            int64_t doomLine);

public:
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
void execute(const std::vector<Memory*>& active, unsigned workers, uint64_t phase2TraceCall, std::chrono::steady_clock::time_point phase2Started, Phase2TraceScope& phase2Trace
#if RT_MEASUREMENT
, std::vector<int64_t>& trapPh2Ns, std::vector<int64_t>& trapFinNs, std::vector<int64_t>& trapWork
#endif
);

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
void updateStragglerSplits(const std::vector<Memory*>& active,
                           const std::vector<int64_t>& lbTotalSub,
                           const std::vector<int64_t>& lbMaxSub,
                           const std::vector<char>& lbDoomed);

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
void runUnsplitPhase2(Memory& body, unsigned coreId, int32_t registryLimit,
                      int64_t& fireNanoseconds, int64_t& finalizeNanoseconds,
                      int64_t& workOut, bool& doomedOut, bool manageClaim = true);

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
/// @invariant The batch runs the join engine; the block's claim is `Idle`
///            and its record pages are freed on return.
/// @see execute, performElem2, performElemPhase2, Prover::executeFusedBurst.
void runJoinBlock(Memory& body, unsigned coreId, int32_t registryLimit,
                  int64_t& fireNanoseconds, int64_t& finalizeNanoseconds);

#if RT_MEASUREMENT
/// @brief Clear the target block's observation counters at burst entry.
/// @details Performs the four relaxed atomic stores in their order.
/// @return No value.
static void resetTargetCounters();
/// @brief Read the target block accepted observation counter.
/// @details Uses the relaxed atomic load at the diagnostic output site.
/// @return Current observation count.
static int64_t targetAccepted();
/// @brief Read the target block acceptedunlinked observation counter.
/// @details Uses the relaxed atomic load at the diagnostic output site.
/// @return Current observation count.
static int64_t targetAcceptedUnlinked();
/// @brief Read the target block attempts observation counter.
/// @details Uses the relaxed atomic load at the diagnostic output site.
/// @return Current observation count.
static int64_t targetAttempts();
/// @brief Read the target block attemptsunlinked observation counter.
/// @details Uses the relaxed atomic load at the diagnostic output site.
/// @return Current observation count.
static int64_t targetAttemptsUnlinked();
#endif

private:
#if RT_MEASUREMENT
        // [RT phase measurement] C15 submatch attribution in the
        // hashburst-dump target LB only. Armed per executor task; counters are
        // process-wide atomics reset/printed at the target LB's phase-1/phase-3.
        static thread_local bool g_crtArmed;
        static thread_local NameId g_crtPreorderId;
        static thread_local NameId g_crtFiveId;
        static std::atomic<int64_t> g_crtAttempts;
        static std::atomic<int64_t> g_crtAttemptsUnlinked;
        static std::atomic<int64_t> g_crtAccepted;
        static std::atomic<int64_t> g_crtAcceptedUnlinked;

        /// [RT phase measurement] True when the premise multiset holds
        /// two positive divisibility statements (preorder over the `*` slot)
        /// sharing no argument - the C15-exclusive interior shape in this pool.
        static bool crtHasUnlinkedDivPair(const IntEncodedExpr* const* exprs,
                                          NameId count) {
            NameId da[8][2];
            int nd = 0;
            for (NameId i = 0; i < count && nd < 8; ++i) {
                const IntEncodedExpr& e = *exprs[i];
                if (e.nameId == g_crtPreorderId && e.negation == 0
                    && e.arity == 4 && e.argId[1] == g_crtFiveId) {
                    da[nd][0] = e.argId[2];
                    da[nd][1] = e.argId[3];
                    ++nd;
                }
            }
            for (int a = 0; a < nd; ++a)
                for (int b = a + 1; b < nd; ++b)
                    if (da[a][0] != da[b][0] && da[a][0] != da[b][1]
                        && da[a][1] != da[b][0] && da[a][1] != da[b][1])
                        return true;
            return false;
        }
#endif  // RT_MEASUREMENT

private:

const ProverParameters& parameters;
double& phase2CumulativeSeconds;
uint64_t& phase2MeasuredIterations;
HashRuleEvaluator& ruleEvaluator;
std::string& anchorID_;
unsigned& logicalCores;
std::unique_ptr<MemorySteward>& steward;
AdmissionMemory& admissionMemory;
// The join engine's Phase 2 of one block (bound to the parameters, the
// evaluator, the canonicalizer and the request gates): fires a block's rules
// on its rows, the Phase 2 of every batch.
JoinFiring joinFiring;
};
}
namespace gl {
}
