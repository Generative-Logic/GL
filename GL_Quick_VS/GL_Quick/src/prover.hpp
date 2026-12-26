/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once
#include <functional>
#include "memory_infra/static_mappings_table.hpp"
#include "memory_infra/static_stage_vector.hpp"
#include "proof/prover_mail_usage.hpp"
#include "proof/proof_run_reporter.hpp"
#include "proof/prover_initialization.hpp"
#include "proof/phase2_executor.hpp"
#include "proof/proof_barrier.hpp"

#include "proof/cached_proof_stack.hpp"
#include "proof/theorem_usage_graph.hpp"
#include "proof/proof_reconstructor.hpp"
#include "proof/proof_graph_writer.hpp"

#include "proof/theorem_publisher.hpp"
#include "proof/proof_grid_builder.hpp"
#include "proof/or_theorem_builder.hpp"
#include "proof/or_elimination_builder.hpp"
#include "proof/counterexample_filter.hpp"
#include "inference/encoded_expression_normalizer.hpp"

#include "logical_block/admission_memory.hpp"
#include "logical_block/integration_processor.hpp"
#include "logical_block/contradiction_demand.hpp"
#include "logical_block/implication_subproofs.hpp"
#include "logical_block/rejected_source_replay.hpp"
#include "logical_block/if_scope_identity.hpp"
#include "inference/hash_rule_installer.hpp"
#include "logical_block/compact_rule_processor.hpp"
#include "logical_block/statement_memory.hpp"
#include "logical_block/equivalence_processor.hpp"
#include "logical_block/equality_propagation.hpp"
#include "logical_block/equivalence_admission_rewriter.hpp"
#include "logical_block/watch_processor.hpp"
#include "logical_block/case_ledger.hpp"
#include "logical_block/case_processor.hpp"
#include "logical_block/disintegration_processor.hpp"
#include "logical_block/or_implication_processor.hpp"
#include "logical_block/proof_history.hpp"
#include "logical_block/unary_integration_processor.hpp"
#include "logical_block/goal_processor.hpp"
#include "logical_block/goal_backtrack.hpp"
#include "logical_block/scope_lifecycle.hpp"
#include "logical_block/logic_block_operations.hpp"
#include "logical_block/block_mail_processor.hpp"
#include "logical_block/anchor_scope_queries.hpp"
#include "logical_block/equivalence_queries.hpp"
#include "logical_block/block_key_reader.hpp"
#include "logical_block/phase13_timing_slot.hpp"
#include "logical_block/watch_ledger.hpp"


#include "project_paths.hpp"
#include "infra/hashburst_dump.hpp"
#include "memory.hpp"
#include "filter.hpp"
#include "infra/kernel_timing.hpp"
#include "infra/history_mode.hpp"
#include "compilation_state.hpp"
#include "compiler/expression_parser.hpp"
#include "compiler/compilation_normalizer.hpp"
#include "compiler/compilation_persistence.hpp"
#include "compiler/compiled_definition_registry.hpp"
#include "inference/hash_key_builder.hpp"
#include "inference/hash_rule_index.hpp"
#include "inference/hash_rule_classifier.hpp"
#include "inference/hash_request_generator.hpp"
#include "inference/hash_rule_evaluator.hpp"
#include "inference/burst_stop_line.hpp"
#include "logical_block/logic_block_identity.hpp"
#include "logical_block/statement_knowledge.hpp"
#include "logical_block/deferred_ancestor_admission.hpp"
#include "logical_block/update_global_single_chapter_record.hpp"
#include "logical_block/or_implication_refuter.hpp"
#include "logical_block/or_implication_selection.hpp"
#include "logical_block/watch_bridge.hpp"
#include "logical_block/canonical_form_cache.hpp"
#include "logical_block/compact_canon_pair.hpp"
#include "logical_block/numeric_less.hpp"
#include "logical_block/implication_subproof_outcome.hpp"
#include "logical_block/collected_record.hpp"
#include "logical_block/collected_arena.hpp"
#include "logical_block/new_variable_store.hpp"
#include "logical_block/witness_meta_store.hpp"
#include "logical_block/rejection_record.hpp"
#include "logical_block/rejection_store.hpp"
#include "logical_block/scanned_token_runs.hpp"
#include "logical_block/admission_policy.hpp"
#include "logical_block/scope_type_resolver.hpp"
#include "logical_block/canonicalizer.hpp"
#include "logical_block/canonical_template_matcher.hpp"
#include "logical_block/rejected_source_memory.hpp"
#include "logical_block/integration_instruction_builder.hpp"
#include "logical_block/unary_rule_memory.hpp"
#include "logical_block/admission_marker_builder.hpp"
#include "compiler/existence_rule_compiler.hpp"
#include "compiler/implication_builder.hpp"
#include "compiler/or_rule_compiler.hpp"
#include "compiler/structural_compiler.hpp"
#include "compiler/supporting_rule_compiler.hpp"
#include "compiler/integration_rule_compiler.hpp"
#include "compiler/compilation_reuse.hpp"
#include "compiler/definition_expansion.hpp"
#include "proof/worker_context.hpp"
#include "proof/variable_copy_detector.hpp"
#include "infra/rt_tracker.hpp"
#include "infra/hashburst_dump.hpp"
#include "memory_infra/steward.hpp"
#include "memory_infra/lb_store.hpp"
#include "mail_log.hpp"
#include "memory_infra/staged_mail_out.hpp"
#include "simple_map_store.hpp"
#include "memory_infra/or_implication_match_index.hpp"
#include "memory_infra/temporary_witness_store.hpp"
#include "logical_block/shared_fact_intake.hpp"
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <memory>
#include <mutex>
#include <atomic>
#include <optional>
#include <tuple>
#include <unordered_set>

namespace gl {




    /// @brief Coordinate proof phases and retain stable per-batch owners.
    /// @details Initialization, compilation, logical-block algorithms, phase-two execution,
    /// result drains and export have focused operation classes. Prover selects and joins
    /// phases through those interfaces; its stores and helpers are private. Stable root
    /// blocks, counters, scratch services and serialization ownership remain unchanged.
    /// @invariant Parallel phases do not mutate sibling or ancestor logical blocks;
    /// cross-block publication runs at the original joined barriers.
    /// @see ProverInitialization, LogicBlockOperations, Phase2Executor, ProofBarrier.
    namespace tests { struct ProverFixture; }
    // A conjecture the conjecture filter drops, with its reason (defined in
    // `compressor.hpp`, which includes this header).
    struct RedundantConjecture;
    class Prover {
        friend struct tests::ProverFixture;
    private:
        ProverParameters parameters;
        // The counterexample filter's folder: it reads mirror_pairs.txt and
        // writes filtered_conjectures.txt there. The batch drivers set the
        // batch's theorems folder (run_modes::fullRun, ceOnlyRun); the run's
        // main theorems folder below the output root until then.
        std::filesystem::path filteredConjecturesDirectory = gl::outputFolder("theorems");
        // The batch's trackHistory while the compressor forces history on
        // (setCompressionMode), and whether it currently does.
        bool trackHistoryOutsideCompression{ true };
        bool banDisintegrationOutsideCompression{ false };
        bool warmUpOutsideCompression{ false };
        bool compressionForcedHistory{ false };
        // Whether setCompressionMode(true) installed the parked permanentBodies
        // pressure valve on ramBudget() for the current compressor scope.
        bool parkedGridValveInstalled{ false };

        /// @brief Evict one eligible parked block from `permanentBodies` under
        ///        grant pressure while `compressor_mode` is active.
        ///
        /// @details
        /// Delegates to `steward::evictOneParkedBlock` over `permanentBodies`,
        /// timing the eviction and updating `deloadStats()` inline-evict and
        /// emergency-evict counters when a block is evicted. Called both from
        /// the steward-free parked-grid pressure valve installed by
        /// `setCompressionMode(true)` and from the chained valve installed by
        /// `Prover::prove` in `compressor_mode`.
        ///
        /// @param directory Deload directory for the raw eviction dump.
        /// @return `true` if a parked block was evicted, `false` if none
        ///         qualified.
        /// @invariant Requires `parameters.compressor_mode` and
        ///            `parameters.allow_ssd_deload` (asserted).
        /// @see steward::evictOneParkedBlock, installParkedGridPressureValve.
        bool relieveParkedGridPressure(const std::string& directory);

        /// @brief Install the steward-free parked-grid pressure valve on
        ///        `ramBudget()`.
        ///
        /// @details
        /// Registers a valve callback that calls `relieveParkedGridPressure`
        /// with `lbdeload::kDeloadDirectory` and floor
        /// `steward::kEmergencyFloorBlocks * staticMemory().blockBytes()`, so
        /// auxiliary compression setup, extraction, and scoring can evict idle
        /// parked `permanentBodies` blocks when the main steward is stopped.
        ///
        /// @return No value.
        /// @invariant Requires `parameters.compressor_mode`,
        ///            `parameters.allow_ssd_deload`, and `steward == nullptr`
        ///            (asserted).
        /// @see relieveParkedGridPressure, setCompressionMode, prove.
        void installParkedGridPressureValve();
        size_t compressionThresholdValue = 0;
        double intermittentCompressionSeconds = 0.0;
        uint32_t intermittentCompressionCount = 0;
        // Pass 2 of the conjecture filter over the batch's seams
        // (runIntermittentConjectureFilter): wall seconds, included in
        // intermittentCompressionSeconds, and retired conjectures.
        double intermittentConjectureFilterSeconds = 0.0;
        std::size_t intermittentConjecturesRetired = 0;
        // Observation-only wall time over the complete Phase 2 scheduler window.
        // Each proveKernel call adds exactly one barrier-to-barrier measurement;
        // no proof branch reads either value.
        double phase2CumulativeSeconds{ 0.0 };
        uint64_t phase2MeasuredIterations{ 0 };
        // Observation-only wall times of the last proveKernel call (setup,
        // phase windows, barrier steps), written as its [KERNEL-SEAMS] line.
        // No proof branch reads them.
        KernelTiming lastKernelTiming;
        // Counterexample-filter passes run by this process (one per fact
        // file); numbers the [CE-PASS] / [CE-CLONE] lines.
        int cePassCount{ 0 };






#if PHASE13_DEEP_TIMING




        int64_t* phase13TimingRows{ nullptr };
        unsigned phase13TimingWorkers{ 0 };
#endif



        // Root logical block for theorem proving.
        Memory body;
        StaticStageVector<UpdateGlobalTuple> updateGlobalTuples;
        std::vector< std::tuple<std::string, std::string, std::string, std::string >> globalTheoremList;
        // Companion membership set for globalTheoremList — the sink dedup.
        // Mutated ONLY through appendGlobalTheorem (and the export rebuild's
        // paired clear); insert-if-absent on the theorem string, first
        // emission wins.
        std::unordered_set<std::string> globalTheoremStrings;
        // Producer attribution parallel to globalTheoremList (same mutex, same
        // append door, cleared with the export rebuild): the grid LB whose
        // discharge/promotion emitted the row, or nullptr for producer-less
        // paths (or-theorem construction, debug export). Grid LB objects are
        // address-stable for the whole batch (I-109; discharged LBs persist
        // for the chapter export), so the pointer stays readable. Read by
        // revertVacuousGlobalTheorems: a producer whose self-or-ancestor
        // carries mainContradiction retracts its rows.
        std::vector<const Memory*> globalTheoremProducers;
        // Rows retracted by the vacuous-reversion sweep this batch, whole
        // (theorem, method, both auxiliary columns), in retraction order.
        // `fullRun` lists them in the `vacuous_theorems.txt` artifact and,
        // after the proved-theorem save, adds them to the proof-graph list,
        // so a proof that used a vacuous theorem keeps a resolvable citation
        // (D-668).
        std::vector<std::tuple<std::string, std::string, std::string, std::string>> retractedVacuousTheorems;
        // All theorems ever proved (unpruned) — used for proof graph generation
        // so proof stacks can reference non-essential theorems
        std::vector< std::tuple<std::string, std::string, std::string, std::string >> fullTheoremList;
        // Survivors of the most recent compression run inside analyzeExpressions.
        // Includes old proved theorems, new theorems, and external theorems that
        // remain essential. Used by run_modes.cpp to partition externals and to
        // rewrite theorems.txt correctly across multi-batch runs.
        std::vector<std::string> lastCompressionSurvivors;
        StaticStageVector<Memory*> inductionMemoryBlocks;
        // Contradiction LBs staged for deactivation by the discharge sites
        // (worker phase, I-28: cross-LB isActive writes are deferred) and
        // drained post-join by drainPendingTwinDeactivations. Deactivation
        // is idempotent and commutative — no ordering obligations.
        StaticStageVector<Memory*> pendingTwinDeactivations;
        // Premise LBs whose `main` turned contradictory (vacuous premises),
        // staged by dischargeContradiction's normal-LB branch (worker
        // phase, I-28) and drained post-join by drainSubtreeDeactivations:
        // every descendant of a staged root is deactivated — nothing sound
        // and non-vacuous can be proved below an inconsistent premise set.
        StaticStageVector<Memory*> pendingSubtreeDeactivations;


        /// @brief Per-`proveKernel`-iteration staging page set for deferred
        ///        ancestor admission seeds; workers seal + `appendRecord` under
        ///        `deferredAncestorAdmissionsMutex`, the post-join drain sorts +
        ///        replays + `freePages` (I-28 detect-and-defer trial). `emplace`d
        ///        fresh (Filling) at each `proveKernel` top, `reset` at the drain.
        ///        See `drainDeferredAncestorAdmissions`.
        std::optional<SealedPageSet> deferredAncestorPages;



        /// @brief Per-`proveKernel`-iteration staging page set for proven single-chapter
        ///        theorems; `dischargeToBeProved` / `dischargeContradiction` seal
        ///        + `appendRecord` under `updateGlobalSingleChapterMutex`, the post-join
        ///        drain index-sorts by `(theorem bytes, level verdict,
        ///        producer chain)` + replays into
        ///        `updateGlobalSingleChapter` + `freePages`. `emplace`d fresh (Filling)
        ///        at each `proveKernel` top, `reset` at the drain. See
        ///        `drainUpdateGlobalSingleChapter`.
        std::optional<SealedPageSet> updateGlobalSingleChapterPages;







        // pendingAncestorOrigins (D-39 deferred ancestor-origin queue) — RETIRED
        // by D-51. The mechanism walked memoryBlock.parentMemory and
        // wrote contradiction records into every ancestor's exprOriginMap; D-51
        // localised the contradiction record to the __contradiction__ LB and the
        // queue + drain loop never fired again. Struct, field, mutex, drain loop,
        // and filter.cpp reset are all gone.

        // Precomputed mixed-radix mapping table for 1 <= i < maxSizeDefSetMapping,
        // 1 <= j < maxSizeTargetSetMapping; pool-backed and read-only after init.
        StaticMappingsTable allMappingsAna;
        Dependencies globalDependencies;
		std::vector<ContradictionItem> contradictionTable;

		/// @brief Symmetric mirror-partner index for the CE filter's
		///        mirror-refutation pass (D-229).
		///
		/// @details
		/// Filled single-threaded by `loadMirrorPartners` (from
		/// `runCeFilterOnly`, only when the filter runs and
		/// `parameters.mirror_refutation` is on) with the `mirror_pairs.txt`
		/// of the counterexample filter's folder
		/// (`filteredConjecturesDirectory`), read-only afterwards by
		/// `applyMirrorRefutations` inside each `filterConjecturesWithCE`
		/// pass. Keys and values are verbatim `conjectures.txt` lines; both
		/// directions of every pair are present.
		MirrorPartnerMap mirrorPartnerMap;

		/// @brief The fact join's firings per conjecture over every
		///        counterexample pass of the batch (D-714).
		///
		/// @details
		/// Cleared by `runCeFilterOnly` before the first pass; each
		/// `filterConjecturesWithCE` pass adds every judged conjecture's
		/// count (`ContradictionItem::firings`) after its rounds;
		/// `runCeFilterOnly` reads it for the never-fired filter.
		/// Keys are verbatim `conjectures.txt` lines.
		std::unordered_map<std::string, int64_t> ceFiringsByConjecture;

		/// @brief The conjectures the fact join held out: those it does not
		///        read.
		///
		/// @details
		/// The join does not judge them (`Prover::runCeFactJoinRound`), so it
		/// can neither refute nor fire them. Cleared by `runCeFilterOnly` before
		/// the first pass; each `filterConjecturesWithCE` pass adds every
		/// conjecture its join rounds held out, on the pass's own thread
		/// after each round; the never-fired filter keeps these survivors
		/// (`dropNeverFiredSurvivors`). Keys are verbatim `conjectures.txt`
		/// lines.
		std::unordered_set<std::string> ceHeldOutConjectures;

		// The counterexample pass's sorted fact rows and their names, joined
		// with every conjecture that is a chain of atoms
		// (D-854, D-852).
		CeFactJoin ceFactJoin;

		/// @brief Configured required domain-premise rules (`required_premises`
		///        in the batch config), loaded once at prover initialization and
		///        checked by `runUnneededPremiseTest` (D-1072).
		std::vector<RequiredPremiseRule> requiredPremises;




        CompiledDefinitionRegistry definitions;
        IntegrationInstructionBuilder integrationBuilder{definitions};
        UnaryRuleMemory unaryMemory{definitions};
        Canonicalizer canonicalizer{parameters, anchorInfo};
        CanonicalTemplateMatcher canonicalTemplates{canonicalizer};
        RejectedSourceMemory rejectedSources{parameters, canonicalizer, canonicalTemplates};
        HashRuleClassifier hashRuleClassifier{definitions};
        AdmissionPolicy admissionPolicy{definitions, parameters};
        AdmissionMarkerBuilder admissionMarkers{definitions, admissionPolicy, parameters};
        ce::AnchorInfo anchorInfo;
        LogicBlockIdentity blockIdentity{parameters, anchorInfo};
        IfScopeIdentity ifScopeIdentity{canonicalizer, definitions, parameters, anchorInfo};
        HashRequestGenerator requestGenerator{parameters};
        HashRuleEvaluator ruleEvaluator{parameters, definitions, admissionPolicy, blockIdentity, ifScopeIdentity, bracketOpeningProcessor};
        std::string anchorID_;

        std::vector<Memory*> permanentBodies;
        unsigned logicalCores;

        // New mail system (D-137), STATIFIED onto the dedicated
        // mail pool (D-141): per-LB pull logs that replace
        // the boxes/sendMail/smashMail broadcast. Each LB's sent mail is stored
        // once in its own append-only log; descendants pull from their ancestors
        // with a per-(recipient, ancestor) cursor. mailArena is the "local memory
        // manager" — one LbArena drawn from the never-deloaded mail pool that hands
        // pages to the three cold MailLog containers; mailDirty satisfies their
        // constructors but is never read (no deload image). Declared before mailLog
        // so the containers destruct before the arena whose pages they hold.
        LbArena mailArena{ &mailMemory() };
        DirtyState mailDirty = DirtyState::Clean;
        MailLog mailLog{ &mailArena, &mailDirty };
        StagedMailOutStore stagedMailOut{ &mailMemory() };

        // Mail-history telemetry. The grid-build scan sets the deterministic
        // dormant count once all LBs exist. Rolling mode is fixed for the
        // execution batch and is true only when that count is zero; otherwise
        // full history remains available for dormant catch-up.
        int dormantLogicBlocksAtGridBuild = 0;
        bool rollingMailHistoryEnabled = false;

        // Mail attribution telemetry. mailIn is concurrent during phase 1, so
        // its simultaneous current/peak counters are atomic. Deloadable mailOut
        // contributes to the MAIN pool, not the mail pool; its always-resident
        // per-LB live-byte snapshots are summed after joins without cold loads.
        std::atomic<int64_t> routingMailInBlocksInFlight{ 0 };
        std::atomic<int64_t> peakRoutingMailInBlocks{ 0 };
        int64_t peakDeloadableMailOutBytes = 0;

        // Quiescent-burst skip (D-194). `warmUpPhase` is set
        // around the warm-up prove() call so proveKernel forces every active LB
        // into the sweep during warm-up (belt-and-suspenders — warm-up bursts are
        // productive anyway). `lastSweptCount` / `lastSkippedCount` are the
        // previous kernel's post-skip sweep size and the number of active LBs it
        // skipped — telemetry only (Rule 16 / I-44), printed on the burst dt line.
        bool warmUpPhase = false;
        // The number of the batch's current proof burst, 1-based and counted
        // across the warm-up and the main iterations; the counterexample
        // filter's bursts on its clones do not count. The induction
        // usefulness test closes an uncaught head kind after
        // `InductionUsefulness::kTestBursts` of them (D-521) and an uncaught
        // contradiction kind after `InductionUsefulness::kContradictionTestBursts`
        // (D-1013). Both windows start when the step becomes active.
        int proofBurstNumber = 0;
        int lastSweptCount = 0;
        int lastSkippedCount = 0;
        // Definition-depth stratified block activation state. Populated by
        // `ProofGridBuilder::prepareBatch`, advanced by `maybeAdvanceStratum`,
        // reset at batch start and before Phase 2.
        static constexpr int kStratumQuietBursts = 5;
        static constexpr int kFinalStratumReserveBursts = 50;
        std::vector<uint16_t> stratumLevels;
        std::size_t activeStratumIndex = 0;
        int burstsSinceStratumProgress = 0;
        std::size_t stratumLastTheoremCount = 0;
        bool memoryCompressionActive = false;
        bool batchBytesPendingDrain = false;

        // LB object store (D-150): the Memory node shells live
        // in fixed-size slots carved from the never-deloaded LB-body pool instead
        // of the malloc heap. Bound here (geometry from sizeof(Memory), where the
        // type is complete); draws no block until the first LB is created, so the
        // bind precedes initLbMemory in the constructor harmlessly (lazy, the
        // mailArena precedent). Slots are address-stable for the LB's whole life
        // (Memory is non-relocatable and every Memory* relies on it).
        LbStore lbStore{ &lbMemory(), sizeof(Memory), alignof(Memory) };

        // LB-tree routing edges (D-152), STATIFIED onto
        // the never-deloaded LB-body pool: SimpleMapStore replaces the per-LB heap
        // member Memory::simpleMap. One instance for the proof tree (this->body),
        // cleared at its teardown (destroyGrid). The arena draws from the
        // never-deloaded lbMemory() pool (the skeleton-interner precedent); the
        // dirty flag satisfies the container constructors but is never read (no
        // deload image). The arena is declared before the store so the cold
        // containers destruct before the arena whose pages they hold.
        LbArena simpleMapArena{ &lbMemory() };
        DirtyState simpleMapDirty = DirtyState::Clean;
        SimpleMapStore simpleMapStore{ &simpleMapArena, &simpleMapDirty };

        // Scratch arena for the discharge-path compaction (LbArena::compactPages):
        // drawn from the never-deloaded LB-body pool, NOT the deloadable pool it
        // compacts, and exclusive to the main prove thread (the steward owns its
        // own; the two reshuffle paths can run concurrently).
        LbArena dischargeScratch{ &lbMemory() };


        // Deferred implication-compaction queue (D-76,
        // Option A). Filled mutex-guarded during the parallel proof phase by
        // recordPendingCompaction; drained single-threaded after pool.join() so
        // compileImplicationToCompact's global implCounter / compiledExpressions /
        // compilationReuse.entries() mutation is deterministic and never races the
        // parallel addExprToMemoryBlock->updateGlobalSingleChapter(coreId) path (I-28).
        // Tuple: (original implication string, ky size, coreId).
        std::vector<std::tuple<std::string, int, int>> pendingCompactionQueue;

        // Statification: the deload registry (ordinal -> full LB chain)
        // lives on GlobalMemoryManager (the unit tests dump without an
        // Prover in scope), rewritten to .deload/registry.txt
        // at each kernel end and cleared at batch start. Reload uses
        // Memory::deloadFiles, never the registry.

        // Statification: LBs that left the active set, awaiting their
        // once-per-lifecycle discharge dump — appended at
        // ProofBarrier::finish's post-quiesce deactivation sweep in
        // deterministic `allActive` order, flagged dischargedForever on entry,
        // drained FIRST under pool pressure (cheapest relief: frozen content,
        // blocks never needed again). A run that never crosses the pressure
        // mark drains nothing and writes zero deload files (D-156). Reset at
        // batch start with the manifest; entries dangle harmlessly across
        // destroyGrid because nothing reads the list outside
        // proveKernel/ProofBarrier::finish.
        std::vector<Memory*> pendingDischarge;

        // The background memory custodian (D-159).
        // Alive exactly for the span of one prove() call — created and
        // started before the first kernel iteration, quiesced + stopped
        // after the last (the StewardScope guard inside prove()). The
        // counterexample batches use the same prove scope; destroyGrid never
        // sees it non-null.
        // proveKernel's barrier asserts its presence.
        std::unique_ptr<MemorySteward> steward;

        // Active-LB eviction plan (D-175): victims
        // selected at the kernel barrier when quiesced consumption sits in
        // the steward band — biggest-first by blocks held, ties broken by
        // active-order index (exprKey is NOT unique, Rule 12), enough to
        // project consumption down to the stop watermark. Lifecycle:
        // written at the barrier of iteration N, claims set + handed to
        // the steward at the entry of kernel N+1, executed during N+1's
        // phase 1 (steward ahead of the workers, worker self-service on
        // a lost claim), folded + cleared at N+1's barrier. Cleared at
        // prove() scope start and batch start — plans never cross scopes.
        std::vector<Memory*> stewardEvictionPlan;
        mutable std::mutex pendingCompactionMutex;

        std::map<std::string, CachedProofStack> cachedProofStacks;

        /// @brief Cross-chapter theorem-usage graph of the running chapter
        ///        export — see `TheoremUsageGraph`.
        ///
        /// @details
        /// Cleared at `generateRawProofGraph` entry, then seeded with fixed
        /// synthetic-chapter citations. Chosen proof edges commit per written
        /// chapter; `buildStack` probes both sets in its admissibility check.
        /// Export-loop state like `cachedProofStacks` — single-threaded.
        TheoremUsageGraph exportTheoremUsage;

        /// @brief Theorem whose chapter the export loop is currently
        ///        building (global-theorem-list string form).
        ///
        /// @details
        /// Set at the top of each `generateRawProofGraph` loop iteration and
        /// cleared after the iteration's chapter writes. Empty string means
        /// the cross-chapter admissibility check is DISABLED — the defined
        /// state for `findEnds` (debug chapters) and direct `buildStack`
        /// unit-test callers, which keep the legacy chapter-local behavior.
        std::string exportCurrentChapterTheorem;

        /// The load-time compiled forms of the batch's external theorems
        /// (the exact strings `prove2` broadcast after
        /// `StructuralCompiler::compileLoadedTheorem`), followed by every installed
        /// spelling that is none of them (`broadcastTheorems`' return: the
        /// rule of the compact an external compiled to, whose premise order
        /// is the registry entry's). Exported post-run to
        /// `precompiled_external_theorems.txt` so the processed graph's
        /// external registry carries every spelling a chapter can cite for
        /// a base-form external — chapter citations use the run's compiled
        /// names, which the verifier's origin check matches only textually.
        std::vector<std::string> precompiledExternalsExport;

        // OR pairs from head switch: (existence compiled, companion compiled)
        std::vector<std::pair<std::string, std::string>> orPairsFromHeadSwitch;



        /// @brief Theorem rows already scanned by the in-run OR seam, keyed
        /// by full theorem string.
        ///
        /// @details
        /// `constructOrTheoremsInRun` walks `globalTheoremList` once per
        /// iteration and must not rescan rows: membership here marks a row
        /// as consumed by the scan regardless of what the scan did with it.
        /// Keyed by string, not by list index — `revertVacuousGlobalTheorems`
        /// erases rows in place, and an index cursor would silently skip the
        /// rows that slid into the erased positions. Never cleared during a
        /// batch; touched only on the single-threaded phase-4 barrier seam.
        ///
        /// @see `constructOrTheoremsInRun` — sole reader/writer.
        std::unordered_set<std::string> orInRunScannedRows;

        /// @brief Canonical or-pair ledger shared by BOTH construction
        /// seams: sorted `(min, max)` implication pair → the constructed
        /// or-theorem string.
        ///
        /// @details
        /// Mirror pairs `(x, y)` and `(y, x)` describe one disjunction, but
        /// their element orders differ, so the or-operator registry treats
        /// them as distinct entries — constructing both double-mints
        /// `or<N>` (the mandatory-canonical-dedup constraint from the A16
        /// Phase 2 plan). Membership here is the single cross-seam gate:
        /// the in-run seam skips a pair whose mirror was already built, and
        /// the export seam recovers the stored string for its return
        /// vector + subsumption bookkeeping without reconstructing (a
        /// reconstruction from the OTHER side would mint the mirrored
        /// operator). Single-threaded access on the phase-4 barrier and
        /// post-run seams only.
        ///
        /// @see `constructOrTheoremsInRun` / `constructOrTheoremsFromPairs`.
        std::map<std::pair<std::string, std::string>, std::string> orBuiltByPair;

        /// @brief Head-switched companions of the or theorems registered by
        /// the in-run seam.
        ///
        /// @details
        /// An in-run or theorem rests on its source theorem alone; its row
        /// names the head-switched companion only as the second parent
        /// reference. A later proof of that companion is subsumed by the or
        /// theorem and may rest on it, so registering it would make the two
        /// chapters cite each other. `updateGlobalSingleChapter` and
        /// `updateGlobal` therefore neither register nor broadcast a theorem
        /// listed here, and the companion's own logic blocks are retired when
        /// it is listed (`retireSubsumedCompanion`). Written by
        /// `constructOrTheoremsInRun` on the
        /// single-threaded phase-4 barrier seam, read by the single-threaded
        /// registration drains.
        ///
        /// @see `constructOrTheoremsInRun`, `updateGlobalSingleChapter`,
        ///      `updateGlobal`.
        std::unordered_set<std::string> orInRunCompanions;





        /// @brief Theorem rows already scanned by the in-run pre-split
        /// merge seam, keyed by full theorem string.
        ///
        /// @details
        /// `constructOrEliminationInRun` walks `globalTheoremList` once per
        /// iteration; membership here marks a row as consumed by the pair
        /// scan regardless of the scan's verdict. String-keyed for the same
        /// reason as `orInRunScannedRows`: `revertVacuousGlobalTheorems`
        /// erases rows in place, so an index cursor would silently skip the
        /// rows that slid into the erased positions. Never cleared during a
        /// batch; touched only on the single-threaded phase-4 barrier seam.
        ///
        /// @see `constructOrEliminationInRun` — sole reader/writer.
        std::unordered_set<std::string> orElimInRunScannedRows;

        /// @brief Guard-variant candidate index: the common part of a
        /// variant row → every (row, guard premise) filed under it.
        ///
        /// @details
        /// The common part is the premise chain minus its innermost link,
        /// '\x01'-joined, then '\x02', then the head — a byte-level key,
        /// sound under the pre-split authoring convention (the guard
        /// premise is the INNERMOST premise and binder-free, so the two
        /// variants of one pre-split share everything else byte-for-byte).
        /// Two entries under one key with different guards form a merge
        /// candidate pair. Grows monotonically; entries are never removed
        /// (the pair ledger and the append door gate re-attempts).
        /// Single-threaded phase-4 seam access only.
        ///
        /// @see `constructOrEliminationInRun` — sole reader/writer.
        std::map<std::string, std::vector<std::pair<std::string, std::string>>> orElimGuardIndex;

        /// @brief Candidate pairs awaiting their or-theorem license:
        /// (variantA, guardA, variantB, guardB), insertion-ordered.
        ///
        /// @details
        /// A pair forms exactly once — when the second variant is scanned —
        /// but its licensing or theorem may mint on a LATER iteration's
        /// drain (in-run or construction runs in the same window, earlier).
        /// Unresolved pairs therefore park here and are re-probed at every
        /// seam invocation, in insertion order (deterministic). A pair
        /// leaves the vector only by merging or by the append door's
        /// string dedup; a licenseless pair parks for the whole batch
        /// (defined non-action, the approved silent-refusal contract).
        /// Single-threaded phase-4 seam access only.
        ///
        /// @see `constructOrEliminationInRun` — sole reader/writer.
        std::vector<std::array<std::string, 4>> orElimPendingPairs;

        /// @brief What the in-run pre-split merge seam's last license probe
        /// read: the row texts at its start and the registry's entry count.
        ///
        /// @details
        /// `constructOrEliminationInRun` skips its probe loop while no pair
        /// is filed, no row text outside the record appears and the
        /// registry's entry count is unchanged: every parked pair was
        /// probed against those rows and that registry and found no
        /// license (D-685). Never cleared during a
        /// batch; single-threaded phase-4 seam access only.
        ///
        /// @see `constructOrEliminationInRun` — sole reader/writer.
        OrEliminationProbeRecord orElimProbeRecord;

        /// @brief Merge-pair ledger: sorted (variant, variant) pair → the
        /// merged theorem string.
        ///
        /// @details
        /// Records every pair the seam has merged — or refused through the
        /// append door's string dedup — so a pair is attempted at most once
        /// per batch. Mirrors `orBuiltByPair`'s discipline. Single-threaded
        /// phase-4 seam access only.
        ///
        /// @see `constructOrEliminationInRun`.
        std::map<std::pair<std::string, std::string>, std::string> orElimBuiltByPair;

        /// @brief Or-theorem citation ledger: merged theorem → the or
        /// theorem that licensed its merge.
        ///
        /// @details
        /// `globalTheoremList` rows carry only two auxiliary slots — the
        /// merge row's aux2/aux3 cite the two variants — so the third
        /// citation an `or elimination` chapter row must emit lives here.
        /// Written by the seam when a merge lands; read by
        /// `generateRawProofGraph`'s or-elimination branch, which asserts
        /// on a miss (a registered merge without its recorded license is a
        /// seam bug, never a skippable state). Single-threaded access
        /// (phase-4 seam + the export seam).
        ///
        /// @see `constructOrEliminationInRun` / `generateRawProofGraph`.
        std::map<std::string, std::string> orElimCitedOrByMerged;

        /// @brief Deterministic non-doomed Phase 2 firing work of each block in
        ///        the previous burst, used for LPT dispatch ordering only.
        std::unordered_map<const Memory*, int64_t> lastBurstWorkByBlock;



















        mutable std::mutex dependenciesMutex;  // protects globalDependencies
        mutable std::mutex theoremListMutex;   // protects globalTheoremList + globalTheoremStrings
        mutable std::mutex inductionMemoryBlocksMutex;   // protects inductionMemoryBlocks
        mutable std::mutex pendingTwinDeactivationsMutex;   // protects pendingTwinDeactivations
        mutable std::mutex pendingSubtreeDeactivationsMutex; // protects pendingSubtreeDeactivations
        mutable std::mutex updateGlobalMutex;
        mutable std::mutex updateGlobalSingleChapterMutex;
        mutable std::mutex deferredAncestorAdmissionsMutex;  // protects deferredAncestorAdmissions

public:


        /// @brief Construct the prover for a named anchor batch.
        /// @details Loads `Config<anchorID>.json` via
        /// `ce::modifyCoreExpressionMap`, builds `anchorInfo` via
        /// `ce::initAnchor`, seeds the operator/variable counters from
        /// `ProverParameters`, and pre-populates `coreExpressionMap`.
        /// Body in `prover.cpp`. Construction does not run the pipeline.
        /// @param anchorID Short anchor name (e.g. `"Peano"`, `"Gauss"`,
        ///                 `"IncubatorPeano"`).
        /// @param glBinaryFile Optional per-batch `GL_binary_<Tag>.json` whose
        ///        entries and counters seed the compiled registry before the
        ///        core map is compiled (cross-batch persistent naming; the
        ///        batch driver passes the file Python seeded from
        ///        `GL_binary_shared.json`). Absent — every unit test — the
        ///        constructor reads no file and compiles from the config
        ///        alone; a test that needs a binary writes its own under
        ///        `std::filesystem::temp_directory_path()` and passes it.
        /// @param precompiledDefinitions Optional recorded compile of the same
        ///        configuration (`PrecompiledDefinitions`), installed instead
        ///        of compiling the configured definitions again; exclusive
        ///        with @p glBinaryFile. The batch driver never passes one; the
        ///        unit-test fixture records the first compile of each
        ///        configuration and passes it to later fixtures.
        Prover(
            std::string anchorID,
            std::optional<std::filesystem::path> glBinaryFile = std::nullopt,
            const PrecompiledDefinitions* precompiledDefinitions = nullptr);

        /// @brief Destroy the prover and ensure no dangling parked-grid valve
        ///        remains registered on `gl::ramBudget()`.
        ///
        /// @details
        /// Clears the process-global pressure valve if `parkedGridValveInstalled`
        /// is still true (for example during stack unwinding before
        /// `setCompressionMode(false)` runs), preventing use-after-free on this
        /// `Prover`'s `permanentBodies` vector. On normal non-unwinding
        /// destruction, asserts `std::uncaught_exceptions() > 0` so unbalanced
        /// `setCompressionMode(true)` calls fail immediately (Rule 19).
        ///
        /// @return No value.
        /// @invariant After destruction, `gl::ramBudget()` holds no callback
        ///            capturing `this`.
        /// @see setCompressionMode, installParkedGridPressureValve.
        ~Prover();
private:



















        // Key: (elements vector / splitNK, category). The category is part of
        // the key so two structurally identical bodies in different categories
        // (e.g. an implication with elements [E1,E2] and an existence with the
        // same elements) allocate distinct names. Pre–approach-A (D-54) only
        // main batches contributed to GL_binary_shared.json, so a cross-category
        // elements collision between incubator and main could not enter the
        // shared registry. Once every batch (including incubator) merges into
        // shared, the category had to become part of this key — otherwise the
        // next batch's loadGlBinary would register an incubator-allocated
        // implication under elements E, and the next batch's compiler would
        // reuse that name for its own existence-shape expression with the same
        // elements, attaching an implication category to a body that should be
        // existential. See D-60 and
        // G-42.
        DefinitionExpansion definitionExpansion{this->definitions.configurations(), this->definitions.entries()};
        CompilationReuse compilationReuse{definitions};
        StructuralCompiler structuralCompiler{definitions, compilationReuse, definitionExpansion,
            orRuleCompiler, existenceRuleCompiler, supportingRuleCompiler, integrationRuleCompiler};
        ScopeTypeResolver scopeTypes{definitions, structuralCompiler, canonicalizer, anchorInfo};
        OrRuleCompiler orRuleCompiler{definitions, compilationReuse, structuralCompiler,
            supportingRuleCompiler};
        ExistenceRuleCompiler existenceRuleCompiler{definitions, structuralCompiler};
        SupportingRuleCompiler supportingRuleCompiler{definitions, structuralCompiler};
        IntegrationRuleCompiler integrationRuleCompiler{definitions, structuralCompiler, integrationBuilder};
        CompilationPersistence compilationPersistence{definitions, compilationReuse, anchorID_};







        // New kernels — the three-phase elementary step driven directly by
        // proveKernel's barriered sweeps (phase 1 for all LBs -> phase 2 for all
        // -> phase 3 for all), plus the per-executor hashburst unit performElem2.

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
        void performElemPhase1(Memory& body, unsigned coreId, bool manageClaim = true);





        /// @brief Hard ceiling on the number of phase-2 parts one LB may carry.
        ///
        /// @details
        /// The one split dimension is the expression/bucket split: a straggler
        /// runs at `logicalCores` buckets (the machine core count). This ceiling
        /// bounds that fan-out, and it is large enough that hitting it means a
        /// machine with more cores than the constant — deliberately raise it then,
        /// never cap the split silently.
        ///
        /// It bounds two things, both loudly (Rule 19): the entry check that
        /// `logicalCores` fits, and the per-LB check in the finalize that the
        /// pass's part count fits. The finalize's parts array itself is a reused
        /// per-worker heap buffer sized to the LB's actual part count, not to this
        /// constant — a stack array at this size would overflow the thread stack.
        ///
        /// @invariant `logicalCores <= kMaxSplitParts`, asserted at `proveKernel`
        ///            entry before any phase-2 pass.
        /// @invariant An LB's total part count in one pass never exceeds this,
        ///            asserted per LB in the finalize.
        /// @see `performElemPhase2` — the parts-array consumer.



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
        /// (D-816): when phase 1 registered
        /// it, this phase binds no exclusion and runs neither standard
        /// processing nor the revivals (joint-parked premises, output-parked
        /// instructions); when this phase's standard processing registers it,
        /// that call returns after the contradiction sweep and the revivals
        /// and the excluded branches' wipe check are skipped. The maintenance
        /// steps and the EXIT dump run in every case.
        ///
        /// @param body        The LB being stepped.
        /// @param coreId      Worker core id (routes `standardProcessing`).
        /// @param manageClaim True to acquire and release `stewardClaim`; false when
        ///                    the caller holds `WorkerOwned` across fused phases.
        /// @return (void)
        /// @see `performElemPhase1`, `performElemPhase2` — the other phases.
        /// @see `Memory::contradictionRegistered`.
        void performElemPhase3(Memory& body, unsigned coreId, bool manageClaim = true);

        /// @brief Adopt the discover templates the workers finished in this
        ///        burst's sweep into the batch store and log the adoption
        ///        (D-1110).
        ///
        /// @details
        /// The seam of `executeFusedBurst`, right after the sweep's pool returned and the
        /// steward's phase window closed: the main thread is alone, the slot
        /// memos hold what the workers built, and no block's statement drain
        /// runs. Calls `DiscoveryTemplateStore::adopt` (which asserts the seam)
        /// and writes one `[DISCOVERY-TEMPLATES]` line to the run diagnostics:
        /// the templates adopted, the batch store's template count and arena
        /// blocks, the blocks the slot memos held before they were emptied,
        /// the registry generation of the batch store and its drops so far.
        ///
        /// @return Nothing.
        /// @see DiscoveryTemplateStore::adopt, executeFusedBurst.
        void adoptDiscoveryTemplates();

        /// @brief Tie the batch store of discover templates to the registry's
        ///        current generation before a burst's sweep
        ///        (D-1110).
        ///
        /// @details
        /// The seam of both burst executors before their sweep, after the
        /// burst's compile seams (`proveKernel`'s reduced-OR closure, the
        /// barrier's drains): the main thread is alone and the slot memos are
        /// empty. Calls `DiscoveryTemplateStore::alignGeneration` with
        /// `CompiledDefinitionRegistry::discoverWalkGeneration`, which empties
        /// the batch store when a seam moved the generation since its
        /// templates were built.
        ///
        /// @return Nothing.
        /// @see DiscoveryTemplateStore::alignGeneration, adoptDiscoveryTemplates,
        ///      executeFusedBurst.
        void alignDiscoveryTemplates();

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
        void runSingleBlockBurst(Memory& body, unsigned slot,
                                 int64_t& phase1Nanoseconds,
                                 int64_t& fireNanoseconds,
                                 int64_t& finalizeNanoseconds,
                                 int64_t& phase3Nanoseconds,
                                 int64_t& workOut, bool& doomedOut);



        // Parallel kernel
        void proveKernel(const std::vector<Memory*>& bodies);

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
        void executeFusedBurst(const std::vector<Memory*>& active, unsigned workers,
            double& phase1Seconds, double& phase2Seconds, double& phase3Seconds,
            std::chrono::steady_clock::time_point& phase2StartedOut
#if RT_MEASUREMENT
            , std::vector<int64_t>& trapPh1Ns, std::vector<int64_t>& trapPh2Ns,
            std::vector<int64_t>& trapFinNs, std::vector<int64_t>& trapPh3Ns,
            std::vector<int64_t>& trapWork
#endif
            , const std::vector<Memory*>* skipped = nullptr
        );

public:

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
        Memory::QuiescentPhase3Stamp captureQuiescentPhase3Stamp(const Memory& body) const;

        /// @brief Completed proof iterations and a requested between-iteration compression.
        struct ProofProgress {
            int completedIterations = 0;
            bool compressionRequested = false;
        };

        /// @brief Run complete proof iterations, optionally yielding at a compression seam.
        /// @details Every returned iteration includes its barrier and deactivation sweep.
        /// The steward is stopped before return. Resumption keeps the batch burst counter
        /// and supplies the next diagnostic iteration index; auxiliary proof runs do not yield.
        /// @param numberIterations Number of remaining iterations, nonnegative.
        /// @param bodies Logical blocks participating in this proof run.
        /// @param compressionReady Optional normal-batch predicate tested after each iteration;
        ///        true stops the call after that iteration, for a compression seam, an
        ///        equivalence merge or both (`analyzeExpressions`).
        /// @param startingIteration Diagnostic index of the first iteration in this call.
        /// @param totalStageIterations Total iterations in the enclosing proof stage, or `-1`
        ///        when this call is self-contained (`startingIteration + numberIterations`).
        /// @return Completed iteration count and whether compression requested the return.
        /// @invariant No partial iteration or live steward escapes the call.
        ProofProgress prove(int numberIterations, const std::vector<Memory*>& bodies,
            const std::function<bool()>& compressionReady = {}, int startingIteration = 0,
            int totalStageIterations = -1);
private:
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
        /// `proofBurstNumber - stratumActivationBurst` (total bursts spent parked)
        /// so `InductionUsefulness` measures its active burst age accurately. Logs
        /// `[STRATUM]` to `diagnosticsLog()` and `std::cout`.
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
        bool maybeAdvanceStratum(const std::vector<Memory*>& bodies, int completedBurst,
            int remainingBurstsAfterThis = -1);




















        // Set by every deactivateUnnecessary walk that reaches its end;
        // settled by ONE deactivateRecursively sweep in ProofBarrier::finish
        // after MemorySteward::quiesce() and before discharging allActive
        // (D-451). OrTheoremBuilder::constructOrTheoremsInRun runs inside
        // ProofBarrier::finish's Phase-4 drain (and standalone in unit tests)
        // and settles its own companion retirements when it retires one.
        bool deactivationSweepOwed = false;

public:


















        using CompressionStep = std::function<std::vector<std::string>(const std::vector<std::string>&)>;
        /// @brief Run the standard conjecture batch with optional intermittent compression.
        /// @details Warm-up and main stages resume their exact remaining iterations.
        /// Pool snapshots preserve published rows and exclude the existing non-pool tiers.
        /// @param theorems Generated or supplied conjectures for this batch.
        /// @param provedTheorems Inputs proved by earlier batches.
        /// @param externalTheorems External input lemmas.
        /// @param suppliedConjectures The batch's supplied conjectures (the
        ///        rows of its `external_conjectures_file`, spelled as
        ///        @p theorems spells them), which the conjecture filter's
        ///        fewer-premise test never drops (`runCeFilterOnly`).
        /// @param compressionStep Optional existing compressor operation supplied by the driver.
        /// @return Nothing; proof results and the final compression context remain available.
        void analyzeExpressions(const std::vector<std::string>& theorems,
            const std::vector<std::string>& provedTheorems,
            const std::vector<std::string>& externalTheorems,
            const std::vector<std::string>& suppliedConjectures,
            const CompressionStep& compressionStep = {});

        /// @brief Find and mark the single-valued relation slots of the
        ///        batch's configured definitions
        ///        (D-891).
        ///
        /// @details Runs every uniqueness probe of the batch
        /// (`uniquenessProbes`, `runUniquenessProbes`, `kUniquenessProbeBursts`
        /// bursts; the probe blocks read no theorem source) and records each
        /// slot found single-valued on its
        /// definition's entity (`CompiledDefinitionRegistry::
        /// recordSingleValuedSlot`). `analyzeExpressions` calls it at the
        /// batch's start in a batch with weak induction, before the
        /// counterexample filter and the grid; the admission of the weak step
        /// block's value witnesses reads the marks. One line
        /// `Uniqueness probe: N relation slots, M single-valued: <name>:<slot>
        /// ..., seconds T.` goes to the run log, slots counted from 1.
        /// @return The number of slots marked.
        /// @invariant Single-threaded seam before any burst of the batch;
        ///            compression mode is off on entry and on exit.
        /// @see uniquenessProbes, runUniquenessProbes,
        ///      LogicalEntity::singleValuedSlots.
        int markSingleValuedSlots();

        /// @brief Observation of the batch's compression scheduling and wall time.
        struct CompressionStatus {
            int proofBursts;
            size_t threshold;
            double seconds;
            uint32_t count;
        };
        /// @brief Read the current compression context for reporting.
        /// @details Timing is observation-only; only theorem counts schedule compression.
        /// @return Batch burst count, next threshold, intermediate compression time and count.
        CompressionStatus compressionStatus() const {
            return {proofBurstNumber, compressionThresholdValue,
                intermittentCompressionSeconds, intermittentCompressionCount};
        }
        /// @brief Exclude a previously compressed-out input from the final pool.
        /// @details The shared source keeps the permanent retirement catalog.
        /// @param theorem Expanded input spelling.
        /// @return Whether an earlier compression retired this input.
        bool inputWasCompressedOut(const std::string& theorem) const {
            return theoremStore.inputRetired(StrSpan(theorem));
        }

        // Wall seconds of the start-up stages of the last `analyzeExpressions`
        // call before the prover run: the deload purge and extent reopen, the
        // uniqueness probe (`markSingleValuedSlots`, 0 in a batch without weak
        // induction), the counterexample filter, and the batch preparation
        // (`prepareBatch`). `run_modes.cpp · fullRun` records them as frame
        // stages beside `native.prover` (D-533).
        struct StartupTimings {
            double extentPurgeSeconds = 0.0;
            double uniquenessProbeSeconds = 0.0;
            double ceFilterSeconds = 0.0;
            double batchPreparationSeconds = 0.0;
        } startupTimings;

        /// @brief The merge step a batch with the equivalence round hands the
        ///        prover: given the open conjectures and the rows the session
        ///        published so far, the rows to retire through the merge rules
        ///        the session's proofs completed, each as (row, reason, cited)
        ///        (D-770; `run_modes::equivalenceMergeSteps`
        ///        builds it on `conj::Conjecturer::sessionMerge`).
        using EquivalenceMergeStep = std::function<std::vector<std::tuple<std::string, std::string, std::string>>(
            const std::vector<std::string>&, const std::vector<std::string>&)>;

        /// @brief The rule check of the equivalence merge: given the rows the
        ///        session published so far, the indices of the members that
        ///        are merge rules, ascending (`conj::Conjecturer::mergeRuleMembers`
        ///        over the round's and the session's proved rows).
        using EquivalenceRuleCheck = std::function<std::vector<std::size_t>(const std::vector<std::string>&)>;

        /// @brief Name the batch's protected conjectures.
        /// @details A protected conjecture is a goal the batch must keep until
        /// it is proved: the round's lemma rows in an equivalence round, the
        /// bridges the round left in a batch's main run
        /// (D-770). It leaves before its proof only by a
        /// counterexample or by the forced test of the conjecture filter
        /// (D-765): the never-fired rule never sees it, the check blocks'
        /// other verdicts and the fewer-premise test keep it
        /// (`runCeFilterOnly`), and neither pass 2 nor the equivalence merge
        /// retires it while it is open (`runIntermittentConjectureFilter`,
        /// `runIntermittentEquivalenceMerge`). Call before
        /// `analyzeExpressions` or `runCeFilterOnly`.
        /// @param rows The protected rows, spelled as the batch's conjectures.
        /// @return No value.
        void setProtectedConjectures(const std::vector<std::string>& rows);

        /// @brief Name the batch's bridges that are no conjecture of it: the
        ///        lemmas the equivalence merge added only as bridges.
        /// @details Such a lemma is proved without broadcast, for the merge
        /// alone (D-770): `analyzeExpressions` hands its
        /// registered and full-bind spellings, and those of its head-switched
        /// mirror, to `TheoremPublisher::bridgeOnlyConjectures` before the
        /// grid build (`recordSurvivorSpellings`), so a single-chapter proof,
        /// a direct proof at the grid build included, lands in the
        /// proved-not-broadcast tier, an induction proof only closes its goal,
        /// and the pre-split merge never takes it as a guard variant. A bridge that is also a
        /// conjecture of the batch is proved and broadcast as usual. Each row
        /// must be a protected conjecture (asserted by `analyzeExpressions`).
        /// Call before `analyzeExpressions`.
        /// @param rows The lemmas added only as bridges, spelled as the
        ///        batch's conjectures.
        /// @return No value.
        void setBridgeOnlyConjectures(const std::vector<std::string>& rows);

        /// @brief The bridge-only lemmas the session proved, each once,
        ///        sorted: its proved-not-broadcast rows that are bridge-only
        ///        spellings and the bridge-only lemmas an induction proved
        ///        (D-770).
        /// @details `run_modes::fullRun` appends them, after the batch's
        /// vacuity certificate, to the batch's `compressed_out_theorems.txt`:
        /// a later batch's lookup of earlier lemmas reads them, and the check
        /// of the supplied laws (`commutative_laws.assert_laws_proved`) reads
        /// the whole file; no later batch loads them as rules.
        /// @return The proved bridge-only lemmas.
        std::vector<std::string> provedBridgeOnlyRows();

        /// @brief Hand the prover the equivalence merge of a batch's main run.
        /// @details With both set, `analyzeExpressions` asks @p rules after
        /// every burst (`equivalenceMergeDue`); when a merge rule is new, a
        /// proof completed it: the prove loop stops after that burst and
        /// `runIntermittentEquivalenceMerge` runs with @p step. The rules the
        /// merge before the run applied, @p rules over no session row, are
        /// known from the start. The merge is bound to proof events, not to
        /// compression seams. Without them nothing merges during the run.
        /// @param rules The rule check (`EquivalenceRuleCheck`).
        /// @param step The merge step (`EquivalenceMergeStep`).
        /// @return No value.
        /// @invariant Both are callable (asserted).
        void setEquivalenceMerge(EquivalenceRuleCheck rules, EquivalenceMergeStep step);

        /// @brief The rows a merge counts as proved: every published row
        ///        except the `proved not broadcast` tier (I-198), and the
        ///        bridge-only lemmas the session proved without broadcast
        ///        (`provedBridgeOnlyRows`), sorted and unique.
        /// @details The spelling the round's theorems file has
        /// (`run_modes::writeRoundTheorems`); read under the theorem-list lock.
        /// @return The proved rows.
        std::vector<std::string> publishedProvedRows();

        /// @brief The equivalence merge after a proof event: retire the open
        ///        conjectures a merge rule the session completed makes twins
        ///        of a kept row (D-770).
        ///
        /// @details
        /// The open conjectures (`TheoremPublisher::conjectureOpen`) other than
        /// the protected and the supplied ones (a supplied row is never
        /// merged, as before the run) and the session's proved rows
        /// (`publishedProvedRows`) go to the merge step, which names the rows
        /// to retire (`conj::Conjecturer::sessionMerge`). A row whose goal block
        /// also holds an open conjecture with the negated head that is not
        /// retired as well stays open: retiring would settle that sibling as
        /// disproved through the shared inbox (D-279), as pass 2 guards it. The
        /// others retire through `TheoremPublisher::retireUselessConjecture`,
        /// each with one `[CONJ-MERGE] batch=<tag> <point> reason=<twin
        /// kept=<row> | lemma class=<class>> <row>` line in the run
        /// diagnostics log; the owed prune is settled at once; one
        /// `[CONJ-MERGE] <point>` summary line goes to the run log.
        ///
        /// @param registered The batch's conjectures as the grid registered
        ///        them, each once, in registration order.
        /// @param point The merge's place in the batch for the logs
        ///        (`proof=<k>`, the k-th merge); not empty.
        /// @return The number of retired conjectures.
        /// @invariant Runs single-threaded between `prove` calls of a main
        ///            batch with a merge step: no steward, no compression
        ///            mode, no owed sweep on entry or exit; every row the step
        ///            names is an open conjecture neither protected nor
        ///            supplied (asserted).
        /// @see setEquivalenceMerge, runIntermittentConjectureFilter.
        std::size_t runIntermittentEquivalenceMerge(const std::vector<std::string>& registered,
                                                    const std::string& point);
private:
        /// @brief Record the spellings the grid and the publisher give the
        ///        batch's protected, supplied and bridge-only survivors
        ///        (D-770).
        ///
        /// @details
        /// `analyzeExpressions` calls it after compiling the survivors and
        /// before the grid build, whose direct proofs already consult the
        /// publisher. A survivor's registered spelling is
        /// `ProofGridBuilder::canonicalConjecture` of its compiled form, the
        /// spelling the grid registers. `protectedRegistered_` and
        /// `suppliedRegistered_` receive the registered spellings of the
        /// flagged survivors. `TheoremPublisher::bridgeOnlyConjectures`
        /// receives, for every bridge-only survivor and for its head-switched
        /// mirror (whose proof would build the same or theorem), the compiled,
        /// the registered and the full-bind spelling, so every route that
        /// publishes its proof recognises it; the publisher's bridge-only
        /// induction record starts empty.
        ///
        /// @param survivors The survivors of the conjecture filter, compiled.
        /// @param protectedRows Per survivor, whether it is protected.
        /// @param suppliedRows Per survivor, whether it is supplied.
        /// @param bridgeOnlyRows Per survivor, whether it was added only as a
        ///        bridge; each such survivor is protected (asserted).
        /// @return No value.
        /// @invariant The three flag vectors have one entry per survivor
        ///            (asserted).
        /// @see analyzeExpressions, setBridgeOnlyConjectures,
        ///      TheoremPublisher::publishDirectProof.
        void recordSurvivorSpellings(const std::vector<std::string>& survivors,
            const std::vector<bool>& protectedRows, const std::vector<bool>& suppliedRows,
            const std::vector<bool>& bridgeOnlyRows);

        /// @brief Whether the session's proofs completed a merge rule since
        ///        the last check (D-770).
        ///
        /// @details
        /// Asks the rule check (`setEquivalenceMerge`) over the rows a merge
        /// counts as proved (`publishedProvedRows`) on every call, with no
        /// shortcut on an unchanged list: a bridge-only lemma an induction
        /// proved, or a tier row upgraded in place, proves a member without
        /// growing the published list. A rule is new when it is not in
        /// @p knownRules; @p knownRules becomes the rules found.
        ///
        /// @param knownRules The rules known so far, ascending; replaced by
        ///        the rules found.
        /// @return Whether a rule outside @p knownRules was found.
        /// @invariant The rule check is set (asserted); the time it takes is
        ///            added to `equivalenceRuleCheckSeconds`.
        /// @see analyzeExpressions, runIntermittentEquivalenceMerge.
        bool equivalenceMergeDue(std::vector<std::size_t>& knownRules);

        /// @brief The rows that are not protected, in order.
        /// @details The never-fired rule judges only these
        /// (`runCeFilterOnly`, D-770).
        /// @param rows The rows to sift.
        /// @return The rows of @p rows outside `protectedConjectures_`.
        /// @see rejoinProtectedRows.
        std::vector<std::string> unprotectedRows(const std::vector<std::string>& rows) const;

        /// @brief Put the protected rows back beside the rows a filter kept.
        /// @details The order of @p before is kept: a row stays when it is
        /// protected or when @p kept holds it (`runCeFilterOnly`,
        /// D-770).
        /// @param before The rows before the filter ran on their unprotected part.
        /// @param kept The unprotected rows the filter kept.
        /// @return The rows of @p before that are protected or kept.
        /// @see unprotectedRows.
        std::vector<std::string> rejoinProtectedRows(const std::vector<std::string>& before,
            const std::vector<std::string>& kept) const;

        /// @brief The protected rows a counterexample refuted.
        /// @details The protected rows of @p theorems that @p survivors lacks,
        /// in the order of @p theorems; `runCeFilterOnly` logs each as
        /// `[CONJ-BRIDGE] batch=<tag> refuted <row>` (D-770).
        /// @param theorems The batch's conjectures.
        /// @param survivors The rows the counterexample filter kept.
        /// @return The refuted protected rows.
        /// @see runCeFilterOnly.
        std::vector<std::string> refutedProtectedRows(const std::vector<std::string>& theorems,
            const std::vector<std::string>& survivors) const;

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
        /// `provedBridgeOnlyRows()`, so a bridge-only row can never directly
        /// retire a broadcastable open conjecture (I-198, I-391) — places
        /// `suppliedRegistered_` rows into `symSpared`, constructs a
        /// `SubsumptionDemandContext` preserving D-716 input-slot admission
        /// demands on implication-based subsumption and cross-bucket weakening,
        /// runs `dropSubsumedConjectures`, guards every retirement through
        /// `keepNegatedSiblingsOpen` against @p openAll, retires accepted rows
        /// with `TheoremPublisher::retireUselessConjecture`, and logs each
        /// retirement to `diagnosticsLog()` with @p logPrefix.
        /// @param rules Current broadcast proved/external theorem pool plus anchor bridges.
        /// @param openAll Every open conjecture at the seam, protected included.
        /// @param open Unprotected open conjectures eligible for retirement.
        /// @param logPrefix Seam label appended to `[CONJ-FILTER] batch=<tag>`.
        /// @return Number of open conjectures retired.
        /// @invariant Returns `0` immediately when @p open is empty; every
        ///            retired row lies in @p open (asserted via
        ///            `keepNegatedSiblingsOpen`); no row in
        ///            `provedBridgeOnlyRows()` enters `candidates`, `symSpared`,
        ///            or `provedSubsumers`.
        /// @see runIntermittentConjectureFilter, dropSubsumedConjectures,
        ///      extractDomainTypingRules, SubsumptionDemandContext,
        ///      keepNegatedSiblingsOpen.
        std::size_t retireSubsumedOpenConjectures(
            const std::vector<std::string>& rules,
            const std::vector<std::string>& openAll,
            const std::vector<std::string>& open,
            const std::string& logPrefix);

        // The batch's protected conjectures (`setProtectedConjectures`), and
        // their registered spellings (`recordSurvivorSpellings`).
        std::unordered_set<std::string> protectedConjectures_;
        std::unordered_set<std::string> protectedRegistered_;
        // The registered spellings of the batch's supplied conjectures
        // (`recordSurvivorSpellings`); the merge during the run never offers
        // them to its step.
        std::unordered_set<std::string> suppliedRegistered_;
        // The protected conjectures added only as bridges
        // (`setBridgeOnlyConjectures`), spelled as the batch's conjectures.
        std::unordered_set<std::string> bridgeOnlyConjectures_;
        // Cached counterexample fact files loaded by `runCeFilterOnly` for
        // converse-refutation strictness checks in Pass 2 subsumption sweeps.
        std::vector<std::vector<std::string>> ceFactFiles_;
        // The equivalence merge (`setEquivalenceMerge`) and its totals over
        // the batch: merges run, wall seconds (part of the prover's time),
        // retired conjectures, and the rule checks after the bursts with
        // their wall seconds (part of the prover's time too).
        EquivalenceRuleCheck equivalenceRuleCheck_;
        EquivalenceMergeStep equivalenceMergeStep_;
        std::size_t intermittentEquivalenceMerges = 0;
        double intermittentEquivalenceMergeSeconds = 0.0;
        std::size_t intermittentEquivalenceRetired = 0;
        std::size_t equivalenceRuleChecks = 0;
        double equivalenceRuleCheckSeconds = 0.0;


public:

        // CE-filter-only entry point — runs the counterexample filter on the
        // supplied theorem list and writes `filtered_conjectures.txt`. Used by
        // `run_modes::ceOnlyRun` (`--ce-only <Tag>`) for the fast iteration
        // loop: conjecturer + CE filter, skipping the main prover.
        // Honours `parameters.skip_ce_filter` exactly as `analyzeExpressions`
        // does — a `skip_ce_filter=true` config produces no output and prints
        // a warning. When `parameters.mirror_refutation` is on, loads
        // `mirror_pairs.txt` from the counterexample filter's folder
        // (`loadMirrorPartners`) into `mirrorPartnerMap` before the
        // per-fact-file loop so every pass can flip the mirrors of CE-refuted
        // conjectures.
        // Idempotent; safe to invoke multiple times.
        /// @brief Run the counterexample filter, the never-fired rule and the
        /// conjecture filter on a batch's conjectures and save the survivors.
        ///
        /// @details After the counterexample passes and the never-fired rule,
        /// a batch whose `redundancy_filter_hash_bursts` is positive runs the
        /// conjecture filter (`filterRedundantConjectures`,
        /// D-757). Its test that every premise is needed comes first
        /// (`runUnneededPremiseTest`, D-987): a
        /// conjecture that the fact join confirms without one of its
        /// premises goes. Then the earlier batches' proved and
        /// external theorems, precompiled as the compression pool holds them,
        /// and the batch's anchor bridges among @p theorems are the rules of
        /// check blocks that drop redundant, forced
        /// (D-765) and self-cancelling conjectures.
        /// Its fewer-premise test then drops every survivor that another
        /// survivor with fewer premises and the same conclusion, or of which
        /// it is a constant instance, subsumes (`dropSubsumedConjectures`,
        /// D-766, D-988). Neither the first nor the
        /// last test drops a row of @p suppliedConjectures or a protected
        /// row, and an anchor bridge takes no part in them (no premise after
        /// its anchor).
        /// Each dropped conjecture goes to the run diagnostics log with its
        /// reason (`[CONJ-FILTER]`). `filtered_conjectures.txt` holds the
        /// survivors of all of them.
        /// @param theorems The batch's conjectures (raw MPL).
        /// @param provedTheorems The earlier batches' proved theorems.
        /// @param externalTheorems The batch's external theorems.
        /// @param suppliedConjectures The batch's supplied conjectures (the
        ///        rows of its `external_conjectures_file`), spelled as
        ///        @p theorems spells them.
        /// @return The surviving conjectures (@p theorems when
        ///         `skip_ce_filter` is set).
        /// @invariant With the conjecture filter on, the batch is no
        ///            incubator, has a proved or external theorem, and every
        ///            supplied conjecture is one of @p theorems (asserted).
        /// @see filterRedundantConjectures, dropSubsumedConjectures,
        ///      dropNeverFiredSurvivors.
        std::vector<std::string> runCeFilterOnly(const std::vector<std::string>& theorems,
            const std::vector<std::string>& provedTheorems,
            const std::vector<std::string>& externalTheorems,
            const std::vector<std::string>& suppliedConjectures);

        /// @brief Pass 2 of the conjecture filter at one compression seam:
        ///        retire every open conjecture the batch's lemmas so far
        ///        show to be useless.
        ///
        /// @details
        /// Pass 1 (`runCeFilterOnly`) judges the conjectures before the grid
        /// is built, with the earlier batches' lemmas as rules. Many
        /// conjectures become redundant or self-cancelling only through
        /// lemmas the batch proves itself, so pass 2 runs at every
        /// compression seam of `analyzeExpressions`, after the compressor
        /// (D-758):
        ///
        /// 1. The open conjectures are the registered ones whose goal is
        ///    still worked on (`TheoremPublisher::conjectureOpen`), in
        ///    registration order.
        /// 2. `filterRedundantConjectures` judges them in check blocks whose
        ///    rules are the whole pool the compressor received at this seam
        ///    plus the batch's anchor bridges, for
        ///    `redundancy_filter_hash_bursts` bursts.
        /// 3. A verdict belongs to the premise set: every open conjecture
        ///    whose premise chain equals that of a dropped one (the other
        ///    heads of the same goal block, its opposite-head conjecture) is
        ///    retired with the first verdict in list order
        ///    (`TheoremPublisher::retireUselessConjecture`). A forced
        ///    verdict depends on the head too
        ///    (D-765): in a premise set a full check
        ///    found forced, an open conjecture whose head equates one of its
        ///    variables with an anchor value is retired only by a premise or
        ///    contradictory verdict of the set, and the negation of such a
        ///    head stays open while that head does
        ///    (`premiseSetRetirements`).
        /// 4. The prune the retirement walks owe is settled at once
        ///    (`ScopeLifecycle::deactivateRecursively`, D-451).
        ///
        /// Each retired conjecture goes to the run diagnostics log
        /// (`[CONJ-FILTER] batch=<tag> pass=2 seam=<k> reason=<r> <row>`);
        /// one `[CONJ-FILTER] pass=2` summary line per seam goes to the run
        /// log.
        ///
        /// @param pool The theorems the compressor received at this seam,
        ///        structural operators precompiled; not empty.
        /// @param registered The batch's conjectures as the grid registered
        ///        them, each once, in registration order.
        /// @param anchorBridges The batch's anchor bridges (raw MPL).
        /// @param seam The seam's number in the batch, from 1.
        /// @return The number of retired conjectures.
        /// @invariant Runs single-threaded between `prove` calls of a main
        ///            batch with the filter on: no steward, no compression
        ///            mode, no owed sweep on entry or exit (asserted).
        /// @see TheoremPublisher::conjectureOpen,
        ///      TheoremPublisher::retireUselessConjecture,
        ///      filterRedundantConjectures, runCeFilterOnly.
        std::size_t runIntermittentConjectureFilter(const std::vector<std::string>& pool,
            const std::vector<std::string>& registered,
            const std::vector<std::string>& anchorBridges, uint32_t seam);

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
        void checkDefinitionCompile();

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
        void checkSuppliedConjectures(const std::vector<std::string>& conjectures, std::ostream& out);

        /// @brief Name anonymous definition bodies through the batch's own
        ///        compiler: the compact of a definition the registry holds, or
        ///        a new numbered entity with its complete rule lists.
        ///
        /// @details
        /// The naming step of the reverse compiler
        /// (`run_modes::reverseNamesRun`, reached through `gl_quick.exe
        /// --reverse-names`). A body is an anonymous MPL definition body whose
        /// free variables are its parameters: the truth table of a recovered
        /// gate (a negated conjunction, compiled as an or), the gate structure
        /// of a recovered module (a chain of existences, one witness each), a
        /// conjunction or an implication. Like `checkSuppliedConjectures` it
        /// freezes the public names; then it compiles each body through
        /// `StructuralCompiler::compileExpression`. A body canonically equal to
        /// a definition of the registry returns that definition's compact, its
        /// arguments mapped onto the body's variables, the first public name
        /// before any numbered one (`CompilationReuse::excludeRepetitions`,
        /// I-226, I-323); any other body mints a numbered entity (`or<N>`,
        /// `and<N>`, `existence<N>`, `implication<N>`) with the rules its mint
        /// compiles. The reduced-or closure, the subset exclusions and the
        /// supporting families a batch adds before its first burst follow at
        /// once (`OrRuleCompiler::preMintReducedOrs`, I-185), so every entity
        /// of the registry is complete after each body. A later body may apply
        /// a name an earlier body returned.
        ///
        /// After each body it writes the line `<k>\t<status>\t<compact>` (k
        /// counted from 1) and flushes. The status is `existing` when the
        /// compact's operator was in the registry before the first body was
        /// compiled, `new` otherwise. A body the compiler cannot compile stops
        /// the process at the compiler's assertion, before its line, so a
        /// reader learns which body stopped it.
        ///
        /// @param bodies The anonymous bodies, in order.
        /// @param out Receives one line per compiled body.
        /// @return None.
        /// @invariant At least one body (asserted). Each body compiles to one
        ///            positive compact naming a registered entity, and applies
        ///            only operators the registry holds: compiling it registers
        ///            no new atomic operator (asserted).
        /// @see checkSuppliedConjectures, checkDefinitionCompile,
        ///      StructuralCompiler::compileExpression,
        ///      CompilationReuse::excludeRepetitions,
        ///      OrRuleCompiler::preMintReducedOrs.
        void reverseNames(const std::vector<std::string>& bodies, std::ostream& out);
private:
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
        void loadMirrorPartners();



















        // Like analyzeExpressions, but for CE filtering


        std::vector<std::string> filterConjecturesWithCE(
            const std::vector<std::string>& conjectures,
            const std::vector<std::string>& simpleFacts);

        /// @brief Judge the conjectures of one counterexample round by the
        ///        fact join, on the calling thread and the parked workers of
        ///        the fact join's pool.
        ///
        /// @details
        /// The participants read each conjecture from its text, ask whether
        /// it is an opening lemma, judge it by `CeFactJoin::judge` and format
        /// its `[CE-CLONE]` line; the calling thread then marks the
        /// contradiction table, adds the firings and writes the round's lines
        /// with one call. A conjecture the join does not read and an opening
        /// lemma are marked held out. A pool worker keeps its scratch blocks
        /// for the next executor task on its slot to release. The
        /// participants are the calling thread and up to one worker of
        /// `ceJoinWorkerPool()` per further chunk of eight conjectures; the
        /// round creates no thread. No heap container: scratch
        /// memory, the stack and a stack buffer only.
        ///
        /// @param conjectures The pass's conjectures.
        /// @param indices     The round's conjecture indices, each at most
        ///                    once.
        /// @param count       How many indices; 0 returns at once.
        /// @param passFirings Per conjecture of the pass, the conclusions
        ///                    fired; the round sets its own entries.
        /// @param passHeldOut Per conjecture of the pass, nonzero when held
        ///                    out; the round sets its own entries.
        /// @param passCensus  The pass's census: `joined`, `unread`,
        ///                    `inlineRounds`, `poolRounds` and
        ///                    `joinSeconds` grow.
        /// @return Nothing.
        /// @invariant The fact join is active, the contradiction table holds
        ///            a row per conjecture and @p indices names each
        ///            conjecture at most once (asserted); called from the
        ///            pass's own thread, never from a worker.
        /// @see filterConjecturesWithCE, CeFactJoin, ceReadJoinRule,
        ///      ParkedWorkerPool.
        void runCeFactJoinRound(const std::vector<std::string>& conjectures,
                                const std::size_t* indices, std::size_t count,
                                int64_t* passFirings, char* passHeldOut, CePassCensus& passCensus);

        /// @brief The conjecture filter's test that every premise is needed,
        ///        on the batch's fact join, leaving the batch's filter state
        ///        as it was.
        ///
        /// @details
        /// `runCeFilterOnly` calls it first in the conjecture filter, before
        /// the check blocks (D-987). The test
        /// (`dropUnneededPremiseConjectures`) judges reduced conjectures,
        /// which are not the batch's: they must leave no trace in the
        /// batch's filter state. This member saves copies of that state
        /// (`ceFiringsByConjecture`, `ceHeldOutConjectures`,
        /// `contradictionTable`, `cePassCount`), runs the test on
        /// `ceFactJoin` and asserts that the state is unchanged and the join
        /// inactive.
        ///
        /// @param factFiles The lines of every fact file of the batch, in
        ///        pass order (`CounterexampleFilter::readSimpleFacts`).
        /// @param conjectures The survivors to judge, in list order.
        /// @param spared The supplied and protected conjectures, never
        ///        judged.
        /// @param dropped Receives the dropped conjectures with their
        ///        reasons, in list order; empty on entry.
        /// @return The kept conjectures, in list order.
        /// @invariant The fact join is not active on entry; the filter state
        ///            and the join's inactivity are unchanged on return
        ///            (asserted).
        /// @see dropUnneededPremiseConjectures, judgeByFactJoin,
        ///      runCeFilterOnly.
        std::vector<std::string> runUnneededPremiseTest(
            const std::vector<std::vector<std::string>>& factFiles,
            const std::vector<std::string>& conjectures, const std::unordered_set<std::string>& spared,
            std::vector<RedundantConjecture>& dropped);













        inline bool startsWithStr(const std::string& s, const std::string& pre) {
            if (s.size() < pre.size()) return false;
            for (std::size_t i = 0; i < pre.size(); ++i) if (s[i] != pre[i]) return false;
            return true;
        }









































        // Upper bound on the raw (pre-dedup) extra-level count a single
        // equivalence-class rewrite mapping can accumulate — the sum over the
        // <= MAX_ARITY substituted positions of each pair's admission-level set
        // size. Admission-level sets are per-iteration and tiny, so this is a
        // generous ceiling; a firing assert flags a previously-unknown state
        // (Rule 19), not a silent cap.


































































        AdmissionMemory admissionMemory{admissionPolicy, anchorInfo, canonicalTemplates, deferredAncestorAdmissionsMutex, deferredAncestorPages, definitions, parameters, scopeTypes, steward, integrationProcessor, rejectedSourceReplay, equivalenceQueries, goalBacktrack};
        IntegrationProcessor integrationProcessor{admissionPolicy, canonicalTemplates, canonicalizer, definitions, integrationBuilder, parameters, scopeTypes, admissionMemory, disintegrationProcessor, hashRuleInstaller, implicationSubproofs, rejectedSourceReplay, statementMemory, unaryIntegrationProcessor, compactRuleProcessor, equivalenceQueries};
        ImplicationSubproofs implicationSubproofs{canonicalTemplates, canonicalizer, definitions, integrationBuilder, parameters, equivalenceQueries, statementMemory, rejectedSourceReplay, admissionMemory};
        ContradictionDemand contradictionDemand{definitions, parameters, integrationProcessor, implicationSubproofs};
        BracketOpeningProcessor bracketOpeningProcessor{definitions, anchorInfo, canonicalizer};
        RejectedSourceReplay rejectedSourceReplay{admissionPolicy, anchorInfo, canonicalTemplates, canonicalizer, definitions, parameters, rejectedSources, admissionMemory, caseLedger, proofHistory, watchProcessor, hashRuleClassifier, caseProcessor};
        HashRuleInstaller hashRuleInstaller{admissionMarkers, hashRuleClassifier, parameters, unaryMemory, admissionMemory};
        GoalBacktrack goalBacktrack{definitions, parameters, canonicalizer, canonicalTemplates, integrationProcessor, hashRuleInstaller, rejectedSourceReplay};
        CompactRuleProcessor compactRuleProcessor{canonicalizer, parameters, disintegrationProcessor, hashRuleInstaller, statementMemory, integrationBuilder, rejectedSourceReplay, bracketOpeningProcessor};
        StatementMemory statementMemory{admissionPolicy, canonicalizer, definitions, parameters, admissionMemory, caseLedger, caseProcessor, compactRuleProcessor, disintegrationProcessor, equalityPropagation, equivalenceProcessor, equivalenceQueries, integrationProcessor, orImplicationProcessor, proofHistory, unaryIntegrationProcessor, watchProcessor, bracketOpeningProcessor};
        EquivalenceProcessor equivalenceProcessor{canonicalTemplates, canonicalizer, parameters, rejectedSources, caseLedger, caseProcessor, compactRuleProcessor, equalityPropagation, equivalenceAdmissionRewriter, rejectedSourceReplay, watchProcessor};
        EqualityPropagation equalityPropagation{admissionPolicy, allMappingsAna, canonicalizer, parameters, caseProcessor, proofHistory, statementMemory, watchProcessor, definitions, anchorInfo};
        EquivalenceAdmissionRewriter equivalenceAdmissionRewriter{canonicalTemplates, canonicalizer, parameters, rejectedSources, caseLedger, proofHistory, rejectedSourceReplay, watchProcessor};
        WatchProcessor watchProcessor{canonicalTemplates, canonicalizer, parameters, caseLedger, caseProcessor, proofHistory, definitions, equivalenceProcessor, integrationProcessor};
        CaseLedger caseLedger{canonicalTemplates, canonicalizer, definitions};
        CaseProcessor caseProcessor{admissionPolicy, anchorInfo, canonicalTemplates, canonicalizer, definitions, parameters, caseLedger, equivalenceQueries, proofHistory};
        // The discover templates of the batch: the batch store every block
        // reads and one memo per worker slot, filled by the workers and
        // adopted at the seam after each burst's sweep
        // (D-1110). Opened in the
        // constructor, after the worker scratch registries are set up.
        DiscoveryTemplateStore discoveryTemplateStore;
        DisintegrationProcessor disintegrationProcessor{admissionPolicy, canonicalTemplates, canonicalizer, definitions, existenceRuleCompiler, hashRuleClassifier, integrationBuilder, parameters, rejectedSources, admissionMemory, caseLedger, caseProcessor, rejectedSourceReplay, statementMemory, scopeTypes};
        OrImplicationProcessor orImplicationProcessor{blockIdentity, canonicalizer, definitions, hashRuleClassifier, parameters, caseLedger, caseProcessor, disintegrationProcessor, proofHistory, watchProcessor};
        ProofHistory proofHistory{parameters};
        UnaryIntegrationProcessor unaryIntegrationProcessor{canonicalTemplates, canonicalizer, parameters, unaryMemory, hashRuleInstaller, rejectedSourceReplay, integrationProcessor, definitions};
        GoalProcessor goalProcessor{canonicalizer, definitions, inductionMemoryBlocks, inductionMemoryBlocksMutex, parameters, updateGlobalMutex, updateGlobalSingleChapterMutex, updateGlobalSingleChapterPages, updateGlobalTuples, blockKeyReader, caseProcessor, implicationSubproofs, proofHistory, scopeLifecycle, statementMemory};
        ScopeLifecycle scopeLifecycle{body, deactivationSweepOwed, definitions, globalDependencies, pendingSubtreeDeactivations, pendingSubtreeDeactivationsMutex, pendingTwinDeactivations, pendingTwinDeactivationsMutex, simpleMapStore, anchorScopeQueries};
        InductionUsefulness inductionUsefulness{canonicalizer, definitions, equivalenceQueries, hashRuleInstaller, implicationSubproofs, admissionMemory, proofBurstNumber};
        LogicBlockOperations logicBlockOperations{blockIdentity, parameters, rejectedSources, blockMailProcessor, caseProcessor, equalityPropagation, equivalenceProcessor, goalProcessor, implicationSubproofs, inductionUsefulness, orImplicationProcessor, statementMemory, unaryIntegrationProcessor, watchProcessor, contradictionDemand, rejectedSourceReplay, ifScopeIdentity, integrationProcessor, discoveryTemplateStore
#if PHASE13_DEEP_TIMING
, phase13TimingRows
#endif

#if PHASE13_DEEP_TIMING
, phase13TimingWorkers
#endif
};
        TheoremStore theoremStore{lbStore, statementMemory, integrationProcessor, parameters, proofBurstNumber};
        BlockMailProcessor blockMailProcessor{blockIdentity, body, definitions, mailLog, parameters, permanentBodies, simpleMapStore, structuralCompiler, proofHistory, theoremStore};
        AnchorScopeQueries anchorScopeQueries{definitionExpansion};
        EquivalenceQueries equivalenceQueries{canonicalTemplates, canonicalizer};
        BlockKeyReader blockKeyReader{};

        TheoremPublisher theoremPublisher{anchorScopeQueries, body, definitionExpansion, definitions, dependenciesMutex, fullTheoremList, globalDependencies, globalTheoremList, globalTheoremProducers, globalTheoremStrings, orInRunScannedRows, parameters, pendingCompactionMutex, pendingCompactionQueue, proofHistory, retractedVacuousTheorems, scopeLifecycle, simpleMapStore, steward, structuralCompiler, theoremListMutex, updateGlobalSingleChapterPages, orInRunCompanions};
        ProofGridBuilder proofGridBuilder{admissionMemory, anchorInfo, anchorScopeQueries, blockIdentity, body, definitions, hashRuleInstaller, implicationSubproofs, inductionUsefulness, integrationProcessor, lbStore, mailLog, parameters, permanentBodies, scopeTypes, simpleMapStore, statementMemory, theoremPublisher, theoremStore};
        OrTheoremBuilder orTheoremBuilder{definitions, fullTheoremList, globalTheoremList, orBuiltByPair, orInRunScannedRows, orPairsFromHeadSwitch, orRuleCompiler, parameters, proofHistory, theoremListMutex, theoremPublisher, orInRunCompanions, scopeLifecycle, deactivationSweepOwed};
        OrEliminationBuilder orEliminationBuilder{definitions, fullTheoremList, globalTheoremList, orElimBuiltByPair, orElimCitedOrByMerged, orElimGuardIndex, orElimInRunScannedRows, orElimPendingPairs, orElimProbeRecord, orRuleCompiler, parameters, proofHistory, theoremListMutex, theoremPublisher};
        CounterexampleFilter counterexampleFilter{anchorInfo, filteredConjecturesDirectory};
        EncodedExpressionNormalizer encodedExpressionNormalizer{};

        ProofReconstructor proofReconstructor{simpleMapStore, exportTheoremUsage, exportCurrentChapterTheorem};
        ProofGraphWriter proofGraphWriter{body, globalTheoremList, globalTheoremStrings, globalTheoremProducers, definitions, simpleMapStore, cachedProofStacks, exportTheoremUsage, exportCurrentChapterTheorem, orElimCitedOrByMerged, compilationPersistence, theoremPublisher, proofReconstructor};

        Phase2Executor phase2Executor{parameters, phase2CumulativeSeconds, phase2MeasuredIterations, requestGenerator, ruleEvaluator, anchorID_, logicalCores, steward, admissionMemory, canonicalizer};
        // Phase 1 of the blocks below the anchor of a batch with shared anchor
        // facts: the anchor facts a block needs, delivered into its inbox
        // (D-868).
        SharedFactIntake sharedFactIntake{parameters, canonicalizer, mailLog};
        ProofBarrier proofBarrier{parameters, body, updateGlobalTuples, inductionMemoryBlocks, definitions, mailLog, stagedMailOut, rollingMailHistoryEnabled, peakDeloadableMailOutBytes, simpleMapStore, dischargeScratch, pendingCompactionQueue, pendingDischarge, steward, structuralCompiler, orRuleCompiler, deactivationSweepOwed, admissionMemory, proofHistory, scopeLifecycle, blockMailProcessor, anchorScopeQueries, theoremPublisher, orTheoremBuilder, orEliminationBuilder, theoremStore, memoryCompressionActive, batchBytesPendingDrain};

        ProverInitialization proverInitialization{parameters, body, allMappingsAna, globalDependencies, definitions, anchorInfo, anchorID_, permanentBodies, logicalCores, structuralCompiler, supportingRuleCompiler, compilationPersistence, compilationReuse, &requiredPremises};

        ProofRunReporter proofRunReporter{permanentBodies, globalTheoremList};

public:
/// @brief Access the compilation persistence operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
CompilationPersistence& compilationFiles() { return compilationPersistence; }
/// @brief Access the compilation reuse operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
const CompilationReuse& compiledNames() const { return compilationReuse; }
/// @brief Access the definition expansion operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
DefinitionExpansion& expressionExpansion() { return definitionExpansion; }
/// @brief Access the structural compiler operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
StructuralCompiler& compiler() { return structuralCompiler; }
/// @brief Access the theorem publisher operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
TheoremPublisher& results() { return theoremPublisher; }
/// @brief Access the or theorem builder operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
OrTheoremBuilder& orConstruction() { return orTheoremBuilder; }
/// @brief Access the proof grid builder operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
ProofGridBuilder& gridOperations() { return proofGridBuilder; }
/// @brief Access the proof graph writer operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
ProofGraphWriter& proofWriter() { return proofGraphWriter; }
/// @brief Access the compiled definition registry operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
const CompiledDefinitionRegistry& definitionRegistry() const { return definitions; }
/// @brief Access the scope type resolver operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
ScopeTypeResolver& types() { return scopeTypes; }
/// @brief Access the hash rule installer operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
HashRuleInstaller& hashRules() { return hashRuleInstaller; }
/// @brief Access the statement memory operation interface.
/// @details The returned class retains private state and exposes only its own operations.
/// @return Borrowed operation interface for this prover lifetime.
StatementMemory& statements() { return statementMemory; }
/// @brief Read the active proof configuration.
/// @details Exposes the existing parameters without permitting arbitrary external mutation.
/// @return Read-only configuration for this prover lifetime.
const ProverParameters& configuration() const { return parameters; }
/// @brief Read the batch anchor's description.
/// @details The anchor's name, arity, example expression and definition sets,
/// built at prover initialization; the compressor reads the name to locate a
/// theorem's batch-anchor premise (`theoremDemands`).
/// @return Read-only anchor description for this prover lifetime.
const ce::AnchorInfo& anchor() const { return anchorInfo; }
/// @brief Set the compressor execution flags and parked-grid pressure valve
///        together.
/// @details Saves the batch disintegration policy on entry and restores it on
/// exit, so compression can finish before further batch proof bursts. Compression
/// uses its ordinary quiescence policy even when entered during batch warm-up,
/// and restores the batch warm-up flag on exit.
/// The compressor reads the history of its own blocks
/// (maintainer, 2026-11-04: "Compressor is excluded from this disabling"), so
/// entering turns `trackHistory` and the process history switch on whatever
/// the batch configured, and leaving restores the batch's value.
/// When `parameters.allow_ssd_deload` is true, entering installs the
/// steward-free parked-grid pressure valve on `ramBudget()` so auxiliary setup,
/// extraction, and scoring can evict idle parked `permanentBodies` blocks, and
/// leaving clears it.
/// @param enabled Whether compression is entering its hash-burst phase.
/// @return No value.
/// @invariant Entering and leaving alternate outside `prove()` with
///            `steward == nullptr` (asserted).
/// @see installParkedGridPressureValve, relieveParkedGridPressure.
void setCompressionMode(bool enabled);
/// @brief Name this prover run in its completion lines.
/// @details The label stands before the colon of the completion report's
/// `Runtime prover` and `Number proven theorems` lines, so a batch's
/// equivalence round reads `Runtime prover (equivalence round): ...` and the
/// run report, which counts one line of each per batch, sees the main run
/// only (D-763).
/// @param label The label, empty for a batch's main run.
/// @return No value.
void setRunLabel(const std::string& label) { proofRunReporter.setRunLabel(label); }
/// @brief Set the counterexample filter's folder.
/// @details The filter reads `mirror_pairs.txt` and writes
/// `filtered_conjectures.txt` there. The batch drivers set the batch's
/// theorems folder below the output root (`run_modes::fullRun`, `ceOnlyRun`)
/// before filtering starts; `gl::outputFolder("theorems")` until then.
/// @param directory Requested output directory.
/// @return No value.
void setFilteredConjecturesDirectory(const std::filesystem::path& directory) { filteredConjecturesDirectory = directory; }
/// @brief Record the last compression result.
/// @details Copies the existing survivor list at its original postprocessing boundary.
/// @param survivors Theorem strings retained by compression.
/// @return No value.
void setCompressionSurvivors(const std::vector<std::string>& survivors) { lastCompressionSurvivors = survivors; }
/// @brief Read the last compression result.
/// @details Returns the current batch result without exposing mutation.
/// @return Read-only surviving theorem strings.
const std::vector<std::string>& compressionSurvivors() const { return lastCompressionSurvivors; }
/// @brief Read compiled twins of the external input theorems.
/// @details Exposes the existing export registry populated during batch execution.
/// @return Read-only compiled external theorem strings.
const std::vector<std::string>& precompiledExternals() const { return precompiledExternalsExport; }
/// @brief Allocate an independent compression logical block.
/// @details Uses the existing address-stable logical-block store and its construction operation.
/// @return New block whose lifetime is released by destroyCompressionBlock.
Memory* createCompressionBlock() { return lbStore.create<Memory>(); }
/// @brief Create the compressor's independent shared theorem source.
/// @details Native batch rules remain intact.
/// @return Empty owned source, cleared by its caller after node destruction.
/// @invariant Compression is active and no proof execution lease is outstanding.
std::unique_ptr<TheoremStore> createCompressionTheoremStore();

/// @brief Release an independent compression logical block.
/// @details After graph extraction and steward shutdown, removes this node from
/// pending discharge work and releases any current-epoch extent slab held from
/// raw eviction (`Memory::releaseExtentSlab`) before returning its address to
/// the block store. Other nodes and batch blocks retain their deferred work.
/// @param block Live compression block allocated by this prover.
/// @return No value.
void destroyCompressionBlock(Memory* block) {
    assert(block != nullptr && !steward
        && "compression nodes are destroyed only after their proof scope joins");
    pendingDischarge.erase(std::remove(pendingDischarge.begin(),
        pendingDischarge.end(), block), pendingDischarge.end());
    assert(std::find(pendingDischarge.begin(), pendingDischarge.end(), block)
        == pendingDischarge.end());
    block->releaseExtentSlab();
    lbStore.destroy(block);
}
/// @brief Read mail-memory observations after proof execution.
/// @details Samples the existing counters and collections at the quiescent reporting boundary without exposing mutable stores.
/// @return Passive mail-usage values for post-run reporting.
ProverMailUsage mailUsage() const {
    return {mailArena.blocksHeld(),
        peakRoutingMailInBlocks.load(std::memory_order_relaxed),
        peakDeloadableMailOutBytes,
        routingMailInBlocksInFlight.load(std::memory_order_relaxed),
        dormantLogicBlocksAtGridBuild,
        rollingMailHistoryEnabled,
        mailLog.totalCommittedHistoryBytes,
        mailLog.peakRetainedHistoryBytes};
}
};








// Surface API mirroring Python (camelCase):


} // namespace gl
