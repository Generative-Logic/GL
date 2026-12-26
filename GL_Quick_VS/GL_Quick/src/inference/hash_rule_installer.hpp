/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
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
#include "../logical_block/logical_block_work_queue.hpp"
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
#include "../infra/rt_tracker.hpp"
#include "../infra/hashburst_dump.hpp"
#include "../memory_infra/steward.hpp"
#include "../memory_infra/lb_store.hpp"
#include "../mail_log.hpp"
#include "../simple_map_store.hpp"
#include "../memory_infra/or_implication_match_index.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
#include "../logical_block/phase13_timing_slot.hpp"
#include "../logical_block/watch_ledger.hpp"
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
class AdmissionMemory;
namespace tests { struct HashRuleInstallerFixture; }
/// @brief Hash Rule Installer operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class HashRuleInstaller {
friend struct tests::HashRuleInstallerFixture;
public:
/// @brief Bind inputs for hash rule installer.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionMarkers Borrowed AdmissionMarkerBuilder interface or state; must outlive this component.
/// @param hashRuleClassifier Borrowed HashRuleClassifier interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param unaryMemory Borrowed UnaryRuleMemory interface or state; must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
HashRuleInstaller(AdmissionMarkerBuilder& admissionMarkers, HashRuleClassifier& hashRuleClassifier, const ProverParameters& parameters, UnaryRuleMemory& unaryMemory, AdmissionMemory& admissionMemory);

public:
// ==== Rule-index staging (D-333) ==============
        //
        // A direct install door writes one record into a dense CSR pool per
        // call — O(pool tail) each. The install path calls the staging twins
        // below instead; the flush rewrites each touched map ONCE
        // (HashMap::assignAllRunsGenerated) with every key's run merged. The
        // removal path keeps the direct doors and flushes first.























        /// @brief Split an expanded implication text into the spans
        ///        `addToHashMemory` takes — the premise chain, the head and the
        ///        sorted-unique remaining-arg run — the one decomposition the
        ///        install door and the removal share.
        ///
        /// @details
        /// `extractKeyValueKeyScratch` copies the key half onto @p kvArena (the
        /// remaining-arg slices point into that copy, so the caller frames
        /// @p kvArena with a `ScratchScope` that outlives every use of
        /// @p remKeyRun); `extractRemainingArgs` yields the args, inserted
        /// sorted-unique; `disintegrateImplicationSpans` slices the chain
        /// elements and the head straight out of @p impStr (caller-stable).
        /// Zero heap.
        ///
        /// @param impStr     The expanded implication text (stable for the call).
        /// @param kvArena    The string-tier scratch arena for the key copy.
        /// @param chainRun   Out: the premise spans (`MAX_ADMISSION_KEY_ELEMENTS` cap).
        /// @param chainRunN  Out: their number.
        /// @param headSpan   Out: the head span.
        /// @param remKeyRun  Out: the sorted-unique remaining-arg spans
        ///                   (`MAX_ADMISSION_REM_ARGS` cap).
        /// @param remKeyRunN Out: their number.
        /// @see `addToHashMemory`, `removeRuleFromHashMemory`,
        ///      `addExprToMemoryBlock` (the install door).
void decomposeImplicationForInstall(StrSpan impStr, ScratchArena& kvArena,
                                            StrSpan* chainRun, int32_t& chainRunN,
                                            StrSpan& headSpan,
                                            StrSpan* remKeyRun, int32_t& remKeyRunN);

public:
/// @brief Remove one installed rule's ownership from every index of
        ///        one rule pool of the block and from its join
        ///        records — the removal entry point.
        ///
        /// @details
        /// Decomposes the expanded implication exactly as the install door did
        /// and re-runs `addToHashMemory` under `RuleIndexOp::Remove` for the
        /// pool: every chain (the pool of all rules only) and premise pattern
        /// (not in the mailed pool) the install
        /// visited loses this rule's owner (first visit only, through the
        /// caller-owned @p visited set, reset here). The enumeration first
        /// releases the rule's ownership in its join
        /// records (`JoinRuleStore::releaseCopyOwner`): a record another rule
        /// still owns keeps its entries and join records; a record left
        /// rule-less loses this owner everywhere and its join records leave
        /// the pool (`JoinRuleStore::kill`); the caller finishes the apply with `finishRuleRemovals`,
        /// which erases the owner-less entries. The visited set MUST live on
        /// an arena other than the enumeration's per-slot gen-scratch arena
        /// (the enumeration frames that arena with mark/pop and would free
        /// its pages). Single-threaded seam only.
        ///
        /// The replay passes the install's own route arguments, because the
        /// admission-key passes depend on them (the ordis2 demand variants
        /// need fewer premises for an implication than for an integration
        /// rule): @p installedAs `implication` replays the install door
        /// (`addExprToMemoryBlock`: the configured admission depth,
        /// secondary number and minimum operator count), `integration`
        /// replays the integration installs
        /// (`CompactRuleProcessor::installIntegrationCompact`: all zero).
        ///
        /// @param mb          The LB.
        /// @param pool        The pool the rule was installed into (one
        ///                    `JoinRuleStore` pool bit).
        /// @param impStr      The expanded implication text (the LMV's original).
        /// @param impValidity The install scope name.
        /// @param visited     The per-removal visited-entry set (reset here).
        /// @param onlyIfPresent Probe first: a transient pool (the new local
        ///                    or the mailed pool) may have been reset since
        ///                    the install; absent means nothing to remove.
        /// @param installedAs The install route: `implication` (the door) or
        ///                    `integration`; asserted to be one of the two.
        /// @param goalNearMiss The rule was installed as a root goal's flat
        ///                    integration rule: the replay also removes its
        ///                    near-miss demand variants
        ///                    (D-574); only
        ///                    with @p installedAs `integration` (asserted).
        /// @return `true` when the removal ran; `false` when @p onlyIfPresent
        ///         found the rule absent from the pool.
        /// @see `addToHashMemory`, `RuleIndexOp`, `finishRuleRemovals`.
bool removeRuleFromHashMemory(Memory& mb, int32_t pool,
                                      StrSpan impStr, StrSpan impValidity,
                                      ColdHashSet<BytesKeyStore>& visited,
                                      bool onlyIfPresent = false,
                                      RuleJustification installedAs = RuleJustification::implication,
                                      bool goalNearMiss = false);

public:
/// @brief Finish an apply's rule removals: erase the owner-less index
        ///        entries of the block's overall memory and of its local and
        ///        new local premise patterns.
        ///
        /// @details
        /// Per index, in that order, the staged installs materialize first
        /// (`flushRuleIndexStagingFor`), then the owner-less sweep runs when
        /// a removal flagged the index (`eraseOwnerlessEntries`,
        /// `eraseOwnerlessPremisePatterns`). The mailed pool keeps no index.
        ///
        /// @param mb      The LB.
        /// @param gArena  Per-slot gen-scratch arena.
        /// @return Nothing.
        /// @see `removeRuleFromHashMemory`, `eraseOwnerlessEntries`.
static void finishRuleRemovals(Memory& mb, ScratchArena& gArena);

public:
/// @brief Install one implication: one join rule record in the pools it enters,
    /// plus its index entries.
    ///
    /// @details
    /// Path 1 of the hash-engine rule installation: head-implication LMV inserts.
    /// Each call corresponds to one head-implication that the prover wants to
    /// register with the hash engine for later firing.
    ///
    /// The body unfolds in two logical phases:
    ///
    /// 1. **Ordering.** The first sorted ordering of its premises
    ///    (`sortedPremiseOrdering`) is encoded; its variable numbering
    ///    (`joinAtomsFromEncoded`) renames the head into its value variant.
    /// 2. **Join record + admission.** Append the join rule record
    ///    (`appendJoinRule`) carrying the value, levels, justification,
    ///    originalImplication, remainingArgs and validityName. Set `productOfDisintegration` per
    ///    [D-32](../../docs/agentic_swdd/40_decisions.md#d-32) when the producing
    ///    implication has at least one `u_`-prefixed premise arg (this gates
    ///    later OR-disintegration on the head-firing path). When
    ///    `performAdmissionMapUpdate == true`, also file the copy's
    ///    premise-completion demands through
    ///    `AdmissionMemory::updateAdmissionMap` (premises only, at the rule's
    ///    own scope), which replays the sources parked under every demand it
    ///    adds.
    ///
    /// @param key                     Pre-built normalization key (string form;
    ///                                NameId mirror is computed inside).
    /// @param value                   Head expression text (what the rule produces).
    /// @param remainingArgs           Argument names not consumed by the key
    ///                                that must travel with the head.
    /// @param mb                      Owning `Memory` (used for `exprOriginMap`,
    ///                                `mailOut`, `ruleInterner`).
    /// @param pools                   The pools of the block's join rule store
    ///                                the rule enters (`JoinRuleStore` pool
    ///                                bits; one bit for a removal). Every pool
    ///                                receives the records of the same build,
    ///                                in ascending bit order: the pool of all
    ///                                rules (the overall memory's chains,
    ///                                premise patterns and admission triggers),
    ///                                the local and the new local pool (their
    ///                                premise-pattern indexes), the mailed pool
    ///                                (join records only).
    /// @param levels                  Ascending-unique level run — LB levels at
    ///                                which the rule is admissible.
    /// @param levelCount              The level count (`>= 0`).
    /// @param originalImplication     Full producer implication text, kept for
    ///                                provenance.
    /// @param maxAdmissionDepth       Standard depth budget passed to the
    ///                                admission map.
    /// @param maxSecondaryNumber      Standard secondary-iteration budget.
    /// @param admissionFlags          Flag byte of the admission entries the
    ///                                install files (0, 1 or 3):
    ///                                `kAdmissionRecursionFlag` for a
    ///                                recursion-owned producer, with
    ///                                `kAdmissionInductionHypothesisFlag` for
    ///                                the step block's induction hypothesis
    ///                                (D-519).
    /// @param minNumOperatorsKey      Minimum-operator threshold used by some
    ///                                downstream filters; carried through.
    /// @param justification           Proof tag string emitted on hit
    ///                                (e.g. `"hash"`, `"head"`, `"equality1"`).
    /// @param performAdmissionMapUpdate If true, call
    ///                                `AdmissionMemory::updateAdmissionMap`
    ///                                in lockstep with the LMV install.
    /// @param originalImplicationClean De-renamed form kept for caller compatibility.
    /// @param validityName            Scope at which the rule fires. `"main"`
    ///                                or a `_boundary_`-bearing form minted via
    ///                                `NameMap::encodePush` per
    ///                                [I-2](../../docs/agentic_swdd/30_invariants.md#i-2).
    /// @param op                      `Install`, the `Remove` policy, or a
    ///                                store `Arrival` (D-663):
    ///                                history rows, rule-interner
    ///                                mints, premise encodes, unary memory,
    ///                                admission triggers and demands run, no
    ///                                index entry is written.
    /// @param goalNearMiss            The rule is a root goal's flat
    ///                                integration rule: its admission build
    ///                                adds the near-miss demand variants
    ///                                (D-574);
    ///                                a removal replays the same value.
    /// @param weakHypothesisInstall   The rule is a weak step block's induction
    ///                                hypothesis: its admission build may file
    ///                                the two-marker start of a chain that
    ///                                cannot start eating
    ///                                (`AdmissionMemory::updateAdmissionMap`,
    ///                                D-586).
    ///
    /// @pre  `mb.lbMemory.manager` is resident — the join rule store and the
    ///       owner maps install onto it.
    /// @post The block's join rule store holds the new records.
    /// @invariant [I-2](../../docs/agentic_swdd/30_invariants.md#i-2) — non-`"main"`
    ///            validityName must be minted via `NameMap::encodePush`.
    /// @invariant [I-3](../../docs/agentic_swdd/30_invariants.md#i-3) — when this function
    ///            calls `nm.decode()` / reads `idToSub[]`, the result is
    ///            copied before any nested mint.
    /// @invariant [I-25](../../docs/agentic_swdd/30_invariants.md#i-25) — cross-scope
    ///            deposits keep `validityName` end-to-end via
    ///            `ExpressionWithValidity` pairs.
    /// @see `HashRuleEvaluator::fireRuleRecord` — consumer of the LMVs installed
    ///      here (through the join's rule records).
    /// @see `AdmissionMemory::updateAdmissionMap` (`logical_block/admission_memory.hpp`) — admission-side counterpart.
void addToHashMemory(const StrSpan* keyRun, int32_t keyN,
            StrSpan valueSpan,
            const StrSpan* remRun, int32_t remN,
            Memory& mb,
            int32_t pools,
            const int* levels, int32_t levelCount,
            StrSpan originalImplicationSpan,
            int maxAdmissionDepth,
            int maxSecondaryNumber,
            uint8_t admissionFlags,
            int minNumOperatorsKey,
            StrSpan justificationSpan,
            bool performAdmissionMapUpdate,
            StrSpan originalImplicationCleanSpan,
            StrSpan validityNameSpan = StrSpan("main", 4),
            const RuleIndexOp& op = RuleIndexOp{},
            bool goalNearMiss = false,
            bool weakHypothesisInstall = false);

/// @brief Tier-2 inner twin of @ref addToHashMemory sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Installs the rule and calls `AdmissionMemory::updateAdmissionMapNoDrain` without creating a top-level work queue.
/// @param keyRun                    Normalized premise spans (`u_` variables).
/// @param keyN                      Number of premises in @p keyRun.
/// @param valueSpan                 Implication head expression span.
/// @param remRun                    Sorted remaining argument spans.
/// @param remN                      Number of remaining arguments in @p remRun.
/// @param mb                        Target logic block.
/// @param pools                     Bitmask selecting destination `JoinRuleStore` pools.
/// @param levels                    Derivation levels array (nullable).
/// @param levelCount                Number of entries in @p levels.
/// @param originalImplicationSpan   Canonical rule text before cleanup.
/// @param maxAdmissionDepth         Recursion admission depth cap.
/// @param maxSecondaryNumber        Secondary-variable admission cap.
/// @param admissionFlags            Admission bitmask stored in admission entries.
/// @param minNumOperatorsKey        Minimum operator threshold for admission keys.
/// @param justificationSpan         Producer justification tag text.
/// @param performAdmissionMapUpdate Whether to update `admissionMap` for rule premises.
/// @param originalImplicationCleanSpan Clean rule spelling used for history and indexing.
/// @param validityNameSpan          Target validity scope spelling.
/// @param op                        Rule-index operation policy flags.
/// @param goalNearMiss              Near-miss marker flag.
/// @param weakHypothesisInstall     Weak-hypothesis copy flag.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see addToHashMemory, AdmissionMemory::updateAdmissionMapNoDrain.
void addToHashMemoryNoDrain(const StrSpan* keyRun, int32_t keyN,
            StrSpan valueSpan,
            const StrSpan* remRun, int32_t remN,
            Memory& mb,
            int32_t pools,
            const int* levels, int32_t levelCount,
            StrSpan originalImplicationSpan,
            int maxAdmissionDepth,
            int maxSecondaryNumber,
            uint8_t admissionFlags,
            int minNumOperatorsKey,
            StrSpan justificationSpan,
            bool performAdmissionMapUpdate,
            StrSpan originalImplicationCleanSpan,
            StrSpan validityNameSpan = StrSpan("main", 4),
            const RuleIndexOp& op = RuleIndexOp{},
            bool goalNearMiss = false,
            bool weakHypothesisInstall = false);

/// @brief Tier-2 inner variant of @ref addToHashMemoryNoDrain that omits admission-map updates.
///
/// @details
/// Executes the identical history, unary, originals-chain,
/// admission-trigger, admission-marker, premise-pattern, and join-record
/// installation stages without ever invoking `AdmissionMemory::updateAdmissionMapNoDrain`.
/// Used by compact integration rule installation (`CompactRuleProcessor::installExpandedIntegrationCompact`)
/// so the static call graph preserves separation between rule installation and admission-map preparation.
///
/// @param keyRun                    Normalized premise spans (`u_` variables).
/// @param keyN                      Number of premises in @p keyRun.
/// @param valueSpan                 Implication head expression span.
/// @param remRun                    Sorted remaining argument spans.
/// @param remN                      Number of remaining arguments in @p remRun.
/// @param mb                        Target logic block.
/// @param pools                     Bitmask selecting destination `JoinRuleStore` pools.
/// @param levels                    Derivation levels array (nullable).
/// @param levelCount                Number of entries in @p levels.
/// @param originalImplicationSpan   Canonical rule text before cleanup.
/// @param minNumOperatorsKey        Minimum operator threshold for admission keys.
/// @param justificationSpan         Producer justification tag text.
/// @param originalImplicationCleanSpan Clean rule spelling used for history and indexing.
/// @param validityNameSpan          Target validity scope spelling.
/// @param op                        Rule-index operation policy flags.
/// @param goalNearMiss              Near-miss marker flag.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`; never calls `updateAdmissionMap`.
/// @see addToHashMemoryNoDrain, CompactRuleProcessor::installExpandedIntegrationCompact.
void addToHashMemoryNoAdmissionUpdate(const StrSpan* keyRun, int32_t keyN,
            StrSpan valueSpan,
            const StrSpan* remRun, int32_t remN,
            Memory& mb,
            int32_t pools,
            const int* levels, int32_t levelCount,
            StrSpan originalImplicationSpan,
            int minNumOperatorsKey,
            StrSpan justificationSpan,
            StrSpan originalImplicationCleanSpan,
            StrSpan validityNameSpan = StrSpan("main", 4),
            const RuleIndexOp& op = RuleIndexOp{},
            bool goalNearMiss = false);

/// @brief Pool-level staging and scratch state initialized once per `HashRuleInstaller` call.
///
/// @details
/// Holds normalized pool descriptors, pattern/chain stagings, join-rule store
/// pointer, and scratch arena bindings populated by @ref HashRuleInstaller::beginHashMemoryInstall
/// and consumed per copy by `prepareHashMemoryCopy` and `finishHashMemoryCopy`.
struct HashMemoryInstallContext {
    unsigned mulStrSlot = 0;
    unsigned mulGenSlot = 0;
    ScratchArena* mulStrArena = nullptr;
    ScratchArena* mulGenArena = nullptr;
    int32_t poolRun[4] = {};
    int32_t poolN = 0;
    bool toAll = false;
    PremisePatternMap* patternIndexes[3] = { nullptr, nullptr, nullptr };
    RuleIndexStaging* patternStagings[3] = { nullptr, nullptr, nullptr };
    int32_t patternN = 0;
    RuleIndexStaging* chainStaging = nullptr;
    JoinRuleStore* joinStore = nullptr;
};

/// @brief Decoded rule state shared across `prepareHashMemoryCopy`, admission update, and `finishHashMemoryCopy`.
///
/// @details
/// Stores the rule text, decomposed premise and head spans,
/// remaining argument slices, lazy premise-encoding memo, and minted rule owner
/// identifiers with 0% heap allocation.
struct HashMemoryCopyContext {
    StrSpan copySpan;
    StrSpan curKeyRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    int32_t curKeyN = 0;
    StrSpan curValueSpan;
    StrSpan remScratch[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    const StrSpan* curRemRun = nullptr;
    int32_t curRemN = 0;
    KeyEncodeMemo encMemo;
    int32_t copyImplId = 0;
    NameId ownerVid = 0;
    RuleOwner owner = 0;
    RuleOwner ruleOwner = 0;
};

/// @brief Validate install preconditions and acquire rule-index stagings.
///
/// @details
/// Shared setup stage of `addToHashMemoryNoDrain` and `addToHashMemoryNoAdmissionUpdate`.
/// Normalizes `{ -1 }` non-derived level runs, validates pool/operation assertions,
/// acquires per-pool premise-pattern/chain stagings, and increments `mb.ruleStagingArmDepth`.
///
/// @param keyRun                  Normalized premise spans (`u_` variables).
/// @param keyN                    Number of premises in @p keyRun.
/// @param mb                      Owning logic block.
/// @param pools                   Bitmask of target `JoinRuleStore` pools.
/// @param levels                  In/out derivation levels array pointer (normalized if `{ -1 }`).
/// @param levelCount              In/out length of @p levels.
/// @param originalImplicationSpan Producer implication text.
/// @param validityNameSpan        Target validity scope spelling.
/// @param op                      Rule-index operation policy.
/// @param installCtx              Output install context with pre-bound scratch arenas.
/// @return Nothing.
/// @invariant Increments `mb.ruleStagingArmDepth` by 1; caller must decrement and close staging.
/// @see addToHashMemoryNoDrain, addToHashMemoryNoAdmissionUpdate, prepareHashMemoryCopy, finishHashMemoryCopy.
void beginHashMemoryInstall(const StrSpan* keyRun, int32_t keyN,
            Memory& mb, int32_t pools,
            const int*& levels, int32_t& levelCount,
            StrSpan originalImplicationSpan,
            StrSpan validityNameSpan,
            const RuleIndexOp& op,
            HashMemoryInstallContext& installCtx);

/// @brief Execute pre-admission steps for the rule being installed and populate @p copyCtx.
///
/// @details
/// Copies the caller's premise/head spans into @p copyCtx, binds `copyCtx.encMemo`
/// and mints owner ids, releases ownership under removal (returning `false` if
/// another rule still owns the rule), updates unary memory, writes originals chain
/// and admission triggers, builds normalized admission marker keys, and computes
/// `copyCtx.curRemRun`/`copyCtx.curRemN`.
///
/// @param keyRun                     Caller's premise spans.
/// @param keyN                       Length of @p keyRun.
/// @param valueSpan                  Caller's head span.
/// @param remRun                     Caller's sorted remaining argument spans.
/// @param remN                       Length of @p remRun.
/// @param mb                         Owning logic block.
/// @param pools                      Target pool bitmask.
/// @param levels                     Normalized derivation levels array.
/// @param levelCount                 Length of @p levels.
/// @param originalImplicationSpan    Canonical implication text before cleanup.
/// @param minNumOperatorsKey         Minimum operator threshold for admission keys.
/// @param justificationSpan          Producer justification tag text.
/// @param originalImplicationCleanSpan Clean rule text for history citations.
/// @param validityNameSpan           Target validity scope spelling.
/// @param op                         Rule-index operation policy.
/// @param goalNearMiss               Near-miss marker flag.
/// @param installCtx                 Active install context.
/// @param copyCtx                    Out/storage for per-copy decoded spans and memo.
/// @return `true` if copy installation should continue; `false` when removal found remaining owners.
/// @invariant 0% heap; `copyCtx` address must remain stable through `finishHashMemoryCopy`.
/// @see beginHashMemoryInstall, finishHashMemoryCopy.
bool prepareHashMemoryCopy(
            const StrSpan* keyRun, int32_t keyN, StrSpan valueSpan,
            const StrSpan* remRun, int32_t remN,
            Memory& mb, int32_t pools,
            const int* levels, int32_t levelCount,
            StrSpan originalImplicationSpan, int minNumOperatorsKey,
            StrSpan justificationSpan, StrSpan originalImplicationCleanSpan,
            StrSpan validityNameSpan, const RuleIndexOp& op, bool goalNearMiss,
            HashMemoryInstallContext& installCtx, HashMemoryCopyContext& copyCtx);

/// @brief Finish installing or removing a single copy after the admission-map step.
///
/// @details
/// Records theorem-store arrival capture metadata when active, handles early arrival exit,
/// classifies rule shape (`isOrIntroInstall`, `isSubsetExclusionInstall`), appends the
/// whole-key join rule records (every copy, whatever its premise count, gets its head
/// record), and stages the copy's premise patterns. Never references `updateAdmissionMap`.
///
/// @param mb                     Owning logic block.
/// @param pools                  Target pool bitmask.
/// @param levels                 Normalized derivation levels array.
/// @param levelCount             Length of @p levels.
/// @param justificationSpan      Producer justification tag text.
/// @param captureAdmissionDemand Whether store-arrival capture probes single-marker demand.
/// @param op                     Rule-index operation policy.
/// @param installCtx             Active install context.
/// @param copyCtx                Per-copy state prepared by @ref prepareHashMemoryCopy.
/// @return Nothing.
/// @invariant 0% heap; never calls `updateAdmissionMap`.
/// @see beginHashMemoryInstall, prepareHashMemoryCopy.
void finishHashMemoryCopy(Memory& mb, int32_t pools,
            const int* levels, int32_t levelCount,
            StrSpan justificationSpan, bool captureAdmissionDemand,
            const RuleIndexOp& op,
            HashMemoryInstallContext& installCtx, HashMemoryCopyContext& copyCtx);

/// @brief Install a goal-driven marked-head implication: its present
///        premises imply the operator premise with `marker` in the output
///        slot (D-574).
///
/// @details
/// The goal-driven rule search (`IntegrationProcessor::forEachGoalDemandVariant`)
/// hands one qualifying operator premise of a rule whose head it bound to a
/// goal's missing expression: @p key holds the rule's premises that do not
/// name the operator premise's output, then the operator premise last. The
/// implication is installed as one admission-marker variant family
/// (`AdmissionMarkerBuilder::installAdmissionMarkerVariants`: every element
/// but the last is the key, @p markedArg the marked argument) into the
/// three pools of the integration route — all rules, local and new local,
/// so the new rule meets every visible statement once — with justification
/// `goalDemand`, which the marker branch of the firing site exempts from
/// the purity gate. A firing instantiates the head into the ordinary algebra
/// demand of the output (`drainAdmissionKeysAlgebra`), which wakes an
/// existence parked under the same key.
///
/// The install is a staging window of its own; inside an enclosing window
/// that window's closer flushes it.
///
/// @param mb        The owning LB (single-threaded seam).
/// @param key       The present premises, then the operator premise
///                  (`u_` form); spans stable across the call.
/// @param keyN      Their count; at least two, at most
///                  `MAX_ADMISSION_KEY_ELEMENTS + 1`.
/// @param markedArg The operator premise's output argument: once in the
///                  operator premise and in no present premise (asserted).
/// @param identity  The implication's identity text; with @p validity the
///                  owner of every index entry and LMV of the install.
/// @param validity  The install scope, an existing scope name.
/// @param stagePatterns Whether the present premises also become premise
///                  patterns of the install's owner, as an ordinary
///                  install stages them (I-300): a catch gate rule's
///                  facts must reach the request window although no
///                  other rule reads them
///                  (D-880). Off for the
///                  goal-driven demand variants.
/// @return Nothing.
/// @invariant Writes no originals chain; mints only through the marker
///            door; 0% heap.
/// @see AdmissionMarkerBuilder::installAdmissionMarkerVariants,
///      IntegrationProcessor::serveGoalNearMiss.
void installGoalDemandVariant(Memory& mb, const StrSpan* key, int32_t keyN,
            StrSpan markedArg, StrSpan identity, StrSpan validity, bool stagePatterns = false);

/// @brief Install a one-shot catcher of goal back tracking: the other
///        premises of a rule that concludes a wanted statement demand its
///        missing operator premise.
///
/// @details
/// The goal back tracking search (`GoalBacktrack::searchWanted`) hands the
/// bound premises of a rule whose head it bound to a wanted statement: @p key
/// holds every premise but the missing one, in chain order, then the missing
/// operator premise last. The catcher is the demand variant "every element
/// but the last ⇒ the last", the shape the near-miss pass of
/// `AdmissionMarkerBuilder::makeNormalizedKeysForAdmission` installs
/// (`installAdmissionMarkerVariants` with `ordis2Demand`): the missing premise
/// stays verbatim and is ground when the catcher fires. It is installed into
/// the three pools `installGoalDemandVariant` uses — all rules, local and new
/// local, so it meets every visible statement once — with justification
/// `goalBacktrack`, which the firing site treats like `goalDemand`. The
/// installed rule text is @p identity; its join records are owned by
/// `goalBacktrackCatcherOwner(identity, scope)`, a key no real rule can have,
/// and carry no rule ownership, so `removeGoalBacktrackCatcher` takes exactly
/// them out and no real rule's removal touches them. No premise pattern is
/// staged and no originals chain is written.
///
/// The install is a staging window of its own; inside an enclosing window
/// (`GoalBacktrack::CatcherInstallWindow`) that window's closer flushes it, so
/// the inner open and close only move the depth counter.
///
/// @param mb       The owning LB (single-threaded seam).
/// @param key      The other premises, then the missing premise; spans
///                 stable across the call.
/// @param keyN     Their count; at least two, at most
///                 `MAX_ADMISSION_KEY_ELEMENTS + 1`, so the other premises
///                 reach the storage cap of a rule (asserted).
/// @param identity The catcher's identity text; with @p validity the owner of
///                 its join records.
/// @param validity The install scope, an existing scope name.
/// @return The catcher's rule owner.
/// @invariant Writes no originals chain and no premise pattern; mints only
///            through the marker door; 0% heap.
/// @see removeGoalBacktrackCatcher, installGoalDemandVariant,
///      AdmissionMarkerBuilder::installAdmissionMarkerVariants.
RuleOwner installGoalBacktrackCatcher(Memory& mb, const StrSpan* key, int32_t keyN,
            StrSpan identity, StrSpan validity);

/// @brief Remove a one-shot catcher of goal back tracking from the join
///        store.
///
/// @details
/// The exact removal the catcher's install supports. The admission-marker
/// builder's removal policy writes nothing for a variant (its records leave by
/// their owner), so the install's own enumeration under a removing
/// `RuleIndexOp` reduces to taking every join record of the catcher's owner
/// out of the three pools it entered (`JoinRuleStore::kill`), as the removal
/// of a copy does for the copy's records. The catcher's records carry no rule
/// ownership, so no other rule's ownership is released or touched.
///
/// @param mb    The owning LB (single-threaded seam).
/// @param owner The catcher's rule owner (`installGoalBacktrackCatcher`).
/// @return How many join records left a pool.
/// @invariant Touches only the records of @p owner; 0% heap.
/// @see installGoalBacktrackCatcher, JoinRuleStore::kill.
int32_t removeGoalBacktrackCatcher(Memory& mb, RuleOwner owner);

/// @brief The owner key of a goal back tracking catcher: one no real rule
///        can have.
///
/// @details
/// A real rule's join records are owned by `packRuleOwner` of its copy text's
/// `ruleInterner` id and its scope, and `JoinRuleStore::kill` takes out every
/// record of an owner. A catcher whose identity text equals the text of a
/// real rule at the same scope must therefore not share that owner: the
/// catcher's owner is `packRuleOwner` of the `ruleInterner` id of
/// `kGoalBacktrackCatcherOwnerPrefix` followed by the identity text, and the
/// prefix (it holds spaces) is no rule text. The installed rule text stays the
/// identity text.
///
/// @param mb       The owning LB (single-threaded seam; mints the owner
///                 text on first use).
/// @param identity The catcher's identity text (a span outside the rule
///                 interner, stable across the call).
/// @param scope    The install scope (nonzero, asserted).
/// @return The catcher's owner key.
/// @invariant Mints only the prefixed text into `ruleInterner`; 0% heap.
/// @see installGoalBacktrackCatcher, GoalBacktrack::drainCatcherFirings.
static RuleOwner goalBacktrackCatcherOwner(Memory& mb, StrSpan identity, NameId scope);

/// @brief The prefix of a catcher's owner text: holds spaces, so it is no
///        rule text.
static constexpr const char* kGoalBacktrackCatcherOwnerPrefix = "goal backtrack catcher ";

private:
/// @brief Collect the `u_`-prefixed "remaining" argument names of an
///        expression, with the `u_` prefix stripped, as zero-copy slices.
///
/// @details Scans every `[...]` argument block NOT immediately preceded by `>`
///          (a `>[...]` block is the forbidden zone for `u_` and is only
///          asserted clean). Each comma-separated, trimmed token beginning with
///          `u_` yields one output slice `token[2:]` — a `StrSpan` into the
///          caller's `str` bytes, so the slices live exactly as long as `str`.
///          Duplicates are emitted in scan order; the caller dedups (typically
///          by inserting into a `std::set<std::string>`), which is why this
///          routine owns no container and is 0% heap. The lexical scan is the
///          byte-exact twin of the former `std::sregex_iterator` over
///          `\[([^\]]*)\]` (see `extract_remaining_args_matches_regex_oracle`),
///          and the forbidden-zone / additional-`u_` invariants are asserted
///          exactly as before.
///
/// @param str Expression to scan (borrowed; slices point into it).
/// @param out Caller-provided array receiving the `u_`-stripped slices.
/// @param cap Capacity of `out`; overflow asserts (Rule 19 tripwire).
/// @return Number of slices written to `out[0..return)` (duplicates possible).
///
/// @invariant No token inside a `>[...]` block starts with `u_`; a `u_` token
///            contains no further `u_` substring — both asserted.
/// @see The caller `addExprToMemoryBlock` builds the deduped `std::set` for
///      `addToHashMemory`.
int32_t extractRemainingArgs(StrSpan str, StrSpan* out, int32_t cap);

public:
/// @brief Match a rule's implication chain against every integration admission trigger
///        currently filed on `mb.overallHashMemory.triggersForAdmissionSetIntegration`.
/// @details Extracted so both `addToHashMemory` and precompiled store arrivals execute
///          the identical sorted decoded-lex trigger walk with 0% heap.
/// @param mb       Owning block.
/// @param implRun  Ordered premises followed by head (`implRunN` spans).
/// @param implRunN Count of spans in `implRun`.
/// @return Nothing.
void applyAdmissionTriggersForChain(Memory& mb, const StrSpan* implRun, int32_t implRunN);

/// @brief Access the bound unary rule memory component.
/// @return Mutable reference to `unaryMemory`.
UnaryRuleMemory& unary() { return unaryMemory; }

/// @brief Access the bound admission memory component.
/// @return Mutable reference to `admissionMemory`.
AdmissionMemory& admission() { return admissionMemory; }
private:

AdmissionMarkerBuilder& admissionMarkers;
HashRuleClassifier& hashRuleClassifier;
const ProverParameters& parameters;
UnaryRuleMemory& unaryMemory;
AdmissionMemory& admissionMemory;
};
}
#include "../logical_block/admission_memory.hpp"
namespace gl {

// ==== Rule-index staging (D-333) ==============
        //
        // A direct install door writes one record into a dense CSR pool per
        // call — O(pool tail) each. The install path calls the staging twins
        // below instead; the flush rewrites each touched map ONCE
        // (HashMap::assignAllRunsGenerated) with every key's run merged. The
        // removal path keeps the direct doors and flushes first.























        /// @brief Split an expanded implication text into the spans
        ///        `addToHashMemory` takes — the premise chain, the head and the
        ///        sorted-unique remaining-arg run — the one decomposition the
        ///        install door and the removal share.
        ///
        /// @details
        /// `extractKeyValueKeyScratch` copies the key half onto @p kvArena (the
        /// remaining-arg slices point into that copy, so the caller frames
        /// @p kvArena with a `ScratchScope` that outlives every use of
        /// @p remKeyRun); `extractRemainingArgs` yields the args, inserted
        /// sorted-unique; `disintegrateImplicationSpans` slices the chain
        /// elements and the head straight out of @p impStr (caller-stable).
        /// Zero heap.
        ///
        /// @param impStr     The expanded implication text (stable for the call).
        /// @param kvArena    The string-tier scratch arena for the key copy.
        /// @param chainRun   Out: the premise spans (`MAX_ADMISSION_KEY_ELEMENTS` cap).
        /// @param chainRunN  Out: their number.
        /// @param headSpan   Out: the head span.
        /// @param remKeyRun  Out: the sorted-unique remaining-arg spans
        ///                   (`MAX_ADMISSION_REM_ARGS` cap).
        /// @param remKeyRunN Out: their number.
        /// @see `addToHashMemory`, `removeRuleFromHashMemory`,
        ///      `addExprToMemoryBlock` (the install door).
inline void HashRuleInstaller::decomposeImplicationForInstall(StrSpan impStr, ScratchArena& kvArena,
                                            StrSpan* chainRun, int32_t& chainRunN,
                                            StrSpan& headSpan,
                                            StrSpan* remKeyRun, int32_t& remKeyRunN) {
            const ScratchString kyS = ce::extractKeyValueKeyScratch(impStr, kvArena);
            StrSpan remainingArgsSpans[ExecutionParameters::MAX_KEY_SLOTS];
            const int32_t remainingArgsN = extractRemainingArgs(
                StrSpan(kyS), remainingArgsSpans, ExecutionParameters::MAX_KEY_SLOTS);
            remKeyRunN = 0;
            for (int32_t i = 0; i < remainingArgsN; ++i) {
                const StrSpan v = remainingArgsSpans[i];
                int32_t lo = 0, hi = remKeyRunN; bool dup = false;
                while (lo < hi) {
                    const int32_t mid = (lo + hi) / 2;
                    const int c = compareSpans(remKeyRun[mid], v);
                    if (c == 0) { dup = true; break; }
                    if (c < 0) lo = mid + 1; else hi = mid;
                }
                if (dup) continue;
                assert(remKeyRunN < ExecutionParameters::MAX_ADMISSION_REM_ARGS
                    && "decomposeImplicationForInstall: rem run exceeds cap");
                for (int32_t z = remKeyRunN; z > lo; --z) remKeyRun[z] = remKeyRun[z - 1];
                remKeyRun[lo] = v; ++remKeyRunN;
            }
            chainRunN = 0;
            ce::disintegrateImplicationSpans(impStr, headSpan,
                [chainRun, &chainRunN](StrSpan keySpan, const StrSpan*, int32_t) {
                    assert(chainRunN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                        && "decomposeImplicationForInstall: chain run exceeds cap");
                    chainRun[chainRunN++] = keySpan;
                });
        }

/// @brief Remove one installed rule's ownership from every index of
        ///        one rule pool of the block and from its join
        ///        records — the removal entry point.
        ///
        /// @details
        /// Decomposes the expanded implication exactly as the install door did
        /// and re-runs `addToHashMemory` under `RuleIndexOp::Remove` for the
        /// pool: every chain (the pool of all rules only) and premise pattern
        /// (not in the mailed pool) the install
        /// visited loses this rule's owner (first visit only, through the
        /// caller-owned @p visited set, reset here). The enumeration first
        /// releases the rule's ownership in its join
        /// records (`JoinRuleStore::releaseCopyOwner`): a record another rule
        /// still owns keeps its entries and join records; a record left
        /// rule-less loses this owner everywhere and its join records leave
        /// the pool (`JoinRuleStore::kill`); the caller finishes the apply with `finishRuleRemovals`,
        /// which erases the owner-less entries. The visited set MUST live on
        /// an arena other than the enumeration's per-slot gen-scratch arena
        /// (the enumeration frames that arena with mark/pop and would free
        /// its pages). Single-threaded seam only.
        ///
        /// The replay passes the install's own route arguments, because the
        /// admission-key passes depend on them (the ordis2 demand variants
        /// need fewer premises for an implication than for an integration
        /// rule): @p installedAs `implication` replays the install door
        /// (`addExprToMemoryBlock`: the configured admission depth,
        /// secondary number and minimum operator count), `integration`
        /// replays the integration installs
        /// (`CompactRuleProcessor::installIntegrationCompact`: all zero).
        ///
        /// @param mb          The LB.
        /// @param pool        The pool the rule was installed into (one
        ///                    `JoinRuleStore` pool bit).
        /// @param impStr      The expanded implication text (the LMV's original).
        /// @param impValidity The install scope name.
        /// @param visited     The per-removal visited-entry set (reset here).
        /// @param onlyIfPresent Probe first: a transient pool (the new local
        ///                    or the mailed pool) may have been reset since
        ///                    the install; absent means nothing to remove.
        /// @param installedAs The install route: `implication` (the door) or
        ///                    `integration`; asserted to be one of the two.
        /// @param goalNearMiss The rule was installed as a root goal's flat
        ///                    integration rule: the replay also removes its
        ///                    near-miss demand variants
        ///                    (D-574); only
        ///                    with @p installedAs `integration` (asserted).
        /// @return `true` when the removal ran; `false` when @p onlyIfPresent
        ///         found the rule absent from the pool.
        /// @see `addToHashMemory`, `RuleIndexOp`, `finishRuleRemovals`.
inline bool HashRuleInstaller::removeRuleFromHashMemory(Memory& mb, int32_t pool,
                                      StrSpan impStr, StrSpan impValidity,
                                      ColdHashSet<BytesKeyStore>& visited,
                                      bool onlyIfPresent,
                                      RuleJustification installedAs,
                                      bool goalNearMiss) {
            assert((pool == JoinRuleStore::kPoolAll || pool == JoinRuleStore::kPoolLocal
                    || pool == JoinRuleStore::kPoolNewLocal || pool == JoinRuleStore::kPoolMailed)
                && "removeRuleFromHashMemory: a removal leaves one pool");
            assert((installedAs == RuleJustification::implication
                    || installedAs == RuleJustification::integration)
                && "removeRuleFromHashMemory: a rule is installed by the door or by integration");
            assert((!goalNearMiss || installedAs == RuleJustification::integration)
                && "removeRuleFromHashMemory: only an integration rule carries near-miss variants");
            // A removal reads and rewrites the index runs directly: every
            // staged install of the pool's index materializes first. The
            // mailed pool keeps no index.
            if (pool == JoinRuleStore::kPoolAll)
                gl::HashRuleIndex::flushRuleIndexStagingFor(mb.overallHashMemory);
            else if (pool != JoinRuleStore::kPoolMailed)
                gl::HashRuleIndex::flushRuleIndexStagingFor(mb.lbMemory.premisePatternsOfPool(pool));
            const unsigned kvSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : scratchArenas().slotCount() - 1;
            ScratchArena& kvArena = scratchArenas().forSlot(kvSlot);
            ScratchScope kvScope(kvArena);
            StrSpan chainRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t chainRunN = 0;
            StrSpan headSpan;
            StrSpan remKeyRun[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            int32_t remKeyRunN = 0;
            decomposeImplicationForInstall(impStr, kvArena, chainRun, chainRunN,
                                           headSpan, remKeyRun, remKeyRunN);
            if (onlyIfPresent) {
                // A transient pool (the new local or the mailed pool) is
                // emptied per burst: the rule is there only if installed
                // since the last reset — then it owns its record in the pool
                // (`JoinRuleStore::copyRuleOwners`); the rule's own ownership,
                // not the record's presence, decides — another rule may own the
                // same rule text here.
                const int32_t ruleId = mb.ruleInterner.lookup(impStr);
                const NameId vid = mb.nameMap.lookup(impValidity);
                if (ruleId == 0 || vid == 0) return false;
                const RuleOwner ruleOwner = packRuleOwner(ruleId, vid);
                RuleOwner owners[JoinRuleStore::kMaxCopyRuleOwners];
                const int32_t ownerCount = mb.joinRules.copyRuleOwners(ruleOwner, pool,
                    owners, JoinRuleStore::kMaxCopyRuleOwners);
                bool present = false;
                for (int32_t j = 0; j < ownerCount && !present; ++j) present = owners[j] == ruleOwner;
                if (!present) return false;
            }
            visited.resetToFresh();
            RuleIndexOp op;
            op.kind = RuleIndexOp::Kind::Remove;
            op.visited = &visited;
            const bool integration = installedAs == RuleJustification::integration;
            this->addToHashMemory(chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN,
                mb, pool, nullptr, 0, impStr,
                integration ? 0 : parameters.maxIterationNumberVariable,
                integration ? 0 : parameters.standardMaxSecondaryNumber, false,
                integration ? 0 : parameters.minNumOperatorsKey,
                integration ? StrSpan("integration", 11) : StrSpan("implication", 11), false,
                impStr, impValidity, op, goalNearMiss, false);
            return true;
        }

/// @brief Finish an apply's rule removals: erase the owner-less index
        ///        entries of the block's overall memory and of its local and
        ///        new local premise patterns.
        ///
        /// @details
        /// Per index, in that order, the staged installs materialize first
        /// (`flushRuleIndexStagingFor`), then the owner-less sweep runs when
        /// a removal flagged the index (`eraseOwnerlessEntries`,
        /// `eraseOwnerlessPremisePatterns`). The mailed pool keeps no index.
        ///
        /// @param mb      The LB.
        /// @param gArena  Per-slot gen-scratch arena.
        /// @return Nothing.
        /// @see `removeRuleFromHashMemory`, `eraseOwnerlessEntries`.
inline void HashRuleInstaller::finishRuleRemovals(Memory& mb, ScratchArena& gArena) {
            // The compaction reads and rewrites the runs: every staged install
            // of an index (the apply's canonical expansions) materializes
            // first, so a key an install re-owned survives the sweep exactly as
            // it does on the sequential path.
            gl::HashRuleIndex::flushRuleIndexStagingFor(mb.overallHashMemory);
            gl::HashRuleIndex::eraseOwnerlessEntries(mb.overallHashMemory, gArena);
            const int32_t pools[2] = { JoinRuleStore::kPoolLocal, JoinRuleStore::kPoolNewLocal };
            for (const int32_t pool : pools) {
                PremisePatternMap& patterns = mb.lbMemory.premisePatternsOfPool(pool);
                gl::HashRuleIndex::flushRuleIndexStagingFor(patterns);
                gl::HashRuleIndex::eraseOwnerlessPremisePatterns(patterns,
                    mb.lbMemory.premisePatternsOwnerlessPending(pool), gArena);
            }
        }
}
