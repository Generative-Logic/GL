/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "theorem_store.hpp"
#include "../memory.hpp"
#include "../memory_infra/witness_names.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../logical_block/statement_knowledge.hpp"
#include "../logical_block/implication_subproof_outcome.hpp"
#include "../logical_block/or_introduction_rules.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../logical_block/scope_type_resolver.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../logical_block/canonical_template_matcher.hpp"
#include "../logical_block/rejected_source_memory.hpp"
#include "../logical_block/integration_instruction_builder.hpp"
#include "../compiler/implication_builder.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../infra/rt_tracker.hpp"
#include "../logical_block/equivalence_queries.hpp"
#include "../logical_block/logical_block_work_queue.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string_view>
namespace gl {
class AdmissionMemory;
class CompactRuleProcessor;
class DisintegrationProcessor;
class HashRuleInstaller;
class ImplicationSubproofs;
class RejectedSourceReplay;
class StatementMemory;
class UnaryIntegrationProcessor;
namespace tests { struct IntegrationProcessorFixture; }

/// @brief The canonical argument at a scope, the one definition the phase-3
///        passes of `IntegrationProcessor` compare and spell arguments by.
///
/// @details
/// Initializes @p scope's canonical class view
/// (`Canonicalizer::initializeCanonicalScope`, a lookup when the view exists;
/// an initialized scope always has its bucket in
/// `Memory::canonicalEquivalenceClassesMap`, asserted). When the view holds
/// a class (a non-empty run), the argument's representative in its complete
/// class at the scope (`CanonicalTemplateMatcher::canonicalArgumentAtScope`)
/// is returned; otherwise the argument stands. Two arguments are equal at a
/// scope exactly when their canonical arguments there are equal. The
/// witnessed-existence pass spells its fact rows and its candidates with it
/// (`IntegrationProcessor::prepareWitnessedAtomicExistences`).
///
/// @param mb Owning block.
/// @param canonicalizer Builds the scope's class view when it is missing.
/// @param canonicalTemplates Reads the representative from the view.
/// @param argument A bare argument.
/// @param scope The scope (nonzero).
/// @return The representative's name (a span of the block's name map) or
///         @p argument itself.
/// @invariant Mints nothing into the name map; zero heap; may write the
///            scope's class view once (`initializeCanonicalScope`).
/// @see IntegrationProcessor::prepareWitnessedAtomicExistences.
StrSpan phase3CanonicalArgument(Memory& mb, Canonicalizer& canonicalizer,
    CanonicalTemplateMatcher& canonicalTemplates, StrSpan argument, NameId scope);

/// @brief Integration Processor operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class IntegrationProcessor {
friend struct tests::IntegrationProcessorFixture;
public:
/// @brief Bind inputs for integration processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionPolicy Borrowed AdmissionPolicy interface or state; must outlive this component.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param integrationBuilder Borrowed IntegrationInstructionBuilder interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param scopeTypes Borrowed ScopeTypeResolver interface or state; must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @param disintegrationProcessor Borrowed DisintegrationProcessor interface or state; must outlive this component.
/// @param hashRuleInstaller Borrowed HashRuleInstaller interface or state; must outlive this component.
/// @param implicationSubproofs Borrowed ImplicationSubproofs interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param unaryIntegrationProcessor Borrowed UnaryIntegrationProcessor interface or state; must outlive this component.
/// @param compactRuleProcessor Borrowed CompactRuleProcessor interface or state; must outlive this component.
/// @param equivalenceQueries Borrowed EquivalenceQueries interface (the class-aware known probe of the known-part checks); must outlive this component.
/// @return None; construction binds the supplied references.
IntegrationProcessor(AdmissionPolicy& admissionPolicy, CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, IntegrationInstructionBuilder& integrationBuilder, const ProverParameters& parameters, ScopeTypeResolver& scopeTypes, AdmissionMemory& admissionMemory, DisintegrationProcessor& disintegrationProcessor, HashRuleInstaller& hashRuleInstaller, ImplicationSubproofs& implicationSubproofs, RejectedSourceReplay& rejectedSourceReplay, StatementMemory& statementMemory, UnaryIntegrationProcessor& unaryIntegrationProcessor, CompactRuleProcessor& compactRuleProcessor, EquivalenceQueries& equivalenceQueries);

/// @brief Whether every span in `[args, args + argN)` starts with `"u_"`.
/// @details Scans argument tokens sequentially and returns false at the first token lacking the `"u_"` prefix.
/// @param args Array of argument spans (may be `nullptr` when @p argN is zero).
/// @param argN Number of argument spans.
/// @return True iff all @p argN spans begin with `"u_"`.
/// @invariant Pure read; allocates and mints nothing.
/// @see decodeOriginalChain, prepareIntegrationCore2.
static inline bool allSpansPrefixedWithU(const StrSpan* args, int32_t argN) {
    for (int32_t a = 0; a < argN; ++a)
        if (!startsWithSpan(args[a], "u_", 2)) return false;
    return true;
}

/// @brief Visit each distinct repeated span in @p spans in first-occurrence order.
/// @details Scans @p spans without allocation, invokes @p visit once per token occurring more than once, and stops early returning false when @p visit returns false.
/// @tparam Visit Callable `bool(StrSpan repeatedSpan)`.
/// @param spans Input argument span array (may be null only when @p count is zero).
/// @param count Number of entries in @p spans.
/// @param visit Callback invoked once per distinct repeated span; returning false stops traversal.
/// @return True iff @p visit returned true for every distinct repeated span.
/// @invariant Pure read; allocates and mints nothing.
/// @see allSpansPrefixedWithU, prepareIntegrationCore2.
template<class Visit>
static inline bool forEachRepeatedSpan(const StrSpan* spans, int32_t count, Visit&& visit) {
    assert(count >= 0 && (count == 0 || spans != nullptr)
        && "forEachRepeatedSpan: count must be non-negative and non-empty array non-null");
    for (int32_t a = 0; a < count; ++a) {
        bool seenBefore = false;
        for (int32_t b = 0; b < a; ++b)
            if (equalSpans(spans[a], spans[b])) { seenBefore = true; break; }
        if (seenBefore) continue;
        for (int32_t b = a + 1; b < count; ++b) {
            if (equalSpans(spans[a], spans[b])) {
                if (!visit(spans[a])) return false;
                break;
            }
        }
    }
    return true;
}

/// @brief Decode rule-chain @p chainId from @p src into caller span array @p out.
/// @details Reads the `IdVecKeyView` stored at `src.overallHashMemory.originals.inner().keyAt(chainId)`, asserts element count is within @p cap, and decodes each rule id through `src.ruleInterner.decodeView`.
/// @param src     Logic block owning the rule chain and `ruleInterner`.
/// @param chainId 1-based chain identifier in `src.overallHashMemory.originals`.
/// @param out     Caller buffer receiving decoded element spans.
/// @param cap     Capacity of @p out (asserted `count <= cap`).
/// @return Number of decoded elements written to @p out.
/// @invariant Zero heap allocation; mints nothing; returned spans borrow `src.ruleInterner`.
/// @see prepareIntegrationCore2, allSpansPrefixedWithU.
static inline int32_t decodeOriginalChain(const Memory& src, int32_t chainId, StrSpan* out, int32_t cap) {
    const IdVecKeyView kv = viewIdVecKey(src.overallHashMemory.originals.inner().keyAt(chainId));
    const int32_t count = kv.count();
    assert(count <= cap && "decodeOriginalChain: implication chain exceeds caller capacity");
    for (int32_t i = 0; i < count; ++i) out[i] = src.ruleInterner.decodeView(kv.idAt(i));
    return count;
}

/// @brief Find the index of the entity in @p wi whose signature equals @p signature, or `-1`.
/// @details Scans `[0, wi.entityCount())` linearly returning the first matching signature regardless of category.
/// @param wi        Loaded work instruction; read only.
/// @param signature Target entity signature span.
/// @return Zero-based entity index in `[0, wi.entityCount())`, or `-1` when absent.
/// @invariant Pure read; allocates and mints nothing.
/// @see markReachableInstructionEntities, holdConsumersOfUnprovedOutputs, holdDefinitionsOfComputedCompounds,
///      retireInstructionsInsideComputedCompounds.
static inline int32_t findEntityBySignature(const WorkInstruction& wi, StrSpan signature) {
    const int32_t entityN = wi.entityCount();
    for (int32_t c = 0; c < entityN; ++c)
        if (equalSpans(wi.signature(c), signature)) return c;
    return -1;
}

/// @brief Bind a rule head's arguments against a target expression, optionally leaving one open slot.
/// @details Verifies fixed `u_` head tokens, consistently binds repeated rule variables (writing `"u_"`-prefixed replacement values onto @p strArena when @p targetUPrefixed is false), and rejects heads where the open-slot variable also appears fixed or at another position.
/// @param headArgs        Head expression arguments.
/// @param headArgN        Number of head arguments (asserted equal to @p targetArgN).
/// @param targetArgs      Target expression arguments to match against.
/// @param targetArgN      Number of target arguments.
/// @param openSlot        Zero-based slot left unbound for the open variable, or `-1` when fully ground.
/// @param targetUPrefixed True when non-open @p targetArgs already carry `"u_"` prefixes.
/// @param strArena        String-tier scratch arena receiving prefixed binding values when needed.
/// @param bind            Output array receiving variable replacements (`StrReplacement`).
/// @param bindN           Output replacement count.
/// @param openVar         Output span of the head variable at @p openSlot (empty when @p openSlot < 0).
/// @return True iff the rule head unifies consistently with @p targetArgs.
/// @invariant Mints nothing; asserts matching arities within `MAX_ARITY`.
/// @see forEachGoalDemandVariant, ruleComputesCompound.
static bool bindRuleHeadToTarget(const StrSpan* headArgs, int32_t headArgN,
            const StrSpan* targetArgs, int32_t targetArgN, int32_t openSlot, bool targetUPrefixed,
            ScratchArena& strArena, StrReplacement* bind, int32_t& bindN, StrSpan& openVar) {
            assert(headArgN == targetArgN && headArgN <= ExecutionParameters::MAX_ARITY
                && "bindRuleHeadToTarget: head and target arities must match within MAX_ARITY");
            assert((openSlot == -1 || (openSlot >= 0 && openSlot < headArgN)) && bind != nullptr
                && "bindRuleHeadToTarget: invalid openSlot or null bind output");
            bindN = 0;
            openVar = StrSpan();
            for (int32_t i = 0; i < headArgN; ++i) {
                const StrSpan h = headArgs[i];
                if (i == openSlot) {
                    if (startsWithSpan(h, "u_", 2)) return false;
                    for (int32_t b = 0; b < bindN; ++b)
                        if (equalSpans(bind[b].key, h)) return false;
                    openVar = h;
                    continue;
                }
                if (openSlot >= 0 && openVar.len > 0 && equalSpans(h, openVar)) return false;
                if (startsWithSpan(h, "u_", 2)) {
                    const StrSpan expected = targetUPrefixed ? h : StrSpan(h.ptr + 2, h.len - 2);
                    if (!equalSpans(expected, targetArgs[i])) return false;
                    continue;
                }
                int32_t prior = -1;
                for (int32_t b = 0; b < bindN && prior < 0; ++b)
                    if (equalSpans(bind[b].key, h)) prior = b;
                if (prior >= 0) {
                    const StrSpan boundVal = bind[prior].value;
                    const StrSpan expected = targetUPrefixed ? boundVal : StrSpan(boundVal.ptr + 2, boundVal.len - 2);
                    if (!equalSpans(expected, targetArgs[i])) return false;
                    continue;
                }
                const StrSpan value = targetUPrefixed ? targetArgs[i]
                    : StrSpan(concatScratch(strArena, { StrSpan("u_", 2), targetArgs[i] }));
                bind[bindN++] = StrReplacement{ h, value };
            }
            return true;
        }

/// @brief Compute entity reachability from unreferenced roots inside @p wi under @p expandEntity.
/// @details Marks entities referenced as elements by distinct entities, seeds `reached` for non-held unreferenced roots, and iterates to a fixed point invoking @p expandEntity for each newly reached entity to propagate reachability to child entity indices.
/// @tparam ExpandFn Callable `void(int32_t parentEntity, auto&& reach)` invoking `reach(childIndex)` for unblocked children.
/// @param wi            Loaded instruction; read only (`entityCount <= MAX_INSTRUCTION_ENTITIES` asserted).
/// @param initiallyHeld Optional pre-held flags per entity (may be `nullptr`); held entities are never seeded or reached.
/// @param reached       Output boolean flags sized at least `wi.entityCount()`.
/// @param expandEntity  Callback expanding entity `parentEntity` to its unblocked child entities.
/// @return Nothing.
/// @invariant Deterministic fixed-point traversal; allocates and mints nothing.
/// @see findEntityBySignature, holdConsumersOfUnprovedOutputs, holdDefinitionsOfComputedCompounds.
template <typename ExpandFn>
static inline void markReachableInstructionEntities(const WorkInstruction& wi, const bool* initiallyHeld,
        bool* reached, ExpandFn&& expandEntity) {
    constexpr int32_t kMax = ExecutionParameters::MAX_INSTRUCTION_ENTITIES;
    const int32_t entityN = wi.entityCount();
    assert(entityN <= kMax && "markReachableInstructionEntities: entity count exceeds instruction table");
    bool listed[kMax] = {};
    for (int32_t p = 0; p < entityN; ++p)
        for (int32_t j = 0; j < wi.elemCount(p); ++j) {
            const int32_t c = findEntityBySignature(wi, wi.elemAt(p, j));
            if (c >= 0 && c != p) listed[c] = true;
        }
    bool expanded[kMax] = {};
    for (int32_t e = 0; e < entityN; ++e)
        reached[e] = !listed[e] && (initiallyHeld == nullptr || !initiallyHeld[e]);
    for (bool changed = true; changed;) {
        changed = false;
        for (int32_t p = 0; p < entityN; ++p) {
            if (!reached[p] || expanded[p]) continue;
            expanded[p] = true;
            changed = true;
            expandEntity(p, [&](int32_t child) {
                if (child >= 0 && (initiallyHeld == nullptr || !initiallyHeld[child]))
                    reached[child] = true;
            });
        }
    }
}

/// @brief Check whether a uniquely definable single-open expression already matches an active version at scope.
/// @details Validates positive shape, unique non-fixed argument at a `uniquelyDefinableIndices` slot, resolves @p validityName (falling back to `MAIN_ID` iff @p fallbackToMain), initializes canonical classes at the resolved scope, precomputes canonical non-open arguments, and delegates candidate iteration to @p walkCandidates.
/// @tparam CandidateWalkFn Callable `bool(StrSpan core, NameId scope, auto&& matchesCandidate)`.
/// @param expression             Positive expression text under check.
/// @param unchangeableArgsSorted Sorted-unique span array of fixed arguments.
/// @param unchangeableArgN       Length of @p unchangeableArgsSorted.
/// @param mb                     Owning logic block.
/// @param validityName           Target scope spelling.
/// @param fallbackToMain         True to fall back to `NameMap::MAIN_ID` when unregistered; false asserts registration.
/// @param walkCandidates         Callback walking candidate expressions and returning `matchesCandidate(...)`.
/// @return True iff @p walkCandidates finds a class-equivalent version.
/// @invariant Mints at most canonical scope view when not already cached.
/// @see premiseVersionSettlesMarkedGoal, knownVersionSettlesMarkedPremise.
template <typename CandidateWalkFn>
bool settledByUniquelyDefinableVersion(StrSpan expression,
            const StrSpan* unchangeableArgsSorted, int32_t unchangeableArgN, Memory& mb,
            StrSpan validityName, bool fallbackToMain, CandidateWalkFn&& walkCandidates) {
            if (expression.len == 0 || expression.ptr[0] != '(') return false;
            StrSpan exprArgs[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(expression, exprArgs, ExecutionParameters::MAX_ARITY);
            int32_t open = -1;
            for (int32_t i = 0; i < argN; ++i) {
                if (spanSetContains(unchangeableArgsSorted, unchangeableArgN, exprArgs[i])) continue;
                if (open >= 0) return false;
                open = i;
            }
            if (open < 0) return false;

            const StrSpan core = extractExpressionUniversalSpan(expression);
            const StaticCoreConfig* cfg = this->definitions.staticImage().coreConfig(core);
            if (cfg == nullptr) return false;
            bool isUnique = false;
            for (const int32_t idx : cfg->uniquelyDefinableIndices)
                if (idx == open) { isUnique = true; break; }
            if (!isUnique) return false;

            const NameId registered = mb.nameMap.lookup(validityName);
            assert((fallbackToMain || registered != 0)
                && "settledByUniquelyDefinableVersion: the firing scope must be registered when fallbackToMain is false");
            const NameId scope = registered != 0 ? registered : NameMap::MAIN_ID;
            canonicalizer.initializeCanonicalScope(mb, scope);

            StrSpan exprCanonical[ExecutionParameters::MAX_ARITY];
            for (int32_t i = 0; i < argN; ++i)
                if (i != open)
                    exprCanonical[i] = canonicalTemplates.canonicalArgumentAtScope(mb, exprArgs[i], scope);

            const auto matchesCandidate = [&](StrSpan candidate) -> bool {
                StrSpan candArgs[ExecutionParameters::MAX_ARITY];
                const int32_t candN = getArgsSpans(candidate, candArgs, ExecutionParameters::MAX_ARITY);
                assert(candN == argN
                    && "settledByUniquelyDefinableVersion: a candidate with the expression's core has another arity");
                for (int32_t i = 0; i < argN; ++i) {
                    if (i == open) continue;
                    if (!equalSpans(exprCanonical[i], canonicalTemplates.canonicalArgumentAtScope(mb, candArgs[i], scope)))
                        return false;
                }
                return true;
            };
            return walkCandidates(core, scope, matchesCandidate);
        }

/// @brief Canonicalize @p premise at @p scope and park it under `kJointParkCategory` in `rejectedMapSubproof`.
/// @details Computes canonical admission text onto worker string scratch and delegates insertion to `ImplicationSubproofs::parkSingleEntitySubproof`.
/// @param mb           Owning logic block.
/// @param scope        Registered preparation scope identifier.
/// @param validityName Preparation scope spelling.
/// @param premise      Compound premise text to park.
/// @param gates        Gating premise spans recorded in the park entity.
/// @param gateN        Number of gating premises in @p gates.
/// @param rootGoal     The driving goal stored as both `markedGoal` and `goal`: the
///                     goal of a necessity park (D-731), empty for a hypothesis
///                     premise park (D-730).
/// @return Nothing.
/// @invariant Mints only the park key and record; scratch frames unwind before return.
/// @see deferHypothesisPremiseForJointMatch, deferNecessityPremise.
void parkJointPremise(Memory& mb, NameId scope, StrSpan validityName, StrSpan premise,
        const StrSpan* gates, int32_t gateN, StrSpan rootGoal = StrSpan());

/// @brief Run CNFE for every open goal over the rule chains no earlier
        ///        rescan visited.
        ///
        /// @details
        /// Every goal has been visited against chains 1..goalScanChainMark,
        /// so each goal is visited from the first chain above the mark; the
        /// mark is raised to the chain count seen at entry when the walk ends.
        /// Without new chains no goal is visited, but the unary-demand
        /// transfer runs once when goals exist. Goals are walked in the sorted
        /// order of their decoded statement and scope (I-87). Called by the
        /// door after it installs implications and by the unary composition
        /// drain after it installs composed rules.
        ///
        /// @param memoryBlock The owning LB.
        /// @return Nothing.
        /// @invariant Zero heap; the chain map never shrinks during the walk
        ///            (I-60).
        /// @see checkNecessityForEquality, HashMemory::goalScanChainMark,
        ///      drainUnaryComposition.
void rescanGoalsAgainstNewChains(Memory& memoryBlock);

/// @brief Tier-2 inner twin of @ref rescanGoalsAgainstNewChains sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Scans goals in `intToBeProved` across new chains via `checkNecessityForEqualityNoDrain` without creating a top-level work queue.
/// @param memoryBlock The owning logic block.
/// @return Nothing.
/// @invariant Zero heap; the chain map never shrinks during the walk (I-60).
/// @see rescanGoalsAgainstNewChains, checkNecessityForEqualityNoDrain, StatementMemory::drainWorkQueue.
void rescanGoalsAgainstNewChainsNoDrain(Memory& memoryBlock);

/// @brief Forwarder draining @p q through `StatementMemory::drainWorkQueue`.
/// @details Exposes work-queue draining on `IntegrationProcessor` so sibling components holding only an `IntegrationProcessor&` (such as `AdmissionMemory`) can drain work queues without depending on `StatementMemory` visibility in their headers.
/// @param q Active work queue bound to the calling worker slot.
/// @return Nothing.
/// @invariant `activeWorkQueueSlot() == &q` on entry and `q.empty()` on return.
/// @see StatementMemory::drainWorkQueue, AdmissionMemory::drainWorkQueue.
void drainWorkQueue(LogicalBlockWorkQueue& q);

/// @brief Whether an integration compact carrier is already installed at
        ///        the scope (or optionally at any strict ancestor).
        ///
        /// @details
        /// Non-minting carrier lookup over `Memory::compactExpansions`
        /// (`CompactRuleProcessor::carrierKinds`). Used by
        /// `prepareIntegrationCore2` Case B on occupied-witness existence
        /// continuations to tell apart a new witness (whose occupied
        /// introduction rule is not yet installed) from an already-covered
        /// witness or universal bound-witness (`OneLevel`) rule
        /// (`D-1003`).
        ///
        /// @param mb               Owning logic block.
        /// @param cleanCompact     Unprefixed compact implication text (`u_` stripped).
        /// @param validityName     Target installation scope name.
        /// @param includeAncestors When true, checks strict ancestor scopes of
        ///                         @p validityName as well (`continuation` path).
        /// @return True iff an integration carrier for @p cleanCompact is
        ///         installed at @p validityName (or a strict ancestor when
        ///         @p includeAncestors is true).
        /// @invariant Pure read; 0% heap; mints nothing.
        /// @see prepareIntegrationCore2, occupiedWitness,
        ///      CompactRuleProcessor::carrierKinds.
static bool integrationCompactInstalledAtScope(Memory& mb, StrSpan cleanCompact,
                                                       StrSpan validityName, bool includeAncestors);

/// @brief Transfer eligible rejected-source parks from a finished `_int_scope_`
///        to its parent before the scope is wiped.
///
/// @details
/// When `StatementMemory::promoteIntScope` promotes every known statement from
/// an `_int_scope_` (`@p scopeId`) to its parent (`@p parentId`), parked
/// existences whose sources were just promoted would otherwise remain stranded
/// under `@p scopeId` until `finishIntScope` queues it for wiping, leaving the
/// promoted existence statement without a park to wake on later demands
/// (`D-1001`).
///
/// Walks both `overallHashMemory.rejectedMap` (`Integration = false`) and
/// `overallHashMemory.rejectedMapIntegration` (`Integration = true`) in
/// deterministic decoded `(template, scope)` order (`I-84`), snapshots each run at
/// `@p scopeId`, verifies that the parked source expression is registered
/// in `mb.intKnownStatements` at `@p parentId` (so `queueSourceReplay`
/// finds its `intScope` or `parentId` origin row without crossing into
/// unwiped ancestor parks) and not already completed for its construction
/// kind at `@p parentId` in `existenceReplays`, transfers levels with
/// cleared deferred rewrites (`nullptr, 0`, since the promoted source already
/// carries its justified origin row at `@p parentId`) into `@p parentId`
/// via `RejectedSourceMemory::updateRejectedMap` /
/// `updateRejectedMapIntegration`, and wakes any newly added park keys at `@p parentId` via
/// `revisitRejected2` / `revisitRejectedIntegration2` and
/// `wakeParkedExistencesAtExistingDemands`.
///
/// @param mb       Owning logic block (single-threaded Phase 1/3 promotion seam).
/// @param scopeId  Open `_int_scope_` id being promoted (must be distinct from `@p parentId`).
/// @param parentId Parent scope id receiving promoted statements and parks.
/// @return Nothing.
/// @invariant Zero heap (`I-3` copy-before-mint onto worker scratch arenas);
///            deterministic wake order (`I-84`); no-op when
///            `compressor_mode`, `ban_disintegration`, or `parentId` is ignored.
/// @see StatementMemory::promoteIntScope,
///      RejectedSourceMemory::updateRejectedMap,
///      RejectedSourceReplay::wakeParkedExistencesAtExistingDemands.
void promoteIntScopeRejectedParks(Memory& mb, NameId scopeId, NameId parentId);

/// @brief Wake parked single-marker algebra witnesses at Phase-3 local
///        quiescence via visible projection rules or rules blocked solely by
///        D-370 condition (7).
///
/// @details
/// Unified quiescent driver triggered in `Prover::performElemPhase3` strictly
/// at local quiescence when earlier quiescent goal-demand passes made no
/// mutation (`!compressor_mode`, `!ban_disintegration`, hash engine only).
/// Collects active open goal scopes from `mb.intToBeProved` (plus live
/// positive-product contradiction child scopes owning `rejectedMap` entries) and
/// snapshots live single-marker `rejectedMap` keys visible to any collected
/// scope:
/// - **Branch 1 (local 1-premise projections first):** scans local
///   `mb.overallHashMemory.originals` two-element chains (`elemN == 2`)
///   qualifying under `AdmissionPolicy::projectionEliminatedArgMask`, waking
///   matching parked keys (positive or negated) when the grounded conclusion is
///   unknown at `sMin` (and complements a known literal for contradiction-only
///   scopes). Flushes candidates and returns immediately if `mb.mutatedThisBurst`
///   is raised (skipping the `theoremStore` scan and Branch 2).
/// - **Branch 2 (multi-premise unconnected relations):** when Branch 1 makes no
///   mutation and any positive eligible park exists, scans visible local and
///   cumulative `theoremStore` chains (`3 <= elemN <= MAX_ADMISSION_KEY_ELEMENTS + 1`)
///   with a positive flat non-equality head and a slot failing
///   `AdmissionPolicy::theoremRelationDemandSlotQualifies` strictly on head
///   connection (7), waking matching positive parked keys (direct or declared
///   commutative twin via `commutedDemandAtomScratch`) at a non-`main`,
///   witness-minting minimal ancestor `sMin` where all remaining premises hold.
///
/// Candidates in each branch are sorted deterministically by
/// `(scopeText, demandText)` (`I-84`), deduplicated, admitted via
/// `AdmissionMemory::updateAdmissionMap`, replayed via
/// `RejectedSourceReplay::revisitRejected2` only when `admissionMap` grew, and
/// flag `mb.mutatedThisBurst = true` on observable admission or internal-mail
/// growth.
///
/// @param mb The active block reaching quiescence (single-logical-block Phase 3 seam).
/// @return Nothing.
/// @invariant Zero heap (`I-3` copy-before-mint onto worker scratch arenas);
///            hash engine only; deterministic filing order (`I-84`); no mutation
///            when no new demand or replay mail is produced.
/// @see AdmissionPolicy::projectionEliminatedArgMask,
///      AdmissionPolicy::theoremRelationDemandSlotQualifiesWithoutHeadConnection,
///      AdmissionMemory::updateAdmissionMap,
///      RejectedSourceReplay::revisitRejected2,
///      Prover::performElemPhase3.
void wakeQuiescentParkedAlgebraWitnesses(Memory& mb);

/// @brief Deposit scope-local variable-copy equalities strictly before a block
///        sleeps unsolved when visible equality-head or equality-premise rules
///        are blocked by `join_distinct_binding` collisions.
///
/// @details
/// Unified end-of-Phase-3 pass run strictly after `GoalBacktrack` quiescence
/// when `!mb.mutatedThisBurst` and the block would otherwise sleep unsolved.
/// Builds a predicate-filtered `Phase3CanonTable` per active open `goalScope`
/// (excluding `NameMap::MAIN_ID` in Pass B when @p allowMainScope is false), then
/// runs:
/// - **Pass B first (Equality-premise collisions, when `!phase3ScopeClosedOrIgnored(main)`):**
///   matches `main`-visible rules carrying a unique positive flat `(=[u, v])`
///   premise (`u != v`, bare variables) with `u` and `v` unified onto `eqVar` to
///   locate singleton non-anchor plain base variables (`isNumberArgument`)
///   producing an unknown non-reflexive positive flat head `H` (allowing uninterned
///   head predicates and constants). Flushes Pass B candidates at `goalScope` and
///   returns immediately if `mb.mutatedThisBurst` is raised (`D-1159`).
/// - **Pass A second (Equality-head collisions, only if Pass B made no mutation):**
///   matches visible positive flat equality-head rules (`=[u, v]`, `u != v`)
///   modulo canonical equivalence classes at `goalScope` while counting only
///   non-weak (`!intWeakVariables`) members against `join_distinct_binding`
///   multiplicities and queuing `<member>_copy` at `goalScope` (`D-1160`).
///
/// Qualifying `(scope, baseName)` pairs are sorted deterministically (`I-84`),
/// deduplicated, and deposited via
/// `DisintegrationProcessor::depositVariableCopyEquality`, respecting `I-327`.
///
/// @param mb             The active block about to sleep unsolved (single-LB Phase 3 seam).
/// @param allowMainScope When true (leaf block with no child logical blocks), allows
///                       Pass B to evaluate and deposit at `NameMap::MAIN_ID`.
/// @return Nothing.
/// @invariant Zero heap (`I-3`); iterative search only (`D-1011`); no-op when
///            `!parameters.join_distinct_binding`, `ban_disintegration`,
///            `compressor_mode`, `skip_eq_classes`, or no open goal exists.
/// @see DisintegrationProcessor::depositVariableCopyEquality,
///      Prover::performElemPhase3.
void depositQuiescentJoinCollisionCopies(Memory& mb, bool allowMainScope = true);

/// @brief Wake parked deep single-input operator preimage existences at
///        Phase-3 local quiescence when a visible closed theorem rule connects
///        the open input witness back to known facts and the conclusion.
///
/// @details
/// Runs in `Prover::performElemPhase3` strictly at local quiescence after
/// `prepareQuiescentRuleEqualityReductios` (`D-1255`,
/// `!compressor_mode`, `!ban_disintegration`, `maxIterationNumberVariable >= 2`,
/// both `hash` and `join` engines). Targets
/// strictly `D-1146`-refused deep preimage parks in
/// `mb.overallHashMemory.rejectedMap` — positive flat single-input operator
/// keys (`isConfiguredOperatorCore`, `inputIndices.size() == 1`, non-empty
/// `outputIndices`) whose `"marker"` sits at `inputIndices[0]`, whose
/// non-input/non-output parameters satisfy `isNumberArgument`, and whose output
/// carries iteration depth `>= 1` (`it_1` or deeper) — living at a non-`main`,
/// non-closed, non-ignored, witness-minting scope visible to an active open
/// goal.
///
/// Scans visible anchored closed theorem rules (local `originals` and
/// cumulative `theoremStore`, `D-904`) whose head is a positive flat
/// non-equality `u_`-free atom and whose remaining non-anchor premises are all
/// positive flat non-equality `u_`-free atoms (such as `Peano:6`, excluded from
/// `theoremRelationDemandSlotQualifies` because its premises are atomic).
/// When the candidate slot's input variable is confined, every other argument
/// of that slot is bound, at least one output slot is non-anchor and bound by
/// another non-anchor premise, and the head satisfies `D-1157` head connection,
/// runs bounded iterative backtracking (`D-1011`, `kMaxBacktrackSteps = 4096`)
/// at `goalScope`, then advances from the joined row scope along
/// `[joinedRowScope, goalScope]` to the shallowest non-`main` scope `emitScope`
/// where all anchors, marked-slot bindings, and matched premises hold modulo
/// equivalence classes. Enforces both `maxIterationNumberVariable` and
/// `maxNumberSecondaryVariables` at `emitScope` before queueing and dispatching
/// through `admitAndReplaySingleMarkerCandidates` (`0%` heap, deterministic
/// `I-84` order).
///
/// @param mb The active block reaching quiescence (single-logical-block Phase 3 seam).
/// @return Nothing.
/// @invariant Zero heap (`I-3` copy-before-mint onto worker scratch arenas);
///            both `hash` and `join` engines (`maxIterationNumberVariable >= 2`);
///            zero recursion (`D-1011`); deterministic filing order (`I-84`);
///            bounded backtracking (`kMaxBacktrackSteps = 4096`); refuses dead
///            demands exceeding `maxNumberSecondaryVariables`.
/// @see wakeQuiescentParkedAlgebraWitnesses,
///      AdmissionPolicy::isAllowedAsOperatorInput,
///      AdmissionMemory::updateAdmissionMap,
///      RejectedSourceReplay::revisitRejected2,
///      Prover::performElemPhase3.
void demandQuiescentDeepPreimageWitnesses(Memory& mb);

/// @brief Demand-driven Phase-3 quiescent pass opening one-mismatch rule
///        equality reductios to unblock unresolved OR equality disjuncts or
///        negated-equality goals.
///
/// @details
/// Runs once per Phase-3 quiescence burst (`D-1105`)
/// after `wakeQuiescentParkedAlgebraWitnesses` produces nothing (`!compressor_mode`,
/// `!ban_disintegration`, `!skip_eq_classes`, hash engine only). Collects open
/// non-contradiction goal scopes and direct `!(=[a,b])` open goals in Stage 1,
/// then snapshots visible flat facts whose scope reaches an open goal directly or
/// via `ScopeSyntax::fenceRootOf` (including `_is_` induction scopes and `_if_`
/// firing scopes whose root carries an open goal), `main` anchors, active
/// candidate scopes, and unresolved equality disjuncts
/// from known compiled `or` facts (`CompiledDefinitionRegistry::compiledOr`) whose
/// simple leaves are all currently unsatisfied at the fact's scope in Stage 2
/// (`I-3` copy-before-mint onto worker scratch arenas). Stage 3 assigns dense
/// predicate-signature IDs, compiles chain variables and `u_` constants once per
/// call, classifies second-premise modes (`AllBound`, `PosEq`, `NegEq`,
/// `MultiFree`, `Fallback`) relative to `vars(anc) U vars(missP)`, and walks
/// visible candidate scopes shallowest-depth-first (`targetScope`-outer). Within
/// each scope, it interns canonical terms into 1-based integer IDs, builds
/// `O(1)` canonical fact (`visFactSet`), negative-equality (`negEqPairSet` /
/// `negEqDir`), and pre-resolved anchor binding indexes over
/// deduplicated canonical facts, filters out demand triggers whose perturbed fact
/// is already known at `targetScope`, and resolves `headArgs` and `otherP` via
/// pure integer-ID lookups (`dirArr` binary search / `visFactSet` / `hasNegEqIds`) before
/// verifying `checkUnperturbedIds`. Stage 4 sorts candidates
/// deterministically by `(depth, scope, expr)` (`I-84`), deduplicates
/// ancestor-covered and already-known/prepared symmetric candidates, and opens
/// `contradiction_!(=[min,max])` via
/// `ImplicationSubproofs::prepareNegatedCompoundContradiction`. Sets
/// `mb.mutatedThisBurst = true` only when `mb.integrationPrepared` grows.
///
/// @param mb The active block reaching quiescence (single-LB Phase-3 seam).
/// @return Nothing.
/// @invariant Zero heap allocation; hash engine only; copies all decoded spans
///            before interning (`I-3`); deterministic filing order (`I-84`);
///            idempotent and demand-gated (returns immediately when no open
///            demanded pair exists or no negative equality is visible).
/// @see ImplicationSubproofs::prepareNegatedCompoundContradiction,
///      CompiledDefinitionRegistry::compiledOr,
///      CompiledDefinitionRegistry::coreConfig,
///      Prover::performElemPhase3.
void prepareQuiescentRuleEqualityReductios(Memory& mb);
private:
/// @brief The compiled entity whose integration set a Case B table entity
        ///        takes (D-503).
        ///
        /// @details
        /// A registry entity by its core name; a set- or relation-typed `=`
        /// (category `and`) is the extensionality entity of its type label
        /// (I-267), resolved as `prepareIntegration` resolves the goal's
        /// (`ScopeTypeResolver::resolveEqualityGoalLabel`). Every such entity
        /// carries its integration set from its creation — asserted
        /// non-empty, the one-level rule first.
        ///
        /// @param signature      The entity's `u_`-prefixed signature.
        /// @param category       Its category (`and` / `existence`).
        /// @param cleanSignature The signature `u_`-stripped.
        /// @param mb             The owning LB.
        /// @param validityName   The integration scope.
        /// @return The entity (registry storage, stable through the call).
        /// @see prepareIntegrationCore2 (Case B), IntegrationRuleCompiler.
const StaticLogicalEntity& integrationEntityOf(StrSpan signature, StrSpan category,
            StrSpan cleanSignature, Memory& mb, StrSpan validityName) {
            const StrSpan core = extractExpressionSpan(signature);
            const StaticLogicalEntity* entity = nullptr;
            if (equalSpans(core, StrSpan("=", 1))) {
                assert(equalSpans(category, StrSpan("and", 3))
                    && "integrationEntityOf: an `=` integrates only as its typed extensionality and");
                entity = this->definitions.staticImage().typedEqualityEntity(
                    scopeTypes.resolveEqualityGoalLabel(cleanSignature, mb, validityName));
            } else {
                entity = this->definitions.staticImage().compiledEntity(core);
            }
            assert(entity != nullptr && equalSpans(entity->categoryText, category)
                && "integrationEntityOf: a Case B entity without its compiled entity");
            assert(!entity->integrationImplications.empty()
                && entity->integrationImplications.front().kind == IntegrationRuleKind::OneLevel
                && "integrationEntityOf: an entity without its integration set");
            return *entity;
        }

/// @brief Whether a Case B existence carries its witness fixed, and which.
        ///
        /// @details
        /// The table's elements are the entity's compiled elements instantiated
        /// in order; the compiled elements name the witness by a placeholder
        /// (the one argument that is not a `u_` token). The table element at
        /// the placeholder's first position holds a `pi_` name while the
        /// witness is bound and a `u_`-prefixed name once a marker replay
        /// fixed it; nothing else stands there (asserted).
        ///
        /// @param entity   The compiled existence.
        /// @param elements The table entity's elements.
        /// @param elemN    Their number (asserted equal to the entity's).
        /// @param witness  Out: the fixed witness (only when `true`).
        /// @return `true` when the witness is fixed (the occupied form).
        /// @see prepareIntegrationCore2 (Case B).
static bool occupiedWitness(const StaticLogicalEntity& entity, const StrSpan* elements,
            int32_t elemN, StrSpan& witness) {
            assert(entity.category == EntityCategory::Existence && entity.elements.size() == elemN
                && "occupiedWitness: the table entity does not instantiate its compiled existence");
            for (int32_t j = 0; j < elemN; ++j) {
                StrSpan compiledArgs[ExecutionParameters::MAX_ARITY];
                const int32_t compiledN = getArgsSpans(entity.elements[j],
                    compiledArgs, ExecutionParameters::MAX_ARITY);
                StrSpan tableArgs[ExecutionParameters::MAX_ARITY];
                const int32_t tableN = getArgsSpans(elements[j], tableArgs, ExecutionParameters::MAX_ARITY);
                assert(compiledN == tableN && "occupiedWitness: a table element of another arity");
                for (int32_t a = 0; a < compiledN; ++a) {
                    if (startsWithSpan(compiledArgs[a], "u_", 2)) continue;
                    const bool fixed = startsWithSpan(tableArgs[a], "u_", 2);
                    assert((fixed || startsWithSpan(tableArgs[a], "pi_", 3))
                        && "occupiedWitness: a witness that is neither bound nor fixed");
                    if (fixed) witness = tableArgs[a];
                    return fixed;
                }
            }
            assert(false && "occupiedWitness: an existence without a witness placeholder");
            return false;
        }

/// @brief Whether an existence part of an instruction has its fixed witness
        ///        among its own arguments
        ///        (D-590).
        ///
        /// @details
        /// The canonical rewrite at the integration scope gives every name its
        /// class representative, so a witness that a marker fill fixed and an
        /// argument of the same existence can become one name: the
        /// partial-product witness of a fold and the sequence it folds, for
        /// example (`and0[i0,x,x,…]`). That existence could only be
        /// introduced with its witness doubling as its argument; the
        /// integration went the wrong way, and `prepareIntegrationCore2`
        /// stops the continuation instead of building it. Only existence
        /// parts whose signature arguments are all `u_` are read, the parts
        /// Case B would introduce; their witness slot is found by position
        /// (`occupiedWitness`), and a bound (`pi_`) witness never stands among
        /// the arguments.
        ///
        /// @param instruction The rewritten instruction, canonical at the scope.
        /// @return True iff some such existence part has a fixed witness equal
        ///         to one of its signature arguments.
        /// @invariant Pure: reads the definition registry only.
        /// @see prepareIntegrationCore2, occupiedWitness.
bool witnessDoublesAsArgument(const WorkInstruction& instruction) const {
            for (int32_t li = 0; li < instruction.entityCount(); ++li) {
                if (!equalSpans(instruction.category(li), StrSpan("existence", 9))) continue;
                const StrSpan signature = instruction.signature(li);
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(signature, args, ExecutionParameters::MAX_ARITY);
                if (!allSpansPrefixedWithU(args, argN)) continue;
                const StaticLogicalEntity* entity = this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(signature));
                assert(entity != nullptr && entity->category == EntityCategory::Existence
                    && "witnessDoublesAsArgument: an existence part without its compiled existence");
                const int32_t elemN = instruction.elemCount(li);
                assert(elemN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                    && "witnessDoublesAsArgument: element count exceeds MAX_INSTRUCTION_ELEMENTS");
                StrSpan elements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                for (int32_t j = 0; j < elemN; ++j) elements[j] = instruction.elemAt(li, j);
                StrSpan witness;
                if (!occupiedWitness(*entity, elements, elemN, witness)) continue;
                for (int32_t a = 0; a < argN; ++a)
                    if (equalSpans(args[a], witness)) return true;
            }
            return false;
        }

/// @brief Install the root family of a root integration goal from its
        ///        compiled integration set: the flat variants, the
        ///        introductions of their OR premises and the flat rules of
        ///        those premises' existence disjuncts
        ///        (D-503, D-352, D-492, D-725).
        ///
        /// @details
        /// The addon to Case B for the entity that IS the expression handed to
        /// `prepareIntegration` (its `u_`-stripped signature equals the
        /// instruction's marked goal). Case B installs the set's one-level
        /// rule; this walks the remaining records in their compiled order —
        /// the order the rules were formerly built in — and installs each
        /// through `CompactRuleProcessor::installIntegrationCompact`, the
        /// owner tokens filled with the root's arguments:
        /// - `Flat`: tag `reformulation for integration flattened`, citing
        ///   `<root>_integration_goal`, install kind `IntegrationFlat` (its
        ///   near-miss demand variants report its one missing compound
        ///   premise to the goal-driven rule search,
        ///   D-574); a variant made of two witnesses' typing and one compiled
        ///   non-atomic condition holding both
        ///   (`AdmissionMemory::singleTwoOpenFlatPremise`) then offers that
        ///   condition to
        ///   `AdmissionMemory::updateAdmissionMapIntegrationDouble`, installed
        ///   or not (D-725);
        /// - `OrIntroduction`: tag `expansion`, citing the filled compact of
        ///   the rule it serves (`cites`); its disjunct (found among the OR
        ///   premise's `forEachOrIntroductionRule` disjuncts by the expanded
        ///   premises) is then offered to
        ///   `AdmissionMemory::updateAdmissionMapIntegrationDouble`, installed
        ///   or not;
        /// - `DisjunctFlat`: tag `reformulation for integration flattened`,
        ///   citing `<disjunct>_integration_goal`, the disjunct being the
        ///   expanded rule's head.
        /// A compact already expanded at the scope notes the reach of its
        /// rule's owner instead (once per scope).
        ///
        /// @param entity         The root's compiled entity.
        /// @param owners         The root's arguments (`u_`-prefixed), the owner
        ///                       tokens' values.
        /// @param ownerN         Their number.
        /// @param oneLevel       The root's filled one-level compact, `u_`-stripped.
        /// @param cleanSignature The root signature `u_`-stripped.
        /// @param mb             The owning LB (single-threaded seam).
        /// @param validityName   The install scope.
        /// @param goal           The installing instruction's original
        ///                       integration goal: every rule of the family
        ///                       serves it (D-777).
        /// @param coreArena      The caller's string-tier scratch arena.
        /// @return Nothing.
        /// @invariant 0% heap; every filled compact rides @p coreArena (the
        ///            caller's scope holds them through the installs).
        /// @see prepareIntegrationCore2 (Case B), installIntegrationCompact,
        ///      forEachOrIntroductionRule.
void installRootIntegrationFamily(const StaticLogicalEntity& entity, const StrSpan* owners, int32_t ownerN,
            StrSpan oneLevel, StrSpan cleanSignature, Memory& mb, StrSpan validityName, StrSpan goal,
            ScratchArena& coreArena);

public:
/// @brief Whether an instruction part is an element of an existence part
///        the block already knows.
        ///
        /// @details
        /// An integration instruction lists an existence part and, after it,
        /// the existence's elements as parts of their own. When that existence
        /// is fully fixed (every signature argument `u_`) and its
        /// `u_`-stripped signature is a statement known at the scope or an
        /// ancestor, its elements need no integration: Case C of
        /// `prepareIntegrationCore2` files no key for them. Such a key could
        /// only revive the existence's parked expansion and mint a second
        /// witness beside the one that made the existence known
        /// (D-746).
        ///
        /// The part belongs to an existence when its signature is one of the
        /// existence's elements, byte for byte. Knowledge is read up to the
        /// scope's complete classes (`EquivalenceQueries::elementKnownAtOrAbove`):
        /// a statement known at the scope or an ancestor that names another
        /// member of a class counts, because admission re-instantiates an
        /// instruction with the class representatives (I-254).
        ///
        /// @param instruction  The rewritten instruction.
        /// @param partIndex    The part (`0 <= partIndex < entityCount()`).
        /// @param mb           The owning LB.
        /// @param validityName The preparation scope; registered whenever an
        ///                     existence of the instruction lists the part.
        /// @param arena        String-tier scratch arena for the stripped
        ///                     signatures (the caller's scope holds them).
        /// @return True iff a known fully fixed existence of @p instruction
        ///         lists the part's signature among its elements.
        /// @invariant Mints nothing; allocates only on @p arena and the derived
        ///            comparison indexes the class-aware probe synchronizes.
        /// @see prepareIntegrationCore2 (Case C), EquivalenceQueries::elementKnownAtOrAbove.
bool partOfKnownExistence(const WorkInstruction& instruction,
            int32_t partIndex, Memory& mb, StrSpan validityName, ScratchArena& arena) {
            assert(partIndex >= 0 && partIndex < instruction.entityCount()
                && "partOfKnownExistence: part index out of range");
            const StrSpan part = instruction.signature(partIndex);
            for (int32_t e = 0; e < instruction.entityCount(); ++e) {
                if (e == partIndex || !equalSpans(instruction.category(e), StrSpan("existence", 9))) continue;
                const StrSpan signature = instruction.signature(e);
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(signature, args, ExecutionParameters::MAX_ARITY);
                const bool fixed = allSpansPrefixedWithU(args, argN);
                bool lists = false;
                for (int32_t j = 0; fixed && j < instruction.elemCount(e) && !lists; ++j)
                    lists = equalSpans(instruction.elemAt(e, j), part);
                if (!lists) continue;
                const ScratchString clean = gl::DefinitionExpansion::removeUPrefixScratch(arena, signature);
                const NameId scopeId = mb.nameMap.lookup(validityName);
                assert(scopeId != 0 && "partOfKnownExistence: the preparation scope must be registered");
                if (equivalenceQueries.elementKnownAtOrAbove(StrSpan(clean), scopeId, mb)) return true;
            }
            return false;
        }

/// @brief Prepare an integration instruction's entities at a scope: open
        ///        implication subproofs (Case A), split ORs (Case OR), install
        ///        the compacts and admission keys of existences and ands
        ///        (Case B) and file the marker keys (Case C).
        ///
        /// @details
        /// Every entity is first rewritten with @p replacementMap. An entity
        /// already prepared counts as done: Cases A, OR and B skip it when its
        /// gate template is in `integrationPrepared`, and mint the template
        /// otherwise. A fresh preparation (from `prepareIntegration`) reads the
        /// gate at @p validityName only. A @p continuation, the replay of a
        /// stored instruction after its marker was filled (the commit of
        /// `AdmissionMemory::isAdmittedIntegration`,
        /// `AdmissionMemory::updateAdmissionMapIntegration`), reads it at
        /// @p validityName and at every strict ancestor
        /// (`CanonicalTemplateMatcher::canonicalTemplatePresentAtOrAbove`):
        /// an instruction owned at an ancestor continues below it as at its
        /// owner, whose preparation, the root goal's included, holds there
        /// (D-572).
        ///
        /// The consumers of an existence variable whose producer, the element
        /// with the variable at a configured output slot, is not yet ground
        /// and known are skipped with their entities
        /// (`holdConsumersOfUnprovedOutputs`); a ground producer that is not
        /// known parks the instruction under it
        /// (`ImplicationSubproofs::parkUnprovedOutput`), which
        /// `reviveUnprovedOutputParks` prepares again once the producer is
        /// known (D-784).
        ///
        /// @param instructions The instruction (entities, marked goal, path
        ///                     list).
        /// @param replacementMap The rewrite pairs applied to every entity.
        /// @param replacementN Their number.
        /// @param mb           The owning LB.
        /// @param validityName The preparation scope.
        /// @param rootGoal     The goal driving a fresh preparation (embedded
        ///                     into scope payloads minted at `main`), or empty.
        /// @param continuation Whether this replays a stored instruction after
        ///                     a marker fill.
        /// @param splitSets    The forbidden sets of the copies of a fresh
        ///                     preparation split by premise, one per identical
        ///                     goal (null when @p splitN is 0): Case C files
        ///                     every instruction once per set
        ///                     (D-579).
        ///                     Without them each filed copy keeps the sets of
        ///                     @p instructions.
        /// @param splitN       Number of @p splitSets (0; at least 2, or 1 for a twin premise's goal, D-589).
        /// @return Nothing.
        /// @invariant Nothing is prepared at or below a restricted scope
        ///            (an integration trial or the usefulness scope).
        /// @see prepareIntegration, AdmissionMemory::isAdmittedIntegration,
        ///      AdmissionMemory::updateAdmissionMapIntegration.
//#pragma optimize("", off)
void prepareIntegrationCore2(WorkInstruction& instructions,
            const StrReplacement* replacementMap, int32_t replacementN,
            Memory& mb,
            StrSpan validityName,
            StrSpan rootGoal,
            bool continuation = false,
            const IntegrationForbiddenSets* splitSets = nullptr,
            int32_t splitN = 0);

/// @brief Tier-2 inner twin of @ref prepareIntegrationCore2 sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Prepares entities (`openImplicationSubproofNoDrain`, Case OR pushing `AddExpr` onto `*activeWorkQueueSlot()`, Case B `installIntegrationCompactNoDrain`, Case C keys) without allocating a top-level work queue.
/// @param instructions   Instruction specification (entities, marked goal, path list).
/// @param replacementMap Rewrite pairs applied to each entity.
/// @param replacementN   Number of pairs in @p replacementMap.
/// @param mb             Owning logic block.
/// @param validityName   Target preparation scope.
/// @param rootGoal       Root goal text embedded in `main`-level scope payloads, or empty.
/// @param continuation   Whether replaying a stored instruction after marker fill.
/// @param splitSets      Optional premise-split forbidden sets (nullable).
/// @param splitN         Length of @p splitSets.
/// @return Nothing.
/// @invariant Nothing is prepared at or below a restricted scope; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see prepareIntegrationCore2, StatementMemory::drainWorkQueue.
void prepareIntegrationCore2NoDrain(WorkInstruction& instructions,
            const StrReplacement* replacementMap, int32_t replacementN,
            Memory& mb,
            StrSpan validityName,
            StrSpan rootGoal,
            bool continuation = false,
            const IntegrationForbiddenSets* splitSets = nullptr,
            int32_t splitN = 0);

private:
//#pragma optimize("", off)

        /// @brief Sorted-run membership probe — `binary_search` under
        ///        `compareSpans` over a sorted-unique `StrSpan` run.
        ///
        /// @details
        /// The span twin of `std::set<std::string>::find != end()`:
        /// `std::set` iterates ascending byte-lex, which is exactly
        /// `compareSpans` order, so membership in the sorted run is
        /// byte-identical to membership in the former set. Used by the
        /// `prepareIntegration` span core for its three unchangeable-args
        /// membership tests.
        ///
        /// @pre `[sorted, sorted + n)` sorted ascending strictly-unique under
        ///      `compareSpans`.
        /// @param sorted The sorted-unique run.
        /// @param n      The run length (`>= 0`).
        /// @param s      The probe bytes.
        /// @return `true` iff `s` is in the run.
        /// @see prepareIntegration(StrSpan, const StrSpan*, int32_t, Memory&, StrSpan)
        ///      — the consumer; compareSpans.
static bool spanSetContains(const StrSpan* sorted, int32_t n,
            const StrSpan& s) {
            return gl::sortedSpansContain(sorted, n, s);
        }

public:
/// @brief Whether a premise of the block already settles a marked
///        integration goal whose marked argument is uniquely definable
///        (D-567).
///
/// @details
/// The goal is @p expression with its one changeable argument, an argument
/// outside @p unchangeableArgsSorted, as the marker. It is settled when the
/// marked position is listed in the core's `uniquely_definable` and an
/// `exprKey` on the block's `parentMemory` chain, the block's own included,
/// is a version of the goal: the same core, positive like the goal, and at
/// every other position an argument equal to the goal's by equivalence class
/// at the goal's scope. Integrating such a goal could only rebuild the value
/// that premise already names.
///
/// Not settled: a negated goal, a goal with no or with more than one
/// changeable position, a core without a configuration (a compiled-only
/// definition such as an `existence<N>`), an untagged marked position. A
/// premise key that is not one positive expression (the root's empty key, a
/// negated or suffixed block key) is no version. An unregistered scope
/// compares at `main`, whose classes hold in every scope.
///
/// @param expression             The expression `prepareIntegration`
///                               received (span over a stable buffer).
/// @param unchangeableArgsSorted Its unchangeable arguments as a sorted-unique
///                               span run.
/// @param unchangeableArgN       The run length.
/// @param mb                     The owning block.
/// @param validityName           The goal's scope.
/// @return True iff a premise version settles the goal.
/// @invariant Allocates nothing; mints nothing beyond the canonical view
///            `Canonicalizer::initializeCanonicalScope` builds for a scope
///            seen for the first time.
/// @see prepareIntegration, CanonicalTemplateMatcher::canonicalArgumentAtScope.
bool premiseVersionSettlesMarkedGoal(StrSpan expression,
            const StrSpan* unchangeableArgsSorted, int32_t unchangeableArgN,
            Memory& mb, StrSpan validityName) {
            return settledByUniquelyDefinableVersion(expression, unchangeableArgsSorted, unchangeableArgN,
                mb, validityName, /*fallbackToMain=*/true,
                [&](StrSpan core, NameId, auto&& matchesCandidate) {
                    for (const Memory* block = &mb; block != nullptr; block = block->parentMemory) {
                        const StrSpan premise = block->exprKeyView();
                        if (premise.len == 0 || premise.ptr[0] != '(' || premise.ptr[premise.len - 1] != ')') continue;
                        if (!equalSpans(extractExpressionUniversalSpan(premise), core)) continue;
                        if (matchesCandidate(premise)) return true;
                    }
                    return false;
                });
        }

/// @brief Whether a statement known at the firing scope or an ancestor
///        already settles a missing premise whose open argument is uniquely
///        definable (D-568).
///
/// @details
/// The premise is @p expression, the missing premise a marker rule's firing
/// queued for integration (`AdmissionMemory::drainDeferredIntegrationPreps`),
/// with its one open argument, the argument outside @p unchangeableArgsSorted,
/// as the marker. It is settled when the open position is listed in the
/// core's `uniquely_definable` and a statement known at the scope or at an
/// ancestor of it is a version of the premise: the same core, positive like
/// the premise, and at every other position an argument equal to the
/// premise's by equivalence class at the scope. That statement already names
/// the one object the open position denotes, so integrating the premise could
/// only rebuild it.
///
/// The candidates are read from the statement index's shape postings (the
/// known statements of one core owned at one scope), so only statements of
/// the premise's core are compared; a posting whose statement left
/// `intKnownStatements` is skipped, as every reader of that index does.
///
/// Not settled: a negated premise, a premise with no or with more than one
/// open position, a core without a configuration, an untagged open position,
/// a version known only at a descendant or in another branch of the scope
/// tree.
///
/// @param expression             The queued premise (span over a stable
///                               buffer).
/// @param unchangeableArgsSorted Its fixed arguments as a sorted-unique span
///                               run.
/// @param unchangeableArgN       The run length.
/// @param mb                     The owning block.
/// @param validityName           The firing scope, registered in the block's
///                               name map.
/// @return True iff a known version settles the premise.
/// @invariant Mints nothing into the name map; synchronizes only the derived
///            statement index (`canonicalUses.statementMatches`) and the
///            canonical view `Canonicalizer::initializeCanonicalScope` builds
///            for a scope seen for the first time.
/// @see premiseVersionSettlesMarkedGoal — the premise-chain twin;
///      AdmissionMemory::drainDeferredIntegrationPreps — the caller.
bool knownVersionSettlesMarkedPremise(StrSpan expression,
            const StrSpan* unchangeableArgsSorted, int32_t unchangeableArgN,
            Memory& mb, StrSpan validityName) {
            return settledByUniquelyDefinableVersion(expression, unchangeableArgsSorted, unchangeableArgN,
                mb, validityName, /*fallbackToMain=*/false,
                [&](StrSpan, NameId scope, auto&& matchesCandidate) {
                    const int32_t label = canonicalTemplates.knownStatementShapeLabel(mb, expression);
                    return label != 0 && CanonicalTemplateMatcher::anyKnownStatementOfShapeAtOrAbove(
                        mb, label, scope, [&](StrSpan known) { return matchesCandidate(known); });
                });
        }

/// @brief Whether a statement known at the scope or an ancestor already names
///        the value of a marked compound premise, so that a demand starts no
///        construction of it
///        (D-1041).
///
/// @details
/// The premise is @p markedExpression, a marked integration goal that a
/// demand is about to prepare (`markedCompoundPremiseConstruction` asks
/// this first): a rule's premise-completion demand at its
/// install (`AdmissionMemory::updateAdmissionMap`, an element with one unbound
/// argument) or the derived demand of a recursion-owned chain
/// (`AdmissionMemory::updateAdmissionMapRecursion`). It is settled when it is
/// a positive compound operator with `marker` at its output and nowhere else
/// (`AdmissionPolicy::marksCompoundOutput`), every other argument a block name
/// (neither a `u_` rule variable nor a marker), and when
/// `knownVersionSettlesMarkedPremise` holds for it at @p validityName with
/// every argument but the marker fixed (the sorted-unique run a fired marker
/// stages): the output is uniquely definable, and a statement known at the
/// scope or at an ancestor of it has the same operator and, at every other
/// position, an argument equal to the premise's by equivalence class at the
/// scope. A function's value at known arguments offers no choice, and that
/// statement names it, so a construction through the operator's definition
/// could only rebuild it.
///
/// Not settled: an expression without a marker (a ground compound to be
/// proved), a marker at another slot or a second marker, a negated
/// expression, an atomic expression or a relation, an argument that is a `u_`
/// rule variable or a marker, an output that is not uniquely definable, and a
/// value that no statement at the scope or an ancestor names.
///
/// The answer is the state at the call, so a caller asks where the
/// preparation is executed. The deferred preparations of fired markers
/// (`AdmissionMemory::drainDeferredIntegrationPreps`) are already skipped by
/// the wider check of D-568 when they are drained.
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a stable buffer).
/// @param validityName     The scope of the demand, registered in the
///                         block's name map.
/// @return True iff a known statement names the premise's value.
/// @invariant Allocates nothing on the heap and mints nothing into the name
///            map; like `knownVersionSettlesMarkedPremise`, it synchronizes
///            only the derived statement index and the canonical view of a
///            scope seen for the first time.
/// @see knownVersionSettlesMarkedPremise, markedUniqueCompoundOutput,
///      markedCompoundPremiseConstruction, statementNamesCompound (the same
///      question for an instruction part in `u_` form,
///      D-1044) — the callers.
bool markedCompoundPremiseIsSettled(Memory& mb, StrSpan markedExpression, StrSpan validityName);

/// @brief Whether a marked expression is a compound operator with `marker` at
///        its uniquely definable output and every other argument a block
///        name, and its fixed arguments
///        (D-1041).
///
/// @details
/// The shape whose value a known statement or a parked law can supply: a
/// positive compound operator with `marker` at its output and nowhere else
/// (`AdmissionPolicy::marksCompoundOutput`), an output slot the core's
/// configuration lists as uniquely definable
/// (`AdmissionPolicy::uniqueOutputCompoundOperator`), and every other argument a
/// block name, neither a `u_` rule variable nor a marker (`marker1`,
/// `marker2`). For such an expression every argument but the marker is
/// written to @p fixedSorted, sorted unique under `compareSpans`: the fixed
/// run a fired marker stages (`FiringRecord::markerArgsSorted`).
///
/// @param markedExpression The marked expression (span over a stable buffer).
/// @param fixedSorted      Caller array of `ExecutionParameters::MAX_ARITY`
///                         spans; receives the fixed run (spans into
///                         @p markedExpression) when the shape holds.
/// @param fixedN           Receives the run's length when the shape holds.
/// @return True iff the expression has the shape.
/// @invariant Pure: reads the compiled definitions only, mints nothing,
///            allocates nothing on the heap.
/// @see markedCompoundPremiseIsSettled, markedCompoundPremiseConstruction —
///      the callers; AdmissionPolicy::marksCompoundOutput.
bool markedUniqueCompoundOutput(StrSpan markedExpression, StrSpan* fixedSorted, int32_t& fixedN) const;

/// @brief What a demand needs for a marked compound premise: a construction,
///        or none because a known statement names the value, because the
///        premise is a held part inside the definition of a computed
///        compound, or because a parked law offers the value
///        (D-1041,
///        D-1045).
///
/// @details
/// Only `needed` prepares the integration of the premise. The answers are
/// tried in the order the enumerators are listed after `needed`.
enum class MarkedPremiseConstruction : uint8_t {
    needed,                 ///< None of the other answers holds: the demand prepares the construction.
    namedByStatement,       ///< `markedCompoundPremiseIsSettled` holds.
    offeredByParkedSource,  ///< A source is parked under the demand's own key.
    insideComputedCompound  ///< `markedPremiseInsideComputedCompound` holds: the premise is a held part.
};

/// @brief Decide whether a demand prepares the integration of a marked
///        premise: the one test both demand sites read
///        (D-1041).
///
/// @details
/// Called where the install-time demand (`AdmissionMemory::updateAdmissionMap`,
/// an element with one unbound argument) and the derived demand of a
/// recursion-owned chain (`AdmissionMemory::updateAdmissionMapRecursion`)
/// would prepare the integration of @p markedExpression at @p validityName,
/// at that moment. The answer is:
/// - `namedByStatement` when a statement known at the scope or an ancestor
///   names the premise's value (`markedCompoundPremiseIsSettled`);
/// - else `offeredByParkedSource` when the premise has the shape of
///   `markedUniqueCompoundOutput` and a source is parked under the very key
///   whose wake the demand runs (`RejectedSourceReplay::sourceParkedUnderKey`
///   with the same expression and scope as the caller's `revisitRejected2`):
///   that law, once woken, names the value;
/// - else `insideComputedCompound` when the premise has that shape and is
///   an instance of a part, with its one open argument at the premise's
///   marker, that the hold holds in an integration instruction stored under a
///   key the demand's scope reads (`markedPremiseInsideComputedCompound`,
///   D-1045): the part lies inside the
///   definition of a compound whose value is computed or named, so its
///   construction can only rebuild what the rule or the statement states;
/// - else `needed`, and the caller prepares as before.
/// Only `needed` prepares. A caller that skips because a parked source offers
/// the value wakes that source in the same call; the other two answers do
/// nothing else. The third preparation site, the drain of the staged marker
/// preparations (`AdmissionMemory::drainDeferredIntegrationPreps`), asks the
/// known check of D-568 and `markedPremiseInsideComputedCompound` directly.
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a stable buffer).
/// @param validityName     The demand's scope, registered in the block's name
///                         map.
/// @return The construction the demand needs.
/// @invariant Reads only, as its three tests: no proof state changes in the
///            proof containers; allocates nothing on the heap.
/// @see markedCompoundPremiseIsSettled, markedUniqueCompoundOutput,
///      markedPremiseInsideComputedCompound,
///      RejectedSourceReplay::sourceParkedUnderKey,
///      AdmissionMemory::updateAdmissionMap,
///      AdmissionMemory::updateAdmissionMapRecursion — the callers.
MarkedPremiseConstruction markedCompoundPremiseConstruction(Memory& mb, StrSpan markedExpression,
            StrSpan validityName);

/// @brief The name a statement known at a scope or an ancestor gives to the
///        open output of a marked function-value premise
///        (D-1048).
///
/// @details
/// The value-returning form of `knownVersionSettlesMarkedPremise`.
/// @p markedExpression is a positive configured expression with exactly one
/// argument `marker` (asserted) and block names elsewhere. A statement names
/// its value when it has the same core, is positive, is known at
/// @p validityName or at an ancestor of it (the statement index's shape
/// postings, local and non-local rows alike, as
/// `knownVersionSettlesMarkedPremise` reads them), and holds at every other
/// position an argument equal to the expression's by equivalence class at
/// the scope; the marked position must be listed in the core's
/// `uniquely_definable`. The first such statement in the order that lookup
/// walks (the scope, then each ancestor; at each scope the postings in index
/// order) gives the value: its argument at the marked position, read as its
/// class representative at the scope
/// (`CanonicalTemplateMatcher::canonicalArgumentAtScope`). Two known names of
/// one class give the same representative; names of two different classes
/// (a uniquely definable value whose names are not merged yet) give the
/// first one in that order.
///
/// Not named: no such statement. The caller passes a positive premise whose
/// core has a configuration and whose marked position is uniquely definable
/// (each asserted): the leaves of a recipe are read-off function values
/// (`AdmissionPolicy::functionValueIsReadOff`).
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a stable buffer).
/// @param validityName     The scope, registered in the block's name map
///                         (asserted by the lookup).
/// @param arena            String scratch arena that receives the value; the
///                         caller's scope keeps it.
/// @param value            Receives the value when the answer is true.
/// @return True iff a known statement names the value.
/// @invariant Mints nothing into the name map; like
///            `knownVersionSettlesMarkedPremise` it synchronizes only the
///            derived statement index and the canonical view of a scope seen
///            for the first time; 0% heap (writes only to @p arena).
/// @see knownVersionSettlesMarkedPremise — the same lookup as a yes or no;
///      evaluateRecipeFromKnownStatements — the caller.
bool namedValueOfMarkedPremise(Memory& mb, StrSpan markedExpression, StrSpan validityName,
        ScratchArena& arena, ScratchString& value);

/// @brief Evaluate the definition of a marked recipe compound from the
///        statements known at a scope: the compound with its output named, or
///        not evaluable now
///        (D-1048).
///
/// @details
/// @p markedExpression has the shape of `markedUniqueCompoundOutput` (a
/// positive compound operator with `marker` at its one uniquely definable
/// output, block names elsewhere; asserted) and its definition is a recipe
/// (`AdmissionPolicy::compoundDefinitionIsRecipe`, the caller's test, not
/// asked again: the flattening is asserted, and a complete evaluation
/// asserts that every leaf was evaluated and that the output is
/// determined). The definition is flattened as the recipe test flattens it
/// (`AdmissionPolicy::flattenRecipeDefinition`: numbered existences and
/// conjunctions followed), and its leaves are taken in the order of the
/// recipe walk (`AdmissionPolicy::premisesEvaluate`): a leaf whose output is
/// not determined yet and whose other arguments are determined (a fixed
/// argument of the compound, or the output of an earlier leaf). Its value is
/// looked up among the statements known at @p validityName or an ancestor,
/// local or not, through the scope's classes (`namedValueOfMarkedPremise`,
/// asked of the leaf with its determined names and `marker` at its output).
///
/// When every leaf is named, @p ground receives the compound with the name
/// of its output in place of `marker`: for termAt, A(i) = a, W(i) = w and
/// a·w = t known give `(termAt[*,i,W,A,t])`. When some leaf has no named
/// value the answer is false: the compound is not evaluable now, a defined
/// result that a later call may change. A leaf whose value statements of two
/// different classes name takes the first, as `namedValueOfMarkedPremise`
/// does. A leaf that is itself a recipe compound is looked up as a statement
/// of that compound; its own definition is not evaluated here.
///
/// @param mb               The owning block.
/// @param markedExpression The marked compound premise (span over a stable
///                         buffer).
/// @param validityName     The scope, registered in the block's name map.
/// @param arena            String scratch arena for the spelled leaves, the
///                         looked-up names and the result; the caller's
///                         scope keeps them.
/// @param ground           Receives the ground instance when the answer is
///                         true.
/// @return True iff every leaf of the recipe has a named value.
/// @invariant Mints nothing into the name map; synchronizes only the derived
///            statement index and canonical scope views; 0% heap (stack
///            tables and @p arena).
/// @see prepareEvaluatedCompoundPremise — the caller;
///      AdmissionPolicy::flattenRecipeDefinition, namedValueOfMarkedPremise.
bool evaluateRecipeFromKnownStatements(Memory& mb, StrSpan markedExpression, StrSpan validityName,
        ScratchArena& arena, ScratchString& ground);

/// @brief Prepare the ground instance of a marked recipe compound premise
///        whose value its parts already give, as a fully bound hypothesis
///        premise is prepared
///        (D-1048).
///
/// @details
/// The inner form: it shares the caller's active `LogicalBlockWorkQueue`
/// and prepares through `prepareIntegrationNoDrain`, so the deposits the
/// preparation defers are drained by the caller (D-1011). Asked for a
/// marked premise that the install-time demand files
/// (`AdmissionMemory::updateAdmissionMapNoDrain`, single-marker branch) and
/// again, through the draining form @ref prepareEvaluatedCompoundPremise, by
/// the re-check `prepareEvaluatedCompoundPremises`. The tests run cheapest
/// first, and nothing is done unless
/// - `prepareIntegration` would not refuse the scope anyway
///   (`scopePreparesNoIntegration`: not the compressor, not an integration
///   trial scope, the usefulness scope or a scope below either);
/// - the premise has the shape of `markedUniqueCompoundOutput`;
/// - the compound's definition is a recipe
///   (`AdmissionPolicy::compoundDefinitionIsRecipe`, asked once);
/// - the demand's decision is `needed` (`markedCompoundPremiseConstruction`:
///   no statement known at the scope or an ancestor names the value, which
///   is its first test, no source is parked under the key, and the premise
///   is no held part inside a computed compound). The demand site has just
///   asked it and passes @p constructionNeeded; the re-check passes false,
///   and the decision is asked here, after the cheaper tests;
/// - the recipe evaluates from known statements
///   (`evaluateRecipeFromKnownStatements`).
/// Then the ground instance is prepared with every argument unchangeable:
/// the call `prepareHypothesisPremise` makes for a positive fully bound
/// premise (`prepareIntegration` with no root goal). The reductio gate and
/// the joint-match park of that function read a hypothesis chain and do not
/// apply to an instance whose parts are known. Its root is fixed, so no hold
/// of D-893 closes it; Case B of `prepareIntegrationCore2` installs the
/// one-level rule and the root family, whose flat rule the join fires on the
/// parts, local and inherited rows alike, and the statement it concludes
/// fills the premise's own key. A repeat is a no-op: `prepareIntegration`
/// returns at its prepared probes (the root's entry in
/// `integrationPrepared`, which Case B mints, and the ground text's entry in
/// `integrationPreparedMarker`) and at its known check once the instance is
/// known. The marked preparation of the same premise is not touched.
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a buffer that no
///                         mint moves).
/// @param validityName     The demand's scope (span over a buffer that no
///                         mint moves).
/// @param constructionNeeded True when the caller has just asked
///                         `markedCompoundPremiseConstruction` for this
///                         premise at this scope and it answered `needed`
///                         (the demand site); false makes this function ask
///                         it after its cheaper tests (the re-check).
/// @return True iff the ground instance was handed to `prepareIntegration`.
/// @invariant 0% heap of its own (the slot's string scratch arena); the
///            preparation writes what `prepareIntegration` writes; never
///            creates or drains a nested `LogicalBlockWorkQueue`.
/// @see evaluateRecipeFromKnownStatements, prepareIntegrationNoDrain,
///      prepareHypothesisPremise, AdmissionMemory::updateAdmissionMap,
///      prepareEvaluatedCompoundPremises, scopePreparesNoIntegration.
bool prepareEvaluatedCompoundPremiseNoDrain(Memory& mb, StrSpan markedExpression, StrSpan validityName,
        bool constructionNeeded);

/// @brief Prepare the ground instance of a marked recipe compound premise
///        whose parts the block knows, draining the work it defers
///        (D-1048).
///
/// @details
/// The draining form of @ref prepareEvaluatedCompoundPremiseNoDrain, for a
/// caller that holds no active `LogicalBlockWorkQueue` (the re-check
/// `prepareEvaluatedCompoundPremises` at the phase-1 seam): it binds a fresh
/// work queue to the worker slot, runs the inner form, which defers its
/// statement deposits onto that queue, and drains the queue before it
/// returns (D-1011). A caller inside a `NoDrain` context calls the inner
/// form instead.
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a buffer that no
///                         mint moves).
/// @param validityName     The demand's scope (span over a buffer that no
///                         mint moves).
/// @param constructionNeeded True when the caller has just asked
///                         `markedCompoundPremiseConstruction` for this
///                         premise at this scope and it answered `needed`;
///                         false makes the inner form ask it.
/// @return True iff the ground instance was handed to the preparation.
/// @invariant No work queue is active on the slot at entry (asserted by
///            `ActiveWorkQueueGuard`); the queue is empty at the return.
/// @see prepareEvaluatedCompoundPremiseNoDrain, prepareIntegration,
///      StatementMemory::drainWorkQueue.
bool prepareEvaluatedCompoundPremise(Memory& mb, StrSpan markedExpression, StrSpan validityName,
        bool constructionNeeded);

/// @brief Prepare the ground instance of every filed marked recipe compound
///        premise that its parts give now
///        (D-1048).
///
/// @details
/// The re-check of `prepareEvaluatedCompoundPremise`: at its demand a
/// premise's parts may not be known yet. Called by
/// `retireInstructionsInsideComputedCompounds` when its stamps moved (the
/// block's rules, its class view or its known statements changed since its
/// last check), so it keeps no state of its own. The keys of the algebra
/// admission map (`overallHashMemory.admissionMap`, where the demands of
/// rule installs are filed) are snapshotted; each key whose marked
/// expression has the shape `AdmissionPolicy::marksCompoundOutput` tests is
/// copied with its scope and asked through `prepareEvaluatedCompoundPremise`
/// at that scope, which applies the other conditions, among them the
/// demand's decision (`markedCompoundPremiseConstruction` must answer
/// `needed`, the test the demand site applies), and makes a repeat a no-op.
/// The caller times the pass under the runtime-tracker section
/// `COMPUTED_COMPOUND_EVALUATE`.
///
/// @param mb The owning block (single-threaded seam).
/// @return The number of ground instances handed to `prepareIntegration`.
/// @invariant Adds no persistent state; writes what the preparations write;
///            0% heap of its own (the slot's scratch arenas).
/// @see prepareEvaluatedCompoundPremise,
///      retireInstructionsInsideComputedCompounds — the caller.
int32_t prepareEvaluatedCompoundPremises(Memory& mb);

/// @brief Whether `prepareIntegration` refuses every preparation at a scope
///        before it reads the expression: the run is the compressor, or the
///        scope is an integration trial scope, the usefulness scope or a
///        scope below either.
///
/// @details
/// The scope tests of `prepareIntegration`, shared with a caller that does
/// work of its own before it hands an expression over
/// (`prepareEvaluatedCompoundPremise`), so that the caller returns before
/// that work where the preparation would be refused anyway. A compressor
/// node proves its head directly and prepares no integration (D-662,
/// D-695); a restricted scope only fires rules and joins classes
/// (`ScopeSyntax::atOrBelowRestrictedScope`, D-481, D-521). A scope name
/// that the name map does not hold (id 0) is no restricted scope, as
/// `prepareIntegration` has always read it. The known check of the
/// expression itself stays in `prepareIntegration`.
///
/// @param mb      The owning block.
/// @param scopeId The scope's id in the block's name map, or 0 for a name
///                the map does not hold.
/// @return True iff the run is the compressor or @p scopeId is a restricted
///         scope or below one.
/// @invariant Mints nothing; reads the run parameters and the name map only;
///            0% heap.
/// @see prepareIntegration, prepareEvaluatedCompoundPremise,
///      ScopeSyntax::atOrBelowRestrictedScope.
bool scopePreparesNoIntegration(const Memory& mb, NameId scopeId) const;

/// @brief Whether a marked compound premise is an instance of a part that the
///        hold holds in a stored integration instruction the demand's scope
///        reads (D-1045).
///
/// @details
/// Read by three preparation sites: the two demand sites through
/// `markedCompoundPremiseConstruction` (its last answer before `needed`) and the drain of
/// the staged marker preparations
/// (`AdmissionMemory::drainDeferredIntegrationPreps`) directly. @p markedExpression
/// has the shape of `markedUniqueCompoundOutput` (asserted). Read are the
/// instructions stored in `admissionMapIntegration` under a key whose scope
/// is the demand's scope or the scope whose integration demands it reads
/// (`AdmissionMemory::ancestorDemandOwner`: for an induction scope, an `_if_`
/// fence or an OR case, the fence root of its parent; the visibility of the
/// route-3 admission, `AdmissionMemory::matchingVisibleIntegrationDemands`).
/// A record none of whose parts has the premise's operator is skipped before
/// any hold is computed. For the others the held parts are computed as the
/// retire computes them for a stored record
/// (`holdDefinitionsOfComputedCompounds` at the record's key scope, the
/// record loaded with all its fields). A held part is taken only when it has
/// exactly one argument without the `u_` prefix and that argument stands at
/// the slot where the premise holds `marker`; a held part with a second open
/// argument (`fold[…,T,…,v]` with the hidden sequence T open) is not the
/// demanded object and refuses nothing. The answer is true when the premise
/// is an instance of such a part (`payloadIsInstanceOfPart`, the premise with
/// its `marker` as the payload, compared through the classes of the demand's
/// scope): the part's operator and arity, and at every `u_` argument of the
/// part that name. Such a part is the one object inside the definition of a
/// compound whose value a visible rule computes or a known statement names
/// that the fixed arguments determine, so its construction can only rebuild
/// what the rule or the statement states. The hold is asked without its
/// closure of describing compounds (`closeDescribedOutputs` false,
/// D-1046): a part held only because a
/// describing compound is closed below an open output has no stated value,
/// so its demand is not refused here. A record is asked as stored, as the
/// retire asks it.
///
/// @param mb               The owning block (single-threaded seam).
/// @param markedExpression The marked premise (span over a stable buffer).
/// @param validityName     The demand's scope, registered in the block's
///                         name map (asserted).
/// @return True iff the premise is an instance of a held part of a stored
///         instruction the demand's scope reads.
/// @invariant Writes no proof container; like the hold, it may extend the
///            head index's derived interners, the derived statement index and
///            the canonical view of a scope seen for the first time; 0% heap
///            (the slot's scratch arenas).
/// @see markedCompoundPremiseConstruction,
///      AdmissionMemory::drainDeferredIntegrationPreps — the callers;
///      forEachStoredInstruction — the walk it shares with the retire;
///      holdDefinitionsOfComputedCompounds, payloadIsInstanceOfPart.
bool markedPremiseInsideComputedCompound(Memory& mb, StrSpan markedExpression, StrSpan validityName);

/// @brief The value a statement known at a scope or an ancestor names at the
///        output slot of a premise: the sibling of
///        `knownVersionSettlesMarkedPremise` that returns the value.
///
/// @details
/// The premise is @p expression with its output at @p openSlot, the missing
/// premise K of goal back tracking read as P with `marker` at its output
/// (`GoalBacktrack::serveMissingPremise`). A known statement names its value
/// when it has the same core, is positive like the premise, and at every
/// other position carries an argument equal to the premise's by equivalence
/// class at @p scope; it is read from the same candidates as
/// `knownVersionSettlesMarkedPremise` (the statement index's shape postings
/// at the scope and its ancestors, in that walk order), and the first match
/// gives the value. The argument at @p openSlot of @p expression is not read.
///
/// @param expression The premise: a positive flat operator application (span
///                   over a stable buffer).
/// @param openSlot   Its output slot, inside its arity (asserted).
/// @param mb         The owning block.
/// @param scope      The scope, registered (asserted nonzero).
/// @param strArena   String-tier arena receiving the value's copy; the caller
///                   owns the frame.
/// @param valueOut   Receives a copy of the value on @p strArena when found.
/// @return True iff a known statement names the value.
/// @invariant Mints nothing into the name map; synchronizes only the derived
///            statement index and the canonical view
///            `Canonicalizer::initializeCanonicalScope` builds for a scope
///            seen for the first time; 0% heap.
/// @see knownVersionSettlesMarkedPremise, GoalBacktrack::serveMissingPremise.
bool knownValueAtOutput(StrSpan expression, int32_t openSlot, Memory& mb, NameId scope,
            ScratchArena& strArena, ScratchString& valueOut) {
            assert(scope != 0 && "knownValueAtOutput: a registered scope");
            assert(expression.len > 0 && expression.ptr[0] == '('
                && "knownValueAtOutput: a positive premise");
            StrSpan exprArgs[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(expression, exprArgs, ExecutionParameters::MAX_ARITY);
            assert(openSlot >= 0 && openSlot < argN && "knownValueAtOutput: an output slot inside the arity");
            canonicalizer.initializeCanonicalScope(mb, scope);
            const int32_t label = canonicalTemplates.knownStatementShapeLabel(mb, expression);
            if (label == 0) return false;
            bool found = false;
            CanonicalTemplateMatcher::anyKnownStatementOfShapeAtOrAbove(mb, label, scope, [&](StrSpan known) {
                StrSpan candArgs[ExecutionParameters::MAX_ARITY];
                const int32_t candN = getArgsSpans(known, candArgs, ExecutionParameters::MAX_ARITY);
                assert(candN == argN
                    && "knownValueAtOutput: a candidate with the premise's core has another arity");
                for (int32_t i = 0; i < argN; ++i) {
                    if (i == openSlot) continue;
                    if (!equalSpans(canonicalTemplates.canonicalArgumentAtScope(mb, exprArgs[i], scope),
                            canonicalTemplates.canonicalArgumentAtScope(mb, candArgs[i], scope)))
                        return false;
                }
                valueOut = ScratchString::copyFrom(strArena, candArgs[openSlot].ptr, candArgs[openSlot].len);
                found = true;
                return true;
            });
            return found;
        }

/// @brief Integration-template preparation from spans — the span-front
        ///        core of `prepareIntegration`.
        ///
        /// @details
        /// In compressor mode nothing is prepared: a compressor node proves
        /// its head directly, by firing the other theorems on its premises,
        /// with no reductio, subproof, OR branch or admission key
        /// (D-695).
        ///
        /// The full gated stage, in order: (1) marker-arg scan; (2)
        /// `integrationPrepared` double gate (non-minting probes at the scope
        /// AND at `"main"`) — every early return is copy-free; (2b) the
        /// premise-version gate (`premiseVersionSettlesMarkedGoal`,
        /// D-567); (3) the
        /// compiled-definition category lookup (vestigial empty-bodied `if`);
        /// (4) the
        /// changeable→`"marker"` rename + `integrationPreparedMarker` double
        /// gate + marker-key mint; (5) the `tempKept <= 1` assert; (6) the
        /// unchangeable/changeable split; (7) `prepareIntegrationCore`; (8)
        /// `prepareIntegrationCore2`.
        ///
        /// 0% heap: every consumer is span-native, so NO expression / scope
        /// `std::string` is materialized — `extractExpressionUniversalSpan`,
        /// `prepareIntegrationCore`'s goal, and
        /// `prepareIntegrationCore2`'s validityName / original all take spans.
        /// The two working strings (`replacedExpr`, `expressionWithUnchangeables`)
        /// are FRESH `ScratchString`s on the string-scratch tier (the byte-exact
        /// `replaceKeysScratch` twin of `replaceKeysToString`), held under their
        /// scopes across the probe/mint and the Core / Core2 calls.
        /// Unchangeable-args membership is `spanSetContains` over the sorted
        /// run — byte-identical to the former `std::set` lookups.
        ///
        /// @pre `[unchangeableArgsSorted, unchangeableArgsSorted +
        ///      unchangeableArgN)` sorted ascending strictly-unique under
        ///      `compareSpans` (== the former `std::set<std::string>`
        ///      iteration order), spans over buffers stable across the call.
        /// @param expression            The expression to prepare (span over a
        ///                              stable buffer).
        /// @param unchangeableArgsSorted The unchangeable args as a
        ///                              sorted-unique span run.
        /// @param unchangeableArgN      The run length.
        /// @param mb                    The owning LB.
        /// @param validityName          The scope (span over a stable buffer).
        /// @param rootGoal              The `toBeProved` goal driving this
        ///                              preparation (verbatim; span over a
        ///                              stable buffer), or empty for
        ///                              statement-driven preparations
        ///                              (admission / marker replays, the
        ///                              load-time prefill pass). Forwarded to
        ///                              `prepareIntegrationCore2`, which embeds
        ///                              it in every scope payload minted on
        ///                              MAIN (`<goal>_subproof_<bare>`) for
        ///                              disproof cleanup.
        /// @param typedEqualityGoal     True only at the goal door, where
        ///                              @p expression is the `toBeProved` goal
        ///                              itself: a positive `=` goal is then typed
        ///                              on the spot (`resolveEqualityGoalLabel`)
        ///                              and a set- or relation-typed one
        ///                              integrates by extensionality
        ///                              (I-267). Premise
        ///                              preparations (CNFE, admission, replays,
        ///                              prefill) carry rule-local names and stay
        ///                              atomic.
        /// @param twoChangeables        True only for the weak induction
        ///                              hypothesis's two-marker start: the
        ///                              one-changeable gate admits a template
        ///                              with two changeable arguments for this
        ///                              preparation
        ///                              (D-586).
        /// @param splitSets             The forbidden sets of a goal that one
        ///                              weak hypothesis install prepares
        ///                              @p splitN times, one per premise
        ///                              (null when @p splitN is 0); forwarded to
        ///                              `prepareIntegrationCore2`, which files
        ///                              every instruction once per set
        ///                              (D-579).
        /// @param splitN                Number of @p splitSets (0; at least 2, or 1 for a twin premise's goal, D-589).
        /// @param originalGoal          The original integration goal the new
        ///                              instruction serves when it is not its own
        ///                              root: the goal recorded for the
        ///                              integration rule whose marker firing
        ///                              queued @p expression
        ///                              (D-777).
        ///                              Empty: the goal is @p rootGoal when that
        ///                              is given (the goal door, a
        ///                              necessity-check premise and its revival),
        ///                              else @p expression itself, a root.
        /// @invariant Interner sequence: [gates: none] →
        ///            `templateInterner.encode(expression)` → [marker probes:
        ///            none] → `mintTemplateKey(replacedExpr, validityName)`
        ///            (`templateInterner` then `nameMap`) →
        ///            `prepareIntegrationCore` / Core2 interior mints — every
        ///            statement in the retired body's order, only argument
        ///            TYPES at existing calls changed.
        /// @see prepareIntegrationCore2; drainDeferredIntegrationPreps — the
        ///      sealed-view caller.
void prepareIntegration(StrSpan expression,
            const StrSpan* unchangeableArgsSorted, int32_t unchangeableArgN,
            Memory& mb,
            StrSpan validityName,
            StrSpan rootGoal,
            bool typedEqualityGoal = false,
            bool twoChangeables = false,
            const IntegrationForbiddenSets* splitSets = nullptr,
            int32_t splitN = 0,
            StrSpan originalGoal = StrSpan());

/// @brief Tier-2 inner twin of @ref prepareIntegration sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Validates scopes, dispatches negated-compound reductios to `prepareNegatedCompoundContradictionNoDrain` (never for a negated compound that holds a demand marker, `exprHoldsMarker`: a demand text is no statement and nothing is prepared for it, D-1115), and invokes `prepareIntegrationCore2NoDrain` without creating a top-level work queue.
/// @param expression             Goal or marked expression text.
/// @param unchangeableArgsSorted Sorted-unique array of fixed arguments.
/// @param unchangeableArgN       Length of @p unchangeableArgsSorted.
/// @param mb                     Owning logic block.
/// @param validityName           Preparing scope spelling.
/// @param rootGoal               Root goal text, or empty.
/// @param typedEqualityGoal      Whether @p expression is a positive equality goal.
/// @param twoChangeables         Two-marker start flag.
/// @param splitSets              Optional identical-goal forbidden sets (nullable).
/// @param splitN                 Length of @p splitSets.
/// @param originalGoal           Explicit original integration goal, or empty.
/// @return Nothing.
/// @invariant 0% heap; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see prepareIntegration, prepareIntegrationCore2NoDrain, StatementMemory::drainWorkQueue.
void prepareIntegrationNoDrain(StrSpan expression,
            const StrSpan* unchangeableArgsSorted, int32_t unchangeableArgN,
            Memory& mb,
            StrSpan validityName,
            StrSpan rootGoal,
            bool typedEqualityGoal = false,
            bool twoChangeables = false,
            const IntegrationForbiddenSets* splitSets = nullptr,
            int32_t splitN = 0,
            StrSpan originalGoal = StrSpan());

/// @brief The original integration goal a fresh preparation records on its
///        instructions.
///
/// @details
/// Every integration instruction carries the goal whose integration it belongs
/// to (D-777). A
/// fresh preparation decides it once, in this order: an explicit original goal
/// (the goal recorded for the integration rule whose marker firing queued the
/// prepared premise); else the goal driving the preparation (the goal door, a
/// necessity-check premise and its joint-park revival pass it as the root
/// goal); else the prepared expression itself, which makes the preparation a
/// root whose original goal is its own marked goal. Every later copy of an
/// instruction carries the field over unchanged. Pure span selection: nothing
/// is minted or allocated.
///
/// @param originalGoal The explicit original goal, or empty.
/// @param rootGoal     The goal driving the preparation, or empty.
/// @param expression   The prepared expression (the instruction's marked goal).
/// @return The span to record: the first non-empty of the three.
/// @see prepareIntegration, WorkInstruction::setGoal,
///      AdmissionMemory::drainDeferredIntegrationPreps.
static StrSpan originalIntegrationGoal(StrSpan originalGoal, StrSpan rootGoal, StrSpan expression) {
            if (!originalGoal.empty()) return originalGoal;
            if (!rootGoal.empty()) return rootGoal;
            return expression;
        }

/// @brief The original integration goal a marker firing of a rule copy
///        passes to the missing premise it queues.
///
/// @details
/// A marker firing names the fired copy, not the rule
/// (D-777). The
/// copy's owning rules are those the copy's join records in the pool of all
/// rules still name (`JoinRuleStore::copyRuleOwners` on the join records of
/// `overallHashMemory`, keyed by the copy and its install scope, each owner
/// list ascending). Starting at @p scope and walking up
/// through its ancestors, the nearest install scope at which an integration
/// rule owns the copy decides: there the first owning rule that records a
/// goal in `LbMemory::integrationRuleGoals` gives the goal. A scope that lists
/// the copy only under other rules is passed over. A copy that no integration
/// rule owns at the scope or an ancestor (an ordinary rule, a theorem-store
/// rule, whose owners the store holds) gives none: its premise is prepared as
/// a root. Reads only: non-minting lookups and a stack array of owners.
///
/// @param mb            The owning LB (single-threaded seam).
/// @param copyId        The fired copy's rule-interner id in the block (positive,
///                      asserted).
/// @param scope         The firing scope, a minted name (asserted).
/// @param ownerScopeOut Optional out parameter receiving the owner rule's scope
///                      id (`vid`) when non-zero goal id is returned, or `0`
///                      when `0` is returned.
/// @return The goal's `valueInterner` id, or 0 when no integration rule owns
///         the copy (both defined results).
/// @see AdmissionMemory::drainDeferredIntegrationPreps,
///      CompactRuleProcessor::installExpandedIntegrationCompact,
///      originalIntegrationGoal.
static int32_t integrationRuleGoalOf(Memory& mb, int32_t copyId, StrSpan scope,
        NameId* ownerScopeOut = nullptr) {
            assert(copyId > 0 && "integrationRuleGoalOf: a marker firing names its copy");
            NameId vid = mb.nameMap.lookup(scope);
            assert(vid != 0 && "integrationRuleGoalOf: the firing scope is a minted name");
            const HashMemory& hm = mb.overallHashMemory;
            assert(hm.joinRules != nullptr
                && "integrationRuleGoalOf: the memory of all rules reads its join records");
            RuleOwner owners[JoinRuleStore::kMaxCopyRuleOwners];
            for (; vid != 0; vid = mb.nameMap.parentOf(vid)) {
                const RuleOwner copyOwner = packRuleOwner(copyId, vid);
                const int32_t ownerCount = hm.joinRules->copyRuleOwners(copyOwner, hm.joinPool,
                    owners, JoinRuleStore::kMaxCopyRuleOwners);
                for (int32_t j = 0; j < ownerCount; ++j) {
                    const int32_t* goal = mb.lbMemory.integrationRuleGoals.find(owners[j]);
                    if (goal != nullptr) {
                        if (ownerScopeOut != nullptr) *ownerScopeOut = vid;
                        return *goal;
                    }
                }
            }
            if (ownerScopeOut != nullptr) *ownerScopeOut = 0;
            return 0;
        }

/// @brief Whether `prepareIntegration` proves @p expression by a reductio
///        (the negated-compound intercept).
///
/// @details
/// True for a negated compact `!(X[args])` whose core compiles to an
/// entity other than `atomic` and `or`: its integration assumes the
/// positive compact in a `contradiction_` scope
/// (`ImplicationSubproofs::prepareNegatedCompoundContradiction`). A
/// positive form, an atomic core, an or-bodied core (all-branch refutation
/// is not this route) and an uncompiled core answer false.
///
/// @param expression Expression text (span over a stable buffer).
/// @return True when the intercept takes @p expression.
/// @see prepareIntegration, prepareHypothesisPremise.
bool negatedCompoundTakesReductio(StrSpan expression) const {
            if (expression.len < 2 || expression.ptr[0] != '!' || expression.ptr[1] != '(')
                return false;
            const StaticLogicalEntity* negLe = this->definitions.staticImage().compiledEntity(
                extractExpressionUniversalSpan(expression));
            return negLe != nullptr && negLe->category != EntityCategory::Atomic && negLe->category != EntityCategory::Or;
        }

/// @brief Whether an induction step block proves its head also by the
///        step-head reductio.
///
/// @details
/// True only when every condition holds: the batch tries the negated head
/// (`try_contradiction_negated_head`); it is no compressor batch (a
/// compressor node proves directly, D-695); @p mb is a weak or strong step
/// block; @p head is a positive compact (starts with `(`); and its core
/// compiles to an entity of category `existence`, read as
/// `negatedCompoundTakesReductio` reads it. A named definition whose body is
/// an existence compiles to category `existence` under its own name, as a
/// numbered `existence<N>` does. Then the block assumes the negated head in
/// a scope of its own (`ImplicationSubproofs::prepareStepHeadContradiction`,
/// D-1014).
///
/// @param head The step block's head, exactly as its goal is seeded (span
///             over a stable buffer).
/// @param mb   The block.
/// @return True when the block takes the step-head reductio.
/// @invariant Pure; allocates and mints nothing.
/// @see ImplicationSubproofs::prepareStepHeadContradiction,
///      ProofGridBuilder::recordTheoremSeeding, negatedCompoundTakesReductio.
bool stepHeadTakesReductio(StrSpan head, const Memory& mb) const;

/// @brief Prepare one fully bound compound premise of an induction
///        hypothesis; the reductio of a negated premise waits for the
///        hypothesis's positive premises.
///
/// @details
/// The two routes that prepare a fully bound premise of a recursion-owned
/// rule (the install of `AdmissionMemory::updateAdmissionMap` and the
/// re-keyed chain of `AdmissionMemory::updateAdmissionMapRecursion`, I-294)
/// call this instead of `prepareIntegration`. A premise the intercept proves
/// by a reductio (`negatedCompoundTakesReductio`) at a scope that is no
/// integration trial is gated: the gates are the chain's positive elements
/// (no leading `!`) whose every argument is in @p remainingArgs, the
/// premise itself excluded; while one of them is not known at the scope or
/// an ancestor, the reductio parks under it
/// (`ImplicationSubproofs::deferPremiseReductio`) and opens when the
/// arrival drain finds every gate known. A hypothesis fires only when all
/// its premises hold, so a reductio opened before its positive premises
/// hold derives for a rule that cannot fire yet
/// (I-326). Every other premise,
/// and a reductio whose gates are all known, takes `prepareIntegration` as
/// before. Positive premises with an unbound argument are no gates: no
/// single instance of them can be known.
///
/// In a step block with a live step-head scope
/// (`Memory::stepHeadContradictionScope`, not queued for the wipe and not
/// filtered), a reductio premise prepared at `main` is prepared once more at
/// the step-head scope with the same gates: it parks there under its first
/// unknown gate (`ImplicationSubproofs::deferPremiseReductio`), or, with
/// every gate known, opens its reductio scope under the step-head scope
/// (`ImplicationSubproofs::prepareNegatedCompoundContradiction`). Inside the
/// step-head scope the hypothesis is demanded as at `main`
/// (D-1014). Positive premises and the joint-match
/// parking are prepared at `main` only.
///
/// @param element       The fully bound premise (span over a stable buffer).
/// @param chain         The rule's premise chain, @p element among them.
/// @param chainN        Its length.
/// @param remainingArgs The chain's bound arguments, sorted strictly
///                      unique under `compareSpans`.
/// @param remN          Their number.
/// @param mb            The owning LB.
/// @param validityName  The preparing scope.
/// @return Nothing.
/// @see prepareIntegration, ImplicationSubproofs::deferPremiseReductio.
void prepareHypothesisPremise(StrSpan element, const StrSpan* chain, int32_t chainN,
            const StrSpan* remainingArgs, int32_t remN, Memory& mb, StrSpan validityName);

/// @brief Tier-2 inner twin of @ref prepareHypothesisPremise sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Defers gated negated/positive premises when required or forwards directly to `prepareIntegrationNoDrain` without creating a top-level work queue.
/// @param element       Fully bound premise element text.
/// @param chain         Full admission key chain spans.
/// @param chainN        Length of @p chain.
/// @param remainingArgs Sorted-unique fixed argument spans.
/// @param remN          Length of @p remainingArgs.
/// @param mb            Owning logic block.
/// @param validityName  Preparing scope spelling.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see prepareHypothesisPremise, prepareIntegrationNoDrain, StatementMemory::drainWorkQueue.
void prepareHypothesisPremiseNoDrain(StrSpan element, const StrSpan* chain, int32_t chainN,
            const StrSpan* remainingArgs, int32_t remN, Memory& mb, StrSpan validityName);

/// @brief Return whether @p token names a fixed `u_<name>` premise argument.
/// @details Checks length `>= 2` and leading characters `u_`.
/// @param token Premise argument span.
/// @return `true` iff @p token starts with `u_`.
/// @invariant Pure read; allocates nothing.
/// @see premisesJointlyKnownByCandidates.
static GL_FORCEINLINE bool isFixedPremiseToken(StrSpan token) {
            return token.len >= 2 && token.ptr[0] == 'u' && token.ptr[1] == '_';
        }

/// @brief Strip an optional leading `!` negation marker from a premise span.
/// @details Sets @p negatedOut to `true` iff @p premise starts with `!`, returning the positive body span.
/// @param premise    Raw flat premise span.
/// @param negatedOut Receives whether @p premise was negated.
/// @return Body span without the leading `!`.
/// @invariant Pure read; allocates nothing.
/// @see premisesJointlyKnownByCandidates.
static GL_FORCEINLINE StrSpan stripPremiseNegation(StrSpan premise, bool& negatedOut) {
            negatedOut = premise.len > 0 && premise.ptr[0] == '!';
            return negatedOut ? StrSpan(premise.ptr + 1, premise.len - 1) : premise;
        }

/// @brief Return whether @p original is known at @p scope or any ancestor within @p chainLength.
/// @details Scans `mb.nameMap.ancAt(scope, k)` for `0 <= k < chainLength` via read-only `intKnownStatements.find`.
/// @param mb          Owning logical block.
/// @param original    Statement name id to probe.
/// @param scope       Validity scope id whose ancestor chain is searched.
/// @param chainLength Cached ancestor count (`mb.nameMap.ancLen(scope)`).
/// @return `true` iff @p original is known on the scope chain.
/// @invariant Pure read; mints and allocates nothing.
/// @see premisesJointlyKnownByCandidates.
static GL_FORCEINLINE bool knownOriginalOnScopeChain(
            const Memory& mb, NameId original, NameId scope, int32_t chainLength) {
            assert(original != 0 && scope != 0 && chainLength >= 0
                && "knownOriginalOnScopeChain: non-zero original, scope, and non-negative chainLength required");
            for (int32_t ancestorIndex = 0; ancestorIndex < chainLength; ++ancestorIndex) {
                if (mb.intKnownStatements.find(
                        StatementKey{ original, mb.nameMap.ancAt(scope, ancestorIndex) }) != nullptr) {
                    return true;
                }
            }
            return false;
        }

/// @brief Look up @p token's index in `names[0..nameCount)`.
/// @details Scans linearly with `equalSpans`, returning `-1` when absent.
/// @param names     Collected variable name spans.
/// @param nameCount Current number of collected variable names.
/// @param token     Variable token span to locate.
/// @return Zero-based variable index in `[0, nameCount)`, or `-1` when not found.
/// @invariant Pure read; allocates nothing.
/// @see collectPremiseVariables, bindPremiseVariables.
static GL_FORCEINLINE int32_t findPremiseVariableIndex(
            const StrSpan* names, int32_t nameCount, StrSpan token) {
            assert(nameCount >= 0 && (nameCount == 0 || names != nullptr)
                && "findPremiseVariableIndex: nameCount and names pointer must agree");
            for (int32_t variableIndex = 0; variableIndex < nameCount; ++variableIndex) {
                if (equalSpans(names[variableIndex], token)) return variableIndex;
            }
            return -1;
        }

/// @brief Append every non-fixed variable token appearing in @p arguments into `names[0..nameCapacity)`.
/// @details Skips `u_` fixed tokens and duplicates already recorded in `names[0..nameCount)`.
/// @param arguments    Parsed argument spans of one premise body.
/// @param argumentCount Number of argument spans.
/// @param names        Destination variable-name array.
/// @param nameCount    In/out number of unique variable names stored in @p names.
/// @param nameCapacity Capacity of @p names (asserted on insert).
/// @return Nothing.
/// @invariant Zero heap allocation; asserts sufficient @p nameCapacity.
/// @see findPremiseVariableIndex, premisesJointlyKnownByCandidates.
static GL_FORCEINLINE void collectPremiseVariables(
            const StrSpan* arguments, int32_t argumentCount,
            StrSpan* names, int32_t& nameCount, int32_t nameCapacity) {
            assert(argumentCount >= 0 && (argumentCount == 0 || arguments != nullptr)
                && nameCount >= 0 && nameCapacity >= 0 && (nameCapacity == 0 || names != nullptr)
                && "collectPremiseVariables: valid argument and name buffers required");
            for (int32_t argIndex = 0; argIndex < argumentCount; ++argIndex) {
                if (isFixedPremiseToken(arguments[argIndex])) continue;
                if (findPremiseVariableIndex(names, nameCount, arguments[argIndex]) < 0) {
                    assert(nameCount < nameCapacity
                        && "collectPremiseVariables: variable table capacity exceeded");
                    names[nameCount++] = arguments[argIndex];
                }
            }
        }

/// @brief Release all variable bindings recorded in `newlyBound[0..newlyCount)`.
/// @details Clears `bound[newlyBound[k]]` and resets @p newlyCount to zero.
/// @param bound      Per-variable bound-state flags.
/// @param newlyBound Variable indices bound by the current search frame.
/// @param newlyCount In/out count of entries in @p newlyBound.
/// @return Nothing.
/// @invariant Zero heap allocation.
/// @see bindPremiseVariables.
static GL_FORCEINLINE void unbindPremiseVariables(
            bool* bound, const int32_t* newlyBound, int32_t& newlyCount) {
            assert(newlyCount >= 0 && (newlyCount == 0 || (bound != nullptr && newlyBound != nullptr))
                && "unbindPremiseVariables: newlyCount and pointers must agree");
            for (int32_t boundIndex = 0; boundIndex < newlyCount; ++boundIndex) {
                bound[newlyBound[boundIndex]] = false;
            }
            newlyCount = 0;
        }

/// @brief Match and extend variable bindings from one premise against one known statement's arguments.
/// @details When @p checkFixed is true, fixed `u_<name>` arguments must equal `<name>` verbatim; otherwise
///          fixed positions are skipped (already filtered by candidate generation). On any mismatch, rolls
///          back every binding added during this call via @ref unbindPremiseVariables and returns `false`.
/// @param premiseArgs   Premise argument spans (`argumentCount` entries).
/// @param statementArgs Statement argument spans (`argumentCount` entries).
/// @param argumentCount Number of arguments.
/// @param checkFixed    Whether to verify fixed `u_` argument equality.
/// @param names         Collected variable name spans.
/// @param nameCount     Number of collected variable names.
/// @param values        Per-variable bound value spans.
/// @param bound         Per-variable bound-state flags.
/// @param newlyBound    Output buffer receiving indices newly bound by this call.
/// @param newlyCount    In/out count of newly bound indices (reset to zero on failure).
/// @return `true` iff every argument matched and all new bindings remain recorded.
/// @invariant Zero heap allocation; failure leaves @p bound and @p newlyCount rolled back.
/// @see unbindPremiseVariables, premisesJointlyKnownByCandidates.
static GL_FORCEINLINE bool bindPremiseVariables(
            const StrSpan* premiseArgs, const StrSpan* statementArgs, int32_t argumentCount,
            bool checkFixed, const StrSpan* names, int32_t nameCount,
            StrSpan* values, bool* bound, int32_t* newlyBound, int32_t& newlyCount) {
            assert(argumentCount >= 0 && (argumentCount == 0 || (premiseArgs != nullptr && statementArgs != nullptr))
                && nameCount >= 0 && (nameCount == 0 || (names != nullptr && values != nullptr && bound != nullptr && newlyBound != nullptr))
                && "bindPremiseVariables: valid argument and variable-binding buffers required");
            newlyCount = 0;
            for (int32_t argIndex = 0; argIndex < argumentCount; ++argIndex) {
                if (isFixedPremiseToken(premiseArgs[argIndex])) {
                    if (checkFixed
                        && !equalSpans(StrSpan(premiseArgs[argIndex].ptr + 2, premiseArgs[argIndex].len - 2),
                                       statementArgs[argIndex])) {
                        unbindPremiseVariables(bound, newlyBound, newlyCount);
                        return false;
                    }
                    continue;
                }
                const int32_t variableIndex = findPremiseVariableIndex(names, nameCount, premiseArgs[argIndex]);
                assert(variableIndex >= 0 && "bindPremiseVariables: premise variable missing from table");
                if (bound[variableIndex]) {
                    if (!equalSpans(values[variableIndex], statementArgs[argIndex])) {
                        unbindPremiseVariables(bound, newlyBound, newlyCount);
                        return false;
                    }
                } else {
                    values[variableIndex] = statementArgs[argIndex];
                    bound[variableIndex] = true;
                    newlyBound[newlyCount++] = variableIndex;
                }
            }
            return true;
        }

/// @brief Whether premises have one joint instance among the statements
///        known at a scope or its ancestors, via per-premise candidate lists.
///
/// @details
/// D-730, D-1028. One scan lists, per premise and in ascending statement order,
/// the statements matching the sign, core, arity, fixed `u_` arguments, and
/// scope chain. The search then binds the variables premise by premise over
/// these lists in ascending statement order.
///
/// @param premises The premises: flat statements, optionally negated, a fixed
///                 argument spelled `u_<name>`.
/// @param premiseN Their number (at most `MAX_ADMISSION_KEY_ELEMENTS`, asserted).
/// @param mb       The owning block.
/// @param scope    The scope whose chain counts as known.
/// @return True when a joint instance exists; true for no premises.
/// @invariant Read-only; mints nothing; heap-free (bounded stack arrays per
///            premise, the arguments, variables and lists on the worker's
///            container scratch, released on return).
/// @see premisesJointlyKnownWith, deferHypothesisPremiseForJointMatch, reviveJointParkedPremises.
static bool premisesJointlyKnownByCandidates(const StrSpan* premises, int32_t premiseN,
            const Memory& mb, NameId scope) {
            constexpr int32_t kPremiseCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
            assert(premiseN <= kPremiseCap
                && "premisesJointlyKnownByCandidates: more premises than a key holds");
            if (premiseN == 0) return true;
            const int32_t chainN = mb.nameMap.ancLen(scope);
            // The premises' arguments and the variables live on the worker's
            // container scratch, sized by the premises, so this frame stays
            // below the full search's (as stack arrays at their caps they
            // would take about 66 KB, the full search's frame about 44 KB).
            constexpr int32_t kArity = ExecutionParameters::MAX_ARITY;
            const int32_t varCap = premiseN * kArity;
            ScratchArena& arena = workerGenScratch();
            ScratchScope frame(arena);
            bool negated[kPremiseCap];
            StrSpan cores[kPremiseCap];
            int32_t premiseArgN[kPremiseCap];
            StrSpan* premiseArgs = allocScratchArray<StrSpan>(arena, varCap);
            const auto premiseArg = [&](int32_t p, int32_t a) -> StrSpan& { return premiseArgs[p * kArity + a]; };
            StrSpan* names = allocScratchArray<StrSpan>(arena, varCap);
            StrSpan* values = allocScratchArray<StrSpan>(arena, varCap);
            bool* bound = allocScratchArray<bool>(arena, varCap, true);
            int32_t nameN = 0;
            for (int32_t p = 0; p < premiseN; ++p) {
                const StrSpan body = stripPremiseNegation(premises[p], negated[p]);
                cores[p] = extractExpressionSpan(body);
                premiseArgN[p] = getArgsSpans(body, &premiseArg(p, 0), kArity);
                collectPremiseVariables(&premiseArg(p, 0), premiseArgN[p], names, nameN, varCap);
            }
            DirtyState dirty = DirtyState::Clean;
            // (premise, statement id) in ascending statement order.
            PagedVector<int64_t> hits(&arena, &dirty);
            const int32_t knownN = mb.intKnownStatements.count();
            for (int32_t id = 1; id <= knownN; ++id) {
                const StatementKey key = mb.intKnownStatements.decodeKey(id);
                bool statementNegated = false;
                StrSpan statement = stripPremiseNegation(mb.nameMap.decodeView(key.orig), statementNegated);
                if (statement.len < 3 || statement.ptr[0] != '(') continue;
                const StrSpan core = extractExpressionSpan(statement);
                StrSpan statementArgs[ExecutionParameters::MAX_ARITY];
                int32_t statementArgN = -1;
                int8_t onChain = -1;
                for (int32_t p = 0; p < premiseN; ++p) {
                    if (negated[p] != statementNegated || !equalSpans(core, cores[p])) continue;
                    if (statementArgN < 0)
                        statementArgN = getArgsSpans(statement, statementArgs, ExecutionParameters::MAX_ARITY);
                    if (statementArgN != premiseArgN[p]) continue;
                    if (onChain < 0) onChain = knownOriginalOnScopeChain(mb, key.orig, scope, chainN) ? 1 : 0;
                    if (onChain == 0) continue;
                    bool fixedMatch = true;
                    for (int32_t a = 0; a < premiseArgN[p] && fixedMatch; ++a)
                        if (isFixedPremiseToken(premiseArg(p, a)))
                            fixedMatch = equalSpans(StrSpan(premiseArg(p, a).ptr + 2, premiseArg(p, a).len - 2),
                                statementArgs[a]);
                    if (fixedMatch) hits.push_back(packInt32Pair(p, id));
                }
            }
            // Group the hits by premise, each group in ascending statement order.
            int32_t start[kPremiseCap + 1] = {};
            for (int32_t h = 0; h < hits.size(); ++h)
                ++start[static_cast<int32_t>(static_cast<uint64_t>(hits[h]) >> 32) + 1];
            for (int32_t p = 0; p < premiseN; ++p) start[p + 1] += start[p];
            int32_t* lists = allocScratchArray<int32_t>(arena, hits.size() + 1);
            int32_t fill[kPremiseCap];
            for (int32_t p = 0; p < premiseN; ++p) fill[p] = start[p];
            for (int32_t h = 0; h < hits.size(); ++h) {
                const int32_t p = static_cast<int32_t>(static_cast<uint64_t>(hits[h]) >> 32);
                lists[fill[p]++] = static_cast<int32_t>(static_cast<uint32_t>(hits[h]));
            }
            // The search binds the premises in order, depth first on explicit
            // frames (one per premise, D-1011): a frame walks its premise's
            // candidates in ascending statement order and undoes the bindings
            // of the previous candidate before it tries the next.
            struct SearchFrame {
                int32_t next;
                int32_t newly[ExecutionParameters::MAX_ARITY];
                int32_t newlyN;
            };
            SearchFrame frames[kPremiseCap];
            int32_t p = 0;
            frames[0].next = start[0];
            frames[0].newlyN = 0;
            while (true) {
                SearchFrame& f = frames[p];
                unbindPremiseVariables(bound, f.newly, f.newlyN);
                if (f.next >= start[p + 1]) {
                    if (p == 0) return false;
                    --p;
                    continue;
                }
                const int32_t c = f.next++;
                const StatementKey key = mb.intKnownStatements.decodeKey(lists[c]);
                StrSpan statement = mb.nameMap.decodeView(key.orig);
                if (negated[p]) statement = StrSpan(statement.ptr + 1, statement.len - 1);
                StrSpan statementArgs[ExecutionParameters::MAX_ARITY];
                const int32_t statementArgN = getArgsSpans(statement, statementArgs, ExecutionParameters::MAX_ARITY);
                assert(statementArgN == premiseArgN[p]
                    && "premisesJointlyKnownByCandidates: a candidate has the premise's arity");
                (void)statementArgN;
                if (!bindPremiseVariables(&premiseArg(p, 0), statementArgs, premiseArgN[p], /*checkFixed=*/false,
                        names, nameN, values, bound, f.newly, f.newlyN)) {
                    continue;
                }
                if (p + 1 == premiseN) return true;
                ++p;
                frames[p].next = start[p];
                frames[p].newlyN = 0;
            }
        }

/// @brief Whether premises have one joint instance among the statements
///        known at a scope or its ancestors.
///
/// @details
/// Delegates directly to `premisesJointlyKnownByCandidates`.
///
/// @param premises The premises (see `premisesJointlyKnownByCandidates`).
/// @param premiseN Their number.
/// @param mb       The owning block.
/// @param scope    The scope whose chain counts as known.
/// @return True when a joint instance exists; true for no premises.
/// @invariant Read-only; mints nothing; heap-free.
/// @see premisesJointlyKnownByCandidates.
bool premisesJointlyKnownWith(const StrSpan* premises, int32_t premiseN, const Memory& mb, NameId scope) const {
            return premisesJointlyKnownByCandidates(premises, premiseN, mb, scope);
        }

/// @brief Whether the hypothesis's other premises have a joint instance,
///        counting a premise that a parked existence supplies on demand.
///
/// @details
/// `premisesJointlyKnownWith` first. Failing that, a positive premise with one
/// free variable, named by no other premise of the list, counts as available
/// when a cohort parked at the scope or an ancestor, in `rejectedMap` or
/// `rejectedMapIntegration`, matches its marker template (the free variable
/// written `marker`, the fixed arguments without `u_`): the existence is
/// known and its element is released into any descendant scope that asks
/// (`RejectedSourceReplay::releaseAncestorRejectedImpl<false>`). The other premises
/// must still have a joint instance. A hypothesis premise such as
/// primeseq(P) of a sequence P waits on the element P(rec), which exists only
/// in a case scope below the park until the hypothesis reaches it there; the
/// known existence of that element is what lets the hypothesis fire.
///
/// @param premises  The other premises, `u_`-prefixed fixed arguments.
/// @param premiseN  Their number.
/// @param mb        The owning block (the probes update derived caches).
/// @param scope     The park's scope.
/// @return True when the premises are jointly available at @p scope.
/// @see premisesJointlyKnownByCandidates, deferHypothesisPremiseForJointMatch, reviveJointParkedPremises.
bool premisesJointlyAvailable(const StrSpan* premises, int32_t premiseN,
            Memory& mb, NameId scope) {
            if (premisesJointlyKnownWith(premises, premiseN, mb, scope)) return true;
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), textFrame(strings);
            const StrSpan scopeView = mb.nameMap.decodeView(scope);
            const ScratchString scopeText = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
            StrSpan sources[ExecutionParameters::MAX_SCOPE_DEPTH + 1];
            int32_t sourceN = gl::ScopeSyntax::copyStrictAncestorSpans(mb, StrSpan(scopeText), sources, strings);
            sources[sourceN++] = StrSpan(scopeText);
            StrSpan rest[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t restN = 0;
            bool supplied = false;
            for (int32_t i = 0; i < premiseN; ++i) {
                const StrSpan premise = premises[i];
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = premise.len > 0 && premise.ptr[0] == '('
                    ? getArgsSpans(premise, args, ExecutionParameters::MAX_ARITY) : 0;
                int32_t freeAt = -1;
                int32_t freeN = 0;
                for (int32_t a = 0; a < argN; ++a)
                    if (!startsWithSpan(args[a], "u_", 2)) { freeAt = a; ++freeN; }
                bool shared = false;
                for (int32_t j = 0; freeN == 1 && j < premiseN && !shared; ++j) {
                    if (j == i) continue;
                    shared = exprHasExactArg(premises[j], args[freeAt]);
                }
                bool parked = false;
                if (freeN == 1 && !shared) {
                    ScratchScope probeScope(strings);
                    const ScratchString unmarked = markArgScratch(strings, premise, args[freeAt]);
                    const ScratchString markedS =
                        gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(unmarked));
                    const StrSpan marked(markedS);
                    for (int32_t s = 0; s < sourceN && !parked; ++s) {
                        const NameId sourceId = mb.nameMap.lookup(sources[s]);
                        if (sourceId == 0) continue;
                        DirtyState dirty = DirtyState::Clean;
                        PagedVector<int64_t> algebra(&arena, &dirty);
                        canonicalTemplates.matchingCanonicalTemplates(mb, mb.overallHashMemory.rejectedMap,
                            mb.lbMemory.canonicalUses.algebraParkMatches, marked, sourceId, scope, algebra, arena);
                        PagedVector<int64_t> integration(&arena, &dirty);
                        canonicalTemplates.matchingCanonicalTemplates(mb, mb.overallHashMemory.rejectedMapIntegration,
                            mb.lbMemory.canonicalUses.integrationParkMatches, marked, sourceId, scope, integration, arena);
                        parked = algebra.size() > 0 || integration.size() > 0;
                    }
                }
                if (parked) supplied = true;
                else rest[restN++] = premise;
            }
            return supplied && premisesJointlyKnownWith(rest, restN, mb, scope);
        }

/// @brief Park a positive fully bound premise of an induction hypothesis
///        until the hypothesis's other premises have a joint instance.
///
/// @details
/// D-730,
/// the positive twin of D-552: a hypothesis fires only when all its premises
/// hold, so a premise's subproof opened before the other premises can hold
/// together works for a rule that cannot fire. The other premises are the
/// chain's positive elements other than @p element that are not themselves
/// fully bound compound premises (those wait for their own preparation, so
/// two of them never wait on each other); negated elements follow D-552.
/// Their arguments in @p remainingArgs are fixed, the rest are variables
/// (`premisesJointlyKnownByCandidates`). Without a joint instance at @p validityName the
/// premise parks in `rejectedMapSubproof` under its own text with those
/// premises (category `kJointParkCategory`); `reviveJointParkedPremises`
/// prepares it once a joint instance exists, and the premise's own arrival
/// retires the park (it needs no preparation then).
///
/// @param element       The positive fully bound premise.
/// @param chain         The hypothesis chain, @p element among them.
/// @param chainN        Its length.
/// @param remainingArgs The chain's bound arguments, sorted strictly unique.
/// @param remN          Their number.
/// @param mb            The owning block.
/// @param validityName  The preparing scope; one not registered yet parks
///                      nothing.
/// @return True when the premise parked; false when it is to be prepared now.
/// @invariant Mints only the park key and its record.
/// @see prepareHypothesisPremise, premisesJointlyKnownByCandidates, reviveJointParkedPremises.
bool deferHypothesisPremiseForJointMatch(StrSpan element, const StrSpan* chain, int32_t chainN,
            const StrSpan* remainingArgs, int32_t remN, Memory& mb, StrSpan validityName);

/// @brief Prepare the parked hypothesis premises whose other premises now
///        have a joint instance.
///
/// @details
/// D-730.
/// Once per burst, in phase 3 (`Prover::performElemPhase3`), every park key
/// of `rejectedMapSubproof` holding a record of category `kJointParkCategory`
/// is visited in key order: a record whose stored premises have a joint
/// instance at the key's scope (`premisesJointlyKnownByCandidates`) leaves the park and
/// its premise is prepared (`prepareIntegration`, the premise's own
/// arguments as its bound arguments); every other record of the key stays.
///
/// @param mb The owning block.
/// @return Nothing.
/// @invariant Heap-free (the slot's scratch arenas); copies every text before
///            a preparation mints (I-3).
/// @see deferHypothesisPremiseForJointMatch, premisesJointlyKnownByCandidates.
void reviveJointParkedPremises(Memory& mb);

/// @brief Mark the entities of an integration instruction that wait for an
///        unproved operator output (D-784).
///
/// @details
/// An existence entity binds the arguments of its elements that its own
/// signature does not carry. A positive element whose configured output
/// slot (`ce::CoreExpressionConfig::outputIndices`) holds such a bound
/// variable produces it; every other element that holds the variable
/// consumes it. A consumer waits until every producer of each variable it
/// holds is ground (every argument fixed, `u_`-prefixed) and known at
/// @p scopeId or an ancestor (`elementKnownAtOrAbove` on the clean text). A
/// variable without a producer holds nothing, and a producer never waits for
/// its own variable. For `power(a, n, p)` = ∃P: `powSeq(a, n, P)` ∧
/// `fold(P, 0, n, p)`, `powSeq` (output P) produces P and `fold` waits. A
/// producer whose own entity the instruction no longer lists holds: the
/// commit that filled the variable matched it and removed its entity
/// (`cleanInstructionWork`). With @p propertyInputs a positive element
/// configured without outputs (a property) that holds the variable at a
/// configured input slot gates the consumers the same way; the run passes
/// false (maintainer, 2026-11-22: implemented now, tested only in unit
/// tests).
///
/// The walk starts at the entities no other entity lists and descends from
/// every entity it reaches into the entities its elements name, entering a
/// consumer only when it does not wait. An entity the walk never reaches is
/// held, so an entity a waiting consumer shares with a free part stays
/// free.
///
/// @param wi       The rewritten instruction (fills and canonical texts
///                 applied); read only.
/// @param mb       The owning block, read through the known probe.
/// @param scopeId  The preparation scope.
/// @param held     Out: one flag per entity of @p wi (at least
///                 `wi.entityCount()` slots), true when it waits.
/// @param arena    String scratch arena receiving @p parkGate's bytes.
/// @param parkGate Out: the clean text of the first ground producer, in
///                 instruction order, that is not known and holds an entity
///                 that the walk never reaches; untouched otherwise.
/// @param propertyInputs Whether a property with the variable at a
///                 configured input slot also gates its consumers.
/// @return True iff @p parkGate was set: some held entity waits for a ground
///         producer that is not known (and not only for an unfilled one).
/// @invariant Reads only; creates no proof row, park or key.
/// @see prepareIntegrationCore2, reviveUnprovedOutputParks,
///      ImplicationSubproofs::parkUnprovedOutput.
bool holdConsumersOfUnprovedOutputs(const WorkInstruction& wi, Memory& mb,
            NameId scopeId, bool* held, ScratchArena& arena, ScratchString& parkGate, bool propertyInputs) {
            constexpr int32_t kMax = ExecutionParameters::MAX_INSTRUCTION_ENTITIES;
            const int32_t entityN = wi.entityCount();
            assert(entityN <= kMax && "holdConsumersOfUnprovedOutputs: entity count exceeds the instruction table");
            assert(scopeId != 0 && "holdConsumersOfUnprovedOutputs: expected a registered scope");
            // Whether a positive element gates `variable`: it holds the
            // variable at a configured output slot, or, with propertyInputs,
            // it is configured without outputs and holds the variable at a
            // configured input slot.
            const auto produces = [&](StrSpan element, StrSpan variable) -> bool {
                if (element.len == 0 || element.ptr[0] != '(') return false;
                const StaticCoreConfig* cfg = this->definitions.staticImage().coreConfig(extractExpressionSpan(element));
                if (cfg == nullptr) return false;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(element, args, ExecutionParameters::MAX_ARITY);
                for (const int32_t index : cfg->outputIndices)
                    if (index >= 0 && index < argN && equalSpans(args[index], variable)) return true;
                if (propertyInputs && cfg->outputIndices.empty())
                    for (const int32_t index : cfg->inputIndices)
                        if (index >= 0 && index < argN && equalSpans(args[index], variable)) return true;
                return false;
            };

            // Candidates for the park gate: (held entity, its existence, producer element).
            int32_t gateEntity[kMax];
            int32_t gateOwner[kMax];
            int32_t gateProducer[kMax];
            int32_t gateN = 0;
            bool reached[kMax] = {};
            markReachableInstructionEntities(wi, nullptr, reached,
                [&](int32_t p, auto&& reach) {
                    const int32_t elemN = wi.elemCount(p);
                    StrSpan bound[ExecutionParameters::MAX_ARITY];
                    int32_t boundN = 0;
                    if (equalSpans(wi.category(p), StrSpan("existence", 9))) {
                        StrSpan sigArgs[ExecutionParameters::MAX_ARITY];
                        const int32_t sigN = getArgsSpans(wi.signature(p), sigArgs, ExecutionParameters::MAX_ARITY);
                        for (int32_t j = 0; j < elemN; ++j) {
                            StrSpan args[ExecutionParameters::MAX_ARITY];
                            const int32_t argN = getArgsSpans(wi.elemAt(p, j), args, ExecutionParameters::MAX_ARITY);
                            for (int32_t a = 0; a < argN; ++a) {
                                bool known = false;
                                for (int32_t s = 0; s < sigN && !known; ++s) known = equalSpans(sigArgs[s], args[a]);
                                for (int32_t b = 0; b < boundN && !known; ++b) known = equalSpans(bound[b], args[a]);
                                if (known) continue;
                                assert(boundN < ExecutionParameters::MAX_ARITY
                                    && "holdConsumersOfUnprovedOutputs: an existence binds more variables than an expression holds");
                                bound[boundN++] = args[a];
                            }
                        }
                    }
                    for (int32_t j = 0; j < elemN; ++j) {
                        const StrSpan element = wi.elemAt(p, j);
                        bool waits = false;
                        int32_t groundProducer = -1;
                        for (int32_t b = 0; b < boundN; ++b) {
                            if (!gl::exprHasExactArg(element, bound[b]) || produces(element, bound[b])) continue;
                            for (int32_t k = 0; k < elemN; ++k) {
                                if (k == j || !produces(wi.elemAt(p, k), bound[b])) continue;
                                const StrSpan producer = wi.elemAt(p, k);
                                // Matched by the commit that filled the
                                // variable: its entity is gone and it holds.
                                if (findEntityBySignature(wi, producer) < 0) continue;
                                StrSpan args[ExecutionParameters::MAX_ARITY];
                                const int32_t argN = getArgsSpans(producer, args, ExecutionParameters::MAX_ARITY);
                                if (!allSpansPrefixedWithU(args, argN)) {
                                    waits = true;
                                    continue;
                                }
                                ScratchScope probe(arena);
                                const ScratchString clean =
                                    gl::DefinitionExpansion::removeUPrefixScratch(arena, producer);
                                if (equivalenceQueries.elementKnownAtOrAbove(StrSpan(clean), scopeId, mb)) continue;
                                waits = true;
                                if (groundProducer < 0) groundProducer = k;
                            }
                        }
                        const int32_t child = findEntityBySignature(wi, element);
                        if (waits) {
                            if (child >= 0 && groundProducer >= 0) {
                                assert(gateN < kMax && "holdConsumersOfUnprovedOutputs: gate table overflow");
                                gateEntity[gateN] = child;
                                gateOwner[gateN] = p;
                                gateProducer[gateN] = groundProducer;
                                ++gateN;
                            }
                            continue;
                        }
                        reach(child);
                    }
                });
            for (int32_t e = 0; e < entityN; ++e) held[e] = !reached[e];
            for (int32_t g = 0; g < gateN; ++g) {
                if (!held[gateEntity[g]]) continue;
                parkGate = gl::DefinitionExpansion::removeUPrefixScratch(arena,
                    wi.elemAt(gateOwner[g], gateProducer[g]));
                return true;
            }
            return false;
        }

/// @brief Prepare again the parked instructions whose operator output is
///        now known (D-784).
///
/// @details
/// Once per burst, in phase 3 (`Prover::performElemPhase3`), beside
/// `reviveJointParkedPremises`: every park key of `rejectedMapSubproof`
/// holding records of category `ImplicationSubproofs::kOutputParkCategory`
/// is visited in key order. When the key's gate (the canonical producer
/// text) is known at the key's scope (`elementKnownAtOrAbove`), those
/// records leave the park, the key's other records stay, and each stored
/// instruction (entities after the record's entity 0, with its marked
/// goal, path list and forbidden sets) is prepared again as a continuation
/// at the key's scope (`prepareIntegrationCore2`); its consumers now pass
/// `holdConsumersOfUnprovedOutputs`. Records under a gate that is not known
/// stay.
///
/// @param mb The owning block.
/// @return Nothing.
/// @invariant Heap-free (the slot's scratch arenas); copies the scope name
///            before a preparation mints (I-3).
/// @see ImplicationSubproofs::parkUnprovedOutput, holdConsumersOfUnprovedOutputs,
///      reviveJointParkedPremises.
void reviveUnprovedOutputParks(Memory& mb);

/// @brief Whether a visible rule computes a compound operator's value from
///        the operator's fixed arguments alone (D-893), or, in an induction
///        step block, from them and the value a statement names at the
///        predecessor (D-1045).
///
/// @details
/// @p signature must be a compound operator whose only open argument is its
/// uniquely definable output (`AdmissionPolicy::goalShotSlotQualifies`: a
/// positive configured operator with a compiled entity that is not atomic,
/// every other argument `u_`). It is read in its canonical form at @p scope
/// (`CanonicalTemplateMatcher::canonicalAdmissionText`), so an argument the
/// scope's classes equate with a rule's fixed argument binds: a zero block
/// reads the induction variable as the zero. A rule computes it when
/// - its head carries the operator, an owner of it is visible at @p scope
///   (`forEachVisibleHeadChain`: the block's own chains, then the received
///   chains of its theorem store), every fixed `u_` argument of the head
///   equals the signature's argument at its slot, every rule variable of the
///   head binds one argument of the signature consistently, and the head's
///   output slot holds a rule variable that occurs nowhere else in the head;
/// - its premises, bound by the head, compute the head's output variable
///   (`premisesComputeVariable`): the anchor aside, they can be taken in an
///   order in which each is a function value that is read off
///   (`AdmissionPolicy::functionValueIsReadOff`: atomic, or a compound whose
///   definition is a recipe, such as `mac`) at its one uniquely definable
///   output, holding a rule variable that is not yet determined, while every
///   other argument is determined (a `u_` name, an argument of the anchor
///   premise, a variable the head binds, an earlier premise's output); the
///   head's output variable is determined at the end.
/// Such a rule is a recipe: function values at known arguments, one after
/// the other, ending in the operator's value. Rung 1.4a of HWD1 is one
/// (`A(0) = d`, `W(0) = w`, `d * w = t` give `placeVal(0, W, A, t)`).
///
/// For a compound whose own definition is a recipe
/// (`AdmissionPolicy::compoundDefinitionIsRecipe`), the first way also asks
/// that the rule can give the value at @p scope
/// (D-1047). A bound premise that
/// holds a `u_` name that is neither a fixed argument of the signature (also
/// read through the classes of @p scope) nor an argument of the anchor (of
/// the rule's anchor premise or of the block's anchor) reads a function that
/// only the rule fixes, such as the term sequence of a local rule. Such a
/// premise counts only when a statement known at @p scope or at an ancestor
/// names its value at its bound arguments: `knownVersionSettlesMarkedPremise`
/// asked of the premise with `marker` at its output and its `u_` prefixes
/// removed. When one of its other arguments is no `u_` name (an earlier
/// premise's output), no statement can name that value, and it does not
/// count either. A rule with a premise that does not count does not compute
/// the signature, and the next rule is asked. Opening a recipe definition
/// searches no hidden object: its parts are function values, each filled by
/// the one value a statement names, so the definition is prepared where no
/// visible rule can give the value. For a compound whose definition is no
/// recipe the first way is unchanged, and so is the second way.
///
/// The second way, tried when the first fails, holds only in a block whose
/// recursion hypothesis is `(in2[rec,K,s])` (a weak or strong step block; a
/// zero block's hypothesis is `(=[K,zero])`), when the signature holds the
/// induction variable K (read at @p scope) at one of its other slots at least,
/// and when a statement already names the signature's value at the
/// predecessor: the signature's operator with its fixed arguments, `rec`
/// where it holds K, and any name at the output, known at @p scope, at an
/// ancestor of it, or in an `_if_` fence whose fence root is @p scope or an
/// ancestor of it (`valueNamedAtScopeOrFenceBelow`). A fence assumes nothing
/// (I-380), so a statement in it holds at its root. Nothing is assumed about
/// the hypothesis: the value at the predecessor is on the table. The bound
/// premises then compute the head's output when
/// 1. exactly one of them is the step premise `(in2[r,K,s])`: K' names K,
///    s' names s (a `u_` name, or the variable that the rule's anchor
///    premise holds at the slot where the block's anchor statement holds s),
///    and r is a rule variable (no `u_` name, no argument of the anchor
///    premise); it determines r, which stands for the block's `rec`;
/// 2. exactly one of the others is the value at r: the signature's operator
///    with, slot by slot, the signature's arguments, except r where the
///    signature holds K and a rule variable p at the output slot (no `u_`
///    name, not r, no argument of the anchor premise); it determines p;
/// 3. the remaining premises, with r and p spelled as `u_` names, compute the
///    head's output by the walk of the first way.
/// Rung 1.4b of HWD1 is such a rule (`in2[r,k,s]`,
/// `placeVal(r, W, A, p)`, `A(k) = d`, `W(k) = w`, `mac[+,*,p,d,w,e]` give
/// `placeVal(k, W, A, e)`).
///
/// @param mb        The owning block (single-threaded seam).
/// @param signature The instruction part's signature, `u_` form.
/// @param scope     The scope the rule must be visible at (registered).
/// @return True iff @p signature has the shape and such a rule is visible.
/// @invariant Writes no proof container; mints only into the head index's
///            derived interners, synchronizes the derived statement index and
///            builds the canonical view of a scope seen for the first time;
///            0% heap (the slot's scratch arenas).
/// @see holdDefinitionsOfComputedCompounds, forEachVisibleHeadChain,
///      AdmissionPolicy::goalShotSlotQualifies,
///      AdmissionPolicy::functionValueIsReadOff,
///      valueNamedAtScopeOrFenceBelow, AdmissionMemory::decodeStepHypothesis,
///      AdmissionPolicy::compoundDefinitionIsRecipe,
///      knownVersionSettlesMarkedPremise.
bool ruleComputesCompound(Memory& mb, StrSpan signature, NameId scope);

/// @brief Whether a statement names the value of a marked compound premise
///        at a scope, at an ancestor of it, or in an `_if_` fence below it
///        (D-1045).
///
/// @details
/// The statement test of the second way of `ruleComputesCompound`.
/// @p markedExpression has the shape of `markedUniqueCompoundOutput`
/// (asserted): a compound operator with `marker` at its uniquely definable
/// output and block names elsewhere. It is named
/// - at @p scope or an ancestor of it when `markedCompoundPremiseIsSettled`
///   holds there (the shape postings of the statement index, arguments
///   compared through the classes of @p scope);
/// - in a fence below when a statement of the same operator is known at an
///   `_if_` scope (`ScopeSyntax::isIfScope`) whose fence root
///   (`ScopeSyntax::fenceRootOf`, the root the route-3 readers read through
///   `AdmissionMemory::ancestorDemandOwner`) is @p scope or a strict ancestor
///   of it, with every argument but the output equal to the premise's through
///   the classes of that fence. The fences are the owner scopes the statement
///   index lists for the premise's shape (`scopesByShape`); the statements
///   are that index's postings of the shape at the fence (`keysByShape`),
///   each still known (`intKnownStatements`).
/// A fence carries no assumption (I-380), so a statement in it holds at its
/// root. Any name at the output counts.
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a stable buffer).
/// @param scope            The scope asked (registered).
/// @return True iff such a statement is known.
/// @invariant Writes no proof container and mints nothing into the name map;
///            synchronizes only the derived statement index and the canonical
///            view of a scope seen for the first time; 0% heap (the slot's
///            scratch arenas).
/// @see ruleComputesCompound — the caller; markedCompoundPremiseIsSettled.
bool valueNamedAtScopeOrFenceBelow(Memory& mb, StrSpan markedExpression, NameId scope);

/// @brief Whether a known statement already names the value of a compound
///        operator part at the operator's fixed arguments
///        (D-1044).
///
/// @details
/// The second case of a computed compound, beside `ruleComputesCompound`:
/// the value is not computed by a visible rule but already named by a
/// statement. @p signature has the shape required there: a compound operator
/// whose only open argument is its uniquely definable output, every other
/// argument a `u_` name (`AdmissionPolicy::goalShotSlotQualifies`). It is
/// asked as the marked premise a demand for that value would prepare: the
/// `u_` prefixes removed (`DefinitionExpansion::removeUPrefixScratch`) and
/// the output spelled `marker`. `markedCompoundPremiseIsSettled` answers with
/// the lookup of the install gate
/// (D-1041): a statement known at
/// @p scope or at an ancestor of it has the same operator and, at every other
/// slot, an argument equal by the classes of @p scope; its output may be any
/// name. A statement known only in a descendant scope (an integration trial,
/// a subproof) or in another branch of the scope tree does not count. A
/// source parked under the compound's key does not count either: a parked
/// law is woken by a demand, and only the install gate sees the demand.
///
/// @param mb        The owning block (single-threaded seam).
/// @param signature The instruction part's signature, `u_` form.
/// @param scope     The scope the statement must be known at (registered).
/// @return True iff @p signature has the shape and a known statement names
///         its value.
/// @invariant Writes no proof container and mints nothing into the name
///            map; synchronizes only the derived statement index and the
///            scope's canonical view; 0% heap (the slot's scratch arenas).
/// @see ruleComputesCompound, holdDefinitionsOfComputedCompounds,
///      markedCompoundPremiseIsSettled, knownVersionSettlesMarkedPremise.
bool statementNamesCompound(Memory& mb, StrSpan signature, NameId scope);

/// @brief Whether an instruction part has the shape of a fixed-output named
///        compound: a compound operator whose every argument is fixed and
///        whose output is a name the integration minted
///        (D-1112).
///
/// @details
/// The cheap first test of the fixed-output case of the hold, string work
/// only, no statement lookup. True when @p signature is a positive compound
/// operator with a uniquely definable output
/// (`AdmissionPolicy::uniqueOutputCompoundOperator` answers non-null), every
/// argument is a `u_` name, and the output argument without its `u_` prefix
/// is an integration witness name (`classifyWitnessName(name, false).kind`
/// is `WitnessNameKind::Integration`, `int_<depth>_lev_<level>_<serial>`).
/// A block variable, a forced name, an ordinary witness or a replacement
/// name at the output, an open argument, a negated part, an atomic operator,
/// a relation and an operator whose output is not uniquely definable answer
/// false.
///
/// @param signature The instruction part's signature, `u_` form.
/// @param args      Caller buffer of `ExecutionParameters::MAX_ARITY` spans;
///                  receives the arguments when the shape holds.
/// @param argN      Receives the argument count when the shape holds.
/// @param outIdx    Receives the output slot when the shape holds.
/// @return True iff the part has the shape.
/// @invariant Pure read of the compiled definitions; allocates and mints
///            nothing.
/// @see statementNamesFixedOutputCompound — the lookup that follows it;
///      holdDefinitionsOfComputedCompounds — the caller.
bool fixedIntegrationOutputCompound(StrSpan signature, StrSpan* args, int32_t& argN, int& outIdx) const;

/// @brief Whether an element of an instruction part is itself a part of the
///        instruction.
///
/// @details
/// A part that lists no part of the instruction has nothing inside it for
/// the hold to hold: whether the hold treats it as computed changes nothing
/// for the walk. The fixed-output case of the hold therefore asks its
/// statement lookup only for a part that lists one
/// (D-1112). An element counts when
/// `findEntityBySignature` finds it at another index than @p part.
///
/// @param wi   The instruction; read only.
/// @param part The part's index (`0 <= part < wi.entityCount()`, asserted).
/// @return True iff some element of @p part is another part of @p wi.
/// @invariant Pure read; allocates nothing.
/// @see holdDefinitionsOfComputedCompounds, findEntityBySignature.
static bool partListsInstructionEntity(const WorkInstruction& wi, int32_t part);

/// @brief Whether a known statement already names the value of a compound
///        operator part whose every argument is fixed and whose output is a
///        name the integration minted
///        (D-1112).
///
/// @details
/// The fixed-output twin of `statementNamesCompound`. @p signature has the
/// shape of `fixedIntegrationOutputCompound` (answered false otherwise): a
/// positive compound operator with a uniquely definable output, every
/// argument a `u_` name, the output an integration witness name. The output
/// of such an operator is determined by its other arguments, so when a
/// statement names the value at those arguments as W, the part holds
/// exactly when its output X equals W. The question is asked as for the
/// open output: the marked premise a demand for the value would prepare,
/// every `u_` prefix removed and the output slot spelled `marker`, handed to
/// `markedCompoundPremiseIsSettled` at @p scope; the known statement's own
/// output may be any name. The marked premise is built by position: the
/// output's name may also stand at an input slot, and only the output slot
/// is replaced. A statement known only in a descendant scope does not count.
/// The hold asks this only for a part that another part lists and that lists
/// a part itself (`holdDefinitionsOfComputedCompounds`).
///
/// @param mb        The owning block (single-threaded seam).
/// @param signature The instruction part's signature, `u_` form.
/// @param scope     The scope the statement must be known at (registered,
///                  asserted).
/// @return True iff @p signature has the shape and a known statement names
///         its value at its other arguments.
/// @invariant Writes no proof container and mints nothing into the name
///            map; synchronizes only the derived statement index and the
///            scope's canonical view; 0% heap (a stack table and the slot's
///            string scratch arena).
/// @see statementNamesCompound — the open-output case;
///      fixedIntegrationOutputCompound — the shape;
///      holdDefinitionsOfComputedCompounds — the caller;
///      markedCompoundPremiseIsSettled.
bool statementNamesFixedOutputCompound(Memory& mb, StrSpan signature, NameId scope);

/// @brief Record the output of a statement known at `main` as a named value
///        when the statement is the value of a compound operator at arguments
///        that are no unknowns, or the value of a given function at a named
///        index
///        (D-1038,
///        D-1039).
///
/// @details
/// The one writer of `LbMemory::namedValueIds`, called where a non-equality
/// statement row becomes known: the fresh-row write of
/// `StatementMemory::addStatement` (local rows and rows mailed from an
/// ancestor) and `WatchProcessor::commitDerivedLocalRow` (the rows of the
/// class rewrite and the watch twins). Both kinds of statement must be
/// positive, no anchor, and known at `main`.
///
/// A statement `(in2[i,x,F])` (an `in2` statement has three arguments in
/// every configuration, asserted) records nothing else; it records the value
/// x when all of this holds, tested in this order, the cheap tests first:
/// 1. x, the argument at the value position, is an ordinary witness (the
///    encoder's argument iteration is > -1);
/// 2. the index i is no unknown at `main` (the shared per-name answer
///    `unknownValueOf` under `NamedValues::NotRead` is 0);
/// 3. F is a function the block was given: its value at `main`, its class
///    representative there (`CanonicalTemplateMatcher::canonicalMemberIdAtScope`;
///    F itself when it is in no class), is a fixed name of the block (no
///    witness spelling) or a forced name (`classifyWitnessName` answers
///    `WitnessNameKind::Ordinary` or `WitnessNameKind::Forced`) and no product
///    of recursion. An integration name, an ordinary witness and a test name
///    are values the search built: the value of a sequence an integration
///    made (a fold's partial sums) stays counted;
/// 4. neither F as written nor its representative at `main` is an argument
///    of the block's anchor (`ScopeSyntax::anchorArgumentSpans` for the batch
///    anchor, names compared as written): the anchor's unary functions (the
///    successor, the identity) are steps of the forward search and stay
///    counted under every name of their class. A block without an anchor on
///    its chain has no anchor arguments and excludes nothing here;
/// 5. F is a function at `main`: a row known there holds F, up to the
///    classes of `main`, at a slot the uniqueness probe marked single-valued
///    (`AdmissionMemory::functionKnownAtOrAbove`, the test route 7 makes).
///    Statement rows at `main` carry no `u_` spelling, which that function
///    asserts.
/// A statement that becomes known before the row that makes F a function
/// records nothing; the gate keeps counting its value.
///
/// Any other statement records its output's name when all of this holds:
/// 1. its predicate is a compound operator whose one output slot is uniquely
///    definable (`AdmissionPolicy::uniqueOutputCompoundOperator`); an atomic
///    operator (`in3`), a relation and `=` never qualify;
/// 2. the argument at the output is an ordinary witness (the encoder's
///    argument iteration is > -1);
/// 3. every other argument is no unknown at `main` (the shared per-name
///    answer `unknownValueOf` under `NamedValues::NotRead` is 0: not an
///    ordinary witness, a product of recursion, or a name whose class
///    representative at `main` is no ordinary witness).
/// The named values themselves are not consulted, so an argument that is a
/// named witness does not qualify a statement: one application, no chains.
/// When a class change rewrites the statement, its canonical form arrives
/// through `commitDerivedLocalRow` and records its own output name, so the
/// value stays named under its new canonical name.
///
/// @param mb        The owning block; its classes and known rows at `main`
///                  are read and `LbMemory::namedValueIds` may gain the
///                  output's id.
/// @param statement The statement row that has just become known, encoded in
///                  @p mb's name map (its text is `statement.originalId`).
/// @return Nothing; not qualifying is a defined result that records nothing.
/// @invariant Runs only where a statement row is written: phases 1 and 3 and
///            the single-threaded seams, never in the parallel phase 2.
///            Mints nothing into the name map and allocates nothing on the
///            heap: the function test of an `in2` statement reads a scratch
///            copy of the function's name from the worker's string scratch
///            (neither the statement's text nor the representative's name
///            is read after it) and may extend derived class-aware
///            comparison indexes and the class view of `main` only. The
///            set's insertion is idempotent.
/// @see HashRequestGenerator::secondaryValueOf,
///      AdmissionPolicy::countPatternOccurrences — the readers, through
///      `unknownValueOf` under `NamedValues::NotCounted`;
///      AdmissionPolicy::uniqueOutputCompoundOperator, unknownValueOf,
///      CanonicalTemplateMatcher::canonicalMemberIdAtScope,
///      classifyWitnessName, ScopeSyntax::anchorArgumentSpans,
///      AdmissionMemory::functionKnownAtOrAbove — the tests it combines.
void recordNamedValue(Memory& mb, const IntEncodedExpr& statement) const;

/// @brief Whether a rule's premises compute one of its variables by
///        function values at determined arguments
///        (D-893, D-1045).
///
/// @details
/// @p premises are a rule's premises after its head was bound: an argument
/// the head fixes is spelled `u_`. Determined are the `u_` names, every
/// argument of an anchor premise, and the outputs the walk adds. A premise
/// evaluates when it is a positive configured expression with one output
/// slot that the configuration lists as uniquely definable, holding a name
/// that is not determined yet, while its other arguments are determined, and
/// when it is an atomic function value (a function application `in2`, an
/// operation `in3`; its compiled entity is atomic or absent) or a compound
/// whose definition is a recipe of such values
/// (`AdmissionPolicy::compoundDefinitionIsRecipe`: `mac`); its output is
/// then determined. The walk repeats until no premise evaluates. The
/// premises compute @p variable when every premise, the anchor aside, was
/// evaluated and @p variable is determined: the rule is a recipe of function
/// values, each at arguments already known, ending in the value. A premise
/// that evaluates nothing (a typing, a relation, a negated premise, an
/// operator whose output is already determined, a compound whose definition
/// constructs an object) makes the answer false: such a compound's value is
/// not read off, it has to be constructed, and a rule over such values
/// cannot stand in for a definition (ENT2's lemma "powSeq, fold give power"
/// is no recipe).
/// The walk itself is `AdmissionPolicy::premisesEvaluate`, shared with the
/// goal-shot pass (D-1050); this
/// member asks it with the variable.
///
/// @param premises The bound premises, in rule order (at most 64).
/// @param premiseN Their number.
/// @param variable The rule variable asked for (the head's open output; not
///                 empty).
/// @return True iff the premises compute @p variable.
/// @invariant Pure read of the texts and the configuration; 0% heap.
/// @see AdmissionPolicy::premisesEvaluate — the walk;
///      ruleComputesCompound, forEachGoalDemandVariant.
bool premisesComputeVariable(const StrSpan* premises, int32_t premiseN, StrSpan variable) const;

/// @brief Do the premises of a rule in an induction step block compute a
///        goal shot's open output from the block's predecessor value
///        (D-1162)?
///
/// @details
/// Extracts the step-lemma check shared with @ref ruleComputesCompound
/// (D-1045) so @ref forEachGoalDemandVariant also waives the four-premise
/// floor when a rule below the floor is an inductive step lemma in a step
/// block whose recursion hypothesis is `(in2[rec, K, s])`. Evaluates true when
/// @p mb has such a step hypothesis, @p targetArgs holds canonical K in at
/// least one non-output slot, and @p bound contains:
/// 1. a unique step premise `(in2[r, K', s'])` matching K and s canonically
///    at @p scope (either `u_`-prefixed or via the rule's anchor premise) with
///    a rule-variable predecessor `r`;
/// 2. a unique predecessor-value premise of @p operatorName of arity
///    @p targetArgN with a rule-variable output `p != r`, `r` in every
///    induction slot, and every other fixed slot matching @p targetArgs
///    canonically at @p scope;
/// 3. remaining premises that satisfy @ref premisesComputeVariable for
///    @p openVariable once `r` and `p` are marked `u_`-prefixed.
///
/// @param mb              The owning logical block.
/// @param scope           The registered target validity scope.
/// @param operatorName    The target expression's operator core name.
/// @param outputSlot      Output slot index within @p targetArgs.
/// @param targetArgs      Target expression arguments (bare for a goal shot,
///                        `u_`-prefixed when @p targetUPrefixed is true).
/// @param targetArgN      Number of arguments in @p targetArgs.
/// @param targetUPrefixed True when fixed slots in @p targetArgs carry `u_`.
/// @param bound           Head-bound rule premises (at most 64).
/// @param premiseN        Number of premises in @p bound.
/// @param openVariable    Rule variable asked for at @p outputSlot.
/// @param strArena        Caller's string-tier scratch arena (scoped inside).
/// @return True iff the step-block premises compute @p openVariable.
/// @invariant Pure read of block classes, anchor syntax, and definition config;
///            0% heap (uses bounded @p strArena scratch scope).
/// @see premisesComputeVariable, ruleComputesCompound, forEachGoalDemandVariant.
bool stepRulePremisesComputeVariable(Memory& mb, NameId scope, StrSpan operatorName,
                                     int32_t outputSlot, const StrSpan* targetArgs,
                                     int32_t targetArgN, bool targetUPrefixed,
                                     const StrSpan* bound, int32_t premiseN,
                                     StrSpan openVariable, ScratchArena& strArena) const;

/// @brief Hold every part of an instruction that is reachable only through
///        the definition of a compound operator whose value a visible rule
///        computes (D-893) or a known statement names
///        (D-1044), or of a compound
///        operator below an open-output compound whose definition only
///        describes its own open output
///        (D-1046).
///
/// @details
/// This function is the one place that decides which instruction parts are
/// closed; the retire (`retireInstructionsInsideComputedCompounds`), the
/// demand refusal of a held part (`markedPremiseInsideComputedCompound`) and
/// the wipe of orphan subproofs read the decision through it.
///
/// A part is a computed compound when `ruleComputesCompound` (a visible rule
/// gives its value as a fact), `statementNamesCompound` (a known statement
/// already states its value) or `statementNamesFixedOutputCompound` (every
/// argument fixed, the output an integration witness name, and a known
/// statement states the value at the other arguments,
/// D-1112) accepts it; the walk never
/// descends from it, on any path. The fixed-output case is first only a
/// string test (`fixedIntegrationOutputCompound`); its statement lookup is
/// asked only for a part that another part lists, never the instruction's
/// root, and that lists a part itself (`partListsInstructionEntity`), so an
/// instruction without the shape pays nothing more. A part of the shape of a
/// goal shot
/// (`AdmissionPolicy::goalShotSlotQualifies`: a positive compound operator
/// with only its uniquely definable output open, every other argument a `u_`
/// name) whose definition does not compute that output
/// (`AdmissionPolicy::definitionComputesOutput` is false, as for `termSeq`)
/// is closed only on a path below an open-output compound: opening it there
/// could only test known objects as candidates for an object of a value that
/// is itself still open above it. On a path where no part of goal-shot shape
/// lies above it (the ground goal `placeVal[…,t]`, whose proof must build the
/// term sequence; a compound above with two open arguments or with an output
/// that is not uniquely definable leaves it open too, and a computed or named
/// compound above holds it anyway) or where it is the instruction's root (a
/// marked demand for its own value), it is walked as before. With
/// @p closeDescribedOutputs false no describing part is closed and only
/// computed and named compounds hold parts: the refusal of a held part
/// (`markedPremiseInsideComputedCompound`) reads the hold that way, since
/// nothing states the value of a part that only the closure holds.
///
/// The walk is the reachability of `markReachableInstructionEntities` over
/// two states per part: reached on a path with no part of goal-shot shape
/// above it, or reached below such a part. It starts at the parts no other
/// part lists and that are not held already (`holdConsumersOfUnprovedOutputs`
/// runs first), in the first state. Each state of each part is expanded once
/// into the parts its elements name: not at all for a computed compound, not
/// for a describing part in the second state, and otherwise into the second
/// state when the part is of goal-shot shape or was itself reached in the
/// second state, into the first state else. The instruction's root therefore
/// sets the second state for its parts when it is itself of goal-shot shape,
/// a marked compound premise such as `placeVal[…,marker]`. A part reached in
/// both states is expanded in both, so a describing part that one path closes
/// and another opens stays open, and the parts of its definition are reached.
/// A part the walk never reaches in either state is held: the entity loop of
/// `prepareIntegrationCore2` opens no subproof, installs no compact and files
/// no key for it. A part that a free part also lists stays free, and a closed
/// compound itself stays free (its key is filed, and a fact that names its
/// value fills it). When no part is a computed compound and no describing
/// part is reached in the second state, nothing is held.
///
/// @param wi      The rewritten instruction; read only.
/// @param mb      The owning block.
/// @param scopeId The preparation scope (registered).
/// @param held    In: the parts held already. Out: those and the parts held
///                here (at least `wi.entityCount()` slots).
/// @param closeDescribedOutputs True (the preparation, the retire and the
///                wipe of orphan subproofs) closes a describing part below an
///                open-output compound; false (the refusal of a held part)
///                closes only computed and named compounds.
/// @return True iff a part was newly held.
/// @invariant Reads only; creates no proof row, park or key; 0% heap (stack
///            tables of `MAX_INSTRUCTION_ENTITIES` entries).
/// @see AdmissionPolicy::definitionComputesOutput, ruleComputesCompound,
///      statementNamesCompound, statementNamesFixedOutputCompound,
///      markReachableInstructionEntities — the walk it extends by the second
///      state; prepareIntegrationCore2,
///      retireInstructionsInsideComputedCompounds.
bool holdDefinitionsOfComputedCompounds(const WorkInstruction& wi, Memory& mb, NameId scopeId, bool* held,
        bool closeDescribedOutputs = true);

/// @brief Remove the filed integration instructions whose key lies inside
///        the definition of a compound operator that a visible rule now
///        computes (D-893) or a known statement now names
///        (D-1044).
///
/// @details
/// A key filed before the computing rule became visible (a theorem of the
/// same batch reaches the block through its theorem store in a later burst)
/// or before the naming statement became known would go on catching
/// candidates for the definition's inner objects. When the block's visible
/// rules have changed since the last check
/// (`Memory::computedCompoundRulesStamp`: the count of
/// `overallHashMemory.originals` and `theoremStoreCursor`), its class view
/// has (`Memory::computedCompoundClassVersion`) or its known statements have
/// (`Memory::computedCompoundKnownStamp`: the key-set generation of
/// `intKnownStatements`, which moves whenever a statement becomes known in
/// the block), every key of `admissionMapIntegration` is visited in key
/// order: each stored instruction whose part with the key's text is held by
/// `holdDefinitionsOfComputedCompounds` at the key's scope is removed, the
/// others stay with their consumed values, and a key left without an
/// instruction is erased. Called at the start of phase 1, after the theorem
/// store cursor moved and before the mail absorb. The hold also holds the
/// definition of a compound that only describes its open output where it
/// stands below an open-output compound
/// (D-1046); that test reads the configuration
/// and the instruction alone, so `prepareIntegrationCore2` applies it from
/// the first preparation on and the retire needs no stamp of its own for it.
///
/// It then queues implication subproofs on `pendingWipeScopes`
/// (D-1049). Nothing records which
/// instruction opened a subproof, so the selection is an instance match
/// against the held implication parts of the removed instructions, minus
/// the subproofs that a present requester can still use. After all keys are
/// visited, an open bare implication subproof (`<parent>_boundary_<payload>`
/// without a `<goal>_subproof_` prefix, which only `main` carries; a goal
/// preparation below `main` makes a bare payload too) whose parent scope P is
/// the scope of a key that lost an instruction is queued when
/// (a) its payload is an instance (`payloadIsInstanceOfPart`, at P) of an
///     implication part of a removed instruction of a key at P that the hold
///     held, and
/// (b) no instruction still filed in `admissionMapIntegration` and no
///     instruction parked in `rejectedMapSubproof` whose key scope is P, an
///     ancestor of P or a descendant of P has an implication part of which
///     the payload is an instance and that its hold does not hold. The hold
///     is read at the requester's key scope: a filed instruction as stored;
///     a parked instruction of `kOutputParkCategory` without its entity 0, as
///     `reviveUnprovedOutputParks` prepares it; a parked implication with no
///     hold, as `openImplicationSubproof` reopens it.
/// The wipe drain at the end of the same phase 1's `standardProcessing`
/// removes each queued scope with its nested scopes, and its reductio
/// follows. The payload is then closed for good: its prepared key stays, so
/// every later request at P, and a continuation below P, finds it prepared.
/// Requests that arise after the retire are not asked. A scope already
/// closed or queued is not queued again.
///
/// When the stamps moved, the pass first runs the re-check of evaluated
/// compound premises (`prepareEvaluatedCompoundPremises`,
/// D-1048): a filed
/// marked recipe compound premise whose parts the block now knows gets its
/// ground instance prepared. Its count is not part of the answer.
///
/// @param mb The owning block (single-threaded seam).
/// @return The number of removed instructions.
/// @invariant Writes `admissionMapIntegration`, the three stamps, the change
///            mark of `canonicalUses.integrationDemands` for a key that kept
///            instructions, and `pendingWipeScopes`. The holds it asks
///            synchronize the derived statement index, initialize canonical
///            scope views and mint into the head index's derived interners
///            (`ruleComputesCompound`); the selection initializes the
///            canonical view of each scope of a removed part. An instruction
///            whose key part is not held is kept with its values; only open
///            bare implication subproofs are queued; proof history is not
///            written; 0% heap.
/// @see holdDefinitionsOfComputedCompounds, prepareIntegrationCore2,
///      payloadIsInstanceOfPart,
///      ImplicationSubproofs::forEachPreparedImplicationSubproof,
///      ImplicationSubproofs::retireSettledImplicationSubproofs — the other
///      retirements of implication subproofs.
int32_t retireInstructionsInsideComputedCompounds(Memory& mb);

/// @brief Whether the payload of an implication subproof is an instance of
///        an implication part of an integration instruction
///        (D-1049).
///
/// @details
/// The inverse of how a stored part becomes a payload. Case A of
/// `prepareIntegrationCore2` (`ImplicationSubproofs::openImplicationSubproof`)
/// opens an implication part only when every argument of its signature has
/// the `u_` prefix: the replay of a stored instruction replaces each open
/// argument (one without `u_`: `marker`, a `pi_` name, an existence
/// variable) at every place it stands by one `u_` value, the signature is
/// written in the canonical admission text of the scope, and the payload is
/// that signature with its `u_` prefixes removed. So @p payload is an
/// instance of @p part when it has the part's name and arity, at every `u_`
/// argument of the part it has that name without the prefix, and an open
/// variable that stands at several places has one value there. Names are
/// compared through the classes of @p scope
/// (`CanonicalTemplateMatcher::canonicalArgumentAtScope`, as
/// `statementNamesCompound` compares arguments): the opening wrote the
/// canonical names of its time, and classes may have merged since.
///
/// @param mb      The owning block; its canonical view at @p scope is
///                initialized.
/// @param part    The part's signature in `u_` form, a positive compact
///                `(name[...])`.
/// @param payload The bare payload of an implication subproof, or a marked
///                compound premise whose `marker` stands against the part's
///                open argument (`markedPremiseInsideComputedCompound`); a
///                positive compact `(name[...])`.
/// @param scope   The scope the names are compared at: the subproof's parent
///                scope, or the demand's scope (registered).
/// @return True iff @p payload is an instance of @p part at @p scope.
/// @invariant Reads only: non-minting `NameMap::lookup`, the member
///            representatives and `NameMap::decodeView`; allocates nothing.
/// @see retireInstructionsInsideComputedCompounds,
///      markedPremiseInsideComputedCompound — the callers;
///      ImplicationSubproofs::openImplicationSubproof — the construction it
///      inverts; statementNamesCompound — the same comparison of arguments.
bool payloadIsInstanceOfPart(Memory& mb, StrSpan part, StrSpan payload, NameId scope);

/// @brief Visit the integration instructions stored in a cold integration
///        map under the keys whose scope a filter accepts, each loaded with
///        its fields (D-1045).
///
/// @details
/// The walk the retire's requester collection
/// (`retireInstructionsInsideComputedCompounds`) and the demand gate's third
/// answer (`markedPremiseInsideComputedCompound`) share. Keys are read in
/// their cold order; a key whose scope @p acceptScope refuses is not loaded.
/// The instructions of an accepted key are loaded one by one
/// (`ArenaIntegrationMap::buildFromCold`, `loadInstructionInto`: every part,
/// the marked goal, the original goal and the path list) on @p arena, inside
/// one frame per key, and handed to @p visit with the key's scope. The walk
/// stops at the first visit that returns true.
///
/// @tparam ColdMap     A cold integration map (`admissionMapIntegration`,
///                     `rejectedMapSubproof`).
/// @tparam AcceptScope Callable `bool(NameId keyScope)`.
/// @tparam Visit       Callable `bool(const WorkInstruction& record, NameId
///                     keyScope)`; true stops the walk.
/// @param mb          The owning block (its value interner decodes the
///                    records).
/// @param map         The map to read; read only.
/// @param arena       Page-tier scratch arena for the loaded records; each
///                    key's frame is rewound before the next key.
/// @param acceptScope The scope filter of the keys.
/// @param visit       The visitor.
/// @return True iff a visit stopped the walk.
/// @invariant Reads the map only; 0% heap.
/// @see retireInstructionsInsideComputedCompounds,
///      markedPremiseInsideComputedCompound.
template <typename ColdMap, typename AcceptScope, typename Visit>
static bool forEachStoredInstruction(Memory& mb, const ColdMap& map, ScratchArena& arena,
        AcceptScope&& acceptScope, Visit&& visit) {
    const int32_t keyCount = map.count();
    for (int32_t id = 1; id <= keyCount; ++id) {
        const int64_t pk = map.keyAt(id);
        const NameId scope = Codec<StatementKey>::decode(pk).validity;
        if (!acceptScope(scope)) continue;
        ScratchScope runFrame(arena);
        ArenaIntegrationMap entries(&arena, &mb.valueInterner);
        entries.buildFromCold(map, pk);
        for (int32_t e = 0; e < entries.entries.size(); ++e) {
            WorkInstruction record(&arena);
            entries.loadInstructionInto(e, record, mb.valueInterner);
            if (visit(static_cast<const WorkInstruction&>(record), scope)) return true;
        }
    }
    return false;
}

/// @brief Park a determined compound premise of a goal's matched chain
///        until the chain's determined atomic premises are known.
///
/// @details
/// D-731,
/// D-406's rule applied to the necessity check: there an implication inside
/// an and waits for the and's elements with fixed arguments; here a premise
/// the goal's head match determines, whose compiled entity is not atomic
/// (its preparation opens subproofs or integrations), waits for the chain's
/// other determined premises that are atomic (or have no compiled entity),
/// positive or negated, with every argument fixed after the head match.
/// Such a premise cannot be built by the chain's own preparations, and the
/// chain fires for the goal only when it holds. While one of them is not
/// known at @p validityName or an ancestor, @p premise parks in
/// `rejectedMapSubproof` under its own canonical text (category
/// `kJointParkCategory`, the gates as its elements, @p rootGoal as its
/// marked goal); `reviveJointParkedPremises` prepares it under that goal
/// once every gate is known, and its own arrival retires the park.
///
/// @param premise        The determined premise, `u_` prefixes removed.
/// @param instantiated   Every premise of the chain after the head match, in
///                       chain order (`u_` marks a fixed argument).
/// @param instantiatedN  Their number.
/// @param self           The position of @p premise among them.
/// @param mb             The owning block.
/// @param validityName   The goal's scope; one not registered yet parks
///                       nothing.
/// @param rootGoal       The goal the preparation serves.
/// @return True when the premise parked; false when it is to be prepared now.
/// @invariant Mints only the park key and its record.
/// @see checkNecessityForEquality, premisesJointlyKnownByCandidates, reviveJointParkedPremises.
bool deferNecessityPremise(StrSpan premise, const StrSpan* instantiated,
            int32_t instantiatedN, int32_t self, Memory& mb, StrSpan validityName, StrSpan rootGoal) {
            // A necessity park carries its goal: a retired induction
            // hypothesis's park eraser keeps it apart from the hypothesis's
            // goal-less joint parks (ImplicationSubproofs::eraseRetiredHypothesisParks).
            assert(rootGoal.len > 0 && "deferNecessityPremise: a necessity park names its goal");
            const StaticLogicalEntity* premiseEntity =
                this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(premise));
            if (premiseEntity == nullptr || premiseEntity->category == EntityCategory::Atomic) return false;
            const NameId scope = mb.nameMap.lookup(validityName);
            if (scope == 0) return false;
            StrSpan gates[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t gateN = 0;
            for (int32_t q = 0; q < instantiatedN; ++q) {
                if (q == self) continue;
                const StrSpan candidate = instantiated[q];
                const StrSpan body = candidate.len > 0 && candidate.ptr[0] == '!'
                    ? StrSpan(candidate.ptr + 1, candidate.len - 1) : candidate;
                const StaticLogicalEntity* entity = this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(body));
                if (entity != nullptr && entity->category != EntityCategory::Atomic) continue;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(body, args, ExecutionParameters::MAX_ARITY);
                bool fixed = argN > 0;
                for (int32_t a = 0; a < argN && fixed; ++a)
                    fixed = args[a].len >= 2 && args[a].ptr[0] == 'u' && args[a].ptr[1] == '_';
                if (!fixed) continue;
                assert(gateN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                    && "deferNecessityPremise: more gates than a key holds");
                gates[gateN++] = candidate;
            }
            if (gateN == 0 || premisesJointlyKnownWith(gates, gateN, mb, scope)) return false;
            parkJointPremise(mb, scope, validityName, premise, gates, gateN, rootGoal);
            return true;
        }

//#pragma optimize("", off)

/// @brief Return whether @p chainId has at least one live owner visible at @p goalScope.
///
/// @details
/// For a theorem-store chain (@p fromStore is true), every recorded owner
/// lives at `main` (asserted), and cumulative store-side filtering was already
/// applied by the caller. For a block chain (@p fromStore is false), an owner
/// passes when its scope is not ignored by Phase-3 exclusion
/// (`Memory::phase3IgnoresScope`), has no filtered or wipe-queued ancestor
/// (`intValidityNamesToFilter`, `pendingWipeScopes`), and combines with
/// @p goalScope via `ScopeSyntax::joinFactScopes` yielding `@p goalScope` or a
/// strict ancestor of `@p goalScope` (covering ancestor/self owners, an `_if_`
/// owner seen by a negated contradiction scope or below it, and sibling `_if_`
/// scopes under one negated contradiction scope, `D-1005`).
///
/// @param mb        The owning logical block.
/// @param src       The block holding @p chainId (`mb` or the theorem store block).
/// @param chainId   Chain id in `src.overallHashMemory.originals` (`>= 1`).
/// @param goalScope Minted validity scope id of the goal (`!= 0`).
/// @param fromStore `true` when @p src is the theorem store block.
/// @return `true` iff at least one owner of @p chainId is live and visible at @p goalScope.
/// @invariant Pure read; allocates nothing and mints nothing.
/// @see checkNecessityForEquality, ScopeSyntax::joinFactScopes.
bool chainOwnerVisibleAtGoalScope(const Memory& mb, const Memory& src,
                                  int32_t chainId, NameId goalScope,
                                  bool fromStore) const;

/// @brief Prepare the integration of every premise of every rule chain whose
///        head can establish a goal up to one or two `(1)`-typed constants
///        (CNFE), and add the demanded variable copies.
///
/// @details
/// Candidates are the chains of the masked-key family of `OriginalsHeadIndex`
/// whose key equals the goal's key masked at one slot, or at two slots when
/// at least one other slot remains, and whose rule chain has at least one
/// live owner visible at @p validityName
/// (`chainOwnerVisibleAtGoalScope`, `D-1005`); the key
/// carries the sign, so a rule
/// concluding the goal's negation is never a candidate. Each constant is
/// replaced in every premise by the goal's argument at its slot, and every
/// premise whose arguments are then all fixed is prepared for integration. A
/// premise that still holds a bound argument the head does not fix is neither
/// prepared nor counted for a copy verdict: removing the `u_` prefixes would
/// read that variable as the block's same-spelled name
/// (D-534). A premise that reads `!(=[Y,Y])` after
/// the replacement is skipped the same way: it can never hold, so it is
/// neither prepared nor counted for a copy verdict
/// (D-535). A constant demands a variable copy
/// `(=[Y,Y_copy])` of its goal argument Y when the replacement makes Y occur
/// at least twice in a premise where it occurred once (the premise already
/// held Y as a fixed argument), unless Y is already in an equivalence class at
/// the goal's scope; with two constants each gets its own verdict and copy
/// (D-483). The class test reads Y by its block name and the copy is written
/// at the goal's scope (D-536). Once a chain's copies are written, each of
/// its determined OR premises shaped like a registered equality
/// introduction's head requests that introduction's instance, spelled with
/// the copies (`RejectedSourceReplay::requestEqualityIntroductions`,
/// D-815); a copy an earlier visit
/// wrote counts as written; an anchor argument whose
/// anchor slot is not `(1)` is never a copy target (asserted,
/// I-327). In a join batch no copy verdict is
/// taken and nothing is requested: the premise is prepared as it reads,
/// since the join binds two variables to one name
/// (D-863). Only chains with an id of at least
/// @p firstChainId are visited: the goal door passes `1`, the goal rescan
/// passes the first chain its previous rescans left unvisited, since a
/// repeated visit of a (goal, chain) pair changes nothing. The candidate list
/// is snapshotted at entry; chains minted by the preparations are left to the
/// next call.
/// A registered open goal can request the sole remaining bound argument of
/// a positive atomic single premise, when an installed owner is visible at
/// the goal scope. The argument is marked before removing u_ prefixes; every
/// other argument stays fixed. Ordinary admission records the demand and
/// wakes parked sources; atomic self-integration remains
/// excluded (D-488).
///
/// @param inputExprStr The goal (span over a caller-stable buffer).
/// @param mb           The owning LB.
/// @param validityName The goal's scope (span over a caller-stable buffer).
/// @param firstChainId The smallest chain id to visit; `>= 1`.
/// @param firstStoreChainId The smallest chain id of the block's theorem
///                     store to visit; `>= 1`. With shared theorem storage the
///                     store's chains the block has received are visited after
///                     the block's own, through the store's head index and
///                     rule interner (D-663).
/// @return Nothing.
/// @invariant Zero heap; visits the block's candidates, then the store's, each
///            in ascending chain-id order.
/// @see OriginalsHeadIndex, maskedHeadKey, prepareIntegration.
void checkNecessityForEquality(StrSpan inputExprStr, Memory& mb, StrSpan validityName,
                                       int32_t firstChainId, int32_t firstStoreChainId);

/// @brief Tier-2 inner twin of @ref checkNecessityForEquality sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Scans matching chains in `[firstChainId..]` and theorem-store chains, updating algebra admission via `updateAdmissionMapNoDrain`, preparing determined premises via `prepareIntegrationNoDrain`, and queueing variable-copy equalities via `depositVariableCopyEqualityNoDrain`.
/// @param inputExprStr      Target expression or goal text.
/// @param mb                Owning logic block.
/// @param validityName      Goal's validity scope spelling.
/// @param firstChainId      Smallest chain id to inspect (`>= 1`).
/// @param firstStoreChainId Smallest theorem-store chain id to inspect (`>= 1`).
/// @return Nothing.
/// @invariant Zero heap; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see checkNecessityForEquality, rescanGoalsAgainstNewChainsNoDrain, StatementMemory::drainWorkQueue.
void checkNecessityForEqualityNoDrain(StrSpan inputExprStr, Memory& mb, StrSpan validityName,
                                       int32_t firstChainId, int32_t firstStoreChainId);

/// @brief Visit the goal-driven marked-head implications of the rules
        ///        whose head can conclude a missing expression
        ///        (D-574).
        ///
        /// @details
        /// The rule search of the goal-driven operator demand. Candidates are
        /// the rule chains whose head carries @p expression's operator
        /// (`OriginalsHeadIndex::chainsWithHead`, ascending chain id,
        /// snapshotted at entry) with the expression's sign and an owner
        /// visible at @p validity. The head is bound to the expression: a fixed
        /// `u_` argument must name the expression's argument at its slot, a
        /// rule variable binds to it (consistently where it repeats), and each
        /// bound variable is replaced in the premises by the `u_` form of its
        /// value.
        ///
        /// Then each positive operator premise (a configured operator, never
        /// the anchor) whose output argument the head leaves open — a rule
        /// variable occurring once in it — qualifies when the premises that do
        /// not name that output hold at least
        /// `ExecutionParameters::kGoalDemandMinPresentPremises` positive
        /// non-anchor premises (a goal shot needs none of that minimum when
        /// the rule's premises compute the head's open value,
        /// `premisesComputeVariable`, D-894, when an inductive step lemma in a
        /// step block computes it from the predecessor value,
        /// `stepRulePremisesComputeVariable`,
        /// D-1162, or when the operator
        /// premise is a function value that is read off,
        /// `AdmissionPolicy::functionValueIsReadOff`,
        /// and every present premise names a variable
        /// the head binding fixed that is no argument of the anchor premise,
        /// `AdmissionPolicy::presentPremisesNameShotValues`,
        /// D-1051) and fix every other argument of the operator
        /// premise: a `u_` name, or an argument of a present premise, the
        /// anchor included (an anchor-slot argument is ground, D-287). For
        /// each, @p sink receives the present premises followed by the
        /// operator premise, the output argument, and the identity text: the
        /// fully bound implication of the present premises and the operator
        /// premise with `marker` in its output slot. A rule with no present
        /// premise gives no variant: every premise beside the operator
        /// premise names the output, or the rule has no other premise (a
        /// block's own rule "every entry of the word is the value at its
        /// index" has no anchor premise). A marked-head implication needs a
        /// present premise (`HashRuleInstaller::installGoalDemandVariant`).
        ///
        /// A goal shot (D-892) passes a marked expression
        /// instead: one `marker` argument, at the output slot of a configured
        /// operator. The head's argument there stays an open rule variable (a
        /// fixed `u_` argument or a variable repeated elsewhere in the head
        /// rejects the chain), and only the operator premise whose output is
        /// that variable qualifies: the premise that carries the value the
        /// shot asks for (rung 1.4b's `mac` for a `placeVal` shot).
        ///
        /// @tparam Sink Callable `void(const StrSpan* key, int32_t keyN,
        ///              StrSpan markedArg, StrSpan identity)`; it may mint into
        ///              the block's interners (every chain text is copied
        ///              first).
        /// @param mb         The owning LB; its head index is built (asserted).
        ///                   With shared theorem storage the block's theorem
        ///                   store's received chains are searched after the
        ///                   block's own (D-663).
        /// @param expression The ground missing expression, or a goal shot's
        ///                   expression with one `marker` at its operator's
        ///                   output.
        /// @param validity   The scope it is missing at, an existing scope name.
        /// @param strArena   String-tier scratch arena; the spans handed to
        ///                   @p sink live until it returns.
        /// @param genArena   Gen-tier scratch arena holding the candidate
        ///                   snapshot, popped before the return.
        /// @return Nothing.
        /// @invariant Reads the rule chains only; 0% heap.
        /// @see serveGoalNearMiss, HashRuleInstaller::installGoalDemandVariant.
template <typename Sink>
void forEachGoalDemandVariant(Memory& mb, StrSpan expression,
            StrSpan validity, ScratchArena& strArena, ScratchArena& genArena, Sink&& sink) const {
            const NameId scope = mb.nameMap.lookup(validity);
            assert(scope != 0 && "forEachGoalDemandVariant: a scope the block does not know");
            const bool negated = expression.len > 0 && expression.ptr[0] == '!';
            StrSpan exprArgs[ExecutionParameters::MAX_ARITY];
            const int32_t exprArgN = getArgsSpans(expression, exprArgs, ExecutionParameters::MAX_ARITY);
            // A goal shot's expression holds one `marker`, at its operator's
            // output slot; a near miss's expression is ground.
            int32_t markedSlot = -1;
            for (int32_t i = 0; i < exprArgN; ++i) {
                if (!equalSpans(exprArgs[i], StrSpan("marker", 6))) continue;
                assert(markedSlot < 0 && "forEachGoalDemandVariant: a goal shot marks one argument");
                markedSlot = i;
            }
            if (markedSlot >= 0) {
                assert(!negated && "forEachGoalDemandVariant: a goal shot is positive");
                const StaticCoreConfig* shotCfg =
                    this->definitions.staticImage().coreConfig(extractExpressionSpan(expression));
                assert(shotCfg != nullptr && shotCfg->outputIndices.size() == 1
                    && shotCfg->outputIndices[0] == markedSlot
                    && "forEachGoalDemandVariant: a goal shot marks its operator's output");
                (void)shotCfg;
            } else {
                assert(!containsSpan(expression, StrSpan("marker", 6))
                    && "forEachGoalDemandVariant: a missing expression is ground");
            }
            const auto isAnchor = [](StrSpan e) -> bool {
                return e.len >= 7 && equalSpans(StrSpan(e.ptr, 7), StrSpan("(Anchor", 7));
            };

            forEachVisibleHeadChain(mb, extractExpressionSpan(expression), scope, strArena, genArena,
                [&](const StrSpan* elems, int32_t count) {
                    const StrSpan head = elems[count - 1];
                    const int32_t premiseN = count - 1;
                    if ((head.ptr[0] == '!') != negated) return;
                    StrSpan headArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t headArgN = getArgsSpans(head, headArgs, ExecutionParameters::MAX_ARITY);
                    assert(headArgN == exprArgN
                        && "forEachGoalDemandVariant: a head of the expression's operator with another arity");

                    // Bind the head to the expression. A goal shot's marked
                    // slot leaves the head's variable open: the value the
                    // shot asks for (a fixed argument there, or the variable
                    // bound elsewhere in the head, rejects the chain).
                    StrReplacement bind[ExecutionParameters::MAX_ARITY];
                    int32_t bindN = 0;
                    StrSpan openVar;
                    if (!bindRuleHeadToTarget(headArgs, headArgN, exprArgs, exprArgN, markedSlot,
                            /*targetUPrefixed=*/false, strArena, bind, bindN, openVar))
                        return;
                    StrSpan bound[64];
                    for (int32_t k = 0; k < premiseN; ++k)
                        bound[k] = StrSpan(replaceKeysScratch(strArena, elems[k], bind, bindN));
                    // The rule variables the head binding fixed to the
                    // expression's names, the anchor premise's arguments
                    // aside: an anchor constant (N, +, i0, ...) is no value of
                    // the shot, whether the rule spells it as a variable (a
                    // theorem-store rule) or as a `u_` name (a block's chain).
                    StrSpan headBound[ExecutionParameters::MAX_ARITY];
                    int32_t headBoundN = 0;
                    for (int32_t b = 0; b < bindN; ++b) {
                        bool anchorArgument = false;
                        for (int32_t k = 0; k < premiseN && !anchorArgument; ++k)
                            anchorArgument = isAnchor(elems[k]) && gl::exprHasExactArg(elems[k], bind[b].key);
                        if (!anchorArgument) headBound[headBoundN++] = bind[b].key;
                    }

                    for (int32_t o = 0; o < premiseN; ++o) {
                        const StrSpan premise = bound[o];
                        if (isAnchor(premise) || premise.ptr[0] != '(') continue;
                        const StrSpan opName = extractExpressionSpan(premise);
                        if (!this->definitions.staticImage().isOperator(opName)) continue;
                        const StaticCoreConfig* cfg = this->definitions.staticImage().coreConfig(opName);
                        assert(cfg != nullptr && cfg->outputIndices.size() == 1
                            && "forEachGoalDemandVariant: an operator without its one output slot");
                        StrSpan opArgs[ExecutionParameters::MAX_ARITY];
                        const int32_t opArgN = getArgsSpans(premise, opArgs, ExecutionParameters::MAX_ARITY);
                        const int32_t outSlot = cfg->outputIndices[0];
                        assert(outSlot >= 0 && outSlot < opArgN
                            && "forEachGoalDemandVariant: an output slot outside the operator's arity");
                        // The head leaves the output open: a rule variable, once in
                        // the operator premise.
                        const StrSpan out = opArgs[outSlot];
                        if (startsWithSpan(out, "u_", 2)) continue;
                        // A goal shot demands only the premise that carries
                        // the head's open value.
                        if (markedSlot >= 0 && !equalSpans(out, openVar)) continue;
                        int32_t outCount = 0;
                        for (int32_t a = 0; a < opArgN; ++a)
                            if (equalSpans(opArgs[a], out)) ++outCount;
                        if (outCount != 1) continue;

                        // The present premises: every other premise without the
                        // output, the anchor included.
                        StrSpan key[64];
                        int32_t keyN = 0;
                        int32_t positive = 0;
                        for (int32_t k = 0; k < premiseN; ++k) {
                            if (k == o || gl::exprHasExactArg(bound[k], out)) continue;
                            key[keyN++] = bound[k];
                            if (!isAnchor(bound[k]) && bound[k].ptr[0] == '(') ++positive;
                        }
                        // A rule with no present premise gives no variant: every
                        // premise beside the operator premise names the output,
                        // or there is none (a block's own rule of an opened
                        // definition has no anchor premise). A marked-head
                        // implication needs a present premise.
                        if (keyN == 0) continue;
                        // A goal shot's search takes a rule below the floor
                        // when its demand can name one value only: the rule
                        // computes the value (D-894), an inductive step lemma
                        // computes it from the predecessor value
                        // (D-1162), or the
                        // value is a function value that is read off and every
                        // present premise names a variable the head fixed to
                        // the shot's names (D-1051).
                        if (positive < ExecutionParameters::kGoalDemandMinPresentPremises
                            && !(markedSlot >= 0
                                && (premisesComputeVariable(bound, premiseN, openVar)
                                    || stepRulePremisesComputeVariable(mb, scope, extractExpressionSpan(expression),
                                        markedSlot, exprArgs, exprArgN, /*targetUPrefixed=*/false,
                                        bound, premiseN, openVar, strArena)
                                    || admissionPolicy.presentPremisesNameShotValues(elems, premiseN, o,
                                        headBound, headBoundN)))) continue;
                        bool fixed = true;
                        for (int32_t a = 0; a < opArgN && fixed; ++a) {
                            if (a == outSlot || startsWithSpan(opArgs[a], "u_", 2)) continue;
                            bool named = false;
                            for (int32_t k = 0; k < keyN && !named; ++k) named = gl::exprHasExactArg(key[k], opArgs[a]);
                            fixed = named;
                        }
                        if (!fixed) continue;

                        ScratchScope variantFrame(strArena);
                        const ScratchString markedHead = markArgScratch(strArena, premise, out);
                        const ScratchString identity = gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
                            strArena, key, keyN, StrSpan(markedHead));
                        key[keyN++] = premise;
                        sink(static_cast<const StrSpan*>(key), keyN, out, StrSpan(identity));
                    }
                });
        }

/// @brief Visit every rule chain whose head has a predicate and whose owner
///        is visible at a scope, supplying the deterministic owner rule text:
///        the block's own chains, then the chains of its theorem store it has
///        received (D-663).
///
/// @details
/// Candidates come from `OriginalsHeadIndex::chainsWithHead` (ascending
/// chain id, snapshotted at entry: the sink may mint into the block's
/// interners). A store chain counts only when the block's cumulative store
/// side allows its owners; a chain applies where one of its owners' scopes
/// is @p scope or a strict ancestor of it and phase 3 does not ignore it.
/// Among visible owners of a chain, the decoded-lex smallest owner implication
/// text is chosen (`I-84`) and copied onto @p strArena alongside every chain
/// element before @p sink sees them (`I-3`, `I-370`).
///
/// @tparam Sink Callable `void(const StrSpan* elements, int32_t count, StrSpan ownerImplText)`:
///              the premises in order, the head last, and the deterministic visible owner rule text.
/// @param mb       The owning LB; its head index is built (asserted).
/// @param headName The head predicate's name, without sign.
/// @param scope    The scope the rules must be visible at.
/// @param strArena String-tier scratch arena; the spans handed to @p sink
///                 live until it returns.
/// @param genArena Gen-tier scratch arena holding the candidate snapshot,
///                 popped before the return.
/// @param firstOwnChain   The smallest chain id of the block's own chains to
///                 visit (`>= 1`); a search that has seen the chains below it
///                 visits only the newer ones (`GoalBacktrack::searchWanted`).
/// @param firstStoreChain The smallest store chain id to visit (`>= 1`).
/// @return Nothing.
/// @invariant Reads the rule chains only; 0% heap.
/// @see forEachVisibleHeadChain, wakeGoalDemandedParkedOrs.
template <typename Sink>
void forEachVisibleHeadChainWithOwner(Memory& mb, StrSpan headName, NameId scope,
            ScratchArena& strArena, ScratchArena& genArena, Sink&& sink,
            int32_t firstOwnChain = 1, int32_t firstStoreChain = 1) const {
            assert(firstOwnChain >= 1 && firstStoreChain >= 1
                && "forEachVisibleHeadChainWithOwner: chain floors start at the first chain");
            const OriginalsHeadIndex& headIndex = mb.overallHashMemory.originalsHeadIndex;
            assert(headIndex.built() && "forEachVisibleHeadChainWithOwner: probe on an unbuilt head index");
            // The candidates, snapshotted: the sink may mint into the block's
            // interners.
            const ArenaOffset genMark = genArena.cursor();
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int32_t> chains(&genArena, &dirty);
            headIndex.chainsWithHead(headName, [&](int32_t id) { if (id >= firstOwnChain) chains.push_back(id); });

            const auto visit = [&](const Memory& src, int32_t chainId, bool fromStore) {
                if (fromStore && !mb.theoremStore->cumulativeSide(mb).allowsOwners(
                        src.overallHashMemory.originals, chainId)) return;
                // A rule applies only where one of its owners is visible; pick the
                // decoded-lex smallest visible owner for I-84 determinism.
                bool visible = false;
                int32_t bestOwnerImplId = 0;
                const int32_t ownerN = src.overallHashMemory.originals.runLen(chainId);
                for (int32_t o = 0; o < ownerN; ++o) {
                    const RuleOwner owner = readRuleOwnerAt(src.overallHashMemory.originals, chainId, o);
                    const NameId ownerScope = static_cast<NameId>(static_cast<uint64_t>(owner) & 0xffffffffu);
                    // A store rule's scope is the store's main, the block's main.
                    assert((!fromStore || ownerScope == NameMap::MAIN_ID)
                        && "forEachVisibleHeadChainWithOwner: a store chain owned below main");
                    if (mb.phase3IgnoresScope(ownerScope)
                        || !(ownerScope == scope || mb.nameMap.isStrictAncestor(ownerScope, scope)))
                        continue;
                    const int32_t implId = static_cast<int32_t>(static_cast<uint64_t>(owner) >> 32);
                    if (fromStore && !mb.theoremStore->cumulativeSide(mb).allowsCopy(StoreRuleId{implId}))
                        continue;
                    if (!visible || compareSpans(src.ruleInterner.decodeView(implId),
                                                 src.ruleInterner.decodeView(bestOwnerImplId)) < 0) {
                        visible = true;
                        bestOwnerImplId = implId;
                    }
                }
                if (!visible) return;

                // The chain's texts and chosen owner are copied before any mint (I-3).
                ScratchScope chainFrame(strArena);
                StrSpan elems[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
                int32_t count = 0;
                {
                    const StrSpan kb = src.overallHashMemory.originals.inner().keyAt(chainId);
                    const IdVecKeyView kv = viewIdVecKey(kb);
                    count = kv.count();
                    assert(count >= 1 && count <= ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS
                        && "forEachVisibleHeadChainWithOwner: a headed chain of at most MAX_RULE_CHAIN_ELEMENTS elements");
                    for (int32_t i = 0; i < count; ++i) {
                        const StrSpan dv = src.ruleInterner.decodeView(kv.idAt(i));
                        elems[i] = StrSpan(ScratchString::copyFrom(strArena, dv.ptr, dv.len));
                    }
                }
                const StrSpan ov = src.ruleInterner.decodeView(bestOwnerImplId);
                const ScratchString ownerImplCopy = ScratchString::copyFrom(strArena, ov.ptr, ov.len);
                sink(static_cast<const StrSpan*>(elems), count, StrSpan(ownerImplCopy));
            };
            for (int32_t c = 0; c < chains.size(); ++c) visit(mb, chains[c], false);
            // The store's headed chains the block has received, after its own.
            if (theoremStoreMode() == 1 && mb.theoremStore != nullptr) {
                const Memory* storeBlock = mb.theoremStore->storeBlock(*mb.theoremStoreStream);
                const int32_t storeEnd =
                    mb.theoremStore->chainEndOfSegment(*mb.theoremStoreStream, mb.theoremStoreCursor);
                if (storeBlock != nullptr && storeEnd > 0) {
                    const OriginalsHeadIndex& storeIndex = storeBlock->overallHashMemory.originalsHeadIndex;
                    assert(storeIndex.built()
                        && "forEachVisibleHeadChainWithOwner: the store's head index is built at its seam");
                    DirtyState storeDirty = DirtyState::Clean;
                    PagedVector<int32_t> storeChains(&genArena, &storeDirty);
                    storeIndex.chainsWithHead(headName,
                        [&](int32_t id) { if (id >= firstStoreChain && id <= storeEnd) storeChains.push_back(id); });
                    for (int32_t c = 0; c < storeChains.size(); ++c) visit(*storeBlock, storeChains[c], true);
                    storeChains.clear();
                }
            }
            chains.clear();
            genArena.popTo(genMark);
        }

/// @brief Visit every rule chain whose head has a predicate and whose owner
///        is visible at a scope: the block's own chains, then the chains of
///        its theorem store it has received (D-663).
///
/// @details
/// Delegates directly to @ref forEachVisibleHeadChainWithOwner and drops the
/// owner text parameter for callers that inspect chain elements alone.
///
/// @tparam Sink Callable `void(const StrSpan* elements, int32_t count)`:
///              the premises in order, the head last.
/// @param mb       The owning LB; its head index is built (asserted).
/// @param headName The head predicate's name, without sign.
/// @param scope    The scope the rules must be visible at.
/// @param strArena String-tier scratch arena; the spans handed to @p sink
///                 live until it returns.
/// @param genArena Gen-tier scratch arena holding the candidate snapshot,
///                 popped before the return.
/// @param firstOwnChain   The smallest chain id of the block's own chains to
///                 visit (`>= 1`); a search that has seen the chains below it
///                 visits only the newer ones (`GoalBacktrack::searchWanted`).
/// @param firstStoreChain The smallest store chain id to visit (`>= 1`).
/// @return Nothing.
/// @invariant Reads the rule chains only; 0% heap.
/// @see forEachVisibleHeadChainWithOwner, forEachGoalDemandVariant, AdmissionMemory::fileMarkedPremiseGroups.
template <typename Sink>
void forEachVisibleHeadChain(Memory& mb, StrSpan headName, NameId scope,
            ScratchArena& strArena, ScratchArena& genArena, Sink&& sink,
            int32_t firstOwnChain = 1, int32_t firstStoreChain = 1) const {
            forEachVisibleHeadChainWithOwner(mb, headName, scope, strArena, genArena,
                [&](const StrSpan* elems, int32_t count, StrSpan) {
                    sink(elems, count);
                }, firstOwnChain, firstStoreChain);
        }

/// @brief File the case demand of, and wake or build the OR cohorts under, a
///        disjunct that is the sole open premise of a rule concluding an
///        active goal or prepared subgoal.
///
/// @details
/// Scans active parked OR keys in `mb.overallHashMemory.rejectedMapOrdis2`
/// against open `intToBeProved` goals and prepared `integrationPrepared` subgoals
/// visible below the parked key's scope (`D-976`). Also scans held gated OR rules
/// (`GatedOrCopyRegistry`, collected through
/// `RejectedSourceReplay::collectSortedHeldGatedRules`) whose `CaseDemand` trigger
/// shapes match a premise of a rule concluding an active open goal, even when
/// `rejectedMapOrdis2` holds no entry for that disjunct
/// (`D-1268`). Unparked free
/// disjunctions from `DemandBuiltRuleRegistry` are never scanned or built here.
/// A parked key that holds only free disjunctions
/// (`DemandBuiltRuleRegistry::isFreeDisjunction`, `D-727`) is matched only against
/// an open goal at the key's own scope; for such a parked key, the filed demand
/// satisfies `CaseProcessor::goalRuleDemandedAt`, so `revisitRejectedOrdis2` wakes
/// the parked free disjunction (`D-1224`).
/// When a visible rule chain concludes a goal `G` and matches one missing parked
/// disjunct or eligible held gated-OR trigger disjunct `D` at premise slot `j`,
/// while its anchor premises match known `main` anchor statements and every
/// remaining premise is already known at `G`'s scope (up to complete equivalence
/// classes via `equivalenceQueries.elementKnownAtOrAbove`), parked entries file
/// `D` as an `admissionMapOrdis2` demand, mark `mutatedThisBurst`, and call
/// `rejectedSourceReplay.revisitRejectedOrdis2`. Unparked held gated-OR trigger
/// entries call `rejectedSourceReplay.buildGatedOrCaseInstancesForHeld` directly
/// and file `admissionMapOrdis2` plus mark `mutatedThisBurst` only when a gated
/// OR instance is actually emitted into internal mail.
/// Phase E executes all unparked held gated-OR builds (`w.pk == 0`) with one lazy
/// `GatedOrKnownIndex` before any parked `revisitRejectedOrdis2` wake (`w.pk != 0`)
/// so `mb.intKnownStatements` stays unmodified across the entire gated-OR sweep.
///
/// @param mb Owning logical block at the Phase-3 local-quiescence seam (`performElemPhase3`, after `phase3IgnoredOrRoots` is cleared).
/// @return Nothing.
/// @invariant Deterministic across candidate/owner order (`I-84`); zero heap; no-op when
///            `ban_disintegration` or `compressor_mode` is set, the block is inactive or
///            discharged, `intToBeProved` is empty, or no eligible parked key / held gated-OR
///            `CaseDemand` trigger exists. Closed, ignored, frozen, and restricted
///            (`ScopeSyntax::atOrBelowRestrictedScope`) scopes are excluded.
/// @see Prover::performElemPhase3, forEachVisibleHeadChainWithOwner, phase3ExtendBareBindingAtScope,
///      RejectedSourceReplay::collectSortedHeldGatedRules, RejectedSourceReplay::buildGatedOrCaseInstancesForHeld.
void wakeGoalDemandedParkedOrs(Memory& mb);

/// @brief Prepare integration for atomic-bodied existences demanded by a
///        stalling rule whose witnessing atomic facts are already known.
///
/// @details
/// Runs in Phase 3 right before `wakeGoalDemandedParkedOrs` strictly when a block
/// would otherwise sleep cleanly. Scans visible headed rules (both the block's
/// `overallHashMemory.originals` and allowed `theoremStore` chains up to
/// `theoremStoreCursor`) for premises qualifying under
/// `AdmissionPolicy::witnessedExistenceSlotQualifies`. The pass reads facts,
/// not spellings: it matches over the fact rows, the block's positive known
/// flat atoms with every argument in its canonical spelling
/// (`phase3CanonicalArgument`) at the row's own scope, or at the parent of an
/// `_if_` scope for that scope's rows, one row per scope and canonical text,
/// so a fact spelled with several names of its values is read once. For each
/// qualifying rule slot, matches all non-existence premises against the fact
/// rows (joining scopes via `ScopeSyntax::joinFactScopes` and matching
/// arguments modulo the classes of the joined scope), then matches every
/// conjunct of the existence's `elements` against the fact rows to bind the
/// single shared existential witness and open argument slot. Each candidate
/// is spelled canonically at its scope; surviving unknown candidates whose
/// canonical spelling passes the secondary/iteration limits
/// (`maxIterationNumberVariable`, `maxNumberSecondaryVariables`) and not
/// already integration-prepared are
/// sorted deterministically (`I-84`), copied to `strArena` (`I-3`), and
/// submitted to `prepareIntegration`, setting `mb.mutatedThisBurst` when
/// preparation mutates the block (D-1059).
///
/// @param mb The active block reaching quiescence (single-logical-block Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; mints only inside Phase D `prepareIntegration` after
///            all rule and fact spans are copied (`I-3`); sorted by `(scope,
///            expression)` (`I-84`).
/// @see AdmissionPolicy::witnessedExistenceSlotQualifies,
///      AdmissionPolicy::isAtomicBodiedExistenceCore, Prover::performElemPhase3.
void prepareWitnessedAtomicExistences(Memory& mb);

/// @brief File goal-corridor algebra demands for open two-input operation slots,
///        functional chains between them, and associative/distributive factoring.
///
/// @details
/// Runs in `Prover::performElemPhase3` strictly at local quiescence after
/// `prepareWitnessedAtomicExistences` and `wakeGoalDemandedParkedOrs`.
/// Scans active goal-owned rules in `mb.overallHashMemory.originals` (recorded in
/// `mb.lbMemory.integrationRuleGoals`, resolved directly or through
/// `JoinRuleStore::copyRuleOwners`) for qualifying two-input operation slots
/// (`AdmissionPolicy::goalOpenOperandOpSlotQualifies`) and ordered functional
/// chains linking one qualifying slot's open output to another's via
/// `AdmissionPolicy::goalFunctionalLinkSlotQualifies`. Executes three clean
/// goal-corridor sub-passes over visible positive flat 4-ary facts (`opRows`):
/// 1. **Decomposed-operand admission (`recursionStatus = true`):** for a
///    slot with goal-fixed operand `c`, proper `op2`-decomposition
///    `d op2 b = c` (`d != c`, `b != c`), and non-degenerate `op`-fact using
///    `comp in {d, b}` alongside non-algebra, non-test `y`, demands
///    `(c, y, marker, op)` with recursion status so derived products remain
///    pure for downstream marker rules.
/// 2. **Goal-rule functional chaining (`recursionStatus = true`):** when a
///    functional chain's seed slot binds a pure value `P` (not `Test`, and if
///    `Algebra`, in `productsOfRecursionIds`), handles both forward links
///    (`P linkOp fixed = Q`, demanding missing `Q` from `P` and `fixed`) and
///    reverse links (`Q linkOp fixed = P`, collecting visible `Q` witnesses
///    without speculative inverse minting).
/// 3. **Goal-output associative and distributive factoring (`recursionStatus = true`):**
///    when `Q` is bound and the target slot `(c, ?, Q, op)` is still
///    unfactored by `c`, demands missing inner associative products `q op y`
///    and distributive inner sums `k op2 x` over proper `op2`-decompositions
///    (`op2 != op`) of `Q`.
/// Joined scopes that cross downward into a guarded positive-product
/// contradiction scope strictly below the rule's owner scope are skipped
/// (preserving `mb.stepHeadContradictionScope` per `D-1023`,
/// `D-1259`).
/// Candidates clear the minted-witness generation cap (`maxIteration + 1 <=
/// maxIterationNumberVariable`) and secondary-variable cap, are sorted
/// deterministically by `(scope, core, d0, d1, op)` (`I-84`), deduplicated and
/// filtered via `isKnownOpAt` strictly before any `fileTwoInputOpDemand`
/// minting (`I-3`), copied onto `strArena`, and filed with `recursionStatus = true`,
/// raising `mb.mutatedThisBurst` only when state mutates (`0%` heap).
///
/// @param mb The active block reaching quiescence (single-logical-block Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; mints only inside Phase D `fileTwoInputOpDemand`;
///            sorted deterministically by `(scope, core, d0, d1, op)` (`I-84`).
/// @see AdmissionPolicy::goalOpenOperandOpSlotQualifies,
///      AdmissionPolicy::goalFunctionalLinkSlotQualifies,
///      AdmissionMemory::fileTwoInputOpDemand, Prover::performElemPhase3.
void demandGoalDecomposedOperands(Memory& mb);

/// @brief File goal-reverse algebra demands for two-open-variable bridge
///        operators of active open goals at local quiescence.
///
/// @details
/// Runs in `Prover::performElemPhase3` strictly at local quiescence after
/// `demandGoalDecomposedOperands`. Scans active open positive ground compound
/// goals in `mb.intToBeProved`, matches visible theorem/rule chains whose head
/// concludes the goal (plus anchor premises), and locates qualifying bridge
/// operator premises (`AdmissionPolicy::goalBridgeOperatorSlotQualifies`) with
/// one goal/anchor-fixed value slot and two disjoint single-variable premise
/// groups (`varA`, `varB`). Forward output-slot demands (`demandSlot == outIdx`)
/// are permitted only for block-local anchor-free rules (such as an induction
/// hypothesis) or rules matching the single-predicate closure-law bridge shape
/// (`AdmissionPolicy::goalBridgeIsClosureLaw`,
/// `D-1259`). Input-slot demands
/// (`in0` or `in1`) run only when `mb.overallHashMemory.rejectedMap` is
/// non-empty and unconditionally require a matching parked existence at the
/// joined scope or a strict ancestor (direct or `in0`/`in1`-commuted under a
/// declared commutative operation). Joined scopes that cross downward into a
/// guarded positive-product contradiction scope strictly below the goal scope
/// are skipped (preserving `mb.stepHeadContradictionScope` per `D-1023`).
/// For each eligible direction where the opposite group's premise chain binds
/// a non-`Test` canonical witness `val` and the fixed triple is not yet known
/// in `mb`, checks generation and secondary-variable caps (`maxIteration + 1 <=
/// maxIterationNumberVariable`, `secCnt + 1 <= maxNumberSecondaryVariables`),
/// and files sorted, deduplicated algebra demands via
/// `AdmissionMemory::fileTwoInputOpSlotDemand` (`recursionStatus = false`),
/// raising `mb.mutatedThisBurst` only when state mutates (`0%` heap).
///
/// @param mb The active block reaching quiescence (single-logical-block Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; copies all spans before interning (`I-3`); sorted
///            deterministically by `(scope, core, markedSlot, args[0..3])` (`I-84`).
/// @see AdmissionPolicy::goalBridgeOperatorSlotQualifies,
///      AdmissionPolicy::goalBridgeIsClosureLaw,
///      AdmissionMemory::fileTwoInputOpSlotDemand, Prover::performElemPhase3.
void demandGoalBridgeOperands(Memory& mb);

/// @brief Open positive-product scoped complement reductios for recorded
///        implication-defined ground goal near-misses at Phase-3 quiescence.
///
/// @details
/// Iterates `mb.lbMemory.goalNearMisses` deterministically by `(scope, expr)`,
/// skipping closed, ignored, hypothetical, restricted, nested-contradiction, or
/// already-known entries, and opens `contradiction_(expr)` via
/// `ImplicationSubproofs::preparePositiveCompoundContradiction`, setting
/// `mb.mutatedThisBurst = true` when a new reductio scope is prepared.
///
/// When exact-scope opening prepares nothing new and `mb.orLiveBranches` is
/// non-empty (exact-scope reductio stalled without settling the near-miss),
/// falls back deterministically to active leaf live `_ordis_` disintegration
/// branches strictly below `c.scopeId` whose `StatementKnowledge::innermostGoalScope`
/// matches `c.scopeId`, where `expr` is still unknown (`0%` heap).
///
/// @param mb The active block reaching quiescence (single-logical-block Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; copies spans before interning (`I-3`); sorted
///            deterministically by `(scope, expr)` (`I-84`).
/// @see serveGoalNearMiss, ImplicationSubproofs::preparePositiveCompoundContradiction,
///      StatementKnowledge::innermostGoalScope, Prover::performElemPhase3.
void prepareGoalNearMissImplicationReductios(Memory& mb);

/// @brief File rule-driven goal-target algebra demands for unsatisfied
///        fixed-endpoint existence targets at local quiescence.
///
/// @details
/// Runs in `Prover::performElemPhase3` strictly at local quiescence after
/// `demandGoalBridgeOperands`. Collects unsatisfied fixed-endpoint
/// existence targets (`AdmissionPolicy::extractExistenceGoalOperatorTarget`)
/// from active open positive flat goals in `mb.intToBeProved` and, when
/// `mb.primedForContradiction`, from the block's `__contradiction__!<goal>` key
/// at `main`. Snapshots visible positive flat known facts as canonicalized
/// fact rows (`D-1059`) alongside `main` positive anchors (`I-3`), indexes
/// them with `Phase3CanonTable` and `phase3MatchAtomsMRV`, scans visible
/// headed rules whose head is a configured arity-4 two-input atomic operator
/// and whose missing premise qualifies under
/// `AdmissionPolicy::goalTargetAlgebraSlotQualifies` and matches a live target,
/// backtracks across anchor premises, head matches (skipping degenerate
/// identity rows), and remaining premises to bind both inputs of the missing
/// slot modulo canonical equivalence classes, excludes `Test` witnesses, enforces
/// `maxIterationNumberVariable` and `maxNumberSecondaryVariables` budgets for
/// the minted witness, sorts deterministically (`I-84`), deduplicates and filters
/// via `isKnownOpAt`, and files demands through `AdmissionMemory::fileTwoInputOpDemand`
/// with `recursionStatus = false`, setting `mb.mutatedThisBurst = true` only on
/// state mutation (`0%` heap). When the missing slot's open input variable
/// appears exclusively at one input slot of a single two-input atomic operator
/// remaining premise, also backtracks the remaining premises around that slot
/// (`D-1156`): when all other arguments of
/// that premise bind to known values, no known row already witnesses that input
/// slot, budgets and non-`Test` checks pass, and a matching template (modulo
/// declared commutativity) is parked in `mb.overallHashMemory.rejectedMap` at the
/// joined scope or a strict ancestor, files the parked input-slot demand via
/// `AdmissionMemory::fileTwoInputOpSlotDemand` to wake the witness.
///
/// @param mb The active block reaching quiescence (single-logical-block Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; copies all spans onto scratch before interning (`I-3`);
///            sorted deterministically (`I-84`).
/// @see AdmissionPolicy::extractExistenceGoalOperatorTarget,
///      AdmissionPolicy::goalTargetAlgebraSlotQualifies,
///      AdmissionMemory::fileTwoInputOpDemand,
///      AdmissionMemory::fileTwoInputOpSlotDemand,
///      Prover::performElemPhase3.
void demandGoalTargetAlgebraOperands(Memory& mb);

/// @brief Compact descriptor of one Route-4-eligible single-marker parked integration key.
struct ParkedIntegrationShape {
    NameId scopeId;
    int32_t arity;
    int32_t markerSlot;
    bool isCompound;
    bool isUniqDef;
    int32_t predOff;
    int32_t predLen;
};

/// @brief Return whether @p atom is a positive flat compound goal core.
///
/// @details
/// Thin façade over `AdmissionPolicy::isPositiveCompoundCore` for collaborators
/// (such as `GoalBacktrack`) that hold `IntegrationProcessor&` without holding
/// `AdmissionPolicy&`.
///
/// @param atom Candidate flat atom text.
/// @return True iff @p atom satisfies `AdmissionPolicy::isPositiveCompoundCore`.
/// @invariant Pure read; allocates nothing.
/// @see AdmissionPolicy::isPositiveCompoundCore, GoalBacktrack::searchParkedCatchers.
bool isPositiveCompoundGoalCore(StrSpan atom) const;

/// @brief Return whether @p expression holds at or above @p scopeId modulo equivalence classes.
///
/// @details
/// Thin façade over `EquivalenceQueries::elementKnownAtOrAbove` for collaborators
/// (such as `GoalBacktrack`) that hold `IntegrationProcessor&` without holding
/// `EquivalenceQueries&`.
///
/// @param expression Ground signed or positive statement text to check.
/// @param scopeId    Target validity scope identifier.
/// @param mb         Owning logical block.
/// @return True if and only if @p expression is known at @p scopeId or an ancestor.
/// @invariant Pure read modulo lazy scope-class initialization; allocates nothing.
/// @see EquivalenceQueries::elementKnownAtOrAbove, GoalBacktrack::searchParkedCatchers.
bool elementKnownAtOrAbove(StrSpan expression, NameId scopeId, Memory& mb) const;

/// @brief Collect active Route-4-eligible single-marker parked integration shapes.
///
/// @details
/// Scans `mb.overallHashMemory.rejectedMapIntegration` in active non-closed,
/// non-hypothetical scopes for positive flat single-`marker` keys (excluding
/// `u_`, `marker1`, `marker2`, and `pi_`) holding either at least one ordinary
/// record (`(flags() & (kRejectedFlagDoubleMarkerOnly | kRejectedFlagStepValueOnly)) == 0`)
/// or a positive compound whose `marker` sits at a `uniquely_definable` slot.
/// Appends predicate bytes into @p textBuf and descriptors into @p shapesOut.
///
/// @param mb        Owning logical block.
/// @param textBuf   Scratch-backed character buffer storing predicate slices.
/// @param shapesOut Output vector populated with visible parked-shape descriptors.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts non-zero map keys.
/// @see GoalBacktrack::seedAndSearch, GoalBacktrack::searchParkedCatchers.
void collectOrdinaryParkedIntegrationShapes(const Memory& mb,
    PagedVector<char>& textBuf, PagedVector<ParkedIntegrationShape>& shapesOut) const;

/// @brief Serve one single-marker parked integration witness demand if eligible and parked.
///
/// @details
/// Checks generation and secondary-variable witness budgets, rejects
/// `WitnessNameKind::Test` non-marker arguments, checks `knownValueAtOutput`
/// and `admissionSetIntegration` (setting @p settledOut when the output is
/// already named or the demand is already admitted), and otherwise calls
/// `phase3TryFileIntegrationDemand` with `requireMailGrowth = true`.
///
/// @param mb         Owning logical block (single-threaded seam).
/// @param markedKey  Canonical single-`marker` atom text.
/// @param scope      Target validity scope id (non-zero, asserted).
/// @param scopeText  Decoded text of @p scope.
/// @param markerSlot Zero-based slot index of `"marker"` inside @p markedKey.
/// @param settledOut Receives `true` when `knownValueAtOutput` already settles
///                   the output or @p markedKey is already present in
///                   `admissionSetIntegration`.
/// @return True iff internal mail grew from replaying a parked witness.
/// @invariant Zero heap allocation; asserts `scope != 0`.
/// @see GoalBacktrack::drainCatcherFirings, GoalBacktrack::reviewAtPhase3End.
bool tryServeParkedIntegrationWitness(Memory& mb, StrSpan markedKey, NameId scope,
    StrSpan scopeText, int32_t markerSlot, bool& settledOut);

/// @brief Serve stalled integration-route demands from held equality-introduction
///        rules and their visible one-premise consumers at Phase-3 quiescence.
///
/// @details
/// Runs in `Prover::performElemPhase3` strictly at local quiescence after
/// `demandGoalTargetAlgebraOperands` (and before
/// `prepareGoalRuleImplicationReductios` and `GoalBacktrack::seedAndSearch`) in
/// hash-engine blocks only (`D-996`). Scans held `EqualityIntroduction`
/// rules in `mb.equalityIntroductionLevels` whose bound variables each equate
/// to one fixed constant, discovers the rule's direct ground OR head and any
/// concrete target fact derived by visible one-premise consumers in
/// `mb.overallHashMemory.originals`, and matches them against active integration
/// demands in `mb.overallHashMemory.admissionMapIntegration` (matching open
/// `marker` / `marker1` / `marker2` slots and equivalence-class equalities).
///
/// When a demand's exact scope does not yet satisfy the equality constraints,
/// checks an active integration trial scope (`ScopeSyntax::atOrBelowIntegrationTrial`)
/// strictly below the demand scope (excluding usefulness `is_useful` scopes and
/// positive-product contradiction scopes) sharing its `innermostGoalScope`, and
/// otherwise falls back deterministically (`I-84`) to active leaf live `_ordis_`
/// disintegration branches strictly below the demand scope sharing its
/// `StatementKnowledge::innermostGoalScope`. For each matched scope where the
/// target fact is not yet known, reuses existing valid equality class-mates
/// within `maxIterationNumberVariable` (distinct from other chosen/fixed head
/// arguments per `I-407` and checking non-diagonal premise equalities known
/// at/above the scope) or deposits only the missing variable copies
/// `(=[c,c_copy])` (enforcing `I-327` against non-`(1)` anchor constants)
/// after staging the exact equality-introduction instance through
/// `RejectedSourceReplay::stageEqualityIntroductionAtScope` (`0%` heap).
///
/// @param mb The active block reaching quiescence (single-logical-block Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; hash engine only; copies spans before interning (`I-3`);
///            sorted deterministically (`I-84`).
/// @see RejectedSourceReplay::stageEqualityIntroductionAtScope,
///      DisintegrationProcessor::depositVariableCopyEquality,
///      Prover::performElemPhase3.
void demandGoalEqualityIntroductions(Memory& mb);

/// @brief Open positive-product contradiction reductios at Phase-3 quiescence when
///        a visible goal-concluding rule (or a two-hop chain when one hop opens nothing)
///        lacks one ground named positive implication premise.
///
/// @details
/// Runs in `Prover::performElemPhase3` strictly at local quiescence after
/// `demandGoalEqualityIntroductions` in hash-engine blocks only
/// (`D-997`, extended by
/// `D-997-two-hop`, tightened by
/// `D-1183`,
/// `D-1184`, and
/// `D-1260`). Scans active open positive flat
/// compound goals from `mb.intToBeProved` outside contradiction scopes, prefilters
/// candidate Depth-1 and bridged Depth-2 rules into `wantedPreds` (`D-1258`), and matches
/// visible goal-concluding rules from the block's `originals` or `theoremStore`.
///
/// At depth 1, when all non-missing premises of such a rule (including up to one
/// `main`-scope anchor) are satisfied at or above the goal scope (up to canonical
/// equivalence classes) and every argument of the sole missing slot resolves to a
/// ground term whose named (`!isNumberedCompilationName`) positive `implication`-category
/// atom is already bound by the goal head and anchor and is settled neither
/// positively nor negatively at or above the goal scope,
/// deterministically opens `contradiction_(expr)` via
/// `ImplicationSubproofs::preparePositiveCompoundContradiction`. Simultaneously collects
/// single missing ground non-named-implication positive compound subgoals that are
/// either head-and-anchor bound or bridged to another non-anchor head variable through
/// singleton-free side premises (`phase3Depth1SubgoalSlotBridged`) and are
/// settled neither positively nor negatively at or above the goal scope; if depth 1
/// prepares no new reductio, chains lazily one hop through those unique subgoals and
/// opens any missing ground named positive implication reductios whose arguments are
/// already bound by the intermediate subgoal head and anchor and are settled neither
/// positively nor negatively at or above the goal scope (`0%` heap).
///
/// @param mb The active block reaching quiescence (single-logical-block Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; hash engine only; copies spans before interning (`I-3`);
///            sorted deterministically (`I-84`).
/// @see ImplicationSubproofs::preparePositiveCompoundContradiction,
///      AdmissionPolicy::isNamedPositiveImplicationCore,
///      AdmissionPolicy::isPositiveCompoundCore,
///      Prover::performElemPhase3.
void prepareGoalRuleImplicationReductios(Memory& mb);

/// @brief Open extensionality subproofs inside open `_if_` scopes for typed
///        equality goals (`D-1004`).
///
/// @details
/// In an active hash-engine induction block whose own goals are not yet settled,
/// collects open `_if_` scopes (`IfScopeIdentity::collectOpenIfScopes`) that are
/// live under `phase3ScopeClosedOrIgnored`, and
/// collects open non-reflexive positive `=` goals from `mb.intToBeProved`.
/// For each live `_if_` scope, finds its innermost enclosing goal scope via
/// `StatementKnowledge::innermostGoalScope`, skips if none or if any
/// intermediate scope up to that goal scope is a contradiction
/// scope, and pairs the `_if_` scope only with `=` goals living at that
/// active goal scope. Sorted deterministically (`I-84`) with all strings
/// copied to `textBuf` before any interning (`I-3`):
/// - skips pairs already recorded in `mb.integrationPrepared` (non-minting
///   lookup via `templateInterner` + `integrationPrepared`) or already known
///   at or above `ifScope` (`equivalenceQueries.elementKnownAtOrAbove`);
/// - resolves the equality's type via `scopeTypes.resolveEqualityGoalLabel`
///   at the goal's own scope and skips `(1)`-typed integer equalities;
/// - asserts a non-null `definitions.typedEqualityEntity(label)`, records
///   `(goal, ifScope)` in `mb.integrationPrepared`, replaces both arguments with
///   `u_`-prefixed tokens, unfolds `rootEntity` through
///   `integrationBuilder.prepareIntegrationCore`, and opens each `implication`
///   sub-entity inside `ifScope` via `implicationSubproofs.openImplicationSubproof`
///   with `primeReductio = false` (matching goal-driven subproofs on `main` and
///   setting `mb.mutatedThisBurst = true` whenever a subproof opens).
///
/// @param mb The active logical block executing Phase 3.
/// @return Nothing.
/// @invariant Zero heap allocation; hash engine and induction blocks only;
///            copies all scopes/goals before minting (`I-3`); deterministic
///            order (`I-84`/`I-87`).
/// @see IfScopeIdentity::collectOpenIfScopes, ScopeTypeResolver::resolveEqualityGoalLabel,
///      ImplicationSubproofs::openImplicationSubproof, Prover::performElemPhase3.
void prepareTypedEqualityGoalsInIfScopes(Memory& mb);

/// @brief Visit the goal shots that the rules concluding a goal give
///        (D-1051).
///
/// @details
/// A goal asks the rules that conclude it. Every rule chain visible at
/// @p scope whose head has the goal's predicate (`forEachVisibleHeadChain`:
/// the block's own chains, then the received chains of its theorem store)
/// and whose head is positive is read. The head is bound to the goal with
/// every argument bound (`bindRuleHeadToTarget`, no open slot): a fixed `u_`
/// argument must name the goal's argument at its slot, a rule variable binds
/// to it, consistently where it repeats. The goal is read in two spellings:
/// its own first, and, when the head does not bind there and the canonical
/// names of @p scope differ from it, those canonical names
/// (`CanonicalTemplateMatcher::canonicalArgumentAtScope`, each argument
/// replaced by its class representative, computed once per call). A zero
/// block spells its goal with the induction variable and its rules with the
/// zero, one class at the scope, so its rules bind only through the
/// canonical reading; a rule whose head holds a name that is no
/// representative binds through the goal's own spelling. The head goes on
/// with the bindings of the reading that bound; a head that binds in neither
/// is skipped. The anchor premise is ground (D-287): each of its variables
/// takes the block's anchor argument at its slot
/// (`ScopeSyntax::anchorArgumentSpans`, consistently with the head's
/// bindings), so a theorem-store rule, whose
/// anchor premise keeps its variables, is read in the block's names; a rule
/// is skipped when the block has no anchor element of its anchor's name or
/// when its anchor premise does not bind the block's anchor element (the
/// same anchor name with another arity is asserted impossible).
/// Each bound variable is replaced in the premises by the `u_` form of its
/// value, as `forEachGoalDemandVariant` does.
///
/// A premise is a shot when `AdmissionPolicy::goalShotSlotQualifies` holds
/// for it (a positive compound operator whose uniquely definable output is
/// its only argument that is not `u_`) and every other premise of the rule,
/// the anchor aside, names nothing open but the shot's output variable: each
/// of its arguments is a `u_` name or that variable. The value does not
/// depend on the rule's other premises; a premise that names only the value
/// (a typing `in[v,N]`, a bound on it, also negated) is a condition on the
/// value found, and the rule itself still fires only when it is known. The
/// bound anchor premise holds only `u_` names, so it never names the output
/// (asserted). A rule gives at most one shot: when more than one premise has
/// the shot's shape after the binding (two compounds with open outputs, also
/// sharing one output variable), it gives none, since the shot is to be the
/// rule's only open question. @p sink then receives the shot in the names of
/// the reading that bound: the premise with `marker` at its output slot and
/// the `u_` prefixes removed, the form `AdmissionPolicy::marksCompoundOutput`
/// accepts. Hb0 (`notGate[i0,i1,a,c]` gives
/// a < 2) bound to the goal `strictOrder[N,+,a,i2]` and to the block's anchor
/// gives the shot `notGate[i0,i1,a,marker]`.
///
/// When @p askValues is true (the caller passes it for a goal that states the
/// value of a function at an index, `AdmissionMemory::goalStatesFunctionValue`),
/// a rule with no premise of the shot's shape may ask for an atomic function
/// value instead (D-1114): exactly one
/// of its bound premises is a function application `in2` or an operation
/// `in3` (`AdmissionPolicy::functionValueShape`, not compound, and its core
/// `in2` or `in3`: no other atomic core reaches the receiver) whose output
/// slot holds a rule variable and whose every other argument is a `u_` name,
/// and every other premise, the anchor aside, names nothing open but that
/// output, the same test as for a shot. @p valueSink then receives the
/// premise in the names of the reading that bound, with `marker` at its output
/// and the `u_` prefixes removed: the rule of row 79 of HWD2 (A(j) = a and
/// i + 0 = j give R(i) = a) bound to the goal R(i) = a gives `in3[i,0,marker,+]`
/// in the block's names. Whether the function exists and has one value there
/// is the receiver's test (`AdmissionMemory::fileGoalRuleValueDemand`). A rule
/// asks one question: a rule with a premise of the shot's shape gives its shot
/// or nothing, never a value question, and a rule with two premises of the
/// value's shape gives none. When @p askValues is false the value path is not
/// walked at all: a rule with no premise of the shot's shape gives nothing.
///
/// @tparam Sink      Callable `void(StrSpan shot)`; it may mint into the
///                   block's interners (every chain text is copied first).
/// @tparam ValueSink Callable `void(StrSpan question)`, the same contract.
/// @param mb        The owning LB; its head index is built (asserted).
/// @param goal      A positive flat goal that is not the anchor (asserted):
///                  `(name[arguments])` without a nested expression.
/// @param scope     The goal's scope, a registered scope of the block.
/// @param strArena  String-tier scratch arena; the shot or question handed to
///                  a sink lives until the sink returns.
/// @param genArena  Gen-tier scratch arena for the candidate snapshot, popped
///                  before the return.
/// @param askValues Whether a rule with no premise of the shot's shape is read
///                  for an atomic function value question.
/// @param sink      Receives each shot.
/// @param valueSink Receives each atomic function value question; never
///                  called when @p askValues is false.
/// @return Nothing.
/// @invariant Reads the rule chains; writes no proof container, but
///            initializes the canonical view of @p scope when it is seen for
///            the first time (`Canonicalizer::initializeCanonicalScope`);
///            a rule gives at most one shot or one question; 0% heap.
/// @see AdmissionMemory::askRulesOfGoals — the caller;
///      forEachGoalDemandVariant — the search a shot starts;
///      AdmissionMemory::fileGoalRuleValueDemand — the demand a question files.
template <typename Sink, typename ValueSink>
void forEachGoalRuleShot(Memory& mb, StrSpan goal, NameId scope,
            ScratchArena& strArena, ScratchArena& genArena, bool askValues,
            Sink&& sink, ValueSink&& valueSink) const {
            assert(goal.len > 1 && goal.ptr[0] == '('
                && !equalSpans(StrSpan(goal.ptr, goal.len < 7 ? goal.len : 7), StrSpan("(Anchor", 7))
                && std::memchr(goal.ptr + 1, '(', static_cast<std::size_t>(goal.len - 1)) == nullptr
                && "forEachGoalRuleShot: a positive flat goal that is not the anchor");
            // The goal in its own spelling, and in the canonical names of its
            // scope: a zero block spells its goal with the induction variable
            // and its rules with the zero, one class there.
            StrSpan goalArgs[ExecutionParameters::MAX_ARITY];
            const int32_t goalArgN = getArgsSpans(goal, goalArgs, ExecutionParameters::MAX_ARITY);
            canonicalizer.initializeCanonicalScope(mb, scope);
            StrSpan canonicalArgs[ExecutionParameters::MAX_ARITY];
            bool canonicalDiffers = false;
            for (int32_t g = 0; g < goalArgN; ++g) {
                const StrSpan representative = canonicalTemplates.canonicalArgumentAtScope(mb, goalArgs[g], scope);
                canonicalArgs[g] = StrSpan(ScratchString::copyFrom(strArena, representative.ptr, representative.len));
                canonicalDiffers = canonicalDiffers || !equalSpans(canonicalArgs[g], goalArgs[g]);
            }
            const auto isAnchor = [](StrSpan e) -> bool {
                return e.len >= 7 && equalSpans(StrSpan(e.ptr, 7), StrSpan("(Anchor", 7));
            };
            // Every premise but @p asked names nothing open but @p out: each of
            // its arguments is `u_` or @p out. The asked value is then the
            // rule's only open question, and a premise on it is a condition on
            // the value found. The anchor premise is ground, so it never names
            // the output.
            const auto namesNothingOpenBut = [&](const StrSpan* bound, int32_t premiseN, int32_t asked,
                    StrSpan out) -> bool {
                for (int32_t k = 0; k < premiseN; ++k) {
                    if (k == asked) continue;
                    if (isAnchor(bound[k])) {
                        assert(!gl::exprHasExactArg(bound[k], out)
                            && "forEachGoalRuleShot: the bound anchor premise holds only u_ names");
                        continue;
                    }
                    StrSpan otherArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t otherN = getArgsSpans(bound[k], otherArgs, ExecutionParameters::MAX_ARITY);
                    for (int32_t a = 0; a < otherN; ++a)
                        if (!startsWithSpan(otherArgs[a], "u_", 2) && !equalSpans(otherArgs[a], out)) return false;
                }
                return true;
            };
            forEachVisibleHeadChain(mb, extractExpressionSpan(goal), scope, strArena, genArena,
                [&](const StrSpan* elems, int32_t count) {
                    const StrSpan head = elems[count - 1];
                    if (head.ptr[0] == '!') return;
                    StrSpan headArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t headArgN = getArgsSpans(head, headArgs, ExecutionParameters::MAX_ARITY);
                    assert(headArgN == goalArgN
                        && "forEachGoalRuleShot: a head of the goal's predicate with another arity");
                    // The head's variables, then the anchor premise's: at most
                    // one binding per head slot and one per anchor slot.
                    // The goal's own spelling first; where it does not bind
                    // and the canonical names differ, the canonical names.
                    StrReplacement bind[2 * ExecutionParameters::MAX_ARITY];
                    int32_t bindN = 0;
                    StrSpan openVar;
                    if (!bindRuleHeadToTarget(headArgs, headArgN, goalArgs, goalArgN, -1,
                            /*targetUPrefixed=*/false, strArena, bind, bindN, openVar)
                        && !(canonicalDiffers && bindRuleHeadToTarget(headArgs, headArgN, canonicalArgs, goalArgN, -1,
                            /*targetUPrefixed=*/false, strArena, bind, bindN, openVar)))
                        return;
                    const int32_t premiseN = count - 1;
                    // The anchor premise is ground (D-287): each of its
                    // variables takes the block's anchor argument at its slot,
                    // so the shot is written in the block's names. A block
                    // without an anchor element of that name (no argument) has
                    // no names for it: the rule gives no shot there. A rule
                    // whose anchor premise does not bind the block's anchor
                    // element never fires in the block and gives no shot.
                    for (int32_t k = 0; k < premiseN; ++k) {
                        if (!isAnchor(elems[k])) continue;
                        StrSpan ruleAnchor[ExecutionParameters::MAX_ARITY];
                        const int32_t ruleAnchorN = getArgsSpans(elems[k], ruleAnchor, ExecutionParameters::MAX_ARITY);
                        StrSpan blockAnchor[ExecutionParameters::MAX_ARITY];
                        const int32_t blockAnchorN = ScopeSyntax::anchorArgumentSpans(mb,
                            extractExpressionSpan(elems[k]), blockAnchor, ExecutionParameters::MAX_ARITY);
                        if (blockAnchorN == 0) return;
                        assert(blockAnchorN == ruleAnchorN
                            && "forEachGoalRuleShot: one anchor name has one arity in the rule and the block");
                        for (int32_t a = 0; a < ruleAnchorN; ++a) {
                            const StrSpan variable = ruleAnchor[a];
                            if (startsWithSpan(variable, "u_", 2)) {
                                if (!equalSpans(StrSpan(variable.ptr + 2, variable.len - 2), blockAnchor[a])) return;
                                continue;
                            }
                            int32_t prior = -1;
                            for (int32_t b = 0; b < bindN && prior < 0; ++b)
                                if (equalSpans(bind[b].key, variable)) prior = b;
                            if (prior >= 0) {
                                const StrSpan value = bind[prior].value;
                                if (!equalSpans(StrSpan(value.ptr + 2, value.len - 2), blockAnchor[a])) return;
                                continue;
                            }
                            assert(bindN < 2 * ExecutionParameters::MAX_ARITY
                                && "forEachGoalRuleShot: more bindings than head and anchor slots");
                            bind[bindN++] = StrReplacement{ variable,
                                StrSpan(concatScratch(strArena, { StrSpan("u_", 2), blockAnchor[a] })) };
                        }
                    }
                    StrSpan bound[64];
                    for (int32_t k = 0; k < premiseN; ++k)
                        bound[k] = StrSpan(replaceKeysScratch(strArena, elems[k], bind, bindN));
                    // At most one shot per rule: a rule with more than one
                    // premise of the shot's shape gives none.
                    int32_t candidateN = 0;
                    for (int32_t o = 0; o < premiseN; ++o)
                        if (admissionPolicy.goalShotSlotQualifies(bound, premiseN, o)) ++candidateN;
                    if (candidateN == 0) {
                        // No compound to shoot: for a goal that states a
                        // function's value, the rule may ask for its one open
                        // atomic function value
                        // (D-1114).
                        if (!askValues) return;
                        int32_t asked = -1;
                        int32_t askedN = 0;
                        StrSpan askedOut;
                        for (int32_t o = 0; o < premiseN; ++o) {
                            int32_t outSlot = -1;
                            bool compound = false;
                            if (!admissionPolicy.functionValueShape(bound[o], outSlot, compound) || compound) continue;
                            // The atomic function values are a function
                            // application and an operation; the filer takes
                            // nothing else.
                            if (!startsWithSpan(bound[o], "(in2[", 5) && !startsWithSpan(bound[o], "(in3[", 5)) continue;
                            StrSpan valueArgs[ExecutionParameters::MAX_ARITY];
                            const int32_t valueArgN = getArgsSpans(bound[o], valueArgs, ExecutionParameters::MAX_ARITY);
                            assert(outSlot >= 0 && outSlot < valueArgN
                                && "forEachGoalRuleShot: a function value's output slot lies within its arguments");
                            bool shaped = true;
                            for (int32_t a = 0; a < valueArgN && shaped; ++a)
                                shaped = (a == outSlot) != startsWithSpan(valueArgs[a], "u_", 2);
                            if (!shaped) continue;
                            asked = o;
                            askedOut = valueArgs[outSlot];
                            ++askedN;
                        }
                        if (askedN != 1 || !namesNothingOpenBut(bound, premiseN, asked, askedOut)) return;
                        ScratchScope questionFrame(strArena);
                        const ScratchString marked = markArgScratch(strArena, bound[asked], askedOut);
                        const ScratchString question =
                            gl::DefinitionExpansion::removeUPrefixScratch(strArena, StrSpan(marked));
                        valueSink(StrSpan(question));
                        return;
                    }
                    if (candidateN != 1) return;
                    for (int32_t o = 0; o < premiseN; ++o) {
                        if (!admissionPolicy.goalShotSlotQualifies(bound, premiseN, o)) continue;
                        StrSpan args[ExecutionParameters::MAX_ARITY];
                        int32_t argsN = 0;
                        int outIdx = -1;
                        const StaticCoreConfig* cfg =
                            admissionPolicy.uniqueOutputCompoundOperator(bound[o], args, argsN, outIdx);
                        assert(cfg != nullptr && "forEachGoalRuleShot: a shot premise has a unique output");
                        (void)cfg;
                        const StrSpan out = args[outIdx];
                        if (!namesNothingOpenBut(bound, premiseN, o, out)) continue;
                        ScratchScope shotFrame(strArena);
                        const ScratchString marked = markArgScratch(strArena, bound[o], out);
                        const ScratchString shot =
                            gl::DefinitionExpansion::removeUPrefixScratch(strArena, StrSpan(marked));
                        sink(StrSpan(shot));
                    }
                });
        }

/// @brief Serve one near-miss of a goal's flat integration rule: install
///        the goal-driven marked-head implications for the missing
///        expression (D-574).
///
/// @details
/// Called by `AdmissionMemory::drainAdmissionKeysOrdis2` for a demand record
/// whose variant was a goal near-miss (`Ordis2DemandRecord::goalNearMiss`),
/// in canonical firing order at the post-fixpoint seam. The rule search
/// (`forEachGoalDemandVariant`) yields the marked-head implications of the
/// rules that can conclude @p expression; each is installed at @p validity
/// (`HashRuleInstaller::installGoalDemandVariant`) once:
/// `LbMemory::goalDemandInstalls` holds the rule owner (identity text,
/// scope) of every implication installed, since a marker LMV run appends
/// without dedup. Under `ban_disintegration` (the compressor included)
/// nothing is served: the witness a demand wakes needs a disintegration such
/// a batch bans.
///
/// A goal shot is served the same way, with its marked expression (one
/// `marker` at its operator's output), and the search demands the premise
/// that carries the value the shot asks for. Three callers pass shots:
/// `AdmissionMemory::drainDeferredIntegrationPreps` a fired shot of a goal's
/// flat integration rule (D-892), `AdmissionMemory::askRulesOfGoals` a shot
/// the rule read forms from a rule that concludes a goal
/// (D-1051), and `AdmissionMemory::rerunGoalShots`
/// every recorded shot again when the block's rules or goals changed.
///
/// @param mb         The owning LB (single-threaded seam, I-83).
/// @param expression The ground missing expression, or a goal shot's marked
///                   expression; span stable across the call.
/// @param validity   The scope the near-miss fired at, or the shot's scope
///                   (its firing scope, or its goal's scope for a rule-read
///                   shot), an existing scope name; span stable across the
///                   call.
/// @return Nothing.
/// @invariant Each (implication, scope) pair is installed at most once per
///            block; 0% heap.
/// @see forEachGoalDemandVariant, AdmissionMemory::drainAdmissionKeysOrdis2,
///      AdmissionMemory::askRulesOfGoals, AdmissionMemory::rerunGoalShots.
void serveGoalNearMiss(Memory& mb, StrSpan expression, StrSpan validity);

/// @brief Whether any rule head can match an input under CNFE's head match,
///        judged by the input's operator alone.
///
/// @details
/// CNFE accepts a chain only when its head names the input's operator, that
/// operator has a config, and each of the head's one or two constants sits at
/// a slot whose definition set is `(1)`. Both config facts depend on the
/// operator alone, so an input whose operator has no config or no `(1)` slot
/// cannot match any chain and its probe is skipped before any chain is
/// touched. Shared by CNFE and the contradiction-scope demand.
///
/// @param inputName The input's operator name (`extractExpressionSpan`).
/// @param inputArgN The input's argument count.
/// @return True iff the operator has a config with at least one `(1)` slot
///         among the first @p inputArgN slots.
/// @invariant Pure; allocates nothing.
/// @see checkNecessityForEquality, collectHeadMatchChains.
bool headMatchPossible(StrSpan inputName, int32_t inputArgN) const;

/// @brief The masked head key under which CNFE's head match indexes one
///        rule chain, or an empty span when no input can ever match it.
///
/// @details
/// A chain is acceptable when its head has one constant (a non-`u_`
/// argument), or two constants beside at least one other argument, the
/// head's operator has a config, and each constant's slot has the definition
/// set `(1)`. Its key is `maskedHeadKey` of the head with the constant slots
/// masked; the key carries the head's sign. These are the per-chain checks
/// that depend on the chain alone; the input side is probed with the same key
/// shape (`collectHeadMatchChains`). The contradiction-scope demand reads the
/// key of a newly installed chain to find the facts it can match.
///
/// @param mb      The owning LB (its `originals` and `ruleInterner`).
/// @param chainId The chain id in `overallHashMemory.originals`; `>= 1`.
/// @param keyBuf  Caller buffer receiving the key bytes.
/// @param cap     Capacity of @p keyBuf; an overflow asserts.
/// @return The key as a span over @p keyBuf, or an empty span.
/// @invariant Reads only; mints nothing.
/// @see ensureOriginalsHeadIndexBuilt, maskedHeadKey, OriginalsHeadIndex.
StrSpan maskedKeyOfChain(const Memory& mb, int32_t chainId, char* keyBuf, int32_t cap) const;

/// @brief Bring the block's derived rule-head index up to date with its
///        rule-chain map.
///
/// @details
/// Extends `overallHashMemory.originalsHeadIndex` over the chains installed
/// since its last build: each chain under its head operator and, when
/// `maskedKeyOfChain` accepts it, under its masked head key. Every consumer of
/// the masked family builds it through this one function, so the family holds
/// exactly the keys CNFE's verdict accepts.
///
/// @param mb The owning LB.
/// @return Nothing.
/// @invariant Mints only into the index's own derived interners.
/// @see OriginalsHeadIndex::ensureBuilt, maskedKeyOfChain.
void ensureOriginalsHeadIndexBuilt(Memory& mb) const;

/// @brief Collect the rule chains whose head matches an input under CNFE's
///        head match, in ascending chain-id order.
///
/// @details
/// One probe of the masked family per argument slot of the input, and one
/// per pair of slots when a third slot remains; each probe carries the
/// input's sign. The answers are disjoint (a key fixes its set of masked
/// slots); their union restricted to `[firstChainId, lastChainId]` is sorted
/// ascending and appended to @p chainIdx. The index must be built
/// (`ensureOriginalsHeadIndexBuilt`).
///
/// @param genericInput The input with every argument `u_`-prefixed (span over
///                     a caller-stable buffer).
/// @param mb           The block whose head index is probed: a grid block,
///                     or a theorem store block (D-663).
/// @param firstChainId The smallest chain id to collect; `>= 1`.
/// @param lastChainId  The largest chain id to collect.
/// @param ocArena      The gen-scratch arena holding the candidate run; the
///                     byte-bump run is popped before the return.
/// @param chainIdx     Receives the chain ids (appended).
/// @return The number of chain ids appended.
/// @invariant Zero heap; reads the index only.
/// @see checkNecessityForEquality, maskedHeadKey.
int32_t collectHeadMatchChains(StrSpan genericInput, const Memory& mb, int32_t firstChainId,
                                int32_t lastChainId, ScratchArena& ocArena,
                                PagedVector<int32_t>& chainIdx) const;

/// @brief Locate the constant slots of a head that the masked family
///        matched against an input, asserting the rest of the match.
///
/// @details
/// The index guarantees the verdict: the head names the input's operator with
/// the input's sign and arity, carries one constant (a non-`u_` argument), or
/// two beside at least one other argument, each at a `(1)` definition slot,
/// and equals the input at every other slot. This function finds the
/// constant slots and asserts each of those facts (Rule 19).
///
/// @param headView      The chain's head text.
/// @param inputName     The input's operator name.
/// @param negatedInput  Whether the input is negated.
/// @param inputArgs     The input's `u_`-prefixed argument spans.
/// @param inputArgN     Their count.
/// @param constantSlots Receives the 0-based constant slots (unused entries
///                      `-1`).
/// @return The number of constant slots, 1 or 2.
/// @invariant Pure; allocates nothing.
/// @see collectHeadMatchChains, checkNecessityForEquality.
int32_t headMatchConstantSlots(StrSpan headView, StrSpan inputName, bool negatedInput,
                               const StrSpan* inputArgs, int32_t inputArgN,
                               int32_t constantSlots[2]) const;
private:

AdmissionPolicy& admissionPolicy;
CanonicalTemplateMatcher& canonicalTemplates;
Canonicalizer& canonicalizer;
const CompiledDefinitionRegistry& definitions;
IntegrationInstructionBuilder& integrationBuilder;
const ProverParameters& parameters;
ScopeTypeResolver& scopeTypes;
AdmissionMemory& admissionMemory;
DisintegrationProcessor& disintegrationProcessor;
HashRuleInstaller& hashRuleInstaller;
ImplicationSubproofs& implicationSubproofs;
RejectedSourceReplay& rejectedSourceReplay;
StatementMemory& statementMemory;
UnaryIntegrationProcessor& unaryIntegrationProcessor;
CompactRuleProcessor& compactRuleProcessor;
EquivalenceQueries& equivalenceQueries;
};
}
#include "../logical_block/admission_memory.hpp"
#include "../logical_block/compact_rule_processor.hpp"
#include "../logical_block/disintegration_processor.hpp"
#include "../inference/hash_rule_installer.hpp"
#include "../logical_block/implication_subproofs.hpp"
#include "../logical_block/rejected_source_replay.hpp"
#include "../logical_block/statement_memory.hpp"
#include "../logical_block/unary_integration_processor.hpp"
namespace gl {

/// @brief Canonicalize @p premise at @p scope and park it under `kJointParkCategory` in `rejectedMapSubproof`.
/// @details Computes canonical admission text onto worker string scratch and delegates insertion to `ImplicationSubproofs::parkSingleEntitySubproof`.
/// @param mb           Owning logic block.
/// @param scope        Registered preparation scope identifier.
/// @param validityName Preparation scope spelling.
/// @param premise      Compound premise text to park.
/// @param gates        Gating premise spans recorded in the park entity.
/// @param gateN        Number of gating premises in @p gates.
/// @param rootGoal     The driving goal stored as both `markedGoal` and `goal`: the
///                     goal of a necessity park (D-731), empty for a hypothesis
///                     premise park (D-730).
/// @return Nothing.
/// @invariant Mints only the park key and record; scratch frames unwind before return.
/// @see deferHypothesisPremiseForJointMatch, deferNecessityPremise.
inline void IntegrationProcessor::parkJointPremise(Memory& mb, NameId scope, StrSpan validityName,
            StrSpan premise, const StrSpan* gates, int32_t gateN, StrSpan rootGoal) {
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), textFrame(strings);
            const ScratchString parkText =
                canonicalTemplates.canonicalAdmissionText(mb, premise, scope, strings, true);
            ImplicationSubproofs::parkSingleEntitySubproof(mb, arena, StrSpan(parkText), validityName,
                ImplicationSubproofs::kJointParkCategory, premise, gates, gateN, rootGoal, rootGoal);
        }

/// @brief Install the root family of a root integration goal from its
        ///        compiled integration set: the flat variants, the
        ///        introductions of their OR premises and the flat rules of
        ///        those premises' existence disjuncts
        ///        (D-503, D-352, D-492, D-725).
        ///
        /// @details
        /// The addon to Case B for the entity that IS the expression handed to
        /// `prepareIntegration` (its `u_`-stripped signature equals the
        /// instruction's marked goal). Case B installs the set's one-level
        /// rule; this walks the remaining records in their compiled order —
        /// the order the rules were formerly built in — and installs each
        /// through `CompactRuleProcessor::installIntegrationCompact`, the
        /// owner tokens filled with the root's arguments:
        /// - `Flat`: tag `reformulation for integration flattened`, citing
        ///   `<root>_integration_goal`, install kind `IntegrationFlat` (its
        ///   near-miss demand variants report its one missing compound
        ///   premise to the goal-driven rule search,
        ///   D-574); a variant made of two witnesses' typing and one compiled
        ///   non-atomic condition holding both
        ///   (`AdmissionMemory::singleTwoOpenFlatPremise`) then offers that
        ///   condition to
        ///   `AdmissionMemory::updateAdmissionMapIntegrationDouble`, installed
        ///   or not (D-725);
        /// - `OrIntroduction`: tag `expansion`, citing the filled compact of
        ///   the rule it serves (`cites`); its disjunct (found among the OR
        ///   premise's `forEachOrIntroductionRule` disjuncts by the expanded
        ///   premises) is then offered to
        ///   `AdmissionMemory::updateAdmissionMapIntegrationDouble`, installed
        ///   or not;
        /// - `DisjunctFlat`: tag `reformulation for integration flattened`,
        ///   citing `<disjunct>_integration_goal`, the disjunct being the
        ///   expanded rule's head.
        /// A compact already expanded at the scope notes the reach of its
        /// rule's owner instead (once per scope).
        ///
        /// @param entity         The root's compiled entity.
        /// @param owners         The root's arguments (`u_`-prefixed), the owner
        ///                       tokens' values.
        /// @param ownerN         Their number.
        /// @param oneLevel       The root's filled one-level compact, `u_`-stripped.
        /// @param cleanSignature The root signature `u_`-stripped.
        /// @param mb             The owning LB (single-threaded seam).
        /// @param validityName   The install scope.
        /// @param goal           The installing instruction's original
        ///                       integration goal: every rule of the family
        ///                       serves it (D-777).
        /// @param coreArena      The caller's string-tier scratch arena.
        /// @return Nothing.
        /// @invariant 0% heap; every filled compact rides @p coreArena (the
        ///            caller's scope holds them through the installs).
        /// @see prepareIntegrationCore2 (Case B), installIntegrationCompact,
        ///      forEachOrIntroductionRule.
inline void IntegrationProcessor::installRootIntegrationFamily(const StaticLogicalEntity& entity,
            const StrSpan* owners, int32_t ownerN, StrSpan oneLevel, StrSpan cleanSignature,
            Memory& mb, StrSpan validityName, StrSpan goal, ScratchArena& coreArena) {
            const int32_t recordN = entity.integrationImplications.size();
            // An existence's occupied form (record 1) is never part of the
            // root family: the root's witness is bound.
            const int32_t first = entity.category == EntityCategory::Existence ? 2 : 1;
            if (recordN <= first) return;
            StrSpan* filled = allocScratchArray<StrSpan>(coreArena, recordN);
            filled[0] = oneLevel;
            const StrSpan rootGoal = ImplicationSubproofs::integrationGoalSpan(coreArena, cleanSignature);
            for (int32_t i = first; i < recordN; ++i) {
                const StaticIntegrationImpl& record = entity.integrationImplications[i];
                const ScratchString compactU = integrationBuilder.fillIntegrationCompactScratch(coreArena,
                    record.compact, owners, ownerN);
                filled[i] = StrSpan(gl::DefinitionExpansion::removeUPrefixScratch(coreArena, StrSpan(compactU)));
                StrSpan premises[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                int32_t premiseN = 0;
                StrSpan head;
                if (record.kind == IntegrationRuleKind::Flat) {
                    // A root goal's flat variant reports its one missing
                    // compound premise (D-574).
                    const OriginDep deps[1] = { { rootGoal, validityName } };
                    compactRuleProcessor.installIntegrationCompactNoDrain(mb, StrSpan(compactU), validityName, goal,
                        OriginTag::reformulationForIntegrationFlattened, deps, 1, coreArena,
                        premises, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head,
                        RuleInstallKind::IntegrationFlat);
                    // A variant whose one condition holds both open witnesses
                    // files that condition's double-marker demand, whether or
                    // not the rule was new (D-725).
                    StrSpan condition;
                    if (AdmissionMemory::singleTwoOpenFlatPremise(premises, premiseN, this->definitions, condition))
                        admissionMemory.updateAdmissionMapIntegrationDouble(mb, condition, validityName);
                } else if (record.kind == IntegrationRuleKind::OrIntroduction) {
                    assert(record.cites >= 0 && record.cites < i && (record.cites == 0 || record.cites >= first)
                        && "installRootIntegrationFamily: an introduction cites a rule outside the root family");
                    const OriginDep deps[1] = { { filled[record.cites], validityName } };
                    compactRuleProcessor.installIntegrationCompactNoDrain(mb, StrSpan(compactU), validityName, goal,
                        OriginTag::expansion, deps, 1, coreArena,
                        premises, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head);
                    // The disjunct this introduction concludes from files its
                    // double-marker demand, whether or not the rule was new
                    // (D-492).
                    ScratchScope introScope(coreArena);
                    int32_t matches = 0;
                    forEachOrIntroductionRule(this->definitions, head, coreArena,
                        [&](StrSpan disjunct, const StrSpan* introPremises, int32_t introPremiseN, StrSpan) {
                            if (introPremiseN != premiseN) return;
                            for (int32_t p = 0; p < premiseN; ++p)
                                if (!equalSpans(introPremises[p], premises[p])) return;
                            ++matches;
                            admissionMemory.updateAdmissionMapIntegrationDouble(mb, disjunct, validityName);
                        });
                    assert(matches == 1 && "installRootIntegrationFamily: an introduction without its disjunct");
                } else {
                    assert(record.kind == IntegrationRuleKind::DisjunctFlat
                        && "installRootIntegrationFamily: a one-level record inside the root family");
                    premiseN = integrationBuilder.expandIntegrationCompactScratch(coreArena, StrSpan(compactU), mb,
                        premises, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, head);
                    const OriginDep deps[1] = {
                        { ImplicationSubproofs::integrationGoalSpan(coreArena,
                              StrSpan(gl::DefinitionExpansion::removeUPrefixScratch(coreArena, head))), validityName } };
                    compactRuleProcessor.installExpandedIntegrationCompact(mb, StrSpan(compactU), validityName, goal,
                        OriginTag::reformulationForIntegrationFlattened, deps, 1, coreArena,
                        premises, premiseN, head);
                }
            }
        }

/// @brief Prepare an integration instruction's entities at a scope: open
        ///        implication subproofs (Case A), split ORs (Case OR), install
        ///        the compacts and admission keys of existences and ands
        ///        (Case B) and file the marker keys (Case C).
        ///
        /// @details
        /// Every entity is first rewritten with @p replacementMap. An entity
        /// already prepared counts as done: Cases A, OR and B skip it when its
        /// gate template is in `integrationPrepared`, and mint the template
        /// otherwise. A fresh preparation (from `prepareIntegration`) reads the
        /// gate at @p validityName only. A @p continuation, the replay of a
        /// stored instruction after its marker was filled (the commit of
        /// `AdmissionMemory::isAdmittedIntegration`,
        /// `AdmissionMemory::updateAdmissionMapIntegration`), reads it at
        /// @p validityName and at every strict ancestor
        /// (`CanonicalTemplateMatcher::canonicalTemplatePresentAtOrAbove`):
        /// an instruction owned at an ancestor continues below it as at its
        /// owner, whose preparation, the root goal's included, holds there
        /// (D-572).
        ///
        /// The consumers of an existence variable whose producer, the element
        /// with the variable at a configured output slot, is not yet ground
        /// and known are skipped with their entities
        /// (`holdConsumersOfUnprovedOutputs`); a ground producer that is not
        /// known parks the instruction under it
        /// (`ImplicationSubproofs::parkUnprovedOutput`), which
        /// `reviveUnprovedOutputParks` prepares again once the producer is
        /// known (D-784).
        ///
        /// @param instructions The instruction (entities, marked goal, path
        ///                     list).
        /// @param replacementMap The rewrite pairs applied to every entity.
        /// @param replacementN Their number.
        /// @param mb           The owning LB.
        /// @param validityName The preparation scope.
        /// @param rootGoal     The goal driving a fresh preparation (embedded
        ///                     into scope payloads minted at `main`), or empty.
        /// @param continuation Whether this replays a stored instruction after
        ///                     a marker fill.
        /// @param splitSets    The forbidden sets of the copies of a fresh
        ///                     preparation split by premise, one per identical
        ///                     goal (null when @p splitN is 0): Case C files
        ///                     every instruction once per set
        ///                     (D-579).
        ///                     Without them each filed copy keeps the sets of
        ///                     @p instructions.
        /// @param splitN       Number of @p splitSets (0; at least 2, or 1 for a twin premise's goal, D-589).
        /// @return Nothing.
        /// @invariant Nothing is prepared at or below a restricted scope
        ///            (an integration trial or the usefulness scope).
        /// @see prepareIntegration, AdmissionMemory::isAdmittedIntegration,
        ///      AdmissionMemory::updateAdmissionMapIntegration.
//#pragma optimize("", off)
inline void IntegrationProcessor::prepareIntegrationCore2(WorkInstruction& instructions,
            const StrReplacement* replacementMap, int32_t replacementN,
            Memory& mb,
            StrSpan validityName,
            StrSpan rootGoal,
            bool continuation,
            const IntegrationForbiddenSets* splitSets,
            int32_t splitN) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            prepareIntegrationCore2NoDrain(instructions, replacementMap, replacementN, mb,
                validityName, rootGoal, continuation, splitSets, splitN);
            drainWorkQueue(workQueue);
        }

/// @brief Tier-2 inner twin of @ref prepareIntegrationCore2 sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Prepares entities (`openImplicationSubproofNoDrain`, Case OR pushing `AddExpr` onto `*activeWorkQueueSlot()`, Case B `installIntegrationCompactNoDrain`, Case C keys) without allocating a top-level work queue.
/// @param instructions   Instruction specification (entities, marked goal, path list).
/// @param replacementMap Rewrite pairs applied to each entity.
/// @param replacementN   Number of pairs in @p replacementMap.
/// @param mb             Owning logic block.
/// @param validityName   Target preparation scope.
/// @param rootGoal       Root goal text embedded in `main`-level scope payloads, or empty.
/// @param continuation   Whether replaying a stored instruction after marker fill.
/// @param splitSets      Optional premise-split forbidden sets (nullable).
/// @param splitN         Length of @p splitSets.
/// @return Nothing.
/// @invariant Nothing is prepared at or below a restricted scope; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see prepareIntegrationCore2, StatementMemory::drainWorkQueue.
inline void IntegrationProcessor::prepareIntegrationCore2NoDrain(WorkInstruction& instructions,
            const StrReplacement* replacementMap, int32_t replacementN,
            Memory& mb,
            StrSpan validityName,
            StrSpan rootGoal,
            bool continuation,
            const IntegrationForbiddenSets* splitSets,
            int32_t splitN) {
            assert((splitN == 0 || ((splitN >= 2 || mb.twinFirstGoalId != 0) && splitSets != nullptr && !continuation))
                && "prepareIntegrationCore2: a premise split needs at least two sets, or one twin premise's, on a fresh preparation");
            // An integration trial scope, the usefulness scope and the scopes
            // below them prepare no integration (D-481,
            // D-521).
            {
                const NameId scope = mb.nameMap.lookup(validityName);
                if (scope != 0 && gl::ScopeSyntax::atOrBelowRestrictedScope(mb.nameMap, scope)) return;
            }
            // 0% heap: makeAdmissionKeys and addToHashMemory now take StrSpan
            // (their span-run overloads landed in c1), so no validityName
            // std::string is materialized -- every use reads the span param.
            //
            // rootGoal: the toBeProved goal whose integration drives this call
            // (verbatim), or empty for statement-driven mints (admission /
            // marker replays, the load-time prefill pass). Case A / Case OR
            // embed it in every scope payload minted ON MAIN
            // (`<goal>_subproof_<bare>`) so a later disproof of the goal can
            // enumerate and wipe the scopes its integration spawned; deeper
            // mints need no embedding — they nest inside a main-level scope in
            // the validityNodes forest and ride its subtree wipe.
            const bool embedGoal =
                equalSpans(validityName, StrSpan("main", 4)) && rootGoal.len > 0;
            // One function-level string-scratch scope holds every span/ScratchString
            // this body builds (rewrite temporaries, per-entity leElements run, the
            // per-case clean/renamed/expanded strings); the existing per-record origin
            // scopes (gScope / peScope / igScope / ogScope / oaScope) NEST inside it
            // and rewind only their OWN allocations, so the case-level strings survive
            // every nested rewind (09b pitfall 6, byte-bump LIFO). Re-entrant Core2
            // calls open their own nested scope above the caller's replacementMap
            // pairs, which stay live below the mark (I-124).
            ScratchArena& coreArena = workerStringScratch();
            ScratchScope coreScope(coreArena);

            auto makeMarkedExprLambda = [&](StrSpan expression) -> ScratchString {
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(expression, args,
                                                  ExecutionParameters::MAX_ARITY);
                StrReplacement pairs[ExecutionParameters::MAX_ARITY];
                int32_t pairN = 0;

                int counter = 0;
                for (int32_t ai = 0; ai < argN; ++ai) {
                    const StrSpan& arg = args[ai];
                    // Check for "u_repl_" prefix (length 7)
                    if (arg.len >= 7 && std::memcmp(arg.ptr, "u_repl_", 7) == 0) {
                        pairs[pairN].key = arg;
                        pairs[pairN].value = StrSpan(arg.ptr + 2, arg.len - 2); // "u_repl_..." -> "repl_..."
                        ++pairN;
                    }
                    // Check for "pi_" prefix (length 3)
                    else if (arg.len >= 3 && std::memcmp(arg.ptr, "pi_", 3) == 0) {
                        pairs[pairN].key = arg;
                        pairs[pairN].value = StrSpan("marker", 6);
                        ++pairN;
                        counter++;
                    }
                }

                assert(counter <= 1);

                return replaceKeysScratch(coreArena, expression, pairs, pairN);
                };

            // [EXTENSION] Pre-calculate allowed repetitions based on instructions
            // signatures. allowedRepeatedVars is a sorted-unique StrSpan run whose
            // repeated-arg bytes are COPIED onto coreArena (they must outlive the
            // per-li signature window). expressionsFromConfig is now transparent
            // (std::less<>), so the core-expression probe is a zero-allocation
            // std::string_view lookup (0% heap; the set's contents are unchanged).
            StrSpan allowedRepeatedVars[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            int32_t allowedN = 0;
            for (int32_t li = 0; li < instructions.entityCount(); ++li) {
                const StrSpan sigSpan = instructions.signature(li);
                const StrSpan coreExpr = extractExpressionSpan(sigSpan);

                // If signature's core expression is part of coreExpressionMap keys
                if (this->definitions.staticImage().isConfigured(coreExpr)) {
                    StrSpan args[ExecutionParameters::MAX_ARITY];
                    const int32_t argN = getArgsSpans(sigSpan, args,
                                                      ExecutionParameters::MAX_ARITY);
                    // Take those arguments that occur more than once (first-occurrence
                    // insert into the sorted-unique run; copyFrom so the span outlives
                    // this signature window).
                    forEachRepeatedSpan(args, argN, [&](StrSpan repeated) {
                        const ScratchString kept =
                            ScratchString::copyFrom(coreArena, repeated.ptr, repeated.len);
                        AdmissionMemory::insertSortedUniqueSpan(allowedRepeatedVars, allowedN,
                            ExecutionParameters::MAX_ADMISSION_REM_ARGS, StrSpan(kept),
                            "prepareIntegrationCore2: allowedRepeatedVars exceeds cap");
                        return true;
                    });
                }
            }

            // 1. Apply replacement map on all signatures and elements of every
            // instruction, rebuilding into a fresh working instruction (records are
            // read-only after commit, so the former in-place rewrite is a rebuild).
            const NameId canonicalScope = mb.nameMap.encode(validityName);
            canonicalizer.initializeCanonicalScope(mb, canonicalScope);
            const int32_t canonicalBucket = mb.canonicalEquivalenceClassesMap.lookup(canonicalScope);
            const bool canonicalFields = canonicalBucket != 0 && mb.canonicalEquivalenceClassesMap.runLen(canonicalBucket) != 0;
            WorkInstruction rewritten(instructions.arena);
            rewritten.setMarkedGoal(instructions.markedGoal());
            rewritten.setGoal(instructions.goal());
            // The path list keeps the canonical form of every other field
            // (D-529).
            rewritten.setPathVariables(canonicalFields && !instructions.pathVariables().empty()
                ? StrSpan(admissionMemory.canonicalPathListScratch(mb, instructions.pathVariables(),
                    canonicalScope, coreArena))
                : instructions.pathVariables());
            // The forbidden sets name original variables and block levels;
            // classes do not rewrite them
            // (D-579).
            rewritten.forbidden = instructions.forbidden;
            {
                RT_SCOPE_HERE("CORE2_REWRITE");
                for (int32_t li = 0; li < instructions.entityCount(); ++li) {
                    const StrSpan sigSpan = instructions.signature(li);
                    const ScratchString newSig =
                        replaceKeysScratch(coreArena, sigSpan, replacementMap, replacementN);
                    const int32_t em = rewritten.elemMark();
                    const int32_t ec = instructions.elemCount(li);
                    for (int32_t j = 0; j < ec; ++j) {
                        const StrSpan rawSpan = instructions.elemAt(li, j);
                        const ScratchString elem =
                            replaceKeysScratch(coreArena, rawSpan, replacementMap, replacementN);
                        const StrSpan elemSpan(elem);

                        const bool isControl =
                            (elemSpan.len >= 12 && std::memcmp(elemSpan.ptr, "(implication", 12) == 0) ||
                            (elemSpan.len >= 10 && std::memcmp(elemSpan.ptr, "(existence", 10) == 0) ||
                            (elemSpan.len >= 4  && std::memcmp(elemSpan.ptr, "(and", 4) == 0);

                        if (isControl && parameters.inference_engine != InferenceEngine::join) {
                            StrSpan args[ExecutionParameters::MAX_ARITY];
                            const int32_t argN = getArgsSpans(elemSpan, args,
                                                              ExecutionParameters::MAX_ARITY);
                            // A hash batch reaches a repeated non-allowed argument through
                            // copies and equality introduction (D-815); a join batch prepares
                            // the element as it reads (D-913).
                            if (!forEachRepeatedSpan(args, argN, [&](StrSpan repeated) {
                                    return spanSetContains(allowedRepeatedVars, allowedN, repeated);
                                })) {
                                return;
                            }
                        }
                        rewritten.addElement(canonicalFields
                            ? StrSpan(canonicalTemplates.canonicalAdmissionText(mb, elemSpan, canonicalScope, coreArena, true)) : elemSpan);
                    }
                    const StrSpan admittedSignature = canonicalFields
                        ? StrSpan(canonicalTemplates.canonicalAdmissionText(mb, StrSpan(newSig), canonicalScope, coreArena, true)) : StrSpan(newSig);
                    rewritten.commitEntity(instructions.category(li), admittedSignature,
                        instructions.definedSet(li), instructions.arity(li), em);
                }
            }

            // An existence part whose fixed witness is, after the canonical
            // rewrite, also one of its own arguments: the integration went the
            // wrong way and stops here, before anything is filed
            // (D-590).
            if (witnessDoublesAsArgument(rewritten)) return;

            // A nested OR entity is prepared only through its maximal
            // contiguous OR root. Validate every integration-eligible OR
            // through the shared flattener first so a cyclic graph cannot hide
            // by marking every member as somebody else's child.
            assert(rewritten.entityCount()
                       <= ExecutionParameters::MAX_INSTRUCTION_ENTITIES
                && "prepareIntegrationCore2: entity count exceeds fixed OR-root table");
            bool integrationOrEntity[ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
            bool nestedIntegrationOrEntity[ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
            for (int32_t li = 0; li < rewritten.entityCount(); ++li) {
                if (!equalSpans(rewritten.category(li), StrSpan("or", 2))) continue;

                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(
                    rewritten.signature(li), args, ExecutionParameters::MAX_ARITY);
                if (!allSpansPrefixedWithU(args, argN)) continue;

                integrationOrEntity[li] = true;
                StrSpan validationLeaves[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                (void)disintegrationProcessor.flattenOrLeaves(
                    rewritten, li, validationLeaves,
                    ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
            }

            for (int32_t parent = 0; parent < rewritten.entityCount(); ++parent) {
                if (!integrationOrEntity[parent]) continue;
                for (int32_t ei = 0; ei < rewritten.elemCount(parent); ++ei) {
                    const StrSpan element = rewritten.elemAt(parent, ei);
                    for (int32_t child = 0; child < rewritten.entityCount(); ++child) {
                        if (equalSpans(rewritten.signature(child), element)
                            && equalSpans(rewritten.category(child), StrSpan("or", 2))) {
                            nestedIntegrationOrEntity[child] = true;
                        }
                    }
                }
            }

            // Consumers of an existence variable wait for the element that has
            // the variable as its configured output: they are prepared only
            // once that producer is ground and known, and a ground producer
            // that is not known parks the instruction under it until
            // reviveUnprovedOutputParks prepares it again
            // (D-784).
            bool heldEntity[ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
            {
                ScratchString outputGate;
                if (holdConsumersOfUnprovedOutputs(rewritten, mb, canonicalScope, heldEntity, coreArena, outputGate,
                        /*propertyInputs=*/false)) {
                    assert(continuation
                        && "prepareIntegrationCore2: a ground unproved output in a fresh preparation");
                    implicationSubproofs.parkUnprovedOutput(rewritten, StrSpan(outputGate), mb, validityName);
                }
            }
            // The definition of a compound operator whose value a visible
            // rule computes (D-893) or a known statement already names
            // (D-1044), or, below an
            // open-output compound, whose definition only describes its own
            // open output (D-1046), is not
            // opened: its parts are held, its own key is filed and a fact
            // that names its value fills it.
            {
                RT_SCOPE_HERE("CORE2_COMPUTED_COMPOUND");
                holdDefinitionsOfComputedCompounds(rewritten, mb, canonicalScope, heldEntity,
                    /*closeDescribedOutputs=*/true);
            }

            // The two-marker start (D-586): a
            // fresh preparation of a `marker1` / `marker2` goal, whose two
            // changeables are open under their `pi_lev` names. Each open
            // argument is a path; a path's keys put `marker` on its argument,
            // and its instruction copies carry the path label, the marked goal
            // with `marker1` on that argument.
            StrSpan twoMarkerOpen[2];
            if (!continuation) {
                for (int32_t r = 0; r < replacementN; ++r) {
                    if (equalSpans(replacementMap[r].key, StrSpan("marker1", 7))) twoMarkerOpen[0] = replacementMap[r].value;
                    if (equalSpans(replacementMap[r].key, StrSpan("marker2", 7))) twoMarkerOpen[1] = replacementMap[r].value;
                }
            }
            const bool twoMarkerStart = twoMarkerOpen[0].len > 0 && twoMarkerOpen[1].len > 0;
            const StrReplacement labelSwap[2] = {
                { StrSpan("marker1", 7), StrSpan("marker2", 7) },
                { StrSpan("marker2", 7), StrSpan("marker1", 7) } };
            const ScratchString secondPathLabel = twoMarkerStart
                ? replaceKeysScratch(coreArena, rewritten.markedGoal(), labelSwap, 2) : ScratchString();
            const auto pathLabel = [&](StrSpan marked) -> StrSpan {
                return twoMarkerStart && equalSpans(marked, twoMarkerOpen[1])
                    ? StrSpan(secondPathLabel) : rewritten.markedGoal();
            };

            // File one Case C key: the instruction copy with @p copyPair applied
            // throughout, labelled @p label, under @p keyString at this scope,
            // then wake the parks it can admit. A wildcard key (`pi_` at the
            // other open argument) names no park text, so its own scope and
            // its ancestors are woken by predicate. A preparation split by
            // premise files the copy once per forbidden-set pair
            // (D-579).
            const auto fileIntegrationKey = [&](StrSpan keyString, const StrReplacement& copyPair,
                                                StrSpan label, bool wildcard,
                                                bool relationFallback = false) -> bool {
                RT_SCOPE_HERE("CORE2_FILE_KEY");
                // Where an induction hypothesis has an instance, every key is
                // connected to the induction: at every scope of a weak step
                // block, at an induction scope and below in a strong one
                // (D-583,
                // D-584). A preparation split
                // by premise belongs to a weak install, so no int scope starts
                // from a singleton (D-578).
                assert((splitN == 0 || mb.weakStepBlock)
                    && "prepareIntegrationCore2: a premise split belongs to a weak step block");
                // A copy bound to the second twin premise is connected through
                // the twin partner's predecessor and the partner
                // (D-589).
                assert((splitN <= 1 || mb.twinSecondLevel == 0)
                    && "prepareIntegrationCore2: a twin block files no identical-goal group");
                const int32_t copyLevel = splitN > 0 ? splitSets[0].premiseLevel : rewritten.forbidden.premiseLevel;
                const bool connected = [&] {
                    RT_SCOPE_HERE("CORE2_FILE_CONNECTED");
                    if (admissionMemory.stepKeyRuleBinds(mb, StrSpan(validityName))
                            && !admissionMemory.stepKeyConnected(mb, keyString, StrSpan(validityName), copyLevel)) return false;
                    // Outside the step blocks every key is connected to its goal:
                    // it names a head variable of the goal or a connected value
                    // (D-593).
                    return mb.weakStepBlock || mb.strongStepBlock
                        || admissionMemory.goalKeyConnected(mb, keyString, rewritten.markedGoal(), canonicalScope);
                }();
                if (!connected) return false;
                if (relationFallback)
                    mb.overallHashMemory.hasRelationFallbackIntegrationKey = true;
                // Build the marker-rewritten copy for the admission map. Only
                // a park may carry an empty original goal; an admission key's
                // instruction serves a real one
                // (D-777).
                assert(!rewritten.goal().empty()
                    && "prepareIntegrationCore2: an admission key's instruction serves a non-empty original goal");
                WorkInstruction markedCopy(rewritten.arena);
                markedCopy.setMarkedGoal(label);
                markedCopy.setGoal(rewritten.goal());
                markedCopy.setPathVariables(rewritten.pathVariables());
                markedCopy.forbidden = rewritten.forbidden;
                for (int32_t mi = 0; mi < rewritten.entityCount(); ++mi) {
                    const StrSpan _mSigSpan = rewritten.signature(mi);
                    const ScratchString mSig =
                        replaceKeysScratch(coreArena, _mSigSpan, &copyPair, 1);
                    const int32_t mem = markedCopy.elemMark();
                    const int32_t _mec = rewritten.elemCount(mi);
                    for (int32_t _mj = 0; _mj < _mec; ++_mj) {
                        const StrSpan _me = rewritten.elemAt(mi, _mj);
                        const ScratchString e =
                            replaceKeysScratch(coreArena, _me, &copyPair, 1);
                        markedCopy.addElement(StrSpan(e));
                    }
                    markedCopy.commitEntity(rewritten.category(mi), StrSpan(mSig),
                        rewritten.definedSet(mi), rewritten.arity(mi), mem);
                }

                // Ensure the instruction entry exists (empty payload if
                // new) at this admission key.
                {
                    RT_SCOPE_HERE("CORE2_FILE_ADMISSION");
                    const int64_t admPk = mintTemplateKey(mb.templateInterner,
                        mb.nameMap, keyString, StrSpan(validityName));
                    ScratchArena& admArena = workerGenScratch();
                    // Flatten markedCopy (minting every field in
                    // encodeWorkInstruction order, markedGoal LAST), then file
                    // it into the key's canonical run by binary search: a stored
                    // equal instruction is found in place, a new one is spliced
                    // in at its sorted position.
                    bool filed = false;
                    const auto fileCopy = [&]() {
                        ScratchScope runScope(admArena);
                        int32_t runLen = 0;
                        const int32_t* run = ArenaIntegrationMap::flattenRun(markedCopy, mb.valueInterner, admArena, runLen);
                        if (ArenaIntegrationMap::fileInstruction(mb.overallHashMemory.admissionMapIntegration,
                                admPk, run, runLen, mb.valueInterner, admArena))
                            filed = true;
                    };
                    if (splitN == 0) {
                        fileCopy();
                    } else {
                        for (int32_t s = 0; s < splitN; ++s) {
                            markedCopy.forbidden = splitSets[s];
                            fileCopy();
                        }
                    }
                    if (filed)
                        mb.lbMemory.canonicalUses.integrationDemands.changed(admPk);
                }

                // The catch gate of a weak step block: a key whose witness has
                // a value element installs the element's gate rules at the
                // key's scope, whichever goal it serves; a fired rule permits
                // the index and the value an element of the witness must have
                // (D-880,
                // D-879).
                if (mb.weakStepBlock) {
                    RT_SCOPE_HERE("CORE2_CATCH_GATE");
                    const int32_t catchEntity = admissionMemory.catchExistenceEntity(markedCopy, keyString);
                    if (catchEntity >= 0) {
                        const ScratchString bareCatchKey =
                            gl::DefinitionExpansion::removeUPrefixScratch(coreArena, keyString);
                        const int32_t catchKeyId = mb.templateInterner.encode(StrSpan(bareCatchKey));
                        admissionMemory.forEachCatchGateRule(mb, markedCopy, catchEntity, coreArena,
                            [&](int32_t, const StrSpan* gateKey, int32_t gateKeyN, StrSpan markedArg,
                                StrSpan identity) {
                                const int32_t ruleId = mb.ruleInterner.encode(identity);
                                if (!mb.lbMemory.catchGateKeys.setContains(ruleId, catchKeyId))
                                    mb.lbMemory.catchGateKeys.insertSorted(ruleId, catchKeyId);
                                const RuleOwner owner = packRuleOwner(ruleId, mb.nameMap.encode(StrSpan(validityName)));
                                if (mb.lbMemory.goalDemandInstalls.contains(owner)) return;
                                mb.lbMemory.goalDemandInstalls.mint(owner);
                                hashRuleInstaller.installGoalDemandVariant(mb, gateKey, gateKeyN, markedArg, identity,
                                    StrSpan(validityName), true);
                            });
                    }
                }

                // Track whether this filed integration key carries the wildcard `pi_`
                // so AdmissionMemory::integrationWildcardFiled skips wildcard probes
                // on blocks that filed none.
                {
                    StrSpan bkArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t bkArgN = getArgsSpans(StrSpan(keyString),
                                                        bkArgs, ExecutionParameters::MAX_ARITY);
                    for (int32_t a = 0; a < bkArgN; ++a) {
                        if (equalSpans(bkArgs[a], StrSpan("pi_", 3))) {
                            mb.overallHashMemory.hasWildcardIntegrationKey = true;
                            break;
                        }
                    }
                }

                // New admission key — any prior integration-side
                // rejection keyed at this marker form can now be
                // revived. rejectedMapIntegration keys are bare
                // concrete (no u_ prefix), while keyString here is
                // u_-prefixed (built from le.signature which is in
                // u_ form). Strip u_ before lookup.
                {
                    RT_SCOPE_HERE("CORE2_FILE_WAKES");
                    const ScratchString bareKeyS =
                        gl::DefinitionExpansion::removeUPrefixScratch(coreArena, keyString);
                    if (wildcard)
                        rejectedSourceReplay.wakeWildcardIntegrationParks(mb, StrSpan(bareKeyS), validityName);
                    else
                        rejectedSourceReplay.revisitRejectedIntegration2(StrSpan(bareKeyS), mb, validityName);
                    // The key is visible below its scope too
                    // (D-572): wake
                    // the parks there.
                    rejectedSourceReplay.wakeDescendantIntegrationParks(mb, StrSpan(bareKeyS), validityName);
                }
                return true;
            };

            // 2. Analyze Instructions for Admission/Memory
            bool anyCaseCKeyFiled = false;
            int32_t rootExistenceEntityIdx = -1;
            for (int32_t li = 0; li < rewritten.entityCount(); ++li)
            {
                if (heldEntity[li]) {
                    RT_SCOPE_HERE("CORE2_OUTPUT_HOLD");
                    continue;
                }
                const StrSpan leSignatureSpan = rewritten.signature(li);
                const StrSpan leCategorySpan = rewritten.category(li);
                // leElements: span run into the (stable, read-only) `rewritten`
                // WorkInstruction; the addToHashMemory / makeAdmissionKeys edges
                // materialize std::string / std::vector from these spans (J1
                // ruling — heap only AT those boundaries; findAllUArgs reads the
                // spans directly).
                StrSpan leElements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                int32_t leElemN = 0;
                {
                    const int32_t _ec = rewritten.elemCount(li);
                    assert(_ec <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                        && "prepareIntegrationCore2: element count exceeds MAX_INSTRUCTION_ELEMENTS");
                    for (int32_t _j = 0; _j < _ec; ++_j)
                        leElements[leElemN++] = rewritten.elemAt(li, _j);
                }

                StrSpan sigArgs[ExecutionParameters::MAX_ARITY];
                const int32_t sigArgN = getArgsSpans(leSignatureSpan, sigArgs,
                                                     ExecutionParameters::MAX_ARITY);
                const bool allSigArgsAreU = allSpansPrefixedWithU(sigArgs, sigArgN);

                // Case A: Implication with all u_ args — opened (or found
                // known / already prepared) by openImplicationSubproof. An
                // implication entity has nothing left for Cases OR, B and C
                // unless it was opened, exactly as before the extraction.
                if (equalSpans(leCategorySpan, StrSpan("implication", 11)) && allSigArgsAreU) {
                    // A continuation's candidate: the name its fill wrote for
                    // the marker, `u_` prefixed in the replacement.
                    StrSpan candidate;
                    if (continuation) {
                        for (int32_t r = 0; r < replacementN; ++r) {
                            if (!equalSpans(replacementMap[r].key, StrSpan("marker", 6))) continue;
                            const StrSpan filled = replacementMap[r].value;
                            assert(filled.len > 2 && startsWithSpan(filled, "u_", 2)
                                && "prepareIntegrationCore2: a fill writes the marker u_ prefixed");
                            candidate = StrSpan(filled.ptr + 2, filled.len - 2);
                        }
                    }
                    if (implicationSubproofs.openImplicationSubproofNoDrain(rewritten, li, mb, validityName, rootGoal,
                            continuation, /*primeReductio=*/true, candidate) != ImplicationSubproofOutcome::Opened)
                        continue;
                }

                // Case OR: disjunction with all u_ args — prove by case split.
                // Each disjunct a_k becomes a branch scope where ¬a_j (j != k) are
                // status=0 premises and a_k is the status=2 proof goal. Branch
                // validity carries the self-describing "orint_" marker so any
                // downstream consumer (emission, sibling cleanup) can classify
                // the scope from the NameMap stack alone.
                if (equalSpans(leCategorySpan, StrSpan("or", 2)) && allSigArgsAreU) {
                    if (nestedIntegrationOrEntity[li]) continue;

                    const ScratchString cleanSignatureS =
                        gl::DefinitionExpansion::removeUPrefixScratch(coreArena, leSignatureSpan);
                    // Goal-qualified prep gate on MAIN (Case A's rule; the
                    // branch payloads below carry the same prefix).
                    const ScratchString orGateS = embedGoal
                        ? concatScratch(coreArena,
                            { rootGoal, StrSpan("_subproof_", 10), StrSpan(cleanSignatureS) })
                        : ScratchString();
                    const StrSpan orGate = embedGoal
                        ? StrSpan(orGateS) : StrSpan(cleanSignatureS);

                    {
                        const StatementFlags* orSigRow = lookupStatementFlags(
                            mb.intKnownStatements, mb.nameMap, StrSpan(cleanSignatureS), StrSpan(validityName));
                        if (orSigRow != nullptr) continue;
                    }
                    // An OR is not prepared inside one of its own integration
                    // cases: the case assumes the negations of the other
                    // disjuncts, so a nested case has the enclosing case's goal
                    // again or a goal that is refuted there
                    // (D-918).
                    if (gl::ScopeSyntax::insideIntegrationCaseOf(mb.nameMap, mb.nameMap.lookup(validityName),
                            StrSpan(cleanSignatureS)))
                        continue;
                    if (ImplicationSubproofs::templatePreparedAtScope(canonicalTemplates, mb, orGate,
                            StrSpan(validityName), continuation)) {
                        continue;
                    }
                    const int64_t orGateKey = mintTemplateKey(
                        mb.templateInterner, mb.nameMap, orGate, StrSpan(validityName));
                    mb.integrationPrepared.mint(orGateKey);

                    StrSpan flattenedElements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                    const int32_t flattenedElemN = disintegrationProcessor.flattenOrLeaves(
                        rewritten, li, flattenedElements,
                        ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
                    StrSpan renamedElements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                    const int32_t renamedElemN = integrationBuilder.renamingChain2Scratch(
                        coreArena, flattenedElements, flattenedElemN, mb,
                        renamedElements, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);

                    NameId parentValId = mb.nameMap.encode(validityName);
                    for (int32_t k = 0; k < renamedElemN; ++k) {
                        const StrSpan head = renamedElements[k];
                        if (!mb.primedForContradiction && !embedGoal) {
                            const bool headKnown =
                                equivalenceQueries.elementKnownAtOrAbove(head, parentValId, mb);
                            if (!headKnown
                                && equivalenceQueries.orDisjunctRefutedAt(
                                    this->definitions, head, parentValId, mb)) {
                                continue;
                            }
                        }
                        const ScratchString branchPayloadS = embedGoal
                            ? concatScratch(coreArena,
                                { rootGoal, StrSpan("_subproof_", 10),
                                  StrSpan("orint_", 6), StrSpan(cleanSignatureS),
                                  StrSpan("_(", 2), head, StrSpan(")", 1) })
                            : concatScratch(coreArena,
                                { StrSpan("orint_", 6), StrSpan(cleanSignatureS),
                                  StrSpan("_(", 2), head, StrSpan(")", 1) });
                        NameId branchValId = mb.nameMap.encodePush(parentValId, StrSpan(branchPayloadS));
                        canonicalizer.initializeCanonicalScope(mb, branchValId);
                        // copyFrom onto coreArena (a DIFFERENT arena than NameMap):
                        // nested addExprToMemoryBlock calls below mint NameMap, so a
                        // raw decodeView span would dangle (I-3); the copy survives
                        // every mint and rides below every nested scope's mark.
                        const ScratchString branchValidity = ScratchString::copyFrom(
                            coreArena, mb.nameMap.decodeView(branchValId).ptr,
                            mb.nameMap.decodeView(branchValId).len);

                        // Goal-expansion origin (D-52).
                        // The OR-integration goal `(or<N>)_integration_goal` at the
                        // OR's parent scope is rewritten as K sub-implications
                        // `(!D_others -> D_k)` (one per chosen branch), each at the
                        // SAME parent scope. The sub-implication's premise is the
                        // (left-nested) AND of negated other-disjuncts; its head is
                        // the chosen disjunct. For K=2 (or2): premise = single
                        // negation `!D_other`, no AND wrapper. For K>=3: AND of
                        // negations, left-nested in the same shape that
                        // `expandSignatureForIntegration::and` produces.
                        //
                        // Pre-D-52 the producer emitted a malformed history line:
                        // KEY = bare disjunct `head` at branch validity, ORIGIN =
                        // `expansion for integration ← (or)_integration_goal` at
                        // parent validity. That row was rejected by the verifier
                        // on TWO grounds — (a) namespace mismatch (line.namespace
                        // != right_ns), and (b) bare disjunct is not the structural
                        // expansion of `or<N>` per `_try_expand`. The new emission
                        // fixes both: KEY and ORIGIN both at parent validity, and
                        // LEFT side is a sub-implication shape that the verifier's
                        // extended `_try_expand` accepts as one of K valid OR
                        // expansions. See `docs/agentic_swdd/20_core_concepts/07_or_branching.md`
                        // §3a `_orint_` and `docs/agentic_swdd/40_decisions.md` D-52.
                        if (parameters.trackHistory) {
                            // Build the AND-of-negations premise for branch k.
                            StrSpan negOthers[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                            int32_t negOthersN = 0;
                            for (int32_t j = 0; j < renamedElemN; ++j) {
                                if (j == k) continue;
                                negOthers[negOthersN++] = gl::DefinitionExpansion::negateScratch(coreArena, renamedElements[j]);
                            }
                            StrSpan premise;
                            ScratchString premiseHold;
                            if (negOthersN == 1) {
                                premise = negOthers[0];
                            } else {
                                premiseHold = ScratchString::copyFrom(coreArena,
                                    negOthers[0].ptr, negOthers[0].len);
                                for (int32_t i = 1; i < negOthersN; ++i) {
                                    premiseHold = concatScratch(coreArena,
                                        { StrSpan("(&", 2), StrSpan(premiseHold), negOthers[i], StrSpan(")", 1) });
                                }
                                premise = StrSpan(premiseHold);
                            }
                            // Sub-implication: `(>[]premise(head))` — empty
                            // bound-var list since the orint branch sub-implication
                            // doesn't introduce new quantifiers.
                            const ScratchString subImplS = concatScratch(coreArena,
                                { StrSpan("(>[]", 4), premise, head, StrSpan(")", 1) });
                            const StrSpan subImpl(subImplS);

                            // L3 span-record doors.
                            ScratchArena& ogArena = workerStringScratch();
                            ScratchScope ogScope(ogArena);
                            ImplicationSubproofs::recordExpansionForIntegrationOrigin(mb, parameters, ogArena,
                                subImpl, StrSpan(cleanSignatureS), StrSpan(validityName));
                        }

                        // Assumptions: ¬a_j for every j != k at branch scope, status=0.
                        for (int32_t j = 0; j < renamedElemN; ++j) {
                            if (j == k) continue;

                            ScratchArena& oaArena = workerStringScratch();
                            ScratchScope oaScope(oaArena);

                            const StrSpan negAssumption = gl::DefinitionExpansion::negateScratch(oaArena, renamedElements[j]);

                            OriginDep oaDeps[1];
                            TransientOrigin originAssumption{};
                            if (parameters.trackHistory) {
                                oaDeps[0] = {
                                    ImplicationSubproofs::integrationGoalSpan(oaArena, StrSpan(cleanSignatureS)),
                                    StrSpan(validityName)
                                };
                                originAssumption =
                                    TransientOrigin{ true, OriginTag::orBranchAssumption, oaDeps, 1 };
                                ImplicationSubproofs::recordOriginWithMail(mb, parameters, negAssumption,
                                    StrSpan(branchValidity), OriginTag::orBranchAssumption, oaDeps, 1);
                            }

                            // Stamp with mb.level so the branch seed contributes
                            // its LB's level to downstream combinedLevels; an
                            // empty set here left branch-rooted inferences with
                            // level {0} (from anchor premises), mismatching the
                            // LB level at the equality-substitution gate.
                            const int seedLevels[1] = { mb.level };
                            // The assumption is the premise of the branch's
                            // implication `!D_j -> D_k`: an integration premise
                            // (D-460).
                            LogicalBlockWorkQueue* wq = activeWorkQueueSlot();
                            assert(wq != nullptr
                                && "prepareIntegrationCore2NoDrain: active work queue required");
                            wq->pushAddExpr(&mb, negAssumption, -1, 0, seedLevels, 1,
                                originAssumption, -1, -1, StrSpan(branchValidity), false,
                                /*allowOrDisintegration=*/false, /*integrationPremise=*/true);
                        }

                        // Head as toBeProved at branch scope (status=2).
                        const int headLevels[1] = { mb.level };
                        LogicalBlockWorkQueue* wq = activeWorkQueueSlot();
                        assert(wq != nullptr
                            && "prepareIntegrationCore2NoDrain: active work queue required");
                        wq->pushAddExpr(&mb, head, -1, 2, headLevels, 1,
                            TransientOrigin{}, -1, -1, StrSpan(branchValidity), false);
                    }
                }

                // Case B: Existence or And with all u_ args
                if ((equalSpans(leCategorySpan, StrSpan("existence", 9))
                     || equalSpans(leCategorySpan, StrSpan("and", 3))) && allSigArgsAreU) {

                    const bool isExistence = equalSpans(leCategorySpan, StrSpan("existence", 9));
                    const ScratchString cleanSignatureS =
                        gl::DefinitionExpansion::removeUPrefixScratch(coreArena, leSignatureSpan);
                    const bool alreadyPrepared = ImplicationSubproofs::templatePreparedAtScope(
                        canonicalTemplates, mb, StrSpan(cleanSignatureS), StrSpan(validityName), continuation);
                    if (alreadyPrepared && !isExistence) {
                        continue;
                    }

                    // An entity already known at the scope or an ancestor is
                    // not integrated: its rules could only re-derive it, and
                    // its admission keys would let its existence expansion mint
                    // a second witness beside the one that made it known
                    // (D-746).
                    {
                        const NameId entityScope = mb.nameMap.lookup(validityName);
                        if (entityScope != 0
                            && equivalenceQueries.elementKnownAtOrAbove(StrSpan(cleanSignatureS), entityScope, mb)) {
                            continue;
                        }
                    }

                    // The entity's compiled integration set
                    // (D-503): its one-level rule
                    // — the witness bound, or the occupied form once a marker
                    // replay fixed it — with the owner tokens filled from the
                    // signature positionally (the witness last).
                    const StaticLogicalEntity& integrationEntity = integrationEntityOf(leSignatureSpan,
                        leCategorySpan, StrSpan(cleanSignatureS), mb, validityName);
                    StrSpan owners[ExecutionParameters::MAX_ARITY];
                    int32_t ownerN = 0;
                    for (int32_t a = 0; a < sigArgN; ++a) owners[ownerN++] = sigArgs[a];
                    bool occupied = false;
                    if (isExistence) {
                        StrSpan witness;
                        occupied = occupiedWitness(integrationEntity, leElements, leElemN, witness);
                        if (occupied) {
                            assert(ownerN < ExecutionParameters::MAX_ARITY
                                && "prepareIntegrationCore2: an occupied witness exceeds the owner cap");
                            owners[ownerN++] = witness;
                        }
                    }
                    if (alreadyPrepared && !occupied) {
                        continue;
                    }
                    const StaticIntegrationImpl& oneLevelRecord =
                        integrationEntity.integrationImplications[occupied ? 1 : 0];
                    assert(oneLevelRecord.kind
                            == (occupied ? IntegrationRuleKind::Occupied : IntegrationRuleKind::OneLevel)
                        && "prepareIntegrationCore2: the integration set does not start with the one-level rules");
                    const ScratchString oneLevelU = integrationBuilder.fillIntegrationCompactScratch(coreArena,
                        oneLevelRecord.compact, owners, ownerN);

                    if (alreadyPrepared) {
                        // A later occupied-witness continuation for an already
                        // prepared existence installs its occupied intro compact
                        // unless the universal OneLevel compact or this witness's
                        // Occupied compact already covers the scope
                        // (D-1003).
                        const StaticIntegrationImpl& boundRecord =
                            integrationEntity.integrationImplications[0];
                        const ScratchString boundU = integrationBuilder.fillIntegrationCompactScratch(coreArena,
                            boundRecord.compact, owners, sigArgN);
                        const ScratchString boundClean = gl::DefinitionExpansion::removeUPrefixScratch(
                            coreArena, StrSpan(boundU));
                        if (integrationCompactInstalledAtScope(mb, StrSpan(boundClean), validityName, continuation)) {
                            continue;
                        }
                        const ScratchString oneLevelClean = gl::DefinitionExpansion::removeUPrefixScratch(
                            coreArena, StrSpan(oneLevelU));
                        if (integrationCompactInstalledAtScope(mb, StrSpan(oneLevelClean), validityName, continuation)) {
                            continue;
                        }
                    } else {
                        const int64_t entityGateKey = mintTemplateKey(
                            mb.templateInterner, mb.nameMap, StrSpan(cleanSignatureS), StrSpan(validityName));
                        mb.integrationPrepared.mint(entityGateKey);
                    }

                    if (isExistence)
                    {
                        const int32_t chainCount = mb.overallHashMemory.originals.count();
                        const Memory* storeBlock = (theoremStoreMode() == 1 && mb.theoremStore != nullptr)
                            ? mb.theoremStore->storeBlock(*mb.theoremStoreStream) : nullptr;
                        const int32_t storeEnd = storeBlock != nullptr
                            ? mb.theoremStore->chainEndOfSegment(*mb.theoremStoreStream, mb.theoremStoreCursor) : 0;
                        const auto feedChain = [&](const Memory& src, int32_t chainId, StrSpan markedElem) {
                            StrSpan implRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
                            const int32_t implN = decodeOriginalChain(src, chainId, implRun,
                                ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1);
                            admissionMemory.makeAdmissionKeys(implRun, implN, markedElem,
                                mb.overallHashMemory, validityName, mb);
                        };
                        RT_SCOPE_HERE("CORE2_CASEB_CHAINS");
                        for (int32_t ei = 0; ei < leElemN; ++ei) {
                            const ScratchString markedElemS = makeMarkedExprLambda(leElements[ei]);
                            for (int32_t ci = 1; ci <= chainCount; ++ci)
                                feedChain(mb, ci, StrSpan(markedElemS));
                            // The theorem store's chains the block has
                            // received, after its own, decoded through the
                            // store's interner (D-663).
                            for (int32_t sc = 1; storeBlock != nullptr && sc <= storeEnd; ++sc) {
                                if (!mb.theoremStore->cumulativeSide(mb).allowsOwners(
                                        storeBlock->overallHashMemory.originals, sc)) continue;
                                feedChain(*storeBlock, sc, StrSpan(markedElemS));
                            }
                        }
                    }

                    const OriginTag instrTag = !isExistence
                        ? OriginTag::reformulationForIntegrationAnd
                        : (occupied ? OriginTag::reformulationForIntegrationBracket
                                    : OriginTag::reformulationForIntegrationBound);

                    // History: the expansion-for-integration row (KEY
                    // expandedSignature + goal, antecedent cleanSignature +
                    // goal), which the compact cites. Both spans ride
                    // coreArena; the doors mint into originInterner (I-3).
                    OriginDep compactDeps[1];
                    int32_t compactDepN = 0;
                    if (parameters.trackHistory)
                    {
                        ScratchString expandedSignatureS;
                        bool hasPiBoundVars = false;
                        if (isExistence)
                        {
                            expandedSignatureS = integrationBuilder.expandSignatureForIntegrationScratch(coreArena, StrSpan("existence", 9), leElements, leElemN, StrSpan(cleanSignatureS), &hasPiBoundVars);
                            assert(hasPiBoundVars == !occupied
                                && "prepareIntegrationCore2: the witness is bound exactly when it is not fixed");
                        }
                        if (!isExistence)
                        {
                            expandedSignatureS = integrationBuilder.expandSignatureForIntegrationScratch(coreArena, StrSpan("and", 3), leElements, leElemN, StrSpan(cleanSignatureS));
                        }
                        const StrSpan vSpan(validityName);
                        const StrSpan expGoalSpan = ImplicationSubproofs::recordExpansionForIntegrationOrigin(
                            mb, parameters, coreArena, StrSpan(expandedSignatureS), StrSpan(cleanSignatureS), vSpan);
                        compactDeps[0] = OriginDep{ expGoalSpan, vSpan };
                        compactDepN = 1;
                    }
                    {
                        StrSpan oneLevelPremises[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                        int32_t oneLevelPremiseN = 0;
                        StrSpan oneLevelHead;
                        compactRuleProcessor.installIntegrationCompactNoDrain(mb, StrSpan(oneLevelU), validityName,
                            rewritten.goal(), instrTag, compactDeps, compactDepN, coreArena, oneLevelPremises,
                            ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, oneLevelPremiseN, oneLevelHead);
                    }

                    // The root family — only for the ROOT integration goal (the
                    // expression handed to prepareIntegration): its u_-stripped
                    // signature is the instruction's marked goal. Nested
                    // entities never match (D-352). A marker replay matches
                    // for a goal without a changeable argument, whose marked
                    // goal is its own text: its witness is fixed then, and
                    // the fresh preparation has installed the family
                    // (D-924).
                    if (equalSpans(StrSpan(cleanSignatureS), rewritten.markedGoal())) {
                        assert((continuation || !occupied)
                            && "prepareIntegrationCore2: a fresh root integration goal with its witness fixed");
                        if (isExistence) rootExistenceEntityIdx = li;
                        if (!occupied) {
                            installRootIntegrationFamily(integrationEntity, owners, ownerN,
                                StrSpan(gl::DefinitionExpansion::removeUPrefixScratch(coreArena, StrSpan(oneLevelU))),
                                StrSpan(cleanSignatureS), mb, validityName, rewritten.goal(), coreArena);
                        }
                    }
                }

                // Case C: Marker Logic (Admission)

                // C1. Check Signature (Only for "atomic")
                //if (le.category == "atomic")
                {
                    {
                        const StrSpan mgSpan = rewritten.markedGoal();
                        if (equalSpans(extractExpressionUniversalSpan(leSignatureSpan),
                                       extractExpressionUniversalSpan(mgSpan)))
                        {
                            continue;
                        }
                    }

                    StrSpan sArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t sArgN = getArgsSpans(leSignatureSpan, sArgs,
                                                       ExecutionParameters::MAX_ARITY);
                    StrSpan nonUArg;
                    int countNonU = 0;

                    for (int32_t a = 0; a < sArgN; ++a) {
                        if (!(sArgs[a].len >= 2 && sArgs[a].ptr[0] == 'u' && sArgs[a].ptr[1] == '_')) {
                            nonUArg = sArgs[a];
                            countNonU++;
                        }
                    }

                    const StrSpan coreU = extractExpressionUniversalSpan(leSignatureSpan);
                    // Two-input predicates without outputs remain constituents
                    // but cannot key replay, except positive equality.
                    const bool keyEligible = admissionPolicy.isIntegrationInstructionKeyEligibleForBlock(
                        leSignatureSpan, mb, rejectedSourceReplay.batchAnchorName())
                        && this->definitions.staticImage().isConfigured(coreU);
                    // An element of an existence the block already knows files
                    // no key: the key could only revive that existence's parked
                    // expansion and mint a second witness beside the one that
                    // made it known (D-746).
                    if (keyEligible && countNonU == 1
                        && !partOfKnownExistence(rewritten, li, mb, validityName, coreArena))
                    {
                        const StrReplacement markerPair[1] = { { nonUArg, StrSpan("marker", 6) } };
                        const ScratchString keyStringS =
                            replaceKeysScratch(coreArena, leSignatureSpan, markerPair, 1);
                        if (fileIntegrationKey(StrSpan(keyStringS), markerPair[0], pathLabel(nonUArg), false))
                            anyCaseCKeyFiled = true;
                    }
                    // A part holding both open arguments of the two-marker
                    // start keys both paths: the path's argument becomes
                    // `marker`, the other one the wildcard `pi_`. The copy
                    // keeps the other argument open, to be filled after the
                    // marker (D-586).
                    else if (keyEligible && twoMarkerStart && countNonU == 2) {
                        bool both[2] = { false, false };
                        for (int32_t a = 0; a < sArgN; ++a)
                            for (int32_t p = 0; p < 2; ++p)
                                if (equalSpans(sArgs[a], twoMarkerOpen[p])) both[p] = true;
                        if (both[0] && both[1]) {
                            for (int32_t p = 0; p < 2; ++p) {
                                const StrReplacement keyPairs[2] = {
                                    { twoMarkerOpen[p], StrSpan("marker", 6) },
                                    { twoMarkerOpen[1 - p], StrSpan("pi_", 3) } };
                                const ScratchString keyStringS =
                                    replaceKeysScratch(coreArena, leSignatureSpan, keyPairs, 2);
                                if (fileIntegrationKey(StrSpan(keyStringS), keyPairs[0], pathLabel(twoMarkerOpen[p]), true))
                                    anyCaseCKeyFiled = true;
                            }
                        }
                    }

                }
            }

            // Keyless root-existence relation fallback
            // (`D-1149`): when a fresh
            // ground root existence goal filed zero Case C keys,
            // file its eligible direct 2-input 0-output non-atomic relation
            // conjuncts so derived relation witnesses wake the continuation.
            if (!continuation && !twoMarkerStart && !anyCaseCKeyFiled && rootExistenceEntityIdx >= 0) {
                const int32_t directElemN = rewritten.elemCount(rootExistenceEntityIdx);
                for (int32_t ei = 0; ei < directElemN; ++ei) {
                    const StrSpan elemSpan = rewritten.elemAt(rootExistenceEntityIdx, ei);
                    if (!admissionPolicy.isRelationFallbackIntegrationKeyEligible(elemSpan)) continue;
                    if (equalSpans(extractExpressionUniversalSpan(elemSpan),
                                   extractExpressionUniversalSpan(rewritten.markedGoal()))) {
                        continue;
                    }
                    int32_t elemEntityIdx = -1;
                    for (int32_t ej = 0; ej < rewritten.entityCount(); ++ej) {
                        if (equalSpans(rewritten.signature(ej), elemSpan)) {
                            elemEntityIdx = ej;
                            break;
                        }
                    }
                    if (elemEntityIdx >= 0
                        && (heldEntity[elemEntityIdx]
                            || partOfKnownExistence(rewritten, elemEntityIdx, mb, validityName, coreArena))) {
                        continue;
                    }
                    StrSpan elemArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t elemArgN = getArgsSpans(elemSpan, elemArgs, ExecutionParameters::MAX_ARITY);
                    StrSpan nonUArg;
                    int32_t countNonU = 0;
                    for (int32_t a = 0; a < elemArgN; ++a) {
                        if (!(elemArgs[a].len >= 2 && elemArgs[a].ptr[0] == 'u' && elemArgs[a].ptr[1] == '_')) {
                            nonUArg = elemArgs[a];
                            ++countNonU;
                        }
                    }
                    if (countNonU != 1) continue;
                    const StrReplacement markerPair[1] = { { nonUArg, StrSpan("marker", 6) } };
                    const ScratchString keyStringS =
                        replaceKeysScratch(coreArena, elemSpan, markerPair, 1);
                    (void)fileIntegrationKey(StrSpan(keyStringS), markerPair[0], pathLabel(nonUArg), false,
                        /*relationFallback=*/true);
                }
            }
        }

/// @brief Whether a statement known at the scope or an ancestor already names
///        the value of a marked compound premise, so that a demand starts no
///        construction of it
///        (D-1041).
///
/// @details
/// The premise is @p markedExpression, a marked integration goal that a
/// demand is about to prepare (`markedCompoundPremiseConstruction` asks
/// this first): a rule's premise-completion demand at its
/// install (`AdmissionMemory::updateAdmissionMap`, an element with one unbound
/// argument) or the derived demand of a recursion-owned chain
/// (`AdmissionMemory::updateAdmissionMapRecursion`). It is settled when it is
/// a positive compound operator with `marker` at its output and nowhere else
/// (`AdmissionPolicy::marksCompoundOutput`), every other argument a block name
/// (neither a `u_` rule variable nor a marker), and when
/// `knownVersionSettlesMarkedPremise` holds for it at @p validityName with
/// every argument but the marker fixed (the sorted-unique run a fired marker
/// stages): the output is uniquely definable, and a statement known at the
/// scope or at an ancestor of it has the same operator and, at every other
/// position, an argument equal to the premise's by equivalence class at the
/// scope. A function's value at known arguments offers no choice, and that
/// statement names it, so a construction through the operator's definition
/// could only rebuild it.
///
/// Not settled: an expression without a marker (a ground compound to be
/// proved), a marker at another slot or a second marker, a negated
/// expression, an atomic expression or a relation, an argument that is a `u_`
/// rule variable or a marker, an output that is not uniquely definable, and a
/// value that no statement at the scope or an ancestor names.
///
/// The answer is the state at the call, so a caller asks where the
/// preparation is executed. The deferred preparations of fired markers
/// (`AdmissionMemory::drainDeferredIntegrationPreps`) are already skipped by
/// the wider check of D-568 when they are drained.
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a stable buffer).
/// @param validityName     The scope of the demand, registered in the
///                         block's name map.
/// @return True iff a known statement names the premise's value.
/// @invariant Allocates nothing on the heap and mints nothing into the name
///            map; like `knownVersionSettlesMarkedPremise`, it synchronizes
///            only the derived statement index and the canonical view of a
///            scope seen for the first time.
/// @see knownVersionSettlesMarkedPremise, markedUniqueCompoundOutput,
///      markedCompoundPremiseConstruction, statementNamesCompound (the same
///      question for an instruction part in `u_` form,
///      D-1044) — the callers.
inline bool IntegrationProcessor::markedCompoundPremiseIsSettled(Memory& mb, StrSpan markedExpression,
            StrSpan validityName) {
            StrSpan fixed[ExecutionParameters::MAX_ARITY];
            int32_t fixedN = 0;
            if (!markedUniqueCompoundOutput(markedExpression, fixed, fixedN)) return false;
            return knownVersionSettlesMarkedPremise(markedExpression, fixed, fixedN, mb, validityName);
        }

/// @brief Whether a marked expression is a compound operator with `marker` at
///        its uniquely definable output and every other argument a block
///        name, and its fixed arguments
///        (D-1041).
///
/// @details
/// The shape whose value a known statement or a parked law can supply: a
/// positive compound operator with `marker` at its output and nowhere else
/// (`AdmissionPolicy::marksCompoundOutput`), an output slot the core's
/// configuration lists as uniquely definable
/// (`AdmissionPolicy::uniqueOutputCompoundOperator`), and every other argument a
/// block name, neither a `u_` rule variable nor a marker (`marker1`,
/// `marker2`). For such an expression every argument but the marker is
/// written to @p fixedSorted, sorted unique under `compareSpans`: the fixed
/// run a fired marker stages (`FiringRecord::markerArgsSorted`).
///
/// @param markedExpression The marked expression (span over a stable buffer).
/// @param fixedSorted      Caller array of `ExecutionParameters::MAX_ARITY`
///                         spans; receives the fixed run (spans into
///                         @p markedExpression) when the shape holds.
/// @param fixedN           Receives the run's length when the shape holds.
/// @return True iff the expression has the shape.
/// @invariant Pure: reads the compiled definitions only, mints nothing,
///            allocates nothing on the heap.
/// @see markedCompoundPremiseIsSettled, markedCompoundPremiseConstruction —
///      the callers; AdmissionPolicy::marksCompoundOutput.
inline bool IntegrationProcessor::markedUniqueCompoundOutput(StrSpan markedExpression, StrSpan* fixedSorted,
            int32_t& fixedN) const {
            if (!admissionPolicy.marksCompoundOutput(markedExpression)) return false;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            int32_t argN = 0;
            int outIdx = -1;
            if (admissionPolicy.uniqueOutputCompoundOperator(markedExpression, args, argN, outIdx) == nullptr)
                return false;
            int32_t n = 0;
            for (int32_t a = 0; a < argN; ++a) {
                if (equalSpans(args[a], StrSpan("marker", 6))) continue;
                if (startsWithSpan(args[a], "u_", 2)
                    || equalSpans(args[a], StrSpan("marker1", 7))
                    || equalSpans(args[a], StrSpan("marker2", 7))) return false;
                int32_t at = n;
                while (at > 0 && compareSpans(args[a], fixedSorted[at - 1]) < 0) --at;
                if (at > 0 && equalSpans(args[a], fixedSorted[at - 1])) continue;
                for (int32_t k = n; k > at; --k) fixedSorted[k] = fixedSorted[k - 1];
                fixedSorted[at] = args[a];
                ++n;
            }
            fixedN = n;
            return true;
        }

/// @brief Whether an induction step block proves its head also by the
///        step-head reductio.
///
/// @details
/// True only when every condition holds: the batch tries the negated head
/// (`try_contradiction_negated_head`); it is no compressor batch (a
/// compressor node proves directly, D-695); @p mb is a weak or strong step
/// block; @p head is a positive compact (starts with `(`); and its core
/// compiles to an entity of category `existence`, read as
/// `negatedCompoundTakesReductio` reads it. A named definition whose body is
/// an existence compiles to category `existence` under its own name, as a
/// numbered `existence<N>` does. Then the block assumes the negated head in
/// a scope of its own (`ImplicationSubproofs::prepareStepHeadContradiction`,
/// D-1014).
///
/// @param head The step block's head, exactly as its goal is seeded (span
///             over a stable buffer).
/// @param mb   The block.
/// @return True when the block takes the step-head reductio.
/// @invariant Pure; allocates and mints nothing.
/// @see ImplicationSubproofs::prepareStepHeadContradiction,
///      ProofGridBuilder::recordTheoremSeeding, negatedCompoundTakesReductio.
inline bool IntegrationProcessor::stepHeadTakesReductio(StrSpan head, const Memory& mb) const {
            if (!parameters.try_contradiction_negated_head || parameters.compressor_mode) return false;
            if (!mb.weakStepBlock && !mb.strongStepBlock) return false;
            if (head.len < 2 || head.ptr[0] != '(') return false;
            const StaticLogicalEntity* headLe = this->definitions.staticImage().compiledEntity(
                extractExpressionUniversalSpan(head));
            return headLe != nullptr && headLe->category == EntityCategory::Existence;
        }

/// @brief Prepare one fully bound compound premise of an induction
///        hypothesis; the reductio of a negated premise waits for the
///        hypothesis's positive premises.
///
/// @details
/// The two routes that prepare a fully bound premise of a recursion-owned
/// rule (the install of `AdmissionMemory::updateAdmissionMap` and the
/// re-keyed chain of `AdmissionMemory::updateAdmissionMapRecursion`, I-294)
/// call this instead of `prepareIntegration`. A premise the intercept proves
/// by a reductio (`negatedCompoundTakesReductio`) at a scope that is no
/// integration trial is gated: the gates are the chain's positive elements
/// (no leading `!`) whose every argument is in @p remainingArgs, the
/// premise itself excluded; while one of them is not known at the scope or
/// an ancestor, the reductio parks under it
/// (`ImplicationSubproofs::deferPremiseReductio`) and opens when the
/// arrival drain finds every gate known. A hypothesis fires only when all
/// its premises hold, so a reductio opened before its positive premises
/// hold derives for a rule that cannot fire yet
/// (I-326). Every other premise,
/// and a reductio whose gates are all known, takes `prepareIntegration` as
/// before. Positive premises with an unbound argument are no gates: no
/// single instance of them can be known.
///
/// In a step block with a live step-head scope
/// (`Memory::stepHeadContradictionScope`, not queued for the wipe and not
/// filtered), a reductio premise prepared at `main` is prepared once more at
/// the step-head scope with the same gates: it parks there under its first
/// unknown gate (`ImplicationSubproofs::deferPremiseReductio`), or, with
/// every gate known, opens its reductio scope under the step-head scope
/// (`ImplicationSubproofs::prepareNegatedCompoundContradiction`). Inside the
/// step-head scope the hypothesis is demanded as at `main`
/// (D-1014). Positive premises and the joint-match
/// parking are prepared at `main` only.
///
/// @param element       The fully bound premise (span over a stable buffer).
/// @param chain         The rule's premise chain, @p element among them.
/// @param chainN        Its length.
/// @param remainingArgs The chain's bound arguments, sorted strictly
///                      unique under `compareSpans`.
/// @param remN          Their number.
/// @param mb            The owning LB.
/// @param validityName  The preparing scope.
/// @return Nothing.
/// @see prepareIntegration, ImplicationSubproofs::deferPremiseReductio.
inline void IntegrationProcessor::prepareHypothesisPremise(StrSpan element, const StrSpan* chain,
            int32_t chainN, const StrSpan* remainingArgs, int32_t remN, Memory& mb,
            StrSpan validityName) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            prepareHypothesisPremiseNoDrain(element, chain, chainN, remainingArgs, remN, mb, validityName);
            drainWorkQueue(workQueue);
        }

/// @brief Tier-2 inner twin of @ref prepareHypothesisPremise sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Defers gated negated/positive premises when required or forwards directly to `prepareIntegrationNoDrain` without creating a top-level work queue.
/// @param element       Fully bound premise element text.
/// @param chain         Full admission key chain spans.
/// @param chainN        Length of @p chain.
/// @param remainingArgs Sorted-unique fixed argument spans.
/// @param remN          Length of @p remainingArgs.
/// @param mb            Owning logic block.
/// @param validityName  Preparing scope spelling.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see prepareHypothesisPremise, prepareIntegrationNoDrain, StatementMemory::drainWorkQueue.
inline void IntegrationProcessor::prepareHypothesisPremiseNoDrain(StrSpan element, const StrSpan* chain,
            int32_t chainN, const StrSpan* remainingArgs, int32_t remN, Memory& mb,
            StrSpan validityName) {
            const NameId scope = mb.nameMap.lookup(validityName);
            const bool trial = scope != 0
                && gl::ScopeSyntax::atOrBelowRestrictedScope(mb.nameMap, scope);
            if (!trial && negatedCompoundTakesReductio(element)) {
                StrSpan gates[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                int32_t gateN = 0;
                for (int32_t i = 0; i < chainN; ++i) {
                    const StrSpan candidate = chain[i];
                    if (equalSpans(candidate, element)) continue;
                    if (candidate.len > 0 && candidate.ptr[0] == '!') continue;
                    StrSpan args[ExecutionParameters::MAX_ARITY];
                    const int32_t argN = getArgsSpans(candidate, args, ExecutionParameters::MAX_ARITY);
                    bool bound = true;
                    for (int32_t a = 0; a < argN && bound; ++a)
                        bound = spanSetContains(remainingArgs, remN, args[a]);
                    if (!bound) continue;
                    assert(gateN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                        && "prepareHypothesisPremise: more gates than chain elements");
                    gates[gateN++] = candidate;
                }
                if (!implicationSubproofs.deferPremiseReductio(element, gates, gateN, mb, validityName))
                    prepareIntegrationNoDrain(element, remainingArgs, remN, mb, validityName, StrSpan());
                // Inside the step-head scope the hypothesis is demanded as at
                // main: the same reductio, with the same gates, under that
                // scope (D-1014).
                const NameId stepHead = mb.stepHeadContradictionScope;
                if (scope == NameMap::MAIN_ID && stepHead != 0
                    && !mb.pendingWipeScopes.contains(stepHead)
                    && !mb.intValidityNamesToFilter.contains(stepHead)) {
                    ScratchArena& strings = workerStringScratch();
                    ScratchScope stepHeadFrame(strings);
                    // copyFrom (I-3): both calls below mint into the NameMap.
                    const StrSpan stepHeadView = mb.nameMap.decodeView(stepHead);
                    const ScratchString stepHeadName =
                        ScratchString::copyFrom(strings, stepHeadView.ptr, stepHeadView.len);
                    if (!implicationSubproofs.deferPremiseReductio(element, gates, gateN, mb,
                            StrSpan(stepHeadName)))
                        prepareIntegrationNoDrain(element, remainingArgs, remN, mb,
                            StrSpan(stepHeadName), StrSpan());
                }
                return;
            }
            // A positive premise waits for a joint instance of the
            // hypothesis's other premises (D-730).
            if (!trial && element.len > 0 && element.ptr[0] == '('
                && deferHypothesisPremiseForJointMatch(element, chain, chainN, remainingArgs, remN, mb,
                       validityName))
                return;
            prepareIntegrationNoDrain(element, remainingArgs, remN, mb, validityName, StrSpan());
        }

/// @brief Park a positive fully bound premise of an induction hypothesis
///        until the hypothesis's other premises have a joint instance.
///
/// @details
/// D-730,
/// the positive twin of D-552: a hypothesis fires only when all its premises
/// hold, so a premise's subproof opened before the other premises can hold
/// together works for a rule that cannot fire. The other premises are the
/// chain's positive elements other than @p element that are not themselves
/// fully bound compound premises (those wait for their own preparation, so
/// two of them never wait on each other); negated elements follow D-552.
/// Their arguments in @p remainingArgs are fixed, the rest are variables
/// (`premisesJointlyKnownByCandidates`). Without a joint instance at @p validityName the
/// premise parks in `rejectedMapSubproof` under its own text with those
/// premises (category `kJointParkCategory`); `reviveJointParkedPremises`
/// prepares it once a joint instance exists, and the premise's own arrival
/// retires the park (it needs no preparation then).
///
/// @param element       The positive fully bound premise.
/// @param chain         The hypothesis chain, @p element among them.
/// @param chainN        Its length.
/// @param remainingArgs The chain's bound arguments, sorted strictly unique.
/// @param remN          Their number.
/// @param mb            The owning block.
/// @param validityName  The preparing scope; one not registered yet parks
///                      nothing.
/// @return True when the premise parked; false when it is to be prepared now.
/// @invariant Mints only the park key and its record.
/// @see prepareHypothesisPremise, premisesJointlyKnownByCandidates, reviveJointParkedPremises.
inline bool IntegrationProcessor::deferHypothesisPremiseForJointMatch(StrSpan element, const StrSpan* chain,
            int32_t chainN, const StrSpan* remainingArgs, int32_t remN, Memory& mb, StrSpan validityName) {
            // A scope not registered yet holds no statement and no park; the
            // premise is prepared at once there, as prepareHypothesisPremise
            // did before (it accepts such a scope).
            const NameId scope = mb.nameMap.lookup(validityName);
            if (scope == 0) return false;
            ScratchArena& strings = workerStringScratch();
            ScratchScope textFrame(strings);
            // The other premises with their bound arguments written u_<name>.
            ScratchString others[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            StrSpan otherSpans[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t otherN = 0;
            for (int32_t i = 0; i < chainN; ++i) {
                const StrSpan candidate = chain[i];
                if (equalSpans(candidate, element) || candidate.len == 0 || candidate.ptr[0] == '!') continue;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(candidate, args, ExecutionParameters::MAX_ARITY);
                bool fullyBound = true;
                for (int32_t a = 0; a < argN && fullyBound; ++a)
                    fullyBound = spanSetContains(remainingArgs, remN, args[a]);
                const StaticLogicalEntity* entity = this->definitions.staticImage().compiledEntity(extractExpressionSpan(candidate));
                if (fullyBound && entity != nullptr && entity->category != EntityCategory::Atomic) continue;
                StrReplacement fix[ExecutionParameters::MAX_ARITY];
                int32_t fixN = 0;
                for (int32_t a = 0; a < argN; ++a) {
                    if (!spanSetContains(remainingArgs, remN, args[a]) || startsWithSpan(args[a], "u_", 2)) continue;
                    bool seen = false;
                    for (int32_t f = 0; f < fixN && !seen; ++f) seen = equalSpans(fix[f].key, args[a]);
                    if (!seen)
                        fix[fixN++] = { args[a],
                            StrSpan(concatScratch(strings, { StrSpan("u_", 2), args[a] })) };
                }
                assert(otherN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                    && "deferHypothesisPremiseForJointMatch: more premises than a key holds");
                others[otherN] = replaceKeysScratch(strings, candidate, fix, fixN);
                otherSpans[otherN] = StrSpan(others[otherN]);
                ++otherN;
            }
            if (otherN == 0 || premisesJointlyAvailable(otherSpans, otherN, mb, scope)) return false;
            parkJointPremise(mb, scope, validityName, element, otherSpans, otherN);
            return true;
        }

/// @brief Iterate each active `rejectedMapSubproof` park key with category rewriting onto scratch.
/// @details Snapshots existing keys on worker general scratch, skips removed keys, opens per-key arena and string scopes, and invokes @p visit with `(key, arena, strings, rewriteCategory)`. Calling `rewriteCategory(onRecord, outScope)` strips matching @p categoryCstr records approved by @p onRecord and copies `key.validity` onto @p strings into @p outScope.
/// @tparam Visit Callable receiving `(StatementKey, ScratchArena&, ScratchArena&, rewriteCategory)`.
/// @param mb           Owning logic block holding `rejectedMapSubproof`.
/// @param categoryCstr Null-terminated park category tag (non-null).
/// @param visit        Per-key callback executed before any subsequent preparation mints.
/// @return Nothing.
/// @invariant Heap-free; copies scope names before callbacks mutate block interners.
/// @see IntegrationProcessor::reviveJointParkedPremises, IntegrationProcessor::reviveUnprovedOutputParks.
template<class Visit>
inline void forEachSubproofParkKey(Memory& mb, const char* categoryCstr, Visit&& visit) {
    assert(categoryCstr != nullptr && categoryCstr[0] != '\0'
        && "forEachSubproofParkKey: category must be non-empty");
    auto& parks = mb.overallHashMemory.rejectedMapSubproof;
    const int32_t keyN = parks.count();
    if (keyN == 0) return;
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(arena), textFrame(strings);
    const StrSpan category(categoryCstr, static_cast<int32_t>(std::strlen(categoryCstr)));
    DirtyState dirty = DirtyState::Clean;
    PagedVector<int64_t> keys(&arena, &dirty);
    for (int32_t id = 1; id <= keyN; ++id) keys.push_back(parks.keyAt(id));
    for (int32_t i = 0; i < keys.size(); ++i) {
        const int64_t parkKey = keys[i];
        if (parks.lookup(parkKey) == 0) continue;
        ScratchScope keyArenaFrame(arena), keyFrame(strings);
        const StatementKey key = Codec<StatementKey>::decode(parkKey);
        const auto rewriteCategory = [&](auto&& onRecord, ScratchString& outScope) {
            if (ImplicationSubproofs::rewriteIntegrationMapKey(parks, parkKey, arena, mb.valueInterner,
                    /*preserveValues=*/false,
                    [&](const ArenaIntegrationMap&, int32_t, const WorkInstruction& record) {
                        if (!equalSpans(record.category(0), category)) return true;
                        return onRecord(record);
                    },
                    [](int32_t) { return true; }) == 0)
                return false;
            const StrSpan scopeView = mb.nameMap.decodeView(key.validity);
            assert(scopeView.len > 0 && "forEachSubproofParkKey: key validity must be registered");
            outScope = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
            return true;
        };
        visit(key, arena, strings, rewriteCategory);
    }
}

/// @brief Prepare the parked hypothesis premises whose other premises now
///        have a joint instance.
///
/// @details
/// D-730.
/// Once per burst, in phase 3 (`Prover::performElemPhase3`), every park key
/// of `rejectedMapSubproof` holding a record of category `kJointParkCategory`
/// is visited in key order: a record whose stored premises have a joint
/// instance at the key's scope (`premisesJointlyKnownByCandidates`) leaves the park and
/// its premise is prepared (`prepareIntegration`, the premise's own
/// arguments as its bound arguments); every other record of the key stays.
///
/// @param mb The owning block.
/// @return Nothing.
/// @invariant Heap-free (the slot's scratch arenas); copies every text before
///            a preparation mints (I-3).
/// @see deferHypothesisPremiseForJointMatch, premisesJointlyKnownByCandidates.
inline void IntegrationProcessor::reviveJointParkedPremises(Memory& mb) {
    forEachSubproofParkKey(mb, ImplicationSubproofs::kJointParkCategory,
        [&](StatementKey key, ScratchArena& arena, ScratchArena& strings, auto&& rewriteCategory) {
            DirtyState dirty = DirtyState::Clean;
            PagedVector<ScratchString> ready(&arena, &dirty);
            PagedVector<ScratchString> readyGoal(&arena, &dirty);
            ScratchString scope;
            if (!rewriteCategory([&](const WorkInstruction& record) {
                    const ScratchString bare =
                        gl::DefinitionExpansion::removeUPrefixScratch(strings, record.signature(0));
                    const NameId bareId = mb.nameMap.lookup(StrSpan(bare));
                    if (bareId != 0 && StatementKnowledge::ancestorKnown(mb, bareId, key.validity, true))
                        return false;
                    StrSpan premises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    const int32_t premiseN = record.elemCount(0);
                    assert(premiseN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                        && "reviveJointParkedPremises: a park with more premises than a key holds");
                    for (int32_t p = 0; p < premiseN; ++p) premises[p] = record.elemAt(0, p);
                    const bool available = [&] {
                        RT_SCOPE_HERE("REVIVE_JOINT_AVAILABLE");
                        return premisesJointlyAvailable(premises, premiseN, mb, key.validity);
                    }();
                    if (available) {
                        const StrSpan premise = record.signature(0);
                        const StrSpan goal = record.markedGoal();
                        readyGoal.push_back(goal.len > 0
                            ? ScratchString::copyFrom(strings, goal.ptr, goal.len) : ScratchString());
                        ready.push_back(ScratchString::copyFrom(strings, premise.ptr, premise.len));
                        return false;
                    }
                    return true;
                }, scope))
                return;
            for (int32_t r = 0; r < ready.size(); ++r) {
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(StrSpan(ready[r]), args, ExecutionParameters::MAX_ARITY);
                const int32_t uniqueN = sortUniqueSpans(args, argN);
                prepareIntegration(StrSpan(ready[r]), args, uniqueN, mb, StrSpan(scope),
                    readyGoal[r].size() > 0 ? StrSpan(readyGoal[r]) : StrSpan());
            }
        });
}

/// @brief Prepare again the parked instructions whose operator output is
///        now known (D-784).
///
/// @details
/// Once per burst, in phase 3 (`Prover::performElemPhase3`), beside
/// `reviveJointParkedPremises`: every park key of `rejectedMapSubproof`
/// holding records of category `ImplicationSubproofs::kOutputParkCategory`
/// is visited in key order. When the key's gate (the canonical producer
/// text) is known at the key's scope (`elementKnownAtOrAbove`), those
/// records leave the park, the key's other records stay, and each stored
/// instruction (entities after the record's entity 0, with its marked
/// goal, path list and forbidden sets) is prepared again as a continuation
/// at the key's scope (`prepareIntegrationCore2`); its consumers now pass
/// `holdConsumersOfUnprovedOutputs`. Records under a gate that is not known
/// stay.
///
/// @param mb The owning block.
/// @return Nothing.
/// @invariant Heap-free (the slot's scratch arenas); copies the scope name
///            before a preparation mints (I-3).
/// @see ImplicationSubproofs::parkUnprovedOutput, holdConsumersOfUnprovedOutputs,
///      reviveJointParkedPremises.
inline void IntegrationProcessor::reviveUnprovedOutputParks(Memory& mb) {
    forEachSubproofParkKey(mb, ImplicationSubproofs::kOutputParkCategory,
        [&](StatementKey key, ScratchArena& arena, ScratchArena& strings, auto&& rewriteCategory) {
            ArenaIntegrationMap readyMap(&arena, &mb.valueInterner);
            ScratchString scope;
            int8_t gateState = -1;
            if (!rewriteCategory([&](const WorkInstruction& record) {
                    if (gateState < 0) {
                        const StrSpan gateView = mb.templateInterner.decodeView(key.orig);
                        const ScratchString gate = ScratchString::copyFrom(strings, gateView.ptr, gateView.len);
                        gateState = equivalenceQueries.elementKnownAtOrAbove(StrSpan(gate), key.validity, mb) ? 1 : 0;
                    }
                    if (gateState == 0) return true;
                    readyMap.findOrEmplaceWork(record, mb.valueInterner);
                    return false;
                }, scope))
                return;
            for (int32_t r = 0; r < readyMap.entries.size(); ++r) {
                WorkInstruction record(&arena);
                readyMap.loadInstructionInto(r, record, mb.valueInterner);
                assert(record.entityCount() > 1 && "reviveUnprovedOutputParks: a park without its instruction");
                WorkInstruction replay(&arena);
                for (int32_t e = 1; e < record.entityCount(); ++e)
                    ImplicationSubproofs::appendInstructionEntity(record, e, replay);
                replay.setMarkedGoal(record.markedGoal());
                replay.setGoal(record.goal());
                replay.setPathVariables(record.pathVariables());
                replay.forbidden = record.forbidden;
                RT_SCOPE_HERE("REVIVE_OUTPUT_PARK_REPLAY");
                prepareIntegrationCore2(replay, nullptr, 0, mb, StrSpan(scope), StrSpan(), true, nullptr, 0);
            }
        });
}

/// @brief Integration-template preparation from spans — the span-front
        ///        core of `prepareIntegration`.
        ///
        /// @details
        /// In compressor mode nothing is prepared: a compressor node proves
        /// its head directly, by firing the other theorems on its premises,
        /// with no reductio, subproof, OR branch or admission key
        /// (D-695).
        ///
        /// The full gated stage, in order: (1) marker-arg scan; (2)
        /// `integrationPrepared` double gate (non-minting probes at the scope
        /// AND at `"main"`) — every early return is copy-free; (2b) the
        /// premise-version gate (`premiseVersionSettlesMarkedGoal`,
        /// D-567); (3) the
        /// compiled-definition category lookup (vestigial empty-bodied `if`);
        /// (4) the
        /// changeable→`"marker"` rename + `integrationPreparedMarker` double
        /// gate + marker-key mint; (5) the `tempKept <= 1` assert; (6) the
        /// unchangeable/changeable split; (7) `prepareIntegrationCore`; (8)
        /// `prepareIntegrationCore2`.
        ///
        /// 0% heap: every consumer is span-native, so NO expression / scope
        /// `std::string` is materialized — `extractExpressionUniversalSpan`,
        /// `prepareIntegrationCore`'s goal, and
        /// `prepareIntegrationCore2`'s validityName / original all take spans.
        /// The two working strings (`replacedExpr`, `expressionWithUnchangeables`)
        /// are FRESH `ScratchString`s on the string-scratch tier (the byte-exact
        /// `replaceKeysScratch` twin of `replaceKeysToString`), held under their
        /// scopes across the probe/mint and the Core / Core2 calls.
        /// Unchangeable-args membership is `spanSetContains` over the sorted
        /// run — byte-identical to the former `std::set` lookups.
        ///
        /// @pre `[unchangeableArgsSorted, unchangeableArgsSorted +
        ///      unchangeableArgN)` sorted ascending strictly-unique under
        ///      `compareSpans` (== the former `std::set<std::string>`
        ///      iteration order), spans over buffers stable across the call.
        /// @param expression            The expression to prepare (span over a
        ///                              stable buffer).
        /// @param unchangeableArgsSorted The unchangeable args as a
        ///                              sorted-unique span run.
        /// @param unchangeableArgN      The run length.
        /// @param mb                    The owning LB.
        /// @param validityName          The scope (span over a stable buffer).
        /// @param rootGoal              The `toBeProved` goal driving this
        ///                              preparation (verbatim; span over a
        ///                              stable buffer), or empty for
        ///                              statement-driven preparations
        ///                              (admission / marker replays, the
        ///                              load-time prefill pass). Forwarded to
        ///                              `prepareIntegrationCore2`, which embeds
        ///                              it in every scope payload minted on
        ///                              MAIN (`<goal>_subproof_<bare>`) for
        ///                              disproof cleanup.
        /// @param typedEqualityGoal     True only at the goal door, where
        ///                              @p expression is the `toBeProved` goal
        ///                              itself: a positive `=` goal is then typed
        ///                              on the spot (`resolveEqualityGoalLabel`)
        ///                              and a set- or relation-typed one
        ///                              integrates by extensionality
        ///                              (I-267). Premise
        ///                              preparations (CNFE, admission, replays,
        ///                              prefill) carry rule-local names and stay
        ///                              atomic.
        /// @param twoChangeables        True only for the weak induction
        ///                              hypothesis's two-marker start: the
        ///                              one-changeable gate admits a template
        ///                              with two changeable arguments for this
        ///                              preparation
        ///                              (D-586).
        /// @param splitSets             The forbidden sets of a goal that one
        ///                              weak hypothesis install prepares
        ///                              @p splitN times, one per premise
        ///                              (null when @p splitN is 0); forwarded to
        ///                              `prepareIntegrationCore2`, which files
        ///                              every instruction once per set
        ///                              (D-579).
        /// @param splitN                Number of @p splitSets (0; at least 2, or 1 for a twin premise's goal, D-589).
        /// @param originalGoal          Original integration goal propagated to child instructions (`D-777`).
        /// @invariant Interner sequence: [gates: none] →
        ///            `templateInterner.encode(expression)` → [marker probes:
        ///            none] → `mintTemplateKey(replacedExpr, validityName)`
        ///            (`templateInterner` then `nameMap`) →
        ///            `prepareIntegrationCore` / Core2 interior mints — every
        ///            statement in the retired body's order, only argument
        ///            TYPES at existing calls changed.
        /// @see prepareIntegrationCore2; drainDeferredIntegrationPreps — the
        ///      sealed-view caller.
inline void IntegrationProcessor::prepareIntegration(StrSpan expression,
            const StrSpan* unchangeableArgsSorted, int32_t unchangeableArgN,
            Memory& mb,
            StrSpan validityName,
            StrSpan rootGoal,
            bool typedEqualityGoal,
            bool twoChangeables,
            const IntegrationForbiddenSets* splitSets,
            int32_t splitN,
            StrSpan originalGoal) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            prepareIntegrationNoDrain(expression, unchangeableArgsSorted, unchangeableArgN, mb,
                validityName, rootGoal, typedEqualityGoal, twoChangeables, splitSets, splitN,
                originalGoal);
            drainWorkQueue(workQueue);
        }

/// @brief Tier-2 inner twin of @ref prepareIntegration sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Validates scopes, dispatches negated-compound reductios to `prepareNegatedCompoundContradictionNoDrain` (never for a negated compound that holds a demand marker, `exprHoldsMarker`: a demand text is no statement and nothing is prepared for it, D-1115), and invokes `prepareIntegrationCore2NoDrain` without creating a top-level work queue.
/// @param expression             Goal or marked expression text.
/// @param unchangeableArgsSorted Sorted-unique array of fixed arguments.
/// @param unchangeableArgN       Length of @p unchangeableArgsSorted.
/// @param mb                     Owning logic block.
/// @param validityName           Preparing scope spelling.
/// @param rootGoal               Root goal text, or empty.
/// @param typedEqualityGoal      Whether @p expression is a positive equality goal.
/// @param twoChangeables         Two-marker start flag.
/// @param splitSets              Optional identical-goal forbidden sets (nullable).
/// @param splitN                 Length of @p splitSets.
/// @param originalGoal           Explicit original integration goal, or empty.
/// @return Nothing.
/// @invariant 0% heap; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see prepareIntegration, prepareIntegrationCore2NoDrain, StatementMemory::drainWorkQueue.
inline void IntegrationProcessor::prepareIntegrationNoDrain(StrSpan expression,
            const StrSpan* unchangeableArgsSorted, int32_t unchangeableArgN,
            Memory& mb,
            StrSpan validityName,
            StrSpan rootGoal,
            bool typedEqualityGoal,
            bool twoChangeables,
            const IntegrationForbiddenSets* splitSets,
            int32_t splitN,
            StrSpan originalGoal) {
            // A compressor node proves its head directly: it fires the other
            // theorems on the facts its premises give and prepares no
            // integration — no reductio, subproof, OR branch or admission key
            // — since a later batch holds the premises as facts, not the head
            // as a goal (D-662, D-695).
            // An integration trial scope, the usefulness scope and the scopes
            // below them prepare no integration either (D-481, D-521); both
            // tests are `scopePreparesNoIntegration`. Facts already known at
            // the scope or an ancestor prepare none (D-746).
            ScratchArena& hoistArena = workerStringScratch();
            ScratchScope hoistScope(hoistArena);
            ScratchString hoistedName;
            {
                const NameId scopeId = mb.nameMap.lookup(validityName);
                if (scopePreparesNoIntegration(mb, scopeId)) return;
                if (scopeId != 0 && equivalenceQueries.elementKnownAtOrAbove(expression, scopeId, mb)) return;
                if (scopeId != 0) {
                    const NameId hoistedId = equivalenceQueries.hoistEmptyOrIntScope(
                        this->definitions, scopeId, mb);
                    if (hoistedId != scopeId) {
                        assert(!scopePreparesNoIntegration(mb, hoistedId)
                            && "prepareIntegrationNoDrain: hoisted ancestor must permit integration");
                        const StrSpan hoistedView = mb.nameMap.decodeView(hoistedId);
                        hoistedName = ScratchString::copyFrom(hoistArena, hoistedView.ptr, hoistedView.len);
                        validityName = StrSpan(hoistedName);
                    }
                }
            }
            if (negatedCompoundTakesReductio(expression)) {
                // A marked negated compound is a demand text: its reductio
                // would assume the marker as a name. Nothing is prepared for
                // it (D-1115).
                if (exprHoldsMarker(expression)) return;
                implicationSubproofs.prepareNegatedCompoundContradictionNoDrain(
                    expression, mb, validityName);
                return;
            }

            StrSpan exprArgs[ExecutionParameters::MAX_ARITY];
            const int32_t exprArgN = getArgsSpans(
                expression, exprArgs, ExecutionParameters::MAX_ARITY);
            // `marker1` / `marker2` mark the two-marker start's goal
            // (D-586).
            const bool hasMarker = exprHoldsMarker(expression);

            if (!hasMarker
                && canonicalTemplates.templatePresentAtScopeOrMain(
                    mb, mb.integrationPrepared, mb.lbMemory.canonicalUses.preparedMatches, expression, validityName)) {
                return;
            }

            // A goal whose one changeable argument is uniquely definable and
            // already named by a premise version is not integrated: the
            // integration could only rebuild that value
            // (D-567).
            if (premiseVersionSettlesMarkedGoal(expression, unchangeableArgsSorted,
                    unchangeableArgN, mb, validityName)) return;

            // Every consumer below is span-native (extractExpressionUniversalSpan,
            // prepareIntegrationCore's goal, and
            // Core2's validityName / original all take StrSpan), so no expression
            // / scope std::string is materialized here — the former compiled-
            // definition boundary pair is retired (09c Section 2).

            // The core expression must be compiled here — make the
            // must-be-present contract loud (Rule 19) through the compiledEntity
            // reader fence, replacing the former unchecked
            // compiledExpressions.find(core)->second deref (latent UB on an
            // impossible path). The dead `if (category == "atomic") { //return; }`
            // branch is removed (user standing dead-code authorization).
            assert(this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(expression)) != nullptr
                && "prepareIntegration: core expression must be compiled");

            // --- New Logic Start ---
            // marker rename set as a stack StrReplacement run (key = arg span into
            // the stable expression, value = the static literal "marker"), so no
            // arena is needed — replaceKeysToString returns the std::string result
            // (I-138). Duplicate changeable args add
            // same-key/same-value pairs, which replaceKeysToString tolerates
            // byte-identically to the former std::map.
            StrReplacement markerPairs[ExecutionParameters::MAX_ARITY];
            int32_t markerN = 0;
            int32_t tempKept = 0;
            for (int32_t i = 0; i < exprArgN; ++i) {
                if (spanSetContains(unchangeableArgsSorted, unchangeableArgN, exprArgs[i])) continue;
                ++tempKept;
                // If arg is NOT in unchangeableArgs, it is changeable. The
                // two-marker start's `marker1` / `marker2` keep their names:
                // the two markers are distinct
                // (D-586).
                if (equalSpans(exprArgs[i], StrSpan("marker1", 7))
                    || equalSpans(exprArgs[i], StrSpan("marker2", 7))) continue;
                markerPairs[markerN].key = exprArgs[i];
                markerPairs[markerN].value = StrSpan("marker", 6);
                ++markerN;
            }

            // replacedExpr is a FRESH string on the string-scratch tier (the
            // byte-exact replaceKeysScratch twin of replaceKeysToString), held
            // through the two probes + the mint below. Its rScope frees it at
            // function exit; the later uScope (same slot arena) nests ABOVE it, so
            // the string survives (I-124, 09c pitfall 4).
            ScratchArena& rArena = workerStringScratch();
            ScratchScope rScope(rArena);
            const ScratchString replacedExpr = replaceKeysScratch(
                rArena, expression, markerPairs, markerN);

            // Non-minting probes — at this scope or at "main".
            if (canonicalTemplates.templatePresentAtScopeOrMain(
                    mb, mb.integrationPreparedMarker, mb.lbMemory.canonicalUses.preparedMarkerMatches,
                    StrSpan(replacedExpr), validityName)) {
                return;
            }

            const int64_t preparedKey = mintTemplateKey(
                mb.templateInterner, mb.nameMap, StrSpan(replacedExpr), validityName);
            mb.integrationPreparedMarker.mint(preparedKey);

            // --- New Logic End ---

            // One-changeable-arg gate (maintainer decision 2026-08-10): a
            // template with more than one changeable argument is not
            // integrable — skipping it is a defined result of the
            // integration contract, not a failure. The prepared-marker
            // mint above already recorded the template, so re-entry
            // probes skip it without re-running the gate. Incubator mode
            // keeps its historical multi-changeable processing. The weak
            // induction hypothesis's two-marker start admits two
            // (D-586).
            if (!parameters.incubator_mode && tempKept > (twoChangeables ? 2 : 1)) {
                return;
            }

            WorkInstruction instructions(&workerGenScratch());

            // 1. Separate Unchangeables and Changeables. Both rename sets ride stack
            // StrReplacement runs whose fresh values ("u_"+arg for unchangeables,
            // "pi_lev_<level>_<startIntPi>" for changeables) are bytes on the
            // per-slot string-scratch arena, held under a ScratchScope spanning the
            // replaceKeysToString AND the prepareIntegrationCore / Core2 calls below
            // (the Core2 map door consumes changeablePairs' spans). The cross-set
            // dedup guard is a linear span-scan over each run; every key is a span
            // over the stable `expression` — no arg string is materialized. startIntPi
            // increment order FROZEN (one per first-seen changeable arg).
            StrReplacement changeablePairs[ExecutionParameters::MAX_ARITY];
            int32_t changeableN = 0;
            {
                ScratchArena& uArena = workerStringScratch();
                ScratchScope uScope(uArena);

                StrReplacement unchangeablePairs[ExecutionParameters::MAX_ARITY];
                int32_t unchangeableN = 0;

                for (int32_t ai = 0; ai < exprArgN; ++ai) {
                    const StrSpan arg = exprArgs[ai];
                    // Check if already processed (avoid duplicates from getArgs)
                    if (replacementPairsContainKey(unchangeablePairs, unchangeableN, arg)) continue;

                    if (spanSetContains(unchangeableArgsSorted,
                            unchangeableArgN, arg)) {
                        if (!startsWithSpan(arg, "u_", 2))
                        {
                            unchangeablePairs[unchangeableN].key = arg;
                            unchangeablePairs[unchangeableN].value =
                                StrSpan(uPrefixScratch(uArena, arg));
                            ++unchangeableN;
                        }
                    }
                    else {
                        // Changeable Mapping — dedup by linear span-scan over the
                        // changeable pairs built so far (the former changeableMap
                        // .count(argStr)).
                        if (replacementPairsContainKey(changeablePairs, changeableN, arg)) continue;
                        assert(mb.startIntPi >= 0 && "prepareIntegration: negative startIntPi");
                        char pbuf[64];
                        const int32_t pat = mb.level < 0
                            ? std::snprintf(pbuf, sizeof(pbuf), "pi_lev__%d", mb.startIntPi)
                            : std::snprintf(pbuf, sizeof(pbuf), "pi_lev_%d_%d", mb.level, mb.startIntPi);
                        assert(pat > 0 && pat < static_cast<int32_t>(sizeof(pbuf))
                            && "prepareIntegration: pi_lev name exceeds scratch buffer");
                        const ScratchString fresh = ScratchString::copyFrom(uArena, pbuf, pat);
                        assert(changeableN < ExecutionParameters::MAX_ARITY
                            && "prepareIntegration: changeable pair count exceeds cap");
                        changeablePairs[changeableN].key = arg;   // span over stable `expression`
                        changeablePairs[changeableN].value = StrSpan(fresh);
                        ++changeableN;
                        mb.startIntPi++;
                    }
                }

                // 2. Replace Unchangeables in Expression — a FRESH string on
                // uArena (the byte-exact replaceKeysScratch twin), held through
                // both Core / Core2 calls below (uScope spans them).
                const ScratchString expressionWithUnchangeables = replaceKeysScratch(
                    uArena, expression, unchangeablePairs, unchangeableN);

                // 3. Generate initial instructions. A set- or relation-typed
                // `=` goal integrates by extensionality (I-267):
                // its root is the typed `and` of the two subset implications
                // instead of the atomic registry entry. Typed on the spot.
                const StaticLogicalEntity* rootEntity = nullptr;
                if (typedEqualityGoal && startsWithSpan(expression, "(=[", 3)) {
                    const StrSpan label = scopeTypes.resolveEqualityGoalLabel(expression, mb, validityName);
                    if (!equalSpans(label, StrSpan("(1)", 3))) {
                        rootEntity = this->definitions.staticImage().typedEqualityEntity(label);
                        assert(rootEntity != nullptr
                            && "prepareIntegration: no extensionality entity for a typed `=` goal");
                    }
                }
                integrationBuilder.prepareIntegrationCore(StrSpan(expressionWithUnchangeables), instructions, mb,
                    expression, false, rootEntity);
                // The original integration goal every instruction of this tree
                // carries (D-777).
                instructions.setGoal(originalIntegrationGoal(originalGoal, rootGoal, expression));

                // In an induction step block a new integration tree starts its
                // path list with the goal's non-anchor fixed arguments
                // (D-529).
                if (mb.recursionAuxyImplId != 0) {
                    StrSpan fixed[ExecutionParameters::MAX_ARITY];
                    int32_t fixedN = 0;
                    for (int32_t ai = 0; ai < exprArgN; ++ai)
                        if (spanSetContains(unchangeableArgsSorted, unchangeableArgN, exprArgs[ai]))
                            fixed[fixedN++] = exprArgs[ai];
                    instructions.setPathVariables(StrSpan(
                        admissionMemory.rootPathListScratch(mb, fixed, fixedN, uArena)));
                }

                // 4. Call Core2 to handle changeables and admission logic. INSIDE the
                // widened uScope so changeablePairs' pi_lev values (on uArena) stay
                // live through the map-door call.
                prepareIntegrationCore2NoDrain(instructions, changeablePairs, changeableN, mb, validityName, rootGoal,
                    false, splitSets, splitN);
            }
        }
}
