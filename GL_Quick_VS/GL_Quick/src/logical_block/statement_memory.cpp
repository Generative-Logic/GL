/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../logical_block/statement_registry_operations.hpp"
#include "../compiler/compact_expression_syntax.hpp"
#include "statement_memory.hpp"
#include "demand_built_rules.hpp"
#include "theorem_store.hpp"
#include "../proof/worker_context.hpp"
#include "bracket_opening_processor.hpp"
#include "hypothesis_firing_gate.hpp"
namespace gl {
namespace {

/// @brief Check whether a compact entity's auxiliary rule counts match its arrival-plan snapshot.
/// @details Compares supporting-implication, composed-supporting-implication, and contrapositive vector
///          counts against the snapshot captured during `TheoremStore::install`. Compiler-only prepared
///          flags are intentionally ignored because `orRuleCompiler.preMintReducedOrs()` sets them after
///          `TheoremStore::install` even when zero auxiliary rules are attached; runtime disintegration
///          reads only the three vectors.
/// @param plan   Precompiled `CompactArrivalPlan` captured at `TheoremStore::install`.
/// @param entity Compiled `StaticLogicalEntity` currently registered for `plan.compactCoreId`.
/// @return `true` iff all three auxiliary-rule vector counts still match @p entity.
/// @invariant Pure read; allocates and mutates nothing.
/// @see StatementMemory::tryApplyPureStoreArrival, StatementMemory::tryApplyPrecompiledStoreArrival.
bool arrivalPlanEntityFresh(const CompactArrivalPlan& plan, const StaticLogicalEntity& entity) {
    return static_cast<int32_t>(entity.supportingImplications.size()) == plan.capturedSupportingCount
        && static_cast<int32_t>(entity.composedSupportingImplications.size()) == plan.capturedComposedSupportingCount
        && static_cast<int32_t>(entity.contrapositives.size()) == plan.capturedContrapositiveCount;
}

} // namespace

/// @brief Bind inputs for statement memory.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionPolicy Borrowed AdmissionPolicy interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @param caseLedger Borrowed CaseLedger interface or state; must outlive this component.
/// @param caseProcessor Borrowed CaseProcessor interface or state; must outlive this component.
/// @param compactRuleProcessor Borrowed CompactRuleProcessor interface or state; must outlive this component.
/// @param disintegrationProcessor Borrowed DisintegrationProcessor interface or state; must outlive this component.
/// @param equalityPropagation Borrowed EqualityPropagation interface or state; must outlive this component.
/// @param equivalenceProcessor Borrowed EquivalenceProcessor interface or state; must outlive this component.
/// @param equivalenceQueries Borrowed EquivalenceQueries interface or state; must outlive this component.
/// @param integrationProcessor Dis value used by this operation.
/// @param orImplicationProcessor Borrowed OrImplicationProcessor interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param unaryIntegrationProcessor Borrowed UnaryIntegrationProcessor interface or state; must outlive this component.
/// @param watchProcessor Borrowed WatchProcessor interface or state; must outlive this component.
/// @param bracketOpening Borrowed BracketOpeningProcessor (the door's record of the witnesses a forced bracket head mints); must outlive this component.
/// @return None; construction binds the supplied references.
StatementMemory::StatementMemory(AdmissionPolicy& admissionPolicy, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, const ProverParameters& parameters, AdmissionMemory& admissionMemory, CaseLedger& caseLedger, CaseProcessor& caseProcessor, CompactRuleProcessor& compactRuleProcessor, DisintegrationProcessor& disintegrationProcessor, EqualityPropagation& equalityPropagation, EquivalenceProcessor& equivalenceProcessor, EquivalenceQueries& equivalenceQueries, IntegrationProcessor& integrationProcessor, OrImplicationProcessor& orImplicationProcessor, ProofHistory& proofHistory, UnaryIntegrationProcessor& unaryIntegrationProcessor, WatchProcessor& watchProcessor, BracketOpeningProcessor& bracketOpening) : admissionPolicy(admissionPolicy), canonicalizer(canonicalizer), definitions(definitions), parameters(parameters), admissionMemory(admissionMemory), caseLedger(caseLedger), caseProcessor(caseProcessor), compactRuleProcessor(compactRuleProcessor), disintegrationProcessor(disintegrationProcessor), equalityPropagation(equalityPropagation), equivalenceProcessor(equivalenceProcessor), equivalenceQueries(equivalenceQueries), integrationProcessor(integrationProcessor), orImplicationProcessor(orImplicationProcessor), proofHistory(proofHistory), unaryIntegrationProcessor(unaryIntegrationProcessor), watchProcessor(watchProcessor), bracketOpening(bracketOpening) {}

// Turn optimizations OFF for just this section
//#pragma optimize("", off)
/// @brief Carrier-free store-only arrival fast path inside `addExprToMemoryBlock`.
/// @details Elides per-block carrier, rule, and expanded-implication storage when
///          `trackHistory` is off in Join mode for usable multi-premise store compacts
///          that carry no admission demand, whose owning `StaticLogicalEntity` has not
///          gained auxiliary supporting or contrapositive rules since
///          `TheoremStore::install`, and whose core and compact text are absent
///          from @p memoryBlock. Returns `true` immediately as a duplicate no-op when
///          `plan->segment <= memoryBlock.theoremStoreCursorBefore`; otherwise mints
///          premise cores, applies active integration triggers, refreshes
///          `usedAsPremise` if un-armed, and rescans open goals only when needed.
/// @param expr               Closed compact expression text `(implication<N>[])`.
/// @param memoryBlock        Receiving reader logic block.
/// @param involvedLevels     Arrival level run (must be empty or `[-1]`).
/// @param involvedLevelCount Length of @p involvedLevels.
/// @return True iff the pure store-only arrival handled @p expr completely.
bool StatementMemory::tryApplyPureStoreArrival(StrSpan expr, Memory& memoryBlock,
    const int* involvedLevels, int32_t involvedLevelCount) {
    if (memoryBlock.theoremStoreBlock
        || memoryBlock.theoremStore == nullptr || memoryBlock.theoremStoreStream == nullptr
        || memoryBlock.theoremStore->hasCompressionExclusion()) {
        return false;
    }
    if (memoryBlock.phase3IgnoresScope(NameMap::MAIN_ID)
        || memoryBlock.intValidityNamesToFilter.contains(NameMap::MAIN_ID)) {
        return false;
    }
    if (involvedLevelCount > 1 || (involvedLevelCount == 1 && involvedLevels[0] != -1)) return false;
    if (expr.len < 3 || expr.ptr[expr.len - 3] != '[' || expr.ptr[expr.len - 2] != ']'
        || expr.ptr[expr.len - 1] != ')'
        || !gl::CompactExpressionSyntax::isCompactImplicationSpan(expr)) {
        return false;
    }
    const CompactArrivalLookup lookup =
        memoryBlock.theoremStore->lookupArrivalPlan(*memoryBlock.theoremStoreStream, expr);
    const CompactArrivalPlan* plan = lookup.plan();
    if (plan == nullptr || plan->usable == 0 || plan->pureStoreOnly == 0) return false;
    if (!plan->hasAnchorContext && !compactRuleProcessor.hasNoAnchorArgs(memoryBlock)) return false;

    const ArrivalCatalog& cat = *lookup.catalog;
    const StaticLogicalEntity* compactEntity =
        definitions.staticImage().compiledEntity(cat.text(plan->compactCoreId));
    assert(compactEntity != nullptr
        && "tryApplyPureStoreArrival: plan compact must have a compiled entity");
    if (!arrivalPlanEntityFresh(*plan, *compactEntity)) return false;
    if (memoryBlock.nameMap.lookup(cat.text(plan->compactCoreId)) != 0
        || memoryBlock.nameMap.lookup(expr) != 0) {
        return false;
    }

    RT_SCOPE_HERE("DOOR_STORE_PURE_ARRIVAL");
    assert(plan->segment <= memoryBlock.theoremStoreCursor
        && "tryApplyPureStoreArrival: a store theorem arrived past the block's cursor");
    if (plan->segment <= memoryBlock.theoremStoreCursorBefore) return true;

    canonicalizer.initializeCanonicalScope(memoryBlock, NameMap::MAIN_ID);
    if (memoryBlock.equivalenceClassesMap.lookup(NameMap::MAIN_ID) == 0)
        memoryBlock.equivalenceClassesMap.inner().assignRun(NameMap::MAIN_ID, nullptr, nullptr, 0);

    const bool hasTriggers = !lookup.withdrawn
        && memoryBlock.overallHashMemory.triggersForAdmissionSetIntegration.count() > 0;
    const uint32_t admEpochBefore = hasTriggers
        ? memoryBlock.overallHashMemory.admissionSetIntegration.inner().insertEpoch()
        : 0u;

    for (int32_t ri = 0; ri < plan->ruleCount; ++ri) {
        const PreRule& preRule = cat.rules[plan->ruleBegin + ri];
        for (int32_t ci = 0; ci < preRule.coreCount; ++ci) {
            const StrSpan core = cat.text(cat.premiseCoreIds[preRule.coreBegin + ci]);
            if (memoryBlock.nameMap.lookup(core) == 0) (void)memoryBlock.nameMap.encode(core);
        }
        if (hasTriggers) {
            for (int32_t c = 0; c < preRule.copyCount; ++c) {
                const PreCopy& cp = cat.copies[preRule.copyBegin + c];
                assert(cp.premCount <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
                StrSpan implRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
                for (int32_t p = 0; p < cp.premCount; ++p)
                    implRun[p] = cat.text(cat.premiseAtomIds[cp.premBegin + p]);
                implRun[cp.premCount] = cat.text(cp.headId);
                compactRuleProcessor.hashRuleInstaller.applyAdmissionTriggersForChain(
                    memoryBlock, implRun, cp.premCount + 1);
            }
        }
    }
    if (hasTriggers
        && memoryBlock.overallHashMemory.admissionSetIntegration.inner().insertEpoch() != admEpochBefore) {
        memoryBlock.mutatedThisBurst = true;
    }

    if (memoryBlock.ruleStagingArmDepth == 0) refreshUsedAsPremise(memoryBlock);
    const int32_t storeChainsAtStart = memoryBlock.theoremStore->chainEndOfSegment(
        *memoryBlock.theoremStoreStream, memoryBlock.theoremStoreCursor);
    if (memoryBlock.storeGoalScanChainMark < storeChainsAtStart
        || memoryBlock.overallHashMemory.goalScanChainMark < memoryBlock.overallHashMemory.originals.count()) {
        RT_SCOPE_HERE("DOOR_GOALS_CHECK_NECESSITY");
        integrationProcessor.rescanGoalsAgainstNewChainsNoDrain(memoryBlock);
    }
    return true;
}

/// @brief Fast arrival door for precompiled theorem-store compacts in Join and Hash modes.
/// @details Bypasses disintegration and rule-multiplication work for closed compacts whose
/// `ArrivalCatalog` plan is marked usable and compatible with anchor/history flags.
/// Falls back when `maxNumberSecondaryVariables < 0`, compressor mode, shadow mode,
/// compression exclusion, or stale auxiliary supporting/contrapositive rules attached
/// after `TheoremStore::install` apply.
/// @param expr                 Compact expression text `(implication<N>[])`.
/// @param origId               Interned compact id in `memoryBlock.nameMap`.
/// @param memoryBlock          Receiving reader block.
/// @param status               Must equal 3 (external mail absorb).
/// @param involvedLevels       Arrival levels (only `[-1]` or empty).
/// @param involvedLevelCount   Length of @p involvedLevels.
/// @param origin               Arrival origin carrier (written when `trackHistory`).
/// @param doNotDisintegrate    Must be false for the fast arrival path.
/// @param replayKinds          Must be 0.
/// @param registeredOut        Optional encoded statement struct output.
/// @return True iff the precompiled store arrival handled @p expr completely.
bool StatementMemory::tryApplyPrecompiledStoreArrival(StrSpan expr, NameId origId,
    Memory& memoryBlock, int status, const int* involvedLevels, int32_t involvedLevelCount,
    const TransientOrigin& origin, bool doNotDisintegrate, int32_t replayKinds,
    IntEncodedExpr* registeredOut) {
    if (theoremStoreMode() != 1 || status != 3 || doNotDisintegrate || replayKinds != 0
        || parameters.compressor_mode || parameters.maxNumberSecondaryVariables < 0
        || memoryBlock.theoremStoreBlock
        || memoryBlock.theoremStore == nullptr || memoryBlock.theoremStoreStream == nullptr
        || memoryBlock.theoremStore->hasCompressionExclusion()) {
        return false;
    }
    if (involvedLevelCount > 1 || (involvedLevelCount == 1 && involvedLevels[0] != -1)) return false;
    if (expr.len < 3 || expr.ptr[expr.len - 3] != '[' || expr.ptr[expr.len - 2] != ']'
        || expr.ptr[expr.len - 1] != ')'
        || !gl::CompactExpressionSyntax::isCompactImplicationSpan(expr)) {
        return false;
    }
    const CompactArrivalLookup lookup =
        memoryBlock.theoremStore->lookupArrivalPlan(*memoryBlock.theoremStoreStream, expr);
    const CompactArrivalPlan* plan = lookup.plan();
    if (plan == nullptr || plan->usable == 0) return false;
    if (parameters.trackHistory && (plan->hasDisintOrigins == 0 || plan->pubTagCode == 0)) return false;
    if (!plan->hasAnchorContext && !compactRuleProcessor.hasNoAnchorArgs(memoryBlock)) return false;
    const ArrivalCatalog& cat = *lookup.catalog;
    const StaticLogicalEntity* compactEntity =
        definitions.staticImage().compiledEntity(cat.text(plan->compactCoreId));
    assert(compactEntity != nullptr
        && "tryApplyPrecompiledStoreArrival: plan compact must have a compiled entity");
    if (!arrivalPlanEntityFresh(*plan, *compactEntity)) return false;

    RT_SCOPE_HERE("DOOR_STORE_FAST_ARRIVAL");
    assert(plan->segment > memoryBlock.theoremStoreCursorBefore
        && plan->segment <= memoryBlock.theoremStoreCursor
        && "tryApplyPrecompiledStoreArrival: a store theorem arrived outside the block's window");

    IntEncodedExpr ie{};
    ie.nameId = memoryBlock.nameMap.encode(cat.text(plan->compactCoreId));
    ie.negation = 0;
    ie.arity = 0;
    ie.maxIteration = -1;
    ie.originalId = origId;
    ie.validityId = NameMap::MAIN_ID;
    ie.isHypo = 0;
    ie.isAnchor = 0;
    if (registeredOut != nullptr) *registeredOut = ie;
    if (memoryBlock.equivalenceClassesMap.lookup(NameMap::MAIN_ID) == 0)
        memoryBlock.equivalenceClassesMap.inner().assignRun(NameMap::MAIN_ID, nullptr, nullptr, 0);

    const StrSpan mainSpan("main", 4);
    const int originCap = parameters.compressor_mode
        ? parameters.compressor_max_origins_per_expr : parameters.max_origin_per_expr;
    if (parameters.trackHistory && origin.present && !origin.alreadyStored) {
        RT_SCOPE_HERE("DOOR_ORIGIN_WRITE");
        assert(origin.tag != OriginTag::COUNT);
        addOriginEncoded(memoryBlock.exprOriginMap, memoryBlock.originInterner, expr, mainSpan,
            origin.tag, origin.deps, origin.depN, originCap);
    }
    if (parameters.trackHistory) {
        for (int32_t oi = 0; oi < plan->originCount; ++oi) {
            const PreOrigin& po = cat.origins[plan->originBegin + oi];
            OriginDep deps[ExecutionParameters::kMaxOriginDeps];
            for (int32_t d = 0; d < po.depCount; ++d)
                deps[d] = OriginDep{ cat.text(cat.originDepExprIds[po.depBegin + d]), mainSpan };
            const StrSpan oExpr = cat.text(po.exprId);
            const OriginTag oTag = static_cast<OriginTag>(po.tag);
            addOriginEncoded(memoryBlock.exprOriginMap, memoryBlock.originInterner,
                oExpr, mainSpan, oTag, deps, po.depCount, originCap);
            if (po.toMailOut != 0) {
                memoryBlock.addMailOutOrigin(oExpr, mainSpan, oTag, deps, po.depCount, originCap);
            }
        }
    }
    for (int32_t ri = 0; ri < plan->ruleCount; ++ri) {
        compactRuleProcessor.installPrecompiledStoreRule(memoryBlock, cat, *plan,
            cat.rules[plan->ruleBegin + ri], expr, origId, lookup.withdrawn);
    }
    if (plan->ruleCount > 0) {
        if (memoryBlock.ruleStagingArmDepth == 0) refreshUsedAsPremise(memoryBlock);
        RT_SCOPE_HERE("DOOR_GOALS_CHECK_NECESSITY");
        integrationProcessor.rescanGoalsAgainstNewChainsNoDrain(memoryBlock);
    }
    const int64_t pk = packStatementKey(origId, NameMap::MAIN_ID);
    if (memoryBlock.intStatementLevelsMap.lookup(pk) == 0) {
        static const int kNonDerivedRun[1] = { -1 };
        memoryBlock.intStatementLevelsMap.assignSet(pk, kNonDerivedRun, 1);
        ++memoryBlock.lbMemory.statementLevelsMutEpoch;
        upsertStatementKey(memoryBlock.intKnownStatements, pk, /*local=*/false, /*fullyDisintegrated=*/true);
        watchProcessor.recordNegationWatchFor(memoryBlock, ie);
        watchProcessor.stageWatchArrival(memoryBlock, ie);
        memoryBlock.intEncodedStatements.push_back(ie);
    } else {
        upsertStatementKey(memoryBlock.intKnownStatements, pk, /*local=*/false, /*fullyDisintegrated=*/true);
    }
    return true;
}

/// @brief Public entry to install an expression into an LB — the main
/// kernel of the prover.
///
/// @details
/// Every expression that lands in any LB goes through this function:
/// fresh statements from the prover loop, mail-in deposits from the
/// hash burst, head emissions of the firing records
/// (`HashRuleEvaluator::applyFiringRecords`),
/// and disintegration products from `disintegrateExpr2`. The function
/// dispatches by expression shape:
///
/// 1. **Atomic predicate** (e.g. `(p[a])`) — installs as a statement
///    via the kernel; updates `intEncodedStatements`,
///    `intEncodedStatements`, `intLocalEncodedStatementsSet`, and
///    `intKnownStatements`.
/// 2. **Equality** (e.g. `(=[a,b])`) — routes through `addEquality`
///    so the equivalence-class machinery can absorb it
///    (with mirror per [I-9](../../docs/agentic_swdd/30_invariants.md#i-9)).
/// 3. **Negated equality** (e.g. `!(=[a,b])`) — routes through
///    `addNegatedEquality` for the one-sided expansion per
///    [I-12](../../docs/agentic_swdd/30_invariants.md#i-12).
/// 4. **Implication** (e.g. `(>[v](p[v])(q[v]))`) — installed as a
///    hash rule via `addToHashMemory` (after disintegration when
///    appropriate).
///
/// Anchor slot typing is NOT dispatched here: the x-prefixed anchor
/// variants are installed grid-wide by the `prehandleAnchor` pre-pass
/// before the iteration loop runs.
///
/// The `status` mode selector controls the deposit path; the full
/// table lives in [`docs/agentic_swdd/10_pipeline/04_prover.md`](../../docs/agentic_swdd/10_pipeline/04_prover.md)
/// (`addExprToMemoryBlock — status parameter reference`). Statuses
/// 0/1 disintegrate via `disintegrateExpr2`. **status 3** (external-mail
/// absorb, ASIC 0.1 reshuffle) is admitted to `disintegrateExpr2` ONLY
/// when the expression is a compact implication `(implication<N>...)`
/// (gate at the call site, OUTSIDE disintegrateExpr2); a plain mail
/// statement is absorbed as a statement, never disintegrated. Recovered
/// implications install through the usual persistent 3-way
/// `addToHashMemory` path.
///
/// The split is forced (`disintegrateExpr2`'s `forceDeep`) for a status-0
/// deposit, for a fired induction hypothesis head (@p recursionHead) and, in a
/// strong step block, for a fresh (`replayKinds == 0`) existence that is an
/// instance of the strong hypothesis's or its multiplication catcher's head at
/// a bound value where that rule may stand
/// (`HypothesisFiringGate::headInstanceStands`, D-1025).
///
/// **Per [I-27](../../docs/agentic_swdd/30_invariants.md#i-27)**, ancestor-scan
/// dedupe runs at this entry (Site F / Site H): if the expression
/// already exists in any ancestor scope, the deposit is skipped.
/// This is what keeps cross-LB writes during the parallel phase
/// from causing duplicate-deposit storms
/// ([I-28](../../docs/agentic_swdd/30_invariants.md#i-28)).
///
/// @param expr           Canonical MPL expression text.
/// @param memoryBlock    Target LB.
/// @param iteration      Witness generation carried by the arrival.
/// @param status         Deposit route selecting the processing contract.
/// @param involvedLevels Ascending-unique level run — LB levels at which
///                       the expression is admissible (caller-owned per
///                       the levels-run chain contract).
/// @param involvedLevelCount The level count (`>= 0`).
/// @param origin         Recorded derivation of the deposit.
/// @param coreId         Worker slot; -1 selects the setup slot.
/// @param auxyIndex      Auxiliary goal registration index.
/// @param validityName   Scope in which the expression is offered.
/// @param doNotDisintegrate Suppress disintegration for this offer.
/// @param allowOrDisintegration Permit rule-product OR cohort opening.
/// @param registeredOut  Optional encoded registration result.
/// @param recursionHead  Force-disintegrate the induction implication's head.
/// @param convergenceMailOut Explicit convergence output during input absorption;
///                       nullptr selects same-iteration mail for ordinary callers.
/// @param replayKinds    Queued construction replay bits (bit 8 selects the
///                       flag-5 relay route).
/// @param replayIntegrationDepth Original assigned depth of a replayed source,
///                       or -1.
/// @param integrationPremise The offer is a premise of an implication being
///                       integrated: an OR compact opens its case split, a
///                       negated conjunction splits into its complemented
///                       conjuncts (D-460).
/// @param conjecturePremise The offer is a conjecture's non-anchor premise
///                       seeded into its block: every OR it unfolds into,
///                       through existence unfolding, opens its case split
///                       with the rule-product permission where this block has
///                       proof work (D-495), and an OR published at main is
///                       staged for the flag-6 unconditional-ordis mail to
///                       every descendant (D-528).
///                       At status 3 the offer is such an OR arriving with
///                       flag 6. A cohort opened under it releases its cases
///                       with force_ witnesses
///                       (D-527).
/// @param impliedRefusableOrigin When `trackHistory` is false, marks an internal-mail
///                       offer carrying `implication` or `compilation` origin
///                       semantics for `D-771` implied-compact refusal.
/// @return Nothing; writes the expression through the ordinary deposit doors.
/// @invariant [I-9](../../docs/agentic_swdd/30_invariants.md#i-9) — addEquality
///            mirror guard.
/// @invariant [I-12](../../docs/agentic_swdd/30_invariants.md#i-12) — !(=[a,b])
///            one-sided expansion.
/// @invariant [I-27](../../docs/agentic_swdd/30_invariants.md#i-27) — Site F / H
///            ancestor-scan dedupe at entry.
/// @invariant [I-28](../../docs/agentic_swdd/30_invariants.md#i-28) — cross-LB
///            writes deferred to post-`pool.join()` collectors.
/// @see `disintegrateExpr2` — structural disintegration.
/// @see `addToHashMemory` (memory.cpp) — implication branch.
/// @see `addEquality`, `addNegatedEquality` — shape-specific branches.
void StatementMemory::addExprToMemoryBlock(StrSpan expr,
    Memory& memoryBlock,
    int iteration,
    int status,
    const int* involvedLevels, int32_t involvedLevelCount,
    const TransientOrigin& origin,
    int coreId,
    int auxyIndex,
    StrSpan validityName,
    bool doNotDisintegrate,
    bool allowOrDisintegration,
    IntEncodedExpr* registeredOut,
    bool recursionHead,
    ColdMail* convergenceMailOut, int32_t replayKinds, int32_t replayIntegrationDepth,
    bool integrationPremise, bool conjecturePremise,
    bool impliedRefusableOrigin, NameId hintOrigId, NameId hintValId) {
    LogicalBlockWorkQueue workQueue;
    ActiveWorkQueueGuard workGuard(workQueue);
    addExprToMemoryBlockNoDrain(expr, memoryBlock, iteration, status, involvedLevels, involvedLevelCount,
        origin, coreId, auxyIndex, validityName, doNotDisintegrate, allowOrDisintegration,
        registeredOut, recursionHead, convergenceMailOut, replayKinds, replayIntegrationDepth,
        integrationPremise, conjecturePremise, impliedRefusableOrigin, hintOrigId, hintValId);
    drainWorkQueue(workQueue);
}

/// @brief Tier-2 inner twin of @ref addExprToMemoryBlock that defers back-edge deposits onto the active `LogicalBlockWorkQueue`.
/// @details Executes the full expression admission, disintegration, rule installation, and goal/demand hooks while keeping any back-edge pushes queued in @ref activeWorkQueueSlot() for iterative draining by `drainWorkQueue`.
/// @param expr                   Expression bytes to install.
/// @param memoryBlock            Owning logic block.
/// @param iteration              Deposit flag/iteration index or `-1`.
/// @param status                 Deposit route (`0`, `1`, `2`, `3`, or `5`).
/// @param involvedLevels         Derivation-level array.
/// @param involvedLevelCount     Length of @p involvedLevels.
/// @param origin                 Producer origin carrier.
/// @param coreId                 Worker identifier or `-1`.
/// @param auxyIndex              Induction auxiliary rule index or `-1`.
/// @param validityName           Target validity scope spelling.
/// @param doNotDisintegrate      Disintegration suppression flag.
/// @param allowOrDisintegration  OR disintegration permission flag.
/// @param registeredOut          Optional canonical statement output.
/// @param recursionHead          Recursion-head marker flag.
/// @param convergenceMailOut     Optional mail channel for convergence deposits.
/// @param replayKinds            Replay mask bits.
/// @param replayIntegrationDepth Replay integration depth or `-1`.
/// @param integrationPremise     Integration premise marker flag.
/// @param conjecturePremise      Conjecture premise marker flag.
/// @param impliedRefusableOrigin Implied-compact refusal flag when history is off.
/// @param hintOrigId             Optional pre-encoded original id.
/// @param hintValId              Optional pre-encoded validity id.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see addExprToMemoryBlock, drainWorkQueue.
void StatementMemory::addExprToMemoryBlockNoDrain(StrSpan expr,
    Memory& memoryBlock,
    int iteration,
    int status,
    const int* involvedLevels, int32_t involvedLevelCount,
    const TransientOrigin& origin,
    int coreId,
    int auxyIndex,
    StrSpan validityName,
    bool doNotDisintegrate,
    bool allowOrDisintegration,
    IntEncodedExpr* registeredOut,
    bool recursionHead,
    ColdMail* convergenceMailOut, int32_t replayKinds, int32_t replayIntegrationDepth,
    bool integrationPremise, bool conjecturePremise,
    bool impliedRefusableOrigin, NameId hintOrigId, NameId hintValId) {
    assert(gl::WorkerContext::seedTaskMayWrite(&memoryBlock)
        && "addExprToMemoryBlock: a grid-build seed task deposits outside its blocks");
    assert(status >= 0 && status <= 5 && status != 4
        && "addExprToMemoryBlock: a deposit route is 0, 1, 2, 3 or 5");

    // Two-route or-cohort opening (admission-based ordis; restores the D-32
    // gate READ the sequenced branch had overridden): route (b) is the
    // threaded product-of-disintegration signal (the FiringRecord /
    // disintegration-signal plumbing fed from D-32's
    // productOfDisintegration stamp) — such heads open unconditionally, as
    // in rungs 1+2; route (a) is the demand probe at the or arm, enabled by
    // allowOrProbe for every real deposit through this door. The
    // rule-intrinsic doNotDisintegrate (D-241 intro-fired suppression,
    // integration-justified rules) and the D-29 firing-context clauses block
    // both routes. The hypothetical-disintegration path calls
    // disintegrateExpr2 directly (bypassing this door) with both defaults
    // false, so no cohort ever mints — and no park ever writes — at a
    // sentinel scope.
    if ((replayKinds & 8) != 0) status = 5;
    allowOrDisintegration = allowOrDisintegration && !doNotDisintegrate;
    // An integration premise (D-460) obeys the
    // same rule-intrinsic suppression.
    integrationPremise = integrationPremise && !doNotDisintegrate;
    // A conjecture's premise (D-495,
    // D-528) likewise: seeded locally (status 0),
    // or an OR it unfolded into arriving with mail flag 6 (status 3).
    conjecturePremise = conjecturePremise && !doNotDisintegrate;
    assert((!conjecturePremise || status == 0 || status == 3)
        && "addExprToMemoryBlock: a conjecture premise is seeded locally or arrives with flag 6");
    bool allowOrProbe = !doNotDisintegrate;

    // Atomic RT attribution: the door's own row carries the gate / glue
    // self-time; every heavyweight sub-call below opens its own nested row.
    RT_SCOPE_HERE("DOOR_ADD_EXPR");

    if (status == 3 && !doNotDisintegrate && replayKinds == 0
        && !parameters.trackHistory && parameters.inference_engine == InferenceEngine::join
        && theoremStoreMode() == 1 && !parameters.compressor_mode
        && (hintValId == NameMap::MAIN_ID
            || (hintValId == 0 && equalSpans(validityName, StrSpan("main", 4))))
        && tryApplyPureStoreArrival(expr, memoryBlock, involvedLevels, involvedLevelCount)) {
        return;
    }

    // --- Static (int-based) early checks ---
    // Fast path: duplicate + validity filter with just nm.encode (no regex, no vector alloc)
    NameId origId = 0;
    NameId valId = 0;
    // The deposit as it entered, before the canonical rewrite below: a forced
    // bracket head is recorded under this id (D-881).
    NameId rawOrigId = 0;
    {
        RT_SCOPE_HERE("DOOR_ENTRY_GATES");
        origId = hintOrigId != 0 ? hintOrigId : memoryBlock.nameMap.encode(expr);
        rawOrigId = origId;
        valId = hintValId != 0 ? hintValId : memoryBlock.nameMap.encode(validityName);
        if (memoryBlock.phase3IgnoresScope(valId)) return;
        // A scope at or below a filtered (closed) scope takes no deposit (Site H
        // below refuses it); its canonical classes are never read, so the door
        // builds none for it (D-882). Built anyway,
        // such a zombie view would be rebuilt by every later class refresh of
        // an ancestor.
        bool filteredScope = false;
        for (int32_t ancK = 0, ancN = memoryBlock.nameMap.ancLen(valId);
             ancK < ancN && !filteredScope; ++ancK) {
            filteredScope = memoryBlock.intValidityNamesToFilter.contains(
                memoryBlock.nameMap.ancAt(valId, ancK));
        }
        if (!filteredScope) canonicalizer.initializeCanonicalScope(memoryBlock, valId);

        // An integration trial scope, the usefulness scope and the scopes
        // below them take part only in firings, equality classes and
        // structural expansion (D-481, D-521): no
        // OR case opens there and no goal is ever registered there. Nothing
        // disintegrates at or below the usefulness scope.
        if (gl::ScopeSyntax::atOrBelowRestrictedScope(memoryBlock.nameMap, valId)) {
            assert(status != 2
                && "addExprToMemoryBlock: a goal never enters a restricted scope");
            allowOrDisintegration = false;
            integrationPremise = false;
            conjecturePremise = false;
            allowOrProbe = false;
            if (gl::ScopeSyntax::atOrBelowUsefulnessScope(memoryBlock.nameMap, valId))
                doNotDisintegrate = true;
        }
        // An induction scope registers no goal of its own: a goal reached
        // inside the tree closes at the root (D-519).
        assert(!(status == 2 && gl::ScopeSyntax::isInductionScope(memoryBlock.nameMap, valId))
            && "addExprToMemoryBlock: a goal never enters an induction scope itself");
        // Goals live only at main, implication and integration subproofs and
        // OR-integration scopes: the innermost goal set of an OR case relies
        // on it (D-549, I-330).
        assert(!(status == 2 && !gl::ScopeSyntax::canHoldGoal(memoryBlock.nameMap, valId))
            && "addExprToMemoryBlock: a goal enters only main, a subproof or an OR-integration scope");
        // A hypothesis head arrives in the `_if_` scope of its firing; the
        // firing itself happened at that scope's parent
        // (D-723).
        const NameId firingScope = (recursionHead && gl::ScopeSyntax::isIfScope(memoryBlock.nameMap, valId))
            ? memoryBlock.nameMap.parentOf(valId) : valId;
        // The induction hypothesis fired in a leaf of an induction tree: this
        // burst's cleanup settles the tree (D-520).
        if (recursionHead && gl::ScopeSyntax::isInductionScope(memoryBlock.nameMap, firingScope))
            memoryBlock.recordInductionFiring(firingScope);
        // Any scope the hypothesis shot at: an ancestor's integration
        // instruction is updated below its scope only after a shot
        // (D-572).
        if (recursionHead) memoryBlock.lbMemory.hypothesisShots.mint(firingScope);

        // Reflexivity in a join batch: `x = x` is true at every scope, so no
        // statement states it; the join reads such a premise without a row
        // (D-864). A goal keeps its row. Like a Site-F
        // refusal, this refusal carries the or-branch resolution signal
        // (I-174).
        if (parameters.inference_engine == InferenceEngine::join && status != 2
            && gl::isReflexiveEquality(expr)) {
            caseProcessor.stageOrReleaseForRefusedDeposit(memoryBlock, origId, valId);
            return;
        }

        // Site F — dup suppression via ancestor scan. A known statement at any
        // ancestor scope (including self) means the same fact already holds at a
        // strictly weaker set of assumptions, so the child-scope insertion is
        // redundant. ancestorsOf[valId] includes valId itself and every strict
        // prefix scope registered via encodePush. For a flat root (e.g. legacy
        // integration cleanSignature-as-validity) the list is just {valId},
        // degenerating to the old strict-equality check — safe under the
        // MAIN_ID transition guard. The scan is the shared `ancestorKnown`
        // predicate (one definition of the contract across every door); a
        // refusal still carries the or-branch resolution signal (I-174) — the
        // branch derived the expression even though the deposit is redundant.
        if (!parameters.compressor_mode && replayKinds == 0
            && gl::StatementKnowledge::ancestorKnown(memoryBlock, origId, valId, /*includeSelf=*/true)) {
            caseProcessor.stageOrReleaseForRefusedDeposit(memoryBlock, origId, valId);
            return;
        }

        // Site H — the int validity blacklist, scanned over every ancestor at the
        // entry gates (`filteredScope`). A blacklist entry at any ancestor scope
        // filters every descendant scope (deeper scopes inherit the filter
        // because they carry strictly more assumptions).
        if (filteredScope) return;

        // Implied OR or implication (D-771): a
        // rule-derived OR, or a rule-derived or compiled ground implication
        // (an OR of its premises' negations and its head), one of whose
        // disjuncts is already a known statement at this scope or an ancestor
        // follows from that row. It opens no case (D-438), its rules either
        // rewrite the row or meet it as a literal contradiction, and while no
        // rule of the block reads its compact as a premise nothing else reads
        // it. A disjunct that is true without being a row does not count.
        // Goals, inert facts, assumptions and premises keep their rows. The
        // refusal carries the or-branch resolution signal (I-174) like Site F.
        const bool impliedOrigin = parameters.trackHistory
            ? (origin.present && (origin.tag == OriginTag::implication || origin.tag == OriginTag::compilation))
            : (impliedRefusableOrigin
                || (origin.present && (origin.tag == OriginTag::implication || origin.tag == OriginTag::compilation)));
        if (!parameters.compressor_mode && replayKinds == 0
            && (status == 0 || status == 1 || status == 3)
            && impliedOrigin
            && !integrationPremise && !conjecturePremise
            && caseProcessor.compactStatementImplied(expr, valId, memoryBlock)) {
            caseProcessor.stageOrReleaseForRefusedDeposit(memoryBlock, origId, valId);
            return;
        }
    }

    if (valId == NameMap::MAIN_ID && tryApplyPrecompiledStoreArrival(expr, origId, memoryBlock, status,
            involvedLevels, involvedLevelCount, origin, doNotDisintegrate, replayKinds, registeredOut)) {
        return;
    }

    // The canonical door: only the class-canonical form of a deposit is
    // admitted. For every status except a goal (2) and every shape except
    // the two equality shapes (goal closure is literal and neither shape is
    // ever multiplied) and anchors (a scope identity, I-53), the text is
    // rewritten under the maintained complete class view at its scope.
    // Raw scope identities remain separate from the deposited text. A
    // changed deposit: (1) ends when the canonical form is already known at
    // this scope or a strict ancestor — the same Site-F refusal as for the
    // raw text, tested by canonicalFormAtScope as soon as the canonical
    // text exists and before it builds any equality evidence, releasing
    // the or-branch resolution signal for BOTH ids (I-174); (2) otherwise
    // keeps the RAW text's producer history line (Rule 16 — the canonical
    // form's bridge below terminates on it) and, for a local status, ships
    // that line to mailOut so a receiver's chapter walk terminates on it
    // too (the D-286 ship — the raw form never becomes a delta row, so
    // fillMailOut would never carry it); (3) proceeds with the canonical
    // text, its origin replaced by ONE `equality1` bridge (deps[0] = raw
    // form at this scope, then each applied `(=[member,canonical])` cited
    // where its row lives)
    // when the canonical form has no history row yet (the I-34 gate), and
    // its level run = the deposit's levels ∪ the applied pairs' class
    // levels. `applyEquiClasses` still multiplies the registered canonical
    // form into its orbit, so a literal non-equality goal closes from the
    // product in the same standardProcessing call. The canonical text and
    // every span the rest of the door reads from it ride the string-tier
    // arena under this function-level scope; every nested scope the
    // deposit paths open rewinds above it (LIFO).
    static constexpr int32_t kDoorLevelCap = 256;
    assert(involvedLevelCount <= kDoorLevelCap
        && "addExprToMemoryBlock: level run exceeds kDoorLevelCap");
    int doorLevels[kDoorLevelCap];
    int32_t doorLevelN = involvedLevelCount;
    for (int32_t li = 0; li < involvedLevelCount; ++li) doorLevels[li] = involvedLevels[li];
    OriginDep bridgeDeps[1 + ExecutionParameters::MAX_ARITY];
    TransientOrigin doorOrigin = origin;
    // A deposit the door REWRITES under an equality of this LB's own is this
    // LB's class product — an equality1 rewrite performed here — so it flips
    // to a LOCAL derivation whatever the arrival status: the canonical form
    // registers local (visible to the main-goal discharge's delta and to
    // fillMailOut) and the raw form's producer line ships to mailOut with it,
    // exactly the history an applyEquivalenceClass product leaves behind. A
    // rewrite licensed only by mailed equalities stays the sender's
    // knowledge and keeps the arrival's locality. A mailed fact that
    // canonicalizes onto a main goal's literal text under a local hypothesis
    // would otherwise sit in the registry as the sender's non-local row,
    // never discharge the goal, and Site-F-refuse the local derivation of
    // the same text.
    bool rewriteIsLocal = false;
    const unsigned doorStrSlot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : scratchArenas().slotCount() - 1;
    ScratchArena& doorStrArena = scratchArenas().forSlot(doorStrSlot);
    ScratchScope doorStrScope(doorStrArena);
    const int32_t doorCanonBucket = parameters.skip_eq_classes ? 0
        : memoryBlock.canonicalEquivalenceClassesMap.lookup(valId);
    const bool doorHasCanonClasses = doorCanonBucket != 0
        && memoryBlock.canonicalEquivalenceClassesMap.runLen(doorCanonBucket) > 0;
    if (status != 2 && doorHasCanonClasses
        && !canonicalizer.isEquality(expr) && !canonicalizer.isNegatedEquality(expr)) {
        RT_SCOPE_HERE("DOOR_CANONICALIZE");
        // Site F's exemptions hold for the canonical text too: a compressor
        // deposit or a replay is never refused as known.
        const bool refuseKnownCanonical = !parameters.compressor_mode && replayKinds == 0;
        const CanonicalForm cf = canonicalizer.canonicalFormAtScope(
            expr, validityName, memoryBlock, doorStrArena,
            doorLevels, doorLevelN, kDoorLevelCap, /*rewriteEqualities=*/false,
            /*collectEvidence=*/true, /*collectLevels=*/true, refuseKnownCanonical);
        if (cf.changed) {
            // Known canonical form -> the deposit ends here: no row, and
            // the door writes no history line for the new raw spelling
            // (nothing will cite it); a mail arrival's line was merged into
            // exprOriginMap by the absorb before its statement reached the
            // door and stays as an uncited row. Both ids carry the
            // or-branch resolution signal. The canonicalizer tested it
            // before building any equality evidence, so the refused result
            // carries none.
            if (cf.knownDeposit != 0) {
                caseProcessor.stageOrReleaseForRefusedDeposit(memoryBlock, origId, valId);
                caseProcessor.stageOrReleaseForRefusedDeposit(memoryBlock, cf.knownDeposit, valId);
                return;
            }
            for (int32_t k = 0; k < cf.eqN; ++k) {
                if (cf.eqLocal[k]) rewriteIsLocal = true;
            }
            const int originCap = parameters.compressor_mode
                ? parameters.compressor_max_origins_per_expr
                : parameters.max_origin_per_expr;
            if (parameters.trackHistory) {
                if (origin.alreadyStored) {
                    assert(proofHistory.originRowExists(memoryBlock, expr, validityName)
                        && "addExprToMemoryBlock: canonical door rewrote an alreadyStored deposit with no history row");
                } else {
                    // A rewritten deposit without a producer line would leave
                    // the bridge citing a form no chapter can resolve
                    // (buildStack: no origin found) — surface the site here.
                    assert(origin.present
                        && "addExprToMemoryBlock: canonical door rewrote a deposit that carries no origin line");
                    assert(origin.tag != OriginTag::COUNT);
                    addOriginEncoded(memoryBlock.exprOriginMap, memoryBlock.originInterner,
                        expr, validityName, origin.tag, origin.deps, origin.depN, originCap);
                }
                // A canonical form that registers local mails; the raw form
                // never becomes a delta row, so its line ships from here (the
                // D-286 ship) whenever the registered row will be local.
                if (status == 0 || status == 1 || rewriteIsLocal) {
                    proofHistory.copyOriginRowsToMailOut(memoryBlock, expr, validityName, originCap);
                }
                if (!proofHistory.originRowExists(memoryBlock, cf.text, validityName)) {
                    const int bridgeN = 1 + cf.eqN;
                    assert(bridgeN <= 1 + ExecutionParameters::MAX_ARITY
                        && "addExprToMemoryBlock: bridge dep run exceeds cap");
                    bridgeDeps[0] = OriginDep{ expr, validityName };
                    for (int32_t bk = 0; bk < cf.eqN; ++bk) {
                        // The cite scope may be a NameMap decode; the mints
                        // below (canonical text, its argument ids) precede
                        // the bridge write, so copy it onto the string tier
                        // (I-3).
                        const StrSpan cite = proofHistory.findEqualityCiteScope(
                            memoryBlock, cf.eqJust[bk], validityName);
                        const ScratchString citeHold =
                            ScratchString::copyFrom(doorStrArena, cite.ptr, cite.len);
                        bridgeDeps[1 + bk] = OriginDep{ cf.eqJust[bk], StrSpan(citeHold) };
                    }
                    doorOrigin = TransientOrigin{
                        true, OriginTag::equality1, bridgeDeps, bridgeN, /*alreadyStored=*/false };
                } else {
                    // Canonical target already documented — no second line
                    // (the I-34 gate); the door registers with no origin write.
                    doorOrigin = TransientOrigin{};
                }
            }
            expr = cf.text;
            origId = memoryBlock.nameMap.encode(expr);
        }
    }
    involvedLevels = doorLevels;
    involvedLevelCount = doorLevelN;

    // Passed fast checks — now do full encoding for axed var check + downstream.
    // Span twin: parse + encode in one pass off the stable expr/validityName
    // buffers, no intermediate EncodedExpression heap.
    IntEncodedExpr ie =
        encodeExpression(expr, validityName, memoryBlock.nameMap, origId, valId);
    if (registeredOut != nullptr) *registeredOut = ie;

    // Axed-variable containment: a deposit carrying an x-copy name in any
    // argument slot is dropped — the copies exist to serve as anchor-premise
    // completions, never to breed derived x-facts. Flag-gated exception
    // (D-234, parameters.axed_anchor_exception,
    // default off): a POSITIVE anchor-category statement passes — an
    // anchor-bridge rule firing on the x-copied batch anchor derives an
    // external anchor's x-form (e.g. (AnchorPeano[1,x2,3,4,5,x6]) from
    // (AnchorIncubator3[1,x2,3,4,5,x6,x7,8,9])), and that form must be a
    // live statement so external-anchor-premise rules can bind element
    // arguments at anchor slot values. Off by default because a live
    // x-anchor opens the whole external anchor's rule universe at
    // x-arguments and explodes the batch runtime. Negated anchor forms stay
    // filtered even when enabled: a derived negated x-anchor at main would
    // pair against the positive form as a spurious premise-inconsistency
    // (D-236).
    if (!(parameters.axed_anchor_exception && ie.isAnchor && !ie.negation)) {
        for (NameId a = 0; a < ie.arity; ++a) {
            if (memoryBlock.intAxedVariables.contains(ie.argFullId[a])) return;
        }
    }


    // Past the span-native fast paths (Site F/H dedupe, axed-var scan).
    // The deeper deposit paths are span-native now: disintegrateExpr2 /
    // checkForEquivalence / checkNecessityForEquality / prepareIntegration /
    // updateAdmissionMap3 all take StrSpan, and the DisintProducts channels are
    // consumed directly -- no expr / validity std::string is materialized here.

    const NameId classValidityId = valId; // write site
    if (memoryBlock.equivalenceClassesMap.lookup(classValidityId) == 0)
    {
        // Open an empty bucket for this validity (the cold-map form of the
        // former `map[id] = {}`) so a never-filled scope still appears as a
        // 0-class row in the dump, exactly as the std::map seeding did.
        memoryBlock.equivalenceClassesMap.inner().assignRun(classValidityId, nullptr, nullptr, 0);
        // eqClassSttmntIndexMapMap is flattened to a byte-key map
        // (bytes(validityId ++ memberIds) -> waterline); there is no
        // per-validity inner map to pre-create — entries install on first
        // upsert (the prior empty-map seeding + its assert had no flat analog).
    }


    if (status == 2) {
        // Invariant: a toBeProved entry whose body args contain
        // it_/int_ names is class-rewritable by sanitizeToBeProved,
        // and class-rewritable goals never participate in induction
        // discharge. Therefore they must NOT carry an auxy index.
        // Auxies are reserved for induction-discharge bookkeeping
        // and the class-rewrite path bypasses that bookkeeping by
        // construction. Mixing the two means a sanitize pass would
        // rewrite a TBP body while a parallel auxy expects the
        // pre-rename form, breaking the induction discharge contract.
        {
            bool hasItInt = false;
            StrSpan assertArgs[ExecutionParameters::MAX_ARITY];
            const int assertArgN = getArgsSpans(expr, assertArgs, ExecutionParameters::MAX_ARITY);
            for (int ai = 0; ai < assertArgN; ++ai) {
                const StrSpan& a = assertArgs[ai];
                if (isDisintegrationWitnessShape(a) || isItLevShape(a)) {
                    hasItInt = true;
                    break;
                }
            }
            assert((!hasItInt || auxyIndex < 0) &&
                   "toBeProved entry with it_/int_ args must have empty auxies "
                   "(auxies are for induction discharge; class-rewrite path is "
                   "disjoint from induction).");
        }

        // Packed goal key — origId/valId were encoded at function entry, so
        // the goal write mints nothing new.
        const int64_t pkTBP = packStatementKey(origId, valId);
        if (valId == NameMap::MAIN_ID) memoryBlock.hadMainGoal = true;

        const int32_t tbpExistingId = memoryBlock.intToBeProved.lookup(pkTBP);
        if (tbpExistingId != 0) {
            if (auxyIndex >= 0) {
                memoryBlock.intToBeProved.insertSorted(pkTBP, auxyIndex);
            }
        }
        else {
            if (auxyIndex >= 0)
                memoryBlock.intToBeProved.insertSorted(pkTBP, auxyIndex);
            else
                memoryBlock.intToBeProved.assignSet(pkTBP, nullptr, 0);

            {
                RT_SCOPE_HERE("DOOR_GOAL_CHECK_NECESSITY");
                // A new goal is visited against every chain.
                integrationProcessor.checkNecessityForEqualityNoDrain(expr, memoryBlock, validityName, 1, 1);
            }
            // A goal shaped like a deferred OR head or matching a held negated
            // contrapositive's head is an event of its demand-side build
            // (D-597, D-1164).
            if (DemandBuiltRuleRegistry::instance().hasOrTrigger(expr, DemandBuiltTrigger::Goal)
                || hasHeldNegatedContrapositiveTrigger(memoryBlock, expr, DemandBuiltTrigger::Goal)) {
                memoryBlock.pendingDeferredOrEvents.push_back(pkTBP);
            }
        }
        // A goal `x = x` holds by reflexivity. A join batch stores no deposit
        // of that shape, so the goal's registration writes the row that
        // closes it (D-866).
        if (parameters.inference_engine == InferenceEngine::join && gl::isReflexiveEquality(expr)) {
            StrSpan sides[2];
            const int32_t sideN = getArgsSpans(expr, sides, 2);
            assert(sideN == 2);
            (void)sideN;
            equivalenceProcessor.registerReflexiveWitness(memoryBlock, sides[0]);
        }

        StrSpan argSpans[ExecutionParameters::MAX_ARITY];
        const int argSpanN = getArgsSpans(expr, argSpans, ExecutionParameters::MAX_ARITY);
        // Sorted-unique stack run over argSpans (ascending == the former std::set
        // order, the prepareIntegration span core's precondition), 0% heap.
        StrSpan unchRun[ExecutionParameters::MAX_ARITY];
        int32_t unchN = 0;
        for (int ai = 0; ai < argSpanN; ++ai) {
            const StrSpan v = argSpans[ai];
            int32_t lo = 0, hi = unchN; bool dup = false;
            while (lo < hi) {
                const int32_t mid = (lo + hi) / 2;
                const int c = compareSpans(unchRun[mid], v);
                if (c == 0) { dup = true; break; }
                if (c < 0) lo = mid + 1; else hi = mid;
            }
            if (dup) continue;
            assert(unchN < ExecutionParameters::MAX_ARITY
                && "prepareIntegration: unchangeable args exceed MAX_ARITY");
            for (int32_t z = unchN; z > lo; --z) unchRun[z] = unchRun[z - 1];
            unchRun[lo] = v; ++unchN;
        }
        {
            RT_SCOPE_HERE("DOOR_PREPARE_INTEGRATION");
            // The goal door: the prepared expression is the goal itself, so a
            // positive `=` goal is typed on the spot (I-267).
            integrationProcessor.prepareIntegrationNoDrain(expr, unchRun, unchN, memoryBlock, validityName, expr,
                               /*typedEqualityGoal=*/true);
        }
        const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(extractExpressionSpan(expr));

        if (cfg != nullptr && !cfg->inputIndices.empty()) {
            RT_SCOPE_HERE("DOOR_UPDATE_ADMISSION3");
            admissionMemory.updateAdmissionMap3NoDrain(expr,
                memoryBlock,
                parameters.inductionMaxAdmissionDepth,
                parameters.inductionMaxSecondaryNumber,
                true);
        }
        return;
    }
    else {
        if (parameters.trackHistory && doorOrigin.present && !doorOrigin.alreadyStored) {
            RT_SCOPE_HERE("DOOR_ORIGIN_WRITE");
            assert(doorOrigin.tag != OriginTag::COUNT);
            addOriginEncoded(memoryBlock.exprOriginMap, memoryBlock.originInterner, expr, validityName, doorOrigin.tag, doorOrigin.deps, doorOrigin.depN, (parameters.compressor_mode ? parameters.compressor_max_origins_per_expr : parameters.max_origin_per_expr));
        }

        // Statuses 0/1/3/5 reach here (status 2 returned above).
        // Status 0/1 (local derivations) always
        // disintegrate. status 3 (external-mail / non-local absorb) is
        // admitted to disintegrateExpr2 ONLY for the RULE-CARRIER
        // shapes: an implication carrier (a compact "(implication<N>...)"
        // or a configured implication definition such as "(primeseq[...])")
        // and a negated compact existence "!(existence<N>...)" (a universal in
        // De-Morgan clothing — disintegrating it installs its universal
        // rule and mints NO witnesses; witness minting belongs to the
        // positive existence opening). A plain mail statement/fact must
        // NOT be disintegrated under status=3: disintegrating it mints
        // fresh it_/int_ names, which (a) overflows the static
        // MAX_NAME_IDS cap (prover.hpp assert) and (b) drives the
        // non-convergence runaway. Status 5 (flag-5 relay arrival,
        // D-284) IS admitted with witness minting: the
        // sender's disintegration parked this compact's products for lack
        // of admission demand, and this receiver may hold the demand. The
        // mint volume stays bounded — only parked compacts are relayed,
        // products remain demand-gated (Pass B parks undemanded ones
        // here exactly like local derivations), and a status-5
        // disintegration never re-stages a relay (no cascade). Without the negated-existence
        // admission, a descendant LB receives a universal premise (e.g.
        // an induction step sub-LB inheriting "7 has no predecessor")
        // as a bare statement whose rule can then never meet the
        // descendant-local facts it must refute — the ancestor's rule
        // copy cannot see child-local typings, mail flows only
        // parent->children (I-57). The guard is OUTSIDE
        // disintegrateExpr2 (at this call site), not at the
        // in-disintegrate variable-admission point.
        {
            // disintegrateExpr2's bool output, consumed after the stmts loop to
            // flag expr's intKnownStatements entry for cFE.
            bool fullDisintegrationHappened = false;

            // Implication rule carrier = a compact "(implication<N>[...])"
            // (the compileImplicationToCompact form) or a configured
            // definition whose whole body is one implication ("primeseq"):
            // that public name IS its rule's compact form, so an inherited
            // instance is the only carrier its rule has
            // (D-467).
            const bool isCompactImplication = gl::CompactExpressionSyntax::isCompactImplicationSpan(expr)
                || isConfiguredImplicationCarrier(expr);

            // Negated compact existence = literal "!(existence" followed by
            // a digit — the second rule-carrier shape admitted at status 3.
            const bool isNegatedExistence =
                expr.len > 11 && startsWithSpan(expr, "!(existence", 11)
                && expr.ptr[11] >= '0' && expr.ptr[11] <= '9';

            // Or-uniqueness gate: an or<N> deposit whose processing identity already
            // has a fully-processed representative at this scope stays a
            // PASSIVE statement — registered below and multiplied by
            // applyEquiClasses like any statement, but never disintegrated
            // (no K/subset-exclusion compacts, no cohort, no ordis park),
            // on every entry path (local and the flag-5 relay alike).
            // Ordered before checkForEquivalence so a suppressed OR skips
            // the general completed-expression lookup.
            const bool orCompactDeposit = gl::CompactExpressionSyntax::isOrCompactSpan(expr);
            // An inherited OR is recognized by category, as OR exclusion and
            // case processing are: a configured definition compiled as
            // category or (a disjunction under its public name, such as a
            // logic gate) is eligible like an or<N> compact. The
            // or-uniqueness gate below stays with the numbered spelling.
            const bool inheritedOrEligible = status == 3
                && (orCompactDeposit || definitions.staticImage().isConfiguredOr(expr))
                && caseProcessor.hasOrProofWork(memoryBlock);
            const bool statusAllowsDisintegration = status != 3
                || isCompactImplication || isNegatedExistence
                || inheritedOrEligible;
            bool orEquiDuplicate = false;
            if (orCompactDeposit && !doNotDisintegrate) {
                RT_SCOPE_HERE("DOOR_OR_EQUI_GATE");
                orEquiDuplicate =
                    caseLedger.orEquiRepresentativeRecorded(memoryBlock, expr, validityName);
            }
            // Suppress disintegration when an equivalence-class variant of
            // this expression is already a registered statement (skip when
            // status forbids disintegration, a replay forces disintegration, or
            // Fast Path A / OR-uniqueness gate already covers the shape).
            bool cfeEq = false;
            const bool isInertDeposit = !orCompactDeposit
                && (replayIntegrationDepth < 0 || (replayKinds & 2) == 0)
                && disintegrationProcessor.isInertForDisintegration(expr, integrationPremise);
            const bool skipCfeForCoveredShape =
                isInertDeposit
                || (orCompactDeposit && memoryBlock.overallHashMemory.rejectedMapOrdis2.empty());
            const bool checkCfeForProduction =
                !doNotDisintegrate && !orEquiDuplicate
                && statusAllowsDisintegration && replayKinds == 0 && !skipCfeForCoveredShape;
            if (checkCfeForProduction) {
                RT_SCOPE_HERE("DOOR_CHECK_EQUIVALENCE");
                cfeEq = equivalenceQueries.checkForEquivalence(expr, validityName, memoryBlock, origId, valId);
            }
            const bool willDisintegrate =
                !doNotDisintegrate && !orEquiDuplicate && (replayKinds != 0 || !cfeEq)
                && statusAllowsDisintegration;
            // Hoist the two return channels ABOVE the if/else so both branches
            // fill ONE `out` (per-slot arena, freed per task); consumed directly
            // below via forEachSorted (no std::set<EWV> edge-materialization).
            const unsigned deSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
            DisintProducts out(&genScratchArenas().forSlot(deSlot));
            if (willDisintegrate)
            {
                // Ordinary inherited ORs require recipient proof work.
                // Other status-3 shapes remain limited to the two existing
                // rule carriers; local and flag-5 deposits retain their doors.
                assert(isCompactImplication || isNegatedExistence
                    || inheritedOrEligible
                    || status == 0 || status == 1 || status == 5);
                // In a strong step block a fresh (`replayKinds == 0`) existence
                // that is an instance of the head of the strong hypothesis or
                // of its multiplication catcher, at a bound value where that
                // rule may stand, is taken apart like a fired head: its split
                // is forced. It is no hypothesis shot (no `_if_` scope, no
                // `hypothesisShots` entry), so `recursionHead` stays as it
                // came. Targeted replays (`replayKinds != 0`) were parked by
                // the non-forced path and must return to it so algebra-only
                // replays (`(replayKinds & 1) != 0 && (replayKinds & 2) == 0`)
                // never enter `disintegrateExpr2NoDrain(..., forceDeep=true)` (which asserts
                // `value.parent != 0 || replayKinds == 0 || (replayKinds & 2) != 0`
                // and mints no algebra witnesses) and integration replays keep
                // their receipt and trial state. Before the hypothesis is
                // installed (`recursionAuxyImplId` 0) no rule names a head
                // (D-1025).
                bool hypothesisHeadInstance = false;
                if (memoryBlock.strongStepBlock && memoryBlock.recursionAuxyImplId != 0
                    && status != 0 && !recursionHead && replayKinds == 0
                    && expr.len > 0 && expr.ptr[0] == '(') {
                    const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(extractExpressionSpan(expr));
                    if (entity != nullptr && entity->category == EntityCategory::Existence) {
                        hypothesisHeadInstance = gl::HypothesisFiringGate::headInstanceStands(
                                memoryBlock.ruleInterner.decodeView(memoryBlock.recursionAuxyImplId),
                                /*product=*/false, expr, memoryBlock.level)
                            || (memoryBlock.recursionProductImplId != 0
                                && gl::HypothesisFiringGate::headInstanceStands(
                                    memoryBlock.ruleInterner.decodeView(memoryBlock.recursionProductImplId),
                                    /*product=*/true, expr, memoryBlock.level));
                    }
                }
                {
                    RT_SCOPE_HERE("DOOR_DISINTEGRATE");
                    fullDisintegrationHappened = disintegrationProcessor.disintegrateExpr2NoDrain(expr,
                            memoryBlock,
                            iteration,
                            status == 0 || recursionHead || hypothesisHeadInstance,
                            validityName,
                            out,
                            /*trackHistoryLocal=*/true,
                            allowOrDisintegration,
                            involvedLevels, involvedLevelCount,
                            allowOrProbe, replayKinds, status == 5, replayIntegrationDepth,
                            recursionHead, integrationPremise, conjecturePremise);
                }
                // First representative: record the or's full processing so
                // later equi variants at this scope stay passive (the
                // or-uniqueness gate above).
                if (orCompactDeposit) {
                    caseLedger.recordProcessedOr(memoryBlock, origId, valId, !parameters.skip_eq_classes);
                }
                // Uniform admission — no not-self-returned exemption: a fully
                // disintegrated deposit (e.g. a broadcast theorem compact
                // decomposed into its rule) is OFFERED to the one admission
                // door like any statement. The channel dedups on the
                // composite key, so a self-returned expr makes this a no-op;
                // a not-self-returned expr joins the stmts loop below and is
                // admitted (row + levels) or refused by the door's gates —
                // never row-stamped outside admission. A PARTIALLY
                // disintegrated deposit is deliberately NOT offered: it must
                // stay re-processable (a row would Site-F-block the retry of
                // its unwitnessed existences).
                if (fullDisintegrationHappened) {
                    out.statements.append(expr, validityName);
                }
                if (memoryBlock.theoremStoreBlock) {
                    if (StoreArrivalCapture* cap = TheoremStore::activeArrivalCapture()) {
                        bool singleSelf = fullDisintegrationHappened
                            && out.statements.count() == 1
                            && out.orSources.count() == 0
                            && out.relayCompacts.count() == 0
                            && out.unconditionalOrdis.count() == 0
                            && out.hypothesisDemands.count() == 0
                            && out.successorDemands.count() == 0;
                        if (singleSelf) {
                            out.statements.forEachSorted([&](StrSpan stExpr, StrSpan stVal) {
                                if (!equalSpans(stExpr, cap->compact)
                                    || !equalSpans(stVal, StrSpan("main", 4))) {
                                    singleSelf = false;
                                }
                            });
                        }
                        if (!singleSelf) cap->usable = false;
                    }
                }
                // Flag-5 relay staging (D-284): the highest
                // uncovered existence groups' compacts await a flag-5 mail
                // deposit so a demand-holding descendant can disintegrate
                // them. LOCAL deposits only — a mailed carrier (status 3/5)
                // never re-stages (delivery already reached all descendants);
                // main scope only (I-26). The NameMap mint is single-threaded
                // per LB (worker claim / post-join drain).
                if ((status == 0 || status == 1)
                    && equalSpans(validityName, StrSpan("main", 4))) {
                    out.relayCompacts.forEachSorted(
                        [&](StrSpan rc, StrSpan rcValidity) {
                            (void)rcValidity;
                            memoryBlock.stagePendingRelay(
                                memoryBlock.nameMap.encode(rc), iteration,
                                involvedLevels, involvedLevelCount);
                        });
                    // Unconditional-ordis staging
                    // (D-528): an OR reached by
                    // unfolding a conjecture premise ships with flag 6, so
                    // every descendant with proof work opens its case split.
                    // Only the premise's own seeding (status 0) marks such ORs;
                    // a receiver never re-stages one.
                    out.unconditionalOrdis.forEachSorted(
                        [&](StrSpan orStmt, StrSpan orValidity) {
                            assert(equalSpans(orValidity, StrSpan("main", 4))
                                && "addExprToMemoryBlock: an unconditional-ordis OR is published at main");
                            memoryBlock.stageUnconditionalOrdis(
                                memoryBlock.nameMap.encode(orStmt));
                        });
                }
            }
            else
            {
                out.statements.append(expr, validityName);
            }

            {
            RT_SCOPE_HERE("DOOR_IMPLICATIONS_WALK");
            out.implications.forEachSortedWithSource([&](StrSpan impStr, StrSpan impValidity,
                                                         StrSpan carrier)
            {
                RT_SCOPE_HERE("DOOR_INSTALL_IMPLICATION");
                // The per-implication install — the canonical gate, the
                // status-selected instances, the D-274 row, both indexes —
                // lives in installExpandedImplication. The mail-out contract
                // stays MAIN-ONLY (I-26): a disintegration-recovered
                // implication is neither re-broadcast nor re-compacted here
                // (a locally derived one carries its compact form in
                // `expressions`, a mail-recovered one IS the statement being
                // disintegrated; recordPendingCompaction here would fan out).
                compactRuleProcessor.installExpandedImplicationNoDrain(memoryBlock, impStr, impValidity, carrier,
                    status, iteration, involvedLevels, involvedLevelCount,
                    expr, validityName);
            });
            } // RT_SCOPE DOOR_IMPLICATIONS_WALK

            if (out.implications.count() > 0)
            {
                RT_SCOPE_HERE("DOOR_GOALS_CHECK_NECESSITY");
                integrationProcessor.rescanGoalsAgainstNewChainsNoDrain(memoryBlock);
            }

            // Process statements — each carries its own validity name (normal
            // stmts have parent validity, OR branches have branch validity).
            bool classesMutatedInWalk = false;
            const int32_t walkStartUsesVersion = memoryBlock.lbMemory.canonicalUses.version;
            const uint32_t walkStartKnownEpoch = memoryBlock.intKnownStatements.inner().insertEpoch();
            const int32_t walkStartKnownCount = memoryBlock.intKnownStatements.count();
            RT_SCOPE_HERE("DOOR_STATEMENTS_WALK");
            out.statements.forEachSorted([&](StrSpan evOrig, StrSpan evValidity)
            {
                RT_SCOPE_HERE("DOOR_STATEMENT_ROW");
                // No statement of a join batch states `x = x`: a
                // disintegration product of that shape ends here like such a
                // deposit at the entry (D-864), with the
                // same or-branch resolution signal (I-174).
                if (parameters.inference_engine == InferenceEngine::join
                    && gl::isReflexiveEquality(evOrig)) {
                    // Two statements: the mint order is fixed, not left to
                    // the argument evaluation order.
                    const NameId refusedId = memoryBlock.nameMap.encode(evOrig);
                    const NameId refusedScope = memoryBlock.nameMap.encode(evValidity);
                    caseProcessor.stageOrReleaseForRefusedDeposit(memoryBlock, refusedId, refusedScope);
                    return;
                }
                const bool sameAsInput = equalSpans(evOrig, expr)
                    && equalSpans(evValidity, validityName);
                // A theorem-store block records only the circulated top-level compacts
                // passed to TheoremStore::install. Auxiliary disintegration products
                // (supporting implications, contrapositives) install their rules above
                // under the owner's carrier without entering the store block's known
                // statement table, so a later direct install of that auxiliary compact
                // never hits Site F with an empty ArrivalCatalog plan.
                if (memoryBlock.theoremStoreBlock && !sameAsInput) return;
                // A replay does not change an already-known source carrier's locality.
                // Its newly materialized products still use ordinary local admission.
                if (replayKinds != 0 && sameAsInput
                    && gl::StatementKnowledge::ancestorKnown(memoryBlock, origId, valId, true)) return;
                const bool evIsEq = canonicalizer.isEquality(evOrig);
                const unsigned foSlot = gl::WorkerContext::coreId() >= 0
                    ? static_cast<unsigned>(gl::WorkerContext::coreId()) : genScratchArenas().slotCount() - 1;
                ScratchArena& foArena = genScratchArenas().forSlot(foSlot);
                ScratchArena& foStrArena = scratchArenas().forSlot(foSlot);
                std::optional<ScratchScope> foScope;
                std::optional<ScratchScope> foStrScope;
                OriginDep frontDeps[ExecutionParameters::kMaxOriginDeps];
                TransientOrigin frontTO{};
                if (parameters.trackHistory && evIsEq) {
                    foScope.emplace(foArena);
                    foStrScope.emplace(foStrArena);
                    int64_t pkEv = 0;
                    const bool evHasKey = lookupOriginKey(memoryBlock.originInterner,
                        evOrig, evValidity, pkEv);
                    assert(evHasKey);
                    (void)evHasKey;
                    const int32_t oidOrigin = memoryBlock.exprOriginMap.lookup(pkEv);
                    assert(oidOrigin != 0 && memoryBlock.exprOriginMap.runLen(oidOrigin) > 0);
                    int32_t foBlen = 0;
                    const char* foBytes = memoryBlock.exprOriginMap.peekRecordBytes(
                        oidOrigin, 0, foBlen, foArena);
                    const IdOriginBlobView foView = viewIdOriginBlob(foBytes, foBlen);
                    int frontDepN = 0;
                    for (int32_t d = 0; d < foView.depN; ++d) {
                        assert(frontDepN < ExecutionParameters::kMaxOriginDeps && "front origin chain exceeds kMaxOriginDeps");
                        StrSpan eSpan, vSpan;
                        decodeOriginKeyCopy(idOriginDepAt(foView, d),
                            memoryBlock.originInterner, eSpan, vSpan, foStrArena);
                        frontDeps[frontDepN++] = { eSpan, vSpan };
                    }
                    frontTO = TransientOrigin{
                        true, static_cast<OriginTag>(foView.tag), frontDeps, frontDepN };
                }

                // `addStatement` is the single statement-add door.
                // It dispatches internally to `addEquality` /
                // `addNegatedEquality` for equality-shaped inputs and
                // sets the expression's `registered` membership bit.
                {
                    // Locality: local statuses register everything local.
                    // A flag-5 relay arrival (status 5) splits per statement
                    // (D-284): the CARRIER itself registers
                    // non-local — only local delta rows reach fillMailOut, so
                    // it is structurally never re-forwarded (delivery already
                    // reached every descendant) — while its disintegration
                    // products are THIS LB's own derivations (witnesses
                    // minted here) and register local, mailable and visible
                    // to the local-delta request batches.
                    const bool isCarrier = (status == 5) && sameAsInput;
                    const bool isLocal = (status == 0 || status == 1)
                        || (status == 5 && !isCarrier)
                        || rewriteIsLocal;

                    // Id-form out-param on the per-slot gen-scratch arena —
                    // addStatement is void now (PagedVector is non-movable, cannot
                    // be returned). Page-tier buffer; coexists with addStatement's
                    // own gen-scratch usage on this slot (each tracks its own pages).
                    const unsigned addedSlot = (gl::WorkerContext::coreId() >= 0)
                        ? static_cast<unsigned>(gl::WorkerContext::coreId())
                        : genScratchArenas().slotCount() - 1;
                    ScratchArena& addedArena = genScratchArenas().forSlot(addedSlot);
                    DirtyState addedDirty = DirtyState::Clean;
                    PagedVector<IntEncodedExpr> added(&addedArena, &addedDirty);
                    {
                        RT_SCOPE_HERE("DOOR_ADD_STATEMENT");
                        const bool evIsNegEq = !evIsEq && canonicalizer.isNegatedEquality(evOrig);
                        const bool classesChangedInWalk = classesMutatedInWalk
                            || (memoryBlock.lbMemory.canonicalUses.version != walkStartUsesVersion);
                        const bool knownChangedInWalk =
                            (memoryBlock.intKnownStatements.inner().insertEpoch() != walkStartKnownEpoch)
                            || (memoryBlock.intKnownStatements.count() != walkStartKnownCount);
                        const bool passAlreadyCanonical = sameAsInput && !evIsEq && !evIsNegEq
                            && !classesChangedInWalk && !parameters.skip_eq_classes && status != 2;
                        const bool passAlreadyCheckedAncestor = sameAsInput && !parameters.compressor_mode
                            && replayKinds == 0 && !classesChangedInWalk && !knownChangedInWalk;
                        addStatementNoDrain(evOrig, memoryBlock, isLocal,
                            involvedLevels, involvedLevelCount, frontTO,
                            evValidity, added, out.orSources.contains(evOrig, evValidity), convergenceMailOut,
                            nullptr, sameAsInput ? &ie : nullptr, /*scopeInitialized=*/sameAsInput,
                            passAlreadyCanonical, passAlreadyCheckedAncestor);
                        if (evIsEq) classesMutatedInWalk = true;
                    }

                    // Consume `added` in emission order and decode each row at
                    // the consumption edge. Its (original, validity) is copied into a per-row
                    // string-scratch ScratchString (byte-identical to nameMap.decode,
                    // on the string tier) rather than a heap std::string; the string
                    // tier is disjoint from the NameMap / interner cold tables the
                    // consumers mint into, so the StrSpan handed to each consumer
                    // survives those mints where a raw decodeView span would dangle
                    // (I-3 / I-138). The byte-bump merge window preserves the
                    // caller's scratch lifetime; each string window reclaims
                    // its two copies after the row's consumers finish.
                    ScratchScope addedMergeScope(addedArena);
                    // An induction admission serves a product of this
                    // disintegration only when the disintegrated original has
                    // numbers as its only arguments (I-285), none of them
                    // repeated (D-530); the
                    // deposit itself and a deposit that is not disintegrated
                    // propagate as before.
                    const bool inductionAllowed = !willDisintegrate
                        || (equalSpans(evOrig, expr) && equalSpans(evValidity, validityName))
                        || (hasOnlyNumberArguments(expr) && !hasRepeatedArgument(expr));
                    // In a block whose weak hypothesis install split identical
                    // goals by premise, the statement fill reads which
                    // decimal variables and forced-witness levels the arriving
                    // expression names (D-579)
                    // and whether its free arguments are all numbers, the gate
                    // of an int scope's start (D-578).
                    uint64_t arrivingVariables = 0;
                    uint64_t arrivingLevels = 0;
                    bool arrivingNumbersOnly = true;
                    // A copy bound to the second twin premise counts `rec2`,
                    // the name of the twin partner's predecessor, as its `rec`
                    // (D-589).
                    bool arrivingTwinNumbersOnly = true;
                    if (!added.empty() && memoryBlock.premiseSplitFiled) {
                        signatureTokenSets(expr, arrivingVariables, arrivingLevels);
                        arrivingNumbersOnly = hasOnlyNumberFreeArguments(expr);
                        if (memoryBlock.twinPredecessorId != 0)
                            arrivingTwinNumbersOnly = hasOnlyNumberFreeArguments(expr,
                                memoryBlock.nameMap.decodeView(memoryBlock.twinPredecessorId));
                    }
                    const unsigned rowStrSlot = (gl::WorkerContext::coreId() >= 0)
                        ? static_cast<unsigned>(gl::WorkerContext::coreId())
                        : scratchArenas().slotCount() - 1;
                    ScratchArena& rowStrArena = scratchArenas().forSlot(rowStrSlot);
                    for (int32_t idx = 0; idx < added.size(); ++idx) {
                        const IntEncodedExpr& addedRow = added[idx];
                        ScratchScope rowStrScope(rowStrArena);
                        const StrSpan addOrigView =
                            memoryBlock.nameMap.decodeView(addedRow.originalId);
                        const ScratchString addExpression = ScratchString::copyFrom(
                            rowStrArena, addOrigView.ptr, addOrigView.len);
                        const StrSpan addValidView =
                            memoryBlock.nameMap.decodeView(addedRow.validityId);
                        const ScratchString effectiveValidity = ScratchString::copyFrom(
                            rowStrArena, addValidView.ptr, addValidView.len);
                        {
                            RT_SCOPE_HERE("DOOR_ADMISSION_INTEGRATION");
                            admissionMemory.updateAdmissionMapIntegrationNoDrain(StrSpan(addExpression), memoryBlock,
                                                          StrSpan(effectiveValidity), arrivingVariables, arrivingLevels,
                                                          arrivingNumbersOnly, arrivingTwinNumbersOnly, &expr);
                        }
                        // A row at or below the usefulness scope opens no
                        // induction admission (D-521); skip entirely when no
                        // recursion-owned or bit-2 status entry exists in admissionMap.
                        auto hasActiveRecursionAdmission = [&]() -> bool {
                            if (memoryBlock.lbMemory.hasRecursionAdmissionStatus) return true;
                            const auto& am = memoryBlock.overallHashMemory.admissionMap;
                            const uint32_t epoch = am.inner().insertEpoch();
                            const int32_t cnt = am.count();
                            const int32_t entries = am.inner().blobCount();
                            if (memoryBlock.lbMemory.admissionStatusCheckedEpoch == epoch
                                && memoryBlock.lbMemory.admissionStatusCheckedCount == cnt
                                && memoryBlock.lbMemory.admissionStatusCheckedEntries == entries) {
                                return false;
                            }
                            const unsigned slot = gl::WorkerContext::coreId() >= 0
                                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                                : gl::genScratchArenas().slotCount() - 1;
                            ScratchArena& gArena = gl::genScratchArenas().forSlot(slot);
                            if (gl::anyAdmissionMapHasRecursionStatus(am, gArena)) {
                                memoryBlock.lbMemory.hasRecursionAdmissionStatus = true;
                                return true;
                            }
                            memoryBlock.lbMemory.admissionStatusCheckedEpoch = epoch;
                            memoryBlock.lbMemory.admissionStatusCheckedCount = cnt;
                            memoryBlock.lbMemory.admissionStatusCheckedEntries = entries;
                            return false;
                        };
                        if (hasActiveRecursionAdmission()
                            && !gl::ScopeSyntax::atOrBelowUsefulnessScope(memoryBlock.nameMap, addedRow.validityId)) {
                            RT_SCOPE_HERE("DOOR_ADMISSION_RECURSION");
                            admissionMemory.updateAdmissionMapRecursionNoDrain(StrSpan(addExpression), memoryBlock,
                                                        StrSpan(effectiveValidity), inductionAllowed);
                        }

                        const int32_t addLvlsId = memoryBlock.intStatementLevelsMap.lookup(
                            packStatementKey(addedRow.originalId, addedRow.validityId));
                        assert(addLvlsId
                               && memoryBlock.intStatementLevelsMap.runLen(addLvlsId) > 0
                               && "addStatement post-loop intStatementLevelsMap invariant violated");
                        int lvRun[256];
                        const int32_t lvN = coldIntRunAt(
                            memoryBlock.intStatementLevelsMap, addLvlsId,
                            lvRun, 256);

                        {
                            RT_SCOPE_HERE("DOOR_ORDIS_MERGE");
                            caseProcessor.ordisMerge(StrSpan(addExpression), StrSpan(effectiveValidity),
                                       lvRun, lvN, memoryBlock, convergenceMailOut);
                        }
                    }
                }

                // The disintegrateExpr2 `stmts` output is NOT staged into
                // intExternalStatements, which holds the raw mailIn
                // expressions 1:1 (filled in the absorb drain loop), not
                // the recovered/decomposed forms. The recovered stmts are
                // still installed into the LB by the addStatement loop
                // above.
            });

            // expr entered disintegrateExpr2 and came back fully disintegrated:
            // OR the `fullyDisintegrated` bit onto expr's registry row so cFE
            // suppresses future equivalence-class variants of expr (a
            // rejecting / partial twin stays unflagged and never suppresses —
            // the Gauss-fold mirror-bug fix). Bookkeeping on top of admission,
            // nothing more: the row exists iff the admission door created one
            // (expr rode the stmts loop above via the uniform-admission
            // offer); the marker never creates a row and never grants `known`
            // — a statement the door refused stays exactly as the door left
            // it.
            if (fullDisintegrationHappened) {
                const NameId markOrigId = origId;
                const NameId markValId = valId;
                if (memoryBlock.intKnownStatements.find(
                        StatementKey{ markOrigId, markValId }) != nullptr) {
                    upsertStatementKey(memoryBlock.intKnownStatements,
                        packStatementKey(markOrigId, markValId),
                        /*local=*/false, /*fullyDisintegrated=*/true);
                }
            }

            // The induction hypothesis's missing expressions in the induction
            // scopes this disintegration's eats opened, filed now that its
            // products are in: a premise an eat published into its scope is
            // known there and files nothing
            // (D-575).
            out.hypothesisDemands.forEachSortedWithSource(
                [&](StrSpan premise, StrSpan scope, StrSpan source) {
                    admissionMemory.fileHypothesisOrDemand(memoryBlock, premise, scope,
                        memoryBlock.ruleInterner.lookup(source));
                });

            // The successor of every forced witness this disintegration
            // minted typed `(1)` in a strong step block that indexes a
            // structure of the expansion, demanded at its minting scope
            // (D-571, D-739).
            out.successorDemands.forEachSorted([&](StrSpan witness, StrSpan scope) {
                admissionMemory.fileForcedSuccessorDemandNoDrain(memoryBlock, witness, scope);
            });

            // A forced bracket head records the witnesses its disintegration
            // minted: a catcher on one of them forces no further opening
            // (D-881).
            if (bracketOpening.forcedBracketHead(memoryBlock, rawOrigId, valId, status)) {
                out.statements.forEachSorted([&](StrSpan product, StrSpan productValidity) {
                    (void)productValidity;
                    bracketOpening.noteBracketWitnesses(memoryBlock, expr, product);
                });
            }

        }
    }
}

/// @brief Drain deferred `AddExpr` worklist entries iteratively in exact DFS preorder.
/// @details Reverses pushed suffixes at each step (`reverseSuffix`) and dispatches each popped `LogicalBlockWorkItem` directly to `addExprToMemoryBlockNoDrain` until @p q is empty.
/// @param q Worklist bound via `ActiveWorkQueueGuard` to the calling worker slot.
/// @return Nothing.
/// @invariant `activeWorkQueueSlot() == &q` at entry and `q.empty()` on return (asserted).
/// @see LogicalBlockWorkQueue, ActiveWorkQueueGuard, addExprToMemoryBlockNoDrain.
void StatementMemory::drainWorkQueue(LogicalBlockWorkQueue& q) {
    assert(activeWorkQueueSlot() == &q
        && "StatementMemory::drainWorkQueue: queue is not bound to active slot");
    if (q.empty()) return;
    q.reverseSuffix(0);
    while (!q.empty()) {
        const LogicalBlockWorkItem item = q.popBack();
        const int32_t base = q.size();
        addExprToMemoryBlockNoDrain(
            item.expr, *item.mb, item.flag, item.status,
            item.levels, item.levelCount, item.origin,
            item.numToStop, item.maxNumber, item.validityName,
            item.doNotDisintegrate, item.allowOrDisintegration,
            nullptr, false, nullptr, 0, -1,
            item.integrationPremise, item.conjecturePremise);
        q.reverseSuffix(base);
    }
}






/// @brief End-of-burst ancestor-known sweep: drop statement-LIST rows at
///        non-main scopes whose text a strict ancestor knows
///        (I-187).
///
/// @details
/// Detection first, mutation second: one read-only pass over
/// `intEncodedStatements` collects the packed `(originalId, validityId)`
/// keys of every non-main row whose text `ancestorKnown` reports at a
/// strict ancestor; the hits then drop in decoded-lex
/// `(original, validity)` order (I-84) through
/// `gl::StatementRegistryOperations::removeExpressionFromMemoryBlock(state=0)` — the statement lists only,
/// registry rows surviving as tombstones. The decodeView spans handed to
/// the removal door stay valid because the door only does non-minting
/// lookups and `PagedVector` erases — no NameMap mint (I-3). Scratch
/// (hit list on the page tier, sort index on the byte-bump tier) rides
/// the per-slot gen-scratch arena, reclaimed before return. Full
/// contract at the declaration.
///
/// @param body Owning LB; statement lists and waterlines mutated in place
///             through the removal door.
/// @invariant Registry rows are never erased here (I-58 / I-85).
/// @see sweepAncestorKnownRows (decl) — placement and tombstone rationale.
void StatementMemory::sweepAncestorKnownRows(Memory& body) {
    if (parameters.compressor_mode) return;
    const int32_t encN = body.intEncodedStatements.size();
    const uint32_t encErase = body.intEncodedStatements.eraseEpoch();
    const int32_t knownN = body.intKnownStatements.count();
    const uint32_t knownInsert = body.intKnownStatements.inner().insertEpoch();
    const uint64_t knownErase = body.intKnownStatements.inner().eraseEpoch();
    Memory::DischargeSweepCache& cache = body.dischargeSweepCache;
    if (cache.sweepAncEncodedSize == encN
        && cache.sweepAncEncodedEraseEpoch == encErase
        && cache.sweepAncKnownCount == knownN
        && cache.sweepAncKnownInsertEpoch == knownInsert
        && cache.sweepAncKnownEraseEpoch == knownErase) {
        return;
    }
    const bool canUseKnownDelta = cache.sweepAncKnownCount >= 0
        && cache.sweepAncKnownEraseEpoch == knownErase
        && cache.sweepAncKnownCount <= knownN;
    const bool encAppendOnly = cache.sweepAncEncodedSize >= 0
        && cache.sweepAncEncodedEraseEpoch == encErase
        && cache.sweepAncEncodedSize <= encN;
    const unsigned slot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : genScratchArenas().slotCount() - 1;
    ScratchArena& gArena = genScratchArenas().forSlot(slot);
    const ArenaOffset sweepMark = gArena.cursor();
    {
        DirtyState hitsDirty = DirtyState::Clean;
        PagedVector<int64_t> hits(&gArena, &hitsDirty);
        {
            RT_SCOPE_HERE("SWEEP_SCAN");
            if (canUseKnownDelta && encAppendOnly) {
                uint64_t newKnownBloom[32] = {};
                bool anyNewKnown = false;
                for (int32_t id = cache.sweepAncKnownCount + 1; id <= knownN; ++id) {
                    const StatementKey sk = body.intKnownStatements.decodeKey(id);
                    const uint32_t u = static_cast<uint32_t>(sk.orig);
                    const uint32_t h1 = (u * 2654435761u) >> 21;
                    const uint32_t h2 = ((u ^ (u >> 16)) * 2246822519u) >> 21;
                    newKnownBloom[h1 >> 6] |= (uint64_t(1) << (h1 & 63));
                    newKnownBloom[h2 >> 6] |= (uint64_t(1) << (h2 & 63));
                    anyNewKnown = true;
                }
                if (anyNewKnown) {
                    for (int32_t i = 0; i < cache.sweepAncEncodedSize; ++i) {
                        const NameId origId = body.intEncodedStatements[i].originalId;
                        const NameId valId = body.intEncodedStatements[i].validityId;
                        if (valId == NameMap::MAIN_ID) continue;
                        const uint32_t u = static_cast<uint32_t>(origId);
                        const uint32_t h1 = (u * 2654435761u) >> 21;
                        if ((newKnownBloom[h1 >> 6] & (uint64_t(1) << (h1 & 63))) == 0) continue;
                        const uint32_t h2 = ((u ^ (u >> 16)) * 2246822519u) >> 21;
                        if ((newKnownBloom[h2 >> 6] & (uint64_t(1) << (h2 & 63))) == 0) continue;
                        if (gl::StatementKnowledge::ancestorKnown(body, origId, valId, /*includeSelf=*/false)) {
                            hits.push_back(packStatementKey(origId, valId));
                        }
                    }
                }
                for (int32_t i = cache.sweepAncEncodedSize; i < encN; ++i) {
                    const NameId origId = body.intEncodedStatements[i].originalId;
                    const NameId valId = body.intEncodedStatements[i].validityId;
                    if (valId == NameMap::MAIN_ID) continue;
                    if (gl::StatementKnowledge::ancestorKnown(body, origId, valId, /*includeSelf=*/false)) {
                        hits.push_back(packStatementKey(origId, valId));
                    }
                }
            } else {
                for (int32_t i = 0; i < encN; ++i) {
                    const NameId origId = body.intEncodedStatements[i].originalId;
                    const NameId valId = body.intEncodedStatements[i].validityId;
                    if (valId == NameMap::MAIN_ID) continue;
                    if (gl::StatementKnowledge::ancestorKnown(body, origId, valId, /*includeSelf=*/false)) {
                        hits.push_back(packStatementKey(origId, valId));
                    }
                }
            }
        }
        const int32_t hitN = hits.size();
        if (hitN > 0) {
            RT_SCOPE_HERE("SWEEP_REMOVE");
            RT_NOTE_ITERATIONS_HERE(hitN);
            // One stable compaction pass per statement vector over the hit-key
            // set — the bulk twin of the per-hit `removeExpressionFromMemoryBlock`
            // (state 0) sequence: that sequence erased every row whose
            // (text, scope) pair is a hit from the same three vectors and
            // repaired the class waterlines after each hit; the repairs compose
            // (a waterline drops by the number of erased positions below it),
            // so one repair over all erased positions of the original
            // `intEncodedStatements` is identical, and the survivors keep their
            // order either way. The hit order of the retired per-hit walk
            // (text-lexicographic) had no observable effect and is not
            // reproduced.
            ColdHashSet<PodKeyStore<int64_t>> hitSet(&gArena, &hitsDirty);
            hitSet.resetToFresh();
            for (int32_t k = 0; k < hitN; ++k) hitSet.mint(hits[k]);
            const auto isHit = [&](const IntEncodedExpr& row) {
                return hitSet.lookup(packStatementKey(row.originalId,
                                                      row.validityId)) != 0;
            };
            if (body.intLocalEncodedStatements.eraseIf(isHit, [](int32_t) {}) > 0)
                body.lbMemory.localEncodedSetStale = true;
            body.intLocalEncodedStatementsDelta.eraseIf(isHit, [](int32_t) {});
            PagedVector<int32_t> erasedPos(&gArena, &hitsDirty);
            const int32_t erasedN = body.intEncodedStatements.eraseIf(
                isHit, [&](int32_t pos) { erasedPos.push_back(pos); });
            if (erasedN > 0) gl::StatementRegistryOperations::repairEqClassWaterlines(body, erasedPos, erasedN);
            // Quiescence (D-194): removals can cancel a genuine addition in
            // the count diff — flag the mutation directly.
            body.mutatedThisBurst = true;
        }
    }
    cache.sweepAncEncodedSize = body.intEncodedStatements.size();
    cache.sweepAncEncodedEraseEpoch = body.intEncodedStatements.eraseEpoch();
    cache.sweepAncKnownCount = body.intKnownStatements.count();
    cache.sweepAncKnownInsertEpoch = body.intKnownStatements.inner().insertEpoch();
    cache.sweepAncKnownEraseEpoch = body.intKnownStatements.inner().eraseEpoch();
    gArena.popTo(sweepMark);
}
/// @brief Whether a span is a positive instance of a configured
        ///        definition whose compiled category is `implication`.
        ///
        /// @details
        /// A configured definition whose whole body is one implication
        /// (`primeseq`) is itself the compact form of its rule: the public
        /// name replaces any numbered equivalent, so the block that expands
        /// it has no separate `implication<N>` compact to mail. An inherited
        /// statement of this shape is therefore a rule carrier like
        /// `(implication<N>[…])`, and the deposit door expands it
        /// (D-467). "Configured" is
        /// `expressionsFromConfig` membership, filled before generated
        /// compacts extend `coreExpressionMap`; numbered compacts are matched
        /// by `isCompactImplicationSpan`. Zero allocation: the name is a span
        /// of the input, both probes are transparent lookups.
        ///
        /// @param s The deposited expression.
        /// @return `true` exactly for `(name[…])` with `name` configured and
        ///         compiled as category `implication`; an atomic configured
        ///         operator has no compiled entity and is no carrier.
        /// @see `isCompactImplicationSpan`, `addExprToMemoryBlock`.
        bool StatementMemory::isConfiguredImplicationCarrier(StrSpan s) const {
            return definitions.staticImage().isConfiguredImplication(s);
        }

}
