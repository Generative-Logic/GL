/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "hash_rule_installer.hpp"
#include "../logical_block/demand_built_rules.hpp"
#include "../logical_block/theorem_store.hpp"
#include "../memory_infra/unary_composition.hpp"
#include "join_rules.hpp"
#include "../infra/join_mode.hpp"
namespace gl {
/// @brief Bind inputs for hash rule installer.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionMarkers Borrowed AdmissionMarkerBuilder interface or state; must outlive this component.
/// @param hashRuleClassifier Borrowed HashRuleClassifier interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param unaryMemory Borrowed UnaryRuleMemory interface or state; must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
HashRuleInstaller::HashRuleInstaller(AdmissionMarkerBuilder& admissionMarkers, HashRuleClassifier& hashRuleClassifier, const ProverParameters& parameters, UnaryRuleMemory& unaryMemory, AdmissionMemory& admissionMemory) : admissionMarkers(admissionMarkers), hashRuleClassifier(hashRuleClassifier), parameters(parameters), unaryMemory(unaryMemory), admissionMemory(admissionMemory) {}

/// @brief Fire matching admission integration triggers for an implication chain.
/// @details Evaluates `triggersForAdmissionSetIntegration` in sorted `(key, validity)` order
/// and calls `admissionMemory.makeAdmissionKeys` for @p implRun.
/// @param mb       Owning block holding triggers.
/// @param implRun  Premise-plus-head spans of the rule chain.
/// @param implRunN Number of spans in @p implRun.
/// @return Nothing.
void HashRuleInstaller::applyAdmissionTriggersForChain(Memory& mb, const StrSpan* implRun, int32_t implRunN) {
        HashMemory& trigTarget = mb.overallHashMemory;
        RT_SCOPE_HERE("HM_TRIGGERS");
        auto& trig = trigTarget.triggersForAdmissionSetIntegration;
        const int32_t trigN = trig.count();
        RT_NOTE_ITERATIONS_HERE(trigN);
        if (trigN == 0 || implRunN == 0) return;
        const StrSpan head = implRun[implRunN - 1];
        const StrSpan headCore = extractExpressionUniversalSpan(head);
        const bool headNeg = head.len > 0 && head.ptr[0] == '!';
        bool anyHeadMatch = false;
        for (int32_t i = 1; i <= trigN; ++i) {
            StrSpan tk, tv;
            decodeTemplateKeyView(trig.keyAt(i), mb.templateInterner, mb.nameMap, tk, tv);
            const bool trigNeg = tk.len > 0 && tk.ptr[0] == '!';
            if (trigNeg == headNeg && equalSpans(extractExpressionUniversalSpan(tk), headCore)) {
                anyHeadMatch = true;
                break;
            }
        }
        if (!anyHeadMatch) return;
        const unsigned tgGenSlot = (gl::WorkerContext::coreId() >= 0)
            ? static_cast<unsigned>(gl::WorkerContext::coreId())
            : genScratchArenas().slotCount() - 1;
        ScratchArena& tgArena = genScratchArenas().forSlot(tgGenSlot);
        ScratchScope tgScope(tgArena);
        int32_t* tidx = reinterpret_cast<int32_t*>(
            tgArena.resolve(tgArena.alloc(trigN * 4, 4)));
        for (int32_t i = 0; i < trigN; ++i) tidx[i] = i + 1;
        std::sort(tidx, tidx + trigN, [&](int32_t a, int32_t b) {
            StrSpan ka, va, kb, vb;
            decodeTemplateKeyView(trig.keyAt(a), mb.templateInterner, mb.nameMap, ka, va);
            decodeTemplateKeyView(trig.keyAt(b), mb.templateInterner, mb.nameMap, kb, vb);
            const int ck = compareSpans(ka, kb);
            if (ck != 0) return ck < 0;
            return compareSpans(va, vb) < 0;
        });
        const unsigned tgStrSlot = (gl::WorkerContext::coreId() >= 0)
            ? static_cast<unsigned>(gl::WorkerContext::coreId())
            : scratchArenas().slotCount() - 1;
        ScratchArena& tgStrArena = scratchArenas().forSlot(tgStrSlot);
        for (int32_t i = 0; i < trigN; ++i) {
            ScratchScope trScope(tgStrArena);
            StrSpan tKey, tVal;
            const int64_t triggerKey = trig.keyAt(tidx[i]);
            decodeTemplateKeyView(triggerKey, mb.templateInterner, mb.nameMap, tKey, tVal);
            const ScratchString tKeyC = ScratchString::copyFrom(tgStrArena, tKey.ptr, tKey.len);
            const ScratchString tValC = ScratchString::copyFrom(tgStrArena, tVal.ptr, tVal.len);
            admissionMemory.makeAdmissionKeys(implRun, implRunN, StrSpan(tKeyC),
                trigTarget, StrSpan(tValC), mb);
        }
    }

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
    ///                                history rows, rule-interner mints,
    ///                                premise encodes, unary memory,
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
void HashRuleInstaller::addToHashMemory(const StrSpan* keyRun, int32_t keyN,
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
        StrSpan validityNameSpan,
        const RuleIndexOp& op,
        bool goalNearMiss,
        bool weakHypothesisInstall) {
        LogicalBlockWorkQueue workQueue;
        ActiveWorkQueueGuard workGuard(workQueue);
        addToHashMemoryNoDrain(keyRun, keyN, valueSpan, remRun, remN, mb, pools, levels, levelCount,
            originalImplicationSpan, maxAdmissionDepth, maxSecondaryNumber, admissionFlags,
            minNumOperatorsKey, justificationSpan, performAdmissionMapUpdate,
            originalImplicationCleanSpan, validityNameSpan, op, goalNearMiss,
            weakHypothesisInstall);
        admissionMemory.drainWorkQueue(workQueue);
    }

/// @brief Validate install preconditions and acquire rule-index stagings.
/// @details Shared setup stage of `addToHashMemoryNoDrain` and `addToHashMemoryNoAdmissionUpdate`. Normalizes `{ -1 }` non-derived level runs, validates pool/operation assertions, acquires per-pool premise-pattern/chain stagings, and increments `mb.ruleStagingArmDepth`.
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
void HashRuleInstaller::beginHashMemoryInstall(const StrSpan* keyRun, int32_t keyN,
        Memory& mb, int32_t pools,
        const int*& levels, int32_t& levelCount,
        StrSpan originalImplicationSpan,
        StrSpan validityNameSpan,
        const RuleIndexOp& op,
        HashMemoryInstallContext& installCtx) {
    assert(installCtx.mulStrArena != nullptr && installCtx.mulGenArena != nullptr
        && "beginHashMemoryInstall: caller must bind scratch arenas");
    for (int32_t k = 0; k < keyN; ++k)
        assert(!DemandBuiltRuleRegistry::instance().citesHead(keyRun[k])
            && "addToHashMemory: a rule cites a demand-built rule's head as a premise");

    if (levelCount == 1 && levels[0] == -1) {
        levels = nullptr;
        levelCount = 0;
    }
    assert((levelCount == 0 || levels[0] >= 0)
        && "rule install level run mixes the non-derived tier with real levels");
    assert(pools != 0
        && (pools & ~(JoinRuleStore::kPoolAll | JoinRuleStore::kPoolLocal
                      | JoinRuleStore::kPoolNewLocal | JoinRuleStore::kPoolMailed)) == 0
        && "addToHashMemory: a rule enters pools of the block's join rule store");
    assert((!op.isRemove() || (pools & (pools - 1)) == 0)
        && "addToHashMemory: a removal leaves one pool");
    assert((!op.isRemove() || op.visited != nullptr)
        && "addToHashMemory: a removal without its visited set");
    assert((!op.indexOnly || op.kind == RuleIndexOp::Kind::Install)
        && "index-only refill requires installation policy");
    assert((!op.registrationOnly || op.isArrival())
        && "registration-only policy requires shared arrival");

    installCtx.poolN = 0;
    for (int32_t bit = JoinRuleStore::kPoolAll; bit <= JoinRuleStore::kPoolMailed; bit <<= 1)
        if ((pools & bit) != 0) installCtx.poolRun[installCtx.poolN++] = bit;
    installCtx.toAll = (pools & JoinRuleStore::kPoolAll) != 0;

    if (op.isRemove() && pools != JoinRuleStore::kPoolMailed)
        mb.lbMemory.premisePatternsOwnerlessPending(pools) = true;
    if (op.isRemove() && installCtx.toAll)
        unaryMemory.forgetUnaryImplication(mb, originalImplicationSpan, validityNameSpan);

    installCtx.patternN = 0;
    for (int32_t p = 0; p < installCtx.poolN; ++p) {
        if (installCtx.poolRun[p] == JoinRuleStore::kPoolMailed) continue;
        installCtx.patternIndexes[installCtx.patternN] =
            &mb.lbMemory.premisePatternsOfPool(installCtx.poolRun[p]);
        if (!op.isRemove())
            installCtx.patternStagings[installCtx.patternN] =
                &gl::HashRuleIndex::acquireStagingOfPool(mb, installCtx.poolRun[p], installCtx.mulGenSlot);
        ++installCtx.patternN;
    }
    installCtx.chainStaging =
        (installCtx.toAll && !op.isRemove()) ? installCtx.patternStagings[0] : nullptr;
    installCtx.joinStore =
        (op.isRemove() || op.isArrival()) ? nullptr : &mb.joinRules;
    ++mb.ruleStagingArmDepth;
}

/// @brief Execute pre-admission steps for the rule being installed and populate @p copyCtx.
/// @details Copies caller premise/head spans into @p copyCtx, binds `copyCtx.encMemo` and mints owner ids, releases ownership under removal (returning `false` if another rule still owns the rule), updates unary memory, writes originals chain and admission triggers, builds normalized admission marker keys, and computes `copyCtx.curRemRun`/`copyCtx.curRemN`.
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
bool HashRuleInstaller::prepareHashMemoryCopy(
        const StrSpan* keyRun, int32_t keyN, StrSpan valueSpan,
        const StrSpan* remRun, int32_t remN,
        Memory& mb, int32_t pools,
        const int* levels, int32_t levelCount,
        StrSpan originalImplicationSpan, int minNumOperatorsKey,
        StrSpan justificationSpan, StrSpan originalImplicationCleanSpan,
        StrSpan validityNameSpan, const RuleIndexOp& op, bool goalNearMiss,
        HashMemoryInstallContext& installCtx, HashMemoryCopyContext& copyCtx) {
    (void)originalImplicationCleanSpan;
    ScratchArena& mulGenArena = *installCtx.mulGenArena;
    copyCtx.copySpan = originalImplicationSpan;
    copyCtx.curKeyN = 0;

    for (int32_t i = 0; i < keyN; ++i) {
        assert(copyCtx.curKeyN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
            && "addToHashMemory: curKey element count exceeds cap");
        copyCtx.curKeyRun[copyCtx.curKeyN++] = keyRun[i];
    }
    copyCtx.curValueSpan = valueSpan;

    copyCtx.encMemo.bind(copyCtx.curKeyRun, copyCtx.curKeyN);

    {
        RT_SCOPE_HERE("HM_COPY_OWNER_MINT");
        copyCtx.copyImplId = mb.ruleInterner.encode(copyCtx.copySpan);
        copyCtx.ownerVid = mb.nameMap.encode(validityNameSpan);
        copyCtx.owner = packRuleOwner(copyCtx.copyImplId, copyCtx.ownerVid);
        copyCtx.ruleOwner = packRuleOwner(
            mb.ruleInterner.encode(originalImplicationSpan), copyCtx.ownerVid);
    }
    // Every copy, whatever its premise count, carries its ownership on its
    // head record. A removal releases this rule's ownership of the copy; the
    // copy's join records leave only when no other rule owns it (D-663).
    if (op.isRemove()) {
        RT_SCOPE_HERE("HM_COPY_OWNERS");
        const int32_t remaining = mb.joinRules.releaseCopyOwner(
            copyCtx.owner, copyCtx.ruleOwner, pools);
        if (remaining > 0) {
            return false;
        }
        mb.joinRules.kill(copyCtx.owner, pools);
    }

    if (!op.isRemove() && !op.indexOnly && !op.registrationOnly
        && installCtx.toAll
        && copyCtx.curKeyN > 0 && equalSpans(justificationSpan, StrSpan("implication", 11))) {
        const bool skipSharedMultiPremise = op.isArrival() && theoremStoreMode() == 1
            && copyCtx.curKeyN > 1 && mb.theoremStore != nullptr && mb.theoremStoreStream != nullptr
            && !mb.theoremStore->hasCompressionExclusion();
        if (!skipSharedMultiPremise) {
            unaryMemory.rememberUnaryImplication(mb, copyCtx.curKeyRun, copyCtx.curKeyN,
                copyCtx.curValueSpan, copyCtx.copySpan,
                originalImplicationSpan, validityNameSpan, levels, levelCount,
                (pools & JoinRuleStore::kPoolMailed) == 0, op.isArrival());
        }
    }

    StrSpan implRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
    int32_t implRunN = 0;
    for (int32_t i = 0; i < copyCtx.curKeyN; ++i) implRun[implRunN++] = copyCtx.curKeyRun[i];
    implRun[implRunN++] = copyCtx.curValueSpan;
    if (!op.isArrival()) {
        RT_SCOPE_HERE("HM_ORIGINALS_CHAIN");
        int32_t implIds[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
        for (int32_t i = 0; i < implRunN; ++i)
            implIds[i] = mb.ruleInterner.encode(implRun[i]);
        char ivKeyBuf[4 * (ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2)];
        const int32_t ivLen = encodeIdVecKeyInto(implIds, implRunN,
            ivKeyBuf, static_cast<int32_t>(sizeof(ivKeyBuf)));
        const StrSpan ivKey(ivKeyBuf, ivLen);
        if (!op.isRemove()) {
            if (installCtx.chainStaging != nullptr)
                gl::HashRuleIndex::stageOwnerToRun(installCtx.chainStaging->originals, ivKey, copyCtx.owner);
        } else if (installCtx.toAll
                   && op.firstVisit(RuleIndexOp::Chain, ivKey, copyCtx.owner, mulGenArena)) {
            gl::HashRuleIndex::removeOwnerFromRun(mb.overallHashMemory.originals, ivKey, copyCtx.owner,
                               mulGenArena);
        }
    }
    if (installCtx.toAll && !op.isRemove() && !op.indexOnly && !op.registrationOnly) {
        if (mb.overallHashMemory.triggersForAdmissionSetIntegration.count() > 0)
            applyAdmissionTriggersForChain(mb, implRun, implRunN);
        else {
            RT_SCOPE_HERE("HM_TRIGGERS");
            RT_NOTE_ITERATIONS_HERE(0);
        }
    }

    if (!op.isArrival()) {
        RT_SCOPE_HERE("HM_ADMISSION_NORMKEYS");
        for (int32_t p = 0; p < installCtx.poolN; ++p) {
            admissionMarkers.makeNormalizedKeysForAdmission(copyCtx.curKeyRun, copyCtx.curKeyN, mb.joinRules,
                installCtx.poolRun[p], mb.nameMap, mb.ruleInterner, copyCtx.curValueSpan, minNumOperatorsKey,
                copyCtx.copySpan, validityNameSpan, copyCtx.ruleOwner, op, &copyCtx.encMemo,
                equalSpans(justificationSpan, StrSpan("integration", 11)), goalNearMiss);
        }
    }

    copyCtx.curRemRun = remRun;
    copyCtx.curRemN = remN;
    return true;
}

/// @brief Finish installing or removing a single copy after the admission-map step.
/// @details Records theorem-store arrival capture metadata when active, handles early arrival exit, classifies rule shape (`isOrIntroInstall`, `isSubsetExclusionInstall`), appends the whole-key join rule records (every copy, whatever its premise count, gets its head record), and stages the copy's premise patterns. Never references `updateAdmissionMap`.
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
void HashRuleInstaller::finishHashMemoryCopy(Memory& mb, int32_t pools,
        const int* levels, int32_t levelCount,
        StrSpan justificationSpan, bool captureAdmissionDemand,
        const RuleIndexOp& op,
        HashMemoryInstallContext& installCtx, HashMemoryCopyContext& copyCtx) {
    ScratchArena& mulStrArena = *installCtx.mulStrArena;
    ScratchArena& mulGenArena = *installCtx.mulGenArena;

    if (mb.theoremStoreBlock && !op.isRemove() && !op.indexOnly && !op.registrationOnly) {
        if (StoreArrivalCapture* cap = TheoremStore::activeArrivalCapture();
            cap != nullptr && cap->capturingNormalRule) {
            const bool hasAdmissionDemand = captureAdmissionDemand
                && admissionMemory.chainMayHaveSingleMarkerDemand(
                    copyCtx.curKeyRun, copyCtx.curKeyN, nullptr, 0);
            ScratchScope normScope(mulStrArena);
            ScratchString normPrem, normHead;
            StrSpan headSigCore, premSigCore;
            int32_t headSigArityNeg = 0;
            if (copyCtx.curKeyN == 1 && equalSpans(justificationSpan, StrSpan("implication", 11))) {
                normalizeCompositionChain(mulStrArena, copyCtx.curKeyRun, copyCtx.curKeyN,
                    copyCtx.curValueSpan, normPrem, normHead);
                StrSpan argsBuf[ExecutionParameters::MAX_ARITY];
                const StrSpan nh(normHead);
                const int32_t hArity = getArgsSpans(nh, argsBuf, ExecutionParameters::MAX_ARITY);
                headSigCore = extractExpressionUniversalSpan(nh);
                headSigArityNeg = 2 * hArity + (nh.ptr[0] == '!' ? 1 : 0);
                premSigCore = extractExpressionUniversalSpan(StrSpan(normPrem));
            }
            cap->recordCopy(copyCtx.copySpan, copyCtx.curKeyRun, copyCtx.curKeyN,
                copyCtx.curValueSpan, copyCtx.curRemN,
                hasAdmissionDemand,
                StrSpan(normPrem), StrSpan(normHead),
                headSigCore, headSigArityNeg, premSigCore);
        }
    }

    if (op.isArrival()) {
        for (int32_t i = 0; i < copyCtx.curKeyN; ++i)
            (void)mb.nameMap.encode(extractExpressionSpan(copyCtx.curKeyRun[i]));
        return;
    }

    const int32_t n = copyCtx.curKeyN;
    NameMap& nm = mb.nameMap;

    // Premise patterns of this copy (the request statement filter,
    // premisePatternAdmits): every premise a rule of the copy reads is owned
    // by the copy at the install scope. The head record below encodes every
    // premise into the memo first, so the reads here mint nothing. An install
    // also reopens a scope a subtree wipe closed; a removal deletes the
    // copy's owners.
    const auto premisePatternsOfCopy = [&]() {
        RT_SCOPE_HERE("HM_PREMISE_PATTERNS");
        for (int32_t i = 0; i < n; ++i)
            assert(copyCtx.encMemo.filled[i]
                && "addToHashMemory: a premise of an installed copy was never encoded");
        if (!op.isRemove()) {
            for (int32_t q = 0; q < installCtx.patternN; ++q)
                gl::HashRuleIndex::reopenPremisePatternScope(*installCtx.patternIndexes[q], copyCtx.ownerVid);
        }
        IntEncodedExpr anchorPremise{};
        int32_t anchorIndex = -1;
        for (int32_t i = 0; i < n && anchorIndex < 0; ++i) {
            const IntEncodedExpr& candidate = copyCtx.encMemo.at(i, nm);
            if (candidate.isAnchor == 0 || candidate.negation != 0) continue;
            anchorPremise = candidate;
            anchorIndex = i;
        }
        const NameId equalityName = nm.lookup(StrSpan("=", 1));
        // The copy's colour words (colourCopyPremises), for every copy up to
        // the storage cap of a rule.
        assert(n <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
            && "addToHashMemory: a copy holds at most the storage cap of a rule");
        int64_t colourWords[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int64_t foreignNames[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        {
            IntEncodedExpr copyPremises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            for (int32_t i = 0; i < n; ++i) copyPremises[i] = copyCtx.encMemo.at(i, nm);
            NameId chainAnchors[ExecutionParameters::MAX_ARITY];
            const int32_t chainAnchorN = blockChainAnchorNames(mb, chainAnchors,
                ExecutionParameters::MAX_ARITY);
            colourCopyPremises(copyPremises, n, anchorIndex, equalityName,
                               chainAnchors, chainAnchorN, colourWords, foreignNames);
        }
        for (int32_t i = 0; i < n; ++i) {
            const IntEncodedExpr& premise = copyCtx.encMemo.at(i, nm);
            int32_t anchorSlot[ExecutionParameters::MAX_ARITY];
            const int64_t tieMask = (anchorIndex >= 0 && i != anchorIndex)
                ? premiseAnchorTies(premise, anchorPremise, anchorSlot) : 0;
            if (op.isRemove()) {
                if (installCtx.patternN > 0)
                    gl::HashRuleIndex::removePremisePattern(*installCtx.patternIndexes[0], op, premise,
                        tieMask, anchorSlot, copyCtx.ownerVid, copyCtx.copyImplId, mulGenArena);
                continue;
            }
            const int64_t colours = colourWords[i];
            const int64_t foreign = foreignNames[i];
            for (int32_t q = 0; q < installCtx.patternN; ++q) {
                gl::HashRuleIndex::stagePremisePattern(installCtx.patternStagings[q]->premisePatterns,
                    premise, tieMask, anchorSlot, copyCtx.ownerVid, copyCtx.copyImplId);
                gl::HashRuleIndex::stagePremiseColours(installCtx.patternStagings[q]->premisePatterns,
                    premise, tieMask, colours, foreign);
            }
        }
    };

    StrSpan idsRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    for (int32_t i = 0; i < n; ++i)
        idsRun[i] = extractExpressionSpan(copyCtx.curKeyRun[i]);

    const unsigned genSlot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : genScratchArenas().slotCount() - 1;
    ScratchArena& genArena = genScratchArenas().forSlot(genSlot);
    const unsigned strSlot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : scratchArenas().slotCount() - 1;
    ScratchArena& strArena = scratchArenas().forSlot(strSlot);

    bool copyOrIntro = false;
    bool copySubsetExclusion = false;
    {
        RT_SCOPE_HERE("HM_SHAPE_DETECT");
        copyOrIntro = hashRuleClassifier.isOrIntroInstall(copyCtx.curKeyRun, copyCtx.curKeyN, copyCtx.curValueSpan);
        copySubsetExclusion =
            hashRuleClassifier.isSubsetExclusionInstall(copyCtx.curKeyRun, copyCtx.curKeyN, copyCtx.curValueSpan);
    }

    {
    RT_SCOPE_HERE("HM_WHOLEKEY_RECORDS");
    int32_t ordering[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    sortedPremiseOrdering(idsRun, n, ordering);
    ScratchScope orderingScope(strArena);

    IntEncodedExpr intEncoded[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    const NameId intEncCount = static_cast<NameId>(n);
    assert(intEncCount <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
        && "addToHashMemory: key element count exceeds cap");
    {
    RT_SCOPE_HERE("HM_WK_ENCODE");
    for (int32_t k = 0; k < n; ++k) {
        intEncoded[k] = copyCtx.encMemo.at(ordering[k], nm);
    }
    }

    if (!op.isRemove()) {
        JoinAtom atoms[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        NameId variableNames[ExecutionParameters::MAX_KEY_SLOTS];
        const int32_t variableCount = joinAtomsFromEncoded(intEncoded, n, atoms, variableNames);

        int32_t valueId = 0;
        bool isMarker = false;
        {
        RT_SCOPE_HERE("HM_WK_VALUE_VARIANT");
        StrReplacement mp2Pairs[ExecutionParameters::MAX_KEY_SLOTS];
        int32_t mp2PairsN = 0;
        for (int32_t v = 0; v < variableCount; ++v) {
            assert(mp2PairsN < ExecutionParameters::MAX_KEY_SLOTS
                && "addToHashMemory: rename pair count exceeds cap");
            char decTmp[12];
            const int32_t decN = writeDecimalDigits(decTmp, v + 1);
            char* decBuf = strArena.allocBytes(decN);
            std::memcpy(decBuf, decTmp, static_cast<std::size_t>(decN));
            mp2Pairs[mp2PairsN].key = nm.decodeView(variableNames[v]);
            mp2Pairs[mp2PairsN].value = StrSpan(decBuf, decN);
            ++mp2PairsN;
        }
        const ScratchString valueVariantS =
            replaceKeysScratch(strArena, copyCtx.curValueSpan, mp2Pairs, mp2PairsN);

        valueId = mb.ruleInterner.encode(StrSpan(valueVariantS));
        isMarker =
            containsSpan(StrSpan(valueVariantS), StrSpan("marker", 6));
        }
        const int32_t originalImplId = copyCtx.copyImplId;
        int32_t remIds[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        {
        RT_SCOPE_HERE("HM_WK_LMV_FIELDS");
        for (int32_t i = 0; i < copyCtx.curRemN; ++i)
            remIds[i] = mb.ruleInterner.encode(copyCtx.curRemRun[i]);
        }
        const RuleJustification just = ruleJustificationFromString(justificationSpan);

        bool productOf = false;
        {
        RT_SCOPE_HERE("HM_WK_LMV_FIELDS");
        for (int32_t i = 0; i < copyCtx.curKeyN && !productOf; ++i) {
            StrSpan pArgs[ExecutionParameters::MAX_ARITY];
            const int32_t pArgsN = getArgsSpans(copyCtx.curKeyRun[i], pArgs,
                                                ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < pArgsN; ++a) {
                if (pArgs[a].len >= 2 && pArgs[a].ptr[0] == 'u' && pArgs[a].ptr[1] == '_') {
                    productOf = true; break;
                }
            }
        }
        }

        const bool disintegrationAllowed =
            just != RuleJustification::integration
            && !copyOrIntro;
        const bool subsetExclusion = copySubsetExclusion;

        if (installCtx.joinStore != nullptr) {
            RT_SCOPE_HERE("HM_JOIN_RECORD");
            appendJoinRule(*installCtx.joinStore, intEncoded, n, valueId, isMarker,
                nullptr, 0, remIds, copyCtx.curRemN, originalImplId, copyCtx.ownerVid,
                levels, levelCount, just, productOf, disintegrationAllowed,
                subsetExclusion, /*ordis2Demand=*/false,
                copyCtx.owner, genArena, pools, copyCtx.ruleOwner);
        }
    }
    }

    premisePatternsOfCopy();
}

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
void HashRuleInstaller::addToHashMemoryNoDrain(const StrSpan* keyRun, int32_t keyN,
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
        StrSpan validityNameSpan,
        const RuleIndexOp& op,
        bool goalNearMiss,
        bool weakHypothesisInstall) {
    const unsigned mulStrSlot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : scratchArenas().slotCount() - 1;
    const unsigned mulGenSlot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : genScratchArenas().slotCount() - 1;
    ScratchArena& mulStrArena = scratchArenas().forSlot(mulStrSlot);
    ScratchScope mulStrScope(mulStrArena);
    ScratchArena& mulGenArena = genScratchArenas().forSlot(mulGenSlot);
    HashMemoryInstallContext installCtx{};
    installCtx.mulStrSlot = mulStrSlot;
    installCtx.mulGenSlot = mulGenSlot;
    installCtx.mulStrArena = &mulStrArena;
    installCtx.mulGenArena = &mulGenArena;

    beginHashMemoryInstall(keyRun, keyN, mb, pools, levels, levelCount,
        originalImplicationSpan, validityNameSpan, op, installCtx);

    {
        RT_SCOPE_HERE("HM_COPY");
        HashMemoryCopyContext copyCtx{};
        if (prepareHashMemoryCopy(keyRun, keyN, valueSpan, remRun, remN,
                mb, pools, levels, levelCount, originalImplicationSpan, minNumOperatorsKey,
                justificationSpan, originalImplicationCleanSpan, validityNameSpan, op,
                goalNearMiss, installCtx, copyCtx)) {
            if (performAdmissionMapUpdate && !op.isRemove() && !op.indexOnly && !op.registrationOnly) {
                RT_SCOPE_HERE("HM_UPDATE_ADMISSION_MAP");
                admissionMemory.updateAdmissionMapNoDrain(mb,
                    copyCtx.curKeyRun, copyCtx.curKeyN,
                    copyCtx.curRemRun, copyCtx.curRemN,
                    maxAdmissionDepth,
                    maxSecondaryNumber,
                    admissionFlags,
                    validityNameSpan,
                    false,
                    weakHypothesisInstall);
            }
            finishHashMemoryCopy(mb, pools, levels, levelCount, justificationSpan,
                performAdmissionMapUpdate, op, installCtx, copyCtx);
        }
    }

    --mb.ruleStagingArmDepth;
    if (mb.ruleStagingArmDepth == 0) {
        gl::HashRuleIndex::closeRuleIndexStaging(mb);
    }
}

/// @brief Initialize scratch arenas and invoke `beginHashMemoryInstall` / `prepareHashMemoryCopy` /
///        `finishHashMemoryCopy` for a rule install that skips admission-map updates.
/// @details Shared implementation helper preserving static call-graph separation between
///          `addToHashMemoryNoAdmissionUpdate` and `AdmissionMemory::updateAdmissionMapNoDrain`.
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
/// @invariant Never calls `updateAdmissionMapNoDrain`.
void HashRuleInstaller::addToHashMemoryNoAdmissionUpdate(const StrSpan* keyRun, int32_t keyN,
        StrSpan valueSpan,
        const StrSpan* remRun, int32_t remN,
        Memory& mb,
        int32_t pools,
        const int* levels, int32_t levelCount,
        StrSpan originalImplicationSpan,
        int minNumOperatorsKey,
        StrSpan justificationSpan,
        StrSpan originalImplicationCleanSpan,
        StrSpan validityNameSpan,
        const RuleIndexOp& op,
        bool goalNearMiss) {
    const unsigned mulStrSlot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : scratchArenas().slotCount() - 1;
    const unsigned mulGenSlot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : genScratchArenas().slotCount() - 1;
    ScratchArena& mulStrArena = scratchArenas().forSlot(mulStrSlot);
    ScratchScope mulStrScope(mulStrArena);
    ScratchArena& mulGenArena = genScratchArenas().forSlot(mulGenSlot);
    HashMemoryInstallContext installCtx{ mulStrSlot, mulGenSlot, &mulStrArena, &mulGenArena };
    beginHashMemoryInstall(keyRun, keyN, mb, pools, levels, levelCount,
        originalImplicationSpan, validityNameSpan, op, installCtx);
    {
        RT_SCOPE_HERE("HM_COPY");
        HashMemoryCopyContext copyCtx{};
        if (prepareHashMemoryCopy(keyRun, keyN, valueSpan, remRun, remN,
                mb, pools, levels, levelCount, originalImplicationSpan, minNumOperatorsKey,
                justificationSpan, originalImplicationCleanSpan, validityNameSpan, op,
                goalNearMiss, installCtx, copyCtx)) {
            finishHashMemoryCopy(mb, pools, levels, levelCount, justificationSpan,
                /*captureAdmissionDemand=*/false, op, installCtx, copyCtx);
        }
    }
    if (--mb.ruleStagingArmDepth == 0) {
        gl::HashRuleIndex::closeRuleIndexStaging(mb);
    }
}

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
void HashRuleInstaller::installGoalDemandVariant(Memory& mb, const StrSpan* key, int32_t keyN,
        StrSpan markedArg, StrSpan identity, StrSpan validity, bool stagePatterns) {
    // A goal near-miss comes from a demand variant, which a batch whose
    // markers are never served does not install (D-867).
    assert(!markersLost(parameters)
        && "installGoalDemandVariant: a batch that installs no demand variant has no goal near-miss");
    constexpr int32_t kKeyCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
    assert(keyN >= 2 && keyN <= kKeyCap
        && "installGoalDemandVariant: an implication needs present premises and its operator premise");
    const int32_t index = keyN - 1;
    {
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argN = getArgsSpans(key[index], args, ExecutionParameters::MAX_ARITY);
        int32_t occurrences = 0;
        for (int32_t a = 0; a < argN; ++a)
            if (equalSpans(args[a], markedArg)) ++occurrences;
        assert(occurrences == 1
            && "installGoalDemandVariant: the output occurs once in the operator premise");
        (void)occurrences;
        for (int32_t i = 0; i < index; ++i) {
            const int32_t n = getArgsSpans(key[i], args, ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < n; ++a)
                assert(!equalSpans(args[a], markedArg)
                    && "installGoalDemandVariant: a present premise names the output");
        }
    }
    // The key is every element but the operator premise, in run order, so
    // the run itself is the subkey.
    int binary[kKeyCap];
    for (int32_t i = 0; i < keyN; ++i) binary[i] = (i == index) ? 0 : 1;
    const unsigned slot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : genScratchArenas().slotCount() - 1;
    const NameId ownerVid = mb.nameMap.encode(validity);
    const RuleOwner owner = packRuleOwner(mb.ruleInterner.encode(identity), ownerVid);
    ++mb.ruleStagingArmDepth;
    const int32_t pools[3] = {
        JoinRuleStore::kPoolAll, JoinRuleStore::kPoolLocal, JoinRuleStore::kPoolNewLocal };
    for (const int32_t pool : pools) {
        KeyEncodeMemo memo;
        memo.bind(key, keyN);
        // No rule owns the implication's copy, so its records carry no rule
        // ownership (rule owner 0).
        admissionMarkers.installAdmissionMarkerVariants(key, static_cast<std::size_t>(keyN),
            static_cast<std::size_t>(index), markedArg, binary, key, index,
            mb.joinRules, pool, mb.nameMap, mb.ruleInterner, identity, ownerVid, owner,
            /*ruleOwner=*/0, /*ordis2Demand=*/false, RuleIndexOp{}, memo,
            RuleJustification::goalDemand);
        if (stagePatterns) {
            RuleIndexStaging& staging = gl::HashRuleIndex::acquireStagingOfPool(mb, pool, slot);
            // The present premises as premise patterns of the owner, so
            // the request statement filter admits their facts (I-300).
            gl::HashRuleIndex::reopenPremisePatternScope(mb.lbMemory.premisePatternsOfPool(pool),
                ownerVid);
            for (int32_t i = 0; i < index; ++i) {
                const IntEncodedExpr& premise = memo.at(i, mb.nameMap);
                int32_t anchorSlot[ExecutionParameters::MAX_ARITY] = {};
                gl::HashRuleIndex::stagePremisePattern(staging.premisePatterns, premise,
                    0, anchorSlot, ownerVid, static_cast<int32_t>(static_cast<uint64_t>(owner) >> 32));
                gl::HashRuleIndex::stagePremiseColours(staging.premisePatterns, premise,
                    0, kUnrankedPremiseColours, 0);
            }
        }
    }
    --mb.ruleStagingArmDepth;
    if (mb.ruleStagingArmDepth == 0) {
        gl::HashRuleIndex::closeRuleIndexStaging(mb);
    }
}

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
RuleOwner HashRuleInstaller::installGoalBacktrackCatcher(Memory& mb, const StrSpan* key, int32_t keyN,
        StrSpan identity, StrSpan validity) {
    assert(!markersLost(parameters)
        && "installGoalBacktrackCatcher: a batch whose markers are never served installs no catcher");
    constexpr int32_t kKeyCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1;
    assert(keyN >= 2 && keyN <= kKeyCap
        && "installGoalBacktrackCatcher: a catcher needs other premises and its missing premise");
    const int32_t index = keyN - 1;
    // The key is every element but the missing premise, in run order, so the
    // run itself is the subkey.
    int binary[kKeyCap];
    for (int32_t i = 0; i < keyN; ++i) binary[i] = (i == index) ? 0 : 1;
    const NameId ownerVid = mb.nameMap.encode(validity);
    const RuleOwner owner = goalBacktrackCatcherOwner(mb, identity, ownerVid);
    ++mb.ruleStagingArmDepth;
    const int32_t pools[3] = {
        JoinRuleStore::kPoolAll, JoinRuleStore::kPoolLocal, JoinRuleStore::kPoolNewLocal };
    for (const int32_t pool : pools) {
        KeyEncodeMemo memo;
        memo.bind(key, keyN);
        admissionMarkers.installAdmissionMarkerVariants(key, static_cast<std::size_t>(keyN),
            static_cast<std::size_t>(index), StrSpan(), binary, key, index,
            mb.joinRules, pool, mb.nameMap, mb.ruleInterner, identity, ownerVid, owner,
            /*ruleOwner=*/0, /*ordis2Demand=*/true, RuleIndexOp{}, memo,
            RuleJustification::goalBacktrack);
    }
    --mb.ruleStagingArmDepth;
    if (mb.ruleStagingArmDepth == 0) {
        gl::HashRuleIndex::closeRuleIndexStaging(mb);
    }
    return owner;
}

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
int32_t HashRuleInstaller::removeGoalBacktrackCatcher(Memory& mb, RuleOwner owner) {
    return mb.joinRules.kill(owner,
        JoinRuleStore::kPoolAll | JoinRuleStore::kPoolLocal | JoinRuleStore::kPoolNewLocal);
}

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
RuleOwner HashRuleInstaller::goalBacktrackCatcherOwner(Memory& mb, StrSpan identity, NameId scope) {
    assert(scope != 0 && "goalBacktrackCatcherOwner: a registered scope");
    const StrSpan prefix(kGoalBacktrackCatcherOwnerPrefix,
        static_cast<int32_t>(std::strlen(kGoalBacktrackCatcherOwnerPrefix)));
    const unsigned strSlot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : scratchArenas().slotCount() - 1;
    ScratchArena& strings = scratchArenas().forSlot(strSlot);
    ScratchScope frame(strings);
    char* text = strings.allocBytes(prefix.len + identity.len);
    std::memcpy(text, prefix.ptr, static_cast<std::size_t>(prefix.len));
    std::memcpy(text + prefix.len, identity.ptr, static_cast<std::size_t>(identity.len));
    return packRuleOwner(mb.ruleInterner.encode(StrSpan(text, prefix.len + identity.len)), scope);
}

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
int32_t HashRuleInstaller::extractRemainingArgs(StrSpan str, StrSpan* out, int32_t cap) {
    int32_t count = 0;
    const StrSpan s = str;
    const int32_t n = s.len;

    // Byte-exact trim twin of ce::trimCopy: the IDENTICAL
    // std::isspace(static_cast<unsigned char>(c)) predicate on both ends, so it
    // matches trimCopy byte-for-byte under any locale (MPL is space-free — this
    // trims nothing in practice — but byte-fidelity keeps the twin honest).
    const auto trimSpan = [](StrSpan t) -> StrSpan {
        int32_t i = 0;
        while (i < t.len && std::isspace(static_cast<unsigned char>(t.ptr[i]))) ++i;
        int32_t j = t.len;
        while (j > i && std::isspace(static_cast<unsigned char>(t.ptr[j - 1]))) --j;
        return StrSpan(t.ptr + i, j - i);
    };

    // 1. Check >[...] blocks (Strict Forbidden Zone for "u_"). Lexical twin of
    //    the unanchored iterator over >\[([^\]]*)\]: an attempt needs "> [" at
    //    pos, the group runs to the FIRST ']' at/after pos+2, resume after ']';
    //    a failed start advances one byte; no ']' at/after an attempt means no
    //    match here NOR at any later attempt (\] can never match), so terminate.
    {
        int32_t pos = 0;
        while (pos + 1 < n) {
            if (s.ptr[pos] != '>' || s.ptr[pos + 1] != '[') { ++pos; continue; }
            int32_t close = pos + 2;
            while (close < n && s.ptr[close] != ']') ++close;
            if (close >= n) break;   // no ']' here nor at any later attempt
            // group = [pos+2, close): comma-split, trim, assert no u_.
            int32_t start = pos + 2;
            for (int32_t p = pos + 2; p <= close; ++p) {
                if (p == close || s.ptr[p] == ',') {
                    const StrSpan token = trimSpan(StrSpan(s.ptr + start, p - start));
                    if (token.len > 0) {
                        const bool hasUPrefix = token.len >= 2
                            && token.ptr[0] == 'u' && token.ptr[1] == '_';
                        assert(!hasUPrefix && "Violation: Argument starting with 'u_' found inside >[...] block");
                        (void)hasUPrefix;
                    }
                    start = p + 1;
                }
            }
            pos = close + 1;
        }
    }

    // 2. Collect "u_" args from [...] blocks (NOT preceded by '>'). Lexical twin
    //    of the unanchored iterator over \[([^\]]*)\]: an attempt needs '[' at
    //    pos, the group runs to the first ']', resume after ']' ALWAYS, but the
    //    group is SKIPPED (not the consume) when the '[' is preceded by '>' —
    //    the old loop's `continue`; a naive skip-and-rescan of the interior
    //    would diverge (the "[a>[b]c]" trap).
    {
        int32_t pos = 0;
        while (pos < n) {
            if (s.ptr[pos] != '[') { ++pos; continue; }
            int32_t close = pos + 1;
            while (close < n && s.ptr[close] != ']') ++close;
            if (close >= n) break;   // no ']' here nor at any later attempt
            const bool skip = (pos > 0 && s.ptr[pos - 1] == '>');
            if (!skip) {
                int32_t start = pos + 1;
                for (int32_t p = pos + 1; p <= close; ++p) {
                    if (p == close || s.ptr[p] == ',') {
                        const StrSpan token = trimSpan(StrSpan(s.ptr + start, p - start));
                        if (token.len >= 2 && token.ptr[0] == 'u' && token.ptr[1] == '_') {
                            // uCount = non-overlapping "u_" occurrences, step +2
                            // (replicating the old `p = find("u_", p); p += 2`).
                            int uCount = 0;
                            int32_t q = 0;
                            while (q + 1 < token.len) {
                                if (token.ptr[q] == 'u' && token.ptr[q + 1] == '_') {
                                    ++uCount; q += 2;
                                } else {
                                    ++q;
                                }
                            }
                            assert(uCount == 1 && "Argument starting with 'u_' must not contain additional 'u_' substrings");
                            (void)uCount;
                            // Emit the "u_"-stripped slice (a view into `str`;
                            // token == "u_" emits the empty slice, the substr(2)
                            // twin). The caller dedups/sorts (e.g. into a set).
                            assert(count < cap && "extractRemainingArgs: out capacity exceeded");
                            out[count++] = StrSpan(token.ptr + 2, token.len - 2);
                        }
                        start = p + 1;
                    }
                }
            }
            pos = close + 1;
        }
    }

    return count;
}
}
