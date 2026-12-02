/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "hash_rule_installer.hpp"
#include "../logical_block/demand_built_rules.hpp"
#include "join_rules.hpp"
#include "../infra/join_mode.hpp"
namespace gl {
/// @brief Bind inputs for hash rule installer.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionMarkers Borrowed AdmissionMarkerBuilder interface or state; must outlive this component.
/// @param hashRuleClassifier Borrowed HashRuleClassifier interface or state; must outlive this component.
/// @param implicationMultiplier Borrowed ImplicationMultiplier interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param unaryMemory Borrowed UnaryRuleMemory interface or state; must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
HashRuleInstaller::HashRuleInstaller(AdmissionMarkerBuilder& admissionMarkers, HashRuleClassifier& hashRuleClassifier, ImplicationMultiplier& implicationMultiplier, const ProverParameters& parameters, UnaryRuleMemory& unaryMemory, AdmissionMemory& admissionMemory) : admissionMarkers(admissionMarkers), hashRuleClassifier(hashRuleClassifier), implicationMultiplier(implicationMultiplier), parameters(parameters), unaryMemory(unaryMemory), admissionMemory(admissionMemory) {}

/// @brief Install one implication: one join rule record per multiplied
    /// copy in the pools it enters, plus the copy's index entries.
    ///
    /// @details
    /// Path 1 of the hash-engine rule installation: head-implication LMV inserts.
    /// Each call corresponds to one head-implication that the prover wants to
    /// register with the hash engine for later firing.
    ///
    /// The body unfolds in three logical phases:
    ///
    /// 1. **multiplyImplication.** The producer implication is expanded via
    ///    `multiplyImplication(originalImplication)` into one or more copies that
    ///    differ in how their bound variables and remaining-args are partitioned.
    ///    Copy 0 reuses the caller-supplied `key`/`value`; copies 1..N synthesize
    ///    their own from `multiplyImplication`'s output. Provenance for the
    ///    multiplied copies is recorded in `mb.exprOriginMap` (and the mail-out
    ///    mirror) under the `"multiplied from"` tag, capped per `max_origin_per_expr`
    ///    (`compressor_max_origins_per_expr` in compressor mode).
    /// 2. **Per-copy ordering.** For each copy, the first sorted ordering of
    ///    its premises (`sortedPremiseOrdering`) is encoded; its variable
    ///    numbering (`joinAtomsFromEncoded`) renames the head into its value
    ///    variant.
    /// 3. **Join record + admission.** Append the copy's join rule record
    ///    (`appendJoinRule`) carrying the value, levels, justification,
    ///    originalImplication, remainingArgs and validityName. Set `productOfDisintegration` per
    ///    [D-32](../../docs/agentic_swdd/40_decisions.md#d-32) when the producing
    ///    implication has at least one `u_`-prefixed premise arg (this gates
    ///    later OR-disintegration on the head-firing path). When
    ///    `performAdmissionMapUpdate == true`, also call into the admission
    ///    side via `updateAdmissionMap3` so the `(expression, scope)` pair
    ///    is registered in the overall memory's admission map.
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
    ///                                provenance and for `multiplyImplication`.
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
    /// @param performAdmissionMapUpdate If true, call `updateAdmissionMap3`
    ///                                in lockstep with the LMV install.
    /// @param originalImplicationClean De-renamed form used as the antecedent
    ///                                in `"multiplied from"` origin records.
    /// @param validityName            Scope at which the rule fires. `"main"`
    ///                                or a `_boundary_`-bearing form minted via
    ///                                `NameMap::encodePush` per
    ///                                [I-2](../../docs/agentic_swdd/30_invariants.md#i-2).
    /// @param op                      `Install`, the `Remove` policy, or a
    ///                                store `Arrival` (D-663):
    ///                                the copies' history rows, rule-interner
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
    /// @param multiply                False installs (or removes) the rule as
    ///                                given, without its multiplied copies
    ///                                (D-628).
    ///
    /// @pre  `mb.lbMemory.manager` is resident — the join rule store and the
    ///       owner maps install onto it.
    /// @post The block's join rule store holds the new records. Origin
    ///       entries are added under the `"multiplied from"` tag for each
    ///       non-zero copy.
    /// @invariant [I-2](../../docs/agentic_swdd/30_invariants.md#i-2) — non-`"main"`
    ///            validityName must be minted via `NameMap::encodePush`.
    /// @invariant [I-3](../../docs/agentic_swdd/30_invariants.md#i-3) — when this function
    ///            calls `nm.decode()` / reads `idToSub[]`, the result is
    ///            copied before any nested mint (re-entrance through
    ///            `multiplyImplication` may grow the underlying vectors).
    /// @invariant [I-25](../../docs/agentic_swdd/30_invariants.md#i-25) — cross-scope
    ///            deposits keep `validityName` end-to-end via
    ///            `ExpressionWithValidity` pairs.
    /// @see `HashRuleEvaluator::fireRuleRecord` — consumer of the LMVs installed
    ///      here (through the join's rule records).
    /// @see `inference/hash_rule_installer.hpp::updateAdmissionMap3` — admission-side counterpart.
    /// @see `multiplyImplication` (`inference/hash_rule_installer.cpp`) — generator of the per-copy
    ///      key/value pairs.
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
        bool weakHypothesisInstall,
        bool multiply) {

        // 0% heap: the caller feeds spans over its own stable bytes and this
        // install body reads them directly (key = keyRun, value = valueSpan,
        // remainingArgs = the sorted-unique remRun, original / justification /
        // clean / validity = their spans). Byte-identical: the ordered chain +
        // the sorted-unique remaining-arg run are preserved.

        // A demand-built rule's head is built only for a demand on its
        // witness (D-596): a rule citing
        // that head as a premise would never see it. An equality
        // introduction's head is exempt (`citesHead` skips it): its
        // consumers stay installed, and its instances are built where a
        // goal, a known negation or a variable-copy request asks for them
        // (D-815).
        for (int32_t k = 0; k < keyN; ++k)
            assert(!DemandBuiltRuleRegistry::instance().citesHead(keyRun[k])
                && "addToHashMemory: a rule cites a demand-built rule's head as a premise");

        // A rule installed from non-derived material (the {-1} statement
        // level tier, e.g. a mail-carried non-derived implication) has no
        // level constraints — that is the empty-set convention (I-51). Rule
        // level sets therefore stay empty-or-real; the {-1} tier never
        // enters hash memory.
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
        // The pools in ascending bit order, the pool of all rules first: the
        // order of every per-pool write below. The pool of all rules is the
        // overall memory's: its chains, admission triggers and unary memory
        // belong to it alone.
        int32_t poolRun[4];
        int32_t poolN = 0;
        for (int32_t bit = JoinRuleStore::kPoolAll; bit <= JoinRuleStore::kPoolMailed; bit <<= 1)
            if ((pools & bit) != 0) poolRun[poolN++] = bit;
        const bool toAll = (pools & JoinRuleStore::kPoolAll) != 0;
        // A removal leaves owner-less entries behind for the end-of-apply
        // compaction (eraseOwnerlessEntries / eraseOwnerlessPremisePatterns)
        // — flag the pool's index. The mailed pool keeps none.
        if (op.isRemove() && pools != JoinRuleStore::kPoolMailed)
            mb.lbMemory.premisePatternsOwnerlessPending(pools) = true;
        if (op.isRemove() && toAll)
            unaryMemory.forgetUnaryImplication(mb, originalImplicationSpan, validityNameSpan);

        // Own multiplyImplication loop — fully independent from addToHashMemory.
        // The span form emits each copy onto mulStrArena (string tier) as a
        // CopyRef index on mulGenArena (page tier, I-124); each copy is read as a
        // zero-copy copySpan over mulStrArena (0% heap). mulStrScope holds the
        // copies live across the whole loop.
        // Per-registry slot derivation: both registries carry logicalCores
        // worker slots plus one DEDICATED reserved single-threaded slot (index
        // logicalCores), and each fallback still reads its OWN slotCount().
        // Workers (gl::WorkerContext::coreId() >= 0) use their own coreId on both —
        // disjoint arenas, in range for both registries.
        const unsigned mulStrSlot = (gl::WorkerContext::coreId() >= 0)
            ? static_cast<unsigned>(gl::WorkerContext::coreId())
            : scratchArenas().slotCount() - 1;
        const unsigned mulGenSlot = (gl::WorkerContext::coreId() >= 0)
            ? static_cast<unsigned>(gl::WorkerContext::coreId())
            : genScratchArenas().slotCount() - 1;
        ScratchArena& mulStrArena = scratchArenas().forSlot(mulStrSlot);
        ScratchScope mulStrScope(mulStrArena);
        ScratchArena& mulGenArena = genScratchArenas().forSlot(mulGenSlot);
        DirtyState mulDirty = DirtyState::Clean;
        PagedVector<CopyRef> copies(&mulGenArena, &mulDirty);
        // The premise-pattern index of every pool that keeps one, in pool
        // order (the mailed pool keeps none: its rules enter the pool of all
        // rules in the same build), and for an install the rule-index staging
        // serving each on this slot (a removal uses the direct doors): the
        // overall memory's for the pool of all rules (its chains and premise
        // patterns), the index's own for the local and the new local pool.
        // Every pool receives the records of the same build: the copies and
        // the join record are computed once. The install stages every index
        // write; the window's closer flushes the stagings. The install is a
        // staging window of its own: a nested deposit into the same LB (a
        // copy equality, an integration seed) shares the bindings and must
        // not close them from under this install — the outermost window
        // closes all three indexes.
        PremisePatternMap* patternIndexes[3] = { nullptr, nullptr, nullptr };
        RuleIndexStaging* patternStagings[3] = { nullptr, nullptr, nullptr };
        int32_t patternN = 0;
        for (int32_t p = 0; p < poolN; ++p) {
            if (poolRun[p] == JoinRuleStore::kPoolMailed) continue;
            patternIndexes[patternN] = &mb.lbMemory.premisePatternsOfPool(poolRun[p]);
            if (!op.isRemove())
                patternStagings[patternN] =
                    &gl::HashRuleIndex::acquireStagingOfPool(mb, poolRun[p], mulGenSlot);
            ++patternN;
        }
        // The staging of the overall memory's chains (an install into the
        // pool of all rules): the first staging, the pool of all rules
        // leading the pool order.
        RuleIndexStaging* const chainStaging =
            (toAll && !op.isRemove()) ? patternStagings[0] : nullptr;
        // The join records of this install: one per installed rule, in every
        // pool the install writes.
        JoinRuleStore* const joinStore =
            (op.isRemove() || op.isArrival()) ? nullptr : &mb.joinRules;
        ++mb.ruleStagingArmDepth;
        {
            RT_SCOPE_HERE("HM_MULTIPLY");
            if (multiply) {
                implicationMultiplier.multiplyImplication(originalImplicationSpan, mulStrArena, copies);
            } else {
                // The rule as given is its only copy (D-628).
                const ArenaOffset off = mulStrArena.alloc(originalImplicationSpan.len, 1);
                std::memcpy(mulStrArena.resolve(off), originalImplicationSpan.ptr,
                            static_cast<std::size_t>(originalImplicationSpan.len));
                copies.push_back(CopyRef{ off, originalImplicationSpan.len });
            }
            RT_NOTE_ITERATIONS_HERE(copies.size());   // copies produced
        }

        for (int32_t c = 0; c < copies.size(); ++c) {
            RT_SCOPE_HERE("HM_COPY");
            const CopyRef cr = copies[c];
            const StrSpan copySpan(
                reinterpret_cast<const char*>(mulStrArena.resolve(cr.off)), cr.len);
            // curKey is a StrSpan run; curOrigImpl == copySpan (mulStrArena,
            // stable for this copy iteration).
            StrSpan curKeyRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t curKeyN = 0;
            StrSpan curValueSpan;

            if (c == 0) {
                for (int32_t i = 0; i < keyN; ++i) {
                    assert(curKeyN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                        && "addToHashMemory: curKey element count exceeds cap");
                    curKeyRun[curKeyN++] = keyRun[i];
                }
                curValueSpan = valueSpan;
            } else {
                // Track history for multiplied copies (L3 span-record door; drops
                // the EWV / OriginLine build).
                if (parameters.trackHistory && !op.indexOnly) {
                    RT_SCOPE_HERE("HM_COPY_HISTORY");
                    const OriginDep mulDeps[1] = {
                        { originalImplicationCleanSpan, validityNameSpan } };
                    const int mulCap = (parameters.compressor_mode
                        ? parameters.compressor_max_origins_per_expr
                        : parameters.max_origin_per_expr);
                    addOriginEncoded(mb.exprOriginMap, mb.originInterner, copySpan,
                        validityNameSpan, OriginTag::multipliedFrom, mulDeps, 1, mulCap);
                    // Direct mailOut.exprOriginMap write — DOCUMENTED EXCEPTION
                    // to the fillMailOut-sole-writer policy. The multiplied
                    // implication installs as a *rule* in overallHashMemory
                    // (and never lands in intEncodedStatements /
                    // intLocalEncodedStatementsDelta), so `fillMailOut` cannot
                    // propagate the "multiplied from" history line via the
                    // delta-driven copy. See I-64 Caveats.
                    mb.addMailOutOrigin(copySpan, validityNameSpan,
                        OriginTag::multipliedFrom, mulDeps, 1, mulCap);
                }

                // Row 238: span twin — curKey from each triple's key (get<0>),
                // curValue = head. Spans slice copySpan (mulStrArena, stable).
                // A merged copy keeps its premise count, which the verifier's
                // `multiplied from` check pairs one to one with the source's.
                RT_SCOPE_HERE("HM_COPY_DISINT");
                ce::disintegrateImplicationSpans(copySpan, curValueSpan,
                    [&curKeyRun, &curKeyN](StrSpan keySpan, const StrSpan*, int32_t) {
                        assert(curKeyN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                            && "addToHashMemory: curKey element count exceeds cap");
                        curKeyRun[curKeyN++] = keySpan;
                    });
            }

            // One encode per premise per copy: every sorted ordering and every
            // admission derivative below reads this memo. The lazy fill keeps
            // the NameMap first-touch order (a premise is first read where it
            // used to be first encoded).
            KeyEncodeMemo encMemo;
            encMemo.bind(curKeyRun, curKeyN);

            // The rule's owner identity in the block's rule indexes: the copy
            // text's ruleInterner id + the install scope's NameMap id, recorded
            // on the originals chain and the join records the install below
            // writes, so a later removal of this rule deletes exactly its
            // owner from each. Minted here, before the chain ids, so the owner
            // exists for the originals insert.
            int32_t copyImplId = 0;
            NameId ownerVid = 0;
            RuleOwner owner = 0;
            RuleOwner ruleOwner = 0;
            {
                RT_SCOPE_HERE("HM_COPY_OWNER_MINT");
                copyImplId = mb.ruleInterner.encode(copySpan);
                ownerVid = mb.nameMap.encode(validityNameSpan);
                owner = packRuleOwner(copyImplId, ownerVid);
                ruleOwner = packRuleOwner(
                    mb.ruleInterner.encode(originalImplicationSpan), ownerVid);
            }
            // The copy's owning rules live on its join records
            // (`JoinRuleRecord::ruleOwner`, `ownerPools`): two rules can
            // multiply into one copy text, so the install stamps this rule on
            // every record it appends for the copy, and a removal releases
            // the rule's ownership of the copy in the removal's pool
            // (`JoinRuleStore::releaseCopyOwner`) — the copy's index entries
            // and join records are touched only when no other rule owns the
            // copy any more. The removal follows the multiplication exactly —
            // several copies, several releases; no copy (the trivial-head
            // skip), nothing released, nothing installed. A copy above the
            // install key bound carries its ownership on an owner-only record
            // (below). An arrival appends no join record: the store holds the
            // copy's owners (D-663).
            if (op.isRemove()) {
                RT_SCOPE_HERE("HM_COPY_OWNERS");
                const int32_t remaining = mb.joinRules.releaseCopyOwner(
                    owner, ruleOwner, pools);
                if (remaining > 0) {
                    continue;   // another rule still owns this copy
                }
                // The rule's join records (head and marker records alike)
                // leave the pool.
                mb.joinRules.kill(owner, pools);
            }

            if (!op.isRemove() && !op.indexOnly && !op.registrationOnly
                && toAll
                && curKeyN > 0 && equalSpans(justificationSpan, StrSpan("implication", 11))) {
                // Local unless the build also feeds the mailed pool (an
                // external-mail absorb).
                unaryMemory.rememberUnaryImplication(mb, curKeyRun, curKeyN, curValueSpan, copySpan,
                    originalImplicationSpan, validityNameSpan, levels, levelCount,
                    (pools & JoinRuleStore::kPoolMailed) == 0, op.isArrival());
            }

            // --- Shared members (path-independent, needed for integration) ---
            // implication = curKey + curValue as a StrSpan run.
            StrSpan implRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
            int32_t implRunN = 0;
            for (int32_t i = 0; i < curKeyN; ++i) implRun[implRunN++] = curKeyRun[i];
            implRun[implRunN++] = curValueSpan;
            // Positional value-id mint (byte-identical to encodeValueVector, I-84);
            // the originals chain gains this rule as an owner via the raw
            // encodeIdVecKeyInto door (no owning IdVecKey). A store arrival's
            // chain lives in the store.
            if (!op.isArrival()) {
                RT_SCOPE_HERE("HM_ORIGINALS_CHAIN");
                int32_t implIds[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
                for (int32_t i = 0; i < implRunN; ++i)
                    implIds[i] = mb.ruleInterner.encode(implRun[i]);
                char ivKeyBuf[4 * (ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2)];
                const int32_t ivLen = encodeIdVecKeyInto(implIds, implRunN,
                    ivKeyBuf, static_cast<int32_t>(sizeof(ivKeyBuf)));
                const StrSpan ivKey(ivKeyBuf, ivLen);
                // The chains are the overall memory's: only the pool of all
                // rules records them.
                if (!op.isRemove()) {
                    if (chainStaging != nullptr)
                        gl::HashRuleIndex::stageOwnerToRun(chainStaging->originals, ivKey, owner);
                } else if (toAll
                           && op.firstVisit(RuleIndexOp::Chain, ivKey, owner, mulGenArena)) {
                    gl::HashRuleIndex::removeOwnerFromRun(mb.overallHashMemory.originals, ivKey, owner,
                                       mulGenArena);
                }
            }
            if (toAll) {
                // The admission triggers are the overall memory's: only an
                // install into the pool of all rules reads them.
                HashMemory& trigTarget = mb.overallHashMemory;
                // Decoded-lex INDEX over the triggers, sorted by decodeTemplateKeyView
                // (template then validity, compareSpans) — reproduces the former
                // std::sort(triggerRows) order (I-84). Per row copyFrom template +
                // validity to the string tier (MANDATORY: makeAdmissionKeys mints
                // templateInterner, the SAME interner the trigger decodes from, I-3).
                RT_SCOPE_HERE("HM_TRIGGERS");
                auto& trig = trigTarget.triggersForAdmissionSetIntegration;
                const int32_t trigN = trig.count();
                RT_NOTE_ITERATIONS_HERE(trigN);
                if (trigN > 0 && !op.isRemove() && !op.indexOnly && !op.registrationOnly) {   // admission keys are install-only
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
            }

            // A store arrival's marker variants live in the store. Every
            // pool receives its own marker variants, in pool order.
            if (!op.isArrival()) {
            RT_SCOPE_HERE("HM_ADMISSION_NORMKEYS");
            for (int32_t p = 0; p < poolN; ++p) {
                admissionMarkers.makeNormalizedKeysForAdmission(curKeyRun, curKeyN, mb.joinRules,
                    poolRun[p], mb.nameMap, mb.ruleInterner, curValueSpan, minNumOperatorsKey,
                    copySpan, validityNameSpan, ruleOwner, &mb, op, &encMemo,
                    equalSpans(justificationSpan, StrSpan("integration", 11)), goalNearMiss);
            }
            }

            // Remaining args: c==0 = the caller's sorted-unique remRun; c!=0 =
            // getRemainingArgs over curKeyRun (u_ vars may have been equalized),
            // also sorted-unique. 0% heap.
            const StrSpan* curRemRun;
            int32_t curRemN;
            StrSpan remScratch[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            if (c == 0) {
                curRemRun = remRun; curRemN = remN;
            } else {
                RT_SCOPE_HERE("HM_REMARGS_MINT");
                curRemN = gl::HashKeyBuilder::getRemainingArgs(curKeyRun, curKeyN, remScratch,
                    ExecutionParameters::MAX_ADMISSION_REM_ARGS);
                curRemRun = remScratch;
            }

            if (performAdmissionMapUpdate && !op.isRemove() && !op.indexOnly && !op.registrationOnly)
            {
                RT_SCOPE_HERE("HM_UPDATE_ADMISSION_MAP");
                // PREMISES ONLY (curKeyRun), never the head: the
                // premise-completion demand asks for a missing premise
                // instance; the head is the rule's product and is never a
                // demand (D-379 — the head-marker
                // bug filed `!(in3[q,d,t,marker])` demands on the `×` slot
                // of the negated-existence expansion rules). The stored
                // admission key list is therefore the premise chain, and
                // the `isAdmitted` re-key replays premises only. The demand
                // is filed at the installing rule's own scope: a rule that
                // lives in an OR case branch demands only inside that
                // branch (the route-(a) probe reads the exact scope plus
                // strict ancestors), never at `main`.
                admissionMemory.updateAdmissionMap(mb,
                    curKeyRun, curKeyN,
                    curRemRun, curRemN,
                    maxAdmissionDepth,
                    maxSecondaryNumber,
                    admissionFlags,
                    validityNameSpan,
                    false,
                    weakHypothesisInstall);
            }

            // A store arrival ends here: every record below is an index
            // entry the stream's store holds (D-663). The
            // copy's premises are still encoded into the block's name map,
            // so each signed predicate a store core names is present in the
            // block (addStoreCores).
            if (op.isArrival()) {
                for (int32_t i = 0; i < curKeyN; ++i) (void)encMemo.at(i, mb.nameMap);
                continue;
            }

            // --- Inner: add this single key/value to int hash memory ---
            const int32_t n = curKeyN;
            NameMap& nm = mb.nameMap;

            // Premise patterns of this copy (the request statement filter,
            // premisePatternAdmits): every premise a rule of the copy reads is
            // owned by the copy at the install scope. The memo
            // already holds the encode of each such premise, so the reads here
            // mint nothing. An install also reopens a scope a subtree wipe
            // closed; a removal deletes the copy's owners.
            const auto premisePatternsOfCopy = [&](bool everyPremiseEncoded) {
                RT_SCOPE_HERE("HM_PREMISE_PATTERNS");
                // Every premise-pattern index of the install's pools, in
                // pool order (the mailed pool keeps none).
                if (!op.isRemove()) {
                    for (int32_t q = 0; q < patternN; ++q)
                        gl::HashRuleIndex::reopenPremisePatternScope(*patternIndexes[q], ownerVid);
                }
                // The copy's first positive anchor premise: a slot of another
                // premise that holds one of its variables is tied to that
                // anchor slot (premiseAnchorTies). Copied: the memo may move
                // on a later encode.
                IntEncodedExpr anchorPremise{};
                int32_t anchorIndex = -1;
                for (int32_t i = 0; i < n && anchorIndex < 0; ++i) {
                    if (!encMemo.filled[i]) continue;
                    const IntEncodedExpr& candidate = encMemo.at(i, nm);
                    if (candidate.isAnchor == 0 || candidate.negation != 0) continue;
                    anchorPremise = candidate;
                    anchorIndex = i;
                }
                const NameId equalityName = nm.lookup(StrSpan("=", 1));
                bool everyPremiseEncodedHere = true;
                for (int32_t i = 0; i < n; ++i)
                    if (!encMemo.filled[i]) everyPremiseEncodedHere = false;
                // The copy's colour words (colourCopyPremises). A copy with a
                // premise the memo never encoded, or with more premises than
                // a key holds, stays unranked.
                int64_t colourWords[ExecutionParameters::MAX_EXPRESSIONS];
                int64_t foreignNames[ExecutionParameters::MAX_EXPRESSIONS];
                const bool coloured = everyPremiseEncodedHere && n <= ExecutionParameters::MAX_EXPRESSIONS;
                if (coloured) {
                    IntEncodedExpr copyPremises[ExecutionParameters::MAX_EXPRESSIONS];
                    for (int32_t i = 0; i < n; ++i) copyPremises[i] = encMemo.at(i, nm);
                    NameId chainAnchors[ExecutionParameters::MAX_ARITY];
                    const int32_t chainAnchorN = blockChainAnchorNames(mb, chainAnchors,
                        ExecutionParameters::MAX_ARITY);
                    colourCopyPremises(copyPremises, n, anchorIndex, equalityName,
                                       chainAnchors, chainAnchorN, colourWords, foreignNames);
                }
                for (int32_t i = 0; i < n; ++i) {
                    if (!encMemo.filled[i]) {
                        assert(!everyPremiseEncoded
                            && "addToHashMemory: a premise of an installed copy was never encoded");
                        continue;
                    }
                    const IntEncodedExpr& premise = encMemo.at(i, nm);
                    int32_t anchorSlot[ExecutionParameters::MAX_ARITY];
                    const int64_t tieMask = (anchorIndex >= 0 && i != anchorIndex)
                        ? premiseAnchorTies(premise, anchorPremise, anchorSlot) : 0;
                    if (op.isRemove()) {
                        if (patternN > 0)
                            gl::HashRuleIndex::removePremisePattern(*patternIndexes[0], op, premise,
                                tieMask, anchorSlot, ownerVid, copyImplId, mulGenArena);
                        continue;
                    }
                    const int64_t colours = coloured ? colourWords[i] : kUnrankedPremiseColours;
                    const int64_t foreign = coloured ? foreignNames[i] : 0;
                    for (int32_t q = 0; q < patternN; ++q) {
                        gl::HashRuleIndex::stagePremisePattern(patternStagings[q]->premisePatterns,
                            premise, tieMask, anchorSlot, ownerVid, copyImplId);
                        gl::HashRuleIndex::stagePremiseColours(patternStagings[q]->premisePatterns,
                            premise, tieMask, colours, foreign);
                    }
                }
            };

            if (n > parameters.sizeAllPermutationsAna) {
                // The copy has more premises than an install key holds: it
                // gets no head record, but its admission-marker
                // variants (makeNormalizedKeysForAdmission above) are already
                // installed. Their premises are exactly the ones the memo
                // encoded, and those carry the copy's premise patterns. An
                // install appends the copy's owner-only record for the pools
                // and the rule owner the head record would have had
                // (`JoinRuleStore::appendOwnerOnly`): the rule owns the copy
                // in those pools whether or not a marker variant qualified,
                // so the removal's reference count and every ownership reader
                // answer for this copy as for a copy with a head record. A
                // removal released the rule's ownership above.
                if (!op.isRemove()) {
                    assert(joinStore != nullptr
                        && "addToHashMemory: an install of a copy above the key bound writes the join store");
                    joinStore->appendOwnerOnly(owner, ruleOwner, pools);
                }
                premisePatternsOfCopy(false);
                continue;
            }

            // idsRun[i] = the core expression span of curKeyRun[i], the text the
            // premise ordering sorts by.
            StrSpan idsRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            for (int32_t i = 0; i < n; ++i)
                idsRun[i] = extractExpressionSpan(curKeyRun[i]);

            const unsigned genSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
            ScratchArena& genArena = genScratchArenas().forSlot(genSlot);
            const unsigned strSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : scratchArenas().slotCount() - 1;
            ScratchArena& strArena = scratchArenas().forSlot(strSlot);


            // Both shape detectors read only curKeyRun / curValueSpan: one
            // detection per multiplied copy.
            bool copyOrIntro = false;
            bool copySubsetExclusion = false;
            {
                RT_SCOPE_HERE("HM_SHAPE_DETECT");
                copyOrIntro = hashRuleClassifier.isOrIntroInstall(curKeyRun, curKeyN, curValueSpan);
                copySubsetExclusion =
                    hashRuleClassifier.isSubsetExclusionInstall(curKeyRun, curKeyN, curValueSpan);
            }

            {
            RT_SCOPE_HERE("HM_WHOLEKEY_RECORDS");
            // The premises in their first sorted ordering: the join record reads
            // them in this order, which numbers the head template's variables.
            int32_t ordering[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            sortedPremiseOrdering(idsRun, n, ordering);
            ScratchScope orderingScope(strArena);

            // Span-native int encode (no heap EncodedExpression -> no
            // parseArgument): each key element becomes an IntEncodedExpr via
            // the encodeExpression span twin; joinAtomsFromEncoded numbers the
            // variables from it.
            IntEncodedExpr intEncoded[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            const NameId intEncCount = static_cast<NameId>(n);
            assert(intEncCount <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                && "addToHashMemory: key element count exceeds cap");
            {
            RT_SCOPE_HERE("HM_WK_ENCODE");
            for (int32_t k = 0; k < n; ++k) {
                intEncoded[k] = encMemo.at(ordering[k], nm);
            }
            }

            // Remove policy: no record (a removal kills the copy's join
            // records by their owner, above).
            if (!op.isRemove()) {
                JoinAtom atoms[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                NameId variableNames[ExecutionParameters::MAX_KEY_SLOTS];
                const int32_t variableCount = joinAtomsFromEncoded(intEncoded, n, atoms, variableNames);

                // Rename run { variable name -> decimal id } from the record's numbering.
                // decodeView keys: no NameMap mint falls between here and the last
                // replaceKeysScratch use (the mints below are ruleInterner), so
                // decodeView is I-3-safe. Byte-identical to the former lex-ordered
                // std::map (replaceKeysScratch is greedy-longest, order-independent).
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
                    replaceKeysScratch(strArena, curValueSpan, mp2Pairs, mp2PairsN);

                // LMV fields (id-run door). ruleInterner mint ORDER: valueVariant,
                // then each remaining arg (the copy text itself was minted with
                // the owner above). keyIds empty (the head install carries none).
                valueId = mb.ruleInterner.encode(StrSpan(valueVariantS));
                isMarker =
                    containsSpan(StrSpan(valueVariantS), StrSpan("marker", 6));
                } // RT_SCOPE HM_WK_VALUE_VARIANT
                const int32_t originalImplId = copyImplId;
                int32_t remIds[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                {
                RT_SCOPE_HERE("HM_WK_LMV_FIELDS");
                for (int32_t i = 0; i < curRemN; ++i)
                    remIds[i] = mb.ruleInterner.encode(curRemRun[i]);
                }
                const RuleJustification just = ruleJustificationFromString(justificationSpan);

                // D-32: product-of-disintegration — true iff at least one premise
                // (chain element) has an arg starting with "u_" (bound-variable
                // placeholder). Consumed by HashRuleEvaluator::fireRuleRecord to gate
                // OR-disintegration on the head-firing path.
                bool productOf = false;
                {
                RT_SCOPE_HERE("HM_WK_LMV_FIELDS");
                for (int32_t i = 0; i < curKeyN && !productOf; ++i) {
                    StrSpan pArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t pArgsN = getArgsSpans(curKeyRun[i], pArgs,
                                                        ExecutionParameters::MAX_ARITY);
                    for (int32_t a = 0; a < pArgsN; ++a) {
                        if (pArgs[a].len >= 2 && pArgs[a].ptr[0] == 'u' && pArgs[a].ptr[1] == '_') {
                            productOf = true; break;
                        }
                    }
                }
                }

                // D-241: may heads fired
                // by this rule be disintegrated. False for integration
                // instructions and for or-intro-shaped rules (their heads are
                // integration instructions consumed flat); the firing site
                // reads this as the rule-intrinsic half of
                // FiringRecord::doNotDisintegrate.
                const bool disintegrationAllowed =
                    just != RuleJustification::integration
                    && !copyOrIntro;

                // I-184: shape-detected
                // subset-exclusion rules fire PARK-FIRST — the firing site
                // strips the route-(b) open signal from their heads, so the
                // fired reduced or parks in rejectedMapOrdis until the
                // compound-demand map opens it.
                const bool subsetExclusion = copySubsetExclusion;

                // The rule's join record, read in the first sorted ordering:
                // its premise order numbers the variables as this ordering's
                // head template does.
                if (joinStore != nullptr) {
                    RT_SCOPE_HERE("HM_JOIN_RECORD");
                    appendJoinRule(*joinStore, intEncoded, n, valueId, isMarker,
                        nullptr, 0, remIds, curRemN, originalImplId, ownerVid,
                        levels, levelCount, just, productOf, disintegrationAllowed,
                        /*ordisOnly=*/false, subsetExclusion, /*ordis2Demand=*/false,
                        owner, genArena, pools, ruleOwner);
                }
            }
            } // RT_SCOPE HM_WHOLEKEY_RECORDS

            premisePatternsOfCopy(true);
        }

        // The outermost window of this LB closes here (LB seeding, the CE
        // facts, the compressor, a standalone door call): every instance the
        // window's nested rounds staged into is flushed and released. Inside an
        // outer window (the absorbs, the apply, an enclosing install) that
        // window's closer flushes every install of the window at once.
        --mb.ruleStagingArmDepth;
        if (mb.ruleStagingArmDepth == 0) {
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
            /*ruleOwner=*/0, /*ordisOnly=*/false, /*ordis2Demand=*/false, RuleIndexOp{}, memo,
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
