/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "admission_memory.hpp"
#include "integration_processor.hpp"
#include "scope_syntax.hpp"
#include "theorem_store.hpp"
#include "goal_backtrack.hpp"
#include "../inference/hash_rule_evaluator.hpp"
namespace gl {
/// @brief Replays the per-burst staged algebra-`admissionMap` writes
    ///        recorded on `Memory::admissionKeysAlgebra`, once, after the
    ///        hashburst fixpoint loop.
    ///
    /// @details
    /// Companion drain to the record append in
    /// the marker branch of `HashRuleEvaluator::fireRuleRecord`. For each
    /// `AdmissionKeyAlgebraRecord` on `memoryBlock.admissionKeysAlgebra`, in
    /// firing order, it replays the burst's deferred algebra writes:
    ///   1. insert `record.value` into `overallHashMemory.admissionMap` under
    ///      `record.key` (carrying its recursion/hypothesis flag byte);
    ///   2. fire `revisitRejected2`, depositing any revival cohort on
    ///      `sameIterationInternalMail`.
    /// When the staged key demands a missing input of an operator the batch
    /// declares commutative (`commutedDemandAtomScratch`: two inputs, one
    /// output, the operation the block's anchor argument at a declared
    /// position, exactly one input open), the same writes are replayed right
    /// after for its twin with the two inputs exchanged, under the same value:
    /// `? + v = y` and `v + ? = y` demand the same fact, and a parked existence
    /// wakes only on its own text. A demand for the output (`x op y = ?`) has
    /// no twin (D-681).
    /// Called once from `performElemPhase2`, immediately before phase 3's
    /// post-burst `standardProcessing`, so the revival cohorts are present for
    /// that absorb and `admissionMap` is current before its `isAdmitted` reads
    /// it.
    ///
    /// @param memoryBlock The LB whose `admissionKeysAlgebra` buffer is
    ///        replayed and whose `overallHashMemory` admission containers
    ///        receive the writes. The buffer is left intact; the burst-start
    ///        clear in `performElem2` empties it.
    /// @return (void)
    /// @invariant Drains in append (firing) order.
    /// @invariant FROZEN interner-touch sequence per record: (1)
    ///            `templateInterner.encode(key.original)` inside
    ///            `mintTemplateKey`, (2) `nameMap.encode(key.validityName)`
    ///            inside `mintTemplateKey`, (3) `valueInterner.encode` per
    ///            staged key element in RULE order inside `stagedToArenaBlob`,
    ///            (4) `valueInterner.encode` per staged remainingArg in
    ///            presorted LEX order inside `stagedToArenaBlob` (the same
    ///            positions the retained `stagedToIdValue` oracle touches),
    ///            (5)
    ///            `templateInterner.encode` per non-`"marker"` argument of
    ///            `key.original` in `getArgs` order, (6) `revisitRejected2`'s
    ///            interior mints; then the same sequence for the record's
    ///            commutative twin when it has one. Same bytes at the same
    ///            positions → identical ids → identical deload streams.
    /// @see `HashRuleEvaluator::fireRuleRecord` — the producer.
    /// @see `AdmissionKeyAlgebraRecord` — the staged record type.
void AdmissionMemory::drainAdmissionKeysAlgebra(Memory& memoryBlock) {
        // This drain worker's slot + gen-scratch arena (the house idiom):
        // hosts each record's serialized admission blob + the RMW splice's
        // verbatim run copies, reclaimed per record by the popTo below.
        ScratchArena& drainArena = workerGenScratch();
        ScratchArena& stringArena = workerStringScratch();
        // The block's anchor arguments name its commutative operators
        // (D-681). The spans alias the never-deloaded
        // skeleton interner, which nothing below mints.
        StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
        const int32_t anchorN = parameters.commutativeAnchorPositionCount > 0
            ? gl::ScopeSyntax::anchorArgumentSpans(memoryBlock, anchorInfo.nameSpan(),
                  anchorArgs, ExecutionParameters::MAX_ARITY)
            : 0;
        // The drain's revisits probe the same parked sources for many demand
        // keys: their canonical identities are resolved once per class view
        // (`RejectedSourceMemory::canonicalExistenceIdOfParked`). The arrays
        // lie below every later allocation of the drain on this arena.
        ScopedExistenceIdCache existenceIds(memoryBlock, drainArena, true, true);
        {
            ScratchScope wakeScope(drainArena);
            DirtyState wakeDirty = DirtyState::Clean;
            PagedVector<int64_t> wakePks(&drainArena, &wakeDirty);
            ColdHashSet<PodKeyStore<int64_t>> seenPks(&drainArena, &wakeDirty);
            StagedBlobBatch admBatch(&drainArena);
            for (const AdmissionKeyAlgebraRecord& rec : memoryBlock.admissionKeysAlgebra) {
                // The staged record carries the template as SEALED VIEWS (the
                // parallel producer must not mint — I-68/I-83); this drain is
                // the single-threaded write site that interns the sealed views
                // through the span doors — no materialization. The spans alias
                // the record's page set, sealed (stable) until the post-drain
                // sweep, so they stay valid across the whole record replay.
                const StrSpan recordKey(rec.key.original);
                const StrSpan keyValidity(rec.key.validityName);
                // Files the record's value under one demand text (steps 1..4) and
                // coalesces wakes per distinct (template, scope) key for Pass 2.
                const auto fileDemand = [&](const StrSpan keyOriginal) {
                    RT_SCOPE_HERE("FIN_ALGEBRA_FILE_DEMAND");
                    const int64_t recPk = mintTemplateKey(memoryBlock.templateInterner,
                        memoryBlock.nameMap, keyOriginal, keyValidity);

                    // (1) admissionMap insert — this drain is the single-threaded
                    // intern point for the staged value (I-68/I-83). Fast path: the
                    // staged strings encode STRAIGHT into the serialized blob
                    // (stagedToArenaBlob — the stagedToIdValue interner-touch order
                    // preserved byte-for-byte). Read-only probe skips duplicates;
                    // new blobs are buffered and flushed once below via
                    // `flushSortedBlobsBatch` (zero pool tail shifts).
                    {
                        const ArenaOffset recMark = drainArena.cursor();
                        const StrSpan blob = stagedToArenaBlob(
                            rec.value, memoryBlock.valueInterner, drainArena);
                        if (!admissionRunContainsBlob(
                                memoryBlock.overallHashMemory.admissionMap, recPk,
                                blob.ptr, blob.len, memoryBlock.valueInterner, drainArena)) {
                            admBatch.append(recPk, blob.ptr, blob.len);
                        }
                        if (rec.value.flag)
                            memoryBlock.lbMemory.hasRecursionAdmissionStatus = true;
                        drainArena.popTo(recMark);
                    }

                    recordUniqueKey(wakePks, seenPks, recPk);
                };
                fileDemand(recordKey);
                ScratchScope twinScope(stringArena);
                ScratchString twin;
                if (commutedDemandAtomScratch(recordKey, definitions.staticImage().coreConfig(extractExpressionSpan(recordKey)),
                        anchorArgs, anchorN, parameters.commutativeAnchorPositions,
                        parameters.commutativeAnchorPositionCount, stringArena, twin)) {
                    fileDemand(StrSpan(twin));
                }
            }
            if (!admBatch.empty()) {
                RT_SCOPE_HERE("FIN_ALGEBRA_FILE_DEMAND");
                flushSortedBlobsBatch<AdmissionValueBlobView>(
                    memoryBlock.overallHashMemory.admissionMap, nullptr, admBatch,
                    memoryBlock.valueInterner, drainArena,
                    [](const AdmissionValueBlobView& a, const AdmissionValueBlobView& b, const ValueInterner& vi) {
                        return admissionBlobLess(a, b, vi);
                    },
                    [](int64_t, StrSpan) {});
                admBatch.clear();
            }

            // Pass 2: run parked-source and ordis revivals once per distinct
            // (template, scope) key in first-seen drain order (D-929).
            wakeCoalescedTemplateKeys(memoryBlock, wakePks, stringArena,
                    [&](StrSpan keyCopy, StrSpan scopeCopy) {
                // (5) Revival — deposits the rejection cohort on sameIterationInternalMail.
                RT_SCOPE_HERE("FIN_ALGEBRA_REVISIT_REJECTED");
                rejectedSourceReplay.revisitRejected2(keyCopy, memoryBlock, scopeCopy);
            });
        }
        // (7) Waiting demands of demand-built rules whose rule or input
        // typing arrived after they were filed
        // (D-596).
        {
            RT_SCOPE_HERE("FIN_ALGEBRA_WAITING_INSTANCES");
            rejectedSourceReplay.buildWaitingInstances(memoryBlock);
        }
        // (8) Marked premise groups: file the groups of the integration keys
        // at uniquely definable positions against the rules visible now, then
        // serve the groups whose other premises are known
        // (D-740).
        {
            RT_SCOPE_HERE("FIN_ALGEBRA_FILE_MARKED_GROUPS");
            fileMarkedPremiseGroups(memoryBlock);
        }
        {
            RT_SCOPE_HERE("FIN_ALGEBRA_RECHECK_MARKED_GROUPS");
            rejectedSourceReplay.recheckMarkedPremiseGroups(memoryBlock);
        }
    }

/// @brief File the marked premise groups of the block's integration keys
///        whose marker stands at a uniquely definable position
///        (D-740).
///
/// @details
/// For every key of `admissionMapIntegration` that is a trigger
/// (`MarkedPremiseGroups::markerAtUniquelyDefinable`), every rule chain
/// whose head has the key's predicate and is visible at the key's scope
/// (`IntegrationProcessor::forEachVisibleHeadChain`: the block's chains and
/// its received theorem-store chains) is bound to the key
/// (`MarkedPremiseGroups::bindRule`, the block's anchor arguments for the
/// rule's anchor premise). A qualifying rule's group is filed once in
/// `LbMemory::markedPremiseGroups` under its text and the key's scope. Run
/// once per burst at the end of the algebra admission drain, so a rule that
/// arrives later is bound to the keys already there. Under
/// `ban_disintegration` nothing is filed: the witness a group admits needs a
/// disintegration such a batch bans.
///
/// @param mb The owning LB (single-threaded seam).
/// @return Nothing.
/// @invariant Mints only `lbStateInterner` texts and the group set; 0% heap.
/// @see RejectedSourceReplay::recheckMarkedPremiseGroups, markedGroupAdmits.
void AdmissionMemory::fileMarkedPremiseGroups(Memory& mb) {
    if (parameters.ban_disintegration) return;
    const auto& keys = mb.overallHashMemory.admissionMapIntegration;
    const int32_t keyN = keys.count();
    if (keyN == 0) return;
    ScratchArena& strings = workerStringScratch();
    ScratchArena& gen = workerGenScratch();
    ScratchScope frame(strings);
    StrSpan anchors[ExecutionParameters::MAX_ARITY];
    const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(), anchors,
        ExecutionParameters::MAX_ARITY);
    bool indexBuilt = false;
    for (int32_t id = 1; id <= keyN; ++id) {
        StrSpan keyView;
        StrSpan scopeView;
        decodeTemplateKeyView(keys.keyAt(id), mb.templateInterner, mb.nameMap, keyView, scopeView);
        if (!MarkedPremiseGroups::markerAtUniquelyDefinable(definitions, keyView)) continue;
        ScratchScope keyFrame(strings);
        // Copies before the group texts mint (I-3).
        const ScratchString key = copySpanScratch(strings, keyView);
        const NameId scope = mb.nameMap.lookup(scopeView);
        assert(scope != 0 && "fileMarkedPremiseGroups: a key's scope is minted");
        if (!indexBuilt) {
            integrationProcessor.ensureOriginalsHeadIndexBuilt(mb);
            indexBuilt = true;
        }
        integrationProcessor.forEachVisibleHeadChain(mb, extractExpressionSpan(StrSpan(key)), scope, strings, gen,
            [&](const StrSpan* elements, int32_t count) {
                if (count < 2) return;
                MarkedGroupView group;
                if (!MarkedPremiseGroups::bindRule(elements, count, StrSpan(key), anchors, anchorN, strings, group))
                    return;
                const ScratchString text = MarkedPremiseGroups::groupText(strings, group.trigger, group.marked,
                    group.markedN, group.other, group.otherN);
                const int64_t entry = packInt32Pair(mb.lbStateInterner.encode(StrSpan(text)),
                    static_cast<int32_t>(scope));
                if (mb.lbMemory.markedPremiseGroups.contains(entry)) return;
                mb.lbMemory.markedPremiseGroups.mint(entry);
            });
    }
}

/// @brief Wake every parked value witness of a weak step block or of an
///        induction's zero block that route 7 admits now
///        (D-887, D-889).
///
/// @details
/// Walks the block's integration parks (`HashMemory::rejectedMapIntegration`) in key order.
/// A live park `(in2[i,marker,F])` is collected when its index i is k, the
/// second argument of the recursion hypothesis `(in2[rec,k,s])`, or the second
/// argument of a literal row `(in2[k,i,s])` known at the park's scope or above
/// (`StatementKnowledge::ancestorKnown`); in a zero block k is the first
/// argument of its hypothesis `(=[k,zero])`, s the recorded successor
/// (`Memory::inductionSuccessorId`), and the zero's own name counts like k,
/// as an index and in the literal row; and `stepFunctionValueAdmits` admits
/// it at that scope. A park whose F is the induction's successor function
/// (`isInductionSuccessorFunction`) is passed over first: route 7 never
/// takes that function. Every collected park is then revisited at its scope
/// (`RejectedSourceReplay::revisitRejectedIntegration2`) in collection order; collecting
/// first keeps the walk off the map the revisits change. Called at the end of
/// every phase-2 finalize of an active block, after the admission drains.
///
/// @param mb Owning block (single-threaded seam).
/// @return Nothing.
/// @invariant Only parks that route 7 admits are revisited; 0% heap.
/// @see stepFunctionValueAdmits, isInductionSuccessorFunction.
void AdmissionMemory::wakeStepFunctionValues(Memory& mb) {
    const bool zeroBlock = mb.inductionSuccessorId != 0;
    if ((!mb.weakStepBlock && !zeroBlock) || !mb.isActive || definitions.staticImage().singleValuedSlots().empty()) return;
    const auto& parks = mb.overallHashMemory.rejectedMapIntegration;
    const int32_t parkN = parks.count();
    if (parkN == 0) return;
    RT_SCOPE_HERE("STEP_VALUE_WAKE");
    ScratchArena& strings = workerStringScratch();
    ScratchArena& gen = workerGenScratch();
    ScratchScope frame(strings);
    ScratchScope genFrame(gen);
    StrSpan k;
    StrSpan zero;
    StrSpan s;
    decodeStepHypothesis(mb, zeroBlock, strings, k, zero, s);
    const StrSpan marker("marker", 6);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<int64_t> wake(&gen, &dirty);
    for (int32_t id = 1; id <= parkN; ++id) {
        if (parks.runLen(id) == 0) continue;
        StrSpan keyView;
        StrSpan scopeView;
        decodeTemplateKeyView(parks.keyAt(id), mb.templateInterner, mb.nameMap, keyView, scopeView);
        if (!startsWithSpan(keyView, "(in2[", 5)) continue;
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argN = getArgsSpans(keyView, args, ExecutionParameters::MAX_ARITY);
        if (argN != 3 || !equalSpans(args[1], marker)) continue;
        if (isInductionSuccessorFunction(mb, args[2])) continue;
        ScratchScope keyFrame(strings);
        const ScratchString key = copySpanScratch(strings, keyView);
        const ScratchString scope = copySpanScratch(strings, scopeView);
        const ScratchString index = copySpanScratch(strings, args[0]);
        const NameId scopeId = mb.nameMap.lookup(StrSpan(scope));
        assert(scopeId != 0 && "wakeStepFunctionValues: a park's scope is minted");
        bool atStepIndex = equalSpans(StrSpan(index), k) || (zeroBlock && equalSpans(StrSpan(index), zero));
        const auto successorOf = [&](StrSpan from) {
            const ScratchString atom = in2AtomScratch(strings, from, StrSpan(index), s);
            const NameId fact = mb.nameMap.lookup(StrSpan(atom));
            return fact != 0 && gl::StatementKnowledge::ancestorKnown(mb, fact, scopeId, true);
        };
        if (!atStepIndex) atStepIndex = successorOf(k);
        if (!atStepIndex && zeroBlock) atStepIndex = successorOf(zero);
        if (!atStepIndex) continue;
        if (!stepFunctionValueAdmits(mb, StrSpan(key), marker, StrSpan(scope))) continue;
        wake.push_back(parks.keyAt(id));
    }
    wakeCoalescedTemplateKeys(mb, wake, strings, [&](StrSpan key, StrSpan scope) {
        rejectedSourceReplay.revisitRejectedIntegration2(key, mb, scope);
    });
}

/// @brief Replays the per-burst staged integration-template registrations
    ///        recorded on `Memory::deferredIntegrationPreps`, once, after the
    ///        hashburst fixpoint loop.
    ///
    /// @details
    /// Integration-side companion of `drainAdmissionKeysAlgebra`. For each
    /// `DeferredIntegrationPrep` on `memoryBlock.deferredIntegrationPreps`, in
    /// firing order, it replays the `prepareIntegration` call that
    /// marker branch of `HashRuleEvaluator::fireRuleRecord` deferred — registering the
    /// integration admission template (`admissionMapIntegration`, via `prepareIntegrationCore2`).
    /// A record whose missing premise needs no construction is not replayed:
    /// its uniquely definable open argument is already named by a statement
    /// known at the firing scope or an ancestor
    /// (`IntegrationProcessor::knownVersionSettlesMarkedPremise`, D-568), or
    /// the premise has the shape of
    /// `IntegrationProcessor::markedUniqueCompoundOutput` and is an instance
    /// of a held part inside the definition of a computed compound
    /// (`IntegrationProcessor::markedPremiseInsideComputedCompound`,
    /// D-1045). Both skip the record
    /// in the same way: no goal-shot search or record, no preparation. The
    /// known answer is kept per question while its stamp stands; the second
    /// answer is asked at the record's turn and kept for the drain only when
    /// it is positive, since a preparation earlier in the same drain may store
    /// the instruction that holds the part. A premise queued by a marker firing of an integration rule's
    /// copy is prepared under the goal that rule serves
    /// (`IntegrationProcessor::integrationRuleGoalOf`), unless a guarded
    /// positive-product contradiction scope
    /// (`ScopeSyntax::hasPositiveContradictionBelow`) or a numbered implication
    /// reductio scope (`ScopeSyntax::hasNumberedImplicationContradictionBelow`,
    /// D-1161) sits between the rule's owner
    /// scope and the firing scope, in which case the outer goal's preparation
    /// is skipped; any other premise prepares as a root (D-777).
    /// The sealed views feed the `prepareIntegration` span core directly —
    /// no set rebuild and no string materialization at this boundary; the
    /// core's two compiled-definition edge strings are built inside it, past
    /// its early-return gates. Called once from `performElemPhase2`,
    /// immediately before phase 3's post-burst `standardProcessing`, so the
    /// templates are registered before that absorb's
    /// `updateAdmissionMapIntegration` cascade consumes them.
    ///
    /// @param memoryBlock The LB whose `deferredIntegrationPreps` buffer is
    ///        replayed; its `overallHashMemory` integration-admission containers
    ///        receive the writes. The buffer is left intact; the burst-start
    ///        clear in `performElem2` empties it.
    /// @return (void)
    /// @invariant Drains in append (firing) order.
    /// @see `HashRuleEvaluator::fireRuleRecord` — the producer.
    /// @see `DeferredIntegrationPrep` — the staged record type.
void AdmissionMemory::drainDeferredIntegrationPreps(Memory& memoryBlock) {
        // The known check's answers of this drain, by question (expression,
        // scope, unchangeable arguments). The check reads the keys of the
        // known statements and the canonical representatives at the scope and
        // writes no proof state, so an answer stands while its stamp does:
        // the count and key-set epoch of `intKnownStatements` and the
        // class-view version (D-811).
        struct KnownAnswer {
            int32_t knownCount;
            uint32_t knownEpoch;
            int32_t classVersion;
            uint8_t settled;
        };
        ScratchArena& answerArena = workerGenScratch();
        ScratchArena& questionArena = workerStringScratch();
        ScratchScope answerFrame(answerArena);
        DirtyState answerDirty = DirtyState::Clean;
        ColdHashSet<BytesKeyStore> questions(&answerArena, &answerDirty);
        PagedVector<KnownAnswer> answers(&answerArena, &answerDirty);
        ColdHashSet<BytesKeyStore> preparedKeys(&answerArena, &answerDirty);
        // The questions whose premise is a held part inside the definition of
        // a computed compound, in this drain (positive answers only).
        ColdHashSet<BytesKeyStore> insideComputedQuestions(&answerArena, &answerDirty);
        for (const DeferredIntegrationPrep& rec : memoryBlock.deferredIntegrationPreps) {
            // Sealed views pass straight through the prepareIntegration span
            // core — no set rebuild, no materialization at this boundary
            // (the core's two compiled-definition edge strings live inside
            // it, past the gates). The ascending-strict assert pins the
            // producer contract the pass-through relies on: the record's
            // args are the former set as a sorted-unique sealed span
            // (FiringRecord.markerArgsSorted, forwarded verbatim by
            // applyFiringRecords). A firing assert is a gift (Rule 19).
            const int32_t n = rec.unchangeableArgsSorted.size();
            assert(n <= ExecutionParameters::MAX_ARITY);
            StrSpan args[ExecutionParameters::MAX_ARITY];
            for (int32_t i = 0; i < n; ++i) {
                args[i] = StrSpan(rec.unchangeableArgsSorted[i]);
                assert((i == 0 || compareSpans(args[i - 1], args[i]) < 0)
                    && "deferred integration args not sorted-unique — producer contract broken");
            }
            // Check whether an outer goal's integration rule fired strictly inside a
            // guarded positive-product contradiction sub-block (D-992) or a
            // numbered implication reductio sub-block
            // (D-1161) before paying the
            // canonical known-check scan.
            NameId goalOwnerScope = 0;
            const int32_t goalId = IntegrationProcessor::integrationRuleGoalOf(memoryBlock,
                rec.ruleCopyId, StrSpan(rec.validityName), &goalOwnerScope);
            if (goalId != 0) {
                const NameId firingScopeId = memoryBlock.nameMap.lookup(StrSpan(rec.validityName));
                assert(firingScopeId != 0
                    && "drainDeferredIntegrationPreps: firing scope must be registered");
                assert(goalOwnerScope != 0
                    && "drainDeferredIntegrationPreps: owned integration rule must report owner scope");
                if (ScopeSyntax::hasPositiveContradictionBelow(
                        memoryBlock.nameMap, firingScopeId, goalOwnerScope,
                        memoryBlock.stepHeadContradictionScope)
                    || ScopeSyntax::hasNumberedImplicationContradictionBelow(
                        memoryBlock.nameMap, firingScopeId, goalOwnerScope)) {
                    continue;
                }
            }
            // A missing premise whose open argument is uniquely definable is
            // not integrated when a statement known at the firing scope or an
            // ancestor already names that object: the integration could only
            // rebuild it (D-568).
            {
                RT_SCOPE_HERE("FIN_INTEGRATION_KNOWN_CHECK");
                ScratchScope questionFrame(questionArena);
                const StrSpan expression(rec.expression), validity(rec.validityName);
                int32_t length = expression.len + 1 + validity.len;
                for (int32_t i = 0; i < n; ++i) length += 1 + args[i].len;
                char* const bytes = questionArena.allocBytes(length);
                int32_t at = 0;
                const auto put = [&](StrSpan part) {
                    std::memcpy(bytes + at, part.ptr, static_cast<std::size_t>(part.len));
                    at += part.len;
                };
                put(expression);
                bytes[at++] = '\x01';
                put(validity);
                for (int32_t i = 0; i < n; ++i) {
                    bytes[at++] = '\x01';
                    put(args[i]);
                }
                assert(at == length);
                const StrSpan question(bytes, length);
                const auto stands = [&](const KnownAnswer& answer) {
                    return answer.knownCount == memoryBlock.intKnownStatements.count()
                        && answer.knownEpoch == memoryBlock.intKnownStatements.inner().insertEpoch()
                        && answer.classVersion == memoryBlock.lbMemory.canonicalUses.version;
                };
                int32_t id = questions.lookup(question);
                bool settled;
                if (id != 0 && stands(answers[id - 1])) {
                    settled = answers[id - 1].settled != 0;
                } else {
                    settled = integrationProcessor.knownVersionSettlesMarkedPremise(expression, args, n,
                        memoryBlock, validity);
                    // The stamp is read after the check: the check initializes
                    // the scope's classes before it scans.
                    const KnownAnswer answer{ memoryBlock.intKnownStatements.count(),
                        memoryBlock.intKnownStatements.inner().insertEpoch(),
                        memoryBlock.lbMemory.canonicalUses.version, static_cast<uint8_t>(settled ? 1 : 0) };
                    if (id == 0) {
                        id = questions.mint(question);
                        assert(id == answers.size() + 1);
                        answers.push_back(answer);
                    } else {
                        answers.setAt(id - 1, answer);
                    }
                }
                // A held part inside the definition of a computed compound
                // needs no construction either
                // (D-1045): the same
                // skip. A positive answer stands for the rest of the drain;
                // a negative one is asked again, since a preparation earlier
                // in the drain may store the instruction that holds the part.
                bool insideComputed = false;
                if (!settled) {
                    insideComputed = insideComputedQuestions.contains(question);
                    if (!insideComputed) {
                        StrSpan fixed[ExecutionParameters::MAX_ARITY];
                        int32_t fixedN = 0;
                        insideComputed = integrationProcessor.markedUniqueCompoundOutput(expression, fixed, fixedN)
                            && integrationProcessor.markedPremiseInsideComputedCompound(memoryBlock, expression,
                                validity);
                        if (insideComputed) insideComputedQuestions.mint(question);
                    }
                }
                if (settled || insideComputed) continue;
            }
            // A marker replay drives no goal of its own (no goal-carrying
            // payload: its mints nest under scopes the admission machinery
            // already owns, or stay bare on main); a premise queued by an
            // integration rule's copy serves that rule's original goal
            // (D-777).
            RT_SCOPE_HERE("FIN_INTEGRATION_PREPARE");
            // A premise queued for a retired hypothesis's own goal is not
            // prepared: that goal takes no fill.
            if (goalId != 0 && memoryBlock.hypothesisRetired) {
                ScratchScope deadFrame(questionArena);
                const StrSpan goalView = memoryBlock.valueInterner.decodeView(goalId);
                const ScratchString goal = copySpanScratch(questionArena, goalView);
                const NameId scope = memoryBlock.nameMap.lookup(StrSpan(rec.validityName));
                assert(scope != 0 && "drainDeferredIntegrationPreps: a firing scope is registered");
                if (canonicalTemplates.retiredHypothesisGoal(memoryBlock, StrSpan(goal), scope)) continue;
            }
            {
                ScratchScope prepKeyScope(questionArena);
                const StrSpan expression(rec.expression), validity(rec.validityName);
                const ScratchString prepBuf = concatScratch(questionArena, {
                    StrSpan(reinterpret_cast<const char*>(&goalId), 4),
                    StrSpan(reinterpret_cast<const char*>(&validity.len), 4),
                    validity, expression
                });
                const StrSpan prepKey(prepBuf);
                if (preparedKeys.contains(prepKey)) continue;
                preparedKeys.mint(prepKey);
            }
            // A goal shot (D-892): the
            // marker firing of a goal's integration rule on a compound
            // operator with its output marked also asks the rules that
            // conclude that operator, and is recorded, so the search runs
            // again when new rules become visible (`rerunGoalShots`); the
            // preparation below runs as for every marker firing. A
            // goal-demand variant's own firing carries no goal, so it starts
            // no further search.
            if (goalId != 0 && admissionPolicy.marksCompoundOutput(StrSpan(rec.expression))) {
                RT_SCOPE_HERE("FIN_GOAL_SHOT");
                integrationProcessor.serveGoalNearMiss(memoryBlock, StrSpan(rec.expression),
                    StrSpan(rec.validityName));
                recordGoalShot(memoryBlock, StrSpan(rec.expression), StrSpan(rec.validityName));
            }
            ScratchScope goalScope(questionArena);
            ScratchString goalCopy;
            if (goalId != 0) {
                // Owned copy: the preparation mints the value interner (I-3).
                const StrSpan goalView = memoryBlock.valueInterner.decodeView(goalId);
                goalCopy = copySpanScratch(questionArena, goalView);
            }
            integrationProcessor.prepareIntegration(StrSpan(rec.expression), args, n,
                               memoryBlock, StrSpan(rec.validityName), StrSpan(),
                               false, false, nullptr, 0,
                               goalId != 0 ? StrSpan(goalCopy) : StrSpan());
        }
        // When the block's rules or goals changed, its goals ask the rules
        // that conclude them and the recorded goal shots search again (D-892,
        // D-1051).
        rerunGoalShots(memoryBlock);
    }

/// @brief Record a goal shot, so its rule search reruns when the block's
///        rules or goals change (D-892, D-1051).
///
/// @details
/// A goal shot is either a fired shot of a goal's flat integration rule
/// (the drain) or a shot the rule read forms from a rule that concludes a
/// goal (`askRulesOfGoals`). Its rule search sees only the rules visible at
/// that moment. A rule that concludes the shot's operator may arrive later:
/// a theorem the same batch proves reaches the block through its theorem
/// store in a later burst (row 1.6's rung 1.4b, proved at HWD1 burst 27,
/// while the shots fire at burst 6). The record keeps the shot's marked
/// expression (`valueInterner` id) and its scope (NameMap id) in
/// `LbMemory::goalShots`, packed with `packInt32Pair`; `rerunGoalShots`
/// serves it again, and a scope wipe removes it with its scope
/// (`Memory::wipeSubtrees`).
///
/// @param memoryBlock The block (single-threaded seam).
/// @param expression  The shot: a compound operator with `marker` at its
///                    output (asserted).
/// @param validity    The shot's scope: the firing scope of a fired shot,
///                    the goal's scope of a rule-read shot (registered,
///                    asserted).
/// @return Nothing.
/// @invariant Mints the expression into `valueInterner` when absent and its
///            record into `goalShots`; idempotent.
/// @see rerunGoalShots, drainDeferredIntegrationPreps,
///      IntegrationProcessor::serveGoalNearMiss.
void AdmissionMemory::recordGoalShot(Memory& memoryBlock, StrSpan expression, StrSpan validity) {
        const NameId scope = memoryBlock.nameMap.lookup(validity);
        assert(scope != 0 && "recordGoalShot: a shot fires at a registered scope");
        assert(admissionPolicy.marksCompoundOutput(expression)
            && "recordGoalShot: a shot marks a compound operator's output");
        memoryBlock.lbMemory.goalShots.mint(packInt32Pair(memoryBlock.valueInterner.encode(expression),
            static_cast<int32_t>(scope)));
    }

/// @brief Serve recorded goal shots in the inclusive id range `[beginId, endId]`.
/// @details Copies each shot expression and scope name onto @p strings inside a per-shot
/// `ScratchScope` before calling `integrationProcessor.serveGoalNearMiss` (`I-3`).
/// @param memoryBlock Owning logic block containing `lbMemory.goalShots`.
/// @param beginId     First 1-based shot record id to serve.
/// @param endId       Last 1-based shot record id to serve (no-op when `beginId > endId`).
/// @param strings     String-tier scratch arena for owned copies.
/// @return Nothing.
/// @invariant Zero heap allocation; rewinds @p strings after every shot.
/// @see rerunGoalShots, askRulesOfGoals.
void AdmissionMemory::serveGoalShotsRange(Memory& memoryBlock, int32_t beginId, int32_t endId,
        ScratchArena& strings) {
        for (int32_t id = beginId; id <= endId; ++id) {
            const int64_t key = memoryBlock.lbMemory.goalShots.keyAt(id);
            const int32_t expressionId = static_cast<int32_t>(static_cast<uint64_t>(key) >> 32);
            const NameId scope = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(key)));
            ScratchScope frame(strings);
            const ScratchString expression = copySpanScratch(strings,
                memoryBlock.valueInterner.decodeView(expressionId));
            const ScratchString validity = copyNameIdScratch(memoryBlock.nameMap, scope, strings);
            integrationProcessor.serveGoalNearMiss(memoryBlock, StrSpan(expression), StrSpan(validity));
        }
    }

/// @brief Decide whether @p token is an anchor argument literally or via canonical class at @p scopeId.
/// @details When @p precomputedAnchors is null, computes `ScopeSyntax::anchorArgumentSpans` and
/// checks literal membership first; when non-null, asserts `precomputedAnchorN >= 0` and skips the
/// literal check (caller already checked it) without stack-allocating `localAnchors`. On canonical
/// fallback, initializes the canonical view at @p scopeId and checks `canonicalArgumentAtScope`
/// against the anchor list.
/// @param mb                 Owning logic block.
/// @param token              Argument token span (caller-stable across `initializeCanonicalScope`).
/// @param scopeId            Registered validity scope identifier.
/// @param precomputedAnchors Optional caller-fetched anchor argument array (skips literal rescan).
/// @param precomputedAnchorN Count of entries in @p precomputedAnchors when non-null.
/// @return `true` iff @p token matches an anchor argument literally or canonically at @p scopeId.
/// @invariant Asserts `scopeId != 0`; initializes canonical view only on literal miss.
/// @see goalStatesFunctionValue, fileGoalRuleValueDemand.
bool AdmissionMemory::isAnchorArgumentAtScope(Memory& mb, StrSpan token, NameId scopeId,
        const StrSpan* precomputedAnchors, int32_t precomputedAnchorN) {
        assert(scopeId != 0 && "isAnchorArgumentAtScope: scope must be registered");
        if (precomputedAnchors != nullptr) {
            assert(precomputedAnchorN >= 0
                && "isAnchorArgumentAtScope: precomputed anchor count must be non-negative");
            canonicalTemplates.initializeCanonicalScope(mb, scopeId);
            return spanListContains(precomputedAnchors, precomputedAnchorN,
                canonicalTemplates.canonicalArgumentAtScope(mb, token, scopeId));
        }
        StrSpan localAnchors[ExecutionParameters::MAX_ARITY];
        const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(),
            localAnchors, ExecutionParameters::MAX_ARITY);
        if (spanListContains(localAnchors, anchorN, token)) return true;
        canonicalTemplates.initializeCanonicalScope(mb, scopeId);
        return spanListContains(localAnchors, anchorN,
            canonicalTemplates.canonicalArgumentAtScope(mb, token, scopeId));
    }

/// @brief Rerun the rule search of every fired goal shot of the block when
///        its rules or its goals have changed since the last rerun (D-892,
///        D-1051).
///
/// @details
/// The rules a search can see are the block's own chains
/// (`overallHashMemory.originals`) and the theorem-store chains up to the
/// block's cursor (`Memory::theoremStoreCursor`); the goals that ask the
/// rules are the block's `intToBeProved`. The stamp packs three numbers into
/// one `int64_t`, each in an asserted bit range: the originals' count (bits
/// 38 to 62), the cursor (bits 19 to 37) and the key-set generation of the
/// goal registry (`intToBeProved`'s `insertEpoch`, bits 0 to 18), which moves
/// whenever a goal is added; the top bit stays clear, so no stamp equals the
/// initial -1. When the stamp differs from `Memory::goalShotRulesStamp`, it is
/// kept, the goals ask the rules that conclude them and a goal that states
/// the value of a function at an index asks for that value
/// (`askRulesOfGoals`, which serves the records it adds), and every record of
/// `LbMemory::goalShots`
/// that existed before is served again, in record order, through
/// `IntegrationProcessor::serveGoalNearMiss`, which installs a marked-head
/// implication once per identity and scope (`LbMemory::goalDemandInstalls`),
/// so a rerun adds only what the new rules give. A block that phase 1
/// discharged (`isActive` false at this seam; phase 2 never flips the flag,
/// I-66) asks no rules: a discharged block does no further work (D-816). The texts are copied before the serve, which mints into the
/// interners they alias (I-3). Called at the end of every
/// `drainDeferredIntegrationPreps`.
///
/// @param memoryBlock The block (single-threaded seam).
/// @return Nothing.
/// @invariant Writes only `goalShotRulesStamp`, the shot records the goals
///            add, what the serves install, and the function value demands
///            the goals file (D-1052) and the demands of their rules' atomic
///            value questions
///            (D-1114), with what
///            their writer prepares and wakes.
/// @see recordGoalShot, askRulesOfGoals, writeGoalFunctionValueDemand,
///      fileGoalRuleValueDemand, IntegrationProcessor::forEachGoalDemandVariant.
void AdmissionMemory::rerunGoalShots(Memory& memoryBlock) {
        const int32_t chains = memoryBlock.overallHashMemory.originals.count();
        const int32_t cursor = memoryBlock.theoremStoreCursor;
        const uint32_t goalGeneration = memoryBlock.intToBeProved.inner().insertEpoch();
        assert(chains >= 0 && chains < (int32_t(1) << 25)
            && "rerunGoalShots: the originals' count fits its 25 stamp bits");
        assert(cursor >= 0 && cursor < (int32_t(1) << 19)
            && "rerunGoalShots: the theorem-store cursor fits its 19 stamp bits");
        assert(goalGeneration < (uint32_t(1) << 19)
            && "rerunGoalShots: the goal registry's generation fits its 19 stamp bits");
        const int64_t stamp = (static_cast<int64_t>(chains) << 38)
            | (static_cast<int64_t>(cursor) << 19) | static_cast<int64_t>(goalGeneration);
        if (stamp == memoryBlock.goalShotRulesStamp) return;
        memoryBlock.goalShotRulesStamp = stamp;
        const int32_t recorded = memoryBlock.lbMemory.goalShots.count();
        if (memoryBlock.isActive) askRulesOfGoals(memoryBlock);
        if (recorded == 0) return;
        RT_SCOPE_HERE("FIN_GOAL_SHOT_RERUN");
        ScratchArena& arena = workerStringScratch();
        serveGoalShotsRange(memoryBlock, 1, recorded, arena);
    }

/// @brief Let every goal of the block ask the rules that conclude it
///        (D-1051), and a goal that states the value
///        of a function at an index ask for that value
///        (D-1052).
///
/// @details
/// Every goal of `intToBeProved` (in decoded text order, `sortToBeProvedKeys`)
/// that is positive, not the anchor and flat (`(name[arguments])`, no nested
/// expression) reads the visible rules whose head has its predicate at its
/// scope (`IntegrationProcessor::forEachGoalRuleShot`); each shot a rule gives
/// (a compound operator premise whose only open argument is its uniquely
/// definable output, every other premise of the rule naming nothing open but
/// that output: the value does not depend on them, and a premise on the
/// value is a condition on the value found) is recorded at the
/// goal's scope (`recordGoalShot`). Before its walk each goal is asked once
/// whether it states the value of a function at an index
/// (`goalStatesFunctionValue`: a goal `(in2[i,b,F])` whose F is a function at
/// the goal's scope and no anchor argument). Such a goal files the demand
/// `(in2[i,marker,F])` for that value at its scope after the walk
/// (`writeGoalFunctionValueDemand`, through the writer `updateAdmissionMap`,
/// whose deduplication makes it once per value), and only for such a goal a
/// rule that gives no shot may ask for its one open atomic function value
/// (D-1114): the rule read hands the
/// question (`in2` or `in3` with `marker` at the output, in the names of the
/// reading that bound: the class representatives when the canonical reading
/// bound),
/// the distinct questions of the goal are collected during the walk and then
/// filed at the goal's scope (`fileGoalRuleValueDemand`, after the goal's own
/// function value demand). Every other goal reads its rules for shots only:
/// the value path is not walked. The records the call adds are
/// then served (`IntegrationProcessor::serveGoalNearMiss`), in record order:
/// the marked rule search asks the rules that conclude the shot's operator
/// for the premise carrying its value. A shot that was recorded before is
/// served by the caller's rerun instead, so every record is served once per
/// stamp change. A shot prepares no integration of its marked premise: the
/// shot's value is to be found, not constructed (a NOT gate's output cannot
/// be built before its input is known to be a bit). Under `ban_disintegration` nothing is asked,
/// since a serve installs nothing there. The goal and scope texts and the
/// served records are copied before the calls that mint into the interners
/// they come from (I-3).
///
/// @param memoryBlock The block (single-threaded seam).
/// @return Nothing.
/// @invariant Writes only the shot records it adds, what their serves
///            install, and the function value demands the goals and their
///            rules file with what their writer `updateAdmissionMap` does for
///            them (the prepared marker and its integration key, the demand
///            value, the wake of a new value); initializes the canonical view
///            of a goal's scope seen for the first time (the rule read's
///            canonical reading); 0% heap (the questions ride the gen-tier
///            page tier, released on return).
/// @see rerunGoalShots — the caller;
///      IntegrationProcessor::forEachGoalRuleShot — the rule read;
///      goalStatesFunctionValue — the goal class asked once per goal;
///      writeGoalFunctionValueDemand — the function value demand;
///      fileGoalRuleValueDemand — the demand of a rule's value question.
void AdmissionMemory::askRulesOfGoals(Memory& memoryBlock) {
        if (parameters.ban_disintegration || memoryBlock.intToBeProved.count() == 0) return;
        RT_SCOPE_HERE("FIN_GOAL_RULE_SHOTS");
        integrationProcessor.ensureOriginalsHeadIndexBuilt(memoryBlock);
        const int32_t recordedBefore = memoryBlock.lbMemory.goalShots.count();
        ScratchArena& keyArena = workerGenScratch();
        ScratchScope keyFrame(keyArena);
        int32_t goalN = 0;
        const int64_t* goalKeys = sortToBeProvedKeys(memoryBlock.intToBeProved, memoryBlock.nameMap,
            keyArena, goalN);
        ScratchArena& strArena = workerStringScratch();
        // The atomic function value questions of one goal's rules, collected
        // on the page tier (which the walk's byte-tier frames do not touch)
        // and filed after the walk: the writer can wake parked sources, and
        // collecting first keeps the walk off what they change. Distinct, in
        // the walk's order.
        DirtyState questionDirty = DirtyState::Clean;
        ColdHashSet<BytesKeyStore> valueQuestions(&keyArena, &questionDirty);
        for (int32_t i = 0; i < goalN; ++i) {
            const NameId goalId = Codec<StatementKey>::decode(goalKeys[i]).orig;
            const NameId scope = Codec<StatementKey>::decode(goalKeys[i]).validity;
            ScratchScope goalFrame(strArena);
            const StrSpan goalView = memoryBlock.nameMap.decodeView(goalId);
            // A rule concludes a positive flat predicate application.
            if (goalView.len < 2 || goalView.ptr[0] != '(' || AdmissionPolicy::isAnchorSpan(goalView)
                || std::memchr(goalView.ptr + 1, '(', static_cast<std::size_t>(goalView.len - 1)) != nullptr)
                continue;
            const ScratchString goal = copySpanScratch(strArena, goalView);
            const ScratchString validity = copyNameIdScratch(memoryBlock.nameMap, scope, strArena);
            // Asked once, before the walk: only a goal that states the value
            // of a function at an index asks its rules for an atomic value.
            const bool statesValue = goalStatesFunctionValue(memoryBlock, StrSpan(goal), scope);
            if (statesValue) valueQuestions.resetToFresh();
            integrationProcessor.forEachGoalRuleShot(memoryBlock, StrSpan(goal), scope, strArena, keyArena,
                statesValue,
                [&](StrSpan shot) { recordGoalShot(memoryBlock, shot, StrSpan(validity)); },
                [&](StrSpan question) { valueQuestions.mint(question); });
            if (!statesValue) continue;
            writeGoalFunctionValueDemand(memoryBlock, StrSpan(goal), scope);
            for (int32_t q = 1; q <= valueQuestions.count(); ++q)
                fileGoalRuleValueDemand(memoryBlock, valueQuestions.keyAt(q), scope);
        }
        serveGoalShotsRange(memoryBlock, recordedBefore + 1, memoryBlock.lbMemory.goalShots.count(), strArena);
    }

/// @brief Whether a goal states the value of a function at an index: a goal
///        `(in2[i,b,F])` whose F is a function at the goal's scope and no
///        argument of the block's anchor (D-1052,
///        D-1114).
///
/// @details
/// The goal class of the function value demand of a goal and of the atomic
/// value questions of the rules that conclude it, the one test both read. A
/// function has one value at an index, so that value can be named first and
/// compared with b afterwards, and a rule that concludes a value of the
/// function (a rule of the block or of the theorem store) may compute it at
/// the index. The answer is true when all of this holds, the cheap tests
/// first:
/// 1. the goal is an `in2` statement (any other predicate answers false, a
///    defined result; an `in2` statement has three arguments in every
///    configuration, asserted);
/// 2. F is no argument of the block's anchor (`ScopeSyntax::anchorArgumentSpans`),
///    neither as written nor as its class representative at the goal's
///    scope (`CanonicalTemplateMatcher::canonicalArgumentAtScope`): the
///    anchor's functions (the successor, the identity) are computed by the
///    forward search and keep their own demand routes;
/// 3. F is a function at the goal's scope (`functionKnownAtOrAbove`: a row
///    known at the scope or above holds F at a slot the uniqueness probe
///    marked single-valued). A relation that is no function has no "the
///    value".
/// The function is copied before the tests that read it (I-3): the function
/// test may extend derived indexes, and the canonical view of the scope is
/// initialized when it is seen for the first time.
///
/// @param mb      The block (single-threaded seam).
/// @param goal    The goal: a positive flat expression that is not the
///                anchor (asserted), on storage that outlives the call.
/// @param scopeId The goal's scope (registered, asserted).
/// @return True iff the goal states the value of a function at an index.
/// @invariant Writes no statement and no demand; may initialize the
///            canonical view of @p scopeId
///            (`Canonicalizer::initializeCanonicalScope`, with what that
///            rebuild writes) and extend the caches of the function test;
///            0% heap (the worker's string scratch, released on return). The
///            index is not the function (asserted for an `in2` goal whose
///            function is no anchor argument as written).
/// @see askRulesOfGoals — the reader, once per goal before its rule read;
///      writeGoalFunctionValueDemand — the write for a goal of the class;
///      functionKnownAtOrAbove — the function test.
bool AdmissionMemory::goalStatesFunctionValue(Memory& mb, StrSpan goal, NameId scopeId) {
        assert(goal.len > 1 && goal.ptr[0] == '(' && !AdmissionPolicy::isAnchorSpan(goal)
            && std::memchr(goal.ptr + 1, '(', static_cast<std::size_t>(goal.len - 1)) == nullptr
            && "goalStatesFunctionValue: a positive flat goal that is not the anchor");
        assert(scopeId != 0 && "goalStatesFunctionValue: the goal's scope is registered");
        if (!startsWithSpan(goal, "(in2[", 5)) return false;
        StrSpan goalArgs[ExecutionParameters::MAX_ARITY];
        const int32_t goalArgN = getArgsSpans(goal, goalArgs, ExecutionParameters::MAX_ARITY);
        assert(goalArgN == 3 && "goalStatesFunctionValue: in2 has three arguments");
        (void)goalArgN;
        // The anchor's arguments alias the skeleton interner, which no prover
        // phase mints into (I-97).
        StrSpan anchors[ExecutionParameters::MAX_ARITY];
        const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(), anchors,
            ExecutionParameters::MAX_ARITY);
        if (spanListContains(anchors, anchorN, goalArgs[2])) return false;
        assert(!equalSpans(goalArgs[0], goalArgs[2]) && "goalStatesFunctionValue: the index is not the function");
        ScratchArena& strings = workerStringScratch();
        ScratchScope frame(strings);
        // An owned copy: the function test may extend derived indexes, which
        // would leave a span of the caller dangling (I-3).
        const ScratchString function = copySpanScratch(strings, goalArgs[2]);
        const StrSpan f(function);
        // A function in the class of an anchor argument at the goal's scope
        // is an anchor function there. The representative's view is read
        // before any further call.
        if (isAnchorArgumentAtScope(mb, f, scopeId, anchors, anchorN)) return false;
        return functionKnownAtOrAbove(mb, f, scopeId);
    }

/// @brief Write the demand for the function value of a goal that states one:
///        `(in2[i,marker,F])` at the goal's scope (D-1052).
///
/// @details
/// The goal is the strongest connection a demand can have. A function has
/// one value at an index, so that value can be named first and compared with
/// b afterwards: any proof of F(i) = b may run through the name. The caller
/// has already asked `goalStatesFunctionValue` and got true (`askRulesOfGoals`
/// asks it once per goal, before the goal's rule read). The demand is written
/// at the goal's scope by the writer itself, `updateAdmissionMap`, with the
/// arguments the other `in2` value demands pass through `fileIn2Demand`: the
/// one chain element `(in2[i,f,F])`, f a free number (`chooseFreeIn2Arg`), the
/// fixed arguments i and F, flag byte 0, no recursion status. For this
/// single-marker demand of an atomic `in2` the writer registers the marked
/// premise `(in2[i,marker,F])` as prepared and files its integration key at
/// the scope (`IntegrationProcessor::prepareIntegration`), writes the demand
/// value under the key and, only when it adds the value, wakes the sources
/// parked under the key at the scope or an ancestor
/// (`RejectedSourceReplay::revisitRejected2`). "Once per goal and scope" is
/// the writer's own deduplication, and it is per value: an identical value
/// adds nothing and wakes nothing, and the prepared marker stops a second
/// preparation at its gate; a value of another kind under the same key (a
/// hypothesis chain's, a recursion-owned one) does not stand in for the
/// goal's ordinary demand, and neither does a key at an ancestor.
/// `fileIn2Demand` is not used because it wakes on every call. Every text it
/// passes on is an owned copy made before the calls that mint into the name
/// map (I-3).
///
/// @param mb      The block (single-threaded seam).
/// @param goal    The goal `(in2[i,b,F])` (asserted to be an `in2` statement
///                of three arguments) for which `goalStatesFunctionValue`
///                holds, on storage that outlives the call.
/// @param scopeId The goal's scope (registered, asserted).
/// @return Nothing.
/// @invariant A second call with the same goal and scope adds no demand
///            value, prepares nothing and wakes nothing (the writer's
///            deduplication); 0% heap (the worker's string scratch, released
///            on return).
/// @see goalStatesFunctionValue — the test the caller made;
///      askRulesOfGoals — the caller; updateAdmissionMap — the writer;
///      fileIn2Demand, fileTwinValueDemands, fileForcedSuccessorDemand — the
///      other `in2` value demands.
void AdmissionMemory::writeGoalFunctionValueDemand(Memory& mb, StrSpan goal, NameId scopeId) {
        assert(scopeId != 0 && "writeGoalFunctionValueDemand: the goal's scope is registered");
        assert(startsWithSpan(goal, "(in2[", 5) && "writeGoalFunctionValueDemand: the goal is an in2 statement");
        StrSpan goalArgs[ExecutionParameters::MAX_ARITY];
        const int32_t goalArgN = getArgsSpans(goal, goalArgs, ExecutionParameters::MAX_ARITY);
        assert(goalArgN == 3 && "writeGoalFunctionValueDemand: in2 has three arguments");
        (void)goalArgN;
        ScratchArena& strings = workerStringScratch();
        ScratchScope frame(strings);
        // Owned copies: the writer mints into the name map, which would leave
        // a span of the caller or a decodeView span dangling (I-3).
        const ScratchString index = copySpanScratch(strings, goalArgs[0]);
        const ScratchString function = copySpanScratch(strings, goalArgs[2]);
        const ScratchString scope = copyNameIdScratch(mb.nameMap, scopeId, strings);
        const StrSpan i(index);
        const StrSpan f(function);
        assert(!equalSpans(i, f) && "writeGoalFunctionValueDemand: the index is not the function");
        // The writer itself, with the arguments fileIn2Demand passes; its own
        // deduplication makes the demand once per value, and it wakes the
        // parked sources only when it adds the value.
        const StrSpan freeArgument = chooseFreeIn2Arg(i, f);
        const ScratchString chainElement = in2AtomScratch(strings, i, freeArgument, f);
        const bool indexFirst = compareSpans(i, f) < 0;
        const StrSpan fixed[2] = { indexFirst ? i : f, indexFirst ? f : i };
        const StrSpan chain[1] = { StrSpan(chainElement) };
        updateAdmissionMap(mb, chain, 1, fixed, 2, parameters.maxIterationNumberVariable,
            parameters.standardMaxSecondaryNumber, 0, StrSpan(scope), /*recursionStatus=*/false);
    }

/// @brief File the demand for the atomic function value a rule that
///        concludes a goal lacks
///        (D-1114).
///
/// @details
/// The rule read of a goal that states the value of a function at an index
/// (`goalStatesFunctionValue`, asked by `askRulesOfGoals` before the walk;
/// `IntegrationProcessor::forEachGoalRuleShot`) hands a question when a rule
/// that concludes the goal, bound to the goal and to the block's anchor, has
/// no premise of a shot's shape and exactly
/// one premise that is a function application `in2` or an operation `in3`
/// with only its output open, every other premise naming nothing open but
/// that output. The question is that premise, in the names of the reading
/// that bound, with `marker` at its output. The value is the rule's only open
/// variable; the rule's other premises may still be unknown, and then the
/// value is built without the rule firing (the zero cell rule of
/// `shiftRight`, whose order premise may not hold). The demand is filed when
/// the function exists and is single-valued there, judged by its relation
/// argument (the last argument):
/// 1. it is an argument of the block's anchor (`ScopeSyntax::anchorArgumentSpans`:
///    the successor and the identity as `in2`, the sum and the product as
///    `in3`), as written or as its class representative at the goal's scope
///    (`CanonicalTemplateMatcher::canonicalArgumentAtScope`); an anchor
///    argument that is no function (N, the constants) passes this test but
///    cannot occur as the relation of a well-typed `in2` or `in3` premise. A
///    goal about an anchor function is no goal of the class (it has its own
///    routes), but as the question of a rule that concludes a word's cell
///    the successor of a named index is the same kind of argument as i + k;
///    or
/// 2. for an `in2` question only, it is a function at the goal's scope
///    (`functionKnownAtOrAbove`, the test of `goalStatesFunctionValue`).
///    That test reads the slots the uniqueness probe marks single-valued,
///    which make a relation a function of one argument; no such test exists
///    for an operation of two, so an `in3` question asks only of an anchor
///    operation.
/// Any other question files nothing, a defined result. The demand is then
/// written at the goal's scope by the writer itself, `updateAdmissionMap`,
/// in the manner of the other value demands (`writeGoalFunctionValueDemand`,
/// `fileTwoInputOpSlotDemand`): the one chain element is the question with a
/// free number at its output (the first of 1 to 4 that no other argument
/// is), the fixed arguments are its other arguments, sorted and distinct,
/// flag byte 0, no recursion status. The writer registers the marked premise
/// as prepared and files its integration key, writes the demand value under
/// the key spelled in the class representatives of the scope, and wakes the
/// sources parked under the key at the scope or an ancestor only when it
/// adds the value; its deduplication makes the demand once per value.
/// `fileTwoInputOpSlotDemand` is not used because it wakes on every call.
/// Every text passed on is an owned copy made before the calls that mint
/// (I-3). Nothing else is written: no rule installed, no shot recorded.
///
/// @param mb       The block (single-threaded seam).
/// @param question The question: `(in2[...])` or `(in3[...])` with `marker`
///                 at its output slot and nowhere else (asserted), on storage
///                 that outlives the call.
/// @param scopeId  The goal's scope (registered, asserted).
/// @return Nothing.
/// @invariant A second call with the same question and scope adds no demand
///            value, prepares nothing and wakes nothing (the writer's
///            deduplication); 0% heap (the worker's string scratch, released
///            on return).
/// @see askRulesOfGoals — the caller; IntegrationProcessor::forEachGoalRuleShot
///      — the rule read that forms the question; updateAdmissionMap — the
///      writer; functionKnownAtOrAbove — the function test.
void AdmissionMemory::fileGoalRuleValueDemand(Memory& mb, StrSpan question, NameId scopeId) {
        assert(scopeId != 0 && "fileGoalRuleValueDemand: the goal's scope is registered");
        const bool application = startsWithSpan(question, "(in2[", 5);
        assert((application || startsWithSpan(question, "(in3[", 5))
            && "fileGoalRuleValueDemand: an atomic function value is an in2 or in3 premise");
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argN = getArgsSpans(question, args, ExecutionParameters::MAX_ARITY);
        const StaticCoreConfig* config = definitions.staticImage().coreConfig(extractExpressionSpan(question));
        assert(config != nullptr && config->arity == argN && config->outputIndices.size() == 1
            && "fileGoalRuleValueDemand: an atomic function value has one configured output");
        const int32_t outSlot = config->outputIndices[0];
        for (int32_t a = 0; a < argN; ++a)
            assert((a == outSlot) == equalSpans(args[a], StrSpan("marker", 6))
                && "fileGoalRuleValueDemand: the marker stands at the output and nowhere else");
        ScratchArena& strings = workerStringScratch();
        ScratchScope frame(strings);
        // Owned copies: the function test may extend derived indexes and the
        // writer mints into the name map, which would leave a span of the
        // caller or a decodeView span dangling (I-3).
        ScratchString copies[ExecutionParameters::MAX_ARITY];
        StrSpan owned[ExecutionParameters::MAX_ARITY];
        for (int32_t a = 0; a < argN; ++a) {
            if (a == outSlot) continue;
            copies[a] = copySpanScratch(strings, args[a]);
            owned[a] = StrSpan(copies[a]);
        }
        const ScratchString scope = copyNameIdScratch(mb.nameMap, scopeId, strings);
        const StrSpan relation = owned[argN - 1];
        // The anchor's arguments alias the skeleton interner, which no prover
        // phase mints into (I-97); the representative's view is read before
        // any mint.
        if (!isAnchorArgumentAtScope(mb, relation, scopeId)
            && (!application || !functionKnownAtOrAbove(mb, relation, scopeId))) {
            return;
        }
        StrSpan fixed[ExecutionParameters::MAX_ARITY];
        int32_t fixedN = 0;
        for (int32_t a = 0; a < argN; ++a) {
            if (a == outSlot) continue;
            insertSortedUniqueSpan(fixed, fixedN, ExecutionParameters::MAX_ARITY, owned[a],
                "fileGoalRuleValueDemand: fixed argument overflow");
        }
        owned[outSlot] = chooseFreeSmallDigit(fixed, fixedN);
        assert(owned[outSlot].len > 0 && "fileGoalRuleValueDemand: a free number distinct from the fixed arguments");
        const ScratchString chainElement = buildAtomWithArgsScratch(strings,
            StrSpan(application ? "(in2[" : "(in3[", 5), owned, argN, StrSpan("])", 2));
        const StrSpan chain[1] = { StrSpan(chainElement) };
        updateAdmissionMap(mb, chain, 1, fixed, fixedN, parameters.maxIterationNumberVariable,
            parameters.standardMaxSecondaryNumber, 0, StrSpan(scope), /*recursionStatus=*/false);
    }

/// @brief Drain the permissions the catch gate rules fired this burst
        ///        (D-880).
        ///
        /// @details
        /// Every staged record (`Memory::catchPermissionRecords`, filled by the
        /// marker branch of `HashRuleEvaluator::applyFiringRecords`) files its
        /// instantiated head under its gate rule and firing scope in
        /// `LbMemory::catchPermissions`; a new permission wakes the parks of the
        /// rule's catcher keys (`LbMemory::catchGateKeys`) at the firing scope
        /// and below, as a filed key does. Single-threaded post-merge seam.
        ///
        /// @param memoryBlock The block whose staging vector is drained.
        /// @return Nothing.
        /// @invariant Mints the heads into the template interner; records
        ///            drain in firing order.
        /// @see hypothesisCatchRefuses, drainDeferredIntegrationPreps.
void AdmissionMemory::drainCatchPermissions(Memory& memoryBlock) {
        ScratchArena& strings = workerStringScratch();
        for (const CatchPermissionRecord& rec : memoryBlock.catchPermissionRecords) {
            const NameId scopeId = memoryBlock.nameMap.lookup(StrSpan(rec.validityName));
            assert(scopeId != 0 && "drainCatchPermissions: a firing scope is registered");
            const int32_t headId = memoryBlock.templateInterner.encode(StrSpan(rec.expression));
            const int64_t key = packInt32Pair(rec.ruleId, scopeId);
            if (memoryBlock.lbMemory.catchPermissions.setContains(key, headId)) continue;
            memoryBlock.lbMemory.catchPermissions.insertSorted(key, headId);
            // A new permission: the catchers' parks at the firing scope and
            // below may now pass the gate.
            const int32_t row = memoryBlock.lbMemory.catchGateKeys.lookup(rec.ruleId);
            assert(row != 0 && "drainCatchPermissions: a staged permission comes from a registered gate rule");
            for (int32_t j = 0; j < memoryBlock.lbMemory.catchGateKeys.runLen(row); ++j) {
                ScratchScope wakeFrame(strings);
                const StrSpan keyView = memoryBlock.templateInterner.decodeView(
                    memoryBlock.lbMemory.catchGateKeys.valueAt(row, j));
                const ScratchString bareKey = copySpanScratch(strings, keyView);
                rejectedSourceReplay.revisitRejectedIntegration2(StrSpan(bareKey), memoryBlock,
                    StrSpan(rec.validityName));
                rejectedSourceReplay.wakeDescendantIntegrationParks(memoryBlock, StrSpan(bareKey),
                    StrSpan(rec.validityName));
            }
        }
    }

/// @brief Drain the per-burst ordis2 demand records into
        ///        `admissionMapOrdis2` and wake the or heads filed in
        ///        `rejectedMapOrdis2` under the same keys
        ///        (D-267).
        ///
        /// @details
        /// Third sibling of `drainAdmissionKeysAlgebra` /
        /// `drainDeferredIntegrationPreps` at the same post-fixpoint seam
        /// (`performElemPhase2`, fixed call order after the integration
        /// drain). Per record, a FROZEN interner-touch sequence:
        /// (1) `mintTemplateKey(expression, validity)` — the packed demand
        /// key; (2) `insertAdmissionOrdis2IdsBlob` — the canonical RMW into
        /// `admissionMapOrdis2` (re-demands dedup); (3)
        /// `revisitRejectedOrdis2(expression, ...)` — the pair's key
        /// rendezvous: `rejectedMapOrdis2` is keyed by disjunct clean
        /// GROUND texts, the demand's own key language, so an or filed
        /// under a byte-equal text is un-known and re-deposited on
        /// `sameIterationInternalMail`; the post-burst absorb re-runs the
        /// opener, whose route (c) reads the fresh demand entry and opens
        /// (consuming it). Never a mid-burst map write — the records were
        /// staged in canonical firing order by `applyFiringRecords`
        /// (D-117).
        /// A record of a goal near-miss (`Ordis2DemandRecord::goalNearMiss`)
        /// is no OR demand: it goes, in the same order, to
        /// `IntegrationProcessor::serveGoalNearMiss`, the goal-driven rule
        /// search, and touches neither map
        /// (D-574).
        /// A record of a one-shot catcher of goal back tracking
        /// (`Ordis2DemandRecord::goalBacktrack`) is no OR demand either: the
        /// loop passes it over, and `GoalBacktrack::drainCatcherFirings`
        /// judges every catcher by all its records of the burst after the
        /// OR-demand wake.
        ///
        /// @param memoryBlock The LB whose `admissionKeysOrdis2` buffer is
        ///        replayed; its `overallHashMemory.admissionMapOrdis2` and
        ///        `rejectedMapOrdis2` receive the writes. The caller
        ///        (`performElemPhase2`) clears the buffer post-drain.
        /// @return (void)
        /// @invariant Drains in append (canonical firing) order;
        ///            single-threaded seam only (I-83).
        /// @see `Ordis2DemandRecord` — the staged record type.
        /// @see `consumeOrLeavesCohort` — route (c), the opener-side reader.
        /// @see `IntegrationProcessor::serveGoalNearMiss` — the near-miss
        ///      reader.
void AdmissionMemory::drainAdmissionKeysOrdis2(Memory& memoryBlock) {
        ScratchArena& gArena = workerGenScratch();
        ScratchArena& stringArena = workerStringScratch();

        ScratchScope wakeScope(gArena);
        DirtyState wakeDirty = DirtyState::Clean;
        PagedVector<int64_t> wakePks(&gArena, &wakeDirty);
        ColdHashSet<PodKeyStore<int64_t>> seenPks(&gArena, &wakeDirty);

        for (const Ordis2DemandRecord& rec : memoryBlock.admissionKeysOrdis2) {
            if (rec.goalBacktrack) continue;
            if (rec.goalNearMiss) {
                RT_SCOPE_HERE("FIN_ORDIS2_NEAR_MISS");
                integrationProcessor.serveGoalNearMiss(memoryBlock, StrSpan(rec.expression),
                    StrSpan(rec.validityName));
                continue;
            }
            int64_t pk = 0;
            {
                RT_SCOPE_HERE("FIN_ORDIS2_DEMAND_INSERT");
                pk = fileOrdis2DemandKey(memoryBlock, StrSpan(rec.expression), StrSpan(rec.validityName),
                    rec.sourceImplId, rec.levels.begin(), rec.levels.size(), gArena);
            }
            recordUniqueKey(wakePks, seenPks, pk);
        }

        // The pair's rendezvous (D-267), coalesced per distinct (template, scope)
        // key within this drain (D-929).
        wakeCoalescedTemplateKeys(memoryBlock, wakePks, stringArena,
                [&](StrSpan keyCopy, StrSpan scopeCopy) {
            RT_SCOPE_HERE("FIN_ORDIS2_REVISIT");
            rejectedSourceReplay.revisitRejectedOrdis2(keyCopy, memoryBlock, scopeCopy);
        });
        {
            RT_SCOPE_HERE("FIN_ORDIS2_GOAL_BACKTRACK");
            goalBacktrack.drainCatcherFirings(memoryBlock);
        }
    }

/// @brief File one missing expression of the induction hypothesis as a
        ///        ground OR demand at its scope.
        ///
        /// @details
        /// GL sees a missing expression in the induction hypothesis: at `main`
        /// a fully specified premise of the installed hypothesis, in an
        /// induction scope a premise the eats up to that scope left fully
        /// specified. When the premise is not known at the scope or an
        /// ancestor, it is a reason to open an OR one of whose disjuncts it is
        /// (D-575). The reason is written in the
        /// ordis2 demand language: the one record a firing's demand would
        /// stage, replayed like `drainAdmissionKeysOrdis2` replays it —
        /// `mintTemplateKey`, the canonical RMW insert into
        /// `admissionMapOrdis2` with the hypothesis rule as source and no
        /// levels, then the `revisitRejectedOrdis2` wake of an OR already
        /// parked under the key. A later OR arrival meets the demand through
        /// the route-(c) probe of `consumeOrLeavesCohort`, which opens the
        /// cohort with this disjunct as its first case. A premise outside the
        /// park-key language (`ordis2KeyEligible`: compiled, non-atomic, at
        /// least four arguments) can be no disjunct the pair rendezvous meets
        /// and files nothing; a known premise is no missing expression and
        /// files nothing (the D-358 rule of the firing producers).
        ///
        /// @param mb           The step block.
        /// @param element      The fully specified premise, ground text.
        /// @param validityName The scope the hypothesis misses it at (interned).
        /// @param sourceImplId The hypothesis rule (`isInductionHypothesisRule`).
        /// @return (void)
        /// @invariant Single-threaded per block (a worker's claim or the grid
        ///            build); writes `admissionMapOrdis2` and, through the
        ///            wake, the internal mail, nothing else.
        /// @see drainAdmissionKeysOrdis2, CaseProcessor::consumeOrLeavesCohort,
        ///      RejectedSourceReplay::revisitRejectedOrdis2.
void AdmissionMemory::fileHypothesisOrDemand(Memory& mb, StrSpan element, StrSpan validityName,
        int32_t sourceImplId) {
        assert(mb.isInductionHypothesisRule(sourceImplId)
            && "fileHypothesisOrDemand: the demand's source is the block's induction hypothesis");
        assert(!element.empty() && "fileHypothesisOrDemand: an empty premise");
        if (!admissionPolicy.ordis2KeyEligible(element)) return;
        const NameId scopeId = mb.nameMap.lookup(validityName);
        assert(scopeId != 0 && "fileHypothesisOrDemand: the demand scope is interned");
        // Missing: not known at the scope or an ancestor. Non-minting — an
        // uninterned premise is known nowhere.
        const NameId elementId = mb.nameMap.lookup(element);
        if (elementId != 0 && gl::StatementKnowledge::ancestorKnown(mb, elementId, scopeId, true)) return;

        ScratchArena& gArena = workerGenScratch();
        ScratchArena& strings = workerStringScratch();
        ScratchScope stringFrame(strings);
        // Owned copies: the key mint below grows the NameMap and the template
        // interner, so a caller's decodeView spans would dangle (I-3).
        const ScratchString text = copySpanScratch(strings, element);
        const ScratchString scope = copySpanScratch(strings, validityName);
        fileOrdis2DemandKey(mb, StrSpan(text), StrSpan(scope), sourceImplId, nullptr, 0, gArena);
        rejectedSourceReplay.revisitRejectedOrdis2(StrSpan(text), mb, StrSpan(scope));
    }

/// @brief File the missing expressions of a freshly installed induction
        ///        hypothesis at `main`.
        ///
        /// @details
        /// At `main` no eat has happened: the hypothesis's missing expressions
        /// are its premises with only fixed arguments, the `u_` names of its
        /// instruction form (D-575). Each one is
        /// written as a ground statement (`groundHypothesisPremisesScratch`)
        /// and offered to @ref fileHypothesisOrDemand at `main`. The step
        /// block is new, so no OR is parked there yet.
        ///
        /// @param mb           The step block, just after the install.
        /// @param premises     The hypothesis premises, instruction form.
        /// @param premiseN     Number of premises.
        /// @param sourceImplId The installed hypothesis rule.
        /// @return (void)
        /// @invariant Called at the grid build, once per installed rule.
        /// @see fileHypothesisOrDemand, ScopeSyntax::groundHypothesisPremisesScratch.
void AdmissionMemory::fileHypothesisDemandsAtMain(Memory& mb, const StrSpan* premises, int32_t premiseN,
        int32_t sourceImplId) {
        ScratchArena& strings = workerStringScratch();
        ScratchScope frame(strings);
        ScratchString ground[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        const int32_t groundN = gl::ScopeSyntax::groundHypothesisPremisesScratch(strings,
            premises, premiseN, nullptr, 0, ground, ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
        for (int32_t i = 0; i < groundN; ++i)
            fileHypothesisOrDemand(mb, StrSpan(ground[i]), StrSpan("main", 4), sourceImplId);
    }

/// @brief File a `(in2[<first>,marker,<second>])` demand against @p chainElement and wake matching parks.
/// @details Orders @p first and @p second into sorted fixed arguments, calls `updateAdmissionMap` on @p chainElement, and calls `revisitRejected2` on the constructed marker demand.
/// @param mb              Owning block.
/// @param first           First fixed argument (caller-owned span surviving `updateAdmissionMap`).
/// @param second          Second fixed argument (caller-owned span surviving `updateAdmissionMap`).
/// @param chainElement    One-element `in2` chain containing a free digit at the marker slot.
/// @param scope           Target admission scope name (owned string copy).
/// @param recursionStatus Passed as `recursionStatus` to `updateAdmissionMap`.
/// @return Nothing.
/// @invariant Mints `admissionMap` keys at @p scope and wakes parked algebra existences.
/// @see in2AtomScratch, fileForcedSuccessorDemand, fileTwinValueDemands.
void AdmissionMemory::fileIn2Demand(Memory& mb, StrSpan first, StrSpan second, StrSpan chainElement,
        StrSpan scope, bool recursionStatus) {
        LogicalBlockWorkQueue workQueue;
        ActiveWorkQueueGuard workGuard(workQueue);
        fileIn2DemandNoDrain(mb, first, second, chainElement, scope, recursionStatus);
        drainWorkQueue(workQueue);
    }

/// @brief Tier-2 inner twin of @ref fileIn2Demand sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Orders @p first and @p second, calls `updateAdmissionMapNoDrain`, and wakes parked existences via `revisitRejected2` without creating a top-level work queue.
/// @param mb              Owning block.
/// @param first           First fixed argument.
/// @param second          Second fixed argument.
/// @param chainElement    One-element `in2` chain containing a free digit at the marker slot.
/// @param scope           Target admission scope name.
/// @param recursionStatus Passed to `updateAdmissionMapNoDrain`.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see fileIn2Demand, updateAdmissionMapNoDrain, StatementMemory::drainWorkQueue.
void AdmissionMemory::fileIn2DemandNoDrain(Memory& mb, StrSpan first, StrSpan second, StrSpan chainElement,
        StrSpan scope, bool recursionStatus) {
        ScratchArena& strings = workerStringScratch();
        ScratchScope demandFrame(strings);
        const ScratchString demand = in2AtomScratch(strings, first, StrSpan("marker", 6), second);
        const bool firstBeforeSecond = compareSpans(first, second) < 0;
        const StrSpan fixed[2] = { firstBeforeSecond ? first : second, firstBeforeSecond ? second : first };
        const StrSpan chain[1] = { chainElement };
        updateAdmissionMapNoDrain(mb, chain, 1, fixed, 2, parameters.maxIterationNumberVariable,
            parameters.standardMaxSecondaryNumber, 0, scope, recursionStatus);
        rejectedSourceReplay.revisitRejected2(StrSpan(demand), mb, scope);
    }

/// @brief Return whether @p opSpan names a commutative anchor operation declared on @p mb.
///
/// @details
/// Inspects `ProverParameters::commutativeAnchorPositions` against the block's
/// anchor arguments from `ScopeSyntax::anchorArgumentSpans` (`D-681`). Returns
/// `false` when no commutative positions are configured or when the block has
/// no anchor argument matching any declared position.
///
/// @param mb     Owning logical block.
/// @param opSpan Bare operation argument span to check.
/// @return `true` iff @p opSpan matches a declared commutative anchor argument.
/// @invariant Pure read; allocates and mints nothing.
/// @see `commutedDemandAtomScratch`, `fileTwoInputOpDemand`,
///      `IntegrationProcessor::demandGoalDecomposedOperands`.
bool AdmissionMemory::isDeclaredCommutativeOperation(const Memory& mb, StrSpan opSpan) const {
        if (parameters.commutativeAnchorPositionCount == 0 || opSpan.empty()) return false;
        StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
        const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(
            mb, anchorInfo.nameSpan(), anchorArgs, ExecutionParameters::MAX_ARITY);
        for (int32_t i = 0; i < parameters.commutativeAnchorPositionCount; ++i) {
            const int32_t pos = static_cast<int32_t>(parameters.commutativeAnchorPositions[i]);
            if (pos >= 1 && pos <= anchorN && equalSpans(anchorArgs[pos - 1], opSpan)) {
                return true;
            }
        }
        return false;
    }

/// @brief File an output-marker algebra demand `(<core>[<arg0>,<arg1>,marker,<op>])` and wake parked existences.
///
/// @details
/// Copies all caller spans onto worker string scratch (`I-3`), resolves the
/// configured two-input operation slot (`ce::twoInputOperationSlot`, arity 4),
/// constructs the output-marked demand atom and a 1-element chain carrying a
/// fresh digit at the output slot, files it via `updateAdmissionMap`, and
/// wakes matching parks via `RejectedSourceReplay::revisitRejected2` (never
/// filing a commutative twin for an output demand, `D-681`). Reports whether
/// `admissionMap` or internal mail counts actually changed so quiescence
/// callers avoid wake loops.
///
/// @param mb              Owning logical block (single-threaded per block / worker claim).
/// @param core            Two-input configured atomic operator predicate name.
/// @param arg0            First input operand span (`inputIndices[0]`).
/// @param arg1            Second input operand span (`inputIndices[1]`).
/// @param op              Operation slot argument span.
/// @param scope           Target admission validity scope name.
/// @param recursionStatus Passed as `recursionStatus` to `updateAdmissionMap`.
/// @return `true` iff `admissionMap` count/run-length or internal mail counts changed.
/// @invariant Zero heap; copies spans onto `workerStringScratch()` before interning (`I-3`).
/// @see `fileIn2Demand`, `updateAdmissionMap`, `IntegrationProcessor::demandGoalDecomposedOperands`.
bool AdmissionMemory::fileTwoInputOpDemand(Memory& mb, StrSpan core, StrSpan arg0, StrSpan arg1,
        StrSpan op, StrSpan scope, bool recursionStatus) {
        assert(!core.empty() && !arg0.empty() && !arg1.empty() && !op.empty() && !scope.empty()
            && "fileTwoInputOpDemand: expected non-empty core, operands, op, and scope");
        const TwoInputOpSlots slots = resolveConfiguredTwoInputOp(core);
        StrSpan args[4];
        args[slots.in0] = arg0;
        args[slots.in1] = arg1;
        args[slots.opSlot] = op;
        return fileTwoInputOpSlotDemand(mb, core, args, slots.outIdx, scope, recursionStatus);
    }

/// @brief File a two-input operator algebra demand marking slot @p markedSlot and wake parked existences.
///
/// @details Generalizes `fileTwoInputOpDemand` to any of the operator's three
///          value slots (`inputIndices[0]`, `inputIndices[1]`, or `outputIndices[0]`):
///          copies @p core, @p scope, and the 3 fixed argument spans onto worker
///          string scratch (`I-3`), constructs the marked demand atom and a
///          matching 1-element chain carrying a fresh free digit at @p markedSlot,
///          files the demand via `updateAdmissionMap`, and invokes
///          `RejectedSourceReplay::revisitRejected2` only when `admissionMap`
///          actually added or extended an entry (preventing quiescent replay
///          loops when a parked source stays rejected under the existing cap).
///          When @p markedSlot is an input slot under a declared commutative
///          operation (`isDeclaredCommutativeOperation`), also files the
///          `in0`/`in1`-commuted demand twin; output-marked demands never file
///          a commutative twin (`D-681`).
///
/// @param mb              Owning logical block (single-threaded per block / worker claim).
/// @param core            Two-input configured atomic operator predicate name (arity 4).
/// @param args            Caller-supplied 4-slot argument array; every slot other than
///                        @p markedSlot must be non-empty.
/// @param markedSlot      Argument slot index in `{in0, in1, outIdx}` to mark.
/// @param scope           Target admission validity scope name.
/// @param recursionStatus Passed as `recursionStatus` to `updateAdmissionMap`.
/// @return `true` iff `admissionMap` count/run-length or internal mail counts changed.
/// @invariant Zero heap; copies all input spans onto `workerStringScratch()` before interning (`I-3`).
/// @see `fileTwoInputOpDemand`, `isDeclaredCommutativeOperation`,
///      `IntegrationProcessor::demandGoalBridgeOperands`.
bool AdmissionMemory::fileTwoInputOpSlotDemand(Memory& mb, StrSpan core, const StrSpan args[4],
        int32_t markedSlot, StrSpan scope, bool recursionStatus) {
        assert(!core.empty() && !scope.empty() && args != nullptr
            && markedSlot >= 0 && markedSlot < 4
            && "fileTwoInputOpSlotDemand: invalid arguments or markedSlot");
        const TwoInputOpSlots slots = resolveConfiguredTwoInputOp(core);
        const int32_t in0 = slots.in0;
        const int32_t in1 = slots.in1;
        const int32_t outIdx = slots.outIdx;
        const int32_t opSlot = slots.opSlot;
        assert((markedSlot == in0 || markedSlot == in1 || markedSlot == outIdx)
            && "fileTwoInputOpSlotDemand: markedSlot must be an input or output slot");
        for (int32_t s = 0; s < 4; ++s) {
            assert((s == markedSlot || !args[s].empty())
                && "fileTwoInputOpSlotDemand: expected non-empty fixed argument");
        }

        ScratchArena& strings = workerStringScratch();
        ScratchScope frame(strings);
        const ScratchString coreCopy = copySpanScratch(strings, core);
        const ScratchString scopeCopy = copySpanScratch(strings, scope);
        ScratchString fixedCopies[4];
        StrSpan fixedArgs[4];
        for (int32_t s = 0; s < 4; ++s) {
            if (s == markedSlot) continue;
            fixedCopies[s] = copySpanScratch(strings, args[s]);
            fixedArgs[s] = StrSpan(fixedCopies[s]);
        }

        const StrSpan coreSpan(coreCopy);
        const StrSpan scopeSpan(scopeCopy);
        const StrSpan opSpan = fixedArgs[opSlot];

        char prefixBuf[260];
        assert(coreSpan.len + 2 <= static_cast<int32_t>(sizeof(prefixBuf))
            && "fileTwoInputOpSlotDemand: core predicate name exceeds prefix buffer");
        prefixBuf[0] = '(';
        std::memcpy(prefixBuf + 1, coreSpan.ptr, static_cast<std::size_t>(coreSpan.len));
        prefixBuf[coreSpan.len + 1] = '[';
        const StrSpan prefix(prefixBuf, coreSpan.len + 2);

        StrSpan fixed[3];
        int32_t fixedN = 0;
        for (int32_t s = 0; s < 4; ++s) {
            if (s == markedSlot) continue;
            insertSortedUniqueSpan(fixed, fixedN, 3, fixedArgs[s],
                "fileTwoInputOpSlotDemand: fixed arg overflow");
        }
        const StrSpan freeArg = chooseFreeSmallDigit(fixed, fixedN);
        assert(!freeArg.empty() && "fileTwoInputOpSlotDemand: expected a free digit distinct from fixed arguments");

        const auto fileOne = [&](const StrSpan demandArgs[4], const StrSpan chainArgs[4]) -> bool {
            ScratchScope oneFrame(strings);
            const ScratchString demand = buildAtomWithArgsScratch(strings, prefix, demandArgs, 4, StrSpan("])", 2));
            const ScratchString chainAtom = buildAtomWithArgsScratch(strings, prefix, chainArgs, 4, StrSpan("])", 2));

            const NameId scopeIdBefore = mb.nameMap.lookup(scopeSpan);
            const StrSpan demandSpan(demand);
            const ScratchString canonicalDemand = (scopeIdBefore != 0)
                ? canonicalTemplates.canonicalAdmissionText(mb, demandSpan, scopeIdBefore, strings)
                : copySpanScratch(strings, demandSpan);

            const auto lookupRunLen = [&](StrSpan templ, StrSpan sc) -> int32_t {
                const int32_t tid = mb.templateInterner.lookup(templ);
                const NameId vid = mb.nameMap.lookup(sc);
                if (tid == 0 || vid == 0) return 0;
                const int32_t runId = mb.overallHashMemory.admissionMap.lookup(packInt32Pair(tid, vid));
                return runId == 0 ? 0 : mb.overallHashMemory.admissionMap.runLen(runId);
            };

            const int32_t admCountBefore = mb.overallHashMemory.admissionMap.count();
            const int32_t runLenBefore = lookupRunLen(StrSpan(canonicalDemand), scopeSpan);
            const int32_t sameIterBefore = mb.sameIterationInternalMail.statements_.count();
            const int32_t nextIterBefore = mb.nextIterationInternalMail.statements_.count();

            const StrSpan chain[1] = { StrSpan(chainAtom) };
            updateAdmissionMap(mb, chain, 1, fixed, fixedN, parameters.maxIterationNumberVariable,
                parameters.standardMaxSecondaryNumber, /*admissionFlags=*/0, scopeSpan, recursionStatus);

            const int32_t admCountAfter = mb.overallHashMemory.admissionMap.count();
            const int32_t runLenAfter = lookupRunLen(StrSpan(canonicalDemand), scopeSpan);
            if (admCountAfter != admCountBefore || runLenAfter != runLenBefore) {
                rejectedSourceReplay.revisitRejected2(StrSpan(demand), mb, scopeSpan);
            }

            const int32_t sameIterAfter = mb.sameIterationInternalMail.statements_.count();
            const int32_t nextIterAfter = mb.nextIterationInternalMail.statements_.count();

            return admCountAfter != admCountBefore
                || runLenAfter != runLenBefore
                || sameIterAfter != sameIterBefore
                || nextIterAfter != nextIterBefore;
        };

        StrSpan demandArgs[4] = { fixedArgs[0], fixedArgs[1], fixedArgs[2], fixedArgs[3] };
        demandArgs[markedSlot] = StrSpan("marker", 6);
        StrSpan chainArgs[4] = { fixedArgs[0], fixedArgs[1], fixedArgs[2], fixedArgs[3] };
        chainArgs[markedSlot] = freeArg;

        bool changed = fileOne(demandArgs, chainArgs);
        if ((markedSlot == in0 || markedSlot == in1) && isDeclaredCommutativeOperation(mb, opSpan)) {
            std::swap(demandArgs[in0], demandArgs[in1]);
            std::swap(chainArgs[in0], chainArgs[in1]);
            changed |= fileOne(demandArgs, chainArgs);
        }
        return changed;
    }

/// @brief Demand the successor of a forced witness of a strong step block at
        ///        the scope that minted it.
        ///
        /// @details
        /// A forced witness of the strong step block (the induction head's or
        /// a seed's forced disintegration) whose definition set is `(1)` and
        /// which indexes a structure of its expansion (the caller,
        /// `DisintegrationProcessor::disintegrateExpr2`, decides:
        /// D-739) is a position the induction apparatus
        /// works with, such as the length of the hypothesis's factorization;
        /// extending what the hypothesis gave needs its successor. The successor function is the third argument
        /// of the block's recursion hypothesis `(in2[rec,n,s])`. The demand
        /// `(in2[w,marker,s])` is written through `updateAdmissionMap` at
        /// @p validityName, the scope the witness was minted at, so only
        /// disintegrations at that scope or below it read it
        /// (`isAdmittedIncludingAncestors`). The chain handed over is
        /// `(in2[w,f,s])` with fixed arguments w and s and a free number f:
        /// `updateAdmissionMap` puts the marker in place of the one argument
        /// outside the fixed run, as for every regular chain, and the
        /// canonical renaming at a scope with equivalence classes accepts
        /// only fixed and numbered arguments. The `revisitRejected2` wake then
        /// replays a successor existence already parked under the key
        /// (D-571).
        ///
        /// @param mb           The strong step block.
        /// @param witness      The forced witness's permanent name.
        /// @param validityName The scope the witness was minted at.
        /// @return (void)
        /// @invariant Single-threaded per block (a worker's claim). Asserts the
        ///            strong step block and its in2 recursion hypothesis.
        /// @see fileIn2Demand, updateAdmissionMap, RejectedSourceReplay::revisitRejected2.
void AdmissionMemory::fileForcedSuccessorDemand(Memory& mb, StrSpan witness, StrSpan validityName) {
        LogicalBlockWorkQueue workQueue;
        ActiveWorkQueueGuard workGuard(workQueue);
        fileForcedSuccessorDemandNoDrain(mb, witness, validityName);
        drainWorkQueue(workQueue);
    }

/// @brief Tier-2 inner twin of @ref fileForcedSuccessorDemand sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Builds the successor `in2` demand for @p witness and calls `fileIn2DemandNoDrain` without creating a top-level work queue.
/// @param mb           Strong step block owning the hypothesis.
/// @param witness      Forced witness name.
/// @param validityName Scope where @p witness was minted.
/// @return Nothing.
/// @invariant Single-threaded per block; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see fileForcedSuccessorDemand, fileIn2DemandNoDrain, StatementMemory::drainWorkQueue.
void AdmissionMemory::fileForcedSuccessorDemandNoDrain(Memory& mb, StrSpan witness, StrSpan validityName) {
        assert(mb.inductionDoubleKey != 0
            && "fileForcedSuccessorDemand: only a strong step block demands a forced witness's successor");
        assert(mb.recursionHypothesisId != 0
            && "fileForcedSuccessorDemand: the step block names its recursion hypothesis");
        assert(witness.len > 0 && "fileForcedSuccessorDemand: an empty witness");
        ScratchArena& strings = workerStringScratch();
        ScratchScope frame(strings);
        // The successor function: the third argument of (in2[rec,n,s]).
        const StrSpan hypothesis = mb.nameMap.decodeView(mb.recursionHypothesisId);
        assert(equalSpans(extractExpressionSpan(hypothesis), StrSpan("in2", 3))
            && "fileForcedSuccessorDemand: the recursion hypothesis is a successor statement");
        StrSpan hypothesisArgs[ExecutionParameters::MAX_ARITY];
        const int32_t hypothesisArgN = getArgsSpans(hypothesis, hypothesisArgs,
            ExecutionParameters::MAX_ARITY);
        assert(hypothesisArgN == 3 && "fileForcedSuccessorDemand: in2 has three arguments");
        // Owned copies: updateAdmissionMap mints the NameMap, which would
        // leave a decodeView span or a caller's span dangling (I-3).
        const ScratchString successor = copySpanScratch(strings, hypothesisArgs[2]);
        const ScratchString name = copySpanScratch(strings, witness);
        const ScratchString scope = copySpanScratch(strings, validityName);
        const StrSpan w(name);
        const StrSpan s(successor);
        assert(!equalSpans(w, s) && "fileForcedSuccessorDemand: the witness is no successor function");
        const StrSpan freeArgument = chooseFreeIn2Arg(w, s);
        const ScratchString premise = in2AtomScratch(strings, w, freeArgument, s);
        fileIn2DemandNoDrain(mb, w, s, StrSpan(premise), StrSpan(scope), /*recursionStatus=*/true);
    }

/// @brief Demand, in a base-case block's released successor case, the
        ///        partner's values of the functions the second twin premise
        ///        names.
        ///
        /// @details
        /// A base-case block of a twin conjecture refutes the successor case
        /// l = s(q) of its partner l (D-588).
        /// The refutation needs the value at l of a function the second twin
        /// premise is about, Q's last entry `(in2[l,x,Q])` for the full I5,
        /// whose existence is known at `main` but parked under
        /// `(in2[l,marker,Q])` while nothing demands it. Every premise of the
        /// block that holds l is read (`ancestorPremiseKeyView`); each of its
        /// arguments X that is neither l nor an anchor argument and whose
        /// definition set there is the one `in2` gives its function slot
        /// (`ScopeTypeResolver::definitionSetOf`) is demanded at
        /// @p scopeId: `updateAdmissionMap` with the chain `(in2[l,f,X])`,
        /// fixed arguments l and X and a free number f, as
        /// `fileForcedSuccessorDemand` writes its successor demand, then the
        /// `revisitRejected2` wake at that scope, which replays a source
        /// parked at an ancestor into it. The block records that it filed
        /// (`Memory::twinValueDemandsFiled`).
        ///
        /// @param mb      The base-case block (single-threaded seam).
        /// @param scopeId The released successor case (`Memory::twinCaseScopeId`,
        ///                asserted).
        /// @return (void)
        /// @invariant Filed once per block (asserted); a premise of the block
        ///            holds the partner (asserted).
        /// @see fileForcedSuccessorDemand, updateAdmissionMap,
        ///      RejectedSourceReplay::revisitRejected2,
        ///      StatementMemory::addStatement.
void AdmissionMemory::fileTwinValueDemands(Memory& mb, NameId scopeId) {
        LogicalBlockWorkQueue workQueue;
        ActiveWorkQueueGuard workGuard(workQueue);
        fileTwinValueDemandsNoDrain(mb, scopeId);
        drainWorkQueue(workQueue);
    }

/// @brief Tier-2 inner twin of @ref fileTwinValueDemands sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Files `fileIn2DemandNoDrain` entries for twin partner values at @p scopeId without creating a top-level work queue.
/// @param mb      Base-case block.
/// @param scopeId Released successor case scope (`Memory::twinCaseScopeId`).
/// @return Nothing.
/// @invariant Filed once per block; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see fileTwinValueDemands, fileIn2DemandNoDrain, StatementMemory::drainWorkQueue.
void AdmissionMemory::fileTwinValueDemandsNoDrain(Memory& mb, NameId scopeId) {
        assert(mb.twinExperiment == TwinExperiment::successorCase && mb.twinPartnerId != 0
            && !mb.twinValueDemandsFiled
            && "fileTwinValueDemands: a base-case block files its partner's value demands once");
        assert(mb.twinCaseScopeId != 0 && scopeId == mb.twinCaseScopeId
            && "fileTwinValueDemands: the demands are filed in the released successor case");
        mb.twinValueDemandsFiled = true;
        ScratchArena& strings = workerStringScratch();
        ScratchScope frame(strings);
        // Owned copies: updateAdmissionMap mints the NameMap (I-3). The
        // premise and anchor views read the skeleton interner, which no
        // prover phase mints into (I-97).
        const ScratchString scope = copyNameIdScratch(mb.nameMap, scopeId, strings);
        const ScratchString partnerName = copyNameIdScratch(mb.nameMap, mb.twinPartnerId, strings);
        const StrSpan partner(partnerName);
        StrSpan anchors[ExecutionParameters::MAX_ARITY];
        const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(), anchors,
            ExecutionParameters::MAX_ARITY);
        int32_t holders = 0;
        for (int32_t level = 1; level < mb.level; ++level) {
            const StrSpan premise = ancestorPremiseKeyView(mb, level);
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(premise, args, ExecutionParameters::MAX_ARITY);
            if (!spanListContains(args, argN, partner)) continue;
            ++holders;
            for (int32_t a = 0; a < argN; ++a) {
                const StrSpan x = args[a];
                if (equalSpans(x, partner)
                    || spanListContains(args, a, x)
                    || spanListContains(anchors, anchorN, x)) continue;
                ScratchScope demandFrame(strings);
                const StrSpan freeArgument = chooseFreeIn2Arg(x, partner);
                const ScratchString chainElement = in2AtomScratch(strings, partner, freeArgument, x);
                if (!equalSpans(scopeTypes.definitionSetOf(premise, x),
                                scopeTypes.definitionSetOf(StrSpan(chainElement), x))) continue;
                fileIn2DemandNoDrain(mb, partner, x, StrSpan(chainElement), StrSpan(scope), /*recursionStatus=*/false);
            }
        }
        assert(holders > 0 && "fileTwinValueDemands: a premise of the block holds the partner");
    }

/// @brief Whether every argument of a premise is one of the fixed arguments.
        ///
        /// @details
        /// An admission chain stores its fixed arguments as a sorted,
        /// duplicate-free run (`remainingArgs`); a premise whose arguments all
        /// lie in it names no variable any more — the fully bound premise
        /// `updateAdmissionMap` prepares for integration and the hypothesis may
        /// miss (D-575).
        ///
        /// @param element     The premise, `(...)` or `!(...)`.
        /// @param fixedSorted The fixed arguments, `compareSpans`-ascending
        ///                    and unique.
        /// @param fixedN      Number of fixed arguments.
        /// @return `true` iff each argument of @p element is in the run.
        /// @invariant Pure; allocates nothing.
        /// @see updateAdmissionMap, fileHypothesisOrDemand.
bool AdmissionMemory::fullyBoundElement(StrSpan element, const StrSpan* fixedSorted, int32_t fixedN) {
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argN = getArgsSpans(element, args, ExecutionParameters::MAX_ARITY);
        for (int32_t a = 0; a < argN; ++a) {
            if (!sortedSpansContain(fixedSorted, fixedN, args[a]))
                return false;
        }
        return true;
    }



/// @brief Element-wise byte-lexicographic compare of two
        ///        `SealedSpan<SealedString>` runs — the `std::vector`/`std::set`
        ///        `operator<` twin over sealed strings.
        ///
        /// @details
        /// Three-way (`<0` / `0` / `>0`) comparison identical to
        /// `std::lexicographical_compare` over the decoded `std::string`
        /// elements: element `k` compared by `compareSpans` (byte-lex, ==
        /// `std::string::compare`), shorter-run-is-prefix on a common prefix
        /// (`std::vector`/`std::set` `operator<` semantics). One helper serves
        /// both the `key` (vector) and `remainingArgs` (set) runs — both are
        /// element-wise lex.
        ///
        /// @param a Left run.
        /// @param b Right run.
        /// @return Negative when `a < b`, 0 when equal, positive when `a > b`.
        /// @see deferredAncestorAdmissionLess.
int AdmissionMemory::sealedStringRunLexCompare(
    const SealedSpan<SealedString>& a, const SealedSpan<SealedString>& b) {
    const int32_t na = a.size();
    const int32_t nb = b.size();
    const int32_t common = na < nb ? na : nb;
    for (int32_t k = 0; k < common; ++k) {
        const int c = compareSpans(StrSpan(a[k]), StrSpan(b[k]));
        if (c != 0) return c;
    }
    return na < nb ? -1 : (na > nb ? 1 : 0);
}

/// @brief Deterministic replay order of two deferred ancestor admission
        ///        records — the byte-twin of the retired drain sort's 6-field
        ///        chain.
        ///
        /// @details
        /// Three-way compare returning at the first non-zero field, in order:
        ///  1. `ancestor->exprKeyView()` (byte-lex; `exprKeyView` bytes ==
        ///     `exprKey()`, skeletonInterner never deloads). exprKey is NOT
        ///     unique across recursion sub-LBs, so the chain continues.
        ///  2. `key` run (`sealedStringRunLexCompare`; the `std::vector<std::string>`
        ///     twin).
        ///  3. `remainingArgs` run (`sealedStringRunLexCompare`; the
        ///     `std::set<std::string>` twin).
        ///  4. `partOfRecursion` (false < true).
        ///  5. `maxAdmissionDepth`.
        ///  6. `maxSecondaryNumber`.
        /// Two fully-equal records tie (returns 0) → `std::sort` leaves them in
        /// input (append) order, exactly as the retired code did (identical
        /// records replay to the same admission state; not a regression).
        ///
        /// @param a Left record.
        /// @param b Right record.
        /// @return Negative when `a` sorts before `b`, 0 when equal, positive
        ///         otherwise.
        /// @invariant Byte-identical replay order to the retired heap sort
        ///            (I-107).
        /// @see drainDeferredAncestorAdmissions, sealedStringRunLexCompare,
        ///      Memory::exprKeyView.
int AdmissionMemory::deferredAncestorAdmissionLess(
    const DeferredAncestorAdmission& a, const DeferredAncestorAdmission& b) const {
    const int c0 = compareSpans(a.ancestor->exprKeyView(), b.ancestor->exprKeyView());
    if (c0 != 0) return c0;
    const int c1 = sealedStringRunLexCompare(a.key, b.key);
    if (c1 != 0) return c1;
    const int c2 = sealedStringRunLexCompare(a.remainingArgs, b.remainingArgs);
    if (c2 != 0) return c2;
    if (a.partOfRecursion != b.partOfRecursion)
        return a.partOfRecursion ? 1 : -1;   // false < true
    if (a.maxAdmissionDepth != b.maxAdmissionDepth)
        return a.maxAdmissionDepth < b.maxAdmissionDepth ? -1 : 1;
    if (a.maxSecondaryNumber != b.maxSecondaryNumber)
        return a.maxSecondaryNumber < b.maxSecondaryNumber ? -1 : 1;
    return 0;
}

/// @brief Replay every deferred cross-LB admission seed single-threaded, in
        ///        `proveKernel`'s post-join drain (I-28 detect-and-defer trial).
        ///
        /// @details
        /// `updateAdmissionMap3`, reached from a status-2 goal registration inside a
        /// parallel phase-1/phase-3 worker, may climb `parentMemory` to a strict
        /// ancestor (the fold/recursion block that owns the goal's numeral) and seed
        /// that ancestor's admission map. Writing the ancestor from the child's
        /// worker is a cross-LB write forbidden during the parallel phase
        /// ([I-28](../../docs/agentic_swdd/30_invariants.md#i-28)): sibling recursion
        /// children sharing one fold ancestor would mint its cold maps concurrently.
        /// Instead each worker seals the resolved write's strings and
        /// `appendRecord`s it on the shared `deferredAncestorPages`
        /// `SealedPageSet` (under `deferredAncestorAdmissionsMutex`); this drain,
        /// run once after `pool.join()` alongside `activateZeroCondition` /
        /// `updateGlobal`, replays them.
        ///
        /// Replay order is made deterministic by an index sort under
        /// `deferredAncestorAdmissionLess` (the retired 6-field chain: exprKey,
        /// key, remainingArgs, partOfRecursion, maxAdmissionDepth,
        /// maxSecondaryNumber) before applying — grant/timing order must not leak
        /// into proof output (I-107). A `dischargedForever` ancestor is skipped
        /// (a permanently-deactivated LB has no next step and must not be
        /// resurrected — I-102 / I-112); a still-live ancestor is `ensureLoaded` (the
        /// working-set pager may have evicted it during the parallel phase) and then
        /// receives the inline `updateAdmissionMap` call (this drain runs on the main
        /// thread, where `g_inParallelWorkerPhase` is false, so the recursive
        /// re-entry applies inline rather than re-deferring). The page set is
        /// sealed, `freePages`'d, and the `std::optional` reset after the drain.
        ///
        /// @return (void)
        /// @invariant [I-28](../../docs/agentic_swdd/30_invariants.md#i-28) — the
        ///            single-threaded post-join drain is the sole writer of a
        ///            deferred ancestor admission.
        /// @see `updateAdmissionMap3` — the producer; `g_inParallelWorkerPhase` — the
        ///      detect gate; `deferredAncestorAdmissionLess` — the replay order.
void AdmissionMemory::drainDeferredAncestorAdmissions() {
    // proveKernel emplaces the page set before phase-1 and this is its sole,
    // unconditionally-reached post-join call site — it is always engaged here.
    replayDeferredAncestorAdmissions(true);
}

/// @brief Open the deferred ancestor-admission page set for the grid build's
///        parallel seeding.
///
/// @details
/// The grid build's counterpart of `proveKernel`'s per-iteration emplace: a
/// seed task whose goal admission climbs to a block it does not hold
/// (`updateAdmissionMap3`, `WorkerContext::seedTaskMayWrite`) seals the write
/// onto this page set instead of applying it, and
/// `drainGridBuildAncestorAdmissions` replays the writes after the sweep
/// (D-650). Runs single-threaded, before the sweep and
/// outside `prove()`.
///
/// @return Nothing.
/// @invariant No page set is open and no steward exists on entry; afterwards
///            an empty page set bound to the static pool is open.
/// @see drainGridBuildAncestorAdmissions, updateAdmissionMap3.
void AdmissionMemory::openGridBuildAncestorAdmissions() {
    assert(!steward && "openGridBuildAncestorAdmissions: the grid build runs outside prove()");
    assert(!deferredAncestorPages && "openGridBuildAncestorAdmissions: a page set is already open");
    deferredAncestorPages.emplace();
    deferredAncestorPages->bind(&staticMemory());
}

/// @brief Replay the grid build's deferred ancestor admissions after its
///        parallel seeding.
///
/// @details
/// The steward-free twin of `drainDeferredAncestorAdmissions`: the same index
/// sort under `deferredAncestorAdmissionLess`, the same skip of a
/// `dischargedForever` ancestor, the same inline `updateAdmissionMap` and
/// `hasWork` mark, without the steward's load and claim — outside `prove()`
/// no steward exists, and the grid build evicts only childless blocks, never
/// an ancestor (`ProofGridBuilder::bindSeedEviction`). Seals, frees and resets the
/// page set `openGridBuildAncestorAdmissions` opened. Runs single-threaded,
/// after the sweep (D-650).
///
/// @return Nothing.
/// @invariant The page set is open and no steward exists on entry; it is
///            closed afterwards.
/// @see openGridBuildAncestorAdmissions, drainDeferredAncestorAdmissions,
///      deferredAncestorAdmissionLess.
void AdmissionMemory::drainGridBuildAncestorAdmissions() {
    replayDeferredAncestorAdmissions(false);
}

/// @brief Replay a parked weak step's strict-ancestor admissions.
///
/// @details Consume the held records at the ordinary barrier replay door.
/// Cancelled steps release their sealed records without reaching this door.
///
/// @param step The newly activated step that owns the sealed records.
/// @return Nothing.
/// @invariant The step is active and its seed work completed before the barrier.
/// @see replayDeferredAncestorAdmissions.
void AdmissionMemory::replayWeakTransferAdmissions(Memory& step) {
    assert(step.isActive && step.weakTransferAdmissions && !step.dischargedForever);
    replayDeferredAncestorAdmissions(steward != nullptr, &step.weakTransferAdmissions->pages);
    step.weakTransferAdmissions.reset();
}

/// @brief Replay the deferred ancestor admissions of the open page set and
///        close it — the core of both drains.
///
/// @details
/// Gathers the records, sorts them under `deferredAncestorAdmissionLess`
/// (grant and timing order must not reach proof output, I-107), skips a
/// `dischargedForever` ancestor (I-102, I-112), applies each record with the
/// inline `updateAdmissionMap` and marks the ancestor `hasWork`; then seals,
/// frees and resets the page set. With @p throughSteward the ancestor is loaded
/// and claimed through the steward's seam door around the write
/// (`proveKernel`'s drain); without it the caller is the grid build, where no
/// steward exists and every block with a child is resident.
///
/// @param throughSteward Whether the replay loads and claims each ancestor
///        through the steward (asserted to exist exactly then).
/// @param held A woken step's records; null for the regular batch drain.
/// @return Nothing.
/// @invariant The page set is open on entry and closed afterwards.
/// @see drainDeferredAncestorAdmissions, drainGridBuildAncestorAdmissions.
void AdmissionMemory::replayDeferredAncestorAdmissions(bool throughSteward, SealedPageSet* held) {
    assert((held != nullptr || deferredAncestorPages)
        && "replayDeferredAncestorAdmissions: the page set is open (proveKernel or the grid-build sweep)");
    assert((throughSteward ? steward != nullptr : steward == nullptr)
        && "replayDeferredAncestorAdmissions: the steward exists exactly inside prove()");
    SealedPageSet& ps = held != nullptr ? *held : *deferredAncestorPages;
    if (ps.recordCount() == 0) {
        if (held == nullptr) deferredAncestorPages.reset();
        return;
    }

    // The drain runs single-threaded post-join (gl::WorkerContext::coreId() == -1 -> the
    // reserved last gen slot). Gather record pointers, then an index sort on the
    // deterministic 6-field chain (I-107). The refs / idx ride the gen-scratch
    // byte-bump + page tiers; the sealed strings ride deferredAncestorPages
    // (never crossed, I-124).
    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset mark = gArena.cursor();
    DirtyState d = DirtyState::Clean;
    PagedVector<const DeferredAncestorAdmission*> refs(&gArena, &d);
    ps.forEachRecord<DeferredAncestorAdmission>(
        [&](const DeferredAncestorAdmission& r) { refs.push_back(&r); });

    const int32_t n = static_cast<int32_t>(refs.size());
    int32_t* idx = allocScratchArray<int32_t>(gArena, n);
    for (int32_t i = 0; i < n; ++i) idx[i] = i;
    std::sort(idx, idx + n, [&](int32_t a, int32_t b) {
        return deferredAncestorAdmissionLess(*refs[static_cast<size_t>(a)],
                                             *refs[static_cast<size_t>(b)]) < 0;
    });

    for (int32_t oi = 0; oi < n; ++oi) {
        const DeferredAncestorAdmission& r = *refs[static_cast<size_t>(idx[oi])];
        // A permanently-deactivated ancestor has no next step to consume the
        // seed and must not be resurrected (I-102 / I-112) — skip, mirroring the
        // dischargedForever guard on the proven-head deposit drain.
        if (r.ancestor->dischargedForever) continue;
        // SEAM DOOR (D-196): the pager (a phase window or
        // the barrier seam window) may have evicted the ancestor — the
        // uniform handshake reloads it claim-correctly and holds WorkerOwned
        // across the admission write below; released after.
        if (throughSteward)
            steward->claimAndLoadForWork(*r.ancestor, /*phase=*/4,
                                         lbdeload::kDeloadDirectory);
        // SealedSpan<SealedString> -> StrSpan[] stack runs for the C2 signature.
        // The sealed bytes stay valid until freePages() below (updateAdmissionMap
        // mints the ANCESTOR's interners, never this page set; I-3).
        StrSpan keyRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        const int32_t kN = r.key.size();
        assert(kN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
        for (int32_t i = 0; i < kN; ++i) keyRun[i] = StrSpan(r.key[i]);
        StrSpan remRun[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        const int32_t rN = r.remainingArgs.size();
        assert(rN <= ExecutionParameters::MAX_ADMISSION_REM_ARGS);
        for (int32_t i = 0; i < rN; ++i) remRun[i] = StrSpan(r.remainingArgs[i]);
        this->updateAdmissionMap(*r.ancestor, keyRun, kN, remRun, rN,
            r.maxAdmissionDepth, r.maxSecondaryNumber, r.partOfRecursion,
            StrSpan("main", 4));
        // WAKE DOOR 3 (D-194): this replays a cross-LB
        // admission seed into the ancestor's admission map (rule state, not a
        // mailbox) — it can enable a fresh firing next burst, so keep the
        // ancestor swept.
        r.ancestor->hasWork = true;
        if (throughSteward)
            r.ancestor->stewardClaim.store(
                static_cast<uint8_t>(Memory::StewardClaim::Idle),
                std::memory_order_release);
    }
    gArena.popTo(mark);
    ps.seal();
    ps.freePages();
    if (held == nullptr) deferredAncestorPages.reset();
}

/// @brief Propagate a newly added statement through the
        ///        recursion-owned admission chains that demand it.
        ///
        /// @details
        /// Called at the deposit door (`addExprToMemoryBlock`) for every added
        /// statement row (D-413).
        /// Participants: an operator (either polarity), which binds only its
        /// output, and a positive config-backed compound that is not a
        /// two-input relation, which binds any argument; relations, atomic
        /// cores and config-less compounds return at once. The door marks the
        /// operator's output, or each distinct argument of the compound, and
        /// matches the marked form against the `admissionMap` templates. Only
        /// a template with recursion status (`admissionKeyHasRecursionStatus`:
        /// bit 0 or bit 2 on any record)
        /// propagates: each chain element whose bindable free argument marks
        /// to the same form is re-keyed with the statement's argument. In the
        /// re-keyed chain, an operator with only its output free and a compound
        /// with exactly one free argument gain a derived admission entry (that
        /// argument marked) preserving ownership flags or setting bit 2; for a positive element the
        /// marker form's integration is prepared as well
        /// (`prepareIntegration`), so the chain's missing argument is
        /// constructed, not only admitted. A compound operator's value that a
        /// statement known at the scope or an ancestor already names, or that
        /// a source parked under the derived key offers, is not prepared; its
        /// derived entry and its wakes stay
        /// (`IntegrationProcessor::markedCompoundPremiseConstruction`,
        /// D-1041). An unmatched
        /// probe leaves nothing.
        ///
        /// A recursion-owned template propagates only when @p inductionAllowed
        /// holds. The door clears it for a product of a disintegration whose
        /// original expression has an argument that is not a number
        /// (`hasOnlyNumberArguments`); unmatched probes do not mutate map state
        /// (I-285).
        ///
        /// An in-place feed of the induction hypothesis's own chain (a value with the
        /// induction-hypothesis flag) advances the chain in place at the
        /// statement's scope like any other chain. In an unsettled tree it is also
        /// an eat like a witness admission: under `isAdmitted`'s eat gates (the
        /// chain filed at the scope's eating position, the slot open at the scope,
        /// no backward readmission) it records the eaten slot at the statement's
        /// scope, opens the induction scope
        /// `<scope>_boundary_is_<chain with marker>_<name>` named by the existing
        /// name it fills, and files a copy of the advanced chain's demands there
        /// with their parked-source wakes. The integration preparations stay at
        /// the statement's scope, whose constructions the new scope sees. A
        /// refused eat opens nothing (D-520, D-546).
        ///
        /// @param expression   The added statement (span over a caller-stable
        ///                     buffer; copied on entry).
        /// @param mb           The owning LB.
        /// @param validityName The statement's scope (copied on entry).
        /// @param inductionAllowed Whether a recursion-owned template may
        ///                     propagate this statement; forwarded unchanged
        ///                     to the per-match call.
        /// @param selectedKey  0 on the door call; a matched template's packed
        ///                     key on the per-match call.
        /// @param boundSlot    -1 on the door call; on the per-match call, the
        ///                     slot of the statement argument the matched
        ///                     template marks.
        /// @invariant Heap-free; mutates `admissionMap` inside its value loop,
        ///            so the loop walks a verbatim snapshot
        ///            (`snapshotAdmissionRun`).
        /// @see updateAdmissionMap (the install-time marker branch),
        ///      prepareIntegration, revisitRejected2.
void AdmissionMemory::updateAdmissionMapRecursion(StrSpan expression,
    Memory& mb,
    StrSpan validityName, bool inductionAllowed, int64_t selectedKey, int32_t boundSlot) {
    LogicalBlockWorkQueue workQueue;
    ActiveWorkQueueGuard workGuard(workQueue);
    updateAdmissionMapRecursionNoDrain(expression, mb, validityName, inductionAllowed, selectedKey, boundSlot);
    drainWorkQueue(workQueue);
}

/// @brief Tier-2 inner twin of @ref updateAdmissionMapRecursion sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Walks matching recursion-owned admission records and drives `prepareHypothesisPremiseNoDrain` / `prepareIntegrationNoDrain` without creating a top-level work queue.
/// @param expression       Candidate statement text.
/// @param mb               Owning logic block.
/// @param validityName     Target validity scope spelling.
/// @param inductionAllowed Whether induction admission applies for @p expression.
/// @param selectedKey      Pre-matched admission template key, or `0`.
/// @param boundSlot        Argument slot bound to @p selectedKey, or `-1`.
/// @return Nothing.
/// @invariant Heap-free; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see updateAdmissionMapRecursion, prepareIntegrationNoDrain, StatementMemory::drainWorkQueue.
void AdmissionMemory::updateAdmissionMapRecursionNoDrain(StrSpan expression,
    Memory& mb,
    StrSpan validityName, bool inductionAllowed, int64_t selectedKey, int32_t boundSlot) {
    assert((selectedKey == 0) == (boundSlot < 0)
        && "updateAdmissionMapRecursion: a matched template carries its marked argument slot");
    ScratchArena& strArena = workerStringScratch();
    ScratchScope canonicalFrame(strArena);
    const ScratchString ownedValidity = copySpanScratch(strArena, validityName);
    validityName = StrSpan(ownedValidity);
    const NameId canonicalScope = mb.nameMap.lookup(validityName);
    assert(canonicalScope != 0);
    const ScratchString originalInput = copySpanScratch(strArena, expression);
    expression = StrSpan(originalInput);
    // 1. Recursion participants (D-413):
    // an operator (either polarity) binds only its output; a positive
    // config-backed compound that is not a relation binds any argument.
    // Relations (two configured inputs, no output: preorder, strictOrder),
    // atomic cores (`in`, `=`), config-less compounds and negated compounds
    // are defined non-participants. The core name is a StrSpan slice
    // (extractExpressionSpan is the byte-exact twin of ce::extractExpression)
    // keying `operators` (std::set<std::string, std::less<>>, transparent)
    // and the compiled-definition layer through the coreConfig /
    // compiledEntity reader fences, so no std::string is materialized
    // (I-137).
    enum class Participant { none, operatorElement, compoundElement };
    const auto participantOf = [this](StrSpan element) -> Participant {
        const StrSpan core = extractExpressionSpan(element);
        if (definitions.staticImage().isOperator(core))
            return Participant::operatorElement;
        if (element.len == 0 || element.ptr[0] == '!') return Participant::none;
        const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(core);
        if (entity == nullptr || entity->category == EntityCategory::Atomic)
            return Participant::none;
        const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(core);
        if (cfg == nullptr) return Participant::none;
        if (cfg->inputIndices.size() == 2 && cfg->outputIndices.empty()) return Participant::none;
        return Participant::compoundElement;
    };
    const auto outputSlotOf = [this](StrSpan element) -> int32_t {
        const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(extractExpressionSpan(element));
        assert(cfg && "updateAdmissionMapRecursion: operator core must be compiled");
        assert(!cfg->outputIndices.empty());
        return cfg->outputIndices[0];
    };
    const Participant arriving = participantOf(expression);
    if (arriving == Participant::none) {
        return;
    }

    // 2. The statement arg-parse rides the span twin (getArgsSpans ==
    // ce::getArgs, byte-identical); every argument is a StrSpan slice of
    // `expression` (a caller-stable buffer disjoint from the value / template
    // / NameMap interners minted below, so it survives every mint — I-3). The
    // bound argument feeds the replacementMap substitution + newRemainingArgs
    // membership/encode as spans, no heap std::string (row 41/50,
    // I-138 L9 Item 2).
    StrSpan argSpans[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(expression, argSpans,
                                      ExecutionParameters::MAX_ARITY);

    // The marker forms ride the per-slot BYTE-scratch arena, disjoint from the
    // template / NameMap / value interners minted below; nested callee scratch
    // scopes rewind LIFO above this function's scopes.
    ScratchScope markedScope(strArena);

    const auto walkMatchedKey = [&](int64_t matchKey, int32_t matchBoundSlot) {
        ScratchScope matchStrScope(strArena);
        assert(matchBoundSlot >= 0 && matchBoundSlot < argN);
        const StrSpan rawBoundArg = argSpans[matchBoundSlot];
        const StrSpan boundArg = StrSpan(canonicalTemplates.canonicalAdmissionText(mb, rawBoundArg, canonicalScope, strArena));
        const ScratchString originalMarked = markArgScratch(strArena, expression, rawBoundArg);
        const ScratchString markedExpr = canonicalTemplates.canonicalAdmissionText(mb, StrSpan(originalMarked), canonicalScope, strArena);
        const int64_t markedPk = matchKey;

    ScratchArena& genArena = workerGenScratch();

    if (!admissionKeyHasRecursionStatus(mb.overallHashMemory.admissionMap, markedPk, genArena)) {
        return;
    }
    // A recursion-owned template serves a disintegration product only
    // when the disintegrated original has numbers as its only arguments
    // (I-285).
    if (!inductionAllowed) {
        return;
    }
    // Nor does a compound element bind a construction over constructed
    // objects (I-292); an operator binds
    // only its output, which stays accepted.
    if (arriving == Participant::compoundElement
        && mb.hiddenArgumentWitnesses.lookup(rawBoundArg) != 0) {
        return;
    }

    // 4. Snapshot Admission Values (already guaranteed present by step 3's
    // admissionKeyHasRecursionStatus lookup). The cold run is kept sorted
    // by DecodedAdmissionValueLess, so the snapshot order matches the former
    // heap set. Copy the run's blobs verbatim onto gen-scratch BEFORE the loop:
    // insertAdmissionIdsBlob below mutates admissionMap mid-loop, so a live peek
    // would dangle; the blob copies survive it (snapshotAdmissionRun, 09b
    // pitfall 6, I-99). admissionRecordsAt stays the retained oracle.
    const ArenaOffset admSnapMark = genArena.cursor();
    const AdmissionRunSnapshot admPropSnap = snapshotAdmissionRun(
        mb.overallHashMemory.admissionMap, markedPk, genArena);

    // The induction hypothesis does not fire at or below an `_if_` scope or
    // positive-product contradiction scope, so its chain advances nowhere there
    // (D-723, D-991).
    const bool inductionForbidden = gl::ScopeSyntax::inductionScopeForbiddenAt(mb.nameMap, canonicalScope,
        mb.stepHeadContradictionScope);

    for (int32_t admValIx = 0; admValIx < admPropSnap.count; ++admValIx) {
        const AdmissionValueBlobView& val = admPropSnap.views[admValIx];
        if (inductionForbidden && val.inductionHypothesis()) {
            continue;
        }
        // The value loop MINTS valueInterner (encode + insertAdmissionIdsBlob
        // grow its cold pages), so the value's decoded key elements AND its
        // remaining-arg members are COPIED ONCE onto the string arena and held
        // for the whole match walk — a raw decodeView span would dangle at the
        // first later mint from an EARLIER matching keyElem's insert (I-3; the
        // S9 keyVec/remVec precedent). The span index arrays ride the gen tier
        // ABOVE the admission snapshot; valStrScope/valGenScope reclaim them per
        // value.
        ScratchScope valStrScope(strArena);
        ScratchScope valGenScope(genArena);

        const int32_t valKeyN = val.keyCount();
        StrSpan* valKeySpans = (valKeyN == 0) ? nullptr
            : allocScratchArray<StrSpan>(genArena, valKeyN);
        for (int32_t e = 0; e < valKeyN; ++e) {
            valKeySpans[e] = StrSpan(copySpanScratch(strArena, mb.valueInterner.decodeView(val.keyId(e))));
        }

        // valRemaining: the former std::set<std::string> becomes a sorted-unique
        // StrSpan membership run (members copyFrom on the string arena, index on
        // the gen tier). std::set == sorted-unique, so sort + adjacent-dedup by
        // compareSpans reproduces the set content AND order EXACTLY; the two
        // membership probes become std::binary_search(compareSpans).
        const int32_t valRemRawN = val.remCount();
        StrSpan* valRemaining = (valRemRawN == 0) ? nullptr
            : allocScratchArray<StrSpan>(genArena, valRemRawN);
        for (int32_t r = 0; r < valRemRawN; ++r) {
            valRemaining[r] = StrSpan(copySpanScratch(strArena, mb.valueInterner.decodeView(val.remId(r))));
        }
        bool excludedAnchor = false;
        const int32_t valRemN = canonicalTemplates.canonicalAdmissionChain(mb, valKeySpans, valKeyN,
            valRemaining, valRemRawN, canonicalScope, strArena, valKeySpans, valRemaining, excludedAnchor);


        for (int32_t keIx = 0; keIx < valKeyN; ++keIx) {
            const StrSpan keyElem = valKeySpans[keIx];

            // --- Flattened Logic Start ---

            // Skip non-participants (the participantOf classes above).
            const Participant kRole = participantOf(keyElem);
            if (kRole == Participant::none) {
                continue;
            }

            StrSpan kArgs[ExecutionParameters::MAX_ARITY];
            const int32_t kArgsN = getArgsSpans(keyElem, kArgs,
                                                ExecutionParameters::MAX_ARITY);
            const int32_t kOutputSlot = kRole == Participant::operatorElement ? outputSlotOf(keyElem) : -1;
            assert(kRole != Participant::operatorElement || (kOutputSlot >= 0 && kOutputSlot < kArgsN));

            // Per-keyElem string window: the testExpr candidates and (on a
            // match) the newKey rewrites + newMarkedExpr live here, freed at
            // keyElem end.
            ScratchScope keScope(strArena);

            // Check for Match: the element's free argument (not in remaining
            // args — binary_search over the sorted-unique run == the former
            // std::set membership; an operator's output only) whose marker
            // form is the statement's marked form. Single-key marker map ->
            // StrReplacement[1]; replaceKeysScratch is the byte-exact twin of
            // ce::replaceKeysInString (greedy-longest, token-boundary), so each
            // testExpr is byte-identical. kBoundArg is a slice of keyElem (a
            // stable string-arena copy).
            bool matched = false;
            StrSpan kBoundArg;
            for (int32_t a = 0; a < kArgsN && !matched; ++a) {
                if (kRole == Participant::operatorElement && a != kOutputSlot) continue;
                if (kRole != Participant::operatorElement && spanListContains(kArgs, a, kArgs[a])) continue;
                if (sortedSpansContain(valRemaining, valRemN, kArgs[a])) {
                    continue;
                }
                ScratchScope testScope(strArena);
                const ScratchString testExpr = markArgScratch(strArena, keyElem, kArgs[a]);
                if (equalSpans(StrSpan(testExpr), StrSpan(markedExpr))) {
                    matched = true;
                    kBoundArg = kArgs[a];
                }
            }

            if (!matched) {
                continue;
            }

            // --- Match Found ---

            // The chain advances in place at the statement's scope. An in-place
            // feed of the induction hypothesis's chain in an unsettled tree is
            // also an eat: under isAdmitted's eat gates it records the eaten
            // slot here and opens its own induction scope, named by the
            // existing name it fills, where a copy of the advanced chain's
            // demands is filed with their wakes. The integrations stay
            // prepared here; the scope sees their constructions
            // (D-520, D-546).
            StrSpan demandScopes[2] = { validityName, StrSpan() };
            ScratchString inPlaceValidity;
            int32_t demandScopeN = 1;
            if (val.inductionHypothesis() && !mb.inductionTreeSettled(canonicalScope)) {
                const int32_t eatSlot = Codec<StatementKey>::decode(markedPk).orig;
                bool eats = gl::ScopeSyntax::inductionEatingPosition(mb.nameMap, canonicalScope) == canonicalScope
                    && mb.inductionSlotOpen(canonicalScope, eatSlot);
                assert(valKeyN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                    && "updateAdmissionMapRecursion: a hypothesis chain exceeds the key cap");
                StrSpan markedChain[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                if (eats) {
                    for (int32_t k = 0; k < valKeyN; ++k)
                        markedChain[k] = StrSpan(markArgScratch(strArena, valKeySpans[k], kBoundArg));
                    eats = !(gl::ScopeSyntax::atOrBelowInductionScope(mb.nameMap, canonicalScope)
                        && gl::ScopeSyntax::inductionChainOnPath(mb.nameMap, canonicalScope, markedChain, valKeyN));
                }
                if (eats) {
                    mb.recordInductionEat(canonicalScope, eatSlot);
                    const StrSpan names[1] = { boundArg };
                    openInductionScopeScratch(
                        mb, canonicalScope, markedChain, valKeyN, names, 1, strArena, inPlaceValidity);
                    demandScopes[demandScopeN++] = StrSpan(inPlaceValidity);
                }
            }

            mb.overallHashMemory.productsOfRecursionIds.mint(mb.nameMap.encode(boundArg));

            // 6. Construct New Admission Entry.
            // replacementMap {kBoundArg -> boundArg} as a stack
            // StrReplacement[1]; replaceKeysScratch is the byte-exact twin of
            // ce::replaceKeysInString (single key, greedy-longest, token-boundary).
            // newKey is a StrSpan run over per-element rewrites on the string
            // arena; each element is valueInterner.encode'd at the insert below.
            StrReplacement replPair[1];
            replPair[0].key = kBoundArg;
            replPair[0].value = boundArg;

            // Match-level gen-tier window: the newKey / newRemaining span arrays.
            ScratchScope matchGenScope(genArena);
            StrSpan* newKeySpans = (valKeyN == 0) ? nullptr
                : allocScratchArray<StrSpan>(genArena, valKeyN);
            for (int32_t k = 0; k < valKeyN; ++k)
                newKeySpans[k] = StrSpan(
                    replaceKeysScratch(strArena, valKeySpans[k], replPair, 1));
            const int32_t newKeyN = valKeyN;

            // newRemainingArgs = distinct(valRemaining ∪ {boundArg}) as a
            // sorted StrSpan run on the byte-bump gen-scratch tier (the
            // createAuxyImplication untouchables recipe, row 41). Spans alias the
            // valRemaining string-arena copies + boundArg (a canonical copy on
            // the function-level string frame), both alive to the match's end and
            // disjoint from the value interner minted below (I-3). Membership rides
            // std::binary_search(compareSpans); the sorted-encode is a direct
            // in-order valueInterner.encode loop at the insert site below,
            // byte-identical to the former std::set encodeValueSetSorted (the
            // run is sorted-unique).
            const int32_t newRemCap = valRemN + 1;
            StrSpan* newRemaining = allocScratchArray<StrSpan>(genArena, newRemCap);
            int32_t newRemainingN = 0;
            for (int32_t r = 0; r < valRemN; ++r)
                insertSortedUniqueSpan(newRemaining, newRemainingN, newRemCap, valRemaining[r],
                    "updateAdmissionMapRecursion: remaining args exceed cap");
            insertSortedUniqueSpan(newRemaining, newRemainingN, newRemCap, boundArg,
                "updateAdmissionMapRecursion: remaining args exceed cap");

            // An in-place eat of the induction hypothesis: the advanced chain's
            // premises with only fixed arguments are the candidates for the
            // hypothesis's missing expressions in the eat's own scope, which
            // publishes nothing. Both strong forms share every premise but
            // their atomic bound premise, so the block's first hypothesis rule
            // is the source (D-575).
            if (demandScopeN == 2) {
                forEachBoundHypothesisDemand(mb, newKeySpans, newKeyN, newRemaining, newRemainingN, [&](StrSpan element) {
                    fileHypothesisOrDemand(mb, element, demandScopes[1], mb.recursionAuxyImplId);
                });
            }

            // 7. Validate New Key Candidates. A derived key is the demand for
            // the one argument a participant still lacks (binary_search over
            // the sorted StrSpan run == the former std::set membership): an
            // operator whose output is outside the new remaining args while
            // every other argument is inside; a compound element (the
            // participantOf classes above) with exactly one distinct argument
            // outside.
            for (int32_t nkIx = 0; nkIx < newKeyN; ++nkIx) {
                const StrSpan newKeyElem = newKeySpans[nkIx];

                // A config-backed compound premise that is not an operator,
                // relations included and in either polarity, left with every
                // argument bound is one concrete statement: its integration is
                // prepared for exactly that instance, as updateAdmissionMap
                // prepares a fully bound premise of a recursion-owned rule at
                // install (I-294). The
                // arriving element and a premise already known at the scope or
                // an ancestor need none; a negated premise's reductio waits for
                // the chain's positive premises (prepareHypothesisPremise).
                if (nkIx != keIx) {
                    const StrSpan boundCore = extractExpressionSpan(newKeyElem);
                    const bool boundOperator = definitions.staticImage().isOperator(boundCore);
                    const StaticLogicalEntity* boundEntity =
                        (boundOperator || boundCore.len == 0) ? nullptr : definitions.staticImage().compiledEntity(boundCore);
                    if (boundEntity != nullptr
                        && boundEntity->category != EntityCategory::Atomic
                        && definitions.staticImage().coreConfig(boundCore) != nullptr) {
                        if (fullyBoundElement(newKeyElem, newRemaining, newRemainingN)) {
                            const NameId boundId = mb.nameMap.lookup(newKeyElem);
                            if (boundId == 0
                                || !gl::StatementKnowledge::ancestorKnown(mb, boundId, canonicalScope, true)) {
                                RT_SCOPE_HERE("UAMR_PREPARE_BOUND_INTEGRATION");
                                integrationProcessor.prepareHypothesisPremiseNoDrain(newKeyElem, newKeySpans, newKeyN,
                                    newRemaining, newRemainingN, mb, validityName);
                            }
                            continue;
                        }
                    }
                }

                const Participant nRole = participantOf(newKeyElem);
                if (nRole == Participant::none) {
                    continue;
                }

                StrSpan newKArgs[ExecutionParameters::MAX_ARITY];
                const int32_t newKArgsN = getArgsSpans(newKeyElem, newKArgs,
                                                       ExecutionParameters::MAX_ARITY);
                const auto inNewRemaining = [&](const StrSpan& arg) -> bool {
                    return sortedSpansContain(newRemaining, newRemainingN, arg);
                };
                StrSpan newBoundArg;
                bool demanded = false;
                if (nRole == Participant::operatorElement) {
                    const int32_t newOutIdx = outputSlotOf(newKeyElem);
                    assert(newOutIdx >= 0 && newOutIdx < newKArgsN);
                    newBoundArg = newKArgs[newOutIdx];
                    demanded = !inNewRemaining(newBoundArg);
                    for (int32_t i = 0; i < newKArgsN && demanded; ++i)
                        if (i != newOutIdx && !inNewRemaining(newKArgs[i])) demanded = false;
                } else {
                    int32_t freeN = 0;
                    for (int32_t a = 0; a < newKArgsN; ++a) {
                        if (spanListContains(newKArgs, a, newKArgs[a]) || inNewRemaining(newKArgs[a])) continue;
                        if (freeN == 0) newBoundArg = newKArgs[a];
                        ++freeN;
                    }
                    demanded = freeN == 1;
                }

                if (!demanded) {
                    continue;
                }

                // 8. Insert New Rule. Single-key marker map -> StrReplacement[1]
                // (replaceKeysScratch byte-exact twin of ce::replaceKeysInString).
                const ScratchString newMarkedExpr = markArgScratch(strArena, newKeyElem, newBoundArg);

                // depth/sec/flag come from the matched snapshot record 'val'
                // (read-side, stays). The two SEQUENCED mints stay ORDERED:
                // encodeValueVector(newKey) FIRST, then the sorted-unique
                // newRemaining — a direct in-order valueInterner.encode loop is
                // encodeValueSpanSetSorted's byte-identical twin (no scratch
                // dedup set), and no owning value object is built.
                const ArenaOffset bMark = genArena.cursor();
                const int32_t bKeyCount = newKeyN;
                int32_t* bKeyIds = (bKeyCount > 0)
                    ? allocScratchArray<int32_t>(genArena, bKeyCount)
                    : nullptr;
                for (int32_t j = 0; j < bKeyCount; ++j)
                    bKeyIds[j] = mb.valueInterner.encode(newKeySpans[j]);
                int32_t* bRemIds = (newRemainingN > 0)
                    ? allocScratchArray<int32_t>(genArena, newRemainingN)
                    : nullptr;
                for (int32_t j = 0; j < newRemainingN; ++j)
                    bRemIds[j] = mb.valueInterner.encode(newRemaining[j]);

                // The demand at the statement's scope first, then its copy in
                // the in-place eat's scope. Carry ownership bits (0/1) if set,
                // else mark bit 2 (`kAdmissionRecursionStatusFlag`) since the
                // parent `markedPk` already passed `admissionKeyHasRecursionStatus`;
                // the goal back tracking bit 3 is carried either way.
                const uint8_t derivedFlags = val.isRecursionOwned()
                    ? val.flagByte()
                    : static_cast<uint8_t>(val.flagByte() | kAdmissionRecursionStatusFlag);
                for (int32_t d = 0; d < demandScopeN; ++d) {
                    const int64_t newMarkedPk = mintTemplateKey(mb.templateInterner,
                        mb.nameMap, StrSpan(newMarkedExpr), demandScopes[d]);
                    insertAdmissionBlobAndTrack(mb, newMarkedPk, val.depth(), val.sec(), derivedFlags,
                        bKeyIds, bKeyCount, bRemIds, newRemainingN, genArena);
                }
                genArena.popTo(bMark);

                // Integration demand for the derived key
                // (D-413): the induction
                // chain needs its one missing argument constructed, not only
                // admitted, so the marker form's integration is prepared as
                // updateAdmissionMap's marker branch prepares it at install.
                // It runs after the entry and its status exist, so a statement
                // the preparation deposits finds the key. Positive elements
                // only: nothing is prepared for a negated marker form, a
                // demand text that opens no reductio
                // (D-1115). A compound
                // operator's value that a statement known at the scope or an
                // ancestor already names, that is a held part inside the
                // definition of a computed compound
                // (D-1045), or that a
                // law parked under this key offers, starts no construction;
                // the derived entry above stays, and the wakes below run for
                // every derived demand
                // (D-1041).
                if (newKeyElem.ptr[0] != '!') {
                    RT_SCOPE_HERE("UAMR_PREPARE_INTEGRATION");
                    if (integrationProcessor.markedCompoundPremiseConstruction(mb, StrSpan(newMarkedExpr), validityName)
                        == IntegrationProcessor::MarkedPremiseConstruction::needed)
                        integrationProcessor.prepareIntegrationNoDrain(StrSpan(newMarkedExpr), newRemaining, newRemainingN,
                            mb, validityName, StrSpan());
                }

                // Each demand wakes the sources parked for it, at its scope or
                // an ancestor.
                for (int32_t d = 0; d < demandScopeN; ++d) {
                    rejectedSourceReplay.revisitRejected2(StrSpan(newMarkedExpr), mb, demandScopes[d]);
                }
            }
        }
    }
    genArena.popTo(admSnapMark);
    };

    // 3. The door: an operator statement is tried with its output marked; a
    // compound statement with every distinct argument marked, since its
    // demand marks the one argument its premise lacks, wherever it stands.
    // Each matching template is walked inline with that argument's slot;
    // unmatched probes write nothing (pure lookup).
    if (selectedKey == 0) {
        const bool arrivingOperator = arriving == Participant::operatorElement;
        const int32_t outputSlot = arrivingOperator ? outputSlotOf(expression) : -1;
        assert(!arrivingOperator || (outputSlot >= 0 && outputSlot < argN));
        ScratchArena& arena = workerGenScratch();
        for (int32_t probe = 0; probe < argN; ++probe) {
            if (arrivingOperator && probe != outputSlot) continue;
            if (!arrivingOperator && spanListContains(argSpans, probe, argSpans[probe])) continue;
            ScratchScope probeStrings(strArena);
            const ScratchString probeOriginal = markArgScratch(strArena, expression, argSpans[probe]);
            const ScratchString probeMarked = canonicalTemplates.canonicalAdmissionText(mb, StrSpan(probeOriginal), canonicalScope, strArena);
            ScratchScope frame(arena);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matches(&arena, &dirty);
            canonicalTemplates.matchingCanonicalTemplates(mb, mb.overallHashMemory.admissionMap, mb.lbMemory.canonicalUses.algebraMatches,
                StrSpan(probeMarked), canonicalScope, canonicalScope, matches, arena);
            for (int32_t i = 0; i < matches.size(); ++i)
                walkMatchedKey(matches[i], probe);
        }
        return;
    }

    walkMatchedKey(selectedKey, boundSlot);
}

/// @brief Register integration-side admission triggers and wakeup checks for one implication element.
        ///
        /// @param impl         The implication-chain elements (premise order,
        ///                     head last); cap `MAX_ADMISSION_KEY_ELEMENTS + 1`.
        /// @param implN        Number of chain elements in @p impl.
        /// @param expr         The candidate expression.
        /// @param localMemory  HashMemory to register the trigger / admission keys.
        /// @param validityName Validity scope.
        /// @param mb           Owning LB.
        /// @return (void)
        /// @see mintTemplateKey, revisitRejectedIntegration2.
void AdmissionMemory::makeAdmissionKeys(const StrSpan* impl, int32_t implN,
    StrSpan expr,
    HashMemory& localMemory,
    StrSpan validityName,
    Memory& mb) {
    // 1. Check expression arguments. Args are zero-copy slices of `expr`
    //    (a caller-stable buffer) — no owning vector.
    //    Must have at least one "repl_" and all others must be "u_", "repl_", or "marker".
    StrSpan exprArgs[ExecutionParameters::MAX_ARITY];
    const int32_t exprArgsN = getArgsSpans(expr, exprArgs,
                                           ExecutionParameters::MAX_ARITY);
    bool hasRepl = false;

    for (int32_t i = 0; i < exprArgsN; ++i) {
        const StrSpan arg = exprArgs[i];
        if (startsWithSpan(arg, "repl_", 5)) hasRepl = true;
        else if (!startsWithSpan(arg, "u_", 2) && !equalSpans(arg, StrSpan("marker", 6))) return;
    }

    if (!hasRepl) {
        return;
    }

    {
        const int64_t triggerKey = mintTemplateKey(mb.templateInterner, mb.nameMap, expr, validityName);
        localMemory.triggersForAdmissionSetIntegration.mint(triggerKey);
    }

    // 2. Validate Head vs Expression
    if (implN == 0) return;
    const StrSpan head = impl[implN - 1];

    // A. Check Core Expression Match — compare the two extract spans directly.
    if (!equalSpans(extractExpressionUniversalSpan(head),
                    extractExpressionUniversalSpan(expr))) {
        return;
    }

    // B. Check Negation Status Match
    //    Assuming canonical form where negation always puts '!' at the start
    bool headIsNegated = (head.len > 0 && head.ptr[0] == '!');
    bool exprIsNegated = (expr.len > 0 && expr.ptr[0] == '!');

    if (headIsNegated != exprIsNegated) {
        return;
    }

    // C. Check Arguments and 1:1 "u_" relation. Head args are slices of `head`
    //    (a caller-stable buffer).
    StrSpan headArgs[ExecutionParameters::MAX_ARITY];
    const int32_t headArgsN = getArgsSpans(head, headArgs,
                                           ExecutionParameters::MAX_ARITY);
    assert(headArgsN == exprArgsN);

    // The former std::map<std::string,std::string> rename map becomes a
    // StrReplacement stack run built directly in head-arg order, keys/values
    // spans into head/expression. On a REPEATED head arg the map's
    // last-write-wins is reproduced by overwriting the matching pair's value.
    // The pair ORDER is not observable — replaceKeysScratch is greedy-longest
    // token-boundary, order-independent — so this first-seen order is
    // byte-identical to the former sorted-map iteration.
    StrReplacement replPairs[ExecutionParameters::MAX_KEY_SLOTS];
    int32_t replPairsN = 0;
    for (int32_t i = 0; i < headArgsN; ++i) {
        const StrSpan hArg = headArgs[i];
        const StrSpan eArg = exprArgs[i];

        const bool hIsU = startsWithSpan(hArg, "u_", 2);
        const bool eIsU = startsWithSpan(eArg, "u_", 2);

        // "Important: head and expression must have all 'u_' args in the same position."
        if (hIsU || eIsU) {
            if (!equalSpans(hArg, eArg)) {
                return; // Violation of 1:1 relation
            }
        }
        else {
            // Map non-u head arg to expression arg, last-write-wins on a repeat.
            int32_t slot = -1;
            for (int32_t p = 0; p < replPairsN; ++p)
                if (equalSpans(replPairs[p].key, hArg)) { slot = p; break; }
            if (slot >= 0) {
                replPairs[slot].value = eArg;
            }
            else {
                assert(replPairsN < ExecutionParameters::MAX_KEY_SLOTS
                    && "makeAdmissionKeys: rename pair count exceeds cap");
                replPairs[replPairsN].key = hArg;
                replPairs[replPairsN].value = eArg;
                ++replPairsN;
            }
        }
    }

    // 3. Apply Mapping to Implication Body (Head excluded). mappedElement and
    //    admissionKey are fresh bytes on the per-slot string-scratch arena
    //    (replaceKeysScratch is the byte-exact twin of ce::replaceKeysInString),
    //    framed per element by elemScope. The interner mints below touch
    //    templateInterner / NameMap / originInterner — never this arena — so the
    //    held spans stay valid across the door calls (I-3).
    ScratchArena& strArena = workerStringScratch();
    for (int32_t i = 0; i + 1 < implN; ++i) {
        ScratchScope elemScope(strArena);
        const ScratchString mappedElement =
            replaceKeysScratch(strArena, impl[i], replPairs, replPairsN);

        // Analyze args of the mapped element — slices of mappedElement.
        StrSpan outArgs[ExecutionParameters::MAX_ARITY];
        const int32_t outArgsN = getArgsSpans(StrSpan(mappedElement), outArgs,
                                              ExecutionParameters::MAX_ARITY);
        int markerCount = 0;
        bool argsValid = true;

        for (int32_t a = 0; a < outArgsN; ++a) {
            const StrSpan arg = outArgs[a];
            if (equalSpans(arg, StrSpan("marker", 6))) ++markerCount;
            else if (!startsWithSpan(arg, "repl_", 5) && !startsWithSpan(arg, "u_", 2)) {
                argsValid = false;
                break;
            }
        }

        // Admission Condition: Exactly one "marker" and valid args
        if (argsValid && markerCount == 1) {
            const ScratchString admissionKey = gl::DefinitionExpansion::removeUPrefixScratch(
                strArena, StrSpan(mappedElement));
            {
                const int64_t setKey = mintTemplateKey(mb.templateInterner, mb.nameMap,
                                                       StrSpan(admissionKey), validityName);
                localMemory.admissionSetIntegration.mint(setKey);
            }

            // New admission-set-integration key — revive any prior
            // integration-side rejection keyed at this marker form
            // (`mb.overallHashMemory.rejectedMapIntegration`).
            rejectedSourceReplay.revisitRejectedIntegration2(StrSpan(admissionKey), mb, validityName);
        }
    }
}

/// @brief Check whether a marked integration constituent is admitted through
///        Route 4 (`admissionSetIntegration`), blocking duplicate mints of
///        already-settled uniquely-definable objects.
///
/// @details
/// Returns `false` when `mb.overallHashMemory.admissionSetIntegration` is empty
/// or contains no class-aware match for `(marker, validityName)` at exact scope
/// (using `scopeHint` when non-zero). Entries remain in
/// `admissionSetIntegration` (`I-22`), so when the matched marker is a
/// positive compound (`AdmissionPolicy::isPositiveCompoundCore`) carrying
/// `"marker"` at a configured `uniquely_definable` slot
/// (`MarkedPremiseGroups::markerAtUniquelyDefinable`), this helper extracts all
/// non-`"marker"` arguments; if none is empty or prefixed with `"repl_"` or
/// `"u_"`, it sorts and deduplicates them and returns `false` once
/// `IntegrationProcessor::knownVersionSettlesMarkedPremise` confirms a known
/// statement at `validityName` or an ancestor already names the object.
/// Atomic predicates, non-uniquely-definable predicates, and `"repl_"` / `"u_"`
/// templates pass through unchanged.
///
/// @param mb           Owning logical block.
/// @param marker       Marked integration constituent (bare names, single `marker`).
/// @param validityName Target validity scope spelling (registered in `mb.nameMap`).
/// @param scopeHint    Optional pre-resolved `NameId` of @p validityName (0 to look up).
/// @return True iff Route 4 admits @p marker at @p validityName.
/// @invariant Pure read on admission state (`I-22`); allocates nothing on the
///            heap; synchronizes only derived canonical template indexes.
/// @see MarkedPremiseGroups::markerAtUniquelyDefinable,
///      IntegrationProcessor::knownVersionSettlesMarkedPremise,
///      slotConstituentRoute, DisintegrationProcessor::disintegrateExpr2,
///      RejectedSourceReplay::hasPotentialParkedDemand,
///      RejectedSourceReplay::queueParkedExistence.
bool AdmissionMemory::admissionSetIntegrationAdmits(Memory& mb, StrSpan marker,
        StrSpan validityName, NameId scopeHint) {
    assert((scopeHint == 0 || scopeHint == mb.nameMap.lookup(validityName))
        && "admissionSetIntegrationAdmits: scopeHint must match validityName");
    if (mb.overallHashMemory.admissionSetIntegration.empty()) return false;
    if (!canonicalTemplates.canonicalTemplatePresent(
            mb, mb.overallHashMemory.admissionSetIntegration,
            mb.lbMemory.canonicalUses.integrationSetMatches, marker, validityName, scopeHint)) {
        return false;
    }
    if (admissionPolicy.isPositiveCompoundCore(marker)
            && MarkedPremiseGroups::markerAtUniquelyDefinable(definitions, marker)) {
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argN = getArgsSpans(marker, args, ExecutionParameters::MAX_ARITY);
        assert(argN > 0
            && "admissionSetIntegrationAdmits: uniquely definable marker expression has arguments");
        StrSpan fixedSorted[ExecutionParameters::MAX_ARITY];
        int32_t fixedN = 0;
        bool concreteArgs = true;
        const StrSpan markerSpan("marker", 6);
        for (int32_t a = 0; a < argN; ++a) {
            if (equalSpans(args[a], markerSpan)) continue;
            if (args[a].empty() || startsWithSpan(args[a], "repl_", 5)
                || startsWithSpan(args[a], "u_", 2)) {
                concreteArgs = false;
                break;
            }
            insertSortedUniqueSpan(fixedSorted, fixedN, ExecutionParameters::MAX_ARITY, args[a],
                "admissionSetIntegrationAdmits: fixed arg overflow");
        }
        if (concreteArgs) {
            if (integrationProcessor.knownVersionSettlesMarkedPremise(
                    marker, fixedSorted, fixedN, mb, validityName)) {
                return false;
            }
        }
    }
    return true;
}

/// @brief Forwarder draining @p q through `IntegrationProcessor::drainWorkQueue`.
/// @details Enables `HashRuleInstaller` and `AdmissionMemory` Tier-4 entry points to drain `LogicalBlockWorkQueue` instances without direct `StatementMemory` visibility.
/// @param q Active work queue bound to the calling worker slot.
/// @return Nothing.
/// @invariant `activeWorkQueueSlot() == &q` on entry and `q.empty()` on return.
/// @see IntegrationProcessor::drainWorkQueue, StatementMemory::drainWorkQueue.
void AdmissionMemory::drainWorkQueue(LogicalBlockWorkQueue& q) {
    integrationProcessor.drainWorkQueue(q);
}
}
