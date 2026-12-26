/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../compiler/definition_expansion.hpp"
#include "../compiler/compact_expression_syntax.hpp"
#include "demand_built_rules.hpp"
#include "../memory_infra/witness_names.hpp"
#include "or_implication_processor.hpp"
namespace gl {
/// @brief Whether @p expressionText is a symmetric compiled OR compact expression.
///
/// @details Tests both `CompactExpressionSyntax::isOrCompactSpan` and that the
/// compiled entity carries a non-zero `symmetricDigitSlots[0]`.
///
/// @param expressionText Candidate OR expression text span.
/// @return `true` iff @p expressionText denotes a symmetric compiled OR compact.
/// @invariant Pure read; zero allocation and zero minting.
/// @see retireDuplicateOrSources, prepareOrImplicationMatches.
bool OrImplicationProcessor::isSymmetricOrExpression(StrSpan expressionText) const {
    const StaticLogicalEntity* compiledEntity =
        definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(expressionText));
    return gl::CompactExpressionSyntax::isOrCompactSpan(expressionText)
        && compiledEntity != nullptr && compiledEntity->symmetricDigitSlots[0] != 0;
}

/// @brief Validate source existence, scope activity, and optional `and`-leaf flag before evaluation.
///
/// @details Executes the shared gating preamble for `selectOrImplication` and
/// `evaluateConjunctionRefutations`: checks `mb.orImplications.find(sourceKey)`,
/// optional `OrImplications::HasAndLeaf` requirement, ignored lookup scope,
/// refuted `_ordis_` branch ancestor, ancestor-scope assertion, and ignored
/// source scope. Writes the copied `OrImplicationSource` into @p sourceOut when
/// all gates pass.
///
/// @param memoryBlock    Owning resident logic block.
/// @param sourceKey      Active original OR and source scope packed key.
/// @param lookupScopeId  Candidate effective scope at or below the source scope.
/// @param requireAndLeaf When `true`, requires `OrImplications::HasAndLeaf` on the source.
/// @param sourceOut      Receives the source record copy on success.
/// @return `true` iff evaluation may proceed at @p lookupScopeId.
/// @invariant Pure read except `refutedOrBranchAtOrAbove` staging; zero heap allocation.
/// @see selectOrImplication, evaluateConjunctionRefutations.
bool OrImplicationProcessor::canEvaluateOrSourceAt(
    Memory& memoryBlock, int64_t sourceKey, NameId lookupScopeId,
    bool requireAndLeaf, OrImplicationSource& sourceOut) const {
    const OrImplicationSource* found = memoryBlock.orImplications.find(sourceKey);
    if (found == nullptr) return false;
    if (requireAndLeaf && (found->flags & OrImplications::HasAndLeaf) == 0) return false;
    if (memoryBlock.phase3IgnoresScope(lookupScopeId)) return false;
    if (caseProcessor.refutedOrBranchAtOrAbove(lookupScopeId, memoryBlock) != 0) return false;
    const NameId sourceScopeId = packedStatementScope(sourceKey);
    assert(sourceScopeId == lookupScopeId
        || memoryBlock.nameMap.isStrictAncestor(sourceScopeId, lookupScopeId));
    if (memoryBlock.phase3IgnoresScope(sourceScopeId)) return false;
    sourceOut = *found;
    return true;
}

/// @brief Resolve the canonical `NameId` cached for an OR source at @p lookupScopeId.
///
/// @details Looks up leaf view zero of @p sourceKey at @p lookupScopeId, binds
/// the source views lazily on a miss, asserts the view and settled cache entry
/// are valid, and returns the entry's canonical `NameId`.
///
/// @param memoryBlock   Owning resident logic block.
/// @param matchIndex    Block OR-implication matching index.
/// @param sourceKey     Active original OR and source scope packed key.
/// @param lookupScopeId Effective scope at or below the source scope.
/// @return Settled canonical `NameId` of @p sourceKey at @p lookupScopeId.
/// @invariant Zero heap allocation; loud assertion if view binding or cache lookup fails.
/// @see selectOrImplication, evaluateConjunctionRefutations, bindOrSourceViews.
NameId OrImplicationProcessor::resolveOrSourceCanonicalId(
    Memory& memoryBlock, OrImplicationMatchIndex& matchIndex,
    int64_t sourceKey, NameId lookupScopeId) {
    const int32_t* sourceView = matchIndex.viewIds.find(
        OrViewIdentity::sourceLeaf(sourceKey, lookupScopeId, 0));
    if (sourceView == nullptr || *sourceView < 0) {
        bindOrSourceViews(memoryBlock, matchIndex, sourceKey, lookupScopeId);
        sourceView = matchIndex.viewIds.find(
            OrViewIdentity::sourceLeaf(sourceKey, lookupScopeId, 0));
    }
    assert(sourceView != nullptr && *sourceView >= 0);
    const OrCanonicalCache* cachedSource =
        matchIndex.caches().find(matchIndex.views[*sourceView].cacheKey);
    assert(cachedSource != nullptr && cachedSource->dirty == 0 && cachedSource->templateId != 0);
    return cachedSource->canonicalId;
}

/// @brief Collect all live fact-carrier owners posted on one OR canonical entry.
///
/// @details Iterates `OrPostingKind::CacheUsers` for @p entryKey, asserts every
/// user slot is live, appends each fact user's owner key to @p carriersOut, and
/// asserts that the collected count equals @p expectedCarrierCount (positive).
///
/// @param matchIndex           Block OR-implication matching index.
/// @param entryKey             Canonical cache entry key with fact postings.
/// @param expectedCarrierCount Expected positive fact-carrier count stored on the entry.
/// @param carriersOut          Output vector receiving collected fact owner keys.
/// @return Nothing.
/// @invariant Read-only on @p matchIndex; zero heap allocation.
/// @see orEntryRepresentative, selectOrFactRefuter.
void OrImplicationProcessor::collectEntryFactCarriers(
    const OrImplicationMatchIndex& matchIndex, int64_t entryKey,
    int32_t expectedCarrierCount, PagedVector<int64_t>& carriersOut) {
    matchIndex.postings().forEach(orPostingKey(OrPostingKind::CacheUsers, entryKey),
        [&](int64_t rawUserId) {
            const OrIndexedView userView = matchIndex.views[static_cast<int32_t>(rawUserId)];
            assert(userView.live);
            if (userView.identity.isFact()) carriersOut.push_back(userView.identity.owner);
        });
    assert(carriersOut.size() == expectedCarrierCount && expectedCarrierCount > 0
        && "collectEntryFactCarriers: the entry's carriers are its fact users");
}

/// @brief Copy every source literal leaf text onto @p stringArena and record borrowed spans.
///
/// @details Iterates `0..sourceRecord.leafCount - 1`, copies each leaf literal
/// from `memoryBlock.nameMap` into @p leafCopiesOut on @p stringArena, and
/// populates @p leafSpansOut pointing at those owned scratch copies so later
/// `NameMap` mints cannot dangle them (`I-3`).
///
/// @param memoryBlock   Owning resident logic block holding `orImplications` and `nameMap`.
/// @param sourceRecord  Source record supplying `leafStart` and `leafCount`.
/// @param stringArena   String-tier scratch arena owning the copied leaf strings.
/// @param leafCopiesOut Caller buffer holding at least `sourceRecord.leafCount` `ScratchString` slots.
/// @param leafSpansOut  Caller buffer holding at least `sourceRecord.leafCount` `StrSpan` slots.
/// @return Nothing.
/// @invariant Non-minting, zero heap allocation.
/// @see prepareOrImplicationMatches, evaluateConjunctionRefutations, bindOrSourceViews.
void OrImplicationProcessor::copySourceLeafSpansToScratch(
    const Memory& memoryBlock, const OrImplicationSource& sourceRecord,
    ScratchArena& stringArena, ScratchString* leafCopiesOut, StrSpan* leafSpansOut) {
    for (int32_t leafIndex = 0; leafIndex < sourceRecord.leafCount; ++leafIndex) {
        leafCopiesOut[leafIndex] = copyNameIdToScratch(
            memoryBlock,
            memoryBlock.orImplications.leaves[sourceRecord.leafStart + leafIndex].literalId,
            stringArena);
        leafSpansOut[leafIndex] = StrSpan(leafCopiesOut[leafIndex]);
    }
}

/// @brief Populate sorted non-negative OR source levels and optional canonical watch bridge.
///
/// @details Inserts all non-negative levels from @p sourceRecord into
/// @p levelsOut (capacity `256`), and when @p canonicalSourceId differs from
/// @p sourceOriginalId invokes `WatchProcessor::canonicalWatchFormAt` at
/// @p lookupScopeId to populate @p sourceBridgeOut and extend @p levelsOut.
///
/// @param memoryBlock         Owning resident logic block.
/// @param sourceRecord        OR source record supplying stored level indices.
/// @param sourceOriginalId    Original un-rewritten OR `NameId`.
/// @param canonicalSourceId   Canonical OR `NameId` at @p lookupScopeId.
/// @param lookupScopeId       Effective scope at or below the source scope.
/// @param stringArena         String-tier scratch arena receiving bridge text.
/// @param sourceBridgeOut     Receives watch-bridge details when rewritten.
/// @param levelsOut           Caller-owned ascending level buffer (capacity `256`).
/// @param levelCountOut       Reset to `0` and populated with collected levels.
/// @param assertBridgeChanged When `true`, asserts `sourceBridgeOut.changed`.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts bridge canonical text matches @p canonicalSourceId.
/// @see materializeOrImplication, evaluateConjunctionRefutations.
void OrImplicationProcessor::collectOrSourceLevelsAndBridge(
    Memory& memoryBlock, const OrImplicationSource& sourceRecord,
    NameId sourceOriginalId, NameId canonicalSourceId, NameId lookupScopeId,
    ScratchArena& stringArena, WatchBridge& sourceBridgeOut,
    int* levelsOut, int32_t& levelCountOut, bool assertBridgeChanged) {
    levelCountOut = 0;
    for (int32_t levelIndex = 0; levelIndex < sourceRecord.levelCount; ++levelIndex) {
        const int levelValue =
            memoryBlock.orImplications.levels[sourceRecord.levelStart + levelIndex];
        if (levelValue >= 0) {
            levelCountOut = insertLevelSorted(levelsOut, levelCountOut, levelValue, 256);
        }
    }
    if (canonicalSourceId != sourceOriginalId) {
        watchProcessor.canonicalWatchFormAt(memoryBlock, sourceOriginalId, lookupScopeId,
            stringArena, sourceBridgeOut, levelsOut, levelCountOut, 256);
        assert((!assertBridgeChanged || sourceBridgeOut.changed)
            && memoryBlock.nameMap.lookup(sourceBridgeOut.text) == canonicalSourceId
            && "collectOrSourceLevelsAndBridge: source bridge disagrees with canonical cache");
    }
}

/// @brief Rewrite a refuter fact's watch twin if needed and optionally merge its levels.
///
/// @details Loads the level run for @p refuterChoice.owner, invokes
/// `canonicalWatchFormAt` and `writeWatchTwinCanonical` whenever
/// `refuterChoice.canonical` differs from the owner's original `NameId`, and
/// inserts all non-negative levels into @p levelsOut when @p contributeLevels
/// is `true`.
///
/// @param memoryBlock      Owning resident logic block.
/// @param refuterChoice    Selected fact refuter entry.
/// @param contributeLevels When `true`, merges non-negative fact levels into @p levelsOut.
/// @param stringArena      String-tier scratch arena for watch-bridge rewriting.
/// @param levelsOut        Caller-owned ascending level buffer (capacity `256`).
/// @param levelCountOut    Current level count updated in place when @p contributeLevels is `true`.
/// @return `true` iff the fact required canonical watch-bridge rewriting.
/// @invariant Zero heap allocation; asserts non-zero level row and matching canonical lookup.
/// @see materializeOrImplication, evaluateConjunctionRefutations.
bool OrImplicationProcessor::mergeFactRefuterLevelsAndRewriteTwin(
    Memory& memoryBlock, const OrImplicationRefuter& refuterChoice,
    bool contributeLevels, ScratchArena& stringArena,
    int* levelsOut, int32_t& levelCountOut) {
    int factLevels[256];
    const int32_t levelRowId = memoryBlock.intStatementLevelsMap.lookup(refuterChoice.owner);
    assert(levelRowId != 0);
    int32_t factLevelCount = coldIntRunAt(
        memoryBlock.intStatementLevelsMap, levelRowId, factLevels, 256);
    const NameId factOriginalId = packedStatementOriginal(refuterChoice.owner);
    const bool rewritten = refuterChoice.canonical != factOriginalId;
    if (rewritten) {
        WatchBridge factBridge;
        watchProcessor.canonicalWatchFormAt(memoryBlock, factOriginalId,
            refuterChoice.scope, stringArena, factBridge, factLevels, factLevelCount, 256, true);
        assert(memoryBlock.nameMap.lookup(factBridge.text) == refuterChoice.canonical);
        watchProcessor.writeWatchTwinCanonical(memoryBlock, factOriginalId,
            packedStatementScope(refuterChoice.owner), refuterChoice.scope, true);
    }
    if (contributeLevels) {
        for (int32_t levelIndex = 0; levelIndex < factLevelCount; ++levelIndex) {
            if (factLevels[levelIndex] >= 0) {
                levelCountOut = insertLevelSorted(
                    levelsOut, levelCountOut, factLevels[levelIndex], 256);
            }
        }
    }
    return rewritten;
}

/// @brief Ship origin history for a known expression at @p targetScopeId with zoom-in if inherited.
///
/// @details Walks upward from @p targetScopeId until `intKnownStatements`
/// contains @p expressionId, copies that owning scope's origin rows to mail-out,
/// and when the owning scope is a strict ancestor records a `OriginTag::zoomIn`
/// row at @p targetScopeId (if absent) and copies it to mail-out as well.
///
/// @param memoryBlock      Owning resident logic block.
/// @param expressionId     Known expression `NameId`.
/// @param targetScopeId    Scope where the expression must be history-visible.
/// @param stringArena      String-tier scratch arena for owned text copies.
/// @param originHistoryCap Active maximum origins retention cap.
/// @return Nothing.
/// @invariant Non-minting on `nameMap`; zero heap allocation.
/// @see materializeOrImplication, evaluateConjunctionRefutations.
void OrImplicationProcessor::copyKnownOriginVisibleAtScope(
    Memory& memoryBlock, NameId expressionId, NameId targetScopeId,
    ScratchArena& stringArena, int originHistoryCap) {
    NameId knownScopeId = targetScopeId;
    while (memoryBlock.intKnownStatements.find(StatementKey{expressionId, knownScopeId}) == nullptr) {
        assert(knownScopeId != NameMap::MAIN_ID);
        knownScopeId = memoryBlock.nameMap.parentOf(knownScopeId);
        assert(knownScopeId != 0);
    }
    const ScratchString expressionText = copyNameIdToScratch(memoryBlock, expressionId, stringArena);
    const ScratchString knownScopeText = copyNameIdToScratch(memoryBlock, knownScopeId, stringArena);
    proofHistory.copyOriginRowsToMailOut(memoryBlock, StrSpan(expressionText),
        StrSpan(knownScopeText), originHistoryCap);
    if (knownScopeId != targetScopeId) {
        const ScratchString targetScopeText =
            copyNameIdToScratch(memoryBlock, targetScopeId, stringArena);
        const OriginDep zoomDependency{StrSpan(expressionText), StrSpan(knownScopeText)};
        if (!proofHistory.originRowExists(memoryBlock, StrSpan(expressionText), StrSpan(targetScopeText))) {
            addOriginEncoded(memoryBlock.exprOriginMap, memoryBlock.originInterner,
                StrSpan(expressionText), StrSpan(targetScopeText), OriginTag::zoomIn,
                &zoomDependency, 1, originHistoryCap);
        }
        proofHistory.copyOriginRowsToMailOut(memoryBlock, StrSpan(expressionText),
            StrSpan(targetScopeText), originHistoryCap);
    }
}

/// @brief Copy original OR source history to mail-out and emit an `equality1` bridge when rewritten.
///
/// @details Always copies origin rows for `(originalSourceText, originalSourceValidity)`
/// to mail-out. When @p canonicalSourceId differs from @p sourceOriginalId,
/// inserts an `OriginTag::equality1` row referencing the original source plus
/// every justifier in @p sourceBridge (if absent) and copies the rewritten
/// source's origin rows to mail-out.
///
/// @param memoryBlock             Owning resident logic block.
/// @param originalSourceText      Original un-rewritten OR text span.
/// @param originalSourceValidity  Original OR scope text span.
/// @param sourceOriginalId        Original OR `NameId`.
/// @param canonicalSourceId       Canonical OR `NameId` at the proof scope.
/// @param canonicalSourceText     Canonical OR text span.
/// @param canonicalSourceValidity Canonical OR proof-scope text span.
/// @param sourceBridge            Equality justifiers from `collectOrSourceLevelsAndBridge`.
/// @param originHistoryCap        Active maximum origins retention cap.
/// @return Nothing.
/// @invariant Zero heap allocation; preserves existing origin rows (`I-216`).
/// @see materializeOrImplication, evaluateConjunctionRefutations, collectOrSourceLevelsAndBridge.
void OrImplicationProcessor::emitOrSourceEqualityOrigin(
    Memory& memoryBlock, StrSpan originalSourceText, StrSpan originalSourceValidity,
    NameId sourceOriginalId, NameId canonicalSourceId,
    StrSpan canonicalSourceText, StrSpan canonicalSourceValidity,
    const WatchBridge& sourceBridge, int originHistoryCap) {
    proofHistory.copyOriginRowsToMailOut(memoryBlock, originalSourceText,
        originalSourceValidity, originHistoryCap);
    if (canonicalSourceId != sourceOriginalId) {
        if (!proofHistory.originRowExists(memoryBlock, canonicalSourceText, canonicalSourceValidity)) {
            OriginDep dependencies[1 + WatchBridge::CAP];
            dependencies[0] = {originalSourceText, originalSourceValidity};
            for (int32_t justifierIndex = 0; justifierIndex < sourceBridge.eqN; ++justifierIndex) {
                dependencies[justifierIndex + 1] = {
                    sourceBridge.eqText[justifierIndex],
                    sourceBridge.eqScope[justifierIndex]
                };
            }
            addOriginEncoded(memoryBlock.exprOriginMap, memoryBlock.originInterner,
                canonicalSourceText, canonicalSourceValidity, OriginTag::equality1,
                dependencies, 1 + sourceBridge.eqN, originHistoryCap);
        }
        proofHistory.copyOriginRowsToMailOut(memoryBlock, canonicalSourceText,
            canonicalSourceValidity, originHistoryCap);
    }
}

static_assert(NameMap::MAIN_ID == OrImplicationMatchIndex::kMainScopeId,
    "OrImplicationMatchIndex::kMainScopeId must match NameMap::MAIN_ID");
/// @brief Bind inputs for or implication processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param blockIdentity Borrowed LogicBlockIdentity interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param hashRuleClassifier Borrowed HashRuleClassifier interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param caseLedger Borrowed CaseLedger interface or state; must outlive this component.
/// @param caseProcessor Borrowed CaseProcessor interface or state; must outlive this component.
/// @param disintegrationProcessor Borrowed DisintegrationProcessor interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param watchProcessor Borrowed WatchProcessor interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
OrImplicationProcessor::OrImplicationProcessor(LogicBlockIdentity& blockIdentity, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, HashRuleClassifier& hashRuleClassifier, const ProverParameters& parameters, CaseLedger& caseLedger, CaseProcessor& caseProcessor, DisintegrationProcessor& disintegrationProcessor, ProofHistory& proofHistory, WatchProcessor& watchProcessor) : blockIdentity(blockIdentity), canonicalizer(canonicalizer), definitions(definitions), hashRuleClassifier(hashRuleClassifier), parameters(parameters), caseLedger(caseLedger), caseProcessor(caseProcessor), disintegrationProcessor(disintegrationProcessor), proofHistory(proofHistory), watchProcessor(watchProcessor) {}

/// @brief Retire symmetric duplicate exclusion sources before matching.
///
/// @details Reuses source canonical ids and paged scratch sorting. Groups never
/// cross source scopes. The source of the largest open cohort wins, with the
/// existing signature tie-break; absent open cohorts, source insertion order wins.
/// @param body Owning resident block with current equality classes.
/// @param trackInIndex True when incremental symmetric-source indexes in `OrImplicationMatchIndex` are maintained.
/// @return Void.
/// @invariant Original leaves, levels, locality and history are never transferred.
/// @see canonicalOrIdAtScope; retireOrImplicationSource.
void OrImplicationProcessor::retireDuplicateOrSources(Memory& body, bool trackInIndex) {
    auto& sources = body.orImplications;
    if (sources.sources.count() < 2) return;
    auto& index = body.orImplicationMatches;
    const auto isSymmetricSource = [&](int64_t key) -> bool {
        if (sources.find(key) == nullptr) return false;
        return isSymmetricOrExpression(body.nameMap.decodeView(packedStatementOriginal(key)));
    };
    const int32_t curUsesVersion = body.lbMemory.canonicalUses.version;
    const uint32_t curRepEpoch = body.lbMemory.canonicalMemberRepresentatives.inner().insertEpoch();
    const int32_t curRepCount = body.lbMemory.canonicalMemberRepresentatives.count();
    const bool hasOpenCohorts = !body.orDisjunctCount.empty();
    if (trackInIndex && index.symmetricSourcesBuilt && !hasOpenCohorts
        && sources.pendingClasses.empty()
        && index.symmetricSourcesVersion == curUsesVersion
        && index.symmetricSourcesRepEpoch == curRepEpoch
        && index.symmetricSourcesRepCount == curRepCount) {
        for (int32_t i = 0; i < sources.pendingSources.size(); ++i) {
            const int64_t key = sources.pendingSources[i];
            if (index.symmetricSources.contains(key) || !isSymmetricSource(key)) continue;
            const NameId original = static_cast<NameId>(uint64_t(key) >> 32);
            const NameId scope = static_cast<NameId>(uint64_t(key));
            const NameId canonical = caseLedger.canonicalOrIdAtScope(
                body, original, body.nameMap.decodeView(scope));
            OrImplicationSource updated = *sources.find(key);
            if (updated.canonicalId != canonical) {
                updated.canonicalId = canonical;
                sources.sources.upsert(key, updated);
            }
            const int64_t groupKey = packInt32Pair(canonical, scope);
            const int64_t* winner = index.symmetricWinners.find(groupKey);
            if (winner != nullptr && *winner != 0
                && index.symmetricSources.contains(*winner)
                && sources.find(*winner) != nullptr) {
                retireOrImplicationSource(body, key);
            } else {
                index.symmetricSources.mint(key);
                index.symmetricWinners.upsert(groupKey, key);
            }
        }
        return;
    }
    ScratchArena& arena = workerGenScratch();
    ScratchScope workScope(arena);
    DirtyState dirty = DirtyState::Clean;
    struct Row { int64_t source; NameId scope; NameId canonical; int32_t score; };
    PagedVector<Row> rows(&arena, &dirty);
    if (trackInIndex) {
        if (!index.symmetricSourcesBuilt) {
            for (int32_t i = 1; i <= sources.sources.count(); ++i) {
                const int64_t key = sources.sources.keyAt(i);
                if (isSymmetricSource(key)) index.symmetricSources.mint(key);
            }
            index.symmetricSourcesBuilt = true;
            index.dirty = DirtyState::Restructured;
        } else {
            for (int32_t i = 0; i < sources.pendingSources.size(); ++i) {
                const int64_t key = sources.pendingSources[i];
                if (isSymmetricSource(key)) index.symmetricSources.mint(key);
            }
        }
    }
    const auto appendSymRow = [&](int64_t key) {
        const auto* stored = sources.find(key);
        if (stored == nullptr) return;
        const NameId original = static_cast<NameId>(uint64_t(key) >> 32);
        const NameId scope = static_cast<NameId>(uint64_t(key));
        const NameId canonical = caseLedger.canonicalOrIdAtScope(body, original, body.nameMap.decodeView(scope));
        int32_t score = -1;
        if (hasOpenCohorts) {
            const StrSpan signature = body.nameMap.decodeView(original);
            const StrSpan parent = body.nameMap.decodeView(scope);
            const int32_t cohort = lookupOrCohortId(body.lbStateInterner,
                body.lbStateInterner.lookup(parent), body.lbStateInterner.lookup(signature));
            if (cohort != 0 && body.orDisjunctCount.lookup(cohort) != 0)
                score = caseProcessor.orCohortStatementCount(body, parent, signature,
                    OrScopeKind::Disintegration);
        }
        OrImplicationSource updated = *sources.find(key);
        if (updated.canonicalId != canonical) {
            updated.canonicalId = canonical;
            sources.sources.upsert(key, updated);
        }
        rows.push_back(Row{key, scope, canonical, score});
    };
    if (trackInIndex) {
        for (int32_t i = 1; i <= index.symmetricSources.count(); ++i)
            appendSymRow(index.symmetricSources.keyAt(i));
    } else {
        for (int32_t i = 1; i <= sources.sources.count(); ++i) {
            const int64_t key = sources.sources.keyAt(i);
            if (isSymmetricSource(key)) appendSymRow(key);
        }
    }
    if (rows.size() <= 1) {
        if (trackInIndex) {
            index.symmetricWinners.resetToFresh();
            if (rows.size() == 1)
                index.symmetricWinners.upsert(
                    packInt32Pair(rows[0].canonical, rows[0].scope), rows[0].source);
            index.symmetricSourcesVersion = curUsesVersion;
            index.symmetricSourcesRepEpoch = curRepEpoch;
            index.symmetricSourcesRepCount = curRepCount;
        }
        return;
    }
    TypedColdMap<int64_t, int32_t> groupBest(&arena, &dirty);
    PagedVector<int64_t> losers(&arena, &dirty);
    for (int32_t i = 0; i < rows.size(); ++i) {
        const Row row = rows[i];
        const int64_t groupKey = packInt32Pair(row.canonical, row.scope);
        const int32_t* bestPtr = groupBest.find(groupKey);
        if (bestPtr == nullptr) {
            groupBest.upsert(groupKey, i);
            continue;
        }
        const int32_t bestIdx = *bestPtr;
        const Row best = rows[bestIdx];
        bool candidateWins = false;
        if (row.score != best.score) candidateWins = row.score > best.score;
        else if (row.score >= 0) {
            candidateWins = compareSpans(
                body.nameMap.decodeView(static_cast<NameId>(uint64_t(row.source) >> 32)),
                body.nameMap.decodeView(static_cast<NameId>(uint64_t(best.source) >> 32))) < 0;
        }
        if (candidateWins) {
            losers.push_back(best.source);
            groupBest.upsert(groupKey, i);
        } else {
            losers.push_back(row.source);
        }
    }
    for (int32_t i = 0; i < losers.size(); ++i)
        retireOrImplicationSource(body, losers[i]);
    if (trackInIndex) {
        index.symmetricWinners.resetToFresh();
        for (int32_t g = 1; g <= groupBest.count(); ++g)
            index.symmetricWinners.upsert(groupBest.keyAt(g), rows[groupBest.valueAt(g)].source);
        index.symmetricSourcesVersion = curUsesVersion;
        index.symmetricSourcesRepEpoch = curRepEpoch;
        index.symmetricSourcesRepCount = curRepCount;
    }
}

/// @brief Preserve a finalized OR and its ordered complementary leaves.
/// @details Only an admitted positive category-or row can be a source. Levels
/// and locality come from the paired known registries after canonical admission.
/// Existing sources keep their payload; a newly local owner queues a recheck.
/// A case table's source is marked, so only its K-rules fire.
/// @param mb Owning block and finalized known-statement registries.
/// @param statement Admitted positive compiled OR with actual argument ids.
/// @param publicationMail Retained for caller signature compatibility; ignored because conjunction refutations evaluate on demand.
/// @return Void.
void OrImplicationProcessor::registerOrImplicationSource(Memory& mb,
    const IntEncodedExpr& statement, ColdMail* publicationMail) {
    (void)publicationMail;
    assert(!statement.negation && statement.originalId != 0);
    const int64_t key = packStatementKey(statement.originalId, statement.validityId);
    const StatementFlags* known = mb.intKnownStatements.find(
        StatementKey{statement.originalId, statement.validityId});
    assert(known != nullptr);
    const bool local = known->local;
    const OrImplicationSource* previous = mb.orImplications.sources.find(key);
    if (previous != nullptr) {
        if ((previous->flags & OrImplications::Active) != 0 && local
            && (previous->flags & OrImplications::Local) == 0) {
            OrImplicationSource updated = *previous;
            updated.flags |= OrImplications::Local;
            mb.orImplications.sources.upsert(key, updated);
            mb.orImplications.pendingSources.push_back(key);
        }
        return;
    }
    const int32_t levelsId = mb.intStatementLevelsMap.lookup(key);
    assert(levelsId != 0 && mb.intStatementLevelsMap.runLen(levelsId) > 0);
    ScratchArena& strings = workerStringScratch();
    ScratchScope stringScope(strings);
    const StrSpan view = mb.nameMap.decodeView(statement.originalId);
    const ScratchString original = ScratchString::copyFrom(strings, view.ptr, view.len);
    const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(StrSpan(original)));
    assert(entity != nullptr && entity->category == EntityCategory::Or
        && "OR source admission requires a positive category-or logical entity");
    StrSpan flat[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    const int32_t count = hashRuleClassifier.flattenRegistryOrLeavesScratch(*entity, StrSpan(original),
        flat, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, strings);
    OrImplicationLeaf leaves[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    bool hasAndLeaf = false;
    for (int32_t i = 0; i < count; ++i) {
        leaves[i].literalId = mb.nameMap.encode(flat[i]);
        leaves[i].complementId = mb.nameMap.encode(gl::DefinitionExpansion::negateScratch(strings, flat[i]));
        if (!hasAndLeaf && flat[i].len > 0 && flat[i].ptr[0] == '(') {
            const StaticLogicalEntity* part = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(flat[i]));
            if (part != nullptr && part->category == EntityCategory::And) {
                assert(part->conjunctionRefutationsPrepared
                    && "OR source admission requires prepared conjunction refutations");
                if (!part->conjunctionRefutations.empty()) hasAndLeaf = true;
            }
        }
    }
    int levels[256];
    const int32_t levelCount = mb.intStatementLevelsMap.runLen(levelsId);
    assert(levelCount <= 256);
    for (int32_t i = 0; i < levelCount; ++i)
        levels[i] = mb.intStatementLevelsMap.valueAt(levelsId, i);
    const bool inserted = mb.orImplications.insert(key, statement.originalId,
        leaves, count, levels, levelCount, local);
    assert(inserted);
    const uint32_t extraFlags = (entity->caseTable ? OrImplications::CaseTable : 0u)
        | (hasAndLeaf ? OrImplications::HasAndLeaf : 0u);
    if (extraFlags != 0u) {
        OrImplicationSource marked = *mb.orImplications.sources.find(key);
        marked.flags |= extraFlags;
        mb.orImplications.sources.upsert(key, marked);
    }
    if (!mb.heldNegatedContrapositiveRules.empty()) {
        for (int32_t i = 0; i < count; ++i) {
            stageNegatedContrapositiveOrLeaf(mb, definitions, flat[i], statement.validityId);
        }
    }
}

/// @brief Build newly needed signed-core views and reconcile staged changes.
/// @details Source events are collected before one scan for all new cores.
/// Existing core arrivals avoid that scan. Canonical changes settle before
/// exact complementary-template buckets queue comparable source scopes.
/// @param mb Owning block and its canonical and derived OR state.
/// @return Void.
void OrImplicationProcessor::prepareOrImplicationMatches(Memory& mb) {
    RT_SCOPE_HERE("OR_IMPLICATION_MATCHES");
    auto& sources = mb.orImplications;
    auto& index = mb.orImplicationMatches;
    if (!index.built || !sources.pendingSources.empty() || !sources.pendingClasses.empty()) {
        retireDuplicateOrSources(mb, index.built);
    }
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope workScope(arena);
    ScratchScope stringScope(strings);
    DirtyState dirty = DirtyState::Clean;
    {
        RT_SCOPE_HERE("OR_MATCH_COMPACT_RETIRED");
        sources.compactRetired(arena);
    }
    if (sources.sources.empty()) {
        index.clear();
        sources.pendingSources.clear();
        sources.pendingFacts.clear();
        sources.pendingClasses.clear();
        return;
    }
    TypedColdSet<int64_t> sourceKeys(&arena, &dirty);
    TypedColdSet<int64_t> factKeys(&arena, &dirty);
    TypedColdSet<int64_t> newCores(&arena, &dirty);
    const bool rebuilding = !index.built;
    if (rebuilding) {
        index.clear();
        buildOrClassDirectory(mb, index);
        for (int32_t id = 1; id <= sources.sources.count(); ++id) {
            const int64_t key = sources.sources.keyAt(id);
            sourceKeys.mint(key);
            const OrImplicationSource* stored = sources.find(key);
            if (stored != nullptr) {
                const NameId orig = packedStatementOriginal(key);
                const NameId scope = packedStatementScope(key);
                if (isSymmetricOrExpression(mb.nameMap.decodeView(orig))) {
                    index.symmetricSources.mint(key);
                    NameId canonical = stored->canonicalId;
                    if (sources.sources.count() < 2) {
                        canonical = caseLedger.canonicalOrIdAtScope(mb, orig, mb.nameMap.decodeView(scope));
                        if (canonical != stored->canonicalId) {
                            OrImplicationSource updated = *stored;
                            updated.canonicalId = canonical;
                            sources.sources.upsert(key, updated);
                        }
                    }
                    index.symmetricWinners.upsert(packInt32Pair(canonical, scope), key);
                }
            }
        }
        index.symmetricSourcesBuilt = true;
        index.symmetricSourcesVersion = mb.lbMemory.canonicalUses.version;
        index.symmetricSourcesRepEpoch = mb.lbMemory.canonicalMemberRepresentatives.inner().insertEpoch();
        index.symmetricSourcesRepCount = mb.lbMemory.canonicalMemberRepresentatives.count();
    } else {
        for (int32_t i = 0; i < sources.pendingClasses.size(); ++i) {
            const int64_t key = sources.pendingClasses[i];
            stageOrClassMember(mb, index, static_cast<NameId>(uint64_t(key) >> 32),
                static_cast<NameId>(uint64_t(key)), false);
        }
    }
    const bool mayProject = hasLiveNonMainClassScope(mb, index);
    sources.pendingClasses.clear();
    for (int32_t i = 0; i < sources.pendingSources.size(); ++i)
        sourceKeys.mint(sources.pendingSources[i]);
    sources.pendingSources.clear();
    for (int32_t i = 0; i < sources.pendingFacts.size(); ++i)
        factKeys.mint(sources.pendingFacts[i]);
    sources.pendingFacts.clear();

    const auto coreForSpan = [&](StrSpan text, bool mint) {
        const bool negated = text.len > 0 && text.ptr[0] == '!';
        const StrSpan core = extractExpressionUniversalSpan(text);
        NameId coreId = mb.nameMap.lookup(core);
        if (coreId == 0 && mint) {
            const ScratchString owned = ScratchString::copyFrom(strings, core.ptr, core.len);
            coreId = mb.nameMap.encode(StrSpan(owned));
        }
        // A never-minted predicate cannot be one of the watched cores.
        return coreId == 0 ? int64_t{0} : packInt32Pair(coreId, negated);
    };
    const auto coreFor = [&](NameId original, bool mint) {
        return coreForSpan(mb.nameMap.decodeView(original), mint);
    };
    const auto sortedKeys = [&](const auto& keys, auto&& consume) {
        const auto less = [&](int32_t a, int32_t b) {
            return comparePackedStatementKeys(mb, keys.keyAt(a + 1), keys.keyAt(b + 1));
        };
        PagedSortedOrdinals<decltype(less)> order(arena, keys.count(), less, 1024);
        for (int32_t i = 0; i < keys.count(); ++i)
            consume(keys.keyAt(order.next() + 1));
    };
    sortedKeys(sourceKeys, [&](int64_t key) {
        RT_SCOPE_HERE("OR_MATCH_SOURCE_BIND");
        const OrImplicationSource* found = sources.find(key);
        if (found == nullptr) return;
        const OrImplicationSource source = *found;
        const NameId scope = static_cast<NameId>(uint64_t(key));
        for (int32_t leaf = 0; leaf < source.leafCount; ++leaf) {
            const NameId complement = sources.leaves[source.leafStart + leaf].complementId;
            const int64_t core = coreFor(complement, true);
            assert(core != 0);
            index.watchSourceCore(key, core);
            if (!index.initializedCores.contains(core)) newCores.mint(core);
        }
        if (!parameters.ban_disintegration && (source.flags & OrImplications::HasAndLeaf) != 0) {
            ScratchScope conjCoreScope(strings);
            ScratchString leafCopies[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            StrSpan leafSpans[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            copySourceLeafSpansToScratch(mb, source, strings, leafCopies, leafSpans);
            for (int32_t leafIdx = 0; leafIdx < source.leafCount; ++leafIdx) {
                const StrSpan leaf = leafSpans[leafIdx];
                if (leaf.len == 0 || leaf.ptr[0] != '(') continue;
                const StaticLogicalEntity* part =
                    definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(leaf));
                if (part == nullptr || part->category != EntityCategory::And) continue;
                forEachAndLeafRefutation(*part, leaf, strings,
                    [&](int32_t, StrSpan premiseClean) {
                        const int64_t core = coreForSpan(premiseClean, true);
                        assert(core != 0);
                        index.watchSourceCore(key, core);
                        if (!index.initializedCores.contains(core)) newCores.mint(core);
                    });
            }
        }
        const bool wasFresh = bindOrSourceViews(mb, index, key, scope, mayProject);
        if (!wasFresh) {
            for (int32_t leaf = 0; leaf < source.leafCount; ++leaf)
                index.changedViews.mint(OrViewIdentity::sourceLeaf(key, scope, leaf));
            if (!parameters.ban_disintegration && (source.flags & OrImplications::HasAndLeaf) != 0) {
                index.postings().forEach(orPostingKey(OrPostingKind::OwnerViews, key),
                    [&](int64_t rawId) {
                        const OrIndexedView view = index.views[static_cast<int32_t>(rawId)];
                        assert(view.live);
                        if (view.identity.isConjRefutation())
                            index.changedViews.mint(view.identity);
                    });
            }
        }
    });
    if (!newCores.empty()) {
        RT_SCOPE_HERE("OR_NEW_CORES_KNOWN_SCAN");
        for (int32_t id = 1; id <= mb.intKnownStatements.count(); ++id) {
            const StatementKey known = mb.intKnownStatements.decodeKey(id);
            const int64_t core = coreFor(known.orig, false);
            if (core != 0 && newCores.contains(core))
                factKeys.mint(packStatementKey(known.orig, known.validity));
        }
        for (int32_t id = 1; id <= newCores.count(); ++id)
            index.initializedCores.mint(newCores.keyAt(id));
    }
    sortedKeys(factKeys, [&](int64_t key) {
        RT_SCOPE_HERE("OR_MATCH_FACT_BIND");
        const NameId original = static_cast<NameId>(uint64_t(key) >> 32);
        const NameId scope = static_cast<NameId>(uint64_t(key));
        const int64_t core = coreFor(original, false);
        if (core == 0) return;
        const bool watched = index.postings().containsKey(
            orPostingKey(OrPostingKind::SourceCore, core));
        const bool known = mb.intKnownStatements.find(StatementKey{original, scope}) != nullptr;
        if (watched && known && !mb.phase3IgnoresScope(scope)) {
            assert(mb.intStatementLevelsMap.lookup(key) != 0);
            index.recordFactCore(key, core);
            const int32_t view = bindOrCanonicalView(mb, index,
                OrViewIdentity::knownFact(key, scope), original, mayProject);
            // A repeated arrival can change the carrier's locality: one join
            // of its entry's fact role covers every carrier.
            index.changedFacts.mint(index.views[view].cacheKey);
        } else {
            index.eraseFact(key, core, arena);
        }
    });
    index.built = true;
    {
        RT_SCOPE_HERE("OR_MATCH_REFRESH_VIEWS");
        refreshOrCanonicalViews(mb, index, mayProject);
    }
    for (int32_t i = 1; i <= index.changedViews.count(); ++i) {
        RT_SCOPE_HERE("OR_MATCH_JOIN_VIEW");
        const OrViewIdentity identity = index.changedViews.keyAt(i);
        assert(!identity.isFact() && "fact carriers join through their entry");
        const int32_t* slotId = index.viewIds.find(identity);
        if (slotId == nullptr || *slotId < 0) continue;
        const OrIndexedView view = index.views[*slotId];
        const OrCanonicalCache* cache = index.caches().find(view.cacheKey);
        assert(cache != nullptr && cache->dirty == 0 && cache->templateId != 0);
        const int32_t templateId = view.templateId;
        const auto enqueueMatchingFactEvaluations = [&](TypedColdSet<OrEvaluation>& targetQueue) {
            index.postings().forEach(orPostingKey(OrPostingKind::FactScopes, templateId),
                [&](int64_t rawScope) {
                    const NameId scope = static_cast<NameId>(rawScope);
                    if (!mb.nameMap.comparable(identity.scope, scope)) return;
                    index.postings().forEach(orPostingKey(OrPostingKind::FactKey,
                        packInt32Pair(templateId, scope)), [&](int64_t entryKey) {
                            assert(index.caches().find(entryKey) != nullptr
                                && index.caches().find(entryKey)->factCarriers > 0);
                            if (sources.find(identity.owner) == nullptr) return;
                            targetQueue.mint(OrEvaluation{identity.owner,
                                mb.nameMap.deeperOf(identity.scope, scope)});
                        });
                });
        };
        if (identity.isConjRefutation()) {
            if (sources.find(identity.owner) == nullptr) continue;
            if (isReflexiveEqualitySpan(mb.nameMap.decodeView(view.canonicalId))) {
                index.conjunctionEvaluations.mint(OrEvaluation{identity.owner, identity.scope});
            }
            enqueueMatchingFactEvaluations(index.conjunctionEvaluations);
            continue;
        }
        enqueueMatchingFactEvaluations(index.evaluations);
    }
    for (int32_t i = 1; i <= index.changedFacts.count(); ++i) {
        RT_SCOPE_HERE("OR_MATCH_JOIN_VIEW");
        const int64_t entryKey = index.changedFacts.keyAt(i);
        const OrCanonicalCache* cache = index.caches().find(entryKey);
        // An entry merged away, retired or left without carriers since it was queued.
        if (cache == nullptr || cache->templateId == 0 || cache->factCarriers == 0) continue;
        assert(cache->dirty == 0);
        const int32_t templateId = cache->templateId;
        const NameId factScope = static_cast<NameId>(uint64_t(entryKey));
        index.postings().forEach(orPostingKey(OrPostingKind::WatchScopes, templateId),
            [&](int64_t rawScope) {
                const NameId scope = static_cast<NameId>(rawScope);
                if (!mb.nameMap.comparable(factScope, scope)) return;
                index.postings().forEach(orPostingKey(OrPostingKind::WatchKey,
                    packInt32Pair(templateId, scope)), [&](int64_t rawId) {
                        const OrIndexedView other = index.views[static_cast<int32_t>(rawId)];
                        assert(other.live);
                        if (sources.find(other.identity.owner) == nullptr) return;
                        const OrEvaluation eval{other.identity.owner,
                            mb.nameMap.deeperOf(factScope, scope)};
                        if (other.identity.isConjRefutation())
                            index.conjunctionEvaluations.mint(eval);
                        else
                            index.evaluations.mint(eval);
                    });
            });
    }
    index.changedViews.resetToFresh();
    index.changedFacts.resetToFresh();
    {
        RT_SCOPE_HERE("OR_MATCH_MAINTAIN");
        index.maintain();
    }
}

/// @brief Unlink one active source and facts no longer used by any source.
/// @details Watch views and ordinary fact views sharing an owner are distinct.
/// Every posting loses reachability immediately; payload compaction is batched.
/// @param mb Owning block and canonical/derived OR state.
/// @param sourceKey Active original OR and source scope.
/// @return Void.
void OrImplicationProcessor::retireOrImplicationSource(Memory& mb, int64_t sourceKey) {
    const bool retired = mb.orImplications.retire(sourceKey);
    assert(retired);
    auto& index = mb.orImplicationMatches;
    ScratchArena& arena = workerGenScratch();
    index.retireSource(sourceKey, arena);
}



/// @brief Activate a residual OR only after its deposit is admitted.
/// @details An existing ancestor supplies the continuation at its own scope.
/// Canonical duplicate refusals reuse the deposit chooser; other refused
/// deposits remain absent. Case-disintegration flags are independent.
/// @param mb Owning block.
/// @param original Stable original residual text.
/// @param scope Offered scope.
/// @param registeredOriginal Canonical id returned by the deposit door, or zero.
/// @param publicationMail Retained for caller signature compatibility; ignored because conjunction refutations evaluate on demand.
/// @return True if an admitted form supplies the source.
bool OrImplicationProcessor::activateOrImplicationContinuation(Memory& mb,
    StrSpan original, NameId scope, NameId registeredOriginal, ColdMail* publicationMail) {
    if (mb.phase3IgnoresScope(scope)) return false;
    ScratchArena& strings = workerStringScratch();
    ScratchScope stringScope(strings);
    NameId id = registeredOriginal != 0 ? registeredOriginal : mb.nameMap.lookup(original);
    if (id == 0 || !gl::StatementKnowledge::ancestorKnown(mb, id, scope, true)) {
        if (registeredOriginal != 0) return false;
        const StrSpan view = mb.nameMap.decodeView(scope);
        const ScratchString validity = ScratchString::copyFrom(strings, view.ptr, view.len);
        int levels[256];
        int32_t count = 0;
        const CanonicalForm canonical = canonicalizer.canonicalFormAtScope(original, StrSpan(validity),
            mb, strings, levels, count, 256);
        id = mb.nameMap.lookup(canonical.text);
        if (id == 0 || !gl::StatementKnowledge::ancestorKnown(mb, id, scope, true)) return false;
    }
    NameId knownScope = scope;
    while (mb.intKnownStatements.find(StatementKey{id, knownScope}) == nullptr) {
        knownScope = mb.nameMap.parentOf(knownScope);
        assert(knownScope != 0);
    }
    const StrSpan textView = mb.nameMap.decodeView(id);
    const ScratchString text = ScratchString::copyFrom(strings, textView.ptr, textView.len);
    const StrSpan scopeView = mb.nameMap.decodeView(knownScope);
    const ScratchString validity = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
    const IntEncodedExpr statement = encodeExpression(StrSpan(text), StrSpan(validity), mb.nameMap);
    registerOrImplicationSource(mb, statement, publicationMail);
    return true;
}

/// @brief Select deterministic refuters and compatible scopes for one reduction.
/// @details Canonical views may be prepared, but no known facts, proof history,
/// mail or source retirement are produced. A negative match leaves no firing.
/// A lookup scope at or below an OR branch refuted in this burst selects
/// nothing: the dead-branch drain wipes its content, and the canonical refresh
/// skips it (`EquivalenceProcessor::refreshCanonicalClasses`), so its OR
/// canonical caches may predate its weak-variable updates
/// (D-678). The probe stages such a
/// branch for the drain, as the refresh's own probe does.
/// An entry with several carriers contributes its representative
/// (`orEntryRepresentative`), computed once per drain pass when @p memo is
/// given.
/// @param mb Owning block with prepared canonical matching state.
/// @param sourceKey Original OR and source scope.
/// @param lookupScope Candidate effective scope.
/// @param selection Stack-owned result, consumed only when this returns true.
/// @param memo The drain pass's representatives, or null outside a drain pass.
/// @return True when a scope-compatible reduction was selected.
bool OrImplicationProcessor::selectOrImplication(Memory& mb, int64_t sourceKey,
    NameId lookupScope, OrImplicationSelection& selection, OrCarrierMemo* memo) {
    RT_RECORD_KINDS(selectKinds);
    RT_RECORD_KIND(selectKinds, "OR_SELECT_GATES");
    OrImplicationSource source{};
    if (!canEvaluateOrSourceAt(mb, sourceKey, lookupScope, /*requireAndLeaf=*/false, source)) return false;
    const NameId sourceOriginal = packedStatementOriginal(sourceKey);
    const NameId sourceScope = packedStatementScope(sourceKey);
    auto& index = mb.orImplicationMatches;
    const NameId canonicalSource = resolveOrSourceCanonicalId(mb, index, sourceKey, lookupScope);
    constexpr int cap = ExecutionParameters::kMaxReducedOrLeaves;
    const int32_t leafCount = source.leafCount;
    assert(leafCount >= 2 && leafCount <= cap);
    selection = {};
    auto& choices = selection.choices;
    auto& used = selection.used;
    int32_t refuted = 0;
    ScratchArena& arena = workerGenScratch();
    RT_RECORD_KIND(selectKinds, "OR_SELECT_LEAVES");
    for (int32_t leaf = 0; leaf < leafCount; ++leaf) {
        const int32_t* id = index.viewIds.find(OrViewIdentity::sourceLeaf(sourceKey, lookupScope, leaf));
        assert(id != nullptr && *id >= 0);
        const OrIndexedView watch = index.views[*id];
        choices[leaf] = selectOrFactRefuter(mb, index, watch.templateId, watch.canonicalId,
            lookupScope, arena, memo);
        used[leaf] = choices[leaf].owner != 0;
        if (used[leaf]) ++refuted;
    }
    RT_RECORD_KIND(selectKinds, "OR_SELECT_DECIDE");
    if (refuted == 0) return false;
    const bool localRule = (source.flags & OrImplications::Local) != 0
        || (canonicalSource != sourceOriginal
            && rewriteLocalAt(mb, sourceOriginal, lookupScope, canonicalSource));
    int32_t headLeaf = -1;
    if (refuted == leafCount) {
        // Prefer the last leaf whose other refuters satisfy firing ownership.
        for (int32_t h = leafCount; h-- > 0;) {
            bool localPremise = false;
            for (int32_t i = 0; i < leafCount; ++i)
                if (i != h && choices[i].local) localPremise = true;
            if (localRule || localPremise) { headLeaf = h; break; }
        }
        if (headLeaf < 0) return false;
        used[headLeaf] = false;
        --refuted;
    }
    const int32_t survivors = leafCount - refuted;
    // A case table fires its K-rules alone: its pending cases cover the rows
    // a reduced table would list (D-807).
    if (survivors > 1 && (source.flags & OrImplications::CaseTable) != 0) return false;
    if (survivors == 1 && headLeaf < 0)
        for (int32_t i = 0; i < leafCount; ++i) if (!used[i]) headLeaf = i;
    bool localPremise = false;
    for (int32_t i = 0; i < leafCount; ++i)
        if (used[i] && choices[i].local) localPremise = true;
    if (!localRule && !localPremise) return false;

    NameId sourceProofScope = canonicalSource == sourceOriginal ? sourceScope : lookupScope;
    auto& factProofScopes = selection.factProofScopes;
    NameId premiseScope = NameMap::MAIN_ID;
    for (int32_t i = 0; i < leafCount; ++i) {
        if (choices[i].owner == 0) continue;
        factProofScopes[i] = choices[i].canonical == packedStatementOriginal(choices[i].owner)
            ? packedStatementScope(choices[i].owner) : choices[i].scope;
        if (!used[i]) continue;
        if (!mb.nameMap.comparable(premiseScope, factProofScopes[i])) return false;
        premiseScope = mb.nameMap.deeperOf(premiseScope, factProofScopes[i]);
    }
    if (!mb.nameMap.comparable(sourceProofScope, premiseScope)) return false;
    const NameId resultScope = mb.nameMap.deeperOf(sourceProofScope, premiseScope);
    if (mb.phase3IgnoresScope(resultScope)) return false;
    selection.sourceKey = sourceKey;
    selection.lookupScope = lookupScope;
    selection.source = source;
    selection.canonicalSource = canonicalSource;
    selection.sourceProofScope = sourceProofScope;
    selection.premiseScope = premiseScope;
    selection.resultScope = resultScope;
    selection.refuted = refuted;
    selection.survivors = survivors;
    selection.headLeaf = headLeaf;
    selection.localRule = localRule;
    selection.localPremise = localPremise;
    return true;
}

/// @brief The representative of an OR entry: the first carrier of the tie
///        order that is local, else the first whose scope phase 3 does not
///        ignore.
///
/// @details
/// The tie order is the carriers' spelling, then their owner scope (a strict
/// total order: distinct carriers differ in one of them). The walk visits the
/// carriers in that order and ends at the first local one: a carrier at a
/// scope phase 3 ignores is skipped, any other one is local when its own
/// known-statement flag says so or when the equalities rewriting its
/// spelling into the entry's form are the block's own (`rewriteLocalAt`,
/// computed only for a carrier the walk reaches). Every candidate an entry
/// offers has the entry's scope and form, and among non-local candidates the
/// refuter order of `selectOrImplication` is the tie order, so the full walk
/// (every visited carrier offered in turn) leaves the same choice as offering
/// this representative alone. The first few carriers are found by one scan
/// each; a longer walk sorts the carriers once. Reads the block only (the
/// locality check reads the classes); scratch on @p arena, released on
/// return.
///
/// @param mb            Owning block with prepared canonical matching state.
/// @param index         The block's OR matching index.
/// @param entryKey      A live entry with a fact posting.
/// @param scope         The entry's scope.
/// @param canonicalId   The entry's canonical form.
/// @param carrierCount  The entry's fact carrier count (asserted).
/// @param arena         Page-tier scratch of the calling slot.
/// @return The representative with @p carrierCount; `owner` zero when phase 3
///         ignores the scope of every carrier.
/// @invariant Heap-free; no ScratchScope of @p arena opened by the caller is
///            touched.
/// @see selectOrImplication, OrCarrierMemo.
OrCarrierChoice OrImplicationProcessor::orEntryRepresentative(Memory& mb,
    const OrImplicationMatchIndex& index, int64_t entryKey, NameId scope, NameId canonicalId,
    int32_t carrierCount, ScratchArena& arena) {
    RT_SCOPE_HERE("OR_SELECT_REPRESENTATIVE");
    OrCarrierChoice representative{0, 0, carrierCount};
    ScratchScope carrierScope(arena);
    DirtyState carrierDirty = DirtyState::Clean;
    PagedVector<int64_t> carriers(&arena, &carrierDirty);
    collectEntryFactCarriers(index, entryKey, carrierCount, carriers);
    const auto carrierLess = [&](int32_t a, int32_t b) {
        return comparePackedStatementKeys(mb, carriers[a], carriers[b]);
    };
    // Visits carrier @p c: true ends the walk at a local carrier; a carrier
    // phase 3 ignores offers nothing.
    const auto visit = [&](int32_t c) {
        const int64_t owner = carriers[c];
        const NameId ownerOriginal = packedStatementOriginal(owner);
        const NameId ownerScope = packedStatementScope(owner);
        const StatementFlags* flags = mb.intKnownStatements.find(
            StatementKey{ownerOriginal, ownerScope});
        assert(flags != nullptr);
        if (mb.phase3IgnoresScope(ownerScope)) return false;
        const bool local = flags->local || (ownerOriginal != canonicalId
            && rewriteLocalAt(mb, ownerOriginal, scope, canonicalId));
        if (representative.owner == 0 || local)
            representative = OrCarrierChoice{owner, local ? 1 : 0, carrierCount};
        return local;
    };
    // The walk usually ends within the first carriers of the tie order: each
    // is the least carrier after the previous one, found by one scan.
    constexpr int32_t kScannedSteps = 4;
    int32_t previous = -1;
    int32_t steps = 0;
    for (; steps < kScannedSteps && steps < carriers.size(); ++steps) {
        int32_t next = -1;
        for (int32_t c = 0; c < carriers.size(); ++c) {
            if (previous >= 0 && !carrierLess(previous, c)) continue;
            if (next < 0 || carrierLess(c, next)) next = c;
        }
        assert(next >= 0 && "orEntryRepresentative: the walk ran past its carriers");
        if (visit(next)) return representative;
        previous = next;
    }
    if (steps == carriers.size()) return representative;
    // A longer walk takes the rest of the tie order from one sort.
    ChunkSortedOrdinals<decltype(carrierLess)> order(arena, carriers.size(), 0, carrierLess);
    int32_t lastScanned = -1;
    for (int32_t c = 0; c < steps; ++c) lastScanned = order.next();
    assert(lastScanned == previous && "orEntryRepresentative: the sort and the scans disagree");
    for (int32_t c = steps; c < carriers.size(); ++c)
        if (visit(order.next())) break;
    return representative;
}

/// @brief Materialize a selection through the existing checked firing path.
/// @details Applies ordinary hypothetical-scope gates, creates only selected
/// equality/proof records and mail, and retains the original retirement order.
/// @param mb The unchanged block from the successful selection call.
/// @param selection Successful selection for immediate consumption.
/// @param output Live internal-mail output for this processing phase.
/// @return True when the head is known or accepted for delivery.
bool OrImplicationProcessor::materializeOrImplication(Memory& mb,
    const OrImplicationSelection& selection, ColdMail& output) {
    RT_RECORD_KINDS(materializeKinds);
    RT_RECORD_KIND(materializeKinds, "OR_MAT_DIRECT");
    const int64_t sourceKey = selection.sourceKey;
    const NameId lookupScope = selection.lookupScope;
    const OrImplicationSource& source = selection.source;
    assert(mb.orImplications.find(sourceKey) != nullptr);
    const NameId sourceOriginal = static_cast<NameId>(uint64_t(sourceKey) >> 32);
    const NameId sourceScope = static_cast<NameId>(uint64_t(sourceKey));
    const NameId canonicalSource = selection.canonicalSource;
    const NameId sourceProofScope = selection.sourceProofScope;
    const NameId premiseScope = selection.premiseScope;
    const NameId resultScope = selection.resultScope;
    const auto& choices = selection.choices;
    const auto& used = selection.used;
    const auto& factProofScopes = selection.factProofScopes;
    constexpr int cap = ExecutionParameters::kMaxReducedOrLeaves;
    const int32_t leafCount = source.leafCount;
    const int32_t refuted = selection.refuted;
    const int32_t survivors = selection.survivors;
    const int32_t headLeaf = selection.headLeaf;
    const bool localRule = selection.localRule;
    const bool localPremise = selection.localPremise;
    assert(leafCount >= 2 && leafCount <= cap && refuted > 0 && survivors > 0);
    bool anyChoiceRewritten = false;
    for (int32_t i = 0; i < leafCount; ++i) {
        if (choices[i].owner != 0 && choices[i].canonical != packedStatementOriginal(choices[i].owner)) {
            anyChoiceRewritten = true;
            break;
        }
    }
    const bool hasHypoResult = resultScope != NameMap::MAIN_ID
        && containsSpan(mb.nameMap.decodeView(resultScope), StrSpan("_hypo_", 6));
    if (hasHypoResult && sourceProofScope != resultScope
        && sourceProofScope != NameMap::MAIN_ID) {
        return false;
    }
    if (!parameters.trackHistory && survivors == 1 && canonicalSource == sourceOriginal
        && !parameters.compressor_mode && !anyChoiceRewritten && !hasHypoResult
        && !mb.phase3IgnoresScope(resultScope)) {
        const NameId directHeadId = mb.orImplications.leaves[source.leafStart + headLeaf].literalId;
        if (gl::StatementKnowledge::ancestorKnown(mb, directHeadId, resultScope, true)) {
            if (resultScope == sourceScope) retireOrImplicationSource(mb, sourceKey);
            return true;
        }
    }
    RT_RECORD_KIND(materializeKinds, "OR_MAT_PREMISES");
    ScratchScope workScope(workerGenScratch());
    ScratchArena& strings = workerStringScratch();
    ScratchScope stringScope(strings);
    const ScratchString sourceText = copyNameIdToScratch(mb, canonicalSource, strings);
    const ScratchString sourceValidity = copyNameIdToScratch(mb, sourceProofScope, strings);
    const ScratchString resultValidity = copyNameIdToScratch(mb, resultScope, strings);
    StrSpan premiseTexts[cap];
    int32_t premiseCount = 0;
    int32_t iteration = 0;
    for (int32_t i = 0; i < leafCount; ++i) {
        if (!used[i]) continue;
        const ScratchString factText = copyNameIdToScratch(mb, choices[i].canonical, strings);
        premiseTexts[premiseCount++] = StrSpan(factText);
        const ScratchString factValidity = copyNameIdToScratch(mb, factProofScopes[i], strings);
        const IntEncodedExpr encoded = encodeExpression(StrSpan(factText),
            StrSpan(factValidity), mb.nameMap);
        if (hasHypoResult && factProofScopes[i] != resultScope
            && !(encoded.isAnchor && factProofScopes[i] == NameMap::MAIN_ID)) return false;
        iteration = std::max(iteration, encoded.maxIteration + 1);
    }
    RT_RECORD_KIND(materializeKinds, "OR_MAT_RULE");

    const StaticLogicalEntity* orEntity = nullptr;
    ScratchString sourceU;
    ScratchString compact;
    ScratchString rule;
    ScratchString head;
    if (!parameters.trackHistory && survivors == 1 && canonicalSource == sourceOriginal) {
        head = copyNameIdToScratch(mb, mb.orImplications.leaves[source.leafStart + headLeaf].literalId, strings);
    } else {
        orEntity = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(StrSpan(sourceText)));
        assert(orEntity != nullptr && orEntity->category == EntityCategory::Or);
        assert(orEntity->implications.size() == (orEntity->caseTable
            ? leafCount : gl::OrRuleCompiler::expectedOrImplicationCount(leafCount)));
        int32_t ruleIndex = headLeaf;
        if (survivors > 1) {
            int32_t choose[cap + 1][cap + 1]{};
            for (int32_t n = 0; n <= cap; ++n) {
                choose[n][0] = choose[n][n] = 1;
                for (int32_t k = 1; k < n; ++k)
                    choose[n][k] = choose[n - 1][k - 1] + choose[n - 1][k];
            }
            ruleIndex = leafCount;
            for (int32_t k = 1; k < refuted; ++k) ruleIndex += choose[leafCount][k];
            int32_t previous = -1, position = 0;
            for (int32_t i = 0; i < leafCount; ++i) if (used[i]) {
                for (int32_t candidate = previous + 1; candidate < i; ++candidate)
                    ruleIndex += choose[leafCount - candidate - 1][refuted - position - 1];
                previous = i;
                ++position;
            }
        }
        assert(ruleIndex >= 0 && ruleIndex < orEntity->implications.size());
        sourceU = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strings, StrSpan(sourceText));
        StrSpan signatureArgs[ExecutionParameters::MAX_ARITY], actualArgs[ExecutionParameters::MAX_ARITY];
        const int32_t arity = getArgsSpans(orEntity->signature, signatureArgs, ExecutionParameters::MAX_ARITY);
        assert(getArgsSpans(StrSpan(sourceU), actualArgs, ExecutionParameters::MAX_ARITY) == arity);
        StrReplacement replacements[ExecutionParameters::MAX_ARITY];
        for (int32_t i = 0; i < arity; ++i) replacements[i] = {signatureArgs[i], actualArgs[i]};
        const ScratchString compactU = replaceKeysScratch(strings,
            orEntity->implications[ruleIndex], replacements, arity);
        const StaticLogicalEntity* implication = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(StrSpan(compactU)));
        assert(implication != nullptr && implication->category == EntityCategory::Implication);
        const int32_t implicationArity = getArgsSpans(implication->signature,
            signatureArgs, ExecutionParameters::MAX_ARITY);
        assert(getArgsSpans(StrSpan(compactU), actualArgs, ExecutionParameters::MAX_ARITY) == implicationArity);
        for (int32_t i = 0; i < implicationArity; ++i) replacements[i] = {signatureArgs[i], actualArgs[i]};
        const int32_t elementCount = implication->elements.size();
        assert(elementCount >= 2 && elementCount <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
        if (parameters.trackHistory) {
            compact = gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(compactU));
            StrSpan elements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            for (int32_t i = 0; i < elementCount; ++i)
                elements[i] = StrSpan(replaceKeysScratch(strings, implication->elements[i],
                    replacements, implicationArity));
            const ScratchString ruleU = gl::ImplicationBuilder::reconstructImplicationFullBindScratch(strings,
                elements, elementCount - 1, elements[elementCount - 1]);
            rule = gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(ruleU));
            head = gl::DefinitionExpansion::removeUPrefixScratch(strings, elements[elementCount - 1]);
        } else {
            const ScratchString headU = replaceKeysScratch(strings,
                implication->elements[elementCount - 1], replacements, implicationArity);
            head = gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(headU));
            if (!parameters.compressor_mode && !anyChoiceRewritten && !mb.phase3IgnoresScope(resultScope)) {
                const NameId knownHeadEarly = mb.nameMap.lookup(StrSpan(head));
                if (knownHeadEarly != 0 && gl::StatementKnowledge::ancestorKnown(mb, knownHeadEarly, resultScope, true)) {
                    if (survivors > 1)
                        activateOrImplicationContinuation(mb, StrSpan(head), resultScope, knownHeadEarly, &output);
                    if (resultScope == sourceScope) retireOrImplicationSource(mb, sourceKey);
                    return true;
                }
            }
        }
    }

    RT_RECORD_KIND(materializeKinds, "OR_MAT_LEVELS");
    int levels[256];
    int32_t levelCount = 0;
    WatchBridge sourceBridge;
    collectOrSourceLevelsAndBridge(mb, source, sourceOriginal, canonicalSource,
        lookupScope, strings, sourceBridge, levels, levelCount, /*assertBridgeChanged=*/false);
    for (int32_t i = 0; i < leafCount; ++i) {
        if (choices[i].owner == 0) continue;
        // The omitted all-refuted leaf is materialized for contradiction,
        // but contributes no premise level to this selected implication.
        mergeFactRefuterLevelsAndRewriteTwin(mb, choices[i], used[i], strings, levels, levelCount);
    }
    levelCount = CaseProcessor::stripNegativeLevelsInPlace(levels, levelCount, false);
    RT_RECORD_KIND(materializeKinds, "OR_MAT_KNOWN");
    if (mb.phase3IgnoresScope(resultScope)) return false;
    const NameId knownHead = mb.nameMap.lookup(StrSpan(head));
    if (!parameters.compressor_mode && knownHead != 0
        && gl::StatementKnowledge::ancestorKnown(mb, knownHead, resultScope, true)) {
        if (survivors > 1)
            activateOrImplicationContinuation(mb, StrSpan(head), resultScope, knownHead, &output);
        if (resultScope == sourceScope) retireOrImplicationSource(mb, sourceKey);
        return true;
    }
    RT_RECORD_KIND(materializeKinds, "OR_MAT_FLAGS");
    bool doNotDisintegrate = hashRuleClassifier.isOrIntroInstall(premiseTexts, premiseCount, StrSpan(head));
    // D-29 for the OR exclusion: outside the anchor block the remaining
    // disjunct disintegrates when the block's own OR or one of its own
    // refuting facts produced it (D-917).
    if (parameters.incubator_mode && !parameters.ban_disintegration && !doNotDisintegrate)
        doNotDisintegrate = blockIdentity.isAnchorLb(mb) || !(localRule || localPremise);
    // D-944 / D-1104: never force-mint a
    // generation-less `force_lev_` witness from an existence head that
    // carries a bounded disintegration witness (`it_` or `int_`), which
    // would erase its generation bound and create an unbounded witness
    // cycle when ordinary disintegration is open.
    bool forceExistence = false;
    if (parameters.incubator_mode && mb.primedForContradiction
        && !blockIdentity.isAnchorLb(mb) && (localRule || localPremise)
        && survivors == 1 && !doNotDisintegrate) {
        const StrSpan headSpan(head);
        if (headSpan.len > 0 && headSpan.ptr[0] == '(') {
            const StaticLogicalEntity* headEntity = definitions.staticImage().compiledEntity(extractExpressionSpan(headSpan));
            if (headEntity != nullptr && headEntity->category == EntityCategory::Existence) {
                StrSpan headArgs[ExecutionParameters::MAX_ARITY];
                const int32_t headArgN = getArgsSpans(headSpan, headArgs, ExecutionParameters::MAX_ARITY);
                bool hasBoundedWitness = false;
                for (int32_t i = 0; i < headArgN; ++i) {
                    const WitnessNameKind kind = classifyWitnessName(headArgs[i], false).kind;
                    if (kind == WitnessNameKind::Algebra || kind == WitnessNameKind::Integration) {
                        hasBoundedWitness = true;
                        break;
                    }
                }
                if (!hasBoundedWitness) {
                    StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t anchorArgN =
                        caseProcessor.collectAnchorArgs(mb, anchorArgs, ExecutionParameters::MAX_ARITY);
                    bool anchorOnly = false;
                    if (anchorArgN > 0) {
                        anchorOnly = headArgN > 0;
                        for (int32_t i = 0; i < headArgN && anchorOnly; ++i) {
                            bool inAnchor = false;
                            for (int32_t a = 0; a < anchorArgN && !inAnchor; ++a)
                                inAnchor = equalSpans(headArgs[i], anchorArgs[a]);
                            anchorOnly = inAnchor;
                        }
                    }
                    forceExistence = !anchorOnly
                        && !caseProcessor.existenceAlreadyWitnessed(headSpan, resultScope, mb);
                }
            }
        }
    }

    RT_RECORD_KIND(materializeKinds, "OR_MAT_HISTORY");
    if (parameters.trackHistory) {
        const int historyCap = maxOriginsCap();
        const ScratchString originalSourceText = copyNameIdToScratch(mb, sourceOriginal, strings);
        const ScratchString originalSourceValidity = copyNameIdToScratch(mb, sourceScope, strings);
        emitOrSourceEqualityOrigin(mb, StrSpan(originalSourceText), StrSpan(originalSourceValidity),
            sourceOriginal, canonicalSource, StrSpan(sourceText), StrSpan(sourceValidity),
            sourceBridge, historyCap);
        StrSpan sourceLeaves[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        const int32_t n = hashRuleClassifier.flattenRegistryOrLeavesScratch(*orEntity, StrSpan(sourceU),
            sourceLeaves, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, strings);
        assert(n == leafCount);
        const ScratchString expanded = gl::DefinitionExpansion::expandSignature(StrSpan("or", 2), StrSpan(sourceU),
            sourceLeaves, n, strings);
        const auto history = [&](StrSpan text, OriginTag tag, StrSpan dependency) {
            const OriginDep dep{dependency, StrSpan(sourceValidity)};
            addOriginEncoded(mb.exprOriginMap, mb.originInterner, text,
                StrSpan(sourceValidity), tag, &dep, 1, historyCap);
            mb.addMailOutOrigin(text, StrSpan(sourceValidity), tag, &dep, 1, historyCap);
        };
        history(StrSpan(expanded), OriginTag::expansion, StrSpan(sourceText));
        history(StrSpan(compact), OriginTag::disintegration, StrSpan(expanded));
        history(StrSpan(rule), OriginTag::expansion, StrSpan(compact));
        OriginDep dependencies[cap + 1];
        int32_t dependencyCount = 1;
        dependencies[0] = {StrSpan(rule), StrSpan(sourceValidity)};
        for (int32_t i = 0; i < leafCount; ++i) if (used[i]) {
            copyKnownOriginVisibleAtScope(mb, choices[i].canonical, factProofScopes[i], strings, historyCap);
            const ScratchString text = copyNameIdToScratch(mb, choices[i].canonical, strings);
            const ScratchString at = copyNameIdToScratch(mb, factProofScopes[i], strings);
            dependencies[dependencyCount++] = {StrSpan(text), StrSpan(at)};
        }
        std::sort(dependencies + 1, dependencies + dependencyCount,
            [](const OriginDep& a, const OriginDep& b) {
                const int expression = compareSpans(a.original, b.original);
                return expression != 0 ? expression < 0
                    : compareSpans(a.validity, b.validity) < 0;
            });
        addInternalMailOrigin(output, mb.originInterner, StrSpan(head),
            StrSpan(resultValidity), OriginTag::implication, dependencies, dependencyCount, historyCap);
    }
    RT_RECORD_KIND(materializeKinds, "OR_MAT_DELIVER");
    insertInternalStatement(output, mb.nameMap, StrSpan(head), StrSpan(resultValidity),
        levels, levelCount);
    setInternalDisintegrationSignal(output, mb.nameMap, StrSpan(head), StrSpan(resultValidity),
        doNotDisintegrate, survivors == 1, iteration, false, survivors > 1, forceExistence,
        /*impliedRefusable=*/true);
    mb.mutatedThisBurst = true;
    if (resultScope == sourceScope) retireOrImplicationSource(mb, sourceKey);
    return true;
}

/// @brief Select and materialize one scoped OR reduction without repeat matching.
/// @details The stack record contains ids and bounded values only. Selection
/// and materialization run consecutively against the same block state.
/// @param mb Owning block with prepared matching views.
/// @param sourceKey Original OR and source scope.
/// @param lookupScope Candidate effective scope.
/// @param output Live internal-mail output for this processing phase.
/// @param memo The drain pass's entry representatives, or null.
/// @return True when the selected head is known or accepted for delivery.
bool OrImplicationProcessor::evaluateOrImplication(Memory& mb, int64_t sourceKey,
    NameId lookupScope, ColdMail& output, OrCarrierMemo* memo) {
    RT_SCOPE_HERE("OR_IMPLICATION_EVALUATE");
    OrImplicationSelection selection;
    if (!selectOrImplication(mb, sourceKey, lookupScope, selection, memo)) return false;
    return materializeOrImplication(mb, selection, output);
}

/// @brief Reconcile and evaluate staged OR work until no fresh event remains.
/// @details Stable logical identities survive source retirement and index
/// recycling. Parent scopes are considered before their descendants; new
/// canonical twins are reconciled in the next pass through the same drain.
/// Each pass deduplicates its current events, but a later fact or class change
/// can require evaluating the same source and scope again. Each pass evaluates
/// staged on-demand conjunction refutations (`evaluateConjunctionRefutations`,
/// D-1166) before ordinary OR exclusions so
/// refutations fire even if an exclusion retires the source in the same pass.
/// Each pass keeps each entry's representative (`OrCarrierMemo`). Its carriers stay: inside a pass
/// no fact view is bound (arrivals and twins bind at the next preparation),
/// and a source retirement erases only the fact views of a core no source
/// watches any more, whose entries no later evaluation of the pass visits.
/// The locality it was chosen by stays too, although a materialization
/// commits rows. A carrier's own flag keeps its first value
/// (`upsertStatementKey`). The rewrite locality (`rewriteLocalAt` ->
/// `WatchProcessor::canonicalWatchFormAt` -> `appliedEqualityIsLocal` ->
/// `equalityRowVerdict`) reads only the local flag of positive equality rows
/// `(=[x,y])` between two distinct members of one class of the scope's view
/// (a member and its representative, or two members) on the scope chain;
/// negated rows are not read. The classes do not change inside a pass, and
/// the only rows a materialization commits there are the canonical twins of
/// rewritten refuters and the mirrors of negated-equality twins. The twin of
/// a positive equality refuter is its canonical form at the entry's scope,
/// and both sides of a known equality lie in one class of that view (the
/// class door refreshes the canonical view at every membership change, and
/// earlier twins are canonical themselves), so the twin is reflexive,
/// `(=[c,c])`, and never a row the locality check reads.
/// @param mb Owning block and staged OR state.
/// @param output Caller-selected live internal-mail output.
/// @return Void.
void OrImplicationProcessor::drainOrImplications(Memory& mb, ColdMail& output) {
    RT_SCOPE_HERE("OR_IMPLICATION_DRAIN");
    ScratchArena& arena = workerGenScratch();
    ScratchScope workScope(arena);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<OrEvaluation> work(&arena, &dirty);
    const auto less = [&](int32_t a, int32_t b) {
        const OrEvaluation x = work[a], y = work[b];
        if (x.owner != y.owner) return comparePackedStatementKeys(mb, x.owner, y.owner);
        const int xd = mb.nameMap.ancLen(x.scope), yd = mb.nameMap.ancLen(y.scope);
        return xd != yd ? xd < yd
            : compareSpans(mb.nameMap.decodeView(x.scope), mb.nameMap.decodeView(y.scope)) < 0;
    };
    const auto drainEvaluationQueue = [&](TypedColdSet<OrEvaluation>& queue, auto&& evaluator) {
        if (queue.empty()) return;
        work.clear();
        for (int32_t i = 1; i <= queue.count(); ++i)
            work.push_back(queue.keyAt(i));
        queue.resetToFresh();
        PagedSortedOrdinals<decltype(less)> order(arena, work.size(), less, 1024);
        for (int32_t i = 0; i < work.size(); ++i) {
            const OrEvaluation item = work[order.next()];
            evaluator(item.owner, item.scope);
        }
    };
    for (;;) {
        prepareOrImplicationMatches(mb);
        auto& index = mb.orImplicationMatches;
        if (index.evaluations.empty() && index.conjunctionEvaluations.empty()) break;
        // The pass's entry representatives, released with the pass. Only
        // selection inserts, with none of its own scratch windows open.
        ScratchScope passScope(arena);
        DirtyState memoDirty = DirtyState::Clean;
        OrCarrierMemo memo(&arena, &memoDirty);
        OrCarrierMemo* const passMemo = &memo;
        drainEvaluationQueue(index.conjunctionEvaluations, [&](int64_t owner, NameId scope) {
            evaluateConjunctionRefutations(mb, owner, scope, output, passMemo);
        });
        drainEvaluationQueue(index.evaluations, [&](int64_t owner, NameId scope) {
            evaluateOrImplication(mb, owner, scope, output, passMemo);
        });
    }
}

/// @brief Test whether @p expr is a syntactically reflexive bare-token equality `(=[t,t])`.
/// @details Exact C++ mirror of Python's `is_reflexive_equality_expression` and
/// `_is_reflexive_equality`: accepts only `(=[t,t])` with a non-empty token `t`
/// containing no `(`, `)`, `[`, `]`, or `,`.
/// @param expr Candidate expression span (without `u_` stripping or allocation).
/// @return True iff @p expr is a bare-token reflexive equality `(=[t,t])`.
/// @invariant Pure read; allocates and mints nothing.
bool OrImplicationProcessor::isReflexiveEqualitySpan(StrSpan expr) {
    if (expr.len < 8 || expr.ptr[0] != '(' || expr.ptr[1] != '=' || expr.ptr[2] != '['
        || expr.ptr[expr.len - 2] != ']' || expr.ptr[expr.len - 1] != ')') {
        return false;
    }
    const StrSpan body(expr.ptr + 3, expr.len - 5);
    int32_t comma = -1;
    for (int32_t i = 0; i < body.len; ++i) {
        const char ch = body.ptr[i];
        if (ch == '(' || ch == ')' || ch == '[' || ch == ']') return false;
        if (ch == ',') {
            if (comma >= 0) return false;
            comma = i;
        }
    }
    if (comma <= 0 || comma + 1 >= body.len) return false;
    return equalSpans(StrSpan(body.ptr, comma),
        StrSpan(body.ptr + comma + 1, body.len - comma - 1));
}

/// @brief Select the best visible fact refuter matching a canonical complementary template.
/// @details Walks `FactScopes` and `FactKey` at @p lookupScope and its ancestors,
/// applying the exact carrier tie-break order (local first, shallower scope,
/// smaller original spelling, smaller owner scope, smaller effective scope).
/// Multi-carrier entries offer their representative (`orEntryRepresentative`),
/// cached per pass in @p memo.
/// @param mb Owning block with prepared canonical matching state.
/// @param index The block's OR matching index.
/// @param templateId Canonical complementary template id to match in `FactScopes`.
/// @param canonicalId Canonical complementary expression id expected on matched entries.
/// @param lookupScope Deepest scope allowed to supply the refuting fact.
/// @param arena Page-tier scratch arena for multi-carrier walks.
/// @param memo Drain-pass entry representatives, or null outside a drain pass.
/// @return Winning refuter, or a record with `owner == 0` when none matches.
/// @invariant Read-only on block facts and classes; heap-free.
/// @see selectOrImplication, evaluateConjunctionRefutations, orEntryRepresentative.
OrImplicationRefuter OrImplicationProcessor::selectOrFactRefuter(Memory& mb,
    const OrImplicationMatchIndex& index, int32_t templateId, NameId canonicalId,
    NameId lookupScope, ScratchArena& arena, OrCarrierMemo* memo) {
    OrImplicationRefuter choice{};
    const auto better = [&](const OrImplicationRefuter& a, const OrImplicationRefuter& b) {
        if (b.owner == 0) return true;
        if (a.local != b.local) return a.local;
        const int32_t ad = mb.nameMap.ancLen(a.scope), bd = mb.nameMap.ancLen(b.scope);
        if (ad != bd) return ad < bd;
        if (a.owner != b.owner) return comparePackedStatementKeys(mb, a.owner, b.owner);
        return compareSpans(mb.nameMap.decodeView(a.scope), mb.nameMap.decodeView(b.scope)) < 0;
    };
    index.postings().forEach(orPostingKey(OrPostingKind::FactScopes, templateId),
        [&](int64_t rawScope) {
            const NameId scope = static_cast<NameId>(rawScope);
            if (scope != lookupScope && !mb.nameMap.isStrictAncestor(scope, lookupScope)) return;
            // A deeper entry cannot beat a local choice.
            if (choice.owner != 0 && choice.local
                && mb.nameMap.ancLen(choice.scope) < mb.nameMap.ancLen(scope)) return;
            index.postings().forEach(orPostingKey(OrPostingKind::FactKey,
                packInt32Pair(templateId, scope)), [&](int64_t entryKey) {
                    const OrCanonicalCache* entry = index.caches().find(entryKey);
                    assert(entry != nullptr && entry->dirty == 0 && entry->factCarriers > 0);
                    assert(entry->canonicalId == canonicalId);
                    // Visits one carrier into @p current; true ends the
                    // entry: later carriers cannot beat its first local one.
                    const auto visit = [&](int64_t owner, OrImplicationRefuter& current) {
                        const NameId ownerOriginal = packedStatementOriginal(owner);
                        const NameId ownerScope = packedStatementScope(owner);
                        const StatementFlags* flags = mb.intKnownStatements.find(
                            StatementKey{ownerOriginal, ownerScope});
                        assert(flags != nullptr);
                        if (mb.phase3IgnoresScope(ownerScope)) return false;
                        const bool local = flags->local || (ownerOriginal != entry->canonicalId
                            && rewriteLocalAt(mb, ownerOriginal, scope, entry->canonicalId));
                        const OrImplicationRefuter candidate{owner, scope, entry->canonicalId, local};
                        if (better(candidate, current)) current = candidate;
                        return local;
                    };
                    if (entry->factCarriers == 1) {
                        int64_t singleOwner = 0;
                        index.postings().forEachWhile(orPostingKey(OrPostingKind::CacheUsers, entryKey),
                            [&](int64_t rawId) {
                                const OrIndexedView user = index.views[static_cast<int32_t>(rawId)];
                                assert(user.live);
                                if (!user.identity.isFact()) return true;
                                singleOwner = user.identity.owner;
                                return false;
                            });
                        assert(singleOwner != 0 && "OR entry missing its single fact carrier");
                        visit(singleOwner, choice);
                        return;
                    }
                    const OrCarrierChoice* reused = memo != nullptr ? memo->find(entryKey) : nullptr;
                    const OrCarrierChoice representative = reused != nullptr ? *reused
                        : orEntryRepresentative(mb, index, entryKey, scope, entry->canonicalId,
                            entry->factCarriers, arena);
                    if (reused != nullptr) {
                        assert(reused->carriers == entry->factCarriers
                            && "a reused OR representative's entry changed its carriers inside the pass");
                        if (reused->owner != 0) {
                            const int32_t* carrierView = index.viewIds.find(
                                OrViewIdentity::knownFact(reused->owner, scope));
                            assert(carrierView != nullptr && *carrierView >= 0
                                && index.views[*carrierView].live
                                && index.views[*carrierView].cacheKey == entryKey
                                && "a reused OR representative is no live carrier of its entry");
                            assert(mb.intKnownStatements.find(StatementKey{packedStatementOriginal(reused->owner),
                                packedStatementScope(reused->owner)}) != nullptr
                                && !mb.phase3IgnoresScope(packedStatementScope(reused->owner))
                                && "a reused OR representative is no known fact phase 3 reads");
                        }
                    }
                    if (memo != nullptr && reused == nullptr) memo->insert(entryKey, representative);
                    if (representative.owner != 0) {
                        const OrImplicationRefuter candidate{representative.owner, scope,
                            entry->canonicalId, representative.local != 0};
                        if (better(candidate, choice)) choice = candidate;
                    }
                });
        });
    return choice;
}

/// @brief Evaluate and materialize on-demand conjunction refutations for one OR source at a scope.
/// @details Replaces eager conjunction-refutation compacts (`activateDirectOrRefutations`,
/// D-844 `drainRespelledOrSources`) by matching prepared member templates from
/// `LogicalEntity::conjunctionRefutations` against known facts and reflexive
/// equalities `(=[t,t])` at @p lookupScope. Newly refuted `!(andLeaf*)` heads
/// are emitted into @p output with `expansion` and `implication` history (plus
/// `equality1` when the OR is respelled at @p lookupScope), without publishing
/// compact statements into `overallHashMemory` and without retiring @p sourceKey.
/// @param mb Owning block with prepared canonical matching views.
/// @param sourceKey Active original OR and source scope.
/// @param lookupScope Candidate effective scope at or below the source scope.
/// @param output Live internal-mail output for this processing phase.
/// @param memo Drain-pass entry representatives, or null outside a drain pass.
/// @return True iff at least one newly refuted negated conjunction leaf was emitted.
/// @invariant Never retires @p sourceKey; preserves `_hypo_` isolation and locality gates.
/// @see selectOrFactRefuter, isReflexiveEqualitySpan, drainOrImplications.
bool OrImplicationProcessor::evaluateConjunctionRefutations(Memory& mb, int64_t sourceKey,
    NameId lookupScope, ColdMail& output, OrCarrierMemo* memo) {
    if (parameters.ban_disintegration) return false;
    OrImplicationSource source{};
    if (!canEvaluateOrSourceAt(mb, sourceKey, lookupScope, /*requireAndLeaf=*/true, source)) return false;
    RT_SCOPE_HERE("OR_CONJ_REFUTE_EVAL");
    const NameId sourceOriginal = packedStatementOriginal(sourceKey);
    const NameId sourceScope = packedStatementScope(sourceKey);
    auto& index = mb.orImplicationMatches;
    const NameId canonicalSource = resolveOrSourceCanonicalId(mb, index, sourceKey, lookupScope);
    const NameId sourceProofScope = canonicalSource == sourceOriginal ? sourceScope : lookupScope;

    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope stringScope(strings);

    int baseLevels[256];
    int32_t baseLevelCount = 0;
    WatchBridge sourceBridge;
    collectOrSourceLevelsAndBridge(mb, source, sourceOriginal, canonicalSource,
        lookupScope, strings, sourceBridge, baseLevels, baseLevelCount, /*assertBridgeChanged=*/true);
    const bool localRule = (source.flags & OrImplications::Local) != 0
        || (canonicalSource != sourceOriginal && sourceBridge.localEquality);

    const ScratchString sourceText = copyNameIdToScratch(mb, canonicalSource, strings);
    const ScratchString sourceValidity = copyNameIdToScratch(mb, sourceProofScope, strings);
    const ScratchString originalSourceText = copyNameIdToScratch(mb, sourceOriginal, strings);
    const ScratchString originalSourceValidity = copyNameIdToScratch(mb, sourceScope, strings);

    ScratchString leafCopies[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    StrSpan leafSpans[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    int32_t leafCount = source.leafCount;
    if (canonicalSource == sourceOriginal) {
        copySourceLeafSpansToScratch(mb, source, strings, leafCopies, leafSpans);
    } else {
        const StaticLogicalEntity* orEntity = definitions.staticImage().compiledEntity(
            extractExpressionUniversalSpan(StrSpan(sourceText)));
        assert(orEntity != nullptr && orEntity->category == EntityCategory::Or);
        const int32_t flattened = hashRuleClassifier.flattenRegistryOrLeavesScratch(
            *orEntity, StrSpan(sourceText), leafSpans,
            ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, strings);
        assert(flattened == leafCount);
        (void)flattened;
    }

    const StrSpan kHypo("_hypo_", 6);
    const int historyCap = maxOriginsCap();

    struct Candidate {
        bool valid = false;
        bool reflexive = false;
        bool localPremise = false;
        int32_t rowIdx = -1;
        NameId factProofScope = 0;
        NameId resultScope = 0;
        int32_t iteration = 0;
        OrImplicationRefuter fact{};
        StrSpan premiseText{};
    };
    const auto candidateBetter = [&](const Candidate& a, const Candidate& b) {
        if (!b.valid) return true;
        const int32_t ad = mb.nameMap.ancLen(a.resultScope);
        const int32_t bd = mb.nameMap.ancLen(b.resultScope);
        if (ad != bd) return ad < bd;
        if (a.reflexive != b.reflexive) return a.reflexive;
        if (a.localPremise != b.localPremise) return a.localPremise;
        return a.rowIdx < b.rowIdx;
    };

    bool emittedAny = false;
    for (int32_t leafIdx = 0; leafIdx < leafCount; ++leafIdx) {
        const StrSpan leaf = leafSpans[leafIdx];
        if (leaf.len == 0 || leaf.ptr[0] != '(') continue;
        const StaticLogicalEntity* part = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(leaf));
        if (part == nullptr || part->category != EntityCategory::And) continue;
        assert(part->conjunctionRefutationsPrepared
            && "evaluateConjunctionRefutations: conjunction refutations not prepared");
        if (part->conjunctionRefutations.empty()) continue;

        ScratchScope leafScope(strings);
        const StrSpan negLeaf = gl::DefinitionExpansion::negateScratch(strings, leaf);
        const NameId negLeafId = mb.nameMap.lookup(negLeaf);
        if (!parameters.compressor_mode && negLeafId != 0
            && gl::StatementKnowledge::ancestorKnown(mb, negLeafId, sourceScope, true)) {
            continue;
        }
        Candidate best{};
        forEachAndLeafRefutation(*part, leaf, strings, [&](int32_t r, StrSpan premiseSpan) {
            if (isReflexiveEqualitySpan(premiseSpan) && localRule
                && !mb.phase3IgnoresScope(sourceProofScope)) {
                const Candidate cand{true, true, false, r, sourceProofScope, sourceProofScope, 0, {}, premiseSpan};
                if (candidateBetter(cand, best)) best = cand;
            }
            const NameId premiseId = mb.nameMap.lookup(premiseSpan);
            if (premiseId == 0) return;
            const OrImplicationRefuter choice = selectOrFactRefuter(
                mb, index, premiseId, premiseId, lookupScope, arena, memo);
            if (choice.owner == 0) return;
            const NameId factProofScope = choice.canonical == packedStatementOriginal(choice.owner)
                ? packedStatementScope(choice.owner) : choice.scope;
            if (!mb.nameMap.comparable(sourceProofScope, factProofScope)) return;
            const NameId resultScope = mb.nameMap.deeperOf(sourceProofScope, factProofScope);
            if (mb.phase3IgnoresScope(resultScope)) return;
            if (!localRule && !choice.local) return;
            ScratchScope encodeScope(strings);
            const ScratchString factText = copyNameIdToScratch(mb, choice.canonical, strings);
            const ScratchString factValidity = copyNameIdToScratch(mb, factProofScope, strings);
            const IntEncodedExpr encoded = encodeExpression(
                StrSpan(factText), StrSpan(factValidity), mb.nameMap);
            const bool hasHypoResult = resultScope != NameMap::MAIN_ID
                && containsSpan(mb.nameMap.decodeView(resultScope), kHypo);
            if (hasHypoResult) {
                if (sourceProofScope != resultScope && sourceProofScope != NameMap::MAIN_ID) return;
                if (factProofScope != resultScope
                    && !(encoded.isAnchor && factProofScope == NameMap::MAIN_ID)) return;
            }
            const Candidate cand{true, false, choice.local, r, factProofScope, resultScope,
                std::max(0, encoded.maxIteration + 1), choice, premiseSpan};
            if (candidateBetter(cand, best)) best = cand;
        });
        if (!best.valid) continue;
        const NameId negLeafIdNow = mb.nameMap.lookup(negLeaf);
        if (!parameters.compressor_mode && negLeafIdNow != 0
            && gl::StatementKnowledge::ancestorKnown(mb, negLeafIdNow, best.resultScope, true)) {
            continue;
        }

        int levels[256];
        int32_t levelCount = baseLevelCount;
        for (int32_t i = 0; i < baseLevelCount; ++i) levels[i] = baseLevels[i];
        bool factRewritten = false;
        if (!best.reflexive) {
            factRewritten = mergeFactRefuterLevelsAndRewriteTwin(
                mb, best.fact, /*contributeLevels=*/true, strings, levels, levelCount);
        }
        levelCount = CaseProcessor::stripNegativeLevelsInPlace(levels, levelCount, false);
        if (mb.phase3IgnoresScope(best.resultScope)) continue;
        if (factRewritten && !parameters.compressor_mode) {
            const NameId negLeafIdAfter = mb.nameMap.lookup(negLeaf);
            if (negLeafIdAfter != 0
                && gl::StatementKnowledge::ancestorKnown(mb, negLeafIdAfter, best.resultScope, true)) {
                continue;
            }
        }
        const ScratchString resultValidity = copyNameIdToScratch(mb, best.resultScope, strings);
        bool doNotDisintegrate = false;
        if (parameters.incubator_mode && !parameters.ban_disintegration)
            doNotDisintegrate = blockIdentity.isAnchorLb(mb) || !(localRule || best.localPremise);

        if (parameters.trackHistory) {
            emitOrSourceEqualityOrigin(mb, StrSpan(originalSourceText), StrSpan(originalSourceValidity),
                sourceOriginal, canonicalSource, StrSpan(sourceText), StrSpan(sourceValidity),
                sourceBridge, historyCap);
            const int32_t ruleLen = 4 + best.premiseText.len + negLeaf.len + 1;
            char* ruleBuf = strings.allocBytes(ruleLen);
            int32_t at = 0;
            std::memcpy(ruleBuf + at, "(>[]", 4); at += 4;
            std::memcpy(ruleBuf + at, best.premiseText.ptr, static_cast<std::size_t>(best.premiseText.len));
            at += best.premiseText.len;
            std::memcpy(ruleBuf + at, negLeaf.ptr, static_cast<std::size_t>(negLeaf.len));
            at += negLeaf.len;
            ruleBuf[at++] = ')';
            assert(at == ruleLen);
            const ScratchString rule = ScratchString::wrap(strings, ruleBuf, ruleLen);
            const OriginDep ruleDep{StrSpan(sourceText), StrSpan(sourceValidity)};
            addOriginEncoded(mb.exprOriginMap, mb.originInterner, StrSpan(rule),
                StrSpan(sourceValidity), OriginTag::expansion, &ruleDep, 1, historyCap);
            mb.addMailOutOrigin(StrSpan(rule), StrSpan(sourceValidity), OriginTag::expansion,
                &ruleDep, 1, historyCap);
            const ScratchString factValidity = best.reflexive
                ? sourceValidity : copyNameIdToScratch(mb, best.factProofScope, strings);
            if (!best.reflexive) {
                copyKnownOriginVisibleAtScope(mb, best.fact.canonical, best.factProofScope, strings, historyCap);
            }
            const OriginDep impDeps[2] = {
                {StrSpan(rule), StrSpan(sourceValidity)},
                {best.premiseText, StrSpan(factValidity)}
            };
            addInternalMailOrigin(output, mb.originInterner, negLeaf,
                StrSpan(resultValidity), OriginTag::implication, impDeps, 2, historyCap);
        }
        insertInternalStatement(output, mb.nameMap, negLeaf, StrSpan(resultValidity),
            levels, levelCount);
        setInternalDisintegrationSignal(output, mb.nameMap, negLeaf, StrSpan(resultValidity),
            doNotDisintegrate, false, best.iteration, false, false, false, false);
        mb.mutatedThisBurst = true;
        emittedAny = true;
    }
    return emittedAny;
}

/// @brief Seed class-scope token postings for canonical OR lookup.
/// @details The initial pass reads each serialized class once; further calls
/// are cache hits. Class additions are handled by stageOrClassMember.
/// @param mb Owning block and current equivalence classes.
/// @param index Derived matching state on the block arena.
/// @return Void.
void OrImplicationProcessor::buildOrClassDirectory(Memory& mb,
    OrImplicationMatchIndex& index) {
    if (index.classScopesBuilt) return;
    ScratchArena& arena = workerGenScratch();
    for (int32_t id = 1; id <= mb.equivalenceClassesMap.count(); ++id) {
        const NameId scope = mb.equivalenceClassesMap.keyAt(id);
        for (int32_t j = 0; j < mb.equivalenceClassesMap.runLen(id); ++j) {
            ScratchScope scopeBytes(arena);
            int32_t length = 0;
            const char* bytes = mb.equivalenceClassesMap.peekRecordBytes(
                id, j, length, arena);
            const EquivalenceClassView cls{bytes, length};
            for (int32_t k = 0; k < cls.memberCount(); ++k)
                index.recordClassScope(cls.memberId(k), scope);
        }
    }
    index.classScopesBuilt = true;
}

/// @brief Publish a new canonical entry with its form's ordered token stream.
/// @details Tokens of the canonical form stream directly into the index
/// transaction, avoiding a temporary collection and preserving NameMap mint
/// order. The index owns all entry and reverse-token updates; this function
/// owns parsing. A spelling's own rewritten tokens are posted per view
/// (postOrViewTokens).
/// @param mb Owning block and expression interner.
/// @param index Derived matching index receiving the new entry.
/// @param key Canonical expression and effective scope.
/// @param value Settled canonical result from the existing chooser.
/// @return Void.
void OrImplicationProcessor::publishOrCanonicalCache(Memory& mb,
    OrImplicationMatchIndex& index, int64_t key, OrCanonicalCache value) {
    const StrSpan raw = mb.nameMap.decodeView(value.canonicalId);
    constexpr int32_t kMaxFastTokens = 32;
    NameId tokIds[kMaxFastTokens];
    int32_t tokCount = 0;
    bool fastAllFound = true;
    forEachSubstitutionToken(raw, [&](StrSpan token) {
        if (!fastAllFound) return;
        const NameId tid = mb.nameMap.lookup(token);
        if (tid == 0 || tokCount >= kMaxFastTokens) {
            fastAllFound = false;
            return;
        }
        tokIds[tokCount++] = tid;
    });
    if (fastAllFound) {
        index.publishCache(key, value, [&](auto&& appendToken) {
            for (int32_t i = 0; i < tokCount; ++i) appendToken(tokIds[i]);
        });
        return;
    }
    ScratchArena& strings = workerStringScratch();
    ScratchScope stringScope(strings);
    const ScratchString owned = ScratchString::copyFrom(strings, raw.ptr, raw.len);
    index.publishCache(key, value, [&](auto&& appendToken) {
        forEachSubstitutionToken(StrSpan(owned), [&](StrSpan token) {
            appendToken(mb.nameMap.encode(token));
        });
    });
}

/// @brief Whether at least one non-main class-bearing scope is live in phase 3.
/// @details Scans `index.nonMainClassScopes` when `index.nonMainClassScopeCount > 0`
/// so drains skip descendant view projections once all non-main class scopes are ignored.
/// @param mb Owning block and scope tree.
/// @param index Derived matching state.
/// @return True iff at least one non-main class-bearing scope is live in phase 3.
bool OrImplicationProcessor::hasLiveNonMainClassScope(const Memory& mb,
    const OrImplicationMatchIndex& index) const {
    if (index.nonMainClassScopeCount == 0) return false;
    for (int32_t i = 1; i <= index.nonMainClassScopes.count(); ++i) {
        if (!mb.phase3IgnoresScope(index.nonMainClassScopes.keyAt(i))) return true;
    }
    return false;
}

/// @brief Queue every user of an entry at relevant strict-descendant equality scopes.
/// @details Each user is projected by projectOrUser; queued identities are
/// stable even when view slots are later recycled.
/// @param mb Owning block and scope tree.
/// @param index Derived matching state.
/// @param cacheKey Live canonical expression and lookup scope.
/// @param mayProject Cached `hasLiveNonMainClassScope(mb, index)` flag.
/// @return Void.
void OrImplicationProcessor::projectOrCacheViews(Memory& mb,
    OrImplicationMatchIndex& index, int64_t cacheKey, bool mayProject) {
    if (!mayProject || index.nonMainClassScopeCount == 0) return;
    index.postings().forEach(orPostingKey(OrPostingKind::CacheUsers, cacheKey),
        [&](int64_t rawId) {
            const int32_t id = static_cast<int32_t>(rawId);
            const OrIndexedView view = index.views[id];
            if ((view.live & OrImplicationMatchIndex::DerivedLeaf) != 0 && view.identity.leaf != 0) return;
            projectOrUser(mb, index, id, true);
        });
}

/// @brief Queue one view at the strict-descendant scopes whose classes reach it.
/// @details A class member reaches the view through a token of its entry's
/// canonical form or through a token its own spelling adds to that form.
/// Token and class-scope postings avoid a source-by-scope product; only
/// identities without a live view are queued.
/// @param mb Owning block and scope tree.
/// @param index Derived matching state.
/// @param viewId Live view slot.
/// @param mayProject Cached `hasLiveNonMainClassScope(mb, index)` flag.
/// @return Void.
void OrImplicationProcessor::projectOrUser(Memory& mb,
    OrImplicationMatchIndex& index, int32_t viewId, bool mayProject) {
    if (!mayProject || index.nonMainClassScopeCount == 0) return;
    RT_SCOPE_HERE("OR_CACHE_PROJECT");
    const OrIndexedView view = index.views[viewId];
    assert(view.live);
    const NameId viewScope = view.identity.scope;
    const auto project = [&](int64_t token) {
        index.postings().forEach(orPostingKey(OrPostingKind::ClassScopes, token),
            [&](int64_t rawScope) {
                const NameId scope = static_cast<NameId>(rawScope);
                if (!mb.nameMap.isStrictAncestor(viewScope, scope)
                    || mb.phase3IgnoresScope(scope)) return;
                const OrViewIdentity projected = view.identity.atScope(scope);
                const int32_t* existing = index.viewIds.find(projected);
                if (existing == nullptr || *existing < 0)
                    index.projections.mint(projected);
            });
    };
    index.postings().forEach(orPostingKey(OrPostingKind::CacheTokens, view.cacheKey), project);
    index.postings().forEach(orPostingKey(OrPostingKind::ViewTokens, viewId), project);
}

/// @brief Bind an OR lookup view to the canonical entry of its spelling.
/// @details The entry is keyed by canonical expression and effective scope,
/// so spellings with one canonical form share it. An existing identity keeps
/// its view and entry, including a dirty entry awaiting the drain. A new view
/// posts its rewritten tokens and is projected to reachable descendants.
/// @param mb Owning block, equivalence classes and interners.
/// @param index Derived matching state.
/// @param identity Original owner, leaf role and effective scope.
/// @param originalId Fully instantiated complementary leaf or known fact.
/// @param mayProject Cached `hasLiveNonMainClassScope(mb, index)` flag.
/// @return The live view slot for the supplied identity.
int32_t OrImplicationProcessor::bindOrCanonicalView(Memory& mb,
    OrImplicationMatchIndex& index, OrViewIdentity identity, NameId originalId, bool mayProject) {
    assert(originalId != 0 && identity.scope != 0);
    const NameId ownerScope = static_cast<NameId>(uint64_t(identity.owner));
    assert(ownerScope == identity.scope
        || mb.nameMap.isStrictAncestor(ownerScope, identity.scope));
    const int32_t* existing = index.viewIds.find(identity);
    if (existing != nullptr && *existing >= 0) {
        assert(index.views[*existing].originalId == originalId);
        return *existing;
    }
    const int64_t cacheKey = ensureOrCanonicalCache(mb, index, originalId, identity.scope);
    const int32_t id = index.bindView(identity, cacheKey, originalId);
    postOrViewTokens(mb, index, id, originalId, static_cast<NameId>(uint64_t(cacheKey) >> 32));
    if (mayProject) projectOrUser(mb, index, id, true);
    return id;
}

/// @brief Reuse or create the canonical entry of an expression at a scope.
/// @details One text-only canonicalization (canonicalOrFormIdFast) finds the
/// entry; every spelling with that canonical form at the scope shares it and
/// its token postings, scalar facts and derived OR leaf views alike.
/// @param mb Owning block, classes and interners.
/// @param index Derived matching state.
/// @param originalId Original whole expression in NameMap space.
/// @param scopeId Effective lookup scope.
/// @return Packed canonical-expression/effective-scope entry key.
int64_t OrImplicationProcessor::ensureOrCanonicalCache(Memory& mb,
    OrImplicationMatchIndex& index, NameId originalId, NameId scopeId) {
    assert(originalId != 0 && scopeId != 0);
    buildOrClassDirectory(mb, index);
    constexpr int32_t kMaxFastTokens = 32;
    NameId fastToks[kMaxFastTokens];
    int32_t fastTokCount = 0;
    bool fastAllFound = true;
    const NameId canonicalId = canonicalOrFormIdFast(mb, originalId, scopeId,
        fastToks, fastTokCount, fastAllFound);
    const int64_t cacheKey = packInt32Pair(canonicalId, scopeId);
    if (!index.cacheLive(cacheKey)) {
        RT_SCOPE_HERE("OR_CACHE_FRESH");
        const int32_t templateId = canonicalId;
        if (canonicalId == originalId && fastAllFound) {
            index.publishCache(cacheKey, OrCanonicalCache{canonicalId, templateId, 0, 0},
                [&](auto&& appendToken) {
                    for (int32_t i = 0; i < fastTokCount; ++i) appendToken(fastToks[i]);
                });
        } else {
            publishOrCanonicalCache(mb, index, cacheKey,
                OrCanonicalCache{canonicalId, templateId, 0, 0});
        }
    }
    return cacheKey;
}

/// @brief Canonical NameMap id of an expression at a scope, optionally returning its scanned token ids.
/// @details Scans substitution tokens once over `canonicalMemberRepresentatives`
/// before falling back to `canonicalFormAtScope`.
/// @param mb Owning block with initialized canonical classes.
/// @param originalId Minted original expression.
/// @param scopeId Effective lookup scope.
/// @param fastToks Optional caller buffer of up to 32 token ids from `originalId`.
/// @param fastTokCount Receives number of token ids stored in @p fastToks.
/// @param fastAllFound Set to true iff every substitution token of `originalId` was found in @p fastToks.
/// @return The original id when it is canonical, else the id of its canonical text.
NameId OrImplicationProcessor::canonicalOrFormIdFast(Memory& mb, NameId originalId, NameId scopeId,
    NameId* fastToks, int32_t& fastTokCount, bool& fastAllFound) {
    assert(originalId != 0 && scopeId != 0);
    fastTokCount = 0;
    fastAllFound = false;
    const int32_t bucketId = mb.canonicalEquivalenceClassesMap.lookup(scopeId);
    if (bucketId == 0 || mb.canonicalEquivalenceClassesMap.runLen(bucketId) == 0) return originalId;
    RT_SCOPE_HERE("OR_CACHE_FORM");
    const StrSpan textView = mb.nameMap.decodeView(originalId);
    StrSpan body = textView;
    if (body.len > 0 && body.ptr[0] == '!') body = StrSpan(body.ptr + 1, body.len - 1);
    if (startsWithSpan(body, "(Anchor", 7) || startsWithSpan(body, "Anchor", 6)) return originalId;
    if (containsSpan(textView, StrSpan("[", 1))) {
        constexpr int32_t kMaxFastTokens = 32;
        bool needsFullCanon = false;
        bool collectAll = fastToks != nullptr;
        int32_t count = 0;
        forEachSubstitutionToken(textView, [&](StrSpan token) {
            const NameId tid = mb.nameMap.lookup(token);
            if (collectAll) {
                if (tid != 0 && count < kMaxFastTokens) fastToks[count++] = tid;
                else collectAll = false;
            }
            if (needsFullCanon || tid == 0) return;
            const int64_t* rec = mb.lbMemory.canonicalMemberRepresentatives.find(
                packStatementKey(tid, scopeId));
            if (rec == nullptr) return;
            const NameId normal = canonicalRecordNormal(*rec);
            if (normal == 0) return;
            if (normal != tid || mb.intWeakVariables.contains(packStatementKey(normal, scopeId)))
                needsFullCanon = true;
        });
        if (!needsFullCanon) {
            fastTokCount = count;
            fastAllFound = collectAll;
            return originalId;
        }
    }
    ScratchArena& strings = workerStringScratch();
    ScratchScope canonicalScope(strings);
    const StrSpan scopeView = mb.nameMap.decodeView(scopeId);
    int32_t levelCount = 0;
    const CanonicalForm canonical = canonicalizer.canonicalFormAtScope(textView,
        scopeView, mb, strings, nullptr, levelCount, 0, true, false, false);
    return canonical.changed ? mb.nameMap.encode(canonical.text) : originalId;
}

/// @brief Canonical NameMap id of an expression at a scope for OR lookup.
/// @details A text-only call of the shared chooser with the OR equality and
/// inequality opt-in: no justifiers, locality or levels are built. The text
/// equals the form canonicalWatchFormAt produces with evidence.
/// @param mb Owning block with initialized canonical classes.
/// @param originalId Minted original expression.
/// @param scopeId Effective lookup scope.
/// @return The original id when it is canonical, else the id of its canonical text.
NameId OrImplicationProcessor::canonicalOrFormId(Memory& mb, NameId originalId, NameId scopeId) {
    int32_t fastTokCount = 0;
    bool fastAllFound = false;
    return canonicalOrFormIdFast(mb, originalId, scopeId, nullptr, fastTokCount, fastAllFound);
}

/// @brief Whether the equalities rewriting a spelling into its entry's form are local.
/// @details Computed when a firing considers the spelling, from the current
/// classes, with the lookup canonicalization of canonicalWatchFormAt. The
/// rewritten text must be the entry's canonical form.
/// @param mb Owning block with initialized canonical classes.
/// @param originalId A spelling that differs from the canonical form.
/// @param scopeId The entry's effective scope.
/// @param canonicalId The entry's canonical form.
/// @return True when an applied equality is this block's own.
/// @invariant Every spelling of an entry rewrites to the entry's canonical form.
bool OrImplicationProcessor::rewriteLocalAt(Memory& mb, NameId originalId,
    NameId scopeId, NameId canonicalId) {
    RT_SCOPE_HERE("OR_REWRITE_LOCALITY");
    assert(originalId != 0 && scopeId != 0 && originalId != canonicalId);
    ScratchArena& strings = workerStringScratch();
    ScratchScope canonicalScope(strings);
    WatchBridge bridge;
    int32_t levelCount = 0;
    watchProcessor.canonicalWatchFormAt(mb, originalId, scopeId, strings,
        bridge, nullptr, levelCount, 0, true, false);
    assert(bridge.changed && mb.nameMap.lookup(bridge.text) == canonicalId
        && "an OR entry's spelling rewrites to the entry's canonical form");
    return bridge.localEquality;
}

/// @brief Post the substitution tokens a view's spelling adds to its canonical form.
/// @details Both texts are copied before token ids are minted. A canonical
/// spelling adds no token. These tokens let a class change on a rewritten
/// member dirty the entry or project only this view.
/// @param mb Owning block and NameMap.
/// @param index Derived matching state.
/// @param viewId Live view slot of the spelling.
/// @param originalId The view's original expression.
/// @param canonicalId Canonical form of the view's entry.
/// @return Void.
void OrImplicationProcessor::postOrViewTokens(Memory& mb, OrImplicationMatchIndex& index,
    int32_t viewId, NameId originalId, NameId canonicalId) {
    assert(originalId != 0 && canonicalId != 0);
    if (originalId == canonicalId) return;   // a canonical spelling adds no token
    ScratchArena& strings = workerStringScratch();
    ScratchScope tokenScope(strings);
    const StrSpan originalView = mb.nameMap.decodeView(originalId);
    const ScratchString original = ScratchString::copyFrom(strings, originalView.ptr, originalView.len);
    const StrSpan canonicalView = mb.nameMap.decodeView(canonicalId);
    const ScratchString canonical = ScratchString::copyFrom(strings, canonicalView.ptr, canonicalView.len);
    index.addViewTokens(viewId, [&](auto&& appendToken) {
        forEachSubstitutionToken(StrSpan(original), [&](StrSpan token) {
            bool shared = false;
            forEachSubstitutionToken(StrSpan(canonical), [&](StrSpan other) {
                if (equalSpans(token, other)) shared = true;
            });
            if (!shared) appendToken(mb.nameMap.encode(token));
        });
    });
}

/// @brief Derive ordered complementary views from one canonical whole OR.
/// @details Canonicalizing the parent rewrites all argument occurrences,
/// including equality leaves; refuter views use the same equality opt-in.
/// The compiled registry supplies the existing ordered flattening operation.
/// When `HasAndLeaf` is set and `!parameters.ban_disintegration`, this also
/// binds one `OrViewIdentity::conjRefutation` watch view per prepared
/// conjunction-refutation member template on the same canonical entry
/// (D-1166).
/// @param mb Owning block and admitted source store.
/// @param index Derived matching state.
/// @param sourceKey Active original OR and source validity.
/// @param scopeId Effective lookup scope at or below the source scope.
/// @param mayProject Cached `hasLiveNonMainClassScope(mb, index)` flag.
/// @return True when the source's leaf views were bound anew at @p scopeId.
bool OrImplicationProcessor::bindOrSourceViews(Memory& mb,
    OrImplicationMatchIndex& index, int64_t sourceKey, NameId scopeId, bool mayProject) {
    RT_SCOPE_HERE("OR_SOURCE_VIEWS");
    const OrImplicationSource* found = mb.orImplications.find(sourceKey);
    assert(found != nullptr);
    const OrImplicationSource sourceRecord = *found;
    const int32_t leafStart = sourceRecord.leafStart;
    const int32_t leafCount = sourceRecord.leafCount;
    const bool bindConj = !parameters.ban_disintegration
        && (sourceRecord.flags & OrImplications::HasAndLeaf) != 0;
    const NameId original = packedStatementOriginal(sourceKey);
    const NameId sourceScope = packedStatementScope(sourceKey);
    assert(scopeId == sourceScope || mb.nameMap.isStrictAncestor(sourceScope, scopeId));
    // The leaf views of one source at one scope exist together and share an
    // entry; existing views keep theirs until the drain settles or moves it.
    const int32_t* firstLeaf = index.viewIds.find(OrViewIdentity::sourceLeaf(sourceKey, scopeId, 0));
    const bool fresh = firstLeaf == nullptr || *firstLeaf < 0;
    const int64_t cacheKey = fresh ? ensureOrCanonicalCache(mb, index, original, scopeId)
        : index.views[*firstLeaf].cacheKey;
    const OrCanonicalCache* cache = index.caches().find(cacheKey);
    assert(cache != nullptr && cache->templateId != 0);
    const NameId canonical = cache->canonicalId;
    const auto bindSourceLeafView = [&](int32_t leafIndex, NameId canonicalLeafId) -> int32_t {
        const OrViewIdentity identity = OrViewIdentity::sourceLeaf(sourceKey, scopeId, leafIndex);
        if (!fresh) {
            const int32_t* existing = leafIndex == 0 ? firstLeaf : index.viewIds.find(identity);
            assert(existing != nullptr && *existing >= 0
                && "a source's leaf views at one scope exist together");
        }
        return index.bindView(identity, cacheKey, original, canonicalLeafId, canonicalLeafId);
    };
    const auto bindConjViews = [&](const StrSpan* leafSpans, int32_t count, ScratchArena& strings) {
        if (!bindConj) return;
        int32_t conjIdx = 0;
        for (int32_t leafIdx = 0; leafIdx < count; ++leafIdx) {
            const StrSpan leaf = leafSpans[leafIdx];
            if (leaf.len == 0 || leaf.ptr[0] != '(') continue;
            const StaticLogicalEntity* part =
                definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(leaf));
            if (part == nullptr || part->category != EntityCategory::And) continue;
            forEachAndLeafRefutation(*part, leaf, strings,
                [&](int32_t, StrSpan premiseClean) {
                    const NameId premiseId = mb.nameMap.encode(premiseClean);
                    index.bindView(OrViewIdentity::conjRefutation(sourceKey, scopeId, conjIdx++),
                        cacheKey, original, premiseId, premiseId);
                });
        }
    };
    if (canonical == original) {
        for (int32_t i = 0; i < leafCount; ++i) {
            const int32_t id = bindSourceLeafView(
                i, mb.orImplications.leaves[leafStart + i].complementId);
            if (fresh && mayProject && i == 0) projectOrUser(mb, index, id, true);
        }
        if (bindConj) {
            ScratchArena& strings = workerStringScratch();
            ScratchScope stringScope(strings);
            ScratchString leafCopies[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            StrSpan leafSpans[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            copySourceLeafSpansToScratch(mb, sourceRecord, strings, leafCopies, leafSpans);
            bindConjViews(leafSpans, leafCount, strings);
        }
        return fresh;
    }
    ScratchArena& strings = workerStringScratch();
    ScratchScope stringScope(strings);
    const ScratchString text = copyNameIdToScratch(mb, canonical, strings);
    const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(StrSpan(text)));
    assert(entity != nullptr && entity->category == EntityCategory::Or);
    StrSpan leaves[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    const int32_t count = hashRuleClassifier.flattenRegistryOrLeavesScratch(*entity, StrSpan(text),
        leaves, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, strings);
    assert(count == leafCount);
    for (int32_t i = 0; i < count; ++i) {
        const StrSpan complement = gl::DefinitionExpansion::negateScratch(strings, leaves[i]);
        const NameId canonicalLeaf = mb.nameMap.encode(complement);
        const int32_t id = bindSourceLeafView(i, canonicalLeaf);
        if (!fresh || i != 0) continue;
        postOrViewTokens(mb, index, id, original, canonical);
        if (mayProject) projectOrUser(mb, index, id, true);
    }
    bindConjViews(leaves, count, strings);
    return fresh;
}

/// @brief Stage the canonical work affected by one class member.
/// @details A class at or above an entry dirties that entry once. A class below
/// an entry projects all its users when the member is a token of the canonical
/// form, and only the users whose spelling adds the member otherwise; sibling
/// scopes never combine.
/// @param mb Owning block and validity tree.
/// @param index Derived matching state with its class directory built.
/// @param memberId Merged class member in NameMap space.
/// @param scopeId Validity of the merged class.
/// @param invalidate Whether to invalidate visible caches in addition to new scope projections.
/// @return Void.
void OrImplicationProcessor::stageOrClassMember(Memory& mb,
    OrImplicationMatchIndex& index, NameId memberId, NameId scopeId, bool invalidate) {
    assert(index.classScopesBuilt && memberId != 0 && scopeId != 0);
    const bool newScope = index.recordClassScope(memberId, scopeId);
    if (!newScope && !invalidate) return;
    // Dirties an entry the class can rewrite; reports whether it projects instead.
    const auto stage = [&](int64_t cacheKey) {
        const NameId cacheScope = static_cast<NameId>(uint64_t(cacheKey));
        if (cacheScope == scopeId || mb.nameMap.isStrictAncestor(scopeId, cacheScope)) {
            if (invalidate) index.markCacheDirty(cacheKey);
            return false;
        }
        return mb.nameMap.isStrictAncestor(cacheScope, scopeId) && !mb.phase3IgnoresScope(scopeId);
    };
    index.postings().forEach(orPostingKey(OrPostingKind::TokenCaches, memberId),
        [&](int64_t cacheKey) {
            if (!stage(cacheKey)) return;
            index.postings().forEach(orPostingKey(
                OrPostingKind::CacheUsers, cacheKey), [&](int64_t rawId) {
                    const OrIndexedView view = index.views[static_cast<int32_t>(rawId)];
                    assert(view.live);
                    if ((view.live & OrImplicationMatchIndex::DerivedLeaf) != 0
                        && view.identity.leaf != 0) return;
                    index.projections.mint(view.identity.atScope(scopeId));
                });
        });
    index.postings().forEach(orPostingKey(OrPostingKind::TokenViews, memberId),
        [&](int64_t rawId) {
            const OrIndexedView view = index.views[static_cast<int32_t>(rawId)];
            assert(view.live);
            if (stage(view.cacheKey)) index.projections.mint(view.identity.atScope(scopeId));
        });
}

/// @brief Settle dirty entries and affected descendant views before matching.
/// @details A dirty entry canonicalizes its own canonical text once. An
/// unchanged form settles in place; a moved form moves every user to the
/// entry of the new form, merging with a live one, and its sources rebind
/// their leaves. Decoded ordering makes canonical-name creation independent
/// of posting order. No stored known fact or premise registry is changed.
/// @param mb Owning block, equivalence classes and interners.
/// @param index Derived matching state and its deduplicated pending work.
/// @param mayProject Cached `hasLiveNonMainClassScope(mb, index)` flag.
/// @return Number of dirty entries sent through the shared canonical chooser.
int32_t OrImplicationProcessor::refreshOrCanonicalViews(Memory& mb,
    OrImplicationMatchIndex& index, bool mayProject) {
    ScratchArena& arena = workerGenScratch();
    ScratchScope workScope(arena);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<int64_t> cacheKeys(&arena, &dirty);
    PagedVector<OrViewIdentity> projections(&arena, &dirty);
    PagedVector<int32_t> users(&arena, &dirty);
    TypedColdSet<int64_t> sourceOwners(&arena, &dirty);
    int32_t canonicalized = 0;
    const auto pairLess = [&](int64_t a, int64_t b) {
        return comparePackedStatementKeys(mb, a, b);
    };
    while (!index.dirtyCaches.empty() || !index.projections.empty()) {
        cacheKeys.clear();
        for (int32_t i = 1; i <= index.dirtyCaches.count(); ++i)
            cacheKeys.push_back(index.dirtyCaches.keyAt(i));
        index.dirtyCaches.resetToFresh();
        {
            const auto less = [&](int32_t a, int32_t b) {
                return pairLess(cacheKeys[a], cacheKeys[b]);
            };
            PagedSortedOrdinals<decltype(less)> order(arena, cacheKeys.size(), less, 1024);
            for (int32_t i = 0; i < cacheKeys.size(); ++i) {
                const int64_t cacheKey = cacheKeys[order.next()];
                const OrCanonicalCache* found = index.caches().find(cacheKey);
                if (found == nullptr || found->templateId == 0) continue;
                const OrCanonicalCache previous = *found;
                // A retired cache can be recreated canonically before its
                // old queued update drains; that work is already complete.
                if (previous.dirty == 0) continue;
                assert(previous.dirty == 1);
                const NameId canonical = static_cast<NameId>(uint64_t(cacheKey) >> 32);
                const NameId scope = static_cast<NameId>(uint64_t(cacheKey));
                // Every spelling of the entry has this form, so the entry's own
                // text yields their common form under the current classes.
                const NameId moved = canonicalOrFormId(mb, canonical, scope);
                ++canonicalized;
                if (moved == canonical) {
                    index.settleCache(cacheKey);
                    projectOrCacheViews(mb, index, cacheKey, mayProject);
                    continue;
                }
                const int64_t target = packInt32Pair(moved, scope);
                if (!index.cacheLive(target)) {
                    const int32_t templateId = moved;
                    publishOrCanonicalCache(mb, index, target,
                        OrCanonicalCache{moved, templateId, 0, 0});
                }
                users.clear();
                sourceOwners.resetToFresh();
                index.postings().forEach(orPostingKey(OrPostingKind::CacheUsers, cacheKey),
                    [&](int64_t id) {
                        users.push_back(static_cast<int32_t>(id));
                        const OrIndexedView view = index.views[static_cast<int32_t>(id)];
                        if ((view.live & OrImplicationMatchIndex::DerivedLeaf) != 0)
                            sourceOwners.mint(view.identity.owner);
                    });
                for (int32_t j = 0; j < users.size(); ++j) {
                    const int32_t uid = users[j];
                    const OrIndexedView uview = index.views[uid];
                    const bool skipTokens =
                        (uview.live & OrImplicationMatchIndex::DerivedLeaf) != 0
                        && uview.identity.leaf != 0;
                    if (!skipTokens) index.eraseViewTokens(uid, arena);
                    index.moveView(uid, target);
                    if (!skipTokens) postOrViewTokens(mb, index, uid, uview.originalId, moved);
                }
                index.retireCache(cacheKey, arena);
                for (int32_t j = 1; j <= sourceOwners.count(); ++j)
                    bindOrSourceViews(mb, index, sourceOwners.keyAt(j), scope, mayProject);
                projectOrCacheViews(mb, index, target, mayProject);
            }
        }
        projections.clear();
        for (int32_t i = 1; i <= index.projections.count(); ++i)
            projections.push_back(index.projections.keyAt(i));
        index.projections.resetToFresh();
        const auto less = [&](int32_t a, int32_t b) {
            const OrViewIdentity x = projections[a], y = projections[b];
            if (x.owner != y.owner) return pairLess(x.owner, y.owner);
            if (x.scope != y.scope)
                return compareSpans(mb.nameMap.decodeView(x.scope), mb.nameMap.decodeView(y.scope)) < 0;
            return x.leaf < y.leaf;
        };
        PagedSortedOrdinals<decltype(less)> order(arena, projections.size(), less, 1024);
        for (int32_t i = 0; i < projections.size(); ++i) {
            const OrViewIdentity identity = projections[order.next()];
            if (mb.phase3IgnoresScope(identity.scope)) continue;
            const int32_t* existing = index.viewIds.find(identity);
            if (existing != nullptr && *existing >= 0) continue;
            NameId original = 0;
            bool derivedLeaf = false;
            index.postings().forEach(orPostingKey(OrPostingKind::OwnerViews, identity.owner),
                [&](int64_t rawId) {
                    const OrIndexedView view = index.views[static_cast<int32_t>(rawId)];
                    if (view.identity.leaf != identity.leaf
                        || !mb.nameMap.isStrictAncestor(view.identity.scope, identity.scope)) return;
                    assert(original == 0 || original == view.originalId);
                    original = view.originalId;
                    derivedLeaf = (view.live & OrImplicationMatchIndex::DerivedLeaf) != 0;
                });
            // Queued work whose last owner was retired has no remaining view.
            if (original == 0) continue;
            if (derivedLeaf)
                bindOrSourceViews(mb, index, identity.owner, identity.scope, mayProject);
            else
                bindOrCanonicalView(mb, index, identity, original, mayProject);
        }
    }
    index.maintain();
    return canonicalized;
}
}
