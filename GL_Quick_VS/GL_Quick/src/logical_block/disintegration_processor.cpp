/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include <fstream>
#include "../compiler/definition_expansion.hpp"
#include "../compiler/compact_expression_syntax.hpp"
#include "../compiler/implication_builder.hpp"
#include "../infra/rt_tracker.hpp"
#include "disintegration_processor.hpp"
#include "or_introduction_rules.hpp"
#include "disintegration_shots.hpp"
#include "scope_syntax.hpp"
#include "theorem_store.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <optional>
#include <type_traits>
namespace gl {

/// @brief Record a disintegration-produced origin row into block history, arrival capture, and mailOut.
/// @details No-ops when global `parameters.trackHistory` or caller `trackHistoryLocal` is false (suppressing orphan origins on speculative passes). When `recordCapture && mb.theoremStoreBlock` and an arrival capture is active, forwards to `StoreArrivalCapture::recordDisintOrigin` with @p toMailOut. Always records into `mb.exprOriginMap` capped by `maxOriginsCap()`, and mirrors into `mb.mailOut` when @p toMailOut is true (I-26 / D-274).
/// @param mb Target logic block receiving origin history and optional `mailOut`.
/// @param expression Canonical expression span naming the target fact.
/// @param validityName Validity scope name for the target fact.
/// @param tag Origin derivation tag.
/// @param dependencies Antecedent dependency array (may be null when @p dependencyCount is 0).
/// @param dependencyCount Number of entries in @p dependencies.
/// @param trackHistoryLocal Caller-local history gate; false suppresses recording.
/// @param recordCapture Whether to notify an active `StoreArrivalCapture` when @p mb is the theorem-store block.
/// @param toMailOut Whether to mirror the origin row to `mb.mailOut` and flag arrival capture `toMailOut`.
/// @return Nothing.
void DisintegrationProcessor::emitDisintOrigin(Memory& mb, StrSpan expression, StrSpan validityName,
    OriginTag tag, const OriginDep* dependencies, int32_t dependencyCount,
    bool trackHistoryLocal, bool recordCapture, bool toMailOut) const {
    // I-26 / D-274: mailOut mirrors origin history; trackHistoryLocal suppresses orphan origins on speculative passes.
    if (!parameters.trackHistory || !trackHistoryLocal) return;
    if (recordCapture && mb.theoremStoreBlock) {
        if (StoreArrivalCapture* capture = TheoremStore::activeArrivalCapture())
            capture->recordDisintOrigin(expression, validityName, tag, dependencies, dependencyCount, toMailOut);
    }
    const int cap = maxOriginsCap();
    addOriginEncoded(mb.exprOriginMap, mb.originInterner, expression, validityName,
        tag, dependencies, dependencyCount, cap);
    if (toMailOut)
        mb.addMailOutOrigin(expression, validityName, tag, dependencies, dependencyCount, cap);
}

/// @brief Shared explicit-stack depth-first walk for contraposition auxiliary compacts.
/// @details Unifies `collectContrapositionProducts` (`leanKeys == false`, non-null @p memoryBlock) and `collectContrapositionKeys` (`leanKeys == true`, null @p memoryBlock) using a trivially destructible `StrSpan`-based frame arena-rewound on pop. In lean mode, emits only child and ensure records with positional `pairN = min(formalN, actualN)` matching and stops when `prepared != addMissingUScratch(compact)`. In full mode, records full compilation, grouping, contraposition, supporting-helper, OR-introduction, and expansion origins and full-bind implication rules.
/// @param instance          Fixed-argument source-family instance.
/// @param ownerKey          Current collected statement key.
/// @param memoryBlock       Target logic block in full mode, or null in lean mode (asserted to match @p leanKeys).
/// @param collected         Scratch products of this disintegration traversal.
/// @param validityName      Exact source scope (unused in lean mode).
/// @param trackHistoryLocal Whether publication history is enabled (false in lean mode).
/// @param leanKeys          True for lean discover-pass key collection; false for full publication.
/// @return Nothing.
/// @invariant Heap-free; zero recursion; nesting depth at most 64 (asserted); `ContraFrame` is trivially destructible with no upfront array zero-initialization.
/// @see collectContrapositionProducts, collectContrapositionKeys, emitOrIntroductionRules.
void DisintegrationProcessor::collectContrapositionWalk(StrSpan instance, StrSpan ownerKey,
    Memory* memoryBlock, CollectedArena& collected, StrSpan validityName,
    bool trackHistoryLocal, bool leanKeys) const {
    assert(leanKeys == (memoryBlock == nullptr));
    const StaticLogicalEntity* rootOwner =
        this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(instance));
    assert(rootOwner != nullptr);
    if (rootOwner->contrapositives.empty() && rootOwner->supportingImplications.empty()) return;

    const auto runWalk = [&]() {
    ScratchArena& arena = workerStringScratch();
    ScratchArena& containers = workerGenScratch();
    ScratchScope rootFrame(arena);
    ScratchScope rootGenFrame(containers);

    const auto recordHistory = [&](StrSpan expression, OriginTag tag,
                                   const OriginDep* dependencies, int32_t n) {
        assert(!leanKeys && memoryBlock != nullptr);
        emitDisintOrigin(*memoryBlock, expression, validityName, tag, dependencies, n,
            trackHistoryLocal, /*recordCapture=*/true, /*toMailOut=*/true);
    };

    const auto expand = [&](StrSpan compact) -> ScratchString {
        const StaticLogicalEntity* entity =
            this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(compact));
        assert(entity && entity->category == EntityCategory::Implication && entity->elements.size() >= 2
            && entity->elements.size() <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
        StrReplacement replacements[ExecutionParameters::MAX_ARITY];
        const int32_t arity = bindSignatureArgs(entity->signature, compact, replacements);
        StrSpan elements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        const int32_t elementCount = entity->elements.size();
        for (int32_t i = 0; i < elementCount; ++i)
            elements[i] = replaceKeysScratch(arena, entity->elements[i], replacements, arity);
        return gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
            arena, elements, elementCount - 1, elements[elementCount - 1]);
    };

    struct ContraFrame {
        const StaticLogicalEntity* owner;
        StrSpan ownerKey;
        StrReplacement ownerArguments[ExecutionParameters::MAX_ARITY];
        int32_t count;
        LbArena::Mark frameMark;
        LbArena::Mark itemMark;
        bool hasItemMark;
        bool inContrapositives;
        bool supportingComposed;
        int32_t idx;
        int32_t contraStep;
        StrSpan supportingSourceExpanded;
        StrSpan pendingSourceCompact;
        StrSpan pendingReverseCompact;
        StrSpan pendingReverseCarrier;
        StrSpan pendingSourceHistory;
    };
    static_assert(std::is_trivially_destructible<ContraFrame>::value,
        "collectContrapositionWalk: frames are dropped by rewinding the arena");
    static_assert(alignof(ContraFrame) <= 16, "ContraFrame alignment exceeds LbArena::alloc cap");

    constexpr int32_t kMaxContraDepth = 64;
    ContraFrame* frames[kMaxContraDepth];
    LbArena::Mark frameGenMarks[kMaxContraDepth];
    int32_t sp = -1;

    const auto pushFrame = [&](const StaticLogicalEntity* frameOwner, StrSpan frameInstance,
                               StrSpan frameOwnerKey) -> bool {
        assert(frameOwner != nullptr);
        if (frameOwner->contrapositives.empty() && frameOwner->supportingImplications.empty()) return false;
        assert(sp + 1 < kMaxContraDepth && "collectContrapositionWalk: nesting depth exceeds cap");
        const int32_t nextIdx = sp + 1;
        frameGenMarks[nextIdx] = containers.mark();
        const LbArena::Mark fm = arena.mark();
        void* raw = containers.resolve(containers.alloc(
            static_cast<int32_t>(sizeof(ContraFrame)), static_cast<int32_t>(alignof(ContraFrame))));
        ContraFrame* nf = new (raw) ContraFrame;
        nf->owner = frameOwner;
        nf->ownerKey = frameOwnerKey;
        nf->count = bindSignatureArgs(frameOwner->signature, frameInstance, nf->ownerArguments);
        nf->frameMark = fm;
        nf->itemMark = LbArena::Mark{};
        nf->hasItemMark = false;
        nf->inContrapositives = frameOwner->supportingImplications.empty();
        nf->supportingComposed = false;
        nf->idx = 0;
        nf->contraStep = 0;
        nf->supportingSourceExpanded = StrSpan();
        nf->pendingSourceCompact = StrSpan();
        nf->pendingReverseCompact = StrSpan();
        nf->pendingReverseCarrier = StrSpan();
        nf->pendingSourceHistory = StrSpan();
        if (!nf->inContrapositives) {
            nf->supportingComposed = !frameOwner->composedSupportingImplications.empty();
            assert(!nf->supportingComposed
                || frameOwner->composedSupportingImplications.size() == frameOwner->supportingImplications.size());
            if (!leanKeys) {
                RT_SCOPE_HERE("CONTRA_SUPPORTING");
                const ScratchString sourceCompact = replaceKeysScratch(
                    arena, frameOwner->signature, nf->ownerArguments, nf->count);
                nf->supportingSourceExpanded = StrSpan(expand(StrSpan(sourceCompact)));
                const OriginDep ownerDependency{ frameOwnerKey, validityName };
                recordHistory(nf->supportingSourceExpanded, OriginTag::expansion, &ownerDependency, 1);
            }
        }
        frames[nextIdx] = nf;
        sp = nextIdx;
        return true;
    };

    const auto popFrame = [&]() {
        assert(sp >= 0);
        arena.rewind(frames[sp]->frameMark);
        containers.rewind(frameGenMarks[sp]);
        --sp;
    };

    const auto publishAndMaybePush = [&](StrSpan parentOwnerKey, StrSpan compact, StrSpan carrier,
                                         StrSpan expanded) -> bool {
        if (leanKeys) {
            collected.insertChild(parentOwnerKey, carrier);
            assert(compact.len > 1 && compact.ptr[0] == '('
                && "collectContrapositionWalk: a contraposition compact is positive");
            const StaticLogicalEntity* entity =
                this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(compact));
            assert(entity && entity->category == EntityCategory::Implication && entity->elements.size() >= 2
                && entity->elements.size() <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
            StrSpan formal[ExecutionParameters::MAX_ARITY], actual[ExecutionParameters::MAX_ARITY];
            const int32_t formalN = getArgsSpans(entity->signature, formal, ExecutionParameters::MAX_ARITY);
            const int32_t actualN = getArgsSpans(compact, actual, ExecutionParameters::MAX_ARITY);
            const int32_t pairN = formalN < actualN ? formalN : actualN;
            StrReplacement pairs[ExecutionParameters::MAX_ARITY];
            for (int32_t i = 0; i < pairN; ++i) pairs[i] = StrReplacement{ formal[i], actual[i] };
            const ScratchString prepared = replaceKeysScratch(arena, entity->signature, pairs, pairN);
            const ScratchString added = gl::DefinitionExpansion::addMissingUScratch(arena, compact);
            const ScratchString key = gl::DefinitionExpansion::removeUPrefixScratch(arena, StrSpan(added));
            collected.ensureKey(StrSpan(key));
            if (!equalSpans(StrSpan(prepared), StrSpan(added))) return false;
            return pushFrame(entity, StrSpan(prepared), StrSpan(key));
        }

        RT_SCOPE_HERE("CONTRA_PUBLISH");
        {
            RT_SCOPE_HERE("CONTRA_PUBLISH_HISTORY");
            const OriginDep source{ expanded, validityName };
            recordHistory(carrier, OriginTag::compilation, &source, 1);
        }
        collected.insertChild(parentOwnerKey, carrier);
        {
            const ScratchString addedCompact = gl::DefinitionExpansion::addMissingUScratch(arena, compact);
            assert(equalSpans(StrSpan(addedCompact), compact)
                && "collectContrapositionWalk: auxiliary implication compact missing expected u_ prefix");
            (void)addedCompact;
        }
        assert(compact.len > 1 && compact.ptr[0] == '('
            && "collectContrapositionWalk: auxiliary carrier must be positive");
        const StaticLogicalEntity* impEntity =
            this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(compact));
        assert(impEntity != nullptr && impEntity->category == EntityCategory::Implication
            && impEntity->elements.size() >= 2
            && impEntity->elements.size() <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
            && "collectContrapositionWalk: auxiliary carrier must be a compiled implication");

        StrReplacement impArgs[ExecutionParameters::MAX_ARITY];
        const int32_t impArity = bindSignatureArgs(impEntity->signature, compact, impArgs);
        StrSpan impElems[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        const int32_t impElemN = impEntity->elements.size();
        for (int32_t i = 0; i < impElemN; ++i)
            impElems[i] = replaceKeysScratch(arena, impEntity->elements[i], impArgs, impArity);

        collected.ensureKey(carrier);
        const int32_t keyCount = impElemN - 1;
        const ScratchString reconstructed = gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
            arena, impElems, keyCount, impElems[impElemN - 1]);
        collected.insertImpl(carrier, StrSpan(reconstructed), validityName);
        emitOrIntroductionRules(*memoryBlock, collected, carrier, impElems, keyCount,
            validityName, carrier, true, trackHistoryLocal, arena);

        if (parameters.trackHistory && trackHistoryLocal) {
            RT_SCOPE_HERE("CORE_EXPANSION_HISTORY");
            const OriginDep expDeps[1] = { { carrier, validityName } };
            emitDisintOrigin(*memoryBlock, StrSpan(reconstructed), validityName,
                OriginTag::expansion, expDeps, 1, trackHistoryLocal, true, true);
        }
        return pushFrame(impEntity, compact, carrier);
    };

    const bool pushed = pushFrame(rootOwner, instance, ownerKey);
    assert(pushed && "collectContrapositionWalk: the root owner has compacts");
    (void)pushed;
    while (sp >= 0) {
        ContraFrame& f = *frames[sp];
        if (!f.inContrapositives) {
            if (f.hasItemMark) {
                arena.rewind(f.itemMark);
                f.hasItemMark = false;
            }
            if (f.idx >= f.owner->supportingImplications.size()) {
                f.inContrapositives = true;
                f.idx = 0;
                f.contraStep = 0;
                continue;
            }
            const int32_t i = f.idx++;
            f.itemMark = arena.mark();
            f.hasItemMark = true;
            const ScratchString compact = replaceKeysScratch(
                arena,
                f.supportingComposed ? f.owner->composedSupportingImplications[i]
                                     : f.owner->supportingImplications[i],
                f.ownerArguments, f.count);
            const ScratchString carrier = gl::DefinitionExpansion::removeUPrefixScratch(arena, StrSpan(compact));
            if (collected.isEnsured(StrSpan(carrier))) {
                arena.rewind(f.itemMark);
                f.hasItemMark = false;
                continue;
            }
            StrSpan expanded;
            if (!leanKeys) {
                expanded = StrSpan(expand(StrSpan(compact)));
                if (f.supportingComposed) {
                    const ScratchString helperCompact = replaceKeysScratch(
                        arena, f.owner->supportingImplications[i], f.ownerArguments, f.count);
                    const ScratchString helperExpanded = expand(StrSpan(helperCompact));
                    recordHistory(StrSpan(helperExpanded), OriginTag::helperFormulation, nullptr, 0);
                    const OriginDep dependencies[2] = {
                        { StrSpan(helperExpanded), validityName },
                        { f.supportingSourceExpanded, validityName }
                    };
                    recordHistory(expanded, OriginTag::implicationComposition, dependencies, 2);
                } else {
                    recordHistory(expanded, OriginTag::helperFormulation, nullptr, 0);
                }
            }
            if (!publishAndMaybePush(f.ownerKey, StrSpan(compact), StrSpan(carrier), expanded)) {
                arena.rewind(f.itemMark);
                f.hasItemMark = false;
            }
            continue;
        }

        if (f.contraStep == 2) {
            if (f.hasItemMark) {
                arena.rewind(f.itemMark);
                f.hasItemMark = false;
            }
            f.pendingSourceCompact = StrSpan();
            f.pendingReverseCompact = StrSpan();
            f.pendingReverseCarrier = StrSpan();
            f.pendingSourceHistory = StrSpan();
            ++f.idx;
            f.contraStep = 0;
        }
        if (f.idx >= f.owner->contrapositives.size()) {
            popFrame();
            continue;
        }

        const auto processContraRecord = [&]() {
            const auto& record = f.owner->contrapositives[f.idx];
            if (f.contraStep == 0) {
                f.itemMark = arena.mark();
                f.hasItemMark = true;
                assert(!record.sources.empty());
                f.pendingSourceCompact = StrSpan(replaceKeysScratch(
                    arena, record.sourceRule, f.ownerArguments, f.count));
                f.pendingReverseCompact = StrSpan(replaceKeysScratch(
                    arena, record.reverseRule, f.ownerArguments, f.count));
                const ScratchString sourceCarrier =
                    gl::DefinitionExpansion::removeUPrefixScratch(arena, f.pendingSourceCompact);
                f.pendingReverseCarrier = StrSpan(
                    gl::DefinitionExpansion::removeUPrefixScratch(arena, f.pendingReverseCompact));
                f.pendingSourceHistory = StrSpan();
                f.contraStep = 1;
                if (record.sources.size() > 1 && !collected.isEnsured(StrSpan(sourceCarrier))) {
                    assert(record.sources.size() <= ExecutionParameters::kMaxOriginDeps);
                    if (!leanKeys) {
                        f.pendingSourceHistory = StrSpan(expand(f.pendingSourceCompact));
                        OriginDep dependencies[ExecutionParameters::kMaxOriginDeps];
                        for (int32_t j = 0; j < record.sources.size(); ++j) {
                            const ScratchString srcCompact = replaceKeysScratch(
                                arena, record.sources[j], f.ownerArguments, f.count);
                            const ScratchString srcHistory = expand(StrSpan(srcCompact));
                            dependencies[j] = { StrSpan(srcHistory), validityName };
                        }
                        recordHistory(f.pendingSourceHistory, OriginTag::implicationGrouping,
                            dependencies, record.sources.size());
                    }
                    if (publishAndMaybePush(f.ownerKey, f.pendingSourceCompact,
                            StrSpan(sourceCarrier), f.pendingSourceHistory)) {
                        return;
                    }
                }
            }

            if (f.contraStep == 1) {
                f.contraStep = 2;
                if (!collected.isEnsured(f.pendingReverseCarrier)) {
                    StrSpan reverseHistory;
                    if (!leanKeys) {
                        if (f.pendingSourceHistory.empty())
                            f.pendingSourceHistory = StrSpan(expand(f.pendingSourceCompact));
                        reverseHistory = StrSpan(expand(f.pendingReverseCompact));
                        const OriginDep source{ f.pendingSourceHistory, validityName };
                        recordHistory(reverseHistory, OriginTag::contraposition, &source, 1);
                    }
                    publishAndMaybePush(f.ownerKey, f.pendingReverseCompact,
                        f.pendingReverseCarrier, reverseHistory);
                }
            }
        };
        if (!leanKeys) {
            RT_SCOPE_HERE("CONTRA_RECORDS");
            processContraRecord();
        } else {
            processContraRecord();
        }
    }
    };
    if (leanKeys) {
        RT_SCOPE_HERE("CONTRA_KEYS");
        runWalk();
    } else {
        runWalk();
    }
}

/// @brief Emit OR-introduction implication rules and optional expansion origins for @p premises.
/// @details Calls `forEachOrIntroductionRule` for each premise in `[0, premiseCount)`, inserts every emitted rule into @p collected under @p ownerKey, and when history tracking is enabled records `OriginTag::expansion` referencing @p historyDepExpr (stripping `u_` lazily at most once when @p historyDepAlreadyClean is false).
/// @param memoryBlock            Owning logic block.
/// @param collected              Target collection receiving implication rules.
/// @param ownerKey               Collected statement key owning the rules.
/// @param premises               Premise spans scanned for disjunction shapes.
/// @param premiseCount           Number of entries in @p premises.
/// @param validityName           Validity scope attached to emitted rules and origins.
/// @param historyDepExpr         Antecedent expression for origin recording (raw or clean per @p historyDepAlreadyClean).
/// @param historyDepAlreadyClean True when @p historyDepExpr already has `u_` stripped.
/// @param trackHistoryLocal      Caller-local history gate.
/// @param arena                  String-tier scratch arena for lazy stripping and intro cleanup.
/// @return Nothing.
/// @invariant Heap-free; leaves `historyDepExpr` untouched when `historyDepAlreadyClean` is true.
/// @see collectContrapositionWalk, disintegrateExprCoreView.
void DisintegrationProcessor::emitOrIntroductionRules(Memory& memoryBlock, CollectedArena& collected,
    StrSpan ownerKey, const StrSpan* premises, int32_t premiseCount, StrSpan validityName,
    StrSpan historyDepExpr, bool historyDepAlreadyClean, bool trackHistoryLocal,
    ScratchArena& arena) const {
    ScratchString depClean;
    bool depReady = historyDepAlreadyClean;
    StrSpan depSpan = historyDepExpr;
    for (int32_t ki = 0; ki < premiseCount; ++ki) {
        forEachOrIntroductionRule(this->definitions, premises[ki], arena,
            [&](StrSpan, const StrSpan*, int32_t, StrSpan introStr) {
                collected.insertImpl(ownerKey, introStr, validityName);
                if (parameters.trackHistory && trackHistoryLocal) {
                    if (!depReady) {
                        depClean = gl::DefinitionExpansion::removeUPrefixScratch(arena, historyDepExpr);
                        depSpan = StrSpan(depClean);
                        depReady = true;
                    }
                    const OriginDep introDeps[1] = { { depSpan, validityName } };
                    const ScratchString introClean =
                        gl::DefinitionExpansion::removeUPrefixScratch(arena, introStr);
                    emitDisintOrigin(memoryBlock, StrSpan(introClean), validityName,
                        OriginTag::expansion, introDeps, 1, trackHistoryLocal, true, false);
                }
            });
    }
}

/// @brief Record an `OriginTag::expansion` origin from a raw source expression to @p derivedExpr.
/// @details No-ops when global or local history tracking is off; otherwise strips `u_` from @p rawSourceExpr onto @p arena and forwards to `emitDisintOrigin` with `recordCapture = false` and `toMailOut = true`.
/// @param memoryBlock       Owning logic block.
/// @param rawSourceExpr     Source expression prior to `u_` stripping.
/// @param derivedExpr       Clean derived expression receiving the expansion origin.
/// @param validityName      Validity scope name.
/// @param trackHistoryLocal Caller-local history gate.
/// @param arena             String-tier scratch arena for the stripped dependency span.
/// @return Nothing.
/// @invariant Heap-free; no-ops cleanly without bumping @p arena when history is disabled.
/// @see emitDisintOrigin, disintegrateExprCoreView.
void DisintegrationProcessor::emitDisintExpansionOrigin(Memory& memoryBlock, StrSpan rawSourceExpr,
    StrSpan derivedExpr, StrSpan validityName, bool trackHistoryLocal, ScratchArena& arena) const {
    if (!parameters.trackHistory || !trackHistoryLocal) return;
    const ScratchString original =
        gl::DefinitionExpansion::removeUPrefixScratch(arena, rawSourceExpr);
    const OriginDep dependency{ StrSpan(original), validityName };
    emitDisintOrigin(memoryBlock, derivedExpr, validityName,
        OriginTag::expansion, &dependency, 1, trackHistoryLocal, false, true);
}

/// @brief Check symmetric-OR equivalence suppression and record @p cleanOr when novel.
/// @details When @p allowOrProbe holds and @p orEntity represents a symmetric OR compact (`isOrCompactSpan(cleanOr)` and `symmetricDigitSlots[0] != 0`), encodes @p cleanOr and @p validityName, queries `caseLedger.canonicalOrIdAtScope` and `caseLedger.orEquiRepresentativeRecorded`, and returns true to suppress if already recorded; otherwise records @p cleanOr via `caseLedger.recordProcessedOr` and returns false.
/// @param memoryBlock  Owning logic block.
/// @param cleanOr      Clean (non-`u_`) OR expression span.
/// @param orEntity     Compiled entity for @p cleanOr (may be null).
/// @param validityName Validity scope name.
/// @param allowOrProbe Whether symmetric-OR probing is enabled.
/// @return True iff @p cleanOr is suppressed as an already-recorded symmetric representative.
/// @invariant Zero heap; zero recursion.
/// @see disintegrateExprCoreView, tryFastPathNonOpeningOr.
bool DisintegrationProcessor::checkAndRecordSymmetricOr(Memory& memoryBlock, StrSpan cleanOr,
    const StaticLogicalEntity* orEntity, StrSpan validityName, bool allowOrProbe) {
    if (!allowOrProbe || !gl::CompactExpressionSyntax::isOrCompactSpan(cleanOr)
        || orEntity == nullptr || orEntity->symmetricDigitSlots[0] == 0) {
        return false;
    }
    const NameId originalId = memoryBlock.nameMap.encode(cleanOr);
    const NameId scopeId = memoryBlock.nameMap.encode(validityName);
    const NameId processingId = caseLedger.canonicalOrIdAtScope(
        memoryBlock, originalId, validityName);
    if (caseLedger.orEquiRepresentativeRecorded(memoryBlock,
            memoryBlock.nameMap.decodeView(processingId), validityName)) {
        return true;
    }
    caseLedger.recordProcessedOr(memoryBlock, originalId, scopeId);
    return false;
}

/// @brief Run the single-pass publication step for witness-free or zero-witness expressions.
/// @details Executes `disintegrateExprCore2` into a fresh `CollectedArena` on @p arena, asserts `memoryBlock.startInt == savedStartInt` and zero witness slots (`defs.varCount() == 0` when @p meta is null, else `meta->nextSlot == 1`), emits published products via `emitDisintPublishedToOut`, and returns true.
/// @param prefixed              `u_`-prefixed source expression.
/// @param instruction           Prepared working instruction.
/// @param memoryBlock           Owning logic block.
/// @param iteration             Firing generation.
/// @param savedStartInt         Block `startInt` captured at entry.
/// @param validityName          Target validity scope name.
/// @param out                   Output disintegration product channels.
/// @param trackHistoryLocal     Whether publication emits history.
/// @param allowOrDisintegration Whether OR branches may open.
/// @param orSeedLevels          Optional source level run.
/// @param orSeedLevelCount      Length of @p orSeedLevels.
/// @param allowOrProbe          Whether OR equivalence probing is enabled.
/// @param defs                  Definition store for the publication pass.
/// @param meta                  Optional witness metadata store (nullable).
/// @param integrationPremise    Integration premise flag.
/// @param conjecturePremise     Conjecture premise flag.
/// @param recursionHead         Recursion head flag.
/// @param arena                 General-tier scratch arena for `CollectedArena`.
/// @return Always true.
/// @invariant Never calls `AdmissionMemory::isAdmitted*` or `RejectedSourceReplay`.
/// @see disintegrateExpr2NoDrain.
bool DisintegrationProcessor::publishWitnessFreeDisint(StrSpan prefixed, WorkInstruction& instruction,
    Memory& memoryBlock, int iteration, int savedStartInt, StrSpan validityName, DisintProducts& out,
    bool trackHistoryLocal, bool allowOrDisintegration,
    const int* orSeedLevels, int32_t orSeedLevelCount, bool allowOrProbe,
    NewVarStore& defs, WitnessMetaStore* meta,
    bool integrationPremise, bool conjecturePremise, bool recursionHead, ScratchArena& arena) {
    CollectedArena published(&arena);
    {
        RT_SCOPE_HERE("DISINT_PUBLISH");
        disintegrateExprCore2(prefixed, instruction, memoryBlock, iteration,
            published, defs, validityName, trackHistoryLocal,
            allowOrDisintegration, orSeedLevels, orSeedLevelCount, allowOrProbe,
            StrSpan(), meta, integrationPremise, conjecturePremise, recursionHead);
    }
    assert(memoryBlock.startInt == savedStartInt);
    assert(meta == nullptr ? defs.varCount() == 0 : meta->nextSlot == 1);
    (void)savedStartInt;
    emitDisintPublishedToOut(published, validityName, out);
    return true;
}

/// @brief Execute the `DISINT_DISCOVER` pass (template dispatch or `disintegrateExprCore2` walk).
/// @details Dispatches to `discoverThroughTemplates` when discovery templates are active, otherwise walks `disintegrateExprCore2`. Asserts `memoryBlock.startInt == savedStartInt` and `witnesses.count() == definitions.varCount()` on exit.
/// @param expr             Original source expression span.
/// @param prefixed         `u_`-prefixed source expression span.
/// @param instruction      Prepared working instruction.
/// @param memoryBlock      Owning logic block.
/// @param iteration        Firing generation.
/// @param savedStartInt    Block `startInt` captured at entry.
/// @param validityName     Target validity scope name.
/// @param integrationDepth Assigned integration depth (`0` for forced-deep).
/// @param forceDeep        Whether forced-deep mode is active.
/// @param piBeforePrepare  Block `startIntPi` before `prepareIntegrationCore`.
/// @param discovered       Output discovery collection.
/// @param definitions      Output discovery variable definitions.
/// @param witnesses        Output discovery witness metadata store.
/// @param arena            Unused general-tier scratch arena parameter.
/// @return Nothing.
/// @invariant Never calls `AdmissionMemory::isAdmitted*` or `RejectedSourceReplay`.
/// @see disintegrateExpr2NoDrain, discoverThroughTemplates.
void DisintegrationProcessor::runDisintDiscoverPass(StrSpan expr, StrSpan prefixed,
    WorkInstruction& instruction, Memory& memoryBlock, int iteration, int savedStartInt,
    StrSpan validityName, int32_t integrationDepth, bool forceDeep, int piBeforePrepare,
    CollectedArena& discovered, NewVarStore& definitions, WitnessMetaStore& witnesses,
    ScratchArena& arena) {
    (void)arena;
    {
        RT_SCOPE_HERE("DISINT_DISCOVER");
        if (memoryBlock.discoveryTemplates != nullptr) {
            discoverThroughTemplates(expr, prefixed, instruction, memoryBlock, iteration,
                validityName, integrationDepth, forceDeep, piBeforePrepare,
                discovered, definitions, witnesses);
        } else {
            disintegrateExprCore2(prefixed, instruction, memoryBlock, iteration,
                discovered, definitions, validityName, false, false, nullptr, 0, false,
                StrSpan(), &witnesses);
        }
    }
    assert(memoryBlock.startInt == savedStartInt);
    assert(witnesses.count() == definitions.varCount());
    (void)savedStartInt;
}

/// @brief Record `witnessOriginScope` for published witnesses not routed to an own subscope.
/// @details Asserts that non-`main` @p validityName is already interned (`scopeId != 0`), encodes @p validityName if needed, and invokes `recordWitnessOriginScope` for each materialized slot in `1..count` whose enclosing path carries no flag in @p ownScopeSlots.
/// @param memoryBlock   Owning logic block.
/// @param validityName  Publication validity scope name.
/// @param scopeId       Pre-looked-up `NameId` for @p validityName (may be `0` only for `"main"`).
/// @param witnesses     Witness metadata store containing published permanent names.
/// @param count         Number of discovered witness slots.
/// @param ownScopeSlots Optional byte array flagging slots published in trial or induction subscopes (nullable).
/// @return Nothing.
/// @invariant Never calls `AdmissionMemory::isAdmitted*` or `RejectedSourceReplay`.
/// @see recordWitnessOriginScope, disintegrateExpr2NoDrain.
void DisintegrationProcessor::recordPublishedWitnessOriginScopes(Memory& memoryBlock,
    StrSpan validityName, NameId scopeId, const WitnessMetaStore& witnesses, int32_t count,
    const uint8_t* ownScopeSlots) const {
    assert((scopeId != 0 || equalSpans(validityName, StrSpan("main", 4)))
        && "recordPublishedWitnessOriginScopes: non-main validity scope must already be interned");
    const NameId pubScopeId = scopeId != 0 ? scopeId : memoryBlock.nameMap.encode(validityName);
    for (int32_t id = 1; id <= count; ++id) {
        if (witnesses.slot(id).permanentId == 0) continue;
        if (ownScopeAncestorSlot(witnesses, ownScopeSlots, id) == 0) {
            recordWitnessOriginScope(memoryBlock, witnesses.permanent(id), pubScopeId);
        }
    }
}

/// @brief Publish prepared auxiliary compacts through ordinary disintegration.
/// @details Only template substitution and checked provenance occur here. Each
/// contrapositive is a registered compact whose normal expansion installs its
/// own rule. Each guarded supporting helper is recorded as a `helper
/// formulation` without dependency: it holds by the definition of the
/// conjunction it refutes (D-648). Collected
/// traversal markers break reciprocal activation cycles.
/// @param instance Fixed-argument source-family instance.
/// @param ownerKey Current collected statement key.
/// @param memoryBlock Resident target logic block.
/// @param collected Scratch products of this disintegration traversal.
/// @param validityName Exact source scope.
/// @param trackHistoryLocal Whether publication history is enabled.
/// @param iteration Source disintegration generation.
/// @return Void.
/// @invariant No registry mint, grouping or contraposition construction occurs here.
void DisintegrationProcessor::collectContrapositionProducts(StrSpan instance,
    StrSpan ownerKey, Memory& memoryBlock, CollectedArena& collected,
    StrSpan validityName, bool trackHistoryLocal, int iteration) {
    (void)iteration;
    collectContrapositionWalk(instance, ownerKey, &memoryBlock, collected,
        validityName, trackHistoryLocal, /*leanKeys=*/false);
}

/// @brief Record the keys and children the contraposition compacts of one
///        owner leave in a discover pass, without their rules and history.
///
/// @details
/// The lean twin of `collectContrapositionProducts` for the discover pass of
/// `disintegrateExpr2` (temporary witnesses, history off), where only the
/// keys in first-seen order, the child records and the ensure records of the
/// collection are read. For every compact the full routine publishes, in the
/// same order and behind the same `started` checks (`CollectedArena::isEnsured`),
/// it appends the child record owner to carrier and the ensure record of the
/// compact's key `removeU(addMissingU(compact))` that the compact's own walk
/// writes, and continues into the compact entity's own compacts exactly when
/// that walk would find the compact's prepared entity (its prepared signature
/// equals `addMissingU(compact)`). The owners nest depth first on explicit
/// frames on the gen-scratch tier, in the order a recursive walk visits them,
/// so the walk carries no call-stack recursion (D-1011). It leaves out the
/// history texts, the compact's working instruction and preparation, the rule
/// text and the OR introduction rules: implication records that nothing reads
/// in a discover pass. Every compact is a positive implication compact
/// (asserted).
///
/// @param instance  Fixed-argument instance of the owner entity.
/// @param ownerKey  The owner's collected statement key.
/// @param collected The discover pass's collection.
/// @return Void.
/// @invariant Writes no block state and mints into no interner; heap-free;
///            the nesting depth is at most `kMaxContraDepth` (asserted).
/// @see collectContrapositionProducts, disintegrateExprCoreView.
void DisintegrationProcessor::collectContrapositionKeys(StrSpan instance, StrSpan ownerKey,
    CollectedArena& collected) const {
    collectContrapositionWalk(instance, ownerKey, nullptr, collected,
        StrSpan(), /*trackHistoryLocal=*/false, /*leanKeys=*/true);
}

/// @brief Compare two working instructions field by field for structural equality.
///
/// @details
/// Compares the entity count, marked goal, goal, path variables, forbidden
/// variable/level/premise-level sets, and every entity's category, signature,
/// defining set, arity, element count, and element spans in order. Used by
/// `buildDiscoveryTemplate` to check whether a generic discover pass left the
/// root instruction unchanged.
///
/// @param left  First working instruction.
/// @param right Second working instruction.
/// @return True if and only if every compared field is equal.
/// @invariant Pure read; allocates nothing.
/// @see buildDiscoveryTemplate, copyInstruction.
bool DisintegrationProcessor::instructionsEqual(const WorkInstruction& left,
    const WorkInstruction& right) {
    if (left.entityCount() != right.entityCount()
        || !equalSpans(left.markedGoal(), right.markedGoal())
        || !equalSpans(left.goal(), right.goal())
        || !equalSpans(left.pathVariables(), right.pathVariables())
        || left.forbidden.variables != right.forbidden.variables
        || left.forbidden.levels != right.forbidden.levels
        || left.forbidden.premiseLevel != right.forbidden.premiseLevel) {
        return false;
    }
    for (int32_t e = 0; e < left.entityCount(); ++e) {
        if (!equalSpans(left.category(e), right.category(e))
            || !equalSpans(left.signature(e), right.signature(e))
            || !equalSpans(left.definedSet(e), right.definedSet(e))
            || left.arity(e) != right.arity(e)
            || left.elemCount(e) != right.elemCount(e)) {
            return false;
        }
        for (int32_t j = 0; j < left.elemCount(e); ++j) {
            if (!equalSpans(left.elemAt(e, j), right.elemAt(e, j))) return false;
        }
    }
    return true;
}

/// @brief Copy a working instruction into an empty one.
///
/// @details
/// Appends every entity of @p source with its category, signature, defining
/// set, arity and elements in order, then sets the marked goal, the goal, the
/// path list and the forbidden sets, so that the copy reads field for field
/// like the source. `buildDiscoveryTemplate` snapshots the prepared root
/// instruction before running its generic discover pass.
///
/// @param source The instruction to copy.
/// @param target An empty instruction (asserted) on a live scratch arena.
/// @return Void.
/// @invariant Heap-free; @p source is unchanged.
/// @see instructionsEqual, disintegrateExpr2.
void DisintegrationProcessor::copyInstruction(const WorkInstruction& source, WorkInstruction& target) {
    assert(target.entityCount() == 0 && target.markedGoalId == 0 && target.goalId == 0
        && target.pathVariablesId == 0 && "copyInstruction: the target is empty");
    for (int32_t e = 0; e < source.entityCount(); ++e) {
        const int32_t start = target.elemMark();
        for (int32_t j = 0; j < source.elemCount(e); ++j) target.addElement(source.elemAt(e, j));
        target.commitEntity(source.category(e), source.signature(e), source.definedSet(e),
            source.arity(e), start);
    }
    if (source.markedGoalId != 0) target.setMarkedGoal(source.markedGoal());
    if (source.goalId != 0) target.setGoal(source.goal());
    target.setPathVariables(source.pathVariables());
    target.forbidden = source.forbidden;
}

/// @brief The shape key of a positive flat instance, for the discover
///        templates.
///
/// @details
/// An instance `(core[a1,...,an])` qualifies when its core and every argument
/// are plain tokens (no bracket, parenthesis, comma or `!`) and no argument
/// begins with `u_`, `pi_lev_` or `__gl_` (the spellings the discover pass
/// itself writes). Its key is the core, the index of each position's argument
/// among the distinct arguments in order of first occurrence (the pattern of
/// equal arguments), the integration depth, the forced flag and the block's
/// level class (`0` versus `>= 1`): every input of the discover pass but the
/// arguments' spelling, the block level embedded into `pi_lev_<level>_<n>`
/// tokens, the `pi_lev_` counter and the firing generation, which a template
/// patches. Any other expression has no key (the answer false is the
/// predicate's).
///
/// @param expr             The instance.
/// @param integrationDepth Its assigned integration depth.
/// @param forceDeep        Whether it is force-disintegrated.
/// @param level            The block's level (non-negative, asserted).
/// @param key              Caller buffer receiving the key bytes.
/// @param cap              Capacity of @p key (asserted).
/// @param keyLength        Receives the key's length.
/// @param arguments        Caller array (`MAX_ARITY`) receiving the distinct
///                         arguments, spans into @p expr.
/// @param argumentCount    Receives their number.
/// @param argumentOf       Caller array (`MAX_ARITY`) receiving, per position,
///                         the index of its argument among the distinct ones.
/// @param positionCount    Receives the number of positions.
/// @return True when the instance qualifies and the outputs are filled.
/// @invariant Pure; allocates nothing.
/// @see discoverThroughTemplates, DiscoveryTemplateMemo.
bool DisintegrationProcessor::discoveryTemplateKey(StrSpan expr, int32_t integrationDepth, bool forceDeep,
    int level, char* key, int32_t cap, int32_t& keyLength, StrSpan* arguments, int32_t& argumentCount,
    int32_t* argumentOf, int32_t& positionCount) {
    assert(level >= 0 && "discoveryTemplateKey: non-negative block level");
    if (expr.len < 5 || expr.ptr[0] != '(' || expr.ptr[expr.len - 1] != ')' || expr.ptr[expr.len - 2] != ']')
        return false;
    int32_t open = 1;
    while (open < expr.len && expr.ptr[open] != '[') {
        if (templateSeparator(expr.ptr[open])) return false;
        ++open;
    }
    if (open == 1 || open >= expr.len - 2) return false;
    const StrSpan core(expr.ptr + 1, open - 1);
    StrSpan positions[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(expr, positions, ExecutionParameters::MAX_ARITY);
    if (count == 0) return false;
    for (int32_t p = 0; p < count; ++p) {
        const StrSpan argument = positions[p];
        if (argument.len == 0 || startsWithSpan(argument, "u_", 2) || startsWithSpan(argument, "pi_lev_", 7)
            || startsWithSpan(argument, "__gl_", 5))
            return false;
        for (int32_t c = 0; c < argument.len; ++c)
            if (templateSeparator(argument.ptr[c])) return false;
    }
    argumentCount = 0;
    for (int32_t p = 0; p < count; ++p) {
        int32_t index = 0;
        while (index < argumentCount && !equalSpans(arguments[index], positions[p])) ++index;
        if (index == argumentCount) arguments[argumentCount++] = positions[p];
        argumentOf[p] = index;
    }
    positionCount = count;
    keyLength = core.len + 1 + count + 1 + 9;
    assert(keyLength <= cap && "discoveryTemplateKey: the key exceeds its buffer");
    std::memcpy(key, core.ptr, static_cast<std::size_t>(core.len));
    int32_t at = core.len;
    key[at++] = '\x01';
    for (int32_t p = 0; p < count; ++p) key[at++] = static_cast<char>(argumentOf[p]);
    key[at++] = '\x01';
    std::memcpy(key + at, &integrationDepth, 4);
    at += 4;
    key[at++] = forceDeep ? '\x01' : '\x00';
    // Level 0 stays in its own class (disintegration packages hold u_pi_lev_0_<n>
    // placeholders); all levels >= 1 share one class and patch `<level>_<n>` via kPiName.
    const int32_t levelValue = (level == 0) ? 0 : 1;
    std::memcpy(key + at, &levelValue, 4);
    at += 4;
    assert(at == keyLength);
    return true;
}

/// @brief Compile one generic text of a template into steps and record its
///        literal tokens.
///
/// @details
/// Splits @p text into tokens at brackets, parentheses, commas and `!`. A
/// token `__gl_template_argument_<j>` (optionally after `u_`) becomes the step
/// writing distinct argument `j`. A token that is exactly
/// `pi_lev_<level>_<n>`, with @p level the block's level, both numbers
/// decimal without a leading zero and `n` in `[piBase, piBase + piCount)`,
/// names one of the names the root preparation and the pass minted from the
/// block's counter: it flushes the literal through `"pi_lev_"` and emits a
/// `kPiName` step that writes `<instLevel>_<n - piBase + piBaseInst>`. Every
/// other byte is copied. Every other token is a literal of the template,
/// `u_pi_lev_0_<n>` at `level >= 1` included: it and, for a token beginning
/// with `u_`, its rest are recorded in `literals` under @p templateIndex, so
/// that no instance whose argument equals one of them uses the template. The
/// text is unusable when it holds a placeholder with an index at or above
/// @p argumentCount or a malformed placeholder, a name `pi_lev_<level>_<n>` of
/// the block's level outside the range or after `u_`, or (when `level >= 1`) a
/// canonical `pi_lev_<otherLevel>_<n>` with `otherLevel >= 1 && otherLevel !=
/// level`.
///
/// @param memo          The memo receiving the steps and literals.
/// @param text          The generic text (a key of `memo.texts`).
/// @param templateIndex The index the template will have.
/// @param argumentCount The template's number of distinct arguments.
/// @param level         The block's level, the level of the names the pass mints.
/// @param piBase        The counter the generic pass's root preparation started from.
/// @param piCount       The names the generic preparation and pass minted.
/// @return True when the text is usable.
/// @invariant Heap-free; appends to the memo's columns only.
/// @see buildDiscoveryTemplate, instantiateDiscoveryTemplate.
bool DisintegrationProcessor::compileDiscoveryTemplateText(DiscoveryTemplateMemo& memo, StrSpan text,
    int32_t templateIndex, int32_t argumentCount, int level, int32_t piBase, int32_t piCount) {
    const int32_t first = memo.ops.size();
    bool usable = true;
    int32_t literalFrom = 0;
    const auto flushLiteral = [&](int32_t to) {
        if (to <= literalFrom) return;
        memo.ops.push_back(DiscoveryTemplateOp{ DiscoveryTemplateOp::kLiteral, literalFrom, to - literalFrom });
    };
    const auto noteLiteral = [&](StrSpan token) {
        memo.literals.mint(packInt32Pair(templateIndex, memo.literalTokens.mint(token)));
        if (startsWithSpan(token, "u_", 2) && token.len > 2)
            memo.literals.mint(packInt32Pair(templateIndex,
                memo.literalTokens.mint(StrSpan(token.ptr + 2, token.len - 2))));
    };
    const StrSpan placeholder = templateArgumentPrefix();
    int32_t i = 0;
    while (i < text.len) {
        if (templateSeparator(text.ptr[i])) { ++i; continue; }
        int32_t j = i;
        while (j < text.len && !templateSeparator(text.ptr[j])) ++j;
        const StrSpan token(text.ptr + i, j - i);
        const int32_t prefix = startsWithSpan(token, "u_", 2) ? 2 : 0;
        const StrSpan bare(token.ptr + prefix, token.len - prefix);
        if (containsSpan(token, placeholder)) {
            // A placeholder token is exactly `(u_)__gl_template_argument_<j>`.
            int64_t index = -1;
            if (startsWithSpan(bare, placeholder.ptr, static_cast<std::size_t>(placeholder.len))
                && bare.len > placeholder.len) {
                index = 0;
                for (int32_t c = placeholder.len; c < bare.len && index >= 0 && index <= INT32_MAX; ++c)
                    index = bare.ptr[c] >= '0' && bare.ptr[c] <= '9' ? index * 10 + (bare.ptr[c] - '0') : -1;
            }
            if (index < 0 || index >= argumentCount) {
                usable = false;
            } else {
                flushLiteral(i + prefix);
                memo.ops.push_back(DiscoveryTemplateOp{ DiscoveryTemplateOp::kArgument,
                    static_cast<int32_t>(index), 0 });
                literalFrom = j;
            }
        } else {
            // A canonical `pi_lev_<L>_<n>` token.
            int64_t number = -1;
            bool crossPositiveLevel = false;
            if (startsWithSpan(bare, "pi_lev_", 7)) {
                const auto decimal = [&](int32_t from, int32_t& end) -> int64_t {
                    end = from;
                    int64_t value = 0;
                    while (end < bare.len && bare.ptr[end] >= '0' && bare.ptr[end] <= '9' && value <= INT32_MAX)
                        value = value * 10 + (bare.ptr[end++] - '0');
                    const bool canonical = end > from && value <= INT32_MAX
                        && (bare.ptr[from] != '0' || end == from + 1);
                    return canonical ? value : -1;
                };
                int32_t levelEnd = 0;
                const int64_t tokenLevel = decimal(7, levelEnd);
                if (tokenLevel >= 0 && levelEnd < bare.len && bare.ptr[levelEnd] == '_') {
                    int32_t numberEnd = 0;
                    const int64_t value = decimal(levelEnd + 1, numberEnd);
                    if (value >= 0 && numberEnd == bare.len) {
                        if (tokenLevel == level) {
                            number = value;
                        } else if (level >= 1 && tokenLevel >= 1) {
                            // Shared level>=1 templates cannot safely retain a literal
                            // pi_lev_<L'>_<n> from another positive level L'.
                            crossPositiveLevel = true;
                        }
                    }
                }
            }
            if (crossPositiveLevel) {
                usable = false;
            } else if (number < 0) {
                noteLiteral(token);
            } else if (prefix != 0 || number < piBase || number >= static_cast<int64_t>(piBase) + piCount) {
                usable = false;
            } else {
                flushLiteral(i + 7);
                memo.ops.push_back(DiscoveryTemplateOp{ DiscoveryTemplateOp::kPiName,
                    static_cast<int32_t>(number - piBase), 0 });
                literalFrom = j;
            }
        }
        i = j;
    }
    flushLiteral(text.len);
    memo.opRanges.push_back(packInt32Pair(first, memo.ops.size() - first));
    return usable;
}

/// @brief Whether an instance's arguments may use a template.
///
/// @details
/// True when the template is usable and no argument equals one of its
/// literal tokens; then substituting the arguments for the placeholders maps
/// distinct generic texts to distinct texts and the template's result is the
/// walk's (`discoverThroughTemplates`).
///
/// @param memo          The memo.
/// @param templateIndex The template's index.
/// @param arguments     The instance's distinct arguments.
/// @param argumentCount Their number (the template's, asserted).
/// @return True when the template stands for the instance's walk.
/// @invariant Pure read.
/// @see compileDiscoveryTemplateText.
bool DisintegrationProcessor::discoveryTemplateFits(const DiscoveryTemplateMemo& memo, int32_t templateIndex,
    const StrSpan* arguments, int32_t argumentCount) {
    const DiscoveryTemplate& entry = memo.templates[templateIndex];
    assert(entry.argumentCount == argumentCount && "discoveryTemplateFits: the key fixes the argument count");
    if (!entry.usable) return false;
    for (int32_t a = 0; a < argumentCount; ++a) {
        const int32_t token = memo.literalTokens.lookup(arguments[a]);
        if (token != 0 && memo.literals.contains(packInt32Pair(templateIndex, token))) return false;
    }
    return true;
}

/// @brief Probe the bound discovery template batch store and slot memo for a usable, fitting template.
///
/// @details Checks whether discovery templates are active, computes the expression's shape key
/// via `discoveryTemplateKey`, and searches `mb.discoveryTemplateBatch` then
/// `mb.discoveryTemplates` for a usable entry whose literal tokens do
/// not collide with the instance's arguments (`discoveryTemplateFits`).
///
/// @param expr             Concrete expression to disintegrate.
/// @param integrationDepth Assigned integration depth for the expression.
/// @param forceDeep        Whether forced-deep disintegration is active.
/// @param mb               Owning block with optional bound discovery template stores.
/// @param outIndex         Receives the matched template index in the returned memo.
/// @param outArguments     Caller buffer (`MAX_ARITY`) receiving distinct argument spans into @p expr.
/// @param outArgCount      Receives the distinct argument count.
/// @return Pointer to the memo holding the usable template, or `nullptr` on any miss.
/// @invariant Pure read; allocates and mints nothing.
/// @see discoveryTemplateKey, discoveryTemplateFits, instantiateDiscoveryTemplate.
const DiscoveryTemplateMemo* DisintegrationProcessor::lookupUsableDiscoveryTemplate(
    StrSpan expr, int32_t integrationDepth, bool forceDeep, const Memory& mb,
    int32_t& outIndex, StrSpan* outArguments, int32_t& outArgCount) const {
    if (mb.discoveryTemplates == nullptr || mb.discoveryTemplateBatch == nullptr) {
        return nullptr;
    }
    constexpr int32_t kKeyCap = 256;
    char key[kKeyCap];
    int32_t keyLength = 0;
    int32_t argumentOf[ExecutionParameters::MAX_ARITY];
    int32_t positionCount = 0;
    if (!discoveryTemplateKey(expr, integrationDepth, forceDeep, mb.level, key, kKeyCap, keyLength,
            outArguments, outArgCount, argumentOf, positionCount)) {
        return nullptr;
    }
    const StrSpan shape(key, keyLength);
    const DiscoveryTemplateMemo& batch = *mb.discoveryTemplateBatch;
    const int32_t batchIndex = batch.find(shape);
    if (batchIndex >= 0) {
        if (!discoveryTemplateFits(batch, batchIndex, outArguments, outArgCount)) return nullptr;
        outIndex = batchIndex;
        return &batch;
    }
    const DiscoveryTemplateMemo& memo = *mb.discoveryTemplates;
    const int32_t memoIndex = memo.find(shape);
    if (memoIndex >= 0) {
        if (!discoveryTemplateFits(memo, memoIndex, outArguments, outArgCount)) return nullptr;
        outIndex = memoIndex;
        return &memo;
    }
    return nullptr;
}

/// @brief Compare two witness-slot admission ordering keys identically to `"int_<tier>_lev_<L>_<num>"` vs `"it_<tier>_lev_<L>_<num>"` without `snprintf`.
///
/// @details Preserves the exact byte-lexicographical order of the former
/// `snprintf`-formatted witness names: non-Algebra (`"int_"`) strictly precedes
/// Algebra (`"it_"`), then unsigned decimal spellings of @p tierA vs @p tierB
/// are compared lexicographically with trailing `'_'` (matching `"<tier>_lev_"`),
/// and ties break on unsigned decimal spellings of @p numA vs @p numB.
///
/// @param kindA Witness kind of slot A.
/// @param tierA Generation (for Algebra) or integration depth (otherwise) of slot A (nonnegative, asserted).
/// @param numA  Permanent-counter index (`savedStartInt + slotIndex`) of slot A (nonnegative, asserted).
/// @param kindB Witness kind of slot B.
/// @param tierB Generation (for Algebra) or integration depth (otherwise) of slot B (nonnegative, asserted).
/// @param numB  Permanent-counter index (`savedStartInt + slotIndex`) of slot B (nonnegative, asserted).
/// @return True iff slot A's formatted name is strictly lexicographically less than slot B's.
/// @invariant Pure; allocates nothing and never invokes `snprintf`.
/// @see disintegrateExpr2NoDrain.
bool DisintegrationProcessor::admissionWitnessNameLess(
    TemporaryWitnessKind kindA, int32_t tierA, int32_t numA,
    TemporaryWitnessKind kindB, int32_t tierB, int32_t numB) {
    assert(tierA >= 0 && tierB >= 0 && numA >= 0 && numB >= 0
        && "admissionWitnessNameLess: negative tier or witness counter");
    const bool algA = (kindA == TemporaryWitnessKind::Algebra);
    const bool algB = (kindB == TemporaryWitnessKind::Algebra);
    if (algA != algB) return !algA;
    if (tierA != tierB) {
        char left[16], right[16];
        int32_t ln = templateDecimal(tierA, left);
        left[ln++] = '_';
        int32_t rn = templateDecimal(tierB, right);
        right[rn++] = '_';
        return compareSpans(StrSpan(left, ln), StrSpan(right, rn)) < 0;
    }
    if (numA == numB) return false;
    char left[16], right[16];
    const int32_t ln = templateDecimal(numA, left);
    const int32_t rn = templateDecimal(numB, right);
    return compareSpans(StrSpan(left, ln), StrSpan(right, rn)) < 0;
}

/// @brief Fill a discover pass's collection, definitions and witness slots
///        from a template.
///
/// @details
/// Instantiates every text of the template once (arguments for placeholders,
/// `<level>_<piBase + offset>` for each `pi_lev_` step) into one buffer on the
/// string scratch, then replays the records through the collection door of
/// their kind, appends the witness slots in order with @p generation and
/// closes each at its recorded subtree end, and adds the definition elements
/// in order. The stores' interners mint in the walk's order, so they read
/// like the walk's.
///
/// @param memo          The memo.
/// @param templateIndex The template's index (usable).
/// @param arguments     The instance's distinct arguments.
/// @param level         The instantiating block's level (non-negative, asserted).
/// @param piBase        The block's `pi_lev_` counter before the instance's root preparation.
/// @param generation    The instance's firing generation (0 for -1).
/// @param collected     An empty collection receiving the records.
/// @param definitions   An empty definition store.
/// @param witnesses     An empty witness store of the instance's depth and forced flag.
/// @return Void.
/// @invariant Heap-free; writes no block state.
/// @see discoverThroughTemplates, buildDiscoveryTemplate.
void DisintegrationProcessor::instantiateDiscoveryTemplate(const DiscoveryTemplateMemo& memo,
    int32_t templateIndex, const StrSpan* arguments, int level, int32_t piBase, int32_t generation,
    CollectedArena& collected, NewVarStore& definitions, WitnessMetaStore& witnesses) {
    RT_SCOPE_HERE("DISCOVER_TEMPLATE_INSTANCE");
    assert(level >= 0 && "instantiateDiscoveryTemplate: non-negative block level");
    const DiscoveryTemplate& entry = memo.templates[templateIndex];
    assert(entry.usable && collected.recs.size() == 0 && definitions.varCount() == 0 && witnesses.count() == 0
        && "instantiateDiscoveryTemplate: a usable template into empty stores");
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(arena), stringFrame(strings);
    // Single-pass instantiation into one pre-sized string-scratch buffer using
    // precomputed literal byte total and argument/pi reference counts.
    int32_t* starts = allocScratchArray<int32_t>(arena, entry.textCount + 1);
    char piBuf[28];
    int32_t levelPrefixLen = templateDecimal(level, piBuf);
    piBuf[levelPrefixLen++] = '_';
    int32_t maxArgLen = 0;
    for (int32_t a = 0; a < entry.argumentCount; ++a) {
        if (arguments[a].len > maxArgLen) maxArgLen = arguments[a].len;
    }
    const int64_t maxBytes64 = static_cast<int64_t>(entry.literalBytes)
        + static_cast<int64_t>(entry.argRefCount) * static_cast<int64_t>(maxArgLen)
        + static_cast<int64_t>(entry.piRefCount) * static_cast<int64_t>(levelPrefixLen + 12);
    assert(maxBytes64 >= 0 && maxBytes64 <= INT32_MAX
        && "instantiateDiscoveryTemplate: upper-bound buffer size overflow");
    const int32_t maxBytes = maxBytes64 > 0 ? static_cast<int32_t>(maxBytes64) : 1;
    char* buffer = strings.allocBytes(maxBytes);
    int32_t at = 0;
    for (int32_t t = 0; t < entry.textCount; ++t) {
        starts[t] = at;
        const StrSpan generic = memo.texts.keyAt(memo.localTexts[entry.textBegin + t]);
        const int64_t range = memo.opRanges[entry.textBegin + t];
        const int32_t first = static_cast<int32_t>(static_cast<uint64_t>(range) >> 32);
        const int32_t stepCount = static_cast<int32_t>(static_cast<uint32_t>(range));
        for (int32_t s = first; s < first + stepCount; ++s) {
            const DiscoveryTemplateOp step = memo.ops[s];
            if (step.type == DiscoveryTemplateOp::kLiteral) {
                std::memcpy(buffer + at, generic.ptr + step.a, static_cast<std::size_t>(step.b));
                at += step.b;
            } else if (step.type == DiscoveryTemplateOp::kArgument) {
                assert(step.a < entry.argumentCount);
                const StrSpan arg = arguments[step.a];
                std::memcpy(buffer + at, arg.ptr, static_cast<std::size_t>(arg.len));
                at += arg.len;
            } else {
                assert(step.type == DiscoveryTemplateOp::kPiName);
                const int32_t numLen = templateDecimal(static_cast<int64_t>(piBase) + step.a,
                    piBuf + levelPrefixLen);
                const int32_t len = levelPrefixLen + numLen;
                std::memcpy(buffer + at, piBuf, static_cast<std::size_t>(len));
                at += len;
            }
        }
    }
    starts[entry.textCount] = at;
    assert(at <= maxBytes && "instantiateDiscoveryTemplate: output exceeded precomputed upper bound");
    const auto text = [&](int32_t local) {
        assert(local >= 0 && local < entry.textCount);
        return StrSpan(buffer + starts[local], starts[local + 1] - starts[local]);
    };
    int32_t* localCollectedIds = allocScratchArray<int32_t>(arena, entry.textCount > 0 ? entry.textCount : 1);
    if (entry.textCount > 0)
        std::memset(localCollectedIds, 0, static_cast<std::size_t>(entry.textCount) * sizeof(int32_t));
    const auto mintLocal = [&](int32_t local) -> int32_t {
        assert(local >= 0 && local < entry.textCount);
        int32_t& slotId = localCollectedIds[local];
        if (slotId == 0) slotId = collected.mintString(text(local));
        return slotId;
    };
    for (int32_t r = 0; r < entry.recordCount; ++r) {
        const DiscoveryTemplateRecord record = memo.records[entry.recordBegin + r];
        if (record.kind == 1) {
            const int32_t kid = mintLocal(record.key);
            const int32_t aid = mintLocal(record.a);
            collected.insertChildById(kid, aid);
        } else if (record.kind == 2) {
            collected.ensureKeyById(mintLocal(record.key));
        } else {
            assert(record.kind == 3);
            const int32_t kid = mintLocal(record.key);
            const int32_t aid = mintLocal(record.a);
            const int32_t bid = record.b >= 0 ? mintLocal(record.b) : 0;
            collected.insertOrIntentById(kid, aid, bid);
        }
    }
    // Bucket slots by their `subtreeEnd` trigger so closing runs in O(slotCount)
    // total time while visiting closers in exact ascending slot index order.
    const int32_t bucketCount = entry.slotCount + 2;
    int32_t* closeHead = allocScratchArray<int32_t>(arena, bucketCount);
    int32_t* closeNext = allocScratchArray<int32_t>(arena, entry.slotCount > 0 ? entry.slotCount : 1);
    for (int32_t b = 0; b < bucketCount; ++b) closeHead[b] = -1;
    for (int32_t c = entry.slotCount - 1; c >= 0; --c) {
        const int32_t endTrigger = memo.slots[entry.slotBegin + c].subtreeEnd;
        if (endTrigger >= 2 && endTrigger <= entry.slotCount + 1) {
            closeNext[c] = closeHead[endTrigger];
            closeHead[endTrigger] = c;
        }
    }
    for (int32_t s = 0; s < entry.slotCount; ++s) {
        const DiscoveryTemplateSlot slot = memo.slots[entry.slotBegin + s];
        const int32_t id = witnesses.append(slot.kind, generation, slot.parent, slot.structuralPosition,
            slot.source >= 0 ? text(slot.source) : StrSpan(), slot.integrationDepth, slot.parentElement);
        assert(id == s + 1);
        const int32_t trigger = id + 1;
        for (int32_t closing = closeHead[trigger]; closing >= 0; closing = closeNext[closing]) {
            if (closing <= s) witnesses.closeSubtree(closing + 1);
        }
    }
    int32_t lastVarLocal = -1;
    int32_t lastVarId = 0;
    for (int32_t d = 0; d < entry.definitionCount; ++d) {
        const int64_t element = memo.definitions[entry.definitionBegin + d];
        const int32_t varLocal = static_cast<int32_t>(static_cast<uint64_t>(element) >> 32);
        const int32_t elemLocal = static_cast<int32_t>(static_cast<uint32_t>(element));
        if (varLocal == lastVarLocal) {
            definitions.addElementToTailVar(lastVarId, text(elemLocal));
        } else {
            lastVarId = definitions.addElement(text(varLocal), text(elemLocal));
            lastVarLocal = varLocal;
        }
    }
}

/// @brief Build the template of a shape from a discover pass over its
///        generic instance.
///
/// @details
/// The generic instance writes every distinct argument as
/// `__gl_template_argument_<j>`. Its root preparation and lean discover pass
/// run with the block's `pi_lev_` counter set to @p piBase plus
/// `kDiscoveryTemplateCounterShift` (restored after): the names they mint are
/// the instance's own names at a counter with another number of digits.
/// The template keeps the pass's records, slots and definitions with
/// template-local texts and the names the preparation and the pass minted.
/// It is unusable when the pass changed the root
/// instruction, wrote a record other than a child, an ensured key or a
/// deferred OR, marked an OR source, left the witness store's traversal state
/// changed, or left an unusable text. The preparation and the pass write no
/// block state but the counter (asserted).
///
/// @param memo          The worker's slot memo (the batch store lacks the key).
/// @param key           The shape key.
/// @param core          The instance's core.
/// @param argumentOf    Per position, the index of its distinct argument.
/// @param positionCount The number of positions.
/// @param argumentCount The number of distinct arguments.
/// @param mb            The block (its counter is read and restored).
/// @param iteration     The firing generation passed to the walk.
/// @param validityName  The scope of the disintegration.
/// @param integrationDepth The assigned integration depth.
/// @param forceDeep     Whether the instance is force-disintegrated.
/// @param piBase        The block's counter before the instance's root preparation.
/// @return The new template's index.
/// @invariant Leaves `mb.startIntPi` as it found it; writes no other block state.
/// @see discoverThroughTemplates.
int32_t DisintegrationProcessor::buildDiscoveryTemplate(DiscoveryTemplateMemo& memo, StrSpan key, StrSpan core,
    const int32_t* argumentOf, int32_t positionCount, int32_t argumentCount, Memory& mb,
    int iteration, StrSpan validityName, int32_t integrationDepth, bool forceDeep, int piBase) {
    RT_SCOPE_HERE("DISCOVER_TEMPLATE_BUILD");
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(arena), stringFrame(strings);
    // The generic instance: every distinct argument by its placeholder.
    const StrSpan placeholder = templateArgumentPrefix();
    char digits[12];
    int32_t length = core.len + 4;
    for (int32_t p = 0; p < positionCount; ++p)
        length += placeholder.len + templateDecimal(argumentOf[p], digits) + (p > 0 ? 1 : 0);
    char* bytes = strings.allocBytes(length);
    int32_t at = 0;
    const auto put = [&](const char* source, int32_t n) {
        std::memcpy(bytes + at, source, static_cast<std::size_t>(n));
        at += n;
    };
    put("(", 1);
    put(core.ptr, core.len);
    put("[", 1);
    for (int32_t p = 0; p < positionCount; ++p) {
        if (p > 0) put(",", 1);
        put(placeholder.ptr, placeholder.len);
        put(digits, templateDecimal(argumentOf[p], digits));
    }
    put("])", 2);
    assert(at == length);
    const ScratchString generic = ScratchString::wrap(strings, bytes, length);
    const ScratchString genericPrefixed = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strings, StrSpan(generic));
    const int savedPi = mb.startIntPi;
    const int savedInt = mb.startInt;
    const int savedRepl = mb.startIntRepl;
    const int32_t savedNames = mb.nameMap.nameCount();
    assert(piBase >= 0 && piBase < kDiscoveryTemplateCounterShift
        && "buildDiscoveryTemplate: the pi_lev_ counter stays below the generic pass's shift");
    const int genericBase = piBase + kDiscoveryTemplateCounterShift;
    mb.startIntPi = genericBase;
    WorkInstruction instruction(&arena);
    integrationBuilder.prepareIntegrationCore(StrSpan(genericPrefixed), instruction, mb, StrSpan(generic),
        true, nullptr, forceDeep);
    const int32_t prepareDelta = mb.startIntPi - genericBase;
    WorkInstruction prepared(&arena);
    copyInstruction(instruction, prepared);
    CollectedArena collected(&arena);
    NewVarStore definitions(&arena);
    WitnessMetaStore witnesses(arena, integrationDepth, forceDeep);
    disintegrateExprCore2(StrSpan(genericPrefixed), instruction, mb, iteration, collected, definitions,
        validityName, false, false, nullptr, 0, false, StrSpan(), &witnesses);
    assert(mb.startInt == savedInt && mb.startIntRepl == savedRepl && mb.nameMap.nameCount() == savedNames
        && "buildDiscoveryTemplate: the generic pass writes no block state but the pi_lev_ counter");
    (void)savedInt;
    (void)savedRepl;
    (void)savedNames;
    const int32_t discoverDelta = mb.startIntPi - genericBase - prepareDelta;
    mb.startIntPi = savedPi;

    const int32_t templateIndex = memo.templates.size();
    const int32_t generation = iteration == -1 ? 0 : iteration;
    DiscoveryTemplate entry{};
    // The pass left the root instruction as the preparation built it.
    entry.usable = instructionsEqual(instruction, prepared)
        && collected.orSourceKeyIds.empty()
        && collected.unconditionalOrdisKeyIds.empty() && !witnesses.publishing && witnesses.nextSlot == 1
        && witnesses.currentParentElement == -1 && witnesses.shotFrame == nullptr
        && witnesses.trialSlots == nullptr && witnesses.passExcluded == nullptr;
    entry.argumentCount = argumentCount;
    entry.textBegin = memo.localTexts.size();
    entry.recordBegin = memo.records.size();
    entry.slotBegin = memo.slots.size();
    entry.definitionBegin = memo.definitions.size();
    entry.prepareDelta = prepareDelta;
    entry.discoverDelta = discoverDelta;
    // The template's literal tokens are the ids its text compiles mint: one
    // run, since nothing else mints into the memo's literals meanwhile.
    entry.literalBegin = memo.literals.count() + 1;
    const int32_t opBegin = memo.ops.size();
    DirtyState dirty = DirtyState::Clean;
    ColdHashSet<BytesKeyStore> local(&arena, &dirty);
    const auto textOf = [&](StrSpan text) -> int32_t {
        const int32_t before = local.count();
        const int32_t id = local.mint(text);
        if (local.count() != before) {
            assert(id == local.count());
            memo.localTexts.push_back(memo.texts.mint(text));
            entry.usable = compileDiscoveryTemplateText(memo, text, templateIndex, argumentCount, mb.level,
                genericBase, prepareDelta + discoverDelta) && entry.usable;
        }
        return id - 1;
    };
    for (int32_t r = 0; r < collected.recs.size(); ++r) {
        const CollectedRec rec = collected.recs[r];
        if (rec.kind != 1 && rec.kind != 2 && rec.kind != 3) {
            entry.usable = false;
            continue;
        }
        DiscoveryTemplateRecord record{ rec.kind, textOf(collected.strings.keyAt(rec.keyId)), -1, -1 };
        if (rec.aId != 0) record.a = textOf(collected.strings.keyAt(rec.aId));
        if (rec.bId != 0) record.b = textOf(collected.strings.keyAt(rec.bId));
        assert((rec.kind == 2) == (rec.aId == 0) && (rec.kind == 3 || rec.bId == 0));
        memo.records.push_back(record);
    }
    for (int32_t id = 1; id <= witnesses.count(); ++id) {
        const TemporaryWitnessSlot slot = witnesses.slot(id);
        assert(slot.permanentId == 0 && slot.generation == generation
            && "buildDiscoveryTemplate: a discover pass names no witness and keeps the firing generation");
        memo.slots.push_back(DiscoveryTemplateSlot{ slot.kind, slot.parent, slot.structuralPosition,
            slot.subtreeEnd, slot.integrationDepth, slot.parentElement,
            slot.sourceId != 0 ? textOf(witnesses.source(id)) : -1 });
    }
    for (int32_t var = 1; var <= definitions.varCount(); ++var)
        for (int32_t j = 0; j < definitions.elemCount(var); ++j) {
            // The variable's text before the element's, in named locals: the
            // order of the template-local texts does not depend on the
            // compiler's order of evaluating function arguments.
            const int32_t variableText = textOf(definitions.varAt(var));
            const int32_t elementText = textOf(definitions.elemAt(var, j));
            memo.definitions.push_back(packInt32Pair(variableText, elementText));
        }
    entry.textCount = memo.localTexts.size() - entry.textBegin;
    entry.literalCount = memo.literals.count() + 1 - entry.literalBegin;
    for (int32_t id = entry.literalBegin; id < entry.literalBegin + entry.literalCount; ++id)
        assert(static_cast<int32_t>(static_cast<uint64_t>(memo.literals.keyAt(id)) >> 32) == templateIndex
            && "buildDiscoveryTemplate: the template's literals form one run");
    entry.recordCount = memo.records.size() - entry.recordBegin;
    entry.slotCount = memo.slots.size() - entry.slotBegin;
    entry.definitionCount = memo.definitions.size() - entry.definitionBegin;
    int32_t literalBytes = 0;
    int32_t argRefCount = 0;
    int32_t piRefCount = 0;
    for (int32_t s = opBegin; s < memo.ops.size(); ++s) {
        const DiscoveryTemplateOp step = memo.ops[s];
        if (step.type == DiscoveryTemplateOp::kLiteral) literalBytes += step.b;
        else if (step.type == DiscoveryTemplateOp::kArgument) ++argRefCount;
        else ++piRefCount;
    }
    entry.literalBytes = literalBytes;
    entry.argRefCount = argRefCount;
    entry.piRefCount = piRefCount;
    bool rootIsSingleWitnessExistence = false;
    if (entry.usable && witnesses.count() >= 1 && prepared.entityCount() >= 1
        && equalSpans(prepared.category(0), StrSpan("existence", 9))
        && equalSpans(prepared.signature(0), StrSpan(genericPrefixed))) {
        const int32_t rootElemN = prepared.elemCount(0);
        assert(rootElemN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
            && "buildDiscoveryTemplate: root existence element count exceeds cap");
        StrSpan rootElems[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        for (int32_t e = 0; e < rootElemN; ++e) rootElems[e] = prepared.elemAt(0, e);
        StrSpan removedArgs[ExecutionParameters::MAX_KEY_SLOTS];
        const int32_t removedN = gl::DefinitionExpansion::listLastRemovedArgsLE(
            StrSpan("existence", 9), rootElems, rootElemN, removedArgs, ExecutionParameters::MAX_KEY_SLOTS);
        rootIsSingleWitnessExistence = (removedN == 1);
    }
    entry.rootIsSingleWitnessExistence = rootIsSingleWitnessExistence;
    const int32_t keyId = memo.keys.mint(key);
    assert(keyId == templateIndex + 1 && "buildDiscoveryTemplate: one template per new key");
    (void)keyId;
    memo.templates.push_back(entry);
    return templateIndex;
}

/// @brief The discover pass of `disintegrateExpr2` through the bound
///        discover templates.
///
/// @details
/// The block has the batch store and the worker's slot memo bound
/// (`ScopedDiscoveryTemplates`, D-1110). An
/// instance without a shape key (`discoveryTemplateKey`) runs the walk. The
/// batch store is asked first: an
/// instance runs the walk when the template is unusable or does not fit its
/// arguments (`discoveryTemplateFits`) and takes it otherwise. On a miss the
/// slot memo serves: the first instance of a shape builds its template there
/// (`buildDiscoveryTemplate`); an
/// instance whose template is unusable or does not fit runs the walk. An instance
/// that takes a usable template, from the batch store or the slot memo, gets
/// its collection, definitions and witness slots from it
/// (`instantiateDiscoveryTemplate`) and advances the block's `pi_lev_` counter
/// by the names the pass mints. Every walk run here writes no block state but the
/// `pi_lev_` counter (asserted).
///
/// @param expr             The instance.
/// @param prefixed         The instance with `u_` arguments.
/// @param instruction      Its root instruction.
/// @param mb               The block with the batch store and a slot memo bound.
/// @param iteration        The firing generation.
/// @param validityName     The scope of the disintegration.
/// @param integrationDepth The assigned integration depth.
/// @param forceDeep        Whether the instance is force-disintegrated.
/// @param piBase           The block's counter before the instance's root preparation.
/// @param collected        The pass's empty collection.
/// @param definitions      The pass's empty definition store.
/// @param witnesses        The pass's empty witness store.
/// @return Void.
/// @invariant The result and the block's counter are the walk's. The batch
///            store is only read.
/// @see disintegrateExpr2, DiscoveryTemplateStore::adopt.
void DisintegrationProcessor::discoverThroughTemplates(StrSpan expr, StrSpan prefixed,
    WorkInstruction& instruction, Memory& mb, int iteration, StrSpan validityName, int32_t integrationDepth,
    bool forceDeep, int piBase, CollectedArena& collected, NewVarStore& definitions,
    WitnessMetaStore& witnesses) {
    assert(mb.discoveryTemplates != nullptr && mb.discoveryTemplateBatch != nullptr);
    const DiscoveryTemplateMemo& batch = *mb.discoveryTemplateBatch;
    DiscoveryTemplateMemo& memo = *mb.discoveryTemplates;
    const auto walk = [&](WorkInstruction& root, CollectedArena& toCollected, NewVarStore& toDefinitions,
                          WitnessMetaStore& toWitnesses) {
        const int startInt = mb.startInt;
        const int startRepl = mb.startIntRepl;
        const int32_t names = mb.nameMap.nameCount();
        disintegrateExprCore2(prefixed, root, mb, iteration, toCollected, toDefinitions, validityName,
            false, false, nullptr, 0, false, StrSpan(), &toWitnesses);
        assert(mb.startInt == startInt && mb.startIntRepl == startRepl && mb.nameMap.nameCount() == names
            && "discoverThroughTemplates: a walk writes no block state but the pi_lev_ counter");
        (void)startInt;
        (void)startRepl;
        (void)names;
    };
    constexpr int32_t kKeyCap = 256;
    char key[kKeyCap];
    int32_t keyLength = 0;
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    int32_t argumentCount = 0;
    int32_t argumentOf[ExecutionParameters::MAX_ARITY];
    int32_t positionCount = 0;
    if (!discoveryTemplateKey(expr, integrationDepth, forceDeep, mb.level, key, kKeyCap, keyLength,
            arguments, argumentCount, argumentOf, positionCount)) {
        walk(instruction, collected, definitions, witnesses);
        return;
    }
    const StrSpan shape(key, keyLength);
    const int32_t generation = iteration == -1 ? 0 : iteration;
    // An instance takes a usable fitting template: its result from the
    // template, the counter advanced by the pass's names.
    const auto take = [&](const DiscoveryTemplateMemo& from, int32_t index) {
        const DiscoveryTemplate entry = from.templates[index];
        assert(entry.usable && "discoverThroughTemplates: an instance takes a usable template");
        assert(mb.startIntPi - piBase == entry.prepareDelta
            && "discoverThroughTemplates: the instance's preparation is its shape's");
        instantiateDiscoveryTemplate(from, index, arguments, mb.level, piBase, generation, collected, definitions,
            witnesses);
        mb.startIntPi += entry.discoverDelta;
    };
    // The batch store first.
    const int32_t batchIndex = batch.find(shape);
    if (batchIndex >= 0) {
        if (!discoveryTemplateFits(batch, batchIndex, arguments, argumentCount)) {
            walk(instruction, collected, definitions, witnesses);
            return;
        }
        take(batch, batchIndex);
        return;
    }
    int32_t templateIndex = memo.find(shape);
    if (templateIndex < 0) {
        int32_t open = 1;
        while (expr.ptr[open] != '[') ++open;
        templateIndex = buildDiscoveryTemplate(memo, shape, StrSpan(expr.ptr + 1, open - 1), argumentOf,
            positionCount, argumentCount, mb, iteration, validityName, integrationDepth, forceDeep, piBase);
    }
    if (!discoveryTemplateFits(memo, templateIndex, arguments, argumentCount)) {
        walk(instruction, collected, definitions, witnesses);
        return;
    }
    take(memo, templateIndex);
}

// Turn optimizations OFF for just this section
//#pragma optimize("", off)






// In GL_Quick_VS/GL_Quick/src/analyze_expressions.cpp

/// @brief Flatten one compiled OR entity into its ordered atomic leaves in the
///        current working instruction.
///
/// @details
/// The instantiated `WorkInstruction` already contains the outer OR and every
/// recursively prepared child entity. This function walks that read-only graph
/// without re-parsing or re-substituting strings: a child whose exact signature
/// resolves to another `or` entity is expanded immediately in the same call;
/// any non-OR child is appended as one leaf. Element order is preserved across
/// both left- and right-nested shapes. Duplicate entity records must be
/// structurally identical, cycle paths assert, and capacity overflow
/// asserts before a write. The explicit traversal stack is stack-only and the
/// function mints and allocates nothing.
///
/// @param instructions The instantiated, read-only instruction graph.
/// @param rootEntity The entity index of the outer OR.
/// @param out Caller array receiving ordered leaf spans.
/// @param cap Capacity of @p out.
/// @return Number of leaves written; always at least two.
/// @invariant Every returned span aliases `instructions`; the outer entity and
///            every nested entity are category `or` with at least
///            two elements.
/// @see DisintegrationProcessor::disintegrateExprCore2.
int32_t DisintegrationProcessor::flattenOrLeaves(
    const WorkInstruction& instructions,
    int32_t rootEntity,
    StrSpan* out,
    int32_t cap) const {
    assert(rootEntity >= 0 && rootEntity < instructions.entityCount());
    assert(out != nullptr);
    assert(cap >= 2);
    assert(cap <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
    assert(equalSpans(instructions.category(rootEntity), StrSpan("or", 2)));

    StrSpan recursionPath[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    struct Frame {
        int32_t entityIndex;
        int32_t elemIdx;
        int32_t elemCount;
    };
    Frame frames[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    int32_t outCount = 0;
    int32_t sp = -1;

    const auto pushEntity = [&](int32_t entityIndex) {
        assert(entityIndex >= 0 && entityIndex < instructions.entityCount());
        assert(equalSpans(instructions.category(entityIndex), StrSpan("or", 2)));
        const StrSpan signature = instructions.signature(entityIndex);
        const int32_t depth = sp + 1;
        for (int32_t i = 0; i < depth; ++i) {
            assert(!equalSpans(recursionPath[i], signature)
                && "flattenOrLeaves: cyclic OR instruction");
        }
        assert(depth < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
            && "flattenOrLeaves: OR depth exceeds cap");
        recursionPath[depth] = signature;
        const int32_t elementCount = instructions.elemCount(entityIndex);
        assert(elementCount >= 2
            && "flattenOrLeaves: OR entity has fewer than two elements");
        sp = depth;
        frames[sp] = { entityIndex, 0, elementCount };
    };

    pushEntity(rootEntity);
    while (sp >= 0) {
        Frame& f = frames[sp];
        bool descended = false;
        while (f.elemIdx < f.elemCount) {
            const StrSpan element = instructions.elemAt(f.entityIndex, f.elemIdx++);
            int32_t childEntity = -1;
            for (int32_t candidate = 0;
                 candidate < instructions.entityCount(); ++candidate) {
                if (!equalSpans(instructions.signature(candidate), element)) continue;
                if (childEntity < 0) {
                    childEntity = candidate;
                    continue;
                }

                assert(equalSpans(instructions.category(childEntity),
                                  instructions.category(candidate))
                    && instructions.elemCount(childEntity)
                        == instructions.elemCount(candidate)
                    && "flattenOrLeaves: duplicate signature differs");
                for (int32_t j = 0; j < instructions.elemCount(childEntity); ++j) {
                    assert(equalSpans(instructions.elemAt(childEntity, j),
                                      instructions.elemAt(candidate, j))
                        && "flattenOrLeaves: duplicate signature differs");
                }
            }

            if (childEntity >= 0
                && equalSpans(instructions.category(childEntity), StrSpan("or", 2))) {
                pushEntity(childEntity);
                descended = true;
                break;
            }
            assert(outCount < cap
                && "flattenOrLeaves: leaf count exceeds cap");
            out[outCount++] = element;
        }
        if (!descended) --sp;
    }
    assert(sp == -1);
    assert(outCount >= 2);
    return outCount;
}

/// @brief Expand one expression through an instruction substitution view iteratively.
/// @details The traversal, witness order, history and OR decisions are unchanged.
/// Witness unfolding creates a read-only substitution view; instruction extension
/// and concrete OR consumers materialize only their current view.
/// @param expr Expression at this traversal node.
/// @param instructions Current instruction view.
/// @param memoryBlock Owning logic block.
/// @param iteration Firing generation.
/// @param collected Expansion products and history carriers.
/// @param newVarMap Temporary witnesses and their defining elements.
/// @param validityName Current validity scope.
/// @param trackHistoryLocal Whether history may be emitted.
/// @param allowOrDisintegration Existing unconditional OR signal.
/// @param orSeedLevels Caller-owned source levels.
/// @param orSeedLevelCount Number of source levels.
/// @param allowOrProbe Whether demand-based OR processing is enabled.
/// @param parentWitness Enclosing witness token, or the root empty token.
/// @param witnessMeta Current discovery or publication metadata.
/// @param integrationPremise The expression is the deposited premise of an
///        implication being integrated; child frames keep the default false,
///        so only the root reacts (D-460).
/// @param conjecturePremise The expression is, or is reached by existence
///        unfolding from, a conjecture's non-anchor premise seeded into its
///        block; an OR reached this way opens with the rule-product permission
///        where the block has proof work (D-495) and is marked for the flag-6
///        unconditional-ordis mail (D-528).
///        Existence unfolding keeps it; conjunction and implication unfolding
///        drop it.
/// @param recursionHead The expression is, or is reached by existence or
///        one-element-alias unfolding from, a fired induction hypothesis
///        (D-356), so an OR reached this way opens unconditionally where the
///        block has proof work and records its cohort in
///        `LbMemory::forcedOrCohorts` (D-527), without marking
///        `unconditionalOrdis` for flag-6 child mail; existence and
///        one-element-alias unfolding keep it, while conjunction, implication,
///        and shot-head unfolding drop it.
/// @return Void.
/// @invariant Child substitution views cannot mutate their parent instruction.
/// @see DisintInstructionView, disintegrateExprCore2.
void DisintegrationProcessor::disintegrateExprCoreView(StrSpan expr,
    DisintInstructionView& instructions,
    Memory& memoryBlock,
    int iteration,
    CollectedArena& collected,
    NewVarStore& newVarMap,
    StrSpan validityName,
    bool trackHistoryLocal,
    bool allowOrDisintegration,
    const int* orSeedLevels,
    int32_t orSeedLevelCount,
    bool allowOrProbe,
    StrSpan parentWitness,
    WitnessMetaStore* witnessMeta,
    bool integrationPremise,
    bool conjecturePremise,
    bool recursionHead) {
    if (iteration == -1) {
        iteration = 0;
    }
    // The lean discover pass leaves out the work whose products no later
    // stage of disintegrateExpr2 reads: implication records, the preparation
    // and walk of an atomic shot head, the rules and history of the
    // contraposition compacts.
    const bool leanDiscover = witnessMeta != nullptr && !witnessMeta->publishing;

    ScratchArena& sArena = workerStringScratch();
    ScratchArena& genArena = workerGenScratch();
    const LbArena::Mark rootStringMark = sArena.mark();
    const LbArena::Mark rootGenMark = genArena.mark();

    enum class CoreFrameKind : uint8_t {
        Enter,
        PopAfterChild,
        NegatedExistenceLoop,
        AndChildrenLoop,
        ExistenceNoRemovedLoop,
        MultiWitnessLoop,
        SingleWitnessLoop
    };

    struct ShotFill {
        ShotFrame* frame;
        int32_t binder;
    };
    static constexpr int32_t kMaxShotFills = 16;

    struct CoreFrame {
        CoreFrameKind kind = CoreFrameKind::Enter;
        StrSpan expr;
        DisintInstructionView* view = nullptr;
        StrSpan parentWitness;
        bool integrationPremise = false;
        bool conjecturePremise = false;
        bool recursionHead = false;
        LbArena::Mark frameMark{};

        ScratchString currentStatement;
        StrSpan entCategory;
        StrSpan entSignature;
        StrSpan entElems[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS]{};
        int32_t entElemN = 0;

        // Negated existence state
        const StaticLogicalEntity* negLe = nullptr;
        StrReplacement negPairs[ExecutionParameters::MAX_ARITY]{};
        int32_t negSigN = 0;
        StrSpan expClean;
        StrSpan goalCopy;
        int32_t negImpIdx = 0;
        LbArena::Mark childMark{};
        bool hasChildMark = false;

        // Shared element/child loop index
        int32_t childIdx = 0;

        // Multi-witness and single-witness state
        StrSpan boundVar;
        int32_t removedN = 0;
        int32_t witnessIds[ExecutionParameters::MAX_KEY_SLOTS]{};
        StrSpan newVars[ExecutionParameters::MAX_KEY_SLOTS]{};
        StrReplacement uPairs[ExecutionParameters::MAX_KEY_SLOTS]{};
        StrSpan renamedElemSpans[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS]{};
        std::optional<DisintInstructionView> ownedView;
        int32_t savedParentElement = -1;

        ShotFill shotFills[kMaxShotFills]{};
        int32_t shotFillN = 0;
        ShotFrame ownShotFrame{};
        int32_t passStep = 0;
        int32_t singlePhase = 0;
        LbArena::Mark passMark{};
        bool hasPassMark = false;
        LbArena::Mark shotChildMark{};
        bool hasShotChildMark = false;
        int32_t activeWitnessId = 0;
        StrSpan activeNewVar;
        ShotFrame* savedEnclosingShotFrame = nullptr;
        StrReplacement singleUPair{};
        StrSpan shotHeads[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS]{};
        int32_t shotFillOf[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS]{};
        const StaticDisintegrationShot* shotOf[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS]{};
        int32_t shotN = 0;
        WorkInstruction* materializedConcrete = nullptr;
        StrSpan shotGoalCopy;
    };
    static_assert(alignof(CoreFrame) <= 16, "CoreFrame alignment exceeds LbArena::alloc cap");

    constexpr int32_t kMaxCoreDepth = 64;
    CoreFrame* frames[kMaxCoreDepth]{};
    LbArena::Mark frameGenMarks[kMaxCoreDepth]{};
    int32_t sp = -1;

    struct CoreStackGuard {
        CoreFrame** frames;
        LbArena::Mark* frameGenMarks;
        int32_t& sp;
        ScratchArena& sArena;
        ScratchArena& genArena;
        LbArena::Mark rootStringMark;
        LbArena::Mark rootGenMark;
        ~CoreStackGuard() {
            while (sp >= 0) {
                const LbArena::Mark fm = frames[sp]->frameMark;
                frames[sp]->~CoreFrame();
                sArena.rewind(fm);
                genArena.rewind(frameGenMarks[sp]);
                --sp;
            }
            sArena.rewind(rootStringMark);
            genArena.rewind(rootGenMark);
        }
    } guard{ frames, frameGenMarks, sp, sArena, genArena, rootStringMark, rootGenMark };

    const auto pushCoreFrame = [&](StrSpan nodeExpr, DisintInstructionView* nodeView, StrSpan nodeParentWitness,
                                   bool nodeIntPremise, bool nodeConjPremise, bool nodeRecHead) {
        assert(sp + 1 < kMaxCoreDepth && "disintegrateExprCoreView: traversal depth exceeds cap");
        const int32_t nextIdx = sp + 1;
        frameGenMarks[nextIdx] = genArena.mark();
        const LbArena::Mark fm = sArena.mark();
        void* raw = genArena.resolve(genArena.alloc(
            static_cast<int32_t>(sizeof(CoreFrame)), static_cast<int32_t>(alignof(CoreFrame))));
        CoreFrame* nf = new (raw) CoreFrame();
        nf->kind = CoreFrameKind::Enter;
        nf->expr = nodeExpr;
        nf->view = nodeView;
        nf->parentWitness = nodeParentWitness;
        nf->integrationPremise = nodeIntPremise;
        nf->conjecturePremise = nodeConjPremise;
        nf->recursionHead = nodeRecHead;
        nf->frameMark = fm;
        frames[nextIdx] = nf;
        sp = nextIdx;
    };

    const auto popCoreFrame = [&]() {
        assert(sp >= 0);
        const LbArena::Mark fm = frames[sp]->frameMark;
        frames[sp]->~CoreFrame();
        sArena.rewind(fm);
        genArena.rewind(frameGenMarks[sp]);
        --sp;
    };

    const auto trackExpansionHistory = [&](StrSpan nodeExpr, StrSpan thCategory, StrSpan thSignature,
                                           const StrSpan* thElems, int32_t thElemN, bool trackChildren) {
        if (!parameters.trackHistory || !trackHistoryLocal) return;
        RT_SCOPE_HERE("CORE_EXPANSION_HISTORY");
        const ScratchString exprClean = gl::DefinitionExpansion::removeUPrefixScratch(sArena, nodeExpr);
        const OriginDep expDeps[1] = { { StrSpan(exprClean), validityName } };
        const ScratchString expandedSignature = gl::DefinitionExpansion::expandSignature(
            thCategory, thSignature, thElems, thElemN, sArena);
        emitDisintOrigin(memoryBlock, StrSpan(expandedSignature), validityName,
            OriginTag::expansion, expDeps, 1, trackHistoryLocal, true, true);
        if (trackChildren) {
            const OriginDep disDeps[1] = { { StrSpan(expandedSignature), validityName } };
            for (int32_t te = 0; te < thElemN; ++te) {
                const ScratchString elemClean = gl::DefinitionExpansion::removeUPrefixScratch(sArena, thElems[te]);
                emitDisintOrigin(memoryBlock, StrSpan(elemClean), validityName,
                    OriginTag::disintegration, disDeps, 1, trackHistoryLocal, true, true);
            }
        }
    };

    const auto acquireWitnessSlot = [&](const CoreFrame& ownerFrame, TemporaryWitnessKind kind,
                                        bool hasExplicitParent, int32_t explicitParentId,
                                        int32_t explicitParentElem, bool forbidSkip,
                                        int32_t& outWitnessId, StrSpan& outVar) -> bool {
        if (witnessMeta->publishing) {
            const int32_t witnessId = witnessMeta->nextSlot++;
            const TemporaryWitnessSlot recorded = witnessMeta->slot(witnessId);
            assert(recorded.kind == kind && recorded.generation == iteration);
            if (recorded.permanentId == 0 || !witnessMeta->publishes(witnessId)) {
                assert(!forbidSkip
                    && "disintegrateExprCoreView: multi-witness counterexample publishes all or none");
                witnessMeta->nextSlot = recorded.subtreeEnd;
                return false;
            }
            outWitnessId = witnessId;
            outVar = StrSpan(copySpanScratch(sArena, witnessMeta->permanent(witnessId)));
            return true;
        }
        const int32_t parentId = hasExplicitParent
            ? explicitParentId
            : (ownerFrame.parentWitness.empty() ? 0 : witnessMeta->lookup(ownerFrame.parentWitness));
        assert(hasExplicitParent || ownerFrame.parentWitness.empty() || parentId != 0);
        const int32_t parentElem = parentId == 0 ? -1
            : (hasExplicitParent ? explicitParentElem : witnessMeta->currentParentElement);
        assert((parentId == 0 || parentElem >= 0)
            && "disintegrateExprCore2: a nested witness knows its parent element");
        outWitnessId = witnessMeta->append(kind, iteration, parentId,
            witnessMeta->count(), StrSpan(ownerFrame.currentStatement),
            witnessMeta->integrationDepth, parentElem);
        outVar = StrSpan(copySpanScratch(sArena, witnessMeta->token(outWitnessId)));
        return true;
    };

    const auto closeWitnessSlot = [&](int32_t witnessId) {
        if (witnessMeta->publishing)
            assert(witnessMeta->nextSlot == witnessMeta->slot(witnessId).subtreeEnd);
        else
            witnessMeta->closeSubtree(witnessId);
    };

    const auto recordShotHistory = [&](const ShotFrame& frame, const StaticDisintegrationShot& shot,
                                       int32_t binder, StrSpan head, WorkInstruction& concrete) {
        ScratchScope historyScope(sArena);
        const ScratchString compact = instantiateShotText(shot.universal, frame, -1, sArena);
        int32_t ruleEntity = -1;
        for (int32_t e = 0; e < concrete.entityCount() && ruleEntity < 0; ++e)
            if (equalSpans(concrete.signature(e), StrSpan(compact))) ruleEntity = e;
        assert(ruleEntity >= 0 && equalSpans(concrete.category(ruleEntity), StrSpan("implication", 11))
            && "disintegrateExprCore2: a shot's universal is an implication entity of its path");
        StrSpan ruleElements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        const int32_t ruleElementN = concrete.elemCount(ruleEntity);
        assert(ruleElementN >= 2 && ruleElementN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
            && "disintegrateExprCore2: a shot's universal has premises and a head");
        for (int32_t j = 0; j < ruleElementN; ++j) ruleElements[j] = concrete.elemAt(ruleEntity, j);
        const ScratchString rule = gl::DefinitionExpansion::expandSignature(StrSpan("implication", 11),
            concrete.signature(ruleEntity), ruleElements, ruleElementN, sArena);
        const int32_t premiseN = shot.premises.size();
        assert(premiseN > 0 && premiseN <= kMaxShotPremises
            && "disintegrateExprCore2: a shot names its premises");
        StrSpan premises[kMaxShotPremises];
        for (int32_t p = 0; p < premiseN; ++p)
            premises[p] = StrSpan(instantiateShotText(shot.premises[p],
                frame, binder, sArena));
        constexpr int32_t kRepeatCapacity = 64;
        UniversalShot repeated[kRepeatCapacity];
        const int32_t repeatedN = shootUniversal(StrSpan(rule), premises, premiseN, sArena,
            repeated, kRepeatCapacity);
        const ScratchString headClean = gl::DefinitionExpansion::removeUPrefixScratch(sArena, head);
        bool fired = false;
        for (int32_t k = 0; k < repeatedN && !fired; ++k) {
            const ScratchString firedClean =
                gl::DefinitionExpansion::removeUPrefixScratch(sArena, StrSpan(repeated[k].head));
            fired = equalSpans(StrSpan(firedClean), StrSpan(headClean));
        }
        assert(fired && "disintegrateExprCore2: a shot repeats on the actual products of its path");
        OriginDep deps[1 + kMaxShotPremises];
        deps[0] = OriginDep{ StrSpan(rule), validityName };
        for (int32_t p = 0; p < premiseN; ++p) {
            const ScratchString premiseClean = gl::DefinitionExpansion::removeUPrefixScratch(sArena, premises[p]);
            deps[1 + p] = OriginDep{ StrSpan(premiseClean), validityName };
        }
        sortOriginDeps(deps + 1, deps + 1 + premiseN);
        emitDisintOrigin(memoryBlock, StrSpan(headClean), validityName, OriginTag::implication,
            deps, 1 + premiseN, trackHistoryLocal, false, true);
    };

    pushCoreFrame(expr, &instructions, parentWitness, integrationPremise, conjecturePremise, recursionHead);

    while (sp >= 0) {
        CoreFrame& f = *frames[sp];
        switch (f.kind) {
        case CoreFrameKind::PopAfterChild: {
            popCoreFrame();
            break;
        }
        case CoreFrameKind::NegatedExistenceLoop: {
            if (f.hasChildMark) {
                sArena.rewind(f.childMark);
                f.hasChildMark = false;
            }
            bool pushed = false;
            while (f.negImpIdx < f.negLe->implications.size()) {
                const StrSpan tmpl = f.negLe->implications[f.negImpIdx++];
                if (existenceRuleCompiler.isTypingDirectionCompact(tmpl)
                    && !ExistenceRuleCompiler::existenceBodyExpandsWhenNegated(*f.negLe, this->definitions)) {
                    continue;
                }
                f.childMark = sArena.mark();
                f.hasChildMark = true;
                const ScratchString inst = replaceKeysScratch(sArena, tmpl, f.negPairs, f.negSigN);
                const ScratchString instClean = gl::DefinitionExpansion::removeUPrefixScratch(sArena, StrSpan(inst));
                collected.insertChild(StrSpan(f.currentStatement), StrSpan(instClean));
                const OriginDep expDeps[1] = { { f.expClean, validityName } };
                emitDisintOrigin(memoryBlock, StrSpan(instClean), validityName,
                    OriginTag::expansion, expDeps, 1, trackHistoryLocal, false, true);
                integrationBuilder.prepareIntegrationCore(StrSpan(inst), f.view->materialize(sArena), memoryBlock,
                    f.goalCopy);
                pushCoreFrame(StrSpan(inst), f.view, f.parentWitness, false, false, false);
                pushed = true;
                break;
            }
            if (!pushed) popCoreFrame();
            break;
        }
        case CoreFrameKind::AndChildrenLoop: {
            if (f.childIdx < f.entElemN) {
                const int32_t i = f.childIdx++;
                pushCoreFrame(f.entElems[i], f.view, f.parentWitness, false, false, false);
                break;
            }
            trackExpansionHistory(f.expr, f.entCategory, f.entSignature, f.entElems, f.entElemN, true);
            {
                RT_SCOPE_HERE("CORE_CONTRAPOSITION");
                if (leanDiscover)
                    collectContrapositionKeys(f.entSignature, StrSpan(f.currentStatement), collected);
                else
                    collectContrapositionProducts(f.entSignature, StrSpan(f.currentStatement),
                        memoryBlock, collected, validityName, trackHistoryLocal, iteration);
            }
            popCoreFrame();
            break;
        }
        case CoreFrameKind::ExistenceNoRemovedLoop: {
            if (f.childIdx < f.entElemN) {
                const int32_t i = f.childIdx++;
                pushCoreFrame(f.entElems[i], f.view, f.parentWitness,
                    /*integrationPremise=*/false, f.conjecturePremise, f.recursionHead);
                break;
            }
            popCoreFrame();
            break;
        }
        case CoreFrameKind::MultiWitnessLoop: {
            if (f.childIdx < f.entElemN) {
                const int32_t i = f.childIdx++;
                witnessMeta->currentParentElement = i;
                pushCoreFrame(f.renamedElemSpans[i], &f.ownedView.value(),
                    f.newVars[f.removedN - 1], /*integrationPremise=*/false,
                    f.conjecturePremise, f.recursionHead);
                break;
            }
            witnessMeta->currentParentElement = f.savedParentElement;
            f.ownedView.reset();
            for (int32_t r = f.removedN - 1; r >= 0; --r)
                closeWitnessSlot(f.witnessIds[r]);
            popCoreFrame();
            break;
        }
        case CoreFrameKind::SingleWitnessLoop: {
            if (f.singlePhase == 0) {
                if (f.passStep > 1) {
                    popCoreFrame();
                    break;
                }
                TemporaryWitnessKind kind = (f.passStep == 0)
                    ? TemporaryWitnessKind::Algebra
                    : TemporaryWitnessKind::Integration;
                if (kind == TemporaryWitnessKind::Integration && witnessMeta->forceIntegration)
                    kind = TemporaryWitnessKind::Forced;
                f.passMark = sArena.mark();
                f.hasPassMark = true;
                if (!acquireWitnessSlot(f, kind, false, 0, -1, false, f.activeWitnessId, f.activeNewVar)) {
                    sArena.rewind(f.passMark);
                    f.hasPassMark = false;
                    ++f.passStep;
                    if (f.passStep > 1) popCoreFrame();
                    break;
                }
                if (parameters.trackHistory && trackHistoryLocal) {
                    assert(witnessMeta->publishing);
                    ScratchScope historyScope(sArena);
                    const StrReplacement replacement{ f.boundVar, f.activeNewVar };
                    StrSpan elements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                    for (int32_t i = 0; i < f.entElemN; ++i)
                        elements[i] = replaceKeysScratch(sArena, f.entElems[i], &replacement, 1);
                    trackExpansionHistory(f.expr, f.entCategory, f.entSignature, elements, f.entElemN, true);
                }
                for (int32_t k = 0; k < f.shotFillN; ++k)
                    f.shotFills[k].frame->binderToken[f.shotFills[k].binder] = f.activeNewVar;
                f.savedEnclosingShotFrame = witnessMeta->shotFrame;
                if (f.ownShotFrame.owner != nullptr) witnessMeta->shotFrame = &f.ownShotFrame;

                const StrReplacement rnPair{ f.boundVar, f.activeNewVar };
                assert(f.entElemN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                    && "disintegrateExprCore2 processPath: element count exceeds cap");
                for (int32_t i = 0; i < f.entElemN; ++i)
                    f.renamedElemSpans[i] = StrSpan(replaceKeysScratch(sArena, f.entElems[i], &rnPair, 1));

                f.shotN = 0;
                for (int32_t k = 0; k < f.shotFillN; ++k) {
                    for (const StaticDisintegrationShot& shot : f.shotFills[k].frame->owner->shots) {
                        if (shot.binder != f.shotFills[k].binder) continue;
                        const ScratchString head = instantiateShotText(shot.head, *f.shotFills[k].frame,
                            f.shotFills[k].binder, sArena);
                        if (spanListContains(f.renamedElemSpans, f.entElemN, StrSpan(head))
                            || spanListContains(f.shotHeads, f.shotN, StrSpan(head))) continue;
                        assert(f.entElemN + f.shotN < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                            && "disintegrateExprCore2 processPath: elements and shot heads exceed the cap");
                        f.shotHeads[f.shotN] = StrSpan(head);
                        f.shotFillOf[f.shotN] = k;
                        f.shotOf[f.shotN] = &shot;
                        ++f.shotN;
                    }
                }

                if (!witnessMeta->publishing) {
                    for (int32_t i = 0; i < f.entElemN; ++i)
                        newVarMap.addElement(f.activeNewVar, f.renamedElemSpans[i]);
                    for (int32_t i = 0; i < f.shotN; ++i)
                        newVarMap.addElement(f.activeNewVar, f.shotHeads[i]);
                }

                assert(!startsWithSpan(f.boundVar, "u_", 2));
                f.singleUPair = StrReplacement{ f.boundVar, uPrefixScratch(sArena, f.activeNewVar) };
                f.ownedView.emplace(*f.view, f.singleUPair);
                f.savedParentElement = witnessMeta->currentParentElement;
                f.childIdx = 0;
                f.singlePhase = 1;
            }
            if (f.singlePhase == 1) {
                if (f.childIdx < f.entElemN) {
                    const int32_t i = f.childIdx++;
                    witnessMeta->currentParentElement = i;
                    pushCoreFrame(f.renamedElemSpans[i], &f.ownedView.value(), f.activeNewVar,
                        /*integrationPremise=*/false, f.conjecturePremise, f.recursionHead);
                    break;
                }
                if (f.shotN > 0) {
                    f.shotGoalCopy = StrSpan(copySpanScratch(sArena, f.ownedView->markedGoal()));
                    // The path's concrete instruction, copied when the first
                    // head that needs it is prepared.
                    f.materializedConcrete = nullptr;
                    f.childIdx = 0;
                    f.hasShotChildMark = false;
                    f.singlePhase = 2;
                } else {
                    f.singlePhase = 3;
                }
            }
            if (f.singlePhase == 2) {
                if (f.hasShotChildMark) {
                    sArena.rewind(f.shotChildMark);
                    f.hasShotChildMark = false;
                }
                bool shotPushed = false;
                while (f.childIdx < f.shotN) {
                    const int32_t i = f.childIdx++;
                    f.shotChildMark = sArena.mark();
                    f.hasShotChildMark = true;
                    const ScratchString headU = gl::DefinitionExpansion::addMissingUScratch(sArena, f.shotHeads[i]);
                    if (leanDiscover) {
                        // An atomic head's walk records only its key, the
                        // u_-stripped text it looks up, whether or not it finds
                        // the head's entity; its preparation mints no name and
                        // adds an atomic entity whose signature fixes its
                        // category and elements, so no later lookup of the path
                        // tells it apart from the same entity added later.
                        const StaticLogicalEntity* headEntity =
                            this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(StrSpan(headU)));
                        if (headEntity != nullptr && headEntity->category == EntityCategory::Atomic) {
                            collected.ensureKey(StrSpan(
                                gl::DefinitionExpansion::removeUPrefixScratch(sArena, StrSpan(headU))));
                            sArena.rewind(f.shotChildMark);
                            f.hasShotChildMark = false;
                            continue;
                        }
                    }
                    if (f.materializedConcrete == nullptr)
                        f.materializedConcrete = &f.ownedView->materialize(sArena);
                    integrationBuilder.prepareIntegrationCore(StrSpan(headU), *f.materializedConcrete, memoryBlock,
                        f.shotGoalCopy, true);
                    if (witnessMeta->publishing && parameters.trackHistory && trackHistoryLocal)
                        recordShotHistory(*f.shotFills[f.shotFillOf[i]].frame, *f.shotOf[i],
                            f.shotFills[f.shotFillOf[i]].binder, f.shotHeads[i], *f.materializedConcrete);
                    witnessMeta->currentParentElement = f.entElemN + i;
                    pushCoreFrame(f.shotHeads[i], &f.ownedView.value(), f.activeNewVar,
                        /*integrationPremise=*/false, /*conjecturePremise=*/false,
                        /*recursionHead=*/false);
                    shotPushed = true;
                    break;
                }
                if (shotPushed) break;
                f.singlePhase = 3;
            }
            if (f.singlePhase == 3) {
                witnessMeta->currentParentElement = f.savedParentElement;
                f.ownedView.reset();
                f.materializedConcrete = nullptr;
                for (int32_t k = 0; k < f.shotFillN; ++k)
                    f.shotFills[k].frame->binderToken[f.shotFills[k].binder] = StrSpan();
                if (f.hasPassMark) {
                    sArena.rewind(f.passMark);
                    f.hasPassMark = false;
                }
                witnessMeta->shotFrame = f.savedEnclosingShotFrame;
                closeWitnessSlot(f.activeWitnessId);
                ++f.passStep;
                f.singlePhase = 0;
                if (f.passStep > 1) popCoreFrame();
            }
            break;
        }
        case CoreFrameKind::Enter: {
            const ScratchString addedExpression = gl::DefinitionExpansion::addMissingUScratch(sArena, f.expr);
            const StrSpan addedSpan(addedExpression);

            int32_t hit = -1;
            {
                RT_SCOPE_HERE("CORE_HIT_SEARCH");
                int32_t prefixLength = 0;
                while (prefixLength < addedSpan.len && addedSpan.ptr[prefixLength] != '['
                       && addedSpan.ptr[prefixLength] != ',')
                    ++prefixLength;
                const bool prefixKnown = prefixLength < addedSpan.len;
                for (int32_t i = 0; i < f.view->entityCount(); ++i) {
                    if (prefixKnown) {
                        const StrSpan concrete = f.view->concreteSignature(i);
                        if (concrete.len <= prefixLength
                            || std::memcmp(concrete.ptr, addedSpan.ptr,
                                   static_cast<std::size_t>(prefixLength + 1)) != 0)
                            continue;
                    }
                    ScratchScope signatureFrame(sArena);
                    if (equalSpans(f.view->signature(i, sArena), addedSpan)) { hit = i; break; }
                }
            }

            if (hit < 0) {
                if (startsWithSpan(addedSpan, "!(", 2)) {
                    const StrSpan innerExpr(addedSpan.ptr + 1, addedSpan.len - 1);
                    const StrSpan negCore = extractExpressionUniversalSpan(innerExpr);
                    const StaticLogicalEntity* negLe = this->definitions.staticImage().compiledEntity(negCore);
                    if (negLe != nullptr && negLe->category == EntityCategory::Existence
                        && negLe->elements.size() == 2) {
                        assert(negLe->implications.size()
                                == existenceRuleCompiler.existenceImplicationCount(*negLe)
                            && "negated-existence expansion: existence-implication list incomplete (I-209)");
                        if (!negLe->implications.empty()) {
                            f.negLe = negLe;
                            f.negSigN = bindSignatureArgs(negLe->signature, innerExpr, f.negPairs);
                            f.currentStatement = gl::DefinitionExpansion::removeUPrefixScratch(sArena, addedSpan);
                            const ScratchString expClean = gl::DefinitionExpansion::removeUPrefixScratch(sArena, f.expr);
                            f.expClean = StrSpan(expClean);
                            f.goalCopy = StrSpan(copySpanScratch(sArena, f.view->markedGoal()));
                            f.negImpIdx = 0;
                            f.hasChildMark = false;
                            f.kind = CoreFrameKind::NegatedExistenceLoop;
                            break;
                        }
                    }

                    const bool negatedConjunction = negLe != nullptr && negLe->category == EntityCategory::And;
                    const bool namedConjunction = negatedConjunction
                        && !isNumberedCompilationName(negCore, negLe->categoryText);
                    if (namedConjunction || (negatedConjunction && f.integrationPremise)) {
                        StrReplacement substitutions[ExecutionParameters::MAX_ARITY];
                        const int32_t signatureCount = bindSignatureArgs(
                            negLe->signature, innerExpr, substitutions);
                        StrSpan leaves[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                        int32_t leafCount = 0;
                        for (const StrSpan element : negLe->elements) {
                            assert(leafCount < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                                && "Named negated conjunction: element count exceeds capacity");
                            const ScratchString conjunct = replaceKeysScratch(sArena,
                                element, substitutions, signatureCount);
                            leaves[leafCount++] = gl::DefinitionExpansion::negateScratch(sArena, StrSpan(conjunct));
                        }
                        if (leafCount == 1) {
                            f.currentStatement = gl::DefinitionExpansion::removeUPrefixScratch(sArena, addedSpan);
                            const ScratchString leafClean =
                                gl::DefinitionExpansion::removeUPrefixScratch(sArena, leaves[0]);
                            collected.insertChild(StrSpan(f.currentStatement), StrSpan(leafClean));
                            emitDisintExpansionOrigin(memoryBlock, f.expr, StrSpan(leafClean),
                                validityName, trackHistoryLocal, sArena);
                            f.kind = CoreFrameKind::PopAfterChild;
                            pushCoreFrame(leaves[0], f.view, f.parentWitness,
                                f.integrationPremise, f.conjecturePremise, f.recursionHead);
                            break;
                        }
                        assert(leafCount >= 2 && "A conjunction has at least two elements");
                        f.currentStatement = gl::DefinitionExpansion::removeUPrefixScratch(sArena, addedSpan);
                        collected.ensureKey(StrSpan(f.currentStatement));
                        if (namedConjunction) {
                            const ScratchString expanded = gl::DefinitionExpansion::expandSignature(
                                StrSpan("or", 2), addedSpan, leaves, leafCount, sArena);
                            emitDisintExpansionOrigin(memoryBlock, f.expr, StrSpan(expanded),
                                validityName, trackHistoryLocal, sArena);
                            const OriginDep dependency{ StrSpan(expanded), validityName };
                            for (int32_t i = 0; i < leafCount; ++i) {
                                StrSpan premises[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                                int32_t premiseCount = 0;
                                for (int32_t j = 0; j < leafCount; ++j) {
                                    if (j != i) premises[premiseCount++] =
                                        gl::DefinitionExpansion::negateScratch(sArena, leaves[j]);
                                }
                                const ScratchString implication =
                                    gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
                                        sArena, premises, premiseCount, leaves[i]);
                                collected.insertImpl(StrSpan(f.currentStatement), StrSpan(implication), validityName);
                                if (parameters.trackHistory && trackHistoryLocal) {
                                    const ScratchString clean =
                                        gl::DefinitionExpansion::removeUPrefixScratch(sArena, StrSpan(implication));
                                    emitDisintOrigin(memoryBlock, StrSpan(clean), validityName,
                                        OriginTag::disintegration, &dependency, 1, trackHistoryLocal, false, true);
                                }
                            }
                        }
                        if (f.integrationPremise) {
                            caseProcessor.consumeOrLeavesCohort(f.expr, addedSpan, leaves, leafCount,
                                StrSpan(f.currentStatement), memoryBlock, collected, validityName,
                                trackHistoryLocal, /*allowOrDisintegration=*/true,
                                orSeedLevels, orSeedLevelCount, allowOrProbe,
                                /*negatedConjunction=*/true, /*forcedAssumptions=*/false, sArena,
                                f.view->materialize(sArena), iteration, newVarMap,
                                f.parentWitness, witnessMeta);
                        }
                        popCoreFrame();
                        break;
                    }
                }

                f.currentStatement = gl::DefinitionExpansion::removeUPrefixScratch(sArena, addedSpan);
                collected.ensureKey(StrSpan(f.currentStatement));
                popCoreFrame();
                break;
            }

            f.entCategory = f.view->category(hit);
            f.entSignature = f.view->signature(hit, sArena);
            f.entElemN = f.view->elemCount(hit);
            assert(f.entElemN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "disintegrateExprCore2: element count exceeds cap");
            for (int32_t j = 0; j < f.entElemN; ++j) f.entElems[j] = f.view->elemAt(hit, j, sArena);
            f.currentStatement = gl::DefinitionExpansion::removeUPrefixScratch(sArena, f.entSignature);
            collected.ensureKey(StrSpan(f.currentStatement));

            if (equalSpans(f.entCategory, StrSpan("implication", 11))) {
                assert(f.entElemN > 0 && "Implication category cannot be empty!");
                const int32_t keyCount = f.entElemN - 1;
                assert(keyCount <= 64 && "implication premise chain exceeds 64");

                // The rule records below are read only from a publication
                // pass's collection; the lean discover pass writes none.
                ScratchString reconstructed;
                if (!leanDiscover) {
                    reconstructed = gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
                        sArena, f.entElems, keyCount, f.entElems[f.entElemN - 1]);
                    collected.insertImpl(StrSpan(f.currentStatement),
                        StrSpan(reconstructed),
                        StrSpan(validityName));
                    emitOrIntroductionRules(memoryBlock, collected, StrSpan(f.currentStatement),
                        f.entElems, keyCount, validityName, f.expr, false, trackHistoryLocal, sArena);
                }

                if (parameters.trackHistory && trackHistoryLocal) {
                    RT_SCOPE_HERE("CORE_EXPANSION_HISTORY");
                    assert(!leanDiscover && "disintegrateExprCore2: lean discover pass never records history");
                    const ScratchString exprClean = gl::DefinitionExpansion::removeUPrefixScratch(sArena, f.expr);
                    const OriginDep expDeps[1] = { { StrSpan(exprClean), validityName } };
                    emitDisintOrigin(memoryBlock, StrSpan(reconstructed), validityName,
                        OriginTag::expansion, expDeps, 1, trackHistoryLocal, true, true);
                }
                {
                    RT_SCOPE_HERE("CORE_CONTRAPOSITION");
                    if (leanDiscover)
                        collectContrapositionKeys(f.entSignature, StrSpan(f.currentStatement), collected);
                    else
                        collectContrapositionProducts(f.entSignature, StrSpan(f.currentStatement),
                            memoryBlock, collected, validityName, trackHistoryLocal, iteration);
                }
                popCoreFrame();
                break;
            }
            if (equalSpans(f.entCategory, StrSpan("and", 3))) {
                for (int32_t i = 0; i < f.entElemN; ++i) {
                    collected.insertChild(StrSpan(f.currentStatement),
                        StrSpan(gl::DefinitionExpansion::removeUPrefixScratch(sArena, f.entElems[i])));
                }
                f.childIdx = 0;
                f.kind = CoreFrameKind::AndChildrenLoop;
                break;
            }
            if (equalSpans(f.entCategory, StrSpan("existence", 9))
                || equalSpans(f.entCategory, StrSpan("counterexample", 14))) {
                StrSpan removedArgs[ExecutionParameters::MAX_KEY_SLOTS];
                const int32_t removedN = gl::DefinitionExpansion::listLastRemovedArgsLE(
                    f.entCategory, f.entElems, f.entElemN, removedArgs, ExecutionParameters::MAX_KEY_SLOTS);
                if (removedN == 0) {
                    f.childIdx = 0;
                    f.kind = CoreFrameKind::ExistenceNoRemovedLoop;
                    break;
                }

                assert(witnessMeta != nullptr && "Existence expansion requires witness metadata");
                if (removedN > 1) {
                    assert(equalSpans(f.entCategory, StrSpan("counterexample", 14))
                        && "disintegrateExprCoreView: multi-witness expansion is counterexample-only");
                    assert(witnessMeta->forceIntegration
                        && "disintegrateExprCoreView: multi-witness counterexample requires forced disintegration");
                    assert(removedN <= ExecutionParameters::MAX_KEY_SLOTS);
                    assert(f.entElemN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);

                    f.removedN = removedN;
                    bool skipped = false;
                    for (int32_t r = 0; r < removedN; ++r) {
                        if (!acquireWitnessSlot(f, TemporaryWitnessKind::Forced, r > 0,
                                r > 0 ? f.witnessIds[r - 1] : 0, 0, r > 0,
                                f.witnessIds[r], f.newVars[r])) {
                            skipped = true;
                            break;
                        }
                    }
                    if (skipped) {
                        popCoreFrame();
                        break;
                    }

                    StrReplacement rnPairs[ExecutionParameters::MAX_KEY_SLOTS];
                    for (int32_t r = 0; r < removedN; ++r) {
                        assert(!startsWithSpan(removedArgs[r], "u_", 2));
                        rnPairs[r] = StrReplacement{ removedArgs[r], f.newVars[r] };
                        f.uPairs[r] = StrReplacement{ removedArgs[r], uPrefixScratch(sArena, f.newVars[r]) };
                    }
                    for (int32_t i = 0; i < f.entElemN; ++i)
                        f.renamedElemSpans[i] = StrSpan(
                            replaceKeysScratch(sArena, f.entElems[i], rnPairs, removedN));

                    if (parameters.trackHistory && trackHistoryLocal) {
                        assert(witnessMeta->publishing);
                        trackExpansionHistory(f.expr, f.entCategory, f.entSignature,
                            f.renamedElemSpans, f.entElemN, true);
                    }
                    if (!witnessMeta->publishing) {
                        for (int32_t r = 0; r < removedN; ++r) {
                            int32_t added = 0;
                            for (int32_t i = 0; i < f.entElemN; ++i) {
                                if (namesArgument(f.renamedElemSpans[i], f.newVars[r])) {
                                    newVarMap.addElement(f.newVars[r], f.renamedElemSpans[i]);
                                    ++added;
                                }
                            }
                            assert(added > 0
                                && "disintegrateExprCoreView: every counterexample witness occurs in an element");
                        }
                    }

                    f.ownedView.emplace(*f.view, f.uPairs, removedN);
                    f.savedParentElement = witnessMeta->currentParentElement;
                    f.childIdx = 0;
                    f.kind = CoreFrameKind::MultiWitnessLoop;
                    break;
                }

                assert(removedN == 1);
                f.boundVar = removedArgs[0];
                f.shotFillN = 0;
                f.ownShotFrame = ShotFrame{};
                if (equalSpans(f.entCategory, StrSpan("existence", 9))) {
                    const StaticLogicalEntity* own =
                        this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(f.entSignature));
                    assert(own != nullptr && own->category == EntityCategory::Existence
                        && "disintegrateExprCore2: an existence instance names a compiled existence");
                    assert(own->shotsPrepared
                        && "disintegrateExprCore2: every existence carries its disintegration package (I-333)");
                    for (ShotFrame* frame = witnessMeta->shotFrame; frame != nullptr; frame = frame->outer) {
                        const int32_t binder = matchShotBinder(*frame, f.entSignature, sArena);
                        if (binder < 0) continue;
                        assert(f.shotFillN < kMaxShotFills
                            && "disintegrateExprCore2: package frames exceed kMaxShotFills");
                        f.shotFills[f.shotFillN++] = ShotFill{ frame, binder };
                    }
                    if (!own->shots.empty()) {
                        bindShotFrame(f.ownShotFrame, *own, f.entSignature, witnessMeta->shotFrame);
                        assert(f.shotFillN < kMaxShotFills
                            && "disintegrateExprCore2: package frames exceed kMaxShotFills");
                        f.shotFills[f.shotFillN++] = ShotFill{ &f.ownShotFrame, 0 };
                    }
                }

                bool hasOperator = false;
                for (int32_t i = 0; i < f.entElemN; ++i) {
                    const StrSpan core = extractExpressionSpan(f.entElems[i]);
                    if (this->definitions.staticImage().isOperator(core)) {
                        hasOperator = true;
                        break;
                    }
                }
                const bool doAlgebraPass =
                    hasOperator && !equalSpans(f.entCategory, StrSpan("counterexample", 14));
                f.passStep = doAlgebraPass ? 0 : 1;
                f.singlePhase = 0;
                f.kind = CoreFrameKind::SingleWitnessLoop;
                break;
            }
            if (equalSpans(f.entCategory, StrSpan("or", 2))) {
                if (witnessMeta != nullptr && !witnessMeta->publishing) {
                    collected.insertOrIntent(StrSpan(f.currentStatement), f.entSignature, f.parentWitness);
                    popCoreFrame();
                    break;
                }
                const StrSpan cleanOr(f.currentStatement);
                const StaticLogicalEntity* orEntity =
                    this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(cleanOr));
                if (checkAndRecordSymmetricOr(memoryBlock, cleanOr, orEntity, validityName, allowOrProbe)) {
                    popCoreFrame();
                    break;
                }
                collected.markOrSource(StrSpan(f.currentStatement));
                if (f.conjecturePremise) collected.markUnconditionalOrdis(StrSpan(f.currentStatement));
                StrSpan orLeaves[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                WorkInstruction& concreteInstruction = f.view->materialize(sArena);
                const int32_t orLeafN = flattenOrLeaves(
                    concreteInstruction, hit, orLeaves,
                    ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
                const int32_t experimentLeaf = allowOrProbe
                    ? caseProcessor.twinExperimentLeaf(memoryBlock, orLeaves, orLeafN, validityName, sArena) : -1;
                caseProcessor.consumeOrLeavesCohort(f.expr, f.entSignature, orLeaves, orLeafN,
                    StrSpan(f.currentStatement), memoryBlock, collected, validityName,
                    trackHistoryLocal,
                    allowOrDisintegration || f.integrationPremise || f.conjecturePremise
                        || f.recursionHead || experimentLeaf >= 0,
                    orSeedLevels, orSeedLevelCount, allowOrProbe,
                    /*negatedConjunction=*/false,
                    /*forcedAssumptions=*/f.conjecturePremise || f.recursionHead, sArena,
                    concreteInstruction, iteration, newVarMap, f.parentWitness, witnessMeta, experimentLeaf);
                popCoreFrame();
                break;
            }
            // atomic or unhandled leaf
            popCoreFrame();
            break;
        }
        }
    }
}

// Turn optimizations OFF for just this section
//#pragma optimize("", off)

/// @brief Return whether @p expr is structurally inert for disintegration (Fast Path A).
///
/// @details Single-pass read-only classification matching the exact inert outcomes of
/// `prepareIntegrationCore` + `disintegrateExprCoreView`: positive/negative flat compiled
/// atomics of exact arity without `u_`-prefixed arguments, negated compiled existences whose
/// body cannot yield existence implications (`elements.size() != 2` or a numbered element core
/// under I-209), and negated numbered conjunctions not acting as integration premises. Any nested
/// brackets, uncompiled cores, whitespace, or `u_` arguments fall back cleanly.
/// @param expr Input expression span to inspect.
/// @param integrationPremise Whether the deposit is the premise of an integrated implication.
/// @return `true` iff `disintegrateExpr2` emits only `(expr, validityName)` with no side effects.
/// @invariant Zero heap or arena allocation; asserts I-209 for two-element existences with empty implications.
/// @see disintegrateExpr2.
bool DisintegrationProcessor::isInertForDisintegration(StrSpan expr, bool integrationPremise) const {
    bool negative = false;
    StrSpan core;
    int32_t argCount = 0;
    if (!parseFlatGroundAtom(expr, /*allowNegative=*/true, negative, core, argCount)) return false;
    const StaticLogicalEntity* le = this->definitions.staticImage().compiledEntity(core);
    if (le == nullptr) return false;
    if (le->category == EntityCategory::Atomic) return argCount == le->arity;
    if (!negative) return false;
    if (le->category == EntityCategory::Existence) {
        if (le->elements.size() != 2) return true;
        if (!le->implications.empty()) return false;
        assert(existenceRuleCompiler.existenceImplicationCount(*le) == 0
            && "isInertForDisintegration: I-209 two-element named existence missing compiled implications");
        return true;
    }
    if (le->category == EntityCategory::And) return !integrationPremise && isNumberedCompilationName(core, le->categoryText);
    return false;
}

bool DisintegrationProcessor::tryFastPathNonOpeningOr(StrSpan expr, Memory& memoryBlock,
    bool forceDeep, StrSpan validityName, DisintProducts& out,
    bool allowOrDisintegration, bool allowOrProbe,
    int32_t replayKinds, int32_t replayIntegrationDepth,
    bool integrationPremise, bool conjecturePremise) {
    if ((replayIntegrationDepth >= 0 && (replayKinds & 2) != 0)
        || forceDeep || parameters.trackHistory
        || allowOrDisintegration || integrationPremise || conjecturePremise
        || memoryBlock.twinExperiment != TwinExperiment::none) {
        return false;
    }
    if ((!parameters.compressor_mode && !markersLost(parameters))
        || !memoryBlock.overallHashMemory.admissionMapOrdis2.empty()) {
        return false;
    }
    bool negative = false;
    StrSpan core;
    int32_t argCount = 0;
    if (!parseFlatGroundAtom(expr, /*allowNegative=*/false, negative, core, argCount)) return false;
    (void)negative;
    const StaticLogicalEntity* le = this->definitions.staticImage().compiledEntity(core);
    if (le == nullptr || le->category != EntityCategory::Or || argCount != le->arity) return false;

    const bool suppressedSymmetric =
        checkAndRecordSymmetricOr(memoryBlock, expr, le, validityName, allowOrProbe);
    out.statements.append(expr, validityName);
    if (!suppressedSymmetric) out.orSources.append(expr, validityName);
    return true;
}

/// @brief Attempt Fast Path D for flat positive compiled `"implication"` compacts.
///
/// @details Bypasses `WorkInstruction`, `IntegrationInstructionBuilder::prepareIntegrationCore`,
/// `NewVarStore`, and `CoreFrame` for flat positive `(core[a1,...,ak])` expressions
/// whose compiled entity has `category == "implication"` and `elements.size() >= 2`
/// (with `argCount == le->arity` and no `u_`-prefixed argument tokens). Reconstructs
/// the full implication once via `ImplicationBuilder::reconstructImplicationFullBindScratch`
/// and reuses that exact span for `OriginTag::expansion` history, skipping `CollectedArena`
/// entirely when the entity has neither contrapositives nor supporting implications.
///
/// @param expr                   Input expression span.
/// @param memoryBlock            Owning logic block.
/// @param iteration              Current iteration or `-1`.
/// @param forceDeep              Whether forced-deep disintegration is active.
/// @param validityName           Target validity scope name.
/// @param out                    Caller-owned disintegration product channels.
/// @param trackHistoryLocal      Whether publication history is enabled.
/// @param replayKinds            Bitmask of replay disintegration modes.
/// @param replayIntegrationDepth Integration replay depth (`< 0` if inactive).
/// @return True when handled directly; false to fall through to the full instruction path.
/// @invariant Preserves exact `DisintProducts`, `exprOriginMap`, `mailOut`, and `StoreArrivalCapture`
///            output of `disintegrateExpr2NoDrain`; heap-free.
/// @see disintegrateExpr2NoDrain, tryFastPathNonOpeningOr.
bool DisintegrationProcessor::tryFastPathPositiveImplication(StrSpan expr, Memory& memoryBlock,
    int iteration, bool forceDeep, StrSpan validityName, DisintProducts& out,
    bool trackHistoryLocal, int32_t replayKinds, int32_t replayIntegrationDepth) {
    if (expr.len < 4 || expr.ptr[0] != '(' || expr.ptr[expr.len - 2] != ']'
        || expr.ptr[expr.len - 1] != ')') {
        return false;
    }
    const int32_t lb = findSpanFrom(expr, StrSpan("[", 1), 1);
    if (lb <= 1 || findSpanFrom(expr, StrSpan("]", 1), lb + 1) != expr.len - 2) {
        return false;
    }
    const StrSpan core(expr.ptr + 1, lb - 1);
    for (int32_t i = 0; i < core.len; ++i) {
        const char ch = core.ptr[i];
        if (ch == '(' || ch == ')' || ch == '[') return false;
    }
    const StaticLogicalEntity* le = this->definitions.staticImage().compiledEntity(core);
    if (le == nullptr || le->category != EntityCategory::Implication
        || le->elements.size() < 2
        || le->elements.size() > ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
        || le->elements.size() - 1 > 64) {
        return false;
    }
    const StrSpan argsBody(expr.ptr + lb + 1, expr.len - lb - 3);
    for (int32_t i = 0; i < argsBody.len; ++i) {
        const char ch = argsBody.ptr[i];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'
            || ch == '(' || ch == ')' || ch == '[') {
            return false;
        }
    }
    StrSpan rawArgs[ExecutionParameters::MAX_ARITY];
    const int32_t argCount = argsBody.empty()
        ? 0 : getArgsSpans(expr, rawArgs, ExecutionParameters::MAX_ARITY);
    if (argCount != le->arity) return false;
    for (int32_t i = 0; i < argCount; ++i) {
        if (rawArgs[i].empty() || startsWithSpan(rawArgs[i], "u_", 2)) return false;
    }

    StrSpan sigArgs[ExecutionParameters::MAX_ARITY];
    if (getArgsSpans(le->signature, sigArgs, ExecutionParameters::MAX_ARITY) != argCount
        || le->signature.len < core.len + 4
        || le->signature.ptr[0] != '('
        || std::memcmp(le->signature.ptr + 1, core.ptr, static_cast<std::size_t>(core.len)) != 0
        || le->signature.ptr[1 + core.len] != '[') {
        return false;
    }
    for (int32_t i = 0; i < argCount; ++i) {
        for (int32_t j = 0; j < i; ++j) {
            if (equalSpans(sigArgs[j], sigArgs[i])) return false;
        }
    }

    if (replayIntegrationDepth >= 0 && (replayKinds & 2) != 0) {
        assert((forceDeep ? 0 : replayIntegrationDepth) <= parameters.maxIntegrationDepth);
    }

    ScratchArena& strings = workerStringScratch();
    ScratchScope stringScope(strings);
    StrReplacement pairs[ExecutionParameters::MAX_ARITY];
    for (int32_t i = 0; i < argCount; ++i) {
        pairs[i] = { sigArgs[i], uPrefixScratch(strings, rawArgs[i]) };
    }
    const int32_t elemN = le->elements.size();
    StrSpan impElems[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    for (int32_t i = 0; i < elemN; ++i) {
        impElems[i] = argCount > 0
            ? StrSpan(replaceKeysScratch(strings, le->elements[i], pairs, argCount))
            : le->elements[i];
    }
    const int32_t keyCount = elemN - 1;
    const ScratchString reconstructed = gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
        strings, impElems, keyCount, impElems[elemN - 1]);

    const auto emitImplicationAndIntros = [&](auto&& appendImpl) {
        appendImpl(StrSpan(reconstructed));
        for (int32_t ki = 0; ki < keyCount; ++ki) {
            forEachOrIntroductionRule(this->definitions, impElems[ki], strings,
                [&](StrSpan, const StrSpan*, int32_t, StrSpan introStr) {
                    appendImpl(introStr);
                    if (parameters.trackHistory && trackHistoryLocal) {
                        const OriginDep introDeps[1] = { { expr, validityName } };
                        const ScratchString introClean =
                            gl::DefinitionExpansion::removeUPrefixScratch(strings, introStr);
                        emitDisintOrigin(memoryBlock, StrSpan(introClean), validityName,
                            OriginTag::expansion, introDeps, 1, trackHistoryLocal, true, false);
                    }
                });
        }
        if (parameters.trackHistory && trackHistoryLocal) {
            RT_SCOPE_HERE("CORE_EXPANSION_HISTORY");
            const OriginDep expDeps[1] = { { expr, validityName } };
            emitDisintOrigin(memoryBlock, StrSpan(reconstructed), validityName,
                OriginTag::expansion, expDeps, 1, trackHistoryLocal, true, true);
        }
    };

    if (le->contrapositives.empty() && le->supportingImplications.empty()) {
        out.statements.append(expr, validityName);
        emitImplicationAndIntros([&](StrSpan impl) { out.implications.append(impl, validityName, expr); });
        return true;
    }

    ScratchArena& arena = workerGenScratch();
    CollectedArena published(&arena);
    published.ensureKey(expr);
    emitImplicationAndIntros([&](StrSpan impl) { published.insertImpl(expr, impl, validityName); });
    {
        RT_SCOPE_HERE("CORE_CONTRAPOSITION");
        const ScratchString boundSig = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strings, expr);
        collectContrapositionProducts(StrSpan(boundSig), expr,
            memoryBlock, published, validityName, trackHistoryLocal, iteration);
    }
    emitDisintPublishedToOut(published, validityName, out);
    return true;
}

/// @brief Expand a source temporarily and publish only admitted constructions.
/// @details Admission preserves its ordinary routes and commits successful updates
/// after permanent substitution. Ordinary integration requires an eligible depth
/// and a source without algebra-witness inputs. The one exception (I-268,
/// D-492): a source with exactly one distinct
/// algebra-witness input whose slot has a constituent with a visible
/// double-marker predicate is admitted through route 5 only. Unresolved eligible
/// sources park for ordinary mail replay, except in a batch that admits no
/// witness (`compressor_mode` or `ban_disintegration`), which stores no park and
/// only offers the park keys at the rendezvous
/// (D-661); no temporary name or speculative
/// witness history enters persistent state.
/// @param expr Concrete source expression.
/// @param memoryBlock Owning logic block.
/// @param iteration Firing generation; -1 retains the ordinary zero-generation normalization.
/// @param forceDeep Select integration constructions on integration-only enclosing paths.
/// @param validityName Target scope.
/// @param out Accepted statements, rules, OR sources and relay carriers.
/// @param trackHistoryLocal Whether this call materializes history.
/// @param allowOrDisintegration Original unconditional OR-opening signal.
/// @param orSeedLevels Caller-owned source level run.
/// @param orSeedLevelCount Number of source levels.
/// @param allowOrProbe Whether ordinary OR demand processing is enabled.
/// @param replayKinds Explicit queued construction bits and inherited-carrier bit.
/// @param replayIntegrationDepth Original assigned depth for replay, or -1 for a new expansion.
/// @param inheritedSource Preserve a relay carrier's no-cascade status in source parks.
/// @param recursionHead The source was fired by the installed induction implication
/// (I-229); requires @p forceDeep. ORs unfolded from a fired induction
/// hypothesis also force their released cases via `LbMemory::forcedOrCohorts` (D-527).
/// @param integrationPremise The source is the deposited premise of an
/// implication being integrated (D-460).
/// @param conjecturePremise The source is a conjecture's non-anchor premise
/// seeded into its block; the publication walk opens the ORs reached through
/// existence unfolding where the block has proof work (D-495) and reports
/// those published at the deposit scope in `out.unconditionalOrdis`
/// (D-528).
/// @return Whether every relevant existence source is covered.
/// @invariant An inner witness's admission carries an enclosing witness along only
/// when that witness fills a level of the matched integration instruction at or
/// above the key, or the bound variable of an existence beside it; otherwise the
/// inner witness waits for its enclosing witnesses (D-482).
/// @see TemporaryWitnessStore, queueParkedExistence, I-252.
bool DisintegrationProcessor::disintegrateExpr2(StrSpan expr, Memory& memoryBlock,
    int iteration, bool forceDeep, StrSpan validityName, DisintProducts& out,
    bool trackHistoryLocal, bool allowOrDisintegration,
    const int* orSeedLevels, int32_t orSeedLevelCount, bool allowOrProbe,
    int32_t replayKinds, bool inheritedSource, int32_t replayIntegrationDepth,
    bool recursionHead, bool integrationPremise, bool conjecturePremise) {
    LogicalBlockWorkQueue workQueue;
    ActiveWorkQueueGuard workGuard(workQueue);
    const bool covered = disintegrateExpr2NoDrain(expr, memoryBlock, iteration, forceDeep,
        validityName, out, trackHistoryLocal, allowOrDisintegration, orSeedLevels,
        orSeedLevelCount, allowOrProbe, replayKinds, inheritedSource, replayIntegrationDepth,
        recursionHead, integrationPremise, conjecturePremise);
    statementMemory.drainWorkQueue(workQueue);
    return covered;
}

/// @brief Append published statements, OR metadata, and rule implications from @p publishedArena into @p out.
/// @details Walks @p publishedArena keys and rules without exclusion filtering, asserting that no temporary witness tokens leak past publication.
/// @param publishedArena Scratch publication store populated by `disintegrateExprCore2`.
/// @param targetValidity Target validity scope name attached to emitted rows.
/// @param out            Output disintegration product channels.
/// @return Nothing.
/// @invariant Asserts no temporary witness marker survives in emitted statements or implications; 0% heap.
/// @see disintegrateExpr2NoDrain.
void DisintegrationProcessor::emitDisintPublishedToOut(CollectedArena& publishedArena,
        StrSpan targetValidity, DisintProducts& out) {
    emitDisintPublishedFiltered(publishedArena, targetValidity, out, true, nullptr, nullptr,
        [](StrSpan) {}, [](StrSpan) {}, [](StrSpan) {});
}

/// @brief Record `out.successorDemands` for forced number witnesses indexing forced structure witnesses.
/// @details Scans materialized forced witnesses in @p witnesses (asserting they publish at the expansion's scope when @p ownScopeSlots is provided) and appends each indexing number witness to @p out.successorDemands when `memoryBlock.inductionDoubleKey != 0`.
/// @param memoryBlock   Owning logic block.
/// @param validityName  Target validity scope name.
/// @param witnesses     Discovery/materialization store for this expansion.
/// @param definitions   Temporary variable element definitions from discovery.
/// @param varIdOfSlot   1-based mapping from witness slot id to @p definitions variable id.
/// @param count         Number of discovered witness slots (`witnesses.count()`).
/// @param ownScopeSlots Optional byte array flagging slots publishing in trial/induction subscopes (nullable).
/// @param arena         Worker general-tier scratch arena.
/// @param strings       Worker string-tier scratch arena.
/// @param out           Output disintegration channels receiving `successorDemands`.
/// @return Nothing.
/// @invariant 0% heap; allocates only transient frames on @p strings.
/// @see disintegrateExpr2NoDrain.
void DisintegrationProcessor::recordForcedSuccessorDemands(Memory& memoryBlock, StrSpan validityName,
        const WitnessMetaStore& witnesses, const NewVarStore& definitions,
        const int32_t* varIdOfSlot, int32_t count, const uint8_t* ownScopeSlots,
        ScratchArena& arena, ScratchArena& strings, DisintProducts& out) const {
    if (memoryBlock.inductionDoubleKey == 0) return;
    ScratchScope arenaFrame(arena);
    const auto substitute = [&](StrSpan raw) -> ScratchString {
        return substitutePermanentWitnesses(strings, witnesses, raw);
    };
    constexpr uint8_t kForcedNumber = 1;
    constexpr uint8_t kForcedStructure = 2;
    uint8_t* forcedKind = allocScratchArray<uint8_t>(arena, count + 1, true);
    uint8_t* indexing = allocScratchArray<uint8_t>(arena, count + 1, true);
    for (int32_t id = 1; id <= count; ++id) {
        const TemporaryWitnessSlot value = witnesses.slot(id);
        if (value.kind != TemporaryWitnessKind::Forced || value.permanentId == 0) continue;
        for (int32_t s = id; s != 0; s = witnesses.slot(s).parent)
            assert((ownScopeSlots == nullptr || ownScopeSlots[s] == 0)
                && "disintegrateExpr2: a forced witness publishes at the expansion's scope");
        const StrSpan witness = witnesses.permanent(id);
        const int32_t varId = varIdOfSlot[id];
        StrSpan label;
        for (int32_t k = 0; k < definitions.elemCount(varId) && label.len == 0; ++k) {
            ScratchScope partScope(strings);
            const ScratchString part = substitute(definitions.elemAt(varId, k));
            label = admissionMemory.witnessDefinitionSet(StrSpan(part), witness);
        }
        if (equalSpans(label, StrSpan("(1)", 3))) forcedKind[id] = kForcedNumber;
        else if (label.len > 1 && label.ptr[0] == 'P' && label.ptr[1] == '(')
            forcedKind[id] = kForcedStructure;
    }
    for (int32_t id = 1; id <= count; ++id) {
        if (forcedKind[id] != kForcedStructure) continue;
        const int32_t varId = varIdOfSlot[id];
        for (int32_t k = 0; k < definitions.elemCount(varId); ++k) {
            ScratchScope partScope(strings);
            const ScratchString clean =
                gl::DefinitionExpansion::removeUPrefixScratch(strings, definitions.elemAt(varId, k));
            collectExprTokens(StrSpan(clean), [&](const StrSpan& tok) {
                const int32_t u = witnesses.lookup(tok);
                if (u != 0 && u != id && forcedKind[u] == kForcedNumber) indexing[u] = 1;
            });
        }
    }
    for (int32_t id = 1; id <= count; ++id)
        if (forcedKind[id] == kForcedNumber && indexing[id] != 0)
            out.successorDemands.append(witnesses.permanent(id), validityName);
}

/// @brief Populate `hiddenArgumentWitnesses` and `builtOnListedWitnesses` on recursion blocks.
/// @details When `memoryBlock.isPartOfRecursion` holds, records materialized witnesses from sources naming non-number arguments in `hiddenArgumentWitnesses` and propagates `builtOnListedWitnesses` from each published witness whose source names any hidden-argument witness. A witness that is a named value (D-1151) has a permanent name for its history only and is passed over.
/// @param memoryBlock     Owning logic block.
/// @param witnesses       Discovery/materialization store for this expansion.
/// @param count           Number of discovered witness slots (`witnesses.count()`).
/// @param namedValueSlots One byte per slot (index 1..count), nonzero for a witness that is a named value; null for none.
/// @return Nothing.
/// @invariant Allocates no heap memory.
/// @see disintegrateExpr2NoDrain.
void DisintegrationProcessor::recordRecursionHiddenWitnesses(Memory& memoryBlock,
        const WitnessMetaStore& witnesses, int32_t count, const uint8_t* namedValueSlots) const {
    if (!memoryBlock.isPartOfRecursion) return;
    const auto named = [&](int32_t id) { return namedValueSlots != nullptr && namedValueSlots[id] != 0; };
    for (int32_t id = 1; id <= count; ++id)
        if (witnesses.slot(id).permanentId != 0 && !named(id)
            && !hasOnlyNumberArguments(witnesses.source(id)))
            memoryBlock.hiddenArgumentWitnesses.mint(witnesses.permanent(id));
    for (int32_t id = 1; id <= count; ++id) {
        if (witnesses.slot(id).permanentId == 0 || named(id)) continue;
        StrSpan sourceArgs[ExecutionParameters::MAX_ARITY];
        const int32_t sourceArgCount = getArgsSpans(witnesses.source(id), sourceArgs,
            ExecutionParameters::MAX_ARITY);
        for (int32_t a = 0; a < sourceArgCount; ++a) {
            StrSpan name = stripUPrefixSpan(sourceArgs[a]);
            const int32_t enclosing = witnesses.lookup(name);
            if (enclosing != 0) {
                assert(witnesses.slot(enclosing).permanentId != 0
                    && "disintegrateExpr2: a published witness's source names an unpublished witness");
                name = witnesses.permanent(enclosing);
            }
            if (memoryBlock.hiddenArgumentWitnesses.lookup(name) != 0) {
                memoryBlock.builtOnListedWitnesses.mint(witnesses.permanent(id));
                break;
            }
        }
    }
}

/// @brief Record the shallowest introducing validity scope of a published witness variable.
///
/// @details Encodes @p witnessName in `memoryBlock.nameMap` and updates
/// `memoryBlock.witnessOriginScope` monotonically upward: when no entry exists
/// yet, records `(wid -> scopeId)` only if @p scopeId is not `NameMap::MAIN_ID`;
/// when an entry already exists at a strict descendant of @p scopeId (such as
/// promotion of a passed integration trial via `materializeAs` to `main` or a
/// shallower branch), widens the recorded scope to @p scopeId. Deeper
/// re-publications leave the shallower scope intact.
/// @param memoryBlock Owning resident logic block.
/// @param witnessName Permanent name of the published witness (non-empty, asserted).
/// @param scopeId     Validity scope `NameId` where the witness is published (non-zero, asserted).
/// @return Nothing.
/// @invariant Mints at most @p witnessName in `memoryBlock.nameMap`; allocates no heap memory.
/// @see CaseProcessor::expressionWitnessesVisibleAt, CaseProcessor::ordisMerge.
void DisintegrationProcessor::recordWitnessOriginScope(Memory& memoryBlock, StrSpan witnessName,
        NameId scopeId) const {
    assert(scopeId != 0 && "recordWitnessOriginScope: validity scope must be interned");
    assert(witnessName.len > 0 && "recordWitnessOriginScope: witness name is non-empty");
    const NameId wid = memoryBlock.nameMap.encode(witnessName);
    const int64_t key = static_cast<int64_t>(wid);
    const int64_t* prev = memoryBlock.witnessOriginScope.find(key);
    if (prev == nullptr) {
        if (scopeId != NameMap::MAIN_ID) {
            memoryBlock.witnessOriginScope.insert(key, static_cast<int64_t>(scopeId));
        }
        return;
    }
    const NameId prevScope = static_cast<NameId>(*prev);
    if (scopeId == prevScope) return;
    // Update to a strictly shallower ancestor, OR replace an integration trial
    // scope when the passed trial promotes into a sibling induction pass scope.
    const bool prevWasTrial = ScopeSyntax::isIntegrationTrialScope(memoryBlock.nameMap, prevScope);
    if (memoryBlock.nameMap.isStrictAncestor(scopeId, prevScope) || prevWasTrial) {
        memoryBlock.witnessOriginScope.upsert(key, static_cast<int64_t>(scopeId));
    }
}

/// @brief Lazily run `prepareIntegrationCore` when a usable discovery template hit deferred preparation.
/// @details Asserts a usable template hit exists and that the `pi_lev_` delta matches the template.
/// @param expr        Source expression span.
/// @param memoryBlock Owning logic block.
/// @param forceDeep   True for forced-deep disintegration; false for ordinary disintegration.
/// @param instruction Destination `WorkInstruction` receiving prepared entities.
/// @param prefixed    Destination scratch string receiving `u_`-prefixed expression text.
/// @param strings     Worker string scratch arena owning @p prefixed.
/// @param state       In-out discovery state tracking preparation and template hit metadata.
/// @return Nothing.
/// @invariant Zero heap allocation; never calls `AdmissionMemory`.
void DisintegrationProcessor::ensureDisintInstructionPrepared(StrSpan expr, Memory& memoryBlock,
    bool forceDeep, WorkInstruction& instruction, ScratchString& prefixed,
    ScratchArena& strings, DisintDiscoveryState& state) {
    if (state.instructionPrepared) return;
    assert(state.hitMemo != nullptr
        && "ensureDisintInstructionPrepared: lazy prepare requires usable template hit");
    prefixed = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strings, expr);
    int preparePi = state.piBeforePrepare;
    {
        RT_SCOPE_HERE("DISINT_PREPARE_CORE");
        integrationBuilder.prepareIntegrationCore(StrSpan(prefixed), instruction,
            memoryBlock.level, preparePi, expr, true, nullptr, forceDeep);
    }
    assert(preparePi == state.piBeforePrepare + state.hitMemo->templates[state.hitTemplateIndex].prepareDelta
        && "ensureDisintInstructionPrepared: deferred prepareIntegrationCore pi_lev_ delta matches template");
    state.instructionPrepared = true;
}

/// @brief Run shared preparation, witness-free publication, and discovery for `ForceDeep` and `NoDrain`.
/// @details Executes `prepareIntegrationCore` (on template miss), handles witness-free expressions
///          via `disintegrateExprCore2`, runs `DISINT_DISCOVER` (template instantiation,
///          `discoverThroughTemplates`, or direct core walk), and handles zero-witness fallback via
///          `publishWitnessFreeDisint`. Returns `true` when @p out is already finalized.
/// @param expr                   Source expression text.
/// @param memoryBlock            Owning logic block.
/// @param iteration              Current iteration or `-1`.
/// @param savedStartInt          `memoryBlock.startInt` captured on caller entry.
/// @param forceDeep              True for forced-deep disintegration; false for ordinary disintegration.
/// @param validityName           Validity scope name.
/// @param out                    Output disintegration channels.
/// @param trackHistoryLocal      Whether to emit history lines locally.
/// @param allowOrDisintegration  Whether OR branches may open.
/// @param orSeedLevels           Level array for OR branching.
/// @param orSeedLevelCount       Length of @p orSeedLevels.
/// @param allowOrProbe           Whether OR equivalence probing is active.
/// @param replayIntegrationDepth Replay integration depth or `-1`.
/// @param replayKinds            Replay mode mask.
/// @param recursionHead          Recursion head flag.
/// @param integrationPremise     Integration premise flag.
/// @param conjecturePremise      Conjecture premise flag.
/// @param arena                  Worker general scratch arena.
/// @param strings                Worker string scratch arena.
/// @param instruction            Caller-owned `WorkInstruction`.
/// @param prefixed               Caller-owned `ScratchString` holding `u_`-prefixed text.
/// @param discovered             Caller-owned discovery output arena.
/// @param definitions            Caller-owned temporary witness definitions.
/// @param witnesses              Caller-owned witness metadata store matching @p forceDeep / depth.
/// @param state                  In-out discovery state carrying template-hit metadata.
/// @return True iff publication completed early (witness-free or zero-witness); false when `>= 1` witness was discovered.
/// @invariant Zero heap allocation; never calls `AdmissionMemory::isAdmitted*`.
bool DisintegrationProcessor::runDisintDiscoveryPhase(StrSpan expr, Memory& memoryBlock,
    int iteration, int savedStartInt, bool forceDeep, StrSpan validityName, DisintProducts& out,
    bool trackHistoryLocal, bool allowOrDisintegration,
    const int* orSeedLevels, int32_t orSeedLevelCount, bool allowOrProbe,
    int32_t replayIntegrationDepth, int32_t replayKinds,
    bool recursionHead, bool integrationPremise, bool conjecturePremise,
    ScratchArena& arena, ScratchArena& strings,
    WorkInstruction& instruction, ScratchString& prefixed,
    CollectedArena& discovered, NewVarStore& definitions, WitnessMetaStore& witnesses,
    DisintDiscoveryState& state) {
    if (state.hitMemo == nullptr) {
        prefixed = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strings, expr);
        {
            RT_SCOPE_HERE("DISINT_PREPARE_CORE");
            integrationBuilder.prepareIntegrationCore(StrSpan(prefixed), instruction, memoryBlock, expr,
                true, nullptr, forceDeep);
        }
        state.instructionPrepared = true;

        bool hasExistenceEntity = false;
        for (int32_t e = 0; e < instruction.entityCount(); ++e) {
            const StrSpan cat = instruction.category(e);
            if (equalSpans(cat, StrSpan("existence", 9)) || equalSpans(cat, StrSpan("counterexample", 14))) {
                hasExistenceEntity = true;
                break;
            }
        }
        if (!hasExistenceEntity) {
            if (replayIntegrationDepth >= 0 && (replayKinds & 2) != 0) {
                assert((forceDeep ? 0 : replayIntegrationDepth) <= parameters.maxIntegrationDepth);
            }
            NewVarStore defs(&arena);
            CollectedArena published(&arena);
            {
                RT_SCOPE_HERE("DISINT_PUBLISH");
                disintegrateExprCore2(StrSpan(prefixed), instruction, memoryBlock, iteration,
                    published, defs, validityName, trackHistoryLocal,
                    allowOrDisintegration, orSeedLevels, orSeedLevelCount, allowOrProbe,
                    StrSpan(), nullptr, integrationPremise, conjecturePremise, recursionHead);
            }
            assert(memoryBlock.startInt == savedStartInt);
            assert(defs.varCount() == 0);
            emitDisintPublishedToOut(published, validityName, out);
            return true;
        }
        if (!forceDeep && state.integrationDepth < 0) {
            const auto compoundInternal = [&](StrSpan name) {
                const int32_t valueId = memoryBlock.valueInterner.lookup(name);
                return valueId != 0 && memoryBlock.lbMemory.compoundInternalWitnesses.lookup(valueId) != 0;
            };
            state.integrationDepth = replayIntegrationDepth >= 0
                ? replayIntegrationDepth : assignedIntegrationDepth(expr, compoundInternal);
        }
    }

    if (replayIntegrationDepth >= 0 && (replayKinds & 2) != 0) {
        assert((forceDeep ? 0 : state.integrationDepth) <= parameters.maxIntegrationDepth);
    }
    assert((forceDeep || state.integrationDepth >= 0)
        && "runDisintDiscoveryPhase: integrationDepth must be resolved before discovery");
    witnesses.integrationDepth = forceDeep ? 0 : state.integrationDepth;
    witnesses.forceIntegration = forceDeep;
    {
        RT_SCOPE_HERE("DISINT_DISCOVER");
        if (state.hitMemo != nullptr) {
            const DiscoveryTemplate& hitEntry = state.hitMemo->templates[state.hitTemplateIndex];
            instantiateDiscoveryTemplate(*state.hitMemo, state.hitTemplateIndex, state.hitArguments,
                memoryBlock.level, state.piBeforePrepare, iteration == -1 ? 0 : iteration,
                discovered, definitions, witnesses);
            memoryBlock.startIntPi = state.piBeforePrepare + hitEntry.prepareDelta + hitEntry.discoverDelta;
        } else if (memoryBlock.discoveryTemplates != nullptr) {
            discoverThroughTemplates(expr, StrSpan(prefixed), instruction, memoryBlock, iteration,
                validityName, forceDeep ? 0 : state.integrationDepth, forceDeep, state.piBeforePrepare,
                discovered, definitions, witnesses);
        } else {
            disintegrateExprCore2(StrSpan(prefixed), instruction, memoryBlock, iteration,
                discovered, definitions, validityName, false, false, nullptr, 0, false,
                StrSpan(), &witnesses);
        }
    }
    assert(memoryBlock.startInt == savedStartInt);
    assert(witnesses.count() == definitions.varCount());
    if (witnesses.count() == 0) {
        ensureDisintInstructionPrepared(expr, memoryBlock, forceDeep, instruction, prefixed, strings, state);
        witnesses.publishing = true;
        witnesses.nextSlot = 1;
        publishWitnessFreeDisint(StrSpan(prefixed), instruction, memoryBlock, iteration,
            savedStartInt, validityName, out, trackHistoryLocal, allowOrDisintegration,
            orSeedLevels, orSeedLevelCount, allowOrProbe, definitions, &witnesses,
            integrationPremise, conjecturePremise, recursionHead, arena);
        return true;
    }
    return false;
}

/// @brief Tier-2 inner twin of @ref disintegrateExpr2 sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Performs structural disintegration and handles both `forceDeep == true` (forced witnesses only, never touching `AdmissionMemory` or `RejectedSourceReplay`) and ordinary admission routes (`AdmissionMemory::isAdmittedIncludingAncestorsNoDrain` and `AdmissionMemory::isAdmittedIntegrationNoDrain`) without creating a top-level work queue.
/// @param expr                   Source expression text.
/// @param memoryBlock            Owning logic block.
/// @param iteration              Current iteration or `-1`.
/// @param forceDeep              Force full recursive unfolding without early admission skip.
/// @param validityName           Validity scope name.
/// @param out                    Output disintegration channels.
/// @param trackHistoryLocal      Whether to emit history lines locally.
/// @param allowOrDisintegration  Whether OR branches may open.
/// @param orSeedLevels           Level array for OR branching.
/// @param orSeedLevelCount       Length of @p orSeedLevels.
/// @param allowOrProbe           Whether OR equivalence probing is active.
/// @param replayKinds            Replay mode mask.
/// @param inheritedSource        Whether source is inherited/relay.
/// @param replayIntegrationDepth Integration replay depth or `-1`.
/// @param recursionHead          Recursion head flag.
/// @param integrationPremise     Integration premise flag.
/// @param conjecturePremise      Conjecture premise flag.
/// @return True iff all relevant existence sources are covered.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see disintegrateExpr2, StatementMemory::drainWorkQueue.
bool DisintegrationProcessor::disintegrateExpr2NoDrain(StrSpan expr, Memory& memoryBlock,
    int iteration, bool forceDeep, StrSpan validityName, DisintProducts& out,
    bool trackHistoryLocal, bool allowOrDisintegration,
    const int* orSeedLevels, int32_t orSeedLevelCount, bool allowOrProbe,
    int32_t replayKinds, bool inheritedSource, int32_t replayIntegrationDepth,
    bool recursionHead, bool integrationPremise, bool conjecturePremise) {
    assert((!recursionHead || forceDeep)
        && "disintegrateExpr2: an induction head is always force-disintegrated (D-356)");
    assert(replayIntegrationDepth >= -1);
    if (tryFastPathDisint(expr, memoryBlock, forceDeep, validityName, out,
            allowOrDisintegration, allowOrProbe, replayKinds, replayIntegrationDepth,
            integrationPremise, conjecturePremise)) {
        return true;
    }
    // Fast Path D: flat positive compiled implications bypass WorkInstruction / prepareIntegrationCore.
    if (tryFastPathPositiveImplication(expr, memoryBlock, iteration, forceDeep, validityName, out,
            trackHistoryLocal, replayKinds, replayIntegrationDepth)) {
        return true;
    }
    const int savedStartInt = memoryBlock.startInt;
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    WorkInstruction instruction(&arena);
    ScratchString prefixed;
    DisintDiscoveryState state{};
    state.piBeforePrepare = memoryBlock.startIntPi;
    state.integrationDepth = forceDeep ? 0 : -1;
    // The inner witnesses of a compound operator's integration count one
    // level lower: one compound operator, one depth
    // (D-886).
    const auto compoundInternal = [&](StrSpan name) {
        const int32_t valueId = memoryBlock.valueInterner.lookup(name);
        return valueId != 0 && memoryBlock.lbMemory.compoundInternalWitnesses.lookup(valueId) != 0;
    };
    if (forceDeep) {
        state.hitMemo = lookupUsableDiscoveryTemplate(
            expr, /*integrationDepth=*/0, /*forceDeep=*/true, memoryBlock,
            state.hitTemplateIndex, state.hitArguments, state.hitArgCount);
    } else if (memoryBlock.discoveryTemplates != nullptr && memoryBlock.discoveryTemplateBatch != nullptr
        && expr.len >= 4 && expr.ptr[0] == '(') {
        state.integrationDepth = replayIntegrationDepth >= 0
            ? replayIntegrationDepth : assignedIntegrationDepth(expr, compoundInternal);
        state.hitMemo = lookupUsableDiscoveryTemplate(expr, state.integrationDepth, /*forceDeep=*/false,
            memoryBlock, state.hitTemplateIndex, state.hitArguments, state.hitArgCount);
    }

    const auto ensureInstructionPrepared = [&]() {
        ensureDisintInstructionPrepared(expr, memoryBlock, forceDeep,
            instruction, prefixed, strings, state);
    };
    const int32_t piBeforePrepare = state.piBeforePrepare;
    const DiscoveryTemplateMemo* const hitMemo = state.hitMemo;
    const int32_t hitTemplateIndex = state.hitTemplateIndex;

    // The permanent names drawn for witnesses that are a named value
    // (D-1151), set once the admission pass
    // has its name set: they live in the history alone, so no published text
    // that names one leaves the call.
    const ColdHashSet<BytesKeyStore>* namedValueNames = nullptr;
    const auto emitPublishedToOut = [&](CollectedArena& publishedArena, StrSpan targetValidity,
                                        bool includeUnconditional, const ColdHashSet<BytesKeyStore>* skipProducts,
                                        auto&& onAllKey, auto&& onEmittedStmt, auto&& onEmittedRule) {
        emitDisintPublishedFiltered(publishedArena, targetValidity, out, includeUnconditional,
            skipProducts, namedValueNames, onAllKey, onEmittedStmt, onEmittedRule);
    };

    CollectedArena discovered(&arena);
    NewVarStore definitions(&arena);
    WitnessMetaStore witnesses(arena, state.integrationDepth >= 0 ? state.integrationDepth : 0, forceDeep);
    if (runDisintDiscoveryPhase(expr, memoryBlock, iteration, savedStartInt, forceDeep,
            validityName, out, trackHistoryLocal, allowOrDisintegration, orSeedLevels, orSeedLevelCount,
            allowOrProbe, replayIntegrationDepth, replayKinds, recursionHead, integrationPremise,
            conjecturePremise, arena, strings, instruction, prefixed, discovered, definitions,
            witnesses, state)) {
        return true;
    }
    const int32_t integrationDepth = state.integrationDepth;
    const int32_t count = witnesses.count();
    int32_t* varIdOfSlot = allocScratchArray<int32_t>(arena, count + 1);
    populateVarIdOfSlot(witnesses, definitions, count, varIdOfSlot);
    if (forceDeep) {
        const NameId scopeId = memoryBlock.nameMap.lookup(validityName);
        // At a scope that mints no witness not even a forced witness is minted,
        // e.g. under an induction head fired inside an integration trial or in an
        // `_if_` scope below the step-head scope (D-1014).
        const bool noWitnessScope = scopeId != 0
            && gl::ScopeSyntax::mintsNoWitness(memoryBlock.nameMap, scopeId,
                memoryBlock.stepHeadContradictionScope);
        {
            RT_SCOPE_HERE("DISINT_ADMIT");
            RT_SCOPE_HERE("ADMIT_FORCED");
            for (int32_t id = 1; id <= count && !noWitnessScope; ++id) {
                const TemporaryWitnessSlot value = witnesses.slot(id);
                if (value.kind == TemporaryWitnessKind::Forced
                    && (value.parent == 0 || witnesses.slot(value.parent).permanentId != 0)) {
                    assert(value.parent != 0 || replayKinds == 0 || (replayKinds & 2) != 0);
                    RT_SCOPE_HERE("ADMIT_MATERIALIZE");
                    witnesses.materialize(id, memoryBlock.level, memoryBlock.startInt);
                }
            }
        }
        bool anyAdmitted = false;
        for (int32_t id = 1; id <= count; ++id) {
            if (witnesses.slot(id).permanentId != 0) {
                anyAdmitted = true;
                break;
            }
        }
        if (!anyAdmitted && hitMemo != nullptr
            && hitMemo->templates[hitTemplateIndex].rootIsSingleWitnessExistence) {
            out.statements.append(expr, validityName);
            return false;
        }
        ensureInstructionPrepared();
        CollectedArena published(&arena);
        witnesses.publishing = true;
        witnesses.nextSlot = 1;
        witnesses.setPublicationFilter(nullptr, 0);
        {
            RT_SCOPE_HERE("DISINT_PUBLISH");
            disintegrateExprCore2(StrSpan(prefixed), instruction, memoryBlock, iteration,
                published, definitions, validityName, trackHistoryLocal,
                allowOrDisintegration, orSeedLevels, orSeedLevelCount, allowOrProbe,
                StrSpan(), &witnesses, integrationPremise, conjecturePremise, recursionHead);
        }
        assert(witnesses.nextSlot == count + 1);
        emitDisintPublishedToOut(published, validityName, out);
        recordPublishedWitnessOriginScopes(memoryBlock, validityName, scopeId, witnesses, count, nullptr);
        recordForcedSuccessorDemands(memoryBlock, validityName, witnesses, definitions,
            varIdOfSlot, count, nullptr, arena, strings, out);
        recordRecursionHiddenWitnesses(memoryBlock, witnesses, count);
        return false;
    }
    const auto slotName = [&](int32_t s) -> StrSpan {
        return witnesses.slot(s).permanentId != 0 ? witnesses.permanent(s) : witnesses.token(s);
    };
    DirtyState dirty = DirtyState::Clean;
    ColdHashSet<BytesKeyStore> selectedStatements(&arena, &dirty);
    ColdHashSet<BytesKeyStore> algebraParks(&arena, &dirty);
    ColdHashSet<BytesKeyStore> integrationParks(&arena, &dirty);
    ColdHashSet<BytesKeyStore> namedValueNameSet(&arena, &dirty);
    namedValueNames = &namedValueNameSet;
    ColdHashSet<PodKeyStore<int64_t>> algebraScopedParks(&arena, &dirty);
    ColdHashSet<PodKeyStore<int64_t>> integrationScopedParks(&arena, &dirty);
    uint8_t* disabled = allocScratchArray<uint8_t>(arena, count + 1, true);
    constexpr uint8_t kNarrowDoubleMarker = 1;
    constexpr uint8_t kNarrowStepValue = 2;
    uint8_t* narrowRoutes = allocScratchArray<uint8_t>(arena, count + 1, true);

    const auto substitute = [&](StrSpan raw) -> ScratchString {
        return substitutePermanentWitnesses(strings, witnesses, raw);
    };
    const auto temporary = [&](StrSpan text) {
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t n = getArgsSpans(text, args, ExecutionParameters::MAX_ARITY);
        for (int32_t i = 0; i < n; ++i)
            if (witnesses.lookup(args[i]) != 0) return true;
        return false;
    };
    const auto kindBit = [&](int32_t id) {
        return witnesses.slot(id).kind == TemporaryWitnessKind::Algebra ? 1 : 2;
    };
    const auto isAlgebraArg = [&](StrSpan argument) -> bool {
        const int32_t input = witnesses.lookup(argument);
        return input != 0
            ? witnesses.slot(input).kind == TemporaryWitnessKind::Algebra
            : classifyWitnessName(argument, false).kind == WitnessNameKind::Algebra;
    };
    const auto algebraInputCount = [&](StrSpan source) {
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t n = getArgsSpans(source, args, ExecutionParameters::MAX_ARITY);
        StrSpan inputs[ExecutionParameters::MAX_ARITY];
        int32_t inputN = 0;
        for (int32_t i = 0; i < n; ++i) {
            const StrSpan argument = stripUPrefixSpan(args[i]);
            if (!isAlgebraArg(argument)) continue;
            if (!spanListContains(inputs, inputN, argument)) inputs[inputN++] = argument;
        }
        return inputN;
    };
    const NameId scopeId = memoryBlock.nameMap.lookup(validityName);
    const auto doubleEligible = [&](int32_t id) {
        if (scopeId == 0) return false;
        const int32_t varId = varIdOfSlot[id];
        for (int32_t j = 0; j < definitions.elemCount(varId); ++j)
            if (AdmissionMemory::doubleMarkerKeyCanCatch(memoryBlock, definitions.elemAt(varId, j), scopeId))
                return true;
        return false;
    };
    const auto stepValueEligible = [&](int32_t id) {
        if (!memoryBlock.weakStepBlock || this->definitions.staticImage().singleValuedSlots().empty()) return false;
        const StrSpan token = witnesses.token(id);
        const int32_t varId = varIdOfSlot[id];
        for (int32_t j = 0; j < definitions.elemCount(varId); ++j) {
            const StrSpan element = definitions.elemAt(varId, j);
            if (!startsWithSpan(element, "(in2[", 5)) continue;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t n = getArgsSpans(element, args, ExecutionParameters::MAX_ARITY);
            assert(n == 3 && "disintegrateExpr2: in2 has three arguments");
            (void)n;
            const StrSpan indexArg = stripUPrefixSpan(args[0]);
            const StrSpan slotArg = stripUPrefixSpan(args[1]);
            if (!equalSpans(slotArg, token)) continue;
            if (AdmissionMemory::isInductionSuccessorFunction(memoryBlock, args[2])) continue;
            if (isAlgebraArg(indexArg)) return true;
        }
        return false;
    };
    // Inside an integration trial scope or the usefulness scope, at the
    // block's step-head scope, and below any of them nothing mints a witness
    // (D-481, D-521, D-1014). The replay check of parked
    // sources asks the same predicate (G-89, I-384).
    const bool noWitnessScope = scopeId != 0
        && gl::ScopeSyntax::mintsNoWitness(memoryBlock.nameMap, scopeId,
            memoryBlock.stepHeadContradictionScope);
    // Disable codes: 1 kind not replayed, 2 completed at this scope, 3 over
    // the integration depth or with an algebra input (one algebra input that
    // an exception of I-268 covers leaves the slot to its narrow routes
    // instead: `narrowRoutes`), 4 below a slot disabled for 2 or 3 (inherited
    // in this loop) or refused with 8 or 9 (set at the refusal,
    // `refuseWithSubtree`), 5 at a scope that mints no witness (inside
    // an integration trial or the usefulness scope, at or below the step-head
    // scope) or below a witness on trial (covered: the expansion stays
    // structural, nothing parks), 6 an open integration trial already holds the source
    // (covered), 7 the witness opens an integration trial (materialized,
    // published only at its trial scope; no commit, receipt or park here),
    // 8 a known statement already names the witness's value at this scope,
    // directly or with the two inputs of a commutative operator whose law is
    // in force exchanged (covered: nothing is minted or parked; the source's
    // completed receipt is written, so a later delivery gets code 2; the
    // slots below get code 4 and are covered with it: the compound they
    // belong to is a statement of the block for the named value; D-680,
    // D-804, D-1150), or a known
    // version of one element names the value and an installed uniqueness
    // rule makes the witness that value (the same, except that the witness
    // draws a permanent name that only the history of the derivation
    // carries, and the other elements are deposited with the value;
    // `namedValueSlots`, D-1151), 9 the delivery
    // answers a demand of a scope above whose
    // unfolding of this source is complete there, with its statements
    // standing there: every key that admits the slot here is owned at a
    // strict ancestor that holds the source's completed and standing receipt
    // (decided at admission, `answersCompletedDemandAbove`; covered as code
    // 8: nothing is minted or parked, the receipt at this scope is written,
    // and the slots below get code 4;
    // D-1042).
    for (int32_t id = 1; id <= count; ++id) {
        if (noWitnessScope) {
            disabled[id] = 5;
            continue;
        }
        const TemporaryWitnessSlot value = witnesses.slot(id);
        if (value.parent != 0 && disabled[value.parent])
            disabled[id] = disabled[value.parent] == 1 ? 1 : 4;
        if (value.kind == TemporaryWitnessKind::Integration) {
            const int32_t algebraInputs = algebraInputCount(witnesses.source(id));
            if (integrationDepth > parameters.maxIntegrationDepth)
                disabled[id] = 3;
            else if (algebraInputs == 1) {
                narrowRoutes[id] = static_cast<uint8_t>((doubleEligible(id) ? kNarrowDoubleMarker : 0)
                    | (stepValueEligible(id) ? kNarrowStepValue : 0));
                if (narrowRoutes[id] == 0) disabled[id] = 3;
            }
            else if (algebraInputs != 0)
                disabled[id] = 3;
        }
        if (value.parent == 0 && replayKinds != 0 && (replayKinds & kindBit(id)) == 0)
            disabled[id] = 1;
        if (!disabled[id] && scopeId != 0) {
            const StrSpan source = witnesses.source(id);
            if (!temporary(source)) {
                const NameId sourceId = rejectedSources.canonicalExistenceId(memoryBlock, source, scopeId);
                const int32_t* receipt = memoryBlock.existenceReplays.find(packOriginKey(sourceId, scopeId));
                if (receipt && (*receipt & kindBit(id)) != 0) disabled[id] = 2;
            }
        }
    }

    // Integration trials (D-481): a top-level
    // integration witness whose every admitting route — its own and those of
    // the slots below it, which coadmit it — is a gated instruction is
    // materialized here and published at its own trial scope
    // `<scope>_boundary_integration_<witness>`, where it only fires and joins
    // equality classes until its gate elements are known.
    struct PendingTrial {
        int32_t slot;
        int64_t key;
        IntegrationTrialRec record;
    };
    PagedVector<PendingTrial> trials(&arena, &dirty);
    uint8_t* trialSlots = nullptr;
    // Slots whose route waits for an enclosing slot (D-482);
    // set by the admission pass.
    uint8_t* blocked = nullptr;
    // The slots that are a named value
    // (D-1151) and the choice their
    // admission made: the determining element, the known version and the
    // rule record, which the derivation written after the publication pass
    // repeats. Set by the admission pass.
    struct NamedValueChoice {
        int32_t element;
        NameId knownId;
        int32_t ruleRecord;
    };
    uint8_t* namedValueSlots = nullptr;
    NamedValueChoice* namedValueChoices = nullptr;
    const bool trialsAllowed = !noWitnessScope && scopeId != 0;
    // At or below an `_if_` scope the induction hypothesis never fires, so
    // neither strong demand catches there and no induction scope opens there;
    // the hypothesis's own chain is refused there by `AdmissionMemory::isAdmitted`
    // (D-723).
    // The gates this original sets on the induction admissions here, read
    // from the decision the replay check of a parked source shares
    // (D-726): a
    // recursion-owned admission value serves only an original of numbers
    // without repetition (I-285, D-530); the strong step block's induction
    // demands only an original of lemma input values, none repeated, whose
    // inputs are induction variables, and never at or below an `_if_` scope
    // (D-502, D-530, D-601, D-723).
    const OriginalInductionGates inductionGates = [&] {
        RT_SCOPE_HERE("DISINT_INDUCTION_GATES");
        return admissionMemory.originalInductionGates(memoryBlock, expr, scopeId);
    }();
    const bool originalAdmitsInduction = inductionGates.recursionValues;
    const bool inductionDigitsAllowed = inductionGates.strongDemands;
    // The admission metrics of one constituent of a slot: its generation,
    // the occurrences of unknowns at the disintegration's scope (the request
    // gate's notion, D-1040), and one secondary count
    // per algebra slot among its arguments. The scope was minted at entry.
    assert(scopeId != 0 && "disintegrateExpr2: the disintegration's scope is minted at entry");
    const auto admissionMetrics = [&](int32_t id, StrSpan candidate) {
        RT_SCOPE_HERE("ADMIT_METRICS");
        WitnessAdmissionMetrics metrics{witnesses.slot(id).generation,
            admissionPolicy.countPatternOccurrences(candidate, memoryBlock, scopeId)};
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t n = getArgsSpans(candidate, args, ExecutionParameters::MAX_ARITY);
        for (int32_t i = 0; i < n; ++i) {
            const int32_t temporaryId = witnesses.lookup(args[i]);
            if (temporaryId != 0 && witnesses.slot(temporaryId).kind == TemporaryWitnessKind::Algebra)
                ++metrics.secondaryCount;
        }
        return metrics;
    };
    // The admission route of one constituent of a slot, probed without a
    // commit, through the decision the replay check of a parked source
    // shares (`AdmissionMemory::slotConstituentRoute`,
    // D-726): 1 the ancestors' admission and 2 an operator input for an
    // algebra slot, 3 an integration instruction, 4 the integration admission
    // set, 5 a double-marker demand at the scope or a strict ancestor, 6 a
    // marked premise group and 7 the value of a single-valued function at the
    // weak step's index otherwise, the narrow routes alone for a slot an
    // exception of I-268 covers (D-492, D-887); 0
    // none. A route-5 answer reports the key it admitted through in
    // `doubleHit`: the strong step's induction demand opens an induction
    // scope (D-519). Route 3 counts only an
    // instruction the witness-link gate leaves open for the route's `linked`
    // arguments (D-529) and the copy gate for the
    // arriving original (D-579).
    InstructionRoutesGate instructionGate;
    instructionGate.arriving = &expr;
    const auto probeRoute = [&](int32_t id, StrSpan candidate, StrSpan variable, StrSpan marker,
                                WitnessAdmissionMetrics& metrics, DoubleMarkerHit* doubleHit,
                                const StrSpan* linked, int32_t linkedN) {
        RT_SCOPE_HERE("ADMIT_PROBE_ROUTE");
        InstructionRoutesGate instructions = instructionGate;
        instructions.linked = linked;
        instructions.linkedCount = linkedN;
        const uint8_t narrow = narrowRoutes[id];
        const SlotRoutes routes = witnesses.slot(id).kind == TemporaryWitnessKind::Algebra
            ? SlotRoutes::algebra
            : narrow == (kNarrowDoubleMarker | kNarrowStepValue) ? SlotRoutes::doubleMarkerOrStepValue
            : narrow == kNarrowDoubleMarker ? SlotRoutes::doubleMarkerOnly
            : narrow == kNarrowStepValue ? SlotRoutes::stepValueOnly
            : SlotRoutes::integration;
        return admissionMemory.slotConstituentRoute(memoryBlock, routes, inductionGates,
            candidate, variable, marker, validityName, &metrics, doubleHit, instructions);
    };
    // The constituents of the slots from `inner` up to its ancestor `outer`
    // in their current spelling (a slot not yet materialized keeps its
    // token), allocated in the caller's string frame.
    const auto pathFacts = [&](int32_t inner, int32_t outer, StrSpan* facts) {
        int32_t factN = 0;
        int32_t x = inner;
        while (true) {
            const int32_t var = varIdOfSlot[x];
            for (int32_t j = 0; j < definitions.elemCount(var); ++j) {
                assert(factN < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                    && "disintegrateExpr2: coadmission facts exceed the probe table");
                const ScratchString fact = substitute(definitions.elemAt(var, j));
                facts[factN++] = StrSpan(fact);
            }
            if (x == outer) break;
            x = witnesses.slot(x).parent;
            assert(x != 0 && "disintegrateExpr2: a descendant lies below its enclosing witness");
        }
        return factN;
    };
    const auto enclosingFill = [&](int32_t d, int32_t top, StrSpan marker,
                                   const StrSpan* linked, int32_t linkedN) {
        const StrSpan descendant = slotName(d);
        for (int32_t a = witnesses.slot(d).parent; ; a = witnesses.slot(a).parent) {
            assert(a != 0 && "disintegrateExpr2: a descendant lies below its enclosing witness");
            ScratchScope pathFrame(strings);
            StrSpan facts[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            const int32_t factN = pathFacts(d, a, facts);
            const int32_t fill = admissionMemory.integrationEnclosingFill(memoryBlock, marker, validityName,
                slotName(a), descendant, facts, factN, linked, linkedN, &expr);
            if (fill == AdmissionMemory::kEnclosingFillNone || a == top) return fill;
        }
    };
    const auto doubleEnclosingLinked = [&](int32_t d, int32_t top) {
        ScratchScope pathFrame(strings);
        StrSpan facts[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        const int32_t factN = pathFacts(d, top, facts);
        StrSpan enclosing[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        int32_t enclosingN = 0;
        for (int32_t a = witnesses.slot(d).parent; ; a = witnesses.slot(a).parent) {
            assert(a != 0 && "disintegrateExpr2: a descendant lies below its enclosing witness");
            assert(enclosingN < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "disintegrateExpr2: enclosing witnesses exceed the probe table");
            enclosing[enclosingN++] = slotName(a);
            if (a == top) break;
        }
        return AdmissionMemory::doubleMarkerEnclosingLinked(slotName(d), enclosing, enclosingN, facts, factN);
    };
    constexpr int32_t kMaxLinked = ExecutionParameters::MAX_PATH_VARIABLES;
    const bool witnessLinkGate = memoryBlock.recursionAuxyImplId != 0;
    const auto linkedArguments = [&](int32_t id, int32_t j, int32_t top, StrSpan* out) {
        RT_SCOPE_HERE("ADMIT_LINKED_ARGUMENTS");
        int32_t n = 0;
        if (!witnessLinkGate) return n;
        int32_t s = id;
        int32_t through = j;
        while (true) {
            const int32_t varId = varIdOfSlot[s];
            assert(through >= 0 && through < definitions.elemCount(varId)
                && "disintegrateExpr2: a route goes through one element of each slot it admits");
            const StrSpan witness = slotName(s);
            for (int32_t k = 0; k < definitions.elemCount(varId); ++k) {
                if (k == through) continue;
                const ScratchString part = substitute(definitions.elemAt(varId, k));
                StrSpan found[ExecutionParameters::MAX_ARITY];
                const int32_t foundN = admissionMemory.witnessLinkArguments(memoryBlock, StrSpan(part),
                    witness, found, 0, ExecutionParameters::MAX_ARITY);
                for (int32_t f = 0; f < foundN; ++f) {
                    if (witnesses.lookup(found[f]) != 0 || spanListContains(out, n, found[f])) continue;
                    assert(n < kMaxLinked && "disintegrateExpr2: linked argument count exceeds MAX_PATH_VARIABLES");
                    out[n++] = found[f];
                }
            }
            if (s == top) break;
            through = witnesses.slot(s).parentElement;
            s = witnesses.slot(s).parent;
            assert(s != 0 && "disintegrateExpr2: a slot lies below its enclosing slot");
        }
        return n;
    };
    // The topmost enclosing slot of `id` not admitted yet, or `id` itself:
    // the top of the names an admission of `id` brings along.
    const auto admissionTop = [&](int32_t id) {
        int32_t top = id;
        for (int32_t a = witnesses.slot(id).parent; a != 0 && witnesses.slot(a).permanentId == 0;
             a = witnesses.slot(a).parent)
            top = a;
        return top;
    };
    // Whether slot id's route may admit it now: the slots enclosing it that
    // are not admitted yet must each fill a level of the instruction its
    // constituent `marker` matched (route 3, D-482) or
    // be linked to it through the facts of the path (route 5,
    // D-501), and
    // come along; an algebra or admission-set route admits a slot only below
    // admitted slots.
    const auto enclosingAdmitted = [&](int32_t id, int route, StrSpan marker,
                                       const StrSpan* linked, int32_t linkedN) {
        const int32_t top = admissionTop(id);
        if (top == id) return true;
        if (route == 5) return doubleEnclosingLinked(id, top);
        if (route != 3) return false;
        return enclosingFill(id, top, marker, linked, linkedN) != AdmissionMemory::kEnclosingFillNone;
    };
    // Whether a slot was prepared from an exactly-one-variable negative
    // implication: the counterexample exception admits it, without a route
    // of its own, as soon as its enclosing slot is admitted.
    const auto counterexampleSlot = [&](int32_t id) {
        const StrSpan source = witnesses.source(id);
        if (!startsWithSpan(source, "!(", 2)) return false;
        const StaticLogicalEntity* entity = this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(source));
        assert(entity != nullptr);
        if (entity->category != EntityCategory::Implication) return false;
        assert(witnesses.slot(id).kind == TemporaryWitnessKind::Integration);
        return true;
    };
    const auto includeStatementInto = [&](ColdHashSet<BytesKeyStore>& target, StrSpan rootText) {
        DirtyState dfsDirty = DirtyState::Clean;
        PagedVector<StrSpan> stack(&arena, &dfsDirty);
        stack.push_back(rootText);
        while (!stack.empty()) {
            const StrSpan text = stack[stack.size() - 1];
            stack.truncate(stack.size() - 1);
            const int32_t before = target.count();
            target.mint(text);
            if (target.count() == before) continue;
            DirtyState childDirty = DirtyState::Clean;
            PagedVector<StrSpan> children(&arena, &childDirty);
            discovered.forChildren(text, [&](StrSpan child) { children.push_back(child); });
            for (int32_t k = children.size() - 1; k >= 0; --k) stack.push_back(children[k]);
        }
    };
    const auto includeVarElementsInto = [&](ColdHashSet<BytesKeyStore>& target, int32_t slotId) {
        const int32_t varId = varIdOfSlot[slotId];
        for (int32_t j = 0; j < definitions.elemCount(varId); ++j) {
            ScratchScope elementFrame(strings);
            const ScratchString clean = gl::DefinitionExpansion::removeUPrefixScratch(strings,
                definitions.elemAt(varId, j));
            includeStatementInto(target, StrSpan(clean));
        }
    };
    const auto cascadeStatements = [&](const ColdHashSet<BytesKeyStore>& stmts,
                                       auto&& isSelected, auto&& onSelect) -> bool {
        bool grew = false;
        const int32_t passCount = stmts.count();
        for (int32_t i = 1; i <= passCount; ++i) {
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t n = getArgsSpans(stmts.keyAt(i), args, ExecutionParameters::MAX_ARITY);
            bool hasSelected = false;
            int32_t candidates[ExecutionParameters::MAX_ARITY];
            int32_t pending = 0;
            for (int32_t j = 0; j < n; ++j) {
                const int32_t s = witnesses.lookup(args[j]);
                if (s == 0 || disabled[s]) continue;
                if (isSelected(s)) hasSelected = true;
                else if (!narrowRoutes[s]) candidates[pending++] = s;
            }
            if (!hasSelected) continue;
            for (int32_t j = 0; j < pending; ++j) {
                if (isSelected(candidates[j])) continue;
                onSelect(candidates[j]);
                grew = true;
            }
        }
        return grew;
    };

    uint8_t* newNames = allocScratchArray<uint8_t>(arena, count + 1);
    const auto admissionNames = [&](int32_t d, int32_t top, const uint8_t* minted) {
        std::memset(newNames, 0, count + 1);
        const int32_t end = witnesses.slot(top).subtreeEnd;
        const auto isNew = [&](int32_t s) {
            return witnesses.slot(s).permanentId == 0 || (minted != nullptr && minted[s] != 0);
        };
        const auto isSelectedInSim = [&](int32_t s) { return newNames[s] != 0 || !isNew(s); };
        DirtyState simDirty = DirtyState::Clean;
        ColdHashSet<BytesKeyStore> simStatements(&arena, &simDirty);
        const auto mark = [&](int32_t startSlot) {
            walkUnadmittedAncestorChain(witnesses, arena, startSlot,
                [&](int32_t cur) { return !newNames[cur] && isNew(cur); },
                [&](int32_t s) {
                    newNames[s] = 1;
                    includeVarElementsInto(simStatements, s);
                });
        };
        mark(d);
        bool grew = true;
        while (grew) {
            grew = cascadeStatements(simStatements, isSelectedInSim, [&](int32_t s) { mark(s); });
            for (int32_t s = top + 1; s < end; ++s) {
                if (newNames[s] || disabled[s] || narrowRoutes[s] || !isNew(s)) continue;
                const int32_t parent = witnesses.slot(s).parent;
                if (parent == 0 || !newNames[parent] || !counterexampleSlot(s)) continue;
                mark(s);
                grew = true;
            }
        }
        for (int32_t s = 1; s <= count; ++s)
            if (s < top || s >= end) newNames[s] = 0;
    };
    const auto gatedRoutes = [&](int32_t id, IntegrationTrialRec* record,
                                 uint8_t* routeNames, const uint8_t* minted) {
        const int32_t subtreeEnd = witnesses.slot(id).subtreeEnd;
        bool gated = false;
        for (int32_t d = id; d < subtreeEnd; ++d) {
            if (d != id && disabled[d]) continue;
            if (witnesses.slot(d).kind == TemporaryWitnessKind::Algebra) {
                assert(d != id && "disintegrateExpr2: a trial witness is an integration witness");
                continue;
            }
            assert((!narrowRoutes[d] || d != id) && "disintegrateExpr2: a trial witness is no narrow slot");
            const StrSpan variable = slotName(d);
            const int32_t varId = varIdOfSlot[d];
            for (int32_t j = 0; j < definitions.elemCount(varId); ++j) {
                ScratchScope probeFrame(strings);
                ScratchScope routeFrame(arena);
                const ScratchString candidate = substitute(definitions.elemAt(varId, j));
                if (!namesArgument(StrSpan(candidate), variable)) continue;
                const ScratchString marker = gl::DefinitionExpansion::makeMarkedExprScratch(strings, StrSpan(candidate), variable);
                if (!narrowRoutes[d] && admissionMemory.admissionSetIntegrationAdmits(memoryBlock,
                        StrSpan(marker), validityName)) {
                    assert((record == nullptr || d != id)
                        && "disintegrateExpr2: a trial witness has no admission-set route");
                    if (d == id) return false;
                    continue;
                }
                if ((narrowRoutes[d] == 0 || (narrowRoutes[d] & kNarrowDoubleMarker) != 0)
                    && admissionMemory.isAdmittedIntegrationDouble(memoryBlock, StrSpan(marker), validityName,
                        inductionDigitsAllowed)) {
                    assert((record == nullptr || d != id)
                        && "disintegrateExpr2: a trial witness has no double-marker route");
                    if (d == id || doubleEnclosingLinked(d, id)) return false;
                    continue;
                }
                if ((narrowRoutes[d] == 0 || (narrowRoutes[d] & kNarrowStepValue) != 0)
                    && admissionMemory.stepFunctionValueAdmits(memoryBlock, StrSpan(candidate), variable,
                        validityName)) {
                    assert((record == nullptr || d != id)
                        && "disintegrateExpr2: a trial witness has no step-value route");
                    if (d == id) return false;
                    continue;
                }
                if (narrowRoutes[d]) continue;
                StrSpan linked[kMaxLinked];
                const int32_t linkedN = linkedArguments(d, j, id, linked);
                if (!admissionMemory.probeAdmittedIntegration(memoryBlock, StrSpan(candidate), variable,
                        StrSpan(marker), validityName, 0, linked, linkedN, &expr)) continue;
                if (d != id && enclosingFill(d, id, StrSpan(marker), linked, linkedN)
                        == AdmissionMemory::kEnclosingFillNone) continue;
                admissionNames(d, id, minted);
                int32_t factCapacity = 0;
                for (int32_t s = id; s < subtreeEnd; ++s)
                    if (newNames[s]) factCapacity += definitions.elemCount(varIdOfSlot[s]);
                StrSpan* others = allocScratchArray<StrSpan>(arena, count);
                StrSpan* facts = allocScratchArray<StrSpan>(arena, factCapacity + 1);
                int32_t otherN = 0;
                int32_t factN = 0;
                for (int32_t s = id; s < subtreeEnd; ++s) {
                    if (!newNames[s]) continue;
                    assert((minted == nullptr || minted[s] != 0)
                        && "disintegrateExpr2: a trial records the gates of the names it minted");
                    if (s != d) others[otherN++] = slotName(s);
                    const int32_t sVar = varIdOfSlot[s];
                    for (int32_t k = 0; k < definitions.elemCount(sVar); ++k) {
                        const ScratchString fact = substitute(definitions.elemAt(sVar, k));
                        facts[factN++] = StrSpan(fact);
                    }
                }
                assert(newNames[d] && factN <= factCapacity);
                const bool routeGated = admissionMemory.integrationTrialGates(memoryBlock, StrSpan(marker),
                    validityName, variable, others, otherN, facts, factN, record, linked, linkedN, &expr);
                assert((record == nullptr || routeGated)
                    && "disintegrateExpr2: a trial's routes stay gated while it opens");
                if (!routeGated) return false;
                gated = true;
                if (routeNames != nullptr)
                    for (int32_t s = id; s < subtreeEnd; ++s)
                        if (newNames[s]) routeNames[s] = 1;
            }
        }
        return gated;
    };
    struct PendingPromotion {
        int32_t slot;
        IntegrationTrialRec record;
    };
    PagedVector<PendingPromotion> promotions(&arena, &dirty);
    uint8_t* routeNameFlags = allocScratchArray<uint8_t>(arena, count + 1);
    // Decide the trials before any ordinary admission, so a witness on trial
    // never enters the parent through a descendant. One trial per source and
    // scope: an open record covers the slot. A passed record is the scope's
    // receipt: its recorded witnesses enter here under the names the trial
    // minted, and the ordinary pass admits them through their routes. Only
    // the opening of a new trial depends on `trialsAllowed`.
    const auto disableSubtree = [&](int32_t rootId, int32_t end, uint8_t code) {
        disabled[rootId] = code;
        for (int32_t d = rootId + 1; d < end; ++d) disabled[d] = 5;
    };
    const auto openIntegrationTrials = [&]() {
        RT_SCOPE_HERE("ADMIT_INTEGRATION_TRIALS");
        if (noWitnessScope || scopeId == 0) return;
        for (int32_t id = 1; id <= count; ++id) {
            const TemporaryWitnessSlot value = witnesses.slot(id);
            if (disabled[id] || narrowRoutes[id] || value.parent != 0
                || value.kind != TemporaryWitnessKind::Integration || value.permanentId != 0) continue;
            const StrSpan source = witnesses.source(id);
            assert(!temporary(source));
            const int64_t key = packOriginKey(
                rejectedSources.canonicalExistenceId(memoryBlock, source, scopeId), scopeId);
            bool pending = false;
            for (int32_t t = 0; t < trials.size() && !pending; ++t) pending = trials[t].key == key;
            const IntegrationTrialRec* existing = memoryBlock.lbMemory.integrationTrials.find(key);
            if (pending || (existing != nullptr && existing->status == IntegrationTrialRec::kOpen)) {
                disableSubtree(id, value.subtreeEnd, 6);
                continue;
            }
            if (existing != nullptr) {
                bool promoted = false;
                for (int32_t p = 0; p < promotions.size() && !promoted; ++p)
                    promoted = promotions[p].record.trialScope == existing->trialScope;
                if (promoted) {
                    // A second copy of the promoted source: covered by the first.
                    disableSubtree(id, value.subtreeEnd, 6);
                    continue;
                }
                assert(existing->status == IntegrationTrialRec::kPassed && existing->witnessCount > 0
                    && "disintegrateExpr2: a passed trial lists the witnesses it admits");
                const IntegrationTrialRec record = *existing;
                for (int32_t i = 0; i < record.witnessCount; ++i) {
                    const int64_t* entry = memoryBlock.lbMemory.integrationTrialContents.find(
                        packInt32Pair(record.trialScope, i));
                    assert(entry != nullptr && "disintegrateExpr2: a passed trial's witness list is complete");
                    const int32_t s = id + static_cast<int32_t>(static_cast<uint64_t>(*entry) >> 32);
                    const NameId recorded = static_cast<NameId>(static_cast<uint32_t>(*entry));
                    assert(s >= id && s < value.subtreeEnd && !disabled[s] && witnesses.slot(s).permanentId == 0
                        && "disintegrateExpr2: a recorded witness is a slot of the promoted source");
                    witnesses.materializeAs(s, memoryBlock.nameMap.decodeView(recorded));
                }
                promotions.push_back(PendingPromotion{ id, record });
                continue;
            }
            if (!trialsAllowed) continue;
            std::memset(routeNameFlags, 0, count + 1);
            if (!gatedRoutes(id, nullptr, routeNameFlags, nullptr)) continue;
            assert(routeNameFlags[id] && "disintegrateExpr2: a trial mints its top witness");
            PendingTrial trial{};
            trial.slot = id;
            trial.key = key;
            trial.record.source = memoryBlock.nameMap.encode(source);
            trial.record.status = IntegrationTrialRec::kOpen;
            trial.record.generation = value.generation;
            trial.record.integrationDepth = integrationDepth;
            trial.record.flags = kindBit(id) | (allowOrDisintegration ? 4 : 0) | (inheritedSource ? 8 : 0);
            // Every new name of the gated admissions, parents first.
            for (int32_t s = id; s < value.subtreeEnd; ++s)
                if (routeNameFlags[s]) witnesses.materialize(s, memoryBlock.level, memoryBlock.startInt);
            const bool gated = gatedRoutes(id, &trial.record, nullptr, routeNameFlags);
            assert(gated && trial.record.groupCount > 0 && "disintegrateExpr2: a trial records its gates");
            (void)gated;
            trials.push_back(trial);
            if (trialSlots == nullptr) trialSlots = allocScratchArray<uint8_t>(arena, count + 1, true);
            trialSlots[id] = 1;
            disableSubtree(id, value.subtreeEnd, 7);
        }
    };
    const auto selectWitness = [&](int32_t startId) {
        walkUnadmittedAncestorChain(witnesses, arena, startId,
            [&](int32_t cur) {
                assert(!disabled[cur]);
                return witnesses.slot(cur).permanentId == 0;
            },
            [&](int32_t wid) {
                {
                    RT_SCOPE_HERE("ADMIT_MATERIALIZE");
                    witnesses.materialize(wid, memoryBlock.level, memoryBlock.startInt);
                }
                includeVarElementsInto(selectedStatements, wid);
            });
    };

    discovered.forEachKey([&](StrSpan text) {
        if (!temporary(text)) includeStatementInto(selectedStatements, text);
    });
    const auto selectCounterexamples = [&]() {
        RT_SCOPE_HERE("ADMIT_COUNTEREXAMPLES");
        bool changed = false;
        for (int32_t id = 1; id <= count; ++id) {
            const TemporaryWitnessSlot value = witnesses.slot(id);
            if (disabled[id] || narrowRoutes[id] || value.permanentId != 0) continue;
            if (value.parent != 0 && witnesses.slot(value.parent).permanentId == 0) continue;
            if (!counterexampleSlot(id)) continue;
            // This slot was prepared from an exactly-one-variable negative
            // implication. The exception admits only it, not its descendants.
            assert(!noWitnessScope
                && "selectCounterexamples: counterexample witness cannot mint at a scope that mints no witness");
            selectWitness(id);
            if (memoryBlock.strongStepBlock && memoryBlock.inductionDoubleKey != 0
                && value.parent == 0
                && !(scopeId != 0 && gl::ScopeSyntax::inductionScopeForbiddenAt(memoryBlock.nameMap, scopeId,
                    memoryBlock.stepHeadContradictionScope))
                && hasOnlyInductionDigits(witnesses.source(id),
                    memoryBlock.inductionParameterDigits, memoryBlock.inductionParameterDigitCount)
                && !hasRepeatedArgument(witnesses.source(id))) {
                const int32_t valueId = memoryBlock.valueInterner.encode(witnesses.permanent(id));
                memoryBlock.lbMemory.lemmaCounterexampleWitnesses.mint(valueId);
            }
            changed = true;
        }
        return changed;
    };
    // Induction admissions (D-519): a witness admitted
    // through an induction key eats a premise of the induction hypothesis and
    // opens its own induction scope; the subtree of the names the admission
    // brings along is published there, not here. One pass per (subtree top,
    // scope), in admission order. A pass remembers the slot it caught: when
    // one subtree holds several catches, each scope gets its own copy of the
    // path down to its catch and leaves the other catches out
    // (D-566).
    struct InductionPass {
        int32_t slot;
        NameId scope;
        int32_t caught;
    };
    PagedVector<InductionPass> inductionPasses(&arena, &dirty);
    uint8_t* inductionSlots = nullptr;
    const auto addInductionPass = [&](int32_t top, NameId scope, int32_t caught) {
        assert(top > 0 && top <= count && scope != 0 && caught >= top && caught < witnesses.slot(top).subtreeEnd);
        for (int32_t p = 0; p < inductionPasses.size(); ++p)
            if (inductionPasses[p].slot == top && inductionPasses[p].scope == scope) return;
        inductionPasses.push_back(InductionPass{ top, scope, caught });
    };
    // The induction scope a route-5 admission through one of the strong step's
    // demands opens below this scope: that demand's chain and the two names of
    // the constituent at the key's marker positions, marker1 first. Both names
    // are admitted names; enclosing witnesses brought along stay unnamed.
    const auto openStrongInductionScope = [&](StrSpan constituent, const DoubleMarkerHit& hit) {
        assert((hit.key == memoryBlock.inductionDoubleKey || hit.key == memoryBlock.inductionProductKey)
            && "disintegrateExpr2: a strong induction scope opens through a strong demand");
        const NameId chainId = hit.key == memoryBlock.inductionDoubleKey
            ? memoryBlock.inductionDoubleChainId : memoryBlock.inductionProductChainId;
        assert(chainId != 0 && scopeId != 0);
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t n = getArgsSpans(constituent, args, ExecutionParameters::MAX_ARITY);
        assert(hit.markerAt >= 0 && hit.markerAt < n && hit.otherAt >= 0 && hit.otherAt < n
            && hit.markerAt != hit.otherAt && "disintegrateExpr2: a route-5 hit names two positions");
        const int32_t first = hit.markerAt < hit.otherAt ? hit.markerAt : hit.otherAt;
        const int32_t second = hit.markerAt < hit.otherAt ? hit.otherAt : hit.markerAt;
        const StrSpan names[2] = { args[first], args[second] };
        for (int32_t k = 0; k < 2; ++k)
            assert(witnesses.lookup(names[k]) == 0
                && "disintegrateExpr2: an induction scope names admitted names only");
        // The caught smaller value and its distance are the strong step's
        // sizes, as `rec` is the weak step's: keys holding them are connected
        // to the induction (D-584).
        if (memoryBlock.strongStepBlock)
            for (int32_t k = 0; k < 2; ++k) admissionMemory.recordSizeMarker(memoryBlock, names[k]);
        ScratchScope scopeFrame(strings);
        const ScratchString chain = copySpanScratch(strings, memoryBlock.nameMap.decodeView(chainId));
        const StrSpan chainSpan(chain);
        // The first eat at this scope fixes its slot: one order per path
        // (D-519).
        memoryBlock.recordInductionEat(scopeId, Memory::kStrongInductionSlot);
        ScratchString openedName;
        const NameId opened = AdmissionMemory::openInductionScopeScratch(
            memoryBlock, scopeId, &chainSpan, 1, names, 2, strings, openedName);
        // The catch fills both markers. Every premise of the demand's chain
        // left with only fixed arguments and the two names is a candidate for
        // the hypothesis's missing expression in the new scope; the statement
        // door files it once this disintegration's products are in. The
        // source is the rule whose demand caught (D-575).
        StrSpan premises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        const int32_t premiseN = gl::ScopeSyntax::splitChainElements(chainSpan, premises,
            ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
        ScratchString ground[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        const int32_t groundN = gl::ScopeSyntax::groundHypothesisPremisesScratch(strings,
            premises, premiseN, names, 2, ground, ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
        for (int32_t i = 0; i < groundN; ++i) {
            if (!admissionPolicy.ordis2KeyEligible(StrSpan(ground[i]))) continue;
            const int32_t sourceImplId = hit.key == memoryBlock.inductionDoubleKey
                ? memoryBlock.recursionAuxyImplId : memoryBlock.recursionProductImplId;
            assert(memoryBlock.isInductionHypothesisRule(sourceImplId)
                && "disintegrateExpr2: a strong demand belongs to an installed hypothesis rule");
            out.hypothesisDemands.append(StrSpan(ground[i]), StrSpan(openedName),
                memoryBlock.ruleInterner.decodeView(sourceImplId));
        }
        return opened;
    };
    {
        RT_SCOPE_HERE("DISINT_ADMIT");
        if (!parameters.compressor_mode && !parameters.ban_disintegration) {
            selectCounterexamples();
            openIntegrationTrials();
            // Preserve the exact admission visitation order without `snprintf`.
            // Slot records, not this sorting key, determine their kind.
            assert(savedStartInt <= INT_MAX - (count - 1));
            const auto admissionLess = [&](int32_t a, int32_t b) {
                const auto va = witnesses.slot(a + 1);
                const auto vb = witnesses.slot(b + 1);
                const int32_t tierA = va.kind == TemporaryWitnessKind::Algebra ? va.generation : va.integrationDepth;
                const int32_t tierB = vb.kind == TemporaryWitnessKind::Algebra ? vb.generation : vb.integrationDepth;
                return admissionWitnessNameLess(va.kind, tierA, savedStartInt + a,
                    vb.kind, tierB, savedStartInt + b);
            };
            int32_t* visit = allocScratchArray<int32_t>(arena, count);
            {
                RT_SCOPE_HERE("ADMIT_ORDER");
                if (count == 1) {
                    visit[0] = 1;
                } else if (count <= 32) {
                    for (int32_t k = 0; k < count; ++k) visit[k] = k;
                    for (int32_t i = 1; i < count; ++i) {
                        const int32_t key = visit[i];
                        int32_t j = i - 1;
                        while (j >= 0 && admissionLess(key, visit[j])) {
                            visit[j + 1] = visit[j];
                            --j;
                        }
                        visit[j + 1] = key;
                    }
                    for (int32_t k = 0; k < count; ++k) visit[k] += 1;
                } else {
                    ChunkSortedOrdinals<decltype(admissionLess)> order(arena, count, 0, admissionLess);
                    for (int32_t k = 0; k < count; ++k) visit[k] = order.next() + 1;
                }
            }
            blocked = allocScratchArray<uint8_t>(arena, count + 1, true);
            namedValueSlots = allocScratchArray<uint8_t>(arena, count + 1, true);
            namedValueChoices = allocScratchArray<NamedValueChoice>(arena, count + 1, true);
            // The elements the known witness value check and the rule of the
            // named value read: those of a top-level algebra witness that has
            // no name yet and whose own elements name no other witness, on the
            // caller's string frame; 0 for any other witness. An element that
            // is a compound (an operator atom or a compact existence whose
            // definition holds inner witnesses, such as a power) is read as
            // the atom it is (D-1150). A
            // witness that an admitted slot below it has named is not asked.
            const auto knownValueElements = [&](int32_t id, StrSpan* elements) -> int32_t {
                const TemporaryWitnessSlot value = witnesses.slot(id);
                if (value.parent != 0 || value.kind != TemporaryWitnessKind::Algebra
                        || value.permanentId != 0)
                    return 0;
                const int32_t varId = varIdOfSlot[id];
                const int32_t elementN = definitions.elemCount(varId);
                assert(elementN > 0 && elementN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                    && "disintegrateExpr2: a witness has between one and the cap of elements");
                for (int32_t j = 0; j < elementN; ++j) {
                    elements[j] = StrSpan(substitute(definitions.elemAt(varId, j)));
                    StrSpan args[ExecutionParameters::MAX_ARITY];
                    const int32_t argN = getArgsSpans(elements[j], args, ExecutionParameters::MAX_ARITY);
                    for (int32_t k = 0; k < argN; ++k) {
                        const int32_t other = witnesses.lookup(args[k]);
                        if (other != 0 && other != id) return 0;
                    }
                }
                return elementN;
            };
            // The known witness value check (D-680, D-1020).
            const auto knownWitnessValue = [&](int32_t id) {
                ScratchScope elementFrame(strings);
                StrSpan elements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                const int32_t elementN = knownValueElements(id, elements);
                return elementN > 0 && admissionMemory.witnessValueKnownAtScope(memoryBlock,
                    witnesses.token(id), elements, elementN, scopeId);
            };
            // The rule of the named value
            // (D-1151): a known version of a
            // determining element names the value literally and an installed
            // uniqueness rule derives the witness equal to it
            // (`AdmissionMemory::witnessValueNamedByUniqueness`). Records the
            // choice in `namedValueChoices`.
            const auto witnessIsNamedValue = [&](int32_t id) {
                ScratchScope elementFrame(strings);
                StrSpan elements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                const int32_t elementN = knownValueElements(id, elements);
                if (elementN == 0) return false;
                NamedValueDerivation derivation;
                StrSpan premises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                NameId premiseScopes[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                if (!admissionMemory.witnessValueNamedByUniqueness(memoryBlock, witnesses.token(id), elements,
                        elementN, scopeId, strings, derivation, premises, premiseScopes))
                    return false;
                namedValueChoices[id] = NamedValueChoice{ derivation.element, derivation.knownId,
                    derivation.ruleRecord };
                return true;
            };
            // Disable code 9 (D-1042): the
            // delivery answers a demand of a scope above, whose unfolding of
            // this source is complete there. The admission's top `top` is a
            // top-level slot with no admitted slot below it
            // (`TemporaryWitnessStore::admittedBelow`); a strict ancestor holds its source's completed
            // receipt of its kind with the standing bit (the cheap first
            // test); and every element of slot `id` that a route admits is
            // admitted through a key owned at a strict ancestor that holds
            // that receipt (`AdmissionMemory::admittingKeyOwner`). A key owned
            // here, or a route-3 key whose instruction this scope would
            // continue because the induction hypothesis shot on the path
            // (D-572), keeps the unfolding.
            const auto probeSlotElement = [&](int32_t id, int32_t j, int32_t top, StrSpan variable,
                                               StrSpan& outCandidate, StrSpan& outMarker,
                                               StrSpan* outLinked, int32_t& outLinkedN,
                                               WitnessAdmissionMetrics& outMetrics,
                                               DoubleMarkerHit& outHit) -> int {
                outCandidate = StrSpan(substitute(definitions.elemAt(varIdOfSlot[id], j)));
                if (!namesArgument(outCandidate, variable)) return 0;
                outMarker = StrSpan(gl::DefinitionExpansion::makeMarkedExprScratch(
                    strings, outCandidate, variable));
                outLinkedN = linkedArguments(id, j, top, outLinked);
                outMetrics = admissionMetrics(id, outCandidate);
                return probeRoute(id, outCandidate, variable, outMarker, outMetrics,
                    &outHit, outLinked, outLinkedN);
            };
            const auto answersCompletedDemandAbove = [&](int32_t id, int32_t top) {
                if (forceDeep || witnesses.slot(top).parent != 0) return false;
                // A slot below the top that has its name already (a passed
                // integration trial promoted with its names, or an admission
                // through a key of this scope that brought the top along) is
                // being published here: the delivery is unfolded at this
                // scope, and its top is not refused.
                if (witnesses.admittedBelow(top)) return false;
                const StrSpan source = witnesses.source(top);
                assert(!temporary(source) && "disintegrateExpr2: a top-level source names no temporary witness");
                const int32_t kind = kindBit(top);
                if (!rejectedSources.completedAtStrictAncestor(memoryBlock, source, scopeId, kind)) return false;
                RT_SCOPE_HERE("ADMIT_DEMAND_OWNERS");
                const int32_t varId = varIdOfSlot[id];
                const StrSpan variable = witnesses.slot(id).permanentId != 0
                    ? witnesses.permanent(id) : witnesses.token(id);
                bool answered = false;
                for (int32_t j = 0; j < definitions.elemCount(varId); ++j) {
                    ScratchScope probeFrame(strings);
                    StrSpan candidate, marker, linked[kMaxLinked];
                    int32_t linkedN = 0;
                    WitnessAdmissionMetrics metrics;
                    DoubleMarkerHit hit;
                    const int route = probeSlotElement(id, j, top, variable, candidate, marker,
                        linked, linkedN, metrics, hit);
                    if (route == 0) continue;
                    InstructionRoutesGate instructions = instructionGate;
                    instructions.linked = linked;
                    instructions.linkedCount = linkedN;
                    const NameId owner = admissionMemory.admittingKeyOwner(memoryBlock, route, inductionGates,
                        candidate, variable, marker, validityName, &metrics, hit, instructions);
                    if (owner == scopeId) return false;
                    assert(memoryBlock.nameMap.isStrictAncestor(owner, scopeId)
                        && "disintegrateExpr2: a key that admits here is owned here or above");
                    if (route == 3 && admissionMemory.hypothesisShotOnPath(memoryBlock, scopeId, owner)) return false;
                    if (!rejectedSources.completedAndStandingAt(memoryBlock, source, owner, kind)) return false;
                    answered = true;
                }
                assert(answered && "disintegrateExpr2: the slot being admitted has a route");
                return answered;
            };
            // Refuses a top-level slot with `code` (8 a named value, 9 an
            // unfolding complete above) and its subtree with code 4: nothing
            // below an unadmitted slot is admitted.
            const auto refuseWithSubtree = [&](int32_t top, uint8_t code) {
                disabled[top] = code;
                blocked[top] = 0;
                for (int32_t d = top + 1; d < witnesses.slot(top).subtreeEnd; ++d) {
                    assert(witnesses.slot(d).permanentId == 0
                        && "disintegrateExpr2: a slot below an unadmitted slot is unadmitted");
                    if (!disabled[d]) disabled[d] = 4;
                    blocked[d] = 0;
                }
            };
            const auto admitSlot = [&](int32_t id) {
                const TemporaryWitnessSlot value = witnesses.slot(id);
                const int32_t varId = varIdOfSlot[id];
                const int32_t top = admissionTop(id);
                for (int32_t j = 0; j < definitions.elemCount(varId); ++j) {
                    ScratchScope probeFrame(strings);
                    const StrSpan variable = value.permanentId != 0
                        ? witnesses.permanent(id) : witnesses.token(id);
                    StrSpan candidate, marker, linked[kMaxLinked];
                    int32_t linkedN = 0;
                    WitnessAdmissionMetrics metrics;
                    DoubleMarkerHit doubleHit;
                    const int route = probeSlotElement(id, j, top, variable, candidate, marker,
                        linked, linkedN, metrics, doubleHit);
                    if (route == 0) continue;
                    if (!enclosingAdmitted(id, route, marker, linked, linkedN)) return 2;
                    // The known witness value check runs on the algebra routes:
                    // the admission map (route 1, D-680; a refusal skips its
                    // admission commit) and, with one name per value, the
                    // single-input operator gate (route 2), which records
                    // nothing after the mint (D-1020).
                    const bool knownValueRoute = route == 1 || route == 2;
                    if (knownValueRoute && knownWitnessValue(id)) {
                        refuseWithSubtree(id, 8);
                        return 0;
                    }
                    if (answersCompletedDemandAbove(id, top)) {
                        refuseWithSubtree(top, 9);
                        return 0;
                    }
                    // The witness is the named value
                    // (D-1151): where the
                    // check above answered no, a known version of a
                    // determining element names the value and an installed
                    // uniqueness rule derives the witness equal to it. The
                    // slot is refused as a named value (code 8, no admission
                    // commit) and draws a permanent name as a mint does: the
                    // publication pass writes the witness's expansion with it,
                    // which only the history keeps, and the derivation and the
                    // other elements for the value follow that pass.
                    if (knownValueRoute && witnessIsNamedValue(id)) {
                        assert(top == id && "disintegrateExpr2: a named value's witness is a top-level slot");
                        refuseWithSubtree(id, 8);
                        namedValueSlots[id] = 1;
                        namedValueNameSet.mint(witnesses.materialize(id, memoryBlock.level, memoryBlock.startInt));
                        return 0;
                    }
                    selectWitness(id);
                    const ScratchString permanentCandidate = substitute(definitions.elemAt(varId, j));
                    const ScratchString permanentMarker = gl::DefinitionExpansion::makeMarkedExprScratch(strings,
                        StrSpan(permanentCandidate), witnesses.permanent(id));
                    if (route == 1) {
                        InductionScopeSink opened;
                        opened.hypothesisDemands = &out.hypothesisDemands;
                        const bool accepted = [&] {
                            RT_SCOPE_HERE("ADMIT_ACCEPT");
                            return admissionMemory.isAdmittedIncludingAncestorsNoDrain(memoryBlock,
                                StrSpan(permanentCandidate), witnesses.permanent(id),
                                StrSpan(permanentMarker), validityName, &metrics, true,
                                originalAdmitsInduction, &opened, expr);
                        }();
                        assert(accepted);
                        for (int32_t s = 0; s < opened.count; ++s) addInductionPass(top, opened.scopes[s], id);
                    } else if (route == 3) {
                        InductionScopeSink opened;
                        const bool accepted = [&] {
                            RT_SCOPE_HERE("ADMIT_ACCEPT");
                            return admissionMemory.isAdmittedIntegrationNoDrain(memoryBlock,
                                StrSpan(permanentCandidate), witnesses.permanent(id),
                                StrSpan(permanentMarker), validityName, true, 0, linked, linkedN, &expr, &opened);
                        }();
                        assert(accepted);
                        if (!opened.publishedHere)
                            for (int32_t s = 0; s < opened.count; ++s) addInductionPass(top, opened.scopes[s], id);
                    } else if (route == 5 && (doubleHit.key == memoryBlock.inductionDoubleKey
                            || doubleHit.key == memoryBlock.inductionProductKey)) {
                        assert(doubleHit.key != 0 && "disintegrateExpr2: a route-5 admission names its key");
                        addInductionPass(top, openStrongInductionScope(StrSpan(permanentCandidate), doubleHit), id);
                    } else if (route == 7) {
                        admissionMemory.recordSizeMarker(memoryBlock, witnesses.permanent(id));
                    }
                    return 1;
                }
                return 0;
            };
            {
                RT_SCOPE_HERE("ADMIT_SLOTS");
                for (int32_t k = 0; k < count; ++k) {
                    const int32_t id = visit[k];
                    if (disabled[id]) continue;
                    blocked[id] = admitSlot(id) == 2 ? 1 : 0;
                }
            }
            const auto retryBlocked = [&]() {
                bool admitted = false;
                bool progress = true;
                while (progress) {
                    progress = false;
                    for (int32_t k = 0; k < count; ++k) {
                        const int32_t id = visit[k];
                        if (!blocked[id]) continue;
                        const int result = admitSlot(id);
                        blocked[id] = result == 2 ? 1 : 0;
                        if (result == 1) progress = admitted = true;
                    }
                }
                return admitted;
            };
            {
                RT_SCOPE_HERE("ADMIT_GROW");
                const auto isPerm = [&](int32_t s) { return witnesses.slot(s).permanentId != 0; };
                const auto selectPerm = [&](int32_t s) { selectWitness(s); };
                bool grew;
                do {
                    grew = selectCounterexamples();
                    if (retryBlocked()) grew = true;
                    if (cascadeStatements(selectedStatements, isPerm, selectPerm)) grew = true;
                } while (grew);
            }
        }
    }

    for (int32_t p = 0; p < inductionPasses.size(); ++p) {
        const int32_t inner = inductionPasses[p].slot;
        for (int32_t q = 0; q < p; ++q) {
            const int32_t outer = inductionPasses[q].slot;
            if (inner == outer) break;
            assert(!(outer > inner && outer < witnesses.slot(inner).subtreeEnd)
                && "disintegrateExpr2: an earlier induction pass top lies inside a later one");
            if (inner > outer && inner < witnesses.slot(outer).subtreeEnd) {
                InductionPass merged = inductionPasses[p];
                merged.slot = outer;
                inductionPasses.setAt(p, merged);
                break;
            }
        }
    }
    if (inductionPasses.size() != 0) {
        inductionSlots = allocScratchArray<uint8_t>(arena, count + 1, true);
        for (int32_t p = 0; p < inductionPasses.size(); ++p) inductionSlots[inductionPasses[p].slot] = 1;
    }
    uint8_t* ownScopeSlots = trialSlots;
    if (inductionSlots != nullptr) {
        ownScopeSlots = allocScratchArray<uint8_t>(arena, count + 1);
        for (int32_t s = 0; s <= count; ++s)
            ownScopeSlots[s] = static_cast<uint8_t>(
                (trialSlots != nullptr && trialSlots[s] != 0) || inductionSlots[s] != 0 ? 1 : 0);
        for (int32_t s = 1; s <= count; ++s) {
            if (!ownScopeSlots[s]) continue;
            for (int32_t t = s + 1; t < witnesses.slot(s).subtreeEnd; ++t)
                assert(!ownScopeSlots[t]
                    && "disintegrateExpr2: an own-scope slot lies inside another one's subtree");
        }
    }
    bool anyAdmitted = false;
    for (int32_t id = 1; id <= count; ++id) {
        if (witnesses.slot(id).permanentId != 0) {
            anyAdmitted = true;
            break;
        }
    }
    bool anyNamedValue = false;
    if (namedValueSlots != nullptr) {
        for (int32_t id = 1; id <= count; ++id) {
            if (namedValueSlots[id] != 0) {
                anyNamedValue = true;
                break;
            }
        }
    }
    if (!anyAdmitted && !anyNamedValue && hitMemo != nullptr
        && hitMemo->templates[hitTemplateIndex].rootIsSingleWitnessExistence) {
        assert(ownScopeSlots == nullptr && promotions.size() == 0
            && trials.size() == 0 && inductionPasses.size() == 0
            && "disintegrateExpr2NoDrain: unadmitted root single-witness existence cannot open subscopes");
        out.statements.append(expr, validityName);
    } else {
        ensureInstructionPrepared();
        CollectedArena published(&arena);
        witnesses.publishing = true;
        witnesses.nextSlot = 1;
        witnesses.setPublicationFilter(ownScopeSlots, 0);
        {
            RT_SCOPE_HERE("DISINT_PUBLISH");
            disintegrateExprCore2(StrSpan(prefixed), instruction, memoryBlock, iteration,
                published, definitions, validityName, trackHistoryLocal,
                allowOrDisintegration, orSeedLevels, orSeedLevelCount, allowOrProbe,
                StrSpan(), &witnesses, integrationPremise, conjecturePremise, recursionHead);
        }
        assert(witnesses.nextSlot == count + 1);
        ColdHashSet<BytesKeyStore> parentProducts(&arena, &dirty);
        ColdHashSet<BytesKeyStore> parentRules(&arena, &dirty);
        const bool trackParentProducts = ownScopeSlots != nullptr || promotions.size() != 0;
        const bool trackParentRules = promotions.size() != 0;
        emitPublishedToOut(published, validityName, true, nullptr, [](StrSpan) {},
            [&](StrSpan text) { if (trackParentProducts) parentProducts.mint(text); },
            [&](StrSpan rule) { if (trackParentRules) parentRules.mint(rule); });
        // The witnesses that are a named value
        // (D-1151). The publication pass wrote
        // the expansion of each with its permanent name W and the disintegration
        // of every element with W, which the history alone keeps. Here the
        // equality of W and the value V is derived through the uniqueness rule
        // (`implication`: the rule, then its premise instances in the join's
        // citation order, by text and then scope), and every other element that
        // names W is rewritten to V (`equality1`: the element with W, then the
        // equality) and deposited at the unfolding's scope. A typing of W is not
        // deposited: the typing of V is known.
        for (int32_t id = 1; namedValueSlots != nullptr && id <= count; ++id) {
            if (namedValueSlots[id] == 0) continue;
            RT_SCOPE_HERE("DISINT_NAMED_VALUE");
            ScratchScope namedFrame(strings);
            const StrSpan permanent = witnesses.permanent(id);
            const ScratchString witnessName = ScratchString::copyFrom(strings, permanent.ptr, permanent.len);
            const StrSpan witness(witnessName);
            const int32_t varId = varIdOfSlot[id];
            const int32_t elementN = definitions.elemCount(varId);
            StrSpan elements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            for (int32_t j = 0; j < elementN; ++j) elements[j] = StrSpan(substitute(definitions.elemAt(varId, j)));
            NamedValueDerivation derivation;
            StrSpan premises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            NameId premiseScopes[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            const bool derived = admissionMemory.witnessValueNamedByUniqueness(memoryBlock, witness, elements,
                elementN, scopeId, strings, derivation, premises, premiseScopes);
            assert(derived && derivation.element == namedValueChoices[id].element
                && derivation.knownId == namedValueChoices[id].knownId
                && derivation.ruleRecord == namedValueChoices[id].ruleRecord
                && "disintegrateExpr2: the derivation of a named value repeats its admission's choice");
            (void)derived;
            const StrSpan knownView = memoryBlock.nameMap.decodeView(derivation.knownId);
            const ScratchString known = ScratchString::copyFrom(strings, knownView.ptr, knownView.len);
            StrSpan knownArgs[ExecutionParameters::MAX_ARITY];
            const int32_t knownN = getArgsSpans(StrSpan(known), knownArgs, ExecutionParameters::MAX_ARITY);
            assert(derivation.position >= 0 && derivation.position < knownN);
            (void)knownN;
            const StrSpan value = knownArgs[derivation.position];
            const StrSpan equalityParts[5] = { StrSpan("(=[", 3), witness, StrSpan(",", 1), value, StrSpan("])", 2) };
            const ScratchString equality = concatScratch(strings, equalityParts, 5);
            if (parameters.trackHistory && trackHistoryLocal) {
                assert(1 + derivation.premiseN <= ExecutionParameters::kMaxOriginDeps
                    && "disintegrateExpr2: a named value's derivation fits an origin record");
                const StrSpan ruleView = memoryBlock.ruleInterner.decodeView(derivation.ruleId);
                const ScratchString rule = ScratchString::copyFrom(strings, ruleView.ptr, ruleView.len);
                const StrSpan ruleScopeView = memoryBlock.nameMap.decodeView(derivation.ruleScope);
                const ScratchString ruleScope = ScratchString::copyFrom(strings, ruleScopeView.ptr, ruleScopeView.len);
                OriginDep dependencies[ExecutionParameters::kMaxOriginDeps];
                dependencies[0] = OriginDep{ StrSpan(rule), StrSpan(ruleScope) };
                for (int32_t p = 0; p < derivation.premiseN; ++p) {
                    const StrSpan scopeView = memoryBlock.nameMap.decodeView(premiseScopes[p]);
                    dependencies[1 + p] = OriginDep{ premises[p],
                        StrSpan(ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len)) };
                }
                std::sort(dependencies + 1, dependencies + 1 + derivation.premiseN,
                    [](const OriginDep& a, const OriginDep& b) {
                        const int expression = compareSpans(a.original, b.original);
                        return expression != 0 ? expression < 0 : compareSpans(a.validity, b.validity) < 0;
                    });
                emitDisintOrigin(memoryBlock, StrSpan(equality), validityName, OriginTag::implication,
                    dependencies, 1 + derivation.premiseN, trackHistoryLocal, true, true);
            }
            for (int32_t j = 0; j < elementN; ++j) {
                if (j == derivation.element || !namesArgument(elements[j], witness)) continue;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                if (getArgsSpans(elements[j], args, ExecutionParameters::MAX_ARITY) == 2
                    && equalSpans(extractExpressionSpan(elements[j]), StrSpan("in", 2))
                    && equalSpans(args[0], witness))
                    continue;
                const StrReplacement named{ witness, value };
                const ScratchString rewritten = replaceKeysScratch(strings, elements[j], &named, 1);
                const OriginDep dependencies[2] = { { elements[j], validityName }, { StrSpan(equality), validityName } };
                emitDisintOrigin(memoryBlock, StrSpan(rewritten), validityName, OriginTag::equality1,
                    dependencies, 2, trackHistoryLocal, true, true);
                out.statements.append(StrSpan(rewritten), validityName);
            }
        }
        {
            assert((scopeId != 0 || equalSpans(validityName, StrSpan("main", 4)))
                && "disintegrateExpr2NoDrain: non-main validity scope must already be interned");
            const NameId pubScopeId = scopeId != 0 ? scopeId : memoryBlock.nameMap.encode(validityName);
            for (int32_t id = 1; id <= count; ++id) {
                if (witnesses.slot(id).permanentId == 0) continue;
                bool inOwnSubtree = false;
                if (ownScopeSlots != nullptr) {
                    for (int32_t anc = id; anc != 0; anc = witnesses.slot(anc).parent) {
                        if (ownScopeSlots[anc]) { inOwnSubtree = true; break; }
                    }
                }
                if (!inOwnSubtree) {
                    recordWitnessOriginScope(memoryBlock, witnesses.permanent(id), pubScopeId);
                }
            }
        }
        recordForcedSuccessorDemands(memoryBlock, validityName, witnesses, definitions,
            varIdOfSlot, count, ownScopeSlots, arena, strings, out);
        const auto nestedOwnScope = [&](int32_t top) {
            if (inductionSlots == nullptr || inductionSlots[top]) return false;
            for (int32_t s = top + 1; s < witnesses.slot(top).subtreeEnd; ++s)
                if (inductionSlots[s]) return true;
            return false;
        };
        const auto trialEntryRecordedIn = [&](const IntegrationTrialRec& record, int32_t exprOffset,
                                              ColdHashSet<BytesKeyStore>& products, ColdHashSet<BytesKeyStore>& rules,
                                              ColdHashSet<BytesKeyStore>* extraProducts = nullptr,
                                              ColdHashSet<BytesKeyStore>* extraRules = nullptr) {
            const int64_t* entry = memoryBlock.lbMemory.integrationTrialContents.find(
                packInt32Pair(record.trialScope, record.witnessCount + exprOffset));
            assert(entry != nullptr && "disintegrateExpr2: a passed trial's expression list is complete");
            const int32_t kind = static_cast<int32_t>(static_cast<uint64_t>(*entry) >> 32);
            const StrSpan text = memoryBlock.nameMap.decodeView(static_cast<NameId>(static_cast<uint32_t>(*entry)));
            if (kind == kIntegrationTrialStatement)
                return products.lookup(text) != 0 || (extraProducts != nullptr && extraProducts->lookup(text) != 0);
            return kind == kIntegrationTrialRule
                && (rules.lookup(text) != 0 || (extraRules != nullptr && extraRules->lookup(text) != 0));
        };
        for (int32_t p = 0; p < promotions.size(); ++p) {
            if (inductionSlots != nullptr && inductionSlots[promotions[p].slot]) continue;
            if (nestedOwnScope(promotions[p].slot)) continue;
            const IntegrationTrialRec record = promotions[p].record;
            for (int32_t i = 0; i < record.expressionCount; ++i) {
                assert(trialEntryRecordedIn(record, i, parentProducts, parentRules)
                    && "disintegrateExpr2: a promoted trial publishes its recorded expressions at the parent");
            }
        }
        int32_t* nestedFoundStart = nullptr;
        uint8_t* nestedFound = nullptr;
        if (promotions.size() != 0) {
            nestedFoundStart = allocScratchArray<int32_t>(arena, promotions.size());
            int32_t nestedTotal = 0;
            for (int32_t p = 0; p < promotions.size(); ++p) {
                nestedFoundStart[p] = nestedOwnScope(promotions[p].slot) ? nestedTotal : -1;
                if (nestedFoundStart[p] >= 0) nestedTotal += promotions[p].record.expressionCount;
            }
            nestedFound = allocScratchArray<uint8_t>(arena, nestedTotal + 1, true);
            for (int32_t p = 0; p < promotions.size(); ++p) {
                if (nestedFoundStart[p] < 0) continue;
                const IntegrationTrialRec record = promotions[p].record;
                for (int32_t k = 0; k < record.expressionCount; ++k) {
                    if (trialEntryRecordedIn(record, k, parentProducts, parentRules))
                        nestedFound[nestedFoundStart[p] + k] = 1;
                }
            }
        }
        const auto publishSubscopePass = [&](NameId targetScope, int32_t topSlot, const uint8_t* passExclusions,
                                             bool allowOr, bool allowProbe, bool isIntPremise, bool isConjPremise,
                                             auto&& onAllKey, auto&& onEmittedStmt, auto&& onEmittedRule) {
            assert(!recursionHead && "disintegrateExpr2: forced induction head never opens trials or induction passes");
            canonicalizer.initializeCanonicalScope(memoryBlock, targetScope);
            const StrSpan view = memoryBlock.nameMap.decodeView(targetScope);
            const ScratchString validityCopy = ScratchString::copyFrom(strings, view.ptr, view.len);
            const StrSpan targetValidity(validityCopy);
            const OriginDep zoom[1] = { { expr, validityName } };
            emitDisintOrigin(memoryBlock, expr, targetValidity, OriginTag::zoomIn, zoom, 1,
                trackHistoryLocal, false, true);
            CollectedArena scopePublished(&arena);
            witnesses.nextSlot = 1;
            witnesses.setPublicationFilter(ownScopeSlots, topSlot);
            if (passExclusions != nullptr) witnesses.setPassExclusions(passExclusions);
            disintegrateExprCore2(StrSpan(prefixed), instruction, memoryBlock, iteration,
                scopePublished, definitions, targetValidity, trackHistoryLocal,
                allowOr, orSeedLevels, orSeedLevelCount, allowProbe, StrSpan(), &witnesses,
                isIntPremise, isConjPremise, /*recursionHead=*/false);
            if (passExclusions != nullptr) witnesses.setPassExclusions(nullptr);
            assert(witnesses.nextSlot == count + 1);
            emitPublishedToOut(scopePublished, targetValidity, false, &parentProducts,
                onAllKey, onEmittedStmt, onEmittedRule);
        };
        for (int32_t t = 0; t < trials.size(); ++t) {
            PendingTrial trial = trials[t];
            ScratchScope trialFrame(strings);
            const int32_t trialEnd = witnesses.slot(trial.slot).subtreeEnd;
            NameId trialScope = 0;
            {
                ScratchScope partsScope(arena);
                StrSpan* parts = allocScratchArray<StrSpan>(arena, 2 * (trialEnd - trial.slot));
                int32_t partN = 0;
                parts[partN++] = StrSpan(ScopeSyntax::kIntegrationTrialScopePrefix,
                    static_cast<int32_t>(sizeof(ScopeSyntax::kIntegrationTrialScopePrefix) - 1));
                for (int32_t s = trial.slot; s < trialEnd; ++s) {
                    if (witnesses.slot(s).permanentId == 0) continue;
                    if (partN > 1) parts[partN++] = StrSpan("_", 1);
                    parts[partN++] = witnesses.permanent(s);
                }
                assert(partN > 1 && "disintegrateExpr2: a trial scope names the witnesses minted for it");
                const ScratchString payload = concatScratch(strings, parts, partN);
                const int32_t namesBefore = memoryBlock.nameMap.nameCount();
                trialScope = memoryBlock.nameMap.encodePush(scopeId, StrSpan(payload));
                assert(memoryBlock.nameMap.nameCount() != namesBefore
                    && "disintegrateExpr2: fresh witnesses name a fresh trial scope");
            }
            auto& contents = memoryBlock.lbMemory.integrationTrialContents;
            assert(contents.find(packInt32Pair(trialScope, 0)) == nullptr
                && "disintegrateExpr2: a fresh trial scope lists nothing yet");
            int32_t listed = 0;
            for (int32_t s = trial.slot; s < trialEnd; ++s)
                if (witnesses.slot(s).permanentId != 0) {
                    contents.insert(packInt32Pair(trialScope, listed++),
                        packInt32Pair(s - trial.slot, memoryBlock.nameMap.encode(witnesses.permanent(s))));
                    recordWitnessOriginScope(memoryBlock, witnesses.permanent(s), trialScope);
                }
            trial.record.witnessCount = listed;
            publishSubscopePass(trialScope, trial.slot, nullptr, false, false, false, false,
                [](StrSpan) {},
                [&](StrSpan text) {
                    contents.insert(packInt32Pair(trialScope, listed++),
                        packInt32Pair(kIntegrationTrialStatement, memoryBlock.nameMap.encode(text)));
                },
                [&](StrSpan rule) {
                    contents.insert(packInt32Pair(trialScope, listed++),
                        packInt32Pair(kIntegrationTrialRule, memoryBlock.nameMap.encode(rule)));
                });
            trial.record.expressionCount = listed - trial.record.witnessCount;
            trial.record.trialScope = trialScope;
            assert(memoryBlock.lbMemory.integrationTrials.find(trial.key) == nullptr
                && "disintegrateExpr2: one trial per source and scope");
            memoryBlock.lbMemory.integrationTrials.insert(trial.key, trial.record);
        }
        uint8_t* passExcluded = inductionPasses.size() == 0 ? nullptr
            : allocScratchArray<uint8_t>(arena, count + 1);
        for (int32_t p = 0; p < inductionPasses.size(); ++p) {
            const InductionPass pass = inductionPasses[p];
            std::memset(passExcluded, 0, count + 1);
            for (int32_t q = 0; q < inductionPasses.size(); ++q) {
                const InductionPass other = inductionPasses[q];
                if (other.slot != pass.slot || other.caught == pass.caught) continue;
                for (int32_t s = other.caught; s < witnesses.slot(other.caught).subtreeEnd; ++s) passExcluded[s] = 1;
            }
            for (int32_t s = pass.caught; s != 0; s = witnesses.slot(s).parent) passExcluded[s] = 0;
            for (int32_t s = pass.caught; s < witnesses.slot(pass.caught).subtreeEnd; ++s) passExcluded[s] = 0;
            ScratchScope passFrame(strings);
            ColdHashSet<BytesKeyStore> passProducts(&arena, &dirty);
            ColdHashSet<BytesKeyStore> passRules(&arena, &dirty);
            publishSubscopePass(pass.scope, pass.slot, passExcluded,
                allowOrDisintegration, allowOrProbe, integrationPremise, conjecturePremise,
                [&](StrSpan text) { if (promotions.size() != 0) passProducts.mint(text); },
                [](StrSpan) {},
                [&](StrSpan rule) { if (promotions.size() != 0) passRules.mint(rule); });
            for (int32_t s = pass.slot; s < witnesses.slot(pass.slot).subtreeEnd; ++s) {
                if (witnesses.slot(s).permanentId != 0 && !passExcluded[s]) {
                    recordWitnessOriginScope(memoryBlock, witnesses.permanent(s), pass.scope);
                }
            }
            for (int32_t q = 0; q < promotions.size(); ++q) {
                if (promotions[q].slot != pass.slot) continue;
                const IntegrationTrialRec record = promotions[q].record;
                for (int32_t i = 0; i < record.expressionCount; ++i) {
                    assert(trialEntryRecordedIn(record, i, parentProducts, parentRules, &passProducts, &passRules)
                        && "disintegrateExpr2: a promoted trial publishes its recorded expressions in the scope it opened");
                }
            }
            for (int32_t q = 0; q < promotions.size(); ++q) {
                if (nestedFoundStart[q] < 0) continue;
                const int32_t top = promotions[q].slot;
                if (pass.slot <= top || pass.slot >= witnesses.slot(top).subtreeEnd) continue;
                const IntegrationTrialRec record = promotions[q].record;
                for (int32_t k = 0; k < record.expressionCount; ++k) {
                    if (!nestedFound[nestedFoundStart[q] + k]
                        && trialEntryRecordedIn(record, k, passProducts, passRules))
                        nestedFound[nestedFoundStart[q] + k] = 1;
                }
            }
        }
        for (int32_t p = 0; p < promotions.size(); ++p) {
            if (nestedFoundStart[p] < 0) continue;
            for (int32_t k = 0; k < promotions[p].record.expressionCount; ++k)
                assert(nestedFound[nestedFoundStart[p] + k]
                    && "disintegrateExpr2: a promoted trial publishes its recorded expressions at the parent or in the scopes its nested admissions opened");
        }
        witnesses.setPublicationFilter(nullptr, 0);
        recordRecursionHiddenWitnesses(memoryBlock, witnesses, count, namedValueSlots);
    }

    int levels[256];
    int32_t levelCount = 0;
    for (int32_t i = 0; i < orSeedLevelCount; ++i)
        if (orSeedLevels[i] >= 0) levelCount = insertLevelSorted(levels, levelCount, orSeedLevels[i], 256);
    const int32_t storedLevels = lookupStatementLevels(memoryBlock.intStatementLevelsMap,
        memoryBlock.nameMap, expr, validityName);
    if (storedLevels != 0)
        for (int32_t i = 0; i < memoryBlock.intStatementLevelsMap.runLen(storedLevels); ++i) {
            const int level = memoryBlock.intStatementLevelsMap.valueAt(storedLevels, i);
            if (level >= 0) levelCount = insertLevelSorted(levels, levelCount, level, 256);
        }

    // A batch that admits no witness (`compressor_mode` or
    // `ban_disintegration`: the admission pass above does not run) stores no
    // parked source: such a source could never complete, and every demand
    // would replay it again (D-661). Its keys
    // still meet the rendezvous below, which offers them to the demand-built
    // rules as before.
    const bool parksSources = !parameters.compressor_mode && !parameters.ban_disintegration;
    // Whether the statements of slot id's construction stand at this scope:
    // no slot on its enclosing path or in its subtree was published in an
    // own scope below (an int, induction or trial scope; `ownScopeSlots`).
    const auto standsHere = [&](int32_t id) {
        if (ownScopeAncestorSlot(witnesses, ownScopeSlots, id) != 0) return false;
        if (ownScopeSlots == nullptr) return true;
        for (int32_t s = id + 1; s < witnesses.slot(id).subtreeEnd; ++s)
            if (ownScopeSlots[s]) return false;
        return true;
    };
    // The completed-construction receipt of slot id's source at this scope: a
    // later delivery of the source finds the slot's kind completed (code 2)
    // and is not replayed again. Its standing bit says that the
    // construction's statements stand here, which a delivery below reads
    // before it refuses its own (code 9,
    // D-1042).
    const auto writeCompletedReceipt = [&](int32_t id) {
        ScratchScope receiptFrame(strings);
        const ScratchString source = substitute(witnesses.source(id));
        assert(!temporary(StrSpan(source)));
        const NameId scope = memoryBlock.nameMap.lookup(validityName);
        assert(scope != 0);
        const int64_t key = packOriginKey(rejectedSources.canonicalExistenceId(memoryBlock, StrSpan(source), scope), scope);
        const int32_t* old = memoryBlock.existenceReplays.find(key);
        const int32_t state = old ? *old : 0;
        const int32_t kind = kindBit(id);
        rejectedSources.writeExistenceState(memoryBlock, key,
            state | kind | (standsHere(id) ? kind << kReceiptStandingShift : 0));
    };
    // The keys slot id parks under, in constituent order: the marked form of
    // each constituent that names the slot's token and no other temporary
    // name, an operator fact for an algebra slot and any constituent but a
    // typing `in` for every other slot. `visit(j, key)` gets the
    // constituent's index and the key, valid inside the visit only.
    const auto forEachParkKey = [&](int32_t id, auto&& visit) {
        const bool algebra = witnesses.slot(id).kind == TemporaryWitnessKind::Algebra;
        const int32_t varId = varIdOfSlot[id];
        for (int32_t j = 0; j < definitions.elemCount(varId); ++j) {
            ScratchScope elementFrame(strings);
            const ScratchString candidate = substitute(definitions.elemAt(varId, j));
            // A shot head that names no witness (I-333) is published with the
            // witness but has no witness position a demand could mark: it is
            // no park key (D-793).
            if (!namesArgument(StrSpan(candidate), witnesses.token(id))) continue;
            const ScratchString key = gl::DefinitionExpansion::makeMarkedExprScratch(strings, StrSpan(candidate), witnesses.token(id));
            if (temporary(StrSpan(key))) continue;
            const StrSpan core = extractExpressionSpan(StrSpan(candidate));
            if (algebra) {
                if (!this->definitions.staticImage().isOperator(core)) continue;
            } else if (equalSpans(core, StrSpan("in", 2))) {
                continue;
            }
            visit(j, StrSpan(key));
        }
    };
    const auto ownScopeAncestor = [&](int32_t id) -> int32_t {
        return ownScopeAncestorSlot(witnesses, ownScopeSlots, id);
    };
    const auto slotIncludedInInductionPass = [&](int32_t p, int32_t id) -> bool {
        const InductionPass pass = inductionPasses[p];
        if (id >= pass.caught && id < witnesses.slot(pass.caught).subtreeEnd) return true;
        for (int32_t s = pass.caught; s != 0; s = witnesses.slot(s).parent)
            if (s == id) return true;
        for (int32_t q = 0; q < inductionPasses.size(); ++q) {
            const InductionPass other = inductionPasses[q];
            if (other.slot != pass.slot || other.caught == pass.caught) continue;
            if (id >= other.caught && id < witnesses.slot(other.caught).subtreeEnd) return false;
        }
        return true;
    };
    const auto forEachParkScope = [&](int32_t id, auto&& visit) {
        const int32_t owner = ownScopeAncestor(id);
        if (owner == 0) {
            visit(scopeId, validityName);
            return;
        }
        assert(inductionSlots != nullptr && inductionSlots[owner] != 0 && owner != id
            && "disintegrateExpr2: an active slot under ownScopeSlots belongs to a materialized induction pass");
        for (int32_t p = 0; p < inductionPasses.size(); ++p) {
            if (inductionPasses[p].slot != owner || !slotIncludedInInductionPass(p, id)) continue;
            bool seenScope = false;
            for (int32_t r = 0; r < p && !seenScope; ++r) {
                if (inductionPasses[r].slot == owner
                    && inductionPasses[r].scope == inductionPasses[p].scope
                    && slotIncludedInInductionPass(r, id)) {
                    seenScope = true;
                }
            }
            if (seenScope) continue;
            ScratchScope scopeFrame(strings);
            const ScratchString passValidity = copySpanScratch(strings, memoryBlock.nameMap.decodeView(inductionPasses[p].scope));
            visit(inductionPasses[p].scope, StrSpan(passValidity));
        }
    };
    {
        RT_SCOPE_HERE("DISINT_PARKS");
        StagedBlobBatch algParkBatch(&arena);
        StagedBlobBatch intParkBatch(&arena);
        for (int32_t id = 1; id <= count; ++id) {
            // A slot whose value a known statement names (code 8) or whose
            // construction is complete at a strict ancestor (code 9) completes
            // its source at this scope as an admitted witness does, and mints,
            // parks and records nothing else (D-680, D-804,
            // D-1042).
            if (disabled[id] == 8 || disabled[id] == 9) {
                writeCompletedReceipt(id);
                continue;
            }
            if (disabled[id]) continue;
            // A blocked slot's demand is present already; it waits for its
            // enclosing slots, whose own parks hold the source. In an
            // induction step block every instruction under its keys records
            // the refusal of that source (D-529 marks): the replay check
            // then does not wake an older park of the source under these
            // keys while the enclosing slots are not admitted, and an
            // instruction filed later wakes it (G-89, I-384). An algebra
            // slot's routes read no instruction and record nothing.
            if (blocked != nullptr && blocked[id]) {
                assert(witnesses.slot(id).permanentId == 0
                    && "disintegrateExpr2: a blocked slot is not published");
                if (parksSources && memoryBlock.recursionAuxyImplId != 0
                        && witnesses.slot(id).kind == TemporaryWitnessKind::Integration) {
                    ScratchScope blockedFrame(strings);
                    const ScratchString source = substitute(witnesses.source(admissionTop(id)));
                    assert(!temporary(StrSpan(source)));
                    forEachParkKey(id, [&](int32_t, StrSpan key) {
                        forEachParkScope(id, [&](NameId, StrSpan targetValidity) {
                            admissionMemory.markBlockedSlotRefusals(
                                memoryBlock, key, targetValidity, StrSpan(source));
                        });
                    });
                }
                continue;
            }
            ScratchScope sourceFrame(strings);
            const TemporaryWitnessSlot value = witnesses.slot(id);
            if (value.permanentId != 0) {
                writeCompletedReceipt(id);
                continue;
            }
            const int32_t root = admissionTop(id);
            const ScratchString source = substitute(witnesses.source(root));
            assert(!temporary(StrSpan(source)));
            const int32_t flags = kindBit(root) | (allowOrDisintegration ? 4 : 0)
                | (inheritedSource ? 8 : 0);
            forEachParkKey(id, [&](int32_t j, StrSpan key) {
                if (value.kind == TemporaryWitnessKind::Algebra) {
                    const int32_t parkKeyId = algebraParks.mint(StrSpan(key));
                    forEachParkScope(id, [&](NameId targetScope, StrSpan targetValidity) {
                        if (parksSources) {
                            assert((flags & ~15) == 0);
                            assert(!containsSpan(StrSpan(key), StrSpan("__gl_temporary_witness_", 23)));
                            const int32_t sourceId = memoryBlock.valueInterner.encode(StrSpan(source));
                            const int64_t parkPk = mintTemplateKey(memoryBlock.templateInterner,
                                memoryBlock.nameMap, StrSpan(key), targetValidity);
                            ScratchScope blobFrame(arena);
                            const StrSpan blob = encodeRejectedBlobToArena(arena, sourceId,
                                value.generation, flags, nullptr, 0, levels, levelCount, integrationDepth);
                            algParkBatch.append(parkPk, blob.ptr, blob.len);
                        }
                        algebraScopedParks.mint(packInt32Pair(parkKeyId, targetScope));
                    });
                } else {
                    const int32_t parkKeyId = integrationParks.mint(StrSpan(key));
                    // A slot an exception of I-268 leaves to its narrow routes
                    // keeps that route set on its park, so the replay check
                    // asks those routes alone, as the split does (D-726,
                    // D-887).
                    const int32_t parkFlags = flags
                        | ((narrowRoutes[id] & kNarrowDoubleMarker) != 0 ? kRejectedFlagDoubleMarkerOnly : 0)
                        | ((narrowRoutes[id] & kNarrowStepValue) != 0 ? kRejectedFlagStepValueOnly : 0);
                    // The instructions under the key that the witness-link gate
                    // refuses for this route through its linked arguments record
                    // the refusal, so the rendezvous below does not replay the
                    // source into them again (D-529); in a block that split
                    // identical goals by premise, so do the copies whose
                    // forbidden sets the source hits (D-579).
                    StrSpan linked[kMaxLinked];
                    const int32_t linkedN = parksSources ? linkedArguments(id, j, root, linked) : 0;
                    forEachParkScope(id, [&](NameId targetScope, StrSpan targetValidity) {
                        if (parksSources) {
                            assert(integrationDepth <= parameters.maxIntegrationDepth);
                            assert((parkFlags & ~(15 | kRejectedFlagDoubleMarkerOnly | kRejectedFlagStepValueOnly)) == 0);
                            assert(!containsSpan(StrSpan(key), StrSpan("__gl_temporary_witness_", 23)));
                            const int32_t sourceId = memoryBlock.valueInterner.encode(StrSpan(source));
                            const int64_t parkPk = mintTemplateKey(memoryBlock.templateInterner,
                                memoryBlock.nameMap, StrSpan(key), targetValidity);
                            ScratchScope blobFrame(arena);
                            const StrSpan blob = encodeRejectedBlobToArena(arena, sourceId,
                                value.generation, parkFlags, nullptr, 0, levels, levelCount, integrationDepth);
                            intParkBatch.append(parkPk, blob.ptr, blob.len);
                            if (linkedN > 0 || memoryBlock.premiseSplitFiled)
                                admissionMemory.markWitnessLinkRefusals(memoryBlock, StrSpan(key), targetValidity,
                                    linked, linkedN, StrSpan(source));
                        }
                        integrationScopedParks.mint(packInt32Pair(parkKeyId, targetScope));
                    });
                }
            });
        }
        if (!algParkBatch.empty()) {
            rejectedSources.flushRejectedBatch<false>(memoryBlock, nullptr, algParkBatch, arena);
            algParkBatch.clear();
        }
        if (!intParkBatch.empty()) {
            rejectedSources.flushRejectedBatch<true>(memoryBlock, nullptr, intParkBatch, arena);
            intParkBatch.clear();
        }
    }

    if (memoryBlock.startInt != savedStartInt)
        rejectedSources.retireCompletedExistences(memoryBlock, memoryBlock.nameMap.encode(validityName));

    // Whichever side arrives second completes the rendezvous, including a
    // demand already present in a descendant when an ancestor parks its source.
    if (!algebraParks.empty() || !integrationParks.empty()) {
        RT_SCOPE_HERE("DISINT_REVISIT_PARKS");
        ScopedExistenceIdCache parkCache(memoryBlock, arena, false, !memoryBlock.existenceReplays.empty());
        DirtyState revisitDirty = DirtyState::Clean;
        const bool dedupWakes = !memoryBlock.lbMemory.canonicalUses.deferWakes;
        ColdHashSet<BytesKeyStore> seenRevisitTexts(&arena, &revisitDirty);
        ColdHashSet<PodKeyStore<int64_t>> visitedAlg(&arena, &revisitDirty);
        ColdHashSet<PodKeyStore<int64_t>> visitedInt(&arena, &revisitDirty);
        const auto revisitParks = [&](const ColdHashSet<BytesKeyStore>& parks,
                                      const ColdHashSet<PodKeyStore<int64_t>>& scopedParks,
                                      bool integration,
                                      ColdHashSet<PodKeyStore<int64_t>>& visited) {
            for (int32_t i = 1; i <= scopedParks.count(); ++i) {
                const int64_t packed = scopedParks.keyAt(i);
                const int32_t parkKeyId = static_cast<int32_t>(static_cast<uint64_t>(packed) >> 32);
                const NameId targetScope = static_cast<NameId>(static_cast<uint32_t>(packed));
                const StrSpan parkKey = parks.keyAt(parkKeyId);
                ScratchScope targetScopeFrame(strings);
                const ScratchString targetValidity = copySpanScratch(strings, memoryBlock.nameMap.decodeView(targetScope));
                if (integration)
                    rejectedSourceReplay.revisitRejectedIntegration2(parkKey, memoryBlock, StrSpan(targetValidity));
                else
                    rejectedSourceReplay.revisitRejected2(parkKey, memoryBlock, StrSpan(targetValidity));
                if (dedupWakes) visited.mint(packInt32Pair(seenRevisitTexts.mint(parkKey), targetScope));
            }
        };
        revisitParks(algebraParks, algebraScopedParks, false, visitedAlg);
        revisitParks(integrationParks, integrationScopedParks, true, visitedInt);
        rejectedSourceReplay.wakeParkedExistencesAtExistingDemands(memoryBlock, algebraParks, integrationParks, true,
            dedupWakes ? &seenRevisitTexts : nullptr,
            dedupWakes ? &visitedAlg : nullptr,
            dedupWakes ? &visitedInt : nullptr);
    }

    ColdHashSet<BytesKeyStore> groups(&arena, &dirty);
    ColdHashSet<PodKeyStore<int32_t>> covered(&arena, &dirty);
    int32_t* groupOf = allocScratchArray<int32_t>(arena, count);
    // A slot below a witness whose value a known statement names (code 8) is
    // covered with it: the compound it belongs to holds for the named value
    // as a statement of the block
    // (D-1150).
    const auto belowNamedValue = [&](int32_t id) {
        for (int32_t above = witnesses.slot(id).parent; above != 0; above = witnesses.slot(above).parent)
            if (disabled[above] == 8) return true;
        return false;
    };
    for (int32_t id = 1; id <= count; ++id) {
        // Source identity groups the alternative constructions; outer temporary
        // identities still separate distinct enclosing expansions.
        groupOf[id - 1] = disabled[id] == 1 ? 0 : groups.mint(witnesses.source(id));
        if (groupOf[id - 1] != 0
            && (witnesses.slot(id).permanentId != 0 || disabled[id] == 2 || disabled[id] == 5
                || disabled[id] == 6 || disabled[id] == 8 || disabled[id] == 9
                || (disabled[id] == 4 && belowNamedValue(id))))
            covered.mint(groupOf[id - 1]);
    }
    const bool full = groups.count() == covered.count();
    if (!full) {
        for (int32_t id = 1; id <= count; ++id) {
            if (disabled[id] != 0 || narrowRoutes[id] || covered.contains(groupOf[id - 1])) continue;
            if (ownScopeAncestor(id) != 0) continue;
            const int32_t parent = witnesses.slot(id).parent;
            if (parent != 0 && !covered.contains(groupOf[parent - 1])) continue;
            ScratchScope relayFrame(strings);
            const ScratchString source = substitute(witnesses.source(admissionTop(id)));
            assert(!temporary(StrSpan(source)));
            out.relayCompacts.append(StrSpan(source), validityName);
        }
    }
    return full;
}

/// @brief Return whether @p bareVariable belongs to an equivalence class with more than one member at @p validityName.
/// @details Initializes the canonical scope on @p memoryBlock when @p validityName is registered, then walks peeked `EquivalenceClassView` records for @p validityName. When @p assertMultiMember is true and a class contains @p bareVariable, asserts `memberCount() > 1` before returning true.
/// @param memoryBlock       Owning resident block.
/// @param bareVariable      Bare variable name without `u_` prefix.
/// @param validityName      Target scope name.
/// @param assertMultiMember When true, assert that any matching class has more than one member.
/// @return True iff a multi-member equivalence class at @p validityName contains @p bareVariable.
/// @invariant Mints nothing into `memoryBlock.nameMap`.
bool DisintegrationProcessor::variableHasMultiMemberClass(Memory& memoryBlock, StrSpan bareVariable,
        StrSpan validityName, bool assertMultiMember) const {
    assert(bareVariable.len > 0 && !startsWithSpan(bareVariable, "u_", 2)
        && "variableHasMultiMemberClass: expected non-empty bare variable without u_ prefix");
    assert(validityName.len > 0 && "variableHasMultiMemberClass: validity scope must be non-empty");
    const NameId varId = memoryBlock.nameMap.lookup(bareVariable);
    const NameId scopeId = memoryBlock.nameMap.lookup(validityName);
    if (scopeId != 0) canonicalizer.initializeCanonicalScope(memoryBlock, scopeId);
    const int32_t bucketId = (scopeId == 0)
        ? 0 : memoryBlock.canonicalEquivalenceClassesMap.lookup(scopeId);
    if (bucketId == 0 || varId == 0) return false;
    ScratchArena& genArena = workerGenScratch();
    const int32_t classCount = memoryBlock.canonicalEquivalenceClassesMap.runLen(bucketId);
    for (int32_t ci = 0; ci < classCount; ++ci) {
        ScratchScope viewScope(genArena);
        int32_t byteLen = 0;
        const char* bytes = memoryBlock.canonicalEquivalenceClassesMap.peekRecordBytes(
            bucketId, ci, byteLen, genArena);
        const EquivalenceClassView view{ bytes, byteLen };
        if (!classHasMember(view, varId)) continue;
        assert((!assertMultiMember || view.memberCount() > 1)
            && "variableHasMultiMemberClass: equivalence class with target must exceed singleton");
        if (view.memberCount() > 1) return true;
    }
    return false;
}

/// @brief Deposit `(=[<variable>,<variable>_copy])` (with `u_` stripped) as a `variableCopy` equality statement.
/// @details Formats the variable-copy equality onto string scratch, strips leading `u_` prefixes, and records the statement through `StatementMemory::addExprToMemoryBlock` with `OriginTag::variableCopy`.
/// @param memoryBlock  Owning resident block.
/// @param variable     Copied variable token (with or without `u_` prefix).
/// @param validityName Target validity scope name.
/// @param levels       Sorted non-empty supporting level run.
/// @param levelCount   Number of entries in @p levels (positive).
/// @return Nothing.
/// @see IntegrationProcessor::checkNecessityForEquality.
void DisintegrationProcessor::depositVariableCopyEquality(Memory& memoryBlock, StrSpan variable,
        StrSpan validityName, const int* levels, int32_t levelCount) const {
    LogicalBlockWorkQueue workQueue;
    ActiveWorkQueueGuard workGuard(workQueue);
    depositVariableCopyEqualityNoDrain(memoryBlock, variable, validityName, levels, levelCount);
    statementMemory.drainWorkQueue(workQueue);
}

/// @brief Tier-2 inner twin of @ref depositVariableCopyEquality that queues the equality deposit onto `*activeWorkQueueSlot()`.
/// @details Formats `(=[<variable>,<variable>_copy])` (with `u_` stripped) and enqueues an `AddExpr` item into the active `LogicalBlockWorkQueue` rather than synchronously re-entering `StatementMemory::addExprToMemoryBlockNoDrain`.
/// @param memoryBlock  Owning resident block.
/// @param variable     Copied variable token (with or without `u_` prefix).
/// @param validityName Target validity scope name.
/// @param levels       Sorted non-empty supporting level run.
/// @param levelCount   Number of entries in @p levels (positive).
/// @return Nothing.
/// @invariant Requires non-null `activeWorkQueueSlot()` (asserted).
/// @see depositVariableCopyEquality, StatementMemory::drainWorkQueue.
void DisintegrationProcessor::depositVariableCopyEqualityNoDrain(Memory& memoryBlock, StrSpan variable,
        StrSpan validityName, const int* levels, int32_t levelCount) const {
    assert(variable.len > 0 && "depositVariableCopyEquality: variable must be non-empty");
    assert(validityName.len > 0 && "depositVariableCopyEquality: validity scope must be non-empty");
    assert(levels != nullptr && levelCount > 0 && "depositVariableCopyEquality: levels must be non-empty");
    ScratchArena& strArena = workerStringScratch();
    ScratchScope strScope(strArena);
    const ScratchString equalityExpr = concatScratch(strArena, {
        StrSpan("(=[", 3), variable, StrSpan(",", 1), variable, StrSpan("_copy])", 7)
    });
    const ScratchString finalExpr =
        gl::DefinitionExpansion::removeUPrefixScratch(strArena, StrSpan(equalityExpr));
    const TransientOrigin origin{ true, OriginTag::variableCopy, nullptr, 0 };
    LogicalBlockWorkQueue* wq = activeWorkQueueSlot();
    assert(wq != nullptr
        && "depositVariableCopyEqualityNoDrain: active work queue required");
    wq->pushAddExpr(&memoryBlock, StrSpan(finalExpr), -1, 0, levels, levelCount, origin, -1, -1,
        validityName, false);
}
}
