/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/disintegration_processor.hpp"
#include <utility>
namespace gl::tests {
struct DisintegrationProcessorFixture {
template<class Owner, class... Args> static decltype(auto) collectContrapositionProducts(Owner& target, Args&&... args) { return target.collectContrapositionProducts(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) collectContrapositionKeys(Owner& target, Args&&... args) { return target.collectContrapositionKeys(std::forward<Args>(args)...); }
static bool discoverResultsMatch(const CollectedArena& leftCollected,
    const NewVarStore& leftDefinitions, const WitnessMetaStore& leftWitnesses,
    const WorkInstruction& leftInstruction, const CollectedArena& rightCollected,
    const NewVarStore& rightDefinitions, const WitnessMetaStore& rightWitnesses,
    const WorkInstruction& rightInstruction) {
    const auto sameId = [](const ColdHashSet<BytesKeyStore>& left, int32_t leftId,
                           const ColdHashSet<BytesKeyStore>& right, int32_t rightId) {
        if ((leftId == 0) != (rightId == 0)) return false;
        return leftId == 0 || equalSpans(left.keyAt(leftId), right.keyAt(rightId));
    };
    const int32_t leftRecords = leftCollected.recs.size();
    const int32_t rightRecords = rightCollected.recs.size();
    int32_t l = 0, r = 0;
    while (true) {
        while (l < leftRecords && leftCollected.recs[l].kind == 0) ++l;
        while (r < rightRecords && rightCollected.recs[r].kind == 0) ++r;
        if (l == leftRecords || r == rightRecords) {
            if (l != leftRecords || r != rightRecords) return false;
            break;
        }
        const CollectedRec& a = leftCollected.recs[l];
        const CollectedRec& b = rightCollected.recs[r];
        if (a.kind != b.kind
            || !sameId(leftCollected.strings, a.keyId, rightCollected.strings, b.keyId)
            || !sameId(leftCollected.strings, a.aId, rightCollected.strings, b.aId)
            || !sameId(leftCollected.strings, a.bId, rightCollected.strings, b.bId))
            return false;
        ++l;
        ++r;
    }
    l = 0;
    r = 0;
    while (true) {
        while (l < leftRecords && leftCollected.firstRecOf(leftCollected.recs[l].keyId) != l) ++l;
        while (r < rightRecords && rightCollected.firstRecOf(rightCollected.recs[r].keyId) != r) ++r;
        if (l == leftRecords || r == rightRecords) {
            if (l != leftRecords || r != rightRecords) return false;
            break;
        }
        const StrSpan leftKey = leftCollected.strings.keyAt(leftCollected.recs[l].keyId);
        const StrSpan rightKey = rightCollected.strings.keyAt(rightCollected.recs[r].keyId);
        if (!equalSpans(leftKey, rightKey)
            || leftCollected.isOrSource(leftKey) != rightCollected.isOrSource(rightKey)
            || leftCollected.isUnconditionalOrdis(leftKey) != rightCollected.isUnconditionalOrdis(rightKey))
            return false;
        ++l;
        ++r;
    }
    if (leftDefinitions.varCount() != rightDefinitions.varCount()) return false;
    for (int32_t id = 1; id <= leftDefinitions.varCount(); ++id) {
        if (!equalSpans(leftDefinitions.varAt(id), rightDefinitions.varAt(id))
            || leftDefinitions.elemCount(id) != rightDefinitions.elemCount(id))
            return false;
        for (int32_t j = 0; j < leftDefinitions.elemCount(id); ++j)
            if (!equalSpans(leftDefinitions.elemAt(id, j), rightDefinitions.elemAt(id, j))) return false;
    }
    if (leftWitnesses.count() != rightWitnesses.count()
        || leftWitnesses.publishing != rightWitnesses.publishing
        || leftWitnesses.nextSlot != rightWitnesses.nextSlot
        || leftWitnesses.integrationDepth != rightWitnesses.integrationDepth
        || leftWitnesses.forceIntegration != rightWitnesses.forceIntegration
        || leftWitnesses.currentParentElement != rightWitnesses.currentParentElement
        || leftWitnesses.shotFrame != rightWitnesses.shotFrame
        || leftWitnesses.trialSlots != rightWitnesses.trialSlots
        || leftWitnesses.trialPass != rightWitnesses.trialPass
        || leftWitnesses.passExcluded != rightWitnesses.passExcluded)
        return false;
    for (int32_t id = 1; id <= leftWitnesses.count(); ++id) {
        const TemporaryWitnessSlot a = leftWitnesses.slot(id);
        const TemporaryWitnessSlot b = rightWitnesses.slot(id);
        if (a.kind != b.kind || a.generation != b.generation || a.parent != b.parent
            || a.structuralPosition != b.structuralPosition || a.subtreeEnd != b.subtreeEnd
            || a.integrationDepth != b.integrationDepth || a.parentElement != b.parentElement
            || (a.sourceId == 0) != (b.sourceId == 0) || (a.permanentId == 0) != (b.permanentId == 0)
            || !equalSpans(leftWitnesses.token(id), rightWitnesses.token(id)))
            return false;
        if (a.sourceId != 0 && !equalSpans(leftWitnesses.source(id), rightWitnesses.source(id))) return false;
        if (a.permanentId != 0 && !equalSpans(leftWitnesses.permanent(id), rightWitnesses.permanent(id)))
            return false;
    }
    return DisintegrationProcessor::instructionsEqual(leftInstruction, rightInstruction);
}
template<class... Args> static bool instructionsEqual(Args&&... args) { return DisintegrationProcessor::instructionsEqual(std::forward<Args>(args)...); }
template<class... Args> static void copyInstruction(Args&&... args) { DisintegrationProcessor::copyInstruction(std::forward<Args>(args)...); }
template<class... Args> static bool discoveryTemplateKey(Args&&... args) { return DisintegrationProcessor::discoveryTemplateKey(std::forward<Args>(args)...); }
template<class... Args> static bool compileDiscoveryTemplateText(Args&&... args) { return DisintegrationProcessor::compileDiscoveryTemplateText(std::forward<Args>(args)...); }
template<class... Args> static bool discoveryTemplateFits(Args&&... args) { return DisintegrationProcessor::discoveryTemplateFits(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) lookupUsableDiscoveryTemplate(const Owner& target, Args&&... args) { return target.lookupUsableDiscoveryTemplate(std::forward<Args>(args)...); }
template<class... Args> static bool admissionWitnessNameLess(Args&&... args) { return DisintegrationProcessor::admissionWitnessNameLess(std::forward<Args>(args)...); }
template<class Owner, class... Args> static bool tryFastPathPositiveImplication(Owner& target, Args&&... args) { return target.tryFastPathPositiveImplication(std::forward<Args>(args)...); }
template<class... Args> static void instantiateDiscoveryTemplate(Args&&... args) { DisintegrationProcessor::instantiateDiscoveryTemplate(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) buildDiscoveryTemplate(Owner& target, Args&&... args) { return target.buildDiscoveryTemplate(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) discoverThroughTemplates(Owner& target, Args&&... args) { return target.discoverThroughTemplates(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) disintegrateExprCore2(Owner& target, Args&&... args) { return target.disintegrateExprCore2(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) disintegrateExprCoreView(Owner& target, Args&&... args) { return target.disintegrateExprCoreView(std::forward<Args>(args)...); }
template<class Owner> static int maxOriginsCap(const Owner& target) { return target.maxOriginsCap(); }
template<class Owner, class... Args> static decltype(auto) emitDisintOrigin(const Owner& target, Args&&... args) { return target.emitDisintOrigin(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) copySpanScratch(Args&&... args) { return DisintegrationProcessor::copySpanScratch(std::forward<Args>(args)...); }
template<class... Args> static void sortOriginDeps(Args&&... args) { DisintegrationProcessor::sortOriginDeps(std::forward<Args>(args)...); }
template<class... Args> static bool parseFlatGroundAtom(Args&&... args) { return DisintegrationProcessor::parseFlatGroundAtom(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) substitutePermanentWitnesses(Args&&... args) { return DisintegrationProcessor::substitutePermanentWitnesses(std::forward<Args>(args)...); }
template<class... Args> static void populateVarIdOfSlot(Args&&... args) { DisintegrationProcessor::populateVarIdOfSlot(std::forward<Args>(args)...); }
template<class... Args> static int32_t ownScopeAncestorSlot(Args&&... args) { return DisintegrationProcessor::ownScopeAncestorSlot(std::forward<Args>(args)...); }
template<class... Args> static bool instructionHasExistenceEntity(Args&&... args) { return DisintegrationProcessor::instructionHasExistenceEntity(std::forward<Args>(args)...); }
template<class... Args> static bool textNamesAnyTokenInSet(Args&&... args) { return DisintegrationProcessor::textNamesAnyTokenInSet(std::forward<Args>(args)...); }
template<class... Args> static void emitDisintPublishedFiltered(Args&&... args) { DisintegrationProcessor::emitDisintPublishedFiltered(std::forward<Args>(args)...); }
template<class... Args> static void walkUnadmittedAncestorChain(Args&&... args) { DisintegrationProcessor::walkUnadmittedAncestorChain(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) collectContrapositionWalk(const Owner& target, Args&&... args) { return target.collectContrapositionWalk(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) emitOrIntroductionRules(const Owner& target, Args&&... args) { return target.emitOrIntroductionRules(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) emitDisintExpansionOrigin(const Owner& target, Args&&... args) { return target.emitDisintExpansionOrigin(std::forward<Args>(args)...); }
template<class Owner, class... Args> static bool checkAndRecordSymmetricOr(Owner& target, Args&&... args) { return target.checkAndRecordSymmetricOr(std::forward<Args>(args)...); }
template<class Owner, class... Args> static bool tryFastPathDisint(Owner& target, Args&&... args) { return target.tryFastPathDisint(std::forward<Args>(args)...); }
template<class Owner, class... Args> static bool publishWitnessFreeDisint(Owner& target, Args&&... args) { return target.publishWitnessFreeDisint(std::forward<Args>(args)...); }
template<class Owner, class... Args> static void runDisintDiscoverPass(Owner& target, Args&&... args) { target.runDisintDiscoverPass(std::forward<Args>(args)...); }
template<class Owner, class... Args> static void recordPublishedWitnessOriginScopes(const Owner& target, Args&&... args) { target.recordPublishedWitnessOriginScopes(std::forward<Args>(args)...); }
};
}
