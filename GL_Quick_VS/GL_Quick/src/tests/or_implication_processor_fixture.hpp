/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/or_implication_processor.hpp"
#include <utility>
namespace gl::tests {
struct OrImplicationProcessorFixture {
static int32_t bindOrCanonicalView(OrImplicationProcessor& target, Memory& mb, OrImplicationMatchIndex& index, OrViewIdentity identity, NameId originalId) { return target.bindOrCanonicalView(mb, index, identity, originalId); }
template<class Owner, class... Args> static decltype(auto) bindOrSourceViews(Owner& target, Args&&... args) { return target.bindOrSourceViews(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) buildOrClassDirectory(Owner& target, Args&&... args) { return target.buildOrClassDirectory(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) ensureOrCanonicalCache(Owner& target, Args&&... args) { return target.ensureOrCanonicalCache(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) evaluateOrImplication(Owner& target, Args&&... args) { return target.evaluateOrImplication(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) materializeOrImplication(Owner& target, Args&&... args) { return target.materializeOrImplication(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) prepareOrImplicationMatches(Owner& target, Args&&... args) { return target.prepareOrImplicationMatches(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) hasLiveNonMainClassScope(Owner& target, Args&&... args) { return target.hasLiveNonMainClassScope(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) projectOrCacheViews(Owner& target, Args&&... args) { return target.projectOrCacheViews(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) projectOrUser(Owner& target, Args&&... args) { return target.projectOrUser(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) canonicalOrFormId(Owner& target, Args&&... args) { return target.canonicalOrFormId(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) canonicalOrFormIdFast(Owner& target, Args&&... args) { return target.canonicalOrFormIdFast(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) rewriteLocalAt(Owner& target, Args&&... args) { return target.rewriteLocalAt(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) postOrViewTokens(Owner& target, Args&&... args) { return target.postOrViewTokens(std::forward<Args>(args)...); }
static void publishOrCanonicalCache(OrImplicationProcessor& target, Memory& mb, OrImplicationMatchIndex& index, int64_t key, OrCanonicalCache value) { target.publishOrCanonicalCache(mb, index, key, value); }
template<class Owner, class... Args> static decltype(auto) refreshOrCanonicalViews(Owner& target, Args&&... args) { return target.refreshOrCanonicalViews(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) retireDuplicateOrSources(Owner& target, Args&&... args) { return target.retireDuplicateOrSources(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) retireOrImplicationSource(Owner& target, Args&&... args) { return target.retireOrImplicationSource(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) selectOrImplication(Owner& target, Args&&... args) { return target.selectOrImplication(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) stageOrClassMember(Owner& target, Args&&... args) { return target.stageOrClassMember(std::forward<Args>(args)...); }
static bool isReflexiveEqualitySpan(StrSpan expr) { return OrImplicationProcessor::isReflexiveEqualitySpan(expr); }
template<class Owner, class... Args> static decltype(auto) selectOrFactRefuter(Owner& target, Args&&... args) { return target.selectOrFactRefuter(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) evaluateConjunctionRefutations(Owner& target, Args&&... args) { return target.evaluateConjunctionRefutations(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) orEntryRepresentative(Owner& target, Args&&... args) { return target.orEntryRepresentative(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) packedStatementOriginal(Args&&... args) { return OrImplicationProcessor::packedStatementOriginal(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) packedStatementScope(Args&&... args) { return OrImplicationProcessor::packedStatementScope(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) comparePackedStatementKeys(Args&&... args) { return OrImplicationProcessor::comparePackedStatementKeys(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) copyNameIdToScratch(Args&&... args) { return OrImplicationProcessor::copyNameIdToScratch(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) maxOriginsCap(Owner& target, Args&&... args) { return target.maxOriginsCap(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) forEachAndLeafRefutation(Args&&... args) { return OrImplicationProcessor::forEachAndLeafRefutation(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) isSymmetricOrExpression(Owner& target, Args&&... args) { return target.isSymmetricOrExpression(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) canEvaluateOrSourceAt(Owner& target, Args&&... args) { return target.canEvaluateOrSourceAt(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) resolveOrSourceCanonicalId(Owner& target, Args&&... args) { return target.resolveOrSourceCanonicalId(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) collectEntryFactCarriers(Args&&... args) { return OrImplicationProcessor::collectEntryFactCarriers(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) copySourceLeafSpansToScratch(Args&&... args) { return OrImplicationProcessor::copySourceLeafSpansToScratch(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) collectOrSourceLevelsAndBridge(Owner& target, Args&&... args) { return target.collectOrSourceLevelsAndBridge(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) mergeFactRefuterLevelsAndRewriteTwin(Owner& target, Args&&... args) { return target.mergeFactRefuterLevelsAndRewriteTwin(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) copyKnownOriginVisibleAtScope(Owner& target, Args&&... args) { return target.copyKnownOriginVisibleAtScope(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) emitOrSourceEqualityOrigin(Owner& target, Args&&... args) { return target.emitOrSourceEqualityOrigin(std::forward<Args>(args)...); }
};
}
