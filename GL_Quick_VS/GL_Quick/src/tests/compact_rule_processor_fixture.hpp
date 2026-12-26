/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/compact_rule_processor.hpp"
#include <utility>
namespace gl::tests {
struct CompactRuleProcessorFixture {
template<class... Args> static decltype(auto) appendCompactExpansion(Args&&... args) { return CompactRuleProcessor::appendCompactExpansion(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) canonicalizeCompact(Owner& target, Args&&... args) { return target.canonicalizeCompact(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) compactExpandedHere(Args&&... args) { return CompactRuleProcessor::compactExpandedHere(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) expandCanonicalCompact(Owner& target, Args&&... args) { return target.expandCanonicalCompact(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) removeCompactExpansion(Owner& target, Args&&... args) { return target.removeCompactExpansion(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) canonicalEqualityDeps(Owner& target, Args&&... args) { return target.canonicalEqualityDeps(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) expandCanonicalIntegrationCompact(Owner& target, Args&&... args) { return target.expandCanonicalIntegrationCompact(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) readCompactExpansionRecord(Args&&... args) { return CompactRuleProcessor::readCompactExpansionRecord(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) loadStatementLevelRun(Args&&... args) { return CompactRuleProcessor::loadStatementLevelRun(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) carrierHasArguments(Args&&... args) { return CompactRuleProcessor::carrierHasArguments(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) originHistoryCapacity(Owner& target, Args&&... args) { return target.originHistoryCapacity(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) copyNameToScratch(Args&&... args) { return CompactRuleProcessor::copyNameToScratch(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) assertNoOwnerlessRuleRemovalsPending(Args&&... args) { return CompactRuleProcessor::assertNoOwnerlessRuleRemovalsPending(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) canonicalCompactWithinLimits(Owner& target, Args&&... args) { return target.canonicalCompactWithinLimits(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) statementCanonicalPresentAtScope(Args&&... args) { return CompactRuleProcessor::statementCanonicalPresentAtScope(std::forward<Args>(args)...); }
template<bool IsIntegration, class Owner, class... Args> static decltype(auto) drainPendingCanonicalCarriers(Owner& target, Args&&... args) { return target.template drainPendingCanonicalCarriers<IsIntegration>(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) recordNewlyHeldDemandBuiltRule(Owner& target, Args&&... args) { return target.recordNewlyHeldDemandBuiltRule(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) holdAndRecordCompactCopy(Args&&... args) { return CompactRuleProcessor::holdAndRecordCompactCopy(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) recordOriginAndMailOut(Args&&... args) { return CompactRuleProcessor::recordOriginAndMailOut(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) appendCompactExpansionByIds(Args&&... args) { return CompactRuleProcessor::appendCompactExpansionByIds(std::forward<Args>(args)...); }
};
}
