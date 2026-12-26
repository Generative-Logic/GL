/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/case_processor.hpp"
#include <utility>
namespace gl::tests {
struct CaseProcessorFixture {
template<class Owner, class... Args> static decltype(auto) collectAnchorArgs(Owner& target, Args&&... args) { return target.collectAnchorArgs(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) orBranchGoalsResolved(Owner& target, Args&&... args) { return target.orBranchGoalsResolved(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) orDisjunctTier(Owner& target, Args&&... args) { return target.orDisjunctTier(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) orDisjunctTokenCount(Args&&... args) { return CaseProcessor::orDisjunctTokenCount(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) orDisjunctTrueAt(Owner& target, Args&&... args) { return target.orDisjunctTrueAt(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) orDisjunctRefutedAt(Owner& target, Args&&... args) { return target.orDisjunctRefutedAt(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) pickTopOrDisjunct(Owner& target, Args&&... args) { return target.pickTopOrDisjunct(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) liveOrCaseCohort(Owner& target, Args&&... args) { return target.liveOrCaseCohort(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) retireOrCohortSet(Owner& target, Args&&... args) { return target.retireOrCohortSet(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) removeParkedOrRecords(Owner& target, Args&&... args) { return target.removeParkedOrRecords(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) orCohortStatementCount(Owner& target, Args&&... args) { return target.orCohortStatementCount(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) unwrapOrDisjunctSpan(Args&&... args) { return CaseProcessor::unwrapOrDisjunctSpan(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) isScopeFilteredOrPendingWipeAncestor(Args&&... args) { return CaseProcessor::isScopeFilteredOrPendingWipeAncestor(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) isExperimentOrTwinCohort(Args&&... args) { return CaseProcessor::isExperimentOrTwinCohort(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) isBareOrIntegrationScope(Args&&... args) { return CaseProcessor::isBareOrIntegrationScope(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) formatOrdisBranchPrefixScratch(Args&&... args) { return CaseProcessor::formatOrdisBranchPrefixScratch(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) formatOrdisBranchValidityScratch(Args&&... args) { return CaseProcessor::formatOrdisBranchValidityScratch(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) formatFullOrdisBranchValidityScratch(Args&&... args) { return CaseProcessor::formatFullOrdisBranchValidityScratch(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) formatBinaryEqualityScratch(Args&&... args) { return CaseProcessor::formatBinaryEqualityScratch(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) stripNegativeLevelsInPlace(Args&&... args) { return CaseProcessor::stripNegativeLevelsInPlace(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) mergePairClassLevels(Args&&... args) { return CaseProcessor::mergePairClassLevels(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) ranksBeforeOrCohort(Args&&... args) { return CaseProcessor::ranksBeforeOrCohort(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) maxOriginsCap(Owner& target, Args&&... args) { return target.maxOriginsCap(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) probeCohortGoalRelease(Args&&... args) { return CaseProcessor::probeCohortGoalRelease(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) walkAndConjunctionTree(Owner& target, Args&&... args) { return target.walkAndConjunctionTree(std::forward<Args>(args)...); }
using ConjunctionNodeAction = CaseProcessor::ConjunctionNodeAction;
};
}
