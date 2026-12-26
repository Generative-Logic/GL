/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/rejected_source_replay.hpp"
#include <utility>
namespace gl::tests {
struct RejectedSourceReplayFixture {
/// @brief The private probe record of one parked-source visit
///        (`RejectedSourceReplay::ReplayVisit`), for direct calls of
///        `queueParkedExistence`.
using ReplayVisit = RejectedSourceReplay::ReplayVisit;
template<class Owner, class... Args> static decltype(auto) hasPotentialParkedDemand(Owner& target, Args&&... args) { return target.hasPotentialParkedDemand(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) queueCanonicalWake(Owner& target, Args&&... args) { return target.queueCanonicalWake(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) queueParkedExistence(Owner& target, Args&&... args) { return target.queueParkedExistence(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) releaseAncestorRejected2(Owner& target, Args&&... args) { return target.template releaseAncestorRejectedImpl<false>(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) releaseAncestorRejectedIntegration2(Owner& target, Args&&... args) { return target.template releaseAncestorRejectedImpl<true>(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) resetParkedOrStatementRegistries(Owner& target, Args&&... args) { return target.resetParkedOrStatementRegistries(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) populateRoute3Matches(Owner& target, Args&&... args) { return target.populateRoute3Matches(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) wakeIntegrationParksByPredicate(Owner& target, Args&&... args) { return target.wakeIntegrationParksByPredicate(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) activeReplayMail(Args&&... args) { return RejectedSourceReplay::activeReplayMail(std::forward<Args>(args)...); }
static int maxOriginsCap(const RejectedSourceReplay& target) { return target.maxOriginsCap(); }
template<bool Integration> static const auto& selectRejectedMap(const Memory& mb) { return RejectedSourceReplay::selectRejectedMap<Integration>(mb); }
template<class... Args> static decltype(auto) forEachSortedWake(Args&&... args) { return RejectedSourceReplay::forEachSortedWake(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) forEachConjunctionRefuter(Args&&... args) { return RejectedSourceReplay::forEachConjunctionRefuter(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) parseCaseDemandLeaf(Args&&... args) { return RejectedSourceReplay::parseCaseDemandLeaf(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) disjunctLeafRefutedOnChain(Args&&... args) { return RejectedSourceReplay::disjunctLeafRefutedOnChain(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) upsertInt64ToInt32(Args&&... args) { return RejectedSourceReplay::upsertInt64ToInt32(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) scopeClosedOrIgnoredOrHypo(Args&&... args) { return RejectedSourceReplay::scopeClosedOrIgnoredOrHypo(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) classifyDeferredOrEvent(Args&&... args) { return RejectedSourceReplay::classifyDeferredOrEvent(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) collectScopeAndAncestors(Args&&... args) { return RejectedSourceReplay::collectScopeAndAncestors(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) recordLocalDemandBuiltLevels(Args&&... args) { return RejectedSourceReplay::recordLocalDemandBuiltLevels(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) collectSortedHeldGatedRules(Args&&... args) { return RejectedSourceReplay::collectSortedHeldGatedRules(std::forward<Args>(args)...); }
/// @brief Keep equality introductions eager in @p target: the unit tests'
///        eager reference world.
static void keepEqualityIntroductionsEager(RejectedSourceReplay& target) { target.equalityIntroductionsEager = true; }
};
}
