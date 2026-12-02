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
static void emitIntegrationRevivalToInternalMailIn(RejectedSourceReplay& target,
 const std::string& primaryConstituentPre, const std::string& primaryConstituentPost,
 const std::vector<std::string>& siblingsPre, const std::vector<std::string>& siblingsPost,
 const std::set<int>& levels, const std::string& validityName,
 const std::set<std::string>& equalitiesForOrigin, Memory& mb) {
 target.emitIntegrationRevivalToInternalMailIn(primaryConstituentPre, primaryConstituentPost,
  siblingsPre, siblingsPost, levels, validityName, equalitiesForOrigin, mb);
}
static void emitIntegrationRevivalToInternalMailIn(RejectedSourceReplay& target,
 StrSpan primaryPre, StrSpan primaryPost, const StrSpan* siblingsPre, int32_t siblingsPreN,
 const StrSpan* siblingsPost, int32_t siblingsPostN, const int* levels, int32_t levelCount,
 StrSpan validityName, const StrSpan* equalitiesForOrigin, int32_t equalityN, Memory& mb) {
 target.emitIntegrationRevivalToInternalMailIn(primaryPre, primaryPost, siblingsPre,
  siblingsPreN, siblingsPost, siblingsPostN, levels, levelCount, validityName,
  equalitiesForOrigin, equalityN, mb);
}
template<class Owner, class... Args> static decltype(auto) hasPotentialParkedDemand(Owner& target, Args&&... args) { return target.hasPotentialParkedDemand(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) queueCanonicalWake(Owner& target, Args&&... args) { return target.queueCanonicalWake(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) queueParkedExistence(Owner& target, Args&&... args) { return target.queueParkedExistence(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) recordZoomInOrigin(Owner& target, Args&&... args) { return target.recordZoomInOrigin(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) releaseAncestorRejected2(Owner& target, Args&&... args) { return target.releaseAncestorRejected2(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) releaseAncestorRejectedIntegration2(Owner& target, Args&&... args) { return target.releaseAncestorRejectedIntegration2(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) releaseParkedProductIntoScope(Owner& target, Args&&... args) { return target.releaseParkedProductIntoScope(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) resetParkedOrStatementRegistries(Owner& target, Args&&... args) { return target.resetParkedOrStatementRegistries(std::forward<Args>(args)...); }
/// @brief Keep equality introductions eager in @p target: the unit tests'
///        eager reference world.
static void keepEqualityIntroductionsEager(RejectedSourceReplay& target) { target.equalityIntroductionsEager = true; }
};
}
