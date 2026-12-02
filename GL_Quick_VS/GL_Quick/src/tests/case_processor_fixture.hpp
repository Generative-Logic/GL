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
};
}
