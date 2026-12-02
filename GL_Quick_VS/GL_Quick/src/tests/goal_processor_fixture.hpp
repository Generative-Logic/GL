/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/goal_processor.hpp"
#include <utility>
namespace gl::tests {
struct GoalProcessorFixture {
template<class... Args> static decltype(auto) contradictionScopeProductView(Args&&... args) { return GoalProcessor::contradictionScopeProductView(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) isProved(Owner& target, Args&&... args) { return target.isProved(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) templateMatchesGoalWithMarkers(Args&&... args) { return GoalProcessor::templateMatchesGoalWithMarkers(std::forward<Args>(args)...); }
};
}
