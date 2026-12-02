/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/scope_lifecycle.hpp"
#include <utility>
namespace gl::tests {
struct ScopeLifecycleFixture {
template<class Owner, class... Args> static decltype(auto) deactivateDescendantsOf(Owner& target, Args&&... args) { return target.deactivateDescendantsOf(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) stageTwinDeactivation(Owner& target, Args&&... args) { return target.stageTwinDeactivation(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) mainGoalCount(Owner& target, Args&&... args) { return target.mainGoalCount(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) retireStepWinSiblings(Owner& target, Args&&... args) { return target.retireStepWinSiblings(std::forward<Args>(args)...); }
};
}
