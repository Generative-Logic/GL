/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/goal_backtrack.hpp"
#include <utility>
namespace gl::tests {
/// @brief Test access to the private doors of `GoalBacktrack`, for direct
///        unit tests of each of them.
struct GoalBacktrackFixture {
/// @brief The staging window of one catcher-installing pass.
using CatcherInstallWindow = GoalBacktrack::CatcherInstallWindow;
template<class Owner, class... Args> static decltype(auto) installCatcher(Owner& target, Args&&... args) { return target.installCatcher(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) raiseEquality(Owner& target, Args&&... args) { return target.raiseEquality(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) parkedSourceUnder(Owner& target, Args&&... args) { return target.parkedSourceUnder(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) fileAdmission(Owner& target, Args&&... args) { return target.fileAdmission(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) releaseAdmission(Owner& target, Args&&... args) { return target.releaseAdmission(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) waitingKey(Owner& target, Args&&... args) { return target.waitingKey(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) wantedFormChanged(Owner& target, Args&&... args) { return target.wantedFormChanged(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) sortedKeys(Owner& target, Args&&... args) { return target.sortedKeys(std::forward<Args>(args)...); }
};
}
