/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/logic_block_operations.hpp"
#include <utility>
namespace gl::tests {
struct LogicBlockOperationsFixture {
template<class Owner, class... Args> static decltype(auto) enrichProductsOfRecursionFromChangedClasses(Owner& target, Args&&... args) { return target.enrichProductsOfRecursionFromChangedClasses(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) parseHypoScopeVars(Owner& target, Args&&... args) { return target.parseHypoScopeVars(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) reactToHypo(Owner& target, Args&&... args) { return target.reactToHypo(std::forward<Args>(args)...); }
};
}
