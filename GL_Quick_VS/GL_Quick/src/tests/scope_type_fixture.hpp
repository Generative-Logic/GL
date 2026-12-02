/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/scope_type_resolver.hpp"
#include <utility>
namespace gl::tests {
struct ScopeTypeFixture {
template <typename... Args> static decltype(auto) appendVarDefSetPair(Args&&... args) { return ScopeTypeResolver::appendVarDefSetPair(std::forward<Args>(args)...); }
template <typename Owner, typename... Args> static decltype(auto) buildLbVarDefinitionSetsRecord(Owner& target, Args&&... args) { return target.buildLbVarDefinitionSetsRecord(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) chainVarLabel(Args&&... args) { return ScopeTypeResolver::chainVarLabel(std::forward<Args>(args)...); }
template <typename Owner, typename... Args> static decltype(auto) elementVarLabel(Owner& target, Args&&... args) { return target.elementVarLabel(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) goalAtScope(Args&&... args) { return ScopeTypeResolver::goalAtScope(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) isFlatOperatorLeaf(Args&&... args) { return ScopeTypeResolver::isFlatOperatorLeaf(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) leadingExpressionOfKey(Args&&... args) { return ScopeTypeResolver::leadingExpressionOfKey(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) lookupLbVarDefinitionSet(Args&&... args) { return ScopeTypeResolver::lookupLbVarDefinitionSet(std::forward<Args>(args)...); }
template <typename Owner, typename... Args> static decltype(auto) scopeGoalArgLabel(Owner& target, Args&&... args) { return target.scopeGoalArgLabel(std::forward<Args>(args)...); }
template <typename Owner, typename... Args> static decltype(auto) scopeVarLabel(Owner& target, Args&&... args) { return target.scopeVarLabel(std::forward<Args>(args)...); }
};
}
