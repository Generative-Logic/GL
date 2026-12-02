/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/anchor_scope_queries.hpp"
#include <utility>
namespace gl::tests {
struct AnchorScopeQueriesFixture {
template<class Owner, class... Args> static decltype(auto) extractNaturalNumbersExpression(Owner& target, Args&&... args) { return target.extractNaturalNumbersExpression(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) findNArgNameFromAnchor(Owner& target, Args&&... args) { return target.findNArgNameFromAnchor(std::forward<Args>(args)...); }
};
}
