/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/compact_rule_processor.hpp"
#include <utility>
namespace gl::tests {
struct CompactRuleProcessorFixture {
template<class... Args> static decltype(auto) appendCompactExpansion(Args&&... args) { return CompactRuleProcessor::appendCompactExpansion(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) canonicalizeCompact(Owner& target, Args&&... args) { return target.canonicalizeCompact(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) compactExpandedHere(Args&&... args) { return CompactRuleProcessor::compactExpandedHere(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) expandCanonicalCompact(Owner& target, Args&&... args) { return target.expandCanonicalCompact(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) removeCompactExpansion(Owner& target, Args&&... args) { return target.removeCompactExpansion(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) canonicalEqualityDeps(Owner& target, Args&&... args) { return target.canonicalEqualityDeps(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) expandCanonicalIntegrationCompact(Owner& target, Args&&... args) { return target.expandCanonicalIntegrationCompact(std::forward<Args>(args)...); }
};
}
