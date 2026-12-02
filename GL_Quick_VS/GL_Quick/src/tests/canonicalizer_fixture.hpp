/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/canonicalizer.hpp"
#include <utility>
namespace gl::tests {
struct CanonicalizerFixture {
template <typename... Args> static decltype(auto) appliedEqualityIsLocal(Canonicalizer& target, Args&&... args) { return target.appliedEqualityIsLocal(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) equalityScopeChain(Canonicalizer& target, Args&&... args) { return target.equalityScopeChain(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) equalityRowVerdict(Canonicalizer& target, Args&&... args) { return target.equalityRowVerdict(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) directEqualityVerdict(Canonicalizer& target, Args&&... args) { return target.directEqualityVerdict(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) classHasLocalEqualityRow(Canonicalizer& target, Args&&... args) { return target.classHasLocalEqualityRow(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) canonicalClassContaining(Canonicalizer& target, Args&&... args) { return target.canonicalClassContaining(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) liveCanonicalMemberAt(Canonicalizer& target, Args&&... args) { return target.liveCanonicalMemberAt(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) resolveStatementTokens(Canonicalizer& target, Args&&... args) { return target.resolveStatementTokens(std::forward<Args>(args)...); }
};
}
