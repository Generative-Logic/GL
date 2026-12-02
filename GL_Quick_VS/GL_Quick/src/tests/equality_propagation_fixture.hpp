/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/equality_propagation.hpp"
#include <utility>
namespace gl::tests {
struct EqualityPropagationFixture {
template<class Owner, class... Args> static decltype(auto) enumerateEqClassRewrites(Owner& target, Args&&... args) { return target.enumerateEqClassRewrites(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) filterIterationsCore(Owner& target, Args&&... args) { return target.filterIterationsCore(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) forEachNonCanonicalMemberToken(Owner& target, Args&&... args) { return target.forEachNonCanonicalMemberToken(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) forEachNonCanonicalMemberTokenCore(Owner& target, Args&&... args) { return target.forEachNonCanonicalMemberTokenCore(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) isSubsetOf(Args&&... args) { return EqualityPropagation::isSubsetOf(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) overwriteLevels(Args&&... args) { return EqualityPropagation::overwriteLevels(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) selectRelayWitnesses(Args&&... args) { return EqualityPropagation::selectRelayWitnesses(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) visitNormalMemberToken(Owner& target, Args&&... args) { return target.visitNormalMemberToken(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) visitSpecialMemberToken(Owner& target, Args&&... args) { return target.visitSpecialMemberToken(std::forward<Args>(args)...); }
};
}
