/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../proof/or_elimination_builder.hpp"
#include <utility>
namespace gl::tests {
struct OrEliminationBuilderFixture {
template<class... Args> static decltype(auto) alignOrEliminationExprs(Args&&... args) { return OrEliminationBuilder::alignOrEliminationExprs(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) findOrEliminationLicense(Owner& target, Args&&... args) { return target.findOrEliminationLicense(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) premisesTypeVariable(Args&&... args) { return OrEliminationBuilder::premisesTypeVariable(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) orEliminationPairKey(Args&&... args) { return OrEliminationBuilder::orEliminationPairKey(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) indexOrEliminationCandidates(Owner& target, Args&&... args) { return target.indexOrEliminationCandidates(std::forward<Args>(args)...); }
template<class Owner> static decltype(auto) orEliminationProbeIsCurrent(Owner& target) { return target.orEliminationProbeIsCurrent(); }
};
}
