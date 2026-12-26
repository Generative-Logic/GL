/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/implication_subproofs.hpp"
#include <utility>
namespace gl::tests {
struct ImplicationSubproofsFixture {
template<class... Args> static decltype(auto) isParentAndOf(Args&&... args) { return ImplicationSubproofs::isParentAndOf(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) isSubproofGateElement(Args&&... args) { return ImplicationSubproofs::isSubproofGateElement(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) hasOpenVariable(Args&&... args) { return ImplicationSubproofs::hasOpenVariable(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) isOpenGateElement(Args&&... args) { return ImplicationSubproofs::isOpenGateElement(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) gateElementKnownAtOrAbove(Owner& target, Args&&... args) { return target.gateElementKnownAtOrAbove(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) parkImplicationSubproof(Owner& target, Args&&... args) { return target.parkImplicationSubproof(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) rekeySubproofPark(Owner& target, Args&&... args) { return target.rekeySubproofPark(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) revisitRejectedSubproof(Owner& target, Args&&... args) { return target.revisitRejectedSubproof(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) scopeSubtreeStatementCount(Owner& target, Args&&... args) { return target.scopeSubtreeStatementCount(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) mintContradictionScope(Owner& target, Args&&... args) { return target.mintContradictionScope(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) candidateTieOf(Owner& target, Args&&... args) { return target.candidateTieOf(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) candidateSupersededAtOpening(Owner& target, Args&&... args) { return target.candidateSupersededAtOpening(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) findSupersededCandidates(Owner& target, Args&&... args) { return target.findSupersededCandidates(std::forward<Args>(args)...); }
};
}
