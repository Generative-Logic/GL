/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../proof/theorem_publisher.hpp"
#include <utility>
namespace gl::tests {
struct TheoremPublisherFixture {
template<class Owner, class... Args> static decltype(auto) accessMemory(Owner& target, Args&&... args) { return target.accessMemory(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) compareProducerChains(Args&&... args) { return TheoremPublisher::compareProducerChains(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) reformulateTheorem(Owner& target, Args&&... args) { return target.reformulateTheorem(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) repairTierCitationOrigins(Owner& target, Args&&... args) { return target.repairTierCitationOrigins(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) saveProvedTheorems(Owner& target, Args&&... args) { return target.saveProvedTheorems(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) tryBackReformulateOperatorHead(Owner& target, Args&&... args) { return target.tryBackReformulateOperatorHead(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) updateGlobalSingleChapter(Owner& target, Args&&... args) { return target.updateGlobalSingleChapter(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) updateGlobalSingleChapterLess(Args&&... args) { return TheoremPublisher::updateGlobalSingleChapterLess(std::forward<Args>(args)...); }
};
}
