/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../proof/proof_grid_builder.hpp"
#include <utility>
namespace gl::tests {
struct ProofGridBuilderFixture {
template<class Owner, class... Args> static decltype(auto) createAuxyImplication(Owner& target, Args&&... args) { return target.createAuxyImplication(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) createStrongAuxyImplication(Owner& target, Args&&... args) { return target.createStrongAuxyImplication(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) extractSubstringsForAuxy(Owner& target, Args&&... args) { return target.extractSubstringsForAuxy(std::forward<Args>(args)...); }
template<class Owner> static decltype(auto) seedTasks(Owner& target) { return (target.seedTasks); }
template<class Owner, class... Args> static decltype(auto) prefillIntegrationMapsRecursive(Owner& target, Args&&... args) { return target.prefillIntegrationMapsRecursive(std::forward<Args>(args)...); }
};
}
