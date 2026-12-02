/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/proof_history.hpp"
#include <utility>
namespace gl::tests {
struct ProofHistoryFixture {
template<class Owner, class... Args> static decltype(auto) shipExprHistoryTransitivelyRetired(Owner& target, Args&&... args) { return target.shipExprHistoryTransitivelyRetired(std::forward<Args>(args)...); }
};
}
