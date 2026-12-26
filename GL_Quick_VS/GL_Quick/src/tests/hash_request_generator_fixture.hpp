/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../inference/hash_request_generator.hpp"
#include <utility>
namespace gl::tests {
struct HashRequestGeneratorFixture {
static void setGrowthMatchCount(int64_t value) { HashRequestGenerator::g_growthMatchCount = value; }
template<class... Args> static decltype(auto) foldExprIntoRequestGates(Args&&... args) { return HashRequestGenerator::foldExprIntoRequestGates(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) secondaryValueOf(Args&&... args) { return HashRequestGenerator::secondaryValueOf(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) requestGateStateAccepts(HashRequestGenerator& target, Args&&... args) { return target.requestGateStateAccepts(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) requestGatesPass(HashRequestGenerator& target, Args&&... args) { return target.requestGatesPass(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) resetRequestGateState(Args&&... args) { return HashRequestGenerator::resetRequestGateState(std::forward<Args>(args)...); }
};
}
