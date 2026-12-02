/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/integration_processor.hpp"
#include <utility>
namespace gl::tests {
struct IntegrationProcessorFixture {
template<class Owner, class... Args> static decltype(auto) sortOriginalChainIndex(Owner& target, Args&&... args) { return target.sortOriginalChainIndex(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) spanSetContains(Args&&... args) { return IntegrationProcessor::spanSetContains(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) witnessDoublesAsArgument(Owner& target, Args&&... args) { return target.witnessDoublesAsArgument(std::forward<Args>(args)...); }
};
}
