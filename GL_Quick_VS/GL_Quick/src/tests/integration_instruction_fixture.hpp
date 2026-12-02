/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/integration_instruction_builder.hpp"
#include <utility>
namespace gl::tests {
struct IntegrationInstructionFixture {
template <typename... Args> static decltype(auto) reconstructImplicationForIntegration(IntegrationInstructionBuilder& target, Args&&... args) { return target.reconstructImplicationForIntegration(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) reconstructImplicationForIntegrationScratch(IntegrationInstructionBuilder& target, Args&&... args) { return target.reconstructImplicationForIntegrationScratch(std::forward<Args>(args)...); }
};
}
