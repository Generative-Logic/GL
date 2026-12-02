/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../proof/prover_initialization.hpp"
namespace gl::tests { struct ProverInitializationFixture {
static auto mappings(int domainLimit, int targetLimit) { return ProverInitialization::generateAllMappings(domainLimit, targetLimit); }
}; }
