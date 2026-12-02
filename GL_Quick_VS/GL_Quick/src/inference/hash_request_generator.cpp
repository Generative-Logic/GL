/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "hash_request_generator.hpp"
namespace gl {
thread_local int64_t HashRequestGenerator::g_growthMatchCount = 0;

/// @brief Bind HashRequestGenerator inputs.
/// @details Binds the existing inputs without performing proof work or moving storage.
/// @param parameters Existing parameters interface or settings.
/// @return None; construction binds the supplied references.
HashRequestGenerator::HashRequestGenerator(const ProverParameters& parameters) : parameters(parameters) {}
}
