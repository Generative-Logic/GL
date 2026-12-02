/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "compiled_definition_registry.hpp"

namespace gl {
class CompiledDefinitionRegistry;
class CompilationReuse;

/// @brief Load and save the existing compiled-definition artifact formats.
/// @details Composes through definition interfaces without retaining a prover.
class CompilationPersistence {
public:
/// @brief Bind the cooperating compilation components.
/// @details Construction stores references only; all bound objects outlive this component.
/// @param definitions Borrowed definitions component.
/// @param compilationReuse Borrowed compilationReuse component.
/// @param anchorID_ Borrowed anchorID_ component.
/// @return Constructed compilation component.
CompilationPersistence(CompiledDefinitionRegistry& definitions, CompilationReuse& compilationReuse, const std::string& anchorID_);
/// @brief Perform loadGlBinary using the registered definitions.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @param jsonPath Input to this compilation operation.
/// @return None.
void loadGlBinary(const std::filesystem::path& jsonPath);
/// @brief Serialize compiled definitions and their compilation-state sidecar.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @param outDir Output directory for the batch registry.
/// @return None.
void exportCompiledExpressionsJSON(const std::filesystem::path& outDir);
/// @brief Restore monotone compiler counters and replacement metadata.
        ///
        /// @details A missing sidecar denotes the original registry format;
        /// registry-derived counters remain valid for that format. Present
        /// sidecars are strictly validated before their state is applied.
        /// @param registryPath Compiled registry whose sibling state is loaded.
        /// @return None.
void loadCompilationState(const std::filesystem::path& registryPath);
/// @brief Save the compiled registry's migration state and next counters.
        ///
        /// @details Emits schema 1 beside the existing unchanged registry JSON.
        /// Counters remain above all issued names, including removed names.
        /// @param outDir Registry output directory.
        /// @return None.
void exportCompilationState(const std::filesystem::path& outDir);

private:
CompiledDefinitionRegistry& definitions;
CompilationReuse& compilationReuse;
const std::string& anchorID_;
};
} // namespace gl
