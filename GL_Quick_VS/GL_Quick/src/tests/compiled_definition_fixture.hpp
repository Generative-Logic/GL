/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../compiler/compiled_definition_registry.hpp"
namespace gl {
struct CompiledDefinitionFixture {
static auto& coreExpressionMap(CompiledDefinitionRegistry& registry) {
    registry.markStaticImageDirty();
    return registry.coreExpressionMap;
}
static auto& compiledExpressions(CompiledDefinitionRegistry& registry) {
    registry.markCompiledExpressionsDirty();
    registry.markStaticImageDirty();
    return registry.compiledExpressions;
}
static auto& operators(CompiledDefinitionRegistry& registry) {
    registry.markStaticImageDirty();
    return registry.operators;
}
static auto& expressionsFromConfig(CompiledDefinitionRegistry& registry) {
    registry.markStaticImageDirty();
    return registry.expressionsFromConfig;
}
static auto& typedEqualityEntities(CompiledDefinitionRegistry& registry) {
    registry.markStaticImageDirty();
    return registry.typedEqualityEntities;
}
static auto& baseExpressionNames(CompiledDefinitionRegistry& registry) { return registry.baseExpressionNames; }
static auto& implCounter(CompiledDefinitionRegistry& registry) { return registry.implCounter; }
static auto& existenceCounter(CompiledDefinitionRegistry& registry) { return registry.existenceCounter; }
static auto& andCounter(CompiledDefinitionRegistry& registry) { return registry.andCounter; }
static auto& orCounter(CompiledDefinitionRegistry& registry) { return registry.orCounter; }
static auto& variableCounter(CompiledDefinitionRegistry& registry) { return registry.variableCounter; }
static auto& tableJoins(CompiledDefinitionRegistry& registry) {
    registry.markStaticImageDirty();
    return registry.tableJoins;
}
static bool& contrapositionAndSupportDirty(CompiledDefinitionRegistry& registry) { return registry.contrapositionAndSupportDirty; }
static bool& disintegrationPackagesDirty(CompiledDefinitionRegistry& registry) { return registry.disintegrationPackagesDirty; }
static bool& reducedOrClosureDirty(CompiledDefinitionRegistry& registry) { return registry.reducedOrClosureDirty; }
static bool& fullOrRescan(CompiledDefinitionRegistry& registry) { return registry.fullOrRescan; }
static bool& fullContrapositionRescan(CompiledDefinitionRegistry& registry) { return registry.fullContrapositionRescan; }
static bool& fullConjunctionRescan(CompiledDefinitionRegistry& registry) { return registry.fullConjunctionRescan; }
static bool& fullSupportingRescan(CompiledDefinitionRegistry& registry) { return registry.fullSupportingRescan; }
static bool& fullDisintegrationRescan(CompiledDefinitionRegistry& registry) { return registry.fullDisintegrationRescan; }
static auto& pendingOrEntities(CompiledDefinitionRegistry& registry) { return registry.pendingOrEntities; }
static auto& pendingExistenceEntities(CompiledDefinitionRegistry& registry) { return registry.pendingExistenceEntities; }
static auto& pendingContrapositionEntities(CompiledDefinitionRegistry& registry) { return registry.pendingContrapositionEntities; }
static auto& pendingConjunctionEntities(CompiledDefinitionRegistry& registry) { return registry.pendingConjunctionEntities; }
static auto& pendingSupportingEntities(CompiledDefinitionRegistry& registry) { return registry.pendingSupportingEntities; }
static auto& newEntityLog(CompiledDefinitionRegistry& registry) { return registry.newEntityLog; }
static void markCompiledEntityDirty(CompiledDefinitionRegistry& registry,
                                    const std::string& name, const std::string& category, bool isNew = true) {
    registry.markCompiledEntityDirty(name, category, isNew);
}
/// @brief Synchronize the registry's static read image after test fixture mutations.
/// @details Forwards directly to `CompiledDefinitionRegistry::syncStaticImage()`.
/// @param registry Registry instance to synchronize.
/// @return Nothing.
static void sync(CompiledDefinitionRegistry& registry) {
    registry.syncStaticImage();
}
// A synthetic compound operator `name[u_1,u_2,u_3,u_4]` (tests only): an
// existence over w1 whose inputs are slots 0 to 2 and whose output is slot 3,
// uniquely definable when `uniquelyDefinable`, registered as an operator.
static auto& rawCoreExpressionMap(CompiledDefinitionRegistry& registry) {
    return registry.coreExpressionMap;
}
static auto& rawCompiledExpressions(CompiledDefinitionRegistry& registry) {
    return registry.compiledExpressions;
}
static auto& rawTableJoins(CompiledDefinitionRegistry& registry) {
    return registry.tableJoins;
}
static auto& rawTypedEqualityEntities(CompiledDefinitionRegistry& registry) {
    return registry.typedEqualityEntities;
}
static auto& rawSingleValuedSlots(CompiledDefinitionRegistry& registry) {
    return registry.singleValuedSlots;
}
static void addCompoundOperator(CompiledDefinitionRegistry& registry, const std::string& name,
                                bool uniquelyDefinable = true) {
    const std::string signature = "(" + name + "[u_1,u_2,u_3,u_4])";
    registry.compiledExpressions[name] = LogicalEntity("existence",
        { "(in2[u_1,w1,u_2])", "(in2[w1,u_4,u_3])" }, signature, 4);
    registry.markCompiledExpressionsDirty();
    ce::CoreExpressionConfig config;
    config.arity = 4;
    config.signature = "(" + name + "[1,2,3,4])";
    config.definition = config.signature;
    config.inputIndices = { 0, 1, 2 };
    config.outputIndices = { 3 };
    if (uniquelyDefinable) config.uniquelyDefinableIndices = { 3 };
    config.symmetric = false;
    config.typedThroughElements = false;
    registry.coreExpressionMap[name] = config;
    registry.operators.insert(name);
    registry.markStaticImageDirty();
    registry.syncStaticImage();
}
};
}
