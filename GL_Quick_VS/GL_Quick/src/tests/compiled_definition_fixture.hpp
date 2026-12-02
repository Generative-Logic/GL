/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../compiler/compiled_definition_registry.hpp"
namespace gl {
struct CompiledDefinitionFixture {
static auto& coreExpressionMap(CompiledDefinitionRegistry& registry) { return registry.coreExpressionMap; }
static auto& compiledExpressions(CompiledDefinitionRegistry& registry) { return registry.compiledExpressions; }
static auto& operators(CompiledDefinitionRegistry& registry) { return registry.operators; }
static auto& expressionsFromConfig(CompiledDefinitionRegistry& registry) { return registry.expressionsFromConfig; }
static auto& typedEqualityEntities(CompiledDefinitionRegistry& registry) { return registry.typedEqualityEntities; }
static auto& baseExpressionNames(CompiledDefinitionRegistry& registry) { return registry.baseExpressionNames; }
static auto& implCounter(CompiledDefinitionRegistry& registry) { return registry.implCounter; }
static auto& existenceCounter(CompiledDefinitionRegistry& registry) { return registry.existenceCounter; }
static auto& andCounter(CompiledDefinitionRegistry& registry) { return registry.andCounter; }
static auto& orCounter(CompiledDefinitionRegistry& registry) { return registry.orCounter; }
static auto& variableCounter(CompiledDefinitionRegistry& registry) { return registry.variableCounter; }
// A synthetic compound operator `name[u_1,u_2,u_3,u_4]` (tests only): an
// existence over w1 whose inputs are slots 0 to 2 and whose output is slot 3,
// uniquely definable when `uniquelyDefinable`, registered as an operator.
static void addCompoundOperator(CompiledDefinitionRegistry& registry, const std::string& name,
                                bool uniquelyDefinable = true) {
    const std::string signature = "(" + name + "[u_1,u_2,u_3,u_4])";
    registry.compiledExpressions[name] = LogicalEntity("existence",
        { "(in2[u_1,w1,u_2])", "(in2[w1,u_4,u_3])" }, signature, 4);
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
}
};
}
