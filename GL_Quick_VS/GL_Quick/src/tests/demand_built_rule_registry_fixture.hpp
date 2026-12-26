/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/demand_built_rules.hpp"
#include <mutex>
namespace gl::tests {
struct DemandBuiltRuleRegistryFixture {
/// @brief Forget every registered rule: the unit tests of one process share
///        the process-wide registry.
/// @return Nothing.
static void clear() {
    DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    std::lock_guard<std::mutex> lock(registry.mutex_);
    registry.rules_.reset();
    registry.witnessRuleIndices_.reset();
    registry.orHeadRuleIndices_.reset();
    registry.equalityIntroRuleIndices_.reset();
    registry.anyOr_.store(false, std::memory_order_release);
    registry.anyIntroduction_.store(false, std::memory_order_release);
    registry.anyNegatedContrapositive_.store(false, std::memory_order_release);
    registry.anyWitness_.store(false, std::memory_order_release);
    registry.nonEqualityHeadBloom_.store(0, std::memory_order_release);
    registry.copies_.reset();
}
};

/// @brief Test access to the process-wide gated OR copy registry.
struct GatedOrCopyRegistryFixture {
/// @brief Forget every registered gated copy: the unit tests of one process
///        share the process-wide registry.
/// @return Nothing.
static void clear() {
    GatedOrCopyRegistry& registry = GatedOrCopyRegistry::instance();
    std::lock_guard<std::mutex> lock(registry.mutex_);
    registry.entries_.reset();
    registry.rules_.reset();
}
};
}
