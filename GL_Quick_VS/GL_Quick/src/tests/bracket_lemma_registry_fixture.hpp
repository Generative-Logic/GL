/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/bracket_opening.hpp"
#include <mutex>
namespace gl::tests {
/// @brief Test access to the process-wide bracket-lemma registry.
struct BracketLemmaRegistryFixture {
/// @brief Forget every registered lemma: the unit tests of one process share
///        the process-wide registry.
/// @return Nothing.
static void clear() {
    BracketLemmaRegistry& registry = BracketLemmaRegistry::instance();
    std::lock_guard<std::mutex> lock(registry.mutex_);
    registry.count_.store(0, std::memory_order_release);
}
};

/// @brief Clears the process-wide bracket-lemma registry on entry and exit.
struct BracketLemmaRegistryGuard {
    BracketLemmaRegistryGuard() { BracketLemmaRegistryFixture::clear(); }
    ~BracketLemmaRegistryGuard() { BracketLemmaRegistryFixture::clear(); }
};
}
