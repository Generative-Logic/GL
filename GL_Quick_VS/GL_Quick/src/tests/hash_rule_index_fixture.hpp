/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../inference/hash_rule_index.hpp"
#include <utility>
namespace gl::tests {
struct HashRuleIndexFixture {
template <typename... Args> static decltype(auto) flushOwnerSection(Args&&... args) { return HashRuleIndex::flushOwnerSection(std::forward<Args>(args)...); }
};
}
