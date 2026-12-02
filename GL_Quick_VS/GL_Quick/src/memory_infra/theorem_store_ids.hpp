/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once
#include "../parameters.hpp"
#include <cstdint>
#include <type_traits>

namespace gl {
/// @brief A predicate identifier owned by a shared theorem source.
struct StoreNameId { NameId value{0}; };
/// @brief A rule-string identifier owned by a shared theorem source.
struct StoreRuleId { int32_t value{0}; };
static_assert(!std::is_convertible_v<StoreNameId, NameId>);
static_assert(!std::is_convertible_v<StoreRuleId, int32_t>);
}
