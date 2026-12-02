/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
namespace gl {
/// @brief One statement token with its NameMap id resolved once.
        ///
        /// @details `id == 0` means the token was never interned, so it is not
        /// a class member. The span aliases the statement or its token scan.
        struct ResolvedToken {
            StrSpan token;   ///< Token bytes (statement or scan blob).
            NameId id;       ///< Non-minting `NameMap::lookup` result.
        };
}
