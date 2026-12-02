/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
namespace gl {
namespace tests { struct RuntimeSupportFixture; }

        /// @brief A selected refuter with its original and canonical identities.
        /// @details All fields are values; no interner or scratch span escapes
        /// matching. The owner retains the original fact's validity.
        struct OrImplicationRefuter {
            int64_t owner;
            NameId scope;
            NameId canonical;
            bool local;
        };
}
