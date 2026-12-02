/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
namespace gl {

        /// @brief The watch-ledger container type (`Memory::negationLedger`,
        ///        `Memory::goalLedger`).
        using WatchLedger = TypedColdSetMap<int64_t, int64_t>;
}
