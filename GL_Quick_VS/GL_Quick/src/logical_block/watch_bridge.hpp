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

        /// @brief One `equality1` bridge assembled across every class bucket
        ///        visible at a scope — the composed canonical text plus the
        ///        justifying equalities and their cite scopes.
        ///
        /// @details
        /// Filled by `canonicalWatchFormAt`: `text` is the input when
        /// `!changed`; each `eqText[i]` is a `(=[member,canonical])` build
        /// on the caller's out arena in applied-member order. In proof mode,
        /// `eqScope[i]` is its `findEqualityCiteScope` answer copied onto the
        /// same arena. Lookup mode preserves text and locality but leaves
        /// citation scopes empty; such a result is not a proof bridge.
        struct WatchBridge {
            static constexpr int32_t CAP = 4 * ExecutionParameters::MAX_ARITY;
            StrSpan text{};
            bool changed = false;
            bool localEquality = false;
            int32_t eqN = 0;
            StrSpan eqText[CAP];
            StrSpan eqScope[CAP];
        };
}
