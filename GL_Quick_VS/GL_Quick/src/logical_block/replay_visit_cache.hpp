/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include <cstdint>

namespace gl {

    /// @brief Per-`ReplayVisit` cache of route-6 (`markedGroupAdmits`) groups whose
    ///        non-marker premises are already known at the visit's target scope.
    ///
    /// @details
    /// Zero heap; depends only on `(targetId, mb.lbMemory.markedPremiseGroups)`
    /// and the known statements/classes at `targetId`, all invariant across a
    /// `ReplayVisit`.
    struct MarkedGroupVisitCache {
        static constexpr int32_t kInlineReadyCap = 32;
        /// `-1` uncomputed, `-2` overflowed, `>= 0` exact ready group count.
        int32_t readyCount = -1;
        int32_t readyTextIds[kInlineReadyCap]{};
    };

} // namespace gl
