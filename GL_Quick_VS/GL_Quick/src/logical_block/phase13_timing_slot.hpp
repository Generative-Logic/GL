/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
namespace gl {
#if PHASE13_DEEP_TIMING
        /// @brief Internal Phase 1 and Phase 3 timing categories.
        ///
        /// @details
        /// The active `proveKernel` phase points `phase13TimingRows` at one
        /// private row per worker. Phase helpers and `standardProcessing` add
        /// elapsed nanoseconds to the calling worker's row, avoiding atomic
        /// contention and preserving the phase's scheduling. The rows are
        /// observation-only and are folded only after the phase barrier.
        enum class Phase13TimingSlot : std::size_t {
            claimLoad,
            burstSetup,
            routingMailPull,
            externalOriginAbsorb,
            externalStatementAbsorb,
            internalOriginAbsorb,
            internalStatementAbsorb,
            internalMailClear,
            applyEquivalenceClasses,
            enrichProductsOfRecursion,
            cleanupExpressions,
            dischargeContradiction,
            dischargeToBeProved,
            dischargeContradictionScopes,
            fillMailOut,
            changedClassesClear,
            routingMailCleanup,
            reactToHypothesis,
            sanitizeToBeProved,
            drainDisprovedGoals,
            drainDeadOrBranches,
            freezeResolvedOrBranches,
            drainPendingOrReleases,
            wipeSubtrees,
            sweepAncestorKnownRows,
            quiescenceAndDumps,
            releaseClaim,
            count
        };
inline constexpr std::size_t kPhase13TimingSlotCount =
            static_cast<std::size_t>(Phase13TimingSlot::count);
#endif

}
