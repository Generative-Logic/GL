/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "scratch_arena.hpp"

namespace gl {


    // `ScratchArena` is `LbArena` on the cold grant path (see
    // scratch_arena.hpp); the bump core lives in lb_arena.cpp. Only the
    // per-slot registry and its process-wide binding are defined here.

    /// @brief Create `slotCount` cold scratch arenas bound to `global`.
    ///
    /// @details
    /// Idempotent for an identical shape (run modes construct several
    /// `Prover`s per process); asserts on a mismatching re-init.
    /// Each slot is default-constructed unbound and then `bind`-ed cold (no
    /// reserve cap; blocks are acquired lazily and released per worker task).
    ///
    /// @param global    Pool the arenas draw blocks from.
    /// @param slotCount Number of worker slots (`logicalCores`).
    /// @param purpose   Pool attribution of every slot arena's blocks; a
    ///                  re-init must repeat it.
    void ScratchArenaRegistry::init(GlobalMemoryManager* global,
                                    unsigned slotCount, PoolPurpose purpose) {
        assert(global != nullptr && global->initialized());
        assert(slotCount >= 1);
        if (initialized()) {
            assert(global == global_
                && slotCount == static_cast<unsigned>(arenas_.size())
                && purpose == purpose_
                && "ScratchArenaRegistry re-init with a different shape — one "
                   "process, one scratch-arena shape");
            return;
        }
        global_ = global;
        purpose_ = purpose;
        for (unsigned i = 0; i < slotCount; ++i) {
            arenas_.emplace_back();
            arenas_.back().setPurpose(purpose);
            arenas_.back().bind(global);
        }
    }

    /// @brief The process-wide scratch-arena registry.
    ///
    /// @details
    /// Production binding for the prover's worker slots. Unit tests build
    /// private `ScratchArenaRegistry` / `ScratchArena` instances over private
    /// pools instead.
    ///
    /// @return The singleton (constructed on first use; `init` it via
    ///         `initScratchArenas` before any scratch allocation).
    ScratchArenaRegistry& scratchArenas() {
        static ScratchArenaRegistry instance;
        return instance;
    }

    /// @brief Initialize the process-wide registry against the process-wide
    ///        pool.
    ///
    /// @details
    /// Thin forwarder to `scratchArenas().init(&staticMemory(), ...)`; carries
    /// the same idempotent-same-shape / assert-on-mismatch contract. Called
    /// by the `Prover` constructor after `initStaticMemory` and
    /// after `logicalCores` is known.
    ///
    /// @param slotCount Number of worker slots (`logicalCores`).
    void initScratchArenas(unsigned slotCount) {
        scratchArenas().init(&staticMemory(), slotCount,
                             PoolPurpose::ScratchString);
    }

    /// @brief The process-wide request-generation scratch-arena registry.
    ///
    /// @details
    /// A second per-slot registry beside `scratchArenas()` — see the header for
    /// why the request generators need scratch isolated from the string arena.
    ///
    /// @return The singleton (constructed on first use; `init` it via
    ///         `initGenScratchArenas` before any request-generation scratch).
    ScratchArenaRegistry& genScratchArenas() {
        static ScratchArenaRegistry instance;
        return instance;
    }

    /// @brief Initialize the process-wide request-generation registry against
    ///        the process-wide pool.
    ///
    /// @details
    /// Thin forwarder to `genScratchArenas().init(&staticMemory(), ...)`; same
    /// idempotent-same-shape / assert-on-mismatch contract as
    /// `initScratchArenas`. Called by the `Prover` constructor right
    /// after `initScratchArenas`.
    ///
    /// @param slotCount Number of worker slots (`logicalCores`).
    void initGenScratchArenas(unsigned slotCount) {
        genScratchArenas().init(&staticMemory(), slotCount,
                                PoolPurpose::ScratchGen);
        workQueueScratchArenas().init(&staticMemory(), slotCount,
                                      PoolPurpose::ScratchGen);
    }

    /// @brief The process-wide work-queue scratch-arena registry.
    ///
    /// @details
    /// Isolated per-worker scratch registry backing `LogicalBlockWorkQueue`
    /// pages and copied deferred-task payloads so inner string/gen scratch
    /// scopes never invalidate queued work items.
    ///
    /// @return The singleton (constructed on first use; initialized alongside
    ///         `genScratchArenas` in `initGenScratchArenas`).
    ScratchArenaRegistry& workQueueScratchArenas() {
        static ScratchArenaRegistry instance;
        return instance;
    }

    /// @brief The process-wide compaction scratch-arena registry.
    ///
    /// @return The singleton (constructed on first use).
    ScratchArenaRegistry& compactionScratchArenas() {
        static ScratchArenaRegistry instance;
        return instance;
    }

    /// @brief Initialize the compaction scratch registry against the
    ///        never-deloaded LB-body pool.
    ///
    /// @param slotCount Number of worker slots.
    void initCompactionScratchArenas(unsigned slotCount) {
        compactionScratchArenas().init(&lbMemory(), slotCount,
                                       PoolPurpose::ScratchGen);
    }

}
