/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "../memory_infra/global_memory_manager.hpp"

#include <cstdint>
#include <ostream>

namespace gl {

    /// @brief Whole-process memory census of one batch — the process and
    ///        heap side of the memory playbook.
    ///
    /// @details
    /// The static pools report their own peaks and, since the pool
    /// attribution, which consumer filled them (`GlobalMemoryManager::
    /// attribution`). Everything outside the pools was unmeasured: the malloc
    /// heap above all. This namespace closes that gap with an always-on, cheap
    /// instrument:
    ///
    /// - **Process samples per prover step.** `markPhase` (called at the
    ///   prover's single-threaded seams) reads the operating system's working
    ///   set and private bytes, and — when the build links mimalloc — the
    ///   heap's committed bytes, and folds them into the maxima of the step
    ///   that is ending; `sampleNow` folds an extra sample into the current step
    ///   at a known intra-step high point. It also keeps the main pool's
    ///   attribution step in lock-step (`setAttributionPhase`).
    ///
    /// `writeReport` prints the census once per batch to the diagnostics log
    /// and as markdown tables to the run's memory log, beside the existing pool
    /// tables.
    ///
    /// @invariant Nothing here is a proof input (Rule 16): no prover, deload or
    ///            steward decision reads a census value.
    /// @invariant `markPhase` / `sampleNow` take one internal
    ///            mutex and fixed-size state only — no heap on the sampling
    ///            path.
    /// @see `docs/agentic_swdd/_meta/memory_measurement.md`,
    ///      `GlobalMemoryManager::attribution`.
    namespace memory_census {

        /// @brief One reading of the process's memory counters.
        ///
        /// @details
        /// `workingSetBytes` is the resident set (RAM pages mapped now).
        /// `privateBytes` is the commit charge of private memory (Windows
        /// `PrivateUsage`; Linux `VmData`). `heapCommittedBytes` is mimalloc's
        /// committed-bytes counter, or -1 when the build does not link a
        /// mimalloc that exposes its statistics. `heapLiveBytes` is the live
        /// C++ heap (`heap_profile::liveBytes`), or -1 when the build keeps the
        /// default allocation operators.
        struct ProcessSample {
            int64_t workingSetBytes = 0;
            int64_t privateBytes = 0;
            int64_t heapCommittedBytes = -1;
            int64_t heapLiveBytes = -1;
        };

        /// @brief Read the process's current memory counters.
        ///
        /// @details
        /// One operating-system query (plus one mimalloc statistics copy when
        /// available). Asserts that the query succeeds (Rule 19).
        ///
        /// @return The current reading.
        ProcessSample readProcess();

        /// @brief Lifetime peaks the operating system and the allocator keep
        ///        for the whole process.
        ///
        /// @details
        /// `peakWorkingSetBytes` (Windows `PeakWorkingSetSize`, Linux `VmHWM`),
        /// `peakPrivateBytes` (Windows `PeakPagefileUsage`, Linux `VmPeak`), and
        /// mimalloc's committed peak (-1 when unavailable). These are true
        /// peaks, unlike the per-step maxima, which only see the sampled
        /// instants.
        struct ProcessPeaks {
            int64_t peakWorkingSetBytes = 0;
            int64_t peakPrivateBytes = 0;
            int64_t heapCommittedPeakBytes = -1;
            int64_t pageFaultCount = -1;
        };

        /// @brief Read the lifetime process peaks.
        ///
        /// @return The peaks; asserts the operating-system query succeeds.
        ProcessPeaks readProcessPeaks();

        /// @brief Current committed backing across the four static pools.
        ///
        /// @details Decommitted returned blocks are excluded. Subtracting this
        /// from working set remains an estimate of residency outside the pools:
        /// committed pages may be untouched or trimmed by the operating system.
        ///
        /// @return Current committed bytes of initialized pools.
        int64_t poolTouchedBytes();

        /// @brief Close the current prover step with a process sample and make
        ///        `next` current, for the census and the main pool alike.
        ///
        /// @details
        /// Reads the process counters, folds them into the maxima of the step
        /// that is ending, then switches both the census's current step and
        /// the main pool's attribution step (`staticMemory().
        /// setAttributionPhase`) to `next`. Called at the prover's
        /// single-threaded seams. Thread-safe (one mutex).
        ///
        /// @param next The step now starting; not `PoolPhase::Count`.
        void markPhase(PoolPhase next);

        /// @brief Fold one process sample into the current step's maxima
        ///        without switching the step.
        ///
        /// @details
        /// Used at a known intra-step high point. Thread-safe (one mutex).
        void sampleNow();

        /// @brief Per-step maxima of the process samples.
        ///
        /// @details
        /// Indexed by `PoolPhase`. `samples[s]` counts the readings folded into
        /// step `s`; the other arrays hold the maximum over those readings of
        /// the working set, the private bytes, the working set minus
        /// `poolTouchedBytes()` at that instant (the outside-the-pools
        /// estimate), and the heap's committed bytes (-1 when unavailable).
        struct PhaseMaxima {
            int64_t samples[kPoolPhaseCount] = {};
            int64_t workingSet[kPoolPhaseCount] = {};
            int64_t privateBytes[kPoolPhaseCount] = {};
            int64_t nonPoolWorkingSet[kPoolPhaseCount] = {};
            int64_t heapCommitted[kPoolPhaseCount] = {};
            int64_t heapLive[kPoolPhaseCount] = {};
        };

        /// @brief Snapshot the per-step maxima.
        ///
        /// @return A copy taken under the census mutex.
        PhaseMaxima phaseMaxima();

        /// @brief Print the batch census: diagnostics lines and markdown
        ///        tables.
        ///
        /// @details
        /// Writes, to `diagnostics`, one `[pool-purpose]` line per pool (the
        /// purpose split at the pool's peak and each purpose's own peak), one
        /// `[pool-phase]` line per main-pool step that ran, one
        /// `[process-memory]` line (lifetime process and heap peaks, pool
        /// reservation and touched bytes), one `[process-phase]` line per
        /// sampled step.
        /// Writes the same content as markdown tables to `markdown` (the run's
        /// `.debug/memory_<descriptor>.log`). Called once per batch from the
        /// run-mode teardown. Asserts the streams stay good (Rule 19).
        ///
        /// @param diagnostics The diagnostics log stream.
        /// @param markdown    The run's memory log stream.
        void writeReport(std::ostream& diagnostics, std::ostream& markdown);

        /// @brief Discard all census state (tests only).
        ///
        /// @details
        /// Restores the process-start state — current step `Outside`, zero
        /// maxima — so a unit test can run an independent
        /// scenario. Not called by the pipeline. Does not touch the pools.
        void resetForTest();

    } // namespace memory_census

} // namespace gl
