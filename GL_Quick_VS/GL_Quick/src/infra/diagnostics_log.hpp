/*
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).

Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
*/

#pragma once

#include <cassert>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <mutex>

namespace gl {

    /// @brief The per-run diagnostics stream for observation-only telemetry
    ///        lines that would otherwise flood the main run log.
    ///
    /// @details
    /// Returns one process-wide append-mode stream backed by
    /// `.debug/run_diagnostics.log`, opened lazily on first use with the
    /// `.debug` directory created if absent. The phase
    /// wall-time lines (`[PHASE2-TIMING]`, `[PHASE13-TIMING]`,
    /// `[PHASE13-DETAIL]`), and the deload telemetry (`[DELOAD]`) write here
    /// so the main run log keeps only the proof-relevant narrative. The
    /// pipeline driver truncates the file at run start, so one file holds one
    /// pipeline run's telemetry across all of its prover processes.
    ///
    /// Every emission site is a single-threaded seam (post-join barrier code
    /// and phase-window closes), except the demand-built rule registration
    /// (`[demand built]`), written by blocks installing rules in parallel,
    /// which writes its lines under `diagnosticsLogMutex`. The lines are observation only — no prover
    /// decision reads them (I-44 discipline).
    ///
    /// @return The open append-mode diagnostics stream.
    /// @invariant Opening the stream never fails silently: an unopenable file
    ///            asserts (Rule 19), never degrades to a discarded stream.
    inline std::ostream& diagnosticsLog() {
        static std::ofstream stream = [] {
            std::filesystem::create_directories(".debug");
            std::ofstream s(".debug/run_diagnostics.log",
                            std::ios::out | std::ios::app);
            assert(s.is_open()
                && "diagnostics log .debug/run_diagnostics.log must open");
            return s;
        }();
        return stream;
    }

    /// @brief The lock of diagnostics lines written by concurrent writers.
    ///
    /// @details
    /// Blocks installing rules in parallel write the `[demand built]` lines,
    /// and parallel workers write executor telemetry. Each such
    /// writer holds this mutex for every
    /// line (or block of lines) it writes, so lines never interleave. The
    /// single-threaded seams need no lock.
    ///
    /// @return The process-wide diagnostics mutex.
    inline std::mutex& diagnosticsLogMutex() {
        static std::mutex mutex;
        return mutex;
    }

}  // namespace gl
