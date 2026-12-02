/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once
#include <atomic>

namespace gl { namespace history_mode {

    /// @brief The process-wide history switch.
    ///
    /// @details
    /// One flag per process, mirroring the running prover's
    /// `ProverParameters::trackHistory` at the single-threaded seams that set
    /// it (the batch's parameter load, the compressor's entry and exit). The
    /// history write primitives (`addOriginEncoded`, `addOriginId`,
    /// `addMailOriginRecord`, `addMailOutOrigin`, the class lines,
    /// `exprOriginRunReplace`) assert it, so a history byte written while the
    /// batch proves without history fails at its write site instead of being
    /// stored. A process that never sets it writes history, as before.
    ///
    /// @return The flag's storage.
    /// @invariant Written only at single-threaded seams; read anywhere.
    /// @see enabled, setEnabled.
    inline std::atomic<bool>& flag() {
        static std::atomic<bool> value{ true };
        return value;
    }

    /// @brief Whether proof history may be written now.
    ///
    /// @details
    /// True unless the running batch proves with `trackHistory` off and is
    /// outside the compressor (which keeps its own history).
    ///
    /// @return The current switch value.
    /// @see setEnabled.
    inline bool enabled() { return flag().load(std::memory_order_relaxed); }

    /// @brief Set the history switch.
    ///
    /// @details
    /// Called where the prover's `trackHistory` is decided: after the batch
    /// configuration is read and when the compressor enters or leaves its
    /// history-tracking phase.
    ///
    /// @param on Whether history may be written.
    /// @return Nothing.
    /// @see enabled.
    inline void setEnabled(bool on) { flag().store(on, std::memory_order_relaxed); }

}} // namespace gl::history_mode
