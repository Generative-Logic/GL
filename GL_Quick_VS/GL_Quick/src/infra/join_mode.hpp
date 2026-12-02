/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once
#include <atomic>

namespace gl { namespace join_mode {

    /// @brief The process-wide switch for a join batch.
    ///
    /// @details
    /// One flag per process, mirroring the running batch's
    /// `ProverParameters::inference_engine` (`InferenceEngine::join`) at the
    /// single-threaded seam that sets it, the batch's parameter load. Every
    /// batch runs in its own process, so the flag holds for the whole run.
    /// Its reader is the chapter walk (`ProofReconstructor::settleChapter`),
    /// which holds no parameters: in a join batch a cited `(=[x,x])` settles
    /// by reflexivity. A process that never sets it runs a batch that is no
    /// join batch.
    ///
    /// @return The flag's storage.
    /// @invariant Written only at single-threaded seams, before the first
    ///            rule is installed; read anywhere.
    /// @see enabled, setEnabled.
    inline std::atomic<bool>& flag() {
        static std::atomic<bool> value{ false };
        return value;
    }

    /// @brief Whether the running batch is a join batch.
    ///
    /// @details
    /// True exactly in a batch whose `inference_engine` is `join`, whose
    /// phases 1 and 3 keep the join's forms; false in every other batch and
    /// in a process that never loaded a batch.
    ///
    /// @return The current switch value.
    /// @see setEnabled.
    inline bool enabled() { return flag().load(std::memory_order_relaxed); }

    /// @brief Set the join engine switch.
    ///
    /// @details
    /// Called where the batch's `inference_engine` is read, before the grid
    /// is built, and by unit tests around the blocks they build.
    ///
    /// @param on Whether the batch is a join batch.
    /// @return Nothing.
    /// @see enabled.
    inline void setEnabled(bool on) { flag().store(on, std::memory_order_relaxed); }


}} // namespace gl::join_mode
