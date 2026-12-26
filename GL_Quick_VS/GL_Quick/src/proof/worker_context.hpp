/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

namespace gl {

/// @brief Identify the calling worker for scratch-arena selection.
/// @details The thread-local value is independent of any prover instance.
/// A value of -1 names the existing single-threaded seam; callers retain
/// their arena-specific reserved-slot selection.
class WorkerContext {
public:
    /// @brief Read the calling thread's worker identity.
    /// @details Reads only thread-local state and allocates no storage.
    /// @return Worker index, or -1 for the single-threaded seam.
    static int coreId() { return coreId_; }

    /// @brief Select the calling thread's worker identity.
    /// @details Worker entry points retain their existing assignments;
    /// this operation neither allocates nor selects an arena itself.
    /// @param coreId Worker index or the existing -1 seam marker.
    /// @return None.
    static void setCoreId(int coreId) { coreId_ = coreId; }

    /// @brief Read whether the calling thread is in a parallel mutation phase.
    /// @details Admission uses this existing thread-local flag to defer ancestor writes.
    /// @return True while the caller is a phase-one or phase-three worker.
    static bool inParallelWorkerPhase() { return inParallelWorkerPhase_; }

    /// @brief Mark entry or exit of a parallel mutation worker.
    /// @details The scheduler retains its existing true/false assignment points.
    /// @param active Whether the current worker is inside the parallel phase.
    /// @return Nothing.
    static void setParallelWorkerPhase(bool active) { inParallelWorkerPhase_ = active; }

    /// @brief Set the immutable registry prefix visible to this finalizer.
    /// @param limit Published row count, or -1 for the ordinary unrestricted view.
    /// @return Nothing; the scheduler restores -1 before Phase 3.
    static void setDemandBuiltReadLimit(int limit) { demandBuiltReadLimit_ = limit; }
    /// @brief Read this worker's registry publication boundary.
    /// @return -1 outside a bounded finalization view.
    static int demandBuiltReadLimit() { return demandBuiltReadLimit_; }
    /// @brief Mark the CPU finalization stage for cross-block write assertions.
    /// @param active Whether the caller is consuming sealed firing records.
    /// @return Nothing.
    static void setPhase2Finalize(bool active) { phase2Finalize_ = active; }
    /// @brief Test whether the caller is in CPU finalization.
    /// @return The worker-local stage marker.
    static bool inPhase2Finalize() { return phase2Finalize_; }

    /// @brief Record the demand-built rule registry count captured at burst start.
    /// @details Workers in a fused burst check newly registered equality
    ///          introductions beyond this bound against their own block's
    ///          expanded implications so sibling bursts never leak across threads.
    /// @param limit Registry entry count at burst start, or -1 outside a fused burst.
    /// @return Nothing.
    static void setBurstStartDemandBuiltCount(int limit) { burstStartDemandBuiltCount_ = limit; }

    /// @brief Read the demand-built rule registry count captured at burst start.
    /// @details Returns -1 outside a fused burst so unfiltered callers see the full registry.
    /// @return The burst-start entry bound, or -1 when unbound.
    static int burstStartDemandBuiltCount() { return burstStartDemandBuiltCount_; }

    /// @brief Bind the blocks the calling thread's grid-build seed task may
    ///        write, or clear the binding.
    ///
    /// @details
    /// The grid build seeds blocks on worker threads; each seed task writes
    /// its own block and, for a goal seed, the block that owns the goal's
    /// numeral (D-650). The sweep binds both before a
    /// task and clears them after it; `seedTaskMayWrite` checks a write
    /// against the binding. Thread-local; allocates nothing.
    ///
    /// @param first  The task's block, or `nullptr` to clear the binding.
    /// @param second The task's second block, or `nullptr` for none.
    /// @return Nothing.
    /// @see seedTaskMayWrite, ProofGridBuilder::prepareBatch.
    static void setSeedTaskBlocks(const void* first, const void* second) {
        seedTaskFirst_ = first;
        seedTaskSecond_ = second;
    }

    /// @brief Whether the calling thread may write @p block under its seed
    ///        task binding.
    ///
    /// @details
    /// True outside a seed task (no binding) and, inside one, for the task's
    /// own blocks only. The deposit door asserts it, so a seed task that
    /// reaches a block outside its binding stops at the write instead of
    /// racing another worker.
    ///
    /// @param block The block about to be written.
    /// @return Whether the write is inside the calling thread's binding.
    /// @see setSeedTaskBlocks.
    static bool seedTaskMayWrite(const void* block) {
        return seedTaskFirst_ == nullptr || block == seedTaskFirst_ || block == seedTaskSecond_;
    }
private:
    static thread_local int demandBuiltReadLimit_;
    static thread_local int burstStartDemandBuiltCount_;
    static thread_local bool phase2Finalize_;
    static thread_local int coreId_;
    static thread_local bool inParallelWorkerPhase_;
    static thread_local const void* seedTaskFirst_;
    static thread_local const void* seedTaskSecond_;
};

} // namespace gl
