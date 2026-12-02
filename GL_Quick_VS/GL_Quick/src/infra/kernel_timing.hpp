/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <string>

namespace gl {

/// @brief Wall seconds of the sequential steps of one post-phase-3 barrier
///        (`ProofBarrier::finish`).
///
/// @details
/// The barrier runs single-threaded after every phase-3 worker has joined.
/// Its steps, in execution order: the mail-log roll and commit sweep
/// (`mail`), the post-join drains inside the seam window (`drain`), the
/// scratch release, steward quiesce and batch byte promotion (`quiesce`),
/// the discharge fold and the discharge of every block that deactivated in
/// the burst (`discharge`), and the discharge hand-over, registry rewrite and
/// head prefetch (`tail`). `total` spans the whole call. Observation only:
/// no prover decision reads these values (the I-44 discipline).
struct BarrierTiming {
    double mail = 0.0;
    double drain = 0.0;
    double quiesce = 0.0;
    double discharge = 0.0;
    double tail = 0.0;
    double total = 0.0;
};

/// @brief Wall seconds of one `Prover::proveKernel` call.
///
/// @details
/// `setup` runs from kernel entry to the phase-1 start (active-set build,
/// reduced-or pre-mint, staging page sets); `phase1`, `phase2` and `phase3`
/// are the three barriered phase windows (`phase2` from the phase-2 start to
/// the phase-3 start, so it includes the Phase 2 scheduler, transfers and
/// finalization); `barrier` is the post-phase-3 barrier; `total` spans the
/// whole call. The kernel keeps its last call in
/// `Prover::lastKernelTiming` and writes the seams as one `[KERNEL-SEAMS]`
/// diagnostics line.
/// Observation only.
struct KernelTiming {
    double setup = 0.0;
    double phase1 = 0.0;
    double phase2 = 0.0;
    double phase3 = 0.0;
    BarrierTiming barrier;
    double total = 0.0;
};

/// @brief Format the `[KERNEL-SEAMS]` diagnostics line of one kernel call.
///
/// @details
/// The phase walls already have their own lines (`[PHASE13-TIMING]`,
/// `[PHASE2-TIMING]`); this line carries the time between them: the kernel
/// setup before phase 1, the barrier after phase 3 with its five steps, and
/// the kernel total, plus the active block count of the call. Fields are
/// `key=value`, seconds with six decimals, no trailing newline; the caller
/// appends the line terminator.
///
/// @param timing The kernel call's wall times.
/// @param activeLogicalBlocks Number of blocks the call swept.
/// @return The complete line without a line terminator.
/// @invariant Every field of @p timing except the phase walls appears once,
///            in a fixed order.
/// @see KernelTiming, BarrierTiming, Prover::proveKernel.
inline std::string formatKernelSeamsLine(const KernelTiming& timing,
                                         std::size_t activeLogicalBlocks) {
    char line[512];
    const int n = std::snprintf(line, sizeof(line),
        "[KERNEL-SEAMS] setup_seconds=%.6f barrier_seconds=%.6f"
        " barrier_mail_seconds=%.6f barrier_drain_seconds=%.6f"
        " barrier_quiesce_seconds=%.6f barrier_discharge_seconds=%.6f"
        " barrier_tail_seconds=%.6f kernel_seconds=%.6f active_logical_blocks=%zu",
        timing.setup, timing.barrier.total, timing.barrier.mail,
        timing.barrier.drain, timing.barrier.quiesce, timing.barrier.discharge,
        timing.barrier.tail, timing.total, activeLogicalBlocks);
    assert(n > 0 && n < static_cast<int>(sizeof(line))
        && "formatKernelSeamsLine: line exceeds its buffer");
    return std::string(line, static_cast<std::size_t>(n));
}

} // namespace gl
