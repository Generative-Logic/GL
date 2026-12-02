/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "proof_run_reporter.hpp"
#include "../memory_infra/deload_stats.hpp"
#include <iostream>
namespace gl {
/// @brief Bind the proof-run reporting inputs.
/// @details Borrows read-only views of the original block list and theorem records.
/// @param permanentBodies Address-stable blocks of this batch.
/// @param globalTheoremList Published theorem records.
/// @return Constructed reporting interface.
ProofRunReporter::ProofRunReporter(const std::vector<Memory*>& permanentBodies, const std::vector<std::tuple<std::string, std::string, std::string, std::string>>& globalTheoremList) : permanentBodies(permanentBodies), globalTheoremList(globalTheoremList) {}
/// @brief Name the run in its completion lines.
/// @details The label stands before the colon of `Runtime prover` and
/// `Number proven theorems` (D-763).
/// @param label The label.
/// @return No value.
void ProofRunReporter::setRunLabel(const std::string& label) { runLabel_ = label; }
/// @brief Print the existing completion and memory observations.
/// @details Samples completion time, checks block/witness accounting, writes the established output lines and resets the deload telemetry at the original run-end boundary.
/// @param initialBodyCount Block count recorded before proof execution.
/// @param initialWitnessCounterSum Witness counter sum recorded before execution.
/// @param t0 Existing proof-run start timestamp.
/// @return No value.
void ProofRunReporter::reportCompletion(size_t initialBodyCount, int64_t initialWitnessCounterSum, std::chrono::high_resolution_clock::time_point t0) {
    auto t1 = std::chrono::high_resolution_clock::now();
    auto dt = std::chrono::duration<double>(t1 - t0);
    std::cout << "Prover finished." << std::endl;
    std::cout << "Runtime prover" << runLabel_ << ": " << dt.count() << " seconds" << std::endl;
    assert(permanentBodies.size() == initialBodyCount);
    int64_t finalWitnessCounterSum = 0;
    int64_t sourceBlockPeakSum = 0;
    for (const Memory* memory : permanentBodies) {
        finalWitnessCounterSum += memory->startInt;
        sourceBlockPeakSum += memory->parkedSourcePeakBytes;
    }
    assert(finalWitnessCounterSum >= initialWitnessCounterSum);
    std::cout << "[WITNESS-STORAGE] permanent_mints_during_prover="
              << finalWitnessCounterSum - initialWitnessCounterSum
              << " source_container_block_peak_sum_bytes=" << sourceBlockPeakSum
              << std::endl;
    std::cout << "Number proven theorems" << runLabel_ << ": " << globalTheoremList.size() << std::endl;
    // Statification sizing telemetry: the main pool's peak against its
    // reservation (the RAM limit) and block size (see G-52).
    std::cout << "[STATIC-MEMORY] peak blocks in use: "
              << staticMemory().peakBlocksInUse() << " of "
              << staticMemory().totalBlocks() << " ("
              << staticMemory().blockBytes() << " bytes per block)"
              << std::endl;
    // Extent-file occupancy (D-195): live = Σ Dumped
    // raw-LB image bytes, allocated = Σ slab class sizes (alloc/live =
    // internal slack), file = preallocation high-water (file/alloc =
    // free-list + preallocation overhang) — the class-ladder / preallocation
    // tuning inputs. Zero when the extent path is off.
    if (staticMemory().useExtent()) {
        constexpr double kGiBd = 1024.0 * 1024.0 * 1024.0;
        std::cout << "[STATIC-MEMORY] extent file: live "
                  << (static_cast<double>(staticMemory().extentLiveBytes())
                      / kGiBd)
                  << " GiB | allocated "
                  << (static_cast<double>(staticMemory().extentAllocatedBytes())
                      / kGiBd)
                  << " GiB | file "
                  << (static_cast<double>(staticMemory().extentFileBytes())
                      / kGiBd)
                  << " GiB" << std::endl;
    }
    // End-of-batch deload telemetry summary, then reset the process-wide
    // aggregate for the next batch (single-threaded here — the steward is
    // stopped once prove() returns). Pure telemetry (Rule 16 / I-44).
    deloadStats().reportSummary();
    deloadStats().reset();
}
}
