/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include <chrono>
namespace gl {
class ProofRunReporter {
public:
/// @brief Bind the proof-run reporting inputs.
/// @details Borrows read-only views of the original block list and theorem records.
/// @param permanentBodies Address-stable blocks of this batch.
/// @param globalTheoremList Published theorem records.
/// @return Constructed reporting interface.
ProofRunReporter(const std::vector<Memory*>& permanentBodies, const std::vector<std::tuple<std::string, std::string, std::string, std::string>>& globalTheoremList);
/// @brief Print the existing completion and memory observations.
/// @details Samples completion time, checks block/witness accounting, writes the established output lines and resets the deload telemetry at the original run-end boundary.
/// @param initialBodyCount Block count recorded before proof execution.
/// @param initialWitnessCounterSum Witness counter sum recorded before execution.
/// @param t0 Existing proof-run start timestamp.
/// @return No value.
void reportCompletion(size_t initialBodyCount, int64_t initialWitnessCounterSum, std::chrono::high_resolution_clock::time_point t0);
/// @brief Name the run in its completion lines.
/// @details The label stands before the colon of `Runtime prover` and
/// `Number proven theorems`: ` (equivalence round)` for a batch's
/// equivalence round, empty for its main run (D-763).
/// @param label The label.
/// @return No value.
void setRunLabel(const std::string& label);
/// @brief The completion lines' label.
/// @details The text `reportCompletion` writes between `Runtime prover` (and
/// `Number proven theorems`) and the colon: what `setRunLabel` set last, empty
/// until then, so a batch's main run keeps its unlabelled lines.
/// @return The label.
const std::string& runLabel() const { return runLabel_; }
private:
const std::vector<Memory*>& permanentBodies;
const std::vector<std::tuple<std::string, std::string, std::string, std::string>>& globalTheoremList;
/// @brief The label of the completion lines.
std::string runLabel_;
}; }
