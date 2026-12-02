/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <cstdint>
namespace gl {
/// @brief Read-only values sampled at the post-run mail-reporting boundary.
struct ProverMailUsage {
int64_t mailLogBlocks;
int64_t routingPeak;
int64_t deloadableMailOutPeakBytes;
int64_t routingInFlight;
int dormantBlocks;
bool rollingHistory;
uint64_t committedHistoryBytes;
uint64_t retainedHistoryPeakBytes;
};
}
