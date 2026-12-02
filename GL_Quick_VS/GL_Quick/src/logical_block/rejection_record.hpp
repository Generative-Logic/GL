/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
namespace gl {
namespace tests { struct RuntimeSupportFixture; }

        /// @brief One buffered disintegration-rejection record (interned ids).
        ///
        /// @details
        /// Flat POD over @ref RejectionStore's string interner and sub-arrays:
        /// `varId` (the witness var — the drain's admitted gate), `s1Id` / `s2Id`
        /// (removedU/concreteConstituent, markedExpr), `s3Id` (compactExpr; 0 for the
        /// integration side, which has none), and `[sibStart, sibStart+sibCount)` /
        /// `[levStart, levStart+levCount)` ranges into the sibling-id and level columns.
        struct RejRec {
            int32_t varId, s1Id, s2Id, s3Id;
            int32_t sibStart, sibCount;
            int32_t levStart, levCount;
        };
}
