/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
#include "or_implication_refuter.hpp"
namespace gl {
namespace tests { struct RuntimeSupportFixture; }

        /// @brief Bounded selection passed directly to firing materialization.
        /// @details Refuters, source metadata and scope decisions retain the
        /// existing deterministic choices. The record is valid only for immediate
        /// consumption before another operation mutates the block. Ordinary
        /// hypothetical-scope gates remain part of materialization.
        struct OrImplicationSelection {
            int64_t sourceKey;
            NameId lookupScope;
            OrImplicationSource source;
            NameId canonicalSource;
            NameId sourceProofScope;
            NameId premiseScope;
            NameId resultScope;
            OrImplicationRefuter choices[ExecutionParameters::kMaxReducedOrLeaves];
            bool used[ExecutionParameters::kMaxReducedOrLeaves];
            NameId factProofScopes[ExecutionParameters::kMaxReducedOrLeaves];
            int32_t refuted;
            int32_t survivors;
            int32_t headLeaf;
            // The OR source is one of the block's own statements (or its
            // canonical form is local at the lookup scope).
            bool localRule;
            // A used refuting fact is one of the block's own statements.
            bool localPremise;
        };
}
