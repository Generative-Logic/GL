/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
#include "equivalence_span_pair.hpp"
namespace gl {
namespace tests { struct RuntimeSupportFixture; }

        // Per-mapping result emitted by enumerateEqClassRewrites, consumed by
        // the closure's staging sink:
        //   - rewrittenExpr: wrapLeft + baseExpr + "[" + ",".join(tempList) + "]" + wrapRight
        //   - setEqualities: justifying (from,to) span pairs (only under
        //     trackHistory), ascending by (from,to), duplicates collapsed
        //   - extraLevels  : union of clss per-pair levels across substituted
        //     positions, ascending-unique
        // setEqualities / extraLevels point at loop-local stack buffers inside
        // enumerateEqClassRewrites, live for the duration of the sink call — no
        // heap set. rewrittenExpr is a fresh string built on the per-slot
        // string-tier scratch arena (scratchArenas), spanned only at the
        // synchronous sink(r) call — never crosses the per-mapping ScratchScope
        // rewind (09c Pitfall 4); the sink interns it into a DIFFERENT interner.
        struct EqClassRewrite {
            StrSpan rewrittenExpr;
            const EqClassSpanPair* setEqualities = nullptr;
            int32_t setEqualityCount = 0;
            const int* extraLevels = nullptr;
            int32_t extraLevelCount = 0;
            NameId argIds[ExecutionParameters::MAX_ARITY] = {};   // the product's per-position ids
            int32_t argCount = 0;
        };
}
