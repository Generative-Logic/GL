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

        // One justifying equality as its (from, to) member-name spans — the sink
        // formats "(=[from,to])" and interns it. Sorting these pairs by
        // (from, to) reproduces the former std::set<std::string> order exactly:
        // member names carry no comma, so "(=[from,to])" orders as (from, to).
        struct EqClassSpanPair { StrSpan from; StrSpan to; };
}
