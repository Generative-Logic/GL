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

        /// @brief Parse result of one hypo validity name — the parent-scope
        ///        slice plus the deduplicated `_var<i>_` payload variables.
        ///
        /// @details
        /// Filled by @ref parseHypoScopeVars. Every span ALIASES the parsed
        /// `validityName`'s bytes — the caller guarantees those bytes stay
        /// mint-stable for as long as the spans are read (`reactToHypo`
        /// parses an owned per-row `ScratchString` copy for exactly this
        /// reason). Stack-and-parameter object only, never stored (I-116).
        ///
        /// `vars` holds the variables in INSERTION (payload) order after a
        /// content dedup; consumers read it as a membership set (`contains` /
        /// `empty` only), so the set order of the retired
        /// `std::set<std::string>` is unobservable and no sort is kept. The
        /// capacity is `ExecutionParameters::MAX_ARITY`: the only producer of
        /// hypo validity names (`disintegrateExprHypothetically`) writes a
        /// deduplicated subset of ONE expression's `ce::getArgs` arguments,
        /// and arity is capped at `MAX_ARITY` (`getArgsSpans` asserts the same
        /// bound).
        ///
        /// @invariant Spans point into the parsed name; they die with it.
        /// @see parseHypoScopeVars, reactToHypo,
        ///      `prover.cpp::disintegrateExprHypothetically` — the producer.
        struct HypoScopeParse {
            /// @brief The scope prefix before the `_boundary_` that opens the
            ///        hypo payload — `[0, posBoundary)` of the parsed name.
            StrSpan parentValidity;
            /// @brief Deduplicated payload variables, insertion order.
            StrSpan vars[ExecutionParameters::MAX_ARITY];
            /// @brief Number of live entries in `vars`.
            int32_t varCount = 0;
        };
}
