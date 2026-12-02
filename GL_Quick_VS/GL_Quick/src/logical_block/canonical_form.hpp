/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
namespace gl {
/// @brief Result of `canonicalFormAtScope` — the class-canonical
        ///        form of a statement plus the equality1 justifier tail for
        ///        the substitutions actually applied.
        ///
        /// @details Stack-and-parameter value (the I-116 span discipline):
        /// `text` and each `eqJust` span alias bytes on the caller's out
        /// arena, valid until the caller's enclosing scratch-scope rewind.
        struct CanonicalForm {
            StrSpan text{};       ///< Canonical form; aliases the input when `!changed`.
            bool changed = false; ///< Whether any substitution applied.
            /// The canonical text's NameMap id when the caller asked for the
            /// deposit door's known-form refusal (`rejectKnownDeposit`) and
            /// that text is known at the scope or an ancestor; the equality
            /// evidence below is then left empty. 0 otherwise.
            NameId knownDeposit = 0;
            int32_t eqN = 0;      ///< Justifier count below.
            /// `(=[member,canonical])` fresh builds on the caller's out
            /// arena, one per applied substitution pair, ascending by
            /// member name.
            StrSpan eqJust[ExecutionParameters::MAX_ARITY];
            /// Per justifier: whether the applied equality is a LOCAL
            /// statement of this LB (`appliedEqualityIsLocal`) — the
            /// rewritten form is a local derivation iff any entry is true.
            bool eqLocal[ExecutionParameters::MAX_ARITY] = {};
        };
}
