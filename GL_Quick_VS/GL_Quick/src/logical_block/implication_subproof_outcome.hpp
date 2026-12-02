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

        /// @brief Result of one `openImplicationSubproof` call.
        ///
        /// @details
        /// `Known`: the implication's clean compact is already a known
        /// statement at the preparing scope (up to its complete classes), so
        /// no subproof is needed. `Prepared`: the scope for the same payload
        /// was prepared before (goal-qualified on main) and is not opened a
        /// second time. `Refused`: the implication names a construction the
        /// recursion block built over a listed witness
        /// (`Memory::builtOnListedWitnesses`,
        /// I-293), or the block's own goals are all proved
        /// (`ImplicationSubproofs::ownGoalsSettled`,
        /// D-792); nothing is prepared, parked or
        /// opened. `Parked`: an and of the instruction that lists the
        /// implication has a gate element not yet known at the scope or an
        /// ancestor; the implication waits in `rejectedMapSubproof` under
        /// that element (D-406). `Opened`: the
        /// boundary scope was pushed and seeded with the premises and the
        /// head.
        enum class ImplicationSubproofOutcome : uint8_t {
            Known,
            Prepared,
            Refused,
            Parked,
            Opened
        };
}
