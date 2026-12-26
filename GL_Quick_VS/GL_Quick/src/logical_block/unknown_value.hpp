/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "canonical_member_change.hpp"
#include <cstdint>
namespace gl {

        /// @brief Whether the named values of a block take part in the
        ///        decision of `unknownValueOf`.
        ///
        /// @details
        /// The named values (`LbMemory::namedValueIds`) are the witnesses that
        /// a statement known at `main` gives as the value of a compound
        /// operator at arguments that are no unknowns
        /// ([D-1038](../../docs/agentic_swdd/40_decisions.md#d-1038))
        /// or as the value of a given function at a named index
        /// ([D-1039](../../docs/agentic_swdd/40_decisions.md#d-1039)).
        /// Every reader of the witness cap does not count them; the one writer
        /// of the set must not read it, so that a named witness does not
        /// qualify a further statement (one application, no chains).
        ///
        /// @see unknownValueOf.
        enum class NamedValues : uint8_t {
            /// A named value is no unknown: the request gate
            /// (`HashRequestGenerator::secondaryValueOf`) and the witness-cap
            /// counter (`AdmissionPolicy::countPatternOccurrences`).
            NotCounted,
            /// The named values are not read: the recorder
            /// (`IntegrationProcessor::recordNamedValue`).
            NotRead
        };

        /// @brief The value a name stands for when it is an unknown at a scope
        ///        of a block: the name itself or its class representative, or
        ///        0 when it is no unknown.
        ///
        /// @details
        /// The one definition of "this name is an unknown", read by every
        /// reader of `maxNumberSecondaryVariables` and by the named-value
        /// recorder
        /// ([D-1040](../../docs/agentic_swdd/40_decisions.md#d-1040)):
        /// the request gate (`HashRequestGenerator::secondaryValueOf`, at the
        /// premise's scope), the witness-cap counter
        /// (`AdmissionPolicy::countPatternOccurrences`, at the scope of the
        /// tested expression) and the recorder
        /// (`IntegrationProcessor::recordNamedValue`, at `main`, for the
        /// arguments of a statement other than its output: the inputs of a
        /// compound operator, or the index of a value read with `in2`, whose
        /// function the recorder tests by its class representative instead).
        ///
        /// A name is a candidate when it is an ordinary witness (@p iteration
        /// > -1, the encoder's own parse of the name, `argumentIterationOf`)
        /// that is no product of recursion (`productsOfRecursionIds`). For a
        /// candidate the value is its class representative in the classes
        /// visible at @p scope: the normal representative recorded in
        /// `LbMemory::canonicalMemberRepresentatives` under
        /// `packStatementKey(name, scope)`. One lookup at the scope sees every
        /// visible class: the complete-view rebuild
        /// (`Canonicalizer::rebuildCanonicalScope`) builds a scope's view from
        /// its parent's complete view and its own classes and records every
        /// member of every class of that view under the scope's own key, the
        /// refresh (`EquivalenceProcessor::refreshCanonicalClasses`) rebuilds
        /// the initialized descendants of a changed scope, and the deposit
        /// door initializes the view of the scope of every statement it takes
        /// (`StatementMemory::addExprToMemoryBlock`, `StatementMemory::addStatement`).
        /// A name without a record, or whose class has no strong member
        /// (normal representative 0), is its own value. A representative
        /// other than the name is an unknown only when it is itself an
        /// ordinary witness (`argumentIterationOf`) and no product of
        /// recursion; a representative that names the value otherwise (a name
        /// of the goal or of a premise, a number, an integration or a forced
        /// name) makes the name no unknown
        /// ([D-1037](../../docs/agentic_swdd/40_decisions.md#d-1037)).
        ///
        /// Under `NamedValues::NotCounted` a value that a statement known at
        /// `main` names is no unknown either: the result is 0 when the name or
        /// its value is in `LbMemory::namedValueIds`. The set holds only
        /// values named at `main`, which every scope sees. Under
        /// `NamedValues::NotRead` the set is not consulted.
        ///
        /// Not being an unknown is a defined result (0), not a failure. The
        /// lookups are non-minting probes of block state that phase 2 does not
        /// change (classes, their representatives and the named values change
        /// only in phases 1 and 3 and at the single-threaded seams), the
        /// decode is a zero-copy view and the parse is lexical, so the call is
        /// safe on the shared block that the split parts of phase 2 read in
        /// parallel ([I-83](../../docs/agentic_swdd/30_invariants.md#i-83)).
        ///
        /// @param name        The name (a NameMap id of @p body).
        /// @param iteration   The name's argument iteration as the encoder
        ///                    stores it (`IntEncodedExpr::argIteration`,
        ///                    `argumentIterationOf`); `-1` when the name is no
        ///                    ordinary witness.
        /// @param scope       The scope whose visible classes decide (a NameMap
        ///                    id of @p body).
        /// @param body        Owning logic block — read for
        ///                    `productsOfRecursionIds`, the recorded
        ///                    representatives, the representative's name and,
        ///                    under `NamedValues::NotCounted`, the named values.
        /// @param namedValues Whether a named value is no unknown
        ///                    (`NotCounted`) or the named values are not read
        ///                    (`NotRead`).
        /// @return The id that stands for the name's value (the name or its
        ///         class representative), or 0 when the name is no unknown.
        /// @invariant Allocates nothing, touches no arena and mints nothing
        ///            ([I-130](../../docs/agentic_swdd/30_invariants.md#i-130)).
        /// @invariant A recorded representative is a minted name (asserted).
        /// @see HashRequestGenerator::secondaryValueOf,
        ///      AdmissionPolicy::countPatternOccurrences,
        ///      IntegrationProcessor::recordNamedValue — the three callers;
        ///      argumentIterationOf, canonicalRecordNormal.
        inline NameId unknownValueOf(NameId name, int32_t iteration, NameId scope,
                                     const Memory& body, NamedValues namedValues) {
            if (!(iteration > -1)) return 0;
            const TypedColdSet<NameId>& prodRecIds =
                body.overallHashMemory.productsOfRecursionIds;
            if (prodRecIds.contains(name)) return 0;
            NameId value = name;
            const int64_t* record = body.lbMemory.canonicalMemberRepresentatives.find(
                packStatementKey(name, scope));
            if (record != nullptr) {
                const NameId representative = canonicalRecordNormal(*record);
                if (representative != 0 && representative != name) {
                    assert(representative >= NameMap::MAIN_ID
                        && representative <= body.nameMap.nameCount()
                        && "unknownValueOf: a recorded representative is a minted name");
                    if (!(argumentIterationOf(body.nameMap.decodeView(representative)).iteration > -1)
                        || prodRecIds.contains(representative)) {
                        return 0;
                    }
                    value = representative;
                }
            }
            if (namedValues == NamedValues::NotCounted) {
                const ColdHashSet<PodKeyStore<int32_t>>& named = body.lbMemory.namedValueIds;
                if (!named.empty() && (named.contains(name) || named.contains(value))) return 0;
            }
            return value;
        }
}
