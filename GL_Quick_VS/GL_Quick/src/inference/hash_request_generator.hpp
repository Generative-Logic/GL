/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../logical_block/theorem_store.hpp"
#include "hash_rule_index.hpp"
#include "hash_key_builder.hpp"
#include "request_gate_state.hpp"
#include "../logical_block/canonical_member_change.hpp"
#include "../logical_block/unknown_value.hpp"
#include "../infra/rt_tracker.hpp"
namespace gl {
namespace tests { struct HashRequestGeneratorFixture; }
/// @brief The request gates of phase 2 and its per-part work count.
/// @details Owns this algorithm boundary; logical blocks retain their physical
/// stores. Phase 2 matches by the join, which calls the request gates and
/// reports its work through the growth count.
class HashRequestGenerator {
friend struct tests::HashRequestGeneratorFixture;
public:
/// @brief Bind HashRequestGenerator inputs.
/// @details Binds the existing inputs without performing proof work or moving storage.
/// @param parameters Existing parameters interface or settings.
/// @return None; construction binds the supplied references.
HashRequestGenerator(const ProverParameters& parameters);
        /// @brief Most parts one logic block's burst splits into.
        ///
        /// @details A logic block has at most as many parts as processors
        /// (asserted at `Phase2Executor::execute`), and the doom line packs a
        /// part's ordinal into `kDoomLineOrdinalBits` bits.
        static constexpr int kMaxSplitParts = 16384;


/// @brief Read this worker part's growth count.
/// @details Reads or resets the existing request counters at their established boundaries.
/// @return The requested counter value.
static int64_t growthMatchCount() { return g_growthMatchCount; }

/// @brief Reset this worker part's growth count.
/// @details Reads or resets the existing request counters at their established boundaries.
/// @return Nothing.
static void resetGrowthMatchCount() { g_growthMatchCount = 0; }

/// @brief Add a part's work to this worker part's growth count.
///
/// @details
/// The split policy reads one work figure per part (`growthMatchCount`). A
/// part that matched by the join reports the rows its join tried
/// (`JoinFiring::fireBlock`) through this door; the figures of a block's
/// parts sum to the unsplit block's.
///
/// @param work The part's work (`>= 0`).
/// @return Nothing.
/// @invariant Asserts a count that is not negative.
static void addGrowthMatchCount(int64_t work) {
    assert(work >= 0 && "addGrowthMatchCount: work is a count");
    g_growthMatchCount += work;
}

private:
/// @brief Clear a gate summary to the empty-premise state.
        ///
        /// @param state  Summary to clear; the `seenSecondary` array is left
        ///               untouched because `secondaryCount` gates every read.
        /// @post Folding zero premises leaves exactly this state.
        /// @see `foldExprIntoRequestGates` — what runs next.
static inline void resetRequestGateState(RequestGateState& state) {
            state.hypoFound = 0;
            state.hypoValidityId = -1;
            state.nonExemptScopes = 0;
            state.nonExemptValidityId = -1;
            state.secondaryCount = 0;
        }

private:
/// @brief The value one argument of a premise adds to the secondary count:
        ///        the class representative of an ordinary witness, or 0 when the
        ///        argument is no unknown of the firing or a named value.
        ///
        /// @details
        /// The secondary count bounds the unknowns one firing combines, so it
        /// counts values, not names ([D-1037](../../docs/agentic_swdd/40_decisions.md#d-1037)).
        /// The argument's value is the shared per-name answer `unknownValueOf`
        /// at the premise's own scope with the named values not counted: the
        /// name or its class representative there, or 0 when the argument is
        /// no unknown. A value that a statement known at `main` names (a
        /// witness in `LbMemory::namedValueIds`: the value of a compound
        /// operator at arguments that are no unknowns, or of a given function
        /// at a named index) is no unknown either:
        /// the argument is not counted when its name is in the set or when its
        /// representative is
        /// ([D-1038](../../docs/agentic_swdd/40_decisions.md#d-1038),
        /// [D-1039](../../docs/agentic_swdd/40_decisions.md#d-1039)).
        /// The statement registration and the other readers of the cap ask
        /// the same function through `AdmissionPolicy::countPatternOccurrences`
        /// ([D-1040](../../docs/agentic_swdd/40_decisions.md#d-1040)).
        ///
        /// The set is written only in phases 1 and 3 and at the
        /// single-threaded seams; here it is read by a non-minting probe, so
        /// the call stays safe on the shared block that the split parts read in
        /// parallel ([I-83](../../docs/agentic_swdd/30_invariants.md#i-83)).
        ///
        /// @param e    Premise holding the argument.
        /// @param a    Argument position, `0 <= a < e.arity`.
        /// @param body Owning LB — read for `productsOfRecursionIds`, the
        ///             recorded representatives, the representative's name and
        ///             the named values.
        /// @return The id to count (the argument's name or its class
        ///         representative), or 0 when the argument is no unknown.
        /// @invariant Allocates nothing and touches no arena
        ///            ([I-130](../../docs/agentic_swdd/30_invariants.md#i-130)).
        /// @see `foldExprIntoRequestGates` — the caller.
        /// @see `unknownValueOf` (`logical_block/unknown_value.hpp`) — the
        ///      value of one name.
static inline NameId secondaryValueOf(const IntEncodedExpr& e, NameId a,
                                      const Memory& body) {
            assert(a >= 0 && a < e.arity
                && "secondaryValueOf: the argument position lies inside the premise");
            return unknownValueOf(e.argFullId[a], e.argIteration[a], e.validityId, body,
                NamedValues::NotCounted);
        }

private:
/// @brief Fold one premise into a gate summary.
        ///
        /// @details
        /// The single per-premise body of the request gates: `requestGatesPass`
        /// runs it over a whole candidate, one premise at a time.
        ///
        /// The per-argument probes — the `productsOfRecursionIds` membership
        /// and, for an ordinary witness, the recorded class representative
        /// (`secondaryValueOf`) — happen here, once per argument of THIS
        /// premise, which is why folding beats re-scanning the whole candidate.
        /// The secondary dedup collects values: an argument's class
        /// representative, so several names of one value count once.
        ///
        /// @param e               Premise to fold in.
        /// @param state           Summary to advance, in place.
        /// @param body            Owning LB — read for the recursion products,
        ///                        the recorded class representatives and the
        ///                        names (`secondaryValueOf`).
        /// @param mainValidityId  `NameMap::MAIN_ID`; an anchor at this scope is
        ///                        exempt from the hypothesis scope agreement.
        /// @return `false` when @p e is a hypothesis premise at a scope that
        ///         disagrees with one already folded in — the candidate can never
        ///         fire. `true` otherwise; the verdict still needs
        ///         `requestGateStateAccepts`.
        /// @invariant Allocates nothing.
        /// @see `requestGatesPass` — the whole-candidate entry.
        /// @see `secondaryValueOf` — the value one argument counts as.
static inline bool foldExprIntoRequestGates(
                const IntEncodedExpr& e, RequestGateState& state,
                const Memory& body,
                NameId mainValidityId) {
            if (e.isHypo) {
                if (state.hypoFound && e.validityId != state.hypoValidityId)
                    return false;
                state.hypoValidityId = e.validityId;
                state.hypoFound = 1;
            }

            // A main-scope anchor rides along with any hypothesis scope, so it
            // never constrains the agreement and stays out of the count.
            if (!(e.validityId == mainValidityId && e.isAnchor)) {
                if (state.nonExemptScopes == 0) {
                    state.nonExemptScopes = 1;
                    state.nonExemptValidityId = e.validityId;
                }
                else if (state.nonExemptScopes == 1
                         && state.nonExemptValidityId != e.validityId) {
                    state.nonExemptScopes = 2;
                }
            }

            // Secondary values are counted DISTINCT across the whole request:
            // one value, under however many names and in however many
            // premises, is one secondary.
            for (NameId a = 0; a < e.arity; ++a) {
                const NameId id = secondaryValueOf(e, a, body);
                if (id != 0) {
                    bool found = false;
                    for (int s = 0; s < state.secondaryCount; ++s) {
                        if (state.seenSecondary[s] == id) { found = true; break; }
                    }
                    if (!found) {
                        assert(state.secondaryCount
                               < RequestGateState::kMaxSeenSecondary
                            && "foldExprIntoRequestGates: more secondary variables than a rule of the storage cap holds");
                        state.seenSecondary[state.secondaryCount++] = id;
                    }
                }
            }
            return true;
        }

private:
/// @brief The gate verdict over a finished summary.
        ///
        /// @details
        /// Everything the gates decide once the premises are all folded in: the
        /// hypothesis-key length cap and scope agreement, and the
        /// distinct-secondary cap with its `_orint_` widening. Only the rare
        /// over-cap widening path re-reads the premise array, and only to check
        /// that they share one scope and to decode that scope's name.
        ///
        /// @param state           Summary of all @p count premises.
        /// @param exprs           The premises, needed only by the widening path.
        /// @param count           Premise count (`>= 1`).
        /// @param body            Owning LB — read, on the widening path, for the
        ///                        scope name.
        /// @param mainValidityId  `NameMap::MAIN_ID`, unused here but kept in the
        ///                        signature so the two gate entries read alike.
        /// @return `true` when the binding may fire.
        /// @invariant Allocates nothing.
        /// @see `requestGatesPass` — the whole-candidate entry.
inline bool requestGateStateAccepts(
                const RequestGateState& state,
                const IntEncodedExpr* const* exprs, NameId count,
                const Memory& body, NameId mainValidityId) const {
            static_cast<void>(mainValidityId);

            if (state.hypoFound) {
                if (count > parameters.maxLenHypoKey) return false;
                // Every non-exempt premise must sit at the hypothesis scope, so
                // the non-exempt scopes must be a subset of { hypoValidityId }.
                if (state.nonExemptScopes > 1) return false;
                if (state.nonExemptScopes == 1
                    && state.nonExemptValidityId != state.hypoValidityId)
                    return false;
            }

            if (state.secondaryCount > parameters.maxNumberSecondaryVariables) {
                // Scoped widening: the deeper cap applies only when EVERY
                // premise sits at ONE shared validity scope AND that scope is
                // an _orint_ branch. The decode runs only on this rare
                // over-standard-cap path, never on the common accept path.
                if (state.secondaryCount
                    > parameters.maxNumberSecondaryVariablesOrint) {
                    return false;
                }
                const NameId v0 = exprs[0]->validityId;
                for (NameId i = 1; i < count; ++i) {
                    if (exprs[i]->validityId != v0) {
                        return false;
                    }
                }
                if (!containsSpan(body.nameMap.decodeView(v0),
                                  StrSpan("_orint_", 7))) {
                    return false;
                }
            }

            return true;
        }

public:
/// @brief The two request-shape gates: hypothesis-scope consensus and the
        ///        distinct-secondary-variable cap.
        ///
        /// @details
        /// A candidate request is a name-sorted array of premise pointers: the
        /// premises of one complete binding of the join. It must clear two cheap
        /// checks, each of which is a necessary condition for the request to fire:
        ///
        /// 1. **Hypothesis-scope consensus.** All hypothetical premises must share
        ///    one `validityId` — a request straddling two hypothesis scopes can
        ///    never fire. When a hypothesis is present the request may not exceed
        ///    `parameters.maxLenHypoKey`, and every remaining premise must either
        ///    sit at that hypothesis scope or be a `main`-scope anchor.
        /// 2. **Distinct secondary values.** The number of DISTINCT secondary
        ///    values across the whole request may not exceed
        ///    `parameters.maxNumberSecondaryVariables`. An argument contributes
        ///    when it is an ordinary witness (`argIteration > -1`, products of
        ///    recursion excluded); its value is its class representative in the
        ///    classes visible at the premise's scope (the recorded normal
        ///    representative, `secondaryValueOf`), and an argument whose
        ///    representative is no ordinary witness (a name of the goal or of a
        ///    premise, a number, an integration or a forced name) or a product
        ///    of recursion contributes nothing. Dedup is by that value, so one
        ///    value counts once, however many of its names occur and in however
        ///    many premises ([D-1037](../../docs/agentic_swdd/40_decisions.md#d-1037)).
        ///    **Scoped widening:** when every premise sits at ONE shared validity
        ///    scope and that scope is an `_orint_` branch, the cap is
        ///    `parameters.maxNumberSecondaryVariablesOrint` instead (default equal
        ///    to the standard cap = no widening). An `_orint_` branch is where
        ///    predecessor-descent chains mint one extra `it_` witness per level,
        ///    so the widened budget is confined to exactly those scopes; requests
        ///    mixing scopes or outside `_orint_` keep the standard cap.
        ///
        /// The request has no length gate: the join hands in the premises of
        /// one installed rule, of the block or of the theorem store, and a store
        /// theorem may be longer than every key of the block.
        ///
        /// The join runs them on each complete binding.
        ///
        /// The distinct-secondary dedup runs on a stack array sized by
        /// `(MAX_ADMISSION_KEY_ELEMENTS + 2) * MAX_ARITY`, the arguments of
        /// the longest rule the join fires: the distinct count is tiny in
        /// practice (2-3), so a linear insert-if-absent beats a hash set's per-node
        /// allocation on the hottest burst path. Overflow is a loud assert, never a
        /// truncation.
        ///
        /// @param exprs           Premise pointers, name-sorted; pairwise scope
        ///                        comparability is the caller's precondition.
        /// @param count           Premise count (`>= 1`).
        /// @param body            Owning LB — read for `overallHashMemory`'s
        ///                        `productsOfRecursionIds`, the recorded class
        ///                        representatives
        ///                        (`lbMemory.canonicalMemberRepresentatives`) and
        ///                        names (`nameMap`).
        /// @param mainValidityId  `NameMap::MAIN_ID`; anchors at this scope are
        ///                        admitted alongside a hypothesis scope.
        /// @return `true` when the binding may fire; `false` when it can never
        ///         fire and must be dropped.
        /// @invariant Reads only `const` LB state through non-minting probes and
        ///            touches no arena, so it is safe on the shared read-only LB
        ///            that the phase-2 split parts run over in parallel
        ///            ([I-83](../../docs/agentic_swdd/30_invariants.md#i-83));
        ///            the classes and their representatives change only in
        ///            phases 1 and 3.
        /// @invariant Allocates nothing — bounded stack scratch only
        ///            ([I-130](../../docs/agentic_swdd/30_invariants.md#i-130)).
        /// @see `JoinFiring::fireBlock` — the caller.
        /// @see `foldExprIntoRequestGates` + `requestGateStateAccepts` — the core
        ///      this delegates to, one premise at a time.
inline bool requestGatesPass(const IntEncodedExpr* const* exprs,
                                     NameId count, const Memory& body,
                                     NameId mainValidityId) const {

            RequestGateState state;
            resetRequestGateState(state);
            for (NameId i = 0; i < count; ++i) {
                if (!foldExprIntoRequestGates(*exprs[i], state, body,
                                              mainValidityId)) {
                    return false;
                }
            }
            return requestGateStateAccepts(state, exprs, count, body,
                                           mainValidityId);
        }

private:
const ProverParameters& parameters;

        // Per-part work tally: the join's work figure (the rows it tried),
        // added by addGrowthMatchCount. performElem2 resets it to 0 at entry,
        // so it is per part (one performElem2 call == one part); the worker
        // reads it right after the call and the split policy sums a block's
        // parts (D-109).
        // thread_local: no shared write / race. See D-109.
        static thread_local int64_t g_growthMatchCount;
};
}
