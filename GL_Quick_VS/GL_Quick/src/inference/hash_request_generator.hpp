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
/// @brief Fold one premise into a gate summary.
        ///
        /// @details
        /// The single per-premise body of the request gates: `requestGatesPass`
        /// runs it over a whole candidate, one premise at a time.
        ///
        /// The `productsOfRecursionIds` membership probe — the most expensive
        /// thing the gates do — happens here, once per argument of THIS premise,
        /// which is why folding beats re-scanning the whole candidate.
        ///
        /// @param e               Premise to fold in.
        /// @param state           Summary to advance, in place.
        /// @param prodRecIds      The LB's recursion-product id set; an argument
        ///                        in it is not a secondary variable.
        /// @param mainValidityId  `NameMap::MAIN_ID`; an anchor at this scope is
        ///                        exempt from the hypothesis scope agreement.
        /// @return `false` when @p e is a hypothesis premise at a scope that
        ///         disagrees with one already folded in — the candidate can never
        ///         fire. `true` otherwise; the verdict still needs
        ///         `requestGateStateAccepts`.
        /// @invariant Allocates nothing.
        /// @see `requestGatesPass` — the whole-candidate entry.
static inline bool foldExprIntoRequestGates(
                const IntEncodedExpr& e, RequestGateState& state,
                const TypedColdSet<NameId>& prodRecIds,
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

            // Secondary variables are counted DISTINCT across the whole request:
            // the same it_/int_ variable in several premises is one secondary.
            for (NameId a = 0; a < e.arity; ++a) {
                if (e.argIteration[a] > -1
                 && !prodRecIds.contains(e.argFullId[a])) {
                    const NameId id = e.argFullId[a];
                    bool found = false;
                    for (int s = 0; s < state.secondaryCount; ++s) {
                        if (state.seenSecondary[s] == id) { found = true; break; }
                    }
                    if (!found) {
                        assert(state.secondaryCount
                               < RequestGateState::kMaxSeenSecondary);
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
        /// 2. **Distinct secondary variables.** The number of DISTINCT secondary
        ///    variables across the whole request (`argIteration > -1`, products of
        ///    recursion excluded) may not exceed
        ///    `parameters.maxNumberSecondaryVariables`. Dedup is by `argFullId`, so
        ///    one variable occurring in several premises counts once.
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
        /// `(MAX_EXPRESSIONS + 2) * MAX_ARITY`: the distinct count is tiny in
        /// practice (2-3), so a linear insert-if-absent beats a hash set's per-node
        /// allocation on the hottest burst path. Overflow is a loud assert, never a
        /// truncation.
        ///
        /// @param exprs           Premise pointers, name-sorted; pairwise scope
        ///                        comparability is the caller's precondition.
        /// @param count           Premise count (`>= 1`).
        /// @param body            Owning LB — read for `overallHashMemory`'s
        ///                        `productsOfRecursionIds`.
        /// @param mainValidityId  `NameMap::MAIN_ID`; anchors at this scope are
        ///                        admitted alongside a hypothesis scope.
        /// @return `true` when the binding may fire; `false` when it can never
        ///         fire and must be dropped.
        /// @invariant Reads only `const` LB state and touches no arena, so it is
        ///            safe on the shared read-only LB that the phase-2 split parts
        ///            run over in parallel
        ///            ([I-83](../../docs/agentic_swdd/30_invariants.md#i-83)).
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
            const TypedColdSet<NameId>& prodRecIds =
                body.overallHashMemory.productsOfRecursionIds;
            for (NameId i = 0; i < count; ++i) {
                if (!foldExprIntoRequestGates(*exprs[i], state, prodRecIds,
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
