/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../compiler/compiled_definition_registry.hpp"
namespace gl {
/// @brief Register unary sources and qualify their existing integration demands.
/// @details Owns the registration operations while Memory retains physical storage.
class UnaryRuleMemory {
public:
/// @brief Bind definitions used by unary-rule demand matching.
/// @details Source and consumer records remain in the supplied logical block.
/// @param definitions Read-only operator configurations and type metadata.
/// @return Constructed unary source-memory interface.
UnaryRuleMemory(const CompiledDefinitionRegistry& definitions);

/// @brief Match a unary head against an existing integration demand.
        /// @details Only the witness variable becomes u_marker in the matching
        /// view; exactly one non-u_ digit variable remains. All fixed arguments,
        /// repetitions and polarity retain their ordinary classifications.
        /// @param head Rule head with its bound variables unchanged.
        /// @param demand Stored marked integration demand.
        /// @param mapping Caller array of MAX_ARITY replacements, valid on success.
        /// @param mappingCount Receives the successful replacement count.
        /// @param witness Receives the head's witness variable on success.
        /// @return True exactly when the CNFE head conditions match.
        /// @invariant Matching does not publish a fact, rule or admission key;
        /// returned views borrow the caller's head and demand storage.
bool matchUnaryAdmissionHead(StrSpan head, StrSpan demand,
            StrReplacement* mapping, int32_t& mappingCount, StrSpan& witness);

/// @brief Index a rule as a consumer for one existing demand.
        /// @details Matching rules enter the consumer-premise index once; exact
        /// demand keys retain the scope needed to test a proposed composition.
        /// @param mb Resident owning block.
        /// @param ruleId Existing composition rule ordinal.
        /// @param demandKey Existing integration admission key.
        /// @return Whether this rule can serve the demand under CNFE matching.
bool indexUnaryCompositionDemand(Memory& mb, int32_t ruleId, int64_t demandKey);

/// @brief Wake installed consumer rules for newly observed demands.
        /// @details The signed head index limits candidates. Removed demand
        /// receipts retire so a reintroduced demand creates a fresh wake event.
        /// @param mb Resident owning block with current admission maps.
        /// @return Nothing; eligible existing consumers enter the pending queue.
void wakeUnaryCompositionDemands(Memory& mb);

/// @brief Register an actual implication as a composition producer or consumer.
/// @details Normalizes the ordered premise chain and head, extracts signed head and premise signatures, and forwards to `rememberUnaryImplicationPrecomputed`. Canonical endpoint identity remains distinct from its exact proof citation.
/// @param mb            Owning block.
/// @param premises      Registered ordered premise run.
/// @param premiseCount  Number of registered premises.
/// @param head          Registered head atom span.
/// @param proof         Exact installed copy expression.
/// @param parent        Exact owning rule before multiplication.
/// @param scope         Original validity scope.
/// @param levels        Sorted supporting levels.
/// @param levelCount    Number of supporting levels.
/// @param local         Whether installation belongs to local rule pools.
/// @param sharedArrival Whether support is owned by a shared theorem source.
/// @return Nothing.
void rememberUnaryImplication(Memory& mb, const StrSpan* premises, int premiseCount, StrSpan head,
            StrSpan proof, StrSpan parent, StrSpan scope, const int* levels, int32_t levelCount,
            bool local, bool sharedArrival = false);

/// @brief Register an implication with precomputed normalized composition endpoints.
/// @details Fast twin of `rememberUnaryImplication` for precompiled theorem-store arrivals, skipping `normalizeCompositionChain` and signature extraction. Records active source ownership, inserts new rules into `store.heads`, and indexes qualifying unary rules against open entries in `admissionMapIntegration` (`store.consumerDemands`, `store.premises`) and `intToBeProved` (`store.consumerGoals`, `store.premises`).
/// @param mb              Owning block.
/// @param normPremise     Pre-normalized premise text.
/// @param premiseCount    Premise count.
/// @param normHead        Pre-normalized head text.
/// @param headSigCore     Normalized head universal core name.
/// @param headSigArityNeg Packed head `(2 * arity + negated)`.
/// @param premSigCore     Normalized sole premise universal core name (or empty).
/// @param proof           Exact copy expression text.
/// @param parent          Exact owning rule text before multiplication.
/// @param scope           Original validity scope.
/// @param levels          Sorted supporting levels.
/// @param levelCount      Number of supporting levels.
/// @param local           Whether installation belongs to local rule pools.
/// @param sharedArrival   Whether support is an index-free shared-source arrival.
/// @return Nothing.
void rememberUnaryImplicationPrecomputed(Memory& mb, StrSpan normPremise, int premiseCount,
            StrSpan normHead, StrSpan headSigCore, int32_t headSigArityNeg,
            StrSpan premSigCore,
            StrSpan proof, StrSpan parent, StrSpan scope, const int* levels, int32_t levelCount,
            bool local, bool sharedArrival = false);

/// @brief Decide whether a cached unary rule has a currently usable support.
/// @details Independently installed and already composed rules remain available.
/// A shared-only input requires a surviving shared copy, or another active source
/// with the same normalized endpoints, scope and supporting levels. No history
/// or source record is erased, and the existing proof citation remains stable.
/// @param mb Resident owning block.
/// @param ruleId Existing normalized unary rule ordinal.
/// @return True for an available support; false for a withdrawn shared-only input.
/// @invariant Reads installation ownership, never proof history.
bool unaryRuleAvailable(const Memory& mb, int32_t ruleId) const;

/// @brief Retire the roots owned by a removed implication.
/// @details The next drain rebuilds derived closure from remaining roots.
/// @param mb Owning block.
/// @param parent Removed owning rule.
/// @param scope Its exact validity.
/// @return Nothing.
void forgetUnaryImplication(Memory& mb, StrSpan parent, StrSpan scope);

/// @brief Enter an enrolled unary consumer into the premise join index.
/// @details The key is the premise's signed operator signature, the
/// value the rule id; runs are sorted and unique, so a consumer
/// enrolled by both a demand and a goal is indexed once.
/// @param mb Resident owning block.
/// @param ruleId Existing unary composition rule ordinal.
/// @return Nothing.
/// @invariant The rule has exactly one premise.
void indexUnaryConsumerPremise(Memory& mb, int32_t ruleId);

/// @brief Match a unary head against an open goal the way CNFE does.
/// @details Same sign, operator and arity; every fixed `u_` argument
/// equals the goal's argument at its position; exactly one bound
/// variable, at a `(1)` definition slot.
/// @param head Rule head with its bound variables unchanged.
/// @param goal Goal statement as registered, without `u_` prefixes.
/// @return Whether the head can establish the goal up to its constant.
/// @invariant Pure predicate; creates nothing.
/// @see checkNecessityForEquality.
bool matchUnaryGoalHead(StrSpan head, StrSpan goal);

/// @brief Enroll a consumer whose head can establish an open goal.
/// @details The goal-side twin of `indexUnaryCompositionDemand`
/// (D-469): the rule's premise enters the join
/// index once and the goal key stays with the rule for the open-goal
/// check of each proposed composition.
/// @param mb Resident owning block.
/// @param ruleId Existing composition rule ordinal.
/// @param goalKey Packed key of an open goal in `intToBeProved`.
/// @return Whether CNFE matching and comparable scopes permit it.
/// @see matchUnaryGoalHead.
bool indexUnaryCompositionGoal(Memory& mb, int32_t ruleId, int64_t goalKey);

/// @brief Wake installed consumer rules for newly observed goals.
/// @details Goals are walked in sorted order; a removed goal's receipt
/// retires, so a goal registered again wakes its consumers again.
/// @param mb Resident owning block with its current goal registry.
/// @return Nothing; eligible existing consumers enter the pending queue.
void wakeUnaryCompositionGoals(Memory& mb);

/// @brief Whether a consumer rule still serves an open demand or goal at a compatible scope.
/// @details Checks that at least one enrolled demand (`!isGoal`) or goal (`isGoal`) in the
/// consumer's run remains live in `admissionMapIntegration` or `intToBeProved`, with a scope
/// comparable to @p scopeId whose deeper end phase 3 does not ignore.
/// @param mb      Resident owning block.
/// @param ruleId  Consumer rule ordinal.
/// @param scopeId Scope of the proposed composition.
/// @param isGoal  True to inspect open goals; false to inspect open integration demands.
/// @return True iff at least one open matching demand or goal remains active.
/// @invariant Read-only; allocates and mints nothing.
/// @see unaryCompositionGoalOpen, UnaryIntegrationProcessor::drainUnaryComposition.
static bool unaryConsumerHasOpenEntry(const Memory& mb, int32_t ruleId, NameId scopeId, bool isGoal);

/// @brief Whether a goal-enrolled consumer still serves an open goal.
/// @details One of its goals must still be registered, with a scope
/// comparable to the composition scope whose deeper end phase 3 does
/// not ignore.
/// @param mb Resident owning block.
/// @param ruleId Consumer rule ordinal.
/// @param scopeId Scope of the proposed composition.
/// @return Whether the composition serves at least one open goal.
bool unaryCompositionGoalOpen(Memory& mb, int32_t ruleId, NameId scopeId);
private:
/// @brief Index a consumer rule for either one live integration demand or one live goal.
/// @details Shared implementation of `indexUnaryCompositionDemand` (`isGoal == false`) and
/// `indexUnaryCompositionGoal` (`isGoal == true`), preserving exact scope, head-matching, and
/// premise-indexing checks.
/// @param mb       Resident owning block.
/// @param ruleId   Existing unary composition rule ordinal.
/// @param entryKey Packed `StatementKey` in `admissionMapIntegration` or `intToBeProved`.
/// @param isGoal   True for goal enrollment; false for demand enrollment.
/// @return True when @p ruleId matched and was enrolled for @p entryKey.
bool indexUnaryConsumerEntry(Memory& mb, int32_t ruleId, int64_t entryKey, bool isGoal);

/// @brief Enroll matching unary consumers for one newly observed demand or goal key.
/// @details Records @p key in `observedDemands` or `observedGoals` when new, resolves matching
/// head families, calls `indexUnaryConsumerEntry`, and pushes newly triggered consumers to `pending`.
/// @param mb     Resident owning block.
/// @param key    Packed demand or goal key.
/// @param isGoal True for goal wake; false for demand wake.
/// @return Nothing.
void wakeUnaryConsumerKey(Memory& mb, int64_t key, bool isGoal);
const CompiledDefinitionRegistry& definitions;
};
}
