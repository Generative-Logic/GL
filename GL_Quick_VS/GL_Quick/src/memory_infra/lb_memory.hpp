/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "arena_vector.hpp"
#include "paged_vector.hpp"
#include "cold_string_table.hpp"
#include "cold_hash_map.hpp"
#include "typed_cold_map.hpp"
#include "hash_memory.hpp"
#include "int_encoded_expr.hpp"
#include "shared_expression_list.hpp"
#include "mail_types.hpp"
#include "cold_mail.hpp"
#include "changed_classes_buffer.hpp"
#include "eq_class_name_caches.hpp"
#include "deloadable_mail_out.hpp"
#include "or_implications.hpp"
#include "or_implication_match_index.hpp"
#include "existence_lookup_indexes.hpp"
#include "canonical_use_index.hpp"
#include "unary_composition_store.hpp"
#include "contradiction_fact_index.hpp"
#include "own_join_rule_index.hpp"
#include "processed_or_lookup.hpp"
#include "join_rule_store.hpp"

#include <cassert>
#include <cstdint>

namespace gl {

    /// @brief One validity scope's place in the per-LB scope forest: its
    ///        immediate parent id and its own payload sub-id.
    ///
    /// @details
    /// The flat per-id node of `NameMap`'s validity metadata — the
    /// parent-pointer forest that replaced the jagged stack/ancestor lists.
    /// `parentId == 0` marks a root (`"main"` and any flat `encode` root); a
    /// non-root's own `_boundary_` payload sub-id is `ownSubId`. Ancestor and
    /// payload-stack queries walk the `parentId` chain. The node is 8 bytes
    /// (two `NameId`s), trivially copyable, streamed verbatim on deload.
    struct ValidityNode {
        NameId parentId;
        NameId ownSubId;
    };

    /// @brief Cached unary contraposition rule compiled from an active
    ///        single-premise `joinRules` record for `EquivalenceProcessor`.
    struct UnaryContraCachedRule {
        int32_t ruleIndex = -1;
        int32_t origImplId = 0;
        int32_t patArity = 0;
        int32_t patNegation = 0;
        int32_t boundCount = 0;
        int32_t premOff = 0;
        int32_t premLen = 0;
        int32_t headOff = 0;
        int32_t headLen = 0;
        NameId validityId = 0;
        NameId patNameId = 0;
        int8_t argSlot[ExecutionParameters::MAX_ARITY]{};
        int32_t argOff[ExecutionParameters::MAX_ARITY]{};
        int32_t argLen[ExecutionParameters::MAX_ARITY]{};
        int32_t boundOff[ExecutionParameters::MAX_ARITY]{};
        int32_t boundLen[ExecutionParameters::MAX_ARITY]{};
        int32_t headArity = 0;
        int32_t negHeadNegation = 0;
        int32_t headPredOff = 0;
        int32_t headPredLen = 0;
        int32_t headArgOff[ExecutionParameters::MAX_ARITY]{};
        int32_t headArgLen[ExecutionParameters::MAX_ARITY]{};
        int8_t headArgSlot[ExecutionParameters::MAX_ARITY]{};
        uint8_t headFlat = 0;
    };
    static_assert(ExecutionParameters::MAX_ARITY <= 64,
                  "UnaryContraCachedRule diffMask requires MAX_ARITY <= 64");

    /// @brief Cached flat `u_`-free known statement row backing incremental
    ///        `EquivalenceProcessor::deriveUnaryRuleContrapositions`.
    ///
    /// @details Fixed-size trivially-copyable record populated incrementally
    ///          from `Memory::intKnownStatements` (including rows pruned from
    ///          `intEncodedStatements` under `[I-58]`) so contraposition scans
    ///          only newly inserted known keys per burst.
    struct UnaryContraKnownHead {
        NameId nameId = 0;
        NameId originalId = 0;
        int32_t arity = 0;
        int32_t negation = 0;
        NameId argFullId[ExecutionParameters::MAX_ARITY]{};
    };

    /// @brief One integration trial: a gated integration admission made in
    ///        its own trial scope until its gate elements are known there.
    ///
    /// @details
    /// The record of `LbMemory::integrationTrials`
    /// (D-481), keyed by the packed
    /// `(canonical source, parent scope)` pair of the existence whose
    /// admission is on trial. `trialScope` is the minted
    /// `<parent>_boundary_integration_<names>` scope, `<names>` the witnesses
    /// the admission mints; `source` names the concrete source text the
    /// promotion admits at the parent; `generation`, `integrationDepth` and
    /// `flags` are the source's replay metadata, with the park-flag layout
    /// (2: integration construction, 4: OR disintegration allowed, 8:
    /// inherited relay source).
    ///
    /// The gate elements are NameMap ids of the fully fixed non-implication
    /// elements of the gated instructions, each filled argument replaced by
    /// the new name filling it. They are grouped per gated instruction: group
    /// `g` covers `gates[groupEnd[g - 1] .. groupEnd[g])` (from 0 for
    /// `g == 0`). The trial passes when every gate of one group is known at
    /// the trial scope. A passed record stays as the parent's receipt: the
    /// promotion admits at the parent the witnesses and expressions listed in
    /// `LbMemory::integrationTrialContents` under `trialScope` —
    /// `witnessCount` witnesses, then `expressionCount` expressions.
    ///
    /// Every field is a 32-bit integer and unused slots stay zero, so the
    /// record is padding-free and its deload bytes are a pure function of its
    /// content.
    ///
    /// @see LbMemory::integrationTrials, ScopeSyntax::atOrBelowIntegrationTrial.
    struct IntegrationTrialRec {
        /// @brief `status`: the gate is not yet known at the trial scope.
        static constexpr int32_t kOpen = 0;
        /// @brief `status`: the gate became known; the parent admits the source.
        static constexpr int32_t kPassed = 1;
        /// @brief Capacity of `groupEnd` — gated instructions per trial.
        static constexpr int32_t kMaxGroups = 64;
        /// @brief Capacity of `gates` — gate elements per trial.
        static constexpr int32_t kMaxGates = 128;

        NameId trialScope = 0;
        NameId source = 0;
        int32_t status = kOpen;
        int32_t generation = 0;
        int32_t integrationDepth = 0;
        int32_t flags = 0;
        int32_t groupCount = 0;
        int32_t groupEnd[kMaxGroups] = {};
        NameId gates[kMaxGates] = {};
        int32_t witnessCount = 0;
        int32_t expressionCount = 0;
    };

    /// @brief One wanted statement of goal back tracking: the record of
    ///        `LbMemory::goalBacktrackWanted`.
    ///
    /// @details
    /// Keyed by `packInt32Pair` of the statement's text (`valueInterner` id,
    /// high half) and its scope (NameMap id, low half). The text is a positive
    /// flat predicate application or a positive equality with every argument
    /// in the canonical form of the scope's classes, an equality with its two
    /// sides in byte order, so `(=[a,b])` and `(=[b,a])` are one record.
    /// `step` is 0 for an open goal and n + 1 for an equality raised by a
    /// served catcher of a step-n statement; `retired` is 1 once the
    /// statement retired: it became known at its scope, its canonical form
    /// under the scope's present classes is no longer its text, or its block
    /// has no open goal left. The four marks record how far
    /// its search visited the rules: the block's own chains up to
    /// `ownChainMark` (with `HashMemory::originalsErasedChains` at that time
    /// in `ownErasedAtMark`) and the received theorem-store chains up to
    /// `storeChainMark` (with `Memory::theoremStoreRefills` at that time in
    /// `storeRefillsAtMark`).
    ///
    /// Every field is a 32-bit integer, so the record is padding-free and its
    /// deload bytes are a pure function of its content.
    ///
    /// @see GoalBacktrack::wantStatement, GoalBacktrack::searchWanted.
    struct GoalBacktrackWanted {
        int32_t step = 0;
        int32_t retired = 0;
        int32_t ownChainMark = 0;
        int32_t ownErasedAtMark = 0;
        int32_t storeChainMark = 0;
        int32_t storeRefillsAtMark = 0;
    };

    /// @brief One one-shot catcher of goal back tracking: the record of
    ///        `LbMemory::goalBacktrackCatchers`.
    ///
    /// @details
    /// Keyed by the catcher's rule owner, `packRuleOwner` of its identity text
    /// (`ruleInterner` id, high half) and its install scope (NameMap id, low
    /// half): the owner of its join records. `wanted` is the key of the
    /// wanted statement it serves (`LbMemory::goalBacktrackWanted`, same
    /// scope); `spent` is 1 once its rules were removed (after its first
    /// firing, or when its wanted statement retired), so it is never
    /// installed again.
    ///
    /// Two 32-bit fields after the 64-bit key leave no padding.
    ///
    /// @see GoalBacktrack::installCatcher, GoalBacktrack::spendCatcher.
    struct GoalBacktrackCatcher {
        int64_t wanted = 0;
        int32_t spent = 0;
        int32_t reserved = 0;
    };

    /// @brief One waiting premise of goal back tracking: the record of
    ///        `LbMemory::goalBacktrackWaiting`.
    ///
    /// @details
    /// One record per missing premise P, scope and wanted statement: keyed by
    /// `packInt32Pair` of the identity text (`valueInterner` id of P's
    /// canonical text, a space and the wanted statement's text, high half;
    /// `GoalBacktrack::waitingKey`) and the scope (NameMap id, low half), so
    /// two wanted statements that ask for one premise have two records.
    /// `premise` is the `valueInterner` id of P; `markedKey` that of K, P with
    /// `marker` at its output slot; `value` that of the value P has there;
    /// `wanted` the key of the wanted statement whose catcher gave P, `step`
    /// that statement's step; `filed` is 1 once the goal back tracking
    /// admission of K was filed for a parked source (it is removed when the
    /// last filed record of K at the scope is resolved or dropped).
    ///
    /// The 64-bit field first and six 32-bit fields (the last one reserved)
    /// leave no padding.
    ///
    /// @see GoalBacktrack::serveMissingPremise, GoalBacktrack::reviewAtPhase3End,
    ///      GoalBacktrack::releaseAdmission.
    struct GoalBacktrackWaiting {
        int64_t wanted = 0;
        int32_t premise = 0;
        int32_t markedKey = 0;
        int32_t value = 0;
        int32_t step = 0;
        int32_t filed = 0;
        int32_t reserved = 0;
    };

    /// @brief Kind of one listed expression of an integration trial: a
    ///        statement.
    static constexpr int32_t kIntegrationTrialStatement = 0;
    /// @brief Kind of one listed expression of an integration trial: an
    ///        implication extracted as a rule.
    static constexpr int32_t kIntegrationTrialRule = 1;

    // The blob-map equivalenceClassesMap stores EquivalenceClass records keyed by
    // a validity id; the record type is named only in TypedCold's member
    // templates (defined in memory.hpp), so a forward declaration suffices here.
    struct EquivalenceClass;
    struct CompactExpansionRec;

    /// @brief The growable per-LB aggregate of statified containers — the
    ///        unit the static memory hierarchy manages and the deload format
    ///        serializes.
    ///
    /// @details
    /// One `LbMemory` bundles the LB's `LbArena` (its bump arena) with every
    /// container that has migrated onto static memory. Its growth contract is
    /// the user-required core of the statification design
    /// (D-174): adding a future container is ONE new
    /// member + ONE appended `ContainerTag` + ONE line in each
    /// `visitContainers` overload — the deload file format (a per-tag
    /// directory + tag-ordered element streams) and all machinery built on
    /// the visitor never restructure.
    ///
    /// Declaration order is load-bearing: `manager` (the arena) is declared
    /// FIRST so the containers (declared after it) destruct before the arena
    /// whose blocks back their storage.
    ///
    /// @invariant `ContainerTag` is append-only: tags are never renumbered,
    ///            reordered, or reused — they are the on-disk identity of each
    ///            container in the deload directory.
    /// @invariant `visitContainers` enumerates members in ascending tag
    ///            order; the deload directory and payload follow that order.
    /// @see `lbdeload::dumpLbMemory` / `lbdeload::loadLbMemory`
    ///      (`memory_infra/lb_deload.hpp`), `ArenaVector`, `LbArena`.
    struct LbMemory {
        /// @brief Append-only on-disk identity of each statified container.
        ///
        /// @details
        /// A `ColdStringTable` contributes TWO tags — its lengths column and
        /// its content bytes (D-153); the table itself
        /// is not visited.
        enum class ContainerTag : uint32_t {
            IntEncodedStatements = 0,
            IntLocalEncodedStatements = 1,
            IntLocalEncodedStatementsDelta = 2,
            IntExternalStatements = 3,
            TemplateStringLengths = 4,
            TemplateStringBytes = 5,
            ValueStringLengths = 6,
            ValueStringBytes = 7,
            OriginStringLengths = 8,
            OriginStringBytes = 9,
            RuleStringLengths = 10,
            RuleStringBytes = 11,
            LbStateStringLengths = 12,
            LbStateStringBytes = 13,
            NameStringLengths = 14,
            NameStringBytes = 15,
            SubStringLengths = 16,
            SubStringBytes = 17,
            ValidityNodes = 18,
            IntValidityNamesToFilter = 19,
            IntAxedVariables = 20,
            // 21 and 22 are retired mail-permission container tags.
            PendingWipeScopes = 23,
            OrDisjunctCountKeys = 24,
            OrDisjunctCountValues = 25,
            // 26 and 27 are retired integrationStartIntMap container tags.
            IntLocalEncodedStatementsSet = 28,
            IntWeakVariables = 29,
            IntegrationPrepared = 30,
            IntegrationPreparedMarker = 31,
            ExpandedImplications = 32,
            IntKnownStatementsKeys = 33,
            IntKnownStatementsValues = 34,
            // Batch 2: set-valued int maps on the cold-map SET form
            // (ColdSetMap = HashMap<.., SetValueStore<int>>). Each is THREE
            // tags (key, run-start, value), the key tag first so reload loads
            // keys + rebuilds the index before the parallel columns.
            //
            // Tags 35-37 are RETIRED: they named intToBeProved, which now lives
            // in the persistent (never-deloaded) pool as a direct Memory member
            // (Memory::intToBeProved) so the deactivation survey reads it while
            // the main arena is deloaded. Append-only tags are never reused or
            // renumbered, so 35-37 stay reserved; the surviving Batch-2 set maps
            // (intStatementLevelsMap 38-40, orBookkeeping 41-43) are
            // dischargeable side tables (outside survivesDischarge).
            IntToBeProvedKeys = 35,        // retired (see note above)
            IntToBeProvedRunStarts = 36,   // retired
            IntToBeProvedValues = 37,      // retired
            IntStatementLevelsMapKeys = 38,
            IntStatementLevelsMapRunStarts = 39,
            IntStatementLevelsMapValues = 40,
            // orBookkeeping (OR convergence tracking): packed
            // (expression id, parent-scoped cohort id) key64 -> a set of
            // disjunct ids kept in DECODED order (a per-call DecodedIdLess
            // comparator). Dischargeable, reset at destroyGrid like
            // orDisjunctCount (the lbStateInterner ids it holds persist, but
            // the map itself is rebuilt per grid).
            OrBookkeepingKeys = 41,
            OrBookkeepingRunStarts = 42,
            OrBookkeepingValues = 43,
            // eqClassSttmntIndexMapMap (the cross-pair equality2 gate cache),
            // the nested map flattened to a byte-key single-value map
            // (bytes(validityId ++ memberIds) -> waterline). A byte key
            // contributes a lengths + a bytes tag; the value store its value
            // tag. Dischargeable, reset at destroyGrid.
            EqClassSttmntIndexMapMapLengths = 44,
            EqClassSttmntIndexMapMapBytes = 45,
            EqClassSttmntIndexMapMapValues = 46,
            // Batch 3: equivalenceClassesMap (validity id -> list of
            // EquivalenceClass records) on the cold BLOB map. Each class is one
            // canonical byte blob (serializeEquivalenceClass); the value is the
            // two-level CSR's three columns. FOUR tags (POD key + run-starts +
            // blob-starts + blob-pool), the key tag first so reload rebuilds the
            // index before the parallel columns. Dischargeable, reset at
            // destroyGrid like its companion eqClassSttmntIndexMapMap.
            EquivalenceClassesKeys = 47,
            EquivalenceClassesRunStarts = 48,
            EquivalenceClassesBlobStarts = 49,
            EquivalenceClassesBlobPool = 50,
            // Tags 51..150 belong to the overall HashMemory (a 100-tag block,
            // an LbMemory member, D-147);
            // visitContainers enumerates it at its base via
            // HashMemory::visitContainers (base in hash_memory.hpp), so the
            // deload reaches it through the one enumeration -- no extra
            // columns. Tags 151..450 are retired and must not be reassigned.
            // A new LbMemory container must NOT take a tag in 51..450.
            // Batch 5: exprOriginMap (packed (expressionId, validityId) int64 ->
            // the key's run of IdOrigin history lines, each line one canonical
            // blob via Codec<IdOrigin>) on the cold BLOB map. FOUR tags (POD key +
            // run-starts + blob-starts + blob-pool), placed AFTER the HashMemory
            // band so visitContainers stays ascending. SURVIVES discharge (the
            // chapter export reads origin history on discharged LBs) and survives
            // wipeSubtree (I-44); reset only at CE teardown / destroyGrid in
            // lockstep with originInterner. I-121.
            ExprOriginKeys = 451,
            ExprOriginRunStarts = 452,
            ExprOriginBlobStarts = 453,
            ExprOriginBlobPool = 454,
            // Tags 455..554 are RESERVED for the two internal-mail ColdMail
            // instances (sameInternalMail base 455, nextInternalMail base 505;
            // 10 facets each, in a 50-tag block; bases in cold_mail.hpp). They
            // are spliced via ColdMail::visitContainers(base) like the HashMemory
            // bands, so no enumerators live in that range. I-102.
            // Tags 555..654 are an UNUSED gap (were reserved for routing mail,
            // which now rides the never-deloaded mail pool instead of deload —
            // RoutingColdMail owns its own arena; routing_cold_mail.hpp). Never
            // reuse (append-only).
            // Tags 655..704 are RESERVED for changedClassesThisStep (base 655, 3
            // paged facets; base in changed_classes_buffer.hpp), spliced the same
            // at-a-base way.
            // Tags 705..754 are RESERVED for eqClassNameCaches (base 705, 5 paged
            // facets; base in eq_class_name_caches.hpp), spliced the same
            // at-a-base way.
            // Tags 755..804 are RESERVED for the deloadable mailOut aggregate
            // (base 755, 10 facets: private string table + statements +
            // origins + statement flags; base in deloadable_mail_out.hpp).
            // Sequenced or-disintegration: the pending-branch queue. Per
            // cohort (the lbStateInterner-packed (parent, orSignature) id):
            // orPendingBranches holds the UNRELEASED disjunct payload-body
            // ids in decoded-lex order (per-call DecodedIdLess, the
            // orBookkeeping discipline — release order is re-derived by the
            // ranking at each release, never stored); orPendingLevels holds
            // the cohort's OR-source levels until retirement. Convergence
            // adds them to the conditional cases' levels (ascending ints).
            // Both dischargeable side tables like orBookkeeping.
            OrPendingBranchesKeys = 805,
            OrPendingBranchesRunStarts = 806,
            OrPendingBranchesValues = 807,
            OrPendingLevelsKeys = 808,
            OrPendingLevelsRunStarts = 809,
            OrPendingLevelsValues = 810,
            // Flag-5 relay staging (D-284): per compact
            // (NameMap expression id, main-scope only) awaiting a flag-5 mail
            // deposit — pendingRelayIter holds the sender disintegration's
            // witness-generation stamp (min-merged on restage);
            // pendingRelayLevels holds the staging deposit's ascending level
            // run (first-seen kept). Entries erase when fillMailOut ships the
            // compact. Dischargeable side tables like orPending*. Next free
            // tag: 816.
            PendingRelayIterKeys = 811,
            PendingRelayIterValues = 812,
            PendingRelayLevelsKeys = 813,
            PendingRelayLevelsRunStarts = 814,
            PendingRelayLevelsValues = 815,
            // compactExpansions — the carrier index (tags 816..819): the
            // packed statement key of every carrier that was expanded into
            // hash-memory rules -> one CompactExpansionRec per expanded
            // implication (its lbStateInterner text + scope ids, the install
            // kind). Read by the compact canonicalization to remove exactly
            // the rules a non-canonical compact installed; swept by
            // wipeSubtree by carrier validity; dischargeable like
            // expandedImplications (the dump's source, which stays).
            CompactExpansionsKeys = 816,
            CompactExpansionsRunStarts = 817,
            CompactExpansionsBlobStarts = 818,
            CompactExpansionsBlobPool = 819,
            // expansionCarrierCount (tags 820..821): packed (implTextId, scopeId)
            // of an expanded implication -> the number of carriers in
            // compactExpansions that expanded into it. Two different compacts
            // can expand into one rule text; the rule leaves hash memory only
            // with its LAST carrier. Dischargeable like the carrier index.
            ExpansionCarrierCountKeys = 820,
            ExpansionCarrierCountValues = 821,
            UsedAsPremiseCorePairs = 822,
            // Tag 823 is retired: the unsigned retained-usage set (goals,
            // negations, seeds) has no stream — those rows are watched
            // through the persistent ledgers, never multiplied.
            AppliedPremiseCorePairs = 824,
            // Tag 825 is retired; suppressed statement identities have no stream.
            ClosedOrGoalLevelsKeys = 826,
            ClosedOrGoalLevelsRunStarts = 827,
            ClosedOrGoalLevelsValues = 828,
            OrImplicationsBase = 829,
            ExistenceReplaysKeys = 837,
            ExistenceReplaysValues = 838,
            CanonicalEquivalenceClassesKeys = 839,
            CanonicalEquivalenceClassesRunStarts = 840,
            CanonicalEquivalenceClassesBlobStarts = 841,
            CanonicalEquivalenceClassesBlobPool = 842,
            CanonicalMemberRepresentativesKeys = 843,
            CanonicalMemberRepresentativesValues = 844,
            CanonicalClassChangesKeys = 845,
            CanonicalClassChangesValues = 846,
            UnaryCompositionBase = 847,
            UnaryCompositionEnd = 868,
            // Tags 869 through 871 are retired and must not be reassigned.
            OrSupportFactsKeys = 872,
            OrSupportFactsValues = 873,
            OrSupportEqualitiesKeys = 874,
            OrSupportEqualitiesRunStarts = 875,
            OrSupportEqualitiesValues = 876,
            // Tags 877 through 893 are retired and must not be reassigned.
            // Goal enrollment of unary composition (D-469).
            UnaryCompositionGoalsKeys = 894,
            UnaryCompositionGoalsRunStarts = 895,
            UnaryCompositionGoalsValues = 896,
            UnaryCompositionObservedGoals = 897,
            // Integration trials (D-481):
            // dischargeable side table.
            IntegrationTrialsKeys = 898,
            IntegrationTrialsValues = 899,
            // What an integration trial admits on success
            // (D-481): dischargeable side table.
            IntegrationTrialContentsKeys = 900,
            IntegrationTrialContentsValues = 901,
            // The slot the induction hypothesis ate at each scope
            // (D-519): dischargeable side table.
            InductionEatsKeys = 902,
            InductionEatsValues = 903,
            // The burst's induction-hypothesis firings and the settled
            // induction trees (D-520): dischargeable.
            InductionFirings = 904,
            InductionSettledRoots = 905,
            // ORs reached by unfolding a conjecture premise, awaiting the
            // flag-6 unconditional-ordis mail
            // (D-528): dischargeable side table.
            PendingUnconditionalOrdis = 906,
            // Cohorts opened from a conjecture premise's OR, whose case
            // assumptions are disintegrated with force_ witnesses
            // (D-527): dischargeable side table.
            ForcedOrCohorts = 907,
            // Open negated-compound contradiction scopes the demand drain
            // serves, with their bootstrap state
            // (D-560): dischargeable side table.
            ContradictionScopesKeys = 909,
            ContradictionScopesValues = 910,
            // Cohorts opened by a demand of the induction hypothesis, released
            // below an unsettled induction scope
            // (D-575): dischargeable side table.
            HypothesisOrCohorts = 911,
            // Goal-driven marked-head implications installed per scope
            // (D-574): dischargeable side
            // table.
            GoalDemandInstalls = 912,
            // Scopes where the induction hypothesis shot
            // (D-572): dischargeable side
            // table.
            HypothesisShots = 913,
            // Int scopes of premise-bound integrations: each scope's goal
            // group and premise level, each group's premise levels and
            // promoted mark, and each premise's first finished scope
            // (D-578): dischargeable side tables.
            IntScopesKeys = 914,
            IntScopesValues = 915,
            IntScopeGroupsKeys = 916,
            IntScopeGroupsValues = 917,
            IntScopeFirstFinishKeys = 918,
            IntScopeFirstFinishValues = 919,
            // Size markers of a weak step block
            // (D-583): dischargeable side table.
            SizeMarkers = 920,
            // Witnesses a route-3 commit wrote into an integration instruction
            // (D-585): dischargeable side table.
            OneWayWitnesses = 921,
            // Case-experiment cohorts of a twin block, which release one case
            // only (D-588): dischargeable side
            // table.
            ExperimentOrCohorts = 922,
            // Marked premise groups filed from integration keys at uniquely
            // definable positions, and the groups whose parked existences
            // were woken (D-740): dischargeable side
            // tables.
            MarkedPremiseGroups = 923,
            MarkedPremiseGroupsWoken = 924,
            // Tags 925 and 926 are retired and must not be reassigned.
            // The witnesses forced bracket heads minted and the forced
            // bracket heads (D-881): dischargeable side
            // tables.
            BracketWitnesses = 927,
            BracketForcedHeads = 928,
            // The brackets opened, one per bracket
            // (D-881): a dischargeable side table.
            BracketsOpened = 929,
            // The original integration goal each integration rule serves
            // (D-777): a dischargeable side table.
            IntegrationRuleGoalsKeys = 930,
            IntegrationRuleGoalsValues = 931,
            // The join engine's rule store: rule records, premise atoms, rule
            // data bytes and the owner map (JoinRuleStore). Filled only in a
            // batch that runs the join engine; survives discharge like the
            // overall hash memory.
            JoinRules = 932,
            JoinAtoms = 933,
            JoinRuleData = 934,
            JoinOwnerKeys = 935,
            JoinOwnerValues = 936,
            // The statement keys of the rows the block's last shared-fact
            // intake read, sorted (SharedFactIntake::run). Dischargeable.
            SharedIntakeRowKeys = 937,
            // The catch gate rules of induction step blocks and the
            // permissions they fired (D-880):
            // dischargeable side tables.
            CatchGateKeysKeys = 938,
            CatchGateKeysRunStarts = 939,
            CatchGateKeysValues = 940,
            CatchPermissionsKeys = 941,
            CatchPermissionsRunStarts = 942,
            CatchPermissionsValues = 943,
            // The inner witnesses of compound operators' integrations
            // (D-886): a dischargeable side table.
            CompoundInternalWitnesses = 944,
            // The goal shots fired in the block, rerun when new rules become
            // visible (D-892): a dischargeable side table.
            GoalShots = 945,
            // The premise patterns of the local and of the new local rule
            // pool (localPremisePatterns, localDeltaPremisePatterns): five
            // facets each, the key lengths and bytes, then the owner run's
            // run starts, blob starts and blob pool. They survive discharge
            // like the overall HashMemory's band.
            LocalPremisePatternsLengths = 946,
            LocalPremisePatternsBytes = 947,
            LocalPremisePatternsRunStarts = 948,
            LocalPremisePatternsBlobStarts = 949,
            LocalPremisePatternsBlobPool = 950,
            LocalDeltaPremisePatternsLengths = 951,
            LocalDeltaPremisePatternsBytes = 952,
            LocalDeltaPremisePatternsRunStarts = 953,
            LocalDeltaPremisePatternsBlobStarts = 954,
            LocalDeltaPremisePatternsBlobPool = 955,
            // The integrations a join batch prepared at an OR case for the
            // canonical form of an ancestor goal
            // (D-921): a dischargeable
            // side table.
            CaseGoalIntegrations = 956,
            // Depth-0 counterexample witnesses materialized from lemma-input
            // negative implications in a strong step block: dischargeable side
            // table.
            LemmaCounterexampleWitnesses = 957,
            // Implication-defined ground goal near-misses: dischargeable side table.
            GoalNearMisses = 958,
            // Goal back tracking: the wanted statements, the one-shot
            // catchers and the waiting premises (`GoalBacktrack`), a key and
            // a value tag each: dischargeable side tables.
            GoalBacktrackWantedKeys = 959,
            GoalBacktrackWantedValues = 960,
            GoalBacktrackCatchersKeys = 961,
            GoalBacktrackCatchersValues = 962,
            GoalBacktrackWaitingKeys = 963,
            GoalBacktrackWaitingValues = 964,
            // The named values of the block: the witnesses that a statement
            // known at `main` gives as the value of a compound operator at
            // arguments that are no unknowns, which the request gate does not
            // count (D-1038): a
            // dischargeable side table.
            NamedValueIds = 965,
            // Append new tags here - never renumber, reorder, or reuse.
            // Tags 4..18 survive discharge (survivesDischarge): the cold STRING
            // tags (4..17) plus the NameMap validity-node forest (18). Tag 28
            // (IntLocalEncodedStatementsSet) ALSO survives — the post-prove
            // recursion-node gate probes it on discharged LBs. The other Batch-1
            // tags (19-27, 29-31) are dischargeable side tables (dead weight on a
            // discharged LB). survivesDischarge encodes this exactly.
        };

        /// @brief Bind the aggregate to a block source.
        ///
        /// @details
        /// Lazy like its arena: constructing an `LbMemory` consumes no pool
        /// blocks (transient `Memory` objects must stay free).
        ///
        /// @param global The block source (the process-wide instance in
        ///               production; a private instance in unit tests).
        explicit LbMemory(GlobalMemoryManager* global)
            : manager(global),
              sharedExpressions(&manager),
              intEncodedStatements(&manager, &dirty, &sharedExpressions),
              intLocalEncodedStatements(&manager, &dirty, &sharedExpressions),
              intLocalEncodedStatementsDelta(&manager, &dirty, &sharedExpressions),
              intExternalStatements(&manager, &dirty, &sharedExpressions),
              templateStrings(&manager, &dirty),
              templateStringsLengths(&templateStrings),
              templateStringsBytes(&templateStrings),
              valueStrings(&manager, &dirty),
              valueStringsLengths(&valueStrings),
              valueStringsBytes(&valueStrings),
              originPrefixes(&manager, &dirty),
              originStrings(&manager, &dirty),
              originStringsLengths(&originStrings),
              originStringsBytes(&originStrings),
              ruleStrings(&manager, &dirty),
              ruleStringsLengths(&ruleStrings),
              ruleStringsBytes(&ruleStrings),
              lbStateStrings(&manager, &dirty),
              lbStateStringsLengths(&lbStateStrings),
              lbStateStringsBytes(&lbStateStrings),
              nameStrings(&manager, &dirty),
              nameStringsLengths(&nameStrings),
              nameStringsBytes(&nameStrings),
              subStrings(&manager, &dirty),
              subStringsLengths(&subStrings),
              subStringsBytes(&subStrings),
              validityNodes(&manager, &dirty),
              intValidityNamesToFilter(&manager, &dirty),
              intValidityNamesToFilterKeys(&intValidityNamesToFilter),
              intAxedVariables(&manager, &dirty),
              intAxedVariablesKeys(&intAxedVariables),
              pendingWipeScopes(&manager, &dirty),
              pendingWipeScopesKeys(&pendingWipeScopes),
              orDisjunctCount(&manager, &dirty),
              orDisjunctCountKeys(&orDisjunctCount),
              orDisjunctCountValues(&orDisjunctCount),
              intLocalEncodedStatementsSet(&manager, &dirty),
              intLocalEncodedStatementsSetKeys(&intLocalEncodedStatementsSet),
              intWeakVariables(&manager, &dirty),
              intWeakVariablesKeys(&intWeakVariables),
              integrationPrepared(&manager, &dirty),
              integrationPreparedKeys(&integrationPrepared),
              integrationPreparedMarker(&manager, &dirty),
              integrationPreparedMarkerKeys(&integrationPreparedMarker),
              expandedImplications(&manager, &dirty),
              expandedImplicationsKeys(&expandedImplications.inner()),
              intKnownStatements(&manager, &dirty),
              intKnownStatementsKeys(&intKnownStatements.inner()),
              intKnownStatementsValues(&intKnownStatements.inner()),
              intStatementLevelsMap(&manager, &dirty),
              intStatementLevelsMapKeys(&intStatementLevelsMap.inner()),
              intStatementLevelsMapRunStarts(&intStatementLevelsMap.inner()),
              intStatementLevelsMapValues(&intStatementLevelsMap.inner()),
              orBookkeeping(&manager, &dirty),
              orBookkeepingKeys(&orBookkeeping.inner()),
              orBookkeepingRunStarts(&orBookkeeping.inner()),
              orBookkeepingValues(&orBookkeeping.inner()),
              eqClassSttmntIndexMapMap(&manager, &dirty),
              eqClassSttmntIndexMapMapLengths(&eqClassSttmntIndexMapMap.inner()),
              eqClassSttmntIndexMapMapBytes(&eqClassSttmntIndexMapMap.inner()),
              eqClassSttmntIndexMapMapValues(&eqClassSttmntIndexMapMap.inner()),
              equivalenceClassesMap(&manager, &dirty),
              equivalenceClassesMapKeys(&equivalenceClassesMap.inner()),
              equivalenceClassesMapRunStarts(&equivalenceClassesMap.inner()),
              equivalenceClassesMapBlobStarts(&equivalenceClassesMap.inner()),
              equivalenceClassesMapBlobPool(&equivalenceClassesMap.inner()),
              exprOriginMap(&manager, &dirty),
              exprOriginMapKeys(&exprOriginMap.inner()),
              exprOriginMapRunStarts(&exprOriginMap.inner()),
              exprOriginMapBlobStarts(&exprOriginMap.inner()),
              exprOriginMapBlobPool(&exprOriginMap.inner()),
              sharedNativeKeys(&manager, &dirty),
              overallHashMemory(&manager, &dirty),
              localPremisePatterns(&manager, &dirty),
              localPremisePatternsLengths(&localPremisePatterns.inner()),
              localPremisePatternsBytes(&localPremisePatterns.inner()),
              localPremisePatternsRunStarts(&localPremisePatterns.inner()),
              localPremisePatternsBlobStarts(&localPremisePatterns.inner()),
              localPremisePatternsBlobPool(&localPremisePatterns.inner()),
              localDeltaPremisePatterns(&manager, &dirty),
              localDeltaPremisePatternsLengths(&localDeltaPremisePatterns.inner()),
              localDeltaPremisePatternsBytes(&localDeltaPremisePatterns.inner()),
              localDeltaPremisePatternsRunStarts(&localDeltaPremisePatterns.inner()),
              localDeltaPremisePatternsBlobStarts(&localDeltaPremisePatterns.inner()),
              localDeltaPremisePatternsBlobPool(&localDeltaPremisePatterns.inner()),
              sameInternalMail(&manager, &dirty),
              nextInternalMail(&manager, &dirty),
              changedClassesThisStep(&manager, &dirty),
              eqClassNameCaches(&manager, &dirty),
              mailOut(&manager, &dirty),
              orPendingBranches(&manager, &dirty),
              orPendingBranchesKeys(&orPendingBranches.inner()),
              orPendingBranchesRunStarts(&orPendingBranches.inner()),
              orPendingBranchesValues(&orPendingBranches.inner()),
              orPendingLevels(&manager, &dirty),
              orPendingLevelsKeys(&orPendingLevels.inner()),
              orPendingLevelsRunStarts(&orPendingLevels.inner()),
              orPendingLevelsValues(&orPendingLevels.inner()),
              pendingRelayIter(&manager, &dirty),
              pendingRelayIterKeys(&pendingRelayIter.inner()),
              pendingRelayIterValues(&pendingRelayIter.inner()),
              pendingRelayLevels(&manager, &dirty),
              pendingRelayLevelsKeys(&pendingRelayLevels.inner()),
              pendingRelayLevelsRunStarts(&pendingRelayLevels.inner()),
              pendingRelayLevelsValues(&pendingRelayLevels.inner()),
              compactExpansions(&manager, &dirty),
              compactExpansionsKeys(&compactExpansions.inner()),
              compactExpansionsRunStarts(&compactExpansions.inner()),
              compactExpansionsBlobStarts(&compactExpansions.inner()),
              compactExpansionsBlobPool(&compactExpansions.inner()),
              expansionCarrierCount(&manager, &dirty),
              expansionCarrierCountKeys(&expansionCarrierCount),
              expansionCarrierCountValues(&expansionCarrierCount) {
            // Pool attribution: every block this aggregate draws is logic-block
            // state (observability only; the arena holds no block yet).
            manager.setPurpose(PoolPurpose::LbState);
            // Small persistent containers take sub-page slots instead of whole
            // pages (D-464).
            manager.enableSubPages();
            originStrings.keyStore().bindPrefixes(originPrefixes);
            overallHashMemory.bindSharedBytes(sharedNativeKeys);
            // The local and new local premise patterns share the native key
            // payload exactly as the overall memory's premise patterns do.
            localPremisePatterns.inner().keyStore().bindSharedBytes(sharedNativeKeys);
            localPremisePatterns.inner().bindSharedBlobBytes(sharedNativeKeys, true);
            localDeltaPremisePatterns.inner().keyStore().bindSharedBytes(sharedNativeKeys);
            localDeltaPremisePatterns.inner().bindSharedBlobBytes(sharedNativeKeys, true);
            // The overall memory names the block's join rule store and the
            // pool of all rules there, so emptying and releasing it reach the
            // join records.
            overallHashMemory.joinRules = &joinRules;
            overallHashMemory.joinPool = JoinRuleStore::kPoolAll;
            // The stores whose key bytes recur across logic blocks hold
            // references into the process-wide batch byte dictionary.
            forEachBatchSharedStore([](BytesKeyStore& store) { store.enableBatchSharing(); });
            // The arena's directories use this object's direct storage (see
            // kPageTableDirectEntries).
            manager.attachDirectoryStorage(pageTableDirect_, kPageTableDirectEntries,
                                           pageBlockDirect_, kPageBlockDirectEntries);
        }

        LbMemory(const LbMemory&) = delete;
        LbMemory& operator=(const LbMemory&) = delete;

        /// @brief Visit every byte-key store that takes part in the batch byte
        ///        dictionary.
        ///
        /// @details
        /// The seven per-block string tables and the payload store of the
        /// per-block native-key pool (`sharedNativeKeys`), whose clients keep
        /// their block-local pool identifiers. These are the stores whose bytes
        /// recur across logic blocks (the F12 structure census).
        ///
        /// @tparam F Callable `void(BytesKeyStore&)`.
        /// @param visit Called once per participating store, in a fixed order.
        /// @return Nothing.
        template <typename F>
        void forEachBatchSharedStore(F&& visit) {
            visit(templateStrings.keyStore());
            visit(valueStrings.keyStore());
            visit(originStrings.keyStore());
            visit(ruleStrings.keyStore());
            visit(lbStateStrings.keyStore());
            visit(nameStrings.keyStore());
            visit(subStrings.keyStore());
            visit(sharedNativeKeys.payloadStore());
        }

        /// @brief End-of-phase-1 batch-sharing seam: convert the rows nominated
        ///        before the last barrier whose bytes the dictionary now holds.
        ///
        /// @details
        /// Runs under the worker's exclusive claim of this logic block while the
        /// dictionary is read-only. Converted stores reclaim their local bytes
        /// at once. Content, identifiers, hashes and canonical images are
        /// unchanged; only where the bytes live changes.
        ///
        /// @param scratch The worker slot's page-tier scratch arena (prefix
        ///        repack only).
        /// @return Nothing.
        void shareBatchBytesAfterPhase1(LbArena& scratch) {
            RT_SCOPE_HERE("PH1_BATCH_BYTES_CONVERT_PENDING");
            forEachBatchSharedStore([&](BytesKeyStore& store) {
                if (store.sharePendingRows() == 0) return;
                RT_SCOPE_HERE("BATCH_BYTES_COMPACT");
                store.compactAfterBatchConversion(scratch);
            });
        }

        /// @brief End-of-phase-3 batch-sharing seam: convert the rows minted
        ///        since the last scan whose bytes the dictionary holds, and
        ///        nominate the rest.
        ///
        /// @details
        /// Runs under the worker's exclusive claim of this logic block while the
        /// dictionary is read-only. Each missing payload goes to the shared,
        /// hash-striped nomination table, which keeps one copy per distinct
        /// payload; the barrier promotes payloads nominated at least twice.
        /// Converted stores reclaim their local bytes at once.
        ///
        /// @param candidates The process-wide striped nomination table.
        /// @param scratch The worker slot's page-tier scratch arena (prefix
        ///        repack only).
        /// @return Nothing.
        void shareBatchBytesAfterPhase3(BatchByteCandidateRegistry& candidates, LbArena& scratch) {
            RT_SCOPE_HERE("PH3_BATCH_BYTES_SCAN_NEW");
            forEachBatchSharedStore([&](BytesKeyStore& store) {
                const int32_t rows = store.shareNewRows(
                    [&](StrSpan bytes, uint64_t hash) { candidates.nominate(bytes, hash); });
                if (rows == 0) return;
                RT_SCOPE_HERE("BATCH_BYTES_COMPACT");
                store.compactAfterBatchConversion(scratch);
            });
        }

        /// @brief Direct entries of the arena's page table (vid -> page), held
        ///        in this object instead of a spilled pool block.
        ///
        /// @details
        /// A logic block's `Memory` shell takes one `LbStore` slot;
        /// `pageTableDirect_` and `pageBlockDirect_` are part of it, so the
        /// directories of a logic block with up to this many pages (4 MiB of
        /// pages at the 2 KiB page) need no pool block of their own; a larger
        /// block spills its directory into pool blocks (`PtrDirectory`).
        /// Sized so three shells fit one 512 KiB LB-pool block
        /// (`ProverParameters::static_lb_block_bytes`): a grid of thousands
        /// of small blocks pays for every shell byte, and the shell is never
        /// deloaded. A shell that no longer fits three to a block is caught
        /// by the unit test `static_memory.three_block_shells_fit_one_lb_pool_block`;
        /// these capacities are then the ones to shrink. The arrays are
        /// declared before `manager` so they outlive its directories, and are
        /// never read past the directory's size, so they are not initialized.
        static constexpr int32_t kPageTableDirectEntries = 2048;

        /// @brief Direct entries of the arena's carved-block list (see
        ///        `kPageTableDirectEntries`): 32 MiB of page blocks.
        static constexpr int32_t kPageBlockDirectEntries = 128;

        char* pageTableDirect_[kPageTableDirectEntries];
        char* pageBlockDirect_[kPageBlockDirectEntries];

        LbArena manager;
        // Content-change state shared by every statified container (set by
        // all their mutators): Clean = the on-disk file set still equals the
        // in-memory content (deload releases blocks without writing);
        // AppendedOnly = only push_backs since the last dump (deload may write
        // a small tail file); Restructured = full canonical rewrite required.
        // Reset to Clean after a dump and after a reload (both points where
        // RAM == disk by construction).
        DirtyState dirty = DirtyState::Clean;
        SharedExpressionStore sharedExpressions;
        SharedExpressionList intEncodedStatements;
        SharedExpressionList intLocalEncodedStatements;
        SharedExpressionList intLocalEncodedStatementsDelta;
        SharedExpressionList intExternalStatements;
        // The interner cold string tables (strings campaign); each is
        // serialized through its two facets, never directly. The lb-state
        // table additionally survives destroyGrid (its façade never calls
        // resetToFresh — expandedImplications outlives the grid).
        ColdStringTable templateStrings;
        ColdStringTable::LengthsView templateStringsLengths;
        ColdStringTable::BytesView templateStringsBytes;
        ColdStringTable valueStrings;
        ColdStringTable::LengthsView valueStringsLengths;
        ColdStringTable::BytesView valueStringsBytes;
        PrefixKeyMetadata originPrefixes;
        ColdStringTable originStrings;
        ColdStringTable::LengthsView originStringsLengths;
        ColdStringTable::BytesView originStringsBytes;
        ColdStringTable ruleStrings;
        ColdStringTable::LengthsView ruleStringsLengths;
        ColdStringTable::BytesView ruleStringsBytes;
        ColdStringTable lbStateStrings;
        ColdStringTable::LengthsView lbStateStringsLengths;
        ColdStringTable::BytesView lbStateStringsBytes;
        ColdStringTable nameStrings;
        ColdStringTable::LengthsView nameStringsLengths;
        ColdStringTable::BytesView nameStringsBytes;
        ColdStringTable subStrings;
        ColdStringTable::LengthsView subStringsLengths;
        ColdStringTable::BytesView subStringsBytes;
        // NameMap validity metadata: the per-LB scope forest as a flat
        // parent-pointer array (was the heap std::vector<std::vector<int16_t>>
        // pair, then a jagged CSR). One ValidityNode per validity id (id 0 =
        // unused sentinel, id 1 = "main"); ancestor / payload-stack queries walk
        // the parentId chain. Lazily seeded on the LB's first encode (zero pool
        // blocks for a transient Memory). Flat + trivially copyable, so it
        // deloads as ONE tag, visited directly like the statement vectors.
        PagedVector<ValidityNode> validityNodes;
        // Batch 1 flat NameId id sets (NameMap ids), migrated off the heap onto
        // the cold-map family (D-170). Each is one
        // ColdHashSet<PodKeyStore<NameId>> plus its KeysView deload facet (one
        // tag). All DISCHARGEABLE (tags 19+, outside survivesDischarge) — dead
        // weight on a discharged LB. Exposed on Memory via reference alias like
        // the statement vectors. pendingWipeScopes is drained (and reset) every
        // burst; the others reset at destroyGrid.
        ColdHashSet<PodKeyStore<NameId>> intValidityNamesToFilter;
        ColdHashSet<PodKeyStore<NameId>>::KeysView intValidityNamesToFilterKeys;
        ColdHashSet<PodKeyStore<NameId>> intAxedVariables;
        ColdHashSet<PodKeyStore<NameId>>::KeysView intAxedVariablesKeys;
        ColdHashSet<PodKeyStore<NameId>> pendingWipeScopes;
        ColdHashSet<PodKeyStore<NameId>>::KeysView pendingWipeScopesKeys;
        // Batch 1 write-once int->int maps (D-170):
        // ColdHashMap with a key facet + a value facet (two tags). Dischargeable.
        // orDisjunctCount: parent-scoped OR cohort id (lbStateInterner) -> disjunct count.
        ColdHashMap<PodKeyStore<int32_t>, int> orDisjunctCount;
        ColdHashMap<PodKeyStore<int32_t>, int>::KeysView orDisjunctCountKeys;
        ColdHashMap<PodKeyStore<int32_t>, int>::ValuesView orDisjunctCountValues;
        // Batch 1 erase-needing packed int64 sets (D-170):
        // each a ColdHashSet + its KeysView facet (one tag). erased per-key in
        // wipeSubtree / eradicate. Keyed by packStatementKey / mintTemplateKey,
        // both of which pack two NameId halves into an int64. intLocalEncoded-
        // StatementsSet SURVIVES discharge (the recursion-node gate reads it
        // post-prove); the other three are dischargeable.
        ColdHashSet<PodKeyStore<int64_t>> intLocalEncodedStatementsSet;
        ColdHashSet<PodKeyStore<int64_t>>::KeysView intLocalEncodedStatementsSetKeys;
        ColdHashSet<PodKeyStore<int64_t>> intWeakVariables;
        ColdHashSet<PodKeyStore<int64_t>>::KeysView intWeakVariablesKeys;
        ColdHashSet<PodKeyStore<int64_t>> integrationPrepared;
        ColdHashSet<PodKeyStore<int64_t>>::KeysView integrationPreparedKeys;
        ColdHashSet<PodKeyStore<int64_t>> integrationPreparedMarker;
        ColdHashSet<PodKeyStore<int64_t>>::KeysView integrationPreparedMarkerKeys;
        // expandedImplications: packed (implTextId, implScopeId) lbStateInterner
        // pairs. DISCHARGEABLE (tag 32, outside survivesDischarge) but NOT reset
        // at destroyGrid — it outlives the grid like its lbStateInterner keys.
        TypedColdSet<LbStatePairKey> expandedImplications;
        TypedColdSet<LbStatePairKey>::KeysView expandedImplicationsKeys;
        // intKnownStatements: packed (originalId, validityId) -> StatementFlags
        // (row presence IS the known membership, I-85; the value carries the
        // local/fullyDisintegrated payload). A ColdHashMap: key facet
        // + value facet (two tags). Dischargeable — the equality-node gate
        // probes the captured dischargedRegistryKeys for discharged LBs instead.
        TypedColdMap<StatementKey, StatementFlags> intKnownStatements;
        TypedColdMap<StatementKey, StatementFlags>::KeysView intKnownStatementsKeys;
        TypedColdMap<StatementKey, StatementFlags>::ValuesView intKnownStatementsValues;
        // Batch 2: the set-valued int maps (packed (origId, validityId) -> a
        // SORTED-UNIQUE int set). ColdSetMap = HashMap<.., SetValueStore<int>>;
        // three facets each (key, run-start, value). Dischargeable.
        // (intToBeProved was here at tags 35-37; it moved to the persistent pool
        // as a direct Memory member — see the ContainerTag retirement note.)
        TypedColdSetMap<StatementKey, int> intStatementLevelsMap;
        TypedColdSetMap<StatementKey, int>::KeysView intStatementLevelsMapKeys;
        TypedColdSetMap<StatementKey, int>::RunStartsView intStatementLevelsMapRunStarts;
        TypedColdSetMap<StatementKey, int>::RunValuesView intStatementLevelsMapValues;
        // orBookkeeping: key64 (packed expression id + parent-scoped cohort id)
        // -> a set of branch-disjunct ids kept in DECODED order (the run is
        // built by insertSorted with a per-call DecodedIdLess; never
        // coldIntSetAt for reads, which would re-sort by raw int).
        TypedColdSetMap<LbStatePairKey, int32_t> orBookkeeping;
        TypedColdSetMap<LbStatePairKey, int32_t>::KeysView orBookkeepingKeys;
        TypedColdSetMap<LbStatePairKey, int32_t>::RunStartsView orBookkeepingRunStarts;
        TypedColdSetMap<LbStatePairKey, int32_t>::RunValuesView orBookkeepingValues;
        // eqClassSttmntIndexMapMap (flattened): byte key (validity ++ members)
        // -> the statement-registry waterline. A byte-key single-value map; the
        // byte store contributes Lengths + Bytes facets, the value store its
        // Values facet (3 tags). Dischargeable.
        TypedColdMap<EqClassKey, int> eqClassSttmntIndexMapMap;
        TypedColdMap<EqClassKey, int>::LengthsView eqClassSttmntIndexMapMapLengths;
        TypedColdMap<EqClassKey, int>::BytesView eqClassSttmntIndexMapMapBytes;
        TypedColdMap<EqClassKey, int>::ValuesView eqClassSttmntIndexMapMapValues;
        // Batch 3: equivalenceClassesMap on the cold BLOB map (the record value
        // store). Key = validity id; value = the validity's class list, each
        // class one canonical byte blob. Four facets: keys, run-starts,
        // blob-starts, blob-pool. Dischargeable; reset at destroyGrid.
        TypedColdBlobMap<NameId, EquivalenceClass> equivalenceClassesMap;
        TypedColdBlobMap<NameId, EquivalenceClass>::KeysView equivalenceClassesMapKeys;
        TypedColdBlobMap<NameId, EquivalenceClass>::RunStartsView equivalenceClassesMapRunStarts;
        TypedColdBlobMap<NameId, EquivalenceClass>::BlobStartsView equivalenceClassesMapBlobStarts;
        TypedColdBlobMap<NameId, EquivalenceClass>::BlobPoolView equivalenceClassesMapBlobPool;
        // Batch 5: exprOriginMap on the cold BLOB map (the record value store).
        // Key = packed (expressionId, validityId) int64; value = the key's run of
        // IdOrigin history lines, each line one canonical blob (Codec<IdOrigin>).
        // Four facets: keys, run-starts, blob-starts, blob-pool. Survives
        // discharge AND wipeSubtree (I-44); reset only at CE teardown / destroyGrid
        // in lockstep with originInterner. I-121.
        TypedColdBlobMap<int64_t, IdOrigin> exprOriginMap;
        TypedColdBlobMap<int64_t, IdOrigin>::KeysView exprOriginMapKeys;
        TypedColdBlobMap<int64_t, IdOrigin>::RunStartsView exprOriginMapRunStarts;
        TypedColdBlobMap<int64_t, IdOrigin>::BlobStartsView exprOriginMapBlobStarts;
        TypedColdBlobMap<int64_t, IdOrigin>::BlobPoolView exprOriginMapBlobPool;
        // The overall HashMemory (D-147): the per-LB
        // rule, admission and rejected-source columns, folded in as a member.
        // Declared AFTER manager so it destructs before the arena its cold
        // containers ride — the natural order that retired Memory's ~Memory
        // releaseAllCold safeguard. visitContainers enumerates it at base 51;
        // it survives discharge.
        // Derived immutable payload owner. Canonical streams remain per map;
        // clients destruct first and raw eviction preserves all shared pages.
        SharedBytePool sharedNativeKeys;
        HashMemory overallHashMemory;
        // The premise patterns of the rules in the local and in the new local
        // pool of the join rule store (JoinRuleStore::kPoolLocal,
        // kPoolNewLocal): the owner-run map of overallHashMemory.premisePatterns,
        // written by the same install, removal and scope-wipe doors for the
        // rules of those pools and read by the request statement filter
        // (premisePatternAdmits) after the overall memory's. Bound to
        // sharedNativeKeys like it. The new local index is emptied with its
        // pool every burst. Five facets each at tags 946..950 / 951..955;
        // both survive discharge.
        PremisePatternMap localPremisePatterns;
        PremisePatternMap::LengthsView localPremisePatternsLengths;
        PremisePatternMap::BytesView localPremisePatternsBytes;
        PremisePatternMap::RunStartsView localPremisePatternsRunStarts;
        PremisePatternMap::BlobStartsView localPremisePatternsBlobStarts;
        PremisePatternMap::BlobPoolView localPremisePatternsBlobPool;
        PremisePatternMap localDeltaPremisePatterns;
        PremisePatternMap::LengthsView localDeltaPremisePatternsLengths;
        PremisePatternMap::BytesView localDeltaPremisePatternsBytes;
        PremisePatternMap::RunStartsView localDeltaPremisePatternsRunStarts;
        PremisePatternMap::BlobStartsView localDeltaPremisePatternsBlobStarts;
        PremisePatternMap::BlobPoolView localDeltaPremisePatternsBlobPool;
        // Raised by a rule removal from the local / new local pool, consumed
        // by the owner-less sweep of that pool's premise patterns
        // (HashRuleIndex::eraseOwnerlessPremisePatterns), as
        // overallHashMemory.ownerlessPending is for the pool of all rules.
        // Transient bookkeeping, never deloaded.
        bool localPremisePatternsOwnerlessPending = false;
        bool localDeltaPremisePatternsOwnerlessPending = false;

        /// @brief The premise-pattern index of one rule pool of the block.
        ///
        /// @details
        /// The pool of all rules keeps its premise patterns in the overall
        /// memory (`overallHashMemory.premisePatterns`), the local pool in
        /// `localPremisePatterns`, the new local pool in
        /// `localDeltaPremisePatterns`. The mailed pool keeps none: every
        /// rule it receives enters the pool of all rules in the same install,
        /// which records the rule's premise patterns there.
        ///
        /// @param pool One pool bit: `JoinRuleStore::kPoolAll`, `kPoolLocal`
        ///             or `kPoolNewLocal` (asserted).
        /// @return The pool's premise-pattern index.
        /// @see premisePatternsOwnerlessPending,
        ///      HashRuleInstaller::addToHashMemory.
        PremisePatternMap& premisePatternsOfPool(int32_t pool) {
            assert((pool == JoinRuleStore::kPoolAll || pool == JoinRuleStore::kPoolLocal
                    || pool == JoinRuleStore::kPoolNewLocal)
                && "LbMemory::premisePatternsOfPool: one pool bit of a pool with premise patterns");
            if (pool == JoinRuleStore::kPoolAll) return overallHashMemory.premisePatterns;
            return pool == JoinRuleStore::kPoolLocal ? localPremisePatterns
                                                     : localDeltaPremisePatterns;
        }

        /// @brief The owner-less flag of one rule pool's premise-pattern
        ///        index.
        ///
        /// @details
        /// A rule removal from the pool raises it; the pool's owner-less
        /// sweep consumes it. The pool of all rules shares the overall
        /// memory's flag (`overallHashMemory.ownerlessPending`), which also
        /// covers its originals chains.
        ///
        /// @param pool One pool bit: `JoinRuleStore::kPoolAll`, `kPoolLocal`
        ///             or `kPoolNewLocal` (asserted).
        /// @return The pool's flag.
        /// @see premisePatternsOfPool,
        ///      HashRuleIndex::eraseOwnerlessPremisePatterns.
        bool& premisePatternsOwnerlessPending(int32_t pool) {
            assert((pool == JoinRuleStore::kPoolAll || pool == JoinRuleStore::kPoolLocal
                    || pool == JoinRuleStore::kPoolNewLocal)
                && "LbMemory::premisePatternsOwnerlessPending: one pool bit of a pool with premise patterns");
            if (pool == JoinRuleStore::kPoolAll) return overallHashMemory.ownerlessPending;
            return pool == JoinRuleStore::kPoolLocal ? localPremisePatternsOwnerlessPending
                                                     : localDeltaPremisePatternsOwnerlessPending;
        }
        // The two internal-mail channels on the cold deloadable path
        // (I-102). Declared after manager so they
        // destruct before the arena their columns ride. Spliced into
        // visitContainers at bases 455 / 505; SURVIVE discharge (the heap never
        // cleared internal mail at discharge -- faithful mirror).
        ColdMail sameInternalMail;
        ColdMail nextInternalMail;
        // Cross-LB mailIn does not live here: it uses RoutingColdMail's dedicated
        // mail-pool arena and returns every block immediately after phase-1
        // absorb. mailOut must cross the phase-3-to-commit seam, so it rides this
        // deloadable arena and the serial barrier claim/reloads pending LBs.
        // The per-step changed-equivalence-class delta on the cold deloadable
        // path. Written only by standardProcessing (single-threaded phase-1/3),
        // emptied every step, so empty at the deload seam -- dischargeable (NOT in
        // survivesDischarge). Spliced into visitContainers at base 655.
        ChangedClassesBuffer changedClassesThisStep;
        // The classifyName / scanSpecialTokens memo on the cold deloadable path.
        // A persistent derived memo (never cleared per-step, single-threaded probe
        // per I-83); SURVIVES discharge (the post-prove readers + cross-grid reuse
        // keep it). Spliced into visitContainers at base 705.
        EqClassNameCaches eqClassNameCaches;
        // Cross-LB outgoing mail on the cold deloadable path, including its own
        // string id space. Spliced into visitContainers at base 755 and kept on
        // discharge until its final committed batch is cleared.
        DeloadableMailOut mailOut;
        // Sequenced or-disintegration (tags 805..810): cohortId -> the
        // unreleased disjunct payload-body ids (decoded-lex runs via a
        // per-call DecodedIdLess, read in run order like orBookkeeping), and
        // cohortId -> OR-source levels retained through queue exhaustion and
        // added at convergence (ascending ints, natural order). Both dischargeable, rebuilt per grid like orBookkeeping /
        // orDisjunctCount.
        TypedColdSetMap<int32_t, int32_t> orPendingBranches;
        TypedColdSetMap<int32_t, int32_t>::KeysView orPendingBranchesKeys;
        TypedColdSetMap<int32_t, int32_t>::RunStartsView orPendingBranchesRunStarts;
        TypedColdSetMap<int32_t, int32_t>::RunValuesView orPendingBranchesValues;
        TypedColdSetMap<int32_t, int32_t> orPendingLevels;
        TypedColdSetMap<int32_t, int32_t>::KeysView orPendingLevelsKeys;
        TypedColdSetMap<int32_t, int32_t>::RunStartsView orPendingLevelsRunStarts;
        TypedColdSetMap<int32_t, int32_t>::RunValuesView orPendingLevelsValues;

        // Flag-5 relay staging (D-284): compact NameMap id →
        // witness-generation stamp, plus the staging deposit's level run.
        // Main-scope only, erased when fillMailOut ships the compact.
        TypedColdMap<int32_t, int32_t> pendingRelayIter;
        TypedColdMap<int32_t, int32_t>::KeysView pendingRelayIterKeys;
        TypedColdMap<int32_t, int32_t>::ValuesView pendingRelayIterValues;
        TypedColdSetMap<int32_t, int32_t> pendingRelayLevels;
        TypedColdSetMap<int32_t, int32_t>::KeysView pendingRelayLevelsKeys;
        TypedColdSetMap<int32_t, int32_t>::RunStartsView pendingRelayLevelsRunStarts;
        TypedColdSetMap<int32_t, int32_t>::RunValuesView pendingRelayLevelsValues;
        // compactExpansions (tags 816..819): carrier statement key (packed
        // (originalId, validityId), NameMap ids) -> the run of the expanded
        // implications it installed (CompactExpansionRec: lbStateInterner
        // text + scope ids, install kind). The carrier index the compact
        // canonicalization removes rules through (see ContainerTag).
        TypedColdBlobMap<int64_t, CompactExpansionRec> compactExpansions;
        TypedColdBlobMap<int64_t, CompactExpansionRec>::KeysView compactExpansionsKeys;
        TypedColdBlobMap<int64_t, CompactExpansionRec>::RunStartsView compactExpansionsRunStarts;
        TypedColdBlobMap<int64_t, CompactExpansionRec>::BlobStartsView compactExpansionsBlobStarts;
        TypedColdBlobMap<int64_t, CompactExpansionRec>::BlobPoolView compactExpansionsBlobPool;
        // expansionCarrierCount (tags 820..821): how many carriers expanded into
        // an implication (packed lbStateInterner text + scope ids); a rule leaves
        // only when the count reaches zero (see ContainerTag).
        ColdHashMap<PodKeyStore<int64_t>, int32_t> expansionCarrierCount;
        ColdHashMap<PodKeyStore<int64_t>, int32_t>::KeysView expansionCarrierCountKeys;
        ColdHashMap<PodKeyStore<int64_t>, int32_t>::ValuesView expansionCarrierCountValues;

        /// @brief Enumerate the statified containers in tag order (mutable).
        ///
        /// @details
        /// The single source of container enumeration for the deload
        /// serializer and any future whole-aggregate operation. The visitor
        /// is called as `visit(ContainerTag, container&)` once per member,
        /// ascending tag order.
        ///
        /// @param visit Callable accepting `(ContainerTag, container&)` for
        ///              every statified container (an `ArenaVector<T>` or a
        ///              cold-string facet).
        template <typename Visitor>
        void visitContainers(Visitor&& visit) {
            visit(ContainerTag::IntEncodedStatements, intEncodedStatements);
            visit(ContainerTag::IntLocalEncodedStatements,
                  intLocalEncodedStatements);
            visit(ContainerTag::IntLocalEncodedStatementsDelta,
                  intLocalEncodedStatementsDelta);
            visit(ContainerTag::IntExternalStatements,
                  intExternalStatements);
            visit(ContainerTag::TemplateStringLengths,
                  templateStringsLengths);
            visit(ContainerTag::TemplateStringBytes, templateStringsBytes);
            visit(ContainerTag::ValueStringLengths, valueStringsLengths);
            visit(ContainerTag::ValueStringBytes, valueStringsBytes);
            visit(ContainerTag::OriginStringLengths, originStringsLengths);
            visit(ContainerTag::OriginStringBytes, originStringsBytes);
            visit(ContainerTag::RuleStringLengths, ruleStringsLengths);
            visit(ContainerTag::RuleStringBytes, ruleStringsBytes);
            visit(ContainerTag::LbStateStringLengths, lbStateStringsLengths);
            visit(ContainerTag::LbStateStringBytes, lbStateStringsBytes);
            visit(ContainerTag::NameStringLengths, nameStringsLengths);
            visit(ContainerTag::NameStringBytes, nameStringsBytes);
            visit(ContainerTag::SubStringLengths, subStringsLengths);
            visit(ContainerTag::SubStringBytes, subStringsBytes);
            visit(ContainerTag::ValidityNodes, validityNodes);
            visit(ContainerTag::IntValidityNamesToFilter,
                  intValidityNamesToFilterKeys);
            visit(ContainerTag::IntAxedVariables, intAxedVariablesKeys);
            visit(ContainerTag::PendingWipeScopes, pendingWipeScopesKeys);
            visit(ContainerTag::OrDisjunctCountKeys, orDisjunctCountKeys);
            visit(ContainerTag::OrDisjunctCountValues, orDisjunctCountValues);
            visit(ContainerTag::IntLocalEncodedStatementsSet,
                  intLocalEncodedStatementsSetKeys);
            visit(ContainerTag::IntWeakVariables, intWeakVariablesKeys);
            visit(ContainerTag::IntegrationPrepared, integrationPreparedKeys);
            visit(ContainerTag::IntegrationPreparedMarker,
                  integrationPreparedMarkerKeys);
            visit(ContainerTag::ExpandedImplications, expandedImplicationsKeys);
            visit(ContainerTag::IntKnownStatementsKeys, intKnownStatementsKeys);
            visit(ContainerTag::IntKnownStatementsValues,
                  intKnownStatementsValues);
            visit(ContainerTag::IntStatementLevelsMapKeys,
                  intStatementLevelsMapKeys);
            visit(ContainerTag::IntStatementLevelsMapRunStarts,
                  intStatementLevelsMapRunStarts);
            visit(ContainerTag::IntStatementLevelsMapValues,
                  intStatementLevelsMapValues);
            visit(ContainerTag::OrBookkeepingKeys, orBookkeepingKeys);
            visit(ContainerTag::OrBookkeepingRunStarts, orBookkeepingRunStarts);
            visit(ContainerTag::OrBookkeepingValues, orBookkeepingValues);
            visit(ContainerTag::EqClassSttmntIndexMapMapLengths,
                  eqClassSttmntIndexMapMapLengths);
            visit(ContainerTag::EqClassSttmntIndexMapMapBytes,
                  eqClassSttmntIndexMapMapBytes);
            visit(ContainerTag::EqClassSttmntIndexMapMapValues,
                  eqClassSttmntIndexMapMapValues);
            visit(ContainerTag::EquivalenceClassesKeys,
                  equivalenceClassesMapKeys);
            visit(ContainerTag::EquivalenceClassesRunStarts,
                  equivalenceClassesMapRunStarts);
            visit(ContainerTag::EquivalenceClassesBlobStarts,
                  equivalenceClassesMapBlobStarts);
            visit(ContainerTag::EquivalenceClassesBlobPool,
                  equivalenceClassesMapBlobPool);
            // The overall HashMemory (D-147): enumerate
            // it at its reserved 100-tag base 51, bridging HashMemory's uint32
            // base+offset tag into a ContainerTag so the deload directory
            // records 51..150 exactly as the former extra-column path did.
            auto visitHashMemory = [&visit](uint32_t t, auto& facet) {
                visit(static_cast<ContainerTag>(t), facet);
            };
            overallHashMemory.visitContainers(kOverallHashMemoryDeloadBase,
                                              visitHashMemory);
            // Batch 5: exprOriginMap (tags 451..454) — after the HashMemory band
            // so the enumeration stays ascending.
            visit(ContainerTag::ExprOriginKeys, exprOriginMapKeys);
            visit(ContainerTag::ExprOriginRunStarts, exprOriginMapRunStarts);
            visit(ContainerTag::ExprOriginBlobStarts, exprOriginMapBlobStarts);
            visit(ContainerTag::ExprOriginBlobPool, exprOriginMapBlobPool);
            // Internal-mail channels (tags 455..464 / 505..514) — after the
            // exprOrigin band so the enumeration stays ascending. Spliced via
            // ColdMail::visitContainers(base), the HashMemory-at-a-base pattern.
            sameInternalMail.visitContainers(kSameInternalMailDeloadBase,
                                             visitHashMemory);
            nextInternalMail.visitContainers(kNextInternalMailDeloadBase,
                                             visitHashMemory);
            // Changed-classes delta (tags 655..657) — dischargeable.
            changedClassesThisStep.visitContainers(kChangedClassesDeloadBase,
                                                   visitHashMemory);
            // EqClassNameCaches memo (tags 705..709) — survives discharge.
            eqClassNameCaches.visitContainers(kEqClassNameCachesDeloadBase,
                                              visitHashMemory);
            // Outgoing routing mail (tags 755..762) — private string table plus
            // statements and origins, all deloaded as one unit.
            mailOut.visitContainers(kMailOutDeloadBase, visitHashMemory);
            // Sequenced or-disintegration pending queue (tags 805..810) —
            // dischargeable.
            visit(ContainerTag::OrPendingBranchesKeys, orPendingBranchesKeys);
            visit(ContainerTag::OrPendingBranchesRunStarts,
                  orPendingBranchesRunStarts);
            visit(ContainerTag::OrPendingBranchesValues,
                  orPendingBranchesValues);
            visit(ContainerTag::OrPendingLevelsKeys, orPendingLevelsKeys);
            visit(ContainerTag::OrPendingLevelsRunStarts,
                  orPendingLevelsRunStarts);
            visit(ContainerTag::OrPendingLevelsValues, orPendingLevelsValues);
            visit(ContainerTag::PendingRelayIterKeys, pendingRelayIterKeys);
            visit(ContainerTag::PendingRelayIterValues, pendingRelayIterValues);
            visit(ContainerTag::PendingRelayLevelsKeys, pendingRelayLevelsKeys);
            visit(ContainerTag::PendingRelayLevelsRunStarts,
                  pendingRelayLevelsRunStarts);
            visit(ContainerTag::PendingRelayLevelsValues,
                  pendingRelayLevelsValues);
            visit(ContainerTag::CompactExpansionsKeys, compactExpansionsKeys);
            visit(ContainerTag::CompactExpansionsRunStarts, compactExpansionsRunStarts);
            visit(ContainerTag::CompactExpansionsBlobStarts, compactExpansionsBlobStarts);
            visit(ContainerTag::CompactExpansionsBlobPool, compactExpansionsBlobPool);
            visit(ContainerTag::ExpansionCarrierCountKeys, expansionCarrierCountKeys);
            visit(ContainerTag::ExpansionCarrierCountValues, expansionCarrierCountValues);
            visit(ContainerTag::UsedAsPremiseCorePairs, usedAsPremiseCorePairsKeys);
            visit(ContainerTag::AppliedPremiseCorePairs, appliedPremiseCorePairsKeys);
            visit(ContainerTag::ClosedOrGoalLevelsKeys, closedOrGoalLevelsKeys);
            visit(ContainerTag::ClosedOrGoalLevelsRunStarts, closedOrGoalLevelsRunStarts);
            visit(ContainerTag::ClosedOrGoalLevelsValues, closedOrGoalLevelsValues);
            orImplications.visitContainers(
                static_cast<uint32_t>(ContainerTag::OrImplicationsBase),
                [&](uint32_t tag, auto& column) {
                    visit(static_cast<ContainerTag>(tag), column);
                });
            visit(ContainerTag::ExistenceReplaysKeys, existenceReplaysKeys);
            visit(ContainerTag::ExistenceReplaysValues, existenceReplaysValues);
            visit(ContainerTag::CanonicalEquivalenceClassesKeys, canonicalEquivalenceClassesKeys);
            visit(ContainerTag::CanonicalEquivalenceClassesRunStarts, canonicalEquivalenceClassesRunStarts);
            visit(ContainerTag::CanonicalEquivalenceClassesBlobStarts, canonicalEquivalenceClassesBlobStarts);
            visit(ContainerTag::CanonicalEquivalenceClassesBlobPool, canonicalEquivalenceClassesBlobPool);
            visit(ContainerTag::CanonicalMemberRepresentativesKeys, canonicalMemberRepresentativesKeys);
            visit(ContainerTag::CanonicalMemberRepresentativesValues, canonicalMemberRepresentativesValues);
            visit(ContainerTag::CanonicalClassChangesKeys, canonicalClassChangesKeys);
            visit(ContainerTag::CanonicalClassChangesValues, canonicalClassChangesValues);
            unaryComposition.visitContainers(static_cast<uint32_t>(ContainerTag::UnaryCompositionBase),
                [&](uint32_t tag, auto& column) { visit(static_cast<ContainerTag>(tag), column); });

            visit(ContainerTag::OrSupportFactsKeys, orSupportFactsKeys);
            visit(ContainerTag::OrSupportFactsValues, orSupportFactsValues);
            visit(ContainerTag::OrSupportEqualitiesKeys, orSupportEqualitiesKeys);
            visit(ContainerTag::OrSupportEqualitiesRunStarts, orSupportEqualitiesRunStarts);
            visit(ContainerTag::OrSupportEqualitiesValues, orSupportEqualitiesValues);
            unaryComposition.visitGoalContainers(static_cast<uint32_t>(ContainerTag::UnaryCompositionGoalsKeys),
                [&](uint32_t tag, auto& column) { visit(static_cast<ContainerTag>(tag), column); });
            visit(ContainerTag::IntegrationTrialsKeys, integrationTrialsKeys);
            visit(ContainerTag::IntegrationTrialsValues, integrationTrialsValues);
            visit(ContainerTag::IntegrationTrialContentsKeys, integrationTrialContentsKeys);
            visit(ContainerTag::IntegrationTrialContentsValues, integrationTrialContentsValues);
            visit(ContainerTag::InductionEatsKeys, inductionEatsKeys);
            visit(ContainerTag::InductionEatsValues, inductionEatsValues);
            visit(ContainerTag::InductionFirings, inductionFiringsKeys);
            visit(ContainerTag::InductionSettledRoots, inductionSettledRootsKeys);
            visit(ContainerTag::PendingUnconditionalOrdis, pendingUnconditionalOrdisKeys);
            visit(ContainerTag::ForcedOrCohorts, forcedOrCohortsKeys);
            visit(ContainerTag::ContradictionScopesKeys, contradictionScopesKeys);
            visit(ContainerTag::ContradictionScopesValues, contradictionScopesValues);
            visit(ContainerTag::HypothesisOrCohorts, hypothesisOrCohortsKeys);
            visit(ContainerTag::GoalDemandInstalls, goalDemandInstallsKeys);
            visit(ContainerTag::GoalShots, goalShotsKeys);
            visit(ContainerTag::GoalNearMisses, goalNearMissesKeys);
            visit(ContainerTag::CaseGoalIntegrations, caseGoalIntegrationsKeys);
            visit(ContainerTag::LemmaCounterexampleWitnesses, lemmaCounterexampleWitnessesKeys);
            visit(ContainerTag::CatchGateKeysKeys, catchGateKeysKeys);
            visit(ContainerTag::CatchGateKeysRunStarts, catchGateKeysRunStarts);
            visit(ContainerTag::CatchGateKeysValues, catchGateKeysValues);
            visit(ContainerTag::CatchPermissionsKeys, catchPermissionsKeys);
            visit(ContainerTag::CatchPermissionsRunStarts, catchPermissionsRunStarts);
            visit(ContainerTag::CatchPermissionsValues, catchPermissionsValues);
            visit(ContainerTag::HypothesisShots, hypothesisShotsKeys);
            visit(ContainerTag::IntScopesKeys, intScopesKeys);
            visit(ContainerTag::IntScopesValues, intScopesValues);
            visit(ContainerTag::IntScopeGroupsKeys, intScopeGroupsKeys);
            visit(ContainerTag::IntScopeGroupsValues, intScopeGroupsValues);
            visit(ContainerTag::IntScopeFirstFinishKeys, intScopeFirstFinishKeys);
            visit(ContainerTag::IntScopeFirstFinishValues, intScopeFirstFinishValues);
            visit(ContainerTag::SizeMarkers, sizeMarkersKeys);
            visit(ContainerTag::CompoundInternalWitnesses, compoundInternalWitnessesKeys);
            visit(ContainerTag::OneWayWitnesses, oneWayWitnessesKeys);
            visit(ContainerTag::ExperimentOrCohorts, experimentOrCohortsKeys);
            visit(ContainerTag::MarkedPremiseGroups, markedPremiseGroupsKeys);
            visit(ContainerTag::MarkedPremiseGroupsWoken, markedPremiseGroupsWokenKeys);
            visit(ContainerTag::BracketWitnesses, bracketWitnessesKeys);
            visit(ContainerTag::BracketForcedHeads, bracketForcedHeadsKeys);
            visit(ContainerTag::BracketsOpened, bracketsOpenedKeys);
            visit(ContainerTag::NamedValueIds, namedValueIdsKeys);
            visit(ContainerTag::IntegrationRuleGoalsKeys, integrationRuleGoalsKeys);
            visit(ContainerTag::IntegrationRuleGoalsValues, integrationRuleGoalsValues);
            visit(ContainerTag::JoinRules, joinRules.rules);
            visit(ContainerTag::JoinAtoms, joinRules.atoms);
            visit(ContainerTag::JoinRuleData, joinRules.data);
            visit(ContainerTag::JoinOwnerKeys, joinRules.lastOfOwnerKeys);
            visit(ContainerTag::JoinOwnerValues, joinRules.lastOfOwnerValues);
            visit(ContainerTag::SharedIntakeRowKeys, sharedIntakeRowKeys);
            visit(ContainerTag::LocalPremisePatternsLengths, localPremisePatternsLengths);
            visit(ContainerTag::LocalPremisePatternsBytes, localPremisePatternsBytes);
            visit(ContainerTag::LocalPremisePatternsRunStarts, localPremisePatternsRunStarts);
            visit(ContainerTag::LocalPremisePatternsBlobStarts, localPremisePatternsBlobStarts);
            visit(ContainerTag::LocalPremisePatternsBlobPool, localPremisePatternsBlobPool);
            visit(ContainerTag::LocalDeltaPremisePatternsLengths,
                  localDeltaPremisePatternsLengths);
            visit(ContainerTag::LocalDeltaPremisePatternsBytes, localDeltaPremisePatternsBytes);
            visit(ContainerTag::LocalDeltaPremisePatternsRunStarts,
                  localDeltaPremisePatternsRunStarts);
            visit(ContainerTag::LocalDeltaPremisePatternsBlobStarts,
                  localDeltaPremisePatternsBlobStarts);
            visit(ContainerTag::LocalDeltaPremisePatternsBlobPool,
                  localDeltaPremisePatternsBlobPool);
            visit(ContainerTag::GoalBacktrackWantedKeys, goalBacktrackWantedKeys);
            visit(ContainerTag::GoalBacktrackWantedValues, goalBacktrackWantedValues);
            visit(ContainerTag::GoalBacktrackCatchersKeys, goalBacktrackCatchersKeys);
            visit(ContainerTag::GoalBacktrackCatchersValues, goalBacktrackCatchersValues);
            visit(ContainerTag::GoalBacktrackWaitingKeys, goalBacktrackWaitingKeys);
            visit(ContainerTag::GoalBacktrackWaitingValues, goalBacktrackWaitingValues);
        }

        // Current signed premise eligibility (the multiplication criterion)
        // and completed class coverage.
        ColdHashSet<PodKeyStore<int64_t>> usedAsPremiseCorePairs{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int64_t>>::KeysView usedAsPremiseCorePairsKeys{ &usedAsPremiseCorePairs };
        ColdHashSet<PodKeyStore<int64_t>> appliedPremiseCorePairs{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int64_t>>::KeysView appliedPremiseCorePairsKeys{ &appliedPremiseCorePairs };
        uint64_t usedAsPremiseRefreshEpoch = 1;
        uint64_t appliedPremiseSyncEpoch = 0;
        uint32_t appliedPremiseInsertEpoch = 0;
        // Transient dirty/clean epochs for the !joinOnly stamp cache in appliedPremiseCorePairs.
        bool appliedPatternStampsClean = false;
        uint64_t appliedPatternOverallEpoch = 0;
        uint64_t appliedPatternLocalEpoch = 0;
        uint64_t appliedPatternLocalDeltaEpoch = 0;
        uint64_t appliedPatternStoreVer = 0;
        uint64_t appliedPatternUsedHash = 0;
        int32_t appliedPatternUsedCount = -1;
        int64_t appliedPatternAnchorStamp = 0;
        uint64_t appliedPatternAppliedEpoch = 0;

        // Transient memoization for refreshUsedAsPremise (reset on canonical reload / discharge).
        bool usedAsPremiseCacheValid = false;
        uint64_t usedAsPremiseJoinRuleVer = 0;
        const void* usedAsPremiseStorePtr = nullptr;
        const void* usedAsPremiseStoreStreamPtr = nullptr;
        uint64_t usedAsPremiseStoreIdentity = 0;
        int32_t usedAsPremiseStoreCoreCount = -1;
        int32_t usedAsPremiseStoreCursor = -1;
        int usedAsPremiseStoreMode = -1;
        int32_t usedAsPremiseNameCount = -1;
        uint32_t usedAsPremiseNameEpoch = 0;
        uint64_t usedAsPremiseCoreHash = 0;

        /// @brief Derived per-source epoch-cached premise-pattern stamp table backed by
        ///        `LbMemory::manager`.
        ///
        /// @details
        /// Stores the distinct signed `(core, polarity)` additive stamp sums and shared
        /// closed-scope accumulator computed from one private `PremisePatternMap`
        /// (`overallHashMemory.premisePatterns`, `localPremisePatterns`, or
        /// `localDeltaPremisePatterns`). Backed by a `PagedVector<Entry>` on
        /// `LbMemory::manager` so the never-deloaded `Memory` shell stays compact and the
        /// distinct core count is unbounded. Survives raw-image eviction/reload through
        /// `hasRawChanges` / `markRawClean` and is cleared on canonical reload, discharge,
        /// `Memory::releaseStaticBlocks`, and `clearDerivedIntakeAndContraCaches`.
        ///
        /// @invariant `valid == false` implies `entries.size() == 0`, `epoch == 0`, and
        ///            `shared == 0`.
        /// @see refreshCachedPremisePatternStamps, premisePatternStampsCachedInto,
        ///      LbMemory::clearDerivedIntakeAndContraCaches.
        struct CachedPremisePatternMapStamps {
            /// @brief One cached signed-core additive stamp entry.
            struct Entry {
                int64_t corePair = 0;
                uint64_t sum = 0;
            };
            DirtyState dirty = DirtyState::Clean;
            PagedVector<Entry> entries;
            bool rawDirty = false;
            bool valid = false;
            uint64_t epoch = 0;
            uint64_t shared = 0;

            /// @brief Construct an empty premise-pattern stamp cache bound to @p arena.
            ///
            /// @details
            /// Initializes the backing `PagedVector<Entry>` against the owning block's
            /// `LbArena` and local `dirty` flag so cache mutations never escalate
            /// `LbMemory::dirty` for canonical v3 dumps.
            ///
            /// @param arena Owning block's `LbArena` (`&LbMemory::manager`), non-null.
            /// @see LbMemory::overallPatternStampCache, LbMemory::localPatternStampCache,
            ///      LbMemory::localDeltaPatternStampCache.
            explicit CachedPremisePatternMapStamps(LbArena* arena)
                : entries(arena, &dirty) {}

            /// @brief Discard all cached stamp entries and mark the cache invalid.
            ///
            /// @details
            /// Releases the backing `PagedVector<Entry>` pages on the owning `LbArena`,
            /// resets `valid`, `epoch`, and `shared`, and sets `rawDirty = true` whenever
            /// non-empty or valid state was cleared so a subsequent raw dump refreshes the
            /// image.
            ///
            /// @invariant On return, `valid == false`, `entries.size() == 0`, `epoch == 0`,
            ///            and `shared == 0`.
            /// @see LbMemory::clearDerivedIntakeAndContraCaches, Memory::releaseStaticBlocks.
            void clear() {
                if (entries.size() > 0 || valid) rawDirty = true;
                entries.clear();
                dirty = DirtyState::Clean;
                valid = false;
                epoch = 0;
                shared = 0;
            }

            /// @brief Report whether this derived cache changed since the last raw dump.
            ///
            /// @details
            /// Combines the explicit metadata dirty flag (`rawDirty`) with the backing
            /// `PagedVector<Entry>` dirty state so raw eviction never skips a modified
            /// stamp cache.
            ///
            /// @return True iff the cache has unsaved raw-image changes.
            /// @see markRawClean, LbMemory::hasRawDerivedIntakeOrContraChanges.
            bool hasRawChanges() const noexcept {
                return rawDirty || dirty != DirtyState::Clean;
            }

            /// @brief Clear raw-image dirty tracking after a raw dump or canonical release.
            ///
            /// @details
            /// Resets both `rawDirty` and `dirty` to clean once the current cache contents
            /// match the on-disk raw image or have been released before canonical deload.
            ///
            /// @see hasRawChanges, LbMemory::markRawDerivedIntakeOrContraClean.
            void markRawClean() noexcept {
                rawDirty = false;
                dirty = DirtyState::Clean;
            }

            /// @brief Return live arena bytes currently occupied by the cached stamp vector.
            ///
            /// @details
            /// Reports the byte footprint of `entries` for `LbMemory::visitLiveBytes` and
            /// memory accounting diagnostics.
            ///
            /// @return Live bytes held by `entries` (0 when empty or cleared).
            /// @see LbMemory::visitLiveBytes.
            int64_t liveBytes() const noexcept {
                return static_cast<int64_t>(entries.liveBytes());
            }
        };
        CachedPremisePatternMapStamps overallPatternStampCache{ &manager };
        CachedPremisePatternMapStamps localPatternStampCache{ &manager };
        CachedPremisePatternMapStamps localDeltaPatternStampCache{ &manager };

        // Saved derivation levels for OR convergence, keyed by NameMap
        // expression and case-scope ids: the levels of every conclusion a
        // frozen case booked in its cohort, saved at its freeze before its
        // wipe; the supporting levels of an equality-supported booking; and the
        // refutation levels of a retired case. A row leaves with the wipe of
        // its cohort's parent; the map deloads normally and clears at discharge.
        TypedColdSetMap<StatementKey, int> closedOrGoalLevels{ &manager, &dirty };
        TypedColdSetMap<StatementKey, int>::KeysView closedOrGoalLevelsKeys{ &closedOrGoalLevels.inner() };
        TypedColdSetMap<StatementKey, int>::RunStartsView closedOrGoalLevelsRunStarts{ &closedOrGoalLevels.inner() };
        TypedColdSetMap<StatementKey, int>::RunValuesView closedOrGoalLevelsValues{ &closedOrGoalLevels.inner() };

        // One canonical source store per block; its eight facets occupy
        // tags 829 through 836 and are discharged with active proof work.
        OrImplications orImplications{ &manager, &dirty };
        OrImplicationMatchIndex orImplicationMatches{ &manager };
        ExistenceLookupIndexes existenceLookups{ &manager };
        CanonicalUseIndexes canonicalUses{ &manager };
        UnaryCompositionStore unaryComposition{ &manager, &dirty };

        // A target/branch contribution cites its actual fact and the positive
        // equalities used in that branch. These are bookkeeping, not statements.
        // The paired level run lives in closedOrGoalLevels and survives freezing.
        TypedColdMap<StatementKey, int64_t> orSupportFacts{ &manager, &dirty };
        TypedColdMap<StatementKey, int64_t>::KeysView orSupportFactsKeys{ &orSupportFacts.inner() };
        TypedColdMap<StatementKey, int64_t>::ValuesView orSupportFactsValues{ &orSupportFacts.inner() };
        TypedColdSetMap<StatementKey, int64_t> orSupportEqualities{ &manager, &dirty };
        TypedColdSetMap<StatementKey, int64_t>::KeysView orSupportEqualitiesKeys{ &orSupportEqualities.inner() };
        TypedColdSetMap<StatementKey, int64_t>::RunStartsView orSupportEqualitiesRunStarts{ &orSupportEqualities.inner() };
        TypedColdSetMap<StatementKey, int64_t>::RunValuesView orSupportEqualitiesValues{ &orSupportEqualities.inner() };

        // Complete scope-visible classes, used only for canonical identities.
        TypedColdBlobMap<NameId, EquivalenceClass> canonicalEquivalenceClassesMap{ &manager, &dirty };
        TypedColdBlobMap<NameId, EquivalenceClass>::KeysView canonicalEquivalenceClassesKeys{ &canonicalEquivalenceClassesMap.inner() };
        TypedColdBlobMap<NameId, EquivalenceClass>::RunStartsView canonicalEquivalenceClassesRunStarts{ &canonicalEquivalenceClassesMap.inner() };
        TypedColdBlobMap<NameId, EquivalenceClass>::BlobStartsView canonicalEquivalenceClassesBlobStarts{ &canonicalEquivalenceClassesMap.inner() };
        TypedColdBlobMap<NameId, EquivalenceClass>::BlobPoolView canonicalEquivalenceClassesBlobPool{ &canonicalEquivalenceClassesMap.inner() };

        // Previous target-scope normal/special representatives and pending
        // canonical changes, keyed by (member, scope), independently of application.
        TypedColdMap<int64_t, int64_t> canonicalMemberRepresentatives{ &manager, &dirty };
        TypedColdMap<int64_t, int64_t>::KeysView canonicalMemberRepresentativesKeys{ &canonicalMemberRepresentatives.inner() };
        TypedColdMap<int64_t, int64_t>::ValuesView canonicalMemberRepresentativesValues{ &canonicalMemberRepresentatives.inner() };
        TypedColdMap<int64_t, int32_t> canonicalClassChanges{ &manager, &dirty };
        TypedColdMap<int64_t, int32_t>::KeysView canonicalClassChangesKeys{ &canonicalClassChanges.inner() };
        TypedColdMap<int64_t, int32_t>::ValuesView canonicalClassChangesValues{ &canonicalClassChanges.inner() };

        // Source/scope receipts: completed construction bits 0..1 and queued bits 2..3.
        TypedColdMap<int64_t, int32_t> existenceReplays{ &manager, &dirty };
        TypedColdMap<int64_t, int32_t>::KeysView existenceReplaysKeys{ &existenceReplays.inner() };
        TypedColdMap<int64_t, int32_t>::ValuesView existenceReplaysValues{ &existenceReplays.inner() };

        // Integration trials (D-481),
        // keyed by the packed (canonical source, parent scope) pair. An open
        // record leaves with its trial scope, every record with its parent
        // scope (`wipeSubtrees`). Dischargeable.
        TypedColdMap<int64_t, IntegrationTrialRec> integrationTrials{ &manager, &dirty };
        TypedColdMap<int64_t, IntegrationTrialRec>::KeysView integrationTrialsKeys{ &integrationTrials.inner() };
        TypedColdMap<int64_t, IntegrationTrialRec>::ValuesView integrationTrialsValues{ &integrationTrials.inner() };
        // What each integration trial admits on success, keyed by the packed
        // (trial scope, index) pair: indices below the record's
        // `witnessCount` hold (slot ordinal, witness name) pairs in slot
        // order, the next `expressionCount` hold (kind, expression) pairs,
        // kind `kIntegrationTrialStatement` or `kIntegrationTrialRule`
        // (D-481). Leaves with its record.
        // Dischargeable.
        TypedColdMap<int64_t, int64_t> integrationTrialContents{ &manager, &dirty };
        TypedColdMap<int64_t, int64_t>::KeysView integrationTrialContentsKeys{ &integrationTrialContents.inner() };
        TypedColdMap<int64_t, int64_t>::ValuesView integrationTrialContentsValues{ &integrationTrialContents.inner() };
        // Induction eats (D-519),
        // keyed by the scope where the induction hypothesis admitted a witness:
        // the slot it ate there — the admitting template's id, or
        // `Memory::kStrongInductionSlot` for the strong demand. One order per
        // path: at that scope the hypothesis eats no other slot. Leaves with
        // its scope (`wipeSubtrees`). Dischargeable.
        TypedColdMap<int64_t, int32_t> inductionEats{ &manager, &dirty };
        TypedColdMap<int64_t, int32_t>::KeysView inductionEatsKeys{ &inductionEats.inner() };
        TypedColdMap<int64_t, int32_t>::ValuesView inductionEatsValues{ &inductionEats.inner() };
        // Induction tree settlement (D-520): the burst's
        // firings of the induction hypothesis at induction scopes, drained and
        // reset every burst by `Memory::settleInductionTrees`; and the roots of
        // settled trees, whose first firing wiped the rest of the tree - no
        // induction scope opens below a settled root. A settled root leaves
        // with its scope (`wipeSubtrees`). Both dischargeable.
        ColdHashSet<PodKeyStore<NameId>> inductionFirings{ &manager, &dirty };
        ColdHashSet<PodKeyStore<NameId>>::KeysView inductionFiringsKeys{ &inductionFirings };
        ColdHashSet<PodKeyStore<NameId>> inductionSettledRoots{ &manager, &dirty };
        ColdHashSet<PodKeyStore<NameId>>::KeysView inductionSettledRootsKeys{ &inductionSettledRoots };
        // ORs reached by unfolding a conjecture premise (NameMap expression ids
        // at main) awaiting the flag-6 unconditional-ordis mail; `fillMailOut`
        // erases each once it ships
        // (D-528). Dischargeable.
        ColdHashSet<PodKeyStore<NameId>> pendingUnconditionalOrdis{ &manager, &dirty };
        ColdHashSet<PodKeyStore<NameId>>::KeysView pendingUnconditionalOrdisKeys{ &pendingUnconditionalOrdis };
        // OR cohorts (lbStateInterner cohort ids) opened from a conjecture
        // premise's OR, in place or on a flag-6 arrival: each case
        // `drainPendingOrReleases` releases carries the forced signal, and the
        // absorb disintegrates it with force_ witnesses
        // (D-527). Dischargeable.
        ColdHashSet<PodKeyStore<int32_t>> forcedOrCohorts{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int32_t>>::KeysView forcedOrCohortsKeys{ &forcedOrCohorts };
        // OR cohorts (lbStateInterner cohort ids) opened through a demand whose
        // source is an induction hypothesis rule (the hypothesis's missing
        // expression): `drainPendingOrReleases` releases their cases below an
        // unsettled induction scope, exempt from the I-328 block
        // (D-575). Dischargeable.
        ColdHashSet<PodKeyStore<int32_t>> hypothesisOrCohorts{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int32_t>>::KeysView hypothesisOrCohortsKeys{ &hypothesisOrCohorts };
        // Goal-driven marked-head implications already installed: their rule
        // owners (`packRuleOwner` of the identity text's ruleInterner id and
        // the install scope's NameMap id). `IntegrationProcessor::serveGoalNearMiss`
        // installs each once, since an LMV run appends without dedup
        // (D-574). Dischargeable.
        ColdHashSet<PodKeyStore<int64_t>> goalDemandInstalls{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int64_t>>::KeysView goalDemandInstallsKeys{ &goalDemandInstalls };
        // Goal shots: `packInt32Pair` of the shot's marked expression
        // (`valueInterner` id) and its scope (NameMap id, low half). An entry
        // is a fired shot of a goal's flat integration rule, at its firing
        // scope (D-892), or a shot the rule read forms from a rule that
        // concludes a goal, at the goal's scope
        // (`AdmissionMemory::askRulesOfGoals`, D-1051).
        // `AdmissionMemory::rerunGoalShots` reruns their rule search when the
        // block's originals, its theorem-store cursor or its goals change; an
        // entry leaves with its scope.
        // Dischargeable.
        ColdHashSet<PodKeyStore<int64_t>> goalShots{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int64_t>>::KeysView goalShotsKeys{ &goalShots };
        // Implication-defined ground goal near-misses: `packInt32Pair` of the
        // ground expression (`valueInterner` id) and its firing scope (NameMap
        // id, low half). `IntegrationProcessor::prepareGoalNearMissImplicationReductios`
        // consumes them at Phase-3 local quiescence; an entry leaves with its scope.
        // Dischargeable.
        ColdHashSet<PodKeyStore<int64_t>> goalNearMisses{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int64_t>>::KeysView goalNearMissesKeys{ &goalNearMisses };
        // Goal back tracking (`GoalBacktrack`): the wanted statements
        // (`GoalBacktrackWanted`, keyed by statement text and scope), the
        // one-shot catchers (`GoalBacktrackCatcher`, keyed by the catcher's
        // rule owner) and the waiting premises (`GoalBacktrackWaiting`, keyed
        // by the missing premise and its scope). Every key carries its scope
        // in the low half; a record leaves with its scope
        // (`Memory::wipeSubtrees`). Dischargeable.
        TypedColdMap<int64_t, GoalBacktrackWanted> goalBacktrackWanted{ &manager, &dirty };
        TypedColdMap<int64_t, GoalBacktrackWanted>::KeysView goalBacktrackWantedKeys{ &goalBacktrackWanted.inner() };
        TypedColdMap<int64_t, GoalBacktrackWanted>::ValuesView goalBacktrackWantedValues{ &goalBacktrackWanted.inner() };
        TypedColdMap<int64_t, GoalBacktrackCatcher> goalBacktrackCatchers{ &manager, &dirty };
        TypedColdMap<int64_t, GoalBacktrackCatcher>::KeysView goalBacktrackCatchersKeys{ &goalBacktrackCatchers.inner() };
        TypedColdMap<int64_t, GoalBacktrackCatcher>::ValuesView goalBacktrackCatchersValues{ &goalBacktrackCatchers.inner() };
        TypedColdMap<int64_t, GoalBacktrackWaiting> goalBacktrackWaiting{ &manager, &dirty };
        TypedColdMap<int64_t, GoalBacktrackWaiting>::KeysView goalBacktrackWaitingKeys{ &goalBacktrackWaiting.inner() };
        TypedColdMap<int64_t, GoalBacktrackWaiting>::ValuesView goalBacktrackWaitingValues{ &goalBacktrackWaiting.inner() };
        // Integrations a join batch prepared at an OR case for the canonical
        // form of an ancestor goal: `packStatementKey` of the form (NameMap
        // id) and the case scope. `WatchProcessor::serveCaseGoalInCanonicalNames`
        // prepares each once; an entry leaves with its case scope
        // (D-921). Dischargeable.
        ColdHashSet<PodKeyStore<int64_t>> caseGoalIntegrations{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int64_t>>::KeysView caseGoalIntegrationsKeys{ &caseGoalIntegrations };
        // Catch gate rules (D-880): the rule-interner
        // id of each gate rule's identity to the template ids of the bare
        // keys of the catchers it serves, so a fired permission wakes their
        // parks. A rule identity is never reused within a block, so an entry
        // outlives every scope wipe. Dischargeable.
        TypedColdSetMap<int32_t, int32_t> catchGateKeys{ &manager, &dirty };
        TypedColdSetMap<int32_t, int32_t>::KeysView catchGateKeysKeys{ &catchGateKeys.inner() };
        TypedColdSetMap<int32_t, int32_t>::RunStartsView catchGateKeysRunStarts{ &catchGateKeys.inner() };
        TypedColdSetMap<int32_t, int32_t>::RunValuesView catchGateKeysValues{ &catchGateKeys.inner() };
        // Catch permissions: `packInt32Pair` of a gate rule's identity id and
        // the firing scope (NameMap id, low half) to the template ids of the
        // rule's fired heads (the index and value each shoots). An entry
        // leaves with its scope (D-880).
        // Dischargeable.
        TypedColdSetMap<int64_t, int32_t> catchPermissions{ &manager, &dirty };
        TypedColdSetMap<int64_t, int32_t>::KeysView catchPermissionsKeys{ &catchPermissions.inner() };
        TypedColdSetMap<int64_t, int32_t>::RunStartsView catchPermissionsRunStarts{ &catchPermissions.inner() };
        TypedColdSetMap<int64_t, int32_t>::RunValuesView catchPermissionsValues{ &catchPermissions.inner() };
        // Scopes (NameMap ids) where the induction hypothesis shot: a
        // statement fired by an installed induction hypothesis rule reached
        // the statement door there (`recursionHead`). A commit served by an
        // ancestor's integration demand updates the ancestor's instruction
        // only after a shot on its path
        // (`AdmissionMemory::hypothesisShotOnPath`,
        // D-572). An entry leaves with its
        // scope. Dischargeable.
        ColdHashSet<PodKeyStore<NameId>> hypothesisShots{ &manager, &dirty };
        ColdHashSet<PodKeyStore<NameId>>::KeysView hypothesisShotsKeys{ &hypothesisShots };
        // Int scopes of premise-bound integrations
        // (D-578). `intScopes`: each open int scope
        // (NameMap id) -> `packInt32Pair(goal group, premise level)`, the goal
        // group being the NameMap id of the opening instruction's integration
        // goal with unlabelled markers; an entry leaves with its scope.
        // `intScopeGroups`: goal group -> the bit set of its premises' block
        // levels, bit 62 (`kIntScopeGroupPromoted`) set once the group was
        // promoted. `intScopeFirstFinish`:
        // `packInt32Pair(goal group, premise level)` -> the premise's first
        // finished scope. Both group tables outlive the wipe of the promoted
        // scopes: a group promotes once. A first finish of a group not yet
        // promoted leaves with its scope. All three dischargeable.
        TypedColdMap<int64_t, int64_t> intScopes{ &manager, &dirty };
        TypedColdMap<int64_t, int64_t>::KeysView intScopesKeys{ &intScopes.inner() };
        TypedColdMap<int64_t, int64_t>::ValuesView intScopesValues{ &intScopes.inner() };
        TypedColdMap<int64_t, int64_t> intScopeGroups{ &manager, &dirty };
        TypedColdMap<int64_t, int64_t>::KeysView intScopeGroupsKeys{ &intScopeGroups.inner() };
        TypedColdMap<int64_t, int64_t>::ValuesView intScopeGroupsValues{ &intScopeGroups.inner() };
        TypedColdMap<int64_t, int64_t> intScopeFirstFinish{ &manager, &dirty };
        TypedColdMap<int64_t, int64_t>::KeysView intScopeFirstFinishKeys{ &intScopeFirstFinish.inner() };
        TypedColdMap<int64_t, int64_t>::ValuesView intScopeFirstFinishValues{ &intScopeFirstFinish.inner() };
        // Size markers of a weak step block: the values (`valueInterner` ids)
        // filled into an integration instruction there, at the route-3
        // commit or the statement fill, each through a key connected to the
        // induction. A later key holding one is connected too
        // (D-583). A witness name is never
        // reused within a block, so an entry outlives every scope wipe.
        // Dischargeable.
        ColdHashSet<PodKeyStore<int32_t>> sizeMarkers{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int32_t>>::KeysView sizeMarkersKeys{ &sizeMarkers };
        // Depth-0 counterexample witnesses (`valueInterner` ids) materialized in
        // a strong step block from a negative implication whose arguments are
        // allowed induction digits (outside `_if_` scopes). Dischargeable.
        ColdHashSet<PodKeyStore<int32_t>> lemmaCounterexampleWitnesses{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int32_t>>::KeysView lemmaCounterexampleWitnessesKeys{ &lemmaCounterexampleWitnesses };
        // Compound-internal witnesses: the witnesses (`valueInterner` ids) a
        // route-3 commit wrote into a part of an integration instruction
        // other than the root's output, the root a compound operator with
        // its output marked (the product t inside `mac`). The witnesses of
        // one compound operator's integration share one integration depth,
        // so a later expansion counts each at its depth minus one
        // (D-886). A witness name is never reused within
        // a block, so an entry outlives every scope wipe. Dischargeable.
        ColdHashSet<PodKeyStore<int32_t>> compoundInternalWitnesses{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int32_t>>::KeysView compoundInternalWitnessesKeys{ &compoundInternalWitnesses };
        // One-way witnesses: the witnesses (NameMap ids) a route-3 commit
        // wrote into an integration instruction. The statement fill never
        // tries one of them, or a name of its class at the deposit scope, as
        // a marker again (D-585). A witness name is never
        // reused within a block, so an entry outlives every scope wipe.
        // Dischargeable.
        ColdHashSet<PodKeyStore<int32_t>> oneWayWitnesses{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int32_t>>::KeysView oneWayWitnessesKeys{ &oneWayWitnesses };
        // OR cohorts (lbStateInterner cohort ids) a twin block opened as its
        // case experiment: `drainPendingOrReleases` releases their starter
        // case and never another one
        // (D-588). Dischargeable.
        ColdHashSet<PodKeyStore<int32_t>> experimentOrCohorts{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int32_t>>::KeysView experimentOrCohortsKeys{ &experimentOrCohorts };
        // Marked premise groups (D-740): each entry
        // is `packInt32Pair(group text id, scope)`, the group text an
        // `lbStateInterner` text `<trigger>|<marked premises>|<other
        // premises>` (premises joined by `;`, bare names, `marker` at the
        // trigger's uniquely definable position) and the scope the NameMap id
        // of the trigger key's scope. `markedPremiseGroupsWoken` holds the
        // groups whose parked existences were woken (once; the built-on-demand
        // rules are offered every burst). Both leave with their scope
        // (`wipeSubtrees`).
        // Dischargeable.
        ColdHashSet<PodKeyStore<int64_t>> markedPremiseGroups{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int64_t>>::KeysView markedPremiseGroupsKeys{ &markedPremiseGroups };
        ColdHashSet<PodKeyStore<int64_t>> markedPremiseGroupsWoken{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int64_t>>::KeysView markedPremiseGroupsWokenKeys{ &markedPremiseGroupsWoken };
        // The witnesses forced bracket heads minted
        // (D-881): the NameMap ids of the forced witnesses
        // the disintegration of a forced bracket head minted, its products
        // and sums (`BracketOpeningProcessor::noteBracketWitnesses`). A firing
        // whose facts hold one is not forced. A witness name is never reused
        // within a block, so an entry outlives every scope wipe.
        // Dischargeable.
        ColdHashSet<PodKeyStore<int32_t>> bracketWitnesses{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int32_t>>::KeysView bracketWitnessesKeys{ &bracketWitnesses };
        // The forced bracket heads (D-881): each entry is
        // `packInt32Pair(head id, scope)`, the head's NameMap id as the
        // firing drain deposits it and the scope the NameMap id of `main`.
        // The statement door records the witnesses such a head's
        // disintegration mints in `bracketWitnesses`. Leave with their scope
        // (`wipeSubtrees`). Dischargeable.
        ColdHashSet<PodKeyStore<int64_t>> bracketForcedHeads{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int64_t>>::KeysView bracketForcedHeadsKeys{ &bracketForcedHeads };
        // The brackets opened (D-881): each entry is
        // `packInt32Pair(bracket text id, scope)`, the bracket text an
        // `lbStateInterner` text (`bracketText`: the lemma, then its values
        // with each addition bracket's inputs in byte order) and the scope
        // the NameMap id of `main`. A firing whose bracket is here is not
        // forced, so a bracket and its commuted twin are one opening. Leave
        // with their scope (`wipeSubtrees`). Dischargeable.
        ColdHashSet<PodKeyStore<int64_t>> bracketsOpened{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int64_t>>::KeysView bracketsOpenedKeys{ &bracketsOpened };
        // Named values (D-1038): the
        // NameMap ids of the witnesses that a positive statement known at
        // `main` gives as the value of a compound operator with one uniquely
        // definable output, every other argument of the statement no unknown,
        // or as the value of a given function at a named index
        // (`(in2[i,x,F])`: i no unknown; F's class representative at `main`
        // a fixed or a forced name, no product of recursion; neither F nor
        // that representative an argument of the anchor; F held at a
        // single-valued slot of a row known at `main`;
        // D-1039)
        // (`IntegrationProcessor::recordNamedValue`). Written where a
        // statement row becomes known (`StatementMemory::addStatement`,
        // `WatchProcessor::commitDerivedLocalRow`), in phases 1 and 3 and at
        // the single-threaded seams; read by the request gate in phase 2
        // (`HashRequestGenerator::secondaryValueOf`). Only statements at
        // `main` are recorded and `main` is never wiped, so no scope wipe
        // touches it. Dischargeable.
        ColdHashSet<PodKeyStore<int32_t>> namedValueIds{ &manager, &dirty };
        ColdHashSet<PodKeyStore<int32_t>>::KeysView namedValueIdsKeys{ &namedValueIds };
        // The original integration goal each integration rule serves
        // (D-777): key the rule owner
        // (`packRuleOwner` of the rule text's ruleInterner id and the install
        // scope's NameMap id), value the goal's `valueInterner` id. Written
        // when an instruction installs the rule
        // (`CompactRuleProcessor::installExpandedIntegrationCompact`; a rule
        // two carriers expand to keeps its first installer's goal), carried
        // to the canonical rule of a class-merge re-form, erased when the
        // rule's last carrier leaves (`removeCompactExpansion`) or its scope
        // closes (`wipeSubtrees`). A marker firing of one of the rule's copies
        // prepares its missing premise under this goal. Dischargeable.
        TypedColdMap<int64_t, int32_t> integrationRuleGoals{ &manager, &dirty };
        TypedColdMap<int64_t, int32_t>::KeysView integrationRuleGoalsKeys{ &integrationRuleGoals.inner() };
        TypedColdMap<int64_t, int32_t>::ValuesView integrationRuleGoalsValues{ &integrationRuleGoals.inner() };
        // The join engine's rules of this block: every rule pool in one store
        // (JoinRuleStore), written by the install doors in every batch.
        JoinRuleStore joinRules{ &manager, &dirty };
        // The statement keys (`packStatementKey`) of the rows the block's last
        // shared-fact intake read, sorted: a row whose key is not among them
        // is new to the next intake (D-869).
        PagedVector<int64_t> sharedIntakeRowKeys{ &manager, &dirty };
        // Contradiction-scope demand (D-560): every
        // open `contradiction_` scope a reductio pushed (a negated compound's,
        // `prepareNegatedCompoundContradiction`, or a step block's head's,
        // `prepareStepHeadContradiction`), keyed by its scope id, with
        // 0 until the demand drain has matched the facts visible there against
        // the rule heads that negate them, 1 after. Leaves with its scope
        // (`wipeSubtrees`). Dischargeable.
        TypedColdMap<int64_t, int32_t> contradictionScopes{ &manager, &dirty };
        TypedColdMap<int64_t, int32_t>::KeysView contradictionScopesKeys{ &contradictionScopes.inner() };
        TypedColdMap<int64_t, int32_t>::ValuesView contradictionScopesValues{ &contradictionScopes.inner() };
        // The demand's derived fact index: the facts those scopes see under
        // the masked keys of the rule heads that negate them. Never deloaded;
        // cleared at the release seam, the canonical reload, discharge and
        // every teardown; the raw image carries it verbatim.
        ContradictionFactIndex contradictionFacts{ &manager };
        // Derived predicate-polarity posting index over `joinRules` for
        // `SharedFactIntake`. Same I-117 lifecycle as `contradictionFacts`.
        OwnJoinRuleIndex ownJoinRuleIndex{ &manager };
        // Derived O(1) lookup index over `Memory::processedOrLedger`. Same
        // I-117 lifecycle as `ownJoinRuleIndex`.
        ProcessedOrLookup processedOrLookup{ &manager };
        // Derived latch + epoch/count/entries watermark indicating whether any
        // recursion-owned or bit-2 status entry exists in `admissionMap`.
        bool hasRecursionAdmissionStatus = false;
        uint32_t admissionStatusCheckedEpoch = 0;
        int32_t admissionStatusCheckedCount = -1;
        int32_t admissionStatusCheckedEntries = -1;

        // Derived epoch bumped by every production `intStatementLevelsMap`
        // mutation so contraposition caches detect level-run updates in O(1).
        uint64_t statementLevelsMutEpoch = 0;

        // Derived dirty flag set whenever external erasers remove rows from
        // `intLocalEncodedStatements` without touching `intLocalEncodedStatementsSet`.
        bool localEncodedSetStale = false;

        // Derived sorted canonical-rewrite snapshot for `SharedFactIntake::run`
        // (`(uint64(uint32(member)) << 32) | uint32(representative)`).
        DirtyState sharedIntakeRewritesDirty = DirtyState::Clean;
        PagedVector<uint64_t> sharedIntakeRewrites{ &manager, &sharedIntakeRewritesDirty };
        bool sharedIntakeRewritesValid = false;
        bool sharedIntakeRewritesRawDirty = false;

        // Derived block-to-shared `NameId` cache for `SharedFactIntake::run`:
        // positive entries mirror `mailInterner()` IDs, negative entries cache
        // `-blockNameId` misses valid until `mailInterner()` grows or resets.
        DirtyState sharedNameCacheDirty = DirtyState::Clean;
        PagedVector<NameId> sharedNameCache{ &manager, &sharedNameCacheDirty };
        bool sharedNameCacheRawDirty = false;
        int32_t sharedNameCacheInternerCount = 0;
        uint32_t sharedNameCacheInternerEpoch = 0;
        int32_t sharedNameCacheNameCount = 0;
        uint32_t sharedNameCacheNameEpoch = 0;
        /// Last observed `ruleStoreBlock->joinRules.clearEpoch` so a theorem-store
        /// `withdraw` invalidates `Memory::sharedStoreRulesSeen`.
        uint64_t sharedStoreRulesClearEpoch = 0;

        // Derived clean-state watermarks for
        // `EquivalenceProcessor::deriveEqualityContrapositions`.
        bool eqContraRawDirty = false;
        bool eqContraCleanValid = false;
        bool eqContraHadIgnored = false;
        int32_t eqContraStmtCount = -1;
        int32_t eqContraKnownCount = -1;
        int32_t eqContraLevelsCount = -1;
        int32_t eqContraLevelsVals = -1;
        int32_t eqContraFrozenCount = -1;
        int32_t eqContraLastLevel = -1;
        uint32_t eqContraKnownEpoch = 0;
        uint32_t eqContraFrozenEpoch = 0;
        uint64_t eqContraEraseEpoch = 0;
        uint64_t eqContraLevelsEpoch = 0;

        // Derived filtered rule cache & watermarks for
        // `EquivalenceProcessor::deriveUnaryRuleContrapositions`.
        DirtyState unaryContraDirty = DirtyState::Clean;
        PagedVector<UnaryContraCachedRule> unaryContraRules{ &manager, &unaryContraDirty };
        bool unaryContraRawDirty = false;
        int32_t unaryContraRulesSynced = 0;
        uint64_t unaryContraRulesEpoch = 0;
        int32_t unaryContraCheckedRuleCount = -1;
        uint64_t unaryContraCheckedRulesEpoch = 0;
        bool unaryContraCleanValid = false;
        bool unaryContraHadIgnored = false;
        int32_t unaryContraStmtCount = -1;
        int32_t unaryContraKnownCount = -1;
        int32_t unaryContraLevelsCount = -1;
        int32_t unaryContraLevelsVals = -1;
        int32_t unaryContraFrozenCount = -1;
        int32_t unaryContraLastLevel = -1;
        uint32_t unaryContraKnownEpoch = 0;
        uint32_t unaryContraFrozenEpoch = 0;
        uint64_t unaryContraEraseEpoch = 0;
        uint64_t unaryContraLevelsEpoch = 0;
        PagedVector<UnaryContraKnownHead> unaryContraKnownHeads{ &manager, &unaryContraDirty };
        ColdHashSet<PodKeyStore<NameId>> unaryContraKnownHeadOrigs{ &manager, &unaryContraDirty };
        PagedVector<int64_t> unaryContraIndexedHeadKeys{ &manager, &unaryContraDirty };
        int32_t unaryContraKnownHeadsSynced = 0;
        uint64_t unaryContraKnownHeadsEraseEpoch = 0;
        int32_t unaryContraKnownHeadsNameCount = 0;
        bool unaryContraKnownHeadsHasUnmintedArg = false;
        bool unaryContraKnownHeadsSorted = true;

        /// @brief Release derived `SharedFactIntake` and contraposition caches
        ///        while tracking raw-image invalidation.
        ///
        /// @details Clears derived intake rewrites, shared-name cache, and
        ///          equality/unary contraposition caches and resets transient
        ///          watermarks on reload, copy, or store reset.
        /// @return Nothing.
        void clearDerivedIntakeAndContraCaches() {
            if (sharedIntakeRewrites.size() > 0 || sharedIntakeRewritesValid) {
                sharedIntakeRewritesRawDirty = true;
            }
            sharedIntakeRewrites.clear();
            sharedIntakeRewritesDirty = DirtyState::Clean;
            sharedIntakeRewritesValid = false;

            if (sharedNameCache.size() > 0 || sharedNameCacheInternerCount > 0 || sharedNameCacheNameCount > 0) {
                sharedNameCacheRawDirty = true;
            }
            sharedNameCache.clear();
            sharedNameCacheDirty = DirtyState::Clean;
            sharedNameCacheInternerCount = 0;
            sharedNameCacheInternerEpoch = 0;
            sharedNameCacheNameCount = 0;
            sharedNameCacheNameEpoch = 0;
            sharedStoreRulesClearEpoch = 0;

            if (eqContraCleanValid) {
                eqContraRawDirty = true;
            }
            eqContraCleanValid = false;
            eqContraHadIgnored = false;
            eqContraStmtCount = -1;
            eqContraKnownCount = -1;
            eqContraLevelsCount = -1;
            eqContraLevelsVals = -1;

            usedAsPremiseCacheValid = false;
            usedAsPremiseCoreHash = 0;
            overallPatternStampCache.clear();
            localPatternStampCache.clear();
            localDeltaPatternStampCache.clear();
            eqContraFrozenCount = -1;
            eqContraLastLevel = -1;
            eqContraKnownEpoch = 0;
            eqContraFrozenEpoch = 0;
            eqContraEraseEpoch = 0;
            eqContraLevelsEpoch = 0;

            if (unaryContraRules.size() > 0 || unaryContraRulesSynced > 0 || unaryContraCleanValid
                || unaryContraKnownHeads.size() > 0 || unaryContraKnownHeadOrigs.count() > 0
                || unaryContraIndexedHeadKeys.size() > 0 || unaryContraKnownHeadsSynced > 0) {
                unaryContraRawDirty = true;
            }
            unaryContraRules.clear();
            unaryContraKnownHeads.clear();
            unaryContraKnownHeadOrigs.resetToFresh();
            unaryContraIndexedHeadKeys.clear();
            unaryContraDirty = DirtyState::Clean;
            unaryContraRulesSynced = 0;
            unaryContraRulesEpoch = 0;
            unaryContraCheckedRuleCount = -1;
            unaryContraCheckedRulesEpoch = 0;
            unaryContraCleanValid = false;
            unaryContraHadIgnored = false;
            unaryContraStmtCount = -1;
            unaryContraKnownCount = -1;
            unaryContraLevelsCount = -1;
            unaryContraLevelsVals = -1;
            unaryContraFrozenCount = -1;
            unaryContraLastLevel = -1;
            unaryContraKnownEpoch = 0;
            unaryContraFrozenEpoch = 0;
            unaryContraEraseEpoch = 0;
            unaryContraLevelsEpoch = 0;
            unaryContraKnownHeadsSynced = 0;
            unaryContraKnownHeadsEraseEpoch = 0;
            unaryContraKnownHeadsNameCount = 0;
            unaryContraKnownHeadsHasUnmintedArg = false;
            unaryContraKnownHeadsSorted = true;
        }

        /// @brief Whether any derived Exp-5 intake or contraposition cache has
        ///        unflushed raw-arena changes since the last raw snapshot.
        ///
        /// @details Checks both raw-dirty latches and underlying `DirtyState`
        ///          flags for all derived intake/contraposition containers.
        /// @return True when a clean raw eviction cannot skip writing.
        bool hasRawDerivedIntakeOrContraChanges() const noexcept {
            return sharedIntakeRewritesRawDirty
                || sharedNameCacheRawDirty
                || eqContraRawDirty
                || unaryContraRawDirty
                || sharedIntakeRewritesDirty != DirtyState::Clean
                || sharedNameCacheDirty != DirtyState::Clean
                || unaryContraDirty != DirtyState::Clean
                || overallPatternStampCache.hasRawChanges()
                || localPatternStampCache.hasRawChanges()
                || localDeltaPatternStampCache.hasRawChanges();
        }

        /// @brief Mark derived Exp-5 intake and contraposition caches clean
        ///        after writing a raw arena snapshot.
        ///
        /// @details Resets all derived intake/contraposition raw-dirty latches
        ///          and container `DirtyState` flags once RAM matches disk.
        /// @return Nothing.
        void markRawDerivedIntakeOrContraClean() noexcept {
            sharedIntakeRewritesRawDirty = false;
            sharedNameCacheRawDirty = false;
            eqContraRawDirty = false;
            unaryContraRawDirty = false;
            sharedIntakeRewritesDirty = DirtyState::Clean;
            sharedNameCacheDirty = DirtyState::Clean;
            unaryContraDirty = DirtyState::Clean;
            overallPatternStampCache.markRawClean();
            localPatternStampCache.markRawClean();
            localDeltaPatternStampCache.markRawClean();
        }

        /// @brief Enumerate the statified containers in tag order
        ///        (read-only).
        ///
        /// @param visit Callable accepting `(ContainerTag, const container&)`
        ///              for every statified container.
        template <typename Visitor>
        void visitContainers(Visitor&& visit) const {
            visit(ContainerTag::IntEncodedStatements, intEncodedStatements);
            visit(ContainerTag::IntLocalEncodedStatements,
                  intLocalEncodedStatements);
            visit(ContainerTag::IntLocalEncodedStatementsDelta,
                  intLocalEncodedStatementsDelta);
            visit(ContainerTag::IntExternalStatements,
                  intExternalStatements);
            visit(ContainerTag::TemplateStringLengths,
                  templateStringsLengths);
            visit(ContainerTag::TemplateStringBytes, templateStringsBytes);
            visit(ContainerTag::ValueStringLengths, valueStringsLengths);
            visit(ContainerTag::ValueStringBytes, valueStringsBytes);
            visit(ContainerTag::OriginStringLengths, originStringsLengths);
            visit(ContainerTag::OriginStringBytes, originStringsBytes);
            visit(ContainerTag::RuleStringLengths, ruleStringsLengths);
            visit(ContainerTag::RuleStringBytes, ruleStringsBytes);
            visit(ContainerTag::LbStateStringLengths, lbStateStringsLengths);
            visit(ContainerTag::LbStateStringBytes, lbStateStringsBytes);
            visit(ContainerTag::NameStringLengths, nameStringsLengths);
            visit(ContainerTag::NameStringBytes, nameStringsBytes);
            visit(ContainerTag::SubStringLengths, subStringsLengths);
            visit(ContainerTag::SubStringBytes, subStringsBytes);
            visit(ContainerTag::ValidityNodes, validityNodes);
            visit(ContainerTag::IntValidityNamesToFilter,
                  intValidityNamesToFilterKeys);
            visit(ContainerTag::IntAxedVariables, intAxedVariablesKeys);
            visit(ContainerTag::PendingWipeScopes, pendingWipeScopesKeys);
            visit(ContainerTag::OrDisjunctCountKeys, orDisjunctCountKeys);
            visit(ContainerTag::OrDisjunctCountValues, orDisjunctCountValues);
            visit(ContainerTag::IntLocalEncodedStatementsSet,
                  intLocalEncodedStatementsSetKeys);
            visit(ContainerTag::IntWeakVariables, intWeakVariablesKeys);
            visit(ContainerTag::IntegrationPrepared, integrationPreparedKeys);
            visit(ContainerTag::IntegrationPreparedMarker,
                  integrationPreparedMarkerKeys);
            visit(ContainerTag::ExpandedImplications, expandedImplicationsKeys);
            visit(ContainerTag::IntKnownStatementsKeys, intKnownStatementsKeys);
            visit(ContainerTag::IntKnownStatementsValues,
                  intKnownStatementsValues);
            visit(ContainerTag::IntStatementLevelsMapKeys,
                  intStatementLevelsMapKeys);
            visit(ContainerTag::IntStatementLevelsMapRunStarts,
                  intStatementLevelsMapRunStarts);
            visit(ContainerTag::IntStatementLevelsMapValues,
                  intStatementLevelsMapValues);
            visit(ContainerTag::OrBookkeepingKeys, orBookkeepingKeys);
            visit(ContainerTag::OrBookkeepingRunStarts, orBookkeepingRunStarts);
            visit(ContainerTag::OrBookkeepingValues, orBookkeepingValues);
            visit(ContainerTag::EqClassSttmntIndexMapMapLengths,
                  eqClassSttmntIndexMapMapLengths);
            visit(ContainerTag::EqClassSttmntIndexMapMapBytes,
                  eqClassSttmntIndexMapMapBytes);
            visit(ContainerTag::EqClassSttmntIndexMapMapValues,
                  eqClassSttmntIndexMapMapValues);
            visit(ContainerTag::EquivalenceClassesKeys,
                  equivalenceClassesMapKeys);
            visit(ContainerTag::EquivalenceClassesRunStarts,
                  equivalenceClassesMapRunStarts);
            visit(ContainerTag::EquivalenceClassesBlobStarts,
                  equivalenceClassesMapBlobStarts);
            visit(ContainerTag::EquivalenceClassesBlobPool,
                  equivalenceClassesMapBlobPool);
            // The overall HashMemory (D-147): enumerate
            // it at its reserved 100-tag base 51, bridging HashMemory's uint32
            // base+offset tag into a ContainerTag so the deload directory
            // records 51..150 exactly as the former extra-column path did.
            auto visitHashMemory = [&visit](uint32_t t, auto& facet) {
                visit(static_cast<ContainerTag>(t), facet);
            };
            overallHashMemory.visitContainers(kOverallHashMemoryDeloadBase,
                                              visitHashMemory);
            // Batch 5: exprOriginMap (tags 451..454) — after the HashMemory band
            // so the enumeration stays ascending.
            visit(ContainerTag::ExprOriginKeys, exprOriginMapKeys);
            visit(ContainerTag::ExprOriginRunStarts, exprOriginMapRunStarts);
            visit(ContainerTag::ExprOriginBlobStarts, exprOriginMapBlobStarts);
            visit(ContainerTag::ExprOriginBlobPool, exprOriginMapBlobPool);
            // Internal-mail channels (tags 455..464 / 505..514) — after the
            // exprOrigin band so the enumeration stays ascending. Spliced via
            // ColdMail::visitContainers(base), the HashMemory-at-a-base pattern.
            sameInternalMail.visitContainers(kSameInternalMailDeloadBase,
                                             visitHashMemory);
            nextInternalMail.visitContainers(kNextInternalMailDeloadBase,
                                             visitHashMemory);
            // Changed-classes delta (tags 655..657) — dischargeable.
            changedClassesThisStep.visitContainers(kChangedClassesDeloadBase,
                                                   visitHashMemory);
            // EqClassNameCaches memo (tags 705..709) — survives discharge.
            eqClassNameCaches.visitContainers(kEqClassNameCachesDeloadBase,
                                              visitHashMemory);
            // Outgoing routing mail (tags 755..762) — private string table plus
            // statements and origins, all deloaded as one unit.
            mailOut.visitContainers(kMailOutDeloadBase, visitHashMemory);
            // Sequenced or-disintegration pending queue (tags 805..810) —
            // dischargeable.
            visit(ContainerTag::OrPendingBranchesKeys, orPendingBranchesKeys);
            visit(ContainerTag::OrPendingBranchesRunStarts,
                  orPendingBranchesRunStarts);
            visit(ContainerTag::OrPendingBranchesValues,
                  orPendingBranchesValues);
            visit(ContainerTag::OrPendingLevelsKeys, orPendingLevelsKeys);
            visit(ContainerTag::OrPendingLevelsRunStarts,
                  orPendingLevelsRunStarts);
            visit(ContainerTag::OrPendingLevelsValues, orPendingLevelsValues);
            visit(ContainerTag::PendingRelayIterKeys, pendingRelayIterKeys);
            visit(ContainerTag::PendingRelayIterValues, pendingRelayIterValues);
            visit(ContainerTag::PendingRelayLevelsKeys, pendingRelayLevelsKeys);
            visit(ContainerTag::PendingRelayLevelsRunStarts,
                  pendingRelayLevelsRunStarts);
            visit(ContainerTag::PendingRelayLevelsValues,
                  pendingRelayLevelsValues);
            visit(ContainerTag::CompactExpansionsKeys, compactExpansionsKeys);
            visit(ContainerTag::CompactExpansionsRunStarts, compactExpansionsRunStarts);
            visit(ContainerTag::CompactExpansionsBlobStarts, compactExpansionsBlobStarts);
            visit(ContainerTag::CompactExpansionsBlobPool, compactExpansionsBlobPool);
            visit(ContainerTag::ExpansionCarrierCountKeys, expansionCarrierCountKeys);
            visit(ContainerTag::ExpansionCarrierCountValues, expansionCarrierCountValues);
            visit(ContainerTag::UsedAsPremiseCorePairs, usedAsPremiseCorePairsKeys);
            visit(ContainerTag::AppliedPremiseCorePairs, appliedPremiseCorePairsKeys);
            visit(ContainerTag::ClosedOrGoalLevelsKeys, closedOrGoalLevelsKeys);
            visit(ContainerTag::ClosedOrGoalLevelsRunStarts, closedOrGoalLevelsRunStarts);
            visit(ContainerTag::ClosedOrGoalLevelsValues, closedOrGoalLevelsValues);
            orImplications.visitContainers(
                static_cast<uint32_t>(ContainerTag::OrImplicationsBase),
                [&](uint32_t tag, const auto& column) {
                    visit(static_cast<ContainerTag>(tag), column);
                });
            visit(ContainerTag::ExistenceReplaysKeys, existenceReplaysKeys);
            visit(ContainerTag::ExistenceReplaysValues, existenceReplaysValues);
            visit(ContainerTag::CanonicalEquivalenceClassesKeys, canonicalEquivalenceClassesKeys);
            visit(ContainerTag::CanonicalEquivalenceClassesRunStarts, canonicalEquivalenceClassesRunStarts);
            visit(ContainerTag::CanonicalEquivalenceClassesBlobStarts, canonicalEquivalenceClassesBlobStarts);
            visit(ContainerTag::CanonicalEquivalenceClassesBlobPool, canonicalEquivalenceClassesBlobPool);
            visit(ContainerTag::CanonicalMemberRepresentativesKeys, canonicalMemberRepresentativesKeys);
            visit(ContainerTag::CanonicalMemberRepresentativesValues, canonicalMemberRepresentativesValues);
            visit(ContainerTag::CanonicalClassChangesKeys, canonicalClassChangesKeys);
            visit(ContainerTag::CanonicalClassChangesValues, canonicalClassChangesValues);
            unaryComposition.visitContainers(static_cast<uint32_t>(ContainerTag::UnaryCompositionBase),
                [&](uint32_t tag, auto& column) { visit(static_cast<ContainerTag>(tag), column); });

            visit(ContainerTag::OrSupportFactsKeys, orSupportFactsKeys);
            visit(ContainerTag::OrSupportFactsValues, orSupportFactsValues);
            visit(ContainerTag::OrSupportEqualitiesKeys, orSupportEqualitiesKeys);
            visit(ContainerTag::OrSupportEqualitiesRunStarts, orSupportEqualitiesRunStarts);
            visit(ContainerTag::OrSupportEqualitiesValues, orSupportEqualitiesValues);
            unaryComposition.visitGoalContainers(static_cast<uint32_t>(ContainerTag::UnaryCompositionGoalsKeys),
                [&](uint32_t tag, auto& column) { visit(static_cast<ContainerTag>(tag), column); });
            visit(ContainerTag::IntegrationTrialsKeys, integrationTrialsKeys);
            visit(ContainerTag::IntegrationTrialsValues, integrationTrialsValues);
            visit(ContainerTag::IntegrationTrialContentsKeys, integrationTrialContentsKeys);
            visit(ContainerTag::IntegrationTrialContentsValues, integrationTrialContentsValues);
            visit(ContainerTag::InductionEatsKeys, inductionEatsKeys);
            visit(ContainerTag::InductionEatsValues, inductionEatsValues);
            visit(ContainerTag::InductionFirings, inductionFiringsKeys);
            visit(ContainerTag::InductionSettledRoots, inductionSettledRootsKeys);
            visit(ContainerTag::PendingUnconditionalOrdis, pendingUnconditionalOrdisKeys);
            visit(ContainerTag::ForcedOrCohorts, forcedOrCohortsKeys);
            visit(ContainerTag::ContradictionScopesKeys, contradictionScopesKeys);
            visit(ContainerTag::ContradictionScopesValues, contradictionScopesValues);
            visit(ContainerTag::HypothesisOrCohorts, hypothesisOrCohortsKeys);
            visit(ContainerTag::GoalDemandInstalls, goalDemandInstallsKeys);
            visit(ContainerTag::GoalShots, goalShotsKeys);
            visit(ContainerTag::GoalNearMisses, goalNearMissesKeys);
            visit(ContainerTag::CaseGoalIntegrations, caseGoalIntegrationsKeys);
            visit(ContainerTag::LemmaCounterexampleWitnesses, lemmaCounterexampleWitnessesKeys);
            visit(ContainerTag::CatchGateKeysKeys, catchGateKeysKeys);
            visit(ContainerTag::CatchGateKeysRunStarts, catchGateKeysRunStarts);
            visit(ContainerTag::CatchGateKeysValues, catchGateKeysValues);
            visit(ContainerTag::CatchPermissionsKeys, catchPermissionsKeys);
            visit(ContainerTag::CatchPermissionsRunStarts, catchPermissionsRunStarts);
            visit(ContainerTag::CatchPermissionsValues, catchPermissionsValues);
            visit(ContainerTag::HypothesisShots, hypothesisShotsKeys);
            visit(ContainerTag::IntScopesKeys, intScopesKeys);
            visit(ContainerTag::IntScopesValues, intScopesValues);
            visit(ContainerTag::IntScopeGroupsKeys, intScopeGroupsKeys);
            visit(ContainerTag::IntScopeGroupsValues, intScopeGroupsValues);
            visit(ContainerTag::IntScopeFirstFinishKeys, intScopeFirstFinishKeys);
            visit(ContainerTag::IntScopeFirstFinishValues, intScopeFirstFinishValues);
            visit(ContainerTag::SizeMarkers, sizeMarkersKeys);
            visit(ContainerTag::CompoundInternalWitnesses, compoundInternalWitnessesKeys);
            visit(ContainerTag::OneWayWitnesses, oneWayWitnessesKeys);
            visit(ContainerTag::ExperimentOrCohorts, experimentOrCohortsKeys);
            visit(ContainerTag::MarkedPremiseGroups, markedPremiseGroupsKeys);
            visit(ContainerTag::MarkedPremiseGroupsWoken, markedPremiseGroupsWokenKeys);
            visit(ContainerTag::BracketWitnesses, bracketWitnessesKeys);
            visit(ContainerTag::BracketForcedHeads, bracketForcedHeadsKeys);
            visit(ContainerTag::BracketsOpened, bracketsOpenedKeys);
            visit(ContainerTag::NamedValueIds, namedValueIdsKeys);
            visit(ContainerTag::IntegrationRuleGoalsKeys, integrationRuleGoalsKeys);
            visit(ContainerTag::IntegrationRuleGoalsValues, integrationRuleGoalsValues);
            visit(ContainerTag::JoinRules, joinRules.rules);
            visit(ContainerTag::JoinAtoms, joinRules.atoms);
            visit(ContainerTag::JoinRuleData, joinRules.data);
            visit(ContainerTag::JoinOwnerKeys, joinRules.lastOfOwnerKeys);
            visit(ContainerTag::JoinOwnerValues, joinRules.lastOfOwnerValues);
            visit(ContainerTag::SharedIntakeRowKeys, sharedIntakeRowKeys);
            visit(ContainerTag::LocalPremisePatternsLengths, localPremisePatternsLengths);
            visit(ContainerTag::LocalPremisePatternsBytes, localPremisePatternsBytes);
            visit(ContainerTag::LocalPremisePatternsRunStarts, localPremisePatternsRunStarts);
            visit(ContainerTag::LocalPremisePatternsBlobStarts, localPremisePatternsBlobStarts);
            visit(ContainerTag::LocalPremisePatternsBlobPool, localPremisePatternsBlobPool);
            visit(ContainerTag::LocalDeltaPremisePatternsLengths,
                  localDeltaPremisePatternsLengths);
            visit(ContainerTag::LocalDeltaPremisePatternsBytes, localDeltaPremisePatternsBytes);
            visit(ContainerTag::LocalDeltaPremisePatternsRunStarts,
                  localDeltaPremisePatternsRunStarts);
            visit(ContainerTag::LocalDeltaPremisePatternsBlobStarts,
                  localDeltaPremisePatternsBlobStarts);
            visit(ContainerTag::LocalDeltaPremisePatternsBlobPool,
                  localDeltaPremisePatternsBlobPool);
            visit(ContainerTag::GoalBacktrackWantedKeys, goalBacktrackWantedKeys);
            visit(ContainerTag::GoalBacktrackWantedValues, goalBacktrackWantedValues);
            visit(ContainerTag::GoalBacktrackCatchersKeys, goalBacktrackCatchersKeys);
            visit(ContainerTag::GoalBacktrackCatchersValues, goalBacktrackCatchersValues);
            visit(ContainerTag::GoalBacktrackWaitingKeys, goalBacktrackWaitingKeys);
            visit(ContainerTag::GoalBacktrackWaitingValues, goalBacktrackWaitingValues);
        }

        /// @brief Whether a tag's content survives discharge (rides the
        ///        near-empty image instead of being emptied).
        ///
        /// @details
        /// The cold STRING tags and the NameMap validity-metadata tags opt out
        /// of discharging: RAM-side id containers (admission maps, registries,
        /// the packed-key statement maps that key on validity ids) still hold
        /// ids into them, and clearing the backings would leave those ids
        /// dangling against an assert instead of against content — and an
        /// emptied metadata container would read as "unseeded", asserting on a
        /// non-root id. The cost — a discharged LB keeps this content until the
        /// pending drain dumps its image — is bounded by the pool telemetry.
        /// (D-153.)
        ///
        /// @param tag The container tag.
        /// @return `true` for the cold string + validity-node tags (4..18).
        static constexpr bool survivesDischarge(ContainerTag tag) {
            return (tag >= ContainerTag::TemplateStringLengths
                    && tag <= ContainerTag::ValidityNodes)
                || tag == ContainerTag::IntLocalEncodedStatementsSet
                // The overall HashMemory (tags 51..150) survives discharge:
                // a discharged LB stays resident with its hash engine intact so
                // the post-prove chapter export reads its origin history, then the
                // pending drain dumps the full image — matching the pre-fold
                // extra-column behaviour where discharge never emptied HashMemory
                // (D-147).
                || (static_cast<uint32_t>(tag) >= kOverallHashMemoryDeloadBase
                    && static_cast<uint32_t>(tag)
                           <= kOverallHashMemoryDeloadBase + 99u)
                // Batch 5: exprOriginMap (tags 451..454) survives discharge — the
                // post-prove chapter export reads origin history on discharged LBs
                // (matching the pre-statification heap map, never wiped on teardown,
                // I-44 / I-121).
                || (tag >= ContainerTag::ExprOriginKeys
                    && tag <= ContainerTag::ExprOriginBlobPool)
                // Internal-mail channels (tags 455..554) survive discharge: the
                // heap never cleared internal mail at discharge, so the faithful
                // cold mirror keeps them (I-102).
                || (static_cast<uint32_t>(tag) >= kSameInternalMailDeloadBase
                    && static_cast<uint32_t>(tag)
                           <= kNextInternalMailDeloadBase + 49u)
                // eqClassNameCaches (tags 705..754) survives discharge: a
                // persistent derived memo the post-prove readers + cross-grid
                // reuse keep resident.
                || (static_cast<uint32_t>(tag) >= kEqClassNameCachesDeloadBase
                    && static_cast<uint32_t>(tag)
                           <= kEqClassNameCachesDeloadBase + 49u)
                // Pending outgoing mail survives discharge so the final serial
                // commit can reload and publish it.
                || (static_cast<uint32_t>(tag) >= kMailOutDeloadBase
                    && static_cast<uint32_t>(tag)
                           <= kMailOutDeloadBase + 49u)
                // The join rule store survives discharge like the overall hash
                // memory it stands beside.
                || (tag >= ContainerTag::JoinRules
                    && tag <= ContainerTag::JoinOwnerValues)
                // The local and new local premise patterns survive discharge
                // like the overall memory's premise patterns.
                || (tag >= ContainerTag::LocalPremisePatternsLengths
                    && tag <= ContainerTag::LocalDeltaPremisePatternsBlobPool);
        }

        /// @brief Empty every dischargeable container — the first act of the
        ///        discharge protocol.
        ///
        /// @details
        /// Tag semantics: ALL FOUR tier-1 tags (the statement vectors) are
        /// **dischargeable** — their content is dead once the LB leaves the
        /// active set forever (the post-prove readers probe exact RAM-side
        /// records instead, D-157). The cold string
        /// tags survive (`survivesDischarge`) and ride the eventual image.
        /// The emptied storage becomes arena holes the copying compaction
        /// reclaims.
        void clearDischargeableContainers() {
            orImplicationMatches.clear();
            existenceLookups.clear();
            canonicalUses.clear();
            contradictionFacts.clear();
            ownJoinRuleIndex.clear();
            processedOrLookup.clear();
            clearDerivedIntakeAndContraCaches();
            hasRecursionAdmissionStatus = false;
            admissionStatusCheckedEpoch = 0;
            admissionStatusCheckedCount = -1;
            admissionStatusCheckedEntries = -1;
            visitContainers([](ContainerTag tag, auto& container) {
                if (survivesDischarge(tag)) return;
                container.clear();
            });
        }

        /// @brief Visit every term of `liveBytes` with its container name —
        ///        the per-container physical footprint the memory measurement
        ///        reports.
        ///
        /// @details
        /// The single list of `liveBytes` terms: each call passes the owning
        /// member's name (a string literal) and the bytes that member pins —
        /// its held pages, index pages included, for a paged container, or the
        /// logical estimate `liveBytes` has always used for the few count-based
        /// terms. `liveBytes` sums exactly these calls, so the two can never
        /// drift. Read-only; legal whether or not the arena is resident (every
        /// term reads scalar bookkeeping only).
        ///
        /// @tparam Visitor Callable `(const char* name, int64_t bytes)`.
        /// @param visit The visitor, called once per term in a fixed order.
        template <typename Visitor>
        void visitLiveBytes(Visitor&& visit) const {
            visit("sharedExpressions", peak_snapshot::measure("sharedExpressions", sharedExpressions, [&] { return sharedExpressions.liveBytes(); }));
            visit("intEncodedStatements", static_cast<int64_t>(peak_snapshot::measure("intEncodedStatements", intEncodedStatements, [&] { return intEncodedStatements.liveBytes(); })));
            visit("intLocalEncodedStatements", static_cast<int64_t>(peak_snapshot::measure("intLocalEncodedStatements", intLocalEncodedStatements, [&] { return intLocalEncodedStatements.liveBytes(); })));
            visit("intLocalEncodedStatementsDelta", static_cast<int64_t>(peak_snapshot::measure("intLocalEncodedStatementsDelta", intLocalEncodedStatementsDelta, [&] { return intLocalEncodedStatementsDelta.liveBytes(); })));
            visit("intExternalStatements", static_cast<int64_t>(peak_snapshot::measure("intExternalStatements", intExternalStatements, [&] { return intExternalStatements.liveBytes(); })));
            visit("templateStrings", static_cast<int64_t>(peak_snapshot::measure("templateStrings", templateStrings, [&] { return templateStrings.liveBytes(); })));
            visit("valueStrings", static_cast<int64_t>(peak_snapshot::measure("valueStrings", valueStrings, [&] { return valueStrings.liveBytes(); })));
            visit("originStrings", static_cast<int64_t>(peak_snapshot::measure("originStrings", originStrings, [&] { return originStrings.liveBytes(); })));
            visit("ruleStrings", static_cast<int64_t>(peak_snapshot::measure("ruleStrings", ruleStrings, [&] { return ruleStrings.liveBytes(); })));
            visit("lbStateStrings", static_cast<int64_t>(peak_snapshot::measure("lbStateStrings", lbStateStrings, [&] { return lbStateStrings.liveBytes(); })));
            visit("nameStrings", static_cast<int64_t>(peak_snapshot::measure("nameStrings", nameStrings, [&] { return nameStrings.liveBytes(); })));
            visit("subStrings", static_cast<int64_t>(peak_snapshot::measure("subStrings", subStrings, [&] { return subStrings.liveBytes(); })));
            visit("validityNodes", static_cast<int64_t>(peak_snapshot::measure("validityNodes", validityNodes, [&] { return validityNodes.liveBytes(); })));
            visit("intValidityNamesToFilter", static_cast<int64_t>(peak_snapshot::measure("intValidityNamesToFilter", intValidityNamesToFilter, [&] { return intValidityNamesToFilter.liveBytes(); })));
            visit("intAxedVariables", static_cast<int64_t>(peak_snapshot::measure("intAxedVariables", intAxedVariables, [&] { return intAxedVariables.liveBytes(); })));
            visit("pendingWipeScopes", static_cast<int64_t>(peak_snapshot::measure("pendingWipeScopes", pendingWipeScopes, [&] { return pendingWipeScopes.liveBytes(); })));
            visit("orDisjunctCount", static_cast<int64_t>(peak_snapshot::measure("orDisjunctCount", orDisjunctCount, [&] { return orDisjunctCount.liveBytes(); })));
            visit("intLocalEncodedStatementsSet", static_cast<int64_t>(peak_snapshot::measure("intLocalEncodedStatementsSet", intLocalEncodedStatementsSet, [&] { return intLocalEncodedStatementsSet.liveBytes(); })));
            visit("usedAsPremiseCorePairs", static_cast<int64_t>(peak_snapshot::measure("usedAsPremiseCorePairs", usedAsPremiseCorePairs, [&] { return usedAsPremiseCorePairs.liveBytes(); })));
            visit("appliedPremiseCorePairs", static_cast<int64_t>(peak_snapshot::measure("appliedPremiseCorePairs", appliedPremiseCorePairs, [&] { return appliedPremiseCorePairs.liveBytes(); })));
            visit("intWeakVariables", static_cast<int64_t>(peak_snapshot::measure("intWeakVariables", intWeakVariables, [&] { return intWeakVariables.liveBytes(); })));
            visit("integrationPrepared", static_cast<int64_t>(peak_snapshot::measure("integrationPrepared", integrationPrepared, [&] { return integrationPrepared.liveBytes(); })));
            visit("integrationPreparedMarker", static_cast<int64_t>(peak_snapshot::measure("integrationPreparedMarker", integrationPreparedMarker, [&] { return integrationPreparedMarker.liveBytes(); })));
            visit("expandedImplications", static_cast<int64_t>(peak_snapshot::measure("expandedImplications", expandedImplications, [&] { return expandedImplications.liveBytes(); })));
            visit("compactExpansions", static_cast<int64_t>(peak_snapshot::measure("compactExpansions", compactExpansions, [&] { return compactExpansions.liveBytes(); })));
            visit("expansionCarrierCount", static_cast<int64_t>(peak_snapshot::measure("expansionCarrierCount", expansionCarrierCount, [&] { return expansionCarrierCount.liveBytes(); })));
            visit("intKnownStatements", static_cast<int64_t>(peak_snapshot::measure("intKnownStatements", intKnownStatements, [&] { return intKnownStatements.liveBytes(); })));
            visit("equivalenceClassesMap", static_cast<int64_t>(peak_snapshot::measure("equivalenceClassesMap", equivalenceClassesMap, [&] { return equivalenceClassesMap.liveBytes(); })));
            visit("canonicalEquivalenceClassesMap", static_cast<int64_t>(peak_snapshot::measure("canonicalEquivalenceClassesMap", canonicalEquivalenceClassesMap, [&] { return canonicalEquivalenceClassesMap.liveBytes(); })));
            visit("canonicalMemberRepresentatives", static_cast<int64_t>(peak_snapshot::measure("canonicalMemberRepresentatives", canonicalMemberRepresentatives, [&] { if (peak_snapshot::active()) canonicalMemberRepresentatives.liveBytes(); return canonicalMemberRepresentatives.count(); }) * (sizeof(int64_t) + sizeof(int64_t))));
            visit("canonicalClassChanges", static_cast<int64_t>(peak_snapshot::measure("canonicalClassChanges", canonicalClassChanges, [&] { if (peak_snapshot::active()) canonicalClassChanges.liveBytes(); return canonicalClassChanges.count(); }) * (sizeof(int64_t) + sizeof(int32_t))));
            visit("exprOriginMap", static_cast<int64_t>(peak_snapshot::measure("exprOriginMap", exprOriginMap, [&] { return exprOriginMap.liveBytes(); })));
            visit("sharedNativeKeys", peak_snapshot::measure("sharedNativeKeys", sharedNativeKeys, [&] { return sharedNativeKeys.liveBytes(); }));
            visit("overallHashMemory", static_cast<int64_t>(peak_snapshot::measure("overallHashMemory", overallHashMemory, [&] { return overallHashMemory.liveBytes(); })));
            visit("localPremisePatterns", static_cast<int64_t>(peak_snapshot::measure("localPremisePatterns", localPremisePatterns, [&] { return localPremisePatterns.liveBytes(); })));
            visit("localDeltaPremisePatterns", static_cast<int64_t>(peak_snapshot::measure("localDeltaPremisePatterns", localDeltaPremisePatterns, [&] { return localDeltaPremisePatterns.liveBytes(); })));
            visit("joinRules", static_cast<int64_t>(peak_snapshot::measure("joinRules", joinRules, [&] { return joinRules.liveBytes(); })));
            visit("sharedIntakeRowKeys", static_cast<int64_t>(peak_snapshot::measure("sharedIntakeRowKeys", sharedIntakeRowKeys, [&] { return sharedIntakeRowKeys.liveBytes(); })));
            visit("sameInternalMail", static_cast<int64_t>(peak_snapshot::measure("sameInternalMail", sameInternalMail, [&] { return sameInternalMail.liveBytes(); })));
            visit("nextInternalMail", static_cast<int64_t>(peak_snapshot::measure("nextInternalMail", nextInternalMail, [&] { return nextInternalMail.liveBytes(); })));
            visit("changedClassesThisStep", static_cast<int64_t>(peak_snapshot::measure("changedClassesThisStep", changedClassesThisStep, [&] { return changedClassesThisStep.liveBytes(); })));
            visit("eqClassNameCaches", static_cast<int64_t>(peak_snapshot::measure("eqClassNameCaches", eqClassNameCaches, [&] { return eqClassNameCaches.liveBytes(); })));
            visit("mailOut", static_cast<int64_t>(peak_snapshot::measure("mailOut", mailOut, [&] { return mailOut.liveBytes(); })));
            visit("orPendingBranches", static_cast<int64_t>(peak_snapshot::measure("orPendingBranches", orPendingBranches, [&] { return orPendingBranches.liveBytes(); })));
            visit("orPendingLevels", static_cast<int64_t>(peak_snapshot::measure("orPendingLevels", orPendingLevels, [&] { return orPendingLevels.liveBytes(); })));
            visit("pendingRelayIter", static_cast<int64_t>(peak_snapshot::measure("pendingRelayIter", pendingRelayIter, [&] { return pendingRelayIter.liveBytes(); })));
            visit("pendingRelayLevels", static_cast<int64_t>(peak_snapshot::measure("pendingRelayLevels", pendingRelayLevels, [&] { return pendingRelayLevels.liveBytes(); })));
            visit("orImplications", static_cast<int64_t>(peak_snapshot::measure("orImplications", orImplications, [&] { return orImplications.liveBytes(); })));
            visit("existenceReplays", static_cast<int64_t>(peak_snapshot::measure("existenceReplays", existenceReplays, [&] { if (peak_snapshot::active()) existenceReplays.liveBytes(); return existenceReplays.count(); }) * (sizeof(int64_t) + sizeof(int32_t))));
            visit("orImplicationMatches", static_cast<int64_t>(peak_snapshot::measure("orImplicationMatches", orImplicationMatches, [&] { return orImplicationMatches.liveBytes(); })));
            visit("existenceLookups", static_cast<int64_t>(peak_snapshot::measure("existenceLookups", existenceLookups, [&] { return existenceLookups.liveBytes(); })));
            visit("canonicalUses", static_cast<int64_t>(peak_snapshot::measure("canonicalUses", canonicalUses, [&] { return canonicalUses.liveBytes(); })));
            visit("unaryComposition", static_cast<int64_t>(peak_snapshot::measure("unaryComposition", unaryComposition, [&] { return unaryComposition.liveBytes(); })));
            visit("orSupportFacts", static_cast<int64_t>(peak_snapshot::measure("orSupportFacts", orSupportFacts, [&] { if (peak_snapshot::active()) orSupportFacts.liveBytes(); return orSupportFacts.count(); }) * (sizeof(int64_t) * 2)));
            visit("orSupportEqualities", static_cast<int64_t>(peak_snapshot::measure("orSupportEqualities", orSupportEqualities, [&] { return orSupportEqualities.liveBytes(); })));
            visit("integrationTrials", static_cast<int64_t>(peak_snapshot::measure("integrationTrials", integrationTrials, [&] { return integrationTrials.liveBytes(); })
                + peak_snapshot::measure("integrationTrialContents", integrationTrialContents, [&] { return integrationTrialContents.liveBytes(); })));
            visit("inductionEats", static_cast<int64_t>(peak_snapshot::measure("inductionEats", inductionEats, [&] { return inductionEats.liveBytes(); })));
            visit("inductionFirings", static_cast<int64_t>(peak_snapshot::measure("inductionFirings", inductionFirings, [&] { return inductionFirings.liveBytes(); })));
            visit("inductionSettledRoots", static_cast<int64_t>(peak_snapshot::measure("inductionSettledRoots", inductionSettledRoots, [&] { return inductionSettledRoots.liveBytes(); })));
            visit("pendingUnconditionalOrdis", static_cast<int64_t>(peak_snapshot::measure("pendingUnconditionalOrdis", pendingUnconditionalOrdis, [&] { return pendingUnconditionalOrdis.liveBytes(); })));
            visit("forcedOrCohorts", static_cast<int64_t>(peak_snapshot::measure("forcedOrCohorts", forcedOrCohorts, [&] { return forcedOrCohorts.liveBytes(); })));
            visit("hypothesisOrCohorts", static_cast<int64_t>(peak_snapshot::measure("hypothesisOrCohorts", hypothesisOrCohorts, [&] { return hypothesisOrCohorts.liveBytes(); })));
            visit("goalDemandInstalls", static_cast<int64_t>(peak_snapshot::measure("goalDemandInstalls", goalDemandInstalls, [&] { return goalDemandInstalls.liveBytes(); })));
            visit("goalShots", static_cast<int64_t>(peak_snapshot::measure("goalShots", goalShots, [&] { return goalShots.liveBytes(); })));
            visit("goalNearMisses", static_cast<int64_t>(peak_snapshot::measure("goalNearMisses", goalNearMisses, [&] { return goalNearMisses.liveBytes(); })));
            visit("goalBacktrackWanted", static_cast<int64_t>(peak_snapshot::measure("goalBacktrackWanted", goalBacktrackWanted, [&] { return goalBacktrackWanted.liveBytes(); })));
            visit("goalBacktrackCatchers", static_cast<int64_t>(peak_snapshot::measure("goalBacktrackCatchers", goalBacktrackCatchers, [&] { return goalBacktrackCatchers.liveBytes(); })));
            visit("goalBacktrackWaiting", static_cast<int64_t>(peak_snapshot::measure("goalBacktrackWaiting", goalBacktrackWaiting, [&] { return goalBacktrackWaiting.liveBytes(); })));
            visit("caseGoalIntegrations", static_cast<int64_t>(peak_snapshot::measure("caseGoalIntegrations", caseGoalIntegrations, [&] { return caseGoalIntegrations.liveBytes(); })));
            visit("lemmaCounterexampleWitnesses", static_cast<int64_t>(peak_snapshot::measure("lemmaCounterexampleWitnesses", lemmaCounterexampleWitnesses, [&] { return lemmaCounterexampleWitnesses.liveBytes(); })));
            visit("catchGateKeys", static_cast<int64_t>(peak_snapshot::measure("catchGateKeys", catchGateKeys, [&] { return catchGateKeys.liveBytes(); })));
            visit("catchPermissions", static_cast<int64_t>(peak_snapshot::measure("catchPermissions", catchPermissions, [&] { return catchPermissions.liveBytes(); })));
            visit("hypothesisShots", static_cast<int64_t>(peak_snapshot::measure("hypothesisShots", hypothesisShots, [&] { return hypothesisShots.liveBytes(); })));
            visit("intScopes", static_cast<int64_t>(peak_snapshot::measure("intScopes", intScopes, [&] { return intScopes.liveBytes(); })
                + peak_snapshot::measure("intScopeGroups", intScopeGroups, [&] { return intScopeGroups.liveBytes(); })
                + peak_snapshot::measure("intScopeFirstFinish", intScopeFirstFinish, [&] { return intScopeFirstFinish.liveBytes(); })));
            visit("sizeMarkers", static_cast<int64_t>(peak_snapshot::measure("sizeMarkers", sizeMarkers, [&] { return sizeMarkers.liveBytes(); })));
            visit("compoundInternalWitnesses", static_cast<int64_t>(peak_snapshot::measure("compoundInternalWitnesses", compoundInternalWitnesses, [&] { return compoundInternalWitnesses.liveBytes(); })));
            visit("oneWayWitnesses", static_cast<int64_t>(peak_snapshot::measure("oneWayWitnesses", oneWayWitnesses, [&] { return oneWayWitnesses.liveBytes(); })));
            visit("experimentOrCohorts", static_cast<int64_t>(peak_snapshot::measure("experimentOrCohorts", experimentOrCohorts, [&] { return experimentOrCohorts.liveBytes(); })));
            visit("markedPremiseGroups", static_cast<int64_t>(peak_snapshot::measure("markedPremiseGroups", markedPremiseGroups, [&] { return markedPremiseGroups.liveBytes(); })));
            visit("markedPremiseGroupsWoken", static_cast<int64_t>(peak_snapshot::measure("markedPremiseGroupsWoken", markedPremiseGroupsWoken, [&] { return markedPremiseGroupsWoken.liveBytes(); })));
            visit("bracketWitnesses", static_cast<int64_t>(peak_snapshot::measure("bracketWitnesses", bracketWitnesses, [&] { return bracketWitnesses.liveBytes(); })));
            visit("bracketForcedHeads", static_cast<int64_t>(peak_snapshot::measure("bracketForcedHeads", bracketForcedHeads, [&] { return bracketForcedHeads.liveBytes(); })));
            visit("bracketsOpened", static_cast<int64_t>(peak_snapshot::measure("bracketsOpened", bracketsOpened, [&] { return bracketsOpened.liveBytes(); })));
            visit("namedValueIds", static_cast<int64_t>(peak_snapshot::measure("namedValueIds", namedValueIds, [&] { return namedValueIds.liveBytes(); })));
            visit("integrationRuleGoals", static_cast<int64_t>(peak_snapshot::measure("integrationRuleGoals", integrationRuleGoals, [&] { return integrationRuleGoals.liveBytes(); })));
            visit("contradictionScopes", static_cast<int64_t>(peak_snapshot::measure("contradictionScopes", contradictionScopes, [&] { return contradictionScopes.liveBytes(); })));
            visit("contradictionFacts", static_cast<int64_t>(peak_snapshot::measure("contradictionFacts", contradictionFacts, [&] { return contradictionFacts.liveBytes(); })));
            visit("ownJoinRuleIndex", static_cast<int64_t>(peak_snapshot::measure("ownJoinRuleIndex", ownJoinRuleIndex, [&] { return ownJoinRuleIndex.liveBytes(); })));
            visit("processedOrLookup", static_cast<int64_t>(peak_snapshot::measure("processedOrLookup", processedOrLookup, [&] { return processedOrLookup.liveBytes(); })));
            visit("sharedIntakeRewrites", static_cast<int64_t>(peak_snapshot::measure("sharedIntakeRewrites", sharedIntakeRewrites, [&] { return sharedIntakeRewrites.liveBytes(); })));
            visit("sharedNameCache", static_cast<int64_t>(peak_snapshot::measure("sharedNameCache", sharedNameCache, [&] { return sharedNameCache.liveBytes(); })));
            visit("unaryContraRules", static_cast<int64_t>(peak_snapshot::measure("unaryContraRules", unaryContraRules, [&] { return unaryContraRules.liveBytes(); })));
            visit("unaryContraKnownHeads", static_cast<int64_t>(
                peak_snapshot::measure("unaryContraKnownHeads", unaryContraKnownHeads, [&] { return unaryContraKnownHeads.liveBytes(); })
                + peak_snapshot::measure("unaryContraKnownHeadOrigs", unaryContraKnownHeadOrigs, [&] { return unaryContraKnownHeadOrigs.liveBytes(); })
                + peak_snapshot::measure("unaryContraIndexedHeadKeys", unaryContraIndexedHeadKeys, [&] { return unaryContraIndexedHeadKeys.liveBytes(); })));
            visit("overallPatternStampCache", static_cast<int64_t>(peak_snapshot::measure("overallPatternStampCache", overallPatternStampCache.entries, [&] { return overallPatternStampCache.liveBytes(); })));
            visit("localPatternStampCache", static_cast<int64_t>(peak_snapshot::measure("localPatternStampCache", localPatternStampCache.entries, [&] { return localPatternStampCache.liveBytes(); })));
            visit("localDeltaPatternStampCache", static_cast<int64_t>(peak_snapshot::measure("localDeltaPatternStampCache", localDeltaPatternStampCache.entries, [&] { return localDeltaPatternStampCache.liveBytes(); })));
        }

        /// @brief Total live byte footprint across the named container census.
        ///
        /// @details
        /// Sums every term `visitLiveBytes` reports: elements, strings, their
        /// index structures and shared native-key storage counted once.
        /// The total includes reusable record slots and derived indexes; the steward's
        /// separate compaction gate reads page-tier fragmentation.
        ///
        /// @return Live bytes summed over all statified containers.
        int64_t liveBytes() const {
            int64_t total = 0;
            visitLiveBytes([&total](const char*, int64_t bytes) { total += bytes; });
            return total;
        }

        /// @brief Compaction: pack the LB's live pages onto the contiguous
        ///        prefix of its blocks and return the emptied blocks to the
        ///        pool — the steward's background reclaim.
        ///
        /// @details
        /// Every cold container is paged, so reclamation is the arena's in-place
        /// page pack (`LbArena::compactPages`): live pages move onto the block
        /// prefix in vid order (one `memcpy` per page, cycle-following with a
        /// single scratch page) and the emptied blocks return to the pool — no
        /// heap round trip.
        ///
        /// CONTENT-INVISIBLE: a container addresses its pages by stable virtual
        /// id and resolves through `pageAt` on every access, so only the
        /// vid→physical bindings move — no container is touched, no element
        /// reference is rebuilt, and the `dirty` state is left alone (a
        /// compaction must never force a deload rewrite). MUST run under
        /// exclusive LB access (steward claim or single-threaded barrier),
        /// never during a burst when phase-2 holds resolved element pointers
        /// (I-107).
        ///
        /// @param scr A scratch arena bound to a never-deloaded pool, exclusive
        ///            to the calling thread (forwarded to `LbArena::compactPages`
        ///            — the reclaim's scratch must not draw from the deloadable
        ///            pool it frees).
        /// @return Number of blocks returned to the global pool.
        int64_t reshuffle(LbArena& scr) {
            return manager.compactPages(scr);
        }

        /// @brief Report the live byte footprint of rebuildable derived caches
        ///        eligible for memory-pressure trimming without SSD I/O.
        ///
        /// @details Sums only derived caches that are currently safe to drop
        /// from this block alone: `canonicalUses` (only when `canClear()`),
        /// `orImplicationMatches` (only when `conjunctionEvaluations` is empty),
        /// `contradictionFacts`, `existenceLookups`, `processedOrLookup`, and
        /// the derived intake/contraposition vectors (`sharedIntakeRewrites`,
        /// `sharedNameCache`, `unaryContraRules`). Excludes
        /// `sharedNativeKeys`, `originalsHeadIndex`, and `ownJoinRuleIndex`.
        /// @return Live bytes across the eligible derived caches.
        /// @invariant Read-only; call only while the arena is resident.
        /// @see trimDerivedCaches.
        int64_t derivedCacheBytes() const {
            int64_t total = 0;
            if (canonicalUses.canClear()) total += canonicalUses.liveBytes();
            if (orImplicationMatches.conjunctionEvaluations.empty())
                total += orImplicationMatches.liveBytes();
            total += contradictionFacts.liveBytes();
            total += existenceLookups.liveBytes();
            total += processedOrLookup.liveBytes();
            total += sharedIntakeRewrites.liveBytes();
            total += sharedNameCache.liveBytes();
            total += unaryContraRules.liveBytes();
            total += unaryContraKnownHeads.liveBytes();
            total += unaryContraKnownHeadOrigs.liveBytes();
            total += unaryContraIndexedHeadKeys.liveBytes();
            return total;
        }

        /// @brief Release rebuildable derived caches and compact emptied arena
        ///        pages back to the pool without touching SSD storage.
        ///
        /// @details Drops the same eligible caches measured by
        /// `derivedCacheBytes()`, advancing `canonicalUses.version`
        /// monotonically when `canonicalUses` is cleared so external caches
        /// keyed on version equality invalidate cleanly. Leaves `dirty`
        /// untouched (logical proof state is unchanged) while forcing
        /// `canonicalUses.dirty = DirtyState::Restructured` if any cache was
        /// cleared so a subsequent raw dump never skips writing over an older,
        /// larger on-disk image. Then calls `reshuffle(scr)` to return emptied
        /// blocks straight to the pool.
        /// @param scr Scratch arena bound to a never-deloaded pool, exclusive
        ///            to the calling thread.
        /// @return Number of physical blocks returned to the global pool.
        /// @invariant Caller holds exclusive access to this block and the arena
        ///            is resident (asserted).
        /// @see derivedCacheBytes, reshuffle.
        int64_t trimDerivedCaches(LbArena& scr) {
            assert(manager.resident()
                && "LbMemory::trimDerivedCaches: arena must be resident");
            bool clearedAny = false;
            if (canonicalUses.canClear() && canonicalUses.liveBytes() > 0) {
                canonicalUses.clearPreservingVersion();
                clearedAny = true;
            }
            if (orImplicationMatches.conjunctionEvaluations.empty()
                && orImplicationMatches.liveBytes() > 0) {
                orImplicationMatches.clear();
                clearedAny = true;
            }
            if (contradictionFacts.liveBytes() > 0) {
                contradictionFacts.clear();
                clearedAny = true;
            }
            if (existenceLookups.liveBytes() > 0) {
                existenceLookups.clear();
                clearedAny = true;
            }
            if (processedOrLookup.liveBytes() > 0) {
                processedOrLookup.clear();
                clearedAny = true;
            }
            if (sharedIntakeRewrites.liveBytes() > 0
                || sharedNameCache.liveBytes() > 0
                || unaryContraRules.liveBytes() > 0
                || unaryContraKnownHeads.liveBytes() > 0
                || unaryContraKnownHeadOrigs.liveBytes() > 0
                || unaryContraIndexedHeadKeys.liveBytes() > 0) {
                clearDerivedIntakeAndContraCaches();
                clearedAny = true;
            }
            if (!clearedAny) return 0;
            // Ensure a later raw dump cannot skip-clean and reload an older,
            // untrimmed on-disk image after non-tracked derived caches cleared.
            canonicalUses.dirty = DirtyState::Restructured;
            return reshuffle(scr);
        }
    };

}
