/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "typed_cold_map.hpp"

namespace gl {
    /// @brief Stable references for an ordered implication chain and its proof.
    /// @details Scope uses NameMap; the other columns use ruleInterner. Levels
    /// are stored in the matching key blob, so every support variant is distinct.
    /// Premise stores the newline-separated ordered atoms; premiseCount is exact.
    struct UnaryRuleInfo {
        static constexpr uint32_t kLocal = 1u;
        static constexpr uint32_t kSharedOnly = 2u;
        static constexpr uint32_t kHasPositiveEqPremise = 4u;
        int32_t premise, head, proof, scope;
        // Storage flags: local routing, support supplied only by a shared
        // source, and presence of a positive equality premise. An independent
        // install clears the shared-only bit without clearing kHasPositiveEqPremise.
        uint32_t local;
        int32_t premiseCount = 1;
    };

    /// @brief Per-block producer-chain roots, unary-consumer joins and pending work.
    /// @details All logical state is pool-backed and canonically deloaded.
    /// Source keys contain parent owner, copy owner, scope and levels. Closure
    /// keys contain canonical endpoints, scope and levels. Separate root activity
    /// prevents a derived cycle from surviving removal of its last source.
    struct UnaryCompositionStore {
        ColdHashSet<BytesKeyStore> sources;
        ColdHashSet<BytesKeyStore>::LengthsView sourceLengths{&sources};
        ColdHashSet<BytesKeyStore>::BytesView sourceBytes{&sources};
        PagedVector<UnaryRuleInfo> sourceInfo;
        PagedVector<uint8_t> sourceActive;
        ColdHashSet<BytesKeyStore> rules;
        ColdHashSet<BytesKeyStore>::LengthsView ruleLengths{&rules};
        ColdHashSet<BytesKeyStore>::BytesView ruleBytes{&rules};
        PagedVector<UnaryRuleInfo> ruleInfo;
        PagedVector<int32_t> pending;
        ColdHashSet<PodKeyStore<int64_t>> generated;
        ColdHashSet<PodKeyStore<int64_t>>::KeysView generatedKeys{&generated};
        TypedColdSetMap<int64_t, int32_t> heads, premises;
        TypedColdSetMap<int64_t, int32_t>::KeysView headKeys{&heads.inner()}, premiseKeys{&premises.inner()};
        TypedColdSetMap<int64_t, int32_t>::RunStartsView headStarts{&heads.inner()}, premiseStarts{&premises.inner()};
        TypedColdSetMap<int64_t, int32_t>::RunValuesView headValues{&heads.inner()}, premiseValues{&premises.inner()};
        PagedVector<uint8_t> rebuild;
        ColdHashSet<BytesKeyStore> admissionTransfers;
        ColdHashSet<BytesKeyStore>::LengthsView transferLengths{&admissionTransfers};
        ColdHashSet<BytesKeyStore>::BytesView transferBytes{&admissionTransfers};
        TypedColdSetMap<int32_t, int64_t> consumerDemands;
        TypedColdSetMap<int32_t, int64_t>::KeysView consumerDemandKeys{&consumerDemands.inner()};
        TypedColdSetMap<int32_t, int64_t>::RunStartsView consumerDemandStarts{&consumerDemands.inner()};
        TypedColdSetMap<int32_t, int64_t>::RunValuesView consumerDemandValues{&consumerDemands.inner()};
        ColdHashSet<PodKeyStore<int64_t>> observedDemands;
        ColdHashSet<PodKeyStore<int64_t>>::KeysView observedDemandKeys{&observedDemands};
        // Goal enrollment (D-469): consumers whose head
        // can establish an open goal up to its one `(1)` constant, keyed by
        // rule id with the goal keys; observed goals wake older consumers.
        TypedColdSetMap<int32_t, int64_t> consumerGoals;
        TypedColdSetMap<int32_t, int64_t>::KeysView consumerGoalKeys{&consumerGoals.inner()};
        TypedColdSetMap<int32_t, int64_t>::RunStartsView consumerGoalStarts{&consumerGoals.inner()};
        TypedColdSetMap<int32_t, int64_t>::RunValuesView consumerGoalValues{&consumerGoals.inner()};
        ColdHashSet<PodKeyStore<int64_t>> observedGoals;
        ColdHashSet<PodKeyStore<int64_t>>::KeysView observedGoalKeys{&observedGoals};
        // These guards are call-local: a claimed block cannot deload mid-drain.
        bool publishing = false;
        int64_t publishingOwner = 0;
        bool rebuilding = false;
        // Key-set epochs of the integration demands and of `rules` read at the
        // start of the last admission-transfer walk. That walk minted a receipt
        // for every demand/rule pair it could match, so while both epochs stand
        // a repeated walk finds only receipted pairs and is skipped. Derived,
        // never deloaded; a reload bumps both epochs and forces a walk.
        bool transferWalked = false;
        uint32_t transferDemandEpoch = 0;
        uint32_t transferRuleEpoch = 0;
        /// @brief Latest theorem-store segment whose shared multi-premise producers have been
        ///        joined against existing unary consumers, the highest local `ruleInfo`
        ///        ordinal inspected by `transferUnaryIntegrationDemands`, and the latest
        ///        theorem-store segment inspected for shared multi-premise positive-equality
        ///        transfer rules under Hash mode. Derived, never deloaded.
        int32_t walkedStoreSegment = 0;
        int32_t transferRuleCount = 0;
        int32_t transferStoreSegment = 0;
        // Derived epoch stamps avoiding repeated observedDemands/observedGoals
        // walks when neither map changed since the previous wake pass.
        bool demandsWoken = false;
        int32_t wakeDemandCount = -1;
        uint32_t wakeDemandEpoch = 0;
        bool goalsWoken = false;
        int32_t wakeGoalCount = -1;
        uint32_t wakeGoalEpoch = 0;

        /// @brief Bind every column to the same owning arena and dirty state.
        /// @details Construction is lazy and allocates no blocks.
        /// @param arena Owning block arena.
        /// @param dirty Owning aggregate dirty state.
        /// @return An empty composition store.
        UnaryCompositionStore(LbArena* arena, DirtyState* dirty)
            : sources(arena, dirty), sourceInfo(arena, dirty), sourceActive(arena, dirty),
              rules(arena, dirty), ruleInfo(arena, dirty), pending(arena, dirty),
              generated(arena, dirty), heads(arena, dirty), premises(arena, dirty), rebuild(arena, dirty),
              admissionTransfers(arena, dirty), consumerDemands(arena, dirty), observedDemands(arena, dirty),
              consumerGoals(arena, dirty), observedGoals(arena, dirty) {}

        /// @brief Reset all derived composition tables, join indexes, and wake stamps while preserving source roots.
        /// @details Clears derived rules, closure indexes, demand/goal receipts, and derived progress flags; keeps `sources`, `sourceInfo`, and `sourceActive` intact for rebuilds.
        /// @return Void.
        void resetDerived() {
            rules.resetToFresh(); ruleInfo.clear(); pending.clear();
            heads.resetToFresh(); premises.resetToFresh(); generated.resetToFresh();
            admissionTransfers.resetToFresh();
            consumerDemands.resetToFresh(); observedDemands.resetToFresh();
            consumerGoals.resetToFresh(); observedGoals.resetToFresh();
            rebuild.clear();
            rebuilding = transferWalked = demandsWoken = goalsWoken = false;
            walkedStoreSegment = transferRuleCount = transferStoreSegment = 0;
            transferDemandEpoch = transferRuleEpoch = wakeDemandEpoch = wakeGoalEpoch = 0;
            wakeDemandCount = wakeGoalCount = -1;
        }

        /// @brief Enumerate mutable canonical facets in fixed tag order (`base..base+21`).
        /// @details Every pending event and root-support bit survives deload.
        /// @param base First of twenty-two reserved tags.
        /// @param visit Synchronous container visitor.
        /// @return Void.
        template<class Visitor> void visitContainers(uint32_t base, Visitor&& visit) { visitContainersImpl(*this, base, static_cast<Visitor&&>(visit)); }

        /// @brief Enumerate read-only canonical facets in fixed tag order (`base..base+21`).
        /// @details Tags match the mutable visitor exactly.
        /// @param base First of twenty-two reserved tags.
        /// @param visit Synchronous read-only container visitor.
        /// @return Void.
        template<class Visitor> void visitContainers(uint32_t base, Visitor&& visit) const { visitContainersImpl(*this, base, static_cast<Visitor&&>(visit)); }

        /// @brief Enumerate mutable goal-enrollment facets in fixed tag order (`base..base+3`).
        /// @details Every enrollment and wake receipt survives deload.
        /// @param base First of four reserved tags.
        /// @param visit Synchronous container visitor.
        /// @return Void.
        template<class Visitor> void visitGoalContainers(uint32_t base, Visitor&& visit) { visitGoalContainersImpl(*this, base, static_cast<Visitor&&>(visit)); }

        /// @brief Enumerate read-only goal-enrollment facets in fixed tag order (`base..base+3`).
        /// @details Tags match the mutable goal visitor exactly.
        /// @param base First of four reserved tags.
        /// @param visit Synchronous read-only container visitor.
        /// @return Void.
        template<class Visitor> void visitGoalContainers(uint32_t base, Visitor&& visit) const { visitGoalContainersImpl(*this, base, static_cast<Visitor&&>(visit)); }

    private:
        /// @brief Dispatch canonical container facets (`base..base+21`) to @p visit.
        /// @details Shared implementation behind the mutable and `const` `visitContainers` overloads, preserving exact append-only tag ordinals and visit order.
        /// @tparam Self    `UnaryCompositionStore` or `const UnaryCompositionStore`.
        /// @tparam Visitor Callable accepting `(uint32_t tag, Container& container)`.
        /// @param self  Target store instance.
        /// @param base  First of twenty-two reserved tags.
        /// @param visit Synchronous container visitor.
        /// @return Nothing.
        template<class Self, class Visitor>
        static void visitContainersImpl(Self& self, uint32_t base, Visitor&& visit) {
            visit(base, self.sourceLengths); visit(base+1, self.sourceBytes); visit(base+2, self.sourceInfo); visit(base+3, self.sourceActive);
            visit(base+4, self.ruleLengths); visit(base+5, self.ruleBytes); visit(base+6, self.ruleInfo); visit(base+7, self.pending);
            visit(base+8, self.generatedKeys); visit(base+9, self.headKeys); visit(base+10, self.headStarts); visit(base+11, self.headValues);
            visit(base+12, self.premiseKeys); visit(base+13, self.premiseStarts); visit(base+14, self.premiseValues); visit(base+15, self.rebuild);
            visit(base+16, self.transferLengths); visit(base+17, self.transferBytes); visit(base+18, self.consumerDemandKeys);
            visit(base+19, self.consumerDemandStarts); visit(base+20, self.consumerDemandValues); visit(base+21, self.observedDemandKeys);
        }

        /// @brief Dispatch goal-enrollment container facets (`base..base+3`) to @p visit.
        /// @details Shared implementation behind the mutable and `const` `visitGoalContainers` overloads, preserving exact append-only tag ordinals and visit order.
        /// @tparam Self    `UnaryCompositionStore` or `const UnaryCompositionStore`.
        /// @tparam Visitor Callable accepting `(uint32_t tag, Container& container)`.
        /// @param self  Target store instance.
        /// @param base  First of four reserved tags.
        /// @param visit Synchronous container visitor.
        /// @return Nothing.
        template<class Self, class Visitor>
        static void visitGoalContainersImpl(Self& self, uint32_t base, Visitor&& visit) {
            visit(base, self.consumerGoalKeys); visit(base+1, self.consumerGoalStarts);
            visit(base+2, self.consumerGoalValues); visit(base+3, self.observedGoalKeys);
        }

    public:

        /// @brief Account for every retained source, rule and index byte.
        /// @details Includes pending events and retired root identities.
        /// @return Total pool-backed live bytes.
        int64_t liveBytes() const {
            return peak_snapshot::measure("sources", sources, [&] { return sources.liveBytes(); })+peak_snapshot::measure("sourceInfo", sourceInfo, [&] { return sourceInfo.liveBytes(); })+peak_snapshot::measure("sourceActive", sourceActive, [&] { return sourceActive.liveBytes(); })
                +peak_snapshot::measure("rules", rules, [&] { return rules.liveBytes(); })+peak_snapshot::measure("ruleInfo", ruleInfo, [&] { return ruleInfo.liveBytes(); })+peak_snapshot::measure("pending", pending, [&] { return pending.liveBytes(); })+peak_snapshot::measure("generated", generated, [&] { return generated.liveBytes(); })
                +peak_snapshot::measure("heads", heads, [&] { return heads.liveBytes(); })+peak_snapshot::measure("premises", premises, [&] { return premises.liveBytes(); })+peak_snapshot::measure("rebuild", rebuild, [&] { return rebuild.liveBytes(); })+peak_snapshot::measure("admissionTransfers", admissionTransfers, [&] { return admissionTransfers.liveBytes(); })
                +peak_snapshot::measure("consumerDemands", consumerDemands, [&] { return consumerDemands.liveBytes(); })+peak_snapshot::measure("observedDemands", observedDemands, [&] { return observedDemands.liveBytes(); })
                +peak_snapshot::measure("consumerGoals", consumerGoals, [&] { return consumerGoals.liveBytes(); })+peak_snapshot::measure("observedGoals", observedGoals, [&] { return observedGoals.liveBytes(); });
        }
    };
}
