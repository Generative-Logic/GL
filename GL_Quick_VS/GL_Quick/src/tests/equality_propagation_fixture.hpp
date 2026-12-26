/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/equality_propagation.hpp"
#include <utility>
namespace gl::tests {
struct EqualityPropagationFixture {
using PreparedSpellingSeed = EqualityPropagation::PreparedSpellingSeed;
using DescendantScopeCandidates = EqualityPropagation::DescendantScopeCandidates;
template<class... Args> static decltype(auto) advanceNegatedEqualitySide(Args&&... args) { return EqualityPropagation::advanceNegatedEqualitySide(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) collectDescendantScopeCandidates(Owner& target, Args&&... args) { return target.collectDescendantScopeCandidates(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) collectDroppedRowPositionsBySlotStatus(Args&&... args) { return EqualityPropagation::collectDroppedRowPositionsBySlotStatus(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) filterIterationsCore(Owner& target, Args&&... args) { return target.filterIterationsCore(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) forEachNonCanonicalMemberToken(Owner& target, Args&&... args) { return target.forEachNonCanonicalMemberToken(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) forEachNonCanonicalMemberTokenCore(Owner& target, Args&&... args) { return target.forEachNonCanonicalMemberTokenCore(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) isAncestorKnownOrStaged(Owner& target, Args&&... args) { return target.isAncestorKnownOrStaged(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) isSpellingChoiceTaken(Args&&... args) { return EqualityPropagation::isSpellingChoiceTaken(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) pickStrongSpellingMember(Args&&... args) { return EqualityPropagation::pickStrongSpellingMember(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) pickTiedAnchorMember(Args&&... args) { return EqualityPropagation::pickTiedAnchorMember(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) advanceOrStageSpellingChoice(Args&&... args) { return EqualityPropagation::advanceOrStageSpellingChoice(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) passesSpellingWitnessFilters(Owner& target, Args&&... args) { return target.passesSpellingWitnessFilters(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) prepareSpellingSeedRecord(Owner& target, Args&&... args) { return target.prepareSpellingSeedRecord(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) scanCanonicalClassMembers(Owner& target, Args&&... args) { return target.scanCanonicalClassMembers(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) selectRelayWitnesses(Args&&... args) { return EqualityPropagation::selectRelayWitnesses(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) stageFormattedSpellingProduct(Owner& target, Args&&... args) { return target.stageFormattedSpellingProduct(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) visitNormalMemberToken(Owner& target, Args&&... args) { return target.visitNormalMemberToken(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) visitSpecialMemberToken(Owner& target, Args&&... args) { return target.visitSpecialMemberToken(std::forward<Args>(args)...); }
};
}
