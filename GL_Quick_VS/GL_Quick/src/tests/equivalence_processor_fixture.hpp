/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/equivalence_processor.hpp"
#include <utility>
namespace gl::tests {
struct EquivalenceProcessorFixture {
using ContrapositionEpochSnapshot = EquivalenceProcessor::ContrapositionEpochSnapshot;
using ContrapositionCleanFields = EquivalenceProcessor::ContrapositionCleanFields;
using ContrapositionFactEntry = EquivalenceProcessor::ContrapositionFactEntry;
template<class... Args> static decltype(auto) compareNameIdsDecoded(Args&&... args) { return EquivalenceProcessor::compareNameIdsDecoded(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) isContrapositionRowNonAnchor(Args&&... args) { return EquivalenceProcessor::isContrapositionRowNonAnchor(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) collectContrapositionFacts(Args&&... args) { return EquivalenceProcessor::collectContrapositionFacts(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) addEqualityCommon(Owner& target, Args&&... args) { return target.addEqualityCommon(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) applyEquiClassesCore(Owner& target, Args&&... args) { return target.applyEquiClassesCore(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) buildEquiClassTable(Owner& target, Args&&... args) { return target.buildEquiClassTable(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) captureContrapositionEpochSnapshot(Args&&... args) { return EquivalenceProcessor::captureContrapositionEpochSnapshot(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) collectEquiAffectedRows(Owner& target, Args&&... args) { return target.collectEquiAffectedRows(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) commitContrapositionCleanState(Args&&... args) { return EquivalenceProcessor::commitContrapositionCleanState(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) contrapositionCleanMatches(Args&&... args) { return EquivalenceProcessor::contrapositionCleanMatches(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) dispatchCanonicalDependentMap(Owner& target, Args&&... args) { return target.dispatchCanonicalDependentMap(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) fillDeltaKeepLastFlags(Owner& target, Args&&... args) { return target.fillDeltaKeepLastFlags(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) indexCanonicalRecord(Owner& target, Args&&... args) { return target.indexCanonicalRecord(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) isEmptyJoinApplyFastSkip(const Owner& target, Args&&... args) { return target.isEmptyJoinApplyFastSkip(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) reduceEqClassIds(Owner& target, Args&&... args) { return target.reduceEqClassIds(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) registerEqualityStatementRow(Owner& target, Args&&... args) { return target.registerEqualityStatementRow(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) selectCanonicalRecords(Owner& target, Args&&... args) { return target.selectCanonicalRecords(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) syncJoinAppliedPremiseCorePairs(Owner& target, Args&&... args) { return target.syncJoinAppliedPremiseCorePairs(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) updateWeakVariables(Owner& target, Args&&... args) { return target.updateWeakVariables(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) updateWeakVariablesForClass(Owner& target, Args&&... args) { return target.updateWeakVariablesForClass(std::forward<Args>(args)...); }
};
}
