/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "../prover.hpp"

TEST(batch_components, constructs_explicit_operation_interfaces) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    const auto initialTheoremCount = engine.globalTheoremList.size();
    [[maybe_unused]] gl::TheoremPublisher theoremPublisher{engine.anchorScopeQueries, engine.body, engine.definitionExpansion, engine.definitions, engine.dependenciesMutex, engine.fullTheoremList, engine.globalDependencies, engine.globalTheoremList, engine.globalTheoremProducers, engine.globalTheoremStrings, engine.orInRunScannedRows, engine.parameters, engine.pendingCompactionMutex, engine.pendingCompactionQueue, engine.proofHistory, engine.retractedVacuousTheorems, engine.scopeLifecycle, engine.simpleMapStore, engine.steward, engine.structuralCompiler, engine.theoremListMutex, engine.updateGlobalSingleChapterPages, engine.orInRunCompanions};
    [[maybe_unused]] gl::ProofGridBuilder proofGridBuilder{engine.admissionMemory, engine.anchorInfo, engine.anchorScopeQueries, engine.blockIdentity, engine.body, engine.definitions, engine.hashRuleInstaller, engine.implicationSubproofs, engine.inductionUsefulness, engine.integrationProcessor, engine.lbStore, engine.mailLog, engine.parameters, engine.permanentBodies, engine.scopeTypes, engine.simpleMapStore, engine.statementMemory, engine.theoremPublisher, engine.theoremStore};
    [[maybe_unused]] gl::OrTheoremBuilder orTheoremBuilder{engine.definitions, engine.fullTheoremList, engine.globalTheoremList, engine.orBuiltByPair, engine.orInRunScannedRows, engine.orPairsFromHeadSwitch, engine.orRuleCompiler, engine.parameters, engine.proofHistory, engine.theoremListMutex, engine.theoremPublisher, engine.orInRunCompanions, engine.scopeLifecycle, engine.deactivationSweepOwed};
    [[maybe_unused]] gl::OrEliminationBuilder orEliminationBuilder{engine.definitions, engine.fullTheoremList, engine.globalTheoremList, engine.orElimBuiltByPair, engine.orElimCitedOrByMerged, engine.orElimGuardIndex, engine.orElimInRunScannedRows, engine.orElimPendingPairs, engine.orElimProbeRecord, engine.orRuleCompiler, engine.parameters, engine.proofHistory, engine.theoremListMutex, engine.theoremPublisher};
    [[maybe_unused]] gl::CounterexampleFilter counterexampleFilter{engine.anchorInfo, engine.filteredConjecturesDirectory};
    [[maybe_unused]] gl::EncodedExpressionNormalizer encodedExpressionNormalizer{};
    ASSERT_EQ(engine.globalTheoremList.size(), initialTheoremCount);
}
