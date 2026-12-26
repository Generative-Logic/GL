/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../prover.hpp"
#include "../infra/join_mode.hpp"
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
namespace gl::tests {

// The first compile of each configuration in this test process, keyed by the
// anchor name. Compiling the configured definitions dominates a Prover
// construction (about 1.2 s for FTA); a fixture of an anchor that already has a
// record installs it instead (`Prover`'s `precompiledDefinitions`), which yields
// exactly the state its own compile would produce. A fixture given a
// compiled-registry input always compiles and records nothing.
inline std::map<std::string, std::unique_ptr<const PrecompiledDefinitions>>& precompiledDefinitionRecords() {
    static std::map<std::string, std::unique_ptr<const PrecompiledDefinitions>> records;
    return records;
}

// The record a fixture of this anchor installs; null when it must compile.
inline const PrecompiledDefinitions* precompiledDefinitionsFor(
    const std::string& anchorID, const std::optional<std::filesystem::path>& glBinaryFile) {
    if (glBinaryFile.has_value()) return nullptr;
    const auto& records = precompiledDefinitionRecords();
    const auto it = records.find(anchorID);
    return it == records.end() ? nullptr : it->second.get();
}

// The process-wide join switch as it was before a fixture's prover loaded
// its batch (which sets it), put back when the fixture ends, so a unit test
// leaves it as it found it. A base of `ProverFixture` declared before
// `Prover`: it is built before the parameter load and destroyed after the
// prover.
struct JoinModeRestore {
    bool joinBatch = gl::join_mode::enabled();
    ~JoinModeRestore() {
        gl::join_mode::setEnabled(joinBatch);
    }
};

struct ProverFixture : JoinModeRestore, Prover {
    // Selects a fresh compile even when the anchor has a record.
    struct FreshCompile {};

    // Installs the anchor's recorded compile when there is one; otherwise
    // compiles and, without a compiled-registry input, records the result.
    explicit ProverFixture(std::string anchorID,
                           std::optional<std::filesystem::path> glBinaryFile = std::nullopt)
        : Prover(anchorID, glBinaryFile,
                 precompiledDefinitionsFor(anchorID, glBinaryFile)) {
        auto& records = precompiledDefinitionRecords();
        if (!glBinaryFile.has_value() && records.find(anchorID) == records.end()) {
            records.emplace(anchorID, std::make_unique<const PrecompiledDefinitions>(
                PrecompiledDefinitions{ definitions, compilationReuse.state() }));
        }
        holdUnsplitBlocksAndKnownHeads();
    }

    // Compiles the configured definitions even when the anchor has a record;
    // records nothing.
    ProverFixture(FreshCompile, std::string anchorID)
        : Prover(anchorID) { holdUnsplitBlocksAndKnownHeads(); }

    // Installs the given recorded compile; records nothing.
    ProverFixture(const PrecompiledDefinitions& recorded, std::string anchorID)
        : Prover(anchorID, std::nullopt, &recorded) { holdUnsplitBlocksAndKnownHeads(); }

    // Selects the prover exactly as its parameter load leaves it.
    struct AsLoaded {};
    ProverFixture(AsLoaded, std::string anchorID)
        : Prover(anchorID, std::nullopt,
                 precompiledDefinitionsFor(anchorID, std::nullopt)) {}

    // A fixture runs its batch as the parameter load leaves it (a batch that
    // is no join batch matches by the restricted join and writes join rule
    // records), except that no block is
    // split into parts and no known head is dropped: a unit test's result
    // then does not depend on the work statistic or on the heads a block
    // already knows. A test that needs either turns it on itself.
    void holdUnsplitBlocksAndKnownHeads() {
        parameters.join_block_split = false;
        parameters.join_drop_known_heads = false;
    }

    // Phases 1 and 3 and a join block publish the calling thread's worker
    // slot (`WorkerContext::setCoreId`). A test that runs them on its own
    // thread gets the thread's slot back here, so a later test in the same
    // worker runs on the pass's own thread (core id -1), as a pipeline pass does.
    ~ProverFixture() { WorkerContext::setCoreId(savedCoreId); }

    // The test thread's worker slot when the fixture was made.
    const int savedCoreId = WorkerContext::coreId();

    using Prover::parameters;
    using Prover::filteredConjecturesDirectory;
    using Prover::phase2CumulativeSeconds;
    using Prover::phase2MeasuredIterations;
#if PHASE13_DEEP_TIMING
    using Prover::phase13TimingRows;
#endif
#if PHASE13_DEEP_TIMING
    using Prover::phase13TimingWorkers;
#endif
    using Prover::body;
    using Prover::updateGlobalTuples;
    using Prover::globalTheoremList;
    using Prover::globalTheoremStrings;
    using Prover::globalTheoremProducers;
    using Prover::retractedVacuousTheorems;
    using Prover::fullTheoremList;
    using Prover::lastCompressionSurvivors;
    using Prover::inductionMemoryBlocks;
    using Prover::pendingTwinDeactivations;
    using Prover::pendingSubtreeDeactivations;
    using Prover::deferredAncestorPages;
    using Prover::updateGlobalSingleChapterPages;
    using Prover::allMappingsAna;
    using Prover::globalDependencies;
    using Prover::contradictionTable;
    using Prover::mirrorPartnerMap;
    using Prover::loadMirrorPartners;
    using Prover::ceFactJoin;
    using Prover::ceHeldOutConjectures;
    using Prover::ceFiringsByConjecture;
    using Prover::cePassCount;
    using Prover::runCeFactJoinRound;
    using Prover::runUnneededPremiseTest;
    using Prover::definitions;
    using Prover::integrationBuilder;
    using Prover::unaryMemory;
    using Prover::canonicalizer;
    using Prover::canonicalTemplates;
    using Prover::rejectedSources;
    using Prover::hashRuleClassifier;
        using Prover::admissionPolicy;
    using Prover::admissionMarkers;
    using Prover::anchorInfo;
    using Prover::bracketOpeningProcessor;
    using Prover::blockIdentity;
    using Prover::ifScopeIdentity;
    using Prover::requestGenerator;
    using Prover::ruleEvaluator;
    using Prover::anchorID_;
    using Prover::permanentBodies;
    using Prover::logicalCores;
    using Prover::mailArena;
    using Prover::mailDirty;
    using Prover::mailLog;
    using Prover::stagedMailOut;
    using Prover::dormantLogicBlocksAtGridBuild;
    using Prover::rollingMailHistoryEnabled;
    using Prover::routingMailInBlocksInFlight;
    using Prover::peakRoutingMailInBlocks;
    using Prover::peakDeloadableMailOutBytes;
    using Prover::warmUpPhase;
    using Prover::proofBurstNumber;
    using Prover::lastSweptCount;
    using Prover::lastSkippedCount;
    using Prover::stratumLevels;
    using Prover::activeStratumIndex;
    using Prover::burstsSinceStratumProgress;
    using Prover::stratumLastTheoremCount;
    using Prover::kStratumQuietBursts;
    using Prover::kFinalStratumReserveBursts;
    using Prover::maybeAdvanceStratum;
    using Prover::lbStore;
    using Prover::theoremStore;
    using Prover::discoveryTemplateStore;
    using Prover::simpleMapArena;
    using Prover::simpleMapDirty;
    using Prover::simpleMapStore;
    using Prover::dischargeScratch;
    using Prover::pendingCompactionQueue;
    using Prover::pendingDischarge;
    using Prover::steward;
    using Prover::stewardEvictionPlan;
    using Prover::pendingCompactionMutex;
    using Prover::cachedProofStacks;
    using Prover::exportTheoremUsage;
    using Prover::exportCurrentChapterTheorem;
    using Prover::precompiledExternalsExport;
    using Prover::orPairsFromHeadSwitch;
    using Prover::orInRunScannedRows;
    using Prover::orBuiltByPair;
    using Prover::orInRunCompanions;
    using Prover::orElimInRunScannedRows;
    using Prover::orElimGuardIndex;
    using Prover::orElimPendingPairs;
    using Prover::orElimProbeRecord;
    using Prover::orElimBuiltByPair;
    using Prover::orElimCitedOrByMerged;
    using Prover::dependenciesMutex;
    using Prover::theoremListMutex;
    using Prover::inductionMemoryBlocksMutex;
    using Prover::pendingTwinDeactivationsMutex;
    using Prover::pendingSubtreeDeactivationsMutex;
    using Prover::updateGlobalMutex;
    using Prover::updateGlobalSingleChapterMutex;
    using Prover::deferredAncestorAdmissionsMutex;
    using Prover::definitionExpansion;
    using Prover::compilationReuse;
    using Prover::structuralCompiler;
    using Prover::scopeTypes;
    using Prover::orRuleCompiler;
    using Prover::existenceRuleCompiler;
    using Prover::supportingRuleCompiler;
    using Prover::integrationRuleCompiler;
    using Prover::compilationPersistence;
    using Prover::deactivationSweepOwed;
    using Prover::admissionMemory;
    using Prover::integrationProcessor;
    using Prover::implicationSubproofs;
    using Prover::contradictionDemand;
    using Prover::rejectedSourceReplay;
    using Prover::hashRuleInstaller;
    using Prover::goalBacktrack;
    using Prover::compactRuleProcessor;
    using Prover::statementMemory;
    using Prover::equivalenceProcessor;
    using Prover::equalityPropagation;
    using Prover::equivalenceAdmissionRewriter;
    using Prover::watchProcessor;
    using Prover::caseLedger;
    using Prover::caseProcessor;
    using Prover::disintegrationProcessor;
    using Prover::orImplicationProcessor;
    using Prover::proofHistory;
    using Prover::unaryIntegrationProcessor;
    using Prover::goalProcessor;
    using Prover::scopeLifecycle;
    using Prover::logicBlockOperations;
    using Prover::blockMailProcessor;
    using Prover::anchorScopeQueries;
    using Prover::equivalenceQueries;
    using Prover::blockKeyReader;
    using Prover::theoremPublisher;
    using Prover::inductionUsefulness;
    using Prover::proofGridBuilder;
    using Prover::orTheoremBuilder;
    using Prover::orEliminationBuilder;
    using Prover::counterexampleFilter;
    using Prover::encodedExpressionNormalizer;
    using Prover::proofReconstructor;
    using Prover::proofGraphWriter;
    using Prover::phase2Executor;
    using Prover::proofBarrier;
    using Prover::memoryCompressionActive;
    using Prover::batchBytesPendingDrain;
    using Prover::proverInitialization;
    using Prover::proofRunReporter;
    using Prover::performElemPhase1;
    using Prover::performElemPhase3;
    using Prover::adoptDiscoveryTemplates;
    using Prover::alignDiscoveryTemplates;
    using Prover::runSingleBlockBurst;
    using Prover::executeFusedBurst;
    using Prover::proveKernel;
    using Prover::filterConjecturesWithCE;
    using Prover::startsWithStr;
    using Prover::protectedRegistered_;
    using Prover::suppliedRegistered_;
    using Prover::bridgeOnlyConjectures_;
    using Prover::ceFactFiles_;
    using Prover::retireSubsumedOpenConjectures;
    using Prover::intermittentEquivalenceRetired;
    using Prover::equivalenceRuleChecks;
    using Prover::recordSurvivorSpellings;
    using Prover::equivalenceMergeDue;
    using Prover::unprotectedRows;
    using Prover::rejoinProtectedRows;
    using Prover::refutedProtectedRows;
    using Prover::installParkedGridPressureValve;
    using Prover::relieveParkedGridPressure;
};
}
