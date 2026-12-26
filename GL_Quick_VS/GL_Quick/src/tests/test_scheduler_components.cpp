/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../memory.hpp"
#include "../memory_infra/lb_deload.hpp"
#include <cstddef>
#include <filesystem>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "scope_lifecycle_fixture.hpp"
#include "../prover.hpp"

TEST(scheduler_components, constructs_explicit_operation_interfaces) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    const auto initialTheoremCount = engine.globalTheoremList.size();
    [[maybe_unused]] gl::Phase2Executor phase2Executor{engine.parameters, engine.phase2CumulativeSeconds, engine.phase2MeasuredIterations, engine.requestGenerator, engine.ruleEvaluator, engine.anchorID_, engine.logicalCores, engine.steward, engine.admissionMemory, engine.canonicalizer};
    [[maybe_unused]] gl::ProofBarrier proofBarrier{engine.parameters, engine.body, engine.updateGlobalTuples, engine.inductionMemoryBlocks, engine.definitions, engine.mailLog, engine.stagedMailOut, engine.rollingMailHistoryEnabled, engine.peakDeloadableMailOutBytes, engine.simpleMapStore, engine.dischargeScratch, engine.pendingCompactionQueue, engine.pendingDischarge, engine.steward, engine.structuralCompiler, engine.orRuleCompiler, engine.deactivationSweepOwed, engine.admissionMemory, engine.proofHistory, engine.scopeLifecycle, engine.blockMailProcessor, engine.anchorScopeQueries, engine.theoremPublisher, engine.orTheoremBuilder, engine.orEliminationBuilder, engine.theoremStore, engine.memoryCompressionActive, engine.batchBytesPendingDrain};
    ASSERT_EQ(engine.globalTheoremList.size(), initialTheoremCount);
}

TEST(scheduler_components, empty_phase_two_preserves_barrier_accounting) {
    gl::tests::ProverFixture engine("Peano");
    std::vector<gl::Memory*> active;
    gl::Phase2TraceScope trace("unit.empty.phase2", 0, false, false);
#if RT_MEASUREMENT
    std::vector<int64_t> requestTimes, finalizeTimes, work;
#endif
    const auto prior = engine.phase2MeasuredIterations;
    engine.phase2Executor.execute(active, engine.logicalCores, 0,
        std::chrono::steady_clock::now(), trace
#if RT_MEASUREMENT
        , requestTimes, finalizeTimes, work
#endif
    );
    ASSERT_EQ(engine.phase2MeasuredIterations, prior + 1);
    ASSERT_TRUE(engine.phase2CumulativeSeconds >= 0.0);
}

TEST(scheduler_components, empty_post_phase_drain_releases_staging) {
    gl::tests::ProverFixture engine("Peano");
    engine.steward = std::make_unique<gl::MemorySteward>();
    engine.deferredAncestorPages.emplace();
    engine.deferredAncestorPages->bind(&gl::staticMemory());
    engine.updateGlobalSingleChapterPages.emplace();
    engine.updateGlobalSingleChapterPages->bind(&gl::staticMemory());
    const std::vector<gl::Memory*> blocks;
    engine.proofBarrier.finish(blocks, blocks, blocks, engine.logicalCores, gl::genScratchArenas().slotCount() - 1);
    ASSERT_FALSE(engine.deferredAncestorPages.has_value());
    ASSERT_FALSE(engine.updateGlobalSingleChapterPages.has_value());
    ASSERT_TRUE(engine.pendingCompactionQueue.empty());
    ASSERT_TRUE(engine.updateGlobalTuples.empty());
    engine.steward->quiesce();
}

TEST(static_stage_vector, lazy_growth_sort_truncate_and_release) {
    gl::StaticStageVector<gl::UpdateGlobalTuple> vec;
    ASSERT_TRUE(vec.empty());
    ASSERT_EQ(vec.size(), 0);
    ASSERT_EQ(vec.blocksHeld(), int64_t(0));

    // Ordering matches lexicographic (auxyIndex, levelsMask, coreId).
    const gl::UpdateGlobalTuple a(1, uint64_t(2), 5);
    const gl::UpdateGlobalTuple b(1, uint64_t(3), 0);
    const gl::UpdateGlobalTuple c(2, uint64_t(0), 0);
    const gl::UpdateGlobalTuple d(1, uint64_t(2), 6);
    ASSERT_TRUE(a < d);
    ASSERT_TRUE(d < b);
    ASSERT_TRUE(b < c);
    ASSERT_TRUE(a == gl::UpdateGlobalTuple(1, uint64_t(2), 5));
    ASSERT_TRUE(a != d);

    // Push enough elements to cross multiple arena pages with reverse + duplicate values.
    constexpr int32_t kCount = 1500;
    for (int32_t i = kCount - 1; i >= 0; --i) {
        vec.emplace_back(i % 97, static_cast<uint64_t>((i * 7) % 13), i % 5);
    }
    ASSERT_EQ(vec.size(), kCount);
    ASSERT_TRUE(vec.blocksHeld() > 0);
    ASSERT_TRUE(vec.bytesAllocated() > 0);

    vec.sortWith([](const gl::UpdateGlobalTuple& x, const gl::UpdateGlobalTuple& y) {
        return x < y;
    });
    for (int32_t i = 1; i < vec.size(); ++i) {
        ASSERT_FALSE(vec[i] < vec[i - 1]);
    }

    vec.setAt(0, c);
    ASSERT_TRUE(vec[0] == c);
    vec.truncate(10);
    ASSERT_EQ(vec.size(), 10);
    vec.push_back(a);
    ASSERT_EQ(vec.size(), 11);
    ASSERT_TRUE(vec[10] == a);
    vec.clear();
    ASSERT_TRUE(vec.empty());
    ASSERT_EQ(vec.size(), 0);
    vec.releaseAll();
    ASSERT_EQ(vec.blocksHeld(), int64_t(0));
}

#if RT_MEASUREMENT
TEST(scheduler_components, target_counter_reset_and_reads) {
    gl::Phase2Executor::resetTargetCounters();
    ASSERT_EQ(gl::Phase2Executor::targetAccepted(), int64_t(0));
    ASSERT_EQ(gl::Phase2Executor::targetAcceptedUnlinked(), int64_t(0));
    ASSERT_EQ(gl::Phase2Executor::targetAttempts(), int64_t(0));
    ASSERT_EQ(gl::Phase2Executor::targetAttemptsUnlinked(), int64_t(0));
}
#endif

TEST(scheduler_components, finish_deactivates_and_discharges_quiescent_skipped_lb_without_touching_parked_zero) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    engine.parameters.trackHistory = false;
    engine.steward = std::make_unique<gl::MemorySteward>(/*allowSsdDeload=*/false);

    gl::Memory* parent = engine.lbStore.create<gl::Memory>();
    parent->parentMemory = &engine.body;
    parent->setExprKey("(finish_parent_skipped)");
    parent->isActive = true;
    gl::IntEncodedExpr parentRow{};
    parentRow.nameId = 1;
    parentRow.originalId = 2;
    parentRow.validityId = gl::NameMap::MAIN_ID;
    parentRow.arity = 1;
    parentRow.maxIteration = -1;
    parent->intEncodedStatements.push_back(parentRow);
    engine.simpleMapStore.linkChild(&engine.body, parent->exprKey(), parent);

    gl::Memory* child = engine.lbStore.create<gl::Memory>();
    child->parentMemory = parent;
    child->setExprKey("(finish_child_closed)");
    child->isActive = false;   // e.g. closed mid-burst during the swept pass
    child->intEncodedStatements.push_back(parentRow);
    engine.simpleMapStore.linkChild(parent, child->exprKey(), child);

    gl::Memory* parkedZero = engine.lbStore.create<gl::Memory>();
    parkedZero->parentMemory = &engine.body;
    parkedZero->setExprKey("(finish_parked_zero)");
    parkedZero->isActive = false;   // parked at birth; not in allActive
    engine.simpleMapStore.linkChild(&engine.body, parkedZero->exprKey(), parkedZero);

    ASSERT_TRUE(parent->lbMemory.manager.resident());
    ASSERT_TRUE(child->lbMemory.manager.resident());
    ASSERT_TRUE(parkedZero->lbMemory.manager.resident());

    engine.deactivationSweepOwed = true;
    engine.deferredAncestorPages.emplace();
    engine.deferredAncestorPages->bind(&gl::staticMemory());
    engine.updateGlobalSingleChapterPages.emplace();
    engine.updateGlobalSingleChapterPages->bind(&gl::staticMemory());

    // `parent` was active at burst entry (`allActive`) but quiescent-skipped
    // (omitted from `active`). When `finish` runs `deactivateRecursively()`
    // pre-discharge and iterates `allActive`, `parent` must both flip
    // `!isActive` and discharge without touching `parkedZero`.
    const std::vector<gl::Memory*> bodies = { &engine.body, parent, child, parkedZero };
    const std::vector<gl::Memory*> allActive = { &engine.body, parent, child };
    const std::vector<gl::Memory*> active = { child };
    engine.proofBarrier.finish(
        bodies, allActive, active, 1u, gl::genScratchArenas().slotCount() - 1);

    ASSERT_FALSE(engine.deactivationSweepOwed);
    ASSERT_FALSE(parent->isActive);
    ASSERT_TRUE(parent->dischargedForever);
    ASSERT_FALSE(parent->lbMemory.manager.resident());
    ASSERT_TRUE(child->dischargedForever);
    ASSERT_FALSE(child->lbMemory.manager.resident());
    ASSERT_FALSE(parkedZero->dischargedForever);
    ASSERT_TRUE(parkedZero->lbMemory.manager.resident());

    engine.steward->quiesce();
    engine.steward.reset();
    engine.lbStore.destroy(parkedZero);
    engine.lbStore.destroy(child);
    engine.lbStore.destroy(parent);
    gl::batchByteCandidates().releaseAll();
}

TEST(scheduler_components, finish_discharges_raw_evicted_inactive_lb_with_and_without_history) {
    gl::IntEncodedExpr row{};
    row.nameId = 1;
    row.originalId = 2;
    row.validityId = gl::NameMap::MAIN_ID;
    row.arity = 1;
    row.maxIteration = -1;

    std::filesystem::create_directories(gl::lbdeload::kDeloadDirectory);

    // Case 1: trackHistory == false -> discardOnDischarge runs
    // dischargeWithoutHistory() directly without reloading the raw-evicted block.
    {
        gl::tests::ProverFixture engine(std::string("Peano"));
        engine.parameters.trackHistory = false;
        engine.parameters.allow_ssd_deload = true;
        engine.steward = std::make_unique<gl::MemorySteward>(/*allowSsdDeload=*/true);

        gl::Memory* rawEvicted = engine.lbStore.create<gl::Memory>();
        rawEvicted->parentMemory = &engine.body;
        rawEvicted->setExprKey("(finish_raw_evicted_no_history)");
        rawEvicted->isActive = false;
        rawEvicted->dischargedForever = false;
        rawEvicted->intEncodedStatements.push_back(row);
        engine.simpleMapStore.linkChild(&engine.body, rawEvicted->exprKey(), rawEvicted);

        rawEvicted->ensureDeloadOrdinal();
        rawEvicted->deloadStaticContainersRaw(gl::lbdeload::kDeloadDirectory);
        rawEvicted->stewardClaim.store(
            static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped),
            std::memory_order_release);
        ASSERT_FALSE(rawEvicted->lbMemory.manager.resident());

        engine.deferredAncestorPages.emplace();
        engine.deferredAncestorPages->bind(&gl::staticMemory());
        engine.updateGlobalSingleChapterPages.emplace();
        engine.updateGlobalSingleChapterPages->bind(&gl::staticMemory());

        const std::vector<gl::Memory*> bodies = { &engine.body, rawEvicted };
        const std::vector<gl::Memory*> allActive = { &engine.body, rawEvicted };
        const std::vector<gl::Memory*> active;
        engine.proofBarrier.finish(
            bodies, allActive, active, 1u, gl::genScratchArenas().slotCount() - 1);

        ASSERT_TRUE(rawEvicted->dischargedForever);
        ASSERT_EQ(rawEvicted->stewardClaim.load(),
                  static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
        ASSERT_FALSE(rawEvicted->lbMemory.manager.resident());
        ASSERT_TRUE(engine.pendingDischarge.empty());

        engine.steward->quiesce();
        engine.steward.reset();
        engine.lbStore.destroy(rawEvicted);
        gl::batchByteCandidates().releaseAll();
    }

    // Case 2: trackHistory == true -> coldToDischarge reloads the raw-evicted
    // block through claimAndLoadForWork, discharges it into canonical pending
    // state, and settles the canonical dump cleanly on quiesce.
    {
        gl::tests::ProverFixture engine(std::string("Peano"));
        engine.parameters.trackHistory = true;
        engine.parameters.allow_ssd_deload = true;
        engine.steward = std::make_unique<gl::MemorySteward>(/*allowSsdDeload=*/true);
        engine.steward->start(1u);

        gl::Memory* rawEvicted = engine.lbStore.create<gl::Memory>();
        rawEvicted->parentMemory = &engine.body;
        rawEvicted->setExprKey("(finish_raw_evicted_with_history)");
        rawEvicted->isActive = false;
        rawEvicted->dischargedForever = false;
        rawEvicted->intEncodedStatements.push_back(row);
        engine.simpleMapStore.linkChild(&engine.body, rawEvicted->exprKey(), rawEvicted);

        rawEvicted->ensureDeloadOrdinal();
        rawEvicted->deloadStaticContainersRaw(gl::lbdeload::kDeloadDirectory);
        rawEvicted->stewardClaim.store(
            static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped),
            std::memory_order_release);
        ASSERT_FALSE(rawEvicted->lbMemory.manager.resident());

        engine.deferredAncestorPages.emplace();
        engine.deferredAncestorPages->bind(&gl::staticMemory());
        engine.updateGlobalSingleChapterPages.emplace();
        engine.updateGlobalSingleChapterPages->bind(&gl::staticMemory());

        const std::vector<gl::Memory*> bodies = { &engine.body, rawEvicted };
        const std::vector<gl::Memory*> allActive = { &engine.body, rawEvicted };
        const std::vector<gl::Memory*> active;
        engine.proofBarrier.finish(
            bodies, allActive, active, 1u, gl::genScratchArenas().slotCount() - 1);

        ASSERT_TRUE(rawEvicted->dischargedForever);
        ASSERT_EQ(engine.pendingDischarge.size(), static_cast<std::size_t>(1));
        ASSERT_EQ(engine.pendingDischarge[0], rawEvicted);

        engine.steward->quiesce();
        engine.steward->stop();
        engine.steward.reset();
        ASSERT_FALSE(rawEvicted->lbMemory.manager.resident());
        ASSERT_EQ(rawEvicted->deloadKind, gl::Memory::DeloadKind::Canonical);

        engine.lbStore.destroy(rawEvicted);
        gl::batchByteCandidates().releaseAll();
    }

    std::error_code ec;
    std::filesystem::remove_all(gl::lbdeload::kDeloadDirectory, ec);
}

TEST(scheduler_components, definition_depth_and_stratum_helpers) {
    ASSERT_TRUE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("and0", 4)));
    ASSERT_TRUE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("or12", 4)));
    ASSERT_TRUE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("existence3", 10)));
    ASSERT_TRUE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("implication99", 13)));
    ASSERT_FALSE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("", 0)));
    ASSERT_FALSE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("and", 3)));
    ASSERT_FALSE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("andGate", 7)));
    ASSERT_FALSE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("orGate", 6)));
    ASSERT_FALSE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("order", 5)));
    ASSERT_FALSE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("and1a", 5)));
    ASSERT_FALSE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("existence", 9)));
    ASSERT_FALSE(gl::ProofGridBuilder::isAnonymousStructuralEntity(gl::StrSpan("ks1", 3)));

    gl::tests::ProverFixture engine(std::string("Peano"));
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(engine.definitions);
    compiled["testPrim"] = gl::LogicalEntity("atomic", {}, "(testPrim[u_1])", 1);
    compiled["testLeaf"] = gl::LogicalEntity("and", { "(=[u_1,u_2])" }, "(testLeaf[u_1,u_2])", 2);
    compiled["and9001"] = gl::LogicalEntity("and", { "(testLeaf[u_1,u_2])", "(=[u_2,u_3])" }, "(and9001[u_1,u_2,u_3])", 3);
    compiled["testOuter"] = gl::LogicalEntity("and", { "(and9001[u_1,u_2,u_3])" }, "(testOuter[u_1,u_2,u_3])", 3);
    compiled["testCycleA"] = gl::LogicalEntity("and", { "(testCycleB[u_1])" }, "(testCycleA[u_1])", 1);
    compiled["testCycleB"] = gl::LogicalEntity("and", { "(testCycleA[u_1])" }, "(testCycleB[u_1])", 1);
    compiled["testWrapCycle"] = gl::LogicalEntity("and", { "(testCycleA[u_1])", "(testLeaf[u_1,u_2])" }, "(testWrapCycle[u_1,u_2])", 2);
    compiled["AnchorPeano"] = gl::LogicalEntity("and", { "(testOuter[u_1,u_2,u_3])" }, "(AnchorPeano[u_1,u_2,u_3,u_4,u_5,u_6])", 6);

    std::unordered_map<std::string, uint16_t> memo;
    ASSERT_EQ(gl::ProofGridBuilder::computeDefinitionDepth(gl::StrSpan("=", 1), engine.definitions, memo), uint16_t(0));
    ASSERT_EQ(gl::ProofGridBuilder::computeDefinitionDepth(gl::StrSpan("testPrim", 8), engine.definitions, memo), uint16_t(0));
    ASSERT_EQ(gl::ProofGridBuilder::computeDefinitionDepth(gl::StrSpan("testLeaf", 8), engine.definitions, memo), uint16_t(1));
    ASSERT_EQ(gl::ProofGridBuilder::computeDefinitionDepth(gl::StrSpan("and9001", 7), engine.definitions, memo), uint16_t(1));
    ASSERT_EQ(gl::ProofGridBuilder::computeDefinitionDepth(gl::StrSpan("testOuter", 9), engine.definitions, memo), uint16_t(2));
    // Cycle returns finite depth without caching cycle-truncated intermediates.
    const uint16_t cycleDepth = gl::ProofGridBuilder::computeDefinitionDepth(gl::StrSpan("testCycleA", 10), engine.definitions, memo);
    ASSERT_TRUE(cycleDepth <= uint16_t(2));
    ASSERT_TRUE(memo.find("testCycleA") == memo.end());
    ASSERT_TRUE(memo.find("testCycleB") == memo.end());
    const uint16_t wrapDepth = gl::ProofGridBuilder::computeDefinitionDepth(gl::StrSpan("testWrapCycle", 13), engine.definitions, memo);
    ASSERT_TRUE(wrapDepth >= uint16_t(2));
    ASSERT_TRUE(memo.find("testWrapCycle") == memo.end());

    const std::string conjSkipAnchor =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](testLeaf[1,7])(=[7,1])))";
    ASSERT_EQ(gl::ProofGridBuilder::computeConjectureStratum(
        conjSkipAnchor, engine.definitions, memo, gl::StrSpan("AnchorPeano", 11)), uint16_t(1));
    const std::string conjOuterHead =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](testLeaf[1,7])(testOuter[1,7,8])))";
    ASSERT_EQ(gl::ProofGridBuilder::computeConjectureStratum(
        conjOuterHead, engine.definitions, memo, gl::StrSpan("AnchorPeano", 11)), uint16_t(2));
}

TEST(scheduler_components, stratified_activation_lifecycle) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    gl::Memory* parent = engine.lbStore.create<gl::Memory>();
    parent->parentMemory = &engine.body;
    parent->setExprKey("(stratum_parent)");
    parent->isActive = true;
    parent->activationStratum = 1;
    engine.simpleMapStore.linkChild(&engine.body, parent->exprKey(), parent);

    gl::Memory* parked = engine.lbStore.create<gl::Memory>();
    parked->parentMemory = parent;
    parked->setExprKey("(stratum_parked)");
    parked->isActive = false;
    parked->pendingStratumActivation = true;
    parked->activationStratum = 2;
    engine.simpleMapStore.linkChild(parent, parked->exprKey(), parked);

    gl::Memory* parkedLater = engine.lbStore.create<gl::Memory>();
    parkedLater->parentMemory = parent;
    parkedLater->setExprKey("(stratum_later)");
    parkedLater->isActive = false;
    parkedLater->pendingStratumActivation = true;
    parkedLater->activationStratum = 3;
    engine.simpleMapStore.linkChild(parent, parkedLater->exprKey(), parkedLater);

    gl::Memory* zeroBlock = engine.lbStore.create<gl::Memory>();
    zeroBlock->parentMemory = parent;
    zeroBlock->setExprKey("(stratum_zero)");
    zeroBlock->isActive = false;
    zeroBlock->pendingStratumActivation = false;
    zeroBlock->activationStratum = 2;
    engine.simpleMapStore.linkChild(parent, zeroBlock->exprKey(), zeroBlock);

    // Ancestor stays active while a child carries pendingStratumActivation.
    engine.body.isActive = true;
    engine.scopeLifecycle.deactivateRecursively();
    ASSERT_TRUE(engine.body.isActive);
    ASSERT_TRUE(parent->isActive);
    ASSERT_FALSE(parked->isActive);
    ASSERT_TRUE(parked->pendingStratumActivation);

    const std::vector<gl::Memory*> bodies = { &engine.body, parent, parked, parkedLater, zeroBlock };
    engine.stratumLevels = { 1, 2, 3 };
    engine.activeStratumIndex = 0;
    engine.burstsSinceStratumProgress = 0;
    engine.stratumLastTheoremCount = 0;
    engine.lastSweptCount = 1;

    // Warm-up, compressor, and incubator modes never advance strata.
    engine.warmUpPhase = true;
    ASSERT_FALSE(engine.maybeAdvanceStratum(bodies, 0));
    engine.warmUpPhase = false;
    engine.parameters.compressor_mode = true;
    ASSERT_FALSE(engine.maybeAdvanceStratum(bodies, 1));
    engine.parameters.compressor_mode = false;
    engine.parameters.incubator_mode = true;
    ASSERT_FALSE(engine.maybeAdvanceStratum(bodies, 1));
    engine.parameters.incubator_mode = false;

    // Open goal blocks advancement until quiet threshold or quiescence.
    parent->primedForContradiction = true;
    for (int i = 0; i < engine.kStratumQuietBursts - 1; ++i) {
        ASSERT_FALSE(engine.maybeAdvanceStratum(bodies, 2 + i));
    }
    // Theorem progress resets the quiet counter.
    engine.globalTheoremList.emplace_back("t1", "direct", "", "");
    ASSERT_FALSE(engine.maybeAdvanceStratum(bodies, 10));
    ASSERT_EQ(engine.burstsSinceStratumProgress, 0);

    // Quiescence advances immediately and wakes only stratum 2, never zeroBlock.
    engine.lastSweptCount = 0;
    engine.proofBurstNumber = 11;
    ASSERT_TRUE(engine.maybeAdvanceStratum(bodies, 11));
    ASSERT_EQ(engine.activeStratumIndex, std::size_t(1));
    ASSERT_TRUE(parked->isActive);
    ASSERT_FALSE(parked->pendingStratumActivation);
    ASSERT_TRUE(parked->hasWork);
    ASSERT_EQ(parked->stratumActivationBurst, 11);
    ASSERT_FALSE(parkedLater->isActive);
    ASSERT_TRUE(parkedLater->pendingStratumActivation);
    ASSERT_FALSE(zeroBlock->isActive);
    ASSERT_FALSE(zeroBlock->pendingStratumActivation);

    // Closed frontier wakes stratum 3 on the next call.
    parent->primedForContradiction = false;
    engine.lastSweptCount = 1;
    engine.proofBurstNumber = 12;
    ASSERT_TRUE(engine.maybeAdvanceStratum(bodies, 12));
    ASSERT_EQ(engine.activeStratumIndex, std::size_t(2));
    ASSERT_TRUE(parkedLater->isActive);
    ASSERT_FALSE(parkedLater->pendingStratumActivation);
    ASSERT_EQ(parkedLater->stratumActivationBurst, 12);

    // Already at the final stratum: no-op.
    ASSERT_FALSE(engine.maybeAdvanceStratum(bodies, 13));

    // Empty retired intermediate stratum is skipped cleanly.
    parked->isActive = false;
    parked->pendingStratumActivation = false;
    parkedLater->isActive = false;
    parkedLater->pendingStratumActivation = true;
    engine.activeStratumIndex = 0;
    ASSERT_TRUE(engine.maybeAdvanceStratum(bodies, 14));
    ASSERT_EQ(engine.activeStratumIndex, std::size_t(2));
    ASSERT_TRUE(parkedLater->isActive);

    // InductionUsefulness measures burst age from stratumActivationBurst.
    parked->usefulnessTest = gl::Memory::UsefulnessTest::Pending;
    parked->usefulnessKinds = gl::InductionUsefulness::kHeadKind;
    parked->usefulnessScopeId = parked->nameMap.encode("main");
    parked->usefulnessHeadId = parked->nameMap.encode("(in2[1,7,2])");
    parked->usefulnessKeyId = parked->nameMap.encode("(in2[1,8,2])");
    parked->usefulnessOpenSlot = 0;
    parked->stratumActivationBurst = 10;
    engine.proofBurstNumber = 10 + gl::InductionUsefulness::kTestBursts;
    engine.inductionUsefulness.settle(*parked);
    ASSERT_TRUE(parked->usefulnessTest == gl::Memory::UsefulnessTest::Pending);
    engine.proofBurstNumber = 10 + gl::InductionUsefulness::kTestBursts + 1;
    engine.inductionUsefulness.settle(*parked);
    ASSERT_TRUE(parked->usefulnessTest == gl::Memory::UsefulnessTest::Done);

    // retireSubsumedCompanion enqueues settlement on a parked goal block and
    // deactivateUnnecessary clears pendingStratumActivation on its twin.
    const std::string conj = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in2[1,7,2])(=[7,1])))";
    gl::Memory* anchor = engine.lbStore.create<gl::Memory>();
    anchor->parentMemory = &engine.body;
    anchor->setExprKey("(AnchorPeano[1,2,3,4,5,6])");
    anchor->isActive = true;
    engine.simpleMapStore.linkChild(&engine.body, anchor->exprKey(), anchor);
    gl::Memory* goal = engine.lbStore.create<gl::Memory>();
    goal->parentMemory = anchor;
    goal->setExprKey("(in2[1,7,2])");
    goal->isActive = false;
    goal->pendingStratumActivation = true;
    goal->hasWork = false;
    engine.simpleMapStore.linkChild(anchor, goal->exprKey(), goal);
    gl::Memory* twin = engine.lbStore.create<gl::Memory>();
    twin->parentMemory = goal;
    twin->setExprKey("__contradiction__(=[7,1])");
    twin->isActive = false;
    twin->pendingStratumActivation = true;
    engine.simpleMapStore.linkChild(goal, twin->exprKey(), twin);

    engine.theoremPublisher.retireSubsumedCompanion(conj);
    ASSERT_EQ(goal->pendingDisprovedGoals.count(), 1);
    ASSERT_TRUE(goal->hasWork);
    ASSERT_FALSE(twin->pendingStratumActivation);
    ASSERT_FALSE(twin->isActive);

    engine.lbStore.destroy(twin);
    engine.lbStore.destroy(goal);
    engine.lbStore.destroy(anchor);
    engine.lbStore.destroy(zeroBlock);
    engine.lbStore.destroy(parkedLater);
    engine.lbStore.destroy(parked);
    engine.lbStore.destroy(parent);
}

TEST(scheduler_components, stratified_activation_budget_and_retirement_paths) {
    // 1. prepareBatch skips stratification when burst budget < strata * kMinBurstsPerStratum
    //    and stratifies when budget meets the threshold.
    auto configureTwoStrata = [](gl::tests::ProverFixture& engine) {
        auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(engine.definitions);
        auto& configs = gl::CompiledDefinitionFixture::coreExpressionMap(engine.definitions);
        auto& configured = gl::CompiledDefinitionFixture::expressionsFromConfig(engine.definitions);
        compiled["testLeaf"] = gl::LogicalEntity("and", { "(=[u_1,u_2])" }, "(testLeaf[u_1,u_2])", 2);
        compiled["testOuter"] = gl::LogicalEntity("and", { "(testLeaf[u_1,u_2])" }, "(testOuter[u_1,u_2])", 2);
        configured.insert("testLeaf");
        configured.insert("testOuter");
        ce::CoreExpressionConfig cfg{};
        cfg.arity = 2;
        cfg.signature = "(testLeaf[1,2])";
        cfg.definition = cfg.signature;
        cfg.definitionSets = { { "1", { "(1)", true } }, { "2", { "(1)", true } } };
        cfg.inputArgs = { "1" };
        cfg.outputArgs = { "2" };
        cfg.inputIndices = { 0 };
        cfg.outputIndices = { 1 };
        cfg.symmetric = false;
        cfg.typedThroughElements = false;
        configs["testLeaf"] = cfg;
        cfg.signature = "(testOuter[1,2])";
        cfg.definition = cfg.signature;
        configs["testOuter"] = cfg;
        engine.integrationRuleCompiler.compileIntegrationImplications("testLeaf");
        engine.integrationRuleCompiler.compileIntegrationImplications("testOuter");
        engine.definitions.markStaticImageDirty();
        engine.definitions.syncStaticImage();
    };
    const std::string conjStratum1 =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(testLeaf[7,8])))";
    const std::string conjStratum2 =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](testLeaf[7,8])(testOuter[7,8])))";

    const gl::ProofGridBuilder::StratificationPolicy smallGridPolicy{ 1, 2, 1 };
    {
        // Production default suitability gate skips tiny 2-conjecture grids without altering I-161 mail policy.
        gl::tests::ProverFixture engineDefaultSkip(std::string("Peano"));
        configureTwoStrata(engineDefaultSkip);
        std::vector<std::string> conjs = { conjStratum1, conjStratum2 };
        std::unordered_map<std::string, std::string> rawToCompiled;
        std::vector<uint16_t> levels;
        engineDefaultSkip.proofGridBuilder.prepareBatch(
            conjs, rawToCompiled, engineDefaultSkip.orTheoremBuilder, engineDefaultSkip.globalDependencies,
            engineDefaultSkip.blockMailProcessor, engineDefaultSkip.dormantLogicBlocksAtGridBuild,
            engineDefaultSkip.rollingMailHistoryEnabled, levels, 64);
        ASSERT_TRUE(levels.empty());
        ASSERT_EQ(engineDefaultSkip.rollingMailHistoryEnabled,
            engineDefaultSkip.dormantLogicBlocksAtGridBuild == 0);
        for (const gl::Memory* lb : engineDefaultSkip.permanentBodies) {
            ASSERT_FALSE(lb->pendingStratumActivation);
        }
        engineDefaultSkip.proofGridBuilder.destroyGrid();
    }
    {
        gl::tests::ProverFixture engineSkip(std::string("Peano"));
        configureTwoStrata(engineSkip);
        std::vector<std::string> conjs = { conjStratum1, conjStratum2 };
        std::unordered_map<std::string, std::string> rawToCompiled;
        std::vector<uint16_t> levels;
        engineSkip.proofGridBuilder.prepareBatch(
            conjs, rawToCompiled, engineSkip.orTheoremBuilder, engineSkip.globalDependencies,
            engineSkip.blockMailProcessor, engineSkip.dormantLogicBlocksAtGridBuild,
            engineSkip.rollingMailHistoryEnabled, levels, 20,
            /*enableStratification=*/true, /*parkImmediately=*/true, smallGridPolicy);
        ASSERT_TRUE(levels.empty());
        for (const gl::Memory* lb : engineSkip.permanentBodies) {
            ASSERT_FALSE(lb->pendingStratumActivation);
        }
        engineSkip.proofGridBuilder.destroyGrid();
    }
    {
        gl::tests::ProverFixture engineStrat(std::string("Peano"));
        configureTwoStrata(engineStrat);
        std::vector<std::string> conjs = { conjStratum1, conjStratum2 };
        std::unordered_map<std::string, std::string> rawToCompiled;
        std::vector<uint16_t> levels;
        engineStrat.proofGridBuilder.prepareBatch(
            conjs, rawToCompiled, engineStrat.orTheoremBuilder, engineStrat.globalDependencies,
            engineStrat.blockMailProcessor, engineStrat.dormantLogicBlocksAtGridBuild,
            engineStrat.rollingMailHistoryEnabled, levels, 64,
            /*enableStratification=*/true, /*parkImmediately=*/true, smallGridPolicy);
        ASSERT_EQ(levels.size(), std::size_t(2));
        ASSERT_EQ(levels[0], uint16_t(1));
        ASSERT_EQ(levels[1], uint16_t(2));
        bool sawParked = false;
        for (const gl::Memory* lb : engineStrat.permanentBodies) {
            if (lb->pendingStratumActivation) {
                ASSERT_FALSE(lb->isActive);
                sawParked = true;
            }
        }
        ASSERT_TRUE(sawParked);
        engineStrat.proofGridBuilder.destroyGrid();
    }
    {
        gl::tests::ProverFixture engineDisabled(std::string("Peano"));
        configureTwoStrata(engineDisabled);
        std::vector<std::string> conjs = { conjStratum1, conjStratum2 };
        std::unordered_map<std::string, std::string> rawToCompiled;
        std::vector<uint16_t> levels;
        engineDisabled.proofGridBuilder.prepareBatch(
            conjs, rawToCompiled, engineDisabled.orTheoremBuilder, engineDisabled.globalDependencies,
            engineDisabled.blockMailProcessor, engineDisabled.dormantLogicBlocksAtGridBuild,
            engineDisabled.rollingMailHistoryEnabled, levels, 64,
            /*enableStratification=*/false, /*parkImmediately=*/true, smallGridPolicy);
        ASSERT_TRUE(levels.empty());
        for (const gl::Memory* lb : engineDisabled.permanentBodies) {
            ASSERT_FALSE(lb->pendingStratumActivation);
        }
        engineDisabled.proofGridBuilder.destroyGrid();
    }
    {
        gl::tests::ProverFixture engineDelayed(std::string("Peano"));
        configureTwoStrata(engineDelayed);
        std::vector<std::string> conjs = { conjStratum1, conjStratum2 };
        std::unordered_map<std::string, std::string> rawToCompiled;
        std::vector<uint16_t> levels;
        engineDelayed.proofGridBuilder.prepareBatch(
            conjs, rawToCompiled, engineDelayed.orTheoremBuilder, engineDelayed.globalDependencies,
            engineDelayed.blockMailProcessor, engineDelayed.dormantLogicBlocksAtGridBuild,
            engineDelayed.rollingMailHistoryEnabled, levels, 64,
            /*enableStratification=*/true, /*parkImmediately=*/false, smallGridPolicy);
        ASSERT_EQ(levels.size(), std::size_t(2));
        ASSERT_FALSE(engineDelayed.rollingMailHistoryEnabled);
        for (const gl::Memory* lb : engineDelayed.permanentBodies) {
            ASSERT_FALSE(lb->pendingStratumActivation);
        }
        const std::size_t parked = engineDelayed.proofGridBuilder.parkHigherStrata(levels, /*proofBurstNumber=*/2);
        ASSERT_TRUE(parked > 0);
        // Active zero block (inductionSuccessorId != 0) must never be stratum-parked.
        gl::Memory* activeZero = engineDelayed.lbStore.create<gl::Memory>();
        activeZero->parentMemory = &engineDelayed.body;
        activeZero->setExprKey("(=[s(rec0),zero])_induction_rec0_");
        activeZero->isActive = true;
        activeZero->activationStratum = levels.back();
        activeZero->inductionSuccessorId = activeZero->nameMap.encode(gl::StrSpan("s", 1));
        engineDelayed.permanentBodies.push_back(activeZero);
        const std::size_t parkedWithZero = engineDelayed.proofGridBuilder.parkHigherStrata(levels, /*proofBurstNumber=*/2);
        ASSERT_EQ(parkedWithZero, std::size_t(0));
        ASSERT_TRUE(activeZero->isActive);
        ASSERT_FALSE(activeZero->pendingStratumActivation);
        engineDelayed.permanentBodies.pop_back();
        gl::Memory* sampleParked = nullptr;
        for (gl::Memory* lb : engineDelayed.permanentBodies) {
            if (lb->pendingStratumActivation) {
                ASSERT_FALSE(lb->isActive);
                ASSERT_EQ(lb->stratumActivationBurst, 2);
                sampleParked = lb;
            }
        }
        ASSERT_TRUE(sampleParked != nullptr);
        engineDelayed.stratumLevels = levels;
        engineDelayed.activeStratumIndex = 0;
        engineDelayed.lastSweptCount = 0;
        engineDelayed.warmUpPhase = false;
        engineDelayed.proofBurstNumber = 10;
        ASSERT_TRUE(engineDelayed.maybeAdvanceStratum(engineDelayed.permanentBodies, 9, 50));
        ASSERT_TRUE(sampleParked->isActive);
        ASSERT_FALSE(sampleParked->pendingStratumActivation);
        // Parked from burst 2 to burst 10 -> 8 bursts spent parked, so burst 11 has active age 3.
        ASSERT_EQ(sampleParked->stratumActivationBurst, 8);
        engineDelayed.proofGridBuilder.destroyGrid();
    }

    // 2. maybeAdvanceStratum "budget" trigger and deactivation clearing of pendingStratumActivation.
    gl::tests::ProverFixture engine(std::string("Peano"));
    gl::Memory* anchor = engine.lbStore.create<gl::Memory>();
    anchor->parentMemory = &engine.body;
    anchor->setExprKey("(AnchorPeano[1,2,3,4,5,6])");
    anchor->isActive = true;
    anchor->activationStratum = 0;
    engine.simpleMapStore.linkChild(&engine.body, anchor->exprKey(), anchor);

    gl::Memory* goal = engine.lbStore.create<gl::Memory>();
    goal->parentMemory = anchor;
    goal->setExprKey("(in2[7,8,3])");
    goal->isActive = true;
    goal->primedForContradiction = true;
    goal->activationStratum = 0;
    engine.simpleMapStore.linkChild(anchor, goal->exprKey(), goal);

    gl::Memory* s1 = engine.lbStore.create<gl::Memory>();
    s1->parentMemory = goal;
    s1->setExprKey("(budget_s1)");
    s1->isActive = false;
    s1->pendingStratumActivation = true;
    s1->activationStratum = 1;
    engine.simpleMapStore.linkChild(goal, s1->exprKey(), s1);

    gl::Memory* s2 = engine.lbStore.create<gl::Memory>();
    s2->parentMemory = goal;
    s2->setExprKey("(budget_s2)");
    s2->isActive = false;
    s2->pendingStratumActivation = true;
    s2->activationStratum = 2;
    engine.simpleMapStore.linkChild(goal, s2->exprKey(), s2);

    const std::vector<gl::Memory*> bodies = { &engine.body, anchor, goal, s1, s2 };
    engine.stratumLevels = { 0, 1, 2 };
    engine.activeStratumIndex = 0;
    engine.burstsSinceStratumProgress = 0;
    engine.stratumLastTheoremCount = 0;
    engine.lastSweptCount = 1;
    engine.warmUpPhase = false;

    // 3 strata -> threshold at stratum 0 is kFinalStratumReserveBursts (50) + kStratumQuietBursts (5) = 55.
    ASSERT_FALSE(engine.maybeAdvanceStratum(bodies, 0, 56));
    ASSERT_EQ(engine.activeStratumIndex, std::size_t(0));
    ASSERT_TRUE(engine.maybeAdvanceStratum(bodies, 1, 55));
    ASSERT_EQ(engine.activeStratumIndex, std::size_t(1));
    ASSERT_TRUE(s1->isActive);
    ASSERT_FALSE(s1->pendingStratumActivation);
    ASSERT_FALSE(s2->isActive);
    ASSERT_TRUE(s2->pendingStratumActivation);

    // Threshold at stratum 1 (final remaining stratum) is kFinalStratumReserveBursts (50).
    ASSERT_FALSE(engine.maybeAdvanceStratum(bodies, 2, 51));
    ASSERT_EQ(engine.activeStratumIndex, std::size_t(1));
    ASSERT_TRUE(engine.maybeAdvanceStratum(bodies, 3, 50));
    ASSERT_EQ(engine.activeStratumIndex, std::size_t(2));
    ASSERT_TRUE(s2->isActive);
    ASSERT_FALSE(s2->pendingStratumActivation);

    // drainPendingTwinDeactivations clears pendingStratumActivation on a parked twin.
    gl::Memory* parkedTwin = engine.lbStore.create<gl::Memory>();
    parkedTwin->parentMemory = goal;
    parkedTwin->setExprKey("__contradiction__!(in2[7,8,3])");
    parkedTwin->isActive = false;
    parkedTwin->pendingStratumActivation = true;
    parkedTwin->contradictionTheoremId = 7;
    engine.simpleMapStore.linkChild(goal, parkedTwin->exprKey(), parkedTwin);
    gl::tests::ScopeLifecycleFixture::stageTwinDeactivation(engine.scopeLifecycle, parkedTwin);
    engine.scopeLifecycle.drainPendingTwinDeactivations();
    ASSERT_FALSE(parkedTwin->isActive);
    ASSERT_FALSE(parkedTwin->pendingStratumActivation);
    ASSERT_EQ(parkedTwin->contradictionTheoremId, 0);

    // deactivateDescendantsOf clears pendingStratumActivation and stepReductioAuxyIndex on descendants.
    gl::Memory* subRoot = engine.lbStore.create<gl::Memory>();
    subRoot->parentMemory = goal;
    subRoot->setExprKey("(sub_root)");
    subRoot->isActive = false;
    engine.simpleMapStore.linkChild(goal, subRoot->exprKey(), subRoot);
    gl::Memory* subChild = engine.lbStore.create<gl::Memory>();
    subChild->parentMemory = subRoot;
    subChild->setExprKey("(sub_child)");
    subChild->isActive = false;
    subChild->pendingStratumActivation = true;
    subChild->contradictionTheoremId = 9;
    subChild->stepReductioAuxyIndex = 4;
    engine.simpleMapStore.linkChild(subRoot, subChild->exprKey(), subChild);
    gl::tests::ScopeLifecycleFixture::deactivateDescendantsOf(engine.scopeLifecycle, subRoot);
    ASSERT_FALSE(subChild->isActive);
    ASSERT_FALSE(subChild->pendingStratumActivation);
    ASSERT_EQ(subChild->contradictionTheoremId, 0);
    ASSERT_EQ(subChild->stepReductioAuxyIndex, -1);

    // retireStepWinSiblings clears pendingStratumActivation on both a parked twin and its child.
    gl::Memory* winTwin = engine.lbStore.create<gl::Memory>();
    winTwin->parentMemory = goal;
    winTwin->setExprKey("__contradiction__(=[7,8])");
    winTwin->isActive = false;
    winTwin->pendingStratumActivation = true;
    winTwin->contradictionTheoremId = 11;
    winTwin->stepReductioAuxyIndex = 5;
    engine.simpleMapStore.linkChild(goal, winTwin->exprKey(), winTwin);
    gl::Memory* winTwinChild = engine.lbStore.create<gl::Memory>();
    winTwinChild->parentMemory = winTwin;
    winTwinChild->setExprKey("(win_twin_child)");
    winTwinChild->isActive = false;
    winTwinChild->pendingStratumActivation = true;
    winTwinChild->contradictionTheoremId = 12;
    winTwinChild->stepReductioAuxyIndex = 6;
    engine.simpleMapStore.linkChild(winTwin, winTwinChild->exprKey(), winTwinChild);

    gl::StepWinRecord win{};
    win.goalBlock = goal;
    win.head = "(=[7,8])";
    win.originalIndex = 1;
    const int off = gl::tests::ScopeLifecycleFixture::retireStepWinSiblings(
        engine.scopeLifecycle, "(step_win_conj)", win);
    ASSERT_EQ(off, 0);
    ASSERT_FALSE(winTwin->pendingStratumActivation);
    ASSERT_EQ(winTwin->contradictionTheoremId, 0);
    ASSERT_EQ(winTwin->stepReductioAuxyIndex, -1);
    ASSERT_FALSE(winTwinChild->pendingStratumActivation);
    ASSERT_EQ(winTwinChild->contradictionTheoremId, 0);
    ASSERT_EQ(winTwinChild->stepReductioAuxyIndex, -1);

    engine.lbStore.destroy(winTwinChild);
    engine.lbStore.destroy(winTwin);
    engine.lbStore.destroy(subChild);
    engine.lbStore.destroy(subRoot);
    engine.lbStore.destroy(parkedTwin);
    engine.lbStore.destroy(s2);
    engine.lbStore.destroy(s1);
    engine.lbStore.destroy(goal);
    engine.lbStore.destroy(anchor);
}

// The default thresholds of production batches are the three named constants.
TEST(scheduler_components, production_stratification_policy_is_the_named_thresholds) {
    constexpr gl::ProofGridBuilder::StratificationPolicy policy =
        gl::ProofGridBuilder::productionStratificationPolicy();
    ASSERT_TRUE(policy.minStratifiedBlocks == gl::ProofGridBuilder::kMinStratifiedBlocks);
    ASSERT_TRUE(policy.minEffectiveStrata == gl::ProofGridBuilder::kMinEffectiveStrata);
    ASSERT_TRUE(policy.minStratumBlocks == gl::ProofGridBuilder::kMinStratumBlocks);
}

TEST(scheduler_components, stratification_suitability_and_coalescing) {
    auto expandHistogram = [](std::initializer_list<std::pair<uint16_t, std::size_t>> buckets) {
        std::vector<uint16_t> strata;
        for (const auto& entry : buckets) {
            strata.insert(strata.end(), entry.second, entry.first);
        }
        return strata;
    };

    std::vector<uint16_t> levels;

    // 1. Empty and single-stratum grids are trivial.
    {
        const auto sEmpty = gl::ProofGridBuilder::selectStratificationLevels({}, 500, levels);
        ASSERT_TRUE(sEmpty.decision == gl::ProofGridBuilder::StratificationDecision::Trivial);
        ASSERT_EQ(sEmpty.totalBlocks, std::size_t(0));
        ASSERT_TRUE(levels.empty());

        const auto single = expandHistogram({ { 2, 300 } });
        const auto sSingle = gl::ProofGridBuilder::selectStratificationLevels(single, 500, levels);
        ASSERT_TRUE(sSingle.decision == gl::ProofGridBuilder::StratificationDecision::Trivial);
        ASSERT_EQ(sSingle.rawStrata, std::size_t(1));
        ASSERT_TRUE(levels.empty());
    }

    // 2. Small grids (< 256 active blocks) skip stratification (HWD1 and FTAD shapes).
    {
        const auto hwd1Shape = expandHistogram({ {1,25}, {2,23}, {3,45}, {4,18}, {5,16}, {6,13} });
        const auto sSmall = gl::ProofGridBuilder::selectStratificationLevels(hwd1Shape, 500, levels);
        ASSERT_TRUE(sSmall.decision == gl::ProofGridBuilder::StratificationDecision::SkippedSmallGrid);
        ASSERT_EQ(sSmall.totalBlocks, std::size_t(140));
        ASSERT_EQ(sSmall.coalescedWaves, std::size_t(5));
        ASSERT_TRUE(levels.empty());

        const auto ftadShape = expandHistogram({ {1,17}, {2,13} });
        const auto sFtad = gl::ProofGridBuilder::selectStratificationLevels(ftadShape, 500, levels);
        ASSERT_TRUE(sFtad.decision == gl::ProofGridBuilder::StratificationDecision::SkippedSmallGrid);
        ASSERT_EQ(sFtad.coalescedWaves, std::size_t(1));
        ASSERT_TRUE(levels.empty());
    }

    // 3. Large but skewed grids (giant-bucket FTA2, ENT2, HWD2 shapes) skip with low effective strata.
    {
        const auto fta2Shape = expandHistogram({ {0,6}, {1,198}, {2,40}, {3,30} });
        const auto sFta2 = gl::ProofGridBuilder::selectStratificationLevels(fta2Shape, 500, levels);
        ASSERT_TRUE(sFta2.decision == gl::ProofGridBuilder::StratificationDecision::SkippedLowBalance);
        ASSERT_EQ(sFta2.coalescedWaves, std::size_t(3));
        ASSERT_TRUE(levels.empty());

        const auto ent2Shape = expandHistogram({ {0,6}, {1,56}, {2,13}, {3,16}, {4,28}, {5,154}, {6,8} });
        const auto sEnt2 = gl::ProofGridBuilder::selectStratificationLevels(ent2Shape, 500, levels);
        ASSERT_TRUE(sEnt2.decision == gl::ProofGridBuilder::StratificationDecision::SkippedLowBalance);
        ASSERT_EQ(sEnt2.coalescedWaves, std::size_t(4));
        ASSERT_TRUE(levels.empty());

        const auto hwd2Shape = expandHistogram({ {0,7}, {1,50}, {2,68}, {3,31}, {4,45}, {5,37}, {6,224} });
        const auto sHwd2 = gl::ProofGridBuilder::selectStratificationLevels(hwd2Shape, 500, levels);
        ASSERT_TRUE(sHwd2.decision == gl::ProofGridBuilder::StratificationDecision::SkippedLowBalance);
        ASSERT_EQ(sHwd2.coalescedWaves, std::size_t(6));
        ASSERT_TRUE(levels.empty());
    }

    // 4. Exact integer boundary on effective stratum count (total^2 / sumSq >= 6).
    {
        const auto exactSix = expandHistogram({ {0,43}, {1,43}, {2,43}, {3,43}, {4,43}, {5,43} });
        const auto sExact = gl::ProofGridBuilder::selectStratificationLevels(exactSix, 500, levels);
        ASSERT_TRUE(sExact.decision == gl::ProofGridBuilder::StratificationDecision::Selected);
        ASSERT_EQ(levels.size(), std::size_t(6));

        const auto justUnderSix = expandHistogram({ {0,44}, {1,43}, {2,43}, {3,43}, {4,43}, {5,42} });
        const auto sUnder = gl::ProofGridBuilder::selectStratificationLevels(justUnderSix, 500, levels);
        ASSERT_TRUE(sUnder.decision == gl::ProofGridBuilder::StratificationDecision::SkippedLowBalance);
        ASSERT_TRUE(levels.empty());
    }

    // 5. Balanced deep ladder (HWD3 shape): stratum 0 coalesces into stratum 1; budget checked against coalesced waves.
    {
        const auto hwd3Shape = expandHistogram({
            {0,6}, {1,45}, {2,83}, {3,38}, {4,108}, {5,26},
            {6,37}, {7,28}, {8,46}, {9,45}, {10,45}, {11,34}
        });
        const auto sBudgetSkip = gl::ProofGridBuilder::selectStratificationLevels(
            hwd3Shape, 11 * gl::ProofGridBuilder::kMinBurstsPerStratum - 1, levels);
        ASSERT_TRUE(sBudgetSkip.decision == gl::ProofGridBuilder::StratificationDecision::SkippedBudget);
        ASSERT_EQ(sBudgetSkip.rawStrata, std::size_t(12));
        ASSERT_EQ(sBudgetSkip.coalescedWaves, std::size_t(11));
        ASSERT_EQ(sBudgetSkip.requiredBursts, int64_t(11 * gl::ProofGridBuilder::kMinBurstsPerStratum));
        ASSERT_TRUE(levels.empty());

        const auto sSelected = gl::ProofGridBuilder::selectStratificationLevels(
            hwd3Shape, 11 * gl::ProofGridBuilder::kMinBurstsPerStratum, levels);
        ASSERT_TRUE(sSelected.decision == gl::ProofGridBuilder::StratificationDecision::Selected);
        ASSERT_EQ(levels.size(), std::size_t(11));
        ASSERT_EQ(levels.front(), uint16_t(1));
        ASSERT_EQ(levels.back(), uint16_t(11));
    }

    // 6. Middle and trailing undersized strata coalesce cleanly and cover the maximum stratum.
    {
        const auto coalescedShape = expandHistogram({
            {0,45}, {1,45}, {2,5}, {3,6}, {4,5}, {5,45}, {6,45}, {7,45}, {8,45}, {9,7}
        });
        const auto sCoalesced = gl::ProofGridBuilder::selectStratificationLevels(coalescedShape, 500, levels);
        ASSERT_TRUE(sCoalesced.decision == gl::ProofGridBuilder::StratificationDecision::Selected);
        const std::vector<uint16_t> expected = { 0, 1, 4, 5, 6, 7, 9 };
        ASSERT_TRUE(levels == expected);
    }

    // 7. Edge branches: total below minStratumBlocks (waves.empty() remainder),
    //    coalesced waves < 2 on a large grid, exact minStratifiedBlocks boundary (255 vs 256),
    //    unsorted input invariance, and clearing pre-populated output on skip/trivial.
    {
        levels = { 99, 100 };
        const auto sClearTrivial = gl::ProofGridBuilder::selectStratificationLevels({}, 500, levels);
        ASSERT_TRUE(sClearTrivial.decision == gl::ProofGridBuilder::StratificationDecision::Trivial);
        ASSERT_TRUE(levels.empty());

        levels = { 7, 8 };
        const auto tinyMulti = expandHistogram({ {0,5}, {1,6} });
        const auto sTiny = gl::ProofGridBuilder::selectStratificationLevels(tinyMulti, 500, levels);
        ASSERT_TRUE(sTiny.decision == gl::ProofGridBuilder::StratificationDecision::SkippedSmallGrid);
        ASSERT_EQ(sTiny.rawStrata, std::size_t(2));
        ASSERT_EQ(sTiny.coalescedWaves, std::size_t(1));
        ASSERT_EQ(sTiny.sumSquaredWaveSizes, uint64_t(121));
        ASSERT_TRUE(levels.empty());

        const auto collapseToOne = expandHistogram({ {0,10}, {1,250} });
        const auto sOneWave = gl::ProofGridBuilder::selectStratificationLevels(collapseToOne, 500, levels);
        ASSERT_TRUE(sOneWave.decision == gl::ProofGridBuilder::StratificationDecision::SkippedLowBalance);
        ASSERT_EQ(sOneWave.totalBlocks, std::size_t(260));
        ASSERT_EQ(sOneWave.rawStrata, std::size_t(2));
        ASSERT_EQ(sOneWave.coalescedWaves, std::size_t(1));
        ASSERT_TRUE(levels.empty());

        const auto under256 = expandHistogram({ {0,32}, {1,32}, {2,32}, {3,32}, {4,32}, {5,32}, {6,32}, {7,31} });
        const auto s255 = gl::ProofGridBuilder::selectStratificationLevels(under256, 500, levels);
        ASSERT_TRUE(s255.decision == gl::ProofGridBuilder::StratificationDecision::SkippedSmallGrid);
        ASSERT_EQ(s255.totalBlocks, std::size_t(255));
        ASSERT_TRUE(levels.empty());

        std::vector<uint16_t> exact256 = expandHistogram({ {0,32}, {1,32}, {2,32}, {3,32}, {4,32}, {5,32}, {6,32}, {7,32} });
        std::reverse(exact256.begin(), exact256.end());
        const auto s256 = gl::ProofGridBuilder::selectStratificationLevels(exact256, 500, levels);
        ASSERT_TRUE(s256.decision == gl::ProofGridBuilder::StratificationDecision::Selected);
        ASSERT_EQ(s256.totalBlocks, std::size_t(256));
        const std::vector<uint16_t> expected256 = { 0, 1, 2, 3, 4, 5, 6, 7 };
        ASSERT_TRUE(levels == expected256);
    }
}
