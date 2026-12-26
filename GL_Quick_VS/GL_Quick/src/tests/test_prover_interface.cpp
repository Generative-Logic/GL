/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include <climits>
#include "../infra/history_mode.hpp"
#include "../memory_infra/lb_deload.hpp"
#include "../memory_infra/ram_budget.hpp"
#include "../memory_infra/rule_index_staging.hpp"
#include "../memory_infra/steward.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {
template<class T, class = void> struct HasPublicBody : std::false_type {};
template<class T> struct HasPublicBody<T, std::void_t<decltype(std::declval<T&>().body)>> : std::true_type {};
template<class T, class = void> struct HasPublicParameters : std::false_type {};
template<class T> struct HasPublicParameters<T, std::void_t<decltype(std::declval<T&>().parameters)>> : std::true_type {};
template<class T, class = void> struct HasPublicDefinitions : std::false_type {};
template<class T> struct HasPublicDefinitions<T, std::void_t<decltype(std::declval<T&>().definitions)>> : std::true_type {};
static_assert(!HasPublicBody<gl::Prover>::value);
static_assert(!HasPublicParameters<gl::Prover>::value);
static_assert(!HasPublicDefinitions<gl::Prover>::value);
static_assert(HasPublicBody<gl::tests::ProverFixture>::value);
static_assert(std::is_same_v<decltype(std::declval<const gl::Prover&>().configuration()), const gl::ProverParameters&>);
}

TEST(prover_interface, operation_views_keep_the_original_owners) {
    gl::tests::ProverFixture fixture("Peano");
    gl::Prover& prover = fixture;
    ASSERT_TRUE(&prover.compilationFiles() == &fixture.compilationPersistence);
    ASSERT_TRUE(&prover.compiledNames() == &fixture.compilationReuse);
    ASSERT_TRUE(&prover.expressionExpansion() == &fixture.definitionExpansion);
    ASSERT_TRUE(&prover.compiler() == &fixture.structuralCompiler);
    ASSERT_TRUE(&prover.results() == &fixture.theoremPublisher);
    ASSERT_TRUE(&prover.orConstruction() == &fixture.orTheoremBuilder);
    ASSERT_TRUE(&prover.gridOperations() == &fixture.proofGridBuilder);
    ASSERT_TRUE(&prover.proofWriter() == &fixture.proofGraphWriter);
    ASSERT_TRUE(&prover.definitionRegistry() == &fixture.definitions);
    ASSERT_TRUE(&prover.types() == &fixture.scopeTypes);
    ASSERT_TRUE(&prover.hashRules() == &fixture.hashRuleInstaller);
    ASSERT_TRUE(&prover.statements() == &fixture.statementMemory);
    ASSERT_TRUE(&prover.configuration() == &fixture.parameters);
    prover.setCompressionMode(true);
    ASSERT_TRUE(prover.configuration().compressor_mode);
    ASSERT_TRUE(prover.configuration().ban_disintegration);
    prover.setCompressionMode(false);
    ASSERT_FALSE(prover.configuration().compressor_mode);
    ASSERT_FALSE(prover.configuration().ban_disintegration);
    // The compressor keeps its own history: entering turns history on for a
    // batch configured without it, leaving restores the batch's value.
    fixture.parameters.trackHistory = false;
    gl::history_mode::setEnabled(false);
    prover.setCompressionMode(true);
    ASSERT_TRUE(prover.configuration().trackHistory);
    ASSERT_TRUE(gl::history_mode::enabled());
    prover.setCompressionMode(false);
    ASSERT_FALSE(prover.configuration().trackHistory);
    ASSERT_FALSE(gl::history_mode::enabled());
    fixture.parameters.trackHistory = true;
    gl::history_mode::setEnabled(true);
    prover.setCompressionMode(true);
    ASSERT_TRUE(prover.configuration().trackHistory);
    prover.setCompressionMode(false);
    ASSERT_TRUE(prover.configuration().trackHistory);
    ASSERT_TRUE(gl::history_mode::enabled());
    const auto directory = std::filesystem::path(".debug") / "interface_filter";
    prover.setFilteredConjecturesDirectory(directory);
    ASSERT_TRUE(fixture.filteredConjecturesDirectory == directory);
    const std::vector<std::string> survivors = {"(a)", "(b)"};
    prover.setCompressionSurvivors(survivors);
    ASSERT_TRUE(prover.compressionSurvivors() == survivors);
    prover.setCompressionSurvivors({});
    ASSERT_TRUE(prover.compressionSurvivors().empty());
    ASSERT_TRUE(&prover.precompiledExternals() == &fixture.precompiledExternalsExport);
    gl::Memory* block = prover.createCompressionBlock();
    ASSERT_TRUE(block != &fixture.body);
    prover.destroyCompressionBlock(block);
    const auto usage = prover.mailUsage();
    ASSERT_EQ(usage.mailLogBlocks, fixture.mailArena.blocksHeld());
    ASSERT_EQ(usage.routingPeak, fixture.peakRoutingMailInBlocks.load(std::memory_order_relaxed));
    ASSERT_EQ(usage.deloadableMailOutPeakBytes, fixture.peakDeloadableMailOutBytes);
    ASSERT_EQ(usage.routingInFlight, fixture.routingMailInBlocksInFlight.load(std::memory_order_relaxed));
    ASSERT_EQ(usage.dormantBlocks, fixture.dormantLogicBlocksAtGridBuild);
    ASSERT_EQ(usage.rollingHistory, fixture.rollingMailHistoryEnabled);
    ASSERT_EQ(usage.committedHistoryBytes, fixture.mailLog.totalCommittedHistoryBytes);
    ASSERT_EQ(usage.retainedHistoryPeakBytes, fixture.mailLog.peakRetainedHistoryBytes);
}

// The counterexample filter reads the batch's mirror pairs from its filter
// artifact directory, where it also writes filtered_conjectures.txt: the
// run's main theorem folder below its output root is that directory, where a replay
// keeps the captured or prepared pairs, so a pair written only there is loaded.
TEST(prover_interface, ce_filter_reads_mirror_pairs_from_filter_directory) {
    gl::tests::ProverFixture fixture("Peano");
    gl::Prover& prover = fixture;
    fixture.parameters.skip_ce_filter = false;
    fixture.parameters.mirror_refutation = true;
    const auto directory = std::filesystem::path(".debug") / "interface_mirror_pairs";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    {
        std::ofstream out(directory / "mirror_pairs.txt", std::ios::binary);
        ASSERT_TRUE(out.is_open());
        out << "(srcA)\t(mirA)\n";
    }
    prover.setFilteredConjecturesDirectory(directory);
    const std::vector<std::string> survivors = prover.runCeFilterOnly({}, {}, {}, {});
    ASSERT_TRUE(survivors.empty());
    ASSERT_EQ(fixture.mirrorPartnerMap.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(fixture.mirrorPartnerMap.at("(srcA)")[0], std::string("(mirA)"));
    ASSERT_EQ(fixture.mirrorPartnerMap.at("(mirA)")[0], std::string("(srcA)"));
    ASSERT_TRUE(std::filesystem::exists(directory / "filtered_conjectures.txt"));
    std::filesystem::remove_all(directory);
}

TEST(prover_interface, result_operations_preserve_postprocessing_policy) {
    gl::tests::ProverFixture fixture("Peano");
    gl::Prover& prover = fixture;
    fixture.globalTheoremList = {
        {"(tier)", "proved not broadcast", "", ""},
        {"(merge)", "single_chapter_proof", "", ""},
        {"(drop)", "single_chapter_proof", "", ""},
        {"(keep)", "single_chapter_proof", "", ""}};
    auto& results = prover.results();
    results.sortPublished();
    ASSERT_TRUE(&results.sortedForProofGraph() == &results.published());
    ASSERT_EQ(std::get<0>(results.published().front()), std::string("(drop)"));
    results.archive(results.published().back());
    ASSERT_EQ(results.archived().size(), size_t(1));
    ASSERT_EQ(std::get<0>(results.archived().front()), std::string("(tier)"));
    results.archive(results.published().front());
    ASSERT_TRUE(&results.sortedForProofGraph() == &results.archived());
    ASSERT_EQ(results.archived().size(), size_t(2));
    ASSERT_EQ(std::get<0>(results.archived().front()), std::string("(drop)"));
    results.retainCompressionSurvivors({"(keep)"}, {"(merge)"});
    ASSERT_EQ(results.published().size(), size_t(3));
    ASSERT_EQ(std::get<0>(results.published()[0]), std::string("(keep)"));
    ASSERT_EQ(std::get<0>(results.published()[1]), std::string("(merge)"));
    ASSERT_EQ(std::get<0>(results.published()[2]), std::string("(tier)"));
    ASSERT_TRUE(&results.retractions() == &fixture.retractedVacuousTheorems);
}

TEST(prover_interface, compressor_preserves_batch_state_and_releases_deferred_nodes) {
    gl::tests::ProverFixture prover("Peano");
    const auto failure = gl::tests::testEnvironment("GL_TEST_COMPRESSION_LIFECYCLE");
    if (failure) {
        const std::string& mode = *failure;
        if (mode == "leave") prover.setCompressionMode(false);
        else if (mode == "repeat") {
            prover.setCompressionMode(true);
            prover.setCompressionMode(true);
        } else if (mode == "null") prover.destroyCompressionBlock(nullptr);
        else if (mode == "steward") {
            auto* block = prover.createCompressionBlock();
            prover.steward = std::make_unique<gl::MemorySteward>(false);
            prover.destroyCompressionBlock(block);
        }
        ASSERT_TRUE(false);
    }
    for (const bool ban : {false, true}) {
        prover.parameters.ban_disintegration = ban;
        prover.warmUpPhase = true;
        prover.proofBurstNumber = 7;
        prover.setCompressionMode(true);
        ASSERT_TRUE(prover.configuration().ban_disintegration);
        ASSERT_FALSE(prover.warmUpPhase);
        prover.prove(2, {});
        ASSERT_EQ(prover.proofBurstNumber, 7);
        prover.setCompressionMode(false);
        ASSERT_EQ(prover.configuration().ban_disintegration, ban);
        ASSERT_TRUE(prover.warmUpPhase);
        ASSERT_FALSE(prover.configuration().compressor_mode);
        prover.prove(1, {});
        ASSERT_EQ(prover.proofBurstNumber, 8);
    }
    auto* first = prover.createCompressionBlock();
    auto* second = prover.createCompressionBlock();
    prover.pendingDischarge = {first, second};
    prover.destroyCompressionBlock(first);
    ASSERT_EQ(prover.pendingDischarge.size(), size_t(1));
    ASSERT_TRUE(prover.pendingDischarge.front() == second);
    prover.destroyCompressionBlock(second);
    ASSERT_TRUE(prover.pendingDischarge.empty());
    auto* unqueued = prover.createCompressionBlock();
    prover.destroyCompressionBlock(unqueued);
    ASSERT_TRUE(prover.pendingDischarge.empty());
}

TEST(prover_interface, compression_yield_resumes_exact_remaining_iterations) {
    gl::tests::ProverFixture prover("Peano");
    const auto failure = gl::tests::testEnvironment("GL_TEST_COMPRESSION_YIELD");
    if (failure && *failure == "negative") prover.prove(-1, {});
    if (failure && *failure == "offset") prover.prove(1, {}, {}, -1);
    if (failure && *failure == "overflow") prover.prove(1, {}, {}, INT_MAX);
    if (failure && *failure == "auxiliary") {
        prover.setCompressionMode(true);
        prover.prove(1, {}, [] { return true; });
    }
    int checks = 0;
    const auto ready = [&] { return ++checks == 2; };
    prover.proofBurstNumber = 11;
    const auto empty = prover.prove(0, {}, ready);
    ASSERT_EQ(empty.completedIterations, 0);
    ASSERT_FALSE(empty.compressionRequested);
    ASSERT_EQ(checks, 0);
    const auto first = prover.prove(5, {}, ready);
    ASSERT_EQ(first.completedIterations, 2);
    ASSERT_TRUE(first.compressionRequested);
    ASSERT_EQ(prover.proofBurstNumber, 13);
    ASSERT_TRUE(prover.steward == nullptr);
    prover.setCompressionMode(true);
    prover.prove(2, {});
    prover.setCompressionMode(false);
    ASSERT_EQ(prover.proofBurstNumber, 13);
    const auto rest = prover.prove(5 - first.completedIterations, {}, ready, first.completedIterations);
    ASSERT_EQ(rest.completedIterations, 3);
    ASSERT_FALSE(rest.compressionRequested);
    ASSERT_EQ(checks, 5);
    ASSERT_EQ(prover.proofBurstNumber, 16);
    ASSERT_TRUE(prover.steward == nullptr);
    const auto last = prover.prove(1, {}, [] { return true; }, 5);
    ASSERT_EQ(last.completedIterations, 1);
    ASSERT_TRUE(last.compressionRequested);
    ASSERT_EQ(prover.proofBurstNumber, 17);
    ASSERT_TRUE(prover.steward == nullptr);
    const auto status = prover.compressionStatus();
    ASSERT_EQ(status.proofBursts, 17);
    ASSERT_EQ(status.threshold, size_t(0));
    ASSERT_EQ(status.count, 0u);
    ASSERT_EQ(status.seconds, 0.0);
}

TEST(prover_interface, compression_mode_parked_grid_pressure_valve_lifecycle) {
    const std::filesystem::path dir =
        std::filesystem::path(".debug") / "test_prover_parked_valve";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    ASSERT_FALSE(gl::staticMemory().useExtent());
    gl::staticMemory().openExtentFile(dir / "extent.bin", 0);
    ASSERT_TRUE(gl::staticMemory().useExtent());

    struct ExtentCleanup {
        std::filesystem::path dir;
        ~ExtentCleanup() {
            gl::ramBudget().setPressureValve(nullptr, 0);
            gl::staticMemory().closeExtentFile();
            std::error_code rmEc;
            std::filesystem::remove_all(dir, rmEc);
        }
    } extentCleanup{ dir };

    gl::tests::ProverFixture prover("Peano");
    const std::vector<gl::Memory*> originalPermanent = prover.permanentBodies;
    const bool originalAllowSsd = prover.parameters.allow_ssd_deload;
    prover.parameters.allow_ssd_deload = true;

    const auto fillParked = [](gl::Memory& m, const char* key, int count) {
        m.setExprKey(key);
        m.nameMap.encode("main");
        for (int i = 0; i < count; ++i) {
            gl::IntEncodedExpr e{};
            e.nameId = static_cast<int16_t>(i);
            e.originalId = static_cast<int16_t>(i + 1);
            e.validityId = 1;
            e.arity = 1;
            e.maxIteration = -1;
            m.intEncodedStatements.push_back(e);
        }
    };

    // Intern all keys and populate all blocks before tightening gl::ramBudget().
    gl::Memory parkedBefore;
    fillParked(parkedBefore, "(valve_parked_before)", 5000);
    gl::Memory parkedDuring;
    fillParked(parkedDuring, "(valve_parked_during)", 5000);
    gl::Memory parkedAfter;
    fillParked(parkedAfter, "(valve_parked_after)", 5000);
    gl::Memory parkedReinstall;
    fillParked(parkedReinstall, "(valve_parked_reinstall)", 5000);
    gl::Memory parkedDirect;
    fillParked(parkedDirect, "(valve_parked_direct)", 5000);
    gl::Memory parkedLeave;
    fillParked(parkedLeave, "(valve_parked_leave)", 5000);
    gl::Memory parkedNoSsd;
    fillParked(parkedNoSsd, "(valve_parked_no_ssd)", 5000);
    gl::Memory parkedDischarged;
    fillParked(parkedDischarged, "(valve_parked_discharged)", 5000);
    parkedDischarged.dischargedForever = true;
    gl::Memory parkedSplit;
    fillParked(parkedSplit, "(valve_parked_split)", 5000);
    parkedSplit.numberOfParts = 2;

    gl::Memory* compNode = prover.createCompressionBlock();
    compNode->level = 0;
    compNode->isActive = true;
    compNode->hasWork = true;
    compNode->primedForContradiction = true;
    compNode->setExprKey("ValveTestCompNode");
    compNode->nameMap.encode("main");
    for (int i = 0; i < 6000; ++i) {
        compNode->nameMap.encode("(valve_comp_sym_" + std::to_string(i) + ")");
    }
    ASSERT_GE(compNode->lbMemory.manager.blocksHeld(), 2);

    ASSERT_GE(parkedBefore.lbMemory.manager.blocksHeld(),
        gl::steward::kMinEvictBlocks);
    ASSERT_GE(parkedDuring.lbMemory.manager.blocksHeld(),
        gl::steward::kMinEvictBlocks);
    ASSERT_GE(parkedAfter.lbMemory.manager.blocksHeld(),
        gl::steward::kMinEvictBlocks);

    struct BudgetReservationGuard {
        gl::RamBudget& budget;
        int64_t bytes = 0;
        void reserve(int64_t n) {
            ASSERT_EQ(bytes, static_cast<int64_t>(0));
            if (n > 0) {
                ASSERT_TRUE(budget.tryReserve(n, gl::RamBudgetPool::Main));
                bytes = n;
            }
        }
        void releaseAll() {
            if (bytes > 0) {
                budget.release(bytes, gl::RamBudgetPool::Main);
                bytes = 0;
            }
        }
        ~BudgetReservationGuard() { releaseAll(); }
    } guard{ gl::ramBudget() };

    struct ProverRestore {
        gl::tests::ProverFixture& prover;
        const std::vector<gl::Memory*>& originalPermanent;
        bool originalAllowSsd;
        gl::Memory* compNode;
        ~ProverRestore() {
            if (prover.configuration().compressor_mode)
                prover.setCompressionMode(false);
            prover.permanentBodies = originalPermanent;
            prover.parameters.allow_ssd_deload = originalAllowSsd;
            if (compNode != nullptr) {
                prover.destroyCompressionBlock(compNode);
            }
        }
    } restore{ prover, originalPermanent, originalAllowSsd, compNode };

    const int64_t blockBytes =
        static_cast<int64_t>(gl::staticMemory().blockBytes());
    const auto trimAllIdle = [] {
        if (gl::staticMemory().initialized()) gl::staticMemory().trimIdleBlocks();
        if (gl::persistentMemory().initialized()) gl::persistentMemory().trimIdleBlocks();
        if (gl::mailMemory().initialized()) gl::mailMemory().trimIdleBlocks();
        if (gl::lbMemory().initialized()) gl::lbMemory().trimIdleBlocks();
        if (gl::runMemory().initialized()) gl::runMemory().trimIdleBlocks();
    };
    prover.permanentBodies.push_back(&parkedBefore);
    prover.permanentBodies.push_back(&parkedDuring);
    prover.permanentBodies.push_back(&parkedDischarged);
    prover.permanentBodies.push_back(&parkedSplit);

    // 1. Before setCompressionMode(true), no valve is installed.
    trimAllIdle();
    guard.reserve(gl::ramBudget().freeBytes());
    ASSERT_FALSE(gl::ramBudget().relieveBeforeReserve(blockBytes, nullptr));
    ASSERT_TRUE(parkedDuring.lbMemory.manager.resident());
    ASSERT_TRUE(parkedBefore.lbMemory.manager.resident());
    guard.releaseAll();

    // 2. Entering compression mode installs the parked-grid valve and evicts
    //    parkedSplit (last eligible block, including numberOfParts > 1) while
    //    skipping discharged.
    prover.setCompressionMode(true);
    ASSERT_TRUE(prover.steward == nullptr);
    trimAllIdle();
    guard.reserve(gl::ramBudget().freeBytes());
    ASSERT_TRUE(gl::ramBudget().relieveBeforeReserve(blockBytes, nullptr));
    ASSERT_FALSE(parkedSplit.lbMemory.manager.resident());
    ASSERT_EQ(parkedSplit.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    ASSERT_TRUE(parkedDuring.lbMemory.manager.resident());
    ASSERT_TRUE(parkedBefore.lbMemory.manager.resident());
    ASSERT_TRUE(parkedDischarged.lbMemory.manager.resident());
    guard.releaseAll();

    // 3. Inside prover.prove() in compressor_mode, reloading a dumped compNode
    //    forces a synchronous staticMemory() block grant below floorBytes.
    //    Flushing all scratch slots prevents proveKernel from recycling leaked
    //    blocks from earlier shard tests into staticMemory(), and setting
    //    parkedDuring.numberOfParts = 2 with permanentBodies containing only
    //    { parkedDischarged, parkedDuring } keeps skippedBlocks empty so only
    //    Prover::prove's chained relieveParkedGridPressure valve can evict
    //    parkedDuring, and ~StewardScope restores the steward-free valve.
    compNode->deloadStaticContainersRaw(gl::lbdeload::kDeloadDirectory);
    compNode->stewardClaim.store(
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped),
        std::memory_order_release);
    ASSERT_FALSE(compNode->lbMemory.manager.resident());
    const int64_t floorBytes =
        gl::steward::kEmergencyFloorBlocks * blockBytes;
    const std::vector<gl::Memory*> savedPermanent = prover.permanentBodies;
    parkedDuring.numberOfParts = 2;
    prover.permanentBodies = { &parkedDischarged, &parkedDuring };
    for (unsigned slot = 0; slot < gl::genScratchArenas().slotCount(); ++slot) {
        gl::releaseSlotScratch(
            gl::scratchArenas(), gl::genScratchArenas(), gl::ruleStagings(), slot);
    }
    trimAllIdle();
    const int64_t leaveFree = floorBytes - blockBytes;
    ASSERT_TRUE(gl::ramBudget().freeBytes() > leaveFree);
    guard.reserve(gl::ramBudget().freeBytes() - leaveFree);
    prover.prove(1, { compNode });
    ASSERT_TRUE(prover.steward == nullptr);
    ASSERT_TRUE(compNode->lbMemory.manager.resident());
    ASSERT_FALSE(parkedDuring.lbMemory.manager.resident());
    ASSERT_EQ(parkedDuring.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    guard.releaseAll();
    prover.permanentBodies = savedPermanent;

    // Confirm the parked-grid valve was reinstalled after prove() returned.
    prover.permanentBodies.push_back(&parkedAfter);
    trimAllIdle();
    guard.reserve(gl::ramBudget().freeBytes());
    ASSERT_TRUE(gl::ramBudget().relieveBeforeReserve(blockBytes, nullptr));
    ASSERT_FALSE(parkedAfter.lbMemory.manager.resident());
    ASSERT_EQ(parkedAfter.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    guard.releaseAll();

    // 3b. Direct installParkedGridPressureValve() installs the steward-free
    //     valve after clearing it in compression mode.
    prover.permanentBodies.push_back(&parkedReinstall);
    gl::ramBudget().setPressureValve(nullptr, 0);
    trimAllIdle();
    guard.reserve(gl::ramBudget().freeBytes());
    ASSERT_FALSE(gl::ramBudget().relieveBeforeReserve(blockBytes, nullptr));
    ASSERT_TRUE(parkedReinstall.lbMemory.manager.resident());
    prover.installParkedGridPressureValve();
    ASSERT_TRUE(gl::ramBudget().relieveBeforeReserve(blockBytes, nullptr));
    ASSERT_FALSE(parkedReinstall.lbMemory.manager.resident());
    ASSERT_EQ(parkedReinstall.stewardClaim.load(std::memory_order_acquire),
        static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped));
    guard.releaseAll();

    // 4. Direct relieveParkedGridPressure returns true while eligible blocks
    //    exist and false once none remain.
    prover.permanentBodies.clear();
    prover.permanentBodies.push_back(&parkedDischarged);
    prover.permanentBodies.push_back(&parkedDirect);
    ASSERT_TRUE(prover.relieveParkedGridPressure(gl::lbdeload::kDeloadDirectory));
    ASSERT_FALSE(parkedDirect.lbMemory.manager.resident());
    ASSERT_FALSE(prover.relieveParkedGridPressure(gl::lbdeload::kDeloadDirectory));
    prover.permanentBodies = originalPermanent;

    // 5. Leaving compression mode clears the valve.
    prover.setCompressionMode(false);
    prover.permanentBodies.push_back(&parkedLeave);
    trimAllIdle();
    guard.reserve(gl::ramBudget().freeBytes());
    ASSERT_FALSE(gl::ramBudget().relieveBeforeReserve(blockBytes, nullptr));
    ASSERT_TRUE(parkedLeave.lbMemory.manager.resident());
    guard.releaseAll();

    // 6. With allow_ssd_deload == false, entering compression mode installs no
    //    valve and never evicts parked blocks.
    prover.parameters.allow_ssd_deload = false;
    prover.permanentBodies.push_back(&parkedNoSsd);
    prover.setCompressionMode(true);
    trimAllIdle();
    guard.reserve(gl::ramBudget().freeBytes());
    ASSERT_FALSE(gl::ramBudget().relieveBeforeReserve(blockBytes, nullptr));
    ASSERT_TRUE(parkedNoSsd.lbMemory.manager.resident());
    guard.releaseAll();
    prover.setCompressionMode(false);
    prover.permanentBodies = originalPermanent;
    prover.parameters.allow_ssd_deload = originalAllowSsd;
    prover.destroyCompressionBlock(compNode);
    restore.compNode = nullptr;

    // Release extent slabs owned by stack-local test blocks before closing the
    // private extent file.
    if (!parkedBefore.lbMemory.manager.resident()) parkedBefore.releaseExtentSlab();
    parkedSplit.releaseExtentSlab();
    parkedDuring.releaseExtentSlab();
    parkedAfter.releaseExtentSlab();
    parkedReinstall.releaseExtentSlab();
    parkedDirect.releaseExtentSlab();
}

TEST(prover_interface, prover_destructor_clears_parked_grid_valve_on_unwind) {
    const std::filesystem::path dir =
        std::filesystem::path(".debug") / "test_prover_dtor_valve";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    ASSERT_FALSE(gl::staticMemory().useExtent());
    gl::staticMemory().openExtentFile(dir / "extent.bin", 0);
    ASSERT_TRUE(gl::staticMemory().useExtent());

    struct ExtentCleanup {
        std::filesystem::path dir;
        ~ExtentCleanup() {
            gl::ramBudget().setPressureValve(nullptr, 0);
            gl::staticMemory().closeExtentFile();
            std::error_code rmEc;
            std::filesystem::remove_all(dir, rmEc);
        }
    } extentCleanup{ dir };

    bool caught = false;
    try {
        gl::tests::ProverFixture tmp("Peano");
        tmp.parameters.allow_ssd_deload = true;
        tmp.setCompressionMode(true);
        throw std::runtime_error("unwind");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    ASSERT_TRUE(caught);

    if (gl::staticMemory().initialized()) gl::staticMemory().trimIdleBlocks();
    if (gl::persistentMemory().initialized()) gl::persistentMemory().trimIdleBlocks();
    if (gl::mailMemory().initialized()) gl::mailMemory().trimIdleBlocks();
    if (gl::lbMemory().initialized()) gl::lbMemory().trimIdleBlocks();
    if (gl::runMemory().initialized()) gl::runMemory().trimIdleBlocks();
    const int64_t freeBefore = gl::ramBudget().freeBytes();
    ASSERT_TRUE(gl::ramBudget().tryReserve(freeBefore, gl::RamBudgetPool::Main));
    const int64_t blockBytes =
        static_cast<int64_t>(gl::staticMemory().blockBytes());
    const bool relieved = gl::ramBudget().relieveBeforeReserve(blockBytes, nullptr);
    gl::ramBudget().release(freeBefore, gl::RamBudgetPool::Main);
    ASSERT_FALSE(relieved);
}
