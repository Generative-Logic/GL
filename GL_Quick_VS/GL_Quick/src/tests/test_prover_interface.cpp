/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include <climits>
#include "../infra/history_mode.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include <filesystem>
#include <fstream>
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
