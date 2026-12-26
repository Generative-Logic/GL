/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "prover_initialization_fixture.hpp"
#include "proof_grid_builder_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "../prover.hpp"
#include "../memory_infra/lb_deload.hpp"
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <sstream>
#include <iostream>

TEST(prover_initialization, construction_configures_the_existing_batch_state) {
    gl::tests::ProverFixture engine("Peano");
    ASSERT_EQ(engine.anchorID_, std::string("Peano"));
    ASSERT_FALSE(engine.definitions.configurations().empty());
    ASSERT_FALSE(engine.definitions.entries().empty());
    ASSERT_EQ(engine.permanentBodies.size(), size_t(1));
    ASSERT_TRUE(engine.permanentBodies.front() == &engine.body);
    ASSERT_GE(engine.logicalCores, 1u);
    [[maybe_unused]] gl::ProverInitialization inputs{engine.parameters, engine.body, engine.allMappingsAna, engine.globalDependencies, engine.definitions, engine.anchorInfo, engine.anchorID_, engine.permanentBodies, engine.logicalCores, engine.structuralCompiler, engine.supportingRuleCompiler, engine.compilationPersistence, engine.compilationReuse};
    ASSERT_EQ(engine.permanentBodies.size(), size_t(1));
}

TEST(prover_initialization, enumerates_mapping_ranges_without_reordering) {
    const auto table = gl::tests::ProverInitializationFixture::mappings(3, 3);
    ASSERT_EQ(table.size(), size_t(4));
    const int64_t key = (int64_t(2) << 32) | 2;
    const std::vector<std::vector<int>> expected = {{0,0}, {0,1}, {1,0}, {1,1}};
    ASSERT_TRUE(table.at(key) == expected);
    ASSERT_TRUE(gl::tests::ProverInitializationFixture::mappings(1, 3).empty());
}

TEST(prover_initialization, prepares_an_empty_grid_with_the_original_mail_policy) {
    gl::tests::ProverFixture engine("Peano");
    std::vector<std::string> conjectures;
    std::unordered_map<std::string, std::string> mapping;
    std::vector<uint16_t> stratumLevels;
    engine.proofGridBuilder.prepareBatch(conjectures, mapping,
        engine.orTheoremBuilder, engine.globalDependencies,
        engine.blockMailProcessor, engine.dormantLogicBlocksAtGridBuild,
        engine.rollingMailHistoryEnabled, stratumLevels);
    ASSERT_TRUE(conjectures.empty());
    ASSERT_TRUE(mapping.empty());
    ASSERT_EQ(engine.permanentBodies.size(), size_t(1));
    ASSERT_EQ(engine.dormantLogicBlocksAtGridBuild, 0);
    ASSERT_TRUE(engine.rollingMailHistoryEnabled);
    ASSERT_TRUE(stratumLevels.empty());
}

TEST(prover_initialization, reports_completion_without_changing_proof_results) {
    gl::tests::ProverFixture engine("Peano");
    gl::ProofRunReporter reporter(engine.permanentBodies, engine.globalTheoremList);
    std::ostringstream output;
    struct Capture {
        std::streambuf* previous;
        ~Capture() { std::cout.rdbuf(previous); }
    } capture{std::cout.rdbuf(output.rdbuf())};
    reporter.reportCompletion(engine.permanentBodies.size(), ((engine.body).startInt),
        std::chrono::high_resolution_clock::now());
    const auto bytes = output.str();
    ASSERT_TRUE(bytes.find("Prover finished.") != std::string::npos);
    ASSERT_TRUE(bytes.find("Number proven theorems: 0") != std::string::npos);
    ASSERT_TRUE(bytes.find("permanent_mints_during_prover=0") != std::string::npos);
    ASSERT_TRUE(engine.globalTheoremList.empty());
}

TEST(prover_initialization, completion_report_carries_the_run_label) {
    gl::tests::ProverFixture engine("Peano");
    gl::ProofRunReporter reporter(engine.permanentBodies, engine.globalTheoremList);
    ASSERT_TRUE(reporter.runLabel().empty());
    reporter.setRunLabel(" (equivalence round)");
    ASSERT_EQ(reporter.runLabel(), std::string(" (equivalence round)"));
    std::ostringstream output;
    struct Capture {
        std::streambuf* previous;
        ~Capture() { std::cout.rdbuf(previous); }
    } capture{std::cout.rdbuf(output.rdbuf())};
    reporter.reportCompletion(engine.permanentBodies.size(), ((engine.body).startInt),
        std::chrono::high_resolution_clock::now());
    const auto bytes = output.str();
    ASSERT_TRUE(bytes.find("Runtime prover (equivalence round): ") != std::string::npos);
    ASSERT_TRUE(bytes.find("Number proven theorems (equivalence round): 0") != std::string::npos);
    ASSERT_TRUE(bytes.find("Runtime prover: ") == std::string::npos);
}

// The prover's setter names its own reporter's run; the main run's label is empty.
TEST(prover_initialization, prover_names_its_run_through_its_reporter) {
    gl::tests::ProverFixture engine("Peano");
    ASSERT_TRUE(engine.proofRunReporter.runLabel().empty());
    engine.setRunLabel(" (equivalence round)");
    ASSERT_EQ(engine.proofRunReporter.runLabel(), std::string(" (equivalence round)"));
    engine.setRunLabel("");
    ASSERT_TRUE(engine.proofRunReporter.runLabel().empty());
}

namespace {

// Every field of two compiled entities agrees (LogicalEntity::operator==
// compares only the identity fields).
bool sameEntity(const gl::LogicalEntity& a, const gl::LogicalEntity& b) {
    if (!(a == b) || a.symmetricDigitSlots != b.symmetricDigitSlots
        || a.implications != b.implications
        || a.integrationImplications != b.integrationImplications
        || a.contrapositionPrepared != b.contrapositionPrepared
        || a.contrapositionAuxiliary != b.contrapositionAuxiliary
        || a.conjunctionRefutations != b.conjunctionRefutations
        || a.conjunctionRefutationsPrepared != b.conjunctionRefutationsPrepared
        || a.supportingImplications != b.supportingImplications
        || a.composedSupportingImplications != b.composedSupportingImplications
        || a.supportingImplicationsPrepared != b.supportingImplicationsPrepared
        || a.supportingImplicationAuxiliary != b.supportingImplicationAuxiliary
        || a.contrapositives.size() != b.contrapositives.size())
        return false;
    for (std::size_t i = 0; i < a.contrapositives.size(); ++i) {
        if (a.contrapositives[i].sources != b.contrapositives[i].sources
            || a.contrapositives[i].sourceRule != b.contrapositives[i].sourceRule
            || a.contrapositives[i].reverseRule != b.contrapositives[i].reverseRule)
            return false;
    }
    return true;
}

// Every member of two definition registries agrees.
bool sameRegistry(gl::CompiledDefinitionRegistry& a, gl::CompiledDefinitionRegistry& b) {
    using F = gl::CompiledDefinitionFixture;
    const auto& ea = F::compiledExpressions(a);
    const auto& eb = F::compiledExpressions(b);
    if (ea.size() != eb.size()) return false;
    for (auto ia = ea.begin(), ib = eb.begin(); ia != ea.end(); ++ia, ++ib)
        if (ia->first != ib->first || !sameEntity(ia->second, ib->second)) return false;
    const auto& ca = F::coreExpressionMap(a);
    const auto& cb = F::coreExpressionMap(b);
    if (ca.size() != cb.size()) return false;
    for (auto ia = ca.begin(), ib = cb.begin(); ia != ca.end(); ++ia, ++ib) {
        if (ia->first != ib->first || ia->second.arity != ib->second.arity
            || ia->second.definition != ib->second.definition
            || ia->second.signature != ib->second.signature
            || ia->second.definitionSets != ib->second.definitionSets
            || ia->second.inputArgs != ib->second.inputArgs
            || ia->second.outputArgs != ib->second.outputArgs
            || ia->second.inputIndices != ib->second.inputIndices
            || ia->second.outputIndices != ib->second.outputIndices)
            return false;
    }
    const auto& ta = F::typedEqualityEntities(a);
    const auto& tb = F::typedEqualityEntities(b);
    if (ta.size() != tb.size()) return false;
    for (std::size_t i = 0; i < ta.size(); ++i)
        if (ta[i].label != tb[i].label || !sameEntity(ta[i].entity, tb[i].entity)) return false;
    return F::operators(a) == F::operators(b)
        && F::expressionsFromConfig(a) == F::expressionsFromConfig(b)
        && F::baseExpressionNames(a) == F::baseExpressionNames(b)
        && F::implCounter(a) == F::implCounter(b)
        && F::existenceCounter(a) == F::existenceCounter(b)
        && F::andCounter(a) == F::andCounter(b)
        && F::orCounter(a) == F::orCounter(b)
        && F::variableCounter(a) == F::variableCounter(b);
}

// Every member of two reuse states agrees.
bool sameReuse(const gl::CompilationReuseState& a, const gl::CompilationReuseState& b) {
    if (a.compilationReplacements.size() != b.compilationReplacements.size()) return false;
    for (auto ia = a.compilationReplacements.begin(), ib = b.compilationReplacements.begin();
         ia != a.compilationReplacements.end(); ++ia, ++ib) {
        if (ia->first != ib->first || ia->second.target != ib->second.target
            || ia->second.arguments != ib->second.arguments)
            return false;
    }
    return a.repetitionExclusionMap == b.repetitionExclusionMap
        && a.namedRepetitionExclusionMap == b.namedRepetitionExclusionMap
        && a.compiledOrReuse == b.compiledOrReuse
        && a.namedCompilationOrder == b.namedCompilationOrder
        && a.namedCompilationNames == b.namedCompilationNames
        && a.renamedExistences == b.renamedExistences
        && a.compilationNamesFrozen == b.compilationNamesFrozen;
}

}  // namespace

TEST(prover_initialization, precompiled_definitions_reproduce_a_fresh_compile) {
    // A prover that installs the fixture's recorded compile holds exactly the
    // state of an independent fresh compile of the same configuration: the
    // compile is deterministic and the registry plus the reuse state are its
    // complete output. FTA carries the integration families and
    // contraposition templates; Peano is the configuration most tests use.
    for (const char* anchor : { "Peano", "FTA" }) {
        gl::tests::ProverFixture recorder(anchor);
        const gl::PrecompiledDefinitions* record =
            gl::tests::precompiledDefinitionsFor(anchor, std::nullopt);
        ASSERT_TRUE(record != nullptr);
        gl::tests::ProverFixture installed(*record, anchor);
        gl::tests::ProverFixture fresh(gl::tests::ProverFixture::FreshCompile{}, anchor);
        ASSERT_FALSE(gl::CompiledDefinitionFixture::compiledExpressions(fresh.definitions).empty());
        ASSERT_FALSE(fresh.compilationReuse.state().repetitionExclusionMap.empty());
        ASSERT_TRUE(sameRegistry(installed.definitions, fresh.definitions));
        ASSERT_TRUE(sameReuse(installed.compilationReuse.state(), fresh.compilationReuse.state()));
        ASSERT_TRUE(sameRegistry(recorder.definitions, fresh.definitions));
        // Everything outside the compile is built by the prover itself.
        ASSERT_EQ(installed.anchorID_, std::string(anchor));
        ASSERT_TRUE(installed.allMappingsAna == fresh.allMappingsAna);
        ASSERT_EQ(installed.permanentBodies.size(), std::size_t(1));
        ASSERT_TRUE(installed.permanentBodies.front() == &installed.body);
    }
}

TEST(prover_initialization, fixture_records_the_first_compile_and_installs_it_later) {
    // The fixture keys its record by anchor: a later fixture of the anchor
    // installs it; a fixture with a compiled-registry input never uses it.
    gl::tests::ProverFixture engine("Peano");
    const gl::PrecompiledDefinitions* record =
        gl::tests::precompiledDefinitionsFor("Peano", std::nullopt);
    ASSERT_TRUE(record != nullptr);
    ASSERT_TRUE(gl::tests::precompiledDefinitionsFor("Peano", std::filesystem::path("unused.json")) == nullptr);
    ASSERT_TRUE(gl::tests::precompiledDefinitionsFor("NoSuchAnchor", std::nullopt) == nullptr);
    gl::tests::ProverFixture later("Peano");
    gl::CompiledDefinitionRegistry recordedRegistry = record->registry;
    ASSERT_TRUE(sameRegistry(later.definitions, recordedRegistry));
    ASSERT_TRUE(sameReuse(later.compilationReuse.state(), record->reuse));
}

namespace {
    // Row 81 of the FTA list: weak and strong triads on 9, a goal whose
    // admission block is a strict ancestor premise block.
    const char* const kSeedRow81 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])(>[11](sequence[1,4,2,10,11])"
        "(>[12](in2[10,12,11])(>[13](fold[1,3,4,5,11,2,9,13])(>[14](in3[13,12,14,5])(fold[1,3,4,5,11,2,10,14])))))))";
    // Shares the anchor block with row 81; typed premises on two variables.
    const char* const kSeedG3 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](in[10,1])(>[](coprime[1,2,3,5,9,10])(bez1[1,4,5,6,9,10])))))";

    gl::Memory* seedGoalBlock(gl::tests::ProverFixture& ea) {
        gl::Memory* block = &ea.body;
        for (const char* key : { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in2[9,10,3])", "(sequence[1,4,2,10,11])",
                                 "(in2[10,12,11])", "(fold[1,3,4,5,11,2,9,13])", "(in3[13,12,14,5])" }) {
            block = ea.simpleMapStore.findChild(block, key);
            if (block == nullptr) return nullptr;
        }
        return block;
    }
}

TEST(prover_initialization, recorded_seeding_creates_the_blocks_and_seeds_them_only_when_run) {
    gl::tests::ProverFixture ea("FTA");
    const std::size_t before = ea.permanentBodies.size();
    ea.proofGridBuilder.recordTheoremSeeding(kSeedRow81, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* goal = seedGoalBlock(ea);
    ASSERT_TRUE(goal != nullptr);
    ASSERT_TRUE(ea.permanentBodies.size() > before);
    // Created, not seeded: no statement and no goal yet.
    ASSERT_EQ(goal->intEncodedStatements.size(), 0);
    ASSERT_TRUE(goal->intToBeProved.empty());
    ea.proofGridBuilder.runRecordedSeeding(0);
    ASSERT_TRUE(goal->intEncodedStatements.size() > 0);
    ASSERT_FALSE(goal->intToBeProved.empty());
    ASSERT_FALSE(goal->goalPending);
    // Nothing left to run: a second run changes nothing.
    const auto statements = goal->intEncodedStatements.size();
    ea.proofGridBuilder.runRecordedSeeding(0);
    ASSERT_EQ(goal->intEncodedStatements.size(), statements);
}

TEST(prover_initialization, parallel_seeding_is_deterministic_and_builds_the_sequential_blocks) {
    // G3's step blocks register sub-goals whose admission climbs to their goal
    // block, outside the task's blocks: the parallel sweep defers those writes
    // and replays them after it, so statement-level state may differ from
    // seeding each conjecture at once, while the blocks and the records their
    // own tasks set do not; two parallel runs agree completely.
    const std::vector<std::string> conjectures = { kSeedRow81, kSeedG3 };
    gl::tests::ProverFixture atOnce("FTA");
    for (const std::string& conjecture : conjectures)
        atOnce.proofGridBuilder.addTheoremToMemory(conjecture, atOnce.body, 0, false, atOnce.globalDependencies);
    const unsigned workerSlots = gl::scratchArenas().slotCount() - 1;
    ASSERT_TRUE(workerSlots >= 2);
    gl::tests::ProverFixture first("FTA");
    gl::tests::ProverFixture second("FTA");
    for (gl::tests::ProverFixture* run : { &first, &second }) {
        for (const std::string& conjecture : conjectures)
            run->proofGridBuilder.recordTheoremSeeding(conjecture, run->body, 0, false, run->globalDependencies);
        run->proofGridBuilder.runRecordedSeeding(workerSlots);
        ASSERT_FALSE(run->deferredAncestorPages.has_value());
    }
    ASSERT_EQ(atOnce.permanentBodies.size(), first.permanentBodies.size());
    ASSERT_EQ(first.permanentBodies.size(), second.permanentBodies.size());
    for (std::size_t i = 0; i < first.permanentBodies.size(); ++i) {
        const gl::Memory& s = *atOnce.permanentBodies[i];
        const gl::Memory& a = *first.permanentBodies[i];
        const gl::Memory& b = *second.permanentBodies[i];
        ASSERT_EQ(s.exprKey(), a.exprKey());
        ASSERT_EQ(s.goalPending, a.goalPending);
        ASSERT_EQ(s.isActive, a.isActive);
        ASSERT_EQ(s.primedForContradiction, a.primedForContradiction);
        ASSERT_EQ(s.intToBeProved.empty(), a.intToBeProved.empty());
        ASSERT_EQ(s.recursionHypothesisId, a.recursionHypothesisId);
        ASSERT_EQ(s.contradictionTheoremId, a.contradictionTheoremId);
        ASSERT_EQ(s.stepReductioAuxyIndex, a.stepReductioAuxyIndex);
        ASSERT_EQ(a.exprKey(), b.exprKey());
        ASSERT_EQ(a.intEncodedStatements.size(), b.intEncodedStatements.size());
        ASSERT_EQ(a.intToBeProved.empty(), b.intToBeProved.empty());
        ASSERT_EQ(a.recursionAuxyImplId, b.recursionAuxyImplId);
        ASSERT_EQ(a.inductionDoubleChainId, b.inductionDoubleChainId);
        ASSERT_EQ(a.overallHashMemory.hasWildcardIntegrationKey,
                  b.overallHashMemory.hasWildcardIntegrationKey);
        ASSERT_EQ(a.overallHashMemory.hasRelationFallbackIntegrationKey,
                  b.overallHashMemory.hasRelationFallbackIntegrationKey);
    }
}

namespace {

    // A resident, active block with one statement, as the grid build leaves a
    // seeded block.
    void seedBuiltBlock(gl::Memory& block, const char* key, const char* statement) {
        block.setExprKey(key);
        block.isActive = true;
        const std::string main = "main";
        block.intEncodedStatements.push_back(
            gl::encodeExpression(gl::StrSpan(statement, static_cast<int32_t>(std::strlen(statement))),
                                 gl::StrSpan(main), block.nameMap));
    }

    uint8_t claimOf(const gl::Memory& block) { return block.stewardClaim.load(); }

} // namespace

// The grid build moves a finished block to the SSD only when the RAM budget is
// below the reserve and the run allows SSD deload; its doors bring the block
// back for a read or a write and return it.
TEST(prover_initialization, grid_build_moves_a_finished_block_to_the_ssd_only_under_pressure) {
    gl::tests::ProverFixture ea("Peano");
    std::error_code ec;
    std::filesystem::remove_all(gl::lbdeload::kDeloadDirectory, ec);
    gl::Memory block;
    seedBuiltBlock(block, "(grid_build_evicted_block)", "(in[a,b])");
    const uint8_t idle = static_cast<uint8_t>(gl::Memory::StewardClaim::Idle);
    const uint8_t dumped = static_cast<uint8_t>(gl::Memory::StewardClaim::Dumped);

    // Enough RAM: the block stays.
    ea.parameters.allow_ssd_deload = true;
    ea.proofGridBuilder.setBuildEvictionReserveForTest(0);
    ASSERT_FALSE(ea.proofGridBuilder.evictBuiltBlock(block));
    ASSERT_TRUE(block.lbMemory.manager.resident());
    // Short RAM, but the run forbids SSD deload: the block stays.
    ea.proofGridBuilder.setBuildEvictionReserveForTest(INT64_MAX);
    ea.parameters.allow_ssd_deload = false;
    ASSERT_FALSE(ea.proofGridBuilder.evictBuiltBlock(block));
    ASSERT_TRUE(block.lbMemory.manager.resident());
    // Short RAM, but the block is not active: it stays.
    ea.parameters.allow_ssd_deload = true;
    block.isActive = false;
    ASSERT_FALSE(ea.proofGridBuilder.evictBuiltBlock(block));
    block.isActive = true;
    ASSERT_EQ(claimOf(block), idle);

    // Short RAM: the block goes to the SSD.
    const int64_t evictedBefore = ea.proofGridBuilder.builtBlocksEvicted();
    ASSERT_TRUE(ea.proofGridBuilder.evictBuiltBlock(block));
    ASSERT_FALSE(block.lbMemory.manager.resident());
    ASSERT_EQ(claimOf(block), dumped);
    ASSERT_EQ(ea.proofGridBuilder.builtBlocksEvicted(), evictedBefore + 1);

    // The read door: back for a read, released without a write.
    ASSERT_TRUE(ea.proofGridBuilder.loadBuiltBlock(block, /*forWrite=*/false));
    ASSERT_TRUE(block.lbMemory.manager.resident());
    ASSERT_EQ(block.intEncodedStatementsCount(), 1);
    ea.proofGridBuilder.unloadBuiltBlock(block, /*written=*/false);
    ASSERT_FALSE(block.lbMemory.manager.resident());
    ASSERT_EQ(claimOf(block), dumped);

    // The write door: the step's write is on the SSD afterwards.
    ASSERT_TRUE(ea.proofGridBuilder.loadBuiltBlock(block, /*forWrite=*/true));
    const std::string main = "main";
    const std::string added = "(in[b,c])";
    block.intEncodedStatements.push_back(
        gl::encodeExpression(gl::StrSpan(added), gl::StrSpan(main), block.nameMap));
    ea.proofGridBuilder.unloadBuiltBlock(block, /*written=*/true);
    ASSERT_FALSE(block.lbMemory.manager.resident());
    ASSERT_TRUE(ea.proofGridBuilder.loadBuiltBlock(block, /*forWrite=*/true));
    ASSERT_EQ(block.intEncodedStatementsCount(), 2);
    // A resident block needs no door.
    ASSERT_FALSE(ea.proofGridBuilder.loadBuiltBlock(block, /*forWrite=*/true));
    block.stewardClaim.store(idle);
    ea.proofGridBuilder.setBuildEvictionReserveForTest(-1);
}

// bindSeedEviction offers a childless block to the eviction after the last
// seed task that names it, in the task's own order of work; a block with a
// child stays in RAM.
TEST(prover_initialization, seed_eviction_follows_the_last_task_of_a_childless_block) {
    gl::tests::ProverFixture ea("Peano");
    std::error_code ec;
    std::filesystem::remove_all(gl::lbdeload::kDeloadDirectory, ec);
    gl::Memory leaf, parent, child;
    seedBuiltBlock(leaf, "(grid_build_leaf)", "(in[a,b])");
    seedBuiltBlock(parent, "(grid_build_parent)", "(in[c,d])");
    seedBuiltBlock(child, "(grid_build_child)", "(in[e,f])");
    child.parentMemory = &parent;
    const std::size_t bodiesBefore = ea.permanentBodies.size();
    ea.permanentBodies.push_back(&leaf);
    ea.permanentBodies.push_back(&parent);
    ea.permanentBodies.push_back(&child);
    ea.parameters.allow_ssd_deload = true;
    ea.proofGridBuilder.setBuildEvictionReserveForTest(INT64_MAX);

    std::vector<int> order;
    std::vector<gl::BlockTask>& tasks = gl::tests::ProofGridBuilderFixture::seedTasks(ea.proofGridBuilder);
    ASSERT_TRUE(tasks.empty());
    tasks.push_back(gl::BlockTask{ &leaf, nullptr, [&order] { order.push_back(1); } });
    tasks.push_back(gl::BlockTask{ &parent, nullptr, [&order] { order.push_back(2); } });
    tasks.push_back(gl::BlockTask{ &leaf, &parent, [&order, &leaf] {
        // The recorded work still finds its block in RAM.
        order.push_back(leaf.lbMemory.manager.resident() ? 3 : -3);
    } });
    ea.proofGridBuilder.bindSeedEviction();
    tasks[0].work();
    ASSERT_TRUE(leaf.lbMemory.manager.resident());      // not the leaf's last task
    tasks[1].work();
    ASSERT_TRUE(parent.lbMemory.manager.resident());
    tasks[2].work();
    ASSERT_FALSE(leaf.lbMemory.manager.resident());     // the leaf's last task is done
    ASSERT_TRUE(parent.lbMemory.manager.resident());    // a block with a child stays
    ASSERT_TRUE(order == (std::vector<int>{ 1, 2, 3 }));

    // Without SSD deload the tasks are left as recorded.
    ASSERT_TRUE(ea.proofGridBuilder.loadBuiltBlock(leaf, /*forWrite=*/true));
    leaf.stewardClaim.store(static_cast<uint8_t>(gl::Memory::StewardClaim::Idle));
    ea.parameters.allow_ssd_deload = false;
    tasks.clear();
    tasks.push_back(gl::BlockTask{ &leaf, nullptr, [&order] { order.push_back(4); } });
    ea.proofGridBuilder.bindSeedEviction();
    tasks[0].work();
    ASSERT_TRUE(leaf.lbMemory.manager.resident());
    tasks.clear();
    ea.permanentBodies.resize(bodiesBefore);
    ea.parameters.allow_ssd_deload = true;
    ea.proofGridBuilder.setBuildEvictionReserveForTest(-1);
}

TEST(static_mappings_table, matches_oracle_and_reclaims_blocks) {
    gl::StaticMappingsTable table;
    ASSERT_EQ(table.blocksHeld(), int64_t(0));
    ASSERT_EQ(table.bytesUsed(), int64_t(0));
    ASSERT_TRUE(table.find(1, 1) == nullptr);

    const std::pair<int, int> cases[] = { { 1, 1 }, { 4, 4 }, { 5, 12 }, { 6, 6 } };
    for (const auto& [n, m] : cases) {
        table.build(n, m);
        const auto oracle = gl::tests::ProverInitializationFixture::mappings(n, m);
        ASSERT_TRUE(table.find(0, 1) == nullptr);
        ASSERT_TRUE(table.find(1, 0) == nullptr);
        ASSERT_TRUE(table.find(n, 1) == nullptr);
        ASSERT_TRUE(table.find(1, m) == nullptr);
        if (n == 1 || m == 1) {
            ASSERT_EQ(table.blocksHeld(), int64_t(0));
            ASSERT_EQ(table.bytesUsed(), int64_t(0));
            ASSERT_TRUE(oracle.empty());
            continue;
        }
        ASSERT_TRUE(table.blocksHeld() > 0);
        ASSERT_TRUE(table.bytesUsed() > 0);
        for (int i = 1; i < n; ++i) {
            for (int j = 1; j < m; ++j) {
                const int64_t key = gl::packInt32Pair(i, j);
                const auto it = oracle.find(key);
                ASSERT_TRUE(it != oracle.end());
                const gl::StaticMappingSlice* slice = table.find(i, j);
                ASSERT_TRUE(slice != nullptr);
                ASSERT_EQ(slice->rowCount, static_cast<int32_t>(it->second.size()));
                ASSERT_EQ(slice->rowLen, static_cast<int32_t>(i));
                for (int32_t r = 0; r < slice->rowCount; ++r) {
                    const int* got = table.row(*slice, r);
                    const auto& exp = it->second[static_cast<std::size_t>(r)];
                    ASSERT_EQ(static_cast<int32_t>(exp.size()), slice->rowLen);
                    for (int32_t c = 0; c < slice->rowLen; ++c) {
                        ASSERT_EQ(got[c], exp[static_cast<std::size_t>(c)]);
                    }
                }
            }
        }
        gl::StaticMappingsTable copy;
        copy.build(n, m);
        ASSERT_TRUE(table == copy);
        ASSERT_FALSE(table != copy);
    }

    gl::StaticMappingsTable smaller;
    smaller.build(3, 3);
    ASSERT_TRUE(table != smaller);
    table.clear();
    ASSERT_EQ(table.blocksHeld(), int64_t(0));
    ASSERT_EQ(table.bytesUsed(), int64_t(0));
    ASSERT_TRUE(table.find(1, 1) == nullptr);
}
