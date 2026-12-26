/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
/// @file
/// @brief Tests for the induction usefulness test: the `uniquely_definable`
///        configuration field, the test variable kind, the usefulness scope
///        `main_boundary_is_useful`, `gl::InductionUsefulness`, its planting
///        in `ProofGridBuilder::addTheoremToMemory` and the barrier's
///        switch-off.
#include "../memory.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "proof_grid_builder_fixture.hpp"
#include "../prover.hpp"
#include "../json.hpp"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

// FTA row 81, the fold step lemma: s(n) = m, P a sequence of length m,
// P(m) = t, fold(P, n) = a, a * t = b  ->  fold(P, m) = b.
const char* const kRow81 =
    "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])(>[11](sequence[1,4,2,10,11])"
    "(>[12](in2[10,12,11])(>[13](fold[1,3,4,5,11,2,9,13])(>[14](in3[13,12,14,5])(fold[1,3,4,5,11,2,10,14])))))))";

// Peano: a + b = c, s(b) = d, a + d = e  ->  s(c) = e. Both steps are tested
// (the head s(c) = ? and the premise s(b) = d share the successor), but no
// planted fact joins c and b.
const char* const kPeanoSuccessorOfSum =
    "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(>[10](in2[8,10,3])"
    "(>[11](in3[7,10,11,4])(in2[9,11,3])))))";

/// @brief Walk a key chain below the root of a fixture's grid.
gl::Memory* blockAt(gl::tests::ProverFixture& ea, const std::vector<std::string>& keys) {
    gl::Memory* block = &ea.body;
    for (const std::string& key : keys) {
        block = ea.simpleMapStore.findChild(block, key);
        ASSERT_TRUE(block != nullptr);
    }
    return block;
}

/// @brief The number of statement rows a block holds at a scope.
int rowsAt(const gl::Memory& block, gl::NameId scope) {
    int rows = 0;
    for (int32_t i = 0; i < block.intEncodedStatements.size(); ++i)
        if (block.intEncodedStatements[i].validityId == scope) ++rows;
    return rows;
}

/// @brief Whether a block knows a statement at a scope.
bool knownAt(gl::Memory& block, const std::string& statement, gl::NameId scope) {
    const gl::NameId id = block.nameMap.lookup(gl::StrSpan(statement));
    return id != 0 && block.intKnownStatements.find(gl::StatementKey{ id, scope }) != nullptr;
}

/// @brief The usefulness scope's full name.
gl::StrSpan usefulnessScopeName() {
    return gl::StrSpan(gl::ScopeSyntax::kUsefulnessScopeName,
        static_cast<int32_t>(sizeof(gl::ScopeSyntax::kUsefulnessScopeName) - 1));
}

/// @brief Deposit an equality at a step block's usefulness scope through the
///        statement door, as a firing of `main`'s uniqueness rule does.
void depositAtUsefulnessScope(gl::tests::ProverFixture& ea, gl::Memory& step, const char* equality) {
    const int levels[] = { step.level };
    const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(std::string(equality)), step, 0, 1,
        levels, 1, origin, -1, -1, usefulnessScopeName(), false);
}

const std::vector<std::string> kRow81Chain = {
    "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in2[9,10,3])", "(sequence[1,4,2,10,11])",
    "(in2[10,12,11])", "(fold[1,3,4,5,11,2,9,13])", "(in3[13,12,14,5])" };

/// @brief Row 81's grid: the goal block, its step block on 9 and its zero
///        block.
struct Row81Grid {
    gl::tests::ProverFixture ea;
    gl::Memory* goal = nullptr;
    gl::Memory* step = nullptr;
    gl::Memory* zero = nullptr;
    Row81Grid() : ea("FTA") {
        ea.proofGridBuilder.addTheoremToMemory(kRow81, ea.body, 0, false, ea.globalDependencies);
        goal = blockAt(ea, kRow81Chain);
        step = ea.simpleMapStore.findChild(goal, "(in2[rec0,9,3])");
        zero = ea.simpleMapStore.findChild(goal, "(=[s(rec0),2])");
        ASSERT_TRUE(step != nullptr && zero != nullptr);
    }
};

/// @brief Register a statement at a block's `main` through the statement
///        door.
void depositAtMain(gl::tests::ProverFixture& ea, gl::Memory& block, const char* statement) {
    const int levels[] = { block.level };
    const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(std::string(statement)), block, 0, 1,
        levels, 1, origin, -1, -1, gl::StrSpan("main", 4), false);
}

// One-instance weak step fixture: 2 <= m, 2*2 = p, s(x) = p, x prime -> m
// prime. Because 2*2 = p has only anchor inputs, findImmutableArgs keeps m
// fixed and leaves only p (10) free (D-1145).
// The step on x has the hypothesis "for all p': 2*2 = p', s(rec) = p', rec
// prime -> m prime", whose only free variable p' is the output of 2*2, which
// the conjecture names 10.
const char* const kC4Like =
    "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,7,9])(>[10](in3[7,7,10,5])"
    "(>[11](in2[11,10,3])(>[](prime[1,4,5,6,7,11])(prime[1,4,5,6,7,9]))))))";

const std::vector<std::string> kC4LikeChain = {
    "(AnchorFTA[1,2,3,4,5,6,7,8])", "(preorder[1,4,7,9])", "(in3[7,7,10,5])",
    "(in2[11,10,3])", "(prime[1,4,5,6,7,11])" };

const std::vector<std::string> kC4LikeCheckerPremises{
    "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in2[9,10,3])", "(prime[1,4,5,6,7,10])"
};

const std::vector<std::string> kC4LikeHypothesis = {
    "(preorder[u_1,u_4,u_7,u_9])", "(in3[u_7,u_7,10,u_5])", "(in2[u_rec,10,u_3])",
    "(prime[u_1,u_4,u_5,u_6,u_7,u_rec])" };

/// @brief The C4-shaped grid: the goal block and its weak step block on x.
struct C4LikeGrid {
    gl::tests::ProverFixture ea;
    gl::Memory* goal = nullptr;
    gl::Memory* step = nullptr;
    C4LikeGrid() : ea("FTA") {
        const std::string checker = gl::ImplicationBuilder::reconstructImplication(
            kC4LikeCheckerPremises, "(prime[1,4,5,6,7,9])");
        ea.proofGridBuilder.addTheoremsToMemory({ kC4Like, checker }, ea.body, 0, ea.globalDependencies);
        goal = blockAt(ea, kC4LikeChain);
        step = ea.simpleMapStore.findChild(goal, "(in2[rec0,11,3])");
        ASSERT_TRUE(step != nullptr);
        ASSERT_FALSE(step->isActive);
        // These tests start with an active induction step. Publish controlled
        // proof evidence for its ordinary checker before the first burst.
        gl::Memory* checkerBlock = blockAt(ea, kC4LikeCheckerPremises);
        ASSERT_TRUE(checkerBlock != nullptr);
        ASSERT_TRUE(ea.theoremPublisher.publishDirectProof(checker, checkerBlock));
        ea.scopeLifecycle.settleWeakTransfers(ea.admissionMemory, ea.theoremPublisher, 0);
        ASSERT_TRUE(step->isActive);
    }
};

// Peano: x = y, y * x = 0 -> 0 = y. Its weak steps have hypotheses without
// a free variable, so each has one instance; the step on x proves its goal
// without its hypothesis.
const char* const kPeanoCaseRow =
    "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](=[7,8])(>[](in3[8,7,2,5])(=[2,8]))))";

/// @brief The block's alive join records owned by its induction hypothesis.
int hypothesisRecords(const gl::Memory& block) {
    const gl::RuleOwner owner = gl::packRuleOwner(block.recursionAuxyImplId, gl::NameMap::MAIN_ID);
    int records = 0;
    for (int32_t i = 0; i < block.joinRules.rules.size(); ++i) {
        const gl::JoinRuleRecord& record = block.joinRules.rules[i];
        if (record.ruleOwner == owner && block.joinRules.alive(record)) ++records;
    }
    return records;
}

/// @brief The block's alive join records.
int aliveRecords(const gl::Memory& block) {
    int records = 0;
    for (int32_t i = 0; i < block.joinRules.rules.size(); ++i)
        if (block.joinRules.alive(block.joinRules.rules[i])) ++records;
    return records;
}

/// @brief The algebra admission values carrying the hypothesis flag.
int hypothesisAdmissionValues(gl::Memory& block) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const auto& map = block.overallHashMemory.admissionMap;
    int values = 0;
    for (int32_t id = 1; id <= map.count(); ++id) {
        const int32_t run = map.lookup(map.decodeKey(id));
        if (run == 0) continue;
        for (int32_t j = 0; j < map.runLen(run); ++j) {
            const gl::ArenaOffset mark = arena.cursor();
            int32_t length = 0;
            const char* bytes = map.peekRecordBytes(run, j, length, arena);
            if (gl::AdmissionValueBlobView(bytes, length).inductionHypothesis()) ++values;
            arena.popTo(mark);
        }
    }
    return values;
}

/// @brief The OR-opening demands one rule filed.
int ordis2DemandsOf(gl::Memory& block, int32_t source) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const auto& map = block.overallHashMemory.admissionMapOrdis2;
    int values = 0;
    for (int32_t id = 1; id <= map.count(); ++id) {
        const int32_t run = map.lookup(map.decodeKey(id));
        if (run == 0) continue;
        for (int32_t j = 0; j < map.runLen(run); ++j) {
            const gl::ArenaOffset mark = arena.cursor();
            int32_t length = 0;
            const char* bytes = map.peekRecordBytes(run, j, length, arena);
            int32_t filed = 0;
            std::memcpy(&filed, bytes, sizeof(filed));
            if (filed == source) ++values;
            arena.popTo(mark);
        }
    }
    return values;
}

/// @brief The subproof park records a retired hypothesis owns: joint parks
///        without a goal, reductio parks, and parks whose goal is one of
///        @p goals.
int hypothesisParks(gl::Memory& block, const std::vector<std::string>& goals) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    auto& parks = block.overallHashMemory.rejectedMapSubproof;
    int records = 0;
    for (int32_t id = 1; id <= parks.count(); ++id) {
        const int64_t key = parks.keyAt(id);
        if (parks.lookup(key) == 0) continue;
        gl::ScratchScope frame(arena);
        gl::ArenaIntegrationMap snapshot(&arena, &block.valueInterner);
        snapshot.buildFromCold(parks, key);
        for (int32_t e = 0; e < snapshot.entries.size(); ++e) {
            gl::WorkInstruction record(&arena);
            snapshot.loadInstructionInto(e, record, block.valueInterner);
            const std::string category = record.category(0).toStdString();
            const std::string goal = record.goal().toStdString();
            if ((category == gl::ImplicationSubproofs::kJointParkCategory && goal.empty())
                || category == gl::ImplicationSubproofs::kReductioParkCategory
                || std::find(goals.begin(), goals.end(), goal) != goals.end())
                ++records;
        }
    }
    return records;
}

/// @brief The joint park records of a block that name a goal: the
///        goal-necessity check's parks (D-731).
int necessityParks(gl::Memory& block) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    auto& parks = block.overallHashMemory.rejectedMapSubproof;
    int records = 0;
    for (int32_t id = 1; id <= parks.count(); ++id) {
        const int64_t key = parks.keyAt(id);
        if (parks.lookup(key) == 0) continue;
        gl::ScratchScope frame(arena);
        gl::ArenaIntegrationMap snapshot(&arena, &block.valueInterner);
        snapshot.buildFromCold(parks, key);
        for (int32_t e = 0; e < snapshot.entries.size(); ++e) {
            gl::WorkInstruction record(&arena);
            snapshot.loadInstructionInto(e, record, block.valueInterner);
            if (record.category(0).toStdString() == gl::ImplicationSubproofs::kJointParkCategory
                && record.goal().len > 0)
                ++records;
        }
    }
    return records;
}

/// @brief The templates at `main` of a block's algebra admission keys that
///        hold a value with the induction hypothesis flag: the marked demands
///        the hypothesis install filed.
std::vector<std::string> hypothesisDemandTemplates(gl::Memory& block) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const auto& map = block.overallHashMemory.admissionMap;
    std::vector<std::string> templates;
    for (int32_t id = 1; id <= map.count(); ++id) {
        const int64_t key = map.decodeKey(id);
        const int32_t run = map.lookup(key);
        if (run == 0) continue;
        const gl::StatementKey decoded = gl::Codec<gl::StatementKey>::decode(key);
        if (decoded.validity != gl::NameMap::MAIN_ID) continue;
        bool flagged = false;
        for (int32_t j = 0; j < map.runLen(run) && !flagged; ++j) {
            const gl::ArenaOffset mark = arena.cursor();
            int32_t length = 0;
            const char* bytes = map.peekRecordBytes(run, j, length, arena);
            flagged = gl::AdmissionValueBlobView(bytes, length).inductionHypothesis();
            arena.popTo(mark);
        }
        if (flagged) templates.push_back(block.templateInterner.decodeView(decoded.orig).toStdString());
    }
    return templates;
}

/// @brief Mark a block's hypothesis retired by hand with one own goal (a
///        block whose instructions a test prepared itself).
void markRetired(gl::Memory& block, const char* goal) {
    block.hypothesisRetired = true;
    block.hypothesisOwnGoalIds[0] = block.nameMap.encode(gl::StrSpan(std::string(goal)));
    block.hypothesisOwnGoalCount = 1;
}

/// @brief The filled instruction records under one route-3 key at `main`
///        whose goal is @p goal.
int filledInstructions(gl::Memory& block, const char* key, const char* goal) {
    int64_t pk = 0;
    if (!gl::lookupTemplateKey(block.templateInterner, block.nameMap, gl::StrSpan(std::string(key)),
            gl::StrSpan("main", 4), pk)) return 0;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    gl::ArenaIntegrationMap entries(&arena, &block.valueInterner);
    entries.buildFromCold(block.overallHashMemory.admissionMapIntegration, pk);
    int filled = 0;
    for (int32_t e = 0; e < entries.entries.size(); ++e)
        if (block.valueInterner.decodeView(entries.entries[e].goalId).toStdString() == goal
            && entries.entries[e].valHead != -1)
            ++filled;
    return filled;
}

/// @brief All subproof park records of a block.
int parkRecords(gl::Memory& block) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    auto& parks = block.overallHashMemory.rejectedMapSubproof;
    int records = 0;
    for (int32_t id = 1; id <= parks.count(); ++id) {
        const int64_t key = parks.keyAt(id);
        if (parks.lookup(key) == 0) continue;
        gl::ScratchScope frame(arena);
        gl::ArenaIntegrationMap snapshot(&arena, &block.valueInterner);
        snapshot.buildFromCold(parks, key);
        records += snapshot.entries.size();
    }
    return records;
}

/// @brief The `main`-level hypothesis scope `_var…_hypo_<goal>` of a block, or
///        0 when none was opened.
gl::NameId hypoScopeOf(const gl::Memory& block, const std::string& goal) {
    const std::string suffix = "_hypo_" + goal;
    for (gl::NameId id = 2; id <= block.nameMap.nameCount(); ++id) {
        if (block.nameMap.stackEmpty(id) || block.nameMap.parentOf(id) != gl::NameMap::MAIN_ID) continue;
        const std::string payload = block.nameMap.decodeSubView(block.nameMap.stackBack(id)).toStdString();
        if (payload.size() > suffix.size() && payload[0] == '_'
            && payload.compare(payload.size() - suffix.size(), suffix.size(), suffix) == 0)
            return id;
    }
    return 0;
}

/// @brief Prepare a fully bound expression's integration at a block's `main`.
void prepareAtMain(gl::tests::ProverFixture& ea, gl::Memory& block, const std::string& expression) {
    gl::StrSpan arguments[gl::ExecutionParameters::MAX_ARITY];
    const int32_t argumentN = gl::getArgsSpans(gl::StrSpan(expression), arguments,
        gl::ExecutionParameters::MAX_ARITY);
    const int32_t uniqueN = gl::sortUniqueSpans(arguments, argumentN);
    ea.integrationProcessor.prepareIntegration(gl::StrSpan(expression), arguments, uniqueN, block,
        gl::StrSpan("main", 4), gl::StrSpan());
}

/// @brief Whether a scope is queued for the wipe or closed.
bool queuedOrClosed(const gl::Memory& block, gl::NameId scope) {
    return block.pendingWipeScopes.lookup(scope) != 0 || block.intValidityNamesToFilter.contains(scope);
}

} // anonymous namespace

TEST(induction_usefulness, config_loader_reads_uniquely_definable) {
    gl::tests::ProverFixture ea("FTA");
    const auto indices = [&](const char* core) {
        const ce::CoreExpressionConfig* cfg = ea.definitions.coreConfig(gl::StrSpan(std::string(core)));
        ASSERT_TRUE(cfg != nullptr);
        return cfg->uniquelyDefinableIndices;
    };
    ASSERT_TRUE(indices("fold") == std::vector<int>({ 7 }));
    ASSERT_TRUE(indices("in2") == std::vector<int>({ 1 }));
    ASSERT_TRUE(indices("in3") == std::vector<int>({ 2 }));
    ASSERT_TRUE(indices("appendToSequence") == std::vector<int>({ 3 }));
    ASSERT_TRUE(indices("sequence").empty());
    ASSERT_TRUE(indices("nontrivialFactor").empty());
}

// The prover loads every Config<Anchor>.json; each definition entry states
// its list (the loader asserts it), so a new entry without the field fails
// here before it fails a run.
TEST(induction_usefulness, every_config_definition_lists_uniquely_definable) {
    const std::filesystem::path dir = gl::configDirectoryFrom(gl::projectRoot(), "");
    int configs = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("Config", 0) != 0 || entry.path().extension() != ".json") continue;
        std::ifstream in(entry.path());
        ASSERT_TRUE(in.is_open());
        nlohmann::json j;
        in >> j;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!it.value().is_object() || !it.value().contains("arity")) continue;
            ASSERT_TRUE(it.value().contains("uniquely_definable"));
            ASSERT_TRUE(it.value()["uniquely_definable"].is_array());
        }
        ++configs;
    }
    ASSERT_TRUE(configs >= 9);
}

// The relations state whether exchanging their two inputs keeps their
// meaning: coprime, bez1 and = do, preorder and strictOrder do not; an
// operator is no relation and keeps the default
// (D-595).
TEST(induction_usefulness, config_loader_reads_symmetric) {
    gl::tests::ProverFixture ea("FTA");
    const auto symmetric = [&](const char* core) {
        const ce::CoreExpressionConfig* cfg = ea.definitions.coreConfig(gl::StrSpan(std::string(core)));
        ASSERT_TRUE(cfg != nullptr);
        return cfg->symmetric;
    };
    ASSERT_TRUE(symmetric("coprime"));
    ASSERT_TRUE(symmetric("bez1"));
    ASSERT_TRUE(symmetric("="));
    ASSERT_FALSE(symmetric("preorder"));
    ASSERT_FALSE(symmetric("strictOrder"));
    ASSERT_FALSE(symmetric("in3"));
}

// The prover loads every Config<Anchor>.json; exactly the relations (two
// inputs, no output) state symmetric (the loader asserts it), so a new
// relation without the flag fails here before it fails a run.
TEST(induction_usefulness, every_config_relation_states_symmetric) {
    const std::filesystem::path dir = gl::configDirectoryFrom(gl::projectRoot(), "");
    int relations = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("Config", 0) != 0 || entry.path().extension() != ".json") continue;
        std::ifstream in(entry.path());
        ASSERT_TRUE(in.is_open());
        nlohmann::json j;
        in >> j;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!it.value().is_object() || !it.value().contains("arity")) continue;
            const nlohmann::json& spec = it.value();
            const bool relation = spec.contains("input_args") && spec["input_args"].size() == 2
                && (!spec.contains("output_args") || spec["output_args"].empty());
            ASSERT_TRUE(spec.contains("symmetric") == relation);
            if (!relation) continue;
            ASSERT_TRUE(spec["symmetric"].is_boolean());
            ++relations;
        }
    }
    ASSERT_TRUE(relations >= 9);
}

TEST(induction_usefulness, test_variable_is_its_own_last_ranked_kind) {
    const gl::WitnessName test = gl::classifyWitnessName(gl::StrSpan(std::string("test_level_6_0")));
    ASSERT_TRUE(test.kind == gl::WitnessNameKind::Test);
    ASSERT_EQ(test.level, 6);
    ASSERT_EQ(test.serial, 0);
    ASSERT_TRUE(gl::classifyWitnessName(gl::StrSpan(std::string("test_level_6"))).kind
        == gl::WitnessNameKind::Ordinary);
    ASSERT_TRUE(gl::classifyWitnessName(gl::StrSpan(std::string("test_6_0"))).kind
        == gl::WitnessNameKind::Ordinary);
    ASSERT_TRUE(gl::compareWitnessNames(gl::StrSpan(std::string("9")),
        gl::StrSpan(std::string("test_level_6_0"))) < 0);
    ASSERT_TRUE(gl::compareWitnessNames(gl::StrSpan(std::string("it_0_lev_6_1")),
        gl::StrSpan(std::string("test_level_6_0"))) < 0);
    ASSERT_TRUE(gl::compareWitnessNames(gl::StrSpan(std::string("test_level_6_0")),
        gl::StrSpan(std::string("force_lev_6_1"))) > 0);
}

// The usefulness scope is a child of main; it and its descendants are
// restricted like an integration trial, it is no induction scope although its
// payload starts with `is_`, and it holds no goal.
TEST(induction_usefulness, usefulness_scope_is_a_restricted_child_of_main) {
    using gl::ScopeSyntax;
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId main = nm.encode(std::string("main"));
    ASSERT_EQ(main, gl::NameMap::MAIN_ID);
    const gl::NameId useful = nm.encode(usefulnessScopeName());
    const gl::NameId below = nm.encodePush(useful, std::string("(implication7[a])"));
    const gl::NameId induction = nm.encodePush(main, std::string("is_(in2[marker,7,3])_8"));
    const gl::NameId trial = nm.encodePush(main, std::string("integration_int_0_lev_6_119"));
    const gl::NameId sibling = nm.encodePush(main, std::string("(implication8[a])"));
    ASSERT_EQ(nm.parentOf(useful), main);
    ASSERT_EQ(nm.decode(useful), std::string("main_boundary_is_useful"));
    ASSERT_TRUE(ScopeSyntax::isUsefulnessPayload(gl::StrSpan(std::string("is_useful"))));
    ASSERT_FALSE(ScopeSyntax::isUsefulnessPayload(gl::StrSpan(std::string("is_usefulx"))));
    ASSERT_FALSE(ScopeSyntax::isUsefulnessPayload(gl::StrSpan(std::string("is_(in2[marker,7,3])_8"))));
    ASSERT_TRUE(ScopeSyntax::atOrBelowUsefulnessScope(nm, useful));
    ASSERT_TRUE(ScopeSyntax::atOrBelowUsefulnessScope(nm, below));
    ASSERT_FALSE(ScopeSyntax::atOrBelowUsefulnessScope(nm, main));
    ASSERT_FALSE(ScopeSyntax::atOrBelowUsefulnessScope(nm, induction));
    ASSERT_FALSE(ScopeSyntax::atOrBelowUsefulnessScope(nm, trial));
    ASSERT_TRUE(ScopeSyntax::atOrBelowRestrictedScope(nm, useful));
    ASSERT_TRUE(ScopeSyntax::atOrBelowRestrictedScope(nm, below));
    ASSERT_TRUE(ScopeSyntax::atOrBelowRestrictedScope(nm, trial));
    ASSERT_FALSE(ScopeSyntax::atOrBelowRestrictedScope(nm, main));
    ASSERT_FALSE(ScopeSyntax::atOrBelowRestrictedScope(nm, sibling));
    ASSERT_FALSE(ScopeSyntax::atOrBelowRestrictedScope(nm, induction));
    ASSERT_FALSE(ScopeSyntax::isInductionScope(nm, useful));
    ASSERT_TRUE(ScopeSyntax::isInductionScope(nm, induction));
    ASSERT_FALSE(ScopeSyntax::canHoldGoal(nm, useful));
}

TEST(induction_usefulness, with_argument_at_replaces_one_slot) {
    ASSERT_EQ(gl::InductionUsefulness::withArgumentAt("(fold[1,3,4,5,11,2,9,13])", 7, "marker"),
        std::string("(fold[1,3,4,5,11,2,9,marker])"));
    ASSERT_EQ(gl::InductionUsefulness::withArgumentAt("(in3[9,9,10,4])", 0, "x"),
        std::string("(in3[x,9,10,4])"));
}

TEST(induction_usefulness, qualify_builds_row81_test) {
    gl::tests::ProverFixture ea("FTA");
    const auto tpl = gl::tests::ProofGridBuilderFixture::createAuxyImplication(ea.proofGridBuilder,
        std::string(kRow81), std::string("9"), std::string("rec"),
        ea.proofGridBuilder.findImmutableArgs(kRow81, "9"), ea.anchorInfo.name);
    gl::InductionUsefulness::Test test;
    ASSERT_TRUE(ea.inductionUsefulness.qualify(kRow81Chain, ea.anchorInfo.name, std::get<1>(tpl),
        std::get<2>(tpl), 6, test));
    ASSERT_EQ(test.key, std::string("(fold[1,3,4,5,11,2,9,marker])"));
    ASSERT_EQ(test.head, std::string("(fold[1,3,4,5,11,2,10,test_level_6_0])"));
    ASSERT_EQ(test.testVariable, std::string("test_level_6_0"));
    ASSERT_EQ(test.openSlot, 7);
    const std::vector<std::string> premises = {
        "(in2[rec,10,3])", "(sequence[1,4,2,10,11])", "(in2[10,12,11])",
        "(fold[1,3,4,5,11,2,rec,13])", "(in3[13,12,14,5])" };
    ASSERT_TRUE(test.premises == premises);
}

TEST(induction_usefulness, qualify_refuses_other_shapes) {
    gl::tests::ProverFixture ea("FTA");
    gl::InductionUsefulness::Test test;
    const std::vector<std::string> premises = { "(in2[u_rec,10,u_3])", "(fold[u_1,u_3,u_4,u_5,11,u_2,u_rec,13])" };
    // An equality head is no operator.
    ASSERT_FALSE(ea.inductionUsefulness.qualify(kRow81Chain, ea.anchorInfo.name, premises,
        "(=[10,13])", 6, test));
    // A negated head.
    ASSERT_FALSE(ea.inductionUsefulness.qualify(kRow81Chain, ea.anchorInfo.name, premises,
        "!(fold[u_1,u_3,u_4,u_5,11,u_2,10,14])", 6, test));
    // A fixed output.
    ASSERT_FALSE(ea.inductionUsefulness.qualify(kRow81Chain, ea.anchorInfo.name, premises,
        "(fold[u_1,u_3,u_4,u_5,11,u_2,10,u_14])", 6, test));
    // A head input no premise names.
    ASSERT_FALSE(ea.inductionUsefulness.qualify(kRow81Chain, ea.anchorInfo.name, premises,
        "(fold[u_1,u_3,u_4,u_5,15,u_2,10,14])", 6, test));
    // An operator whose output is not uniquely definable.
    ASSERT_FALSE(ea.inductionUsefulness.qualify(kRow81Chain, ea.anchorInfo.name, premises,
        "(nontrivialFactor[u_1,u_4,u_5,u_7,10,13])", 6, test));
    // No conjecture premise with the head's operator.
    ASSERT_FALSE(ea.inductionUsefulness.qualify(kRow81Chain, ea.anchorInfo.name, premises,
        "(quotient[u_1,u_4,u_5,10,13,14])", 6, test));
    // Two conjecture premises with the head's operator.
    std::vector<std::string> twoFolds = kRow81Chain;
    twoFolds.push_back("(fold[1,3,4,5,11,2,10,15])");
    ASSERT_FALSE(ea.inductionUsefulness.qualify(twoFolds, ea.anchorInfo.name, premises,
        "(fold[u_1,u_3,u_4,u_5,11,u_2,10,14])", 6, test));
    // The row 81 head itself qualifies with the same premises.
    ASSERT_TRUE(ea.inductionUsefulness.qualify(kRow81Chain, ea.anchorInfo.name, premises,
        "(fold[u_1,u_3,u_4,u_5,11,u_2,10,14])", 6, test));
}

// Row 81's step: the grid build plants the hypothesis premises and the head
// at the usefulness scope, disintegrates none of them, records the test and
// leaves the block active; nothing catches the head yet.
TEST(induction_usefulness, row81_step_is_armed_at_grid_build) {
    Row81Grid g;
    ASSERT_TRUE(g.step->isActive);
    ASSERT_FALSE(g.zero->isActive);
    ASSERT_TRUE(g.goal->isActive);
    ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Pending);
    ASSERT_EQ(g.step->usefulnessKinds, gl::InductionUsefulness::kHeadKind);
    ASSERT_EQ(g.step->hypothesisOwnGoalCount, 0);
    ASSERT_TRUE(g.goal->usefulnessTest == gl::Memory::UsefulnessTest::None);
    const gl::NameId scope = g.step->nameMap.lookup(usefulnessScopeName());
    ASSERT_TRUE(scope != 0);
    ASSERT_EQ(g.step->usefulnessScopeId, scope);
    ASSERT_EQ(g.step->nameMap.parentOf(scope), gl::NameMap::MAIN_ID);
    ASSERT_EQ(g.step->nameMap.decode(g.step->usefulnessHeadId),
        std::string("(fold[1,3,4,5,11,2,10,test_level_6_0])"));
    ASSERT_EQ(g.step->nameMap.decode(g.step->usefulnessKeyId),
        std::string("(fold[1,3,4,5,11,2,9,marker])"));
    ASSERT_EQ(g.step->usefulnessOpenSlot, 7);
    for (const char* row : { "(in2[rec,10,3])", "(sequence[1,4,2,10,11])", "(in2[10,12,11])",
                             "(fold[1,3,4,5,11,2,rec,13])", "(in3[13,12,14,5])",
                             "(fold[1,3,4,5,11,2,10,test_level_6_0])" })
        ASSERT_TRUE(knownAt(*g.step, row, scope));
    // Only the planted rows: no disintegration product reached the scope.
    ASSERT_EQ(rowsAt(*g.step, scope), 6);
    // The seed and the hypothesis rule stay at main.
    ASSERT_TRUE(g.step->recursionAuxyImplId != 0);
    ASSERT_TRUE(knownAt(*g.step, "(in2[rec,9,3])", gl::NameMap::MAIN_ID));
    ASSERT_FALSE(g.ea.inductionUsefulness.caught(*g.step));
}

// The equality the successor's uniqueness derives at the scope, 9 = 10, lets
// the key fold(P, 9) = marker catch the head fold(P, 10) = ?; an equality of
// other names does not.
TEST(induction_usefulness, uniqueness_join_lets_the_key_catch_the_head) {
    Row81Grid caughtGrid;
    depositAtUsefulnessScope(caughtGrid.ea, *caughtGrid.step, "(=[9,10])");
    ASSERT_TRUE(caughtGrid.ea.inductionUsefulness.caught(*caughtGrid.step));
    // The class lives at the scope only.
    ASSERT_FALSE(knownAt(*caughtGrid.step, "(=[9,10])", gl::NameMap::MAIN_ID));

    Row81Grid other;
    depositAtUsefulnessScope(other.ea, *other.step, "(=[10,12])");
    ASSERT_FALSE(other.ea.inductionUsefulness.caught(*other.step));
}

// Through burst 3 an uncaught test waits; a catch flags the block and
// queues the scope for the wipe; a settled test is not settled again.
TEST(induction_usefulness, settle_waits_through_burst_three_and_flags_a_catch) {
    Row81Grid g;
    g.ea.proofBurstNumber = gl::InductionUsefulness::kTestBursts;
    const gl::NameId scope = g.step->usefulnessScopeId;
    g.ea.inductionUsefulness.settle(*g.step);
    ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Pending);
    ASSERT_EQ(g.step->pendingWipeScopes.lookup(scope), 0);
    depositAtUsefulnessScope(g.ea, *g.step, "(=[9,10])");
    g.ea.inductionUsefulness.settle(*g.step);
    ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Caught);
    ASSERT_TRUE(g.step->pendingWipeScopes.lookup(scope) != 0);
    ASSERT_TRUE(g.step->isActive);
    g.ea.inductionUsefulness.settle(*g.step);
    ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Caught);
    // A block without a test is left alone.
    g.ea.inductionUsefulness.settle(*g.goal);
    ASSERT_TRUE(g.goal->usefulnessTest == gl::Memory::UsefulnessTest::None);
}

// After burst 3 an uncaught test ends: the scope is queued for the wipe and
// the block keeps running. The test stays open in bursts 1 to 3.
TEST(induction_usefulness, settle_ends_an_uncaught_test_after_burst_three) {
    Row81Grid g;
    ASSERT_EQ(gl::InductionUsefulness::kTestBursts, 3);
    for (int burst = 1; burst <= gl::InductionUsefulness::kTestBursts; ++burst) {
        g.ea.proofBurstNumber = burst;
        g.ea.inductionUsefulness.settle(*g.step);
        ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Pending);
        ASSERT_EQ(g.step->pendingWipeScopes.lookup(g.step->usefulnessScopeId), 0);
    }
    g.ea.proofBurstNumber = gl::InductionUsefulness::kTestBursts + 1;
    g.ea.inductionUsefulness.settle(*g.step);
    ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Done);
    ASSERT_TRUE(g.step->pendingWipeScopes.lookup(g.step->usefulnessScopeId) != 0);
    ASSERT_TRUE(g.step->isActive);
}

// The barrier switches a caught step off; its zero block stays parked and
// the goal block stays active.
TEST(induction_usefulness, barrier_switches_a_caught_step_off) {
    Row81Grid g;
    g.ea.proofBurstNumber = 1;
    depositAtUsefulnessScope(g.ea, *g.step, "(=[9,10])");
    g.ea.inductionUsefulness.settle(*g.step);
    g.ea.deactivationSweepOwed = false;
    const std::vector<gl::Memory*> bodies = { g.goal, g.step, g.zero };
    g.ea.proofBarrier.settleUselessSteps(bodies);
    ASSERT_FALSE(g.step->isActive);
    ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Done);
    ASSERT_TRUE(g.ea.deactivationSweepOwed);
    ASSERT_FALSE(g.zero->isActive);
    ASSERT_TRUE(g.goal->isActive);
    // A second barrier finds nothing caught.
    g.ea.deactivationSweepOwed = false;
    g.ea.proofBarrier.settleUselessSteps(bodies);
    ASSERT_FALSE(g.ea.deactivationSweepOwed);
}

// The switch-off names the triad; a block that already left the active set
// is reported without a second switch-off.
TEST(induction_usefulness, switch_off_reports_the_triad) {
    Row81Grid g;
    g.ea.proofBurstNumber = 1;
    depositAtUsefulnessScope(g.ea, *g.step, "(=[9,10])");
    g.ea.inductionUsefulness.settle(*g.step);
    const int original = g.ea.globalDependencies.stepBlockOriginal.at(g.step);
    g.ea.deactivationSweepOwed = false;
    const auto event = g.ea.scopeLifecycle.switchOffUselessStep(*g.step);
    ASSERT_TRUE(event.switchedOff);
    ASSERT_EQ(event.inductionVariable, std::string("9"));
    ASSERT_EQ(event.conjecture, g.ea.globalDependencies.originalAuxyMap.at(original).expr);
    ASSERT_TRUE(g.ea.deactivationSweepOwed);

    Row81Grid closed;
    closed.ea.proofBurstNumber = 1;
    depositAtUsefulnessScope(closed.ea, *closed.step, "(=[9,10])");
    closed.ea.inductionUsefulness.settle(*closed.step);
    closed.step->isActive = false;
    closed.ea.deactivationSweepOwed = false;
    const auto late = closed.ea.scopeLifecycle.switchOffUselessStep(*closed.step);
    ASSERT_FALSE(late.switchedOff);
    ASSERT_FALSE(closed.ea.deactivationSweepOwed);
    ASSERT_TRUE(closed.step->usefulnessTest == gl::Memory::UsefulnessTest::Done);
}

// A hypothesis whose head speaks about an output no planted fact ties to the
// key's input stays tested but uncaught: both weak steps are armed and active.
TEST(induction_usefulness, unrelated_head_is_armed_but_not_caught) {
    gl::tests::ProverFixture ea("Peano");
    ea.proofGridBuilder.addTheoremToMemory(kPeanoSuccessorOfSum, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* goal = blockAt(ea, { "(AnchorPeano[1,2,3,4,5,6])", "(in3[7,8,9,4])",
        "(in2[8,10,3])", "(in3[7,10,11,4])" });
    int steps = 0;
    for (const char* key : { "(in2[rec0,7,3])", "(in2[rec1,8,3])" }) {
        gl::Memory* step = ea.simpleMapStore.findChild(goal, key);
        ASSERT_TRUE(step != nullptr);
        ASSERT_TRUE(step->isActive);
        ASSERT_TRUE(step->usefulnessTest == gl::Memory::UsefulnessTest::Pending);
        ASSERT_EQ(step->nameMap.decode(step->usefulnessKeyId), std::string("(in2[8,marker,3])"));
        ASSERT_FALSE(ea.inductionUsefulness.caught(*step));
        ++steps;
    }
    ASSERT_EQ(steps, 2);
}

// The contradiction kind: a hypothesis whose premises have one instance in
// the block qualifies with no head and with its own goals, the instance's
// premises off the conjecture's chain and their marked forms. A hypothesis
// with a free variable nothing determines, one whose variable stands at an
// input, one whose operator premise the conjecture does not state, and one
// with a compound premise do not qualify; a hypothesis without free
// variables does.
TEST(induction_usefulness, qualify_takes_a_one_instance_hypothesis) {
    gl::tests::ProverFixture ea("FTA");
    gl::InductionUsefulness::Test test;
    ASSERT_TRUE(ea.inductionUsefulness.qualify(kC4LikeChain, ea.anchorInfo.name, kC4LikeHypothesis,
        "(prime[u_1,u_4,u_5,u_6,u_7,u_9])", 6, test));
    ASSERT_EQ(test.kinds, gl::InductionUsefulness::kContradictionKind);
    const std::vector<std::string> premises = {
        "(preorder[1,4,7,9])", "(in3[7,7,10,5])", "(in2[rec,10,3])", "(prime[1,4,5,6,7,rec])" };
    ASSERT_TRUE(test.premises == premises);
    const std::vector<std::string> own = { "(in2[rec,10,3])", "(prime[1,4,5,6,7,rec])", "(in2[rec,marker,3])" };
    ASSERT_TRUE(test.ownGoals == own);
    ASSERT_TRUE(test.head.empty() && test.key.empty() && test.openSlot == -1);

    const gl::InductionUsefulness& u = ea.inductionUsefulness;
    ASSERT_TRUE(u.instanceDetermined(kC4LikeChain, kC4LikeHypothesis));
    // 10 is named by no determining premise.
    ASSERT_FALSE(u.instanceDetermined(kC4LikeChain,
        { "(in2[u_rec,10,u_3])", "(prime[u_1,u_4,u_5,u_6,u_7,u_rec])" }));
    ASSERT_FALSE(ea.inductionUsefulness.qualify(kC4LikeChain, ea.anchorInfo.name,
        { "(in2[u_rec,10,u_3])", "(prime[u_1,u_4,u_5,u_6,u_7,u_rec])" },
        "(prime[u_1,u_4,u_5,u_6,u_7,u_9])", 6, test));
    // 10 at an input of the product.
    ASSERT_FALSE(u.instanceDetermined({ "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in3[7,10,9,5])" },
        { "(in3[u_7,10,u_9,u_5])", "(in2[u_rec,10,u_3])" }));
    // The conjecture does not state the product.
    std::vector<std::string> withoutProduct = kC4LikeChain;
    withoutProduct.erase(withoutProduct.begin() + 2);
    ASSERT_FALSE(u.instanceDetermined(withoutProduct, kC4LikeHypothesis));
    // A compound premise.
    ASSERT_FALSE(u.instanceDetermined(kC4LikeChain,
        { "(in3[u_7,u_7,10,u_5])", "(>[12](in2[12,10,u_3])(in[12,u_1]))" }));
    // No free variable: one instance.
    ASSERT_TRUE(u.instanceDetermined(kC4LikeChain, { "(in2[u_rec,u_10,u_3])", "!(=[u_rec,u_11])" }));
}

// The own goals: an instance premise on the conjecture's chain is the
// block's own; the others count once. A marked form is listed only where the
// install files one (one open argument of an operator): not for an atomic
// core such as `=`, and not for a premise with three open arguments.
TEST(induction_usefulness, own_goals_are_the_instance_premises_off_the_chain) {
    gl::tests::ProverFixture ea("FTA");
    const std::vector<std::string> chain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in3[7,9,10,5])", "(in2[11,10,3])" };
    const std::vector<std::string> hypothesis = { "(in3[u_7,u_9,10,u_5])", "(in2[u_rec,10,u_3])",
        "!(=[u_rec,10])", "(in3[12,10,13,u_4])", "(in2[u_rec,10,u_3])" };
    const std::vector<std::string> expected = { "(in2[rec,10,3])", "!(=[rec,10])", "(in3[12,10,13,4])",
        "(in2[rec,marker,3])" };
    ASSERT_TRUE(ea.inductionUsefulness.ownGoalsOf(chain, hypothesis) == expected);
    // Every premise on the chain: no own goal.
    ASSERT_TRUE(ea.inductionUsefulness.ownGoalsOf(chain, { "(in3[u_7,u_9,10,u_5])" }).empty());
}

// The marked forms follow the install's own classification
// (`AdmissionMemory::classifyChainElement`): an operator with one open
// argument is filed whatever its sign and whichever slot is open; a positive
// one-input compound relation is filed; a negated compound relation and a
// two-input relation without output are not.
TEST(induction_usefulness, own_goals_follow_the_install_classification) {
    gl::tests::ProverFixture ea("FTA");
    const std::vector<std::string> chain = { "(AnchorFTA[1,2,3,4,5,6,7,8])" };
    const auto marked = [&](const char* premise) {
        const std::vector<std::string> goals = ea.inductionUsefulness.ownGoalsOf(chain, { premise });
        std::vector<std::string> forms;
        for (const std::string& goal : goals)
            if (goal.find("marker") != std::string::npos) forms.push_back(goal);
        return forms;
    };
    ASSERT_TRUE(marked("!(in2[u_rec,10,u_3])") == std::vector<std::string>({ "!(in2[rec,marker,3])" }));
    ASSERT_TRUE(marked("(in2[10,u_rec,u_3])") == std::vector<std::string>({ "(in2[marker,rec,3])" }));
    ASSERT_TRUE(marked("(prime[u_1,u_4,u_5,u_6,u_7,10])")
        == std::vector<std::string>({ "(prime[1,4,5,6,7,marker])" }));
    ASSERT_TRUE(marked("!(prime[u_1,u_4,u_5,u_6,u_7,10])").empty());
    ASSERT_TRUE(marked("(preorder[u_1,u_4,10,u_rec])").empty());
    ASSERT_TRUE(marked("!(=[u_rec,10])").empty());
}

// The real install of C4's step files the marked own goal as a flagged
// algebra demand at main, spelled as `ownGoalsOf` spells it.
TEST(induction_usefulness, own_marked_goals_are_the_install_demands) {
    C4LikeGrid g;
    const std::vector<std::string> filed = hypothesisDemandTemplates(*g.step);
    int markedGoals = 0;
    for (int32_t i = 0; i < g.step->hypothesisOwnGoalCount; ++i) {
        const std::string goal = g.step->nameMap.decode(g.step->hypothesisOwnGoalIds[i]);
        if (goal.find("marker") == std::string::npos) continue;
        ++markedGoals;
        ASSERT_TRUE(std::find(filed.begin(), filed.end(), goal) != filed.end());
    }
    ASSERT_EQ(markedGoals, 1);
}

// A hypothesis with more own goals than a block records does not qualify for
// the contradiction kind; one that fits does.
TEST(induction_usefulness, more_own_goals_than_recorded_do_not_qualify) {
    gl::tests::ProverFixture ea("FTA");
    const std::vector<std::string> chain = { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(prime[1,4,5,6,7,9])" };
    const auto hypothesisOf = [](int32_t premises) {
        std::vector<std::string> hypothesis;
        for (int32_t k = 0; k < premises; ++k)
            hypothesis.push_back("!(=[u_rec,u_" + std::to_string(100 + k) + "])");
        return hypothesis;
    };
    gl::InductionUsefulness::Test test;
    ASSERT_TRUE(ea.inductionUsefulness.qualify(chain, ea.anchorInfo.name,
        hypothesisOf(gl::Memory::kMaxHypothesisOwnGoals), "(prime[u_1,u_4,u_5,u_6,u_7,u_9])", 6, test));
    ASSERT_EQ(test.kinds, gl::InductionUsefulness::kContradictionKind);
    ASSERT_EQ(static_cast<int32_t>(test.ownGoals.size()), gl::Memory::kMaxHypothesisOwnGoals);
    ASSERT_FALSE(ea.inductionUsefulness.qualify(chain, ea.anchorInfo.name,
        hypothesisOf(gl::Memory::kMaxHypothesisOwnGoals + 1), "(prime[u_1,u_4,u_5,u_6,u_7,u_9])", 6, test));
}

// A variable is determined through a chain of operator premises: 10 is the
// output of 2*m, 12 the output of 10*m, in either order of the premises;
// without the conjecture's second product 12 stays open.
TEST(induction_usefulness, a_variable_is_determined_through_two_operator_premises) {
    gl::tests::ProverFixture ea("FTA");
    const std::vector<std::string> chain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in3[7,9,10,5])", "(in3[10,9,12,5])", "(in2[11,12,3])" };
    const std::vector<std::string> hypothesis = {
        "(in3[u_7,u_9,10,u_5])", "(in3[10,u_9,12,u_5])", "(in2[u_rec,12,u_3])" };
    ASSERT_TRUE(ea.inductionUsefulness.instanceDetermined(chain, hypothesis));
    const std::vector<std::string> reversed = { hypothesis[2], hypothesis[1], hypothesis[0] };
    ASSERT_TRUE(ea.inductionUsefulness.instanceDetermined(chain, reversed));
    const std::vector<std::string> oneProduct = { chain[0], chain[1], chain[3] };
    ASSERT_FALSE(ea.inductionUsefulness.instanceDetermined(oneProduct, hypothesis));
}

// The grid build arms C4's step on x for the contradiction kind: the
// instance's new premises are planted at the usefulness scope, nothing of it
// is at main, no head is planted, the own goals are recorded, and the scope
// is not contradictory yet.
TEST(induction_usefulness, one_instance_step_is_armed_for_the_contradiction_kind) {
    C4LikeGrid g;
    ASSERT_TRUE(g.step->isActive);
    ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Pending);
    ASSERT_EQ(g.step->usefulnessKinds, gl::InductionUsefulness::kContradictionKind);
    const gl::NameId scope = g.step->nameMap.lookup(usefulnessScopeName());
    ASSERT_TRUE(scope != 0);
    ASSERT_EQ(g.step->usefulnessScopeId, scope);
    ASSERT_EQ(g.step->usefulnessHeadId, gl::NameId(0));
    ASSERT_EQ(g.step->usefulnessOpenSlot, -1);
    for (const char* row : { "(in2[rec,10,3])", "(prime[1,4,5,6,7,rec])" }) {
        ASSERT_TRUE(knownAt(*g.step, row, scope));
        ASSERT_FALSE(knownAt(*g.step, row, gl::NameMap::MAIN_ID));
    }
    const std::vector<std::string> own = { "(in2[rec,10,3])", "(prime[1,4,5,6,7,rec])", "(in2[rec,marker,3])" };
    ASSERT_EQ(g.step->hypothesisOwnGoalCount, static_cast<int32_t>(own.size()));
    for (int32_t i = 0; i < g.step->hypothesisOwnGoalCount; ++i)
        ASSERT_EQ(g.step->nameMap.decode(g.step->hypothesisOwnGoalIds[i]), own[static_cast<std::size_t>(i)]);
    ASSERT_FALSE(g.step->hypothesisRetired);
    ASSERT_FALSE(g.ea.inductionUsefulness.contradictory(*g.step));
}

// The planted instance contradicts main by a negated statement, and by an
// equality the scope's classes form against a known inequality; without the
// statement at main nothing is contradictory. The scope's equality stays at
// the scope.
TEST(induction_usefulness, planted_instance_against_main_is_contradictory) {
    {
        C4LikeGrid g;
        depositAtMain(g.ea, *g.step, "!(prime[1,4,5,6,7,rec])");
        ASSERT_TRUE(g.ea.inductionUsefulness.contradictory(*g.step));
    }
    for (const bool inequality : { false, true }) {
        C4LikeGrid g;
        depositAtUsefulnessScope(g.ea, *g.step, "(=[rec,13])");
        depositAtUsefulnessScope(g.ea, *g.step, "(=[13,11])");
        if (inequality) depositAtMain(g.ea, *g.step, "!(=[rec,11])");
        ASSERT_EQ(g.ea.inductionUsefulness.contradictory(*g.step), inequality);
        ASSERT_FALSE(knownAt(*g.step, "(=[rec,13])", gl::NameMap::MAIN_ID));
    }
}

// A contradiction of main itself is no catch: a planted row that main knows
// together with its negation, and an inequality whose sides main's own
// classes join. Each would be caught if the condition at main were dropped.
TEST(induction_usefulness, a_contradiction_of_main_itself_is_no_catch) {
    {
        C4LikeGrid g;
        depositAtMain(g.ea, *g.step, "(prime[1,4,5,6,7,rec])");
        depositAtMain(g.ea, *g.step, "!(prime[1,4,5,6,7,rec])");
        ASSERT_TRUE(knownAt(*g.step, "(prime[1,4,5,6,7,rec])", g.step->usefulnessScopeId));
        ASSERT_FALSE(g.ea.inductionUsefulness.contradictory(*g.step));
    }
    {
        C4LikeGrid g;
        depositAtMain(g.ea, *g.step, "!(=[rec,11])");
        depositAtMain(g.ea, *g.step, "(=[rec,13])");
        depositAtMain(g.ea, *g.step, "(=[13,11])");
        ASSERT_FALSE(g.ea.inductionUsefulness.contradictory(*g.step));
    }
}

// Route 3 in a block whose hypothesis is retired: a key whose every
// instruction serves a dead own goal is no demand at the probe and takes no
// fill at the commit; with the hypothesis alive the same key admits and
// fills.
TEST(induction_usefulness, route3_refuses_a_dead_goal_at_probe_and_commit) {
    for (const bool retired : { false, true }) {
        C4LikeGrid g;
        gl::Memory& block = *g.goal;
        prepareAtMain(g.ea, block, "(prime[1,4,5,6,7,rec])");
        if (retired) markRetired(block, "(prime[1,4,5,6,7,rec])");
        const gl::StrSpan expression("(in3[7,13,rec,4])", 17);
        const gl::StrSpan witness("13", 2);
        const gl::StrSpan marked("(in3[7,marker,rec,4])", 21);
        ASSERT_EQ(g.ea.admissionMemory.isAdmittedIntegration(block, expression, witness, marked,
            gl::StrSpan("main", 4), /*commit=*/false), !retired);
        g.ea.admissionMemory.isAdmittedIntegration(block, expression, witness, marked,
            gl::StrSpan("main", 4), /*commit=*/true);
        ASSERT_EQ(filledInstructions(block, "(in3[u_7,marker,u_rec,u_4])", "(prime[1,4,5,6,7,rec])") > 0,
            !retired);
    }
}

// The marker drain does not prepare a premise queued by an integration rule
// whose goal is a dead own goal; with the hypothesis alive it prepares it.
TEST(induction_usefulness, the_drain_skips_a_premise_of_a_dead_goal) {
    for (const bool retired : { false, true }) {
        gl::tests::ProverFixture ea("FTA");
            ea.parameters.trackHistory = true;
        gl::Memory& m = ea.body;
        const gl::LogicalEntity* bez1 = ea.definitions.compiledEntity(gl::StrSpan("bez1", 4));
        ASSERT_TRUE(bez1 != nullptr);
        const std::vector<std::string> args = ce::getArgs(bez1->signature);
        std::vector<gl::StrSpan> owners;
        for (const std::string& token : args) owners.emplace_back(token);
        const std::string goal = "(served[x])";
        int32_t copy = 0;
        {
            gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
            gl::ScratchScope frame(arena);
            const gl::ScratchString compact = ea.integrationBuilder.fillIntegrationCompactScratch(arena,
                gl::StrSpan(bez1->integrationImplications[0].compact), owners.data(),
                static_cast<int32_t>(owners.size()));
            gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            int32_t premiseN = 0;
            gl::StrSpan head;
            const int32_t before = m.joinRules.rules.size();
            ASSERT_TRUE(ea.compactRuleProcessor.installIntegrationCompact(m, gl::StrSpan(compact),
                gl::StrSpan("main", 4), gl::StrSpan(goal), gl::OriginTag::reformulationForIntegrationBound,
                nullptr, 0, arena, premises, gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
            // The install's first record in the pool of all rules names the rule.
            for (int32_t i = before; i < m.joinRules.rules.size() && copy == 0; ++i) {
                const gl::JoinRuleRecord record = m.joinRules.rules[i];
                if (!m.joinRules.inPool(record, gl::JoinRuleStore::kPoolAll)) continue;
                std::vector<char> data(static_cast<std::size_t>(record.dataLength));
                m.joinRules.copyData(record, data.data());
                copy = gl::LmvBlobView(data.data(), static_cast<int32_t>(data.size())).originalImplicationId();
            }
            ASSERT_TRUE(copy != 0);
        }
        ASSERT_EQ(gl::IntegrationProcessor::integrationRuleGoalOf(m, copy, gl::StrSpan("main", 4)),
            m.valueInterner.lookup(gl::StrSpan(goal)));
        if (retired) markRetired(m, goal.c_str());
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        const auto sealed = [&pages](const std::string& v) {
            return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
        };
        const gl::SealedString fixedArr[3] = { sealed("5"), sealed("a"), sealed("b") };
        m.deferredIntegrationPreps.push_back(gl::DeferredIntegrationPrep{ sealed("(in3[a,marker,b,5])"),
            gl::SealedSpan<gl::SealedString>::copyFrom(pages, fixedArr, 3), sealed("main"), copy });
        ea.admissionMemory.drainDeferredIntegrationPreps(m);
        int64_t key = 0;
        const bool prepared = gl::lookupTemplateKey(m.templateInterner, m.nameMap,
                gl::StrSpan("(in3[a,marker,b,5])", 19), gl::StrSpan("main", 4), key)
            && m.integrationPreparedMarker.lookup(key) != 0;
        ASSERT_EQ(prepared, !retired);
        m.deferredIntegrationPreps.clear();
        pages.seal();
        pages.freePages();
    }
}

// A contradiction retires only the hypothesis: its rule leaves the join
// store, its flagged algebra demands, its OR demands and its parks go, the
// hypothesis scope of its own premise is queued for the wipe. The block
// stays active with its goal, its seed and its other rules; the hypothesis
// scope of a conjecture premise stays; nothing planted reaches main or the
// outgoing mail; the test ends with its line owed.
TEST(induction_usefulness, a_retirement_takes_only_the_hypothesis) {
    C4LikeGrid g;
    gl::Memory& step = *g.step;
    // Hypothesis scopes constructed directly for the usefulness test.
    const gl::NameId ownHypothesisScope =
        step.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("_var0_rec_hypo_(prime[1,4,5,6,7,rec])"));
    const gl::NameId chainHypothesisScope =
        step.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("_var0_rec_hypo_(preorder[1,4,7,9])"));
    ASSERT_TRUE(ownHypothesisScope != 0);
    ASSERT_TRUE(chainHypothesisScope != 0);
    const std::vector<std::string> own = { "(in2[rec,10,3])", "(prime[1,4,5,6,7,rec])", "(in2[rec,marker,3])" };
    const int32_t hypothesisRule = step.recursionAuxyImplId;
    // The contradiction: main knows the negation of a planted premise. Its
    // disintegration installs rules of its own, counted before the retirement.
    depositAtMain(g.ea, step, "!(prime[1,4,5,6,7,rec])");
    const int alive = aliveRecords(step);
    const int ruleRecords = hypothesisRecords(step);
    ASSERT_TRUE(ruleRecords > 0);
    ASSERT_TRUE(hypothesisAdmissionValues(step) > 0);
    ASSERT_TRUE(ordis2DemandsOf(step, hypothesisRule) > 0);
    ASSERT_TRUE(hypothesisParks(step, own) > 0);
    const gl::NameId goal = step.nameMap.lookup(gl::StrSpan(std::string("(prime[1,4,5,6,7,9])")));
    ASSERT_TRUE(goal != 0 && step.intToBeProved.lookup(gl::packStatementKey(goal, gl::NameMap::MAIN_ID)) != 0);

    g.ea.proofBurstNumber = 5;
    g.ea.inductionUsefulness.settle(step);

    ASSERT_TRUE(step.hypothesisRetired);
    ASSERT_TRUE(step.usefulnessTest == gl::Memory::UsefulnessTest::Done);
    ASSERT_EQ(step.usefulnessKinds, 0);
    ASSERT_EQ(step.usefulnessReportOwed, 2);
    ASSERT_EQ(step.usefulnessEndBurst, 5);
    ASSERT_EQ(step.usefulnessEndRows, rowsAt(step, step.usefulnessScopeId));
    ASSERT_TRUE(step.pendingWipeScopes.lookup(step.usefulnessScopeId) != 0);
    // The block stays, with its goal, its seed and its other rules.
    ASSERT_TRUE(step.isActive);
    ASSERT_TRUE(step.intToBeProved.lookup(gl::packStatementKey(goal, gl::NameMap::MAIN_ID)) != 0);
    ASSERT_TRUE(knownAt(step, "(in2[rec,11,3])", gl::NameMap::MAIN_ID));
    ASSERT_EQ(step.recursionAuxyImplId, hypothesisRule);
    ASSERT_EQ(hypothesisRecords(step), 0);
    ASSERT_EQ(aliveRecords(step), alive - ruleRecords);
    ASSERT_TRUE(aliveRecords(step) > 0);
    // What served only the hypothesis is gone.
    ASSERT_EQ(hypothesisAdmissionValues(step), 0);
    ASSERT_EQ(ordis2DemandsOf(step, hypothesisRule), 0);
    ASSERT_EQ(hypothesisParks(step, own), 0);
    ASSERT_TRUE(queuedOrClosed(step, ownHypothesisScope));
    ASSERT_FALSE(queuedOrClosed(step, chainHypothesisScope));
    // Nothing planted reached main or the outgoing mail.
    for (const char* row : { "(in2[rec,10,3])", "(prime[1,4,5,6,7,rec])" })
        ASSERT_FALSE(knownAt(step, row, gl::NameMap::MAIN_ID));
    for (int32_t id = 1; id <= step.lbMemory.mailOut.statements_.count(); ++id)
        ASSERT_TRUE(step.lbMemory.mailOut.statements_.decodeKey(id).validityId != step.usefulnessScopeId);
}

// The retirement called directly removes the rule once and marks the block.
TEST(induction_usefulness, retire_dead_hypothesis_removes_the_rule) {
    C4LikeGrid g;
    ASSERT_TRUE(hypothesisRecords(*g.step) > 0);
    g.ea.inductionUsefulness.retireDeadHypothesis(*g.step);
    ASSERT_TRUE(g.step->hypothesisRetired);
    ASSERT_EQ(hypothesisRecords(*g.step), 0);
    ASSERT_TRUE(g.step->isActive);
}

// The park eraser called directly: the hypothesis's joint parks go and every
// other park record stays; a second call erases nothing.
TEST(induction_usefulness, retired_hypothesis_parks_are_erased_and_no_other) {
    C4LikeGrid g;
    gl::Memory& step = *g.step;
    const std::vector<std::string> own = { "(in2[rec,10,3])", "(prime[1,4,5,6,7,rec])", "(in2[rec,marker,3])" };
    const int owned = hypothesisParks(step, own);
    const int all = parkRecords(step);
    ASSERT_TRUE(owned > 0);
    step.hypothesisRetired = true;
    ASSERT_EQ(g.ea.implicationSubproofs.eraseRetiredHypothesisParks(step), owned);
    ASSERT_EQ(hypothesisParks(step, own), 0);
    ASSERT_EQ(parkRecords(step), all - owned);
    ASSERT_EQ(g.ea.implicationSubproofs.eraseRetiredHypothesisParks(step), 0);
}

// The goal-necessity check (D-731) parks the block's own goal-chain premise
// under the joint category with its goal: a retirement keeps that park and
// takes the hypothesis's goal-less joint parks.
TEST(induction_usefulness, a_necessity_park_survives_the_retirement) {
    C4LikeGrid g;
    gl::Memory& step = *g.step;
    const gl::StrSpan chain[3] = { gl::StrSpan("(coprime[u_1,u_2,u_3,u_5,u_9,u_rec])", 36),
        gl::StrSpan("(in3[u_12,u_rec,u_14,u_5])", 26), gl::StrSpan("(in3[u_11,u_rec,13,u_5])", 24) };
    ASSERT_TRUE(g.ea.integrationProcessor.deferNecessityPremise(gl::StrSpan("(coprime[1,2,3,5,9,rec])", 24),
        chain, 3, 0, step, gl::StrSpan("main", 4), gl::StrSpan("(prime[1,4,5,6,7,9])", 20)));
    ASSERT_EQ(necessityParks(step), 1);
    const std::vector<std::string> own = { "(in2[rec,10,3])", "(prime[1,4,5,6,7,rec])", "(in2[rec,marker,3])" };
    ASSERT_TRUE(hypothesisParks(step, own) > 0);
    g.ea.inductionUsefulness.retireDeadHypothesis(step);
    ASSERT_EQ(necessityParks(step), 1);
    ASSERT_EQ(hypothesisParks(step, own), 0);
}

// The gate after a retirement: a goal equal to an own goal, literally or
// through main's classes, is dead; a conjecture premise's goal is not.
TEST(induction_usefulness, a_retired_goal_is_recognised_through_the_classes) {
    C4LikeGrid g;
    gl::Memory& step = *g.step;
    ASSERT_FALSE(g.ea.canonicalTemplates.retiredHypothesisGoal(step,
        gl::StrSpan(std::string("(prime[1,4,5,6,7,rec])")), gl::NameMap::MAIN_ID));
    g.ea.inductionUsefulness.retireDeadHypothesis(step);
    const auto dead = [&](const char* goal) {
        return g.ea.canonicalTemplates.retiredHypothesisGoal(step, gl::StrSpan(std::string(goal)),
            gl::NameMap::MAIN_ID);
    };
    ASSERT_TRUE(dead("(prime[1,4,5,6,7,rec])"));
    ASSERT_TRUE(dead("(in2[rec,marker,3])"));
    ASSERT_FALSE(dead("(preorder[1,4,7,9])"));
    ASSERT_FALSE(dead("(prime[1,4,5,6,7,13])"));
    depositAtMain(g.ea, step, "(=[rec,13])");
    ASSERT_TRUE(dead("(prime[1,4,5,6,7,13])"));
}

// Under one key an instruction with a dead goal takes no fill while one with
// a live goal still fills, at the route-3 probe and at the statement fill.
TEST(induction_usefulness, a_live_goal_still_fills_under_a_dead_goals_key) {
    C4LikeGrid g;
    gl::Memory& block = *g.goal;
    prepareAtMain(g.ea, block, "(preorder[1,4,7,rec])");
    prepareAtMain(g.ea, block, "(prime[1,4,5,6,7,rec])");
    block.hypothesisOwnGoalIds[0] = block.nameMap.encode(gl::StrSpan(std::string("(prime[1,4,5,6,7,rec])")));
    block.hypothesisOwnGoalCount = 1;
    const auto admittedGoals = [&] {
        std::vector<std::string> goals;
        g.ea.admissionMemory.forEachAdmittingRouteInstruction(block, gl::StrSpan(std::string("(in3[7,marker,rec,4])")),
            gl::StrSpan("main", 4), nullptr, 0, nullptr,
            [&](gl::NameId, gl::StrSpan, gl::WorkInstruction& wi, gl::ScratchArena&) {
                goals.push_back(wi.goal().toStdString());
                return true;
            });
        return goals;
    };
    const auto has = [](const std::vector<std::string>& goals, const char* goal) {
        return std::find(goals.begin(), goals.end(), std::string(goal)) != goals.end();
    };
    const std::vector<std::string> before = admittedGoals();
    ASSERT_TRUE(has(before, "(preorder[1,4,7,rec])"));
    ASSERT_TRUE(has(before, "(prime[1,4,5,6,7,rec])"));
    block.hypothesisRetired = true;
    const std::vector<std::string> after = admittedGoals();
    ASSERT_TRUE(has(after, "(preorder[1,4,7,rec])"));
    ASSERT_FALSE(has(after, "(prime[1,4,5,6,7,rec])"));

    // The statement fill records the value in the live instruction only.
    depositAtMain(g.ea, block, "(in3[7,13,rec,4])");
    int64_t pk = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(block.templateInterner, block.nameMap,
        gl::StrSpan(std::string("(in3[u_7,marker,u_rec,u_4])")), gl::StrSpan("main", 4), pk));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    gl::ArenaIntegrationMap entries(&arena, &block.valueInterner);
    entries.buildFromCold(block.overallHashMemory.admissionMapIntegration, pk);
    int live = 0, dead = 0;
    for (int32_t e = 0; e < entries.entries.size(); ++e) {
        const std::string goal = block.valueInterner.decodeView(entries.entries[e].goalId).toStdString();
        const bool filled = entries.entries[e].valHead != -1;
        if (goal == "(preorder[1,4,7,rec])" && filled) ++live;
        if (goal == "(prime[1,4,5,6,7,rec])" && filled) ++dead;
    }
    ASSERT_TRUE(live > 0);
    ASSERT_EQ(dead, 0);
}

// The shared route-3 gate reads the dead-goal reason and the served reason:
// either refuses, an instruction that is both is refused, and a goal that is
// neither passes, before and after the retirement.
TEST(induction_usefulness, the_route3_gate_reads_the_dead_goal_and_the_served_reasons) {
    C4LikeGrid g;
    gl::Memory& step = *g.step;
    const gl::IntegrationForbiddenSets unbound;
    const auto refuses = [&](const char* goal, const char* markedGoal) {
        return g.ea.admissionMemory.route3BaseGatesRefuse(step, gl::NameMap::MAIN_ID, unbound,
            gl::StrSpan(std::string(goal)), gl::StrSpan(), /*checkCross=*/false, /*checkShared=*/false,
            nullptr, 0, nullptr, gl::StrSpan(std::string(markedGoal)));
    };
    // The seed (in2[rec,11,3]) at main serves the successor of rec.
    ASSERT_TRUE(g.ea.admissionMemory.instructionGoalServed(step, gl::StrSpan(std::string("(in2[rec,marker,3])")),
        gl::NameMap::MAIN_ID));
    ASSERT_TRUE(refuses("(in2[rec,10,3])", "(in2[rec,marker,3])"));
    ASSERT_FALSE(refuses("(in2[rec,10,3])", ""));
    ASSERT_FALSE(refuses("(preorder[1,4,7,9])", "(preorder[1,4,7,9])"));
    g.ea.inductionUsefulness.retireDeadHypothesis(step);
    ASSERT_TRUE(refuses("(in2[rec,10,3])", ""));
    ASSERT_TRUE(refuses("(in2[rec,10,3])", "(in2[rec,marker,3])"));
    ASSERT_TRUE(refuses("(preorder[1,4,7,9])", "(in2[rec,marker,3])"));
    ASSERT_FALSE(refuses("(preorder[1,4,7,9])", "(preorder[1,4,7,9])"));
}

// A version known only at the usefulness scope serves nothing at main: the
// planted product names 10 there, so the marked product is served at the
// scope and not at main, until main knows a version of its own.
TEST(induction_usefulness, a_planted_version_serves_nothing_at_main) {
    C4LikeGrid g;
    gl::Memory& step = *g.step;
    const std::string productText = "(in3[7,7,marker,5])";
    const gl::StrSpan product(productText);
    ASSERT_TRUE(knownAt(step, "(in3[7,7,10,5])", step.usefulnessScopeId));
    ASSERT_FALSE(knownAt(step, "(in3[7,7,10,5])", gl::NameMap::MAIN_ID));
    ASSERT_TRUE(g.ea.admissionMemory.instructionGoalServed(step, product, step.usefulnessScopeId));
    ASSERT_FALSE(g.ea.admissionMemory.instructionGoalServed(step, product, gl::NameMap::MAIN_ID));
    depositAtMain(g.ea, step, "(in3[7,7,13,5])");
    ASSERT_TRUE(g.ea.admissionMemory.instructionGoalServed(step, product, gl::NameMap::MAIN_ID));
}

// A retired step block runs a whole standard processing call with the
// sweeps of served int scopes and superseded candidates: no assert, the
// queued hypothesis scope is wiped once, the chain premise's scope stays, the
// block stays active.
TEST(induction_usefulness, a_retired_step_runs_the_retirement_sweeps) {
    C4LikeGrid g;
    gl::Memory& step = *g.step;
    const gl::NameId own =
        step.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("_var0_rec_hypo_(prime[1,4,5,6,7,rec])"));
    const gl::NameId chain =
        step.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("_var0_rec_hypo_(preorder[1,4,7,9])"));
    ASSERT_TRUE(own != 0 && chain != 0);
    g.ea.proofBurstNumber = 3;
    depositAtMain(g.ea, step, "!(prime[1,4,5,6,7,rec])");
    g.ea.inductionUsefulness.settle(step);
    ASSERT_TRUE(step.hypothesisRetired);
    ASSERT_TRUE(step.pendingWipeScopes.lookup(own) != 0);
    g.ea.proofBurstNumber = 4;
    g.ea.logicBlockOperations.standardProcessing(step, nullptr,
        step.sameIterationInternalMail, step.nextIterationInternalMail, -1);
    ASSERT_TRUE(step.isActive);
    ASSERT_TRUE(step.intValidityNamesToFilter.contains(own));
    ASSERT_EQ(step.pendingWipeScopes.lookup(own), 0);
    ASSERT_FALSE(queuedOrClosed(step, chain));
}

// Without a contradiction the kind stays open through its twenty bursts and
// then ends: the line is owed with the burst and the scope's rows, the scope
// is queued for the wipe, and the step keeps running with its hypothesis.
TEST(induction_usefulness, the_contradiction_window_is_twenty_bursts) {
    C4LikeGrid g;
    ASSERT_EQ(gl::InductionUsefulness::kContradictionTestBursts, 20);
    for (int burst = 1; burst <= gl::InductionUsefulness::kContradictionTestBursts; ++burst) {
        g.ea.proofBurstNumber = burst;
        g.ea.inductionUsefulness.settle(*g.step);
        ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Pending);
        ASSERT_EQ(g.step->pendingWipeScopes.lookup(g.step->usefulnessScopeId), 0);
        ASSERT_EQ(g.step->usefulnessReportOwed, 0);
    }
    g.ea.proofBurstNumber = gl::InductionUsefulness::kContradictionTestBursts + 1;
    g.ea.inductionUsefulness.settle(*g.step);
    ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Done);
    ASSERT_EQ(g.step->usefulnessReportOwed, 1);
    ASSERT_EQ(g.step->usefulnessEndBurst, 21);
    ASSERT_EQ(g.step->usefulnessEndRows, rowsAt(*g.step, g.step->usefulnessScopeId));
    ASSERT_EQ(gl::InductionUsefulness::usefulnessScopeRows(*g.step), rowsAt(*g.step, g.step->usefulnessScopeId));
    ASSERT_TRUE(g.step->usefulnessEndRows > 0);
    ASSERT_TRUE(g.step->pendingWipeScopes.lookup(g.step->usefulnessScopeId) != 0);
    ASSERT_TRUE(g.step->isActive);
    ASSERT_FALSE(g.step->hypothesisRetired);
    ASSERT_TRUE(hypothesisRecords(*g.step) > 0);
}

// The barrier writes the retirement's lines and keeps the step active; a
// second barrier owes nothing.
TEST(induction_usefulness, barrier_keeps_a_retired_step_active) {
    C4LikeGrid g;
    g.ea.proofBurstNumber = 4;
    depositAtMain(g.ea, *g.step, "!(prime[1,4,5,6,7,rec])");
    g.ea.inductionUsefulness.settle(*g.step);
    ASSERT_EQ(g.step->usefulnessReportOwed, 2);
    g.ea.deactivationSweepOwed = false;
    g.ea.proofBarrier.settleUselessSteps({ g.goal, g.step });
    ASSERT_TRUE(g.step->isActive);
    ASSERT_TRUE(g.goal->isActive);
    ASSERT_EQ(g.step->usefulnessReportOwed, 0);
    ASSERT_FALSE(g.ea.deactivationSweepOwed);
    ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Done);
    g.ea.proofBarrier.settleUselessSteps({ g.goal, g.step });
    ASSERT_TRUE(g.step->isActive);
    ASSERT_FALSE(g.ea.deactivationSweepOwed);
}

// The triad's description names the step's conjecture and variable and
// changes nothing.
TEST(induction_usefulness, describe_usefulness_step_names_the_triad) {
    C4LikeGrid g;
    const auto event = g.ea.scopeLifecycle.describeUsefulnessStep(*g.step);
    const int original = g.ea.globalDependencies.stepBlockOriginal.at(g.step);
    ASSERT_EQ(event.inductionVariable, std::string("11"));
    ASSERT_EQ(event.conjecture, g.ea.globalDependencies.originalAuxyMap.at(original).expr);
    ASSERT_FALSE(event.switchedOff);
    ASSERT_TRUE(g.step->isActive);
    ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Pending);
}

// A test of both kinds: a head catch switches the step off and ends the
// contradiction kind with it; a contradiction catch retires the hypothesis
// while the head kind stays open; after burst 3 the head kind closes and the
// contradiction kind stays open.
TEST(induction_usefulness, a_test_of_both_kinds_ends_by_either) {
    const uint8_t both = gl::InductionUsefulness::kHeadKind | gl::InductionUsefulness::kContradictionKind;
    {
        Row81Grid g;
        g.step->usefulnessKinds = both;
        g.ea.proofBurstNumber = 2;
        depositAtUsefulnessScope(g.ea, *g.step, "(=[9,10])");
        g.ea.inductionUsefulness.settle(*g.step);
        ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Caught);
        ASSERT_EQ(g.step->usefulnessReportOwed, 3);
        ASSERT_FALSE(g.step->hypothesisRetired);
        g.ea.proofBarrier.settleUselessSteps({ g.goal, g.step });
        ASSERT_FALSE(g.step->isActive);
        ASSERT_EQ(g.step->usefulnessReportOwed, 0);
    }
    {
        Row81Grid g;
        g.step->usefulnessKinds = both;
        g.ea.proofBurstNumber = 2;
        depositAtMain(g.ea, *g.step, "!(in2[10,12,11])");
        g.ea.inductionUsefulness.settle(*g.step);
        ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Pending);
        ASSERT_TRUE(g.step->hypothesisRetired);
        ASSERT_EQ(g.step->usefulnessKinds, gl::InductionUsefulness::kHeadKind);
        ASSERT_EQ(g.step->usefulnessReportOwed, 2);
        ASSERT_EQ(g.step->pendingWipeScopes.lookup(g.step->usefulnessScopeId), 0);
        ASSERT_TRUE(g.step->isActive);
    }
    {
        Row81Grid g;
        g.step->usefulnessKinds = both;
        g.ea.proofBurstNumber = gl::InductionUsefulness::kTestBursts + 1;
        g.ea.inductionUsefulness.settle(*g.step);
        ASSERT_TRUE(g.step->usefulnessTest == gl::Memory::UsefulnessTest::Pending);
        ASSERT_EQ(g.step->usefulnessKinds, gl::InductionUsefulness::kContradictionKind);
        ASSERT_EQ(g.step->pendingWipeScopes.lookup(g.step->usefulnessScopeId), 0);
    }
}

// The Peano row x = y, y * x = 0 -> 0 = y: its step on x has a hypothesis
// without a free variable, so the contradiction kind tests it. After the
// retirement the step is still the case block it is: active, with its goal
// and its seed, and a rule firing on the seed s(rec) = x that derives the goal
// at main closes it; the goal's history row is that firing.
TEST(induction_usefulness, a_retired_step_still_closes_its_goal_as_a_case_block) {
    gl::tests::ProverFixture ea("Peano");
    ea.proofGridBuilder.addTheoremToMemory(kPeanoCaseRow, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* goal = blockAt(ea, { "(AnchorPeano[1,2,3,4,5,6])", "(=[7,8])", "(in3[8,7,2,5])" });
    gl::Memory* step = nullptr;
    ea.simpleMapStore.forEachChild(goal, [&](const gl::StrSpan& k, gl::Memory* child) {
        const std::string key = k.toStdString();
        if (key.rfind("(in2[rec", 0) == 0 && key.size() > 6 && key.compare(key.size() - 6, 6, ",7,3])") == 0)
            step = child;
    });
    ASSERT_TRUE(step != nullptr);
    ASSERT_TRUE((step->usefulnessKinds & gl::InductionUsefulness::kContradictionKind) != 0);
    ASSERT_TRUE(knownAt(*step, "(=[rec,8])", step->usefulnessScopeId));
    const gl::NameId head = step->nameMap.lookup(gl::StrSpan(std::string("(=[2,8])")));
    ASSERT_TRUE(head != 0 && step->intToBeProved.lookup(gl::packStatementKey(head, gl::NameMap::MAIN_ID)) != 0);

    ea.proofBurstNumber = 2;
    depositAtMain(ea, *step, "!(=[rec,8])");
    ea.inductionUsefulness.settle(*step);
    ASSERT_TRUE(step->hypothesisRetired);
    ASSERT_TRUE(step->isActive);
    ASSERT_EQ(hypothesisRecords(*step), 0);
    ASSERT_TRUE(step->intToBeProved.lookup(gl::packStatementKey(head, gl::NameMap::MAIN_ID)) != 0);
    ASSERT_TRUE(knownAt(*step, "(in2[rec,7,3])", gl::NameMap::MAIN_ID));

    // A rule over the seed's shape whose head is the goal: s(a) = b -> 0 = y.
    const gl::NameId seedId = step->nameMap.lookup(gl::StrSpan(std::string("(in2[rec,7,3])")));
    const gl::IntEncodedExpr* seed = nullptr;
    for (int32_t i = 0; i < step->intEncodedStatements.size() && seed == nullptr; ++i)
        if (step->intEncodedStatements[i].originalId == seedId
            && step->intEncodedStatements[i].validityId == gl::NameMap::MAIN_ID)
            seed = &step->intEncodedStatements[i];
    ASSERT_TRUE(seed != nullptr);
    const gl::IntEncodedExpr* premises[1] = { seed };
    const int32_t valueId = step->ruleInterner.encode(gl::StrSpan(std::string("(=[u_2,u_8])")));
    const int32_t ruleId = step->ruleInterner.encode(gl::StrSpan(std::string("(>[1,2](in2[1,2,u_3])(=[u_2,u_8]))")));
    gl::ScratchArena& genArena = gl::genScratchArenas().forSlot(0);
    const gl::ArenaOffset mark = genArena.cursor();
    int32_t blobLength = 0;
    const char* blob = gl::serializeLmvIdsBlob(genArena, valueId, false, nullptr, 0, nullptr, 0,
        ruleId, gl::NameMap::MAIN_ID, nullptr, 0, gl::RuleJustification::implication,
        false, true, false, false, blobLength);
    const gl::LmvBlobView lmv(blob, blobLength);
    gl::StrReplacement pairs[2];
    pairs[0].key = gl::StrSpan("1", 1);
    pairs[0].value = gl::StrSpan("rec", 3);
    pairs[1].key = gl::StrSpan("2", 1);
    pairs[1].value = gl::StrSpan("7", 1);
    gl::FiringPremises fp;
    ASSERT_TRUE(ea.ruleEvaluator.prepareFiringPremises(*step, premises, 1, genArena, fp));
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    ea.ruleEvaluator.fireRuleRecord(*step, fp, lmv, step->ruleInterner, false, pairs, 2, 0u, pages, false);
    pages.seal();
    gl::SealedPageSet* parts[1] = { &pages };
    ea.ruleEvaluator.applyFiringRecords(*step, parts, 1);
    pages.freePages();
    genArena.popTo(mark);

    ea.logicBlockOperations.standardProcessing(*step, nullptr,
        step->sameIterationInternalMail, step->nextIterationInternalMail, -1);
    ASSERT_EQ(step->intToBeProved.lookup(gl::packStatementKey(head, gl::NameMap::MAIN_ID)), 0);
    int64_t originKey = 0;
    ASSERT_TRUE(gl::lookupOriginKey(step->originInterner, "(=[2,8])", "main", originKey));
    ASSERT_TRUE(step->exprOriginMap.lookup(originKey) != 0);
    ASSERT_TRUE(step->exprOriginMap.recordAt(step->exprOriginMap.lookup(originKey), 0).first
        == gl::OriginTag::implication);
}

// The value erasers take only what they select: the hypothesis's flagged
// algebra values, one source's OR demands, and a key left empty leaves.
TEST(induction_usefulness, value_erasers_take_only_what_they_select) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& m = ea.body;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    auto& algebra = m.overallHashMemory.admissionMap;
    const int64_t pk = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(in2[rec,marker,3])", "main");
    const int32_t keyIds[1] = { m.valueInterner.encode("(in2[rec,10,3])") };
    gl::insertAdmissionIdsBlob(algebra, pk, 1, 2,
        static_cast<uint8_t>(gl::kAdmissionRecursionFlag | gl::kAdmissionInductionHypothesisFlag),
        keyIds, 1, nullptr, 0, m.valueInterner, arena);
    gl::insertAdmissionIdsBlob(algebra, pk, 3, 1, 0, nullptr, 0, nullptr, 0, m.valueInterner, arena);
    ASSERT_EQ(algebra.runLen(algebra.lookup(pk)), 2);
    ASSERT_EQ(gl::eraseInductionHypothesisAdmissionValues(algebra, pk, arena), 1);
    ASSERT_EQ(algebra.runLen(algebra.lookup(pk)), 1);
    ASSERT_EQ(gl::eraseInductionHypothesisAdmissionValues(algebra, pk, arena), 0);
    // The generic eraser by a predicate of the value: the last value leaves
    // and takes its key along.
    ASSERT_EQ(gl::eraseColdBlobValuesIf(algebra, pk, arena, [](const char* bytes, int32_t length) {
        return gl::AdmissionValueBlobView(bytes, length).depth() == 3;
    }), 1);
    ASSERT_EQ(algebra.lookup(pk), 0);
    // A goal back tracking value is no hypothesis value.
    const int64_t other = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(in3[7,marker,8,4])", "main");
    gl::insertAdmissionIdsBlob(algebra, other, 1, 1, gl::kAdmissionGoalBacktrackFlag, nullptr, 0, nullptr, 0,
        m.valueInterner, arena);
    ASSERT_EQ(gl::eraseInductionHypothesisAdmissionValues(algebra, other, arena), 0);
    ASSERT_EQ(gl::eraseGoalBacktrackAdmissionValues(algebra, other, arena), 1);
    ASSERT_EQ(algebra.lookup(other), 0);

    auto& demands = m.overallHashMemory.admissionMapOrdis2;
    const int64_t demand = gl::mintTemplateKey(m.templateInterner, m.nameMap, "(preorder[1,4,7,9])", "main");
    const int32_t hypothesis = m.ruleInterner.encode("(>[]hypothesis(h[1]))");
    const int32_t rule = m.ruleInterner.encode("(>[]dummy(d[1]))");
    const int level[] = { 0 };
    gl::insertAdmissionOrdis2IdsBlob(demands, demand, hypothesis, nullptr, 0, m.ruleInterner, arena);
    gl::insertAdmissionOrdis2IdsBlob(demands, demand, rule, level, 1, m.ruleInterner, arena);
    ASSERT_EQ(demands.runLen(demands.lookup(demand)), 2);
    ASSERT_EQ(gl::eraseOrdis2DemandValuesOfSource(demands, demand, hypothesis, arena), 1);
    ASSERT_EQ(demands.runLen(demands.lookup(demand)), 1);
    ASSERT_EQ(gl::eraseOrdis2DemandValuesOfSource(demands, demand, hypothesis, arena), 0);
    ASSERT_EQ(gl::eraseOrdis2DemandValuesOfSource(demands, demand, rule, arena), 1);
    ASSERT_EQ(demands.lookup(demand), 0);
}

// A planted equality premise in `main_boundary_is_useful` rewrites the planted
// head at the statement door before `InductionUsefulness::arm` runs; `arm`
// looks up the canonical form at that scope rather than the raw string, both
// directly and when `ProofGridBuilder::addTheoremToMemory` arms a Peano step.
TEST(induction_usefulness, arm_resolves_head_canonicalized_by_planted_equality) {
    gl::tests::ProverFixture eaDirect("Peano");
    gl::Memory& step = eaDirect.body;
    const gl::NameId scope = step.nameMap.encodePush(gl::NameMap::MAIN_ID,
        gl::StrSpan(gl::ScopeSyntax::kUsefulnessScopePayload,
            static_cast<int32_t>(sizeof(gl::ScopeSyntax::kUsefulnessScopePayload) - 1)));
    ASSERT_TRUE(scope != 0);

    gl::InductionUsefulness::Test test;
    test.kinds = gl::InductionUsefulness::kHeadKind;
    test.premises = { "(=[2,rec])" };
    test.head = "(in3[rec,2,test_level_4_0,4])";
    test.key = "(in3[2,7,marker,4])";
    test.openSlot = 2;

    const int lvRun[1] = { step.level };
    const gl::TransientOrigin testOrigin{ true, gl::OriginTag::recursion, nullptr, 0 };
    eaDirect.statementMemory.addExprToMemoryBlock(gl::StrSpan(test.premises[0]), step, 0, 0, lvRun, 1,
        testOrigin, -1, -1, usefulnessScopeName(), true);
    eaDirect.statementMemory.addExprToMemoryBlock(gl::StrSpan(test.head), step, 0, 0, lvRun, 1,
        testOrigin, -1, -1, usefulnessScopeName(), true);
    eaDirect.inductionUsefulness.arm(step, test);

    ASSERT_EQ(step.nameMap.decode(step.usefulnessHeadId), std::string("(in3[2,2,test_level_4_0,4])"));
    ASSERT_TRUE(knownAt(step, "(in3[2,2,test_level_4_0,4])", scope));
    depositAtUsefulnessScope(eaDirect, step, "(=[2,7])");
    ASSERT_TRUE(eaDirect.inductionUsefulness.caught(step));

    // Also verify the full grid build on a theorem whose step head contains an
    // induction variable equated to an anchor constant in a premise.
    gl::tests::ProverFixture ea("Peano");
    const char* const kEqHeadTheorem =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in3[2,7,8,4])(>[](=[2,7])(in3[7,2,8,4]))))";
    ea.proofGridBuilder.addTheoremToMemory(kEqHeadTheorem, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* goal = blockAt(ea, { "(AnchorPeano[1,2,3,4,5,6])", "(in3[2,7,8,4])", "(=[2,7])" });
    gl::Memory* armedStep = ea.simpleMapStore.findChild(goal, "(in2[rec0,7,3])");
    ASSERT_TRUE(armedStep != nullptr);
    ASSERT_TRUE(armedStep->usefulnessTest == gl::Memory::UsefulnessTest::Pending);
    ASSERT_TRUE((armedStep->usefulnessKinds & gl::InductionUsefulness::kHeadKind) != 0);
    ASSERT_EQ(armedStep->nameMap.decode(armedStep->usefulnessHeadId),
        std::string("(in3[2,2,test_level_3_0,4])"));
    ASSERT_TRUE(knownAt(*armedStep, armedStep->nameMap.decode(armedStep->usefulnessHeadId), armedStep->usefulnessScopeId));
}
