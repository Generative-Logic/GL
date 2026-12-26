/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "isolated_test_directory.hpp"
#include "hashburst_dump_expected.hpp"
#include "../infra/hashburst_dump.hpp"
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

TEST(hashburst_dump, preserves_entry_exit_order_and_first_entry_definition_section) {
    gl::tests::IsolatedTestDirectory directory("hashburst_dump_test");
    gl::Memory root;
    gl::Memory block;
    ((block).parentMemory) = &root;
    block.setExprKey("(fixture[u_1])");
    ((block).level) = 0;
    ((block).startInt) = 7;
    const gl::EncodedExpression statement("(p[a])", "main");
    ((block).intEncodedStatements).push_back(gl::encodeExpression(statement, ((block).nameMap)));
    const auto goal = ((block).nameMap).encode("(q[a])");
    ((block).intToBeProved).insertSorted(gl::packStatementKey(goal, gl::NameMap::MAIN_ID), 0);
    gl::CompiledExpressionMap compiled;
    compiled["p"] = gl::LogicalEntity("atomic", {""}, "(p[u_1])", 1);
    compiled["q"] = gl::LogicalEntity("atomic", {""}, "(q[u_1])", 1);
    compiled["orFixture"] = gl::LogicalEntity("or", {"(p[u_1])", "(q[u_1])"}, "(orFixture[u_1])", 1);
    ASSERT_FALSE(gl::hashburst_dump::isTargetLB(block));
    std::filesystem::create_directories(".debug");
    gl::hashburst_dump::dumpEntry(block, compiled);
    gl::hashburst_dump::dumpExit(block);
    ((block).startInt) = 9;
    ((block).intEncodedStatements).push_back(gl::encodeExpression(
        gl::EncodedExpression("!(q[a])", "main"), ((block).nameMap)));
    gl::hashburst_dump::dumpEntry(block, compiled);
    gl::hashburst_dump::dumpExit(block);
    std::ifstream input(".debug/hashburst_trace.txt");
    ASSERT_TRUE(input.is_open());
    const std::string dump((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    std::string expected;
    for (const char* part : gl::tests::expectedHashburstDumpParts) expected += part;
    ASSERT_EQ(dump, expected);
    const auto firstEntry = dump.find("=== HASHBURST ENTRY #1");
    const auto firstExit = dump.find("=== HASHBURST EXIT #1");
    const auto secondEntry = dump.find("=== HASHBURST ENTRY #2");
    const auto secondExit = dump.find("=== HASHBURST EXIT #2");
    ASSERT_TRUE(secondExit != std::string::npos);
    ASSERT_TRUE(firstEntry != std::string::npos && firstEntry < firstExit);
    ASSERT_TRUE(firstExit < secondEntry && secondEntry < secondExit);
    const auto definitions = dump.find("-- compiledExpressions");
    ASSERT_TRUE(definitions != std::string::npos && definitions < firstExit);
    ASSERT_TRUE(dump.find("-- compiledExpressions", definitions + 1) == std::string::npos);
    ASSERT_TRUE(dump.find("-- counters: startInt=7") != std::string::npos);
    ASSERT_TRUE(dump.find("-- counters: startInt=9", secondEntry) != std::string::npos);
    ASSERT_TRUE(dump.find("(p[a]) | v=main") != std::string::npos);
    ASSERT_TRUE(dump.find("(q[a]) | v=main") != std::string::npos);
}

// recordPhase2Upload buffers the target block's upload: the rows sent to the
// device and the rows with a premise core that the premise patterns held back
// (rows without a premise core are only counted); writePhase2Uploads writes
// them as the EXIT section and empties the buffer, so the next section is the
// zero-upload header.
TEST(hashburst_dump, phase2_upload_section_lists_sent_and_withheld_rows) {
    gl::tests::IsolatedTestDirectory directory("hashburst_dump_upload_test");
    gl::Memory block;
    gl::NameMap& names = ((block).nameMap);
    for (const char* text : { "(p[a])", "(p[b])", "(q[c])", "!(p[d])" }) {
        ((block).intEncodedStatements).push_back(gl::encodeExpression(
            gl::EncodedExpression(text, "main"), names));
    }
    // Only the positive p core is a premise core.
    std::vector<uint8_t> coreUsed(static_cast<std::size_t>(names.nameCount()) + 1, 0);
    coreUsed[static_cast<std::size_t>(names.lookup(gl::StrSpan("p", 1)))] = 1;
    const gl::NameId sent[1] = { 1 };
    gl::hashburst_dump::recordPhase2Upload(block, sent, 1, coreUsed.data(), coreUsed.size());
    std::filesystem::create_directories(".debug");
    {
        std::ofstream f(".debug/upload_section.txt");
        ASSERT_TRUE(f.is_open());
        gl::hashburst_dump::writePhase2Uploads(f);
        gl::hashburst_dump::writePhase2Uploads(f);
    }
    std::ifstream input(".debug/upload_section.txt");
    ASSERT_TRUE(input.is_open());
    const std::string section((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    ASSERT_EQ(section, std::string(
        "-- phase2.statementUpload (1 uploads, 1 sent, 1 withheld by the premise patterns):\n"
        "  upload #1: 4 rows, 1 sent, 1 withheld, 2 without a premise core\n"
        "  withheld [0] (p[a]) | v=main\n"
        "  sent [1] (p[b]) | v=main\n"
        "-- phase2.statementUpload (0 uploads, 0 sent, 0 withheld by the premise patterns):\n"));
}

// An admission-integration instruction line carries the instruction's path
// list when it has one (D-529) and ends with its original goal
// (D-777).
TEST(hashburst_dump, integration_instruction_line_carries_its_path_list) {
    gl::tests::IsolatedTestDirectory directory("hashburst_dump_path_test");
    gl::Memory root;
    gl::Memory block;
    ((block).parentMemory) = &root;
    block.setExprKey("(fixture[u_1])");
    gl::ValueInterner& values = ((block).valueInterner);
    const int64_t pk = gl::mintTemplateKey(((block).templateInterner), ((block).nameMap),
        "(in2[u_a,marker,3])", "main");
    gl::IntInstruction listed;
    gl::IntLogicalEntity entity;
    entity.category = values.encode("atomic");
    entity.signature = values.encode("(in2[u_a,marker,3])");
    entity.elements = { values.encode("u_a"), values.encode("marker"), values.encode("3") };
    entity.arity = 3;
    entity.definedSet = values.encode("N");
    listed.data.push_back(entity);
    listed.markedGoal = values.encode("(fold[a,marker])");
    listed.goal = values.encode("(power[c,n,marker])");
    listed.pathVariables = values.encode("[R,rec]");
    gl::IntInstruction plain = listed;
    plain.markedGoal = values.encode("(sum[a,marker])");
    plain.goal = plain.markedGoal;
    plain.pathVariables = 0;
    auto& integration = ((block).overallHashMemory).admissionMapIntegration;
    gl::IntegrationEntryMap entries = gl::admissionIntegrationRecordsAt(integration, pk, values);
    gl::payloadAt(entries, listed, values);
    gl::payloadAt(entries, plain, values);
    integration.assignRun(pk, gl::flattenIntegrationEntryMap(entries));
    std::filesystem::create_directories(".debug");
    gl::hashburst_dump::dumpExit(block);
    std::ifstream input(".debug/hashburst_trace.txt");
    ASSERT_TRUE(input.is_open());
    const std::string dump((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    ASSERT_TRUE(dump.find("] markedGoal=(fold[a,marker]) | data.size=1 | payload=0 | path=[R,rec]"
        " | goal=(power[c,n,marker])\n") != std::string::npos);
    ASSERT_TRUE(dump.find("] markedGoal=(sum[a,marker]) | data.size=1 | payload=0 | goal=(sum[a,marker])\n")
        != std::string::npos);
}

// An admission value line ends with whether goal back tracking filed the value
// (D-1015): an ordinary value prints `goalBacktrack=0`, a
// goal back tracking value `goalBacktrack=1`, in the block's admission map
// section and in the overall hash memory's.
TEST(hashburst_dump, admission_value_line_carries_the_goal_backtrack_bit) {
    gl::tests::IsolatedTestDirectory directory("hashburst_dump_goal_backtrack_test");
    gl::Memory root;
    gl::Memory block;
    ((block).parentMemory) = &root;
    block.setExprKey("(fixture[u_1])");
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ValueInterner& values = ((block).valueInterner);
    auto& admissions = ((block).overallHashMemory).admissionMap;
    const int32_t chain = values.encode("(in3[2,3,9,4])");
    const int64_t ordinary = gl::mintTemplateKey(((block).templateInterner), ((block).nameMap),
        "(in3[2,3,marker,4])", "main");
    const int64_t flagged = gl::mintTemplateKey(((block).templateInterner), ((block).nameMap),
        "(in3[2,4,marker,4])", "main");
    gl::insertAdmissionIdsBlob(admissions, ordinary, 2, 3, 0, &chain, 1, nullptr, 0, values, arena);
    gl::insertAdmissionIdsBlob(admissions, flagged, 2, 3, gl::kAdmissionGoalBacktrackFlag,
        nullptr, 0, nullptr, 0, values, arena);
    std::filesystem::create_directories(".debug");
    gl::hashburst_dump::dumpExit(block);
    std::ifstream input(".debug/hashburst_trace.txt");
    ASSERT_TRUE(input.is_open());
    const std::string dump((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const auto occurrences = [&dump](const std::string& line) {
        int32_t n = 0;
        for (std::size_t at = dump.find(line); at != std::string::npos; at = dump.find(line, at + 1)) ++n;
        return n;
    };
    ASSERT_EQ(occurrences("-- overallHashMemory.admissionMap (2):\n"), 2);
    ASSERT_EQ(occurrences("    [0] key={(in3[2,3,9,4]) } remainingArgs={} maxDepth=2 maxSec=3 flag=0"
        " goalBacktrack=0\n"), 2);
    ASSERT_EQ(occurrences("    [0] key={} remainingArgs={} maxDepth=2 maxSec=3 flag=0 goalBacktrack=1\n"), 2);
    ASSERT_EQ(occurrences(" flag=0\n"), 0);
}

// A subproof park's line ends with the goal its instruction serves
// (D-777).
TEST(hashburst_dump, subproof_park_line_carries_its_goal) {
    gl::tests::IsolatedTestDirectory directory("hashburst_dump_park_goal_test");
    gl::Memory root;
    gl::Memory block;
    ((block).parentMemory) = &root;
    block.setExprKey("(fixture[u_1])");
    gl::ValueInterner& values = ((block).valueInterner);
    const int64_t pk = gl::mintTemplateKey(((block).templateInterner), ((block).nameMap),
        "(in2[u_1,u_2,u_3])", "main");
    gl::IntInstruction park;
    gl::IntLogicalEntity entity;
    entity.category = values.encode("implication");
    entity.signature = values.encode("(implication90[u_1,u_2])");
    entity.elements = { values.encode("(=[u_1,X])"), values.encode("(=[u_2,X])") };
    entity.arity = 2;
    entity.definedSet = values.encode("N");
    park.data.push_back(entity);
    park.markedGoal = values.encode("(goal90[1,2])");
    park.goal = values.encode("(power[c,n,15])");
    auto& parks = ((block).overallHashMemory).rejectedMapSubproof;
    gl::IntegrationEntryMap entries = gl::admissionIntegrationRecordsAt(parks, pk, values);
    gl::payloadAt(entries, park, values);
    parks.assignRun(pk, gl::flattenIntegrationEntryMap(entries));
    std::filesystem::create_directories(".debug");
    gl::hashburst_dump::dumpExit(block);
    std::ifstream input(".debug/hashburst_trace.txt");
    ASSERT_TRUE(input.is_open());
    const std::string dump((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    ASSERT_TRUE(dump.find("] rootGoal=(goal90[1,2]) | data.size=1 | goal=(power[c,n,15])\n") != std::string::npos);
}

// A copy bound to one premise prints its two forbidden sets as ascending
// members; an unsplit instruction prints neither
// (D-579).
TEST(hashburst_dump, integration_instruction_line_carries_its_forbidden_sets) {
    gl::tests::IsolatedTestDirectory directory("hashburst_dump_forbidden_test");
    gl::Memory root;
    gl::Memory block;
    ((block).parentMemory) = &root;
    block.setExprKey("(fixture[u_1])");
    gl::ValueInterner& values = ((block).valueInterner);
    const int64_t pk = gl::mintTemplateKey(((block).templateInterner), ((block).nameMap),
        "(in2[u_a,marker,3])", "main");
    gl::IntInstruction split;
    gl::IntLogicalEntity entity;
    entity.category = values.encode("atomic");
    entity.signature = values.encode("(in2[u_a,marker,3])");
    entity.elements = { values.encode("u_a"), values.encode("marker"), values.encode("3") };
    entity.arity = 3;
    entity.definedSet = values.encode("N");
    split.data.push_back(entity);
    split.markedGoal = values.encode("(fold[a,marker])");
    split.goal = split.markedGoal;
    split.forbidden.variables = (uint64_t{1} << 12) | (uint64_t{1} << 40);
    split.forbidden.levels = uint64_t{1} << 2;
    gl::IntInstruction plain = split;
    plain.markedGoal = values.encode("(sum[a,marker])");
    plain.goal = plain.markedGoal;
    plain.forbidden = gl::IntegrationForbiddenSets{};
    auto& integration = ((block).overallHashMemory).admissionMapIntegration;
    gl::IntegrationEntryMap entries = gl::admissionIntegrationRecordsAt(integration, pk, values);
    gl::payloadAt(entries, split, values);
    gl::payloadAt(entries, plain, values);
    integration.assignRun(pk, gl::flattenIntegrationEntryMap(entries));
    std::filesystem::create_directories(".debug");
    gl::hashburst_dump::dumpExit(block);
    std::ifstream input(".debug/hashburst_trace.txt");
    ASSERT_TRUE(input.is_open());
    const std::string dump((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    ASSERT_TRUE(dump.find("] markedGoal=(fold[a,marker]) | data.size=1 | payload=0"
        " | forbiddenVariables=[12,40] | forbiddenLevels=[2] | goal=(fold[a,marker])\n") != std::string::npos);
    ASSERT_TRUE(dump.find("] markedGoal=(sum[a,marker]) | data.size=1 | payload=0 | goal=(sum[a,marker])\n")
        != std::string::npos);
}
