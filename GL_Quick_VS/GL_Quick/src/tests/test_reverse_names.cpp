/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "../compiler/or_rule_compiler.hpp"
#include "../compiler.hpp"
#include "../run_modes.hpp"
#include <json.hpp>

#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

// Prover::reverseNames and run_modes::reverseNamesRun (gl_quick.exe
// --reverse-names): anonymous definition bodies named through the batch's own
// compiler.

namespace {

// The rows of a gate whose output c is a and not b, each the negated
// conjunction of the row's equalities.
const std::string kRow1 = "!(&(=[a,i0])(&(=[b,i0])(=[c,i0])))";
const std::string kRow2 = "!(&(=[a,i0])(&(=[b,i1])(=[c,i0])))";
const std::string kRow3 = "!(&(=[a,i1])(&(=[b,i0])(=[c,i1])))";
const std::string kRow4 = "!(&(=[a,i1])(&(=[b,i1])(=[c,i0])))";

// The same rows with i0, i1, a, b, c named z, o, p, q, r, in the row order
// 3, 1, 4, 2. No permutation of the variables maps the table onto itself, so
// its compact names the gate's parameters in their order.
const std::string kRenamedRow1 = "!(&(=[p,z])(&(=[q,z])(=[r,z])))";
const std::string kRenamedRow2 = "!(&(=[p,z])(&(=[q,o])(=[r,z])))";
const std::string kRenamedRow3 = "!(&(=[p,o])(&(=[q,z])(=[r,o])))";
const std::string kRenamedRow4 = "!(&(=[p,o])(&(=[q,o])(=[r,z])))";
const std::string kRenamedTable =
    "!(&" + kRenamedRow3 + "(&" + kRenamedRow1 + "(&" + kRenamedRow4 + kRenamedRow2 + ")))";

// The or of three memberships: no definition of the Peano batch has this body.
const std::string kMembershipOr = "!(&!(in[a,S])(&!(in[b,S])!(in[c,S])))";
// The same or with other variable names.
const std::string kRenamedMembershipOr = "!(&!(in[x,T])(&!(in[y,T])!(in[z,T])))";

// The body of the Peano definition preorder[N,+,n,m] with other variable
// names: some k in S with a + k = b, the addition named f.
const std::string kPreorderBody = "!(>[k](in[k,S])!(in3[a,k,b,f]))";

// The operator of a compact.
std::string coreName(const std::string& compact) {
    const gl::StrSpan core = gl::extractExpressionUniversalSpan(gl::StrSpan(compact));
    return std::string(core.ptr, static_cast<std::size_t>(core.len));
}

// The lines of a text, without their line ends.
std::vector<std::string> linesOf(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream input(text);
    for (std::string line; std::getline(input, line); ) lines.push_back(line);
    return lines;
}

// Write a file's bytes exactly.
void writeText(const std::filesystem::path& path, const std::string& text) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(file.is_open());
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    ASSERT_TRUE(file.good());
}

// Read a file's bytes exactly.
std::string readText(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    ASSERT_TRUE(file.is_open());
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

}  // namespace

// A body canonically equal to a definition of the registry returns that
// definition's public compact over the body's own variables, whatever its row
// order and variable names: a truth table names the public gate, an existence
// names preorder. Both are existing names, and nothing is minted.
TEST(reverse_names, a_body_equal_to_a_definition_returns_its_public_compact) {
    gl::tests::ProverFixture engine("Peano");
    ce::CoreExpressionConfig gate;
    gate.signature = "(gateTest[i0,i1,a,b,c])";
    gate.arity = 5;
    gate.definition = "!(&" + kRow1 + "(&" + kRow2 + "(&" + kRow3 + kRow4 + ")))";
    gl::CompiledDefinitionFixture::coreExpressionMap(engine.definitions)["gateTest"] = gate;
    ASSERT_EQ(engine.structuralCompiler.compileExpression(gate.signature), gate.signature);
    engine.checkDefinitionCompile();
    const std::size_t registered = engine.definitions.entries().size();
    std::ostringstream out;
    engine.reverseNames({kRenamedTable, kPreorderBody}, out);
    ASSERT_EQ(out.str(), std::string("1\texisting\t(gateTest[z,o,p,q,r])\n"
                                     "2\texisting\t(preorder[S,f,a,b])\n"));
    ASSERT_EQ(engine.definitions.entries().size(), registered);
}

// A body equal to no definition mints a numbered entity with its complete rule
// lists; a later body applies the returned name, and the same body with other
// variable names returns the minted compact again, a new name of this call.
TEST(reverse_names, a_new_body_mints_a_numbered_compact_that_later_bodies_apply) {
    gl::tests::ProverFixture engine("Peano");
    engine.checkDefinitionCompile();
    const std::string orName = "or" + std::to_string(engine.definitions.nextOr());
    ASSERT_TRUE(engine.definitions.compiledEntity(gl::StrSpan(orName)) == nullptr);
    const std::string applied = "!(>[k](in[k,S])!(" + orName + "[k,S,b,c]))";
    std::ostringstream out;
    engine.reverseNames({kMembershipOr, applied, kRenamedMembershipOr}, out);
    const std::vector<std::string> report = linesOf(out.str());
    ASSERT_EQ(report.size(), std::size_t(3));
    ASSERT_EQ(report[0], "1\tnew\t(" + orName + "[a,S,b,c])");
    ASSERT_EQ(report[2], "3\tnew\t(" + orName + "[x,T,y,z])");
    const std::string existencePrefix = "2\tnew\t(existence";
    ASSERT_EQ(report[1].rfind(existencePrefix, 0), std::size_t(0));
    const std::string existence = report[1].substr(std::string("2\tnew\t").size());
    const std::vector<std::string> existenceArguments = ce::getArgs(existence);
    ASSERT_TRUE(existenceArguments == std::vector<std::string>({"S", "b", "c"}));

    const gl::LogicalEntity* minted = engine.definitions.compiledEntity(gl::StrSpan(orName));
    ASSERT_TRUE(minted != nullptr);
    ASSERT_EQ(minted->category, std::string("or"));
    // The K-rules of the mint and the subset exclusions of the closure.
    ASSERT_EQ(minted->implications.size(),
              static_cast<std::size_t>(gl::OrRuleCompiler::expectedOrImplicationCount(3)));
    const gl::LogicalEntity* witnessed = engine.definitions.compiledEntity(gl::StrSpan(coreName(existence)));
    ASSERT_TRUE(witnessed != nullptr);
    ASSERT_EQ(witnessed->category, std::string("existence"));
    ASSERT_FALSE(witnessed->integrationImplications.empty());
    ASSERT_TRUE(witnessed->shotsPrepared);
}

// The --reverse-names entry point without a GL binary: the bodies file read
// with its lines trimmed and blank lines dropped, one report line per body,
// and the registry exported as a GL binary. A later call seeded from that
// binary replaces a stale report and finds the minted or, now existing, for
// the same body with other variable names.
TEST(reverse_names, run_reports_each_body_and_exports_a_binary_that_loads_again) {
    namespace fs = std::filesystem;
    const fs::path directory = fs::temp_directory_path() / "gl_reverse_names_run";
    fs::remove_all(directory);
    ASSERT_TRUE(fs::create_directories(directory));
    const fs::path bodies = directory / "bodies.txt";
    const fs::path report = directory / "report.txt";
    const fs::path exported = directory / "export";
    writeText(bodies, "  " + kMembershipOr + "\r\n\r\n" + kPreorderBody + " \n");
    run_modes::reverseNamesRun("Peano", "-", bodies.string(), report.string(), exported.string());
    const std::vector<std::string> lines = linesOf(readText(report));
    ASSERT_EQ(lines.size(), std::size_t(2));
    const std::string newPrefix = "1\tnew\t(or";
    ASSERT_EQ(lines[0].rfind(newPrefix, 0), std::size_t(0));
    const std::string compact = lines[0].substr(std::string("1\tnew\t").size());
    const std::vector<std::string> compactArguments = ce::getArgs(compact);
    ASSERT_TRUE(compactArguments == std::vector<std::string>({"a", "S", "b", "c"}));
    const std::string orName = coreName(compact);
    ASSERT_EQ(lines[1], std::string("2\texisting\t(preorder[S,f,a,b])"));

    // The exported binary holds the minted or with its complete rule list,
    // and its compilation state beside it.
    const fs::path binaryFile = exported / "GL_binary_Peano.json";
    nlohmann::json binary;
    {
        std::ifstream input(binaryFile);
        ASSERT_TRUE(input.is_open());
        input >> binary;
    }
    ASSERT_TRUE(binary.contains(orName));
    ASSERT_EQ(binary.at(orName).at("category").get<std::string>(), std::string("or"));
    ASSERT_EQ(binary.at(orName).at("implications").size(),
              static_cast<std::size_t>(gl::OrRuleCompiler::expectedOrImplicationCount(3)));
    ASSERT_TRUE(fs::is_regular_file(exported / "GL_compilation_state_Peano.json"));

    const fs::path laterBodies = directory / "later_bodies.txt";
    const fs::path laterReport = directory / "later_report.txt";
    writeText(laterBodies, kRenamedMembershipOr + "\n");
    writeText(laterReport, "stale\n");
    run_modes::reverseNamesRun("Peano", binaryFile.string(), laterBodies.string(), laterReport.string(),
                               std::nullopt);
    ASSERT_EQ(readText(laterReport), "1\texisting\t(" + orName + "[x,T,y,z])\n");
    fs::remove_all(directory);
}
