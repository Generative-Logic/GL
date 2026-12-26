/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "case_ledger_fixture.hpp"

#include "compiled_definition_fixture.hpp"
#include "../prover.hpp"
#include "../compiler/supporting_rule_compiler.hpp"
#include <fstream>
#include <set>

namespace {
std::string symmetricTestOr(gl::tests::ProverFixture& analyzer, bool equality = true) {
    std::vector<std::string> leaves{"(in2[u_1,u_2,u_3])", "(in2[u_2,u_1,u_3])"};
    if (equality) leaves.insert(leaves.begin() + 1, "(=[u_1,u_2])");
    const std::string name = analyzer.orRuleCompiler.findOrMintOrOperator(leaves, 3);
    analyzer.definitions.syncStaticImage();
    return name;
}

void clearCompiler(gl::tests::ProverFixture& analyzer) {
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).clear();
    analyzer.compilationReuse.clear();
    analyzer.definitions.rebuildCompiledOrIndex();
    gl::CompiledDefinitionFixture::implCounter(analyzer.definitions) = gl::CompiledDefinitionFixture::existenceCounter(analyzer.definitions) = gl::CompiledDefinitionFixture::andCounter(analyzer.definitions) = gl::CompiledDefinitionFixture::orCounter(analyzer.definitions) = 0;
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["in"] = gl::LogicalEntity("atomic", {""}, "(in[u_1,u_2])", 2);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["in3"] = gl::LogicalEntity("atomic", {""}, "(in3[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["="] = gl::LogicalEntity("atomic", {""}, "(=[u_1,u_2])", 2);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
}

gl::LogicalEntity preorder(const std::string& name, bool numbered) {
    return gl::LogicalEntity("existence", numbered
        ? std::vector<std::string>{"(in[1,u_1])", "(in3[u_2,1,u_3,u_4])"}
        : std::vector<std::string>{"(in[1,u_1])", "(in3[u_3,1,u_4,u_2])"},
        "(" + name + "[u_1,u_2,u_3,u_4])", 4);
}

std::string compile(gl::tests::ProverFixture& analyzer, const std::string& expression) {
    return analyzer.structuralCompiler.compileExpression(expression);
}

// The operator of a compact.
std::string operatorOf(const std::string& compact) {
    return gl::extractExpressionUniversalSpan(gl::StrSpan(compact)).toStdString();
}

// A gate of the HWD batch: the or of the four rows of its truth table, each
// row the negated conjunction of its equalities, the bit constants i0 and i1
// as parameters. `rows` holds the bits a, b, c of the four rows.
std::string gateBody(const std::string& rows) {
    const auto bit = [](char value) { return std::string(value == '0' ? "i0" : "i1"); };
    std::vector<std::string> negated;
    for (std::size_t row = 0; row < 4; ++row)
        negated.push_back("!(&(=[a," + bit(rows[3 * row]) + "])(&(=[b," + bit(rows[3 * row + 1])
            + "])(=[c," + bit(rows[3 * row + 2]) + "])))");
    return "!(&" + negated[0] + "(&" + negated[1] + "(&" + negated[2] + negated[3] + ")))";
}

// The full adder of files/definitions/fullAdder.mpl: three binders, then two
// final gates.
const std::string kFullAdderBody =
    "!(>[t](xorGate[i0,i1,a,b,t])(>[u](andGate[i0,i1,a,b,u])(>[v](andGate[i0,i1,t,c,v])"
    "!(&(xorGate[i0,i1,t,c,x])(orGate[i0,i1,u,v,y])))))";

// The same netlist with its first two binders exchanged and every variable
// renamed: k0, k1, p, q, r, s, w for i0, i1, a, b, c, x, y.
const std::string kReorderedFullAdder =
    "!(>[m](andGate[k0,k1,p,q,m])(>[n](xorGate[k0,k1,p,q,n])(>[o](andGate[k0,k1,n,r,o])"
    "!(&(xorGate[k0,k1,n,r,s])(orGate[k0,k1,m,o,w])))))";

// Configure one public definition and compile it.
void definePublic(gl::tests::ProverFixture& engine, const std::string& name, const std::string& parameters,
                  int arity, const std::string& body) {
    ce::CoreExpressionConfig config;
    config.signature = "(" + name + "[" + parameters + "])";
    config.arity = arity;
    config.definition = body;
    gl::CompiledDefinitionFixture::coreExpressionMap(engine.definitions)[name] = config;
    gl::CompiledDefinitionFixture::sync(engine.definitions);
    ASSERT_EQ(compile(engine, config.signature), config.signature);
}

// The three gates and the full adder, compiled in the order of a batch
// compile: and before or, so orGate is the second public name of its body.
void defineHardware(gl::tests::ProverFixture& engine) {
    definePublic(engine, "andGate", "i0,i1,a,b,c", 5, gateBody("000010100111"));
    definePublic(engine, "orGate", "i0,i1,a,b,c", 5, gateBody("000011101111"));
    definePublic(engine, "xorGate", "i0,i1,a,b,c", 5, gateBody("000011101110"));
    definePublic(engine, "fullAdder", "i0,i1,a,b,c,x,y", 7, kFullAdderBody);
}

// The application of andGate that orGate's alias reads an application of
// orGate with these arguments as.
std::string andGateForOrGate(const gl::tests::ProverFixture& engine, const std::vector<std::string>& arguments) {
    const auto& alias = engine.compilationReuse.aliases().at("orGate");
    std::string text = "(" + alias.target + "[";
    for (std::size_t position = 0; position < alias.arguments.size(); ++position) {
        if (position) text += ',';
        text += arguments[static_cast<std::size_t>(alias.arguments[position]) - 1];
    }
    return text + "])";
}
} // namespace

TEST(compilation_state, symmetric_or_marks_typed_totality_and_trichotomy) {
    gl::tests::ProverFixture analyzer("Peano");
    for (bool equality : {false, true}) {
        const auto name = symmetricTestOr(analyzer, equality);
        const auto& entity = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(name);
        ASSERT_EQ(entity.symmetricDigitSlots[0], 1);
        ASSERT_EQ(entity.symmetricDigitSlots[1], 2);
        auto withoutMetadata = entity;
        withoutMetadata.symmetricDigitSlots = {0, 0};
        ASSERT_TRUE(entity == withoutMetadata);
    }
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or999"] = gl::LogicalEntity("or",
        {"(in2[u_1,u_2,u_3])", "(in2[u_2,u_1,u_3])"}, "(or999[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or998"] = gl::LogicalEntity("or",
        {"(or999[u_1,u_2,u_3])", "!(=[u_1,u_2])"}, "(or998[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    analyzer.orRuleCompiler.compileOrSymmetry("or998");
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at("or998").symmetricDigitSlots[1], 2);
}

TEST(compilation_state, symmetric_or_rejects_order_polarity_multiplicity_and_three_digits) {
    gl::tests::ProverFixture analyzer("Peano");
    const std::vector<std::vector<std::string>> examples{
        {"(in2[u_1,u_2,u_3])", "(=[u_1,u_2])"},
        {"(in2[u_1,u_2,u_3])", "!(in2[u_2,u_1,u_3])"},
        {"(in2[u_1,u_2,u_3])", "(in2[u_1,u_2,u_3])", "(in2[u_2,u_1,u_3])"},
        {"(in3[u_1,u_2,u_3,u_4])", "(in3[u_2,u_1,u_3,u_4])"}};
    for (std::size_t i = 0; i < examples.size(); ++i) {
        const int arity = i == 3 ? 4 : 3;
        const std::string signature = arity == 4 ? "(or999[u_1,u_2,u_3,u_4])" : "(or999[u_1,u_2,u_3])";
        gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["or999"] = gl::LogicalEntity("or", examples[i], signature, arity);
        gl::CompiledDefinitionFixture::sync(analyzer.definitions);
        analyzer.orRuleCompiler.compileOrSymmetry("or999");
        ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at("or999").symmetricDigitSlots[0], 0);
    }
}

TEST(compilation_state, symmetric_or_metadata_rebuilt_from_unchanged_binary_shape) {
    gl::tests::ProverFixture analyzer("Peano");
    const auto name = symmetricTestOr(analyzer);
    analyzer.orRuleCompiler.preMintReducedOrs();
    const auto original = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(name);
    const auto path = std::filesystem::temp_directory_path() / "GL_binary_symmetric_or_fixture.json";
    nlohmann::json entry{{"category", original.category}, {"arity", original.arity},
        {"signature", original.signature}, {"elements", original.elements}, {"implications", original.implications}};
    { std::ofstream output(path); output << nlohmann::json({{name, entry}}).dump(); }
    analyzer.compilationPersistence.loadGlBinary(path);
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(name).symmetricDigitSlots[0], 0);
    analyzer.orRuleCompiler.preMintReducedOrs();
    ASSERT_TRUE(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(name).symmetricDigitSlots == original.symmetricDigitSlots);
    ASSERT_TRUE(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(name) == original);
    std::filesystem::remove(path);
}

TEST(compilation_state, symmetric_or_processing_key_swaps_positions_not_values) {
    gl::tests::ProverFixture analyzer("Peano");
    const auto name = symmetricTestOr(analyzer);
    auto& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope scope(strings);
    const std::string text = "(" + name + "[z,a,z])";
    ASSERT_EQ(gl::tests::CaseLedgerFixture::canonicalOrProcessingForm(analyzer.caseLedger, gl::StrSpan(text), strings).toStdString(),
        "(" + name + "[a,z,z])");
    const std::string equal = "(" + name + "[a,a,f])";
    ASSERT_EQ(gl::tests::CaseLedgerFixture::canonicalOrProcessingForm(analyzer.caseLedger, gl::StrSpan(equal), strings).toStdString(), equal);
}

TEST(compilation_state, generated_name_classification_and_expression_rewrite) {
    ASSERT_TRUE(gl::isNumberedCompilationName("existence16", "existence"));
    ASSERT_FALSE(gl::isNumberedCompilationName("preorder", "existence"));
    ASSERT_FALSE(gl::isNumberedCompilationName("existence16extra", "existence"));
    ASSERT_FALSE(gl::isNumberedCompilationName("existence16", "implication"));
    gl::CompilationReplacements replacements{{"existence16", {"preorder", {1, 4, 2, 3}}}};
    ASSERT_EQ(gl::rewriteCompilationReferences("!(existence16[1,6,2,4])", replacements),
              std::string("!(preorder[1,4,6,2])"));
    ASSERT_EQ(gl::rewriteCompilationReferences("main_boundary_(existence16[a,a,b,c])\t(>[existence16](p[existence16])(q[]))", replacements),
              std::string("main_boundary_(preorder[a,c,a,b])\t(>[existence16](p[existence16])(q[]))"));
    replacements["implication3"] = {"implication4", {2, 1}};
    replacements["implication4"] = {"namedRule", {2, 1}};
    ASSERT_EQ(gl::rewriteCompilationReferences("(implication3[a,b])", replacements), std::string("(namedRule[a,b])"));
    replacements["or9"] = {"truth", {}};
    ASSERT_EQ(gl::rewriteCompilationReferences("(or9[])", replacements), std::string("(truth[])"));
    ASSERT_EQ(gl::rewriteCompilationReferences("(unrelated[a,b])", replacements), std::string("(unrelated[a,b])"));
}

TEST(compilation_state, generated_name_span_classification_matches_string) {
    const std::string categories[]{"implication", "existence", "and", "or", "atomic"};
    const std::string names[]{"implication3", "existence16", "and0", "and987",
        "or12", "strictOrder", "and", "and987extra", "and-1", "", "atomic1"};
    for (const auto& category : categories) {
        for (const auto& name : names) {
            ASSERT_EQ(gl::isNumberedCompilationName(gl::StrSpan(name), gl::StrSpan(category)),
                gl::isNumberedCompilationName(name, category));
        }
    }
    ASSERT_TRUE(gl::isNumberedCompilationName(gl::StrSpan("and987suffix", 6), gl::StrSpan("and", 3)));
    ASSERT_FALSE(gl::isNumberedCompilationName(gl::StrSpan("and987suffix", 12), gl::StrSpan("and", 3)));
    ASSERT_FALSE(gl::isNumberedCompilationName(gl::StrSpan("strictOrder", 11), gl::StrSpan("and", 3)));
    ASSERT_FALSE(gl::isNumberedCompilationName(gl::StrSpan("atomic1", 7), gl::StrSpan("atomic", 6)));
}

TEST(compilation_state, numbered_first_is_removed_and_all_references_are_permuted) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence16"] = preorder("existence16", true);
    analyzer.compilationReuse.registerStoredCompilation("existence16", false);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["strictOrder"] = gl::LogicalEntity("and",
        {"(existence16[u_1,u_3,u_4,u_2])", "!(=[u_3,u_4])"},
        "(strictOrder[u_1,u_2,u_3,u_4])", 4);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder"] = preorder("preorder", false);
    analyzer.compilationReuse.registerLoadedNamedCompilation("preorder");
    analyzer.compilationReuse.finalizeCompilationReplacements();
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("existence16"), std::size_t(0));
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at("strictOrder").elements[0],
              std::string("(preorder[u_1,u_2,u_3,u_4])"));
    ASSERT_TRUE(analyzer.compilationReuse.replacements().at("existence16").arguments == std::vector<int>({1, 4, 2, 3}));
    for (const auto& entry : analyzer.compilationReuse.entries())
        ASSERT_TRUE(std::get<1>(entry.second) != "existence16");
    const auto size = analyzer.compilationReuse.entries().size();
    analyzer.compilationReuse.finalizeCompilationReplacements();
    ASSERT_EQ(analyzer.compilationReuse.entries().size(), size);
}

TEST(compilation_state, first_public_name_wins_and_later_numbered_definition_is_removed) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["zFirst"] = preorder("zFirst", false);
    analyzer.compilationReuse.registerLoadedNamedCompilation("zFirst");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["aSecond"] = preorder("aSecond", false);
    analyzer.compilationReuse.registerLoadedNamedCompilation("aSecond");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence16"] = preorder("existence16", true);
    analyzer.compilationReuse.finalizeCompilationReplacements();
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("zFirst"), std::size_t(1));
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("aSecond"), std::size_t(1));
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("existence16"), std::size_t(0));
    ASSERT_EQ(analyzer.compilationReuse.replacements().at("existence16").target, std::string("zFirst"));
    for (const auto& entry : analyzer.compilationReuse.publicEntries())
        ASSERT_EQ(std::get<1>(entry.second), std::string("zFirst"));
}

TEST(compilation_state, categories_and_implication_heads_remain_distinct) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder"] = preorder("preorder", false);
    analyzer.compilationReuse.registerLoadedNamedCompilation("preorder");
    auto other = preorder("implication16", true);
    other.category = "implication";
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["implication16"] = other;
    analyzer.compilationReuse.finalizeCompilationReplacements();
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("implication16"), std::size_t(1));
    analyzer.compilationReuse.registerStoredCompilation("implication16", false);
    bool foundImplication = false;
    for (const auto& entry : analyzer.compilationReuse.entries()) {
        if (std::get<1>(entry.second) != "implication16") continue;
        foundImplication = true;
        ASSERT_EQ(entry.first.second, std::string("implication"));
        ASSERT_EQ(entry.first.first.back(), std::string("(in3[u_2,1,u_3,u_4])"));
    }
    ASSERT_TRUE(foundImplication);
}

TEST(compilation_state, loaded_preorder_is_reused_by_fresh_strict_order_compilation) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder"] = preorder("preorder", false);
    analyzer.compilationReuse.registerLoadedNamedCompilation("preorder");
    const std::string body = "!(>[p](in[p,N])!(in3[n,p,m,plus]))";
    const std::string result = compile(analyzer, body);
    ASSERT_EQ(result, std::string("(preorder[N,plus,n,m])"));
    ASSERT_EQ(gl::CompiledDefinitionFixture::existenceCounter(analyzer.definitions), 0);
    ce::CoreExpressionConfig config;
    config.signature = "(strictOrder[N,plus,n,m])";
    config.arity = 4;
    config.definition = "(&" + body + "!(=[n,m]))";
    gl::CompiledDefinitionFixture::coreExpressionMap(analyzer.definitions)["strictOrder"] = config;
    ASSERT_EQ(compile(analyzer, config.signature), config.signature);
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at("strictOrder").elements[0],
              std::string("(preorder[u_1,u_2,u_3,u_4])"));
}

TEST(compilation_state, load_order_round_trip_and_counter_high_water_survive_retirement) {
    namespace fs = std::filesystem;
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence16"] = preorder("existence16", true);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["zLast"] = preorder("zLast", false);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["aFirst"] = preorder("aFirst", false);
    gl::CompiledDefinitionFixture::existenceCounter(analyzer.definitions) = 30;
    const auto directory = fs::temp_directory_path() / "gl_compilation_state_test";
    fs::create_directories(directory);
    analyzer.compilationPersistence.exportCompiledExpressionsJSON(directory);
    clearCompiler(analyzer);
    analyzer.compilationPersistence.loadGlBinary(directory / "GL_binary_Peano.json");
    ASSERT_EQ(analyzer.compilationReuse.replacements().at("existence16").target, std::string("aFirst"));
    ASSERT_EQ(gl::CompiledDefinitionFixture::existenceCounter(analyzer.definitions), 30);
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("existence16"), std::size_t(0));
    analyzer.compilationPersistence.exportCompiledExpressionsJSON(directory);
    analyzer.compilationPersistence.loadGlBinary(directory / "GL_binary_Peano.json");
    ASSERT_EQ(gl::CompiledDefinitionFixture::existenceCounter(analyzer.definitions), 30);
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("existence16"), std::size_t(0));
    fs::remove(directory / "GL_binary_Peano.json");
    fs::remove(directory / "GL_compilation_state_Peano.json");
}

TEST(compilation_state, direct_or_reuse_returns_public_argument_order) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["choice"] = gl::LogicalEntity("or",
        {"(in[u_2,u_1])", "!(=[u_1,u_2])"}, "(choice[u_1,u_2])", 2);
    analyzer.compilationReuse.registerLoadedNamedCompilation("choice");
    const std::vector<std::string> elements = {"(in[u_1,u_2])", "!(=[u_2,u_1])"};
    bool minted = true;
    std::vector<int> permutation;
    ASSERT_EQ(analyzer.orRuleCompiler.findOrMintOrOperator(elements, 2, &minted, &permutation), std::string("choice"));
    ASSERT_FALSE(minted);
    ASSERT_TRUE(permutation == std::vector<int>({2, 1}));
    gl::StrSpan spans[] = {gl::StrSpan(elements[0]), gl::StrSpan(elements[1])};
    int positions[2] = {};
    const auto* name = analyzer.compilationReuse.compiledOrByElements(spans, 2, positions, 2);
    ASSERT_TRUE(name != nullptr);
    ASSERT_EQ(*name, std::string("choice"));
    ASSERT_EQ(positions[0], 2);
    ASSERT_EQ(positions[1], 1);
    ASSERT_EQ(gl::CompiledDefinitionFixture::orCounter(analyzer.definitions), 0);
}

// One or per canonical body (D-556): the or
// minted for one disjunct order is reused, with its argument permutation, for
// the same disjunction in the other order, by the next mint and by a
// structural compile; nothing else is minted.
TEST(compilation_state, or_in_another_disjunct_order_reuses_the_minted_or) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    const auto orCount = [&analyzer] {
        std::size_t count = 0;
        for (const auto& entry : gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions))
            count += entry.second.category == "or" ? 1 : 0;
        return count;
    };
    bool minted = false;
    const std::string name = analyzer.orRuleCompiler.findOrMintOrOperator(
        {"(in[u_1,u_2])", "(=[u_2,u_3])"}, 3, &minted);
    ASSERT_TRUE(minted);
    ASSERT_EQ(name, std::string("or0"));
    // The disjuncts swapped and renumbered: x = u_3, y = u_1, z = u_2.
    const std::vector<std::string> swapped = {"(=[u_1,u_2])", "(in[u_3,u_1])"};
    bool mintedAgain = true;
    std::vector<int> permutation;
    ASSERT_EQ(analyzer.orRuleCompiler.findOrMintOrOperator(swapped, 3, &mintedAgain, &permutation), name);
    ASSERT_FALSE(mintedAgain);
    ASSERT_TRUE(permutation == std::vector<int>({3, 1, 2}));
    ASSERT_EQ(gl::CompiledDefinitionFixture::orCounter(analyzer.definitions), 1);
    ASSERT_EQ(orCount(), std::size_t(1));
    gl::StrSpan spans[] = {gl::StrSpan(swapped[0]), gl::StrSpan(swapped[1])};
    int positions[3] = {};
    const auto* retained = analyzer.compilationReuse.compiledOrByElements(spans, 2, positions, 3);
    ASSERT_TRUE(retained != nullptr);
    ASSERT_EQ(*retained, name);
    ASSERT_EQ(positions[0], 3);
    ASSERT_EQ(positions[1], 1);
    ASSERT_EQ(positions[2], 2);
    // The mint registered its body, so a compile of the swapped disjunction
    // names the same or with the arguments in its signature order.
    std::vector<gl::EncodedExpression> encoded;
    encoded.emplace_back("(=[u_y,u_z])", "main");
    encoded.emplace_back("(in[u_x,u_y])", "main");
    ASSERT_EQ(analyzer.compilationReuse.excludeRepetitions(encoded, {}, "or7", "or", false, ""),
        std::string("(or0[x,y,z])"));
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("or7"), std::size_t(0));
    ASSERT_EQ(orCount(), std::size_t(1));
}

TEST(compilation_state, shared_registry_without_atomic_definitions_loads_without_minting_them) {
    namespace fs = std::filesystem;
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    const auto path = fs::temp_directory_path() / "GL_binary_compilation_shared_fixture.json";
    nlohmann::json entry = {{"category", "existence"}, {"arity", 4},
        {"signature", "(preorder[u_1,u_2,u_3,u_4])"},
        {"elements", {"(in[1,u_1])", "(in3[u_3,1,u_4,u_2])"}},
        {"implications", nlohmann::json::array()},
        {"integration_implications", nlohmann::json::array()}};
    { std::ofstream output(path); output << nlohmann::json({{"preorder", entry}}).dump(); }
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).clear();
    analyzer.compilationPersistence.loadGlBinary(path);
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).size(), std::size_t(1));
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("in"), std::size_t(0));
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("in3"), std::size_t(0));
    ASSERT_FALSE(analyzer.compilationReuse.publicEntries().empty());
    std::vector<gl::EncodedExpression> expressions;
    expressions.emplace_back("(unknown[])", "main");
    expressions.emplace_back("!(unknown2[u_a,u_a])", "main");
    const auto normalized = gl::CompilationNormalizer::makeNormalizedEncodedKey(expressions, 2);
    const auto split = analyzer.compilationReuse.splitCompilationKey(expressions, normalized.first.data);
    ASSERT_TRUE(split == std::vector<std::string>({"(unknown[])", "!(unknown2[u_1,u_1])"}));
    fs::remove(path);
}

TEST(compilation_state, replacement_chain_is_composed_before_intermediate_definitions_are_erased) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence15"] = preorder("existence15", true);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence16"] = preorder("existence16", true);
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["preorder"] = preorder("preorder", false);
    analyzer.compilationReuse.registerLoadedNamedCompilation("preorder");
    analyzer.compilationReuse.restoreReplacement("existence15", {"existence16", {1, 2, 3, 4}});
    analyzer.compilationReuse.restoreReplacement("existence16", {"preorder", {1, 4, 2, 3}});
    analyzer.compilationReuse.finalizeCompilationReplacements();
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("existence15"), std::size_t(0));
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("existence16"), std::size_t(0));
    ASSERT_EQ(analyzer.compilationReuse.replacements().at("existence15").target, std::string("preorder"));
    ASSERT_TRUE(analyzer.compilationReuse.replacements().at("existence15").arguments == std::vector<int>({1, 4, 2, 3}));
}

// The replacement records every existence whose elements it renames, over all
// its calls, and forgets a recorded existence it retires later; a conjunction
// it renames and an entity it leaves as it is are not recorded. The record is
// handed over and emptied by takeRenamedExistences, emptied by clear and
// carried by state and restoreState (I-209,
// D-1207).
TEST(compilation_reuse, the_replacement_records_the_existences_it_renames) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    auto& registry = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions);
    // An existence whose second element applies the numbered preorder
    // `inner`, with the outer witness in its third slot.
    const auto over = [](const std::string& name, const std::string& inner) {
        return gl::LogicalEntity("existence", {"(in[1,u_1])", "(" + inner + "[u_1,u_2,1,u_3])"},
            "(" + name + "[u_1,u_2,u_3])", 3);
    };
    registry["preorder"] = preorder("preorder", false);
    analyzer.compilationReuse.registerLoadedNamedCompilation("preorder");
    registry["existence16"] = preorder("existence16", true);
    registry["existence20"] = over("existence20", "existence16");
    registry["strictOrder"] = gl::LogicalEntity("and",
        {"(existence16[u_1,u_3,u_4,u_2])", "!(=[u_3,u_4])"}, "(strictOrder[u_1,u_2,u_3,u_4])", 4);
    ASSERT_TRUE(analyzer.compilationReuse.state().renamedExistences.empty());

    // First call: existence16 is retired to preorder; existence20 and
    // strictOrder are renamed, only the existence is recorded.
    analyzer.compilationReuse.finalizeCompilationReplacements();
    ASSERT_EQ(registry.count("existence16"), std::size_t(0));
    ASSERT_EQ(registry.at("existence20").elements[1].rfind("(preorder[", 0), std::size_t(0));
    ASSERT_EQ(registry.at("strictOrder").elements[0].rfind("(preorder[", 0), std::size_t(0));
    ASSERT_TRUE(analyzer.compilationReuse.state().renamedExistences == std::set<std::string>({"existence20"}));

    // Second call: existence21 is renamed and recorded beside existence20;
    // existence20 is retired, so the record forgets it.
    registry["existence17"] = preorder("existence17", true);
    registry["existence21"] = over("existence21", "existence17");
    analyzer.compilationReuse.restoreReplacement("existence20", {"existence21", {1, 2, 3}});
    analyzer.compilationReuse.finalizeCompilationReplacements();
    ASSERT_EQ(registry.count("existence17"), std::size_t(0));
    ASSERT_EQ(registry.count("existence20"), std::size_t(0));
    ASSERT_EQ(registry.at("existence21").elements[1].rfind("(preorder[", 0), std::size_t(0));
    ASSERT_TRUE(analyzer.compilationReuse.state().renamedExistences == std::set<std::string>({"existence21"}));

    // A state copy carries the record; clear empties it; restoreState brings
    // it back; takeRenamedExistences hands it over and empties it.
    const gl::CompilationReuseState recorded = analyzer.compilationReuse.state();
    analyzer.compilationReuse.clear();
    ASSERT_TRUE(analyzer.compilationReuse.state().renamedExistences.empty());
    analyzer.compilationReuse.restoreState(recorded);
    ASSERT_TRUE(analyzer.compilationReuse.state().renamedExistences == std::set<std::string>({"existence21"}));
    ASSERT_TRUE(analyzer.compilationReuse.takeRenamedExistences() == std::set<std::string>({"existence21"}));
    ASSERT_TRUE(analyzer.compilationReuse.state().renamedExistences.empty());
    ASSERT_TRUE(analyzer.compilationReuse.takeRenamedExistences().empty());

    // A call that renames nothing records nothing.
    analyzer.compilationReuse.finalizeCompilationReplacements();
    ASSERT_TRUE(analyzer.compilationReuse.state().renamedExistences.empty());
}

TEST(compilation_reuse, owns_metadata_and_exposes_ordered_read_views) {
    gl::CompiledDefinitionRegistry definitions;
    gl::CompiledDefinitionFixture::compiledExpressions(definitions)["publicOr"] = gl::LogicalEntity("or", {"(p[u_1])", "(q[u_1])"}, "(publicOr[u_1])", 1);
    gl::CompilationReuse reuse(definitions);
    const gl::CompilationReuseKey key{{"(p[u_1])", "(q[u_1])"}, "or"};
    const gl::CompilationReuseValue value{{{"u_1","u_1"}}, "publicOr", key.first};
    reuse.registerCompilationReuse(key, value, true);
    ASSERT_EQ(reuse.entries().size(), std::size_t(1));
    ASSERT_EQ(reuse.publicEntries().size(), std::size_t(1));
    reuse.rememberOrReuse(key.first, "publicOr", {1});
    const gl::StrSpan elements[]{gl::StrSpan(key.first[0]), gl::StrSpan(key.first[1])};
    int positions[1] = {};
    const auto* retained = reuse.compiledOrByElements(elements, 2, positions, 1);
    ASSERT_TRUE(retained != nullptr);
    ASSERT_EQ(*retained, std::string("publicOr"));
    ASSERT_EQ(positions[0], 1);
    ASSERT_TRUE(reuse.compiledOrByElements(elements, 1) == nullptr);
    reuse.restoreReplacement("or12", {"publicOr", {1}});
    reuse.restoreReplacement("or12", {"publicOr", {1}});
    ASSERT_EQ(reuse.replacements().size(), std::size_t(1));
    ASSERT_FALSE(reuse.publicNamesFrozen());
    reuse.freezePublicNames();
    reuse.freezePublicNames();
    ASSERT_TRUE(reuse.publicNamesFrozen());
    reuse.clear();
    ASSERT_TRUE(reuse.entries().empty());
    ASSERT_TRUE(reuse.publicEntries().empty());
    ASSERT_TRUE(reuse.replacements().empty());
    ASSERT_EQ(definitions.entries().size(), std::size_t(1));
    ASSERT_TRUE(reuse.publicNamesFrozen());
}

TEST(compilation_reuse, state_round_trips_through_restore) {
    gl::CompiledDefinitionRegistry definitions;
    gl::CompiledDefinitionFixture::compiledExpressions(definitions)["publicOr"] = gl::LogicalEntity("or", {"(p[u_1])", "(q[u_1])"}, "(publicOr[u_1])", 1);
    gl::CompilationReuse source(definitions);
    const gl::CompilationReuseKey key{{"(p[u_1])", "(q[u_1])"}, "or"};
    const gl::CompilationReuseValue value{{{"u_1","u_1"}}, "publicOr", key.first};
    source.registerCompilationReuse(key, value, true);
    source.rememberOrReuse(key.first, "publicOr", {1});
    source.restoreReplacement("or12", {"publicOr", {1}});
    source.freezePublicNames();
    const gl::CompilationReuseState recorded = source.state();

    // A fresh component bound to the same registry takes over every index,
    // the replacement metadata and the frozen phase.
    gl::CompilationReuse target(definitions);
    ASSERT_TRUE(target.entries().empty());
    ASSERT_FALSE(target.publicNamesFrozen());
    target.restoreState(recorded);
    ASSERT_TRUE(target.entries() == source.entries());
    ASSERT_TRUE(target.publicEntries() == source.publicEntries());
    ASSERT_TRUE(target.state().compiledOrReuse == source.state().compiledOrReuse);
    ASSERT_EQ(target.replacements().size(), std::size_t(1));
    ASSERT_EQ(target.replacements().at("or12").target, std::string("publicOr"));
    ASSERT_TRUE(target.publicNamesFrozen());
    const gl::StrSpan elements[]{gl::StrSpan(key.first[0]), gl::StrSpan(key.first[1])};
    int positions[1] = {};
    const auto* retained = target.compiledOrByElements(elements, 2, positions, 1);
    ASSERT_TRUE(retained != nullptr);
    ASSERT_EQ(*retained, std::string("publicOr"));
    ASSERT_EQ(positions[0], 1);

    // Restoring replaces, never merges: an empty state empties every index
    // and lifts the frozen phase. The registry is not touched, so the OR
    // still resolves through compiledOrByElements' registry scan.
    target.restoreState(gl::CompilationReuseState{});
    ASSERT_TRUE(target.entries().empty());
    ASSERT_TRUE(target.publicEntries().empty());
    ASSERT_TRUE(target.replacements().empty());
    ASSERT_TRUE(target.state().compiledOrReuse.empty());
    ASSERT_TRUE(target.state().namedCompilationOrder.empty());
    ASSERT_FALSE(target.publicNamesFrozen());
    const auto* fromRegistry = target.compiledOrByElements(elements, 2);
    ASSERT_TRUE(fromRegistry != nullptr);
    ASSERT_EQ(*fromRegistry, std::string("publicOr"));
    ASSERT_EQ(definitions.entries().size(), std::size_t(1));
    ASSERT_EQ(source.entries().size(), std::size_t(1));
}

TEST(compilation_reuse, a_rule_written_in_another_premise_order_reuses_its_name) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    const auto encode = [](std::initializer_list<const char*> texts) {
        std::vector<gl::EncodedExpression> out;
        for (const char* text : texts) out.emplace_back(text, "main");
        return out;
    };
    const auto first = analyzer.compilationReuse.excludeRepetitions(
        encode({"(in[u_a,u_N])", "(in[u_b,u_N])", "(in3[u_a,u_b,u_c,u_plus])"}), encode({"(in[u_c,u_N])"}),
        "implication1", "implication", false, "");
    ASSERT_EQ(first, std::string("(implication1[a,N,b,c,plus])"));
    ASSERT_EQ(analyzer.compilationReuse.entries().size(), std::size_t(1));
    // The same rule, its premises in another order, its variables renamed.
    const auto second = analyzer.compilationReuse.excludeRepetitions(
        encode({"(in3[u_y,u_x,u_z,u_plus])", "(in[u_x,u_N])", "(in[u_y,u_N])"}), encode({"(in[u_z,u_N])"}),
        "implication2", "implication", false, "");
    ASSERT_EQ(second, std::string("(implication1[y,N,x,z,plus])"));
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("implication2"), std::size_t(0));
    ASSERT_EQ(analyzer.compilationReuse.entries().size(), std::size_t(1));
}

TEST(compilation_reuse, loaded_numbered_rule_is_found_whatever_its_stored_order) {
    namespace fs = std::filesystem;
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    // Stored with the in3 premise first: not the canonical order.
    const auto path = fs::temp_directory_path() / "GL_binary_canonical_reuse_fixture.json";
    nlohmann::json entry = {{"category", "implication"}, {"arity", 5},
        {"signature", "(implication7[u_1,u_2,u_3,u_4,u_5])"},
        {"elements", {"(in3[u_1,u_2,u_3,u_4])", "(in[u_1,u_5])", "(in[u_2,u_5])", "(in[u_3,u_5])"}}};
    { std::ofstream output(path); output << nlohmann::json({{"implication7", entry}}).dump(); }
    analyzer.compilationPersistence.loadGlBinary(path);
    ASSERT_EQ(analyzer.compilationReuse.entries().size(), std::size_t(1));
    std::vector<gl::EncodedExpression> tail{gl::EncodedExpression("(in[u_a,u_N])", "main"),
        gl::EncodedExpression("(in[u_b,u_N])", "main"), gl::EncodedExpression("(in3[u_a,u_b,u_c,u_plus])", "main")};
    std::vector<gl::EncodedExpression> head{gl::EncodedExpression("(in[u_c,u_N])", "main")};
    ASSERT_EQ(analyzer.compilationReuse.excludeRepetitions(tail, head, "implication8", "implication", false, ""),
              std::string("(implication7[a,b,c,plus,N])"));
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).count("implication8"), std::size_t(0));
    fs::remove(path);
}

// A chain read flat: a positive numbered existence or conjunction gives its
// elements, its parameters replaced by the application's arguments and its
// witness by a fresh bound variable; a negated element and a public name stay.
TEST(compilation_reuse, an_existence_chain_flattens_its_numbered_parts) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    auto& registry = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions);
    registry["and5"] = gl::LogicalEntity("and", {"(in[u_1,u_2])", "(in[u_2,u_1])"}, "(and5[u_1,u_2])", 2);
    registry["existence7"] = gl::LogicalEntity("existence", {"(in[u_1,1])", "(and5[1,u_2])"}, "(existence7[u_1,u_2])", 2);
    registry["publicPair"] = gl::LogicalEntity("and", {"(in[u_1,u_2])", "(in[u_2,u_1])"}, "(publicPair[u_1,u_2])", 2);
    const std::vector<gl::EncodedExpression> chain{gl::EncodedExpression("(in3[u_x,w,u_y,u_z])", "main"),
        gl::EncodedExpression("(existence7[w,u_y])", "main"), gl::EncodedExpression("!(existence7[u_y,w])", "main"),
        gl::EncodedExpression("(publicPair[w,u_z])", "main")};
    const auto flat = analyzer.compilationReuse.flattenedExistenceChain(chain);
    std::vector<std::string> texts;
    for (const auto& element : flat) texts.push_back(element.original);
    ASSERT_TRUE(texts == std::vector<std::string>({"(in3[u_x,w,u_y,u_z])", "(in[w,#1])", "(in[#1,u_y])",
        "(in[u_y,#1])", "!(existence7[u_y,w])", "(publicPair[w,u_z])"}));
    ASSERT_EQ(flat[1].arguments[0][0], std::string("False"));
    ASSERT_EQ(flat[1].arguments[1][0], std::string("False"));
    ASSERT_EQ(flat[2].arguments[1][0], std::string("True"));
    ASSERT_EQ(flat[2].arguments[1][1], std::string("y"));
}

// The key of an existence is the key of its flattened chain: two chains that
// bind the same two witnesses in the other order share it; a chain that
// differs in one argument does not, nor does a conjunction, which is not
// flattened.
TEST(compilation_reuse, existence_keys_ignore_the_order_of_their_witnesses) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    auto& registry = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions);
    // existence7 binds v with w given, existence9 binds w with v given.
    registry["existence7"] = gl::LogicalEntity("existence", {"(in3[u_1,1,u_2,u_3])", "(in[1,u_4])"},
        "(existence7[u_1,u_2,u_3,u_4])", 4);
    registry["existence9"] = gl::LogicalEntity("existence", {"(in[1,u_4])", "(in3[1,u_1,u_2,u_3])"},
        "(existence9[u_1,u_2,u_3,u_4])", 4);
    const auto encode = [](std::initializer_list<const char*> texts) {
        std::vector<gl::EncodedExpression> out;
        for (const char* text : texts) out.emplace_back(text, "main");
        return out;
    };
    const auto witnessFirst = encode({"(in[w,u_S])", "(existence7[w,u_y,u_f,u_T])"});
    const auto otherFirst = encode({"(in[v,u_T])", "(existence9[v,u_y,u_f,u_S])"});
    const auto otherWire = encode({"(in[w,u_S])", "(existence7[w,u_y,u_f,u_S])"});
    const auto& reuse = analyzer.compilationReuse;
    ASSERT_TRUE(reuse.registryReuseKey(witnessFirst, {}, "existence").first
        == reuse.registryReuseKey(otherFirst, {}, "existence").first);
    ASSERT_FALSE(gl::CompilationReuse::canonicalReuseKey(witnessFirst, {}).first
        == gl::CompilationReuse::canonicalReuseKey(otherFirst, {}).first);
    ASSERT_FALSE(reuse.registryReuseKey(witnessFirst, {}, "existence").first
        == reuse.registryReuseKey(otherWire, {}, "existence").first);
    ASSERT_FALSE(reuse.registryReuseKey(witnessFirst, {}, "and").first
        == reuse.registryReuseKey(otherFirst, {}, "and").first);
    // The flattened key carries the chain's free variables only.
    const auto key = reuse.registryReuseKey(witnessFirst, {}, "existence");
    ASSERT_EQ(key.first.size(), std::size_t(3));
    std::size_t freeVariables = 0;
    for (const auto& entry : key.second) freeVariables += entry.second.rfind("u_", 0) == 0 ? 1 : 0;
    ASSERT_EQ(freeVariables, std::size_t(4));
}

// The full adder's netlist with its first two binders exchanged and every
// variable renamed is the full adder: the compile returns its public compact
// over the body's variables. Only the middle part of the chain, which binds
// the xor witness first, is a new existence; the innermost part and its
// conjunction are the full adder's own. A netlist with one other wire is
// another entity.
TEST(compilation_reuse, an_existence_chain_in_another_witness_order_reuses_its_name) {
    gl::tests::ProverFixture engine("Peano");
    defineHardware(engine);
    const int existences = engine.definitions.nextExistence();
    const int conjunctions = engine.definitions.nextConjunction();
    ASSERT_EQ(compile(engine, kReorderedFullAdder), std::string("(fullAdder[k0,k1,p,q,r,s,w])"));
    ASSERT_EQ(engine.definitions.nextExistence(), existences + 1);
    ASSERT_EQ(engine.definitions.nextConjunction(), conjunctions);
    // The xor of the final gates reads the wire p instead of n.
    const std::string otherWire =
        "!(>[m](andGate[k0,k1,p,q,m])(>[n](xorGate[k0,k1,p,q,n])(>[o](andGate[k0,k1,n,r,o])"
        "!(&(xorGate[k0,k1,p,r,s])(orGate[k0,k1,m,o,w])))))";
    ASSERT_NE(operatorOf(compile(engine, otherWire)), std::string("fullAdder"));
}

// With the bit constants as parameters orGate's body is andGate's with i0 and
// i1 exchanged: orGate, compiled second, is an alias of andGate, and a body
// applying orGate meets the same body applying andGate with the alias's
// arguments. A body applying andGate in orGate's argument order is another
// body.
TEST(compilation_reuse, a_public_synonym_is_read_as_the_first_public_name) {
    gl::tests::ProverFixture engine("Peano");
    defineHardware(engine);
    const auto& aliases = engine.compilationReuse.aliases();
    ASSERT_EQ(aliases.count("andGate"), std::size_t(0));
    ASSERT_EQ(aliases.count("xorGate"), std::size_t(0));
    ASSERT_EQ(aliases.count("fullAdder"), std::size_t(0));
    ASSERT_EQ(aliases.count("orGate"), std::size_t(1));
    const auto& alias = aliases.at("orGate");
    ASSERT_EQ(alias.target, std::string("andGate"));
    // i0 and i1 exchanged; the inputs in either order, the table being
    // symmetric in them.
    ASSERT_TRUE(alias.arguments == std::vector<int>({2, 1, 3, 4, 5})
        || alias.arguments == std::vector<int>({2, 1, 4, 3, 5}));
    // Both names stay definitions.
    ASSERT_EQ(engine.definitions.entries().count("orGate"), std::size_t(1));

    const std::string viaAnd = compile(engine,
        "!(>[t]" + andGateForOrGate(engine, {"i0", "i1", "a", "b", "t"}) + "!(xorGate[i0,i1,t,c,d]))");
    const int existences = engine.definitions.nextExistence();
    ASSERT_EQ(compile(engine, "!(>[t](orGate[i0,i1,a,b,t])!(xorGate[i0,i1,t,c,d]))"), viaAnd);
    ASSERT_EQ(engine.definitions.nextExistence(), existences);
    const std::string plainAnd = compile(engine, "!(>[t](andGate[i0,i1,a,b,t])!(xorGate[i0,i1,t,c,d]))");
    ASSERT_NE(operatorOf(plainAnd), operatorOf(viaAnd));
    ASSERT_EQ(engine.definitions.nextExistence(), existences + 1);
}

// An or keeps the names its disjuncts apply: the or of an OR theorem must
// store exactly the disjuncts its proof derived (the verifier and the Lean
// certificate compare them literally), so a disjunction applying orGate and
// the same disjunction applying andGate in orGate's place are two ors, while
// an existence reads the alias as its winner.
TEST(compilation_reuse, an_or_keeps_the_names_it_applies) {
    gl::tests::ProverFixture engine("Peano");
    defineHardware(engine);
    const std::string viaAnd = andGateForOrGate(engine, {"i0", "i1", "a", "b", "t"});
    const int ors = engine.definitions.nextOr();
    const std::string orOfAlias = compile(engine, "!(&!(orGate[i0,i1,a,b,t])!(xorGate[i0,i1,a,b,t]))");
    const std::string orOfWinner = compile(engine, "!(&!" + viaAnd + "!(xorGate[i0,i1,a,b,t]))");
    ASSERT_NE(operatorOf(orOfAlias), operatorOf(orOfWinner));
    ASSERT_EQ(engine.definitions.nextOr(), ors + 2);

    const auto encode = [](const std::string& text) {
        return std::vector<gl::EncodedExpression>{gl::EncodedExpression(text, "main"),
                                                  gl::EncodedExpression("(xorGate[i0,i1,a,b,t])", "main")};
    };
    const auto& reuse = engine.compilationReuse;
    const auto aliasBody = encode("(orGate[i0,i1,a,b,t])");
    const auto winnerBody = encode(viaAnd);
    ASSERT_FALSE(reuse.registryReuseKey(aliasBody, {}, "or").first == reuse.registryReuseKey(winnerBody, {}, "or").first);
    ASSERT_TRUE(reuse.registryReuseKey(aliasBody, {}, "and").first == reuse.registryReuseKey(winnerBody, {}, "and").first);
}

// Loaded public names register after the public names their bodies apply,
// as a compile registers them: zAlias, applied by aUser, registers first and
// is the first public name of its body; bWinner, the same body with its first
// two slots exchanged, is its alias. A key reads an application of bWinner as
// the application of zAlias the alias names.
TEST(compilation_reuse, loaded_public_names_register_after_the_names_they_apply) {
    gl::tests::ProverFixture analyzer("Peano");
    clearCompiler(analyzer);
    auto& registry = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions);
    registry["bWinner"] = gl::LogicalEntity("and", {"(in[u_1,u_2])", "(in3[u_1,u_2,u_3,u_4])"},
        "(bWinner[u_1,u_2,u_3,u_4])", 4);
    registry["zAlias"] = gl::LogicalEntity("and", {"(in3[u_2,u_1,u_3,u_4])", "(in[u_2,u_1])"},
        "(zAlias[u_1,u_2,u_3,u_4])", 4);
    registry["aUser"] = gl::LogicalEntity("existence", {"(in[1,u_1])", "(zAlias[u_1,1,u_2,u_3])"},
        "(aUser[u_1,u_2,u_3])", 3);
    analyzer.compilationReuse.registerLoadedNamedCompilations({"aUser", "bWinner", "zAlias"});
    ASSERT_TRUE(analyzer.compilationReuse.state().namedCompilationOrder
        == std::vector<std::string>({"zAlias", "aUser", "bWinner"}));
    ASSERT_EQ(analyzer.compilationReuse.aliases().size(), std::size_t(1));
    const auto& alias = analyzer.compilationReuse.aliases().at("bWinner");
    ASSERT_EQ(alias.target, std::string("zAlias"));
    ASSERT_TRUE(alias.arguments == std::vector<int>({2, 1, 3, 4}));

    const auto encode = [](std::initializer_list<const char*> texts) {
        std::vector<gl::EncodedExpression> out;
        for (const char* text : texts) out.emplace_back(text, "main");
        return out;
    };
    const auto viaAlias = encode({"(bWinner[u_a,u_b,u_c,u_d])", "(in[u_a,u_e])"});
    const auto viaWinner = encode({"(in[u_a,u_e])", "(zAlias[u_b,u_a,u_c,u_d])"});
    const auto otherOrder = encode({"(zAlias[u_a,u_b,u_c,u_d])", "(in[u_a,u_e])"});
    const auto& reuse = analyzer.compilationReuse;
    ASSERT_TRUE(reuse.registryReuseKey(viaAlias, {}, "and").first == reuse.registryReuseKey(viaWinner, {}, "and").first);
    ASSERT_FALSE(reuse.registryReuseKey(viaAlias, {}, "and").first == reuse.registryReuseKey(otherOrder, {}, "and").first);
    const auto resolved = reuse.resolvedAliases(viaAlias);
    ASSERT_EQ(resolved[0].original, std::string("(zAlias[u_b,u_a,u_c,u_d])"));
    ASSERT_EQ(resolved[1].original, std::string("(in[u_a,u_e])"));
    // A rule keeps every name: a rule deriving bWinner is not the rule
    // deriving zAlias, and its key reads no alias.
    const auto premises = encode({"(in[u_a,u_e])"});
    ASSERT_FALSE(reuse.registryReuseKey(premises, encode({"(bWinner[u_a,u_b,u_c,u_d])"}), "implication").first
        == reuse.registryReuseKey(premises, encode({"(zAlias[u_b,u_a,u_c,u_d])"}), "implication").first);
    ASSERT_TRUE(reuse.registryReuseKey(premises, encode({"(bWinner[u_a,u_b,u_c,u_d])"}), "implication").first
        == gl::CompilationReuse::canonicalReuseKey(premises, encode({"(bWinner[u_a,u_b,u_c,u_d])"})).first);
}

// The permutation between two definitions of one key: slot j of the target
// takes the source slot that shares its key slot.
TEST(compilation_reuse, slot_permutation_maps_target_slots_to_source_slots) {
    const gl::CompilationReuseValue source{{{"u_1", "u_2"}, {"u_2", "u_1"}, {"u_3", "u_3"}}, "source", {}};
    const gl::CompilationReuseValue target{{{"u_1", "u_1"}, {"u_2", "u_3"}, {"u_3", "u_2"}}, "target", {}};
    const auto permutation = gl::CompilationReuse::slotPermutation(source, target);
    ASSERT_EQ(permutation.target, std::string("target"));
    ASSERT_TRUE(permutation.arguments == std::vector<int>({2, 3, 1}));
    ASSERT_TRUE(gl::CompilationReuse::slotPermutation(target, target).arguments == std::vector<int>({1, 2, 3}));
}

// The orientation of an equality is part of every key: a proof states a = b
// and b = a as two statements, and the verifier and the Lean certificate
// compare an entity's stored spelling with the proved one literally. A
// conjunction with one equality turned round is a new conjunction, the same
// conjunction with other variable names is not, and a gate table whose rows
// write equalities the other way round is not the public gate.
TEST(compilation_reuse, a_body_with_an_equality_turned_round_is_another_body) {
    gl::tests::ProverFixture engine("Peano");
    const int conjunctions = engine.definitions.nextConjunction();
    const std::string first = compile(engine, "(&(=[a,b])(in3[a,b,c,f]))");
    ASSERT_EQ(engine.definitions.nextConjunction(), conjunctions + 1);
    ASSERT_EQ(operatorOf(compile(engine, "(&(in3[x,y,z,g])(=[x,y]))")), operatorOf(first));
    ASSERT_EQ(engine.definitions.nextConjunction(), conjunctions + 1);
    ASSERT_NE(operatorOf(compile(engine, "(&(=[b,a])(in3[a,b,c,f]))")), operatorOf(first));
    ASSERT_EQ(engine.definitions.nextConjunction(), conjunctions + 2);

    definePublic(engine, "gateTest", "i0,i1,a,b,c", 5, gateBody("000010101110"));
    const std::string turned =
        "!(&!(&(=[i0,a])(&(=[b,i0])(=[i0,c])))(&!(&(=[i0,a])(&(=[b,i1])(=[i0,c])))"
        "(&!(&(=[i1,a])(&(=[b,i0])(=[i1,c])))!(&(=[i1,a])(&(=[i1,b])(=[c,i0]))))))";
    ASSERT_NE(operatorOf(compile(engine, turned)), std::string("gateTest"));
}

// A GL binary written after a compile is keyed on load exactly as the
// compile keyed it: every key that names a definition of the hardware
// compile, with its slot mapping, and the alias. The loaded keys find the
// compiled entities: the reordered full adder and the body applying orGate
// mint nothing.
TEST(compilation_reuse, keys_of_a_loaded_binary_equal_the_keys_at_compile_time) {
    namespace fs = std::filesystem;
    gl::tests::ProverFixture engine("Peano");
    std::set<std::string> before;
    for (const auto& entry : engine.definitions.entries()) before.insert(entry.first);
    defineHardware(engine);
    ASSERT_EQ(compile(engine, kReorderedFullAdder), std::string("(fullAdder[k0,k1,p,q,r,s,w])"));
    const std::string synonymBody = "!(>[t](orGate[i0,i1,a,b,t])!(xorGate[i0,i1,t,c,d]))";
    const std::string synonymCompact = compile(engine, synonymBody);
    std::set<std::string> created;
    for (const auto& entry : engine.definitions.entries())
        if (!before.count(entry.first)) created.insert(entry.first);
    const auto createdKeys = [&created](const gl::CompilationReuseMap& map) {
        gl::CompilationReuseMap selected;
        for (const auto& [key, value] : map)
            if (created.count(std::get<1>(value))) selected.emplace(key, value);
        return selected;
    };
    const gl::CompilationReuseMap compiledKeys = createdKeys(engine.compilationReuse.entries());
    const gl::CompilationReuseMap compiledPublicKeys = createdKeys(engine.compilationReuse.publicEntries());
    ASSERT_GE(compiledPublicKeys.size(), std::size_t(3));
    ASSERT_GE(compiledKeys.size(), compiledPublicKeys.size());

    const fs::path directory = fs::temp_directory_path() / "gl_reuse_key_round_trip";
    fs::remove_all(directory);
    ASSERT_TRUE(fs::create_directories(directory));
    engine.compilationPersistence.exportCompiledExpressionsJSON(directory);
    gl::tests::ProverFixture loaded("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(loaded.definitions).clear();
    loaded.compilationReuse.clear();
    loaded.compilationPersistence.loadGlBinary(directory / "GL_binary_Peano.json");
    fs::remove_all(directory);

    ASSERT_TRUE(createdKeys(loaded.compilationReuse.entries()) == compiledKeys);
    ASSERT_TRUE(createdKeys(loaded.compilationReuse.publicEntries()) == compiledPublicKeys);
    const auto& compiledAlias = engine.compilationReuse.aliases().at("orGate");
    const auto& loadedAlias = loaded.compilationReuse.aliases().at("orGate");
    ASSERT_EQ(loadedAlias.target, compiledAlias.target);
    ASSERT_TRUE(loadedAlias.arguments == compiledAlias.arguments);

    const int existences = loaded.definitions.nextExistence();
    const int conjunctions = loaded.definitions.nextConjunction();
    ASSERT_EQ(compile(loaded, kReorderedFullAdder), std::string("(fullAdder[k0,k1,p,q,r,s,w])"));
    ASSERT_EQ(compile(loaded, synonymBody), synonymCompact);
    ASSERT_EQ(loaded.definitions.nextExistence(), existences);
    ASSERT_EQ(loaded.definitions.nextConjunction(), conjunctions);
}

// The preparation passes' added-entry walk against a set of the names present
// at the recording: entries inserted around the recorded ones are added, an
// existing name assigned anew keeps its node and is not.
TEST(supporting_rule_compiler, entries_added_since_recording_match_the_name_set) {
    gl::CompiledExpressionMap map;
    const auto entity = [](const std::string& name) {
        return gl::LogicalEntity("atomic", {""}, "(" + name + "[u_1])", 1);
    };
    for (const char* name : { "b", "d", "f", "h" }) map[name] = entity(name);
    std::vector<const gl::LogicalEntity*> present;
    std::set<std::string> names;
    for (const auto& [name, recorded] : map) {
        present.push_back(&recorded);
        names.insert(name);
    }
    for (const char* name : { "a", "c", "e", "g", "i" }) map[name] = entity(name);
    map["d"] = entity("d2");

    std::vector<std::pair<std::string, bool>> visited;
    gl::SupportingRuleCompiler::forEachEntryWithAdded(map, present,
        [&](const std::string& name, gl::LogicalEntity&, bool added) { visited.emplace_back(name, added); });
    ASSERT_EQ(visited.size(), map.size());
    std::size_t index = 0;
    for (const auto& [name, unused] : map) {
        (void)unused;
        ASSERT_EQ(visited[index].first, name);
        ASSERT_EQ(visited[index].second, names.count(name) == 0);
        ++index;
    }

    // The visitor may change the entry it is given.
    gl::SupportingRuleCompiler::forEachEntryWithAdded(map, present,
        [](const std::string&, gl::LogicalEntity& visitedEntity, bool added) {
            if (added) visitedEntity.contrapositionPrepared = true;
        });
    ASSERT_TRUE(map.at("a").contrapositionPrepared);
    ASSERT_FALSE(map.at("b").contrapositionPrepared);

    // Recorded now: nothing is added. Recorded nothing: everything is.
    present.clear();
    for (const auto& [name, recorded] : map) { (void)name; present.push_back(&recorded); }
    int added = 0;
    gl::SupportingRuleCompiler::forEachEntryWithAdded(map, present,
        [&](const std::string&, gl::LogicalEntity&, bool isAdded) { added += isAdded ? 1 : 0; });
    ASSERT_EQ(added, 0);
    gl::SupportingRuleCompiler::forEachEntryWithAdded(map, {},
        [&](const std::string&, gl::LogicalEntity&, bool isAdded) { added += isAdded ? 1 : 0; });
    ASSERT_EQ(added, static_cast<int>(map.size()));
}

TEST(compiled_definition_registry, configure_preserves_definitions_and_exposes_const_views) {
    gl::CompiledDefinitionRegistry registry;
    gl::CompiledDefinitionFixture::compiledExpressions(registry)["known"] =
        gl::LogicalEntity("atomic", {""}, "(known[u_1])", 1);
    ce::CoreExpressionMap configurations;
    ce::CoreExpressionConfig operation(2, std::string(), "(operation[1,2])");
    operation.inputArgs = {"1"};
    operation.outputArgs = {"2"};
    configurations["operation"] = operation;
    configurations["predicate"] = ce::CoreExpressionConfig(1, std::string(), "(predicate[1])");
    registry.configure(configurations);
    const auto& view = registry;
    ASSERT_EQ(view.configurations().size(), std::size_t(2));
    ASSERT_EQ(view.operatorNames().size(), std::size_t(1));
    ASSERT_TRUE(view.operatorNames().count("operation") == 1);
    ASSERT_TRUE(view.coreConfig(gl::StrSpan("operation", 9)) == &view.configurations().at("operation"));
    ASSERT_TRUE(view.coreConfig(gl::StrSpan("missing", 7)) == nullptr);
    ASSERT_TRUE(view.compiledEntity(gl::StrSpan("known", 5)) == &view.entries().at("known"));
    ASSERT_TRUE(view.compiledEntity(gl::StrSpan("missing", 7)) == nullptr);
    ASSERT_TRUE(view.typedEqualityEntity(gl::StrSpan("P(1)", 4)) == nullptr);
    ASSERT_TRUE(view.configuredNames().empty());
    ASSERT_TRUE(view.baseNames().empty());
    ASSERT_EQ(view.nextImplication(), 0);
    ASSERT_EQ(view.nextExistence(), 0);
    ASSERT_EQ(view.nextConjunction(), 0);
    ASSERT_EQ(view.nextOr(), 0);
    ASSERT_EQ(view.nextVariable(), 0);
    int visited = 0;
    view.forEachCompiledOr([&](const std::string&, const gl::LogicalEntity&) { ++visited; return false; });
    ASSERT_EQ(visited, 0);
    registry.configure({});
    ASSERT_TRUE(view.configurations().empty());
    ASSERT_TRUE(view.operatorNames().empty());
    ASSERT_EQ(view.entries().size(), std::size_t(1));
}

TEST(compiled_definition_registry, mark_compiled_entity_dirty_routes_by_category_and_overwrite_falls_back) {
    gl::CompiledDefinitionRegistry registry;
    using F = gl::CompiledDefinitionFixture;
    F::fullOrRescan(registry) = false;
    F::fullContrapositionRescan(registry) = false;
    F::fullConjunctionRescan(registry) = false;
    F::fullSupportingRescan(registry) = false;
    F::fullDisintegrationRescan(registry) = false;
    F::contrapositionAndSupportDirty(registry) = false;
    F::disintegrationPackagesDirty(registry) = false;
    F::reducedOrClosureDirty(registry) = false;

    std::vector<std::string> log;
    F::newEntityLog(registry) = &log;

    // Atomic inserts touch no derived cache queue, only the active new-entity log.
    F::markCompiledEntityDirty(registry, "atomA", "atomic", /*isNew=*/true);
    ASSERT_TRUE(!F::reducedOrClosureDirty(registry));
    ASSERT_TRUE(!F::contrapositionAndSupportDirty(registry));
    ASSERT_TRUE(!F::disintegrationPackagesDirty(registry));
    ASSERT_TRUE(F::pendingOrEntities(registry).empty());
    ASSERT_TRUE(F::pendingExistenceEntities(registry).empty());
    ASSERT_TRUE(F::pendingContrapositionEntities(registry).empty());
    ASSERT_EQ(log.size(), std::size_t(1));
    ASSERT_EQ(log[0], std::string("atomA"));

    F::markCompiledEntityDirty(registry, "orA", "or", /*isNew=*/true);
    ASSERT_TRUE(F::reducedOrClosureDirty(registry));
    ASSERT_EQ(F::pendingOrEntities(registry).size(), std::size_t(1));
    ASSERT_EQ(F::pendingOrEntities(registry)[0], std::string("orA"));
    ASSERT_TRUE(!F::contrapositionAndSupportDirty(registry));
    ASSERT_TRUE(!F::disintegrationPackagesDirty(registry));

    F::markCompiledEntityDirty(registry, "andA", "and", /*isNew=*/true);
    ASSERT_TRUE(F::contrapositionAndSupportDirty(registry));
    ASSERT_EQ(F::pendingContrapositionEntities(registry).size(), std::size_t(1));
    ASSERT_EQ(F::pendingConjunctionEntities(registry).size(), std::size_t(1));
    ASSERT_TRUE(F::pendingSupportingEntities(registry).empty());

    F::markCompiledEntityDirty(registry, "impA", "implication", /*isNew=*/true);
    ASSERT_EQ(F::pendingContrapositionEntities(registry).size(), std::size_t(2));
    ASSERT_EQ(F::pendingSupportingEntities(registry).size(), std::size_t(1));
    ASSERT_EQ(F::pendingSupportingEntities(registry)[0], std::string("impA"));

    F::markCompiledEntityDirty(registry, "exA", "existence", /*isNew=*/true);
    ASSERT_TRUE(F::disintegrationPackagesDirty(registry));
    ASSERT_EQ(F::pendingExistenceEntities(registry).size(), std::size_t(1));
    ASSERT_EQ(F::pendingExistenceEntities(registry)[0], std::string("exA"));
    ASSERT_EQ(log.size(), std::size_t(5));

    // Overwriting an existing entry falls back to full rescans and clears pending queues.
    F::newEntityLog(registry) = nullptr;
    F::markCompiledEntityDirty(registry, "impA", "implication", /*isNew=*/false);
    ASSERT_TRUE(F::fullOrRescan(registry));
    ASSERT_TRUE(F::fullContrapositionRescan(registry));
    ASSERT_TRUE(F::fullConjunctionRescan(registry));
    ASSERT_TRUE(F::fullSupportingRescan(registry));
    ASSERT_TRUE(F::fullDisintegrationRescan(registry));
    ASSERT_TRUE(F::pendingOrEntities(registry).empty());
    ASSERT_TRUE(F::pendingExistenceEntities(registry).empty());
    ASSERT_TRUE(F::pendingContrapositionEntities(registry).empty());
    ASSERT_TRUE(F::pendingConjunctionEntities(registry).empty());
    ASSERT_TRUE(F::pendingSupportingEntities(registry).empty());
}

TEST(compiled_definition_registry, incremental_supporting_compilers_process_deduped_queues_and_preserve_midpass_dirty) {
    gl::tests::ProverFixture engine("Peano");
    auto& registry = engine.definitions;
    using F = gl::CompiledDefinitionFixture;

    // Fresh atomic predicates used to keep every test entity distinct from Peano's registry.
    for (const char* name : { "incP", "incQ", "incR", "incS" }) {
        const std::string signature = std::string("(") + name + "[1,2])";
        F::coreExpressionMap(registry)[name] = ce::CoreExpressionConfig(2, signature, signature);
        ASSERT_EQ(compile(engine, "(" + std::string(name) + "[a,b])"), "(" + std::string(name) + "[a,b])");
    }
    const std::string sig3 = "(incT[1,2,3])";
    F::coreExpressionMap(registry)["incT"] = ce::CoreExpressionConfig(3, sig3, sig3);
    ASSERT_EQ(compile(engine, "(incT[a,b,c])"), "(incT[a,b,c])");

    // Initial full flush clears all dirty and full-rescan flags.
    engine.orRuleCompiler.preMintReducedOrs();
    ASSERT_TRUE(!F::reducedOrClosureDirty(registry));
    ASSERT_TRUE(!F::contrapositionAndSupportDirty(registry));
    ASSERT_TRUE(!F::disintegrationPackagesDirty(registry));
    ASSERT_TRUE(!F::fullOrRescan(registry));
    ASSERT_TRUE(!F::fullContrapositionRescan(registry));
    ASSERT_TRUE(!F::fullConjunctionRescan(registry));
    ASSERT_TRUE(!F::fullSupportingRescan(registry));
    ASSERT_TRUE(!F::fullDisintegrationRescan(registry));
    ASSERT_TRUE(F::newEntityLog(registry) == nullptr);

    // 1. Incremental preMintReducedOrs with duplicate queue entry and 3-leaf OR closure.
    const std::string or3 = engine.orRuleCompiler.findOrMintOrOperator(
        { "(incP[u_1,u_2])", "(incQ[u_2,u_3])", "(incR[u_1,u_3])" }, 3);
    ASSERT_TRUE(!F::fullOrRescan(registry));
    ASSERT_TRUE(F::reducedOrClosureDirty(registry));
    F::pendingOrEntities(registry).push_back(or3); // duplicate entry exercises dedup + sort
    engine.orRuleCompiler.preMintReducedOrs();
    ASSERT_TRUE(!F::reducedOrClosureDirty(registry));
    ASSERT_TRUE(F::pendingOrEntities(registry).empty());
    ASSERT_TRUE(registry.compiledOrIndexSynced());
    const gl::LogicalEntity* or3Entity = registry.compiledEntity(gl::StrSpan(or3));
    ASSERT_TRUE(or3Entity != nullptr);
    ASSERT_EQ(static_cast<int32_t>(or3Entity->implications.size()),
        gl::OrRuleCompiler::expectedOrImplicationCount(3));
    ASSERT_TRUE(!F::contrapositionAndSupportDirty(registry));

    // 2. Incremental compileContrapositionFamilies + compileConjunctionRefutations
    //    including grouped-carrier preparedBefore advancing discoverWalkGeneration.
    const std::string carrierHeadRaw = compile(engine, "(&(incP[a,c])(incQ[b,c]))");
    const std::string carrierHead = ce::replaceKeysInString(
        carrierHeadRaw, std::map<std::string, std::string>{ { "a", "x" }, { "b", "y" }, { "c", "u_1" } });
    const std::string carrierCompact = engine.structuralCompiler.compileImplicationToCompact(
        gl::ImplicationBuilder::reconstructImplicationFullBind(
            { "(incT[u_1,x,y])" }, carrierHead));
    const std::string carrierName = operatorOf(carrierCompact);
    engine.orRuleCompiler.preMintReducedOrs();
    ASSERT_TRUE(!F::contrapositionAndSupportDirty(registry));
    // Simulate a carrier previously prepared with an empty contrapositives list
    // so grouped-carrier resolution exercises the preparedBefore generation bump.
    F::compiledExpressions(registry).at(carrierName).contrapositives.clear();
    F::fullOrRescan(registry) = false;
    F::fullContrapositionRescan(registry) = false;
    F::fullConjunctionRescan(registry) = false;
    F::fullSupportingRescan(registry) = false;
    F::fullDisintegrationRescan(registry) = false;
    F::reducedOrClosureDirty(registry) = false;
    F::contrapositionAndSupportDirty(registry) = false;
    F::disintegrationPackagesDirty(registry) = false;
    const int32_t genBefore = registry.discoverWalkGeneration();
    const std::string impA = engine.structuralCompiler.compileImplicationToCompact(
        gl::ImplicationBuilder::reconstructImplicationFullBind(
            { "(incT[u_1,x,y])" }, "(incP[x,u_1])"));
    const std::string impB = engine.structuralCompiler.compileImplicationToCompact(
        gl::ImplicationBuilder::reconstructImplicationFullBind(
            { "(incT[u_1,x,y])" }, "(incQ[y,u_1])"));
    const std::string famCompact = compile(engine, "(&" + impA + impB + ")");
    const std::string famName = operatorOf(famCompact);
    ASSERT_TRUE(!F::fullContrapositionRescan(registry));
    ASSERT_TRUE(!F::fullConjunctionRescan(registry));
    ASSERT_TRUE(F::contrapositionAndSupportDirty(registry));
    F::pendingContrapositionEntities(registry).push_back(famName);
    F::pendingConjunctionEntities(registry).push_back(famName);
    engine.supportingRuleCompiler.compileContrapositionFamilies();
    ASSERT_TRUE(!F::contrapositionAndSupportDirty(registry));
    ASSERT_TRUE(F::pendingContrapositionEntities(registry).empty());
    ASSERT_TRUE(F::pendingConjunctionEntities(registry).empty());
    ASSERT_TRUE(F::pendingSupportingEntities(registry).empty());
    ASSERT_TRUE(registry.discoverWalkGeneration() > genBefore);
    const gl::LogicalEntity* famEntity = registry.compiledEntity(gl::StrSpan(famName));
    ASSERT_TRUE(famEntity != nullptr);
    ASSERT_TRUE(famEntity->contrapositionPrepared);
    ASSERT_TRUE(famEntity->conjunctionRefutationsPrepared);
    ASSERT_TRUE(!famEntity->contrapositives.empty());
    ASSERT_TRUE(!famEntity->conjunctionRefutations.empty());
    const gl::LogicalEntity* carrierEntity = registry.compiledEntity(gl::StrSpan(carrierName));
    ASSERT_TRUE(carrierEntity != nullptr && !carrierEntity->contrapositives.empty());
    for (const auto& pair : famEntity->conjunctionRefutations) {
        const gl::LogicalEntity* helper = registry.compiledEntity(gl::StrSpan(operatorOf(pair.second)));
        ASSERT_TRUE(helper != nullptr && helper->supportingImplicationAuxiliary);
        ASSERT_TRUE(helper->contrapositionAuxiliary && helper->contrapositionPrepared);
    }

    // 3. Incremental compileSupportingImplications on a negated conjunction premise.
    const std::string conjName = operatorOf(compile(engine, "(&(incP[a,b])(incQ[b,a]))"));
    const std::string supCompact = engine.structuralCompiler.compileImplicationToCompact(
        gl::ImplicationBuilder::reconstructImplicationFullBind(
            { "!(" + conjName + "[x,y])" }, "(incS[x,y])"));
    const std::string supName = operatorOf(supCompact);
    ASSERT_TRUE(!F::fullSupportingRescan(registry));
    F::pendingSupportingEntities(registry).push_back(supName);
    engine.supportingRuleCompiler.compileContrapositionFamilies();
    ASSERT_TRUE(!F::contrapositionAndSupportDirty(registry));
    ASSERT_TRUE(F::pendingContrapositionEntities(registry).empty());
    ASSERT_TRUE(F::pendingSupportingEntities(registry).empty());
    const gl::LogicalEntity* supEntity = registry.compiledEntity(gl::StrSpan(supName));
    ASSERT_TRUE(supEntity != nullptr && supEntity->supportingImplicationsPrepared);
    ASSERT_TRUE(!supEntity->supportingImplications.empty());
    for (const std::string& helperCompact : supEntity->supportingImplications) {
        const gl::LogicalEntity* helper = registry.compiledEntity(gl::StrSpan(operatorOf(helperCompact)));
        ASSERT_TRUE(helper != nullptr && helper->supportingImplicationAuxiliary);
        ASSERT_TRUE(helper->contrapositionAuxiliary && helper->contrapositionPrepared);
    }

    // 4. Incremental compileDisintegrationPackages with duplicate queue entry.
    const std::string exCompact = compile(engine, "!(>[w](incP[a,w])!(incQ[w,b]))");
    const std::string exName = operatorOf(exCompact);
    const gl::LogicalEntity* exBefore = registry.compiledEntity(gl::StrSpan(exName));
    ASSERT_TRUE(exBefore != nullptr && exBefore->category == "existence");
    ASSERT_TRUE(!F::fullDisintegrationRescan(registry));
    ASSERT_TRUE(F::disintegrationPackagesDirty(registry));
    F::pendingExistenceEntities(registry).push_back(exName);
    engine.supportingRuleCompiler.compileDisintegrationPackages();
    ASSERT_TRUE(!F::disintegrationPackagesDirty(registry));
    ASSERT_TRUE(F::pendingExistenceEntities(registry).empty());
    const gl::LogicalEntity* exEntity = registry.compiledEntity(gl::StrSpan(exName));
    ASSERT_TRUE(exEntity != nullptr && exEntity->shotsPrepared);

    // 5. Mid-pass markCompiledExpressionsDirty() in compileContrapositionFamilies
    //    must preserve contrapositionAndSupportDirty and fullContrapositionRescan.
    {
        const std::string targetImp = operatorOf(engine.structuralCompiler.compileImplicationToCompact(
            gl::ImplicationBuilder::reconstructImplicationFullBind(
                { "(incR[x,u_1])" }, "(incS[u_1,x])")));
        const std::string stubName = "implication" + std::to_string(registry.nextImplication());
        auto& map = F::compiledExpressions(registry);
        map[stubName] = gl::LogicalEntity("atomic", { "" }, "(" + stubName + "[u_1])", 1);
        F::fullOrRescan(registry) = false;
        F::fullContrapositionRescan(registry) = false;
        F::fullConjunctionRescan(registry) = false;
        F::fullSupportingRescan(registry) = false;
        F::fullDisintegrationRescan(registry) = false;
        F::reducedOrClosureDirty(registry) = false;
        F::disintegrationPackagesDirty(registry) = false;
        F::contrapositionAndSupportDirty(registry) = true;
        F::pendingContrapositionEntities(registry) = { targetImp };
        F::pendingConjunctionEntities(registry).clear();
        F::pendingSupportingEntities(registry).clear();
        engine.supportingRuleCompiler.compileContrapositionFamilies();
        ASSERT_TRUE(F::fullContrapositionRescan(registry));
        ASSERT_TRUE(F::contrapositionAndSupportDirty(registry));
    }

    // 6. Mid-pass markCompiledExpressionsDirty() in preMintReducedOrs
    //    must preserve reducedOrClosureDirty and fullOrRescan.
    {
        gl::tests::ProverFixture orEngine("Peano");
        auto& orReg = orEngine.definitions;
        for (const char* name : { "midP", "midQ", "midR" }) {
            const std::string signature = std::string("(") + name + "[1,2])";
            F::coreExpressionMap(orReg)[name] = ce::CoreExpressionConfig(2, signature, signature);
            ASSERT_EQ(compile(orEngine, "(" + std::string(name) + "[a,b])"), "(" + std::string(name) + "[a,b])");
        }
        orEngine.orRuleCompiler.preMintReducedOrs();
        const std::string orMid = orEngine.orRuleCompiler.findOrMintOrOperator(
            { "(midP[u_1,u_2])", "(midQ[u_2,u_3])", "(midR[u_1,u_3])" }, 3);
        // Stub upcoming implication slots so subset-exclusion compilation hits isNew == false mid-pass.
        const int baseImpl = orReg.nextImplication();
        auto& orMap = F::compiledExpressions(orReg);
        for (int offset = 0; offset < 12; ++offset) {
            const std::string stubName = "implication" + std::to_string(baseImpl + offset);
            orMap[stubName] = gl::LogicalEntity("atomic", { "" }, "(" + stubName + "[u_1])", 1);
        }
        F::fullOrRescan(orReg) = false;
        F::reducedOrClosureDirty(orReg) = true;
        F::pendingOrEntities(orReg) = { orMid };
        orEngine.orRuleCompiler.preMintReducedOrs();
        ASSERT_TRUE(F::fullOrRescan(orReg));
        ASSERT_TRUE(F::reducedOrClosureDirty(orReg));
    }
}

TEST(compiled_definition_registry, static_definition_image_matches_host_and_reclaims_blocks) {
    auto spanEq = [](const gl::StrSpan& sp, const std::string& s) {
        return gl::equalSpans(sp, gl::StrSpan(s));
    };
    auto strVecEq = [&](const gl::StaticSpan<gl::StrSpan>& actual, const std::vector<std::string>& expected) {
        if (actual.size() != static_cast<int32_t>(expected.size())) return false;
        for (int32_t i = 0; i < actual.size(); ++i) {
            if (!spanEq(actual[i], expected[static_cast<std::size_t>(i)])) return false;
        }
        return true;
    };
    auto intVecEq = [](const gl::StaticSpan<int32_t>& actual, const auto& expected) {
        if (actual.size() != static_cast<int32_t>(expected.size())) return false;
        for (int32_t i = 0; i < actual.size(); ++i) {
            if (actual[i] != static_cast<int32_t>(expected[static_cast<std::size_t>(i)])) return false;
        }
        return true;
    };
    auto entityEq = [&](const gl::StaticLogicalEntity& s, const gl::LogicalEntity& h) {
        ASSERT_TRUE(spanEq(s.categoryText, h.category));
        ASSERT_TRUE(s.category == gl::entityCategoryFromSpan(gl::StrSpan(h.category)));
        ASSERT_TRUE(strVecEq(s.elements, h.elements));
        ASSERT_TRUE(spanEq(s.signature, h.signature));
        ASSERT_EQ(s.arity, static_cast<int32_t>(h.arity));
        ASSERT_TRUE(spanEq(s.definedSet, h.definedSet));
        ASSERT_EQ(s.symmetricDigitSlots[0], h.symmetricDigitSlots[0]);
        ASSERT_EQ(s.symmetricDigitSlots[1], h.symmetricDigitSlots[1]);
        ASSERT_EQ(s.caseTable, h.caseTable);
        ASSERT_TRUE(strVecEq(s.implications, h.implications));
        ASSERT_EQ(s.integrationImplications.size(), static_cast<int32_t>(h.integrationImplications.size()));
        for (int32_t i = 0; i < s.integrationImplications.size(); ++i) {
            const auto& si = s.integrationImplications[i];
            const auto& hi = h.integrationImplications[static_cast<std::size_t>(i)];
            ASSERT_TRUE(spanEq(si.compact, hi.compact));
            ASSERT_TRUE(si.kind == hi.kind);
            ASSERT_EQ(si.cites, hi.cites);
        }
        ASSERT_EQ(s.contrapositives.size(), static_cast<int32_t>(h.contrapositives.size()));
        for (int32_t i = 0; i < s.contrapositives.size(); ++i) {
            const auto& sc = s.contrapositives[i];
            const auto& hc = h.contrapositives[static_cast<std::size_t>(i)];
            ASSERT_TRUE(strVecEq(sc.sources, hc.sources));
            ASSERT_TRUE(spanEq(sc.sourceRule, hc.sourceRule));
            ASSERT_TRUE(spanEq(sc.reverseRule, hc.reverseRule));
        }
        ASSERT_EQ(s.contrapositionPrepared, h.contrapositionPrepared);
        ASSERT_EQ(s.contrapositionAuxiliary, h.contrapositionAuxiliary);
        ASSERT_EQ(s.conjunctionRefutations.size(), static_cast<int32_t>(h.conjunctionRefutations.size()));
        for (int32_t i = 0; i < s.conjunctionRefutations.size(); ++i) {
            ASSERT_TRUE(spanEq(s.conjunctionRefutations[i].first, h.conjunctionRefutations[static_cast<std::size_t>(i)].first));
            ASSERT_TRUE(spanEq(s.conjunctionRefutations[i].second, h.conjunctionRefutations[static_cast<std::size_t>(i)].second));
        }
        ASSERT_EQ(s.conjunctionRefutationsPrepared, h.conjunctionRefutationsPrepared);
        ASSERT_TRUE(strVecEq(s.supportingImplications, h.supportingImplications));
        ASSERT_TRUE(strVecEq(s.composedSupportingImplications, h.composedSupportingImplications));
        ASSERT_EQ(s.supportingImplicationsPrepared, h.supportingImplicationsPrepared);
        ASSERT_EQ(s.supportingImplicationAuxiliary, h.supportingImplicationAuxiliary);
        ASSERT_TRUE(strVecEq(s.shotBinders, h.shotBinders));
        ASSERT_TRUE(strVecEq(s.shotPlaceholders, h.shotPlaceholders));
        ASSERT_EQ(s.shots.size(), static_cast<int32_t>(h.shots.size()));
        for (int32_t i = 0; i < s.shots.size(); ++i) {
            const auto& ss = s.shots[i];
            const auto& hs = h.shots[static_cast<std::size_t>(i)];
            ASSERT_TRUE(spanEq(ss.universal, hs.universal));
            ASSERT_TRUE(strVecEq(ss.premises, hs.premises));
            ASSERT_TRUE(spanEq(ss.head, hs.head));
            ASSERT_EQ(ss.binder, hs.binder);
        }
        ASSERT_EQ(s.shotsPrepared, h.shotsPrepared);
        ASSERT_TRUE(intVecEq(s.singleValuedSlots, h.singleValuedSlots));
    };

    for (const char* batch : { "Peano", "FTA" }) {
        gl::tests::ProverFixture fixture(batch);
        auto& reg = fixture.definitions;
        // Inject a synthetic tableJoin, finite table OR, and non-table OR.
        gl::CompiledDefinitionRegistry::TableJoinEntry tj;
        tj.compact = "(or999[tj1,tj2])";
        tj.arity = 2;
        tj.needed = { { 1, 2 }, { 2, 3 } };
        gl::CompiledDefinitionFixture::tableJoins(reg)["(finTbl[1,2])|1"] = tj;
        gl::CompiledDefinitionFixture::compiledExpressions(reg)["finTbl"] =
            gl::LogicalEntity("or", { "(=[u_1,u_2])", "(=[u_2,u_1])" }, "(finTbl[u_1,u_2])", 2);
        reg.indexCompiledOr("finTbl");
        gl::CompiledDefinitionFixture::sync(reg);

        const gl::StaticDefinitionImage& img = reg.staticImage();
        ASSERT_TRUE(img.synced());
        ASSERT_TRUE(img.blocksHeld() > 0);
        ASSERT_TRUE(img.bytesUsed() > 0);

        for (const auto& [name, cfg] : reg.configurations()) {
            const gl::StaticCoreConfig* sc = img.coreConfig(gl::StrSpan(name));
            ASSERT_TRUE(sc != nullptr);
            ASSERT_EQ(sc->arity, cfg.arity);
            ASSERT_TRUE(spanEq(sc->signature, cfg.signature));
            ASSERT_EQ(sc->definitionSets.size(), static_cast<int32_t>(cfg.definitionSets.size()));
            for (int slot = 1; slot <= cfg.arity + 1; ++slot) {
                const auto* hds = gl::CompiledDefinitionRegistry::findDefinitionSet(&cfg, slot);
                const auto* sds = gl::StaticDefinitionImage::findDefinitionSet(sc, slot);
                ASSERT_EQ(sds != nullptr, hds != nullptr);
                if (hds != nullptr) {
                    ASSERT_TRUE(spanEq(sds->pattern, hds->first));
                    ASSERT_EQ(sds->mandatory, hds->second);
                }
            }
            ASSERT_TRUE(strVecEq(sc->inputArgs, cfg.inputArgs));
            ASSERT_TRUE(strVecEq(sc->outputArgs, cfg.outputArgs));
            ASSERT_TRUE(strVecEq(sc->uniquelyDefinableArgs, cfg.uniquelyDefinableArgs));
            ASSERT_TRUE(strVecEq(sc->noInductionArgs, cfg.noInductionArgs));
            ASSERT_TRUE(intVecEq(sc->inputIndices, cfg.inputIndices));
            ASSERT_TRUE(intVecEq(sc->outputIndices, cfg.outputIndices));
            ASSERT_TRUE(intVecEq(sc->uniquelyDefinableIndices, cfg.uniquelyDefinableIndices));
            ASSERT_TRUE(intVecEq(sc->noInductionIndices, cfg.noInductionIndices));
            ASSERT_TRUE(intVecEq(sc->fixedElementIndices, cfg.fixedElementIndices));
            ASSERT_EQ(sc->symmetric, cfg.symmetric);
            ASSERT_EQ(sc->typedThroughElements, cfg.typedThroughElements);
            ASSERT_EQ(sc->incubatorEqualityHead, cfg.incubatorEqualityHead);
            ASSERT_EQ(sc->incubatorBackReformulation, cfg.incubatorBackReformulation);
            ASSERT_EQ(sc->incubatorBroadcast, cfg.incubatorBroadcast);
            ASSERT_EQ(sc->incubatorNegatedHeadContradiction, cfg.incubatorNegatedHeadContradiction);
            ASSERT_EQ(img.isOperator(gl::StrSpan(name)), reg.operatorNames().count(name) != 0);
            ASSERT_EQ(img.isConfigured(gl::StrSpan(name)), reg.configuredNames().count(name) != 0);
        }

        for (const auto& [name, ent] : reg.entries()) {
            const gl::StaticLogicalEntity* se = img.compiledEntity(gl::StrSpan(name));
            ASSERT_TRUE(se != nullptr);
            entityEq(*se, ent);
            const std::string posExpr = "(" + name + "[a,b])";
            ASSERT_EQ(img.isConfiguredImplication(gl::StrSpan(posExpr)),
                      reg.isConfiguredImplication(gl::StrSpan(posExpr)));
            ASSERT_EQ(img.isConfiguredOr(gl::StrSpan(posExpr)),
                      reg.isConfiguredOr(gl::StrSpan(posExpr)));
            ASSERT_EQ(img.isFiniteTable(gl::StrSpan(posExpr)),
                      reg.isFiniteTable(gl::StrSpan(posExpr)));
            const auto* hor = reg.compiledOr(gl::StrSpan(name));
            const auto* sor = img.compiledOr(gl::StrSpan(name));
            ASSERT_EQ(sor != nullptr, hor != nullptr);
            if (hor != nullptr) {
                ASSERT_TRUE(spanEq(sor->name, hor->name));
                ASSERT_TRUE(strVecEq(sor->sigArgs, hor->sigArgs));
                ASSERT_EQ(sor->leafShapeSum, hor->leafShapeSum);
                ASSERT_EQ(sor->arity, hor->arity);
                ASSERT_EQ(sor->leafCount, hor->leafCount);
                ASSERT_EQ(sor->leaves.size(), hor->leafCount);
                for (int32_t li = 0; li < sor->leaves.size(); ++li) {
                    const auto& sl = sor->leaves[li];
                    const auto& hl = hor->leaves[static_cast<std::size_t>(li)];
                    ASSERT_TRUE(spanEq(sl.rawText, hl.rawText));
                    ASSERT_TRUE(spanEq(sl.headPrefix, hl.headPrefix));
                    ASSERT_TRUE(strVecEq(sl.argTexts, hl.argTexts));
                    ASSERT_EQ(sl.shapeHash, hl.shapeHash);
                    ASSERT_EQ(sl.arity, hl.arity);
                    ASSERT_EQ(sl.negated, hl.negated);
                    ASSERT_EQ(sl.hasBrackets, hl.hasBrackets);
                    ASSERT_EQ(sl.simpleAtom, hl.simpleAtom);
                    for (int32_t a = 0; a < gl::ExecutionParameters::MAX_ARITY; ++a) {
                        ASSERT_EQ(sl.sigSlot[a], hl.sigSlot[static_cast<std::size_t>(a)]);
                        ASSERT_EQ(sl.sigTokIdx[a], hl.sigTokIdx[static_cast<std::size_t>(a)]);
                    }
                }
                std::vector<std::string> hMatches, sMatches;
                reg.forEachCompiledOrWithShape(hor->leafCount, hor->leafShapeSum,
                    [&](const gl::CompiledDefinitionRegistry::CompiledOrEntry& e) {
                        hMatches.push_back(e.name);
                        return false;
                    });
                img.forEachCompiledOrWithShape(sor->leafCount, sor->leafShapeSum,
                    [&](const gl::StaticCompiledOrEntry& e) {
                        sMatches.push_back(e.name.toStdString());
                        return false;
                    });
                ASSERT_TRUE(sMatches == hMatches);
            }
        }

        const auto* stj = img.tableJoin(gl::StrSpan("(finTbl[1,2])|1"));
        ASSERT_TRUE(stj != nullptr);
        ASSERT_TRUE(spanEq(stj->compact, "(or999[tj1,tj2])"));
        ASSERT_EQ(stj->arity, 2);
        ASSERT_EQ(stj->needed.size(), 2);
        ASSERT_EQ(stj->needed[0].first, 1);
        ASSERT_EQ(stj->needed[0].second, 2);
        ASSERT_EQ(stj->needed[1].first, 2);
        ASSERT_EQ(stj->needed[1].second, 3);
        ASSERT_EQ(stj->needed.front().first, 1);
        ASSERT_EQ(stj->needed.front().second, 2);
        ASSERT_EQ(stj->needed.back().first, 2);
        ASSERT_EQ(stj->needed.back().second, 3);
        ASSERT_TRUE(reg.staticImageBytesUsed() > int64_t(0));
        ASSERT_EQ(img.bytesUsed(), reg.staticImageBytesUsed());
        ASSERT_TRUE(img.tableJoin(gl::StrSpan("missing_key")) == nullptr);
        ASSERT_TRUE(img.coreConfig(gl::StrSpan()) == nullptr);
        ASSERT_TRUE(img.compiledEntity(gl::StrSpan("no_such_entity")) == nullptr);
        ASSERT_TRUE(img.compiledOr(gl::StrSpan("no_such_or")) == nullptr);
        ASSERT_TRUE(img.typedEqualityEntity(gl::StrSpan("no_such_set")) == nullptr);
        ASSERT_TRUE(img.isFiniteTable(gl::StrSpan("(finTbl[a,b])")));
        ASSERT_FALSE(img.isFiniteTable(gl::StrSpan("!(finTbl[a,b])")));
        ASSERT_FALSE(img.isFiniteTable(gl::StrSpan("(no_such_or[a,b])")));

        const auto& hostSlots = reg.singleValuedSlotList();
        const auto staticSlots = img.singleValuedSlots();
        ASSERT_EQ(staticSlots.size(), static_cast<int32_t>(hostSlots.size()));
        for (int32_t i = 0; i < staticSlots.size(); ++i) {
            ASSERT_TRUE(spanEq(staticSlots[i].name, hostSlots[static_cast<std::size_t>(i)].first));
            ASSERT_EQ(staticSlots[i].slot, hostSlots[static_cast<std::size_t>(i)].second);
        }

        // Typed equality lookup matches host registry when present.
        for (const auto& t : gl::CompiledDefinitionFixture::typedEqualityEntities(reg)) {
            const gl::StaticLogicalEntity* ste = img.typedEqualityEntity(gl::StrSpan(t.label));
            ASSERT_TRUE(ste != nullptr);
            entityEq(*ste, t.entity);
        }

        // AnchorInfo::syncStatic() and nameSpan().
        fixture.anchorInfo.syncStatic();
        ASSERT_TRUE(spanEq(fixture.anchorInfo.nameSpan(), fixture.anchorInfo.name));

        // Copy leaves static image and lazy table-join request pool empty (0 blocks held).
        gl::CompiledDefinitionRegistry copied = reg;
        ASSERT_EQ(copied.staticImageBlocksHeld(), int64_t(0));
        ASSERT_EQ(copied.tableJoinRequestPoolBlocksHeld(), int64_t(0));
        ASSERT_TRUE(copied.takeTableJoinRequests().empty());
        ASSERT_EQ(copied.tableJoinRequestPoolBlocksHeld(), int64_t(0));

        // Lazy request pool allocates on first request, deduplicates, sorts, and releases cleanly.
        copied.requestTableJoin(gl::StrSpan("k_b"));
        ASSERT_TRUE(copied.tableJoinRequestPoolBlocksHeld() > 0);
        copied.requestTableJoin(gl::StrSpan("k_a"));
        copied.requestTableJoin(gl::StrSpan("k_b"));
        const std::vector<std::string> taken = copied.takeTableJoinRequests();
        ASSERT_TRUE(taken == (std::vector<std::string>{ "k_a", "k_b" }));
        ASSERT_TRUE(copied.takeTableJoinRequests().empty());
        copied.releaseTableJoinRequestPool();
        ASSERT_EQ(copied.tableJoinRequestPoolBlocksHeld(), int64_t(0));

        // Explicit clear returns every block held by a standalone StaticDefinitionImage.
        gl::StaticDefinitionImage standalone;
        ASSERT_EQ(standalone.blocksHeld(), int64_t(0));
        ASSERT_EQ(standalone.bytesUsed(), int64_t(0));
        ASSERT_FALSE(standalone.synced());
        standalone.rebuild(reg);
        ASSERT_TRUE(standalone.synced());
        ASSERT_TRUE(standalone.blocksHeld() > 0);
        ASSERT_TRUE(standalone.bytesUsed() > int64_t(0));
        standalone.clear();
        ASSERT_FALSE(standalone.synced());
        ASSERT_EQ(standalone.blocksHeld(), int64_t(0));
        ASSERT_EQ(standalone.bytesUsed(), int64_t(0));
    }

    // AnchorInfo default/value constructors sync inline name buffer immediately.
    ce::AnchorInfo emptyAnchor;
    ASSERT_TRUE(emptyAnchor.nameSpan().empty());
    ce::AnchorInfo namedAnchor("(AnchorX[1])", 1, {}, "AnchorX");
    ASSERT_TRUE(spanEq(namedAnchor.nameSpan(), "AnchorX"));
}

// Rule-18 unit test: StaticImageSyncDeferGuard coalesces nested syncStaticImage()
// calls into a single rebuild on outermost exit, clean guarded scopes rebuild zero
// times, compileConjunctionRefutations() on a clean registry rebuilds zero times,
// and synthetic finite-table "or" entities absent from coreExpressionMap still
// index into the compact hot-key table (SmallSlot).
TEST(compilation_state, static_image_sync_defer_guard_and_split_tables) {
    gl::tests::ProverFixture ea("Peano");
    gl::CompiledDefinitionRegistry& reg = ea.definitions;
    reg.syncStaticImage();
    const int64_t baseline = reg.staticImageRebuildCount();

    // Clean defer guard performs zero rebuilds.
    {
        gl::CompiledDefinitionRegistry::StaticImageSyncDeferGuard outer(reg);
        {
            gl::CompiledDefinitionRegistry::StaticImageSyncDeferGuard inner(reg);
            reg.syncStaticImage();
        }
        reg.syncStaticImage();
    }
    ASSERT_EQ(reg.staticImageRebuildCount(), baseline);

    // Nested defer guards over mutations coalesce all sync calls into exactly 1 rebuild.
    {
        gl::CompiledDefinitionRegistry::StaticImageSyncDeferGuard outer(reg);
        gl::CompiledDefinitionFixture::compiledExpressions(reg)["synth_fin_tbl"] =
            gl::LogicalEntity("or", { "(=[u_1,u_2])", "(=[u_2,u_1])" }, "(synth_fin_tbl[u_1,u_2])", 2);
        reg.syncStaticImage();
        {
            gl::CompiledDefinitionRegistry::StaticImageSyncDeferGuard inner(reg);
            gl::CompiledDefinitionFixture::compiledExpressions(reg)["synth_extra_atom"] =
                gl::LogicalEntity("atomic", {}, "(synth_extra_atom[u_1])", 1);
            reg.syncStaticImage();
        }
        ASSERT_EQ(reg.staticImageRebuildCount(), baseline);
    }
    ASSERT_EQ(reg.staticImageRebuildCount(), baseline + 1);

    // syncStaticImageNow() flushes immediately even while a defer guard is active.
    {
        gl::CompiledDefinitionRegistry::StaticImageSyncDeferGuard active(reg);
        gl::CompiledDefinitionFixture::compiledExpressions(reg)["synth_flush_atom"] =
            gl::LogicalEntity("atomic", {}, "(synth_flush_atom[u_1])", 1);
        reg.syncStaticImage();
        ASSERT_EQ(reg.staticImageRebuildCount(), baseline + 1);
        reg.syncStaticImageNow();
        ASSERT_EQ(reg.staticImageRebuildCount(), baseline + 2);
        ASSERT_TRUE(reg.staticImage().compiledEntity(gl::StrSpan("synth_flush_atom")) != nullptr);
    }
    ASSERT_EQ(reg.staticImageRebuildCount(), baseline + 2);

    // Verify split-table lookups: synthetic finite-table OR absent from coreExpressionMap
    // hits SmallSlot for isFiniteTable and EntitySlot for compiledEntity.
    const gl::StaticDefinitionImage& img = reg.staticImage();
    ASSERT_TRUE(img.isFiniteTable(gl::StrSpan("(synth_fin_tbl[a,b])")));
    ASSERT_TRUE(img.coreConfig(gl::StrSpan("synth_fin_tbl")) == nullptr);
    ASSERT_TRUE(img.compiledEntity(gl::StrSpan("synth_fin_tbl")) != nullptr);
    ASSERT_TRUE(img.compiledEntity(gl::StrSpan("synth_extra_atom")) != nullptr);
    ASSERT_FALSE(img.isFiniteTable(gl::StrSpan("(synth_extra_atom[a])")));

    // compileConjunctionRefutations() on a clean registry triggers zero rebuilds.
    const int64_t afterTables = reg.staticImageRebuildCount();
    ea.supportingRuleCompiler.compileConjunctionRefutations();
    ASSERT_EQ(reg.staticImageRebuildCount(), afterTables);
}

// Rule-18 differential unit test: incremental StaticDefinitionImage::applyIncremental()
// matches a fresh full StaticDefinitionImage::rebuild() field-for-field across inserts,
// overwrites, finite-table toggles, table doubling, OR-index appends, table joins,
// typed-equality entities, and single-valued slots; unchanged compileOrSymmetry leaves
// the snapshot clean; oversized keys miss cleanly.
TEST(compilation_state, static_image_incremental_patch_matches_rebuild) {
    gl::tests::ProverFixture ea("Peano");
    gl::CompiledDefinitionRegistry& reg = ea.definitions;
    reg.syncStaticImage();

    const auto sameSpan = [](gl::StrSpan a, gl::StrSpan b) {
        return a.len == b.len && (a.len == 0 || std::memcmp(a.ptr, b.ptr, static_cast<std::size_t>(a.len)) == 0);
    };
    const auto assertSameStrSpanList = [&](gl::StaticSpan<gl::StrSpan> a, gl::StaticSpan<gl::StrSpan> b) {
        ASSERT_EQ(a.size(), b.size());
        for (int32_t i = 0; i < a.size(); ++i) ASSERT_TRUE(sameSpan(a[i], b[i]));
    };
    const auto assertSameIntSpanList = [&](gl::StaticSpan<int32_t> a, gl::StaticSpan<int32_t> b) {
        ASSERT_EQ(a.size(), b.size());
        for (int32_t i = 0; i < a.size(); ++i) ASSERT_EQ(a[i], b[i]);
    };
    const auto assertSameEntity = [&](const gl::StaticLogicalEntity* a, const gl::StaticLogicalEntity* b) {
        ASSERT_TRUE((a == nullptr) == (b == nullptr));
        if (a == nullptr) return;
        ASSERT_EQ(static_cast<int>(a->category), static_cast<int>(b->category));
        ASSERT_TRUE(sameSpan(a->categoryText, b->categoryText));
        assertSameStrSpanList(a->elements, b->elements);
        ASSERT_TRUE(sameSpan(a->signature, b->signature));
        ASSERT_EQ(a->arity, b->arity);
        ASSERT_TRUE(sameSpan(a->definedSet, b->definedSet));
        ASSERT_EQ(a->symmetricDigitSlots[0], b->symmetricDigitSlots[0]);
        ASSERT_EQ(a->symmetricDigitSlots[1], b->symmetricDigitSlots[1]);
        ASSERT_EQ(a->caseTable, b->caseTable);
        assertSameStrSpanList(a->implications, b->implications);
        ASSERT_EQ(a->integrationImplications.size(), b->integrationImplications.size());
        for (int32_t i = 0; i < a->integrationImplications.size(); ++i) {
            ASSERT_TRUE(sameSpan(a->integrationImplications[i].compact, b->integrationImplications[i].compact));
            ASSERT_EQ(static_cast<int>(a->integrationImplications[i].kind),
                static_cast<int>(b->integrationImplications[i].kind));
            ASSERT_EQ(a->integrationImplications[i].cites, b->integrationImplications[i].cites);
        }
        ASSERT_EQ(a->contrapositives.size(), b->contrapositives.size());
        for (int32_t i = 0; i < a->contrapositives.size(); ++i) {
            assertSameStrSpanList(a->contrapositives[i].sources, b->contrapositives[i].sources);
            ASSERT_TRUE(sameSpan(a->contrapositives[i].sourceRule, b->contrapositives[i].sourceRule));
            ASSERT_TRUE(sameSpan(a->contrapositives[i].reverseRule, b->contrapositives[i].reverseRule));
        }
        ASSERT_EQ(a->contrapositionPrepared, b->contrapositionPrepared);
        ASSERT_EQ(a->contrapositionAuxiliary, b->contrapositionAuxiliary);
        ASSERT_EQ(a->conjunctionRefutations.size(), b->conjunctionRefutations.size());
        for (int32_t i = 0; i < a->conjunctionRefutations.size(); ++i) {
            ASSERT_TRUE(sameSpan(a->conjunctionRefutations[i].first, b->conjunctionRefutations[i].first));
            ASSERT_TRUE(sameSpan(a->conjunctionRefutations[i].second, b->conjunctionRefutations[i].second));
        }
        ASSERT_EQ(a->conjunctionRefutationsPrepared, b->conjunctionRefutationsPrepared);
        assertSameStrSpanList(a->supportingImplications, b->supportingImplications);
        assertSameStrSpanList(a->composedSupportingImplications, b->composedSupportingImplications);
        ASSERT_EQ(a->supportingImplicationsPrepared, b->supportingImplicationsPrepared);
        ASSERT_EQ(a->supportingImplicationAuxiliary, b->supportingImplicationAuxiliary);
        assertSameStrSpanList(a->shotBinders, b->shotBinders);
        assertSameStrSpanList(a->shotPlaceholders, b->shotPlaceholders);
        ASSERT_EQ(a->shots.size(), b->shots.size());
        for (int32_t i = 0; i < a->shots.size(); ++i) {
            ASSERT_TRUE(sameSpan(a->shots[i].universal, b->shots[i].universal));
            assertSameStrSpanList(a->shots[i].premises, b->shots[i].premises);
            ASSERT_TRUE(sameSpan(a->shots[i].head, b->shots[i].head));
            ASSERT_EQ(a->shots[i].binder, b->shots[i].binder);
        }
        ASSERT_EQ(a->shotsPrepared, b->shotsPrepared);
        assertSameIntSpanList(a->singleValuedSlots, b->singleValuedSlots);
    };
    const auto assertSameConfig = [&](const gl::StaticCoreConfig* a, const gl::StaticCoreConfig* b) {
        ASSERT_TRUE((a == nullptr) == (b == nullptr));
        if (a == nullptr) return;
        ASSERT_EQ(a->arity, b->arity);
        ASSERT_TRUE(sameSpan(a->signature, b->signature));
        ASSERT_EQ(a->definitionSets.size(), b->definitionSets.size());
        for (int32_t i = 0; i < a->definitionSets.size(); ++i) {
            ASSERT_TRUE(sameSpan(a->definitionSets[i].slotKey, b->definitionSets[i].slotKey));
            ASSERT_TRUE(sameSpan(a->definitionSets[i].pattern, b->definitionSets[i].pattern));
            ASSERT_EQ(a->definitionSets[i].mandatory, b->definitionSets[i].mandatory);
        }
        assertSameStrSpanList(a->inputArgs, b->inputArgs);
        assertSameStrSpanList(a->outputArgs, b->outputArgs);
        assertSameStrSpanList(a->uniquelyDefinableArgs, b->uniquelyDefinableArgs);
        assertSameStrSpanList(a->noInductionArgs, b->noInductionArgs);
        assertSameIntSpanList(a->inputIndices, b->inputIndices);
        assertSameIntSpanList(a->outputIndices, b->outputIndices);
        assertSameIntSpanList(a->uniquelyDefinableIndices, b->uniquelyDefinableIndices);
        assertSameIntSpanList(a->noInductionIndices, b->noInductionIndices);
        assertSameIntSpanList(a->fixedElementIndices, b->fixedElementIndices);
        ASSERT_EQ(a->symmetric, b->symmetric);
        ASSERT_EQ(a->typedThroughElements, b->typedThroughElements);
        ASSERT_EQ(a->incubatorEqualityHead, b->incubatorEqualityHead);
        ASSERT_EQ(a->incubatorBackReformulation, b->incubatorBackReformulation);
        ASSERT_EQ(a->incubatorBroadcast, b->incubatorBroadcast);
        ASSERT_EQ(a->incubatorNegatedHeadContradiction, b->incubatorNegatedHeadContradiction);
    };

    // Unchanged compileOrSymmetry leaves the image clean (0 rebuilds, 0 patches).
    const std::string nonSymOr = ea.orRuleCompiler.findOrMintOrOperator(
        { "(in2[u_1,u_2,u_3])", "(in2[u_1,u_3,u_2])" }, 3);
    reg.syncStaticImage();
    ea.orRuleCompiler.compileOrSymmetry(nonSymOr);
    reg.syncStaticImage();
    const int64_t cleanRebuilds = reg.staticImageRebuildCount();
    const int64_t cleanPatches = reg.staticImagePatchCount();
    ea.orRuleCompiler.compileOrSymmetry(nonSymOr);
    reg.syncStaticImage();
    ASSERT_EQ(reg.staticImageRebuildCount(), cleanRebuilds);
    ASSERT_EQ(reg.staticImagePatchCount(), cleanPatches);

    const int64_t rebuildBase = reg.staticImageRebuildCount();
    const int64_t patchBase = reg.staticImagePatchCount();

    // Insert 160 entities (exceeding initial 128 headroom) plus overwrites and table doubling.
    auto& comps = gl::CompiledDefinitionFixture::rawCompiledExpressions(reg);
    for (int i = 0; i < 160; ++i) {
        const std::string name = "inc_ent_" + std::to_string(i);
        comps[name] = gl::LogicalEntity("atomic", {}, "(" + name + "[u_1])", 1);
        reg.markEntityDirty(name);
    }
    reg.syncStaticImage();

    // Overwrite one entity exercising every field and toggle finite-table membership on/off/on.
    {
        gl::LogicalEntity rich("or", { "(=[u_1,u_2])", "(=[u_2,u_1])" }, "(inc_ent_0[u_1,u_2])", 2);
        rich.definedSet = "u_1";
        rich.symmetricDigitSlots = { 1, 2 };
        rich.caseTable = true;
        rich.implications = { "(imp_a[u_1,u_2])" };
        rich.integrationImplications = { { "(int_a[u_1])", gl::IntegrationRuleKind::OneLevel, -1 } };
        rich.contrapositives = { gl::ContrapositionTemplate{ { "(src_a[u_1])" }, "(sr[u_1])", "(rr[u_1])" } };
        rich.contrapositionPrepared = true;
        rich.contrapositionAuxiliary = true;
        rich.conjunctionRefutations = { { "(m_a[u_1])", "(h_a[u_1])" } };
        rich.conjunctionRefutationsPrepared = true;
        rich.supportingImplications = { "(sup_a[u_1])" };
        rich.composedSupportingImplications = { "(csup_a[u_1])" };
        rich.supportingImplicationsPrepared = true;
        rich.supportingImplicationAuxiliary = true;
        rich.shotBinders = { "b1" };
        rich.shotPlaceholders = { "p1" };
        rich.shots = { gl::DisintegrationShot{ "u_a", { "(pr_a[u_1])" }, "(hd_a[u_1])", 1 } };
        rich.shotsPrepared = true;
        rich.singleValuedSlots = { 0 };
        comps["inc_ent_0"] = rich;
        reg.markEntityDirty("inc_ent_0");
        reg.syncStaticImage();
        ASSERT_TRUE(reg.staticImage().isFiniteTable(gl::StrSpan("(inc_ent_0[a,b])")));

        comps["inc_ent_0"].category = "atomic";
        reg.markEntityDirty("inc_ent_0");
        reg.syncStaticImage();
        ASSERT_FALSE(reg.staticImage().isFiniteTable(gl::StrSpan("(inc_ent_0[a,b])")));

        comps["inc_ent_0"].category = "or";
        reg.markEntityDirty("inc_ent_0");
        reg.syncStaticImage();
        ASSERT_TRUE(reg.staticImage().isFiniteTable(gl::StrSpan("(inc_ent_0[a,b])")));
    }

    // Insert and overwrite 40 coreExpressionMap entries (exceeding initial 32 headroom).
    auto& cores = gl::CompiledDefinitionFixture::rawCoreExpressionMap(reg);
    for (int i = 0; i < 40; ++i) {
        const std::string name = "inc_cfg_" + std::to_string(i);
        ce::CoreExpressionConfig cfg;
        cfg.arity = 2;
        cfg.signature = "(" + name + "[a,b])";
        cfg.definitionSets["1"] = { "(1)", true };
        cfg.inputArgs = { "a" };
        cfg.outputArgs = { "b" };
        cfg.uniquelyDefinableArgs = { "b" };
        cfg.noInductionArgs = { "a" };
        cfg.inputIndices = { 0 };
        cfg.outputIndices = { 1 };
        cfg.uniquelyDefinableIndices = { 1 };
        cfg.noInductionIndices = { 0 };
        cfg.fixedElementIndices = { 0 };
        cfg.symmetric = (i % 2 == 0);
        cfg.typedThroughElements = (i % 3 == 0);
        cfg.incubatorEqualityHead = false;
        cfg.incubatorBackReformulation = false;
        cfg.incubatorBroadcast = false;
        cfg.incubatorNegatedHeadContradiction = true;
        cores[name] = cfg;
        reg.markCoreConfigDirty(name);
    }
    reg.syncStaticImage();
    cores["inc_cfg_0"].arity = 3;
    cores["inc_cfg_0"].signature = "(inc_cfg_0[a,b,c])";
    reg.markCoreConfigDirty("inc_cfg_0");
    reg.syncStaticImage();

    // Insert and overwrite 40 tableJoins entries (exceeding initial 32 headroom).
    auto& joins = gl::CompiledDefinitionFixture::rawTableJoins(reg);
    for (int i = 0; i < 40; ++i) {
        const std::string key = "inc_tj_" + std::to_string(i) + "|1,2";
        gl::CompiledDefinitionRegistry::TableJoinEntry entry;
        entry.compact = "(tj" + std::to_string(i) + "[tj1,tj2])";
        entry.arity = 2;
        entry.needed = { { 1, 2 } };
        joins[key] = entry;
        reg.markTableJoinDirty(key);
    }
    reg.syncStaticImage();
    joins["inc_tj_0|1,2"].arity = 3;
    joins["inc_tj_0|1,2"].needed.push_back({ 2, 3 });
    reg.markTableJoinDirty("inc_tj_0|1,2");
    reg.syncStaticImage();

    // Append 20 typedEqualityEntities entries (exceeding initial 16 headroom).
    auto& typedEq = gl::CompiledDefinitionFixture::rawTypedEqualityEntities(reg);
    for (int i = 0; i < 20; ++i) {
        gl::LogicalEntity te("and", { "(p[u_1,u_2])" }, "(=[u_1,u_2])", 2);
        typedEq.push_back({ "(inc_te_" + std::to_string(i) + ")", te });
        reg.markTypedEqDirty();
    }
    reg.syncStaticImage();

    // Append 20 singleValuedSlots entries (exceeding initial 16 headroom).
    auto& svSlots = gl::CompiledDefinitionFixture::rawSingleValuedSlots(reg);
    for (int i = 0; i < 20; ++i) {
        svSlots.push_back({ "inc_sv_" + std::to_string(i), i });
        reg.markSingleValuedSlotsDirty();
    }
    reg.syncStaticImage();

    // Mint a new OR incrementally (exercises markEntityDirty + markOrIndexDirty + markCoreConfigDirty).
    const std::string mintedOr = ea.orRuleCompiler.findOrMintOrOperator(
        { "(in2[u_1,u_2,u_3])", "(=[u_2,u_3])", "(=[u_1,u_3])" }, 3);
    reg.syncStaticImage();

    ASSERT_EQ(reg.staticImageRebuildCount(), rebuildBase);
    ASSERT_TRUE(reg.staticImagePatchCount() > patchBase);
    ASSERT_TRUE(reg.staticImage().deadBytes() > 0);

    // Compare incrementally patched snapshot field-for-field against a fresh full rebuild.
    gl::StaticDefinitionImage fresh;
    fresh.rebuild(reg);
    const gl::StaticDefinitionImage& inc = reg.staticImage();

    for (const auto& [name, entity] : reg.entries()) {
        (void)entity;
        const gl::StrSpan key(name);
        assertSameEntity(inc.compiledEntity(key), fresh.compiledEntity(key));
        ASSERT_EQ(inc.isOperator(key), fresh.isOperator(key));
        ASSERT_EQ(inc.isConfigured(key), fresh.isConfigured(key));
        const std::string app = "(" + name + "[a,b])";
        ASSERT_EQ(inc.isFiniteTable(gl::StrSpan(app)), fresh.isFiniteTable(gl::StrSpan(app)));
        ASSERT_EQ(inc.isConfiguredImplication(gl::StrSpan(app)), fresh.isConfiguredImplication(gl::StrSpan(app)));
        ASSERT_EQ(inc.isConfiguredOr(gl::StrSpan(app)), fresh.isConfiguredOr(gl::StrSpan(app)));
    }
    for (const auto& [name, cfg] : reg.configurations()) {
        (void)cfg;
        assertSameConfig(inc.coreConfig(gl::StrSpan(name)), fresh.coreConfig(gl::StrSpan(name)));
    }
    const auto* incOr = inc.compiledOr(gl::StrSpan(mintedOr));
    const auto* freshOr = fresh.compiledOr(gl::StrSpan(mintedOr));
    ASSERT_TRUE(incOr != nullptr && freshOr != nullptr);
    ASSERT_TRUE(sameSpan(incOr->name, freshOr->name));
    ASSERT_EQ(incOr->arity, freshOr->arity);
    ASSERT_EQ(incOr->leafCount, freshOr->leafCount);
    ASSERT_EQ(incOr->leafShapeSum, freshOr->leafShapeSum);
    std::vector<std::string> incShapeNames, freshShapeNames;
    inc.forEachCompiledOrWithShape(freshOr->leafCount, freshOr->leafShapeSum,
        [&](const gl::StaticCompiledOrEntry& e) { incShapeNames.push_back(e.name.toStdString()); return false; });
    fresh.forEachCompiledOrWithShape(freshOr->leafCount, freshOr->leafShapeSum,
        [&](const gl::StaticCompiledOrEntry& e) { freshShapeNames.push_back(e.name.toStdString()); return false; });
    ASSERT_TRUE(incShapeNames == freshShapeNames);

    for (int i = 0; i < 40; ++i) {
        const std::string key = "inc_tj_" + std::to_string(i) + "|1,2";
        const auto* a = inc.tableJoin(gl::StrSpan(key));
        const auto* b = fresh.tableJoin(gl::StrSpan(key));
        ASSERT_TRUE(a != nullptr && b != nullptr);
        ASSERT_TRUE(sameSpan(a->compact, b->compact));
        ASSERT_EQ(a->arity, b->arity);
        ASSERT_EQ(a->needed.size(), b->needed.size());
        for (int32_t j = 0; j < a->needed.size(); ++j) {
            ASSERT_EQ(a->needed[j].first, b->needed[j].first);
            ASSERT_EQ(a->needed[j].second, b->needed[j].second);
        }
    }
    for (int i = 0; i < 20; ++i) {
        const std::string label = "(inc_te_" + std::to_string(i) + ")";
        assertSameEntity(inc.typedEqualityEntity(gl::StrSpan(label)),
            fresh.typedEqualityEntity(gl::StrSpan(label)));
    }
    const auto incSlots = inc.singleValuedSlots();
    const auto freshSlots = fresh.singleValuedSlots();
    ASSERT_EQ(incSlots.size(), freshSlots.size());
    for (int32_t i = 0; i < incSlots.size(); ++i) {
        ASSERT_TRUE(sameSpan(incSlots[i].name, freshSlots[i].name));
        ASSERT_EQ(incSlots[i].slot, freshSlots[i].slot);
    }

    // Defined miss for keys longer than SmallSlot::keyLen (uint16_t max = 65535).
    const std::string overlong(65536, 'k');
    ASSERT_TRUE(inc.coreConfig(gl::StrSpan(overlong)) == nullptr);

    // Explicit full rebuild resets deadBytes() back to 0.
    reg.markStaticImageDirty();
    reg.syncStaticImage();
    ASSERT_EQ(reg.staticImageRebuildCount(), rebuildBase + 1);
    ASSERT_EQ(reg.staticImage().deadBytes(), int64_t(0));
}
