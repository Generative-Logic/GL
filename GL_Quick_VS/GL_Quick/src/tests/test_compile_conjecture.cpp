/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "../compiler/implication_builder.hpp"
#include "../compiler.hpp"
#include "../project_paths.hpp"
#include "../run_modes.hpp"
#include "../conjecturer.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

// StructuralCompiler::compileConjecture: a supplied conjecture compiles whole
// before the grid builder sees it — every premise and the head a simple atom.

namespace {

std::string coreName(const std::string& expression) {
    const gl::StrSpan core = gl::extractExpressionUniversalSpan(gl::StrSpan(expression));
    return std::string(core.ptr, static_cast<std::size_t>(core.len));
}

// The premises and the head of a conjecture's chain.
std::vector<std::string> chainOf(gl::tests::ProverFixture& engine, const std::string& conjecture) {
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> links;
    const std::string head = ce::disintegrateImplication(conjecture, links, engine.definitions.configurations());
    std::vector<std::string> chain;
    for (const auto& link : links) chain.push_back(std::get<0>(link));
    chain.push_back(head);
    return chain;
}

const std::string kAnchor = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])";

// The core names of an entity's elements.
std::set<std::string> elementNames(const gl::LogicalEntity& entity) {
    std::set<std::string> names;
    for (const std::string& element : entity.elements) names.insert(coreName(element));
    return names;
}

// Whether some element of the entity is a negated atom.
bool hasNegatedElement(const gl::LogicalEntity& entity) {
    for (const std::string& element : entity.elements)
        if (!element.empty() && element[0] == '!') return true;
    return false;
}

}  // namespace

// An AND head becomes one compiled and-compact over the two conjuncts; the
// premises keep their atoms, and the grid builder's registration accepts it.
TEST(compile_conjecture, and_head_compiles_to_one_and_compact) {
    gl::tests::ProverFixture engine("Peano");
    std::string conjecture = kAnchor + "(>[7,8](in2[7,8,3])(&(in[7,1])(in[8,1]))))";
    engine.structuralCompiler.compileConjecture(conjecture);
    const std::vector<std::string> chain = chainOf(engine, conjecture);
    ASSERT_EQ(chain.size(), std::size_t(3));
    ASSERT_EQ(chain[0], std::string("(AnchorPeano[1,2,3,4,5,6])"));
    ASSERT_EQ(chain[1], std::string("(in2[7,8,3])"));
    for (const std::string& element : chain) ASSERT_TRUE(ce::expressionIsSimple(element));
    const gl::LogicalEntity* entity = engine.definitions.compiledEntity(gl::StrSpan(coreName(chain[2])));
    ASSERT_TRUE(entity != nullptr);
    ASSERT_EQ(entity->category, std::string("and"));
    ASSERT_EQ(entity->elements.size(), std::size_t(2));
    // Already canonical: the grid builder registers this spelling as it is.
    ASSERT_EQ(engine.proofGridBuilder.canonicalConjecture(conjecture), conjecture);
}

// A conjunction premise and an implication premise compile to their compacts.
TEST(compile_conjecture, conjunction_and_implication_premises_compile) {
    gl::tests::ProverFixture engine("Peano");
    std::string conjunction = kAnchor + "(>[7,8](&(in[7,1])(in2[7,8,3]))(in[8,1])))";
    engine.structuralCompiler.compileConjecture(conjunction);
    std::vector<std::string> chain = chainOf(engine, conjunction);
    ASSERT_EQ(chain.size(), std::size_t(3));
    for (const std::string& element : chain) ASSERT_TRUE(ce::expressionIsSimple(element));
    ASSERT_EQ(engine.definitions.compiledEntity(gl::StrSpan(coreName(chain[1])))->category, std::string("and"));
    ASSERT_EQ(chain[2], std::string("(in[8,1])"));

    std::string implication = kAnchor + "(>[7](in[7,1])(>[](>[8](in2[7,8,3])(in[8,1]))(in[7,1]))))";
    engine.structuralCompiler.compileConjecture(implication);
    chain = chainOf(engine, implication);
    ASSERT_EQ(chain.size(), std::size_t(4));
    for (const std::string& element : chain) ASSERT_TRUE(ce::expressionIsSimple(element));
    ASSERT_EQ(engine.definitions.compiledEntity(gl::StrSpan(coreName(chain[2])))->category,
              std::string("implication"));
}

// A compact whose element is a zero-argument compact (a fully bound
// implication) stores that element with its empty argument list: the release 16
// customer rehearsal's Gauss batch stored `(implication5998])` and asserted on it
// in `prepareIntegrationCore`.
TEST(compile_conjecture, zero_argument_element_of_a_compact_keeps_its_brackets) {
    gl::tests::ProverFixture engine("Peano");
    const std::string first = engine.structuralCompiler.compileImplicationToCompact(
        kAnchor + "(>[7,8](in2[7,8,3])(in[8,1])))");
    const std::string second = engine.structuralCompiler.compileImplicationToCompact(
        kAnchor + "(>[7,8](in2[7,8,3])(in[7,1])))");
    ASSERT_EQ(first, "(" + coreName(first) + "[])");
    ASSERT_EQ(second, "(" + coreName(second) + "[])");
    const std::vector<gl::EncodedExpression> chain{
        gl::EncodedExpression(first, "main"), gl::EncodedExpression(second, "main") };
    const std::string conjunction = engine.compilationReuse.excludeRepetitions(
        chain, {}, "andOfZeroArgumentElements", "and", false, "");
    ASSERT_EQ(conjunction, std::string("(andOfZeroArgumentElements[])"));
    const gl::LogicalEntity* entity = engine.definitions.compiledEntity(gl::StrSpan("andOfZeroArgumentElements"));
    ASSERT_TRUE(entity != nullptr);
    ASSERT_EQ(entity->signature, std::string("(andOfZeroArgumentElements[])"));
    ASSERT_EQ(std::set<std::string>(entity->elements.begin(), entity->elements.end()),
              (std::set<std::string>{ first, second }));
}

// The head of a loaded theorem compiles to the compact of its proving batch: an
// AND conclusion to the and compact compileConjecture gave (reused, nothing
// minted), an uncompiled existence to an existence compact; an atom stays.
TEST(compile_conjecture, compile_theorem_head_compiles_an_and_conclusion_to_the_proving_batch_compact) {
    gl::tests::ProverFixture engine("Peano");
    std::string proved = kAnchor + "(>[7,8,9](in3[7,8,9,4])(>[10](in3[7,8,10,5])(&(in3[8,7,9,4])(in3[8,7,10,5])))))";
    engine.structuralCompiler.compileConjecture(proved);
    const std::string provedHead = chainOf(engine, proved).back();
    ASSERT_EQ(engine.definitions.compiledEntity(gl::StrSpan(coreName(provedHead)))->category, std::string("and"));
    const int nextAnd = engine.definitions.nextConjunction();
    ASSERT_EQ(engine.structuralCompiler.compileTheoremHead("(&(in3[8,7,9,4])(in3[8,7,10,5]))"), provedHead);
    ASSERT_EQ(engine.definitions.nextConjunction(), nextAnd);

    const std::string existence = engine.structuralCompiler.compileTheoremHead("!(>[9](in[9,1])!(in3[9,7,8,4]))");
    ASSERT_TRUE(ce::expressionIsSimple(existence));
    ASSERT_EQ(engine.definitions.compiledEntity(gl::StrSpan(coreName(existence)))->category, std::string("existence"));

    ASSERT_EQ(engine.structuralCompiler.compileTheoremHead("(in3[8,7,9,4])"), std::string("(in3[8,7,9,4])"));
    ASSERT_EQ(engine.structuralCompiler.compileTheoremHead(provedHead), provedHead);
}

// A theorem read from a theorem file compiles to the form its proving batch
// registered when its conclusion is an AND; the compile is idempotent, and a
// theorem whose head is an atom keeps the text precompilation gives it.
TEST(compile_conjecture, compile_loaded_theorem_gives_the_proving_batch_form) {
    gl::tests::ProverFixture engine("Peano");
    const std::string row = kAnchor + "(>[7,8,9](in3[7,8,9,4])(>[10](in3[7,8,10,5])(&(in3[8,7,9,4])(in3[8,7,10,5])))))";
    std::string proved = row;
    engine.structuralCompiler.compileConjecture(proved);
    const int nextAnd = engine.definitions.nextConjunction();
    const int nextImplication = engine.definitions.nextImplication();
    std::string loaded = row;
    engine.structuralCompiler.compileLoadedTheorem(loaded);
    ASSERT_EQ(loaded, proved);
    ASSERT_EQ(engine.definitions.nextConjunction(), nextAnd);
    ASSERT_EQ(engine.definitions.nextImplication(), nextImplication);
    std::string again = loaded;
    engine.structuralCompiler.compileLoadedTheorem(again);
    ASSERT_EQ(again, loaded);

    // Atom heads: an existence premise is precompiled, nothing is rebuilt.
    for (const std::string& atomHead : {
             kAnchor + "(>[7,8](in2[7,8,3])(in[8,1])))",
             kAnchor + "(>[7,8]!(>[9](in[9,1])!(in3[9,7,8,4]))(preorder[1,4,7,8])))" }) {
        std::string precompiled = atomHead;
        engine.structuralCompiler.precompileStructuralOperators(precompiled);
        std::string compiled = atomHead;
        engine.structuralCompiler.compileLoadedTheorem(compiled);
        ASSERT_EQ(compiled, precompiled);
    }
}

// The atomic signature of a configured predicate without arguments keeps its
// empty argument list (the twin of the element printer above).
TEST(compile_conjecture, zero_argument_atom_signature_keeps_its_brackets) {
    gl::tests::ProverFixture engine("Peano");
    ce::CoreExpressionConfig config;
    config.arity = 0;
    config.signature = "(zeroArgumentProbe[])";
    config.definition = config.signature;
    config.symmetric = false;
    config.typedThroughElements = false;
    gl::CompiledDefinitionFixture::coreExpressionMap(engine.definitions)["zeroArgumentProbe"] = config;
    ASSERT_EQ(engine.structuralCompiler.compileExpression("(zeroArgumentProbe[])"),
              std::string("(zeroArgumentProbe[])"));
    const gl::LogicalEntity* entity = engine.definitions.compiledEntity(gl::StrSpan("zeroArgumentProbe"));
    ASSERT_TRUE(entity != nullptr);
    ASSERT_EQ(entity->category, std::string("atomic"));
    ASSERT_EQ(entity->signature, std::string("(zeroArgumentProbe[])"));
}

// A negated implication that binds no variable states its premise and its
// negated conclusion. As the head, as an existence's rest, as a premise and as
// a disjunct it compiles to a conjunction entity of those two parts; a
// universal with a nested premise inside an existence's conjunction compiles.
TEST(compile_conjecture, negated_implication_without_binder_compiles_to_its_premise_and_negated_conclusion) {
    gl::tests::ProverFixture engine("Peano");
    const auto entityOf = [&](const std::string& atom) {
        const gl::LogicalEntity* entity = engine.definitions.compiledEntity(gl::StrSpan(coreName(atom)));
        ASSERT_TRUE(entity != nullptr);
        return entity;
    };

    // The head: x <= x and not x != x, that is x <= x and x = x.
    std::string head = kAnchor + "(>[7](in[7,1])!(>[](preorder[1,4,7,7])!(=[7,7]))))";
    engine.structuralCompiler.compileConjecture(head);
    std::vector<std::string> chain = chainOf(engine, head);
    ASSERT_EQ(chain.size(), std::size_t(3));
    for (const std::string& element : chain) ASSERT_TRUE(ce::expressionIsSimple(element));
    const gl::LogicalEntity* conjunction = entityOf(chain[2]);
    ASSERT_EQ(conjunction->category, std::string("and"));
    ASSERT_TRUE(elementNames(*conjunction) == std::set<std::string>({"preorder", "="}));
    ASSERT_TRUE(!hasNegatedElement(*conjunction));

    // The rest of an existence: some y with y <= x and y = x.
    std::string rest = kAnchor + "(>[7](in[7,1])!(>[8](in[8,1])(>[](preorder[1,4,8,7])!(=[8,7])))))";
    engine.structuralCompiler.compileConjecture(rest);
    chain = chainOf(engine, rest);
    ASSERT_EQ(chain.size(), std::size_t(3));
    for (const std::string& element : chain) ASSERT_TRUE(ce::expressionIsSimple(element));
    const gl::LogicalEntity* existence = entityOf(chain[2]);
    ASSERT_EQ(existence->category, std::string("existence"));
    bool restIsConjunction = false;
    for (const std::string& element : existence->elements) {
        const gl::LogicalEntity* part = engine.definitions.compiledEntity(gl::StrSpan(coreName(element)));
        if (part != nullptr && part->category == "and") {
            restIsConjunction = true;
            ASSERT_TRUE(elementNames(*part) == std::set<std::string>({"preorder", "="}));
            ASSERT_TRUE(!hasNegatedElement(*part));
        }
    }
    ASSERT_TRUE(restIsConjunction);

    // A premise: x <= 0 and x = 0 give x = 0.
    std::string premise = kAnchor + "(>[7](in[7,1])(>[]!(>[](preorder[1,4,7,2])!(=[7,2]))(=[7,2]))))";
    engine.structuralCompiler.compileConjecture(premise);
    chain = chainOf(engine, premise);
    ASSERT_EQ(chain.size(), std::size_t(4));
    for (const std::string& element : chain) ASSERT_TRUE(ce::expressionIsSimple(element));
    ASSERT_EQ(entityOf(chain[2])->category, std::string("and"));
    ASSERT_EQ(chain[3], std::string("(=[7,2])"));

    // A disjunct: not (1 <= x implies x = 1), or x = 0.
    std::string disjunct = kAnchor + "(>[7](in[7,1])!(&(>[](preorder[1,4,6,7])(=[7,6]))!(=[7,2]))))";
    engine.structuralCompiler.compileConjecture(disjunct);
    chain = chainOf(engine, disjunct);
    ASSERT_EQ(chain.size(), std::size_t(3));
    for (const std::string& element : chain) ASSERT_TRUE(ce::expressionIsSimple(element));
    const gl::LogicalEntity* disjunction = entityOf(chain[2]);
    ASSERT_EQ(disjunction->category, std::string("or"));
    bool disjunctIsConjunction = false;
    for (const std::string& element : disjunction->elements) {
        const gl::LogicalEntity* part = engine.definitions.compiledEntity(gl::StrSpan(coreName(element)));
        if (part != nullptr && part->category == "and") {
            disjunctIsConjunction = true;
            ASSERT_TRUE(elementNames(*part) == std::set<std::string>({"preorder", "="}));
            ASSERT_TRUE(hasNegatedElement(*part));
        }
    }
    ASSERT_TRUE(disjunctIsConjunction);

    // A universal with a nested premise inside an existence's conjunction.
    std::string nested = kAnchor + "(>[7](in[7,1])!(>[8](in[8,1])!(&(preorder[1,4,6,8])"
                                   "(>[9](in[9,1])(>[](preorder[1,4,6,9])(preorder[1,4,8,9])))))))";
    engine.structuralCompiler.compileConjecture(nested);
    for (const std::string& element : chainOf(engine, nested)) ASSERT_TRUE(ce::expressionIsSimple(element));
}

// The supplied-conjecture check compiles each conjecture as the batch does and
// names each one once it has compiled.
TEST(compile_conjecture, check_supplied_conjectures_names_each_compiled_conjecture) {
    gl::tests::ProverFixture engine("Peano");
    std::ostringstream out;
    engine.checkSuppliedConjectures({kAnchor + "(>[7](in[7,1])!(>[](preorder[1,4,7,7])!(=[7,7]))))",
                                     kAnchor + "(>[7,8](in2[7,8,3])(&(in[7,1])(in[8,1]))))"}, out);
    ASSERT_EQ(out.str(), std::string("[check-conjectures] compiled 1\n[check-conjectures] compiled 2\n"));
}

// The --check-conjectures entry point reads a rows file, builds the batch's
// prover and reports it ready, then names each compiled conjecture.
TEST(compile_conjecture, check_conjectures_run_reads_a_rows_file) {
    const std::filesystem::path rows = std::filesystem::temp_directory_path() / "gl_check_conjectures_rows.txt";
    {
        std::ofstream file(rows, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(file.is_open());
        const std::string text = kAnchor + "(>[7](in[7,1])(>[]!(>[](preorder[1,4,7,2])!(=[7,2]))(=[7,2]))))\r\n\r\n"
                                 + kAnchor + "(>[7](in[7,1])!(>[](preorder[1,4,7,7])!(=[7,7]))))\n";
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
    }
    std::ostringstream out;
    run_modes::checkConjecturesRun("Peano", rows.string(), out);
    std::filesystem::remove(rows);
    ASSERT_EQ(out.str(), std::string("[check-conjectures] ready\n[check-conjectures] compiled 1\n"
                                     "[check-conjectures] compiled 2\n"));
}

// The definition half of the check runs the reduced-or closure a batch runs
// before its first burst: a three-leaf or of the registry gets its subset
// exclusions there, and a second run adds nothing.
TEST(compile_conjecture, check_definition_compile_closes_the_registry_ors) {
    gl::tests::ProverFixture engine("Peano");
    const std::vector<std::string> leaves{"(in2[u_1,u_2,u_3])", "(=[u_1,u_2])", "(in2[u_2,u_1,u_3])"};
    const std::string name = engine.orRuleCompiler.findOrMintOrOperator(leaves, 3);
    auto& registry = gl::CompiledDefinitionFixture::compiledExpressions(engine.definitions);
    const auto expected = static_cast<std::size_t>(gl::OrRuleCompiler::expectedOrImplicationCount(3));
    ASSERT_TRUE(registry.at(name).implications.size() < expected);
    engine.checkDefinitionCompile();
    ASSERT_EQ(registry.at(name).implications.size(), expected);
    const std::size_t closed = registry.size();
    engine.checkDefinitionCompile();
    ASSERT_EQ(registry.size(), closed);
    std::ostringstream out;
    engine.checkSuppliedConjectures({kAnchor + "(>[7](in[7,1])!(>[](preorder[1,4,7,7])!(=[7,7]))))"}, out);
    ASSERT_EQ(out.str(), std::string("[check-conjectures] compiled 1\n"));
}

// OR heads and existence premises compile exactly as precompileStructuralOperators
// compiles them; a chain of atoms keeps its text.
TEST(compile_conjecture, or_and_existence_forms_and_atom_chains_keep_their_compilation) {
    gl::tests::ProverFixture engine("Peano");
    const std::vector<std::string> sources = {
        kAnchor + "(>[7](in[7,1])!(&!(=[7,2])!(>[8](in[8,1])!(in2[8,7,3])))))",
        kAnchor + "(>[7](in[7,1])(>[]!(>[8](in[8,1])!(in2[8,7,3]))!(=[7,2]))))",
        kAnchor + "(>[7](in[7,1])!(>[8](in[8,1])!(in2[7,8,3]))))"};
    for (const std::string& source : sources) {
        std::string precompiled = source;
        engine.structuralCompiler.precompileStructuralOperators(precompiled);
        std::string compiled = source;
        engine.structuralCompiler.compileConjecture(compiled);
        ASSERT_EQ(compiled, precompiled);
        for (const std::string& element : chainOf(engine, compiled)) ASSERT_TRUE(ce::expressionIsSimple(element));
    }
    const std::string cancellation = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[9,10](in2[9,10,3])"
                                     "(>[11](in3[11,8,10,4])(in3[11,7,9,4])))))";
    std::string atoms = cancellation;
    engine.structuralCompiler.compileConjecture(atoms);
    ASSERT_EQ(atoms, cancellation);
}

// A batch's earlier theorems: the files' rows joined, trimmed, without
// comments and blank lines, sorted and unique; a missing file has no rows.
TEST(compile_conjecture, load_theorem_rows_joins_sorts_and_dedups_the_files) {
    const auto directory = std::filesystem::path(".debug") / "load_theorem_rows";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    {
        std::ofstream first(directory / "theorems.txt", std::ios::binary);
        ASSERT_TRUE(first.is_open());
        first << "(b)\n  (a)  \n# a comment\n\n(a)\n";
        std::ofstream second(directory / "background.txt", std::ios::binary);
        ASSERT_TRUE(second.is_open());
        second << "(c)\n(a)\n";
    }
    const gl::CompilationReplacements none;
    const std::vector<std::string> rows = run_modes::loadTheoremRows(
        { directory / "theorems.txt", directory / "background.txt", directory / "missing.txt" }, none);
    ASSERT_TRUE((rows == std::vector<std::string>{ "(a)", "(b)", "(c)" }));
    ASSERT_TRUE(run_modes::loadTheoremRows({ directory / "missing.txt" }, none).empty());
    std::filesystem::remove_all(directory);
}

// The equivalence round's theorems file: every published row except the
// proved-not-broadcast tier, sorted and unique, one per line (read in text
// mode: the pipeline's lists are text files, with CRLF line ends on Windows).
TEST(compile_conjecture, write_round_theorems_lists_first_class_rows_once) {
    const auto directory = gl::projectRoot() / ".debug/write_round_theorems";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const std::vector<std::tuple<std::string, std::string, std::string, std::string>> published = {
        { "(b)", "single chapter proof", "", "" },
        { "(a)", "proved not broadcast", "", "" },
        { "(b)", "or theorem", "", "" },
        { "(c)", "induction", "", "" } };
    run_modes::writeRoundTheorems(published, directory / "round.txt");
    std::ifstream file(directory / "round.txt");
    ASSERT_TRUE(file.is_open());
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    ASSERT_EQ(text, std::string("(b)\n(c)\n"));
    file.close();
    std::filesystem::remove_all(directory);
}

// A round theorems file that cannot be opened asserts; `tests/test_equivalence_round.py`
// runs this test alone with GL_TEST_ROUND_THEOREMS set. Without it the test does nothing.
TEST(compile_conjecture, write_round_theorems_assertion_probe) {
    if (gl::tests::testEnvironment("GL_TEST_ROUND_THEOREMS").value_or("") != "unwritable") return;
    run_modes::writeRoundTheorems({{"(a)", "induction", "", ""}},
                                  gl::projectRoot() / ".debug" / "write_round_theorems_no_such_folder" / "round.txt");
    ASSERT_TRUE(false);
}

namespace {
// The FTA rows of the bridge tests: a + b = c over the FTA anchor.
const std::string kBridgeAnchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
// a + b = c, a < b ⇒ 1 ≤ c
const std::string kBridgeKept =
    kBridgeAnchor + "(>[9,10,11](in3[9,10,11,4])(>[](strictOrder[1,4,9,10])(preorder[1,4,6,11]))))";
// a + b = c, b ≰ a ⇒ 1 ≤ c: the kept row's twin once b ≰ a and a < b are one class.
const std::string kBridgeTwin =
    kBridgeAnchor + "(>[9,10,11](in3[9,10,11,4])(>[]!(preorder[1,4,10,9])(preorder[1,4,6,11]))))";
// a + b = c, c ≰ b ⇒ b < c: states the class's lemma.
const std::string kBridgeLemmaRow =
    kBridgeAnchor + "(>[9,10,11](in3[9,10,11,4])(>[]!(preorder[1,4,11,10])(strictOrder[1,4,10,11]))))";
// The class x0 < x1 ~ ¬(x1 ≤ x0) and its two lemmas.
const std::string kBridgeForward = kBridgeAnchor + "(>[9,10](strictOrder[1,4,9,10])!(preorder[1,4,10,9])))";
const std::string kBridgeBackward =
    kBridgeAnchor + "(>[9](in[9,1])(>[10](in[10,1])(>[]!(preorder[1,4,9,10])(strictOrder[1,4,10,9])))))";

conj::EquivalenceMember bridgeClass() {
    conj::EquivalenceMember member;
    member.classIndex = 0;
    member.representative = "(strictOrder[1,4,x0,x1])";
    member.member = "!(preorder[1,4,x0,x1])";
    member.correspondence = {1, 0};
    member.forward = kBridgeForward;
    member.backward = kBridgeBackward;
    return member;
}

void writeRows(const std::filesystem::path& file, const std::string& text) {
    std::ofstream out(file, std::ios::binary);
    ASSERT_TRUE(out.is_open());
    out << text;
}
} // namespace

// The bridges the merge left: the rows of equivalence_bridges.txt, read like
// the batch's other rows (sorted, unique, blank lines dropped); an empty file
// gives none.
TEST(compile_conjecture, load_equivalence_bridges_reads_the_merge_file) {
    const auto directory = gl::projectRoot() / ".debug/load_equivalence_bridges";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const gl::CompilationReplacements none;
    writeRows(directory / conj::kEquivalenceBridgesFile, "(b)\n(a)\n\n(b)\n");
    ASSERT_TRUE((run_modes::loadEquivalenceBridges(directory / conj::kEquivalenceBridgesFile, none)
        == std::vector<std::string>{ "(a)", "(b)" }));
    writeRows(directory / conj::kEquivalenceAddedBridgesFile, "");
    ASSERT_TRUE(run_modes::loadEquivalenceBridges(directory / conj::kEquivalenceAddedBridgesFile, none).empty());
    std::filesystem::remove_all(directory);
}

// The equivalence merge reads the round's candidates and theorems once: the
// round proved the class's forward lemma only, so the class is no rule and
// nothing merges until the session proves the backward lemma (the bridge,
// here in its contrapositive spelling as well); then the rule check names the
// class and the twin of the kept row and the row stating the lemma retire
// (D-770).
TEST(compile_conjecture, equivalence_merge_steps_read_the_round_files) {
    const auto directory = gl::projectRoot() / ".debug/equivalence_merge_step";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    conj::writeEquivalenceCandidatesFile(directory / conj::kEquivalenceCandidatesFile, { bridgeClass() }, {});
    writeRows(directory / conj::kEquivalenceRoundTheoremsFile, kBridgeForward + "\n");
    const auto [rules, step] = run_modes::equivalenceMergeSteps("FTA", directory);
    ASSERT_TRUE(rules({}).empty());
    ASSERT_TRUE(rules({ kBridgeKept }).empty());
    ASSERT_TRUE((rules({ kBridgeBackward }) == std::vector<std::size_t>{ 0 }));
    // The contrapositive spelling of the bridge proves it as well.
    const std::string contrapositive = kBridgeAnchor
        + "(>[9](in[9,1])(>[10](in[10,1])(>[]!(strictOrder[1,4,10,9])(preorder[1,4,9,10])))))";
    ASSERT_TRUE((rules({ contrapositive }) == std::vector<std::size_t>{ 0 }));
    const std::vector<std::string> open = { kBridgeTwin, kBridgeKept, kBridgeLemmaRow };
    ASSERT_TRUE(step(open, {}).empty());
    const std::vector<std::tuple<std::string, std::string, std::string>> drops = step(open, { kBridgeBackward });
    ASSERT_EQ(drops.size(), static_cast<std::size_t>(2));
    ASSERT_TRUE((drops[0] == std::make_tuple(kBridgeTwin, std::string("twin"), kBridgeKept)));
    ASSERT_TRUE((drops[1] == std::make_tuple(kBridgeLemmaRow, std::string("lemma"),
        std::string("(strictOrder[1,4,x0,x1])|!(preorder[1,4,x0,x1])"))));
    std::filesystem::remove_all(directory);
}

// The bridge setup's files must exist; `tests/test_equivalence_round.py` runs
// this test alone with GL_TEST_BRIDGE_FILES set to each mode. Without it the
// test does nothing.
TEST(compile_conjecture, bridge_files_assertion_probe) {
    const std::string mode = gl::tests::testEnvironment("GL_TEST_BRIDGE_FILES").value_or("");
    if (mode.empty()) return;
    const auto missing = gl::projectRoot() / ".debug" / "bridge_files_no_such_folder";
    if (mode == "no_bridges")
        (void)run_modes::loadEquivalenceBridges(missing / conj::kEquivalenceBridgesFile,
            gl::CompilationReplacements());
    else if (mode == "no_round_files")
        (void)run_modes::equivalenceMergeSteps("FTA", missing);
    ASSERT_TRUE(false);
}

// A batch's supplied conjectures: the rows of the file its config names, by a
// path relative to the project root (the form configs use) or an absolute
// one, compiled names rewritten, sorted and unique; a config that names none
// has none.
TEST(compile_conjecture, load_supplied_conjectures_reads_the_configured_file) {
    const std::string relative = ".debug/load_supplied_conjectures";
    const auto directory = gl::projectRoot() / relative;
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    {
        std::ofstream file(directory / "ConjecturesTest.txt", std::ios::binary);
        ASSERT_TRUE(file.is_open());
        file << "(b)\n(a)\n\n  (b)\n!(existence16[1,6,2,4])\n";
    }
    const gl::CompilationReplacements none;
    const std::vector<std::string> rows =
        run_modes::loadSuppliedConjectures(relative + "/ConjecturesTest.txt", none);
    ASSERT_TRUE((rows == std::vector<std::string>{ "!(existence16[1,6,2,4])", "(a)", "(b)" }));
    ASSERT_TRUE(run_modes::loadSuppliedConjectures((directory / "ConjecturesTest.txt").string(), none) == rows);
    // A retired compiled name is rewritten as in the batch's conjectures.
    const gl::CompilationReplacements replacements{ { "existence16", { "preorder", { 1, 4, 2, 3 } } } };
    ASSERT_TRUE((run_modes::loadSuppliedConjectures(relative + "/ConjecturesTest.txt", replacements)
        == std::vector<std::string>{ "!(preorder[1,4,6,2])", "(a)", "(b)" }));
    ASSERT_TRUE(run_modes::loadSuppliedConjectures("", none).empty());
    // Negative coverage, run by hand: a named file that does not exist
    // asserts.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_SUPPLIED_CONJECTURES");
    if (invalid && *invalid == "missing")
        (void)run_modes::loadSuppliedConjectures((directory / "missing.txt").string(), none);
    std::filesystem::remove_all(directory);
}

TEST(compile_conjecture, supporting_families_dirty_flag_rebuilds_on_mint_and_fixture_mutation) {
    gl::tests::ProverFixture engine("Peano");
    engine.structuralCompiler.compileSupportingFamilies();
    std::string loaded = kAnchor + "(>[7](in[7,1])(in[7,1])))";
    engine.structuralCompiler.compileLoadedTheorem(loaded);
    ASSERT_EQ(loaded, kAnchor + "(>[7](in[7,1])(in[7,1])))");

    // Mutating through CompiledDefinitionFixture marks supporting families dirty again.
    gl::CompiledDefinitionFixture::compiledExpressions(engine.definitions)["exSynthDirty"] = gl::LogicalEntity(
        "existence",
        { "(in2[u_1,w1,u_2])", "(in2[w1,u_4,u_3])" },
        "(exSynthDirty[u_1,u_2,u_3,u_4])", 4);
    engine.structuralCompiler.compileSupportingFamilies();
    const auto* ent = engine.definitions.compiledEntity(gl::StrSpan("exSynthDirty", 12));
    ASSERT_TRUE(ent != nullptr && ent->shotsPrepared);
}

TEST(compile_conjecture, parser_and_strip_u_fastpaths_match_compound_cases) {
    // Expressions without "(&" or whitespace bypass smoothenExpr/groomExpr AST rebuilds identically.
    const std::string imp = "(>[1,2](in[1,2])!(>[3](in[3,1])(in[3,2])))";
    ASSERT_EQ(gl::ExpressionParser::smoothenExpr(imp), imp);
    ASSERT_TRUE((gl::ExpressionParser::groomExpr(imp) == std::vector<std::string>{ imp }));

    // Compound "(&" premise and "(&" conclusion still flatten/split properly.
    const std::string conjPrem = "(>[1,2](&(a[1])(b[2]))(c[1,2]))";
    ASSERT_EQ(gl::ExpressionParser::smoothenExpr(conjPrem), std::string("(>[1,2](a[1])(>[](b[2])(c[1,2])))"));
    const std::string conjHead = "(>[1](a[1])(&(b[1])(c[1])))";
    ASSERT_TRUE((gl::ExpressionParser::groomExpr(conjHead)
        == std::vector<std::string>{ "(>[1](a[1])(b[1]))", "(>[1](a[1])(c[1]))" }));

    // stripUPrefixAST preserves strings without "u_" and strips "u_" when present.
    ASSERT_EQ(gl::DefinitionExpansion::stripUPrefixAST(imp), imp);
    ASSERT_EQ(gl::DefinitionExpansion::stripUPrefixAST("(>[1](in[1,u_2])(in[1,u_3]))"),
              std::string("(>[1](in[1,2])(in[1,3]))"));
}

TEST(compile_conjecture, broadcast_theorems_skip_installed_spellings_matches_store_and_mail) {
    const std::string thm = kAnchor + "(>[7](in[7,1])(in[7,1])))";
    gl::tests::ProverFixture collectOn("Peano");
    std::string c1 = thm;
    collectOn.structuralCompiler.compileLoadedTheorem(c1);
    const auto spellings = collectOn.blockMailProcessor.broadcastTheorems(
        { c1 }, "broadcast", collectOn.body, nullptr, true);
    ASSERT_EQ(spellings.size(), static_cast<std::size_t>(1));

    gl::tests::ProverFixture collectOff("Peano");
    std::string c2 = thm;
    collectOff.structuralCompiler.compileLoadedTheorem(c2);
    const auto emptySpellings = collectOff.blockMailProcessor.broadcastTheorems(
        { c2 }, "broadcast", collectOff.body, nullptr, false);
    ASSERT_TRUE(emptySpellings.empty());

    const std::string compact = collectOff.structuralCompiler.compileImplicationToCompact(c2);
    ASSERT_TRUE(collectOn.theoremStore.holds(collectOn.body, gl::StrSpan(compact)));
    ASSERT_TRUE(collectOff.theoremStore.holds(collectOff.body, gl::StrSpan(compact)));
}

TEST(compile_conjecture, try_lookup_repetition_is_read_only_on_hits_and_misses) {
    gl::tests::ProverFixture engine("FTA");
    const std::vector<gl::EncodedExpression> tail = {
        gl::EncodedExpression("(in[comp_0,1])", "main"),
        gl::EncodedExpression("(remainder[1,4,5,9,10,comp_0])", "main")
    };
    auto markFree = [](std::vector<gl::EncodedExpression> chain, const std::vector<std::string>& freeVars) {
        for (gl::EncodedExpression& ee : chain) {
            for (const std::string& fv : freeVars) {
                for (std::vector<std::string>& desc : ee.arguments) {
                    if (desc[1] == fv) desc[0] = "True";
                }
            }
        }
        return chain;
    };
    const auto markedTail = markFree(tail, { "1", "4", "5", "9", "10" });

    std::string emptyOut = "untouched";
    ASSERT_FALSE(engine.compilationReuse.tryLookupRepetition({}, {}, "existence", emptyOut));
    ASSERT_EQ(emptyOut, std::string("untouched"));

    std::string missOut = "untouched";
    ASSERT_FALSE(engine.compilationReuse.tryLookupRepetition(markedTail, {}, "existence", missOut));
    ASSERT_EQ(missOut, std::string("untouched"));

    // Compile the existence operator once, then verify read-only lookup hits even with permuted vars.
    const std::string compiled =
        engine.structuralCompiler.compileExpression("!(>[11](in[11,1])!(remainder[1,4,5,9,10,11]))");
    const std::size_t entriesAfterCompile = engine.compilationReuse.entries().size();
    const std::size_t exprsAfterCompile = engine.definitions.entries().size();

    std::string hitOut;
    ASSERT_TRUE(engine.compilationReuse.tryLookupRepetition(markedTail, {}, "existence", hitOut));
    ASSERT_EQ(hitOut, compiled);

    // Permuted variable names still hit with instantiated args.
    const std::vector<gl::EncodedExpression> permuted = markFree({
        gl::EncodedExpression("(remainder[1,4,5,21,22,w])", "main"),
        gl::EncodedExpression("(in[w,1])", "main")
    }, { "1", "4", "5", "21", "22" });
    std::string permutedOut;
    ASSERT_TRUE(engine.compilationReuse.tryLookupRepetition(permuted, {}, "existence", permutedOut));
    const std::string core = coreName(compiled);
    ASSERT_EQ(permutedOut, "(" + core + "[1,4,5,21,22])");
    ASSERT_EQ(engine.compilationReuse.entries().size(), entriesAfterCompile);
    ASSERT_EQ(engine.definitions.entries().size(), exprsAfterCompile);
}

TEST(compile_conjecture, try_resolve_existence_head_for_ce_preserves_registry_and_handles_all_cases) {
    gl::tests::ProverFixture engine("FTA");
    const std::string row3Raw =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](preorder[1,4,6,10])"
        "!(>[11](in[11,1])!(remainder[1,4,5,9,10,11])))))";

    // Before compiling remainder existence, lookup misses cleanly without mutating state.
    const std::size_t entriesBefore = engine.compilationReuse.entries().size();
    const std::size_t exprsBefore = engine.definitions.entries().size();
    const int varBefore = engine.definitions.nextVariable();
    const int exBefore = engine.definitions.nextExistence();
    ASSERT_EQ(engine.structuralCompiler.tryResolveExistenceHeadForCe(row3Raw), row3Raw);
    ASSERT_EQ(engine.compilationReuse.entries().size(), entriesBefore);
    ASSERT_EQ(engine.definitions.entries().size(), exprsBefore);
    ASSERT_EQ(engine.definitions.nextVariable(), varBefore);
    ASSERT_EQ(engine.definitions.nextExistence(), exBefore);

    // Compile the remainder existence head into the registry.
    const std::string compiledHead =
        engine.structuralCompiler.compileExpression("!(>[11](in[11,1])!(remainder[1,4,5,9,10,11]))");
    const std::string core = coreName(compiledHead);
    const std::size_t entriesAfter = engine.compilationReuse.entries().size();
    const std::size_t exprsAfter = engine.definitions.entries().size();
    const int varAfter = engine.definitions.nextVariable();
    const int exAfter = engine.definitions.nextExistence();

    // Hit: resolves head to `(existence<N>[1,4,5,9,10])` without mutating any counter/registry.
    const std::string expectedResolved =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](preorder[1,4,6,10])("
        + core + "[1,4,5,9,10]))))";
    ASSERT_EQ(engine.structuralCompiler.tryResolveExistenceHeadForCe(row3Raw), expectedResolved);

    // Unregistered existence head, non-existence head, 0-binder, and compound body return raw text.
    const std::string unregEx =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])"
        "!(>[11](in[11,1])!(in3[9,11,9,4]))))";
    const std::string plainAtom =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(=[9,9])))";
    const std::string zeroBinder =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])!(>[](in[9,1])!(in[9,1]))))";
    const std::string compoundInner =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])"
        "!(>[11](&(in[11,1])(in[9,1]))!(remainder[1,4,5,9,9,11]))))";
    ASSERT_EQ(engine.structuralCompiler.tryResolveExistenceHeadForCe(unregEx), unregEx);
    ASSERT_EQ(engine.structuralCompiler.tryResolveExistenceHeadForCe(plainAtom), plainAtom);
    ASSERT_EQ(engine.structuralCompiler.tryResolveExistenceHeadForCe(zeroBinder), zeroBinder);
    ASSERT_EQ(engine.structuralCompiler.tryResolveExistenceHeadForCe(compoundInner), compoundInner);

    ASSERT_EQ(engine.compilationReuse.entries().size(), entriesAfter);
    ASSERT_EQ(engine.definitions.entries().size(), exprsAfter);
    ASSERT_EQ(engine.definitions.nextVariable(), varAfter);
    ASSERT_EQ(engine.definitions.nextExistence(), exAfter);
}
