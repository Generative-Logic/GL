/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for `gl::OrTheoremBuilder::constructOrTheoremsFromPairs` —
///        single-direction OR licensing, mirror-pair dedup, and the
///        pruned-source skip.

#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "theorem_publisher_fixture.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"

#include "../prover.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

// A single proved straightened form licenses its OR: the companion is
// never proved, yet the OR is constructed, registered with method
// "or theorem", and only the proved parent is consumed.
TEST(or_theorem_construction, single_direction_constructs_or) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string totality =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    const std::string companion = ea.orTheoremBuilder.headSwitchOne(totality);
    ASSERT_TRUE(!companion.empty());

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(totality, "single chapter proof", "-1", "-1"));
    ea.orPairsFromHeadSwitch.push_back({totality, companion});

    std::set<std::string> consumed;
    const std::vector<std::string> ors = ea.orTheoremBuilder.constructOrTheoremsFromPairs(consumed);

    ASSERT_EQ(static_cast<int>(ors.size()), 1);
    ASSERT_TRUE(ors[0].find("(or") != std::string::npos);
    ASSERT_EQ(static_cast<int>(consumed.size()), 1);
    ASSERT_TRUE(consumed.count(totality) == 1);
    // Registered in both registries with the "or theorem" method and the
    // pair as parents.
    const auto& last = ea.globalTheoremList.back();
    ASSERT_TRUE(std::get<0>(last) == ors[0]);
    ASSERT_TRUE(std::get<1>(last) == std::string("or theorem"));
    ASSERT_TRUE(std::get<2>(last) == totality);
    ASSERT_TRUE(std::get<3>(last) == companion);
    ASSERT_EQ(static_cast<int>(ea.fullTheoremList.size()), 1);
    ASSERT_TRUE(std::get<0>(ea.fullTheoremList[0]) == ors[0]);
}

// Mirror pairs (x, y) and (y, x) describe the same disjunction: exactly
// one OR is constructed, and both proved parents are consumed.
TEST(or_theorem_construction, mirror_pair_dedup_and_both_consumed) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string parent =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7](in[7,1])(>[]!(=[7,2])(existence3[1,7,3]))))";
    const std::string mirror = ea.orTheoremBuilder.headSwitchOne(parent);
    ASSERT_TRUE(!mirror.empty());

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(parent, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(mirror, "single chapter proof", "-1", "-1"));
    ea.orPairsFromHeadSwitch.push_back({parent, mirror});
    ea.orPairsFromHeadSwitch.push_back({mirror, parent});

    std::set<std::string> consumed;
    const std::vector<std::string> ors = ea.orTheoremBuilder.constructOrTheoremsFromPairs(consumed);

    ASSERT_EQ(static_cast<int>(ors.size()), 1);
    ASSERT_EQ(static_cast<int>(consumed.size()), 2);
    ASSERT_TRUE(consumed.count(parent) == 1);
    ASSERT_TRUE(consumed.count(mirror) == 1);
}

// A hypothesis chain with TWO binder-free negated premises folds them BOTH
// into the OR head — three disjuncts in chain order (folded premises
// un-negated, head last), no negated premise surviving as a hypothesis,
// and a De Morgan base form of two-child conjunctions nested to the left.
// The two-branch fold left the second negated premise behind as a
// hypothesis (the trichotomy regression). The base form reloads onto the
// same or entity, as a later batch does after loading the registry.
TEST(or_theorem_construction, chain_of_negated_premises_folds_all_branches) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string trichotomy =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(>[]!(=[9,10])(preorder[1,4,10,9]))))))";
    const std::string companion = ea.orTheoremBuilder.headSwitchOne(trichotomy);
    ASSERT_TRUE(!companion.empty());

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(trichotomy, "single chapter proof", "-1", "-1"));
    ea.orPairsFromHeadSwitch.push_back({trichotomy, companion});

    std::set<std::string> consumed;
    const std::vector<std::string> ors = ea.orTheoremBuilder.constructOrTheoremsFromPairs(consumed);
    ASSERT_EQ(static_cast<int>(ors.size()), 1);

    // The registered or-entity carries all three disjuncts in chain order,
    // u_-canonical, TRUE polarity.
    std::string orName;
    for (const auto& [name, le] : ea.definitions.entries()) {
        if (le.category == "or" && le.elements.size() == 3) {
            ASSERT_TRUE(le.elements[0] == "(preorder[u_1,u_2,u_3,u_4])");
            ASSERT_TRUE(le.elements[1] == "(=[u_3,u_4])");
            ASSERT_TRUE(le.elements[2] == "(preorder[u_1,u_2,u_4,u_3])");
            orName = name;
        }
    }
    ASSERT_TRUE(!orName.empty());

    // The reassembled theorem keeps only the non-negated premises — both
    // negated premises folded into the head.
    const std::string expected =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])(" + orName + "[1,4,9,10]))))";
    ASSERT_TRUE(ors[0] == expected);

    // Base-form export expands the head to two-child conjunctions nested
    // to the left.
    const std::string base = ea.definitionExpansion.expandToBaseForm(ors[0]);
    ASSERT_TRUE(base.find(
        "!(&(&!(preorder[1,4,9,10])!(=[9,10]))!(preorder[1,4,10,9]))")
        != std::string::npos);

    // Reload: register the or's reuse identity the way loading a GL binary
    // registers a generated entry (the canonical key of its elements), then
    // compile the base form. The three disjuncts are collected and the
    // registered entity is reused.
    ea.compilationReuse.registerStoredCompilation(orName, false);
    std::string reloaded = base;
    ea.structuralCompiler.precompileStructuralOperators(reloaded);
    ASSERT_TRUE(reloaded == expected);
}

// A conjunction has two children, so an or of three disjuncts nests. The
// left nesting compiles to ONE three-element or (the conjuncts are collected
// flat, in leaf order); once that or is registered the way a later batch's
// GL-binary load registers it (the canonical key of its elements), the right
// nesting compiles to the same or — its collected element list is the same.
TEST(or_theorem_construction, both_nestings_compile_to_one_three_element_or) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string> elements = {
        "(preorder[u_1,u_2,u_3,u_4])", "(=[u_3,u_4])", "(preorder[u_1,u_2,u_4,u_3])"};
    const std::string left = ea.structuralCompiler.compileExpression(
        "!(&(&!(preorder[1,4,9,10])!(=[9,10]))!(preorder[1,4,10,9]))");
    const std::string name = left.substr(1, left.find('[') - 1);
    ASSERT_TRUE(left == "(" + name + "[1,4,9,10])");
    const auto& entity = ea.definitions.entries().at(name);
    ASSERT_TRUE(entity.category == "or");
    ASSERT_TRUE(entity.elements == elements);

    ea.compilationReuse.registerStoredCompilation(name, false);
    const std::string right = ea.structuralCompiler.compileExpression(
        "!(&!(preorder[1,4,9,10])(&!(=[9,10])!(preorder[1,4,10,9])))");
    ASSERT_TRUE(right == left);
}

namespace {

// The base atoms of a compiled instance: an instance of an and-category
// entity is replaced by its elements (the entity's u_ tokens mapped to the
// instance's arguments), recursively; any other instance, a negated one
// included, is one atom.
std::vector<std::string> conjunctionAtoms(gl::tests::ProverFixture& ea, const std::string& instance) {
    if (instance.front() == '!') return {instance};
    const auto& entries = ea.definitions.entries();
    const auto found = entries.find(instance.substr(1, instance.find('[') - 1));
    if (found == entries.end() || found->second.category != "and") return {instance};
    const std::vector<std::string> formal = ce::getArgs(found->second.signature);
    const std::vector<std::string> actual = ce::getArgs(instance);
    std::map<std::string, std::string> substitution;
    for (std::size_t i = 0; i < formal.size(); ++i) substitution[formal[i]] = actual[i];
    std::vector<std::string> atoms;
    for (const std::string& element : found->second.elements) {
        for (const std::string& atom : conjunctionAtoms(ea, ce::replaceKeysInString(element, substitution))) {
            atoms.push_back(atom);
        }
    }
    return atoms;
}

// The disjuncts of a compiled or instance in disjunct order, each as its
// sorted base atoms in the instance's own arguments.
std::vector<std::vector<std::string>> orDisjuncts(gl::tests::ProverFixture& ea, const std::string& instance) {
    const auto& entity = ea.definitions.entries().at(instance.substr(1, instance.find('[') - 1));
    const std::vector<std::string> formal = ce::getArgs(entity.signature);
    const std::vector<std::string> actual = ce::getArgs(instance);
    std::map<std::string, std::string> substitution;
    for (std::size_t i = 0; i < formal.size(); ++i) substitution[formal[i]] = actual[i];
    std::vector<std::vector<std::string>> disjuncts;
    for (const std::string& element : entity.elements) {
        std::vector<std::string> atoms = conjunctionAtoms(ea, ce::replaceKeysInString(element, substitution));
        std::sort(atoms.begin(), atoms.end());
        disjuncts.push_back(atoms);
    }
    return disjuncts;
}

// A public predicate configured as a definition file configures it, then compiled.
std::string compileDefinition(gl::tests::ProverFixture& ea, const std::string& name, const std::string& parameters,
                              int arity, const std::string& body) {
    ce::CoreExpressionConfig config;
    config.signature = "(" + name + "[" + parameters + "])";
    config.arity = arity;
    config.definition = body;
    gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions)[name] = config;
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    return ea.structuralCompiler.compileExpression(config.signature);
}

// The four rows of the and gate's truth table, each as its sorted atoms.
const std::vector<std::vector<std::string>> kAndGateRows = {
    {"(=[a,i0])", "(=[b,i0])", "(=[c,i0])"},
    {"(=[a,i0])", "(=[b,i1])", "(=[c,i0])"},
    {"(=[a,i1])", "(=[b,i0])", "(=[c,i0])"},
    {"(=[a,i1])", "(=[b,i1])", "(=[c,i1])"}};

const std::string kRow1 = "!(&(=[a,i0])(&(=[b,i0])(=[c,i0])))";
const std::string kRow2 = "!(&(=[a,i0])(&(=[b,i1])(=[c,i0])))";
const std::string kRow3 = "!(&(=[a,i1])(&(=[b,i0])(=[c,i0])))";
const std::string kRow4 = "!(&(=[a,i1])(&(=[b,i1])(=[c,i1])))";

}  // namespace

// A truth-table body written right-nested, as the HWD ladder writes its
// gates, compiles to the public or of its four rows: each disjunct the
// conjunction of the row's equalities in their true polarity (I-175), and
// one K-rule per row at the mint (D-309).
TEST(negated_conjunction, right_nested_truth_table_is_the_or_of_its_rows) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string body = "!(&" + kRow1 + "(&" + kRow2 + "(&" + kRow3 + kRow4 + ")))";
    const std::string compiled = compileDefinition(ea, "andGateTest", "i0,i1,a,b,c", 5, body);
    ASSERT_EQ(compiled, std::string("(andGateTest[i0,i1,a,b,c])"));
    const auto& entity = ea.definitions.entries().at("andGateTest");
    ASSERT_EQ(entity.category, std::string("or"));
    ASSERT_TRUE(orDisjuncts(ea, compiled) == kAndGateRows);
    ASSERT_EQ(entity.implications.size(), std::size_t(4));
}

// The same rows nested to the left give the same or: the same disjuncts in
// the same order and the same K-rule count.
TEST(negated_conjunction, left_nested_truth_table_equals_the_right_nested_one) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string body = "!(&(&(&" + kRow1 + kRow2 + ")" + kRow3 + ")" + kRow4 + ")";
    const std::string compiled = compileDefinition(ea, "andGateTest", "i0,i1,a,b,c", 5, body);
    ASSERT_EQ(ea.definitions.entries().at("andGateTest").category, std::string("or"));
    ASSERT_TRUE(orDisjuncts(ea, compiled) == kAndGateRows);
    ASSERT_EQ(ea.definitions.entries().at("andGateTest").implications.size(), std::size_t(4));
}

// Two negated atoms: the or of the two positive atoms, two K-rules.
TEST(negated_conjunction, two_disjunct_body) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string compiled = compileDefinition(ea, "bitTest", "i0,i1,a", 3, "!(&!(=[a,i0])!(=[a,i1]))");
    const auto& entity = ea.definitions.entries().at("bitTest");
    ASSERT_EQ(entity.category, std::string("or"));
    const std::vector<std::vector<std::string>> expected = {{"(=[a,i0])"}, {"(=[a,i1])"}};
    ASSERT_TRUE(orDisjuncts(ea, compiled) == expected);
    ASSERT_EQ(entity.implications.size(), std::size_t(2));
}

// A negated conjunction as a conjunct is one disjunct, the conjunction
// itself: !(&!(&A B)!d) is (A and B) or d, never A' or B' or d.
TEST(negated_conjunction, negated_conjunction_conjunct_is_one_conjunction_disjunct) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string compiled = compileDefinition(ea, "pairTest", "i0,i1,a,b,c", 5,
                                                   "!(&!(&(=[a,i0])(=[b,i0]))!(=[c,i1]))");
    const auto& entity = ea.definitions.entries().at("pairTest");
    ASSERT_EQ(entity.category, std::string("or"));
    const std::vector<std::vector<std::string>> expected = {{"(=[a,i0])", "(=[b,i0])"}, {"(=[c,i1])"}};
    ASSERT_TRUE(orDisjuncts(ea, compiled) == expected);
    ASSERT_EQ(entity.implications.size(), std::size_t(2));
}

// A four-row truth table whose rows hold negated equalities: the
// disjuncts keep the rows' own polarity, and the four K-rules are minted.
TEST(negated_conjunction, four_disjunct_body_keeps_negated_atoms) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string body = "!(&!(&!(=[a,b])(=[c,i0]))(&!(&(=[a,b])(=[c,i1]))(&!(&!(=[a,c])(=[b,i0]))!(&(=[a,c])(=[b,i1])))))";
    const std::string compiled = compileDefinition(ea, "tableTest", "i0,i1,a,b,c", 5, body);
    const auto& entity = ea.definitions.entries().at("tableTest");
    ASSERT_EQ(entity.category, std::string("or"));
    const std::vector<std::vector<std::string>> expected = {
        {"!(=[a,b])", "(=[c,i0])"}, {"(=[a,b])", "(=[c,i1])"}, {"!(=[a,c])", "(=[b,i0])"}, {"(=[a,c])", "(=[b,i1])"}};
    ASSERT_TRUE(orDisjuncts(ea, compiled) == expected);
    ASSERT_EQ(entity.implications.size(), std::size_t(4));
}

// A negated conjunction among the grouped parts of a conjunction becomes a
// numbered or of the negated conjuncts, with its K-rules; the direct call
// gives the same or.
TEST(negated_conjunction, grouped_part_is_a_numbered_or_with_its_k_rules) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string conjunction = ea.structuralCompiler.compileExpression("(&(in[x,N])!(&(=[x,a])(=[x,b])))");
    const auto& owner = ea.definitions.entries().at(conjunction.substr(1, conjunction.find('[') - 1));
    ASSERT_EQ(owner.category, std::string("and"));
    const std::vector<std::string> formal = ce::getArgs(owner.signature);
    const std::vector<std::string> actual = ce::getArgs(conjunction);
    std::map<std::string, std::string> substitution;
    for (std::size_t i = 0; i < formal.size(); ++i) substitution[formal[i]] = actual[i];
    std::string orInstance;
    for (const std::string& element : owner.elements) {
        const std::string instance = ce::replaceKeysInString(element, substitution);
        const auto& entity = ea.definitions.entries().at(instance.substr(1, instance.find('[') - 1));
        if (entity.category == "or") orInstance = instance;
    }
    ASSERT_FALSE(orInstance.empty());
    ASSERT_EQ(orInstance.rfind("(or", 0), std::size_t(0));
    const std::vector<std::vector<std::string>> expected = {{"!(=[x,a])"}, {"!(=[x,b])"}};
    ASSERT_TRUE(orDisjuncts(ea, orInstance) == expected);
    ASSERT_EQ(ea.definitions.entries().at(orInstance.substr(1, orInstance.find('[') - 1)).implications.size(),
              std::size_t(2));
    ASSERT_EQ(ea.structuralCompiler.compileNegatedConjunction("!(&(=[x,a])(=[x,b]))", ""), orInstance);
}

// The in-run seam folds a freshly proved row into its or theorem,
// registers it with method "or theorem", and queues exactly one
// implication-compact broadcast on pendingCompactionQueue.
TEST(or_theorem_construction, in_run_constructs_registers_and_queues) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string totality =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(totality, "single chapter proof", "-1", "-1"));

    ea.orTheoremBuilder.constructOrTheoremsInRun();

    // One new "or theorem" row appended behind the source row.
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 2);
    const auto& last = ea.globalTheoremList.back();
    ASSERT_TRUE(std::get<1>(last) == std::string("or theorem"));
    ASSERT_TRUE(std::get<2>(last) == totality);
    ASSERT_TRUE(std::get<0>(last).find("(or") != std::string::npos);
    ASSERT_EQ(static_cast<int>(ea.fullTheoremList.size()), 1);
    // The or theorem is implication-shaped, so it is queued for the
    // deferred-compaction broadcast.
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()), 1);
    ASSERT_TRUE(std::get<0>(ea.pendingCompactionQueue[0]) == std::get<0>(last));
}

// The in-run broadcast carries the proved-theorem documentation every other
// broadcast theorem carries: the root's mailOut holds ("theorem", []) at main
// for the or theorem, so receivers can ground it as a chapter leaf.
TEST(or_theorem_construction, in_run_broadcast_carries_theorem_origin) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string totality =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(totality, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(((ea.body).mailOut).empty());

    ea.orTheoremBuilder.constructOrTheoremsInRun();

    const std::string orThm = std::get<0>(ea.globalTheoremList.back());
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) == std::string("or theorem"));
    const gl::Mail mail = gl::routingMailOutToHeap(((ea.body).mailOut), ((ea.body).mailOutInterner));
    ASSERT_EQ(static_cast<int>(((mail).exprOriginMap).size()), 1);
    const auto it = ((mail).exprOriginMap).find(gl::ExpressionWithValidity(orThm, "main"));
    ASSERT_TRUE(it != ((mail).exprOriginMap).end());
    ASSERT_EQ(static_cast<int>(it->second.size()), 1);
    ASSERT_TRUE(it->second[0].first == std::string("theorem"));
    ASSERT_TRUE(it->second[0].second.empty());
    // Documentation only: the broadcast's statements ride the compaction drain.
    ASSERT_TRUE(mail.statements.empty());
}

// Without history tracking the seam records no documentation, exactly like
// updateGlobalSingleChapter; the or theorem is still registered and queued.
TEST(or_theorem_construction, in_run_without_history_adds_no_origin) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.parameters.trackHistory = false;
    const std::string totality =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(totality, "single chapter proof", "-1", "-1"));

    ea.orTheoremBuilder.constructOrTheoremsInRun();

    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) == std::string("or theorem"));
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()), 1);
    ASSERT_TRUE(((ea.body).mailOut).empty());
}

// The documentation door merges a seam's origin lines into the root's
// mailOut unchanged.
TEST(or_theorem_construction, merge_theorem_origin_mail_reaches_root) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const gl::ExpressionWithValidity theorem(
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[9](in[9,1])(or0[9,1])))", "main");
    gl::Mail documentation;
    ((documentation).exprOriginMap)[theorem].push_back(
        std::make_pair(std::string("theorem"), std::vector<gl::ExpressionWithValidity>()));

    ea.theoremPublisher.mergeTheoremOriginMailIntoRoot(documentation);

    const gl::Mail mail = gl::routingMailOutToHeap(((ea.body).mailOut), ((ea.body).mailOutInterner));
    ASSERT_EQ(static_cast<int>(((mail).exprOriginMap).size()), 1);
    ASSERT_EQ(static_cast<int>(((mail).exprOriginMap).at(theorem).size()), 1);
    ASSERT_TRUE(((mail).exprOriginMap).at(theorem)[0].first == std::string("theorem"));
    ASSERT_TRUE(mail.statements.empty());
}

// A window that documented nothing leaves the root's mailOut untouched.
TEST(or_theorem_construction, merge_theorem_origin_mail_empty_is_noop) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.theoremPublisher.mergeTheoremOriginMailIntoRoot(gl::Mail());
    ASSERT_TRUE(((ea.body).mailOut).empty());
    ASSERT_FALSE(((ea.body).mailOutPending));
}

// A second in-run call scans nothing new: every row is in the scanned
// set, so no duplicate or row and no duplicate broadcast entry appears.
TEST(or_theorem_construction, in_run_rescan_is_idempotent) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string totality =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(totality, "single chapter proof", "-1", "-1"));

    ea.orTheoremBuilder.constructOrTheoremsInRun();
    const std::size_t rows = ea.globalTheoremList.size();
    const std::size_t queued = ea.pendingCompactionQueue.size();

    ea.orTheoremBuilder.constructOrTheoremsInRun();

    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()),
              static_cast<int>(rows));
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()),
              static_cast<int>(queued));
}

// The in-run seam records the companion of the or theorem it registers, and
// a later proof of that companion is withheld at the registration drain:
// no global-list row, no broadcast entry.
TEST(or_theorem_construction, in_run_companion_proved_later_is_withheld) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string parent =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    const std::string companion = ea.orTheoremBuilder.headSwitchOne(parent);
    ASSERT_TRUE(!companion.empty());
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(parent, "single chapter proof", "-1", "-1"));

    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ASSERT_EQ(static_cast<int>(ea.orInRunCompanions.count(companion)), 1);
    ASSERT_EQ(static_cast<int>(ea.orInRunCompanions.count(parent)), 0);
    const std::size_t rows = ea.globalTheoremList.size();
    const std::size_t queued = ea.pendingCompactionQueue.size();

    gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(ea.theoremPublisher, companion, 0, nullptr, true);

    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), static_cast<int>(rows));
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()),
              static_cast<int>(queued));
    for (const auto& tpl : ea.globalTheoremList) {
        ASSERT_FALSE(std::get<0>(tpl) == companion);
    }
}

// The seam retires the logic blocks of the companion it subsumes: both
// contradiction twins at once, the goal block through the settled-goal inbox
// (seed negate(head), as a firing complement twin deposits), so its own drain
// closes the companion's goal and the opposite-head goal; the seam settles the
// prune it owes, and the next sweep deactivates the whole chain.
TEST(or_theorem_construction, in_run_retires_companion_logic_blocks) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.parameters.try_contradiction = true;
    ea.parameters.try_contradiction_negated_head = true;
    const std::string parent =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    const std::string companion = ea.orTheoremBuilder.headSwitchOne(parent);
    ASSERT_TRUE(companion ==
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,10,9])(preorder[1,4,9,10])))))");
    const std::string opposite =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,10,9])!(preorder[1,4,9,10])))))";
    ea.proofGridBuilder.addTheoremToMemory(companion, ea.body, 0, false, ea.globalDependencies);
    ea.proofGridBuilder.addTheoremToMemory(opposite, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB =
        ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])");
    gl::Memory* nineLB = ea.simpleMapStore.findChild(anchorLB, "(in[9,1])");
    gl::Memory* tenLB = ea.simpleMapStore.findChild(nineLB, "(in[10,1])");
    gl::Memory* goalLB = ea.simpleMapStore.findChild(tenLB, "!(preorder[1,4,10,9])");
    ASSERT_TRUE(goalLB != nullptr);
    const std::string head = "(preorder[1,4,9,10])";
    gl::Memory* verbatimLB =
        ea.simpleMapStore.findChild(goalLB, "__contradiction__" + head);
    gl::Memory* complementLB =
        ea.simpleMapStore.findChild(goalLB, "__contradiction__!" + head);
    ASSERT_TRUE(verbatimLB != nullptr);
    ASSERT_TRUE(complementLB != nullptr);
    ASSERT_TRUE(gl::lookupToBeProved(((*(goalLB)).intToBeProved), ((*(goalLB)).nameMap),
                                     head, "main") != 0);
    ASSERT_TRUE(gl::lookupToBeProved(((*(goalLB)).intToBeProved), ((*(goalLB)).nameMap),
                                     "!" + head, "main") != 0);
    ((*(goalLB)).hasWork) = false;

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(parent, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();

    ASSERT_EQ(static_cast<int>(ea.orInRunCompanions.count(companion)), 1);
    ASSERT_FALSE(ea.deactivationSweepOwed);
    ASSERT_FALSE(((*(verbatimLB)).isActive));
    ASSERT_FALSE(((*(complementLB)).isActive));
    // The goals close at the goal block's own drain, so it is still active.
    ASSERT_TRUE(((*(goalLB)).isActive));
    ASSERT_TRUE(((*(goalLB)).hasWork));
    ASSERT_EQ(((*(goalLB)).pendingDisprovedGoals).count(), 1);
    ASSERT_TRUE(((*(goalLB)).pendingDisprovedGoals).view(1).toStdString() == "!" + head);

    ea.goalProcessor.drainDisprovedGoals(*goalLB);
    ASSERT_TRUE(gl::lookupToBeProved(((*(goalLB)).intToBeProved), ((*(goalLB)).nameMap),
                                     head, "main") == 0);
    ASSERT_TRUE(gl::lookupToBeProved(((*(goalLB)).intToBeProved), ((*(goalLB)).nameMap),
                                     "!" + head, "main") == 0);

    ea.scopeLifecycle.deactivateRecursively();
    ASSERT_FALSE(((*(goalLB)).isActive));
    ASSERT_FALSE(((*(anchorLB)).isActive));
}

// A companion that was never scheduled has no logic blocks: the retirement
// is a no-op and owes no prune. An inactive goal block receives no seed.
TEST(or_theorem_construction, retire_companion_without_active_goal_block) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string companion =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,10,9])(preorder[1,4,9,10])))))";

    ea.theoremPublisher.retireSubsumedCompanion(companion);
    ASSERT_FALSE(ea.deactivationSweepOwed);
    ASSERT_TRUE(ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])")
        == nullptr);

    ea.proofGridBuilder.addTheoremToMemory(companion, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* anchorLB =
        ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])");
    gl::Memory* nineLB = ea.simpleMapStore.findChild(anchorLB, "(in[9,1])");
    gl::Memory* tenLB = ea.simpleMapStore.findChild(nineLB, "(in[10,1])");
    gl::Memory* goalLB = ea.simpleMapStore.findChild(tenLB, "!(preorder[1,4,10,9])");
    ASSERT_TRUE(goalLB != nullptr);
    ((*(goalLB)).isActive) = false;

    ea.theoremPublisher.retireSubsumedCompanion(companion);
    ASSERT_EQ(((*(goalLB)).pendingDisprovedGoals).count(), 0);
    // The walk still ran; settling its prune is the calling seam's duty.
    ASSERT_TRUE(ea.deactivationSweepOwed);
}

// A mirror row proved LATER reconstructs the same or through the registry
// reuse; the string dedup gates it — one or row, one broadcast entry.
TEST(or_theorem_construction, in_run_mirror_scanned_later_no_double) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string parent =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    const std::string mirror = ea.orTheoremBuilder.headSwitchOne(parent);
    ASSERT_TRUE(!mirror.empty());

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(parent, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(mirror, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();

    int orRows = 0;
    for (const auto& tpl : ea.globalTheoremList) {
        if (std::get<1>(tpl) == std::string("or theorem")) ++orRows;
    }
    ASSERT_EQ(orRows, 1);
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()), 1);
    ASSERT_EQ(static_cast<int>(ea.fullTheoremList.size()), 1);
}

// After the in-run seam built the or, the export seam still reports the
// or in its return vector and consumes the parents — but registers and
// prints nothing new (idempotence across the two seams).
TEST(or_theorem_construction, export_seam_idempotent_after_in_run) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string totality =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    const std::string companion = ea.orTheoremBuilder.headSwitchOne(totality);
    ASSERT_TRUE(!companion.empty());

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(totality, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    const std::size_t rowsAfterInRun = ea.globalTheoremList.size();
    ASSERT_EQ(static_cast<int>(ea.fullTheoremList.size()), 1);

    ea.orPairsFromHeadSwitch.push_back({totality, companion});
    std::set<std::string> consumed;
    const std::vector<std::string> ors = ea.orTheoremBuilder.constructOrTheoremsFromPairs(consumed);

    // Return vector + subsumption fire; registration does not repeat.
    ASSERT_EQ(static_cast<int>(ors.size()), 1);
    ASSERT_TRUE(consumed.count(totality) == 1);
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()),
              static_cast<int>(rowsAfterInRun));
    ASSERT_EQ(static_cast<int>(ea.fullTheoremList.size()), 1);
}

// Compressor mode is a defined no-op for the in-run seam.
TEST(or_theorem_construction, in_run_compressor_mode_noop) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.parameters.compressor_mode = true;
    const std::string totality =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(totality, "single chapter proof", "-1", "-1"));

    ea.orTheoremBuilder.constructOrTheoremsInRun();

    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 1);
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()), 0);
}

// findOrMintOrOperator: a fresh element list mints or<orCounter> into BOTH
// registries with the canonical u_ signature and bumps the counter; a
// second call with the identical list reuses the entry (I-23) and leaves
// the counter untouched.
TEST(or_theorem_construction, find_or_mint_reuse_and_mint) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const int counterBefore = gl::CompiledDefinitionFixture::orCounter(ea.definitions);
    const std::vector<std::string> elems = {
        "(zztesta[u_1,u_2])", "(zztestb[u_2,u_1])" };

    bool minted = false;
    const std::string name = ea.orRuleCompiler.findOrMintOrOperator(elems, 2, &minted);
    ASSERT_TRUE(minted);
    ASSERT_EQ(gl::CompiledDefinitionFixture::orCounter(ea.definitions), counterBefore + 1);
    const auto it = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).find(name);
    ASSERT_TRUE(it != gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).end());
    ASSERT_TRUE(it->second.category == "or");
    ASSERT_TRUE(it->second.elements == elems);
    ASSERT_TRUE(it->second.signature == "(" + name + "[u_1,u_2])");
    ASSERT_TRUE(gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions).count(name) == 1);

    bool minted2 = true;
    const std::string name2 = ea.orRuleCompiler.findOrMintOrOperator(elems, 2, &minted2);
    ASSERT_TRUE(!minted2);
    ASSERT_TRUE(name2 == name);
    ASSERT_EQ(gl::CompiledDefinitionFixture::orCounter(ea.definitions), counterBefore + 1);
}

// Helper: count or-category entries in the compile registry.
static int countOrEntries(const gl::tests::ProverFixture& ea) {
    int n = 0;
    for (const auto& [name, le] : ea.definitions.entries()) {
        (void)name;
        if (le.category == "or") ++n;
    }
    return n;
}

// preMintReducedOrs on a 3-ary or (one disjunct negated — TRUE polarity
// preserved, I-175): exactly the three 2-ary reductions appear, each
// findable via compiledOrByElements, and a re-run mints nothing
// (idempotence).
TEST(or_theorem_construction, premint_three_ary_closure_and_idempotence) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    // Flush reductions of any pre-registered pool ors first so the count
    // delta below isolates the synthetic entry.
    ea.orRuleCompiler.preMintReducedOrs();

    const std::vector<std::string> base = {
        "(zzalpha[u_1])", "!(zzbeta[u_1])", "(zzgamma[u_1])" };
    ea.orRuleCompiler.findOrMintOrOperator(base, 1);
    const int before = countOrEntries(ea);

    ea.orRuleCompiler.preMintReducedOrs();

    // The three reductions, in leaf order, u_-renumbered (trivially here).
    const std::vector<std::vector<std::string>> expected = {
        { "!(zzbeta[u_1])", "(zzgamma[u_1])" },
        { "(zzalpha[u_1])", "(zzgamma[u_1])" },
        { "(zzalpha[u_1])", "!(zzbeta[u_1])" } };
    for (const auto& redu : expected) {
        gl::StrSpan spans[2] = { gl::StrSpan(redu[0]), gl::StrSpan(redu[1]) };
        ASSERT_TRUE(ea.compilationReuse.compiledOrByElements(spans, 2) != nullptr);
    }
    ASSERT_EQ(countOrEntries(ea), before + 3);

    // A list never registered stays a defined miss.
    const std::string never1 = "(zznever[u_1])";
    const std::string never2 = "(zznever2[u_1])";
    gl::StrSpan missSpans[2] = { gl::StrSpan(never1), gl::StrSpan(never2) };
    ASSERT_TRUE(ea.compilationReuse.compiledOrByElements(missSpans, 2) == nullptr);

    ea.orRuleCompiler.preMintReducedOrs();
    ASSERT_EQ(countOrEntries(ea), before + 3);
}

// preMintReducedOrs on a 4-ary or reaches the single-elimination closure
// through the worklist: 4 ternary + 6 binary reductions (dedup across
// paths), all in one call.
TEST(or_theorem_construction, premint_four_ary_worklist_closure) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.orRuleCompiler.preMintReducedOrs();

    const std::vector<std::string> base = {
        "(zza[u_1])", "(zzb[u_1])", "(zzc[u_1])", "(zzd[u_1])" };
    ea.orRuleCompiler.findOrMintOrOperator(base, 1);
    const int before = countOrEntries(ea);

    ea.orRuleCompiler.preMintReducedOrs();
    ASSERT_EQ(countOrEntries(ea), before + 10);

    // Spot-check one ternary and one binary from different elimination
    // paths land on the SAME registered binary (dedup).
    {
        gl::StrSpan t[3] = { gl::StrSpan(base[0]), gl::StrSpan(base[1]),
                             gl::StrSpan(base[2]) };
        ASSERT_TRUE(ea.compilationReuse.compiledOrByElements(t, 3) != nullptr);
        gl::StrSpan b[2] = { gl::StrSpan(base[0]), gl::StrSpan(base[1]) };
        ASSERT_TRUE(ea.compilationReuse.compiledOrByElements(b, 2) != nullptr);
    }
}

// flattenRegistryOrLeaves expands a nested or-child through the
// signature-to-instance substitution (arg permutation included), and
// preMintReducedOrs selects by FLATTENED leaf count — a 2-element entry
// with an or-child still pre-mints its 3 reductions, reusing the child
// where the reduction equals it.
TEST(or_theorem_construction, premint_nested_or_flattens_and_reuses_child) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.orRuleCompiler.preMintReducedOrs();

    const std::vector<std::string> childElems = {
        "(zzalpha[u_1])", "(zzbeta[u_2])" };
    const std::string child = ea.orRuleCompiler.findOrMintOrOperator(childElems, 2);

    // Parent embeds the child with PERMUTED instance args (u_2, u_1).
    const std::vector<std::string> parentElems = {
        "(zzgamma[u_1])", "(" + child + "[u_2,u_1])" };
    const std::string parent = ea.orRuleCompiler.findOrMintOrOperator(parentElems, 2);

    std::vector<std::string> leaves;
    const auto pit = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).find(parent);
    ASSERT_TRUE(pit != gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).end());
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    ea.orRuleCompiler.flattenRegistryOrLeaves(pit->second, leaves);
    ASSERT_EQ(static_cast<int>(leaves.size()), 3);
    ASSERT_TRUE(leaves[0] == "(zzgamma[u_1])");
    ASSERT_TRUE(leaves[1] == "(zzalpha[u_2])");
    ASSERT_TRUE(leaves[2] == "(zzbeta[u_1])");

    const int before = countOrEntries(ea);
    ea.orRuleCompiler.preMintReducedOrs();
    // minus-gamma renumbers to exactly the child's element list (reuse);
    // the other two reductions are fresh.
    ASSERT_EQ(countOrEntries(ea), before + 2);
    {
        gl::StrSpan g1[2] = { gl::StrSpan(childElems[0]),
                              gl::StrSpan(childElems[1]) };
        const std::string* hit = ea.compilationReuse.compiledOrByElements(g1, 2);
        ASSERT_TRUE(hit != nullptr);
        ASSERT_TRUE(*hit == child);
    }
    {
        const std::string r1 = "(zzgamma[u_1])";
        const std::string r2 = "(zzbeta[u_1])";
        gl::StrSpan g2[2] = { gl::StrSpan(r1), gl::StrSpan(r2) };
        ASSERT_TRUE(ea.compilationReuse.compiledOrByElements(g2, 2) != nullptr);
    }
    {
        const std::string r1 = "(zzgamma[u_1])";
        const std::string r2 = "(zzalpha[u_2])";
        gl::StrSpan g3[2] = { gl::StrSpan(r1), gl::StrSpan(r2) };
        ASSERT_TRUE(ea.compilationReuse.compiledOrByElements(g3, 2) != nullptr);
    }
}

// renumberULeaves maps the surviving u_ tokens to u_1..u_m in
// first-appearance order with SIMULTANEOUS substitution (overlapping
// old/new names rewrite correctly) and returns the reduced arity.
TEST(or_theorem_construction, renumber_u_leaves_first_appearance) {
    std::vector<std::string> leaves = {
        "(zzx[u_3,u_4])", "(zzy[u_4,u_1])" };
    const int arity = gl::OrRuleCompiler::renumberULeaves(leaves);
    ASSERT_EQ(arity, 3);
    ASSERT_TRUE(leaves[0] == "(zzx[u_1,u_2])");
    ASSERT_TRUE(leaves[1] == "(zzy[u_2,u_3])");
}

// A pair whose source theorem is not (or no longer) in globalTheoremList —
// compression pruning or vacuity retraction — licenses nothing.
TEST(or_theorem_construction, pruned_source_is_skipped) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string totality =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    const std::string companion = ea.orTheoremBuilder.headSwitchOne(totality);
    ASSERT_TRUE(!companion.empty());

    // The source is deliberately NOT appended to globalTheoremList.
    ea.orPairsFromHeadSwitch.push_back({totality, companion});

    std::set<std::string> consumed;
    const std::vector<std::string> ors = ea.orTheoremBuilder.constructOrTheoremsFromPairs(consumed);

    ASSERT_EQ(static_cast<int>(ors.size()), 0);
    ASSERT_EQ(static_cast<int>(consumed.size()), 0);
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 0);
}

// forEachCompiledOr (the I-137 read fence behind the subset-exclusion
// registry scan): visits or-category entries only, and a true-returning
// visitor stops the scan after that entry.
TEST(or_theorem_construction, for_each_compiled_or_visits_and_stops) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string> parent = {
        "(zzfea[u_1])", "(zzfeb[u_1])" };
    const std::string name = ea.orRuleCompiler.findOrMintOrOperator(parent, 1);

    bool sawMinted = false;
    bool nonOrSeen = false;
    ea.definitions.forEachCompiledOr([&](const std::string& n,
                             const gl::LogicalEntity& le) -> bool {
        if (le.category != "or") nonOrSeen = true;
        if (n == name) sawMinted = true;
        return false;
    });
    ASSERT_TRUE(sawMinted);
    ASSERT_FALSE(nonOrSeen);

    int32_t visited = 0;
    ea.definitions.forEachCompiledOr([&](const std::string&,
                             const gl::LogicalEntity&) -> bool {
        ++visited;
        return true;
    });
    ASSERT_EQ(visited, 1);
}

// The negated premise moves behind the later premises before the switch, so
// the negated head stands last, after every binder (FTA2 row 10's shape,
// whose later premise binds a variable of the head); a later binder the head
// does not mention is passed the same way.
TEST(or_theorem_construction, head_switch_moves_the_new_premise_after_the_binder_it_needs) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string bound =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[]!(=[9,2])"
        "(>[10](in[10,1])!(preorder[1,4,10,9])))))";
    ASSERT_TRUE(ea.orTheoremBuilder.headSwitchOne(bound)
        == "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
           "(>[9](in[9,1])(>[10](in[10,1])"
           "(>[](preorder[1,4,10,9])(=[9,2])))))");
    const std::string unrelated =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[]!(=[9,2])"
        "(>[10](in[10,1])(preorder[1,4,2,9])))))";
    ASSERT_TRUE(ea.orTheoremBuilder.headSwitchOne(unrelated)
        == "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
           "(>[9](in[9,1])(>[10](in[10,1])"
           "(>[]!(preorder[1,4,2,9])(=[9,2])))))");
}

namespace {
using ChainLink = std::tuple<std::string, std::vector<std::string>, std::set<std::string>>;
const ChainLink kPeanoAnchorLink{"(AnchorPeano[1,2,3,4,5,6])",
    {"1", "2", "3", "4", "5", "6"}, {"1", "2", "3", "4", "5", "6"}};
}

// A chain whose negated premises already stand last comes back unchanged,
// binder lists included, so every theorem written that way keeps its text.
TEST(or_theorem_construction, move_negated_premises_last_keeps_an_ordered_chain) {
    const std::vector<ChainLink> chain{
        kPeanoAnchorLink,
        {"(in[7,1])", {"7"}, {"1", "7"}},
        {"!(=[7,2])", {}, {"2", "7"}}};
    const auto result = gl::moveNegatedPremisesLast(chain, "(preorder[1,4,6,7])");
    ASSERT_TRUE(result.first == chain);
    ASSERT_TRUE(result.second == "(preorder[1,4,6,7])");
}

// A negated premise before a plain one moves behind it, and the variable it
// bound is bound where the plain premise first uses it: a ≠ 1, 1 ≤ a ⇒ 2 ≤ a
// is read as 1 ≤ a, a ≠ 1 ⇒ 2 ≤ a.
TEST(or_theorem_construction, move_negated_premises_last_moves_the_binder_to_its_first_use) {
    const std::vector<ChainLink> chain{
        kPeanoAnchorLink,
        {"!(=[6,7])", {"7"}, {"6", "7"}},
        {"(preorder[1,4,6,7])", {}, {"1", "4", "6", "7"}}};
    const std::vector<ChainLink> expected{
        kPeanoAnchorLink,
        {"(preorder[1,4,6,7])", {"7"}, {"1", "4", "6", "7"}},
        {"!(=[6,7])", {}, {"6", "7"}}};
    const auto result = gl::moveNegatedPremisesLast(chain, "(preorder[1,4,2,7])");
    ASSERT_TRUE(result.first == expected);
    ASSERT_TRUE(result.second == "(preorder[1,4,2,7])");
}

// Several negated premises keep their order behind the plain ones; each
// variable is bound at its first use in the new order, and a variable only a
// negated premise uses stays bound there. The variables are renamed in their
// order of appearance in the new text, the head with them: 8 appears before
// 7 now, so 8 becomes 7 and 7 becomes 8.
TEST(or_theorem_construction, move_negated_premises_last_keeps_orders_and_first_uses) {
    const std::vector<ChainLink> chain{
        kPeanoAnchorLink,
        {"!(=[7,2])", {"7"}, {"2", "7"}},
        {"(in[8,1])", {"8"}, {"1", "8"}},
        {"!(inSequence[1,9,3])", {"9"}, {"1", "3", "9"}},
        {"(preorder[1,4,7,8])", {}, {"1", "4", "7", "8"}}};
    const std::vector<ChainLink> expected{
        kPeanoAnchorLink,
        {"(in[7,1])", {"7"}, {"1", "7"}},
        {"(preorder[1,4,8,7])", {"8"}, {"1", "4", "7", "8"}},
        {"!(=[8,2])", {}, {"2", "8"}},
        {"!(inSequence[1,9,3])", {"9"}, {"1", "3", "9"}}};
    const auto result = gl::moveNegatedPremisesLast(chain, "(=[7,8])");
    ASSERT_TRUE(result.first == expected);
    ASSERT_TRUE(result.second == "(=[8,7])");
}

// The or theorem of a negated premise that binds two variables a later sum
// uses in reverse order, b + a = 0, a != b => a != 0, is written in
// first-appearance numbering, so its compact expands to its own text.
TEST(or_theorem_construction, reshuffled_or_theorem_is_in_first_appearance_numbering) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string parent =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7,8]!(=[7,8])(>[](in3[8,7,2,4])!(=[2,7]))))";
    const std::string companion = ea.orTheoremBuilder.headSwitchOne(parent);
    ASSERT_TRUE(companion
        == "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
           "(>[7,8](in3[7,8,2,4])(>[](=[2,8])(=[8,7]))))");
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(parent, "single chapter proof", "-1", "-1"));
    ea.orPairsFromHeadSwitch.push_back({parent, companion});
    std::set<std::string> consumed;
    const std::vector<std::string> ors = ea.orTheoremBuilder.constructOrTheoremsFromPairs(consumed);
    ASSERT_EQ(static_cast<int>(ors.size()), 1);
    const std::string prefix = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in3[7,8,2,4])(or";
    ASSERT_TRUE(ors[0].compare(0, prefix.size(), prefix) == 0);
}

// The head switch and the fold read the reshuffled chain: a negated premise
// that binds a variable a later plain premise uses licenses its or theorem,
// with the plain premise binding the variable; a negated premise that alone
// uses its variable licenses none.
TEST(or_theorem_construction, negated_premise_binding_a_shared_variable_builds_its_or) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string parent =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7]!(=[6,7])(>[](preorder[1,4,6,7])(preorder[1,4,2,7]))))";
    const std::string companion = ea.orTheoremBuilder.headSwitchOne(parent);
    ASSERT_TRUE(companion
        == "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
           "(>[7](preorder[1,4,6,7])(>[]!(preorder[1,4,2,7])(=[6,7]))))");

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(parent, "single chapter proof", "-1", "-1"));
    ea.orPairsFromHeadSwitch.push_back({parent, companion});
    std::set<std::string> consumed;
    const std::vector<std::string> ors = ea.orTheoremBuilder.constructOrTheoremsFromPairs(consumed);
    ASSERT_EQ(static_cast<int>(ors.size()), 1);
    const std::string prefix = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](preorder[1,4,6,7])(or";
    ASSERT_TRUE(ors[0].compare(0, prefix.size(), prefix) == 0);
    const std::string suffix = "[6,7,1,4,2])))";
    ASSERT_TRUE(ors[0].size() > suffix.size()
        && ors[0].compare(ors[0].size() - suffix.size(), suffix.size(), suffix) == 0);
    ASSERT_TRUE(consumed.count(parent) == 1);

    const std::string alone =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7]!(inSequence[1,7,3])(=[2,7])))";
    ASSERT_TRUE(ea.orTheoremBuilder.headSwitchOne(alone).empty());
}

TEST(or_theorem_construction, in_run_seam_leaves_unrelated_deactivation_sweep_owed_untouched_without_companion_retirement) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string plain =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(preorder[1,4,2,9])))";
    ASSERT_TRUE(ea.orTheoremBuilder.headSwitchOne(plain).empty());

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(plain, "single chapter proof", "-1", "-1"));
    ea.deactivationSweepOwed = true;

    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ASSERT_TRUE(ea.deactivationSweepOwed);
}

// A theorem whose negated premise stands before a plain premise and its
// straightened head-switched mirror share one canonical pair key, so in-run
// construction builds only one OR theorem (D-1195).
// A negated-head theorem whose head switch removes its only negated premise
// is handled without asserting.
TEST(or_theorem_construction, construct_or_theorems_in_run_dedups_swapped_disjuncts_with_reordered_premises) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string unstraightened =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7]!(=[6,7])(>[](preorder[1,4,6,7])(preorder[1,4,2,7]))))";
    const std::string straightenedMirror = ea.orTheoremBuilder.headSwitchOne(unstraightened);
    ASSERT_TRUE(!straightenedMirror.empty());
    ASSERT_TRUE(ea.orTheoremBuilder.headSwitchOne(straightenedMirror) != unstraightened);

    const std::string negatedHead =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[]!(=[9,2])!(preorder[1,4,2,9]))))";
    ASSERT_TRUE(!ea.orTheoremBuilder.headSwitchOne(negatedHead).empty());

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(unstraightened, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(straightenedMirror, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(negatedHead, "single chapter proof", "-1", "-1"));

    ea.orTheoremBuilder.constructOrTheoremsInRun();

    int orCount = 0;
    for (const auto& row : ea.globalTheoremList) {
        if (std::get<1>(row) == "or theorem") ++orCount;
    }
    ASSERT_EQ(orCount, 2);
}

// Regression test for B-1: when a theorem has a negated head and at least two
// negated premises, `headSwitchOne` moves the un-negated old head to the end,
// behind the remaining negated premise, so the companion is NOT straightened.
// `constructOrTheoremsFromPairs` must straighten both sides before forming
// `pairKey` so `{thm, comp}` and `{comp, thm}` deduplicate to one OR theorem.
TEST(or_theorem_construction, negated_head_with_two_negated_premises_dedups_both_sides) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string thm =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(>[]!(=[9,10])!(preorder[1,4,10,9]))))))";
    const std::string comp = ea.orTheoremBuilder.headSwitchOne(thm);
    ASSERT_TRUE(!comp.empty());
    // Confirm `comp` keeps `!preorder[1,4,9,10]` before positive `preorder[1,4,10,9]`.
    ASSERT_TRUE(comp.find("!(preorder[1,4,9,10])") < comp.find("(preorder[1,4,10,9])"));

    // Post-run `constructOrTheoremsFromPairs` must treat `{thm, comp}` and `{comp, thm}` identically.
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(thm, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(comp, "single chapter proof", "-1", "-1"));
    ea.orPairsFromHeadSwitch.push_back({thm, comp});
    ea.orPairsFromHeadSwitch.push_back({comp, thm});
    std::set<std::string> consumed;
    const std::vector<std::string> ors = ea.orTheoremBuilder.constructOrTheoremsFromPairs(consumed);
    ASSERT_EQ(static_cast<int>(ors.size()), 1);
    ASSERT_EQ(static_cast<int>(consumed.size()), 2);
}

TEST(or_theorem_construction, filter_unsaved_or_theorems_skips_saved_in_run_and_duplicates) {
    const std::vector<std::string> orTheorems = {
        "or_in_run_saved",
        "or_new_post",
        "or_new_post",
        "or_in_external",
        "or_second_new"
    };
    const std::vector<std::string> survivingTheorems = {
        "plain_thm",
        "or_in_run_saved",
        "or_in_external"
    };
    const std::unordered_set<std::string> survivingExternals = {
        "or_in_external"
    };
    const std::vector<std::string> unsaved =
        gl::OrTheoremBuilder::filterUnsavedOrTheorems(
            orTheorems, survivingTheorems, survivingExternals);
    ASSERT_EQ(unsaved, (std::vector<std::string>{
        "or_new_post", "or_in_external", "or_second_new" }));
}
