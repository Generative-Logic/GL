/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for the axed-variable deposit filter's flag-gated
///        positive-anchor exception in `addExprToMemoryBlock`
///        (D-234, `axed_anchor_exception`,
///        default off): with the flag ON, a positive anchor-category
///        statement carrying an axed x-copy name deposits; with the flag
///        at its default OFF, and for every other x-carrying deposit —
///        non-anchor or negated anchor — the filter drops it. Also covers
///        the `prehandleAnchor` walk's recursion-subtree modes
///        (D-272,
///        I-188): set-only containment (axed
///        names minted, no statement), the anchor-numeral mode (a
///        block-#1 root whose goal cites a `(1)`-typed slot value as a
///        combinable argument mints and registers its own copied anchor
///        behind an armed door, D-788;
///        a fixed definition parameter does not count), the `_induction_` block-#2
///        marker override, and full mint+register outside recursion
///        subtrees.

#include "../memory.hpp"
#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"

#include "../prover.hpp"

namespace {
    const char* kConj =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(=[7,8])))";

    // Registers kConj; the premise-LB chain:
    // root -> (AnchorPeano[...]) -> (in2[7,8,3]).
    gl::Memory* innerOf(gl::tests::ProverFixture& ea) {
        ea.proofGridBuilder.addTheoremToMemory(std::string(kConj), ea.body, 0, false,
                              ea.globalDependencies);
        gl::Memory* anchorLB = ea.simpleMapStore.findChild(
            &ea.body, "(AnchorPeano[1,2,3,4,5,6])");
        ASSERT_TRUE(anchorLB != nullptr);
        gl::Memory* innerLB =
            ea.simpleMapStore.findChild(anchorLB, "(in2[7,8,3])");
        ASSERT_TRUE(innerLB != nullptr);
        return innerLB;
    }

    // Mimics prehandleAnchor's axed-variable registration for slot 2.
    void axeX2(gl::Memory& lb) {
        ((lb).intAxedVariables).mint(((lb).nameMap).encode("x2"));
    }

    void deposit(gl::tests::ProverFixture& ea, gl::Memory& lb,
                 const char* expr) {
        const int lvRun[1] = { ((lb).level) };
        const gl::TransientOrigin origin{
            true, gl::OriginTag::taskFormulation, nullptr, 0 };
        ea.statementMemory.addExprToMemoryBlock(
            gl::StrSpan(expr, static_cast<int32_t>(std::strlen(expr))), lb, 0,
            0, lvRun, 1, origin, -1, -1, gl::StrSpan("main", 4), true);
    }

    bool knownAtMain(gl::Memory& lb, const char* expr) {
        const gl::StatementFlags* row = gl::lookupStatementFlags(
            ((lb).intKnownStatements), ((lb).nameMap), std::string(expr),
            std::string("main"));
        return row != nullptr;
    }
}

TEST(axed_anchor_exception, non_anchor_with_axed_arg_stays_filtered) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory* lb = innerOf(ea);
    axeX2(*lb);

    deposit(ea, *lb, "(in[x2,1])");

    ASSERT_FALSE(knownAtMain(*lb, "(in[x2,1])"));
}

TEST(axed_anchor_exception, positive_anchor_with_axed_arg_deposits_when_enabled) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.parameters.axed_anchor_exception = true;
    gl::Memory* lb = innerOf(ea);
    axeX2(*lb);

    deposit(ea, *lb, "(AnchorPeano[1,x2,3,4,5,6])");

    ASSERT_TRUE(knownAtMain(*lb, "(AnchorPeano[1,x2,3,4,5,6])"));
}

TEST(axed_anchor_exception, positive_anchor_with_axed_arg_filtered_by_default) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory* lb = innerOf(ea);
    axeX2(*lb);

    deposit(ea, *lb, "(AnchorPeano[1,x2,3,4,5,6])");

    ASSERT_FALSE(knownAtMain(*lb, "(AnchorPeano[1,x2,3,4,5,6])"));
}

TEST(axed_anchor_exception, negated_anchor_with_axed_arg_stays_filtered) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.parameters.axed_anchor_exception = true;
    gl::Memory* lb = innerOf(ea);
    axeX2(*lb);

    deposit(ea, *lb, "!(AnchorPeano[1,x2,3,4,5,6])");

    ASSERT_FALSE(knownAtMain(*lb, "!(AnchorPeano[1,x2,3,4,5,6])"));
}

TEST(axed_anchor_exception, axed_free_deposits_unaffected) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory* lb = innerOf(ea);
    axeX2(*lb);

    deposit(ea, *lb, "(in[7,1])");

    ASSERT_TRUE(knownAtMain(*lb, "(in[7,1])"));
}

namespace {
    // Three-level premise chains whose keys cite anchor slot value 2 (i0),
    // so prehandleAnchor's trace guard actually mints x2:
    // root -> (AnchorPeano[...]) -> (in2[2,7,3]) -> (in2[7,8,3]).
    // kConjNumeralHead's head cites slot value 2 (anchor-numeral-headed);
    // kConjPlainHead's head cites elements only.
    const char* kConjNumeralHead =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7](in2[2,7,3])(>[8](in2[7,8,3])(=[2,8]))))";
    const char* kConjPlainHead =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[7](in2[2,7,3])(>[8](in2[7,8,3])(=[7,8]))))";

    gl::Memory* middleOf(gl::tests::ProverFixture& ea, const char* conj) {
        ea.proofGridBuilder.addTheoremToMemory(std::string(conj), ea.body, 0, false,
                              ea.globalDependencies);
        gl::Memory* anchorLB = ea.simpleMapStore.findChild(
            &ea.body, "(AnchorPeano[1,2,3,4,5,6])");
        ASSERT_TRUE(anchorLB != nullptr);
        gl::Memory* middleLB =
            ea.simpleMapStore.findChild(anchorLB, "(in2[2,7,3])");
        ASSERT_TRUE(middleLB != nullptr);
        return middleLB;
    }

    gl::Memory* deepOf(gl::tests::ProverFixture& ea, gl::Memory* middleLB) {
        gl::Memory* deepLB =
            ea.simpleMapStore.findChild(middleLB, "(in2[7,8,3])");
        ASSERT_TRUE(deepLB != nullptr);
        return deepLB;
    }

    bool axedHasX2(gl::Memory& lb) {
        return ((lb).intAxedVariables).contains(((lb).nameMap).encode("x2"));
    }
}

TEST(axed_anchor_exception, set_only_recursion_subtree_mints_without_statement) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory* middleLB = middleOf(ea, kConjPlainHead);
    gl::Memory* deepLB = deepOf(ea, middleLB);
    ((*(middleLB)).isPartOfRecursion) = true;

    ea.proofGridBuilder.prehandleAnchor(&ea.body);

    ASSERT_TRUE(axedHasX2(*middleLB));
    ASSERT_TRUE(axedHasX2(*deepLB));
    ASSERT_FALSE(knownAtMain(*middleLB, "(AnchorPeano[1,x2,3,4,5,6])"));
    ASSERT_FALSE(knownAtMain(*deepLB, "(AnchorPeano[1,x2,3,4,5,6])"));
}

// The grid build runs the anchor pass only in a hash batch: there the middle
// block holds the copied anchor and its x-name; a join batch mints no x-name
// and writes no copied anchor, and a rule variable binds the anchor slot's
// value directly (D-863).
TEST(axed_anchor_exception, the_grid_build_copies_the_anchor_only_in_a_hash_batch) {
    for (const bool anchorCopies : { true, false }) {
        gl::tests::ProverFixture ea(std::string("Peano"));
        ea.parameters.inference_engine = anchorCopies ? gl::InferenceEngine::hash : gl::InferenceEngine::join;
        std::string conjecture = kConjNumeralHead;
        ea.structuralCompiler.compileConjecture(conjecture);
        std::vector<std::string> conjectures{ conjecture };
        std::unordered_map<std::string, std::string> mapping;
        std::vector<uint16_t> stratumLevels;
        ea.proofGridBuilder.prepareBatch(conjectures, mapping, ea.orTheoremBuilder,
            ea.globalDependencies, ea.blockMailProcessor, ea.dormantLogicBlocksAtGridBuild,
            ea.rollingMailHistoryEnabled, stratumLevels);
        gl::Memory* anchorLB = ea.simpleMapStore.findChild(
            &ea.body, "(AnchorPeano[1,2,3,4,5,6])");
        ASSERT_TRUE(anchorLB != nullptr);
        gl::Memory* middleLB = ea.simpleMapStore.findChild(anchorLB, "(in2[2,7,3])");
        ASSERT_TRUE(middleLB != nullptr);
        ASSERT_EQ(knownAtMain(*middleLB, "(AnchorPeano[1,x2,3,4,5,6])"), anchorCopies);
        ASSERT_EQ(((*middleLB).intAxedVariables).count() > 0, anchorCopies);
    }
}

TEST(axed_anchor_exception, prehandle_registers_statement_outside_recursion) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory* middleLB = middleOf(ea, kConjNumeralHead);
    gl::Memory* deepLB = deepOf(ea, middleLB);

    ea.proofGridBuilder.prehandleAnchor(&ea.body);

    ASSERT_TRUE(axedHasX2(*middleLB));
    ASSERT_TRUE(knownAtMain(*middleLB, "(AnchorPeano[1,x2,3,4,5,6])"));
    ASSERT_TRUE(knownAtMain(*deepLB, "(AnchorPeano[1,x2,3,4,5,6])"));
}

TEST(axed_anchor_exception, numeral_headed_recursion_root_holds_copied_anchor) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory* middleLB = middleOf(ea, kConjNumeralHead);
    gl::Memory* deepLB = deepOf(ea, middleLB);
    ((*(deepLB)).isPartOfRecursion) = true;

    ea.proofGridBuilder.prehandleAnchor(&ea.body);

    ASSERT_TRUE(axedHasX2(*deepLB));
    ASSERT_TRUE(knownAtMain(*deepLB, "(AnchorPeano[1,x2,3,4,5,6])"));
    ASSERT_TRUE(knownAtMain(*middleLB, "(AnchorPeano[1,x2,3,4,5,6])"));
}

// An anchor-numeral subtree keeps its x-names in the copied anchor: the
// armed door refuses a derived statement citing one.
TEST(axed_anchor_exception, door_armed_on_numeral_headed_recursion_lb) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory* middleLB = middleOf(ea, kConjNumeralHead);
    gl::Memory* deepLB = deepOf(ea, middleLB);
    ((*(deepLB)).isPartOfRecursion) = true;

    ea.proofGridBuilder.prehandleAnchor(&ea.body);
    deposit(ea, *deepLB, "(in[x2,1])");

    ASSERT_FALSE(knownAtMain(*deepLB, "(in[x2,1])"));
}

TEST(axed_anchor_exception, induction_marker_root_stays_set_only) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory* middleLB = middleOf(ea, kConjNumeralHead);
    gl::Memory* deepLB = deepOf(ea, middleLB);
    ((*(deepLB)).isPartOfRecursion) = true;
    deepLB->setExprKey("(in2[7,8,3])_induction_rec0_");

    ea.proofGridBuilder.prehandleAnchor(&ea.body);

    ASSERT_TRUE(axedHasX2(*deepLB));
    ASSERT_FALSE(knownAtMain(*deepLB, "(AnchorPeano[1,x2,3,4,5,6])"));
}

TEST(axed_anchor_exception, door_armed_on_set_only_recursion_lb) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory* middleLB = middleOf(ea, kConjPlainHead);
    ((*(middleLB)).isPartOfRecursion) = true;

    ea.proofGridBuilder.prehandleAnchor(&ea.body);
    deposit(ea, *middleLB, "(in[x2,1])");

    ASSERT_FALSE(knownAtMain(*middleLB, "(in[x2,1])"));
}

namespace {
    // The FTA anchor's (1)-typed slot values: 0, 1 and 2.
    const std::set<std::string> kFtaSlotValues = { "2", "6", "7" };

    // Premise chains under the FTA anchor whose keys cite slot value 7 (the
    // numeral 2), so prehandleAnchor's trace guard mints x7:
    // root -> (AnchorFTA[...]) -> (preorder[1,4,7,9]) -> (in2[9,10,3]).
    // kFtaFixedHead cites 7 only as nontrivialFactor's fixed lower bound;
    // kFtaValueHead cites it as a compared value of preorder.
    const char* kFtaFixedHead =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](preorder[1,4,7,9])(>[10](in2[9,10,3])(nontrivialFactor[1,4,5,7,10,9]))))";
    const char* kFtaValueHead =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](preorder[1,4,7,9])(>[10](in2[9,10,3])(preorder[1,4,7,10]))))";

    gl::Memory* ftaStepOf(gl::tests::ProverFixture& ea, const char* conj) {
        ea.proofGridBuilder.addTheoremToMemory(std::string(conj), ea.body, 0, false,
                              ea.globalDependencies);
        gl::Memory* anchorLB = ea.simpleMapStore.findChild(
            &ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        ASSERT_TRUE(anchorLB != nullptr);
        gl::Memory* middleLB =
            ea.simpleMapStore.findChild(anchorLB, "(preorder[1,4,7,9])");
        ASSERT_TRUE(middleLB != nullptr);
        gl::Memory* stepLB =
            ea.simpleMapStore.findChild(middleLB, "(in2[9,10,3])");
        ASSERT_TRUE(stepLB != nullptr);
        return stepLB;
    }

    bool axedHasX7(gl::Memory& lb) {
        return ((lb).intAxedVariables).contains(((lb).nameMap).encode("x7"));
    }
}

TEST(axed_anchor_exception, slot_value_counts_only_as_combinable_argument) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::ProofGridBuilder& grid = ea.proofGridBuilder;

    ASSERT_TRUE(grid.goalCitesSlotValueAsArgument("(preorder[1,4,7,9])", kFtaSlotValues));
    ASSERT_TRUE(grid.goalCitesSlotValueAsArgument("!(=[6,9])", kFtaSlotValues));
    ASSERT_FALSE(grid.goalCitesSlotValueAsArgument(
        "(nontrivialFactor[1,4,5,7,9,10])", kFtaSlotValues));
    ASSERT_FALSE(grid.goalCitesSlotValueAsArgument(
        "!(>[10](in[10,1])!(nontrivialFactor[1,4,5,7,9,10]))", kFtaSlotValues));
    ASSERT_FALSE(grid.goalCitesSlotValueAsArgument("(preorder[1,4,9,10])", kFtaSlotValues));
}

TEST(axed_anchor_exception, compiled_goal_traced_to_its_atoms) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    // Some x is a nontrivial factor of 9: 2 only as the fixed lower bound.
    const std::string fixed = ea.structuralCompiler.compileExpression(
        "!(>[10](in[10,1])!(nontrivialFactor[1,4,5,7,9,10]))");
    // Some x has x * 2 = 9: 2 as a factor, a combinable argument.
    const std::string value = ea.structuralCompiler.compileExpression(
        "!(>[10](in[10,1])!(in3[10,7,9,5]))");
    // Some x has 2 + x = 9 compiles to the configured preorder[1,4,7,9].
    const std::string configured = ea.structuralCompiler.compileExpression(
        "!(>[10](in[10,1])!(in3[7,10,9,4]))");

    ASSERT_TRUE(fixed.find("existence") != std::string::npos);
    ASSERT_TRUE(value.find(">[") == std::string::npos);
    ASSERT_TRUE(configured.find(">[") == std::string::npos);
    ASSERT_FALSE(ea.proofGridBuilder.goalCitesSlotValueAsArgument(fixed, kFtaSlotValues));
    ASSERT_TRUE(ea.proofGridBuilder.goalCitesSlotValueAsArgument(value, kFtaSlotValues));
    ASSERT_TRUE(ea.proofGridBuilder.goalCitesSlotValueAsArgument(configured, kFtaSlotValues));
}

TEST(axed_anchor_exception, fixed_parameter_numeral_root_stays_set_only) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    gl::Memory* stepLB = ftaStepOf(ea, kFtaFixedHead);
    ((*(stepLB)).isPartOfRecursion) = true;

    ea.proofGridBuilder.prehandleAnchor(&ea.body);

    ASSERT_TRUE(axedHasX7(*stepLB));
    ASSERT_FALSE(knownAtMain(*stepLB, "(AnchorFTA[1,2,3,4,5,6,x7,8])"));
}

TEST(axed_anchor_exception, value_numeral_root_holds_copied_anchor) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    gl::Memory* stepLB = ftaStepOf(ea, kFtaValueHead);
    ((*(stepLB)).isPartOfRecursion) = true;

    ea.proofGridBuilder.prehandleAnchor(&ea.body);

    ASSERT_TRUE(axedHasX7(*stepLB));
    ASSERT_TRUE(knownAtMain(*stepLB, "(AnchorFTA[1,2,3,4,5,6,x7,8])"));
}

namespace {
    bool axedHas(gl::Memory& lb, const char* name) {
        return ((lb).intAxedVariables).contains(((lb).nameMap).encode(name));
    }
}

// The replacement map copies an element-typed slot (i0 = 2, i1 = 6 on the
// Peano anchor) only when the trace cites its value; every element slot
// value is reported for the anchor-numeral test; an x-name is never copied
// again (D-665).
TEST(axed_anchor_exception, axed_anchor_replacements_copy_only_cited_element_slots) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    std::set<std::string> slotValues{ "stale" };

    const std::map<std::string, std::string> cited =
        ea.proofGridBuilder.axedAnchorReplacements(
            "(AnchorPeano[1,2,3,4,5,6])", { "2", "7", "3" }, slotValues);
    ASSERT_EQ(cited.size(), static_cast<size_t>(1));
    ASSERT_TRUE(cited.at("2") == "x2");
    ASSERT_TRUE(slotValues == (std::set<std::string>{ "2", "6" }));

    const std::map<std::string, std::string> none =
        ea.proofGridBuilder.axedAnchorReplacements(
            "(AnchorPeano[1,2,3,4,5,6])", { "7", "8" }, slotValues);
    ASSERT_TRUE(none.empty());

    const std::map<std::string, std::string> alreadyCopied =
        ea.proofGridBuilder.axedAnchorReplacements(
            "(AnchorPeano[1,x2,3,4,5,6])", { "x2" }, slotValues);
    ASSERT_TRUE(alreadyCopied.empty());
}

// Registration mints the axed names; the statement is written only on
// request and only once (D-665).
TEST(axed_anchor_exception, register_axed_anchor_mints_and_registers_on_request) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory* setOnly = innerOf(ea);
    ea.proofGridBuilder.registerAxedAnchor(
        *setOnly, "(AnchorPeano[1,2,3,4,5,6])", { { "2", "x2" } }, false);
    ASSERT_TRUE(axedHas(*setOnly, "x2"));
    ASSERT_FALSE(knownAtMain(*setOnly, "(AnchorPeano[1,x2,3,4,5,6])"));

    gl::Memory& block = ea.body;
    const std::size_t before = block.intEncodedStatements.size();
    ea.proofGridBuilder.registerAxedAnchor(
        block, "(AnchorPeano[1,2,3,4,5,6])", { { "2", "x2" }, { "6", "x6" } }, true);
    ea.proofGridBuilder.registerAxedAnchor(
        block, "(AnchorPeano[1,2,3,4,5,6])", { { "2", "x2" }, { "6", "x6" } }, true);
    ASSERT_TRUE(axedHas(block, "x2"));
    ASSERT_TRUE(axedHas(block, "x6"));
    ASSERT_TRUE(knownAtMain(block, "(AnchorPeano[1,x2,3,4,5,x6])"));
    ASSERT_EQ(block.intEncodedStatements.size(), before + 1);
}

TEST(axed_anchor_exception,
     collect_goal_assumption_args_unfolds_conjunction_implication_or_and_skips_existentials) {
    gl::tests::ProverFixture ea(std::string("FTA"));

    std::set<std::string> primeOut;
    ea.proofGridBuilder.collectGoalAssumptionArgs("(prime[1,4,5,6,7,9])", primeOut);
    ASSERT_TRUE(primeOut.count("6") == 1);
    ASSERT_TRUE(primeOut.count("7") == 0);
    ASSERT_TRUE(primeOut.count("2") == 0);

    std::set<std::string> preorderOut;
    ea.proofGridBuilder.collectGoalAssumptionArgs("(preorder[1,4,6,9])", preorderOut);
    ASSERT_TRUE(preorderOut.empty());

    const std::string compiledExistential =
        ea.structuralCompiler.compileExpression("!(>[10](in[10,1])!(in3[10,7,9,5]))");
    std::set<std::string> existOut;
    ea.proofGridBuilder.collectGoalAssumptionArgs(compiledExistential, existOut);
    ASSERT_TRUE(existOut.empty());

    std::set<std::string> atomicOrNegOut;
    ea.proofGridBuilder.collectGoalAssumptionArgs("(=[6,9])", atomicOrNegOut);
    ea.proofGridBuilder.collectGoalAssumptionArgs("!(prime[1,4,5,6,7,9])", atomicOrNegOut);
    ASSERT_TRUE(atomicOrNegOut.empty());

    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    compiled["orAliasTarget"] = gl::LogicalEntity(
        "or", {"(=[u_1,u_2])", "(preorder[u_1,u_2,7,9])"},
        "(orAliasTarget[u_1,u_2])", 2);
    compiled["andSingleAlias"] = gl::LogicalEntity(
        "and", {"(orAliasTarget[u_1,u_2])"},
        "(andSingleAlias[u_1,u_2])", 2);
    compiled["impInnerTest"] = gl::LogicalEntity(
        "implication", {"(preorder[1,4,u_1,u_2])", "(preorder[1,4,u_2,u_1])"},
        "(impInnerTest[u_1,u_2])", 2);
    compiled["impOuterTest"] = gl::LogicalEntity(
        "implication", {"(preorder[1,4,u_1,u_2])", "(impInnerTest[u_2,u_3])"},
        "(impOuterTest[u_1,u_2,u_3])", 3);

    std::set<std::string> orOut;
    ea.proofGridBuilder.collectGoalAssumptionArgs("(orAliasTarget[6,8])", orOut);
    ASSERT_EQ(orOut, (std::set<std::string>{"6", "8"}));
    ASSERT_EQ(orOut.count("7"), 0U);
    ASSERT_EQ(orOut.count("9"), 0U);

    std::set<std::string> aliasOut;
    ea.proofGridBuilder.collectGoalAssumptionArgs("(andSingleAlias[6,8])", aliasOut);
    ASSERT_EQ(aliasOut, (std::set<std::string>{"6", "8"}));
    ASSERT_EQ(aliasOut.count("7"), 0U);

    std::set<std::string> nestedImpOut;
    ea.proofGridBuilder.collectGoalAssumptionArgs("(impOuterTest[2,6,8])", nestedImpOut);
    ASSERT_EQ(nestedImpOut, (std::set<std::string>{"2", "6", "8"}));
}

TEST(axed_anchor_exception,
     prehandle_copies_goal_assumption_slots_without_touching_existentials_or_leaking_to_descendants) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const char* conjParent =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](in[9,1])(prime[1,4,5,6,7,9])))";
    const char* conjChild =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](in[9,1])(>[10](in[10,1])(preorder[1,4,6,9]))))";
    const char* conjRec =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](in[9,1])(>[11](in2[11,9,3])(=[9,9]))))";

    ea.proofGridBuilder.addTheoremToMemory(std::string(conjParent), ea.body, 0, false,
        ea.globalDependencies);
    ea.proofGridBuilder.addTheoremToMemory(std::string(conjChild), ea.body, 0, false,
        ea.globalDependencies);
    ea.proofGridBuilder.addTheoremToMemory(std::string(conjRec), ea.body, 0, false,
        ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* parentLB = ea.simpleMapStore.findChild(anchorLB, "(in[9,1])");
    ASSERT_TRUE(parentLB != nullptr);
    gl::Memory* mode0ChildLB = ea.simpleMapStore.findChild(parentLB, "(in[10,1])");
    ASSERT_TRUE(mode0ChildLB != nullptr);
    gl::Memory* mode1RecLB = ea.simpleMapStore.findChild(parentLB, "(in2[11,9,3])");
    ASSERT_TRUE(mode1RecLB != nullptr);
    mode1RecLB->isPartOfRecursion = true;

    ea.proofGridBuilder.prehandleAnchor(&ea.body);

    ASSERT_TRUE(knownAtMain(*parentLB, "(AnchorFTA[1,2,3,4,5,x6,7,8])"));
    ASSERT_TRUE(axedHas(*parentLB, "x6"));
    ASSERT_FALSE(axedHasX7(*parentLB));
    ASSERT_FALSE(axedHas(*parentLB, "x2"));

    ASSERT_FALSE(knownAtMain(*mode0ChildLB, "(AnchorFTA[1,2,3,4,5,x6,7,8])"));
    ASSERT_TRUE(axedHas(*mode0ChildLB, "x6"));

    ASSERT_FALSE(knownAtMain(*mode1RecLB, "(AnchorFTA[1,2,3,4,5,x6,7,8])"));
    ASSERT_TRUE(axedHas(*mode1RecLB, "x6"));
}
