/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for the output-collision and defined-set variable-copy
///        triggers: `gl::detectOutputCollisionCopyVar` with the
///        `(=[r,r_copy])` deposit at the second colliding premise LB, and
///        `gl::detectDefinedSetCopyVar` with the `(=[n,n_copy])` deposit at
///        the innermost premise LB, both in
///        `gl::tests::ProverFixture::addTheoremToMemory`.

#include "../memory.hpp"
#include <cstddef>
#include <fstream>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "logic_block_operations_fixture.hpp"

#include "../prover.hpp"

namespace {
    // Two same-operator products fusing their result binders into one
    // shared output name 9 — the multiplicative-cancellation premise
    // shape (a·c = r ∧ b·c = r).
    const std::vector<std::string> collisionChain = {
        "(AnchorPeano[1,2,3,4,5,6])",
        "(in3[8,7,9,5])",
        "(in3[10,7,9,5])",
    };
}

TEST(output_collision_copy, detect_positive) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    std::string copyVar;
    std::size_t firstIdx = 999;
    ASSERT_TRUE(gl::VariableCopyDetector::detectOutputCollisionCopyVar(
        collisionChain, gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar, firstIdx));
    ASSERT_TRUE(copyVar == std::string("9"));
    ASSERT_TRUE(firstIdx == 2u);
}

TEST(output_collision_copy, detect_deposit_index_is_second_colliding_premise) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    // The shared name 9 appears in an earlier premise and in the first
    // colliding premise; the deposit index is the SECOND colliding
    // premise — earlier carriers are shared chain prefixes and a deposit
    // there would mail the copy into foreign conjectures' subtrees.
    const std::vector<std::string> chain = {
        "(AnchorPeano[1,2,3,4,5,6])",
        "(preorder[1,4,9,7])",
        "(in3[8,7,9,5])",
        "(in3[10,7,9,5])",
    };
    std::string copyVar;
    std::size_t firstIdx = 999;
    ASSERT_TRUE(gl::VariableCopyDetector::detectOutputCollisionCopyVar(
        chain, gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar, firstIdx));
    ASSERT_TRUE(copyVar == std::string("9"));
    ASSERT_TRUE(firstIdx == 3u);
}

TEST(output_collision_copy, detect_negative_different_outputs) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string> chain = {
        "(in3[8,7,9,5])",
        "(in3[10,7,11,5])",
    };
    std::string copyVar;
    std::size_t firstIdx = 0;
    ASSERT_FALSE(gl::VariableCopyDetector::detectOutputCollisionCopyVar(
        chain, gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar, firstIdx));
}

TEST(output_collision_copy, detect_negative_non_io_arg_differs) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    // Same operator token, same output name, but the non-input/output
    // slot (the operator anchor: · vs +) differs.
    const std::vector<std::string> chain = {
        "(in3[8,7,9,5])",
        "(in3[10,7,9,4])",
    };
    std::string copyVar;
    std::size_t firstIdx = 0;
    ASSERT_FALSE(gl::VariableCopyDetector::detectOutputCollisionCopyVar(
        chain, gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar, firstIdx));
}

TEST(output_collision_copy, detect_negative_third_premise_shares_output) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    // Exactly-two gate: a third premise matching the signature suppresses.
    const std::vector<std::string> chain = {
        "(in3[8,7,9,5])",
        "(in3[10,7,9,5])",
        "(in3[11,7,9,5])",
    };
    std::string copyVar;
    std::size_t firstIdx = 0;
    ASSERT_FALSE(gl::VariableCopyDetector::detectOutputCollisionCopyVar(
        chain, gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar, firstIdx));
}

TEST(output_collision_copy, detect_negative_negated_premise) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string> chain = {
        "(in3[8,7,9,5])",
        "!(in3[10,7,9,5])",
    };
    std::string copyVar;
    std::size_t firstIdx = 0;
    ASSERT_FALSE(gl::VariableCopyDetector::detectOutputCollisionCopyVar(
        chain, gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar, firstIdx));
}

TEST(output_collision_copy, detect_negative_operator_without_output) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    // preorder has no output slot; sharing a name across its argument
    // lists is ordinary joint structure, never a collision.
    const std::vector<std::string> chain = {
        "(preorder[1,4,7,8])",
        "(preorder[1,4,9,8])",
    };
    std::string copyVar;
    std::size_t firstIdx = 0;
    ASSERT_FALSE(gl::VariableCopyDetector::detectOutputCollisionCopyVar(
        chain, gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar, firstIdx));
}

TEST(output_collision_copy, detect_negative_anchor_argument_output) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    // Shared output 2 is an anchor argument (the zero slot) — a theory
    // constant, never copied (the I-24 analogue guard). The shape is the
    // "no successor equals zero" family: s(a)=0 ∧ s(b)=0.
    const std::vector<std::string> chain = {
        "(AnchorPeano[1,2,3,4,5,6])",
        "(in2[7,2,3])",
        "(in2[8,2,3])",
    };
    std::string copyVar;
    std::size_t firstIdx = 0;
    ASSERT_FALSE(gl::VariableCopyDetector::detectOutputCollisionCopyVar(
        chain, gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar, firstIdx));
}

TEST(output_collision_copy, detect_negative_identical_premises) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string> chain = {
        "(in3[8,7,9,5])",
        "(in3[8,7,9,5])",
    };
    std::string copyVar;
    std::size_t firstIdx = 0;
    ASSERT_FALSE(gl::VariableCopyDetector::detectOutputCollisionCopyVar(
        chain, gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar, firstIdx));
}

TEST(output_collision_copy, deposit_at_second_colliding_premise_lb) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string conj =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[8,7,9,5])(>[10](in3[10,7,9,5])(=[8,10]))))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB =
        ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* firstPremiseLB =
        ea.simpleMapStore.findChild(anchorLB, "(in3[8,7,9,5])");
    ASSERT_TRUE(firstPremiseLB != nullptr);
    gl::Memory* secondPremiseLB =
        ea.simpleMapStore.findChild(firstPremiseLB, "(in3[10,7,9,5])");
    ASSERT_TRUE(secondPremiseLB != nullptr);

    // The copy equality is a known main-scope statement of the second
    // colliding premise LB.
    const gl::NameId copyId = ((*(secondPremiseLB)).nameMap).lookup("(=[9,9_copy])");
    ASSERT_NE(copyId, 0);
    const gl::StatementFlags* fl = ((*(secondPremiseLB)).intKnownStatements).find(
        gl::StatementKey{ copyId, gl::NameMap::MAIN_ID });
    ASSERT_TRUE(fl != nullptr);

    // Neither ancestor carries the axiom at load — the first colliding
    // premise is a chain prefix shared with foreign conjectures, and a
    // deposit there would mail the copy into their subtrees. Descendants
    // of the deposit LB receive it via mail.
    ASSERT_TRUE(((*(anchorLB)).nameMap).lookup("(=[9,9_copy])") == 0);
    ASSERT_TRUE(((*(firstPremiseLB)).nameMap).lookup("(=[9,9_copy])") == 0);
}

TEST(output_collision_copy, no_deposit_without_collision) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string conj =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[8,7,9,5])(>[10,11](in3[10,7,11,5])(=[9,11]))))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB =
        ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* productLB =
        ea.simpleMapStore.findChild(anchorLB, "(in3[8,7,9,5])");
    ASSERT_TRUE(productLB != nullptr);
    ASSERT_TRUE(((*(productLB)).nameMap).lookup("(=[9,9_copy])") == 0);
}

namespace {
    // I1: 2 <= n and D the divisor set of n above 2 imply that D has a
    // minimum; D is the head's only argument besides the anchor's, an input
    // of hasMinimum, and divisorSet defines it from the input n.
    const std::vector<std::string> definedSetChain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(preorder[1,4,7,9])",
        "(divisorSet[1,4,5,7,9,10])",
    };
    const std::string kI1Conjecture =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,7,9])"
        "(>[10](divisorSet[1,4,5,7,9,10])(hasMinimum[1,4,10]))))";
}

TEST(defined_set_copy, detect_positive) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    std::string copyVar;
    ASSERT_TRUE(gl::VariableCopyDetector::detectDefinedSetCopyVar(definedSetChain, "(hasMinimum[1,4,10])",
        gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar));
    ASSERT_TRUE(copyVar == std::string("9"));
}

TEST(defined_set_copy, detect_negative_set_not_an_input_of_the_head) {
    // subset declares no input: its set argument is no input slot.
    gl::tests::ProverFixture ea(std::string("FTA"));
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectDefinedSetCopyVar(definedSetChain, "(subset[10,1])",
        gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar));
    ASSERT_TRUE(copyVar.empty());
}

TEST(defined_set_copy, detect_negative_number_output) {
    // The product c of a*b = c is uniquely definable but a number, not a set.
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> chain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in3[9,10,11,5])",
    };
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectDefinedSetCopyVar(chain, "(preorder[1,4,6,11])",
        gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar));
}

TEST(defined_set_copy, detect_negative_head_over_two_sets) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectDefinedSetCopyVar(definedSetChain, "(subset[10,11])",
        gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar));
}

TEST(defined_set_copy, detect_negative_negated_defining_premise) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> chain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(preorder[1,4,7,9])",
        "!(divisorSet[1,4,5,7,9,10])",
    };
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectDefinedSetCopyVar(chain, "(hasMinimum[1,4,10])",
        gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions), copyVar));
}

TEST(defined_set_copy, deposit_at_innermost_lb) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.proofGridBuilder.addTheoremToMemory(kI1Conjecture, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* boundLB = ea.simpleMapStore.findChild(anchorLB, "(preorder[1,4,7,9])");
    ASSERT_TRUE(boundLB != nullptr);
    gl::Memory* setLB = ea.simpleMapStore.findChild(boundLB, "(divisorSet[1,4,5,7,9,10])");
    ASSERT_TRUE(setLB != nullptr);

    // The copy equality is a known main-scope statement of the innermost LB.
    const gl::NameId copyId = ((*(setLB)).nameMap).lookup("(=[9,9_copy])");
    ASSERT_NE(copyId, 0);
    const gl::StatementFlags* fl = ((*(setLB)).intKnownStatements).find(
        gl::StatementKey{ copyId, gl::NameMap::MAIN_ID });
    ASSERT_TRUE(fl != nullptr);
    // The premise LB above carries no copy axiom.
    ASSERT_TRUE(((*(boundLB)).nameMap).lookup("(=[9,9_copy])") == 0);
}

TEST(defined_set_copy, no_deposit_when_the_head_takes_no_input) {
    // "divisorSet is a subset of N": same defining premise, head without input.
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string conj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])"
        "(>[10](divisorSet[1,4,5,7,9,10])(subset[10,1]))))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* typingLB = ea.simpleMapStore.findChild(anchorLB, "(in[9,1])");
    ASSERT_TRUE(typingLB != nullptr);
    gl::Memory* setLB = ea.simpleMapStore.findChild(typingLB, "(divisorSet[1,4,5,7,9,10])");
    ASSERT_TRUE(setLB != nullptr);
    ASSERT_TRUE(((*(setLB)).nameMap).lookup("(=[9,9_copy])") == 0);
}

namespace {
    // A4's arithmetic: r·r = d and q·q = e hold r = 9 and q = 10 twice.
    const std::vector<std::string> squaresChain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in3[9,10,12,4])",
        "(in3[11,12,13,5])",
        "(in3[9,9,14,5])",
        "(in3[10,10,15,5])",
    };
    const std::string kSquaresConjecture =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,12](in3[9,10,12,4])"
        "(>[11,13](in3[11,12,13,5])(>[14](in3[9,9,14,5])(>[15](in3[10,10,15,5])"
        "(in3[13,15,14,4]))))))";
}

TEST(repeated_number_slot_copy, detect_each_repeated_variable_once_in_order) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    std::vector<std::string> extended = squaresChain;
    extended.push_back("(in3[9,9,16,4])");   // 9 again: still one copy
    const std::vector<std::string> copies = gl::VariableCopyDetector::repeatedNumberSlotCopyVariables(
        extended, "(in3[13,15,14,4])", gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions));
    ASSERT_EQ(copies.size(), std::size_t{2});
    ASSERT_EQ(copies[0], std::string("9"));
    ASSERT_EQ(copies[1], std::string("10"));
}

TEST(repeated_number_slot_copy, detect_a_repeat_in_the_head) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> chain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in3[9,10,11,4])",
    };
    const std::vector<std::string> copies = gl::VariableCopyDetector::repeatedNumberSlotCopyVariables(
        chain, "(in3[11,11,12,4])", gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions));
    ASSERT_EQ(copies.size(), std::size_t{1});
    ASSERT_EQ(copies[0], std::string("11"));
}

TEST(repeated_number_slot_copy, detect_negative_anchor_negation_equality_and_set_slots) {
    // 2 is the anchor's zero; a negated atom, an equality and a variable at a
    // number slot and a set slot (in[9,9]) are no repeats.
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> chain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in3[2,2,9,4])",
        "!(in3[10,10,11,5])",
        "(=[12,12])",
        "(in[9,9])",
        "(subset[13,13])",
    };
    ASSERT_TRUE(gl::VariableCopyDetector::repeatedNumberSlotCopyVariables(
        chain, "!(in3[14,14,15,4])", gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions)).empty());
}

TEST(repeated_number_slot_copy, deposit_at_innermost_lb) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.proofGridBuilder.addTheoremToMemory(kSquaresConjecture, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* block = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(block != nullptr);
    gl::Memory* above = nullptr;
    for (std::size_t i = 1; i < squaresChain.size(); ++i) {
        above = block;
        block = ea.simpleMapStore.findChild(block, squaresChain[i]);
        ASSERT_TRUE(block != nullptr);
    }
    for (const char* copy : { "(=[9,9_copy])", "(=[10,10_copy])" }) {
        const gl::NameId copyId = ((*(block)).nameMap).lookup(copy);
        ASSERT_NE(copyId, 0);
        ASSERT_TRUE(((*(block)).intKnownStatements).find(
            gl::StatementKey{ copyId, gl::NameMap::MAIN_ID }) != nullptr);
        // The premise LB above carries no copy axiom.
        ASSERT_TRUE(((*(above)).nameMap).lookup(copy) == 0);
    }
}

// The ninth trigger: an anchor constant that one atom holds at a fixed
// element slot and at an element slot gets a copy
// (D-776).
TEST(fixed_constant_copy, detect_only_the_constant_at_both_kinds_of_slot) {
    // prime(2): prime's fixed slots hold 1 = 6 and 2 = 7, its element slot 7;
    // 6 stands at a fixed slot only.
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> chain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(prime[1,4,5,6,7,7])",
    };
    const std::vector<std::string> copies = gl::VariableCopyDetector::fixedConstantCopyVariables(
        chain, "(in[7,1])", gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions));
    ASSERT_EQ(copies.size(), std::size_t{1});
    ASSERT_EQ(copies[0], std::string("7"));
}

TEST(fixed_constant_copy, detect_a_trigger_in_the_head) {
    // The fold up to 0: fold's fixed slot and its upper bound both hold 0 = 2.
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> chain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in[9,1])",
    };
    const std::vector<std::string> copies = gl::VariableCopyDetector::fixedConstantCopyVariables(
        chain, "(fold[1,3,4,5,10,2,2,11])", gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions));
    ASSERT_EQ(copies.size(), std::size_t{1});
    ASSERT_EQ(copies[0], std::string("2"));
}

TEST(fixed_constant_copy, each_element_slot_occurrence_gets_its_own_name) {
    // The fold up to 0 is 0: fold holds 0 = 2 at its fixed slot and at both
    // element slots (the upper bound and the value), so the first element slot
    // gets 2 (deposit (=[2,2_copy])) and the second 2_copy (deposit
    // (=[2_copy,2_copy_copy])); ENT2's E6 head 0^n = 0 has the same pattern
    // at power's base and result (D-877).
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> chain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in[9,1])",
    };
    const std::vector<std::string> copies = gl::VariableCopyDetector::fixedConstantCopyVariables(
        chain, "(fold[1,3,4,5,10,2,2,2])", gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions));
    ASSERT_EQ(copies.size(), std::size_t{2});
    ASSERT_EQ(copies[0], std::string("2"));
    ASSERT_EQ(copies[1], std::string("2_copy"));
}

TEST(fixed_constant_copy, detect_negative_variable_negation_unfixed_and_equality) {
    // A theorem variable at the element slot, a negated atom, the anchor's 1 at
    // an element slot of an atom that fixes nothing, a fixed constant at its
    // fixed slot only, an equality and a negated head: no trigger.
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> chain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(prime[1,4,5,6,7,9])",
        "!(fold[1,3,4,5,10,2,2,11])",
        "(in3[6,9,12,5])",
        "(interval[1,4,2,9,13])",
        "(=[2,6])",
    };
    ASSERT_TRUE(gl::VariableCopyDetector::fixedConstantCopyVariables(
        chain, "!(prime[1,4,5,6,7,7])", gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions)).empty());
}

TEST(fixed_constant_copy, deposit_at_innermost_lb) {
    // ENT2's FU0: the fold up to 0 is the value at 0.
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string conj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](fold[1,3,4,5,9,2,2,10])"
        "(>[11](in2[2,11,9])(=[10,11]))))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* foldLB = ea.simpleMapStore.findChild(anchorLB, "(fold[1,3,4,5,9,2,2,10])");
    ASSERT_TRUE(foldLB != nullptr);
    gl::Memory* valueLB = ea.simpleMapStore.findChild(foldLB, "(in2[2,11,9])");
    ASSERT_TRUE(valueLB != nullptr);
    const gl::NameId copyId = ((*(valueLB)).nameMap).lookup("(=[2,2_copy])");
    ASSERT_NE(copyId, 0);
    ASSERT_TRUE(((*(valueLB)).intKnownStatements).find(
        gl::StatementKey{ copyId, gl::NameMap::MAIN_ID }) != nullptr);
    // The premise LB above carries no copy axiom.
    ASSERT_TRUE(((*(foldLB)).nameMap).lookup("(=[2,2_copy])") == 0);
}

// The first name of a fixed constant that one atom holds at two element slots
// lives at the innermost premise LB; the further name only in the
// conjecture's induction step block, so a conjecture sharing the premise LB
// does not receive it (D-878).
TEST(fixed_constant_copy, further_occurrence_names_go_to_the_step_blocks) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    const std::string conj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])"
        "(>[10](fold[1,3,4,5,10,2,2,2])(preorder[1,4,2,9]))))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* typingLB = ea.simpleMapStore.findChild(anchorLB, "(in[9,1])");
    ASSERT_TRUE(typingLB != nullptr);
    gl::Memory* foldLB = ea.simpleMapStore.findChild(typingLB, "(fold[1,3,4,5,10,2,2,2])");
    ASSERT_TRUE(foldLB != nullptr);
    gl::Memory* stepLB = ea.simpleMapStore.findChild(foldLB, "(in2[rec0,9,3])");
    ASSERT_TRUE(stepLB != nullptr);
    const auto knownAtMain = [](gl::Memory& block, const char* text) {
        const gl::NameId id = block.nameMap.lookup(text);
        return id != 0 && block.intKnownStatements.find(gl::StatementKey{ id, gl::NameMap::MAIN_ID }) != nullptr;
    };
    ASSERT_TRUE(knownAtMain(*foldLB, "(=[2,2_copy])"));
    ASSERT_FALSE(knownAtMain(*foldLB, "(=[2_copy,2_copy_copy])"));
    ASSERT_TRUE(knownAtMain(*stepLB, "(=[2_copy,2_copy_copy])"));
}

// `fixedConstantCopyVariablesBySource` partitions D-776 copy names into
// premise-triggered and head-only disjoint vectors, preserving order and
// `_copy` per-occurrence suffixes (D-1204).
TEST(fixed_constant_copy, by_source_separates_premise_and_head_only_copies) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const ce::CoreExpressionMap& coreMap = gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions);

    // Premise-only: prime holds 2 = 7 at fixed and element slots.
    {
        const std::vector<std::string> chain = {
            "(AnchorFTA[1,2,3,4,5,6,7,8])",
            "(prime[1,4,5,6,7,7])",
        };
        const auto bySource = gl::VariableCopyDetector::fixedConstantCopyVariablesBySource(
            chain, "(in[7,1])", coreMap);
        ASSERT_TRUE(bySource.premise == std::vector<std::string>({ "7" }));
        ASSERT_TRUE(bySource.headOnly.empty());
    }

    // Head-only multi-occurrence (E6 shape: 0^n = 0 holds 0 = 2 twice in head).
    {
        const std::vector<std::string> chain = {
            "(AnchorFTA[1,2,3,4,5,6,7,8])",
            "(preorder[1,4,6,9])",
        };
        const auto bySource = gl::VariableCopyDetector::fixedConstantCopyVariablesBySource(
            chain, "(fold[1,3,4,5,10,2,2,2])", coreMap);
        ASSERT_TRUE(bySource.premise.empty());
        ASSERT_TRUE(bySource.headOnly == std::vector<std::string>({ "2", "2_copy" }));
    }

    // Overlap: premise triggers "2", head triggers "2" and "2_copy"; only
    // "2_copy" is head-only.
    {
        const std::vector<std::string> chain = {
            "(AnchorFTA[1,2,3,4,5,6,7,8])",
            "(fold[1,3,4,5,10,2,2,9])",
        };
        const auto bySource = gl::VariableCopyDetector::fixedConstantCopyVariablesBySource(
            chain, "(fold[1,3,4,5,10,2,2,2])", coreMap);
        ASSERT_TRUE(bySource.premise == std::vector<std::string>({ "2" }));
        ASSERT_TRUE(bySource.headOnly == std::vector<std::string>({ "2_copy" }));
        const auto combined = gl::VariableCopyDetector::fixedConstantCopyVariables(
            chain, "(fold[1,3,4,5,10,2,2,2])", coreMap);
        ASSERT_TRUE(combined == std::vector<std::string>({ "2", "2_copy" }));
    }

    // Negative: no trigger anywhere.
    {
        const std::vector<std::string> chain = {
            "(AnchorFTA[1,2,3,4,5,6,7,8])",
            "(in[9,1])",
        };
        const auto bySource = gl::VariableCopyDetector::fixedConstantCopyVariablesBySource(
            chain, "(preorder[1,4,6,9])", coreMap);
        ASSERT_TRUE(bySource.premise.empty());
        ASSERT_TRUE(bySource.headOnly.empty());
    }
}

// Passing `compiled` lets `fixedConstantCopyVariablesBySource` and
// `fixedConstantCopyVariables` iteratively unfold positive flat `and`
// definitions (including nested conjunctions) to detect D-776 anchor constants
// hidden inside conjuncts, while ignoring negated conjunctions, non-`and`
// definitions, and conjunctions without collisions
// (D-1226).
TEST(fixed_constant_copy, conjunction_unfolding_detects_nested_fixed_constant_copy) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const ce::CoreExpressionMap& coreMap = gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions);
    gl::CompiledExpressionMap compiled;

    // Inner `and` wraps `prime[u_1,u_4,u_5,u_6,u_7,u_7]` (fixed-slot `u_7` collides
    // with element-slot `u_7` when instantiated with anchor constant `7`).
    gl::LogicalEntity inner;
    inner.category = "and";
    inner.signature = "(innerConj[u_1,u_2,u_3,u_4,u_5])";
    inner.elements = { "(prime[u_1,u_2,u_3,u_4,u_5,u_5])", "(in[u_5,u_1])" };
    compiled["innerConj"] = inner;

    gl::LogicalEntity outer;
    outer.category = "and";
    outer.signature = "(outerConj[u_1,u_2,u_3,u_4,u_5])";
    outer.elements = { "(innerConj[u_1,u_2,u_3,u_4,u_5])", "(in[u_4,u_1])" };
    compiled["outerConj"] = outer;

    gl::LogicalEntity nonAnd;
    nonAnd.category = "existence";
    nonAnd.signature = "(existsWrap[u_1,u_2,u_3,u_4,u_5])";
    nonAnd.elements = { "(prime[u_1,u_2,u_3,u_4,u_5,u_5])" };
    compiled["existsWrap"] = nonAnd;

    gl::LogicalEntity cleanConj;
    cleanConj.category = "and";
    cleanConj.signature = "(cleanConj[u_1,u_2])";
    cleanConj.elements = { "(in[u_2,u_1])" };
    compiled["cleanConj"] = cleanConj;

    // 1. Without `compiled`, surface conjunction premise yields nothing.
    const std::vector<std::string> premChain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(outerConj[1,4,5,6,7])",
    };
    const auto surfaceOnly = gl::VariableCopyDetector::fixedConstantCopyVariablesBySource(
        premChain, "(in[7,1])", coreMap);
    ASSERT_TRUE(surfaceOnly.premise.empty());
    ASSERT_TRUE(surfaceOnly.headOnly.empty());

    // 2. With `&compiled`, 2-level nested conjunction premise detects `7` in `premise`.
    const auto unfoldedPrem = gl::VariableCopyDetector::fixedConstantCopyVariablesBySource(
        premChain, "(in[7,1])", coreMap, &compiled);
    ASSERT_TRUE(unfoldedPrem.premise == std::vector<std::string>({ "7" }));
    ASSERT_TRUE(unfoldedPrem.headOnly.empty());
    ASSERT_TRUE(gl::VariableCopyDetector::fixedConstantCopyVariables(
        premChain, "(in[7,1])", coreMap, &compiled) == std::vector<std::string>({ "7" }));

    // 3. Head conjunction detects `2` and `2_copy` via nested fold in `headOnly`.
    gl::LogicalEntity headConj;
    headConj.category = "and";
    headConj.signature = "(headFoldConj[u_1,u_2,u_3,u_4,u_5,u_6])";
    headConj.elements = { "(fold[u_1,u_2,u_3,u_4,u_5,u_6,u_6,u_6])" };
    compiled["headFoldConj"] = headConj;
    const std::vector<std::string> headChain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in[9,1])",
    };
    const auto unfoldedHead = gl::VariableCopyDetector::fixedConstantCopyVariablesBySource(
        headChain, "(headFoldConj[1,3,4,5,10,2])", coreMap, &compiled);
    ASSERT_TRUE(unfoldedHead.premise.empty());
    ASSERT_TRUE(unfoldedHead.headOnly == std::vector<std::string>({ "2", "2_copy" }));

    // 4. Negated conjunction premise, non-`and` entity, and clean conjunction return empty.
    const std::vector<std::string> negChain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "!(outerConj[1,4,5,6,7])",
    };
    ASSERT_TRUE(gl::VariableCopyDetector::fixedConstantCopyVariables(
        negChain, "(in[7,1])", coreMap, &compiled).empty());
    const std::vector<std::string> existsChain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(existsWrap[1,4,5,6,7])",
    };
    ASSERT_TRUE(gl::VariableCopyDetector::fixedConstantCopyVariables(
        existsChain, "(in[7,1])", coreMap, &compiled).empty());
    const std::vector<std::string> cleanChain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(cleanConj[1,7])",
    };
    ASSERT_TRUE(gl::VariableCopyDetector::fixedConstantCopyVariables(
        cleanChain, "(in[7,1])", coreMap, &compiled).empty());
}

// A leaf premise block keeps its head-only first names locally; its private
// children inherit them through mail rather than receiving duplicate local
// seeds (D-1204).
TEST(fixed_constant_copy, head_only_copy_stays_on_leaf_premise_lb) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    ea.parameters.try_contradiction_negated_head = true;
    const std::string conj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](sequence[1,4,2,9,10])"
        "(fold[1,3,4,5,10,2,2,2])))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* seqLB = ea.simpleMapStore.findChild(anchorLB, "(sequence[1,4,2,9,10])");
    ASSERT_TRUE(seqLB != nullptr);
    gl::Memory* stepLB = ea.simpleMapStore.findChild(seqLB, "(in2[rec0,9,3])");
    gl::Memory* zeroLB = ea.simpleMapStore.findChild(seqLB, "(=[s(rec0),2])");
    gl::Memory* contraLB = ea.simpleMapStore.findChild(seqLB, "__contradiction__!(fold[1,3,4,5,10,2,2,2])");
    ASSERT_TRUE(stepLB != nullptr && zeroLB != nullptr && contraLB != nullptr);

    const auto knownAtMain = [](gl::Memory& block, const char* text) {
        const gl::NameId id = block.nameMap.lookup(text);
        return id != 0 && block.intKnownStatements.find(gl::StatementKey{ id, gl::NameMap::MAIN_ID }) != nullptr;
    };
    ASSERT_FALSE(ea.proofGridBuilder.premiseBlockIsShared(seqLB));
    ASSERT_FALSE(seqLB->sharedPremiseBlock);
    ASSERT_TRUE(knownAtMain(*seqLB, "(=[2,2_copy])"));
    ASSERT_FALSE(knownAtMain(*seqLB, "(=[2_copy,2_copy_copy])"));
    // `stepLB` and `zeroLB` are private children whose own status-2 goal seeding
    // does not suppress anchor-constant copies (suppression applies only
    // on `sharedPremiseBlock` at `main`).
    ASSERT_TRUE(knownAtMain(*stepLB, "(=[2_copy,2_copy_copy])"));
    ASSERT_FALSE(knownAtMain(*contraLB, "(=[2,2_copy])"));
}

// Head-only first names stay off shared premise blocks (those with at least one
// directProofBlock child) and are seeded into the conjecture's own step, zero,
// and negated-head contradiction blocks instead; join batches deposit nothing
// (D-863, D-1204).
TEST(fixed_constant_copy, head_only_copy_scoped_off_shared_premise_lb) {
    const auto knownAtMain = [](gl::Memory& block, const char* text) {
        const gl::NameId id = block.nameMap.lookup(text);
        return id != 0 && block.intKnownStatements.find(gl::StatementKey{ id, gl::NameMap::MAIN_ID }) != nullptr;
    };
    const std::string multiShape =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](sequence[1,4,2,9,10])"
        "(fold[1,3,4,5,10,2,2,2])))";
    const std::string multiDesc =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](sequence[1,4,2,9,10])"
        "(>[11](in[11,1])(preorder[1,4,2,11]))))";
    const std::string singleShape =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,6,9])"
        "(prime[1,4,5,6,7,7])))";
    const std::string singleDesc =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,6,9])"
        "(>[10](in[10,1])(preorder[1,4,2,10]))))";

    // Hash mode: head-only copies stay off shared premise blocks and live in
    // each conjecture's own private child blocks.
    {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.weak_induction = true;
        ea.parameters.strong_induction = false;
        ea.parameters.try_contradiction_negated_head = true;
        ea.proofGridBuilder.addTheoremsToMemory(
            { multiShape, multiDesc, singleShape, singleDesc }, ea.body, 0, ea.globalDependencies);

        gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        ASSERT_TRUE(anchorLB != nullptr);

        // Multi-occurrence head-only copy at shared premise block (sequence[1,4,2,9,10]).
        gl::Memory* seqLB = ea.simpleMapStore.findChild(anchorLB, "(sequence[1,4,2,9,10])");
        ASSERT_TRUE(seqLB != nullptr);
        gl::Memory* seqDescLB = ea.simpleMapStore.findChild(seqLB, "(in[11,1])");
        ASSERT_TRUE(seqDescLB != nullptr);
        gl::Memory* mStepLB = ea.simpleMapStore.findChild(seqLB, "(in2[rec0,9,3])");
        gl::Memory* mZeroLB = ea.simpleMapStore.findChild(seqLB, "(=[s(rec0),2])");
        gl::Memory* mContraLB =
            ea.simpleMapStore.findChild(seqLB, "__contradiction__!(fold[1,3,4,5,10,2,2,2])");
        ASSERT_TRUE(mStepLB != nullptr && mZeroLB != nullptr && mContraLB != nullptr);

        ASSERT_TRUE(ea.proofGridBuilder.premiseBlockIsShared(seqLB));
        ASSERT_FALSE(ea.proofGridBuilder.premiseBlockIsShared(seqDescLB));
        ASSERT_TRUE(seqLB->sharedPremiseBlock);
        ASSERT_FALSE(seqDescLB->sharedPremiseBlock);
        ASSERT_FALSE(knownAtMain(*seqLB, "(=[2,2_copy])"));
        ASSERT_FALSE(knownAtMain(*seqLB, "(=[2_copy,2_copy_copy])"));
        ASSERT_FALSE(knownAtMain(*seqDescLB, "(=[2,2_copy])"));
        ASSERT_FALSE(knownAtMain(*seqDescLB, "(=[2_copy,2_copy_copy])"));
        ASSERT_TRUE(knownAtMain(*mStepLB, "(=[2,2_copy])"));
        ASSERT_TRUE(knownAtMain(*mStepLB, "(=[2_copy,2_copy_copy])"));
        ASSERT_TRUE(knownAtMain(*mZeroLB, "(=[2,2_copy])"));
        ASSERT_FALSE(knownAtMain(*mZeroLB, "(=[2_copy,2_copy_copy])"));
        ASSERT_TRUE(knownAtMain(*mContraLB, "(=[2,2_copy])"));
        ASSERT_FALSE(knownAtMain(*mContraLB, "(=[2_copy,2_copy_copy])"));

        // Single-occurrence head-only copy at shared premise block (preorder[1,4,6,9]).
        gl::Memory* preorderLB = ea.simpleMapStore.findChild(anchorLB, "(preorder[1,4,6,9])");
        ASSERT_TRUE(preorderLB != nullptr);
        gl::Memory* preorderDescLB = ea.simpleMapStore.findChild(preorderLB, "(in[10,1])");
        ASSERT_TRUE(preorderDescLB != nullptr);
        gl::Memory* sStepLB = ea.simpleMapStore.findChild(preorderLB, "(in2[rec0,9,3])");
        gl::Memory* sZeroLB = ea.simpleMapStore.findChild(preorderLB, "(=[s(rec0),2])");
        gl::Memory* sContraLB =
            ea.simpleMapStore.findChild(preorderLB, "__contradiction__!(prime[1,4,5,6,7,7])");
        ASSERT_TRUE(sStepLB != nullptr && sZeroLB != nullptr && sContraLB != nullptr);

        ASSERT_TRUE(ea.proofGridBuilder.premiseBlockIsShared(preorderLB));
        ASSERT_FALSE(ea.proofGridBuilder.premiseBlockIsShared(preorderDescLB));
        ASSERT_TRUE(preorderLB->sharedPremiseBlock);
        ASSERT_FALSE(preorderDescLB->sharedPremiseBlock);
        ASSERT_FALSE(knownAtMain(*preorderLB, "(=[7,7_copy])"));
        ASSERT_FALSE(knownAtMain(*preorderDescLB, "(=[7,7_copy])"));
        ASSERT_TRUE(knownAtMain(*sStepLB, "(=[7,7_copy])"));
        ASSERT_TRUE(knownAtMain(*sZeroLB, "(=[7,7_copy])"));
        ASSERT_TRUE(knownAtMain(*sContraLB, "(=[7,7_copy])"));
    }

    // Join mode: no copy axioms deposited anywhere (D-863).
    {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.inference_engine = gl::InferenceEngine::join;
        ea.parameters.weak_induction = true;
        ea.parameters.strong_induction = false;
        ea.parameters.try_contradiction_negated_head = true;
        ea.proofGridBuilder.addTheoremsToMemory({ multiShape, multiDesc }, ea.body, 0, ea.globalDependencies);

        gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        gl::Memory* seqLB = ea.simpleMapStore.findChild(anchorLB, "(sequence[1,4,2,9,10])");
        gl::Memory* mStepLB = ea.simpleMapStore.findChild(seqLB, "(in2[rec0,9,3])");
        gl::Memory* mZeroLB = ea.simpleMapStore.findChild(seqLB, "(=[s(rec0),2])");
        gl::Memory* mContraLB =
            ea.simpleMapStore.findChild(seqLB, "__contradiction__!(fold[1,3,4,5,10,2,2,2])");
        ASSERT_TRUE(seqLB != nullptr && mStepLB != nullptr && mZeroLB != nullptr && mContraLB != nullptr);
        ASSERT_FALSE(knownAtMain(*seqLB, "(=[2,2_copy])"));
        ASSERT_FALSE(knownAtMain(*mStepLB, "(=[2,2_copy])"));
        ASSERT_FALSE(knownAtMain(*mStepLB, "(=[2_copy,2_copy_copy])"));
        ASSERT_FALSE(knownAtMain(*mZeroLB, "(=[2,2_copy])"));
        ASSERT_FALSE(knownAtMain(*mContraLB, "(=[2,2_copy])"));
    }
}

// A premise-triggered D-776 first name stays on a shared premise block because
// every descendant inherits that premise (D-1204).
TEST(fixed_constant_copy, premise_triggered_copy_stays_on_shared_premise_lb) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string premConj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](prime[1,4,5,6,7,7])"
        "(preorder[1,4,6,9])))";
    const std::string premDesc =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](prime[1,4,5,6,7,7])"
        "(>[10](in[10,1])(preorder[1,4,2,10]))))";
    ea.proofGridBuilder.addTheoremsToMemory({ premConj, premDesc }, ea.body, 0, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    gl::Memory* primeLB = ea.simpleMapStore.findChild(anchorLB, "(prime[1,4,5,6,7,7])");
    ASSERT_TRUE(primeLB != nullptr);
    ASSERT_TRUE(ea.proofGridBuilder.premiseBlockIsShared(primeLB));
    const gl::NameId copyId = primeLB->nameMap.lookup("(=[7,7_copy])");
    ASSERT_NE(copyId, 0);
    ASSERT_TRUE(primeLB->intKnownStatements.find(
        gl::StatementKey{ copyId, gl::NameMap::MAIN_ID }) != nullptr);
}

// `isBlockAnchorArgument` and `suppressSharedPremiseMainAnchorCopy`
// keep anchor-constant copies off
// `sharedPremiseBlock` at `main`, while allowing deposits at non-`main` scopes
// and on leaf blocks (D-1204).
TEST(fixed_constant_copy, shared_premise_anchor_copy_helpers_and_hypo_suppression) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    ea.parameters.try_contradiction_negated_head = true;
    const std::string multiShape =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](sequence[1,4,2,9,10])"
        "(fold[1,3,4,5,10,2,2,2])))";
    const std::string multiDesc =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](sequence[1,4,2,9,10])"
        "(>[11](in[11,1])(preorder[1,4,2,11]))))";
    ea.proofGridBuilder.addTheoremsToMemory({ multiShape, multiDesc }, ea.body, 0, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* seqLB = ea.simpleMapStore.findChild(anchorLB, "(sequence[1,4,2,9,10])");
    ASSERT_TRUE(seqLB != nullptr);
    gl::Memory* seqDescLB = ea.simpleMapStore.findChild(seqLB, "(in[11,1])");
    ASSERT_TRUE(seqDescLB != nullptr);
    ASSERT_TRUE(seqLB->sharedPremiseBlock);
    ASSERT_FALSE(seqDescLB->sharedPremiseBlock);

    ASSERT_TRUE(gl::isBlockAnchorArgument(*anchorLB, gl::StrSpan("2", 1)));
    ASSERT_TRUE(gl::isBlockAnchorArgument(*seqLB, gl::StrSpan("2", 1)));
    ASSERT_TRUE(gl::isBlockAnchorArgument(*seqLB, gl::StrSpan("7", 1)));
    ASSERT_TRUE(gl::isBlockAnchorArgument(*seqLB, gl::StrSpan("u_2", 3)));
    ASSERT_FALSE(gl::isBlockAnchorArgument(*seqLB, gl::StrSpan("9", 1)));
    ASSERT_FALSE(gl::isBlockAnchorArgument(ea.body, gl::StrSpan("2", 1)));

    ASSERT_TRUE(gl::suppressSharedPremiseMainAnchorCopy(
        *seqLB, gl::StrSpan("main", 4), gl::StrSpan("2", 1)));
    ASSERT_TRUE(gl::suppressSharedPremiseMainAnchorCopy(
        *seqLB, gl::StrSpan("main", 4), gl::StrSpan("u_2", 3)));
    ASSERT_FALSE(gl::suppressSharedPremiseMainAnchorCopy(
        *seqDescLB, gl::StrSpan("main", 4), gl::StrSpan("2", 1)));
    ASSERT_FALSE(gl::suppressSharedPremiseMainAnchorCopy(
        *seqLB, gl::StrSpan("main_boundary_case", 18), gl::StrSpan("2", 1)));
    ASSERT_FALSE(gl::suppressSharedPremiseMainAnchorCopy(
        *seqLB, gl::StrSpan("main", 4), gl::StrSpan("9", 1)));
}

// Reusing an existing contradiction child block across complementary
// conjectures still records head-only first names regardless of registration
// order (D-1204).
TEST(fixed_constant_copy, contradiction_reuse_seeds_head_only_copy_in_either_order) {
    const std::string negPrime =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,6,9])"
        "!(prime[1,4,5,6,7,7])))";
    const std::string posPrime =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,6,9])"
        "(prime[1,4,5,6,7,7])))";
    const std::string desc =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,6,9])"
        "(>[10](in[10,1])(preorder[1,4,2,10]))))";
    const auto knownAtMain = [](gl::Memory& block, const char* text) {
        const gl::NameId id = block.nameMap.lookup(text);
        return id != 0 && block.intKnownStatements.find(gl::StatementKey{ id, gl::NameMap::MAIN_ID }) != nullptr;
    };
    for (bool negFirst : { true, false }) {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.try_contradiction = true;
        ea.parameters.try_contradiction_negated_head = true;
        const std::vector<std::string> batch = negFirst
            ? std::vector<std::string>{ negPrime, posPrime, desc }
            : std::vector<std::string>{ posPrime, negPrime, desc };
        ea.proofGridBuilder.addTheoremsToMemory(batch, ea.body, 0, ea.globalDependencies);

        gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        ASSERT_TRUE(anchorLB != nullptr);
        gl::Memory* preorderLB = ea.simpleMapStore.findChild(anchorLB, "(preorder[1,4,6,9])");
        ASSERT_TRUE(preorderLB != nullptr);
        ASSERT_TRUE(preorderLB->sharedPremiseBlock);
        gl::Memory* contraLB =
            ea.simpleMapStore.findChild(preorderLB, "__contradiction__(prime[1,4,5,6,7,7])");
        ASSERT_TRUE(contraLB != nullptr);
        ASSERT_FALSE(knownAtMain(*preorderLB, "(=[7,7_copy])"));
        ASSERT_TRUE(knownAtMain(*contraLB, "(=[7,7_copy])"));
    }
}

namespace {
    // D1: v in N and 1 <= m imply that v mod m exists; the typing premise
    // v in N sits directly below the anchor.
    const std::vector<std::string> numberTypingChain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in[9,1])",
        "(preorder[1,4,6,10])",
    };
    // F1: v in N and V = {(0, v)} imply that V is a sequence over [0, 0];
    // its typing premise is shared with D1, F2 and every lemma about v.
    const std::string kF1Conjecture =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])"
        "(>[10](EnumerationRelationSet1[2,9,10])(sequence[1,4,2,2,10]))))";
}

TEST(number_typing_copy, detect_positive) {
    std::string copyVar;
    ASSERT_TRUE(gl::VariableCopyDetector::detectNumberTypingCopyVar(numberTypingChain, copyVar));
    ASSERT_TRUE(copyVar == std::string("9"));
}

TEST(number_typing_copy, detect_positive_typing_alone) {
    // C1: v in N implies 1 | v; the typing premise is the goal block.
    const std::vector<std::string> chain = { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in[9,1])" };
    std::string copyVar;
    ASSERT_TRUE(gl::VariableCopyDetector::detectNumberTypingCopyVar(chain, copyVar));
    ASSERT_TRUE(copyVar == std::string("9"));
}

TEST(number_typing_copy, detect_negative_typing_below_another_premise) {
    const std::vector<std::string> chain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(preorder[1,4,6,9])",
        "(in[10,1])",
    };
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectNumberTypingCopyVar(chain, copyVar));
    ASSERT_TRUE(copyVar.empty());
}

TEST(number_typing_copy, detect_negative_member_of_another_set) {
    const std::vector<std::string> chain = { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in[9,8])" };
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectNumberTypingCopyVar(chain, copyVar));
    ASSERT_TRUE(copyVar.empty());
}

TEST(number_typing_copy, detect_negative_negated_typing) {
    const std::vector<std::string> chain = { "(AnchorFTA[1,2,3,4,5,6,7,8])", "!(in[9,1])" };
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectNumberTypingCopyVar(chain, copyVar));
    ASSERT_TRUE(copyVar.empty());
}

TEST(number_typing_copy, detect_negative_anchor_number) {
    // 0 in N: 0 is the anchor's own constant.
    const std::vector<std::string> chain = { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in[2,1])" };
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectNumberTypingCopyVar(chain, copyVar));
    ASSERT_TRUE(copyVar.empty());
}

TEST(number_typing_copy, detect_negative_anchor_only) {
    const std::vector<std::string> chain = { "(AnchorFTA[1,2,3,4,5,6,7,8])" };
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectNumberTypingCopyVar(chain, copyVar));
    ASSERT_TRUE(copyVar.empty());
}

TEST(number_typing_copy, deposit_at_the_typing_lb) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.proofGridBuilder.addTheoremToMemory(kF1Conjecture, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* typingLB = ea.simpleMapStore.findChild(anchorLB, "(in[9,1])");
    ASSERT_TRUE(typingLB != nullptr);

    // The copy equality is a known main-scope statement of the typing LB;
    // the lemmas below it receive it by mail.
    const gl::NameId copyId = ((*(typingLB)).nameMap).lookup("(=[9,9_copy])");
    ASSERT_NE(copyId, 0);
    const gl::StatementFlags* fl = ((*(typingLB)).intKnownStatements).find(
        gl::StatementKey{ copyId, gl::NameMap::MAIN_ID });
    ASSERT_TRUE(fl != nullptr);
    // The anchor LB, shared by every conjecture, carries no copy axiom.
    ASSERT_TRUE(((*(anchorLB)).nameMap).lookup("(=[9,9_copy])") == 0);
}

TEST(number_typing_copy, no_deposit_without_a_typing_premise) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string conj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](preorder[1,4,9,10])"
        "(>[11](preorder[1,4,10,11])(preorder[1,4,9,11]))))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* firstLB = ea.simpleMapStore.findChild(anchorLB, "(preorder[1,4,9,10])");
    ASSERT_TRUE(firstLB != nullptr);
    ASSERT_TRUE(((*(firstLB)).nameMap).lookup("(=[9,9_copy])") == 0);
}

namespace {
    // Rung 1.8's chain: two induction variables typed in N.
    const std::vector<std::string> twoNumbersChain = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in[9,1])",
        "(in[10,1])",
    };
}

// The strong step blocks receive the partner-merged hypothesis and no copy
// axiom; the goal block and the weak step blocks receive neither
// (D-737).
TEST(strong_partner_copy, partner_merged_hypothesis_in_the_strong_step_blocks) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.strong_induction = true;
    ea.parameters.weak_induction = true;
    const std::string conj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])"
        "(>[10](in[10,1])(preorder[1,4,9,10]))))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* aLB = ea.simpleMapStore.findChild(anchorLB, "(in[9,1])");
    ASSERT_TRUE(aLB != nullptr);
    gl::Memory* bLB = ea.simpleMapStore.findChild(aLB, "(in[10,1])");
    ASSERT_TRUE(bLB != nullptr);
    // Digits iterate "10" before "9", weak before strong.
    gl::Memory* weakOnB = ea.simpleMapStore.findChild(bLB, "(in2[rec0,10,3])");
    gl::Memory* strongOnB = ea.simpleMapStore.findChild(bLB, "(in2[rec1,10,3])");
    gl::Memory* strongOnA = ea.simpleMapStore.findChild(bLB, "(in2[rec3,9,3])");
    ASSERT_TRUE(weakOnB != nullptr && strongOnB != nullptr && strongOnA != nullptr);
    const auto knownAtMain = [](gl::Memory& block, const char* text) {
        const gl::NameId id = block.nameMap.lookup(text);
        return id != 0 && block.intKnownStatements.find(gl::StatementKey{ id, gl::NameMap::MAIN_ID }) != nullptr;
    };
    ASSERT_FALSE(knownAtMain(*strongOnB, "(=[10,10_copy])"));
    ASSERT_FALSE(knownAtMain(*strongOnA, "(=[9,9_copy])"));
    ASSERT_FALSE(knownAtMain(*weakOnB, "(=[10,10_copy])"));
    ASSERT_FALSE(knownAtMain(*bLB, "(=[10,10_copy])"));
    // One partner each: on b the partner a = 9 is written as u_10, on a the
    // partner b = 10 as u_9; the rule is a hypothesis of the block.
    ASSERT_TRUE(strongOnB->recursionPartnerImplIds[0] != 0 && strongOnB->recursionPartnerImplIds[1] == 0);
    ASSERT_TRUE(strongOnB->recursionPartnerImplIds[2] == 0 && strongOnB->recursionPartnerImplIds[3] == 0);
    ASSERT_TRUE(strongOnA->recursionPartnerImplIds[0] != 0 && strongOnA->recursionPartnerImplIds[1] == 0);
    ASSERT_TRUE(weakOnB->recursionPartnerImplIds[0] == 0);
    ASSERT_TRUE(strongOnB->isInductionHypothesisRule(strongOnB->recursionPartnerImplIds[0]));
    const std::string onB = strongOnB->ruleInterner.decodeView(strongOnB->recursionPartnerImplIds[0]).toStdString();
    ASSERT_TRUE(onB.find("(in[u_10,u_1])") != std::string::npos);
    ASSERT_TRUE(onB.find("(in3[11,12,u_10,u_4])") != std::string::npos);
    ASSERT_TRUE(onB.find("(in[9,") == std::string::npos);
    const std::string onA = strongOnA->ruleInterner.decodeView(strongOnA->recursionPartnerImplIds[0]).toStdString();
    ASSERT_TRUE(onA.find("(in[u_9,u_1])") != std::string::npos);
}

// The partners of n are the other induction variables typed in n's set; the
// merge writes a partner as u_n at token boundaries only
// (D-737).
TEST(strong_partner_copy, strong_partners_and_the_merge) {
    const std::set<std::string> digits = { "9", "10" };
    ASSERT_TRUE(gl::VariableCopyDetector::strongPartners(twoNumbersChain, "10", digits)
        == std::vector<std::string>({ "9" }));
    ASSERT_TRUE(gl::VariableCopyDetector::strongPartners(twoNumbersChain, "9", digits)
        == std::vector<std::string>({ "10" }));
    ASSERT_TRUE(gl::VariableCopyDetector::strongPartners(twoNumbersChain, "10",
        std::set<std::string>{ "10" }).empty());
    const std::vector<std::string> otherSet = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in[9,11])",
        "(in[10,1])",
    };
    ASSERT_TRUE(gl::VariableCopyDetector::strongPartners(otherSet, "10", digits).empty());
    const std::vector<std::string> untyped = {
        "(AnchorFTA[1,2,3,4,5,6,7,8])",
        "(in[9,1])",
        "(preorder[1,4,9,10])",
    };
    ASSERT_TRUE(gl::VariableCopyDetector::strongPartners(untyped, "10", digits).empty());
    ASSERT_TRUE(gl::VariableCopyDetector::mergePartnerIntoInductionVariable("(in[9,u_1])", "9", "10")
        == "(in[u_10,u_1])");
    ASSERT_TRUE(gl::VariableCopyDetector::mergePartnerIntoInductionVariable("(bezGcd[u_1,u_4,u_5,9,11])", "9", "10")
        == "(bezGcd[u_1,u_4,u_5,u_10,11])");
    // Token boundaries: 9 inside 19 or u_9 is not the partner.
    ASSERT_TRUE(gl::VariableCopyDetector::mergePartnerIntoInductionVariable("(p[19,u_9,9])", "9", "10")
        == "(p[19,u_9,u_10])");
}

namespace {
    // An existence entity whose integration set holds the given rule kinds,
    // in the shape the compiler writes (the one-level rule first).
    gl::LogicalEntity entityWithIntegrationKinds(const std::vector<gl::IntegrationRuleKind>& kinds) {
        gl::LogicalEntity entity("existence", { "(in[pi_lev_0_1,u_1])", "(cd[u_1,u_5,pi_lev_0_1,u_4,u_6])" },
            "(bezGcd[u_1,u_2,u_3,u_4,u_6])", 5);
        for (const gl::IntegrationRuleKind kind : kinds) {
            gl::IntegrationImplication rule;
            rule.compact = "(implication1[u_1])";
            rule.kind = kind;
            entity.integrationImplications.push_back(rule);
        }
        return entity;
    }
}

// The base case of an induction on b whose head is constructed through
// flattened integration implications receives copies of the head's other
// induction variables: bezGcd(a, b) on b gives a (D-736).
TEST(base_case_copies, flattening_head_copies_its_other_induction_variables) {
    const gl::LogicalEntity flat = entityWithIntegrationKinds(
        { gl::IntegrationRuleKind::OneLevel, gl::IntegrationRuleKind::Occupied, gl::IntegrationRuleKind::Flat });
    const std::set<std::string> digits = { "10", "9" };
    ASSERT_TRUE(gl::VariableCopyDetector::baseCaseCopyVariables("(bezGcd[1,4,5,9,10])", &flat, "10", digits)
        == std::vector<std::string>({ "9" }));
    ASSERT_TRUE(gl::VariableCopyDetector::baseCaseCopyVariables("(bezGcd[1,4,5,9,10])", &flat, "9", digits)
        == std::vector<std::string>({ "10" }));
    // A disjunct's flat rule triggers as well.
    const gl::LogicalEntity disjunctFlat = entityWithIntegrationKinds(
        { gl::IntegrationRuleKind::OneLevel, gl::IntegrationRuleKind::OrIntroduction,
          gl::IntegrationRuleKind::DisjunctFlat });
    ASSERT_TRUE(gl::VariableCopyDetector::baseCaseCopyVariables("(bezGcd[1,4,5,9,10])", &disjunctFlat, "10", digits)
        == std::vector<std::string>({ "9" }));
    // Only variables the head names; token boundaries (9 inside 19 is not 9).
    const std::set<std::string> three = { "10", "11", "9" };
    ASSERT_TRUE(gl::VariableCopyDetector::baseCaseCopyVariables("(bezGcd[1,4,5,9,10])", &flat, "10", three)
        == std::vector<std::string>({ "9" }));
    ASSERT_TRUE(gl::VariableCopyDetector::baseCaseCopyVariables("(gcd[1,4,5,19,10,11])", &flat, "10", three)
        == std::vector<std::string>({ "11" }));
}

// A head without flattened integration implications, a negated head and a
// head without a compiled entity receive no copies.
TEST(base_case_copies, other_heads_receive_no_copies) {
    const std::set<std::string> digits = { "10", "9" };
    const gl::LogicalEntity oneLevel = entityWithIntegrationKinds(
        { gl::IntegrationRuleKind::OneLevel, gl::IntegrationRuleKind::Occupied });
    ASSERT_TRUE(gl::VariableCopyDetector::baseCaseCopyVariables("(preorder[1,4,9,10])", &oneLevel, "10", digits)
        .empty());
    const gl::LogicalEntity flat = entityWithIntegrationKinds(
        { gl::IntegrationRuleKind::OneLevel, gl::IntegrationRuleKind::Flat });
    ASSERT_TRUE(gl::VariableCopyDetector::baseCaseCopyVariables("!(bezGcd[1,4,5,9,10])", &flat, "10", digits)
        .empty());
    ASSERT_TRUE(gl::VariableCopyDetector::baseCaseCopyVariables("(in3[9,10,11,4])", nullptr, "10", digits)
        .empty());
}

// The compiled FTA definitions: the strict order `<` is constructed through a
// flattened integration implication, the preorders `≤` and `∣` are not.
TEST(base_case_copies, compiled_definitions_decide_the_trigger) {
    gl::tests::ProverFixture ea("FTA");
    const std::set<std::string> digits = { "10", "9" };
    const gl::LogicalEntity* strictOrder = ea.definitions.compiledEntity(gl::StrSpan("strictOrder", 11));
    ASSERT_TRUE(strictOrder != nullptr);
    ASSERT_TRUE(gl::VariableCopyDetector::baseCaseCopyVariables("(strictOrder[1,4,9,10])", strictOrder, "10", digits)
        == std::vector<std::string>({ "9" }));
    const gl::LogicalEntity* preorder = ea.definitions.compiledEntity(gl::StrSpan("preorder", 8));
    ASSERT_TRUE(preorder != nullptr);
    ASSERT_TRUE(gl::VariableCopyDetector::baseCaseCopyVariables("(preorder[1,4,9,10])", preorder, "10", digits)
        .empty());
}

namespace {
    // The definitions a bound-partner detection reads: the FTA fixture's
    // configurations and compiled definitions (in3 and preorder among them),
    // with even, a mirrored even (the constant at the first input place), an
    // and-form of even, an even over two bound variables, oddFree and the
    // shapes of the single rejections added in the compiled form the compiler
    // writes (even: "there is i with i in N and i·i2 = n").
    // AnchorFTA[1,2,3,4,5,6,7,8] names 0 as 2, · as 5, 1 as 6 and 2 as 7.
    struct BoundPartnerDefinitions {
        ce::CoreExpressionMap coreMap;
        gl::CompiledExpressionMap compiled;
    };

    // The configuration of even as the run configurator compiles it
    // (`(even[N,*,i2,n])`: N a set of numbers, * an operation, i2 a fixed
    // number, n a number and the input), with the body of even.mpl as its
    // definition.
    ce::CoreExpressionConfig evenConfiguration(const std::string& name) {
        ce::CoreExpressionConfig cfg(4, std::string("!(>[i](in[i,N])!(in3[i,i2,n,*]))"),
                                     "(" + name + "[N,*,i2,n])");
        cfg.definitionSets = { { "1", { "P(1)", false } }, { "2", { "P(x(1)(x(1)(1)))", false } },
                               { "3", { "(1)", false } }, { "4", { "(1)", true } } };
        cfg.inputArgs = { "n" };
        cfg.inputIndices = { 3 };
        cfg.fixedElementIndices = { 2 };
        return cfg;
    }

    // The compiled entity of even as the definition compiler writes it.
    gl::LogicalEntity evenEntity() {
        return gl::LogicalEntity("existence", { "(in[1,u_1])", "(in3[1,u_3,u_4,u_2])" },
                                 "(even[u_1,u_2,u_3,u_4])", 4);
    }

    // Register even in a prover's registry the way a batch that configures
    // it does: its configuration, then the definition compiled by the
    // structural compiler and its supporting families (the disintegration
    // package among them, I-333).
    void registerEven(gl::tests::ProverFixture& ea) {
        gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions)["even"] = evenConfiguration("even");
        gl::CompiledDefinitionFixture::expressionsFromConfig(ea.definitions).insert("even");
        ea.structuralCompiler.compileExpression("(even[N,*,i2,n])");
        ea.structuralCompiler.compileSupportingFamilies();
    }

    BoundPartnerDefinitions boundPartnerDefinitions(gl::tests::ProverFixture& ea) {
        BoundPartnerDefinitions d{ gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions),
                                   ea.definitions.entries() };
        for (const char* name : { "even", "evenMirrored", "evenAnd", "evenTwo", "oddFree", "evenBothInputs",
                                  "evenOperatorBound", "evenOutputBound" })
            d.coreMap[name] = evenConfiguration(name);
        // A partner slot typed as a set of numbers, not as a number.
        ce::CoreExpressionConfig setTyped = evenConfiguration("evenSetPartner");
        setTyped.definitionSets["3"] = { "P(1)", false };
        d.coreMap["evenSetPartner"] = setTyped;
        const auto addEntity = [&d](const std::string& name, const std::string& category,
                                    const std::vector<std::string>& elements) {
            d.compiled[name] = gl::LogicalEntity(category, elements, "(" + name + "[u_1,u_2,u_3,u_4])", 4);
        };
        d.compiled["even"] = evenEntity();
        addEntity("evenMirrored", "existence", { "(in[1,u_1])", "(in3[u_3,1,u_4,u_2])" });
        addEntity("evenSetPartner", "existence", { "(in[1,u_1])", "(in3[1,u_3,u_4,u_2])" });
        addEntity("evenAnd", "and", { "(in[1,u_1])", "(in3[1,u_3,u_4,u_2])" });
        addEntity("evenTwo", "existence",
                  { "(in[1,u_1])", "(in[2,u_1])", "(in3[1,u_3,u_4,u_2])", "(in3[2,u_3,u_4,u_2])" });
        addEntity("evenBothInputs", "existence", { "(in[1,u_1])", "(in3[1,1,u_4,u_2])" });
        addEntity("evenOperatorBound", "existence", { "(in[1,u_1])", "(in3[1,u_3,u_4,1])" });
        addEntity("evenOutputBound", "existence", { "(in[1,u_1])", "(in3[1,u_3,1,u_2])" });
        addEntity("oddFree", "implication",
                  { "(in3[1,2,u_4,u_2])", "(in3[3,u_3,4,u_2])", "(in2[4,2,u_1])", "(=[1,u_4])" });
        return d;
    }

    std::vector<std::string> boundPartners(const BoundPartnerDefinitions& d,
                                           const std::vector<std::string>& premises) {
        std::vector<std::string> chain = { "(AnchorFTA[1,2,3,4,5,6,7,8])" };
        chain.insert(chain.end(), premises.begin(), premises.end());
        return gl::VariableCopyDetector::boundPartnerCopyVariables(chain, "9", "5", "2", "6",
                                                                   d.coreMap, d.compiled);
    }

    // Whether a block knows a statement at main.
    bool knownAtMain(gl::Memory& block, const char* text) {
        const gl::NameId id = block.nameMap.lookup(text);
        return id != 0 && block.intKnownStatements.find(gl::StatementKey{ id, gl::NameMap::MAIN_ID }) != nullptr;
    }

    // Whether the run diagnostics log holds a partner-copy line naming a
    // conjecture (the line is flushed when it is written).
    bool partnerCopyLineFor(const std::string& conjecture, const std::string& constant) {
        std::ifstream in(".debug/run_diagnostics.log");
        std::string line;
        while (std::getline(in, line))
            if (line.rfind("[STEP-PARTNER-COPY] ", 0) == 0
                && line.find(" constant=" + constant + " ") != std::string::npos
                && line.size() >= conjecture.size()
                && line.compare(line.size() - conjecture.size(), conjecture.size(), conjecture) == 0)
                return true;
        return false;
    }
}

// O3's even variant: 1 <= m, oddFree m, m even. even[1,5,7,9] states i·2 = m
// (the catcher's bound with the partner 2 = 7); preorder[1,4,6,9] states
// 1 + p = m, the sum bound, which stays closed; oddFree is no existence.
// Each constant once, in chain order (D-1017).
TEST(bound_partner_copy, o3_even_chain_copies_the_catcher_partner_only) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const BoundPartnerDefinitions d = boundPartnerDefinitions(ea);
    const std::vector<std::string> o3 = boundPartners(d,
        { "(preorder[1,4,6,9])", "(oddFree[3,5,7,9])", "(even[1,5,7,9])", "(even[1,5,7,9])" });
    ASSERT_EQ(o3.size(), std::size_t{1});
    ASSERT_EQ(o3[0], std::string("7"));
}

// The multiplication form at either input place: even (the constant at the
// second input), its mirror (the first input) and preorder over the
// multiplication, "2 divides m" (some p with 2·p = m, the first input); the
// same constant from two premises is returned once.
TEST(bound_partner_copy, either_input_place_of_the_multiplication_form) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const BoundPartnerDefinitions d = boundPartnerDefinitions(ea);
    const std::vector<std::string> mirrored = boundPartners(d, { "(evenMirrored[1,5,7,9])" });
    ASSERT_EQ(mirrored.size(), std::size_t{1});
    ASSERT_EQ(mirrored[0], std::string("7"));
    const std::vector<std::string> divides = boundPartners(d, { "(preorder[1,5,7,9])" });
    ASSERT_EQ(divides.size(), std::size_t{1});
    ASSERT_EQ(divides[0], std::string("7"));
    const std::vector<std::string> both = boundPartners(d, { "(preorder[1,5,7,9])", "(even[1,5,7,9])" });
    ASSERT_EQ(both.size(), std::size_t{1});
    ASSERT_EQ(both[0], std::string("7"));
}

// The anchor's zero and one are never the catcher's partner: the bound has
// m ≠ n and n is a successor, so x = 1 and x = 0 cannot occur
// (D-1017).
TEST(bound_partner_copy, zero_and_one_are_never_partners) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const BoundPartnerDefinitions d = boundPartnerDefinitions(ea);
    ASSERT_TRUE(boundPartners(d, { "(preorder[1,5,2,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(preorder[1,5,6,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(even[1,5,6,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(evenMirrored[1,5,2,9])" }).empty());
}

// No copy: the addition form (an order premise c <= m); an even over the
// addition; the output is not the induction variable; the partner is a lemma
// variable; the operator is not the multiplication; the premise is negated;
// the definition is an and or an implication, no existence; the partner slot
// is typed as a set, not as a number; the bound variable stands at both
// inputs; the operator or the output is the bound variable, no parameter.
// evenTwo has two bound variables, a shape the definition compiler does not
// write for these definitions: it tests the one-bound-variable condition.
TEST(bound_partner_copy, negatives) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const BoundPartnerDefinitions d = boundPartnerDefinitions(ea);
    ASSERT_TRUE(boundPartners(d, { "(preorder[1,4,6,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(preorder[1,4,7,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(even[1,4,7,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(even[1,5,7,10])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(even[1,5,11,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(even[1,3,7,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "!(even[1,5,7,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(evenAnd[1,5,7,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(oddFree[3,5,7,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(evenSetPartner[1,5,7,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(evenBothInputs[1,5,7,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(evenOperatorBound[1,5,7,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(evenOutputBound[1,5,7,9])" }).empty());
    ASSERT_TRUE(boundPartners(d, { "(evenTwo[1,5,7,9])" }).empty());
}

// The deposit: the strong step block of a lemma whose premise states 2·p = n
// ("2 divides n") holds (=[7,7_copy]); the weak step block and the premise
// blocks do not (D-1017).
TEST(bound_partner_copy, deposit_in_the_strong_step_block_only) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = true;
    const std::string conj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,5,7,9])(preorder[1,4,2,9])))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* premiseLB = ea.simpleMapStore.findChild(anchorLB, "(preorder[1,5,7,9])");
    ASSERT_TRUE(premiseLB != nullptr);
    gl::Memory* weakLB = ea.simpleMapStore.findChild(premiseLB, "(in2[rec0,9,3])");
    ASSERT_TRUE(weakLB != nullptr);
    gl::Memory* strongLB = ea.simpleMapStore.findChild(premiseLB, "(in2[rec1,9,3])");
    ASSERT_TRUE(strongLB != nullptr);
    ASSERT_TRUE(knownAtMain(*strongLB, "(=[7,7_copy])"));
    ASSERT_FALSE(knownAtMain(*weakLB, "(=[7,7_copy])"));
    ASSERT_FALSE(knownAtMain(*premiseLB, "(=[7,7_copy])"));
    ASSERT_FALSE(knownAtMain(*anchorLB, "(=[7,7_copy])"));
    ASSERT_TRUE(partnerCopyLineFor(conj, "7"));
}

// The strong step block's complement contradiction block receives the copy
// as well (the head hasMinimum is an existence whose body decomposes when
// negated).
TEST(bound_partner_copy, the_complement_contradiction_block_receives_the_copy) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.weak_induction = false;
    ea.parameters.strong_induction = true;
    const std::string conj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](subset[9,1])(>[10](in[10,9])"
        "(>[](preorder[1,5,7,10])(hasMinimum[1,4,9])))))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* block = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    block = ea.simpleMapStore.findChild(block, "(subset[9,1])");
    block = ea.simpleMapStore.findChild(block, "(in[10,9])");
    gl::Memory* premiseLB = ea.simpleMapStore.findChild(block, "(preorder[1,5,7,10])");
    ASSERT_TRUE(premiseLB != nullptr);
    gl::Memory* stepLB = ea.simpleMapStore.findChild(premiseLB, "(in2[rec0,10,3])");
    ASSERT_TRUE(stepLB != nullptr);
    gl::Memory* contraLB = ea.simpleMapStore.findChild(stepLB, "__contradiction__!(hasMinimum[1,4,9])");
    ASSERT_TRUE(contraLB != nullptr);
    ASSERT_TRUE(knownAtMain(*stepLB, "(=[7,7_copy])"));
    ASSERT_TRUE(knownAtMain(*contraLB, "(=[7,7_copy])"));
    ASSERT_FALSE(knownAtMain(*premiseLB, "(=[7,7_copy])"));
}

// A join batch writes no copy axiom (D-863): no partner copy and no
// [STEP-PARTNER-COPY] line.
TEST(bound_partner_copy, no_copy_in_a_join_batch) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.inference_engine = gl::InferenceEngine::join;
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = true;
    const std::string conj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,5,7,9])(preorder[1,4,6,9])))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* premiseLB = ea.simpleMapStore.findChild(anchorLB, "(preorder[1,5,7,9])");
    ASSERT_TRUE(premiseLB != nullptr);
    gl::Memory* strongLB = ea.simpleMapStore.findChild(premiseLB, "(in2[rec1,9,3])");
    ASSERT_TRUE(strongLB != nullptr);
    ASSERT_FALSE(knownAtMain(*strongLB, "(=[7,7_copy])"));
    ASSERT_FALSE(partnerCopyLineFor(conj, "7"));
}

// O3's even chain through the production path: even configured and compiled
// by the structural compiler, the multiplication, zero and one read from the
// anchor by the grid builder. The strong step block holds the copy
// of 2 (7) and none of 1 (6); the weak step block holds none; the
// diagnostics line names the conjecture.
TEST(bound_partner_copy, o3_even_chain_through_the_grid_builder) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    registerEven(ea);
    const gl::LogicalEntity* even = ea.definitions.compiledEntity(gl::StrSpan("even", 4));
    ASSERT_TRUE(even != nullptr);
    ASSERT_TRUE(even->category == "existence");
    ASSERT_TRUE(even->shotsPrepared);
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = true;
    const std::string conj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,6,9])(>[](even[1,5,7,9])"
        "(preorder[1,5,7,9]))))";
    // Keep both steps in the fixture. The even transfer is an open
    // conjecture. Its presence reserves the weak step without waking it.
    const std::string checker =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])(>[](even[1,5,7,10])"
        "(even[1,5,7,9]))))";
    ea.proofGridBuilder.addTheoremsToMemory({ conj, checker }, ea.body, 0, ea.globalDependencies);

    gl::Memory* block = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    block = ea.simpleMapStore.findChild(block, "(preorder[1,4,6,9])");
    ASSERT_TRUE(block != nullptr);
    gl::Memory* evenLB = ea.simpleMapStore.findChild(block, "(even[1,5,7,9])");
    ASSERT_TRUE(evenLB != nullptr);
    gl::Memory* weakLB = ea.simpleMapStore.findChild(evenLB, "(in2[rec0,9,3])");
    ASSERT_TRUE(weakLB != nullptr);
    gl::Memory* strongLB = ea.simpleMapStore.findChild(evenLB, "(in2[rec1,9,3])");
    ASSERT_TRUE(strongLB != nullptr);
    ASSERT_TRUE(strongLB->strongStepBlock && strongLB->isActive);
    ASSERT_TRUE(weakLB->weakStepBlock && !weakLB->isActive && weakLB->weakTransferAdmissions);
    ASSERT_TRUE(knownAtMain(*strongLB, "(=[7,7_copy])"));
    ASSERT_FALSE(knownAtMain(*strongLB, "(=[6,6_copy])"));
    ASSERT_FALSE(knownAtMain(*weakLB, "(=[7,7_copy])"));
    ASSERT_FALSE(knownAtMain(*evenLB, "(=[7,7_copy])"));
    ASSERT_TRUE(partnerCopyLineFor(conj, "7"));
    ASSERT_FALSE(partnerCopyLineFor(conj, "6"));
}

// The anchor's one is the successor of its zero, read from the expanded
// anchor beside the zero, successor and multiplication readers.
TEST(bound_partner_copy, find_one_arg_name_from_anchor) {
    gl::tests::ProverFixture fta(std::string("FTA"));
    ASSERT_EQ(fta.anchorScopeQueries.findOneArgNameFromAnchor("(AnchorFTA[1,2,3,4,5,6,7,8])"), "6");
    gl::tests::ProverFixture peano(std::string("Peano"));
    ASSERT_EQ(peano.anchorScopeQueries.findOneArgNameFromAnchor("(AnchorPeano[N,zero,succ,plus,times,one])"),
              "one");
}
