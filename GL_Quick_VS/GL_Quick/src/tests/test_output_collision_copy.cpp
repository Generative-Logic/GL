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
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"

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
