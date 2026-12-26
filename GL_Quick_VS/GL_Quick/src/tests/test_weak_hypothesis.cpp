/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the fixed arguments of a weak induction hypothesis
///        (D-1012).
///
/// @details
/// `ProofGridBuilder::findImmutableArgs` never fixes a value that changes with
/// the induction variable. A premise with a varying input makes its outputs
/// vary. The fixed arguments are the digit arguments that do not vary, closed
/// forward over the premises whose inputs are all fixed, never to a varying
/// output. A premise whose inputs are all fixed and whose output varies is a
/// conflict: its non-anchor inputs vary too, and the computation repeats. A
/// premise whose inputs are only partly fixed changes nothing. The FTA fixture
/// has no `power`, so the rows of ENT2 that use it (C1, E8) are tested in the
/// same shape with `in3[a,n,p,*]` (a·n = p) in its place: both are operators
/// with the two non-anchor inputs a and n and the output p.

#include "../memory.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "../prover.hpp"

#include <set>
#include <string>

namespace {
    /// @brief ENT2's row C1 in the shape of the FTA fixture: s(b) = a,
    ///        a·k = p, s(c) = p ⇒ b ≤ c in the divisibility order.
    const char* const kC1Shape =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])(>[11,12](in3[10,11,12,5])"
        "(>[13](in2[13,12,3])(preorder[1,5,9,13])))))";

    /// @brief ENT2's row E8 in the shape of the FTA fixture: 2 ≤ a,
    ///        a·n = p ⇒ n < p.
    const char* const kE8Shape =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,7,9])(>[10,11](in3[9,10,11,5])"
        "(strictOrder[1,4,10,11]))))";

    /// @brief Two products with one value: a·b = n, c·d = n ⇒ a ≤ c.
    const char* const kSharedProduct =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[12,13,11,5])"
        "(preorder[1,4,9,12]))))";

    /// @brief A product and a prime factor sequence of one value: a·b = n,
    ///        P a prime factor sequence of n with length k ⇒ a ≤ k.
    const char* const kProductAndFactorization =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[12,13](primeFactorSeq[1,3,4,5,2,6,7,12,13,11])(preorder[1,4,9,12]))))";

    /// @brief ENT2's row C7 in the shape of the FTA fixture: n < m, n·n = f,
    ///        m·m = g, e + 2 = g ⇒ f ∣ e (anchor constant 7 = i2 paired with
    ///        digit 13 = e in a premise whose output 12 = g varies with m).
    const char* const kAnchorInputConflict =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](strictOrder[1,4,9,10])"
        "(>[11](in3[9,9,11,5])(>[12](in3[10,10,12,5])(>[13](in3[13,7,12,4])"
        "(preorder[1,5,11,13]))))))";

    /// @brief An operator premise whose inputs are all anchor arguments and
    ///        whose output varies with the induction variable: s(a) = p,
    ///        2·2 = p, b ∈ N ⇒ a ≤ b.
    const char* const kAllAnchorInputConflict =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[](in3[7,7,10,5])(>[11](in[11,1])(preorder[1,4,9,11])))))";
} // namespace

// C1 (digit arguments b = 9, k = 11, c = 13), induction on k: p = 12 is
// computed from k, so it varies. s(c) = p would fix p from the fixed c: a
// conflict, so c varies too. b stays fixed and fixes a = 10 through
// s(b) = a. A rule that only closes forward from the digit arguments {9, 13}
// would also fix p and c to the step's values.
TEST(weak_hypothesis, value_of_the_induction_variable_varies_in_every_premise) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::set<std::string> fixed = ea.proofGridBuilder.findImmutableArgs(kC1Shape, "11");
    ASSERT_TRUE((fixed == std::set<std::string>{ "9", "10" }));

    // With b free, nothing is fixed: a varies with b, and c varies as above.
    const std::set<std::string> free = ea.proofGridBuilder.findImmutableArgs(kC1Shape, "11",
        std::set<std::string>{ "9" });
    ASSERT_TRUE(free.empty());
}

// E8 (digit arguments a = 9, n = 10), induction on n: p = 11 varies with n
// and no other premise computes it, so a stays fixed, as before.
TEST(weak_hypothesis, value_computed_once_leaves_the_other_inputs_fixed) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::set<std::string> fixed = ea.proofGridBuilder.findImmutableArgs(kE8Shape, "10");
    ASSERT_TRUE((fixed == std::set<std::string>{ "9" }));
}

// Two inputs of a second premise (digit arguments 9, 10, 12, 13), induction
// on 9. Expected by the rule:
//   varying: 9; in3[9,10,11,5] has the varying input 9, so its output 11
//   varies. fixed: the digit arguments that do not vary, {10, 12, 13}; the
//   closure would fix 11 through in3[12,13,11,5], but 11 varies: a conflict,
//   so 12 and 13 vary (5 is no input). Again: varying {9, 11, 12, 13},
//   fixed {10}; in3[9,10,11,5] has the input 9 not fixed, so no conflict is
//   left. Result {10}.
TEST(weak_hypothesis, conflict_makes_both_inputs_of_its_premise_vary) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::set<std::string> fixed = ea.proofGridBuilder.findImmutableArgs(kSharedProduct, "9");
    ASSERT_TRUE((fixed == std::set<std::string>{ "10" }));
}

// A premise whose inputs are only partly fixed (digit arguments 9, 10, 12;
// the sequence 13 is no digit argument), induction on 9. Expected by the
// rule: varying: 9, and n = 11 through in3[9,10,11,5]. fixed: {10, 12}; the
// factorization primeFactorSeq[...,12,13,11] has the fixed input k = 12 and
// the input P = 13, which nothing fixes, so it would not fix n: no conflict,
// and the digit argument 12 stays fixed. Result {10, 12}.
TEST(weak_hypothesis, partly_fixed_inputs_keep_their_fixed_digit) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::set<std::string> fixed =
        ea.proofGridBuilder.findImmutableArgs(kProductAndFactorization, "9");
    ASSERT_TRUE((fixed == std::set<std::string>{ "10", "12" }));
}

// An anchor argument is fixed, so a conflict premise mixing a fixed digit with
// an anchor constant (C7 shape: e + 2 = g, where g varies with m) makes the
// non-anchor input e vary too while keeping n and f fixed
// (D-1145).
TEST(weak_hypothesis, conflict_counts_anchor_inputs_as_fixed) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::set<std::string> fixed =
        ea.proofGridBuilder.findImmutableArgs(kAnchorInputConflict, "10");
    ASSERT_TRUE((fixed == std::set<std::string>{ "9", "11" }));
}

// A premise whose inputs are all anchor arguments and whose output varies
// inserts no anchor argument into varying, terminates without looping, and
// preserves every independent fixed digit.
TEST(weak_hypothesis, all_anchor_inputs_conflict_preserves_other_fixed_digits) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::set<std::string> fixed =
        ea.proofGridBuilder.findImmutableArgs(kAllAnchorInputConflict, "9");
    ASSERT_TRUE((fixed == std::set<std::string>{ "11" }));
}
