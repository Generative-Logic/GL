/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for the canonical spelling of a compiled conjecture
///        (`ProofGridBuilder::canonicalConjecture`,
///        D-493).
///
/// @details
/// The canonical spelling numbers the variables in first-occurrence order over
/// the compiled premise chain and the head and binds each at its first
/// premise — the spelling a theorem's implication compact expands to. The
/// rows are FTA supplied rows: row 119 is canonical, row 120 introduces its
/// two coefficients in the order 15, 14.

#include "../memory.hpp"
#include <string>
#include "test_harness.hpp"
#include "prover_fixture.hpp"

#include "../prover.hpp"

namespace {

    const char* const kAnchor = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";

    /// @brief A theorem under the FTA anchor.
    ///
    /// @param body The implication below the anchor premise.
    /// @return The full theorem text.
    std::string underAnchor(const std::string& body) {
        return std::string(kAnchor) + body + ")";
    }

} // namespace

// A canonical conjecture is returned unchanged, and the result is canonical:
// canonicalizing twice is canonicalizing once.
TEST(canonical_conjecture, canonical_rows_are_unchanged) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    const std::string row119 = underAnchor(
        "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[11,12,13,4])(>[14,15](bezEq[1,4,5,6,9,14,12,15])"
        "(>[16](in3[10,15,16,5])(>[17](in3[14,16,17,4])(bezEq[1,4,5,6,9,17,13,15]))))))");
    ASSERT_TRUE(ana.proofGridBuilder.canonicalConjecture(row119) == row119);
}

// Row 120 introduces its coefficients as 15, 14; the canonical spelling
// numbers them 14, 15 everywhere — the spelling its compact expands to.
TEST(canonical_conjecture, bound_variables_renumber_in_first_occurrence_order) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    const std::string supplied = underAnchor(
        "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[11,12,13,4])(>[14,15](bezEq[1,4,5,6,12,15,9,14])"
        "(>[16](in3[10,15,16,5])(>[17](in3[16,14,17,4])(bezEq[1,4,5,6,13,15,9,17]))))))");
    const std::string canonical = underAnchor(
        "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[11,12,13,4])(>[14,15](bezEq[1,4,5,6,12,14,9,15])"
        "(>[16](in3[10,14,16,5])(>[17](in3[16,15,17,4])(bezEq[1,4,5,6,13,14,9,17]))))))");
    ASSERT_TRUE(ana.proofGridBuilder.canonicalConjecture(supplied) == canonical);
    ASSERT_TRUE(ana.proofGridBuilder.canonicalConjecture(canonical) == canonical);
}

// The variables of a text are numbered in the order they first occur, in
// binder lists and argument lists alike; a name with digits, an item that is
// no number and every other byte stay.
TEST(canonical_conjecture, variables_number_in_first_occurrence_order) {
    ASSERT_TRUE(gl::ProofGridBuilder::numberVariablesInOrder(
            "(>[1,2](P[1,2])(>[7,5](in3[2,7,5,1])!(&!(or11[5,1])(Q[u_1,7]))))")
        == std::string("(>[1,2](P[1,2])(>[3,4](in3[2,3,4,1])!(&!(or11[4,1])(Q[u_1,3]))))"));
    ASSERT_TRUE(gl::ProofGridBuilder::numberVariablesInOrder("(>[](P[9])(Q[9,10]))")
        == std::string("(>[](P[1])(Q[1,2]))"));
}

// A conjecture that restates a theorem the batch loaded as proved opens no
// goal block: it is matched in the form the theorem file stores, up to a
// renaming of its variables, gaps in the stored numbering included. A near
// miss (another operator in the head, or the head's arguments in another
// order) is kept, and the kept conjectures keep their order.
TEST(canonical_conjecture, known_theorem_conjecture_is_dropped_and_a_near_miss_kept) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    const std::string plusLaw = underAnchor("(>[9,10,11](in3[9,10,11,4])(in3[10,9,11,4]))");
    const std::string timesLaw = underAnchor("(>[9,11,13](in3[9,11,13,5])(in3[11,9,13,5]))");
    const std::string renamedPlus = underAnchor("(>[12,13,14](in3[12,13,14,4])(in3[13,12,14,4]))");
    const std::string otherOperator = underAnchor("(>[9,10,11](in3[9,10,11,4])(in3[10,9,11,5]))");
    const std::string times = underAnchor("(>[9,10,11](in3[9,10,11,5])(in3[10,9,11,5]))");
    const std::string otherOrder = underAnchor("(>[9,10,11](in3[9,10,11,4])(in3[9,11,10,4]))");
    std::vector<std::string> conjectures{ renamedPlus, otherOperator, times, otherOrder };
    const std::vector<std::pair<std::string, std::string>> dropped =
        ana.proofGridBuilder.dropKnownTheorems(conjectures, { plusLaw, timesLaw });
    ASSERT_EQ(dropped.size(), std::size_t(2));
    ASSERT_TRUE(dropped[0].first == renamedPlus && dropped[0].second == plusLaw);
    ASSERT_TRUE(dropped[1].first == times && dropped[1].second == timesLaw);
    ASSERT_EQ(conjectures.size(), std::size_t(2));
    ASSERT_TRUE(conjectures[0] == otherOperator && conjectures[1] == otherOrder);
}

// A conjecture whose head is a disjunction compiles to an `or<N>` atom. It is
// compared in base form, the form the theorem file stores, so it matches the
// stored row of the same theorem under other variable numbers.
TEST(canonical_conjecture, known_theorem_with_a_disjunction_head_is_dropped) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    const std::string anchor = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])";
    std::string conjecture = anchor + "(>[10,11](in2[10,11,3])!(&!(=[11,2])!(in[10,1]))))";
    ana.structuralCompiler.compileConjecture(conjecture);
    ASSERT_TRUE(conjecture.find("(&") == std::string::npos);
    const std::string stored = anchor + "(>[7,8](in2[7,8,3])!(&!(=[8,2])!(in[7,1]))))";
    std::vector<std::string> conjectures{ conjecture };
    const std::vector<std::pair<std::string, std::string>> dropped =
        ana.proofGridBuilder.dropKnownTheorems(conjectures, { stored });
    ASSERT_EQ(dropped.size(), std::size_t(1));
    ASSERT_TRUE(dropped[0].second == stored);
    ASSERT_TRUE(conjectures.empty());
}

// A numbering gap left by a bound variable compiled into an existence closes,
// and a variable bound before its first use moves to the premise that first
// uses it.
TEST(canonical_conjecture, gaps_close_and_binders_move_to_first_use) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    ASSERT_TRUE(ana.proofGridBuilder.canonicalConjecture(underAnchor(
            "(>[9,10,12](limitSequence[1,4,9,10,12])(in2[9,10,12]))"))
        == underAnchor("(>[9,10,11](limitSequence[1,4,9,10,11])(in2[9,10,11]))"));
    ASSERT_TRUE(ana.proofGridBuilder.canonicalConjecture(underAnchor(
            "(>[9,10](in[9,1])(>[](in[10,1])!(=[9,10])))"))
        == underAnchor("(>[9](in[9,1])(>[10](in[10,1])!(=[9,10])))"));
}
