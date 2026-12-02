/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for the antisymmetry-shaped variable-copy trigger:
///        `gl::detectAntisymmetryCopyVar` (shape detection) and the
///        `(=[X,X_copy])` deposit in
///        `gl::tests::ProverFixture::addTheoremToMemory`.

#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"

#include "../prover.hpp"

namespace {
    const std::vector<std::string> antisymChain = {
        "(AnchorPeano[1,2,3,4,5,6])",
        "(preorder[1,4,7,8])",
        "(preorder[1,4,8,7])",
    };
}

TEST(antisym_variable_copy, detect_positive) {
    std::string copyVar;
    ASSERT_TRUE(gl::VariableCopyDetector::detectAntisymmetryCopyVar(antisymChain, "(=[7,8])", copyVar));
    ASSERT_TRUE(copyVar == std::string("7"));
}

TEST(antisym_variable_copy, detect_positive_mirrored_head) {
    std::string copyVar;
    ASSERT_TRUE(gl::VariableCopyDetector::detectAntisymmetryCopyVar(antisymChain, "(=[8,7])", copyVar));
    // The copy variable is the swapped argument that appears first
    // left-to-right in the earlier premise, independent of head order.
    ASSERT_TRUE(copyVar == std::string("7"));
}

TEST(antisym_variable_copy, detect_negative_non_equality_head) {
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectAntisymmetryCopyVar(
        antisymChain, "(preorder[1,4,7,8])", copyVar));
}

TEST(antisym_variable_copy, detect_negative_negated_head) {
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectAntisymmetryCopyVar(antisymChain, "!(=[7,8])", copyVar));
}

TEST(antisym_variable_copy, detect_negative_head_over_other_vars) {
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectAntisymmetryCopyVar(antisymChain, "(=[7,9])", copyVar));
}

TEST(antisym_variable_copy, detect_negative_negated_premise) {
    const std::vector<std::string> chain = {
        "(preorder[1,4,7,8])",
        "!(preorder[1,4,8,7])",
    };
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectAntisymmetryCopyVar(chain, "(=[7,8])", copyVar));
}

TEST(antisym_variable_copy, detect_negative_identical_premises) {
    const std::vector<std::string> chain = {
        "(preorder[1,4,7,8])",
        "(preorder[1,4,7,8])",
    };
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectAntisymmetryCopyVar(chain, "(=[7,8])", copyVar));
}

TEST(antisym_variable_copy, detect_negative_transitivity_shape) {
    const std::vector<std::string> chain = {
        "(preorder[1,4,7,8])",
        "(preorder[1,4,8,9])",
    };
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectAntisymmetryCopyVar(chain, "(=[7,9])", copyVar));
}

TEST(antisym_variable_copy, detect_negative_different_operators) {
    const std::vector<std::string> chain = {
        "(preorder[1,4,7,8])",
        "(in3[1,4,8,7])",
    };
    std::string copyVar;
    ASSERT_FALSE(gl::VariableCopyDetector::detectAntisymmetryCopyVar(chain, "(=[7,8])", copyVar));
}

TEST(antisym_variable_copy, deposit_at_innermost_lb) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string conj =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](preorder[1,4,7,8])(>[](preorder[1,4,8,7])(=[7,8]))))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB =
        ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* outerLB =
        ea.simpleMapStore.findChild(anchorLB, "(preorder[1,4,7,8])");
    ASSERT_TRUE(outerLB != nullptr);
    gl::Memory* innerLB =
        ea.simpleMapStore.findChild(outerLB, "(preorder[1,4,8,7])");
    ASSERT_TRUE(innerLB != nullptr);

    // The copy equality is a known main-scope statement of the innermost LB.
    const gl::NameId copyId = ((*(innerLB)).nameMap).lookup("(=[7,7_copy])");
    ASSERT_NE(copyId, 0);
    const gl::StatementFlags* fl = ((*(innerLB)).intKnownStatements).find(
        gl::StatementKey{ copyId, gl::NameMap::MAIN_ID });
    ASSERT_TRUE(fl != nullptr);
    ASSERT_TRUE(fl != nullptr);

    // The ancestors carry no copy axiom (the deposit is innermost-only).
    ASSERT_TRUE(((*(outerLB)).nameMap).lookup("(=[7,7_copy])") == 0);
}

// In a join batch the same theorem writes no copy axiom: the join
// binds two variables to one name (D-863).
TEST(antisym_variable_copy, no_deposit_in_a_join_batch) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.parameters.inference_engine = gl::InferenceEngine::join;
    const std::string conj =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](preorder[1,4,7,8])(>[](preorder[1,4,8,7])(=[7,8]))))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB =
        ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* outerLB =
        ea.simpleMapStore.findChild(anchorLB, "(preorder[1,4,7,8])");
    ASSERT_TRUE(outerLB != nullptr);
    gl::Memory* innerLB =
        ea.simpleMapStore.findChild(outerLB, "(preorder[1,4,8,7])");
    ASSERT_TRUE(innerLB != nullptr);
    ASSERT_TRUE(((*(innerLB)).nameMap).lookup("(=[7,7_copy])") == 0);
}

TEST(antisym_variable_copy, no_deposit_for_other_shapes) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string conj =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(=[7,8])))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB =
        ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* innerLB = ea.simpleMapStore.findChild(anchorLB, "(in2[7,8,3])");
    ASSERT_TRUE(innerLB != nullptr);
    ASSERT_TRUE(((*(innerLB)).nameMap).lookup("(=[7,7_copy])") == 0);
}
