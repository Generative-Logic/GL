/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for the vacuous-premise suppression: the normal-LB branch
///        of `dischargeContradiction` (flag + stage), the
///        `drainSubtreeDeactivations` walk, and the
///        `hasContradictedAncestor` emission-gate helper.

#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "scope_lifecycle_fixture.hpp"

#include "../prover.hpp"

namespace {
    const char* kConj =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(=[7,8])))";

    // Registers kConj with both contradiction polarities enabled. The
    // premise-LB chain: root -> (AnchorPeano[...]) -> (in2[7,8,3]).
    void registerChain(gl::tests::ProverFixture& ea) {
        ea.parameters.try_contradiction = true;
        ea.parameters.try_contradiction_negated_head = true;
        ea.proofGridBuilder.addTheoremToMemory(std::string(kConj), ea.body, 0, false,
                              ea.globalDependencies);
    }

    gl::Memory* innerOf(gl::tests::ProverFixture& ea) {
        gl::Memory* anchorLB = ea.simpleMapStore.findChild(
            &ea.body, "(AnchorPeano[1,2,3,4,5,6])");
        ASSERT_TRUE(anchorLB != nullptr);
        gl::Memory* innerLB =
            ea.simpleMapStore.findChild(anchorLB, "(in2[7,8,3])");
        ASSERT_TRUE(innerLB != nullptr);
        return innerLB;
    }

    // Deposits a contradicting statement pair at the LB's exact main.
    void depositMainPair(gl::tests::ProverFixture& ea, gl::Memory& lb) {
        const int lvRun[1] = { ((lb).level) };
        const gl::TransientOrigin origin{
            true, gl::OriginTag::taskFormulation, nullptr, 0 };
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan("(in[7,1])", 9), lb, 0, 0,
            lvRun, 1, origin, -1, -1, gl::StrSpan("main", 4), false);
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan("!(in[7,1])", 10), lb, 0, 0,
            lvRun, 1, origin, -1, -1, gl::StrSpan("main", 4), false);
    }
}

TEST(vacuous_premise_suppression, normal_lb_pair_sets_flag_and_deactivates) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    gl::Memory* innerLB = innerOf(ea);

    depositMainPair(ea, *innerLB);
    ASSERT_TRUE(((*(innerLB)).isActive));
    ASSERT_FALSE(((*(innerLB)).mainContradiction));

    ea.goalProcessor.dischargeContradiction(*innerLB, -1);

    ASSERT_TRUE(((*(innerLB)).mainContradiction));
    ASSERT_FALSE(((*(innerLB)).isActive));
}

TEST(vacuous_premise_suppression, no_pair_no_flag) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    gl::Memory* innerLB = innerOf(ea);

    ea.goalProcessor.dischargeContradiction(*innerLB, -1);

    ASSERT_FALSE(((*(innerLB)).mainContradiction));
    ASSERT_TRUE(((*(innerLB)).isActive));
}

TEST(vacuous_premise_suppression, subtree_drain_deactivates_descendants) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    gl::Memory* innerLB = innerOf(ea);

    gl::Memory* contraPos =
        ea.simpleMapStore.findChild(innerLB, "__contradiction__(=[7,8])");
    gl::Memory* contraNeg =
        ea.simpleMapStore.findChild(innerLB, "__contradiction__!(=[7,8])");
    ASSERT_TRUE(contraPos != nullptr);
    ASSERT_TRUE(contraNeg != nullptr);
    ASSERT_TRUE(((*(contraPos)).isActive));
    ASSERT_TRUE(((*(contraNeg)).isActive));
    ASSERT_NE(((*(contraPos)).contradictionTheoremId), 0);
    ASSERT_NE(((*(contraNeg)).contradictionTheoremId), 0);

    depositMainPair(ea, *innerLB);
    ea.goalProcessor.dischargeContradiction(*innerLB, -1);
    ea.scopeLifecycle.drainSubtreeDeactivations();

    ASSERT_FALSE(((*(contraPos)).isActive));
    ASSERT_FALSE(((*(contraNeg)).isActive));
    ASSERT_EQ(((*(contraPos)).contradictionTheoremId), 0);
    ASSERT_EQ(((*(contraNeg)).contradictionTheoremId), 0);
    // The staging vector is cleared by the drain.
    ASSERT_EQ(static_cast<int>(ea.pendingSubtreeDeactivations.size()), 0);
}

TEST(vacuous_premise_suppression, has_contradicted_ancestor_walk) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    gl::Memory* innerLB = innerOf(ea);
    gl::Memory* contraNeg =
        ea.simpleMapStore.findChild(innerLB, "__contradiction__!(=[7,8])");
    ASSERT_TRUE(contraNeg != nullptr);

    ASSERT_FALSE(gl::StatementKnowledge::hasContradictedAncestor(innerLB));
    ASSERT_FALSE(gl::StatementKnowledge::hasContradictedAncestor(contraNeg));
    ASSERT_FALSE(gl::StatementKnowledge::hasContradictedAncestor(&ea.body));

    ((*(innerLB)).mainContradiction) = true;

    ASSERT_TRUE(gl::StatementKnowledge::hasContradictedAncestor(innerLB));      // self
    ASSERT_TRUE(gl::StatementKnowledge::hasContradictedAncestor(contraNeg));    // parent
    ASSERT_FALSE(gl::StatementKnowledge::hasContradictedAncestor(((*(innerLB)).parentMemory)));
    ASSERT_FALSE(gl::StatementKnowledge::hasContradictedAncestor(&ea.body));    // root untouched
}

TEST(vacuous_premise_suppression, deactivate_descendants_walks_multi_level_subtree) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* innerLB = innerOf(ea);
    gl::Memory* contraPos = ea.simpleMapStore.findChild(innerLB, "__contradiction__(=[7,8])");
    gl::Memory* contraNeg = ea.simpleMapStore.findChild(innerLB, "__contradiction__!(=[7,8])");
    ASSERT_TRUE(contraPos != nullptr && contraNeg != nullptr);
    ASSERT_TRUE(anchorLB->isActive && innerLB->isActive && contraPos->isActive && contraNeg->isActive);

    gl::tests::ScopeLifecycleFixture::deactivateDescendantsOf(ea.scopeLifecycle, anchorLB);

    ASSERT_TRUE(anchorLB->isActive);
    ASSERT_FALSE(innerLB->isActive);
    ASSERT_FALSE(contraPos->isActive);
    ASSERT_FALSE(contraNeg->isActive);
    ASSERT_EQ(contraPos->contradictionTheoremId, 0);
    ASSERT_EQ(contraNeg->contradictionTheoremId, 0);
}
