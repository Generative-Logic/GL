/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for the `try_contradiction_negated_head` complementary
///        contradiction LB (reductio: assume the negation of the head,
///        emit the conjecture on contradiction).
///
/// @details
/// Covers the registration-time creation block in
/// `gl::tests::ProverFixture::addTheoremToMemory`: complement key / seed /
/// theorem-id wiring, independence from the verbatim `try_contradiction`
/// branch, the skip-on-exists dedup when opposite-head conjectures share
/// a chain, and the config parse (default false; IncubatorPeano2 true).

#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "theorem_publisher_fixture.hpp"

#include "../prover.hpp"

TEST(contradiction_negated_head, creation_complement_lb) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.parameters.try_contradiction = false;
    ea.parameters.try_contradiction_negated_head = true;

    const std::string conj =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(=[7,8])))";
    ea.proofGridBuilder.addTheoremToMemory(conj, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB =
        ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* innerLB = ea.simpleMapStore.findChild(anchorLB, "(in2[7,8,3])");
    ASSERT_TRUE(innerLB != nullptr);

    // The complement LB exists; the verbatim LB does not (independence from
    // try_contradiction, which is off).
    gl::Memory* contra =
        ea.simpleMapStore.findChild(innerLB, "__contradiction__!(=[7,8])");
    ASSERT_TRUE(contra != nullptr);
    ASSERT_TRUE(ea.simpleMapStore.findChild(innerLB, "__contradiction__(=[7,8])")
                == nullptr);

    ASSERT_TRUE(((*(contra)).primedForContradiction));
    ASSERT_TRUE(contra->exprKey() == std::string("__contradiction__!(=[7,8])"));
    ASSERT_TRUE(((*(contra)).parentMemory) == innerLB);

    // The stored theorem is the conjecture itself.
    ASSERT_NE(((*(contra)).contradictionTheoremId), 0);
    ASSERT_TRUE(((*(contra)).nameMap).decode(((*(contra)).contradictionTheoremId)) == conj);

    // The negated head is seeded as a known main-scope statement.
    const gl::NameId seedId = ((*(contra)).nameMap).lookup("!(=[7,8])");
    ASSERT_NE(seedId, 0);
    const gl::StatementFlags* fl = ((*(contra)).intKnownStatements).find(
        gl::StatementKey{ seedId, gl::NameMap::MAIN_ID });
    ASSERT_TRUE(fl != nullptr);
    ASSERT_TRUE(fl != nullptr);
}

TEST(contradiction_negated_head, dedup_collision_opposite_heads) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.parameters.try_contradiction = true;
    ea.parameters.try_contradiction_negated_head = true;

    const std::string conjPos =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(=[7,8])))";
    const std::string conjNeg =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])!(=[7,8])))";

    ea.proofGridBuilder.addTheoremToMemory(conjPos, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* anchorLB =
        ea.simpleMapStore.findChild(&ea.body, "(AnchorPeano[1,2,3,4,5,6])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* innerLB = ea.simpleMapStore.findChild(anchorLB, "(in2[7,8,3])");
    ASSERT_TRUE(innerLB != nullptr);

    // conjPos created both polarities: verbatim (=[7,8]) + complement !(=[7,8]).
    gl::Memory* verbatimLB =
        ea.simpleMapStore.findChild(innerLB, "__contradiction__(=[7,8])");
    gl::Memory* complementLB =
        ea.simpleMapStore.findChild(innerLB, "__contradiction__!(=[7,8])");
    ASSERT_TRUE(verbatimLB != nullptr);
    ASSERT_TRUE(complementLB != nullptr);

    // conjNeg's verbatim and complement keys both collide with conjPos's LBs;
    // the byte-identical seed/theorem make skip-on-exists lossless, so both
    // children stay pointer-stable.
    ea.proofGridBuilder.addTheoremToMemory(conjNeg, ea.body, 0, false, ea.globalDependencies);
    ASSERT_TRUE(ea.simpleMapStore.findChild(innerLB, "__contradiction__(=[7,8])")
                == verbatimLB);
    ASSERT_TRUE(ea.simpleMapStore.findChild(innerLB, "__contradiction__!(=[7,8])")
                == complementLB);
}

TEST(contradiction_negated_head, config_parse_defaults_and_incubator_peano2) {
    {
        // Default-false pin on the struct itself — config-free, because any
        // batch config's contradiction flags are a legitimate experiment
        // variable.
        gl::ProverParameters defaults;
        ASSERT_FALSE(defaults.try_contradiction);
        ASSERT_FALSE(defaults.try_contradiction_negated_head);
    }
    {
        gl::tests::ProverFixture ea(std::string("IncubatorPeano2"));
        ASSERT_TRUE(ea.parameters.try_contradiction_negated_head);
        ASSERT_TRUE(ea.parameters.try_contradiction);
    }
}

TEST(contradiction_negated_head, strong_step_complement_reductio_creation_and_guards) {
    // Strong induction over a positive named-conjunction-body existence
    // (`hasMinimum`) creates a complement reductio child LB on the strong step
    // block, while atomic-body existence heads (`preorder`), compressor mode,
    // and incubator mode create none.
    const std::string conjHasMin =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](subset[9,1])(>[10](in[10,9])(hasMinimum[1,4,9]))))";
    const std::string conjPreorder =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(preorder[1,4,2,9])))";

    {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.weak_induction = false;
        ea.parameters.strong_induction = true;
        ea.parameters.compressor_mode = false;
        ea.parameters.incubator_mode = false;

        ea.proofGridBuilder.addTheoremToMemory(conjHasMin, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* goal = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        ASSERT_TRUE(goal != nullptr);
        goal = ea.simpleMapStore.findChild(goal, "(subset[9,1])");
        ASSERT_TRUE(goal != nullptr);
        goal = ea.simpleMapStore.findChild(goal, "(in[10,9])");
        ASSERT_TRUE(goal != nullptr);

        gl::Memory* stepLB = ea.simpleMapStore.findChild(goal, "(in2[rec0,10,3])");
        ASSERT_TRUE(stepLB != nullptr);
        ASSERT_TRUE(stepLB->strongStepBlock);

        gl::Memory* contraLB = ea.simpleMapStore.findChild(stepLB, "__contradiction__!(hasMinimum[1,4,9])");
        ASSERT_TRUE(contraLB != nullptr);
        ASSERT_TRUE(contraLB->primedForContradiction);
        ASSERT_EQ(contraLB->contradictionTheoremId, gl::NameId(0));
        ASSERT_GE(contraLB->stepReductioAuxyIndex, 0);
        ASSERT_EQ(contraLB->level, stepLB->level + 1);
        ASSERT_TRUE(contraLB->strongStepBlock);
        ASSERT_TRUE(contraLB->isPartOfRecursion);
        ASSERT_TRUE(contraLB->parentMemory == stepLB);

        const gl::NameId seedId = contraLB->nameMap.lookup("!(hasMinimum[1,4,9])");
        ASSERT_NE(seedId, gl::NameId(0));
        ASSERT_TRUE(contraLB->intKnownStatements.find(gl::StatementKey{ seedId, gl::NameMap::MAIN_ID }) != nullptr);
        const gl::NameId recId = contraLB->nameMap.lookup("(in2[rec,10,3])");
        ASSERT_NE(recId, gl::NameId(0));
        ASSERT_TRUE(contraLB->intKnownStatements.find(gl::StatementKey{ recId, gl::NameMap::MAIN_ID }) != nullptr);
    }

    // Atomic-body existence (`preorder`) creates no step-reductio child.
    {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.weak_induction = false;
        ea.parameters.strong_induction = true;
        ea.proofGridBuilder.addTheoremToMemory(conjPreorder, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* goal = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        goal = ea.simpleMapStore.findChild(goal, "(in[9,1])");
        ASSERT_TRUE(goal != nullptr);
        gl::Memory* stepLB = ea.simpleMapStore.findChild(goal, "(in2[rec0,9,3])");
        ASSERT_TRUE(stepLB != nullptr);
        ASSERT_TRUE(ea.simpleMapStore.findChild(stepLB, "__contradiction__!(preorder[1,4,2,9])") == nullptr);
    }

    // Compressor and incubator modes create no step-reductio child.
    for (const bool incubator : { false, true }) {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.weak_induction = false;
        ea.parameters.strong_induction = true;
        ea.parameters.compressor_mode = !incubator;
        ea.parameters.incubator_mode = incubator;
        ea.proofGridBuilder.addTheoremToMemory(conjHasMin, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* goal = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        goal = ea.simpleMapStore.findChild(goal, "(subset[9,1])");
        goal = ea.simpleMapStore.findChild(goal, "(in[10,9])");
        gl::Memory* stepLB = ea.simpleMapStore.findChild(goal, "(in2[rec0,10,3])");
        ASSERT_TRUE(stepLB != nullptr);
        ASSERT_TRUE(ea.simpleMapStore.findChild(stepLB, "__contradiction__!(hasMinimum[1,4,9])") == nullptr);
    }
}

TEST(contradiction_negated_head, strong_step_complement_reductio_discharge_deactivation_and_export) {
    const std::string conjHasMin =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](subset[9,1])(>[10](in[10,9])(hasMinimum[1,4,9]))))";

    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.weak_induction = false;
    ea.parameters.strong_induction = true;
    ea.parameters.trackHistory = true;
    ea.proofGridBuilder.addTheoremToMemory(conjHasMin, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* goal = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    goal = ea.simpleMapStore.findChild(goal, "(subset[9,1])");
    goal = ea.simpleMapStore.findChild(goal, "(in[10,9])");
    gl::Memory* stepLB = ea.simpleMapStore.findChild(goal, "(in2[rec0,10,3])");
    ASSERT_TRUE(stepLB != nullptr);
    gl::Memory* contraLB = ea.simpleMapStore.findChild(stepLB, "__contradiction__!(hasMinimum[1,4,9])");
    ASSERT_TRUE(contraLB != nullptr);
    const int expectedAuxy = contraLB->stepReductioAuxyIndex;
    ASSERT_GE(expectedAuxy, 0);

    // Simulate closing the positive head inside `contraLB` (carrying levels {0, 1, 2, 3},
    // omitting the child's own seed level 4 so stripping 4 keeps {0, 1, 2, 3}).
    const int lvHead[4] = { 0, 1, 2, 3 };
    const gl::TransientOrigin recOrigin{ true, gl::OriginTag::recursion, nullptr, 0 };
    ea.statementMemory.addExprToMemoryBlock(
        gl::StrSpan("(hasMinimum[1,4,9])"), *contraLB, 1, 0, lvHead, 4, recOrigin,
        -1, -1, gl::StrSpan("main", 4), false);

    ea.updateGlobalTuples.clear();
    ea.inductionMemoryBlocks.clear();
    ea.goalProcessor.dischargeContradiction(*contraLB, /*coreId=*/0);

    ASSERT_FALSE(contraLB->isActive);
    ASSERT_EQ(contraLB->stepReductioAuxyIndex, -1);
    ASSERT_EQ(ea.updateGlobalTuples.size(), 1);
    ASSERT_EQ(ea.updateGlobalTuples[0].auxyIndex, expectedAuxy);
    ASSERT_EQ(ea.updateGlobalTuples[0].levelsMask, uint64_t(0xF));
    ASSERT_EQ(ea.inductionMemoryBlocks.size(), 1);
    ASSERT_TRUE(ea.inductionMemoryBlocks[0] == stepLB);

    // No self-looping `contradiction` row was overwritten onto `(hasMinimum[1,4,9], main)`.
    ASSERT_TRUE(ea.proofReconstructor.contradictionLbHoldsRecord(
        *contraLB, gl::ExpressionWithValidity("(hasMinimum[1,4,9])", "main")));
    int64_t headPk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(contraLB->originInterner, "(hasMinimum[1,4,9])", "main", headPk));
    const int32_t headOid = contraLB->exprOriginMap.lookup(headPk);
    ASSERT_NE(headOid, 0);
    for (const auto& rec : contraLB->exprOriginMap.recordsAt(headOid)) {
        const auto decoded = gl::decodeOrigin(rec, contraLB->originInterner);
        ASSERT_FALSE(decoded.first == "contradiction");
    }

    // Non-head collision at `main` in a separate step-reductio child records
    // an explicit `contradiction` origin row citing `(Expr, main), (!Expr, main), (!head, main)`.
    {
        gl::tests::ProverFixture ea2(std::string("FTA"));
        ea2.parameters.weak_induction = false;
        ea2.parameters.strong_induction = true;
        ea2.parameters.trackHistory = true;
        ea2.proofGridBuilder.addTheoremToMemory(conjHasMin, ea2.body, 0, false, ea2.globalDependencies);
        gl::Memory* g2 = ea2.simpleMapStore.findChild(&ea2.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        g2 = ea2.simpleMapStore.findChild(g2, "(subset[9,1])");
        g2 = ea2.simpleMapStore.findChild(g2, "(in[10,9])");
        gl::Memory* s2 = ea2.simpleMapStore.findChild(g2, "(in2[rec0,10,3])");
        gl::Memory* c2 = ea2.simpleMapStore.findChild(s2, "__contradiction__!(hasMinimum[1,4,9])");
        ASSERT_TRUE(c2 != nullptr);

        const int lvA[1] = { 1 };
        const int lvB[1] = { c2->level };
        const gl::TransientOrigin o2{ true, gl::OriginTag::recursion, nullptr, 0 };
        ea2.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("(in[2,1])"), *c2, 1, 0, lvA, 1, o2, -1, -1, gl::StrSpan("main", 4), false);
        ea2.statementMemory.addExprToMemoryBlock(
            gl::StrSpan("!(in[2,1])"), *c2, 1, 0, lvB, 1, o2, -1, -1, gl::StrSpan("main", 4), false);
        ea2.updateGlobalTuples.clear();
        ea2.inductionMemoryBlocks.clear();
        ea2.goalProcessor.dischargeContradiction(*c2, /*coreId=*/0);
        ASSERT_FALSE(c2->isActive);
        ASSERT_EQ(ea2.updateGlobalTuples.size(), 1);
        ASSERT_EQ(ea2.updateGlobalTuples[0].levelsMask, uint64_t(1ULL << 1));
        ASSERT_TRUE(ea2.proofReconstructor.contradictionLbHoldsRecord(
            *c2, gl::ExpressionWithValidity("(hasMinimum[1,4,9])", "main")));
        int64_t hPk = 0;
        ASSERT_TRUE(gl::lookupOriginKey(c2->originInterner, "(hasMinimum[1,4,9])", "main", hPk));
        const int32_t hOid = c2->exprOriginMap.lookup(hPk);
        ASSERT_NE(hOid, 0);
        bool sawContra = false;
        for (const auto& rec : c2->exprOriginMap.recordsAt(hOid)) {
            const auto decoded = gl::decodeOrigin(rec, c2->originInterner);
            if (decoded.first == "contradiction") sawContra = true;
        }
        ASSERT_TRUE(sawContra);
    }

    // Child deactivation alongside `deactivateUnnecessary` switches off both step and child.
    stepLB->isActive = true;
    contraLB->isActive = true;
    ea.scopeLifecycle.deactivateUnnecessary(conjHasMin, ea.body);
    ASSERT_FALSE(stepLB->isActive);
    ASSERT_FALSE(contraLB->isActive);
}

TEST(contradiction_negated_head, strong_demand_accepts_lemma_counterexample_witness_with_induction_var) {
    const std::string conjHasMin =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](subset[9,1])(>[10](in[10,9])(hasMinimum[1,4,9]))))";

    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.weak_induction = false;
    ea.parameters.strong_induction = true;
    ea.parameters.trackHistory = false;
    ea.proofGridBuilder.addTheoremToMemory(conjHasMin, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* goal = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    goal = ea.simpleMapStore.findChild(goal, "(subset[9,1])");
    goal = ea.simpleMapStore.findChild(goal, "(in[10,9])");
    gl::Memory* stepLB = ea.simpleMapStore.findChild(goal, "(in2[rec0,10,3])");
    ASSERT_TRUE(stepLB != nullptr);
    gl::Memory* contraLB = ea.simpleMapStore.findChild(stepLB, "__contradiction__!(hasMinimum[1,4,9])");
    ASSERT_TRUE(contraLB != nullptr);

    // 1. Before recording any counterexample witness, non-digit witnesses are refused.
    ASSERT_FALSE(ea.admissionMemory.originalInductionGates(
        *contraLB, gl::StrSpan("(preorder[1,4,int_0_lev_4_0,10])"), gl::NameMap::MAIN_ID).strongDemands);

    // 2. Recording a depth-0 lemma-input counterexample witness widens
    //    `originalInductionGates` ONLY when paired with valid induction inputs /
    //    digits (e.g. `10`), while still refusing `rec`, parameter digit `2`,
    //    unrecorded depth-1 witnesses, and two counterexample witnesses with no
    //    induction variable digit.
    const int32_t wid0 = contraLB->valueInterner.encode(gl::StrSpan("int_0_lev_4_0"));
    contraLB->lbMemory.lemmaCounterexampleWitnesses.mint(wid0);
    ASSERT_TRUE(ea.admissionMemory.originalInductionGates(
        *contraLB, gl::StrSpan("(preorder[1,4,int_0_lev_4_0,10])"), gl::NameMap::MAIN_ID).strongDemands);
    ASSERT_FALSE(ea.admissionMemory.originalInductionGates(
        *contraLB, gl::StrSpan("(preorder[1,4,int_0_lev_4_0,rec])"), gl::NameMap::MAIN_ID).strongDemands);
    ASSERT_FALSE(ea.admissionMemory.originalInductionGates(
        *contraLB, gl::StrSpan("(preorder[1,4,2,int_0_lev_4_0])"), gl::NameMap::MAIN_ID).strongDemands);
    ASSERT_FALSE(ea.admissionMemory.originalInductionGates(
        *contraLB, gl::StrSpan("(preorder[1,4,int_0_lev_4_0,int_1_lev_4_4])"), gl::NameMap::MAIN_ID).strongDemands);

    const int32_t wid1 = contraLB->valueInterner.encode(gl::StrSpan("int_0_lev_4_1"));
    contraLB->lbMemory.lemmaCounterexampleWitnesses.mint(wid1);
    ASSERT_FALSE(ea.admissionMemory.originalInductionGates(
        *contraLB, gl::StrSpan("(preorder[1,4,int_0_lev_4_0,int_0_lev_4_1])"), gl::NameMap::MAIN_ID).strongDemands);

    // 3. `selectCounterexamples()` in `disintegrateExpr2` records the depth-0
    //    witness minted from a lemma-input negative implication (`!(implicationK[9,1,4,10])`),
    //    and skips one carrying a refused parameter digit (`2`).
    const gl::LogicalEntity* minLe = ea.definitions.compiledEntity(gl::StrSpan("minimum", 7));
    ASSERT_TRUE(minLe != nullptr && minLe->elements.size() == 2);
    const std::vector<std::string> minSigArgs = ce::getArgs(minLe->signature);
    ASSERT_EQ(minSigArgs.size(), std::size_t(4));
    const std::string implLemma = "!" + ce::replaceKeysInString(
        minLe->elements[1],
        { { minSigArgs[0], "1" }, { minSigArgs[1], "4" }, { minSigArgs[2], "9" }, { minSigArgs[3], "10" } });
    const std::string implRefused = "!" + ce::replaceKeysInString(
        minLe->elements[1],
        { { minSigArgs[0], "1" }, { minSigArgs[1], "4" }, { minSigArgs[2], "9" }, { minSigArgs[3], "2" } });

    gl::tests::ProverFixture ea2(std::string("FTA"));
    ea2.parameters.weak_induction = false;
    ea2.parameters.strong_induction = true;
    ea2.parameters.trackHistory = false;
    ea2.proofGridBuilder.addTheoremToMemory(conjHasMin, ea2.body, 0, false, ea2.globalDependencies);
    gl::Memory* g2 = ea2.simpleMapStore.findChild(&ea2.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    g2 = ea2.simpleMapStore.findChild(g2, "(subset[9,1])");
    g2 = ea2.simpleMapStore.findChild(g2, "(in[10,9])");
    gl::Memory* s2 = ea2.simpleMapStore.findChild(g2, "(in2[rec0,10,3])");
    gl::Memory* c2 = ea2.simpleMapStore.findChild(s2, "__contradiction__!(hasMinimum[1,4,9])");
    ASSERT_TRUE(c2 != nullptr);
    ASSERT_EQ(c2->lbMemory.lemmaCounterexampleWitnesses.count(), 0);

    const auto slot = gl::genScratchArenas().slotCount() - 1;
    gl::ScratchArena& gen = gl::genScratchArenas().forSlot(slot);
    gl::ScratchScope genFrame(gen);
    const int lvRefused[4] = { 0, 1, 2, 4 };
    {
        gl::DisintProducts outRefused(&gen);
        ea2.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(implRefused), *c2, 0, false,
            gl::StrSpan("main", 4), outRefused, true, false, lvRefused, 4, false);
        ASSERT_EQ(c2->lbMemory.lemmaCounterexampleWitnesses.count(), 0);
    }
    const int lvLemma[4] = { 0, 1, 2, 4 };
    {
        gl::DisintProducts outLemma(&gen);
        ea2.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(implLemma), *c2, 0, false,
            gl::StrSpan("main", 4), outLemma, true, false, lvLemma, 4, false);
        ASSERT_EQ(c2->lbMemory.lemmaCounterexampleWitnesses.count(), 1);
    }
}

TEST(contradiction_negated_head, strong_step_complement_reductio_uncovered_deactivates_step_and_wakes_zero) {
    const std::string conjHasMin =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](subset[9,1])(>[10](in[10,9])(hasMinimum[1,4,9]))))";

    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.weak_induction = false;
    ea.parameters.strong_induction = true;
    ea.parameters.trackHistory = false;
    ea.proofGridBuilder.addTheoremToMemory(conjHasMin, ea.body, 0, false, ea.globalDependencies);

    gl::Memory* goal = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
    goal = ea.simpleMapStore.findChild(goal, "(subset[9,1])");
    goal = ea.simpleMapStore.findChild(goal, "(in[10,9])");
    gl::Memory* stepLB = ea.simpleMapStore.findChild(goal, "(in2[rec0,10,3])");
    gl::Memory* zeroLB = ea.simpleMapStore.findChild(goal, "(=[s(rec0),2])");
    ASSERT_TRUE(stepLB != nullptr && zeroLB != nullptr);
    gl::Memory* contraLB = ea.simpleMapStore.findChild(stepLB, "__contradiction__!(hasMinimum[1,4,9])");
    ASSERT_TRUE(contraLB != nullptr);
    ASSERT_TRUE(stepLB->isActive);
    ASSERT_TRUE(contraLB->isActive);
    ASSERT_FALSE(zeroLB->isActive);

    // Collide at `contraLB` using only premise level 1 (leaving required premise
    // level 2 uncovered), then settle via `ProofBarrier::settleStepWins()`.
    // `contraLB` closes, `zeroLB` wakes, and BOTH `stepLB` and `contraLB` are
    // deactivated so `stepLB` can never re-enter `settleStepWins()` and hit the
    // `I-112` `assert(!zeroChild->dischargedForever)` crash hazard.
    const int lvA[1] = { 1 };
    const int lvB[1] = { contraLB->level };
    const gl::TransientOrigin origin{ true, gl::OriginTag::recursion, nullptr, 0 };
    ea.statementMemory.addExprToMemoryBlock(
        gl::StrSpan("(in[2,1])"), *contraLB, 1, 0, lvA, 1, origin, -1, -1, gl::StrSpan("main", 4), false);
    ea.statementMemory.addExprToMemoryBlock(
        gl::StrSpan("!(in[2,1])"), *contraLB, 1, 0, lvB, 1, origin, -1, -1, gl::StrSpan("main", 4), false);

    ea.updateGlobalTuples.clear();
    ea.inductionMemoryBlocks.clear();
    ea.goalProcessor.dischargeContradiction(*contraLB, /*coreId=*/0);
    ASSERT_FALSE(contraLB->isActive);
    ASSERT_EQ(contraLB->stepReductioAuxyIndex, -1);
    ASSERT_EQ(ea.inductionMemoryBlocks.size(), 1);
    ASSERT_TRUE(ea.inductionMemoryBlocks[0] == stepLB);

    ea.steward = std::make_unique<gl::MemorySteward>();
    ea.proofBarrier.settleStepWins();
    ea.steward->quiesce();
    ASSERT_TRUE(zeroLB->isActive);
    ASSERT_FALSE(stepLB->isActive);
    ASSERT_FALSE(contraLB->isActive);
    ASSERT_EQ(contraLB->stepReductioAuxyIndex, -1);
    ASSERT_TRUE(ea.globalDependencies.stepWins.empty());
}

TEST(contradiction_negated_head, incubator_equality_head_back_reformulation_guard) {
    gl::tests::ProverFixture ea(std::string("IncubatorPeano2"));
    const std::string thm =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(>[10](in2[2,10,3])(=[10,6])))";

    // Default incubatorEqualityHead == true rewrites operator-equality form back to direct operator conclusion.
    std::string out;
    ASSERT_TRUE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
        ea.theoremPublisher, thm, out));
    ASSERT_EQ(out, "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(in2[2,6,3]))");

    // Disabling incubatorEqualityHead on the operator blocks back-reformulation and leaves output untouched.
    ce::CoreExpressionMap cfgCopy = ea.definitions.configurations();
    cfgCopy["in2"].incubatorEqualityHead = false;
    ea.definitions.configure(std::move(cfgCopy));

    std::string untouched = "untouched";
    ASSERT_FALSE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
        ea.theoremPublisher, thm, untouched));
    ASSERT_EQ(untouched, "untouched");
}

TEST(contradiction_negated_head, incubator_equality_head_contradiction_seeding_guard) {
    const std::string thm =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(>[10](in2[2,10,3])(=[10,6])))";

    // Default incubatorEqualityHead == true redirects contradiction LB under the anchor LB.
    {
        gl::tests::ProverFixture ea(std::string("IncubatorPeano2"));
        ea.proofGridBuilder.addTheoremToMemory(thm, ea.body, 0, false, ea.globalDependencies);

        gl::Memory* anchorLB =
            ea.simpleMapStore.findChild(&ea.body, "(AnchorIncubator3[1,2,3,4,5,6,7,8,9])");
        ASSERT_TRUE(anchorLB != nullptr);
        gl::Memory* opLB = ea.simpleMapStore.findChild(anchorLB, "(in2[2,10,3])");
        ASSERT_TRUE(opLB != nullptr);
        ASSERT_TRUE(ea.simpleMapStore.findChild(anchorLB, "__contradiction__(in2[2,6,3])") != nullptr);
        ASSERT_TRUE(ea.simpleMapStore.findChild(opLB, "__contradiction__(=[10,6])") == nullptr);
    }

    // Disabling incubatorEqualityHead keeps contradiction LB under the operator LB without redirection.
    {
        gl::tests::ProverFixture ea(std::string("IncubatorPeano2"));
        ce::CoreExpressionMap cfgCopy = ea.definitions.configurations();
        cfgCopy["in2"].incubatorEqualityHead = false;
        ea.definitions.configure(std::move(cfgCopy));
        ea.definitions.syncStaticImage();

        ea.proofGridBuilder.addTheoremToMemory(thm, ea.body, 0, false, ea.globalDependencies);

        gl::Memory* anchorLB =
            ea.simpleMapStore.findChild(&ea.body, "(AnchorIncubator3[1,2,3,4,5,6,7,8,9])");
        ASSERT_TRUE(anchorLB != nullptr);
        gl::Memory* opLB = ea.simpleMapStore.findChild(anchorLB, "(in2[2,10,3])");
        ASSERT_TRUE(opLB != nullptr);
        ASSERT_TRUE(ea.simpleMapStore.findChild(anchorLB, "__contradiction__(in2[2,6,3])") == nullptr);
        ASSERT_TRUE(ea.simpleMapStore.findChild(opLB, "__contradiction__(=[10,6])") != nullptr);
    }
}
