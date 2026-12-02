/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for `gl::tests::ProverFixture::constructOrEliminationInRun` —
///        the in-run pre-split merge: guard-pair detection, or-theorem
///        licensing, pending-pair retry, dedup, and literal polarity.

#include "../memory.hpp"
#include <algorithm>
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "or_elimination_builder_fixture.hpp"
#include "theorem_publisher_fixture.hpp"


#include "../prover.hpp"

#include <string>
#include <vector>

namespace {

// Peano-anchored pre-split fixture (slots: 1=N 2=i0 3=s 4=+ 5=* 6=i1).
// The bridge is the row-24 shape whose in-run or theorem licenses the
// merge; the variants are the C13 pre-split pair; merged is the derived
// antisymmetry theorem the seam must rebuild canonically.
const char* kBridge =
    "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
    "(>[9](in[9,1])(>[]!(=[2,9])(preorder[1,4,6,9]))))";
const char* kVariantA =
    "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
    "(>[9,10](preorder[1,5,9,10])(>[](preorder[1,5,10,9])"
    "(>[](preorder[1,4,6,10])(=[9,10])))))";
const char* kVariantB =
    "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
    "(>[9,10](preorder[1,5,9,10])(>[](preorder[1,5,10,9])"
    "(>[](=[2,10])(=[9,10])))))";
const char* kMerged =
    "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
    "(>[9,10](preorder[1,5,9,10])(>[](preorder[1,5,10,9])(=[9,10]))))";

} // namespace

// The full flow: the bridge's in-run or theorem licenses the variant
// pair; the merged theorem lands as a DERIVED row with method
// "or elimination", both variants as aux citations, the or theorem in
// the citation ledger, and a queued broadcast.
TEST(or_elimination, merges_pair_under_minted_or_license) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    const std::string orThm = std::get<0>(ea.globalTheoremList.back());
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) == std::string("or theorem"));

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantB, "single chapter proof", "-1", "-1"));
    const std::size_t compactionsBefore = ea.pendingCompactionQueue.size();

    ea.orEliminationBuilder.constructOrEliminationInRun();

    const auto& last = ea.globalTheoremList.back();
    ASSERT_TRUE(std::get<0>(last) == std::string(kMerged));
    ASSERT_TRUE(std::get<1>(last) == std::string("or elimination"));
    ASSERT_TRUE(std::get<2>(last) == std::string(kVariantA));
    ASSERT_TRUE(std::get<3>(last) == std::string(kVariantB));
    ASSERT_TRUE(std::get<0>(ea.fullTheoremList.back()) == std::string(kMerged));
    const auto cit = ea.orElimCitedOrByMerged.find(kMerged);
    ASSERT_TRUE(cit != ea.orElimCitedOrByMerged.end());
    ASSERT_TRUE(cit->second == orThm);
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()),
              static_cast<int>(compactionsBefore) + 1);
    ASSERT_TRUE(ea.orElimPendingPairs.empty());
}

// The merged theorem's broadcast is documented like any proved theorem: the
// root's mailOut holds ("theorem", []) at main for it, beside the licensing
// or theorem's own documentation from the or seam.
TEST(or_elimination, merge_broadcast_carries_theorem_origin) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    const std::string orThm = std::get<0>(ea.globalTheoremList.back());
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantB, "single chapter proof", "-1", "-1"));

    ea.orEliminationBuilder.constructOrEliminationInRun();

    const gl::Mail mail = gl::routingMailOutToHeap(((ea.body).mailOut), ((ea.body).mailOutInterner));
    ASSERT_EQ(static_cast<int>(((mail).exprOriginMap).size()), 2);
    for (const std::string& theorem : { std::string(kMerged), orThm }) {
        const auto it = ((mail).exprOriginMap).find(gl::ExpressionWithValidity(theorem, "main"));
        ASSERT_TRUE(it != ((mail).exprOriginMap).end());
        ASSERT_EQ(static_cast<int>(it->second.size()), 1);
        ASSERT_TRUE(it->second[0].first == std::string("theorem"));
        ASSERT_TRUE(it->second[0].second.empty());
    }
}

// A pair whose license has not been minted yet parks and merges on a
// LATER seam invocation once the or theorem exists — the retry contract.
TEST(or_elimination, license_pending_until_or_arrives) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantB, "single chapter proof", "-1", "-1"));

    ea.orEliminationBuilder.constructOrEliminationInRun();
    ASSERT_EQ(static_cast<int>(ea.orElimPendingPairs.size()), 1);
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) != std::string("or elimination"));

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ea.orEliminationBuilder.constructOrEliminationInRun();

    ASSERT_TRUE(ea.orElimPendingPairs.empty());
    const auto& last = ea.globalTheoremList.back();
    ASSERT_TRUE(std::get<0>(last) == std::string(kMerged));
    ASSERT_TRUE(std::get<1>(last) == std::string("or elimination"));
}

// Re-invoking the seam after a merge changes nothing: the scanned-row
// set, the pair ledger, and the append door each block a repeat.
TEST(or_elimination, rescan_is_idempotent) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantB, "single chapter proof", "-1", "-1"));
    ea.orEliminationBuilder.constructOrEliminationInRun();

    const std::size_t rows = ea.globalTheoremList.size();
    const std::size_t compactions = ea.pendingCompactionQueue.size();
    ea.orEliminationBuilder.constructOrEliminationInRun();
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), static_cast<int>(rows));
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()), static_cast<int>(compactions));
    ASSERT_TRUE(ea.orElimPendingPairs.empty());
}

// If the merged row already exists (proved through another route), the
// append door's string dedup refuses: no mirror row, no citation, no
// broadcast — and the pair is recorded so it is never re-attempted.
TEST(or_elimination, dedup_when_merged_row_preexists) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kMerged, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantB, "single chapter proof", "-1", "-1"));
    const std::size_t compactionsBefore = ea.pendingCompactionQueue.size();

    ea.orEliminationBuilder.constructOrEliminationInRun();

    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) != std::string("or elimination"));
    ASSERT_TRUE(ea.orElimCitedOrByMerged.find(kMerged) == ea.orElimCitedOrByMerged.end());
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()),
              static_cast<int>(compactionsBefore));
    ASSERT_TRUE(ea.orElimPendingPairs.empty());
    ASSERT_EQ(static_cast<int>(ea.orElimBuiltByPair.size()), 1);
}

// Polarity is literal (I-175): a NEGATED guard does not align with the
// or theorem's un-negated disjunct, so no merge fires and the pair
// stays parked.
TEST(or_elimination, polarity_literal_negated_guard_refused) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string variantBNeg =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9,10](preorder[1,5,9,10])(>[](preorder[1,5,10,9])"
        "(>[]!(=[2,10])(=[9,10])))))";
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(variantBNeg, "single chapter proof", "-1", "-1"));

    ea.orEliminationBuilder.constructOrEliminationInRun();

    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) != std::string("or elimination"));
    ASSERT_EQ(static_cast<int>(ea.orElimPendingPairs.size()), 1);
}

// Level-refused closures land in the proved-not-broadcast tier: recorded
// with the marker method, no broadcast, no reformulation, and the or seam
// never folds ors from tier rows (zero circulation).
TEST(or_elimination, level_refused_registration_lands_in_tier) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::size_t compactionsBefore = ea.pendingCompactionQueue.size();
    gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(ea.theoremPublisher, kVariantB, /*coreId=*/-1, &ea.body,
                          /*registerGlobally=*/false);
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 1);
    const auto& last = ea.globalTheoremList.back();
    ASSERT_TRUE(std::get<0>(last) == std::string(kVariantB));
    ASSERT_TRUE(std::get<1>(last) == std::string("proved not broadcast"));
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()),
              static_cast<int>(compactionsBefore));

    // A tier row carrying a negated premise must not seed the or seam.
    gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(ea.theoremPublisher, kBridge, /*coreId=*/-1, &ea.body,
                          /*registerGlobally=*/false);
    const std::size_t rows = ea.globalTheoremList.size();
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()),
              static_cast<int>(rows));
}

// A lemma the equivalence merge added only as a bridge lands in the
// proved-not-broadcast tier whatever its level verdict: no compaction, no or
// theorem from it; the prover counts it, and a bridge-only lemma an induction
// proved, as proved for the merge (D-770). A level-refused
// tier row outside the set counts for neither.
TEST(or_elimination, bridge_only_registration_lands_in_tier) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.theoremPublisher.bridgeOnlyConjectures.insert(kBridge);
    const std::size_t compactionsBefore = ea.pendingCompactionQueue.size();
    gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(ea.theoremPublisher, kBridge, /*coreId=*/-1, &ea.body,
                          /*registerGlobally=*/true);
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 1);
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) == std::string("proved not broadcast"));
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()), static_cast<int>(compactionsBefore));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 1);
    ASSERT_TRUE((ea.provedBridgeOnlyRows() == std::vector<std::string>{ kBridge }));
    ASSERT_TRUE((ea.publishedProvedRows() == std::vector<std::string>{ kBridge }));

    ea.theoremPublisher.bridgeOnlyInductionProofs.push_back(kVariantA);
    std::vector<std::string> both = { kBridge, kVariantA };
    std::sort(both.begin(), both.end());
    ASSERT_TRUE(ea.provedBridgeOnlyRows() == both);

    // A level-refused tier row outside the set is no proved bridge and no
    // proved row of the merge.
    gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(ea.theoremPublisher, kVariantB, /*coreId=*/-1, &ea.body,
                          /*registerGlobally=*/false);
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) == std::string("proved not broadcast"));
    ASSERT_TRUE(ea.provedBridgeOnlyRows() == both);
    ASSERT_TRUE(ea.publishedProvedRows() == both);
}

// A direct proof at the grid build of a lemma added only as a bridge lands in
// the proved-not-broadcast tier with its full-list mirror; any other direct
// proof registers first-class, once (D-770).
TEST(or_elimination, direct_proof_of_a_bridge_only_lemma_lands_in_tier) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.theoremPublisher.bridgeOnlyConjectures.insert(kVariantB);
    ASSERT_FALSE(ea.theoremPublisher.publishDirectProof(kVariantB, &ea.body));
    ASSERT_TRUE(std::get<0>(ea.globalTheoremList.back()) == std::string(kVariantB));
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) == std::string("proved not broadcast"));
    ASSERT_TRUE(std::get<0>(ea.fullTheoremList.back()) == std::string(kVariantB));
    ASSERT_TRUE(std::get<1>(ea.fullTheoremList.back()) == std::string("proved not broadcast"));
    ASSERT_TRUE(ea.theoremPublisher.publishDirectProof(kVariantA, &ea.body));
    ASSERT_TRUE(std::get<0>(ea.globalTheoremList.back()) == std::string(kVariantA));
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) == std::string("single chapter proof"));
    ASSERT_FALSE(ea.theoremPublisher.publishDirectProof(kVariantA, &ea.body));
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 2);
    ASSERT_TRUE((ea.provedBridgeOnlyRows() == std::vector<std::string>{ kVariantB }));
}

// The pre-split merge never takes a lemma added only as a bridge as a guard
// variant: with 13a first-class, the bridge-only 13b in the tier and the or
// license minted, nothing files and nothing merges; the row stays unmarked
// (D-770).
TEST(or_elimination, merge_skips_bridge_only_variant) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    ea.theoremPublisher.bridgeOnlyConjectures.insert(kVariantB);
    gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(ea.theoremPublisher, kVariantB, /*coreId=*/-1, &ea.body,
                          /*registerGlobally=*/true);
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) == std::string("proved not broadcast"));
    const std::size_t rows = ea.globalTheoremList.size();

    ea.orEliminationBuilder.constructOrEliminationInRun();

    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), static_cast<int>(rows));
    ASSERT_TRUE(ea.orElimPendingPairs.empty());
    ASSERT_EQ(static_cast<int>(ea.orElimInRunScannedRows.count(kVariantB)), 0);
    ASSERT_EQ(static_cast<int>(ea.orElimInRunScannedRows.count(kVariantA)), 1);
}

// A first-class registration ends with the mail flush through the memory
// steward, which lives only inside prove(): called outside it, the function
// asserts. tests/test_equivalence_round.py runs this test alone with
// GL_TEST_PUBLISHER_STEWARD set. Without it the test does nothing.
TEST(or_elimination, first_class_registration_outside_prove_assertion_probe) {
    if (gl::tests::testEnvironment("GL_TEST_PUBLISHER_STEWARD").value_or("") != "outside_prove") return;
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(ea.theoremPublisher, kVariantB, /*coreId=*/0,
                          /*producer=*/nullptr, /*registerGlobally=*/true);
    ASSERT_TRUE(false);
}

// The pre-split merge accepts a tier row as a guard variant: 13a
// first-class, 13b proved-not-broadcast, the or license minted normally —
// the merged theorem lands as a first-class derived row.
TEST(or_elimination, merge_consumes_tier_variant) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(ea.theoremPublisher, kVariantB, /*coreId=*/-1, &ea.body,
                          /*registerGlobally=*/false);

    ea.orEliminationBuilder.constructOrEliminationInRun();

    const auto& last = ea.globalTheoremList.back();
    ASSERT_TRUE(std::get<0>(last) == std::string(kMerged));
    ASSERT_TRUE(std::get<1>(last) == std::string("or elimination"));
    ASSERT_TRUE(std::get<2>(last) == std::string(kVariantA));
    ASSERT_TRUE(std::get<3>(last) == std::string(kVariantB));
}

// Tier registration completes dangling proved-theorem citations in the
// producer chain: a cited registered theorem lacking its own history line
// (its broadcast never landed — the LB dies in the closing window) gains
// a `theorem` origin row so the chapter walk terminates. Rule 16:
// completing missing process documentation, never a proof input.
TEST(or_elimination, tier_registration_repairs_dangling_citation) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));

    // Seed the producer's history: a derived head citing the registered
    // theorem as an implication dependency — with no history line of the
    // theorem's own.
    gl::addOriginEncoded(((ea.body).exprOriginMap), ((ea.body).originInterner),
        gl::ExpressionWithValidity("(=[7,8])", "main"),
        std::make_pair(std::string("implication"),
            std::vector<gl::ExpressionWithValidity>{
                gl::ExpressionWithValidity(kVariantA, "main")}),
        5);
    {
        int64_t pk = 0;
        const bool hasKey = gl::lookupOriginKey(((ea.body).originInterner),
                                                kVariantA, "main", pk);
        ASSERT_TRUE(!hasKey || ((ea.body).exprOriginMap).lookup(pk) == 0);
    }

    gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(ea.theoremPublisher, kVariantB, /*coreId=*/-1, &ea.body,
                          /*registerGlobally=*/false);

    int64_t pk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(((ea.body).originInterner), kVariantA,
                                    "main", pk));
    const int32_t oid = ((ea.body).exprOriginMap).lookup(pk);
    ASSERT_TRUE(oid != 0);
    ASSERT_TRUE(((ea.body).exprOriginMap).runLen(oid) > 0);
}

// Compressor mode is a defined no-op, exactly like the or seam: nothing
// is scanned, filed, or merged.
TEST(or_elimination, compressor_mode_noop) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantB, "single chapter proof", "-1", "-1"));

    ea.parameters.compressor_mode = true;
    ea.orEliminationBuilder.constructOrEliminationInRun();

    ASSERT_TRUE(ea.orElimInRunScannedRows.empty());
    ASSERT_TRUE(ea.orElimPendingPairs.empty());
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) != std::string("or elimination"));
}

// The bucket key masks exactly the variables the alignment binds: it is
// blind to their names and to the order of the pair, and keeps polarity,
// anchor slots and operator names. Aligned expressions share a key; a
// shared key does not imply alignment (the key is a necessary condition).
TEST(or_elimination, pair_key_masks_bound_variables) {
    using Fx = gl::tests::OrEliminationBuilderFixture;
    const std::string key = Fx::orEliminationPairKey(std::string("(=[2,9])"),
                                                     std::string("(preorder[1,4,6,10])"));
    ASSERT_TRUE(key == std::string("(=[2,#])\x1f(preorder[1,4,6,#])"));
    ASSERT_TRUE(key == Fx::orEliminationPairKey(std::string("(preorder[1,4,6,11])"),
                                                std::string("(=[2,12])")));
    ASSERT_TRUE(key != Fx::orEliminationPairKey(std::string("!(=[2,9])"),
                                                std::string("(preorder[1,4,6,10])")));
    ASSERT_TRUE(key != Fx::orEliminationPairKey(std::string("(=[3,9])"),
                                                std::string("(preorder[1,4,6,10])")));
    ASSERT_TRUE(key != Fx::orEliminationPairKey(std::string("(=[2,9])"),
                                                std::string("(preorder[1,5,6,10])")));
    ASSERT_TRUE(Fx::orEliminationPairKey(std::string("(=[u_1,9])"), std::string("(in[9,1])"))
        == std::string("(=[u_1,#])\x1f(in[#,1])"));

    std::map<std::string, std::string> forward;
    std::map<std::string, std::string> reverse;
    ASSERT_TRUE(Fx::alignOrEliminationExprs(std::string("(preorder[1,4,6,9])"),
                                            std::string("(preorder[1,4,6,10])"), forward, reverse));
    ASSERT_TRUE(Fx::orEliminationPairKey(std::string("(preorder[1,4,6,9])"), std::string("(=[2,9])"))
        == Fx::orEliminationPairKey(std::string("(preorder[1,4,6,10])"), std::string("(=[2,10])")));

    forward.clear();
    reverse.clear();
    ASSERT_FALSE(Fx::alignOrEliminationExprs(std::string("(=[9,9])"), std::string("(=[9,10])"),
                                             forward, reverse));
    ASSERT_TRUE(Fx::orEliminationPairKey(std::string("(=[9,9])"), std::string("(=[2,9])"))
        == Fx::orEliminationPairKey(std::string("(=[9,10])"), std::string("(=[2,9])")));
}

// The candidate index holds the rows whose head is a two-leaf or, with the
// leaves instantiated by the head's arguments, under the bucket of the
// guards they license; an extension reads only the rows appended since.
TEST(or_elimination, candidate_index_buckets_two_leaf_or_rows) {
    using Fx = gl::tests::OrEliminationBuilderFixture;
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orTheoremBuilder.constructOrTheoremsInRun();
    const std::string orThm = std::get<0>(ea.globalTheoremList.back());
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) == std::string("or theorem"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));

    gl::OrEliminationCandidateIndex index;
    Fx::indexOrEliminationCandidates(ea.orEliminationBuilder, index);
    ASSERT_EQ(static_cast<int>(index.indexedRows), static_cast<int>(ea.globalTheoremList.size()));
    ASSERT_FALSE(index.candidates.empty());
    std::size_t orThmPosition = index.candidates.size();
    for (std::size_t i = 0; i < index.candidates.size(); ++i) {
        ASSERT_TRUE(index.candidates[i].row != std::string(kBridge));
        ASSERT_TRUE(index.candidates[i].row != std::string(kVariantA));
        if (index.candidates[i].row == orThm) orThmPosition = i;
    }
    ASSERT_TRUE(orThmPosition < index.candidates.size());
    const gl::OrEliminationCandidate& candidate = index.candidates[orThmPosition];
    ASSERT_TRUE(candidate.leaf0.find("u_") == std::string::npos);
    ASSERT_TRUE(candidate.leaf1.find("u_") == std::string::npos);
    const auto bucket = index.buckets.find(Fx::orEliminationPairKey(
        std::string("(preorder[1,4,6,10])"), std::string("(=[2,10])")));
    ASSERT_TRUE(bucket != index.buckets.end());
    bool held = false;
    for (const std::size_t position : bucket->second) held = held || position == orThmPosition;
    ASSERT_TRUE(held);
    std::vector<std::string> typings{"stale"};
    ASSERT_TRUE(Fx::findOrEliminationLicense(ea.orEliminationBuilder,
        std::string("(preorder[1,4,6,10])"), std::string("(=[2,10])"),
        std::vector<std::string>{"(AnchorPeano[1,2,3,4,5,6])", "(preorder[1,5,9,10])",
                                 "(preorder[1,5,10,9])"}, index,
        std::string(kVariantA), std::string(kVariantA), typings) == orThm);
    // The license's typing of 10 follows from 9 * k = 10: nothing is added.
    ASSERT_TRUE(typings.empty());
    // Guards of another shape have no bucket: the defined no-license verdict.
    ASSERT_TRUE(Fx::findOrEliminationLicense(ea.orEliminationBuilder,
        std::string("(preorder[1,5,6,10])"), std::string("(=[2,10])"),
        std::vector<std::string>{"(AnchorPeano[1,2,3,4,5,6])", "(preorder[1,5,9,10])",
                                 "(preorder[1,5,10,9])"}, index,
        std::string(kVariantA), std::string(kVariantA), typings).empty());

    const std::size_t candidates = index.candidates.size();
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantB, "single chapter proof", "-1", "-1"));
    Fx::indexOrEliminationCandidates(ea.orEliminationBuilder, index);
    ASSERT_EQ(static_cast<int>(index.indexedRows), static_cast<int>(ea.globalTheoremList.size()));
    ASSERT_EQ(static_cast<int>(index.candidates.size()), static_cast<int>(candidates));
}

// The last probe stays current while no row text is new to it and the
// registry keeps its entry count; a removed or returning row keeps it
// current, a new row or a new registry entry ends it.
TEST(or_elimination, probe_current_until_row_or_registry_changes) {
    using Fx = gl::tests::OrEliminationBuilderFixture;
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_FALSE(Fx::orEliminationProbeIsCurrent(ea.orEliminationBuilder));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantB, "single chapter proof", "-1", "-1"));
    ea.orEliminationBuilder.constructOrEliminationInRun();
    ASSERT_EQ(static_cast<int>(ea.orElimPendingPairs.size()), 1);
    ASSERT_TRUE(Fx::orEliminationProbeIsCurrent(ea.orEliminationBuilder));

    // A retracted row only removes a candidate.
    for (std::size_t i = 0; i < ea.globalTheoremList.size(); ++i) {
        if (std::get<0>(ea.globalTheoremList[i]) != std::string(kVariantB)) continue;
        ea.globalTheoremList.erase(ea.globalTheoremList.begin() + static_cast<std::ptrdiff_t>(i));
        ea.globalTheoremProducers.erase(ea.globalTheoremProducers.begin() + static_cast<std::ptrdiff_t>(i));
        ea.globalTheoremStrings.erase(std::string(kVariantB));
        break;
    }
    ASSERT_TRUE(Fx::orEliminationProbeIsCurrent(ea.orEliminationBuilder));

    // A row the probe saw may return; a row new to it ends it, and the
    // next probe loop records the rows again.
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantB, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(Fx::orEliminationProbeIsCurrent(ea.orEliminationBuilder));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ASSERT_FALSE(Fx::orEliminationProbeIsCurrent(ea.orEliminationBuilder));
    ea.orEliminationBuilder.constructOrEliminationInRun();
    ASSERT_EQ(static_cast<int>(ea.orElimPendingPairs.size()), 1);
    ASSERT_TRUE(Fx::orEliminationProbeIsCurrent(ea.orEliminationBuilder));

    // A new registry entry ends it.
    ea.orRuleCompiler.findOrMintOrOperator(
        std::vector<std::string>{"(=[u_1,u_2])", "(preorder[u_3,u_4,u_5,u_2])"}, 5);
    ASSERT_FALSE(Fx::orEliminationProbeIsCurrent(ea.orEliminationBuilder));
}

// A skipped invocation changes nothing and executes no probe loop (the
// record is not rebuilt); the next change runs the loop again.
TEST(or_elimination, skipped_probe_changes_nothing) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantB, "single chapter proof", "-1", "-1"));
    ea.orEliminationBuilder.constructOrEliminationInRun();
    ASSERT_EQ(static_cast<int>(ea.orElimPendingPairs.size()), 1);

    const auto pending = ea.orElimPendingPairs;
    const std::size_t rows = ea.globalTheoremList.size();
    const std::size_t compactions = ea.pendingCompactionQueue.size();
    const std::size_t built = ea.orElimBuiltByPair.size();
    // A text no row carries: a probe loop would rebuild the record without it.
    const std::string marker = "(=[skipped,probe])";
    ea.orElimProbeRecord.rows.insert(marker);

    ea.orEliminationBuilder.constructOrEliminationInRun();
    ASSERT_TRUE(ea.orElimPendingPairs == pending);
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), static_cast<int>(rows));
    ASSERT_EQ(static_cast<int>(ea.pendingCompactionQueue.size()), static_cast<int>(compactions));
    ASSERT_EQ(static_cast<int>(ea.orElimBuiltByPair.size()), static_cast<int>(built));
    ASSERT_EQ(static_cast<int>(ea.orElimProbeRecord.rows.count(marker)), 1);

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orEliminationBuilder.constructOrEliminationInRun();
    ASSERT_EQ(static_cast<int>(ea.orElimProbeRecord.rows.count(marker)), 0);
    ASSERT_EQ(static_cast<int>(ea.orElimPendingPairs.size()), 1);
}

// A license can arrive through the registry alone: a row whose head names
// an or not yet registered licenses nothing; once the or is registered the
// probe runs again, with no new row and no new pair, and merges.
TEST(or_elimination, registry_entry_reopens_probe) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string orName = "or" + std::to_string(ea.definitions.nextOr());
    const std::string license = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(" + orName + "[2,9,1,4,6])))";
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(license, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantA, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kVariantB, "single chapter proof", "-1", "-1"));
    ea.orEliminationBuilder.constructOrEliminationInRun();
    ASSERT_EQ(static_cast<int>(ea.orElimPendingPairs.size()), 1);

    const std::string minted = ea.orRuleCompiler.findOrMintOrOperator(
        std::vector<std::string>{"(=[u_1,u_2])", "(preorder[u_3,u_4,u_5,u_2])"}, 5);
    ASSERT_TRUE(minted == orName);
    ea.orEliminationBuilder.constructOrEliminationInRun();

    ASSERT_TRUE(ea.orElimPendingPairs.empty());
    const auto& last = ea.globalTheoremList.back();
    ASSERT_TRUE(std::get<0>(last) == std::string(kMerged));
    ASSERT_TRUE(std::get<1>(last) == std::string("or elimination"));
    const auto cit = ea.orElimCitedOrByMerged.find(kMerged);
    ASSERT_TRUE(cit != ea.orElimCitedOrByMerged.end());
    ASSERT_TRUE(cit->second == license);
}

namespace {
// A totality pre-split pair whose shared premise types nothing: m != n with
// the guards n <= m and m <= n, concluding 0 <= m (D-684).
const char* kUntypedVariantA =
    "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
    "(>[9,10]!(=[9,10])(>[](preorder[1,4,10,9])(preorder[1,4,2,9]))))";
const char* kUntypedVariantB =
    "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
    "(>[9,10]!(=[9,10])(>[](preorder[1,4,9,10])(preorder[1,4,2,9]))))";

/// Register the totality or theorem `9, 10 in N => 9 <= 10 or 10 <= 9` and
/// return its row.
std::string registerTotality(gl::tests::ProverFixture& ea) {
    const std::string orName = ea.orRuleCompiler.findOrMintOrOperator(
        std::vector<std::string>{"(preorder[u_1,u_2,u_3,u_4])", "(preorder[u_1,u_2,u_4,u_3])"}, 4);
    const std::string totality = "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])(" + orName + "[1,4,9,10]))))";
    const bool appended = ea.theoremPublisher.appendGlobalTheorem(totality, "single chapter proof", "-1", "-1");
    assert(appended && "registerTotality: the totality row is new");
    (void)appended;
    return totality;
}

/// Mark a statement known at main of the fixture's body.
void knowAtMain(gl::tests::ProverFixture& ea, const std::string& statement) {
    gl::upsertStatementKey(ea.body.intKnownStatements,
        gl::packStatementKey(ea.body.nameMap.encode(statement), gl::NameMap::MAIN_ID), true, false);
}
}

// A premise implies a membership through the compiled definitions: the
// typing itself, a slot of an operator on N (anchor -> NaturalNumbers ->
// fXYZ slot rule), an existence such as <= (9 * k = 10 types 9 and 10). An
// equality and a negation type nothing: (1) is the universe, N a subset.
TEST(or_elimination, premises_type_variable_through_definitions) {
    using Fx = gl::tests::OrEliminationBuilderFixture;
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string anchor = "(AnchorPeano[1,2,3,4,5,6])";
    const auto typed = [&](const std::vector<std::string>& premises, const char* v, const char* set) {
        return Fx::premisesTypeVariable(premises, std::string(v), std::string(set), ea.definitions);
    };
    ASSERT_TRUE(typed({anchor, "(in[9,1])"}, "9", "1"));
    ASSERT_FALSE(typed({anchor, "(in[9,1])"}, "10", "1"));
    ASSERT_TRUE(typed({anchor, "(in3[9,10,11,4])"}, "11", "1"));
    ASSERT_TRUE(typed({anchor, "(in3[9,10,11,4])"}, "9", "1"));
    ASSERT_TRUE(typed({anchor, "(preorder[1,5,9,10])"}, "10", "1"));
    ASSERT_TRUE(typed({anchor, "(preorder[1,5,9,10])"}, "9", "1"));
    ASSERT_FALSE(typed({anchor, "(preorder[1,5,9,10])"}, "11", "1"));
    ASSERT_FALSE(typed({anchor, "!(=[9,10])"}, "9", "1"));
    ASSERT_FALSE(typed({anchor, "(=[9,10])"}, "10", "1"));
    ASSERT_FALSE(typed({anchor, "!(preorder[1,5,9,10])"}, "9", "1"));
    // Without the anchor no slot rule is known.
    ASSERT_FALSE(typed({"(in3[9,10,11,4])"}, "11", "1"));
}

// The goal-block record holds the typings the goal block knows at main over
// the theorem's names, made when the row registers; the merge reads only the
// record, so a block discharged later is never reloaded (I-112). A row whose
// goal block is missing or discharged gets no new record.
TEST(or_elimination, goal_block_typings_are_recorded_at_registration) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kUntypedVariantA, "single chapter proof", "-1", "-1",
                                                        &ea.body));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kUntypedVariantB, "single chapter proof", "-1", "-1"));
    ASSERT_FALSE(ea.theoremPublisher.typingKnownAtGoalBlock(kUntypedVariantA, "(in[10,1])"));
    knowAtMain(ea, "(in[10,1])");
    knowAtMain(ea, "(in[77,1])");        // a block-local name, not the theorem's
    knowAtMain(ea, "(in3[9,10,11,4])");  // no membership
    const std::vector<std::string> typings =
        gl::TheoremPublisher::goalBlockMainTypings(ea.body, kUntypedVariantA);
    ASSERT_EQ(static_cast<int>(typings.size()), 1);
    ASSERT_TRUE(typings[0] == std::string("(in[10,1])"));
    // Knowledge the block gains is read only by a registration's record.
    ASSERT_FALSE(ea.theoremPublisher.typingKnownAtGoalBlock(kUntypedVariantA, "(in[10,1])"));
    ea.theoremPublisher.recordGoalBlockTypings(kUntypedVariantA, &ea.body);
    ASSERT_TRUE(ea.theoremPublisher.typingKnownAtGoalBlock(kUntypedVariantA, "(in[10,1])"));
    ASSERT_FALSE(ea.theoremPublisher.typingKnownAtGoalBlock(kUntypedVariantA, "(in[9,1])"));
    ASSERT_FALSE(ea.theoremPublisher.typingKnownAtGoalBlock(kUntypedVariantA, "(in[77,1])"));
    // A theorem whose chain has no goal block records nothing.
    ea.theoremPublisher.recordGoalBlockTypings(kUntypedVariantB, nullptr);
    ASSERT_FALSE(ea.theoremPublisher.typingKnownAtGoalBlock(kUntypedVariantB, "(in[10,1])"));
    // A discharged goal block is not read; the record made before stays.
    knowAtMain(ea, "(in[9,1])");
    ea.body.dischargedForever = true;
    ea.theoremPublisher.recordGoalBlockTypings(kUntypedVariantA, &ea.body);
    ea.body.dischargedForever = false;
    ASSERT_FALSE(ea.theoremPublisher.typingKnownAtGoalBlock(kUntypedVariantA, "(in[9,1])"));
    ASSERT_TRUE(ea.theoremPublisher.typingKnownAtGoalBlock(kUntypedVariantA, "(in[10,1])"));
}

// The totality merge of m != n, n <= m => 0 <= m and m != n, m <= n => 0 <= m:
// m != n types neither variable, so the merge waits until a variant's goal
// block knows both typings, and then states them in the guard's place.
TEST(or_elimination, untyped_merge_states_the_goal_block_typings) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string totality = registerTotality(ea);
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kUntypedVariantA, "single chapter proof", "-1", "-1",
                                                        &ea.body));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kUntypedVariantB, "single chapter proof", "-1", "-1",
                                                        &ea.body));
    // The drain records the goal block's typings at registration: none yet.
    ea.theoremPublisher.recordGoalBlockTypings(kUntypedVariantA, &ea.body);
    ea.theoremPublisher.recordGoalBlockTypings(kUntypedVariantB, &ea.body);
    ea.orEliminationBuilder.constructOrEliminationInRun();
    // No typing known: no merge; the occurrence of 9 and 10 in m != n is no typing.
    ASSERT_EQ(static_cast<int>(ea.orElimPendingPairs.size()), 1);
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList.back()) != std::string("or elimination"));

    knowAtMain(ea, "(in[9,1])");
    knowAtMain(ea, "(in[10,1])");
    // Variant A's goal block knew both typings when it registered (a tier
    // row's upgrade records again).
    ea.theoremPublisher.recordGoalBlockTypings(kUntypedVariantA, &ea.body);
    // A new row reopens the probe.
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kBridge, "single chapter proof", "-1", "-1"));
    ea.orEliminationBuilder.constructOrEliminationInRun();
    ASSERT_TRUE(ea.orElimPendingPairs.empty());
    const auto& last = ea.globalTheoremList.back();
    const std::string& merged = std::get<0>(last);
    ASSERT_TRUE(std::get<1>(last) == std::string("or elimination"));
    ASSERT_TRUE(merged.find("!(=[9,10])") != std::string::npos);
    ASSERT_TRUE(merged.find("(in[9,1])") != std::string::npos);
    ASSERT_TRUE(merged.find("(in[10,1])") != std::string::npos);
    ASSERT_TRUE(merged.find("(preorder[1,4,2,9])") != std::string::npos);
    ASSERT_TRUE(merged.find("!(=[9,10])") < merged.find("(in[9,1])"));
    ASSERT_TRUE(merged.find("(in[10,1])") < merged.find("(preorder[1,4,2,9])"));
    const auto cit = ea.orElimCitedOrByMerged.find(merged);
    ASSERT_TRUE(cit != ea.orElimCitedOrByMerged.end());
    ASSERT_TRUE(cit->second == totality);
}
