/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for `gl::tests::ProverFixture::appendGlobalTheorem` — the
///        `globalTheoremList` sink dedup (insert-if-absent on the theorem
///        string, first emission wins between first-class methods; a
///        first-class arrival upgrades an existing proved-not-broadcast
///        row in place).

#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"

#include "../prover.hpp"

TEST(theorem_sink_dedup, duplicate_append_is_dropped) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string thm =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(=[7,8])))";

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(thm, "single chapter proof", "-1", "-1"));
    // Same theorem string through a different emission path: dropped.
    ASSERT_FALSE(ea.theoremPublisher.appendGlobalTheorem(thm, "induction", "v1", "0"));
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 1);
    // First emission wins: the retained tuple keeps the first method label.
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList[0]) == std::string("single chapter proof"));
}

TEST(theorem_sink_dedup, distinct_theorems_both_land) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(a)", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(b)", "single chapter proof", "-1", "-1"));
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 2);
}

// Method-aware upgrade: a first-class registration replaces an existing
// proved-not-broadcast row in place — method, aux columns, recorded
// producer, and the tier's fullTheoremList mirror row — because the tier
// records a closure that never circulated, so a circulating derivation of
// the same theorem supersedes it. A tier arrival never demotes any row.
TEST(theorem_sink_dedup, tier_row_upgrades_to_first_class) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory poor;
    gl::Memory full;

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(t)", "proved not broadcast", "-1",
                                       "-1", &poor));
    ea.fullTheoremList.emplace_back("(t)", "proved not broadcast", "-1", "-1");
    // The in-run or scan marks a skipped tier row settled; the upgrade must
    // clear the mark so the first-class row is scannable as new.
    ea.orInRunScannedRows.insert("(t)");

    // The first-class arrival upgrades the row in place: no second row, the
    // method and producer flip, the tier mirror leaves, the or-scan mark
    // clears.
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(t)", "single chapter proof", "-1", "-1", &full));
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 1);
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList[0]) == std::string("single chapter proof"));
    ASSERT_TRUE(ea.globalTheoremProducers[0] == &full);
    ASSERT_TRUE(ea.fullTheoremList.empty());
    ASSERT_TRUE(ea.orInRunScannedRows.count("(t)") == 0);

    // Later duplicates of the upgraded row: dropped, first-class rules apply.
    ASSERT_FALSE(ea.theoremPublisher.appendGlobalTheorem("(t)", "induction", "v1", "0"));
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList[0]) == std::string("single chapter proof"));
}

// The tier is subordinate on both dedup sides: tier-after-tier and
// tier-after-first-class are both dropped, keeping the standing row.
TEST(theorem_sink_dedup, tier_arrival_never_lands_on_existing_row) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory p1;
    gl::Memory p2;

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(t)", "proved not broadcast", "-1",
                                       "-1", &p1));
    ASSERT_FALSE(ea.theoremPublisher.appendGlobalTheorem("(t)", "proved not broadcast", "-1",
                                        "-1", &p2));
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 1);
    ASSERT_TRUE(ea.globalTheoremProducers[0] == &p1);

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(u)", "single chapter proof", "-1", "-1", &p1));
    ASSERT_FALSE(ea.theoremPublisher.appendGlobalTheorem("(u)", "proved not broadcast", "-1",
                                        "-1", &p2));
    ASSERT_TRUE(std::get<1>(ea.globalTheoremList[1]) == std::string("single chapter proof"));
}

// Vacuous reversion: rows whose recorded producer (or a producer ancestor)
// carries mainContradiction leave globalTheoremList, globalTheoremStrings
// (a legitimate re-prove may re-append), and fullTheoremList, and are kept
// whole for the proof graph; rows of clean or producer-less paths stay.
TEST(theorem_sink_dedup, vacuous_producer_rows_are_reverted) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory clean;
    gl::Memory bad;
    gl::Memory badChild;
    ((badChild).parentMemory) = &bad;

    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(a)", "single chapter proof", "-1", "-1", &clean));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(b)", "single chapter proof", "-1", "-1", &bad));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(c)", "reformulated statement", "(b)",
                                       "-1", &badChild));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(d)", "or theorem", "-1", "-1"));
    ea.fullTheoremList.emplace_back("(b)", "single chapter proof", "-1", "-1");
    ea.fullTheoremList.emplace_back("(a)", "single chapter proof", "-1", "-1");

    // Nothing flagged: sweep is a no-op.
    ea.theoremPublisher.revertVacuousGlobalTheorems();
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 4);

    // Flag the producer: its own row AND its descendant's row leave.
    ((bad).mainContradiction) = true;
    ea.theoremPublisher.revertVacuousGlobalTheorems();
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 2);
    ASSERT_TRUE(std::get<0>(ea.globalTheoremList[0]) == std::string("(a)"));
    ASSERT_TRUE(std::get<0>(ea.globalTheoremList[1]) == std::string("(d)"));
    ASSERT_EQ(static_cast<int>(ea.globalTheoremProducers.size()), 2);
    ASSERT_EQ(static_cast<int>(ea.fullTheoremList.size()), 1);
    ASSERT_TRUE(std::get<0>(ea.fullTheoremList[0]) == std::string("(a)"));

    // The retracted rows are kept whole, in retraction order (the sweep walks
    // the list from its end), so their chapters can still be written.
    using Row = std::tuple<std::string, std::string, std::string, std::string>;
    ASSERT_EQ(static_cast<int>(ea.retractedVacuousTheorems.size()), 2);
    ASSERT_TRUE(ea.retractedVacuousTheorems[0]
                == Row("(c)", "reformulated statement", "(b)", "-1"));
    ASSERT_TRUE(ea.retractedVacuousTheorems[1]
                == Row("(b)", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(&ea.theoremPublisher.retractions() == &ea.retractedVacuousTheorems);

    // The dedup string is free again: a legitimate re-prove re-appends.
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(b)", "single chapter proof", "-1", "-1", &clean));
}

// Premise-contradiction vacuity certificate: contradictory heads on the same
// premise chain retire every theorem of that chain (including a third,
// non-contradictory head); an unrelated chain stays; the dedup string frees;
// the aligned producer vector and fullTheoremList follow.
TEST(theorem_sink_dedup, vacuous_premise_pairs_classified_out) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(>[1](a[1])(b[1]))", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(>[1](a[1])!(b[1]))", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(>[1](a[1])(c[1]))", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(>[1](d[1])(e[1]))", "single chapter proof", "-1", "-1"));
    ea.fullTheoremList.emplace_back("(>[1](a[1])(b[1]))", "single chapter proof", "-1", "-1");
    ea.fullTheoremList.emplace_back("(>[1](d[1])(e[1]))", "single chapter proof", "-1", "-1");

    const auto beforeRows = ea.globalTheoremList;
    const auto beforeArchive = ea.fullTheoremList;
    const auto preview = ea.theoremPublisher.classifyVacuousPremisePairs(false);
    ASSERT_EQ(preview.size(), size_t(3));
    ASSERT_TRUE(ea.globalTheoremList == beforeRows);
    ASSERT_TRUE(ea.fullTheoremList == beforeArchive);
    ASSERT_EQ(ea.globalTheoremProducers.size(), beforeRows.size());
    const auto vac = ea.theoremPublisher.classifyVacuousPremisePairs();
    ASSERT_TRUE(preview == vac);

    ASSERT_EQ(static_cast<int>(vac.size()), 3);
    ASSERT_TRUE(std::get<0>(vac[0]) == std::string("(>[1](a[1])(b[1]))"));
    ASSERT_TRUE(std::get<0>(vac[1]) == std::string("(>[1](a[1])!(b[1]))"));
    ASSERT_TRUE(std::get<0>(vac[2]) == std::string("(>[1](a[1])(c[1]))"));
    // Whole rows: the method and auxiliary columns travel with the theorem.
    ASSERT_TRUE(std::get<1>(vac[0]) == std::string("single chapter proof"));
    ASSERT_TRUE(std::get<2>(vac[0]) == std::string("-1"));
    ASSERT_TRUE(std::get<3>(vac[0]) == std::string("-1"));
    ASSERT_EQ(static_cast<int>(ea.globalTheoremList.size()), 1);
    ASSERT_TRUE(std::get<0>(ea.globalTheoremList[0])
                == std::string("(>[1](d[1])(e[1]))"));
    ASSERT_EQ(static_cast<int>(ea.globalTheoremProducers.size()), 1);
    ASSERT_EQ(static_cast<int>(ea.fullTheoremList.size()), 1);
    ASSERT_TRUE(std::get<0>(ea.fullTheoremList[0])
                == std::string("(>[1](d[1])(e[1]))"));
    // Dedup freed for the classified strings.
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(>[1](a[1])(b[1]))", "single chapter proof", "-1", "-1"));

    // No contradiction, no classification: a defined no-op.
    gl::tests::ProverFixture ea2(std::string("Peano"));
    ASSERT_TRUE(ea2.theoremPublisher.appendGlobalTheorem("(>[1](a[1])(b[1]))", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea2.theoremPublisher.appendGlobalTheorem("(>[1](a[1])(c[1]))", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea2.theoremPublisher.classifyVacuousPremisePairs().empty());
    ASSERT_EQ(static_cast<int>(ea2.globalTheoremList.size()), 2);
}

// A batch's vacuous rows join the proof-graph list after the existing rows,
// in record order; a row whose theorem the list already holds (a later
// non-vacuous proof) or that an earlier vacuous row added (retracted twice)
// is not added again.
TEST(theorem_sink_dedup, vacuous_rows_join_the_proof_graph_list) {
    using Row = std::tuple<std::string, std::string, std::string, std::string>;
    std::vector<Row> graph{
        Row("(a)", "single chapter proof", "-1", "-1"),
        Row("(b)", "single chapter proof", "-1", "-1")};
    const std::vector<Row> vacuous{
        Row("(v)", "reformulated statement", "(w)", "-1"),
        Row("(b)", "single chapter proof", "-1", "-1"),
        Row("(w)", "single chapter proof", "-1", "-1"),
        Row("(v)", "single chapter proof", "-1", "-1")};

    ASSERT_EQ(static_cast<int>(
        gl::TheoremPublisher::appendVacuousRowsToProofGraph(vacuous, graph)), 2);
    ASSERT_EQ(static_cast<int>(graph.size()), 4);
    ASSERT_TRUE(graph[0] == Row("(a)", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(graph[1] == Row("(b)", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(graph[2] == Row("(v)", "reformulated statement", "(w)", "-1"));
    ASSERT_TRUE(graph[3] == Row("(w)", "single chapter proof", "-1", "-1"));

    // No vacuous rows: a defined no-op.
    ASSERT_EQ(static_cast<int>(gl::TheoremPublisher::appendVacuousRowsToProofGraph(
        std::vector<Row>(), graph)), 0);
    ASSERT_EQ(static_cast<int>(graph.size()), 4);
}

// Every appended theorem receives the next publication position; a dropped
// duplicate keeps its position and an upgraded tier row moves to the position
// of its upgrade, the moment it became available to later proofs
// (D-769).
TEST(theorem_sink_dedup, publication_positions_follow_the_publication_order) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::Memory poor;
    gl::Memory full;
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(a)", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(t)", "proved not broadcast", "-1", "-1", &poor));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(b)", "single chapter proof", "-1", "-1"));
    const auto& positions = ea.theoremPublisher.publicationPositions();
    ASSERT_TRUE(positions.at("(a)") == 0);
    ASSERT_TRUE(positions.at("(t)") == 1);
    ASSERT_TRUE(positions.at("(b)") == 2);
    ASSERT_FALSE(ea.theoremPublisher.appendGlobalTheorem("(a)", "induction", "v1", "0"));
    ASSERT_TRUE(positions.at("(a)") == 0);
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(t)", "single chapter proof", "-1", "-1", &full));
    ASSERT_TRUE(positions.at("(t)") == 3);
    ASSERT_TRUE(positions.size() == 3);
}

// The barrier's drain gives the canonical reconstruction of a broadcast
// compact, the spelling the blocks' theorem lines cite, its own position when
// it has none (a reformulation's bound variables renumbered). The listed
// string and an already positioned spelling keep theirs
// (D-769).
TEST(theorem_sink_dedup, broadcast_spelling_receives_a_publication_position) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(a)", "single chapter proof", "-1", "-1"));
    const auto& positions = ea.theoremPublisher.publicationPositions();
    ea.theoremPublisher.recordBroadcast("(a)");
    ASSERT_TRUE(positions.at("(a)") == 0);
    ea.theoremPublisher.recordBroadcast("(a_renumbered)");
    ASSERT_TRUE(positions.at("(a_renumbered)") == 1);
    ea.theoremPublisher.recordBroadcast("(a_renumbered)");
    ASSERT_TRUE(positions.at("(a_renumbered)") == 1);
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(b)", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(positions.at("(b)") == 2);
    ASSERT_TRUE(positions.size() == 3);
}

TEST(theorem_sink_dedup, theorem_publisher_non_append_epoch_tracks_upgrades_and_retractions) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const uint64_t e0 = ea.theoremPublisher.nonAppendMutationEpoch();
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(>[1](a[1])(b[1]))", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(>[1](c[1])(d[1]))", "proved not broadcast", "-1", "-1"));
    // Plain appends do not bump the non-append mutation epoch.
    ASSERT_EQ(ea.theoremPublisher.nonAppendMutationEpoch(), e0);

    // Upgrading a proved-not-broadcast row bumps the epoch.
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(>[1](c[1])(d[1]))", "single chapter proof", "-1", "-1"));
    const uint64_t e1 = ea.theoremPublisher.nonAppendMutationEpoch();
    ASSERT_TRUE(e1 > e0);

    // Vacuous premise-pair classification with removal bumps the epoch; preview does not.
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(>[1](a[1])!(b[1]))", "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.classifyVacuousPremisePairs(false).size() == 2);
    ASSERT_EQ(ea.theoremPublisher.nonAppendMutationEpoch(), e1);
    ASSERT_TRUE(ea.theoremPublisher.classifyVacuousPremisePairs(true).size() == 2);
    const uint64_t e2 = ea.theoremPublisher.nonAppendMutationEpoch();
    ASSERT_TRUE(e2 > e1);

    // Producer-flag vacuous retraction bumps the epoch.
    gl::Memory badProducer;
    badProducer.mainContradiction = true;
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem("(>[1](e[1])(f[1]))", "single chapter proof", "-1", "-1", &badProducer));
    ea.theoremPublisher.revertVacuousGlobalTheorems();
    const uint64_t e3 = ea.theoremPublisher.nonAppendMutationEpoch();
    ASSERT_TRUE(e3 > e2);

    // Compression filtering bumps the epoch iff rows are removed.
    ea.theoremPublisher.retainCompressionSurvivors({ "(>[1](c[1])(d[1]))" }, {});
    ASSERT_EQ(ea.theoremPublisher.nonAppendMutationEpoch(), e3);
    ea.theoremPublisher.retainCompressionSurvivors({}, {});
    ASSERT_TRUE(ea.theoremPublisher.nonAppendMutationEpoch() > e3);
}
