/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the cross-chapter theorem-usage graph
///        (D-276).
///
/// @details
/// Direct coverage for `gl::TheoremUsageGraph` (`clear` /
/// `addEdgesFromStack` / `theoremsReaching`) plus the chapter walk: with a
/// committed edge U -> T and the current chapter theorem T, a
/// `theorem`-tagged line citing U is inadmissible and an alternative line
/// wins; with an empty graph — or the check disabled via an empty
/// `exportCurrentChapterTheorem` — the theorem leaf is emitted. The walk's
/// bottom-up settle, its emission, the degraded chapter and the switch into
/// the conclusion's own contradiction block are covered directly.

#include "../memory.hpp"
#include <algorithm>
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "theorem_usage_graph_fixture.hpp"
#include "proof_reconstructor_fixture.hpp"

#include "../prover.hpp"

TEST(theorem_usage_graph, add_edges_all_citation_channels) {
    // One synthetic chapter of theorem "T" exercising every citation
    // channel plus a non-citation row that must contribute nothing.
    gl::TheoremUsageGraph g;
    std::vector<std::vector<std::string>> rows;
    rows.push_back({ "(U1)", "main", "theorem" });
    rows.push_back({ "(T)", "main", "reformulated from", "(U2)", "main" });
    rows.push_back({ "(T)", "main", "incubator back reformulation", "(U3)", "main" });
    rows.push_back({ "(T)", "main", "or theorem",
                     "(U4)", "main", "(U5)", "main" });
    rows.push_back({ "(X)", "main", "implication", "(RULE)", "main",
                     "(PREM)", "main" });   // not a commit channel
    g.addEdgesFromStack("(T)", rows);

    const std::set<std::string>& out = gl::tests::TheoremUsageGraphFixture::edges(g).at("(T)");
    ASSERT_TRUE(out.size() == 5);
    ASSERT_TRUE(out.count("(U1)") == 1);
    ASSERT_TRUE(out.count("(U2)") == 1);
    ASSERT_TRUE(out.count("(U3)") == 1);
    ASSERT_TRUE(out.count("(U4)") == 1);
    ASSERT_TRUE(out.count("(U5)") == 1);
    ASSERT_TRUE(out.count("(RULE)") == 0);
}

TEST(theorem_usage_graph, add_edges_unions_across_chapter_files) {
    // Induction triads call addEdgesFromStack once per file under one
    // theorem node — edges must union, not replace.
    gl::TheoremUsageGraph g;
    g.addEdgesFromStack("(T)", { { "(U1)", "main", "theorem" } });
    g.addEdgesFromStack("(T)", { { "(U2)", "main", "theorem" } });
    ASSERT_TRUE(gl::tests::TheoremUsageGraphFixture::edges(g).at("(T)").size() == 2);
}

TEST(theorem_usage_graph, theorems_reaching_self_direct_transitive_negative) {
    gl::TheoremUsageGraph g;
    g.addEdgesFromStack("(A)", { { "(B)", "main", "theorem" } });
    g.addEdgesFromStack("(B)", { { "(C)", "main", "theorem" } });

    const std::set<std::string> toA = g.theoremsReaching("(A)");
    ASSERT_EQ(toA, std::set<std::string>{ "(A)" });              // self only
    const std::set<std::string> toX = g.theoremsReaching("(X)");
    ASSERT_EQ(toX, std::set<std::string>{ "(X)" });              // node without edges
    const std::set<std::string> toB = g.theoremsReaching("(B)");
    ASSERT_EQ(toB, (std::set<std::string>{ "(A)", "(B)" }));     // direct
    const std::set<std::string> toC = g.theoremsReaching("(C)");
    ASSERT_EQ(toC, (std::set<std::string>{ "(A)", "(B)", "(C)" })); // transitive
    ASSERT_EQ(toC.count("(Z)"), std::size_t{0});                  // unknown theorem
}

TEST(theorem_usage_graph, clear_drops_all_edges) {
    gl::TheoremUsageGraph g;
    g.addEdgesFromStack("(A)", { { "(B)", "main", "theorem" } });
    ASSERT_TRUE(!gl::tests::TheoremUsageGraphFixture::edges(g).empty());
    g.clear();
    ASSERT_TRUE(gl::tests::TheoremUsageGraphFixture::edges(g).empty());
    ASSERT_EQ(g.theoremsReaching("(B)"), std::set<std::string>{ "(B)" });
}

TEST(theorem_usage_graph, buildstack_rejects_cycle_closing_theorem_leaf) {
    // Behavioral test for the cross-chapter admissibility check of the
    // chapter walk, modeled on the originMap synthesis of
    // equi_reshuffle.buildstack_never_cites_a_cycle_through_repeated_lines.
    //
    //   Head A has two implication lines, recorded in this order:
    //     C1: deps = {U}  — U is a proven theorem whose chapter (already
    //                       exported) reaches the current theorem T
    //     C2: deps = {F}  — broadcast foundation
    //   U's sole origin is a `theorem` leaf (empty deps).
    //
    // Phase 1 — check ARMED (current theorem "T", committed edge U -> T):
    //   U's theorem leaf is inadmissible (U reaches T), so U never settles,
    //   C1 never completes and A settles with C2. The final stack cites F
    //   and never U.
    //
    // Phase 2 — empty graph, same current theorem: the theorem leaf is
    //   admissible and C1, recorded first, closes with first lines and wins.
    //
    // Phase 3 — edge present but current theorem EMPTY: check disabled,
    //   C1 wins (findEnds / direct-caller behavior).
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const gl::ExpressionWithValidity A("A", "main");
    const gl::ExpressionWithValidity U("U", "main");
    const gl::ExpressionWithValidity F("FOUNDATION", "main");
    const int64_t kA = gl::mintOriginKey(((mb).originInterner), A.original, A.validityName);
    const int64_t kU = gl::mintOriginKey(((mb).originInterner), U.original, U.validityName);
    const int64_t kF = gl::mintOriginKey(((mb).originInterner), F.original, F.validityName);
    ((mb).exprOriginMap).assignRun(kA, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::implication, {kU}),   // C1 — theorem-leaf dep
        gl::IdOrigin(gl::OriginTag::implication, {kF}),   // C2 — foundation dep
    });
    ((mb).exprOriginMap).assignRun(kU, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::theorem, {}),         // the citation leaf
    });
    ((mb).exprOriginMap).assignRun(kF, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::broadcast, {}),       // early-return, no row
    });

    auto runBuild = [&]() {
        std::vector<std::vector<std::string>> stack;
        std::set<gl::ExpressionWithValidity> covered;
        ana.proofReconstructor.buildStack(mb, A, stack, covered);
        return stack;
    };
    auto hasRow = [](const std::vector<std::vector<std::string>>& stack,
                     const std::string& head, const std::string& dep0) {
        for (const auto& row : stack) {
            if (row.size() >= 4 && row[0] == head && row[3] == dep0) return true;
            if (dep0.empty() && row.size() >= 3 && row[0] == head) return true;
        }
        return false;
    };

    // Phase 1 — armed: U's chapter reaches T, citing U must lose.
    ana.exportCurrentChapterTheorem = "T";
    ana.exportTheoremUsage.clear();
    ana.exportTheoremUsage.addEdgesFromStack("U", { { "T", "main", "theorem" } });
    std::vector<std::vector<std::string>> armed = runBuild();
    ASSERT_TRUE(hasRow(armed, "A", "FOUNDATION"));   // C2 chosen
    ASSERT_FALSE(hasRow(armed, "A", "U"));           // C1 rejected
    ASSERT_FALSE(hasRow(armed, "U", ""));            // no U row at all

    // Phase 2 — empty graph: theorem leaf admissible, C1 wins.
    ana.exportTheoremUsage.clear();
    std::vector<std::vector<std::string>> emptyGraph = runBuild();
    ASSERT_TRUE(hasRow(emptyGraph, "A", "U"));
    ASSERT_TRUE(hasRow(emptyGraph, "U", ""));        // the theorem leaf row

    // Phase 3 — edge present, check disabled by empty current theorem.
    ana.exportTheoremUsage.addEdgesFromStack("U", { { "T", "main", "theorem" } });
    ana.exportCurrentChapterTheorem.clear();
    std::vector<std::vector<std::string>> disabled = runBuild();
    ASSERT_TRUE(hasRow(disabled, "A", "U"));
    ASSERT_TRUE(hasRow(disabled, "U", ""));

    // A later reformulation U already has the fixed obligation U -> T.
    // Seeding that obligation before T's walk must reject the tempting U
    // theorem leaf even though U's synthetic chapter is not written yet.
    ana.exportCurrentChapterTheorem = "T";
    ana.exportTheoremUsage.clear();
    ana.exportTheoremUsage.addEdgesFromStack("U",
        {{"U", "main", "reformulated from", "T", "main"}});
    ASSERT_EQ(ana.exportTheoremUsage.theoremsReaching("T").count("U"), std::size_t{1});
    ASSERT_EQ(ana.exportTheoremUsage.theoremsReaching("U").count("T"), std::size_t{0});
    const auto fixedReformulation = runBuild();
    ASSERT_TRUE(hasRow(fixedReformulation, "A", "FOUNDATION"));
    ASSERT_FALSE(hasRow(fixedReformulation, "A", "U"));
    ASSERT_FALSE(hasRow(fixedReformulation, "U", ""));
}

TEST(theorem_usage_graph, buildstack_contradiction_fallback_requires_twin_record) {
    // Behavioral test for the D-51 resolution guard
    // (`contradictionLbHoldsRecord`): a conclusion the block does not derive
    // is walked in its `__contradiction__` twin ONLY when the twin actually
    // holds an origin record for it.
    //
    //   Head (P)'s single line cites U, whose sole origin is a `theorem` leaf
    //   made inadmissible by an armed usage graph (U's chapter reaches the
    //   current theorem T) — so (P) never settles in the block. A twin child
    //   keyed "__contradiction__!(P)" hangs off the root LB.
    //
    // Phase 1 — twin WITHOUT a record for (P): the guard refuses the switch;
    //   the walk writes the degraded chapter ((P) citing U) and returns false.
    //
    // Phase 2 — twin WITH a record for (P) (discharge shape citing a
    //   broadcast-founded fact): the guard admits the switch and the walk
    //   resolves inside the twin, returning true with the twin's row cited.
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const gl::ExpressionWithValidity P("(P)", "main");
    const int64_t kP = gl::mintOriginKey(((mb).originInterner), P.original, P.validityName);
    const int64_t kU = gl::mintOriginKey(((mb).originInterner), "U", "main");
    ((mb).exprOriginMap).assignRun(kP, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::implication, {kU}),
    });
    ((mb).exprOriginMap).assignRun(kU, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::theorem, {}),
    });
    ana.exportCurrentChapterTheorem = "T";
    ana.exportTheoremUsage.clear();
    ana.exportTheoremUsage.addEdgesFromStack("U", { { "T", "main", "theorem" } });

    gl::Memory* twin = ana.lbStore.create<gl::Memory>();
    ((*(twin)).parentMemory) = &mb;
    twin->setExprKey("__contradiction__!(P)");
    ana.simpleMapStore.linkChild(&mb, "__contradiction__!(P)", twin);

    auto runBuild = [&](bool& ok) {
        std::vector<std::vector<std::string>> stack;
        std::set<gl::ExpressionWithValidity> covered;
        ok = ana.proofReconstructor.buildStack(mb, P, stack, covered);
        return stack;
    };

    // Phase 1 — no record in the twin: the guard refuses, the walk reaches
    // the degraded front()-emit instead of the twin's no-origin assert.
    bool ok1 = true;
    std::vector<std::vector<std::string>> degraded = runBuild(ok1);
    ASSERT_FALSE(ok1);
    ASSERT_TRUE(!degraded.empty());
    ASSERT_EQ(degraded.front()[0], std::string("(P)"));
    ASSERT_EQ(degraded.front()[2], std::string("implication"));

    // Phase 2 — record present: the guard admits the switch, resolution
    // happens inside the twin ((P) row carries the contradiction tag).
    const int64_t kPt = gl::mintOriginKey(((*(twin)).originInterner), P.original, P.validityName);
    const int64_t kFt = gl::mintOriginKey(((*(twin)).originInterner), "FOUNDATION", "main");
    ((*(twin)).exprOriginMap).assignRun(kPt, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::contradiction, {kFt}),
    });
    ((*(twin)).exprOriginMap).assignRun(kFt, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::broadcast, {}),
    });
    bool ok2 = false;
    std::vector<std::vector<std::string>> resolved = runBuild(ok2);
    ASSERT_TRUE(ok2);
    bool twinRow = false;
    for (const auto& row : resolved) {
        if (row.size() >= 4 && row[0] == "(P)" && row[2] == "contradiction"
            && row[3] == "FOUNDATION") {
            twinRow = true;
        }
    }
    ASSERT_TRUE(twinRow);

    ana.proofGridBuilder.destroyGrid();  // deletes the twin child + clears the grid links
}

namespace {
// A goal copied to main from an induction leaf (D-519),
// whose leaf dependency main re-derived from that copy:
//   (P)@main <- induction scope <- (P)@leaf
//   (P)@leaf <- equality1       <- (Q)@leaf
//   (Q)@main <- equality1       <- (P)@main
//   (Q)@leaf <- broadcast
// Lifting the leaf's dependency to (Q)@main closes a cycle through (P)@main.
const std::string kInductionLeaf = "main_boundary_is_q_w";

void seedInductionCopyRecords(gl::Memory& mb) {
    const auto key = [&](const char* expression, const std::string& scope) {
        return gl::mintOriginKey(mb.originInterner, expression, scope);
    };
    mb.exprOriginMap.assignRun(key("(P)", "main"), std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::inductionScope, {key("(P)", kInductionLeaf)})});
    mb.exprOriginMap.assignRun(key("(P)", kInductionLeaf), std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::equality1, {key("(Q)", kInductionLeaf)})});
    mb.exprOriginMap.assignRun(key("(Q)", "main"), std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::equality1, {key("(P)", "main")})});
    mb.exprOriginMap.assignRun(key("(Q)", kInductionLeaf), std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::broadcast, {})});
}
}

namespace {
/// Record one history run of @p expression at @p scope in @p mb.
void recordRun(gl::Memory& mb, const std::string& expression, const std::string& scope,
               const std::vector<gl::IdOrigin>& lines) {
    mb.exprOriginMap.assignRun(gl::mintOriginKey(mb.originInterner, expression, scope), lines);
}

/// The packed origin key of @p expression at `main` in @p mb.
int64_t mainKey(gl::Memory& mb, const std::string& expression) {
    return gl::mintOriginKey(mb.originInterner, expression, "main");
}

/// Whether @p rows holds the row head / scope / tag / first dependency.
bool hasRow(const std::vector<std::vector<std::string>>& rows, const std::string& head,
            const std::string& tag, const std::string& dependency) {
    return std::any_of(rows.begin(), rows.end(), [&](const std::vector<std::string>& row) {
        return row.size() >= 3 && row[0] == head && row[2] == tag
            && (dependency.empty() ? row.size() == 3 : row.size() >= 5 && row[3] == dependency);
    });
}
}

// The conclusion's own reductio (D-51): the induction-copy records derive
// nothing at the shallowest scopes (the leaf's dependency lifts to a copy of
// the conclusion), so the walk of (P)@main runs in the twin that assumed
// !(P) and holds the record.
TEST(theorem_usage_graph, buildstack_conclusion_switches_into_its_twin) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    seedInductionCopyRecords(mb);
    gl::Memory* twin = ana.lbStore.create<gl::Memory>();
    twin->parentMemory = &mb;
    twin->setExprKey("__contradiction__!(P)");
    ana.simpleMapStore.linkChild(&mb, "__contradiction__!(P)", twin);
    const int64_t kFoundation = gl::mintOriginKey(twin->originInterner, "FOUNDATION", "main");
    twin->exprOriginMap.assignRun(gl::mintOriginKey(twin->originInterner, "(P)", "main"),
        std::vector<gl::IdOrigin>{ gl::IdOrigin(gl::OriginTag::contradiction, {kFoundation}) });
    twin->exprOriginMap.assignRun(kFoundation,
        std::vector<gl::IdOrigin>{ gl::IdOrigin(gl::OriginTag::broadcast, {}) });

    using F = gl::tests::ProofReconstructorFixture;
    ASSERT_TRUE(F::contradictionLbHoldsRecord(ana.proofReconstructor, *twin,
        gl::ExpressionWithValidity("(P)", "main")));
    const auto settled = F::settle(ana.proofReconstructor, mb, gl::ExpressionWithValidity("(P)", "main"), false);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(P)", "main")), -1);

    std::vector<std::vector<std::string>> stack;
    std::set<gl::ExpressionWithValidity> covered;
    ASSERT_TRUE(ana.proofReconstructor.buildStack(mb,
        gl::ExpressionWithValidity("(P)", "main"), stack, covered));
    ASSERT_TRUE(hasRow(stack, "(P)", "contradiction", "FOUNDATION"));

    ana.proofGridBuilder.destroyGrid();
}

// Only the conclusion switches into a contradiction block: a dependency the
// block does not derive is never taken from another block's reductio, even
// when a twin holds a record for it.
TEST(theorem_usage_graph, buildstack_dependency_is_never_resolved_in_a_twin) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int64_t kD = mainKey(mb, "(D)");
    const int64_t kE = mainKey(mb, "(E)");
    recordRun(mb, "(A)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kD}) });
    recordRun(mb, "(D)", "main", { gl::IdOrigin(gl::OriginTag::equality1, {kE}) });
    recordRun(mb, "(E)", "main", { gl::IdOrigin(gl::OriginTag::equality1, {kD}) });
    gl::Memory* twin = ana.lbStore.create<gl::Memory>();
    twin->parentMemory = &mb;
    twin->setExprKey("__contradiction__!(D)");
    ana.simpleMapStore.linkChild(&mb, "__contradiction__!(D)", twin);
    const int64_t kSeed = gl::mintOriginKey(twin->originInterner, "!(D)", "main");
    twin->exprOriginMap.assignRun(gl::mintOriginKey(twin->originInterner, "(D)", "main"),
        std::vector<gl::IdOrigin>{ gl::IdOrigin(gl::OriginTag::contradiction, {kSeed}) });
    twin->exprOriginMap.assignRun(kSeed,
        std::vector<gl::IdOrigin>{ gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });

    std::vector<std::vector<std::string>> stack;
    std::set<gl::ExpressionWithValidity> covered;
    ASSERT_FALSE(ana.proofReconstructor.buildStack(mb,
        gl::ExpressionWithValidity("(A)", "main"), stack, covered));
    ASSERT_TRUE(hasRow(stack, "(A)", "implication", "(D)"));
    ASSERT_TRUE(hasRow(stack, "(D)", "equality1", "(E)"));
    ASSERT_FALSE(hasRow(stack, "(D)", "contradiction", "!(D)"));
    ASSERT_FALSE(hasRow(stack, "!(D)", "task formulation", ""));

    ana.proofGridBuilder.destroyGrid();
}

// Without a twin the shallowest-scope walk of the same records derives
// nothing, and the chapter walk's retry cites the leaf's dependency inside
// the induction scope, where its own record derives it.
TEST(theorem_usage_graph, chapter_retry_cites_an_induction_leaf_dependency_in_its_scope) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    seedInductionCopyRecords(mb);
    const gl::ExpressionWithValidity goal("(P)", "main");

    std::vector<std::vector<std::string>> plain;
    std::set<gl::ExpressionWithValidity> plainCovered;
    ASSERT_FALSE(ana.proofReconstructor.buildStack(mb, goal, plain, plainCovered));

    std::vector<std::vector<std::string>> rows;
    std::set<gl::ExpressionWithValidity> covered;
    ASSERT_TRUE(ana.proofReconstructor.buildChapterStack(mb, goal, rows, covered));
    const auto hasScopedRow = [&](const std::string& head, const std::string& scope,
                                  const std::string& tag, const std::string& dependency,
                                  const std::string& dependencyScope) {
        return std::any_of(rows.begin(), rows.end(), [&](const std::vector<std::string>& row) {
            return row.size() >= 5 && row[0] == head && row[1] == scope && row[2] == tag
                && row[3] == dependency && row[4] == dependencyScope;
        });
    };
    ASSERT_TRUE(hasScopedRow("(P)", "main", "induction scope", "(P)", kInductionLeaf));
    ASSERT_TRUE(hasScopedRow("(P)", kInductionLeaf, "equality1", "(Q)", kInductionLeaf));
    ASSERT_TRUE(std::none_of(rows.begin(), rows.end(), [](const std::vector<std::string>& row) {
        return row[0] == "(Q)" && row[1] == "main";
    }));
}

// ---------------------------------------------------------------------------
// The bottom-up settle
// ---------------------------------------------------------------------------

// A statement keeps its first recorded line when that line closes through
// first lines, even where a later line rests on a shorter derivation: (A)'s
// first line runs through (B) and (C), its second cites the foundation
// directly.
TEST(theorem_usage_graph, settle_keeps_the_first_line_that_closes) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int64_t kB = mainKey(mb, "(B)");
    const int64_t kC = mainKey(mb, "(C)");
    const int64_t kF = mainKey(mb, "(F)");
    recordRun(mb, "(A)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kB}),
                                   gl::IdOrigin(gl::OriginTag::implication, {kF}) });
    recordRun(mb, "(B)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kC}) });
    recordRun(mb, "(C)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kF}) });
    recordRun(mb, "(F)", "main", { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });

    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity A("(A)", "main");
    const auto settled = F::settle(ana.proofReconstructor, mb, A, false);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(F)", "main")), 0);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(C)", "main")), 1);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(B)", "main")), 2);
    ASSERT_EQ(F::round(settled, A), 3);

    std::vector<std::vector<std::string>> rows;
    std::set<gl::ExpressionWithValidity> covered;
    F::emitSettled(settled, A, rows, covered);
    ASSERT_EQ(rows.size(), 4u);
    ASSERT_TRUE(hasRow(rows, "(A)", "implication", "(B)"));
    ASSERT_FALSE(hasRow(rows, "(A)", "implication", "(F)"));
    ASSERT_TRUE(hasRow(rows, "(B)", "implication", "(C)"));
    ASSERT_TRUE(hasRow(rows, "(C)", "implication", "(F)"));
}

// A later line is admitted only where the earlier ones do not close: (A)'s
// first line cites (B), whose only line cites (A) back, so phase 0 settles
// neither; phase 1 admits (A)'s second line. (D)'s first line cites a
// statement without records, so (D) settles with its second line in phase 1,
// and (E), whose only line cites (D), follows it.
TEST(theorem_usage_graph, settle_admits_a_later_line_only_where_the_earlier_ones_do_not_close) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int64_t kA = mainKey(mb, "(A)");
    const int64_t kB = mainKey(mb, "(B)");
    const int64_t kD = mainKey(mb, "(D)");
    const int64_t kE = mainKey(mb, "(E)");
    const int64_t kF = mainKey(mb, "(F)");
    const int64_t kMissing = mainKey(mb, "(M)");
    recordRun(mb, "(R)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kA, kE}) });
    recordRun(mb, "(A)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kB}),
                                   gl::IdOrigin(gl::OriginTag::implication, {kF}) });
    recordRun(mb, "(B)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kA}) });
    recordRun(mb, "(E)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kD}) });
    recordRun(mb, "(D)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kMissing}),
                                   gl::IdOrigin(gl::OriginTag::implication, {kF}) });
    recordRun(mb, "(F)", "main", { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });

    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity R("(R)", "main");
    const auto settled = F::settle(ana.proofReconstructor, mb, R, false);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(M)", "main")), -1);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(F)", "main")), 0);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(A)", "main")), 1);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(D)", "main")), 1);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(E)", "main")), 2);
    ASSERT_EQ(F::round(settled, R), 3);

    std::vector<std::vector<std::string>> rows;
    std::set<gl::ExpressionWithValidity> covered;
    ASSERT_TRUE(ana.proofReconstructor.buildStack(mb, R, rows, covered));
    ASSERT_TRUE(hasRow(rows, "(A)", "implication", "(F)"));
    ASSERT_FALSE(hasRow(rows, "(A)", "implication", "(B)"));
    ASSERT_TRUE(hasRow(rows, "(D)", "implication", "(F)"));
    ASSERT_TRUE(hasRow(rows, "(E)", "implication", "(D)"));
    ASSERT_TRUE(std::none_of(rows.begin(), rows.end(), [](const std::vector<std::string>& row) {
        return row[0] == "(B)";
    }));
}

// The shape that made the backtracking walk explode once known facts kept
// their history lines: every statement of a chain has its original equality
// line, recorded first, and six later re-derivations through statements
// derived from the next statement of the chain, whose derivation runs back
// through it. Each statement settles with its original line, recorded
// first, one round after its predecessor; no re-derivation is ever admitted,
// and nothing is searched.
TEST(theorem_usage_graph, settle_keeps_original_lines_under_cyclic_rederivations) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int chain = 24;
    const int rederivations = 6;
    const auto statement = [](int k) { return "(S" + std::to_string(k) + ")"; };
    const auto via = [](int k, int j) { return "(T" + std::to_string(k) + "_" + std::to_string(j) + ")"; };
    recordRun(mb, statement(0), "main", { gl::IdOrigin(gl::OriginTag::broadcast, {}) });
    for (int k = 1; k <= chain; ++k) {
        std::vector<gl::IdOrigin> lines{ gl::IdOrigin(gl::OriginTag::equality1, {mainKey(mb, statement(k - 1))}) };
        for (int j = 1; j <= rederivations; ++j) {
            lines.push_back(gl::IdOrigin(gl::OriginTag::implication, {mainKey(mb, via(k, j))}));
            const std::string next = statement(k < chain ? k + 1 : k);
            recordRun(mb, via(k, j), "main", { gl::IdOrigin(gl::OriginTag::implication, {mainKey(mb, next)}) });
        }
        recordRun(mb, statement(k), "main", lines);
    }

    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity top(statement(chain), "main");
    const auto settled = F::settle(ana.proofReconstructor, mb, top, false);
    for (int k = 1; k <= chain; ++k) {
        const gl::ExpressionWithValidity key(statement(k), "main");
        ASSERT_EQ(F::round(settled, key), k);
        ASSERT_EQ(F::chosenTag(settled, key), std::string("equality1"));
    }

    std::vector<std::vector<std::string>> rows;
    std::set<gl::ExpressionWithValidity> covered;
    ASSERT_TRUE(ana.proofReconstructor.buildStack(mb, top, rows, covered));
    ASSERT_EQ(rows.size(), static_cast<std::size_t>(chain));
    for (const std::vector<std::string>& row : rows) ASSERT_EQ(row[2], std::string("equality1"));
}

// A chapter goal never settles, so a line citing it is never chosen: (A), a
// dependency of the conclusion (R), settles with its second line. A
// dependency shared by two lines of the chosen derivation gets one row.
TEST(theorem_usage_graph, settle_never_justifies_a_chapter_goal) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int64_t kGoal = mainKey(mb, "(G)");
    const int64_t kA = mainKey(mb, "(A)");
    const int64_t kB = mainKey(mb, "(B)");
    const int64_t kC = mainKey(mb, "(C)");
    const int64_t kF = mainKey(mb, "(F)");
    recordRun(mb, "(R)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kA}) });
    recordRun(mb, "(A)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kGoal}),
                                   gl::IdOrigin(gl::OriginTag::implication, {kB, kC}) });
    recordRun(mb, "(G)", "main", { gl::IdOrigin(gl::OriginTag::theorem, {}) });
    recordRun(mb, "(B)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kF}) });
    recordRun(mb, "(C)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kF}) });
    recordRun(mb, "(F)", "main", { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });

    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity R("(R)", "main");
    const gl::ExpressionWithValidity A("(A)", "main");
    const gl::ExpressionWithValidity goal("(G)", "main");
    gl::ProofReconstructor::clearChapterGoals();
    gl::ProofReconstructor::enterChapterGoal(goal);
    const auto settled = F::settle(ana.proofReconstructor, mb, R, false);
    std::vector<std::vector<std::string>> rows;
    std::set<gl::ExpressionWithValidity> covered;
    const bool derived = ana.proofReconstructor.buildStack(mb, R, rows, covered);
    gl::ProofReconstructor::leaveChapterGoal(goal);

    ASSERT_EQ(F::round(settled, goal), -1);
    ASSERT_EQ(F::round(settled, A), 2);
    ASSERT_EQ(F::round(settled, R), 3);
    ASSERT_TRUE(derived);
    ASSERT_TRUE(hasRow(rows, "(R)", "implication", "(A)"));
    ASSERT_TRUE(hasRow(rows, "(A)", "implication", "(B)"));
    ASSERT_FALSE(hasRow(rows, "(A)", "implication", "(G)"));
    ASSERT_EQ(std::count_if(rows.begin(), rows.end(), [](const std::vector<std::string>& row) {
        return row[0] == "(F)";
    }), 1);
}

// The conclusion's only line cites T, a rule with the chapter theorem's text.
// Whether T is held as an earlier batch's theorem (`externally provided
// theorem`) or as this batch's `theorem`, the line cites the chapter's
// theorem: it is not read (D-715) and the conclusion does not settle. A
// chapter citing its own theorem's text is a usage cycle for the verifier,
// whichever batch proved that text first (D-735).
TEST(theorem_usage_graph, settle_never_cites_an_earlier_batch_s_identical_theorem) {
    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity C("(C)", "main");
    const gl::ExpressionWithValidity T("T", "main");
    for (const bool earlier : { true, false }) {
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        const int64_t kT = mainKey(mb, "T");
        const int64_t kF = mainKey(mb, "(F)");
        recordRun(mb, "(C)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kT, kF}) });
        recordRun(mb, "T", "main", { gl::IdOrigin(earlier ? gl::OriginTag::externallyProvidedTheorem
                                                          : gl::OriginTag::theorem, {}) });
        recordRun(mb, "(F)", "main", { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });
        gl::ProofReconstructor::clearChapterGoals();
        ana.exportTheoremUsage.clear();
        ana.exportCurrentChapterTheorem = "T";
        gl::ProofReconstructor::enterChapterGoal(T);
        const auto settled = F::settle(ana.proofReconstructor, mb, C, false);
        ASSERT_TRUE(F::round(settled, C) < 0);
        gl::ProofReconstructor::leaveChapterGoal(T);
    }
}

// The conclusion reads only the lines recorded before its own theorem came
// back as a rule (D-715). (C)'s first line needs (B),
// which settles only in phase 2 with its third line. Its second line is the
// chapter's theorem T applied to a premise. Its third line cites (L), a
// theorem proved later: a leaf that settles at once, so in phase 2 it would
// close before the first line does. The walk never reads the third line and
// keeps the first. With no chapter theorem the check is off and the second
// line, whose theorem leaf is then admissible, closes first.
TEST(theorem_usage_graph, settle_reads_the_conclusion_only_up_to_its_own_theorem) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int64_t kB = mainKey(mb, "(B)");
    const int64_t kT = mainKey(mb, "T");
    const int64_t kL = mainKey(mb, "(L)");
    const int64_t kF = mainKey(mb, "(F)");
    const int64_t kMissing1 = mainKey(mb, "(M1)");
    const int64_t kMissing2 = mainKey(mb, "(M2)");
    recordRun(mb, "(C)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kB}),
                                   gl::IdOrigin(gl::OriginTag::implication, {kT, kF}),
                                   gl::IdOrigin(gl::OriginTag::implication, {kL}) });
    recordRun(mb, "(B)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kMissing1}),
                                   gl::IdOrigin(gl::OriginTag::implication, {kMissing2}),
                                   gl::IdOrigin(gl::OriginTag::implication, {kF}) });
    recordRun(mb, "T", "main", { gl::IdOrigin(gl::OriginTag::theorem, {}) });
    recordRun(mb, "(L)", "main", { gl::IdOrigin(gl::OriginTag::theorem, {}) });
    recordRun(mb, "(F)", "main", { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });

    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity C("(C)", "main");
    gl::ProofReconstructor::clearChapterGoals();
    ana.exportTheoremUsage.clear();
    ana.exportCurrentChapterTheorem = "T";
    const auto settled = F::settle(ana.proofReconstructor, mb, C, false);
    ASSERT_TRUE(settled.ids.find(gl::ExpressionWithValidity("(L)", "main")) == settled.ids.end());
    ASSERT_TRUE(settled.ids.find(gl::ExpressionWithValidity("T", "main")) == settled.ids.end());
    ASSERT_TRUE(F::round(settled, C) > F::round(settled, gl::ExpressionWithValidity("(B)", "main")));
    std::vector<std::vector<std::string>> rows;
    std::set<gl::ExpressionWithValidity> covered;
    ASSERT_TRUE(ana.proofReconstructor.buildStack(mb, C, rows, covered));
    ASSERT_TRUE(hasRow(rows, "(C)", "implication", "(B)"));
    ASSERT_FALSE(hasRow(rows, "(C)", "implication", "(L)"));
    ASSERT_TRUE(hasRow(rows, "(B)", "implication", "(F)"));

    ana.exportCurrentChapterTheorem.clear();
    std::vector<std::vector<std::string>> unchecked;
    std::set<gl::ExpressionWithValidity> uncheckedCovered;
    ASSERT_TRUE(ana.proofReconstructor.buildStack(mb, C, unchecked, uncheckedCovered));
    ASSERT_TRUE(hasRow(unchecked, "(C)", "implication", "T"));
}

// A theorem proved by its contradiction block (D-51): in the premise block
// the conclusion's first line is the theorem itself, come back as a rule, so
// no line of that block is read, although the second one would settle through
// (L), a theorem proved later. The conclusion does not settle there and the
// walk writes the reductio of the twin that holds the record
// (D-715).
TEST(theorem_usage_graph, buildstack_takes_the_reductio_when_the_block_s_lines_follow_the_proof) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int64_t kT = mainKey(mb, "T");
    const int64_t kL = mainKey(mb, "(L)");
    const int64_t kF = mainKey(mb, "(F)");
    recordRun(mb, "(C)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kT, kF}),
                                   gl::IdOrigin(gl::OriginTag::implication, {kL}) });
    recordRun(mb, "T", "main", { gl::IdOrigin(gl::OriginTag::theorem, {}) });
    recordRun(mb, "(L)", "main", { gl::IdOrigin(gl::OriginTag::theorem, {}) });
    recordRun(mb, "(F)", "main", { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });
    gl::Memory* twin = ana.lbStore.create<gl::Memory>();
    twin->parentMemory = &mb;
    twin->setExprKey("__contradiction__!(C)");
    ana.simpleMapStore.linkChild(&mb, "__contradiction__!(C)", twin);
    const int64_t kFoundation = gl::mintOriginKey(twin->originInterner, "FOUNDATION", "main");
    twin->exprOriginMap.assignRun(gl::mintOriginKey(twin->originInterner, "(C)", "main"),
        std::vector<gl::IdOrigin>{ gl::IdOrigin(gl::OriginTag::contradiction, {kFoundation}) });
    twin->exprOriginMap.assignRun(kFoundation,
        std::vector<gl::IdOrigin>{ gl::IdOrigin(gl::OriginTag::broadcast, {}) });

    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity C("(C)", "main");
    gl::ProofReconstructor::clearChapterGoals();
    ana.exportTheoremUsage.clear();
    ana.exportCurrentChapterTheorem = "T";
    const auto settled = F::settle(ana.proofReconstructor, mb, C, false);
    ASSERT_EQ(F::round(settled, C), -1);

    std::vector<std::vector<std::string>> stack;
    std::set<gl::ExpressionWithValidity> covered;
    ASSERT_TRUE(ana.proofReconstructor.buildStack(mb, C, stack, covered));
    ASSERT_TRUE(hasRow(stack, "(C)", "contradiction", "FOUNDATION"));
    ASSERT_FALSE(hasRow(stack, "(C)", "implication", "(L)"));

    // The same history with the chapter's theorem marked as the chapter goal
    // instead of named: the goal-citing line ends the conclusion's lines too.
    ana.exportCurrentChapterTheorem.clear();
    const gl::ExpressionWithValidity goal("T", "main");
    gl::ProofReconstructor::enterChapterGoal(goal);
    std::vector<std::vector<std::string>> byGoal;
    std::set<gl::ExpressionWithValidity> byGoalCovered;
    const bool derived = ana.proofReconstructor.buildStack(mb, C, byGoal, byGoalCovered);
    gl::ProofReconstructor::leaveChapterGoal(goal);
    ASSERT_TRUE(derived);
    ASSERT_TRUE(hasRow(byGoal, "(C)", "contradiction", "FOUNDATION"));
    ASSERT_FALSE(hasRow(byGoal, "(C)", "implication", "(L)"));

    ana.proofGridBuilder.destroyGrid();
}

// A line may cite a statement whose history another block holds: composing
// a rule inherited from an ancestor block with one of its own, a block
// records an `implication composition` line, while the inherited rule's rows
// stay in the ancestor. Such a statement has no lines here and never settles,
// so the line citing it, recorded first, is never chosen and
// nothing asserts; its statement settles through its other line.
TEST(theorem_usage_graph, settle_never_settles_a_statement_without_records) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int64_t kInherited = mainKey(mb, "(R)");
    const int64_t kOwn = mainKey(mb, "(S)");
    const int64_t kE = mainKey(mb, "(E)");
    recordRun(mb, "(A)", "main", { gl::IdOrigin(gl::OriginTag::implicationComposition, {kInherited, kOwn}),
                                   gl::IdOrigin(gl::OriginTag::expansion, {kE}) });
    recordRun(mb, "(S)", "main", { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });
    recordRun(mb, "(E)", "main", { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });

    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity A("(A)", "main");
    const gl::ExpressionWithValidity inherited("(R)", "main");
    const auto settled = F::settle(ana.proofReconstructor, mb, A, false);
    ASSERT_EQ(F::round(settled, inherited), -1);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(S)", "main")), 0);
    ASSERT_EQ(F::round(settled, A), 1);
    ASSERT_EQ(F::chosenTag(settled, A), std::string("expansion"));

    std::vector<std::vector<std::string>> rows;
    std::set<gl::ExpressionWithValidity> covered;
    ASSERT_TRUE(ana.proofReconstructor.buildStack(mb, A, rows, covered));
    ASSERT_EQ(rows.size(), 2u);
    ASSERT_TRUE(hasRow(rows, "(A)", "expansion", "(E)"));
    ASSERT_TRUE(hasRow(rows, "(E)", "task formulation", ""));
}

// A conclusion the history does not derive gets the degraded chapter: its
// first recorded line, then each dependency the same way, the settled ones
// through their derivation.
TEST(theorem_usage_graph, degraded_chapter_writes_the_first_recorded_lines) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int64_t kA = mainKey(mb, "(A)");
    const int64_t kB = mainKey(mb, "(B)");
    const int64_t kF = mainKey(mb, "(F)");
    recordRun(mb, "(A)", "main", { gl::IdOrigin(gl::OriginTag::equality1, {kB, kF}) });
    recordRun(mb, "(B)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kA}) });
    recordRun(mb, "(F)", "main", { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });

    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity A("(A)", "main");
    const auto settled = F::settle(ana.proofReconstructor, mb, A, false);
    ASSERT_EQ(F::round(settled, A), -1);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(F)", "main")), 0);

    std::vector<std::vector<std::string>> rows;
    std::set<gl::ExpressionWithValidity> covered{ A };
    F::emitDegraded(ana.proofReconstructor, mb, settled, A, rows, covered);
    ASSERT_EQ(rows.size(), 3u);
    ASSERT_EQ(rows[0][0], std::string("(A)"));
    ASSERT_EQ(rows[0][2], std::string("equality1"));
    ASSERT_TRUE(hasRow(rows, "(B)", "implication", "(A)"));
    ASSERT_TRUE(hasRow(rows, "(F)", "task formulation", ""));

    std::vector<std::vector<std::string>> walked;
    std::set<gl::ExpressionWithValidity> walkedCovered;
    ASSERT_FALSE(F::walkBlock(ana.proofReconstructor, mb, A, false, walked, walkedCovered));
    ASSERT_EQ(walked, rows);
}

// The degraded chapter writes the walk's conclusion with the first line the
// walk read for it (D-715). (A)'s first record is a `hypothesis` line, part of
// no proof; its second derives it from (B), which rests on (A) itself, so
// neither settles; its third is the chapter's theorem T, come back as a rule.
// The chapter writes the second line, then (B) and (F), and no line citing T.
// A conclusion whose first readable line already cites T has no line before
// the cut, and the writer asserts.
TEST(theorem_usage_graph, degraded_chapter_stops_at_the_conclusion_s_own_theorem) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int64_t kA = mainKey(mb, "(A)");
    const int64_t kB = mainKey(mb, "(B)");
    const int64_t kT = mainKey(mb, "T");
    const int64_t kF = mainKey(mb, "(F)");
    recordRun(mb, "(A)", "main", { gl::IdOrigin(gl::OriginTag::hypothesis, {}),
                                   gl::IdOrigin(gl::OriginTag::equality1, {kB, kF}),
                                   gl::IdOrigin(gl::OriginTag::implication, {kT, kF}) });
    recordRun(mb, "(B)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kA}) });
    recordRun(mb, "T", "main", { gl::IdOrigin(gl::OriginTag::broadcast, {}) });
    recordRun(mb, "(F)", "main", { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });

    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity A("(A)", "main");
    gl::ProofReconstructor::clearChapterGoals();
    ana.exportTheoremUsage.clear();
    ana.exportCurrentChapterTheorem = "T";
    const auto settled = F::settle(ana.proofReconstructor, mb, A, false);
    ASSERT_EQ(F::round(settled, A), -1);
    ASSERT_TRUE(settled.ids.find(gl::ExpressionWithValidity("T", "main")) == settled.ids.end());

    std::vector<std::vector<std::string>> rows;
    std::set<gl::ExpressionWithValidity> covered;
    ASSERT_FALSE(F::walkBlock(ana.proofReconstructor, mb, A, false, rows, covered));
    ASSERT_EQ(rows.size(), 3u);
    ASSERT_EQ(rows[0][0], std::string("(A)"));
    ASSERT_EQ(rows[0][2], std::string("equality1"));
    ASSERT_TRUE(hasRow(rows, "(B)", "implication", "(A)"));
    ASSERT_TRUE(hasRow(rows, "(F)", "task formulation", ""));
    ASSERT_FALSE(hasRow(rows, "(A)", "implication", "T"));
    ana.exportCurrentChapterTheorem.clear();
}

// ---------------------------------------------------------------------------
// A closed subproof is written with its opening
// ---------------------------------------------------------------------------

namespace {
// A subproof of the compact (C) opened at main twice under fresh names; the
// second opening's goal (G) is derived from a main foundation without its
// premises and closes the subproof:
//   (C)@main   <- validity name   <- (G)@S
//   (G)@S      <- implication     <- (F)@main
//   (F)@main   <- task formulation
//   (P1)@S     <- premise element <- (>[x](P1)(>[](P2)(G)))_integration_goal@main (a marker)
//   (P2)@S     <- premise element <- (>[x](P1)(>[](P2)(G)))_integration_goal@main
//   (Q1)@S     <- premise element <- (>[y](Q1)(H))_integration_goal@main (the first opening)
// plus a premise element of another subproof scope, (P3)@S2, whose template
// also concludes in (G).
const std::string kSubproof = "main_boundary_(R)_subproof_(C)";
const std::string kOtherSubproof = "main_boundary_(R)_subproof_(D)";
const std::string kClosedTemplate = "(>[x](P1)(>[](P2)(G)))_integration_goal";
const std::string kFirstTemplate = "(>[y](Q1)(H))_integration_goal";

void seedUnusedPremiseSubproof(gl::Memory& mb) {
    const auto key = [&](const std::string& expression, const std::string& scope) {
        return gl::mintOriginKey(mb.originInterner, expression, scope);
    };
    const int64_t kClosed = key(kClosedTemplate, "main");
    const int64_t kFirst = key(kFirstTemplate, "main");
    recordRun(mb, "(Q1)", kSubproof, { gl::IdOrigin(gl::OriginTag::premiseElement, {kFirst}) });
    recordRun(mb, "(C)", "main", { gl::IdOrigin(gl::OriginTag::validityName, {key("(G)", kSubproof)}) });
    recordRun(mb, "(P1)", kSubproof, { gl::IdOrigin(gl::OriginTag::premiseElement, {kClosed}) });
    recordRun(mb, "(P2)", kSubproof, { gl::IdOrigin(gl::OriginTag::premiseElement, {kClosed}) });
    recordRun(mb, "(G)", kSubproof, { gl::IdOrigin(gl::OriginTag::implication, {mainKey(mb, "(F)")}) });
    recordRun(mb, "(F)", "main", { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });
    recordRun(mb, "(P3)", kOtherSubproof, { gl::IdOrigin(gl::OriginTag::premiseElement, {kClosed}) });
}
}

// The premise elements of a closed subproof are the statements at exactly the
// closed goal's scope holding a `premise element` record whose template
// concludes in that goal, in recording order: the scope's derived goal, the
// first opening's premise element and another scope's premise element are not
// among them.
TEST(theorem_usage_graph, subproof_premise_elements_are_the_closed_opening_s_assumptions) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    seedUnusedPremiseSubproof(mb);

    using F = gl::tests::ProofReconstructorFixture;
    std::string closedTemplate;
    const std::vector<gl::ExpressionWithValidity> premises =
        F::subproofPremiseElements(mb, gl::ExpressionWithValidity("(G)", kSubproof), &closedTemplate);
    ASSERT_EQ(closedTemplate, kClosedTemplate);
    ASSERT_EQ(premises.size(), 2u);
    ASSERT_TRUE(premises[0] == gl::ExpressionWithValidity("(P1)", kSubproof));
    ASSERT_TRUE(premises[1] == gl::ExpressionWithValidity("(P2)", kSubproof));
    std::string firstTemplate;
    const std::vector<gl::ExpressionWithValidity> first =
        F::subproofPremiseElements(mb, gl::ExpressionWithValidity("(H)", kSubproof), &firstTemplate);
    ASSERT_EQ(firstTemplate, kFirstTemplate);
    ASSERT_EQ(first.size(), 1u);
    ASSERT_TRUE(first[0] == gl::ExpressionWithValidity("(Q1)", kSubproof));
    std::string otherTemplate;
    const std::vector<gl::ExpressionWithValidity> other =
        F::subproofPremiseElements(mb, gl::ExpressionWithValidity("(G)", kOtherSubproof), &otherTemplate);
    ASSERT_EQ(otherTemplate, kClosedTemplate);
    ASSERT_EQ(other.size(), 1u);
    ASSERT_TRUE(other[0] == gl::ExpressionWithValidity("(P3)", kOtherSubproof));
}

// A chapter that closes a subproof writes the subproof's premise elements even
// when its goal is derived without them; they cite their template and are
// cited by no row. A chapter that closes no subproof writes none.
TEST(theorem_usage_graph, closed_subproof_is_written_with_its_premise_elements) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    seedUnusedPremiseSubproof(mb);

    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity C("(C)", "main");
    const auto settled = F::settle(ana.proofReconstructor, mb, C, false);
    ASSERT_TRUE(F::round(settled, C) >= 0);
    ASSERT_TRUE(F::round(settled, gl::ExpressionWithValidity("(P1)", kSubproof)) >= 0);

    std::vector<std::vector<std::string>> rows;
    std::set<gl::ExpressionWithValidity> covered{ C };
    F::emitSettled(settled, C, rows, covered);
    ASSERT_EQ(rows.size(), 5u);
    ASSERT_EQ(rows[0][0], std::string("(C)"));
    ASSERT_TRUE(hasRow(rows, "(C)", "validity name", "(G)"));
    ASSERT_TRUE(hasRow(rows, "(G)", "implication", "(F)"));
    ASSERT_TRUE(hasRow(rows, "(F)", "task formulation", ""));
    ASSERT_TRUE(hasRow(rows, "(P1)", "premise element", kClosedTemplate));
    ASSERT_TRUE(hasRow(rows, "(P2)", "premise element", kClosedTemplate));
    ASSERT_FALSE(hasRow(rows, "(Q1)", "premise element", kFirstTemplate));
    ASSERT_FALSE(hasRow(rows, "(P3)", "premise element", kClosedTemplate));
    for (const std::vector<std::string>& row : rows) {
        if (row[0] == "(P1)" || row[0] == "(P2)") ASSERT_EQ(row[1], kSubproof);
    }

    const gl::ExpressionWithValidity G("(G)", kSubproof);
    const auto goalOnly = F::settle(ana.proofReconstructor, mb, G, false);
    std::vector<std::vector<std::string>> goalRows;
    std::set<gl::ExpressionWithValidity> goalCovered{ G };
    F::emitSettled(goalOnly, G, goalRows, goalCovered);
    ASSERT_EQ(goalRows.size(), 2u);
    ASSERT_FALSE(hasRow(goalRows, "(P1)", "premise element", kClosedTemplate));
}

// When a subproof scope holds both an unclosed opening (`kFirstTemplate`,
// premise `(Q1)`) and a closed opening (`kClosedTemplate`, premise `(P1)`),
// `settle` locks onto the first closing opening's template and excludes
// `premise element` lines from any other opening at that scope: covering
// indirect derivations (`(M)` citing `(Q1)` first and `(P1)` second), shared
// premise statements carrying both openings' `premise element` records, dual
// `validity name` records for the same scope, and the negative unclosed case.
TEST(theorem_usage_graph, closed_subproof_settle_ignores_unclosed_opening_premises) {
    using F = gl::tests::ProofReconstructorFixture;
    // Subtest A: indirect derivation chain where Record 0 uses `(Q1)` (unclosed)
    // and Record 1 uses `(P1)` (closed).
    {
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        const int64_t kFirst = gl::mintOriginKey(mb.originInterner, kFirstTemplate, "main");
        const int64_t kClosed = gl::mintOriginKey(mb.originInterner, kClosedTemplate, "main");
        const int64_t kQ1 = gl::mintOriginKey(mb.originInterner, "(Q1)", kSubproof);
        const int64_t kP1 = gl::mintOriginKey(mb.originInterner, "(P1)", kSubproof);
        const int64_t kM = gl::mintOriginKey(mb.originInterner, "(M)", kSubproof);
        const int64_t kG = gl::mintOriginKey(mb.originInterner, "(G)", kSubproof);
        recordRun(mb, "(Q1)", kSubproof, { gl::IdOrigin(gl::OriginTag::premiseElement, {kFirst}) });
        recordRun(mb, "(P1)", kSubproof, { gl::IdOrigin(gl::OriginTag::premiseElement, {kClosed}) });
        recordRun(mb, "(M)", kSubproof, {
            gl::IdOrigin(gl::OriginTag::implication, {kQ1}),
            gl::IdOrigin(gl::OriginTag::implication, {kP1})
        });
        recordRun(mb, "(G)", kSubproof, { gl::IdOrigin(gl::OriginTag::implication, {kM}) });
        recordRun(mb, "(C)", "main", { gl::IdOrigin(gl::OriginTag::validityName, {kG}) });

        const gl::ExpressionWithValidity C("(C)", "main");
        const auto settled = F::settle(ana.proofReconstructor, mb, C, false);
        ASSERT_GE(F::round(settled, C), 0);

        std::vector<std::vector<std::string>> rows;
        std::set<gl::ExpressionWithValidity> covered{ C };
        F::emitSettled(settled, C, rows, covered);
        ASSERT_TRUE(hasRow(rows, "(P1)", "premise element", kClosedTemplate));
        ASSERT_TRUE(hasRow(rows, "(M)", "implication", "(P1)"));
        ASSERT_FALSE(hasRow(rows, "(Q1)", "premise element", kFirstTemplate));
        ASSERT_FALSE(hasRow(rows, "(M)", "implication", "(Q1)"));
    }

    // Subtest B: shared premise statement carrying Record 0 from `kFirstTemplateShared`
    // and Record 1 from `kClosedTemplateShared`.
    {
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        const std::string kFirstShared = "(>[y](P_shared)(H))_integration_goal";
        const std::string kClosedShared = "(>[x](P_shared)(G))_integration_goal";
        const int64_t kFirst = gl::mintOriginKey(mb.originInterner, kFirstShared, "main");
        const int64_t kClosed = gl::mintOriginKey(mb.originInterner, kClosedShared, "main");
        const int64_t kPShared = gl::mintOriginKey(mb.originInterner, "(P_shared)", kSubproof);
        const int64_t kG = gl::mintOriginKey(mb.originInterner, "(G)", kSubproof);
        recordRun(mb, "(P_shared)", kSubproof, {
            gl::IdOrigin(gl::OriginTag::premiseElement, {kFirst}),
            gl::IdOrigin(gl::OriginTag::premiseElement, {kClosed})
        });
        recordRun(mb, "(G)", kSubproof, { gl::IdOrigin(gl::OriginTag::implication, {kPShared}) });
        recordRun(mb, "(C)", "main", { gl::IdOrigin(gl::OriginTag::validityName, {kG}) });

        const gl::ExpressionWithValidity C("(C)", "main");
        const auto settled = F::settle(ana.proofReconstructor, mb, C, false);
        ASSERT_GE(F::round(settled, C), 0);

        std::vector<std::vector<std::string>> rows;
        std::set<gl::ExpressionWithValidity> covered{ C };
        F::emitSettled(settled, C, rows, covered);
        ASSERT_TRUE(hasRow(rows, "(P_shared)", "premise element", kClosedShared));
        ASSERT_FALSE(hasRow(rows, "(P_shared)", "premise element", kFirstShared));
    }

    // Subtest C: dual `validity name` records on the same scope `kSubproof`;
    // settle locks onto the first closing opening (`kClosedTemplate`) and keeps
    // `(Q1)` and `kFirstTemplate` out of the emitted chapter.
    {
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        const int64_t kFirst = gl::mintOriginKey(mb.originInterner, kFirstTemplate, "main");
        const int64_t kClosed = gl::mintOriginKey(mb.originInterner, kClosedTemplate, "main");
        const int64_t kQ1 = gl::mintOriginKey(mb.originInterner, "(Q1)", kSubproof);
        const int64_t kP1 = gl::mintOriginKey(mb.originInterner, "(P1)", kSubproof);
        const int64_t kM = gl::mintOriginKey(mb.originInterner, "(M)", kSubproof);
        const int64_t kG = gl::mintOriginKey(mb.originInterner, "(G)", kSubproof);
        const int64_t kH = gl::mintOriginKey(mb.originInterner, "(H)", kSubproof);
        recordRun(mb, "(Q1)", kSubproof, { gl::IdOrigin(gl::OriginTag::premiseElement, {kFirst}) });
        recordRun(mb, "(P1)", kSubproof, { gl::IdOrigin(gl::OriginTag::premiseElement, {kClosed}) });
        recordRun(mb, "(M)", kSubproof, {
            gl::IdOrigin(gl::OriginTag::implication, {kQ1}),
            gl::IdOrigin(gl::OriginTag::implication, {kP1})
        });
        recordRun(mb, "(G)", kSubproof, { gl::IdOrigin(gl::OriginTag::implication, {kM}) });
        recordRun(mb, "(H)", kSubproof, { gl::IdOrigin(gl::OriginTag::implication, {kQ1}) });
        recordRun(mb, "(C)", "main", {
            gl::IdOrigin(gl::OriginTag::validityName, {kG}),
            gl::IdOrigin(gl::OriginTag::validityName, {kH})
        });

        const gl::ExpressionWithValidity C("(C)", "main");
        const auto settled = F::settle(ana.proofReconstructor, mb, C, false);
        ASSERT_GE(F::round(settled, C), 0);

        std::vector<std::vector<std::string>> rows;
        std::set<gl::ExpressionWithValidity> covered{ C };
        F::emitSettled(settled, C, rows, covered);
        ASSERT_TRUE(hasRow(rows, "(P1)", "premise element", kClosedTemplate));
        ASSERT_TRUE(hasRow(rows, "(M)", "implication", "(P1)"));
        ASSERT_FALSE(hasRow(rows, "(Q1)", "premise element", kFirstTemplate));
        ASSERT_FALSE(hasRow(rows, "(H)", "implication", "(Q1)"));
    }

    // Subtest D (negative case): `(M)` derives only from the unclosed opening `(Q1)`.
    {
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        const int64_t kFirst = gl::mintOriginKey(mb.originInterner, kFirstTemplate, "main");
        const int64_t kClosed = gl::mintOriginKey(mb.originInterner, kClosedTemplate, "main");
        const int64_t kQ1 = gl::mintOriginKey(mb.originInterner, "(Q1)", kSubproof);
        const int64_t kM = gl::mintOriginKey(mb.originInterner, "(M)", kSubproof);
        const int64_t kG = gl::mintOriginKey(mb.originInterner, "(G)", kSubproof);
        recordRun(mb, "(Q1)", kSubproof, { gl::IdOrigin(gl::OriginTag::premiseElement, {kFirst}) });
        recordRun(mb, "(P1)", kSubproof, { gl::IdOrigin(gl::OriginTag::premiseElement, {kClosed}) });
        recordRun(mb, "(M)", kSubproof, { gl::IdOrigin(gl::OriginTag::implication, {kQ1}) });
        recordRun(mb, "(G)", kSubproof, { gl::IdOrigin(gl::OriginTag::implication, {kM}) });
        recordRun(mb, "(C)", "main", { gl::IdOrigin(gl::OriginTag::validityName, {kG}) });

        const gl::ExpressionWithValidity C("(C)", "main");
        const auto settled = F::settle(ana.proofReconstructor, mb, C, false);
        ASSERT_LT(F::round(settled, C), 0);
    }
}

// The batch's publication order (D-769):
// a theorem has a position once the order is given, is published before a
// theorem with a larger position, never before itself, and `clear` drops the
// order.
TEST(theorem_usage_graph, publication_order_answers_published_before) {
    gl::TheoremUsageGraph g;
    ASSERT_FALSE(g.hasPublication("(A)"));
    g.setPublicationOrder({ { "(A)", 0 }, { "(B)", 1 } });
    ASSERT_TRUE(g.hasPublication("(A)"));
    ASSERT_TRUE(g.hasPublication("(B)"));
    ASSERT_FALSE(g.hasPublication("(Z)"));
    ASSERT_TRUE(g.publishedBefore("(A)", "(B)"));
    ASSERT_FALSE(g.publishedBefore("(B)", "(A)"));
    ASSERT_FALSE(g.publishedBefore("(A)", "(A)"));
    g.clear();
    ASSERT_FALSE(g.hasPublication("(A)"));
}

// A chapter cites only theorems published before its own
// (D-769). (C)'s first line cites (L), a
// theorem published after the chapter's theorem T; its second cites (E),
// published before T. With the batch's publication order the walk refuses
// (L) and closes (C) through (E); without an order the first line wins.
TEST(theorem_usage_graph, settle_cites_only_theorems_published_before_the_chapter_s_theorem) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int64_t kL = mainKey(mb, "(L)");
    const int64_t kE = mainKey(mb, "(E)");
    recordRun(mb, "(C)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kL}),
                                   gl::IdOrigin(gl::OriginTag::implication, {kE}) });
    recordRun(mb, "(L)", "main", { gl::IdOrigin(gl::OriginTag::theorem, {}) });
    recordRun(mb, "(E)", "main", { gl::IdOrigin(gl::OriginTag::theorem, {}) });
    const gl::ExpressionWithValidity C("(C)", "main");
    gl::ProofReconstructor::clearChapterGoals();
    ana.exportTheoremUsage.clear();
    ana.exportCurrentChapterTheorem = "T";
    ana.exportTheoremUsage.setPublicationOrder({ { "(E)", 0 }, { "T", 1 }, { "(L)", 2 } });
    std::vector<std::vector<std::string>> ordered;
    std::set<gl::ExpressionWithValidity> orderedCovered;
    ASSERT_TRUE(ana.proofReconstructor.buildStack(mb, C, ordered, orderedCovered));
    ASSERT_TRUE(hasRow(ordered, "(C)", "implication", "(E)"));
    ASSERT_FALSE(hasRow(ordered, "(C)", "implication", "(L)"));
    ASSERT_FALSE(hasRow(ordered, "(L)", "theorem", ""));

    ana.exportTheoremUsage.clear();
    std::vector<std::vector<std::string>> unordered;
    std::set<gl::ExpressionWithValidity> unorderedCovered;
    ASSERT_TRUE(ana.proofReconstructor.buildStack(mb, C, unordered, unorderedCovered));
    ASSERT_TRUE(hasRow(unordered, "(C)", "implication", "(L)"));
}

// A theorem its contradiction block proved, whose premise block derived the
// conclusion only later, through (L), a theorem published after T, and
// never through T itself: the self-citation cut (D-715) does not end those
// lines. With the publication order the walk refuses (L), the conclusion does
// not settle in the premise block and the walk writes the reductio; without
// an order it writes the later derivation.
TEST(theorem_usage_graph, buildstack_takes_the_reductio_when_the_block_cites_a_later_theorem) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const int64_t kL = mainKey(mb, "(L)");
    recordRun(mb, "(C)", "main", { gl::IdOrigin(gl::OriginTag::implication, {kL}) });
    recordRun(mb, "(L)", "main", { gl::IdOrigin(gl::OriginTag::theorem, {}) });
    gl::Memory* twin = ana.lbStore.create<gl::Memory>();
    twin->parentMemory = &mb;
    twin->setExprKey("__contradiction__!(C)");
    ana.simpleMapStore.linkChild(&mb, "__contradiction__!(C)", twin);
    const int64_t kFoundation = gl::mintOriginKey(twin->originInterner, "FOUNDATION", "main");
    twin->exprOriginMap.assignRun(gl::mintOriginKey(twin->originInterner, "(C)", "main"),
        std::vector<gl::IdOrigin>{ gl::IdOrigin(gl::OriginTag::contradiction, {kFoundation}) });
    twin->exprOriginMap.assignRun(kFoundation,
        std::vector<gl::IdOrigin>{ gl::IdOrigin(gl::OriginTag::broadcast, {}) });

    const gl::ExpressionWithValidity C("(C)", "main");
    gl::ProofReconstructor::clearChapterGoals();
    ana.exportTheoremUsage.clear();
    ana.exportCurrentChapterTheorem = "T";
    ana.exportTheoremUsage.setPublicationOrder({ { "T", 0 }, { "(L)", 1 } });
    std::vector<std::vector<std::string>> ordered;
    std::set<gl::ExpressionWithValidity> orderedCovered;
    ASSERT_TRUE(ana.proofReconstructor.buildStack(mb, C, ordered, orderedCovered));
    ASSERT_TRUE(hasRow(ordered, "(C)", "contradiction", "FOUNDATION"));
    ASSERT_FALSE(hasRow(ordered, "(C)", "implication", "(L)"));

    ana.exportTheoremUsage.clear();
    std::vector<std::vector<std::string>> unordered;
    std::set<gl::ExpressionWithValidity> unorderedCovered;
    ASSERT_TRUE(ana.proofReconstructor.buildStack(mb, C, unordered, unorderedCovered));
    ASSERT_TRUE(hasRow(unordered, "(C)", "implication", "(L)"));

    ana.proofGridBuilder.destroyGrid();
}

// `expansion` and `expansion for integration` lines keep their recorded
// compact scope (`verifier.check_expansion` / `check_expansion_for_integration`
// require `line.namespace == rest[1]`), while single-dependency `compilation`
// lines recorded at their product's scope stay pinned to that scope instead of
// lifting to `main`.
TEST(theorem_usage_graph, cites_at_own_scope_pins_same_scope_expansion_and_compilation) {
    using F = gl::tests::ProofReconstructorFixture;
    const std::string S = "main_boundary_(R)_subproof_(X)";
    const gl::ExpressionWithValidity E("(E)", S);
    const gl::ExpressionWithValidity CS("(C)", S);
    const gl::ExpressionWithValidity CMain("(C)", "main");
    const gl::ExpressionWithValidity DS("(D)", S);

    // Direct predicate positive and negative cases.
    ASSERT_TRUE(F::citesAtOwnScope("expansion", E, { CS }, 0));
    ASSERT_TRUE(F::citesAtOwnScope("expansion", E, { CMain }, 0));
    ASSERT_TRUE(F::citesAtOwnScope("expansion", E, { CS, DS }, 0));
    ASSERT_TRUE(F::citesAtOwnScope("expansion for integration", E, { CMain }, 0));
    ASSERT_TRUE(F::citesAtOwnScope("compilation", E, { CS }, 0));
    ASSERT_FALSE(F::citesAtOwnScope("compilation", E, { CMain }, 0));
    ASSERT_FALSE(F::citesAtOwnScope("compilation", E, { CS, DS }, 1));

    const auto hasScopedRow = [](const std::vector<std::vector<std::string>>& rows,
            const std::string& head, const std::string& headNs,
            const std::string& tag, const std::string& dep, const std::string& depNs) {
        for (const auto& row : rows) {
            if (row.size() >= 5 && row[0] == head && row[1] == headNs
                && row[2] == tag && row[3] == dep && row[4] == depNs) return true;
        }
        return false;
    };

    for (const gl::OriginTag originTag : { gl::OriginTag::expansion, gl::OriginTag::compilation }) {
        const std::string tagName = (originTag == gl::OriginTag::expansion) ? "expansion" : "compilation";
        gl::tests::ProverFixture ana(std::string("Peano"));
        gl::Memory& mb = ana.body;
        const int64_t kCMain = mainKey(mb, "(C)");
        const int64_t kFMain = mainKey(mb, "(F)");
        const int64_t kCS = gl::mintOriginKey(mb.originInterner, "(C)", S);
        const int64_t kES = gl::mintOriginKey(mb.originInterner, "(E)", S);
        const int64_t kTemplate = gl::mintOriginKey(mb.originInterner, "(>[x](P)(E))_integration_goal", "main");
        const int64_t kPS = gl::mintOriginKey(mb.originInterner, "(P)", S);
        mb.exprOriginMap.assignRun(kCMain, { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });
        mb.exprOriginMap.assignRun(kFMain, { gl::IdOrigin(gl::OriginTag::taskFormulation, {}) });
        mb.exprOriginMap.assignRun(kPS, { gl::IdOrigin(gl::OriginTag::premiseElement, { kTemplate }) });
        mb.exprOriginMap.assignRun(kCS, { gl::IdOrigin(gl::OriginTag::implication, { kFMain }) });
        mb.exprOriginMap.assignRun(kES, { gl::IdOrigin(originTag, { kCS }) });
        recordRun(mb, "(Goal)", "main", { gl::IdOrigin(gl::OriginTag::validityName, { kES }) });

        gl::ProofReconstructor::clearChapterGoals();
        std::vector<std::vector<std::string>> rows;
        std::set<gl::ExpressionWithValidity> covered;
        ASSERT_TRUE(ana.proofReconstructor.buildStack(
            mb, gl::ExpressionWithValidity("(Goal)", "main"), rows, covered));
        ASSERT_TRUE(hasScopedRow(rows, "(E)", S, tagName, "(C)", S));
        ASSERT_FALSE(hasScopedRow(rows, "(E)", S, tagName, "(C)", "main"));
    }
}
