/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for the induction scopes (D-519).
///
/// @details
/// Covers the scope syntax (payload, chain match, strong chain, the
/// validity-forest walks), the scope sink and the strong step demand's
/// once-per-path rule with its hit report. The admission, publication, goal
/// and chapter paths are covered in `test_memory.cpp` beside the other
/// induction admission tests.

#include "../memory.hpp"
#include <cstring>
#include <string>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "canonical_test_helpers.hpp"
#include "../logical_block/hypothesis_firing_gate.hpp"

#include "../prover.hpp"

#include <map>
#include <set>
#include <tuple>

namespace {

    /// @brief Span over a NUL-terminated literal.
    ///
    /// @param text The literal.
    /// @return The span (no terminator).
    gl::StrSpan span(const char* text) {
        return gl::StrSpan(text, static_cast<int32_t>(std::strlen(text)));
    }

    /// @brief Copy of a scratch string's bytes.
    ///
    /// @param s The scratch string.
    /// @return Its text.
    std::string text(const gl::ScratchString& s) {
        const gl::StrSpan view(s);
        return std::string(view.ptr, static_cast<std::size_t>(view.len));
    }

    /// @brief The test's string-tier scratch arena (the main-thread slot).
    ///
    /// @return The arena.
    gl::ScratchArena& stringArena() {
        return gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    }

} // namespace

// The payload is `is_`, the chain, then each admitted name; it names exactly
// its own chain (a strict prefix does not match), and no other scope kind is
// an induction scope — `ordis_` ends in `is_`.
TEST(induction_scope, payload_names_its_chain_and_admitted_names) {
    gl::ScratchArena& arena = stringArena();
    gl::ScratchScope frame(arena);
    const gl::StrSpan chain[2] = { span("(in3[2,3,marker,4])"), span("(in3[marker,5,1,4])") };
    const gl::StrSpan names[1] = { span("it_0_lev_2_7") };
    const gl::ScratchString payload = gl::ScopeSyntax::inductionScopePayloadScratch(arena, chain, 2, names, 1);
    ASSERT_TRUE(text(payload) == "is_(in3[2,3,marker,4])(in3[marker,5,1,4])_it_0_lev_2_7");
    ASSERT_TRUE(gl::ScopeSyntax::isInductionScopePayload(gl::StrSpan(payload)));
    ASSERT_TRUE(gl::ScopeSyntax::inductionPayloadNamesChain(gl::StrSpan(payload), chain, 2));
    ASSERT_FALSE(gl::ScopeSyntax::inductionPayloadNamesChain(gl::StrSpan(payload), chain, 1));

    const gl::StrSpan strong[1] = { span("(in3[marker1,marker2,u_10,u_4])!(=[marker1,u_10])") };
    const gl::StrSpan pair[2] = { span("int_0_lev_5_3"), span("int_0_lev_5_4") };
    ASSERT_TRUE(text(gl::ScopeSyntax::inductionScopePayloadScratch(arena, strong, 1, pair, 2))
        == "is_(in3[marker1,marker2,u_10,u_4])!(=[marker1,u_10])_int_0_lev_5_3_int_0_lev_5_4");

    ASSERT_FALSE(gl::ScopeSyntax::isInductionScopePayload(span("ordis_(or9[a,6,9])_((=[a,9]))")));
    ASSERT_FALSE(gl::ScopeSyntax::isInductionScopePayload(span("integration_int_0_lev_6_119")));
    ASSERT_FALSE(gl::ScopeSyntax::isInductionScopePayload(span("is_")));
}

// The names after the chain: the rest of the payload for one name, the one
// boundary with a name on both sides for two (a witness, or letters and
// digits with `_copy` suffixes).
TEST(induction_scope, scope_names_follow_the_chain) {
    gl::StrSpan names[2];
    gl::ScopeSyntax::inductionScopeNames(span("is_(in3[2,3,marker,4])_it_0_lev_2_7"), 1, names);
    ASSERT_TRUE(gl::equalSpans(names[0], span("it_0_lev_2_7")));
    gl::ScopeSyntax::inductionScopeNames(span("is_(in3[2,3,marker,4])(in3[marker,5,1,4])_9"), 1, names);
    ASSERT_TRUE(gl::equalSpans(names[0], span("9")));
    const char* strong = "is_(in3[marker1,marker2,u_10,u_4])!(=[marker1,u_10])";
    for (const auto& c : { std::pair<const char*, const char*>{"int_0_lev_5_3", "int_0_lev_5_4"},
            {"10", "int_0_lev_5_2"}, {"10_copy", "int_0_lev_5_2"}, {"int_0_lev_5_28", "2"},
            {"it_0_lev_1_3", "force_lev_1_0"} }) {
        const std::string payload = std::string(strong) + "_" + c.first + "_" + c.second;
        gl::ScopeSyntax::inductionScopeNames(gl::StrSpan(payload), 2, names);
        ASSERT_TRUE(gl::equalSpans(names[0], span(c.first)));
        ASSERT_TRUE(gl::equalSpans(names[1], span(c.second)));
    }
}

// The strong chain writes the bound premise's two open arguments as marker1
// and marker2 in every premise and keeps the fixed arguments' spelling.
TEST(induction_scope, strong_chain_marks_the_bound_value_and_its_distance) {
    gl::ScratchArena& arena = stringArena();
    gl::ScratchScope frame(arena);
    const gl::StrSpan chain[3] = { span("(in3[11,12,u_10,u_4])"), span("!(=[11,u_10])"),
        span("(coprime[u_1,u_2,u_3,u_5,9,11])") };
    ASSERT_TRUE(text(gl::ScopeSyntax::inductionDoubleChainScratch(arena, chain, 3))
        == "(in3[marker1,marker2,u_10,u_4])!(=[marker1,u_10])(coprime[u_1,u_2,u_3,u_5,9,marker1])");
}

// The root drops every trailing induction segment and stops at the first other
// scope; the path check sees the scope itself and its ancestors, never a
// sibling or a descendant.
TEST(induction_scope, roots_and_paths_follow_the_validity_forest) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId branch = nm.encodePush(root, std::string("ordis_(or9[a,6,9])_((=[a,9]))"));
    const gl::NameId first = nm.encodePush(branch, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const gl::NameId second = nm.encodePush(first,
        std::string("is_(in3[it_0_lev_2_7,5,marker,4])_it_0_lev_2_8"));
    const gl::NameId sibling = nm.encodePush(branch, std::string("is_(in3[2,5,marker,4])_it_0_lev_2_9"));

    ASSERT_FALSE(gl::ScopeSyntax::isInductionScope(nm, root));
    ASSERT_FALSE(gl::ScopeSyntax::isInductionScope(nm, branch));
    ASSERT_TRUE(gl::ScopeSyntax::isInductionScope(nm, first));
    ASSERT_TRUE(gl::ScopeSyntax::isInductionScope(nm, second));
    ASSERT_EQ(gl::ScopeSyntax::inductionRootOf(nm, second), branch);
    ASSERT_EQ(gl::ScopeSyntax::inductionRootOf(nm, first), branch);
    ASSERT_EQ(gl::ScopeSyntax::inductionRootOf(nm, branch), branch);
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowInductionScope(nm, second));
    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowInductionScope(nm, branch));
    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowInductionScope(nm, root));

    const gl::StrSpan used[1] = { span("(in3[2,3,marker,4])") };
    const gl::StrSpan next[1] = { span("(in3[it_0_lev_2_7,5,marker,4])") };
    const gl::StrSpan parallel[1] = { span("(in3[2,5,marker,4])") };
    ASSERT_TRUE(gl::ScopeSyntax::inductionChainOnPath(nm, second, used, 1));
    ASSERT_TRUE(gl::ScopeSyntax::inductionChainOnPath(nm, second, next, 1));
    ASSERT_FALSE(gl::ScopeSyntax::inductionChainOnPath(nm, first, next, 1));
    ASSERT_FALSE(gl::ScopeSyntax::inductionChainOnPath(nm, second, parallel, 1));
    ASSERT_TRUE(gl::ScopeSyntax::inductionChainOnPath(nm, sibling, parallel, 1));
    ASSERT_FALSE(gl::ScopeSyntax::inductionChainOnPath(nm, sibling, used, 1));
    ASSERT_FALSE(gl::ScopeSyntax::inductionChainOnPath(nm, branch, used, 1));
}

// The sink lists each opened scope once, in the order of its first opening.
TEST(induction_scope, sink_lists_each_scope_once) {
    gl::InductionScopeSink sink;
    sink.add(gl::NameId(5));
    sink.add(gl::NameId(7));
    sink.add(gl::NameId(5));
    ASSERT_EQ(sink.count, 2);
    ASSERT_EQ(sink.scopes[0], gl::NameId(5));
    ASSERT_EQ(sink.scopes[1], gl::NameId(7));
}

// Route 5 reports the key and the marker positions it admitted through. The
// strong step's demand admits once per path: inside an induction scope its
// chain opened it refuses a second smaller value, while a goal's double key
// still admits there and an induction scope of another chain refuses nothing.
TEST(induction_scope, strong_demand_admits_once_per_path) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    gl::Memory& mb = ana.body;
    const gl::StrSpan mainScope("main", 4);
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(in3[11,12,u_10,u_4])"), mainScope, gl::InductionDemand::sum));
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(bezEq[u_1,u_4,u_5,u_6,u_12,pi_lev_3_12,u_9,pi_lev_3_13])"), mainScope));
    gl::ScratchArena& arena = stringArena();
    gl::ScratchScope frame(arena);
    const gl::StrSpan chain[2] = { span("(in3[11,12,u_10,u_4])"), span("!(=[11,u_10])") };
    const gl::ScratchString marked = gl::ScopeSyntax::inductionDoubleChainScratch(arena, chain, 2);
    mb.inductionDoubleChainId = mb.nameMap.encode(gl::StrSpan(marked));

    const gl::StrSpan step = span("(in3[r,marker,10,4])");
    gl::DoubleMarkerHit hit;
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, step, mainScope, true, &hit));
    ASSERT_EQ(hit.key, mb.inductionDoubleKey);
    ASSERT_EQ(hit.markerAt, 1);
    ASSERT_EQ(hit.otherAt, 0);

    const gl::StrSpan markedChain(marked);
    const gl::StrSpan names[2] = { span("r"), span("int_0_lev_2_5") };
    const gl::ScratchString payload = gl::ScopeSyntax::inductionScopePayloadScratch(
        arena, &markedChain, 1, names, 2);
    const gl::NameId opened = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan(payload));
    const std::string openedName = mb.nameMap.decode(opened);
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, step, gl::StrSpan(openedName)));
    const gl::StrSpan caseHead = span("(bezEq[1,4,5,6,12,force_lev_3_1,9,marker])");
    gl::DoubleMarkerHit goalHit;
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, caseHead,
        gl::StrSpan(openedName), true, &goalHit));
    ASSERT_TRUE(goalHit.key != mb.inductionDoubleKey);

    const gl::NameId other = mb.nameMap.encodePush(gl::NameMap::MAIN_ID,
        std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const std::string otherName = mb.nameMap.decode(other);
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, step, gl::StrSpan(otherName)));
}

// The eating stands at the deepest induction scope on a scope's path, else at
// `main`; an OR branch below an induction scope eats where that scope eats,
// a branch above every induction scope where `main` eats.
TEST(induction_scope, eating_position_is_the_deepest_induction_scope_on_the_path) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId branch = nm.encodePush(root, std::string("ordis_(or9[a,6,9])_((=[a,9]))"));
    const gl::NameId first = nm.encodePush(root, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const gl::NameId inner = nm.encodePush(first, std::string("ordis_(or9[b,6,9])_((=[b,9]))"));
    const gl::NameId second = nm.encodePush(inner,
        std::string("is_(in3[it_0_lev_2_7,5,marker,4])_it_0_lev_2_8"));
    ASSERT_EQ(gl::ScopeSyntax::inductionEatingPosition(nm, root), gl::NameMap::MAIN_ID);
    ASSERT_EQ(gl::ScopeSyntax::inductionEatingPosition(nm, branch), gl::NameMap::MAIN_ID);
    ASSERT_EQ(gl::ScopeSyntax::inductionEatingPosition(nm, first), first);
    ASSERT_EQ(gl::ScopeSyntax::inductionEatingPosition(nm, inner), first);
    ASSERT_EQ(gl::ScopeSyntax::inductionEatingPosition(nm, second), second);
}

// A statement in an induction scope leaves the tree when it is an open goal
// at the tree's root or above, to the root; a statement that is no goal, or
// a goal outside every induction scope, does not leave.
TEST(induction_scope, goal_exit_names_the_root_of_a_goal_hit) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId branch = nm.encodePush(root, std::string("ordis_(or9[a,6,9])_((=[a,9]))"));
    const gl::NameId first = nm.encodePush(branch, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const gl::NameId leaf = nm.encodePush(first,
        std::string("is_(in3[it_0_lev_2_7,5,marker,4])_it_0_lev_2_8"));
    const gl::NameId goal = nm.encode(std::string("(=[a,X])"));
    const gl::NameId other = nm.encode(std::string("(=[b,X])"));
    m.intToBeProved.assignSet(gl::packStatementKey(goal, root), nullptr, 0);

    gl::NameId exit = 0;
    ASSERT_TRUE(gl::ScopeSyntax::inductionGoalExit(m, goal, leaf, exit));
    ASSERT_EQ(exit, branch);
    gl::NameId untouched = 0;
    ASSERT_FALSE(gl::ScopeSyntax::inductionGoalExit(m, other, leaf, untouched));
    ASSERT_FALSE(gl::ScopeSyntax::inductionGoalExit(m, goal, branch, untouched));
    ASSERT_EQ(untouched, gl::NameId(0));
}

TEST(induction_scope, goal_exit_exits_contradiction_at_main_when_primed) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId ind = nm.encodePush(root, std::string("is_(in3[marker1,marker2,u_10,u_4])_r_d"));
    const gl::NameId fired = nm.encodePush(ind, std::string("if_(in[r,9])_shot_(p[1])"));
    const gl::NameId orBranch = nm.encodePush(root, std::string("ordis_(or9[1,6,9])_((=[1,9]))"));
    const gl::NameId underOr = nm.encodePush(orBranch, std::string("is_(in3[2,3,marker,4])_r"));

    const gl::NameId pPos = nm.encode(std::string("(p[1])"));
    const gl::NameId pNeg = nm.encode(std::string("!(p[1])"));
    const gl::NameId qPos = nm.encode(std::string("(q[1])"));
    const gl::NameId qNeg = nm.encode(std::string("!(q[1])"));
    const gl::NameId other = nm.encode(std::string("(r[1])"));

    m.intKnownStatements.insert(gl::StatementKey{ pNeg, root }, gl::StatementFlags{ true, false });
    m.intKnownStatements.insert(gl::StatementKey{ qPos, root }, gl::StatementFlags{ true, false });

    gl::NameId exit = 0;
    m.primedForContradiction = false;
    ASSERT_FALSE(gl::ScopeSyntax::inductionGoalExit(m, pPos, fired, exit));
    ASSERT_FALSE(gl::ScopeSyntax::inductionGoalExit(m, qNeg, fired, exit));

    m.primedForContradiction = true;
    ASSERT_TRUE(gl::ScopeSyntax::inductionGoalExit(m, pPos, fired, exit));
    ASSERT_EQ(exit, root);
    exit = 0;
    ASSERT_TRUE(gl::ScopeSyntax::inductionGoalExit(m, qNeg, fired, exit));
    ASSERT_EQ(exit, root);
    ASSERT_FALSE(gl::ScopeSyntax::inductionGoalExit(m, other, fired, exit));
    // Under an assumption-bearing branch (`root != MAIN_ID`), no exit occurs.
    ASSERT_FALSE(gl::ScopeSyntax::inductionGoalExit(m, pPos, underOr, exit));
}

// One order per path: the first recorded eat at a scope fixes its slot; the
// same slot stays open there, every other slot (the strong demand included)
// closes, and other scopes are unaffected.
TEST(induction_scope, eats_fix_one_slot_per_scope) {
    gl::Memory m;
    const gl::NameId root = m.nameMap.encode(std::string("main"));
    const gl::NameId child = m.nameMap.encodePush(root, std::string("child"));
    ASSERT_TRUE(m.inductionEatenSlot(child) == nullptr);
    ASSERT_TRUE(m.inductionSlotOpen(child, 5));
    ASSERT_TRUE(m.inductionSlotOpen(child, gl::Memory::kStrongInductionSlot));
    m.recordInductionEat(child, 5);
    ASSERT_EQ(*m.inductionEatenSlot(child), 5);
    ASSERT_TRUE(m.inductionSlotOpen(child, 5));
    ASSERT_FALSE(m.inductionSlotOpen(child, 6));
    ASSERT_FALSE(m.inductionSlotOpen(child, gl::Memory::kStrongInductionSlot));
    m.recordInductionEat(child, 5);
    ASSERT_EQ(m.lbMemory.inductionEats.count(), 1);
    ASSERT_TRUE(m.inductionSlotOpen(root, 6));
    m.recordInductionEat(root, gl::Memory::kStrongInductionSlot);
    ASSERT_FALSE(m.inductionSlotOpen(root, 6));
    ASSERT_EQ(m.lbMemory.inductionEats.count(), 2);
}

// The first firing in a leaf settles its tree (D-520):
// every induction scope whose parent lies on the leaf's path - the siblings
// along the path and the leaf's own children - joins the wipe drain, the
// leaf's path and other trees stay, and a later firing in the settled tree
// changes nothing.
TEST(induction_scope, first_firing_settles_its_tree_and_wipes_the_rest) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId first = nm.encodePush(root, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const gl::NameId firstSibling = nm.encodePush(root, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_9"));
    const gl::NameId leaf = nm.encodePush(first, std::string("is_(in3[it_0_lev_2_7,5,marker,4])_it_0_lev_2_8"));
    const gl::NameId leafSibling = nm.encodePush(first, std::string("is_(in3[it_0_lev_2_7,5,marker,4])_it_0_lev_2_10"));
    const gl::NameId leafChild = nm.encodePush(leaf, std::string("is_(in3[it_0_lev_2_8,6,marker,4])_it_0_lev_2_11"));
    const gl::NameId belowSibling = nm.encodePush(firstSibling, std::string("is_(in3[it_0_lev_2_9,5,marker,4])_it_0_lev_2_12"));
    const gl::NameId branch = nm.encodePush(root, std::string("ordis_(or9[a,6,9])_((=[a,9]))"));
    const gl::NameId otherTree = nm.encodePush(branch, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_13"));

    m.recordInductionFiring(leaf);
    ASSERT_FALSE(m.inductionTreeSettled(leaf));
    m.settleInductionTrees();
    ASSERT_TRUE(m.lbMemory.inductionFirings.empty());
    ASSERT_TRUE(m.inductionTreeSettled(root));
    ASSERT_TRUE(m.inductionTreeSettled(leaf));
    ASSERT_TRUE(m.inductionTreeSettled(firstSibling));
    ASSERT_FALSE(m.inductionTreeSettled(branch));
    ASSERT_FALSE(m.inductionTreeSettled(otherTree));
    ASSERT_EQ(m.pendingWipeScopes.count(), 3);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(firstSibling) != 0);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(leafSibling) != 0);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(leafChild) != 0);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(belowSibling) == 0);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(first) == 0);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(leaf) == 0);

    m.recordInductionFiring(first);
    m.settleInductionTrees();
    ASSERT_EQ(m.pendingWipeScopes.count(), 3);
    ASSERT_EQ(m.lbMemory.inductionSettledRoots.count(), 1);
}

// Two firings in one tree in the same burst: the first by decoded scope name
// settles it and the other leaf is wiped; a firing in another tree settles
// that tree on its own (D-520).
TEST(induction_scope, same_burst_firings_settle_by_the_first_decoded_name) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId earlier = nm.encodePush(root, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const gl::NameId later = nm.encodePush(root, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_9"));
    const gl::NameId branch = nm.encodePush(root, std::string("ordis_(or9[a,6,9])_((=[a,9]))"));
    const gl::NameId branchLeaf = nm.encodePush(branch, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_13"));
    const gl::NameId branchSibling = nm.encodePush(branch, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_14"));

    m.recordInductionFiring(later);
    m.recordInductionFiring(branchLeaf);
    m.recordInductionFiring(earlier);
    m.settleInductionTrees();
    ASSERT_TRUE(m.inductionTreeSettled(root));
    ASSERT_TRUE(m.inductionTreeSettled(branch));
    ASSERT_EQ(m.pendingWipeScopes.count(), 2);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(later) != 0);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(branchSibling) != 0);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(earlier) == 0);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(branchLeaf) == 0);
}

// A firing whose path is already being wiped this burst settles nothing: the
// leaf goes with its path (D-520).
TEST(induction_scope, firing_on_a_path_being_wiped_settles_nothing) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId branch = nm.encodePush(root, std::string("ordis_(or9[a,6,9])_((=[a,9]))"));
    const gl::NameId leaf = nm.encodePush(branch, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const gl::NameId sibling = nm.encodePush(branch, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_9"));
    m.pendingWipeScopes.mint(branch);
    m.recordInductionFiring(leaf);
    m.settleInductionTrees();
    ASSERT_TRUE(m.lbMemory.inductionFirings.empty());
    ASSERT_FALSE(m.inductionTreeSettled(leaf));
    ASSERT_EQ(m.pendingWipeScopes.count(), 1);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(sibling) == 0);
}

// A settled tree refuses the strong step's demand, while a goal's double key
// still admits there (D-520).
TEST(induction_scope, settled_tree_refuses_the_strong_demand) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    gl::Memory& mb = ana.body;
    const gl::StrSpan mainScope("main", 4);
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(in3[11,12,u_10,u_4])"), mainScope, gl::InductionDemand::sum));
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(bezEq[u_1,u_4,u_5,u_6,u_12,pi_lev_3_12,u_9,pi_lev_3_13])"), mainScope));
    gl::ScratchArena& arena = stringArena();
    gl::ScratchScope frame(arena);
    const gl::StrSpan chain[2] = { span("(in3[11,12,u_10,u_4])"), span("!(=[11,u_10])") };
    const gl::ScratchString marked = gl::ScopeSyntax::inductionDoubleChainScratch(arena, chain, 2);
    mb.inductionDoubleChainId = mb.nameMap.encode(gl::StrSpan(marked));

    const gl::StrSpan step = span("(in3[r,marker,10,4])");
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, step, mainScope));
    mb.lbMemory.inductionSettledRoots.mint(gl::NameMap::MAIN_ID);
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, step, mainScope));
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb,
        span("(bezEq[1,4,5,6,12,force_lev_3_1,9,marker])"), mainScope));
}

// A settled root and a pending firing leave with their scope
// (D-520); other settled roots stay.
TEST(induction_scope, settlement_state_leaves_with_its_scope) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    gl::Memory& mb = ana.body;
    const gl::NameId root = mb.nameMap.encode(std::string("main"));
    const gl::NameId branch = mb.nameMap.encodePush(root, std::string("ordis_(or9[a,6,9])_((=[a,9]))"));
    const gl::NameId leaf = mb.nameMap.encodePush(branch, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    mb.lbMemory.inductionSettledRoots.mint(branch);
    mb.lbMemory.inductionSettledRoots.mint(root);
    mb.recordInductionFiring(leaf);
    mb.wipeSubtree(branch);
    ASSERT_TRUE(mb.lbMemory.inductionFirings.empty());
    ASSERT_EQ(mb.lbMemory.inductionSettledRoots.count(), 1);
    ASSERT_TRUE(mb.lbMemory.inductionSettledRoots.lookup(root) != 0);
}

namespace {

    /// @brief One class at @p scope, with its canonical view seeded.
    ///
    /// @param memory The block.
    /// @param scope  The scope the class lives at.
    /// @param members The class members' names.
    void aliasClass(gl::Memory& memory, gl::NameId scope, std::initializer_list<std::string> members) {
        gl::EquivalenceClass equality;
        equality.setMembersFromNames(members, memory.nameMap);
        memory.assignClassesById(scope, {equality});
        seedFixtureCanonicalClasses(memory);
    }

} // namespace

// An open induction scope whose admitted name shares a class with a number or
// an ancestor block's witness joins the wipe drain; a name equal only to this
// block's own witnesses keeps its scope, and so does an in-place scope, a
// one-name scope named by a root name
// (D-545, D-546).
TEST(induction_scope, alias_scope_joins_the_wipe_drain) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.parameters.trackHistory = false;
    gl::Memory m;
    m.level = 2;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId number = nm.encodePush(root, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const gl::NameId ancestor = nm.encodePush(root, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_9"));
    const gl::NameId fresh = nm.encodePush(root, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_11"));
    const gl::NameId plain = nm.encodePush(root, std::string("is_(in3[2,3,marker,4])_9"));
    m.recordInductionEat(root, 1);
    aliasClass(m, number, {"it_0_lev_2_7", "9"});
    aliasClass(m, ancestor, {"it_0_lev_2_9", "it_0_lev_1_3"});
    aliasClass(m, fresh, {"it_0_lev_2_11", "it_0_lev_2_12"});
    analyzer.implicationSubproofs.retireAliasInductionScopes(m);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(number) != 0);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(ancestor) != 0);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(plain) == 0);
    ASSERT_TRUE(m.pendingWipeScopes.lookup(fresh) == 0);
    ASSERT_EQ(m.pendingWipeScopes.count(), 2);
}

// A scope of the strong demand carries two names; it is retired only when
// both equal root names, also when both are root names themselves: it is a
// witness scope, no in-place one. A settled tree and a block whose
// hypothesis never ate keep their scopes
// (D-545, D-546).
TEST(induction_scope, strong_alias_scope_needs_both_names_and_an_open_tree) {
    for (int variant = 0; variant < 3; ++variant) {
        gl::tests::ProverFixture analyzer("Peano");
        analyzer.parameters.trackHistory = false;
        gl::Memory m;
        m.level = 2;
        gl::NameMap& nm = m.nameMap;
        const gl::NameId root = nm.encode(std::string("main"));
        const std::string chain = "(in3[marker1,marker2,u_10,u_4])!(=[marker1,u_10])";
        m.inductionDoubleChainId = nm.encode(gl::StrSpan(chain));
        const gl::NameId both = nm.encodePush(root, "is_" + chain + "_10_int_0_lev_2_2");
        const gl::NameId half = nm.encodePush(root, "is_" + chain + "_int_0_lev_2_3_int_0_lev_2_4");
        const gl::NameId roots = nm.encodePush(root, "is_" + chain + "_10_2");
        if (variant != 2) m.recordInductionEat(root, gl::Memory::kStrongInductionSlot);
        if (variant == 1) m.lbMemory.inductionSettledRoots.mint(root);
        aliasClass(m, both, {"int_0_lev_2_2", "2"});
        aliasClass(m, half, {"int_0_lev_2_3", "2"});
        analyzer.implicationSubproofs.retireAliasInductionScopes(m);
        ASSERT_EQ(m.pendingWipeScopes.lookup(both) != 0, variant == 0);
        ASSERT_TRUE(m.pendingWipeScopes.lookup(half) == 0);
        ASSERT_EQ(m.pendingWipeScopes.lookup(roots) != 0, variant == 0);
    }
}

// The strong step's second demand, the multiplication catcher's bound premise
// x*m = n, admits m as the second factor and reports its own key. One strong
// catch per path: inside a scope that either demand's chain opened, both
// demands are refused, and the lemma-input gate closes both
// (D-566,
// D-577).
TEST(induction_scope, strong_demands_admit_one_catch_per_path) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    gl::Memory& mb = ana.body;
    const gl::StrSpan mainScope("main", 4);
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(in3[11,12,u_10,u_4])"), mainScope, gl::InductionDemand::sum));
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(in3[12,11,u_10,u_5])"), mainScope, gl::InductionDemand::product));
    ASSERT_TRUE(mb.inductionDoubleKey != 0 && mb.inductionProductKey != 0
        && mb.inductionDoubleKey != mb.inductionProductKey);
    gl::ScratchArena& arena = stringArena();
    gl::ScratchScope frame(arena);
    const gl::StrSpan sumChain[2] = { span("(in3[11,12,u_10,u_4])"), span("!(=[11,u_10])") };
    const gl::StrSpan productChain[2] = { span("(in3[12,11,u_10,u_5])"), span("!(=[11,u_10])") };
    const gl::ScratchString sumMarked = gl::ScopeSyntax::inductionDoubleChainScratch(arena, sumChain, 2);
    const gl::ScratchString productMarked = gl::ScopeSyntax::inductionDoubleChainScratch(arena, productChain, 2);
    ASSERT_TRUE(text(productMarked) == "(in3[marker1,marker2,u_10,u_5])!(=[marker2,u_10])");
    mb.inductionDoubleChainId = mb.nameMap.encode(gl::StrSpan(sumMarked));
    mb.inductionProductChainId = mb.nameMap.encode(gl::StrSpan(productMarked));

    const gl::StrSpan factor = span("(in3[p,marker,10,5])");
    gl::DoubleMarkerHit hit;
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, factor, mainScope, true, &hit));
    ASSERT_EQ(hit.key, mb.inductionProductKey);
    ASSERT_EQ(hit.markerAt, 1);
    ASSERT_EQ(hit.otherAt, 0);
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, factor, mainScope, false));

    const gl::StrSpan names[2] = { span("p"), span("int_0_lev_2_5") };
    const gl::StrSpan productSpan(productMarked);
    const gl::NameId productScope = mb.nameMap.encodePush(gl::NameMap::MAIN_ID,
        gl::StrSpan(gl::ScopeSyntax::inductionScopePayloadScratch(arena, &productSpan, 1, names, 2)));
    const std::string productName = mb.nameMap.decode(productScope);
    const gl::StrSpan sumSpan(sumMarked);
    const gl::NameId sumScope = mb.nameMap.encodePush(gl::NameMap::MAIN_ID,
        gl::StrSpan(gl::ScopeSyntax::inductionScopePayloadScratch(arena, &sumSpan, 1, names, 2)));
    const std::string sumName = mb.nameMap.decode(sumScope);
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, factor, gl::StrSpan(productName)));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, factor, gl::StrSpan(sumName)));
    const gl::StrSpan summand = span("(in3[r,marker,10,4])");
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, summand, gl::StrSpan(productName)));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, summand, gl::StrSpan(sumName)));
    // Below main outside any induction scope both still admit.
    gl::DoubleMarkerHit atMain;
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, summand, mainScope, true, &atMain));
    ASSERT_EQ(atMain.key, mb.inductionDoubleKey);
}

// A block's induction implications are its first hypothesis and, in a strong
// step block, the multiplication catcher; a firing of either marks its head
// as the hypothesis head. No id names a rule in other blocks
// (D-566).
TEST(induction_scope, both_strong_hypotheses_are_induction_implications) {
    gl::Memory m;
    ASSERT_FALSE(m.isInductionHypothesisRule(0));
    ASSERT_FALSE(m.isInductionHypothesisRule(7));
    m.recursionAuxyImplId = 7;
    ASSERT_TRUE(m.isInductionHypothesisRule(7));
    ASSERT_FALSE(m.isInductionHypothesisRule(9));
    m.recursionProductImplId = 9;
    ASSERT_TRUE(m.isInductionHypothesisRule(9));
    ASSERT_TRUE(m.isInductionHypothesisRule(7));
    ASSERT_FALSE(m.isInductionHypothesisRule(8));
    ASSERT_FALSE(m.isInductionHypothesisRule(0));
}

// One unfolding of I1's existence (the divisors D of n with a least element
// p) offers both strong demands a witness: x with p + x = n through the head
// p <= n, d with p * d = n through the head p | n. Each catch opens its own
// scope, named by its demand's chain and its two names; each scope gets its
// own copy of the path D, p and its own catch, never the other one, and main
// gets none of them (D-566).
TEST(induction_scope, two_catches_of_one_unfolding_get_separate_scopes) {
    gl::tests::ProverFixture ea("FTA");
    const std::string compiled =
        ea.structuralCompiler.compileExpression("!(>[D](divisorSet[N,a,m,t,n,D])!(hasMinimum[N,a,D]))");
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    const std::map<std::string, std::string> values{
        {"N", "1"}, {"a", "4"}, {"m", "5"}, {"t", "7"}, {"n", "9"}};
    for (const std::string& argument : ce::getArgs(compiled)) ASSERT_EQ(values.count(argument), std::size_t(1));
    const std::string source = ce::replaceKeysInString(compiled, values);
    ea.parameters.trackHistory = true;
    gl::Memory memory;
    memory.level = 2;
    memory.nameMap.encode(gl::StrSpan("main", 4));
    const gl::StrSpan mainScope("main", 4);
    ASSERT_TRUE(ea.admissionMemory.updateAdmissionMapIntegrationDouble(memory,
        span("(in3[11,12,u_9,u_4])"), mainScope, gl::InductionDemand::sum));
    ASSERT_TRUE(ea.admissionMemory.updateAdmissionMapIntegrationDouble(memory,
        span("(in3[12,11,u_9,u_5])"), mainScope, gl::InductionDemand::product));
    // The lemma's induction variable n, recorded with the demands as the grid
    // builder records it (D-601).
    memory.inductionVariableDigits[0] = 9;
    memory.inductionVariableDigitCount = 1;
    {
        gl::ScratchArena& strings = stringArena();
        gl::ScratchScope frame(strings);
        const gl::StrSpan sumChain[2] = { span("(in3[11,12,u_9,u_4])"), span("!(=[11,u_9])") };
        const gl::StrSpan productChain[2] = { span("(in3[12,11,u_9,u_5])"), span("!(=[11,u_9])") };
        memory.inductionDoubleChainId = memory.nameMap.encode(
            gl::StrSpan(gl::ScopeSyntax::inductionDoubleChainScratch(strings, sumChain, 2)));
        memory.inductionProductChainId = memory.nameMap.encode(
            gl::StrSpan(gl::ScopeSyntax::inductionDoubleChainScratch(strings, productChain, 2)));
    }
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    int levels[2] = {0, 2};
    gl::DisintProducts output(&arena);
    ea.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), memory, 0, false,
        mainScope, output, true, false, levels, 2, true);
    std::map<std::string, std::set<std::string>> byScope;
    output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan validity) {
        byScope[validity.toStdString()].insert(text.toStdString());
    });

    const std::string prefix = "main_boundary_is_";
    const std::string sumMarked = memory.nameMap.decode(memory.inductionDoubleChainId);
    const std::string productMarked = memory.nameMap.decode(memory.inductionProductChainId);
    std::string sumScope, productScope;
    for (const auto& entry : byScope) {
        if (entry.first.rfind(prefix + sumMarked + "_", 0) == 0) {
            ASSERT_TRUE(sumScope.empty());
            sumScope = entry.first;
        }
        if (entry.first.rfind(prefix + productMarked + "_", 0) == 0) {
            ASSERT_TRUE(productScope.empty());
            productScope = entry.first;
        }
    }
    ASSERT_FALSE(sumScope.empty());
    ASSERT_FALSE(productScope.empty());
    const std::string sumPayload = sumScope.substr(std::string("main_boundary_").size());
    const std::string productPayload = productScope.substr(std::string("main_boundary_").size());
    gl::StrSpan sumNames[2], productNames[2];
    gl::ScopeSyntax::inductionScopeNames(gl::StrSpan(sumPayload), 2, sumNames);
    gl::ScopeSyntax::inductionScopeNames(gl::StrSpan(productPayload), 2, productNames);
    const std::string p = productNames[0].toStdString();
    const std::string d = productNames[1].toStdString();
    const std::string x = sumNames[1].toStdString();
    ASSERT_EQ(sumNames[0].toStdString(), p);

    std::string minimum;
    for (const std::string& statement : byScope[productScope])
        if (statement.rfind("(minimum[1,4,", 0) == 0) minimum = statement;
    ASSERT_FALSE(minimum.empty());
    const std::vector<std::string> minimumArgs = ce::getArgs(minimum);
    const std::string D = minimumArgs[2];
    ASSERT_EQ(minimumArgs[3], p);
    for (const std::string& scope : { sumScope, productScope }) {
        ASSERT_EQ(byScope[scope].count("(divisorSet[1,4,5,7,9," + D + "])"), std::size_t(1));
        ASSERT_EQ(byScope[scope].count("(minimum[1,4," + D + "," + p + "])"), std::size_t(1));
        ASSERT_EQ(byScope[scope].count("(preorder[1,5," + p + ",9])"), std::size_t(1));
    }
    ASSERT_EQ(byScope[sumScope].count("(in3[" + p + "," + x + ",9,4])"), std::size_t(1));
    ASSERT_EQ(byScope[productScope].count("(in3[" + p + "," + d + ",9,5])"), std::size_t(1));
    ASSERT_EQ(byScope[sumScope].count("(in3[" + p + "," + d + ",9,5])"), std::size_t(0));
    ASSERT_EQ(byScope[productScope].count("(in3[" + p + "," + x + ",9,4])"), std::size_t(0));
    ASSERT_EQ(byScope["main"].count("(divisorSet[1,4,5,7,9," + D + "])"), std::size_t(0));
    ASSERT_EQ(byScope["main"].count("(minimum[1,4," + D + "," + p + "])"), std::size_t(0));
}

// In a strong step block both catches record their two names as size
// markers, the strong step's sizes; outside a strong step block a catch
// records none (D-584).
TEST(induction_scope, strong_catch_records_its_names_as_size_markers) {
    for (const bool strongStep : { true, false }) {
        gl::tests::ProverFixture ea("FTA");
        const std::string compiled =
            ea.structuralCompiler.compileExpression("!(>[D](divisorSet[N,a,m,t,n,D])!(hasMinimum[N,a,D]))");
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        const std::map<std::string, std::string> values{
            {"N", "1"}, {"a", "4"}, {"m", "5"}, {"t", "7"}, {"n", "9"}};
        const std::string source = ce::replaceKeysInString(compiled, values);
        ea.parameters.trackHistory = true;
        gl::Memory memory;
        memory.level = 2;
        memory.nameMap.encode(gl::StrSpan("main", 4));
        memory.recursionHypothesisId = memory.nameMap.encode(gl::StrSpan("(in2[rec,9,3])"));
        memory.strongStepBlock = strongStep;
        if (strongStep) memory.inductionZeroId = memory.nameMap.encode(gl::StrSpan("2", 1));
        const gl::StrSpan mainScope("main", 4);
        ASSERT_TRUE(ea.admissionMemory.updateAdmissionMapIntegrationDouble(memory,
            span("(in3[11,12,u_9,u_4])"), mainScope, gl::InductionDemand::sum));
        ASSERT_TRUE(ea.admissionMemory.updateAdmissionMapIntegrationDouble(memory,
            span("(in3[12,11,u_9,u_5])"), mainScope, gl::InductionDemand::product));
        // The lemma's induction variable n, recorded with the demands as the
        // grid builder records it (D-601).
        memory.inductionVariableDigits[0] = 9;
        memory.inductionVariableDigitCount = 1;
        {
            gl::ScratchArena& strings = stringArena();
            gl::ScratchScope frame(strings);
            const gl::StrSpan sumChain[2] = { span("(in3[11,12,u_9,u_4])"), span("!(=[11,u_9])") };
            const gl::StrSpan productChain[2] = { span("(in3[12,11,u_9,u_5])"), span("!(=[11,u_9])") };
            memory.inductionDoubleChainId = memory.nameMap.encode(
                gl::StrSpan(gl::ScopeSyntax::inductionDoubleChainScratch(strings, sumChain, 2)));
            memory.inductionProductChainId = memory.nameMap.encode(
                gl::StrSpan(gl::ScopeSyntax::inductionDoubleChainScratch(strings, productChain, 2)));
        }
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        int levels[2] = {0, 2};
        gl::DisintProducts output(&arena);
        ea.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), memory, 0, false,
            mainScope, output, true, false, levels, 2, true);
        std::set<std::string> caught;
        output.statements.forEachSorted([&](gl::StrSpan, gl::StrSpan validity) {
            const std::string scope = validity.toStdString();
            const std::string prefix = "main_boundary_is_";
            if (scope.rfind(prefix, 0) != 0) return;
            gl::StrSpan names[2];
            const std::string payload = scope.substr(std::string("main_boundary_").size());
            gl::ScopeSyntax::inductionScopeNames(gl::StrSpan(payload), 2, names);
            caught.insert(names[0].toStdString());
            caught.insert(names[1].toStdString());
        });
        ASSERT_EQ(caught.size(), std::size_t(3));
        for (const std::string& name : caught) {
            const int32_t value = memory.valueInterner.lookup(gl::StrSpan(name));
            ASSERT_EQ(value != 0 && memory.lbMemory.sizeMarkers.lookup(value) != 0, strongStep);
        }
        ASSERT_EQ(memory.lbMemory.sizeMarkers.count() >= 3, strongStep);
    }
}

// A chain splits at the parenthesis that closes each premise, a negation
// included and nested parentheses inside an argument kept whole
// (D-575).
TEST(induction_scope, chain_splits_into_its_premises) {
    gl::StrSpan out[4];
    const char* chain =
        "(in3[marker1,marker2,u_9,u_5])!(=[marker2,u_9])(=[s(u_rec),u_2])(preorder[u_1,u_4,u_7,marker2])";
    ASSERT_EQ(gl::ScopeSyntax::splitChainElements(span(chain), out, 4), 4);
    ASSERT_TRUE(gl::equalSpans(out[0], span("(in3[marker1,marker2,u_9,u_5])")));
    ASSERT_TRUE(gl::equalSpans(out[1], span("!(=[marker2,u_9])")));
    ASSERT_TRUE(gl::equalSpans(out[2], span("(=[s(u_rec),u_2])")));
    ASSERT_TRUE(gl::equalSpans(out[3], span("(preorder[u_1,u_4,u_7,marker2])")));
    ASSERT_EQ(gl::ScopeSyntax::splitChainElements(span(""), out, 4), 0);
}

// The fully specified premises of a hypothesis as ground statements: a strong
// catch fills marker1 and marker2 with its two names and every fixed argument
// loses its u_ prefix, a repeated one included. A premise with a variable is
// no missing expression; without a catch a marker is a variable
// (D-575).
TEST(induction_scope, ground_premises_fill_the_markers_and_drop_the_fixed_prefix) {
    gl::ScratchArena& arena = stringArena();
    gl::ScratchScope frame(arena);
    const gl::StrSpan premises[5] = { span("(in3[marker1,marker2,u_9,u_5])"), span("!(=[marker2,u_9])"),
        span("(preorder[u_1,u_4,u_7,marker2])"), span("(in3[11,marker2,u_9,u_5])"),
        span("(in3[u_7,u_7,u_9,u_4])") };
    const gl::StrSpan names[2] = { span("int_0_lev_2_5"), span("int_0_lev_2_6") };
    gl::ScratchString ground[5];
    ASSERT_EQ(gl::ScopeSyntax::groundHypothesisPremisesScratch(arena, premises, 5, names, 2, ground, 5), 4);
    ASSERT_TRUE(text(ground[0]) == "(in3[int_0_lev_2_5,int_0_lev_2_6,9,5])");
    ASSERT_TRUE(text(ground[1]) == "!(=[int_0_lev_2_6,9])");
    ASSERT_TRUE(text(ground[2]) == "(preorder[1,4,7,int_0_lev_2_6])");
    ASSERT_TRUE(text(ground[3]) == "(in3[7,7,9,4])");
    ASSERT_EQ(gl::ScopeSyntax::groundHypothesisPremisesScratch(arena, premises, 5, nullptr, 0, ground, 5), 1);
    ASSERT_TRUE(text(ground[0]) == "(in3[7,7,9,4])");
}

namespace {

    /// @brief Prepare a fresh FTA2 block for strong catches: the sum and
    ///        product demands filed at main, their marked chains, and the
    ///        multiplication catcher as the block's installed hypothesis rule.
    ///
    /// @param ea           The FTA2 fixture.
    /// @param memory       The fresh block.
    /// @param productChain The catcher's premises, instruction form; the first
    ///                     is the bound premise.
    /// @param productN     The premise count.
    /// @param catcher      The catcher rule's text.
    void prepareStrongCatchBlock(gl::tests::ProverFixture& ea, gl::Memory& memory,
            const gl::StrSpan* productChain, int32_t productN, const char* catcher) {
        memory.level = 2;
        memory.nameMap.encode(gl::StrSpan("main", 4));
        const gl::StrSpan mainScope("main", 4);
        ASSERT_TRUE(ea.admissionMemory.updateAdmissionMapIntegrationDouble(memory,
            span("(in3[11,12,u_9,u_4])"), mainScope, gl::InductionDemand::sum));
        ASSERT_TRUE(ea.admissionMemory.updateAdmissionMapIntegrationDouble(memory,
            productChain[0], mainScope, gl::InductionDemand::product));
        // The lemma's induction variable n, recorded with the demands as the
        // grid builder records it (D-601).
        memory.inductionVariableDigits[0] = 9;
        memory.inductionVariableDigitCount = 1;
        gl::ScratchArena& strings = stringArena();
        gl::ScratchScope frame(strings);
        const gl::StrSpan sumChain[2] = { span("(in3[11,12,u_9,u_4])"), span("!(=[11,u_9])") };
        memory.inductionDoubleChainId = memory.nameMap.encode(
            gl::StrSpan(gl::ScopeSyntax::inductionDoubleChainScratch(strings, sumChain, 2)));
        memory.inductionProductChainId = memory.nameMap.encode(
            gl::StrSpan(gl::ScopeSyntax::inductionDoubleChainScratch(strings, productChain, productN)));
        memory.recursionProductImplId = memory.ruleInterner.encode(catcher);
    }

    /// @brief The one product-catch scope of a block: the scope named by the
    ///        product chain directly below main.
    ///
    /// @param memory The block after the catch.
    /// @return The scope name; a test failure when there is none or several.
    std::string productCatchScope(const gl::Memory& memory) {
        const std::string prefix = "main_boundary_is_" + memory.nameMap.decode(memory.inductionProductChainId) + "_";
        std::string found;
        for (gl::NameId id = 1; id <= memory.nameMap.nameCount(); ++id) {
            const std::string name = memory.nameMap.decode(id);
            if (name.rfind(prefix, 0) != 0 || name.find("_boundary_", prefix.size()) != std::string::npos) continue;
            ASSERT_TRUE(found.empty());
            found = name;
        }
        ASSERT_FALSE(found.empty());
        return found;
    }

} // namespace

// A strong catch fills both markers of its demand's chain. Each premise left
// with only fixed arguments and the two names that can key an OR park is a
// candidate for the hypothesis's missing expression in the new scope,
// collected with the catching rule as source; the bound premise and the
// distance cannot key a park. The statement door files a candidate only when
// the catch's products leave it missing: d >= 2 is filed, p | n, which the
// unfolding publishes in the scope, is not (D-575).
TEST(induction_scope, strong_catch_files_the_premise_its_scope_misses) {
    gl::tests::ProverFixture ea("FTA");
    const std::string compiled =
        ea.structuralCompiler.compileExpression("!(>[D](divisorSet[N,a,m,t,n,D])!(hasMinimum[N,a,D]))");
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    const std::map<std::string, std::string> values{
        {"N", "1"}, {"a", "4"}, {"m", "5"}, {"t", "7"}, {"n", "9"}};
    const std::string source = ce::replaceKeysInString(compiled, values);
    ea.parameters.trackHistory = true;
    const gl::StrSpan productChain[4] = { span("(in3[12,11,u_9,u_5])"), span("!(=[11,u_9])"),
        span("(preorder[u_1,u_5,12,u_9])"), span("(preorder[u_1,u_4,u_7,11])") };
    const char* catcher = "(>[11,12](in3[12,11,u_9,u_5])(>[]!(=[11,u_9])(>[](preorder[u_1,u_5,12,u_9])"
        "(>[](preorder[u_1,u_4,u_7,11])(prime[u_1,u_4,u_5,u_6,u_7,11])))))";
    const gl::StrSpan mainScope("main", 4);
    int levels[2] = {0, 2};

    gl::Memory collected;
    prepareStrongCatchBlock(ea, collected, productChain, 4, catcher);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DisintProducts output(&arena);
    ea.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), collected, 0, false,
        mainScope, output, true, false, levels, 2, true);
    const std::string productScope = productCatchScope(collected);
    gl::StrSpan names[2];
    const std::string productPayload = productScope.substr(std::string("main_boundary_").size());
    gl::ScopeSyntax::inductionScopeNames(gl::StrSpan(productPayload), 2, names);
    const std::string p = names[0].toStdString();
    const std::string d = names[1].toStdString();
    std::set<std::tuple<std::string, std::string, std::string>> demands;
    output.hypothesisDemands.forEachSortedWithSource([&](gl::StrSpan premise, gl::StrSpan scope, gl::StrSpan from) {
        demands.insert(std::make_tuple(premise.toStdString(), scope.toStdString(), from.toStdString()));
    });
    const std::set<std::tuple<std::string, std::string, std::string>> expected{
        std::make_tuple("(preorder[1,4,7," + d + "])", productScope, std::string(catcher)),
        std::make_tuple("(preorder[1,5," + p + ",9])", productScope, std::string(catcher)) };
    ASSERT_TRUE(demands == expected);
    ASSERT_EQ(collected.overallHashMemory.admissionMapOrdis2.count(), 0);

    gl::Memory filed;
    prepareStrongCatchBlock(ea, filed, productChain, 4, catcher);
    const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(source), filed, 0, 1, levels, 2, origin,
        -1, -1, mainScope, false);
    const std::string doorScope = productCatchScope(filed);
    const std::string doorPayload = doorScope.substr(std::string("main_boundary_").size());
    gl::ScopeSyntax::inductionScopeNames(gl::StrSpan(doorPayload), 2, names);
    const std::string doorP = names[0].toStdString();
    const std::string doorD = names[1].toStdString();
    const auto demandsAt = [&](const std::string& premise) {
        int64_t pk = 0;
        if (!gl::lookupTemplateKey(filed.templateInterner, filed.nameMap, premise, doorScope, pk))
            return gl::AdmissionOrdis2ValueSet(gl::DecodedAdmissionOrdis2ValueLess{ &filed.ruleInterner });
        return gl::admissionOrdis2RecordsAt(filed.overallHashMemory.admissionMapOrdis2, pk, filed.ruleInterner);
    };
    const gl::AdmissionOrdis2ValueSet missing = demandsAt("(preorder[1,4,7," + doorD + "])");
    ASSERT_EQ(missing.size(), std::size_t(1));
    ASSERT_EQ(missing.begin()->sourceImplId, filed.recursionProductImplId);
    ASSERT_TRUE(missing.begin()->levels.empty());
    const std::string published = "(preorder[1,5," + doorP + ",9])";
    ASSERT_TRUE(gl::lookupStatementFlags(filed.intKnownStatements, filed.nameMap,
        gl::StrSpan(published), gl::StrSpan(doorScope)) != nullptr);
    ASSERT_TRUE(demandsAt(published).empty());
    ASSERT_EQ(filed.overallHashMemory.admissionMapOrdis2.count(), 1);
}

// A forced disintegration in a strong step block records the forced witnesses
// typed `(1)` that index a structure of the expansion with their minting scope
// for the successor demand: the end index k of a shot `primeFactorSeq`
// existence head (typed by `in[k,N]`, named by the sequence P's domain
// `sequence(0,k,P)`), not the sequence P. A block without the strong induction
// demand records nothing (D-571, D-739).
TEST(induction_scope, forced_witness_typed_one_records_its_successor_demand) {
    gl::tests::ProverFixture ea("FTA");
    const gl::StrSpan mainScope("main", 4);
    const std::string source = ea.structuralCompiler.compileExpression(
        "!(>[10](in[10,1])(>[11](sequence[1,4,2,10,11])!(primeFactorSeq[1,3,4,5,2,6,7,10,11,9])))");
    ea.structuralCompiler.compileSupportingFamilies();
    int levels[2] = {0, 2};
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);

    gl::Memory strong;
    strong.level = 2;
    strong.nameMap.encode(mainScope);
    ASSERT_TRUE(ea.admissionMemory.updateAdmissionMapIntegrationDouble(strong,
        span("(in3[11,12,u_9,u_4])"), mainScope, gl::InductionDemand::sum));
    ASSERT_TRUE(strong.inductionDoubleKey != 0);
    // The lemma's induction variable n, recorded with the demand as the grid
    // builder records it (D-601).
    strong.inductionVariableDigits[0] = 9;
    strong.inductionVariableDigitCount = 1;
    gl::DisintProducts output(&arena);
    ea.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), strong, 0, true,
        mainScope, output, true, false, levels, 2, true);
    std::set<std::pair<std::string, std::string>> demands;
    output.successorDemands.forEachSorted([&](gl::StrSpan witness, gl::StrSpan scope) {
        demands.insert(std::make_pair(witness.toStdString(), scope.toStdString()));
    });
    ASSERT_EQ(demands.size(), std::size_t(1));
    const std::string k = demands.begin()->first;
    ASSERT_EQ(demands.begin()->second, std::string("main"));
    ASSERT_EQ(k.rfind("force_lev_2_", 0), std::size_t(0));
    bool typed = false;
    output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan) {
        if (text.toStdString() == "(in[" + k + ",1])") typed = true;
    });
    ASSERT_TRUE(typed);

    gl::Memory plain;
    plain.level = 2;
    plain.nameMap.encode(mainScope);
    gl::DisintProducts plainOutput(&arena);
    ea.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), plain, 0, true,
        mainScope, plainOutput, true, false, levels, 2, true);
    ASSERT_TRUE(plainOutput.statements.count() > 0);
    ASSERT_EQ(plainOutput.successorDemands.count(), 0);
}

// A forced number witness of a strong step block that indexes no structure of
// its expansion demands no successor: the cofactor p of a shot `1 ∣ n`
// (`preorder[N,*,i1,n]` = ∃p ∈ N: 1·p = n) is typed `(1)` and published, but
// the expansion has no forced witness typed `P(...)` that could name it
// (D-739).
TEST(induction_scope, forced_number_witness_without_structure_demands_no_successor) {
    gl::tests::ProverFixture ea("FTA");
    const gl::StrSpan mainScope("main", 4);
    const std::string source = "(preorder[1,5,6,9])";
    int levels[2] = {0, 2};
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);

    gl::Memory strong;
    strong.level = 2;
    strong.nameMap.encode(mainScope);
    ASSERT_TRUE(ea.admissionMemory.updateAdmissionMapIntegrationDouble(strong,
        span("(in3[11,12,u_9,u_4])"), mainScope, gl::InductionDemand::sum));
    ASSERT_TRUE(strong.inductionDoubleKey != 0);
    strong.inductionVariableDigits[0] = 9;
    strong.inductionVariableDigitCount = 1;
    gl::DisintProducts output(&arena);
    ea.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), strong, 0, true,
        mainScope, output, true, false, levels, 2, true);
    std::string witness;
    output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan) {
        const std::string t = text.toStdString();
        if (t.rfind("(in[force_lev_2_", 0) == 0 && t.size() > 7 && t.compare(t.size() - 4, 4, ",1])") == 0)
            witness = t.substr(4, t.size() - 8);
    });
    ASSERT_FALSE(witness.empty());
    bool product = false;
    output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan) {
        if (text.toStdString() == "(in3[6," + witness + ",9,5])") product = true;
    });
    ASSERT_TRUE(product);
    ASSERT_EQ(output.successorDemands.count(), 0);
}

// The successor demand of a forced witness is `(in2[w,marker,s])`, s the
// successor argument of the block's recursion hypothesis, in the algebra
// admission map at the scope that minted the witness and nowhere else
// (D-571).
TEST(induction_scope, forced_successor_demand_is_filed_at_the_minting_scope) {
    gl::tests::ProverFixture ea("FTA");
    const gl::StrSpan mainScope("main", 4);
    gl::Memory block;
    block.level = 2;
    block.nameMap.encode(mainScope);
    ASSERT_TRUE(ea.admissionMemory.updateAdmissionMapIntegrationDouble(block,
        span("(in3[11,12,u_9,u_4])"), mainScope, gl::InductionDemand::sum));
    block.recursionHypothesisId = block.nameMap.encode(span("(in2[rec,9,3])"));
    const gl::NameId minted = block.nameMap.encodePush(gl::NameMap::MAIN_ID,
        std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const std::string mintedName = block.nameMap.decode(minted);

    const int32_t before = block.overallHashMemory.admissionMap.count();
    ea.admissionMemory.fileForcedSuccessorDemand(block, span("force_lev_2_5"), gl::StrSpan(mintedName));
    ASSERT_EQ(block.overallHashMemory.admissionMap.count(), before + 1);
    int64_t pk = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(block.templateInterner, block.nameMap,
        "(in2[force_lev_2_5,marker,3])", mintedName, pk));
    ASSERT_TRUE(block.overallHashMemory.admissionMap.lookup(pk) != 0);

    // An ordinary value under the recursion status: the successor it admits
    // becomes a product of recursion, and the value keeps the ordinary gate.
    const int32_t id = block.overallHashMemory.admissionMap.lookup(pk);
    ASSERT_EQ(block.overallHashMemory.admissionMap.runLen(id), 1);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    int32_t length = 0;
    const char* bytes = block.overallHashMemory.admissionMap.peekRecordBytes(id, 0, length, arena);
    const gl::AdmissionValueBlobView view(bytes, length);
    ASSERT_EQ(view.flagByte(), gl::kAdmissionRecursionStatusFlag);
    ASSERT_FALSE(view.isRecursionOwned());
    ASSERT_TRUE(view.hasRecursionStatus());
    ASSERT_TRUE(gl::admissionKeyHasRecursionStatus(block.overallHashMemory.admissionMap, pk, arena));
    int64_t mainPk = 0;
    ASSERT_FALSE(gl::lookupTemplateKey(block.templateInterner, block.nameMap,
        "(in2[force_lev_2_5,marker,3])", "main", mainPk)
        && block.overallHashMemory.admissionMap.lookup(mainPk) != 0);
}

// At a minting scope with an equivalence class the admission chain is
// canonicalized: its fixed arguments become u_ names, and the renamer accepts
// only those and numbered arguments. The successor demand still lands as
// (in2[w,marker,s]) at that scope, its chain carrying a free number where the
// demand has its marker (D-571).
TEST(induction_scope, forced_successor_demand_is_filed_at_a_scope_with_equalities) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory& block = ea.body;
    const gl::StrSpan mainScope("main", 4);
    ASSERT_TRUE(ea.admissionMemory.updateAdmissionMapIntegrationDouble(block,
        span("(in3[11,12,u_9,u_4])"), mainScope, gl::InductionDemand::sum));
    block.recursionHypothesisId = block.nameMap.encode(span("(in2[rec,9,3])"));
    const gl::NameId minted = block.nameMap.encodePush(gl::NameMap::MAIN_ID,
        std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const std::string mintedName = block.nameMap.decode(minted);

    int level = 2;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> rows(&gl::genScratchArenas().forSlot(0), &dirty);
    ea.statementMemory.addStatement(gl::StrSpan("(=[a,b])", 8), block, true, &level, 1,
        gl::TransientOrigin{true, gl::OriginTag::broadcast, nullptr, 0}, gl::StrSpan(mintedName), rows);
    ea.canonicalizer.initializeCanonicalScope(block, minted);
    const int32_t bucket = block.canonicalEquivalenceClassesMap.lookup(minted);
    ASSERT_TRUE(bucket != 0 && block.canonicalEquivalenceClassesMap.runLen(bucket) != 0);

    ea.admissionMemory.fileForcedSuccessorDemand(block, span("force_lev_2_5"), gl::StrSpan(mintedName));
    int64_t pk = 0;
    ASSERT_TRUE(gl::lookupTemplateKey(block.templateInterner, block.nameMap,
        "(in2[force_lev_2_5,marker,3])", mintedName, pk));
    ASSERT_TRUE(block.overallHashMemory.admissionMap.lookup(pk) != 0);
}

// The `_if_` scope of a hypothesis firing: `if_`, the firing's matched
// premises in their order, `_shot_` and the fired head. Only a payload with
// something after the prefix is an `_if_` payload, and no other scope kind is
// one (D-723, D-724).
TEST(induction_scope, if_scope_payload_names_the_matched_premises) {
    gl::ScratchArena& arena = stringArena();
    gl::ScratchScope frame(arena);
    const gl::StrSpan premises[2] = { span("(in3[rec,5,9,+])"), span("(in[rec,1])") };
    const gl::ScratchString payload =
        gl::ScopeSyntax::ifScopePayloadScratch(arena, premises, 2, span("(p[rec])"));
    ASSERT_TRUE(text(payload) == "if_(in3[rec,5,9,+])(in[rec,1])_shot_(p[rec])");
    ASSERT_TRUE(gl::ScopeSyntax::isIfScopePayload(gl::StrSpan(payload)));
    ASSERT_FALSE(gl::ScopeSyntax::isInductionScopePayload(gl::StrSpan(payload)));
    ASSERT_FALSE(gl::ScopeSyntax::isIfScopePayload(span("if_")));
    ASSERT_FALSE(gl::ScopeSyntax::isIfScopePayload(span("is_(in3[2,3,marker,4])_it_0_lev_2_7")));
    ASSERT_FALSE(gl::ScopeSyntax::isIfScopePayload(span("ordis_(or9[a,6,9])_((=[a,9]))")));
    ASSERT_FALSE(gl::ScopeSyntax::isIfScopePayload(span("(implication3[if_0,9])")));
}

// An `_if_` scope is a fence like an induction scope: a scope is at or below
// one when its path holds one, and a scope's fence root is the first scope on
// its path that is neither an induction scope nor an `_if_` scope
// (D-723).
// An `_if_` payload splits back into its premises and its shot head: a
// negated premise, a premise with nested parentheses and the head each come
// back verbatim (D-724).
TEST(induction_scope, if_scope_payload_parts_split_premises_and_shot_head) {
    gl::ScratchArena& arena = stringArena();
    gl::ScratchScope frame(arena);
    const gl::StrSpan premises[3] = { span("!(=[m,10])"), span("(in3[m,6,10,4])"),
                                      span("(>[x](in[x,1])(in[m,1]))") };
    const gl::ScratchString payload =
        gl::ScopeSyntax::ifScopePayloadScratch(arena, premises, 3, span("(bezGcd[1,4,5,9,m])"));
    gl::StrSpan parts[4];
    gl::StrSpan head;
    const int32_t n = gl::ScopeSyntax::ifScopePayloadParts(gl::StrSpan(payload), parts, 4, head);
    ASSERT_EQ(n, 3);
    for (int32_t i = 0; i < 3; ++i) ASSERT_TRUE(gl::equalSpans(parts[i], premises[i]));
    ASSERT_TRUE(gl::equalSpans(head, span("(bezGcd[1,4,5,9,m])")));
    // One premise and a negated head.
    const gl::StrSpan one[1] = { span("(in[rec,1])") };
    const gl::ScratchString single = gl::ScopeSyntax::ifScopePayloadScratch(arena, one, 1, span("!(p[rec])"));
    ASSERT_EQ(gl::ScopeSyntax::ifScopePayloadParts(gl::StrSpan(single), parts, 1, head), 1);
    ASSERT_TRUE(gl::equalSpans(parts[0], span("(in[rec,1])")));
    ASSERT_TRUE(gl::equalSpans(head, span("!(p[rec])")));
}

// An atom over an operation the batch declares cancellative reports its two
// inputs and its output; an undeclared operation, another shape and a batch
// without a declaration report nothing (D-680, D-724).
TEST(induction_scope, cancellative_operation_slots_of_a_declared_operation) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.definitions.syncStaticImage();
    const gl::StaticCoreConfig* in3 = ana.definitions.staticImage().coreConfig(span("in3"));
    const gl::StaticCoreConfig* in = ana.definitions.staticImage().coreConfig(span("in"));
    ASSERT_TRUE(in3 != nullptr && in != nullptr);
    const gl::StrSpan anchor[6] = { span("1"), span("2"), span("3"), span("4"), span("5"), span("6") };
    gl::StrSpan sum[4] = { span("a"), span("b"), span("c"), span("4") };
    gl::StrSpan product[4] = { span("a"), span("b"), span("c"), span("5") };
    gl::StrSpan typing[2] = { span("a"), span("1") };
    int32_t first = -1;
    int32_t second = -1;
    int32_t output = -1;
    ana.parameters.cancellativeAnchorPositionCount = 0;
    ASSERT_FALSE(gl::cancellativeOperationSlots(*in3, sum, 4, anchor, 6, ana.parameters, first, second, output));
    ana.parameters.cancellativeAnchorPositions[0] = 4;
    ana.parameters.cancellativeAnchorPositionCount = 1;
    ASSERT_TRUE(gl::cancellativeOperationSlots(*in3, sum, 4, anchor, 6, ana.parameters, first, second, output));
    ASSERT_EQ(first, 0);
    ASSERT_EQ(second, 1);
    ASSERT_EQ(output, 2);
    first = second = output = -1;
    ASSERT_FALSE(gl::cancellativeOperationSlots(*in3, product, 4, anchor, 6, ana.parameters, first, second, output));
    ASSERT_FALSE(gl::cancellativeOperationSlots(*in, typing, 2, anchor, 6, ana.parameters, first, second, output));
    ASSERT_EQ(first, -1);
    ASSERT_EQ(output, -1);
}

// An atom over an operation at a listed anchor position reports its two
// inputs and its output; an unlisted operator, an operation argument that is
// no anchor argument, a core with one input and an empty list report nothing
// and leave the slots untouched (D-804).
TEST(induction_scope, declared_operation_slots_at_listed_positions) {
    gl::tests::ProverFixture ana(std::string("Peano"));
    ana.definitions.syncStaticImage();
    const gl::StaticCoreConfig* in3 = ana.definitions.staticImage().coreConfig(span("in3"));
    const gl::StaticCoreConfig* in2 = ana.definitions.staticImage().coreConfig(span("in2"));
    ASSERT_TRUE(in3 != nullptr && in2 != nullptr);
    const gl::StrSpan anchor[6] = { span("1"), span("2"), span("3"), span("4"), span("5"), span("6") };
    gl::StrSpan sum[4] = { span("a"), span("b"), span("c"), span("4") };
    gl::StrSpan product[4] = { span("a"), span("b"), span("c"), span("5") };
    gl::StrSpan foreign[4] = { span("a"), span("b"), span("c"), span("v") };
    gl::StrSpan successor[3] = { span("a"), span("b"), span("3") };
    const int16_t plusOnly[1] = { 4 };
    const int16_t both[2] = { 4, 5 };
    int32_t first = -1;
    int32_t second = -1;
    int32_t output = -1;
    ASSERT_TRUE(gl::declaredOperationSlots(*in3, sum, 4, anchor, 6, plusOnly, 1, first, second, output));
    ASSERT_EQ(first, 0);
    ASSERT_EQ(second, 1);
    ASSERT_EQ(output, 2);
    first = second = output = -1;
    ASSERT_TRUE(gl::declaredOperationSlots(*in3, product, 4, anchor, 6, both, 2, first, second, output));
    ASSERT_EQ(first, 0);
    ASSERT_EQ(second, 1);
    ASSERT_EQ(output, 2);
    first = second = output = -1;
    ASSERT_FALSE(gl::declaredOperationSlots(*in3, product, 4, anchor, 6, plusOnly, 1, first, second, output));
    ASSERT_FALSE(gl::declaredOperationSlots(*in3, foreign, 4, anchor, 6, both, 2, first, second, output));
    ASSERT_FALSE(gl::declaredOperationSlots(*in2, successor, 3, anchor, 6, both, 2, first, second, output));
    ASSERT_FALSE(gl::declaredOperationSlots(*in3, sum, 4, anchor, 6, both, 0, first, second, output));
    ASSERT_EQ(first, -1);
    ASSERT_EQ(second, -1);
    ASSERT_EQ(output, -1);
}

namespace {
    /// @brief A Peano analyzer and a block whose `main` holds the class {a, z}
    ///        and whose anchor declares `+` (anchor position 4) cancellative.
    struct IfIdentityFixture {
        gl::tests::ProverFixture ana{ std::string("Peano") };
        gl::Memory mb;
        IfIdentityFixture() {
            mb.level = 2;
            mb.nameMap.encode("main");
            mb.setExprKey("(AnchorPeano[1,2,3,4,5,6])");
            gl::EquivalenceClass cls;
            cls.setMembersFromNames({ "a", "z" }, mb.nameMap);
            mb.assignClassesById(gl::NameMap::MAIN_ID, { cls });
            ana.equivalenceProcessor.refreshCanonicalClasses(mb, gl::NameMap::MAIN_ID);
            ana.parameters.cancellativeAnchorPositions[0] = 4;
            ana.parameters.cancellativeAnchorPositionCount = 1;
        }
        bool same(const char* a, const char* b) {
            return ana.ifScopeIdentity.sameInstance(mb, gl::NameMap::MAIN_ID, span(a), span(b));
        }
    };
}

// Two `_if_` payloads name the same instance when premises and heads agree
// up to the firing scope's classes; an equality reads in either orientation;
// another head is another instance (D-724).
TEST(induction_scope, if_scope_identity_up_to_classes) {
    IfIdentityFixture f;
    ASSERT_TRUE(f.same("if_(in3[a,6,9,5])(in[a,1])_shot_(p[a])", "if_(in3[a,6,9,5])(in[a,1])_shot_(p[a])"));
    ASSERT_TRUE(f.same("if_(in3[a,6,9,5])(in[a,1])_shot_(p[a])", "if_(in3[z,6,9,5])(in[z,1])_shot_(p[z])"));
    ASSERT_TRUE(f.same("if_!(=[a,9])(in[a,1])_shot_(p[a])", "if_!(=[9,z])(in[z,1])_shot_(p[z])"));
    ASSERT_FALSE(f.same("if_(in3[a,6,9,5])(in[a,1])_shot_(p[a])", "if_(in3[b,6,9,5])(in[b,1])_shot_(p[b])"));
    ASSERT_FALSE(f.same("if_(in3[a,6,9,5])(in[a,1])_shot_(p[a])", "if_(in3[a,6,9,5])(in[a,1])_shot_(q[a])"));
    ASSERT_FALSE(f.same("if_(in3[a,6,9,5])(in[a,1])_shot_(p[a])", "if_(in3[a,6,9,5])(in[a,1])_shot_!(p[a])"));
    ASSERT_FALSE(f.same("if_(in3[a,6,9,5])(in[a,1])_shot_(p[a])", "if_(in3[a,7,9,5])(in[a,1])_shot_(p[a])"));
}

// A difference in one input of an atom over a declared cancellative
// operation is no difference when the output and the other input agree: the
// inputs are equal, and that equality holds for the rest of the comparison,
// the head included. An operation the batch does not declare (anchor
// position 5) keeps the difference, and two heads never make inputs equal
// (D-724).
TEST(induction_scope, if_scope_identity_reads_declared_cancellation) {
    IfIdentityFixture f;
    ASSERT_TRUE(f.same("if_(in3[a,6,9,4])(in[a,1])_shot_(p[a])", "if_(in3[a,k,9,4])(in[a,1])_shot_(p[a])"));
    ASSERT_TRUE(f.same("if_(in3[a,6,9,4])(in[a,1])_shot_(p[a])", "if_(in3[b,6,9,4])(in[b,1])_shot_(p[b])"));
    ASSERT_FALSE(f.same("if_(in3[a,6,9,4])(in[a,1])_shot_(p[a])", "if_(in3[b,6,8,4])(in[b,1])_shot_(p[b])"));
    ASSERT_FALSE(f.same("if_(in3[a,6,9,5])(in[a,1])_shot_(p[a])", "if_(in3[b,6,9,5])(in[b,1])_shot_(p[b])"));
    ASSERT_FALSE(f.same("if_(in[a,1])_shot_(in3[a,6,9,4])", "if_(in[a,1])_shot_(in3[a,k,9,4])"));
    f.ana.parameters.cancellativeAnchorPositionCount = 0;
    ASSERT_FALSE(f.same("if_(in3[a,6,9,4])(in[a,1])_shot_(p[a])", "if_(in3[a,k,9,4])(in[a,1])_shot_(p[a])"));
}

// Of two open identical `_if_` scopes of one firing scope the one with more
// statements stays and the other is queued for the wipe; a scope with no
// twin, a twin under another firing scope and a block without an induction
// hypothesis are left alone (D-724).
TEST(induction_scope, retire_duplicate_if_scopes_keeps_the_bigger_twin) {
    IfIdentityFixture f;
    const auto open = [&](gl::NameId parent, const char* payload) {
        const gl::NameId id = f.mb.nameMap.encodePush(parent, std::string(payload));
        f.ana.canonicalizer.initializeCanonicalScope(f.mb, id);
        return id;
    };
    const gl::NameId small = open(gl::NameMap::MAIN_ID, "if_(in3[a,6,9,5])(in[a,1])_shot_(p[a])");
    const gl::NameId big = open(gl::NameMap::MAIN_ID, "if_(in3[z,6,9,5])(in[z,1])_shot_(p[z])");
    const gl::NameId alone = open(gl::NameMap::MAIN_ID, "if_(in3[b,6,9,5])(in[b,1])_shot_(p[b])");
    const gl::NameId other = open(gl::NameMap::MAIN_ID, "contradiction_!(p[c])");
    const gl::NameId elsewhere = open(other, "if_(in3[a,6,9,5])(in[a,1])_shot_(p[a])");
    const auto deposit = [&](const char* statement, gl::NameId scope) {
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> rows(&gl::genScratchArenas().forSlot(0), &dirty);
        const gl::TransientOrigin origin{ true, gl::OriginTag::broadcast, nullptr, 0 };
        int level = 2;
        // Owned copy: the statement door mints into the name map (I-3).
        const std::string scopeName = f.mb.nameMap.decode(scope);
        f.ana.statementMemory.addStatement(span(statement), f.mb, true, &level, 1, origin,
                                           gl::StrSpan(scopeName), rows);
    };
    deposit("(in[7,1])", small);
    deposit("(in[7,1])", big);
    deposit("(in[8,1])", big);
    deposit("(in[7,1])", alone);
    deposit("(in[7,1])", elsewhere);

    // No installed hypothesis: nothing is swept.
    f.ana.ifScopeIdentity.retireDuplicateIfScopes(f.mb);
    ASSERT_EQ(f.mb.pendingWipeScopes.count(), 0);

    f.mb.recursionAuxyImplId = 1;
    f.ana.ifScopeIdentity.retireDuplicateIfScopes(f.mb);
    ASSERT_EQ(f.mb.pendingWipeScopes.count(), 1);
    ASSERT_TRUE(f.mb.pendingWipeScopes.contains(small));
    ASSERT_FALSE(f.mb.pendingWipeScopes.contains(big));
    ASSERT_FALSE(f.mb.pendingWipeScopes.contains(alone));
    ASSERT_FALSE(f.mb.pendingWipeScopes.contains(elsewhere));
}

// A tie in statements keeps the byte-lex smaller scope name
// (D-724).
TEST(induction_scope, retire_duplicate_if_scopes_tie_keeps_the_smaller_name) {
    IfIdentityFixture f;
    f.mb.recursionAuxyImplId = 1;
    const gl::NameId first = f.mb.nameMap.encodePush(gl::NameMap::MAIN_ID,
        std::string("if_(in3[z,6,9,5])(in[z,1])_shot_(p[z])"));
    const gl::NameId second = f.mb.nameMap.encodePush(gl::NameMap::MAIN_ID,
        std::string("if_(in3[a,6,9,5])(in[a,1])_shot_(p[a])"));
    f.ana.ifScopeIdentity.retireDuplicateIfScopes(f.mb);
    ASSERT_EQ(f.mb.pendingWipeScopes.count(), 1);
    ASSERT_TRUE(f.mb.pendingWipeScopes.contains(first));
    ASSERT_FALSE(f.mb.pendingWipeScopes.contains(second));
}

TEST(induction_scope, if_scopes_are_fences_below_their_firing_scope) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId branch = nm.encodePush(root, std::string("ordis_(or9[a,6,9])_((=[a,9]))"));
    const gl::NameId leaf = nm.encodePush(branch, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const gl::NameId fired = nm.encodePush(leaf, std::string("if_(in3[2,3,it_0_lev_2_7,4])"));
    const gl::NameId inner = nm.encodePush(fired, std::string("ordis_(or9[b,6,9])_((=[b,9]))"));
    const gl::NameId atMain = nm.encodePush(root, std::string("if_(in[9,1])"));
    ASSERT_TRUE(gl::ScopeSyntax::isIfScope(nm, fired));
    ASSERT_TRUE(gl::ScopeSyntax::isIfScope(nm, atMain));
    ASSERT_FALSE(gl::ScopeSyntax::isIfScope(nm, root));
    ASSERT_FALSE(gl::ScopeSyntax::isIfScope(nm, leaf));
    ASSERT_FALSE(gl::ScopeSyntax::isIfScope(nm, inner));
    ASSERT_FALSE(gl::ScopeSyntax::isInductionScope(nm, fired));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowIfScope(nm, fired));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowIfScope(nm, inner));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowIfScope(nm, atMain));
    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowIfScope(nm, leaf));
    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowIfScope(nm, branch));
    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowIfScope(nm, root));
    ASSERT_EQ(gl::ScopeSyntax::fenceRootOf(nm, fired), branch);
    ASSERT_EQ(gl::ScopeSyntax::fenceRootOf(nm, leaf), branch);
    ASSERT_EQ(gl::ScopeSyntax::fenceRootOf(nm, inner), inner);
    ASSERT_EQ(gl::ScopeSyntax::fenceRootOf(nm, atMain), root);
    ASSERT_EQ(gl::ScopeSyntax::fenceRootOf(nm, root), root);
}

// A contradiction scope sees the `_if_` scopes of itself and its ancestors:
// a rule firing joins a fact there with the contradiction scope's facts at the
// seeing scope, two `_if_` scopes of one contradiction scope at that scope; a
// plain subproof, a scope below an `_if_` scope and a payload that only starts
// like a contradiction scope see nothing (D-732).
TEST(induction_scope, contradiction_scopes_join_the_if_scopes_they_see) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId fired = nm.encodePush(root, std::string("if_(in[9,1])"));
    const gl::NameId contra = nm.encodePush(root, std::string("contradiction_!(preorder[1,4,11,9])"));
    const gl::NameId firedTwo = nm.encodePush(root, std::string("if_(in[8,1])"));
    const gl::NameId inner = nm.encodePush(contra, std::string("if_(in[7,1])"));
    const gl::NameId innerTwo = nm.encodePush(contra, std::string("if_(in[6,1])"));
    const gl::NameId subproof = nm.encodePush(root, std::string("(implication1[a])"));
    const gl::NameId belowContra = nm.encodePush(contra, std::string("(implication2[b])"));
    const gl::NameId belowFired = nm.encodePush(fired, std::string("(implication3[c])"));
    const gl::NameId lookalike = nm.encodePush(root, std::string("contradiction_xyz"));
    ASSERT_TRUE(gl::ScopeSyntax::isContradictionScope(nm, contra));
    ASSERT_FALSE(gl::ScopeSyntax::isContradictionScope(nm, lookalike));
    ASSERT_FALSE(gl::ScopeSyntax::isContradictionScope(nm, root));
    ASSERT_FALSE(gl::ScopeSyntax::isContradictionScope(nm, fired));
    ASSERT_TRUE(gl::ScopeSyntax::contradictionViewSees(nm, contra, fired, 0));
    ASSERT_TRUE(gl::ScopeSyntax::contradictionViewSees(nm, contra, inner, 0));
    ASSERT_TRUE(gl::ScopeSyntax::contradictionViewSees(nm, belowContra, fired, 0));
    ASSERT_TRUE(gl::ScopeSyntax::contradictionViewSees(nm, inner, fired, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, fired, inner, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, root, fired, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, subproof, fired, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, firedTwo, fired, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, lookalike, fired, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, contra, belowFired, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, contra, subproof, 0));

    const auto join = [&nm](gl::NameId a, gl::NameId b) {
        gl::NameId out = 0;
        const bool joined = gl::ScopeSyntax::joinFactScopes(nm, a, b, out, 0);
        return joined ? out : gl::NameId(-1);
    };
    ASSERT_EQ(join(root, fired), fired);
    ASSERT_EQ(join(fired, fired), fired);
    ASSERT_EQ(join(contra, belowContra), belowContra);
    ASSERT_EQ(join(fired, contra), contra);
    ASSERT_EQ(join(contra, fired), contra);
    ASSERT_EQ(join(contra, firedTwo), contra);
    ASSERT_EQ(join(belowContra, fired), belowContra);
    ASSERT_EQ(join(inner, fired), inner);
    ASSERT_EQ(join(fired, inner), inner);
    ASSERT_EQ(join(inner, innerTwo), contra);
    ASSERT_EQ(join(innerTwo, inner), contra);
    ASSERT_EQ(join(fired, firedTwo), gl::NameId(-1));
    ASSERT_EQ(join(subproof, fired), gl::NameId(-1));
    ASSERT_EQ(join(belowFired, contra), gl::NameId(-1));
    ASSERT_EQ(join(lookalike, fired), gl::NameId(-1));
    ASSERT_EQ(join(subproof, contra), gl::NameId(-1));
}

// A statement in an `_if_` scope leaves the fence like one in an induction
// scope: an open goal at the fence root or above goes to the root, also from
// an `_if_` scope inside an induction scope; a statement that is no goal
// stays (D-723).
TEST(induction_scope, goal_exit_leaves_an_if_scope_to_its_fence_root) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId branch = nm.encodePush(root, std::string("ordis_(or9[a,6,9])_((=[a,9]))"));
    const gl::NameId fired = nm.encodePush(branch, std::string("if_(in[9,1])"));
    const gl::NameId leaf = nm.encodePush(branch, std::string("is_(in3[2,3,marker,4])_it_0_lev_2_7"));
    const gl::NameId firedInLeaf = nm.encodePush(leaf, std::string("if_(in3[2,3,it_0_lev_2_7,4])"));
    const gl::NameId goal = nm.encode(std::string("(=[a,X])"));
    const gl::NameId other = nm.encode(std::string("(=[b,X])"));
    m.intToBeProved.assignSet(gl::packStatementKey(goal, root), nullptr, 0);

    gl::NameId exit = 0;
    ASSERT_TRUE(gl::ScopeSyntax::inductionGoalExit(m, goal, fired, exit));
    ASSERT_EQ(exit, branch);
    exit = 0;
    ASSERT_TRUE(gl::ScopeSyntax::inductionGoalExit(m, goal, firedInLeaf, exit));
    ASSERT_EQ(exit, branch);
    gl::NameId untouched = 0;
    ASSERT_FALSE(gl::ScopeSyntax::inductionGoalExit(m, other, fired, untouched));
    ASSERT_EQ(untouched, gl::NameId(0));
}

// A strong catch opens no induction scope at or below an `_if_` scope: the
// disintegration that opens the product catch scope at `main`
// (strong_catch_files_the_premise_its_scope_misses) opens none in an `_if_`
// scope below `main` (D-723).
TEST(induction_scope, strong_catch_opens_no_scope_in_an_if_scope) {
    gl::tests::ProverFixture ea("FTA");
    const std::string compiled =
        ea.structuralCompiler.compileExpression("!(>[D](divisorSet[N,a,m,t,n,D])!(hasMinimum[N,a,D]))");
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    const std::map<std::string, std::string> values{
        {"N", "1"}, {"a", "4"}, {"m", "5"}, {"t", "7"}, {"n", "9"}};
    const std::string source = ce::replaceKeysInString(compiled, values);
    ea.parameters.trackHistory = true;
    const gl::StrSpan productChain[4] = { span("(in3[12,11,u_9,u_5])"), span("!(=[11,u_9])"),
        span("(preorder[u_1,u_5,12,u_9])"), span("(preorder[u_1,u_4,u_7,11])") };
    const char* catcher = "(>[11,12](in3[12,11,u_9,u_5])(>[]!(=[11,u_9])(>[](preorder[u_1,u_5,12,u_9])"
        "(>[](preorder[u_1,u_4,u_7,11])(prime[u_1,u_4,u_5,u_6,u_7,11])))))";
    int levels[2] = {0, 2};

    gl::Memory memory;
    prepareStrongCatchBlock(ea, memory, productChain, 4, catcher);
    const gl::NameId fired = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, std::string("if_(in[9,1])"));
    ea.canonicalizer.initializeCanonicalScope(memory, fired);
    const std::string firedName = memory.nameMap.decode(fired);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DisintProducts output(&arena);
    ea.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), memory, 0, false,
        gl::StrSpan(firedName), output, true, false, levels, 2, true);
    for (gl::NameId id = 1; id <= memory.nameMap.nameCount(); ++id)
        ASSERT_FALSE(gl::ScopeSyntax::isInductionScope(memory.nameMap, id));
}

// The strong hypothesis gate binds a firing's open variables from its
// premises, in any order, and its head; a head that does not fit the rule
// binds nothing.
TEST(induction_scope, hypothesis_firing_gate_binds_the_rule_variables) {
    using namespace gl::HypothesisFiringGate;
    const std::string rule =
        "(>[11,12](in3[11,12,u_10,u_4])(>[]!(=[11,u_10])(>[9](in[9,u_1])(>[](in[11,u_1])(bezGcd[u_1,u_4,u_5,9,11])))))";
    const std::string p0 = "!(=[r,10])", p1 = "(in3[r,d,10,4])", p2 = "(in[10_copy,1])", p3 = "(in[r,1])";
    const gl::StrSpan premises[] = { gl::StrSpan(p0), gl::StrSpan(p1), gl::StrSpan(p2), gl::StrSpan(p3) };
    const std::string head = "(bezGcd[1,4,5,10_copy,r])", wrongHead = "(bezGcd[1,4,5,r,10_copy])";
    Binding binding;
    ASSERT_TRUE(bindFiring(gl::StrSpan(rule), premises, 4, gl::StrSpan(head), binding));
    ASSERT_TRUE(gl::equalSpans(binding.valueOf(gl::StrSpan("11", 2)), gl::StrSpan("r", 1)));
    ASSERT_TRUE(gl::equalSpans(binding.valueOf(gl::StrSpan("12", 2)), gl::StrSpan("d", 1)));
    ASSERT_TRUE(gl::equalSpans(binding.valueOf(gl::StrSpan("9", 1)), gl::StrSpan("10_copy", 7)));
    Binding other;
    ASSERT_FALSE(bindFiring(gl::StrSpan(rule), premises, 4, gl::StrSpan(wrongHead), other));
}

// Typings alone and catches on the path: a variable a relation or a variable
// set constrains is not typed only; a catch counts only with the block's
// chain, its two names in marker order and a full name boundary after them.
TEST(induction_scope, hypothesis_firing_gate_typings_and_catches) {
    using namespace gl::HypothesisFiringGate;
    const std::string euclid =
        "(>[11,12](in3[11,12,u_10,u_4])(>[]!(=[11,u_10])(>[9](in[9,u_1])(>[](in[11,u_1])(bezGcd[u_1,u_4,u_5,9,11])))))";
    ASSERT_TRUE(typedOnly(gl::StrSpan(euclid), gl::StrSpan("9", 1)));
    ASSERT_FALSE(typedOnly(gl::StrSpan(euclid), gl::StrSpan("11", 2)));
    const std::string ordering =
        "(>[12,13](in3[12,13,u_9,u_4])(>[]!(=[12,u_9])(>[](in[12,u_1])(>[10](subset[10,u_1])"
        "(>[]!(hasMinimum[u_1,u_4,10])(>[11](in[11,10])!(preorder[u_1,u_4,11,12])))))))";
    ASSERT_FALSE(typedOnly(gl::StrSpan(ordering), gl::StrSpan("10", 2)));
    ASSERT_FALSE(typedOnly(gl::StrSpan(ordering), gl::StrSpan("11", 2)));
    const std::string chain = "(in3[marker1,marker2,u_10,u_4])!(=[marker1,u_10])";
    const std::string leaf = "main_boundary_is_" + chain + "_int_0_lev_3_5_int_0_lev_3_6";
    const std::string below = leaf + "_boundary_if_(p[1])";
    const std::string longer = leaf + "7";
    const auto caught = [&](const std::string& scope, const char* first, const char* second) {
        return caughtOnPath(gl::StrSpan(scope), gl::StrSpan(chain),
            gl::StrSpan(first, static_cast<int32_t>(std::strlen(first))),
            gl::StrSpan(second, static_cast<int32_t>(std::strlen(second))));
    };
    ASSERT_TRUE(caught(leaf, "int_0_lev_3_5", "int_0_lev_3_6"));
    ASSERT_TRUE(caught(below, "int_0_lev_3_5", "int_0_lev_3_6"));
    ASSERT_FALSE(caught(leaf, "int_0_lev_3_6", "int_0_lev_3_5"));
    ASSERT_FALSE(caught(longer, "int_0_lev_3_5", "int_0_lev_3_6"));
    ASSERT_FALSE(caught(std::string("main"), "int_0_lev_3_5", "int_0_lev_3_6"));
}

// A strong hypothesis firing stands at m = rec with a variable typed alone at
// its own value, or at a caught pair, at or below its catch scope, with that
// variable at the copy of n. Every other bound value, a caught pair outside its
// catch scope or in the wrong slots, and every other value of a variable typed
// alone are refused; a block that files no catch chain admits only rec.
TEST(induction_scope, hypothesis_firing_gate_allowed_instances) {
    using namespace gl::HypothesisFiringGate;
    const std::string rule =
        "(>[11,12](in3[11,12,u_10,u_4])(>[]!(=[11,u_10])(>[9](in[9,u_1])(>[](in[11,u_1])(bezGcd[u_1,u_4,u_5,9,11])))))";
    const std::string chain = "(in3[marker1,marker2,u_10,u_4])!(=[marker1,u_10])(in[9,u_1])(in[marker1,u_1])";
    const std::string catchScope = "main_boundary_is_" + chain + "_r_d";
    const auto decideWith = [&](const std::string& catchChain, const std::string& m, const std::string& x,
                                const std::string& partner, const std::string& scope) {
        const std::string p0 = "!(=[" + m + ",10])", p1 = "(in3[" + m + "," + x + ",10,4])",
                          p2 = "(in[" + partner + ",1])", p3 = "(in[" + m + ",1])";
        const gl::StrSpan premises[] = { gl::StrSpan(p0), gl::StrSpan(p1), gl::StrSpan(p2), gl::StrSpan(p3) };
        const std::string head = "(bezGcd[1,4,5," + partner + "," + m + "])";
        return allowed(gl::StrSpan(rule), false, premises, 4, gl::StrSpan(head), gl::StrSpan(scope),
                       gl::StrSpan(catchChain), false, 4);
    };
    const auto decide = [&](const std::string& m, const std::string& x, const std::string& partner,
                            const std::string& scope) {
        return decideWith(chain, m, x, partner, scope);
    };
    ASSERT_TRUE(decide("rec", "6", "9", "main"));
    ASSERT_TRUE(decide("rec", "6", "9", catchScope));
    ASSERT_FALSE(decide("rec", "6", "10_copy", "main"));
    ASSERT_FALSE(decide("rec", "6", "rec", "main"));
    ASSERT_FALSE(decide("rec", "6", "it_0_lev_3_1", "main"));
    ASSERT_TRUE(decide("r", "d", "10_copy", catchScope));
    ASSERT_TRUE(decide("r", "d", "10_copy", catchScope + "_boundary_if_(p[1])"));
    ASSERT_FALSE(decide("r", "d", "10_copy", "main"));
    ASSERT_FALSE(decide("d", "r", "10_copy", catchScope));
    ASSERT_FALSE(decide("r", "d", "9", catchScope));
    ASSERT_FALSE(decide("r", "d", "rec", catchScope));
    ASSERT_FALSE(decide("2", "10", "9", "main"));
    ASSERT_FALSE(decide("it_0_lev_3_1", "6", "9", "main"));
    ASSERT_TRUE(decideWith(std::string(), "rec", "6", "9", "main"));
    ASSERT_FALSE(decideWith(std::string(), "r", "d", "10_copy", catchScope));
}

// The multiplication catcher reads m at the bound's second slot and its catch
// in the same slot order; a variable a relation or a variable set constrains
// binds freely, as the well-ordering lemma's element of X at a witness.
TEST(induction_scope, hypothesis_firing_gate_product_and_free_variables) {
    using namespace gl::HypothesisFiringGate;
    const std::string product =
        "(>[11,12](in3[12,11,u_10,u_5])(>[]!(=[11,u_10])(>[9](in[9,u_1])(>[](in[11,u_1])(bezGcd[u_1,u_4,u_5,9,11])))))";
    const std::string productChain = "(in3[marker1,marker2,u_10,u_5])!(=[marker2,u_10])(in[9,u_1])(in[marker2,u_1])";
    const std::string productScope = "main_boundary_is_" + productChain + "_d_r";
    const auto decide = [&](const std::string& m, const std::string& x, const std::string& partner,
                            const std::string& scope) {
        const std::string p0 = "!(=[" + m + ",10])", p1 = "(in3[" + x + "," + m + ",10,5])",
                          p2 = "(in[" + partner + ",1])", p3 = "(in[" + m + ",1])";
        const gl::StrSpan premises[] = { gl::StrSpan(p0), gl::StrSpan(p1), gl::StrSpan(p2), gl::StrSpan(p3) };
        const std::string head = "(bezGcd[1,4,5," + partner + "," + m + "])";
        return allowed(gl::StrSpan(product), true, premises, 4, gl::StrSpan(head), gl::StrSpan(scope),
                       gl::StrSpan(productChain), false, 4);
    };
    ASSERT_TRUE(decide("rec", "6", "9", "main"));
    ASSERT_TRUE(decide("r", "d", "10_copy", productScope));
    ASSERT_FALSE(decide("d", "r", "10_copy", productScope));
    ASSERT_FALSE(decide("r", "d", "9", productScope));
    const std::string ordering =
        "(>[12,13](in3[12,13,u_9,u_4])(>[]!(=[12,u_9])(>[](in[12,u_1])(>[10](subset[10,u_1])"
        "(>[]!(hasMinimum[u_1,u_4,10])(>[11](in[11,10])!(preorder[u_1,u_4,11,12])))))))";
    const auto orderingFiring = [&](const std::string& m, const std::string& element) {
        const std::string p0 = "(in3[" + m + ",6,9,4])", p1 = "!(=[" + m + ",9])", p2 = "(in[" + m + ",1])",
                          p3 = "(subset[10,1])", p4 = "!(hasMinimum[1,4,10])", p5 = "(in[" + element + ",10])";
        const gl::StrSpan premises[] = { gl::StrSpan(p0), gl::StrSpan(p1), gl::StrSpan(p2),
                                         gl::StrSpan(p3), gl::StrSpan(p4), gl::StrSpan(p5) };
        const std::string head = "!(preorder[1,4," + element + "," + m + "])";
        return allowed(gl::StrSpan(ordering), false, premises, 6, gl::StrSpan(head),
                       gl::StrSpan("main", 4), gl::StrSpan(), false, 4);
    };
    ASSERT_TRUE(orderingFiring("rec", "int_0_lev_5_21"));
    ASSERT_TRUE(orderingFiring("rec", "11"));
    ASSERT_FALSE(orderingFiring("it_0_lev_5_1", "int_0_lev_5_21"));
}

// A partner-merged hypothesis (the partner written as n) stands only at a
// caught pair on the firing scope's path, never at m = rec
// (D-737).
TEST(induction_scope, hypothesis_firing_gate_partner_merged_only_at_a_caught_m) {
    using namespace gl::HypothesisFiringGate;
    const std::string merged =
        "(>[11,12](in3[11,12,u_10,u_4])(>[]!(=[11,u_10])(>[](in[u_10,u_1])(>[](in[11,u_1])(bezGcd[u_1,u_4,u_5,u_10,11])))))";
    const std::string chain = "(in3[marker1,marker2,u_10,u_4])!(=[marker1,u_10])(in[9,u_1])(in[marker1,u_1])";
    const std::string catchScope = "main_boundary_is_" + chain + "_r_d";
    const auto decide = [&](const std::string& m, const std::string& x, const std::string& scope) {
        const std::string p0 = "!(=[" + m + ",10])", p1 = "(in3[" + m + "," + x + ",10,4])",
                          p2 = "(in[10,1])", p3 = "(in[" + m + ",1])";
        const gl::StrSpan premises[] = { gl::StrSpan(p0), gl::StrSpan(p1), gl::StrSpan(p2), gl::StrSpan(p3) };
        const std::string head = "(bezGcd[1,4,5,10," + m + "])";
        return allowed(gl::StrSpan(merged), false, premises, 4, gl::StrSpan(head), gl::StrSpan(scope),
                       gl::StrSpan(chain), true, 4);
    };
    ASSERT_TRUE(decide("r", "d", catchScope));
    ASSERT_TRUE(decide("r", "d", catchScope + "_boundary_if_(p[1])"));
    ASSERT_FALSE(decide("rec", "6", "main"));
    ASSERT_FALSE(decide("rec", "6", catchScope));
    ASSERT_FALSE(decide("r", "d", "main"));
    ASSERT_FALSE(decide("d", "r", catchScope));
}

// A premise's witness is a forced witness of a level below the step block's
// own; a witness forced in the step block, every other witness kind, an
// ordinary name and a malformed forced name are not
// (D-1024).
TEST(induction_scope, hypothesis_firing_gate_premise_witness_names) {
    using namespace gl::HypothesisFiringGate;
    const auto named = [](const char* value, int stepLevel) {
        return namedByPremise(gl::StrSpan(value, static_cast<int32_t>(std::strlen(value))), stepLevel);
    };
    ASSERT_TRUE(named("force_lev_3_0", 4));
    ASSERT_TRUE(named("force_lev_1_12", 4));
    ASSERT_TRUE(named("force_lev_0_2", 4));
    ASSERT_FALSE(named("force_lev_4_0", 4));
    ASSERT_FALSE(named("force_lev_5_1", 4));
    ASSERT_FALSE(named("force_lev_3_0", 3));
    ASSERT_FALSE(named("it_0_lev_3_1", 4));
    ASSERT_FALSE(named("int_0_lev_3_5", 4));
    ASSERT_FALSE(named("test_level_3_0", 4));
    ASSERT_FALSE(named("rec", 4));
    ASSERT_FALSE(named("7", 4));
    ASSERT_FALSE(named("force_lev_3", 4));
    ASSERT_FALSE(named("force_lev_3_0_copy", 4));
}

// The strong hypothesis of the lemma "1 <= m, oddFree m, even m => 2^n = m"
// and its multiplication catcher stand at m = the half of m that the premise
// `even m` forced in the goal block (level 3, the step block at level 4),
// with or without a catch chain; a witness forced in the step block, an
// algebra witness and a lemma constant at m are refused. The catcher reads m
// at the bound's second slot
// (D-1024).
TEST(induction_scope, hypothesis_firing_gate_premise_witness_sum_and_product) {
    using namespace gl::HypothesisFiringGate;
    const std::string tail = "(>[]!(=[10,u_9])(>[](preorder[u_1,u_4,u_6,10])(>[](oddFree[u_3,u_5,u_7,10])"
        "(>[](even[u_1,u_5,u_7,10])(existence56[u_1,u_2,u_3,u_4,u_5,u_6,u_7,10]))))))";
    const std::string sum = "(>[10,11](in3[10,11,u_9,u_4])" + tail;
    const std::string product = "(>[11,10](in3[11,10,u_9,u_5])" + tail;
    const std::string sumChain = "(in3[marker1,marker2,u_9,u_4])!(=[marker1,u_9])";
    const std::string productChain = "(in3[marker1,marker2,u_9,u_5])!(=[marker2,u_9])";
    const auto decide = [&](bool isProduct, const std::string& m, const std::string& x, const std::string& chain) {
        const std::string bound = isProduct ? "(in3[" + x + "," + m + ",9,5])" : "(in3[" + m + "," + x + ",9,4])";
        const std::string p1 = "!(=[" + m + ",9])", p2 = "(preorder[1,4,6," + m + "])",
                          p3 = "(oddFree[3,5,7," + m + "])", p4 = "(even[1,5,7," + m + "])";
        const gl::StrSpan premises[] = { gl::StrSpan(p4), gl::StrSpan(bound), gl::StrSpan(p2),
                                         gl::StrSpan(p1), gl::StrSpan(p3) };
        const std::string head = "(existence56[1,2,3,4,5,6,7," + m + "])";
        const std::string& rule = isProduct ? product : sum;
        return allowed(gl::StrSpan(rule), isProduct, premises, 5, gl::StrSpan(head), gl::StrSpan("main", 4),
                       gl::StrSpan(chain), false, 4);
    };
    ASSERT_TRUE(decide(false, "force_lev_3_0", "7", sumChain));
    ASSERT_TRUE(decide(false, "force_lev_3_0", "force_lev_3_0", sumChain));
    ASSERT_TRUE(decide(false, "force_lev_1_0", "7", sumChain));
    ASSERT_TRUE(decide(false, "force_lev_3_0", "7", std::string()));
    ASSERT_TRUE(decide(false, "rec", "1", sumChain));
    ASSERT_FALSE(decide(false, "force_lev_4_0", "7", sumChain));
    ASSERT_FALSE(decide(false, "it_0_lev_3_1", "7", sumChain));
    ASSERT_FALSE(decide(false, "7", "force_lev_3_0", sumChain));
    ASSERT_TRUE(decide(true, "force_lev_3_0", "7", productChain));
    ASSERT_TRUE(decide(true, "force_lev_3_0", "7", std::string()));
    ASSERT_FALSE(decide(true, "7", "force_lev_3_0", productChain));
    ASSERT_FALSE(decide(true, "force_lev_4_2", "7", productChain));
    ASSERT_FALSE(decide(true, "it_0_lev_3_1", "7", productChain));
}

// Under a premise's witness a variable typed alone keeps its own value, as
// under rec: the copy of n or another value is refused. A caught pair whose
// first name is a premise's witness also stands with that variable at the
// copy of n, as at every caught m. A partner-merged hypothesis does not stand
// at a premise's witness; it stands only at a caught pair
// (D-1024, D-737).
TEST(induction_scope, hypothesis_firing_gate_premise_witness_typed_alone_and_partner_merged) {
    using namespace gl::HypothesisFiringGate;
    const std::string rule =
        "(>[11,12](in3[11,12,u_10,u_4])(>[]!(=[11,u_10])(>[9](in[9,u_1])(>[](in[11,u_1])(bezGcd[u_1,u_4,u_5,9,11])))))";
    const std::string chain = "(in3[marker1,marker2,u_10,u_4])!(=[marker1,u_10])(in[9,u_1])(in[marker1,u_1])";
    const std::string caughtWitness = "main_boundary_is_" + chain + "_force_lev_3_0_d";
    const auto decide = [&](const std::string& m, const std::string& x, const std::string& partner,
                            const std::string& scope) {
        const std::string p0 = "!(=[" + m + ",10])", p1 = "(in3[" + m + "," + x + ",10,4])",
                          p2 = "(in[" + partner + ",1])", p3 = "(in[" + m + ",1])";
        const gl::StrSpan premises[] = { gl::StrSpan(p0), gl::StrSpan(p1), gl::StrSpan(p2), gl::StrSpan(p3) };
        const std::string head = "(bezGcd[1,4,5," + partner + "," + m + "])";
        return allowed(gl::StrSpan(rule), false, premises, 4, gl::StrSpan(head), gl::StrSpan(scope),
                       gl::StrSpan(chain), false, 4);
    };
    ASSERT_TRUE(decide("force_lev_3_0", "d", "9", "main"));
    ASSERT_FALSE(decide("force_lev_3_0", "d", "10_copy", "main"));
    ASSERT_FALSE(decide("force_lev_3_0", "d", "force_lev_3_1", "main"));
    ASSERT_FALSE(decide("force_lev_3_0", "d", "rec", "main"));
    ASSERT_FALSE(decide("force_lev_4_0", "d", "9", "main"));
    ASSERT_TRUE(decide("force_lev_3_0", "d", "9", caughtWitness));
    ASSERT_TRUE(decide("force_lev_3_0", "d", "10_copy", caughtWitness));
    ASSERT_FALSE(decide("force_lev_3_0", "d", "10_copy", caughtWitness.substr(0, caughtWitness.size() - 2)));

    const std::string merged =
        "(>[11,12](in3[11,12,u_10,u_4])(>[]!(=[11,u_10])(>[](in[u_10,u_1])(>[](in[11,u_1])(bezGcd[u_1,u_4,u_5,u_10,11])))))";
    const auto decideMerged = [&](const std::string& m, const std::string& x, const std::string& scope) {
        const std::string p0 = "!(=[" + m + ",10])", p1 = "(in3[" + m + "," + x + ",10,4])",
                          p2 = "(in[10,1])", p3 = "(in[" + m + ",1])";
        const gl::StrSpan premises[] = { gl::StrSpan(p0), gl::StrSpan(p1), gl::StrSpan(p2), gl::StrSpan(p3) };
        const std::string head = "(bezGcd[1,4,5,10," + m + "])";
        return allowed(gl::StrSpan(merged), false, premises, 4, gl::StrSpan(head), gl::StrSpan(scope),
                       gl::StrSpan(chain), true, 4);
    };
    ASSERT_FALSE(decideMerged("force_lev_3_0", "d", "main"));
    ASSERT_FALSE(decideMerged("force_lev_1_0", "d", "main"));
    ASSERT_TRUE(decideMerged("force_lev_3_0", "d", caughtWitness));
}

// An instance of the head of the O3 lemma's strong hypothesis or of its
// multiplication catcher stands at m = `rec` and at m = a witness a premise
// forced above the step block (level 4); a witness of the step block's own
// level, an algebra witness and an ordinary variable name at m do not. The
// catcher reads m at the bound's second slot, so the sum rule read as a
// catcher finds no m in its head
// (D-1025).
TEST(induction_scope, hypothesis_head_instance_stands_at_rec_and_premise_witnesses) {
    using namespace gl::HypothesisFiringGate;
    const std::string tail = "(>[]!(=[10,u_9])(>[](preorder[u_1,u_4,u_6,10])(>[](oddFree[u_3,u_5,u_7,10])"
        "(>[](even[u_1,u_5,u_7,10])(existence56[u_1,u_2,u_3,u_4,u_5,u_6,u_7,10]))))))";
    const std::string sum = "(>[10,11](in3[10,11,u_9,u_4])" + tail;
    const std::string product = "(>[11,10](in3[11,10,u_9,u_5])" + tail;
    const auto stands = [&](const std::string& rule, bool isProduct, const std::string& m) {
        const std::string statement = "(existence56[1,2,3,4,5,6,7," + m + "])";
        return headInstanceStands(gl::StrSpan(rule), isProduct, gl::StrSpan(statement), 4);
    };
    ASSERT_TRUE(stands(sum, false, "force_lev_3_0"));
    ASSERT_TRUE(stands(sum, false, "force_lev_1_2"));
    ASSERT_TRUE(stands(sum, false, "rec"));
    ASSERT_TRUE(stands(product, true, "force_lev_3_0"));
    ASSERT_TRUE(stands(product, true, "rec"));
    ASSERT_FALSE(stands(sum, false, "force_lev_4_0"));
    ASSERT_FALSE(stands(sum, false, "it_0_lev_3_1"));
    ASSERT_FALSE(stands(sum, false, "int_0_lev_3_5"));
    ASSERT_FALSE(stands(sum, false, "7"));
    ASSERT_FALSE(stands(sum, false, "9"));
    ASSERT_FALSE(stands(product, true, "force_lev_4_2"));
    ASSERT_FALSE(stands(product, true, "it_0_lev_3_1"));
    ASSERT_FALSE(stands(sum, true, "force_lev_3_0"));
}

// A statement of another predicate (also one whose name the head's predicate
// extends), another argument count or another fixed argument, and a negated
// statement are no instance of the head. A variable typed alone keeps its own
// value; a variable a relation constrains binds freely; one variable holds one
// value at every place; a head without m has no instance
// (D-1025).
TEST(induction_scope, hypothesis_head_instance_shape_and_variables) {
    using namespace gl::HypothesisFiringGate;
    const std::string o3 = "(>[10,11](in3[10,11,u_9,u_4])(>[]!(=[10,u_9])(>[](preorder[u_1,u_4,u_6,10])"
        "(>[](oddFree[u_3,u_5,u_7,10])(>[](even[u_1,u_5,u_7,10])(existence56[u_1,u_2,u_3,u_4,u_5,u_6,u_7,10]))))))";
    const auto o3Stands = [&](const char* statement) {
        return headInstanceStands(gl::StrSpan(o3), false, span(statement), 4);
    };
    ASSERT_TRUE(o3Stands("(existence56[1,2,3,4,5,6,7,force_lev_3_0])"));
    ASSERT_FALSE(o3Stands("(existence57[1,2,3,4,5,6,7,force_lev_3_0])"));
    ASSERT_FALSE(o3Stands("(existence5[1,2,3,4,5,6,7,force_lev_3_0])"));
    ASSERT_FALSE(o3Stands("(existence56[1,2,3,4,5,6,force_lev_3_0])"));
    ASSERT_FALSE(o3Stands("(existence56[1,2,3,4,5,6,7,force_lev_3_0,8])"));
    ASSERT_FALSE(o3Stands("(existence56[1,2,3,4,5,6,8,force_lev_3_0])"));
    ASSERT_FALSE(o3Stands("!(existence56[1,2,3,4,5,6,7,force_lev_3_0])"));

    const std::string typed =
        "(>[11,12](in3[11,12,u_10,u_4])(>[]!(=[11,u_10])(>[9](in[9,u_1])(>[](in[11,u_1])(bezGcd[u_1,u_4,u_5,9,11])))))";
    const auto typedStands = [&](const char* statement) {
        return headInstanceStands(gl::StrSpan(typed), false, span(statement), 4);
    };
    ASSERT_TRUE(typedStands("(bezGcd[1,4,5,9,force_lev_3_0])"));
    ASSERT_TRUE(typedStands("(bezGcd[1,4,5,9,rec])"));
    ASSERT_FALSE(typedStands("(bezGcd[1,4,5,10_copy,force_lev_3_0])"));
    ASSERT_FALSE(typedStands("(bezGcd[1,4,5,force_lev_3_1,rec])"));

    const std::string related =
        "(>[11,12](in3[11,12,u_10,u_4])(>[]!(=[11,u_10])(>[9](p[9,11])(>[](in[11,u_1])(bezGcd[u_1,u_4,u_5,9,11])))))";
    ASSERT_TRUE(headInstanceStands(gl::StrSpan(related), false, span("(bezGcd[1,4,5,int_0_lev_4_3,force_lev_3_0])"), 4));
    ASSERT_FALSE(headInstanceStands(gl::StrSpan(related), false, span("(bezGcd[1,4,5,9,it_0_lev_4_1])"), 4));

    const std::string twice = "(>[11,12](in3[11,12,u_10,u_4])(>[]!(=[11,u_10])(r[u_1,11,11])))";
    ASSERT_TRUE(headInstanceStands(gl::StrSpan(twice), false, span("(r[1,force_lev_3_0,force_lev_3_0])"), 4));
    ASSERT_FALSE(headInstanceStands(gl::StrSpan(twice), false, span("(r[1,force_lev_3_0,rec])"), 4));

    const std::string withoutM = "(>[11,12](in3[11,12,u_10,u_4])(>[]!(=[11,u_10])(q[u_1,12])))";
    ASSERT_FALSE(headInstanceStands(gl::StrSpan(withoutM), false, span("(q[1,force_lev_3_0])"), 4));
}

// A strong hypothesis with more than eight premises is read whole
// (D-1107): the bound, the inequality, nine
// relation premises and the head are twelve atoms; its head stands at rec
// and at a premise's witness and not at a witness of the step block's level.
TEST(induction_scope, hypothesis_head_instance_reads_a_hypothesis_of_twelve_atoms) {
    using namespace gl::HypothesisFiringGate;
    std::string tail = "(>[]!(=[10,u_9])";
    for (int32_t k = 1; k <= 9; ++k) tail += "(>[](rel" + std::to_string(k) + "[u_1,u_2,10])";
    tail += "(existence56[u_1,u_2,u_3,u_4,u_5,u_6,u_7,10])" + std::string(10, ')') + ")";
    const std::string rule = "(>[10,11](in3[10,11,u_9,u_4])" + tail;
    const auto stands = [&](const std::string& m) {
        const std::string statement = "(existence56[1,2,3,4,5,6,7," + m + "])";
        return headInstanceStands(gl::StrSpan(rule), false, gl::StrSpan(statement), 4);
    };
    ASSERT_TRUE(stands("rec"));
    ASSERT_TRUE(stands("force_lev_3_0"));
    ASSERT_FALSE(stands("force_lev_4_0"));
}

// The statement door forces the split of a strong step block's existence that
// is an instance of its hypothesis's head at a premise's witness: "6 divides
// m" (`preorder[N,*,6,m]` = there is p in N with 6 * p = m) at m =
// `force_lev_3_0` mints the cofactor as a forced witness of the step block's
// level (4). The same statement at an algebra witness, or in a block that is
// no strong step block, is split as before and mints no forced witness
// (D-1025).
TEST(induction_scope, hypothesis_head_instance_takes_a_forced_split_at_the_door) {
    gl::tests::ProverFixture ea("FTA");
    const gl::LogicalEntity* entity = ea.definitions.compiledEntity(span("preorder"));
    ASSERT_TRUE(entity != nullptr && entity->category == "existence");
    const gl::StrSpan mainScope("main", 4);
    const char* rule = "(>[10,11](in3[10,11,u_9,u_4])(>[]!(=[10,u_9])(preorder[u_1,u_5,u_6,10])))";
    const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
    int levels[1] = {4};
    const auto deposit = [&](gl::Memory& block, bool strong, const std::string& statement) {
        block.level = 4;
        block.nameMap.encode(mainScope);
        block.strongStepBlock = strong;
        block.recursionAuxyImplId = block.ruleInterner.encode(rule);
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(statement), block, 0, 1, levels, 1, origin,
            -1, -1, mainScope, false);
    };
    // Whether a statement typing a forced witness of level 4 is known at main.
    const auto forcedWitnessAtMain = [](gl::Memory& block) {
        for (gl::NameId id = 1; id <= block.nameMap.nameCount(); ++id) {
            const std::string name = block.nameMap.decode(id);
            if (name.rfind("(in[force_lev_4_", 0) == 0
                && gl::lookupStatementFlags(block.intKnownStatements, block.nameMap,
                    gl::StrSpan(name), gl::StrSpan("main", 4)) != nullptr)
                return true;
        }
        return false;
    };
    gl::Memory atPremiseWitness;
    deposit(atPremiseWitness, true, "(preorder[1,5,6,force_lev_3_0])");
    ASSERT_TRUE(forcedWitnessAtMain(atPremiseWitness));
    gl::Memory atAlgebraWitness;
    deposit(atAlgebraWitness, true, "(preorder[1,5,6,it_0_lev_4_1])");
    ASSERT_FALSE(forcedWitnessAtMain(atAlgebraWitness));
    gl::Memory plainBlock;
    deposit(plainBlock, false, "(preorder[1,5,6,force_lev_3_0])");
    ASSERT_FALSE(forcedWitnessAtMain(plainBlock));
}

// Targeted existence replays (`replayKinds != 0`) must return to the
// non-forced path even when the expression matches the strong hypothesis head
// at a premise's witness: algebra-only replays must not enter
// `disintegrateExpr2NoDrain(..., forceDeep=true)` (which asserts `replayKinds == 0 || (replayKinds & 2) != 0`),
// and integration replays must retain their integration-trial and receipt path.
TEST(induction_scope, hypothesis_head_instance_does_not_force_existence_replays) {
    gl::tests::ProverFixture ea("FTA");
    const gl::LogicalEntity* entity = ea.definitions.compiledEntity(span("preorder"));
    ASSERT_TRUE(entity != nullptr && entity->category == "existence");
    const gl::StrSpan mainScope("main", 4);
    const char* rule = "(>[10,11](in3[10,11,u_9,u_4])(>[]!(=[10,u_9])(preorder[u_1,u_5,u_6,10])))";
    const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
    int levels[1] = {4};
    const std::string statement = "(preorder[1,5,6,force_lev_3_0])";
    const auto deposit = [&](gl::Memory& block, int status, int32_t replayKinds,
                             int32_t replayIntegrationDepth) {
        block.level = 4;
        block.nameMap.encode(mainScope);
        block.strongStepBlock = true;
        block.recursionAuxyImplId = block.ruleInterner.encode(rule);
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(statement), block, 0, status, levels, 1, origin,
            -1, -1, mainScope, false, false, nullptr, false, nullptr, replayKinds, replayIntegrationDepth);
    };
    const auto forcedWitnessAtMain = [](gl::Memory& block) {
        for (gl::NameId id = 1; id <= block.nameMap.nameCount(); ++id) {
            const std::string name = block.nameMap.decode(id);
            if (name.rfind("(in[force_lev_4_", 0) == 0
                && gl::lookupStatementFlags(block.intKnownStatements, block.nameMap,
                    gl::StrSpan(name), gl::StrSpan("main", 4)) != nullptr)
                return true;
        }
        return false;
    };
    gl::Memory algebraReplay;
    deposit(algebraReplay, 1, 1, 0);
    ASSERT_FALSE(forcedWitnessAtMain(algebraReplay));
    gl::Memory inheritedAlgebraReplay;
    deposit(inheritedAlgebraReplay, 5, 9, 0);
    ASSERT_FALSE(forcedWitnessAtMain(inheritedAlgebraReplay));
    gl::Memory integrationReplay;
    deposit(integrationReplay, 1, 2, 0);
    ASSERT_FALSE(forcedWitnessAtMain(integrationReplay));
    gl::Memory combinedReplay;
    deposit(combinedReplay, 1, 3, 0);
    ASSERT_FALSE(forcedWitnessAtMain(combinedReplay));
    gl::Memory freshArrival;
    deposit(freshArrival, 1, 0, -1);
    ASSERT_TRUE(forcedWitnessAtMain(freshArrival));
}

TEST(induction_scope, positive_contradiction_scopes_respect_if_fence_and_negated_predicates) {
    auto sp = [](const char* s) { return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s))); };
    ASSERT_TRUE(gl::ScopeSyntax::isNegatedContradictionScopePayload(sp("contradiction_!(p[1])")));
    ASSERT_FALSE(gl::ScopeSyntax::isNegatedContradictionScopePayload(sp("contradiction_(p[1])")));
    ASSERT_FALSE(gl::ScopeSyntax::isNegatedContradictionScopePayload(sp("contradiction_!(")));
    ASSERT_FALSE(gl::ScopeSyntax::isNegatedContradictionScopePayload(sp("contradiction_!()")));
    ASSERT_FALSE(gl::ScopeSyntax::isNegatedContradictionScopePayload(sp("contradiction_xyz")));
    ASSERT_FALSE(gl::ScopeSyntax::isNegatedContradictionScopePayload(sp("if_(in[9,1])")));

    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId fired = nm.encodePush(root, std::string("if_(in[9,1])"));
    const gl::NameId firedTwo = nm.encodePush(root, std::string("if_(in[8,1])"));
    const gl::NameId posContra = nm.encodePush(root, std::string("contradiction_(p[1])"));
    const gl::NameId belowPosContra = nm.encodePush(posContra, std::string("(implication1[a])"));
    const gl::NameId posIfA = nm.encodePush(posContra, std::string("if_(in[7,1])"));
    const gl::NameId posIfB = nm.encodePush(posContra, std::string("if_(in[6,1])"));
    const gl::NameId posUnderIf = nm.encodePush(fired, std::string("contradiction_(p[1])"));
    const gl::NameId negContra = nm.encodePush(root, std::string("contradiction_!(p[1])"));
    const gl::NameId belowNegContra = nm.encodePush(negContra, std::string("(implication2[b])"));
    const gl::NameId posUnderNeg = nm.encodePush(negContra, std::string("contradiction_(p[1])"));
    const gl::NameId negUnderPos = nm.encodePush(posContra, std::string("contradiction_!(q[1])"));
    const gl::NameId negIfA = nm.encodePush(negContra, std::string("if_(in[5,1])"));
    const gl::NameId negIfB = nm.encodePush(negContra, std::string("if_(in[4,1])"));

    ASSERT_FALSE(gl::ScopeSyntax::isNegatedContradictionScope(nm, root));
    ASSERT_FALSE(gl::ScopeSyntax::isNegatedContradictionScope(nm, fired));
    ASSERT_FALSE(gl::ScopeSyntax::isNegatedContradictionScope(nm, posContra));
    ASSERT_TRUE(gl::ScopeSyntax::isNegatedContradictionScope(nm, negContra));
    ASSERT_TRUE(gl::ScopeSyntax::isNegatedContradictionScope(nm, negUnderPos));

    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, root, 0));
    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, fired, 0));
    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, negContra, 0));
    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, belowNegContra, 0));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, posContra, 0));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, belowPosContra, 0));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, posUnderIf, 0));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, negUnderPos, 0));

    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, posContra, fired, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, belowPosContra, fired, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, posIfA, fired, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, posUnderIf, fired, 0));
    ASSERT_TRUE(gl::ScopeSyntax::contradictionViewSees(nm, posUnderNeg, fired, 0));
    ASSERT_TRUE(gl::ScopeSyntax::contradictionViewSees(nm, negUnderPos, fired, 0));

    const auto join = [&nm](gl::NameId a, gl::NameId b) {
        gl::NameId out = 0;
        const bool joined = gl::ScopeSyntax::joinFactScopes(nm, a, b, out, 0);
        return joined ? out : gl::NameId(-1);
    };
    ASSERT_EQ(join(posContra, fired), gl::NameId(-1));
    ASSERT_EQ(join(belowPosContra, firedTwo), gl::NameId(-1));
    ASSERT_EQ(join(posIfA, posIfB), gl::NameId(-1));
    ASSERT_EQ(join(posUnderIf, fired), posUnderIf);
    ASSERT_EQ(join(posUnderNeg, fired), posUnderNeg);
    ASSERT_EQ(join(negUnderPos, fired), negUnderPos);
    ASSERT_EQ(join(negIfA, negIfB), negContra);
}

// The block's step-head scope (`Memory::stepHeadContradictionScope`, the
// step-head reductio's `contradiction_(<head>)`) is a positive-product
// contradiction scope that is not guarded: the hypothesis fires at it and its
// head lands in an `_if_` scope under it, so it lifts the `_if_` fence like a
// negated contradiction scope and none of the guards of D-983, D-990 and D-991
// holds at or below it. Every other positive-product scope, a goal near-miss
// scope below the step-head scope included, stays guarded. A zero step-head
// scope gives the answers of a block without one
// (D-1023).
TEST(induction_scope, step_head_scope_is_unguarded_and_lifts_the_if_fence) {
    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(std::string("main"));
    const gl::NameId fired = nm.encodePush(root, std::string("if_(in[9,1])"));
    const gl::NameId stepHead = nm.encodePush(root, std::string("contradiction_(s[1])"));
    const gl::NameId belowStep = nm.encodePush(stepHead, std::string("(implication1[a])"));
    const gl::NameId stepIfA = nm.encodePush(stepHead, std::string("if_(in[7,1])"));
    const gl::NameId stepIfB = nm.encodePush(stepHead, std::string("if_(in[6,1])"));
    const gl::NameId nearMiss = nm.encodePush(stepHead, std::string("contradiction_(p[1])"));
    const gl::NameId nearMissIfA = nm.encodePush(nearMiss, std::string("if_(in[5,1])"));
    const gl::NameId nearMissIfB = nm.encodePush(nearMiss, std::string("if_(in[4,1])"));
    const gl::NameId otherPos = nm.encodePush(root, std::string("contradiction_(q[1])"));
    const gl::NameId belowOtherPos = nm.encodePush(otherPos, std::string("(implication2[b])"));
    const gl::NameId otherIfA = nm.encodePush(otherPos, std::string("if_(in[3,1])"));
    const gl::NameId otherIfB = nm.encodePush(otherPos, std::string("if_(in[2,1])"));
    const gl::NameId negContra = nm.encodePush(root, std::string("contradiction_!(r[1])"));

    // 1. Guarded: every positive-product scope except the step-head scope.
    ASSERT_FALSE(gl::ScopeSyntax::isGuardedPositiveContradictionScope(nm, stepHead, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::isGuardedPositiveContradictionScope(nm, stepHead, 0));
    ASSERT_TRUE(gl::ScopeSyntax::isGuardedPositiveContradictionScope(nm, otherPos, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::isGuardedPositiveContradictionScope(nm, nearMiss, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::isGuardedPositiveContradictionScope(nm, negContra, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::isGuardedPositiveContradictionScope(nm, root, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::isGuardedPositiveContradictionScope(nm, belowStep, stepHead));

    // 2. At or below a guarded scope: not the step-head scope and its plain
    //    children; still a goal near-miss scope below it and the other scope.
    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, stepHead, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, belowStep, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, stepIfA, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, nearMiss, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, nearMissIfA, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, otherPos, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, belowOtherPos, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, stepHead, 0));
    ASSERT_TRUE(gl::ScopeSyntax::atOrBelowPositiveContradictionScope(nm, belowStep, 0));

    // 3. Induction scopes: open at the step-head scope, not in its `_if_`
    //    scopes (D-723) and not at the guarded scopes.
    ASSERT_FALSE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, stepHead, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, belowStep, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, stepIfA, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, nearMiss, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, otherPos, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, stepHead, 0));
    ASSERT_TRUE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, belowStep, 0));

    // 4. Guarded scope between a firing scope and its owner.
    ASSERT_FALSE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, stepHead, root, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, belowStep, root, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, nearMiss, root, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, nearMiss, nearMiss, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, belowOtherPos, root, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, stepHead, root, 0));
    ASSERT_TRUE(gl::ScopeSyntax::hasPositiveContradictionBelow(nm, belowStep, root, 0));

    // 5. The `_if_` fence: the step-head scope lifts it for itself and the
    //    scopes below it; the other positive scope and the near-miss scope's
    //    own `_if_` children stay fenced.
    ASSERT_TRUE(gl::ScopeSyntax::contradictionViewSees(nm, stepHead, stepIfA, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::contradictionViewSees(nm, belowStep, stepIfA, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::contradictionViewSees(nm, stepIfB, stepIfA, stepHead));
    ASSERT_TRUE(gl::ScopeSyntax::contradictionViewSees(nm, stepHead, fired, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, stepIfA, belowStep, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, root, stepIfA, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, nearMissIfA, nearMissIfB, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, otherPos, fired, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, otherIfA, otherIfB, stepHead));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, stepHead, stepIfA, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, stepIfB, stepIfA, 0));
    ASSERT_FALSE(gl::ScopeSyntax::contradictionViewSees(nm, stepHead, fired, 0));
    ASSERT_TRUE(gl::ScopeSyntax::contradictionViewSees(nm, negContra, fired, stepHead));

    const auto join = [&nm](gl::NameId a, gl::NameId b, gl::NameId stepHeadScope) {
        gl::NameId out = 0;
        const bool joined = gl::ScopeSyntax::joinFactScopes(nm, a, b, out, stepHeadScope);
        return joined ? out : gl::NameId(-1);
    };
    ASSERT_EQ(join(stepIfA, stepIfB, stepHead), stepHead);
    ASSERT_EQ(join(stepHead, fired, stepHead), stepHead);
    ASSERT_EQ(join(belowStep, stepIfA, stepHead), belowStep);
    ASSERT_EQ(join(nearMissIfA, nearMissIfB, stepHead), gl::NameId(-1));
    ASSERT_EQ(join(otherIfA, otherIfB, stepHead), gl::NameId(-1));
    ASSERT_EQ(join(otherPos, fired, stepHead), gl::NameId(-1));
    ASSERT_EQ(join(stepIfA, stepIfB, 0), gl::NameId(-1));
    ASSERT_EQ(join(stepHead, fired, 0), gl::NameId(-1));
    ASSERT_EQ(join(belowStep, stepIfA, 0), gl::NameId(-1));
}

// Positive-product contradiction scopes (`contradiction_(...)`) forbid opening
// induction scopes, advancing induction-hypothesis chains, and catching strong
// induction demands at or below them, matching `_if_` scopes via
// `ScopeSyntax::inductionScopeForbiddenAt` (while negated contradiction scopes
// `contradiction_!(...)` remain open; D-991).
TEST(induction_scope, positive_contradiction_scopes_forbid_induction_scopes_and_chains) {
    gl::tests::ProverFixture ana(std::string("FTA"));
    gl::Memory& mb = ana.body;
    const gl::StrSpan mainScope("main", 4);
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(in3[11,12,u_10,u_4])"), mainScope, gl::InductionDemand::sum));
    ASSERT_TRUE(ana.admissionMemory.updateAdmissionMapIntegrationDouble(mb,
        span("(in3[12,11,u_10,u_5])"), mainScope, gl::InductionDemand::product));
    ASSERT_TRUE(mb.inductionDoubleKey != 0 && mb.inductionProductKey != 0);

    gl::ScratchArena& arena = stringArena();
    gl::ScratchScope frame(arena);
    const gl::StrSpan sumChain[2] = { span("(in3[11,12,u_10,u_4])"), span("!(=[11,u_10])") };
    const gl::StrSpan productChain[2] = { span("(in3[12,11,u_10,u_5])"), span("!(=[11,u_10])") };
    const gl::ScratchString sumMarked = gl::ScopeSyntax::inductionDoubleChainScratch(arena, sumChain, 2);
    const gl::ScratchString productMarked = gl::ScopeSyntax::inductionDoubleChainScratch(arena, productChain, 2);
    mb.inductionDoubleChainId = mb.nameMap.encode(gl::StrSpan(sumMarked));
    mb.inductionProductChainId = mb.nameMap.encode(gl::StrSpan(productMarked));

    mb.strongStepBlock = true;
    mb.inductionVariableDigits[0] = 10;
    mb.inductionVariableDigits[1] = 1;
    mb.inductionVariableDigits[2] = 4;
    mb.inductionVariableDigitCount = 3;
    mb.inductionParameterDigitCount = 0;

    gl::NameMap& nm = mb.nameMap;
    const gl::NameId root = nm.encode(mainScope);
    const gl::NameId ifScope = nm.encodePush(root, span("if_(in[9,1])_shot_(p[1])"));
    const gl::NameId childUnderIf = nm.encodePush(ifScope, span("(implication1[a])"));
    const gl::NameId negContra = nm.encodePush(root, span("contradiction_!(p[1])"));
    const gl::NameId childUnderNeg = nm.encodePush(negContra, span("(implication2[b])"));
    const gl::NameId posContra = nm.encodePush(root, span("contradiction_(primeseq[1,4,5,6,7,int_0_lev_2_14])"));
    const gl::NameId childUnderPos = nm.encodePush(posContra, span("(implication3[c])"));
    const gl::NameId posUnderNeg = nm.encodePush(negContra, span("contradiction_(q[1])"));

    // 1. ScopeSyntax::inductionScopeForbiddenAt truth table.
    ASSERT_FALSE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, root, 0));
    ASSERT_TRUE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, ifScope, 0));
    ASSERT_TRUE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, childUnderIf, 0));
    ASSERT_FALSE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, negContra, 0));
    ASSERT_FALSE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, childUnderNeg, 0));
    ASSERT_TRUE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, posContra, 0));
    ASSERT_TRUE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, childUnderPos, 0));
    ASSERT_TRUE(gl::ScopeSyntax::inductionScopeForbiddenAt(nm, posUnderNeg, 0));

    // 2. AdmissionMemory::originalInductionGates refuses strongDemands under contradiction_(...).
    const gl::StrSpan strongOrig = span("(in3[10,1,9,4])");
    ASSERT_TRUE(ana.admissionMemory.originalInductionGates(mb, strongOrig, root).strongDemands);
    ASSERT_TRUE(ana.admissionMemory.originalInductionGates(mb, strongOrig, negContra).strongDemands);
    ASSERT_FALSE(ana.admissionMemory.originalInductionGates(mb, strongOrig, ifScope).strongDemands);
    ASSERT_FALSE(ana.admissionMemory.originalInductionGates(mb, strongOrig, posContra).strongDemands);
    ASSERT_FALSE(ana.admissionMemory.originalInductionGates(mb, strongOrig, childUnderPos).strongDemands);

    // 3. isAdmittedIntegrationDouble and doubleMarkerKeyCanCatch refuse induction demands
    //    at/below contradiction_(...), while remaining open at main and contradiction_!(...).
    const gl::StrSpan factor = span("(in3[p,marker,10,5])");
    const gl::StrSpan summand = span("(in3[r,marker,10,4])");
    const std::string negName = nm.decode(negContra);
    const std::string posName = nm.decode(posContra);
    const std::string childPosName = nm.decode(childUnderPos);

    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, factor, mainScope));
    ASSERT_TRUE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, factor, gl::StrSpan(negName)));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, factor, gl::StrSpan(posName)));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, factor, gl::StrSpan(childPosName)));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, summand, gl::StrSpan(posName)));
    ASSERT_FALSE(ana.admissionMemory.isAdmittedIntegrationDouble(mb, summand, gl::StrSpan(childPosName)));

    ASSERT_TRUE(gl::AdmissionMemory::doubleMarkerKeyCanCatch(mb, factor, root));
    ASSERT_TRUE(gl::AdmissionMemory::doubleMarkerKeyCanCatch(mb, factor, negContra));
    ASSERT_FALSE(gl::AdmissionMemory::doubleMarkerKeyCanCatch(mb, factor, posContra));
    ASSERT_FALSE(gl::AdmissionMemory::doubleMarkerKeyCanCatch(mb, factor, childUnderPos));
    ASSERT_FALSE(gl::AdmissionMemory::doubleMarkerKeyCanCatch(mb, summand, posContra));
}

// Companion D-532 reductio scopes (`contradiction_!(implication<digits>...)`)
// are contained (D-1161): all five
// `ScopeSyntax` helpers classify them accurately, they mint no witnesses and
// forbid induction scopes/chains even when `stepHeadScope == 0`, and they do
// not lift ancestor `_if_` fences themselves while still inheriting fence
// lifting from an enclosing genuine `contradiction_!(preorder[...])` scope.
TEST(induction_scope, numbered_implication_reductio_containment_matrix) {
    using gl::ScopeSyntax;
    ASSERT_TRUE(ScopeSyntax::isNumberedImplicationContradictionScopePayload(
        span("contradiction_!(implication6141[1,5,it_0_lev_2_30,6])")));
    ASSERT_TRUE(ScopeSyntax::isNumberedImplicationContradictionScopePayload(
        span("contradiction_!(implication0[a])")));
    ASSERT_FALSE(ScopeSyntax::isNumberedImplicationContradictionScopePayload(
        span("contradiction_!(preorder[1,4,11,9])")));
    ASSERT_FALSE(ScopeSyntax::isNumberedImplicationContradictionScopePayload(
        span("contradiction_(implication6141[1,5,it_0_lev_2_30,6])")));
    ASSERT_FALSE(ScopeSyntax::isNumberedImplicationContradictionScopePayload(
        span("contradiction_!(implicationFoo[1])")));
    ASSERT_FALSE(ScopeSyntax::isNumberedImplicationContradictionScopePayload(
        span("contradiction_!(implication6141foo[1])")));
    ASSERT_FALSE(ScopeSyntax::isNumberedImplicationContradictionScopePayload(
        span("contradiction_!(implication6141)")));
    ASSERT_FALSE(ScopeSyntax::isNumberedImplicationContradictionScopePayload(
        span("contradiction_!(implication")));
    ASSERT_FALSE(ScopeSyntax::isNumberedImplicationContradictionScopePayload(
        span("(implication6141[1,5,it_0_lev_2_30,6])")));
    ASSERT_FALSE(ScopeSyntax::isNumberedImplicationContradictionScopePayload(span("")));

    gl::Memory m;
    gl::NameMap& nm = m.nameMap;
    const gl::NameId root = nm.encode(span("main"));
    const gl::NameId mainIf = nm.encodePush(root, span("if_(in[9,1])"));
    const gl::NameId implReductio = nm.encodePush(root, span("contradiction_!(implication6141[1,5,2,6])"));
    const gl::NameId implChild = nm.encodePush(implReductio, span("(implication7000[1])"));
    const gl::NameId implIfA = nm.encodePush(implReductio, span("if_(in[7,1])"));
    const gl::NameId implIfB = nm.encodePush(implReductio, span("if_(in[6,1])"));
    const gl::NameId genuineContra = nm.encodePush(root, span("contradiction_!(preorder[1,4,11,9])"));
    const gl::NameId nestedImpl = nm.encodePush(genuineContra, span("contradiction_!(implication89[1,2])"));
    const gl::NameId nestedImplIfA = nm.encodePush(nestedImpl, span("if_(in[5,1])"));
    const gl::NameId nestedImplIfB = nm.encodePush(nestedImpl, span("if_(in[4,1])"));
    const gl::NameId genuineIfA = nm.encodePush(genuineContra, span("if_(in[3,1])"));
    const gl::NameId genuineIfB = nm.encodePush(genuineContra, span("if_(in[2,1])"));

    // 1. Direct and descendant classifiers.
    ASSERT_FALSE(ScopeSyntax::isNumberedImplicationContradictionScope(nm, root));
    ASSERT_FALSE(ScopeSyntax::isNumberedImplicationContradictionScope(nm, genuineContra));
    ASSERT_FALSE(ScopeSyntax::isNumberedImplicationContradictionScope(nm, implChild));
    ASSERT_TRUE(ScopeSyntax::isNumberedImplicationContradictionScope(nm, implReductio));
    ASSERT_TRUE(ScopeSyntax::isNumberedImplicationContradictionScope(nm, nestedImpl));

    ASSERT_FALSE(ScopeSyntax::atOrBelowNumberedImplicationContradictionScope(nm, root));
    ASSERT_FALSE(ScopeSyntax::atOrBelowNumberedImplicationContradictionScope(nm, genuineContra));
    ASSERT_TRUE(ScopeSyntax::atOrBelowNumberedImplicationContradictionScope(nm, implReductio));
    ASSERT_TRUE(ScopeSyntax::atOrBelowNumberedImplicationContradictionScope(nm, implChild));
    ASSERT_TRUE(ScopeSyntax::atOrBelowNumberedImplicationContradictionScope(nm, implIfA));
    ASSERT_TRUE(ScopeSyntax::atOrBelowNumberedImplicationContradictionScope(nm, nestedImpl));
    ASSERT_TRUE(ScopeSyntax::atOrBelowNumberedImplicationContradictionScope(nm, nestedImplIfA));

    // 2. Path check between firing scope and owner scope.
    ASSERT_FALSE(ScopeSyntax::hasNumberedImplicationContradictionBelow(nm, root, root));
    ASSERT_FALSE(ScopeSyntax::hasNumberedImplicationContradictionBelow(nm, genuineContra, root));
    ASSERT_FALSE(ScopeSyntax::hasNumberedImplicationContradictionBelow(nm, implReductio, implReductio));
    ASSERT_FALSE(ScopeSyntax::hasNumberedImplicationContradictionBelow(nm, implChild, implReductio));
    ASSERT_TRUE(ScopeSyntax::hasNumberedImplicationContradictionBelow(nm, implReductio, root));
    ASSERT_TRUE(ScopeSyntax::hasNumberedImplicationContradictionBelow(nm, implChild, root));
    ASSERT_TRUE(ScopeSyntax::hasNumberedImplicationContradictionBelow(nm, nestedImpl, genuineContra));
    ASSERT_TRUE(ScopeSyntax::hasNumberedImplicationContradictionBelow(nm, nestedImplIfA, root));

    // 3. Fence-lifting classification and visibility/joins.
    ASSERT_FALSE(ScopeSyntax::isFenceLiftingNegatedContradictionScope(nm, root));
    ASSERT_FALSE(ScopeSyntax::isFenceLiftingNegatedContradictionScope(nm, implReductio));
    ASSERT_FALSE(ScopeSyntax::isFenceLiftingNegatedContradictionScope(nm, nestedImpl));
    ASSERT_TRUE(ScopeSyntax::isFenceLiftingNegatedContradictionScope(nm, genuineContra));

    ASSERT_FALSE(ScopeSyntax::contradictionViewSees(nm, implReductio, mainIf, 0));
    ASSERT_FALSE(ScopeSyntax::contradictionViewSees(nm, implChild, mainIf, 0));
    ASSERT_FALSE(ScopeSyntax::contradictionViewSees(nm, implIfA, implIfB, 0));
    ASSERT_TRUE(ScopeSyntax::contradictionViewSees(nm, genuineContra, mainIf, 0));
    ASSERT_TRUE(ScopeSyntax::contradictionViewSees(nm, nestedImpl, mainIf, 0));
    ASSERT_TRUE(ScopeSyntax::contradictionViewSees(nm, nestedImpl, genuineIfA, 0));
    ASSERT_FALSE(ScopeSyntax::contradictionViewSees(nm, nestedImplIfA, nestedImplIfB, 0));

    const auto join = [&nm](gl::NameId a, gl::NameId b) {
        gl::NameId out = 0;
        return ScopeSyntax::joinFactScopes(nm, a, b, out, 0) ? out : gl::NameId(-1);
    };
    ASSERT_EQ(join(implReductio, mainIf), gl::NameId(-1));
    ASSERT_EQ(join(implIfA, implIfB), gl::NameId(-1));
    ASSERT_EQ(join(nestedImplIfA, nestedImplIfB), gl::NameId(-1));
    ASSERT_EQ(join(genuineIfA, genuineIfB), genuineContra);
    ASSERT_EQ(join(nestedImpl, mainIf), nestedImpl);
    ASSERT_EQ(join(nestedImpl, genuineIfA), nestedImpl);

    // 4. Witness minting and induction scopes forbidden with stepHeadScope == 0.
    ASSERT_FALSE(ScopeSyntax::mintsNoWitness(nm, root, 0));
    ASSERT_FALSE(ScopeSyntax::mintsNoWitness(nm, genuineContra, 0));
    ASSERT_TRUE(ScopeSyntax::mintsNoWitness(nm, implReductio, 0));
    ASSERT_TRUE(ScopeSyntax::mintsNoWitness(nm, implChild, 0));
    ASSERT_TRUE(ScopeSyntax::mintsNoWitness(nm, nestedImpl, 0));

    ASSERT_FALSE(ScopeSyntax::inductionScopeForbiddenAt(nm, root, 0));
    ASSERT_FALSE(ScopeSyntax::inductionScopeForbiddenAt(nm, genuineContra, 0));
    ASSERT_TRUE(ScopeSyntax::inductionScopeForbiddenAt(nm, implReductio, 0));
    ASSERT_TRUE(ScopeSyntax::inductionScopeForbiddenAt(nm, implChild, 0));
    ASSERT_TRUE(ScopeSyntax::inductionScopeForbiddenAt(nm, nestedImpl, 0));
}
