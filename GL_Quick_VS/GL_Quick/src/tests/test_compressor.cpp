/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for compressor graph values and reachability.
///
/// @details
/// `Compressor::run` requires a fully-constructed `Prover`
/// (loads config files) and runs the prover end-to-end on a set of
/// theorems, which belongs to the full-pipeline gate. These tests cover graph
/// values and compare the indexed reachability oracle against an independent
/// string-set fixed point, including cycles, scope distinctions, repeated
/// dependencies, unconditional alternatives, and removed theorem seeds.

#include "test_harness.hpp"
#include "prover_fixture.hpp"

#include "../compiler/implication_builder.hpp"
#include "../compressor.hpp"
#include "../memory_infra/lb_deload.hpp"
#include "../memory_infra/rule_index_staging.hpp"
#include "../memory_infra/scratch_arena.hpp"
#include "../proof/ordered_block_tasks.hpp"

#include <algorithm>
#include <filesystem>
#include <set>
#include <tuple>
#include <unordered_set>

TEST(compressor, indexed_reachability_preserves_scope_and_duplicate_dependencies) {
    const gl::ExpressionWithValidity a("A", "main");
    const gl::ExpressionWithValidity b("B", "main");
    const gl::ExpressionWithValidity scopedA("A", "main_boundary_child");
    gl::CompressorNode node;
    node.head = b;
    node.graph[b] = {{a, a}, {scopedA}};
    node.graph[a] = {{b}};
    const gl::CompressorReachability indexed(node, {"A", "unused"});
    ASSERT_TRUE(indexed.isDerivable({}));
    ASSERT_FALSE(indexed.isDerivable({"A"}));
    ASSERT_TRUE(indexed.isDerivable({"unused"}));
    ASSERT_FALSE(indexed.isDerivable({"A", "unused"}));

    node.premises.insert(scopedA);
    const gl::CompressorReachability scoped(node, {"A"});
    ASSERT_TRUE(scoped.isDerivable({"A"}));

    node.premises.clear();
    node.graph[a].push_back({});
    const gl::CompressorReachability unconditional(node, {"A"});
    ASSERT_TRUE(unconditional.isDerivable({"A"}));
}

TEST(compressor, indexed_reachability_handles_heads_outside_graph_and_removed_seeds) {
    gl::CompressorNode node;
    node.head = gl::ExpressionWithValidity("A", "main");
    const gl::CompressorReachability theoremHead(node, {"A", "A", "irrelevant"});
    ASSERT_TRUE(theoremHead.isDerivable({}));
    ASSERT_FALSE(theoremHead.isDerivable({"A"}));

    node.premises.insert(node.head);
    const gl::CompressorReachability premiseHead(node, {});
    ASSERT_TRUE(premiseHead.isDerivable({"A"}));

    node.premises.clear();
    node.head.validityName = "main_boundary_child";
    const gl::CompressorReachability scopedHead(node, {"A"});
    ASSERT_FALSE(scopedHead.isDerivable({}));

    const gl::ExpressionWithValidity theorem("B", "main");
    node.graph[node.head] = {{theorem}};
    node.graph[theorem] = {{gl::ExpressionWithValidity("C", "main")}};
    const gl::CompressorReachability derivedRemoved(node, {"B", "C"});
    ASSERT_TRUE(derivedRemoved.isDerivable({"B"}));
    ASSERT_FALSE(derivedRemoved.isDerivable({"B", "C"}));
}

// The goal's integration marker carries no derivation and is no seed: the
// introduction rule built from it exists only where its statement is a goal,
// so a head reached only through it is not derivable
// (D-662).
TEST(compressor, integration_goal_markers_are_no_seeds) {
    const gl::ExpressionWithValidity marker("(p[1,2])_integration_goal", "main");
    const gl::ExpressionWithValidity rule("(>[x](q[x,1])(p[1,2]))", "main");
    const gl::ExpressionWithValidity fact("(q[3,1])", "main");
    gl::CompressorNode node;
    node.head = gl::ExpressionWithValidity("(p[1,2])", "main");
    node.graph[rule] = {{marker}};
    node.graph[node.head] = {{rule, fact}};
    node.graph[fact] = {{gl::ExpressionWithValidity("T", "main")}};
    const gl::CompressorReachability viaMarker(node, {"T"});
    ASSERT_FALSE(viaMarker.isDerivable({}));

    // The same head through a surviving theorem as the rule is derivable.
    gl::CompressorNode forward = node;
    forward.graph[rule] = {{gl::ExpressionWithValidity("R", "main")}};
    const gl::CompressorReachability viaTheorem(forward, {"T", "R"});
    ASSERT_TRUE(viaTheorem.isDerivable({}));
    ASSERT_FALSE(viaTheorem.isDerivable({"R"}));
}

// A graph retains exactly the theorems that occur in it at main scope, and
// its answer does not depend on any other theorem being removed: Phase 2 tests
// a candidate only against the graphs that retain it
// (D-664).
TEST(compressor, reachability_retains_only_theorems_in_the_graph) {
    const gl::ExpressionWithValidity a("A", "main");
    const gl::ExpressionWithValidity scopedB("B", "main_boundary_child");
    gl::CompressorNode node;
    node.head = gl::ExpressionWithValidity("H", "main");
    node.graph[node.head] = {{a, scopedB}};
    node.graph[scopedB].push_back(std::vector<gl::ExpressionWithValidity>{});
    const gl::CompressorReachability graph(node, {"C", "A", "B"});
    const auto& seeds = graph.theoremSeeds();
    ASSERT_EQ(seeds.size(), static_cast<size_t>(1));
    ASSERT_TRUE(seeds[0].first == "A");
    ASSERT_TRUE(graph.isDerivable({}));
    // Removing a theorem the graph does not retain changes nothing.
    ASSERT_TRUE(graph.isDerivable({"B", "C"}));
    ASSERT_FALSE(graph.isDerivable({"A"}));

    // An empty graph retains no theorem.
    gl::CompressorNode empty;
    empty.head = gl::ExpressionWithValidity("H", "main");
    const gl::CompressorReachability none(empty, {"A"});
    ASSERT_TRUE(none.theoremSeeds().empty());
}

TEST(compressor, indexed_reachability_matches_full_scan_on_cyclic_graphs) {
    // Independent oracle: the original string-set least-fixed-point algorithm.
    const auto reference = [](const gl::CompressorNode& node,
                              const std::vector<std::string>& theorems,
                              const std::set<std::string>& removed) {
        std::set<gl::ExpressionWithValidity> alive = node.premises;
        for (const auto& theorem : theorems) {
            if (removed.count(theorem) == 0)
                alive.emplace(theorem, "main");
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& row : node.graph) {
                for (const auto& dependencies : row.second) {
                    bool reached = true;
                    for (const auto& dependency : dependencies)
                        reached = reached && alive.count(dependency) != 0;
                    if (reached && alive.insert(row.first).second) changed = true;
                }
            }
        }
        return alive.count(node.head) != 0;
    };
    const std::vector<std::string> theorems{"A", "B", "C", "unused"};
    std::vector<gl::ExpressionWithValidity> terms;
    for (const auto& name : {"A", "B", "C", "D"}) {
        terms.emplace_back(name, "main");
        terms.emplace_back(name, "main_boundary_child");
    }
    uint32_t random = 47291;
    const auto next = [&]() { random = random * 1664525u + 1013904223u; return random; };
    for (int sample = 0; sample < 256; ++sample) {
        gl::CompressorNode node;
        node.head = terms[(next() >> 16) % terms.size()];
        for (const auto& term : terms) {
            if ((next() >> 16) % 5 == 0) node.premises.insert(term);
            const uint32_t alternatives = (next() >> 16) % 4;
            for (uint32_t alternative = 0; alternative < alternatives; ++alternative) {
                std::vector<gl::ExpressionWithValidity> dependencies;
                const uint32_t count = (next() >> 16) % 4;
                for (uint32_t dependency = 0; dependency < count; ++dependency)
                    dependencies.push_back(terms[(next() >> 16) % terms.size()]);
                node.graph[term].push_back(dependencies);
            }
        }
        const gl::CompressorReachability indexed(node, theorems);
        for (unsigned mask = 0; mask < 16; ++mask) {
            std::set<std::string> removed;
            for (std::size_t i = 0; i < theorems.size(); ++i)
                if ((mask & (1u << i)) != 0) removed.insert(theorems[i]);
            ASSERT_EQ(indexed.isDerivable(removed), reference(node, theorems, removed));
        }
    }
}

TEST(compressor, compressornode_default_is_empty) {
    gl::CompressorNode n;
    ASSERT_EQ(n.graph.size(),    static_cast<std::size_t>(0));
    ASSERT_EQ(n.premises.size(), static_cast<std::size_t>(0));
    ASSERT_TRUE(n.head.original.empty());
    ASSERT_TRUE(n.head.validityName.empty());
    ASSERT_TRUE(n.originalTheorem.empty());
}

TEST(compressor, compressornode_populated) {
    gl::CompressorNode n;
    n.head = gl::ExpressionWithValidity("(p[a])", "main");
    n.premises.insert(gl::ExpressionWithValidity("(q[a])", "main"));
    n.premises.insert(gl::ExpressionWithValidity("(r[a])", "main"));
    // One alternative dep list for head.
    n.graph[n.head] = {{
        gl::ExpressionWithValidity("(q[a])", "main"),
        gl::ExpressionWithValidity("(r[a])", "main"),
    }};
    n.originalTheorem = "(>[a](q[a])(r[a])(p[a]))";

    ASSERT_EQ(n.premises.size(),         static_cast<std::size_t>(2));
    ASSERT_EQ(n.graph.size(),            static_cast<std::size_t>(1));
    ASSERT_EQ(n.graph.at(n.head).size(), static_cast<std::size_t>(1));
    ASSERT_EQ(n.graph.at(n.head)[0].size(),
              static_cast<std::size_t>(2));
    ASSERT_EQ(n.head.original,           std::string("(p[a])"));
}

// std::stable_sort determinism — OPEN-13 in docs/agentic_swdd/SwDD.md says the
// compressor relies on stable sort for reproducible kill order. Pin
// the stability property on a synthetic equal-key input.
TEST(compressor, stable_sort_preserves_input_order_for_equal_keys) {
    // Pairs of (key, original_index). After stable_sort on key, equal
    // keys must keep their original_index order.
    std::vector<std::pair<int, int>> v;
    v.emplace_back(2, 0);
    v.emplace_back(1, 1);
    v.emplace_back(2, 2);
    v.emplace_back(1, 3);
    v.emplace_back(2, 4);

    std::stable_sort(v.begin(), v.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; });

    // Two key=1 entries (original indices 1, 3) come first in original order.
    ASSERT_EQ(v[0].first, 1);  ASSERT_EQ(v[0].second, 1);
    ASSERT_EQ(v[1].first, 1);  ASSERT_EQ(v[1].second, 3);
    // Three key=2 entries (original indices 0, 2, 4) keep original order.
    ASSERT_EQ(v[2].first, 2);  ASSERT_EQ(v[2].second, 0);
    ASSERT_EQ(v[3].first, 2);  ASSERT_EQ(v[3].second, 2);
    ASSERT_EQ(v[4].first, 2);  ASSERT_EQ(v[4].second, 4);
}

// =============================================================================
// Round 2 — two more tests per documented function.
// =============================================================================

// ---------- CompressorNode default ----------
TEST(compressor, compressornode_head_default_is_empty_evw) {
    gl::CompressorNode n;
    // The default-constructed head is an empty ExpressionWithValidity.
    ASSERT_TRUE(n.head.original.empty());
    ASSERT_TRUE(n.head.validityName.empty());
    ASSERT_TRUE(n.head == gl::ExpressionWithValidity());
}

TEST(compressor, compressornode_default_in_vector) {
    // Vector of default nodes — must be safe to resize and iterate.
    std::vector<gl::CompressorNode> v;
    v.resize(3);
    for (const auto& n : v) {
        ASSERT_EQ(n.graph.size(),    static_cast<std::size_t>(0));
        ASSERT_EQ(n.premises.size(), static_cast<std::size_t>(0));
    }
}

// ---------- CompressorNode populated ----------
TEST(compressor, compressornode_multiple_alternatives_per_head) {
    gl::CompressorNode n;
    n.head = gl::ExpressionWithValidity("(p[a])", "main");
    // Two alternative dependency lists for the same head.
    n.graph[n.head] = {
        { gl::ExpressionWithValidity("(q[a])", "main") },
        { gl::ExpressionWithValidity("(r[a])", "main"),
          gl::ExpressionWithValidity("(s[a])", "main") },
    };
    ASSERT_EQ(n.graph[n.head].size(),       static_cast<std::size_t>(2));
    ASSERT_EQ(n.graph[n.head][0].size(),    static_cast<std::size_t>(1));
    ASSERT_EQ(n.graph[n.head][1].size(),    static_cast<std::size_t>(2));
}

TEST(compressor, compressornode_premises_carry_validity) {
    gl::CompressorNode n;
    n.premises.insert(gl::ExpressionWithValidity("(p[a])", "main"));
    n.premises.insert(gl::ExpressionWithValidity("(p[a])",
                                                 "main_boundary_x"));
    // Same expression in two different scopes is two distinct premises.
    ASSERT_EQ(n.premises.size(), static_cast<std::size_t>(2));
}

// ---------- std::stable_sort property ----------
TEST(compressor, stable_sort_empty_range_is_no_op) {
    std::vector<int> v;
    std::stable_sort(v.begin(), v.end());
    ASSERT_EQ(v.size(), static_cast<std::size_t>(0));
}

TEST(compressor, stable_sort_single_element_unchanged) {
    std::vector<int> v{42};
    std::stable_sort(v.begin(), v.end());
    ASSERT_EQ(v.size(),  static_cast<std::size_t>(1));
    ASSERT_EQ(v[0],      42);
}

namespace {
gl::TheoremDemand demandOf(std::string marked, std::string twin,
                           std::vector<std::string> subkey) {
    gl::TheoremDemand demand;
    demand.markedKey = std::move(marked);
    demand.twinKey = std::move(twin);
    demand.subkey = std::move(subkey);
    return demand;
}
const std::string kFtaAnchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
} // namespace

// A demand is covered by a demand with the same marked key (up to variable
// names and the commutative twin) whose other premises are a subset
// (D-716).
TEST(compressor, demand_covers_renamed_subset_and_twin) {
    // a · b = c, c < b, 1 ≤ b: demand ? · b = c for each c < b with 1 ≤ b.
    const auto covered = demandOf("(in3[marker,10,11,5])", "(in3[10,marker,11,5])",
        {kFtaAnchor, "(strictOrder[1,4,11,10])", "(preorder[1,4,6,10])"});
    // The same demand without 1 ≤ b, other variable names.
    const auto smaller = demandOf("(in3[marker,13,12,5])", "(in3[13,marker,12,5])",
        {kFtaAnchor, "(strictOrder[1,4,12,13])"});
    ASSERT_TRUE(gl::demandCovers(smaller, covered));
    ASSERT_FALSE(gl::demandCovers(covered, smaller));
    ASSERT_TRUE(gl::demandCovers(covered, covered));
    // The spelling b · a = c files the same two keys.
    const auto exchanged = demandOf("(in3[13,marker,12,5])", "(in3[marker,13,12,5])",
        {kFtaAnchor, "(strictOrder[1,4,12,13])"});
    ASSERT_TRUE(gl::demandCovers(exchanged, covered));
    // Without twins (operator not declared commutative) the orientations differ.
    const auto plain = demandOf("(in3[marker,10,11,5])", "",
        {kFtaAnchor, "(strictOrder[1,4,11,10])"});
    const auto plainExchanged = demandOf("(in3[13,marker,12,5])", "",
        {kFtaAnchor, "(strictOrder[1,4,12,13])"});
    ASSERT_FALSE(gl::demandCovers(plainExchanged, plain));
    ASSERT_TRUE(gl::demandCovers(plain, plain));
}

TEST(compressor, demand_covers_refuses_other_relation_slot_polarity_and_merged_names) {
    const auto covered = demandOf("(in3[marker,10,11,5])", "",
        {kFtaAnchor, "(strictOrder[1,4,11,10])"});
    // b < c instead of c < b.
    ASSERT_FALSE(gl::demandCovers(demandOf("(in3[marker,10,11,5])", "",
        {kFtaAnchor, "(strictOrder[1,4,10,11])"}), covered));
    // A negated relation premise.
    ASSERT_FALSE(gl::demandCovers(demandOf("(in3[marker,10,11,5])", "",
        {kFtaAnchor, "!(strictOrder[1,4,11,10])"}), covered));
    // The marker at the output slot.
    ASSERT_FALSE(gl::demandCovers(demandOf("(in3[10,11,marker,5])", "",
        {kFtaAnchor, "(strictOrder[1,4,11,10])"}), covered));
    // ? + b = c is another operation.
    ASSERT_FALSE(gl::demandCovers(demandOf("(in3[marker,10,11,4])", "",
        {kFtaAnchor, "(strictOrder[1,4,11,10])"}), covered));
    // Two variables of the coverer would have to name one value: ? · b = b
    // with b ≤ b is no instance of ? · b = c with b ≤ c.
    const auto repeated = demandOf("(in3[marker,10,10,5])", "",
        {kFtaAnchor, "(preorder[1,4,10,10])"});
    ASSERT_FALSE(gl::demandCovers(demandOf("(in3[marker,12,13,5])", "",
        {kFtaAnchor, "(preorder[1,4,12,13])"}), repeated));
}

// The demand-slot enumeration and the demand records of a received theorem.
TEST(compressor, theorem_demands_read_the_install_time_demand_slots) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ASSERT_EQ(ea.anchor().name, ea.anchorInfo.name);

    // a + b = c, b < c ⇒ a ≠ 0: the D-370 route through a.
    const std::string relationTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])"
        "(>[](strictOrder[1,4,10,11])!(=[2,9]))))";
    gl::StrSpan key[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    int32_t keyN = 0;
    gl::StrSpan head;
    gl::AdmissionPolicy::InputSlotDemandSlot slots[8];
    ASSERT_EQ(ea.admissionPolicy.theoremInputSlotDemandSlots(
        gl::StrSpan(relationTheorem), key, keyN, head, slots, 8), 1);
    ASSERT_EQ(keyN, 3);
    ASSERT_EQ(slots[0].index, 1);
    ASSERT_EQ(slots[0].inputPos, 0);
    ASSERT_TRUE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(relationTheorem)));

    const auto demands = gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
        ea.configuration(), ea.anchor().name, relationTheorem);
    ASSERT_EQ(demands.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(demands[0].markedKey, std::string("(in3[marker,10,11,4])"));
    ASSERT_EQ(demands[0].twinKey, std::string("(in3[10,marker,11,4])"));
    ASSERT_EQ(demands[0].subkey.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(demands[0].subkey[0], kFtaAnchor);
    ASSERT_EQ(demands[0].subkey[1], std::string("(strictOrder[1,4,10,11])"));

    // Under another anchor name the commutative positions are not the
    // theorem's: no twin.
    const auto foreign = gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
        ea.configuration(), "AnchorPeano", relationTheorem);
    ASSERT_EQ(foreign.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(foreign[0].twinKey.empty());

    // s(p) = x, x ≤ y ⇒ p ≤ y files no demand.
    const std::string successorTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])"
        "(>[11](preorder[1,4,10,11])(preorder[1,4,9,11]))))";
    ASSERT_EQ(ea.admissionPolicy.theoremInputSlotDemandSlots(
        gl::StrSpan(successorTheorem), key, keyN, head, slots, 8), 0);
    ASSERT_TRUE(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
        ea.configuration(), ea.anchor().name, successorTheorem).empty());
}

// A node is settled by its head or by one of its settlers; the reached
// target's position tells which (D-711).
TEST(compressor, a_settler_settles_the_node_like_its_head) {
    const gl::ExpressionWithValidity premise("P", "main");
    const gl::ExpressionWithValidity head("(or9[a,b])", "main");
    const gl::ExpressionWithValidity disjunct("B", "main");
    const gl::ExpressionWithValidity negatedPremise("!P", "main");
    const gl::ExpressionWithValidity scopedDisjunct("B", "main_boundary_child");
    gl::CompressorNode node;
    node.head = head;
    node.premises.insert(premise);
    node.settlers = {disjunct, negatedPremise};
    // B follows from P through theorem T; nothing reaches the or head.
    node.graph[disjunct] = {{premise, gl::ExpressionWithValidity("T", "main")}};
    const gl::CompressorReachability satisfied(node, {"T", "U"});
    ASSERT_EQ(satisfied.reachedTarget({}), 1);
    ASSERT_TRUE(satisfied.isDerivable({}));
    ASSERT_EQ(satisfied.reachedTarget({"T"}), -1);
    ASSERT_FALSE(satisfied.isDerivable({"T"}));

    // The same disjunct in a deeper scope settles nothing.
    gl::CompressorNode scoped = node;
    scoped.graph.clear();
    scoped.graph[scopedDisjunct] = {{premise}};
    ASSERT_EQ(gl::CompressorReachability(scoped, {"T"}).reachedTarget({}), -1);

    // The negation of a premise, reached through theorem U, settles the node.
    gl::CompressorNode contradictory = node;
    contradictory.graph.clear();
    contradictory.graph[negatedPremise] = {{premise, gl::ExpressionWithValidity("U", "main")}};
    const gl::CompressorReachability vacuous(contradictory, {"T", "U"});
    ASSERT_EQ(vacuous.reachedTarget({"T"}), 2);
    ASSERT_EQ(vacuous.reachedTarget({"U"}), -1);

    // The head keeps position 0 and a node without settlers behaves as before.
    gl::CompressorNode plain;
    plain.head = disjunct;
    plain.premises.insert(premise);
    plain.graph[disjunct] = {{premise}};
    ASSERT_EQ(gl::CompressorReachability(plain, {}).reachedTarget({}), 0);
}

// The disjuncts of an or head carry the head's arguments; a head that is no
// or has none, and the settlers add the negated premises.
TEST(compressor, or_head_leaves_and_node_settlers) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    // a, b in N, not(a <= b) => b <= a folds to a, b in N => a <= b or b <= a.
    const std::string totality =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    const std::string companion = ea.orTheoremBuilder.headSwitchOne(totality);
    ASSERT_TRUE(!companion.empty());
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(totality, "single chapter proof", "-1", "-1"));
    ea.orPairsFromHeadSwitch.push_back({totality, companion});
    std::set<std::string> consumed;
    const std::vector<std::string> ors = ea.orTheoremBuilder.constructOrTheoremsFromPairs(consumed);
    ASSERT_EQ(ors.size(), static_cast<std::size_t>(1));
    const std::string orTheorem = ors[0];
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
    const std::string head = ce::disintegrateImplication(
        orTheorem, chain, ea.definitionRegistry().configurations());
    ASSERT_TRUE(head.rfind("(or", 0) == 0);

    std::vector<std::string> leaves = gl::orHeadLeaves(ea.definitionRegistry(), head);
    ASSERT_EQ(leaves.size(), static_cast<std::size_t>(2));
    std::sort(leaves.begin(), leaves.end());
    ASSERT_EQ(leaves[0], std::string("(preorder[1,4,10,9])"));
    ASSERT_EQ(leaves[1], std::string("(preorder[1,4,9,10])"));

    // No or statement: a negated or, an atom, a relation.
    ASSERT_TRUE(gl::orHeadLeaves(ea.definitionRegistry(), "!" + head).empty());
    ASSERT_TRUE(gl::orHeadLeaves(ea.definitionRegistry(), "(in[9,1])").empty());
    ASSERT_TRUE(gl::orHeadLeaves(ea.definitionRegistry(), "(preorder[1,4,9,10])").empty());

    std::vector<std::string> premises;
    for (const auto& link : chain) premises.push_back(std::get<0>(link));
    ASSERT_EQ(premises.size(), static_cast<std::size_t>(3));
    const auto settlers = gl::nodeSettlers(ea.definitionRegistry(), premises, head);
    ASSERT_EQ(settlers.size(), static_cast<std::size_t>(5));
    ASSERT_EQ(settlers[2].original, "!" + premises[0]);
    ASSERT_EQ(settlers[3].original, std::string("!(in[9,1])"));
    ASSERT_EQ(settlers[4].original, std::string("!(in[10,1])"));
    for (const auto& settler : settlers) ASSERT_EQ(settler.validityName, std::string("main"));

    // One exclusion step per disjunct: the theorem's premises, the negation
    // of the other disjunct, the disjunct as the head
    // (D-712).
    const auto steps = gl::orExclusionSteps(ea.definitionRegistry(), premises, head);
    ASSERT_EQ(steps.size(), static_cast<std::size_t>(2));
    const std::vector<std::string> disjuncts = gl::orHeadLeaves(ea.definitionRegistry(), head);
    for (std::size_t i = 0; i < 2; ++i) {
        ASSERT_EQ(steps[i].head, disjuncts[i]);
        ASSERT_EQ(steps[i].premises.size(), static_cast<std::size_t>(4));
        for (std::size_t p = 0; p < 3; ++p) ASSERT_EQ(steps[i].premises[p], premises[p]);
        ASSERT_EQ(steps[i].premises[3], "!" + disjuncts[1 - i]);
        // The step node's settlers hold the other disjunct: reaching it
        // contradicts its seeded negation.
        const auto stepSettlers = gl::nodeSettlers(ea.definitionRegistry(),
            steps[i].premises, steps[i].head);
        ASSERT_EQ(stepSettlers.size(), static_cast<std::size_t>(4));
        ASSERT_EQ(stepSettlers[3].original, disjuncts[1 - i]);
    }
    // A negated disjunct enters the other step's premises without its sign;
    // a head that is no or has no step.
    ASSERT_TRUE(gl::orExclusionSteps(ea.definitionRegistry(), premises, "(preorder[1,4,10,9])").empty());

    // A negated premise settles through its positive form; a plain head adds
    // no disjunct.
    const auto plain = gl::nodeSettlers(ea.definitionRegistry(),
        {"(in[9,1])", "!(preorder[1,4,9,10])"}, "(preorder[1,4,10,9])");
    ASSERT_EQ(plain.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(plain[0].original, std::string("!(in[9,1])"));
    ASSERT_EQ(plain[1].original, std::string("(preorder[1,4,9,10])"));
}

// A cover keeps the exclusions on one or fact and drops every other use of
// the seeded negation (D-713).
TEST(compressor, or_cover_nodes_keep_one_or_facts_exclusions) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string totality =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])"
        "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(preorder[1,4,9,10])(preorder[1,4,10,9])))))";
    const std::string companion = ea.orTheoremBuilder.headSwitchOne(totality);
    ASSERT_TRUE(!companion.empty());
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(totality, "single chapter proof", "-1", "-1"));
    ea.orPairsFromHeadSwitch.push_back({totality, companion});
    std::set<std::string> consumed;
    const std::vector<std::string> ors = ea.orTheoremBuilder.constructOrTheoremsFromPairs(consumed);
    ASSERT_EQ(ors.size(), static_cast<std::size_t>(1));
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
    // The or fact S = d or c of the totality theorem.
    const std::string orFact = ce::disintegrateImplication(
        ors[0], chain, ea.definitionRegistry().configurations());
    const std::vector<std::string> leaves = gl::orHeadLeaves(ea.definitionRegistry(), orFact);
    ASSERT_EQ(leaves.size(), static_cast<std::size_t>(2));
    const std::string d = leaves[0];
    const std::string c = leaves[1];

    // The step node `P, not d => goal` of another or theorem `d or goal`:
    // the exclusion on S gives c, c leads to the goal through T_weak; a
    // second route uses the seeded negation as a premise of T_direct.
    using E = gl::ExpressionWithValidity;
    const E refuter("!" + d, "main");
    const E goal("(in[11,1])", "main");
    gl::CompressorNode step;
    step.originalTheorem = "R";
    step.head = goal;
    step.premises = {E("(in[9,1])", "main"), E("(in[10,1])", "main"), refuter};
    step.graph[E(orFact, "main")] = {{E("T_total", "main"), E("(in[9,1])", "main"), E("(in[10,1])", "main")}};
    step.graph[E("expanded", "main")] = {{E(orFact, "main")}};
    step.graph[E("compact", "main")] = {{E("expanded", "main")}};
    step.graph[E("rule", "main")] = {{E("compact", "main")}};
    step.graph[E(c, "main")] = {{E("rule", "main"), refuter}};
    step.graph[goal] = {{E(c, "main"), E("T_weak", "main")}, {refuter, E("T_direct", "main")}};
    const std::vector<std::string> theorems{"T_total", "T_weak", "T_direct"};

    // The whole step node reaches its goal through either route.
    const gl::CompressorReachability whole(step, theorems);
    ASSERT_TRUE(whole.isDerivable({}));
    ASSERT_TRUE(whole.isDerivable({"T_weak"}));

    const std::vector<gl::OrCover> covers = gl::orCoverNodes(ea.definitionRegistry(), step, d);
    ASSERT_EQ(covers.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(covers[0].orFact, orFact);
    ASSERT_EQ(covers[0].node.head.original, goal.original);
    ASSERT_EQ(covers[0].node.premises.size(), static_cast<std::size_t>(3));
    // The direct use of the seeded negation is gone; the exclusion stays.
    ASSERT_EQ(covers[0].node.graph.at(goal).size(), static_cast<std::size_t>(1));
    ASSERT_EQ(covers[0].node.graph.at(E(c, "main")).size(), static_cast<std::size_t>(1));
    const gl::CompressorReachability cover(covers[0].node, theorems);
    ASSERT_TRUE(cover.isDerivable({}));
    ASSERT_TRUE(cover.isDerivable({"T_direct"}));
    // Only what the exclusion gives may lead on, and the or fact must survive.
    ASSERT_FALSE(cover.isDerivable({"T_weak"}));
    ASSERT_FALSE(cover.isDerivable({"T_total"}));

    // No exclusion on an or fact that holds the disjunct: no cover.
    gl::CompressorNode bare = step;
    bare.graph.erase(E(c, "main"));
    ASSERT_TRUE(gl::orCoverNodes(ea.definitionRegistry(), bare, d).empty());

    // An exclusion on an or fact that does not hold the asked disjunct is no
    // cover of it.
    gl::CompressorNode other = step;
    const E otherRefuter("!(in[12,1])", "main");
    other.premises.insert(otherRefuter);
    other.graph[E(c, "main")] = {{E("rule", "main"), otherRefuter}};
    ASSERT_TRUE(gl::orCoverNodes(ea.definitionRegistry(), other, "(in[12,1])").empty());
}

TEST(compressor, scheduled_threshold_uses_exact_three_quarters_boundary) {
    const auto invalid = gl::tests::testEnvironment("GL_TEST_COMPRESSION_THRESHOLD");
    if (invalid && *invalid == "minimum") gl::CompressionThreshold bad(0, 0);
    if (invalid && *invalid == "received")
        gl::CompressionThreshold bad(std::numeric_limits<size_t>::max(), 50);
    gl::CompressionThreshold peano(0, 50), gauss(32, 50), fta(54, 50);
    ASSERT_EQ(peano.value(), size_t(50));
    ASSERT_EQ(gauss.value(), size_t(64));
    ASSERT_EQ(fta.value(), size_t(108));
    ASSERT_FALSE(peano.ready(49));
    ASSERT_TRUE(peano.ready(50));
    if (invalid && *invalid == "early") peano.record(49, 1);
    if (invalid && *invalid == "survivors") peano.record(50, 51);
    peano.record(50, 37);
    ASSERT_EQ(peano.value(), size_t(50));
    peano.record(50, 38);
    ASSERT_EQ(peano.value(), size_t(100));
    peano.record(100, 74);
    ASSERT_EQ(peano.value(), size_t(100));
    peano.record(100, 75);
    ASSERT_EQ(peano.value(), size_t(200));
    gl::CompressionThreshold odd(0, 51);
    odd.record(51, 38);
    ASSERT_EQ(odd.value(), size_t(51));
    odd.record(51, 39);
    ASSERT_EQ(odd.value(), size_t(102));
    gl::CompressionThreshold large(std::numeric_limits<size_t>::max() / 2, 1);
    if (invalid && *invalid == "doubling") large.record(large.value(), large.value());
    large.record(large.value(), 0);
    ASSERT_EQ(large.value(), (std::numeric_limits<size_t>::max() / 2) * 2);
}

// ---------------------------------------------------------------------------
// The conjecture filter (D-757)
// ---------------------------------------------------------------------------

namespace {
const std::string kFtaChain = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";

// FTA rules the filter tests fire: + cancellation, antisymmetry of <=,
// s(x) = y => x <= y and transitivity of <=.
std::vector<std::string> filterTestRules() {
    return {
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[12](in3[12,10,11,4])(=[9,12]))))",
        kFtaChain + "(>[9,10](preorder[1,4,9,10])(>[](preorder[1,4,10,9])(=[9,10]))))",
        kFtaChain + "(>[9,10](in2[9,10,3])(preorder[1,4,9,10])))",
        kFtaChain + "(>[9,10](preorder[1,4,9,10])(>[11](preorder[1,4,10,11])(preorder[1,4,9,11]))))",
    };
}

// Run one check block for three bursts in compression mode, with or without
// the copied anchor, and report whether it derived its goal, which two of
// the given variables its classes join and which of them its classes join
// with an anchor value.
struct CheckBlockOutcome {
    bool goalDerived = false;
    bool pairFound = false;
    std::string first;
    std::string second;
    std::vector<gl::ForcedValue> forced;
};
CheckBlockOutcome runCheckBlock(gl::tests::ProverFixture& ea, const std::vector<std::string>& facts,
    const std::string& goal, bool withAnchor, const std::vector<std::string>& variables) {
    const std::vector<std::string> rules = filterTestRules();
    const auto& configurations = ea.definitionRegistry().configurations();
    ea.setCompressionMode(true);
    std::vector<std::vector<std::string>> chains(rules.size());
    std::vector<std::string> heads(rules.size());
    for (std::size_t r = 0; r < rules.size(); ++r) {
        std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
        heads[r] = ce::disintegrateImplication(rules[r], chain, configurations);
        for (const auto& entry : chain) chains[r].push_back(std::get<0>(entry));
    }
    std::unique_ptr<gl::TheoremStore> store;
    if (gl::theoremStoreMode() == 1) {
        store = ea.createCompressionTheoremStore();
        store->installCompressionPool(rules, ea.hashRules());
    }
    gl::Memory* block = gl::createIndependentNode(ea, "TestConjectureCheck", facts, goal);
    std::vector<gl::BlockTask> tasks{ gl::BlockTask{ block, nullptr, [&] {
        gl::NodeSetupSeconds seconds;
        gl::seedIndependentNode(ea, *block, rules, chains, heads, rules.size(), store.get(),
            facts, goal, seconds);
        if (withAnchor) ea.gridOperations().handleCheckBlockAnchor(*block, facts);
    } } };
    gl::runBlockTasksInOrder(tasks, gl::scratchArenas().slotCount() - 1, [](unsigned slot) {
        gl::releaseSlotScratch(gl::scratchArenas(), gl::genScratchArenas(), gl::ruleStagings(), slot);
    });
    ea.prove(3, { block });
    block->ensureLoadedForRead(gl::lbdeload::kDeloadDirectory);
    CheckBlockOutcome outcome;
    outcome.goalDerived = gl::redundancyGoalDerived(*block, goal);
    outcome.pairFound = gl::selfCancellingPair(*block, variables, outcome.first, outcome.second);
    outcome.forced = gl::forcedAnchorValues(*block, variables,
        gl::anchorNumberValues(facts.front(), configurations));
    ea.destroyCompressionBlock(block);
    if (store) store->clear();
    ea.setCompressionMode(false);
    return outcome;
}
} // namespace

// The anchor's definition gives its atoms over the anchor's own arguments.
TEST(compressor, anchor_definition_facts_are_the_anchor_atoms) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& registry = ea.definitionRegistry();
    const std::vector<std::string> facts =
        gl::anchorDefinitionFacts(kFtaAnchor, registry.configurations(), registry.entries());
    ASSERT_EQ(facts.size(), static_cast<std::size_t>(4));
    ASSERT_EQ(facts[0], std::string("(NaturalNumbers[1,2,3,4,5])"));
    ASSERT_EQ(facts[1], std::string("(in2[2,6,3])"));
    ASSERT_EQ(facts[2], std::string("(in2[6,7,3])"));
    ASSERT_EQ(facts[3], std::string("(identity[1,8])"));
    const std::vector<std::string> renamed = gl::anchorDefinitionFacts(
        "(AnchorFTA[11,12,13,14,15,16,17,18])", registry.configurations(), registry.entries());
    ASSERT_EQ(renamed.size(), static_cast<std::size_t>(4));
    ASSERT_EQ(renamed[1], std::string("(in2[12,16,13])"));
    ASSERT_EQ(renamed[2], std::string("(in2[16,17,13])"));
}

// A judged conjecture has one check per premise and one self-cancelling check;
// an anchor bridge and a conjecture with a compound premise have none.
TEST(compressor, redundancy_checks_cover_every_premise_and_the_cancellation) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::vector<std::string> anchorFacts = { "(in2[2,6,3])" };
    // x + y = z, u + y = z => x <= u
    const std::string pair = kFtaChain
        + "(>[9,10,11](in3[9,10,11,4])(>[12](in3[12,10,11,4])(preorder[1,4,9,12]))))";
    const std::string bridge = kFtaChain + "(AnchorGauss[1,2,3,4,5,6,7,8]))";
    // x + p = z for some p => x <= z: an existence premise is compound.
    const std::string compound = kFtaChain
        + "(>[9,11]!(>[13](in[13,1])!(in3[9,13,11,4]))(preorder[1,4,9,11])))";
    // x in N, 1 <= y => there is z that is no remainder of x by y (FTA2's
    // supplied row 16): atom premises, an existence conclusion.
    const std::string existence = kFtaChain
        + "(>[9](in[9,1])(>[10](preorder[1,4,6,10])!(>[11](in[11,1])!(remainder[1,4,5,9,10,11])))))";
    ASSERT_TRUE(gl::isAnchorBridge(bridge, configurations));
    ASSERT_FALSE(gl::isAnchorBridge(pair, configurations));

    const std::vector<gl::RedundancyCheck> checks =
        gl::redundancyChecks({ bridge, pair, compound, existence }, configurations, anchorFacts);
    ASSERT_EQ(checks.size(), static_cast<std::size_t>(3));
    for (const gl::RedundancyCheck& check : checks) ASSERT_EQ(check.conjecture, static_cast<std::size_t>(1));
    ASSERT_TRUE(checks[0].kind == gl::ConjectureCheckKind::redundantPremise);
    ASSERT_TRUE((checks[0].facts == std::vector<std::string>{ kFtaAnchor, "(in2[2,6,3])", "(in3[12,10,11,4])" }));
    ASSERT_EQ(checks[0].goal, std::string("(in3[9,10,11,4])"));
    ASSERT_TRUE(checks[0].variables.empty());
    ASSERT_TRUE((checks[1].facts == std::vector<std::string>{ kFtaAnchor, "(in2[2,6,3])", "(in3[9,10,11,4])" }));
    ASSERT_EQ(checks[1].goal, std::string("(in3[12,10,11,4])"));
    ASSERT_TRUE(checks[2].kind == gl::ConjectureCheckKind::selfCancelling);
    ASSERT_TRUE((checks[2].facts == std::vector<std::string>{ kFtaAnchor, "(in2[2,6,3])",
        "(in3[9,10,11,4])", "(in3[12,10,11,4])" }));
    ASSERT_EQ(checks[2].goal, std::string("(preorder[1,4,9,12])"));
    ASSERT_TRUE((checks[2].variables == std::vector<std::string>{ "9", "10", "11", "12" }));
}

// A check block derives 1 <= y from 2 <= y only with the copied anchor: the
// rule s(x) = y => x <= y must bind x to the anchor's 1.
TEST(compressor, check_block_anchor_lets_lemma_variables_bind_anchor_values) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& registry = ea.definitionRegistry();
    std::vector<std::string> facts = { kFtaAnchor };
    for (const std::string& atom :
         gl::anchorDefinitionFacts(kFtaAnchor, registry.configurations(), registry.entries()))
        facts.push_back(atom);
    facts.push_back("(preorder[1,4,7,9])");
    const std::string goal = "(preorder[1,4,6,9])";
    ASSERT_TRUE(runCheckBlock(ea, facts, goal, true, { "9" }).goalDerived);
    ASSERT_FALSE(runCheckBlock(ea, facts, goal, false, { "9" }).goalDerived);
}

// The classes of a self-cancelling check join two of the conjecture's
// variables; a class joining a variable with no other variable is no pair.
TEST(compressor, self_cancelling_pair_reads_the_check_block_classes) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> facts = { kFtaAnchor, "(in3[9,10,11,4])", "(in3[12,10,11,4])" };
    const CheckBlockOutcome joined =
        runCheckBlock(ea, facts, "(preorder[1,4,9,12])", true, { "9", "10", "11", "12" });
    ASSERT_TRUE(joined.pairFound);
    ASSERT_EQ(joined.first, std::string("12"));
    ASSERT_EQ(joined.second, std::string("9"));
    // The pair is read from the classes: the goal x <= u itself is not
    // derived, since no rule gives x <= x.
    ASSERT_FALSE(joined.goalDerived);
    // x + y = z and u + v = z share only the result: no equality.
    const std::vector<std::string> apart = { kFtaAnchor, "(in3[9,10,11,4])", "(in3[12,13,11,4])" };
    ASSERT_FALSE(runCheckBlock(ea, apart, "(preorder[1,4,9,12])", true,
        { "9", "10", "11", "12", "13" }).pairFound);
}

// The anchor's number arguments are those at its `(1)` slots: 0, 1 and 2 of
// AnchorFTA, 0 and 1 of AnchorPeano, under any argument names.
TEST(compressor, anchor_number_values_are_the_number_slots) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    ASSERT_TRUE((gl::anchorNumberValues(kFtaAnchor, configurations)
        == std::vector<std::string>{ "2", "6", "7" }));
    ASSERT_TRUE((gl::anchorNumberValues("(AnchorFTA[11,12,13,14,15,16,17,18])", configurations)
        == std::vector<std::string>{ "12", "16", "17" }));
    ASSERT_TRUE((gl::anchorNumberValues("(AnchorPeano[1,2,3,4,5,6])", configurations)
        == std::vector<std::string>{ "2", "6" }));
    // Negative coverage, run by hand: an anchor without a configuration
    // asserts.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_FORCED_ANCHOR_VALUES");
    if (invalid && *invalid == "anchor") (void)gl::anchorNumberValues("(AnchorNone[1,2])", configurations);
}

// A full check whose classes join variables with the anchor's 0 forces them:
// x + y = z, 0 + y = z and u + y = z make x, u and 0 one class. The same
// class holds the pair x, u that the self-cancelling test reads. Without the
// copied anchor no rule binds a variable to the anchor's 0, and a class
// without an anchor value forces nothing.
TEST(compressor, forced_anchor_values_read_the_check_block_classes) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> facts =
        { kFtaAnchor, "(in3[9,10,11,4])", "(in3[2,10,11,4])", "(in3[12,10,11,4])" };
    const std::vector<std::string> variables = { "9", "10", "11", "12" };
    const CheckBlockOutcome forced = runCheckBlock(ea, facts, "(preorder[1,4,9,12])", true, variables);
    ASSERT_EQ(forced.forced.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(forced.forced[0].variable, std::string("12"));
    ASSERT_EQ(forced.forced[0].value, std::string("2"));
    ASSERT_EQ(forced.forced[1].variable, std::string("9"));
    ASSERT_EQ(forced.forced[1].value, std::string("2"));
    ASSERT_TRUE(forced.pairFound);

    const CheckBlockOutcome uncopied = runCheckBlock(ea, facts, "(preorder[1,4,9,12])", false, variables);
    ASSERT_TRUE(uncopied.forced.empty());
    ASSERT_TRUE(uncopied.pairFound);

    const std::vector<std::string> pair = { kFtaAnchor, "(in3[9,10,11,4])", "(in3[12,10,11,4])" };
    const CheckBlockOutcome unforced = runCheckBlock(ea, pair, "(preorder[1,4,9,12])", true, variables);
    ASSERT_TRUE(unforced.forced.empty());
    ASSERT_TRUE(unforced.pairFound);

    // Negative coverage, run by hand: no variables, or a variable that is an
    // anchor argument, asserts.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_FORCED_ANCHOR_VALUES");
    if (invalid && *invalid == "variables") (void)gl::forcedAnchorValues(ea.body, {}, { "2" });
    if (invalid && *invalid == "overlap") (void)gl::forcedAnchorValues(ea.body, { "2" }, { "2" });
}

// Only a positive equality between a conjecture variable and an anchor value,
// in either orientation, links a variable to the anchor.
TEST(compressor, equates_variable_with_anchor_value_takes_either_orientation) {
    const std::vector<std::string> variables = { "9", "10", "11", "12" };
    const std::vector<std::string> anchorValues = { "2", "6", "7" };
    ASSERT_TRUE(gl::equatesVariableWithAnchorValue("(=[9,2])", variables, anchorValues));
    ASSERT_TRUE(gl::equatesVariableWithAnchorValue("(=[2,9])", variables, anchorValues));
    ASSERT_TRUE(gl::equatesVariableWithAnchorValue("(=[12,6])", variables, anchorValues));
    ASSERT_TRUE(gl::equatesVariableWithAnchorValue("(=[7,10])", variables, anchorValues));
    ASSERT_FALSE(gl::equatesVariableWithAnchorValue("!(=[9,2])", variables, anchorValues));
    ASSERT_FALSE(gl::equatesVariableWithAnchorValue("(=[9,12])", variables, anchorValues));
    ASSERT_FALSE(gl::equatesVariableWithAnchorValue("(=[2,6])", variables, anchorValues));
    ASSERT_FALSE(gl::equatesVariableWithAnchorValue("(=[9,4])", variables, anchorValues));
    ASSERT_FALSE(gl::equatesVariableWithAnchorValue("(=[13,2])", variables, anchorValues));
    ASSERT_FALSE(gl::equatesVariableWithAnchorValue("(preorder[1,4,9,2])", variables, anchorValues));
    ASSERT_FALSE(gl::equatesVariableWithAnchorValue("!(>[13](in[13,1])!(=[13,2]))", variables, anchorValues));
    ASSERT_FALSE(gl::equatesVariableWithAnchorValue("(=[9,2])", variables, {}));
    // Negative coverage, run by hand: an equality with three sides asserts.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_FORCED_ANCHOR_VALUES");
    if (invalid && *invalid == "equality")
        (void)gl::equatesVariableWithAnchorValue("(=[9,2,6])", variables, anchorValues);
}

// The filter drops a cancellation pair, an antisymmetric pair and a
// conjecture with a redundant constant bound; it keeps B9 and an anchor
// bridge.
TEST(compressor, conjecture_filter_drops_redundant_and_self_cancelling_rows) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string pairRow = kFtaChain
        + "(>[9,10,11](in3[9,10,11,4])(>[12](in3[12,10,11,4])(preorder[1,4,9,12]))))";
    const std::string antisymmetricRow = kFtaChain
        + "(>[9,10](preorder[1,4,9,10])(>[](preorder[1,4,10,9])!(=[9,2]))))";
    const std::string boundRow = kFtaChain
        + "(>[9](preorder[1,4,7,9])(>[](preorder[1,4,6,9])!(=[9,2]))))";
    // B9: x * y = z, u * y = v, 1 <= y, z <= v => x <= u
    const std::string b9Row = kFtaChain
        + "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[12,10,13,5])(>[](preorder[1,4,6,10])"
          "(>[](preorder[1,4,11,13])(preorder[1,4,9,12]))))))";
    const std::string bridge = kFtaChain + "(AnchorGauss[1,2,3,4,5,6,7,8]))";
    std::vector<gl::RedundantConjecture> dropped;
    std::vector<std::vector<gl::ForcedValue>> forced;
    const std::vector<std::string> kept = gl::filterRedundantConjectures(ea,
        { pairRow, antisymmetricRow, boundRow, b9Row, bridge }, filterTestRules(), 3, dropped, forced);
    ASSERT_TRUE((kept == std::vector<std::string>{ b9Row, bridge }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(3));
    ASSERT_EQ(dropped[0].conjecture, pairRow);
    ASSERT_EQ(dropped[0].reason, std::string("equal 12 9"));
    ASSERT_EQ(dropped[1].conjecture, antisymmetricRow);
    ASSERT_EQ(dropped[1].reason, std::string("equal 10 9"));
    ASSERT_EQ(dropped[2].conjecture, boundRow);
    ASSERT_EQ(dropped[2].reason, std::string("premise (preorder[1,4,6,9])"));
    // No premise set forces a variable to an anchor value.
    ASSERT_EQ(forced.size(), static_cast<std::size_t>(5));
    for (const std::vector<gl::ForcedValue>& values : forced) ASSERT_TRUE(values.empty());
}

namespace {
// FTA rows whose premises force x to the anchor's 0: x + y = z and
// 0 + y = z (rule 1 of filterTestRules); with u + y = z, u too.
const std::string kForcedPremises = kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](in3[2,10,11,4])";
const std::string kForcedHeadRow = kForcedPremises + "(=[9,2]))))";
const std::string kForcedReversedRow = kForcedPremises + "(=[2,9]))))";
const std::string kForcedNegatedRow = kForcedPremises + "!(=[9,2]))))";
const std::string kForcedOtherRow = kForcedPremises + "(preorder[1,4,9,10]))))";
// y = 0: an equality of a variable the check does not find forced.
const std::string kForcedOtherVariableRow = kForcedPremises + "(=[10,2]))))";
// x <= z written as an existence: a compound head, so no check of its own.
const std::string kForcedCompoundRow = kForcedPremises + "!(>[12](in[12,1])!(in3[9,12,11,4]))" + ")))";
const std::string kForcedPairPremises = kForcedPremises + "(>[12](in3[12,10,11,4])";
const std::string kForcedPairHeadRow = kForcedPairPremises + "(=[9,2])))))";
const std::string kForcedPairOtherRow = kForcedPairPremises + "(preorder[1,4,9,12])))))";
} // namespace

// A forced conjecture stays only when its head equates one of its variables
// with an anchor value, in either orientation, also for a variable the check
// did not find forced; any other head drops it as forced. A class {x, u, 0}
// keeps "premises => x = 0", which the self-cancelling pair x, u would drop,
// and drops "premises => x <= u" as forced, not as equal.
TEST(compressor, conjecture_filter_keeps_only_the_forced_equality_of_forced_premises) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    std::vector<gl::RedundantConjecture> dropped;
    std::vector<std::vector<gl::ForcedValue>> forced;
    const std::vector<std::string> kept = gl::filterRedundantConjectures(ea,
        { kForcedHeadRow, kForcedReversedRow, kForcedOtherRow, kForcedPairHeadRow, kForcedPairOtherRow,
          kForcedOtherVariableRow },
        filterTestRules(), 3, dropped, forced);
    ASSERT_TRUE((kept == std::vector<std::string>{ kForcedHeadRow, kForcedReversedRow, kForcedPairHeadRow,
        kForcedOtherVariableRow }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(dropped[0].conjecture, kForcedOtherRow);
    ASSERT_EQ(dropped[0].reason, std::string("forced 9 2"));
    ASSERT_EQ(dropped[1].conjecture, kForcedPairOtherRow);
    ASSERT_EQ(dropped[1].reason, std::string("forced 12 2"));
    ASSERT_EQ(forced.size(), static_cast<std::size_t>(6));
    ASSERT_EQ(forced[0].size(), static_cast<std::size_t>(1));
    ASSERT_EQ(forced[0][0].variable, std::string("9"));
    ASSERT_EQ(forced[0][0].value, std::string("2"));
    ASSERT_FALSE(forced[3].empty());
    ASSERT_EQ(forced[4].size(), static_cast<std::size_t>(2));
    ASSERT_EQ(forced[5].size(), static_cast<std::size_t>(1));
    ASSERT_EQ(forced[5][0].variable, std::string("9"));
}

// A kept forced conjecture is not judged for self-cancellation at all: beside
// the forced class {x, 0}, the pair u, w of u + y' = z', w + y' = z' (a class
// without an anchor value) keeps "premises => x = 0" too, and "premises =>
// x <= u" goes as forced, not as equal.
TEST(compressor, conjecture_filter_keeps_a_forced_equality_beside_a_pair_without_an_anchor_value) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string premises = kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](in3[2,10,11,4])"
        "(>[12,13,14](in3[12,13,14,4])(>[15](in3[15,13,14,4])";
    const std::string headRow = premises + "(=[9,2]))))))";
    const std::string otherRow = premises + "(preorder[1,4,9,12]))))))";
    std::vector<gl::RedundantConjecture> dropped;
    std::vector<std::vector<gl::ForcedValue>> forced;
    const std::vector<std::string> kept =
        gl::filterRedundantConjectures(ea, { headRow, otherRow }, filterTestRules(), 3, dropped, forced);
    ASSERT_TRUE((kept == std::vector<std::string>{ headRow }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(dropped[0].conjecture, otherRow);
    ASSERT_EQ(dropped[0].reason, std::string("forced 9 2"));
}

// Contradictory facts are read before the forced test: x + y = z, 0 + y = z
// force x = 0 against the premise x != 0, and the conjecture goes as
// contradictory with no forced pair recorded.
TEST(compressor, conjecture_filter_reads_contradictory_facts_before_the_forced_test) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string row = kForcedPremises + "(>[]!(=[9,2])(preorder[1,4,9,10])))))";
    std::vector<gl::RedundantConjecture> dropped;
    std::vector<std::vector<gl::ForcedValue>> forced;
    const std::vector<std::string> kept =
        gl::filterRedundantConjectures(ea, { row }, filterTestRules(), 3, dropped, forced);
    ASSERT_TRUE(kept.empty());
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(dropped[0].reason, std::string("contradictory premises"));
    ASSERT_EQ(forced.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(forced[0].empty());
}

// ---------------------------------------------------------------------------
// The conjecture filter's fewer-premise test (D-766)
// ---------------------------------------------------------------------------

namespace {
// The declared commutative operators of FTA1: + and * at anchor positions 4
// and 5.
const std::vector<int16_t> kFtaCommutative = { 4, 5 };
// a + b = c, 1 <= b => a < c
const std::string kSubsumer = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,10])(strictOrder[1,4,9,11]))))";
// a + b = c, 1 <= c => a < c (false, which the test does not read)
const std::string kOtherSubsumer = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,11])(strictOrder[1,4,9,11]))))";
// a + b = c, 1 <= b, 1 <= c => a < c
const std::string kSubsumed = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,10])(>[](preorder[1,4,6,11])"
      "(strictOrder[1,4,9,11])))))";
// a + b = c, 1 <= b, 1 <= c, 2 <= c => a < c
const std::string kSubsumedTwice = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,10])(>[](preorder[1,4,6,11])"
      "(>[](preorder[1,4,7,11])(strictOrder[1,4,9,11]))))))";

// The chain of atoms of a conjecture the test is known to read.
gl::AtomChainConjecture atomChain(const ce::CoreExpressionMap& configurations, const std::string& row,
    const std::vector<int16_t>& commutative) {
    gl::AtomChainConjecture shape;
    ASSERT_TRUE(gl::readAtomChainConjecture(row, configurations, commutative, shape));
    return shape;
}
} // namespace

// A chain of atoms gives its anchor, premises, head, variables and the twin of
// every atom over a declared commutative operator; a compound premise or
// head, or an anchor bridge, is no chain.
TEST(compressor, read_atom_chain_conjecture_reads_premises_head_and_commutative_twins) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    // a + b = c, ¬(c · c = a), s(a) = d, a + a = e => ¬(b · a = c)
    const std::string row = kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[]!(in3[11,11,9,5])"
        "(>[12](in2[9,12,3])(>[13](in3[9,9,13,4])!(in3[10,9,11,5]))))))";
    gl::AtomChainConjecture shape;
    ASSERT_TRUE(gl::readAtomChainConjecture(row, configurations, kFtaCommutative, shape));
    ASSERT_EQ(shape.anchor, kFtaAnchor);
    ASSERT_TRUE((shape.premises == std::vector<std::string>{ "(in3[9,10,11,4])", "!(in3[11,11,9,5])",
        "(in2[9,12,3])", "(in3[9,9,13,4])" }));
    // s(a) = d has one input; one name at both inputs has no other spelling.
    ASSERT_TRUE((shape.premiseTwins == std::vector<std::string>{ "(in3[10,9,11,4])", "", "", "" }));
    ASSERT_EQ(shape.head, std::string("!(in3[10,9,11,5])"));
    ASSERT_EQ(shape.headTwin, std::string("!(in3[9,10,11,5])"));
    ASSERT_TRUE((shape.variables == std::vector<std::string>{ "9", "10", "11", "12", "13" }));

    // Without declared commutative operators no atom has a twin.
    const gl::AtomChainConjecture plain = atomChain(configurations, row, {});
    ASSERT_TRUE((plain.premiseTwins == std::vector<std::string>{ "", "", "", "" }));
    ASSERT_TRUE(plain.headTwin.empty());
    // Only + declared: the product has no twin.
    ASSERT_TRUE(atomChain(configurations, row, { 4 }).headTwin.empty());

    // Only in3 has a twin. residual[n,m,p,+] is defined as p + m = n: two
    // inputs, one output and the operation + at its fourth slot, the shape
    // of in3, but n and m do not trade places.
    const auto residualConfig = configurations.find("residual");
    ASSERT_TRUE(residualConfig != configurations.end());
    int operationSlot = -1;
    ASSERT_TRUE(ce::twoInputOperationSlot(residualConfig->second.arity,
        residualConfig->second.inputIndices.data(), static_cast<int>(residualConfig->second.inputIndices.size()),
        residualConfig->second.outputIndices.data(), static_cast<int>(residualConfig->second.outputIndices.size()),
        operationSlot));
    ASSERT_EQ(operationSlot, 3);
    // residual(a, b, c), a + b = d => residual(b, a, c)
    const std::string residualRow = kFtaChain
        + "(>[9,10,11](residual[9,10,11,4])(>[12](in3[9,10,12,4])(residual[10,9,11,4]))))";
    const gl::AtomChainConjecture residual = atomChain(configurations, residualRow, kFtaCommutative);
    ASSERT_TRUE((residual.premiseTwins == std::vector<std::string>{ "", "(in3[10,9,12,4])" }));
    ASSERT_TRUE(residual.headTwin.empty());

    // No chain of atoms: the shape stays as it was.
    gl::AtomChainConjecture untouched;
    untouched.head = "(kept)";
    const std::string bridge = kFtaChain + "(AnchorGauss[1,2,3,4,5,6,7,8]))";
    const std::string compoundPremise = kFtaChain
        + "(>[9,11]!(>[13](in[13,1])!(in3[9,13,11,4]))(preorder[1,4,9,11])))";
    const std::string compoundHead = kFtaChain
        + "(>[9](in[9,1])(>[10](preorder[1,4,6,10])!(>[11](in[11,1])!(remainder[1,4,5,9,10,11])))))";
    ASSERT_FALSE(gl::readAtomChainConjecture(bridge, configurations, kFtaCommutative, untouched));
    ASSERT_FALSE(gl::readAtomChainConjecture(compoundPremise, configurations, kFtaCommutative, untouched));
    ASSERT_FALSE(gl::readAtomChainConjecture(compoundHead, configurations, kFtaCommutative, untouched));
    ASSERT_EQ(untouched.head, std::string("(kept)"));
    ASSERT_TRUE(untouched.premises.empty());

    // Negative coverage, run by hand: positions out of order, or a chain
    // without its anchor, assert.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_SUBSUMED_CONJECTURES");
    if (invalid && *invalid == "positions")
        (void)gl::readAtomChainConjecture(row, configurations, { 5, 4 }, untouched);
    if (invalid && *invalid == "anchor")
        (void)gl::readAtomChainConjecture("(>[9,10](in2[9,10,3])(in2[9,10,3]))", configurations, {}, untouched);
}

// A conjecture subsumes one with more premises under a one-to-one renaming of
// its variables that maps its head onto the other's head and each premise onto
// one of the other's premises, in any order and up to the commutative twin.
TEST(compressor, conjecture_subsumes_one_to_one_up_to_premise_order_and_twins) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const auto subsumes = [&](const std::string& fewer, const std::string& more,
                              const std::vector<int16_t>& commutative) {
        return gl::conjectureSubsumes(atomChain(configurations, fewer, commutative),
            atomChain(configurations, more, commutative));
    };
    // A subset of the premises with the same head.
    ASSERT_TRUE(subsumes(kSubsumer, kSubsumed, kFtaCommutative));
    ASSERT_TRUE(subsumes(kSubsumer, kSubsumedTwice, {}));
    ASSERT_TRUE(subsumes(kSubsumed, kSubsumedTwice, {}));
    // Other names, other premise order: 1 <= b, a + b = c, 2 <= c => a < c.
    const std::string renamed = kFtaChain
        + "(>[9](preorder[1,4,6,9])(>[10,11](in3[10,9,11,4])(>[](preorder[1,4,7,11])"
          "(strictOrder[1,4,10,11])))))";
    ASSERT_TRUE(subsumes(kSubsumer, renamed, {}));
    // The commutative twin of a premise: a + b = c, 1 <= a, 2 <= c => b < c
    // is b + a = c, 1 <= a, 2 <= c => b < c, a weakening of kSubsumer.
    const std::string swappedPremise = kFtaChain
        + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,9])(>[](preorder[1,4,7,11])"
          "(strictOrder[1,4,10,11])))))";
    ASSERT_TRUE(subsumes(kSubsumer, swappedPremise, kFtaCommutative));
    ASSERT_FALSE(subsumes(kSubsumer, swappedPremise, {}));
    // The commutative twin of the head: s(a) = b => a + 1 = b subsumes
    // s(a) = b, 1 <= a => 1 + a = b.
    const std::string successor = kFtaChain + "(>[9,10](in2[9,10,3])(in3[9,6,10,4])))";
    const std::string swappedHead = kFtaChain
        + "(>[9,10](in2[9,10,3])(>[](preorder[1,4,6,9])(in3[6,9,10,4]))))";
    ASSERT_TRUE(subsumes(successor, swappedHead, kFtaCommutative));
    ASSERT_FALSE(subsumes(successor, swappedHead, {}));
    // No twin for residual: residual(n, m, p) => m <= n does not reach
    // residual(x, y, z), 1 <= z => x <= y, which only exchanging the inputs
    // n and m would give.
    const std::string residualFewer = kFtaChain + "(>[9,10,11](residual[9,10,11,4])(preorder[1,4,10,9])))";
    const std::string residualMore = kFtaChain
        + "(>[9,10,11](residual[9,10,11,4])(>[](preorder[1,4,6,11])(preorder[1,4,9,10]))))";
    ASSERT_FALSE(subsumes(residualFewer, residualMore, kFtaCommutative));

    // Not fewer premises: a conjecture never subsumes itself or a renaming.
    ASSERT_FALSE(subsumes(kSubsumer, kSubsumer, kFtaCommutative));
    ASSERT_FALSE(subsumes(kSubsumed, kSubsumer, kFtaCommutative));
    // Another head, or the head's negation.
    const std::string otherHead = kFtaChain
        + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,10])(>[](preorder[1,4,6,11])"
          "(preorder[1,4,9,11])))))";
    ASSERT_FALSE(subsumes(kSubsumer, otherHead, kFtaCommutative));
    const std::string negatedHead = kFtaChain
        + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,10])(>[](preorder[1,4,6,11])"
          "!(strictOrder[1,4,9,11])))))";
    ASSERT_FALSE(subsumes(kSubsumer, negatedHead, kFtaCommutative));
    // One-to-one: x + y = z, u + v = w => x <= w maps onto a + b = c,
    // 1 <= a, 2 <= c => a <= c only by sending u to a as well.
    const std::string twoSums = kFtaChain
        + "(>[9,10,11](in3[9,10,11,4])(>[12,13,14](in3[12,13,14,4])(preorder[1,4,9,14]))))";
    const std::string oneSum = kFtaChain
        + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,9])(>[](preorder[1,4,7,11])"
          "(preorder[1,4,9,11])))))";
    ASSERT_FALSE(subsumes(twoSums, oneSum, kFtaCommutative));
    // Anchor arguments are constants: s(a) = b => a <= b does not reach
    // s(0) = a, 2 <= a => 0 <= a by sending a to 0, and s(0) = a => 0 <= a
    // does not reach s(b) = a, 2 <= a => b <= a by sending 0 to b.
    const std::string variableSuccessor = kFtaChain + "(>[9,10](in2[9,10,3])(preorder[1,4,9,10])))";
    const std::string zeroSuccessor = kFtaChain
        + "(>[9](in2[2,9,3])(>[](preorder[1,4,7,9])(preorder[1,4,2,9]))))";
    ASSERT_FALSE(subsumes(variableSuccessor, zeroSuccessor, kFtaCommutative));
    const std::string zeroOnly = kFtaChain + "(>[9](in2[2,9,3])(preorder[1,4,2,9])))";
    const std::string variableTwoPremises = kFtaChain
        + "(>[9,10](in2[10,9,3])(>[](preorder[1,4,7,9])(preorder[1,4,10,9]))))";
    ASSERT_FALSE(subsumes(zeroOnly, variableTwoPremises, kFtaCommutative));
    ASSERT_TRUE(subsumes(variableSuccessor, variableTwoPremises, kFtaCommutative));
    // Another anchor.
    const std::string gauss = "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,10])(strictOrder[1,4,9,11]))))";
    ASSERT_FALSE(gl::conjectureSubsumes(atomChain(configurations, gauss, {}),
        atomChain(configurations, kSubsumed, {})));
}

// The fewer-premise test drops every conjecture a kept conjecture with fewer
// premises subsumes, citing the first such conjecture in list order; a chain
// drops every longer member; a supplied conjecture is never dropped but
// subsumes; a conjecture that is no chain of atoms takes no part.
TEST(compressor, drop_subsumed_conjectures_cites_the_first_kept_subsumer_and_spares_supplied_rows) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::string bridge = kFtaChain + "(AnchorGauss[1,2,3,4,5,6,7,8]))";
    const std::string compound = kFtaChain
        + "(>[9,11]!(>[13](in[13,1])!(in3[9,13,11,4]))(preorder[1,4,9,11])))";
    const std::vector<std::string> conjectures =
        { kSubsumed, kSubsumedTwice, kOtherSubsumer, kSubsumer, compound, bridge };

    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept =
        gl::dropSubsumedConjectures(conjectures, {}, configurations, kFtaCommutative, dropped);
    ASSERT_TRUE((kept == std::vector<std::string>{ kOtherSubsumer, kSubsumer, compound, bridge }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(dropped[0].conjecture, kSubsumed);
    ASSERT_EQ(dropped[0].reason, "subsumed " + kOtherSubsumer);
    // Subsumed through kSubsumed too, which is dropped: it cites a kept one.
    ASSERT_EQ(dropped[1].conjecture, kSubsumedTwice);
    ASSERT_EQ(dropped[1].reason, "subsumed " + kOtherSubsumer);

    // Supplied, kSubsumed stays and, first in list order, drops
    // kSubsumedTwice.
    std::vector<gl::RedundantConjecture> withSupplied;
    const std::vector<std::string> keptSupplied = gl::dropSubsumedConjectures(conjectures,
        { kSubsumed }, configurations, kFtaCommutative, withSupplied);
    ASSERT_TRUE((keptSupplied == std::vector<std::string>{ kSubsumed, kOtherSubsumer, kSubsumer, compound,
        bridge }));
    ASSERT_EQ(withSupplied.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(withSupplied[0].conjecture, kSubsumedTwice);
    ASSERT_EQ(withSupplied[0].reason, "subsumed " + kSubsumed);

    // Nothing subsumes anything: the list stays.
    std::vector<gl::RedundantConjecture> none;
    ASSERT_TRUE((gl::dropSubsumedConjectures({ kSubsumer, kOtherSubsumer, compound }, {}, configurations,
        kFtaCommutative, none) == std::vector<std::string>{ kSubsumer, kOtherSubsumer, compound }));
    ASSERT_TRUE(none.empty());

    // Negative coverage, run by hand: a result list that is not empty asserts.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_SUBSUMED_CONJECTURES");
    if (invalid && *invalid == "dropped")
        (void)gl::dropSubsumedConjectures(conjectures, {}, configurations, kFtaCommutative, withSupplied);
}

// The call site, pass 1 of the conjecture filter: a supplied conjecture
// survives the fewer-premise test, an unsupplied one with the same text goes;
// a supplied conjecture that is not one of the batch's conjectures asserts
// before any check block runs. No fact file reaches the fixture, so the
// counterexample filter judges nothing.
TEST(compressor, ce_filter_only_spares_supplied_conjectures_from_the_fewer_premise_test) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.skip_ce_filter = false;
    ea.parameters.mirror_refutation = false;
    ea.parameters.redundancy_filter_hash_bursts = 3;
    const auto directory = std::filesystem::path(".debug") / "ce_filter_only_supplied";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    ea.setFilteredConjecturesDirectory(directory);
    const std::vector<std::string> conjectures = { kSubsumed, kSubsumer };
    ASSERT_TRUE((ea.runCeFilterOnly(conjectures, filterTestRules(), {}, { kSubsumed })
        == std::vector<std::string>{ kSubsumed, kSubsumer }));
    ASSERT_TRUE((ea.runCeFilterOnly(conjectures, filterTestRules(), {}, {})
        == std::vector<std::string>{ kSubsumer }));
    // Negative coverage, run by hand: a supplied conjecture outside the
    // batch's conjectures asserts.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_SUBSUMED_CONJECTURES");
    if (invalid && *invalid == "supplied")
        (void)ea.runCeFilterOnly(conjectures, filterTestRules(), {}, { kOtherSubsumer });
    std::filesystem::remove_all(directory);
}

namespace {
// FTA rows of the pass-2 tests: x + y = z and u + y = z make x and u equal
// (rule 1 of filterTestRules), so every row with both premises cancels.
const std::string kPairRow = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[12](in3[12,10,11,4])(preorder[1,4,9,12]))))";
const std::string kPairHead = "(preorder[1,4,9,12])";
const std::string kPairKey1 = "(in3[9,10,11,4])";
const std::string kPairKey2 = "(in3[12,10,11,4])";

// The block a premise chain ends in, walked from the root like the grid
// registers it; nullptr when a step is missing.
gl::Memory* chainBlock(gl::tests::ProverFixture& ea, const std::vector<std::string>& keys) {
    gl::Memory* block = &ea.body;
    for (const std::string& key : keys) {
        if (block == nullptr) return nullptr;
        block = ea.simpleMapStore.findChild(block, key);
    }
    return block;
}
} // namespace

// An open conjecture has an active goal block, no settlement waiting in the
// block's inbox and its head's goal row at main; a cold goal block is read
// and left cold.
TEST(compressor, conjecture_open_reads_activity_inbox_and_goal_row) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.proofGridBuilder.addTheoremToMemory(kPairRow, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* goalLB = chainBlock(ea, { kFtaAnchor, kPairKey1, kPairKey2 });
    ASSERT_TRUE(goalLB != nullptr);
    ASSERT_TRUE(goalLB->isActive);
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(kPairRow));

    // A settlement waiting in the inbox: the negated head closes the goal as
    // proved, the head itself as disproved.
    const std::string negatedHead = "!" + kPairHead;
    goalLB->pendingDisprovedGoals.mint(gl::StrSpan(negatedHead));
    ASSERT_FALSE(ea.theoremPublisher.conjectureOpen(kPairRow));
    goalLB->pendingDisprovedGoals.resetToFresh();
    goalLB->pendingDisprovedGoals.mint(gl::StrSpan(kPairHead));
    ASSERT_FALSE(ea.theoremPublisher.conjectureOpen(kPairRow));
    goalLB->pendingDisprovedGoals.resetToFresh();
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(kPairRow));

    // A cold goal block is reloaded for the name lookup and released again.
    std::filesystem::create_directories(gl::lbdeload::kDeloadDirectory);
    goalLB->deloadStaticContainersRaw(gl::lbdeload::kDeloadDirectory);
    ASSERT_FALSE(goalLB->lbMemory.manager.resident());
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(kPairRow));
    ASSERT_FALSE(goalLB->lbMemory.manager.resident());
    goalLB->ensureLoaded(gl::lbdeload::kDeloadDirectory);

    // A closed goal row.
    const gl::NameId headId = goalLB->nameMap.lookup(kPairHead);
    ASSERT_TRUE(headId != 0);
    goalLB->intToBeProved.eraseSet(gl::packStatementKey(headId, gl::NameMap::MAIN_ID));
    ASSERT_FALSE(ea.theoremPublisher.conjectureOpen(kPairRow));

    // An inactive goal block.
    const std::string otherRow = kFtaChain + "(>[9](preorder[1,4,7,9])(>[](preorder[1,4,6,9])!(=[9,2]))))";
    ea.proofGridBuilder.addTheoremToMemory(otherRow, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* otherLB = chainBlock(ea, { kFtaAnchor, "(preorder[1,4,7,9])", "(preorder[1,4,6,9])" });
    ASSERT_TRUE(otherLB != nullptr);
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(otherRow));
    otherLB->isActive = false;
    ASSERT_FALSE(ea.theoremPublisher.conjectureOpen(otherRow));
}

// Retirement closes the goal through the settled-goal inbox like a subsumed
// companion: the twins switch off at once, the goal row goes at the goal
// block's drain, nothing is published; a longer conjecture whose chain runs
// through the goal block stays open and keeps the block active.
TEST(compressor, retire_useless_conjecture_closes_its_goal_without_a_theorem) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.try_contradiction = true;
    ea.parameters.try_contradiction_negated_head = true;
    const std::string longerRow = kFtaChain
        + "(>[9,10,11](in3[9,10,11,4])(>[12](in3[12,10,11,4])(>[13](in3[13,10,11,4])"
          "(preorder[1,4,9,13])))))";
    ea.proofGridBuilder.addTheoremToMemory(kPairRow, ea.body, 0, false, ea.globalDependencies);
    ea.proofGridBuilder.addTheoremToMemory(longerRow, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* goalLB = chainBlock(ea, { kFtaAnchor, kPairKey1, kPairKey2 });
    gl::Memory* longerLB = chainBlock(ea, { kFtaAnchor, kPairKey1, kPairKey2, "(in3[13,10,11,4])" });
    ASSERT_TRUE(goalLB != nullptr && longerLB != nullptr);
    gl::Memory* verbatimLB = ea.simpleMapStore.findChild(goalLB, "__contradiction__" + kPairHead);
    gl::Memory* complementLB = ea.simpleMapStore.findChild(goalLB, "__contradiction__!" + kPairHead);
    ASSERT_TRUE(verbatimLB != nullptr && complementLB != nullptr);
    ASSERT_TRUE(verbatimLB->isActive && complementLB->isActive);
    goalLB->hasWork = false;
    const std::size_t published = ea.globalTheoremList.size();

    ea.theoremPublisher.retireUselessConjecture(kPairRow);

    ASSERT_EQ(static_cast<int>(ea.theoremPublisher.retiredConjectures.count(kPairRow)), 1);
    ASSERT_FALSE(verbatimLB->isActive);
    ASSERT_FALSE(complementLB->isActive);
    // The goal closes at the goal block's own drain, so the block is active
    // and owes work.
    ASSERT_TRUE(goalLB->isActive);
    ASSERT_TRUE(goalLB->hasWork);
    ASSERT_EQ(goalLB->pendingDisprovedGoals.count(), 1);
    ASSERT_TRUE(goalLB->pendingDisprovedGoals.view(1).toStdString() == "!" + kPairHead);
    ASSERT_TRUE(ea.deactivationSweepOwed);
    ASSERT_FALSE(ea.theoremPublisher.conjectureOpen(kPairRow));
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(longerRow));

    ea.goalProcessor.drainDisprovedGoals(*goalLB);
    ASSERT_TRUE(gl::lookupToBeProved(goalLB->intToBeProved, goalLB->nameMap, kPairHead, "main") == 0);
    ea.deactivationSweepOwed = false;
    ea.scopeLifecycle.deactivateRecursively();
    ASSERT_TRUE(longerLB->isActive);
    ASSERT_TRUE(goalLB->isActive);
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(longerRow));
    ASSERT_EQ(ea.globalTheoremList.size(), published);
}

// Pass 2 judges the open conjectures only and retires every one whose
// premises its check blocks find useless (the opposite-premise sibling with
// them); an inactive conjecture and the kept B9 stay; a second seam finds
// nothing more to retire.
TEST(compressor, intermittent_conjecture_filter_retires_open_useless_conjectures) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.redundancy_filter_hash_bursts = 3;
    const std::string siblingRow = kFtaChain
        + "(>[9,10,11](in3[9,10,11,4])(>[12](in3[12,10,11,4])(preorder[1,4,12,9]))))";
    const std::string antisymmetricRow = kFtaChain
        + "(>[9,10](preorder[1,4,9,10])(>[](preorder[1,4,10,9])!(=[9,2]))))";
    const std::string boundRow = kFtaChain
        + "(>[9](preorder[1,4,7,9])(>[](preorder[1,4,6,9])!(=[9,2]))))";
    const std::string b9Row = kFtaChain
        + "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[12,10,13,5])(>[](preorder[1,4,6,10])"
          "(>[](preorder[1,4,11,13])(preorder[1,4,9,12]))))))";
    const std::vector<std::string> registered = { kPairRow, siblingRow, antisymmetricRow, boundRow, b9Row };
    for (const std::string& row : registered)
        ea.proofGridBuilder.addTheoremToMemory(row, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* antisymmetricLB =
        chainBlock(ea, { kFtaAnchor, "(preorder[1,4,9,10])", "(preorder[1,4,10,9])" });
    ASSERT_TRUE(antisymmetricLB != nullptr);
    antisymmetricLB->isActive = false;

    ASSERT_EQ(ea.runIntermittentConjectureFilter(filterTestRules(), registered, {}, 1),
              static_cast<std::size_t>(3));
    const auto& retired = ea.theoremPublisher.retiredConjectures;
    ASSERT_EQ(static_cast<int>(retired.count(kPairRow)), 1);
    ASSERT_EQ(static_cast<int>(retired.count(siblingRow)), 1);
    ASSERT_EQ(static_cast<int>(retired.count(boundRow)), 1);
    ASSERT_EQ(static_cast<int>(retired.count(antisymmetricRow)), 0);
    ASSERT_EQ(static_cast<int>(retired.count(b9Row)), 0);
    ASSERT_FALSE(ea.deactivationSweepOwed);
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(b9Row));

    ASSERT_EQ(ea.runIntermittentConjectureFilter(filterTestRules(), registered, {}, 2),
              static_cast<std::size_t>(0));
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(b9Row));
}

// Pass 2 retires a forced conjecture of a premise set but neither its sibling
// whose head is the forced equality nor the sibling with the negated head:
// retiring the negation would settle the kept head as disproved through the
// shared goal block's inbox and switch off the twins both heads share.
TEST(compressor, intermittent_conjecture_filter_keeps_the_forced_equality_and_its_negation_open) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.redundancy_filter_hash_bursts = 3;
    ea.parameters.try_contradiction = true;
    ea.parameters.try_contradiction_negated_head = true;
    const std::vector<std::string> registered = { kForcedHeadRow, kForcedNegatedRow, kForcedOtherRow };
    for (const std::string& row : registered)
        ea.proofGridBuilder.addTheoremToMemory(row, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* goalLB = chainBlock(ea, { kFtaAnchor, "(in3[9,10,11,4])", "(in3[2,10,11,4])" });
    ASSERT_TRUE(goalLB != nullptr);
    gl::Memory* verbatimLB = ea.simpleMapStore.findChild(goalLB, "__contradiction__(=[9,2])");
    gl::Memory* complementLB = ea.simpleMapStore.findChild(goalLB, "__contradiction__!(=[9,2])");
    ASSERT_TRUE(verbatimLB != nullptr && complementLB != nullptr);
    for (const std::string& row : registered) ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(row));

    ASSERT_EQ(ea.runIntermittentConjectureFilter(filterTestRules(), registered, {}, 1),
              static_cast<std::size_t>(1));
    const auto& retired = ea.theoremPublisher.retiredConjectures;
    ASSERT_EQ(static_cast<int>(retired.count(kForcedOtherRow)), 1);
    ASSERT_EQ(static_cast<int>(retired.count(kForcedHeadRow)), 0);
    ASSERT_EQ(static_cast<int>(retired.count(kForcedNegatedRow)), 0);
    ASSERT_TRUE(verbatimLB->isActive && complementLB->isActive);

    // The goal block's drain settles only the retired head.
    ea.goalProcessor.drainDisprovedGoals(*goalLB);
    ASSERT_TRUE(gl::lookupToBeProved(goalLB->intToBeProved, goalLB->nameMap, "(=[9,2])", "main") != 0);
    ASSERT_TRUE(gl::lookupToBeProved(goalLB->intToBeProved, goalLB->nameMap, "!(=[9,2])", "main") != 0);
    ASSERT_TRUE(gl::lookupToBeProved(goalLB->intToBeProved, goalLB->nameMap,
        "(preorder[1,4,9,10])", "main") == 0);
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(kForcedHeadRow));
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(kForcedNegatedRow));
    ASSERT_FALSE(ea.theoremPublisher.conjectureOpen(kForcedOtherRow));
}

// Pass 2's retirement rule over given verdicts. In a premise set a full check
// found forced, a head that equates a variable with an anchor value and the
// negation of that open head stay open, also when only a sibling's check found
// the forcing; a sibling with a compound head, which has no check of its own,
// goes with the set's forced verdict; a set without a verdict keeps all.
TEST(compressor, premise_set_retirements_spare_forced_equalities_and_their_negations) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::vector<gl::ForcedValue> aIsZero = { { "9", "2" } };
    const std::vector<std::string> open = { kForcedHeadRow, kForcedNegatedRow, kForcedOtherRow,
        kForcedOtherVariableRow, kForcedCompoundRow, kPairRow };
    const std::vector<gl::RedundantConjecture> dropped = {
        { kForcedNegatedRow, "forced 9 2" }, { kForcedOtherRow, "forced 9 2" } };
    const std::vector<std::vector<gl::ForcedValue>> forced = { aIsZero, aIsZero, aIsZero, {}, {}, {} };
    const std::vector<gl::RedundantConjecture> retired =
        gl::premiseSetRetirements(open, dropped, forced, configurations);
    ASSERT_EQ(retired.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(retired[0].conjecture, kForcedOtherRow);
    ASSERT_EQ(retired[0].reason, std::string("forced 9 2"));
    ASSERT_EQ(retired[1].conjecture, kForcedCompoundRow);
    ASSERT_EQ(retired[1].reason, std::string("forced 9 2"));

    // Negative coverage, run by hand: forced lists that do not match the open
    // conjectures, or a dropped conjecture that is not open, assert.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_FORCED_ANCHOR_VALUES");
    if (invalid && *invalid == "retirement-sizes")
        (void)gl::premiseSetRetirements({ kForcedHeadRow }, {}, {}, configurations);
    if (invalid && *invalid == "retirement-dropped")
        (void)gl::premiseSetRetirements({ kForcedHeadRow }, { { kForcedOtherRow, "forced 9 2" } },
            std::vector<std::vector<gl::ForcedValue>>(1), configurations);
}

// A premise or contradictory verdict of a forced set retires its forced
// equalities too, with that verdict; every other conjecture, the negation of a
// forced equality included, goes with the set's first verdict, an equal
// verdict included.
TEST(compressor, premise_set_retirements_retire_forced_equalities_for_a_head_free_verdict) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::vector<gl::ForcedValue> aIsZero = { { "9", "2" } };
    const std::vector<std::string> open = { kForcedHeadRow, kForcedNegatedRow, kForcedOtherRow };

    const std::vector<gl::RedundantConjecture> premise =
        gl::premiseSetRetirements(open, { { kForcedOtherRow, "premise (in3[2,10,11,4])" } },
            { aIsZero, aIsZero, aIsZero }, configurations);
    ASSERT_EQ(premise.size(), static_cast<std::size_t>(3));
    for (std::size_t c = 0; c < premise.size(); ++c) {
        ASSERT_EQ(premise[c].conjecture, open[c]);
        ASSERT_EQ(premise[c].reason, std::string("premise (in3[2,10,11,4])"));
    }

    const std::vector<gl::RedundantConjecture> contradictory =
        gl::premiseSetRetirements(open,
            { { kForcedNegatedRow, "forced 9 2" }, { kForcedOtherRow, "contradictory premises" } },
            { aIsZero, aIsZero, {} }, configurations);
    ASSERT_EQ(contradictory.size(), static_cast<std::size_t>(3));
    ASSERT_EQ(contradictory[0].reason, std::string("contradictory premises"));
    ASSERT_EQ(contradictory[1].conjecture, kForcedNegatedRow);
    ASSERT_EQ(contradictory[1].reason, std::string("forced 9 2"));
    ASSERT_EQ(contradictory[2].conjecture, kForcedOtherRow);
    ASSERT_EQ(contradictory[2].reason, std::string("forced 9 2"));

    // An equal verdict from a check that missed the forcing retires only the
    // heads the forced set does not keep.
    const std::vector<gl::RedundantConjecture> equal =
        gl::premiseSetRetirements({ kForcedHeadRow, kForcedOtherRow },
            { { kForcedOtherRow, "equal 10 11" } }, { aIsZero, {} }, configurations);
    ASSERT_EQ(equal.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(equal[0].conjecture, kForcedOtherRow);
    ASSERT_EQ(equal[0].reason, std::string("equal 10 11"));
}

// The negation of a kept head stays open only beside that head, open in the
// same premise set: its retirement would settle exactly that head as
// disproved. Without it (proved, retired before or never written), a forced
// or an equal verdict retires the negation like any other head, also beside a
// kept head of another spelling or another variable.
TEST(compressor, premise_set_retirements_spare_a_negation_only_beside_its_open_kept_head) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::vector<gl::ForcedValue> aIsZero = { { "9", "2" } };

    const std::vector<gl::RedundantConjecture> besideForced = gl::premiseSetRetirements(
        { kForcedHeadRow, kForcedNegatedRow, kForcedOtherRow },
        { { kForcedNegatedRow, "forced 9 2" }, { kForcedOtherRow, "forced 9 2" } },
        { aIsZero, aIsZero, aIsZero }, configurations);
    ASSERT_EQ(besideForced.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(besideForced[0].conjecture, kForcedOtherRow);
    ASSERT_EQ(besideForced[0].reason, std::string("forced 9 2"));

    const std::vector<gl::RedundantConjecture> besideEqual = gl::premiseSetRetirements(
        { kForcedHeadRow, kForcedNegatedRow, kForcedOtherRow },
        { { kForcedNegatedRow, "equal 10 11" }, { kForcedOtherRow, "forced 9 2" } },
        { {}, {}, aIsZero }, configurations);
    ASSERT_EQ(besideEqual.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(besideEqual[0].conjecture, kForcedOtherRow);
    ASSERT_EQ(besideEqual[0].reason, std::string("equal 10 11"));

    const std::vector<gl::RedundantConjecture> alone = gl::premiseSetRetirements(
        { kForcedNegatedRow, kForcedOtherRow },
        { { kForcedNegatedRow, "forced 9 2" }, { kForcedOtherRow, "forced 9 2" } },
        { aIsZero, aIsZero }, configurations);
    ASSERT_EQ(alone.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(alone[0].conjecture, kForcedNegatedRow);
    ASSERT_EQ(alone[0].reason, std::string("forced 9 2"));
    ASSERT_EQ(alone[1].conjecture, kForcedOtherRow);
    ASSERT_EQ(alone[1].reason, std::string("forced 9 2"));

    const std::vector<gl::RedundantConjecture> aloneEqual = gl::premiseSetRetirements(
        { kForcedNegatedRow, kForcedOtherRow },
        { { kForcedNegatedRow, "equal 10 11" } }, { {}, aIsZero }, configurations);
    ASSERT_EQ(aloneEqual.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(aloneEqual[0].conjecture, kForcedNegatedRow);
    ASSERT_EQ(aloneEqual[0].reason, std::string("equal 10 11"));
    ASSERT_EQ(aloneEqual[1].reason, std::string("equal 10 11"));

    const std::vector<gl::RedundantConjecture> besideOthers = gl::premiseSetRetirements(
        { kForcedReversedRow, kForcedOtherVariableRow, kForcedNegatedRow },
        { { kForcedNegatedRow, "forced 9 2" } }, { aIsZero, {}, aIsZero }, configurations);
    ASSERT_EQ(besideOthers.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(besideOthers[0].conjecture, kForcedNegatedRow);
    ASSERT_EQ(besideOthers[0].reason, std::string("forced 9 2"));
}

// Without a forced check a set's first verdict retires every open conjecture
// of the set, a head equating a variable with an anchor value included.
TEST(compressor, premise_set_retirements_follow_the_first_verdict_without_forcing) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::string pairEqualityRow = kFtaChain
        + "(>[9,10,11](in3[9,10,11,4])(>[12](in3[12,10,11,4])(=[9,2]))))";
    const std::vector<gl::RedundantConjecture> retired = gl::premiseSetRetirements(
        { kPairRow, pairEqualityRow }, { { kPairRow, "equal 12 9" } }, { {}, {} }, configurations);
    ASSERT_EQ(retired.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(retired[0].conjecture, kPairRow);
    ASSERT_EQ(retired[1].conjecture, pairEqualityRow);
    ASSERT_EQ(retired[1].reason, std::string("equal 12 9"));
}

namespace {
// The pass-2 pair with the negated head, on kPairRow's premise chain.
const std::string kNegatedPairRow = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[12](in3[12,10,11,4])!(preorder[1,4,9,12]))))";
const std::string kPairSiblingRow = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[12](in3[12,10,11,4])(preorder[1,4,12,9]))))";
} // namespace

// A wanted conjecture retires only beside no open, unwanted sibling with the
// negated head on its premise chain: retiring it would settle that sibling as
// disproved (D-279). Both siblings wanted retire together; a row without a
// negated sibling, or whose sibling is not open, retires.
TEST(compressor, keep_negated_siblings_open_spares_a_row_beside_its_open_negation) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::vector<std::string> open = { kForcedHeadRow, kForcedNegatedRow, kForcedOtherRow, kPairRow };
    ASSERT_TRUE(gl::keepNegatedSiblingsOpen(open, { { kForcedNegatedRow, "a" } }, configurations).empty());
    ASSERT_TRUE(gl::keepNegatedSiblingsOpen(open, { { kForcedHeadRow, "a" } }, configurations).empty());
    const std::vector<gl::RedundantConjecture> all = gl::keepNegatedSiblingsOpen(open,
        { { kForcedNegatedRow, "a" }, { kForcedHeadRow, "b" }, { kForcedOtherRow, "c" }, { kPairRow, "d" } },
        configurations);
    ASSERT_EQ(all.size(), static_cast<std::size_t>(4));
    ASSERT_EQ(all[0].conjecture, kForcedNegatedRow);
    ASSERT_EQ(all[0].reason, std::string("a"));
    ASSERT_EQ(all[3].conjecture, kPairRow);
    ASSERT_EQ(all[3].reason, std::string("d"));
    const std::vector<gl::RedundantConjecture> alone = gl::keepNegatedSiblingsOpen(
        { kForcedNegatedRow, kForcedOtherRow }, { { kForcedNegatedRow, "a" } }, configurations);
    ASSERT_EQ(alone.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(alone[0].conjecture, kForcedNegatedRow);

    // Negative coverage (tests/test_equivalence_round.py runs each mode): a
    // wanted conjecture that is not open, and one wanted twice, assert.
    const std::string mode = gl::tests::testEnvironment("GL_TEST_SIBLING_GUARD").value_or("");
    if (mode.empty()) return;
    if (mode == "not_open")
        (void)gl::keepNegatedSiblingsOpen({ kForcedHeadRow }, { { kForcedOtherRow, "a" } }, configurations);
    else if (mode == "twice")
        (void)gl::keepNegatedSiblingsOpen(open, { { kForcedOtherRow, "a" }, { kForcedOtherRow, "b" } },
            configurations);
    ASSERT_TRUE(false);
}

// Pass 1 drops a protected conjecture only by a counterexample or by the
// forced test: the self-cancelling verdict and the fewer-premise test, which
// drop kPairRow and kSubsumed unprotected, keep both protected, in list
// order; the forced kForcedOtherRow leaves protected or not
// (D-770, D-765). No fact file reaches the fixture, so the
// counterexample filter and the never-fired rule judge nothing here;
// `protected_rows_sit_out_the_never_fired_rule_and_report_refutation` covers
// their protection.
TEST(compressor, ce_filter_only_spares_protected_conjectures) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.skip_ce_filter = false;
    ea.parameters.mirror_refutation = false;
    ea.parameters.redundancy_filter_hash_bursts = 3;
    const auto directory = std::filesystem::path(".debug") / "ce_filter_only_protected";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    ea.setFilteredConjecturesDirectory(directory);
    const std::vector<std::string> conjectures = { kPairRow, kSubsumed, kSubsumer, kForcedOtherRow };
    ASSERT_TRUE((ea.runCeFilterOnly(conjectures, filterTestRules(), {}, {})
        == std::vector<std::string>{ kSubsumer }));
    ea.setProtectedConjectures({ kPairRow, kSubsumed, kForcedOtherRow });
    ASSERT_TRUE((ea.runCeFilterOnly(conjectures, filterTestRules(), {}, {})
        == std::vector<std::string>{ kPairRow, kSubsumed, kSubsumer }));
    // Negative coverage (tests/test_equivalence_round.py): a protected
    // conjecture outside the batch's conjectures asserts.
    if (gl::tests::testEnvironment("GL_TEST_PROTECTED_CONJECTURES").value_or("") == "outside") {
        ea.setProtectedConjectures({ kOtherSubsumer });
        (void)ea.runCeFilterOnly(conjectures, filterTestRules(), {}, {});
        ASSERT_TRUE(false);
    }
    std::filesystem::remove_all(directory);
}

// A conjecture judged by the forced test only leaves by a forced verdict
// alone: the forced kForcedOtherRow goes, the self-cancelling kPairRow stays;
// unlisted, both go (D-770).
TEST(compressor, filter_redundant_conjectures_drops_forced_test_only_rows_by_the_forced_verdict_alone) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> conjectures = { kForcedOtherRow, kPairRow };
    std::vector<gl::RedundantConjecture> dropped;
    std::vector<std::vector<gl::ForcedValue>> forced;
    ASSERT_TRUE((gl::filterRedundantConjectures(ea, conjectures, filterTestRules(), 3, dropped, forced,
        { kForcedOtherRow, kPairRow }) == std::vector<std::string>{ kPairRow }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(dropped[0].conjecture, kForcedOtherRow);
    ASSERT_EQ(dropped[0].reason.rfind("forced ", 0), static_cast<std::size_t>(0));
    std::vector<gl::RedundantConjecture> droppedAll;
    std::vector<std::vector<gl::ForcedValue>> forcedAll;
    ASSERT_TRUE(gl::filterRedundantConjectures(ea, conjectures, filterTestRules(), 3, droppedAll, forcedAll).empty());
    ASSERT_EQ(droppedAll.size(), static_cast<std::size_t>(2));
}

// Pass 2 never judges a protected conjecture and keeps the sibling with its
// negated head open: the check blocks drop the pair's premise set, so the
// unprotected sibling with another head retires, the negation stays.
TEST(compressor, intermittent_conjecture_filter_spares_protected_conjectures_and_their_negations) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.redundancy_filter_hash_bursts = 3;
    const std::vector<std::string> registered = { kPairRow, kPairSiblingRow, kNegatedPairRow };
    for (const std::string& row : registered)
        ea.proofGridBuilder.addTheoremToMemory(row, ea.body, 0, false, ea.globalDependencies);
    // The registered spelling of the protected row, as analyzeExpressions records it.
    ea.protectedRegistered_ = { kPairRow };
    ASSERT_EQ(ea.runIntermittentConjectureFilter(filterTestRules(), registered, {}, 1),
              static_cast<std::size_t>(1));
    const auto& retired = ea.theoremPublisher.retiredConjectures;
    ASSERT_EQ(static_cast<int>(retired.count(kPairSiblingRow)), 1);
    ASSERT_EQ(static_cast<int>(retired.count(kPairRow)), 0);
    ASSERT_EQ(static_cast<int>(retired.count(kNegatedPairRow)), 0);
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(kPairRow));
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(kNegatedPairRow));
}

// The equivalence merge hands the step the open unprotected conjectures in
// registration order and the published rows (no proved-not-broadcast row),
// sorted and unique (`publishedProvedRows`); it retires what the step names,
// except a row whose open negated-head sibling would be settled as disproved
// (D-770).
TEST(compressor, intermittent_equivalence_merge_retires_what_the_step_names) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string boundRow = kFtaChain
        + "(>[9](preorder[1,4,7,9])(>[](preorder[1,4,6,9])!(=[9,2]))))";
    const std::vector<std::string> registered = { kPairRow, kNegatedPairRow, kPairSiblingRow, boundRow };
    for (const std::string& row : registered)
        ea.proofGridBuilder.addTheoremToMemory(row, ea.body, 0, false, ea.globalDependencies);
    ea.protectedRegistered_ = { boundRow };
    ea.globalTheoremList.push_back({ "(c)", "induction", "", "" });
    ea.globalTheoremList.push_back({ "(a)", "proved not broadcast", "", "" });
    ea.globalTheoremList.push_back({ "(b)", "single chapter proof", "", "" });
    ea.globalTheoremList.push_back({ "(c)", "or theorem", "", "" });
    ASSERT_TRUE((ea.publishedProvedRows() == std::vector<std::string>{ "(b)", "(c)" }));
    std::vector<std::string> seenOpen, seenProved;
    const bool protectedProbe = gl::tests::testEnvironment("GL_TEST_SEAM_MERGE").value_or("") == "protected";
    const gl::Prover::EquivalenceRuleCheck noRules = [](const std::vector<std::string>&) {
        return std::vector<std::size_t>();
    };
    ea.setEquivalenceMerge(noRules, [&](const std::vector<std::string>& open, const std::vector<std::string>& proved) {
        seenOpen = open;
        seenProved = proved;
        const std::vector<std::tuple<std::string, std::string, std::string>> named = {
            { kNegatedPairRow, "twin", kPairSiblingRow }, { kPairSiblingRow, "lemma", "(a)|(b)" } };
        std::vector<std::tuple<std::string, std::string, std::string>> drops;
        for (const auto& drop : named)
            if (std::find(open.begin(), open.end(), std::get<0>(drop)) != open.end()) drops.push_back(drop);
        // Negative coverage (tests/test_equivalence_round.py): a protected row named asserts.
        if (protectedProbe) drops.push_back({ boundRow, "twin", kPairRow });
        return drops;
    });
    ASSERT_EQ(ea.runIntermittentEquivalenceMerge(registered, "proof=1"), static_cast<std::size_t>(1));
    ASSERT_FALSE(protectedProbe);
    ASSERT_TRUE((seenOpen == std::vector<std::string>{ kPairRow, kNegatedPairRow, kPairSiblingRow }));
    ASSERT_TRUE((seenProved == std::vector<std::string>{ "(b)", "(c)" }));
    const auto& retired = ea.theoremPublisher.retiredConjectures;
    ASSERT_EQ(static_cast<int>(retired.count(kPairSiblingRow)), 1);
    ASSERT_EQ(static_cast<int>(retired.count(kNegatedPairRow)), 0);
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(kPairRow));
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(kNegatedPairRow));
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(boundRow));
    ASSERT_FALSE(ea.deactivationSweepOwed);
    ASSERT_EQ(ea.intermittentEquivalenceRetired, static_cast<std::size_t>(1));

    // A retired conjecture is no longer open: the next seam does not offer it.
    ASSERT_EQ(ea.runIntermittentEquivalenceMerge(registered, "proof=2"), static_cast<std::size_t>(0));
    ASSERT_TRUE((seenOpen == std::vector<std::string>{ kPairRow, kNegatedPairRow }));
}

// A supplied row is never merged during the run, as before it: the step
// never sees it and it stays open (D-763, D-770).
TEST(compressor, intermittent_equivalence_merge_never_offers_a_supplied_conjecture) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::vector<std::string> registered = { kPairRow, kPairSiblingRow };
    for (const std::string& row : registered)
        ea.proofGridBuilder.addTheoremToMemory(row, ea.body, 0, false, ea.globalDependencies);
    ea.suppliedRegistered_ = { kPairSiblingRow };
    std::vector<std::string> seenOpen;
    ea.setEquivalenceMerge([](const std::vector<std::string>&) { return std::vector<std::size_t>(); },
        [&](const std::vector<std::string>& open, const std::vector<std::string>&) {
            seenOpen = open;
            return std::vector<std::tuple<std::string, std::string, std::string>>();
        });
    ASSERT_EQ(ea.runIntermittentEquivalenceMerge(registered, "proof=1"), static_cast<std::size_t>(0));
    ASSERT_TRUE((seenOpen == std::vector<std::string>{ kPairRow }));
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(kPairSiblingRow));
}

// The rule check runs after every burst, with no shortcut on an unchanged
// published list: a bridge-only lemma an induction proved completes a rule
// without a new published row, and the check finds the rule
// (D-770).
TEST(compressor, equivalence_merge_due_asks_the_rule_check_after_every_burst) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    // Member 0 is a rule from the start; member 1 becomes one with "(b)".
    ea.setEquivalenceMerge([](const std::vector<std::string>& proved) {
            std::vector<std::size_t> rules = { 0 };
            if (std::find(proved.begin(), proved.end(), std::string("(b)")) != proved.end()) rules.push_back(1);
            return rules;
        },
        [](const std::vector<std::string>&, const std::vector<std::string>&) {
            return std::vector<std::tuple<std::string, std::string, std::string>>();
        });
    std::vector<std::size_t> known = { 0 };
    ASSERT_FALSE(ea.equivalenceMergeDue(known));
    ea.globalTheoremList.push_back({ "(a)", "single chapter proof", "", "" });
    ASSERT_FALSE(ea.equivalenceMergeDue(known));
    const std::size_t published = ea.globalTheoremList.size();
    ea.theoremPublisher.bridgeOnlyInductionProofs.push_back("(b)");
    ASSERT_EQ(ea.globalTheoremList.size(), published);
    ASSERT_TRUE(ea.equivalenceMergeDue(known));
    ASSERT_TRUE((known == std::vector<std::size_t>{ 0, 1 }));
    ASSERT_FALSE(ea.equivalenceMergeDue(known));
    ASSERT_EQ(ea.equivalenceRuleChecks, static_cast<std::size_t>(4));
}

// The merge keeps both its parts. Negative coverage
// (tests/test_equivalence_round.py runs this test alone with
// GL_TEST_EQUIVALENCE_MERGE set): an empty rule check asserts.
TEST(compressor, set_equivalence_merge_needs_both_callables) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::Prover::EquivalenceMergeStep step = [](const std::vector<std::string>&,
                                                     const std::vector<std::string>&) {
        return std::vector<std::tuple<std::string, std::string, std::string>>();
    };
    const gl::Prover::EquivalenceRuleCheck rules = [](const std::vector<std::string>&) {
        return std::vector<std::size_t>{ 2 };
    };
    ea.setEquivalenceMerge(rules, step);
    std::vector<std::size_t> known;
    ASSERT_TRUE(ea.equivalenceMergeDue(known));
    ASSERT_TRUE((known == std::vector<std::size_t>{ 2 }));
    if (gl::tests::testEnvironment("GL_TEST_EQUIVALENCE_MERGE").value_or("") != "empty") return;
    ea.setEquivalenceMerge(gl::Prover::EquivalenceRuleCheck(), step);
    ASSERT_TRUE(false);
}

// The bridge-only rows replace the set at each call (D-770).
TEST(compressor, set_bridge_only_conjectures_replaces_the_set) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.setBridgeOnlyConjectures({ kPairRow, kPairSiblingRow });
    ASSERT_TRUE((ea.bridgeOnlyConjectures_ == std::unordered_set<std::string>{ kPairRow, kPairSiblingRow }));
    ea.setBridgeOnlyConjectures({ kNegatedPairRow });
    ASSERT_TRUE((ea.bridgeOnlyConjectures_ == std::unordered_set<std::string>{ kNegatedPairRow }));
}

// The never-fired rule judges the unprotected rows only; the protected rows
// rejoin the rows it kept in list order; a protected row the counterexample
// filter dropped is reported as refuted (D-770).
TEST(compressor, protected_rows_sit_out_the_never_fired_rule_and_report_refutation) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.setProtectedConjectures({ kPairRow, kSubsumed });
    const std::vector<std::string> rows = { kPairSiblingRow, kPairRow, kSubsumer, kSubsumed };
    ASSERT_TRUE((ea.unprotectedRows(rows) == std::vector<std::string>{ kPairSiblingRow, kSubsumer }));
    ASSERT_TRUE((ea.rejoinProtectedRows(rows, { kSubsumer })
        == std::vector<std::string>{ kPairRow, kSubsumer, kSubsumed }));
    ASSERT_TRUE((ea.refutedProtectedRows(rows, { kPairSiblingRow, kSubsumed })
        == std::vector<std::string>{ kPairRow }));
    ASSERT_TRUE(ea.refutedProtectedRows(rows, rows).empty());
}

// Before the grid build, the flags name the protected and the supplied rows
// in their registered spelling, and every spelling of a bridge-only row and
// of its head-switched mirror for the publisher; a stale induction record
// leaves (D-770). Negative coverage
// (tests/test_equivalence_round.py runs this test alone with
// GL_TEST_SURVIVOR_SPELLINGS set): a bridge-only row that is not protected
// asserts.
TEST(compressor, record_survivor_spellings_names_every_spelling_before_the_grid_build) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    // A negated premise without binders gives the row a head-switched mirror.
    const std::string bridgeRow = kFtaChain + "(>[9](preorder[1,4,7,9])(>[]!(=[9,2])(preorder[1,4,6,9]))))";
    ea.theoremPublisher.bridgeOnlyInductionProofs.push_back("(stale)");
    ea.theoremPublisher.bridgeOnlyConjectures.insert("(stale)");
    ea.recordSurvivorSpellings({ bridgeRow, kPairSiblingRow, kNegatedPairRow },
        { true, true, false }, { false, false, true }, { true, false, false });
    const auto registered = [&](const std::string& row) { return ea.proofGridBuilder.canonicalConjecture(row); };
    ASSERT_TRUE((ea.protectedRegistered_
        == std::unordered_set<std::string>{ registered(bridgeRow), registered(kPairSiblingRow) }));
    ASSERT_TRUE((ea.suppliedRegistered_ == std::unordered_set<std::string>{ registered(kNegatedPairRow) }));
    ASSERT_TRUE(ea.theoremPublisher.bridgeOnlyInductionProofs.empty());
    const auto fullBind = [&](const std::string& row) {
        std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
        const std::string head = ce::disintegrateImplication(registered(row), chain, configurations);
        std::vector<std::string> ky;
        for (const auto& link : chain) ky.push_back(std::get<0>(link));
        return gl::ImplicationBuilder::reconstructImplicationFullBind(ky, head);
    };
    const std::string mirror = ea.orTheoremBuilder.headSwitchOne(bridgeRow);
    ASSERT_FALSE(mirror.empty());
    std::unordered_set<std::string> expected;
    for (const std::string& row : { bridgeRow, mirror }) {
        expected.insert(row);
        expected.insert(registered(row));
        expected.insert(fullBind(row));
    }
    ASSERT_TRUE(ea.theoremPublisher.bridgeOnlyConjectures == expected);
    if (gl::tests::testEnvironment("GL_TEST_SURVIVOR_SPELLINGS").value_or("") != "unprotected_bridge") return;
    ea.recordSurvivorSpellings({ kPairRow }, { false }, { false }, { true });
    ASSERT_TRUE(false);
}

// A whole-pool reader reads the frozen source with no theorem excluded.
TEST(compressor, whole_pool_reader_binds_the_frozen_source_without_exclusion) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ASSERT_EQ(gl::theoremStoreMode(), 1);
    ea.setCompressionMode(true);
    std::unique_ptr<gl::TheoremStore> store = ea.createCompressionTheoremStore();
    store->installCompressionPool(filterTestRules(), ea.hashRules());
    gl::Memory* block = gl::createIndependentNode(ea, "WholePoolReader",
        { kFtaAnchor, "(in2[6,7,3])" }, "(preorder[1,4,6,7])");
    ASSERT_TRUE(block->theoremStore == nullptr);
    ASSERT_FALSE(block->theoremStoreWholePool);
    store->bindWholePoolReader(*block);
    ASSERT_TRUE(block->theoremStore == store.get());
    ASSERT_TRUE(block->theoremStoreWholePool);
    ASSERT_EQ(block->theoremStoreExcludedTextId, 0);
    ea.destroyCompressionBlock(block);
    store->clear();
    ea.setCompressionMode(false);
}

// The uniqueness probes: one per slot typed P(x(1)(1)) of a configured
// definition with a compiled entity, none for an atomic operator or an anchor
// (D-891).
TEST(compressor, uniqueness_probes_cover_the_relation_slots_of_configured_definitions) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& registry = ea.definitionRegistry();
    const std::vector<gl::UniquenessProbe> probes = gl::uniquenessProbes(registry);
    ASSERT_FALSE(probes.empty());
    const gl::UniquenessProbe* sequence = nullptr;
    std::vector<int32_t> foldSlots;
    for (const gl::UniquenessProbe& probe : probes) {
        ASSERT_TRUE(probe.definition != "in2");
        ASSERT_TRUE(probe.definition.rfind("Anchor", 0) != 0);
        const ce::CoreExpressionConfig* config = registry.coreConfig(gl::StrSpan(probe.definition));
        ASSERT_TRUE(config != nullptr);
        ASSERT_EQ(config->definitionSets.at(std::to_string(probe.slot + 1)).first, std::string("P(x(1)(1))"));
        if (probe.definition == "sequence") {
            ASSERT_TRUE(sequence == nullptr);
            sequence = &probe;
        }
        if (probe.definition == "fold") foldSlots.push_back(probe.slot);
    }
    ASSERT_TRUE(sequence != nullptr);
    ASSERT_EQ(sequence->slot, 4);
    ASSERT_TRUE((sequence->facts == std::vector<std::string>{
        "(sequence[1,2,3,4,5])", "(in2[6,7,5])", "(in2[6,8,5])" }));
    ASSERT_EQ(sequence->goal, std::string("(=[7,8])"));
    ASSERT_EQ(sequence->first, std::string("7"));
    ASSERT_EQ(sequence->second, std::string("8"));
    ASSERT_TRUE((foldSlots == std::vector<int32_t>{ 1, 4 }));
}

// A probe block joins the two values of a relation exactly when the
// definition's clauses make the relation a function: a sequence and the
// relation {(a, b)} are single-valued; inSequence's relation, of which the
// definition only says that it takes p somewhere, is not.
TEST(compressor, uniqueness_probe_blocks_join_the_values_of_a_function) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    std::vector<gl::UniquenessProbe> chosen;
    for (const gl::UniquenessProbe& probe : gl::uniquenessProbes(ea.definitionRegistry()))
        if (probe.definition == "EnumerationRelationSet1" || probe.definition == "inSequence"
            || probe.definition == "sequence")
            chosen.push_back(probe);
    ASSERT_EQ(chosen.size(), static_cast<std::size_t>(3));
    ASSERT_EQ(chosen[0].definition, std::string("EnumerationRelationSet1"));
    ASSERT_EQ(chosen[1].definition, std::string("inSequence"));
    ASSERT_EQ(chosen[2].definition, std::string("sequence"));
    const std::vector<char> verdicts = gl::runUniquenessProbes(ea, chosen, gl::kUniquenessProbeBursts);
    ASSERT_TRUE((verdicts == std::vector<char>{ 1, 0, 1 }));
    ASSERT_FALSE(ea.configuration().compressor_mode);
}

// The registry keeps a definition's single-valued slots ascending, each once,
// whatever order they are recorded in.
TEST(compressor, single_valued_slots_are_recorded_ascending) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string fold = "fold";
    const std::string sequence = "sequence";
    ea.definitions.recordSingleValuedSlot(fold, 4);
    ea.definitions.recordSingleValuedSlot(fold, 1);
    const gl::LogicalEntity* entity = ea.definitionRegistry().compiledEntity(gl::StrSpan(fold));
    ASSERT_TRUE(entity != nullptr);
    ASSERT_TRUE((entity->singleValuedSlots == std::vector<int32_t>{ 1, 4 }));
    ASSERT_TRUE(ea.definitionRegistry().compiledEntity(gl::StrSpan(sequence))->singleValuedSlots.empty());
    // The flat list keeps the record order.
    ASSERT_TRUE((ea.definitionRegistry().singleValuedSlotList()
        == std::vector<std::pair<std::string, int32_t>>{ { fold, 4 }, { fold, 1 } }));
}

// The batch start marks every slot its probe finds single-valued: the values
// of a sequence, the successor of the natural numbers and the identity; the
// relation of inSequence stays unmarked.
TEST(compressor, mark_single_valued_slots_records_the_probed_functions) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const int marked = ea.markSingleValuedSlots();
    const auto& registry = ea.definitionRegistry();
    const auto slotsOf = [&registry](const std::string& name) {
        const gl::LogicalEntity* entity = registry.compiledEntity(gl::StrSpan(name));
        assert(entity != nullptr);
        return entity->singleValuedSlots;
    };
    ASSERT_TRUE((slotsOf("sequence") == std::vector<int32_t>{ 4 }));
    ASSERT_TRUE((slotsOf("NaturalNumbers") == std::vector<int32_t>{ 2 }));
    ASSERT_TRUE((slotsOf("identity") == std::vector<int32_t>{ 1 }));
    ASSERT_TRUE(slotsOf("inSequence").empty());
    std::size_t total = 0;
    for (const std::string& name : registry.configuredNames()) {
        const gl::LogicalEntity* entity = registry.compiledEntity(gl::StrSpan(name));
        if (entity != nullptr) total += entity->singleValuedSlots.size();
    }
    ASSERT_EQ(total, static_cast<std::size_t>(marked));
    ASSERT_FALSE(ea.configuration().compressor_mode);
}
