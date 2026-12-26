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

    // a + b = c, d | b, d | c => d | a ([FTA1:9]): connected D-370 route through a
    // whose head names both candidate a and non-anchor known d.
    const std::string relationTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])"
        "(>[12](preorder[1,5,12,10])(>[](preorder[1,5,12,11])(preorder[1,5,12,9])))))";
    gl::StrSpan key[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    int32_t keyN = 0;
    gl::StrSpan head;
    gl::AdmissionPolicy::InputSlotDemandSlot slots[8];
    ASSERT_EQ(ea.admissionPolicy.theoremInputSlotDemandSlots(
        gl::StrSpan(relationTheorem), key, keyN, head, slots, 8), 1);
    ASSERT_EQ(keyN, 4);
    ASSERT_EQ(slots[0].index, 1);
    ASSERT_EQ(slots[0].inputPos, 0);
    ASSERT_TRUE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(relationTheorem)));

    const auto demands = gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
        ea.configuration(), ea.anchor().name, relationTheorem);
    ASSERT_EQ(demands.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(demands[0].markedKey, std::string("(in3[marker,10,11,4])"));
    ASSERT_EQ(demands[0].twinKey, std::string("(in3[10,marker,11,4])"));
    ASSERT_EQ(demands[0].subkey.size(), static_cast<std::size_t>(3));
    ASSERT_EQ(demands[0].subkey[0], kFtaAnchor);
    ASSERT_EQ(demands[0].subkey[1], std::string("(preorder[1,5,12,10])"));
    ASSERT_EQ(demands[0].subkey[2], std::string("(preorder[1,5,12,11])"));

    // Unary-anchor heads (c <= b, a + b = c => 0 = a), candidate-free heads,
    // and disconnected multi-relation subkeys introducing an external variable
    // file no D-370 demand; a marked-bound disconnected subkey (FTA1:25) does.
    const std::string unaryHeadTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])"
        "(>[](preorder[1,4,11,10])(=[2,9]))))";
    ASSERT_EQ(ea.admissionPolicy.theoremInputSlotDemandSlots(
        gl::StrSpan(unaryHeadTheorem), key, keyN, head, slots, 8), 0);
    ASSERT_FALSE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(unaryHeadTheorem)));
    const std::string disconnectedTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[](preorder[1,4,7,10])(>[](preorder[1,4,6,11])(strictOrder[1,4,9,11])))))";
    ASSERT_EQ(ea.admissionPolicy.theoremInputSlotDemandSlots(
        gl::StrSpan(disconnectedTheorem), key, keyN, head, slots, 8), 1);
    ASSERT_TRUE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(disconnectedTheorem)));
    const std::string disconnectedExtVarTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,5])"
        "(>[](preorder[1,4,7,10])(>[12](preorder[1,5,11,12])(strictOrder[1,4,9,12])))))";
    ASSERT_EQ(ea.admissionPolicy.theoremInputSlotDemandSlots(
        gl::StrSpan(disconnectedExtVarTheorem), key, keyN, head, slots, 8), 0);
    ASSERT_FALSE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(disconnectedExtVarTheorem)));
    const std::string candFreeHeadTheorem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](in3[9,10,11,4])"
        "(>[](preorder[1,4,11,10])(=[10,11]))))";
    ASSERT_EQ(ea.admissionPolicy.theoremInputSlotDemandSlots(
        gl::StrSpan(candFreeHeadTheorem), key, keyN, head, slots, 8), 0);
    ASSERT_FALSE(ea.admissionPolicy.theoremFilesInputSlotDemand(gl::StrSpan(candFreeHeadTheorem)));
    ASSERT_TRUE(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
        ea.configuration(), ea.anchor().name, candFreeHeadTheorem).empty());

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

TEST(compressor, additive_threshold_advances_from_survivors) {
    const auto invalid = gl::tests::testEnvironment("GL_TEST_COMPRESSION_THRESHOLD");
    gl::CompressionThreshold peano(0, 50), gauss(32, 50), fta(54, 50), ftad(147, 50);
    ASSERT_EQ(peano.step(), size_t(50));
    ASSERT_EQ(gauss.step(), size_t(50));
    ASSERT_EQ(fta.step(), size_t(50));
    ASSERT_EQ(ftad.step(), size_t(73));
    ASSERT_EQ(ftad.value(), size_t(294));
    if (invalid && *invalid == "additive_early") ftad.recordAdditive(293, 200);
    if (invalid && *invalid == "additive_survivors") ftad.recordAdditive(294, 295);
    ftad.recordAdditive(338, 245);
    ASSERT_EQ(ftad.value(), size_t(318));
    ftad.recordAdditive(540, 350);
    ASSERT_EQ(ftad.value(), size_t(423));
    ftad.recordAdditive(460, 373);
    ASSERT_EQ(ftad.value(), size_t(446));
    gl::CompressionThreshold exact(0, 50);
    exact.recordAdditive(50, 0);
    ASSERT_EQ(exact.value(), size_t(50));
    exact.recordAdditive(50, 50);
    ASSERT_EQ(exact.value(), size_t(100));
    gl::CompressionThreshold large(std::numeric_limits<size_t>::max() / 2, 1);
    if (invalid && *invalid == "additive_overflow")
        large.recordAdditive(large.value(), large.value());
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

TEST(compressor, filter_redundant_conjectures_chunked_identity) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string pairRow = kFtaChain
        + "(>[9,10,11](in3[9,10,11,4])(>[12](in3[12,10,11,4])(preorder[1,4,9,12]))))";
    const std::string antisymmetricRow = kFtaChain
        + "(>[9,10](preorder[1,4,9,10])(>[](preorder[1,4,10,9])!(=[9,2]))))";
    const std::string boundRow = kFtaChain
        + "(>[9](preorder[1,4,7,9])(>[](preorder[1,4,6,9])!(=[9,2]))))";
    const std::string b9Row = kFtaChain
        + "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[12,10,13,5])(>[](preorder[1,4,6,10])"
          "(>[](preorder[1,4,11,13])(preorder[1,4,9,12]))))))";
    const std::string bridge = kFtaChain + "(AnchorGauss[1,2,3,4,5,6,7,8]))";
    const std::string contradictoryRow = kForcedPremises + "(>[]!(=[9,2])(preorder[1,4,9,10])))))";
    const std::vector<std::string> conjectures = {
        pairRow, antisymmetricRow, boundRow, b9Row, bridge, kForcedHeadRow, kForcedOtherRow, contradictoryRow
    };
    const std::unordered_set<std::string> forcedTestOnly = { antisymmetricRow };
    const std::vector<std::string> rules = filterTestRules();

    std::vector<gl::RedundantConjecture> baseDropped;
    std::vector<std::vector<gl::ForcedValue>> baseForced;
    const std::vector<std::string> baseKept = gl::filterRedundantConjectures(
        ea, conjectures, rules, 3, baseDropped, baseForced, forcedTestOnly, 1000);
    ASSERT_TRUE((baseKept == std::vector<std::string>{ antisymmetricRow, b9Row, bridge, kForcedHeadRow }));
    ASSERT_EQ(baseDropped.size(), static_cast<std::size_t>(4));
    ASSERT_EQ(baseDropped[0].conjecture, pairRow);
    ASSERT_EQ(baseDropped[0].reason, std::string("equal 12 9"));
    ASSERT_EQ(baseDropped[1].conjecture, boundRow);
    ASSERT_EQ(baseDropped[1].reason, std::string("premise (preorder[1,4,6,9])"));
    ASSERT_EQ(baseDropped[2].conjecture, kForcedOtherRow);
    ASSERT_EQ(baseDropped[2].reason, std::string("forced 9 2"));
    ASSERT_EQ(baseDropped[3].conjecture, contradictoryRow);
    ASSERT_EQ(baseDropped[3].reason, std::string("contradictory premises"));
    ASSERT_EQ(baseForced.size(), static_cast<std::size_t>(8));
    for (std::size_t i : { 0, 1, 2, 3, 4, 7 }) ASSERT_TRUE(baseForced[i].empty());
    for (std::size_t i : { 5, 6 }) {
        ASSERT_EQ(baseForced[i].size(), static_cast<std::size_t>(1));
        ASSERT_EQ(baseForced[i][0].variable, std::string("9"));
        ASSERT_EQ(baseForced[i][0].value, std::string("2"));
    }

    for (const std::size_t chunkSize : {
             static_cast<std::size_t>(5), static_cast<std::size_t>(2), static_cast<std::size_t>(1) }) {
        std::vector<gl::RedundantConjecture> chunkDropped;
        std::vector<std::vector<gl::ForcedValue>> chunkForced;
        const std::vector<std::string> chunkKept = gl::filterRedundantConjectures(
            ea, conjectures, rules, 3, chunkDropped, chunkForced, forcedTestOnly, chunkSize);
        ASSERT_TRUE(chunkKept == baseKept);
        ASSERT_EQ(chunkDropped.size(), baseDropped.size());
        for (std::size_t i = 0; i < baseDropped.size(); ++i) {
            ASSERT_EQ(chunkDropped[i].conjecture, baseDropped[i].conjecture);
            ASSERT_EQ(chunkDropped[i].reason, baseDropped[i].reason);
        }
        ASSERT_EQ(chunkForced.size(), baseForced.size());
        for (std::size_t i = 0; i < baseForced.size(); ++i) {
            ASSERT_EQ(chunkForced[i].size(), baseForced[i].size());
            for (std::size_t j = 0; j < baseForced[i].size(); ++j) {
                ASSERT_EQ(chunkForced[i][j].variable, baseForced[i][j].variable);
                ASSERT_EQ(chunkForced[i][j].value, baseForced[i][j].value);
            }
        }
    }

    // Negative coverage, run by hand: chunkSize == 0 asserts.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_FILTER_CHUNK_SIZE");
    if (invalid && *invalid == "zero") {
        std::vector<gl::RedundantConjecture> zeroDropped;
        std::vector<std::vector<gl::ForcedValue>> zeroForced;
        (void)gl::filterRedundantConjectures(ea, conjectures, rules, 3, zeroDropped, zeroForced, forcedTestOnly, 0);
        ASSERT_TRUE(false);
    }
}

TEST(compressor, destroy_compression_block_releases_raw_extent_slab) {
    auto makeSampleExpr = [](int16_t seed) {
        gl::IntEncodedExpr e{};
        e.nameId = seed;
        e.originalId = static_cast<int16_t>(seed * 3 + 1);
        e.validityId = 1;
        e.arity = 1;
        e.maxIteration = -1;
        return e;
    };

    gl::tests::ProverFixture ea(std::string("FTA"));
    ASSERT_FALSE(gl::staticMemory().useExtent());
    const std::filesystem::path dir = std::filesystem::path(".debug") / "test_cf_extent_slab";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    gl::staticMemory().openExtentFile(dir / "extent.bin", 0);
    ASSERT_TRUE(gl::staticMemory().useExtent());

    {
        // Idempotent helper coverage: no-op without slab, frees once when raw-evicted.
        gl::Memory helperLb;
        helperLb.releaseExtentSlab();
        helperLb.setExprKey("(cf_helper_extent_test)");
        helperLb.isActive = true;
        helperLb.nameMap.encode("main");
        for (int16_t i = 0; i < 20; ++i) helperLb.intEncodedStatements.push_back(makeSampleExpr(i));
        helperLb.deloadStaticContainersRaw(dir.string());
        ASSERT_EQ(gl::staticMemory().extentSlabRegistry().size(), static_cast<std::size_t>(1));
        helperLb.releaseExtentSlab();
        ASSERT_TRUE(gl::staticMemory().extentSlabRegistry().empty());
        ASSERT_EQ(gl::staticMemory().extentAllocatedBytes(), int64_t{ 0 });
        ASSERT_EQ(gl::staticMemory().extentLiveBytes(), int64_t{ 0 });
        helperLb.releaseExtentSlab();
        ASSERT_TRUE(gl::staticMemory().extentSlabRegistry().empty());
        gl::staticMemory().trimExtentFile();
        ASSERT_EQ(gl::staticMemory().extentFileBytes(), int64_t{ 0 });
    }

    ea.setCompressionMode(true);
    gl::Memory* block = ea.createCompressionBlock();
    block->setExprKey("(cf_extent_test)");
    block->isActive = true;
    block->nameMap.encode("main");
    for (int16_t i = 0; i < 20; ++i) block->intEncodedStatements.push_back(makeSampleExpr(i));
    block->deloadStaticContainersRaw(dir.string());
    ASSERT_FALSE(block->lbMemory.manager.resident());
    ASSERT_EQ(gl::staticMemory().extentSlabRegistry().size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(gl::staticMemory().extentAllocatedBytes() > 0);
    ASSERT_TRUE(gl::staticMemory().extentLiveBytes() > 0);

    block->ensureLoadedForRead(dir.string());
    ASSERT_TRUE(block->lbMemory.manager.resident());
    ASSERT_TRUE(gl::staticMemory().extentAllocatedBytes() > 0);

    ea.destroyCompressionBlock(block);
    gl::staticMemory().trimExtentFile();
    ASSERT_TRUE(gl::staticMemory().extentSlabRegistry().empty());
    ASSERT_EQ(gl::staticMemory().extentAllocatedBytes(), int64_t{ 0 });
    ASSERT_EQ(gl::staticMemory().extentLiveBytes(), int64_t{ 0 });
    ASSERT_EQ(gl::staticMemory().extentFileBytes(), int64_t{ 0 });

    ea.setCompressionMode(false);
    gl::staticMemory().closeExtentFile();
    ASSERT_FALSE(gl::staticMemory().useExtent());
    std::filesystem::remove_all(dir, ec);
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
    // Anchor arguments are constants: a variable may go to one, an anchor
    // argument only to itself (D-988). s(a) = b =>
    // a <= b reaches s(0) = a, 2 <= a => 0 <= a by sending a to 0, but
    // s(0) = a => 0 <= a does not reach s(b) = a, 2 <= a => b <= a by
    // sending 0 to b.
    const std::string variableSuccessor = kFtaChain + "(>[9,10](in2[9,10,3])(preorder[1,4,9,10])))";
    const std::string zeroSuccessor = kFtaChain
        + "(>[9](in2[2,9,3])(>[](preorder[1,4,7,9])(preorder[1,4,2,9]))))";
    ASSERT_TRUE(subsumes(variableSuccessor, zeroSuccessor, kFtaCommutative));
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

// ---------------------------------------------------------------------------
// A constant instance is subsumed (D-988)
// ---------------------------------------------------------------------------

namespace {
// a + b = c, d | b, d | c => d | a (divisibility: preorder over the product
// at anchor position 5).
const std::string kGeneralDivides = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,5,12,10])(>[](preorder[1,5,12,11])"
      "(preorder[1,5,12,9])))))";
// a + b = c, 2 | b, 2 | c => 2 | a: kGeneralDivides with the anchor's 2
// (position 7) for d.
const std::string kTwoDivides = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,5,7,10])(>[](preorder[1,5,7,11])"
      "(preorder[1,5,7,9])))))";
// a + b = c, 1 | b, 1 | c => 1 | a: the same relation with another constant.
const std::string kOneDivides = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,5,6,10])(>[](preorder[1,5,6,11])"
      "(preorder[1,5,6,9])))))";
// a + b = c, 1 <= b, 1 <= c => 1 <= a: another relation (the order of the sum,
// position 4) and another constant.
const std::string kOneBelow = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,10])(>[](preorder[1,4,6,11])"
      "(preorder[1,4,6,9])))))";
// a + b = c, d <= a => d <= c
const std::string kGeneralBound = kFtaChain
    + "(>[9,10,11](in3[9,10,11,4])(>[12](preorder[1,4,12,9])(preorder[1,4,12,11]))))";
// a + 1 = c, 2 <= a => 2 <= c: kGeneralBound with 1 for b and 2 for d.
const std::string kTwoConstants = kFtaChain
    + "(>[9,10](in3[9,6,10,4])(>[](preorder[1,4,7,9])(preorder[1,4,7,10]))))";
} // namespace

// A conjecture subsumes its instance with an anchor argument for one or more
// of its variables, also with as many premises; never the other way round,
// and two rows that differ in a constant or a relation only do not subsume
// each other. A renaming with as many premises is no instance.
TEST(compressor, conjecture_subsumes_its_constant_instance) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const auto subsumes = [&](const std::string& general, const std::string& instance) {
        return gl::conjectureSubsumes(atomChain(configurations, general, kFtaCommutative),
            atomChain(configurations, instance, kFtaCommutative));
    };
    // One constant, as many premises.
    ASSERT_TRUE(subsumes(kGeneralDivides, kTwoDivides));
    ASSERT_TRUE(subsumes(kGeneralDivides, kOneDivides));
    // Two constants, as many premises: b goes to 1, d to 2.
    ASSERT_TRUE(subsumes(kGeneralBound, kTwoConstants));
    // The instance does not subsume its general row: an anchor argument goes
    // to itself only.
    ASSERT_FALSE(subsumes(kTwoDivides, kGeneralDivides));
    ASSERT_FALSE(subsumes(kTwoConstants, kGeneralBound));
    // Another constant, or another relation and constant.
    ASSERT_FALSE(subsumes(kTwoDivides, kOneDivides));
    ASSERT_FALSE(subsumes(kOneDivides, kTwoDivides));
    ASSERT_FALSE(subsumes(kTwoDivides, kOneBelow));
    ASSERT_FALSE(subsumes(kOneBelow, kTwoDivides));
    ASSERT_FALSE(subsumes(kGeneralDivides, kOneBelow));
    // A renaming with as many premises sends no variable to a constant:
    // b + a = c, 1 <= a => b < c is a + b = c, 1 <= b => a < c renamed.
    const std::string renamedSubsumer = kFtaChain
        + "(>[10,9,11](in3[10,9,11,4])(>[](preorder[1,4,6,9])(strictOrder[1,4,10,11]))))";
    ASSERT_FALSE(subsumes(kSubsumer, renamedSubsumer));
    ASSERT_FALSE(subsumes(renamedSubsumer, kSubsumer));
    ASSERT_FALSE(subsumes(kGeneralDivides, kGeneralDivides));
}

// The fewer-premise test judges a general row before its instances (more
// variables first within a premise count), so an instance listed first still
// goes, citing the general row; a supplied instance stays; two rows that
// differ in a constant only both stay.
TEST(compressor, drop_subsumed_conjectures_drops_constant_instances_in_any_list_order) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = gl::dropSubsumedConjectures(
        { kTwoDivides, kTwoConstants, kOneBelow, kGeneralDivides, kGeneralBound }, {}, configurations,
        kFtaCommutative, dropped);
    ASSERT_TRUE((kept == std::vector<std::string>{ kOneBelow, kGeneralDivides, kGeneralBound }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(dropped[0].conjecture, kTwoDivides);
    ASSERT_EQ(dropped[0].reason, "subsumed " + kGeneralDivides);
    ASSERT_EQ(dropped[1].conjecture, kTwoConstants);
    ASSERT_EQ(dropped[1].reason, "subsumed " + kGeneralBound);

    // A supplied instance stays.
    std::vector<gl::RedundantConjecture> supplied;
    ASSERT_TRUE((gl::dropSubsumedConjectures({ kTwoDivides, kGeneralDivides }, { kTwoDivides }, configurations,
        kFtaCommutative, supplied) == std::vector<std::string>{ kTwoDivides, kGeneralDivides }));
    ASSERT_TRUE(supplied.empty());

    // Two instances of different constants, without their general row.
    std::vector<gl::RedundantConjecture> none;
    ASSERT_TRUE((gl::dropSubsumedConjectures({ kTwoDivides, kOneDivides, kOneBelow }, {}, configurations,
        kFtaCommutative, none) == std::vector<std::string>{ kTwoDivides, kOneDivides, kOneBelow }));
    ASSERT_TRUE(none.empty());
}

// anchorTypingFactsFromFactFiles intersects positive (in[slot_i,slot_j]) pairs
// derived from the unique matching anchor row in each counterexample fact file,
// ignores negated rows, and handles empty intersections and asserted inputs.
TEST(compressor, anchor_typing_facts_from_fact_files_intersects_anchor_in_rows) {
    const std::string ftaAnchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    ASSERT_TRUE(gl::anchorTypingFactsFromFactFiles(ftaAnchor, {}).empty());

    const std::vector<std::string> file1 = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(AnchorPeano[N,i0,s,+,*,i1])",
        "(in[i0,N])",
        "!(in[i0,N])",
        "(in[i1,N])",
        "(in[i2,N])",
        "!(in[i2,N])",
        "(in[i3,N])"
    };
    const std::unordered_set<std::string> singleExpected = { "(in[2,1])", "(in[6,1])", "(in[7,1])" };
    ASSERT_EQ(gl::anchorTypingFactsFromFactFiles(ftaAnchor, { file1 }), singleExpected);

    const std::vector<std::string> file2 = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i0,N])",
        "(in[i1,N])"
    };
    const std::unordered_set<std::string> intersectedExpected = { "(in[2,1])", "(in[6,1])" };
    ASSERT_EQ(gl::anchorTypingFactsFromFactFiles(ftaAnchor, { file1, file2 }), intersectedExpected);

    // Negated-only / zero positive `in` rows produce an empty set and empty intersection.
    const std::vector<std::string> noPositiveInFile = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "!(in[i0,N])",
        "!(in[i1,N])"
    };
    ASSERT_TRUE(gl::anchorTypingFactsFromFactFiles(ftaAnchor, { noPositiveInFile }).empty());
    ASSERT_TRUE(gl::anchorTypingFactsFromFactFiles(ftaAnchor, { file1, noPositiveInFile }).empty());

    // Negative coverage, run by hand: malformed anchors, empty fact files,
    // missing/duplicate anchor rows, and anchor arity mismatches assert.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_ANCHOR_TYPING_FACTS");
    if (invalid && *invalid == "non_anchor")
        (void)gl::anchorTypingFactsFromFactFiles("(in[1,2])", { file1 });
    if (invalid && *invalid == "no_slots")
        (void)gl::anchorTypingFactsFromFactFiles("(AnchorFTA[])", { file1 });
    if (invalid && *invalid == "empty_file")
        (void)gl::anchorTypingFactsFromFactFiles(ftaAnchor, { {} });
    if (invalid && *invalid == "missing_anchor")
        (void)gl::anchorTypingFactsFromFactFiles(ftaAnchor, { { "(in[i0,N])" } });
    if (invalid && *invalid == "duplicate_anchor")
        (void)gl::anchorTypingFactsFromFactFiles(ftaAnchor, {
            { "(AnchorFTA[N,i0,s,+,*,i1,i2,id])", "(AnchorFTA[N,i0,s,+,*,i1,i2,id])" } });
    if (invalid && *invalid == "arity_mismatch")
        (void)gl::anchorTypingFactsFromFactFiles(ftaAnchor, { { "(AnchorFTA[N,i0,s])" } });
}

// A typed general row discharges positive (in[u, w]) premises when both
// arguments resolve to anchor constants whose (in[c1, c2]) fact holds across
// every counterexample fact file, preserving transitivity and premise-order
// independence; never when the typing fact is absent or a variable stays unbound.
TEST(compressor, conjecture_subsumes_discharges_anchor_typing_premises_for_constants) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    // Row 5: a in N, EnumerationRelationSet1(0, a, P) => sequence(0, 0, P)
    const std::string row5Typed = kFtaChain
        + "(>[9](in[9,1])(>[10](EnumerationRelationSet1[2,9,10])(sequence[1,4,2,2,10]))))";
    // Constant instances a = 1 (slot 6) and a = 2 (slot 7) without in[...]:
    const std::string constOne = kFtaChain
        + "(>[9](EnumerationRelationSet1[2,6,9])(sequence[1,4,2,2,9])))";
    const std::string constTwo = kFtaChain
        + "(>[9](EnumerationRelationSet1[2,7,9])(sequence[1,4,2,2,9])))";
    // Untyped general form (no in[9,1] premise):
    const std::string row5Untyped = kFtaChain
        + "(>[9,10](EnumerationRelationSet1[2,9,10])(sequence[1,4,2,2,10])))";
    // Disconnected typing premise in[11,1]: variable 11 never binds to any constant:
    const std::string disconnectedTyping = kFtaChain
        + "(>[11](in[11,1])(>[9](EnumerationRelationSet1[2,6,9])(sequence[1,4,2,2,9]))))";

    const gl::AtomChainConjecture row5Shape = atomChain(configurations, row5Typed, kFtaCommutative);
    const gl::AtomChainConjecture constOneShape = atomChain(configurations, constOne, kFtaCommutative);
    const gl::AtomChainConjecture constTwoShape = atomChain(configurations, constTwo, kFtaCommutative);
    const gl::AtomChainConjecture untypedShape = atomChain(configurations, row5Untyped, kFtaCommutative);
    const gl::AtomChainConjecture disconnectedShape = atomChain(configurations, disconnectedTyping, kFtaCommutative);

    const std::unordered_set<std::string> typingFacts = { "(in[2,1])", "(in[6,1])", "(in[7,1])" };
    ASSERT_TRUE(gl::conjectureSubsumes(row5Shape, constOneShape, typingFacts));
    ASSERT_TRUE(gl::conjectureSubsumes(row5Shape, constTwoShape, typingFacts));

    // Without the matching anchor-typing fact, subsumption must refuse.
    ASSERT_FALSE(gl::conjectureSubsumes(row5Shape, constOneShape, {}));
    ASSERT_FALSE(gl::conjectureSubsumes(row5Shape, constOneShape, { "(in[2,1])" }));

    // A constant instance never subsumes the general row, nor does a
    // disconnected typing premise discharge.
    ASSERT_FALSE(gl::conjectureSubsumes(constOneShape, row5Shape, typingFacts));
    ASSERT_FALSE(gl::conjectureSubsumes(disconnectedShape, constOneShape, typingFacts));

    // Untyped general form still subsumes the typed general row even with
    // anchor-typing facts enabled, and takes precedence in dropSubsumedConjectures.
    ASSERT_TRUE(gl::conjectureSubsumes(untypedShape, row5Shape, typingFacts));
    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = gl::dropSubsumedConjectures(
        { row5Typed, row5Untyped, constOne }, {}, configurations, kFtaCommutative, dropped, typingFacts);
    ASSERT_EQ(kept, std::vector<std::string>{ row5Untyped });
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(2));

    // Transitivity chain S < R < T with non-anchor set variable in S:
    // S: a in X, fXY(f, X, N) => inSequence(N, a, f)
    // R: a in N, fXY(f, N, N) => inSequence(N, a, f)
    // T: fXY(f, N, N) => inSequence(N, 1, f)
    const std::string chainS = kFtaChain
        + "(>[9,10](in[9,10])(>[11](fXY[11,10,1])(inSequence[1,9,11]))))";
    const std::string chainR = kFtaChain
        + "(>[9](in[9,1])(>[10](fXY[10,1,1])(inSequence[1,9,10]))))";
    const std::string chainT = kFtaChain
        + "(>[9](fXY[9,1,1])(inSequence[1,6,9])))";
    const gl::AtomChainConjecture shapeS = atomChain(configurations, chainS, kFtaCommutative);
    const gl::AtomChainConjecture shapeR = atomChain(configurations, chainR, kFtaCommutative);
    const gl::AtomChainConjecture shapeT = atomChain(configurations, chainT, kFtaCommutative);
    ASSERT_TRUE(gl::conjectureSubsumes(shapeS, shapeR, typingFacts));
    ASSERT_TRUE(gl::conjectureSubsumes(shapeR, shapeT, typingFacts));
    ASSERT_TRUE(gl::conjectureSubsumes(shapeS, shapeT, typingFacts));
    ASSERT_FALSE(gl::conjectureSubsumes(shapeR, shapeS, typingFacts));
    ASSERT_FALSE(gl::conjectureSubsumes(shapeT, shapeR, typingFacts));
    ASSERT_FALSE(gl::conjectureSubsumes(shapeT, shapeS, typingFacts));

    // Order independence across multiple `in` premises: in[9,1] precedes in[9,10],
    // while `9 -> 6` is bound only when in[9,10] matches in[6,9].
    const std::string multiInFrom = kFtaChain
        + "(>[9](in[9,1])(>[10](in[9,10])(>[](EnumerationSet1[2,10])(interval[1,4,2,2,10])))))";
    const std::string multiInTo = kFtaChain
        + "(>[9](in[6,9])(>[](EnumerationSet1[2,9])(interval[1,4,2,2,9]))))";
    ASSERT_TRUE(gl::conjectureSubsumes(
        atomChain(configurations, multiInFrom, kFtaCommutative),
        atomChain(configurations, multiInTo, kFtaCommutative),
        typingFacts));
}

// dropSubsumedConjectures uses pairwise bucketed dominance so typed general
// rows drop constant instances and strictly weaker typed variants drop in
// every input list order; supplied instances stay.
TEST(compressor, drop_subsumed_conjectures_drops_constant_instances_of_typed_general_row) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::string row5Typed = kFtaChain
        + "(>[9](in[9,1])(>[10](EnumerationRelationSet1[2,9,10])(sequence[1,4,2,2,10]))))";
    const std::string constOne = kFtaChain
        + "(>[9](EnumerationRelationSet1[2,6,9])(sequence[1,4,2,2,9])))";
    const std::string constTwo = kFtaChain
        + "(>[9](EnumerationRelationSet1[2,7,9])(sequence[1,4,2,2,9])))";
    const std::unordered_set<std::string> typingFacts = { "(in[2,1])", "(in[6,1])", "(in[7,1])" };

    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = gl::dropSubsumedConjectures(
        { constOne, constTwo, row5Typed }, {}, configurations, kFtaCommutative, dropped, typingFacts);
    ASSERT_EQ(kept, std::vector<std::string>{ row5Typed });
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(dropped[0].conjecture, constOne);
    ASSERT_EQ(dropped[0].reason, "subsumed " + row5Typed);
    ASSERT_EQ(dropped[1].conjecture, constTwo);
    ASSERT_EQ(dropped[1].reason, "subsumed " + row5Typed);

    std::vector<gl::RedundantConjecture> suppliedDropped;
    const std::vector<std::string> suppliedKept = gl::dropSubsumedConjectures(
        { constOne, row5Typed }, { constOne }, configurations, kFtaCommutative, suppliedDropped, typingFacts);
    ASSERT_EQ(suppliedKept, (std::vector<std::string>{ constOne, row5Typed }));
    ASSERT_TRUE(suppliedDropped.empty());

    // Counterexample A (D-988) + transitivity S < R < T in both forward and reversed orders:
    // nonTypingCount(S)=2 vs nonTypingCount(R)=1 must still keep S and drop R and T citing S.
    const std::string chainS = kFtaChain
        + "(>[9,10](in[9,10])(>[11](fXY[11,10,1])(inSequence[1,9,11]))))";
    const std::string chainR = kFtaChain
        + "(>[9](in[9,1])(>[10](fXY[10,1,1])(inSequence[1,9,10]))))";
    const std::string chainT = kFtaChain
        + "(>[9](fXY[9,1,1])(inSequence[1,6,9])))";
    for (const auto& input : {
             std::vector<std::string>{ chainS, chainR, chainT },
             std::vector<std::string>{ chainT, chainR, chainS } }) {
        std::vector<gl::RedundantConjecture> transDropped;
        const std::vector<std::string> transKept = gl::dropSubsumedConjectures(
            input, {}, configurations, kFtaCommutative, transDropped, typingFacts);
        ASSERT_EQ(transKept, std::vector<std::string>{ chainS });
        ASSERT_EQ(transDropped.size(), static_cast<std::size_t>(2));
        for (const auto& d : transDropped) {
            ASSERT_EQ(d.reason, "subsumed " + chainS);
        }
    }

    // Counterexample B (D-766): fewer-premise general row S_int drops extra-typing rows
    // R_int_N and R_int_M even when R has more variables via a typing premise, in both orders.
    const std::string sInt = kFtaChain
        + "(>[9](EnumerationSet1[2,9])(interval[1,4,2,2,9])))";
    const std::string rIntN = kFtaChain
        + "(>[9](in[9,1])(>[10](EnumerationSet1[2,10])(interval[1,4,2,2,10]))))";
    const std::string rIntM = kFtaChain
        + "(>[9,10](in[10,9])(>[](EnumerationSet1[2,9])(interval[1,4,2,2,9]))))";
    for (const std::string& weaker : { rIntN, rIntM }) {
        for (const auto& input : {
                 std::vector<std::string>{ sInt, weaker },
                 std::vector<std::string>{ weaker, sInt } }) {
            std::vector<gl::RedundantConjecture> fewerDropped;
            const std::vector<std::string> fewerKept = gl::dropSubsumedConjectures(
                input, {}, configurations, kFtaCommutative, fewerDropped, typingFacts);
            ASSERT_EQ(fewerKept, std::vector<std::string>{ sInt });
            ASSERT_EQ(fewerDropped.size(), static_cast<std::size_t>(1));
            ASSERT_EQ(fewerDropped[0].conjecture, weaker);
            ASSERT_EQ(fewerDropped[0].reason, "subsumed " + sInt);
        }
    }
}

// Above the parallel pair threshold (256 pairs), pre-parsed, bitmask-filtered,
// parallel dropSubsumedConjectures matches a sequential pairwise reference
// calling conjectureSubsumes and conjectureSymmetricEquivalent directly,
// covering asymmetric subsumption, typing discharge, supplied rows, bitmask
// mismatches, and commutative-twin symmetric equivalence.
TEST(compressor, drop_subsumed_conjectures_parallel_matches_pairwise_reference) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::unordered_set<std::string> typingFacts = { "(in[2,1])", "(in[6,1])", "(in[7,1])" };
    const std::vector<std::string> conjectures = {
        kFtaChain + "(>[9,10](in[9,10])(>[11](fXY[11,10,1])(inSequence[1,9,11]))))",
        kFtaChain + "(>[9](in[9,1])(>[10](fXY[10,1,1])(inSequence[1,9,10]))))",
        kFtaChain + "(>[9](fXY[9,1,1])(inSequence[1,6,9])))",
        kFtaChain + "(>[9](fXY[9,1,1])(inSequence[1,7,9])))",
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](in[9,1])(inSequence[1,9,11]))))",
        kFtaChain + "(>[9,10,11](in3[10,9,11,4])(>[](in[10,1])(inSequence[1,10,11]))))",
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](in[10,1])(inSequence[1,9,11]))))",
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(inSequence[1,9,11])))",
        kFtaChain + "(>[9,10,11](in3[10,9,11,4])(inSequence[1,10,11])))",
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](in2[9,10,3])(inSequence[1,9,11]))))",
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](in2[10,9,3])(inSequence[1,9,11]))))",
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,9,10])(inSequence[1,9,11]))))",
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](strictOrder[1,4,9,10])(inSequence[1,9,11]))))",
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](EnumerationSet1[2,9])(inSequence[1,9,11]))))",
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](EnumerationSet1[2,10])(inSequence[1,9,11]))))",
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](sequence[1,4,2,9,11])(inSequence[1,9,11]))))",
        kFtaChain + "(>[9,10,11,12](appendToSequence[9,10,11,12])(inSequence[1,9,12])))",
        kFtaChain + "(>[9,10,11,12](appendToSequence[9,10,11,12])(>[](in[9,1])(inSequence[1,9,12]))))",
        kFtaChain + "(>[9,10](in[9,1])(>[](in2[9,10,3])(inSequence[1,9,10]))))",
        kFtaChain + "(>[9,10](in2[9,10,3])(inSequence[1,9,10])))",
        kFtaChain + "(>[9,10](in2[9,10,3])(>[](preorder[1,4,9,10])(inSequence[1,9,10]))))",
        kFtaChain + "(>[9,10](in2[9,10,3])(>[](strictOrder[1,4,9,10])(inSequence[1,9,10]))))",
    };
    ASSERT_TRUE(conjectures.size() * (conjectures.size() - 1) >= static_cast<std::size_t>(256));
    const std::unordered_set<std::string> supplied = { conjectures[2] };

    const std::size_t m = conjectures.size();
    std::vector<gl::AtomChainConjecture> shapes(m);
    for (std::size_t i = 0; i < m; ++i) shapes[i] = atomChain(configurations, conjectures[i], kFtaCommutative);
    std::vector<std::vector<char>> sub(m, std::vector<char>(m, 0));
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            if (i != j && (gl::conjectureSubsumes(shapes[i], shapes[j], typingFacts)
                           || gl::conjectureSymmetricEquivalent(shapes[i], shapes[j]))) {
                sub[i][j] = 1;
            }
        }
    }
    const auto prefers = [&](std::size_t a, std::size_t b) {
        if (shapes[a].premises.size() != shapes[b].premises.size())
            return shapes[a].premises.size() < shapes[b].premises.size();
        const bool sa = supplied.count(conjectures[a]) != 0;
        const bool sb = supplied.count(conjectures[b]) != 0;
        if (sa != sb) return sa;
        if (shapes[a].variables.size() != shapes[b].variables.size())
            return shapes[a].variables.size() > shapes[b].variables.size();
        return a < b;
    };
    const auto dominates = [&](std::size_t a, std::size_t b) {
        return sub[a][b] != 0 && (sub[b][a] == 0 || prefers(a, b));
    };
    std::vector<int> state(m, 0);
    std::vector<std::size_t> refSubsumer(m, m);
    for (std::size_t i = 0; i < m; ++i) if (supplied.count(conjectures[i]) != 0) state[i] = 1;
    while (true) {
        bool anyUndecided = false, anyNewlyKept = false;
        for (std::size_t i = 0; i < m; ++i) {
            if (state[i] != 0) continue;
            anyUndecided = true;
            bool hasLive = false;
            for (std::size_t j = 0; j < m; ++j) {
                if (j != i && state[j] != 2 && dominates(j, i)) { hasLive = true; break; }
            }
            if (!hasLive) { state[i] = 1; anyNewlyKept = true; }
        }
        if (!anyUndecided) break;
        bool anyDropped = false;
        for (std::size_t i = 0; i < m; ++i) {
            if (state[i] != 0) continue;
            for (std::size_t j = 0; j < m; ++j) {
                if (state[j] == 1 && dominates(j, i)) {
                    state[i] = 2;
                    refSubsumer[i] = j;
                    anyDropped = true;
                    break;
                }
            }
        }
        if (!anyNewlyKept && !anyDropped) {
            std::size_t best = m;
            for (std::size_t i = 0; i < m; ++i)
                if (state[i] == 0 && (best == m || prefers(i, best))) best = i;
            state[best] = 1;
        }
    }
    std::vector<std::string> refKept;
    std::vector<gl::RedundantConjecture> refDropped;
    for (std::size_t i = 0; i < m; ++i) {
        if (refSubsumer[i] == m) refKept.push_back(conjectures[i]);
        else refDropped.push_back({ conjectures[i], "subsumed " + conjectures[refSubsumer[i]] });
    }
    ASSERT_TRUE(refDropped.size() >= static_cast<std::size_t>(5));

    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = gl::dropSubsumedConjectures(
        conjectures, supplied, configurations, kFtaCommutative, dropped, typingFacts);
    ASSERT_EQ(kept, refKept);
    ASSERT_EQ(dropped.size(), refDropped.size());
    for (std::size_t i = 0; i < refDropped.size(); ++i) {
        ASSERT_EQ(dropped[i].conjecture, refDropped[i].conjecture);
        ASSERT_EQ(dropped[i].reason, refDropped[i].reason);
    }
}

// The builder of a reduced conjecture: the anchor, the other premises in
// their order and the conclusion, every name bound at its first occurrence,
// as the batch's conjectures are written.
TEST(compressor, conjecture_without_premise_writes_the_chain_without_one_premise) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    // a + b = c, s(a) = c, a <= b => a <= c
    const std::string row = kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](in2[9,11,3])"
        "(>[](preorder[1,4,9,10])(preorder[1,4,9,11])))))";
    const gl::AtomChainConjecture shape = atomChain(configurations, row, {});
    ASSERT_EQ(gl::conjectureWithoutPremise(shape, 0),
        kFtaChain + "(>[9,11](in2[9,11,3])(>[10](preorder[1,4,9,10])(preorder[1,4,9,11]))))");
    ASSERT_EQ(gl::conjectureWithoutPremise(shape, 1),
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,9,10])(preorder[1,4,9,11]))))");
    ASSERT_EQ(gl::conjectureWithoutPremise(shape, 2),
        kFtaChain + "(>[9,10,11](in3[9,10,11,4])(>[](in2[9,11,3])(preorder[1,4,9,11]))))");

    // Negative coverage, run by hand: a premise the chain does not have, and
    // a removal that leaves a variable of the conclusion unbound, assert.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_UNNEEDED_PREMISE");
    if (invalid && *invalid == "premise")
        (void)gl::conjectureWithoutPremise(shape, 3);
    if (invalid && *invalid == "unbound")
        (void)gl::conjectureWithoutPremise(atomChain(configurations, kGeneralBound, {}), 0);
}

TEST(compressor, anchor_domain_set_returns_unique_power_set_slot) {
    gl::tests::ProverFixture fta(std::string("FTA"));
    ASSERT_EQ(gl::anchorDomainSet("(AnchorFTA[1,2,3,4,5,6,7,8])",
        fta.definitionRegistry().configurations()), std::string("1"));
    gl::tests::ProverFixture peano(std::string("Peano"));
    ASSERT_EQ(gl::anchorDomainSet("(AnchorPeano[1,2,3,4,5,6])",
        peano.definitionRegistry().configurations()), std::string("1"));

    // Synthetic anchors with zero and two P(1) slots return empty string.
    ce::CoreExpressionMap synthetic;
    ce::CoreExpressionConfig noDomain;
    noDomain.definitionSets["1"] = { "(1)", true };
    noDomain.definitionSets["2"] = { "(1)", true };
    synthetic["AnchorNone"] = noDomain;
    ASSERT_EQ(gl::anchorDomainSet("(AnchorNone[1,2])", synthetic), std::string(""));

    ce::CoreExpressionConfig twoDomains;
    twoDomains.definitionSets["1"] = { "P(1)", true };
    twoDomains.definitionSets["2"] = { "P(1)", true };
    synthetic["AnchorTwo"] = twoDomains;
    ASSERT_EQ(gl::anchorDomainSet("(AnchorTwo[1,2])", synthetic), std::string(""));

    // Slot 0 must be the P(1) slot (matches ceParseJoinAtom's kAnchorFactNames[0] == "N").
    ce::CoreExpressionConfig slotOne;
    slotOne.definitionSets["1"] = { "(1)", true };
    slotOne.definitionSets["2"] = { "P(1)", true };
    synthetic["AnchorSlotOne"] = slotOne;
    ASSERT_EQ(gl::anchorDomainSet("(AnchorSlotOne[1,2])", synthetic), std::string(""));

    const auto invalid = gl::tests::testEnvironment("GL_TEST_ANCHOR_DOMAIN_SET");
    if (invalid && *invalid == "non_anchor")
        (void)gl::anchorDomainSet("(prime[1])", synthetic);
    if (invalid && *invalid == "unconfigured")
        (void)gl::anchorDomainSet("(AnchorMissing[1])", synthetic);
}

TEST(compressor, conjecture_with_domain_replacement_appends_typing_atoms) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    // a * b = c, !(d | c), prime(d) => 1 <= b
    const std::string row = kFtaChain + "(>[9,10,11](in3[9,10,11,5])(>[12]!(preorder[1,5,12,11])"
        "(>[](prime[1,4,5,6,7,12])(preorder[1,4,6,10])))))";
    const gl::AtomChainConjecture shape = atomChain(configurations, row, {});
    ASSERT_EQ(gl::conjectureWithDomainReplacement(shape, 2, { "(in[12,1])" }),
        kFtaChain + "(>[9,10,11](in3[9,10,11,5])(>[12]!(preorder[1,5,12,11])"
        "(>[](in[12,1])(preorder[1,4,6,10])))))");

    // Replacing a premise that binds a head variable preserves binding order.
    const std::string setRow = kFtaChain + "(>[9](hasMinimum[1,4,9])(subset[9,1])))";
    const gl::AtomChainConjecture setShape = atomChain(configurations, setRow, {});
    const std::string withTwo = gl::conjectureWithDomainReplacement(
        shape, 0, { "(in[10,1])", "(in[11,1])" });
    ASSERT_EQ(withTwo,
        kFtaChain + "(>[12,11]!(preorder[1,5,12,11])(>[](prime[1,4,5,6,7,12])"
        "(>[10](in[10,1])(>[](in[11,1])(preorder[1,4,6,10]))))))");

    const auto invalid = gl::tests::testEnvironment("GL_TEST_DOMAIN_REPLACEMENT");
    if (invalid && *invalid == "empty")
        (void)gl::conjectureWithDomainReplacement(shape, 2, {});
    if (invalid && *invalid == "tautology")
        (void)gl::conjectureWithDomainReplacement(setShape, 0, { "(subset[9,1])" });
    if (invalid && *invalid == "unbound")
        (void)gl::conjectureWithDomainReplacement(shape, 0, { "(in[9,1])" });
}

TEST(compressor, fact_file_domain_coverage_checks_every_file_and_non_domain_witnesses) {
    const gl::FactFileDomainCoverage empty = gl::factFileDomainCoverage({});
    ASSERT_FALSE(empty.everyFileHasIn);
    ASSERT_FALSE(empty.everyFileHasSubset);
    ASSERT_FALSE(empty.anyFileHasNonDomainIn);
    ASSERT_FALSE(empty.anyFileHasNonDomainSubset);

    const std::vector<std::string> completeNoNeg = {
        "(in[i0,N])", "(in[i0,set_0])", "!(in[i0,set_empty])",
        "(subset[set_0,N])", "(subset[set_0,set_1])", "!(subset[set_0,set_1])"
    };
    const gl::FactFileDomainCoverage noNegCov = gl::factFileDomainCoverage({ completeNoNeg });
    ASSERT_TRUE(noNegCov.everyFileHasIn);
    ASSERT_TRUE(noNegCov.everyFileHasSubset);
    ASSERT_FALSE(noNegCov.anyFileHasNonDomainIn);
    ASSERT_FALSE(noNegCov.anyFileHasNonDomainSubset);

    const std::vector<std::string> withNegWitnesses = {
        "(in[i0,N])", "!(in[nm1,N])", "(subset[set_0,N])", "!(subset[set_nm1,N])"
    };
    const gl::FactFileDomainCoverage negCov =
        gl::factFileDomainCoverage({ completeNoNeg, withNegWitnesses });
    ASSERT_TRUE(negCov.everyFileHasIn);
    ASSERT_TRUE(negCov.everyFileHasSubset);
    ASSERT_TRUE(negCov.anyFileHasNonDomainIn);
    ASSERT_TRUE(negCov.anyFileHasNonDomainSubset);

    // Partial multi-file: file 2 lacks positive (in[*,N]) while carrying !(in[nm1,N])
    // and non-N (in[i0,set_0]), so everyFileHasIn is false while anyFileHasNonDomainIn is true.
    const std::vector<std::string> missingInN = {
        "(in[i0,set_0])", "!(in[nm1,N])", "(subset[set_1,N])"
    };
    const gl::FactFileDomainCoverage partialCov =
        gl::factFileDomainCoverage({ completeNoNeg, missingInN });
    ASSERT_FALSE(partialCov.everyFileHasIn);
    ASSERT_TRUE(partialCov.everyFileHasSubset);
    ASSERT_TRUE(partialCov.anyFileHasNonDomainIn);
    ASSERT_FALSE(partialCov.anyFileHasNonDomainSubset);

    const auto invalid = gl::tests::testEnvironment("GL_TEST_DOMAIN_COVERAGE");
    if (invalid && *invalid == "bad_in_arity")
        (void)gl::factFileDomainCoverage({ { "(in[i0])" } });
    if (invalid && *invalid == "bad_subset_arity")
        (void)gl::factFileDomainCoverage({ { "(subset[set_0])" } });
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

TEST(compressor, indexed_reachability_matches_vector_constructor) {
    const gl::ExpressionWithValidity premise("P", "main");
    const gl::ExpressionWithValidity head("(goal)", "main");
    const gl::ExpressionWithValidity settler("S", "main");
    gl::CompressorNode node;
    node.head = head;
    node.premises.insert(premise);
    node.settlers = { settler };
    node.graph[head] = {
        { premise, gl::ExpressionWithValidity("T2", "main") },
        { gl::ExpressionWithValidity("T1", "other_scope"), gl::ExpressionWithValidity("T0", "main") }
    };
    node.graph[settler] = { { gl::ExpressionWithValidity("T1", "main") } };

    const std::vector<std::string> theorems = { "Unused", "T2", "T0", "T1" };
    std::unordered_map<std::string, std::size_t> theoremIndex;
    for (std::size_t i = 0; i < theorems.size(); ++i) theoremIndex.emplace(theorems[i], i);

    const gl::CompressorReachability vecBuilt(node, theorems);
    const gl::CompressorReachability idxBuilt =
        gl::CompressorReachability::fromTheoremIndex(node, theoremIndex);
    ASSERT_EQ(idxBuilt.theoremSeeds(), vecBuilt.theoremSeeds());
    ASSERT_EQ(idxBuilt.reachedTarget({}), vecBuilt.reachedTarget({}));
    ASSERT_EQ(idxBuilt.reachedTarget({"T2"}), vecBuilt.reachedTarget({"T2"}));
    ASSERT_EQ(idxBuilt.isDerivable({"T1", "T2"}), vecBuilt.isDerivable({"T1", "T2"}));
}

TEST(compressor, drop_subsumed_domain_special_shapes_prunes_redundant_domains_per_group) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();

    const auto makeRemConj = [](const std::string& domA, const std::string& domD) {
        return "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9]" + domA
            + "(>[10]" + domD + "!(>[11](in[11,1])!(remainder[1,4,5,9,10,11])))))";
    };
    const std::vector<std::string> domainsA = {
        "(in[9,1])", "(preorder[1,4,2,9])", "(preorder[1,4,6,9])", "(preorder[1,4,7,9])",
        "(preorder[1,5,2,9])", "(preorder[1,5,6,9])", "(preorder[1,5,7,9])", "(prime[1,4,5,6,7,9])"
    };
    const std::vector<std::string> domainsD = {
        "(preorder[1,4,6,10])", "(preorder[1,4,7,10])", "(prime[1,4,5,6,7,10])"
    };

    // Build all 24 surviving remainder special shapes plus an unrelated ordinary conjecture.
    std::vector<std::string> pool;
    for (const auto& da : domainsA) {
        for (const auto& dd : domainsD) pool.push_back(makeRemConj(da, dd));
    }
    const std::string unrelated =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(=[9,9])))";
    pool.push_back(unrelated);

    // Build simple facts over i0..i5 matching FTA1 domain extensions:
    // ext(in)=ext(0<=)=ext(1|)={i0..i5}; ext(1<=)={i1..i5}; ext(2<=)={i2..i5};
    // ext(2|)={i0,i2,i4}; ext(0|)={i0}; ext(prime)={i2,i3,i5}.
    std::vector<std::string> facts;
    facts.push_back("(AnchorFTA[N,i0,s,+,*,i1,i2,id])");
    for (int i = 0; i <= 5; ++i) {
        const std::string xi = "i" + std::to_string(i);
        facts.push_back("(in[" + xi + ",N])");
        facts.push_back("(preorder[N,+,i0," + xi + "])");
        if (i >= 1) facts.push_back("(preorder[N,+,i1," + xi + "])");
        if (i >= 2) facts.push_back("(preorder[N,+,i2," + xi + "])");
        if (i == 0) facts.push_back("(preorder[N,*,i0," + xi + "])");
        facts.push_back("(preorder[N,*,i1," + xi + "])");
        if (i % 2 == 0) facts.push_back("(preorder[N,*,i2," + xi + "])");
        if (i == 2 || i == 3 || i == 5) facts.push_back("(prime[N,+,*,i1,i2," + xi + "])");
    }

    // 1. All 24 remainder shapes reduce to 1 maximal survivor (exact Row 3), plus unrelated.
    const std::string row3 = makeRemConj("(in[9,1])", "(preorder[1,4,6,10])");
    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = gl::dropSubsumedDomainSpecialShapes(
        pool, { facts }, {}, {}, configurations, dropped);
    ASSERT_TRUE((kept == std::vector<std::string>{ row3, unrelated }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(23));
    for (const auto& d : dropped) {
        ASSERT_EQ(d.reason, std::string("domain-subsumed " + row3));
    }

    // 2. Empty factFiles is a no-op.
    std::vector<gl::RedundantConjecture> noFactsDropped;
    ASSERT_TRUE((gl::dropSubsumedDomainSpecialShapes(pool, {}, {}, {}, configurations, noFactsDropped) == pool));
    ASSERT_TRUE(noFactsDropped.empty());

    // 3. Multi-file fact tables: neither survives domination if inclusions disagree across files.
    const std::string cLe2 = makeRemConj("(in[9,1])", "(preorder[1,4,7,10])");
    const std::string cPrime = makeRemConj("(in[9,1])", "(prime[1,4,5,6,7,10])");
    const std::vector<std::string> file2 = {
        "(in[i0,N])", "(in[i1,N])",
        "(prime[N,+,*,i1,i2,i1])" // prime has i1 in file2, while 2<= has nothing in file2
    };
    std::vector<gl::RedundantConjecture> multiDropped;
    ASSERT_TRUE((gl::dropSubsumedDomainSpecialShapes(
        { cLe2, cPrime }, { facts, file2 }, {}, {}, configurations, multiDropped)
        == std::vector<std::string>{ cLe2, cPrime }));
    ASSERT_TRUE(multiDropped.empty());

    // 4. Disjoint groups (different fixed op slots: +,*,+ vs +,*,- represented by slot swaps) never subsume.
    const std::string otherFixed =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,5,6,9])"
        "(>[10](prime[1,4,5,6,7,10])!(>[11](in[11,1])!(remainder[1,5,4,9,10,11])))))";
    std::vector<gl::RedundantConjecture> groupDropped;
    ASSERT_TRUE((gl::dropSubsumedDomainSpecialShapes(
        { row3, otherFixed }, { facts }, {}, {}, configurations, groupDropped)
        == std::vector<std::string>{ row3, otherFixed }));
    ASSERT_TRUE(groupDropped.empty());

    // 5. Spared dominated row stays and still subsumes an even smaller non-spared row.
    const std::string cLe1_Le2 = makeRemConj("(preorder[1,4,6,9])", "(preorder[1,4,7,10])");
    const std::string cLe2_Prime = makeRemConj("(preorder[1,4,7,9])", "(prime[1,4,5,6,7,10])");
    std::vector<gl::RedundantConjecture> sparedDropped;
    const std::vector<std::string> sparedKept = gl::dropSubsumedDomainSpecialShapes(
        { row3, cLe1_Le2, cLe2_Prime }, { facts }, {}, { cLe1_Le2 }, configurations, sparedDropped);
    ASSERT_TRUE((sparedKept == std::vector<std::string>{ row3, cLe1_Le2 }));
    ASSERT_EQ(sparedDropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(sparedDropped[0].conjecture, cLe2_Prime);

    // 6. Held-out (unjudged) candidates are neither dropped nor allowed to subsume others.
    const std::string falseWide = makeRemConj("(in[9,1])", "(in[10,1])");
    std::vector<gl::RedundantConjecture> heldOutDropped;
    const std::vector<std::string> heldOutKept = gl::dropSubsumedDomainSpecialShapes(
        { falseWide, row3, cLe2_Prime }, { facts }, { falseWide }, {}, configurations, heldOutDropped);
    ASSERT_TRUE((heldOutKept == std::vector<std::string>{ falseWide, row3 }));
    ASSERT_EQ(heldOutDropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(heldOutDropped[0].conjecture, cLe2_Prime);
    ASSERT_EQ(heldOutDropped[0].reason, std::string("domain-subsumed " + row3));

    std::vector<gl::RedundantConjecture> bothHeldOutDropped;
    ASSERT_TRUE((gl::dropSubsumedDomainSpecialShapes(
        { row3, cLe2_Prime }, { facts }, { row3, cLe2_Prime }, {}, configurations, bothHeldOutDropped)
        == std::vector<std::string>{ row3, cLe2_Prime }));
    ASSERT_TRUE(bothHeldOutDropped.empty());
}

TEST(compressor, extract_symmetric_predicate_rules_and_twins) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string kFta = "(>[1,2,3,4,5,6,7,8]" + anchor;

    const std::string coprimeSym = kFta
        + "(>[9,10](coprime[1,4,5,6,9,10])(coprime[1,4,5,6,10,9])))";
    const std::string bez1Sym = kFta
        + "(>[9,10](bez1[1,4,5,6,9,10])(bez1[1,4,5,6,10,9])))";
    // Non-rules rejected: extra premise, swapped anchor slot, free extra variable, negated polarity, other anchor.
    const std::string extraPremise = kFta
        + "(>[9,10](in[9,1])(>[](coprime[1,4,5,6,9,10])(coprime[1,4,5,6,10,9]))))";
    const std::string swappedAnchorSlot = kFta
        + "(>[9](coprime[1,4,5,6,2,9])(coprime[1,4,5,6,9,2])))";
    const std::string freeNonAnchorSlot = kFta
        + "(>[9,10,11](coprime[1,4,5,11,9,10])(coprime[1,4,5,11,10,9])))";
    const std::string negatedPolarity = kFta
        + "(>[9,10]!(coprime[1,4,5,6,9,10])!(coprime[1,4,5,6,10,9])))";
    const std::string gaussAnchor = "(>[1,2,3,4,5,6](AnchorGauss[1,2,3,4,5,6])"
        "(>[7,8](coprime[1,4,5,6,7,8])(coprime[1,4,5,6,8,7])))";

    const std::vector<gl::SymmetricPredicateRule> rules = gl::extractSymmetricPredicateRules(
        { coprimeSym, coprimeSym, bez1Sym, extraPremise, swappedAnchorSlot, freeNonAnchorSlot,
          negatedPolarity, gaussAnchor },
        anchor, configurations);
    ASSERT_EQ(rules.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(rules[0].predName, std::string("coprime"));
    ASSERT_EQ(rules[0].anchorName, std::string("AnchorFTA"));
    ASSERT_EQ(rules[0].anchorArity, 8);
    ASSERT_EQ(rules[0].arity, 6);
    ASSERT_EQ(rules[0].slotA, 4);
    ASSERT_EQ(rules[0].slotB, 5);
    ASSERT_EQ(rules[0].anchorSlotPositions.size(), static_cast<std::size_t>(4));
    ASSERT_EQ(rules[1].predName, std::string("bez1"));

    // Positive & negated twin generation preserves leading '!'.
    const std::string cNeg = kFta
        + "(>[9,10](coprime[1,4,5,6,9,10])!(bez1[1,4,5,6,9,10])))";
    gl::AtomChainConjecture shape;
    ASSERT_TRUE(gl::readAtomChainConjecture(cNeg, configurations, {}, shape, rules));
    ASSERT_TRUE((shape.premiseTwins == std::vector<std::string>{ "(coprime[1,4,5,6,10,9])" }));
    ASSERT_EQ(shape.headTwin, std::string("!(bez1[1,4,5,6,10,9])"));

    // Symmetry rule extracted for AnchorFTA must NOT apply to a different anchor (AnchorGauss).
    const std::string cGauss =
        "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])"
        "(>[9,10](coprime[1,4,5,6,9,10])(coprime[1,4,5,6,10,9])))";
    gl::AtomChainConjecture gaussShape;
    ASSERT_TRUE(gl::readAtomChainConjecture(cGauss, configurations, {}, gaussShape, rules));
    ASSERT_TRUE((gaussShape.premiseTwins == std::vector<std::string>{ "" }));
    ASSERT_TRUE(gaussShape.headTwin.empty());

    // Equal arguments at swapped slots produce empty twin; wrong anchor constant prevents match.
    const std::string cSelfAndWrongSlot = kFta
        + "(>[9](coprime[1,4,5,6,9,9])(coprime[1,4,5,7,9,6])))";
    gl::AtomChainConjecture shape2;
    ASSERT_TRUE(gl::readAtomChainConjecture(cSelfAndWrongSlot, configurations, {}, shape2, rules));
    ASSERT_TRUE((shape2.premiseTwins == std::vector<std::string>{ "" }));
    ASSERT_TRUE(shape2.headTwin.empty());
}

TEST(compressor, conjecture_symmetric_equivalent_and_drop_subsumed) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string kFta = "(>[1,2,3,4,5,6,7,8]" + anchor;
    const std::vector<int16_t> kComm = { 4, 5 };

    const std::string coprimeSym = kFta
        + "(>[9,10](coprime[1,4,5,6,9,10])(coprime[1,4,5,6,10,9])))";
    const std::string bez1Sym = kFta
        + "(>[9,10](bez1[1,4,5,6,9,10])(bez1[1,4,5,6,10,9])))";
    const std::vector<gl::SymmetricPredicateRule> rules = gl::extractSymmetricPredicateRules(
        { coprimeSym, bez1Sym }, anchor, configurations);

    // Same conjecture under swapped coprime/bez1 + variable renaming (9<->10).
    const std::string c1 = kFta
        + "(>[9,10](coprime[1,4,5,6,9,10])(>[](in[9,1])(bez1[1,4,5,6,9,10]))))";
    const std::string c2 = kFta
        + "(>[9,10](in[10,1])(>[](coprime[1,4,5,6,9,10])(bez1[1,4,5,6,10,9]))))";
    // Constant-instantiated variant (uses anchor constant 6 instead of variable): NOT symmetric-equivalent.
    const std::string cConst = kFta
        + "(>[9](coprime[1,4,5,6,9,6])(>[](in[9,1])(bez1[1,4,5,6,9,6]))))";
    // Duplicate vs distinct premises must require bijection (cannot collapse two onto one).
    const std::string cDupA = kFta
        + "(>[9,10](coprime[1,4,5,6,9,10])(>[](in[9,1])(preorder[1,4,9,10]))))";
    const std::string cDupB = kFta
        + "(>[9,10](coprime[1,4,5,6,9,10])(>[](coprime[1,4,5,6,10,9])(preorder[1,4,9,10]))))";
    // Weakened with an extra premise, still subsumed modulo symmetric twin.
    const std::string cWeak = kFta
        + "(>[9,10](coprime[1,4,5,6,10,9])(>[](in[9,1])(>[](in[10,1])(bez1[1,4,5,6,10,9])))))";

    gl::AtomChainConjecture s1, s2, sConst, sDupA, sDupB;
    ASSERT_TRUE(gl::readAtomChainConjecture(c1, configurations, kComm, s1, rules));
    ASSERT_TRUE(gl::readAtomChainConjecture(c2, configurations, kComm, s2, rules));
    ASSERT_TRUE(gl::readAtomChainConjecture(cConst, configurations, kComm, sConst, rules));
    ASSERT_TRUE(gl::readAtomChainConjecture(cDupA, configurations, kComm, sDupA, rules));
    ASSERT_TRUE(gl::readAtomChainConjecture(cDupB, configurations, kComm, sDupB, rules));

    ASSERT_TRUE(gl::conjectureSymmetricEquivalent(s1, s2));
    ASSERT_TRUE(gl::conjectureSymmetricEquivalent(s2, s1));
    ASSERT_FALSE(gl::conjectureSymmetricEquivalent(s1, sConst));
    ASSERT_FALSE(gl::conjectureSymmetricEquivalent(sConst, s1));
    ASSERT_FALSE(gl::conjectureSymmetricEquivalent(sDupA, sDupB));

    // Without rules, c2 survives alongside c1. With rules, c2 and cWeak drop citing c1,
    // and cConst also drops (since subsumption checks constant instance too).
    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = gl::dropSubsumedConjectures(
        { c1, c2, cWeak, cConst }, {}, configurations, kComm, dropped, {}, rules);
    ASSERT_TRUE((kept == std::vector<std::string>{ c1 }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(3));
    for (const gl::RedundantConjecture& row : dropped)
        ASSERT_EQ(row.reason, std::string("subsumed " + c1));

    // When c2 is supplied/protected, c2 stays kept and dominates c1 regardless of list order.
    std::vector<gl::RedundantConjecture> droppedSupplied;
    const std::vector<std::string> keptSupplied = gl::dropSubsumedConjectures(
        { c1, c2 }, { c2 }, configurations, kComm, droppedSupplied, {}, rules);
    ASSERT_TRUE((keptSupplied == std::vector<std::string>{ c2 }));
    ASSERT_EQ(droppedSupplied.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(droppedSupplied[0].conjecture, c1);
    ASSERT_EQ(droppedSupplied[0].reason, std::string("subsumed " + c2));
}

TEST(compressor, drop_subsumed_domain_special_shapes_handles_multi_binder_existentials) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    auto configs = ea.definitionRegistry().configurations();
    ce::CoreExpressionConfig opCfg;
    opCfg.arity = 10;
    opCfg.inputIndices = { 8 };
    opCfg.outputIndices = { 9 };
    configs["primeFactorSeq"] = opCfg;

    const auto makePfsConj = [](const std::string& domN) {
        return "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9]" + domN
            + "!(>[10](in[10,1])(>[11](sequence[1,4,2,10,11])!(primeFactorSeq[1,2,3,4,5,6,7,10,11,9])))))";
    };
    const std::string cLe2 = makePfsConj("(preorder[1,4,7,9])");
    const std::string cPrime = makePfsConj("(prime[1,4,5,6,7,9])");
    // Same outer operator & input domain, different inner existential template.
    const std::string cOtherWitnessDom =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](prime[1,4,5,6,7,9])"
        "!(>[10](in[10,1])(>[11](preorder[1,4,10,11])!(primeFactorSeq[1,2,3,4,5,6,7,10,11,9])))))";

    std::vector<std::string> facts;
    facts.push_back("(AnchorFTA[N,i0,s,+,*,i1,i2,id])");
    for (int i = 0; i <= 5; ++i) {
        const std::string xi = "i" + std::to_string(i);
        facts.push_back("(in[" + xi + ",N])");
        if (i >= 2) facts.push_back("(preorder[N,+,i2," + xi + "])");
        if (i == 2 || i == 3 || i == 5) facts.push_back("(prime[N,+,*,i1,i2," + xi + "])");
    }

    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = gl::dropSubsumedDomainSpecialShapes(
        { cLe2, cPrime, cOtherWitnessDom }, { facts }, {}, {}, configs, dropped);
    ASSERT_TRUE((kept == std::vector<std::string>{ cLe2, cOtherWitnessDom }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(dropped[0].conjecture, cPrime);
    ASSERT_EQ(dropped[0].reason, std::string("domain-subsumed " + cLe2));
}

TEST(compressor, extract_definitional_implication_rules_extracts_strict_conjuncts) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const auto& entries = ea.definitionRegistry().entries();

    const std::vector<gl::UnaryImplicationRule> rules =
        gl::extractDefinitionalImplicationRules(configurations, entries);
    const auto hasRule = [&rules](const std::string& premPred, bool concNeg,
                                  const std::string& concPred) {
        return std::any_of(rules.begin(), rules.end(), [&](const gl::UnaryImplicationRule& r) {
            return r.anchorName.empty() && r.anchorArity == 0 && r.strict
                && !r.premiseNegated && r.premisePred == premPred
                && r.conclusionNegated == concNeg && r.conclusionPred == concPred;
        });
    };

    ASSERT_TRUE(hasRule("prime", false, "preorder"));
    ASSERT_TRUE(hasRule("strictOrder", false, "preorder"));
    ASSERT_TRUE(hasRule("strictOrder", true, "="));
    ASSERT_TRUE(hasRule("minimum", false, "in"));

    for (const gl::UnaryImplicationRule& r : rules) {
        ASSERT_TRUE(r.anchorName.empty());
        ASSERT_EQ(r.anchorArity, 0);
        ASSERT_TRUE(r.strict);
        ASSERT_TRUE(r.premisePred.rfind("Anchor", 0) != 0);
        ASSERT_NE(r.premisePred, std::string("="));
        ASSERT_NE(r.premisePred, r.conclusionPred);
        ASSERT_TRUE(r.conclusionPred.rfind("Anchor", 0) != 0);
        ASSERT_TRUE(r.conclusionPred == "=" || configurations.count(r.conclusionPred) != 0);
    }

    // Synthetic check: single-conjunct, compound-only, and unbound-var conjuncts emit nothing.
    ce::CoreExpressionMap synthConfigs;
    ce::CoreExpressionConfig eqCfg;
    eqCfg.arity = 2;
    synthConfigs["="] = eqCfg;
    ce::CoreExpressionConfig pCfg;
    pCfg.arity = 2;
    pCfg.signature = "(P[a,b])";
    pCfg.definition = std::string("(Q[a,b])");
    synthConfigs["P"] = pCfg;
    ce::CoreExpressionConfig qCfg;
    qCfg.arity = 2;
    qCfg.signature = "(Q[a,b])";
    synthConfigs["Q"] = qCfg;
    ce::CoreExpressionConfig rCfg;
    rCfg.arity = 2;
    rCfg.signature = "(R[a,b])";
    rCfg.definition = std::string("(&!(>[c](Q[a,c]))(Q[a,c]))");
    synthConfigs["R"] = rCfg;
    ce::CoreExpressionConfig opCfg;
    opCfg.arity = 2;
    opCfg.signature = "(Op[a,b])";
    opCfg.definition = std::string("(&(Q[a,b])!(=[a,b]))");
    opCfg.outputIndices = { 1 };
    synthConfigs["Op"] = opCfg;
    ce::CoreExpressionConfig andHelperCfg;
    andHelperCfg.arity = 2;
    andHelperCfg.signature = "(and99[a,b])";
    andHelperCfg.definition = std::string("(&(Q[a,b])!(=[a,b]))");
    synthConfigs["and99"] = andHelperCfg;
    gl::CompiledExpressionMap synthEntries;
    synthEntries["and99"] = gl::LogicalEntity(
        "and", { "(Q[u_1,u_2])", "!(=[u_1,u_2])" }, "(and99[u_1,u_2])", 2);
    ASSERT_TRUE(gl::extractDefinitionalImplicationRules(synthConfigs, synthEntries).empty());
}

TEST(compressor, extract_unary_implication_rules_handles_bridges_and_strictness) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string kFta = "(>[1,2,3,4,5,6,7,8]" + anchor;
    const std::string bridge = kFta + "(AnchorGauss[1,2,3,4,5,6,7,8]))";

    // Same-anchor rules: 2<=x => 1<=x (strict), a<b => !(b<=a) (non-strict),
    // bez1 => coprime (non-strict).
    const std::string twoLeImpliesOneLe = kFta
        + "(>[9](preorder[1,4,7,9])(preorder[1,4,6,9])))";
    const std::string ltImpliesNotGe = kFta
        + "(>[9,10](strictOrder[1,4,9,10])!(preorder[1,4,10,9])))";
    const std::string bezImpliesCoprime = kFta
        + "(>[9,10](bez1[1,4,5,6,9,10])(coprime[1,2,3,5,9,10])))";
    // Bridged AnchorGauss pure-relation rule mapped onto AnchorFTA.
    const std::string gaussStrictLe =
        "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])"
        "(>[9,10](strictOrder[1,4,9,10])(preorder[1,4,9,10])))";
    // Ambient-typed equivalence lemmas (bridge-only shape with in[v,N] premises).
    const std::string notGeImpliesLt = kFta
        + "(>[9](in[9,1])(>[10](in[10,1])(>[]!(preorder[1,4,9,10])(strictOrder[1,4,10,9])))))";
    const std::string copImpliesBez = kFta
        + "(>[9](in[9,1])(>[10](in[10,1])(>[](coprime[1,2,3,5,9,10])(bez1[1,4,5,6,10,9])))))";
    // Rejected: operation premises (in2), variable-dropping projection,
    // disconnected ambient typing, duplicate atom, extra premise, unbound head var.
    const std::string succImpliesNeZero = kFta
        + "(>[9,10](in2[9,10,3])!(=[2,10])))";
    const std::string gaussSuccLe =
        "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])"
        "(>[9,10](in2[9,10,3])(preorder[1,4,9,10])))";
    const std::string strictDropVar = kFta
        + "(>[9,10](strictOrder[1,4,9,10])!(=[2,10])))";
    const std::string strayTyping = kFta
        + "(>[9,11](in[11,1])(>[](preorder[1,4,7,9])(preorder[1,4,6,9])))";
    const std::string strayTypingNew = kFta
        + "(>[9,10,11](in[11,1])(>[](preorder[1,4,9,10])!(preorder[1,4,10,9])))";
    const std::string identical = kFta + "(>[9](preorder[1,4,7,9])(preorder[1,4,7,9])))";
    const std::string extraPrem = kFta
        + "(>[9](in[9,1])(>[](preorder[1,4,7,9])(preorder[1,4,6,9]))))";
    const std::string unboundHead = kFta
        + "(>[9,10](preorder[1,4,7,9])(preorder[1,4,6,10])))";

    const std::vector<std::string> theorems = {
        bridge, twoLeImpliesOneLe, succImpliesNeZero, ltImpliesNotGe, bezImpliesCoprime,
        gaussStrictLe, notGeImpliesLt, copImpliesBez, gaussSuccLe, strictDropVar,
        strayTyping, strayTypingNew, identical, extraPrem, unboundHead
    };

    // Without factFiles, every extracted proved rule has strict == false.
    const std::vector<gl::UnaryImplicationRule> noFactRules =
        gl::extractUnaryImplicationRules(theorems, anchor, configurations);
    ASSERT_EQ(noFactRules.size(), static_cast<std::size_t>(6));
    for (const gl::UnaryImplicationRule& r : noFactRules) ASSERT_FALSE(r.strict);

    // Build small fact file with ambient N typing plus explicit non-domain nm1 witness.
    std::vector<std::string> facts;
    facts.push_back("(AnchorFTA[N,i0,s,+,*,i1,i2,id])");
    facts.push_back("!(in[nm1,N])");
    facts.push_back("!(preorder[N,+,i0,nm1])");
    facts.push_back("!(strictOrder[N,+,nm1,i0])");
    for (int a = 0; a <= 3; ++a) {
        const std::string xa = "i" + std::to_string(a);
        facts.push_back("(in[" + xa + ",N])");
        for (int b = 0; b <= 3; ++b) {
            const std::string xb = "i" + std::to_string(b);
            facts.push_back(b == a + 1 ? "(in2[" + xa + "," + xb + ",s])"
                                       : "!(in2[" + xa + "," + xb + ",s])");
            facts.push_back(a == b ? "(=[" + xa + "," + xb + "])" : "!(=[" + xa + "," + xb + "])");
            facts.push_back(a <= b ? "(preorder[N,+," + xa + "," + xb + "])"
                                   : "!(preorder[N,+," + xa + "," + xb + "])");
            facts.push_back(a < b ? "(strictOrder[N,+," + xa + "," + xb + "])"
                                  : "!(strictOrder[N,+," + xa + "," + xb + "])");
            const bool cop = (a == 1 && b >= 1) || (b == 1 && a >= 1)
                || (a == 2 && b == 3) || (a == 3 && b == 2);
            facts.push_back(cop ? "(coprime[N,i0,s,*," + xa + "," + xb + "])"
                                : "!(coprime[N,i0,s,*," + xa + "," + xb + "])");
            facts.push_back(cop ? "(bez1[N,+,*,i1," + xa + "," + xb + "])"
                                : "!(bez1[N,+,*,i1," + xa + "," + xb + "])");
        }
    }

    ce::CoreExpressionMap configsWithHelpers = configurations;
    ce::CoreExpressionConfig orHelperCfg;
    orHelperCfg.arity = 2;
    orHelperCfg.signature = "(or99[u_1,u_2])";
    configsWithHelpers["or99"] = orHelperCfg;
    ce::CoreExpressionConfig existHelperCfg;
    existHelperCfg.arity = 2;
    existHelperCfg.signature = "(existence99[u_1,u_2])";
    configsWithHelpers["existence99"] = existHelperCfg;
    const std::string inRunOr = kFta + "(>[9,10](in2[9,10,3])(or99[9,10])))";
    const std::string inRunExist = kFta + "(>[9,10](in2[9,10,3])(existence99[9,10])))";
    const std::vector<std::string> theoremsWithHelpers = {
        bridge, twoLeImpliesOneLe, succImpliesNeZero, ltImpliesNotGe, bezImpliesCoprime,
        gaussStrictLe, notGeImpliesLt, copImpliesBez, gaussSuccLe, strictDropVar,
        strayTyping, strayTypingNew, identical, extraPrem, unboundHead, inRunOr, inRunExist
    };

    const std::vector<gl::UnaryImplicationRule> rules =
        gl::extractUnaryImplicationRules(theoremsWithHelpers, anchor, configsWithHelpers, { facts });
    ASSERT_EQ(rules.size(), static_cast<std::size_t>(6));
    const auto findRule = [&rules](const std::string& prem, bool concNeg, const std::string& conc) {
        return std::find_if(rules.begin(), rules.end(), [&](const gl::UnaryImplicationRule& r) {
            return r.premisePred == prem && r.conclusionNegated == concNeg
                && r.conclusionPred == conc;
        });
    };
    const auto itTwoOne = findRule("preorder", false, "preorder");
    ASSERT_TRUE(itTwoOne != rules.end() && itTwoOne->strict
        && itTwoOne->domainAnchorSlot == 0 && itTwoOne->varDomainRequirements.empty());
    const auto itGaussStrictLe = findRule("strictOrder", false, "preorder");
    ASSERT_TRUE(itGaussStrictLe != rules.end() && itGaussStrictLe->strict
        && itGaussStrictLe->domainAnchorSlot == 0 && itGaussStrictLe->varDomainRequirements.empty());
    const auto itLtNotGe = findRule("strictOrder", true, "preorder");
    ASSERT_TRUE(itLtNotGe != rules.end() && !itLtNotGe->strict
        && itLtNotGe->domainAnchorSlot == 0 && itLtNotGe->varDomainRequirements.empty());
    const auto itBezCop = findRule("bez1", false, "coprime");
    ASSERT_TRUE(itBezCop != rules.end() && !itBezCop->strict
        && itBezCop->domainAnchorSlot == 0 && itBezCop->varDomainRequirements.empty());
    const auto itNotGeLt = findRule("preorder", false, "strictOrder");
    ASSERT_TRUE(itNotGeLt != rules.end() && itNotGeLt->premiseNegated && !itNotGeLt->strict
        && itNotGeLt->domainAnchorSlot == 1
        && (itNotGeLt->varDomainRequirements
            == std::vector<gl::AmbientDomainKind>{
                gl::AmbientDomainKind::InDomain, gl::AmbientDomainKind::InDomain }));
    const auto itCopBez = findRule("coprime", false, "bez1");
    ASSERT_TRUE(itCopBez != rules.end() && !itCopBez->strict
        && itCopBez->domainAnchorSlot == 1
        && (itCopBez->varDomainRequirements
            == std::vector<gl::AmbientDomainKind>{
                gl::AmbientDomainKind::InDomain, gl::AmbientDomainKind::InDomain }));
    for (const gl::UnaryImplicationRule& r : rules) {
        ASSERT_NE(r.premisePred, std::string("in2"));
        ASSERT_NE(r.conclusionPred, std::string("="));
    }

    // Typed-before-untyped coalescing replaces the typed duplicate with the untyped rule;
    // incomparable per-variable requirement tuples remain distinct.
    const std::string notGeImpliesLtUntyped = kFta
        + "(>[9,10]!(preorder[1,4,9,10])(strictOrder[1,4,10,9])))";
    const std::vector<gl::UnaryImplicationRule> coalesced =
        gl::extractUnaryImplicationRules(
            { notGeImpliesLt, notGeImpliesLtUntyped }, anchor, configurations);
    ASSERT_EQ(coalesced.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(coalesced[0].domainAnchorSlot, 0);
    ASSERT_TRUE(coalesced[0].varDomainRequirements.empty());

    const std::string copTypedFirst = kFta
        + "(>[9](in[9,1])(>[10](coprime[1,2,3,5,9,10])(bez1[1,4,5,6,10,9]))))";
    const std::string copTypedSecond = kFta
        + "(>[10](in[10,1])(>[9](coprime[1,2,3,5,9,10])(bez1[1,4,5,6,10,9]))))";
    const std::vector<gl::UnaryImplicationRule> incomparable =
        gl::extractUnaryImplicationRules(
            { copTypedFirst, copTypedSecond }, anchor, configurations);
    ASSERT_EQ(incomparable.size(), static_cast<std::size_t>(2));

    // Heterogeneous fact files (skipDecided = false): file 0 lacks preorder rows
    // while file 1 refutes the converse 1<=x => 2<=x, so strict must become true.
    std::vector<std::string> factsNoPreorder = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i0,N])",
        "(in[i1,N])",
        "(in[i2,N])"
    };
    const std::vector<gl::UnaryImplicationRule> heteroRules =
        gl::extractUnaryImplicationRules(
            { twoLeImpliesOneLe }, anchor, configurations, { factsNoPreorder, facts });
    ASSERT_EQ(heteroRules.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(heteroRules[0].strict);
}

TEST(compressor, drop_subsumed_conjectures_implication_premise_and_proved_head) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const auto& entries = ea.definitionRegistry().entries();
    const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string kFta = "(>[1,2,3,4,5,6,7,8]" + anchor;
    const std::vector<int16_t> kComm = { 4, 5 };

    std::vector<gl::UnaryImplicationRule> implRules =
        gl::extractDefinitionalImplicationRules(configurations, entries);
    // Add strict 2<=x => 1<=x, non-strict bez1 => coprime, non-strict a<b => !(b<=a).
    const std::string twoLeOneLe = kFta + "(>[9](preorder[1,4,7,9])(preorder[1,4,6,9])))";
    const std::string bezCoprime = kFta + "(>[9,10](bez1[1,4,5,6,9,10])(coprime[1,2,3,5,9,10])))";
    const std::string ltNotGe = kFta + "(>[9,10](strictOrder[1,4,9,10])!(preorder[1,4,10,9])))";
    const std::string copSym = kFta + "(>[9,10](coprime[1,2,3,5,9,10])(coprime[1,2,3,5,10,9])))";
    const std::vector<gl::SymmetricPredicateRule> symRules =
        gl::extractSymmetricPredicateRules({ copSym }, anchor, configurations);
    for (gl::UnaryImplicationRule r :
         gl::extractUnaryImplicationRules({ twoLeOneLe, bezCoprime, ltNotGe }, anchor, configurations)) {
        if (r.premisePred == "preorder" && r.conclusionPred == "preorder") r.strict = true;
        implRules.push_back(std::move(r));
    }

    // 1. Strict premise strengthening: prime => 2<= and transitive prime => 2<= => 1<=,
    //    a<b => a<=b, and a<b => !(b=a) via =-swap.
    const std::string cLe2 = kFta + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,7,9])(preorder[1,4,6,11]))))";
    const std::string cPrime = kFta + "(>[9,10,11](in3[9,10,11,4])(>[](prime[1,4,5,6,7,9])(preorder[1,4,6,11]))))";
    const std::string cLe1 = kFta + "(>[9,10,11](in3[9,10,11,4])(>[](preorder[1,4,6,9])(preorder[1,4,6,11]))))";
    const std::string cNeSwapped = kFta + "(>[9,10]!(=[10,9])!(=[2,9])))";
    const std::string cLt = kFta + "(>[9,10](strictOrder[1,4,9,10])!(=[2,9])))";
    // 2. minimum + divisorSet => prime MUST stay when in + divisorSet => prime is absent.
    const std::string cMinDivPrime = kFta
        + "(>[9,10,11](minimum[1,4,9,10])(>[](divisorSet[1,4,5,7,11,9])(prime[1,4,5,6,7,10]))))";
    // 3. 2-premise conjunction a<=b, !(a=b) => H must NOT subsume 1-premise a<b => H
    //    (use head !(1=b) so cNeSwapped's !(b=a) => !(0=a) does not subsume cTwoPremConj).
    const std::string cTwoPremConj = kFta
        + "(>[9,10](preorder[1,4,9,10])(>[]!(=[9,10])!(=[6,10]))))";
    const std::string cOnePremLt = kFta
        + "(>[9,10](strictOrder[1,4,9,10])!(=[6,10])))";

    std::vector<gl::RedundantConjecture> dropped1;
    const std::vector<std::string> kept1 = gl::dropSubsumedConjectures(
        { cPrime, cLe2, cLe1, cNeSwapped, cLt, cMinDivPrime, cTwoPremConj, cOnePremLt },
        {}, configurations, kComm, dropped1, {}, symRules, implRules, {});
    const auto isKept = [](const std::vector<std::string>& v, const std::string& s) {
        return std::find(v.begin(), v.end(), s) != v.end();
    };
    ASSERT_TRUE(isKept(kept1, cLe1));
    ASSERT_FALSE(isKept(kept1, cLe2));
    ASSERT_FALSE(isKept(kept1, cPrime));
    ASSERT_TRUE(isKept(kept1, cNeSwapped));
    ASSERT_FALSE(isKept(kept1, cLt));
    ASSERT_TRUE(isKept(kept1, cMinDivPrime));
    ASSERT_TRUE(isKept(kept1, cTwoPremConj));
    ASSERT_TRUE(isKept(kept1, cOnePremLt));

    // 4. Non-strict rule (bez1 => coprime) does NOT drop open R for unproved open S,
    //    but DOES drop open R when S is in provedSubsumers (including symmetric twin).
    const std::string cCopPrem = kFta
        + "(>[9,10,11](in3[9,10,11,4])(>[](coprime[1,2,3,5,10,9])(preorder[1,4,6,11]))))";
    const std::string cBezPrem = kFta
        + "(>[9,10,11](in3[9,10,11,4])(>[](bez1[1,4,5,6,9,10])(preorder[1,4,6,11]))))";
    std::vector<gl::RedundantConjecture> droppedOpen;
    const std::vector<std::string> keptOpen = gl::dropSubsumedConjectures(
        { cCopPrem, cBezPrem }, {}, configurations, kComm, droppedOpen, {}, symRules, implRules, {});
    ASSERT_TRUE(isKept(keptOpen, cCopPrem));
    ASSERT_TRUE(isKept(keptOpen, cBezPrem));
    std::vector<gl::RedundantConjecture> droppedProved;
    const std::vector<std::string> keptProved = gl::dropSubsumedConjectures(
        { cCopPrem, cBezPrem }, { cCopPrem }, configurations, kComm, droppedProved, {}, symRules,
        implRules, { cCopPrem });
    ASSERT_TRUE(isKept(keptProved, cCopPrem));
    ASSERT_FALSE(isKept(keptProved, cBezPrem));

    // 5. Proved-rule conclusion weakening (cross-bucket), while unproved open row does NOT weaken.
    const std::string cHeadPrime = kFta + "(>[9](in[9,1])(prime[1,4,5,6,7,9])))";
    const std::string cHeadLe2 = kFta + "(>[9](in[9,1])(preorder[1,4,7,9])))";
    const std::string cHeadLe1 = kFta + "(>[9](in[9,1])(preorder[1,4,6,9])))";
    const std::string cHeadBez = kFta + "(>[9,10](in2[9,10,3])(bez1[1,4,5,6,9,10])))";
    const std::string cHeadCop = kFta + "(>[9,10](in2[9,10,3])(coprime[1,2,3,5,10,9])))";
    std::vector<gl::RedundantConjecture> droppedOpenHead;
    const std::vector<std::string> keptOpenHead = gl::dropSubsumedConjectures(
        { cHeadPrime, cHeadLe2 }, {}, configurations, kComm, droppedOpenHead, {}, symRules,
        implRules, {});
    ASSERT_TRUE(isKept(keptOpenHead, cHeadPrime));
    ASSERT_TRUE(isKept(keptOpenHead, cHeadLe2));
    std::vector<gl::RedundantConjecture> droppedProvedHead;
    const std::vector<std::string> keptProvedHead = gl::dropSubsumedConjectures(
        { cHeadLe2, cHeadLe1, cHeadBez, cHeadCop }, { cHeadLe2, cHeadBez },
        configurations, kComm, droppedProvedHead, {}, symRules, implRules, { cHeadLe2, cHeadBez });
    ASSERT_TRUE(isKept(keptProvedHead, cHeadLe2));
    ASSERT_FALSE(isKept(keptProvedHead, cHeadLe1));
    ASSERT_TRUE(isKept(keptProvedHead, cHeadBez));
    ASSERT_FALSE(isKept(keptProvedHead, cHeadCop));

    // 6. Ambient-typed equivalence rule !(a<=b) => b<a + definitional b<a => b<=a
    //    subsumes a+b=c, d+e=c, !(b<=d) => a<=e under proved b<=d => e<=a,
    //    but does NOT fire on bare untyped !(a<=b) => !(0=b).
    const std::string notGeLt = kFta
        + "(>[9](in[9,1])(>[10](in[10,1])(>[]!(preorder[1,4,9,10])(strictOrder[1,4,10,9])))))";
    std::vector<gl::UnaryImplicationRule> ambientImplRules = implRules;
    for (gl::UnaryImplicationRule& r :
         gl::extractUnaryImplicationRules({ notGeLt }, anchor, configurations)) {
        ambientImplRules.push_back(std::move(r));
    }
    const std::string provedLe = kFta
        + "(>[9,10,11](in3[9,10,11,4])(>[12,13](in3[12,13,11,4])(>[](preorder[1,4,10,12])(preorder[1,4,13,9])))))";
    const std::string openNotGe = kFta
        + "(>[9,10,11](in3[9,10,11,4])(>[12,13](in3[12,13,11,4])(>[]!(preorder[1,4,10,12])(preorder[1,4,9,13])))))";
    std::vector<gl::RedundantConjecture> droppedAmbient;
    const std::vector<std::string> keptAmbient = gl::dropSubsumedConjectures(
        { provedLe, openNotGe }, { provedLe }, configurations, kComm, droppedAmbient,
        {}, symRules, ambientImplRules, { provedLe });
    ASSERT_TRUE((keptAmbient == std::vector<std::string>{ provedLe }));
    ASSERT_EQ(droppedAmbient.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(droppedAmbient[0].conjecture, openNotGe);
    ASSERT_EQ(droppedAmbient[0].reason, std::string("subsumed " + provedLe));

    const std::string provedPosTyped = kFta + "(>[9,10](preorder[1,4,10,9])!(=[2,10])))";
    const std::string openBareNeg = kFta + "(>[9,10]!(preorder[1,4,9,10])!(=[2,10])))";
    std::vector<gl::RedundantConjecture> droppedUntyped;
    const std::vector<std::string> keptUntyped = gl::dropSubsumedConjectures(
        { provedPosTyped, openBareNeg }, { provedPosTyped }, configurations, kComm,
        droppedUntyped, {}, symRules, ambientImplRules, { provedPosTyped });
    ASSERT_TRUE(isKept(keptUntyped, provedPosTyped));
    ASSERT_TRUE(isKept(keptUntyped, openBareNeg));
}

TEST(compressor, intermittent_filter_implication_subsumption_respects_negated_siblings) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.redundancy_filter_hash_bursts = 3;
    const std::string kFta = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string provedBez = kFta + "(>[9,10](in2[9,10,3])(bez1[1,4,5,6,9,10])))";
    const std::string bezImpliesCop = kFta + "(>[9,10](bez1[1,4,5,6,9,10])(coprime[1,2,3,5,9,10])))";
    const std::string openCop = kFta + "(>[9,10](in2[9,10,3])(coprime[1,2,3,5,9,10])))";
    const std::string openNegCop = kFta + "(>[9,10](in2[9,10,3])!(coprime[1,2,3,5,9,10])))";
    const std::string openPrime = kFta + "(>[9,10](in2[9,10,3])(>[](prime[1,4,5,6,7,9])(preorder[1,4,6,10]))))";
    const std::string openLe2 = kFta + "(>[9,10](in2[9,10,3])(>[](preorder[1,4,7,9])(preorder[1,4,6,10]))))";
    const std::vector<std::string> registered = { openCop, openNegCop, openPrime, openLe2 };
    for (const std::string& row : registered)
        ea.proofGridBuilder.addTheoremToMemory(row, ea.body, 0, false, ea.globalDependencies);

    std::vector<std::string> rules = filterTestRules();
    rules.push_back(provedBez);
    rules.push_back(bezImpliesCop);
    // openPrime is retired via strict definitional prime => 2<= under openLe2;
    // openCop is guarded because openNegCop stays open on the same premise chain.
    ASSERT_EQ(ea.runIntermittentConjectureFilter(rules, registered, {}, 1),
              static_cast<std::size_t>(1));
    const auto& retired = ea.theoremPublisher.retiredConjectures;
    ASSERT_EQ(static_cast<int>(retired.count(openPrime)), 1);
    ASSERT_EQ(static_cast<int>(retired.count(openLe2)), 0);
    ASSERT_EQ(static_cast<int>(retired.count(openCop)), 0);
    ASSERT_EQ(static_cast<int>(retired.count(openNegCop)), 0);
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(openCop));
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(openNegCop));
}

TEST(compressor, drop_subsumed_preserves_uncovered_input_slot_demands) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const auto& entries = ea.definitionRegistry().entries();
    const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string kFta = "(>[1,2,3,4,5,6,7,8]" + anchor;
    const std::vector<int16_t> kComm = { 4, 5 };

    std::vector<gl::UnaryImplicationRule> implRules =
        gl::extractDefinitionalImplicationRules(configurations, entries);
    const std::string twoLeOneLe = kFta + "(>[9](preorder[1,4,7,9])(preorder[1,4,6,9])))";
    for (gl::UnaryImplicationRule r :
         gl::extractUnaryImplicationRules({ twoLeOneLe }, anchor, configurations)) {
        if (r.premisePred == "preorder" && r.conclusionPred == "preorder") r.strict = true;
        implRules.push_back(std::move(r));
    }

    const gl::SubsumptionDemandContext demandCtx{
        &ea.admissionPolicy, &ea.definitionRegistry(), &ea.configuration(), ea.anchor().name
    };
    const auto isKept = [](const std::vector<std::string>& v, const std::string& s) {
        return std::find(v.begin(), v.end(), s) != v.end();
    };

    // 1. Definitional a*b=c && b<c => a<=c files a D-370 demand while
    //    a*b=c && b!=c => a<=c files none: drop without demandCtx, keep with demandCtx.
    const std::string cLtLe = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[](strictOrder[1,4,10,11])(preorder[1,4,9,11]))))";
    const std::string cNeLe = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[]!(=[10,11])(preorder[1,4,9,11]))))";
    ASSERT_EQ(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
                  ea.configuration(), ea.anchor().name, cLtLe).size(),
              static_cast<std::size_t>(1));
    ASSERT_TRUE(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
                    ea.configuration(), ea.anchor().name, cNeLe).empty());
    std::vector<gl::RedundantConjecture> dropped1NoCtx;
    const std::vector<std::string> kept1NoCtx = gl::dropSubsumedConjectures(
        { cNeLe, cLtLe }, {}, configurations, kComm, dropped1NoCtx, {}, {}, implRules, {}, nullptr);
    ASSERT_TRUE(isKept(kept1NoCtx, cNeLe));
    ASSERT_FALSE(isKept(kept1NoCtx, cLtLe));
    std::vector<gl::RedundantConjecture> dropped1WithCtx;
    const std::vector<std::string> kept1WithCtx = gl::dropSubsumedConjectures(
        { cNeLe, cLtLe }, {}, configurations, kComm, dropped1WithCtx, {}, {}, implRules, {}, &demandCtx);
    ASSERT_TRUE(isKept(kept1WithCtx, cNeLe));
    ASSERT_TRUE(isKept(kept1WithCtx, cLtLe));

    // 2. a*b=c && 2<=b && 2<=c => a<c vs 2<=b && 1<=c => a<c under strict 2<=x => 1<=x:
    //    subkey mismatch keeps the target when demandCtx is supplied.
    const std::string cTwoTwoLt = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[](preorder[1,4,7,10])(>[](preorder[1,4,7,11])(strictOrder[1,4,9,11])))))";
    const std::string cTwoOneLt = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[](preorder[1,4,7,10])(>[](preorder[1,4,6,11])(strictOrder[1,4,9,11])))))";
    ASSERT_EQ(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
                  ea.configuration(), ea.anchor().name, cTwoTwoLt).size(),
              static_cast<std::size_t>(1));
    ASSERT_EQ(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
                  ea.configuration(), ea.anchor().name, cTwoOneLt).size(),
              static_cast<std::size_t>(1));
    std::vector<gl::RedundantConjecture> dropped2NoCtx;
    const std::vector<std::string> kept2NoCtx = gl::dropSubsumedConjectures(
        { cTwoOneLt, cTwoTwoLt }, {}, configurations, kComm, dropped2NoCtx, {}, {}, implRules, {}, nullptr);
    ASSERT_TRUE(isKept(kept2NoCtx, cTwoOneLt));
    ASSERT_FALSE(isKept(kept2NoCtx, cTwoTwoLt));
    std::vector<gl::RedundantConjecture> dropped2WithCtx;
    const std::vector<std::string> kept2WithCtx = gl::dropSubsumedConjectures(
        { cTwoOneLt, cTwoTwoLt }, {}, configurations, kComm, dropped2WithCtx, {}, {}, implRules, {}, &demandCtx);
    ASSERT_TRUE(isKept(kept2WithCtx, cTwoOneLt));
    ASSERT_TRUE(isKept(kept2WithCtx, cTwoTwoLt));

    // 3. Covered demand drop: extra premise 1<=b leaves the demand syntactically covered.
    const std::string cTwoOneExtra = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[](preorder[1,4,7,10])(>[](preorder[1,4,6,11])(>[](preorder[1,4,6,10])(strictOrder[1,4,9,11]))))))";
    ASSERT_EQ(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
                  ea.configuration(), ea.anchor().name, cTwoOneExtra).size(),
              static_cast<std::size_t>(1));
    std::vector<gl::RedundantConjecture> dropped3;
    const std::vector<std::string> kept3 = gl::dropSubsumedConjectures(
        { cTwoOneLt, cTwoOneExtra }, {}, configurations, kComm, dropped3, {}, {}, implRules, {}, &demandCtx);
    ASSERT_TRUE(isKept(kept3, cTwoOneLt));
    ASSERT_FALSE(isKept(kept3, cTwoOneExtra));

    // 4. Non-demand conjecture (a*b=c && d*b=c && prime(b) => a|d) still drops under 1<=b.
    const std::string cPrimeDiv = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[12](in3[12,10,11,5])(>[](prime[1,4,5,6,7,10])(preorder[1,5,9,12])))))";
    const std::string cLe1Div = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[12](in3[12,10,11,5])(>[](preorder[1,4,6,10])(preorder[1,5,9,12])))))";
    ASSERT_TRUE(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
                    ea.configuration(), ea.anchor().name, cPrimeDiv).empty());
    std::vector<gl::RedundantConjecture> dropped4;
    const std::vector<std::string> kept4 = gl::dropSubsumedConjectures(
        { cLe1Div, cPrimeDiv }, {}, configurations, kComm, dropped4, {}, {}, implRules, {}, &demandCtx);
    ASSERT_TRUE(isKept(kept4, cLe1Div));
    ASSERT_FALSE(isKept(kept4, cPrimeDiv));

    // 5. Cross-bucket proved-head weakening: proved a*b=c && b!=c => a<c must not drop
    //    demand-bearing cLtLe when demandCtx is supplied, while still dropping a
    //    non-demand target with the same weakened implication.
    const std::string cNeLtProved = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[]!(=[10,11])(strictOrder[1,4,9,11]))))";
    const std::string cLtLeNoDemand = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[12](in3[12,10,11,5])(>[](strictOrder[1,4,10,11])(preorder[1,4,9,11])))))";
    ASSERT_TRUE(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
                    ea.configuration(), ea.anchor().name, cNeLtProved).empty());
    ASSERT_TRUE(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
                    ea.configuration(), ea.anchor().name, cLtLeNoDemand).empty());
    std::vector<gl::RedundantConjecture> dropped5NoCtx;
    const std::vector<std::string> kept5NoCtx = gl::dropSubsumedConjectures(
        { cNeLtProved, cLtLe, cLtLeNoDemand }, { cNeLtProved }, configurations, kComm,
        dropped5NoCtx, {}, {}, implRules, { cNeLtProved }, nullptr);
    ASSERT_TRUE(isKept(kept5NoCtx, cNeLtProved));
    ASSERT_FALSE(isKept(kept5NoCtx, cLtLe));
    ASSERT_FALSE(isKept(kept5NoCtx, cLtLeNoDemand));
    std::vector<gl::RedundantConjecture> dropped5WithCtx;
    const std::vector<std::string> kept5WithCtx = gl::dropSubsumedConjectures(
        { cNeLtProved, cLtLe, cLtLeNoDemand }, { cNeLtProved }, configurations, kComm,
        dropped5WithCtx, {}, {}, implRules, { cNeLtProved }, &demandCtx);
    ASSERT_TRUE(isKept(kept5WithCtx, cNeLtProved));
    ASSERT_TRUE(isKept(kept5WithCtx, cLtLe));
    ASSERT_FALSE(isKept(kept5WithCtx, cLtLeNoDemand));

    // 6. Classic D-766 fewer-premise subsumption stays ungated: kSubsumer
    //    (0 demands) still drops kSubsumed (1 demand) even when demandCtx is passed.
    ASSERT_TRUE(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
                    ea.configuration(), ea.anchor().name, kSubsumer).empty());
    ASSERT_EQ(gl::theoremDemands(ea.admissionPolicy, ea.definitionRegistry(),
                  ea.configuration(), ea.anchor().name, kSubsumed).size(),
              static_cast<std::size_t>(1));
    std::vector<gl::RedundantConjecture> dropped6;
    const std::vector<std::string> kept6 = gl::dropSubsumedConjectures(
        { kSubsumed, kSubsumer }, {}, configurations, kComm, dropped6, {}, {}, implRules, {},
        &demandCtx);
    ASSERT_TRUE((kept6 == std::vector<std::string>{ kSubsumer }));
    ASSERT_EQ(dropped6.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(dropped6[0].conjecture, kSubsumed);
}

TEST(compressor, extract_domain_typing_rules_derives_sound_anchor_and_predicate_domains) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string kFta = "(>[1,2,3,4,5,6,7,8]" + anchor;
    const std::string bridge = kFta + "(AnchorGauss[1,2,3,4,5,6,7,8]))";
    const std::string provedIn = kFta + "(>[9,10](coprime[1,2,3,5,9,10])(in[9,1])))";
    const std::string provedSubsetBridge =
        "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])"
        "(>[9](empty[9])(subset[9,1])))";
    // Rejected: multi-premise, negated premise, negated head, anchor constant head,
    // and diagonal premises repeating a non-anchor variable (P(x,x) or P(x,y,y)).
    const std::string multiPrem = kFta
        + "(>[9](in[9,1])(>[10](coprime[1,2,3,5,9,10])(in[10,1]))))";
    const std::string negPrem = kFta + "(>[9,10]!(coprime[1,2,3,5,9,10])(in[9,1])))";
    const std::string negHead = kFta + "(>[9,10](coprime[1,2,3,5,9,10])!(in[9,1])))";
    const std::string anchorHead = kFta + "(>[9,10](coprime[1,2,3,5,9,10])(in[3,1])))";
    const std::string diagSameVar = kFta + "(>[9](coprime[1,2,3,5,9,9])(in[9,1])))";
    const std::string diagOtherVar = kFta + "(>[9,10](remainder[1,4,5,9,10,10])(in[9,1])))";

    const gl::DomainTypingTable table = gl::extractDomainTypingRules(
        anchor, configurations,
        { bridge, provedIn, provedSubsetBridge, multiPrem, negPrem, negHead, anchorHead,
          diagSameVar, diagOtherVar });
    ASSERT_EQ(table.anchorName, std::string("AnchorFTA"));
    ASSERT_EQ(table.anchorArity, 8);
    ASSERT_EQ(table.domainAnchorSlot, 1);
    ASSERT_TRUE((table.inAnchorSlots == std::vector<int>{ 2, 6, 7 }));
    ASSERT_TRUE((table.subsetAnchorSlots == std::vector<int>{ 1 }));

    const auto hasRule = [&table](const std::string& pred, int arity,
                                  const std::vector<std::pair<int, int>>& fixed,
                                  const std::vector<std::pair<int, gl::AmbientDomainKind>>& implied) {
        return std::any_of(table.rules.begin(), table.rules.end(),
            [&](const gl::DomainTypingRule& r) {
                return r.predName == pred && r.arity == arity
                    && r.fixedAnchorSlots == fixed && r.impliedSlots == implied;
            });
    };
    const auto kIn = gl::AmbientDomainKind::InDomain;
    const auto kSub = gl::AmbientDomainKind::SubsetDomain;
    ASSERT_TRUE(hasRule("in2", 3, { { 2, 3 } }, { { 0, kIn }, { 1, kIn } }));
    ASSERT_TRUE(hasRule("in3", 4, { { 3, 4 } }, { { 0, kIn }, { 1, kIn }, { 2, kIn } }));
    ASSERT_TRUE(hasRule("in3", 4, { { 3, 5 } }, { { 0, kIn }, { 1, kIn }, { 2, kIn } }));
    ASSERT_TRUE(hasRule("in2", 3, { { 2, 8 } }, { { 0, kIn }, { 1, kIn } }));
    ASSERT_TRUE(hasRule("coprime", 6,
        { { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 5 } }, { { 4, kIn } }));
    ASSERT_TRUE(hasRule("empty", 1, {}, { { 0, kSub } }));
    ASSERT_FALSE(hasRule("coprime", 6,
        { { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 5 } }, { { 5, kIn } }));
    for (const gl::DomainTypingRule& r : table.rules) {
        ASSERT_NE(r.predName, std::string("remainder"));
        if (r.predName == "coprime") {
            ASSERT_TRUE((r.impliedSlots
                == std::vector<std::pair<int, gl::AmbientDomainKind>>{ { 4, kIn } }));
        }
    }

    // Diagonal universal guards (>[x](DiagRel[x,x])(in[x,N])) and
    // (>[x,y](DiagRel3[x,y,y])(in[x,N])) inside an anchor definition must emit
    // zero DomainTypingRules and must not trigger ambient-typed rules on distinct args.
    ce::CoreExpressionMap diagConfigs = configurations;
    ce::CoreExpressionConfig diagRelCfg;
    diagRelCfg.arity = 2;
    diagRelCfg.signature = "(DiagRel[a,b])";
    diagConfigs["DiagRel"] = diagRelCfg;
    ce::CoreExpressionConfig diagRel3Cfg;
    diagRel3Cfg.arity = 3;
    diagRel3Cfg.signature = "(DiagRel3[a,b,c])";
    diagConfigs["DiagRel3"] = diagRel3Cfg;
    ce::CoreExpressionConfig anchorDiagCfg;
    anchorDiagCfg.arity = 2;
    anchorDiagCfg.signature = "(AnchorDiag[N,c])";
    anchorDiagCfg.definition = std::string(
        "(&(>[x](DiagRel[x,x])(in[x,N]))(>[x,y](DiagRel3[x,y,y])(in[x,N])))");
    anchorDiagCfg.definitionSets["1"] = { "P(1)", "1" };
    anchorDiagCfg.definitionSets["2"] = { "(1)", "1" };
    diagConfigs["AnchorDiag"] = anchorDiagCfg;
    const gl::DomainTypingTable diagTable =
        gl::extractDomainTypingRules("(AnchorDiag[1,2])", diagConfigs);
    ASSERT_EQ(diagTable.domainAnchorSlot, 1);
    ASSERT_TRUE(diagTable.rules.empty());

    gl::UnaryImplicationRule diagAmbientRule;
    diagAmbientRule.anchorName = "AnchorDiag";
    diagAmbientRule.anchorArity = 2;
    diagAmbientRule.premisePred = "DiagRel";
    diagAmbientRule.premiseArity = 2;
    diagAmbientRule.premiseSlotMap = { 0, -1 };
    diagAmbientRule.conclusionPred = "DiagRel3";
    diagAmbientRule.conclusionArity = 3;
    diagAmbientRule.conclusionSlotMap = { 0, -1, 2 };
    diagAmbientRule.domainAnchorSlot = 1;
    diagAmbientRule.varDomainRequirements = { kIn, kIn };
    const std::string kDiag = "(>[1,2](AnchorDiag[1,2])";
    const std::string provedDiagTarget = kDiag + "(>[3,4](DiagRel3[3,4,2])!(=[3,2])))";
    const std::string openDiagDistinct = kDiag + "(>[3,4](DiagRel[3,4])!(=[3,2])))";
    std::vector<gl::RedundantConjecture> droppedDiag;
    const std::vector<std::string> keptDiag = gl::dropSubsumedConjectures(
        { provedDiagTarget, openDiagDistinct }, { provedDiagTarget }, diagConfigs, {},
        droppedDiag, {}, {}, { diagAmbientRule }, { provedDiagTarget }, nullptr, &diagTable);
    ASSERT_EQ(keptDiag.size(), static_cast<std::size_t>(2));
    ASSERT_TRUE(droppedDiag.empty());
}

TEST(compressor, drop_subsumed_conjectures_ambient_domain_typing_soundness) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const auto& entries = ea.definitionRegistry().entries();
    const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string kFta = "(>[1,2,3,4,5,6,7,8]" + anchor;
    const std::vector<int16_t> kComm = { 4, 5 };

    const std::string copImpliesBez = kFta
        + "(>[9](in[9,1])(>[10](in[10,1])(>[](coprime[1,2,3,5,9,10])(bez1[1,4,5,6,9,10])))))";
    const std::string notGeImpliesLt = kFta
        + "(>[9](in[9,1])(>[10](in[10,1])(>[]!(preorder[1,4,9,10])(strictOrder[1,4,10,9])))))";
    const std::string wellOrdering = kFta
        + "(>[9](subset[9,1])(>[]!(empty[9])(hasMinimum[1,4,9]))))";
    std::vector<gl::UnaryImplicationRule> implRules =
        gl::extractDefinitionalImplicationRules(configurations, entries);
    for (gl::UnaryImplicationRule& r : gl::extractUnaryImplicationRules(
             { copImpliesBez, notGeImpliesLt, wellOrdering }, anchor, configurations)) {
        implRules.push_back(std::move(r));
    }
    const gl::DomainTypingTable domainTable =
        gl::extractDomainTypingRules(anchor, configurations);
    const auto isKept = [](const std::vector<std::string>& v, const std::string& s) {
        return std::find(v.begin(), v.end(), s) != v.end();
    };

    // Positives: explicit in[v,N], anchor fXYZ (in3*), bez1 disjunction intersection,
    // and divisorSet subset introduction.
    const std::string provedBezH = kFta + "(>[9,10](bez1[1,4,5,6,9,10])!(=[2,10])))";
    const std::string openInCopH = kFta
        + "(>[9](in[9,1])(>[10](in[10,1])(>[](coprime[1,2,3,5,9,10])!(=[2,10])))))";
    const std::string provedMulBezH = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[](bez1[1,4,5,6,9,10])!(=[2,10]))))";
    const std::string openMulCopH = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[](coprime[1,2,3,5,9,10])!(=[2,10]))))";
    std::vector<gl::RedundantConjecture> droppedPosCop;
    const std::vector<std::string> keptPosCop = gl::dropSubsumedConjectures(
        { provedBezH, openInCopH }, { provedBezH }, configurations, kComm, droppedPosCop,
        {}, {}, implRules, { provedBezH }, nullptr, &domainTable);
    ASSERT_TRUE(isKept(keptPosCop, provedBezH));
    ASSERT_FALSE(isKept(keptPosCop, openInCopH));
    std::vector<gl::RedundantConjecture> droppedPosMul;
    const std::vector<std::string> keptPosMul = gl::dropSubsumedConjectures(
        { provedMulBezH, openMulCopH }, { provedMulBezH }, configurations, kComm, droppedPosMul,
        {}, {}, implRules, { provedMulBezH }, nullptr, &domainTable);
    ASSERT_TRUE(isKept(keptPosMul, provedMulBezH));
    ASSERT_FALSE(isKept(keptPosMul, openMulCopH));

    const std::string provedLeH = kFta + "(>[9,10](preorder[1,4,10,9])!(=[2,10])))";
    const std::string openBezNotGe = kFta
        + "(>[9,10](bez1[1,4,5,6,9,10])(>[]!(preorder[1,4,9,10])!(=[2,10]))))";
    std::vector<gl::RedundantConjecture> droppedPosBez;
    const std::vector<std::string> keptPosBez = gl::dropSubsumedConjectures(
        { provedLeH, openBezNotGe }, { provedLeH }, configurations, kComm, droppedPosBez,
        {}, {}, implRules, { provedLeH }, nullptr, &domainTable);
    ASSERT_TRUE(isKept(keptPosBez, provedLeH));
    ASSERT_FALSE(isKept(keptPosBez, openBezNotGe));

    const std::string provedHasMin = kFta + "(>[9](hasMinimum[1,4,9])(hasMinimum[1,4,9])))";
    const std::string openDivNotEmpty = kFta
        + "(>[9,10](divisorSet[1,4,5,7,10,9])(>[]!(empty[9])(hasMinimum[1,4,9]))))";
    std::vector<gl::RedundantConjecture> droppedPosSub;
    const std::vector<std::string> keptPosSub = gl::dropSubsumedConjectures(
        { provedHasMin, openDivNotEmpty }, { provedHasMin }, configurations, kComm, droppedPosSub,
        {}, {}, implRules, { provedHasMin }, nullptr, &domainTable);
    ASSERT_TRUE(isKept(keptPosSub, provedHasMin));
    ASSERT_FALSE(isKept(keptPosSub, openDivNotEmpty));

    // Negative 1: bare untyped coprime(a,b) => coprime(b,a) is NOT retired by bez1 => coprime(b,a).
    const std::string provedBezCopSym = kFta
        + "(>[9,10](bez1[1,4,5,6,9,10])(coprime[1,2,3,5,10,9])))";
    const std::string openBareCopSym = kFta
        + "(>[9,10](coprime[1,2,3,5,9,10])(coprime[1,2,3,5,10,9])))";
    std::vector<gl::RedundantConjecture> droppedNeg1;
    const std::vector<std::string> keptNeg1 = gl::dropSubsumedConjectures(
        { provedBezCopSym, openBareCopSym }, { provedBezCopSym }, configurations, kComm,
        droppedNeg1, {}, {}, implRules, { provedBezCopSym }, nullptr, &domainTable);
    ASSERT_TRUE(isKept(keptNeg1, provedBezCopSym));
    ASSERT_TRUE(isKept(keptNeg1, openBareCopSym));

    // Negative 2: coprime(a,b), !(a<=b) => H is NOT retired via !(a<=b) => b<a.
    const std::string openCopNotGe = kFta
        + "(>[9,10](coprime[1,2,3,5,9,10])(>[]!(preorder[1,4,9,10])!(=[2,10]))))";
    std::vector<gl::RedundantConjecture> droppedNeg2;
    const std::vector<std::string> keptNeg2 = gl::dropSubsumedConjectures(
        { provedLeH, openCopNotGe }, { provedLeH }, configurations, kComm,
        droppedNeg2, {}, {}, implRules, { provedLeH }, nullptr, &domainTable);
    ASSERT_TRUE(isKept(keptNeg2, provedLeH));
    ASSERT_TRUE(isKept(keptNeg2, openCopNotGe));

    // Negative 3: in[a,M], in[b,M], !(a<=b) => H (M != N) is NOT retired via !(a<=b) => b<a.
    const std::string openInMNotGe = kFta
        + "(>[9,10,11](in[9,11])(>[](in[10,11])(>[]!(preorder[1,4,9,10])!(=[2,10])))))";
    std::vector<gl::RedundantConjecture> droppedNeg3;
    const std::vector<std::string> keptNeg3 = gl::dropSubsumedConjectures(
        { provedLeH, openInMNotGe }, { provedLeH }, configurations, kComm,
        droppedNeg3, {}, {}, implRules, { provedLeH }, nullptr, &domainTable);
    ASSERT_TRUE(isKept(keptNeg3, provedLeH));
    ASSERT_TRUE(isKept(keptNeg3, openInMNotGe));

    // Negative 4: in[x,M], !(empty[M]) and subset[A,M], !(empty[M]) are NOT retired.
    const std::string openInMNotEmpty = kFta
        + "(>[9,10](in[10,9])(>[]!(empty[9])(hasMinimum[1,4,9]))))";
    const std::string openSubAMNotEmpty = kFta
        + "(>[9,10](subset[10,9])(>[]!(empty[9])(hasMinimum[1,4,9]))))";
    std::vector<gl::RedundantConjecture> droppedNeg4;
    const std::vector<std::string> keptNeg4 = gl::dropSubsumedConjectures(
        { provedHasMin, openInMNotEmpty, openSubAMNotEmpty }, { provedHasMin },
        configurations, kComm, droppedNeg4, {}, {}, implRules, { provedHasMin },
        nullptr, &domainTable);
    ASSERT_TRUE(isKept(keptNeg4, provedHasMin));
    ASSERT_TRUE(isKept(keptNeg4, openInMNotEmpty));
    ASSERT_TRUE(isKept(keptNeg4, openSubAMNotEmpty));

    // Negative 5 (head-typing leak): proved coprime(a,b) => coprime(b,a) does NOT
    // cross-bucket weaken via copImpliesBez to retire untyped coprime(a,b) => bez1(a,b).
    const std::string openCopBez = kFta
        + "(>[9,10](coprime[1,2,3,5,9,10])(bez1[1,4,5,6,9,10])))";
    std::vector<gl::RedundantConjecture> droppedNeg5;
    const std::vector<std::string> keptNeg5 = gl::dropSubsumedConjectures(
        { openBareCopSym, openCopBez }, { openBareCopSym }, configurations, kComm,
        droppedNeg5, {}, {}, implRules, { openBareCopSym }, nullptr, &domainTable);
    ASSERT_TRUE(isKept(keptNeg5, openBareCopSym));
    ASSERT_TRUE(isKept(keptNeg5, openCopBez));

    // Negative 6: mismatched domainAnchorSlot on a rule never fires even when
    // variables are verified in domainTable's domainAnchorSlot (1 != 2).
    std::vector<gl::UnaryImplicationRule> wrongSlotRules =
        gl::extractUnaryImplicationRules({ copImpliesBez }, anchor, configurations);
    ASSERT_EQ(wrongSlotRules.size(), static_cast<std::size_t>(1));
    wrongSlotRules[0].domainAnchorSlot = 2;
    std::vector<gl::RedundantConjecture> droppedNeg6;
    const std::vector<std::string> keptNeg6 = gl::dropSubsumedConjectures(
        { provedBezH, openInCopH }, { provedBezH }, configurations, kComm,
        droppedNeg6, {}, {}, wrongSlotRules, { provedBezH }, nullptr, &domainTable);
    ASSERT_TRUE(isKept(keptNeg6, provedBezH));
    ASSERT_TRUE(isKept(keptNeg6, openInCopH));
}

TEST(compressor, drop_subsumed_conjectures_two_premise_in_conjunction_no_false_drop) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ce::CoreExpressionMap configs = ea.definitionRegistry().configurations();
    ce::CoreExpressionConfig qCfg;
    qCfg.arity = 2;
    qCfg.signature = "(QRel[a,b])";
    configs["QRel"] = qCfg;
    ce::CoreExpressionConfig pCfg;
    pCfg.arity = 3;
    pCfg.signature = "(PConj[nSet,a,b])";
    pCfg.definition = std::string("(&(in[a,nSet])(QRel[a,b]))");
    configs["PConj"] = pCfg;

    const std::vector<gl::UnaryImplicationRule> implRules =
        gl::extractDefinitionalImplicationRules(configs, ea.definitionRegistry().entries());
    const std::string kFta = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::unordered_set<std::string> anchorTyping = { "(in[6,1])" };
    const std::string twoPrem = kFta
        + "(>[9](in[9,1])(>[10](QRel[9,10])(preorder[1,4,6,10]))))";
    const std::string onePremP = kFta
        + "(>[9,10](PConj[1,9,10])(preorder[1,4,6,10])))";
    const std::string constInstP = kFta
        + "(>[10](PConj[1,6,10])(preorder[1,4,6,10])))";

    // Without anchor-typing discharge, 2-premise (in[a,N]), QRel(a,b) => H must NOT
    // drop 1-premise PConj(N,a,b) => H.
    std::vector<gl::RedundantConjecture> droppedNoDischarge;
    const std::vector<std::string> keptNoDischarge = gl::dropSubsumedConjectures(
        { twoPrem, onePremP }, {}, configs, { 4, 5 }, droppedNoDischarge, anchorTyping,
        {}, implRules);
    ASSERT_EQ(keptNoDischarge.size(), static_cast<std::size_t>(2));
    ASSERT_TRUE(droppedNoDischarge.empty());

    // When (in[6,1]) genuinely discharges at the leaf, effective premise count is
    // 1 + 1 - 1 == 1 <= 1, so twoPrem still drops constInstP.
    std::vector<gl::RedundantConjecture> droppedDischarged;
    const std::vector<std::string> keptDischarged = gl::dropSubsumedConjectures(
        { twoPrem, constInstP }, {}, configs, { 4, 5 }, droppedDischarged, anchorTyping,
        {}, implRules);
    ASSERT_TRUE((keptDischarged == std::vector<std::string>{ twoPrem }));
    ASSERT_EQ(droppedDischarged.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(droppedDischarged[0].conjecture, constInstP);
}

TEST(compressor, retire_subsumed_open_conjectures_bridge_only_demands_and_fact_files) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string kFta = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";

    // 1. Bridge-only rows must NEVER directly retire broadcastable open conjectures.
    const std::string openCop = kFta
        + "(>[9,10](in2[9,10,3])(coprime[1,2,3,5,9,10])))";
    const std::string openPrime = kFta
        + "(>[9,10](in2[9,10,3])(>[](prime[1,4,5,6,7,9])(preorder[1,4,6,10]))))";
    const std::string bridgeShorter = kFta
        + "(>[9,10](in2[9,10,3])(preorder[1,4,6,10])))";
    ea.proofGridBuilder.addTheoremToMemory(openCop, ea.body, 0, false, ea.globalDependencies);
    ea.proofGridBuilder.addTheoremToMemory(openPrime, ea.body, 0, false, ea.globalDependencies);
    ea.theoremPublisher.bridgeOnlyInductionProofs = { openCop, bridgeShorter };
    ASSERT_EQ(ea.retireSubsumedOpenConjectures(
                  filterTestRules(), { openCop, openPrime }, { openCop, openPrime }, "test-bridge"),
              static_cast<std::size_t>(0));
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(openCop));
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(openPrime));

    // 2. Bridge-only copImpliesBez IS used read-only for rule extraction so a
    //    broadcast proved row retires an open conjecture.
    const std::string copImpliesBez = kFta
        + "(>[9](in[9,1])(>[10](in[10,1])(>[](coprime[1,2,3,5,9,10])(bez1[1,4,5,6,9,10])))))";
    const std::string provedMulBezH = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[](bez1[1,4,5,6,9,10])!(=[2,10]))))";
    const std::string openMulCopH = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[](coprime[1,2,3,5,9,10])!(=[2,10]))))";
    ea.proofGridBuilder.addTheoremToMemory(openMulCopH, ea.body, 0, false, ea.globalDependencies);
    ea.theoremPublisher.bridgeOnlyInductionProofs = { copImpliesBez };
    std::vector<std::string> rulesWithMulBez = filterTestRules();
    rulesWithMulBez.push_back(provedMulBezH);
    ASSERT_EQ(ea.retireSubsumedOpenConjectures(
                  rulesWithMulBez, { openMulCopH }, { openMulCopH }, "test-extract"),
              static_cast<std::size_t>(1));
    ASSERT_EQ(static_cast<int>(ea.theoremPublisher.retiredConjectures.count(openMulCopH)), 1);

    // 3. Demand-context preservation inside retireSubsumedOpenConjectures keeps
    //    D-370 demand-bearing a*b=c, b<c => a<=c open against b!=c => a<=c.
    const std::string cLtLe = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[](strictOrder[1,4,10,11])(preorder[1,4,9,11]))))";
    const std::string cNeLe = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[]!(=[10,11])(preorder[1,4,9,11]))))";
    ea.theoremPublisher.bridgeOnlyInductionProofs.clear();
    ea.proofGridBuilder.addTheoremToMemory(cLtLe, ea.body, 0, false, ea.globalDependencies);
    std::vector<std::string> rulesWithNeLe = filterTestRules();
    rulesWithNeLe.push_back(cNeLe);
    ASSERT_EQ(ea.retireSubsumedOpenConjectures(rulesWithNeLe, { cLtLe }, { cLtLe }, "test-demand"),
              static_cast<std::size_t>(0));
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(cLtLe));

    // 4. Cached ceFactFiles_ enables strict converse refutation for Pass 2.
    const std::string twoLeOneLe = kFta + "(>[9](preorder[1,4,7,9])(preorder[1,4,6,9])))";
    const std::string openLe1 = kFta
        + "(>[9,10](in2[9,10,3])(>[](preorder[1,4,6,9])(preorder[1,4,6,10]))))";
    ea.proofGridBuilder.addTheoremToMemory(openLe1, ea.body, 0, false, ea.globalDependencies);
    std::vector<std::string> rulesWithTwoOne = filterTestRules();
    rulesWithTwoOne.push_back(twoLeOneLe);
    ea.ceFactFiles_.clear();
    ASSERT_EQ(ea.retireSubsumedOpenConjectures(
                  rulesWithTwoOne, { openPrime, openLe1 }, { openPrime, openLe1 }, "test-nofacts"),
              static_cast<std::size_t>(0));
    ea.ceFactFiles_ = { {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i1,N])",
        "(in[i2,N])",
        "(preorder[N,+,i1,i1])",
        "!(preorder[N,+,i2,i1])"
    } };
    ASSERT_EQ(ea.retireSubsumedOpenConjectures(
                  rulesWithTwoOne, { openPrime, openLe1 }, { openPrime, openLe1 }, "test-facts"),
              static_cast<std::size_t>(1));
    ASSERT_EQ(static_cast<int>(ea.theoremPublisher.retiredConjectures.count(openPrime)), 1);
    ASSERT_TRUE(ea.theoremPublisher.conjectureOpen(openLe1));
}

TEST(compressor, extract_definitional_existential_implication_rules_and_subsumption) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const auto& entries = ea.definitionRegistry().entries();
    const std::string anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::string kFta = "(>[1,2,3,4,5,6,7,8]" + anchor;

    const std::vector<gl::UnaryImplicationRule> rules =
        gl::extractDefinitionalExistentialImplicationRules(anchor, configurations, entries);

    const auto findRule = [&](const std::string& premPred, const std::string& concPred)
        -> const gl::UnaryImplicationRule* {
        for (const gl::UnaryImplicationRule& r : rules) {
            if (r.premisePred == premPred && r.conclusionPred == concPred) return &r;
        }
        return nullptr;
    };

    const gl::UnaryImplicationRule* preRule = findRule("in3", "preorder");
    ASSERT_TRUE(preRule != nullptr);
    ASSERT_EQ(preRule->anchorName, std::string("AnchorFTA"));
    ASSERT_EQ(preRule->anchorArity, 8);
    ASSERT_TRUE(preRule->strict);
    ASSERT_TRUE(!preRule->premiseNegated && !preRule->conclusionNegated);
    ASSERT_EQ(preRule->domainAnchorSlot, 1);
    ASSERT_EQ(preRule->premiseSlotMap, (std::vector<int>{ 0, -1, -2, -3 }));
    ASSERT_EQ(preRule->conclusionSlotMap, (std::vector<int>{ 1, -3, 0, -2 }));
    ASSERT_EQ(preRule->varDomainRequirements,
              (std::vector<gl::AmbientDomainKind>{
                  gl::AmbientDomainKind::None, gl::AmbientDomainKind::InDomain,
                  gl::AmbientDomainKind::None, gl::AmbientDomainKind::None }));

    const gl::UnaryImplicationRule* seqRule = findRule("in2", "inSequence");
    ASSERT_TRUE(seqRule != nullptr);
    ASSERT_EQ(seqRule->premiseSlotMap, (std::vector<int>{ 0, -1, -2 }));
    ASSERT_EQ(seqRule->conclusionSlotMap, (std::vector<int>{ 1, -1, -2 }));
    ASSERT_EQ(seqRule->varDomainRequirements,
              (std::vector<gl::AmbientDomainKind>{
                  gl::AmbientDomainKind::InDomain, gl::AmbientDomainKind::None,
                  gl::AmbientDomainKind::None }));

    const gl::UnaryImplicationRule* minRule = findRule("minimum", "hasMinimum");
    ASSERT_TRUE(minRule != nullptr);
    ASSERT_EQ(minRule->premiseSlotMap, (std::vector<int>{ 1, 0, -1, -2 }));
    ASSERT_EQ(minRule->conclusionSlotMap, (std::vector<int>{ 1, 0, -1 }));
    ASSERT_EQ(minRule->varDomainRequirements,
              (std::vector<gl::AmbientDomainKind>{
                  gl::AmbientDomainKind::None, gl::AmbientDomainKind::None,
                  gl::AmbientDomainKind::InDomain }));

    for (const gl::UnaryImplicationRule& r : rules) {
        ASSERT_TRUE(r.strict);
        ASSERT_EQ(r.domainAnchorSlot, 1);
        ASSERT_NE(r.conclusionPred, std::string("bez1"));
        ASSERT_NE(r.conclusionPred, std::string("coprime"));
        ASSERT_NE(r.conclusionPred, std::string("prime"));
        ASSERT_NE(r.conclusionPred, std::string("strictOrder"));
    }

    // Synthetic checks: subset-guard positive, non-P(1)/multi-binder/compound/missing-formal/no-domain-anchor rejections.
    ce::CoreExpressionMap synthConfigs;
    ce::CoreExpressionConfig anchorCfg;
    anchorCfg.arity = 2;
    anchorCfg.signature = "(AnchorSyn[N,c])";
    anchorCfg.definitionSets["1"] = { "P(1)", "" };
    anchorCfg.definitionSets["2"] = { "(1)", "" };
    synthConfigs["AnchorSyn"] = anchorCfg;
    ce::CoreExpressionConfig noDomAnchorCfg;
    noDomAnchorCfg.arity = 1;
    noDomAnchorCfg.signature = "(AnchorNoDom[c])";
    noDomAnchorCfg.definitionSets["1"] = { "(1)", "" };
    synthConfigs["AnchorNoDom"] = noDomAnchorCfg;
    ce::CoreExpressionConfig rCfg;
    rCfg.arity = 2;
    rCfg.signature = "(R[S,x])";
    synthConfigs["R"] = rCfg;
    ce::CoreExpressionConfig goodSub;
    goodSub.arity = 2;
    goodSub.signature = "(HasSub[N,x])";
    goodSub.definition = std::string("!(>[S](subset[S,N])!(R[S,x]))");
    goodSub.definitionSets["1"] = { "P(1)", "" };
    goodSub.definitionSets["2"] = { "(1)", "" };
    synthConfigs["HasSub"] = goodSub;
    ce::CoreExpressionConfig badNonP1;
    badNonP1.arity = 2;
    badNonP1.signature = "(BadNonP1[A,x])";
    badNonP1.definition = std::string("!(>[S](in[S,A])!(R[S,x]))");
    badNonP1.definitionSets["1"] = { "(1)", "" };
    badNonP1.definitionSets["2"] = { "(1)", "" };
    synthConfigs["BadNonP1"] = badNonP1;
    ce::CoreExpressionConfig badMulti;
    badMulti.arity = 2;
    badMulti.signature = "(BadMulti[N,x])";
    badMulti.definition = std::string("!(>[S,T](subset[S,N])!(R[S,x]))");
    badMulti.definitionSets["1"] = { "P(1)", "" };
    badMulti.definitionSets["2"] = { "(1)", "" };
    synthConfigs["BadMulti"] = badMulti;
    ce::CoreExpressionConfig badMissingFormal;
    badMissingFormal.arity = 3;
    badMissingFormal.signature = "(BadMiss[N,x,y])";
    badMissingFormal.definition = std::string("!(>[S](subset[S,N])!(R[S,x]))");
    badMissingFormal.definitionSets["1"] = { "P(1)", "" };
    badMissingFormal.definitionSets["2"] = { "(1)", "" };
    badMissingFormal.definitionSets["3"] = { "(1)", "" };
    synthConfigs["BadMiss"] = badMissingFormal;
    ce::CoreExpressionConfig badCompound;
    badCompound.arity = 2;
    badCompound.signature = "(BadComp[N,x])";
    badCompound.definition = std::string("!(>[S](subset[S,N])!(&(R[S,x])(R[S,x])))");
    badCompound.definitionSets["1"] = { "P(1)", "" };
    badCompound.definitionSets["2"] = { "(1)", "" };
    synthConfigs["BadComp"] = badCompound;
    gl::CompiledExpressionMap synthEntries;
    ASSERT_TRUE(gl::extractDefinitionalExistentialImplicationRules(
                    "(AnchorNoDom[1])", synthConfigs, synthEntries).empty());
    const std::vector<gl::UnaryImplicationRule> synthRules =
        gl::extractDefinitionalExistentialImplicationRules(
            "(AnchorSyn[1,2])", synthConfigs, synthEntries);
    ASSERT_EQ(static_cast<int>(synthRules.size()), 1);
    ASSERT_EQ(synthRules[0].premisePred, std::string("R"));
    ASSERT_EQ(synthRules[0].conclusionPred, std::string("HasSub"));
    ASSERT_EQ(synthRules[0].varDomainRequirements,
              (std::vector<gl::AmbientDomainKind>{
                  gl::AmbientDomainKind::SubsetDomain, gl::AmbientDomainKind::None }));

    // End-to-end subsumption: unused-witness in3[12,13,11,5] and its commuted
    // twin in3[13,12,11,5] are dropped by preorder[1,5,12,11], while an untyped
    // arbitrary function variable F (no fXYZ[1,F]) does NOT fire projection,
    // and D-716 demandContext preserves an uncovered D-370 demand-bearing row.
    const gl::DomainTypingTable domainTyping =
        gl::extractDomainTypingRules(anchor, configurations);
    const std::vector<int16_t> commPos{ 4, 5 };
    const gl::AdmissionPolicy demandPolicy(ea.definitionRegistry(), ea.configuration());
    const gl::SubsumptionDemandContext demandCtx{
        &demandPolicy, &ea.definitionRegistry(), &ea.configuration(), "AnchorFTA"
    };
    const std::string shorterPre = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[12](preorder[1,5,12,11])"
          "(>[]!(preorder[1,5,12,10])(>[](prime[1,4,5,6,7,9])(preorder[1,5,9,12]))))))";
    const std::string unusedIn3Right = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[12,13,11,5])"
          "(>[]!(preorder[1,5,12,10])(>[](prime[1,4,5,6,7,9])(preorder[1,5,9,12]))))))";
    const std::string unusedIn3Left = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[12,13](in3[13,12,11,5])"
          "(>[]!(preorder[1,5,12,10])(>[](prime[1,4,5,6,7,9])(preorder[1,5,9,12]))))))";
    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = gl::dropSubsumedConjectures(
        { shorterPre, unusedIn3Right, unusedIn3Left }, {}, configurations, commPos, dropped,
        {}, {}, rules, {}, &demandCtx, &domainTyping);
    ASSERT_EQ(static_cast<int>(kept.size()), 1);
    ASSERT_EQ(kept[0], shorterPre);
    ASSERT_EQ(static_cast<int>(dropped.size()), 2);

    // Untyped operation variable 14 (not known to be fXYZ[1, 14]): witness 10
    // is not deductively verified in N, so in3[9,10,11,14] must NOT project.
    const std::string genericPre = kFta
        + "(>[9,11,14](preorder[1,14,9,11])(preorder[1,4,9,11])))";
    const std::string untypedIn3 = kFta
        + "(>[9,10,11,14](in3[9,10,11,14])(preorder[1,4,9,11])))";
    std::vector<gl::RedundantConjecture> droppedUntyped;
    const std::vector<std::string> keptUntyped = gl::dropSubsumedConjectures(
        { genericPre, untypedIn3 }, {}, configurations, commPos, droppedUntyped,
        {}, {}, rules, {}, &demandCtx, &domainTyping);
    ASSERT_EQ(static_cast<int>(keptUntyped.size()), 2);
    ASSERT_TRUE(droppedUntyped.empty());

    // D-716 demand preservation: a*b=c, 2<=b, 2<=c => a<c files a D-370 demand
    // on in3[marker,b,c,*] that a|c, 2<=c => a<c does NOT cover, so demandCtx keeps it.
    const std::string weakerDiv = kFta
        + "(>[9,11](preorder[1,5,9,11])(>[](preorder[1,4,7,11])(strictOrder[1,4,9,11]))))";
    const std::string demandIn3 = kFta
        + "(>[9,10,11](in3[9,10,11,5])(>[](preorder[1,4,7,10])(>[](preorder[1,4,7,11])(strictOrder[1,4,9,11]))))";
    std::vector<gl::RedundantConjecture> droppedDemand;
    const std::vector<std::string> keptDemand = gl::dropSubsumedConjectures(
        { weakerDiv, demandIn3 }, {}, configurations, commPos, droppedDemand,
        {}, {}, rules, {}, &demandCtx, &domainTyping);
    ASSERT_EQ(static_cast<int>(keptDemand.size()), 2);
    ASSERT_TRUE(droppedDemand.empty());
}

TEST(compressor, implication_subsumption_contract_asserts) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const auto& configurations = ea.definitionRegistry().configurations();
    const auto mode = gl::tests::testEnvironment("GL_TEST_IMPLICATION_SUBSUMPTION_ASSERT");
    if (!mode.has_value()) return;
    std::vector<gl::RedundantConjecture> dropped;
    if (*mode == "non_anchor_unary") {
        (void)gl::extractUnaryImplicationRules({}, "(in2[1,2,3])", configurations);
    } else if (*mode == "non_anchor_exproj") {
        (void)gl::extractDefinitionalExistentialImplicationRules(
            "(in2[1,2,3])", configurations, ea.definitionRegistry().entries());
    } else if (*mode == "non_anchor_domain") {
        (void)gl::extractDomainTypingRules("(in2[1,2,3])", configurations);
    } else if (*mode == "proved_outside_supplied") {
        (void)gl::dropSubsumedConjectures(
            {}, {}, configurations, {}, dropped, {}, {}, {}, { kSubsumer });
    } else if (*mode == "incomplete_demand_ctx") {
        gl::SubsumptionDemandContext incomplete;
        (void)gl::dropSubsumedConjectures(
            {}, {}, configurations, {}, dropped, {}, {}, {}, {}, &incomplete);
    }
}
