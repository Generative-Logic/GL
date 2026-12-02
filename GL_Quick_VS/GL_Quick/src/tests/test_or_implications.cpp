/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @brief Unit tests for the or-implication compacts
///        (D-309): an or's K-rule and subset-exclusion
///        rules stored as `(implication<N>[u_…])` instances on its registry
///        entry, compiled at the or's mint / the reduced-or closure seam,
///        round-tripped through the GL binary, and completed at the seam
///        for an or loaded without the field.

#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"

#include "../prover.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

    /// @brief Core name of a compact `(name[args])` / `!(name[args])`.
    std::string coreOf(const std::string& compact) {
        const std::size_t open = compact.find('(');
        const std::size_t bracket = compact.find('[');
        return compact.substr(open + 1, bracket - open - 1);
    }

    /// @brief Expand a compact `(implication<N>[args])` through its registry
    ///        entry exactly as the disintegrator's implication branch does:
    ///        signature tokens to the instance's arguments positionally, then
    ///        the full-bind reconstruction over the substituted elements.
    ///        Returns an empty string when the entry is missing or is not an
    ///        implication (the test asserts on it).
    std::string expandCompact(gl::tests::ProverFixture& ea,
                              const std::string& compact) {
        const gl::LogicalEntity* le =
            ea.definitions.compiledEntity(gl::StrSpan(coreOf(compact)));
        if (le == nullptr || le->category != "implication") return "";
        const std::vector<std::string> sigArgs = ce::getArgs(le->signature);
        const std::vector<std::string> instArgs = ce::getArgs(compact);
        if (sigArgs.size() != instArgs.size()) return "";
        std::map<std::string, std::string> subst;
        for (std::size_t i = 0; i < sigArgs.size(); ++i) {
            subst[sigArgs[i]] = instArgs[i];
        }
        std::vector<std::string> elems;
        for (const std::string& e : le->elements) {
            elems.push_back(ce::replaceKeysInString(e, subst));
        }
        if (elems.empty()) return "";
        const std::vector<std::string> premises(elems.begin(), elems.end() - 1);
        return gl::ImplicationBuilder::reconstructImplicationFullBind(premises, elems.back());
    }

    /// @brief The on-the-spot K-rule text for leaf @p i of @p leaves (the
    ///        disintegrator's former construction).
    std::string kRuleText(gl::tests::ProverFixture& ea,
                          const std::vector<std::string>& leaves,
                          std::size_t i) {
        std::vector<std::string> premises;
        for (std::size_t j = 0; j < leaves.size(); ++j) {
            if (j != i) premises.push_back(gl::DefinitionExpansion::negate(leaves[j]));
        }
        return gl::ImplicationBuilder::reconstructImplicationFullBind(premises, leaves[i]);
    }

    /// @brief A three-leaf or over two tokens, one leaf negated (I-175):
    ///        `(in[u_1,u_2]) OR (=[u_1,u_2]) OR !(in[u_2,u_1])`.
    const std::vector<std::string>& threeLeaves() {
        static const std::vector<std::string> leaves = {
            "(in[u_1,u_2])", "(=[u_1,u_2])", "!(in[u_2,u_1])" };
        return leaves;
    }

} // namespace

TEST(or_implications, expected_count_formula) {
    ASSERT_EQ(gl::OrRuleCompiler::expectedOrImplicationCount(2), 2);
    ASSERT_EQ(gl::OrRuleCompiler::expectedOrImplicationCount(3), 6);
    ASSERT_EQ(gl::OrRuleCompiler::expectedOrImplicationCount(4), 14);
    ASSERT_EQ(gl::OrRuleCompiler::expectedOrImplicationCount(8), 254);
}

TEST(or_implications, k_rules_compiled_at_mint_expand_to_todays_rules) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string>& leaves = threeLeaves();
    const std::string name = ea.orRuleCompiler.findOrMintOrOperator(leaves, 2);
    const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(le != nullptr);
    // At the mint: exactly the K-rules, in leaf order.
    ASSERT_EQ(static_cast<int>(le->implications.size()), 3);
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        const std::string& compact = le->implications[i];
        ASSERT_TRUE(compact.rfind("(implication", 0) == 0);
        // Every argument is one of the or's tokens (u_-prefixed projection).
        for (const std::string& a : ce::getArgs(compact)) {
            ASSERT_TRUE(a == "u_1" || a == "u_2");
        }
        ASSERT_EQ(static_cast<int>(ce::getArgs(compact).size()), 2);
        ASSERT_TRUE(expandCompact(ea, compact) == kRuleText(ea, leaves, i));
    }
    // A two-leaf or: two K-rules, single-premise each.
    const std::vector<std::string> two = { "(=[u_1,u_2])", "(in[u_2,u_1])" };
    const std::string name2 = ea.orRuleCompiler.findOrMintOrOperator(two, 2);
    const gl::LogicalEntity* le2 = ea.definitions.compiledEntity(gl::StrSpan(name2));
    ASSERT_TRUE(le2 != nullptr);
    ASSERT_EQ(static_cast<int>(le2->implications.size()), 2);
    ASSERT_TRUE(expandCompact(ea, le2->implications[0]) == kRuleText(ea, two, 0));
    ASSERT_TRUE(expandCompact(ea, le2->implications[1]) == kRuleText(ea, two, 1));
    // Idempotent on a registry reuse: the same list, no growth.
    const std::string again = ea.orRuleCompiler.findOrMintOrOperator(leaves, 2);
    ASSERT_TRUE(again == name);
    ASSERT_EQ(static_cast<int>(ea.definitions.compiledEntity(gl::StrSpan(name))->implications.size()), 3);
}

TEST(or_implications, subset_exclusions_appended_at_closure_seam) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string>& leaves = threeLeaves();
    const std::string name = ea.orRuleCompiler.findOrMintOrOperator(leaves, 2);
    ea.orRuleCompiler.preMintReducedOrs();
    const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(le != nullptr);
    // k = 3: 3 K-rules + 3 single-exclusion rules (j = 1 only).
    ASSERT_EQ(static_cast<int>(le->implications.size()), 6);
    for (std::size_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(expandCompact(ea, le->implications[i]) == kRuleText(ea, leaves, i));
    }
    // Subset rule for excluded index s: !leaf_s -> the reduced or over the
    // two survivors in parent order, the head instantiated over the parent's
    // tokens in first-appearance order across the survivors.
    for (std::size_t s = 0; s < 3; ++s) {
        std::vector<std::string> reduced;
        for (std::size_t j = 0; j < 3; ++j) {
            if (j != s) reduced.push_back(leaves[j]);
        }
        std::vector<std::string> tokOrder;
        const int arity = gl::OrRuleCompiler::renumberULeaves(reduced, &tokOrder);
        const std::string redName = ea.orRuleCompiler.findOrMintOrOperator(reduced, arity);
        std::string head = "(" + redName + "[";
        for (std::size_t t = 0; t < tokOrder.size(); ++t) {
            if (t > 0) head += ',';
            head += tokOrder[t];
        }
        head += "])";
        const std::vector<std::string> premises = { gl::DefinitionExpansion::negate(leaves[s]) };
        const std::string expected = gl::ImplicationBuilder::reconstructImplicationFullBind(premises, head);
        ASSERT_TRUE(expandCompact(ea, le->implications[3 + s]) == expected);
    }
    // The seam is idempotent.
    ea.orRuleCompiler.preMintReducedOrs();
    ASSERT_EQ(static_cast<int>(ea.definitions.compiledEntity(gl::StrSpan(name))->implications.size()), 6);
    // The reduced ors carry their own (two-leaf) lists.
    ea.definitions.forEachCompiledOr([&](const std::string& n, const gl::LogicalEntity& e) {
        (void)n;
        ASSERT_TRUE(!e.implications.empty());
        return false;
    });
}

TEST(or_implications, binary_round_trip_always_writes_the_list) {
    namespace fs = std::filesystem;
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string>& leaves = threeLeaves();
    const std::string name = ea.orRuleCompiler.findOrMintOrOperator(leaves, 2);
    ea.orRuleCompiler.preMintReducedOrs();
    const std::vector<std::string> expectedList =
        ea.definitions.compiledEntity(gl::StrSpan(name))->implications;
    ASSERT_EQ(static_cast<int>(expectedList.size()), 6);

    const fs::path dir = fs::temp_directory_path() / "gl_or_implications_test";
    fs::create_directories(dir);
    ea.compilationPersistence.exportCompiledExpressionsJSON(dir);
    const fs::path binPath = dir / "GL_binary_Peano.json";
    ASSERT_TRUE(fs::exists(binPath));

    // The key is written only for ors: read the file back and check.
    nlohmann::json root;
    {
        std::ifstream f(binPath.string());
        f >> root;
    }
    ASSERT_TRUE(root[name].contains("implications"));
    ASSERT_EQ(static_cast<int>(root[name]["implications"].size()), 6);
    for (auto it = root.begin(); it != root.end(); ++it) {
        const std::string cat = it.value().value("category", std::string());
        if (cat != "or" && cat != "existence") {
            ASSERT_FALSE(it.value().contains("implications"));
        } else {
            ASSERT_TRUE(it.value().contains("implications"));
        }
    }

    // Round trip: a fresh analyzer loads the same list verbatim.
    gl::tests::ProverFixture ea2(std::string("Peano"));
    ea2.compilationPersistence.loadGlBinary(binPath);
    const gl::LogicalEntity* le2 = ea2.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(le2 != nullptr);
    ASSERT_TRUE(le2->implications == expectedList);

    std::remove(binPath.string().c_str());
}

namespace {

    /// @brief Drop every `u_` prefix — the disintegrator's rules carry the
    ///        deposit's arguments u_-prefixed; the comparison is on the bare
    ///        names.
    std::string stripU(const std::string& s) {
        std::string out;
        for (std::size_t i = 0; i < s.size(); ++i) {
            if (s[i] == 'u' && i + 1 < s.size() && s[i + 1] == '_') { ++i; continue; }
            out += s[i];
        }
        return out;
    }

} // namespace

TEST(or_implications, cohort_registers_source_with_repeated_arguments) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    // Three tokens, two leaves; the instance below repeats one argument.
    const std::vector<std::string> leaves = { "(in[u_1,u_2])", "(in2[u_1,u_3,u_2])" };
    const std::string name = ea.orRuleCompiler.findOrMintOrOperator(leaves, 3);
    ea.orRuleCompiler.preMintReducedOrs();
    const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(le != nullptr);
    ASSERT_EQ(static_cast<int>(le->implications.size()), 2);

    // Deposit the or fact at the root LB's main scope, status 0:
    // u_1 -> 9, u_2 -> 10, u_3 -> 9 (repeated argument).
    const std::string inst = "(" + name + "[9,10,9])";
    const int lv[1] = { 0 };
    const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(inst), ea.body, 0, 0, lv, 1, origin,
        -1, -1, gl::StrSpan("main", 4), false);

    // No compact family instance enters the known registry.
    const std::map<std::string, std::string> subst = {
        { "u_1", "9" }, { "u_2", "10" }, { "u_3", "9" } };
    for (const std::string& tmpl : le->implications) {
        const std::string compact = ce::replaceKeysInString(tmpl, subst);
        ASSERT_TRUE(compact.rfind("(implication", 0) == 0);
        const gl::StatementFlags* row = gl::lookupStatementFlags(
            ((ea.body).intKnownStatements), ((ea.body).nameMap),
            gl::StrSpan(compact), gl::StrSpan("main", 4));
        ASSERT_TRUE(row == nullptr);
    }

    // Exclusion rules stay absent from hash memory; the source preserves arguments.
    bool k1 = false, k2 = false;
    const int32_t n = ((((ea.body).overallHashMemory)).originals).count();
    for (int32_t oi = 1; oi <= n; ++oi) {
        const auto c = gl::decodeValueVector(
            ((((ea.body).overallHashMemory)).originals).decodeKey(oi).ids,
            ((ea.body).ruleInterner));
        if (c.size() != 2) continue;
        const std::string prem = stripU(c[0]);
        const std::string head = stripU(c[1]);
        if (prem == "!(in2[9,9,10])" && head == "(in[9,10])") k1 = true;
        if (prem == "!(in[9,10])" && head == "(in2[9,9,10])") k2 = true;
    }
    ASSERT_TRUE(!k1);
    ASSERT_TRUE(!k2);
    ASSERT_EQ(((ea.body).orImplications).sources.count(), 1);
}

namespace {

    /// @brief The elements of a compact `(implication<N>[args])`: its
    ///        registry entry's premises, then its head, the signature tokens
    ///        replaced by the instance's arguments positionally. Empty when
    ///        the entry is missing or is not an implication (the test
    ///        asserts on the size).
    std::vector<std::string> compactElements(gl::tests::ProverFixture& ea,
                                             const std::string& compact) {
        const gl::LogicalEntity* le =
            ea.definitions.compiledEntity(gl::StrSpan(coreOf(compact)));
        if (le == nullptr || le->category != "implication") return {};
        const std::vector<std::string> sigArgs = ce::getArgs(le->signature);
        const std::vector<std::string> instArgs = ce::getArgs(compact);
        if (sigArgs.size() != instArgs.size()) return {};
        std::map<std::string, std::string> subst;
        for (std::size_t i = 0; i < sigArgs.size(); ++i) subst[sigArgs[i]] = instArgs[i];
        std::vector<std::string> elements;
        for (const std::string& e : le->elements) elements.push_back(ce::replaceKeysInString(e, subst));
        return elements;
    }

    /// @brief The disjuncts an or instance `(or<N>[args])` states: the or's
    ///        registry elements in its own order, its signature tokens
    ///        replaced by the instance's arguments. Empty when the entry is
    ///        missing or is not an or.
    std::vector<std::string> orInstanceDisjuncts(gl::tests::ProverFixture& ea,
                                                 const std::string& instance) {
        const gl::LogicalEntity* le =
            ea.definitions.compiledEntity(gl::StrSpan(coreOf(instance)));
        if (le == nullptr || le->category != "or") return {};
        const std::vector<std::string> sigArgs = ce::getArgs(le->signature);
        const std::vector<std::string> instArgs = ce::getArgs(instance);
        if (sigArgs.size() != instArgs.size()) return {};
        std::map<std::string, std::string> subst;
        for (std::size_t i = 0; i < sigArgs.size(); ++i) subst[sigArgs[i]] = instArgs[i];
        std::vector<std::string> disjuncts;
        for (const std::string& e : le->elements) disjuncts.push_back(ce::replaceKeysInString(e, subst));
        return disjuncts;
    }

    /// @brief The excluded index subsets of a k-leaf or in the order of its
    ///        subset-exclusion compacts: sizes 1 to k-2 ascending, each size
    ///        in lexicographic order.
    std::vector<std::vector<int>> excludedSubsets(int k) {
        std::vector<std::vector<int>> subsets;
        for (int size = 1; size <= k - 2; ++size) {
            std::vector<int> selection(static_cast<std::size_t>(size));
            for (int s = 0; s < size; ++s) selection[static_cast<std::size_t>(s)] = s;
            for (;;) {
                subsets.push_back(selection);
                int position = size - 1;
                while (position >= 0 && selection[static_cast<std::size_t>(position)] == k - size + position) --position;
                if (position < 0) break;
                ++selection[static_cast<std::size_t>(position)];
                for (int s = position + 1; s < size; ++s)
                    selection[static_cast<std::size_t>(s)] = selection[static_cast<std::size_t>(s) - 1] + 1;
            }
        }
        return subsets;
    }

    /// @brief The leaves a, b, c, d of the parent or, over two tokens; c and
    ///        d carry both tokens in opposite orders, so a reduction
    ///        renumbered from another leaf order swaps them.
    const std::vector<std::string>& sharedLeaves() {
        static const std::vector<std::string> leaves = {
            "(zzsxa[u_1])", "(zzsxb[u_2])", "(zzsxc[u_1,u_2])", "(zzsxd[u_2,u_1])" };
        return leaves;
    }

    /// @brief Register `d c b` and `d c a`, each renumbered in its own
    ///        order, then the parent `a b c d`: the parent's reductions
    ///        without a and without b are the first two ors, so its
    ///        survivors `c d` are registered only in their order.
    /// @return The parent's name.
    std::string registerSharedConfiguration(gl::tests::ProverFixture& ea) {
        const std::vector<std::string>& leaves = sharedLeaves();
        std::vector<std::string> first = { leaves[3], leaves[2], leaves[1] };
        std::vector<std::string> second = { leaves[3], leaves[2], leaves[0] };
        const int firstArity = gl::OrRuleCompiler::renumberULeaves(first);
        const int secondArity = gl::OrRuleCompiler::renumberULeaves(second);
        ea.orRuleCompiler.findOrMintOrOperator(first, firstArity);
        ea.orRuleCompiler.findOrMintOrOperator(second, secondArity);
        return ea.orRuleCompiler.findOrMintOrOperator(leaves, 2);
    }

    /// @brief The leaves of @p leaves whose indices are not in @p excluded,
    ///        in parent order.
    std::vector<std::string> survivorsOf(const std::vector<std::string>& leaves,
                                         const std::vector<int>& excluded) {
        std::vector<std::string> survivors;
        for (int j = 0; j < static_cast<int>(leaves.size()); ++j) {
            if (std::find(excluded.begin(), excluded.end(), j) == excluded.end())
                survivors.push_back(leaves[static_cast<std::size_t>(j)]);
        }
        return survivors;
    }

} // namespace

// Two ors registered before the closure hold three leaves of a third or in
// another order and numbering (`d c b` and `d c a` against `a b c d`), so the
// third or's reductions without a and without b are theirs, and its two-leaf
// survivors `c d` are registered only in their order: the configuration of
// the HWD gates, whose shared truth-table rows made the exact element-list
// lookup of the subset-exclusion compile assert. The closure completes, and
// every subset-exclusion compact of the parent names the canonically equal
// reduced or, with the arguments that make its disjuncts the survivors.
TEST(or_implications, subset_exclusion_heads_resolve_reductions_registered_in_another_order) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::vector<std::string>& leaves = sharedLeaves();
    const std::string name = registerSharedConfiguration(ea);
    ea.orRuleCompiler.preMintReducedOrs();
    const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(le != nullptr);
    ASSERT_EQ(static_cast<int>(le->implications.size()), gl::OrRuleCompiler::expectedOrImplicationCount(4));

    // No or lists the survivors c d in parent order.
    std::vector<std::string> parentOrder = { leaves[2], leaves[3] };
    gl::OrRuleCompiler::renumberULeaves(parentOrder);
    bool parentOrderRegistered = false;
    ea.definitions.forEachCompiledOr([&](const std::string& n, const gl::LogicalEntity& e) {
        (void)n;
        parentOrderRegistered = parentOrderRegistered || e.elements == parentOrder;
        return false;
    });
    ASSERT_FALSE(parentOrderRegistered);

    const std::vector<std::vector<int>> subsets = excludedSubsets(4);
    ASSERT_EQ(static_cast<int>(subsets.size()) + 4, static_cast<int>(le->implications.size()));
    bool survivorsCdChecked = false;
    for (std::size_t n = 0; n < subsets.size(); ++n) {
        const std::vector<std::string> elements = compactElements(ea, le->implications[4 + n]);
        ASSERT_EQ(elements.size(), subsets[n].size() + 1);
        // The premises: the excluded leaves negated.
        std::vector<std::string> premises(elements.begin(), elements.end() - 1);
        std::vector<std::string> negated;
        for (int j : subsets[n]) negated.push_back(gl::DefinitionExpansion::negate(leaves[static_cast<std::size_t>(j)]));
        std::sort(premises.begin(), premises.end());
        std::sort(negated.begin(), negated.end());
        ASSERT_TRUE(premises == negated);
        // The head names the canonically equal reduced or ...
        const std::string& head = elements.back();
        const std::vector<std::string> survivors = survivorsOf(leaves, subsets[n]);
        std::vector<std::string> reduced = survivors;
        std::vector<std::string> tokOrder;
        const int arity = gl::OrRuleCompiler::renumberULeaves(reduced, &tokOrder);
        bool minted = true;
        std::vector<int> positions;
        const std::string canonical = ea.orRuleCompiler.findOrMintOrOperator(reduced, arity, &minted, &positions);
        ASSERT_FALSE(minted);
        ASSERT_TRUE(coreOf(head) == canonical);
        // ... with the arguments that make its disjuncts the survivors.
        std::vector<std::string> stated = orInstanceDisjuncts(ea, head);
        std::vector<std::string> expected = survivors;
        std::sort(stated.begin(), stated.end());
        std::sort(expected.begin(), expected.end());
        ASSERT_TRUE(stated == expected);
        if (subsets[n].size() == 2 && subsets[n][0] == 0 && subsets[n][1] == 1) {
            // The survivors c d: their or lists d c, so the head swaps the
            // parent's tokens.
            const std::vector<std::string> swapped = { tokOrder[1], tokOrder[0] };
            ASSERT_TRUE(ce::getArgs(head) == swapped);
            const std::vector<std::string> inOrOrder = { leaves[3], leaves[2] };
            ASSERT_TRUE(orInstanceDisjuncts(ea, head) == inOrOrder);
            survivorsCdChecked = true;
        }
    }
    ASSERT_TRUE(survivorsCdChecked);
}

// The parent or registered alone has every reduction minted in its own order,
// so its subset-exclusion heads are unpermuted. List position by list
// position, the heads of the configuration above, permuted onto reductions
// registered in another order, state the same exclusions: the same premises
// and a head whose disjuncts are the same survivors.
TEST(or_implications, permuted_subset_exclusion_heads_state_the_unpermuted_exclusions) {
    const std::vector<std::string>& leaves = sharedLeaves();
    gl::tests::ProverFixture shared(std::string("Peano"));
    const std::string sharedName = registerSharedConfiguration(shared);
    shared.orRuleCompiler.preMintReducedOrs();
    gl::tests::ProverFixture alone(std::string("Peano"));
    const std::string aloneName = alone.orRuleCompiler.findOrMintOrOperator(leaves, 2);
    alone.orRuleCompiler.preMintReducedOrs();
    const gl::LogicalEntity* sharedLe = shared.definitions.compiledEntity(gl::StrSpan(sharedName));
    const gl::LogicalEntity* aloneLe = alone.definitions.compiledEntity(gl::StrSpan(aloneName));
    ASSERT_TRUE(sharedLe != nullptr);
    ASSERT_TRUE(aloneLe != nullptr);
    ASSERT_EQ(sharedLe->implications.size(), aloneLe->implications.size());

    const std::vector<std::vector<int>> subsets = excludedSubsets(4);
    int reordered = 0;
    for (std::size_t n = 0; n < subsets.size(); ++n) {
        const std::vector<std::string> sharedElements = compactElements(shared, sharedLe->implications[4 + n]);
        const std::vector<std::string> aloneElements = compactElements(alone, aloneLe->implications[4 + n]);
        ASSERT_EQ(sharedElements.size(), subsets[n].size() + 1);
        ASSERT_EQ(aloneElements.size(), subsets[n].size() + 1);
        // Alone, the head is unpermuted: its arguments are the survivors'
        // tokens in first-appearance order, its or lists them in parent order.
        const std::vector<std::string> survivors = survivorsOf(leaves, subsets[n]);
        std::vector<std::string> reduced = survivors;
        std::vector<std::string> tokOrder;
        gl::OrRuleCompiler::renumberULeaves(reduced, &tokOrder);
        ASSERT_TRUE(ce::getArgs(aloneElements.back()) == tokOrder);
        const std::vector<std::string> aloneDisjuncts = orInstanceDisjuncts(alone, aloneElements.back());
        ASSERT_TRUE(aloneDisjuncts == survivors);
        // The same exclusion: equal premises, and a head that states the
        // same disjuncts.
        std::vector<std::string> sharedPremises(sharedElements.begin(), sharedElements.end() - 1);
        std::vector<std::string> alonePremises(aloneElements.begin(), aloneElements.end() - 1);
        std::sort(sharedPremises.begin(), sharedPremises.end());
        std::sort(alonePremises.begin(), alonePremises.end());
        ASSERT_TRUE(sharedPremises == alonePremises);
        std::vector<std::string> sharedDisjuncts = orInstanceDisjuncts(shared, sharedElements.back());
        if (sharedDisjuncts != aloneDisjuncts) ++reordered;
        std::vector<std::string> sortedAlone = aloneDisjuncts;
        std::sort(sharedDisjuncts.begin(), sharedDisjuncts.end());
        std::sort(sortedAlone.begin(), sortedAlone.end());
        ASSERT_TRUE(sharedDisjuncts == sortedAlone);
    }
    // At least the survivors c d (and b c d, a c d) are listed in another
    // order by the shared configuration's reduced ors.
    ASSERT_GE(reordered, 3);
}
