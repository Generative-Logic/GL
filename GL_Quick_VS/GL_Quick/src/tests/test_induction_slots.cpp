/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the induction-slot mark (D-795).
///
/// @details
/// An MPL interface may mark a slot `"induction": false`; the compile lists
/// the marked slots of a definition entry in its batch config
/// (`no_induction`), the config loader turns them into
/// `CoreExpressionConfig::noInductionIndices`, and the grid build gives a
/// variable that occurs at a marked slot anywhere in a conjecture no
/// induction triad, weak or strong, while every other variable keeps
/// today's selection. Covers `ce::modifyCoreExpressionMap`'s `no_induction`
/// field, `ScopeTypeResolver::occursAtNoInductionSlot` and the triad loop of
/// `ProofGridBuilder::recordTheoremSeeding`.

#include "../memory.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "../prover.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {
    /// @brief Span over a string literal (tests only).
    gl::StrSpan sp(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }

    /// @brief FTA's G3 with typed variables: coprime a and b satisfy Bezout.
    ///        Its digit arguments are 9 (slot a of coprime and bez1) and 10
    ///        (slot b of both).
    const char* const kG3Typed =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](in[10,1])"
        "(>[](coprime[1,2,3,5,9,10])(bez1[1,4,5,6,9,10])))))";

    /// @brief Mark slot @p index (from 0) of operator @p name as never
    ///        inducted on in the fixture's configuration, as a batch config's
    ///        `no_induction` list does.
    void markSlot(gl::tests::ProverFixture& ea, const char* name, int index) {
        auto& configurations = gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions);
        const auto it = configurations.find(std::string(name));
        ASSERT_TRUE(it != configurations.end());
        it->second.noInductionIndices.push_back(index);
    }

    /// @brief G3's goal block: the block of its premise coprime[1,2,3,5,9,10]
    ///        under the typing blocks of 9 and 10 and the anchor block, or
    ///        null when one of them is missing (the test asserts on it).
    gl::Memory* g3GoalBlock(gl::tests::ProverFixture& ea) {
        gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        if (anchorLB == nullptr) return nullptr;
        gl::Memory* aLB = ea.simpleMapStore.findChild(anchorLB, "(in[9,1])");
        if (aLB == nullptr) return nullptr;
        gl::Memory* bLB = ea.simpleMapStore.findChild(aLB, "(in[10,1])");
        if (bLB == nullptr) return nullptr;
        return ea.simpleMapStore.findChild(bLB, "(coprime[1,2,3,5,9,10])");
    }

    /// @brief Whether @p goal has a step block on @p variable in any of the
    ///        first four triads.
    bool hasStepOn(gl::tests::ProverFixture& ea, gl::Memory* goal, const std::string& variable) {
        for (int rec = 0; rec < 4; ++rec) {
            const std::string key = "(in2[rec" + std::to_string(rec) + "," + variable + ",3])";
            if (ea.simpleMapStore.findChild(goal, key.c_str()) != nullptr) return true;
        }
        return false;
    }
} // namespace

// The loader turns a definition entry's `no_induction` names into signature
// positions; an entry without the field marks no slot.
TEST(induction_slots, config_lists_the_marked_slots_by_position) {
    const auto path = std::filesystem::temp_directory_path() / "gl_induction_slots_config_test.json";
    {
        std::ofstream out(path, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        out << R"json({"gate": {"arity": 3, "full_mpl": "(gate[a,b,c])", "short_mpl": "(gate[a,b,c])",
                    "definition_sets": {"1": ["(1)", true], "2": ["(1)", true], "3": ["(1)", true]},
                    "input_args": ["a", "b"], "output_args": ["c"], "uniquely_definable": ["c"],
                    "no_induction": ["c", "a"]},
                   "plain": {"arity": 3, "full_mpl": "(plain[a,b,c])", "short_mpl": "(plain[a,b,c])",
                    "definition_sets": {"1": ["(1)", true], "2": ["(1)", true], "3": ["(1)", true]},
                    "input_args": ["a", "b"], "output_args": ["c"], "uniquely_definable": []}})json";
    }
    const ce::CoreExpressionMap map = ce::modifyCoreExpressionMap(path);
    std::filesystem::remove(path);
    const auto gate = map.find(std::string("gate"));
    ASSERT_TRUE(gate != map.end());
    ASSERT_TRUE((gate->second.noInductionArgs == std::vector<std::string>{ "c", "a" }));
    ASSERT_TRUE((gate->second.noInductionIndices == std::vector<int>{ 2, 0 }));
    const auto plain = map.find(std::string("plain"));
    ASSERT_TRUE(plain != map.end());
    ASSERT_TRUE(plain->second.noInductionArgs.empty());
    ASSERT_TRUE(plain->second.noInductionIndices.empty());
}

// A variable at a marked slot is found in a premise, in the head and in a
// negated element; a variable only at unmarked slots, and every variable of a
// conjecture without marks, is not.
TEST(induction_slots, a_marked_slot_is_found_anywhere_in_the_conjecture) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ASSERT_FALSE(ea.scopeTypes.occursAtNoInductionSlot(sp(kG3Typed), sp("9")));
    ASSERT_FALSE(ea.scopeTypes.occursAtNoInductionSlot(sp(kG3Typed), sp("10")));

    markSlot(ea, "coprime", 4);   // coprime[N,i0,s,*,a,b]: slot a, in a premise
    ASSERT_TRUE(ea.scopeTypes.occursAtNoInductionSlot(sp(kG3Typed), sp("9")));
    ASSERT_FALSE(ea.scopeTypes.occursAtNoInductionSlot(sp(kG3Typed), sp("10")));

    markSlot(ea, "bez1", 5);      // bez1[N,+,*,i1,a,b]: slot b, in the head
    ASSERT_TRUE(ea.scopeTypes.occursAtNoInductionSlot(sp(kG3Typed), sp("10")));

    const char* const negated =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](in[10,1])"
        "(>[]!(coprime[1,2,3,5,10,9])(bez1[1,4,5,6,10,9])))))";
    ASSERT_TRUE(ea.scopeTypes.occursAtNoInductionSlot(sp(negated), sp("10")));   // slot a of the negated coprime
    ASSERT_TRUE(ea.scopeTypes.occursAtNoInductionSlot(sp(negated), sp("9")));    // slot b of bez1
    ASSERT_FALSE(ea.scopeTypes.occursAtNoInductionSlot(sp(negated), sp("1")));
}

// Weak induction: G3 builds a weak triad on each digit argument (10 as rec0,
// then 9); with coprime's slot a marked, 9 gets none and 10 keeps its triad.
TEST(induction_slots, weak_triads_skip_a_marked_variable_and_keep_the_others) {
    {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.weak_induction = true;
        ea.parameters.strong_induction = false;
        ea.proofGridBuilder.addTheoremToMemory(kG3Typed, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* goal = g3GoalBlock(ea);
        ASSERT_TRUE(goal != nullptr);
        ASSERT_TRUE(ea.simpleMapStore.findChild(goal, "(in2[rec0,10,3])") != nullptr);
        ASSERT_TRUE(ea.simpleMapStore.findChild(goal, "(in2[rec1,9,3])") != nullptr);
        ASSERT_EQ(goal->recursionCounter, 2);
    }
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    markSlot(ea, "coprime", 4);
    ea.proofGridBuilder.addTheoremToMemory(kG3Typed, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* goal = g3GoalBlock(ea);
    ASSERT_TRUE(goal != nullptr);
    ASSERT_TRUE(ea.simpleMapStore.findChild(goal, "(in2[rec0,10,3])") != nullptr);
    ASSERT_FALSE(hasStepOn(ea, goal, "9"));
    ASSERT_EQ(goal->recursionCounter, 1);
    ASSERT_EQ(std::get<0>(ea.globalDependencies.originalInductionVariableMap[0]), "10");
    ASSERT_EQ(ea.globalDependencies.originalInductionVariableMap.count(1), 0u);
}

// Strong induction: G3's two strong candidates (9 and 10, symmetric in
// coprime) both get a strong triad; with coprime's slot a marked, 9 gets none
// and 10 keeps its strong triad, still qualified as before.
TEST(induction_slots, strong_triads_skip_a_marked_variable_and_keep_the_others) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.parameters.weak_induction = false;
    ea.parameters.strong_induction = true;
    markSlot(ea, "coprime", 4);
    ea.proofGridBuilder.addTheoremToMemory(kG3Typed, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* goal = g3GoalBlock(ea);
    ASSERT_TRUE(goal != nullptr);
    ASSERT_TRUE(ea.simpleMapStore.findChild(goal, "(in2[rec0,10,3])") != nullptr);
    ASSERT_FALSE(hasStepOn(ea, goal, "9"));
    ASSERT_EQ(goal->recursionCounter, 1);
    const std::set<int> strong = { 0 };
    ASSERT_TRUE(ea.globalDependencies.strongInductionOriginals == strong);
    ASSERT_EQ(std::get<0>(ea.globalDependencies.originalInductionVariableMap[0]), "10");
}
