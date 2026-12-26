/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for induction eligibility and grid selection.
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
/// The weak-induction tests cover transfer patterns, ordinary checker
/// matching and publication, waiting, cancellation and activation.

#include "../memory.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "../prover.hpp"
#include "../infra/diagnostics_log.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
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
        gl::CompiledDefinitionFixture::sync(ea.definitions);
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

TEST(induction_slots, absent_transfer_preserves_direct_and_contradiction_regardless_of_head) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    ea.parameters.try_contradiction_negated_head = true;
    const std::string prefix =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](in2[9,10,3])"
        "(>[11](in3[10,10,11,5])(>[](prime[1,4,5,6,7,11])";
    const std::string guarded = prefix + "(preorder[1,4,6,9]))))))";
    const std::string carried = prefix + "(preorder[1,4,9,11]))))))";
    gl::diagnosticsLog() << std::flush;
    std::ifstream log(".debug/run_diagnostics.log", std::ios::ate);
    ASSERT_TRUE(log.is_open());
    const std::streampos oldEnd = log.tellg();
    ASSERT_TRUE(oldEnd != std::streampos(-1));
    ea.proofGridBuilder.addTheoremToMemory(guarded, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* goal = &ea.body;
    for (const char* premise : { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in[9,1])", "(in2[9,10,3])",
                                "(in3[10,10,11,5])", "(prime[1,4,5,6,7,11])" }) {
        goal = ea.simpleMapStore.findChild(goal, premise);
        ASSERT_TRUE(goal != nullptr);
    }
    ASSERT_EQ(goal->recursionCounter, 0);
    ASSERT_TRUE(goal->directProofBlock);
    const gl::NameId headId = goal->nameMap.lookup(sp("(preorder[1,4,6,9])"));
    ASSERT_TRUE(headId != 0 && goal->intToBeProved.lookup(gl::packStatementKey(headId, gl::NameMap::MAIN_ID)) != 0);
    ASSERT_TRUE(ea.simpleMapStore.findChild(goal, "__contradiction__!(preorder[1,4,6,9])") != nullptr);

    ea.proofGridBuilder.addTheoremToMemory(carried, ea.body, 0, false, ea.globalDependencies);
    ASSERT_FALSE(hasStepOn(ea, goal, "9"));
    ASSERT_EQ(goal->recursionCounter, 0);
    gl::diagnosticsLog() << std::flush;

    const std::string expected = "[weak transfer] unavailable variable=9 guard=(prime[1,4,5,6,7,11]) conjecture=" + guarded;
    log.seekg(oldEnd);
    ASSERT_TRUE(log.good());
    int32_t matches = 0;
    for (std::string line; std::getline(log, line);)
        if (line == expected) ++matches;
    ASSERT_TRUE(log.eof() && !log.bad());
    ASSERT_EQ(matches, 1);
}

TEST(induction_slots, absent_transfer_keeps_an_independent_digit_at_the_same_goal) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    const char* const conjecture =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[12](in[12,1])"
        "(>[10](in2[9,10,3])(>[11](in3[10,10,11,5])(>[](prime[1,4,5,6,7,11])"
        "(preorder[1,4,9,12])))))))";
    ea.proofGridBuilder.addTheoremToMemory(conjecture, ea.body, 0, false, ea.globalDependencies);
    gl::Memory* goal = &ea.body;
    for (const char* premise : { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in[9,1])", "(in[12,1])",
                                "(in2[9,10,3])", "(in3[10,10,11,5])", "(prime[1,4,5,6,7,11])" }) {
        goal = ea.simpleMapStore.findChild(goal, premise);
        ASSERT_TRUE(goal != nullptr);
    }
    ASSERT_FALSE(hasStepOn(ea, goal, "9"));
    ASSERT_TRUE(hasStepOn(ea, goal, "12"));
    ASSERT_EQ(goal->recursionCounter, 1);
}

TEST(induction_slots, weak_transfer_copies_shared_calculations_and_repeated_inputs_once) {
    gl::tests::ProverFixture ea("FTA");
    const std::vector<std::string> premises{
        "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in[22,1])", "(in2[9,10,3])", "(in3[10,10,11,5])",
        "(in3[11,22,12,4])", "(in3[10,12,13,5])", "(in3[9,22,14,4])", "(prime[1,4,5,6,7,13])"
    };
    const auto checks = ea.proofGridBuilder.weakTransferChecks(premises, sp("9"));
    ASSERT_EQ(checks.size(), 1U);
    ASSERT_TRUE((checks[0].extraPremises == std::vector<std::string>{
        "(in2[23,9,3])", "(in2[23,24,3])", "(in3[24,24,25,5])", "(in3[25,22,26,4])", "(in3[24,26,27,5])"
    }));
    ASSERT_EQ(checks[0].guard, premises.back());
    ASSERT_EQ(checks[0].target, "(prime[1,4,5,6,7,27])");
}

TEST(induction_slots, weak_transfer_uses_given_parameters_and_rejects_constructed_objects) {
    gl::tests::ProverFixture ea("FTA");
    const std::vector<std::string> premises{
        "(AnchorFTA[31,32,33,34,35,36,37,38])", "(sequence[31,34,32,61,62])",
        "(in[67,31])", "(inSequence[31,67,62])", "(prime[31,34,35,36,37,67])",
        "(divisorSet[31,34,35,37,67,68])", "(inSequence[31,67,68])", "(in[69,31])"
    };
    const auto checks = ea.proofGridBuilder.weakTransferChecks(premises, sp("67"));
    ASSERT_EQ(checks.size(), 2U);
    for (const auto& check : checks) {
        ASSERT_TRUE((check.extraPremises == std::vector<std::string>{ "(in2[70,67,33])" }));
    }
    ASSERT_EQ(checks[0].guard, premises[3]);
    ASSERT_EQ(checks[0].target, "(inSequence[31,70,62])");
    ASSERT_EQ(checks[1].guard, premises[4]);
    ASSERT_EQ(checks[1].target, "(prime[31,34,35,36,37,70])");

    const std::vector<std::string> introduced{
        premises[0], premises[2], "(inSequence[31,67,68])",
        "(sequence[31,34,32,61,68])", "(in2[67,69,33])", "(inSequence[31,69,68])"
    };
    ASSERT_TRUE(ea.proofGridBuilder.weakTransferChecks(introduced, sp("67")).empty());
    ASSERT_TRUE(ea.proofGridBuilder.weakTransferChecks(premises, sp("69")).empty());
}

TEST(induction_slots, weak_transfer_ignores_negated_atomic_and_ambiguous_premises) {
    gl::tests::ProverFixture ea("FTA");
    const char* const first = "(in2[9,10,3])";
    const char* const second = "(in3[10,10,11,5])";
    const char* const property = "(prime[1,4,5,6,7,11])";
    const auto checks = [&](std::initializer_list<const char*> chain) {
        std::vector<std::string> premises{ "(AnchorFTA[1,2,3,4,5,6,7,8])" };
        premises.insert(premises.end(), chain.begin(), chain.end());
        return ea.proofGridBuilder.weakTransferChecks(premises, sp("9"));
    };

    const auto reverse = checks({ property, second, first });
    ASSERT_EQ(reverse.size(), 1U);
    ASSERT_TRUE((reverse[0].extraPremises == std::vector<std::string>{
        "(in2[12,9,3])", "(in2[12,13,3])", "(in3[13,13,14,5])"
    }));
    const auto several = checks({ first, second, property, property, "(prime[1,4,5,6,7,9])" });
    ASSERT_EQ(several.size(), 2U);
    ASSERT_EQ(several[0].target, "(prime[1,4,5,6,7,14])");
    ASSERT_EQ(several[1].target, "(prime[1,4,5,6,7,12])");
    const auto freshInput = checks({ first, "(in3[10,12,11,5])", property });
    ASSERT_EQ(freshInput.size(), 1U);
    ASSERT_EQ(freshInput[0].extraPremises.back(), "(in3[14,12,15,5])");
    ASSERT_TRUE(checks({ first, second, "!(prime[1,4,5,6,7,11])" }).empty());
    ASSERT_TRUE(checks({ first, second, "(preorder[1,4,6,11])", "(in[11,1])" }).empty());
    ASSERT_TRUE(checks({ first, "(in2[6,10,3])", second, property }).empty());
    ASSERT_TRUE(checks({ first, "(in3[10,11,11,5])", property }).empty());
    ASSERT_TRUE(checks({ "(in2[9,2,3])", "(in2[2,11,3])", property }).empty());
    ASSERT_TRUE(checks({ "!(in2[9,10,3])", second, property }).empty());
    ASSERT_TRUE(checks({ "(unconfigured[9,10,3])", second, property }).empty());
    gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions).at("in2").uniquelyDefinableIndices.clear();
    ASSERT_TRUE(checks({ first, second, property }).empty());
}

TEST(induction_slots, weak_transfer_keeps_the_context_and_supports_the_premise_bound) {
    gl::tests::ProverFixture ea("FTA");
    std::vector<std::string> premises{ "(AnchorFTA[1,2,3,4,5,6,7,8])", "(in[9,1])" };
    for (int32_t i = 10; premises.size() + 1 < gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS; ++i) {
        premises.push_back("(in[" + std::to_string(i) + ",1])");
    }
    premises.push_back("(prime[1,4,5,6,7,9])");
    const auto checks = ea.proofGridBuilder.weakTransferChecks(premises, sp("9"));
    ASSERT_EQ(checks.size(), 1U);
    const std::string predecessor = std::to_string(premises.size() + 7);
    ASSERT_TRUE((checks[0].extraPremises == std::vector<std::string>{ "(in2[" + predecessor + ",9,3])" }));
    ASSERT_EQ(checks[0].target, "(prime[1,4,5,6,7," + predecessor + "])");
}

namespace {
    std::string transferRow(const std::vector<std::string>& premises, const std::string& head) {
        return gl::ImplicationBuilder::reconstructImplication(premises, head);
    }

    gl::Memory* transferBlock(gl::tests::ProverFixture& ea, const std::vector<std::string>& premises) {
        gl::Memory* block = &ea.body;
        for (const std::string& premise : premises) {
            block = ea.simpleMapStore.findChild(block, premise);
            ASSERT_TRUE(block != nullptr);
        }
        return block;
    }

    const std::string kTransferAnchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const std::vector<std::string> kTransferContext{
        kTransferAnchor, "(in[9,1])", "(prime[1,4,5,6,7,9])",
        "(inSequence[1,9,3])"
    };
    const std::vector<std::string> kPrimeCheckerPremises{
        kTransferAnchor, "(in2[9,10,3])", "(prime[1,4,5,6,7,10])"
    };
    const std::vector<std::string> kConstrainedPrimeCheckerPremises{
        kTransferAnchor, "(in[9,1])", "(in2[10,9,3])", "(prime[1,4,5,6,7,9])"
    };
    const std::vector<std::string> kFactorCheckerPremises{
        kTransferAnchor, "(in2[9,10,3])", "(inSequence[1,10,3])"
    };
    const std::string kPrimeChecker = transferRow(kPrimeCheckerPremises, "(prime[1,4,5,6,7,9])");
    const std::string kConstrainedPrimeChecker = transferRow(kConstrainedPrimeCheckerPremises, "(prime[1,4,5,6,7,10])");
    const std::string kFactorChecker = transferRow(kFactorCheckerPremises, "(inSequence[1,9,3])");
    const std::string kTransferHead = "(preorder[1,4,6,9])";
    const std::string kOtherTransferHead = "(preorder[1,4,9,7])";
}

TEST(induction_slots, existing_transfer_accepts_renaming_reordering_and_fewer_context_premises) {
    gl::tests::ProverFixture ea("FTA");
    const std::vector<std::string> current{
        kTransferAnchor, "(sequence[1,4,2,9,10])", "(in[11,1])", "(preorder[1,4,11,9])", "(inSequence[1,11,10])"
    };
    const auto requests = ea.proofGridBuilder.weakTransferChecks(current, sp("11"));
    ASSERT_EQ(requests.size(), 1U);
    std::vector<std::string> checker{
        "(AnchorFTA[31,32,33,34,35,36,37,38])", "(inSequence[31,52,54])", "(in2[53,52,33])"
    };
    const auto matches = [&](const std::vector<std::string>& premises, const char* head = "(inSequence[31,53,54])") {
        return ea.proofGridBuilder.matchesWeakTransfer(current, requests.front(), premises, sp(head));
    };
    ASSERT_TRUE(matches(checker));
    checker.insert(checker.begin() + 1, { "(preorder[31,34,52,51])", "(sequence[31,34,32,51,54])" });
    ASSERT_TRUE(matches(checker));
    auto other = checker;
    other[1] = "(preorder[31,34,53,51])";
    ASSERT_FALSE(matches(other));
    other = checker;
    other.back() = "(in2[52,53,33])";
    ASSERT_FALSE(matches(other));
    other.back() = "!(in2[53,52,33])";
    ASSERT_FALSE(matches(other));
    other = checker;
    other[3] = "(inSequence[31,52,55])";
    ASSERT_FALSE(matches(other));
    ASSERT_FALSE(matches(checker, "(inSequence[31,53,53])"));
    ASSERT_FALSE(matches(checker, "!(inSequence[31,53,54])"));
    ASSERT_FALSE(matches(checker, "(prime[31,34,35,36,37,53])"));
    checker.erase(checker.begin() + 3);
    ASSERT_FALSE(matches(checker));
}

TEST(induction_slots, existing_transfer_checks_the_nested_calculations_and_their_sharing) {
    gl::tests::ProverFixture ea("FTA");
    const std::vector<std::string> current{
        kTransferAnchor, "(in[9,1])", "(in3[9,9,10,5])", "(in2[10,11,3])", "(prime[1,4,5,6,7,11])"
    };
    const auto requests = ea.proofGridBuilder.weakTransferChecks(current, sp("9"));
    ASSERT_EQ(requests.size(), 1U);
    const auto& request = requests.front();
    std::vector<std::string> checker{
        kTransferAnchor, "(in2[13,14,3])", "(prime[1,4,5,6,7,11])", "(in3[12,12,13,5])",
        "(in2[12,9,3])", "(in2[10,11,3])", "(in3[9,9,10,5])"
    };
    ASSERT_TRUE(ea.proofGridBuilder.matchesWeakTransfer(current, request, checker, sp("(prime[1,4,5,6,7,14])")));
    auto other = checker;
    other[3] = "(in3[12,9,13,5])";
    ASSERT_FALSE(ea.proofGridBuilder.matchesWeakTransfer(current, request, other, sp("(prime[1,4,5,6,7,14])")));
    checker.pop_back();
    ASSERT_FALSE(ea.proofGridBuilder.matchesWeakTransfer(current, request, checker, sp("(prime[1,4,5,6,7,14])")));
}

TEST(induction_slots, existing_transfer_can_reuse_an_exact_determined_value) {
    gl::tests::ProverFixture ea("FTA");
    const std::vector<std::string> current{
        kTransferAnchor, "(in2[9,10,3])", "(in3[10,6,11,4])", "(in3[9,6,12,4])", "(prime[1,4,5,6,7,11])"
    };
    const auto requests = ea.proofGridBuilder.weakTransferChecks(current, sp("9"));
    ASSERT_EQ(requests.size(), 1U);
    ASSERT_EQ(requests.front().reusedTarget, "(prime[1,4,5,6,7,12])");
    ASSERT_TRUE(requests.front().reusesPredecessorRelation);
    ASSERT_TRUE(ea.proofGridBuilder.matchesWeakTransfer(current, requests.front(), current, sp("(prime[1,4,5,6,7,12])")));
    ASSERT_FALSE(ea.proofGridBuilder.matchesWeakTransfer(current, requests.front(), current, sp("(prime[1,4,5,6,7,9])")));

    const auto direct = ea.proofGridBuilder.weakTransferChecks(kPrimeCheckerPremises, sp("9"));
    ASSERT_EQ(direct.size(), 1U);
    ASSERT_TRUE(ea.proofGridBuilder.matchesWeakTransfer(kPrimeCheckerPremises, direct.front(), kPrimeCheckerPremises,
        sp("(prime[1,4,5,6,7,9])")));
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    ea.proofGridBuilder.addTheoremToMemory(kPrimeChecker, ea.body, 0, false, ea.globalDependencies);
    ASSERT_TRUE(ea.globalDependencies.weakTransferCheckers.empty());
    ASSERT_TRUE(ea.globalDependencies.weakTransferWaits.empty());
    ASSERT_EQ(transferBlock(ea, kPrimeCheckerPremises)->recursionCounter, 0);
}

TEST(induction_slots, checker_rows_keep_their_ordinary_routes_and_share_wake_across_steps) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = true;
    ea.parameters.try_contradiction_negated_head = true;
    const std::string first = transferRow(kTransferContext, kTransferHead);
    const std::string second = transferRow(kTransferContext, kOtherTransferHead);
    auto& dependencies = ea.globalDependencies;
    ea.proofGridBuilder.addTheoremsToMemory({ first, kPrimeChecker, second, kConstrainedPrimeChecker, kFactorChecker },
        ea.body, 0, dependencies);
    auto& waits = dependencies.weakTransferWaits;
    auto& checkers = dependencies.weakTransferCheckers;
    ASSERT_EQ(waits.size(), 2U);
    ASSERT_EQ(checkers.size(), 3U);
    ASSERT_TRUE(waits[0].goal == waits[1].goal);
    ASSERT_TRUE(waits[0].goal->isActive && waits[0].goal->directProofBlock);
    for (const auto& wait : waits) {
        ASSERT_TRUE(wait.state == gl::WeakTransferStep::Waiting && !wait.step->isActive);
        ASSERT_TRUE(wait.step->weakTransferAdmissions && wait.step->weakStepBlock && wait.step->recursionAuxyImplId != 0);
        ASSERT_EQ(wait.guards.size(), 2U);
        ASSERT_EQ(wait.guards[0].checkers.size(), 2U);
        ASSERT_EQ(wait.guards[1].checkers.size(), 1U);
    }
    ASSERT_TRUE(waits[0].guards[0].checkers == waits[1].guards[0].checkers);
    ASSERT_TRUE(waits[0].guards[1].checkers == waits[1].guards[1].checkers);
    ASSERT_EQ(dependencies.strongInductionOriginals.size(), 2U);
    gl::Memory* primeBlock = transferBlock(ea, kPrimeCheckerPremises);
    gl::Memory* constrainedPrimeBlock = transferBlock(ea, kConstrainedPrimeCheckerPremises);
    gl::Memory* factorBlock = transferBlock(ea, kFactorCheckerPremises);
    for (const gl::Memory* checker : { primeBlock, constrainedPrimeBlock, factorBlock }) {
        ASSERT_TRUE(checker->isActive && checker->directProofBlock);
        ASSERT_EQ(checker->recursionCounter, 0);
        ASSERT_FALSE(checker->intToBeProved.empty());
    }
    ASSERT_TRUE(ea.simpleMapStore.findChild(primeBlock, "__contradiction__!(prime[1,4,5,6,7,9])") != nullptr);
    ASSERT_TRUE(ea.simpleMapStore.findChild(waits[0].goal, "(in2[10,9,3])") == nullptr);
    gl::Memory* zero = ea.simpleMapStore.findChild(waits[0].goal, "(=[s(rec0),2])");
    ASSERT_TRUE(zero != nullptr && !zero->isActive);

    const auto& primeCandidate = checkers[waits[0].guards[0].checkers[0]];
    ASSERT_EQ(primeCandidate.conjecture, kPrimeChecker);
    ea.theoremPublisher.refreshTransferProofs(0);
    ASSERT_FALSE(primeCandidate.proved);
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kPrimeChecker, "proved not broadcast", "-1", "-1", primeBlock));
    ea.scopeLifecycle.settleWeakTransfers(ea.admissionMemory, ea.theoremPublisher, 4);
    ASSERT_FALSE(primeCandidate.proved);
    ASSERT_FALSE(waits[0].step->isActive);
    ASSERT_TRUE(ea.theoremPublisher.publishDirectProof(kConstrainedPrimeChecker, constrainedPrimeBlock));
    ea.scopeLifecycle.settleWeakTransfers(ea.admissionMemory, ea.theoremPublisher, 8);
    ASSERT_FALSE(waits[0].step->isActive);
    ASSERT_TRUE(ea.theoremPublisher.publishDirectProof(kFactorChecker, factorBlock));
    ea.scopeLifecycle.settleWeakTransfers(ea.admissionMemory, ea.theoremPublisher, 14);
    ea.scopeLifecycle.settleWeakTransfers(ea.admissionMemory, ea.theoremPublisher, 15);
    for (const auto& wait : waits) {
        ASSERT_TRUE(wait.state == gl::WeakTransferStep::Active);
        ASSERT_TRUE(wait.step->isActive && wait.step->hasWork && !wait.step->weakTransferAdmissions);
        ASSERT_EQ(wait.step->weakTransferActivationBurst, 14);
    }
    ASSERT_FALSE(zero->isActive);
}

TEST(induction_slots, absent_transfer_omits_only_the_affected_weak_step) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = true;
    ea.parameters.try_contradiction_negated_head = true;
    auto& deps = ea.globalDependencies;
    const std::string original = transferRow(kTransferContext, kTransferHead);
    ea.proofGridBuilder.addTheoremsToMemory({ original, kPrimeChecker }, ea.body, 0, deps);
    ASSERT_EQ(deps.weakTransferCheckers.size(), 1U);
    ASSERT_TRUE(deps.weakTransferWaits.empty());
    gl::Memory* goal = transferBlock(ea, kTransferContext);
    ASSERT_TRUE(goal->directProofBlock && goal->isActive);
    ASSERT_TRUE(ea.simpleMapStore.findChild(goal, "__contradiction__!(preorder[1,4,6,9])") != nullptr);
    gl::Memory* step = ea.simpleMapStore.findChild(goal, "(in2[rec0,9,3])");
    ASSERT_TRUE(step != nullptr && step->strongStepBlock && !step->weakStepBlock);
    ASSERT_EQ(goal->recursionCounter, 1);
}

TEST(induction_slots, weak_transfer_holds_admissions_and_cancels_before_a_same_barrier_wake) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    const std::vector<std::string> context{
        kTransferAnchor, "(in[9,1])", "(prime[1,4,5,6,7,9])", "(in[10,1])"
    };
    const std::string first = transferRow(context, "(preorder[1,4,6,10])");
    const std::string second = transferRow(context, "(preorder[1,4,10,7])");
    auto& deps = ea.globalDependencies;
    ea.proofGridBuilder.addTheoremsToMemory({ kPrimeChecker, first, second }, ea.body, 0, deps);
    ASSERT_EQ(deps.weakTransferWaits.size(), 2U);
    auto& firstWait = deps.weakTransferWaits[0];
    auto& surviving = deps.weakTransferWaits[1];
    ASSERT_TRUE(surviving.step->weakTransferAdmissions->pages.recordCount() > 0);
    ASSERT_TRUE(firstWait.step->weakTransferAdmissions->pages.recordCount() > 0);
    gl::Memory* checker = transferBlock(ea, kPrimeCheckerPremises);
    ASSERT_TRUE(ea.theoremPublisher.publishDirectProof(kPrimeChecker, checker));
    firstWait.goal->intToBeProved.eraseSet(gl::packStatementKey(firstWait.goalName, gl::NameMap::MAIN_ID));
    surviving.goal->hasWork = false;
    ea.scopeLifecycle.settleWeakTransfers(ea.admissionMemory, ea.theoremPublisher, 11);
    ASSERT_TRUE(firstWait.state == gl::WeakTransferStep::Cancelled);
    ASSERT_FALSE(firstWait.step->isActive);
    ASSERT_TRUE(!firstWait.step->weakTransferAdmissions && firstWait.step->weakTransferCancelled);
    ASSERT_TRUE(surviving.state == gl::WeakTransferStep::Active && surviving.step->isActive);
    ASSERT_EQ(surviving.step->weakTransferActivationBurst, 11);
    ASSERT_TRUE(surviving.goal->hasWork);
    surviving.goal->hasWork = false;
    ea.scopeLifecycle.settleWeakTransfers(ea.admissionMemory, ea.theoremPublisher, 12);
    ASSERT_FALSE(surviving.goal->hasWork);
}

TEST(induction_slots, a_withdrawn_or_vacuous_checker_cannot_wake_a_step) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    auto& deps = ea.globalDependencies;
    ea.proofGridBuilder.addTheoremsToMemory({ transferRow(kTransferContext, kTransferHead), kPrimeChecker, kFactorChecker },
        ea.body, 0, deps);
    ASSERT_EQ(deps.weakTransferWaits.size(), 1U);
    auto& wait = deps.weakTransferWaits[0];
    gl::Memory* prime = transferBlock(ea, kPrimeCheckerPremises);
    gl::Memory* factor = transferBlock(ea, kFactorCheckerPremises);
    const auto& primeCandidate = deps.weakTransferCheckers[wait.guards[0].checkers[0]];
    ASSERT_TRUE(ea.theoremPublisher.publishDirectProof(kPrimeChecker, prime));
    ea.scopeLifecycle.settleWeakTransfers(ea.admissionMemory, ea.theoremPublisher, 3);
    ASSERT_TRUE(primeCandidate.proved);
    ASSERT_FALSE(wait.step->isActive);

    const std::string opposite = transferRow(kPrimeCheckerPremises, "!(prime[1,4,5,6,7,9])");
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(opposite, "proved not broadcast", "-1", "-1", prime));
    ea.theoremPublisher.refreshTransferProofs(4);
    ASSERT_FALSE(primeCandidate.proved);
    prime->mainContradiction = true;
    ea.theoremPublisher.revertVacuousGlobalTheorems();
    ea.theoremPublisher.refreshTransferProofs(5);
    ASSERT_FALSE(primeCandidate.proved);
    ASSERT_TRUE(ea.theoremPublisher.publishDirectProof(kFactorChecker, factor));
    ea.scopeLifecycle.settleWeakTransfers(ea.admissionMemory, ea.theoremPublisher, 8);
    ASSERT_TRUE(wait.state == gl::WeakTransferStep::Waiting && !wait.step->isActive);
}

TEST(induction_slots, other_contradictory_heads_veto_only_checkers_with_the_same_premises) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    const std::vector<std::string> factorContext{ kTransferAnchor, kTransferContext[1], kTransferContext.back() };
    auto& deps = ea.globalDependencies;
    ea.proofGridBuilder.addTheoremsToMemory({ transferRow(kTransferContext, kTransferHead),
        transferRow(factorContext, kTransferHead), kPrimeChecker, kFactorChecker }, ea.body, 0, deps);
    ASSERT_EQ(deps.weakTransferWaits.size(), 2U);
    auto& blocked = deps.weakTransferWaits[0];
    auto& surviving = deps.weakTransferWaits[1];
    ASSERT_EQ(blocked.guards.size(), 2U);
    ASSERT_EQ(surviving.guards.size(), 1U);
    gl::Memory* prime = transferBlock(ea, kPrimeCheckerPremises);
    gl::Memory* factor = transferBlock(ea, kFactorCheckerPremises);
    ASSERT_FALSE(prime->mainContradiction);
    ASSERT_FALSE(factor->mainContradiction);
    ASSERT_TRUE(ea.theoremPublisher.publishDirectProof(kPrimeChecker, prime));
    ASSERT_TRUE(ea.theoremPublisher.publishDirectProof(kFactorChecker, factor));

    const std::string first = transferRow(kPrimeCheckerPremises, "(preorder[1,4,9,10])");
    const std::vector<std::string> reordered{ kPrimeCheckerPremises[0], kPrimeCheckerPremises[2], kPrimeCheckerPremises[1] };
    const std::string second = transferRow(reordered, "!(preorder[1,4,9,10])");
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(first, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(second, "single chapter proof", "-1", "-1"));
    ASSERT_TRUE(ea.globalTheoremProducers.back() == nullptr);
    ASSERT_TRUE(ea.globalTheoremProducers[ea.globalTheoremProducers.size() - 2] == nullptr);

    const auto rows = ea.globalTheoremList;
    const auto producers = ea.globalTheoremProducers;
    const auto theoremStrings = ea.globalTheoremStrings;
    const auto archive = ea.fullTheoremList;
    const auto positions = ea.theoremPublisher.publicationPositions();
    ea.scopeLifecycle.settleWeakTransfers(ea.admissionMemory, ea.theoremPublisher, 8);
    ASSERT_TRUE(blocked.state == gl::WeakTransferStep::Waiting && !blocked.step->isActive);
    ASSERT_FALSE(deps.weakTransferCheckers[blocked.guards[0].checkers[0]].proved);
    ASSERT_TRUE(surviving.state == gl::WeakTransferStep::Active && surviving.step->isActive);
    ASSERT_TRUE(deps.weakTransferCheckers[surviving.guards[0].checkers[0]].proved);
    ASSERT_TRUE(ea.globalTheoremList == rows);
    ASSERT_TRUE(ea.globalTheoremProducers == producers);
    ASSERT_TRUE(ea.globalTheoremStrings == theoremStrings);
    ASSERT_TRUE(ea.fullTheoremList == archive);
    ASSERT_TRUE(ea.theoremPublisher.publicationPositions() == positions);
    ASSERT_TRUE(ea.retractedVacuousTheorems.empty());
}

TEST(induction_slots, a_checker_publication_without_a_producer_cannot_wake_a_step) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    auto& deps = ea.globalDependencies;
    const std::vector<std::string> context{ kTransferAnchor, kTransferContext[1], kTransferContext[2] };
    ea.proofGridBuilder.addTheoremsToMemory({ transferRow(context, kTransferHead), kPrimeChecker }, ea.body, 0, deps);
    ASSERT_EQ(deps.weakTransferWaits.size(), 1U);
    const auto& wait = deps.weakTransferWaits[0];
    ASSERT_TRUE(ea.theoremPublisher.appendGlobalTheorem(kPrimeChecker, "single chapter proof", "-1", "-1"));
    ea.scopeLifecycle.settleWeakTransfers(ea.admissionMemory, ea.theoremPublisher, 7);
    ASSERT_TRUE(wait.state == gl::WeakTransferStep::Waiting && !wait.step->isActive);
    ASSERT_FALSE(deps.weakTransferCheckers[wait.guards[0].checkers[0]].proved);
}

TEST(induction_slots, declared_relation_inputs_are_given_in_either_premise_order) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.weak_induction = true;
    ea.parameters.strong_induction = false;
    const std::vector<std::string> current{
        kTransferAnchor, "(preorder[1,4,9,10])", "(in3[9,10,11,5])", "(prime[1,4,5,6,7,11])"
    };
    const std::vector<std::string> reordered{
        current[0], current[2], current[1], "(in[10,1])", current[3]
    };
    const auto first = ea.proofGridBuilder.weakTransferChecks(current, sp("9"));
    const auto second = ea.proofGridBuilder.weakTransferChecks(reordered, sp("9"));
    ASSERT_EQ(first.size(), 1U);
    ASSERT_EQ(second.size(), 1U);
    ASSERT_EQ(first[0].guard, current.back());
    ASSERT_EQ(second[0].guard, first[0].guard);
    ASSERT_EQ(second[0].target, first[0].target);
    ASSERT_TRUE(second[0].currentCalculations == first[0].currentCalculations);
    ASSERT_TRUE((first[0].extraPremises == std::vector<std::string>{ "(in2[12,9,3])", "(in3[12,10,13,5])" }));
    ASSERT_TRUE(second[0].extraPremises == first[0].extraPremises);

    auto& deps = ea.globalDependencies;
    ea.proofGridBuilder.addTheoremsToMemory({ transferRow(current, kTransferHead), transferRow(reordered, kTransferHead) },
        ea.body, 0, deps);
    ASSERT_TRUE(deps.weakTransferWaits.empty());
    ASSERT_TRUE(deps.weakTransferCheckers.empty());
    for (const auto* premises : { &current, &reordered }) {
        gl::Memory* goal = transferBlock(ea, *premises);
        ASSERT_TRUE(goal->directProofBlock);
        ASSERT_FALSE(hasStepOn(ea, goal, "9"));
    }
}
