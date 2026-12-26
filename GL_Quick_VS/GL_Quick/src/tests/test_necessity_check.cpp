/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
// Unit tests for checkNecessityForEquality (CNFE) and its goal-rescan floor:
// the sign of a rule head must equal the goal's sign, a call visits only the
// chains from its first chain id on, the door's goal rescan raises the floor
// over the chains it visited, and the owner-less sweep remaps the floor.
#include "../memory.hpp"
#include <cstddef>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"

#include "../prover.hpp"

#include <cstring>
#include <map>
#include <vector>
#include <string>

namespace {

    /// @brief Span over a string literal (tests only).
    gl::StrSpan sp(const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    }

    /// @brief Install one implication into the LB's overall hash memory
    ///        exactly as the door does (chain, head and remaining arguments
    ///        from the one decomposition).
    void install(gl::tests::ProverFixture& ea, const std::string& impl, const char* scope = "main") {
        gl::ScratchArena& kvArena = gl::scratchArenas().forSlot(
            gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope kvScope(kvArena);
        gl::StrSpan chainRun[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int32_t chainRunN = 0;
        gl::StrSpan headSpan;
        gl::StrSpan remKeyRun[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        int32_t remKeyRunN = 0;
        ea.hashRuleInstaller.decomposeImplicationForInstall(gl::StrSpan(impl), kvArena,
            chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN);
        const int lv[1] = { 0 };
        ea.hashRuleInstaller.addToHashMemory(chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN,
            ea.body, gl::JoinRuleStore::kPoolAll, lv, 1, gl::StrSpan(impl),
            ea.parameters.maxIterationNumberVariable,
            ea.parameters.standardMaxSecondaryNumber, false,
            ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11),
            false, gl::StrSpan(impl), sp(scope));
    }

    /// @brief Whether CNFE prepared @p premise at `main` (its prepared-marker
    ///        template is recorded; the premise carries no changeable
    ///        argument, so the marker form is the premise itself).
    bool prepared(gl::tests::ProverFixture& ea, const char* premise) {
        return ((ea.body).integrationPreparedMarker).contains(gl::mintTemplateKey(
            ((ea.body).templateInterner), ((ea.body).nameMap), premise, "main"));
    }

    /// @brief Whether CNFE prepared @p premise at @p scope.
    bool preparedAt(gl::tests::ProverFixture& ea, const char* premise, const std::string& scope) {
        return ((ea.body).integrationPreparedMarker).contains(gl::mintTemplateKey(
            ((ea.body).templateInterner), ((ea.body).nameMap), premise, scope));
    }

    /// @brief Deposit @p text at `main` through the door with @p status.
    void deposit(gl::tests::ProverFixture& ea, const char* text, int status) {
        const int lv[1] = { 0 };
        const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
        ea.statementMemory.addExprToMemoryBlock(sp(text), ea.body, 0, status, lv, 1, origin,
            -1, -1, sp("main"), false);
    }

    /// @brief Whether @p statement is a known statement at `main`.
    bool known(gl::tests::ProverFixture& ea, const char* statement) {
        return gl::lookupStatementFlags(((ea.body).intKnownStatements), ((ea.body).nameMap),
            std::string(statement), std::string("main")) != nullptr;
    }

    /// @brief Whether @p statement is a known statement at exactly @p scope.
    bool knownAt(gl::tests::ProverFixture& ea, const char* statement, const std::string& scope) {
        return gl::lookupStatementFlags(((ea.body).intKnownStatements), ((ea.body).nameMap),
            std::string(statement), scope) != nullptr;
    }

    /// @brief The two-constant rule of the tests below: its head `in2[1,2,u_6]`
    ///        carries the constants 1 and 2 beside the fixed argument `u_6`;
    ///        the equality premises hold the goal's arguments as fixed
    ///        arguments, so replacing the constants repeats them.
    const char* const kTwoConstantRule =
        "(>[1,2](in3[1,2,u_8,u_4])(>[](=[1,u_9])(>[](=[2,u_10])(in2[1,2,u_6]))))";

} // namespace

// A positive goal prepares the premises of the chains whose head is positive
// only; a negated goal those of the negated heads only. A rule concluding the
// goal's negation cannot help establish the goal.
TEST(necessity_check, goal_prepares_only_heads_of_its_own_sign) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))");
    install(ea, "(>[1](in2[1,u_7,u_6])!(in[1,u_5]))");
    ASSERT_EQ(((((ea.body).overallHashMemory)).originals).count(), 2);

    ea.integrationProcessor.checkNecessityForEquality(sp("(in[x,5])"), ea.body, sp("main"), 1, 1);
    ASSERT_TRUE(prepared(ea, "(in3[x,7,8,4])"));
    ASSERT_FALSE(prepared(ea, "(in2[x,7,6])"));

    ea.integrationProcessor.checkNecessityForEquality(sp("!(in[y,5])"), ea.body, sp("main"), 1, 1);
    ASSERT_TRUE(prepared(ea, "(in2[y,7,6])"));
    ASSERT_FALSE(prepared(ea, "(in3[y,7,8,4])"));
}

// A head with two constants beside a fixed argument matches the goal at both
// constant slots: every premise is prepared with both goal arguments, and each
// constant whose goal argument then repeats in a premise gets its own copy.
TEST(necessity_check, goal_matches_a_head_with_two_constants_and_copies_both) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, kTwoConstantRule);
    ASSERT_EQ(((((ea.body).overallHashMemory)).originals).count(), 1);

    ea.integrationProcessor.checkNecessityForEquality(sp("(in2[9,10,6])"), ea.body, sp("main"), 1, 1);
    ASSERT_TRUE(prepared(ea, "(in3[9,10,8,4])"));
    ASSERT_TRUE(known(ea, "(=[9,9_copy])"));
    ASSERT_TRUE(known(ea, "(=[10,10_copy])"));
}

// In a join batch the same goal prepares the same premises and writes
// no copy: the join binds two variables to one name
// (D-863).
TEST(necessity_check, in_a_join_batch_a_repeated_goal_argument_gets_no_copy) {
    gl::tests::ProverFixture ea("Peano");
    ea.parameters.inference_engine = gl::InferenceEngine::join;
    install(ea, kTwoConstantRule);

    ea.integrationProcessor.checkNecessityForEquality(sp("(in2[9,10,6])"), ea.body, sp("main"), 1, 1);
    ASSERT_TRUE(prepared(ea, "(in3[9,10,8,4])"));
    ASSERT_FALSE(known(ea, "(=[9,9_copy])"));
    ASSERT_FALSE(known(ea, "(=[10,10_copy])"));
    ASSERT_EQ(((ea.body).nameMap).lookup(std::string("(=[9,9_copy])")), 0);
}

// Only a constant whose goal argument repeats in a premise demands a copy: with
// the equality premise for the first constant alone, the second gets none.
TEST(necessity_check, only_the_constant_whose_argument_repeats_gets_a_copy) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1,2](in3[1,2,u_8,u_4])(>[](=[1,u_9])(in2[1,2,u_6])))");

    ea.integrationProcessor.checkNecessityForEquality(sp("(in2[9,10,6])"), ea.body, sp("main"), 1, 1);
    ASSERT_TRUE(prepared(ea, "(in3[9,10,8,4])"));
    ASSERT_TRUE(known(ea, "(=[9,9_copy])"));
    ASSERT_FALSE(known(ea, "(=[10,10_copy])"));
}

// The fixed argument beside the two constants must equal the goal's argument
// at its slot; otherwise the chain is no candidate.
TEST(necessity_check, two_constant_head_needs_its_fixed_argument_to_match) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, kTwoConstantRule);

    ea.integrationProcessor.checkNecessityForEquality(sp("(in2[9,10,7])"), ea.body, sp("main"), 1, 1);
    ASSERT_FALSE(prepared(ea, "(in3[9,10,7,4])"));
    ASSERT_FALSE(prepared(ea, "(in3[9,10,8,4])"));
    ASSERT_FALSE(known(ea, "(=[9,9_copy])"));
    ASSERT_FALSE(known(ea, "(=[10,10_copy])"));
}

// A head made of two constants and nothing else leaves no argument to match
// and is no candidate.
TEST(necessity_check, head_of_only_two_constants_is_no_candidate) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1,2](in3[1,2,u_8,u_4])(=[1,2]))");

    ea.integrationProcessor.checkNecessityForEquality(sp("(=[9,10])"), ea.body, sp("main"), 1, 1);
    ASSERT_FALSE(prepared(ea, "(in3[9,10,8,4])"));
}

// A call visits only the chains from its first chain id on: the goal rescan's
// floor skips the chains an earlier call already visited.
TEST(necessity_check, first_chain_id_skips_the_earlier_chains) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))");
    install(ea, "(>[1](in2[1,u_7,u_6])(in[1,u_5]))");
    ASSERT_EQ(((((ea.body).overallHashMemory)).originals).count(), 2);

    ea.integrationProcessor.checkNecessityForEquality(sp("(in[x,5])"), ea.body, sp("main"), 2, 1);
    ASSERT_TRUE(prepared(ea, "(in2[x,7,6])"));
    ASSERT_FALSE(prepared(ea, "(in3[x,7,8,4])"));

    ea.integrationProcessor.checkNecessityForEquality(sp("(in[x,5])"), ea.body, sp("main"), 1, 1);
    ASSERT_TRUE(prepared(ea, "(in3[x,7,8,4])"));
}

// A goal prepared again at the same scope (the second call revisits the chain
// the first one prepared) dry-runs under a new numbered sentinel scope, and
// every sentinel is queued for the step's wipe and filtered
// (D-496).
// The door: a goal registered before a matching rule gets the rule's premise
// prepared by the goal rescan that follows the rule's install, and every
// rescan raises the floor to the chain count it started with.
TEST(necessity_check, door_goal_rescan_prepares_new_chains_and_raises_the_floor) {
    gl::tests::ProverFixture ea("Peano");
    gl::HashMemory& hm = ((ea.body).overallHashMemory);
    ASSERT_EQ(((hm).goalScanChainMark), 0);

    deposit(ea, "(in[x,5])", 2);   // the goal
    ASSERT_EQ(((ea.body).intToBeProved).count(), 1);
    ASSERT_EQ(((hm).goalScanChainMark), 0);

    // The door installs rules from compact implications. The rescan raises
    // the floor to the chain count it started with; the preparations it runs
    // may install further chains above the floor.
    const std::string rule1 =
        ea.structuralCompiler.compileImplicationToCompact("(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))");
    const std::string rule2 =
        ea.structuralCompiler.compileImplicationToCompact("(>[1](in2[1,u_7,u_6])(in[1,u_5]))");
    ea.orRuleCompiler.preMintReducedOrs();
    deposit(ea, rule1.c_str(), 0);
    ASSERT_TRUE(((hm).originals).count() >= 1);
    ASSERT_TRUE(prepared(ea, "(in3[x,7,8,4])"));
    const int32_t m1 = ((hm).goalScanChainMark);
    ASSERT_TRUE(m1 >= 1 && m1 <= ((hm).originals).count());

    const int32_t before = ((hm).originals).count();
    deposit(ea, rule2.c_str(), 0);
    ASSERT_TRUE(((hm).originals).count() > before);
    ASSERT_TRUE(prepared(ea, "(in2[x,7,6])"));
    ASSERT_TRUE(((hm).goalScanChainMark) > before
                && ((hm).goalScanChainMark) <= ((hm).originals).count());
}

// The goal rescan visits every goal over the chains above the floor only and
// raises the floor to the chain count it started with.
TEST(necessity_check, goal_rescan_visits_only_chains_above_the_floor) {
    gl::tests::ProverFixture ea("Peano");
    gl::HashMemory& hm = ((ea.body).overallHashMemory);
    deposit(ea, "(in[x,5])", 2);   // the goal; its door visits no chain
    install(ea, "(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))");
    ((hm).goalScanChainMark) = ((hm).originals).count();
    ea.integrationProcessor.rescanGoalsAgainstNewChains(ea.body);
    ASSERT_FALSE(prepared(ea, "(in3[x,7,8,4])"));
    ASSERT_EQ(((hm).goalScanChainMark), ((hm).originals).count());

    const int32_t before = ((hm).originals).count();
    install(ea, "(>[1](in2[1,u_7,u_6])(in[1,u_5]))");
    ea.integrationProcessor.rescanGoalsAgainstNewChains(ea.body);
    ASSERT_TRUE(prepared(ea, "(in2[x,7,6])"));
    ASSERT_FALSE(prepared(ea, "(in3[x,7,8,4])"));
    ASSERT_TRUE(((hm).goalScanChainMark) > before
                && ((hm).goalScanChainMark) <= ((hm).originals).count());
}

// The owner-less sweep renumbers the surviving chains in order; the floor
// becomes the number of survivors among the old chains below it.
TEST(necessity_check, owner_less_sweep_remaps_the_floor) {
    gl::tests::ProverFixture ea("Peano");
    gl::HashMemory& hm = ((ea.body).overallHashMemory);
    const std::string r1 = "(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))";
    const std::string r2 = "(>[1](in2[1,u_7,u_6])(in[1,u_5]))";
    const std::string r3 = "(>[1](in2[1,u_6,u_7])(in[1,u_9]))";
    install(ea, r1);
    install(ea, r2);
    install(ea, r3);
    ASSERT_EQ(((hm).originals).count(), 3);

    gl::GlobalMemoryManager g;
    g.init(gl::StaticMemoryConfig{ 4 << 20, 1 << 18 });
    gl::LbArena sets(&g);
    gl::DirtyState d = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::BytesKeyStore> visited(&sets, &d);
    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);
    const auto removeRule = [&](const std::string& impl) {
        visited.resetToFresh();
        ASSERT_TRUE(ea.hashRuleInstaller.removeRuleFromHashMemory(ea.body, gl::JoinRuleStore::kPoolAll,
            gl::StrSpan(impl), sp("main"), visited));
        gl::HashRuleInstaller::finishRuleRemovals(ea.body, gArena);
    };

    // Chains 1 and 2 were visited by every goal; chain 1 leaves: the old
    // chain 2 becomes chain 1, the only survivor below the floor.
    ((hm).goalScanChainMark) = 2;
    removeRule(r1);
    ASSERT_EQ(((hm).originals).count(), 2);
    ASSERT_EQ(((hm).goalScanChainMark), 1);

    // A chain above the floor leaves: the floor keeps its survivor.
    removeRule(r3);
    ASSERT_EQ(((hm).originals).count(), 1);
    ASSERT_EQ(((hm).goalScanChainMark), 1);

    // Teardown clears the floor with the chains.
    hm.clear();
    ASSERT_EQ(((hm).goalScanChainMark), 0);
}


TEST(necessity_check, open_goal_prepares_single_projection_witness) {
    gl::tests::ProverFixture ea("Peano");
    deposit(ea, "(in[x,11])", 2);
    install(ea, "(>[1,2](in2[1,2,u_9])(in[1,u_11]))");
    ea.integrationProcessor.rescanGoalsAgainstNewChains(ea.body);
    ASSERT_TRUE(prepared(ea, "(in2[x,marker,9])"));
    ASSERT_FALSE(prepared(ea, "(in2[x,2,9])"));
    const auto key = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(in2[x,marker,9])", "main");
    ASSERT_TRUE(ea.body.overallHashMemory.admissionMap.lookup(key) != 0);
    const auto integrationKey = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(in2[u_x,marker,u_9])", "main");
    ASSERT_EQ(ea.body.overallHashMemory.admissionMapIntegration.lookup(integrationKey), 0);
    ASSERT_FALSE(known(ea, "(in[x,11])"));
}

TEST(necessity_check, projection_witness_preserves_equal_spelled_fixed_argument) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1,2](in3[1,2,u_2,u_4])(in[1,u_5]))");
    deposit(ea, "(in[x,5])", 2);
    ASSERT_TRUE(prepared(ea, "(in3[x,marker,2,4])"));
    ASSERT_FALSE(prepared(ea, "(in3[x,marker,marker,4])"));
    const auto key = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(in3[x,marker,2,4])", "main");
    ASSERT_TRUE(ea.body.overallHashMemory.admissionMap.lookup(key) != 0);
}

// Without a registered goal the projection does not apply, and the premise's
// unfixed bound `2` keeps it from being prepared as the block's `2`.
TEST(necessity_check, projection_witness_requires_a_registered_goal) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1,2](in2[1,2,u_9])(in[1,u_11]))");
    ea.integrationProcessor.checkNecessityForEquality(sp("(in[x,11])"), ea.body, sp("main"), 1, 1);
    ASSERT_FALSE(prepared(ea, "(in2[x,marker,9])"));
    ASSERT_FALSE(prepared(ea, "(in2[x,2,9])"));
}

// Two missing arguments are no projection, and the premise holding them is
// not prepared with the block's `2` and `3` in their places.
TEST(necessity_check, projection_witness_does_not_expand_multiple_missing_arguments) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1,2,3](in3[1,2,3,u_4])(in[1,u_5]))");
    deposit(ea, "(in[x,5])", 2);
    ASSERT_FALSE(prepared(ea, "(in3[x,marker,marker,4])"));
    ASSERT_FALSE(prepared(ea, "(in3[x,2,3,4])"));
}

// A premise that still holds a bound variable after the replacement is
// neither prepared nor counted for a copy, while the chain's determined
// premise is prepared: the bound `2` would otherwise be read as the block's
// `2`, and its premise would demand the copy of 9.
TEST(necessity_check, premise_with_an_unfixed_bound_variable_is_neither_prepared_nor_copied) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1,2](in3[1,u_7,u_8,u_4])(>[](in2[2,1,u_9])(in[1,u_5])))");
    ea.integrationProcessor.checkNecessityForEquality(sp("(in[9,5])"), ea.body, sp("main"), 1, 1);
    ASSERT_TRUE(prepared(ea, "(in3[9,7,8,4])"));
    ASSERT_FALSE(prepared(ea, "(in2[2,9,9])"));
    ASSERT_FALSE(known(ea, "(=[9,9_copy])"));
}

// The same premise with its variable fixed by the head is prepared and demands
// the copy: only the unfixed bound variable withholds it.
TEST(necessity_check, premise_determined_by_the_head_is_prepared_and_copied) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1](in3[1,u_7,u_8,u_4])(>[](in2[u_2,1,u_9])(in[1,u_5])))");
    ea.integrationProcessor.checkNecessityForEquality(sp("(in[9,5])"), ea.body, sp("main"), 1, 1);
    ASSERT_TRUE(prepared(ea, "(in3[9,7,8,4])"));
    ASSERT_TRUE(prepared(ea, "(in2[2,9,9])"));
    ASSERT_TRUE(known(ea, "(=[9,9_copy])"));
}

// A premise that reads `!(=[Y,Y])` after the replacement can never hold: it
// demands no copy, while the chain's other premise is still prepared
// (D-535).
TEST(necessity_check, negated_reflexive_equality_premise_demands_no_copy) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1](in3[1,u_7,u_8,u_4])(>[]!(=[1,u_9])(in[1,u_5])))");
    ea.integrationProcessor.checkNecessityForEquality(sp("(in[9,5])"), ea.body, sp("main"), 1, 1);
    ASSERT_TRUE(prepared(ea, "(in3[9,7,8,4])"));
    ASSERT_FALSE(known(ea, "(=[9,9_copy])"));
    ASSERT_FALSE(known(ea, "(=[9_copy,9])"));
}

// The positive form `(=[Y,Y])` still demands its copy: the copy is the only
// way the premise can fire, since GL stores no `(=[Y,Y])`.
TEST(necessity_check, positive_reflexive_equality_premise_still_demands_its_copy) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1](in3[1,u_7,u_8,u_4])(>[](=[1,u_9])(in[1,u_5])))");
    ea.integrationProcessor.checkNecessityForEquality(sp("(in[9,5])"), ea.body, sp("main"), 1, 1);
    ASSERT_TRUE(prepared(ea, "(in3[9,7,8,4])"));
    ASSERT_TRUE(known(ea, "(=[9,9_copy])"));
}

// A goal below main gets its copy in its own scope, not at main.
TEST(necessity_check, copy_is_written_at_the_goal_scope) {
    gl::tests::ProverFixture ea("Peano");
    const auto scope = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, "left");
    const std::string scopeName = ea.body.nameMap.decode(scope);
    install(ea, "(>[1](in3[1,u_7,u_8,u_4])(>[](in2[u_2,1,u_9])(in[1,u_5])))");
    ea.integrationProcessor.checkNecessityForEquality(sp("(in[9,5])"), ea.body,
        gl::StrSpan(scopeName), 1, 1);
    ASSERT_TRUE(knownAt(ea, "(=[9,9_copy])", scopeName));
    ASSERT_FALSE(known(ea, "(=[9,9_copy])"));
}

// A goal argument that already has an alias in an equivalence class at the
// goal's scope needs no copy (without the alias the same call copies it,
// `premise_determined_by_the_head_is_prepared_and_copied`).
TEST(necessity_check, goal_argument_with_a_visible_alias_gets_no_copy) {
    gl::tests::ProverFixture ea("Peano");
    deposit(ea, "(=[9,15])", 0);
    install(ea, "(>[1](in3[1,u_7,u_8,u_4])(>[](in2[u_2,1,u_9])(in[1,u_5])))");
    ea.integrationProcessor.checkNecessityForEquality(sp("(in[9,5])"), ea.body, sp("main"), 1, 1);
    ASSERT_FALSE(known(ea, "(=[9,9_copy])"));
    ASSERT_FALSE(known(ea, "(=[9_copy,9])"));
}

TEST(necessity_check, projection_witness_does_not_expand_multiple_premises) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1,2](in2[1,2,u_9])(>[](in[2,u_1])(in[1,u_11])))");
    deposit(ea, "(in[x,11])", 2);
    ASSERT_FALSE(prepared(ea, "(in2[x,marker,9])"));
}

TEST(necessity_check, projection_witness_requires_an_owner_visible_at_the_goal_scope) {
    for (bool sibling : {false, true}) {
        gl::tests::ProverFixture ea("Peano");
        const auto main = ea.body.nameMap.encode("main");
        const auto goalScope = ea.body.nameMap.encodePush(main, "hypo_(goal[x])");
        const auto siblingScope = ea.body.nameMap.encodePush(main, "hypo_(other[x])");
        const std::string goalName = ea.body.nameMap.decode(goalScope);
        const std::string ownerName = sibling ? ea.body.nameMap.decode(siblingScope) : "main";
        install(ea, "(>[1,2](in2[1,2,u_9])(in[1,u_11]))", ownerName.c_str());
        const auto goal = gl::encodeExpression(sp("(in[x,11])"), gl::StrSpan(goalName), ea.body.nameMap);
        ea.body.intToBeProved.assignSet(gl::packStatementKey(goal.originalId, goalScope), nullptr, 0);
        ea.integrationProcessor.checkNecessityForEquality(sp("(in[x,11])"), ea.body, gl::StrSpan(goalName), 1, 1);
        const auto key = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
            "(in2[x,marker,9])", goalName);
        ASSERT_EQ(ea.body.integrationPreparedMarker.contains(key), !sibling);
        ASSERT_EQ(ea.body.overallHashMemory.admissionMap.lookup(key) != 0, !sibling);
    }
}

TEST(necessity_check, projection_witness_queues_ordinary_replay_for_parked_sources) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1,2](in2[1,2,u_9])(in[1,u_11]))");
    ea.body.lbMemory.canonicalUses.deferWakes = true;
    deposit(ea, "(in[x,11])", 2);
    const auto key = gl::mintTemplateKey(ea.body.templateInterner, ea.body.nameMap,
        "(in2[x,marker,9])", "main");
    const auto* wake = ea.body.lbMemory.canonicalUses.wakeKinds.find(key);
    ASSERT_TRUE(wake != nullptr);
    ASSERT_TRUE((*wake & 1) != 0);
    ea.body.lbMemory.canonicalUses.deferWakes = false;
}

// headMatchPossible: only an operator with a config and a (1) slot among its
// first argN slots can match a rule head under CNFE's head match.
TEST(necessity_check, head_match_possible_needs_a_config_with_a_numeral_slot) {
    gl::tests::ProverFixture ea("Peano");
    ASSERT_TRUE(ea.integrationProcessor.headMatchPossible(sp("in"), 2));
    ASSERT_FALSE(ea.integrationProcessor.headMatchPossible(sp("in"), 0));
    ASSERT_FALSE(ea.integrationProcessor.headMatchPossible(sp("noSuchOperatorAnywhere"), 2));
}

// maskedKeyOfChain: a head with one constant at a (1) slot is keyed with that
// slot masked and its sign; a constant outside a (1) slot leaves the chain out
// of the masked family.
TEST(necessity_check, masked_key_of_chain_masks_numeral_constants_only) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))");
    install(ea, "(>[1](in2[1,u_7,u_6])!(in[1,u_5]))");
    install(ea, "(>[1](in3[u_2,u_7,1,u_4])(in[u_2,1]))");
    ASSERT_EQ(ea.body.overallHashMemory.originals.count(), 3);
    char buf[gl::kMaxMaskedHeadKeyBytes];
    const gl::StrSpan k1 = ea.integrationProcessor.maskedKeyOfChain(ea.body, 1, buf,
        gl::kMaxMaskedHeadKeyBytes);
    ASSERT_EQ(std::string(k1.ptr, k1.len), std::string("in,\x01,u_5"));
    const gl::StrSpan k2 = ea.integrationProcessor.maskedKeyOfChain(ea.body, 2, buf,
        gl::kMaxMaskedHeadKeyBytes);
    ASSERT_EQ(std::string(k2.ptr, k2.len), std::string("!in,\x01,u_5"));
    const gl::StrSpan k3 = ea.integrationProcessor.maskedKeyOfChain(ea.body, 3, buf,
        gl::kMaxMaskedHeadKeyBytes);
    ASSERT_EQ(k3.len, 0);
}

// collectHeadMatchChains: the chains whose head matches the input with the
// input's sign, ascending, restricted to [firstChainId, lastChainId].
TEST(necessity_check, collect_head_match_chains_respects_sign_and_bounds) {
    gl::tests::ProverFixture ea("Peano");
    install(ea, "(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))");
    install(ea, "(>[1](in2[1,u_7,u_6])!(in[1,u_5]))");
    install(ea, "(>[1](in2[u_7,1,u_6])(in[1,u_5]))");
    ea.integrationProcessor.ensureOriginalsHeadIndexBuilt(ea.body);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(
        gl::genScratchArenas().slotCount() - 1);
    const auto collect = [&](const char* input, int32_t first, int32_t last) {
        const gl::ArenaOffset mark = arena.cursor();
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<int32_t> ids(&arena, &dirty);
        const int32_t n = ea.integrationProcessor.collectHeadMatchChains(sp(input), ea.body,
            first, last, arena, ids);
        std::vector<int32_t> out;
        for (int32_t i = 0; i < static_cast<int32_t>(ids.size()); ++i) out.push_back(ids[i]);
        ids.clear();
        arena.popTo(mark);
        ASSERT_EQ(static_cast<int32_t>(out.size()), n);
        return out;
    };
    ASSERT_EQ(collect("(in[u_x,u_5])", 1, 3), (std::vector<int32_t>{1, 3}));
    ASSERT_EQ(collect("(in[u_x,u_5])", 1, 2), (std::vector<int32_t>{1}));
    ASSERT_EQ(collect("(in[u_x,u_5])", 2, 3), (std::vector<int32_t>{3}));
    ASSERT_EQ(collect("!(in[u_x,u_5])", 1, 3), (std::vector<int32_t>{2}));
    ASSERT_TRUE(collect("(in[u_x,u_6])", 1, 3).empty());
}

// headMatchConstantSlots: the constants of a matched head, one or two.
TEST(necessity_check, head_match_constant_slots_locates_the_constants) {
    gl::tests::ProverFixture ea("Peano");
    int32_t slots[2] = { 7, 7 };
    const gl::StrSpan oneArgs[] = { sp("u_x"), sp("u_5") };
    ASSERT_EQ(ea.integrationProcessor.headMatchConstantSlots(sp("(in[1,u_5])"), sp("in"),
        false, oneArgs, 2, slots), 1);
    ASSERT_EQ(slots[0], 0);
    ASSERT_EQ(slots[1], -1);
    const gl::StrSpan twoArgs[] = { sp("u_a"), sp("u_b"), sp("u_6") };
    ASSERT_EQ(ea.integrationProcessor.headMatchConstantSlots(sp("(in2[1,2,u_6])"), sp("in2"),
        false, twoArgs, 3, slots), 2);
    ASSERT_EQ(slots[0], 0);
    ASSERT_EQ(slots[1], 1);
}

// chainOwnerVisibleAtGoalScope and checkNecessityForEquality skip rule chains
// owned only in a sibling, descendant, or filtered/wiped scope, while seeing
// ancestor/self owners, theorem-store owners, and _if_ owners visible through
// a negated contradiction scope (D-1005).
TEST(necessity_check, cnfe_skips_rule_owned_in_sibling_or_descendant_or_closed_scope) {
    gl::tests::ProverFixture ea("Peano");
    const auto mainId = gl::NameMap::MAIN_ID;
    const auto s1 = ea.body.nameMap.encodePush(mainId, "hypo_(in[x,6])");
    const auto s2 = ea.body.nameMap.encodePush(mainId, "hypo_(in[x,7])");
    const auto childOfS2 = ea.body.nameMap.encodePush(s2, "orint_(or0[1,2,3,4])_((in[x,8]))");
    const auto filteredAnc = ea.body.nameMap.encodePush(mainId, "hypo_(in[x,9])");
    const auto goalUnderFiltered = ea.body.nameMap.encodePush(filteredAnc, "orint_(or0[1,2,3,5])_((in[x,10]))");
    const auto ifScope = ea.body.nameMap.encodePush(mainId, "if_(in[x,11])(in[x,12])");
    const auto negContra = ea.body.nameMap.encodePush(mainId, "contradiction_!(in[x,13])");
    const std::string s1Name = ea.body.nameMap.decode(s1);
    const std::string s2Name = ea.body.nameMap.decode(s2);
    const std::string childName = ea.body.nameMap.decode(childOfS2);
    const std::string ifName = ea.body.nameMap.decode(ifScope);
    const std::string contraName = ea.body.nameMap.decode(negContra);

    // Chain 1: owned only in sibling S1 (copy-triggering premise on constant 1 -> slot u_9).
    const std::string ruleSibling = "(>[1](in3[1,u_9,u_8,u_4])(in[1,u_5]))";
    // Chain 2: owned only in strict descendant childOfS2 of S2.
    const std::string ruleDescendant = "(>[1](in2[1,u_7,u_6])(in[1,u_5]))";
    // Chain 3: owned in filteredAnc (then marked filtered) and tested at a second chain in wiped scope.
    const std::string ruleFiltered = "(>[1](in[1,u_8])(in[1,u_5]))";
    // Chain 4: owned in _if_ scope, visible from negContra via contradictionViewSees.
    const std::string ruleIf = "(>[1](in[1,u_11])(in[1,u_14]))";
    // Chain 5: owned at main (visible everywhere).
    const std::string ruleMain = "(>[1](in[1,u_12])(in[1,u_15]))";

    install(ea, ruleSibling, s1Name.c_str());
    install(ea, ruleDescendant, childName.c_str());
    install(ea, ruleFiltered, ea.body.nameMap.decode(filteredAnc).c_str());
    install(ea, ruleIf, ifName.c_str());
    install(ea, ruleMain, "main");
    ea.body.intValidityNamesToFilter.mint(filteredAnc);

    // Direct chainOwnerVisibleAtGoalScope assertions (positive + negative + fromStore).
    ASSERT_FALSE(ea.integrationProcessor.chainOwnerVisibleAtGoalScope(ea.body, ea.body, 1, s2, false));
    ASSERT_TRUE(ea.integrationProcessor.chainOwnerVisibleAtGoalScope(ea.body, ea.body, 1, s1, false));
    ASSERT_FALSE(ea.integrationProcessor.chainOwnerVisibleAtGoalScope(ea.body, ea.body, 2, s2, false));
    ASSERT_FALSE(ea.integrationProcessor.chainOwnerVisibleAtGoalScope(ea.body, ea.body, 3, goalUnderFiltered, false));
    ASSERT_FALSE(ea.integrationProcessor.chainOwnerVisibleAtGoalScope(ea.body, ea.body, 4, s2, false));
    ASSERT_TRUE(ea.integrationProcessor.chainOwnerVisibleAtGoalScope(ea.body, ea.body, 4, negContra, false));
    ASSERT_TRUE(ea.integrationProcessor.chainOwnerVisibleAtGoalScope(ea.body, ea.body, 5, s2, false));
    ASSERT_TRUE(ea.integrationProcessor.chainOwnerVisibleAtGoalScope(ea.body, ea.body, 5, s2, true));

    // Also verify pendingWipeScopes suppresses an otherwise ancestor owner.
    ea.body.pendingWipeScopes.mint(ifScope);
    ASSERT_FALSE(ea.integrationProcessor.chainOwnerVisibleAtGoalScope(ea.body, ea.body, 4, negContra, false));

    // CNFE for goal (in[9,5]) at S2 prepares neither ruleSibling nor ruleDescendant,
    // and deposits no variable copy (= [9, 9_copy]) triggered by ruleSibling.
    ea.integrationProcessor.checkNecessityForEquality(sp("(in[9,5])"), ea.body, gl::StrSpan(s2Name), 1, 1);
    ASSERT_FALSE(preparedAt(ea, "(in3[9,9,8,4])", s2Name));
    ASSERT_FALSE(preparedAt(ea, "(in2[9,7,6])", s2Name));
    ASSERT_FALSE(knownAt(ea, "(=[9,9_copy])", s2Name));

    // At negContra (before _if_ was wiped? here _if_ is pendingWipeScopes so chain 4 stays skipped;
    // chain 5 at main prepares for goal (in[9,15]) at S2).
    ea.integrationProcessor.checkNecessityForEquality(sp("(in[9,15])"), ea.body, gl::StrSpan(s2Name), 1, 1);
    ASSERT_TRUE(preparedAt(ea, "(in[9,12])", s2Name));

    // Clear pendingWipeScopes on ifScope and confirm negContra now prepares chain 4 via contradictionViewSees.
    ea.body.pendingWipeScopes.resetToFresh();
    ea.integrationProcessor.checkNecessityForEquality(sp("(in[9,14])"), ea.body, gl::StrSpan(contraName), 1, 1);
    ASSERT_TRUE(preparedAt(ea, "(in[9,11])", contraName));
}

// A chain first installed at an invisible sibling scope S1 is skipped for an
// open goal at S2 and goalScanChainMark advances past it; when a staged
// install adds a main owner to that existing chain, closeRuleIndexStaging
// lowers goalScanChainMark and rescanGoalsAgainstNewChains prepares it at S2.
TEST(necessity_check, cnfe_rescan_revisits_existing_chain_when_newly_owned_at_visible_scope) {
    gl::tests::ProverFixture ea("Peano");
    const auto s1 = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, "hypo_(in[x,6])");
    const auto s2 = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, "hypo_(in[x,7])");
    const std::string s1Name = ea.body.nameMap.decode(s1);
    const std::string s2Name = ea.body.nameMap.decode(s2);

    const std::string rule = "(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))";
    install(ea, rule, s1Name.c_str());
    ASSERT_EQ(ea.body.overallHashMemory.originals.count(), 1);

    const auto goal = gl::encodeExpression(sp("(in[9,5])"), gl::StrSpan(s2Name), ea.body.nameMap);
    ea.body.intToBeProved.assignSet(gl::packStatementKey(goal.originalId, s2), nullptr, 0);
    ea.integrationProcessor.rescanGoalsAgainstNewChains(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.goalScanChainMark, 1);
    ASSERT_FALSE(preparedAt(ea, "(in3[9,7,8,4])", s2Name));

    // Stage the same chain at main: closeRuleIndexStaging lowers goalScanChainMark
    // from 1 to 0, and rescanGoalsAgainstNewChains now prepares (in3[9,7,8,4]) at S2.
    ++ea.body.ruleStagingArmDepth;
    install(ea, rule, "main");
    --ea.body.ruleStagingArmDepth;
    gl::HashRuleIndex::closeRuleIndexStaging(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.originals.count(), 1);
    ASSERT_EQ(ea.body.overallHashMemory.goalScanChainMark, 0);

    ea.integrationProcessor.rescanGoalsAgainstNewChains(ea.body);
    ASSERT_TRUE(preparedAt(ea, "(in3[9,7,8,4])", s2Name));
    ASSERT_EQ(ea.body.overallHashMemory.goalScanChainMark, 1);
}

// When an existing chain already has a main owner, or receives a second staged
// rule at the same non-main scope without gaining a new scope,
// closeRuleIndexStaging does not lower goalScanChainMark.
TEST(necessity_check, flush_does_not_lower_goal_scan_mark_when_chain_already_owned_at_main) {
    gl::tests::ProverFixture ea("Peano");
    const auto s1 = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, "hypo_(in[x,6])");
    const std::string s1Name = ea.body.nameMap.decode(s1);
    const std::string rule = "(>[1](in3[1,u_7,u_8,u_4])(in[1,u_5]))";
    const std::string ruleNonMain = "(>[1](in2[1,u_7,u_6])(in[1,u_5]))";

    install(ea, rule, "main");
    install(ea, ruleNonMain, s1Name.c_str());
    ASSERT_EQ(ea.body.overallHashMemory.originals.count(), 2);
    ea.body.overallHashMemory.goalScanChainMark = 2;

    ++ea.body.ruleStagingArmDepth;
    install(ea, rule, s1Name.c_str());
    install(ea, ruleNonMain, s1Name.c_str());
    --ea.body.ruleStagingArmDepth;
    gl::HashRuleIndex::closeRuleIndexStaging(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.goalScanChainMark, 2);
}

// When a preparation triggered during `rescanGoalsAgainstNewChains` adds a
// visible owner scope (`main`) to an existing non-`main` chain at or below
// `chainsAtStart`, the pre-loop floor advance + retry ensures the lowered
// `goalScanChainMark` is neither missed (`existingIdCap`) nor clobbered at exit,
// so open goals immediately revisit and prepare the newly visible chain (I-272).
TEST(necessity_check, cnfe_rescan_revisits_existing_chain_when_mid_rescan_preparation_adds_visible_owner) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    ea.body.startIntPi = 0;

    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    compiled.emplace("testMidImpl", gl::LogicalEntity(
        "implication", { "(in3[1,u_1,u_2,u_3])", "(in[1,u_4])" },
        "(testMidImpl[u_1,u_2,u_3,u_4])", 4));
    gl::LogicalEntity andEnt(
        "and", { "(testMidImpl[u_1,u_2,u_3,u_4])" }, "(testMidAnd[u_1,u_2,u_3,u_4])", 4);
    andEnt.integrationImplications = {
        { "(testMidImpl[u_1,u_2,u_3,u_4])", gl::IntegrationRuleKind::OneLevel, -1 }
    };
    compiled.emplace("testMidAnd", std::move(andEnt));
    gl::CompiledDefinitionFixture::sync(ea.definitions);

    const auto s1 = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, "hypo_(in[x,6])");
    const auto s2 = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, "hypo_(in[x,7])");
    const std::string s1Name = ea.body.nameMap.decode(s1);
    const std::string s2Name = ea.body.nameMap.decode(s2);

    // Chain 1: owned initially ONLY at invisible sibling s1, matching the exact
    // expanded placeholder `pi_lev_0_0` produced by `expandIntegrationCompactScratch`.
    const std::string ruleSibling =
        "(>[pi_lev_0_0](in3[pi_lev_0_0,u_7,u_8,u_4])(in[pi_lev_0_0,u_5]))";
    install(ea, ruleSibling, s1Name.c_str());
    // Chain 2: main-owned rule whose premise prepares `(testMidAnd[7,8,4,5])`,
    // installing `(testMidImpl[u_7,u_8,u_4,u_5])` = Chain 1 at `main` mid-rescan.
    const std::string ruleTrigger = "(>[1](testMidAnd[u_7,u_8,u_4,u_5])(in[1,u_6]))";
    install(ea, ruleTrigger, "main");
    ASSERT_EQ(ea.body.overallHashMemory.originals.count(), 2);

    // Register `(in[9,5])` at s2 (sorts before `(in[9,6])` in sortToBeProvedKeys)
    // and `(in[9,6])` at `main`, with goalScanChainMark = 0.
    const auto goalS2 = gl::encodeExpression(sp("(in[9,5])"), gl::StrSpan(s2Name), ea.body.nameMap);
    const auto goalMain = gl::encodeExpression(sp("(in[9,6])"), sp("main"), ea.body.nameMap);
    ea.body.intToBeProved.assignSet(gl::packStatementKey(goalS2.originalId, s2), nullptr, 0);
    ea.body.intToBeProved.assignSet(
        gl::packStatementKey(goalMain.originalId, gl::NameMap::MAIN_ID), nullptr, 0);
    ASSERT_EQ(ea.body.overallHashMemory.goalScanChainMark, 0);

    ea.integrationProcessor.rescanGoalsAgainstNewChains(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.originals.count(), 2);
    ASSERT_TRUE(preparedAt(ea, "(in3[9,7,8,4])", s2Name));
    ASSERT_EQ(ea.body.overallHashMemory.goalScanChainMark, 2);
}

// Phase 3 post-staging goal rescan (`SP_RESCAN_GOALS_OWNER_GAIN`) runs while
// `replayMailDuringAbsorb == &internalMailOut` (`nextIterationInternalMail`),
// BEFORE `internalMailIn.clear()` (`SP_CLEAR_INTERNAL_MAIL`), so a queued source
// replay rides `nextIterationInternalMail` safely and survives the clear while
// keeping its `existenceReplays` pending receipt intact.
TEST(necessity_check, phase3_owner_gain_rescan_preserves_queued_source_replay) {
    gl::tests::ProverFixture ea("Peano");
    ea.parameters.trackHistory = false;
    ea.body.isActive = true;
    ea.body.level = 0;
    ea.body.startIntPi = 0;

    const auto s1 = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, "hypo_(in[x,6])");
    const auto s2 = ea.body.nameMap.encodePush(gl::NameMap::MAIN_ID, "hypo_(in[x,7])");
    const std::string s1Name = ea.body.nameMap.decode(s1);
    const std::string s2Name = ea.body.nameMap.decode(s2);

    const std::string rule = "(>[1,2](in2[1,2,u_9])(in[1,u_11]))";
    const std::string compactRule = ea.structuralCompiler.compileImplicationToCompact(rule);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    ea.orRuleCompiler.preMintReducedOrs();
    install(ea, rule, s1Name.c_str());
    ASSERT_EQ(ea.body.overallHashMemory.originals.count(), 1);

    const auto goal = gl::encodeExpression(sp("(in[9,11])"), gl::StrSpan(s2Name), ea.body.nameMap);
    ea.body.intToBeProved.assignSet(gl::packStatementKey(goal.originalId, s2), nullptr, 0);
    ea.integrationProcessor.rescanGoalsAgainstNewChains(ea.body);
    ASSERT_EQ(ea.body.overallHashMemory.goalScanChainMark, 1);
    ASSERT_FALSE(preparedAt(ea, "(in2[9,marker,9])", s2Name));

    ea.canonicalizer.initializeCanonicalScope(ea.body, s2);
    const int levels[1] = { 0 };
    const char* const parkedSource = "(existence96[1,9,9,9])";
    ea.rejectedSources.updateRejectedMap(
        sp("(in2[9,marker,9])"), sp(parkedSource),
        0, 1, levels, 1,
        ea.body.overallHashMemory, ea.body, gl::StrSpan(s2Name),
        nullptr, 0, 0);

    gl::insertInternalStatement(
        ea.body.sameIterationInternalMail, ea.body.nameMap,
        gl::StrSpan(compactRule), sp("main"), levels, 1);

    // Exact Phase 3 orientation: internalMailIn = sameIterationInternalMail,
    // internalMailOut = nextIterationInternalMail.
    ea.logicBlockOperations.standardProcessing(
        ea.body, nullptr, ea.body.sameIterationInternalMail, ea.body.nextIterationInternalMail, 0);

    const gl::NameId sourceId = ea.body.nameMap.lookup(sp(parkedSource));
    ASSERT_NE(sourceId, 0);
    const int64_t receiptKey = gl::packOriginKey(sourceId, s2);
    const int32_t* receipt = ea.body.existenceReplays.find(receiptKey);
    ASSERT_TRUE(receipt != nullptr);
    ASSERT_NE(*receipt & 12, 0);
    ASSERT_EQ(ea.body.pendingIntegrationDepth(receiptKey), 0);
    ea.body.lowerPendingIntegrationDepth(receiptKey, 0);
    ASSERT_EQ(ea.body.pendingIntegrationDepth(receiptKey), 0);
    ASSERT_FALSE(ea.body.nextIterationInternalMail.empty());
    ASSERT_TRUE(ea.body.sameIterationInternalMail.empty());
}
