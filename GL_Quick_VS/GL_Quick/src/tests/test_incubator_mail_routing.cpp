/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Tests for the incubator mail topology
///        (D-332): the shared anchor-LB
///        predicate `isAnchorLb`, the mail-ancestor collection
///        `collectMailAncestors` (whole chain outside incubator mode, stops at
///        the anchor LB inside it), `incubatorAnchorLb`, and the routing of a
///        `broadcastTheorems` batch through the root's log (anchor LB only)
///        versus the anchor LB's log (anchor LB and every LB below it), a
///        discharged store's log-only delivery (no inbox, no wake), and
///        the anchor LB's history relay (`relaysAbsorbedHistory`: the origin
///        rows of an absorbed root batch reach the anchor's `mailOut`, the
///        statements do not).

#include "../memory.hpp"
#include <cstddef>
#include <fstream>
#include <utility>
#include "test_harness.hpp"
#include "compiled_definition_fixture.hpp"
#include "isolated_test_directory.hpp"
#include "prover_fixture.hpp"
#include "theorem_publisher_fixture.hpp"

#include "../prover.hpp"

namespace {
    const char* kConj =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(=[7,8])))";
    const char* kThm2 =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(in[8,1])))";

    // Shape-routing fixtures (AnchorPeano[1,2,3,4,5,6]: the slot values 1..6
    // are the anchor's digits for the equality-head rule).
    const char* kSingle =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(in[2,1]))";
    const char* kEvalFact =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in2[2,7,3])(=[7,6])))";
    const char* kEvalFactMirror =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in2[2,7,3])(=[6,7])))";
    const char* kNestedHead =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in2[2,7,3])(in[7,1])))";
    // The equality's other side must be an anchor slot value; an inner-bound
    // variable is not one (any anchor slot counts -- the function-symbol
    // slots are never equated, so the slot values an equality can mention
    // are the digits).
    const char* kNonDigit =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[2,7,3])(=[7,8])))";
    // A loaded theorem of an earlier incubator batch keeps that batch's anchor
    // (bridged in-run by `current anchor -> previous anchor`); AnchorGauss is
    // not a core expression of the Peano configuration.
    const char* kForeignAnchorFact =
        "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])(>[9](in2[2,9,3])(=[9,6])))";
    const char* kForeignAnchorFree =
        "(>[1,2,3,4,5,6,7,8](AnchorGauss[1,2,3,4,5,6,7,8])(>[9,10](in2[2,9,3])(=[9,10])))";
    const char* kThreePremises =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(>[](in[7,1])(in[8,1]))))";
    const char* kAnchorBridge =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(AnchorPeano[1,2,3,4,5,6]))";
    const char* kNegativeAnchorHead =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])!(AnchorPeano[1,2,3,4,5,6]))";

    // The premise-LB chain: root -> (AnchorPeano[...], level 0) -> (in2[7,8,3],
    // level 1). Registered outside incubator mode so the grid shape is the
    // plain one; the tests flip `incubator_mode` afterwards.
    void registerChain(gl::tests::ProverFixture& ea) {
        ea.parameters.incubator_mode = false;
        ea.parameters.try_contradiction = false;
        ea.parameters.try_contradiction_negated_head = false;
        ea.parameters.compressor_mode = false;
        ea.proofGridBuilder.addTheoremToMemory(std::string(kConj), ea.body, 0, false,
                              ea.globalDependencies);
    }

    gl::Memory* anchorOf(gl::tests::ProverFixture& ea) {
        gl::Memory* anchorLB = ea.simpleMapStore.findChild(
            &ea.body, "(AnchorPeano[1,2,3,4,5,6])");
        ASSERT_TRUE(anchorLB != nullptr);
        return anchorLB;
    }

    gl::Memory* innerOf(gl::tests::ProverFixture& ea) {
        gl::Memory* innerLB =
            ea.simpleMapStore.findChild(anchorOf(ea), "(in2[7,8,3])");
        ASSERT_TRUE(innerLB != nullptr);
        return innerLB;
    }

    // Registers the three chain LBs with the analyzer's MailLog exactly as
    // buildGrid does (collectMailAncestors -> registerLb).
    void registerMailEdges(gl::tests::ProverFixture& ea) {
        std::vector<const gl::Memory*> ancestors;
        gl::Memory* chain[3] = { &ea.body, anchorOf(ea), innerOf(ea) };
        for (gl::Memory* lb : chain) {
            ea.blockMailProcessor.collectMailAncestors(lb, ancestors);
            ea.mailLog.registerLb(lb, ancestors);
        }
    }
}

TEST(incubator_mail_routing, is_anchor_lb_classifies_root_anchor_inner) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    ASSERT_FALSE(ea.blockIdentity.isAnchorLb(ea.body));
    ASSERT_TRUE(ea.blockIdentity.isAnchorLb(*anchorOf(ea)));
    ASSERT_FALSE(ea.blockIdentity.isAnchorLb(*innerOf(ea)));
}

TEST(incubator_mail_routing, mail_ancestors_whole_chain_outside_incubator_mode) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    gl::Memory* anchorLB = anchorOf(ea);
    gl::Memory* innerLB = innerOf(ea);
    std::vector<const gl::Memory*> out;

    ea.blockMailProcessor.collectMailAncestors(innerLB, out);
    ASSERT_EQ(out.size(), static_cast<std::size_t>(2));
    ASSERT_TRUE(out[0] == anchorLB);
    ASSERT_TRUE(out[1] == &ea.body);

    ea.blockMailProcessor.collectMailAncestors(anchorLB, out);
    ASSERT_EQ(out.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(out[0] == &ea.body);

    ea.blockMailProcessor.collectMailAncestors(&ea.body, out);
    ASSERT_TRUE(out.empty());
}

TEST(incubator_mail_routing, mail_ancestors_stop_at_anchor_in_incubator_mode) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    ea.parameters.incubator_mode = true;
    gl::Memory* anchorLB = anchorOf(ea);
    gl::Memory* innerLB = innerOf(ea);
    std::vector<const gl::Memory*> out;

    // Below the anchor: the anchor LB only, never the root sentinel.
    ea.blockMailProcessor.collectMailAncestors(innerLB, out);
    ASSERT_EQ(out.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(out[0] == anchorLB);

    // The anchor LB keeps its root edge; the root has none.
    ea.blockMailProcessor.collectMailAncestors(anchorLB, out);
    ASSERT_EQ(out.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(out[0] == &ea.body);

    ea.blockMailProcessor.collectMailAncestors(&ea.body, out);
    ASSERT_TRUE(out.empty());
}

TEST(incubator_mail_routing, incubator_anchor_lb_is_the_root_anchor_child) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    ea.parameters.incubator_mode = true;
    ASSERT_TRUE(ea.blockMailProcessor.incubatorAnchorLb() == anchorOf(ea));
}

TEST(incubator_mail_routing, root_log_reaches_only_the_anchor_lb_in_incubator_mode) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    ea.parameters.incubator_mode = true;
    registerMailEdges(ea);
    gl::Memory* anchorLB = anchorOf(ea);
    gl::Memory* innerLB = innerOf(ea);

    // A prior-batch theorem batch is stored in the root's log.
    ea.blockMailProcessor.broadcastTheorems({ std::string(kConj) }, "broadcast", ea.body, nullptr);
    ASSERT_TRUE(((ea.body).hasWork));

    // The root self-injects (it never pulls its own log).
    const gl::Mail rootIn = gl::routingMailInToHeap(((ea.body).mailIn));
    ASSERT_EQ(rootIn.statements.size(), static_cast<std::size_t>(1));

    // The anchor LB pulls the batch; the LB below it does not.
    gl::Mail anchorPulled;
    ea.mailLog.pull(anchorLB, anchorPulled);
    ASSERT_EQ(anchorPulled.statements.size(), static_cast<std::size_t>(1));

    gl::Mail innerPulled;
    ea.mailLog.pull(innerLB, innerPulled);
    ASSERT_TRUE(innerPulled.statements.empty());
}

TEST(incubator_mail_routing, anchor_log_reaches_the_anchor_lb_and_every_lb_below) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    ea.parameters.incubator_mode = true;
    registerMailEdges(ea);
    gl::Memory* anchorLB = anchorOf(ea);
    gl::Memory* innerLB = innerOf(ea);

    // The externals batch of an incubator batch is stored in the anchor LB's
    // log (the externals must reach every LB below the anchor).
    ea.blockMailProcessor.broadcastTheorems({ std::string(kThm2) }, "externally provided theorem",
                         *anchorLB, nullptr);
    ASSERT_TRUE(((*(anchorLB)).hasWork));

    // The anchor LB is self-injected ...
    const gl::Mail anchorIn = gl::routingMailInToHeap(((*(anchorLB)).mailIn));
    ASSERT_EQ(anchorIn.statements.size(), static_cast<std::size_t>(1));

    // ... the LB below it pulls the batch from the anchor's log ...
    gl::Mail innerPulled;
    ea.mailLog.pull(innerLB, innerPulled);
    ASSERT_EQ(innerPulled.statements.size(), static_cast<std::size_t>(1));

    // ... and the root's log carries nothing for the anchor LB to pull.
    gl::Mail anchorPulled;
    ea.mailLog.pull(anchorLB, anchorPulled);
    ASSERT_TRUE(anchorPulled.statements.empty());
}

// One Peano lemma, s(w2) + w4 = w1 + s(w4) in two premise orders: the order
// an earlier batch's conjecture registered, and the order an external list
// gives (the two spellings of run ij_ent2_01's IncubatorGauss1).
namespace {
    const char* kLemmaRegistered =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(>[10](in2[10,7,3])(>[11](in2[8,11,3])(in3[11,10,9,4])))))";
    const char* kLemmaExternal =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(>[10](in2[8,10,3])(>[11](in2[11,7,3])(in3[10,11,9,4])))))";
}

TEST(incubator_mail_routing, broadcast_returns_the_installed_spelling_of_each_theorem) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    registerMailEdges(ea);
    // A theorem whose compact is new installs its own spelling.
    const std::vector<std::string> installed = ea.blockMailProcessor.broadcastTheorems(
        { std::string(kThm2) }, "externally provided theorem", ea.body, nullptr);
    ASSERT_EQ(installed.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(installed[0], std::string(kThm2));
}

TEST(incubator_mail_routing, broadcast_returns_the_registry_spelling_of_a_reused_compact) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    registerMailEdges(ea);
    // The earlier batch's conjecture holds the lemma's registry entry ...
    const std::string registered = ea.structuralCompiler.compileImplicationToCompact(std::string(kLemmaRegistered));
    // ... so the external, the same lemma in another premise order, compiles
    // to that entry and installs the entry's rule: its installed spelling is
    // the registered order, not the given one.
    const std::vector<std::string> installed = ea.blockMailProcessor.broadcastTheorems(
        { std::string(kLemmaExternal) }, "externally provided theorem", ea.body, nullptr);
    ASSERT_EQ(installed.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(installed[0], ea.integrationRuleCompiler.expandIntegrationCompact(registered));
    ASSERT_EQ(installed[0], std::string(kLemmaRegistered));
    ASSERT_NE(installed[0], std::string(kLemmaExternal));
    ASSERT_EQ(ea.structuralCompiler.compileImplicationToCompact(std::string(kLemmaExternal)), registered);
}

// A proved theorem with an AND conclusion, as its batch writes it to
// theorems.txt: scratch conjecture 2 of the release 16 customer rehearsal
// (x + y = z and x·y = w imply y + x = z and y·x = w).
namespace {
    const char* kAndConclusion =
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8,9](in3[7,8,9,4])(>[10](in3[7,8,10,5])(&(in3[8,7,9,4])(in3[8,7,10,5])))))";
}

// The next batch installs such a theorem as the batch that proved it did: one
// rule whose head is the and compact `compileConjecture` gave, the compact of
// the proving batch reused, nothing minted.
TEST(incubator_mail_routing, broadcast_installs_an_and_conclusion_with_the_proving_batch_and_compact) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    registerMailEdges(ea);
    // The proving batch: the conjecture compiles whole, its proof is
    // broadcast as the compact of that compiled form.
    std::string proved = kAndConclusion;
    ea.structuralCompiler.compileConjecture(proved);
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> links;
    const std::string provedHead = ce::disintegrateImplication(proved, links, ea.definitions.configurations());
    ASSERT_EQ(ea.definitions.compiledEntity(gl::extractExpressionUniversalSpan(gl::StrSpan(provedHead)))->category,
              std::string("and"));
    const std::string compact = ea.structuralCompiler.compileImplicationToCompact(proved);
    const int nextAnd = ea.definitions.nextConjunction();
    const int nextImplication = ea.definitions.nextImplication();
    // The next batch loads the row as the file stores it.
    std::string loaded = kAndConclusion;
    ea.structuralCompiler.precompileStructuralOperators(loaded);
    const std::vector<std::string> installed = ea.blockMailProcessor.broadcastTheorems(
        { loaded }, "broadcast", ea.body, nullptr);
    ASSERT_EQ(installed.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(installed[0], ea.integrationRuleCompiler.expandIntegrationCompact(compact));
    links.clear();
    ASSERT_EQ(ce::disintegrateImplication(installed[0], links, ea.definitions.configurations()), provedHead);
    ASSERT_EQ(ea.definitions.nextConjunction(), nextAnd);
    ASSERT_EQ(ea.definitions.nextImplication(), nextImplication);
}

TEST(incubator_mail_routing, broadcast_of_no_theorem_installs_nothing) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    registerMailEdges(ea);
    ASSERT_TRUE(ea.blockMailProcessor.broadcastTheorems({}, "broadcast", ea.body, nullptr).empty());
}

TEST(incubator_mail_routing, root_log_reaches_every_lb_outside_incubator_mode) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    registerMailEdges(ea);
    gl::Memory* anchorLB = anchorOf(ea);
    gl::Memory* innerLB = innerOf(ea);

    ea.blockMailProcessor.broadcastTheorems({ std::string(kConj) }, "broadcast", ea.body, nullptr);

    gl::Mail anchorPulled;
    ea.mailLog.pull(anchorLB, anchorPulled);
    ASSERT_EQ(anchorPulled.statements.size(), static_cast<std::size_t>(1));

    gl::Mail innerPulled;
    ea.mailLog.pull(innerLB, innerPulled);
    ASSERT_EQ(innerPulled.statements.size(), static_cast<std::size_t>(1));
}

TEST(incubator_mail_routing, relays_absorbed_history_only_for_the_incubator_anchor) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    ASSERT_FALSE(ea.blockIdentity.relaysAbsorbedHistory(*anchorOf(ea)));
    ea.parameters.incubator_mode = true;
    ASSERT_TRUE(ea.blockIdentity.relaysAbsorbedHistory(*anchorOf(ea)));
    ASSERT_FALSE(ea.blockIdentity.relaysAbsorbedHistory(*innerOf(ea)));
    ASSERT_FALSE(ea.blockIdentity.relaysAbsorbedHistory(ea.body));
}

TEST(incubator_mail_routing, anchor_absorb_relays_root_history_rows_not_statements) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    ea.parameters.incubator_mode = true;
    ea.parameters.trackHistory = true;
    registerMailEdges(ea);
    gl::Memory* anchorLB = anchorOf(ea);

    // A root batch: one compact statement + its `compilation` origin row.
    ea.blockMailProcessor.broadcastTheorems({ std::string(kConj) }, "broadcast", ea.body, nullptr);
    ea.mailLog.pull(anchorLB, ((*(anchorLB)).mailIn));
    const gl::Mail pulled = gl::routingMailInToHeap(((*(anchorLB)).mailIn));
    ASSERT_EQ(pulled.statements.size(), static_cast<std::size_t>(1));
    ASSERT_FALSE(((pulled).exprOriginMap).empty());
    const gl::ExpressionWithValidity compact = pulled.statements.begin()->first;

    // The anchor LB's pre-burst absorb of its inbox.
    ea.logicBlockOperations.standardProcessing(*anchorLB, &((*(anchorLB)).mailIn),
                          ((*(anchorLB)).nextIterationInternalMail),
                          ((*(anchorLB)).sameIterationInternalMail), 0);

    // Its mailOut now carries the compact's history rows ...
    const gl::Mail out = gl::routingMailOutToHeap(((*(anchorLB)).mailOut),
                                                  ((*(anchorLB)).mailOutInterner));
    ASSERT_TRUE(((out).exprOriginMap).count(compact) == 1);
    bool hasCompilation = false;
    for (const auto& line : ((out).exprOriginMap).at(compact))
        if (line.first == "compilation") hasCompilation = true;
    ASSERT_TRUE(hasCompilation);
    // ... and not the compact statement itself (history only).
    ASSERT_TRUE(out.statements.count(std::make_pair(compact, std::set<int>())) == 0);
    for (const auto& st : out.statements)
        ASSERT_FALSE(st.first == compact);
}

TEST(incubator_mail_routing, anchor_only_rule_by_shape) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ASSERT_TRUE(ea.blockMailProcessor.anchorOnlyRule(kSingle));
    ASSERT_TRUE(ea.blockMailProcessor.anchorOnlyRule(kEvalFact));
    ASSERT_TRUE(ea.blockMailProcessor.anchorOnlyRule(kEvalFactMirror));
    ASSERT_FALSE(ea.blockMailProcessor.anchorOnlyRule(kNestedHead));
    ASSERT_FALSE(ea.blockMailProcessor.anchorOnlyRule(kNonDigit));
    ASSERT_FALSE(ea.blockMailProcessor.anchorOnlyRule(kThreePremises));
    ASSERT_FALSE(ea.blockMailProcessor.anchorOnlyRule(kConj));
    ASSERT_TRUE(ea.blockMailProcessor.anchorOnlyRule(kForeignAnchorFact));
    ASSERT_FALSE(ea.blockMailProcessor.anchorOnlyRule(kForeignAnchorFree));
    ASSERT_FALSE(ea.blockMailProcessor.anchorOnlyRule(kAnchorBridge));
    ASSERT_TRUE(ea.blockMailProcessor.anchorOnlyRule(kNegativeAnchorHead));
}

TEST(incubator_mail_routing, load_routing_splits_nested_theorems_by_shape) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    ea.parameters.incubator_mode = true;
    registerMailEdges(ea);
    gl::Memory* anchorLB = anchorOf(ea);
    gl::Memory* innerLB = innerOf(ea);

    // One anchor-only theorem and one nested theorem in one batch: the first
    // is stored in the root's log, the second in the anchor LB's log.
    ea.blockMailProcessor.broadcastTheorems({ std::string(kSingle), std::string(kNestedHead) },
                         "broadcast", ea.body, anchorLB);

    gl::Mail anchorPulled;
    ea.mailLog.pull(anchorLB, anchorPulled);
    ASSERT_EQ(anchorPulled.statements.size(), static_cast<std::size_t>(1));

    const gl::Mail anchorIn = gl::routingMailInToHeap(((*(anchorLB)).mailIn));
    ASSERT_EQ(anchorIn.statements.size(), static_cast<std::size_t>(1));

    gl::Mail innerPulled;
    ea.mailLog.pull(innerLB, innerPulled);
    ASSERT_EQ(innerPulled.statements.size(), static_cast<std::size_t>(1));
    ASSERT_FALSE(innerPulled.statements.begin()->first
                 == anchorPulled.statements.begin()->first);
}

TEST(incubator_mail_routing, discharged_stores_keep_the_log_batch_without_inbox_delivery) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    ea.parameters.incubator_mode = true;
    registerMailEdges(ea);
    gl::Memory* anchorLB = anchorOf(ea);
    gl::Memory* innerLB = innerOf(ea);

    // Warm-up closed every goal: the root and the anchor LB left the active
    // set and were discharged before the between-warm-up-and-main broadcast.
    ((ea.body).dischargedForever) = true;
    ((ea.body).hasWork) = false;
    ((*(anchorLB)).dischargedForever) = true;
    ((*(anchorLB)).hasWork) = false;

    ea.blockMailProcessor.broadcastTheorems({ std::string(kSingle), std::string(kNestedHead) },
                         "broadcast", ea.body, anchorLB);

    // Neither discharged store is self-injected or woken: it never runs
    // again, so nothing would drain its inbox.
    ASSERT_TRUE(((ea.body).mailIn).empty());
    ASSERT_FALSE(((ea.body).hasWork));
    ASSERT_TRUE(((*(anchorLB)).mailIn).empty());
    ASSERT_FALSE(((*(anchorLB)).hasWork));

    // Both logs still carry their batch for the LBs below them.
    gl::Mail anchorPulled;
    ea.mailLog.pull(anchorLB, anchorPulled);
    ASSERT_EQ(anchorPulled.statements.size(), static_cast<std::size_t>(1));
    gl::Mail innerPulled;
    ea.mailLog.pull(innerLB, innerPulled);
    ASSERT_EQ(innerPulled.statements.size(), static_cast<std::size_t>(1));
}

TEST(incubator_mail_routing, discharged_externals_store_reaches_the_lbs_below_by_its_log) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    registerChain(ea);
    ea.parameters.incubator_mode = true;
    registerMailEdges(ea);
    gl::Memory* anchorLB = anchorOf(ea);
    gl::Memory* innerLB = innerOf(ea);

    ((*(anchorLB)).dischargedForever) = true;
    ((*(anchorLB)).hasWork) = false;

    ea.blockMailProcessor.broadcastTheorems({ std::string(kThm2) }, "externally provided theorem",
                         *anchorLB, nullptr);

    ASSERT_TRUE(((*(anchorLB)).mailIn).empty());
    ASSERT_FALSE(((*(anchorLB)).hasWork));

    gl::Mail innerPulled;
    ea.mailLog.pull(innerLB, innerPulled);
    ASSERT_EQ(innerPulled.statements.size(), static_cast<std::size_t>(1));
}

TEST(incubator_mail_routing, anchor_bridge_reaches_the_copied_anchor_consumer) {
    gl::tests::ProverFixture ea(std::string("IncubatorGauss3"));
    ea.parameters.incubator_mode = false;
    ea.parameters.try_contradiction = false;
    ea.parameters.try_contradiction_negated_head = false;
    ea.parameters.compressor_mode = false;
    ea.parameters.trackHistory = true;
    ea.proofGridBuilder.addTheoremToMemory(
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(>[10](EnumerationSet2[2,6,10])(interval[1,4,2,6,10])))",
        ea.body, 0, false, ea.globalDependencies);
    gl::Memory* anchorLB = ea.simpleMapStore.findChild(
        &ea.body, "(AnchorIncubator3[1,2,3,4,5,6,7,8,9])");
    ASSERT_TRUE(anchorLB != nullptr);
    gl::Memory* innerLB = ea.simpleMapStore.findChild(
        anchorLB, "(EnumerationSet2[2,6,10])");
    ASSERT_TRUE(innerLB != nullptr);
    ea.parameters.incubator_mode = true;
    ea.proofGridBuilder.prehandleAnchor(&ea.body);
    ASSERT_TRUE(gl::lookupStatementFlags(
        ((*(innerLB)).intKnownStatements), ((*(innerLB)).nameMap),
        std::string("(AnchorIncubator3[1,x2,3,4,5,x6,7,8,9])"),
        std::string("main")) != nullptr);

    std::vector<const gl::Memory*> ancestors;
    for (gl::Memory* lb : { &ea.body, anchorLB, innerLB }) {
        ea.blockMailProcessor.collectMailAncestors(lb, ancestors);
        ea.mailLog.registerLb(lb, ancestors);
    }
    const std::string groundFact =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(in[2,1]))";
    ea.blockMailProcessor.broadcastTheorems({ groundFact, std::string(kAnchorBridge) },
                         "broadcast", ea.body, anchorLB);

    gl::Mail anchorPulled;
    ea.mailLog.pull(anchorLB, anchorPulled);
    ASSERT_EQ(anchorPulled.statements.size(), static_cast<std::size_t>(1));
    const gl::Mail anchorIn = gl::routingMailInToHeap(((*(anchorLB)).mailIn));
    ASSERT_EQ(anchorIn.statements.size(), static_cast<std::size_t>(1));
    gl::Mail innerPulled;
    ea.mailLog.pull(innerLB, innerPulled);
    ASSERT_EQ(innerPulled.statements.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(innerPulled.statements.begin()->first
                == anchorIn.statements.begin()->first);
    ASSERT_FALSE(innerPulled.statements.begin()->first
                 == anchorPulled.statements.begin()->first);
    ASSERT_TRUE(((innerPulled).exprOriginMap).count(
        gl::ExpressionWithValidity(kAnchorBridge, "main")) == 1);
    ASSERT_TRUE(((anchorPulled).exprOriginMap).count(
        gl::ExpressionWithValidity(groundFact, "main")) == 1);
}

TEST(incubator_mail_routing, filter_reachable_incubator_proved_theorems_drops_foreign_anchor_rules) {
    const std::string thKeep15 =
        "(>[1,2](AnchorIncubator15[1,2])!(>[3](in[3,1])!(=[3,2])))";
    const std::string bridge15ToPeano =
        "(>[1,2](AnchorIncubator15[1,2])(AnchorPeano[1,2]))";
    const std::string bridgePeanoToGauss =
        "(>[1,2](AnchorPeano[1,2])(AnchorGauss[1,2]))";
    const std::string bridge15ToFTA =
        "(>[1,2](AnchorIncubator15[1,2])(AnchorFTA[1,2]))";
    const std::string thKeepGauss =
        "(>[1,2](AnchorGauss[1,2])!(&!(in[1,2])(=[1,2])))";
    const std::string thKeepFTA =
        "(>[1,2](AnchorFTA[1,2])(in[1,2]))";
    const std::string thForeign3 =
        "(>[1,2](AnchorIncubator3[1,2])(>[3](EnumerationSet1[1,3])(in[1,3])))";
    const std::string thNoAnchor =
        "(>[1](in[1,N])(in[1,N]))";

    const std::vector<std::string> proved{
        thKeep15,
        bridgePeanoToGauss,
        thForeign3,
        thKeepGauss,
        thKeepFTA,
        thNoAnchor,
    };
    const std::vector<std::string> conjs{ bridge15ToFTA };
    const std::vector<std::string> exts{ bridge15ToPeano };

    const auto filtered = gl::BlockMailProcessor::filterReachableIncubatorProvedTheorems(
        proved, conjs, exts, "AnchorIncubator15");
    ASSERT_EQ(filtered.size(), static_cast<std::size_t>(5));
    ASSERT_EQ(filtered[0], thKeep15);
    ASSERT_EQ(filtered[1], bridgePeanoToGauss);
    ASSERT_EQ(filtered[2], thKeepGauss);
    ASSERT_EQ(filtered[3], thKeepFTA);
    ASSERT_EQ(filtered[4], thNoAnchor);

    // Empty batchAnchorName leaves provedTheorems unchanged.
    const auto unchanged = gl::BlockMailProcessor::filterReachableIncubatorProvedTheorems(
        proved, conjs, exts, "");
    ASSERT_EQ(unchanged, proved);
}

TEST(incubator_mail_routing, incubator_broadcast_config_parse_and_predicate_helper) {
    ce::CoreExpressionConfig defaultCfg;
    ASSERT_TRUE(defaultCfg.incubatorBroadcast);

    const auto ftaDefault = ce::modifyCoreExpressionMap(std::string("FTA"));
    ASSERT_TRUE(ftaDefault.at("appendToSequence").incubatorBroadcast);
    ASSERT_TRUE(ftaDefault.at("in").incubatorBroadcast);

    gl::tests::IsolatedTestDirectory dir("incubator_broadcast_parse");
    std::ifstream in(gl::batchConfigPath("FTA"));
    ASSERT_TRUE(in.good());
    nlohmann::ordered_json cfg;
    in >> cfg;
    cfg["appendToSequence"]["incubator_broadcast"] = false;
    cfg["subset"]["incubator_broadcast"] = false;
    const auto tempPath = dir.root / "ConfigFTA_broadcast.json";
    {
        std::ofstream out(tempPath);
        out << cfg.dump(2);
    }
    const auto loadedCore = ce::modifyCoreExpressionMap(tempPath);
    ASSERT_FALSE(loadedCore.at("appendToSequence").incubatorBroadcast);
    ASSERT_FALSE(loadedCore.at("subset").incubatorBroadcast);
    ASSERT_TRUE(loadedCore.at("interval").incubatorBroadcast);

    gl::tests::ProverFixture ea(std::string("IncubatorPeano2"));
    const std::vector<std::string> onePremise{ "(AnchorIncubator3[1,2,3,4,5,6,7,8,9])" };
    const std::vector<std::string> twoPremiseEq{ "(AnchorIncubator3[1,2,3,4,5,6,7,8,9])", "(in2[2,10,3])" };
    const std::vector<std::string> threePremiseEq{ "(AnchorIncubator3[1,2,3,4,5,6,7,8,9])", "(EnumerationSet1[2,10])", "(in2[2,11,3])" };

    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(in[2,1])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "!(in[2,1])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(twoPremiseEq, "(=[10,6])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(threePremiseEq, "!(=[11,6])"));

    ce::CoreExpressionMap cfgCopy = ea.definitions.configurations();
    cfgCopy["in"].incubatorBroadcast = false;
    cfgCopy["in2"].incubatorBroadcast = false;
    ea.definitions.configure(std::move(cfgCopy));

    ASSERT_FALSE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(in[2,1])"));
    ASSERT_FALSE(ea.definitions.allowsIncubatorBroadcast(onePremise, "!(in[2,1])"));
    ASSERT_FALSE(ea.definitions.allowsIncubatorBroadcast(twoPremiseEq, "(=[10,6])"));
    ASSERT_FALSE(ea.definitions.allowsIncubatorBroadcast(threePremiseEq, "!(=[11,6])"));

    // Negated trailing operator premise under =/!= and short chains with = stay broadcastable.
    const std::vector<std::string> twoPremiseNegOp{ "(AnchorIncubator3[1,2,3,4,5,6,7,8,9])", "!(in2[2,10,3])" };
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(twoPremiseNegOp, "(=[10,6])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(twoPremiseNegOp, "!(=[10,6])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(=[2,6])"));
}

TEST(incubator_mail_routing, incubator_broadcast_false_suppresses_compaction_and_reformulation) {
    const std::string thmDirect =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(in2[2,6,3]))";
    const std::string thmEqHead =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(>[10](in2[2,10,3])(=[10,7])))";
    const std::string thmBackReformExpected =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(in2[2,7,3]))";

    // Disabling incubatorBroadcast suppresses pending compaction and reformulation while still recording theorems.
    {
        gl::tests::ProverFixture ea(std::string("IncubatorPeano2"));
        ea.parameters.incubator_mode = true;
        ea.parameters.ban_disintegration = false;
        ea.parameters.trackHistory = false;
        ce::CoreExpressionMap cfgCopy = ea.definitions.configurations();
        cfgCopy["in2"].incubatorBroadcast = false;
        ea.definitions.configure(std::move(cfgCopy));
        ea.definitions.syncStaticImage();

        gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(
            ea.theoremPublisher, thmDirect, /*coreId=*/0, /*producer=*/nullptr, /*registerGlobally=*/true);
        gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(
            ea.theoremPublisher, thmEqHead, /*coreId=*/0, /*producer=*/nullptr, /*registerGlobally=*/true);

        ASSERT_TRUE(ea.pendingCompactionQueue.empty());

        bool foundDirect = false;
        bool foundEqOrig = false;
        bool foundBackReform = false;
        bool foundReformulated = false;
        for (const auto& row : ea.globalTheoremList) {
            if (std::get<0>(row) == thmDirect && std::get<1>(row) == "single chapter proof") foundDirect = true;
            if (std::get<0>(row) == thmEqHead && std::get<1>(row) == "single chapter proof") foundEqOrig = true;
            if (std::get<0>(row) == thmBackReformExpected && std::get<1>(row) == "incubator back reformulation") foundBackReform = true;
            if (std::get<1>(row) == "reformulated statement") foundReformulated = true;
        }
        ASSERT_TRUE(foundDirect);
        ASSERT_TRUE(foundEqOrig);
        ASSERT_TRUE(foundBackReform);
        ASSERT_FALSE(foundReformulated);
    }

    // Default incubatorBroadcast == true queues compaction normally.
    {
        gl::tests::ProverFixture ea(std::string("IncubatorPeano2"));
        ea.parameters.incubator_mode = true;
        ea.parameters.ban_disintegration = false;
        ea.parameters.trackHistory = false;

        gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(
            ea.theoremPublisher, thmDirect, /*coreId=*/0, /*producer=*/nullptr, /*registerGlobally=*/true);
        ASSERT_FALSE(ea.pendingCompactionQueue.empty());
    }

    // Outside incubator_mode (incubator_mode == false), incubatorBroadcast == false never suppresses compaction.
    {
        gl::tests::ProverFixture ea(std::string("IncubatorPeano2"));
        ea.parameters.incubator_mode = false;
        ea.parameters.ban_disintegration = false;
        ea.parameters.trackHistory = false;
        ce::CoreExpressionMap cfgCopy = ea.definitions.configurations();
        cfgCopy["in2"].incubatorBroadcast = false;
        ea.definitions.configure(std::move(cfgCopy));
        ea.definitions.syncStaticImage();

        gl::tests::TheoremPublisherFixture::updateGlobalSingleChapter(
            ea.theoremPublisher, thmDirect, /*coreId=*/0, /*producer=*/nullptr, /*registerGlobally=*/true);
        ASSERT_FALSE(ea.pendingCompactionQueue.empty());
    }
}

TEST(incubator_mail_routing, filter_broadcastable_incubator_proved_theorems_skips_disabled_heads) {
    gl::tests::ProverFixture ea(std::string("IncubatorPeano2"));
    ce::CoreExpressionMap cfgCopy = ea.definitions.configurations();
    cfgCopy["in2"].incubatorBroadcast = false;
    ea.definitions.configure(std::move(cfgCopy));

    const std::string thIn2Pos =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(in2[2,6,3]))";
    const std::string thIn2Neg =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])!(in2[6,2,3]))";
    const std::string thIn2Eq =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(>[10](in2[2,10,3])(=[10,6])))";
    const std::string thInKeep =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(in[2,1]))";
    const std::string thBridgeKeep =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(AnchorPeano[1,2,3,4,5,6]))";
    const std::string thNegOpKeep =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(>[10]!(in2[2,10,3])(=[10,6])))";

    ASSERT_TRUE(gl::BlockMailProcessor::filterBroadcastableIncubatorProvedTheorems(
        {}, ea.definitions).empty());

    const auto filtered = gl::BlockMailProcessor::filterBroadcastableIncubatorProvedTheorems(
        { thIn2Pos, thIn2Neg, thIn2Eq, thInKeep, thBridgeKeep, thNegOpKeep }, ea.definitions);
    ASSERT_EQ(filtered.size(), static_cast<std::size_t>(3));
    ASSERT_EQ(filtered[0], thInKeep);
    ASSERT_EQ(filtered[1], thBridgeKeep);
    ASSERT_EQ(filtered[2], thNegOpKeep);
}

TEST(incubator_mail_routing, incubator_broadcast_false_filters_compiler_generated_compound_heads) {
    gl::tests::ProverFixture ea(std::string("IncubatorPeano2"));

    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);

    gl::LogicalEntity exIn2;
    exIn2.category = "existence";
    exIn2.elements = { "(in[1,u_1])", "!(in2[u_2,1,u_3])" };
    compiled["existence9901"] = exIn2;

    gl::LogicalEntity impIn2;
    impIn2.category = "implication";
    impIn2.elements = { "(in2[1,u_1,u_2])" };
    compiled["implication9901"] = impIn2;

    gl::LogicalEntity exNested;
    exNested.category = "existence";
    exNested.elements = { "(in[1,u_1])", "(implication9901[1,u_2,u_3])" };
    compiled["existence9902"] = exNested;

    gl::LogicalEntity exInOnly;
    exInOnly.category = "existence";
    exInOnly.elements = { "(in[1,u_1])" };
    compiled["existence9903"] = exInOnly;

    gl::LogicalEntity configuredWrap;
    configuredWrap.category = "existence";
    configuredWrap.elements = { "(in2[1,u_1,u_2])" };
    compiled["configuredWrapper"] = configuredWrap;

    gl::LogicalEntity exWrapRef;
    exWrapRef.category = "existence";
    exWrapRef.elements = { "(in[1,u_1])", "(configuredWrapper[1,u_2])" };
    compiled["existence9904"] = exWrapRef;

    ce::CoreExpressionMap cfgEnabled = ea.definitions.configurations();
    ce::CoreExpressionConfig wrapCfg;
    wrapCfg.incubatorBroadcast = true;
    cfgEnabled["configuredWrapper"] = wrapCfg;
    // Mirror StructuralCompiler::extendCoreExpressionMap and OrRuleCompiler::findOrMintOrOperator,
    // which register synthetic default entries (incubatorBroadcast == true) for numbered compounds.
    for (const char* syntheticName : {
             "existence9901", "implication9901", "existence9902", "existence9903", "existence9904" }) {
        ce::CoreExpressionConfig syntheticCfg;
        syntheticCfg.incubatorBroadcast = true;
        cfgEnabled[syntheticName] = syntheticCfg;
    }
    ea.definitions.configure(cfgEnabled);

    const std::vector<std::string> onePremise{ "(AnchorIncubator3[1,2,3,4,5,6,7,8,9])" };

    // When inner MPLs allow broadcast, compiler-generated compound heads allow broadcast.
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(existence9901[2,3])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "!(existence9901[2,3])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(existence9902[2,3])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(existence9903[2])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(existence9904[2,3])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(configuredWrapper[2,3])"));

    // Disabling in2 blocks direct and nested compiler-generated compound heads even when
    // synthetic coreExpressionMap entries exist, while leaving unrelated compound heads
    // and public/named wrappers with broadcast=true (and compounds citing them) untouched.
    ce::CoreExpressionMap cfgDisabled = ea.definitions.configurations();
    cfgDisabled["in2"].incubatorBroadcast = false;
    ea.definitions.configure(std::move(cfgDisabled));

    ASSERT_FALSE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(existence9901[2,3])"));
    ASSERT_FALSE(ea.definitions.allowsIncubatorBroadcast(onePremise, "!(existence9901[2,3])"));
    ASSERT_FALSE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(existence9902[2,3])"));
    ASSERT_FALSE(ea.definitions.allowsIncubatorBroadcast(onePremise, "!(existence9902[2,3])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(existence9903[2])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(existence9904[2,3])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorBroadcast(onePremise, "(configuredWrapper[2,3])"));

    const std::string thExDrop =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(existence9901[2,3]))";
    const std::string thExKeep =
        "(>[1,2,3,4,5,6,7,8,9](AnchorIncubator3[1,2,3,4,5,6,7,8,9])(existence9903[2]))";
    const auto filtered = gl::BlockMailProcessor::filterBroadcastableIncubatorProvedTheorems(
        { thExDrop, thExKeep }, ea.definitions);
    ASSERT_EQ(filtered.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(filtered[0], thExKeep);
}

TEST(incubator_mail_routing, incubator_broadcast_false_suppresses_update_global_induction_compaction) {
    const std::string indConj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](in[10,1])(>[](coprime[1,2,3,5,9,10])(bez1[1,4,5,6,9,10])))))";

    const auto runInductionCase = [&](bool incubatorMode, bool expectedSuppressed) {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.incubator_mode = false;
        ea.parameters.weak_induction = true;
        ea.parameters.strong_induction = false;
        ea.parameters.ban_disintegration = false;
        ea.parameters.trackHistory = false;
        ea.parameters.try_contradiction = false;
        ea.parameters.try_contradiction_negated_head = false;
        ce::CoreExpressionMap cfgCopy = ea.definitions.configurations();
        cfgCopy["bez1"].incubatorBroadcast = false;
        ea.definitions.configure(std::move(cfgCopy));
        ea.definitions.syncStaticImage();

        ea.proofGridBuilder.addTheoremToMemory(indConj, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* goalLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        ASSERT_TRUE(goalLB != nullptr);
        goalLB = ea.simpleMapStore.findChild(goalLB, "(in[9,1])");
        ASSERT_TRUE(goalLB != nullptr);
        goalLB = ea.simpleMapStore.findChild(goalLB, "(in[10,1])");
        ASSERT_TRUE(goalLB != nullptr);
        goalLB = ea.simpleMapStore.findChild(goalLB, "(coprime[1,2,3,5,9,10])");
        ASSERT_TRUE(goalLB != nullptr);
        gl::Memory* stepLB = ea.simpleMapStore.findChild(goalLB, "(in2[rec0,10,3])");
        ASSERT_TRUE(stepLB != nullptr);

        const int original = ea.globalDependencies.stepBlockOriginal.at(stepLB);
        const std::string indVar = std::get<0>(ea.globalDependencies.originalInductionVariableMap.at(original));
        const std::set<int> auxies = ea.globalDependencies.originalAuxyMap.at(original).auxies;
        ASSERT_FALSE(auxies.empty());

        const int levels[] = { 2 };
        const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
        const std::string typing = "(in[" + indVar + ",1])";
        ea.statementMemory.addExprToMemoryBlock(
            gl::StrSpan(typing), *goalLB, 0, 0, levels, 1, origin, -1, -1, gl::StrSpan("main", 4), false);

        ea.steward = std::make_unique<gl::MemorySteward>();
        ea.parameters.incubator_mode = incubatorMode;
        for (int auxy : auxies) {
            ea.theoremPublisher.updateGlobal(auxy, ~uint64_t(0), /*coreId=*/0);
        }
        ea.steward->quiesce();

        bool foundInduction = false;
        bool foundReformulated = false;
        for (const auto& row : ea.globalTheoremList) {
            if (std::get<1>(row) == "induction" && std::get<0>(row).find("(bez1[1,4,5,6,9,10])") != std::string::npos) {
                foundInduction = true;
            }
            if (std::get<1>(row) == "reformulated statement") {
                foundReformulated = true;
            }
        }
        ASSERT_TRUE(foundInduction);
        if (expectedSuppressed) {
            ASSERT_TRUE(ea.pendingCompactionQueue.empty());
            ASSERT_FALSE(foundReformulated);
        } else {
            ASSERT_FALSE(ea.pendingCompactionQueue.empty());
        }
    };

    runInductionCase(/*incubatorMode=*/true, /*expectedSuppressed=*/true);
    runInductionCase(/*incubatorMode=*/false, /*expectedSuppressed=*/false);
}

TEST(incubator_mail_routing, incubator_negated_head_contradiction_parse_and_helper) {
    ce::CoreExpressionConfig defaultCfg;
    ASSERT_FALSE(defaultCfg.incubatorNegatedHeadContradiction);

    const auto ftaDefault = ce::modifyCoreExpressionMap(std::string("FTA"));
    ASSERT_FALSE(ftaDefault.at("prime").incubatorNegatedHeadContradiction);
    ASSERT_FALSE(ftaDefault.at("primeseq").incubatorNegatedHeadContradiction);

    gl::tests::IsolatedTestDirectory dir("incubator_negated_head_parse");
    std::ifstream in(gl::batchConfigPath("FTA"));
    ASSERT_TRUE(in.good());
    nlohmann::ordered_json cfg;
    in >> cfg;
    cfg["prime"]["incubator_negated_head_contradiction"] = true;
    cfg["primeseq"]["incubator_negated_head_contradiction"] = false;
    const auto tempPath = dir.root / "ConfigFTA_neghead.json";
    {
        std::ofstream out(tempPath);
        out << cfg.dump(2);
    }
    const auto loadedCore = ce::modifyCoreExpressionMap(tempPath);
    ASSERT_TRUE(loadedCore.at("prime").incubatorNegatedHeadContradiction);
    ASSERT_FALSE(loadedCore.at("primeseq").incubatorNegatedHeadContradiction);
    ASSERT_FALSE(loadedCore.at("interval").incubatorNegatedHeadContradiction);

    gl::tests::ProverFixture ea(std::string("FTA"));
    ASSERT_FALSE(ea.definitions.allowsIncubatorNegatedHeadContradiction("(prime[1,4,5,6,7,6])"));
    ASSERT_FALSE(ea.definitions.allowsIncubatorNegatedHeadContradiction("!(prime[1,4,5,6,7,6])"));
    ASSERT_FALSE(ea.definitions.allowsIncubatorNegatedHeadContradiction("(unconfiguredPred[1])"));

    ce::CoreExpressionMap cfgCopy = ea.definitions.configurations();
    cfgCopy["prime"].incubatorNegatedHeadContradiction = true;
    ea.definitions.configure(std::move(cfgCopy));

    ASSERT_TRUE(ea.definitions.allowsIncubatorNegatedHeadContradiction("(prime[1,4,5,6,7,6])"));
    ASSERT_TRUE(ea.definitions.allowsIncubatorNegatedHeadContradiction("!(prime[1,4,5,6,7,6])"));
    ASSERT_FALSE(ea.definitions.allowsIncubatorNegatedHeadContradiction("(primeseq[1,4,5,6,7,15])"));
    ASSERT_FALSE(ea.definitions.allowsIncubatorNegatedHeadContradiction("(unconfiguredPred[1])"));
}

TEST(incubator_mail_routing, incubator_negated_head_contradiction_spawns_only_opted_in_incubator_heads) {
    const std::string conjPrime =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(prime[1,4,5,6,7,6]))";
    const std::string conjOther =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(in[6,1]))";

    // In incubator_mode with try_contradiction_negated_head == false, only the
    // opted-in head MPL spawns a complementary __contradiction__!head LB.
    {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.incubator_mode = true;
        ea.parameters.try_contradiction = false;
        ea.parameters.try_contradiction_negated_head = false;
        ce::CoreExpressionMap cfgCopy = ea.definitions.configurations();
        cfgCopy["prime"].incubatorNegatedHeadContradiction = true;
        ea.definitions.configure(std::move(cfgCopy));
        ea.definitions.syncStaticImage();

        ea.proofGridBuilder.addTheoremToMemory(conjPrime, ea.body, 0, false, ea.globalDependencies);
        ea.proofGridBuilder.addTheoremToMemory(conjOther, ea.body, 0, false, ea.globalDependencies);

        gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        ASSERT_TRUE(anchorLB != nullptr);

        gl::Memory* primeContra = ea.simpleMapStore.findChild(anchorLB, "__contradiction__!(prime[1,4,5,6,7,6])");
        ASSERT_TRUE(primeContra != nullptr);
        ASSERT_TRUE((*primeContra).primedForContradiction);
        ASSERT_NE((*primeContra).contradictionTheoremId, 0);
        ASSERT_EQ((*primeContra).nameMap.decode((*primeContra).contradictionTheoremId), conjPrime);
        const gl::NameId seedId = (*primeContra).nameMap.lookup("!(prime[1,4,5,6,7,6])");
        ASSERT_NE(seedId, 0);
        ASSERT_TRUE((*primeContra).intKnownStatements.find(gl::StatementKey{ seedId, gl::NameMap::MAIN_ID }) != nullptr);

        ASSERT_TRUE(ea.simpleMapStore.findChild(anchorLB, "__contradiction__!(in[6,1])") == nullptr);
    }

    // Outside incubator_mode (incubator_mode == false), the per-MPL incubator
    // flag does not spawn complemented contradiction LBs when the batch flag is off.
    {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.incubator_mode = false;
        ea.parameters.try_contradiction = false;
        ea.parameters.try_contradiction_negated_head = false;
        ce::CoreExpressionMap cfgCopy = ea.definitions.configurations();
        cfgCopy["prime"].incubatorNegatedHeadContradiction = true;
        ea.definitions.configure(std::move(cfgCopy));
        ea.definitions.syncStaticImage();

        ea.proofGridBuilder.addTheoremToMemory(conjPrime, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* anchorLB = ea.simpleMapStore.findChild(&ea.body, "(AnchorFTA[1,2,3,4,5,6,7,8])");
        ASSERT_TRUE(anchorLB != nullptr);
        ASSERT_TRUE(ea.simpleMapStore.findChild(anchorLB, "__contradiction__!(prime[1,4,5,6,7,6])") == nullptr);
    }
}

TEST(incubator_mail_routing, try_back_reformulate_operator_head_handles_all_guards_and_chain_lengths) {
    // 1. 2-premise Peano operator equality head (tempChain.size() == 2) + flag guards.
    {
        gl::tests::ProverFixture ea(std::string("Peano"));
        ea.parameters.incubator_mode = true;
        const std::string thm =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7](in3[2,6,7,4])(=[7,6])))";
        const std::string expected =
            "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(in3[2,6,6,4]))";
        std::string out;
        ASSERT_TRUE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, thm, out));
        ASSERT_EQ(out, expected);

        // Disabling incubator_mode disables back-reformulation.
        ea.parameters.incubator_mode = false;
        out.clear();
        ASSERT_FALSE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, thm, out));
        ea.parameters.incubator_mode = true;

        // Disabling incubator_back_reformulation suppresses back-reformulation.
        ce::CoreExpressionMap cfg = ea.definitions.configurations();
        cfg["in3"].incubatorBackReformulation = false;
        ea.definitions.configure(cfg);
        ASSERT_FALSE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, thm, out));

        // Disabling incubator_equality_head also suppresses back-reformulation.
        cfg["in3"].incubatorBackReformulation = true;
        cfg["in3"].incubatorEqualityHead = false;
        ea.definitions.configure(cfg);
        ASSERT_FALSE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, thm, out));
    }

    // 2. Multi-premise FTA operator equality head (tempChain.size() >= 3),
    //    symmetric equality (= [a_out, x]), and negative collision guards.
    {
        gl::tests::ProverFixture ea(std::string("FTA"));
        ea.parameters.incubator_mode = true;
        const std::string thm =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](EnumerationRelationSet1[2,2,9])"
            "(>[10](EnumerationRelationSet1[6,2,10])"
            "(>[11](appendToSequence[2,2,9,11])(=[11,10])))))";
        const std::string expected =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](EnumerationRelationSet1[2,2,9])"
            "(>[10](EnumerationRelationSet1[6,2,10])(appendToSequence[2,2,9,10]))))";
        std::string out;
        ASSERT_TRUE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, thm, out));
        ASSERT_EQ(out, expected);

        const std::string symThm =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](EnumerationRelationSet1[2,2,9])"
            "(>[10](EnumerationRelationSet1[6,2,10])"
            "(>[11](appendToSequence[2,2,9,11])(=[10,11])))))";
        out.clear();
        ASSERT_TRUE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, symThm, out));
        ASSERT_EQ(out, expected);

        // Guard: x == a_out (= [11,11]).
        const std::string sameOut =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](EnumerationRelationSet1[2,2,9])"
            "(>[10](EnumerationRelationSet1[6,2,10])"
            "(>[11](appendToSequence[2,2,9,11])(=[11,11])))))";
        ASSERT_FALSE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, sameOut, out));

        // Guard: x appears in an outer premise.
        const std::string outerCollision =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](EnumerationRelationSet1[2,11,9])"
            "(>[10](EnumerationRelationSet1[6,2,10])"
            "(>[11](appendToSequence[2,2,9,11])(=[11,10])))))";
        ASSERT_FALSE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, outerCollision, out));

        // Guard: x appears in a non-output slot of the operator call.
        const std::string argCollision =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](EnumerationRelationSet1[2,2,9])"
            "(>[10](EnumerationRelationSet1[6,2,10])"
            "(>[11](appendToSequence[11,2,9,11])(=[11,10])))))";
        ASSERT_FALSE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, argCollision, out));

        // Guard: negated operator premise !(op[...]) must not be back-reformulated.
        const std::string negatedLastPremise =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](EnumerationRelationSet1[2,2,9])"
            "(>[10](EnumerationRelationSet1[6,2,10])"
            "(>[11]!(appendToSequence[2,2,9,11])(=[11,10])))))";
        ASSERT_FALSE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, negatedLastPremise, out));

        // Guard (I-4): a_out missing from outer premises must not be left unbound.
        const std::string unboundTarget =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](EnumerationRelationSet1[2,2,9])"
            "(>[10,11](appendToSequence[2,2,9,11])(=[11,10]))))";
        ASSERT_FALSE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, unboundTarget, out));

        // Guard (I-4): non-output op arg missing from outer premises must not be left unbound.
        const std::string unboundOpArg =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
            "(>[9](EnumerationRelationSet1[2,2,9])"
            "(>[10](EnumerationRelationSet1[6,2,10])"
            "(>[11,12](appendToSequence[12,2,9,11])(=[11,10])))))";
        ASSERT_FALSE(gl::tests::TheoremPublisherFixture::tryBackReformulateOperatorHead(
            ea.theoremPublisher, unboundOpArg, out));
    }
}
