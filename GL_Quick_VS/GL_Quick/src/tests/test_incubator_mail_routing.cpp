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
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"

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
