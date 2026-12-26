/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for demand-built rules (D-596,
///        D-597, D-660): the shape criterion, the
///        witness and trigger matches, the instantiation, the process-wide
///        registry, the install decision and the demand-side build of
///        `RejectedSourceReplay`, and the strong-step copies
///        (D-628): the head check, the copy text, the
///        install in place of the rule and the firing's citation; and the
///        equality introductions built on demand
///        (D-815).
///
/// @details
/// The Peano fixture supplies the compiled definitions: `existence1` is
/// `∃ z ∈ u_1: in3[u_2,u_3,z,u_4]`, `existence0` the unary
/// `∃ z ∈ u_1: in2[u_2,z,u_3]`; the OR heads and the defined-witness
/// existence are compiled in the tests from `preorder` statements. Every test
/// that registers a rule clears the process-wide registry before and after,
/// through its fixture.

#include "../logical_block/demand_built_rules.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "demand_built_rule_registry_fixture.hpp"
#include "compact_rule_processor_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "hash_rule_installer_fixture.hpp"
#include "../prover.hpp"
#include "../logical_block/statement_arrivals.hpp"
#include "../logical_block/or_introduction_rules.hpp"
#include "rejected_source_replay_fixture.hpp"
#include "rejected_source_memory_fixture.hpp"
#include "canonical_test_helpers.hpp"
#include "../memory_infra/lb_deload.hpp"

#include <algorithm>
#include <unordered_map>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

gl::StrSpan sp(const char* text) {
    return gl::StrSpan(text, static_cast<int32_t>(std::strlen(text)));
}

const std::string kSumRule = "(>[1](in[1,u_1])(>[2](in[2,u_1])(existence1[u_1,1,2,u_4])))";
const std::string kSumCarrier = "(implication18[1,1,1,4])";

/// The Peano anchor's arguments, bare.
struct PeanoAnchors {
    gl::StrSpan spans[6] = { gl::StrSpan("1", 1), gl::StrSpan("2", 1), gl::StrSpan("3", 1),
                             gl::StrSpan("4", 1), gl::StrSpan("5", 1), gl::StrSpan("6", 1) };
};

/// Clears the process-wide registry on entry and exit.
struct RegistryGuard {
    RegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
    ~RegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
};

bool analyze(const gl::CompiledDefinitionRegistry& definitions, const std::string& rule,
             const gl::StrSpan* anchors, int32_t anchorN, gl::DemandBuiltRule& out) {
    return gl::analyzeDemandBuiltRule(gl::StrSpan(rule), gl::StrSpan(kSumCarrier), definitions,
                                      gl::StrSpan("AnchorPeano", 11), anchors, anchorN, out);
}

/// A typed theorem rule of the Peano anchor over 9 and 10 with @p head.
std::string typedOrRule(const gl::tests::ProverFixture& ea, const std::string& head) {
    return "(>[1,2,3,4,5,6](" + ea.anchorInfo.name + "[1,2,3,4,5,6])(>[9](in[9,1])(>[10](in[10,1])"
        + head + ")))";
}

/// The templates of @p rule for one trigger kind, in template order.
std::vector<std::string> templatesOf(const gl::DemandBuiltRule& rule, gl::DemandBuiltTrigger kind) {
    std::vector<std::string> templates;
    for (int32_t t = 0; t < rule.triggerCount; ++t)
        if (rule.triggerKinds[t] == kind) templates.push_back(rule.triggerSpan(t).toStdString());
    return templates;
}

/// The values array of a template match.
struct StrSpanArray {
    gl::StrSpan spans[gl::kDemandBuiltBoundCap];
};

/// Whether @p list holds @p text.
bool holds(const std::vector<std::string>& list, const std::string& text) {
    return std::find(list.begin(), list.end(), text) != list.end();
}

/// A block on the anchor's own key, knowing (in[a,1]), (in[b,1]) and the
/// carrier at main; @p holdRule records the sum rule in its installed-rule
/// index.
void prepareBlock(gl::tests::ProverFixture& ea, gl::Memory& mb, bool holdRule) {
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const gl::NameId main = gl::NameMap::MAIN_ID;
    const int level = 0;
    for (const char* known : { "(in[a,1])", "(in[b,1])", "(implication18[1,1,1,4])" }) {
        const gl::NameId id = mb.nameMap.encode(known);
        mb.intKnownStatements.insert(gl::StatementKey{ id, main }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, main }, &level, 1);
    }
    if (holdRule)
        mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(kSumRule),
                                                         mb.lbStateInterner.encode("main") });
}

}

TEST(demand_built_rules, analyze_accepts_an_anchor_operator_totality_rule) {
    gl::tests::ProverFixture ea("Peano");
    const PeanoAnchors anchors;
    gl::DemandBuiltRule rule;
    ASSERT_TRUE(analyze(ea.definitions, kSumRule, anchors.spans, 6, rule));
    ASSERT_EQ(rule.premiseCount, 2);
    ASSERT_TRUE(gl::equalSpans(rule.witnessSpan(), sp("(in3[1,2,marker,u_4])")));
    ASSERT_TRUE(gl::equalSpans(rule.sliceSpan(rule.premises[0]), sp("(in[1,u_1])")));
    ASSERT_TRUE(gl::equalSpans(rule.sliceSpan(rule.bound[1]), sp("2")));
    ASSERT_TRUE(gl::equalSpans(rule.sliceSpan(rule.head), sp("(existence1[u_1,1,2,u_4])")));
    ASSERT_TRUE(gl::equalSpans(rule.carrierSpan(), gl::StrSpan(kSumCarrier)));
}

TEST(demand_built_rules, analyze_rejects_every_other_shape) {
    gl::tests::ProverFixture ea("Peano");
    const PeanoAnchors anchors;
    gl::DemandBuiltRule rule;
    // The set is not an anchor argument.
    ASSERT_FALSE(analyze(ea.definitions, kSumRule, anchors.spans + 1, 5, rule));
    // The operator is not an anchor argument.
    const gl::StrSpan withoutPlus[5] = { anchors.spans[0], anchors.spans[1], anchors.spans[2],
                                         anchors.spans[4], anchors.spans[5] };
    ASSERT_FALSE(analyze(ea.definitions, kSumRule, withoutPlus, 5, rule));
    // No anchor at all.
    ASSERT_FALSE(analyze(ea.definitions, kSumRule, anchors.spans, 0, rule));
    // A premise other than a typing.
    ASSERT_FALSE(analyze(ea.definitions,
        "(>[1](in[1,u_1])(>[2](in2[2,u_1,u_3])(existence1[u_1,1,2,u_4])))", anchors.spans, 6, rule));
    // One typed variable: the unary operator's totality stays eager.
    ASSERT_FALSE(analyze(ea.definitions, "(>[1](in[1,u_1])(existence0[u_1,1,u_3]))", anchors.spans, 6, rule));
    // A head that is no existence.
    ASSERT_FALSE(analyze(ea.definitions, "(>[1](in[1,u_1])(>[2](in[2,u_1])(in3[1,2,1,u_4])))",
        anchors.spans, 6, rule));
    // An operator input that is not a typed variable.
    ASSERT_FALSE(analyze(ea.definitions,
        "(>[1](in[1,u_1])(>[2](in[2,u_1])(existence1[u_1,1,u_5,u_4])))", anchors.spans, 6, rule));
}

TEST(demand_built_rules, the_witness_template_matches_concrete_demands_only) {
    gl::tests::ProverFixture ea("Peano");
    const PeanoAnchors anchors;
    gl::DemandBuiltRule rule;
    ASSERT_TRUE(analyze(ea.definitions, kSumRule, anchors.spans, 6, rule));
    gl::StrSpan values[gl::kDemandBuiltBoundCap];
    ASSERT_TRUE(gl::matchDemandBuiltWitness(rule, sp("(in3[a,b,marker,4])"), values));
    ASSERT_TRUE(gl::equalSpans(values[0], sp("a")) && gl::equalSpans(values[1], sp("b")));
    ASSERT_FALSE(gl::matchDemandBuiltWitness(rule, sp("(in3[a,b,marker,5])"), values));
    ASSERT_FALSE(gl::matchDemandBuiltWitness(rule, sp("(in3[a,marker,c,4])"), values));
    ASSERT_FALSE(gl::matchDemandBuiltWitness(rule, sp("(in3[u_a,b,marker,4])"), values));
    ASSERT_FALSE(gl::matchDemandBuiltWitness(rule, sp("(in2[a,marker,4])"), values));
    ASSERT_FALSE(gl::matchDemandBuiltWitness(rule, sp("!(in3[a,b,marker,4])"), values));
}

TEST(demand_built_rules, instantiation_spells_the_firing_texts) {
    gl::tests::ProverFixture ea("Peano");
    const PeanoAnchors anchors;
    gl::DemandBuiltRule rule;
    ASSERT_TRUE(analyze(ea.definitions, kSumRule, anchors.spans, 6, rule));
    const gl::StrSpan values[2] = { sp("a"), sp("b") };
    char out[gl::kDemandBuiltTextCap];
    const int32_t premiseLength = gl::instantiateDemandBuiltPart(rule, rule.premises[0], values, out,
                                                                 gl::kDemandBuiltTextCap);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, premiseLength), sp("(in[a,1])")));
    const int32_t headLength = gl::instantiateDemandBuiltPart(rule, rule.head, values, out,
                                                              gl::kDemandBuiltTextCap);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, headLength), sp("(existence1[1,a,b,4])")));
}

TEST(demand_built_rules, the_registry_holds_a_text_once_and_recognises_its_head) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const PeanoAnchors anchors;
    gl::DemandBuiltRule rule;
    ASSERT_TRUE(analyze(ea.definitions, kSumRule, anchors.spans, 6, rule));
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    ASSERT_TRUE(registry.add(rule));
    ASSERT_FALSE(registry.add(rule));
    ASSERT_EQ(registry.count(), 1);
    ASSERT_TRUE(gl::equalSpans(registry.at(0).textSpan(), gl::StrSpan(kSumRule)));
    // The head itself, and a premise whose own variables stand at the set or
    // the operator position: both match the head's instances.
    ASSERT_TRUE(registry.citesHead(sp("(existence1[u_1,9,10,u_4])")));
    ASSERT_TRUE(registry.citesHead(sp("(existence1[u_1,u_7,10,u_4])")));
    ASSERT_TRUE(registry.citesHead(sp("(existence1[u_1,x,y,f])")));
    ASSERT_TRUE(registry.citesHead(sp("(existence1[1,x,y,4])")));
    // Another fixed operator or set, a negation, another core.
    ASSERT_FALSE(registry.citesHead(sp("(existence1[u_1,x,y,u_5])")));
    ASSERT_FALSE(registry.citesHead(sp("(existence1[u_7,x,y,u_4])")));
    ASSERT_FALSE(registry.citesHead(sp("!(existence1[u_1,x,y,u_4])")));
    ASSERT_FALSE(registry.citesHead(sp("(in3[x,y,z,u_4])")));
}

TEST(demand_built_rules, the_install_decision_defers_and_registers_the_rule) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier)));
    ASSERT_EQ(gl::DemandBuiltRuleRegistry::instance().count(), 1);
    ASSERT_FALSE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb,
        sp("(>[1](in[1,u_1])(>[2](in2[2,u_1,u_3])(existence1[u_1,1,2,u_4])))"),
        gl::StrSpan(kSumCarrier)));
    ASSERT_EQ(gl::DemandBuiltRuleRegistry::instance().count(), 1);
    // A block without the anchor on its chain defers nothing.
    gl::Memory other;
    ASSERT_FALSE(ea.rejectedSourceReplay.deferDemandBuiltRule(other, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier)));
}

TEST(demand_built_rules, a_demand_builds_the_instance_the_firing_would_deposit) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    prepareBlock(ea, mb, true);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier)));
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    ea.rejectedSourceReplay.buildDemandedInstances(mb, sp("(in3[a,b,marker,4])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    ASSERT_TRUE(mb.nameMap.lookup("(existence1[1,a,b,4])") != 0);
    // A repeated premise instance, an untyped input, another operator: nothing.
    ea.rejectedSourceReplay.buildDemandedInstances(mb, sp("(in3[a,a,marker,4])"), sp("main"));
    ea.rejectedSourceReplay.buildDemandedInstances(mb, sp("(in3[a,c,marker,4])"), sp("main"));
    ea.rejectedSourceReplay.buildDemandedInstances(mb, sp("(in3[a,b,marker,5])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    // A known instance builds nothing.
    const gl::NameId head = mb.nameMap.lookup("(existence1[1,a,b,4])");
    mb.intKnownStatements.insert(gl::StatementKey{ head, gl::NameMap::MAIN_ID }, gl::StatementFlags{ true, false });
    ea.rejectedSourceReplay.buildDemandedInstances(mb, sp("(in3[a,b,marker,4])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
}

TEST(demand_built_rules, a_block_without_the_rule_builds_nothing) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    prepareBlock(ea, mb, false);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier)));
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    ea.rejectedSourceReplay.buildDemandedInstances(mb, sp("(in3[a,b,marker,4])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
}

// An instance of a held rule outside the registry is built from its premise
// and head instances exactly as its firing would write it, or refused: a
// repeated premise, a premise the chain does not know, a rule the block does
// not hold.
TEST(demand_built_rules, a_rule_instance_is_built_from_its_premise_instances) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& mb = ea.body;
    prepareBlock(ea, mb, true);
    const gl::StrSpan premises[2] = { sp("(in[a,1])"), sp("(in[b,1])") };
    int32_t missing = -1;
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier),
        premises, 2, sp("(existence1[1,a,b,4])"), sp("main"), mb.sameIterationInternalMail, missing)
        == gl::DemandBuildResult::Built);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    ASSERT_TRUE(mb.nameMap.lookup("(existence1[1,a,b,4])") != 0);
    const gl::StrSpan repeated[2] = { sp("(in[a,1])"), sp("(in[a,1])") };
    ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier),
        repeated, 2, sp("(existence1[1,a,a,4])"), sp("main"), mb.sameIterationInternalMail, missing)
        == gl::DemandBuildResult::Diagonal);
    const gl::StrSpan unknown[2] = { sp("(in[a,1])"), sp("(in[c,1])") };
    ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier),
        unknown, 2, sp("(existence1[1,a,c,4])"), sp("main"), mb.sameIterationInternalMail, missing)
        == gl::DemandBuildResult::Untyped);
    ASSERT_EQ(missing, 1);
    ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb,
        sp("(>[1](in[1,u_1])(>[2](in[2,u_1])(existence1[u_1,2,1,u_4])))"), gl::StrSpan(kSumCarrier),
        premises, 2, sp("(existence1[1,b,a,4])"), sp("main"), mb.sameIterationInternalMail, missing)
        == gl::DemandBuildResult::NoRule);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
}

TEST(demand_built_rules, a_waiting_demand_is_served_once_the_rule_arrives) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    prepareBlock(ea, mb, false);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier)));
    // The demand is filed while the block does not hold the rule yet.
    gl::SealedPageSet pages;
    pages.bind(&gl::staticMemory());
    const auto seal = [&pages](const std::string& v) {
        return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
    };
    gl::StagedAdmissionValue value;
    const gl::SealedString keyElements[1] = { seal("(in3[a,b,c,4])") };
    value.key = gl::SealedSpan<gl::SealedString>::copyFrom(pages, keyElements, 1);
    mb.admissionKeysAlgebra.push_back(gl::AdmissionKeyAlgebraRecord{
        gl::SealedExpressionWithValidity{ seal("(in3[a,b,marker,4])"), seal("main") }, value });
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    ea.admissionMemory.drainAdmissionKeysAlgebra(mb);
    mb.admissionKeysAlgebra.clear();
    pages.seal();
    pages.freePages();
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // The rule arrives; the next burst's scan serves the waiting demand.
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(kSumRule),
                                                     mb.lbStateInterner.encode("main") });
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    ASSERT_TRUE(mb.nameMap.lookup("(existence1[1,a,b,4])") != 0);
}

TEST(demand_built_rules, analyze_accepts_a_typed_rule_with_an_or_head) {
    gl::tests::ProverFixture ea("Peano");
    const PeanoAnchors anchors;
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    ea.definitions.syncStaticImage();
    const std::string rule = typedOrRule(ea, orCompact);
    gl::DemandBuiltRule parsed;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(rule), sp("(implication9[])"), ea.definitions,
        gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::OrHead);
    ASSERT_EQ(parsed.premiseCount, 3);
    ASSERT_EQ(parsed.boundCount, 8);
    // The anchor slots carry their anchor values, the typed variables none.
    ASSERT_TRUE(gl::equalSpans(parsed.fixedSpan(0), sp("1")) && gl::equalSpans(parsed.fixedSpan(3), sp("4")));
    ASSERT_TRUE(gl::equalSpans(parsed.sliceSpan(parsed.bound[6]), sp("9")) && parsed.fixedSpan(6).len == 0);
    ASSERT_TRUE(gl::equalSpans(parsed.sliceSpan(parsed.head), gl::StrSpan(orCompact)));
    const auto refutations = templatesOf(parsed, gl::DemandBuiltTrigger::Refutation);
    const auto demands = templatesOf(parsed, gl::DemandBuiltTrigger::CaseDemand);
    const auto goals = templatesOf(parsed, gl::DemandBuiltTrigger::Goal);
    ASSERT_EQ(refutations.size(), std::size_t(2));
    ASSERT_TRUE(holds(refutations, "!(preorder[1,4,9,10])") && holds(refutations, "!(preorder[1,4,10,9])"));
    ASSERT_EQ(demands.size(), std::size_t(2));
    ASSERT_TRUE(holds(demands, "(preorder[1,4,9,10])") && holds(demands, "(preorder[1,4,10,9])"));
    ASSERT_TRUE(goals.size() == std::size_t(1) && goals[0] == orCompact);
    // An OR record has no witness template: the operator demands never match it.
    gl::StrSpan values[gl::kDemandBuiltBoundCap];
    ASSERT_FALSE(gl::matchDemandBuiltWitness(parsed, sp("(in3[a,b,marker,4])"), values));
}

TEST(demand_built_rules, a_positive_or_head_is_recognised_and_skipped) {
    gl::tests::ProverFixture ea("Peano");
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    ea.definitions.syncStaticImage();
    const std::string orRule = typedOrRule(ea, orCompact);
    // A positive compiled OR head, also behind a fact premise.
    ASSERT_TRUE(gl::hasPositiveOrHead(gl::StrSpan(orRule), ea.definitions));
    const std::string factRule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10](preorder[1,4,9,10])" + orCompact + "))";
    ASSERT_TRUE(gl::hasPositiveOrHead(gl::StrSpan(factRule), ea.definitions));
    ASSERT_TRUE(ea.rejectedSourceReplay.skipsOrHeadedRule(gl::StrSpan(factRule)));
    // Without the anchor premise (an OR-introduction rule) the rule stays installed.
    const std::string introRule = "(>[9,10](preorder[1,4,9,10])" + orCompact + ")";
    ASSERT_TRUE(gl::hasPositiveOrHead(gl::StrSpan(introRule), ea.definitions));
    ASSERT_FALSE(ea.rejectedSourceReplay.skipsOrHeadedRule(gl::StrSpan(introRule)));
    // An existence head, a negated OR head and a text that is no rule.
    ASSERT_FALSE(gl::hasPositiveOrHead(gl::StrSpan(kSumRule), ea.definitions));
    ASSERT_FALSE(ea.rejectedSourceReplay.skipsOrHeadedRule(gl::StrSpan(kSumRule)));
    ASSERT_FALSE(gl::hasPositiveOrHead(gl::StrSpan(typedOrRule(ea, "!" + orCompact)), ea.definitions));
    ASSERT_FALSE(gl::hasPositiveOrHead(gl::StrSpan(orCompact), ea.definitions));
}

TEST(demand_built_rules, a_fact_premise_is_told_from_the_anchor_and_typings) {
    gl::tests::ProverFixture ea("Peano");
    const gl::StrSpan anchor(ea.anchorInfo.name);
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(=[9,10]))");
    ea.definitions.syncStaticImage();
    const std::string factRule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10](preorder[1,4,10,9])" + orCompact + "))";
    ASSERT_TRUE(gl::hasFactPremise(gl::StrSpan(factRule), anchor));
    // A negated premise is a fact too.
    const std::string negatedRule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9](in[9,1])(>[10](in[10,1])(>[]!(=[9,10])" + orCompact + "))))";
    ASSERT_TRUE(gl::hasFactPremise(gl::StrSpan(negatedRule), anchor));
    // The anchor premise and typings alone, and a text that is no rule.
    ASSERT_FALSE(gl::hasFactPremise(gl::StrSpan(typedOrRule(ea, orCompact)), anchor));
    ASSERT_FALSE(gl::hasFactPremise(gl::StrSpan(orCompact), anchor));
}

TEST(demand_built_rules, or_parameters_ground_over_a_head) {
    char out[gl::kDemandBuiltTextCap];
    const int32_t n = gl::groundOrParameters(sp("!(preorder[u_1,u_2,u_4,u_3])"), sp("(or7[N,+,a,b])"),
        out, gl::kDemandBuiltTextCap);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, n), sp("!(preorder[N,+,b,a])")));
    // Tokens other than parameters are copied; u_ needs digits after it.
    const int32_t m = gl::groundOrParameters(sp("(=[u_2,i0,u_x])"), sp("(or7[N,x])"),
        out, gl::kDemandBuiltTextCap);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, m), sp("(=[x,i0,u_x])")));
}

TEST(demand_built_rules, gated_or_copies_gate_each_disjunct_by_its_complement) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::GatedOrCopyRegistryFixture::clear();
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(=[9,10]))");
    ea.definitions.syncStaticImage();
    const std::string prefix = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10](preorder[1,4,10,9])";
    const std::string factRule = prefix + orCompact + "))";
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltRuleTextCap];
    int32_t lengths[gl::kGatedOrDisjunctCap];
    char gates[gl::kGatedOrDisjunctCap][gl::kDemandBuiltTextCap];
    int32_t gateLengths[gl::kGatedOrDisjunctCap];
    const int32_t n = gl::buildGatedOrCopies(gl::StrSpan(factRule), ea.definitions, copies, lengths,
        gates, gateLengths, gl::kGatedOrDisjunctCap);
    ASSERT_EQ(n, 2);
    // Each copy is the rule with its head behind one disjunct's complement,
    // grounded over the head; together they gate both disjuncts.
    std::vector<std::string> groundGates;
    for (int32_t k = 0; k < n; ++k) {
        char ground[gl::kDemandBuiltTextCap];
        const int32_t g = gl::groundOrParameters(gl::StrSpan(gates[k], gateLengths[k]), gl::StrSpan(orCompact),
            ground, gl::kDemandBuiltTextCap);
        groundGates.push_back(std::string(ground, static_cast<std::size_t>(g)));
        ASSERT_EQ(std::string(copies[k], static_cast<std::size_t>(lengths[k])),
            prefix + "(>[]" + groundGates.back() + orCompact + ")))");
        ASSERT_TRUE(gl::hasPositiveOrHead(gl::StrSpan(copies[k], lengths[k]), ea.definitions));
    }
    ASSERT_TRUE(holds(groundGates, "!(preorder[1,4,9,10])"));
    ASSERT_TRUE(holds(groundGates, "!(=[9,10])") || holds(groundGates, "!(=[10,9])"));
}

TEST(demand_built_rules, gated_rules_register_copies_that_cite_their_original) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::GatedOrCopyRegistryFixture::clear();
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(=[9,10]))");
    ea.definitions.syncStaticImage();
    const std::string factRule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10](preorder[1,4,10,9])" + orCompact + "))";
    ASSERT_TRUE(ea.rejectedSourceReplay.gatesOrHeadedRule(gl::StrSpan(factRule)));
    // Typings alone stay eager; so does a rule without the anchor premise.
    ASSERT_FALSE(ea.rejectedSourceReplay.gatesOrHeadedRule(gl::StrSpan(typedOrRule(ea, orCompact))));
    ASSERT_FALSE(ea.rejectedSourceReplay.gatesOrHeadedRule(
        gl::StrSpan("(>[9,10](preorder[1,4,10,9])" + orCompact + ")")));
    const gl::GatedOrCopyRegistry& registry = gl::GatedOrCopyRegistry::instance();
    ASSERT_FALSE(registry.hasCopies());
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltRuleTextCap];
    int32_t lengths[gl::kGatedOrDisjunctCap];
    ea.body.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const int32_t n = ea.rejectedSourceReplay.gatedOrCopies(ea.body, gl::StrSpan(factRule), sp("(implication9[])"),
        copies, lengths, gl::kGatedOrDisjunctCap);
    ASSERT_EQ(n, 2);
    ASSERT_TRUE(registry.hasCopies());
    for (int32_t k = 0; k < n; ++k) {
        const int32_t entry = registry.find(gl::StrSpan(copies[k], lengths[k]));
        ASSERT_TRUE(entry >= 0);
        ASSERT_TRUE(gl::equalSpans(registry.originalSpan(entry), gl::StrSpan(factRule)));
        ASSERT_TRUE(gl::equalSpans(registry.carrierSpan(entry), sp("(implication9[])")));
        ASSERT_TRUE(registry.gateSpan(entry).len > 0);
    }
    // The original is no copy; a second registration adds nothing.
    ASSERT_EQ(registry.find(gl::StrSpan(factRule)), -1);
    ASSERT_FALSE(gl::GatedOrCopyRegistry::instance().add(gl::StrSpan(copies[0], lengths[0]),
        gl::StrSpan(factRule), registry.gateSpan(registry.find(gl::StrSpan(copies[0], lengths[0]))),
        sp("(implication9[])")));
    gl::tests::GatedOrCopyRegistryFixture::clear();
}

TEST(demand_built_rules, a_gated_rule_parses_with_one_case_template_per_disjunct) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::GatedOrCopyRegistryFixture::clear();
    const PeanoAnchors anchors;
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,11])!(=[9,11]))");
    ea.definitions.syncStaticImage();
    // 10 is held by the premise alone.
    const std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10,11](in3[9,10,11,4])" + orCompact + "))";
    gl::DemandBuiltRule parsed;
    ASSERT_TRUE(gl::analyzeGatedOrRule(gl::StrSpan(rule), sp("(implication9[])"), ea.definitions,
        gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsed));
    ASSERT_EQ(parsed.premiseCount, 2);
    ASSERT_EQ(parsed.boundCount, 9);
    ASSERT_TRUE(gl::equalSpans(parsed.fixedSpan(3), sp("4")));
    ASSERT_EQ(parsed.fixedSpan(7).len, 0);
    const auto cases = templatesOf(parsed, gl::DemandBuiltTrigger::CaseDemand);
    ASSERT_EQ(cases.size(), std::size_t(2));
    ASSERT_TRUE(holds(cases, "(preorder[1,4,9,11])"));
    ASSERT_TRUE(holds(cases, "(=[9,11])") || holds(cases, "(=[11,9])"));
    // A partial match binds the slots and the named variables, not 10.
    int32_t preorder = -1;
    for (int32_t t = 0; t < parsed.triggerCount; ++t)
        if (gl::equalSpans(parsed.triggerSpan(t), sp("(preorder[1,4,9,11])"))) preorder = t;
    StrSpanArray values;
    bool found[gl::kDemandBuiltBoundCap] = {};
    ASSERT_TRUE(gl::matchDemandBuiltTemplatePartial(parsed, preorder, sp("(preorder[1,4,a,c])"),
        values.spans, found));
    ASSERT_TRUE(found[0] && found[6] && found[8] && !found[7]);
    ASSERT_TRUE(gl::equalSpans(values.spans[6], sp("a")) && gl::equalSpans(values.spans[8], sp("c")));
    // A slot that holds another value, or another polarity: no match.
    ASSERT_FALSE(gl::matchDemandBuiltTemplatePartial(parsed, preorder, sp("(preorder[2,4,a,c])"),
        values.spans, found));
    ASSERT_FALSE(gl::matchDemandBuiltTemplatePartial(parsed, preorder, sp("!(preorder[1,4,a,c])"),
        values.spans, found));
    // The registry keeps one record per rule text, in rule-text order.
    gl::GatedOrCopyRegistry& registry = gl::GatedOrCopyRegistry::instance();
    ASSERT_TRUE(registry.addRule(parsed));
    ASSERT_FALSE(registry.addRule(parsed));
    ASSERT_EQ(registry.ruleCount(), 1);
    int32_t order[1];
    ASSERT_EQ(registry.orderedRules(order, registry.ruleCount()), 1);
    ASSERT_TRUE(gl::equalSpans(registry.ruleAt(order[0]).textSpan(), gl::StrSpan(rule)));
    gl::tests::GatedOrCopyRegistryFixture::clear();
}

// A gated rule of ten premises, the anchor premise, a premise binding three
// variables and eight premises over them, parses like a short one
// (D-1107).
TEST(demand_built_rules, a_gated_rule_of_ten_premises_parses) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::GatedOrCopyRegistryFixture::clear();
    const PeanoAnchors anchors;
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,11])!(=[9,11]))");
    ea.definitions.syncStaticImage();
    std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name + "[1,2,3,4,5,6])(>[9,10,11](in3[9,10,11,4])";
    const char* more[8] = { "(in3[9,10,11,1])", "(in3[9,10,11,2])", "(in3[9,10,11,3])", "(in3[9,10,11,5])",
        "(in3[9,10,11,6])", "(in3[10,9,11,4])", "(in3[11,10,9,4])", "(in3[9,11,10,4])" };
    for (const char* premise : more) rule += std::string("(>[]") + premise;
    rule += orCompact + std::string(10, ')');
    gl::DemandBuiltRule parsed;
    ASSERT_TRUE(gl::analyzeGatedOrRule(gl::StrSpan(rule), sp("(implication9[])"), ea.definitions,
        gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsed));
    ASSERT_EQ(parsed.premiseCount, 10);
    ASSERT_EQ(parsed.boundCount, 9);
    ASSERT_TRUE(gl::equalSpans(parsed.sliceSpan(parsed.premises[9]), sp("(in3[9,11,10,4])")));
    const auto cases = templatesOf(parsed, gl::DemandBuiltTrigger::CaseDemand);
    ASSERT_EQ(cases.size(), std::size_t(2));
    ASSERT_TRUE(holds(cases, "(preorder[1,4,9,11])"));
    gl::tests::GatedOrCopyRegistryFixture::clear();
}

// A typed OR rule of nine premises, the anchor premise and eight typings,
// gets its demand-built analysis like a short one
// (D-1107): the OR's two disjuncts name all eight
// typed variables.
TEST(demand_built_rules, a_typed_or_rule_of_nine_premises_is_analysed) {
    gl::tests::ProverFixture ea("Peano");
    const PeanoAnchors anchors;
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    gl::LogicalEntity orWide;
    orWide.category = "or";
    orWide.signature = "(orWide94[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])";
    orWide.arity = 8;
    orWide.elements = { "(wideA94[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])",
                        "(wideB94[u_1,u_2,u_3,u_4,u_5,u_6,u_7,u_8])" };
    compiled["orWide94"] = orWide;
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    for (int32_t v = 9; v <= 16; ++v)
        rule += "(>[" + std::to_string(v) + "](in[" + std::to_string(v) + ",1])";
    rule += "(orWide94[9,10,11,12,13,14,15,16])" + std::string(9, ')');
    gl::DemandBuiltRule parsed;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(rule), sp("(implication9[])"), ea.definitions,
        gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::OrHead);
    ASSERT_EQ(parsed.premiseCount, 9);
    ASSERT_EQ(parsed.boundCount, 14);
    ASSERT_TRUE(gl::equalSpans(parsed.textSpan(), gl::StrSpan(rule)));
    const auto cases = templatesOf(parsed, gl::DemandBuiltTrigger::CaseDemand);
    ASSERT_EQ(cases.size(), std::size_t(2));
    ASSERT_TRUE(holds(cases, "(wideA94[9,10,11,12,13,14,15,16])"));
    ASSERT_TRUE(holds(cases, "(wideB94[9,10,11,12,13,14,15,16])"));
    ASSERT_TRUE(holds(templatesOf(parsed, gl::DemandBuiltTrigger::Refutation),
        "!(wideA94[9,10,11,12,13,14,15,16])"));
}

TEST(demand_built_rules, an_and_disjunct_adds_the_refuters_of_its_conjuncts) {
    gl::tests::ProverFixture ea("Peano");
    const PeanoAnchors anchors;
    const std::string less = ea.structuralCompiler.compileExpression("(&(preorder[1,4,9,10])!(=[9,10]))");
    const std::string greater = ea.structuralCompiler.compileExpression("(&(preorder[1,4,10,9])!(=[10,9]))");
    ea.supportingRuleCompiler.compileConjunctionRefutations();
    const std::string orCompact = ea.structuralCompiler.compileExpression(
        "!(&(&!" + less + "!(=[9,10]))!" + greater + ")");
    ea.definitions.syncStaticImage();
    gl::DemandBuiltRule parsed;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(typedOrRule(ea, orCompact)), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsed));
    const auto refutations = templatesOf(parsed, gl::DemandBuiltTrigger::Refutation);
    // The disjuncts' complements and, through the and disjuncts' refutation
    // compacts, their conjuncts' complements.
    ASSERT_TRUE(holds(refutations, "!" + less) && holds(refutations, "!" + greater));
    ASSERT_TRUE(holds(refutations, "!(preorder[1,4,9,10])") && holds(refutations, "!(preorder[1,4,10,9])"));
    ASSERT_TRUE(holds(refutations, "(=[9,10])") || holds(refutations, "(=[10,9])"));
    ASSERT_TRUE(holds(refutations, "!(=[9,10])") || holds(refutations, "!(=[10,9])"));
    ASSERT_TRUE(holds(templatesOf(parsed, gl::DemandBuiltTrigger::CaseDemand), less));
    ASSERT_EQ(templatesOf(parsed, gl::DemandBuiltTrigger::Goal).size(), std::size_t(1));
}

TEST(demand_built_rules, analyze_rejects_or_heads_outside_the_criterion) {
    gl::tests::ProverFixture ea("Peano");
    const PeanoAnchors anchors;
    gl::DemandBuiltRule parsed;
    const auto accepts = [&](const std::string& rule) {
        return gl::analyzeDemandBuiltRule(gl::StrSpan(rule), sp("(implication9[])"), ea.definitions,
            gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsed);
    };
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    const std::string pairOr =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    ea.definitions.syncStaticImage();
    // One typed variable: a single-variable typed OR rule stays eager.
    const std::string singleOr = ea.structuralCompiler.compileExpression("!(&!(=[9,2])!(preorder[1,4,2,9]))");
    ea.definitions.syncStaticImage();
    ASSERT_FALSE(accepts("(>[1,2,3,4,5,6]" + anchor + "(>[9](in[9,1])" + singleOr + "))"));
    // A disjunct that does not name every typed variable.
    const std::string partialOr = ea.structuralCompiler.compileExpression("!(&!(=[9,2])!(preorder[1,4,9,10]))");
    ea.definitions.syncStaticImage();
    ASSERT_FALSE(accepts(typedOrRule(ea, partialOr)));
    // A premise other than a typing.
    ASSERT_FALSE(accepts("(>[1,2,3,4,5,6]" + anchor + "(>[9](in[9,1])(>[10](in2[10,1,3])" + pairOr + ")))"));
    // A typing set that is neither an anchor slot nor an anchor argument.
    ASSERT_FALSE(accepts("(>[1,2,3,4,5,6]" + anchor + "(>[7](in[7,1])(>[9](in[9,7])(>[10](in[10,1])"
        + pairOr + "))))"));
    // A block without anchor arguments.
    ASSERT_FALSE(gl::analyzeDemandBuiltRule(gl::StrSpan(typedOrRule(ea, pairOr)), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 0, parsed));
    ASSERT_TRUE(accepts(typedOrRule(ea, pairOr)));
}

TEST(demand_built_rules, an_or_trigger_matches_concrete_statements_only) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const PeanoAnchors anchors;
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    ea.definitions.syncStaticImage();
    gl::DemandBuiltRule parsed;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(typedOrRule(ea, orCompact)), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsed));
    int32_t refutation = -1;
    for (int32_t t = 0; t < parsed.triggerCount; ++t)
        if (gl::equalSpans(parsed.triggerSpan(t), sp("!(preorder[1,4,9,10])"))) refutation = t;
    ASSERT_TRUE(refutation >= 0);
    gl::StrSpan values[gl::kDemandBuiltBoundCap];
    ASSERT_TRUE(gl::matchDemandBuiltTemplate(parsed, refutation, sp("!(preorder[1,4,a,b])"), values));
    ASSERT_TRUE(gl::equalSpans(values[6], sp("a")) && gl::equalSpans(values[7], sp("b")));
    ASSERT_TRUE(gl::equalSpans(values[0], sp("1")) && gl::equalSpans(values[3], sp("4")));
    // Another anchor operator, the other polarity, a template argument,
    // another arity, another core.
    ASSERT_FALSE(gl::matchDemandBuiltTemplate(parsed, refutation, sp("!(preorder[1,5,a,b])"), values));
    ASSERT_FALSE(gl::matchDemandBuiltTemplate(parsed, refutation, sp("(preorder[1,4,a,b])"), values));
    ASSERT_FALSE(gl::matchDemandBuiltTemplate(parsed, refutation, sp("!(preorder[1,4,u_a,b])"), values));
    ASSERT_FALSE(gl::matchDemandBuiltTemplate(parsed, refutation, sp("!(preorder[1,4,a])"), values));
    ASSERT_FALSE(gl::matchDemandBuiltTemplate(parsed, refutation, sp("!(in2[1,a,b])"), values));
    // The matched values instantiate the firing's premises and head.
    ASSERT_TRUE(gl::matchDemandBuiltTemplate(parsed, refutation, sp("!(preorder[1,4,a,b])"), values));
    char out[gl::kDemandBuiltTextCap];
    const int32_t anchorLength = gl::instantiateDemandBuiltPart(parsed, parsed.premises[0], values, out,
                                                                gl::kDemandBuiltTextCap);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, anchorLength),
        gl::StrSpan("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])")));
    const int32_t typingLength = gl::instantiateDemandBuiltPart(parsed, parsed.premises[2], values, out,
                                                                gl::kDemandBuiltTextCap);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, typingLength), sp("(in[b,1])")));
    const int32_t headLength = gl::instantiateDemandBuiltPart(parsed, parsed.head, values, out,
                                                              gl::kDemandBuiltTextCap);
    const std::string head(out, static_cast<std::size_t>(headLength));
    ASSERT_TRUE(head.find("[1,4,a,b]") != std::string::npos || head.find("[1,4,b,a]") != std::string::npos);
    // The registry recognises a premise that could match the OR head.
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    registry.add(parsed);
    const std::string core = orCompact.substr(0, orCompact.find('['));
    ASSERT_TRUE(registry.citesHead(gl::StrSpan(core + "[u_1,u_4,x,y])")));
    ASSERT_TRUE(registry.citesHead(gl::StrSpan(core + "[n,f,x,y])")));
    ASSERT_FALSE(registry.citesHead(gl::StrSpan(core + "[u_1,u_5,x,y])")));
}

TEST(demand_built_rules, rename_maps_every_argument_and_writes_the_complement_on_request) {
    const gl::StrSpan from[3] = { sp("u_1"), sp("u_3"), sp("u_4") };
    const gl::StrSpan to[3] = { sp("1"), sp("9"), sp("10") };
    char out[gl::kDemandBuiltTextCap];
    int32_t length = 0;
    ASSERT_TRUE(gl::demandBuiltRename(sp("(preorder[u_1,u_1,u_3,u_4])"), from, to, 3, false, out,
                                      gl::kDemandBuiltTextCap, length));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, length), sp("(preorder[1,1,9,10])")));
    ASSERT_TRUE(gl::demandBuiltRename(sp("(=[u_3,u_4])"), from, to, 3, true, out, gl::kDemandBuiltTextCap, length));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, length), sp("!(=[9,10])")));
    ASSERT_TRUE(gl::demandBuiltRename(sp("!(=[u_3,u_4])"), from, to, 3, true, out, gl::kDemandBuiltTextCap, length));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, length), sp("(=[9,10])")));
    ASSERT_TRUE(gl::demandBuiltRename(sp("!(=[u_3,u_4])"), from, to, 3, false, out, gl::kDemandBuiltTextCap, length));
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, length), sp("!(=[9,10])")));
    // A token without a target, and a nested argument: the renaming does not cover them.
    ASSERT_FALSE(gl::demandBuiltRename(sp("(preorder[u_1,u_2,u_3,u_4])"), from, to, 3, false, out,
                                       gl::kDemandBuiltTextCap, length));
    ASSERT_FALSE(gl::demandBuiltRename(sp("(f[u_1,(g[u_3])])"), from, to, 3, false, out,
                                       gl::kDemandBuiltTextCap, length));
}

namespace {

/// A block on the Peano anchor holding the typed OR rule over a two-preorder
/// OR at main: the anchor fact, the carrier and the typings of @p typed are
/// known there. Returns the rule text.
std::string prepareOrBlock(gl::tests::ProverFixture& ea, gl::Memory& mb,
                           const std::vector<std::string>& typed, bool holdRule) {
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    ea.definitions.syncStaticImage();
    const std::string rule = typedOrRule(ea, orCompact);
    const int level = 0;
    std::vector<std::string> known = { anchor, "(implication9[])" };
    for (const std::string& value : typed) known.push_back("(in[" + value + ",1])");
    for (const std::string& text : known) {
        const gl::NameId id = mb.nameMap.encode(text);
        mb.intKnownStatements.insert(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, &level, 1);
    }
    if (holdRule)
        mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                         mb.lbStateInterner.encode("main") });
    return rule;
}

/// Make @p text known at main and return its packed key.
int64_t knowAtMain(gl::Memory& mb, const std::string& text) {
    const int level = 0;
    const gl::NameId id = mb.nameMap.encode(text);
    mb.intKnownStatements.insert(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, gl::StatementFlags{ true, false });
    mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, &level, 1);
    return gl::packStatementKey(id, gl::NameMap::MAIN_ID);
}

/// The instance text of the OR head over @p left and @p right.
std::string orInstance(const std::string& rule, const std::string& left, const std::string& right) {
    const std::size_t start = rule.rfind("(or");
    const std::string core = rule.substr(start, rule.find('[', start) - start);
    return core + "[1,4," + left + "," + right + "])";
}

}

TEST(demand_built_rules, shape_and_registry_probes_recognise_or_triggers) {
    ASSERT_TRUE(gl::demandBuiltSameShape(sp("!(preorder[1,4,9,10])"), sp("!(preorder[1,4,a,b])")));
    ASSERT_FALSE(gl::demandBuiltSameShape(sp("!(preorder[1,4,9,10])"), sp("(preorder[1,4,a,b])")));
    ASSERT_FALSE(gl::demandBuiltSameShape(sp("!(preorder[1,4,9,10])"), sp("!(preorder[1,a,b])")));
    ASSERT_FALSE(gl::demandBuiltSameShape(sp("(=[9,10])"), sp("(in[9,10])")));
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    ASSERT_FALSE(registry.hasOrRules());
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, {}, false);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    ASSERT_TRUE(registry.hasOrRules());
    const gl::DemandBuiltRule* found = registry.find(gl::StrSpan(rule));
    ASSERT_TRUE(found != nullptr && found->kind == gl::DemandBuiltKind::OrHead);
    ASSERT_TRUE(registry.find(sp("(>[1](in[1,u_1])(in[1,u_1]))")) == nullptr);
    ASSERT_TRUE(gl::demandBuiltHasTrigger(*found, sp("!(preorder[1,4,x,y])"), gl::DemandBuiltTrigger::Refutation));
    ASSERT_FALSE(gl::demandBuiltHasTrigger(*found, sp("(preorder[1,4,x,y])"), gl::DemandBuiltTrigger::Refutation));
    ASSERT_TRUE(gl::demandBuiltHasTrigger(*found, sp("(preorder[1,4,x,y])"), gl::DemandBuiltTrigger::CaseDemand));
    ASSERT_TRUE(registry.hasOrTrigger(sp("!(preorder[1,4,x,y])"), gl::DemandBuiltTrigger::Refutation));
    ASSERT_FALSE(registry.hasOrTrigger(sp("!(in[x,1])"), gl::DemandBuiltTrigger::Refutation));
}

TEST(demand_built_rules, a_refuting_fact_builds_both_or_instances_of_its_pair) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, { "a", "b" }, true);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    // An unrelated row is no event; the refuter is.
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "(in2[a,b,3])"));
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 0);
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "!(preorder[1,4,a,b])"));
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 0);
    // The refuter refutes a disjunct of the instance over (a, b) and of the one
    // over (b, a): the eager rule fires both.
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 2);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "b")) != 0);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "b", "a")) != 0);
    ASSERT_TRUE(mb.deferredOrWaiting.empty());
}

TEST(demand_built_rules, a_refuter_with_an_untyped_value_waits_for_its_typing) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, { "a" }, true);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "!(preorder[1,4,a,c])"));
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    const gl::NameId typing = mb.nameMap.lookup("(in[c,1])");
    ASSERT_TRUE(typing != 0 && mb.deferredOrWaiting.lookup(static_cast<int32_t>(typing)) != 0);
    // The typing arrives: it is staged as the awaited premise and re-offers
    // the refuter, which now builds both instances.
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "(in[c,1])"));
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 2);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "c")) != 0);
    ASSERT_TRUE(mb.deferredOrWaiting.empty());
}

TEST(demand_built_rules, a_newly_held_or_rule_stages_the_known_refuters) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, { "a", "b" }, false);
    const int64_t refuter = knowAtMain(mb, "!(preorder[1,4,a,b])");
    knowAtMain(mb, "(in2[a,b,3])");
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    // Without the rule held, the drain builds nothing and nothing waits.
    gl::StatementArrivals::stageDeferredOrEvent(mb, refuter);
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    ASSERT_TRUE(mb.deferredOrWaiting.empty());
    // The rule arrives: the scan stages the known refuter only.
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    ea.rejectedSourceReplay.stageExistingDeferredOrEvents(mb, gl::StrSpan(rule));
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    ASSERT_EQ(mb.pendingDeferredOrEvents[0], refuter);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 2);
}

TEST(demand_built_rules, or_rules_are_visited_in_rule_text_order) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const PeanoAnchors anchors;
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    gl::DemandBuiltRule sum;
    ASSERT_TRUE(analyze(ea.definitions, kSumRule, anchors.spans, 6, sum));
    const std::string pairOr =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    const std::string swappedOr =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,10,9])!(=[9,10]))");
    ea.definitions.syncStaticImage();
    gl::DemandBuiltRule first;
    gl::DemandBuiltRule second;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(typedOrRule(ea, pairOr)), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, first));
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(typedOrRule(ea, swappedOr)), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, second));
    const bool firstSmaller = gl::compareSpans(first.textSpan(), second.textSpan()) < 0;
    registry.add(firstSmaller ? second : first);
    registry.add(sum);
    registry.add(firstSmaller ? first : second);
    int32_t order[gl::kDemandBuiltInlineRules];
    ASSERT_EQ(registry.orderedOrRules(order, 1), 1);   // the scan stops at the count it is given
    ASSERT_EQ(registry.orderedOrRules(order, 2), 1);
    ASSERT_EQ(registry.orderedOrRules(order, registry.count()), 2);
    ASSERT_TRUE(gl::compareSpans(registry.at(order[0]).textSpan(), registry.at(order[1]).textSpan()) < 0);
    ASSERT_TRUE(registry.at(order[0]).kind == gl::DemandBuiltKind::OrHead);
}

TEST(demand_built_rules, a_goal_equal_to_an_instance_builds_that_instance) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, { "a", "b" }, false);
    // The goal is filed before the block holds the rule.
    const gl::NameId goalId = mb.nameMap.encode(orInstance(rule, "a", "b"));
    const int64_t goal = gl::packStatementKey(goalId, gl::NameMap::MAIN_ID);
    mb.intToBeProved.assignSet(goal, nullptr, 0);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    ea.rejectedSourceReplay.stageExistingDeferredOrEvents(mb, gl::StrSpan(rule));
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    ASSERT_EQ(mb.pendingDeferredOrEvents[0], goal);
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    // Only the goal's own instance.
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "b", "a")) == 0);
}

// A registered OR head's instance is a free disjunction: the head's core and
// arity, the anchor values at its anchor positions and one value per typed
// variable, compared without `u_` (D-727).
TEST(demand_built_rules, a_free_disjunction_is_an_instance_of_a_registered_or_head) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, { "a", "b" }, true);
    const gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    const std::string instance = orInstance(rule, "a", "b");
    // Nothing registered: nothing is free.
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(instance), mb));
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(instance), mb));
    const std::string core = instance.substr(0, instance.find('['));
    const std::string uForm = core + "[u_1,u_4,a,b])";
    const std::string otherAnchor = core + "[2,4,a,b])";
    const std::string otherArity = core + "[1,4,a])";
    const std::string negated = "!" + instance;
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(uForm), mb));
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(otherAnchor), mb));
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(otherArity), mb));
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(negated), mb));
    ASSERT_FALSE(registry.isFreeDisjunction(sp("(preorder[1,4,a,b])"), mb));
}

TEST(demand_built_rules, is_free_disjunction_recognizes_disguised_or_by_disjunct_leaves) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, { "a", "b" }, true);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));

    const std::string orAlt =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,11,12]))");
    const std::string core = orAlt.substr(0, orAlt.find('['));
    const std::string disguisedAB = core + "[1,4,a,b,b,a])";
    const std::string disguisedBA = core + "[1,4,b,a,a,b])";
    const std::string nonFree = core + "[1,4,a,b,c,d])";

    const gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    // Without definitions, wrapper mismatch misses disguised forms.
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(disguisedAB), mb));
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(disguisedBA), mb));
    // With definitions, matching disjunct leaf sets (either permutation) are recognized as free.
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(disguisedAB), mb, &ea.definitions));
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(disguisedBA), mb, &ea.definitions));
    // Non-matching leaf bindings stay non-free.
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(nonFree), mb, &ea.definitions));
}

TEST(demand_built_rules, is_free_disjunction_respects_burst_start_boundary) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    gl::Memory otherMb;
    otherMb.nameMap.encode("main");
    const gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    const int32_t before = registry.count();
    const std::string rule = prepareOrBlock(ea, mb, { "a", "b" }, true);
    const std::string instance = orInstance(rule, "a", "b");
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));

    // During a fused burst starting at `before`, a newly registered OR rule on
    // another block stays invisible to `otherMb` until `otherMb` holds it.
    gl::WorkerContext::setBurstStartDemandBuiltCount(before);
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(instance), otherMb));
    otherMb.lbStateInterner.encode(gl::StrSpan(rule));
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(instance), otherMb));

    gl::WorkerContext::setBurstStartDemandBuiltCount(-1);
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(instance), otherMb));
}

// A case demand builds a free disjunction only when the induction hypothesis
// or a rule concluding an open goal files it; another rule's demand builds
// nothing (D-727, D-1224).
TEST(demand_built_rules, only_a_hypothesis_case_demand_builds_the_instances_of_its_disjunct) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, { "a", "b" }, true);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    // No OR head has such a disjunct: nothing.
    ea.rejectedSourceReplay.buildDemandedOrCaseInstances(mb, sp("(in2[a,b,3])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // Another rule's demand for the disjunct a <= b: nothing.
    const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,b])"), std::string("main"));
    const int level[] = { 0 };
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand,
        mb.ruleInterner.encode("(>[]dummy(d[1]))"), level, 1, mb.ruleInterner, arena);
    ea.rejectedSourceReplay.buildDemandedOrCaseInstances(mb, sp("(preorder[1,4,a,b])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // The hypothesis's demand for it: the instance over (a, b) and the one
    // over (b, a).
    mb.recursionAuxyImplId = mb.ruleInterner.encode("(>[]hypothesis(h[1]))");
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand, mb.recursionAuxyImplId,
        nullptr, 0, mb.ruleInterner, arena);
    ea.rejectedSourceReplay.buildDemandedOrCaseInstances(mb, sp("(preorder[1,4,a,b])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 2);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "b")) != 0);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "b", "a")) != 0);
}

TEST(demand_built_rules, a_stored_hypothesis_case_demand_is_served_once_the_rule_arrives) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, { "a", "b", "c" }, false);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    mb.recursionAuxyImplId = mb.ruleInterner.encode("(>[]hypothesis(h[1]))");
    const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,b])"), std::string("main"));
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand, mb.recursionAuxyImplId,
        nullptr, 0, mb.ruleInterner, arena);
    // Another rule's stored demand is never served.
    const int64_t ordinary = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,c])"), std::string("main"));
    const int level[] = { 0 };
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, ordinary,
        mb.ruleInterner.encode("(>[]dummy(d[1]))"), level, 1, mb.ruleInterner, arena);
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    // Without the rule held the demand builds nothing; once held, the
    // next burst's re-offer builds both instances of the hypothesis's demand.
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 2);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "c")) == 0);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "c", "a")) == 0);
}

// Both a ground `u_`-prefixed open-goal rule demand and a variable-headed
// open-goal rule demand (D-1056) build matching deferred `OrHead` instances via
// `buildDemandedOrCaseInstances`, while ordinary non-goal demands build nothing
// (D-1224, I-381).
TEST(demand_built_rules, goal_rule_case_demand_builds_deferred_or_head_instances) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, { "a", "b", "c", "d" }, true);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int level[] = { 0 };
    const int32_t before = mb.sameIterationInternalMail.statements_.count();

    // Ordinary non-goal demand builds nothing.
    const int64_t nonGoalDemand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,d])"), std::string("main"));
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, nonGoalDemand,
        mb.ruleInterner.encode("(>[]dummy(d[1]))"), level, 1, mb.ruleInterner, arena);
    ea.rejectedSourceReplay.buildDemandedOrCaseInstances(mb, sp("(preorder[1,4,a,d])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "d")) == 0);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "d", "a")) == 0);

    // Ground `u_`-prefixed rule concluding an open goal builds both matching OR instances.
    const gl::NameId groundGoalId = mb.nameMap.encode("(goal94[a,c])");
    mb.intToBeProved.assignSet(gl::packStatementKey(groundGoalId, gl::NameMap::MAIN_ID), nullptr, 0);
    const int64_t groundGoalDemand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,c])"), std::string("main"));
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, groundGoalDemand,
        mb.ruleInterner.encode("(>[](preorder[u_1,u_4,u_a,u_c])(goal94[u_a,u_c]))"),
        level, 1, mb.ruleInterner, arena);
    ea.rejectedSourceReplay.buildDemandedOrCaseInstances(mb, sp("(preorder[1,4,a,c])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 2);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "c")) != 0);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "c", "a")) != 0);

    // Variable-headed rule (D-1056) with known companion premise `(in[b,1])`
    // and open goal `(in2[b,b,3])` builds both matching OR instances.
    mb.intEncodedStatements.push_back(gl::encodeExpression(sp("(in[b,1])"), sp("main"), mb.nameMap));
    const gl::NameId varGoalId = mb.nameMap.encode("(in2[b,b,3])");
    mb.intToBeProved.assignSet(gl::packStatementKey(varGoalId, gl::NameMap::MAIN_ID), nullptr, 0);
    const int64_t varGoalDemand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,b])"), std::string("main"));
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, varGoalDemand,
        mb.ruleInterner.encode("(>[1](in[1,u_1])(>[](preorder[u_1,u_4,u_a,1])(in2[1,u_b,u_3])))"),
        level, 1, mb.ruleInterner, arena);
    ea.rejectedSourceReplay.buildDemandedOrCaseInstances(mb, sp("(preorder[1,4,a,b])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 4);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "b")) != 0);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "b", "a")) != 0);
}

// A stored open-goal rule demand is served once a deferred `OrHead` rule
// arrives in `buildWaitingInstances`, while a stored ordinary non-goal demand
// stays unbuilt (D-1224, I-381).
TEST(demand_built_rules, stored_goal_rule_case_demand_is_served_once_deferred_or_rule_arrives) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, { "a", "b", "c" }, false);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int level[] = { 0 };

    const gl::NameId goalId = mb.nameMap.encode("(goal94[a,b])");
    mb.intToBeProved.assignSet(gl::packStatementKey(goalId, gl::NameMap::MAIN_ID), nullptr, 0);
    const int64_t goalDemand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,b])"), std::string("main"));
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, goalDemand,
        mb.ruleInterner.encode("(>[](preorder[u_1,u_4,u_a,u_b])(goal94[u_a,u_b]))"),
        level, 1, mb.ruleInterner, arena);

    const int64_t ordinary = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,c])"), std::string("main"));
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, ordinary,
        mb.ruleInterner.encode("(>[]dummy(d[1]))"), level, 1, mb.ruleInterner, arena);

    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);

    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 2);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "b")) != 0);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "b", "a")) != 0);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "c")) == 0);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "c", "a")) == 0);
}

namespace {

/// A theorem rule of the Peano anchor: 9 typed, 10 constrained by
/// @p boundPremise, and @p head (by default the sum's totality over 9 and 10).
std::string boundRule(const gl::tests::ProverFixture& ea, const std::string& boundPremise,
                      const std::string& head = "(existence1[1,9,10,4])") {
    return "(>[1,2,3,4,5,6](" + ea.anchorInfo.name + "[1,2,3,4,5,6])(>[9](in[9,1])(>[10]" + boundPremise
        + head + ")))";
}

/// Whether the Peano block's anchor arguments admit @p rule as demand-built.
bool acceptsBound(const gl::tests::ProverFixture& ea, const std::string& rule, gl::DemandBuiltRule& parsed) {
    const PeanoAnchors anchors;
    return gl::analyzeDemandBuiltRule(gl::StrSpan(rule), sp("(implication9[])"), ea.definitions,
        gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsed);
}

}

TEST(demand_built_rules, analyze_accepts_a_relation_bounded_theorem_rule) {
    gl::tests::ProverFixture ea("Peano");
    gl::DemandBuiltRule rule;
    ASSERT_TRUE(acceptsBound(ea, boundRule(ea, "(preorder[1,4,6,10])"), rule));
    ASSERT_TRUE(rule.kind == gl::DemandBuiltKind::OperatorWitness);
    ASSERT_EQ(rule.premiseCount, 3);
    ASSERT_EQ(rule.boundCount, 8);
    ASSERT_TRUE(gl::equalSpans(rule.witnessSpan(), sp("(in3[9,10,marker,4])")));
    // Binder order: the slots carry their anchor values, the constrained
    // variables none.
    ASSERT_TRUE(gl::equalSpans(rule.fixedSpan(3), sp("4")));
    ASSERT_TRUE(gl::equalSpans(rule.sliceSpan(rule.bound[7]), sp("10")) && rule.fixedSpan(7).len == 0);
    gl::StrSpan values[gl::kDemandBuiltBoundCap];
    ASSERT_TRUE(gl::matchDemandBuiltWitness(rule, sp("(in3[a,b,marker,4])"), values));
    ASSERT_TRUE(gl::equalSpans(values[3], sp("4")) && gl::equalSpans(values[6], sp("a"))
        && gl::equalSpans(values[7], sp("b")));
    // A slot holds its anchor value only.
    ASSERT_FALSE(gl::matchDemandBuiltWitness(rule, sp("(in3[a,b,marker,5])"), values));
    ASSERT_TRUE(gl::matchDemandBuiltWitness(rule, sp("(in3[a,b,marker,4])"), values));
    char out[gl::kDemandBuiltTextCap];
    const int32_t boundLength = gl::instantiateDemandBuiltPart(rule, rule.premises[2], values, out,
                                                               gl::kDemandBuiltTextCap);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, boundLength), sp("(preorder[1,4,6,b])")));
    const int32_t headLength = gl::instantiateDemandBuiltPart(rule, rule.head, values, out,
                                                              gl::kDemandBuiltTextCap);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(out, headLength), sp("(existence1[1,a,b,4])")));
}

TEST(demand_built_rules, analyze_rejects_relation_bounds_outside_the_criterion) {
    gl::tests::ProverFixture ea("Peano");
    gl::DemandBuiltRule rule;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    // A symmetric relation.
    ASSERT_FALSE(acceptsBound(ea, boundRule(ea, "(=[6,10])"), rule));
    // A relation premise holding two variables.
    ASSERT_FALSE(acceptsBound(ea, "(>[1,2,3,4,5,6]" + anchor + "(>[9,10](preorder[1,4,9,10])"
        "(existence1[1,9,10,4])))", rule));
    // A negated bound.
    ASSERT_FALSE(acceptsBound(ea, boundRule(ea, "!(preorder[1,4,6,10])"), rule));
    // A variable both typed and bounded.
    ASSERT_FALSE(acceptsBound(ea, "(>[1,2,3,4,5,6]" + anchor + "(>[9](in[9,1])(>[10](in[10,1])"
        "(>[](preorder[1,4,6,10])(existence1[1,9,10,4])))))", rule));
    // An operator in place of the relation.
    ASSERT_FALSE(acceptsBound(ea, boundRule(ea, "(in3[6,6,10,4])"), rule));
    // The variable outside the relation's inputs.
    ASSERT_FALSE(acceptsBound(ea, boundRule(ea, "(preorder[10,4,6,1])"), rule));
    // An OR head: relation bounds serve the operator totality only.
    const std::string pairOr =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    ea.definitions.syncStaticImage();
    ASSERT_FALSE(acceptsBound(ea, boundRule(ea, "(preorder[1,4,6,10])", pairOr), rule));
    ASSERT_TRUE(acceptsBound(ea, boundRule(ea, "(preorder[1,4,6,10])"), rule));
}

TEST(demand_built_rules, a_relation_bounded_demand_builds_once_the_bound_is_known) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const std::string rule = boundRule(ea, "(preorder[1,4,6,10])");
    for (const std::string& text : { anchor, std::string("(implication9[])"), std::string("(in[a,1])") })
        knowAtMain(mb, text);
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    // The bound 1 <= b is not known yet: nothing.
    ea.rejectedSourceReplay.buildDemandedInstances(mb, sp("(in3[a,b,marker,4])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // Once it is known, the demand builds the instance the firing would deposit.
    knowAtMain(mb, "(preorder[1,4,6,b])");
    ea.rejectedSourceReplay.buildDemandedInstances(mb, sp("(in3[a,b,marker,4])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    ASSERT_TRUE(mb.nameMap.lookup("(existence1[1,a,b,4])") != 0);
    // Another operator value of the slot: nothing.
    ea.rejectedSourceReplay.buildDemandedInstances(mb, sp("(in3[a,b,marker,5])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
}

namespace {

/// The FTA anchor of a test chain: its arguments 1..k (k the anchor's
/// arity), bare, its premise over them and its binder list.
struct FtaAnchor {
    std::vector<std::string> names;
    std::vector<gl::StrSpan> spans;
    std::string premise;
    std::string binder;
    explicit FtaAnchor(const gl::tests::ProverFixture& ea) {
        const gl::LogicalEntity* anchor = ea.definitions.compiledEntity(gl::StrSpan(ea.anchorInfo.name));
        ASSERT_TRUE(anchor != nullptr);
        const std::size_t arity = ce::getArgs(anchor->signature).size();
        for (std::size_t i = 1; i <= arity; ++i) names.push_back(std::to_string(i));
        for (const std::string& name : names) spans.push_back(gl::StrSpan(name));
        for (const std::string& name : names) binder += (binder.empty() ? "" : ",") + name;
        premise = "(" + ea.anchorInfo.name + "[" + binder + "])";
    }
    int32_t count() const { return static_cast<int32_t>(spans.size()); }
};

/// "Some r in N is the remainder of 9 by 10", as a conjecture compiles it.
std::string remainderHead(gl::tests::ProverFixture& ea) {
    const std::string out = ea.structuralCompiler.compileExpression("!(>[r](in[r,1])!(remainder[1,4,5,9,10,r]))");
    ea.definitions.syncStaticImage();
    return out;
}

/// "Some z in N is 9 combined with 10 by the operator @p op".
std::string operatorHead(gl::tests::ProverFixture& ea, const char* op) {
    const std::string out = ea.structuralCompiler.compileExpression(std::string("!(>[z](in[z,1])!(in3[9,10,z,") + op + "]))");
    ea.definitions.syncStaticImage();
    return out;
}

/// The division theorem's rule as the FTA anchor installs it: 9 typed in N,
/// 10 bounded by 1 <= 10.
std::string divisionRule(gl::tests::ProverFixture& ea, const FtaAnchor& anchor) {
    return "(>[" + anchor.binder + "]" + anchor.premise + "(>[9](in[9,1])(>[10](preorder[1,4,6,10])"
        + remainderHead(ea) + ")))";
}

/// @p head with its arguments respelled through @p map.
std::string respell(const std::string& head, const std::vector<std::pair<std::string, std::string>>& map) {
    std::string out = "(" + ce::extractExpression(head) + "[";
    const std::vector<std::string> args = ce::getArgs(head);
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string arg = args[i];
        for (const auto& entry : map)
            if (arg == entry.first) {
                arg = entry.second;
                break;
            }
        out += (i == 0 ? "" : ",") + arg;
    }
    return out + "])";
}

/// Parse @p rule against the FTA anchor.
bool acceptsFta(const gl::tests::ProverFixture& ea, const FtaAnchor& anchor, const std::string& rule,
                gl::DemandBuiltRule& parsed) {
    return gl::analyzeDemandBuiltRule(gl::StrSpan(rule), sp("(implication9[])"), ea.definitions,
        gl::StrSpan(ea.anchorInfo.name), anchor.spans.data(), anchor.count(), parsed);
}

/// The copy variables of @p rule under @p roles, by name.
std::vector<std::string> copyVariables(const gl::tests::ProverFixture& ea, const FtaAnchor& anchor,
                                       const gl::DemandBuiltRule& rule, gl::DemandBuiltAnchorRoles roles) {
    int32_t variables[gl::kDemandBuiltBoundCap];
    const int32_t n = gl::demandBuiltCopyVariables(rule, ea.definitions, anchor.spans.data(), anchor.count(),
                                                   roles, variables);
    std::vector<std::string> out;
    for (int32_t k = 0; k < n; ++k) out.push_back(rule.sliceSpan(rule.bound[variables[k]]).toStdString());
    return out;
}

/// A step block on @p key below the FTA anchor's block.
struct StepChain {
    gl::Memory anchorBlock;
    gl::Memory step;
    StepChain(const FtaAnchor& anchor, const char* key, bool strong) {
        anchorBlock.setExprKey(anchor.premise);
        step.parentMemory = &anchorBlock;
        step.setExprKey(key);
        step.strongStepBlock = strong;
    }
};

/// The expected copy of the division rule: 9 spelled @p a, 10 spelled @p d;
/// a fixed `u_` value leaves its binder list.
std::string divisionCopy(gl::tests::ProverFixture& ea, const FtaAnchor& anchor, const std::string& a,
                         const std::string& d) {
    const auto binder = [](const std::string& v) { return v.rfind("u_", 0) == 0 ? std::string() : v; };
    return "(>[" + anchor.binder + "]" + anchor.premise + "(>[" + binder(a) + "](in[" + a + ",1])(>["
        + binder(d) + "](preorder[1,4,6," + d + "])" + respell(remainderHead(ea), { { "9", a }, { "10", d } })
        + ")))";
}

/// The codes `demandBuiltYieldsResult` reads for @p head: 9 and 10 are the
/// bound positions 8 and 9, every other argument k the anchor position k-1.
std::vector<int32_t> headCodes(const std::string& head) {
    std::vector<int32_t> codes;
    for (const std::string& arg : ce::getArgs(head))
        codes.push_back(arg == "9" ? 8 : arg == "10" ? 9 : -2 - (std::stoi(arg) - 1));
    return codes;
}

}

// A goal's admission seed keeps the arguments it does not ask for fixed. A
// positive compound operator goal seeded in its own block keeps everything
// outside its uniquely definable output, so c mod m = 0 asks for c mod m; an
// atomic operator goal, a negated compound goal, a compound goal whose output
// name is also an input and a compound goal whose seed climbs to an ancestor
// keep the digit arguments and the last argument (D-741).
TEST(demand_built_rules, compound_goal_seed_leaves_its_value_open) {
    gl::tests::ProverFixture ea("FTA");
    const auto fixedOf = [&](const std::string& goal, std::vector<std::string> digits, bool ownBlock = true) {
        std::sort(digits.begin(), digits.end());
        std::vector<gl::StrSpan> digitSpans;
        for (const std::string& d : digits) digitSpans.push_back(gl::StrSpan(d));
        gl::StrSpan out[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        const int32_t n = ea.admissionMemory.goalSeedFixedArguments(gl::StrSpan(goal),
            digitSpans.data(), static_cast<int32_t>(digitSpans.size()), ownBlock, out);
        std::vector<std::string> fixed;
        for (int32_t i = 0; i < n; ++i) fixed.push_back(std::string(out[i].ptr, static_cast<size_t>(out[i].len)));
        return fixed;
    };
    ASSERT_EQ(fixedOf("(remainder[1,4,5,12,11,2])", { "11", "12" }),
              (std::vector<std::string>{ "1", "11", "12", "4", "5" }));
    ASSERT_EQ(fixedOf("(in3[9,10,11,4])", { "10", "9" }),
              (std::vector<std::string>{ "10", "4", "9" }));
    ASSERT_EQ(fixedOf("!(remainder[1,4,5,12,11,2])", { "11", "12" }),
              (std::vector<std::string>{ "11", "12", "2" }));
    ASSERT_EQ(fixedOf("(remainder[1,4,5,12,11,11])", { "11", "12" }),
              (std::vector<std::string>{ "11", "12" }));
    ASSERT_EQ(fixedOf("(remainder[1,4,5,12,11,2])", { "11", "12" }, /*ownBlock=*/false),
              (std::vector<std::string>{ "11", "12", "2" }));
}

TEST(demand_built_rules, the_anchor_roles_name_the_numbers_and_both_operators) {
    gl::tests::ProverFixture ea("FTA");
    const gl::DemandBuiltAnchorRoles roles =
        gl::demandBuiltAnchorRoles(ea.definitions, gl::StrSpan(ea.anchorInfo.name));
    ASSERT_EQ(roles.numbers, 0);
    ASSERT_EQ(roles.plus, 3);
    ASSERT_EQ(roles.times, 4);
}

TEST(demand_built_rules, a_result_is_found_through_nested_definitions_under_both_operators_only) {
    gl::tests::ProverFixture ea("FTA");
    gl::DemandBuiltAnchorRoles roles;
    roles.numbers = 0;
    roles.plus = 3;
    roles.times = 4;
    // in3[x,y,z,op]: z is the result under + or *, never under another value.
    const int32_t sum[4] = { 0, 1, 2, -2 - 3 };
    const int32_t product[4] = { 0, 1, 2, -2 - 4 };
    const int32_t other[4] = { 0, 1, 2, -2 - 1 };
    ASSERT_TRUE(gl::demandBuiltYieldsResult(ea.definitions, sp("(in3[x,y,z,op])"), sum, 4, 2, roles, 0));
    ASSERT_TRUE(gl::demandBuiltYieldsResult(ea.definitions, sp("(in3[x,y,z,op])"), product, 4, 2, roles, 0));
    ASSERT_FALSE(gl::demandBuiltYieldsResult(ea.definitions, sp("(in3[x,y,z,op])"), sum, 4, 0, roles, 0));
    ASSERT_FALSE(gl::demandBuiltYieldsResult(ea.definitions, sp("(in3[x,y,z,op])"), other, 4, 2, roles, 0));
    // The remainder's existence: the dividend (t + r) and the divisor
    // (r + p, from r < d) are both results; a sum's witness hides its result.
    const std::string remainder = remainderHead(ea);
    const std::vector<int32_t> codes = headCodes(remainder);
    for (const int32_t target : { 8, 9 })
        ASSERT_TRUE(gl::demandBuiltYieldsResult(ea.definitions, gl::StrSpan(remainder), codes.data(),
            static_cast<int32_t>(codes.size()), target, roles, 0));
    const std::string sumHead = operatorHead(ea, "4");
    const std::vector<int32_t> sumCodes = headCodes(sumHead);
    for (const int32_t target : { 8, 9 })
        ASSERT_FALSE(gl::demandBuiltYieldsResult(ea.definitions, gl::StrSpan(sumHead), sumCodes.data(),
            static_cast<int32_t>(sumCodes.size()), target, roles, 0));
    // A core without a definition makes no result.
    const int32_t one[1] = { 2 };
    ASSERT_FALSE(gl::demandBuiltYieldsResult(ea.definitions, sp("(noSuchCore[z])"), one, 1, 2, roles, 0));
}

TEST(demand_built_rules, division_is_copied_on_both_of_its_variables) {
    gl::tests::ProverFixture ea("FTA");
    const FtaAnchor anchor(ea);
    const gl::DemandBuiltAnchorRoles roles =
        gl::demandBuiltAnchorRoles(ea.definitions, gl::StrSpan(ea.anchorInfo.name));
    gl::DemandBuiltRule rule;
    ASSERT_TRUE(acceptsFta(ea, anchor, divisionRule(ea, anchor), rule));
    ASSERT_TRUE(copyVariables(ea, anchor, rule, roles) == std::vector<std::string>({ "9", "10" }));
    // Neither variable is a number when N is another anchor argument; no
    // result under operators other than + and *.
    gl::DemandBuiltAnchorRoles elsewhere = roles;
    elsewhere.numbers = 1;
    ASSERT_TRUE(copyVariables(ea, anchor, rule, elsewhere).empty());
    gl::DemandBuiltAnchorRoles noOperators = roles;
    noOperators.plus = 6;
    noOperators.times = 6;
    ASSERT_TRUE(copyVariables(ea, anchor, rule, noOperators).empty());
}

TEST(demand_built_rules, operator_totality_rules_have_no_copy_variable) {
    gl::tests::ProverFixture ea("FTA");
    const FtaAnchor anchor(ea);
    const gl::DemandBuiltAnchorRoles roles =
        gl::demandBuiltAnchorRoles(ea.definitions, gl::StrSpan(ea.anchorInfo.name));
    for (const char* op : { "4", "5" }) {
        const std::string head = operatorHead(ea, op);
        const std::string typed = "(>[" + anchor.binder + "]" + anchor.premise
            + "(>[9](in[9,1])(>[10](in[10,1])" + head + ")))";
        const std::string bounded = "(>[" + anchor.binder + "]" + anchor.premise
            + "(>[9](in[9,1])(>[10](preorder[1,4,6,10])" + head + ")))";
        for (const std::string& text : { typed, bounded }) {
            gl::DemandBuiltRule rule;
            ASSERT_TRUE(acceptsFta(ea, anchor, text, rule));
            ASSERT_TRUE(copyVariables(ea, anchor, rule, roles).empty());
        }
    }
}

TEST(demand_built_rules, a_strong_copy_fixes_its_variable_and_renames_a_clash) {
    gl::tests::ProverFixture ea("FTA");
    const FtaAnchor anchor(ea);
    gl::DemandBuiltRule rule;
    ASSERT_TRUE(acceptsFta(ea, anchor, divisionRule(ea, anchor), rule));
    int32_t a = -1;
    int32_t d = -1;
    for (int32_t b = 0; b < rule.boundCount; ++b) {
        if (gl::equalSpans(rule.sliceSpan(rule.bound[b]), sp("9"))) a = b;
        if (gl::equalSpans(rule.sliceSpan(rule.bound[b]), sp("10"))) d = b;
    }
    ASSERT_TRUE(a >= 0 && d >= 0);
    char out[gl::kDemandBuiltTextCap];
    const auto copy = [&](int32_t variable, const char* n) {
        return std::string(out, static_cast<std::size_t>(
            gl::demandBuiltStrongCopy(rule, variable, sp(n), out, gl::kDemandBuiltTextCap)));
    };
    // n = 10: fixing 9 renames the bound 10 to 11 first; fixing 10 needs no rename.
    ASSERT_EQ(copy(a, "10"), divisionCopy(ea, anchor, "u_10", "11"));
    ASSERT_EQ(copy(d, "10"), divisionCopy(ea, anchor, "9", "u_10"));
    // n = 9: the mirror image.
    ASSERT_EQ(copy(a, "9"), divisionCopy(ea, anchor, "u_9", "10"));
    ASSERT_EQ(copy(d, "9"), divisionCopy(ea, anchor, "11", "u_9"));
}

TEST(demand_built_rules, a_registered_copy_cites_its_original) {
    gl::tests::ProverFixture ea("FTA");
    const RegistryGuard guard;
    const FtaAnchor anchor(ea);
    gl::DemandBuiltRule rule;
    ASSERT_TRUE(acceptsFta(ea, anchor, divisionRule(ea, anchor), rule));
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    ASSERT_TRUE(registry.add(rule));
    ASSERT_FALSE(registry.hasCopies());
    const std::string copy = divisionCopy(ea, anchor, "u_10", "11");
    ASSERT_TRUE(registry.addCopy(gl::StrSpan(copy), rule.textSpan()));
    ASSERT_FALSE(registry.addCopy(gl::StrSpan(copy), rule.textSpan()));
    ASSERT_TRUE(registry.hasCopies());
    ASSERT_TRUE(gl::equalSpans(registry.citedRule(gl::StrSpan(copy)), rule.textSpan()));
    // Any other rule cites itself.
    const std::string other = divisionCopy(ea, anchor, "9", "u_10");
    ASSERT_TRUE(gl::equalSpans(registry.citedRule(gl::StrSpan(other)), gl::StrSpan(other)));
    ASSERT_TRUE(gl::equalSpans(registry.citedRule(rule.textSpan()), rule.textSpan()));
}

// The registry has no capacity of its own: rules and copies past the inline
// records spread over run-pool chunks, and every record stays readable at its
// first address.
TEST(demand_built_rules, the_registry_grows_past_its_inline_records) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const PeanoAnchors anchors;
    gl::DemandBuiltRule rule;
    ASSERT_TRUE(analyze(ea.definitions, kSumRule, anchors.spans, 6, rule));
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    const int32_t rules = 3 * gl::kDemandBuiltInlineRules + 5;
    std::vector<std::string> texts;
    for (int32_t i = 0; i < rules; ++i) {
        // A distinct text per record; the rest of the record is the parsed rule.
        gl::DemandBuiltRule distinct = rule;
        const std::string text = kSumRule + "#" + std::to_string(i);
        std::memcpy(distinct.text, text.data(), text.size());
        distinct.textLength = static_cast<int32_t>(text.size());
        ASSERT_TRUE(registry.add(distinct));
        texts.push_back(text);
    }
    const gl::DemandBuiltRule* first = &registry.at(0);
    ASSERT_EQ(registry.count(), rules);
    for (int32_t i = 0; i < rules; ++i) {
        ASSERT_TRUE(gl::equalSpans(registry.at(i).textSpan(), gl::StrSpan(texts[i])));
        ASSERT_TRUE(registry.find(gl::StrSpan(texts[i])) == &registry.at(i));
        ASSERT_FALSE(registry.add(registry.at(i)));
    }
    ASSERT_TRUE(first == &registry.at(0));

    const int32_t copies = 3 * gl::kDemandBuiltInlineCopies + 7;
    for (int32_t k = 0; k < copies; ++k) {
        const std::string copy = "copy" + std::to_string(k);
        ASSERT_TRUE(registry.addCopy(gl::StrSpan(copy), gl::StrSpan(texts[k % rules])));
    }
    for (int32_t k = 0; k < copies; ++k) {
        const std::string copy = "copy" + std::to_string(k);
        ASSERT_TRUE(gl::equalSpans(registry.citedRule(gl::StrSpan(copy)), gl::StrSpan(texts[k % rules])));
    }
}

// The gated OR copy registry has no capacity of its own either: copies and
// parsed rules past the inline records spread over run-pool chunks, every
// record stays readable at its first address, and the rule order covers
// exactly the count it was sized from.
TEST(demand_built_rules, the_gated_or_copy_registry_grows_past_its_inline_records) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::GatedOrCopyRegistryFixture::clear();
    const PeanoAnchors anchors;
    gl::DemandBuiltRule rule;
    ASSERT_TRUE(analyze(ea.definitions, kSumRule, anchors.spans, 6, rule));
    gl::GatedOrCopyRegistry& registry = gl::GatedOrCopyRegistry::instance();
    ASSERT_FALSE(registry.hasCopies());

    const int32_t copies = 3 * gl::kGatedOrInlineCopies + 7;
    for (int32_t k = 0; k < copies; ++k) {
        const std::string copy = "copy" + std::to_string(k);
        const std::string original = "original" + std::to_string(k % 5);
        const std::string gate = "gate" + std::to_string(k % 5);
        const std::string carrier = "carrier" + std::to_string(k);
        ASSERT_TRUE(registry.add(gl::StrSpan(copy), gl::StrSpan(original), gl::StrSpan(gate),
            gl::StrSpan(carrier)));
        ASSERT_FALSE(registry.add(gl::StrSpan(copy), gl::StrSpan(original), gl::StrSpan(gate),
            gl::StrSpan(carrier)));
    }
    ASSERT_TRUE(registry.hasCopies());
    const char* firstOriginal = registry.originalSpan(0).ptr;
    for (int32_t k = 0; k < copies; ++k) {
        const int32_t index = registry.find(gl::StrSpan("copy" + std::to_string(k)));
        ASSERT_EQ(index, k);
        ASSERT_TRUE(gl::equalSpans(registry.originalSpan(index), gl::StrSpan("original" + std::to_string(k % 5))));
        ASSERT_TRUE(gl::equalSpans(registry.gateSpan(index), gl::StrSpan("gate" + std::to_string(k % 5))));
        ASSERT_TRUE(gl::equalSpans(registry.carrierSpan(index), gl::StrSpan("carrier" + std::to_string(k))));
    }
    ASSERT_EQ(registry.find(gl::StrSpan(std::string("copy") + std::to_string(copies))), -1);
    ASSERT_TRUE(firstOriginal == registry.originalSpan(0).ptr);

    const int32_t rules = 3 * gl::kGatedOrInlineRules + 5;
    std::vector<std::string> texts;
    for (int32_t i = 0; i < rules; ++i) {
        // A distinct text per record, registered in reverse text order.
        gl::DemandBuiltRule distinct = rule;
        const std::string text = kSumRule + "#" + std::to_string(1000 + rules - 1 - i);
        std::memcpy(distinct.text, text.data(), text.size());
        distinct.textLength = static_cast<int32_t>(text.size());
        ASSERT_TRUE(registry.addRule(distinct));
        ASSERT_FALSE(registry.addRule(distinct));
        texts.push_back(text);
    }
    const gl::DemandBuiltRule* firstRule = &registry.ruleAt(0);
    ASSERT_EQ(registry.ruleCount(), rules);
    for (int32_t i = 0; i < rules; ++i)
        ASSERT_TRUE(gl::equalSpans(registry.ruleAt(i).textSpan(), gl::StrSpan(texts[i])));
    ASSERT_TRUE(firstRule == &registry.ruleAt(0));
    // The order sized from a smaller count covers only the rules below it.
    std::vector<int32_t> order(static_cast<std::size_t>(rules), -1);
    const int32_t partial = gl::kGatedOrInlineRules + 3;
    ASSERT_EQ(registry.orderedRules(order.data(), partial), partial);
    for (int32_t m = 0; m < partial; ++m)
        ASSERT_EQ(order[static_cast<std::size_t>(m)], partial - 1 - m);
    ASSERT_EQ(order[static_cast<std::size_t>(partial)], -1);
    ASSERT_EQ(registry.orderedRules(order.data(), rules), rules);
    for (int32_t m = 0; m < rules; ++m)
        ASSERT_EQ(order[static_cast<std::size_t>(m)], rules - 1 - m);
    gl::tests::GatedOrCopyRegistryFixture::clear();
}

TEST(demand_built_rules, strong_copy_install_kinds_are_neither_plain_nor_integration_kinds) {
    ASSERT_TRUE(gl::isStrongCopyInstallKind(gl::RuleInstallKind::StrongCopyLocal));
    ASSERT_TRUE(gl::isStrongCopyInstallKind(gl::RuleInstallKind::StrongCopyExternal));
    for (const gl::RuleInstallKind kind : { gl::RuleInstallKind::Local, gl::RuleInstallKind::External,
                                            gl::RuleInstallKind::Integration,
                                            gl::RuleInstallKind::IntegrationFlat })
        ASSERT_FALSE(gl::isStrongCopyInstallKind(kind));
    ASSERT_FALSE(gl::isIntegrationInstallKind(gl::RuleInstallKind::StrongCopyLocal));
    ASSERT_FALSE(gl::isIntegrationInstallKind(gl::RuleInstallKind::StrongCopyExternal));
}

TEST(demand_built_rules, a_strong_step_block_names_one_copy_per_qualifying_variable) {
    gl::tests::ProverFixture ea("FTA");
    const RegistryGuard guard;
    const FtaAnchor anchor(ea);
    const std::string rule = divisionRule(ea, anchor);
    StepChain chain(anchor, "(in2[rec1,10,3])", true);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(chain.step, gl::StrSpan(rule), sp("(implication9[])")));
    char copies[gl::kDemandBuiltBoundCap][gl::kDemandBuiltRuleTextCap];
    int32_t lengths[gl::kDemandBuiltBoundCap];
    ASSERT_EQ(ea.rejectedSourceReplay.strongStepCopies(chain.step, gl::StrSpan(rule), copies, lengths,
        gl::kDemandBuiltBoundCap), 2);
    ASSERT_EQ(std::string(copies[0], static_cast<std::size_t>(lengths[0])), divisionCopy(ea, anchor, "u_10", "11"));
    ASSERT_EQ(std::string(copies[1], static_cast<std::size_t>(lengths[1])), divisionCopy(ea, anchor, "9", "u_10"));
    const gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    for (int32_t k = 0; k < 2; ++k)
        ASSERT_TRUE(gl::equalSpans(registry.citedRule(gl::StrSpan(copies[k], lengths[k])), gl::StrSpan(rule)));
    // The step on 9 copies the same rule onto its own induction variable.
    StepChain other(anchor, "(in2[rec3,9,3])", true);
    ASSERT_EQ(ea.rejectedSourceReplay.strongStepCopies(other.step, gl::StrSpan(rule), copies, lengths,
        gl::kDemandBuiltBoundCap), 2);
    ASSERT_EQ(std::string(copies[0], static_cast<std::size_t>(lengths[0])), divisionCopy(ea, anchor, "u_9", "10"));
    ASSERT_EQ(std::string(copies[1], static_cast<std::size_t>(lengths[1])), divisionCopy(ea, anchor, "11", "u_9"));
    // An operator-totality rule has none.
    const std::string sum = "(>[" + anchor.binder + "]" + anchor.premise
        + "(>[9](in[9,1])(>[10](preorder[1,4,6,10])" + operatorHead(ea, "4") + ")))";
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(chain.step, gl::StrSpan(sum), sp("(implication9[])")));
    ASSERT_EQ(ea.rejectedSourceReplay.strongStepCopies(chain.step, gl::StrSpan(sum), copies, lengths,
        gl::kDemandBuiltBoundCap), 0);
}

TEST(demand_built_rules, strong_step_copies_reads_parent_key_on_step_reductio_child) {
    gl::tests::ProverFixture ea("FTA");
    const RegistryGuard guard;
    const FtaAnchor anchor(ea);
    const std::string rule = divisionRule(ea, anchor);
    StepChain chain(anchor, "(in2[rec0,10,3])", true);

    gl::Memory contraLB;
    contraLB.parentMemory = &chain.step;
    contraLB.setExprKey("__contradiction__!(hasMinimum[1,4,9])");
    contraLB.primedForContradiction = true;
    contraLB.strongStepBlock = true;
    contraLB.stepReductioAuxyIndex = 0;

    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(contraLB, gl::StrSpan(rule), sp("(implication9[])")));
    char stepCopies[gl::kDemandBuiltBoundCap][gl::kDemandBuiltRuleTextCap];
    int32_t stepLengths[gl::kDemandBuiltBoundCap];
    char contraCopies[gl::kDemandBuiltBoundCap][gl::kDemandBuiltRuleTextCap];
    int32_t contraLengths[gl::kDemandBuiltBoundCap];
    ASSERT_EQ(ea.rejectedSourceReplay.strongStepCopies(chain.step, gl::StrSpan(rule), stepCopies, stepLengths,
        gl::kDemandBuiltBoundCap), 2);
    ASSERT_EQ(ea.rejectedSourceReplay.strongStepCopies(contraLB, gl::StrSpan(rule), contraCopies, contraLengths,
        gl::kDemandBuiltBoundCap), 2);
    for (int32_t k = 0; k < 2; ++k) {
        ASSERT_EQ(std::string(contraCopies[k], static_cast<std::size_t>(contraLengths[k])),
            std::string(stepCopies[k], static_cast<std::size_t>(stepLengths[k])));
    }
    ASSERT_EQ(std::string(contraCopies[0], static_cast<std::size_t>(contraLengths[0])),
        divisionCopy(ea, anchor, "u_10", "11"));
    ASSERT_EQ(std::string(contraCopies[1], static_cast<std::size_t>(contraLengths[1])),
        divisionCopy(ea, anchor, "9", "u_10"));
}

TEST(demand_built_rules, a_strong_step_block_installs_the_copies_in_place_of_the_rule) {
    gl::tests::ProverFixture ea("FTA");
    const RegistryGuard guard;
    // The distinct copies a rule owns in one pool of a block's join records.
    const auto ownedCopyCount = [](const gl::Memory& m, int32_t pool) {
        std::vector<int64_t> owned;
        for (int32_t i = 0; i < m.joinRules.rules.size(); ++i)
            if (m.joinRules.ownedIn(m.joinRules.rules[i], pool)) owned.push_back(m.joinRules.rules[i].owner);
        std::sort(owned.begin(), owned.end());
        return static_cast<int32_t>(std::unique(owned.begin(), owned.end()) - owned.begin());
    };
    const FtaAnchor anchor(ea);
    const std::string rule = divisionRule(ea, anchor);
    const std::string carrier = "(implication9[])";
    const std::vector<std::string> copies = { divisionCopy(ea, anchor, "u_10", "11"),
                                              divisionCopy(ea, anchor, "9", "u_10") };
    const int levels[1] = { 0 };
    // A strong step block, a mailed carrier there, and a weak step block.
    for (const int variant : { 0, 1, 2 }) {
        const bool strong = variant != 2;
        const int status = variant == 1 ? 3 : 0;
        StepChain chain(anchor, strong ? "(in2[rec1,10,3])" : "(in2[rec0,10,3])", strong);
        gl::Memory& mb = chain.step;
        ea.compactRuleProcessor.installExpandedImplication(mb, gl::StrSpan(rule), sp("main"), gl::StrSpan(carrier),
            status, 0, levels, 1, gl::StrSpan(carrier), sp("main"));
        // The original never enters hash memory; its pair is held.
        ASSERT_TRUE(mb.ruleInterner.lookup(gl::StrSpan(rule)) == 0);
        ASSERT_TRUE(mb.expandedImplications.contains(gl::LbStatePairKey{
            mb.lbStateInterner.encode(gl::StrSpan(rule)), mb.lbStateInterner.encode(sp("main")) }));
        const int32_t copyN = strong ? 2 : 0;
        ASSERT_EQ(mb.expandedImplications.count(), 1 + copyN);
        ASSERT_EQ(mb.overallHashMemory.originals.count(), copyN);
        // The chains are the overall memory's alone; each pool's join
        // records name the copies' owning rules.
        ASSERT_EQ(ownedCopyCount(mb, gl::JoinRuleStore::kPoolMailed), status == 3 ? copyN : 0);
        ASSERT_EQ(ownedCopyCount(mb, gl::JoinRuleStore::kPoolLocal), status == 3 ? 0 : copyN);
        ASSERT_EQ(ownedCopyCount(mb, gl::JoinRuleStore::kPoolNewLocal), status == 3 ? 0 : copyN);
        const gl::NameId carrierId = mb.nameMap.lookup(gl::StrSpan(carrier));
        const gl::NameId mainId = mb.nameMap.lookup(sp("main"));
        const int32_t id = carrierId == 0 ? 0
            : mb.compactExpansions.lookup(gl::packStatementKey(carrierId, mainId));
        if (!strong) {
            ASSERT_EQ(id, 0);
            continue;
        }
        ASSERT_TRUE(id != 0);
        ASSERT_EQ(mb.compactExpansions.runLen(id), 2);
        for (int32_t j = 0; j < 2; ++j) {
            const std::string& copy = copies[static_cast<std::size_t>(j)];
            const gl::CompactExpansionRec rec = mb.compactExpansions.recordAt(id, j);
            ASSERT_TRUE(rec.kind == (status == 3 ? gl::RuleInstallKind::StrongCopyExternal
                                                 : gl::RuleInstallKind::StrongCopyLocal));
            ASSERT_EQ(mb.lbStateInterner.decodeView(rec.implTextId).toStdString(), copy);
            ASSERT_TRUE(mb.ruleInterner.lookup(gl::StrSpan(copy)) != 0);
        }
        if (status == 3) continue;
        // Removing the carrier takes the copies out of every instance as they
        // were installed: one copy each, nothing multiplied.
        gl::GlobalMemoryManager g;
        g.init(gl::StaticMemoryConfig{ 4 << 20, 1 << 18 });
        gl::LbArena sets(&g);
        gl::DirtyState d = gl::DirtyState::Clean;
        gl::ColdHashSet<gl::BytesKeyStore> visited(&sets, &d);
        gl::ColdHashSet<gl::PodKeyStore<int64_t>> removedCarriers(&sets, &d);
        removedCarriers.resetToFresh();
        gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        // The rules that own one copy in one pool of the block's join records.
        const auto ownersOf = [&](const std::string& copy, int32_t pool) {
            int64_t run[4] = {};
            return mb.joinRules.copyRuleOwners(
                gl::packRuleOwner(mb.ruleInterner.lookup(gl::StrSpan(copy)), mainId), pool, run, 4);
        };
        for (const std::string& copy : copies) ASSERT_EQ(ownersOf(copy, gl::JoinRuleStore::kPoolAll), 1);
        gl::tests::CompactRuleProcessorFixture::removeCompactExpansion(ea.compactRuleProcessor, mb,
            gl::packStatementKey(carrierId, mainId), visited, removedCarriers);
        // Both copies were left rule-less in every pool they were installed in.
        for (const std::string& copy : copies) {
            ASSERT_EQ(ownersOf(copy, gl::JoinRuleStore::kPoolAll), 0);
            ASSERT_EQ(ownersOf(copy, gl::JoinRuleStore::kPoolLocal), 0);
            ASSERT_EQ(ownersOf(copy, gl::JoinRuleStore::kPoolNewLocal), 0);
        }
        gl::CompactRuleProcessor::finishCompactRemovals(mb, removedCarriers, gArena);
        ASSERT_EQ(mb.overallHashMemory.originals.count(), 0);
        ASSERT_FALSE(mb.lbMemory.localPremisePatternsOwnerlessPending);
        ASSERT_EQ(mb.expandedImplications.count(), 1);
    }
}

namespace {

/// Sealed pages holding head firings; frees them on exit.
struct FiringRig {
    gl::SealedPageSet pages;
    FiringRig() { pages.bind(&gl::staticMemory()); }
    ~FiringRig() {
        if (pages.filling()) pages.seal();
        pages.freePages();
    }
    gl::SealedString s(const std::string& text) {
        return gl::SealedString::copyFrom(pages, text.data(), static_cast<int32_t>(text.size()));
    }
    /// A firing of @p rule concluding @p head at main from @p premises.
    void fire(const std::string& rule, const std::string& head, const std::vector<std::string>& premises) {
        gl::FiringRecord r;
        r.isMarker = false;
        r.rplExpr2 = s(head);
        r.validityName = s("main");
        const int levels[1] = { 0 };
        r.levels = gl::SealedSpan<int>::copyFrom(pages, levels, 1);
        r.originTag = s("implication");
        std::vector<gl::SealedExpressionWithValidity> deps;
        deps.push_back(gl::SealedExpressionWithValidity{ s(rule), s("main") });
        for (const std::string& p : premises) deps.push_back(gl::SealedExpressionWithValidity{ s(p), s("main") });
        r.originDeps = gl::SealedSpan<gl::SealedExpressionWithValidity>::copyFrom(
            pages, deps.data(), static_cast<int32_t>(deps.size()));
        r.alreadyKnown = false;
        pages.appendRecord(r);
    }
};

}

TEST(demand_built_rules, a_fired_copy_cites_its_original_in_a_strong_step_block) {
    gl::tests::ProverFixture ea("FTA");
    const RegistryGuard guard;
    ea.parameters.trackHistory = true;
    const FtaAnchor anchor(ea);
    gl::DemandBuiltRule parsed;
    const std::string rule = divisionRule(ea, anchor);
    ASSERT_TRUE(acceptsFta(ea, anchor, rule, parsed));
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    ASSERT_TRUE(registry.add(parsed));
    const std::string copy = divisionCopy(ea, anchor, "u_10", "11");
    ASSERT_TRUE(registry.addCopy(gl::StrSpan(copy), gl::StrSpan(rule)));
    const std::string head = respell(remainderHead(ea), { { "9", "10" }, { "10", "b" } });
    const std::vector<std::string> premises = { "(in[10,1])", "(preorder[1,4,6,b])" };
    // Only a strong step block holds copies; elsewhere the fired text stands.
    for (const bool strong : { true, false }) {
        gl::Memory memory;
        memory.strongStepBlock = strong;
        memory.nameMap.encode(sp("main"));
        ea.canonicalizer.initializeCanonicalScope(memory, gl::NameMap::MAIN_ID);
        FiringRig rig;
        rig.fire(copy, head, premises);
        gl::SealedPageSet* parts[1] = { &rig.pages };
        ea.ruleEvaluator.applyFiringRecords(memory, parts, 1);
        const gl::Mail mail = gl::makeHeapMail(memory.sameIterationInternalMail, memory.nameMap,
                                               memory.originInterner);
        int rows = 0;
        for (const auto& entry : mail.exprOriginMap) {
            if (entry.first.original != head) continue;
            for (const auto& row : entry.second) {
                ++rows;
                ASSERT_EQ(row.first, std::string("implication"));
                ASSERT_EQ(static_cast<int>(row.second.size()), 3);
                ASSERT_EQ(row.second[0].original, strong ? rule : copy);
                ASSERT_EQ(row.second[1].original, premises[0]);
                ASSERT_EQ(row.second[2].original, premises[1]);
            }
        }
        ASSERT_EQ(rows, 1);
    }
}

namespace {

/// The defined-witness existence `∃ w: 9 ≤ w ∧ w ≤ 9` over the Peano anchor's
/// preorder, compiled in the fixture; its compact names 1, 4 and 9.
std::string definedWitnessHead(gl::tests::ProverFixture& ea) {
    const std::string out = ea.structuralCompiler.compileExpression("!(>[10](preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    ea.definitions.syncStaticImage();
    return out;
}

/// A theorem rule of the Peano anchor over the variable 9 typed in 1, with
/// @p premise in place of the typing when it is given.
std::string singleTypedRule(const gl::tests::ProverFixture& ea, const std::string& head,
                            const std::string& premise = "(in[9,1])") {
    return "(>[1,2,3,4,5,6](" + ea.anchorInfo.name + "[1,2,3,4,5,6])(>[9]" + premise + head + "))";
}

/// The witness templates of @p rule, in template order.
std::vector<std::string> witnessTemplatesOf(const gl::DemandBuiltRule& rule) {
    std::vector<std::string> templates;
    for (int32_t t = 0; t < rule.witnessCount; ++t) templates.push_back(rule.witnessSpan(t).toStdString());
    return templates;
}

/// @p text with every argument token @p from replaced by @p to.
std::string replaceArgument(const std::string& text, const std::string& from, const std::string& to) {
    std::string out;
    std::string token;
    const auto flush = [&]() { out += token == from ? to : token; token.clear(); };
    for (const char c : text) {
        if (c == '[' || c == ',' || c == ']') { flush(); out.push_back(c); continue; }
        token.push_back(c);
    }
    flush();
    return out;
}

/// Parse @p rule with the Peano anchor's arguments.
bool analyzeRule(gl::tests::ProverFixture& ea, const std::string& rule, gl::DemandBuiltRule& parsed) {
    const PeanoAnchors anchors;
    return gl::analyzeDemandBuiltRule(gl::StrSpan(rule), sp("(implication9[])"), ea.definitions,
        gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsed);
}

}

TEST(demand_built_rules, analyze_accepts_a_defined_witness_existence_over_one_typed_variable) {
    gl::tests::ProverFixture ea("Peano");
    gl::DemandBuiltRule parsed;
    ASSERT_TRUE(analyzeRule(ea, singleTypedRule(ea, definedWitnessHead(ea)), parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::DefinedWitness);
    ASSERT_EQ(parsed.premiseCount, 2);
    ASSERT_EQ(parsed.boundCount, 7);
    ASSERT_TRUE(gl::equalSpans(parsed.sliceSpan(parsed.bound[6]), sp("9")) && parsed.fixedSpan(6).len == 0);
    // Every element holding the witness is a template.
    const std::vector<std::string> templates = witnessTemplatesOf(parsed);
    ASSERT_EQ(templates.size(), std::size_t(2));
    ASSERT_TRUE(holds(templates, "(preorder[1,4,9,marker])") && holds(templates, "(preorder[1,4,marker,9])"));
    // No trigger templates: no OR event builds it.
    ASSERT_EQ(parsed.triggerCount, 0);
}

TEST(demand_built_rules, analyze_rejects_defined_witnesses_outside_the_criterion) {
    gl::tests::ProverFixture ea("Peano");
    gl::DemandBuiltRule parsed;
    // An element holding the witness names no typed variable: a demand on it
    // could not name the instance.
    const std::string untypedWitness =
        ea.structuralCompiler.compileExpression("!(>[10](preorder[1,4,9,10])!(in[10,1]))");
    ea.definitions.syncStaticImage();
    ASSERT_FALSE(analyzeRule(ea, singleTypedRule(ea, untypedWitness), parsed));
    // A relation bound instead of a typing.
    ASSERT_FALSE(analyzeRule(ea, singleTypedRule(ea, definedWitnessHead(ea), "(preorder[1,4,6,9])"), parsed));
    // A head argument that is neither bound nor an anchor argument.
    ASSERT_FALSE(analyzeRule(ea, singleTypedRule(ea, replaceArgument(definedWitnessHead(ea), "4", "u_7")),
        parsed));
    // The witness at an operator output: the unary totality stays eager.
    const PeanoAnchors anchors;
    ASSERT_FALSE(analyze(ea.definitions, "(>[1](in[1,u_1])(existence0[u_1,1,u_3]))", anchors.spans, 6, parsed));
}

TEST(demand_built_rules, defined_witness_templates_match_concrete_demands_only) {
    gl::tests::ProverFixture ea("Peano");
    gl::DemandBuiltRule parsed;
    ASSERT_TRUE(analyzeRule(ea, singleTypedRule(ea, definedWitnessHead(ea)), parsed));
    gl::StrSpan values[gl::kDemandBuiltBoundCap];
    // A demand on either element names the instance.
    ASSERT_TRUE(gl::matchDemandBuiltWitness(parsed, sp("(preorder[1,4,a,marker])"), values));
    ASSERT_TRUE(gl::equalSpans(values[6], sp("a")) && gl::equalSpans(values[0], sp("1")));
    ASSERT_TRUE(gl::matchDemandBuiltWitness(parsed, sp("(preorder[1,4,marker,b])"), values));
    ASSERT_TRUE(gl::equalSpans(values[6], sp("b")));
    // Another anchor argument, a template value, no marker, another core.
    ASSERT_FALSE(gl::matchDemandBuiltWitness(parsed, sp("(preorder[1,5,a,marker])"), values));
    ASSERT_FALSE(gl::matchDemandBuiltWitness(parsed, sp("(preorder[1,4,u_a,marker])"), values));
    ASSERT_FALSE(gl::matchDemandBuiltWitness(parsed, sp("(preorder[1,4,a,b])"), values));
    ASSERT_FALSE(gl::matchDemandBuiltWitness(parsed, sp("(in3[1,4,a,marker])"), values));
}

TEST(demand_built_rules, a_demand_builds_the_defined_witness_instance_once_its_value_is_typed) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const std::string head = definedWitnessHead(ea);
    const std::string rule = singleTypedRule(ea, head);
    for (const std::string& text : { anchor, std::string("(implication9[])"), std::string("(in[a,1])") })
        knowAtMain(mb, text);
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    // An untyped value builds nothing.
    ea.rejectedSourceReplay.buildDemandedInstances(mb, sp("(preorder[1,4,c,marker])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // A demand on the second element builds the instance over a.
    ea.rejectedSourceReplay.buildDemandedInstances(mb, sp("(preorder[1,4,marker,a])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    ASSERT_TRUE(mb.nameMap.lookup(replaceArgument(head, "9", "a")) != 0);
}

// Where no witness is admitted the park keys are still offered to the
// demand-built rules: under `ban_disintegration` an expansion that stores no
// park builds the instance its park key demands
// (D-661).
TEST(demand_built_rules, a_park_key_is_offered_where_no_witness_is_admitted) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence96"] = gl::LogicalEntity("existence",
        {"(in[w,u_1])", "(in3[u_2,u_3,w,u_4])"}, "(existence96[u_1,u_2,u_3,u_4])", 4);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    prepareBlock(ea, mb, true);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier)));
    ea.parameters.ban_disintegration = true;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(in3[a,b,marker,4])"), std::string("main"));
    gl::AdmissionMapValue value;
    value.standardMaxAdmissionDepth = ea.parameters.maxIterationNumberVariable;
    value.standardMaxSecondaryNumber = ea.parameters.maxNumberSecondaryVariables;
    value.key = { mb.valueInterner.encode("(in3[8,9,10,11])") };
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, demand, value, mb.valueInterner, arena);
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    gl::DisintProducts output(&arena);
    const int levels[1] = { 0 };
    ea.disintegrationProcessor.disintegrateExpr2(sp("(existence96[1,a,b,4])"), mb, 0, false, sp("main"),
        output, true, false, levels, 1, true);
    ASSERT_TRUE(mb.overallHashMemory.rejectedMap.empty());
    ASSERT_TRUE(mb.overallHashMemory.rejectedMapIntegration.empty());
    ASSERT_TRUE(mb.nameMap.lookup("(existence1[1,a,b,4])") != 0);
    ASSERT_TRUE(mb.sameIterationInternalMail.statements_.count() > before);
}

// With one name per value a route-2 admission (the single-input operator gate:
// the predecessor w of s(w) = a) whose value a known statement names
// (s(v) = a, v a natural number) mints and parks nothing and writes its
// source's completed receipt (disable code 8). With the switch off the gate is
// not asked on route 2 and the witness is minted. Route 1 is impossible here:
// it admits only through a template of the admission map, which is empty, so
// the mint with the switch off is a route-2 admission.
TEST(demand_built_rules, one_name_per_value_refuses_a_named_predecessor_on_route_2) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence97"] = gl::LogicalEntity(
        "existence", {"(in[w,u_1])", "(in2[w,u_2,u_3])"}, "(existence97[u_1,u_2,u_3])", 3);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    prepareBlock(ea, mb, false);
    mb.level = 1;
    mb.startInt = 0;
    const gl::NameId main = gl::NameMap::MAIN_ID;
    const int level = 0;
    for (const char* known : { "(in2[v,a,3])", "(in[v,1])" }) {
        const gl::NameId id = mb.nameMap.encode(known);
        mb.intKnownStatements.insert(gl::StatementKey{ id, main }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, main }, &level, 1);
    }
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int levels[1] = { 0 };
    gl::DisintProducts output(&arena);
    const auto startInt = mb.startInt;
    ASSERT_EQ(mb.overallHashMemory.admissionMap.count(), 0);
    ASSERT_TRUE(ea.disintegrationProcessor.disintegrateExpr2(sp("(existence97[1,a,3])"), mb, 0, false,
        sp("main"), output, true, false, levels, 1, true));
    ASSERT_TRUE(mb.overallHashMemory.rejectedMap.empty());
    const int64_t receiptKey = gl::packOriginKey(
        ea.rejectedSources.canonicalExistenceId(mb, sp("(existence97[1,a,3])"), main), main);
    const int32_t* receipt = mb.existenceReplays.find(receiptKey);
    ASSERT_TRUE(receipt != nullptr);
    ASSERT_EQ(*receipt & 1, 1);
    ASSERT_EQ(mb.startInt, startInt);
}

// A route-1 admission whose value a known statement names (disable code 8,
// here b + a = c read with the inputs of + exchanged) mints and parks nothing
// but writes its source's completed receipt at the scope. A second delivery
// of the source finds the algebra kind completed (code 2) and admits
// nothing, although without the law the value would no longer be found
// (D-680, D-804).
TEST(demand_built_rules, a_known_witness_value_writes_the_completed_receipt) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence96"] = gl::LogicalEntity("existence",
        {"(in[w,u_1])", "(in3[u_2,u_3,w,u_4])"}, "(existence96[u_1,u_2,u_3,u_4])", 4);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    prepareBlock(ea, mb, false);
    const gl::NameId main = gl::NameMap::MAIN_ID;
    const int level = 0;
    for (const char* known : { "(in3[b,a,c,4])", "(in[c,1])" }) {
        const gl::NameId id = mb.nameMap.encode(known);
        mb.intKnownStatements.insert(gl::StatementKey{ id, main }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, main }, &level, 1);
    }
    ea.parameters.commutativeAnchorPositions[0] = 4;
    ea.parameters.commutativeAnchorPositionCount = 1;
    ea.parameters.commutativeLawPositions[0] = 4;
    ea.parameters.commutativeLawPositionCount = 1;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(in3[a,b,marker,4])"), std::string("main"));
    gl::AdmissionMapValue value;
    value.standardMaxAdmissionDepth = ea.parameters.maxIterationNumberVariable;
    value.standardMaxSecondaryNumber = ea.parameters.maxNumberSecondaryVariables;
    value.key = { mb.valueInterner.encode("(in3[8,9,10,11])") };
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, demand, value, mb.valueInterner, arena);
    const int levels[1] = { 0 };
    const auto deliver = [&]() {
        gl::DisintProducts output(&arena);
        return ea.disintegrationProcessor.disintegrateExpr2(sp("(existence96[1,a,b,4])"), mb, 0, false,
            sp("main"), output, true, false, levels, 1, true);
    };
    const auto startInt = mb.startInt;
    ASSERT_TRUE(deliver());
    ASSERT_EQ(mb.startInt, startInt);
    ASSERT_TRUE(mb.overallHashMemory.rejectedMap.empty());
    const int64_t receiptKey = gl::packOriginKey(
        ea.rejectedSources.canonicalExistenceId(mb, sp("(existence96[1,a,b,4])"), main), main);
    const int32_t* receipt = mb.existenceReplays.find(receiptKey);
    ASSERT_TRUE(receipt != nullptr);
    ASSERT_EQ(*receipt & 1, 1);
    ea.parameters.commutativeLawPositionCount = 0;
    ASSERT_TRUE(deliver());
    ASSERT_EQ(mb.startInt, startInt);
    ASSERT_TRUE(mb.overallHashMemory.rejectedMap.empty());
    ASSERT_EQ(*mb.existenceReplays.find(receiptKey) & 1, 1);

    // The algebra admission drain's cache resolves the same identity
    // (`canonicalExistenceIdOfParked`): without a running drain directly; with
    // one, a miss fills one slot and a hit repeats the identity; another
    // class-view version empties the cache before the next resolution.
    {
        const gl::StrSpan source = sp("(existence96[1,a,b,4])");
        const gl::NameId direct = ea.rejectedSources.canonicalExistenceId(mb, source, main);
        const int32_t valueId = mb.valueInterner.encode("(existence96[1,a,b,4])");
        ASSERT_TRUE(mb.existenceIdCache == nullptr);
        ASSERT_EQ(ea.rejectedSources.canonicalExistenceIdOfParked(mb, valueId, source, main), direct);
        using Cache = gl::Memory::CanonicalExistenceIdCache;
        std::vector<int64_t> keys(Cache::kSlots, 0);
        std::vector<gl::NameId> ids(Cache::kSlots, 0);
        Cache cache;
        cache.keys = keys.data();
        cache.ids = ids.data();
        cache.version = mb.lbMemory.canonicalUses.version;
        mb.existenceIdCache = &cache;
        const auto filled = [&keys] {
            return std::count_if(keys.begin(), keys.end(), [](int64_t key) { return key != 0; });
        };
        ASSERT_EQ(ea.rejectedSources.canonicalExistenceIdOfParked(mb, valueId, source, main), direct);
        ASSERT_EQ(filled(), 1);
        ASSERT_EQ(ea.rejectedSources.canonicalExistenceIdOfParked(mb, valueId, source, main), direct);
        ASSERT_EQ(filled(), 1);
        const int64_t slotKey = *std::find_if(keys.begin(), keys.end(), [](int64_t key) { return key != 0; });
        ASSERT_EQ(slotKey, gl::packInt32Pair(valueId, main));
        // A hit is served from the slot: an identity planted there comes back.
        const std::size_t slot = static_cast<std::size_t>(
            std::find_if(keys.begin(), keys.end(), [](int64_t key) { return key != 0; }) - keys.begin());
        ASSERT_EQ(ids[slot], direct);
        ids[slot] = direct + 1;
        ASSERT_EQ(ea.rejectedSources.canonicalExistenceIdOfParked(mb, valueId, source, main), direct + 1);
        ids[slot] = direct;
        // A stale entry under an older class view is dropped, not read.
        cache.version = mb.lbMemory.canonicalUses.version - 1;
        ASSERT_EQ(ea.rejectedSources.canonicalExistenceIdOfParked(mb, valueId, source, main), direct);
        ASSERT_EQ(cache.version, mb.lbMemory.canonicalUses.version);
        ASSERT_EQ(filled(), 1);
        mb.existenceIdCache = nullptr;
    }
}

TEST(demand_built_rules, a_hypothesis_case_demand_builds_a_gated_instance) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::tests::GatedOrCopyRegistryFixture::clear();
    gl::Memory& mb = ea.body;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,11])!(=[9,11]))");
    ea.definitions.syncStaticImage();
    const std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10,11](in3[9,10,11,4])" + orCompact + "))";
    for (const std::string& text : { anchor, std::string("(implication9[])"), std::string("(in3[a,b,c,4])") })
        knowAtMain(mb, text);
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltRuleTextCap];
    int32_t lengths[gl::kGatedOrDisjunctCap];
    ASSERT_EQ(ea.rejectedSourceReplay.gatedOrCopies(mb, gl::StrSpan(rule), sp("(implication9[])"), copies,
        lengths, gl::kGatedOrDisjunctCap), 2);
    ASSERT_EQ(gl::GatedOrCopyRegistry::instance().ruleCount(), 1);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    // No gated rule has such a disjunct: nothing.
    ea.rejectedSourceReplay.buildGatedOrCaseInstances(mb, sp("(in2[a,b,3])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // Another rule's demand for the disjunct a <= c: nothing.
    const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,c])"), std::string("main"));
    const int level[] = { 0 };
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand,
        mb.ruleInterner.encode("(>[](dummy[u_1])(d[u_1]))"), level, 1, mb.ruleInterner, arena);
    ea.rejectedSourceReplay.buildGatedOrCaseInstances(mb, sp("(preorder[1,4,a,c])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // The hypothesis's demand for it: the instance over (a, c), its premise
    // variable b found in the known sum a + b = c.
    mb.recursionAuxyImplId = mb.ruleInterner.encode("(>[]hypothesis(h[1]))");
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand, mb.recursionAuxyImplId,
        nullptr, 0, mb.ruleInterner, arena);
    ea.rejectedSourceReplay.buildGatedOrCaseInstances(mb, sp("(preorder[1,4,a,c])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "c")) != 0);
    // A disjunct no known sum fits: nothing more.
    const int64_t other = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,d])"), std::string("main"));
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, other, mb.recursionAuxyImplId,
        nullptr, 0, mb.ruleInterner, arena);
    ea.rejectedSourceReplay.buildGatedOrCaseInstances(mb, sp("(preorder[1,4,a,d])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    gl::tests::GatedOrCopyRegistryFixture::clear();
}

// A case demand of a rule that concludes a goal of the block builds a gated
// rule's instance as the hypothesis's demand does; a rule whose head is no
// goal builds nothing (D-751).
TEST(demand_built_rules, a_goal_rule_case_demand_builds_a_gated_instance) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::tests::GatedOrCopyRegistryFixture::clear();
    gl::Memory& mb = ea.body;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,11])!(=[9,11]))");
    ea.definitions.syncStaticImage();
    const std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10,11](in3[9,10,11,4])" + orCompact + "))";
    for (const std::string& text : { anchor, std::string("(implication9[])"), std::string("(in3[a,b,c,4])") })
        knowAtMain(mb, text);
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltRuleTextCap];
    int32_t lengths[gl::kGatedOrDisjunctCap];
    ASSERT_EQ(ea.rejectedSourceReplay.gatedOrCopies(mb, gl::StrSpan(rule), sp("(implication9[])"), copies,
        lengths, gl::kGatedOrDisjunctCap), 2);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,c])"), std::string("main"));
    const int level[] = { 0 };
    // A rule that concludes (goal94[a,c]), which is no goal yet: nothing.
    const int32_t goalRule = mb.ruleInterner.encode("(>[](preorder[1,4,u_a,u_c])(goal94[u_a,u_c]))");
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand, goalRule, level, 1,
        mb.ruleInterner, arena);
    ea.rejectedSourceReplay.buildGatedOrCaseInstances(mb, sp("(preorder[1,4,a,c])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // (goal94[a,c]) a goal at main: the instance over (a, c).
    mb.intToBeProved.assignSet(gl::packStatementKey(mb.nameMap.encode("(goal94[a,c])"), gl::NameMap::MAIN_ID),
        nullptr, 0);
    ea.rejectedSourceReplay.buildGatedOrCaseInstances(mb, sp("(preorder[1,4,a,c])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "c")) != 0);
    gl::tests::GatedOrCopyRegistryFixture::clear();
}

// A case demand of a theorem, a rule spelled with rule variables, builds a
// gated rule's instance when the theorem has an instance in which its head is
// a goal of the block and its other premises are known statements; a head
// that fits no goal, or a fit whose other premise is not known, builds
// nothing (D-1056).
TEST(demand_built_rules, a_theorem_case_demand_builds_a_gated_instance) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::tests::GatedOrCopyRegistryFixture::clear();
    gl::Memory& mb = ea.body;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,11])!(=[9,11]))");
    ea.definitions.syncStaticImage();
    const std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10,11](in3[9,10,11,4])" + orCompact + "))";
    for (const std::string& text : { anchor, std::string("(implication9[])"), std::string("(in3[a,b,c,4])") })
        knowAtMain(mb, text);
    // The theorem's other premises are matched against the encoded statements.
    for (const std::string& text : { anchor, std::string("(in3[a,b,c,4])") })
        mb.intEncodedStatements.push_back(gl::encodeExpression(gl::StrSpan(text), sp("main"), mb.nameMap));
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltRuleTextCap];
    int32_t lengths[gl::kGatedOrDisjunctCap];
    ASSERT_EQ(ea.rejectedSourceReplay.gatedOrCopies(mb, gl::StrSpan(rule), sp("(implication9[])"), copies,
        lengths, gl::kGatedOrDisjunctCap), 2);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,c])"), std::string("main"));
    const int level[] = { 0 };
    // A theorem over the anchor whose premise (preorder[1,4,13,14]) binds 13
    // to a and 14 to c, so that its head (goal94[13,15]) reads (goal94[u_a,15]).
    const int32_t theorem = mb.ruleInterner.encode("(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[13,14](preorder[1,4,13,14])(>[15](in3[13,15,14,4])(goal94[13,15]))))");
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand, theorem, level, 1,
        mb.ruleInterner, arena);
    // Only the goal (goal94[c,b]), which the bound head does not fit: nothing.
    mb.intToBeProved.assignSet(gl::packStatementKey(mb.nameMap.encode("(goal94[c,b])"), gl::NameMap::MAIN_ID),
        nullptr, 0);
    ea.rejectedSourceReplay.buildGatedOrCaseInstances(mb, sp("(preorder[1,4,a,c])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // The goal (goal94[a,z]), which the bound head fits by text, while the
    // premise (in3[a,z,c,4]) is not known: nothing.
    mb.intToBeProved.assignSet(gl::packStatementKey(mb.nameMap.encode("(goal94[a,z])"), gl::NameMap::MAIN_ID),
        nullptr, 0);
    ea.rejectedSourceReplay.buildGatedOrCaseInstances(mb, sp("(preorder[1,4,a,c])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before);
    // (goal94[a,b]) a goal at main, which the bound head fits, with
    // (in3[a,b,c,4]) and the anchor known: the instance over (a, c).
    mb.intToBeProved.assignSet(gl::packStatementKey(mb.nameMap.encode("(goal94[a,b])"), gl::NameMap::MAIN_ID),
        nullptr, 0);
    ea.rejectedSourceReplay.buildGatedOrCaseInstances(mb, sp("(preorder[1,4,a,c])"), sp("main"));
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "c")) != 0);
    gl::tests::GatedOrCopyRegistryFixture::clear();
}

namespace {

/// The gated OR rule of the case-demand tests, held and registered in
/// @p ea's block with its anchor, carrier and the known sum a + b = c at
/// main; returns the rule text.
std::string registerGatedSumRule(gl::tests::ProverFixture& ea) {
    gl::Memory& mb = ea.body;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,11])!(=[9,11]))");
    ea.definitions.syncStaticImage();
    const std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10,11](in3[9,10,11,4])" + orCompact + "))";
    for (const std::string& text : { anchor, std::string("(implication9[])"), std::string("(in3[a,b,c,4])") })
        knowAtMain(mb, text);
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltRuleTextCap];
    int32_t lengths[gl::kGatedOrDisjunctCap];
    ASSERT_EQ(ea.rejectedSourceReplay.gatedOrCopies(mb, gl::StrSpan(rule), sp("(implication9[])"), copies,
        lengths, gl::kGatedOrDisjunctCap), 2);
    ASSERT_EQ(gl::GatedOrCopyRegistry::instance().ruleCount(), 1);
    return rule;
}

/// The same-iteration internal mail's statements of @p mb, decoded with
/// their levels, in id order.
std::vector<std::string> mailStatements(gl::Memory& mb) {
    std::vector<std::string> rows;
    const auto& statements = mb.sameIterationInternalMail.statements_;
    for (int32_t id = 1; id <= statements.count(); ++id) {
        const gl::IntMailStatementKey key = statements.decodeKey(id);
        std::string row = mb.nameMap.decode(static_cast<gl::NameId>(key.originalId)) + " @ "
            + mb.nameMap.decode(static_cast<gl::NameId>(key.validityId));
        for (const int32_t level : key.levels) row += " " + std::to_string(level);
        rows.push_back(row);
    }
    return rows;
}

}

// The gate of the gated OR rules' case builds, through
// `buildGatedOrCaseInstances` at main: no gated rule, a demand no trigger of a
// gated rule has the shape of, a shaped demand without a record and a shaped
// demand whose only record is of a rule that concludes no goal build nothing;
// a shaped demand with an induction-hypothesis record builds the instance, and
// so does, in a fresh block, a shaped demand with the record of a rule that
// concludes a goal of the block (D-729, D-751).
TEST(demand_built_rules, the_gated_case_gate_accepts_only_a_shaped_hypothesis_demand) {
    const int level[] = { 0 };
    const auto built = [](gl::tests::ProverFixture& ea, const char* text) {
        const std::size_t before = mailStatements(ea.body).size();
        ea.rejectedSourceReplay.buildGatedOrCaseInstances(ea.body, sp(text), sp("main"));
        return mailStatements(ea.body).size() - before;
    };
    {
        gl::tests::ProverFixture ea("Peano");
        const RegistryGuard guard;
        gl::tests::GatedOrCopyRegistryFixture::clear();
        gl::Memory& mb = ea.body;
        ASSERT_EQ(built(ea, "(preorder[1,4,a,c])"), 0u);
        const std::string rule = registerGatedSumRule(ea);
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        ASSERT_EQ(built(ea, "(in2[a,b,3])"), 0u);
        ASSERT_EQ(built(ea, "(preorder[1,4,a,c])"), 0u);
        const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
            std::string("(preorder[1,4,a,c])"), std::string("main"));
        gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand,
            mb.ruleInterner.encode("(>[](dummy[u_1])(d[u_1]))"), level, 1, mb.ruleInterner, arena);
        ASSERT_EQ(built(ea, "(preorder[1,4,a,c])"), 0u);
        mb.recursionAuxyImplId = mb.ruleInterner.encode("(>[]hypothesis(h[1]))");
        gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand, mb.recursionAuxyImplId,
            nullptr, 0, mb.ruleInterner, arena);
        ASSERT_EQ(built(ea, "(in2[a,b,3])"), 0u);
        ASSERT_EQ(built(ea, "(preorder[1,4,a,c])"), 1u);
        ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "c")) != 0);
        gl::tests::GatedOrCopyRegistryFixture::clear();
    }
    {
        gl::tests::ProverFixture ea("Peano");
        const RegistryGuard guard;
        gl::tests::GatedOrCopyRegistryFixture::clear();
        gl::Memory& mb = ea.body;
        const std::string rule = registerGatedSumRule(ea);
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
            std::string("(preorder[1,4,a,c])"), std::string("main"));
        gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand,
            mb.ruleInterner.encode("(>[](preorder[1,4,u_a,u_c])(goal94[u_a,u_c]))"), level, 1,
            mb.ruleInterner, arena);
        ASSERT_EQ(built(ea, "(preorder[1,4,a,c])"), 0u);
        mb.intToBeProved.assignSet(gl::packStatementKey(mb.nameMap.encode("(goal94[a,c])"), gl::NameMap::MAIN_ID),
            nullptr, 0);
        ASSERT_EQ(built(ea, "(preorder[1,4,a,c])"), 1u);
        ASSERT_TRUE(mb.nameMap.lookup(orInstance(rule, "a", "c")) != 0);
        gl::tests::GatedOrCopyRegistryFixture::clear();
    }
}

// The build writes the same mail, in the same order, as a plain scan over the
// known statement ids 1 to the known count: every statement known at main that
// matches the premise (in3[a,X,c,4]) in polarity, core, argument count and the
// arguments the demand binds names the OR instance over (a, c), in id order,
// once. Known statements of the premise's core in the other polarity, of
// another core and of the core with other arguments beside the one that binds
// take no part (D-729).
TEST(demand_built_rules, the_indexed_gated_case_build_writes_the_same_mail) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::tests::GatedOrCopyRegistryFixture::clear();
    gl::Memory& mb = ea.body;
    const std::string rule = registerGatedSumRule(ea);
    for (const char* text : { "!(in3[a,f,c,4])", "(in2[a,c,3])", "(in3[b,e,c,4])" })
        knowAtMain(mb, text);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,c])"), std::string("main"));
    mb.recursionAuxyImplId = mb.ruleInterner.encode("(>[]hypothesis(h[1]))");
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand, mb.recursionAuxyImplId,
        nullptr, 0, mb.ruleInterner, arena);
    // The oracle: a plain scan over the known statement ids.
    std::vector<std::string> expected;
    const int32_t knownN = mb.intKnownStatements.count();
    for (int32_t id = 1; id <= knownN; ++id) {
        const gl::StatementKey key = mb.intKnownStatements.decodeKey(id);
        if (key.validity != gl::NameMap::MAIN_ID) continue;
        const std::string statement = mb.nameMap.decode(key.orig);
        if (statement.rfind("(in3[", 0) != 0 || statement.size() < 7) continue;
        std::vector<std::string> args;
        std::string arg;
        for (std::size_t i = 5; i + 2 < statement.size(); ++i) {
            if (statement[i] == ',') {
                args.push_back(arg);
                arg.clear();
            } else {
                arg += statement[i];
            }
        }
        args.push_back(arg);
        if (args.size() != 4 || args[0] != "a" || args[2] != "c" || args[3] != "4") continue;
        const std::string row = orInstance(rule, "a", "c") + " @ main";
        if (std::find(expected.begin(), expected.end(), row) == expected.end()) expected.push_back(row);
    }
    ASSERT_EQ(expected.size(), 1u);
    const int32_t before = mb.sameIterationInternalMail.statements_.count();
    ea.rejectedSourceReplay.buildGatedOrCaseInstances(mb, sp("(preorder[1,4,a,c])"), sp("main"));
    const auto& statements = mb.sameIterationInternalMail.statements_;
    std::vector<std::string> written;
    for (int32_t id = before + 1; id <= statements.count(); ++id) {
        const gl::IntMailStatementKey key = statements.decodeKey(id);
        written.push_back(mb.nameMap.decode(static_cast<gl::NameId>(key.originalId)) + " @ "
            + mb.nameMap.decode(static_cast<gl::NameId>(key.validityId)));
    }
    ASSERT_EQ(written, expected);
    gl::tests::GatedOrCopyRegistryFixture::clear();
}

// ---------------------------------------------------------------------------
// The argument postings of the gated OR case join
// (ProverParameters::gated_or_lean_offer): a premise with an argument the
// binding already fixes reads only the known statements that hold that value
// there, and the offers collect the same bindings and write the same mail,
// history rows and block state as the scan of the whole bucket.
// ---------------------------------------------------------------------------

namespace {

/// The gated OR rule of the posting tests: from a + b = c and c + b = y the
/// disjunction a <= c or c <= y. A demand for a <= c binds a and c; the join
/// binds b from the first premise and y from the second. Registered and held
/// at main in @p ea's block, with its anchor and carrier known; returns the
/// rule text.
std::string registerGatedChainRule(gl::tests::ProverFixture& ea) {
    gl::Memory& mb = ea.body;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,11])!(preorder[1,4,11,12]))");
    ea.definitions.syncStaticImage();
    const std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10,11](in3[9,10,11,4])(>[12](in3[11,10,12,4])" + orCompact + ")))";
    for (const std::string& text : { anchor, std::string("(implication9[])") })
        knowAtMain(mb, text);
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltRuleTextCap];
    int32_t lengths[gl::kGatedOrDisjunctCap];
    ASSERT_EQ(ea.rejectedSourceReplay.gatedOrCopies(mb, gl::StrSpan(rule), sp("(implication9[])"), copies,
        lengths, gl::kGatedOrDisjunctCap), 2);
    ASSERT_EQ(gl::GatedOrCopyRegistry::instance().ruleCount(), 1);
    return rule;
}

/// Make @p text known at @p scope with level 0.
void knowAt(gl::Memory& mb, const std::string& text, gl::NameId scope) {
    const int level = 0;
    const gl::NameId id = mb.nameMap.encode(text);
    mb.intKnownStatements.insert(gl::StatementKey{ id, scope }, gl::StatementFlags{ true, false });
    mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, scope }, &level, 1);
}

/// The head instance of the one registered gated rule with each named
/// variable at its value (the anchor slots at their anchor values).
std::string gatedHeadInstance(const std::map<std::string, std::string>& named) {
    const gl::DemandBuiltRule& rule = gl::GatedOrCopyRegistry::instance().ruleAt(0);
    gl::StrSpan values[gl::kDemandBuiltBoundCap];
    for (int32_t b = 0; b < rule.boundCount; ++b) {
        const auto it = named.find(rule.sliceSpan(rule.bound[b]).toStdString());
        values[b] = it != named.end() ? gl::StrSpan(it->second) : rule.fixedSpan(b);
    }
    char buffer[gl::kDemandBuiltTextCap];
    const int32_t length = gl::instantiateDemandBuiltPart(rule, rule.head, values, buffer, gl::kDemandBuiltTextCap);
    return std::string(buffer, static_cast<std::size_t>(length));
}

/// File a case demand for @p text at @p scope whose record is the induction
/// hypothesis's.
void fileHypothesisDemand(gl::Memory& mb, const std::string& text, const std::string& scope) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    mb.recursionAuxyImplId = mb.ruleInterner.encode("(>[]hypothesis(h[1]))");
    const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, text, scope);
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand, mb.recursionAuxyImplId,
        nullptr, 0, mb.ruleInterner, arena);
}

/// What the posting tests compare with the switch on and off after each
/// offer: the internal mail's statements with their levels, the block's
/// names and the block's deload image (statements, admission maps, the mail
/// with its history rows).
struct GatedOfferState {
    std::vector<std::string> mail;
    std::vector<std::string> names;
    std::vector<std::vector<char>> dump;
    bool operator==(const GatedOfferState& other) const {
        return mail == other.mail && names == other.names && dump == other.dump;
    }
};

GatedOfferState gatedOfferState(gl::Memory& mb, const std::string& tag) {
    GatedOfferState state;
    state.mail = mailStatements(mb);
    for (gl::NameId id = 1; id <= mb.nameMap.nameCount(); ++id) state.names.push_back(mb.nameMap.decode(id));
    const std::filesystem::path directory = std::filesystem::path(".debug") / ("test_gated_or_lean_offer_" + tag);
    std::error_code error;
    std::filesystem::remove_all(directory, error);
    std::filesystem::create_directories(directory, error);
    for (const std::string& file : gl::lbdeload::dumpLbMemory(mb.lbMemory, "gated_or_lean_offer", 0,
             directory, 1 << 18)) {
        std::ifstream in(directory / file, std::ios::binary);
        state.dump.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    return state;
}

/// The offers of the posting tests in a fresh block, with the posting join
/// on or off; the state after each offer.
///
/// Known at main: a + b = c, a + d = c, a + h = c (h has no second premise),
/// x + b = c, c + b = e, c + b = f, c + d = g, c + b = y for y an
/// it_9 name (beyond the generation cap 1), c + d = k under another slot
/// value, and the negation of c + b = m (another bucket). Known at a child
/// scope only: c + d = n.
/// 1. The demand a <= c at main: the instances for e, f and g are built;
///    the it_9 binding is beyond the cap; h finds no second premise.
/// 2. Those three instances known at main: the same offer builds nothing.
/// 3. c + d = p known at main, its instance known at the child scope only;
///    c + d = n and its instance known at the child scope. The demand at the
///    child scope: the instance for p is built (its premises are at main, so
///    it fires at main, where it is unknown); the one for n is known.
/// 4. A demand whose fixed value no statement holds (a <= q): nothing.
/// 5. The demand c <= e (the other disjunct): a and b, x and b.
/// 6. c + b = c known; the demand c <= c: one statement for both premises
///    (diagonal in a hash batch).
/// 7. Every stored demand again through the per-burst offer, one shared index.
/// @p instances receives the instance texts of the demand a <= c for e, f,
/// g, p and n.
std::vector<GatedOfferState> gatedOfferStates(bool postings, std::map<std::string, std::string>& instances) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::tests::GatedOrCopyRegistryFixture::clear();
    gl::Memory& mb = ea.body;
    registerGatedChainRule(ea);
    for (const char* y : { "e", "f", "g", "p", "n" })
        instances[y] = gatedHeadInstance({ { "9", "a" }, { "11", "c" }, { "12", y } });
    const gl::NameId main = gl::NameMap::MAIN_ID;
    for (const char* text : { "(in3[a,b,c,4])", "(in3[a,d,c,4])", "(in3[a,h,c,4])", "(in3[x,b,c,4])",
                              "(in3[c,b,e,4])", "(in3[c,b,f,4])", "(in3[c,d,g,4])", "(in3[c,b,it_9_lev_0_1,4])",
                              "(in3[c,d,k,7])", "!(in3[c,b,m,4])" })
        knowAt(mb, text, main);
    const gl::NameId child = mb.nameMap.encodePush(main, sp("ordis_(or2[x,y])_((=[x,y]))"));
    const std::string childName = mb.nameMap.decode(child);
    knowAt(mb, "(in3[c,d,n,4])", child);
    const std::string tag = postings ? "postings" : "bucket";
    std::vector<GatedOfferState> states;
    const auto offer = [&](const char* text, const std::string& scope) {
        fileHypothesisDemand(mb, text, scope);
        ea.rejectedSourceReplay.buildGatedOrCaseInstances(mb, sp(text), gl::StrSpan(scope));
        states.push_back(gatedOfferState(mb, tag + "_" + std::to_string(states.size() + 1)));
    };
    offer("(preorder[1,4,a,c])", "main");
    for (const char* y : { "e", "f", "g" }) knowAt(mb, instances[y], main);
    offer("(preorder[1,4,a,c])", "main");
    knowAt(mb, "(in3[c,d,p,4])", main);
    knowAt(mb, instances["p"], child);
    knowAt(mb, instances["n"], child);
    offer("(preorder[1,4,a,c])", childName);
    offer("(preorder[1,4,q,c])", "main");
    offer("(preorder[1,4,c,e])", "main");
    knowAt(mb, "(in3[c,b,c,4])", main);
    offer("(preorder[1,4,c,c])", "main");
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    states.push_back(gatedOfferState(mb, tag + "_waiting"));
    gl::tests::GatedOrCopyRegistryFixture::clear();
    return states;
}

/// The value of an environment variable, empty when unset.
std::string gatedEnvironmentValue(const char* name) {
#ifdef _WIN32
    char value[64]{};
    std::size_t required = 0;
    const errno_t status = getenv_s(&required, value, sizeof(value), name);
    ASSERT_EQ(status, 0);
    return required == 0 ? std::string() : std::string(value);
#else
    const char* value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
#endif
}

}

// Every argument position and value of a bucket has a posting chain that
// holds exactly the bucket's nodes with that value there, in bucket order,
// with their number; a value no node holds at a position has none; a second
// build adds nothing; distinct (bucket, position, value) give distinct keys.
TEST(gated_or_lean_offer, postings_chain_the_nodes_of_each_argument_value_in_bucket_order) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::tests::GatedOrCopyRegistryFixture::clear();
    gl::Memory& mb = ea.body;
    registerGatedChainRule(ea);
    const gl::NameId main = gl::NameMap::MAIN_ID;
    const gl::NameId child = mb.nameMap.encodePush(main, sp("ordis_(or2[x,y])_((=[x,y]))"));
    for (const char* text : { "(in3[a,b,c,4])", "(in3[c,b,e,4])", "(in3[a,d,c,4])", "(in3[c,d,g,7])",
                              "!(in3[a,b,c,4])", "(in2[a,c,3])", "(in3[a,b,c,4,5])" })
        knowAt(mb, text, main);
    knowAt(mb, "(in3[c,b,a,4])", child);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int32_t held = 0;
    gl::GatedOrKnownIndex index(arena, &held, 1);
    index.ensureBuilt(mb);
    const int32_t bucket = index.findBucket(false, sp("in3"), 4);
    ASSERT_TRUE(bucket >= 0);
    index.ensurePostings(mb, bucket);
    // The oracle: the bucket's chain, each node's arguments sliced by hand.
    std::vector<int32_t> chain;
    std::vector<std::vector<std::string>> arguments;
    for (int32_t ni = index.heads[bucket]; ni != -1; ni = index.nodes[ni].next) {
        const std::string text = mb.nameMap.decode(index.nodes[ni].key.orig);
        const std::size_t open = text.find('[');
        std::vector<std::string> parts;
        std::string part;
        for (std::size_t i = open + 1; i + 2 < text.size(); ++i) {
            if (text[i] == ',') {
                parts.push_back(part);
                part.clear();
            } else {
                part += text[i];
            }
        }
        parts.push_back(part);
        chain.push_back(ni);
        arguments.push_back(parts);
    }
    ASSERT_EQ(chain.size(), 5u);
    int32_t chains = 0;
    for (int32_t j = 0; j < 4; ++j) {
        std::vector<std::string> seen;
        for (const std::vector<std::string>& parts : arguments) {
            ASSERT_EQ(parts.size(), 4u);
            if (holds(seen, parts[j])) continue;
            seen.push_back(parts[j]);
            std::vector<int32_t> expected;
            for (std::size_t k = 0; k < chain.size(); ++k)
                if (arguments[k][j] == parts[j]) expected.push_back(chain[k]);
            const int32_t list = index.postingFor(bucket, j, gl::StrSpan(parts[j]));
            ASSERT_TRUE(list >= 0);
            std::vector<int32_t> actual;
            for (int32_t at = index.postings[list].head; at != -1; at = index.postingNodes[at].next)
                actual.push_back(index.postingNodes[at].node);
            ASSERT_EQ(actual, expected);
            ASSERT_EQ(index.postings[list].count, static_cast<int32_t>(expected.size()));
            ++chains;
        }
    }
    ASSERT_EQ(index.postings.size(), chains);
    ASSERT_EQ(index.postingNodes.size(), static_cast<int32_t>(chain.size()) * 4);
    // a is held at positions 0 and 2, never at 1; z nowhere.
    ASSERT_EQ(index.postingFor(bucket, 1, sp("a")), -1);
    ASSERT_EQ(index.postingFor(bucket, 0, sp("z")), -1);
    ASSERT_TRUE(index.postingFor(bucket, 2, sp("a")) >= 0);
    const int32_t nodesBefore = index.postingNodes.size();
    index.ensurePostings(mb, bucket);
    ASSERT_EQ(index.postingNodes.size(), nodesBefore);
    ASSERT_NE(gl::GatedOrKnownIndex::postingKey(0, 1, 5), gl::GatedOrKnownIndex::postingKey(1, 0, 5));
    ASSERT_NE(gl::GatedOrKnownIndex::postingKey(0, 1, 5), gl::GatedOrKnownIndex::postingKey(0, 1, 6));
    ASSERT_NE(gl::GatedOrKnownIndex::postingKey(2, 0, 5),
              gl::GatedOrKnownIndex::postingKey(1, gl::ExecutionParameters::MAX_ARITY - 1, 5));
    gl::tests::GatedOrCopyRegistryFixture::clear();
}

// The offers write the instances the scenario names (switch on), and every
// offer leaves the same mail, history rows, names and block state with the
// posting join on and off.
TEST(gated_or_lean_offer, offers_write_the_same_state_with_postings_and_with_the_bucket) {
    std::map<std::string, std::string> instances;
    const std::vector<GatedOfferState> postings = gatedOfferStates(true, instances);
    std::map<std::string, std::string> bucketInstances;
    const std::vector<GatedOfferState> bucket = gatedOfferStates(false, bucketInstances);
    ASSERT_EQ(postings.size(), 7u);
    ASSERT_EQ(bucket.size(), postings.size());
    ASSERT_TRUE(instances == bucketInstances);
    const auto mailHolds = [](const GatedOfferState& state, const std::string& instance) {
        for (const std::string& row : state.mail)
            if (row.rfind(instance + " @ main", 0) == 0) return true;
        return false;
    };
    // 1. e, f and g built at main; the it_9 binding is not.
    ASSERT_EQ(postings[0].mail.size(), 3u);
    for (const char* y : { "e", "f", "g" })
        ASSERT_TRUE(mailHolds(postings[0], instances[y]));
    // 2. Nothing more.
    ASSERT_EQ(postings[1].mail, postings[0].mail);
    // 3. p built at main, n not.
    ASSERT_EQ(postings[2].mail.size(), 4u);
    ASSERT_TRUE(mailHolds(postings[2], instances["p"]));
    ASSERT_FALSE(mailHolds(postings[2], instances["n"]));
    // 4. Nothing more.
    ASSERT_EQ(postings[3].mail, postings[2].mail);
    for (std::size_t i = 0; i < postings.size(); ++i) {
        ASSERT_EQ(postings[i].mail, bucket[i].mail);
        ASSERT_EQ(postings[i].names, bucket[i].names);
        ASSERT_EQ(postings[i].dump.size(), bucket[i].dump.size());
        for (std::size_t k = 0; k < postings[i].dump.size(); ++k) ASSERT_TRUE(postings[i].dump[k] == bucket[i].dump[k]);
    }
}

// Equality introductions built on demand
// (D-815): the criterion, the eager
// firing's flags, the consumer exemption, the install levels, the three
// events (a goal, a known negation, a variable-copy request) and FTA chapter
// 473's lemma, which needs the variable-copy event.
namespace {

/// An OR over `(in2[x,y,F])` and the conjunction `x = X, y = Y`, minted in
/// the fixture's definitions; its premise over the bound variables 1 and 2
/// and the fixed names 9, 10 and 11; and the two introduction rules
/// `forEachOrIntroductionRule` writes for that premise.
struct IntroductionOr {
    std::string name;
    std::string premise;
    std::string membership;
    std::string equality;
};

/// The conjunction OR of @p ea and its introductions.
IntroductionOr conjunctionIntroductions(gl::tests::ProverFixture& ea) {
    const std::string conjunction = ea.structuralCompiler.compileExpression("(&(=[i,n])(=[p,a]))");
    const std::string mapped = ce::replaceKeysInString(conjunction,
        {{"i", "u_1"}, {"p", "u_2"}, {"n", "u_4"}, {"a", "u_5"}});
    IntroductionOr out;
    out.name = ea.orRuleCompiler.findOrMintOrOperator({"(in2[u_1,u_2,u_3])", mapped}, 5);
    ea.definitions.syncStaticImage();
    out.premise = "(" + out.name + "[1,2,u_11,u_9,u_10])";
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope scope(arena);
    gl::forEachOrIntroductionRule(ea.definitions, gl::StrSpan(out.premise), arena,
        [&](gl::StrSpan, const gl::StrSpan*, int32_t premiseN, gl::StrSpan rule) {
            (premiseN == 1 ? out.membership : out.equality) = rule.toStdString();
        });
    return out;
}

/// An OR over `(in2[x,F,G])` and the single equality `x = X`, its premise
/// over the bound variable 1 and the fixed names 8, 11 and 9, and its two
/// one-premise introductions.
IntroductionOr equalityIntroductions(gl::tests::ProverFixture& ea) {
    IntroductionOr out;
    std::vector<int> permutation;
    out.name = ea.orRuleCompiler.findOrMintOrOperator({"(in2[u_1,u_2,u_3])", "(=[u_1,u_4])"}, 4,
        nullptr, &permutation);
    // A retained OR may order its signature differently: its k-th parameter
    // takes the input slot permutation[k].
    const std::vector<std::string> arguments = { "1", "u_8", "u_11", "u_9" };
    out.premise = "(" + out.name + "[";
    for (std::size_t k = 0; k < arguments.size(); ++k) {
        if (k > 0) out.premise += ",";
        out.premise += permutation.empty() ? arguments[k]
            : arguments[static_cast<std::size_t>(permutation[k] - 1)];
    }
    out.premise += "])";
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope scope(arena);
    gl::forEachOrIntroductionRule(ea.definitions, gl::StrSpan(out.premise), arena,
        [&](gl::StrSpan, const gl::StrSpan* premises, int32_t, gl::StrSpan rule) {
            (premises[0].ptr[1] == '=' ? out.equality : out.membership) = rule.toStdString();
        });
    return out;
}

/// The instance of an OR named @p name over the given arguments.
std::string instanceOf(const std::string& name, const std::string& arguments) {
    return "(" + name + "[" + arguments + "])";
}

/// The instance of a one-variable introduction premise: its bound variable
/// 1 replaced by @p value, its fixed names without `u_`.
std::string groundOf(const std::string& premise, const std::string& value) {
    const std::size_t open = premise.find('[');
    std::string out = premise.substr(0, open + 1);
    std::size_t at = open + 1;
    while (at < premise.size() && premise[at] != ']') {
        std::size_t end = premise.find_first_of(",]", at);
        std::string argument = premise.substr(at, end - at);
        if (argument == "1") argument = value;
        else if (argument.rfind("u_", 0) == 0) argument = argument.substr(2);
        out += argument;
        if (premise[end] == ',') out += ",";
        at = premise[end] == ',' ? end + 1 : end;
    }
    return out + "])";
}

/// A Peano block on the anchor's key that holds @p rule at main, installed
/// with level 0 (an introduction's build reads the block's install levels,
/// never its carrier).
void holdIntroduction(gl::tests::ProverFixture& ea, gl::Memory& mb, const std::string& rule) {
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(gl::StrSpan(rule)),
                                                     mb.lbStateInterner.encode(sp("main")) });
    const int level = 0;
    ea.rejectedSourceReplay.recordEqualityIntroductionLevels(mb, gl::StrSpan(rule), sp("main"), &level, 1);
}

/// The statements one internal-mail channel holds at main.
std::vector<std::string> mailAtMain(gl::Memory& mb, const gl::ColdMail& mail) {
    std::vector<std::string> texts;
    for (const auto& row : gl::decodeInternalMailStatements(mail, mb.nameMap))
        if (row.first.validityName == "main") texts.push_back(row.first.original);
    std::sort(texts.begin(), texts.end());
    return texts;
}

/// The `implication` history rows of one key, each its dependency list.
std::vector<std::vector<gl::ExpressionWithValidity>> implicationRows(gl::Memory& mb,
    const std::string& expression, const std::string& scope) {
    std::vector<std::vector<gl::ExpressionWithValidity>> rows;
    for (const auto& entry : gl::decodeOriginMapSorted(mb.exprOriginMap, mb.originInterner)) {
        if (entry.first.first != expression || entry.first.second != scope) continue;
        for (const auto& row : entry.second)
            if (row.first == "implication") rows.push_back(row.second);
    }
    return rows;
}

}

TEST(equality_introductions, analyze_accepts_an_or_introduction_over_equalities) {
    gl::tests::ProverFixture ea("Peano");
    const IntroductionOr two = conjunctionIntroductions(ea);
    ASSERT_EQ(two.equality, "(>[1](=[1,u_9])(>[2](=[2,u_10])" + two.premise + "))");
    gl::DemandBuiltRule parsed;
    ASSERT_TRUE(gl::analyzeEqualityIntroductionRule(gl::StrSpan(two.equality), sp("(implication9[])"),
        ea.definitions, parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::EqualityIntroduction);
    ASSERT_EQ(parsed.premiseCount, 2);
    ASSERT_EQ(parsed.boundCount, 2);
    ASSERT_EQ(parsed.sliceSpan(parsed.premises[0]).toStdString(), "(=[1,u_9])");
    ASSERT_EQ(parsed.sliceSpan(parsed.premises[1]).toStdString(), "(=[2,u_10])");
    ASSERT_EQ(parsed.sliceSpan(parsed.head).toStdString(), two.premise);
    ASSERT_TRUE(parsed.fixedSpan(0).len == 0 && parsed.fixedSpan(1).len == 0);
    ASSERT_TRUE(templatesOf(parsed, gl::DemandBuiltTrigger::Goal) == std::vector<std::string>{ two.premise });
    ASSERT_TRUE(templatesOf(parsed, gl::DemandBuiltTrigger::Negation) == std::vector<std::string>{ "!" + two.premise });
    ASSERT_TRUE(templatesOf(parsed, gl::DemandBuiltTrigger::Refutation).empty());
    ASSERT_TRUE(templatesOf(parsed, gl::DemandBuiltTrigger::CaseDemand).empty());
    // No witness template: a demand key never matches it.
    gl::StrSpan values[gl::kDemandBuiltBoundCap];
    ASSERT_FALSE(gl::matchDemandBuiltWitness(parsed, sp("(in3[a,b,marker,4])"), values));
    // The decision needs no anchor: a block without anchor arguments defers it.
    gl::DemandBuiltRule anchorless;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(two.equality), sp("(implication9[])"), ea.definitions,
        gl::StrSpan(ea.anchorInfo.name), nullptr, 0, anchorless));
    ASSERT_TRUE(anchorless.kind == gl::DemandBuiltKind::EqualityIntroduction);
    // A single equality disjunct introduces with one premise.
    const IntroductionOr one = equalityIntroductions(ea);
    ASSERT_EQ(one.equality, "(>[1](=[1,u_9])" + one.premise + ")");
    ASSERT_TRUE(gl::analyzeEqualityIntroductionRule(gl::StrSpan(one.equality), sp("(implication9[])"),
        ea.definitions, parsed));
    ASSERT_EQ(parsed.premiseCount, 1);
    ASSERT_EQ(parsed.boundCount, 1);
}

TEST(equality_introductions, analyze_unfolds_nested_or_and_nested_and_with_parameter_renaming) {
    gl::CompiledDefinitionRegistry defs;
    auto& exprs = gl::CompiledDefinitionFixture::compiledExpressions(defs);
    exprs["andInner"] = gl::LogicalEntity("and",
        {"(=[x,kx])", "(=[y,ky])"}, "(andInner[x,y,kx,ky])", 4);
    exprs["andOuter"] = gl::LogicalEntity("and",
        {"(andInner[c,a,kc,ka])", "(=[b,kb])"}, "(andOuter[a,b,c,ka,kb,kc])", 6);
    exprs["orInner"] = gl::LogicalEntity("or",
        {"(=[u,k0])", "(andOuter[w,v,u,kw,kv,ku])"}, "(orInner[u,v,w,ku,kv,kw,k0])", 7);
    exprs["orOuter"] = gl::LogicalEntity("or",
        {"(orInner[r,q,p,kr,kq,kp,k0])", "(=[p,k1])"}, "(orOuter[p,q,r,kp,kq,kr,k0,k1])", 8);
    gl::CompiledDefinitionFixture::sync(defs);

    gl::DemandBuiltRule parsed;
    const std::string ruleNested =
        "(>[3](=[3,u_9])(>[1](=[1,u_10])(>[2](=[2,u_11])(orOuter[1,2,3,u_10,u_11,u_9,u_7,u_8]))))";
    ASSERT_TRUE(gl::analyzeEqualityIntroductionRule(gl::StrSpan(ruleNested), sp("(implication9[])"), defs, parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::EqualityIntroduction);
    ASSERT_EQ(parsed.premiseCount, 3);
    ASSERT_EQ(parsed.boundCount, 3);

    const std::string ruleBacktrack =
        "(>[1](=[1,u_8])(orOuter[1,u_5,u_6,u_10,u_11,u_9,u_7,u_8]))";
    ASSERT_TRUE(gl::analyzeEqualityIntroductionRule(gl::StrSpan(ruleBacktrack), sp("(implication9[])"), defs, parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::EqualityIntroduction);
    ASSERT_EQ(parsed.premiseCount, 1);
    ASSERT_EQ(parsed.boundCount, 1);

    const std::string ruleWrongOrder =
        "(>[1](=[1,u_10])(>[3](=[3,u_9])(>[2](=[2,u_11])(orOuter[1,2,3,u_10,u_11,u_9,u_7,u_8]))))";
    ASSERT_FALSE(gl::analyzeEqualityIntroductionRule(gl::StrSpan(ruleWrongOrder), sp("(implication9[])"), defs, parsed));
}

// An equality introduction of ten premises, the ten conjuncts of one
// disjunct of its OR head, is analysed like a short one, directly and
// through analyzeDemandBuiltRule (D-1107).
TEST(equality_introductions, analyze_accepts_an_introduction_of_ten_premises) {
    gl::CompiledDefinitionRegistry defs;
    auto& exprs = gl::CompiledDefinitionFixture::compiledExpressions(defs);
    std::string values;
    std::string keys;
    std::vector<std::string> conjuncts;
    for (int32_t k = 0; k < 10; ++k) {
        const std::string a = "a" + std::to_string(k);
        const std::string kk = "k" + std::to_string(k);
        values += (k > 0 ? "," : "") + a;
        keys += (k > 0 ? "," : "") + kk;
        conjuncts.push_back("(=[" + a + "," + kk + "])");
    }
    gl::LogicalEntity andTen;
    andTen.category = "and";
    andTen.signature = "(andTen[" + values + "," + keys + "])";
    andTen.arity = 20;
    andTen.elements = conjuncts;
    exprs["andTen"] = andTen;
    gl::LogicalEntity orTen;
    orTen.category = "or";
    orTen.signature = "(orTen[" + values + "," + keys + ",z])";
    orTen.arity = 21;
    orTen.elements = { andTen.signature, "(=[a0,z])" };
    exprs["orTen"] = orTen;
    gl::CompiledDefinitionFixture::sync(defs);

    std::string rule;
    std::string headValues;
    std::string headKeys;
    for (int32_t k = 0; k < 10; ++k) {
        const std::string v = std::to_string(k + 1);
        const std::string key = "u_" + std::to_string(k + 11);
        rule += "(>[" + v + "](=[" + v + "," + key + "])";
        headValues += (k > 0 ? "," : "") + v;
        headKeys += (k > 0 ? "," : "") + key;
    }
    rule += "(orTen[" + headValues + "," + headKeys + ",u_21])" + std::string(10, ')');
    gl::DemandBuiltRule parsed;
    ASSERT_TRUE(gl::analyzeEqualityIntroductionRule(gl::StrSpan(rule), sp("(implication9[])"), defs, parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::EqualityIntroduction);
    ASSERT_EQ(parsed.premiseCount, 10);
    ASSERT_EQ(parsed.boundCount, 10);
    ASSERT_EQ(parsed.sliceSpan(parsed.premises[9]).toStdString(), std::string("(=[10,u_20])"));
    gl::DemandBuiltRule viaDemand;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(rule), sp("(implication9[])"), defs,
        sp("AnchorPeano"), nullptr, 0, viaDemand));
    ASSERT_TRUE(viaDemand.kind == gl::DemandBuiltKind::EqualityIntroduction);
    ASSERT_EQ(viaDemand.premiseCount, 10);
}

TEST(equality_introductions, analyze_rejects_every_other_rule) {
    gl::tests::ProverFixture ea("Peano");
    const PeanoAnchors anchors;
    const IntroductionOr two = conjunctionIntroductions(ea);
    gl::DemandBuiltRule parsed;
    const auto rejects = [&](const std::string& rule) {
        return !gl::analyzeEqualityIntroductionRule(gl::StrSpan(rule), sp("(implication9[])"), ea.definitions, parsed);
    };
    // The membership introduction of the same OR, and a typed OR theorem.
    ASSERT_TRUE(rejects(two.membership));
    const std::string orCompact =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    ea.definitions.syncStaticImage();
    ASSERT_TRUE(rejects(typedOrRule(ea, orCompact)));
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(typedOrRule(ea, orCompact)), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::OrHead);
    // The conjuncts out of order, one conjunct alone, a negated equality, an
    // extra equality, and an existence head.
    ASSERT_TRUE(rejects("(>[2](=[2,u_10])(>[1](=[1,u_9])" + two.premise + "))"));
    ASSERT_TRUE(rejects("(>[1,2](=[1,u_9])" + two.premise + ")"));
    ASSERT_TRUE(rejects("(>[1]!(=[1,u_9])(>[2](=[2,u_10])" + two.premise + "))"));
    ASSERT_TRUE(rejects("(>[1](=[1,u_9])(>[2](=[2,u_10])(>[](=[1,2])" + two.premise + ")))"));
    ASSERT_TRUE(rejects("(>[1](=[1,u_9])(>[2](=[2,u_10])(existence1[u_1,1,2,u_4])))"));
    ASSERT_TRUE(rejects(kSumRule));
}

TEST(equality_introductions, deferral_records_the_flags_of_the_eager_firing) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const IntroductionOr two = conjunctionIntroductions(ea);
    const IntroductionOr one = equalityIntroductions(ea);
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(two.equality), sp("(implication9[])")));
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(one.equality), sp("(implication9[])")));
    const gl::DemandBuiltRule* twoRecord = registry.find(gl::StrSpan(two.equality));
    const gl::DemandBuiltRule* oneRecord = registry.find(gl::StrSpan(one.equality));
    ASSERT_TRUE(twoRecord != nullptr && twoRecord->kind == gl::DemandBuiltKind::EqualityIntroduction);
    ASSERT_TRUE(oneRecord != nullptr && oneRecord->kind == gl::DemandBuiltKind::EqualityIntroduction);
    // D-241 tags the one-premise introduction only; both premises hold a
    // fixed argument (D-32), neither is a subset exclusion (I-184).
    ASSERT_TRUE(twoRecord->firingDisintegrates && twoRecord->firingAllowsOrDisintegration);
    ASSERT_TRUE(!oneRecord->firingDisintegrates && oneRecord->firingAllowsOrDisintegration);
    const gl::StrSpan onePremise = oneRecord->sliceSpan(oneRecord->premises[0]);
    ASSERT_TRUE(ea.hashRuleClassifier.isOrIntroInstall(&onePremise, 1, oneRecord->sliceSpan(oneRecord->head)));
    // The membership introduction stays an ordinary rule.
    ASSERT_FALSE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(two.membership), sp("(implication9[])")));
    ASSERT_EQ(registry.count(), 2);
}

TEST(equality_introductions, the_eager_reference_world_defers_none) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const IntroductionOr two = conjunctionIntroductions(ea);
    gl::tests::RejectedSourceReplayFixture::keepEqualityIntroductionsEager(ea.rejectedSourceReplay);
    ASSERT_FALSE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(two.equality), sp("(implication9[])")));
    ASSERT_EQ(gl::DemandBuiltRuleRegistry::instance().count(), 0);
    // The other kinds are deferred as before.
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier)));
}

TEST(equality_introductions, the_registry_answers_each_kind) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const PeanoAnchors anchors;
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    const IntroductionOr two = conjunctionIntroductions(ea);
    gl::DemandBuiltRule introduction;
    ASSERT_TRUE(gl::analyzeEqualityIntroductionRule(gl::StrSpan(two.equality), sp("(implication9[])"),
        ea.definitions, introduction));
    ASSERT_FALSE(registry.hasEqualityIntroductions() || registry.hasWitnessRules() || registry.hasOrRules());
    registry.add(introduction);
    ASSERT_TRUE(registry.hasEqualityIntroductions());
    ASSERT_FALSE(registry.hasWitnessRules() || registry.hasOrRules());
    // Its head and its negation are trigger shapes; no refutation is.
    ASSERT_TRUE(registry.hasOrTrigger(gl::StrSpan(instanceOf(two.name, "a,b,11,9,10")), gl::DemandBuiltTrigger::Goal));
    ASSERT_TRUE(registry.hasOrTrigger(gl::StrSpan("!" + instanceOf(two.name, "a,b,11,9,10")),
        gl::DemandBuiltTrigger::Negation));
    ASSERT_FALSE(registry.hasOrTrigger(gl::StrSpan("!" + instanceOf(two.name, "a,b,11,9,10")),
        gl::DemandBuiltTrigger::Refutation));
    // The OR builds visit it in rule-text order with the typed OR theorems.
    int32_t order[gl::kDemandBuiltInlineRules];
    ASSERT_EQ(registry.orderedOrRules(order, registry.count()), 1);
    gl::DemandBuiltRule sum;
    ASSERT_TRUE(analyze(ea.definitions, kSumRule, anchors.spans, 6, sum));
    registry.add(sum);
    ASSERT_TRUE(registry.hasWitnessRules());
    ASSERT_EQ(registry.orderedOrRules(order, registry.count()), 1);
}

TEST(equality_introductions, consumers_of_the_head_stay_installed) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const PeanoAnchors anchors;
    gl::Memory& mb = ea.body;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const IntroductionOr two = conjunctionIntroductions(ea);
    const std::string consumer = "(>[1,2]" + two.premise + "(in2[1,2,u_12]))";
    const std::string carrier = "(in2[9,10,12])";
    const int levels[1] = { 0 };
    ea.compactRuleProcessor.installExpandedImplication(mb, gl::StrSpan(two.equality), sp("main"),
        gl::StrSpan(carrier), 0, 0, levels, 1, gl::StrSpan(carrier), sp("main"));
    // The introduction is held, not in hash memory, with its install levels.
    ASSERT_TRUE(mb.ruleInterner.lookup(gl::StrSpan(two.equality)) == 0);
    const int32_t textId = mb.lbStateInterner.lookup(gl::StrSpan(two.equality));
    const int32_t mainId = mb.lbStateInterner.lookup(sp("main"));
    ASSERT_TRUE(mb.expandedImplications.contains(gl::LbStatePairKey{ textId, mainId }));
    const int32_t install = mb.equalityIntroductionLevels.lookup(gl::packInt32Pair(textId, mainId));
    ASSERT_TRUE(install != 0 && mb.equalityIntroductionLevels.runLen(install) == 1
        && mb.equalityIntroductionLevels.valueAt(install, 0) == 0);
    // Its consumer is installed (no citation assert fires).
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    ASSERT_FALSE(registry.citesHead(gl::StrSpan(two.premise)));
    ea.compactRuleProcessor.installExpandedImplication(mb, gl::StrSpan(consumer), sp("main"),
        gl::StrSpan(carrier), 0, 0, levels, 1, gl::StrSpan(carrier), sp("main"));
    ASSERT_TRUE(mb.ruleInterner.lookup(gl::StrSpan(consumer)) != 0);
    ASSERT_TRUE(mb.overallHashMemory.originals.count() > 0);
    // The other kinds keep the citation check.
    gl::DemandBuiltRule sum;
    ASSERT_TRUE(analyze(ea.definitions, kSumRule, anchors.spans, 6, sum));
    registry.add(sum);
    ASSERT_TRUE(registry.citesHead(sp("(existence1[u_1,9,10,u_4])")));
    ASSERT_FALSE(registry.citesHead(gl::StrSpan(two.premise)));
}

TEST(equality_introductions, install_levels_are_recorded_for_introductions_only) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const IntroductionOr two = conjunctionIntroductions(ea);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(two.equality), sp("(implication9[])")));
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier)));
    const auto hold = [&](const std::string& rule) {
        const int32_t textId = mb.lbStateInterner.encode(gl::StrSpan(rule));
        const int32_t scopeId = mb.lbStateInterner.encode(sp("main"));
        mb.expandedImplications.mint(gl::LbStatePairKey{ textId, scopeId });
        return gl::packInt32Pair(textId, scopeId);
    };
    const int64_t introductionKey = hold(two.equality);
    const int64_t sumKey = hold(kSumRule);
    const int levels[2] = { 2, 5 };
    ea.rejectedSourceReplay.recordEqualityIntroductionLevels(mb, gl::StrSpan(two.equality), sp("main"), levels, 2);
    int32_t row = mb.equalityIntroductionLevels.lookup(introductionKey);
    ASSERT_TRUE(row != 0 && mb.equalityIntroductionLevels.runLen(row) == 2
        && mb.equalityIntroductionLevels.valueAt(row, 0) == 2 && mb.equalityIntroductionLevels.valueAt(row, 1) == 5);
    // A later hold replaces the run; the non-derived tier records no level.
    const int nonDerived[1] = { -1 };
    ea.rejectedSourceReplay.recordEqualityIntroductionLevels(mb, gl::StrSpan(two.equality), sp("main"), nonDerived, 1);
    row = mb.equalityIntroductionLevels.lookup(introductionKey);
    ASSERT_TRUE(row != 0 && mb.equalityIntroductionLevels.runLen(row) == 0);
    // An operator totality records nothing.
    ea.rejectedSourceReplay.recordEqualityIntroductionLevels(mb, gl::StrSpan(kSumRule), sp("main"), levels, 2);
    ASSERT_EQ(mb.equalityIntroductionLevels.lookup(sumKey), 0);
}

TEST(equality_introductions, a_goal_equal_to_an_instance_builds_it_once_its_equalities_are_known) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const IntroductionOr two = conjunctionIntroductions(ea);
    holdIntroduction(ea, mb, two.equality);
    knowAtMain(mb, "(=[a,9])");
    const std::string instance = instanceOf(two.name, "a,b,11,9,10");
    ASSERT_TRUE(gl::DemandBuiltRuleRegistry::instance().hasOrTrigger(gl::StrSpan(instance),
        gl::DemandBuiltTrigger::Goal));
    const int64_t goal = gl::packStatementKey(mb.nameMap.encode(instance), gl::NameMap::MAIN_ID);
    mb.intToBeProved.assignSet(goal, nullptr, 0);
    mb.pendingDeferredOrEvents.push_back(goal);
    const std::vector<std::string> before = mailAtMain(mb, mb.sameIterationInternalMail);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    // Without (=[b,10]) nothing is built; the goal waits for it.
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail) == before);
    const gl::NameId missing = mb.nameMap.lookup("(=[b,10])");
    ASSERT_TRUE(missing != 0 && mb.deferredOrWaiting.lookup(static_cast<int32_t>(missing)) != 0);
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "(=[b,10])"));
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    std::vector<std::string> expected = before;
    expected.push_back(instance);
    std::sort(expected.begin(), expected.end());
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail) == expected);
}

TEST(equality_introductions, a_known_negation_of_an_instance_builds_it) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const IntroductionOr two = conjunctionIntroductions(ea);
    holdIntroduction(ea, mb, two.equality);
    const std::string instance = instanceOf(two.name, "a,b,11,9,10");
    // Rows of other shapes are no events: an unrelated negation, the
    // positive instance.
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "!(in2[a,b,3])"));
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, instanceOf(two.name, "c,d,11,9,10")));
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 0);
    // The negation without its equalities builds nothing.
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "!" + instance));
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    const std::vector<std::string> before = mailAtMain(mb, mb.sameIterationInternalMail);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail) == before);
    // Its equalities arrive: exactly the instance is built.
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "(=[a,9])"));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail) == before);
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "(=[b,10])"));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    std::vector<std::string> expected = before;
    expected.push_back(instance);
    std::sort(expected.begin(), expected.end());
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail) == expected);
}

TEST(equality_introductions, a_variable_copy_request_builds_the_instance_on_the_copies) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.trackHistory = true;
    gl::Memory& mb = ea.body;
    const IntroductionOr two = conjunctionIntroductions(ea);
    holdIntroduction(ea, mb, two.equality);
    const gl::StrSpan copied[2] = { sp("9"), sp("10") };
    const gl::StrSpan copies[2] = { sp("9_copy"), sp("10_copy") };
    const std::string premise = instanceOf(two.name, "9,10,11,9,10");
    const std::string instance = instanceOf(two.name, "9_copy,10_copy,11,9,10");
    // A premise of another OR, and a premise whose argument the check could
    // not copy, request nothing.
    ea.rejectedSourceReplay.requestEqualityIntroductions(mb, sp("(in2[9,10,11])"), copied, copies, 2,
        nullptr, 0, sp("main"));
    ea.rejectedSourceReplay.requestEqualityIntroductions(mb, gl::StrSpan(premise), copied, copies, 1,
        copied + 1, 1, sp("main"));
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 0);
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 0);
    // The request spells the copies.
    ea.rejectedSourceReplay.requestEqualityIntroductions(mb, gl::StrSpan(premise), copied, copies, 2,
        nullptr, 0, sp("main"));
    const int64_t request = gl::packStatementKey(mb.nameMap.lookup(gl::StrSpan(instance)), gl::NameMap::MAIN_ID);
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 1);
    ASSERT_TRUE(mb.equalityIntroductionRequests.lookup(request) != 0);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    // A repeated request is not staged again.
    ea.rejectedSourceReplay.requestEqualityIntroductions(mb, gl::StrSpan(premise), copied, copies, 2,
        nullptr, 0, sp("main"));
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    // Without the copies' equalities nothing is built.
    const std::vector<std::string> before = mailAtMain(mb, mb.sameIterationInternalMail);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail) == before);
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "(=[9_copy,9])"));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail) == before);
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "(=[10_copy,10])"));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    std::vector<std::string> expected = before;
    expected.push_back(instance);
    std::sort(expected.begin(), expected.end());
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail) == expected);
    // The eager firing's history row: the rule, then the premises.
    bool cited = false;
    for (const auto& row : gl::decodeInternalMailOrigins(mb.sameIterationInternalMail, mb.originInterner)) {
        if (row.first.original != instance || row.first.validityName != "main") continue;
        for (const auto& line : row.second) {
            cited = cited || (line.first == "implication" && line.second.size() == 3
                && line.second[0].original == two.equality
                && line.second[1].original == "(=[10_copy,10])" && line.second[2].original == "(=[9_copy,9])");
        }
    }
    ASSERT_TRUE(cited);
}

TEST(equality_introductions, a_built_instance_carries_the_eager_signals) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const IntroductionOr two = conjunctionIntroductions(ea);
    const IntroductionOr one = equalityIntroductions(ea);
    holdIntroduction(ea, mb, two.equality);
    holdIntroduction(ea, mb, one.equality);
    knowAtMain(mb, "(=[a,9])");
    knowAtMain(mb, "(=[b,10])");
    const auto signalOf = [&](const std::string& text) {
        return mb.sameIterationInternalMail.getDisintegrationSignal(
            gl::packOriginKey(mb.nameMap.lookup(gl::StrSpan(text)), gl::NameMap::MAIN_ID));
    };
    for (const std::string& instance : { instanceOf(two.name, "a,b,11,9,10"), groundOf(one.premise, "a") }) {
        gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtMain(mb, "!" + instance));
    }
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    // The two-premise introduction's head may be disintegrated and open its
    // OR; the one-premise introduction's may only open it (D-241).
    ASSERT_TRUE(signalOf(instanceOf(two.name, "a,b,11,9,10")) == std::make_pair(false, true));
    ASSERT_TRUE(signalOf(groundOf(one.premise, "a")) == std::make_pair(true, true));
}

TEST(equality_introductions, a_newly_held_introduction_stages_the_events_before_it) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const IntroductionOr two = conjunctionIntroductions(ea);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(two.equality), sp("(implication9[])")));
    for (const char* known : { "(=[a,9])", "(=[b,10])", "(=[c,9])", "(=[d,10])", "(=[9_copy,9])", "(=[10_copy,10])" })
        knowAtMain(mb, known);
    // A negation, a goal and a request filed before the block holds the rule.
    const int64_t negation = knowAtMain(mb, "!" + instanceOf(two.name, "a,b,11,9,10"));
    const int64_t goal = gl::packStatementKey(mb.nameMap.encode(instanceOf(two.name, "c,d,11,9,10")),
        gl::NameMap::MAIN_ID);
    mb.intToBeProved.assignSet(goal, nullptr, 0);
    const gl::StrSpan copied[2] = { sp("9"), sp("10") };
    const gl::StrSpan copies[2] = { sp("9_copy"), sp("10_copy") };
    ea.rejectedSourceReplay.requestEqualityIntroductions(mb, gl::StrSpan(instanceOf(two.name, "9,10,11,9,10")),
        copied, copies, 2, nullptr, 0, sp("main"));
    const std::vector<std::string> before = mailAtMain(mb, mb.sameIterationInternalMail);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail) == before);
    // The rule arrives: the three events are staged and build their instances.
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(gl::StrSpan(two.equality)),
                                                     mb.lbStateInterner.encode(sp("main")) });
    const int level = 0;
    ea.rejectedSourceReplay.recordEqualityIntroductionLevels(mb, gl::StrSpan(two.equality), sp("main"), &level, 1);
    ea.rejectedSourceReplay.stageExistingDeferredOrEvents(mb, gl::StrSpan(two.equality));
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 3);
    std::vector<int64_t> staged;
    for (int32_t i = 0; i < mb.pendingDeferredOrEvents.size(); ++i) staged.push_back(mb.pendingDeferredOrEvents[i]);
    ASSERT_TRUE(std::find(staged.begin(), staged.end(), negation) != staged.end());
    ASSERT_TRUE(std::find(staged.begin(), staged.end(), goal) != staged.end());
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    std::vector<std::string> expected = before;
    for (const std::string& arguments : { "a,b,11,9,10", "c,d,11,9,10", "9_copy,10_copy,11,9,10" })
        expected.push_back(instanceOf(two.name, arguments));
    std::sort(expected.begin(), expected.end());
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail) == expected);
}

namespace {

/// The equality introduction of an OR over `(in2[u_1,u_2,u_3])` and
/// @p disjunct (over `u_1..u_3`), for the OR premise over @p arguments in
/// input-slot order; empty when the OR has no equality introduction.
std::string equalityIntroductionOf(gl::tests::ProverFixture& ea, const std::string& disjunct,
    const std::vector<std::string>& arguments) {
    std::vector<int> permutation;
    const std::string name = ea.orRuleCompiler.findOrMintOrOperator({ "(in2[u_1,u_2,u_3])", disjunct }, 3,
        nullptr, &permutation);
    // A retained OR may order its signature differently: its k-th parameter
    // takes the input slot permutation[k].
    std::string premise = "(" + name + "[";
    for (std::size_t k = 0; k < arguments.size(); ++k) {
        if (k > 0) premise += ",";
        premise += permutation.empty() ? arguments[k] : arguments[static_cast<std::size_t>(permutation[k] - 1)];
    }
    premise += "])";
    std::string rule;
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope scope(arena);
    gl::forEachOrIntroductionRule(ea.definitions, gl::StrSpan(premise), arena,
        [&](gl::StrSpan, const gl::StrSpan* premises, int32_t, gl::StrSpan text) {
            if (premises[0].ptr[1] == '=') rule = text.toStdString();
        });
    return rule;
}

/// Install @p rule at main through the block's install door, as the
/// expansion of a compact implication installs it.
void installAtMain(gl::tests::ProverFixture& ea, gl::Memory& mb, const std::string& rule) {
    const std::string carrier = "(in2[9,10,12])";
    const int levels[1] = { 0 };
    ea.compactRuleProcessor.installExpandedImplication(mb, gl::StrSpan(rule), sp("main"),
        gl::StrSpan(carrier), 0, 0, levels, 1, gl::StrSpan(carrier), sp("main"));
}

}

// D-920: a join batch has no
// variable copies, so a newly held introduction requests its reflexive
// instance; its premises hold by reflexivity and the drain builds it.
TEST(equality_introductions, a_join_block_requests_the_reflexive_instance_of_a_newly_held_introduction) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.trackHistory = true;
    ea.parameters.inference_engine = gl::InferenceEngine::join;
    gl::Memory& mb = ea.body;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const IntroductionOr two = conjunctionIntroductions(ea);
    installAtMain(ea, mb, two.equality);
    // Each bound variable takes the fixed name its premise equates it with.
    const std::string instance = instanceOf(two.name, "9,10,11,9,10");
    const gl::NameId instanceId = mb.nameMap.lookup(gl::StrSpan(instance));
    ASSERT_TRUE(instanceId != 0);
    const int64_t request = gl::packStatementKey(instanceId, gl::NameMap::MAIN_ID);
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 1);
    ASSERT_TRUE(mb.equalityIntroductionRequests.lookup(request) != 0);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    ASSERT_EQ(mb.pendingDeferredOrEvents[0], request);
    const std::vector<std::string> before = mailAtMain(mb, mb.sameIterationInternalMail);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    std::vector<std::string> expected = before;
    expected.push_back(instance);
    std::sort(expected.begin(), expected.end());
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail) == expected);
    // The firing's history row: the rule at main, then the reflexive
    // premises at main, in expression order.
    bool cited = false;
    for (const auto& row : gl::decodeInternalMailOrigins(mb.sameIterationInternalMail, mb.originInterner)) {
        if (row.first.original != instance || row.first.validityName != "main") continue;
        for (const auto& line : row.second) {
            cited = cited || (line.first == "implication" && line.second.size() == 3
                && line.second[0].original == two.equality && line.second[0].validityName == "main"
                && line.second[1].original == "(=[10,10])" && line.second[1].validityName == "main"
                && line.second[2].original == "(=[9,9])" && line.second[2].validityName == "main");
        }
    }
    ASSERT_TRUE(cited);
}

TEST(equality_introductions, a_hash_block_requests_no_reflexive_instance) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.inference_engine = gl::InferenceEngine::hash;
    gl::Memory& mb = ea.body;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const IntroductionOr two = conjunctionIntroductions(ea);
    installAtMain(ea, mb, two.equality);
    // The rule is held, as in a join batch, but nothing is requested.
    const gl::DemandBuiltRule* held = gl::DemandBuiltRuleRegistry::instance().find(gl::StrSpan(two.equality));
    ASSERT_TRUE(held != nullptr && held->kind == gl::DemandBuiltKind::EqualityIntroduction);
    ASSERT_TRUE(mb.expandedImplications.contains(gl::LbStatePairKey{
        mb.lbStateInterner.lookup(gl::StrSpan(two.equality)), mb.lbStateInterner.lookup(sp("main")) }));
    ea.rejectedSourceReplay.requestReflexiveInstance(mb, gl::StrSpan(two.equality), sp("main"));
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 0);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 0);
    ASSERT_EQ(mb.nameMap.lookup(gl::StrSpan(instanceOf(two.name, "9,10,11,9,10"))), 0);
}

TEST(equality_introductions, a_variable_without_one_fixed_name_requests_nothing) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.inference_engine = gl::InferenceEngine::join;
    gl::Memory& mb = ea.body;
    // `x = y`: neither bound variable is equated with a fixed name.
    const std::string unnamed = equalityIntroductionOf(ea, "(=[u_1,u_2])", { "1", "2", "u_9" });
    ASSERT_FALSE(unnamed.empty());
    // `x = a and x = b`: the bound variable is equated with two names.
    const std::string conjunction = ea.structuralCompiler.compileExpression("(&(=[i,n])(=[i,a]))");
    ea.definitions.syncStaticImage();
    const std::string twoNames = equalityIntroductionOf(ea,
        ce::replaceKeysInString(conjunction, {{"i", "u_1"}, {"n", "u_2"}, {"a", "u_3"}}), { "1", "u_9", "u_10" });
    ASSERT_FALSE(twoNames.empty());
    for (const std::string& rule : { unnamed, twoNames }) {
        holdIntroduction(ea, mb, rule);
        const gl::DemandBuiltRule* held = gl::DemandBuiltRuleRegistry::instance().find(gl::StrSpan(rule));
        ASSERT_TRUE(held != nullptr && held->kind == gl::DemandBuiltKind::EqualityIntroduction);
        ea.rejectedSourceReplay.requestReflexiveInstance(mb, gl::StrSpan(rule), sp("main"));
        ASSERT_EQ(mb.equalityIntroductionRequests.count(), 0);
        ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 0);
    }
    // A demand-built rule of another kind requests nothing either.
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier)));
    ea.rejectedSourceReplay.requestReflexiveInstance(mb, gl::StrSpan(kSumRule), sp("main"));
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 0);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 0);
}

TEST(equality_introductions, the_reflexive_instance_is_requested_once) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.inference_engine = gl::InferenceEngine::join;
    gl::Memory& mb = ea.body;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    const IntroductionOr two = conjunctionIntroductions(ea);
    installAtMain(ea, mb, two.equality);
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 1);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    // Holding the rule again at the same scope is no new hold.
    installAtMain(ea, mb, two.equality);
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 1);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    // A second call finds the request.
    ea.rejectedSourceReplay.requestReflexiveInstance(mb, gl::StrSpan(two.equality), sp("main"));
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 1);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    // Nor after the drain has built it.
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 0);
    ea.rejectedSourceReplay.requestReflexiveInstance(mb, gl::StrSpan(two.equality), sp("main"));
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 1);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 0);
}

namespace {

/// What one world's prover did with FTA chapter 473's lemma.
struct LemmaProof {
    bool proved = false;
    int burst = -1;
    std::string theorem;
    std::vector<std::vector<gl::ExpressionWithValidity>> instanceRows;
    bool introductionDemandBuilt = false;
};

/// Prove the lemma of FTA chapter 473 alone, (appendToSequence[9,10,11,12])
/// then (in2[9,10,12]), for up to 14 bursts. The FTA definitions name the
/// lemma's OR `or1`: its consumer concludes the goal
/// from `or1` over the variable copies of 9 and 10, which its equality
/// introduction gives. With @p eager the introduction stays in hash memory,
/// the reference world.
LemmaProof proveChapter473Lemma(bool eager) {
    gl::tests::ProverFixture engine("FTA");
    const RegistryGuard guard;
    engine.parameters.trackHistory = true;
    engine.parameters.allow_ssd_deload = false;
    if (eager) gl::tests::RejectedSourceReplayFixture::keepEqualityIntroductionsEager(engine.rejectedSourceReplay);
    std::string conjecture = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11,12](appendToSequence[9,10,11,12])(in2[9,10,12])))";
    engine.structuralCompiler.compileConjecture(conjecture);
    engine.definitions.syncStaticImage();
    std::vector<std::string> conjectures{ conjecture };
    std::unordered_map<std::string, std::string> mapping;
    std::vector<uint16_t> stratumLevels;
    engine.proofGridBuilder.prepareBatch(conjectures, mapping, engine.orTheoremBuilder,
        engine.globalDependencies, engine.blockMailProcessor, engine.dormantLogicBlocksAtGridBuild,
        engine.rollingMailHistoryEnabled, stratumLevels);
    const std::string instance = "(or1[9_copy,10_copy,11,9,10])";
    LemmaProof result;
    for (int burst = 0; burst < 14 && !result.proved; ++burst) {
        engine.warmUpPhase = burst < 2;
        engine.prove(1, engine.permanentBodies);
        for (gl::Memory* body : engine.permanentBodies) {
            if (body->exprKey().find("appendToSequence") == std::string::npos || !body->isActive) continue;
            if (result.instanceRows.empty()) result.instanceRows = implicationRows(*body, instance, "main");
        }
        for (const auto& row : engine.globalTheoremList) {
            if (std::get<0>(row).find("appendToSequence") == std::string::npos) continue;
            result.proved = true;
            result.burst = burst;
            result.theorem = std::get<0>(row);
        }
    }
    const gl::DemandBuiltRule* introduction = gl::DemandBuiltRuleRegistry::instance().find(
        sp("(>[1](=[1,u_9])(>[2](=[2,u_10])(or1[1,2,u_11,u_9,u_10])))"));
    result.introductionDemandBuilt = introduction != nullptr
        && introduction->kind == gl::DemandBuiltKind::EqualityIntroduction;
    return result;
}

}

TEST(equality_introductions, chapter_473_lemma_is_proved_with_its_introduction_demand_built) {
    const LemmaProof demandBuilt = proveChapter473Lemma(false);
    ASSERT_TRUE(demandBuilt.introductionDemandBuilt);
    ASSERT_TRUE(demandBuilt.proved);
    // The variable-copy request built the introduction's instance on the copies.
    ASSERT_EQ(demandBuilt.instanceRows.size(), std::size_t(1));
}

TEST(equality_introductions, chapter_473_lemma_in_the_eager_world_gives_the_same_proof) {
    const LemmaProof eager = proveChapter473Lemma(true);
    const LemmaProof demandBuilt = proveChapter473Lemma(false);
    ASSERT_FALSE(eager.introductionDemandBuilt);
    ASSERT_TRUE(eager.proved && demandBuilt.proved);
    ASSERT_EQ(eager.theorem, demandBuilt.theorem);
    // The instance the consumer needs, with the same history row.
    ASSERT_EQ(eager.instanceRows.size(), std::size_t(1));
    ASSERT_TRUE(eager.instanceRows == demandBuilt.instanceRows);
}

TEST(equality_introductions, request_equality_introductions_respects_burst_start_boundary) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory mb;
    gl::Memory otherMb;
    mb.nameMap.encode("main");
    otherMb.nameMap.encode("main");
    const int32_t before = gl::DemandBuiltRuleRegistry::instance().count();
    const IntroductionOr two = conjunctionIntroductions(ea);
    holdIntroduction(ea, otherMb, two.equality);
    const gl::StrSpan copied[2] = { sp("9"), sp("10") };
    const gl::StrSpan copies[2] = { sp("9_copy"), sp("10_copy") };
    const std::string premise = instanceOf(two.name, "9,10,11,9,10");

    // During a fused burst starting at `before`, a newly registered rule on
    // another block is invisible to `mb` until `mb` itself holds it.
    gl::WorkerContext::setBurstStartDemandBuiltCount(before);
    ASSERT_EQ(gl::WorkerContext::burstStartDemandBuiltCount(), before);
    ea.rejectedSourceReplay.requestEqualityIntroductions(mb, gl::StrSpan(premise), copied, copies, 2,
        nullptr, 0, sp("main"));
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 0);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 0);

    // Once `mb` holds the rule, the same boundary allows the request;
    // resetting to `-1` restores unrestricted lookup.
    holdIntroduction(ea, mb, two.equality);
    ea.rejectedSourceReplay.requestEqualityIntroductions(mb, gl::StrSpan(premise), copied, copies, 2,
        nullptr, 0, sp("main"));
    ASSERT_EQ(mb.equalityIntroductionRequests.count(), 1);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);

    gl::WorkerContext::setBurstStartDemandBuiltCount(-1);
    ASSERT_EQ(gl::WorkerContext::burstStartDemandBuiltCount(), -1);
}

TEST(demand_built_rules, waiting_instances_and_gated_or_known_index_match_semantics) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    struct GatedGuard {
        GatedGuard() { gl::tests::GatedOrCopyRegistryFixture::clear(); }
        ~GatedGuard() { gl::tests::GatedOrCopyRegistryFixture::clear(); }
    } gatedGuard;
    gl::Memory& mb = ea.body;
    prepareBlock(ea, mb, false);

    // 1. Kind-indexed DemandBuiltRuleRegistry traversal & read-limit filtering.
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier)));
    const std::string orRule = prepareOrBlock(ea, mb, { "c", "d" }, false);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(orRule), sp("(implication9[])")));
    const IntroductionOr intro = equalityIntroductions(ea);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(intro.equality), sp("(implication9[])")));

    auto& registry = gl::DemandBuiltRuleRegistry::instance();
    std::vector<int32_t> witnessIdx;
    std::vector<int32_t> orIdx;
    registry.forEachWitnessRuleIndex([&](int32_t i) { witnessIdx.push_back(i); });
    registry.forEachOrHeadRuleIndex([&](int32_t i) { orIdx.push_back(i); });
    ASSERT_EQ(static_cast<int32_t>(witnessIdx.size()), 1);
    ASSERT_EQ(static_cast<int32_t>(orIdx.size()), 1);
    ASSERT_TRUE(registry.at(witnessIdx[0]).kind == gl::DemandBuiltKind::OperatorWitness);
    ASSERT_TRUE(registry.at(orIdx[0]).kind == gl::DemandBuiltKind::OrHead);

    gl::WorkerContext::setDemandBuiltReadLimit(1);
    std::vector<int32_t> limitedWitness;
    std::vector<int32_t> limitedOr;
    registry.forEachWitnessRuleIndex([&](int32_t i) { limitedWitness.push_back(i); });
    registry.forEachOrHeadRuleIndex([&](int32_t i) { limitedOr.push_back(i); });
    const bool witnessAtLimit1 = registry.hasWitnessRules();
    const bool orAtLimit1 = registry.hasOrRules();
    const bool introAtLimit1 = registry.hasEqualityIntroductions();
    gl::WorkerContext::setDemandBuiltReadLimit(2);
    const bool orAtLimit2 = registry.hasOrRules();
    const bool introAtLimit2 = registry.hasEqualityIntroductions();
    gl::WorkerContext::setDemandBuiltReadLimit(-1);
    ASSERT_TRUE(witnessAtLimit1);
    ASSERT_FALSE(orAtLimit1);
    ASSERT_FALSE(introAtLimit1);
    ASSERT_TRUE(orAtLimit2);
    ASSERT_FALSE(introAtLimit2);
    ASSERT_TRUE(registry.hasEqualityIntroductions());
    ASSERT_EQ(static_cast<int32_t>(limitedWitness.size()), 1);
    ASSERT_TRUE(limitedOr.empty());

    // 2. buildWaitingInstances: held-rule & predicate prefiltering.
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int64_t algKey = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(in3[a,b,marker,4])"), std::string("main"));
    const int64_t algSkipKey = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(in2[a,b,marker])"), std::string("main"));
    const std::vector<char> algBlob = gl::Codec<gl::AdmissionMapValue>::serialize(
        gl::AdmissionMapValue({ mb.valueInterner.encode("(in3[a,b,c,4])") }, {}, 0, 0, false));
    gl::insertAdmissionBlobSorted(mb.overallHashMemory.admissionMap, algKey,
        algBlob.data(), static_cast<int32_t>(algBlob.size()), mb.valueInterner, arena);
    const std::vector<char> skipBlob = gl::Codec<gl::AdmissionMapValue>::serialize(
        gl::AdmissionMapValue({ mb.valueInterner.encode("(in2[a,b,c])") }, {}, 0, 0, false));
    gl::insertAdmissionBlobSorted(mb.overallHashMemory.admissionMap, algSkipKey,
        skipBlob.data(), static_cast<int32_t>(skipBlob.size()), mb.valueInterner, arena);

    mb.recursionAuxyImplId = mb.ruleInterner.encode("(>[]hypothesis(h[1]))");
    const int64_t ordDemand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,c,d])"), std::string("main"));
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, ordDemand,
        mb.recursionAuxyImplId, nullptr, 0, mb.ruleInterner, arena);

    const int32_t beforeWait = mb.sameIterationInternalMail.statements_.count();
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), beforeWait);

    // Holding kSumRule enables only the matching witness demand build.
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(kSumRule),
                                                     mb.lbStateInterner.encode("main") });
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), beforeWait + 1);
    ASSERT_TRUE(mb.nameMap.lookup("(existence1[1,a,b,4])") != 0);

    // Holding the OR rule enables the waiting hypothesis case-demand build.
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(orRule),
                                                     mb.lbStateInterner.encode("main") });
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), beforeWait + 3);

    // 3. buildGatedOrCaseInstances: unheld skip, pre-bound premise skip, multi-premise join + pruning.
    gl::tests::ProverFixture ea2("Peano");
    gl::Memory& mb2 = ea2.body;
    const std::string anchor = "(" + ea2.anchorInfo.name + "[1,2,3,4,5,6])";
    mb2.setExprKey(anchor);
    const std::string orCompact =
        ea2.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,11])!(=[9,11]))");
    ea2.definitions.syncStaticImage();
    const std::string multiGated = "(>[1,2,3,4,5,6](" + ea2.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9](in[9,1])(>[10](in[10,1])(>[11](in3[9,10,11,4])" + orCompact + "))))";
    for (const std::string& text : { anchor, std::string("(implication9[])"),
                                     std::string("(in3[a,b,c,4])"), std::string("(in[b,1])"),
                                     std::string("(in3[a,d,c,4])") })
        knowAtMain(mb2, text);
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltRuleTextCap];
    int32_t lengths[gl::kGatedOrDisjunctCap];
    ASSERT_EQ(ea2.rejectedSourceReplay.gatedOrCopies(mb2, gl::StrSpan(multiGated), sp("(implication9[])"),
        copies, lengths, gl::kGatedOrDisjunctCap), 2);

    mb2.recursionAuxyImplId = mb2.ruleInterner.encode("(>[]hypothesis(h[1]))");
    const int64_t gDemand = gl::mintTemplateKey(mb2.templateInterner, mb2.nameMap,
        std::string("(preorder[1,4,a,c])"), std::string("main"));
    gl::insertAdmissionOrdis2IdsBlob(mb2.overallHashMemory.admissionMapOrdis2, gDemand,
        mb2.recursionAuxyImplId, nullptr, 0, mb2.ruleInterner, arena);

    const int32_t beforeGated = mb2.sameIterationInternalMail.statements_.count();
    // (a) Rule not held on chain -> nothing built.
    ea2.rejectedSourceReplay.buildGatedOrCaseInstances(mb2, sp("(preorder[1,4,a,c])"), sp("main"));
    ASSERT_EQ(mb2.sameIterationInternalMail.statements_.count(), beforeGated);

    // (b) Rule held on chain, pre-bound premise (in[a,1]) missing -> skips before join.
    mb2.expandedImplications.mint(gl::LbStatePairKey{ mb2.lbStateInterner.encode(multiGated),
                                                      mb2.lbStateInterner.encode("main") });
    ea2.rejectedSourceReplay.buildGatedOrCaseInstances(mb2, sp("(preorder[1,4,a,c])"), sp("main"));
    ASSERT_EQ(mb2.sameIterationInternalMail.statements_.count(), beforeGated);

    // (c) Know (in[a,1]): GatedOrKnownIndex joins (in3[a,b,c,4]) + (in[b,1]) and prunes branch d.
    knowAtMain(mb2, "(in[a,1])");
    ea2.rejectedSourceReplay.buildGatedOrCaseInstances(mb2, sp("(preorder[1,4,a,c])"), sp("main"));
    ASSERT_EQ(mb2.sameIterationInternalMail.statements_.count(), beforeGated + 1);
    ASSERT_TRUE(mb2.nameMap.lookup(orInstance(multiGated, "a", "c")) != 0);
}

TEST(demand_built_rules, implication_tail_head_extractor_handles_wrapped_bodies_and_max_count) {
    gl::tests::ProverFixture ea("Peano");
    const std::string orName = ea.orRuleCompiler.findOrMintOrOperator(
        { "(in[u_1,u_2])", "(=[u_1,u_2])" }, 2);

    gl::StrSpan head;
    ASSERT_TRUE(gl::extractImplicationTailHeadSpan(
        gl::StrSpan("(>[1,2](in[1,2])(" + orName + "[1,2]))"), head));
    ASSERT_EQ(head.toStdString(), "(" + orName + "[1,2])");

    // Negated curried implication and conjunction heads fall back safely (`false` from
    // `extractImplicationTailHeadSpan`) and report `false` in `hasPositiveOrHead`.
    ASSERT_FALSE(gl::extractImplicationTailHeadSpan(
        gl::StrSpan("(>[1,2](in[1,2])!(>[3](in[2,3])(" + orName + "[1,3])))"), head));
    ASSERT_FALSE(gl::extractImplicationTailHeadSpan(
        gl::StrSpan("(>[1,2](in[1,2])(&(in[2,1])!(>[3](in[1,3])(" + orName + "[1,3]))))"), head));
    ASSERT_TRUE(gl::extractImplicationTailHeadSpan(
        gl::StrSpan("(>[1,2](in[1,2])(>[3](in[2,3])(" + orName + "[1,3])))"), head));
    ASSERT_EQ(head.toStdString(), "(" + orName + "[1,3])");

    ASSERT_TRUE(gl::hasPositiveOrHead(
        gl::StrSpan("(>[1,2](in[1,2])(>[3](in[2,3])(" + orName + "[1,3])))"), ea.definitions));
    ASSERT_FALSE(gl::hasPositiveOrHead(
        gl::StrSpan("(>[1,2](in[1,2])!(>[3](in[2,3])(" + orName + "[1,3])))"), ea.definitions));
    ASSERT_FALSE(gl::hasPositiveOrHead(
        gl::StrSpan("(>[1,2](in[1,2])(&(in[2,1])(" + orName + "[1,2])))"), ea.definitions));

    // Bounded maxCount scans on DemandBuiltRuleRegistry::forEachWitnessRuleIndex.
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    prepareBlock(ea, mb, false);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(kSumRule), gl::StrSpan(kSumCarrier)));
    const auto& registry = gl::DemandBuiltRuleRegistry::instance();
    const int32_t total = registry.count();
    ASSERT_TRUE(total >= 1);
    std::vector<int32_t> bounded;
    registry.forEachWitnessRuleIndex([&](int32_t i) { bounded.push_back(i); }, total - 1);
    ASSERT_TRUE(bounded.empty());
    registry.forEachWitnessRuleIndex([&](int32_t i) { bounded.push_back(i); }, total);
    ASSERT_EQ(static_cast<int32_t>(bounded.size()), 1);
}

TEST(demand_built_rules, append_only_store_fixed_writer_and_chain_helpers) {
    // 1. AppendOnlyRecordStore: reserveSlot/commitSlot, append past InlineCap, findIndex, orderedIndices, reset.
    struct NamedItem {
        char key[16];
        int32_t len = 0;
        bool included = true;
    };
    gl::AppendOnlyRecordStore<NamedItem, 2> store;
    ASSERT_EQ(store.count(), 0);
    const auto makeItem = [](const char* k, bool inc) {
        NamedItem item{};
        const int32_t len = static_cast<int32_t>(std::strlen(k));
        std::memcpy(item.key, k, static_cast<std::size_t>(len));
        item.len = len;
        item.included = inc;
        return item;
    };
    int32_t idx0 = -1;
    store.reserveSlot(idx0) = makeItem("zeta", true);
    ASSERT_EQ(idx0, 0);
    ASSERT_EQ(store.count(), 0);
    store.commitSlot(idx0);
    ASSERT_EQ(store.count(), 1);
    ASSERT_EQ(store.append(makeItem("alpha", true)), 1);
    ASSERT_EQ(store.append(makeItem("skip", false)), 2); // spills beyond InlineCap=2
    ASSERT_EQ(store.append(makeItem("mid", true)), 3);
    ASSERT_EQ(store.count(), 4);
    ASSERT_EQ(store.countRelaxed(), 4);
    const auto keyOf = [](const NamedItem& r) { return gl::StrSpan(r.key, r.len); };
    ASSERT_EQ(store.findIndex(sp("alpha"), keyOf, store.count()), 1);
    ASSERT_EQ(store.findIndex(sp("mid"), keyOf, 3), -1); // respects limit=3
    ASSERT_EQ(store.at(2).len, 4);
    ASSERT_EQ(store.atUnchecked(3).len, 3);
    int32_t order[4] = {};
    const int32_t ordN = store.orderedIndices(order, 4, keyOf,
        [](const NamedItem& r) { return r.included; });
    ASSERT_EQ(ordN, 3);
    ASSERT_EQ(order[0], 1); // alpha
    ASSERT_EQ(order[1], 3); // mid
    ASSERT_EQ(order[2], 0); // zeta
    store.reset();
    ASSERT_EQ(store.count(), 0);
    store.releaseChunks();

    // 2. FixedTextWriter (including empty span guard), parseFlatAtomHeader, and demandBuiltNamesEvery.
    char buf[32] = {};
    gl::FixedTextWriter writer{ buf, static_cast<int32_t>(sizeof(buf)) };
    writer.append(gl::StrSpan{});
    ASSERT_EQ(writer.length, 0);
    writer.appendChar('!');
    writer.appendChar('(');
    writer.append("in[1,2]", 7);
    writer.append(sp(")"));
    ASSERT_EQ(gl::StrSpan(buf, writer.length).toStdString(), std::string("!(in[1,2])"));

    bool neg = false;
    gl::StrSpan body, core;
    ASSERT_TRUE(gl::parseFlatAtomHeader(sp("!(in[1,2])"), neg, body, core));
    ASSERT_TRUE(neg);
    ASSERT_EQ(body.toStdString(), std::string("(in[1,2])"));
    ASSERT_EQ(core.toStdString(), std::string("in"));
    ASSERT_TRUE(gl::parseFlatAtomHeader(sp("(eq[a,b])"), neg, body, core));
    ASSERT_FALSE(neg);
    ASSERT_EQ(core.toStdString(), std::string("eq"));
    ASSERT_FALSE(gl::parseFlatAtomHeader(sp("!abc"), neg, body, core));
    ASSERT_FALSE(gl::parseFlatAtomHeader(sp("("), neg, body, core));

    const gl::StrSpan reqTokens[2] = { sp("1"), sp("3") };
    ASSERT_TRUE(gl::demandBuiltNamesEvery(sp("(in3[1,2,3])"), reqTokens, 2));
    ASSERT_TRUE(gl::demandBuiltNamesEvery(sp("!(in3[1,2,3])"), reqTokens, 2));
    ASSERT_FALSE(gl::demandBuiltNamesEvery(sp("(in3[1,2,4])"), reqTokens, 2));

    // 3. ParsedImplicationChain and anchor slot binding (strict vs non-strict + negative branches).
    const std::string chainText = "(>[1,2](Anchor[1,2,u_9])(>[3](in[3,1])(head[1,2,3])))";
    gl::ParsedImplicationChain<1, 2> tinyChain;
    ASSERT_FALSE(tinyChain.parse(gl::StrSpan(chainText)));
    gl::ParsedImplicationChain<gl::kDemandBuiltPremiseCap, gl::kDemandBuiltBoundCap> chain;
    ASSERT_TRUE(chain.parse(gl::StrSpan(chainText)));
    ASSERT_EQ(chain.premiseCount, 2);
    ASSERT_EQ(chain.boundCount, 3);
    ASSERT_EQ(chain.boundIndex(sp("2")), 1);
    ASSERT_EQ(chain.boundIndex(sp("missing")), -1);
    ASSERT_EQ(chain.sliceOf(chain.head).length, 13);

    bool isSlot[gl::kDemandBuiltBoundCap] = {};
    gl::StrSpan slotVals[gl::kDemandBuiltBoundCap];
    const gl::StrSpan anchors[3] = { sp("A"), sp("B"), sp("C") };
    int32_t anchorPremise = -1;
    // strictDistinctBound=true rejects unbound `u_9` inside Anchor[1,2,u_9], wrong arity, absent/duplicate anchors, duplicate slots.
    ASSERT_FALSE(chain.bindAnchorPremise(sp("Anchor"), true, anchors, 3, isSlot, slotVals, anchorPremise));
    ASSERT_FALSE(chain.bindAnchorPremise(sp("Anchor"), false, anchors, 2, isSlot, slotVals, anchorPremise));
    ASSERT_TRUE(chain.bindAnchorPremise(sp("MissingAnchor"), true, anchors, 3, isSlot, slotVals, anchorPremise));
    ASSERT_EQ(anchorPremise, -1);
    gl::ParsedImplicationChain<gl::kDemandBuiltPremiseCap, gl::kDemandBuiltBoundCap> badAnchorChain;
    ASSERT_TRUE(badAnchorChain.parse(sp("(>[1,2](Anchor[1,2])(>[3](Anchor[1,3])(head[1,2,3])))")));
    std::memset(isSlot, 0, sizeof(isSlot));
    ASSERT_FALSE(badAnchorChain.bindAnchorPremise(sp("Anchor"), true, anchors, 2, isSlot, slotVals, anchorPremise));
    ASSERT_TRUE(badAnchorChain.parse(sp("(>[1,2](Anchor[1,1,2])(head[1,2]))")));
    std::memset(isSlot, 0, sizeof(isSlot));
    ASSERT_FALSE(badAnchorChain.bindAnchorPremise(sp("Anchor"), true, anchors, 3, isSlot, slotVals, anchorPremise));

    // strictDistinctBound=false tolerates unbound `u_9` and binds slots 0 and 1.
    std::memset(isSlot, 0, sizeof(isSlot));
    gl::StrSpan extracted[gl::ExecutionParameters::MAX_ARITY];
    int32_t extractedN = 0;
    ASSERT_TRUE(chain.bindAnchorPremise(sp("Anchor"), false, anchors, 3, isSlot, slotVals,
        anchorPremise, extracted, &extractedN));
    ASSERT_EQ(anchorPremise, 0);
    ASSERT_EQ(extractedN, 3);
    ASSERT_TRUE(isSlot[0] && isSlot[1] && !isSlot[2]);
    ASSERT_EQ(slotVals[0].toStdString(), std::string("A"));
    ASSERT_EQ(slotVals[1].toStdString(), std::string("B"));

    // 4. DemandBuiltRule::boundIndex, populateDemandBuiltRuleCommon (normal, isSlot==nullptr),
    //    initDemandBuiltFixedValues, and matchDemandBuiltAtom. A text beyond its capacity
    //    asserts in populateDemandBuiltRuleCommon; it is no false return.
    gl::DemandBuiltRule parsed;
    gl::populateDemandBuiltRuleCommon(chain, sp("(head[A,B,3])"), gl::DemandBuiltKind::OrHead,
        nullptr, nullptr, parsed);
    ASSERT_EQ(parsed.anchorValuesLength, 0);
    ASSERT_EQ(parsed.fixedValue[0].length, 0);
    gl::populateDemandBuiltRuleCommon(chain, sp("(head[A,B,3])"), gl::DemandBuiltKind::OrHead,
        isSlot, slotVals, parsed);
    ASSERT_EQ(parsed.boundIndex(sp("3")), 2);
    ASSERT_EQ(parsed.boundIndex(sp("99")), -1);

    gl::StrSpan values[gl::kDemandBuiltBoundCap];
    bool found[gl::kDemandBuiltBoundCap] = {};
    gl::initDemandBuiltFixedValues(parsed, values, found);
    ASSERT_TRUE(found[0] && found[1] && !found[2]);
    ASSERT_EQ(values[0].toStdString(), std::string("A"));

    // matchMarker=true requires matching marker positions; stripCandidateU=false rejects `u_x`.
    ASSERT_TRUE(gl::matchDemandBuiltAtom(parsed, sp("(op[1,marker,3])"), sp("(op[u_A,marker,x])"),
        values, found, gl::DemandBuiltMatchOptions{ true, false }));
    ASSERT_TRUE(found[2]);
    ASSERT_EQ(values[2].toStdString(), std::string("x"));
    // Extending prior bindings catches inconsistent value for bound variable 3.
    ASSERT_FALSE(gl::matchDemandBuiltAtom(parsed, sp("(op[1,marker,3])"), sp("(op[u_A,marker,y])"),
        values, found, gl::DemandBuiltMatchOptions{ true, false }));

    gl::initDemandBuiltFixedValues(parsed, values, found);
    ASSERT_FALSE(gl::matchDemandBuiltAtom(parsed, sp("(op[1,marker,3])"), sp("(op[u_A,z,x])"),
        values, found, gl::DemandBuiltMatchOptions{ true, false }));
    ASSERT_FALSE(gl::matchDemandBuiltAtom(parsed, sp("(op[1,2,3])"), sp("(op[u_A,B,u_x])"),
        values, found, gl::DemandBuiltMatchOptions{ false, false }));
    ASSERT_TRUE(gl::matchDemandBuiltAtom(parsed, sp("(op[1,2,3])"), sp("(op[u_A,B,u_x])"),
        values, found, gl::DemandBuiltMatchOptions{ false, true }));
    ASSERT_EQ(values[2].toStdString(), std::string("x"));
}

namespace {
    /// @brief The integration key a served-gate demand is filed under, in
    ///        key spelling and bare.
    const char kServedDemandKey[] = "(in3[u_a,u_b,marker,u_4])";
    const char kServedDemandBare[] = "(in3[a,b,marker,4])";

    /// @brief File at `main` one integration instruction under the key
    ///        `kServedDemandKey` with the marked goal `(in3[a,b,marker,4])`
    ///        (in3's output open, uniquely definable in Peano); with
    ///        @p served, make the version `(in3[a,b,c,4])` known at `main`
    ///        (tests only).
    void fileServedDemand(gl::Memory& mb, bool served) {
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope frame(arena);
        gl::WorkInstruction wi(&arena);
        const int32_t mark = wi.elemMark();
        wi.commitEntity(sp("atomic"), sp(kServedDemandKey), sp(""), 4, mark);
        wi.setMarkedGoal(sp(kServedDemandBare));
        wi.setGoal(sp(kServedDemandBare));
        const int64_t pk = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, std::string(kServedDemandKey),
            std::string("main"));
        gl::ArenaIntegrationMap entries(&arena, &mb.valueInterner);
        entries.buildFromCold(mb.overallHashMemory.admissionMapIntegration, pk);
        entries.findOrEmplaceWork(wi, mb.valueInterner);
        entries.writeToCold(mb.overallHashMemory.admissionMapIntegration, pk);
        mb.lbMemory.canonicalUses.integrationDemands.changed(pk);
        if (served)
            mb.intKnownStatements.insert(gl::StatementKey{ mb.nameMap.encode("(in3[a,b,c,4])"), gl::NameMap::MAIN_ID },
                gl::StatementFlags{ true, false });
    }
} // namespace

// A route-3 key whose every instruction is served is no demand for the replay
// prefilter, with a visit cache and without one, in an induction step block
// and outside one: the cached answers say so (`route3PlainAdmitted` outside,
// `route3MatchCount` in a step block), and the demand-built instance is not
// built, neither at a key gain (`revisitRejectedIntegration2`) nor by the
// per-burst scan (`buildWaitingInstances`). An open key is a demand and builds
// the instance on both paths.
TEST(served_instruction, a_served_key_opens_no_replay_and_builds_no_instance) {
    using Fixture = gl::tests::RejectedSourceReplayFixture;
    for (const bool stepBlock : { false, true }) {
        for (const bool served : { false, true }) {
            for (const bool scan : { false, true }) {
                gl::tests::ProverFixture ea("Peano");
                const RegistryGuard guard;
                gl::Memory& mb = ea.body;
                prepareBlock(ea, mb, true);
                mb.recursionAuxyImplId = stepBlock ? 1 : 0;
                ea.canonicalizer.initializeCanonicalScope(mb, gl::NameMap::MAIN_ID);
                ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(kSumRule),
                    gl::StrSpan(kSumCarrier)));
                fileServedDemand(mb, served);

                ASSERT_EQ(Fixture::hasPotentialParkedDemand(ea.rejectedSourceReplay, mb, sp(kServedDemandBare),
                    sp("main"), true, nullptr), !served);
                Fixture::ReplayVisit visit{ sp(kServedDemandBare), sp("main"), true };
                ASSERT_EQ(Fixture::hasPotentialParkedDemand(ea.rejectedSourceReplay, mb, sp(kServedDemandBare),
                    sp("main"), true, &visit), !served);
                if (stepBlock) ASSERT_EQ(visit.route3MatchCount, served ? 0 : 1);
                else ASSERT_EQ(static_cast<int32_t>(visit.route3PlainAdmitted), served ? 0 : 1);

                const int32_t before = mb.sameIterationInternalMail.statements_.count();
                if (scan) ea.rejectedSourceReplay.buildWaitingInstances(mb);
                else ea.rejectedSourceReplay.revisitRejectedIntegration2(sp(kServedDemandBare), mb, sp("main"));
                ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + (served ? 0 : 1));
                ASSERT_EQ(mb.nameMap.lookup("(existence1[1,a,b,4])") != 0, !served);
            }
        }
    }
}

TEST(equality_introductions, descendant_scope_premises_build_ancestor_goal_without_dropping_parent_wait) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.trackHistory = true;
    gl::Memory& mb = ea.body;
    const IntroductionOr two = conjunctionIntroductions(ea);
    holdIntroduction(ea, mb, two.equality);

    const gl::NameId mainId = mb.nameMap.encode(sp("main"));
    const gl::NameId parentId = mb.nameMap.encodePush(mainId, sp("sub"));
    const gl::NameId otherId = mb.nameMap.encodePush(mainId, sp("other"));
    const gl::NameId hypoId = mb.nameMap.encodePush(parentId, sp("_hypo_test"));
    const gl::NameId child1Id = mb.nameMap.encodePush(parentId, sp("ordis_c1"));
    const gl::NameId child2Id = mb.nameMap.encodePush(parentId, sp("ordis_c2"));
    const std::string parentName = mb.nameMap.decode(parentId);
    const std::string child1Name = mb.nameMap.decode(child1Id);
    const std::string child2Name = mb.nameMap.decode(child2Id);

    const auto knowAtScope = [&](const std::string& text, gl::NameId scopeId) {
        const int level = 0;
        const gl::NameId id = mb.nameMap.encode(text);
        mb.intKnownStatements.insert(gl::StatementKey{ id, scopeId }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, scopeId }, &level, 1);
        return gl::packStatementKey(id, scopeId);
    };
    const auto mailAtScope = [&](const std::string& scopeName) {
        std::vector<std::string> texts;
        for (const auto& row : gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap)) {
            if (row.first.validityName == scopeName) texts.push_back(row.first.original);
        }
        std::sort(texts.begin(), texts.end());
        return texts;
    };

    // Goal sits at parentScope and waits for (=[a,9]) + (=[b,10]).
    const std::string instance = instanceOf(two.name, "a,b,11,9,10");
    const gl::NameId instId = mb.nameMap.encode(instance);
    const int64_t parentGoal = gl::packStatementKey(instId, parentId);
    mb.intToBeProved.assignSet(parentGoal, nullptr, 0);
    mb.pendingDeferredOrEvents.push_back(parentGoal);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtScope(parentName).empty());
    const gl::NameId eqA = mb.nameMap.lookup("(=[a,9])");
    ASSERT_TRUE(eqA != 0 && mb.deferredOrWaiting.lookup(static_cast<int32_t>(eqA)) != 0);

    // Unrelated sibling scope does not satisfy or drop parentScope's wait.
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtScope("(=[a,9])", otherId));
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtScope("(=[b,10])", otherId));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtScope(mb.nameMap.decode(otherId)).empty());
    ASSERT_NE(mb.deferredOrWaiting.lookup(static_cast<int32_t>(eqA)), 0);

    // Hypothetical child scope does not wake or drop parentScope's wait.
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtScope("(=[a,9])", hypoId));
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtScope("(=[b,10])", hypoId));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtScope(mb.nameMap.decode(hypoId)).empty());
    ASSERT_NE(mb.deferredOrWaiting.lookup(static_cast<int32_t>(eqA)), 0);

    // First active descendant branch receives (=[a,9]), parks on (=[b,10]), then completes.
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtScope("(=[a,9])", child1Id));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtScope(child1Name).empty());
    ASSERT_NE(mb.deferredOrWaiting.lookup(static_cast<int32_t>(eqA)), 0);
    const gl::NameId eqB = mb.nameMap.lookup("(=[b,10])");
    ASSERT_TRUE(eqB != 0 && mb.deferredOrWaiting.lookup(static_cast<int32_t>(eqB)) != 0);

    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtScope("(=[b,10])", child1Id));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mailAtScope(child1Name), (std::vector<std::string>{ instance }));
    ASSERT_NE(mb.deferredOrWaiting.lookup(static_cast<int32_t>(eqA)), 0);

    bool citedChild1 = false;
    for (const auto& row : gl::decodeInternalMailOrigins(mb.sameIterationInternalMail, mb.originInterner)) {
        if (row.first.original != instance || row.first.validityName != child1Name) continue;
        for (const auto& line : row.second) {
            citedChild1 = citedChild1 || (line.first == "implication" && line.second.size() == 3
                && line.second[0].original == two.equality && line.second[0].validityName == "main"
                && line.second[1].original == "(=[a,9])" && line.second[1].validityName == child1Name
                && line.second[2].original == "(=[b,10])" && line.second[2].validityName == child1Name);
        }
    }
    ASSERT_TRUE(citedChild1);

    // Second active sibling branch also builds independently because parentScope's wait stayed registered.
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtScope("(=[a,9])", child2Id));
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtScope("(=[b,10])", child2Id));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mailAtScope(child2Name), (std::vector<std::string>{ instance }));
}

TEST(equality_introductions, descendant_scope_skips_closed_frozen_restricted_scopes_and_wakes_in_decoded_lex_order) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.trackHistory = false;
    gl::Memory& mb = ea.body;
    const IntroductionOr two = conjunctionIntroductions(ea);
    holdIntroduction(ea, mb, two.equality);

    const gl::NameId mainId = mb.nameMap.encode(sp("main"));
    const gl::NameId parentId = mb.nameMap.encodePush(mainId, sp("sub"));
    const gl::NameId cFrozen = mb.nameMap.encodePush(parentId, sp("c_frozen"));
    const gl::NameId cWipe = mb.nameMap.encodePush(parentId, sp("c_wipe"));
    const gl::NameId cFilter = mb.nameMap.encodePush(parentId, sp("c_filter"));
    const gl::NameId cIgnored = mb.nameMap.encodePush(parentId, sp("c_ignored"));
    const gl::NameId cRestricted = mb.nameMap.encodePush(parentId, sp("is_useful"));
    const gl::NameId cRestrictedChild = mb.nameMap.encodePush(cRestricted, sp("sub"));

    mb.frozenOrBranches.mint(cFrozen);
    mb.pendingWipeScopes.mint(cWipe);
    mb.intValidityNamesToFilter.mint(cFilter);

    gl::ScratchArena& gArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope gScope(gArena);
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&gArena, &dirty);
    ignoredRoots.mint(cIgnored);

    const auto knowAtScope = [&](const std::string& text, gl::NameId scopeId) {
        const int level = 0;
        const gl::NameId id = mb.nameMap.encode(text);
        mb.intKnownStatements.insert(gl::StatementKey{ id, scopeId }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, scopeId }, &level, 1);
        return gl::packStatementKey(id, scopeId);
    };
    const auto mailAtScope = [&](const std::string& scopeName) {
        std::vector<std::string> texts;
        for (const auto& row : gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap)) {
            if (row.first.validityName == scopeName) texts.push_back(row.first.original);
        }
        return texts;
    };

    const std::string instance = instanceOf(two.name, "a,b,11,9,10");
    const gl::NameId instId = mb.nameMap.encode(instance);
    const int64_t parentGoal = gl::packStatementKey(instId, parentId);
    mb.intToBeProved.assignSet(parentGoal, nullptr, 0);
    mb.pendingDeferredOrEvents.push_back(parentGoal);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    const gl::NameId eqA = mb.nameMap.lookup("(=[a,9])");
    ASSERT_NE(eqA, 0);

    // Direct goals in closed/frozen/restricted scopes must not seed or wake, and arrivals in those
    // descendant scopes must neither build ORs nor drop parentGoal's wait.
    mb.intToBeProved.assignSet(gl::packStatementKey(instId, cFrozen), nullptr, 0);
    mb.intToBeProved.assignSet(gl::packStatementKey(instId, cRestricted), nullptr, 0);
    mb.phase3IgnoredOrRoots = &ignoredRoots;
    for (gl::NameId sc : { cFrozen, cWipe, cFilter, cIgnored, cRestricted, cRestrictedChild }) {
        gl::StatementArrivals::stageDeferredOrEvent(mb, gl::packStatementKey(instId, sc));
        gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtScope("(=[a,9])", sc));
        gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtScope("(=[b,10])", sc));
    }
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    mb.phase3IgnoredOrRoots = nullptr;

    for (gl::NameId sc : { cFrozen, cWipe, cFilter, cIgnored, cRestricted, cRestrictedChild }) {
        ASSERT_TRUE(mailAtScope(mb.nameMap.decode(sc)).empty());
    }
    ASSERT_NE(mb.deferredOrWaiting.lookup(static_cast<int32_t>(eqA)), 0);

    // Part 2 (I-84 decoded-lex multi-key wake order): mint childZ before childA so childZ < childA numerically.
    const gl::NameId childZ = mb.nameMap.encodePush(parentId, sp("ordis_z"));
    const gl::NameId childA = mb.nameMap.encodePush(parentId, sp("ordis_a"));
    ASSERT_LT(childZ, childA);
    const std::string childZName = mb.nameMap.decode(childZ);
    const std::string childAName = mb.nameMap.decode(childA);

    knowAtScope("(=[b,10])", childZ);
    knowAtScope("(=[b,10])", childA);
    const int64_t goalZ = gl::packStatementKey(instId, childZ);
    const int64_t goalA = gl::packStatementKey(instId, childA);
    mb.intToBeProved.assignSet(goalZ, nullptr, 0);
    mb.intToBeProved.assignSet(goalA, nullptr, 0);
    // Queue in reverse lex order; both park on (=[a,9]).
    mb.pendingDeferredOrEvents.push_back(goalZ);
    mb.pendingDeferredOrEvents.push_back(goalA);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtScope(childZName).empty());
    ASSERT_TRUE(mailAtScope(childAName).empty());

    // Deliver (=[a,9]) at parentId (Case 1 wakes parentGoal, goalZ, and goalA in one pass);
    // parentGoal re-parks on (=[b,10]), while goalA and goalZ build locally in decoded-lex order
    // (childA before childZ despite childZ < childA numerically, I-84).
    gl::StatementArrivals::stageDeferredOrEvent(mb, knowAtScope("(=[a,9])", parentId));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);

    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 2);
    const gl::IntMailStatementKey k1 = mb.sameIterationInternalMail.statements_.decodeKey(1);
    const gl::IntMailStatementKey k2 = mb.sameIterationInternalMail.statements_.decodeKey(2);
    ASSERT_EQ(mb.nameMap.decode(k1.originalId), instance);
    ASSERT_EQ(mb.nameMap.decode(k1.validityId), childAName);
    ASSERT_EQ(mb.nameMap.decode(k2.originalId), instance);
    ASSERT_EQ(mb.nameMap.decode(k2.validityId), childZName);
}

// A witness whose element is a compound: the third element of existence98,
// `existence96[1,w,c,4]` ("w + c has a value"), holds an inner witness of its
// own, so the slot of w has a subtree while its own elements are flat atoms.
// A known statement names the value of a + b (d), and every element of w is
// known for d: nothing is minted, neither w nor the inner witness, the
// algebra construction parks nothing, and the source's completed receipt is
// written. A replay of the algebra construction alone is fully covered and
// relays nothing: the slots below the refused witness are covered with it
// and are not opened. In a delivery of both constructions the integration
// construction stays open. Without the compound element's statement for d
// the check answers no and w is minted.
TEST(demand_built_rules, a_known_witness_value_keeps_a_compound_element_closed) {
    for (const int scenario : { 0, 1, 2 }) {
        const bool compoundKnown = scenario != 0;
        const bool algebraReplay = scenario == 2;
        gl::tests::ProverFixture ea("Peano");
        const RegistryGuard guard;
        gl::Memory& mb = ea.body;
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence96"] = gl::LogicalEntity(
            "existence", {"(in[w,u_1])", "(in3[u_2,u_3,w,u_4])"}, "(existence96[u_1,u_2,u_3,u_4])", 4);
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence98"] = gl::LogicalEntity(
            "existence", {"(in[w,u_1])", "(in3[u_2,u_3,w,u_4])", "(existence96[u_1,w,u_5,u_4])"},
            "(existence98[u_1,u_2,u_3,u_4,u_5])", 5);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        prepareBlock(ea, mb, false);
        mb.level = 1;
        mb.startInt = 0;
        const gl::NameId main = gl::NameMap::MAIN_ID;
        const int level = 0;
        const auto know = [&](const char* text) {
            const gl::NameId id = mb.nameMap.encode(text);
            mb.intKnownStatements.insert(gl::StatementKey{ id, main }, gl::StatementFlags{ true, false });
            mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, main }, &level, 1);
        };
        know("(in3[a,b,d,4])");
        know("(in[d,1])");
        if (compoundKnown) know("(existence96[1,d,c,4])");
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
            std::string("(in3[a,b,marker,4])"), std::string("main"));
        gl::AdmissionMapValue value;
        value.standardMaxAdmissionDepth = ea.parameters.maxIterationNumberVariable;
        value.standardMaxSecondaryNumber = ea.parameters.maxNumberSecondaryVariables;
        value.key = { mb.valueInterner.encode("(in3[8,9,10,11])") };
        gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, demand, value, mb.valueInterner, arena);
        const int levels[1] = { 0 };
        gl::DisintProducts output(&arena);
        const auto startInt = mb.startInt;
        const bool covered = ea.disintegrationProcessor.disintegrateExpr2(sp("(existence98[1,a,b,4,c])"), mb, 0,
            false, sp("main"), output, true, false, levels, 1, true, algebraReplay ? 1 : 0);
        if (!compoundKnown) {
            ASSERT_TRUE(mb.startInt != startInt);
            continue;
        }
        ASSERT_EQ(mb.startInt, startInt);
        ASSERT_TRUE(mb.overallHashMemory.rejectedMap.empty());
        if (algebraReplay) {
            ASSERT_TRUE(covered);
            ASSERT_EQ(output.relayCompacts.count(), 0);
            ASSERT_TRUE(mb.overallHashMemory.rejectedMapIntegration.empty());
        } else {
            ASSERT_FALSE(covered);
        }
        const int64_t receiptKey = gl::packOriginKey(
            ea.rejectedSources.canonicalExistenceId(mb, sp("(existence98[1,a,b,4,c])"), main), main);
        const int32_t* receipt = mb.existenceReplays.find(receiptKey);
        ASSERT_TRUE(receipt != nullptr);
        ASSERT_EQ(*receipt & 1, 1);
    }
}

// ---------------------------------------------------------------------------
// The witness is the named value (D-1151).
// ---------------------------------------------------------------------------

namespace {

/// The uniqueness rule of the Peano sum: for numbers x and y, x + y = p and
/// x + y = q give p = q (@p swapped writes the head q = p).
std::string sumUniquenessRule(bool swapped) {
    return gl::ImplicationBuilder::reconstructImplicationFullBind(
        { "(in[1,u_1])", "(in[2,u_1])", "(in3[1,2,3,u_4])", "(in3[1,2,4,u_4])" },
        swapped ? "(=[4,3])" : "(=[3,4])");
}

/// The uniqueness rule of the Peano product, the sum's with `*`.
std::string productUniquenessRule() {
    return gl::ImplicationBuilder::reconstructImplicationFullBind(
        { "(in[1,u_1])", "(in[2,u_1])", "(in3[1,2,3,u_5])", "(in3[1,2,4,u_5])" }, "(=[3,4])");
}

/// The cancellation rule of the Peano sum: for numbers x and p, x + p = y
/// and x + q = y give p = q.
std::string sumCancellationRule() {
    return gl::ImplicationBuilder::reconstructImplicationFullBind(
        { "(in[1,u_1])", "(in[2,u_1])", "(in3[1,2,3,u_4])", "(in3[1,4,3,u_4])" }, "(=[2,4])");
}

/// Installs @p rule as written (no multiplied copies) in the pool of all
/// rules of @p mb at the scope named @p scope, filing no admission demand.
void installRuleAt(gl::tests::ProverFixture& ea, gl::Memory& mb, const std::string& rule,
                   const std::string& scope) {
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    gl::StrSpan remKeyRun[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    int32_t remKeyRunN = 0;
    gl::StrSpan chainRun[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    int32_t chainRunN = 0;
    gl::StrSpan headSpan;
    ea.hashRuleInstaller.decomposeImplicationForInstall(gl::StrSpan(rule), arena,
        chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN);
    const int levels[1] = { 0 };
    ea.hashRuleInstaller.addToHashMemory(chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN,
        mb, gl::JoinRuleStore::kPoolAll, levels, 1, gl::StrSpan(rule),
        ea.parameters.maxIterationNumberVariable, ea.parameters.standardMaxSecondaryNumber, 0,
        ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11), false, gl::StrSpan(rule),
        gl::StrSpan(scope), gl::RuleIndexOp{}, false, false);
    ASSERT_TRUE(mb.ruleInterner.lookup(gl::StrSpan(rule)) != 0);
}

/// existence99, "some w in u_1 with u_2 + u_3 = w and u_5 + u_6 = w", and
/// existence98, "some w in u_1 with u_2 + w = u_3 and u_5 + w = u_6".
void defineTwoSums(gl::tests::ProverFixture& ea) {
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence99"] = gl::LogicalEntity(
        "existence", {"(in[w,u_1])", "(in3[u_2,u_3,w,u_4])", "(in3[u_5,u_6,w,u_4])"},
        "(existence99[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence98"] = gl::LogicalEntity(
        "existence", {"(in[w,u_1])", "(in3[u_2,w,u_3,u_4])", "(in3[u_5,w,u_6,u_4])"},
        "(existence98[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
}

/// Files the route-1 demand @p key (an admission map template) at main.
void demandAtMain(gl::tests::ProverFixture& ea, gl::Memory& mb, const std::string& key) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap, key, std::string("main"));
    gl::AdmissionMapValue value;
    value.standardMaxAdmissionDepth = ea.parameters.maxIterationNumberVariable;
    value.standardMaxSecondaryNumber = ea.parameters.maxNumberSecondaryVariables;
    value.key = { mb.valueInterner.encode("(in3[8,9,10,11])") };
    gl::insertAdmissionValue(mb.overallHashMemory.admissionMap, demand, value, mb.valueInterner, arena);
}

/// A Peano block on the anchor's key at level 1 with permanent counter 0,
/// knowing the numbers a, b and v and a + b = v at main.
void prepareNamedValueBlock(gl::tests::ProverFixture& ea, gl::Memory& mb) {
    prepareBlock(ea, mb, false);
    mb.level = 1;
    mb.startInt = 0;
    knowAtMain(mb, "(in3[a,b,v,4])");
    knowAtMain(mb, "(in[v,1])");
}

/// Disintegrates @p source once at main (both constructions) and returns the
/// statements of the output.
std::vector<std::string> deliverAtMain(gl::tests::ProverFixture& ea, gl::Memory& mb, const std::string& source) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DisintProducts output(&arena);
    const int levels[1] = { 0 };
    ea.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), mb, 0, false, sp("main"), output,
        true, false, levels, 1, true);
    std::vector<std::string> statements;
    output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan) { statements.push_back(text.toStdString()); });
    return statements;
}

/// Whether @p text has @p name as an argument at any depth.
bool namesName(const std::string& text, const std::string& name) {
    bool found = false;
    gl::collectExprTokens(gl::StrSpan(text), [&](const gl::StrSpan& token) {
        if (token.toStdString() == name) found = true;
    });
    return found;
}

/// The history lines of @p expression at @p scope: each its tag and its
/// dependencies.
std::vector<std::pair<std::string, std::vector<gl::ExpressionWithValidity>>> historyLines(gl::Memory& mb,
    const std::string& expression, const std::string& scope) {
    for (const auto& entry : gl::decodeOriginMapSorted(mb.exprOriginMap, mb.originInterner))
        if (entry.first.first == expression && entry.first.second == scope) return entry.second;
    return {};
}

/// Serializes @p memberLists as the classes of scope @p vid and seeds the
/// canonical classes.
void putClassesAt(gl::Memory& mb, gl::NameId vid, const std::vector<std::set<std::string>>& memberLists) {
    std::vector<char> pool;
    std::vector<int32_t> lens;
    for (const auto& names : memberLists) {
        gl::EquivalenceClass cls;
        cls.setMembersFromNames(names, mb.nameMap);
        const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
        pool.insert(pool.end(), blob.begin(), blob.end());
        lens.push_back(static_cast<int32_t>(blob.size()));
    }
    mb.equivalenceClassesMap.inner().assignRun(vid, pool.data(), lens.data(), static_cast<int32_t>(lens.size()));
    seedFixtureCanonicalClasses(mb);
}

}

// The determined test the known witness value check and the rule of the
// named value share: a result position listed as uniquely definable (in3's
// third argument in Peano), or an input of an operator the batch declares
// cancellative (+, anchor position 4); never another input, the operation
// slot, or an input of an undeclared operator (*).
TEST(demand_built_rules, a_determined_position_is_a_uniquely_definable_result_or_a_cancellative_input) {
    gl::tests::ProverFixture ea("Peano");
    const gl::StaticCoreConfig* in3 = ea.definitions.staticImage().coreConfig(sp("in3"));
    ASSERT_TRUE(in3 != nullptr);
    const gl::StrSpan anchor[6] = { sp("1"), sp("2"), sp("3"), sp("4"), sp("5"), sp("6") };
    const gl::StrSpan sum[4] = { sp("a"), sp("tok"), sp("c"), sp("4") };
    const gl::StrSpan product[4] = { sp("a"), sp("tok"), sp("c"), sp("5") };
    ea.parameters.cancellativeAnchorPositionCount = 0;
    ASSERT_TRUE(ea.admissionMemory.witnessPositionDetermined(*in3, sum, 4, 2, anchor, 6));
    ASSERT_FALSE(ea.admissionMemory.witnessPositionDetermined(*in3, sum, 4, 1, anchor, 6));
    // Without a declared cancellative operator the anchor is not read.
    ASSERT_FALSE(ea.admissionMemory.witnessPositionDetermined(*in3, sum, 4, 0, nullptr, -1));
    ea.parameters.cancellativeAnchorPositions[0] = 4;
    ea.parameters.cancellativeAnchorPositionCount = 1;
    ASSERT_TRUE(ea.admissionMemory.witnessPositionDetermined(*in3, sum, 4, 0, anchor, 6));
    ASSERT_TRUE(ea.admissionMemory.witnessPositionDetermined(*in3, sum, 4, 1, anchor, 6));
    ASSERT_TRUE(ea.admissionMemory.witnessPositionDetermined(*in3, sum, 4, 2, anchor, 6));
    ASSERT_FALSE(ea.admissionMemory.witnessPositionDetermined(*in3, sum, 4, 3, anchor, 6));
    ASSERT_FALSE(ea.admissionMemory.witnessPositionDetermined(*in3, product, 4, 1, anchor, 6));
}

// The rule of the named value
// (`AdmissionMemory::witnessValueNamedByUniqueness`): for the elements
// "tok is a number, a + b = tok, c + d = tok" with a + b = v known, the
// uniqueness rule of + makes tok the value v. The derivation names the
// determining element, the known version and the rule, and the rule's
// premise instances in the rule's order with their scopes; the head's
// orientation only decides which premise of the core holds the witness.
// Not named: without a rule, with the rule at a child scope (it serves the
// child), with a rule of another operation, without the typing of the value
// (with the typing element; without that element the rule still serves),
// over an anchor fact, with the other arguments equal by class only, and at
// a position no declaration determines (the cancellation rule then serves
// once + is declared cancellative). Not named either: through the block's
// induction hypothesis, through a rule whose two premises of the core differ
// at a second position, through a rule with a further premise that is no
// typing, and through a rule whose head is no equality of the two values.
TEST(demand_built_rules, a_uniqueness_rule_makes_the_witness_the_named_value) {
    const std::vector<std::string> sums = { "(in[tok,1])", "(in3[a,b,tok,4])", "(in3[c,d,tok,4])" };
    struct Answer {
        bool named = false;
        gl::NamedValueDerivation derivation;
        std::vector<std::string> premises;
        std::vector<std::string> scopes;
    };
    const auto ask = [](gl::tests::ProverFixture& ea, gl::Memory& mb, const std::vector<std::string>& elements,
                        gl::NameId scope) {
        std::vector<gl::StrSpan> spans;
        for (const std::string& element : elements) spans.emplace_back(element);
        gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope frame(strings);
        gl::StrSpan premises[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        gl::NameId premiseScopes[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        Answer answer;
        answer.named = ea.admissionMemory.witnessValueNamedByUniqueness(mb, sp("tok"), spans.data(),
            static_cast<int32_t>(spans.size()), scope, strings, answer.derivation, premises, premiseScopes);
        for (int32_t p = 0; answer.named && p < answer.derivation.premiseN; ++p) {
            answer.premises.push_back(premises[p].toStdString());
            answer.scopes.push_back(mb.nameMap.decode(premiseScopes[p]));
        }
        return answer;
    };
    const gl::NameId main = gl::NameMap::MAIN_ID;
    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& mb = ea.body;
        prepareNamedValueBlock(ea, mb);
        ASSERT_FALSE(ask(ea, mb, sums, main).named);
    }
    for (const bool swapped : { false, true }) {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& mb = ea.body;
        prepareNamedValueBlock(ea, mb);
        const std::string rule = sumUniquenessRule(swapped);
        installRuleAt(ea, mb, rule, "main");
        const Answer answer = ask(ea, mb, sums, main);
        ASSERT_TRUE(answer.named);
        ASSERT_EQ(answer.derivation.element, 1);
        ASSERT_EQ(answer.derivation.position, 2);
        ASSERT_EQ(mb.nameMap.decode(answer.derivation.knownId), "(in3[a,b,v,4])");
        ASSERT_EQ(answer.derivation.knownScope, main);
        ASSERT_EQ(answer.derivation.ruleId, mb.ruleInterner.lookup(gl::StrSpan(rule)));
        ASSERT_EQ(answer.derivation.ruleScope, main);
        ASSERT_TRUE(answer.derivation.ruleRecord >= 0 && answer.derivation.ruleRecord < mb.joinRules.rules.size());
        const std::vector<std::string> expected = swapped
            ? std::vector<std::string>{ "(in[a,1])", "(in[b,1])", "(in3[a,b,v,4])", "(in3[a,b,tok,4])" }
            : std::vector<std::string>{ "(in[a,1])", "(in[b,1])", "(in3[a,b,tok,4])", "(in3[a,b,v,4])" };
        ASSERT_TRUE(answer.premises == expected);
        ASSERT_TRUE(answer.scopes == std::vector<std::string>(4, "main"));
    }
    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& mb = ea.body;
        prepareNamedValueBlock(ea, mb);
        const gl::NameId child = mb.nameMap.encodePush(main, "named_child");
        const std::string childName = mb.nameMap.decode(child);
        installRuleAt(ea, mb, sumUniquenessRule(false), childName);
        ASSERT_FALSE(ask(ea, mb, sums, main).named);
        const Answer answer = ask(ea, mb, sums, child);
        ASSERT_TRUE(answer.named);
        ASSERT_EQ(answer.derivation.ruleScope, child);
        ASSERT_TRUE(answer.scopes == (std::vector<std::string>{ "main", "main", childName, "main" }));
    }
    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& mb = ea.body;
        prepareNamedValueBlock(ea, mb);
        installRuleAt(ea, mb, productUniquenessRule(), "main");
        ASSERT_FALSE(ask(ea, mb, sums, main).named);
    }
    {
        // The same rule as the block's induction hypothesis serves no derivation.
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& mb = ea.body;
        prepareNamedValueBlock(ea, mb);
        const std::string rule = sumUniquenessRule(false);
        installRuleAt(ea, mb, rule, "main");
        ASSERT_TRUE(ask(ea, mb, sums, main).named);
        mb.recursionAuxyImplId = mb.ruleInterner.lookup(gl::StrSpan(rule));
        ASSERT_TRUE(mb.recursionAuxyImplId != 0);
        ASSERT_FALSE(ask(ea, mb, sums, main).named);
    }
    for (const std::string& rule : {
            // The two premises of the core differ at a second position.
            gl::ImplicationBuilder::reconstructImplicationFullBind(
                { "(in[1,u_1])", "(in[2,u_1])", "(in[5,u_1])", "(in3[1,2,3,u_4])", "(in3[1,5,4,u_4])" }, "(=[3,4])"),
            // A further premise that is no typing.
            gl::ImplicationBuilder::reconstructImplicationFullBind(
                { "(in[1,u_1])", "(in[2,u_1])", "(in2[1,2,u_3])", "(in3[1,2,3,u_4])", "(in3[1,2,4,u_4])" }, "(=[3,4])"),
            // A head that is no equality of the two values.
            gl::ImplicationBuilder::reconstructImplicationFullBind(
                { "(in[1,u_1])", "(in[2,u_1])", "(in3[1,2,3,u_4])", "(in3[1,2,4,u_4])" }, "(=[1,2])"),
            gl::ImplicationBuilder::reconstructImplicationFullBind(
                { "(in[1,u_1])", "(in[2,u_1])", "(in3[1,2,3,u_4])", "(in3[1,2,4,u_4])" }, "(in2[3,4,u_3])") }) {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& mb = ea.body;
        prepareNamedValueBlock(ea, mb);
        installRuleAt(ea, mb, rule, "main");
        ASSERT_FALSE(ask(ea, mb, sums, main).named);
    }
    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& mb = ea.body;
        prepareBlock(ea, mb, false);
        knowAtMain(mb, "(in3[a,b,v,4])");
        installRuleAt(ea, mb, sumUniquenessRule(false), "main");
        ASSERT_FALSE(ask(ea, mb, sums, main).named);
        ASSERT_TRUE(ask(ea, mb, { "(in3[a,b,tok,4])", "(in3[c,d,tok,4])" }, main).named);
    }
    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& mb = ea.body;
        prepareBlock(ea, mb, false);
        knowAtMain(mb, "(in3[2,2,2,4])");
        knowAtMain(mb, "(in[2,1])");
        installRuleAt(ea, mb, sumUniquenessRule(false), "main");
        ASSERT_FALSE(ask(ea, mb, { "(in[tok,1])", "(in3[2,2,tok,4])", "(in3[c,d,tok,4])" }, main).named);
    }
    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& mb = ea.body;
        prepareNamedValueBlock(ea, mb);
        knowAtMain(mb, "(in[e,1])");
        installRuleAt(ea, mb, sumUniquenessRule(false), "main");
        putClassesAt(mb, main, { { "a", "e" } });
        ASSERT_FALSE(ask(ea, mb, { "(in[tok,1])", "(in3[e,b,tok,4])", "(in3[c,d,tok,4])" }, main).named);
        ASSERT_TRUE(ask(ea, mb, sums, main).named);
    }
    {
        gl::tests::ProverFixture ea("Peano");
        gl::Memory& mb = ea.body;
        prepareBlock(ea, mb, false);
        knowAtMain(mb, "(in3[a,v,b,4])");
        knowAtMain(mb, "(in[v,1])");
        installRuleAt(ea, mb, sumCancellationRule(), "main");
        const std::vector<std::string> inputs = { "(in[tok,1])", "(in3[a,tok,b,4])", "(in3[c,tok,d,4])" };
        ea.parameters.cancellativeAnchorPositionCount = 0;
        ASSERT_FALSE(ask(ea, mb, inputs, main).named);
        ea.parameters.cancellativeAnchorPositions[0] = 4;
        ea.parameters.cancellativeAnchorPositionCount = 1;
        const Answer answer = ask(ea, mb, inputs, main);
        ASSERT_TRUE(answer.named);
        ASSERT_EQ(answer.derivation.position, 1);
        ASSERT_TRUE(answer.premises == (std::vector<std::string>{
            "(in[a,1])", "(in[tok,1])", "(in3[a,tok,b,4])", "(in3[a,v,b,4])" }));
    }
}

// The witness is the named value (D-1151):
// existence99 says "some number w with a + b = w and c + d = w". The known
// statement a + b = v names the value of the first sum while c + d = v is
// not known, so the known witness value check answers no; the uniqueness rule
// of + is installed. The witness draws one permanent name W, which no
// statement of the output names; c + d = v is deposited; nothing parks for
// the algebra construction and its completed receipt is written. The history
// holds the four rows of the derivation: the expansion with W from the
// existence, each element with W from it, W = v through the rule (the rule,
// then its premise instances sorted by text), and c + d = v from c + d = W
// and the equality; the typing of v, which is known, gets none. The
// derivation is mirrored into mailOut.
TEST(demand_built_rules, the_witness_is_the_named_value_through_a_uniqueness_rule) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    ea.parameters.trackHistory = true;
    defineTwoSums(ea);
    prepareNamedValueBlock(ea, mb);
    const std::string rule = sumUniquenessRule(false);
    installRuleAt(ea, mb, rule, "main");
    demandAtMain(ea, mb, "(in3[a,b,marker,4])");
    const std::string source = "(existence99[1,a,b,4,c,d])";
    const std::vector<std::string> statements = deliverAtMain(ea, mb, source);
    const std::string w = "it_0_lev_1_0";
    ASSERT_EQ(mb.startInt, 1);
    for (const std::string& statement : statements) ASSERT_FALSE(namesName(statement, w));
    ASSERT_TRUE(holds(statements, source));
    ASSERT_TRUE(holds(statements, "(in3[c,d,v,4])"));
    ASSERT_TRUE(mb.overallHashMemory.rejectedMap.empty());
    const gl::NameId main = gl::NameMap::MAIN_ID;
    const int32_t* receipt = mb.existenceReplays.find(
        gl::packOriginKey(ea.rejectedSources.canonicalExistenceId(mb, gl::StrSpan(source), main), main));
    ASSERT_TRUE(receipt != nullptr);
    ASSERT_EQ(*receipt & 1, 1);
    // Row 1: the expansion with W, from the existence.
    std::string expansion;
    for (const auto& entry : gl::decodeOriginMapSorted(mb.exprOriginMap, mb.originInterner)) {
        if (entry.first.second != "main" || !namesName(entry.first.first, w)) continue;
        for (const auto& line : entry.second)
            if (line.first == "expansion" && line.second.size() == 1 && line.second[0].original == source)
                expansion = entry.first.first;
    }
    ASSERT_FALSE(expansion.empty());
    // Row 2: each element with W, from the expansion.
    for (const std::string& element : { "(in[" + w + ",1])", "(in3[a,b," + w + ",4])", "(in3[c,d," + w + ",4])" }) {
        const auto lines = historyLines(mb, element, "main");
        ASSERT_EQ(lines.size(), 1u);
        ASSERT_EQ(lines[0].first, "disintegration");
        ASSERT_EQ(lines[0].second.size(), 1u);
        ASSERT_EQ(lines[0].second[0].original, expansion);
        ASSERT_EQ(lines[0].second[0].validityName, "main");
    }
    // Row 3: W = v through the uniqueness rule.
    const std::string equality = "(=[" + w + ",v])";
    const auto implication = historyLines(mb, equality, "main");
    ASSERT_EQ(implication.size(), 1u);
    ASSERT_EQ(implication[0].first, "implication");
    const std::vector<std::string> dependencies = {
        rule, "(in3[a,b," + w + ",4])", "(in3[a,b,v,4])", "(in[a,1])", "(in[b,1])" };
    ASSERT_EQ(implication[0].second.size(), dependencies.size());
    for (std::size_t k = 0; k < dependencies.size(); ++k) {
        ASSERT_EQ(implication[0].second[k].original, dependencies[k]);
        ASSERT_EQ(implication[0].second[k].validityName, "main");
    }
    // Row 4: c + d = v from c + d = W and the equality.
    const auto rewritten = historyLines(mb, "(in3[c,d,v,4])", "main");
    ASSERT_EQ(rewritten.size(), 1u);
    ASSERT_EQ(rewritten[0].first, "equality1");
    ASSERT_EQ(rewritten[0].second.size(), 2u);
    ASSERT_EQ(rewritten[0].second[0].original, "(in3[c,d," + w + ",4])");
    ASSERT_EQ(rewritten[0].second[1].original, equality);
    ASSERT_EQ(rewritten[0].second[1].validityName, "main");
    ASSERT_TRUE(historyLines(mb, "(in[v,1])", "main").empty());
    int64_t mailKey = 0;
    ASSERT_TRUE(gl::lookupOriginKey(mb.mailOutInterner, gl::StrSpan(equality), sp("main"), mailKey));
    ASSERT_EQ(mb.mailOut.origins_.runLen(mb.mailOut.origins_.lookup(mailKey)), 1);
}

// Where the rule of the named value does not decide, the witness is minted as
// before (its elements with W are statements, c + d = v is not deposited, no
// equality of W is derived): no uniqueness rule installed; the known version
// an anchor fact (0 + 0 = 0, which names no value); the witness an input of +
// while + is not declared cancellative (the cancellation rule is installed);
// the other arguments of the known version equal to the element's by class
// only (e and a one class: a mint in the first version).
TEST(demand_built_rules, a_witness_the_rule_of_the_named_value_does_not_decide_is_minted) {
    const std::string w = "it_0_lev_1_0";
    for (int scenario = 0; scenario < 4; ++scenario) {
        gl::tests::ProverFixture ea("Peano");
        const RegistryGuard guard;
        gl::Memory& mb = ea.body;
        ea.parameters.trackHistory = true;
        ea.parameters.cancellativeAnchorPositionCount = 0;
        defineTwoSums(ea);
        prepareBlock(ea, mb, false);
        mb.level = 1;
        mb.startInt = 0;
        std::string source;
        std::string minted;
        std::string named;
        std::string equality = "(=[" + w + ",v])";
        if (scenario == 0) {
            knowAtMain(mb, "(in3[a,b,v,4])");
            knowAtMain(mb, "(in[v,1])");
            demandAtMain(ea, mb, "(in3[a,b,marker,4])");
            source = "(existence99[1,a,b,4,c,d])";
            minted = "(in3[c,d," + w + ",4])";
            named = "(in3[c,d,v,4])";
        } else if (scenario == 1) {
            knowAtMain(mb, "(in3[2,2,2,4])");
            knowAtMain(mb, "(in[2,1])");
            installRuleAt(ea, mb, sumUniquenessRule(false), "main");
            demandAtMain(ea, mb, "(in3[c,d,marker,4])");
            source = "(existence99[1,2,2,4,c,d])";
            minted = "(in3[c,d," + w + ",4])";
            named = "(in3[c,d,2,4])";
            equality = "(=[" + w + ",2])";
        } else if (scenario == 2) {
            knowAtMain(mb, "(in3[a,v,b,4])");
            knowAtMain(mb, "(in[v,1])");
            installRuleAt(ea, mb, sumCancellationRule(), "main");
            demandAtMain(ea, mb, "(in3[a,marker,b,4])");
            source = "(existence98[1,a,b,4,c,d])";
            minted = "(in3[c," + w + ",d,4])";
            named = "(in3[c,v,d,4])";
        } else {
            knowAtMain(mb, "(in3[a,b,v,4])");
            knowAtMain(mb, "(in[v,1])");
            knowAtMain(mb, "(in[e,1])");
            installRuleAt(ea, mb, sumUniquenessRule(false), "main");
            putClassesAt(mb, gl::NameMap::MAIN_ID, { { "a", "e" } });
            demandAtMain(ea, mb, "(in3[c,d,marker,4])");
            source = "(existence99[1,e,b,4,c,d])";
            minted = "(in3[c,d," + w + ",4])";
            named = "(in3[c,d,v,4])";
        }
        const std::vector<std::string> statements = deliverAtMain(ea, mb, source);
        ASSERT_EQ(mb.startInt, 1);
        ASSERT_TRUE(holds(statements, minted));
        ASSERT_FALSE(holds(statements, named));
        ASSERT_TRUE(historyLines(mb, equality, "main").empty());
    }
}

// Without history the witness is still the named value: c + d = v is
// deposited, no statement names W, and no history line is written for W,
// the equality or c + d = v.
TEST(demand_built_rules, a_named_value_without_history_deposits_its_statements) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    ea.parameters.trackHistory = false;
    defineTwoSums(ea);
    prepareNamedValueBlock(ea, mb);
    installRuleAt(ea, mb, sumUniquenessRule(false), "main");
    demandAtMain(ea, mb, "(in3[a,b,marker,4])");
    const std::vector<std::string> statements = deliverAtMain(ea, mb, "(existence99[1,a,b,4,c,d])");
    const std::string w = "it_0_lev_1_0";
    ASSERT_EQ(mb.startInt, 1);
    for (const std::string& statement : statements) ASSERT_FALSE(namesName(statement, w));
    ASSERT_TRUE(holds(statements, "(in3[c,d,v,4])"));
    for (const auto& entry : gl::decodeOriginMapSorted(mb.exprOriginMap, mb.originInterner)) {
        ASSERT_FALSE(namesName(entry.first.first, w));
        ASSERT_TRUE(entry.first.first != "(in3[c,d,v,4])");
    }
}

namespace {

void holdNegatedContrapositive(gl::tests::ProverFixture& ea, gl::Memory& mb, const std::string& rule,
    const std::string& scope = "main", const int* levels = nullptr, int32_t levelCount = 0) {
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    mb.nameMap.encode(gl::StrSpan(scope));
    mb.expandedImplications.mint(gl::LbStatePairKey{
        mb.lbStateInterner.encode(gl::StrSpan(rule)),
        mb.lbStateInterner.encode(gl::StrSpan(scope)) });
    ea.rejectedSourceReplay.recordNegatedContrapositiveLevels(mb, gl::StrSpan(rule), gl::StrSpan(scope),
        levels, levelCount);
}

std::vector<std::string> mailAtScope(gl::Memory& mb, const gl::ColdMail& mail, const std::string& scope) {
    std::vector<std::string> out;
    for (const auto& row : gl::decodeInternalMailStatements(mail, mb.nameMap)) {
        if (row.first.validityName != scope) continue;
        out.push_back(row.first.original);
    }
    std::sort(out.begin(), out.end());
    return out;
}

}

TEST(negated_contrapositives, analyzer_accepts_local_multi_var_shapes_and_rejects_others) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::DemandBuiltRule parsed;
    const std::string fxyRule = "(>[1]!(in[1,u_10])(>[2](in[2,u_1])!(in2[1,2,u_11])))";
    const std::string idRule = "(>[1](in[1,u_1])(>[2]!(=[1,2])!(in2[1,2,u_12])))";
    const std::string limRule = "(>[1,2]!(in2[1,2,u_13])!(in2[1,2,u_11]))";

    ASSERT_TRUE(gl::analyzeNegatedContrapositiveRule(gl::StrSpan(fxyRule), sp("(fXY[11,10,1])"),
        ea.definitions, parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::NegatedContrapositive);
    ASSERT_EQ(parsed.premiseCount, 2);
    ASSERT_EQ(parsed.boundCount, 2);
    ASSERT_EQ(parsed.triggerCount, 2);
    ASSERT_TRUE(parsed.triggerKinds[0] == gl::DemandBuiltTrigger::Goal);
    ASSERT_TRUE(gl::equalSpans(parsed.triggerSpan(0), sp("!(in2[1,2,u_11])")));
    ASSERT_TRUE(parsed.triggerKinds[1] == gl::DemandBuiltTrigger::Refutation);
    ASSERT_TRUE(gl::equalSpans(parsed.triggerSpan(1), sp("(in2[1,2,u_11])")));

    // Instantiate negated premise and negated head.
    const gl::StrSpan vals[2] = { sp("a"), sp("b") };
    char buf[gl::kDemandBuiltTextCap];
    const int32_t premLen = gl::instantiateDemandBuiltPart(parsed, parsed.premises[0], vals, buf, sizeof buf);
    ASSERT_EQ(std::string(buf, static_cast<std::size_t>(premLen)), "!(in[a,10])");
    const int32_t headLen = gl::instantiateDemandBuiltPart(parsed, parsed.head, vals, buf, sizeof buf);
    ASSERT_EQ(std::string(buf, static_cast<std::size_t>(headLen)), "!(in2[a,b,11])");

    ASSERT_TRUE(gl::analyzeNegatedContrapositiveRule(gl::StrSpan(idRule), sp("(identity[12,1])"),
        ea.definitions, parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::NegatedContrapositive);
    ASSERT_TRUE(gl::analyzeNegatedContrapositiveRule(gl::StrSpan(limRule), sp("(limitSequence[11,13])"),
        ea.definitions, parsed));
    ASSERT_TRUE(parsed.kind == gl::DemandBuiltKind::NegatedContrapositive);

    // Negative shapes that must stay eager.
    const std::string oneVar = "(>[1]!(in[1,u_10])!(in[1,u_11]))";
    const std::string closedNoU = "(>[1,2,3]!(in[1,3])!(in2[1,2,3]))";
    const std::string negEqHead = "(>[1,2]!(in2[1,2,u_11])!(=[1,u_2]))";
    const std::string posHead = "(>[1]!(in[1,u_10])(>[2](in[2,u_1])(in2[1,2,u_11])))";
    const std::string posNonTypingPrem = "(>[1](in2[1,u_2,u_13])(>[2]!(in[2,u_10])!(in2[1,2,u_11])))";
    const std::string noNegPrem = "(>[1](in[1,u_1])(>[2](in[2,u_1])!(in2[1,2,u_11])))";
    const std::string missingBoundInHead = "(>[1]!(in[1,u_10])(>[2](in[2,u_1])(>[3](in[3,u_1])!(in2[1,2,u_11]))))";
    const std::string compoundOr = ea.structuralCompiler.compileExpression("!(&!(=[a,b])!(=[b,a]))");
    const std::string compoundCore = std::string(gl::extractExpressionSpan(gl::StrSpan(compoundOr)).ptr,
        static_cast<std::size_t>(gl::extractExpressionSpan(gl::StrSpan(compoundOr)).len));
    const std::string compoundHead = "(>[1]!(in[1,u_10])(>[2](in[2,u_1])!(" + compoundCore + "[1,2,u_11])))";

    for (const std::string& rejected : { oneVar, closedNoU, negEqHead, posHead, posNonTypingPrem,
             noNegPrem, missingBoundInHead, compoundHead }) {
        ASSERT_FALSE(gl::analyzeNegatedContrapositiveRule(gl::StrSpan(rejected), sp("(implication9[])"),
            ea.definitions, parsed));
    }

    // Registry findIndex, hasNegatedContrapositives, and citesHead == false.
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    ASSERT_FALSE(registry.hasNegatedContrapositives());
    ASSERT_EQ(registry.findIndex(gl::StrSpan(fxyRule)), -1);
    ASSERT_TRUE(gl::analyzeNegatedContrapositiveRule(gl::StrSpan(fxyRule), sp("(fXY[11,10,1])"),
        ea.definitions, parsed));
    ASSERT_TRUE(registry.add(parsed));
    ASSERT_TRUE(registry.hasNegatedContrapositives());
    ASSERT_EQ(registry.findIndex(gl::StrSpan(fxyRule)), 0);
    ASSERT_FALSE(registry.hasOrRules());
    ASSERT_FALSE(registry.hasEqualityIntroductions());
    ASSERT_FALSE(registry.hasWitnessRules());
    ASSERT_FALSE(registry.citesHead(sp("(in2[1,2,u_11])")));
    ASSERT_FALSE(registry.citesHead(sp("!(in2[1,2,u_11])")));
}

TEST(negated_contrapositives, levels_held_isolation_and_exact_fixed_u_trigger_filter) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    gl::Memory otherMb;
    mb.nameMap.encode("main");
    otherMb.nameMap.encode("main");
    const std::string fxyRule = "(>[1]!(in[1,u_10])(>[2](in[2,u_1])!(in2[1,2,u_11])))";
    const int levels[2] = { 1, 3 };
    holdNegatedContrapositive(ea, mb, fxyRule, "main", levels, 2);

    // Levels live in negatedContrapositiveLevels, leaving equalityIntroductionLevels empty.
    ASSERT_EQ(mb.equalityIntroductionLevels.count(), 0);
    const int64_t pairKey = gl::packInt32Pair(
        mb.lbStateInterner.lookup(gl::StrSpan(fxyRule)),
        mb.lbStateInterner.lookup(sp("main")));
    const int32_t row = mb.negatedContrapositiveLevels.lookup(pairKey);
    ASSERT_TRUE(row != 0 && mb.negatedContrapositiveLevels.runLen(row) == 2
        && mb.negatedContrapositiveLevels.valueAt(row, 0) == 1
        && mb.negatedContrapositiveLevels.valueAt(row, 1) == 3);
    ASSERT_EQ(mb.heldNegatedContrapositiveRules.count(), 1);

    // Exact fixed u_ matching and cross-block isolation.
    ASSERT_TRUE(gl::hasHeldNegatedContrapositiveTrigger(mb, sp("(in2[a,b,11])"), gl::DemandBuiltTrigger::Refutation));
    ASSERT_FALSE(gl::hasHeldNegatedContrapositiveTrigger(mb, sp("(in2[a,b,3])"), gl::DemandBuiltTrigger::Refutation));
    ASSERT_TRUE(gl::hasHeldNegatedContrapositiveTrigger(mb, sp("!(in2[a,b,11])"), gl::DemandBuiltTrigger::Goal));
    ASSERT_FALSE(gl::hasHeldNegatedContrapositiveTrigger(mb, sp("!(in2[a,b,3])"), gl::DemandBuiltTrigger::Goal));
    ASSERT_FALSE(gl::hasHeldNegatedContrapositiveTrigger(otherMb, sp("(in2[a,b,11])"),
        gl::DemandBuiltTrigger::Refutation));
    ASSERT_FALSE(gl::hasHeldNegatedContrapositiveTrigger(otherMb, sp("!(in2[a,b,11])"),
        gl::DemandBuiltTrigger::Goal));

    // Non-derived tier {-1} strips cleanly to an empty run.
    const int nonDerived[1] = { -1 };
    ea.rejectedSourceReplay.recordNegatedContrapositiveLevels(mb, gl::StrSpan(fxyRule), sp("main"), nonDerived, 1);
    const int32_t emptyRow = mb.negatedContrapositiveLevels.lookup(pairKey);
    ASSERT_TRUE(emptyRow != 0 && mb.negatedContrapositiveLevels.runLen(emptyRow) == 0);
}

TEST(negated_contrapositives, goal_and_positive_complement_wait_and_wake_in_descendant_scope) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.trackHistory = true;
    gl::Memory& mb = ea.body;
    mb.nameMap.encode("main");
    const std::string fxyRule = "(>[1]!(in[1,u_10])(>[2](in[2,u_1])!(in2[1,2,u_11])))";
    const int ruleLevel = 2;
    holdNegatedContrapositive(ea, mb, fxyRule, "main", &ruleLevel, 1);
    knowAtMain(mb, "(in[b,1])");

    // 1. Goal at main parks in deferredOrWaiting under missing !(in[a,10]), then wakes in child scope S.
    const gl::NameId goalId = mb.nameMap.encode("!(in2[a,b,11])");
    const int64_t goalKey = gl::packStatementKey(goalId, gl::NameMap::MAIN_ID);
    mb.intToBeProved.assignSet(goalKey, nullptr, 0);
    mb.pendingDeferredOrEvents.push_back(goalKey);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail).empty());

    const gl::NameId childScope = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("ordis_test_0"));
    const std::string childScopeStr = mb.nameMap.decode(childScope);
    const gl::NameId negMemId = mb.nameMap.encode("!(in[a,10])");
    const int64_t negMemAtChild = gl::packStatementKey(negMemId, childScope);
    mb.intKnownStatements.insert(gl::StatementKey{ negMemId, childScope }, gl::StatementFlags{ false, false });
    gl::StatementArrivals::stageDeferredOrEvent(mb, negMemAtChild);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    const std::vector<std::string> childBuilt = mailAtScope(mb, mb.sameIterationInternalMail, childScopeStr);
    ASSERT_EQ(childBuilt.size(), std::size_t(1));
    ASSERT_EQ(childBuilt[0], "!(in2[a,b,11])");

    // 2. Known positive complement (in2[c,b,11]) at main waits and wakes at child scope S2 for contradiction.
    const int64_t posFact = knowAtMain(mb, "(in2[c,b,11])");
    gl::StatementArrivals::stageDeferredOrEvent(mb, posFact);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    const gl::NameId child2 = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("ordis_test_1"));
    const std::string child2Str = mb.nameMap.decode(child2);
    const gl::NameId negCId = mb.nameMap.encode("!(in[c,10])");
    mb.intKnownStatements.insert(gl::StatementKey{ negCId, child2 }, gl::StatementFlags{ false, false });
    gl::StatementArrivals::stageDeferredOrEvent(mb, gl::packStatementKey(negCId, child2));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    const std::vector<std::string> child2Built = mailAtScope(mb, mb.sameIterationInternalMail, child2Str);
    ASSERT_EQ(child2Built.size(), std::size_t(1));
    ASSERT_EQ(child2Built[0], "!(in2[c,b,11])");

    // Scope wipe clears child-scope requests in negatedContrapositiveRequests while preserving main requests.
    const int64_t mainReq = gl::packStatementKey(mb.nameMap.encode("(in2[d,b,11])"), gl::NameMap::MAIN_ID);
    mb.negatedContrapositiveRequests.mint(mainReq);
    ASSERT_NE(mb.negatedContrapositiveRequests.lookup(gl::packStatementKey(mb.nameMap.lookup("(in2[c,b,11])"), child2)), 0);
    mb.wipeSubtrees(&child2, 1);
    ASSERT_EQ(mb.negatedContrapositiveRequests.lookup(gl::packStatementKey(mb.nameMap.lookup("(in2[c,b,11])"), child2)), 0);
    ASSERT_NE(mb.negatedContrapositiveRequests.lookup(mainReq), 0);
}

TEST(negated_contrapositives, or_leaf_and_conjunction_leaf_trigger_in_both_arrival_orders) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.trackHistory = true;
    const std::string fxyRule = "(>[1]!(in[1,u_10])(>[2](in[2,u_1])!(in2[1,2,u_11])))";
    const std::string andExpr = ea.structuralCompiler.compileExpression("(&(in2[x,y,f])(=[x,z]))");
    const std::string orExpr = ea.structuralCompiler.compileExpression(
        "!(&!(" + std::string(gl::extractExpressionSpan(gl::StrSpan(andExpr)).ptr,
                             static_cast<std::size_t>(gl::extractExpressionSpan(gl::StrSpan(andExpr)).len))
        + "[x,y,f,z])!(=[y,z]))");
    ea.supportingRuleCompiler.compileConjunctionRefutations();
    const std::string orInstance = ce::replaceKeysInString(orExpr, { {"x", "a"}, {"y", "b"}, {"f", "11"}, {"z", "c"} });

    // Order A: rule held before OR source arrives via registerOrImplicationSource.
    {
        gl::Memory& mb = ea.body;
        mb.nameMap.encode("main");
        const int lvl = 1;
        holdNegatedContrapositive(ea, mb, fxyRule, "main", &lvl, 1);
        knowAtMain(mb, "!(in[a,10])");
        knowAtMain(mb, "(in[b,1])");
        const int64_t orKey = knowAtMain(mb, orInstance);
        mb.intStatementLevelsMap.assignSet(orKey, &lvl, 1);
        const gl::IntEncodedExpr encoded = gl::encodeExpression(gl::EncodedExpression(orInstance, "main"), mb.nameMap);
        ea.orImplicationProcessor.registerOrImplicationSource(mb, encoded, nullptr);
        ASSERT_EQ(mb.negatedContrapositiveRequests.count(), 1);
        ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
        ASSERT_FALSE(holds(mailAtMain(mb, mb.sameIterationInternalMail), "!(in2[a,b,11])"));
        ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
        ASSERT_TRUE(holds(mailAtMain(mb, mb.sameIterationInternalMail), "!(in2[a,b,11])"));
    }

    // Order B: OR source registered before rule arrives via stageExistingDeferredOrEvents.
    {
        gl::Memory mb2;
        mb2.nameMap.encode("main");
        const int lvl = 1;
        knowAtMain(mb2, "!(in[a,10])");
        knowAtMain(mb2, "(in[b,1])");
        const int64_t orKey = knowAtMain(mb2, orInstance);
        mb2.intStatementLevelsMap.assignSet(orKey, &lvl, 1);
        const gl::IntEncodedExpr encoded = gl::encodeExpression(gl::EncodedExpression(orInstance, "main"), mb2.nameMap);
        ea.orImplicationProcessor.registerOrImplicationSource(mb2, encoded, nullptr);
        ASSERT_EQ(mb2.negatedContrapositiveRequests.count(), 0);
        holdNegatedContrapositive(ea, mb2, fxyRule, "main", &lvl, 1);
        ea.rejectedSourceReplay.stageExistingDeferredOrEvents(mb2, gl::StrSpan(fxyRule), sp("main"));
        ASSERT_EQ(mb2.negatedContrapositiveRequests.count(), 1);
        ASSERT_EQ(mb2.pendingDeferredOrEvents.size(), 1);
        ASSERT_FALSE(holds(mailAtMain(mb2, mb2.sameIterationInternalMail), "!(in2[a,b,11])"));
        ea.rejectedSourceReplay.drainDeferredOrEvents(mb2, mb2.sameIterationInternalMail);
        ASSERT_TRUE(holds(mailAtMain(mb2, mb2.sameIterationInternalMail), "!(in2[a,b,11])"));
    }
}

TEST(negated_contrapositives, chained_contrapositives_wake_upstream_rule_and_close) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.trackHistory = true;
    gl::Memory& mb = ea.body;
    mb.nameMap.encode("main");
    const std::string limRule = "(>[1,2]!(in2[1,2,u_13])!(in2[1,2,u_11]))";
    const std::string fxyRule = "(>[1]!(in[1,u_10])(>[2](in[2,u_1])!(in2[1,2,u_13])))";
    const int lvl = 1;
    holdNegatedContrapositive(ea, mb, limRule, "main", &lvl, 1);
    holdNegatedContrapositive(ea, mb, fxyRule, "main", &lvl, 1);
    knowAtMain(mb, "!(in[a,10])");
    knowAtMain(mb, "(in[b,1])");

    // Goal !(in2[a,b,11]) waits for !(in2[a,b,13]) and chains immediately to fxyRule, building !(in2[a,b,13]).
    const gl::NameId goalId = mb.nameMap.encode("!(in2[a,b,11])");
    const int64_t goalKey = gl::packStatementKey(goalId, gl::NameMap::MAIN_ID);
    mb.intToBeProved.assignSet(goalKey, nullptr, 0);
    mb.pendingDeferredOrEvents.push_back(goalKey);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mailAtMain(mb, mb.sameIterationInternalMail), std::vector<std::string>({ "!(in2[a,b,13])" }));

    // Absorbing !(in2[a,b,13]) as known wakes limRule and builds !(in2[a,b,11]).
    const int64_t midKey = knowAtMain(mb, "!(in2[a,b,13])");
    gl::StatementArrivals::stageDeferredOrEvent(mb, midKey);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    const std::vector<std::string> allBuilt = mailAtMain(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(allBuilt, std::vector<std::string>({ "!(in2[a,b,11])", "!(in2[a,b,13])" }));
}

TEST(negated_contrapositives, cyclic_and_self_loop_rules_terminate_on_descendant_wake) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.trackHistory = true;
    gl::Memory& mb = ea.body;
    mb.nameMap.encode("main");
    const std::string selfLoop = "(>[1,2]!(in2[1,2,u_11])!(in2[1,2,u_11]))";
    const std::string cyc12 = "(>[1,2]!(in2[1,2,u_11])!(in2[1,2,u_12]))";
    const std::string cyc21 = "(>[1,2]!(in2[1,2,u_12])!(in2[1,2,u_11]))";
    const std::string downstream = "(>[1,2]!(in2[1,2,u_12])!(in2[1,2,u_13]))";
    const int lvl = 1;
    holdNegatedContrapositive(ea, mb, selfLoop, "main", &lvl, 1);
    holdNegatedContrapositive(ea, mb, cyc12, "main", &lvl, 1);
    holdNegatedContrapositive(ea, mb, cyc21, "main", &lvl, 1);
    holdNegatedContrapositive(ea, mb, downstream, "main", &lvl, 1);

    // Goal !(in2[a,b,13]) at main chains !(in2[a,b,12]) <-> !(in2[a,b,11]) and parks on the 2-cycle.
    const gl::NameId goalId = mb.nameMap.encode("!(in2[a,b,13])");
    const int64_t goalKey = gl::packStatementKey(goalId, gl::NameMap::MAIN_ID);
    mb.intToBeProved.assignSet(goalKey, nullptr, 0);
    mb.pendingDeferredOrEvents.push_back(goalKey);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_TRUE(mailAtMain(mb, mb.sameIterationInternalMail).empty());

    // Self-loop rule never parked !(in2[a,b,11]) waiting on itself.
    const gl::NameId id11 = mb.nameMap.lookup("!(in2[a,b,11])");
    const gl::NameId id12 = mb.nameMap.lookup("!(in2[a,b,12])");
    ASSERT_TRUE(id11 != 0 && id12 != 0);
    const int32_t waitRow11 = mb.deferredOrWaiting.lookup(static_cast<int32_t>(id11));
    ASSERT_NE(waitRow11, 0);
    for (int32_t j = 0; j < mb.deferredOrWaiting.runLen(waitRow11); ++j) {
        ASSERT_NE(mb.deferredOrWaiting.valueAt(waitRow11, j),
            gl::packStatementKey(id11, gl::NameMap::MAIN_ID));
    }

    // Both !(in2[a,b,11]) and !(in2[a,b,12]) arrive at a strict descendant scope:
    // drain must terminate in one pass per active key and still build !(in2[a,b,13]).
    const gl::NameId child = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("ordis_cycle_0"));
    const std::string childStr = mb.nameMap.decode(child);
    mb.intKnownStatements.insert(gl::StatementKey{ id11, child }, gl::StatementFlags{ false, false });
    mb.intKnownStatements.insert(gl::StatementKey{ id12, child }, gl::StatementFlags{ false, false });
    gl::StatementArrivals::stageDeferredOrEvent(mb, gl::packStatementKey(id11, child));
    gl::StatementArrivals::stageDeferredOrEvent(mb, gl::packStatementKey(id12, child));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    const std::vector<std::string> childBuilt = mailAtScope(mb, mb.sameIterationInternalMail, childStr);
    ASSERT_EQ(childBuilt, std::vector<std::string>({ "!(in2[a,b,13])" }));
}

TEST(negated_contrapositives, long_compound_and_flat_or_leaves_do_not_overflow_or_crash) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.trackHistory = true;
    gl::Memory& mb = ea.body;
    mb.nameMap.encode("main");
    const std::string fxyRule = "(>[1]!(in[1,u_10])(>[2](in[2,u_1])!(in2[1,2,u_13])))";
    const int lvl = 1;
    holdNegatedContrapositive(ea, mb, fxyRule, "main", &lvl, 1);

    // 1. A >600-byte non-flat compound OR leaf (nested implication) must be
    //    ignored cleanly without hitting any fixed buffer assertion.
    std::string longCompound = "(>[9]";
    for (int i = 0; i < 70; ++i) {
        longCompound += "(in[9,1])";
    }
    longCompound += "(in[9,1]))";
    ASSERT_TRUE(longCompound.size() > std::size_t{ 512 });
    gl::stageNegatedContrapositiveOrLeaf(mb, ea.definitions, gl::StrSpan(longCompound), gl::NameMap::MAIN_ID);
    ASSERT_EQ(mb.negatedContrapositiveRequests.count(), 0);
    ASSERT_TRUE(mb.pendingDeferredOrEvents.empty());

    // 2. A >600-byte positive flat atom matching the held trigger must stage
    //    cleanly onto worker scratch without tripping a 512-byte cap.
    const std::string longVar(520, 'a');
    const std::string longFlatAtom = "(in2[" + longVar + ",b,13])";
    ASSERT_TRUE(longFlatAtom.size() > std::size_t{ 512 });
    gl::stageNegatedContrapositiveOrLeaf(mb, ea.definitions, gl::StrSpan(longFlatAtom), gl::NameMap::MAIN_ID);
    ASSERT_EQ(mb.negatedContrapositiveRequests.count(), 1);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 1);
}

TEST(demand_built_rules, equality_introduction_registry_index_and_trigger_probes) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const PeanoAnchors anchors;
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    gl::DemandBuiltRule sum;
    ASSERT_TRUE(analyze(ea.definitions, kSumRule, anchors.spans, 6, sum));
    const std::string pairOr =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    gl::DemandBuiltRule orRule;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(typedOrRule(ea, pairOr)), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, orRule));
    const IntroductionOr two = conjunctionIntroductions(ea);
    gl::DemandBuiltRule intro1;
    ASSERT_TRUE(gl::analyzeEqualityIntroductionRule(gl::StrSpan(two.equality), sp("(implication9[])"),
        ea.definitions, intro1));
    const IntroductionOr single = equalityIntroductions(ea);
    gl::DemandBuiltRule intro2;
    ASSERT_TRUE(gl::analyzeEqualityIntroductionRule(gl::StrSpan(single.equality), sp("(implication9[])"),
        ea.definitions, intro2));
    const std::string contraText = "(>[1]!(in[1,u_10])(>[2](in[2,u_1])!(in2[1,2,u_11])))";
    gl::DemandBuiltRule contra;
    ASSERT_TRUE(gl::analyzeNegatedContrapositiveRule(gl::StrSpan(contraText), sp("(fXY[11,10,1])"),
        ea.definitions, contra));

    ASSERT_TRUE(registry.add(sum));    // index 0
    ASSERT_TRUE(registry.add(intro1)); // index 1
    ASSERT_TRUE(registry.add(orRule)); // index 2
    ASSERT_TRUE(registry.add(contra)); // index 3
    ASSERT_TRUE(registry.add(intro2)); // index 4

    std::vector<int32_t> intros;
    registry.forEachEqualityIntroductionRuleIndex([&](int32_t idx) { intros.push_back(idx); });
    ASSERT_EQ(intros, (std::vector<int32_t>{ 1, 4 }));

    std::vector<int32_t> clamped;
    registry.forEachEqualityIntroductionRuleIndex([&](int32_t idx) { clamped.push_back(idx); }, 3);
    ASSERT_EQ(clamped, (std::vector<int32_t>{ 1 }));

    // Trigger probes use the kind-specific indices for all four trigger kinds.
    const std::string negIntro = "!" + groundOf(two.premise, "a");
    ASSERT_TRUE(registry.hasOrTrigger(sp(("!(" + two.name + "[a,b,11,9,10])").c_str()), gl::DemandBuiltTrigger::Negation));
    ASSERT_TRUE(registry.hasOrTrigger(sp(("(" + two.name + "[a,b,11,9,10])").c_str()), gl::DemandBuiltTrigger::Goal));
    ASSERT_TRUE(registry.hasOrTrigger(sp("!(preorder[1,4,a,b])"), gl::DemandBuiltTrigger::Refutation));
    ASSERT_TRUE(registry.hasOrTrigger(sp("(preorder[1,4,a,b])"), gl::DemandBuiltTrigger::CaseDemand));
    ASSERT_FALSE(registry.hasOrTrigger(sp("!(in2[a,b,11])"), gl::DemandBuiltTrigger::Negation));
    ASSERT_FALSE(registry.hasOrTrigger(sp("!(in2[a,b,11])"), gl::DemandBuiltTrigger::Goal));
    ASSERT_FALSE(registry.hasOrTrigger(sp("(in2[a,b,11])"), gl::DemandBuiltTrigger::Refutation));
    (void)negIntro;

    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    intros.clear();
    registry.forEachEqualityIntroductionRuleIndex([&](int32_t idx) { intros.push_back(idx); });
    ASSERT_TRUE(intros.empty());
    ASSERT_FALSE(registry.hasEqualityIntroductions());
}

TEST(demand_built_rules, stage_deferred_or_event_skips_equality_intros_without_levels) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const IntroductionOr two = conjunctionIntroductions(ea);
    gl::Memory unheld;
    gl::Memory held;
    unheld.nameMap.encode("main");
    held.nameMap.encode("main");
    holdIntroduction(ea, held, two.equality);

    const std::string negated = "!(" + two.name + "[a,b,11,9,10])";
    const int64_t unheldKey = knowAtMain(unheld, negated);
    const int64_t heldKey = knowAtMain(held, negated);

    gl::StatementArrivals::stageDeferredOrEvent(unheld, unheldKey);
    ASSERT_EQ(unheld.pendingDeferredOrEvents.size(), 0);

    gl::StatementArrivals::stageDeferredOrEvent(held, heldKey);
    ASSERT_EQ(held.pendingDeferredOrEvents.size(), 1);
    ASSERT_EQ(held.pendingDeferredOrEvents[0], heldKey);
}

TEST(demand_built_rules, drain_deferred_or_events_filters_held_rules_and_preserves_order) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const PeanoAnchors anchors;
    gl::Memory& mb = ea.body;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const std::string orA =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(preorder[1,4,10,9]))");
    const std::string orB =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(=[9,10]))");
    const std::string orUnheld =
        ea.structuralCompiler.compileExpression("!(&!(preorder[1,4,9,10])!(in2[9,10,3]))");
    const std::string ruleA = typedOrRule(ea, orA);
    const std::string ruleB = typedOrRule(ea, orB);
    const std::string ruleUnheld = typedOrRule(ea, orUnheld);
    gl::DemandBuiltRule parsedA, parsedB, parsedUnheld;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(ruleA), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsedA));
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(ruleB), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsedB));
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(ruleUnheld), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, parsedUnheld));
    const IntroductionOr two = conjunctionIntroductions(ea);
    gl::DemandBuiltRule introUnheld;
    ASSERT_TRUE(gl::analyzeEqualityIntroductionRule(gl::StrSpan(two.equality), sp("(implication9[])"),
        ea.definitions, introUnheld));

    // Register in reverse rule-text order plus two rules this block does not hold.
    gl::DemandBuiltRuleRegistry& registry = gl::DemandBuiltRuleRegistry::instance();
    const bool aFirst = gl::compareSpans(parsedA.textSpan(), parsedB.textSpan()) < 0;
    registry.add(aFirst ? parsedB : parsedA);
    registry.add(parsedUnheld);
    registry.add(introUnheld);
    registry.add(aFirst ? parsedA : parsedB);

    knowAtMain(mb, anchor);
    knowAtMain(mb, "(implication9[])");
    knowAtMain(mb, "(in[a,1])");
    knowAtMain(mb, "(in[b,1])");
    mb.expandedImplications.mint(gl::LbStatePairKey{
        mb.lbStateInterner.encode(ruleA), mb.lbStateInterner.encode("main") });
    mb.expandedImplications.mint(gl::LbStatePairKey{
        mb.lbStateInterner.encode(ruleB), mb.lbStateInterner.encode("main") });

    const int64_t trigger = knowAtMain(mb, "!(preorder[1,4,a,b])");
    const int64_t unrelated = knowAtMain(mb, "!(in2[a,b,3])");
    mb.pendingDeferredOrEvents.push_back(unrelated);
    mb.pendingDeferredOrEvents.push_back(trigger);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);

    const std::string instA1 = orInstance(ruleA, "a", "b");
    const std::string instA2 = orInstance(ruleA, "b", "a");
    const std::string instB1 = orInstance(ruleB, "a", "b");
    const std::vector<std::string> got = mailAtMain(mb, mb.sameIterationInternalMail);
    std::vector<std::string> expected = { instA1, instA2, instB1 };
    std::sort(expected.begin(), expected.end());
    ASSERT_EQ(got, expected);
    ASSERT_TRUE(mb.nameMap.lookup(orInstance(ruleUnheld, "a", "b")) == 0);
    ASSERT_TRUE(mb.nameMap.lookup(instanceOf(two.name, "a,b,11,9,10")) == 0);
}

TEST(demand_built_rules, build_rule_instance_returns_implied_and_preserves_guards_and_release) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["or9050"] = gl::LogicalEntity("or",
        { "(in2[u_1,u_2,u_3])", "(=[u_1,u_2])" }, "(or9050[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    const std::string rule = "(>[1](in[1,u_1])(>[2](in[2,u_1])(or9050[1,2,u_3])))";
    const std::string carrier = "(implication9[])";
    const gl::StrSpan premises[2] = { sp("(in[a,1])"), sp("(in[b,1])") };
    const std::string head = "(or9050[a,b,3])";

    // 1. Literal disjunct known -> Implied, no mail emitted.
    {
        gl::Memory mb;
        prepareOrBlock(ea, mb, { "a", "b" }, false);
        mb.expandedImplications.mint(gl::LbStatePairKey{
            mb.lbStateInterner.encode(rule), mb.lbStateInterner.encode("main") });
        knowAtMain(mb, "(in2[a,b,3])");
        int32_t missing = -1;
        ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(rule), gl::StrSpan(carrier),
            premises, 2, gl::StrSpan(head), sp("main"), mb.sameIterationInternalMail, missing)
            == gl::DemandBuildResult::Implied);
        ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 0);

        // Compressor mode skips the implied check and builds.
        ea.parameters.compressor_mode = true;
        ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(rule), gl::StrSpan(carrier),
            premises, 2, gl::StrSpan(head), sp("main"), mb.sameIterationInternalMail, missing)
            == gl::DemandBuildResult::Built);
        ea.parameters.compressor_mode = false;
        ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 1);

        // Mid-absorb rule staging skips the implied check and builds.
        mb.sameIterationInternalMail.clear();
        mb.ruleStagingArmDepth = 1;
        ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(rule), gl::StrSpan(carrier),
            premises, 2, gl::StrSpan(head), sp("main"), mb.sameIterationInternalMail, missing)
            == gl::DemandBuildResult::Built);
        mb.ruleStagingArmDepth = 0;
        ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 1);

        // Premise-core reader keeps the row and builds.
        mb.sameIterationInternalMail.clear();
        const gl::NameId coreId = mb.nameMap.encode(sp("or9050"));
        gl::tests::HashRuleInstallerFixture::plantPremiseCore(mb.joinRules, mb.ruleInterner,
            gl::JoinRuleStore::kPoolLocal, coreId, 0, 1);
        gl::refreshUsedAsPremise(mb);
        ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(rule), gl::StrSpan(carrier),
            premises, 2, gl::StrSpan(head), sp("main"), mb.sameIterationInternalMail, missing)
            == gl::DemandBuildResult::Built);
        ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 1);
    }

    // 2. Class-modulo disjunct known -> Implied.
    {
        gl::Memory mb;
        prepareOrBlock(ea, mb, { "a", "b" }, false);
        mb.expandedImplications.mint(gl::LbStatePairKey{
            mb.lbStateInterner.encode(rule), mb.lbStateInterner.encode("main") });
        knowAtMain(mb, "(in2[c,b,3])");
        putClassesAt(mb, gl::NameMap::MAIN_ID, { { "a", "c" } });
        int32_t missing = -1;
        ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(rule), gl::StrSpan(carrier),
            premises, 2, gl::StrSpan(head), sp("main"), mb.sameIterationInternalMail, missing)
            == gl::DemandBuildResult::Implied);
        ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 0);
    }

    // 3. Minted open goal head refused inside an _ordis_ branch stages pendingOrReleases (I-174).
    {
        gl::Memory mb;
        prepareOrBlock(ea, mb, { "a" }, false);
        mb.expandedImplications.mint(gl::LbStatePairKey{
            mb.lbStateInterner.encode(rule), mb.lbStateInterner.encode("main") });
        knowAtMain(mb, "(in2[a,b,3])");
        const std::string orSig = "(or9050[x,y,3])";
        const gl::NameId branch = mb.nameMap.encodePush(gl::NameMap::MAIN_ID,
            sp("ordis_(or9050[x,y,3])_(in2[x,y,3])"));
        const std::string branchName = mb.nameMap.decode(branch);
        const int level = 0;
        const gl::NameId bTypeId = mb.nameMap.encode(sp("(in[b,1])"));
        mb.intKnownStatements.insert(gl::StatementKey{ bTypeId, branch }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ bTypeId, branch }, &level, 1);
        const int32_t cohortId = gl::mintOrCohortId(mb.lbStateInterner,
            mb.lbStateInterner.encode(sp("main")),
            mb.lbStateInterner.encode(gl::StrSpan(orSig)));
        mb.orPendingBranches.insertSorted(cohortId, mb.lbStateInterner.encode(sp("(in2[x,y,3])")));
        const gl::NameId headId = mb.nameMap.encode(gl::StrSpan(head));
        mb.intToBeProved.assignSet(gl::packStatementKey(headId, gl::NameMap::MAIN_ID), nullptr, 0);
        int32_t missing = -1;
        ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(rule), gl::StrSpan(carrier),
            premises, 2, gl::StrSpan(head), gl::StrSpan(branchName), mb.sameIterationInternalMail, missing)
            == gl::DemandBuildResult::Implied);
        ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 0);
        ASSERT_NE(mb.pendingOrReleases.lookup(cohortId), 0);
    }

    // 4. Closed (intValidityNamesToFilter) or phase-3-ignored firing scope skips
    //    compactStatementImplied (no zombie canonical scope, no refused-deposit release).
    for (int mode = 0; mode < 2; ++mode) {
        gl::Memory mb;
        prepareOrBlock(ea, mb, { "a" }, false);
        mb.expandedImplications.mint(gl::LbStatePairKey{
            mb.lbStateInterner.encode(rule), mb.lbStateInterner.encode("main") });
        knowAtMain(mb, "(in2[a,b,3])");
        const std::string orSig = "(or9050[x,y,3])";
        const gl::NameId branch = mb.nameMap.encodePush(gl::NameMap::MAIN_ID,
            sp("ordis_(or9050[x,y,3])_(in2[x,y,3])"));
        const gl::NameId child = mb.nameMap.encodePush(branch, sp("(implication9051[a])"));
        const std::string childName = mb.nameMap.decode(child);
        const int level = 0;
        const gl::NameId bTypeId = mb.nameMap.encode(sp("(in[b,1])"));
        mb.intKnownStatements.insert(gl::StatementKey{ bTypeId, child }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ bTypeId, child }, &level, 1);
        const int32_t cohortId = gl::mintOrCohortId(mb.lbStateInterner,
            mb.lbStateInterner.encode(sp("main")),
            mb.lbStateInterner.encode(gl::StrSpan(orSig)));
        mb.orPendingBranches.insertSorted(cohortId, mb.lbStateInterner.encode(sp("(in2[x,y,3])")));
        const gl::NameId headId = mb.nameMap.encode(gl::StrSpan(head));
        mb.intToBeProved.assignSet(gl::packStatementKey(headId, gl::NameMap::MAIN_ID), nullptr, 0);

        gl::ScratchArena& g = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchScope gFrame(g);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&g, &dirty);
        if (mode == 0) {
            mb.intValidityNamesToFilter.mint(branch);
        } else {
            ignoredRoots.mint(branch);
            mb.phase3IgnoredOrRoots = &ignoredRoots;
        }
        int32_t missing = -1;
        ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(rule), gl::StrSpan(carrier),
            premises, 2, gl::StrSpan(head), gl::StrSpan(childName), mb.sameIterationInternalMail, missing)
            == gl::DemandBuildResult::Built);
        ASSERT_EQ(mb.canonicalEquivalenceClassesMap.lookup(child), 0);
        ASSERT_EQ(mb.pendingOrReleases.lookup(cohortId), 0);
        mb.phase3IgnoredOrRoots = nullptr;
    }
}

TEST(equality_introductions, deferred_or_wait_overlay_dedups_and_flushes_fast_and_rebuild_paths) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& mb = ea.body;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId s1 = mb.nameMap.encodePush(mainId, sp("s1"));
    const gl::NameId s2 = mb.nameMap.encodePush(mainId, sp("s2"));
    const auto prem = [&](const char* txt) { return static_cast<int32_t>(mb.nameMap.encode(txt)); };
    const int32_t p1 = prem("(=[p1,9])");
    const int32_t p2 = prem("(=[p2,9])");
    const int32_t p3 = prem("(=[p3,9])");
    const int32_t p4 = prem("(=[p4,9])");
    const int32_t p5New = prem("(=[p5,9])");
    const int32_t p6New = prem("(=[p6,9])");
    const auto mkKey = [&](const char* txt, gl::NameId sc) {
        return gl::packStatementKey(mb.nameMap.encode(txt), sc);
    };
    const int64_t w1 = mkKey("(g1[a])", mainId);
    const int64_t w2 = mkKey("(g2[a])", s1);
    const int64_t w3 = mkKey("(g3[a])", s2);
    const int64_t w4 = mkKey("(g4[a])", mainId);
    const int64_t w5 = mkKey("(g5[a])", mainId);
    const int64_t w6 = mkKey("(g6[a])", mainId);
    const int64_t w7 = mkKey("(g7[a])", s1);
    const int64_t w8 = mkKey("(g8[a])", mainId);

    const auto sortedPair = [](int64_t a, int64_t b, int64_t* out) {
        if (a < b) { out[0] = a; out[1] = b; }
        else { out[0] = b; out[1] = a; }
    };
    int64_t p1Init[2];
    sortedPair(w1, w3, p1Init);
    mb.deferredOrWaiting.assignSet(p1, p1Init, 2);
    mb.deferredOrWaiting.assignSet(p2, &w2, 1);
    mb.deferredOrWaiting.assignSet(p3, &w3, 1);
    mb.deferredOrWaiting.assignSet(p4, &w4, 1);

    const auto runOf = [&](int32_t premId) {
        std::vector<int64_t> out;
        const int32_t row = mb.deferredOrWaiting.lookup(premId);
        if (row == 0) return out;
        for (int32_t j = 0; j < mb.deferredOrWaiting.runLen(row); ++j)
            out.push_back(mb.deferredOrWaiting.valueAt(row, j));
        return out;
    };
    auto expectedSorted = [](std::vector<int64_t> v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        return v;
    };

    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    {
        gl::ScratchScope scope(arena);
        gl::DeferredOrWaitOverlay fastOverlay(arena);
        ASSERT_EQ(fastOverlay.waitEpochFor(p1), 0);
        ASSERT_TRUE(fastOverlay.hasWaits(mb, p1));
        ASSERT_FALSE(fastOverlay.hasWaits(mb, p5New));
        std::vector<int64_t> visited;
        fastOverlay.visitWaits(mb, p1, [&](int64_t wk) { visited.push_back(wk); });
        ASSERT_EQ(visited, (std::vector<int64_t>{ p1Init[0], p1Init[1] }));

        // Dedup against sorted existing row & against overlay, fast-path <= 2 existing + 1 new.
        ASSERT_FALSE(fastOverlay.addWait(mb, p1, w1));
        ASSERT_EQ(fastOverlay.waitEpochFor(p1), 0);
        ASSERT_TRUE(fastOverlay.addWait(mb, p1, w5));
        ASSERT_TRUE(fastOverlay.waitEpochFor(p1) > 0);
        ASSERT_FALSE(fastOverlay.addWait(mb, p1, w5));
        ASSERT_TRUE(fastOverlay.addWait(mb, p5New, w6));
        ASSERT_TRUE(fastOverlay.hasWaits(mb, p5New));
        fastOverlay.flushTo(mb);
    }
    ASSERT_EQ(runOf(p1), expectedSorted({ w1, w3, w5 }));
    ASSERT_EQ(runOf(p5New), (std::vector<int64_t>{ w6 }));
    ASSERT_EQ(runOf(p2), (std::vector<int64_t>{ w2 }));

    // Full linear rebuild path: > 2 existing premises modified + p4 emptied via replaceWaits.
    {
        gl::ScratchScope scope(arena);
        gl::DeferredOrWaitOverlay rebuildOverlay(arena);
        gl::DirtyState d = gl::DirtyState::Clean;
        gl::PagedVector<int64_t> emptyKept(&arena, &d);
        ASSERT_TRUE(rebuildOverlay.addWait(mb, p1, w7));
        ASSERT_TRUE(rebuildOverlay.addWait(mb, p2, w7));
        ASSERT_TRUE(rebuildOverlay.addWait(mb, p3, w8));
        rebuildOverlay.replaceWaits(mb, p4, emptyKept);
        ASSERT_FALSE(rebuildOverlay.hasWaits(mb, p4));
        ASSERT_TRUE(rebuildOverlay.addWait(mb, p6New, w8));
        rebuildOverlay.flushTo(mb);
    }
    ASSERT_EQ(mb.deferredOrWaiting.lookup(p4), 0);
    ASSERT_EQ(runOf(p1), expectedSorted({ w1, w3, w5, w7 }));
    ASSERT_EQ(runOf(p2), expectedSorted({ w2, w7 }));
    ASSERT_EQ(runOf(p3), expectedSorted({ w3, w8 }));
    ASSERT_EQ(runOf(p5New), (std::vector<int64_t>{ w6 }));
    ASSERT_EQ(runOf(p6New), (std::vector<int64_t>{ w8 }));
}

TEST(equality_introductions, drain_deferred_or_events_dedups_skips_unheld_and_preserves_order) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    ea.parameters.trackHistory = false;
    gl::Memory& mb = ea.body;
    const IntroductionOr twoHeld = conjunctionIntroductions(ea);
    // Register a distinct equality introduction rule that is NOT held by mb.
    const IntroductionOr unheldOne = equalityIntroductions(ea);
    ASSERT_FALSE(unheldOne.equality.empty());
    ASSERT_NE(unheldOne.equality, twoHeld.equality);
    holdIntroduction(ea, mb, twoHeld.equality);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(unheldOne.equality), sp("(implication18[])")));

    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId parentId = mb.nameMap.encodePush(mainId, sp("sub"));
    const gl::NameId childId = mb.nameMap.encodePush(parentId, sp("ordis_c"));
    const auto knowAtScope = [&](const char* txt, gl::NameId sc) {
        const int level = 0;
        const gl::NameId id = mb.nameMap.encode(txt);
        mb.intKnownStatements.insert(gl::StatementKey{ id, sc }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, sc }, &level, 1);
        return gl::packStatementKey(id, sc);
    };

    const std::string heldInstance = instanceOf(twoHeld.name, "a,b,11,9,10");
    const std::string unheldInstance = groundOf(unheldOne.premise, "c");
    const int64_t heldParentGoal = gl::packStatementKey(mb.nameMap.encode(heldInstance), parentId);
    const int64_t unheldMainGoal = gl::packStatementKey(mb.nameMap.encode(unheldInstance), mainId);
    mb.intToBeProved.assignSet(heldParentGoal, nullptr, 0);
    mb.intToBeProved.assignSet(unheldMainGoal, nullptr, 0);

    const int64_t eqAChild = knowAtScope("(=[a,9])", childId);
    knowAtScope("(=[c,9])", mainId);

    // Stage duplicate occurrences of known premise and parent goal in one drain:
    // heldParentGoal parks on (=[a,9]), eqAChild (at child) wakes it into (heldInstance, childId),
    // which parks on (=[b,10]) and stays deduplicated across the duplicate queued events;
    // unheldMainGoal stays ignored even though its equalities are known.
    mb.pendingDeferredOrEvents.push_back(heldParentGoal);
    mb.pendingDeferredOrEvents.push_back(heldParentGoal);
    mb.pendingDeferredOrEvents.push_back(eqAChild);
    mb.pendingDeferredOrEvents.push_back(eqAChild);
    mb.pendingDeferredOrEvents.push_back(unheldMainGoal);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.pendingDeferredOrEvents.size(), 0);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 0);

    // Completing (=[b,10]) at child builds heldInstance at childId exactly once.
    const int64_t eqBChild = knowAtScope("(=[b,10])", childId);
    gl::StatementArrivals::stageDeferredOrEvent(mb, eqBChild);
    mb.pendingDeferredOrEvents.push_back(eqBChild);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 1);
    const gl::IntMailStatementKey built = mb.sameIterationInternalMail.statements_.decodeKey(1);
    ASSERT_EQ(mb.nameMap.decode(built.originalId), heldInstance);
    ASSERT_EQ(mb.nameMap.decode(built.validityId), mb.nameMap.decode(childId));
}

// A 3-disjunct demand-built OR (trichotomy: strictOrder(a,b) | a=b | strictOrder(b,a))
// does not build on a single refutation `!(a=b)` (two disjuncts remain open); it builds
// as soon as a second disjunct is refuted (including via an `and` conjunct refuter such
// as `!(preorder(a,b))` or via a swapped inequality `!(b=a)`).
TEST(demand_built_rules, three_disjunct_or_refutation_waits_for_unit_propagation) {
    gl::tests::ProverFixture ea("Peano");
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    const std::string less = ea.structuralCompiler.compileExpression("(&(preorder[1,4,9,10])!(=[9,10]))");
    const std::string greater = ea.structuralCompiler.compileExpression("(&(preorder[1,4,10,9])!(=[10,9]))");
    ea.supportingRuleCompiler.compileConjunctionRefutations();
    const std::string orCompact = ea.structuralCompiler.compileExpression(
        "!(&(&!" + less + "!(=[9,10]))!" + greater + ")");
    const std::string rule = typedOrRule(ea, orCompact);
    gl::Memory& mb = ea.body;
    mb.isActive = true;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const int level = 0;
    const auto knowHere = [&](const std::string& txt) {
        const gl::NameId id = mb.nameMap.encode(gl::StrSpan(txt));
        mb.intKnownStatements.insert(gl::StatementKey{ id, mainId }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, mainId }, &level, 1);
        return gl::packStatementKey(id, mainId);
    };
    const auto substArg = [](std::string s, const std::string& from, const std::string& to) {
        for (const std::string sep : { ",", "]" }) {
            for (const std::string pre : { "[", "," }) {
                const std::string needle = pre + from + sep;
                const std::string repl = pre + to + sep;
                std::size_t pos = 0;
                while ((pos = s.find(needle, pos)) != std::string::npos) {
                    s.replace(pos, needle.size(), repl);
                    pos += repl.size();
                }
            }
        }
        return s;
    };
    knowHere(anchor);
    knowHere("(implication9[])");
    knowHere("(in[a,1])");
    knowHere("(in[b,1])");
    mb.expandedImplications.mint(gl::LbStatePairKey{
        mb.lbStateInterner.encode(rule), mb.lbStateInterner.encode("main") });
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));

    // Direct check of instantiateDemandBuiltAtom on positive and negated trigger spans.
    const gl::DemandBuiltRule* regRule = gl::DemandBuiltRuleRegistry::instance().find(gl::StrSpan(rule));
    ASSERT_NE(regRule, nullptr);
    gl::StrSpan instVals[gl::kDemandBuiltBoundCap];
    for (int32_t q = 0; q < regRule->boundCount; ++q) instVals[q] = regRule->fixedSpan(q);
    instVals[regRule->boundIndex(sp("9"))] = sp("a");
    instVals[regRule->boundIndex(sp("10"))] = sp("b");
    char atomBuf[gl::kDemandBuiltTextCap];
    const int32_t posLen = gl::instantiateDemandBuiltAtom(*regRule, sp("(preorder[1,u_4,9,10])"),
        instVals, atomBuf, gl::kDemandBuiltTextCap);
    ASSERT_EQ(gl::StrSpan(atomBuf, posLen).toStdString(), std::string("(preorder[1,4,a,b])"));
    const int32_t negLen = gl::instantiateDemandBuiltAtom(*regRule, sp("!(preorder[1,u_4,9,10])"),
        instVals, atomBuf, gl::kDemandBuiltTextCap);
    ASSERT_EQ(gl::StrSpan(atomBuf, negLen).toStdString(), std::string("!(preorder[1,4,a,b])"));

    // Single refutation `!(=[b,a])` (swapped relative to `=[a,b]`): 2 disjuncts remain -> skip.
    const int64_t neqBA = knowHere("!(=[b,a])");
    mb.pendingDeferredOrEvents.push_back(neqBA);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 0);

    // Second refutation `!(preorder[1,4,a,b])` (conjunction refuter for `strictOrder[1,4,a,b]`):
    // both symmetric orientations (a,b) and (b,a) now have only `strictOrder[1,4,b,a]` unrefuted,
    // so both trichotomy instances build once (matching `a_refuting_fact_builds_both_or_instances_of_its_pair`).
    const int64_t notPoAB = knowHere("!(preorder[1,4,a,b])");
    mb.pendingDeferredOrEvents.push_back(notPoAB);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 2);
    const std::string expectedAB = substArg(substArg(orCompact, "9", "a"), "10", "b");
    const std::string expectedBA = substArg(substArg(orCompact, "9", "b"), "10", "a");
    std::vector<std::string> builtTexts;
    for (int32_t i = 1; i <= mb.sameIterationInternalMail.statements_.count(); ++i) {
        builtTexts.push_back(mb.nameMap.decode(mb.sameIterationInternalMail.statements_.decodeKey(i).originalId));
    }
    std::sort(builtTexts.begin(), builtTexts.end());
    std::vector<std::string> expected{ expectedAB, expectedBA };
    std::sort(expected.begin(), expected.end());
    ASSERT_EQ(builtTexts, expected);
}

// `buildWaitingInstances` Part B skips rescanning unchanged `admissionMapOrdis2`
// state when `waitingOrCaseStamp` matches, and invalidates immediately when
// a held rule, known statement, or demand changes.
TEST(demand_built_rules, waiting_or_case_demands_skips_unchanged_and_rechecks_on_mutation) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::Memory& mb = ea.body;
    const std::string rule = prepareOrBlock(ea, mb, { "a", "b", "c" }, false);
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    mb.recursionAuxyImplId = mb.ruleInterner.encode("(>[]hypothesis(h[1]))");
    const int64_t demand = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,b])"), std::string("main"));
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand, mb.recursionAuxyImplId,
        nullptr, 0, mb.ruleInterner, arena);

    // Invalid stamp never equals itself; first call records valid stamp with no rule held.
    gl::Memory::WaitingOrCaseStamp emptyStamp;
    ASSERT_FALSE(emptyStamp == emptyStamp);
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_TRUE(mb.waitingOrCaseStamp.valid);
    const gl::Memory::WaitingOrCaseStamp afterNoRule = mb.waitingOrCaseStamp;
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 0);

    // Calling again with identical inputs skips without re-emitting.
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.waitingOrCaseStamp.ordis2WriteEpoch, afterNoRule.ordis2WriteEpoch);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 0);

    // Holding the rule bumps expandedImplications.writeEpoch() and builds both instances.
    mb.expandedImplications.mint(gl::LbStatePairKey{
        mb.lbStateInterner.encode(rule), mb.lbStateInterner.encode("main") });
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 2);
    ASSERT_NE(mb.waitingOrCaseStamp.expandedWriteEpoch, afterNoRule.expandedWriteEpoch);
    const gl::Memory::WaitingOrCaseStamp afterHold = mb.waitingOrCaseStamp;

    // Adding a second demand bumps admissionMapOrdis2.writeEpoch() and builds both new instances.
    const int64_t demand2 = gl::mintTemplateKey(mb.templateInterner, mb.nameMap,
        std::string("(preorder[1,4,a,c])"), std::string("main"));
    gl::insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, demand2, mb.recursionAuxyImplId,
        nullptr, 0, mb.ruleInterner, arena);
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 4);
    ASSERT_NE(mb.waitingOrCaseStamp.ordis2WriteEpoch, afterHold.ordis2WriteEpoch);

    // Calling again without mutations skips cleanly (count stays 4, stamp unchanged).
    ea.rejectedSourceReplay.buildWaitingInstances(mb);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 4);

    // Remaining WaitingOrCaseStamp fields all invalidate the stamp on change.
    const gl::Memory::WaitingOrCaseStamp snap = mb.waitingOrCaseStamp;
    const gl::NameId kId = mb.nameMap.encode(sp("(in[d,1])"));
    mb.intKnownStatements.insert(gl::StatementKey{ kId, gl::NameMap::MAIN_ID },
        gl::StatementFlags{ true, false });
    ASSERT_FALSE(snap == (ea.rejectedSourceReplay.buildWaitingInstances(mb), mb.waitingOrCaseStamp));
    const gl::Memory::WaitingOrCaseStamp afterKnown = mb.waitingOrCaseStamp;
    mb.intToBeProved.mint(gl::StatementKey{ kId, gl::NameMap::MAIN_ID });
    ASSERT_FALSE(afterKnown == (ea.rejectedSourceReplay.buildWaitingInstances(mb), mb.waitingOrCaseStamp));
    const gl::Memory::WaitingOrCaseStamp afterGoal = mb.waitingOrCaseStamp;
    ++mb.lbMemory.statementLevelsMutEpoch;
    ASSERT_FALSE(afterGoal == (ea.rejectedSourceReplay.buildWaitingInstances(mb), mb.waitingOrCaseStamp));
    const gl::Memory::WaitingOrCaseStamp afterLevel = mb.waitingOrCaseStamp;
    mb.recursionAuxyImplId = mb.ruleInterner.encode("(>[]hypothesis(h[2]))");
    ASSERT_FALSE(afterLevel == (ea.rejectedSourceReplay.buildWaitingInstances(mb), mb.waitingOrCaseStamp));
    const gl::Memory::WaitingOrCaseStamp afterHyp = mb.waitingOrCaseStamp;
    mb.intEncodedStatements.push_back(gl::encodeExpression(sp("(in[a,1])"), sp("main"), mb.nameMap));
    ASSERT_FALSE(afterHyp == (ea.rejectedSourceReplay.buildWaitingInstances(mb), mb.waitingOrCaseStamp));
}

// Regression test for A-1: when a 3-disjunct OR refutation arrives at a child
// scope first (leaving 2 disjuncts unrefuted), the drain registers waits on
// the remaining unrefuted disjuncts' refuters. When the second refutation
// later arrives at a strict ancestor scope (where the child's refutation is
// invisible), Phase A wakes the child event and builds the trichotomy
// instances at the child scope.
TEST(demand_built_rules, three_disjunct_or_refutation_child_before_parent_wakes_and_builds) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const std::string less = ea.structuralCompiler.compileExpression("(&(preorder[1,4,9,10])!(=[9,10]))");
    const std::string greater = ea.structuralCompiler.compileExpression("(&(preorder[1,4,10,9])!(=[10,9]))");
    ea.supportingRuleCompiler.compileConjunctionRefutations();
    const std::string orCompact = ea.structuralCompiler.compileExpression(
        "!(&(&!" + less + "!(=[9,10]))!" + greater + ")");
    const std::string rule = typedOrRule(ea, orCompact);
    gl::Memory& mb = ea.body;
    mb.isActive = true;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId childId = mb.nameMap.encodePush(mainId, sp("child_scope"));
    const int level = 0;
    const auto knowAt = [&](const std::string& txt, gl::NameId sc) {
        const gl::NameId id = mb.nameMap.encode(gl::StrSpan(txt));
        mb.intKnownStatements.insert(gl::StatementKey{ id, sc }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, sc }, &level, 1);
        return gl::packStatementKey(id, sc);
    };
    knowAt(anchor, mainId);
    knowAt("(implication9[])", mainId);
    knowAt("(in[a,1])", childId);
    knowAt("(in[b,1])", mainId);
    mb.expandedImplications.mint(gl::LbStatePairKey{
        mb.lbStateInterner.encode(rule), mb.lbStateInterner.encode("main") });
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));

    // First refutation arrives at child scope: 2 disjuncts remain -> waits registered, nothing built.
    const int64_t neqBAChild = knowAt("!(=[b,a])", childId);
    mb.pendingDeferredOrEvents.push_back(neqBAChild);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 0);
    ASSERT_FALSE(mb.deferredOrWaiting.empty());

    // Second refutation arrives at ancestor (main): wakes child event (`9=b, 10=a`)
    // and builds `(or[1,4,b,a])` at `childId` (the deepest premise scope).
    const int64_t notPoABMain = knowAt("!(preorder[1,4,a,b])", mainId);
    mb.pendingDeferredOrEvents.push_back(notPoABMain);
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 1);
    const gl::IntMailStatementKey built = mb.sameIterationInternalMail.statements_.decodeKey(1);
    ASSERT_EQ(mb.nameMap.decode(built.validityId), mb.nameMap.decode(childId));

    // QuiescentPhase3Stamp also changes when DemandBuiltRuleRegistry grows.
    const gl::Memory::QuiescentPhase3Stamp beforeClear = ea.captureQuiescentPhase3Stamp(mb);
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    const gl::Memory::QuiescentPhase3Stamp afterClear = ea.captureQuiescentPhase3Stamp(mb);
    ASSERT_NE(beforeClear.globalRuleCount, afterClear.globalRuleCount);
    ASSERT_FALSE(beforeClear == afterClear);
}

// Positive equality refutation (`=[b,a]`) and negated disjunct (`!(=[9,10])`,
// `leafNeg == true`) refute the negated disjunct cleanly when two other
// disjuncts are already refuted.
TEST(demand_built_rules, three_disjunct_or_negated_disjunct_and_swapped_positive_eq) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const std::string orCompact = ea.structuralCompiler.compileExpression(
        "!(&(&!(preorder[1,4,9,10])!(=[9,10]))!(=[9,10]))");
    // Build a 3-disjunct OR with a negated disjunct `!(=[9,10])`:
    //   preorder(9,10) | !(9=10) | preorder(10,9)
    const std::string orWithNeg = ea.structuralCompiler.compileExpression(
        "!(&(&!(preorder[1,4,9,10])(=[9,10]))!(preorder[1,4,10,9]))");
    (void)orCompact;
    const std::string rule = typedOrRule(ea, orWithNeg);
    gl::Memory& mb = ea.body;
    mb.isActive = true;
    const std::string anchor = "(" + ea.anchorInfo.name + "[1,2,3,4,5,6])";
    mb.setExprKey(anchor);
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const int level = 0;
    const auto knowHere = [&](const std::string& txt) {
        const gl::NameId id = mb.nameMap.encode(gl::StrSpan(txt));
        mb.intKnownStatements.insert(gl::StatementKey{ id, mainId }, gl::StatementFlags{ true, false });
        mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, mainId }, &level, 1);
        return gl::packStatementKey(id, mainId);
    };
    knowHere(anchor);
    knowHere("(implication9[])");
    knowHere("(in[a,1])");
    knowHere("(in[b,1])");
    mb.expandedImplications.mint(gl::LbStatePairKey{
        mb.lbStateInterner.encode(rule), mb.lbStateInterner.encode("main") });
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));

    // Positive swapped equality `(=[b,a])` refutes negated disjunct `!(=[a,b])`; 2 remain -> skip.
    mb.pendingDeferredOrEvents.push_back(knowHere("(=[b,a])"));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 0);

    // Second refutation `!(preorder[1,4,a,b])` leaves 1 disjunct -> builds both orientations.
    mb.pendingDeferredOrEvents.push_back(knowHere("!(preorder[1,4,a,b])"));
    ea.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
    ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), 2);
}

TEST(rejected_source_cluster3b, env_scratch_set_chain_and_overlay_helpers) {
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& mb = ea.body;
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchArena& gen = gl::workerGenScratch();
    gl::ScratchScope strScope(strings);
    gl::ScratchScope genScope(gen);

    // copySpanToScratch & copyDecodedNameToScratch
    const gl::ArenaOffset beforeStr = strings.cursor();
    const std::string sampleText = "(in2[10,20,3])";
    const gl::NameId scopeId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("cluster3b_scope"));
    {
        gl::ScratchScope inner(strings);
        const gl::ScratchString emptyCopy = gl::copySpanToScratch(strings, gl::StrSpan());
        ASSERT_EQ(gl::StrSpan(emptyCopy).len, 0);
        const gl::ScratchString textCopy = gl::copySpanToScratch(strings, gl::StrSpan(sampleText));
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(textCopy), gl::StrSpan(sampleText)));
        const gl::ScratchString scopeCopy = gl::copyDecodedNameToScratch(mb.nameMap, scopeId, strings);
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(scopeCopy), sp("main_boundary_cluster3b_scope")));
    }
    ASSERT_EQ(strings.cursor(), beforeStr);

    // mintSetKeyIfAbsent & ensureReceiptLookupCurrent
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::PodKeyStore<int64_t>> seenKeys(&gen, &dirty);
    ASSERT_TRUE(gl::mintSetKeyIfAbsent(seenKeys, 42));
    ASSERT_FALSE(gl::mintSetKeyIfAbsent(seenKeys, 42));
    ASSERT_TRUE(gl::mintSetKeyIfAbsent(seenKeys, 99));
    const gl::NameId exprId = mb.nameMap.encode(gl::StrSpan(sampleText));
    const int64_t receiptKey = gl::Codec<gl::StatementKey>::encode(gl::StatementKey{ exprId, scopeId });
    mb.existenceReplays.upsert(receiptKey, 1);
    gl::tests::RejectedSourceMemoryFixture::ensureReceiptLookupCurrent(ea.rejectedSources, mb);
    int32_t receiptHits = 0;
    mb.lbMemory.existenceLookups.receipts.forEach(scopeId, [&](int64_t foundKey) {
        if (foundKey == receiptKey) ++receiptHits;
    });
    ASSERT_EQ(receiptHits, 1);

    // appendPagedChainNode
    struct ChainNode { int32_t value; int32_t next; };
    gl::PagedVector<ChainNode> chainNodes(&gen, &dirty);
    int32_t head = -1;
    int32_t tail = -1;
    gl::appendPagedChainNode(chainNodes, head, tail, ChainNode{ 10, -1 });
    ASSERT_EQ(head, 0);
    ASSERT_EQ(tail, 0);
    gl::appendPagedChainNode(chainNodes, head, tail, ChainNode{ 20, -1 });
    gl::appendPagedChainNode(chainNodes, head, tail, ChainNode{ 30, -1 });
    ASSERT_EQ(head, 0);
    ASSERT_EQ(tail, 2);
    std::vector<int32_t> orderValues;
    for (int32_t cur = head; cur != -1; cur = chainNodes[cur].next)
        orderValues.push_back(chainNodes[cur].value);
    ASSERT_EQ(orderValues, (std::vector<int32_t>{ 10, 20, 30 }));

    // GatedOrKnownIndex::extractSignedAtomArgs
    const std::string posAtom = "(in2[a,b,3])";
    const std::string negAtom = "!(in2[a,b,3])";
    bool isNegated = true;
    gl::StrSpan parsedBody;
    gl::StrSpan parsedArgs[gl::ExecutionParameters::MAX_ARITY];
    ASSERT_EQ(gl::GatedOrKnownIndex::extractSignedAtomArgs(
        gl::StrSpan(posAtom), isNegated, parsedBody, parsedArgs), 3);
    ASSERT_FALSE(isNegated);
    ASSERT_TRUE(gl::equalSpans(parsedBody, gl::StrSpan(posAtom)));
    ASSERT_EQ(gl::GatedOrKnownIndex::extractSignedAtomArgs(
        gl::StrSpan(negAtom), isNegated, parsedBody, parsedArgs), 3);
    ASSERT_TRUE(isNegated);
    ASSERT_TRUE(gl::equalSpans(parsedBody, gl::StrSpan(posAtom)));
    ASSERT_TRUE(gl::equalSpans(parsedArgs[1], sp("b")));

    // DeferredOrWaitOverlay: waitPairBytes, mintPremiseSlot, visitSlotWaits, sortUniqueSlotWaits
    const gl::DeferredOrWaitOverlay::WaitPairKey pairKey{ 7, 3, 2 };
    const gl::StrSpan pairSpan = gl::DeferredOrWaitOverlay::waitPairBytes(pairKey);
    ASSERT_EQ(pairSpan.len, 16);
    ASSERT_EQ(std::memcmp(pairSpan.ptr, &pairKey, sizeof(pairKey)), 0);

    const int64_t existingWaits[2] = { 100, 300 };
    const int32_t existingPremise = static_cast<int32_t>(mb.nameMap.encode(sp("(in[a,1])")));
    const int32_t emptyPremise = static_cast<int32_t>(mb.nameMap.encode(sp("(in[b,1])")));
    mb.deferredOrWaiting.assignSet(existingPremise, existingWaits, 2);
    gl::DeferredOrWaitOverlay overlay(gen);
    const int32_t existingRow = mb.deferredOrWaiting.lookup(existingPremise);
    ASSERT_NE(existingRow, 0);
    const int32_t slotA = overlay.mintPremiseSlot(existingPremise, existingRow);
    ASSERT_EQ(slotA, 0);
    ASSERT_EQ(overlay.touchedExistingCount, 1);
    const int32_t slotB = overlay.mintPremiseSlot(emptyPremise, 0);
    ASSERT_EQ(slotB, 1);
    ASSERT_EQ(overlay.touchedExistingCount, 1);

    gl::PagedVector<int64_t> rawScratch(&gen, &dirty);
    int64_t* sortedBuf = nullptr;
    ASSERT_EQ(overlay.sortUniqueSlotWaits(mb, overlay.slots[slotB], rawScratch, sortedBuf), 0);
    ASSERT_TRUE(sortedBuf == nullptr);
    ASSERT_TRUE(overlay.addWait(mb, existingPremise, 200));
    ASSERT_TRUE(overlay.addWait(mb, existingPremise, 50));
    ASSERT_FALSE(overlay.addWait(mb, existingPremise, 100));
    std::vector<int64_t> visitedWaits;
    overlay.visitSlotWaits(mb, overlay.slots[slotA], [&](int64_t waitKey) {
        visitedWaits.push_back(waitKey);
    });
    ASSERT_EQ(visitedWaits.size(), std::size_t(4));
    const int32_t uniqueCount = overlay.sortUniqueSlotWaits(mb, overlay.slots[slotA], rawScratch, sortedBuf);
    ASSERT_EQ(uniqueCount, 4);
    ASSERT_EQ((std::vector<int64_t>(sortedBuf, sortedBuf + uniqueCount)),
        (std::vector<int64_t>{ 50, 100, 200, 300 }));

    // Replaced-slot branch in visitSlotWaits and deduplication in sortUniqueSlotWaits.
    gl::PagedVector<int64_t> keptWaits(&gen, &dirty);
    keptWaits.push_back(400);
    keptWaits.push_back(200);
    keptWaits.push_back(400);
    overlay.replaceWaits(mb, existingPremise, keptWaits);
    ASSERT_TRUE(overlay.slots[slotA].replaced);
    ASSERT_TRUE(overlay.addWait(mb, existingPremise, 150));
    std::vector<int64_t> replacedVisited;
    overlay.visitSlotWaits(mb, overlay.slots[slotA], [&](int64_t waitKey) {
        replacedVisited.push_back(waitKey);
    });
    ASSERT_EQ(replacedVisited.size(), std::size_t(4));
    const int32_t replacedUniqueCount = overlay.sortUniqueSlotWaits(mb, overlay.slots[slotA], rawScratch, sortedBuf);
    ASSERT_EQ(replacedUniqueCount, 3);
    ASSERT_EQ((std::vector<int64_t>(sortedBuf, sortedBuf + replacedUniqueCount)),
        (std::vector<int64_t>{ 150, 200, 400 }));
    keptWaits.resetKeepingPages();
    overlay.replaceWaits(mb, existingPremise, keptWaits);
    ASSERT_EQ(overlay.sortUniqueSlotWaits(mb, overlay.slots[slotA], rawScratch, sortedBuf), 0);
    ASSERT_TRUE(sortedBuf == nullptr);
}

TEST(rejected_source_cluster3b, replay_refuter_event_scope_levels_and_gated_helpers) {
    using Fixture = gl::tests::RejectedSourceReplayFixture;
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    gl::tests::GatedOrCopyRegistryFixture::clear();
    gl::Memory& mb = ea.body;
    const PeanoAnchors anchors;
    mb.setExprKey("(" + ea.anchorInfo.name + "[1,2,3,4,5,6])");
    gl::ScratchArena& strings = gl::workerStringScratch();
    gl::ScratchArena& gen = gl::workerGenScratch();
    gl::ScratchScope strScope(strings);
    gl::ScratchScope genScope(gen);

    // Prepare a conjunction compact `andCompact` with conjunction refuters and a 3-disjunct OR rule.
    const std::string andCompact = ea.structuralCompiler.compileExpression("(&(preorder[1,4,9,10])!(=[9,10]))");
    ea.supportingRuleCompiler.compileConjunctionRefutations();
    const std::string orCompact = ea.structuralCompiler.compileExpression(
        "!(&(&!" + andCompact + "!(=[9,10]))!(preorder[1,4,10,9]))");
    ea.definitions.syncStaticImage();
    const gl::StrSpan andCore = gl::extractExpressionSpan(gl::StrSpan(andCompact));
    const gl::StaticLogicalEntity* andEntity = ea.definitions.staticImage().compiledEntity(andCore);
    ASSERT_TRUE(andEntity != nullptr && andEntity->category == gl::EntityCategory::And
        && andEntity->conjunctionRefutationsPrepared);

    const std::string andLeaf = "(" + std::string(andCore.ptr, static_cast<std::size_t>(andCore.len)) + "[1,4,a,b])";
    std::vector<std::string> refuters;
    ASSERT_FALSE(Fixture::forEachConjunctionRefuter(*andEntity, gl::StrSpan(andLeaf), [&](gl::StrSpan refuter) {
        refuters.emplace_back(refuter.ptr, static_cast<std::size_t>(refuter.len));
        return false;
    }));
    ASSERT_FALSE(refuters.empty());
    ASSERT_TRUE(Fixture::forEachConjunctionRefuter(*andEntity, gl::StrSpan(andLeaf), [&](gl::StrSpan) {
        return true;
    }));
    int32_t badBindCalls = 0;
    ASSERT_FALSE(Fixture::forEachConjunctionRefuter(*andEntity, sp("(dummy[only_one])"), [&](gl::StrSpan) {
        ++badBindCalls;
        return true;
    }));
    ASSERT_EQ(badBindCalls, 0);

    // parseCaseDemandLeaf & disjunctLeafRefutedOnChain
    gl::DemandBuiltRule orRule;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(typedOrRule(ea, orCompact)), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, orRule));
    const std::string valA = "a";
    const std::string valB = "b";
    gl::StrSpan boundValues[gl::kDemandBuiltBoundCap];
    for (int32_t q = 0; q < orRule.boundCount; ++q)
        boundValues[q] = orRule.sliceSpan(orRule.bound[q]);
    boundValues[orRule.boundIndex(sp("9"))] = gl::StrSpan(valA);
    boundValues[orRule.boundIndex(sp("10"))] = gl::StrSpan(valB);
    int32_t andTrigger = -1;
    for (int32_t t = 0; t < orRule.triggerCount; ++t) {
        if (orRule.triggerKinds[t] == gl::DemandBuiltTrigger::CaseDemand
            && gl::equalSpans(gl::extractExpressionSpan(orRule.triggerSpan(t)), andCore)) {
            andTrigger = t;
            break;
        }
    }
    ASSERT_GE(andTrigger, 0);
    char leafBuf[gl::kDemandBuiltTextCap];
    char compBuf[gl::kDemandBuiltTextCap + 1];
    gl::StrSpan leafSpan, leafCore, directComp;
    bool leafNeg = false;
    Fixture::parseCaseDemandLeaf(orRule, andTrigger, boundValues, leafBuf, compBuf,
        leafSpan, leafNeg, leafCore, directComp);
    ASSERT_FALSE(leafNeg);
    ASSERT_TRUE(gl::equalSpans(leafSpan, gl::StrSpan(andLeaf)));
    ASSERT_TRUE(gl::equalSpans(leafCore, andCore));
    ASSERT_EQ(directComp.ptr[0], '!');

    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId hypoId = mb.nameMap.encodePush(mainId, sp("x_hypo_1"));
    const gl::NameId childId = mb.nameMap.encodePush(mainId, sp("child3b"));
    const gl::NameId filteredId = mb.nameMap.encodePush(mainId, sp("filt3b"));
    const gl::NameId wipedId = mb.nameMap.encodePush(mainId, sp("wipe3b"));
    const gl::NameId frozenId = mb.nameMap.encodePush(mainId, sp("froz3b"));
    mb.intValidityNamesToFilter.mint(filteredId);
    mb.pendingWipeScopes.mint(wipedId);
    mb.frozenOrBranches.mint(frozenId);

    const int32_t ancN = mb.nameMap.ancLen(childId);
    const gl::StaticLogicalEntity* outAnd = nullptr;

    // Negated trigger and positive non-And unrefuted paths before inserting refuters into mb.
    const std::string orWithNeg = ea.structuralCompiler.compileExpression(
        "!(&(&!(preorder[1,4,9,10])(=[9,10]))!(preorder[1,4,10,9]))");
    gl::DemandBuiltRule negOrRule;
    ASSERT_TRUE(gl::analyzeDemandBuiltRule(gl::StrSpan(typedOrRule(ea, orWithNeg)), sp("(implication9[])"),
        ea.definitions, gl::StrSpan(ea.anchorInfo.name), anchors.spans, 6, negOrRule));
    gl::StrSpan negBoundValues[gl::kDemandBuiltBoundCap];
    for (int32_t q = 0; q < negOrRule.boundCount; ++q)
        negBoundValues[q] = negOrRule.sliceSpan(negOrRule.bound[q]);
    negBoundValues[negOrRule.boundIndex(sp("9"))] = gl::StrSpan(valA);
    negBoundValues[negOrRule.boundIndex(sp("10"))] = gl::StrSpan(valB);
    int32_t negTrigger = -1;
    int32_t posPreorderTrigger = -1;
    for (int32_t t = 0; t < negOrRule.triggerCount; ++t) {
        if (negOrRule.triggerKinds[t] != gl::DemandBuiltTrigger::CaseDemand) continue;
        const gl::StrSpan trigSpan = negOrRule.triggerSpan(t);
        if (trigSpan.len > 0 && trigSpan.ptr[0] == '!') negTrigger = t;
        else if (posPreorderTrigger < 0) posPreorderTrigger = t;
    }
    ASSERT_GE(negTrigger, 0);
    ASSERT_GE(posPreorderTrigger, 0);
    char negLeafBuf[gl::kDemandBuiltTextCap];
    char negCompBuf[gl::kDemandBuiltTextCap + 1];
    gl::StrSpan negLeafSpan, negLeafCore, negDirectComp;
    bool isNegLeaf = false;
    Fixture::parseCaseDemandLeaf(negOrRule, negTrigger, negBoundValues, negLeafBuf, negCompBuf,
        negLeafSpan, isNegLeaf, negLeafCore, negDirectComp);
    ASSERT_TRUE(isNegLeaf);
    ASSERT_TRUE(gl::equalSpans(negDirectComp, sp("(=[a,b])")));
    outAnd = andEntity;
    ASSERT_FALSE(Fixture::disjunctLeafRefutedOnChain(
        mb, childId, ancN, negLeafSpan, isNegLeaf, negLeafCore, negDirectComp, ea.definitions, outAnd));
    ASSERT_TRUE(outAnd == nullptr);
    Fixture::parseCaseDemandLeaf(negOrRule, posPreorderTrigger, negBoundValues, negLeafBuf, negCompBuf,
        negLeafSpan, isNegLeaf, negLeafCore, negDirectComp);
    ASSERT_FALSE(isNegLeaf);
    outAnd = andEntity;
    ASSERT_FALSE(Fixture::disjunctLeafRefutedOnChain(
        mb, childId, ancN, negLeafSpan, isNegLeaf, negLeafCore, negDirectComp, ea.definitions, outAnd));
    ASSERT_TRUE(outAnd == nullptr);
    outAnd = nullptr;

    ASSERT_FALSE(Fixture::disjunctLeafRefutedOnChain(
        mb, childId, ancN, leafSpan, leafNeg, leafCore, directComp, ea.definitions, outAnd));
    ASSERT_TRUE(outAnd == andEntity);
    // Knowing a conjunction refuter refutes the prepared `and` disjunct.
    const gl::NameId refId = mb.nameMap.encode(gl::StrSpan(refuters[0]));
    mb.intKnownStatements.insert(gl::StatementKey{ refId, mainId }, gl::StatementFlags{ true, false });
    outAnd = nullptr;
    ASSERT_TRUE(Fixture::disjunctLeafRefutedOnChain(
        mb, childId, ancN, leafSpan, leafNeg, leafCore, directComp, ea.definitions, outAnd));
    ASSERT_TRUE(outAnd == andEntity);
    // Knowing direct complement returns true immediately with outAnd == nullptr.
    const gl::NameId compId = mb.nameMap.encode(directComp);
    mb.intKnownStatements.insert(gl::StatementKey{ compId, mainId }, gl::StatementFlags{ true, false });
    outAnd = nullptr;
    ASSERT_TRUE(Fixture::disjunctLeafRefutedOnChain(
        mb, childId, ancN, leafSpan, leafNeg, leafCore, directComp, ea.definitions, outAnd));
    ASSERT_TRUE(outAnd == nullptr);

    // upsertInt64ToInt32
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ColdHashMap<gl::PodKeyStore<int64_t>, int32_t> intMap(&gen, &dirty);
    Fixture::upsertInt64ToInt32(intMap, 1001, 11);
    ASSERT_EQ(*intMap.find(1001), 11);
    Fixture::upsertInt64ToInt32(intMap, 1001, 22);
    ASSERT_EQ(*intMap.find(1001), 22);

    // scopeClosedOrIgnoredOrHypo & classifyDeferredOrEvent
    ASSERT_FALSE(Fixture::scopeClosedOrIgnoredOrHypo(mb, mainId));
    ASSERT_FALSE(Fixture::scopeClosedOrIgnoredOrHypo(mb, childId));
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, hypoId));
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, filteredId));
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, wipedId));
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, frozenId));
    // Strict-ancestor inheritance, restricted scope, and phase3IgnoresScope.
    const gl::NameId hypoChildId = mb.nameMap.encodePush(hypoId, sp("sub"));
    const gl::NameId filteredChildId = mb.nameMap.encodePush(filteredId, sp("sub"));
    const gl::NameId wipedChildId = mb.nameMap.encodePush(wipedId, sp("sub"));
    const gl::NameId frozenChildId = mb.nameMap.encodePush(frozenId, sp("sub"));
    const gl::NameId restrictedId = mb.nameMap.encodePush(mainId, sp("is_useful"));
    const gl::NameId restrictedChildId = mb.nameMap.encodePush(restrictedId, sp("sub"));
    const gl::NameId ignoredId = mb.nameMap.encodePush(mainId, sp("ignored3b"));
    const gl::NameId ignoredChildId = mb.nameMap.encodePush(ignoredId, sp("sub"));
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, hypoChildId));
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, filteredChildId));
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, wipedChildId));
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, frozenChildId));
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, restrictedId));
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, restrictedChildId));
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&gen, &dirty);
    ignoredRoots.mint(ignoredId);
    mb.phase3IgnoredOrRoots = &ignoredRoots;
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, ignoredId));
    ASSERT_TRUE(Fixture::scopeClosedOrIgnoredOrHypo(mb, ignoredChildId));
    mb.phase3IgnoredOrRoots = nullptr;

    const gl::NameId pId = mb.nameMap.encode(sp("(in[c,1])"));
    const int64_t pMainKey = gl::packStatementKey(pId, mainId);
    const int64_t pChildKey = gl::packStatementKey(pId, childId);
    const int64_t pHypoKey = gl::packStatementKey(pId, hypoId);
    ASSERT_FALSE(Fixture::classifyDeferredOrEvent(mb, pMainKey, pId, mainId).any());
    mb.intToBeProved.assignSet(pMainKey, nullptr, 0);
    ASSERT_TRUE(Fixture::classifyDeferredOrEvent(mb, pMainKey, pId, mainId).goal);
    ASSERT_TRUE(Fixture::classifyDeferredOrEvent(mb, pChildKey, pId, childId).goal);
    ASSERT_FALSE(Fixture::classifyDeferredOrEvent(mb, pHypoKey, pId, hypoId).goal);
    mb.intKnownStatements.insert(gl::StatementKey{ pId, childId }, gl::StatementFlags{ true, false });
    mb.equalityIntroductionRequests.mint(pChildKey);
    mb.negatedContrapositiveRequests.mint(pChildKey);
    const auto fullState = Fixture::classifyDeferredOrEvent(mb, pChildKey, pId, childId);
    ASSERT_TRUE(fullState.known && fullState.goal && fullState.requested && fullState.contraRequested);

    // collectScopeAndAncestors
    gl::StrSpan scopes[gl::ExecutionParameters::MAX_SCOPE_DEPTH + 1];
    const std::string childName = mb.nameMap.decode(childId);
    const int32_t scopeCount = Fixture::collectScopeAndAncestors(mb, gl::StrSpan(childName), scopes, strings);
    ASSERT_EQ(scopeCount, 2);
    ASSERT_TRUE(gl::equalSpans(scopes[0], gl::StrSpan(childName)));
    ASSERT_TRUE(gl::equalSpans(scopes[1], sp("main")));
    ASSERT_EQ(Fixture::collectScopeAndAncestors(mb, sp("main"), scopes, strings), 1);
    ASSERT_TRUE(gl::equalSpans(scopes[0], sp("main")));

    // recordLocalDemandBuiltLevels (EqualityIntroduction strips -1, ignores wrong kind, records real levels)
    const IntroductionOr intro = equalityIntroductions(ea);
    ASSERT_FALSE(intro.equality.empty());
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(
        mb, gl::StrSpan(intro.equality), sp("(implication9[])")));
    const int32_t introTextId = mb.lbStateInterner.encode(gl::StrSpan(intro.equality));
    const int32_t mainStateId = mb.lbStateInterner.encode(sp("main"));
    mb.expandedImplications.mint(gl::LbStatePairKey{ introTextId, mainStateId });
    const int nonDerived[1] = { -1 };
    const int realLevels[2] = { 1, 3 };
    Fixture::recordLocalDemandBuiltLevels(
        mb, gl::StrSpan(intro.equality), sp("main"), nonDerived, 1, gl::DemandBuiltKind::NegatedContrapositive);
    ASSERT_EQ(mb.negatedContrapositiveLevels.lookup(gl::packInt32Pair(introTextId, mainStateId)), 0);
    Fixture::recordLocalDemandBuiltLevels(
        mb, gl::StrSpan(intro.equality), sp("main"), nonDerived, 1, gl::DemandBuiltKind::EqualityIntroduction);
    const int32_t introRun = mb.equalityIntroductionLevels.lookup(gl::packInt32Pair(introTextId, mainStateId));
    ASSERT_NE(introRun, 0);
    ASSERT_EQ(mb.equalityIntroductionLevels.runLen(introRun), 0);
    Fixture::recordLocalDemandBuiltLevels(
        mb, gl::StrSpan(intro.equality), sp("main"), realLevels, 2, gl::DemandBuiltKind::EqualityIntroduction);
    const int32_t introRun2 = mb.equalityIntroductionLevels.lookup(gl::packInt32Pair(introTextId, mainStateId));
    ASSERT_EQ(mb.equalityIntroductionLevels.runLen(introRun2), 2);
    ASSERT_EQ(mb.equalityIntroductionLevels.valueAt(introRun2, 1), 3);

    // Positive NegatedContrapositive path of recordLocalDemandBuiltLevels.
    const std::string fxyRule = "(>[1]!(in[1,u_10])(>[2](in[2,u_1])!(in2[1,2,u_11])))";
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(
        mb, gl::StrSpan(fxyRule), sp("(implication9[])")));
    const int32_t fxyRuleIndex = gl::DemandBuiltRuleRegistry::instance().findIndex(gl::StrSpan(fxyRule));
    ASSERT_GE(fxyRuleIndex, 0);
    const int32_t fxyTextId = mb.lbStateInterner.encode(gl::StrSpan(fxyRule));
    mb.expandedImplications.mint(gl::LbStatePairKey{ fxyTextId, mainStateId });
    Fixture::recordLocalDemandBuiltLevels(
        mb, gl::StrSpan(fxyRule), sp("main"), nonDerived, 1, gl::DemandBuiltKind::EqualityIntroduction);
    ASSERT_EQ(mb.equalityIntroductionLevels.lookup(gl::packInt32Pair(fxyTextId, mainStateId)), 0);
    Fixture::recordLocalDemandBuiltLevels(
        mb, gl::StrSpan(fxyRule), sp("main"), nonDerived, 1, gl::DemandBuiltKind::NegatedContrapositive);
    const int32_t contraRun = mb.negatedContrapositiveLevels.lookup(gl::packInt32Pair(fxyTextId, mainStateId));
    ASSERT_NE(contraRun, 0);
    ASSERT_EQ(mb.negatedContrapositiveLevels.runLen(contraRun), 0);
    ASSERT_NE(mb.heldNegatedContrapositiveRules.lookup(fxyRuleIndex), 0);
    Fixture::recordLocalDemandBuiltLevels(
        mb, gl::StrSpan(fxyRule), sp("main"), realLevels, 2, gl::DemandBuiltKind::NegatedContrapositive);
    const int32_t contraRun2 = mb.negatedContrapositiveLevels.lookup(gl::packInt32Pair(fxyTextId, mainStateId));
    ASSERT_EQ(mb.negatedContrapositiveLevels.runLen(contraRun2), 2);
    ASSERT_EQ(mb.negatedContrapositiveLevels.valueAt(contraRun2, 1), 3);

    // collectSortedHeldGatedRules (empty when none held; sorted when multiple held)
    int32_t heldGatedCount = 99;
    ASSERT_TRUE(Fixture::collectSortedHeldGatedRules(mb, gen, heldGatedCount) == nullptr);
    ASSERT_EQ(heldGatedCount, 0);
    gl::GatedOrCopyRegistry& gatedRegistry = gl::GatedOrCopyRegistry::instance();
    gl::DemandBuiltRule gRuleB = orRule;
    gl::DemandBuiltRule gRuleA = orRule;
    gl::DemandBuiltRule gRuleC = orRule;
    const std::string gTextB = std::string(orRule.text, static_cast<std::size_t>(orRule.textLength)) + "#B";
    const std::string gTextA = std::string(orRule.text, static_cast<std::size_t>(orRule.textLength)) + "#A";
    const std::string gTextC = std::string(orRule.text, static_cast<std::size_t>(orRule.textLength)) + "#C";
    std::memcpy(gRuleB.text, gTextB.data(), gTextB.size());
    gRuleB.textLength = static_cast<int32_t>(gTextB.size());
    std::memcpy(gRuleA.text, gTextA.data(), gTextA.size());
    gRuleA.textLength = static_cast<int32_t>(gTextA.size());
    std::memcpy(gRuleC.text, gTextC.data(), gTextC.size());
    gRuleC.textLength = static_cast<int32_t>(gTextC.size());
    ASSERT_TRUE(gatedRegistry.addRule(gRuleB));
    ASSERT_TRUE(gatedRegistry.addRule(gRuleA));
    ASSERT_TRUE(gatedRegistry.addRule(gRuleC));
    mb.lbStateInterner.encode(gl::StrSpan(gTextB));
    mb.lbStateInterner.encode(gl::StrSpan(gTextA));
    const int32_t* sortedGated = Fixture::collectSortedHeldGatedRules(mb, gen, heldGatedCount);
    ASSERT_EQ(heldGatedCount, 2);
    ASSERT_TRUE(sortedGated != nullptr);
    ASSERT_TRUE(gl::equalSpans(gatedRegistry.ruleAt(sortedGated[0]).textSpan(), gl::StrSpan(gTextA)));
    ASSERT_TRUE(gl::equalSpans(gatedRegistry.ruleAt(sortedGated[1]).textSpan(), gl::StrSpan(gTextB)));
    gl::tests::GatedOrCopyRegistryFixture::clear();
}

TEST(demand_built_rules, cluster6c_atom_entity_trigger_and_frame_helpers) {
    gl::tests::ProverFixture ea("Peano");
    const RegistryGuard guard;
    const IntroductionOr intro = equalityIntroductions(ea);
    ASSERT_FALSE(intro.equality.empty());

    // 1. `hasDemandBuiltTriggers` and `isPositiveFlatAtom`.
    ASSERT_TRUE(gl::hasDemandBuiltTriggers(gl::DemandBuiltKind::OrHead));
    ASSERT_TRUE(gl::hasDemandBuiltTriggers(gl::DemandBuiltKind::EqualityIntroduction));
    ASSERT_TRUE(gl::hasDemandBuiltTriggers(gl::DemandBuiltKind::NegatedContrapositive));
    ASSERT_FALSE(gl::hasDemandBuiltTriggers(gl::DemandBuiltKind::OperatorWitness));
    ASSERT_FALSE(gl::hasDemandBuiltTriggers(gl::DemandBuiltKind::DefinedWitness));

    ASSERT_TRUE(gl::isPositiveFlatAtom(sp("(p[a])")));
    ASSERT_FALSE(gl::isPositiveFlatAtom(sp("!(p[a])")));
    ASSERT_FALSE(gl::isPositiveFlatAtom(sp("()")));
    ASSERT_FALSE(gl::isPositiveFlatAtom(sp("")));

    // 2. `ParsedImplicationChain::parseChecked`, `lookupCompiledEntity`, `lookupCompiledEntityOfCategory`,
    //    `matchDemandBuiltTrigger`, and `DemandBuiltEntityFrame` / `pushDemandBuiltEntityFrame`.
    gl::ParsedImplicationChain<gl::kDemandBuiltPremiseCap, gl::kDemandBuiltBoundCap> chain;
    ASSERT_TRUE(chain.parseChecked(gl::StrSpan(intro.equality)));
    ASSERT_GE(chain.premiseCount, 1);
    const gl::StrSpan headSpan = chain.head;
    const gl::StaticLogicalEntity* orEntity = gl::lookupCompiledEntity(ea.definitions, headSpan);
    ASSERT_TRUE(orEntity != nullptr);
    ASSERT_TRUE(gl::lookupCompiledEntityOfCategory(ea.definitions, headSpan, gl::EntityCategory::Or) == orEntity);
    ASSERT_TRUE(gl::lookupCompiledEntityOfCategory(ea.definitions, headSpan, gl::EntityCategory::And) == nullptr);
    ASSERT_TRUE(gl::lookupCompiledEntity(ea.definitions, sp("!(or1[a,b])")) == nullptr);
    ASSERT_TRUE(gl::lookupCompiledEntity(ea.definitions, sp("(unknownPred6c[a])")) == nullptr);

    // Bound-variable overflow returns false without asserting.
    ASSERT_FALSE(chain.parseChecked(
        sp("(>[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17](p[1])(q[1]))")));

    gl::DemandBuiltRule introRule;
    ASSERT_TRUE(gl::analyzeEqualityIntroductionRule(
        gl::StrSpan(intro.equality), sp("(implication9[])"), ea.definitions, introRule));
    const gl::StrSpan goalTrigger = introRule.triggerSpan(0);
    const gl::StrSpan negTrigger = introRule.triggerSpan(1);
    ASSERT_TRUE(gl::matchDemandBuiltTrigger(introRule, gl::DemandBuiltTrigger::Goal, goalTrigger));
    ASSERT_TRUE(gl::matchDemandBuiltTrigger(introRule, gl::DemandBuiltTrigger::Negation, negTrigger));
    ASSERT_FALSE(gl::matchDemandBuiltTrigger(introRule, gl::DemandBuiltTrigger::Goal, negTrigger));
    ASSERT_FALSE(gl::matchDemandBuiltTrigger(introRule, gl::DemandBuiltTrigger::Refutation, goalTrigger));

    gl::DemandBuiltEntityFrame frames[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    int32_t stackTop = -1;
    gl::pushDemandBuiltEntityFrame(frames, stackTop, *orEntity, headSpan);
    ASSERT_EQ(stackTop, 0);
    ASSERT_EQ(frames[0].entity, orEntity);
    ASSERT_TRUE(frames[0].parameterCount > 0);
    ASSERT_EQ(frames[0].elementIndex, 0);
    ASSERT_EQ(frames[0].elementCount, orEntity->elements.size());
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(frames[0].text, headSpan.len), headSpan));

    // 3. `validateFlatBracketAtom` exact parameterization matrix.
    ASSERT_TRUE(gl::validateFlatBracketAtom(sp("(a[])"), true, false, true));
    ASSERT_TRUE(gl::validateFlatBracketAtom(sp("(a[])"), false, true, false));
    ASSERT_FALSE(gl::validateFlatBracketAtom(sp("([a])"), true, false, true));
    ASSERT_FALSE(gl::validateFlatBracketAtom(sp("([a])"), false, true, false));
    ASSERT_FALSE(gl::validateFlatBracketAtom(sp("(a[1][2])"), true, false, true));
    ASSERT_FALSE(gl::validateFlatBracketAtom(sp("(a[1][2])"), false, true, false));
    ASSERT_TRUE(gl::validateFlatBracketAtom(sp("!(a[1])"), true, false, true));
    ASSERT_FALSE(gl::validateFlatBracketAtom(sp("!(a[1])"), false, true, false));
    ASSERT_TRUE(gl::validateFlatBracketAtom(sp("(>[1])"), true, false, true));
    ASSERT_FALSE(gl::validateFlatBracketAtom(sp("(>[1])"), false, true, false));
    ASSERT_FALSE(gl::validateFlatBracketAtom(sp("(!a[1])"), true, false, true));
    ASSERT_TRUE(gl::validateFlatBracketAtom(sp("(!a[1])"), false, true, false));

    // 4. `copyFixedText` non-empty and empty span with null source pointer.
    char buf[16]{};
    int32_t len = -1;
    gl::copyFixedText(buf, len, sp("hello6c"), static_cast<int32_t>(sizeof(buf)));
    ASSERT_EQ(len, 7);
    ASSERT_TRUE(gl::equalSpans(gl::StrSpan(buf, len), sp("hello6c")));
    gl::copyFixedText(buf, len, gl::StrSpan(nullptr, 0), static_cast<int32_t>(sizeof(buf)));
    ASSERT_EQ(len, 0);

    // 5. `isDemandBuiltRuleVisibleInBurst` unrestricted, pre-burst, unminted, and minted paths.
    ASSERT_TRUE(gl::isDemandBuiltRuleVisibleInBurst(5, introRule, -1, ea.body));
    ASSERT_TRUE(gl::isDemandBuiltRuleVisibleInBurst(2, introRule, 3, ea.body));
    ASSERT_FALSE(gl::isDemandBuiltRuleVisibleInBurst(3, introRule, 3, ea.body));
    ea.body.lbStateInterner.encode(introRule.textSpan());
    ASSERT_TRUE(gl::isDemandBuiltRuleVisibleInBurst(3, introRule, 3, ea.body));
}
