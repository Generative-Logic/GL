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
#include "../prover.hpp"
#include "../logical_block/statement_arrivals.hpp"
#include "../logical_block/or_introduction_rules.hpp"
#include "rejected_source_replay_fixture.hpp"

#include <algorithm>
#include <unordered_map>
#include <cstring>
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
    const std::string prefix = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10](preorder[1,4,10,9])";
    const std::string factRule = prefix + orCompact + "))";
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltTextCap];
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
    const std::string factRule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10](preorder[1,4,10,9])" + orCompact + "))";
    ASSERT_TRUE(ea.rejectedSourceReplay.gatesOrHeadedRule(gl::StrSpan(factRule)));
    // Typings alone stay eager; so does a rule without the anchor premise.
    ASSERT_FALSE(ea.rejectedSourceReplay.gatesOrHeadedRule(gl::StrSpan(typedOrRule(ea, orCompact))));
    ASSERT_FALSE(ea.rejectedSourceReplay.gatesOrHeadedRule(
        gl::StrSpan("(>[9,10](preorder[1,4,10,9])" + orCompact + ")")));
    const gl::GatedOrCopyRegistry& registry = gl::GatedOrCopyRegistry::instance();
    ASSERT_FALSE(registry.hasCopies());
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltTextCap];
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

TEST(demand_built_rules, an_and_disjunct_adds_the_refuters_of_its_conjuncts) {
    gl::tests::ProverFixture ea("Peano");
    const PeanoAnchors anchors;
    const std::string less = ea.structuralCompiler.compileExpression("(&(preorder[1,4,9,10])!(=[9,10]))");
    const std::string greater = ea.structuralCompiler.compileExpression("(&(preorder[1,4,10,9])!(=[10,9]))");
    ea.supportingRuleCompiler.compileConjunctionRefutations();
    const std::string orCompact = ea.structuralCompiler.compileExpression(
        "!(&(&!" + less + "!(=[9,10]))!" + greater + ")");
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
    // One typed variable: a single-variable typed OR rule stays eager.
    const std::string singleOr = ea.structuralCompiler.compileExpression("!(&!(=[9,2])!(preorder[1,4,2,9]))");
    ASSERT_FALSE(accepts("(>[1,2,3,4,5,6]" + anchor + "(>[9](in[9,1])" + singleOr + "))"));
    // A disjunct that does not name every typed variable.
    const std::string partialOr = ea.structuralCompiler.compileExpression("!(&!(=[9,2])!(preorder[1,4,9,10]))");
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
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(instance)));
    ASSERT_TRUE(ea.rejectedSourceReplay.deferDemandBuiltRule(mb, gl::StrSpan(rule), sp("(implication9[])")));
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(instance)));
    const std::string core = instance.substr(0, instance.find('['));
    const std::string uForm = core + "[u_1,u_4,a,b])";
    const std::string otherAnchor = core + "[2,4,a,b])";
    const std::string otherArity = core + "[1,4,a])";
    const std::string negated = "!" + instance;
    ASSERT_TRUE(registry.isFreeDisjunction(gl::StrSpan(uForm)));
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(otherAnchor)));
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(otherArity)));
    ASSERT_FALSE(registry.isFreeDisjunction(gl::StrSpan(negated)));
    ASSERT_FALSE(registry.isFreeDisjunction(sp("(preorder[1,4,a,b])")));
}

// A case demand builds a free disjunction only when the induction hypothesis
// files it; another rule's demand builds nothing
// (D-727).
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
    return ea.structuralCompiler.compileExpression("!(>[r](in[r,1])!(remainder[1,4,5,9,10,r]))");
}

/// "Some z in N is 9 combined with 10 by the operator @p op".
std::string operatorHead(gl::tests::ProverFixture& ea, const char* op) {
    return ea.structuralCompiler.compileExpression(std::string("!(>[z](in[z,1])!(in3[9,10,z,") + op + "]))");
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
    char copies[gl::kDemandBuiltBoundCap][gl::kDemandBuiltTextCap];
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

TEST(demand_built_rules, a_copy_is_installed_as_written_without_multiplied_copies) {
    // Where multiplication is on (the incubator batches, the counterexample
    // filter), the default install would multiply each copy: 6 and the fixed
    // n both stand at preorder's (1)-typed slots. Installed as written, each
    // copy is its own only copy.
    int32_t multiplied = 0;
    for (const bool multiply : { true, false }) {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.allow_multiplication = true;
        const FtaAnchor anchor(ea);
        int32_t originals = 0;
        for (const std::string& copy : { divisionCopy(ea, anchor, "u_10", "11"),
                                         divisionCopy(ea, anchor, "9", "u_10") }) {
            gl::Memory memory;
            gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
            gl::ScratchScope scope(arena);
            gl::StrSpan remKeyRun[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            int32_t remKeyRunN = 0;
            gl::StrSpan chainRun[gl::ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t chainRunN = 0;
            gl::StrSpan headSpan;
            ea.hashRuleInstaller.decomposeImplicationForInstall(gl::StrSpan(copy), arena,
                chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN);
            const int levels[1] = { 0 };
            ea.hashRuleInstaller.addToHashMemory(chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN,
                memory, gl::JoinRuleStore::kPoolAll, levels, 1, gl::StrSpan(copy),
                ea.parameters.maxIterationNumberVariable, ea.parameters.standardMaxSecondaryNumber, false,
                ea.parameters.minNumOperatorsKey, gl::StrSpan("implication", 11), true, gl::StrSpan(copy),
                sp("main"), gl::RuleIndexOp{}, false, false, multiply);
            ASSERT_TRUE(memory.ruleInterner.lookup(gl::StrSpan(copy)) != 0);
            if (!multiply) ASSERT_EQ(memory.overallHashMemory.originals.count(), 1);
            originals += memory.overallHashMemory.originals.count();
        }
        if (multiply) multiplied = originals;
        else ASSERT_EQ(originals, 2);
    }
    ASSERT_TRUE(multiplied > 2);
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
    return ea.structuralCompiler.compileExpression("!(>[10](preorder[1,4,9,10])!(preorder[1,4,10,9]))");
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
    ASSERT_FALSE(analyzeRule(ea, singleTypedRule(ea,
        ea.structuralCompiler.compileExpression("!(>[10](preorder[1,4,9,10])!(in[10,1]))")), parsed));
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
    mb.overallHashMemory.admissionStatusMap.upsert(demand, uint8_t(0));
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
    mb.overallHashMemory.admissionStatusMap.upsert(demand, uint8_t(0));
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
    const std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10,11](in3[9,10,11,4])" + orCompact + "))";
    for (const std::string& text : { anchor, std::string("(implication9[])"), std::string("(in3[a,b,c,4])") })
        knowAtMain(mb, text);
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltTextCap];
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
    const std::string rule = "(>[1,2,3,4,5,6](" + ea.anchorInfo.name
        + "[1,2,3,4,5,6])(>[9,10,11](in3[9,10,11,4])" + orCompact + "))";
    for (const std::string& text : { anchor, std::string("(implication9[])"), std::string("(in3[a,b,c,4])") })
        knowAtMain(mb, text);
    mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(rule),
                                                     mb.lbStateInterner.encode("main") });
    char copies[gl::kGatedOrDisjunctCap][gl::kDemandBuiltTextCap];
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
    std::vector<std::string> conjectures{ conjecture };
    std::unordered_map<std::string, std::string> mapping;
    engine.proofGridBuilder.prepareBatch(conjectures, mapping, engine.orTheoremBuilder,
        engine.globalDependencies, engine.blockMailProcessor, engine.dormantLogicBlocksAtGridBuild,
        engine.rollingMailHistoryEnabled);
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
