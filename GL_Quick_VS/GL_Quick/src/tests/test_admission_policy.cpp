/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "test_harness.hpp"
#include "compiled_definition_fixture.hpp"
#include "../logical_block/admission_marker_builder.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../memory.hpp"
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

TEST(admission_policy, reads_classic_thresholds_without_prover_state) {
    gl::CompiledDefinitionRegistry definitions;
    gl::ProverParameters parameters;
    parameters.minLenLongKey = 2;
    gl::AdmissionPolicy policy(definitions, parameters);
    const std::vector<std::string> fixed{"(p[u_1])", "(q[a])"};
    const std::vector<std::string> ordinary{"(p[a])", "(q[b])"};
    const std::vector<std::string> anchored{"(AnchorFixture[a])", "(p[u_1])"};
    const std::vector<std::string> shortKey{"(p[u_1])"};
    const gl::StrSpan fixedSpans[]{gl::StrSpan(fixed[0]), gl::StrSpan(fixed[1])};
    const gl::StrSpan ordinarySpans[]{gl::StrSpan(ordinary[0]), gl::StrSpan(ordinary[1])};
    const gl::StrSpan anchoredSpans[]{gl::StrSpan(anchored[0]), gl::StrSpan(anchored[1])};
    const gl::StrSpan shortKeySpans[]{gl::StrSpan(shortKey[0])};
    ASSERT_TRUE(policy.baselineClassicQualifies(fixedSpans, 2, gl::StrSpan("(r[a])", 6), 99));
    ASSERT_FALSE(policy.baselineClassicQualifies(ordinarySpans, 2, gl::StrSpan("(r[a])", 6), 99));
    ASSERT_FALSE(policy.baselineClassicQualifies(anchoredSpans, 2, gl::StrSpan("(r[a])", 6), 99));
    ASSERT_FALSE(policy.baselineClassicQualifies(shortKeySpans, 1, gl::StrSpan("(r[a])", 6), 99));
    ASSERT_TRUE(gl::AdmissionPolicy::hasUPrefixInKey(fixedSpans, 2));
    ASSERT_FALSE(gl::AdmissionPolicy::hasUPrefixInKey(ordinarySpans, 2));
    ASSERT_TRUE(definitions.entries().empty());
    ASSERT_TRUE(definitions.configurations().empty());
}

TEST(admission_policy, exp17_policy_slot_helpers_contract) {
    gl::CompiledDefinitionRegistry definitions;
    ce::CoreExpressionMap configs;

    ce::CoreExpressionConfig opIn3(4, std::string(), "(in3[1,2,3,4])");
    opIn3.inputArgs = { "1", "2", "3" };
    opIn3.outputArgs = { "4" };
    opIn3.inputIndices = { 0, 1, 2 };
    opIn3.outputIndices = { 3 };
    configs["in3"] = opIn3;

    ce::CoreExpressionConfig opMap(3, std::string(), "(map[1,2,3])");
    opMap.inputArgs = { "1", "2" };
    opMap.outputArgs = { "3" };
    opMap.inputIndices = { 0, 1 };
    opMap.outputIndices = { 2 };
    opMap.uniquelyDefinableIndices = { 2 };
    configs["map"] = opMap;

    ce::CoreExpressionConfig relLess(2, std::string(), "(less[1,2])");
    relLess.inputIndices = { 0, 1 };
    configs["less"] = relLess;

    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(definitions);
    compiled["map"] = gl::LogicalEntity("implication", { "(in[u_1,u_2])" }, "(map[u_1,u_2,u_3])", 3);
    compiled["less"] = gl::LogicalEntity("implication", { "(in[u_1,u_2])" }, "(less[u_1,u_2])", 2);
    compiled["atom"] = gl::LogicalEntity("atomic", { "(in[u_1,u_2])" }, "(atom[u_1,u_2])", 2);
    definitions.configure(configs);
    definitions.syncStaticImage();

    gl::ProverParameters parameters;
    parameters.minLenLongKey = 5;
    gl::AdmissionPolicy policy(definitions, parameters);

    // 1. implicationIsQualified across classic (A), local-u (C), operator-relation (D), and compound (E).
    const gl::StrSpan classicKey[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(in3[a,b,+,c])", 14),
        gl::StrSpan("(in3[c,d,+,e])", 14),
    };
    ASSERT_TRUE(policy.implicationIsQualified(classicKey, 3, gl::StrSpan("(in3[a,d,+,e])", 14), 1));
    ASSERT_FALSE(policy.implicationIsQualified(classicKey, 3, gl::StrSpan("(goal[e])", 9), 1));

    const gl::StrSpan localUKey[] = {
        gl::StrSpan("(map[u_1,a,b])", 14),
        gl::StrSpan("(in[a,u_1])", 11),
    };
    ASSERT_TRUE(policy.implicationIsQualified(localUKey, 2, gl::StrSpan("(map[b,c,d])", 12), 99));

    const gl::StrSpan opRelKey[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(in3[a,b,+,c])", 14),
        gl::StrSpan("(in3[c,d,+,e])", 14),
        gl::StrSpan("(less[b,d])", 11),
    };
    ASSERT_TRUE(policy.implicationIsQualified(opRelKey, 4, gl::StrSpan("(goal[e])", 9), 1));

    // Compound route (E): 4 operators total, 2 compounds (`map`), exactly 1 missing compound output (`slot 4`).
    const gl::StrSpan compoundKey[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(in3[a,1,+,b])", 14),
        gl::StrSpan("(in3[b,1,+,c])", 14),
        gl::StrSpan("(map[a,b,c])", 12),
        gl::StrSpan("(map[a,c,w])", 12),
    };
    ASSERT_TRUE(policy.compoundOperatorSlotQualifies(compoundKey, 5, 4, gl::StrSpan("(less[w,c])", 11)));
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(compoundKey, 5, 3, gl::StrSpan("(less[w,c])", 11)));
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(compoundKey, 5, 4, gl::StrSpan("(atom[w,c])", 11)));
    ASSERT_TRUE(policy.implicationIsQualified(compoundKey, 5, gl::StrSpan("(less[w,c])", 11), 99));

    const gl::StrSpan twoMissingCompoundKey[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(in3[a,1,+,b])", 14),
        gl::StrSpan("(in3[b,1,+,c])", 14),
        gl::StrSpan("(map[a,b,w1])", 13),
        gl::StrSpan("(map[b,c,w2])", 13),
    };
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(twoMissingCompoundKey, 5, 3, gl::StrSpan("(less[w1,w2])", 13)));
    ASSERT_FALSE(policy.compoundOperatorSlotQualifies(twoMissingCompoundKey, 5, 4, gl::StrSpan("(less[w1,w2])", 13)));

    // 2. goalShotSlotQualifies and marksCompoundOutput (singleOutputCompoundOperator contract).
    const gl::StrSpan shotKey[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(map[u_1,u_2,m])", 16),
        gl::StrSpan("!(map[u_1,u_2,m])", 17),
        gl::StrSpan("(less[u_1,m])", 13),
        gl::StrSpan("(unk[u_1,u_2,m])", 16),
    };
    ASSERT_TRUE(policy.goalShotSlotQualifies(shotKey, 2, 1));
    ASSERT_FALSE(policy.goalShotSlotQualifies(shotKey, 5, 0));
    ASSERT_FALSE(policy.goalShotSlotQualifies(shotKey, 5, 2));
    ASSERT_FALSE(policy.goalShotSlotQualifies(shotKey, 5, 3));
    ASSERT_FALSE(policy.goalShotSlotQualifies(shotKey, 5, 4));
    const gl::StrSpan shotFixedOut[] = { gl::StrSpan("(map[u_1,u_2,u_3])", 18) };
    ASSERT_FALSE(policy.goalShotSlotQualifies(shotFixedOut, 1, 0));
    ASSERT_TRUE(policy.marksCompoundOutput(gl::StrSpan("(map[a,b,marker])", 17)));
    ASSERT_FALSE(policy.marksCompoundOutput(gl::StrSpan("(map[marker,b,c])", 17)));
    ASSERT_FALSE(policy.marksCompoundOutput(gl::StrSpan("(atom[a,marker])", 16)));
    ASSERT_FALSE(policy.marksCompoundOutput(gl::StrSpan("(AnchorFTA[1,marker])", 21)));
    ASSERT_FALSE(policy.marksCompoundOutput(gl::StrSpan("!(map[a,b,marker])", 18)));
    ASSERT_FALSE(policy.marksCompoundOutput(gl::StrSpan("(less[a,marker])", 16)));
    ASSERT_FALSE(policy.marksCompoundOutput(gl::StrSpan("(unk[a,b,marker])", 17)));

    // 3. inputSlotDemandSlotQualifies and theoremRelationDemandSlotQualifies (resolveInputSlotCandidate contract).
    const gl::StrSpan demandKey[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(less[b,c])", 11),
        gl::StrSpan("(less[c,d])", 11),
        gl::StrSpan("(map[b,w,d])", 12),
    };
    const gl::StrSpan headConnected("(less[c,w])", 11);
    const gl::StrSpan headPosEq("(=[1,w])", 8);
    const gl::StrSpan headUnaryAnchor("(less[1,w])", 11);
    const gl::StrSpan headNoCand("(less[c,d])", 11);
    ASSERT_FALSE(policy.inputSlotDemandSlotQualifies(demandKey, 4, 3, 1, gl::StrSpan("(map[c,w,d])", 12)));
    ASSERT_TRUE(policy.theoremRelationDemandSlotQualifies(demandKey, 4, 3, 1, headConnected, false));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(demandKey, 4, 3, 1, headPosEq, false));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(demandKey, 4, 3, 1, headUnaryAnchor, false));
    ASSERT_TRUE(policy.theoremRelationDemandSlotQualifiesWithoutHeadConnection(demandKey, 4, 3, 1, headUnaryAnchor, false));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifiesWithoutHeadConnection(demandKey, 4, 3, 1, headUnaryAnchor, true));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(demandKey, 4, 3, 1, headNoCand, false));
    ASSERT_TRUE(policy.theoremRelationDemandSlotQualifiesWithoutHeadConnection(demandKey, 4, 3, 1, headNoCand, false));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(demandKey, 4, 3, 1, headConnected, true));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(demandKey, 4, 0, 0, headConnected, false));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(demandKey, 4, 3, -1, headConnected, false));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(demandKey, 4, 3, 2, headConnected, false));
    const gl::StrSpan disconnectedKey[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(less[1,b])", 11),
        gl::StrSpan("(less[2,d])", 11),
        gl::StrSpan("(map[b,w,d])", 12),
    };
    ASSERT_TRUE(policy.theoremRelationDemandSlotQualifies(
        disconnectedKey, 4, 3, 1, gl::StrSpan("(less[w,d])", 11), false));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifiesWithoutHeadConnection(
        disconnectedKey, 4, 3, 1, gl::StrSpan("(less[w,d])", 11), true));
    ASSERT_TRUE(policy.theoremRelationDemandSlotQualifiesWithoutHeadConnection(
        disconnectedKey, 4, 3, 1, gl::StrSpan("(less[w,d])", 11), false));
    const gl::StrSpan disconnectedExtVarKey[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(less[1,b])", 11),
        gl::StrSpan("(less[d,e])", 11),
        gl::StrSpan("(map[b,w,d])", 12),
    };
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(
        disconnectedExtVarKey, 4, 3, 1, gl::StrSpan("(less[w,e])", 11), false));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifiesWithoutHeadConnection(
        disconnectedExtVarKey, 4, 3, 1, gl::StrSpan("(less[w,e])", 11), false));
    const gl::StrSpan badCandKey[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(less[b,c])", 11),
        gl::StrSpan("(less[c,d])", 11),
        gl::StrSpan("!(map[b,w,d])", 13),
        gl::StrSpan("(unk[b,w,d])", 12),
        gl::StrSpan("(map[b])", 8),
    };
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(badCandKey, 6, 3, 1, headConnected, false));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(badCandKey, 6, 4, 1, headConnected, false));
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(badCandKey, 6, 5, 1, headConnected, false));
    const gl::StrSpan inputSlotOkKey[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(less[b,c])", 11),
        gl::StrSpan("(less[c,d])", 11),
        gl::StrSpan("(less[c,1])", 11),
        gl::StrSpan("(map[b,w,d])", 12),
    };
    ASSERT_TRUE(policy.inputSlotDemandSlotQualifies(inputSlotOkKey, 5, 4, 1, gl::StrSpan("(map[c,w,d])", 12)));
    ASSERT_FALSE(policy.inputSlotDemandSlotQualifies(inputSlotOkKey, 5, 0, 0, gl::StrSpan("(map[c,w,d])", 12)));
    ASSERT_FALSE(policy.inputSlotDemandSlotQualifies(inputSlotOkKey, 5, 4, -1, gl::StrSpan("(map[c,w,d])", 12)));
    ASSERT_FALSE(policy.inputSlotDemandSlotQualifies(inputSlotOkKey, 5, 4, 2, gl::StrSpan("(map[c,w,d])", 12)));
    const gl::StrSpan badInputSlotKey[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(less[b,c])", 11),
        gl::StrSpan("(less[c,d])", 11),
        gl::StrSpan("(less[c,1])", 11),
        gl::StrSpan("!(map[b,w,d])", 13),
        gl::StrSpan("(unk[b,w,d])", 12),
        gl::StrSpan("(map[b])", 8),
    };
    ASSERT_FALSE(policy.inputSlotDemandSlotQualifies(badInputSlotKey, 7, 4, 1, gl::StrSpan("(map[c,w,d])", 12)));
    ASSERT_FALSE(policy.inputSlotDemandSlotQualifies(badInputSlotKey, 7, 5, 1, gl::StrSpan("(map[c,w,d])", 12)));
    ASSERT_FALSE(policy.inputSlotDemandSlotQualifies(badInputSlotKey, 7, 6, 1, gl::StrSpan("(map[c,w,d])", 12)));
    const gl::StrSpan uKey[] = {
        gl::StrSpan("(AnchorFTA[a,b])", 16),
        gl::StrSpan("(less[b,c])", 11),
        gl::StrSpan("(map[u_1,w,d])", 14),
    };
    ASSERT_FALSE(policy.theoremRelationDemandSlotQualifies(uKey, 3, 2, 1, headConnected, false));
    ASSERT_EQ(definitions.configurations().size(), std::size_t(3));
}

TEST(admission_policy, standalone_operator_input_caps_output_witness_iteration) {
    gl::CompiledDefinitionRegistry definitions;
    ce::CoreExpressionMap configs;
    ce::CoreExpressionConfig opIn2(3, std::string(), "(in2[1,2,3])");
    opIn2.inputArgs = { "1" };
    opIn2.outputArgs = { "2" };
    opIn2.inputIndices = { 0 };
    opIn2.outputIndices = { 1 };
    configs["in2"] = opIn2;
    definitions.configure(configs);
    definitions.syncStaticImage();

    gl::ProverParameters params;
    gl::AdmissionPolicy policy(definitions, params);
    gl::Memory memory;
    const gl::WitnessAdmissionMetrics fits{ 0, 1 };
    const gl::StrSpan witness("temporary_witness", 17);

    // Base, integration (int_*), and first-generation (it_0) outputs qualify.
    ASSERT_TRUE(policy.isAllowedAsOperatorInput(
        memory, gl::StrSpan("(in2[temporary_witness,10,3])", 29), witness, gl::NameMap::MAIN_ID, &fits));
    ASSERT_TRUE(policy.isAllowedAsOperatorInput(
        memory, gl::StrSpan("(in2[temporary_witness,int_0_lev_5_55,3])", 41), witness, gl::NameMap::MAIN_ID, &fits));
    ASSERT_TRUE(policy.isAllowedAsOperatorInput(
        memory, gl::StrSpan("(in2[temporary_witness,it_0_lev_4_28,3])", 40), witness, gl::NameMap::MAIN_ID, &fits));

    // Deeper disintegration outputs (it_1, it_2) refuse standalone Route-2 chaining.
    ASSERT_FALSE(policy.isAllowedAsOperatorInput(
        memory, gl::StrSpan("(in2[temporary_witness,it_1_lev_4_33,3])", 40), witness, gl::NameMap::MAIN_ID, &fits));
    ASSERT_FALSE(policy.isAllowedAsOperatorInput(
        memory, gl::StrSpan("(in2[temporary_witness,it_2_lev_4_34,3])", 40), witness, gl::NameMap::MAIN_ID, &fits));
}

TEST(admission_policy, local_u_head_output_collision_installs_marker) {
    gl::CompiledDefinitionRegistry definitions;
    ce::CoreExpressionMap configs;
    ce::CoreExpressionConfig opMap(3, std::string(), "(map[1,2,3])");
    opMap.inputArgs = { "1", "2" };
    opMap.outputArgs = { "3" };
    opMap.inputIndices = { 0, 1 };
    opMap.outputIndices = { 2 };
    configs["map"] = opMap;
    ce::CoreExpressionConfig relIn(2, std::string(), "(in[1,2])");
    relIn.inputIndices = { 0, 1 };
    configs["in"] = relIn;
    definitions.configure(configs);
    definitions.syncStaticImage();

    gl::ProverParameters parameters;
    parameters.minLenLongKey = 5;
    gl::AdmissionPolicy policy(definitions, parameters);
    gl::AdmissionMarkerBuilder markerBuilder(definitions, policy, parameters);
    gl::Memory memory;
    ASSERT_EQ(memory.nameMap.encode("main"), gl::NameMap::MAIN_ID);

    const gl::StrSpan key[] = {
        gl::StrSpan("(map[u_1,a,b])", 14),
        gl::StrSpan("(in[a,u_1])", 11),
    };
    const char* head = "(map[b,c,b])";
    const char* original = "(>[a,b,c](map[u_1,a,b])(>[](in[a,u_1])(map[b,c,b])))";
    markerBuilder.makeNormalizedKeysForAdmission(key, 2, memory.joinRules,
        gl::JoinRuleStore::kPoolAll, memory.nameMap, memory.ruleInterner,
        gl::StrSpan(head, static_cast<int32_t>(std::strlen(head))), 99,
        gl::StrSpan(original, static_cast<int32_t>(std::strlen(original))),
        gl::StrSpan("main", 4), 0);

    int markerCount = 0;
    const gl::JoinRuleStore& store = memory.joinRules;
    for (int32_t i = 0; i < store.rules.size(); ++i) {
        const gl::JoinRuleRecord record = store.rules[i];
        if (!store.inPool(record, gl::JoinRuleStore::kPoolAll)) continue;
        std::vector<char> bytes(static_cast<std::size_t>(record.dataLength));
        store.copyData(record, bytes.data());
        const gl::LmvBlobView view(bytes.data(), record.dataLength);
        if (view.isMarker()) {
            const std::string value = memory.ruleInterner.decode(view.valueId());
            ASSERT_NE(value.find("marker"), std::string::npos);
            ++markerCount;
        }
    }
    ASSERT_TRUE(markerCount > 0);
}

// Gate C (D-747): a positive typing of the derivative
// key whose value no other key element and not the marked premise names is
// dangling; a value the anchor, another element or the marked premise names,
// a `u_` value, a negated typing and an operator membership are not.
TEST(admission_policy, dangling_typing_matrix) {
    const auto dangling = [](std::initializer_list<const char*> elements, const char* marked) {
        std::vector<std::string> storage(elements.begin(), elements.end());
        std::vector<gl::StrSpan> spans;
        for (const std::string& element : storage) spans.emplace_back(element);
        return gl::AdmissionPolicy::holdsDanglingTyping(spans.data(),
            static_cast<int32_t>(spans.size()), gl::StrSpan(marked, static_cast<int32_t>(std::strlen(marked))));
    };
    const char* anchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";
    const char* marked = "(in3[10,15,16,5])";
    ASSERT_TRUE(dangling({ anchor, "(in3[9,10,11,5])", "(in[17,1])" }, marked));
    ASSERT_FALSE(dangling({ anchor, "(in3[9,10,11,5])", "(in[9,1])" }, marked));
    ASSERT_FALSE(dangling({ anchor, "(in3[9,10,11,5])", "(in[15,1])" }, marked));
    ASSERT_FALSE(dangling({ anchor, "(in3[9,10,11,5])", "(in[2,1])" }, marked));
    ASSERT_FALSE(dangling({ anchor, "(in3[9,10,11,5])", "(in[u_3,1])" }, marked));
    ASSERT_FALSE(dangling({ anchor, "(in3[9,10,11,5])", "!(in[17,1])" }, marked));
    ASSERT_FALSE(dangling({ anchor, "(in2[17,10,3])" }, marked));
    ASSERT_TRUE(dangling({ anchor, "(in[17,1])", "(in[18,17])" }, marked));
    ASSERT_FALSE(dangling({ anchor, "(in[17,1])", "(in3[17,10,18,4])" }, marked));
    ASSERT_FALSE(dangling({}, marked));
}

TEST(admission_policy, shared_span_and_slot_helpers_match_contract) {
    gl::CompiledDefinitionRegistry definitions;
    ce::CoreExpressionMap configs;
    ce::CoreExpressionConfig op(3, std::string(), "(map[1,2,3])");
    op.inputArgs = { "1", "2" };
    op.outputArgs = { "3" };
    op.inputIndices = { 0, 1 };
    op.outputIndices = { 2 };
    configs["map"] = op;
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(definitions);
    compiled["comp"] = gl::LogicalEntity("implication", { "(in[u_1,u_2])", "(in[u_1,u_3])" },
        "(comp[u_1,u_2,u_3])", 3);
    compiled["atom"] = gl::LogicalEntity("atomic", { "(in[u_1,u_2])" }, "(atom[u_1,u_2])", 2);
    ce::CoreExpressionConfig compCfg(3, std::string(), "(comp[1,2,3])");
    compCfg.inputIndices = { 0, 1 };
    compCfg.outputIndices = { 2 };
    configs["comp"] = compCfg;
    definitions.configure(configs);
    definitions.syncStaticImage();

    gl::ProverParameters parameters;
    gl::AdmissionPolicy policy(definitions, parameters);
    const gl::StrSpan key[] = {
        gl::StrSpan("(AnchorFTA[1,2])", 16),
        gl::StrSpan("(in[a,1])", 9),
        gl::StrSpan("(comp[a,2,w])", 13),
        gl::StrSpan("(in[b,2])", 9),
    };
    const gl::StrSpan anchorsOnly[] = { key[0] };
    ASSERT_TRUE(gl::AdmissionPolicy::isAnchorSpan(key[0]));
    ASSERT_FALSE(gl::AdmissionPolicy::isAnchorSpan(key[1]));
    ASSERT_FALSE(gl::AdmissionPolicy::isAnchorSpan(gl::StrSpan("(An", 3)));
    ASSERT_FALSE(gl::AdmissionPolicy::isAnchorSpan(gl::StrSpan("!(AnchorFTA[1])", 15)));
    ASSERT_EQ(gl::AdmissionPolicy::countNonAnchorPremises(key, 4), 3);
    ASSERT_EQ(gl::AdmissionPolicy::countNonAnchorPremises(anchorsOnly, 1), 0);
    ASSERT_EQ(gl::AdmissionPolicy::countNonAnchorPremises(key, 0), 0);
    ASSERT_TRUE(gl::AdmissionPolicy::elementContainsArg(key[2], gl::StrSpan("w", 1)));
    ASSERT_FALSE(gl::AdmissionPolicy::elementContainsArg(key[2], gl::StrSpan("z", 1)));
    ASSERT_TRUE(gl::AdmissionPolicy::occursInOtherElements(key, 4, 2, gl::StrSpan("a", 1)));
    ASSERT_FALSE(gl::AdmissionPolicy::occursInOtherElements(key, 4, 2, gl::StrSpan("w", 1)));
    ASSERT_TRUE(gl::AdmissionPolicy::occursInOtherElements(key, 4, -1, gl::StrSpan("w", 1)));
    ASSERT_FALSE(gl::AdmissionPolicy::occursInOtherElements(key, 0, -1, gl::StrSpan("a", 1)));
    ASSERT_TRUE(policy.isConfiguredOperatorCore(gl::StrSpan("map", 3)));
    ASSERT_FALSE(policy.isConfiguredOperatorCore(gl::StrSpan("comp", 4)));
    ASSERT_FALSE(policy.isConfiguredOperatorCore(gl::StrSpan("absent", 6)));
    ASSERT_FALSE(policy.isConfiguredOperatorCore(gl::StrSpan()));
    ASSERT_TRUE(policy.isPositiveCompoundCore(key[2]));
    ASSERT_FALSE(policy.isPositiveCompoundCore(key[0]));
    ASSERT_FALSE(policy.isPositiveCompoundCore(key[1]));
    ASSERT_FALSE(policy.isPositiveCompoundCore(gl::StrSpan("(atom[a,2])", 11)));
    ASSERT_FALSE(policy.isPositiveCompoundCore(gl::StrSpan("!(comp[a,2,w])", 14)));
    ASSERT_FALSE(policy.isPositiveCompoundCore(gl::StrSpan("atom[a,2]", 9)));
    ASSERT_FALSE(policy.isPositiveCompoundCore(gl::StrSpan()));
    ASSERT_TRUE(policy.missingOutputSlotMatchesHead(key, 4, 2, gl::StrSpan("(goal[w])", 9)));
    ASSERT_FALSE(policy.missingOutputSlotMatchesHead(key, 4, 2, gl::StrSpan("(goal[a])", 9)));
    const gl::StrSpan outputAlsoElsewhere[] = { key[0], key[1], key[2], gl::StrSpan("(in[w,2])", 9) };
    ASSERT_FALSE(policy.missingOutputSlotMatchesHead(outputAlsoElsewhere, 4, 2, gl::StrSpan("(goal[w])", 9)));
    const gl::StrSpan outputRepeatedInInput[] = { key[0], key[1], gl::StrSpan("(comp[w,2,w])", 13), key[3] };
    ASSERT_FALSE(policy.missingOutputSlotMatchesHead(outputRepeatedInInput, 4, 2, gl::StrSpan("(goal[w])", 9)));
    const gl::StrSpan unspecifiedNonOutput[] = { key[0], key[1], gl::StrSpan("(comp[z,2,w])", 13), key[3] };
    ASSERT_FALSE(policy.missingOutputSlotMatchesHead(unspecifiedNonOutput, 4, 2, gl::StrSpan("(goal[w])", 9)));
}

TEST(admission_policy, projection_eliminated_arg_mask) {
    gl::CompiledDefinitionRegistry definitions;
    ce::CoreExpressionMap configs;
    configs["in3"] = ce::CoreExpressionConfig(4, std::string(), "(in3[1,2,3,4])");
    configs["in2"] = ce::CoreExpressionConfig(3, std::string(), "(in2[1,2,3])");
    configs["in"] = ce::CoreExpressionConfig(2, std::string(), "(in[1,2])");
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(definitions);
    compiled["in3"] = gl::LogicalEntity("atomic", {}, "(in3[u_1,u_2,u_3,u_4])", 4);
    compiled["in2"] = gl::LogicalEntity("atomic", {}, "(in2[u_1,u_2,u_3])", 3);
    compiled["in"] = gl::LogicalEntity("atomic", {}, "(in[u_1,u_2])", 2);
    compiled["comp"] = gl::LogicalEntity("implication", { "(in[u_1,u_2])" }, "(comp[u_1,u_2,u_3])", 3);
    definitions.configure(configs);
    definitions.syncStaticImage();

    gl::ProverParameters parameters;
    gl::AdmissionPolicy policy(definitions, parameters);

    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(in2[1,2,u_f])"), gl::StrSpan("(in[1,u_d])")), uint32_t{1} << 1);
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(in2[1,2,u_f])"), gl::StrSpan("(prime[u_1,2])")), uint32_t{1} << 0);
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(in2[1,2,u_f])"), gl::StrSpan("(preorder[u_1,u_4,1,u_r])")), uint32_t{1} << 1);
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("!(in2[1,2,u_f])"), gl::StrSpan("!(in[1,u_d])")), uint32_t{1} << 1);

    // Multi-argument atomic typing projections accept each single-occurrence non-head slot.
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(in3[1,2,3,u_4])"), gl::StrSpan("(in[1,u_1])")),
        (uint32_t{1} << 1) | (uint32_t{1} << 2));
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(in3[1,2,3,u_4])"), gl::StrSpan("(in[2,u_1])")),
        (uint32_t{1} << 0) | (uint32_t{1} << 2));
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(in3[1,2,2,3])"), gl::StrSpan("(in[1,u_1])")),
        uint32_t{1} << 3);

    // Zero eliminated slots, repeated-only non-head var, uncovered head var, zero surviving
    // non-u_ args, non-atomic premise, non-bracket atom, or compound/empty inputs return 0.
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(in3[1,2,2,u_4])"), gl::StrSpan("(in[1,u_1])")), 0u);
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(in2[1,2,u_f])"), gl::StrSpan("(in3[1,2,u_g])")), 0u);
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(in2[1,2,u_f])"), gl::StrSpan("(in[u_1,u_d])")), 0u);
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(in2[1,1,u_f])"), gl::StrSpan("(in[2,u_d])")), 0u);
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(in2[u_1,2,u_f])"), gl::StrSpan("(in[u_1,u_d])")), 0u);
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(comp[1,2,u_f])"), gl::StrSpan("(in[1,u_d])")), 0u);
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("in2[1,2,u_f]"), gl::StrSpan("(in[1,u_d])")), 0u);
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan("(>(in[1,u_a])(in[2,u_b]))"), gl::StrSpan("(in[1,u_b])")), 0u);
    ASSERT_EQ(policy.projectionEliminatedArgMask(
        gl::StrSpan(), gl::StrSpan("(in[1,u_d])")), 0u);
}

TEST(admission_policy_cluster3a, bracket_uniqueness_uarg_and_replacement_helpers) {
    // isPositiveSimpleBracketAtom: accepts simple positive atoms, empty head, and nested '[' without inner ']';
    // rejects inner ']', malformed, and negated atoms.
    const std::string simplePos = "(in2[1,2,3])";
    const std::string emptyHead = "([1,2])";
    const std::string nestedOpenOnly = "(p[[a,b])";
    const std::string innerCloseBracket = "(p[[a],b])";
    const std::string negatedPos = "!(in2[1,2,3])";
    const std::string missingBracket = "(in2)";
    const std::string trailingJunk = "(in2[1,2]x)";
    const std::string tooShort = "()";
    ASSERT_TRUE(gl::AdmissionPolicy::isPositiveSimpleBracketAtom(gl::StrSpan(simplePos)));
    ASSERT_TRUE(gl::AdmissionPolicy::isPositiveSimpleBracketAtom(gl::StrSpan(emptyHead)));
    ASSERT_TRUE(gl::AdmissionPolicy::isPositiveSimpleBracketAtom(gl::StrSpan(nestedOpenOnly)));
    ASSERT_FALSE(gl::AdmissionPolicy::isPositiveSimpleBracketAtom(gl::StrSpan(innerCloseBracket)));
    ASSERT_FALSE(gl::AdmissionPolicy::isPositiveSimpleBracketAtom(gl::StrSpan(negatedPos)));
    ASSERT_FALSE(gl::AdmissionPolicy::isPositiveSimpleBracketAtom(gl::StrSpan(missingBracket)));
    ASSERT_FALSE(gl::AdmissionPolicy::isPositiveSimpleBracketAtom(gl::StrSpan(trailingJunk)));
    ASSERT_FALSE(gl::AdmissionPolicy::isPositiveSimpleBracketAtom(gl::StrSpan(tooShort)));

    // isStrictFlatBracketAtom: enforces optional negation, non-empty head, and no nested '['.
    const std::string badNeg = "!in2[1,2]";
    ASSERT_TRUE(gl::AdmissionPolicy::isStrictFlatBracketAtom(gl::StrSpan(simplePos), false));
    ASSERT_TRUE(gl::AdmissionPolicy::isStrictFlatBracketAtom(gl::StrSpan(simplePos), true));
    ASSERT_FALSE(gl::AdmissionPolicy::isStrictFlatBracketAtom(gl::StrSpan(negatedPos), false));
    ASSERT_TRUE(gl::AdmissionPolicy::isStrictFlatBracketAtom(gl::StrSpan(negatedPos), true));
    ASSERT_FALSE(gl::AdmissionPolicy::isStrictFlatBracketAtom(gl::StrSpan(nestedOpenOnly), true));
    ASSERT_FALSE(gl::AdmissionPolicy::isStrictFlatBracketAtom(gl::StrSpan(innerCloseBracket), true));
    ASSERT_FALSE(gl::AdmissionPolicy::isStrictFlatBracketAtom(gl::StrSpan(emptyHead), true));
    ASSERT_FALSE(gl::AdmissionPolicy::isStrictFlatBracketAtom(gl::StrSpan(badNeg), true));
    ASSERT_FALSE(gl::AdmissionPolicy::isStrictFlatBracketAtom(gl::StrSpan(), true));

    // isUniquelyDefinableSlot: checks configured uniquelyDefinableIndices membership.
    const int32_t udSlots[2] = { 2, 4 };
    gl::StaticCoreConfig cfg;
    cfg.uniquelyDefinableIndices = gl::StaticSpan<int32_t>{ udSlots, 2 };
    ASSERT_TRUE(gl::AdmissionPolicy::isUniquelyDefinableSlot(cfg, 2));
    ASSERT_TRUE(gl::AdmissionPolicy::isUniquelyDefinableSlot(cfg, 4));
    ASSERT_FALSE(gl::AdmissionPolicy::isUniquelyDefinableSlot(cfg, 0));
    ASSERT_FALSE(gl::AdmissionPolicy::isUniquelyDefinableSlot(cfg, 3));

    // hasAnyFixedUArg: detects u_ prefixes and optionally empty arguments.
    const std::string withU = "(p[a,u_b])";
    const std::string noU = "(p[a,b])";
    const std::string withEmpty = "(p[a,])";
    ASSERT_TRUE(gl::AdmissionPolicy::hasAnyFixedUArg(gl::StrSpan(withU)));
    ASSERT_FALSE(gl::AdmissionPolicy::hasAnyFixedUArg(gl::StrSpan(noU)));
    ASSERT_FALSE(gl::AdmissionPolicy::hasAnyFixedUArg(gl::StrSpan(withEmpty), false));
    ASSERT_TRUE(gl::AdmissionPolicy::hasAnyFixedUArg(gl::StrSpan(withEmpty), true));

    // lookupReplacement & bindReplacementConsistent: insert, consistent repeat, conflict, miss.
    const std::string kX = "x";
    const std::string kY = "y";
    const std::string v1 = "u_1";
    const std::string v2 = "u_2";
    gl::StrReplacement table[2];
    int32_t count = 0;
    ASSERT_TRUE(gl::AdmissionPolicy::lookupReplacement(table, count, gl::StrSpan(kX)).empty());
    ASSERT_TRUE(gl::AdmissionPolicy::bindReplacementConsistent(
        table, count, 2, gl::StrSpan(kX), gl::StrSpan(v1), "cap"));
    ASSERT_EQ(count, 1);
    ASSERT_TRUE(gl::equalSpans(
        gl::AdmissionPolicy::lookupReplacement(table, count, gl::StrSpan(kX)), gl::StrSpan(v1)));
    ASSERT_TRUE(gl::AdmissionPolicy::lookupReplacement(table, count, gl::StrSpan(kY)).empty());
    ASSERT_TRUE(gl::AdmissionPolicy::bindReplacementConsistent(
        table, count, 2, gl::StrSpan(kX), gl::StrSpan(v1), "cap"));
    ASSERT_EQ(count, 1);
    ASSERT_FALSE(gl::AdmissionPolicy::bindReplacementConsistent(
        table, count, 2, gl::StrSpan(kX), gl::StrSpan(v2), "cap"));
    ASSERT_TRUE(gl::AdmissionPolicy::bindReplacementConsistent(
        table, count, 2, gl::StrSpan(kY), gl::StrSpan(v2), "cap"));
    ASSERT_EQ(count, 2);
}
