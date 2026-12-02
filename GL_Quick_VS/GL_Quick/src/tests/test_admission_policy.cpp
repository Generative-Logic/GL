/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "test_harness.hpp"
#include "../logical_block/admission_policy.hpp"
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
    ASSERT_TRUE(policy.baselineClassicQualifies(fixed, "(r[a])", 99));
    ASSERT_FALSE(policy.baselineClassicQualifies(ordinary, "(r[a])", 99));
    ASSERT_FALSE(policy.baselineClassicQualifies(anchored, "(r[a])", 99));
    ASSERT_FALSE(policy.baselineClassicQualifies(shortKey, "(r[a])", 99));
    const gl::StrSpan fixedSpans[]{gl::StrSpan(fixed[0]), gl::StrSpan(fixed[1])};
    const gl::StrSpan ordinarySpans[]{gl::StrSpan(ordinary[0]), gl::StrSpan(ordinary[1])};
    ASSERT_TRUE(policy.baselineClassicQualifies(fixedSpans, 2, gl::StrSpan("(r[a])", 6), 99));
    ASSERT_FALSE(policy.baselineClassicQualifies(ordinarySpans, 2, gl::StrSpan("(r[a])", 6), 99));
    ASSERT_TRUE(gl::AdmissionPolicy::hasUPrefixInKey(fixedSpans, 2));
    ASSERT_FALSE(gl::AdmissionPolicy::hasUPrefixInKey(ordinarySpans, 2));
    ASSERT_TRUE(definitions.entries().empty());
    ASSERT_TRUE(definitions.configurations().empty());
}

TEST(admission_policy, resolves_configured_output_slots_through_read_only_registry) {
    gl::CompiledDefinitionRegistry definitions;
    ce::CoreExpressionMap configs;
    ce::CoreExpressionConfig map(3, std::string(), "(map[1,2,3])");
    map.inputArgs = {"1", "2"};
    map.outputArgs = {"3"};
    map.inputIndices = {0, 1};
    map.outputIndices = {2};
    configs["map"] = map;
    definitions.configure(configs);
    gl::ProverParameters parameters;
    gl::AdmissionPolicy policy(definitions, parameters);
    ASSERT_TRUE(policy.outputMatchesHeadOutputSlot(std::string("c"), std::string("(map[a,b,c])")));
    ASSERT_FALSE(policy.outputMatchesHeadOutputSlot(std::string("a"), std::string("(map[a,b,c])")));
    ASSERT_FALSE(policy.outputMatchesHeadOutputSlot(gl::StrSpan("c", 1), gl::StrSpan("(absent[a,b,c])", 15)));
    ASSERT_EQ(definitions.configurations().size(), std::size_t(1));
    ASSERT_TRUE(definitions.entries().empty());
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
