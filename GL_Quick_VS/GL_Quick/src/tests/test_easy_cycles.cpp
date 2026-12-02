/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../compiler/compact_expression_syntax.hpp"
#include "test_harness.hpp"

TEST(easy_cycles, compact_syntax_preserves_numbered_positive_prefixes) {
    using gl::CompactExpressionSyntax;
    const std::string implication = "(implication12[a])";
    const std::string positiveOr = "(or0[a,b])";
    ASSERT_TRUE(CompactExpressionSyntax::isCompactImplicationSpan(gl::StrSpan(implication)));
    ASSERT_TRUE(CompactExpressionSyntax::isOrCompactSpan(gl::StrSpan(positiveOr)));
    for (const std::string text : {"", "(implication", "(implication[a])",
            "!(implication12[a])", "(primeseq[a])", "(or0[a,b])"}) {
        ASSERT_FALSE(CompactExpressionSyntax::isCompactImplicationSpan(gl::StrSpan(text)));
    }
    for (const std::string text : {"", "(or", "(or[a,b])", "!(or0[a,b])",
            "(order[a,b])", "(implication12[a])"}) {
        ASSERT_FALSE(CompactExpressionSyntax::isOrCompactSpan(gl::StrSpan(text)));
    }
}
