/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the bracket opening of bracket lemmas
///        (D-881): the recognition of a bracket lemma, the
///        process-wide registry, the install in direct proofs only (D-778),
///        the forced head, the re-catch and twin records and the statement
///        door's opening of a forced head with `force_` witnesses.
///
/// @details
/// The FTA fixture supplies the compiled definitions: the anchor
/// `AnchorFTA[N,i0,s,+,*,i1,i2,id]` (addition at its fourth argument,
/// multiplication at its fifth), `in3[x,y,z,op]` (inputs x and y, output z)
/// and `residual[n,m,p,+]` (inputs n and m, output p). The lemma is ENT2's
/// X*: (a − b)(c + d) = w opens into the products a·c, a·d, b·c, b·d and the
/// sums x = a·c + a·d, y = b·c + b·d with w + y = x, its head a numbered
/// existence the structural compiler mints. Every test that registers a lemma
/// clears the process-wide registry before and after. The forced-head tests
/// use a block of a direct proof below the anchor block and a root, as the
/// grid's premise-chain walk creates one; the install test builds A4's grid.

#include "../logical_block/bracket_opening.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "bracket_lemma_registry_fixture.hpp"
#include "compact_rule_processor_fixture.hpp"
#include "demand_built_rule_registry_fixture.hpp"
#include "../logical_block/bracket_opening_processor.hpp"
#include "../logical_block/canonical_template_matcher.hpp"
#include "../logical_block/disintegration_shots.hpp"
#include "../logical_block/hypothesis_firing_gate.hpp"
#include "../prover.hpp"

#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

gl::StrSpan sp(const char* text) {
    return gl::StrSpan(text, static_cast<int32_t>(std::strlen(text)));
}

const std::string kAnchorLayer = "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])";
const std::string kAnchor = "(AnchorFTA[1,2,3,4,5,6,7,8])";

/// The lemma text: the anchor layer, one layer per premise, the head.
std::string lemma(const std::vector<std::pair<std::string, std::string>>& layers, const std::string& head) {
    std::string text = kAnchorLayer;
    for (const auto& layer : layers) text += "(>[" + layer.first + "]" + layer.second;
    text += head;
    text += std::string(layers.size() + 1, ')');
    return text;
}

/// X*'s head, compiled: the products 16..19 and the sums 20, 21 of
/// a = 9, b = 10, c = 12, d = 13 with w = 15.
std::string xStarHead(gl::tests::ProverFixture& ea) {
    const std::string out = ea.structuralCompiler.compileExpression(
        "!(>[16](in3[9,12,16,5])(>[17](in3[9,13,17,5])(>[18](in3[10,12,18,5])(>[19](in3[10,13,19,5])"
        "(>[20](in3[16,17,20,4])(>[21](in3[18,19,21,4])!(in3[15,21,20,4])))))))");
    ea.definitions.syncStaticImage();
    return out;
}

/// X* with its first bracket and its head replaceable.
std::string xStar(const std::string& head, const std::string& first = "(residual[9,10,11,4])") {
    return lemma({ { "9,10,11", first }, { "12,13,14", "(in3[12,13,14,4])" }, { "15", "(in3[11,14,15,5])" } }, head);
}

/// @p compact with every argument mapped through @p values (an argument
/// without an entry stays).
std::string instantiate(const std::string& compact, const std::map<std::string, std::string>& values) {
    const std::size_t open = compact.find('[');
    std::string text = compact.substr(0, open + 1);
    const std::vector<std::string> arguments = ce::getArgs(compact);
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        if (i > 0) text += ",";
        const auto it = values.find(arguments[i]);
        text += it == values.end() ? arguments[i] : it->second;
    }
    return text + "])";
}

/// X*'s head on A4's goal-block facts: a = c = r = 9, b = d = q = 10,
/// w = t·b = 13 (the twin swaps c and d).
std::string a4Instance(const std::string& head, bool twin = false) {
    return instantiate(head, { { "12", twin ? "10" : "9" }, { "13", twin ? "9" : "10" }, { "15", "13" } });
}

bool analyze(const gl::tests::ProverFixture& ea, const std::string& rule, gl::BracketLemma& out) {
    return gl::analyzeBracketLemma(gl::StrSpan(rule), ea.definitions, gl::StrSpan(ea.anchorInfo.name), out);
}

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
    /// A firing record of @p rule concluding @p head at @p scope from
    /// @p premises known at main.
    gl::FiringRecord record(const std::string& rule, const std::string& head,
                            const std::vector<std::string>& premises, const std::string& scope = "main") {
        gl::FiringRecord r;
        r.isMarker = false;
        r.rplExpr2 = s(head);
        r.validityName = s(scope);
        const int levels[1] = { 0 };
        r.levels = gl::SealedSpan<int>::copyFrom(pages, levels, 1);
        r.originTag = s("implication");
        std::vector<gl::SealedExpressionWithValidity> deps;
        deps.push_back(gl::SealedExpressionWithValidity{ s(rule), s("main") });
        for (const std::string& p : premises) deps.push_back(gl::SealedExpressionWithValidity{ s(p), s("main") });
        r.originDeps = gl::SealedSpan<gl::SealedExpressionWithValidity>::copyFrom(
            pages, deps.data(), static_cast<int32_t>(deps.size()));
        r.alreadyKnown = false;
        return r;
    }
};

/// A statement known at main: a registry row, its key and level 0.
void knowAtMain(gl::Memory& mb, const std::string& text) {
    mb.intEncodedStatements.push_back(gl::encodeExpression(gl::EncodedExpression(text, std::string("main")),
        mb.nameMap));
    const gl::NameId id = mb.nameMap.encode(text);
    const int level = 0;
    mb.intKnownStatements.insert(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, gl::StatementFlags{ true, false });
    mb.intStatementLevelsMap.assignSet(gl::StatementKey{ id, gl::NameMap::MAIN_ID }, &level, 1);
}

/// A goal block below the anchor block, holding facts at main: a block of a
/// direct proof, below a root, as the grid's premise-chain walk creates one
/// (D-778).
struct DirectBlock {
    gl::Memory root;
    gl::Memory anchorBlock;
    gl::Memory mb;
    explicit DirectBlock(const std::vector<std::string>& facts) {
        anchorBlock.parentMemory = &root;
        anchorBlock.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
        anchorBlock.directProofBlock = true;
        mb.parentMemory = &anchorBlock;
        mb.setExprKey("(in3[11,12,13,5])");
        mb.directProofBlock = true;
        for (const std::string& fact : facts) knowAtMain(mb, fact);
    }
};

/// Clears the process-wide demand-built registry on entry and exit.
struct DemandRegistryGuard {
    DemandRegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
    ~DemandRegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
};


/// A4's goal-block facts (r = 9, q = 10, t = 11, b = 12, c = 13).
const std::vector<std::string> kA4Facts = { kAnchor, "(in[9,1])", "(in[10,1])", "(in[11,1])", "(in[12,1])",
    "(in[13,1])", "(in[14,1])", "(in[15,1])", "(residual[9,10,11,4])", "(in3[9,10,12,4])", "(in3[11,12,13,5])",
    "(in3[9,9,14,5])", "(in3[10,10,15,5])" };

/// The four facts of X*'s firing on A4's goal block (the twin reads the sum
/// as q + r).
std::vector<std::string> a4Firing(bool twin = false) {
    return { kAnchor, "(in3[11,12,13,5])", twin ? "(in3[10,9,12,4])" : "(in3[9,10,12,4])",
             "(residual[9,10,11,4])" };
}

}

TEST(bracket_opening, is_numbered_existence_name_reads_existence_and_digits) {
    ASSERT_TRUE(gl::isNumberedExistenceName(sp("existence1")));
    ASSERT_TRUE(gl::isNumberedExistenceName(sp("existence57")));
    ASSERT_FALSE(gl::isNumberedExistenceName(sp("existence")));
    ASSERT_FALSE(gl::isNumberedExistenceName(sp("existences1")));
    ASSERT_FALSE(gl::isNumberedExistenceName(sp("existence1a")));
    ASSERT_FALSE(gl::isNumberedExistenceName(sp("preorder")));
    ASSERT_FALSE(gl::isNumberedExistenceName(sp("Existence1")));
}

TEST(bracket_opening, analyze_accepts_the_bracket_lemma_x_star) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string head = xStarHead(ea);
    ASSERT_TRUE(head.rfind("(existence", 0) == 0);
    const std::string rule = xStar(head);
    gl::BracketLemma parsed;
    ASSERT_TRUE(analyze(ea, rule, parsed));
    ASSERT_EQ(parsed.textSpan().toStdString(), rule);
    ASSERT_EQ(parsed.anchorPremise, 0);
    // The brackets: a − b = u (residual) and c + d = v; then u·v = w.
    ASSERT_EQ(parsed.fragment[0].premise, 1);
    ASSERT_EQ(parsed.fragment[1].premise, 2);
    ASSERT_EQ(parsed.fragment[2].premise, 3);
    ASSERT_FALSE(parsed.fragmentSum[0]);
    ASSERT_TRUE(parsed.fragmentSum[1]);
    ASSERT_EQ(parsed.sliceSpan(parsed.head).toStdString(), head);
    // Fifteen bound variables: the eight slots, then a, b, u, c, d, v, w.
    ASSERT_EQ(parsed.boundCount, 15);
    for (int32_t b = 0; b < 8; ++b) ASSERT_TRUE(parsed.slot[b]);
    for (int32_t b = 8; b < 15; ++b) ASSERT_FALSE(parsed.slot[b]);
    ASSERT_EQ(parsed.sliceSpan(parsed.bound[parsed.fragment[2].output]).toStdString(), std::string("15"));
}

TEST(bracket_opening, analyze_marks_both_sums_of_the_plus_form) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    gl::BracketLemma parsed;
    ASSERT_TRUE(analyze(ea, xStar(xStarHead(ea), "(in3[9,10,11,4])"), parsed));
    ASSERT_TRUE(parsed.fragmentSum[0]);
    ASSERT_TRUE(parsed.fragmentSum[1]);
}

TEST(bracket_opening, analyze_rejects_every_other_shape) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const std::string head = xStarHead(ea);
    gl::BracketLemma parsed;
    // An operator head, a named head, a negated existence head.
    ASSERT_FALSE(analyze(ea, xStar("(in3[15,9,10,4])"), parsed));
    ASSERT_FALSE(analyze(ea, xStar("(preorder[1,5,9,15])"), parsed));
    ASSERT_FALSE(analyze(ea, xStar("!" + head), parsed));
    // A fifth premise.
    ASSERT_FALSE(analyze(ea, lemma({ { "9,10,11", "(residual[9,10,11,4])" }, { "12,13,14", "(in3[12,13,14,4])" },
        { "15", "(in3[11,14,15,5])" }, { "16", "(in3[9,12,16,5])" } }, head), parsed));
    // A typing in place of the product of the brackets.
    ASSERT_FALSE(analyze(ea, lemma({ { "9,10,11", "(residual[9,10,11,4])" }, { "12,13,14", "(in3[12,13,14,4])" },
        { "15", "(in[15,1])" } }, head), parsed));
    // Brackets sharing an input: three lemma inputs.
    ASSERT_FALSE(analyze(ea, lemma({ { "9,10,11", "(residual[9,10,11,4])" }, { "13,14", "(in3[9,13,14,4])" },
        { "15", "(in3[11,14,15,5])" } }, head), parsed));
    // A third premise over an input instead of the second bracket's output.
    ASSERT_FALSE(analyze(ea, lemma({ { "9,10,11", "(residual[9,10,11,4])" }, { "12,13,14", "(in3[12,13,14,4])" },
        { "15", "(in3[11,13,15,5])" } }, head), parsed));
    // No anchor premise; no implication.
    ASSERT_FALSE(analyze(ea, "(>[9,10,11](residual[9,10,11,4])(>[12,13,14](in3[12,13,14,4])(>[15](in3[11,14,15,5])"
        "(>[1,2,3,4,5,6,7,8](in3[1,2,3,4])" + head + "))))", parsed));
    ASSERT_FALSE(analyze(ea, head, parsed));
}

TEST(bracket_opening, registry_adds_each_text_once_and_finds_it) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::tests::BracketLemmaRegistryGuard guard;
    gl::BracketLemmaRegistry& registry = gl::BracketLemmaRegistry::instance();
    gl::BracketLemma parsed;
    const std::string rule = xStar(xStarHead(ea));
    ASSERT_TRUE(analyze(ea, rule, parsed));
    ASSERT_EQ(registry.count(), 0);
    ASSERT_EQ(registry.find(gl::StrSpan(rule)), -1);
    ASSERT_TRUE(registry.add(parsed));
    ASSERT_FALSE(registry.add(parsed));
    ASSERT_EQ(registry.count(), 1);
    ASSERT_EQ(registry.find(gl::StrSpan(rule)), 0);
    ASSERT_EQ(registry.at(0).textSpan().toStdString(), rule);
    ASSERT_EQ(registry.find(sp("(>[1](in[1,1])(in[1,1]))")), -1);
}

TEST(bracket_opening, the_registry_grows_past_its_inline_records) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::tests::BracketLemmaRegistryGuard guard;
    gl::BracketLemmaRegistry& registry = gl::BracketLemmaRegistry::instance();
    const std::string head = xStarHead(ea);
    std::vector<std::string> rules;
    for (int32_t k = 0; k < gl::kBracketInlineLemmas + 3; ++k) {
        // Each lemma names the product of its brackets differently.
        const std::string w = std::to_string(30 + k);
        rules.push_back(lemma({ { "9,10,11", "(residual[9,10,11,4])" }, { "12,13,14", "(in3[12,13,14,4])" },
            { w, "(in3[11,14," + w + ",5])" } }, head));
        gl::BracketLemma parsed;
        ASSERT_TRUE(analyze(ea, rules.back(), parsed));
        ASSERT_TRUE(registry.add(parsed));
    }
    ASSERT_EQ(registry.count(), gl::kBracketInlineLemmas + 3);
    for (int32_t k = 0; k < static_cast<int32_t>(rules.size()); ++k) {
        ASSERT_EQ(registry.find(gl::StrSpan(rules[k])), k);
        ASSERT_EQ(registry.at(k).textSpan().toStdString(), rules[k]);
    }
}

TEST(bracket_opening, record_registers_a_bracket_lemma_once) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::tests::BracketLemmaRegistryGuard guard;
    const std::string rule = xStar(xStarHead(ea));
    ASSERT_EQ(ea.bracketOpeningProcessor.recordBracketLemma(gl::StrSpan(rule)), 0);
    ASSERT_EQ(ea.bracketOpeningProcessor.recordBracketLemma(gl::StrSpan(rule)), 0);
    ASSERT_EQ(gl::BracketLemmaRegistry::instance().count(), 1);
    ASSERT_EQ(ea.bracketOpeningProcessor.recordBracketLemma(sp("(>[1](in[1,1])(in[1,1]))")), -1);
    ASSERT_EQ(gl::BracketLemmaRegistry::instance().count(), 1);
}

// In a join batch a premise that is an equality of one name with itself holds
// by reflexivity at the root of the demand scope's chain: the instance is
// built without a statement for it and its history cites the equality at
// main; one statement may stand for two premises, as in the join. A hash
// batch refuses both: the equality is an unknown premise, the repeated one a
// diagonal (D-864). An equality of two names needs its
// statement in either batch.
TEST(bracket_opening, a_join_batch_builds_a_reflexive_premise_and_a_repeated_one) {
    for (const bool joinBatch : { false, true }) {
        gl::tests::ProverFixture ea(std::string("FTA"));
        const DemandRegistryGuard demandGuard;
        ea.parameters.trackHistory = true;
        ea.parameters.inference_engine = joinBatch ? gl::InferenceEngine::join : gl::InferenceEngine::hash;
        DirectBlock block(kA4Facts);
        gl::Memory& mb = block.mb;
        const std::string rule = kAnchorLayer + "(>[16](in[16,1])(>[17](=[16,17])(in3[16,17,16,4])))";
        const std::string carrier = "(implication18[])";
        knowAtMain(mb, carrier);
        mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(gl::StrSpan(rule)),
                                                         mb.lbStateInterner.encode(sp("main")) });
        const gl::NameId child = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
        const std::string childName = mb.nameMap.decodeView(child).toStdString();
        ASSERT_EQ(mb.nameMap.lookup(sp("(=[9,9])")), 0);
        std::vector<gl::StrSpan> premises = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in[9,1])"), sp("(=[9,9])") };
        int32_t missing = -1;
        const int32_t before = mb.sameIterationInternalMail.statements_.count();
        const gl::DemandBuildResult reflexive = ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(rule),
            gl::StrSpan(carrier), premises.data(), 3, sp("(in3[9,9,9,4])"), gl::StrSpan(childName),
            mb.sameIterationInternalMail, missing);
        if (joinBatch) {
            // The instance goes to the block's internal mail, as a firing would,
            // with its history line.
            ASSERT_TRUE(reflexive == gl::DemandBuildResult::Built);
            ASSERT_EQ(mb.sameIterationInternalMail.statements_.count(), before + 1);
            const gl::Mail mailSnap = gl::makeHeapMail(mb.sameIterationInternalMail, mb.nameMap,
                mb.originInterner);
            const auto entry = mailSnap.exprOriginMap.find(gl::ExpressionWithValidity("(in3[9,9,9,4])", "main"));
            ASSERT_TRUE(entry != mailSnap.exprOriginMap.end());
            ASSERT_EQ(entry->second.size(), std::size_t{ 1 });
            ASSERT_EQ(entry->second[0].second.size(), std::size_t{ 4 });
            bool citesReflexivity = false;
            for (const auto& dependency : entry->second[0].second)
                citesReflexivity = citesReflexivity
                    || (dependency.original == "(=[9,9])" && dependency.validityName == "main");
            ASSERT_TRUE(citesReflexivity);
        } else {
            ASSERT_TRUE(reflexive == gl::DemandBuildResult::Untyped);
            ASSERT_EQ(missing, 2);
        }
        // An equality of two names is not reflexive: without its statement the
        // instance is refused.
        premises[2] = sp("(=[9,10])");
        ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(rule), gl::StrSpan(carrier),
            premises.data(), 3, sp("(in3[9,10,9,4])"), gl::StrSpan(childName), mb.sameIterationInternalMail,
            missing) == gl::DemandBuildResult::Untyped);
        ASSERT_EQ(missing, 2);
        // One statement standing for two premises.
        const std::vector<gl::StrSpan> repeated = { sp("(AnchorFTA[1,2,3,4,5,6,7,8])"), sp("(in[10,1])"),
            sp("(in[10,1])") };
        const std::string twice = kAnchorLayer + "(>[16](in[16,1])(>[17](in[17,1])(in3[16,17,16,4])))";
        mb.expandedImplications.mint(gl::LbStatePairKey{ mb.lbStateInterner.encode(gl::StrSpan(twice)),
                                                         mb.lbStateInterner.encode(sp("main")) });
        ASSERT_TRUE(ea.rejectedSourceReplay.buildRuleInstance(mb, gl::StrSpan(twice), gl::StrSpan(carrier),
            repeated.data(), 3, sp("(in3[10,10,10,4])"), sp("main"), mb.sameIterationInternalMail, missing)
            == (joinBatch ? gl::DemandBuildResult::Built : gl::DemandBuildResult::Diagonal));
        if (joinBatch) ASSERT_TRUE(mb.nameMap.lookup(sp("(in3[10,10,10,4])")) != 0);
    }
}

TEST(bracket_opening, bind_facts_to_the_anchor_premise_and_catcher) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    gl::BracketLemma parsed;
    ASSERT_TRUE(analyze(ea, xStar(xStarHead(ea)), parsed));
    const std::vector<std::string> facts = a4Firing();
    gl::StrSpan spans[4];
    for (int32_t i = 0; i < 4; ++i) spans[i] = gl::StrSpan(facts[i]);
    gl::StrSpan values[gl::kBracketBoundCap];
    ASSERT_TRUE(gl::bindBracketFacts(parsed, spans, 4, values));
    // a, b, u, c, d, v, w = 9, 10, 11, 9, 10, 12, 13: two variables may share
    // a value in canonical facts.
    const char* expected[7] = { "9", "10", "11", "9", "10", "12", "13" };
    for (int32_t b = 0; b < 7; ++b) ASSERT_EQ(values[8 + b].toStdString(), std::string(expected[b]));
    // A fact that instantiates no premise binds nothing.
    spans[1] = sp("(in3[11,12,13,4])");
    ASSERT_FALSE(gl::bindBracketFacts(parsed, spans, 4, values));
}

TEST(bracket_opening, bracket_text_orders_the_addition_inputs) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    gl::BracketLemma parsed;
    const std::string rule = xStar(xStarHead(ea));
    ASSERT_TRUE(analyze(ea, rule, parsed));
    const auto text = [&](const std::vector<std::string>& facts) {
        gl::StrSpan spans[4];
        for (int32_t i = 0; i < 4; ++i) spans[i] = gl::StrSpan(facts[i]);
        gl::StrSpan values[gl::kBracketBoundCap];
        ASSERT_TRUE(gl::bindBracketFacts(parsed, spans, 4, values));
        char out[gl::kBracketRecordCap];
        return std::string(out, static_cast<std::size_t>(gl::bracketText(parsed, values, out, gl::kBracketRecordCap)));
    };
    const std::string first = text(a4Firing());
    ASSERT_EQ(first, rule + "|1,2,3,4,5,6,7,8,9,10,11,10,9,12,13");
    // The commuted sum q + r is the same bracket.
    ASSERT_EQ(text(a4Firing(true)), first);
    // The residual's inputs keep their order: r − q is no q − r.
    ASSERT_NE(text({ kAnchor, "(in3[11,12,13,5])", "(in3[9,10,12,4])", "(residual[10,9,11,4])" }), first);
}

namespace {

/// A4 as ENT2 supplies it: residual(r, q) = t, r + q = b, t·b = c, r·r = d,
/// q·q = e give c + e = d (r = 9, q = 10).
const std::string kA4 = lemma({ { "9,10,11", "(residual[9,10,11,4])" }, { "12", "(in3[9,10,12,4])" },
    { "13", "(in3[11,12,13,5])" }, { "14", "(in3[9,9,14,5])" }, { "15", "(in3[10,10,15,5])" } },
    "(in3[13,15,14,4])");

/// A4's grid below the fixture's root: its premise chain (the anchor block
/// first, the goal block last) and the goal block's children, the weak
/// induction step and zero blocks on r and q and both contradiction blocks.
struct A4Grid {
    std::vector<gl::Memory*> chain;
    std::vector<gl::Memory*> stepBlocks;
    std::vector<gl::Memory*> zeroBlocks;
    std::vector<gl::Memory*> contradictionBlocks;
    explicit A4Grid(gl::tests::ProverFixture& ea) {
        ea.parameters.weak_induction = true;
        ea.parameters.strong_induction = false;
        ea.parameters.try_contradiction = true;
        ea.parameters.try_contradiction_negated_head = true;
        ea.proofGridBuilder.addTheoremToMemory(kA4, ea.body, 0, false, ea.globalDependencies);
        gl::Memory* block = &ea.body;
        for (const char* key : { "(AnchorFTA[1,2,3,4,5,6,7,8])", "(residual[9,10,11,4])", "(in3[9,10,12,4])",
                                 "(in3[11,12,13,5])", "(in3[9,9,14,5])", "(in3[10,10,15,5])" }) {
            block = ea.simpleMapStore.findChild(block, std::string(key));
            ASSERT_TRUE(block != nullptr);
            chain.push_back(block);
        }
        ea.simpleMapStore.forEachChild(chain.back(), [&](const gl::StrSpan&, gl::Memory* child) {
            if (child->weakStepBlock) stepBlocks.push_back(child);
            else if (child->isPartOfRecursion) zeroBlocks.push_back(child);
            else if (child->primedForContradiction) contradictionBlocks.push_back(child);
            else ASSERT_TRUE(false && "A4Grid: the goal block's children are induction and contradiction blocks");
        });
    }
};

}

// The grid's premise-chain walk marks the premise blocks and the goal block
// as blocks of a direct proof. The root, the induction step and zero blocks
// and the contradiction blocks are none, and neither is a marked block below
// an induction block or a block outside the grid (D-778).
TEST(bracket_opening, the_grid_marks_the_blocks_of_a_direct_proof) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const A4Grid grid(ea);
    ASSERT_FALSE(ea.body.directProofBlock);
    ASSERT_FALSE(gl::BracketOpeningProcessor::directProofChain(ea.body));
    for (gl::Memory* block : grid.chain) {
        ASSERT_TRUE(block->directProofBlock);
        ASSERT_TRUE(gl::BracketOpeningProcessor::directProofChain(*block));
    }
    ASSERT_EQ(grid.stepBlocks.size(), std::size_t{ 2 });
    ASSERT_EQ(grid.zeroBlocks.size(), std::size_t{ 2 });
    ASSERT_EQ(grid.contradictionBlocks.size(), std::size_t{ 2 });
    for (const std::vector<gl::Memory*>* kind : { &grid.stepBlocks, &grid.zeroBlocks, &grid.contradictionBlocks })
        for (gl::Memory* block : *kind) {
            ASSERT_FALSE(block->directProofBlock);
            ASSERT_FALSE(gl::BracketOpeningProcessor::directProofChain(*block));
        }
    // The whole chain decides: a marked block below an induction block is no
    // block of a direct proof, and neither is a block without a parent.
    gl::Memory below;
    below.parentMemory = grid.stepBlocks[0];
    below.setExprKey("(in3[9,10,12,4])");
    below.directProofBlock = true;
    ASSERT_FALSE(gl::BracketOpeningProcessor::directProofChain(below));
    gl::Memory store;
    store.setExprKey("TheoremStore_0");
    ASSERT_FALSE(gl::BracketOpeningProcessor::directProofChain(store));
}

// The install door installs a bracket lemma as an ordinary rule only in a
// block of a direct proof. A4's goal block holds X* in its hash memory with
// a carrier record. Its induction step and zero blocks and its contradiction
// blocks hold X* (its history and its pair) without installing it
// (D-881, D-778).
TEST(bracket_opening, the_install_door_installs_a_bracket_lemma_only_in_a_direct_proof) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::tests::BracketLemmaRegistryGuard guard;
    const std::string rule = xStar(xStarHead(ea));
    const A4Grid grid(ea);
    const std::string carrier = "(implication174[])";
    const int levels[1] = { 0 };
    // X* arrives as every theorem does: mailed, at main.
    const auto install = [&](gl::Memory& mb) {
        ea.compactRuleProcessor.installExpandedImplication(mb, gl::StrSpan(rule), sp("main"),
            gl::StrSpan(carrier), 3, 0, levels, 1, gl::StrSpan(carrier), sp("main"));
    };
    const auto held = [&](gl::Memory& mb) {
        const int32_t textId = mb.lbStateInterner.lookup(gl::StrSpan(rule));
        const int32_t mainId = mb.lbStateInterner.lookup(sp("main"));
        return textId != 0 && mainId != 0 && mb.expandedImplications.contains(gl::LbStatePairKey{ textId, mainId });
    };
    const auto carrierRecords = [&](gl::Memory& mb) -> int32_t {
        const gl::NameId carrierId = mb.nameMap.lookup(gl::StrSpan(carrier));
        if (carrierId == 0) return 0;
        const int32_t id = mb.compactExpansions.lookup(gl::packStatementKey(carrierId, gl::NameMap::MAIN_ID));
        return id == 0 ? 0 : mb.compactExpansions.runLen(id);
    };
    gl::Memory& goal = *grid.chain.back();
    install(goal);
    ASSERT_EQ(gl::BracketLemmaRegistry::instance().count(), 1);
    ASSERT_TRUE(held(goal));
    ASSERT_TRUE(goal.ruleInterner.lookup(gl::StrSpan(rule)) != 0);
    ASSERT_EQ(carrierRecords(goal), 1);
    for (const std::vector<gl::Memory*>* kind : { &grid.stepBlocks, &grid.zeroBlocks, &grid.contradictionBlocks })
        for (gl::Memory* block : *kind) {
            install(*block);
            ASSERT_TRUE(held(*block));
            ASSERT_TRUE(block->ruleInterner.lookup(gl::StrSpan(rule)) == 0);
            ASSERT_EQ(carrierRecords(*block), 0);
        }
}

// A bracket lemma's firing at main of a block of a direct proof forces its
// head and records the bracket and the head; the same bracket, the commuted
// twin included, is forced once.
TEST(bracket_opening, a_firing_at_main_of_a_direct_proof_forces_its_head_once_per_bracket) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::tests::BracketLemmaRegistryGuard guard;
    const std::string head = xStarHead(ea);
    const std::string rule = xStar(head);
    ASSERT_EQ(ea.bracketOpeningProcessor.recordBracketLemma(gl::StrSpan(rule)), 0);
    DirectBlock block(kA4Facts);
    gl::Memory& mb = block.mb;
    FiringRig rig;
    const std::string instance = a4Instance(head);
    ASSERT_TRUE(ea.bracketOpeningProcessor.forceBracketHead(mb, rig.record(rule, instance, a4Firing()),
        gl::StrSpan(instance)));
    ASSERT_EQ(mb.lbMemory.bracketsOpened.count(), 1);
    ASSERT_EQ(mb.lbMemory.bracketForcedHeads.count(), 1);
    const gl::NameId headId = mb.nameMap.lookup(gl::StrSpan(instance));
    ASSERT_TRUE(headId != 0);
    ASSERT_TRUE(mb.lbMemory.bracketForcedHeads.contains(gl::packInt32Pair(static_cast<int32_t>(headId),
        static_cast<int32_t>(gl::NameMap::MAIN_ID))));
    // The same bracket again, and its commuted twin, are not forced.
    ASSERT_FALSE(ea.bracketOpeningProcessor.forceBracketHead(mb, rig.record(rule, instance, a4Firing()),
        gl::StrSpan(instance)));
    const std::string twin = a4Instance(head, true);
    ASSERT_FALSE(ea.bracketOpeningProcessor.forceBracketHead(mb, rig.record(rule, twin, a4Firing(true)),
        gl::StrSpan(twin)));
    ASSERT_EQ(mb.lbMemory.bracketsOpened.count(), 1);
    ASSERT_EQ(mb.lbMemory.bracketForcedHeads.count(), 1);
}

// A firing below main, outside a block of a direct proof or of a rule that is
// no bracket lemma is an ordinary firing: nothing is forced or recorded.
TEST(bracket_opening, a_firing_below_main_outside_a_direct_proof_or_of_another_rule_is_not_forced) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::tests::BracketLemmaRegistryGuard guard;
    const std::string head = xStarHead(ea);
    const std::string rule = xStar(head);
    const std::string instance = a4Instance(head);
    FiringRig rig;
    DirectBlock block(kA4Facts);
    gl::Memory& mb = block.mb;
    // No lemma registered: no rule is a bracket lemma.
    ASSERT_FALSE(ea.bracketOpeningProcessor.forceBracketHead(mb, rig.record(rule, instance, a4Firing()),
        gl::StrSpan(instance)));
    ASSERT_EQ(ea.bracketOpeningProcessor.recordBracketLemma(gl::StrSpan(rule)), 0);
    ASSERT_FALSE(ea.bracketOpeningProcessor.forceBracketHead(mb,
        rig.record("(>[1](in[1,1])(in[1,1]))", instance, a4Firing()), gl::StrSpan(instance)));
    for (const char* payload : { "ordis_(or2[9,10])_((=[9,10]))", "contradiction_!(in3[13,15,14,4])" }) {
        const gl::NameId scope = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, sp(payload));
        const std::string scopeName = mb.nameMap.decodeView(scope).toStdString();
        ASSERT_FALSE(ea.bracketOpeningProcessor.forceBracketHead(mb, rig.record(rule, instance, a4Firing(), scopeName),
            gl::StrSpan(instance)));
    }
    gl::Memory outside;
    for (const std::string& fact : kA4Facts) knowAtMain(outside, fact);
    ASSERT_FALSE(ea.bracketOpeningProcessor.forceBracketHead(outside, rig.record(rule, instance, a4Firing()),
        gl::StrSpan(instance)));
    ASSERT_EQ(mb.lbMemory.bracketsOpened.count() + mb.lbMemory.bracketForcedHeads.count(), 0);
    ASSERT_EQ(outside.lbMemory.bracketsOpened.count() + outside.lbMemory.bracketForcedHeads.count(), 0);
}

// Facts hold a forced bracket head's witness when an argument of one of them
// is recorded in `LbMemory::bracketWitnesses`; an unrecorded name, interned
// or not, is none.
TEST(bracket_opening, holds_bracket_witness_reads_the_recorded_witnesses) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    DirectBlock block(kA4Facts);
    gl::Memory& mb = block.mb;
    const gl::StrSpan facts[2] = { sp("(residual[9,10,11,4])"), sp("(in3[13,force_lev_2_7,force_lev_2_8,4])") };
    ASSERT_FALSE(gl::BracketOpeningProcessor::holdsBracketWitness(mb, facts, 2));
    mb.lbMemory.bracketWitnesses.mint(mb.nameMap.encode(sp("force_lev_2_9")));
    ASSERT_FALSE(gl::BracketOpeningProcessor::holdsBracketWitness(mb, facts, 2));
    mb.lbMemory.bracketWitnesses.mint(mb.nameMap.encode(sp("force_lev_2_8")));
    ASSERT_TRUE(gl::BracketOpeningProcessor::holdsBracketWitness(mb, facts, 2));
    ASSERT_FALSE(gl::BracketOpeningProcessor::holdsBracketWitness(mb, facts, 1));
}

// A product of a forced head's disintegration records exactly its forced
// witnesses that are no argument of the head.
TEST(bracket_opening, note_bracket_witnesses_records_only_new_forced_names) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    DirectBlock block(kA4Facts);
    gl::Memory& mb = block.mb;
    const gl::NameId minted = mb.nameMap.encode(sp("force_lev_2_7"));
    const gl::NameId inherited = mb.nameMap.encode(sp("force_lev_2_3"));
    gl::BracketOpeningProcessor::noteBracketWitnesses(mb, sp("(existence9[9,10,force_lev_2_3,13])"),
        sp("(in3[force_lev_2_3,force_lev_2_7,13,4])"));
    ASSERT_EQ(mb.lbMemory.bracketWitnesses.count(), 1);
    ASSERT_TRUE(mb.lbMemory.bracketWitnesses.contains(minted));
    ASSERT_FALSE(mb.lbMemory.bracketWitnesses.contains(inherited));
    // Idempotent; a product without forced names records nothing.
    gl::BracketOpeningProcessor::noteBracketWitnesses(mb, sp("(existence9[9,10,force_lev_2_3,13])"),
        sp("(in3[force_lev_2_3,force_lev_2_7,13,4])"));
    gl::BracketOpeningProcessor::noteBracketWitnesses(mb, sp("(existence9[9,10,13])"), sp("(in3[9,10,12,4])"));
    ASSERT_EQ(mb.lbMemory.bracketWitnesses.count(), 1);
}

// The door asks for a forced bracket head by its raw id, at status 0 and at
// main.
TEST(bracket_opening, forced_bracket_head_reads_status_scope_and_record) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    DirectBlock block(kA4Facts);
    gl::Memory& mb = block.mb;
    const gl::NameId head = mb.nameMap.encode(sp("(existence9[9,10,13])"));
    ASSERT_FALSE(gl::BracketOpeningProcessor::forcedBracketHead(mb, head, gl::NameMap::MAIN_ID, 0));
    mb.lbMemory.bracketForcedHeads.mint(gl::packInt32Pair(static_cast<int32_t>(head),
        static_cast<int32_t>(gl::NameMap::MAIN_ID)));
    ASSERT_TRUE(gl::BracketOpeningProcessor::forcedBracketHead(mb, head, gl::NameMap::MAIN_ID, 0));
    ASSERT_FALSE(gl::BracketOpeningProcessor::forcedBracketHead(mb, head, gl::NameMap::MAIN_ID, 1));
    const gl::NameId child = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("child"));
    ASSERT_FALSE(gl::BracketOpeningProcessor::forcedBracketHead(mb, head, child, 0));
    const gl::NameId other = mb.nameMap.encode(sp("(existence9[9,10,14])"));
    ASSERT_FALSE(gl::BracketOpeningProcessor::forcedBracketHead(mb, other, gl::NameMap::MAIN_ID, 0));
}

// A firing whose facts hold a witness a forced bracket head minted is not
// forced: a bracket of an opening's own outputs is no new bracket.
TEST(bracket_opening, a_firing_on_a_bracket_witness_is_not_forced) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::tests::BracketLemmaRegistryGuard guard;
    const std::string head = xStarHead(ea);
    const std::string rule = xStar(head);
    ASSERT_EQ(ea.bracketOpeningProcessor.recordBracketLemma(gl::StrSpan(rule)), 0);
    DirectBlock block(kA4Facts);
    gl::Memory& mb = block.mb;
    mb.lbMemory.bracketWitnesses.mint(mb.nameMap.encode(sp("force_lev_2_7")));
    const std::vector<std::string> facts = { kAnchor, "(in3[11,12,force_lev_2_7,5])", "(in3[9,10,12,4])",
                                             "(residual[9,10,11,4])" };
    const std::string instance = instantiate(head, { { "12", "9" }, { "13", "10" }, { "15", "force_lev_2_7" } });
    FiringRig rig;
    ASSERT_FALSE(ea.bracketOpeningProcessor.forceBracketHead(mb, rig.record(rule, instance, facts),
        gl::StrSpan(instance)));
    ASSERT_EQ(mb.lbMemory.bracketsOpened.count() + mb.lbMemory.bracketForcedHeads.count(), 0);
}

// The run of the design: X*'s firing on A4's goal-block facts forces its head;
// the absorb's status-0 deposit of the head reaches the statement door, which
// opens the six nested witnesses with force_ names, registers the opened
// form, w + y = x included, and records the six witnesses.
TEST(bracket_opening, a_forced_head_is_opened_with_force_witnesses_at_the_door) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::tests::BracketLemmaRegistryGuard guard;
    ea.parameters.trackHistory = true;
    const std::string head = xStarHead(ea);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    const std::string rule = xStar(head);
    ASSERT_EQ(ea.bracketOpeningProcessor.recordBracketLemma(gl::StrSpan(rule)), 0);
    // A block of a direct proof below the fixture's root, at level 2: forced
    // witnesses are named after the block level.
    gl::Memory mb;
    mb.parentMemory = &ea.body;
    mb.setExprKey("(AnchorFTA[1,2,3,4,5,6,7,8])");
    mb.directProofBlock = true;
    mb.level = 2;
    for (const std::string& fact : kA4Facts) knowAtMain(mb, fact);
    FiringRig rig;
    const std::string instance = a4Instance(head);
    ASSERT_TRUE(ea.bracketOpeningProcessor.forceBracketHead(mb, rig.record(rule, instance, a4Firing()),
        gl::StrSpan(instance)));
    const int levels[1] = { 0 };
    const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(instance), mb, 0, 0, levels, 1, origin, -1, -1,
        sp("main"), false);
    // Six witnesses: the four products and the two sums.
    ASSERT_EQ(mb.lbMemory.bracketWitnesses.count(), 6);
    // The last relation, w + y = x, over two of them.
    bool opened = false;
    for (const auto& entry : gl::decodeOriginMapSorted(mb.exprOriginMap, mb.originInterner)) {
        const std::string& expr = entry.first.first;
        if (expr.rfind("(in3[13,force_", 0) != 0 || entry.first.second != "main") continue;
        const std::vector<std::string> arguments = ce::getArgs(expr);
        ASSERT_EQ(arguments.size(), std::size_t{ 4 });
        ASSERT_EQ(arguments[3], std::string("4"));
        for (int32_t j = 1; j <= 2; ++j) {
            const gl::NameId id = mb.nameMap.lookup(gl::StrSpan(arguments[j]));
            ASSERT_TRUE(id != 0 && mb.lbMemory.bracketWitnesses.contains(id));
        }
        const gl::NameId exprId = mb.nameMap.lookup(gl::StrSpan(expr));
        ASSERT_TRUE(exprId != 0 && gl::StatementKnowledge::ancestorKnown(mb, exprId, gl::NameMap::MAIN_ID, true));
        opened = true;
    }
    ASSERT_TRUE(opened);
}

TEST(bracket_opening, lemma_bound_index_and_registry_multi_entry_and_clear) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::tests::BracketLemmaRegistryGuard guard;
    const std::string head = xStarHead(ea);
    const std::string ruleA = xStar(head);
    const std::string ruleB = xStar(head, "(in3[9,10,11,5])");
    gl::BracketLemma parsedA;
    ASSERT_TRUE(gl::analyzeBracketLemma(gl::StrSpan(ruleA), ea.definitions, sp("AnchorFTA"), parsedA));
    ASSERT_EQ(parsedA.boundIndex(sp("1")), 0);
    ASSERT_EQ(parsedA.boundIndex(sp("15")), parsedA.boundCount - 1);
    ASSERT_EQ(parsedA.boundIndex(sp("missing")), -1);

    auto& registry = gl::BracketLemmaRegistry::instance();
    ASSERT_EQ(registry.count(), 0);
    ASSERT_TRUE(registry.add(parsedA));
    ASSERT_FALSE(registry.add(parsedA));
    ASSERT_EQ(registry.find(gl::StrSpan(ruleA)), 0);
    ASSERT_EQ(registry.find(gl::StrSpan(ruleB)), -1);
    ASSERT_EQ(registry.at(0).boundCount, parsedA.boundCount);

    gl::BracketLemma parsedB;
    ASSERT_TRUE(gl::analyzeBracketLemma(gl::StrSpan(ruleB), ea.definitions, sp("AnchorFTA"), parsedB));
    ASSERT_TRUE(registry.add(parsedB));
    ASSERT_EQ(registry.count(), 2);
    ASSERT_EQ(registry.find(gl::StrSpan(ruleB)), 1);
    gl::tests::BracketLemmaRegistryFixture::clear();
    ASSERT_EQ(registry.count(), 0);
    ASSERT_EQ(registry.find(gl::StrSpan(ruleA)), -1);
}

TEST(bracket_opening, exp28_wave6_tail_cleanup_contract) {
    // 1. gl::scopeClosedOrQueued
    gl::Memory mb;
    const gl::NameId openId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("open_child"));
    const gl::NameId wipedId = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("wiped_child"));
    const gl::NameId queuedParent = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, sp("queued_parent"));
    const gl::NameId queuedChild = mb.nameMap.encodePush(queuedParent, sp("nested"));
    mb.intValidityNamesToFilter.mint(wipedId);
    mb.pendingWipeScopes.mint(queuedParent);
    ASSERT_FALSE(gl::scopeClosedOrQueued(mb, 0));
    ASSERT_FALSE(gl::scopeClosedOrQueued(mb, openId));
    ASSERT_TRUE(gl::scopeClosedOrQueued(mb, wipedId));
    ASSERT_TRUE(gl::scopeClosedOrQueued(mb, queuedParent));
    ASSERT_TRUE(gl::scopeClosedOrQueued(mb, queuedChild));

    // 2. HypothesisFiringGate::bindFiring with firstRuleAtomOut + caughtOnPath
    const gl::StrSpan rule = sp("(>[1,2](in3[1,2,u_n,+])!(eq[1,2]))");
    const gl::StrSpan premises[1] = { sp("(in3[rec,1,n,+])") };
    const gl::StrSpan head = sp("!(eq[rec,1])");
    gl::HypothesisFiringGate::Binding b1, b2, bMiss;
    gl::HypothesisFiringGate::Atom firstAtom, missAtom;
    ASSERT_TRUE(gl::HypothesisFiringGate::bindFiring(rule, premises, 1, head, b1));
    ASSERT_TRUE(gl::HypothesisFiringGate::bindFiring(rule, premises, 1, head, b2, &firstAtom));
    ASSERT_EQ(b1.count, b2.count);
    ASSERT_TRUE(gl::equalSpans(b1.valueOf(sp("1")), b2.valueOf(sp("1"))));
    ASSERT_TRUE(gl::equalSpans(b1.valueOf(sp("2")), b2.valueOf(sp("2"))));
    ASSERT_FALSE(gl::HypothesisFiringGate::bindFiring(rule, premises, 1, sp("(eq[rec,1])"), bMiss, &missAtom));
    ASSERT_TRUE(gl::equalSpans(missAtom.predicate, sp("in3")));
    ASSERT_FALSE(firstAtom.negated);
    ASSERT_TRUE(gl::equalSpans(firstAtom.predicate, sp("in3")));
    ASSERT_EQ(firstAtom.argCount, 4);
    ASSERT_TRUE(gl::equalSpans(firstAtom.args[2], sp("u_n")));
    ASSERT_TRUE(gl::HypothesisFiringGate::caughtOnPath(sp("main_boundary_is_c1_a_b"), sp("c1"), sp("a"), sp("b")));
    ASSERT_TRUE(gl::HypothesisFiringGate::caughtOnPath(
        sp("main_boundary_is_c1_a_b_boundary_sub"), sp("c1"), sp("a"), sp("b")));
    ASSERT_FALSE(gl::HypothesisFiringGate::caughtOnPath(sp("main_boundary_is_c1_a_b2"), sp("c1"), sp("a"), sp("b")));

    // 3. shotTextHasToken and isNumberedExistenceName + noteBracketWitnesses
    ASSERT_TRUE(gl::shotTextHasToken(sp("(p[alpha,beta])"), sp("alpha")));
    ASSERT_TRUE(gl::shotTextHasToken(sp("(p[alpha,beta])"), sp("beta")));
    ASSERT_FALSE(gl::shotTextHasToken(sp("(p[alphabet,gamma])"), sp("alpha")));
    ASSERT_TRUE(gl::isNumberedExistenceName(sp("existence42")));
    ASSERT_FALSE(gl::isNumberedExistenceName(sp("existence42x")));

    const gl::NameId headW = mb.nameMap.encode(sp("force_lev_0_1"));
    const gl::NameId prodW = mb.nameMap.encode(sp("force_lev_0_2"));
    gl::BracketOpeningProcessor::noteBracketWitnesses(
        mb, sp("(p[force_lev_0_1,a])"), sp("(q[force_lev_0_1,force_lev_0_2,b])"));
    ASSERT_FALSE(mb.lbMemory.bracketWitnesses.contains(headW));
    ASSERT_TRUE(mb.lbMemory.bracketWitnesses.contains(prodW));
}
