/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @brief Unit tests for the existence-implication compacts
///        (D-310): the two rules a negated
///        existence disintegrates into, `left -> !right` and
///        `right -> !left`, stored as `(implication<N>[u_…])` instances on
///        the existence's registry entry, compiled at the existence's mint,
///        round-tripped through the GL binary, and compiled right after the
///        replacement for an existence whose numbered element it renamed to
///        a public name, in a batch compile and after a load.

#include "../compiler/compact_expression_syntax.hpp"
#include "../memory.hpp"
#include <cassert>
#include <cstddef>
#include <optional>
#include <set>
#include <utility>
#include "demand_built_rule_registry_fixture.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "disintegration_processor_fixture.hpp"

#include "compiled_definition_fixture.hpp"

#include "../prover.hpp"
#include "../inference/join_firing.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

TEST(contraposition, all_covering_combinations_preserve_defining_elements) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    std::string expression = "(&(>[x,y](in2[x,y,f])(in[x,A]))(&(>[x,y](in2[x,y,f])(in[y,B]))(>[x,y](in2[x,y,f])(in2[x,y,g]))))";
    expression = ea.structuralCompiler.compileExpression(expression);
    const std::string name = gl::extractExpressionUniversalSpan(gl::StrSpan(expression)).toStdString();
    const auto originalElements = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).at(name).elements;
    ea.supportingRuleCompiler.compileContrapositionFamilies();
    const auto& owner = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).at(name);
    ASSERT_TRUE(owner.elements == originalElements);
    ASSERT_EQ(owner.contrapositives.size(), std::size_t(5));
    std::size_t singles = 0, pairs = 0, triples = 0;
    for (const auto& row : owner.contrapositives) {
        singles += row.sources.size() == 1;
        pairs += row.sources.size() == 2;
        triples += row.sources.size() == 3;
    }
    ASSERT_EQ(singles, std::size_t(1));
    ASSERT_EQ(pairs, std::size_t(3));
    ASSERT_EQ(triples, std::size_t(1));
    const auto count = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).size();
    ea.supportingRuleCompiler.compileContrapositionFamilies();
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).size(), count);
}

TEST(contraposition, supporting_families_prepare_what_a_compile_minted) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string conjunction = ea.structuralCompiler.compileExpression(
        "(&(>[x,y](in2[x,y,f])(in[x,A]))(&(>[x,y](in2[x,y,f])(in[y,B]))(>[x,y](in2[x,y,f])(in2[x,y,g]))))");
    const std::string existence = ea.structuralCompiler.compileExpression("!(>[x](in[x,a])!(in2[b,x,c]))");
    const std::string owner = gl::extractExpressionUniversalSpan(gl::StrSpan(conjunction)).toStdString();
    const std::string package = gl::extractExpressionUniversalSpan(gl::StrSpan(existence)).toStdString();
    auto& entries = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    // The conjunction is new: the compile mints it without preparing it.
    ASSERT_FALSE(entries.at(owner).contrapositionPrepared);
    // The existence is an entry the fixture's registry already prepared; its
    // package is reset to the state a fresh mint leaves.
    ASSERT_EQ(entries.at(package).category, std::string("existence"));
    ASSERT_TRUE(entries.at(package).shotsPrepared);
    const std::size_t shots = entries.at(package).shots.size();
    entries.at(package).shotsPrepared = false;
    entries.at(package).shotBinders.clear();
    entries.at(package).shotPlaceholders.clear();
    entries.at(package).shots.clear();
    ea.structuralCompiler.compileSupportingFamilies();
    ASSERT_TRUE(entries.at(owner).contrapositionPrepared);
    ASSERT_EQ(entries.at(owner).contrapositives.size(), std::size_t(5));
    ASSERT_TRUE(entries.at(package).shotsPrepared);
    ASSERT_EQ(entries.at(package).shots.size(), shots);
    for (const auto& [name, entity] : entries) {
        if (!entity.contrapositionAuxiliary && (entity.category == "and" || entity.category == "implication"))
            ASSERT_TRUE(entity.contrapositionPrepared);
        if (entity.category == "existence") ASSERT_TRUE(entity.shotsPrepared);
    }
    // Everything is prepared: a second call mints nothing.
    const auto count = entries.size();
    ea.structuralCompiler.compileSupportingFamilies();
    ASSERT_EQ(entries.size(), count);
}

TEST(contraposition, excludes_negative_typing_body_rule_only) {
    const gl::LogicalEntity excluded("implication",
        {"(in2[u_1,1,u_2])", "!(in[1,u_3])"}, "(implication90[u_1,u_2,u_3])", 3);
    ASSERT_TRUE(gl::SupportingRuleCompiler::isContrapositionTypingExclusion(excluded));
    auto candidate = excluded;
    candidate.elements[1] = "(in[1,u_3])";
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionTypingExclusion(candidate));
    candidate.elements[1] = "!(in2[1,u_3,u_2])";
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionTypingExclusion(candidate));
    candidate.elements[1] = "!(in[u_3,u_2])";
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionTypingExclusion(candidate));
    candidate.elements = {"(in2[1,2,u_1])", "!(in[1,u_2])"};
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionTypingExclusion(candidate));
    candidate.elements = {"(in2[u_1,1,u_2])", "(in[1,u_3])", "!(in[1,u_3])"};
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionTypingExclusion(candidate));
}

TEST(contraposition, excludes_public_definition_with_uncovered_premise_binder_only) {
    const gl::LogicalEntity definition("implication",
        {"(in2[1,2,u_6])", "(prime[u_1,u_2,u_3,u_4,u_5,2])"},
        "(primeseq[u_1,u_2,u_3,u_4,u_5,u_6])", 6);
    ASSERT_TRUE(gl::SupportingRuleCompiler::isContrapositionUncoveredDefinition(definition, true));
    // A generated compact of the same shape keeps the I-260 coverage assert.
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionUncoveredDefinition(definition, false));
    auto candidate = definition;
    candidate.elements[1] = "(in2[2,1,u_6])";
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionUncoveredDefinition(candidate, true));
    candidate = definition;
    candidate.category = "and";
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionUncoveredDefinition(candidate, true));
    candidate = definition;
    candidate.elements = {"(in2[1,2,u_6])", "(in[1,u_1])", "(prime[u_1,u_2,u_3,u_4,u_5,2])"};
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionUncoveredDefinition(candidate, true));
}

TEST(contraposition, primeseq_definition_prepares_no_reversal) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ea.supportingRuleCompiler.compileContrapositionFamilies();
    const auto& entity = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).at("primeseq");
    ASSERT_TRUE(entity.category == "implication");
    ASSERT_TRUE(entity.contrapositionPrepared);
    ASSERT_TRUE(entity.contrapositives.empty());
}

TEST(contraposition, excludes_self_reversing_implication_only) {
    const gl::LogicalEntity relEmpty("implication",
        {"(in2[1,2,u_1])", "!(in2[1,2,u_1])"}, "(emptyRelation[u_1])", 1);
    ASSERT_TRUE(gl::SupportingRuleCompiler::isContrapositionSelfReversal(relEmpty));

    const gl::LogicalEntity negatedPremise("implication",
        {"!(in2[1,2,u_1])", "(in2[1,2,u_1])"}, "(implication91[u_1])", 1);
    ASSERT_TRUE(gl::SupportingRuleCompiler::isContrapositionSelfReversal(negatedPremise));

    const gl::LogicalEntity unaryEmpty("implication",
        {"(in[1,u_1])", "!(in[1,u_1])"}, "(empty[u_1])", 1);
    ASSERT_TRUE(gl::SupportingRuleCompiler::isContrapositionSelfReversal(unaryEmpty));

    auto candidate = relEmpty;
    candidate.elements[1] = "(in2[1,2,u_1])";
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionSelfReversal(candidate));

    candidate = relEmpty;
    candidate.elements[1] = "!(in2[2,1,u_1])";
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionSelfReversal(candidate));

    candidate = relEmpty;
    candidate.elements[1] = "!(in[1,u_2])";
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionSelfReversal(candidate));

    candidate = relEmpty;
    candidate.category = "and";
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionSelfReversal(candidate));

    candidate = relEmpty;
    candidate.elements = {"(in2[1,2,u_1])", "(in[1,u_1])", "!(in2[1,2,u_1])"};
    ASSERT_FALSE(gl::SupportingRuleCompiler::isContrapositionSelfReversal(candidate));
}

TEST(contraposition, self_reversing_public_definition_prepares_no_reversal) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    gl::CompiledDefinitionFixture::expressionsFromConfig(ea.definitions).insert("emptyRelationTest");
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["emptyRelationTest"] =
        gl::LogicalEntity("implication", {"(in2[1,2,u_1])", "!(in2[1,2,u_1])"}, "(emptyRelationTest[u_1])", 1);
    ea.supportingRuleCompiler.compileContrapositionFamilies();
    const auto& publicEntity = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).at("emptyRelationTest");
    ASSERT_EQ(publicEntity.category, std::string("implication"));
    ASSERT_TRUE(publicEntity.contrapositionPrepared);
    ASSERT_TRUE(publicEntity.contrapositives.empty());

    const std::string anon = ea.structuralCompiler.compileExpression("(>[x,y,z](in3[x,y,z,X])!(in3[x,y,z,X]))");
    const std::string anonCore = gl::extractExpressionUniversalSpan(gl::StrSpan(anon)).toStdString();
    ea.supportingRuleCompiler.compileContrapositionFamilies();
    const auto& anonEntity = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).at(anonCore);
    ASSERT_EQ(anonEntity.category, std::string("implication"));
    ASSERT_TRUE(anonEntity.contrapositionPrepared);
    ASSERT_TRUE(anonEntity.contrapositives.empty());
}

TEST(status_gate, configured_implication_definition_is_a_rule_carrier) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ASSERT_TRUE(ea.statementMemory.isConfiguredImplicationCarrier(gl::StrSpan("(primeseq[1,4,5,6,7,9])")));
    ASSERT_FALSE(ea.statementMemory.isConfiguredImplicationCarrier(gl::StrSpan("!(primeseq[1,4,5,6,7,9])")));
    ASSERT_FALSE(ea.statementMemory.isConfiguredImplicationCarrier(gl::StrSpan("(prime[1,4,5,6,7,9])")));
    ASSERT_FALSE(ea.statementMemory.isConfiguredImplicationCarrier(gl::StrSpan("(in2[1,9,10])")));
    ASSERT_FALSE(ea.statementMemory.isConfiguredImplicationCarrier(gl::StrSpan("(implication1[1,9])")));
    ASSERT_FALSE(gl::CompactExpressionSyntax::isCompactImplicationSpan(gl::StrSpan("(primeseq[1,4,5,6,7,9])")));
}

// The registry predicate behind the rule-carrier test and the and-gates: a
// positive instance of a configured definition compiled as an implication.
TEST(compiled_definition_registry, configured_implication_is_a_positive_configured_implication) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    ASSERT_TRUE(ea.definitions.isConfiguredImplication(gl::StrSpan("(subset[1,2])")));
    ASSERT_TRUE(ea.definitions.isConfiguredImplication(gl::StrSpan("(primeseq[1,4,5,6,7,9])")));
    ASSERT_FALSE(ea.definitions.isConfiguredImplication(gl::StrSpan("!(subset[1,2])")));
    ASSERT_FALSE(ea.definitions.isConfiguredImplication(gl::StrSpan("(prime[1,4,5,6,7,9])")));
    ASSERT_FALSE(ea.definitions.isConfiguredImplication(gl::StrSpan("(in2[1,9,10])")));
    ASSERT_FALSE(ea.definitions.isConfiguredImplication(gl::StrSpan("(implication1[1,9])")));
    ASSERT_FALSE(ea.definitions.isConfiguredImplication(gl::StrSpan("(notConfiguredAnywhere[1,9])")));
}

TEST(status_gate, inherited_configured_implication_installs_its_rule) {
    gl::tests::ProverFixture ea(std::string("FTA"));
    const int levels[] = {0};
    const gl::TransientOrigin origin{true, gl::OriginTag::taskFormulation, nullptr, 0};
    const int32_t before = ((((ea.body).overallHashMemory)).originals).count();
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan("(prime[1,4,5,6,7,9])"), ea.body, 0, 3, levels, 1,
        origin, -1, -1, gl::StrSpan("main", 4), false);
    ASSERT_EQ(((((ea.body).overallHashMemory)).originals).count(), before);
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan("(primeseq[1,4,5,6,7,9])"), ea.body, 0, 3, levels, 1,
        origin, -1, -1, gl::StrSpan("main", 4), false);
    bool installed = false;
    for (int32_t id = before + 1; id <= ((((ea.body).overallHashMemory)).originals).count(); ++id) {
        const auto view = gl::viewIdVecKey(((((ea.body).overallHashMemory)).originals).inner().keyAt(id));
        if (view.count() != 2) continue;
        installed = installed
            || (((ea.body).ruleInterner).decode(view.idAt(0)) == "(in2[1,2,u_9])"
                && ((ea.body).ruleInterner).decode(view.idAt(1)) == "(prime[u_1,u_4,u_5,u_6,u_7,2])");
    }
    ASSERT_TRUE(installed);
}

TEST(contraposition, fxy_domain_group_and_hypothetical_publication_boundary) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    ea.supportingRuleCompiler.compileContrapositionFamilies();
    const auto& owner = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).at("fXY");
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    bool groupedDomain = false;
    for (const auto& row : owner.contrapositives)
        groupedDomain = groupedDomain || row.sources.size() == 2;
    ASSERT_TRUE(groupedDomain);
    const auto slot = gl::genScratchArenas().slotCount() - 1;
    auto& arena = gl::genScratchArenas().forSlot(slot);
    gl::CollectedArena collected(&arena);
    const auto before = ((ea.body).exprOriginMap).count();
    gl::tests::DisintegrationProcessorFixture::collectContrapositionProducts(ea.disintegrationProcessor, gl::StrSpan("(fXY[u_f,u_I,u_N])", 18),
        gl::StrSpan("(fXY[f,I,N])", 12), ea.body, collected, gl::StrSpan("main", 4), false);
    ASSERT_EQ(((ea.body).exprOriginMap).count(), before);
    int rules = 0;
    int groupedCarriers = 0;
    collected.forEachKey([&](gl::StrSpan key) {
        if (gl::startsWithSpan(key, "(implication", 12)) ++groupedCarriers;
        collected.forImpls(key, [&](gl::StrSpan, gl::StrSpan) { ++rules; });
    });
    ASSERT_TRUE(groupedCarriers > 0);
    ASSERT_TRUE(rules >= 2);
}

namespace {

    /// @brief Core name of a compact `(name[args])` / `!(name[args])`.
    std::string coreOf(const std::string& compact) {
        const std::size_t open = compact.find('(');
        const std::size_t bracket = compact.find('[');
        return compact.substr(open + 1, bracket - open - 1);
    }

    /// @brief Expand a compact `(implication<N>[args])` through its registry
    ///        entry exactly as the disintegrator's implication branch does:
    ///        signature tokens to the instance's arguments positionally, then
    ///        the full-bind reconstruction over the substituted elements.
    ///        Returns an empty string when the entry is missing or is not an
    ///        implication (the test asserts on it).
    std::string expandCompact(gl::tests::ProverFixture& ea,
                              const std::string& compact) {
        const gl::LogicalEntity* le =
            ea.definitions.compiledEntity(gl::StrSpan(coreOf(compact)));
        if (le == nullptr || le->category != "implication") return "";
        const std::vector<std::string> sigArgs = ce::getArgs(le->signature);
        const std::vector<std::string> instArgs = ce::getArgs(compact);
        if (sigArgs.size() != instArgs.size()) return "";
        std::map<std::string, std::string> subst;
        for (std::size_t i = 0; i < sigArgs.size(); ++i) {
            subst[sigArgs[i]] = instArgs[i];
        }
        std::vector<std::string> elems;
        for (const std::string& e : le->elements) {
            elems.push_back(ce::replaceKeysInString(e, subst));
        }
        if (elems.empty()) return "";
        const std::vector<std::string> premises(elems.begin(), elems.end() - 1);
        return gl::ImplicationBuilder::reconstructImplicationFullBind(premises, elems.back());
    }

    /// @brief The on-the-spot rule text of an existence entity's rule @p i
    ///        (the disintegrator's former construction over the registry
    ///        elements): `[0]` = left -> !right, `[1]` = right -> !left.
    std::string existenceRuleText(gl::tests::ProverFixture& ea,
                                  const gl::LogicalEntity& le,
                                  std::size_t i) {
        const std::vector<std::string> premises = { le.elements[i] };
        return gl::ImplicationBuilder::reconstructImplicationFullBind(premises,
                                                 gl::DefinitionExpansion::negate(le.elements[1 - i]));
    }

    /// @brief Mint an existence through the compiler's `!(>` branch (the
    ///        theorem-load precompile door) and return its registry name.
    std::string mintExistence(gl::tests::ProverFixture& ea, std::string text) {
        ea.structuralCompiler.precompileStructuralOperators(text);
        return coreOf(text);
    }

} // namespace

TEST(existence_implications, count_formula_named_elements_only) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const gl::LogicalEntity named("existence",
        {"(in[w1,u_1])", "(in2[w1,u_2,u_3])"}, "(existence90[u_1,u_2,u_3])", 3);
    ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(named), 2);
    // A numbered element — a generated compound, registered as a real run
    // registers it — leaves the existence without implications.
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["and2"] = gl::LogicalEntity("and",
        {"(in[u_1,u_2])", "(in[u_1,u_3])"}, "(and2[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence17"] = gl::LogicalEntity("existence",
        {"(in[w1,u_1])", "(in2[w1,u_2,u_3])"}, "(existence17[u_1,u_2,u_3])", 3);
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    const gl::LogicalEntity numbered("existence",
        {"(in[w1,u_1])", "(and2[w1,u_2,u_3])"}, "(existence91[u_1,u_2,u_3])", 3);
    ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(numbered), 0);
    const gl::LogicalEntity nested("existence",
        {"(in[w1,u_1])", "(existence17[w1,u_2,u_3])"}, "(existence92[u_1,u_2,u_3])", 3);
    ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(nested), 0);
    const gl::LogicalEntity one("existence", {"(in[w1,u_1])"}, "(existence93[u_1])", 1);
    ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(one), 0);
    const gl::LogicalEntity three("existence",
        {"(in[w1,u_1])", "(in[w1,u_2])", "(in[w1,u_3])"}, "(existence94[u_1,u_2,u_3])", 3);
    ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(three), 0);

    // Direct twin coverage for StaticLogicalEntity overload.
    auto& exprs = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    exprs["existence90"] = named;
    exprs["existence91"] = numbered;
    exprs["existence92"] = nested;
    exprs["existence93"] = one;
    exprs["existence94"] = three;
    ea.definitions.markStaticImageDirty();
    ea.definitions.syncStaticImage();
    for (const char* name : { "existence90", "existence91", "existence92", "existence93", "existence94" }) {
        const gl::LogicalEntity* hostLe = ea.definitions.compiledEntity(gl::StrSpan(name));
        const gl::StaticLogicalEntity* staticLe = ea.definitions.staticImage().compiledEntity(gl::StrSpan(name));
        ASSERT_TRUE(hostLe != nullptr && staticLe != nullptr);
        ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(*staticLe),
                  ea.existenceRuleCompiler.existenceImplicationCount(*hostLe));
    }
}

TEST(existence_implications, negated_typed_existence_expands_body_direction_only) {
    // The door instantiates only the body direction of a typed existence:
    // of the two compiled compacts, the typing direction `in[x,a] ->
    // !in2[b,x,c]` is skipped and the body direction `in2[b,x,c] -> !in[x,a]`
    // becomes the one product statement and the one rule.
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string name = mintExistence(ea, "!(>[x](in[x,a])!(in2[b,x,c]))");
    ea.definitions.syncStaticImage();
    const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(le != nullptr);
    ASSERT_EQ(static_cast<int>(le->implications.size()), 2);
    ASSERT_TRUE(ea.existenceRuleCompiler.isTypingDirectionCompact(gl::StrSpan(le->implications[0])));
    ASSERT_FALSE(ea.existenceRuleCompiler.isTypingDirectionCompact(gl::StrSpan(le->implications[1])));

    const std::vector<std::string> sigArgs = ce::getArgs(le->signature);
    std::map<std::string, std::string> subst;
    std::string inst = "!(" + name + "[";
    for (std::size_t i = 0; i < sigArgs.size(); ++i) {
        subst[sigArgs[i]] = std::to_string(9 - i);
        inst += (i ? "," : "") + std::to_string(9 - i);
    }
    inst += "])";
    const std::string typingInst = ce::replaceKeysInString(le->implications[0], subst);
    const std::string bodyInst = ce::replaceKeysInString(le->implications[1], subst);

    ea.orRuleCompiler.preMintReducedOrs();
    const int lv[1] = { 0 };
    const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
    const int32_t rulesBefore = ((((ea.body).overallHashMemory)).originals).count();
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(inst), ea.body, 0, 0, lv, 1, origin,
        -1, -1, gl::StrSpan("main", 4), false);
    ASSERT_EQ(((((ea.body).overallHashMemory)).originals).count(), rulesBefore + 1);
    ASSERT_TRUE(gl::lookupStatementFlags(((ea.body).intKnownStatements), ((ea.body).nameMap),
        gl::StrSpan(bodyInst), gl::StrSpan("main", 4)) != nullptr);
    ASSERT_TRUE(gl::lookupStatementFlags(((ea.body).intKnownStatements), ((ea.body).nameMap),
        gl::StrSpan(typingInst), gl::StrSpan("main", 4)) == nullptr);
}

TEST(existence_implications, nested_negated_existence_is_a_stored_statement_only) {
    // The D1 shape: an outer existence whose right element is a numbered
    // (nested) existence. The inner, over named predicates, keeps its two
    // compacts; the outer gets none, and its negation is registered as a
    // plain statement — no compact product, no rule.
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string inner = mintExistence(ea, "!(>[y](in[y,a])!(in2[b,y,c]))");
    const gl::LogicalEntity* innerLe = ea.definitions.compiledEntity(gl::StrSpan(inner));
    ASSERT_TRUE(innerLe != nullptr);
    ASSERT_EQ(static_cast<int>(innerLe->implications.size()), 2);
    const std::vector<std::string> innerArgs = ce::getArgs(innerLe->signature);
    ASSERT_EQ(static_cast<int>(innerArgs.size()), 3);
    // The outer binds a fresh variable z and names the inner instance over
    // it (the inner's tokens a, b, c in signature order, b := z), the D1
    // shape: the gate reads the element's core name only.
    const std::string innerInst = "(" + inner + "[a,z,c])";
    const std::string outer = mintExistence(ea, "!(>[z](in[z,a])!" + innerInst + ")");
    const gl::LogicalEntity* outerLe = ea.definitions.compiledEntity(gl::StrSpan(outer));
    ASSERT_TRUE(outerLe != nullptr);
    ASSERT_EQ(static_cast<int>(outerLe->elements.size()), 2);
    ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(*outerLe), 0);
    ASSERT_TRUE(outerLe->implications.empty());
    ea.orRuleCompiler.preMintReducedOrs();                       // the seam leaves it empty too
    ASSERT_TRUE(ea.definitions.compiledEntity(gl::StrSpan(outer))->implications.empty());

    const std::vector<std::string> outerArgs = ce::getArgs(outerLe->signature);
    std::string inst = "!(" + outer + "[";
    for (std::size_t i = 0; i < outerArgs.size(); ++i) inst += (i ? "," : "") + std::to_string(9 - i);
    inst += "])";
    const int lv[1] = { 0 };
    const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
    const int32_t rulesBefore = ((((ea.body).overallHashMemory)).originals).count();
    const int32_t rowsBefore = ((ea.body).intEncodedStatements).size();
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(inst), ea.body, 0, 0, lv, 1, origin,
        -1, -1, gl::StrSpan("main", 4), false);
    ASSERT_TRUE(gl::lookupStatementFlags(((ea.body).intKnownStatements), ((ea.body).nameMap),
        gl::StrSpan(inst), gl::StrSpan("main", 4)) != nullptr);
    ASSERT_EQ(((ea.body).intEncodedStatements).size(), rowsBefore + 1);
    ASSERT_EQ(((((ea.body).overallHashMemory)).originals).count(), rulesBefore);
}

namespace {

    /// @brief Mint an existence over two named predicates of which one does
    ///        not hold the witness, and check that it compiles to an entity
    ///        with two elements, a formula count of 0 and no compacts, also
    ///        after the closure seam.
    void expectWitnessMissingFromOneElement(const std::string& text) {
        gl::tests::ProverFixture ea(std::string("Peano"));
        const std::string name = mintExistence(ea, text);
        const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan(name));
        ASSERT_TRUE(le != nullptr);
        ASSERT_TRUE(le->category == "existence");
        ASSERT_EQ(static_cast<int>(le->elements.size()), 2);
        ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(*le), 0);
        ASSERT_TRUE(le->implications.empty());
        ea.orRuleCompiler.preMintReducedOrs();
        ASSERT_TRUE(ea.definitions.compiledEntity(gl::StrSpan(name))->implications.empty());
    }

} // namespace

TEST(existence_implications, witness_in_first_element_only_has_no_rules) {
    // The shape of `!(>[j](in2[j,k,s])!(shifter[...]))`: the rule
    // right -> !left would bind nothing, so the existence gets no rules
    // instead of stopping the compile in renameLastRemoved.
    expectWitnessMissingFromOneElement("!(>[x](in[x,a])!(in2[b,c,d]))");
}

TEST(existence_implications, witness_in_second_element_only_has_no_rules) {
    // The mirror shape: the rule left -> !right would bind nothing.
    expectWitnessMissingFromOneElement("!(>[x](in[a,b])!(in2[b,x,c]))");
}

TEST(existence_implications, witness_in_both_elements_keeps_two_rules) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string name = mintExistence(ea, "!(>[j](in2[j,k,s])!(in3[j,k,n,p]))");
    const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(le != nullptr);
    ASSERT_TRUE(le->category == "existence");
    ASSERT_EQ(static_cast<int>(le->elements.size()), 2);
    ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(*le), 2);
    ASSERT_EQ(static_cast<int>(le->implications.size()), 2);
    ASSERT_TRUE(le->implications[0] != le->implications[1]);
}

TEST(existence_implications, compacts_compiled_at_mint_expand_to_todays_rules) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string name =
        mintExistence(ea, "!(>[x](in[x,a])!(in2[b,x,c]))");
    const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(le != nullptr);
    ASSERT_TRUE(le->category == "existence");
    ASSERT_EQ(static_cast<int>(le->elements.size()), 2);
    const std::vector<std::string> sigArgs = ce::getArgs(le->signature);
    ASSERT_EQ(static_cast<int>(sigArgs.size()), 3);

    // At the mint: exactly the two rules, left -> !right then right -> !left.
    ASSERT_EQ(static_cast<int>(le->implications.size()), 2);
    for (std::size_t i = 0; i < 2; ++i) {
        const std::string& compact = le->implications[i];
        ASSERT_TRUE(compact.rfind("(implication", 0) == 0);
        // Every argument is one of the existence's tokens (u_-prefixed
        // projection), and the compact spans the full arity.
        const std::vector<std::string> args = ce::getArgs(compact);
        ASSERT_EQ(static_cast<int>(args.size()), 3);
        for (const std::string& a : args) {
            bool isToken = false;
            for (const std::string& s : sigArgs) isToken = isToken || (a == s);
            ASSERT_TRUE(isToken);
        }
        ASSERT_TRUE(expandCompact(ea, compact) == existenceRuleText(ea, *le, i));
    }
    // The two rules differ (premise and head swap).
    ASSERT_TRUE(expandCompact(ea, le->implications[0])
                != expandCompact(ea, le->implications[1]));

    // Idempotent on a registry reuse: the same entity, the same list.
    const std::string again =
        mintExistence(ea, "!(>[y](in[y,p])!(in2[q,y,r]))");
    ASSERT_TRUE(again == name);
    ASSERT_EQ(static_cast<int>(ea.definitions.compiledEntity(gl::StrSpan(name))->implications.size()), 2);
    ea.existenceRuleCompiler.compileExistenceImplications(name);
    ASSERT_TRUE(ea.definitions.compiledEntity(gl::StrSpan(name))->implications == le->implications);

    // The seam is idempotent and leaves a complete list complete.
    ea.orRuleCompiler.preMintReducedOrs();
    ASSERT_EQ(static_cast<int>(ea.definitions.compiledEntity(gl::StrSpan(name))->implications.size()), 2);
}

TEST(existence_implications, constructor_loads_only_the_binary_it_is_given) {
    namespace fs = std::filesystem;
    gl::tests::ProverFixture ea(std::string("Peano"));
    // A nested existence (outer over an instance of a minted inner one):
    // a compound no config compile produces, so its presence in a registry
    // proves the binary was read.
    const std::string inner = mintExistence(ea, "!(>[y](in[y,a])!(in2[b,y,c]))");
    const std::string outer =
        mintExistence(ea, "!(>[z](in[z,a])!(" + inner + "[a,z,c]))");
    const std::vector<std::string> expectedList =
        ea.definitions.compiledEntity(gl::StrSpan(inner))->implications;
    const fs::path dir = fs::temp_directory_path() / "gl_constructor_binary_test";
    fs::create_directories(dir);
    ea.compilationPersistence.exportCompiledExpressionsJSON(dir);
    const fs::path binPath = dir / "GL_binary_Peano.json";
    ASSERT_TRUE(fs::exists(binPath));

    // Given the file: both existences are part of the registry before the
    // core map is compiled, the inner with its implication list.
    gl::tests::ProverFixture seeded(std::string("Peano"), binPath);
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(seeded.definitions).count(inner), std::size_t(1));
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(seeded.definitions).count(outer), std::size_t(1));
    ASSERT_TRUE(seeded.definitions.compiledEntity(gl::StrSpan(inner))->implications == expectedList);

    // Without a file: nothing is read from disk, so the nested existence
    // does not exist here — the registry is the config's alone.
    gl::tests::ProverFixture fresh(std::string("Peano"));
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(fresh.definitions).count(outer), std::size_t(0));
    fs::remove(binPath);
}

TEST(existence_implications, binary_round_trip_always_writes_the_list) {
    namespace fs = std::filesystem;
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string name =
        mintExistence(ea, "!(>[x](in[x,a])!(in2[b,x,c]))");
    const std::vector<std::string> expectedList =
        ea.definitions.compiledEntity(gl::StrSpan(name))->implications;
    ASSERT_EQ(static_cast<int>(expectedList.size()), 2);

    const fs::path dir = fs::temp_directory_path() / "gl_existence_implications_test";
    fs::create_directories(dir);
    ea.compilationPersistence.exportCompiledExpressionsJSON(dir);
    const fs::path binPath = dir / "GL_binary_Peano.json";
    ASSERT_TRUE(fs::exists(binPath));

    // The key is written for every or and existence (an empty list
    // included); never for an implication / atomic entry.
    nlohmann::json root;
    {
        std::ifstream f(binPath.string());
        f >> root;
    }
    ASSERT_TRUE(root[name].contains("implications"));
    ASSERT_EQ(static_cast<int>(root[name]["implications"].size()), 2);
    for (auto it = root.begin(); it != root.end(); ++it) {
        const std::string cat = it.value().value("category", std::string());
        if (cat != "or" && cat != "existence") {
            ASSERT_FALSE(it.value().contains("implications"));
        } else {
            ASSERT_TRUE(it.value().contains("implications"));
        }
    }

    // Round trip: a fresh analyzer loads the same list verbatim.
    gl::tests::ProverFixture ea2(std::string("Peano"));
    ea2.compilationPersistence.loadGlBinary(binPath);
    const gl::LogicalEntity* le2 = ea2.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(le2 != nullptr);
    ASSERT_TRUE(le2->implications == expectedList);

    std::remove(binPath.string().c_str());
}

namespace {

    /// @brief Configure one public definition and compile its signature as
    ///        a batch compile does: the forced public registration of its
    ///        body, which retires a numbered definition with the same body.
    void defineConfiguredDefinition(gl::tests::ProverFixture& ea, const std::string& name,
                                    const std::string& parameters, int arity, const std::string& body) {
        ce::CoreExpressionConfig config;
        config.signature = "(" + name + "[" + parameters + "])";
        config.arity = arity;
        config.definition = body;
        gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions)[name] = config;
        ASSERT_EQ(ea.structuralCompiler.compileExpression(config.signature), config.signature);
    }

    /// @brief Build the state the replacement left for `carNext` in HWD3: an
    ///        outer existence minted over a numbered inner existence (count
    ///        0, so no list at the mint); then a public definition `innerPub`
    ///        with the inner existence's body, which retires the number; then
    ///        the replacement, which renames the outer's element to
    ///        `innerPub` and records the outer as renamed. Returns the outer
    ///        existence's registry name; the outer then has the count 2 and
    ///        still an empty list.
    std::string existenceRenamedByReplacement(gl::tests::ProverFixture& ea) {
        const std::string inner = mintExistence(ea, "!(>[y](in[y,a])!(in2[b,y,c]))");
        const std::string outer = mintExistence(ea, "!(>[z](in[z,a])!(" + inner + "[a,z,c]))");
        const gl::LogicalEntity* minted = ea.definitions.compiledEntity(gl::StrSpan(outer));
        ASSERT_TRUE(minted != nullptr);
        ASSERT_EQ(static_cast<int>(minted->elements.size()), 2);
        ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(*minted), 0);
        ASSERT_TRUE(minted->implications.empty());
        ASSERT_EQ(ea.compilationReuse.replacements().count(inner), std::size_t(0));

        defineConfiguredDefinition(ea, "innerPub", "a,b,c", 3, "!(>[y](in[y,a])!(in2[b,y,c]))");
        ASSERT_EQ(ea.compilationReuse.replacements().count(inner), std::size_t(1));
        ASSERT_EQ(ea.compilationReuse.replacements().at(inner).target, std::string("innerPub"));
        ea.compilationReuse.finalizeCompilationReplacements();

        ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).count(inner), std::size_t(0));
        const gl::LogicalEntity* renamed = ea.definitions.compiledEntity(gl::StrSpan(outer));
        ASSERT_TRUE(renamed != nullptr);
        bool namesPublicDefinition = false;
        for (const std::string& element : renamed->elements)
            namesPublicDefinition = namesPublicDefinition || coreOf(element) == "innerPub";
        ASSERT_TRUE(namesPublicDefinition);
        ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(*renamed), 2);
        ASSERT_TRUE(renamed->implications.empty());
        ASSERT_TRUE(ea.compilationReuse.state().renamedExistences == std::set<std::string>({outer}));
        return outer;
    }

    /// @brief The rule text @p rule with the variables of its outer binder
    ///        renamed `b1`, `b2`, … in binder order, so that two rules that
    ///        differ only in the names of their bound variables compare equal.
    std::string withoutBoundNames(const std::string& rule) {
        assert(rule.rfind("(>[", 0) == 0 && "withoutBoundNames: a rule text starts with its binder");
        const std::size_t close = rule.find(']');
        std::map<std::string, std::string> renaming;
        std::size_t start = 3;
        int count = 0;
        while (start < close) {
            std::size_t comma = rule.find(',', start);
            if (comma == std::string::npos || comma > close) comma = close;
            renaming[rule.substr(start, comma - start)] = "b" + std::to_string(++count);
            start = comma + 1;
        }
        return ce::replaceKeysInString(rule, renaming);
    }

    /// @brief A configured public definition over Peano's `in` and `in2`,
    ///        with the definition set of each slot in signature order.
    ce::CoreExpressionConfig publicDefinition(const std::string& signature, int arity, const std::string& body,
                                              const std::vector<std::string>& slotSets) {
        ce::CoreExpressionConfig config(arity, body, signature);
        for (std::size_t slot = 0; slot < slotSets.size(); ++slot)
            config.definitionSets[std::to_string(slot + 1)] = { slotSets[slot], slotSets[slot] != "P(1)" };
        return config;
    }

    /// @brief The `carNext` shape, outer part: a public definition whose
    ///        body binds a second witness through an inner existence,
    ///        `∃z∈a ∃y∈a: in2(z, y, c)`. Its name sorts before the inner
    ///        definition's, so a batch compile compiles it first, through the
    ///        forced public registration, and mints its inner body as a
    ///        numbered existence.
    ce::CoreExpressionConfig outerDefinition() {
        return publicDefinition("(aOuterEx[a,c])", 2,
            "!(>[z](in[z,a])(>[y](in[y,a])!(in2[z,y,c])))", { "P(1)", "P(x(1)(1))" });
    }

    /// @brief The `carNext` shape, inner part: the public definition whose
    ///        body is exactly the inner existence of `outerDefinition`
    ///        (`extendEx` in HWD3), `∃y∈a: in2(b, y, c)`.
    ce::CoreExpressionConfig innerDefinition() {
        return publicDefinition("(zInnerEx[a,b,c])", 3,
            "!(>[y](in[y,a])!(in2[b,y,c]))", { "P(1)", "(1)", "P(x(1)(1))" });
    }

    /// @brief Compile @p ea's batch again from an empty registry, the way
    ///        `ProverInitialization::initialize` compiles a batch: the GL
    ///        binary @p binary is loaded first when one is given, then the
    ///        batch's configuration with @p extra added is installed, the
    ///        definitions are compiled (`compileCoreExpressionMap`, with its
    ///        replacement and the completion of the renamed existences) and
    ///        the two supporting passes prepare what the compile minted.
    void compileAsBatch(gl::tests::ProverFixture& ea, const std::vector<ce::CoreExpressionConfig>& extra,
                        const std::optional<std::filesystem::path>& binary) {
        ce::CoreExpressionMap configurations = ce::modifyCoreExpressionMap(ea.anchorID_);
        for (const ce::CoreExpressionConfig& config : extra) configurations[coreOf(config.signature)] = config;
        ea.definitions = gl::CompiledDefinitionRegistry{};
        ea.compilationReuse.restoreState(gl::CompilationReuseState{});
        if (binary.has_value()) ea.compilationPersistence.loadGlBinary(*binary);
        ea.definitions.configure(std::move(configurations));
        ea.structuralCompiler.compileCoreExpressionMap();
        ea.supportingRuleCompiler.compileContrapositionFamilies();
        ea.supportingRuleCompiler.compileDisintegrationPackages();
    }

    /// @brief Check the existence `aOuterEx` after a compile that renamed its
    ///        numbered element: its elements name `zInnerEx`, its list holds
    ///        the two compacts `left -> !right` and `right -> !left`, and
    ///        the record of renamed existences is consumed.
    void expectOuterCompleted(gl::tests::ProverFixture& ea) {
        const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan("aOuterEx", 8));
        ASSERT_TRUE(le != nullptr);
        ASSERT_TRUE(le->category == "existence");
        ASSERT_EQ(static_cast<int>(le->elements.size()), 2);
        bool namesInner = false;
        for (const std::string& element : le->elements) namesInner = namesInner || coreOf(element) == "zInnerEx";
        ASSERT_TRUE(namesInner);
        ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(*le), 2);
        ASSERT_EQ(static_cast<int>(le->implications.size()), 2);
        for (std::size_t i = 0; i < 2; ++i)
            ASSERT_TRUE(expandCompact(ea, le->implications[i]) == existenceRuleText(ea, *le, i));
        ASSERT_TRUE(ea.compilationReuse.state().renamedExistences.empty());
    }

} // namespace

TEST(existence_implications, replacement_naming_an_element_completes_the_list) {
    // After the replacement the outer existence has two named elements that
    // both hold its witness and no list: the state the completeness assertion
    // of I-209 stopped on. The completion of the renamed existences gives it
    // the two rules left -> !right then right -> !left.
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string outer = existenceRenamedByReplacement(ea);

    ea.existenceRuleCompiler.compileRenamedExistenceImplications(ea.compilationReuse.takeRenamedExistences());
    const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan(outer));
    ASSERT_TRUE(le != nullptr);
    ASSERT_EQ(static_cast<int>(le->implications.size()), 2);
    ASSERT_EQ(static_cast<int>(le->implications.size()), ea.existenceRuleCompiler.existenceImplicationCount(*le));
    const std::size_t arity = ce::getArgs(le->signature).size();
    for (std::size_t i = 0; i < 2; ++i) {
        const std::string& compact = le->implications[i];
        ASSERT_TRUE(compact.rfind("(implication", 0) == 0);
        ASSERT_EQ(ce::getArgs(compact).size(), arity);
        ASSERT_TRUE(expandCompact(ea, compact) == existenceRuleText(ea, *le, i));
    }
    ASSERT_TRUE(expandCompact(ea, le->implications[0]) != expandCompact(ea, le->implications[1]));

    // The list is the one a mint over the public spelling gives. In a second
    // fixture the public definition is registered first and the same
    // statement is minted over its name, so the mint hook compiles the list:
    // the same elements, and the same two rules up to the names of their
    // bound variables.
    gl::tests::ProverFixture minted(std::string("Peano"));
    defineConfiguredDefinition(minted, "innerPub", "a,b,c", 3, "!(>[y](in[y,a])!(in2[b,y,c]))");
    const std::string named = mintExistence(minted, "!(>[z](in[z,a])!(innerPub[a,z,c]))");
    const gl::LogicalEntity* mintedLe = minted.definitions.compiledEntity(gl::StrSpan(named));
    ASSERT_TRUE(mintedLe != nullptr);
    ASSERT_TRUE(mintedLe->elements == le->elements);
    ASSERT_EQ(static_cast<int>(mintedLe->implications.size()), 2);
    for (std::size_t i = 0; i < 2; ++i) {
        const std::string mintedRule = expandCompact(minted, mintedLe->implications[i]);
        ASSERT_FALSE(mintedRule.empty());
        ASSERT_EQ(withoutBoundNames(expandCompact(ea, le->implications[i])), withoutBoundNames(mintedRule));
    }

    // The record is consumed: a second completion has nothing to compile,
    // changes nothing and mints nothing.
    const std::vector<std::string> completed = le->implications;
    const std::size_t registrySize = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).size();
    const std::set<std::string> again = ea.compilationReuse.takeRenamedExistences();
    ASSERT_TRUE(again.empty());
    ea.existenceRuleCompiler.compileRenamedExistenceImplications(again);
    ASSERT_TRUE(ea.definitions.compiledEntity(gl::StrSpan(outer))->implications == completed);
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).size(), registrySize);
}

TEST(existence_implications, named_spelling_reaches_the_completed_existence) {
    // The same statement written with the public name compiles to the
    // completed existence, which keeps its list: the two spellings are one
    // entity with one list.
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string outer = existenceRenamedByReplacement(ea);
    ea.existenceRuleCompiler.compileRenamedExistenceImplications(ea.compilationReuse.takeRenamedExistences());
    const std::vector<std::string> completed = ea.definitions.compiledEntity(gl::StrSpan(outer))->implications;
    ASSERT_EQ(static_cast<int>(completed.size()), 2);

    const std::string named = mintExistence(ea, "!(>[z](in[z,a])!(innerPub[a,z,c]))");
    ASSERT_TRUE(named == outer);
    ASSERT_TRUE(ea.definitions.compiledEntity(gl::StrSpan(outer))->implications == completed);
}

TEST(existence_implications, completion_leaves_a_zero_count_existence_empty) {
    // Two existences with the count 0, handed to the completion as renamed:
    // one over a numbered inner existence that no public definition retires
    // (I-209, D-381), one over two named predicates of which one does not
    // hold the witness (D-1035). Neither gets a list, the inner existence
    // keeps its own, nothing is minted, and every existence of the registry
    // still carries the list its elements give.
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string inner = mintExistence(ea, "!(>[y](in[y,a])!(in2[b,y,c]))");
    const std::string nested = mintExistence(ea, "!(>[z](in[z,a])!(" + inner + "[a,z,c]))");
    const std::string witnessMissing = mintExistence(ea, "!(>[x](in[x,a])!(in2[b,c,d]))");
    const std::vector<std::string> innerList = ea.definitions.compiledEntity(gl::StrSpan(inner))->implications;
    ASSERT_EQ(static_cast<int>(innerList.size()), 2);
    const int implicationCounter = ea.definitions.nextImplication();
    const std::size_t registrySize = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).size();

    ea.existenceRuleCompiler.compileRenamedExistenceImplications({nested, witnessMissing});
    for (const std::string& name : {nested, witnessMissing}) {
        const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan(name));
        ASSERT_TRUE(le != nullptr);
        ASSERT_TRUE(le->category == "existence");
        ASSERT_EQ(static_cast<int>(le->elements.size()), 2);
        ASSERT_EQ(ea.existenceRuleCompiler.existenceImplicationCount(*le), 0);
        ASSERT_TRUE(le->implications.empty());
    }
    ASSERT_TRUE(ea.definitions.compiledEntity(gl::StrSpan(inner))->implications == innerList);
    ASSERT_EQ(ea.definitions.nextImplication(), implicationCounter);
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).size(), registrySize);
}

TEST(existence_implications, completion_leaves_a_complete_list_untouched) {
    // An existence that carries its list from its mint keeps it when it is
    // handed to the completion as renamed (a mint hook of the same compile
    // compiled it after the load's rename), and the completion mints
    // nothing, also when it runs twice.
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string name = mintExistence(ea, "!(>[x](in[x,a])!(in2[b,x,c]))");
    const std::vector<std::string> list = ea.definitions.compiledEntity(gl::StrSpan(name))->implications;
    ASSERT_EQ(static_cast<int>(list.size()), 2);
    const int implicationCounter = ea.definitions.nextImplication();
    const std::size_t registrySize = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).size();

    ea.existenceRuleCompiler.compileRenamedExistenceImplications({name});
    ea.existenceRuleCompiler.compileRenamedExistenceImplications({name});
    ASSERT_TRUE(ea.definitions.compiledEntity(gl::StrSpan(name))->implications == list);
    ASSERT_EQ(ea.definitions.nextImplication(), implicationCounter);
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).size(), registrySize);
}

TEST(existence_implications, public_definition_compiled_before_its_public_inner_body_gets_its_list) {
    // The batch route of `carNext` in HWD3: the public outer definition is
    // compiled before the public definition of its inner body, through the
    // forced public registration, so its inner body is first minted as a
    // numbered existence and the outer gets no list at its mint. The inner
    // definition then retires the number, the compile's replacement renames
    // the outer's element and records it, and the completion right after it
    // compiles the outer's list.
    gl::tests::ProverFixture ea(std::string("Peano"));
    compileAsBatch(ea, {outerDefinition(), innerDefinition()}, std::nullopt);
    expectOuterCompleted(ea);
}

TEST(existence_implications, loaded_existence_renamed_by_the_compile_gets_its_list_and_its_binary_carries_it) {
    namespace fs = std::filesystem;
    const fs::path writerDir = fs::temp_directory_path() / "gl_existence_list_writer";
    const fs::path readerDir = fs::temp_directory_path() / "gl_existence_list_reader";
    fs::remove_all(writerDir);
    fs::remove_all(readerDir);
    fs::create_directories(writerDir);
    fs::create_directories(readerDir);

    // The writer's batch has the outer definition only: its inner body is a
    // numbered existence, its count is 0 and its list is empty (HWD1's
    // `adderEq`).
    gl::tests::ProverFixture writer(std::string("Peano"));
    compileAsBatch(writer, {outerDefinition()}, std::nullopt);
    const gl::LogicalEntity* written = writer.definitions.compiledEntity(gl::StrSpan("aOuterEx", 8));
    ASSERT_TRUE(written != nullptr);
    ASSERT_EQ(writer.existenceRuleCompiler.existenceImplicationCount(*written), 0);
    ASSERT_TRUE(written->implications.empty());
    writer.compilationPersistence.exportCompiledExpressionsJSON(writerDir);

    // The next batch loads that binary and its configuration also registers
    // the inner definition (HWD2 with `incEq`): its compile retires the
    // number, renames the loaded outer's element and compiles its list.
    gl::tests::ProverFixture reader(std::string("Peano"));
    compileAsBatch(reader, {outerDefinition(), innerDefinition()}, writerDir / "GL_binary_Peano.json");
    expectOuterCompleted(reader);
    const std::vector<std::string> completed =
        reader.definitions.compiledEntity(gl::StrSpan("aOuterEx", 8))->implications;
    reader.compilationPersistence.exportCompiledExpressionsJSON(readerDir);

    // A batch that loads the binary written after the completion (HWD3)
    // reads the list verbatim: the same compacts, with the implication names
    // of their writer and the same implication entities behind them, and
    // its own compile renames nothing.
    gl::tests::ProverFixture later(std::string("Peano"));
    compileAsBatch(later, {outerDefinition(), innerDefinition()}, readerDir / "GL_binary_Peano.json");
    const gl::LogicalEntity* loaded = later.definitions.compiledEntity(gl::StrSpan("aOuterEx", 8));
    ASSERT_TRUE(loaded != nullptr);
    ASSERT_TRUE(loaded->implications == completed);
    for (const std::string& compact : completed) {
        const gl::LogicalEntity* written2 = reader.definitions.compiledEntity(gl::StrSpan(coreOf(compact)));
        const gl::LogicalEntity* read = later.definitions.compiledEntity(gl::StrSpan(coreOf(compact)));
        ASSERT_TRUE(written2 != nullptr && read != nullptr);
        ASSERT_TRUE(read->elements == written2->elements);
    }
    expectOuterCompleted(later);

    fs::remove_all(writerDir);
    fs::remove_all(readerDir);
}

TEST(existence_implications, every_existence_carries_its_list_after_a_fixture_compile) {
    // The post-condition of the completion holds after a normal compile of
    // each configuration: every existence holds `existenceImplicationCount`
    // compacts, and the record of renamed existences is consumed.
    std::size_t existences = 0;
    for (const char* anchor : { "Peano", "Gauss", "FTA" }) {
        gl::tests::ProverFixture ea(gl::tests::ProverFixture::FreshCompile{}, anchor);
        ASSERT_TRUE(ea.compilationReuse.state().renamedExistences.empty());
        for (const auto& entry : gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)) {
            if (entry.second.category != "existence") continue;
            ++existences;
            ASSERT_EQ(static_cast<int>(entry.second.implications.size()),
                ea.existenceRuleCompiler.existenceImplicationCount(entry.second));
        }
    }
    ASSERT_TRUE(existences > 0);
}

namespace {

    /// @brief Drop every `u_` prefix — the disintegrator's rules carry the
    ///        deposit's arguments u_-prefixed; the comparison is on the bare
    ///        names.
    std::string stripU(const std::string& s) {
        std::string out;
        for (std::size_t i = 0; i < s.size(); ++i) {
            if (s[i] == 'u' && i + 1 < s.size() && s[i + 1] == '_') { ++i; continue; }
            out += s[i];
        }
        return out;
    }

    /// @brief Rewrite every argument of a simple `(op[args])` / `!(op[args])`
    ///        that is not one of the deposit's arguments to `B` — the bound
    ///        variable's name is the registry's business, not the test's.
    std::string canonBound(const std::string& s,
                           const std::vector<std::string>& deposit) {
        const std::size_t open = s.find('[');
        const std::size_t close = s.find(']', open);
        std::string out = s.substr(0, open + 1);
        std::size_t pos = open + 1;
        while (pos <= close) {
            std::size_t comma = s.find(',', pos);
            if (comma == std::string::npos || comma > close) comma = close;
            const std::string arg = s.substr(pos, comma - pos);
            bool isDeposit = false;
            for (const std::string& d : deposit) isDeposit = isDeposit || (d == arg);
            out += isDeposit ? arg : std::string("B");
            if (comma == close) break;
            out += ',';
            pos = comma + 1;
        }
        out += s.substr(close);
        return out;
    }

} // namespace

TEST(contraposition, grouped_source_and_reverse_are_independent_compact_carriers) {
    struct RegistryGuard {
        RegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
        ~RegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
    } registryGuard;
    gl::tests::ProverFixture ea(std::string("Peano"));
    const auto& family = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).at("fXY");
    gl::CompiledDefinitionFixture::sync(ea.definitions);
    const gl::ContrapositionTemplate* grouped = nullptr;
    for (const auto& record : family.contrapositives)
        if (record.sources.size() == 2) grouped = &record;
    ASSERT_TRUE(grouped != nullptr);
    const std::map<std::string, std::string> substitutions = {
        {"u_1", "9"}, {"u_2", "10"}, {"u_3", "11"}};
    const std::string source = ce::replaceKeysInString(grouped->sourceRule, substitutions);
    const std::string reverse = ce::replaceKeysInString(grouped->reverseRule, substitutions);
    ASSERT_TRUE(source != reverse);
    const auto sourceArguments = ce::getArgs(source);
    const auto reverseArguments = ce::getArgs(reverse);
    ASSERT_EQ(sourceArguments.size(), 3);
    ASSERT_TRUE(std::set<std::string>(sourceArguments.begin(), sourceArguments.end())
        == std::set<std::string>(reverseArguments.begin(), reverseArguments.end()));
    const int levels[1] = {0};
    const gl::TransientOrigin origin{true, gl::OriginTag::taskFormulation, nullptr, 0};
    for (const int status : {0, 3}) {
        gl::Memory memory;
        ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(source), memory, 0, status, levels, 1,
            origin, -1, -1, gl::StrSpan("main", 4), false);
        for (const std::string& compact : {source, reverse}) {
            ASSERT_TRUE(gl::lookupStatementFlags(((memory).intKnownStatements), ((memory).nameMap),
                gl::StrSpan(compact), gl::StrSpan("main", 4)) != nullptr);
            const std::string expected = expandCompact(ea, gl::DefinitionExpansion::prefixArgumentsWithU(compact));
            ASSERT_EQ(ce::getArgs(expected).size(), 2);
            const auto key = gl::packStatementKey(((memory).nameMap).lookup(gl::StrSpan(compact)),
                ((memory).nameMap).lookup(gl::StrSpan("main", 4)));
            const gl::DemandBuiltRule* deferred =
                gl::DemandBuiltRuleRegistry::instance().find(gl::StrSpan(expected));
            if (deferred != nullptr && deferred->kind == gl::DemandBuiltKind::NegatedContrapositive) {
                ASSERT_EQ(compact, reverse);
                ASSERT_EQ(((memory).compactExpansions).lookup(key), 0);
                const int32_t textId = memory.lbStateInterner.lookup(gl::StrSpan(expected));
                const int32_t mainId = memory.lbStateInterner.lookup(gl::StrSpan("main", 4));
                ASSERT_TRUE(textId != 0 && mainId != 0);
                ASSERT_TRUE(memory.expandedImplications.contains(gl::LbStatePairKey{textId, mainId}));
                ASSERT_NE(memory.negatedContrapositiveLevels.lookup(gl::packInt32Pair(textId, mainId)), 0);
            } else {
                const int32_t id = ((memory).compactExpansions).lookup(key);
                ASSERT_TRUE(id != 0);
                ASSERT_EQ(((memory).compactExpansions).runLen(id), 1);
                const auto installed = ((memory).compactExpansions).recordAt(id, 0);
                ASSERT_EQ(((memory).lbStateInterner).decodeView(installed.implTextId).toStdString(), expected);
                ASSERT_TRUE(installed.kind == (status == 3
                    ? gl::RuleInstallKind::External : gl::RuleInstallKind::Local));
            }
        }
    }
}

TEST(existence_implications, negated_existence_disintegrates_into_compacts) {
    gl::tests::ProverFixture ea(std::string("Peano"));
    const std::string name =
        mintExistence(ea, "!(>[x](in[x,a])!(in2[b,x,c]))");
    const gl::LogicalEntity* le = ea.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(le != nullptr);
    ASSERT_EQ(static_cast<int>(le->implications.size()), 2);
    const std::vector<std::string> sigArgs = ce::getArgs(le->signature);
    ASSERT_EQ(static_cast<int>(sigArgs.size()), 3);

    // Deposit the negated existence at the root LB's main scope, status 0:
    // the existence's tokens -> 9, 7, 3 positionally.
    const std::vector<std::string> deposit = { "9", "7", "3" };
    const std::string inst = "!(" + name + "[9,7,3])";
    const int lv[1] = { 0 };
    const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
    ea.statementMemory.addExprToMemoryBlock(gl::StrSpan(inst), ea.body, 0, 0, lv, 1, origin,
        -1, -1, gl::StrSpan("main", 4), false);

    // The body-direction compact is a registered statement at main
    // (u_-stripped); the typing-direction compact is skipped at the door.
    std::map<std::string, std::string> subst;
    for (std::size_t i = 0; i < 3; ++i) subst[sigArgs[i]] = deposit[i];
    for (const std::string& tmpl : le->implications) {
        const std::string compact = ce::replaceKeysInString(tmpl, subst);
        ASSERT_TRUE(compact.rfind("(implication", 0) == 0);
        const gl::StatementFlags* row = gl::lookupStatementFlags(
            ((ea.body).intKnownStatements), ((ea.body).nameMap),
            gl::StrSpan(compact), gl::StrSpan("main", 4));
        if (ea.existenceRuleCompiler.isTypingDirectionCompact(gl::StrSpan(tmpl))) ASSERT_TRUE(row == nullptr);
        else ASSERT_TRUE(row != nullptr);
    }

    // Hash memory holds exactly the body-direction rule right -> !left over
    // the deposit's arguments, the bound variable in the witness slot; the
    // typing direction left -> !right is not installed.
    const std::string left =
        canonBound(ce::replaceKeysInString(le->elements[0], subst), deposit);
    const std::string right =
        canonBound(ce::replaceKeysInString(le->elements[1], subst), deposit);
    bool r1 = false, r2 = false;
    int rules = 0;
    const int32_t n = ((((ea.body).overallHashMemory)).originals).count();
    for (int32_t oi = 1; oi <= n; ++oi) {
        const auto c = gl::decodeValueVector(
            ((((ea.body).overallHashMemory)).originals).decodeKey(oi).ids,
            ((ea.body).ruleInterner));
        if (c.size() != 2) continue;
        const std::string prem = canonBound(stripU(c[0]), deposit);
        const std::string head = canonBound(stripU(c[1]), deposit);
        if (prem == left && head == "!" + right) r1 = true;
        if (prem == right && head == "!" + left) r2 = true;
        ++rules;
    }
    ASSERT_FALSE(r1);
    ASSERT_TRUE(r2);
    ASSERT_EQ(rules, 1);
}

TEST(contraposition, binary_round_trip_keeps_source_correspondence_and_definitions) {
    gl::tests::ProverFixture original(std::string("Peano"));
    const auto expected = gl::CompiledDefinitionFixture::compiledExpressions(original.definitions).at("fXY");
    ASSERT_TRUE(expected.contrapositionPrepared);
    ASSERT_FALSE(expected.contrapositives.empty());
    const auto directory = std::filesystem::temp_directory_path() / "gl_contraposition_binary_test";
    std::filesystem::create_directories(directory);
    original.compilationPersistence.exportCompiledExpressionsJSON(directory);
    gl::tests::ProverFixture restored(std::string("Peano"));
    restored.compilationPersistence.loadGlBinary(directory / "GL_binary_Peano.json");
    const auto& actual = gl::CompiledDefinitionFixture::compiledExpressions(restored.definitions).at("fXY");
    ASSERT_TRUE(actual.elements == expected.elements);
    ASSERT_EQ(actual.contrapositives.size(), expected.contrapositives.size());
    for (std::size_t i = 0; i < expected.contrapositives.size(); ++i) {
        ASSERT_TRUE(actual.contrapositives[i].sources == expected.contrapositives[i].sources);
        ASSERT_EQ(actual.contrapositives[i].sourceRule, expected.contrapositives[i].sourceRule);
        ASSERT_EQ(actual.contrapositives[i].reverseRule, expected.contrapositives[i].reverseRule);
        const auto* reverse = restored.definitions.compiledEntity(gl::StrSpan(coreOf(actual.contrapositives[i].reverseRule)));
        ASSERT_TRUE(reverse != nullptr && reverse->category == "implication");
    }
    const auto count = gl::CompiledDefinitionFixture::compiledExpressions(restored.definitions).size();
    restored.supportingRuleCompiler.compileContrapositionFamilies();
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(restored.definitions).size(), count);
}

TEST(conjunction_refutation, fixed_parameters_nested_members_and_signed_literals) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    const auto compact = analyzer.structuralCompiler.compileExpression(
        "(&(in[x,N])(&(in2[x,y,f])!(=[y,a])))");
    const auto name = coreOf(compact);
    const auto elements = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(name).elements;
    analyzer.supportingRuleCompiler.compileConjunctionRefutations();
    const auto& owner = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(name);
    ASSERT_TRUE(owner.elements == elements);
    ASSERT_TRUE(owner.conjunctionRefutationsPrepared);
    ASSERT_TRUE(owner.conjunctionRefutations.size() >= std::size_t(3));
    bool positivePremise = false;
    for (const auto& row : owner.conjunctionRefutations) {
        const auto& rule = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(coreOf(row.second));
        ASSERT_EQ(rule.category, std::string("implication"));
        ASSERT_EQ(rule.elements.size(), std::size_t(2));
        const auto formal = ce::getArgs(rule.signature);
        const auto actual = ce::getArgs(row.second);
        std::map<std::string, std::string> substitution;
        for (std::size_t i = 0; i < formal.size(); ++i) substitution[formal[i]] = actual[i];
        const auto premise = ce::replaceKeysInString(rule.elements[0], substitution);
        const auto head = ce::replaceKeysInString(rule.elements[1], substitution);
        ASSERT_EQ(premise, gl::DefinitionExpansion::negate(row.first));
        ASSERT_EQ(head, gl::DefinitionExpansion::negate(owner.signature));
        for (const auto& argument : ce::getArgs(premise)) ASSERT_TRUE(argument.rfind("u_", 0) == 0);
        for (const auto& argument : ce::getArgs(head)) ASSERT_TRUE(argument.rfind("u_", 0) == 0);
        if (row.first.front() == '!') {
            positivePremise = true;
            ASSERT_TRUE(premise.front() != '!');
        }
    }
    ASSERT_TRUE(positivePremise);
    const auto count = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).size();
    analyzer.supportingRuleCompiler.compileConjunctionRefutations();
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).size(), count);
    ASSERT_TRUE(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at("in").conjunctionRefutations.empty());
}

TEST(conjunction_refutation, binary_round_trip_preserves_direct_and_guarded_templates) {
    gl::tests::ProverFixture original(std::string("Peano"));
    const auto directory = std::filesystem::temp_directory_path() / "gl_conjunction_refutation_binary_test";
    std::filesystem::create_directories(directory);
    original.compilationPersistence.exportCompiledExpressionsJSON(directory);
    gl::tests::ProverFixture restored(std::string("Peano"));
    restored.compilationPersistence.loadGlBinary(directory / "GL_binary_Peano.json");
    bool reverseFound = false;
    for (const auto& [name, expected] : gl::CompiledDefinitionFixture::compiledExpressions(original.definitions)) {
        const auto& actual = gl::CompiledDefinitionFixture::compiledExpressions(restored.definitions).at(name);
        ASSERT_TRUE(actual.conjunctionRefutations == expected.conjunctionRefutations);
        ASSERT_EQ(actual.conjunctionRefutationsPrepared, expected.conjunctionRefutationsPrepared);
        ASSERT_TRUE(actual.supportingImplications == expected.supportingImplications);
        ASSERT_TRUE(actual.composedSupportingImplications == expected.composedSupportingImplications);
        ASSERT_EQ(actual.supportingImplicationsPrepared, expected.supportingImplicationsPrepared);
        ASSERT_EQ(actual.supportingImplicationAuxiliary, expected.supportingImplicationAuxiliary);
        ASSERT_TRUE(actual.elements == expected.elements);
        reverseFound = reverseFound || !actual.supportingImplications.empty();
    }
    ASSERT_TRUE(reverseFound);
    const auto count = gl::CompiledDefinitionFixture::compiledExpressions(restored.definitions).size();
    restored.supportingRuleCompiler.compileContrapositionFamilies();
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(restored.definitions).size(), count);
}

TEST(conjunction_refutation, named_single_member_alias_retains_arity_and_exact_refutation) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    ce::CoreExpressionConfig config;
    config.signature = "(typedAlias[x,N])";
    config.arity = 2;
    config.definition = std::string("(in[x,N])");
    gl::CompiledDefinitionFixture::coreExpressionMap(analyzer.definitions)["typedAlias"] = config;
    analyzer.structuralCompiler.compileExpression(config.signature);
    const auto& alias = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at("typedAlias");
    ASSERT_EQ(alias.arity, 2);
    ASSERT_EQ(alias.signature, std::string("(typedAlias[u_1,u_2])"));
    analyzer.supportingRuleCompiler.compileConjunctionRefutations();
    ASSERT_EQ(alias.conjunctionRefutations.size(), static_cast<std::size_t>(1));
    const auto& rule = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(coreOf(alias.conjunctionRefutations.front().second));
    ASSERT_EQ(rule.arity, 2);
    ASSERT_TRUE(rule.elements == std::vector<std::string>({"!(in[u_1,u_2])", "!(typedAlias[u_1,u_2])"}));
    analyzer.structuralCompiler.checkCompiledCoreExpressionMap();
}

namespace {
struct RefutationFixture { std::string source, conjunction, reverse; };
RefutationFixture refutationFixture(gl::tests::ProverFixture& analyzer) {
    const auto conjunction = analyzer.structuralCompiler.compileExpression(
        "(&(=[i,n])(=[p,a]))");
    const auto mapped = ce::replaceKeysInString(conjunction,
        {{"i", "u_1"}, {"p", "u_2"}, {"n", "u_4"}, {"a", "u_5"}});
    const auto name = analyzer.orRuleCompiler.findOrMintOrOperator({"(in2[u_1,u_2,u_3])", mapped}, 5);
    analyzer.orRuleCompiler.preMintReducedOrs();
    analyzer.supportingRuleCompiler.compileContrapositionFamilies();
    const auto& owner = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at("fXY");
    const auto formal = ce::getArgs(owner.signature);
    const std::vector<std::string> actual{"f", "I", "N"};
    std::map<std::string, std::string> mapping;
    for (std::size_t i = 0; i < actual.size(); ++i) mapping[formal[i]] = actual[i];
    std::string reverse;
    for (const auto& record : owner.contrapositives) {
        const auto& rule = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(coreOf(record.reverseRule));
        if (record.sources.size() == 2 && !rule.supportingImplications.empty())
            reverse = ce::replaceKeysInString(record.reverseRule, mapping);
    }
    ASSERT_FALSE(reverse.empty());
    gl::CompiledDefinitionFixture::sync(analyzer.definitions);
    return {"(" + name + "[i,p,f,n,a])", conjunction, reverse};
}

void registerRefutationSource(gl::tests::ProverFixture& analyzer, const std::string& text,
    const std::string& scope = "main") {
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> statements(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = {0};
    const auto* entity = analyzer.definitions.compiledEntity(gl::extractExpressionUniversalSpan(gl::StrSpan(text)));
    analyzer.statementMemory.addStatement(gl::StrSpan(text), analyzer.body, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan(scope), statements, entity != nullptr && entity->category == "or");
}
}

TEST(conjunction_refutation, ordinary_signed_firing_accepts_both_fact_arrival_orders) {
    for (bool factFirst : {false, true}) {
        gl::tests::ProverFixture analyzer(std::string("Peano"));
        analyzer.parameters.trackHistory = true;
        const auto fixture = refutationFixture(analyzer);
        auto& mb = analyzer.body;
        const int levels[] = {0};
        const gl::TransientOrigin origin{true, gl::OriginTag::taskFormulation, nullptr, 0};
        const std::string fact = "!(=[i,n])";
        const auto deposit = [&](const std::string& text) {
            analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(text), mb, 0, 0, levels, 1,
                origin, -1, -1, gl::StrSpan("main", 4), false);
        };
        if (factFirst) deposit(fact);
        registerRefutationSource(analyzer, fixture.source);
        ASSERT_TRUE(mb.sameIterationInternalMail.statementsEmpty());
        ASSERT_EQ(mb.overallHashMemory.originals.count(), 0);
        if (!factFirst) deposit(fact);
        ASSERT_EQ(mb.overallHashMemory.originals.count(), 0);
        analyzer.orImplicationProcessor.drainOrImplications(mb, mb.nextIterationInternalMail);
        ASSERT_EQ(mb.overallHashMemory.originals.count(), 0);
        const auto decoded = gl::makeHeapMail(mb.nextIterationInternalMail, mb.nameMap, mb.originInterner);
        const std::string expected = "!" + fixture.conjunction;
        bool fired = false;
        for (const auto& item : decoded.statements) {
            const auto& expr = std::get<0>(item);
            if (expr.original == expected && expr.validityName == "main") fired = true;
        }
        bool correctOrigin = false;
        for (const auto& entry : decoded.exprOriginMap) {
            if (entry.first.original != expected || entry.first.validityName != "main") continue;
            for (const auto& row : entry.second)
                if (row.first == "implication") correctOrigin = true;
        }
        ASSERT_TRUE(fired);
        ASSERT_TRUE(correctOrigin);
    }
}

TEST(supporting_implications, immediate_parts_complete_binding_and_no_recursive_families) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    const auto conjunction = analyzer.structuralCompiler.compileExpression(
        "(&(in[x,u_N])(&(in[y,u_N])(in[z,u_N])))");
    const auto source = analyzer.structuralCompiler.compileImplicationToCompact(
        "(>[x,y,z]!" + conjunction + "!(in3[x,y,z,u_f]))");
    analyzer.supportingRuleCompiler.compileContrapositionFamilies();
    const auto& owner = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(coreOf(source));
    ASSERT_EQ(owner.supportingImplications.size(), std::size_t(3));
    ASSERT_EQ(owner.composedSupportingImplications.size(), std::size_t(3));
    for (const auto& compact : owner.composedSupportingImplications) {
        const auto& direct = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(coreOf(compact));
        ASSERT_EQ(direct.elements.size(), std::size_t(4));
        ASSERT_EQ(coreOf(direct.elements.back()), std::string("in3"));
        ASSERT_TRUE(direct.supportingImplicationAuxiliary);
        ASSERT_TRUE(direct.supportingImplications.empty());
        ASSERT_TRUE(direct.composedSupportingImplications.empty());
        ASSERT_TRUE(direct.contrapositives.empty());
    }
    for (const auto& compact : owner.supportingImplications) {
        const auto& helper = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(coreOf(compact));
        ASSERT_EQ(helper.elements.size(), std::size_t(4));
        ASSERT_TRUE(helper.supportingImplicationAuxiliary);
        ASSERT_TRUE(helper.supportingImplications.empty());
        ASSERT_TRUE(helper.contrapositives.empty());
        int negatives = 0;
        std::set<std::string> covered;
        for (std::size_t i = 0; i + 1 < helper.elements.size(); ++i) {
            negatives += helper.elements[i].front() == '!';
            for (const auto& arg : ce::getArgs(helper.elements[i])) covered.insert(arg);
        }
        ASSERT_EQ(negatives, 1);
        for (const auto& arg : ce::getArgs(helper.elements.back()))
            ASSERT_TRUE(arg.rfind("u_", 0) == 0 || covered.count(arg) != 0);
    }
    const auto count = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).size();
    analyzer.supportingRuleCompiler.compileContrapositionFamilies();
    ASSERT_EQ(gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).size(), count);
}

TEST(supporting_implications, composed_fxy_rules_require_guards_and_retain_independent_consumer) {
    struct RegistryGuard {
        RegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
        ~RegistryGuard() { gl::tests::DemandBuiltRuleRegistryFixture::clear(); }
    } registryGuard;
    for (bool factFirst : {false, true}) for (bool includePositive : {false, true})
        for (bool independentConjunction : {false, true}) for (bool negateDomain : {false, true}) {
        gl::tests::DemandBuiltRuleRegistryFixture::clear();
        gl::tests::ProverFixture analyzer(std::string("Peano"));
        analyzer.parameters.trackHistory = true;
        const auto fixture = refutationFixture(analyzer);
        const auto& reverse = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(coreOf(fixture.reverse));
        gl::CompiledDefinitionFixture::sync(analyzer.definitions);
        std::map<std::string, std::string> substitution;
        const auto formal = ce::getArgs(reverse.signature);
        const auto actual = ce::getArgs(fixture.reverse);
        for (std::size_t k = 0; k < formal.size(); ++k) substitution[formal[k]] = actual[k];
        const auto head = ce::getArgs(reverse.elements.back());
        substitution[head[0]] = "i";
        substitution[head[1]] = "p";
        const auto intermediate = ce::replaceKeysInString(reverse.elements.front(), substitution);
        const auto expected = ce::replaceKeysInString(reverse.elements.back(), substitution);
        ASSERT_EQ(reverse.composedSupportingImplications.size(), std::size_t(2));
        const auto conjunctionCore = coreOf(reverse.elements.front());
        auto& mb = analyzer.body;
        const int levels[] = {0};
        const gl::TransientOrigin origin{true, gl::OriginTag::taskFormulation, nullptr, 0};
        const auto deposit = [&](const std::string& text) {
            analyzer.statementMemory.addExprToMemoryBlock(gl::StrSpan(text), mb, 0, 0, levels, 1,
                origin, -1, -1, gl::StrSpan("main", 4), false);
        };
        const auto facts = [&] {
            deposit(negateDomain ? "!(in[i,I])" : "!(in[p,N])");
            if (includePositive) deposit(negateDomain ? "(in[p,N])" : "(in[i,I])");
            if (independentConjunction) deposit(intermediate);
        };
        if (factFirst) facts();
        deposit(fixture.reverse);
        if (!factFirst) facts();
        ASSERT_TRUE(((mb).orImplications).sources.count() == 0);
        std::map<std::string, std::string> fixed;
        for (std::size_t k = 0; k < formal.size(); ++k) fixed[formal[k]] = actual[k];
        for (const auto& helper : reverse.supportingImplications) {
            const auto carrier = ce::replaceKeysInString(helper, fixed);
            ASSERT_TRUE(((mb).intKnownStatements).find({((mb).nameMap).lookup(carrier), gl::NameMap::MAIN_ID}) == nullptr);
        }
        ASSERT_TRUE(((mb).intKnownStatements).find({((mb).nameMap).lookup(fixture.reverse), gl::NameMap::MAIN_ID}) != nullptr);
        gl::SealedPageSet pages; pages.bind(&gl::staticMemory());
        std::atomic<int64_t> doomLine{gl::kNoDoomLine};
        gl::JoinFiring join(analyzer.parameters, analyzer.ruleEvaluator, analyzer.canonicalizer,
            analyzer.requestGenerator);
        join.fireBlock(mb, 0u, pages, doomLine);
        gl::genScratchArenas().forSlot(0).releaseAll();
        pages.seal();
        bool eagerFired = false, producedIntermediate = false;
        pages.forEachRecord<gl::FiringRecord>([&](const gl::FiringRecord& record) {
            if (!record.isMarker && !record.isOrdis2Demand
                && record.rplExpr2.toStdString() == expected) eagerFired = true;
            if (!record.isMarker && !record.isOrdis2Demand
                && record.rplExpr2.toStdString() == intermediate) producedIntermediate = true;
        });
        pages.freePages();
        // D-1164: composed fXY contrapositives and
        // the independent negated-conjunction consumer stay out of eager join firing and
        // build on demand with the exact same guard semantics.
        ASSERT_FALSE(eagerFired);
        ASSERT_FALSE(producedIntermediate);
        const gl::NameId expectedId = mb.nameMap.encode(gl::StrSpan(expected));
        const int64_t goalKey = gl::packStatementKey(expectedId, gl::NameMap::MAIN_ID);
        mb.intToBeProved.assignSet(goalKey, nullptr, 0);
        mb.pendingDeferredOrEvents.push_back(goalKey);
        analyzer.rejectedSourceReplay.drainDeferredOrEvents(mb, mb.sameIterationInternalMail);
        bool fired = false;
        for (const auto& row : gl::decodeInternalMailStatements(mb.sameIterationInternalMail, mb.nameMap)) {
            if (row.first.validityName != "main") continue;
            if (row.first.original == expected) fired = true;
            if (row.first.original == intermediate) producedIntermediate = true;
        }
        ASSERT_EQ(fired, includePositive || independentConjunction);
        ASSERT_FALSE(producedIntermediate);
        bool helperProof = false, ownerExpansion = false, compositionProof = false;
        const auto history = gl::decodeOriginMapSorted(((mb).exprOriginMap), ((mb).originInterner));
        for (const auto& [expression, origins] : history) for (const auto& row : origins) {
            if (expression.first.find("!(" + conjunctionCore + "[") == std::string::npos) continue;
            if (row.first == "helper formulation" && row.second.empty()) helperProof = true;
            if (row.first == "expansion" && row.second.size() == 1
                && row.second.front().original.rfind("(>[", 0) == 0) ownerExpansion = true;
        }
        for (const auto& [expression, origins] : history) for (const auto& row : origins)
            if (row.first == "implication composition" && row.second.size() == 2
                && expression.first.find("!(in2[") != std::string::npos) compositionProof = true;
        ASSERT_TRUE(helperProof && compositionProof);
        ASSERT_FALSE(ownerExpansion);
    }
}

TEST(conjunction_refutation, direct_admission_uses_requested_output_and_obeys_disintegration_gate) {
    for (bool blocked : {false, true}) {
        gl::tests::ProverFixture analyzer(std::string("Peano"));
        const auto fixture = refutationFixture(analyzer);
        analyzer.parameters.ban_disintegration = blocked;
        auto& mb = analyzer.body;
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::PagedVector<gl::IntEncodedExpr> rows(&gl::genScratchArenas().forSlot(0), &dirty);
        const int levels[] = {0};
        analyzer.statementMemory.addStatement(gl::StrSpan(fixture.source), mb, true, levels, 1,
            gl::TransientOrigin{}, gl::StrSpan("main", 4), rows, true, &((mb).nextIterationInternalMail));
        ASSERT_TRUE(((mb).sameIterationInternalMail).statementsEmpty());
        ASSERT_TRUE(((mb).nextIterationInternalMail).statementsEmpty());
        analyzer.statementMemory.addStatement(gl::StrSpan("!(=[i,n])"), mb, true, levels, 1,
            gl::TransientOrigin{}, gl::StrSpan("main", 4), rows, false, &((mb).nextIterationInternalMail));
        analyzer.orImplicationProcessor.drainOrImplications(mb, mb.nextIterationInternalMail);
        ASSERT_TRUE(((mb).sameIterationInternalMail).statementsEmpty());
        ASSERT_EQ(((mb).nextIterationInternalMail).statements_.count(), blocked ? 0 : 1);
    }
}

TEST(supporting_implications, nonunary_owner_preserves_its_guarded_helpers) {
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    const auto conjunction = analyzer.structuralCompiler.compileExpression(
        "(&(in[x,u_N])(in[y,u_N]))");
    const auto source = analyzer.structuralCompiler.compileImplicationToCompact(
        "(>[x,y](in[x,u_A])(>[]!" + conjunction + "!(in2[x,y,u_f])))");
    analyzer.supportingRuleCompiler.compileContrapositionFamilies();
    const auto& owner = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(coreOf(source));
    ASSERT_EQ(owner.elements.size(), std::size_t(3));
    ASSERT_EQ(owner.supportingImplications.size(), std::size_t(2));
    ASSERT_TRUE(owner.composedSupportingImplications.empty());
}

// Every guarded helper is recorded as a dependency-free `helper formulation`,
// never as an expansion of its owner; a unary owner's composed rule keeps its
// implication-composition row over the helper and the owner
// (D-648).
TEST(supporting_implications, guarded_helpers_are_recorded_as_helper_formulations) {
    for (const bool unary : {false, true}) {
        gl::tests::ProverFixture analyzer(std::string("Peano"));
        analyzer.parameters.trackHistory = true;
        const auto conjunction = analyzer.structuralCompiler.compileExpression(
            "(&(in[x,u_N])(in[y,u_N]))");
        const auto source = analyzer.structuralCompiler.compileImplicationToCompact(unary
            ? "(>[x,y]!" + conjunction + "!(in2[x,y,u_f]))"
            : "(>[x,y](in[x,u_A])(>[]!" + conjunction + "!(in2[x,y,u_f])))");
        analyzer.supportingRuleCompiler.compileContrapositionFamilies();
        const auto& owner = gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions).at(coreOf(source));
        gl::CompiledDefinitionFixture::sync(analyzer.definitions);
        ASSERT_EQ(owner.supportingImplications.size(), std::size_t(2));
        ASSERT_EQ(owner.composedSupportingImplications.size(), unary ? std::size_t(2) : std::size_t(0));
        const std::string ownerRule = expandCompact(analyzer, owner.signature);
        ASSERT_FALSE(ownerRule.empty());
        const auto slot = gl::genScratchArenas().slotCount() - 1;
        gl::CollectedArena collected(&gl::genScratchArenas().forSlot(slot));
        gl::tests::DisintegrationProcessorFixture::collectContrapositionProducts(analyzer.disintegrationProcessor,
            gl::StrSpan(owner.signature), gl::StrSpan(source), analyzer.body, collected, gl::StrSpan("main", 4), true);
        const auto originsOf = [&](const std::string& expression) {
            int64_t key = 0;
            ASSERT_TRUE(gl::lookupOriginKey(analyzer.body.originInterner, expression, "main", key));
            const int32_t id = analyzer.body.exprOriginMap.lookup(key);
            ASSERT_NE(id, 0);
            std::vector<std::pair<std::string, std::vector<std::string>>> lines;
            for (const auto& row : analyzer.body.exprOriginMap.recordsAt(id)) {
                const auto line = gl::decodeOrigin(row, analyzer.body.originInterner);
                std::vector<std::string> dependencies;
                for (const auto& dependency : line.second) dependencies.push_back(dependency.original);
                lines.emplace_back(line.first, dependencies);
            }
            return lines;
        };
        for (std::size_t i = 0; i < owner.supportingImplications.size(); ++i) {
            const std::string helper = expandCompact(analyzer, owner.supportingImplications[i]);
            ASSERT_FALSE(helper.empty());
            int formulations = 0;
            for (const auto& line : originsOf(helper)) {
                ASSERT_FALSE(line.first == "expansion" && line.second == std::vector<std::string>{ownerRule});
                if (line.first != "helper formulation") continue;
                ASSERT_TRUE(line.second.empty());
                ++formulations;
            }
            ASSERT_EQ(formulations, 1);
            if (!unary) continue;
            int compositions = 0;
            for (const auto& line : originsOf(expandCompact(analyzer, owner.composedSupportingImplications[i]))) {
                if (line.first != "implication composition") continue;
                ASSERT_TRUE(line.second == (std::vector<std::string>{helper, ownerRule}));
                ++compositions;
            }
            ASSERT_EQ(compositions, 1);
        }
    }
}

TEST(existence_implications, named_conjunction_body_expands_both_directions) {
    // D-382 refinement: a typed existence whose body is a named conjunction
    // (`hasMinimum` wrapping `minimum`) satisfies `existenceBodyExpandsWhenNegated`
    // and instantiates BOTH compacts (typing direction `in[k,N] -> !minimum(...)`
    // and body direction), while an atomic-body existence (`preorder`) keeps the
    // body-direction-only skip.
    gl::tests::ProverFixture ea(std::string("FTA"));
    const gl::LogicalEntity* hasMinLe = ea.definitions.compiledEntity(gl::StrSpan("hasMinimum"));
    const gl::LogicalEntity* preLe = ea.definitions.compiledEntity(gl::StrSpan("preorder"));
    const gl::LogicalEntity* minLe = ea.definitions.compiledEntity(gl::StrSpan("minimum"));
    ASSERT_TRUE(hasMinLe != nullptr && preLe != nullptr && minLe != nullptr);
    ASSERT_TRUE(gl::ExistenceRuleCompiler::existenceBodyExpandsWhenNegated(*hasMinLe, ea.definitions));
    ASSERT_FALSE(gl::ExistenceRuleCompiler::existenceBodyExpandsWhenNegated(*preLe, ea.definitions));
    ASSERT_FALSE(gl::ExistenceRuleCompiler::existenceBodyExpandsWhenNegated(*minLe, ea.definitions));

    // Direct twin coverage for StaticLogicalEntity overload.
    ea.definitions.syncStaticImage();
    const gl::StaticLogicalEntity* hasMinStatic = ea.definitions.staticImage().compiledEntity(gl::StrSpan("hasMinimum"));
    const gl::StaticLogicalEntity* preStatic = ea.definitions.staticImage().compiledEntity(gl::StrSpan("preorder"));
    const gl::StaticLogicalEntity* minStatic = ea.definitions.staticImage().compiledEntity(gl::StrSpan("minimum"));
    ASSERT_TRUE(hasMinStatic != nullptr && preStatic != nullptr && minStatic != nullptr);
    ASSERT_TRUE(gl::ExistenceRuleCompiler::existenceBodyExpandsWhenNegated(*hasMinStatic, ea.definitions));
    ASSERT_FALSE(gl::ExistenceRuleCompiler::existenceBodyExpandsWhenNegated(*preStatic, ea.definitions));
    ASSERT_FALSE(gl::ExistenceRuleCompiler::existenceBodyExpandsWhenNegated(*minStatic, ea.definitions));

    ea.orRuleCompiler.preMintReducedOrs();
    const int lv[1] = { 0 };
    const gl::TransientOrigin origin{ true, gl::OriginTag::taskFormulation, nullptr, 0 };
    const int32_t rulesBefore = ea.body.overallHashMemory.originals.count();
    ea.statementMemory.addExprToMemoryBlock(
        gl::StrSpan("!(hasMinimum[1,4,9])"), ea.body, 0, 0, lv, 1, origin,
        -1, -1, gl::StrSpan("main", 4), false);
    ASSERT_EQ(ea.body.overallHashMemory.originals.count(), rulesBefore + 2);
}

