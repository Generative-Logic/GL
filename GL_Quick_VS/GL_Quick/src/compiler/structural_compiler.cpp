/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "structural_compiler.hpp"
#include "integration_rule_compiler.hpp"
#include "argument_analyzer.hpp"
#include "or_rule_compiler.hpp"
#include "existence_rule_compiler.hpp"
#include "supporting_rule_compiler.hpp"
#include "compilation_reuse.hpp"
#include "definition_expansion.hpp"
#include "expression_parser.hpp"
#include "implication_builder.hpp"
#include "../compiler.hpp"
#include "../logical_block/scope_type_resolver.hpp"
#include <numeric>
#include <fstream>

namespace gl {
/// @brief Bind the cooperating compilation components.
/// @details Construction stores references only; all bound objects outlive this component.
/// @param definitions Borrowed definitions component.
/// @param compilationReuse Borrowed compilationReuse component.
/// @param definitionExpansion Borrowed definitionExpansion component.
/// @param orRuleCompiler Borrowed orRuleCompiler component.
/// @param existenceRuleCompiler Borrowed existenceRuleCompiler component.
/// @param supportingRuleCompiler Borrowed supportingRuleCompiler component.
/// @param integrationRuleCompiler Borrowed integrationRuleCompiler component (the integration hooks).
/// @return Constructed compilation component.
StructuralCompiler::StructuralCompiler(CompiledDefinitionRegistry& definitions, CompilationReuse& compilationReuse, DefinitionExpansion& definitionExpansion, OrRuleCompiler& orRuleCompiler, ExistenceRuleCompiler& existenceRuleCompiler, SupportingRuleCompiler& supportingRuleCompiler, IntegrationRuleCompiler& integrationRuleCompiler)
    : definitions(definitions), compilationReuse(compilationReuse), definitionExpansion(definitionExpansion), orRuleCompiler(orRuleCompiler), existenceRuleCompiler(existenceRuleCompiler), supportingRuleCompiler(supportingRuleCompiler), integrationRuleCompiler(integrationRuleCompiler) {}
/// @brief Compile a negated conjunction `!(&L R)` as the or of its negated conjuncts, with the or's K-rule compacts.
///
/// @details
/// `!(&L R)` states that not every conjunct holds, so it is the disjunction
/// of the conjuncts' negations. The conjuncts are collected left to right:
/// a positive `&` child splits into its own conjuncts (associativity, so
/// right- and left-nested chains give the same list), any other child, a
/// negated conjunction `!(&A B)` included, is one conjunct
/// (`DefinitionExpansion::collectConjuncts`). Each conjunct is negated with
/// double-negation cancellation (`DefinitionExpansion::negate`), so every
/// disjunct keeps its true polarity (I-175): `!(&!(&A B)!d)` is
/// `(A and B) or d`. Each disjunct is compiled, every argument marked
/// bound, and the or registered: under the public name when the negated
/// conjunction is the whole body of a simple predicate, else as a numbered
/// `or<N>`, an existing or with the same body reused (I-323). The or's
/// K-rule compacts are compiled at once, the or mint hook (D-309,
/// idempotent on a reuse); the subset-exclusion family follows at the
/// `preMintReducedOrs` seam. This is the one compile of a negated
/// conjunction: a definition body, a grouped part of a body and a
/// non-simple expression (a raw structural or of theorems.txt) all come
/// here.
///
/// @param negatedConjunction The expression `!(&L R)`.
/// @param publicExpression The simple predicate instance whose whole body
///        this is, such as `(andGate[i0,i1,a,b,c])`; empty for a numbered or.
/// @return The or's compact: the public expression itself, or `(or<N>[args])`.
/// @invariant At least two disjuncts; a public registration keeps the
///            public expression (asserted).
/// @see compileExpression, OrRuleCompiler::compileOrKRules,
///      DefinitionExpansion::collectConjuncts
std::string StructuralCompiler::compileNegatedConjunction(const std::string& negatedConjunction,
                                                          const std::string& publicExpression) {
    assert(startsWithSpan(StrSpan(negatedConjunction), "!(&", 3)
        && "compileNegatedConjunction: not a negated conjunction");
    const std::pair<std::string, std::string> lr =
        gl::DefinitionExpansion::extractValues(negatedConjunction, definitions.coreExpressionMap);
    std::vector<std::string> conjuncts;
    gl::DefinitionExpansion::collectConjuncts(lr.first, definitions.coreExpressionMap, conjuncts);
    gl::DefinitionExpansion::collectConjuncts(lr.second, definitions.coreExpressionMap, conjuncts);
    assert(conjuncts.size() >= 2 && "compileNegatedConjunction: an or has at least two disjuncts");

    std::vector<EncodedExpression> encodedChain;
    encodedChain.reserve(conjuncts.size());
    for (const std::string& conjunct : conjuncts) {
        encodedChain.push_back(EncodedExpression(compileExpression(gl::DefinitionExpansion::negate(conjunct)), "main"));
    }
    for (EncodedExpression& ee : encodedChain) {
        for (std::vector<std::string>& argumentDescription : ee.arguments) {
            argumentDescription[0] = "True";
        }
    }

    std::string orName;
    if (!publicExpression.empty()) {
        orName = compilationReuse.excludeRepetitions(encodedChain, {}, "", "or", true, publicExpression);
        assert(orName == publicExpression && "compileNegatedConjunction: the public or keeps its name");
    } else {
        const std::string coreExprOr = "or" + std::to_string(definitions.orCounter);
        definitions.orCounter++;
        orName = compilationReuse.excludeRepetitions(encodedChain, {}, coreExprOr, "or", false, "");
        if (coreExprOr != extractExpressionUniversalSpan(StrSpan(orName)).toStdString()) {
            definitions.orCounter--;
        }
    }
    // Or mint hook (idempotent on a registry reuse): the K-rule compacts ride the or's entry (D-309).
    orRuleCompiler.compileOrKRules(extractExpressionUniversalSpan(StrSpan(orName)).toStdString());
    definitions.syncStaticImage();
    return orName;
}

/// @brief Compile one source expression to its retained compact definition.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @param inputExpression Source expression to compile.
/// @return The result of the documented operation.
std::string StructuralCompiler::compileExpression(const std::string& inputExpression) {
            std::string returnExpression;
            std::string expression = inputExpression;
            std::string expandedExpression = expression;

            bool isSimple = ce::expressionIsSimple(expression);

            // Early exit: if expression is simple and already compiled, do not re-compile.
            // This prevents runtime calls (e.g. from reformulateTheorem) from
            // re-expanding already-compiled definitions and creating duplicate
            // implications with new names.
            if (isSimple)
            {
                std::string coreExpression = extractExpressionUniversalSpan(StrSpan(expression)).toStdString();
                if (definitions.compiledExpressions.find(coreExpression) != definitions.compiledExpressions.end())
                {
                    return expression;
                }
            }

            if (isSimple)
            {
                std::vector<std::string> args = ce::getArgs(expression);
                std::set<std::string> uniqueArgs = std::set<std::string>(args.begin(), args.end());
                if (uniqueArgs.size() < definitions.coreExpressionMap[extractExpressionUniversalSpan(StrSpan(expression)).toStdString()].arity)
                {
                    std::string coreExpression = extractExpressionUniversalSpan(StrSpan(expression)).toStdString();

                    expression = definitions.coreExpressionMap[coreExpression].signature;
                }
            }

            expandedExpression = definitionExpansion.expandExpr(expression);

            if (isSimple and expandedExpression == expression)
            {
				std::string coreExpression = extractExpressionUniversalSpan(StrSpan(expression)).toStdString();

                CompiledExpressionMap::const_iterator itLev =
                definitions.compiledExpressions.find(coreExpression);
                if (itLev == definitions.compiledExpressions.end())
                {
					int numArgs = ce::getArgs(expression).size();
                    std::string signature = "(" + coreExpression + "[";
                    for (int index = 1; index <= numArgs; index++)
                    {
                        signature += "u_" + std::to_string(index) + ",";
                    }
                    // The trailing comma; a predicate without arguments
                    // appended none and keeps its "[": "(name[])".
                    if (numArgs > 0) signature.pop_back();
                    signature += "])";

                    LogicalEntity le("atomic", std::vector<std::string>(1, ""), signature, numArgs);
					definitions.compiledExpressions.insert(std::make_pair(coreExpression, le));
					definitions.markCompiledEntityDirty(coreExpression, "atomic", /*isNew=*/true);
                }

                return expression;
            }

            if (isSimple && ce::expressionIsSimple(expandedExpression))
            {
                std::string coreExpression = extractExpressionUniversalSpan(StrSpan(expression)).toStdString();

                CompiledExpressionMap::const_iterator itLev =
                    definitions.compiledExpressions.find(coreExpression);
                if (itLev == definitions.compiledExpressions.end())
                {
                    // Define replacements: map args to u_1, u_2, ...
                    std::map<std::string, std::string> replacementMap;
                    std::vector<std::string> args = ce::getArgs(expression);
                    for (size_t i = 0; i < args.size(); ++i) {
                        replacementMap[args[i]] = "u_" + std::to_string(i + 1);
                    }

                    LogicalEntity le;
                    le.category = "and";
                    le.arity = static_cast<int>(args.size());

                    // Apply u_ renamings to signature
                    le.signature = ce::replaceKeysInString(expression, replacementMap);

                    // Apply u_ renamings to the expanded expression and save as element
                    std::string processedElem = ce::replaceKeysInString(expandedExpression, replacementMap);
                    le.elements.push_back(processedElem);

                    definitions.compiledExpressions.insert(std::make_pair(coreExpression, le));
                    definitions.markCompiledEntityDirty(coreExpression, "and", /*isNew=*/true);
                    // Integration hook: the alias's integration rules ride
                    // its entry.
                    integrationRuleCompiler.compileIntegrationImplications(coreExpression);
                }

                return expression;
            }

            // --- A negated conjunction is an or: !(&L R) states that not every
            // conjunct holds, so it compiles as the or of the conjuncts'
            // negations (compileNegatedConjunction). The whole body of a simple
            // predicate keeps the predicate's public name; any other negated
            // conjunction, a raw structural or from theorems.txt included, gets
            // a numbered or. Both are handled before groomExpr/smoothenExpr.
            if (isSimple && startsWithSpan(StrSpan(expandedExpression), "!(&", 3)) {
                return compileNegatedConjunction(expandedExpression, expression);
            }
            if (!isSimple && startsWithSpan(StrSpan(expression), "!(&", 3)) {
                return compileNegatedConjunction(expression, "");
            }

            std::string coreExpr = extractExpressionUniversalSpan(StrSpan(expression)).toStdString();

            std::vector<std::string> overallChain;

            // 1) groom
            const std::vector<std::string> subexprsAfterGrooming = gl::ExpressionParser::groomExpr(expandedExpression);

            // 2) smoothen
            std::vector<std::string> smoothenedSubexprsAfterGrooming;
            smoothenedSubexprsAfterGrooming.reserve(subexprsAfterGrooming.size());
            for (std::size_t i = 0; i < subexprsAfterGrooming.size(); ++i)
            {
                const std::string sm = gl::ExpressionParser::smoothenExpr(subexprsAfterGrooming[i]);
                smoothenedSubexprsAfterGrooming.push_back(sm);
            }

            // A negated implication that binds no variable states its premise
            // and its negated conclusion: its parts join the list, so the
            // conjunction below compiles it (an existence binds one witness).
            smoothenedSubexprsAfterGrooming =
                gl::ExpressionParser::splitNegatedImplicationsWithoutBinder(smoothenedSubexprsAfterGrooming);

            // 3) iterate
            for (std::size_t i = 0; i < smoothenedSubexprsAfterGrooming.size(); ++i)
            {
                const std::string& subexpr = smoothenedSubexprsAfterGrooming[i];

                if (startsWithSpan(StrSpan(subexpr), "(>", 2))
                {
                    std::string implName;
                    LogicalEntity le;

                    ce::TreeNode1* root = ce::parseExpr(subexpr);

                    std::vector< std::tuple<
                        std::string,                    // left expr
                        std::vector<std::string>,       // args of current '>' node
                        std::set<std::string>           // left node's arguments (set)
                    > > tempChain;

                    std::string head =
                        ce::disintegrateImplication(subexpr, tempChain, definitions.coreExpressionMap);

                    std::string simpleHead = compileExpression(head);

                    std::vector<std::string> chain;
                    std::vector<std::string> simpleChain;
                    chain.reserve(tempChain.size());
                    for (std::size_t i = 0; i < tempChain.size(); ++i) {
                        chain.push_back(std::get<0>(tempChain[i]));

                        std::string simpleElement = compileExpression(std::get<0>(tempChain[i]));
                        simpleChain.push_back(simpleElement);
                    }
                    simpleChain.push_back(simpleHead);

                    std::vector<EncodedExpression> simpleEncodedChain;
                    simpleEncodedChain.reserve(simpleChain.size());
                    for (const std::string& elem : simpleChain)
                    {
                        simpleEncodedChain.push_back(EncodedExpression(elem, "main"));
                    }
                    for (EncodedExpression& ee : simpleEncodedChain)
                    {
                        for (const std::string arg : root->arguments)
                        {
                            for (std::vector<std::string>& argumentDescription : ee.arguments)
                            {
                                if (arg == argumentDescription[1])
                                {
                                    argumentDescription[0] = "True";
                                }
                            }
                        }
                    }

                    if (isSimple and smoothenedSubexprsAfterGrooming.size() == 1)
                    {
                        implName = compilationReuse.excludeRepetitions(std::vector<EncodedExpression>(simpleEncodedChain.begin(), simpleEncodedChain.end() - 1),
                            std::vector<EncodedExpression>(simpleEncodedChain.end() - 1, simpleEncodedChain.end()),
                            "",
                            "implication",
                            true,
                            expression);

                        if (implName != expression)
                        {
							assert(false && "Should not happen");
                        }

                        returnExpression = implName;
                    }
                    else
                    {
                        std::string coreExprImpl = "implication" + std::to_string(definitions.implCounter);
                        definitions.implCounter++;

                        implName = compilationReuse.excludeRepetitions(std::vector<EncodedExpression>(simpleEncodedChain.begin(), simpleEncodedChain.end() - 1),
                            std::vector<EncodedExpression>(simpleEncodedChain.end() - 1, simpleEncodedChain.end()),
                            coreExprImpl,
                            "implication",
                            false,
                            "");


                        std::string tempName = extractExpressionUniversalSpan(StrSpan(implName)).toStdString();
                        if (coreExprImpl != tempName)
                        {
                            definitions.implCounter--;
                        }


                        if (smoothenedSubexprsAfterGrooming.size() == 1)
                        {
                            returnExpression = implName;
                        }
                    }


                    ce::deleteTree(root);

                    overallChain.push_back(implName);
                }

                else if (startsWithSpan(StrSpan(subexpr), "!(>", 3))
                {
                    std::string exName;
                    LogicalEntity le;

                    ce::TreeNode1* root = ce::parseExpr(subexpr);

                    std::tuple<std::string, int, std::string> t = gl::ExpressionParser::renameLastRemoved(subexpr, definitions.variableCounter);
                    definitions.variableCounter++;
                    std::string renamedSubdef = std::get<0>(t);


                    // split into left/right
                    std::pair<std::string, std::string> lr = gl::DefinitionExpansion::extractValues(renamedSubdef, definitions.coreExpressionMap);
                    std::string leftExpr = lr.first;
                    std::string compiledLeftExpr = compileExpression(leftExpr);
                    std::string rightExpr = lr.second;

                    // toggle negation on right
                    if (!rightExpr.empty() && rightExpr[0] == '!') {
                        rightExpr = rightExpr.substr(1);
                    }
                    else {
                        rightExpr = std::string("!") + rightExpr;
                    };
                    std::string compiledRightExpr = compileExpression(rightExpr);


                    std::vector<EncodedExpression> simpleEncodedChain;
                    simpleEncodedChain.reserve(2);

                    simpleEncodedChain.push_back(EncodedExpression(compiledLeftExpr, "main"));
                    simpleEncodedChain.push_back(EncodedExpression(compiledRightExpr, "main"));

                    for (EncodedExpression& ee : simpleEncodedChain)
                    {
                        for (const std::string arg : root->arguments)
                        {
                            for (std::vector<std::string>& argumentDescription : ee.arguments)
                            {
                                if (arg == argumentDescription[1])
                                {
                                    argumentDescription[0] = "True";
                                }
                            }
                        }
                    }

                    if (isSimple and smoothenedSubexprsAfterGrooming.size() == 1)
                    {
                        exName = compilationReuse.excludeRepetitions(std::vector<EncodedExpression>(simpleEncodedChain.begin(), simpleEncodedChain.end()),
                            std::vector<EncodedExpression>(simpleEncodedChain.end(), simpleEncodedChain.end()),
                            "",
                            "existence",
                            true,
                            expression);


                        if (exName != expression)
                        {
                            assert(false && "Should not happen");
                        }
                        // Existence mint hook (idempotent on a registry
                        // reuse): the two existence-implication compacts ride
                        // the entity (D-310).
                        existenceRuleCompiler.compileExistenceImplications(extractExpressionUniversalSpan(StrSpan(exName)).toStdString());
                        // Integration hook (idempotent on a registry reuse):
                        // the existence's integration rules ride its entry.
                        integrationRuleCompiler.compileIntegrationImplications(extractExpressionUniversalSpan(StrSpan(exName)).toStdString());

                        returnExpression = exName;
                    }
                    else
                    {
                        std::string coreExprEx = "existence" + std::to_string(definitions.existenceCounter);
                        definitions.existenceCounter++;

                        exName = compilationReuse.excludeRepetitions(std::vector<EncodedExpression>(simpleEncodedChain.begin(), simpleEncodedChain.end()),
                            std::vector<EncodedExpression>(simpleEncodedChain.end(), simpleEncodedChain.end()),
                            coreExprEx,
                            "existence",
                            false,
                            "");
                        std::string tempName = extractExpressionUniversalSpan(StrSpan(exName)).toStdString();
                        if (coreExprEx != tempName)
                        {
                            definitions.existenceCounter--;
                        }
                        // Existence mint hook (idempotent on a registry
                        // reuse): the two existence-implication compacts ride
                        // the entity (D-310).
                        existenceRuleCompiler.compileExistenceImplications(tempName);
                        // Integration hook (idempotent on a registry reuse):
                        // the existence's integration rules ride its entry.
                        integrationRuleCompiler.compileIntegrationImplications(tempName);

                        if (smoothenedSubexprsAfterGrooming.size() == 1)
                        {
                            returnExpression = exName;
                        }
                    }



                    ce::deleteTree(root);

                    overallChain.push_back(exName);
                }
                else if (startsWithSpan(StrSpan(subexpr), "!(&", 3))
                {
                    // A negated conjunction among the grouped parts is an or of
                    // the negated conjuncts (compileNegatedConjunction): the
                    // predicate's public name when it is the whole body, a
                    // numbered or otherwise.
                    const bool wholeBody = isSimple && smoothenedSubexprsAfterGrooming.size() == 1;
                    const std::string orName = compileNegatedConjunction(subexpr, wholeBody ? expression : "");
                    if (smoothenedSubexprsAfterGrooming.size() == 1)
                    {
                        returnExpression = orName;
                    }
                    overallChain.push_back(orName);
                }
                else if (ce::expressionIsSimple(subexpr))
                {
                    std::string compiledExpr = compileExpression(subexpr);
                    assert(compiledExpr == subexpr && "Should not happen");
                    overallChain.push_back(compiledExpr);
                }
                else
                {
					assert(false && "Should not happen");
                }

            }

            if (smoothenedSubexprsAfterGrooming.size() > 1)
            {
                std::string andName;
                LogicalEntity le;

                std::vector<EncodedExpression> simpleEncodedChain;
                simpleEncodedChain.reserve(overallChain.size());

                for (const auto& elem : overallChain)
                {
                    simpleEncodedChain.push_back(EncodedExpression(elem, "main"));
                }

                for (EncodedExpression& ee : simpleEncodedChain)
                {
                    for (std::vector<std::string>& argumentDescription : ee.arguments)
                    {
                        argumentDescription[0] = "True";
                    }
                }

                if (isSimple)
                {
                    std::string coreExpression = extractExpressionUniversalSpan(StrSpan(expression)).toStdString();
                    andName = compilationReuse.excludeRepetitions(std::vector<EncodedExpression>(simpleEncodedChain.begin(), simpleEncodedChain.end()),
                        std::vector<EncodedExpression>(simpleEncodedChain.end(), simpleEncodedChain.end()),
                        "",
                        "and",
                        true,
                        expression);


                    if (andName != expression)
                    {
                        assert(false && "Should not happen");
                    }
                    // Integration hook: the and's integration rules ride
                    // its entry.
                    integrationRuleCompiler.compileIntegrationImplications(coreExpression);
                }
                else
                {
                    ce::TreeNode1* root = ce::parseExpr(expression);

                    std::string coreExprAnd = "and" + std::to_string(definitions.andCounter);
                    definitions.andCounter++;

                    andName = compilationReuse.excludeRepetitions(std::vector<EncodedExpression>(simpleEncodedChain.begin(), simpleEncodedChain.end()),
                        std::vector<EncodedExpression>(simpleEncodedChain.end(), simpleEncodedChain.end()),
                        coreExprAnd,
                        "and",
                        false,
                        "");
                    std::string tempName = extractExpressionUniversalSpan(StrSpan(andName)).toStdString();
                    if (coreExprAnd != tempName)
                    {
                        definitions.andCounter--;
                    }
                    // Integration hook (idempotent on a registry reuse): the
                    // and's integration rules ride its entry.
                    integrationRuleCompiler.compileIntegrationImplications(tempName);

                    ce::deleteTree(root);
                }

                returnExpression = andName;
            }

            if (isSimple)
            {
                returnExpression = inputExpression;
            }

            return returnExpression;
        }

/// @brief Compile configured definitions and derive their type metadata.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @return None.
void StructuralCompiler::compileCoreExpressionMap() {
            {
            CompiledDefinitionRegistry::StaticImageSyncDeferGuard deferSync(definitions);
            // The configured names are known before any definition compiles:
            // the integration hooks classify configured compounds while the
            // definitions are compiled.
            for (const auto& kv : definitions.coreExpressionMap) {
                definitions.expressionsFromConfig.insert(kv.first);
            }
            definitions.markStaticImageDirty();

            // ---------------------------------------------------------
            // 1. Compilation Phase
            // Must run FIRST so 'compiledExpressions' (LogicalEntities) exist.
            // The atomic definitions register before any compound: a
            // compound's integration set is compiled at its mint and resolves
            // every core of its definition tree, and a registry seeded from
            // the shared binary holds the compound definitions but no atomic
            // one (D-503).
            // ---------------------------------------------------------
            for (const auto& coreExpression : definitions.coreExpressionMap)
            {
                const std::string& signature = coreExpression.second.signature;
                if (definitionExpansion.expandExpr(signature) == signature)
                    compileExpression(signature);
            }
            for (auto coreExpression : definitions.coreExpressionMap)
            {
                compileExpression(coreExpression.second.signature);
            }

            compilationReuse.finalizeCompilationReplacements();
            // The replacement can rename a numbered element of an existence
            // to a public name, which raises the existence's count from 0 to
            // 2 after its mint compiled no list (I-209). The existences it
            // renamed, in this call and in the call after a GL binary was
            // loaded, get their lists; then every existence must carry its
            // list.
            existenceRuleCompiler.compileRenamedExistenceImplications(
                compilationReuse.takeRenamedExistences());

            // ---------------------------------------------------------
            // 2. Analysis Phase
            // Updates the existing LogicalEntities with 'definedSet' info.
            // ---------------------------------------------------------
            gl::ArgumentAnalyzer analyzer(definitions.coreExpressionMap);

            for (const auto& kv : definitions.coreExpressionMap) {
                const std::string& key = kv.first; // "identity", "interval", etc.
                const ce::CoreExpressionConfig& cfg = kv.second; // Already accessed, no need to look up

                std::string defString;
                if (std::holds_alternative<std::string>(cfg.definition)) {
                    defString = std::get<std::string>(cfg.definition);
                }

                if (!defString.empty()) {
                    // Build the tree
                    gl::AnalysisNode* root = analyzer.analyze(defString);
                    assert(root != nullptr && "Analyzer produced null for non-empty definition.");

                    // Use the instance 'analyzer' to call the static method (safer syntax)
                    analyzer.checkDefinitionConsistency(root, cfg, cfg.signature);

                    std::string setArg;
                    std::string defSet;

                    // Check if this definition describes a Set
                    if (analyzer.isSetDefinition(root, setArg, defSet)) {

                        // 1. Find the index of the set argument in the Config Signature
                        //    We use cfg.signature because 'setArg' matches the variable names used there.
                        std::vector<std::string> cfgArgs = ce::getArgs(cfg.signature);
                        auto itArg = std::find(cfgArgs.begin(), cfgArgs.end(), setArg);

                        // Strict assertion: The variable found in the definition MUST exist in the signature
                        assert(itArg != cfgArgs.end() && "Set argument from definition not found in configuration signature.");

                        int index = static_cast<int>(std::distance(cfgArgs.begin(), itArg));

                        // 2. Retrieve the compiled LogicalEntity using the loop key
                        auto leIt = definitions.compiledExpressions.find(key);
                        assert(leIt != definitions.compiledExpressions.end() && "LogicalEntity not found in compiled expressions.");

                        // 3. Extract the corresponding argument from the compiled signature
                        //    The names here (e.g., u_1, u_2) might differ from config, but the position (index) is invariant.
                        std::vector<std::string> compiledArgs = ce::getArgs(leIt->second.signature);
                        assert(index >= 0 && index < static_cast<int>(compiledArgs.size()) && "Argument index out of bounds in compiled signature.");

                        // 4. Update the definedSet field
                        leIt->second.definedSet = compiledArgs[index];
                        definitions.markEntityDirty(key);

                        /*
                        std::cout << ">>> [Set Definition Detected] Key: " << key
                        << " | Variable: " << setArg
                        << " | Index: " << index
                        << " | Mapped to Sig Arg: " << leIt->second.definedSet << std::endl;
                        */

                    }

                    delete root;
                }
            }

            checkCompiledCoreExpressionMap();
            }

            extendCoreExpressionMap();
        }

/// @brief Configure every compiled compact that has no configuration yet.
///
/// @details
/// A compact's configuration carries its arity, its signature (also as its
/// definition) and a definition set on every slot. The definition sets come
/// from the typing rule of `=` (I-267) through the routine the prover types
/// with (`ScopeTypeResolver::typeLeafInto`): the compact's elements are typed
/// together, a configured name fixes its arguments by its slots, `=` only
/// joins its two arguments, and a compact without a configuration is typed
/// through its own elements. Each formal takes its group's label, or `=`'s
/// starting label `(1)` when nothing fixes the group
/// (`ScopeTypeResolver::resolvedLabel`).
///
/// Every new configuration is computed from the configurations present when
/// the step starts, and all are added at the end: no compact configured in
/// this step types another one through its slots, so the result does not
/// depend on the order of the compacts.
///
/// A compact with a formal the typing leaves unfixed (only `=` reaches it) is
/// marked `typedThroughElements`. Its configured `(1)` slot for that formal
/// stays the typing of the compact alone, which the readers of a single
/// compact use; wherever it is typed together with other leaves it is typed
/// through its elements (`ScopeTypeResolver::typesThroughElements`), because
/// compilation reuse hands it to arguments of any type. A formal something
/// fixes types the same through its slot and through the elements.
///
/// @return None.
/// @invariant I-267. Every formal of a compact occurs in its elements
///            (asserted).
/// @see ScopeTypeResolver::typeLeafInto, ScopeTypeResolver::resolvedLabel,
///      ScopeTypeResolver::typesThroughElements.
void StructuralCompiler::extendCoreExpressionMap() {
            definitions.syncStaticImageNow();
            std::vector<std::pair<std::string, ce::CoreExpressionConfig>> added;
            for (const auto& kv : definitions.compiledExpressions) {
                const std::string& key = kv.first;
                const LogicalEntity& le = kv.second;
                if (definitions.coreExpressionMap.find(key) != definitions.coreExpressionMap.end()) continue;

                ce::CoreExpressionConfig cfg;
                cfg.arity = le.arity;
                const std::string cleanSig = gl::DefinitionExpansion::removeUPrefixFromArguments(le.signature);
                cfg.signature = cleanSig;
                cfg.definition = cleanSig;

                VarTypeTable table;
                for (const std::string& element : le.elements) {
                    if (element.empty()) continue;
                    ScopeTypeResolver::typeLeafInto(definitions, StrSpan(element), table);
                }
                const std::vector<std::string> sigArgs = ce::getArgs(le.signature);
                bool someFormalUnfixed = false;
                for (size_t i = 0; i < sigArgs.size(); ++i) {
                    const int32_t node = table.indexOf(StrSpan(sigArgs[i]));
                    assert(node >= 0 && "extendCoreExpressionMap: every formal of a compact occurs in its elements");
                    if (table.labelOf(node).len == 0) someFormalUnfixed = true;
                    const StrSpan label = ScopeTypeResolver::resolvedLabel(definitions, table, node);
                    cfg.definitionSets[std::to_string(i + 1)] = std::make_pair(label.toStdString(), false);
                }
                cfg.typedThroughElements = someFormalUnfixed;
                added.emplace_back(key, std::move(cfg));
            }
            for (auto& entry : added) {
                definitions.coreExpressionMap[entry.first] = std::move(entry.second);
                definitions.markCoreConfigDirty(entry.first);
            }
            definitions.syncStaticImage();
        }

/// @brief Compile a mail-bound implication into its compact named
        /// form `(implication<N>[args])`.
        ///
        /// @details
        /// Wrapper invoked at every site where a proved or internal
        /// implication is broadcast on the mail "implications" channel.
        /// It normalises the implication's free arguments and delegates to
        /// the existing `compileExpression` implication branch
        /// (the `(>` branch — the only branch reached for a top-level
        /// non-negated implication), returning the compact instance.
        ///
        /// Free arguments arrive in `u_`-prefixed template form for
        /// internal implications; a fully-bound proved theorem carries no
        /// `u_` at all (every variable is bound — see
        /// [D-75](../../docs/agentic_swdd/40_decisions.md)). `stripUPrefixAST` removes a
        /// leading `u_` from every argument token at every nesting level,
        /// yielding a uniform bare-argument `(>[]()())` string before
        /// compilation. A fully-bound theorem then has zero free arguments
        /// and compiles to `(implication<N>[])`; an implication with
        /// genuinely-free arguments compiles to `(implication<N>[args])`.
        ///
        /// Preparatory for ASIC 0.1: the returned compact form is
        /// additionally deposited as a mail expression; it has no effect on
        /// which theorems prove.
        ///
        /// No defensive fallback (CLAUDE.md Rule 19): an implication that
        /// reached the mail channel and fails to compile to a simple
        /// `(implication<N>[...])` is a bug and asserts at its origin — it
        /// never returns an empty / sentinel string the caller would have
        /// to test-and-skip.
        ///
        /// @param implication Canonical MPL implication string — the
        ///        original expanded `(>[]()())` as it enters the mail
        ///        channel (the 5th element of a `mailOut.implications`
        ///        tuple).
        /// @return The compact `(implication<N>[args])` form;
        ///         `(implication<N>[])` for a fully-bound theorem.
        /// @invariant The result is non-empty, satisfies
        ///            `ce::expressionIsSimple`, and its core name begins
        ///            with `"implication"`.
        /// @see stripUPrefixAST, compileExpression,
        ///      excludeRepetitions
std::string StructuralCompiler::compileImplicationToCompact(const std::string& implication) {
    // Normalise free args to bare form: u_-prefixed template params (internal
    // implications) and unprefixed bound vars (proved theorems) both reduce
    // to the same shape, so compileExpression's (>) branch sees a
    // uniform input. stripUPrefixAST walks the full parse tree (every nesting
    // level), unlike removeUPrefixFromArguments which only sees the first [...].
    const std::string stripped = gl::DefinitionExpansion::stripUPrefixAST(implication);

    // The (>) branch of compileExpression allocates / reuses the
    // implication<N> name and returns the compact instance. Counters are the
    // canonical this-> members so allocation stays continuous and (because
    // this runs only on the single-threaded post-join broadcast drain)
    // deterministic.
    const std::string compact = compileExpression(
        stripped);

    // CLAUDE.md Rule 19 — no defensive fallback. An implication that entered
    // mail MUST compile to a simple (implication<N>[...]); a miss is a bug we
    // trap here, with the stack intact, not a value the caller skips.
    assert(!compact.empty()
        && "compileImplicationToCompact: empty compile result for a mailed implication");
    assert(ce::expressionIsSimple(compact)
        && "compileImplicationToCompact: result is not a simple compact form");
    assert(startsWithSpan(StrSpan(extractExpressionUniversalSpan(StrSpan(compact)).toStdString()), "implication", 11)
        && "compileImplicationToCompact: result core name is not implication<N>");

    return compact;
}

/// @brief Compute and compile the joined table of one group key.
///
/// @details
/// Parses the key into its tables and anchor numbers, reads every table's
/// rows from the compile registry as equalities between argument numbers,
/// walks every combination of one row per table with a union-find, drops a
/// combination that joins two anchor arguments, and turns every other
/// combination into one row of equalities with the class representatives.
/// The joined anchor pairs of a dropped combination that proves no kept row
/// are recorded as needed. The joined table is marked a case table
/// (`LogicalEntity::caseTable`). The rows are compiled as one negated
/// conjunction over the placeholders `tj<number>`
/// (D-807).
///
/// @param key The group key.
/// @return The registry entry: the joined table's compact, the number of
///         arguments and the needed pairs; an empty compact for "no join".
/// @invariant Single-threaded seam only; every table of the key is a
///            compiled finite table (asserted).
/// @see compileRequestedTableJoins.
CompiledDefinitionRegistry::TableJoinEntry StructuralCompiler::buildTableJoin(const std::string& key) {
    using Row = std::vector<std::pair<int, int>>;
    CompiledDefinitionRegistry::TableJoinEntry entry;
    const std::size_t bar = key.rfind('|');
    assert(bar != std::string::npos && "buildTableJoin: a key without its anchor part");
    std::set<int> anchors;
    for (std::size_t at = bar + 1; at < key.size();) {
        const std::size_t comma = std::min(key.find(',', at), key.size());
        anchors.insert(std::stoi(key.substr(at, comma - at)));
        at = comma + 1;
    }
    std::vector<std::vector<Row>> rows;
    int arity = 0;
    for (std::size_t at = 0; at < bar;) {
        const std::size_t end = key.find("])", at);
        assert(end != std::string::npos && end < bar && "buildTableJoin: a malformed table in the key");
        const std::string table = key.substr(at, end + 2 - at);
        at = end + 2;
        const auto found = definitions.compiledExpressions.find(extractExpressionUniversalSpan(StrSpan(table)).toStdString());
        assert(found != definitions.compiledExpressions.end() && found->second.category == "or"
            && "buildTableJoin: a table of the key is no compiled or");
        const std::vector<std::string> formal = ce::getArgs(found->second.signature);
        const std::vector<std::string> actual = ce::getArgs(table);
        assert(formal.size() == actual.size() && "buildTableJoin: a table's arguments do not match its signature");
        std::map<std::string, int> slot;
        for (std::size_t i = 0; i < formal.size(); ++i) {
            slot[formal[i]] = std::stoi(actual[i]);
            arity = std::max(arity, slot[formal[i]]);
        }
        std::vector<Row> tableRows;
        for (const std::string& alternative : found->second.elements) {
            Row row;
            if (startsWithSpan(StrSpan(alternative), "(=[", 3)) {
                const std::vector<std::string> ends = ce::getArgs(alternative);
                assert(ends.size() == 2 && "buildTableJoin: an equality has two sides");
                row.emplace_back(slot.at(ends[0]), slot.at(ends[1]));
            } else {
                const auto conjunction = definitions.compiledExpressions.find(
                    extractExpressionUniversalSpan(StrSpan(alternative)).toStdString());
                assert(conjunction != definitions.compiledExpressions.end() && conjunction->second.category == "and"
                    && "buildTableJoin: a table row is no compiled conjunction");
                const std::vector<std::string> rowFormal = ce::getArgs(conjunction->second.signature);
                const std::vector<std::string> rowActual = ce::getArgs(alternative);
                assert(rowFormal.size() == rowActual.size() && "buildTableJoin: a row's arguments do not match its signature");
                std::map<std::string, int> rowSlot;
                for (std::size_t i = 0; i < rowFormal.size(); ++i) rowSlot[rowFormal[i]] = slot.at(rowActual[i]);
                for (const std::string& member : conjunction->second.elements) {
                    assert(startsWithSpan(StrSpan(member), "(=[", 3) && "buildTableJoin: a row member is no equality");
                    const std::vector<std::string> ends = ce::getArgs(member);
                    assert(ends.size() == 2 && "buildTableJoin: an equality has two sides");
                    row.emplace_back(rowSlot.at(ends[0]), rowSlot.at(ends[1]));
                }
            }
            tableRows.push_back(row);
        }
        rows.push_back(tableRows);
    }
    assert(rows.size() >= 2 && "buildTableJoin: a group has at least two tables");
    entry.arity = arity;

    std::size_t combinations = 1;
    for (const std::vector<Row>& tableRows : rows) {
        combinations *= tableRows.size();
        if (combinations > kMaxTableJoinCombinations) return entry;
    }
    std::set<Row> joined;
    // A dropped combination: the class root of every argument number and the
    // pairs of anchor arguments it puts into one class.
    struct Dropped { std::vector<int> roots; std::vector<std::pair<int, int>> pairs; };
    std::vector<Dropped> droppedCombinations;
    std::vector<std::size_t> pick(rows.size(), 0);
    std::vector<int> parent(static_cast<std::size_t>(arity) + 1);
    const auto root = [&](int i) { while (parent[static_cast<std::size_t>(i)] != i) i = parent[static_cast<std::size_t>(i)]; return i; };
    for (std::size_t combination = 0; combination < combinations; ++combination) {
        for (int i = 0; i <= arity; ++i) parent[static_cast<std::size_t>(i)] = i;
        for (std::size_t t = 0; t < rows.size(); ++t)
            for (const std::pair<int, int>& equality : rows[t][pick[t]])
                parent[static_cast<std::size_t>(root(equality.first))] = root(equality.second);
        std::vector<std::pair<int, int>> clashes;
        for (const int a : anchors) for (const int b : anchors) {
            if (a < b && a <= arity && b <= arity && root(a) == root(b)) clashes.emplace_back(a, b);
        }
        if (!clashes.empty()) {
            Dropped combinationRoots;
            combinationRoots.roots.resize(static_cast<std::size_t>(arity) + 1);
            for (int i = 0; i <= arity; ++i) combinationRoots.roots[static_cast<std::size_t>(i)] = root(i);
            combinationRoots.pairs = clashes;
            droppedCombinations.push_back(combinationRoots);
        } else {
            std::vector<int> representative(static_cast<std::size_t>(arity) + 1, 0);
            for (int i = 1; i <= arity; ++i) {
                int& chosen = representative[static_cast<std::size_t>(root(i))];
                if (chosen == 0 || (anchors.count(i) != 0 && anchors.count(chosen) == 0)) chosen = i;
            }
            Row row;
            for (int i = 1; i <= arity; ++i) {
                const int chosen = representative[static_cast<std::size_t>(root(i))];
                if (chosen != i) row.emplace_back(i, chosen);
            }
            if (row.empty()) return entry;
            joined.insert(row);
        }
        for (std::size_t t = 0; t < rows.size(); ++t) {
            if (++pick[t] < rows[t].size()) break;
            pick[t] = 0;
        }
    }
    if (droppedCombinations.empty() || joined.size() < 2
        || joined.size() > static_cast<std::size_t>(ExecutionParameters::kMaxReducedOrLeaves)) return entry;
    // A dropped combination that already proves a kept row needs no
    // inequality: the joined table holds in it as it stands. Only a dropped
    // combination that proves no kept row must be impossible, and it is
    // impossible exactly where its joined anchor arguments are different.
    std::set<std::pair<int, int>> needed;
    for (const Dropped& combination : droppedCombinations) {
        bool provesRow = false;
        for (const Row& row : joined) {
            bool holds = true;
            for (const std::pair<int, int>& equality : row) {
                holds = holds && combination.roots[static_cast<std::size_t>(equality.first)]
                    == combination.roots[static_cast<std::size_t>(equality.second)];
            }
            if (holds) { provesRow = true; break; }
        }
        if (!provesRow) needed.insert(combination.pairs.begin(), combination.pairs.end());
    }

    const auto name = [](int number) { return "tj" + std::to_string(number); };
    std::string body;
    for (auto row = joined.rbegin(); row != joined.rend(); ++row) {
        std::string conjunction;
        for (auto equality = row->rbegin(); equality != row->rend(); ++equality) {
            const std::string text = "(=[" + name(equality->first) + "," + name(equality->second) + "])";
            conjunction = conjunction.empty() ? text : "(&" + text + conjunction + ")";
        }
        const std::string negated = "!" + conjunction;
        body = body.empty() ? negated : "(&" + negated + body + ")";
    }
    entry.compact = compileNegatedConjunction("!" + body, "");
    entry.needed.assign(needed.begin(), needed.end());
    assert(ce::expressionIsSimple(entry.compact) && "buildTableJoin: the joined table compiles to a compact");
    // The joined table is split into cases only: it keeps the K-rules of its
    // mint and gets no reduced ORs. An or that existed before with its
    // complete rule list stays as it is.
    const auto joinedTable = definitions.compiledExpressions.find(
        extractExpressionUniversalSpan(StrSpan(entry.compact)).toStdString());
    assert(joinedTable != definitions.compiledExpressions.end() && joinedTable->second.category == "or"
        && "buildTableJoin: the joined table is a registered or");
    if (joinedTable->second.implications.size() == joined.size() && !joinedTable->second.caseTable) {
        joinedTable->second.caseTable = true;
        definitions.markEntityDirty(joinedTable->first);
        definitions.syncStaticImage();
    }
    return entry;
}

/// @brief Compile the joined table of every group key requested in the
///        completed burst.
///
/// @details
/// Keys arrive sorted, so the operator numbers a joined table mints are a
/// function of the requested set. A key that already has an entry is left
/// alone (D-807).
///
/// @return The number of keys that received an entry.
/// @invariant Single-threaded seam only (I-137).
/// @see buildTableJoin.
int StructuralCompiler::compileRequestedTableJoins() {
    int compiled = 0;
    {
        CompiledDefinitionRegistry::StaticImageSyncDeferGuard deferSync(definitions);
        for (const std::string& key : definitions.takeTableJoinRequests()) {
            if (definitions.tableJoins.find(key) != definitions.tableJoins.end()) continue;
            CompiledDefinitionRegistry::TableJoinEntry entry = buildTableJoin(key);
            definitions.tableJoins.emplace(key, std::move(entry));
            definitions.markTableJoinDirty(key);
            ++compiled;
        }
    }
    return compiled;
}

/// @brief Perform precompileStructuralOperators using the registered definitions.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @param theorem Input to this compilation operation.
/// @return None.
void StructuralCompiler::precompileStructuralOperators(std::string& theorem) {
    auto compileAtMarker = [&](const char* marker /* "!(&" or "!(>" */) {
        while (true) {
            auto pos = theorem.find(marker);
            if (pos == std::string::npos) return;

            // Bracket-balanced scan starting at the '(' right after '!'.
            int depth = 0;
            std::size_t end = std::string::npos;
            for (std::size_t i = pos + 1; i < theorem.size(); ++i) {
                if (theorem[i] == '(') {
                    ++depth;
                } else if (theorem[i] == ')') {
                    --depth;
                    if (depth == 0) { end = i; break; }
                }
            }
            if (end == std::string::npos) return;  // malformed, bail

            std::string sub = theorem.substr(pos, end - pos + 1);
            std::string compiled = compileExpression(
                sub);

            if (compiled.empty() || compiled == sub) return;  // no progress
            theorem = theorem.substr(0, pos) + compiled + theorem.substr(end + 1);
        }
    };

    // Pass 1: compile all !(&...) — these become (or<N>[...]).
    compileAtMarker("!(&");
    // Pass 2: compile all !(>...) — these become (existence<N>[...]); one
    // that binds no variable states a conjunction and becomes (and<N>[...]).
    compileAtMarker("!(>");
    compileSupportingFamilies();
}

/// @brief Prepare the supporting rule families of every compiled entity
///        that does not carry them yet.
///
/// @details
/// Runs the contraposition-family pass and then the disintegration-package
/// pass of the bound `SupportingRuleCompiler` — the two passes that end
/// every `precompileStructuralOperators` call. Both passes skip an entity
/// that is already prepared, so a call after a compile prepares only what
/// that compile minted. `compileConjecture` runs it again after compiling
/// a compound chain element. Runs only on the single-threaded compile
/// seams, because preparing mints auxiliary registry entries.
///
/// @return None.
/// @invariant Afterwards every `and` and `implication` entity that is not a
///            contraposition auxiliary has `contrapositionPrepared`, and
///            every existence entity has `shotsPrepared`.
/// @see precompileStructuralOperators,
///      SupportingRuleCompiler::compileContrapositionFamilies,
///      SupportingRuleCompiler::compileDisintegrationPackages.
void StructuralCompiler::compileSupportingFamilies() {
    supportingRuleCompiler.compileContrapositionFamilies();
    supportingRuleCompiler.compileDisintegrationPackages();
}

/// @brief Compile a conjecture whole: every premise and the head of its
///        implication chain becomes a simple, possibly negated, atom.
///
/// @details
/// The grid builder takes compiled conjectures only (maintainer,
/// 2026-11-03: "conjs must be compiled before they r given to grid
/// builder"). A generated conjecture is a chain of atoms already; a supplied
/// one may take any form past its anchor. `precompileStructuralOperators`
/// first compiles every `!(&...)` (into `or<N>`) and `!(>...)` (into
/// `existence<N>`; a negated implication that binds no variable states the
/// conjunction of its premise and its negated conclusion and compiles into
/// `and<N>`) anywhere in the text. Then every chain element that is
/// still compound — a conjunction `(&...)` as a premise or as the head, an
/// implication `(>...)` as a premise — compiles through `compileExpression`
/// into its compact (`and<N>`, `implication<N>`, or the public predicate
/// with that body, D-349), with the entity's integration rules; the
/// supporting compilers then prepare the new entities. The chain is rebuilt
/// with every variable bound at its first premise
/// (`ImplicationBuilder::reconstructImplicationFullBind`), the spelling
/// `ProofGridBuilder::canonicalConjecture` registers. A conjecture whose chain
/// was simple already keeps its own text.
///
/// @param conjecture The conjecture text; replaced by its compiled form.
/// @return None.
/// @invariant Every chain element of the result is simple
///            (`ce::expressionIsSimple`); an element that does not compile to
///            a simple atom asserts.
/// @see precompileStructuralOperators, compileExpression,
///      ProofGridBuilder::prepareBatch, ProofGridBuilder::canonicalConjecture.
void StructuralCompiler::compileConjecture(std::string& conjecture) {
    precompileStructuralOperators(conjecture);

    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> links;
    std::string head = ce::disintegrateImplication(conjecture, links, definitions.configurations());
    std::vector<std::string> premises;
    premises.reserve(links.size());
    for (const auto& link : links) premises.push_back(std::get<0>(link));

    bool compound = false;
    const auto compileElement = [&](std::string& element) {
        if (ce::expressionIsSimple(element)) return;
        compound = true;
        element = compileExpression(element);
        assert(ce::expressionIsSimple(element) && "compileConjecture: a chain element did not compile to a simple atom");
    };
    for (std::string& premise : premises) compileElement(premise);
    compileElement(head);
    if (!compound) return;   // a chain of atoms keeps its own text

    compileSupportingFamilies();
    conjecture = ImplicationBuilder::reconstructImplicationFullBind(premises, head);
}

/// @brief Resolve a single-witness existence head against already-compiled existence definitions for counterexample checking.
///
/// @details
/// Performs a strictly read-only lookup for conjectures whose conclusion is
/// a single-witness negated implication `!(>[w](left)!(right))` with simple
/// atomic sides. Encodes both sides identically to `compileExpression`'s
/// existence branch (marking free variables unchangeable via `root->arguments`
/// and using a collision-free local `comp_<k>` witness name) and queries
/// `CompilationReuse::tryLookupRepetition` under `"existence"`. On hit, rebuilds
/// the implication chain with the resolved `(existence<N>[args])` compact as
/// the conclusion; on miss or non-matching shape, returns `@p conjecture`
/// unchanged without minting any registry name or incrementing any counter.
///
/// @param conjecture Raw candidate conjecture text.
/// @return Rewritten conjecture with compact existence head on hit, or
///         `@p conjecture` unchanged on miss.
/// @invariant Strictly `const`; mutates no definition registry, reuse map, or counter.
/// @see CompilationReuse::tryLookupRepetition, compileConjecture.
std::string StructuralCompiler::tryResolveExistenceHeadForCe(const std::string& conjecture) const {
    if (conjecture.find("!(>") == std::string::npos) return conjecture;

    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
    const std::string head = ce::disintegrateImplication(conjecture, chain, definitions.configurations());
    if (chain.empty() || !startsWithSpan(StrSpan(head), "!(>", 3)) return conjecture;

    const std::vector<std::string> removed = gl::ExpressionParser::listLastRemovedArgs(head);
    const std::set<std::string> removedSet(removed.begin(), removed.end());
    if (removedSet.size() != 1 || removedSet.begin()->empty()) return conjecture;
    if (ce::orderByPattern(head, removedSet).size() != 1) return conjecture;

    struct TreeGuard {
        ce::TreeNode1* root;
        ~TreeGuard() { ce::deleteTree(root); }
    } guard{ ce::parseExpr(head) };
    if (guard.root == nullptr) return conjecture;

    int localCounter = 0;
    while (std::find(guard.root->arguments.begin(), guard.root->arguments.end(),
                     "comp_" + std::to_string(localCounter)) != guard.root->arguments.end()) {
        ++localCounter;
    }
    const std::string renamedHead = std::get<0>(gl::ExpressionParser::renameLastRemoved(head, localCounter));
    const std::pair<std::string, std::string> lr =
        gl::DefinitionExpansion::extractValues(renamedHead, definitions.coreExpressionMap);
    if (lr.first.empty() || lr.second.empty()) return conjecture;
    const std::string& leftExpr = lr.first;
    std::string rightExpr = lr.second;
    if (!rightExpr.empty() && rightExpr[0] == '!') rightExpr = rightExpr.substr(1);
    else rightExpr = std::string("!") + rightExpr;
    if (!ce::expressionIsSimple(leftExpr) || !ce::expressionIsSimple(rightExpr)) return conjecture;

    std::vector<EncodedExpression> simpleEncodedChain;
    simpleEncodedChain.reserve(2);
    simpleEncodedChain.push_back(EncodedExpression(leftExpr, "main"));
    simpleEncodedChain.push_back(EncodedExpression(rightExpr, "main"));
    for (EncodedExpression& ee : simpleEncodedChain) {
        for (const std::string& arg : guard.root->arguments) {
            for (std::vector<std::string>& argumentDescription : ee.arguments) {
                if (arg == argumentDescription[1]) argumentDescription[0] = "True";
            }
        }
    }

    std::string resolvedHead;
    if (!compilationReuse.tryLookupRepetition(simpleEncodedChain, {}, "existence", resolvedHead))
        return conjecture;

    std::vector<std::string> premises;
    premises.reserve(chain.size());
    for (const auto& entry : chain) premises.push_back(std::get<0>(entry));
    return ImplicationBuilder::reconstructImplicationFullBind(premises, resolvedHead);
}

/// @brief Compile the head of a loaded theorem to the compact its proving
///        batch installed.
///
/// @details
/// A theorem file stores a theorem in base form: every compiled compact
/// expanded (`DefinitionExpansion::expandToBaseForm`). The batch that proved a
/// theorem compiled its conjecture whole (`compileConjecture`), an AND
/// conclusion to one `and<N>` compact, so its rule has that compact as its
/// head. A batch that loads the theorem compiles the head back to it here:
/// a positive conjunction `(&...)` goes through `compileExpression`, the
/// conjecture path's compile entry, whose repetition map returns the existing
/// compact for the same body (`and<N>`, or the public predicate with that
/// body; I-323, I-226); the supporting compilers then prepare an entity the
/// compile minted, as `compileConjecture` does. A negated implication
/// `!(>...)`, an existence not yet compiled, goes through `compileExpression`
/// to its `existence<N>`. Every other head is returned as it is. Runs only on
/// the single-threaded load seams, because compiling mints registry entries
/// (D-905).
///
/// @param head The head of a loaded theorem's implication chain
///        (`ce::disintegrateImplication`).
/// @return The compiled head: `existence<N>` for an `!(>` head, the and
///         compact for a `(&` head, otherwise @p head.
/// @invariant A conjunction head compiles to a simple atom of an `and`
///            entity (asserted).
/// @see compileLoadedTheorem, compileConjecture,
///      BlockMailProcessor::broadcastTheorems.
std::string StructuralCompiler::compileTheoremHead(const std::string& head) {
    if (startsWithSpan(StrSpan(head), "!(>", 3)) return compileExpression(head);
    if (!startsWithSpan(StrSpan(head), "(&", 2)) return head;
    const std::string compiled = compileExpression(head);
    assert(ce::expressionIsSimple(compiled)
        && "compileTheoremHead: a conjunction head compiles to a simple atom");
    const LogicalEntity* entity = definitions.compiledEntity(extractExpressionUniversalSpan(StrSpan(compiled)));
    assert(entity != nullptr && entity->category == "and"
        && "compileTheoremHead: a conjunction head compiles to an and entity");
    compileSupportingFamilies();
    return compiled;
}

/// @brief Compile a theorem read from a theorem file for loading: its
///        structural operators, then its head.
///
/// @details
/// The one compile of every theorem-load path (I-1): the proved theorems of
/// the precursor batches and the external theorems, before they are installed
/// (`Prover::analyzeExpressions`, `BlockMailProcessor::broadcastTheorems`), as
/// rules of the conjecture filter's check blocks (`Prover::runCeFilterOnly`)
/// and in the compression pools (`Prover::analyzeExpressions`,
/// `run_modes::fullRun`). `precompileStructuralOperators` first compiles every
/// `!(&...)` and `!(>...)`; then `compileTheoremHead` compiles the head, an
/// AND conclusion to the `and<N>` compact its proving batch used. A theorem
/// whose head changes is rebuilt with every variable bound at its first
/// premise (`ImplicationBuilder::reconstructImplication`), the form
/// `broadcastTheorems` rebuilds, so every load path holds one text per
/// theorem: the theorem store matches the compression pool's text against the
/// broadcast's original. A theorem whose head stays keeps the text
/// `precompileStructuralOperators` gave. Premises are not compiled here.
///
/// @param theorem The theorem text in base form; replaced by its loaded form.
/// @return None.
/// @invariant Idempotent: a second call leaves the text as it is.
/// @see compileTheoremHead, precompileStructuralOperators.
void StructuralCompiler::compileLoadedTheorem(std::string& theorem) {
    precompileStructuralOperators(theorem);
    if (theorem.find("(&") == std::string::npos && theorem.find("!(>") == std::string::npos)
        return;
    std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> links;
    const std::string head = ce::disintegrateImplication(theorem, links, definitions.configurations());
    const std::string compiledHead = compileTheoremHead(head);
    if (compiledHead == head) return;   // the head is the proving batch's already
    std::vector<std::string> premises;
    premises.reserve(links.size());
    for (const auto& link : links) premises.push_back(std::get<0>(link));
    theorem = ImplicationBuilder::reconstructImplication(premises, compiledHead);
}

/// @brief Compile, once, the extensionality entity of a non-digit
        ///        definition set.
        ///
        /// @details
        /// Finds the membership operator (`in`, `in2`, `in3`) whose last slot
        /// carries @p label — asserts when none does (no extensionality for
        /// that type). Compiles its subset implication
        /// `(>[x..](m[x..,A])(m[x..,B]))` through the ordinary expression
        /// compiler, with non-numeric names so no bound variable meets a free
        /// one. An existing compact with the same body is reused: a numbered
        /// `implication<N>`, or the configured definition whose whole body is
        /// this implication (`subset[X,Y]` for sets in FTA), whose public name
        /// replaces every numbered equivalent (D-349) and is itself the rule's
        /// compact form (D-467). The compact instance's argument order fixes
        /// which formal is `A`. Runs only on the single-threaded registration
        /// seams, because compiling mints registry entries.
        ///
        /// @param label A definition set other than `(1)`.
        /// @invariant At most one entity per label.
        /// @see typedEqualityEntity, ensureTypedEqualityEntityForTheorem.
/// @return None.
void StructuralCompiler::ensureTypedEqualityEntity(StrSpan label) {
            assert(!equalSpans(label, StrSpan("(1)", 3))
                && "ensureTypedEqualityEntity: digits need no extensionality");
            if (definitions.typedEqualityEntity(label) != nullptr) return;

            static const char* const kMembership[] = { "in", "in2", "in3" };
            std::string op;
            int opArity = 0;
            for (const char* m : kMembership) {
                const ce::CoreExpressionConfig* cfg =
                    definitions.coreConfig(StrSpan(m, static_cast<int32_t>(std::strlen(m))));
                if (cfg == nullptr) continue;
                const std::pair<std::string, bool>* ds = gl::CompiledDefinitionRegistry::findDefinitionSet(cfg, cfg->arity);
                if (ds != nullptr && equalSpans(StrSpan(ds->first), label)) {
                    op = m;
                    opArity = cfg->arity;
                    break;
                }
            }
            assert(!op.empty() && "ensureTypedEqualityEntity: no membership operator carries this definition set");

            std::string bound;
            for (int i = 1; i < opArity; ++i) {
                if (i > 1) bound += ",";
                bound += "ext_x" + std::to_string(i);
            }
            const std::string body = "(>[" + bound + "](" + op + "[" + bound + ",ext_A])("
                + op + "[" + bound + ",ext_B]))";
            // Not compileImplicationToCompact: its numbered-name contract
            // serves mailed implications, while a configured definition may
            // own this body (D-349).
            const std::string compact = compileExpression(body);
            assert(ce::expressionIsSimple(compact)
                && "ensureTypedEqualityEntity: subset implication did not compile to a simple compact");
            const LogicalEntity* subsetEntity = definitions.compiledEntity(extractExpressionSpan(StrSpan(compact)));
            assert(subsetEntity != nullptr && subsetEntity->category == "implication"
                && "ensureTypedEqualityEntity: subset compact is not a compiled implication");

            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(StrSpan(compact), args, ExecutionParameters::MAX_ARITY);
            assert(argN == 2 && "ensureTypedEqualityEntity: subset compact must take the two sets");
            const bool aFirst = equalSpans(args[0], StrSpan("ext_A", 5));
            assert((aFirst ? equalSpans(args[1], StrSpan("ext_B", 5))
                           : (equalSpans(args[0], StrSpan("ext_B", 5))
                              && equalSpans(args[1], StrSpan("ext_A", 5))))
                && "ensureTypedEqualityEntity: subset compact arguments are not the two sets");
            const std::string name = extractExpressionSpan(StrSpan(compact)).toStdString();
            const std::string subsetAB = "(" + name + (aFirst ? "[u_1,u_2])" : "[u_2,u_1])");
            const std::string subsetBA = "(" + name + (aFirst ? "[u_2,u_1])" : "[u_1,u_2])");

            CompiledDefinitionRegistry::TypedEqualityEntity typed;
            typed.label = label.toStdString();
            typed.entity = LogicalEntity("and", { subsetAB, subsetBA }, "(=[u_1,u_2])", 2);
            // The extensionality rule (both subset implications imply the
            // equality) is the entity's integration set, compiled at its
            // creation like every other entity's.
            typed.entity.integrationImplications =
                integrationRuleCompiler.compileIntegrationFamily(typed.entity, false);
            definitions.typedEqualityEntities.push_back(std::move(typed));
            definitions.markTypedEqDirty();
            definitions.syncStaticImage();
        }

/// @brief Verify that compiled implication heads resolve to registered definitions.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @return None.
void StructuralCompiler::checkCompiledCoreExpressionMap() {
            // Local helper struct for recursion to verify no nested implications exist.
            struct DeepChecker {
                const CompiledExpressionMap& definitions;

                DeepChecker(const CompiledExpressionMap& defs) : definitions(defs) {}

                void check(const std::string& expression) const {
                    // 1. Identify the core entity name from the expression string
                    std::string core = extractExpressionUniversalSpan(StrSpan(expression)).toStdString();

                    auto it = definitions.find(core);

                    // Base Case 1: The core MUST be in our compiled map.
                    // If it is missing, we assert failure instead of treating it as a variable/primitive.
                    if (it == definitions.end()) {
                        std::cerr << "Assertion Failed: Core expression not found in definitions." << std::endl;
                        std::cerr << "  Expression: " << expression << std::endl;
                        std::cerr << "  Core: " << core << std::endl;
                        assert(false && "Core expression not found in compiled expressions.");
                    }

                    const LogicalEntity& le = it->second;

                    // 2. Nested implication: ACCEPTED — recursion stop.
                    // The historical "the prover does not support an implication
                    // as a constituent of another compiled expression" invariant
                    // is RETIRED per explicit user decision
                    // (see D-76). It predated
                    // top-level implication compaction: a top-level mail
                    // implication is now compiled to compact implication<N>
                    // form, so an implication<N> legitimately appears as a
                    // constituent — e.g. the head of a multi-premise theorem
                    // (whose inner > the compaction recurses), or a member of a
                    // hand-defined `and` operator like fXY / identity after
                    // cross-batch compact-name reuse. Treat it like an atomic
                    // leaf: stop here, do not recurse into its chain. The
                    // "core not found" guard above stays in force for the
                    // and/existence elements still walked below.
                    if (le.category == "implication") {
                        return;
                    }

                    // Base Case 2: Atomic entities stop the recursion.
                    if (le.category == "atomic") {
                        return;
                    }

                    // 3. Recursive Step
                    // For categories like "and", "existence", etc., we must deep dive into their elements.
                    for (const std::string& subElement : le.elements) {
                        check(subElement);
                    }
                }
            };

            DeepChecker checker(definitions.compiledExpressions);

            // Iterate through all compiled LogicalEntities
            for (auto it = definitions.compiledExpressions.begin(); it != definitions.compiledExpressions.end(); ++it) {
                const LogicalEntity& le = it->second;

                // We only initiate the deep check if the top-level entity is itself an implication.
                // We want to ensure that NONE of its constituents (body or head) contain an implication.
                if (le.category == "implication") {
                    checker.check(le.elements.back());
                }
            }
        }

} // namespace gl
