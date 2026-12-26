/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "compilation_reuse.hpp"
#include "compiled_definition_registry.hpp"
#include <algorithm>
#include <set>

namespace gl {

/// @brief Bind the definition stores used by reuse operations.
/// @details References remain valid for this compiler instance lifetime.
/// @param definitions Definition registry supplying the private stores.
/// @return Constructed reuse component.
CompilationReuse::CompilationReuse(CompiledDefinitionRegistry& definitions)
    : definitions(definitions), compiledExpressions(definitions.compiledExpressions), coreExpressionMap(definitions.coreExpressionMap) {}

/// @brief Retain a public OR's argument mapping for an ordered body.
/// @details Replaces the same body's cached mapping in its existing order.
/// @param elements Ordered normalized OR elements.
/// @param name Retained public predicate.
/// @param positions Argument positions in the retained predicate.
/// @return None.
void CompilationReuse::rememberOrReuse(const std::vector<std::string>& elements,
    const std::string& name, const std::vector<int>& positions) {
    compiledOrReuse[elements] = {name, positions};
}

/// @brief Restore one generated-name replacement from compilation input.
/// @details A repeated replacement must agree exactly with its stored row.
/// @param name Generated name to replace.
/// @param replacement Retained name and argument permutation.
/// @return None.
void CompilationReuse::restoreReplacement(const std::string& name,
    const CompilationReplacement& replacement) {
    const auto inserted = compilationReplacements.emplace(name, replacement);
    assert(inserted.second || (inserted.first->second.target == replacement.target
        && inserted.first->second.arguments == replacement.arguments));
}

/// @brief Clear reuse indexes and replacement metadata for a fresh compiler input.
/// @details The record of renamed existences is cleared with them.
/// Definition stores and the public-name phase state are unchanged.
/// @return None.
void CompilationReuse::clear() {
    repetitionExclusionMap.clear(); namedRepetitionExclusionMap.clear();
    compiledOrReuse.clear(); namedCompilationOrder.clear();
    namedCompilationNames.clear(); compilationReplacements.clear();
    compilationAliases.clear(); renamedExistences.clear();
}
/// @brief Replace the complete value state with a recorded one.
///
/// @details
/// Every reuse index, the replacement metadata, the record of renamed
/// existences and the public-name phase flag become copies of @p recorded;
/// the bound definition stores are not touched. The caller installs the
/// matching registry, so the restored indexes name the entities they were
/// recorded with.
///
/// @param recorded State read through `state` from a component whose registry
///        equals this component's registry.
/// @return None.
/// @see state
void CompilationReuse::restoreState(const CompilationReuseState& recorded) {
    static_cast<CompilationReuseState&>(*this) = recorded;
}
/// @brief Reuse or register a structurally equivalent compiled definition.
///
/// @details Preserves category separation, registration order and argument mappings.
/// @param encodedTail Ordered premise expressions.
/// @param encodedHead Ordered head expressions.
/// @param newCoreExpressionName Candidate generated or public name.
/// @param category Logical definition category.
/// @param force Whether this is a forced public registration.
/// @param defaultSignature Public signature retained for forced registration.
/// @return Retained compact expression.
std::string CompilationReuse::excludeRepetitions(const std::vector<EncodedExpression>& encodedTail, const std::vector<EncodedExpression>& encodedHead, const std::string& newCoreExpressionName, const std::string& category, const bool force, const std::string defaultSignature) {
            std::string result;

			std::vector<EncodedExpression> encodedList = encodedTail;
			encodedList.insert(encodedList.end(), encodedHead.begin(), encodedHead.end());
            std::pair<NormalizedKey, std::map<std::string, std::string>> pr2 = gl::CompilationNormalizer::makeNormalizedEncodedKey(encodedList, 2);
            std::vector<std::string> splitNK = splitNormalizedKey(pr2.first.data);

            // Every definition, public or numbered, is keyed by its canonical
            // body as the registry reads it (registryReuseKey): one key per
            // definition, found whatever the premise order and variable
            // names of the body at hand, and for an and or an existence its
            // existence witness order and public synonyms. A body without
            // premises is
            // neither looked up nor registered.
            const bool keyed = !encodedTail.empty();
            const auto canonical = keyed ? registryReuseKey(encodedTail, encodedHead, category)
                : std::pair<std::vector<std::string>, std::map<std::string, std::string>>{};

            if (force)
            {
                std::map<std::string, std::string> replacementMap;

                std::vector<std::string> argsDefaultSignature = ce::getArgs(defaultSignature);
                // Pass .begin() and .end() iterators
                assert(std::set<std::string>(argsDefaultSignature.begin(), argsDefaultSignature.end()).size() == argsDefaultSignature.size());

				for (int ind = 1; ind <= static_cast<int>(argsDefaultSignature.size()); ind++)
                {
                    std::string value = "u_" + std::to_string(ind);

                    assert(!startsWithSpan(StrSpan(argsDefaultSignature[static_cast<std::size_t>(ind) - 1]), "u_", 2));
                    std::string key = "u_" + argsDefaultSignature[static_cast<std::size_t>(ind) - 1];
                    replacementMap[key] = value;
                }
                std::map<std::string, std::string> revUnchMap = gl::CompilationNormalizer::createReverseUnchangeableMap(replacementMap, pr2.second);

                std::vector<std::string> renSplitNK;
                for (const auto& elem : splitNK)
                {
                    renSplitNK.push_back(ce::replaceKeysInString(elem, revUnchMap));
                }

                splitNK = renSplitNK;
                pr2.first.data = splitNK;
                pr2.second = replacementMap;
            }

            // Category-keyed lookup: see repetitionExclusionMap declaration. A
            // forced public registration never reuses, so it looks nothing up.
            const CompilationReuseMap::const_iterator it = (force || !keyed) ? repetitionExclusionMap.end()
                : repetitionExclusionMap.find(std::make_pair(canonical.first, category));
            if (it != repetitionExclusionMap.end())
            {
                const std::tuple<std::map<std::string, std::string>,
                    std::string,
                    std::vector<std::string>>&tpl = it->second;
                const std::map<std::string, std::string>& namePermutation = std::get<0>(tpl);
                const std::string& coreExpression = std::get<1>(tpl);
				const std::vector<std::string>& mainNormalizedDefinition = std::get<2>(tpl);

				std::map<std::string, std::string> combinedMap = gl::CompilationNormalizer::combineUnchangeablePaths(canonical.second, namePermutation);
				std::string args = gl::CompilationNormalizer::createArgList(combinedMap);

				std::string expression = "(" + coreExpression;
				expression += args;
				expression += ")";
				result = expression;
            }
            else
            {
				int numUnchArgs = 0;

                if (keyed)
                {
                    // One entry: the canonical key, its slots mapped to the
                    // slots of the definition's own signature (the stored order,
                    // or the declared order of a public signature).
                    std::map<std::string, std::string> reverseUnchMap = gl::CompilationNormalizer::createReverseUnchangeableMap(pr2.second, canonical.second);
                    numUnchArgs = static_cast<int>(reverseUnchMap.size());
                    const std::string coreName = force
                        ? extractExpressionUniversalSpan(StrSpan(defaultSignature)).toStdString()
                        : newCoreExpressionName;
                    registerCompilationReuse(std::make_pair(canonical.first, category),
                        std::make_tuple(reverseUnchMap, coreName, splitNK), force);
                }

                if (!force)
                {
                    std::string signature = "(" + newCoreExpressionName + "[";
                    for (int index = 1; index <= numUnchArgs; index++)
                    {
                        signature += "u_" + std::to_string(index) + ",";
                    }
                    if (numUnchArgs > 0)
                    {
                        signature.pop_back(); // remove the trailing comma the loop appended
                    }
                    // numUnchArgs == 0: no comma was appended; popping would eat
                    // the '[' and yield the malformed "(nameN])". A zero-free-arg
                    // compile (a fully-bound theorem) must yield "(nameN[])".
                    signature += "])";

                    {
                        std::string preservedDS;
                        auto itPrev = compiledExpressions.find(newCoreExpressionName);
                        const bool isNew = (itPrev == compiledExpressions.end());
                        if (!isNew)
                            preservedDS = itPrev->second.definedSet;
                        compiledExpressions[newCoreExpressionName] = LogicalEntity(category, splitNK, signature, numUnchArgs, preservedDS);
                        definitions.markCompiledEntityDirty(newCoreExpressionName, category, isNew);
                        if (category == "or") definitions.indexCompiledOr(newCoreExpressionName);
                    }

                    std::string args = gl::CompilationNormalizer::createArgList(pr2.second);

                    std::string expression = "(" + newCoreExpressionName;
                    expression += args;
                    expression += ")";
                    result = expression;
                }
                else
                {
                    std::string coreExpressionName = extractExpressionUniversalSpan(StrSpan(defaultSignature)).toStdString();
                    std::string signature = "(" + coreExpressionName + "[";
                    for (int index = 1; index <= numUnchArgs; index++)
                    {
                        signature += "u_" + std::to_string(index) + ",";
                    }
                    if (numUnchArgs > 0)
                    {
                        signature.pop_back(); // remove the trailing comma the loop appended
                    }
                    // numUnchArgs == 0: no comma was appended; popping would eat
                    // the '[' and yield the malformed "(nameN])". A zero-free-arg
                    // compile (a fully-bound theorem) must yield "(nameN[])".
                    signature += "])";

                    {
                        std::string preservedDS;
                        auto itPrev = compiledExpressions.find(coreExpressionName);
                        const bool isNew = (itPrev == compiledExpressions.end());
                        if (!isNew)
                            preservedDS = itPrev->second.definedSet;
                        compiledExpressions[coreExpressionName] = LogicalEntity(category, splitNK, signature, numUnchArgs, preservedDS);
                        definitions.markCompiledEntityDirty(coreExpressionName, category, isNew);
                        if (category == "or") definitions.indexCompiledOr(coreExpressionName);
                    }
                    result = defaultSignature;
                }


            }

			return result;
        }

/// @brief Look up a structurally equivalent compiled definition without registering or mutating state.
///
/// @details
/// Computes the canonical reuse key (`registryReuseKey`) for `@p encodedTail`,
/// `@p encodedHead`, and `@p category`, and queries `repetitionExclusionMap`.
/// When a matching compiled definition already exists, reconstructs its
/// instantiated compact expression with `combineUnchangeablePaths` and
/// `createArgList` without mutating any reuse map, definition table, or name
/// counter. When `@p encodedTail` is empty or no entry matches, leaves
/// `@p outCompact` unmodified and returns `false`.
///
/// @param encodedTail Ordered premise expressions.
/// @param encodedHead Ordered head expressions.
/// @param category Logical definition category (`"existence"`, `"and"`, etc.).
/// @param outCompact Output compact expression `(name[args])` on hit.
/// @return True iff an existing compiled definition matched in the registry.
/// @invariant Pure and read-only; mutates no registry, counter, or reuse map.
/// @see excludeRepetitions, registryReuseKey.
bool CompilationReuse::tryLookupRepetition(
    const std::vector<EncodedExpression>& encodedTail,
    const std::vector<EncodedExpression>& encodedHead,
    const std::string& category,
    std::string& outCompact) const {
    if (encodedTail.empty()) return false;
    const auto canonical = registryReuseKey(encodedTail, encodedHead, category);
    const CompilationReuseMap::const_iterator it =
        repetitionExclusionMap.find(std::make_pair(canonical.first, category));
    if (it == repetitionExclusionMap.end()) return false;
    const std::map<std::string, std::string>& namePermutation = std::get<0>(it->second);
    const std::string& coreExpression = std::get<1>(it->second);
    const std::map<std::string, std::string> combinedMap =
        gl::CompilationNormalizer::combineUnchangeablePaths(canonical.second, namePermutation);
    const std::string args = gl::CompilationNormalizer::createArgList(combinedMap);
    outCompact = "(" + coreExpression + args + ")";
    return true;
}

/// @brief Find a compiled OR by its ordered defining elements.
///
/// @details Preserves category separation, registration order and argument mappings.
/// An exact-list lookup: the reuse records `rememberOrReuse` made for ordered
/// lists, then the registry's ors with exactly these elements. No production
/// code calls it since the subset-exclusion compile resolves a reduced or by its
/// canonical body (`OrRuleCompiler::findOrMintOrOperator`,
/// D-846); the unit tests keep it as the oracle
/// that a reduced or or a remembered ordered list is registered.
/// @param elems Ordered defining elements.
/// @param elemN Number of elements.
/// @param argumentPositions Optional destination for retained argument positions.
/// @param capacity Capacity of the optional destination.
/// @return Stable retained name, or null for the defined no-match case.
const std::string* CompilationReuse::compiledOrByElements(const StrSpan* elems, int32_t elemN, int* argumentPositions, int capacity) const {
            for (const auto& [elements, retained] : compiledOrReuse) {
                if (static_cast<int32_t>(elements.size()) != elemN) continue;
                bool same = true;
                for (int32_t i = 0; i < elemN && same; ++i)
                    same = equalSpans(StrSpan(elements[i]), elems[i]);
                if (!same) continue;
                assert(argumentPositions == nullptr || capacity >= static_cast<int>(retained.second.size()));
                for (std::size_t i = 0; i < retained.second.size(); ++i) {
                    assert(argumentPositions != nullptr || retained.second[i] == static_cast<int>(i + 1));
                    if (argumentPositions != nullptr) argumentPositions[i] = retained.second[i];
                }
                return &retained.first;
            }
            for (const auto& [name, le] : compiledExpressions) {
                if (le.category != "or") continue;
                if (static_cast<int32_t>(le.elements.size()) != elemN) continue;
                bool eq = true;
                for (int32_t i = 0; i < elemN && eq; ++i) {
                    eq = equalSpans(StrSpan(le.elements[i]), elems[i]);
                }
                if (eq) {
                    if (argumentPositions != nullptr) {
                        assert(capacity >= le.arity);
                        for (int i = 0; i < le.arity; ++i) argumentPositions[i] = i + 1;
                    }
                    return &name;
                }
            }
            return nullptr;
        }

/// @brief The repetition-map key of a body: its canonical order, normalized.
///
/// @details
/// Puts the premises in canonical order (`CompilationNormalizer::canonicalCombination`),
/// appends the head, normalizes the list in mode 2 and splits it into element
/// strings. Two bodies that differ only in premise order and variable names
/// get the same key. The mapping names, for every variable of the body as
/// given, its normalized spelling in the key: `u_<k>` for the k-th distinct
/// `u_` variable of the canonical order, the k-th bound variable as `k`.
///
/// @param tail Premises in any order.
/// @param head Elements kept after the premises (an implication's conclusion).
/// @return The key elements and the variable mapping.
/// @see CompilationNormalizer::canonicalCombination, excludeRepetitions,
///      compilationReuseEntries
std::pair<std::vector<std::string>, std::map<std::string, std::string>> CompilationReuse::canonicalReuseKey(
    const std::vector<EncodedExpression>& tail, const std::vector<EncodedExpression>& head) {
    std::vector<EncodedExpression> list = gl::CompilationNormalizer::canonicalCombination(tail, head);
    list.insert(list.end(), head.begin(), head.end());
    const auto normalized = gl::CompilationNormalizer::makeNormalizedEncodedKey(list, 2);
    return {splitCompilationKey(list, normalized.first.data), normalized.second};
}

/// @brief The repetition-map key of a body as the registry reads it.
///
/// @details
/// The key every registration and every lookup of the repetition map uses.
/// The body of an `existence` is first read as its flattened chain
/// (`flattenedExistenceChain`), so two chains that bind the same witnesses in
/// another order share a key. In the body of an `and` or an `existence`
/// every element that applies an alias is then read as the application of
/// the alias's winner (`resolvedAliases`), so a body applying one public
/// name of an entity meets the same body applying another. An `or` and an
/// implication keep every name: the or of an OR theorem must store exactly
/// the disjuncts its proof derived (the verifier's `check_or_theorem` and
/// the Lean certificate compare them literally), and an implication is a
/// rule whose premises and head name the predicates it matches and derives
/// (an integration rule of an alias must compile to a compact that derives
/// the alias itself, `IntegrationRuleCompiler::compactOf`). The result is
/// `canonicalReuseKey` of those premises and that head. Only the key is
/// computed this way: the stored elements of a definition stay as compiled.
/// The orientation of an equality is part of the key everywhere: a proof
/// states `a = b` and `b = a` as two statements.
///
/// @param tail Premises in any order (every element of a body without a head).
/// @param head Elements kept after the premises (an implication's conclusion).
/// @param category Logical category of the body (`and`, `or`, `existence`,
///        `implication`).
/// @return The key elements and the mapping from every variable of the read
///         body to its spelling in the key, as `canonicalReuseKey` returns it.
///         A witness the flattening introduces is bound and named `#<k>`.
/// @invariant Reads the registry only; registers nothing.
/// @see canonicalReuseKey, flattenedExistenceChain, resolvedAliases,
///      excludeRepetitions, compilationReuseEntries
std::pair<std::vector<std::string>, std::map<std::string, std::string>> CompilationReuse::registryReuseKey(
    const std::vector<EncodedExpression>& tail, const std::vector<EncodedExpression>& head,
    const std::string& category) const {
    if (category == "implication" || category == "or") return canonicalReuseKey(tail, head);
    const std::vector<EncodedExpression> premises =
        resolvedAliases(category == "existence" ? flattenedExistenceChain(tail) : tail);
    return canonicalReuseKey(premises, resolvedAliases(head));
}

/// @brief The elements of an existence chain, every nested numbered
///        existence and conjunction replaced by its own elements.
///
/// @details
/// An existence binds one witness and states the conjunction of its elements,
/// so a positive element that applies a numbered `existence<N>` or `and<N>`
/// entity can be replaced by that entity's elements: its signature
/// parameters become the application's arguments (each with its kind, bound
/// or unchangeable, as the application has it), and each witness of the
/// entity (a bound variable of its elements) becomes a fresh bound variable
/// `#<k>`, numbered from 1 in the order of the walk. The replacement repeats
/// for the elements it produces, so the result applies no positive numbered
/// existence or conjunction. A public name, a negated element and any other
/// element are kept as they are. The result's order is the walk's: each
/// element in place of the application it replaces.
///
/// @param chain Elements of an existence body, any variable naming.
/// @return The flattened elements, each with its text written from its
///         arguments where it was rebuilt.
/// @invariant A numbered `existence<N>` or `and<N>` name applies a
///            registered entity of that category with as many parameters as
///            the application has arguments, and every unchangeable variable
///            of the entity's elements is one of its parameters (asserted).
///            No variable of @p chain starts with `#` (asserted for the bound
///            ones the walk could meet).
/// @see registryReuseKey
std::vector<EncodedExpression> CompilationReuse::flattenedExistenceChain(const std::vector<EncodedExpression>& chain) const {
    std::set<std::string> boundNames;
    for (const auto& element : chain)
        for (const auto& argument : element.arguments)
            if (argument[0] != "True") boundNames.insert(argument[1]);
    std::vector<EncodedExpression> flat;
    int witnessCount = 0;
    const auto expand = [&](const auto& self, const EncodedExpression& element) -> void {
        const bool numbered = isNumberedCompilationName(element.name, "existence")
            || isNumberedCompilationName(element.name, "and");
        if (element.negation || !numbered) {
            flat.push_back(element);
            return;
        }
        const auto entity = compiledExpressions.find(element.name);
        assert(entity != compiledExpressions.end()
            && "flattenedExistenceChain: a numbered name applies a registered entity");
        assert(isNumberedCompilationName(element.name, entity->second.category)
            && "flattenedExistenceChain: a numbered name carries its entity's category");
        const std::vector<std::string> parameters = ce::getArgs(entity->second.signature);
        assert(parameters.size() == element.arguments.size()
            && "flattenedExistenceChain: an application has its entity's arity");
        std::map<std::string, std::size_t> slotOf;
        for (std::size_t index = 0; index < parameters.size(); ++index)
            assert(slotOf.emplace(parameters[index], index).second);
        std::map<std::string, std::string> witnesses;
        for (const auto& text : entity->second.elements) {
            const EncodedExpression stored(text, element.validityName);
            EncodedExpression substituted;
            substituted.name = stored.name;
            substituted.negation = stored.negation;
            substituted.validityName = element.validityName;
            for (const auto& argument : stored.arguments) {
                if (argument[0] == "True") {
                    const auto slot = slotOf.find("u_" + argument[1]);
                    assert(slot != slotOf.end()
                        && "flattenedExistenceChain: every unchangeable variable of an entity is a parameter");
                    substituted.arguments.push_back(element.arguments[slot->second]);
                    continue;
                }
                auto witness = witnesses.find(argument[1]);
                if (witness == witnesses.end()) {
                    const std::string fresh = "#" + std::to_string(++witnessCount);
                    assert(!boundNames.count(fresh) && "flattenedExistenceChain: a fresh witness is new");
                    witness = witnesses.emplace(argument[1], fresh).first;
                }
                substituted.arguments.push_back({"False", witness->second, "-1", "0", witness->second});
            }
            substituted.maxIterationNumber = EncodedExpression::computeMaxIterationNumber(substituted.arguments);
            substituted.original = gl::CompilationNormalizer::spelling(substituted);
            self(self, substituted);
        }
    };
    for (const auto& element : chain) expand(expand, element);
    return flat;
}

/// @brief Read every application of an alias as the application of its
///        winner.
///
/// @details
/// An element whose operator is an alias (`aliases`) is rewritten into the
/// winner's application: position j of the winner takes the alias
/// application's argument at the one-based position the alias records for j.
/// A chain of aliases is followed to its end. Every other element is kept.
/// Polarity is kept; the text of a rewritten element is written from its new
/// arguments.
///
/// @param list Elements in any order.
/// @return The elements in the same order, none applying an alias.
/// @invariant An alias application has the alias's arity; aliases form no
///            cycle (asserted).
/// @see registryReuseKey, registerCompilationReuse, aliases
std::vector<EncodedExpression> CompilationReuse::resolvedAliases(const std::vector<EncodedExpression>& list) const {
    std::vector<EncodedExpression> resolved;
    resolved.reserve(list.size());
    for (const auto& element : list) {
        auto alias = compilationAliases.find(element.name);
        if (alias == compilationAliases.end()) {
            resolved.push_back(element);
            continue;
        }
        EncodedExpression rewritten = element;
        std::set<std::string> seen;
        while (alias != compilationAliases.end()) {
            assert(seen.insert(rewritten.name).second && "resolvedAliases: aliases form a cycle");
            const CompilationReplacement& instruction = alias->second;
            assert(instruction.arguments.size() == rewritten.arguments.size()
                && "resolvedAliases: an alias application has the alias's arity");
            std::vector<std::vector<std::string>> ordered;
            ordered.reserve(instruction.arguments.size());
            for (const int position : instruction.arguments) {
                assert(position > 0 && static_cast<std::size_t>(position) <= rewritten.arguments.size());
                ordered.push_back(rewritten.arguments[static_cast<std::size_t>(position) - 1]);
            }
            rewritten.arguments = std::move(ordered);
            rewritten.name = instruction.target;
            alias = compilationAliases.find(rewritten.name);
        }
        rewritten.original = gl::CompilationNormalizer::spelling(rewritten);
        resolved.push_back(std::move(rewritten));
    }
    return resolved;
}

/// @brief The argument permutation from one definition to another with the
///        same reuse key.
///
/// @details
/// Both values map the slots of one key to their definitions' own signature
/// slots. Position j of the result names the one-based slot of @p source
/// that fills slot j of @p target, so `(source[x1..xn])` states the same as
/// `(target[x_p1..x_pn])`. This is the permutation of a retired numbered
/// definition (`replacements`) and of an alias (`aliases`).
///
/// @param source The reuse value of the definition whose applications are
///        rewritten.
/// @param target The reuse value of the retained definition.
/// @return The target's name with the one-based argument permutation.
/// @invariant Both values cover the same key slots and map them onto the
///            signature slots `u_1..u_n`; the result is a permutation of 1..n
///            (asserted).
/// @see retireNumberedCompilation, registerCompilationReuse
CompilationReplacement CompilationReuse::slotPermutation(const CompilationReuseValue& source, const CompilationReuseValue& target) {
    const auto& sourceMap = std::get<0>(source);
    const auto& targetMap = std::get<0>(target);
    assert(sourceMap.size() == targetMap.size());
    CompilationReplacement replacement{std::get<1>(target), std::vector<int>(targetMap.size(), 0)};
    for (const auto& [slot, targetArgument] : targetMap) {
        const auto sourceArgument = sourceMap.find(slot);
        assert(sourceArgument != sourceMap.end());
        assert(targetArgument.rfind("u_", 0) == 0 && sourceArgument->second.rfind("u_", 0) == 0);
        const int targetIndex = std::stoi(targetArgument.substr(2));
        const int sourceIndex = std::stoi(sourceArgument->second.substr(2));
        assert(targetIndex > 0 && static_cast<std::size_t>(targetIndex) <= replacement.arguments.size());
        replacement.arguments[static_cast<std::size_t>(targetIndex) - 1] = sourceIndex;
    }
    const std::set<int> positions(replacement.arguments.begin(), replacement.arguments.end());
    assert(positions.size() == replacement.arguments.size());
    assert(positions.empty() || (*positions.begin() == 1 && *positions.rbegin() == static_cast<int>(positions.size())));
    return replacement;
}

/// @brief Split a normalized key using the source expression arities.
///
/// @details Preserves category separation, registration order and argument mappings.
/// @param expressions Source expressions carrying their arities.
/// @param normalized Normalized key tokens in source order.
/// @return Ordered normalized expressions.
std::vector<std::string> CompilationReuse::splitCompilationKey(const std::vector<EncodedExpression>& expressions, const std::vector<std::string>& normalized) {
    std::vector<std::string> result;
    std::size_t position = 0;
    for (const auto& expression : expressions) {
        const auto arity = expression.arguments.size();
        assert(position + 2 + arity <= normalized.size());
        assert(normalized[position] == expression.name);
        std::string element = (expression.negation ? "!(" : "(") + normalized[position] + '[';
        assert(normalized[position + 1] == (expression.negation ? "True" : "False"));
        position += 2;
        for (std::size_t index = 0; index < arity; ++index) {
            if (index) element += ',';
            element += normalized[position++];
        }
        result.push_back(element + "])");
    }
    assert(position == normalized.size());
    return result;
}

/// @brief Register a reuse identity with existing public-name precedence.
///
/// @details Preserves category separation, registration order and argument
/// mappings. A public definition registered under a key whose public winner
/// has another name becomes an alias of the winner (`aliases`), with the
/// permutation from its slots to the winner's (`slotPermutation`); a later
/// registration of the same name records its alias again from its current
/// elements.
/// @param key Normalized body and logical category.
/// @param value Argument mapping, retained name and defining elements.
/// @param named Whether this is a public definition.
/// @return None.
/// @invariant The first public name of a key is no alias; a new or changed
///            alias is recorded before public names are frozen (asserted).
void CompilationReuse::registerCompilationReuse(const CompilationReuseKey& key, const CompilationReuseValue& value, bool named) {
    const auto& name = std::get<1>(value);
    if (named && namedCompilationNames.insert(name).second) namedCompilationOrder.push_back(name);
    auto winner = namedRepetitionExclusionMap.find(key);
    if (named && winner == namedRepetitionExclusionMap.end()) {
        winner = namedRepetitionExclusionMap.emplace(key, value).first;
    }
    if (named && std::get<1>(winner->second) == name) {
        assert(!compilationAliases.count(name) && "registerCompilationReuse: the first public name of a body is no alias");
    } else if (named) {
        // A later public name of the same body: the keys of definition
        // bodies read its applications as the first name's
        // (registryReuseKey). Both stay definitions.
        CompilationReplacement alias = slotPermutation(value, winner->second);
        const auto recorded = compilationAliases.find(name);
        if (recorded == compilationAliases.end() || recorded->second.target != alias.target
            || recorded->second.arguments != alias.arguments) {
            assert(!compilationNamesFrozen && "registerCompilationReuse: alias after proof-state creation");
            compilationAliases[name] = std::move(alias);
        }
    }
    if (winner != namedRepetitionExclusionMap.end()) {
        const auto previous = repetitionExclusionMap.find(key);
        if (previous != repetitionExclusionMap.end()
            && !namedCompilationNames.count(std::get<1>(previous->second))) {
            retireNumberedCompilation(previous->second, winner->second);
        }
        if (!named && compiledExpressions.count(name)) retireNumberedCompilation(value, winner->second);
        repetitionExclusionMap[key] = winner->second;
    } else {
        repetitionExclusionMap[key] = value;
    }
}

/// @brief The reuse identity of a compiled definition.
///
/// @details One entry: the key of the definition's elements as the registry
/// reads it (`registryReuseKey`, an implication's last element as head) with
/// the map from its canonical slots to the definition's own signature slots.
/// @param name Registered definition to inspect.
/// @return The definition's single reuse identity.
std::vector<std::pair<CompilationReuseKey, CompilationReuseValue>> CompilationReuse::compilationReuseEntries(const std::string& name) {
    assert(compiledExpressions.count(name));
    const auto& entity = compiledExpressions.at(name);
    assert(entity.category == "and" || entity.category == "or"
           || entity.category == "existence" || entity.category == "implication");
    assert(!entity.elements.empty() && "logical entity must have elements");
    std::vector<EncodedExpression> tail;
    for (const auto& element : entity.elements) tail.emplace_back(element, "main");
    std::vector<EncodedExpression> head;
    if (entity.category == "implication") {
        head.push_back(tail.back());
        tail.pop_back();
    }
    std::map<std::string, std::string> signature;
    for (const auto& argument : ce::getArgs(entity.signature)) signature[argument] = argument;
    const auto canonical = registryReuseKey(tail, head, entity.category);
    const auto mapping = gl::CompilationNormalizer::createReverseUnchangeableMap(signature, canonical.second);
    assert(mapping.size() == signature.size() && "every public signature slot must occur in its body");
    return {{CompilationReuseKey{canonical.first, entity.category},
             CompilationReuseValue{mapping, name, entity.elements}}};
}

/// @brief Restore the reuse identities of one loaded public definition.
///
/// @details Preserves category separation, registration order and argument mappings.
/// @param name Loaded public definition.
/// @return None.
void CompilationReuse::registerLoadedNamedCompilation(const std::string& name) {
    registerStoredCompilation(name, true);
}

/// @brief Register loaded public definitions, each after the public names
///        its body applies.
///
/// @details
/// The key of a definition body reads an alias application as its winner's
/// (`registryReuseKey`), so a public definition's key is right only once every
/// public name its body applies has been registered: registration decides whether that name is
/// an alias. The names are visited in the given order; before a name
/// registers, every public name of @p names that its elements apply, directly
/// or through the elements of numbered entities, registers first, in the
/// order the elements apply them. A compile registers in the same order,
/// since it compiles the definitions a body applies before the body, so the
/// first public name of a body, and with it every alias, is the same after a
/// load as after the compile that wrote the binary.
///
/// @param names Loaded public definitions, in the order to visit them.
/// @return None.
/// @invariant Every name is a registered definition; no public definition
///            applies itself through its elements (asserted).
/// @see registerLoadedNamedCompilation, CompilationPersistence::loadGlBinary
void CompilationReuse::registerLoadedNamedCompilations(const std::vector<std::string>& names) {
    std::set<std::string> pending(names.begin(), names.end());
    std::set<std::string> visiting;
    std::set<std::string> walkedNumbered;
    const auto visit = [&](const auto& self, const std::string& name) -> void {
        if (!pending.count(name)) return;
        assert(visiting.insert(name).second && "registerLoadedNamedCompilations: a public definition applies itself");
        assert(compiledExpressions.count(name) && "registerLoadedNamedCompilations: a loaded name is registered");
        // The public names the elements apply, read through numbered
        // entities; an operator outside the registry (an atomic predicate a
        // shared file omits) applies none.
        const auto walk = [&](const auto& walkSelf, const std::vector<std::string>& elements) -> void {
            for (const auto& element : elements) {
                const std::string core = EncodedExpression(element, "main").name;
                const auto entity = compiledExpressions.find(core);
                if (entity == compiledExpressions.end()) {
                    assert(!isNumberedCompilationName(core, "and") && !isNumberedCompilationName(core, "or")
                        && !isNumberedCompilationName(core, "existence")
                        && !isNumberedCompilationName(core, "implication")
                        && "registerLoadedNamedCompilations: a numbered entity a body applies is registered");
                    continue;
                }
                if (isNumberedCompilationName(core, entity->second.category)) {
                    if (walkedNumbered.insert(core).second) walkSelf(walkSelf, entity->second.elements);
                } else {
                    self(self, core);
                }
            }
        };
        walk(walk, compiledExpressions.at(name).elements);
        visiting.erase(name);
        pending.erase(name);
        registerLoadedNamedCompilation(name);
    };
    for (const auto& name : names) visit(visit, name);
}

/// @brief Register the normalized identities of an already stored definition.
/// @details Preserves the identity enumeration and public-name precedence order.
/// @param name Stored definition to register.
/// @param named Whether the definition carries a public name.
/// @return None.
void CompilationReuse::registerStoredCompilation(const std::string& name, bool named) {
    for (const auto& entry : compilationReuseEntries(name))
        registerCompilationReuse(entry.first, entry.second, named);
}

/// @brief Record the argument-correct replacement of a numbered definition.
///
/// @details Preserves category separation, registration order and argument mappings.
/// @param numbered Numbered definition being replaced.
/// @param named Retained public definition.
/// @return None.
void CompilationReuse::retireNumberedCompilation(const CompilationReuseValue& numbered, const CompilationReuseValue& named) {
    const std::string& oldName = std::get<1>(numbered);
    const std::string& newName = std::get<1>(named);
    if (oldName == newName || compilationReplacements.count(oldName)) return;
    assert(!namedCompilationNames.count(oldName) && namedCompilationNames.count(newName));
    assert(!compilationNamesFrozen && "named promotion after proof-state creation");
    compilationReplacements.emplace(oldName, slotPermutation(numbered, named));
}

/// @brief Rewrite and retire numbered definitions before proof consumers start.
///
/// @details Preserves category separation, registration order and argument
/// mappings. Every existence entity one of whose elements the rewrite renames
/// is added to the record of renamed existences (`renamedExistences`): the
/// rename can give an existence over a numbered element two public elements,
/// and with them the existence-implication list its mint did not compile
/// (I-209). A recorded existence the replacement retires is erased from the
/// record with its entity. The record grows over every call until
/// `takeRenamedExistences` consumes it.
/// @return None.
/// @invariant Afterwards every recorded name is a registered existence entity.
/// @see takeRenamedExistences,
///      ExistenceRuleCompiler::compileRenamedExistenceImplications.
void CompilationReuse::finalizeCompilationReplacements() {
    compiledOrReuse.clear();
    // Compose inherited replacement chains before erasing any intermediate
    // definition or retargeting a cache entry to its retained destination.
    auto flattened = compilationReplacements;
    for (const auto& [name, replacement] : compilationReplacements) {
        std::string signature = '(' + name + '[';
        for (std::size_t i = 0; i < replacement.arguments.size(); ++i) {
            if (i) signature += ',';
            signature += std::to_string(i + 1);
        }
        signature += "])";
        const auto rewritten = rewriteCompilationReferences(signature, compilationReplacements);
        auto& destination = flattened.at(name);
        destination.target = extractExpressionUniversalSpan(StrSpan(rewritten)).toStdString();
        const auto arguments = ce::getArgs(rewritten);
        destination.arguments.clear();
        for (const auto& argument : arguments) destination.arguments.push_back(std::stoi(argument));
        assert(compiledExpressions.count(destination.target));
    }
    compilationReplacements = std::move(flattened);
    // Two alias maps are the same when every alias has the same winner and
    // the same permutation.
    const auto sameAliases = [](const CompilationReplacements& left, const CompilationReplacements& right) {
        return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin(),
            [](const auto& a, const auto& b) {
                return a.first == b.first && a.second.target == b.second.target
                    && a.second.arguments == b.second.arguments;
            });
    };
    bool changed = true;
    bool rekeyAll = false;
    while (changed) {
        const auto previousCount = compilationReplacements.size();
        std::set<std::pair<std::string, std::size_t>> namedShapes;
        for (const auto& [key, value] : namedRepetitionExclusionMap) {
            (void)value;
            namedShapes.emplace(key.second, key.first.size());
        }
        // A flattened existence key can hold more elements than its entity,
        // so an existence entity is always keyed.
        for (const auto& [name, entity] : compiledExpressions) {
            if (!isNumberedCompilationName(name, entity.category)
                || compilationReplacements.count(name)
                || (entity.category != "existence"
                    && !namedShapes.count({entity.category, entity.elements.size()}))) continue;
            for (const auto& entry : compilationReuseEntries(name)) {
                const auto winner = namedRepetitionExclusionMap.find(entry.first);
                if (winner != namedRepetitionExclusionMap.end()) {
                    retireNumberedCompilation(entry.second, winner->second);
                    break;
                }
            }
        }
        changed = compilationReplacements.size() != previousCount;
        if (compilationReplacements.empty()) break;
        for (auto& [name, entity] : compiledExpressions) {
            bool elementRenamed = false;
            for (auto& element : entity.elements) {
                std::string rewritten = rewriteCompilationReferences(element, compilationReplacements);
                elementRenamed = elementRenamed || rewritten != element;
                element = std::move(rewritten);
            }
            if (elementRenamed && entity.category == "existence") renamedExistences.insert(name);
            for (auto& implication : entity.implications) implication = rewriteCompilationReferences(implication, compilationReplacements);
            for (auto& record : entity.integrationImplications)
                record.compact = rewriteCompilationReferences(record.compact, compilationReplacements);
            for (auto& rule : entity.supportingImplications)
                rule = rewriteCompilationReferences(rule, compilationReplacements);
            for (auto& rule : entity.composedSupportingImplications)
                rule = rewriteCompilationReferences(rule, compilationReplacements);
            for (auto& rule : entity.conjunctionRefutations) {
                rule.first = rewriteCompilationReferences(rule.first, compilationReplacements);
                rule.second = rewriteCompilationReferences(rule.second, compilationReplacements);
            }
            for (auto& rule : entity.contrapositives) {
                for (auto& source : rule.sources)
                    source = rewriteCompilationReferences(source, compilationReplacements);
                rule.sourceRule = rewriteCompilationReferences(rule.sourceRule, compilationReplacements);
                rule.reverseRule = rewriteCompilationReferences(rule.reverseRule, compilationReplacements);
            }
            for (auto& binder : entity.shotBinders)
                binder = rewriteCompilationReferences(binder, compilationReplacements);
            for (auto& shot : entity.shots) {
                shot.universal = rewriteCompilationReferences(shot.universal, compilationReplacements);
                for (auto& premise : shot.premises)
                    premise = rewriteCompilationReferences(premise, compilationReplacements);
                shot.head = rewriteCompilationReferences(shot.head, compilationReplacements);
            }
        }
        for (const auto& [name, replacement] : compilationReplacements) {
            (void)replacement;
            changed = compiledExpressions.erase(name) != 0 || changed;
            coreExpressionMap.erase(name);
            renamedExistences.erase(name);
        }
        if (changed || !compilationReplacements.empty()) {
            definitions.rebuildCompiledOrIndex();
            definitions.markCompiledExpressionsDirty();
            definitions.markStaticImageDirty();
        }
        for (auto& [name, config] : coreExpressionMap) {
            config.signature = rewriteCompilationReferences(config.signature, compilationReplacements);
            if (std::holds_alternative<std::string>(config.definition)) {
                config.definition = rewriteCompilationReferences(std::get<std::string>(config.definition), compilationReplacements);
            }
        }
        if (!compilationReplacements.empty()) definitions.markStaticImageDirty();
        CompilationReuseMap rewritten;
        for (const auto& [key, value] : repetitionExclusionMap) {
            if (rekeyAll || key.second == "existence") {
                // A flattened existence key reads the elements of the numbered
                // entities its chain applies, which the rewrite may have
                // changed, and an alias recorded after a key was computed
                // makes that key stale: such a key is computed again from the
                // current elements of the definition it names.
                const auto retired = compilationReplacements.find(std::get<1>(value));
                const std::string name = retired == compilationReplacements.end()
                    ? std::get<1>(value) : retired->second.target;
                for (const auto& entry : compilationReuseEntries(name)) rewritten[entry.first] = entry.second;
                continue;
            }
            std::vector<std::string> elements;
            bool affected = compilationReplacements.count(std::get<1>(value)) != 0;
            for (const auto& element : key.first) {
                elements.push_back(rewriteCompilationReferences(element, compilationReplacements));
                affected = affected || elements.back() != element;
            }
            if (!affected) {
                rewritten[key] = value;
                continue;
            }
            // A renamed element can move to another name group, so the
            // rewritten body is keyed canonically again.
            std::vector<EncodedExpression> tail;
            for (const auto& element : elements) tail.emplace_back(element, "main");
            std::vector<EncodedExpression> head;
            if (key.second == "implication") {
                head.push_back(tail.back());
                tail.pop_back();
            }
            const auto canonical = registryReuseKey(tail, head, key.second);
            auto mapping = gl::CompilationNormalizer::createReverseUnchangeableMap(std::get<0>(value), canonical.second);
            std::string name = std::get<1>(value);
            const auto replacement = compilationReplacements.find(name);
            if (replacement != compilationReplacements.end()) {
                const auto& permutation = replacement->second.arguments;
                for (auto& [slot, argument] : mapping) {
                    (void)slot;
                    const int oldIndex = std::stoi(argument.substr(2));
                    const auto found = std::find(permutation.begin(), permutation.end(), oldIndex);
                    assert(found != permutation.end());
                    argument = "u_" + std::to_string(std::distance(permutation.begin(), found) + 1);
                }
                name = replacement->second.target;
            }
            assert(compiledExpressions.count(name));
            rewritten[{canonical.first, key.second}] =
                CompilationReuseValue{mapping, name, compiledExpressions.at(name).elements};
        }
        repetitionExclusionMap = std::move(rewritten);
        namedRepetitionExclusionMap.clear();
        // The public names register again in their first registration order,
        // which is the order of their dependencies, so each alias is derived
        // from keys that read the aliases its body applies. A changed alias
        // makes earlier keys stale: the next pass computes every key again.
        const CompilationReplacements aliasesBefore = compilationAliases;
        const auto order = namedCompilationOrder;
        for (const auto& name : order) registerLoadedNamedCompilation(name);
        rekeyAll = !sameAliases(aliasesBefore, compilationAliases);
        changed = changed || compilationReplacements.size() != previousCount || rekeyAll;
    }
    for (const auto& [name, entity] : compiledExpressions) {
        assert(!compilationReplacements.count(name));
        for (const auto& element : entity.elements)
            assert(rewriteCompilationReferences(element, compilationReplacements) == element);
        for (const auto& implication : entity.implications)
            assert(rewriteCompilationReferences(implication, compilationReplacements) == implication);
        for (const auto& record : entity.integrationImplications)
            assert(rewriteCompilationReferences(record.compact, compilationReplacements) == record.compact);
    }
    for (const std::string& name : renamedExistences) {
        const auto entity = compiledExpressions.find(name);
        assert(entity != compiledExpressions.end() && entity->second.category == "existence"
            && "finalizeCompilationReplacements: a renamed existence on record is a registered existence");
    }
}

/// @brief Hand over the record of the existences the replacement renamed,
///        and empty it.
///
/// @details
/// The record holds every existence entity one of whose elements
/// `finalizeCompilationReplacements` rewrote since the last call, over all
/// its calls in this process: the call after a GL binary is loaded
/// (`CompilationPersistence::loadGlBinary`) and the call after the configured
/// definitions are compiled (`StructuralCompiler::compileCoreExpressionMap`).
/// That compile passes it on at once to
/// `ExistenceRuleCompiler::compileRenamedExistenceImplications`, which
/// compiles the existence-implication lists the renames made due. A second
/// call without a replacement in between returns an empty set.
///
/// @return The recorded names, in name order.
/// @invariant Every returned name is a registered existence entity
///            (`finalizeCompilationReplacements` erases a retired one from
///            the record); the record is empty afterwards.
/// @see finalizeCompilationReplacements,
///      ExistenceRuleCompiler::compileRenamedExistenceImplications.
std::set<std::string> CompilationReuse::takeRenamedExistences() {
    std::set<std::string> taken;
    taken.swap(renamedExistences);
    return taken;
}

/// @brief Reconstruct ordered expression strings from a normalized key.
///
/// @details Preserves category separation, registration order and argument
/// mappings. An element without arguments is written with its empty argument
/// list, `(nameN[])`.
/// @param normalizedKey Tokens with operator, polarity and normalized arguments.
/// @return Ordered expression strings.
std::vector<std::string> CompilationReuse::splitNormalizedKey(const std::vector<std::string> normalizedKey) {
            std::vector<std::string> result;

            int position = 0;
            while (true)
            {
                const LogicalEntity& le = compiledExpressions[normalizedKey[position]];
                std::string coreExpression = normalizedKey[position];
                position++;

                std::string expression = "(" + coreExpression + "[";
                bool isNegation = normalizedKey[position] == "True";
                position++;

                if (isNegation)
                {
                    expression = "!" + expression;
                }

                int arity = le.arity;
                for (int index = 0; index < arity; index++)
                {
                    expression += normalizedKey[position] + ",";
                    position++;
                }
                // The trailing comma of the last argument; a zero-argument
                // element (a fully bound implication) appended none and keeps
                // its "[": "(nameN[])", never "(nameN])".
                if (arity > 0) expression.pop_back();
                expression += "])";
                result.push_back(expression);

                if (position == normalizedKey.size())
                {
                    break;
                }

            }

            return result;
        }

} // namespace gl
