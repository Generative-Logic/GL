/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "compilation_normalizer.hpp"
#include "../compilation_state.hpp"

namespace gl {
class CompiledDefinitionRegistry;

using CompilationReuseKey = std::pair<std::vector<std::string>, std::string>;
using CompilationReuseValue = std::tuple<std::map<std::string, std::string>, std::string, std::vector<std::string>>;
using CompilationReuseMap = std::map<CompilationReuseKey, CompilationReuseValue>;

/// @brief The value state of `CompilationReuse`: every reuse index, the
///        replacement metadata and the public-name phase flag.
/// @details Separated from the component's bound references so that the
/// complete state can be read and replaced as one value
/// (`CompilationReuse::state`, `CompilationReuse::restoreState`). A member
/// added here is carried by every state copy automatically.
struct CompilationReuseState {
    CompilationReuseMap repetitionExclusionMap;
    CompilationReuseMap namedRepetitionExclusionMap;
    std::map<std::vector<std::string>, std::pair<std::string, std::vector<int>>> compiledOrReuse;
    std::vector<std::string> namedCompilationOrder;
    std::set<std::string> namedCompilationNames;
    CompilationReplacements compilationReplacements;
    /// Every later public name of a body mapped to the body's first public
    /// name with the argument permutation between their slots. Both names
    /// stay definitions; only the reuse keys of definition bodies read the
    /// alias as its winner.
    CompilationReplacements compilationAliases;
    /// The existence entities whose elements `finalizeCompilationReplacements`
    /// rewrote and that are still registered, over all its calls since the
    /// last `takeRenamedExistences`: the load's call and the compile's call
    /// of one process both add to it. A recorded existence the replacement
    /// retires later is removed with it. The compile consumes the record
    /// right after its replacement (`takeRenamedExistences`,
    /// `ExistenceRuleCompiler::compileRenamedExistenceImplications`), so a
    /// state recorded after a compile holds none.
    std::set<std::string> renamedExistences;
    bool compilationNamesFrozen = false;
};

/// @brief Own normalized definition reuse and public-name replacement state.
/// @details Binds only the definition tables, permutation table and pending
/// definition-family sets needed by reuse; no prover object is retained.
class CompilationReuse : private CompilationReuseState {
public:
/// @brief Bind the definition stores used by reuse operations.
/// @details References remain valid for this compiler instance lifetime.
/// @param definitions Definition registry supplying the private stores.
/// @return Constructed reuse component.
CompilationReuse(CompiledDefinitionRegistry& definitions);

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
std::string excludeRepetitions(const std::vector<EncodedExpression>& encodedTail, const std::vector<EncodedExpression>& encodedHead, const std::string& newCoreExpressionName, const std::string& category, const bool force, const std::string defaultSignature);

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
bool tryLookupRepetition(const std::vector<EncodedExpression>& encodedTail,
                         const std::vector<EncodedExpression>& encodedHead,
                         const std::string& category,
                         std::string& outCompact) const;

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
const std::string* compiledOrByElements(const StrSpan* elems, int32_t elemN, int* argumentPositions = nullptr, int capacity = 0) const;

/// @brief Split a normalized key using the source expression arities.
///
/// @details Preserves category separation, registration order and argument mappings.
/// @param expressions Source expressions carrying their arities.
/// @param normalized Normalized key tokens in source order.
/// @return Ordered normalized expressions.
static std::vector<std::string> splitCompilationKey(const std::vector<EncodedExpression>& expressions, const std::vector<std::string>& normalized);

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
static std::pair<std::vector<std::string>, std::map<std::string, std::string>> canonicalReuseKey(
    const std::vector<EncodedExpression>& tail, const std::vector<EncodedExpression>& head);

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
std::pair<std::vector<std::string>, std::map<std::string, std::string>> registryReuseKey(
    const std::vector<EncodedExpression>& tail, const std::vector<EncodedExpression>& head,
    const std::string& category) const;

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
std::vector<EncodedExpression> flattenedExistenceChain(const std::vector<EncodedExpression>& chain) const;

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
std::vector<EncodedExpression> resolvedAliases(const std::vector<EncodedExpression>& list) const;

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
static CompilationReplacement slotPermutation(const CompilationReuseValue& source, const CompilationReuseValue& target);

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
void registerCompilationReuse(const CompilationReuseKey& key, const CompilationReuseValue& value, bool named);

/// @brief Restore the reuse identities of one loaded public definition.
///
/// @details Preserves category separation, registration order and argument mappings.
/// @param name Loaded public definition.
/// @return None.
void registerLoadedNamedCompilation(const std::string& name);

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
void registerLoadedNamedCompilations(const std::vector<std::string>& names);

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
void finalizeCompilationReplacements();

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
std::set<std::string> takeRenamedExistences();

    /// @brief Register the normalized identities of an already stored definition.
    /// @details Preserves the identity enumeration and public-name precedence order.
    /// @param name Stored definition to register.
    /// @param named Whether the definition carries a public name.
    /// @return None.
    void registerStoredCompilation(const std::string& name, bool named);

    /// @brief Read the normalized reuse identities.
    /// @details The view remains owned by this component and permits no mutation.
    /// @return Read-only reuse map.
    const CompilationReuseMap& entries() const { return repetitionExclusionMap; }
    /// @brief Read the public-name reuse identities.
    /// @details The first public registration retains precedence for each body.
    /// @return Read-only public reuse map.
    const CompilationReuseMap& publicEntries() const { return namedRepetitionExclusionMap; }
    /// @brief Read generated-name replacement metadata.
    /// @details Consumers use this view to migrate their expression references.
    /// @return Read-only replacement map.
    const CompilationReplacements& replacements() const { return compilationReplacements; }
    /// @brief Read the aliases among public names.
    /// @details Each later public name of a body maps to the body's first
    /// public name with the one-based argument permutation between their
    /// slots. The reuse keys of definition bodies read through it
    /// (`resolvedAliases`); implication keys, the stored elements of
    /// definitions and the proof artifacts do not.
    /// @return Read-only alias map.
    const CompilationReplacements& aliases() const { return compilationAliases; }
    /// @brief Finish the phase that permits public-name promotion.
    /// @details Repeated calls retain the frozen state without changing records.
    /// @return None.
    void freezePublicNames() { compilationNamesFrozen = true; }
    /// @brief Report whether proof consumers have frozen public-name promotion.
    /// @details This query changes no compilation state.
    /// @return Whether public-name promotion is frozen.
    bool publicNamesFrozen() const { return compilationNamesFrozen; }
    /// @brief Retain a public OR's argument mapping for an ordered body.
    /// @details Replaces the same body's cached mapping in its existing order.
    /// @param elements Ordered normalized OR elements.
    /// @param name Retained public predicate.
    /// @param positions Argument positions in the retained predicate.
    /// @return None.
    void rememberOrReuse(const std::vector<std::string>& elements,
        const std::string& name, const std::vector<int>& positions);
    /// @brief Restore one generated-name replacement from compilation input.
    /// @details A repeated replacement must agree exactly with its stored row.
    /// @param name Generated name to replace.
    /// @param replacement Retained name and argument permutation.
    /// @return None.
    void restoreReplacement(const std::string& name, const CompilationReplacement& replacement);
    /// @brief Clear reuse indexes and replacement metadata for a fresh compiler input.
    /// @details The record of renamed existences is cleared with them.
    /// Definition stores and the public-name phase state are unchanged.
    /// @return None.
    void clear();
    /// @brief Read the complete value state of this reuse component.
    ///
    /// @details
    /// The view covers every reuse index, the replacement metadata, the
    /// record of renamed existences and the public-name phase flag; the
    /// bound definition stores are not part of it. A copy of the view is
    /// what `restoreState` accepts, so a compiled
    /// configuration can be recorded once and installed into another
    /// component bound to an equal registry.
    ///
    /// @return Read-only view owned by this component.
    /// @see restoreState
    const CompilationReuseState& state() const { return *this; }
    /// @brief Replace the complete value state with a recorded one.
    ///
    /// @details
    /// Every reuse index, the replacement metadata, the record of renamed
    /// existences and the public-name phase flag become copies of
    /// @p recorded; the bound definition stores are not touched. The caller
    /// installs the matching registry, so the restored indexes name the
    /// entities they were recorded with.
    ///
    /// @param recorded State read through `state` from a component whose
    ///        registry equals this component's registry.
    /// @return None.
    /// @see state
    void restoreState(const CompilationReuseState& recorded);

private:

/// @brief The reuse identity of a compiled definition.
///
/// @details One entry: the canonical key of the definition's elements
/// (`canonicalReuseKey`, an implication's last element as head) with the map
/// from its canonical slots to the definition's own signature slots.
/// @param name Registered definition to inspect.
/// @return The definition's single reuse identity.
std::vector<std::pair<CompilationReuseKey, CompilationReuseValue>> compilationReuseEntries(const std::string& name);

/// @brief Record the argument-correct replacement of a numbered definition.
///
/// @details Preserves category separation, registration order and argument mappings.
/// @param numbered Numbered definition being replaced.
/// @param named Retained public definition.
/// @return None.
void retireNumberedCompilation(const CompilationReuseValue& numbered, const CompilationReuseValue& named);

/// @brief Reconstruct ordered expression strings from a normalized key.
///
/// @details Preserves category separation, registration order and argument
/// mappings. An element without arguments is written with its empty argument
/// list, `(nameN[])`.
/// @param normalizedKey Tokens with operator, polarity and normalized arguments.
/// @return Ordered expression strings.
std::vector<std::string> splitNormalizedKey(const std::vector<std::string> normalizedKey);

    CompiledDefinitionRegistry& definitions;
    CompiledExpressionMap& compiledExpressions;
    ce::CoreExpressionMap& coreExpressionMap;
};

} // namespace gl
