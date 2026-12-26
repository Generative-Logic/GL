/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "static_definition_image.hpp"
#include <array>
#include <map>
#include <mutex>
#include <string_view>

namespace gl {

/// @brief Own compiled definitions, configuration metadata and monotone name counters.
/// @details Composes through definition interfaces without retaining a prover.
class CompiledDefinitionRegistry {
private:
struct TypedEqualityEntity {
            std::string label;
            LogicalEntity entity;
        };
public:
/// @brief Zero-allocation read-fence accessor: the read side of
        ///        `coreExpressionMap`. That map still lives on the heap — an OPEN
        ///        violation to statify, NOT a sanctioned heap island / carve-out;
        ///        this accessor is only the zero-allocation read fence over it.
        ///
        /// @details
        /// Routes a phase-tree point read through the sole reader accessor
        /// instead of a materialized-`std::string` `coreExpressionMap.find`.
        /// The span converts to a `std::string_view` and probes the
        /// transparent (`std::less<>`) map heterogeneously — NO `std::string`
        /// is ever built to key the lookup.
        ///
        /// Read-out ONLY: a transparent `find` and a pointer return. No
        /// transformation, no caching / memoization, no side effects, no
        /// logging — any future urge to add those is a Rule-8
        /// conversation, not an edit.
        ///
        /// `nullptr` is the DEFINED miss — the exact analogue of
        /// `find() == end()`. This is the sanctioned bivalent contract
        /// (Rule 19): at every converted site the miss branch is a defined
        /// result — either an existing `if (it == end())` branch or an
        /// existing `assert`; S6b preserves each site's own verdict handling.
        ///
        /// The empty-span guard maps `StrSpan()` (e.g. `extractExpressionSpan`
        /// on a bracketless input) to the same DEFINED miss `find("")`
        /// produced — `""` is never a key; it also sidesteps
        /// `std::string_view(nullptr, 0)` pedantry. Not defensive: both
        /// branches are defined results (Rule 19 bivalent-contract test).
        ///
        /// The returned pointer aliases the map node — stable for the
        /// program's life on the read side (node-based `std::map`;
        /// phase-parallel sweeps are read-only because writers run
        /// only on single-threaded seams, and no converted site holds the
        /// pointer across such a seam — each consumes it synchronously).
        ///
        /// The `std::less<>` byte-order contract (span probe returns exactly
        /// the entry a materialized-`std::string` probe returned) lives on
        /// `ce::CoreExpressionMap`.
        ///
        /// @param core Span over the core-expression name to probe.
        /// @return Pointer to the map entry, or `nullptr` (defined miss).
        /// @invariant `I-137`.
        /// @see `compiledEntity` — the sibling accessor.
        /// @see `gl::extractExpressionSpan`, `ce::extractExpression`.
const ce::CoreExpressionConfig* coreConfig(const StrSpan& core) const {
            const std::string_view sv = (core.len > 0)
                ? std::string_view(core.ptr, static_cast<std::size_t>(core.len))
                : std::string_view();
            const auto it = coreExpressionMap.find(sv);
            return (it == coreExpressionMap.end()) ? nullptr : &it->second;
        }
/// @brief Zero-allocation read-fence accessor: the read side of
        ///        `compiledExpressions`. That map still lives on the heap — an OPEN
        ///        violation to statify, NOT a sanctioned heap island / carve-out;
        ///        this accessor is only the zero-allocation read fence over it.
        ///
        /// @details
        /// Routes a phase-tree point read through the sole reader accessor
        /// instead of a materialized-`std::string` `compiledExpressions.find`.
        /// The span converts to a `std::string_view` and probes the
        /// transparent (`std::less<>`) map heterogeneously — NO `std::string`
        /// is ever built to key the lookup.
        ///
        /// Read-out ONLY: a transparent `find` and a pointer return. No
        /// transformation, no caching / memoization, no side effects, no
        /// logging — any future urge to add those is a Rule-8
        /// conversation, not an edit.
        ///
        /// `nullptr` is the DEFINED miss — the exact analogue of
        /// `find() == end()`. This is the sanctioned bivalent contract
        /// (Rule 19): at every converted site the miss branch is a defined
        /// result — either an existing `if (it == end())` branch or an
        /// existing `assert`; S6b preserves each site's own verdict handling.
        ///
        /// The empty-span guard maps `StrSpan()` (e.g. `extractExpressionSpan`
        /// on a bracketless input) to the same DEFINED miss `find("")`
        /// produced — `""` is never a key; it also sidesteps
        /// `std::string_view(nullptr, 0)` pedantry. Not defensive: both
        /// branches are defined results (Rule 19 bivalent-contract test).
        ///
        /// The returned pointer aliases the map node — stable for the
        /// program's life on the read side (node-based `std::map`;
        /// phase-parallel sweeps are read-only because writers run
        /// only on single-threaded seams, and no converted site holds the
        /// pointer across such a seam — each consumes it synchronously).
        ///
        /// The `std::less<>` byte-order contract (span probe returns exactly
        /// the entry a materialized-`std::string` probe returned) lives on
        /// `gl::CompiledExpressionMap`.
        ///
        /// @param core Span over the core-expression name to probe.
        /// @return Pointer to the map entry, or `nullptr` (defined miss).
        /// @invariant `I-137`.
        /// @see `coreConfig` — the sibling accessor.
        /// @see `gl::extractExpressionSpan`, `ce::extractExpression`.
const LogicalEntity* compiledEntity(const StrSpan& core) const {
            const std::string_view sv = (core.len > 0)
                ? std::string_view(core.ptr, static_cast<std::size_t>(core.len))
                : std::string_view();
            const auto it = compiledExpressions.find(sv);
            return (it == compiledExpressions.end()) ? nullptr : &it->second;
        }
/// @brief The generation of the compiled definitions as the lean discover
///        walk reads them (D-1110).
///
/// @details
/// A discover template keeps the result of the walk over its shape's
/// generic instance for the whole batch, and that walk reads, besides the
/// block's level and counter, the fields of the entities it reaches: category,
/// elements, signature, existence implications, disintegration packages,
/// contraposition records and supporting implications. The generation moves
/// (`advanceDiscoverWalkGeneration`) when a single-threaded compile seam
/// writes such a field of an entity that a burst may already have read; a new
/// entity, and the first preparation of an entity no burst saw unprepared,
/// do not move it. `DiscoveryTemplateStore::alignGeneration` empties the
/// batch store when the generation differs from the one its templates were
/// built under. A copy of the registry carries the generation.
///
/// @return The current generation, 0 for a fresh registry.
/// @invariant Read and written only at single-threaded seams.
/// @see advanceDiscoverWalkGeneration, walkFieldsPrepared,
///      SupportingRuleCompiler::compileContrapositionFamilies.
int32_t discoverWalkGeneration() const { return discoverWalkGeneration_; }

/// @brief Move the generation of the compiled definitions as the lean
///        discover walk reads them (D-1110).
///
/// @details
/// Called by a compile seam that has just written a field the walk reads on
/// an entity a burst may already have read (the one such writer:
/// `SupportingRuleCompiler::compileContrapositionFamilies`, a contraposition
/// record pushed onto a grouped carrier that was prepared before the call).
/// Templates built before the call no longer stand for the walk.
///
/// @return Nothing.
/// @invariant Single-threaded seam only; the generation only grows.
/// @see discoverWalkGeneration.
void advanceDiscoverWalkGeneration() { ++discoverWalkGeneration_; }

/// @brief Whether every entity carries the walk-visible fields its first
///        preparation writes (D-1110).
///
/// @details
/// True when no contraposition, supporting-implication or disintegration
/// package preparation is pending (`contrapositionAndSupportDirty` and
/// `disintegrationPackagesDirty` both false): every entity was through
/// `SupportingRuleCompiler::compileContrapositionFamilies` and
/// `SupportingRuleCompiler::compileDisintegrationPackages`. Asserted before
/// every burst's sweep, so an entity a later seam prepares for the first time
/// was added after that sweep and no template can have read it unprepared.
///
/// @return True when the preparations are complete.
/// @see discoverWalkGeneration, Prover::alignDiscoveryTemplates.
bool walkFieldsPrepared() const { return !contrapositionAndSupportDirty && !disintegrationPackagesDirty; }

/// @brief Whether an expression is a positive instance of a configured
        ///        definition whose whole body is one implication.
        ///
        /// @details
        /// Such a definition (`primeseq`, `subset`) is compiled as category
        /// `implication`, and its public name replaces every numbered
        /// equivalent (D-349): it is itself the compact form of its rule
        /// (D-467). Wherever a numbered `(implication<N>[…])` counts as an
        /// implication — a rule carrier, an and element that never gates —
        /// this instance counts as one too. "Configured" is
        /// `expressionsFromConfig` membership; an atomic configured operator
        /// has no compiled entity until an expression compiles it, then one
        /// of category `atomic`. A negated instance `!(…)` is no
        /// implication. Zero allocation: the name is a span of the input and
        /// both probes are transparent lookups.
        ///
        /// @param expression Span over one flat expression.
        /// @return `true` exactly for `(name[…])` with `name` configured and
        ///         compiled as category `implication`.
        /// @see `compiledEntity`, `configuredNames`,
        ///      `StatementMemory::isConfiguredImplicationCarrier`.
bool isConfiguredImplication(const StrSpan& expression) const {
            if (expression.len < 3 || expression.ptr[0] != '(') return false;
            const StrSpan name = extractExpressionSpan(expression);
            if (expressionsFromConfig.find(std::string_view(name.ptr,
                    static_cast<std::size_t>(name.len))) == expressionsFromConfig.end())
                return false;
            const LogicalEntity* entity = compiledEntity(name);
            return entity != nullptr && entity->category == "implication";
        }
/// @brief Whether an expression is a positive instance of a configured
        ///        definition whose compiled category is `or`.
        ///
        /// @details
        /// A definition whose body is a disjunction (written as a negated
        /// conjunction of negated parts, such as the logic gates `andGate`,
        /// `orGate` and `xorGate`) is compiled as category `or` under its
        /// public name. OR exclusion and case processing go by category, so
        /// wherever a numbered `(or<N>[…])` counts as an inherited OR (the
        /// deposit door's status-3 gate in `StatementMemory`), this instance
        /// counts as one too. "Configured" is `expressionsFromConfig`
        /// membership; numbered compacts are matched by
        /// `CompactExpressionSyntax::isOrCompactSpan`. A negated instance
        /// `!(…)` is no OR. Zero allocation: the name is a span of the input
        /// and both probes are transparent lookups.
        ///
        /// @param expression Span over one flat expression.
        /// @return `true` exactly for `(name[…])` with `name` configured and
        ///         compiled as category `or`.
        /// @see `compiledEntity`, `configuredNames`, `isConfiguredImplication`,
        ///      `StatementMemory::addExprToMemoryBlock`.
bool isConfiguredOr(const StrSpan& expression) const {
            if (expression.len < 3 || expression.ptr[0] != '(') return false;
            const StrSpan name = extractExpressionSpan(expression);
            if (expressionsFromConfig.find(std::string_view(name.ptr,
                    static_cast<std::size_t>(name.len))) == expressionsFromConfig.end())
                return false;
            const LogicalEntity* entity = compiledEntity(name);
            return entity != nullptr && entity->category == "or";
        }
/// @brief Perform forEachCompiledOr using the registered definitions.
///
/// @details Preserves expression order, binding and compiler name allocation.
/// @param fn Read-only visitor; true stops the scan.
/// @return None.
template <typename Fn>
void forEachCompiledOr(Fn&& fn) const {
            for (const auto& [name, le] : compiledExpressions) {
                if (le.category != "or") continue;
                if (fn(name, le)) return;
            }
        }

/// @brief Flattened leaf of a compiled OR definition, pre-parsed for fast shape matching.
///
/// @details Built once at compile seams alongside the parent `CompiledOrEntry` so
/// install-time OR-introduction and subset-exclusion detectors read pre-split
/// argument slots and deterministic shape digests with zero heap allocation or
/// repeated registry flattening.
struct CompiledOrLeaf {
    /// Flattened leaf text in the owning OR entity's signature parameter space.
    std::string rawText;
    /// Expression prefix up to `'['` (after optional `'!'`), or full body without brackets.
    std::string headPrefix;
    /// Argument token strings inside `[...]`, in positional order.
    std::vector<std::string> argTexts;
    /// Signature parameter slot (`0..arity-1`) matching each argument, or `-1`.
    std::array<int32_t, ExecutionParameters::MAX_ARITY> sigSlot{};
    /// Positive canonical `u_<idx>` parameter number (`1..MAX_ARITY`), or `0` for literals.
    std::array<int32_t, ExecutionParameters::MAX_ARITY> sigTokIdx{};
    /// Deterministic structural digest from `orLeafShapeHash` (ignores argument values).
    uint64_t shapeHash = 0;
    /// Positional argument count (`0` when bracketless or empty `[]`).
    int32_t arity = 0;
    /// Whether the flattened leaf starts with `'!'`.
    bool negated = false;
    /// Whether the flattened leaf contains a `[...]` argument block.
    bool hasBrackets = false;
    /// Whether exact flat reconstruction holds so signature substitution reduces to `sigSlot`.
    bool simpleAtom = false;
};

/// @brief Pre-flattened compiled OR definition entry stored by value in the registry.
///
/// @details Holds no pointers into `compiledExpressions`, so registry value copies remain
/// valid without re-indexing.
struct CompiledOrEntry {
    /// Compiled entity core name (`"orN"` or public OR name).
    std::string name;
    /// Owning entity signature arguments in positional order.
    std::vector<std::string> sigArgs;
    /// Ordered flattened non-OR leaves expressed in `sigArgs`.
    std::vector<CompiledOrLeaf> leaves;
    /// Commutative `uint64_t` sum of `leaf.shapeHash` across `leaves`.
    uint64_t leafShapeSum = 0;
    /// Signature arity (`static_cast<int32_t>(sigArgs.size())`).
    int32_t arity = 0;
    /// Total flattened leaf count (`static_cast<int32_t>(leaves.size())`).
    int32_t leafCount = 0;
};

/// @brief Sorted multiset-shape index key mapping `(leafCount, leafShapeSum)` to an entry.
struct CompiledOrShapeKey {
    /// Flattened parent OR leaf count.
    int32_t leafCount = 0;
    /// Commutative sum of flattened leaf shape hashes.
    uint64_t leafShapeSum = 0;
    /// Index into `CompiledDefinitionRegistry::compiledOrEntries`.
    int32_t entryIdx = 0;
};

/// @brief Compute a deterministic structural digest of a flattened OR leaf shape.
///
/// @details Uses in-house FNV-1a (`fnvHashBytes`) and splitmix64 mixing over polarity,
/// bracket presence, arity, and head/body bytes, excluding concrete argument values so
/// a signature leaf and its substituted instance share the identical digest.
/// @param negated Whether the leaf carries leading `'!'`.
/// @param hasBrackets Whether the leaf has a `[...]` block.
/// @param arity Argument count (`0` if bracketless or empty).
/// @param headOrBody Head prefix before `'['` (after `'!'`) or full body when bracketless.
/// @return Deterministic 64-bit structural leaf digest.
/// @invariant Zero heap allocation; identical across hosts, compilers, and runs.
static uint64_t orLeafShapeHash(bool negated, bool hasBrackets, int32_t arity, StrSpan headOrBody) {
    uint64_t h = fnvHashBytes(headOrBody.ptr, headOrBody.len);
    h ^= static_cast<uint64_t>(arity) * 0x9e3779b97f4a7c15ull;
    h ^= static_cast<uint64_t>(negated ? 1u : 0u) * 0xbf58476d1ce4e5b9ull;
    h ^= static_cast<uint64_t>(hasBrackets ? 1u : 0u) * 0x94d049bb133111ebull;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
    h ^= h >> 31;
    return h;
}

/// @brief Look up a pre-flattened compiled OR entry by its core expression name.
///
/// @details Performs a transparent zero-allocation lookup over `compiledOrByName`. Returns
/// `nullptr` for non-OR or unregistered names (defined miss).
/// @param core Core expression name span.
/// @return Pointer to value-stored `CompiledOrEntry`, or `nullptr` if absent.
/// @invariant Read-only between single-threaded compilation seams; zero heap allocation.
/// @see indexCompiledOr, rebuildCompiledOrIndex.
const CompiledOrEntry* compiledOr(const StrSpan& core) const {
    const std::string_view sv = (core.len > 0)
        ? std::string_view(core.ptr, static_cast<std::size_t>(core.len))
        : std::string_view();
    const auto it = compiledOrByName.find(sv);
    return (it == compiledOrByName.end()) ? nullptr : &compiledOrEntries[static_cast<std::size_t>(it->second)];
}

/// @brief Visit pre-flattened compiled OR entries matching `(leafCount, leafShapeSum)`.
///
/// @details Uses binary search (`std::lower_bound`) over the sorted `compiledOrByShape`
/// index to iterate only candidate parent ORs with the requested leaf count and shape
/// sum. Stops early if @p fn returns `true`.
/// @param leafCount Expected flattened parent leaf count (`<= kMaxReducedOrLeaves`).
/// @param leafShapeSum Commutative sum of flattened leaf shape digests.
/// @param fn Read-only callback `bool(const CompiledOrEntry&)`; returning `true` stops.
/// @return None.
/// @invariant Read-only between single-threaded compilation seams; zero heap allocation.
/// @see orLeafShapeHash, rebuildCompiledOrIndex.
template <typename Fn>
void forEachCompiledOrWithShape(int32_t leafCount, uint64_t leafShapeSum, Fn&& fn) const {
    const auto less = [](const CompiledOrShapeKey& a, const CompiledOrShapeKey& b) {
        if (a.leafCount != b.leafCount) return a.leafCount < b.leafCount;
        if (a.leafShapeSum != b.leafShapeSum) return a.leafShapeSum < b.leafShapeSum;
        return a.entryIdx < b.entryIdx;
    };
    const CompiledOrShapeKey probe{ leafCount, leafShapeSum, 0 };
    auto it = std::lower_bound(compiledOrByShape.begin(), compiledOrByShape.end(), probe, less);
    for (; it != compiledOrByShape.end() && it->leafCount == leafCount && it->leafShapeSum == leafShapeSum; ++it) {
        if (fn(compiledOrEntries[static_cast<std::size_t>(it->entryIdx)])) return;
    }
}

/// @brief Incrementally add a newly compiled OR entity to the pre-flattened shape index.
///
/// @details Asserts that @p name exists in `compiledExpressions` with category `"or"`.
/// If @p name is already indexed, falls back to `rebuildCompiledOrIndex()` so no stale
/// nested entry survives; otherwise appends the flattened `CompiledOrEntry` and updates
/// `compiledOrByName` and `compiledOrByShape`.
/// @param name Core name of the compiled OR entity.
/// @return None.
/// @invariant Single-threaded compilation seams only.
/// @see rebuildCompiledOrIndex, compiledOrIndexSynced.
void indexCompiledOr(const std::string& name);

/// @brief Rebuild the pre-flattened compiled OR index from `compiledExpressions`.
///
/// @details Clears `compiledOrEntries`, `compiledOrByName`, and `compiledOrByShape`, then
/// flattens and indexes every `"or"` entry in `compiledExpressions` and sorts
/// `compiledOrByShape` deterministically.
/// @return None.
/// @invariant Single-threaded compilation seams only; every indexed entry matches
///            `compiledExpressions`.
/// @see indexCompiledOr, compiledOrIndexSynced.
void rebuildCompiledOrIndex();

/// @brief Check whether the pre-flattened compiled OR index matches `compiledExpressions`.
///
/// @details Verifies bijection between `"or"` entries in `compiledExpressions` and
/// `compiledOrEntries` / `compiledOrByName`, plus sortedness of `compiledOrByShape`.
/// @return `true` iff every compiled OR entity is indexed once with no stale entries.
/// @invariant Read-only; deterministic.
/// @see rebuildCompiledOrIndex, indexCompiledOr.
bool compiledOrIndexSynced() const;
/// @brief The extensionality entity of a definition set.
        ///
        /// @details A linear scan (at most one entry per membership operator).
        /// Absence is a defined answer: the set was never registered.
        ///
        /// @param label The definition set.
        /// @return The entity, or `nullptr` when none is registered.
        /// @see ensureTypedEqualityEntity.
const LogicalEntity* typedEqualityEntity(StrSpan label) const {
            for (const TypedEqualityEntity& t : typedEqualityEntities)
                if (equalSpans(StrSpan(t.label), label)) return &t.entity;
            return nullptr;
        }
/// @brief Look up a core expression's definition-set entry for a 1-based
        ///        argument slot — the heap-free replacement for the
        ///        `std::to_string(idx) + definitionSets.find(...)` idiom.
        ///
        /// @details
        /// `CoreExpressionConfig::definitionSets` is a
        /// `std::map<std::string, std::pair<std::string, bool>>` keyed by the
        /// 1-based slot index as a decimal STRING ("1", "2", …). This helper
        /// writes the decimal key into a stack `char[16]` (`writeDecimalDigits`,
        /// byte-identical to `std::to_string` for non-negative ints) and
        /// linear-scans the (small) map comparing keys via `equalSpans`, so no
        /// probe `std::string` is materialized. The map is never mutated during
        /// the burst, so the returned pointer into its node is stable
        /// (`checkNecessityForEquality` reads it
        /// synchronously). A miss returns `nullptr` — a DEFINED result mirroring
        /// `find() == end()`, never a defensive fallback (Rule 19).
        ///
        /// @param cfg             The core expression config (non-null by caller
        ///                        contract; asserted).
        /// @param argIndexOneBased The 1-based argument slot.
        /// @return Pointer to the `(pattern, mandatory)` value, or `nullptr` on a
        ///         defined miss.
        /// @see writeDecimalDigits, equalSpans,
        ///      CoreExpressionConfig::definitionSets.
static const std::pair<std::string, bool>* findDefinitionSet(
            const ce::CoreExpressionConfig* cfg, int argIndexOneBased) {
            assert(cfg != nullptr && "findDefinitionSet: null config");
            char dec[16];
            const int32_t n = writeDecimalDigits(dec, argIndexOneBased);
            const StrSpan key(dec, n);
            for (const auto& kv : cfg->definitionSets) {
                if (equalSpans(StrSpan(kv.first), key)) return &kv.second;
            }
            return nullptr;
        }

/// @brief Read coreExpressionMap without exposing mutation.
/// @details The view remains valid until the next single-threaded compilation seam.
/// @return Read-only compilation metadata.
const ce::CoreExpressionMap& configurations() const { return coreExpressionMap; }
/// @brief Read compiledExpressions without exposing mutation.
/// @details The view remains valid until the next single-threaded compilation seam.
/// @return Read-only compilation metadata.
const CompiledExpressionMap& entries() const { return compiledExpressions; }
/// @brief Read operators without exposing mutation.
/// @details The view remains valid until the next single-threaded compilation seam.
/// @return Read-only compilation metadata.
const std::set<std::string, std::less<>>& operatorNames() const { return operators; }
/// @brief Read expressionsFromConfig without exposing mutation.
/// @details The view remains valid until the next single-threaded compilation seam.
/// @return Read-only compilation metadata.
const std::set<std::string, std::less<>>& configuredNames() const { return expressionsFromConfig; }
/// @brief Read baseExpressionNames without exposing mutation.
/// @details The view remains valid until the next single-threaded compilation seam.
/// @return Read-only compilation metadata.
const std::set<std::string>& baseNames() const { return baseExpressionNames; }
/// @brief Read the next implCounter allocation position.
/// @details Reading does not allocate a name.
/// @return Next monotone counter value.
int nextImplication() const { return implCounter; }
/// @brief Read the next existenceCounter allocation position.
/// @details Reading does not allocate a name.
/// @return Next monotone counter value.
int nextExistence() const { return existenceCounter; }
/// @brief Read the next andCounter allocation position.
/// @details Reading does not allocate a name.
/// @return Next monotone counter value.
int nextConjunction() const { return andCounter; }
/// @brief Read the next orCounter allocation position.
/// @details Reading does not allocate a name.
/// @return Next monotone counter value.
int nextOr() const { return orCounter; }
/// @brief Read the next variableCounter allocation position.
/// @details Reading does not allocate a name.
/// @return Next monotone counter value.
int nextVariable() const { return variableCounter; }
/// @brief Install configured source definitions and classify operators.
/// @details This runs after loading prior compiled definitions and before source compilation.
/// @param configurations Source configuration map.
/// @return None.
void configure(ce::CoreExpressionMap configurations);

/// @brief Decide whether an incubator theorem with @p chain and @p head may
///        broadcast rules and existence reformulations to other blocks.
///
/// @details
/// Extracts the head predicate with `extractExpressionUniversalSpan` (handling
/// positive and negated atoms; compound non-atoms yield a defined `nullptr`
/// miss in `coreConfig`) and returns `false` when `coreConfig` sets
/// `incubatorBroadcast == false`. When the head predicate is equality `'='`
/// (`=` or `!=`) and `chain.size() >= 2`, checks whether the trailing
/// premise in @p chain is positive (`!chain.back().empty() && chain.back()[0] == '('`,
/// ignoring negated premises `!(op[...])`), extracts its predicate with
/// `extractExpressionUniversalSpan`, and if it is a configured operator
/// (`!outputIndices.empty()`) with `incubatorBroadcast == false`, returns
/// `false`. When the head predicate is a compiler-generated numbered compound
/// entity (`isNumberedCompilationName`: `existence<N>`, `implication<N>`,
/// `and<N>`, or `or<N>`), iteratively traverses its `elements` with a bounded
/// stack-allocated worklist (zero heap allocation, zero recursion), even when
/// `StructuralCompiler::extendCoreExpressionMap` or
/// `OrRuleCompiler::findOrMintOrOperator` registered a synthetic default
/// `coreExpressionMap` entry for it: any element whose `coreConfig` sets
/// `incubatorBroadcast == false` returns `false`, public/named MPLs
/// (configured or inherited) are authoritative boundaries and are never
/// descended into, and nested numbered compound entities are queued once each.
/// Otherwise returns `true`.
///
/// @param chain Disintegrated premise strings of the theorem.
/// @param head  Implication head string (positive or negated, non-empty).
/// @return `true` iff broadcast and theorem reformulation are allowed in
///         incubator mode.
/// @invariant `@p head` is non-empty and compound traversal stays within its
///            256-node stack bound (both asserted); pure read over
///            `coreExpressionMap` and `compiledExpressions`, missing entries
///            default to `true`.
/// @see TheoremPublisher::updateGlobalSingleChapter,
///      TheoremPublisher::updateGlobal,
///      OrEliminationBuilder::constructOrEliminationInRun,
///      OrTheoremBuilder::constructOrTheoremsInRun,
///      BlockMailProcessor::filterBroadcastableIncubatorProvedTheorems.
bool allowsIncubatorBroadcast(const std::vector<std::string>& chain, const std::string& head) const;

/// @brief Whether incubator mode spawns a negated-head contradiction LB for
///        conjectures whose conclusion head is @p head.
///
/// @details
/// Extracts the head predicate with `extractExpressionUniversalSpan` (covering
/// both positive `(pred[...])` and negated `!(pred[...])` atoms; compound
/// non-atoms yield a defined `nullptr` miss in `coreConfig`) and returns
/// `true` iff `coreConfig` sets `incubatorNegatedHeadContradiction == true`.
/// Allows selective negated-head contradiction in incubator batches (for
/// example direct anchor-level unary predicates like `prime`) without
/// spawning complementary contradiction LBs across the entire batch.
///
/// @param head Conjecture implication head string (non-empty).
/// @return `true` iff the head predicate opts in via
///         `incubator_negated_head_contradiction`.
/// @invariant `@p head` is non-empty (asserted); pure read over
///            `coreExpressionMap`, missing entries default to `false`.
/// @see ProofGridBuilder::recordTheoremSeeding.
bool allowsIncubatorNegatedHeadContradiction(const std::string& head) const;

/// @brief The joined table of one group of table facts, as the barrier
///        compiled it (D-807).
///
/// @details
/// `compact` is the joined table's OR compact whose arguments are the
/// placeholders `tj1`, `tj2`, ... (the group's arguments in the key's
/// numbering); an empty `compact` is the defined answer "this group has no
/// join" (more rows than an OR may have, no dropped row combination, fewer
/// than two rows, or a row without an equality). `arity` is the number of
/// the group's distinct arguments. `needed` lists the pairs of anchor
/// arguments, by number, whose inequality the join needs: a dropped row
/// combination that proves no row of the joined table is impossible only
/// where the two anchor arguments it joins are different. A join of gates
/// needs none: a dropped combination gives a wire both constants, and that
/// makes every equality of a joined row true.
struct TableJoinEntry {
    std::string compact;
    int arity = 0;
    std::vector<std::pair<int, int>> needed;
};

/// @brief The largest number of table-join keys one burst may request.
static constexpr int32_t kMaxTableJoinRequests = 4096;
/// @brief The largest byte length of a table-join key.
static constexpr int32_t kMaxTableJoinKeyBytes = 1024;

/// @brief Whether a statement is a finite table fact.
///
/// @details
/// A finite table is a positive compiled `or` entity whose every alternative
/// is a positive equality between two of its parameters or a named
/// conjunction of such equalities (a hardware gate's truth table: every row
/// equates each wire with one of two constants). Any other statement is a
/// defined "no": a negated statement, a statement whose operator is no
/// compiled `or`, an alternative that is negated or holds anything but
/// equalities. Pure read of the compile registry; heap-free.
///
/// @param statement The statement's text, every argument fixed.
/// @return True exactly for a finite table fact.
/// @invariant Read only between single-threaded compilation seams.
/// @see tableJoin, StructuralCompiler::compileRequestedTableJoins.
bool isFiniteTable(StrSpan statement) const;

/// @brief Read the joined table compiled for a group key.
///
/// @details
/// The key names a group of table facts that share arguments: the tables in
/// text order, each as its operator with its arguments numbered by first
/// appearance across the group, then `|` and the numbers that are anchor
/// arguments, for example `(andGate[1,2,3,4,5])(xorGate[1,2,3,4,6])|1,2`.
/// The registry is written only at the barrier
/// (`StructuralCompiler::compileRequestedTableJoins`) and read without a lock
/// in bursts. A miss is the defined answer "not compiled yet"; the caller
/// requests the key (`requestTableJoin`).
///
/// @param key The group key.
/// @return The entry, or `nullptr` when the key was never compiled.
/// @invariant Zero allocation (transparent lookup).
/// @see requestTableJoin, TableJoinEntry.
const TableJoinEntry* tableJoin(StrSpan key) const;

/// @brief Ask the next barrier to compile the joined table of a group key.
///
/// @details
/// Copies the key into a fixed pool under a mutex; a key already waiting is
/// not stored twice. Workers of different blocks may call this in one burst.
/// The barrier takes the keys with `takeTableJoinRequests`. Heap-free: the
/// pool holds `kMaxTableJoinRequests` keys of at most
/// `kMaxTableJoinKeyBytes` bytes.
///
/// @param key The group key, as `tableJoin` reads it.
/// @return None.
/// @invariant The key fits the pool's key size and the pool is not full
///            (both asserted).
/// @see tableJoin, takeTableJoinRequests.
void requestTableJoin(StrSpan key) const;

/// @brief Take every waiting table-join key and empty the request pool.
///
/// @details
/// Barrier-seam helper: returns the waiting keys in ascending text order, so
/// the compile order, and with it every operator number minted for a joined
/// table, is a function of the set of requested keys alone.
///
/// @return The waiting keys, sorted; empty when none waits.
/// @invariant Single-threaded seam only.
/// @see requestTableJoin, StructuralCompiler::compileRequestedTableJoins.
std::vector<std::string> takeTableJoinRequests() const;

/// @brief Record that the uniqueness probe found a slot of a configured
///        definition single-valued (D-891).
///
/// @details
/// Adds @p slot to the definition entity's `singleValuedSlots`, which stay
/// ascending and free of repeats. Written at the prover's start
/// (`Prover::markSingleValuedSlots`), a single-threaded seam before any
/// burst; the admission of the weak step block's value witnesses reads the
/// marks without a lock in bursts.
///
/// @param name The configured definition's name.
/// @param slot The zero-based slot.
/// @return None.
/// @invariant The definition is configured and has a compiled entity, @p slot
///            lies within its arity and is typed `P(x(1)(1))`, and each slot
///            is recorded once (all asserted).
/// @see LogicalEntity::singleValuedSlots, uniquenessProbes.
void recordSingleValuedSlot(const std::string& name, int32_t slot);

/// @brief Every slot the uniqueness probe marked single-valued, as
///        (definition, zero-based slot) in record order
///        (D-891).
///
/// @details
/// The flat index of the marks on the entities' `singleValuedSlots`, written
/// with them by `recordSingleValuedSlot`. The admission of the weak step
/// block's value witnesses (`AdmissionMemory::stepFunctionValueAdmits`) walks
/// it in bursts to find a known statement that makes a relation a function;
/// empty in a batch whose probe marked nothing or did not run.
///
/// @return The marks, read-only.
/// @invariant Written only at the prover's start; read without a lock after.
/// @see recordSingleValuedSlot.
const std::vector<std::pair<std::string, int32_t>>& singleValuedSlotList() const { return singleValuedSlots; }

/// @brief Mark the derived `StaticDefinitionImage` snapshot requiring a full rebuild.
/// @details Called by structural mutators (configuration, binary load, alias
///          retirement, full OR-index rebuild, tests). Prefer granular
///          `mark*Dirty` helpers for single-entry inserts or metadata updates.
/// @return Nothing.
void markStaticImageDirty() {
    staticImageHolder_.dirty = true;
    staticImageHolder_.fullRebuildNeeded = true;
}

/// @brief Mark one compiled entity entry out of date in `StaticDefinitionImage`.
/// @details Records @p name for O(delta) `applyIncremental()` unless a full
///          rebuild is already queued.
/// @param name Core expression name in `compiledExpressions`.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see syncStaticImageNow, markStaticImageDirty.
void markEntityDirty(const std::string& name);

/// @brief Mark one core configuration entry out of date in `StaticDefinitionImage`.
/// @details Records @p name for O(delta) `applyIncremental()` unless a full
///          rebuild is already queued.
/// @param name Core expression name in `coreExpressionMap`.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see syncStaticImageNow, markStaticImageDirty.
void markCoreConfigDirty(const std::string& name);

/// @brief Mark the compiled-OR index out of date after an append via `indexCompiledOr`.
/// @details Defers copying the appended entry and shape table until the next sync.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see indexCompiledOr, syncStaticImageNow.
void markOrIndexDirty();

/// @brief Mark one table-join entry out of date in `StaticDefinitionImage`.
/// @details Records @p key for O(delta) `applyIncremental()` unless a full
///          rebuild is already queued.
/// @param key Group key in `tableJoins`.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see syncStaticImageNow, markStaticImageDirty.
void markTableJoinDirty(const std::string& key);

/// @brief Mark `typedEqualityEntities` out of date after an append.
/// @details Defers copying appended typed-equality records until the next sync.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see syncStaticImageNow, markStaticImageDirty.
void markTypedEqDirty();

/// @brief Mark `singleValuedSlots` out of date after an append.
/// @details Defers copying appended single-valued slot marks until the next sync.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see recordSingleValuedSlot, syncStaticImageNow.
void markSingleValuedSlotsDirty();

/// @brief Rebuild or incrementally sync the frozen `StaticDefinitionImage` snapshot immediately.
/// @details Single-threaded seam only (asserts `!WorkerContext::inParallelWorkerPhase()`).
///          Ignores active `StaticImageSyncDeferGuard` scopes so compiler helpers that
///          must read `staticImage()` synchronously stay clean without weakening the
///          strict `staticImage()` assertion (Rule 19). Runs full `rebuild()` when
///          unsynced, flagged `fullRebuildNeeded`, or above `kCompactDeadBytesThreshold`;
///          otherwise patches only dirty items via `applyIncremental()`. Returns in O(1)
///          when clean and synced.
/// @return Nothing.
void syncStaticImageNow() const;

/// @brief Rebuild the frozen `StaticDefinitionImage` snapshot if dirty or unsynced.
/// @details Single-threaded seam only (asserts `!WorkerContext::inParallelWorkerPhase()`).
///          Returns immediately in O(1) when already clean and synced, or when a
///          `StaticImageSyncDeferGuard` scope is active on this registry.
/// @return Nothing.
void syncStaticImage() const;

/// @brief Scoped guard coalescing `syncStaticImage()` calls across batch mutations.
/// @details Increments `deferSyncDepth` on entry and decrements it on exit; when
///          the outermost guard exits, it calls `syncStaticImage()` once. Nested
///          guards compose cleanly and never weaken `staticImage()`'s strict
///          clean-and-synced assertion (Rule 19).
/// @invariant Single-threaded seams only (asserts `!WorkerContext::inParallelWorkerPhase()`
///            on entry and exit); must exit before any `staticImage()` read.
/// @see CompiledDefinitionRegistry::syncStaticImage.
class StaticImageSyncDeferGuard {
public:
    /// @brief Begin deferring `syncStaticImage()` calls on @p registry.
    /// @details Asserts single-threaded execution and increments `deferSyncDepth`.
    /// @param registry Registry whose static image rebuilds are coalesced.
    /// @return Constructed guard.
    explicit StaticImageSyncDeferGuard(const CompiledDefinitionRegistry& registry);

    /// @brief End deferring `syncStaticImage()` calls and sync if outermost.
    /// @details Asserts single-threaded execution and `deferSyncDepth > 0`;
    ///          rebuilds the snapshot once when `deferSyncDepth` returns to `0`.
    /// @return Nothing.
    ~StaticImageSyncDeferGuard();

    StaticImageSyncDeferGuard(const StaticImageSyncDeferGuard&) = delete;
    StaticImageSyncDeferGuard& operator=(const StaticImageSyncDeferGuard&) = delete;
    StaticImageSyncDeferGuard(StaticImageSyncDeferGuard&&) = delete;
    StaticImageSyncDeferGuard& operator=(StaticImageSyncDeferGuard&&) = delete;

private:
    const CompiledDefinitionRegistry& registry_;
};

/// @brief Read the synced pool-backed `StaticDefinitionImage` snapshot.
/// @details Asserts that `syncStaticImage()` has run since the last mutation so
///          stale reads fail immediately (Rule 19). Zero heap allocation.
/// @return Const reference to the frozen snapshot.
const StaticDefinitionImage& staticImage() const {
    assert(staticImageHolder_.image.synced() && !staticImageHolder_.dirty
        && "CompiledDefinitionRegistry::staticImage: call syncStaticImage() at a single-threaded seam after mutation");
    return staticImageHolder_.image;
}

/// @brief Return cumulative full `StaticDefinitionImage::rebuild()` executions.
/// @details Telemetry and unit-test observability only; never a prover input.
/// @return Monotonic full-rebuild count for this registry's snapshot holder.
int64_t staticImageRebuildCount() const { return staticImageHolder_.image.rebuildCount(); }

/// @brief Return cumulative incremental `StaticDefinitionImage::applyIncremental()` executions.
/// @details Telemetry and unit-test observability only; never a prover input.
/// @return Monotonic incremental-patch count for this registry's snapshot holder.
int64_t staticImagePatchCount() const { return staticImageHolder_.image.patchCount(); }

/// @brief Return pool blocks currently held by the static definition image.
/// @details Forwards `StaticDefinitionImage::blocksHeld()` for telemetry and tests.
/// @return Held block count (0 before first non-empty sync or after copy/clear).
int64_t staticImageBlocksHeld() const { return staticImageHolder_.image.blocksHeld(); }

/// @brief Return bytes currently used by the static definition image arena.
/// @details Forwards `StaticDefinitionImage::bytesUsed()` for telemetry and tests.
/// @return Used arena byte span.
int64_t staticImageBytesUsed() const { return staticImageHolder_.image.bytesUsed(); }

/// @brief Return pool blocks currently held by the lazy table-join request pool.
/// @details Returns `0` until the first `requestTableJoin` allocates the pool or
///          after `releaseTableJoinRequestPool()`.
/// @return Held block count from `staticMemory()` / `runMemory()`.
int64_t tableJoinRequestPoolBlocksHeld() const;

/// @brief Release the lazy table-join request pool's arena blocks back to `staticMemory()`.
/// @details Resets count and pointers under the pool mutex; subsequent requests
///          re-allocate lazily. Safe at single-threaded seams and unit tests.
/// @return Nothing.
void releaseTableJoinRequestPool() const;

private:


ce::CoreExpressionMap coreExpressionMap;
CompiledExpressionMap compiledExpressions;
std::vector<CompiledOrEntry> compiledOrEntries;
std::map<std::string, int32_t, std::less<>> compiledOrByName;
std::vector<CompiledOrShapeKey> compiledOrByShape;
        // std::less<> (transparent) so span-fed gates can probe with a
        // std::string_view — the ordering is byte-identical to std::less<
        // std::string>, so nothing observable moves.
std::set<std::string, std::less<>> operators;
        // std::less<> (transparent) so the prepareIntegrationCore2 core-expression
        // probes can lookup with a std::string_view (0% heap). This is a genuine
        // snapshot of the coreExpressionMap keys taken BEFORE extendCoreExpressionMap
        // / the OR-core insert (which add keys later), so it is a strict SUBSET of
        // coreConfig -- NOT interchangeable with a coreConfig fence, which would
        // widen membership. The transparent ordering is byte-identical to
        // std::less<std::string>, so the set's contents are unchanged.



std::set<std::string, std::less<>> expressionsFromConfig;
std::set<std::string> baseExpressionNames;
std::vector<TypedEqualityEntity> typedEqualityEntities;
        // The probe's single-valued slots in record order
        // (D-891).
std::vector<std::pair<std::string, int32_t>> singleValuedSlots;
int implCounter = 0;
int existenceCounter = 0;
int andCounter = 0;
int orCounter = 0;
int variableCounter = 0;
        // Joined tables by group key (D-807): written at the
        // barrier only, read lock-free in bursts.
std::map<std::string, TableJoinEntry, std::less<>> tableJoins;
        // Lazy pool-backed request buffer of the running burst, guarded by mutex.
        // A registry is copied (precompiled definitions are cached and restored);
        // a copy gets its own empty lazy pool and unlocked mutex (0 blocks held).
struct RequestMutex {
    std::mutex mutex;
    RequestMutex() = default;
    RequestMutex(const RequestMutex&) noexcept {}
    RequestMutex& operator=(const RequestMutex&) noexcept { return *this; }
};
struct StaticTableJoinRequestPool {
    mutable LbArena arena{ &staticMemory() };
    mutable char* bytes = nullptr;
    mutable int32_t* lens = nullptr;
    mutable int32_t count = 0;
    mutable RequestMutex mutex;

    StaticTableJoinRequestPool() = default;
    StaticTableJoinRequestPool(const StaticTableJoinRequestPool&) noexcept {}
    StaticTableJoinRequestPool& operator=(const StaticTableJoinRequestPool& other) noexcept {
        if (this != &other) release();
        return *this;
    }

    /// @brief Allocate the fixed-capacity request key and length arrays lazily.
    /// @details Caller must hold `mutex.mutex`. Allocates 4 MiB byte storage and
    ///          16 KiB length storage from `arena` bound to `staticMemory()`.
    /// @return Nothing.
    void ensureAllocated() const {
        if (bytes != nullptr) return;
        const int32_t bytesCap = kMaxTableJoinRequests * kMaxTableJoinKeyBytes;
        const int32_t lensCap = kMaxTableJoinRequests * static_cast<int32_t>(sizeof(int32_t));
        const ArenaOffset bOff = arena.alloc(bytesCap, 1);
        bytes = arena.resolve(bOff);
        const ArenaOffset lOff = arena.alloc(lensCap, static_cast<int32_t>(alignof(int32_t)));
        lens = reinterpret_cast<int32_t*>(arena.resolve(lOff));
        std::memset(lens, 0, static_cast<std::size_t>(lensCap));
    }

    /// @brief Release all pool blocks and reset buffer pointers and waiting count.
    /// @details Safe across copy-assignment and single-threaded teardown/tests.
    /// @return Nothing.
    void release() const {
        std::lock_guard<std::mutex> lock(mutex.mutex);
        bytes = nullptr;
        lens = nullptr;
        count = 0;
        arena.releaseAll();
    }
};
mutable StaticTableJoinRequestPool tableJoinRequestPool_;
struct StaticDefinitionImageHolder {
    mutable StaticDefinitionImage image;
    mutable bool dirty = true;
    mutable bool fullRebuildNeeded = true;
    mutable bool dirtyOrIndex = false;
    mutable bool dirtyTypedEq = false;
    mutable bool dirtySingleValuedSlots = false;
    mutable std::vector<std::string> dirtyCoreConfigs;
    mutable std::vector<std::string> dirtyEntities;
    mutable std::vector<std::string> dirtyTableJoins;
    mutable int32_t deferSyncDepth = 0;

    /// @brief Clear all pending dirty queues and reset dirty flags after a sync.
    /// @details Leaves `deferSyncDepth` and `image` untouched.
    /// @return Nothing.
    void clearDirty() const {
        dirty = false;
        fullRebuildNeeded = false;
        dirtyOrIndex = false;
        dirtyTypedEq = false;
        dirtySingleValuedSlots = false;
        dirtyCoreConfigs.clear();
        dirtyEntities.clear();
        dirtyTableJoins.clear();
    }

    StaticDefinitionImageHolder() = default;
    StaticDefinitionImageHolder(const StaticDefinitionImageHolder&) noexcept
        : image(), dirty(true), fullRebuildNeeded(true), deferSyncDepth(0) {}
    StaticDefinitionImageHolder& operator=(const StaticDefinitionImageHolder& other) noexcept {
        if (this != &other) {
            image.clear();
            dirty = true;
            fullRebuildNeeded = true;
            dirtyOrIndex = false;
            dirtyTypedEq = false;
            dirtySingleValuedSlots = false;
            dirtyCoreConfigs.clear();
            dirtyEntities.clear();
            dirtyTableJoins.clear();
            deferSyncDepth = 0;
        }
        return *this;
    }
};
mutable StaticDefinitionImageHolder staticImageHolder_;
bool contrapositionAndSupportDirty = true;
bool disintegrationPackagesDirty = true;
bool reducedOrClosureDirty = true;
bool fullOrRescan = true;
bool fullContrapositionRescan = true;
bool fullConjunctionRescan = true;
bool fullSupportingRescan = true;
bool fullDisintegrationRescan = true;
std::vector<std::string> pendingOrEntities;
std::vector<std::string> pendingExistenceEntities;
std::vector<std::string> pendingContrapositionEntities;
std::vector<std::string> pendingConjunctionEntities;
std::vector<std::string> pendingSupportingEntities;
std::vector<std::string>* newEntityLog = nullptr;
        // The generation of the walk-visible entity fields
        // (`discoverWalkGeneration`, D-1110).
int32_t discoverWalkGeneration_ = 0;
/// @brief Mark all compiled-definition-derived rule caches for a full rescan.
/// @details Flags contraposition/supporting rules, disintegration packages, and
///          reduced-OR closure for a full registry scan (used after bulk load,
///          erase, or replacement of an existing entry). Callers separately
///          invoke `markEntityDirty(name)` or `markStaticImageDirty()` for the
///          `StaticDefinitionImage` snapshot.
/// @return Nothing.
void markCompiledExpressionsDirty() {
    contrapositionAndSupportDirty = true;
    disintegrationPackagesDirty = true;
    reducedOrClosureDirty = true;
    fullOrRescan = true;
    fullContrapositionRescan = true;
    fullConjunctionRescan = true;
    fullSupportingRescan = true;
    fullDisintegrationRescan = true;
    pendingOrEntities.clear();
    pendingExistenceEntities.clear();
    pendingContrapositionEntities.clear();
    pendingConjunctionEntities.clear();
    pendingSupportingEntities.clear();
}
/// @brief Queue one newly inserted compiled entity for incremental derived-rule preparation.
/// @details Records @p name only in the dirty queue(s) relevant to @p category
/// so barrier-seam compilers inspect new entities instead of rescanning the full
/// `compiledExpressions` map. When `newEntityLog` is active and @p isNew is true,
/// appends @p name so the active pass marks newly minted auxiliaries without a
/// full-map address walk. Overwriting an existing entry (`!isNew`) falls back to
/// `markCompiledExpressionsDirty()`.
/// @param name     Registry key inserted into `compiledExpressions`.
/// @param category Category of the inserted entity (`"or"`, `"and"`,
///                 `"implication"`, `"existence"`, or `"atomic"`).
/// @param isNew    True iff @p name was absent from `compiledExpressions` before insert.
/// @return Nothing.
void markCompiledEntityDirty(const std::string& name, const std::string& category, bool isNew = true) {
    markEntityDirty(name);
    if (!isNew) {
        markCompiledExpressionsDirty();
        return;
    }
    if (newEntityLog != nullptr) newEntityLog->push_back(name);
    if (category == "or") {
        reducedOrClosureDirty = true;
        if (!fullOrRescan) pendingOrEntities.push_back(name);
    } else if (category == "and") {
        contrapositionAndSupportDirty = true;
        if (!fullContrapositionRescan) pendingContrapositionEntities.push_back(name);
        if (!fullConjunctionRescan) pendingConjunctionEntities.push_back(name);
    } else if (category == "implication") {
        contrapositionAndSupportDirty = true;
        if (!fullContrapositionRescan) pendingContrapositionEntities.push_back(name);
        if (!fullSupportingRescan) pendingSupportingEntities.push_back(name);
    } else if (category == "existence") {
        disintegrationPackagesDirty = true;
        if (!fullDisintegrationRescan) pendingExistenceEntities.push_back(name);
    } else {
        assert(category == "atomic"
            && "markCompiledEntityDirty: unexpected entity category");
    }
}
friend class StaticDefinitionImage;
friend class StructuralCompiler;
friend class OrRuleCompiler;
friend class ExistenceRuleCompiler;
friend class SupportingRuleCompiler;
friend class IntegrationRuleCompiler;
friend class CompilationPersistence;
friend class CompilationReuse;
friend struct CompiledDefinitionFixture;
};
} // namespace gl
