/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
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
        /// (`checkNecessityForEquality`, `disintegrateExprHypothetically` read it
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
static constexpr int32_t kMaxTableJoinRequests = 64;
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

private:


ce::CoreExpressionMap coreExpressionMap;
CompiledExpressionMap compiledExpressions;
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
        // Request pool of the running burst, guarded by tableJoinRequestMutex.
        // A registry is copied (precompiled definitions are cached and
        // restored); a copy gets its own unlocked mutex.
struct RequestMutex {
    std::mutex mutex;
    RequestMutex() = default;
    RequestMutex(const RequestMutex&) noexcept {}
    RequestMutex& operator=(const RequestMutex&) noexcept { return *this; }
};
mutable RequestMutex tableJoinRequestMutex;
mutable std::array<std::array<char, kMaxTableJoinKeyBytes>, kMaxTableJoinRequests> tableJoinRequestBytes{};
mutable std::array<int32_t, kMaxTableJoinRequests> tableJoinRequestLens{};
mutable int32_t tableJoinRequestCount = 0;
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
