/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../project_paths.hpp"
#include "../infra/hashburst_dump.hpp"
#include "../memory.hpp"
#include "../filter.hpp"
#include "../compilation_state.hpp"
#include "../compiler/expression_parser.hpp"
#include "../compiler/compilation_normalizer.hpp"
#include "../compiler/compilation_persistence.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../inference/hash_key_builder.hpp"
#include "../inference/hash_rule_index.hpp"
#include "../inference/hash_rule_classifier.hpp"
#include "../inference/hash_request_generator.hpp"
#include "../inference/hash_rule_evaluator.hpp"
#include "../inference/burst_stop_line.hpp"
#include "../logical_block/logic_block_identity.hpp"
#include "../logical_block/statement_knowledge.hpp"
#include "../logical_block/deferred_ancestor_admission.hpp"
#include "../logical_block/update_global_single_chapter_record.hpp"
#include "../logical_block/or_implication_refuter.hpp"
#include "../logical_block/or_implication_selection.hpp"
#include "../logical_block/watch_bridge.hpp"
#include "../logical_block/canonical_form_cache.hpp"
#include "../logical_block/compact_canon_pair.hpp"
#include "../logical_block/numeric_less.hpp"
#include "../logical_block/implication_subproof_outcome.hpp"
#include "../logical_block/collected_record.hpp"
#include "../logical_block/collected_arena.hpp"
#include "../logical_block/new_variable_store.hpp"
#include "../logical_block/witness_meta_store.hpp"
#include "../logical_block/rejection_record.hpp"
#include "../logical_block/rejection_store.hpp"
#include "../logical_block/scanned_token_runs.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../logical_block/scope_type_resolver.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../logical_block/canonical_template_matcher.hpp"
#include "../logical_block/rejected_source_memory.hpp"
#include "../logical_block/integration_instruction_builder.hpp"
#include "../logical_block/unary_rule_memory.hpp"
#include "../logical_block/admission_marker_builder.hpp"
#include "../compiler/existence_rule_compiler.hpp"
#include "../compiler/implication_builder.hpp"
#include "../compiler/or_rule_compiler.hpp"
#include "../compiler/structural_compiler.hpp"
#include "../compiler/supporting_rule_compiler.hpp"
#include "../compiler/compilation_reuse.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../proof/worker_context.hpp"
#include "../infra/rt_tracker.hpp"
#include "../infra/hashburst_dump.hpp"
#include "../memory_infra/steward.hpp"
#include "../memory_infra/lb_store.hpp"
#include "../mail_log.hpp"
#include "../simple_map_store.hpp"
#include "../memory_infra/or_implication_match_index.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
#include "phase13_timing_slot.hpp"
#include "watch_ledger.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>
namespace gl {
namespace tests { struct EquivalenceQueriesFixture; }
/// @brief Equivalence Queries operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class EquivalenceQueries {
friend struct tests::EquivalenceQueriesFixture;
public:

/// @brief Whether a ground statement is known at a scope or one of its
        ///        ancestors, up to the scope's complete classes
        ///        (D-406).
        ///
        /// @details
        /// The known probe of the implication gate. A reflexive equality
        /// `(=[x,x])` is known; every other statement is known when it is a
        /// row (`statementKnownAtOrAbove`): a literal known row at the scope
        /// or an ancestor, or a row on the ancestor chain equal to it up to
        /// the complete classes of @p scopeId (I-254). The disintegration
        /// state of a matching row is irrelevant.
        ///
        /// @param element Clean (u_-stripped) ground statement text on
        ///                caller-owned storage.
        /// @param scopeId Minted scope where the statement is needed.
        /// @param mb      Owning block, its classes and known-statement store.
        /// @return True iff the statement is a reflexive equality or known
        ///         at @p scopeId or an ancestor, literally or up to the
        ///         classes of @p scopeId.
        /// @invariant Creates no proof row; only arena-backed derived
        ///            comparison indexes are synchronized.
        /// @see statementKnownAtOrAbove, compactKnownUpToEquality (the
        ///      exact-scope twin), ancestorKnown, matchingCanonicalTemplates.
bool elementKnownAtOrAbove(StrSpan element, NameId scopeId, Memory& mb);

/// @brief Whether a ground statement is a row of a scope or one of its
        ///        ancestors, literally or up to the scope's complete classes
        ///        (D-771).
        ///
        /// @details
        /// The row part of `elementKnownAtOrAbove`, without its reflexive
        /// equality shortcut: a literal known row at the scope or an ancestor
        /// (`ancestorKnown`) is known; otherwise the shared statement posting
        /// index compares the text with the rows owned by each scope on the
        /// ancestor chain, both normalized through the complete classes of
        /// @p scopeId (I-254), so a row that names another class member
        /// counts. A reflexive equality counts only as such a row.
        ///
        /// The probe asks whether a statement is written down, not whether it
        /// is true: the implied-OR refusal at the deposit door needs a
        /// disjunct that a later negation meets as a literal contradiction.
        ///
        /// @param element Clean (u_-stripped) ground statement text on
        ///                caller-owned storage.
        /// @param scopeId Minted scope where the statement is needed.
        /// @param mb      Owning block, its classes and known-statement store.
        /// @return True iff a row at @p scopeId or an ancestor equals the
        ///         statement, literally or up to the classes of @p scopeId.
        /// @invariant Creates no proof row; only arena-backed derived
        ///            comparison indexes are synchronized.
        /// @see elementKnownAtOrAbove, CaseProcessor::compactStatementImplied,
        ///      ancestorKnown, matchingCanonicalTemplates.
bool statementKnownAtOrAbove(StrSpan element, NameId scopeId, Memory& mb);

/// @brief Prepared overload of `statementKnownAtOrAbove` when caller already initialized `@p scopeId`
        ///        and resolved whether `@p scopeId` has non-empty canonical equivalence classes.
        /// @param element         Clean (u_-stripped) ground statement text.
        /// @param scopeId         Minted scope where the statement is needed.
        /// @param mb              Owning block, its classes and known-statement store.
        /// @param hasCanonClasses Whether `canonicalEquivalenceClassesMap` at @p scopeId is non-empty.
        /// @return True iff a row at @p scopeId or an ancestor equals @p element up to classes.
        inline bool statementKnownAtOrAbovePrepared(StrSpan element, NameId scopeId,
            Memory& mb, bool hasCanonClasses);

/// @brief Whether a statement fills an open element: the same head and
        ///        arity, every fixed argument equal and one value for each
        ///        open variable across its places, up to the complete classes
        ///        of a scope (D-641).
        ///
        /// @details
        /// The match of the open subproof gate. An open element is a clean
        /// (u_-stripped) element of an integration instruction whose
        /// arguments that are not fixed are open variables of the instruction:
        /// its `marker` or a `pi_` variable bound by one of its existences. A
        /// statement fills it when the text before `[` is the same (a
        /// negation included), both carry the same number of arguments, each
        /// fixed argument and the statement's argument at its place have one
        /// representative in the complete classes of @p scopeId (I-254), and
        /// the statement's arguments at the places of one open variable have
        /// one representative as well; different open variables may take
        /// different values. The values are not reported: the gate asks only
        /// whether some values exist.
        ///
        /// @param open      Clean open element with at least one open
        ///                  variable, on caller-owned storage.
        /// @param statement Clean ground statement on caller-owned storage.
        /// @param scopeId   Minted scope whose complete classes normalize both.
        /// @param mb        Owning block and its classes.
        /// @return True iff @p statement fills @p open at @p scopeId.
        /// @invariant Creates no proof row and mints into no interner; only
        ///            the scope's derived class view is initialized.
        /// @see openElementKnownAtOrAbove,
        ///      ImplicationSubproofs::drainSubproofArrivals.
bool openElementMatches(StrSpan open, StrSpan statement, NameId scopeId, Memory& mb);

/// @brief Whether some known row at a scope or one of its ancestors fills an
        ///        open element, up to the scope's complete classes
        ///        (D-641).
        ///
        /// @details
        /// The known probe of an open gate element: the element is known for
        /// some values of the instruction's open variables. The rows come
        /// from the shared statement posting index (`keysByShape` of
        /// `canonicalUses.statementMatches`): every live known row owned by
        /// @p scopeId or an ancestor whose text before `[` equals the
        /// element's is tested with `openElementMatches` at @p scopeId. A
        /// row known only below @p scopeId never counts.
        ///
        /// @param open    Clean open element with at least one open
        ///                variable, on caller-owned storage.
        /// @param scopeId Minted scope where the element is needed.
        /// @param mb      Owning block, its classes and known-statement store.
        /// @return True iff a known row at @p scopeId or an ancestor fills
        ///         @p open.
        /// @invariant Creates no proof row; only arena-backed derived
        ///            comparison indexes and the scope's class view are
        ///            synchronized.
        /// @see openElementMatches, elementKnownAtOrAbove,
        ///      ImplicationSubproofs::openImplicationSubproof.
bool openElementKnownAtOrAbove(StrSpan open, NameId scopeId, Memory& mb);

/// @brief Iteratively match a chain of possibly-open probe elements against known rows at @p scopeId.
/// @details Substitutes accumulated variable bindings into each probe in @p order; ground probes
///          are tested via @p isKnownFn while open probes enumerate candidate rows via
///          `collectOpenElementRows` and bind via `openElementBinding`.
/// @tparam IsOpenFn  Callable `bool(StrSpan probe)`.
/// @tparam IsKnownFn Callable `bool(StrSpan probe)`.
/// @param mb                     Owning logical block.
/// @param scopeId                Validity scope where matches are evaluated.
/// @param probes                 Probe spans indexed by @p order.
/// @param order                  Permutation/subset of probe indices to match.
/// @param count                  Number of entries in @p order (`0 <= count <= MAX_INSTRUCTION_ELEMENTS`).
/// @param isOpenFn               Predicate returning true while a probe still contains open variables.
/// @param isKnownFn              Predicate testing whether a ground probe holds at @p scopeId.
/// @param assertPositiveBinding  When true, asserts `openElementBinding` yields `n > 0` for every row.
/// @param gen                    Worker general scratch arena.
/// @param strings                Worker string scratch arena.
/// @return True iff there exists a consistent binding satisfying all probes in @p order.
/// @invariant Zero heap allocation; zero recursion (`D-1011`).
template <typename IsOpenFn, typename IsKnownFn>
inline bool matchOpenElementChain(Memory& mb, NameId scopeId, const StrSpan* probes,
        const int32_t* order, int32_t count, IsOpenFn&& isOpenFn, IsKnownFn&& isKnownFn,
        bool assertPositiveBinding, ScratchArena& gen, ScratchArena& strings) {
    assert(count >= 0 && count <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
        && "matchOpenElementChain: count exceeds MAX_INSTRUCTION_ELEMENTS");
    if (count == 0) return true;
    const int32_t bindCap = count * ExecutionParameters::MAX_ARITY;
    StrSpan* boundNames = static_cast<StrSpan*>(static_cast<void*>(gen.resolve(
        gen.alloc(sizeof(StrSpan) * static_cast<std::size_t>(bindCap), alignof(StrSpan)))));
    StrSpan* boundValues = static_cast<StrSpan*>(static_cast<void*>(gen.resolve(
        gen.alloc(sizeof(StrSpan) * static_cast<std::size_t>(bindCap), alignof(StrSpan)))));
    StrReplacement* pairs = allocScratchArray<StrReplacement>(gen, bindCap);
    int32_t boundN = 0;

    struct MatchFrame {
        int32_t pos;
        ArenaOffset strMark;
        StrSpan probe;
        int32_t savedBoundN;
        int32_t rowStart;
        int32_t rowEnd;
        int32_t r;
    };
    MatchFrame frames[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    DirtyState poolDirty = DirtyState::Clean;
    PagedVector<int64_t> rowPool(&gen, &poolDirty);
    int32_t sp = -1;

    auto advanceChain = [&](int32_t startPos) -> bool {
        int32_t pos = startPos;
        while (pos < count) {
            const ArenaOffset stepStrMark = strings.cursor();
            const StrSpan rawProbe = probes[order[pos]];
            StrSpan probe = rawProbe;
            if (boundN > 0) {
                for (int32_t k = 0; k < boundN; ++k) pairs[k] = StrReplacement{ boundNames[k], boundValues[k] };
                probe = StrSpan(replaceKeysScratch(strings, rawProbe, pairs, boundN));
            }
            if (!isOpenFn(probe)) {
                const bool ok = isKnownFn(probe);
                strings.popTo(stepStrMark);
                if (!ok) return false;
                ++pos;
                continue;
            }
            ++sp;
            assert(sp < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "matchOpenElementChain: frame depth exceeds MAX_INSTRUCTION_ELEMENTS");
            MatchFrame& nf = frames[sp];
            nf.pos = pos;
            nf.strMark = stepStrMark;
            nf.probe = probe;
            nf.savedBoundN = boundN;
            nf.rowStart = rowPool.size();
            {
                DirtyState dirty = DirtyState::Clean;
                PagedVector<int64_t> rows(&gen, &dirty);
                collectOpenElementRows(probe, scopeId, mb, rows);
                for (int32_t j = 0; j < rows.size(); ++j) rowPool.push_back(rows[j]);
            }
            nf.rowEnd = rowPool.size();
            nf.r = nf.rowStart;
            return true;
        }
        return true;
    };

    if (!advanceChain(0)) return false;
    if (sp < 0) return true;
    while (sp >= 0) {
        MatchFrame& f = frames[sp];
        bool descended = false;
        while (f.r < f.rowEnd) {
            const int32_t curRowIdx = f.r++;
            const StrSpan text = mb.nameMap.decodeView(Codec<StatementKey>::decode(rowPool[curRowIdx]).orig);
            StrSpan names[ExecutionParameters::MAX_ARITY];
            StrSpan values[ExecutionParameters::MAX_ARITY];
            const int32_t n = openElementBinding(f.probe, text, scopeId, mb, names, values,
                ExecutionParameters::MAX_ARITY);
            if (assertPositiveBinding) {
                assert(n > 0 && "matchOpenElementChain: a collected row fills its element");
            } else if (n <= 0) {
                continue;
            }
            boundN = f.savedBoundN;
            for (int32_t x = 0; x < n; ++x) {
                assert(boundN < bindCap && "matchOpenElementChain: binding count exceeds cap");
                boundNames[boundN] = names[x];
                boundValues[boundN++] = values[x];
            }
            const int32_t prevSp = sp;
            if (!advanceChain(f.pos + 1)) {
                boundN = f.savedBoundN;
                continue;
            }
            if (sp == prevSp) return true;
            descended = true;
            break;
        }
        if (!descended) {
            boundN = f.savedBoundN;
            rowPool.truncate(f.rowStart);
            strings.popTo(f.strMark);
            --sp;
        }
    }
    return false;
}

/// @brief The values a ground statement gives the open variables of an open
        ///        element, up to a scope's complete classes, or -1 when it does
        ///        not fill the element (D-880).
        ///
        /// @details
        /// The binding form of `openElementMatches`: the same fill test (the
        /// text before `[` equal, the same number of arguments, every fixed
        /// argument and every open variable read through the complete classes
        /// of @p scopeId, one value per open variable), but the open variables
        /// and their canonical values are written out in first-occurrence
        /// order. The catch gate of an induction step block reads them to give
        /// an instruction's open witness one value across several elements.
        ///
        /// @param open      Clean open element with at least one open
        ///                  variable (`marker` or a `pi_` name), on
        ///                  caller-owned storage.
        /// @param statement Clean ground statement on caller-owned storage.
        /// @param scopeId   Minted scope whose complete classes normalize both.
        /// @param mb        Owning block and its classes.
        /// @param names     Out: the open variables (spans into @p open).
        /// @param values    Out: their canonical values at @p scopeId (spans
        ///                  valid until the next mint into the block's NameMap).
        /// @param cap       Capacity of @p names and @p values; at least
        ///                  `MAX_ARITY`.
        /// @return The number of open variables (at least one) when
        ///         @p statement fills @p open, -1 otherwise.
        /// @invariant Creates no proof row and mints into no interner; only
        ///            the scope's derived class view is initialized.
        /// @see openElementMatches, collectOpenElementRows.
int32_t openElementBinding(StrSpan open, StrSpan statement, NameId scopeId, Memory& mb,
            StrSpan* names, StrSpan* values, int32_t cap);

/// @brief Collect the known rows at a scope or one of its ancestors that fill
        ///        an open element, up to the scope's complete classes
        ///        (D-880).
        ///
        /// @details
        /// The collecting form of `openElementKnownAtOrAbove`: every live known
        /// row owned by @p scopeId or an ancestor whose text before `[` equals
        /// the element's and that fills it (`openElementBinding`) is appended
        /// to @p rows as its statement key, in the posting order of the shared
        /// index, ancestors nearest first. A caller that must give one open
        /// variable the same value in several elements walks the rows one by
        /// one; the index walk itself calls back into nothing.
        ///
        /// @param open    Clean open element with at least one open variable,
        ///                on caller-owned storage.
        /// @param scopeId Minted scope where the element is needed.
        /// @param mb      Owning block, its classes and known-statement store.
        /// @param rows    Out: the statement keys of the filling rows, appended.
        /// @return Nothing.
        /// @invariant Creates no proof row; only arena-backed derived
        ///            comparison indexes and the scope's class view are
        ///            synchronized.
        /// @see openElementKnownAtOrAbove, openElementBinding.
void collectOpenElementRows(StrSpan open, NameId scopeId, Memory& mb, PagedVector<int64_t>& rows);

/// @brief Whether a disjunct is already refuted at a scope or an ancestor
        ///        (D-789).
        ///
        /// @details
        /// True when the disjunct's negation is known at @p scopeId or an
        /// ancestor — literally or up to the complete classes of
        /// @p scopeId (`elementKnownAtOrAbove` on the negated text, built
        /// by `DefinitionExpansion::negateScratch`: a leading `!` is
        /// dropped, otherwise one is added) — or when the disjunct is a
        /// positive conjunction (an `and`-category compact, named or
        /// numbered, looked up in @p definitions) one of whose flattened
        /// elements is refuted by the same test, e.g. `(and23[0,n,r,p])`
        /// = `(0 = n && r = p)` under a known `!(=[0,n])`. The mirror of
        /// `CaseProcessor::orDisjunctTrueAt`, which needs every element; one
        /// refuted element refutes the conjunction. A negated disjunct is
        /// refuted only through its own positive row. Uses an explicit
        /// heap-free scratch frame stack (`genScratchArenas`).
        ///
        /// @param definitions Compiled definition registry resolving
        ///                    conjunction entities and their elements.
        /// @param clean       Clean (u_-stripped) disjunct text on
        ///                    caller-owned storage.
        /// @param scopeId     Minted scope where the disjunct is tested.
        /// @param mb          Owning block, its classes and
        ///                    known-statement store.
        /// @param depth       Conjunction nesting depth of this call (0 at
        ///                    the top; bounded by `MAX_INSTRUCTION_ELEMENTS`).
        /// @return True iff the disjunct is refuted at @p scopeId or an
        ///         ancestor.
        /// @invariant Creates no proof row, mints nothing in the NameMap,
        ///            uses zero heap, and has zero recursion; only
        ///            `elementKnownAtOrAbove`'s arena-backed derived
        ///            comparison indexes are synchronized.
        /// @see elementKnownAtOrAbove, CaseProcessor::orDisjunctTrueAt,
        ///      CaseProcessor::retireRefutedOrIntegrationCases,
        ///      IntegrationProcessor::prepareIntegrationCore2NoDrain.
bool orDisjunctRefutedAt(const CompiledDefinitionRegistry& definitions,
                            StrSpan clean, NameId scopeId, Memory& mb,
                            int32_t depth = 0);

/// @brief Hoist a chain of empty zero-new-assumption bare `_orint_` branch
///        scopes up to the shallowest non-`main` parent holding equivalent
///        knowledge.
///
/// @details
/// Starting at @p scopeId, walks parent-ward while each visited scope `cur` is:
/// (1) neither filtered (`intValidityNamesToFilter`), queued for wipe
/// (`pendingWipeScopes`), nor empty-stacked; (2) a bare `orint_` scope
/// (`orint_<orSig>_(<head>)`, never goal-qualified `<goal>_subproof_orint_...`
/// and never hoisting onto `NameMap::MAIN_ID`); (3) an instance whose compiled
/// `or`-category signature flattens iteratively (explicit frame stack on
/// `genScratchArenas()`) so every peer disjunct other than the single
/// matched selected disjunct `<head>` already has its negation known at or
/// above `parentOf(cur)` (`elementKnownAtOrAbove`); and (4) free of any live
/// known statement row at `cur` itself in `mb.intKnownStatements`. Blocks
/// with `primedForContradiction == true` return @p scopeId unchanged.
///
/// Because such an empty bare `_orint_` branch introduces zero assumptions
/// beyond `parentOf(cur)` and holds zero local rows, preparing a new goal or
/// subproof at `parentOf(cur)` reaches the exact same facts without
/// repeating or permuting identical preparations across nested sibling
/// chains.
///
/// @param definitions Compiled definition registry resolving `or` entities
///                    and nested `or` elements.
/// @param scopeId     Candidate scope id to potentially hoist (`0` or
///                    `NameMap::MAIN_ID` returns itself).
/// @param mb          Owning block, its NameMap, classes, and statement store.
/// @return Nearest ancestor scope id (possibly `scopeId` unchanged) whose
///         intervening bare `_orint_` scopes add zero assumptions and hold
///         no statements; never returns `0` for non-zero @p scopeId.
/// @invariant Zero heap allocation, zero recursion, zero NameMap mints, and
///            no proof rows modified; only `elementKnownAtOrAbove`'s
///            arena-backed comparison indexes are synchronized.
/// @see orDisjunctRefutedAt, elementKnownAtOrAbove,
///      ScopeSyntax::classifyOrScopeView,
///      IntegrationProcessor::prepareIntegrationNoDrain.
NameId hoistEmptyOrIntScope(const CompiledDefinitionRegistry& definitions,
                            NameId scopeId, Memory& mb);

/// @brief Bind inputs for equivalence queries.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
EquivalenceQueries(CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer);

public:
/// @brief Check for a fully disintegrated equivalent expression at one scope.
        /// @details Forwards to the span implementation, whose identity uses the
        /// complete target-scope classes. Ancestor and sibling receipt ownership
        /// does not satisfy this scope's disintegration gate.
        /// @param expr Candidate expression, owned by the caller.
        /// @param validityName Exact disintegration scope.
        /// @param memoryBlock Owning block and complete class views.
        /// @return Whether an equivalent known row is fully disintegrated here.
        /// @see checkForEquivalence(StrSpan, StrSpan, Memory&).
bool checkForEquivalence(const std::string& expr,
            const std::string& validityName, Memory& memoryBlock);

public:
/// @brief Test the canonical identity of fully disintegrated known rows.
        /// @details An already completed literal row is a direct hit. Otherwise
        /// the shared posting index compares both sides at the exact target scope
        /// and reads the live fullyDisintegrated bit from each matching original
        /// record. Classes come from the complete view; no Cartesian expression
        /// family is materialized. Existing application multiplication is separate.
        /// @param expr Candidate expression on caller-owned storage.
        /// @param validityName Registered scope of this disintegration attempt.
        /// @param memoryBlock Owning block, classes and known-statement store.
        /// @return Whether a matching row is fully disintegrated at this scope.
        /// @invariant Uses arena-backed derived indexes; creates no proof row.
        /// @see matchingCanonicalTemplates, CanonicalTemplateIndex.
bool checkForEquivalence(StrSpan expr, StrSpan validityName, Memory& memoryBlock);

        /// @brief Hinted overload bypassing redundant `NameMap` lookups when
        ///        the caller already holds `(exprId, scopeId)`.
        /// @details Identical semantics to the unhinted overload; uses @p hintOrigId
        ///          and @p hintScopeId directly when non-zero instead of probing `nameMap`.
        /// @param expr         Candidate expression span on caller-owned storage.
        /// @param validityName Registered scope span of this disintegration attempt.
        /// @param memoryBlock  Owning logic block, classes, and known-statement store.
        /// @param hintOrigId   Optional interned id of @p expr (0 forces lookup).
        /// @param hintScopeId  Optional interned id of @p validityName (0 forces lookup).
        /// @return True iff a matching row is fully disintegrated at this scope.
        bool checkForEquivalence(StrSpan expr, StrSpan validityName, Memory& memoryBlock,
                                 NameId hintOrigId, NameId hintScopeId);

        /// @brief Initialize canonical scope state on `mb` through the bound canonicalizer.
        /// @param mb    Owning block.
        /// @param scope Target validity scope id.
        void initializeCanonicalScope(Memory& mb, NameId scope) {
            canonicalizer.initializeCanonicalScope(mb, scope);
        }

public:
/// @brief Test whether a compact is a known statement at one scope, up to
///        that scope's complete equivalence classes.
///
/// @details The known-part check of `prepareIntegrationCore2` Case A: an
/// implication compact that is already a known statement needs no subproof.
/// A literal row at the exact scope is a direct hit. Otherwise the shared
/// statement posting index compares the compact with every known statement
/// owned by that exact scope after both are normalized through the scope's
/// complete class view (I-254), so a statement that names another member of a
/// class counts. Unlike `checkForEquivalence`, the disintegration state of the
/// matching row is irrelevant: a known statement is known whether or not it
/// was disintegrated.
///
/// @param compact Candidate compact statement on caller-owned storage.
/// @param validityName Exact scope that owns the matching statement; it must
///        already be registered in the block's name map.
/// @param memoryBlock Owning block, its classes and known-statement store.
/// @return Whether the compact, or a class variant of it at this scope, is a
///         known statement owned by that scope.
/// @invariant Creates no proof row; only arena-backed derived comparison
///            indexes are synchronized.
/// @see checkForEquivalence, matchingCanonicalTemplates.
bool compactKnownUpToEquality(StrSpan compact, StrSpan validityName, Memory& memoryBlock);
private:
/// @brief Pre-parsed open pattern element with precomputed canonical fixed arguments and repeated-variable slots.
/// @details Parses an element containing open slots (`marker` or `pi_*`) once per element so repeated
/// matching against ground statements skips pattern re-parsing and fixed-argument canonicalization.
struct PreparedOpenElement {
    StrSpan head;
    int32_t headLen = 0;
    int32_t patternN = 0;
    bool isOpen[ExecutionParameters::MAX_ARITY]{};
    int8_t repeatOf[ExecutionParameters::MAX_ARITY]{};
    bool inRepeat[ExecutionParameters::MAX_ARITY]{};
    bool hasRepeatedOpen = false;
    StrSpan canonFixed[ExecutionParameters::MAX_ARITY]{};

    /// @brief Initialize the matcher from open element @p open at scope @p scopeId.
    /// @details Records open positions, repeated-variable back-references, and canonical fixed arguments.
    /// @param open Open element expression text.
    /// @param openHeadLen Length of the head token preceding `'['`.
    /// @param scopeId Scope identifier used to canonicalize fixed arguments.
    /// @param mb Owning memory block.
    /// @param templates Canonical template matcher used for argument canonicalization.
    /// @return Nothing.
    void init(StrSpan open, int32_t openHeadLen, NameId scopeId, Memory& mb,
              CanonicalTemplateMatcher& templates) {
        headLen = openHeadLen;
        head = StrSpan(open.ptr, openHeadLen);
        StrSpan pattern[ExecutionParameters::MAX_ARITY];
        patternN = getArgsSpans(open, pattern, ExecutionParameters::MAX_ARITY);
        int32_t openCount = 0;
        for (int32_t a = 0; a < patternN; ++a) {
            repeatOf[a] = -1;
            if (equalSpans(pattern[a], StrSpan("marker", 6)) || startsWithSpan(pattern[a], "pi_", 3)) {
                isOpen[a] = true;
                ++openCount;
                for (int32_t b = 0; b < a; ++b) {
                    if (isOpen[b] && equalSpans(pattern[b], pattern[a])) {
                        repeatOf[a] = static_cast<int8_t>(b);
                        inRepeat[b] = true;
                        inRepeat[a] = true;
                        hasRepeatedOpen = true;
                        break;
                    }
                }
            } else {
                canonFixed[a] = templates.canonicalArgumentAtScope(mb, pattern[a], scopeId);
            }
        }
        assert(openCount > 0 && "openElementMatches: an open element carries an open variable");
    }

    /// @brief Match a ground statement against the prepared open element at @p scopeId.
    /// @details Compares predicate head, arity, canonicalized fixed arguments, and repeated
    /// open-slot equivalence modulo the equivalence classes at @p scopeId.
    /// @param statement Ground statement expression text.
    /// @param scopeId Scope identifier for canonical argument lookup.
    /// @param mb Owning memory block.
    /// @param templates Canonical template matcher used for argument canonicalization.
    /// @return True when @p statement matches the open pattern modulo canonical equivalence.
    bool matches(StrSpan statement, NameId scopeId, Memory& mb,
                 CanonicalTemplateMatcher& templates) const {
        if (statement.len <= headLen || statement[headLen] != '['
            || !equalSpans(head, StrSpan(statement.ptr, headLen)))
            return false;
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t valueN = getArgsSpans(statement, args, ExecutionParameters::MAX_ARITY);
        if (valueN != patternN) return false;
        for (int32_t a = 0; a < patternN; ++a) {
            if (isOpen[a]) continue;
            if (equalSpans(args[a], canonFixed[a])) continue;
            if (!equalSpans(templates.canonicalArgumentAtScope(mb, args[a], scopeId), canonFixed[a]))
                return false;
        }
        if (hasRepeatedOpen) {
            StrSpan canonOpen[ExecutionParameters::MAX_ARITY]{};
            for (int32_t a = 0; a < patternN; ++a) {
                if (!inRepeat[a]) continue;
                canonOpen[a] = templates.canonicalArgumentAtScope(mb, args[a], scopeId);
                if (repeatOf[a] >= 0 && !equalSpans(canonOpen[a], canonOpen[repeatOf[a]]))
                    return false;
            }
        }
        return true;
    }
};

CanonicalTemplateMatcher& canonicalTemplates;
Canonicalizer& canonicalizer;
};
}
namespace gl {
}

namespace gl {
/// @brief Whether a ground statement is known at a scope or one of its
        ///        ancestors, up to the scope's complete classes
        ///        (D-406).
        ///
        /// @details
        /// The known probe of the implication gate. A reflexive equality
        /// `(=[x,x])` is known; every other statement is known when it is a
        /// row (`statementKnownAtOrAbove`): a literal known row at the scope
        /// or an ancestor, or a row on the ancestor chain equal to it up to
        /// the complete classes of @p scopeId (I-254). The disintegration
        /// state of a matching row is irrelevant.
        ///
        /// @param element Clean (u_-stripped) ground statement text on
        ///                caller-owned storage.
        /// @param scopeId Minted scope where the statement is needed.
        /// @param mb      Owning block, its classes and known-statement store.
        /// @return True iff the statement is a reflexive equality or known
        ///         at @p scopeId or an ancestor, literally or up to the
        ///         classes of @p scopeId.
        /// @invariant Creates no proof row; only arena-backed derived
        ///            comparison indexes are synchronized.
        /// @see statementKnownAtOrAbove, compactKnownUpToEquality (the
        ///      exact-scope twin), ancestorKnown, matchingCanonicalTemplates.
inline bool EquivalenceQueries::elementKnownAtOrAbove(StrSpan element, NameId scopeId, Memory& mb) {
            assert(scopeId != 0 && "elementKnownAtOrAbove: expected a minted scope");
            if (startsWithSpan(element, "(=[", 3)) {
                StrSpan pair[ExecutionParameters::MAX_ARITY];
                const int32_t n = getArgsSpans(element, pair, ExecutionParameters::MAX_ARITY);
                if (n == 2 && equalSpans(pair[0], pair[1])) return true;
            }
            return statementKnownAtOrAbove(element, scopeId, mb);
        }

/// @brief Prepared overload of `statementKnownAtOrAbove` when caller already initialized `@p scopeId`
///        and resolved whether `@p scopeId` has non-empty canonical equivalence classes.
///
/// @param element         Clean (u_-stripped) ground statement text on caller-owned storage.
/// @param scopeId         Minted scope where the statement is needed.
/// @param mb              Owning block, its classes and known-statement store.
/// @param hasCanonClasses Whether `canonicalEquivalenceClassesMap` at @p scopeId is non-empty.
/// @return True iff a row at @p scopeId or an ancestor equals @p element, literally or up to @p scopeId classes.
/// @invariant Creates no proof row; only arena-backed derived comparison indexes are synchronized.
/// @see statementKnownAtOrAbove, CaseProcessor::compactStatementImplied.
inline bool EquivalenceQueries::statementKnownAtOrAbovePrepared(StrSpan element, NameId scopeId,
            Memory& mb, bool hasCanonClasses) {
            assert(scopeId != 0 && "statementKnownAtOrAbove: expected a minted scope");
            const NameId origId = mb.nameMap.lookup(element);
            if (origId != 0 && gl::StatementKnowledge::ancestorKnown(mb, origId, scopeId, true)) return true;
            if (!hasCanonClasses) return false;
            const unsigned strSlot = gl::WorkerContext::coreId() >= 0
                ? static_cast<unsigned>(gl::WorkerContext::coreId()) : scratchArenas().slotCount() - 1;
            ScratchArena& strings = scratchArenas().forSlot(strSlot);
            ScratchScope strFrame(strings);
            bool relevant = false;
            bool queryChanged = false;
            const StrSpan canonical = canonicalTemplates.canonicalAdmissionTextAndRelevance(
                mb, element, scopeId, strings, /*prefixed=*/false, StrSpan(), relevant, queryChanged);
            if (!relevant) return false;
            if (queryChanged) {
                const NameId canonId = mb.nameMap.lookup(canonical);
                if (canonId != 0 && gl::StatementKnowledge::ancestorKnown(mb, canonId, scopeId, true))
                    return true;
            }
            const unsigned slot = gl::WorkerContext::coreId() >= 0
                ? static_cast<unsigned>(gl::WorkerContext::coreId()) : genScratchArenas().slotCount() - 1;
            ScratchArena& arena = genScratchArenas().forSlot(slot);
            ScratchScope frame(arena);
            auto& index = mb.lbMemory.canonicalUses.statementMatches;
            canonicalTemplates.ensureCanonicalTemplateIndex(mb, mb.intKnownStatements, index, arena, true);
            int32_t headLen = 0;
            while (headLen < canonical.len && canonical[headLen] != '[') ++headLen;
            const int32_t label = index.labels.lookup(StrSpan(canonical.ptr, headLen));
            if (label == 0) return false;
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matches(&arena, &dirty);
            const int32_t ancN = mb.nameMap.ancLen(scopeId);
            for (int32_t k = 0; k < ancN; ++k) {
                const NameId anc = mb.nameMap.ancAt(scopeId, k);
                if (!index.keysByShape.containsKey(packInt32Pair(label, anc))) continue;
                matches.clear();
                canonicalTemplates.matchingCanonicalTemplatesPrepared(mb, mb.intKnownStatements,
                    index, canonical, label, anc, scopeId, matches, arena, strings, true, false);
                if (matches.size() > 0) return true;
            }
            return false;
        }

/// @brief Whether a ground statement is a row of a scope or one of its
///        ancestors, literally or up to the scope's complete classes
///        (D-771).
///
/// @details
/// Initializes @p scopeId canonical classes when needed and delegates to
/// `statementKnownAtOrAbovePrepared`.
///
/// @param element Clean (u_-stripped) ground statement text on
///                caller-owned storage.
/// @param scopeId Minted scope where the statement is needed.
/// @param mb      Owning block, its classes and known-statement store.
/// @return True iff a row at @p scopeId or an ancestor equals the
///         statement, literally or up to the classes of @p scopeId.
/// @invariant Creates no proof row; only arena-backed derived
///            comparison indexes are synchronized.
/// @see elementKnownAtOrAbove, statementKnownAtOrAbovePrepared,
///      ancestorKnown, matchingCanonicalTemplates.
inline bool EquivalenceQueries::statementKnownAtOrAbove(StrSpan element, NameId scopeId, Memory& mb) {
            assert(scopeId != 0 && "statementKnownAtOrAbove: expected a minted scope");
            const NameId origId = mb.nameMap.lookup(element);
            if (origId != 0 && gl::StatementKnowledge::ancestorKnown(mb, origId, scopeId, true)) return true;
            canonicalizer.initializeCanonicalScope(mb, scopeId);
            const int32_t view = mb.canonicalEquivalenceClassesMap.lookup(scopeId);
            if (view == 0 || mb.canonicalEquivalenceClassesMap.runLen(view) == 0) return false;
            return statementKnownAtOrAbovePrepared(element, scopeId, mb, /*hasCanonClasses=*/true);
        }

/// @brief Whether a statement fills an open element: the same head and
        ///        arity, every fixed argument equal and one value for each
        ///        open variable across its places, up to the complete classes
        ///        of a scope (D-641).
        ///
        /// @details
        /// The match of the open subproof gate. An open element is a clean
        /// (u_-stripped) element of an integration instruction whose
        /// arguments that are not fixed are open variables of the instruction:
        /// its `marker` or a `pi_` variable bound by one of its existences. A
        /// statement fills it when the text before `[` is the same (a
        /// negation included), both carry the same number of arguments, each
        /// fixed argument and the statement's argument at its place have one
        /// representative in the complete classes of @p scopeId (I-254), and
        /// the statement's arguments at the places of one open variable have
        /// one representative as well; different open variables may take
        /// different values. The values are not reported: the gate asks only
        /// whether some values exist.
        ///
        /// @param open      Clean open element with at least one open
        ///                  variable, on caller-owned storage.
        /// @param statement Clean ground statement on caller-owned storage.
        /// @param scopeId   Minted scope whose complete classes normalize both.
        /// @param mb        Owning block and its classes.
        /// @return True iff @p statement fills @p open at @p scopeId.
        /// @invariant Creates no proof row and mints into no interner; only
        ///            the scope's derived class view is initialized.
        /// @see openElementKnownAtOrAbove,
        ///      ImplicationSubproofs::drainSubproofArrivals.
inline bool EquivalenceQueries::openElementMatches(StrSpan open, StrSpan statement, NameId scopeId,
            Memory& mb) {
            StrSpan openVariables[ExecutionParameters::MAX_ARITY];
            StrSpan openValues[ExecutionParameters::MAX_ARITY];
            return openElementBinding(open, statement, scopeId, mb, openVariables, openValues,
                ExecutionParameters::MAX_ARITY) > 0;
        }

/// @brief The values a ground statement gives the open variables of an open
        ///        element, up to a scope's complete classes, or -1 when it does
        ///        not fill the element (D-880).
        ///
        /// @details
        /// The binding form of `openElementMatches`: the same fill test (the
        /// text before `[` equal, the same number of arguments, every fixed
        /// argument and every open variable read through the complete classes
        /// of @p scopeId, one value per open variable), but the open variables
        /// and their canonical values are written out in first-occurrence
        /// order. The catch gate of an induction step block reads them to give
        /// an instruction's open witness one value across several elements.
        ///
        /// @param open      Clean open element with at least one open
        ///                  variable (`marker` or a `pi_` name), on
        ///                  caller-owned storage.
        /// @param statement Clean ground statement on caller-owned storage.
        /// @param scopeId   Minted scope whose complete classes normalize both.
        /// @param mb        Owning block and its classes.
        /// @param names     Out: the open variables (spans into @p open).
        /// @param values    Out: their canonical values at @p scopeId (spans
        ///                  valid until the next mint into the block's NameMap).
        /// @param cap       Capacity of @p names and @p values; at least
        ///                  `MAX_ARITY`.
        /// @return The number of open variables (at least one) when
        ///         @p statement fills @p open, -1 otherwise.
        /// @invariant Creates no proof row and mints into no interner; only
        ///            the scope's derived class view is initialized.
        /// @see openElementMatches, collectOpenElementRows.
inline int32_t EquivalenceQueries::openElementBinding(StrSpan open, StrSpan statement, NameId scopeId,
            Memory& mb, StrSpan* names, StrSpan* values, int32_t cap) {
            assert(scopeId != 0 && "openElementMatches: expected a minted scope");
            assert(cap >= ExecutionParameters::MAX_ARITY
                && "openElementBinding: the binding run holds one entry per argument");
            int32_t headLen = 0;
            while (headLen < open.len && open[headLen] != '[') ++headLen;
            assert(headLen < open.len && "openElementMatches: an open element carries arguments");
            if (statement.len <= headLen || statement[headLen] != '['
                    || !equalSpans(StrSpan(open.ptr, headLen), StrSpan(statement.ptr, headLen)))
                return -1;
            StrSpan pattern[ExecutionParameters::MAX_ARITY];
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t patternN = getArgsSpans(open, pattern, ExecutionParameters::MAX_ARITY);
            const int32_t valueN = getArgsSpans(statement, args, ExecutionParameters::MAX_ARITY);
            if (patternN != valueN) return -1;
            canonicalizer.initializeCanonicalScope(mb, scopeId);
            int32_t openN = 0;
            for (int32_t a = 0; a < patternN; ++a) {
                const StrSpan value = canonicalTemplates.canonicalArgumentAtScope(mb, args[a], scopeId);
                if (equalSpans(pattern[a], StrSpan("marker", 6)) || startsWithSpan(pattern[a], "pi_", 3)) {
                    int32_t v = 0;
                    while (v < openN && !equalSpans(names[v], pattern[a])) ++v;
                    if (v < openN) {
                        if (!equalSpans(values[v], value)) return -1;
                        continue;
                    }
                    names[openN] = pattern[a];
                    values[openN++] = value;
                    continue;
                }
                if (!equalSpans(value, canonicalTemplates.canonicalArgumentAtScope(mb, pattern[a], scopeId)))
                    return -1;
            }
            assert(openN > 0 && "openElementMatches: an open element carries an open variable");
            return openN;
        }

/// @brief Collect the known rows at a scope or one of its ancestors that fill
        ///        an open element, up to the scope's complete classes
        ///        (D-880).
        ///
        /// @details
        /// The collecting form of `openElementKnownAtOrAbove`: every live known
        /// row owned by @p scopeId or an ancestor whose text before `[` equals
        /// the element's and that fills it (`openElementBinding`) is appended
        /// to @p rows as its statement key, in the posting order of the shared
        /// index, ancestors nearest first. A caller that must give one open
        /// variable the same value in several elements walks the rows one by
        /// one; the index walk itself calls back into nothing.
        ///
        /// @param open    Clean open element with at least one open variable,
        ///                on caller-owned storage.
        /// @param scopeId Minted scope where the element is needed.
        /// @param mb      Owning block, its classes and known-statement store.
        /// @param rows    Out: the statement keys of the filling rows, appended.
        /// @return Nothing.
        /// @invariant Creates no proof row; only arena-backed derived
        ///            comparison indexes and the scope's class view are
        ///            synchronized.
        /// @see openElementKnownAtOrAbove, openElementBinding.
inline void EquivalenceQueries::collectOpenElementRows(StrSpan open, NameId scopeId, Memory& mb,
            PagedVector<int64_t>& rows) {
            assert(scopeId != 0 && "collectOpenElementRows: expected a minted scope");
            int32_t headLen = 0;
            while (headLen < open.len && open[headLen] != '[') ++headLen;
            assert(headLen < open.len && "collectOpenElementRows: an open element carries arguments");
            canonicalizer.initializeCanonicalScope(mb, scopeId);
            PreparedOpenElement matcher;
            matcher.init(open, headLen, scopeId, mb, canonicalTemplates);
            const unsigned slot = gl::WorkerContext::coreId() >= 0
                ? static_cast<unsigned>(gl::WorkerContext::coreId()) : genScratchArenas().slotCount() - 1;
            ScratchArena& arena = genScratchArenas().forSlot(slot);
            ScratchScope frame(arena);
            CanonicalTemplateIndex& index = mb.lbMemory.canonicalUses.statementMatches;
            canonicalTemplates.ensureCanonicalTemplateIndex(mb, mb.intKnownStatements, index, arena, true);
            const int32_t label = index.labels.lookup(StrSpan(open.ptr, headLen));
            if (label == 0) return;
            const int32_t ancN = mb.nameMap.ancLen(scopeId);
            for (int32_t k = 0; k < ancN; ++k) {
                index.keysByShape.forEach(packInt32Pair(label, mb.nameMap.ancAt(scopeId, k)), [&](int64_t key) {
                    if (mb.intKnownStatements.lookup(key) == 0) return;
                    const StrSpan text = mb.nameMap.decodeView(Codec<StatementKey>::decode(key).orig);
                    if (matcher.matches(text, scopeId, mb, canonicalTemplates)) rows.push_back(key);
                });
            }
        }

/// @brief Whether some known row at a scope or one of its ancestors fills an
        ///        open element, up to the scope's complete classes
        ///        (D-641).
        ///
        /// @details
        /// The known probe of an open gate element: the element is known for
        /// some values of the instruction's open variables. The rows come
        /// from the shared statement posting index (`keysByShape` of
        /// `canonicalUses.statementMatches`): every live known row owned by
        /// @p scopeId or an ancestor whose text before `[` equals the
        /// element's is tested with `openElementMatches` at @p scopeId. A
        /// row known only below @p scopeId never counts.
        ///
        /// @param open    Clean open element with at least one open
        ///                variable, on caller-owned storage.
        /// @param scopeId Minted scope where the element is needed.
        /// @param mb      Owning block, its classes and known-statement store.
        /// @return True iff a known row at @p scopeId or an ancestor fills
        ///         @p open.
        /// @invariant Creates no proof row; only arena-backed derived
        ///            comparison indexes and the scope's class view are
        ///            synchronized.
        /// @see openElementMatches, elementKnownAtOrAbove,
        ///      ImplicationSubproofs::openImplicationSubproof.
inline bool EquivalenceQueries::openElementKnownAtOrAbove(StrSpan open, NameId scopeId, Memory& mb) {
            assert(scopeId != 0 && "openElementKnownAtOrAbove: expected a minted scope");
            int32_t headLen = 0;
            while (headLen < open.len && open[headLen] != '[') ++headLen;
            assert(headLen < open.len && "openElementKnownAtOrAbove: an open element carries arguments");
            canonicalizer.initializeCanonicalScope(mb, scopeId);
            PreparedOpenElement matcher;
            matcher.init(open, headLen, scopeId, mb, canonicalTemplates);
            const unsigned slot = gl::WorkerContext::coreId() >= 0
                ? static_cast<unsigned>(gl::WorkerContext::coreId()) : genScratchArenas().slotCount() - 1;
            ScratchArena& arena = genScratchArenas().forSlot(slot);
            ScratchScope frame(arena);
            CanonicalTemplateIndex& index = mb.lbMemory.canonicalUses.statementMatches;
            canonicalTemplates.ensureCanonicalTemplateIndex(mb, mb.intKnownStatements, index, arena, true);
            const int32_t label = index.labels.lookup(StrSpan(open.ptr, headLen));
            if (label == 0) return false;
            bool found = false;
            const int32_t ancN = mb.nameMap.ancLen(scopeId);
            for (int32_t k = 0; k < ancN && !found; ++k) {
                index.keysByShape.forEach(packInt32Pair(label, mb.nameMap.ancAt(scopeId, k)), [&](int64_t key) {
                    if (found || mb.intKnownStatements.lookup(key) == 0) return;
                    const StrSpan text = mb.nameMap.decodeView(Codec<StatementKey>::decode(key).orig);
                    found = matcher.matches(text, scopeId, mb, canonicalTemplates);
                });
            }
            return found;
        }
}
