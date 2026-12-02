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
#include "../inference/implication_multiplier.hpp"
#include "../inference/binding_partitions.hpp"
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
#include "../logical_block/hypo_scope_parse.hpp"
#include "../logical_block/implication_subproof_outcome.hpp"
#include "../logical_block/collected_record.hpp"
#include "../logical_block/collected_arena.hpp"
#include "../logical_block/new_variable_store.hpp"
#include "../logical_block/witness_meta_store.hpp"
#include "../logical_block/rejection_record.hpp"
#include "../logical_block/rejection_store.hpp"
#include "../logical_block/scanned_token_runs.hpp"
#include "../logical_block/equivalence_span_pair.hpp"
#include "../logical_block/equivalence_rewrite.hpp"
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
inline bool EquivalenceQueries::statementKnownAtOrAbove(StrSpan element, NameId scopeId, Memory& mb) {
            assert(scopeId != 0 && "statementKnownAtOrAbove: expected a minted scope");
            const NameId origId = mb.nameMap.lookup(element);
            if (origId != 0 && gl::StatementKnowledge::ancestorKnown(mb, origId, scopeId, true)) return true;
            const unsigned slot = gl::WorkerContext::coreId() >= 0
                ? static_cast<unsigned>(gl::WorkerContext::coreId()) : genScratchArenas().slotCount() - 1;
            ScratchArena& arena = genScratchArenas().forSlot(slot);
            ScratchScope frame(arena);
            DirtyState dirty = DirtyState::Clean;
            const int32_t ancN = mb.nameMap.ancLen(scopeId);
            for (int32_t k = 0; k < ancN; ++k) {
                PagedVector<int64_t> matches(&arena, &dirty);
                canonicalTemplates.matchingCanonicalTemplates(mb, mb.intKnownStatements,
                    mb.lbMemory.canonicalUses.statementMatches, element,
                    mb.nameMap.ancAt(scopeId, k), scopeId, matches, arena, true);
                if (matches.size() > 0) return true;
            }
            return false;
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
                    if (openElementMatches(open, text, scopeId, mb)) rows.push_back(key);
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
                    found = openElementMatches(open, text, scopeId, mb);
                });
            }
            return found;
        }
}
